//! Deterministic Hanan/visibility-grid weighted directional A* orthogonal edge router.
//!
//! Routes edge batches around inflated obstacle rectangles with parallel bus bundling,
//! bend/crossing/overlap/crowding penalties, bounded search expansions, and deterministic
//! fallback to [`OrthogonalStubRouter`] when a port is walled in or search budget is exhausted.
//!
//! Pass 1–2 rail jumping trades a small (~2% avg, <= ~7% max) path-length suboptimality for
//! substantial dense-graph speedup, while un-jumped admissible Pass 3 guarantees completeness
//! across all reachable `(gx, gy, dir)` states. Parallel edges between flush or very close
//! facing ports (`gap <= 8.0`) intentionally collapse onto a shared direct span to avoid
//! 180-degree zero-width reversal spurs.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use sculta_core::lint::Rect2D;
use serde::{Deserialize, Serialize};

use crate::{
    EPS, EdgeRouter, FrameClass, MIN_WRAP_DETOUR, Obstacle, OrthogonalStubRouter, PortSide,
    RouteConfig, RouteFrame, RouteRequest, RoutedEdge, classify_side, count_bends, count_crossings,
    facing_stub_len, frame_proximity, hypot, is_finite_point, midpoint_label_anchor, points_close,
    sanitize_non_negative, sanitize_point, segments_properly_cross, shared_rail,
    simplify_orthogonal,
};

/// Maximum number of Hanan grid coordinates retained per axis.
const MAX_GRID_AXIS: usize = 160;
/// Coordinate deduplication tolerance when constructing Hanan grid axes.
const GRID_DEDUP_TOL: f64 = 1e-3;
/// Fixed-point cost scale for deterministic integer A* priority ordering.
const COST_SCALE: f64 = 1000.0;
/// Maximum quantized cost value safe against `g + h` addition overflow.
const MAX_QUANTIZED_COST: f64 = (u64::MAX / 4) as f64;
/// Maximum coordinate span for exact zero-float shifted integer Manhattan lookups.
const MAX_INT_GRID_SPAN: f64 = 1e12;
/// Minimum local search window padding around edge bounding box in Pass 1.
const PASS1_MIN_WINDOW_MARGIN: f64 = 160.0;
/// Proportional local search window padding (`0.35 * manhattan`) in Pass 1.
const PASS1_WINDOW_RATIO: f64 = 0.35;

/// Configuration parameters specific to [`HananAStarRouter`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HananRouterConfig {
    /// Center-to-center spacing between parallel bus corridor lanes.
    pub bus_spacing: f64,
    /// Penalty for collinear overlap with an already-routed edge segment.
    pub overlap_penalty: f64,
    /// Penalty for running closely parallel (`< bus_spacing * 0.75`) to an already-routed edge.
    pub channel_crowding_penalty: f64,
    /// Hard upper bound on A* state expansions per routing attempt.
    pub max_expansions: usize,
}

impl Default for HananRouterConfig {
    fn default() -> Self {
        Self {
            bus_spacing: 8.0,
            overlap_penalty: 500.0,
            channel_crowding_penalty: 12.0,
            max_expansions: 16_384,
        }
    }
}

/// Weighted directional orthogonal A* router operating over an obstacle-inflated Hanan grid.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct HananAStarRouter {
    /// Hanan grid, bus bundling, penalty, and expansion-budget configuration.
    pub config: HananRouterConfig,
}

impl EdgeRouter for HananAStarRouter {
    fn route_all(
        &self,
        obstacles: &[Obstacle],
        requests: &[RouteRequest],
        cfg: &RouteConfig,
    ) -> Vec<RoutedEdge> {
        self.route_all_constrained(obstacles, requests, cfg, &[])
    }
}

impl HananAStarRouter {
    /// Route a batch on one shared grid, enforcing per-edge container access and
    /// pricing projected parallel runs along the painted frame perimeter.
    #[must_use]
    pub fn route_all_constrained(
        &self,
        obstacles: &[Obstacle],
        requests: &[RouteRequest],
        cfg: &RouteConfig,
        frames: &[RouteFrame<'_>],
    ) -> Vec<RoutedEdge> {
        if requests.is_empty() {
            return Vec::new();
        }

        let clearance = sanitize_non_negative(cfg.clearance);
        let stub_len = sanitize_non_negative(cfg.stub_len);
        let bend_penalty = sanitize_non_negative(cfg.bend_penalty);
        let crossing_penalty = sanitize_non_negative(cfg.crossing_penalty);
        let bus_spacing = sanitize_non_negative(self.config.bus_spacing);
        let overlap_penalty = sanitize_non_negative(self.config.overlap_penalty);
        let crowding_penalty = sanitize_non_negative(self.config.channel_crowding_penalty);
        let max_expansions = self.config.max_expansions;

        let indexed_obs = index_obstacles(obstacles, clearance);
        let prepared = prepare_requests(
            requests,
            &indexed_obs,
            clearance,
            stub_len,
            bus_spacing,
            frames,
        );

        // Build deterministic Hanan/visibility grid capped at <= 160 coords per axis.
        let grid = build_hanan_grid(
            &indexed_obs,
            &prepared,
            clearance,
            stub_len,
            bus_spacing,
            frames,
        );
        let obs_map = build_obstacle_occupancy(&grid, &indexed_obs);
        let mut penalties = DynamicPenaltyMap::new(grid.nx(), grid.ny());
        let mut scratch = AStarScratch::new(grid.nx(), grid.ny());

        // Deterministic routing order:
        // `(is_same_pair_bus, quantized_manhattan, bus_abs_lane_q, id, orig_idx)`.
        // Routing inner bus lanes before outer lanes keeps concentric multi-lane detours nested
        // without crossing or boxing out outer fan-out jogs.
        let mut order: Vec<usize> = (0..requests.len()).collect();
        order.sort_by(|&a, &b| {
            let pa = &prepared[a];
            let pb = &prepared[b];
            pa.is_same_pair_bus
                .cmp(&pb.is_same_pair_bus)
                .then_with(|| pa.manhattan_q.cmp(&pb.manhattan_q))
                .then_with(|| pa.bus_abs_lane_q.cmp(&pb.bus_abs_lane_q))
                .then_with(|| requests[a].id.cmp(&requests[b].id))
                .then_with(|| a.cmp(&b))
        });

        let weights = AStarWeights {
            bend: quantize_cost(bend_penalty),
            crossing: quantize_cost(crossing_penalty),
            overlap: quantize_cost(overlap_penalty),
            crowding: quantize_cost(crowding_penalty),
            max_expansions,
        };

        // Pre-reserve all pre-A* parallel bus fan-out jogs so earlier-routed edges never route
        // collinearly through a later-routed bus sibling's fixed prefix/suffix jog.
        for prep in &prepared {
            if prep.has_s_fan && !points_close(prep.s_branch, prep.s_fan) {
                penalties.record_reserved_jog(&grid, prep.s_branch, prep.s_fan, &weights);
            }
            if prep.has_t_fan && !points_close(prep.t_branch, prep.t_fan) {
                penalties.record_reserved_jog(&grid, prep.t_branch, prep.t_fan, &weights);
            }
        }

        let mut polylines: Vec<Vec<[f64; 2]>> = vec![Vec::new(); requests.len()];
        let fallback_router = OrthogonalStubRouter;

        for &idx in &order {
            let req = &requests[idx];
            let prep = &prepared[idx];

            let active = active_obstacles(&indexed_obs, req, frames, clearance);
            // Keep the global occupancy fast path for diagrams without forbidden screens.
            let restricted = (active.len() != indexed_obs.len())
                .then(|| build_obstacle_occupancy(&grid, &active));
            let frame_costs = FrameCosts::new(frames, req, clearance);
            let poly = if !req.prefer_orthogonal {
                simplify_orthogonal(&[prep.p_src, prep.p_dst])
            } else if points_close(prep.p_src, prep.p_dst) {
                vec![prep.p_src]
            } else {
                let ctx = AStarContext {
                    req,
                    prep,
                    obstacles: &active,
                    frame_costs: &frame_costs,
                    grid: &grid,
                    obs_map: restricted.as_ref().unwrap_or(&obs_map),
                    penalties: &penalties,
                    weights: &weights,
                };
                preferred_fan_path(&ctx, &polylines)
                    .or_else(|| route_single_edge(&ctx, &mut scratch))
                    .unwrap_or_else(|| {
                        let fb = fallback_router.route_all(&[], std::slice::from_ref(req), cfg);
                        fb.into_iter()
                            .next()
                            .map_or_else(|| vec![prep.p_src, prep.p_dst], |e| e.points)
                    })
            };

            let poly = ensure_valid_polyline(poly, req, prep, &fallback_router, cfg);
            let poly = if req.prefer_orthogonal && !prep.has_s_fan && !prep.has_t_fan {
                simplify_steps(poly, prep, &active, &frame_costs, &polylines, bend_penalty)
            } else {
                poly
            };
            penalties.record_polyline(&grid, &poly, bus_spacing, &weights);
            polylines[idx] = poly;
        }

        let crossings = count_crossings(&polylines);

        requests
            .iter()
            .enumerate()
            .map(|(idx, req)| {
                let points = &polylines[idx];
                let bends = count_bends(points);
                let active = active_obstacles(&indexed_obs, req, frames, clearance);
                let label_anchor = select_label_anchor(idx, &polylines, &active);
                RoutedEdge {
                    id: req.id.clone(),
                    points: points.clone(),
                    bends,
                    crossings: crossings[idx],
                    label_anchor,
                }
            })
            .collect()
    }
}

/// Pre-indexed obstacle with raw and clearance-inflated axis-aligned rectangles.
#[derive(Clone)]
struct IndexedObstacle<'a> {
    id: &'a str,
    raw: [f64; 4],
    inflated: [f64; 4],
    pad: f64,
}

fn index_obstacles<'a>(obstacles: &'a [Obstacle], clearance: f64) -> Vec<IndexedObstacle<'a>> {
    let mut out = Vec::with_capacity(obstacles.len());
    for obs in obstacles {
        if !obs.rect.x0.is_finite()
            || !obs.rect.y0.is_finite()
            || !obs.rect.x1.is_finite()
            || !obs.rect.y1.is_finite()
        {
            continue;
        }
        let x0 = obs.rect.x0.min(obs.rect.x1);
        let x1 = obs.rect.x0.max(obs.rect.x1);
        let y0 = obs.rect.y0.min(obs.rect.y1);
        let y1 = obs.rect.y0.max(obs.rect.y1);
        let pad = sanitize_non_negative(obs.margin).max(clearance);
        out.push(IndexedObstacle {
            id: obs.id.as_str(),
            raw: [x0, y0, x1, y1],
            inflated: [x0 - pad, y0 - pad, x1 + pad, y1 + pad],
            pad,
        });
    }
    out
}

fn active_obstacles<'a>(
    global: &'a [IndexedObstacle<'a>],
    req: &RouteRequest,
    frames: &'a [RouteFrame<'a>],
    pad: f64,
) -> Cow<'a, [IndexedObstacle<'a>]> {
    let mut result = Cow::Borrowed(global);
    for frame in frames {
        if frame.class == FrameClass::Solid
            && !frame.permits(&req.source.node_id, &req.target.node_id)
        {
            let r = frame.rect;
            result.to_mut().push(IndexedObstacle {
                id: frame.id,
                raw: [r.x0, r.y0, r.x1, r.y1],
                inflated: [r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad],
                pad,
            });
        }
    }
    result
}

struct FrameCosts {
    frames: Vec<(Rect2D, bool)>,
    band: f64,
}

impl FrameCosts {
    fn new(frames: &[RouteFrame<'_>], req: &RouteRequest, clearance: f64) -> Self {
        let frames = frames
            .iter()
            .map(|f| {
                (
                    f.rect,
                    f.class == FrameClass::Permeable
                        && !f.permits(&req.source.node_id, &req.target.node_id),
                )
            })
            .collect();
        Self {
            frames,
            band: clearance.max(1.0),
        }
    }

    // Charge only the finite projected overlap. This remains additive even on a
    // dense grid where a single painted segment spans many small A* steps.
    fn cost(&self, a: [f64; 2], b: [f64; 2]) -> f64 {
        let mut cost = 0.0;
        for &(rect, unrelated) in &self.frames {
            let (length, gap) = frame_proximity(a, b, rect);
            if gap < self.band {
                cost += length * 4.0 * (1.0 - gap / self.band);
            }
            if unrelated
                && ortho_segment_intersects_rect_interior(
                    a,
                    b,
                    [rect.x0, rect.y0, rect.x1, rect.y1],
                )
            {
                cost += length * 1.5;
            }
        }
        cost
    }
}

/// Preprocessed per-request geometry including stub clamping and parallel bus fan-out lanes.
struct PreparedRequest {
    p_src: [f64; 2],
    p_dst: [f64; 2],
    s_side: PortSide,
    t_side: PortSide,
    s_branch: [f64; 2],
    t_branch: [f64; 2],
    s_fan: [f64; 2],
    t_fan: [f64; 2],
    /// Whether `s_fan` differs from `s_branch` via a perpendicular bus fan-out jog.
    has_s_fan: bool,
    /// Whether `t_fan` differs from `t_branch` via a perpendicular bus fan-out jog.
    has_t_fan: bool,
    /// True if an obstacle sits flush against the source or target port blocking exit/entry.
    port_flush_blocked: bool,
    /// True when this edge belongs to a multi-edge same-pair bus.
    is_same_pair_bus: bool,
    /// Quantized distance from the bus centerline (0 = inner lane, larger = outer lane).
    bus_abs_lane_q: u64,
    /// Dedicated same-pair bus lane coordinates seeded around this edge's endpoints.
    bus_rail_x: Vec<f64>,
    bus_rail_y: Vec<f64>,
    /// Secondary fan-out / fan-in rail coordinates for shared ports.
    fan_rail_x: Vec<f64>,
    fan_rail_y: Vec<f64>,
    /// Preferred normal coordinate of a distributed face's turn, per end.
    turn_rails: [Option<f64>; 2],
    /// Quantized Manhattan distance for deterministic routing order.
    manhattan_q: u64,
}

fn prepare_requests(
    requests: &[RouteRequest],
    obstacles: &[IndexedObstacle<'_>],
    clearance: f64,
    stub_len: f64,
    bus_spacing: f64,
    frames: &[RouteFrame<'_>],
) -> Vec<PreparedRequest> {
    // Group by unordered node pair `(min_id, max_id)` to detect parallel buses.
    let mut pair_groups: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
    // A logical port can already have physically separated face slots.
    // Reserve pre-fans only for a repeated pair of actual terminal points.
    type Terminal<'a> = (&'a str, &'a str, [i64; 2]);
    let mut port_groups: BTreeMap<Terminal<'_>, Vec<usize>> = BTreeMap::new();
    type PortPairKey<'a> = (Terminal<'a>, Terminal<'a>);
    let mut port_pair_groups: BTreeMap<PortPairKey<'_>, Vec<usize>> = BTreeMap::new();

    for (idx, req) in requests.iter().enumerate() {
        if !req.prefer_orthogonal {
            continue;
        }
        let a = req.source.node_id.as_str();
        let b = req.target.node_id.as_str();
        let node_pair = if a <= b { (a, b) } else { (b, a) };
        pair_groups.entry(node_pair).or_default().push(idx);

        let sp = (
            a,
            req.source.port_name.as_str(),
            req.source.point.map(quantize_signed),
        );
        let tp = (
            b,
            req.target.port_name.as_str(),
            req.target.point.map(quantize_signed),
        );
        port_groups.entry(sp).or_default().push(idx);
        if sp != tp {
            port_groups.entry(tp).or_default().push(idx);
        }

        let pp_key = if sp <= tp { (sp, tp) } else { (tp, sp) };
        port_pair_groups.entry(pp_key).or_default().push(idx);
    }

    // Three or more slots need an extra normal rail for the interior
    // lanes. Their tangential separation is already provided at the face.
    let mut slots = BTreeMap::new();
    // Distributed slots already encode the opposite-tangent order (including
    // all tie breaks). Recover that rank from the face, independent of direction.
    for &(node, port, point) in port_groups.keys() {
        slots
            .entry((node, port))
            .or_insert_with(Vec::new)
            .push(point);
    }

    let mut prepared: Vec<PreparedRequest> = requests
        .iter()
        .map(|req| {
            let active = active_obstacles(obstacles, req, frames, clearance);
            let obstacles = active.as_ref();
            let p_src = sanitize_point(req.source.point);
            let p_dst = sanitize_point(req.target.point);
            let s_side = classify_side(req.source.normal);
            let t_side = classify_side(req.target.normal);

            let src_end = StubEndpoint {
                pt: p_src,
                side: s_side,
                node_id: &req.source.node_id,
            };
            let dst_end = StubEndpoint {
                pt: p_dst,
                side: t_side,
                node_id: &req.target.node_id,
            };
            // End the mandatory normal stub at the inner offset rail when
            // padding would otherwise force a turn right beside a frame.
            let stub_limit = |end: StubEndpoint<'_>| {
                let mut limit = stub_len;
                if slots
                    .get(&(end.node_id, end.side.as_str()))
                    .is_some_and(|points| points.len() >= 3)
                {
                    limit = limit.min(clearance.max(10.0));
                }
                for f in frames
                    .iter()
                    .filter(|f| f.descendants.contains(end.node_id))
                {
                    let d = match end.side {
                        PortSide::East => f.rect.x1 - end.pt[0],
                        PortSide::West => end.pt[0] - f.rect.x0,
                        PortSide::North => end.pt[1] - f.rect.y0,
                        PortSide::South => f.rect.y1 - end.pt[1],
                        PortSide::Center => continue,
                    };
                    if d - clearance >= clearance.max(8.0) - EPS {
                        limit = limit.min(d - clearance);
                    }
                }
                limit
            };
            let (s_eff, s_flush_blocked) =
                compute_clamped_stub(src_end, dst_end, obstacles, stub_limit(src_end));
            let (t_eff, t_flush_blocked) =
                compute_clamped_stub(dst_end, src_end, obstacles, stub_limit(dst_end));

            let s_normal = s_side.outward_normal();
            let t_normal = t_side.outward_normal();
            let s_stub = if s_side == PortSide::Center {
                p_src
            } else {
                [
                    p_src[0] + s_normal[0] * s_eff,
                    p_src[1] + s_normal[1] * s_eff,
                ]
            };
            let t_stub = if t_side == PortSide::Center {
                p_dst
            } else {
                [
                    p_dst[0] + t_normal[0] * t_eff,
                    p_dst[1] + t_normal[1] * t_eff,
                ]
            };

            let manhattan = (p_dst[0] - p_src[0]).abs() + (p_dst[1] - p_src[1]).abs();

            // Reserve a small set of progressively deeper turn rails for
            // distributed ports. They are optional highways, never forced jogs.
            let mut bus_rail_x = Vec::new();
            let mut bus_rail_y = Vec::new();
            let mut turn_rails = [None; 2];
            for (idx, end, branch, opposite) in
                [(0, src_end, s_stub, p_dst), (1, dst_end, t_stub, p_src)]
            {
                let Some(face) = slots.get(&(end.node_id, end.side.as_str())) else {
                    continue;
                };
                let count = face.len();
                if count < 3 || bus_spacing <= EPS || end.side == PortSide::Center {
                    continue;
                }
                let [dx, dy] = end.side.outward_normal();
                let axis = usize::from(dy != 0.0);
                let tangent = 1 - axis;
                let delta = opposite[tangent] - end.pt[tangent];
                if delta.abs() > EPS
                    && let Ok(rank) = face.binary_search(&end.pt.map(quantize_signed))
                {
                    let k = if delta > 0.0 { count - 1 - rank } else { rank };
                    let rail = branch[axis] + [dx, dy][axis] * bus_spacing * 0.5 * k as f64;
                    turn_rails[idx] = Some(rail);
                    if axis == 0 {
                        bus_rail_x.push(rail);
                    } else {
                        bus_rail_y.push(rail);
                    }
                }
                for lane in 1..count.min(5) {
                    let offset = lane as f64 * bus_spacing * 0.5;
                    if dx != 0.0 {
                        bus_rail_x.push(branch[0] + dx * offset);
                    }
                    if dy != 0.0 {
                        bus_rail_y.push(branch[1] + dy * offset);
                    }
                }
            }

            PreparedRequest {
                p_src,
                p_dst,
                s_side,
                t_side,
                s_branch: s_stub,
                t_branch: t_stub,
                s_fan: s_stub,
                t_fan: t_stub,
                has_s_fan: false,
                has_t_fan: false,
                port_flush_blocked: s_flush_blocked || t_flush_blocked,
                is_same_pair_bus: false,
                bus_abs_lane_q: 0,
                bus_rail_x,
                bus_rail_y,
                fan_rail_x: Vec::new(),
                fan_rail_y: Vec::new(),
                turn_rails,
                manhattan_q: quantize_cost(manhattan),
            }
        })
        .collect();

    for group in pair_groups.values() {
        if group.len() >= 2 {
            for &idx in group {
                prepared[idx].is_same_pair_bus = true;
            }
        }
    }

    if bus_spacing <= EPS {
        return prepared;
    }

    // Seed parallel corridor rails for shared ports (fan-out / fan-in).
    for (&(node_id, port_name, _), indices) in &port_groups {
        if indices.len() < 2 {
            continue;
        }
        let mut sorted = indices.clone();
        sorted.sort_by(|&i, &j| {
            let opp_i = opposing_port_coord(&requests[i], &prepared[i], node_id, port_name);
            let opp_j = opposing_port_coord(&requests[j], &prepared[j], node_id, port_name);
            quantize_signed(opp_i)
                .cmp(&quantize_signed(opp_j))
                .then_with(|| requests[i].id.cmp(&requests[j].id))
                .then_with(|| i.cmp(&j))
        });

        let k = sorted.len();
        for (rank, &idx) in sorted.iter().enumerate() {
            let off = (rank as f64 - 0.5 * (k as f64 - 1.0)) * bus_spacing;
            let p = &mut prepared[idx];
            if requests[idx].source.node_id == node_id
                && requests[idx].source.port_name == port_name
            {
                seed_port_bus_rails(
                    p.s_branch,
                    p.s_side,
                    off,
                    bus_spacing,
                    &mut p.fan_rail_x,
                    &mut p.fan_rail_y,
                );
            }
            if requests[idx].target.node_id == node_id
                && requests[idx].target.port_name == port_name
            {
                seed_port_bus_rails(
                    p.t_branch,
                    p.t_side,
                    off,
                    bus_spacing,
                    &mut p.fan_rail_x,
                    &mut p.fan_rail_y,
                );
            }
        }
    }

    // Assign symmetric nested fan-out stubs for multi-edge same-port-pair buses.
    for (pp_key, indices) in &port_pair_groups {
        if indices.len() < 2 {
            continue;
        }
        let mut sorted = indices.clone();
        sorted.sort_by(|&i, &j| requests[i].id.cmp(&requests[j].id).then_with(|| i.cmp(&j)));

        let k = sorted.len();
        for (rank, &idx) in sorted.iter().enumerate() {
            let req = &requests[idx];
            let p = &mut prepared[idx];
            if p.s_side == PortSide::Center || p.t_side == PortSide::Center {
                continue;
            }

            let lane_delta = rank as f64 - 0.5 * (k as f64 - 1.0);
            let offset = lane_delta * bus_spacing;

            // Canonicalize orientation so bidirectional parallel edges (A->B and B->A)
            // measure `offset` along the same global coordinate direction.
            let sp = (req.source.node_id.as_str(), req.source.port_name.as_str());
            let is_canonical = sp == (pp_key.0.0, pp_key.0.1);

            let s_perp = perp_unit_vector(p.s_side);
            let t_perp = perp_unit_vector(p.t_side);

            let same_axis =
                (s_perp[0] - t_perp[0]).abs() <= EPS && (s_perp[1] - t_perp[1]).abs() <= EPS;
            let (s_off, t_off) = if same_axis {
                (offset, offset)
            } else {
                let dx = p.p_dst[0] - p.p_src[0];
                let dy = p.p_dst[1] - p.p_src[1];
                let signed = if is_canonical { offset } else { -offset };
                if dx * dy > 0.0 {
                    (signed, -signed)
                } else {
                    (signed, signed)
                }
            };

            // Stagger branch distance along the port normal so outer lanes jog closer to the
            // port while inner lanes run slightly farther, preventing vertical/horizontal jog
            // overlap when k >= 4.
            let dist_from_center = lane_delta.abs();
            p.bus_abs_lane_q = quantize_cost(dist_from_center);

            let s_cur_len = hypot(p.s_branch[0] - p.p_src[0], p.s_branch[1] - p.p_src[1]);
            let t_cur_len = hypot(p.t_branch[0] - p.p_dst[0], p.t_branch[1] - p.p_dst[1]);
            let s_back = if s_cur_len > 4.0 + EPS {
                (dist_from_center * (bus_spacing * 0.5)).min(s_cur_len * 0.5)
            } else {
                0.0
            };
            let t_back = if t_cur_len > 4.0 + EPS {
                (dist_from_center * (bus_spacing * 0.5)).min(t_cur_len * 0.5)
            } else {
                0.0
            };

            let sn = p.s_side.outward_normal();
            let tn = p.t_side.outward_normal();
            let cand_s_branch = [
                p.p_src[0] + sn[0] * (s_cur_len - s_back),
                p.p_src[1] + sn[1] * (s_cur_len - s_back),
            ];
            let cand_t_branch = [
                p.p_dst[0] + tn[0] * (t_cur_len - t_back),
                p.p_dst[1] + tn[1] * (t_cur_len - t_back),
            ];
            let cand_s_fan = [
                cand_s_branch[0] + s_perp[0] * s_off,
                cand_s_branch[1] + s_perp[1] * s_off,
            ];
            let cand_t_fan = [
                cand_t_branch[0] + t_perp[0] * t_off,
                cand_t_branch[1] + t_perp[1] * t_off,
            ];

            // Skip pre-A* perpendicular fan-out jogs when facing ports are too close for
            // distinct staggered lanes (`gap <= 8.0`, including flush `gap == 0.0`) or when
            // both fans would collapse onto the same point (preventing 180° zero-width spurs).
            let facing_too_close = s_cur_len <= 4.0 + EPS
                || t_cur_len <= 4.0 + EPS
                || points_close(cand_s_fan, cand_t_fan);

            if !facing_too_close {
                let active = active_obstacles(obstacles, req, frames, clearance);
                let obstacles = active.as_ref();
                // Only apply pre-A* fan-out jog if the jog segment stays free of obstacle raw
                // rects and free of unrelated obstacle inflated rects.
                let s_jog_ok = s_off.abs() > EPS
                    && segment_clear_of_obstacles(
                        cand_s_branch,
                        cand_s_fan,
                        obstacles,
                        &req.source.node_id,
                        &req.target.node_id,
                        true,
                    );
                let t_jog_ok = t_off.abs() > EPS
                    && segment_clear_of_obstacles(
                        cand_t_branch,
                        cand_t_fan,
                        obstacles,
                        &req.source.node_id,
                        &req.target.node_id,
                        true,
                    );

                if s_jog_ok {
                    p.s_branch = cand_s_branch;
                    p.s_fan = cand_s_fan;
                    p.has_s_fan = true;
                }
                if t_jog_ok {
                    p.t_branch = cand_t_branch;
                    p.t_fan = cand_t_fan;
                    p.has_t_fan = true;
                }

                // Also ensure extra bus lane rails exist for the lane offset even if a jog was
                // skipped due to nearby clearance.
                if clearance >= 0.0 {
                    p.bus_rail_x.push(cand_s_fan[0]);
                    p.bus_rail_x.push(cand_t_fan[0]);
                    p.bus_rail_y.push(cand_s_fan[1]);
                    p.bus_rail_y.push(cand_t_fan[1]);
                }
            }
        }
    }

    prepared
}

fn opposing_port_coord(
    req: &RouteRequest,
    prep: &PreparedRequest,
    node_id: &str,
    port_name: &str,
) -> f64 {
    let (side, opp) = if req.source.node_id == node_id && req.source.port_name == port_name {
        (prep.s_side, prep.p_dst)
    } else {
        (prep.t_side, prep.p_src)
    };
    match side {
        PortSide::East | PortSide::West => opp[1],
        PortSide::North | PortSide::South | PortSide::Center => opp[0],
    }
}

fn seed_port_bus_rails(
    stub: [f64; 2],
    side: PortSide,
    off: f64,
    bus_spacing: f64,
    rx: &mut Vec<f64>,
    ry: &mut Vec<f64>,
) {
    match side {
        PortSide::East => {
            ry.push(stub[1] + off);
            rx.push(stub[0] + off.abs().min(bus_spacing * 2.0));
        }
        PortSide::West => {
            ry.push(stub[1] + off);
            rx.push(stub[0] - off.abs().min(bus_spacing * 2.0));
        }
        PortSide::South => {
            rx.push(stub[0] + off);
            ry.push(stub[1] + off.abs().min(bus_spacing * 2.0));
        }
        PortSide::North => {
            rx.push(stub[0] + off);
            ry.push(stub[1] - off.abs().min(bus_spacing * 2.0));
        }
        PortSide::Center => {}
    }
}

fn perp_unit_vector(side: PortSide) -> [f64; 2] {
    match side {
        PortSide::East | PortSide::West => [0.0, 1.0],
        PortSide::North | PortSide::South | PortSide::Center => [1.0, 0.0],
    }
}

#[derive(Clone, Copy)]
struct StubEndpoint<'a> {
    pt: [f64; 2],
    side: PortSide,
    node_id: &'a str,
}

/// Computes the clamped outward stub length for a port so it never overshoots facing ports
/// or pierces obstacles directly ahead along the port normal.
fn compute_clamped_stub(
    port: StubEndpoint<'_>,
    other: StubEndpoint<'_>,
    obstacles: &[IndexedObstacle<'_>],
    stub_len: f64,
) -> (f64, bool) {
    let port_pt = port.pt;
    let side = port.side;
    let owner_node_id = port.node_id;
    let other_id = other.node_id;
    let other_pt = other.pt;
    let other_side = other.side;
    if side == PortSide::Center {
        return (0.0, false);
    }

    let mut eff = match (side, other_side) {
        (PortSide::East, PortSide::West) => {
            facing_stub_len(stub_len, other_pt[0] - port_pt[0], other_pt[1] - port_pt[1])
        }
        (PortSide::West, PortSide::East) => {
            facing_stub_len(stub_len, port_pt[0] - other_pt[0], other_pt[1] - port_pt[1])
        }
        (PortSide::South, PortSide::North) => {
            facing_stub_len(stub_len, other_pt[1] - port_pt[1], other_pt[0] - port_pt[0])
        }
        (PortSide::North, PortSide::South) => {
            facing_stub_len(stub_len, port_pt[1] - other_pt[1], other_pt[0] - port_pt[0])
        }
        _ => stub_len,
    };

    let mut flush_blocked = false;
    for obs in obstacles {
        if obs.id == owner_node_id {
            continue;
        }
        let hit_dist = match side {
            PortSide::East => {
                if port_pt[1] > obs.raw[1] + EPS
                    && port_pt[1] < obs.raw[3] - EPS
                    && obs.raw[0] >= port_pt[0] - EPS
                {
                    Some(obs.raw[0] - port_pt[0])
                } else {
                    None
                }
            }
            PortSide::West => {
                if port_pt[1] > obs.raw[1] + EPS
                    && port_pt[1] < obs.raw[3] - EPS
                    && obs.raw[2] <= port_pt[0] + EPS
                {
                    Some(port_pt[0] - obs.raw[2])
                } else {
                    None
                }
            }
            PortSide::South => {
                if port_pt[0] > obs.raw[0] + EPS
                    && port_pt[0] < obs.raw[2] - EPS
                    && obs.raw[1] >= port_pt[1] - EPS
                {
                    Some(obs.raw[1] - port_pt[1])
                } else {
                    None
                }
            }
            PortSide::North => {
                if port_pt[0] > obs.raw[0] + EPS
                    && port_pt[0] < obs.raw[2] - EPS
                    && obs.raw[3] <= port_pt[1] + EPS
                {
                    Some(port_pt[1] - obs.raw[3])
                } else {
                    None
                }
            }
            PortSide::Center => None,
        };

        if let Some(d) = hit_dist {
            if d <= EPS {
                flush_blocked = true;
                eff = 0.0;
            } else {
                let limit = if obs.id == other_id {
                    d * 0.5
                } else if d > obs.pad + EPS {
                    d - obs.pad
                } else {
                    d * 0.5
                };
                eff = eff.min(limit.max(0.0));
            }
        }
    }

    (eff, flush_blocked)
}

/// Checks if an orthogonal segment `(a, b)` stays clear of obstacle interiors.
fn segment_clear_of_obstacles(
    a: [f64; 2],
    b: [f64; 2],
    obstacles: &[IndexedObstacle<'_>],
    src_id: &str,
    dst_id: &str,
    enforce_inflated: bool,
) -> bool {
    for obs in obstacles {
        let is_endpoint = obs.id == src_id || obs.id == dst_id;
        let rect = if enforce_inflated && !is_endpoint {
            obs.inflated
        } else {
            obs.raw
        };
        if ortho_segment_intersects_rect_interior(a, b, rect) {
            return false;
        }
    }
    true
}

/// Returns `true` if orthogonal segment `(a, b)` intersects the open interior of `rect`.
fn ortho_segment_intersects_rect_interior(a: [f64; 2], b: [f64; 2], rect: [f64; 4]) -> bool {
    let [x0, y0, x1, y1] = rect;
    if (a[1] - b[1]).abs() <= EPS {
        // Horizontal segment.
        let y = 0.5 * (a[1] + b[1]);
        let sx0 = a[0].min(b[0]);
        let sx1 = a[0].max(b[0]);
        y > y0 + EPS && y < y1 - EPS && sx1 > x0 + EPS && sx0 < x1 - EPS
    } else if (a[0] - b[0]).abs() <= EPS {
        // Vertical segment.
        let x = 0.5 * (a[0] + b[0]);
        let sy0 = a[1].min(b[1]);
        let sy1 = a[1].max(b[1]);
        x > x0 + EPS && x < x1 - EPS && sy1 > y0 + EPS && sy0 < y1 - EPS
    } else {
        // Fallback bounding box check for non-orthogonal segment.
        let sx0 = a[0].min(b[0]);
        let sx1 = a[0].max(b[0]);
        let sy0 = a[1].min(b[1]);
        let sy1 = a[1].max(b[1]);
        sx1 > x0 + EPS && sx0 < x1 - EPS && sy1 > y0 + EPS && sy0 < y1 - EPS
    }
}

/// Sorted, deduplicated Hanan/visibility grid axes capped at [`MAX_GRID_AXIS`].
struct HananGrid {
    xs: Vec<f64>,
    ys: Vec<f64>,
    /// Global highway rails spaced for fast corridor traversal (outer, bus, narrow-mid,
    /// corridor midpoints, and spaced obstacle rails).
    x_highway: Vec<bool>,
    y_highway: Vec<bool>,
    /// Pre-quantized horizontal edge lengths `xs[i + 1] - xs[i]`.
    dx_q: Vec<u64>,
    /// Pre-quantized vertical edge lengths `ys[i + 1] - ys[i]`.
    dy_q: Vec<u64>,
    /// Pre-quantized shifted x coordinates (`xs[i] - xs[0]`) when span fits in `MAX_INT_GRID_SPAN`.
    xs_q: Option<Vec<u64>>,
    /// Pre-quantized shifted y coordinates (`ys[i] - ys[0]`) when span fits in `MAX_INT_GRID_SPAN`.
    ys_q: Option<Vec<u64>>,
}

/// Inclusive grid-index search window for Pass-1 local bounded A*.
#[derive(Debug, Clone, Copy)]
struct GridWindow {
    min_gx: usize,
    max_gx: usize,
    min_gy: usize,
    max_gy: usize,
}

impl HananGrid {
    fn from_axes_with_highways(
        xs: Vec<f64>,
        ys: Vec<f64>,
        x_highway: Vec<bool>,
        y_highway: Vec<bool>,
    ) -> Self {
        let dx_q: Vec<u64> = xs.windows(2).map(|w| quantize_cost(w[1] - w[0])).collect();
        let dy_q: Vec<u64> = ys.windows(2).map(|w| quantize_cost(w[1] - w[0])).collect();
        let xs_q = build_shifted_quantized_axis(&xs);
        let ys_q = build_shifted_quantized_axis(&ys);
        Self {
            xs,
            ys,
            x_highway,
            y_highway,
            dx_q,
            dy_q,
            xs_q,
            ys_q,
        }
    }

    #[cfg(test)]
    fn from_axes(xs: Vec<f64>, ys: Vec<f64>) -> Self {
        let xh = vec![true; xs.len()];
        let yh = vec![true; ys.len()];
        Self::from_axes_with_highways(xs, ys, xh, yh)
    }

    fn nx(&self) -> usize {
        self.xs.len()
    }

    fn ny(&self) -> usize {
        self.ys.len()
    }

    fn find_x(&self, x: f64) -> Option<usize> {
        find_coord(&self.xs, x)
    }

    fn find_y(&self, y: f64) -> Option<usize> {
        find_coord(&self.ys, y)
    }

    #[inline]
    fn manhattan_q(&self, gx: usize, gy: usize, goal_gx: usize, goal_gy: usize) -> u64 {
        let dx = if let Some(ref xq) = self.xs_q {
            xq[gx].abs_diff(xq[goal_gx])
        } else {
            quantize_cost((self.xs[gx] - self.xs[goal_gx]).abs())
        };
        let dy = if let Some(ref yq) = self.ys_q {
            yq[gy].abs_diff(yq[goal_gy])
        } else {
            quantize_cost((self.ys[gy] - self.ys[goal_gy]).abs())
        };
        dx.saturating_add(dy)
    }

    fn window_for_points(
        &self,
        start_pt: [f64; 2],
        end_pt: [f64; 2],
        start_cell: (usize, usize),
        goal_cell: (usize, usize),
        margin: f64,
    ) -> GridWindow {
        let (start_gx, start_gy) = start_cell;
        let (goal_gx, goal_gy) = goal_cell;
        let x_lo = start_pt[0].min(end_pt[0]) - margin;
        let x_hi = start_pt[0].max(end_pt[0]) + margin;
        let y_lo = start_pt[1].min(end_pt[1]) - margin;
        let y_hi = start_pt[1].max(end_pt[1]) + margin;

        let min_gx = self
            .xs
            .partition_point(|&x| x < x_lo - GRID_DEDUP_TOL)
            .min(start_gx)
            .min(goal_gx);
        let max_gx = self
            .xs
            .partition_point(|&x| x <= x_hi + GRID_DEDUP_TOL)
            .saturating_sub(1)
            .max(start_gx)
            .max(goal_gx)
            .min(self.xs.len().saturating_sub(1));

        let min_gy = self
            .ys
            .partition_point(|&y| y < y_lo - GRID_DEDUP_TOL)
            .min(start_gy)
            .min(goal_gy);
        let max_gy = self
            .ys
            .partition_point(|&y| y <= y_hi + GRID_DEDUP_TOL)
            .saturating_sub(1)
            .max(start_gy)
            .max(goal_gy)
            .min(self.ys.len().saturating_sub(1));

        GridWindow {
            min_gx,
            max_gx,
            min_gy,
            max_gy,
        }
    }
}

fn build_shifted_quantized_axis(axis: &[f64]) -> Option<Vec<u64>> {
    let first = *axis.first()?;
    let last = *axis.last()?;
    let span = last - first;
    if !first.is_finite() || !last.is_finite() || !span.is_finite() || span > MAX_INT_GRID_SPAN {
        return None;
    }
    Some(axis.iter().map(|&v| quantize_cost(v - first)).collect())
}

fn find_coord(sorted: &[f64], target: f64) -> Option<usize> {
    if sorted.is_empty() || !target.is_finite() {
        return None;
    }
    let idx = sorted.partition_point(|&v| v < target - GRID_DEDUP_TOL);
    let lo = idx.saturating_sub(1);
    let hi = (idx + 1).min(sorted.len().saturating_sub(1));
    let mut best: Option<(usize, f64)> = None;
    for (offset, &val) in sorted[lo..=hi].iter().enumerate() {
        let cand = lo + offset;
        let diff = (val - target).abs();
        if diff <= GRID_DEDUP_TOL * 2.0 && best.is_none_or(|(_, best_diff)| diff < best_diff) {
            best = Some((cand, diff));
        }
    }
    best.map(|(i, _)| i)
}

fn rects_intersect_inclusive(a: [f64; 4], b: [f64; 4]) -> bool {
    a[2] >= b[0] - EPS && b[2] >= a[0] - EPS && a[3] >= b[1] - EPS && b[3] >= a[1] - EPS
}

fn build_hanan_grid(
    obstacles: &[IndexedObstacle<'_>],
    prepared: &[PreparedRequest],
    clearance: f64,
    stub_len: f64,
    bus_spacing: f64,
    frames: &[RouteFrame<'_>],
) -> HananGrid {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    let mut update_bounds = |x: f64, y: f64| {
        if x.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
        }
        if y.is_finite() {
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    };

    let mut inflated_x: Vec<f64> = Vec::with_capacity(obstacles.len() * 2);
    let mut inflated_y: Vec<f64> = Vec::with_capacity(obstacles.len() * 2);
    let mut port_x: Vec<f64> = Vec::with_capacity(prepared.len() * 2);
    let mut port_y: Vec<f64> = Vec::with_capacity(prepared.len() * 2);
    let mut bus_x: Vec<f64> = Vec::new();
    let mut bus_y: Vec<f64> = Vec::new();
    let mut narrow_mid_x: Vec<f64> = Vec::new();
    let mut narrow_mid_y: Vec<f64> = Vec::new();
    let mut mid_x: Vec<f64> = Vec::new();
    let mut mid_y: Vec<f64> = Vec::new();

    // Bounding boxes of actual parallel same-pair buses so obstacle skirts are emitted ONLY on
    // obstacles adjacent to a real bus (at most 1 skirt per side).
    let bus_pad = clearance + stub_len + bus_spacing * 3.0;
    let bus_bboxes: Vec<[f64; 4]> = prepared
        .iter()
        .filter(|p| p.is_same_pair_bus)
        .map(|p| {
            [
                p.p_src[0].min(p.p_dst[0]) - bus_pad,
                p.p_src[1].min(p.p_dst[1]) - bus_pad,
                p.p_src[0].max(p.p_dst[0]) + bus_pad,
                p.p_src[1].max(p.p_dst[1]) + bus_pad,
            ]
        })
        .collect();
    let has_any_bus = !bus_bboxes.is_empty();

    for obs in obstacles {
        update_bounds(obs.inflated[0], obs.inflated[1]);
        update_bounds(obs.inflated[2], obs.inflated[3]);

        // Tier-0 priority obstacle inflated rails.
        inflated_x.push(obs.inflated[0]);
        inflated_x.push(obs.inflated[2]);
        inflated_y.push(obs.inflated[1]);
        inflated_y.push(obs.inflated[3]);

        // Emit at most 1 parallel skirt rail ONLY around obstacles adjacent to actual buses.
        if has_any_bus
            && bus_spacing > EPS
            && bus_bboxes
                .iter()
                .any(|&bb| rects_intersect_inclusive(obs.inflated, bb))
        {
            bus_x.push(obs.inflated[0] - bus_spacing);
            bus_x.push(obs.inflated[2] + bus_spacing);
            bus_y.push(obs.inflated[1] - bus_spacing);
            bus_y.push(obs.inflated[3] + bus_spacing);
        }
    }

    // Admit offset rails on both sides through the existing bounded highway tier.
    for frame in frames {
        let r = frame.rect;
        for offset in [-clearance.max(1.0), clearance.max(1.0)] {
            for (x, y) in [(r.x0, r.y0), (r.x1, r.y1)] {
                update_bounds(x + offset, y + offset);
                bus_x.push(x + offset);
                bus_y.push(y + offset);
            }
        }
    }

    for prep in prepared {
        for pt in [prep.p_src, prep.p_dst, prep.s_fan, prep.t_fan] {
            update_bounds(pt[0], pt[1]);
        }
        // Only A* start/goal points (`s_fan`, `t_fan`) need exact grid anchor slots.
        port_x.push(prep.s_fan[0]);
        port_x.push(prep.t_fan[0]);
        port_y.push(prep.s_fan[1]);
        port_y.push(prep.t_fan[1]);

        // Midpoints between facing stubs help Z-routes center cleanly when far from existing rails.
        mid_x.push(0.5 * (prep.s_fan[0] + prep.t_fan[0]));
        mid_y.push(0.5 * (prep.s_fan[1] + prep.t_fan[1]));

        for &bx in &prep.bus_rail_x {
            if bx.is_finite() {
                update_bounds(bx, prep.p_src[1]);
                bus_x.push(bx);
            }
        }
        for &by in &prep.bus_rail_y {
            if by.is_finite() {
                update_bounds(prep.p_src[0], by);
                bus_y.push(by);
            }
        }
        for &fx in &prep.fan_rail_x {
            if fx.is_finite() {
                update_bounds(fx, prep.p_src[1]);
                mid_x.push(fx);
            }
        }
        for &fy in &prep.fan_rail_y {
            if fy.is_finite() {
                update_bounds(prep.p_src[0], fy);
                mid_y.push(fy);
            }
        }
    }

    if !min_x.is_finite() {
        min_x = 0.0;
        max_x = 0.0;
    }
    if !min_y.is_finite() {
        min_y = 0.0;
        max_y = 0.0;
    }

    // Outer perimeter escape rails (always retained).
    let outer_pad = clearance + stub_len.max(MIN_WRAP_DETOUR);
    let outer_x0 = min_x - outer_pad;
    let outer_x1 = max_x + outer_pad;
    let outer_y0 = min_y - outer_pad;
    let outer_y1 = max_y + outer_pad;

    if has_any_bus && bus_spacing > EPS {
        bus_x.push(outer_x0 - bus_spacing);
        bus_x.push(outer_x1 + bus_spacing);
        bus_y.push(outer_y0 - bus_spacing);
        bus_y.push(outer_y1 + bus_spacing);
    }

    // Narrow-corridor raw midpoints (only where inflated rects touch/overlap but raw gap > 0).
    add_narrow_corridor_midpoints(obstacles, &mut narrow_mid_x, &mut narrow_mid_y);
    // General inter-obstacle corridor midpoints (filtered by `clearance` in finalize).
    add_corridor_midpoints(obstacles, true, &mut mid_x, &mut mid_y);

    let min_mid_spacing = clearance.max(1.0);
    let (xs, x_highway) = finalize_axis_coords(
        outer_x0,
        outer_x1,
        inflated_x,
        port_x,
        bus_x,
        narrow_mid_x,
        mid_x,
        min_mid_spacing,
    );
    let (ys, y_highway) = finalize_axis_coords(
        outer_y0,
        outer_y1,
        inflated_y,
        port_y,
        bus_y,
        narrow_mid_y,
        mid_y,
        min_mid_spacing,
    );

    HananGrid::from_axes_with_highways(xs, ys, x_highway, y_highway)
}

fn add_narrow_corridor_midpoints(
    obstacles: &[IndexedObstacle<'_>],
    out_x: &mut Vec<f64>,
    out_y: &mut Vec<f64>,
) {
    if obstacles.len() < 2 {
        return;
    }

    // Sort by raw left/top and emit midpoint only when raw gap exists while inflated bounds overlap.
    let mut x_obs: Vec<(f64, f64, f64, f64)> = obstacles
        .iter()
        .map(|o| (o.raw[0], o.raw[2], o.inflated[0], o.inflated[2]))
        .collect();
    x_obs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut cur_raw_r = x_obs[0].1;
    let mut cur_inf_r = x_obs[0].3;
    for &(raw_l, raw_r, inf_l, inf_r) in &x_obs[1..] {
        if raw_l > cur_raw_r + GRID_DEDUP_TOL && inf_l <= cur_inf_r + GRID_DEDUP_TOL {
            out_x.push(0.5 * (cur_raw_r + raw_l));
        }
        if raw_r > cur_raw_r {
            cur_raw_r = raw_r;
            cur_inf_r = cur_inf_r.max(inf_r);
        } else {
            cur_inf_r = cur_inf_r.max(inf_r);
        }
    }

    let mut y_obs: Vec<(f64, f64, f64, f64)> = obstacles
        .iter()
        .map(|o| (o.raw[1], o.raw[3], o.inflated[1], o.inflated[3]))
        .collect();
    y_obs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut cur_raw_b = y_obs[0].1;
    let mut cur_inf_b = y_obs[0].3;
    for &(raw_t, raw_b, inf_t, inf_b) in &y_obs[1..] {
        if raw_t > cur_raw_b + GRID_DEDUP_TOL && inf_t <= cur_inf_b + GRID_DEDUP_TOL {
            out_y.push(0.5 * (cur_raw_b + raw_t));
        }
        if raw_b > cur_raw_b {
            cur_raw_b = raw_b;
            cur_inf_b = cur_inf_b.max(inf_b);
        } else {
            cur_inf_b = cur_inf_b.max(inf_b);
        }
    }
}

fn add_corridor_midpoints(
    obstacles: &[IndexedObstacle<'_>],
    use_inflated: bool,
    out_x: &mut Vec<f64>,
    out_y: &mut Vec<f64>,
) {
    if obstacles.len() < 2 {
        return;
    }

    let mut x_intervals: Vec<(f64, f64)> = obstacles
        .iter()
        .map(|o| {
            let r = if use_inflated { o.inflated } else { o.raw };
            (r[0], r[2])
        })
        .collect();
    x_intervals.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut cur_right = x_intervals[0].1;
    for &(left, right) in &x_intervals[1..] {
        if left > cur_right + GRID_DEDUP_TOL {
            out_x.push(0.5 * (cur_right + left));
        }
        cur_right = cur_right.max(right);
    }

    let mut y_intervals: Vec<(f64, f64)> = obstacles
        .iter()
        .map(|o| {
            let r = if use_inflated { o.inflated } else { o.raw };
            (r[1], r[3])
        })
        .collect();
    y_intervals.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut cur_bottom = y_intervals[0].1;
    for &(top, bottom) in &y_intervals[1..] {
        if top > cur_bottom + GRID_DEDUP_TOL {
            out_y.push(0.5 * (cur_bottom + top));
        }
        cur_bottom = cur_bottom.max(bottom);
    }
}

/// Merges tiered coordinates, deduplicating within [`GRID_DEDUP_TOL`] and capping deterministically
/// at [`MAX_GRID_AXIS`] while ALWAYS reserving slots for outer escape rails, inflated obstacle
/// rails, AND port anchor rails before thinning.
#[expect(
    clippy::too_many_arguments,
    reason = "Axis finalizer consumes owned per-tier coordinate vectors without intermediate structs."
)]
fn finalize_axis_coords(
    outer_lo: f64,
    outer_hi: f64,
    inflated: Vec<f64>,
    ports: Vec<f64>,
    bus: Vec<f64>,
    narrow_mid: Vec<f64>,
    mid: Vec<f64>,
    min_mid_spacing: f64,
) -> (Vec<f64>, Vec<bool>) {
    let mut kept = dedup_sorted_coords(vec![outer_lo, outer_hi]);
    // Mandatory global highways: outer escape rails, bus rails, narrow-corridor midpoints,
    // and admitted corridor midpoints.
    let mut mandatory_hw = kept.clone();
    let avail = MAX_GRID_AXIS.saturating_sub(kept.len());

    let dedup_inf: Vec<f64> = dedup_sorted_coords(inflated)
        .into_iter()
        .filter(|&v| !contains_close_tol(&kept, v, GRID_DEDUP_TOL))
        .collect();
    let dedup_ports: Vec<f64> = dedup_sorted_coords(ports)
        .into_iter()
        .filter(|&v| {
            !contains_close_tol(&kept, v, GRID_DEDUP_TOL)
                && !contains_close_tol(&dedup_inf, v, GRID_DEDUP_TOL)
        })
        .collect();

    // Fair slot reservation between inflated obstacle rails and port anchors so neither starves
    // the other when distinct coordinates exceed `MAX_GRID_AXIS`.
    let half = avail / 2;
    let (inf_budget, port_budget) = if dedup_inf.len() + dedup_ports.len() <= avail {
        (dedup_inf.len(), dedup_ports.len())
    } else if dedup_inf.len() <= half {
        (dedup_inf.len(), avail - dedup_inf.len())
    } else if dedup_ports.len() <= avail - half {
        (avail - dedup_ports.len(), dedup_ports.len())
    } else {
        (half, avail - half)
    };

    let kept_inf = thin_evenly(&dedup_inf, inf_budget);
    kept.extend_from_slice(&kept_inf);
    kept.extend(thin_evenly(&dedup_ports, port_budget));
    kept = dedup_sorted_coords(kept);

    // Tier-1 secondary: dedicated bus rails and narrow-corridor raw midpoints (all highways).
    for extra in [bus, narrow_mid] {
        let remaining = MAX_GRID_AXIS.saturating_sub(kept.len());
        let dedup_extra = dedup_sorted_coords(extra);
        mandatory_hw.extend_from_slice(&dedup_extra);
        if remaining == 0 {
            continue;
        }
        let novel: Vec<f64> = dedup_extra
            .into_iter()
            .filter(|&v| !contains_close_tol(&kept, v, GRID_DEDUP_TOL))
            .collect();
        if novel.len() <= remaining {
            kept.extend(novel);
        } else {
            kept.extend(thin_evenly(&novel, remaining));
        }
        kept = dedup_sorted_coords(kept);
    }

    // Tier-2 optional midpoints: skip any midpoint closer than `min_mid_spacing` (`clearance`)
    // to an existing rail or to a previously admitted midpoint, preventing dense-grid bloat.
    let remaining = MAX_GRID_AXIS.saturating_sub(kept.len());
    if remaining > 0 {
        let mut spaced_mid: Vec<f64> = Vec::new();
        for v in dedup_sorted_coords(mid) {
            if contains_close_tol(&kept, v, min_mid_spacing) {
                continue;
            }
            if let Some(&last) = spaced_mid.last()
                && (v - last).abs() < min_mid_spacing
            {
                continue;
            }
            spaced_mid.push(v);
        }
        let admitted_mid = if spaced_mid.len() <= remaining {
            spaced_mid
        } else {
            thin_evenly(&spaced_mid, remaining)
        };
        mandatory_hw.extend_from_slice(&admitted_mid);
        kept.extend(admitted_mid);
        kept = dedup_sorted_coords(kept);
    }

    if kept.len() > MAX_GRID_AXIS {
        kept = thin_preserving_extremes(&kept, MAX_GRID_AXIS, outer_lo, outer_hi);
    }

    // Build global highway mask: all mandatory highways plus spaced inflated obstacle rails
    // (`>= max(2 * clearance, 20.0)` apart) so jittered columns don't create 16 parallel highways
    // in one corridor. Exact obstacle faces are always stoppable locally via `ObstacleOccupancy`.
    mandatory_hw = dedup_sorted_coords(mandatory_hw);
    let highway_spacing = (min_mid_spacing * 2.0).max(20.0);
    let mut highway = vec![false; kept.len()];
    for (i, &v) in kept.iter().enumerate() {
        if i == 0
            || i + 1 == kept.len()
            || contains_close_tol(&mandatory_hw, v, GRID_DEDUP_TOL * 2.0)
        {
            highway[i] = true;
        }
    }
    let mut last_hw_coord = f64::NEG_INFINITY;
    for (i, &v) in kept.iter().enumerate() {
        if highway[i] {
            last_hw_coord = v;
        } else if contains_close_tol(&kept_inf, v, GRID_DEDUP_TOL * 2.0)
            && (v - last_hw_coord) >= highway_spacing
        {
            highway[i] = true;
            last_hw_coord = v;
        }
    }
    (kept, highway)
}

fn dedup_sorted_coords(mut coords: Vec<f64>) -> Vec<f64> {
    coords.retain(|v| v.is_finite());
    coords.sort_by(f64::total_cmp);
    let mut out: Vec<f64> = Vec::with_capacity(coords.len());
    for v in coords {
        if let Some(&last) = out.last()
            && (v - last).abs() <= GRID_DEDUP_TOL
        {
            continue;
        }
        out.push(v);
    }
    out
}

fn contains_close_tol(sorted: &[f64], v: f64, tol: f64) -> bool {
    let idx = sorted.partition_point(|&x| x < v - tol);
    (idx < sorted.len() && (sorted[idx] - v).abs() <= tol)
        || (idx > 0 && (sorted[idx - 1] - v).abs() <= tol)
}

fn thin_evenly(sorted: &[f64], target: usize) -> Vec<f64> {
    if target == 0 || sorted.is_empty() {
        return Vec::new();
    }
    if sorted.len() <= target {
        return sorted.to_vec();
    }
    if target == 1 {
        return vec![sorted[sorted.len() / 2]];
    }
    let mut out = Vec::with_capacity(target);
    let last_idx = sorted.len() - 1;
    for i in 0..target {
        let idx = (i * last_idx) / (target - 1);
        out.push(sorted[idx]);
    }
    out
}

fn thin_preserving_extremes(
    sorted: &[f64],
    target: usize,
    outer_lo: f64,
    outer_hi: f64,
) -> Vec<f64> {
    if sorted.len() <= target {
        return sorted.to_vec();
    }
    let mut out = thin_evenly(sorted, target);
    if !out.is_empty() {
        out[0] = outer_lo;
        let last = out.len() - 1;
        out[last] = outer_hi;
    }
    dedup_sorted_coords(out)
}

/// Precomputed `O(1)` grid-edge obstacle occupancy tables for fast A* expansion.
struct ObstacleOccupancy {
    nx: usize,
    ny: usize,
    /// Number of obstacles whose inflated interior blocks horizontal edge `(gx..gx+1, gy)`.
    h_inf_count: Vec<u16>,
    /// Indices of the first two blocking obstacles (`O(1)` check for `count == 1` and `count == 2`).
    h_inf_first: Vec<u32>,
    h_inf_second: Vec<u32>,
    /// Number of obstacles whose raw interior blocks horizontal edge `(gx..gx+1, gy)`.
    h_raw_count: Vec<u16>,
    h_raw_first: Vec<u32>,
    h_raw_second: Vec<u32>,
    /// Number of obstacles whose inflated interior blocks vertical edge `(gx, gy..gy+1)`.
    v_inf_count: Vec<u16>,
    v_inf_first: Vec<u32>,
    v_inf_second: Vec<u32>,
    /// Number of obstacles whose raw interior blocks vertical edge `(gx, gy..gy+1)`.
    v_raw_count: Vec<u16>,
    v_raw_first: Vec<u32>,
    v_raw_second: Vec<u32>,
    /// Per-vertex stop mask for horizontal jumps (`gy * nx + gx`): true on global X highways
    /// and on every obstacle's inflated left/right faces so horizontal rays always stop at
    /// obstacle boundaries while skipping distant jittered rails.
    stop_h: Vec<bool>,
    /// Per-vertex stop mask for vertical jumps (`gx * ny + gy`): true on global Y highways
    /// and on every obstacle's inflated top/bottom faces.
    stop_v: Vec<bool>,
}

/// Per-edge obstacle exemption context for `O(1)` grid-edge passability checks.
#[derive(Clone, Copy)]
struct EdgeObstacleCtx<'a> {
    grid: &'a HananGrid,
    obstacles: &'a [IndexedObstacle<'a>],
    src_id: &'a str,
    dst_id: &'a str,
    src_is_center: bool,
    dst_is_center: bool,
    enforce_inflated: bool,
}

impl ObstacleOccupancy {
    #[inline]
    fn h_idx(&self, gx: usize, gy: usize) -> usize {
        gy * (self.nx - 1) + gx
    }

    #[inline]
    fn v_idx(&self, gx: usize, gy: usize) -> usize {
        gx * (self.ny - 1) + gy
    }

    /// Returns `true` if horizontal grid edge `(gx..gx+1, gy)` is strictly impassable.
    #[inline]
    fn is_h_blocked(&self, gx: usize, gy: usize, ctx: &EdgeObstacleCtx<'_>) -> bool {
        let idx = self.h_idx(gx, gy);
        // 1. Raw body check (no self-piercing, except Center ports escaping their own box).
        let raw_c = self.h_raw_count[idx];
        if raw_c > 0 {
            let obs0 = &ctx.obstacles[self.h_raw_first[idx] as usize];
            let allow0 = (ctx.src_is_center && obs0.id == ctx.src_id)
                || (ctx.dst_is_center && obs0.id == ctx.dst_id);
            if !allow0 {
                return true;
            }
            if raw_c >= 2 {
                let obs1 = &ctx.obstacles[self.h_raw_second[idx] as usize];
                let allow1 = (ctx.src_is_center && obs1.id == ctx.src_id)
                    || (ctx.dst_is_center && obs1.id == ctx.dst_id);
                if !allow1 {
                    return true;
                }
                if raw_c >= 3 {
                    let a = [ctx.grid.xs[gx], ctx.grid.ys[gy]];
                    let b = [ctx.grid.xs[gx + 1], ctx.grid.ys[gy]];
                    for obs in ctx.obstacles {
                        let allow = (ctx.src_is_center && obs.id == ctx.src_id)
                            || (ctx.dst_is_center && obs.id == ctx.dst_id);
                        if !allow && ortho_segment_intersects_rect_interior(a, b, obs.raw) {
                            return true;
                        }
                    }
                }
            }
        }

        // 2. Inflated clearance check for all non-endpoint obstacles.
        if ctx.enforce_inflated {
            let inf_c = self.h_inf_count[idx];
            if inf_c > 0 {
                let obs0 = &ctx.obstacles[self.h_inf_first[idx] as usize];
                if obs0.id != ctx.src_id && obs0.id != ctx.dst_id {
                    return true;
                }
                if inf_c >= 2 {
                    let obs1 = &ctx.obstacles[self.h_inf_second[idx] as usize];
                    if obs1.id != ctx.src_id && obs1.id != ctx.dst_id {
                        return true;
                    }
                    if inf_c >= 3 {
                        let a = [ctx.grid.xs[gx], ctx.grid.ys[gy]];
                        let b = [ctx.grid.xs[gx + 1], ctx.grid.ys[gy]];
                        for obs in ctx.obstacles {
                            if obs.id != ctx.src_id
                                && obs.id != ctx.dst_id
                                && ortho_segment_intersects_rect_interior(a, b, obs.inflated)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }

        false
    }

    /// Returns `true` if vertical grid edge `(gx, gy..gy+1)` is strictly impassable.
    #[inline]
    fn is_v_blocked(&self, gx: usize, gy: usize, ctx: &EdgeObstacleCtx<'_>) -> bool {
        let idx = self.v_idx(gx, gy);
        let raw_c = self.v_raw_count[idx];
        if raw_c > 0 {
            let obs0 = &ctx.obstacles[self.v_raw_first[idx] as usize];
            let allow0 = (ctx.src_is_center && obs0.id == ctx.src_id)
                || (ctx.dst_is_center && obs0.id == ctx.dst_id);
            if !allow0 {
                return true;
            }
            if raw_c >= 2 {
                let obs1 = &ctx.obstacles[self.v_raw_second[idx] as usize];
                let allow1 = (ctx.src_is_center && obs1.id == ctx.src_id)
                    || (ctx.dst_is_center && obs1.id == ctx.dst_id);
                if !allow1 {
                    return true;
                }
                if raw_c >= 3 {
                    let a = [ctx.grid.xs[gx], ctx.grid.ys[gy]];
                    let b = [ctx.grid.xs[gx], ctx.grid.ys[gy + 1]];
                    for obs in ctx.obstacles {
                        let allow = (ctx.src_is_center && obs.id == ctx.src_id)
                            || (ctx.dst_is_center && obs.id == ctx.dst_id);
                        if !allow && ortho_segment_intersects_rect_interior(a, b, obs.raw) {
                            return true;
                        }
                    }
                }
            }
        }

        if ctx.enforce_inflated {
            let inf_c = self.v_inf_count[idx];
            if inf_c > 0 {
                let obs0 = &ctx.obstacles[self.v_inf_first[idx] as usize];
                if obs0.id != ctx.src_id && obs0.id != ctx.dst_id {
                    return true;
                }
                if inf_c >= 2 {
                    let obs1 = &ctx.obstacles[self.v_inf_second[idx] as usize];
                    if obs1.id != ctx.src_id && obs1.id != ctx.dst_id {
                        return true;
                    }
                    if inf_c >= 3 {
                        let a = [ctx.grid.xs[gx], ctx.grid.ys[gy]];
                        let b = [ctx.grid.xs[gx], ctx.grid.ys[gy + 1]];
                        for obs in ctx.obstacles {
                            if obs.id != ctx.src_id
                                && obs.id != ctx.dst_id
                                && ortho_segment_intersects_rect_interior(a, b, obs.inflated)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }

        false
    }

    /// Returns a resolution-invariant soft penalty when a horizontal edge enters an obstacle's
    /// inflated clearance halo:
    /// - In primary (inflated-enforced) mode, only endpoint obstacles can remain unblocked inside
    ///   their inflated halo, so this gently pushes wrap-around segments out to full clearance
    ///   instead of hugging the source/target raw border.
    /// - In secondary (raw-only) mode, this strongly prefers staying outside all inflated halos.
    #[inline]
    fn h_soft_clearance_penalty(
        &self,
        gx: usize,
        gy: usize,
        edge_len_q: u64,
        enforce_inflated: bool,
    ) -> u64 {
        let c = self.h_inf_count[self.h_idx(gx, gy)] as u64;
        if c == 0 {
            return 0;
        }
        // Scale proportionally to segment length (`1.5x` primary / `5x` secondary) so dense
        // jittered grids do not multiply soft clearance penalties across micro-segments.
        let per_obs = if enforce_inflated {
            edge_len_q.saturating_add(edge_len_q / 2)
        } else {
            edge_len_q.saturating_mul(5)
        };
        c.saturating_mul(per_obs)
    }

    #[inline]
    fn v_soft_clearance_penalty(
        &self,
        gx: usize,
        gy: usize,
        edge_len_q: u64,
        enforce_inflated: bool,
    ) -> u64 {
        let c = self.v_inf_count[self.v_idx(gx, gy)] as u64;
        if c == 0 {
            return 0;
        }
        let per_obs = if enforce_inflated {
            edge_len_q.saturating_add(edge_len_q / 2)
        } else {
            edge_len_q.saturating_mul(5)
        };
        c.saturating_mul(per_obs)
    }
}

fn build_obstacle_occupancy(
    grid: &HananGrid,
    obstacles: &[IndexedObstacle<'_>],
) -> ObstacleOccupancy {
    let nx = grid.nx();
    let ny = grid.ny();
    let h_len = ny * nx.saturating_sub(1);
    let v_len = nx * ny.saturating_sub(1);

    let mut occ = ObstacleOccupancy {
        nx,
        ny,
        h_inf_count: vec![0; h_len],
        h_inf_first: vec![0; h_len],
        h_inf_second: vec![0; h_len],
        h_raw_count: vec![0; h_len],
        h_raw_first: vec![0; h_len],
        h_raw_second: vec![0; h_len],
        v_inf_count: vec![0; v_len],
        v_inf_first: vec![0; v_len],
        v_inf_second: vec![0; v_len],
        v_raw_count: vec![0; v_len],
        v_raw_first: vec![0; v_len],
        v_raw_second: vec![0; v_len],
        stop_h: vec![false; nx * ny],
        stop_v: vec![false; nx * ny],
    };

    if nx < 2 || ny < 2 {
        return occ;
    }

    // Seed global highways into stop masks.
    for gy in 0..ny {
        let row = gy * nx;
        for gx in 0..nx {
            if grid.x_highway[gx] {
                occ.stop_h[row + gx] = true;
            }
        }
    }
    for gx in 0..nx {
        let col = gx * ny;
        for gy in 0..ny {
            if grid.y_highway[gy] {
                occ.stop_v[col + gy] = true;
            }
        }
    }

    for (obs_idx, obs) in obstacles.iter().enumerate() {
        let obs_u32 = obs_idx as u32;
        mark_rect_occupancy(
            grid,
            obs.inflated,
            obs_u32,
            &mut occ.h_inf_count,
            &mut occ.h_inf_first,
            &mut occ.h_inf_second,
            &mut occ.v_inf_count,
            &mut occ.v_inf_first,
            &mut occ.v_inf_second,
        );
        mark_rect_occupancy(
            grid,
            obs.raw,
            obs_u32,
            &mut occ.h_raw_count,
            &mut occ.h_raw_first,
            &mut occ.h_raw_second,
            &mut occ.v_raw_count,
            &mut occ.v_raw_first,
            &mut occ.v_raw_second,
        );

        // Mark exact inflated obstacle faces so rays approaching or grazing any obstacle
        // always stop cleanly at its corners and boundary rails.
        let [ix0, iy0, ix1, iy1] = obs.inflated;
        let gx0 = grid
            .xs
            .partition_point(|&x| x <= ix0 + GRID_DEDUP_TOL)
            .saturating_sub(1);
        let gx1 = grid
            .xs
            .partition_point(|&x| x < ix1 - GRID_DEDUP_TOL)
            .min(nx - 1);
        let gy0 = grid
            .ys
            .partition_point(|&y| y <= iy0 + GRID_DEDUP_TOL)
            .saturating_sub(1);
        let gy1 = grid
            .ys
            .partition_point(|&y| y < iy1 - GRID_DEDUP_TOL)
            .min(ny - 1);

        for gy in gy0..=gy1 {
            occ.stop_h[gy * nx + gx0] = true;
            occ.stop_h[gy * nx + gx1] = true;
        }
        for gx in gx0..=gx1 {
            occ.stop_v[gx * ny + gy0] = true;
            occ.stop_v[gx * ny + gy1] = true;
        }
    }

    occ
}

#[expect(
    clippy::too_many_arguments,
    reason = "Internal grid rasterizer mutates disjoint H/V count and index slices in place."
)]
fn mark_rect_occupancy(
    grid: &HananGrid,
    rect: [f64; 4],
    obs_idx: u32,
    h_count: &mut [u16],
    h_first: &mut [u32],
    h_second: &mut [u32],
    v_count: &mut [u16],
    v_first: &mut [u32],
    v_second: &mut [u32],
) {
    let [x0, y0, x1, y1] = rect;
    let nx = grid.nx();
    let ny = grid.ny();

    // Horizontal segments: y strictly inside (y0, y1), x-span overlapping (x0, x1).
    let gy_start = grid.ys.partition_point(|&y| y <= y0 + EPS);
    let gy_end = grid.ys.partition_point(|&y| y < y1 - EPS);
    let gx_lo = grid
        .xs
        .partition_point(|&x| x <= x0 + EPS)
        .saturating_sub(1);
    let gx_hi = grid.xs.partition_point(|&x| x < x1 - EPS).min(nx - 1);

    for gy in gy_start..gy_end {
        let row_base = gy * (nx - 1);
        for gx in gx_lo..gx_hi {
            if grid.xs[gx + 1] > x0 + EPS && grid.xs[gx] < x1 - EPS {
                let idx = row_base + gx;
                match h_count[idx] {
                    0 => h_first[idx] = obs_idx,
                    1 => h_second[idx] = obs_idx,
                    _ => {}
                }
                h_count[idx] = h_count[idx].saturating_add(1);
            }
        }
    }

    // Vertical segments: x strictly inside (x0, x1), y-span overlapping (y0, y1).
    let gx_start = grid.xs.partition_point(|&x| x <= x0 + EPS);
    let gx_end = grid.xs.partition_point(|&x| x < x1 - EPS);
    let gy_lo = grid
        .ys
        .partition_point(|&y| y <= y0 + EPS)
        .saturating_sub(1);
    let gy_hi = grid.ys.partition_point(|&y| y < y1 - EPS).min(ny - 1);

    for gx in gx_start..gx_end {
        let col_base = gx * (ny - 1);
        for gy in gy_lo..gy_hi {
            if grid.ys[gy + 1] > y0 + EPS && grid.ys[gy] < y1 - EPS {
                let idx = col_base + gy;
                match v_count[idx] {
                    0 => v_first[idx] = obs_idx,
                    1 => v_second[idx] = obs_idx,
                    _ => {}
                }
                v_count[idx] = v_count[idx].saturating_add(1);
            }
        }
    }
}

/// Quantized cost weights for A* search.
struct AStarWeights {
    bend: u64,
    crossing: u64,
    overlap: u64,
    crowding: u64,
    max_expansions: usize,
}

/// Incrementally updated dynamic penalty grid for already-routed edges (`O(1)` lookup in A*).
struct DynamicPenaltyMap {
    nx: usize,
    ny: usize,
    /// Accumulated overlap + crowding + mid-cell crossing penalty on horizontal edge `(gx..gx+1, gy)`.
    h_extra: Vec<u64>,
    /// Accumulated overlap + crowding + mid-cell crossing penalty on vertical edge `(gx, gy..gy+1)`.
    v_extra: Vec<u64>,
    /// Count of already-routed horizontal segments passing through vertex `(gx, gy)`.
    v_cross_vertex: Vec<u16>,
    /// Count of already-routed vertical segments passing through vertex `(gx, gy)`.
    h_cross_vertex: Vec<u16>,
}

impl DynamicPenaltyMap {
    fn new(nx: usize, ny: usize) -> Self {
        Self {
            nx,
            ny,
            h_extra: vec![0; ny * nx.saturating_sub(1)],
            v_extra: vec![0; nx * ny.saturating_sub(1)],
            v_cross_vertex: vec![0; nx * ny],
            h_cross_vertex: vec![0; nx * ny],
        }
    }

    #[inline]
    fn h_edge_penalty(&self, gx: usize, gy: usize) -> u64 {
        self.h_extra[gy * (self.nx - 1) + gx]
    }

    #[inline]
    fn v_edge_penalty(&self, gx: usize, gy: usize) -> u64 {
        self.v_extra[gx * (self.ny - 1) + gy]
    }

    #[inline]
    fn vertex_crossing_penalty(&self, gx: usize, gy: usize, cur_dir: Dir, crossing_w: u64) -> u64 {
        let v_idx = gy * self.nx + gx;
        match cur_dir {
            Dir::East | Dir::West => (self.h_cross_vertex[v_idx] as u64).saturating_mul(crossing_w),
            Dir::North | Dir::South => {
                (self.v_cross_vertex[v_idx] as u64).saturating_mul(crossing_w)
            }
            Dir::None => 0,
        }
    }

    /// Pre-reserves a fixed pre-A* bus fan-out jog `(a -> b)` with overlap penalty on its exact
    /// grid edges (and crossing penalty on strictly interior vertices only) so earlier-routed
    /// edges never claim a later bus sibling's jog lane.
    fn record_reserved_jog(
        &mut self,
        grid: &HananGrid,
        a: [f64; 2],
        b: [f64; 2],
        weights: &AStarWeights,
    ) {
        if self.nx < 2 || self.ny < 2 || points_close(a, b) {
            return;
        }
        if (a[1] - b[1]).abs() <= EPS {
            let y = 0.5 * (a[1] + b[1]);
            let x0 = a[0].min(b[0]);
            let x1 = a[0].max(b[0]);
            if let Some(gy) = grid.find_y(y) {
                let gx_lo = grid
                    .xs
                    .partition_point(|&x| x <= x0 + EPS)
                    .saturating_sub(1);
                let gx_hi = grid.xs.partition_point(|&x| x < x1 - EPS).min(self.nx - 1);
                let base = gy * (self.nx - 1);
                for gx in gx_lo..gx_hi {
                    if grid.xs[gx + 1] > x0 + EPS && grid.xs[gx] < x1 - EPS {
                        self.h_extra[base + gx] =
                            self.h_extra[base + gx].saturating_add(weights.overlap);
                    }
                }
                let v_gx_start = grid.xs.partition_point(|&x| x <= x0 + GRID_DEDUP_TOL);
                let v_gx_end = grid.xs.partition_point(|&x| x < x1 - GRID_DEDUP_TOL);
                let row_base = gy * self.nx;
                for gx in v_gx_start..v_gx_end {
                    self.v_cross_vertex[row_base + gx] =
                        self.v_cross_vertex[row_base + gx].saturating_add(1);
                }
            }
        } else if (a[0] - b[0]).abs() <= EPS {
            let x = 0.5 * (a[0] + b[0]);
            let y0 = a[1].min(b[1]);
            let y1 = a[1].max(b[1]);
            if let Some(gx) = grid.find_x(x) {
                let gy_lo = grid
                    .ys
                    .partition_point(|&y| y <= y0 + EPS)
                    .saturating_sub(1);
                let gy_hi = grid.ys.partition_point(|&y| y < y1 - EPS).min(self.ny - 1);
                let base = gx * (self.ny - 1);
                for gy in gy_lo..gy_hi {
                    if grid.ys[gy + 1] > y0 + EPS && grid.ys[gy] < y1 - EPS {
                        self.v_extra[base + gy] =
                            self.v_extra[base + gy].saturating_add(weights.overlap);
                    }
                }
                let h_gy_start = grid.ys.partition_point(|&y| y <= y0 + GRID_DEDUP_TOL);
                let h_gy_end = grid.ys.partition_point(|&y| y < y1 - GRID_DEDUP_TOL);
                for gy in h_gy_start..h_gy_end {
                    let idx = gy * self.nx + gx;
                    self.h_cross_vertex[idx] = self.h_cross_vertex[idx].saturating_add(1);
                }
            }
        }
    }

    fn record_polyline(
        &mut self,
        grid: &HananGrid,
        points: &[[f64; 2]],
        bus_spacing: f64,
        weights: &AStarWeights,
    ) {
        if self.nx < 2 || self.ny < 2 || points.len() < 2 {
            return;
        }
        let crowd_dist = bus_spacing * 0.75;
        let band_radius = crowd_dist.max(GRID_DEDUP_TOL * 2.0);

        for seg in points.windows(2) {
            let a = seg[0];
            let b = seg[1];
            if points_close(a, b) {
                continue;
            }
            if (a[1] - b[1]).abs() <= EPS {
                // Horizontal segment at `y` spanning `[x0, x1]`.
                let y = 0.5 * (a[1] + b[1]);
                let x0 = a[0].min(b[0]);
                let x1 = a[0].max(b[0]);
                let gx_lo = grid
                    .xs
                    .partition_point(|&x| x <= x0 + EPS)
                    .saturating_sub(1);
                let gx_hi = grid.xs.partition_point(|&x| x < x1 - EPS).min(self.nx - 1);

                // Overlap on matching row + crowding on nearby parallel rows via binary search.
                // Scale crowding proportionally to grid-edge length (`seg_len / 40.0`) so dense
                // jittered micro-segments stay resolution-invariant and never create penalty swamps.
                let gy_lo = grid.ys.partition_point(|&row_y| row_y < y - band_radius);
                let gy_hi = grid.ys.partition_point(|&row_y| row_y <= y + band_radius);
                for gy in gy_lo..gy_hi {
                    let dy = (grid.ys[gy] - y).abs();
                    let is_overlap = dy <= GRID_DEDUP_TOL * 2.0;
                    let is_crowd = !is_overlap && crowd_dist > EPS && dy < crowd_dist - EPS;
                    if !is_overlap && !is_crowd {
                        continue;
                    }
                    let base = gy * (self.nx - 1);
                    for gx in gx_lo..gx_hi {
                        if grid.xs[gx + 1] > x0 + EPS && grid.xs[gx] < x1 - EPS {
                            let seg_len = (grid.xs[gx + 1].min(x1) - grid.xs[gx].max(x0)).max(0.0);
                            let delta = if is_overlap {
                                scale_edge_penalty(weights.overlap, seg_len, weights.overlap / 4)
                            } else {
                                scale_edge_penalty(weights.crowding, seg_len, 0)
                            };
                            self.h_extra[base + gx] = self.h_extra[base + gx].saturating_add(delta);
                        }
                    }
                }

                // Crossings with vertical moves: strictly interior vertex crossings if aligned
                // with a grid row, otherwise mid-cell vertical edge crossings.
                if let Some(gy) = grid.find_y(y) {
                    let v_gx_start = grid.xs.partition_point(|&x| x <= x0 + GRID_DEDUP_TOL);
                    let v_gx_end = grid.xs.partition_point(|&x| x < x1 - GRID_DEDUP_TOL);
                    let row_base = gy * self.nx;
                    for gx in v_gx_start..v_gx_end {
                        self.v_cross_vertex[row_base + gx] =
                            self.v_cross_vertex[row_base + gx].saturating_add(1);
                    }
                } else {
                    let gy_pos = grid.ys.partition_point(|&row_y| row_y < y);
                    if gy_pos > 0 && gy_pos < self.ny {
                        let gy = gy_pos - 1;
                        let v_gx_start = grid.xs.partition_point(|&x| x <= x0 + EPS);
                        let v_gx_end = grid.xs.partition_point(|&x| x < x1 - EPS);
                        for gx in v_gx_start..v_gx_end {
                            let idx = gx * (self.ny - 1) + gy;
                            self.v_extra[idx] = self.v_extra[idx].saturating_add(weights.crossing);
                        }
                    }
                }
            } else if (a[0] - b[0]).abs() <= EPS {
                // Vertical segment at `x` spanning `[y0, y1]`.
                let x = 0.5 * (a[0] + b[0]);
                let y0 = a[1].min(b[1]);
                let y1 = a[1].max(b[1]);
                let gy_lo = grid
                    .ys
                    .partition_point(|&y| y <= y0 + EPS)
                    .saturating_sub(1);
                let gy_hi = grid.ys.partition_point(|&y| y < y1 - EPS).min(self.ny - 1);

                let gx_lo = grid.xs.partition_point(|&col_x| col_x < x - band_radius);
                let gx_hi = grid.xs.partition_point(|&col_x| col_x <= x + band_radius);
                for gx in gx_lo..gx_hi {
                    let dx = (grid.xs[gx] - x).abs();
                    let is_overlap = dx <= GRID_DEDUP_TOL * 2.0;
                    let is_crowd = !is_overlap && crowd_dist > EPS && dx < crowd_dist - EPS;
                    if !is_overlap && !is_crowd {
                        continue;
                    }
                    let base = gx * (self.ny - 1);
                    for gy in gy_lo..gy_hi {
                        if grid.ys[gy + 1] > y0 + EPS && grid.ys[gy] < y1 - EPS {
                            let seg_len = (grid.ys[gy + 1].min(y1) - grid.ys[gy].max(y0)).max(0.0);
                            let delta = if is_overlap {
                                scale_edge_penalty(weights.overlap, seg_len, weights.overlap / 4)
                            } else {
                                scale_edge_penalty(weights.crowding, seg_len, 0)
                            };
                            self.v_extra[base + gy] = self.v_extra[base + gy].saturating_add(delta);
                        }
                    }
                }

                if let Some(gx) = grid.find_x(x) {
                    let h_gy_start = grid.ys.partition_point(|&y| y <= y0 + GRID_DEDUP_TOL);
                    let h_gy_end = grid.ys.partition_point(|&y| y < y1 - GRID_DEDUP_TOL);
                    for gy in h_gy_start..h_gy_end {
                        let idx = gy * self.nx + gx;
                        self.h_cross_vertex[idx] = self.h_cross_vertex[idx].saturating_add(1);
                    }
                } else {
                    let gx_pos = grid.xs.partition_point(|&col_x| col_x < x);
                    if gx_pos > 0 && gx_pos < self.nx {
                        let gx = gx_pos - 1;
                        let h_gy_start = grid.ys.partition_point(|&y| y <= y0 + EPS);
                        let h_gy_end = grid.ys.partition_point(|&y| y < y1 - EPS);
                        for gy in h_gy_start..h_gy_end {
                            let idx = gy * (self.nx - 1) + gx;
                            self.h_extra[idx] = self.h_extra[idx].saturating_add(weights.crossing);
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum Dir {
    East = 0,
    West = 1,
    South = 2,
    North = 3,
    None = 4,
}

impl Dir {
    #[inline]
    const fn from_side(side: PortSide) -> Self {
        match side {
            PortSide::East => Self::East,
            PortSide::West => Self::West,
            PortSide::South => Self::South,
            PortSide::North => Self::North,
            PortSide::Center => Self::None,
        }
    }

    #[inline]
    const fn opposite(self) -> Self {
        match self {
            Self::East => Self::West,
            Self::West => Self::East,
            Self::South => Self::North,
            Self::North => Self::South,
            Self::None => Self::None,
        }
    }

    #[inline]
    const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::East,
            1 => Self::West,
            2 => Self::South,
            3 => Self::North,
            _ => Self::None,
        }
    }

    #[inline]
    fn from_delta(a: [f64; 2], b: [f64; 2]) -> Self {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        if dx.abs() <= EPS && dy.abs() <= EPS {
            Self::None
        } else if dx.abs() >= dy.abs() {
            if dx > 0.0 { Self::East } else { Self::West }
        } else if dy > 0.0 {
            Self::South
        } else {
            Self::North
        }
    }
}

/// Deterministic min-heap priority queue key (no floating-point comparisons).
///
/// Packed into three `u64` words: ties on `f_score` prefer larger `g_score` (`!g_score` smaller,
/// i.e. smaller `h_score`) so A* dives directly toward the goal across equal-cost plateaus while
/// remaining optimal for admissible `w = 1.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HeapEntry {
    f_score: u64,
    inv_g: u64,
    packed: u64,
}

impl HeapEntry {
    #[inline]
    fn new(
        f_score: u64,
        g_score: u64,
        bends: u32,
        gx: usize,
        gy: usize,
        dir: Dir,
        is_goal: bool,
    ) -> Self {
        // `gx, gy < 160` fit in 8 bits each; `dir < 5` fits in 3 bits; `is_goal` in 1 bit.
        let packed = ((bends as u64) << 20)
            | (((gx as u64) & 0xFF) << 12)
            | (((gy as u64) & 0xFF) << 4)
            | (((dir as u64) & 0x07) << 1)
            | u64::from(is_goal);
        Self {
            f_score,
            inv_g: !g_score,
            packed,
        }
    }

    #[inline]
    const fn g_score(self) -> u64 {
        !self.inv_g
    }

    #[inline]
    const fn bends(self) -> u32 {
        (self.packed >> 20) as u32
    }

    #[inline]
    const fn gx(self) -> usize {
        ((self.packed >> 12) & 0xFF) as usize
    }

    #[inline]
    const fn gy(self) -> usize {
        ((self.packed >> 4) & 0xFF) as usize
    }

    #[inline]
    const fn dir(self) -> Dir {
        Dir::from_u8(((self.packed >> 1) & 0x07) as u8)
    }

    #[inline]
    const fn is_goal(self) -> bool {
        (self.packed & 1) != 0
    }
}

/// Scales a per-40px dynamic penalty proportionally to `seg_len` so jittered micro-segments
/// stay resolution-invariant.
#[inline]
fn scale_edge_penalty(weight: u64, seg_len: f64, min_floor: u64) -> u64 {
    if weight == 0 || !seg_len.is_finite() || seg_len <= 0.0 {
        return 0;
    }
    let ratio = (seg_len / 40.0).min(4.0);
    let scaled = ((weight as f64) * ratio).round().min(MAX_QUANTIZED_COST) as u64;
    scaled.max(min_floor)
}

enum AStarOutcome {
    Found(Vec<[f64; 2]>),
    Exhausted,
    Unreachable,
}

/// Reusable generation-stamped A* scratch space (zero per-edge heap allocations).
struct AStarScratch {
    nx: usize,
    ny: usize,
    generation: u32,
    seen_gen: Vec<u32>,
    best_g: Vec<u64>,
    parent: Vec<u32>,
    heap: BinaryHeap<Reverse<HeapEntry>>,
}

const NO_PARENT: u32 = u32::MAX;

impl AStarScratch {
    fn new(nx: usize, ny: usize) -> Self {
        let total = nx * ny * 5 + 1;
        Self {
            nx,
            ny,
            generation: 0,
            seen_gen: vec![0; total],
            best_g: vec![u64::MAX; total],
            parent: vec![NO_PARENT; total],
            heap: BinaryHeap::new(),
        }
    }

    fn reset(&mut self) {
        self.heap.clear();
        if self.generation == u32::MAX {
            self.seen_gen.fill(0);
            self.generation = 1;
        } else {
            self.generation += 1;
        }
    }

    #[inline]
    fn state_id(&self, gx: usize, gy: usize, dir: Dir) -> usize {
        (gy * self.nx + gx) * 5 + (dir as usize)
    }

    #[inline]
    fn goal_state_id(&self) -> usize {
        self.nx * self.ny * 5
    }

    #[inline]
    fn get_g(&self, state: usize) -> u64 {
        if self.seen_gen[state] == self.generation {
            self.best_g[state]
        } else {
            u64::MAX
        }
    }

    #[inline]
    fn set_g(&mut self, state: usize, g: u64, parent_state: u32) {
        self.seen_gen[state] = self.generation;
        self.best_g[state] = g;
        self.parent[state] = parent_state;
    }
}

/// Immutable borrowed context shared across A* passes for a single edge.
struct AStarContext<'a> {
    frame_costs: &'a FrameCosts,
    req: &'a RouteRequest,
    prep: &'a PreparedRequest,
    obstacles: &'a [IndexedObstacle<'a>],
    grid: &'a HananGrid,
    obs_map: &'a ObstacleOccupancy,
    penalties: &'a DynamicPenaltyMap,
    weights: &'a AStarWeights,
}

/// Per-pass search parameters for deterministic 3-pass obstacle-aware Hanan A* (D-005).
#[derive(Debug, Clone, Copy)]
struct AStarPassConfig {
    enforce_inflated: bool,
    use_penalties: bool,
    weighted_heuristic: bool,
    jump_port_rails: bool,
    max_expansions: usize,
    window: Option<GridWindow>,
}

/// Resolved grid anchor for a port stub/fan endpoint, with optional 1-bend bridge if thinned.
struct GridAnchor {
    gx: usize,
    gy: usize,
    dir: Dir,
    bridge: Vec<[f64; 2]>,
    inflated_clear: bool,
}

// Try the rank-selected Z before A*. Blocked turns, frame-hugging lanes and
// conflicts still use the ordinary grid with all fallback rails available.
fn preferred_fan_path(ctx: &AStarContext<'_>, routed: &[Vec<[f64; 2]>]) -> Option<Vec<[f64; 2]>> {
    let p = ctx.prep;
    let rail = match p.turn_rails {
        [None, None] => return None,
        [Some(r), None] | [None, Some(r)] => r,
        [Some(a), Some(b)] => (a + b) * 0.5,
    };
    let normal = p.s_side.outward_normal();
    let axis = usize::from(normal[1] != 0.0);
    // A frame border can occupy the preferred lane. A single mirrored
    // fallback across its clearance band preserves the same rank spacing.
    let step = match p.turn_rails {
        [Some(_), None] => normal[axis],
        [None, Some(_)] => -normal[axis],
        _ => 0.0,
    };
    let across = rail + step * 2.0 * ctx.frame_costs.band;
    fan_path_at(ctx, routed, axis, normal[axis], rail).or_else(|| {
        if step == 0.0 || ctx.frame_costs.frames.is_empty() {
            return None;
        }
        fan_path_at(ctx, routed, axis, normal[axis], across)
    })
}

fn fan_path_at(
    ctx: &AStarContext<'_>,
    routed: &[Vec<[f64; 2]>],
    axis: usize,
    direction: f64,
    rail: f64,
) -> Option<Vec<[f64; 2]>> {
    let p = ctx.prep;
    if !rail.is_finite()
        || p.port_flush_blocked
        || p.has_s_fan
        || p.has_t_fan
        || direction == 0.0
        || p.t_side.outward_normal()[axis] != -direction
        || (rail - p.s_branch[axis]) * direction < -EPS
        || (p.t_branch[axis] - rail) * direction < -EPS
    {
        return None;
    }
    let mut path = vec![p.p_src, p.p_src, p.p_dst, p.p_dst];
    path[1][axis] = rail;
    path[2][axis] = rail;
    for w in path.windows(2) {
        if ctx.frame_costs.cost(w[0], w[1]) > EPS
            || !segment_clear_of_obstacles(
                w[0],
                w[1],
                ctx.obstacles,
                &ctx.req.source.node_id,
                &ctx.req.target.node_id,
                true,
            )
            || routed.iter().flat_map(|line| line.windows(2)).any(|t| {
                segments_properly_cross(w[0], w[1], t[0], t[1])
                    || shared_rail(w[0], w[1], t[0], t[1]) > EPS
            })
        {
            return None;
        }
    }
    Some(path)
}

fn route_single_edge(ctx: &AStarContext<'_>, scratch: &mut AStarScratch) -> Option<Vec<[f64; 2]>> {
    let req = ctx.req;
    let prep = ctx.prep;
    let obstacles = ctx.obstacles;
    let grid = ctx.grid;
    let weights = ctx.weights;

    if prep.port_flush_blocked || grid.nx() < 2 || grid.ny() < 2 {
        return None;
    }

    // Build prefix (p_src -> s_branch -> s_fan) and suffix (t_fan -> t_branch -> p_dst).
    let mut prefix = vec![prep.p_src];
    if !points_close(prep.p_src, prep.s_branch) {
        prefix.push(prep.s_branch);
    }
    if prep.has_s_fan && !points_close(prep.s_branch, prep.s_fan) {
        prefix.push(prep.s_fan);
    }

    let mut suffix = vec![prep.t_fan];
    if prep.has_t_fan && !points_close(prep.t_fan, prep.t_branch) {
        suffix.push(prep.t_branch);
    }
    if !points_close(prep.t_branch, prep.p_dst) {
        suffix.push(prep.p_dst);
    }

    let start_pt = *prefix.last()?;
    let end_pt = *suffix.first()?;

    let start_dir = if prefix.len() >= 2 {
        Dir::from_delta(prefix[prefix.len() - 2], prefix[prefix.len() - 1])
    } else {
        Dir::from_side(prep.s_side)
    };
    let exit_dir = if suffix.len() >= 2 {
        Dir::from_delta(suffix[0], suffix[1])
    } else {
        Dir::from_side(prep.t_side).opposite()
    };

    // Fast path: prefix and suffix already meet at the exact same point.
    if points_close(start_pt, end_pt) {
        let mut combined = Vec::with_capacity(prefix.len() + suffix.len());
        combined.extend_from_slice(&prefix);
        combined.extend_from_slice(&suffix[1..]);
        let clean = simplify_hanan_polyline(&combined);
        let all_clear = clean.windows(2).all(|w| {
            segment_clear_of_obstacles(
                w[0],
                w[1],
                obstacles,
                &req.source.node_id,
                &req.target.node_id,
                false,
            )
        });
        if all_clear && clean.len() >= 2 {
            return Some(clean);
        }
    }

    // Check that prefix/suffix stubs themselves do not pierce non-endpoint raw obstacles.
    let stubs_raw_clear = prefix.windows(2).chain(suffix.windows(2)).all(|w| {
        segment_clear_of_obstacles(
            w[0],
            w[1],
            obstacles,
            &req.source.node_id,
            &req.target.node_id,
            false,
        )
    });
    if !stubs_raw_clear {
        return None;
    }

    let start_anchor = resolve_grid_anchor(
        start_pt,
        start_dir,
        true,
        grid,
        obstacles,
        &req.source.node_id,
        &req.target.node_id,
    )?;
    let goal_anchor = resolve_grid_anchor(
        end_pt,
        exit_dir,
        false,
        grid,
        obstacles,
        &req.source.node_id,
        &req.target.node_id,
    )?;

    let stubs_inflated_clear = start_anchor.inflated_clear
        && goal_anchor.inflated_clear
        && prefix.windows(2).chain(suffix.windows(2)).all(|w| {
            segment_clear_of_obstacles(
                w[0],
                w[1],
                obstacles,
                &req.source.node_id,
                &req.target.node_id,
                true,
            )
        });

    let total_cells = grid.nx().saturating_mul(grid.ny());
    let pass2_budget = weights
        .max_expansions
        .max(total_cells)
        .min(total_cells.saturating_mul(4));
    let pass3_budget = total_cells.saturating_mul(4).saturating_add(16);

    let manhattan = (end_pt[0] - start_pt[0]).abs() + (end_pt[1] - start_pt[1]).abs();
    let window_margin = PASS1_MIN_WINDOW_MARGIN.max(PASS1_WINDOW_RATIO * manhattan);
    let pass1_window = grid.window_for_points(
        start_pt,
        end_pt,
        (start_anchor.gx, start_anchor.gy),
        (goal_anchor.gx, goal_anchor.gy),
        window_margin,
    );

    // Pass 1 (D-005): Local window, admissible heuristic (w = 1.0), full dynamic penalties,
    // strict inflated obstacle clearance, base budget `max_expansions`.
    let mut path_coords = if stubs_inflated_clear {
        match run_astar(
            ctx,
            start_anchor.gx,
            start_anchor.gy,
            start_anchor.dir,
            goal_anchor.gx,
            goal_anchor.gy,
            goal_anchor.dir,
            AStarPassConfig {
                enforce_inflated: true,
                use_penalties: true,
                weighted_heuristic: false,
                jump_port_rails: true,
                max_expansions: weights.max_expansions,
                window: Some(pass1_window),
            },
            scratch,
        ) {
            AStarOutcome::Found(pts) => Some(pts),
            AStarOutcome::Exhausted | AStarOutcome::Unreachable => None,
        }
    } else {
        None
    };

    // Pass 2a (D-005): Full-grid guided weighted A* (w = 1.25), full penalties, strict inflated.
    let mut pass2a_exhausted = false;
    if path_coords.is_none() && stubs_inflated_clear {
        match run_astar(
            ctx,
            start_anchor.gx,
            start_anchor.gy,
            start_anchor.dir,
            goal_anchor.gx,
            goal_anchor.gy,
            goal_anchor.dir,
            AStarPassConfig {
                enforce_inflated: true,
                use_penalties: true,
                weighted_heuristic: true,
                jump_port_rails: true,
                max_expansions: pass2_budget,
                window: None,
            },
            scratch,
        ) {
            AStarOutcome::Found(pts) => path_coords = Some(pts),
            AStarOutcome::Exhausted => pass2a_exhausted = true,
            AStarOutcome::Unreachable => {}
        }
    }

    // Pass 2b (D-005): Full-grid guided weighted A* (w = 1.25), full penalties, narrow-corridor
    // raw-obstacle-strict + soft clearance penalty. Skip if Pass 2a already hit budget exhaustion
    // on a reachable inflated graph (jump straight to Pass 3 instead of re-burning penalty budget).
    if path_coords.is_none()
        && !pass2a_exhausted
        && let AStarOutcome::Found(pts) = run_astar(
            ctx,
            start_anchor.gx,
            start_anchor.gy,
            start_anchor.dir,
            goal_anchor.gx,
            goal_anchor.gy,
            goal_anchor.dir,
            AStarPassConfig {
                enforce_inflated: false,
                use_penalties: true,
                weighted_heuristic: true,
                jump_port_rails: true,
                max_expansions: pass2_budget,
                window: None,
            },
            scratch,
        )
    {
        path_coords = Some(pts);
    }

    // Pass 3 (D-005): Obstacle-strict zero-dynamic-penalty admissible A* (w = 1.0, penalties off,
    // un-jumped, raw-obstacle-strict, budget `nx * ny * 4 + 16`) so each reachable `(gx, gy, dir)`
    // state expands at most once and penalty plateaus never trigger obstacle-blind node piercing.
    // Only truly walled-in edges fall through to `OrthogonalStubRouter`.
    if path_coords.is_none()
        && let AStarOutcome::Found(pts) = run_astar(
            ctx,
            start_anchor.gx,
            start_anchor.gy,
            start_anchor.dir,
            goal_anchor.gx,
            goal_anchor.gy,
            goal_anchor.dir,
            AStarPassConfig {
                enforce_inflated: false,
                use_penalties: false,
                weighted_heuristic: false,
                jump_port_rails: false,
                max_expansions: pass3_budget,
                window: None,
            },
            scratch,
        )
    {
        path_coords = Some(pts);
    }

    let path_coords = path_coords?;

    let mut full = Vec::with_capacity(
        prefix.len()
            + start_anchor.bridge.len()
            + path_coords.len()
            + goal_anchor.bridge.len()
            + suffix.len(),
    );
    full.extend_from_slice(&prefix);
    full.extend_from_slice(&start_anchor.bridge);
    for pt in path_coords {
        full.push(pt);
    }
    full.extend_from_slice(&goal_anchor.bridge);
    full.extend_from_slice(&suffix);

    let simplified = simplify_hanan_polyline(&full);
    if simplified.len() >= 2 {
        Some(simplified)
    } else {
        None
    }
}

/// Resolves `pt` onto the Hanan grid, returning an exact grid index when present or the shortest
/// obstacle-clear 1-bend orthogonal bridge to a nearby grid vertex when `pt` was thinned out on
/// `> 160`-coordinate graphs.
fn resolve_grid_anchor(
    pt: [f64; 2],
    dir: Dir,
    is_start: bool,
    grid: &HananGrid,
    obstacles: &[IndexedObstacle<'_>],
    src_id: &str,
    dst_id: &str,
) -> Option<GridAnchor> {
    if let (Some(gx), Some(gy)) = (grid.find_x(pt[0]), grid.find_y(pt[1])) {
        return Some(GridAnchor {
            gx,
            gy,
            dir,
            bridge: Vec::new(),
            inflated_clear: true,
        });
    }

    let nx = grid.nx();
    let ny = grid.ny();
    let ix = grid.xs.partition_point(|&x| x < pt[0]);
    let iy = grid.ys.partition_point(|&y| y < pt[1]);

    let mut x_cands = Vec::with_capacity(2);
    if ix > 0 {
        x_cands.push(ix - 1);
    }
    if ix < nx {
        x_cands.push(ix);
    }
    let mut y_cands = Vec::with_capacity(2);
    if iy > 0 {
        y_cands.push(iy - 1);
    }
    if iy < ny {
        y_cands.push(iy);
    }

    // Prefer inflated-clear bridges first, then raw-clear bridges, minimizing Manhattan length.
    for enforce_inflated in [true, false] {
        let mut best: Option<(u64, usize, usize, u8, GridAnchor)> = None;
        for &gx in &x_cands {
            for &gy in &y_cands {
                let gp = [grid.xs[gx], grid.ys[gy]];
                let dist_q = quantize_cost((gp[0] - pt[0]).abs() + (gp[1] - pt[1]).abs());
                let corners = [[gp[0], pt[1]], [pt[0], gp[1]]];
                for (opt_idx, &corner) in corners.iter().enumerate() {
                    let segs = if is_start {
                        [(pt, corner), (corner, gp)]
                    } else {
                        [(gp, corner), (corner, pt)]
                    };
                    let ok = segs.iter().all(|&(a, b)| {
                        points_close(a, b)
                            || segment_clear_of_obstacles(
                                a,
                                b,
                                obstacles,
                                src_id,
                                dst_id,
                                enforce_inflated,
                            )
                    });
                    if !ok {
                        continue;
                    }

                    let d0 = Dir::from_delta(segs[0].0, segs[0].1);
                    let d1 = Dir::from_delta(segs[1].0, segs[1].1);

                    let new_dir = if is_start {
                        let first_move = if d0 != Dir::None { d0 } else { d1 };
                        if dir != Dir::None && first_move == dir.opposite() {
                            continue;
                        }
                        if d1 != Dir::None {
                            d1
                        } else if d0 != Dir::None {
                            d0
                        } else {
                            dir
                        }
                    } else {
                        let last_move = if d1 != Dir::None { d1 } else { d0 };
                        if dir != Dir::None && last_move == dir.opposite() {
                            continue;
                        }
                        if d0 != Dir::None {
                            d0
                        } else if d1 != Dir::None {
                            d1
                        } else {
                            dir
                        }
                    };

                    let mut bridge = Vec::with_capacity(2);
                    if !points_close(corner, pt) && !points_close(corner, gp) {
                        bridge.push(corner);
                    }
                    let key = (dist_q, gx, gy, opt_idx as u8);
                    if best.as_ref().is_none_or(|b| key < (b.0, b.1, b.2, b.3)) {
                        best = Some((
                            dist_q,
                            gx,
                            gy,
                            opt_idx as u8,
                            GridAnchor {
                                gx,
                                gy,
                                dir: new_dir,
                                bridge,
                                inflated_clear: enforce_inflated,
                            },
                        ));
                    }
                }
            }
        }
        if let Some((_, _, _, _, anchor)) = best {
            return Some(anchor);
        }
    }

    None
}

/// Exact admissible minimum-bend lower bound from `(gx, gy, cur_dir)` to `(goal_gx, goal_gy)`
/// exiting in `exit_dir` (forbidding 180-degree reversal into `exit_dir.opposite()`).
#[inline]
fn min_bends_lb(
    gx: usize,
    gy: usize,
    cur_dir: Dir,
    goal_gx: usize,
    goal_gy: usize,
    exit_dir: Dir,
) -> u64 {
    let need_x = gx != goal_gx;
    let need_y = gy != goal_gy;
    match (need_x, need_y) {
        (false, false) => {
            if cur_dir == Dir::None || exit_dir == Dir::None || cur_dir == exit_dir {
                0
            } else if cur_dir == exit_dir.opposite() {
                2
            } else {
                1
            }
        }
        (true, false) => {
            let need = if goal_gx > gx { Dir::East } else { Dir::West };
            collinear_min_bends(cur_dir, need, exit_dir)
        }
        (false, true) => {
            let need = if goal_gy > gy { Dir::South } else { Dir::North };
            collinear_min_bends(cur_dir, need, exit_dir)
        }
        (true, true) => {
            let dx_dir = if goal_gx > gx { Dir::East } else { Dir::West };
            let dy_dir = if goal_gy > gy { Dir::South } else { Dir::North };
            let aligned_start = cur_dir == Dir::None || cur_dir == dx_dir || cur_dir == dy_dir;
            let aligned_end = exit_dir == Dir::None || exit_dir == dx_dir || exit_dir == dy_dir;
            if !aligned_start || !aligned_end || (cur_dir != Dir::None && cur_dir == exit_dir) {
                2
            } else {
                1
            }
        }
    }
}

#[inline]
fn collinear_min_bends(cur_dir: Dir, need: Dir, exit_dir: Dir) -> u64 {
    let start_bends = if cur_dir == Dir::None || cur_dir == need {
        0
    } else if cur_dir == need.opposite() {
        2
    } else {
        1
    };
    let end_bends = if exit_dir == Dir::None || exit_dir == need {
        0
    } else if exit_dir == need.opposite() {
        2
    } else {
        1
    };
    start_bends + end_bends
}

#[inline]
fn compute_heuristic(
    grid: &HananGrid,
    cur: (usize, usize, Dir),
    goal: (usize, usize, Dir),
    bend_weight: u64,
    weighted: bool,
) -> u64 {
    let (gx, gy, dir) = cur;
    let (goal_gx, goal_gy, exit_dir) = goal;
    let dist_q = grid.manhattan_q(gx, gy, goal_gx, goal_gy);
    let bends_lb = min_bends_lb(gx, gy, dir, goal_gx, goal_gy, exit_dir);
    let h = dist_q.saturating_add(bends_lb.saturating_mul(bend_weight));
    if weighted {
        // Overflow-safe exact `(5 * h) / 4` (weight `w = 1.25`).
        (h / 4).saturating_mul(5).saturating_add(((h % 4) * 5) / 4)
    } else {
        h
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Inner A* solver takes flat grid anchor coordinates and borrowed context for zero-allocation search."
)]
fn run_astar(
    ctx: &AStarContext<'_>,
    start_gx: usize,
    start_gy: usize,
    start_dir: Dir,
    goal_gx: usize,
    goal_gy: usize,
    exit_dir: Dir,
    pass: AStarPassConfig,
    scratch: &mut AStarScratch,
) -> AStarOutcome {
    scratch.reset();

    let grid = ctx.grid;
    let obs_map = ctx.obs_map;
    let penalties = ctx.penalties;
    let weights = ctx.weights;

    let obs_ctx = EdgeObstacleCtx {
        grid,
        obstacles: ctx.obstacles,
        src_id: ctx.req.source.node_id.as_str(),
        dst_id: ctx.req.target.node_id.as_str(),
        src_is_center: ctx.prep.s_side == PortSide::Center,
        dst_is_center: ctx.prep.t_side == PortSide::Center,
        enforce_inflated: pass.enforce_inflated,
    };

    let (min_gx, max_gx, min_gy, max_gy) = match pass.window {
        Some(w) => (w.min_gx, w.max_gx, w.min_gy, w.max_gy),
        None => (
            0,
            grid.nx().saturating_sub(1),
            0,
            grid.ny().saturating_sub(1),
        ),
    };

    let goal_state = scratch.goal_state_id();

    let start_state = scratch.state_id(start_gx, start_gy, start_dir);
    let h0 = compute_heuristic(
        grid,
        (start_gx, start_gy, start_dir),
        (goal_gx, goal_gy, exit_dir),
        weights.bend,
        pass.weighted_heuristic,
    );
    scratch.set_g(start_state, 0, NO_PARENT);
    scratch.heap.push(Reverse(HeapEntry::new(
        h0, 0, 0, start_gx, start_gy, start_dir, false,
    )));

    let mut expansions = 0usize;

    while let Some(Reverse(cur)) = scratch.heap.pop() {
        let cur_g = cur.g_score();
        if cur.is_goal() {
            if cur_g > scratch.get_g(goal_state) {
                continue;
            }
            return AStarOutcome::Found(reconstruct_path(scratch, grid, goal_state));
        }

        let gx = cur.gx();
        let gy = cur.gy();
        let cur_dir = cur.dir();
        let cur_state = scratch.state_id(gx, gy, cur_dir);

        if cur_g > scratch.get_g(cur_state) {
            continue;
        }

        expansions += 1;
        if expansions > pass.max_expansions {
            return AStarOutcome::Exhausted;
        }

        let cur_bends = cur.bends();

        // Check goal arrival -> transition into virtual goal state accounting for final bend.
        if gx == goal_gx && gy == goal_gy {
            let forbidden_entry = exit_dir != Dir::None && cur_dir == exit_dir.opposite();
            if !forbidden_entry {
                let term_bend =
                    if cur_dir != Dir::None && exit_dir != Dir::None && cur_dir != exit_dir {
                        weights.bend
                    } else {
                        0
                    };
                let final_g = cur_g.saturating_add(term_bend);
                if final_g < scratch.get_g(goal_state) {
                    scratch.set_g(goal_state, final_g, cur_state as u32);
                    scratch.heap.push(Reverse(HeapEntry::new(
                        final_g,
                        final_g,
                        cur_bends + u32::from(term_bend > 0),
                        gx,
                        gy,
                        cur_dir,
                        true,
                    )));
                }
            }
        }

        // Charge vertex crossing penalty when passing straight OR turning through a vertex
        // occupied perpendicularly by an existing straight segment (P3-2).
        let vertex_cross_cost = if pass.use_penalties && cur_dir != Dir::None {
            penalties.vertex_crossing_penalty(gx, gy, cur_dir, weights.crossing)
        } else {
            0
        };

        for next_dir in [Dir::East, Dir::West, Dir::South, Dir::North] {
            // Never immediately reverse 180 degrees.
            if cur_dir != Dir::None && next_dir == cur_dir.opposite() {
                continue;
            }

            // Advance 1 step (or jump straight across non-highway rails until hitting a global
            // highway, an obstacle boundary face, an obstacle wall, or the start/goal/window rail).
            let (mut cx, mut cy) = (gx, gy);
            let mut accum_cost = 0u64;
            let mut moved = false;

            loop {
                let (next_cx, next_cy, sub_blocked, edge_len_q, dyn_extra, soft_clear) =
                    match next_dir {
                        Dir::East => {
                            if cx >= max_gx {
                                break;
                            }
                            let b = obs_map.is_h_blocked(cx, cy, &obs_ctx);
                            let len = grid.dx_q[cx];
                            let extra = if pass.use_penalties {
                                penalties.h_edge_penalty(cx, cy)
                            } else {
                                0
                            };
                            let soft = if pass.use_penalties {
                                obs_map.h_soft_clearance_penalty(cx, cy, len, pass.enforce_inflated)
                            } else {
                                0
                            };
                            (cx + 1, cy, b, len, extra, soft)
                        }
                        Dir::West => {
                            if cx <= min_gx {
                                break;
                            }
                            let b = obs_map.is_h_blocked(cx - 1, cy, &obs_ctx);
                            let len = grid.dx_q[cx - 1];
                            let extra = if pass.use_penalties {
                                penalties.h_edge_penalty(cx - 1, cy)
                            } else {
                                0
                            };
                            let soft = if pass.use_penalties {
                                obs_map.h_soft_clearance_penalty(
                                    cx - 1,
                                    cy,
                                    len,
                                    pass.enforce_inflated,
                                )
                            } else {
                                0
                            };
                            (cx - 1, cy, b, len, extra, soft)
                        }
                        Dir::South => {
                            if cy >= max_gy {
                                break;
                            }
                            let b = obs_map.is_v_blocked(cx, cy, &obs_ctx);
                            let len = grid.dy_q[cy];
                            let extra = if pass.use_penalties {
                                penalties.v_edge_penalty(cx, cy)
                            } else {
                                0
                            };
                            let soft = if pass.use_penalties {
                                obs_map.v_soft_clearance_penalty(cx, cy, len, pass.enforce_inflated)
                            } else {
                                0
                            };
                            (cx, cy + 1, b, len, extra, soft)
                        }
                        Dir::North => {
                            if cy <= min_gy {
                                break;
                            }
                            let b = obs_map.is_v_blocked(cx, cy - 1, &obs_ctx);
                            let len = grid.dy_q[cy - 1];
                            let extra = if pass.use_penalties {
                                penalties.v_edge_penalty(cx, cy - 1)
                            } else {
                                0
                            };
                            let soft = if pass.use_penalties {
                                obs_map.v_soft_clearance_penalty(
                                    cx,
                                    cy - 1,
                                    len,
                                    pass.enforce_inflated,
                                )
                            } else {
                                0
                            };
                            (cx, cy - 1, b, len, extra, soft)
                        }
                        Dir::None => break,
                    };

                if sub_blocked {
                    // Stop right before the blocking obstacle if we already moved >= 1 clear cell.
                    break;
                }

                // Charge straight crossing penalty on skipped intermediate vertices.
                if moved && pass.use_penalties {
                    accum_cost = accum_cost.saturating_add(penalties.vertex_crossing_penalty(
                        cx,
                        cy,
                        next_dir,
                        weights.crossing,
                    ));
                }

                if !ctx.frame_costs.frames.is_empty() {
                    accum_cost = accum_cost.saturating_add(quantize_cost(ctx.frame_costs.cost(
                        [grid.xs[cx], grid.ys[cy]],
                        [grid.xs[next_cx], grid.ys[next_cy]],
                    )));
                }
                accum_cost = accum_cost
                    .saturating_add(edge_len_q)
                    .saturating_add(dyn_extra)
                    .saturating_add(soft_clear);
                cx = next_cx;
                cy = next_cy;
                moved = true;

                if !pass.jump_port_rails {
                    break;
                }

                let stop = match next_dir {
                    Dir::East | Dir::West => {
                        obs_map.stop_h[cy * obs_map.nx + cx]
                            || cx == start_gx
                            || cx == goal_gx
                            || cx == min_gx
                            || cx == max_gx
                    }
                    Dir::South | Dir::North => {
                        obs_map.stop_v[cx * obs_map.ny + cy]
                            || cy == start_gy
                            || cy == goal_gy
                            || cy == min_gy
                            || cy == max_gy
                    }
                    Dir::None => true,
                };
                if stop {
                    break;
                }
            }

            if !moved {
                continue;
            }

            let nx_i = cx;
            let ny_i = cy;

            let is_bend = cur_dir != Dir::None && cur_dir != next_dir;
            let bend_cost = if is_bend { weights.bend } else { 0 };

            let step_cost = accum_cost
                .saturating_add(bend_cost)
                .saturating_add(vertex_cross_cost);

            let next_g = cur_g.saturating_add(step_cost);
            let next_state = scratch.state_id(nx_i, ny_i, next_dir);
            if next_g < scratch.get_g(next_state) {
                scratch.set_g(next_state, next_g, cur_state as u32);
                let h = compute_heuristic(
                    grid,
                    (nx_i, ny_i, next_dir),
                    (goal_gx, goal_gy, exit_dir),
                    weights.bend,
                    pass.weighted_heuristic,
                );
                scratch.heap.push(Reverse(HeapEntry::new(
                    next_g.saturating_add(h),
                    next_g,
                    cur_bends + u32::from(is_bend),
                    nx_i,
                    ny_i,
                    next_dir,
                    false,
                )));
            }
        }
    }

    AStarOutcome::Unreachable
}

// Move a short interior stair to either adjacent bend. Compare the resulting
// simplified polyline, since coalescing a rail can create a new proper crossing.
fn simplify_steps(
    mut path: Vec<[f64; 2]>,
    prep: &PreparedRequest,
    obstacles: &[IndexedObstacle<'_>],
    frames: &FrameCosts,
    routed: &[Vec<[f64; 2]>],
    bend: f64,
) -> Vec<[f64; 2]> {
    let length = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() + (a[1] - b[1]).abs();
    let cost = |pts: &[[f64; 2]]| {
        pts.windows(2)
            .map(|w| length(w[0], w[1]) + frames.cost(w[0], w[1]))
            .sum::<f64>()
            + bend * pts.len().saturating_sub(2) as f64
    };
    let clearance = |pts: &[[f64; 2]], obs: &IndexedObstacle<'_>| {
        let [x0, y0, x1, y1] = obs.raw;
        pts.windows(2)
            .map(|w| {
                let [a, b] = [w[0], w[1]];
                let dx = (x0 - a[0].max(b[0])).max(a[0].min(b[0]) - x1).max(0.0);
                let dy = (y0 - a[1].max(b[1])).max(a[1].min(b[1]) - y1).max(0.0);
                dx.max(dy)
            })
            .fold(obs.pad, f64::min)
    };
    let frame_gap = |pts: &[[f64; 2]], rect: Rect2D| {
        pts.windows(2)
            .map(|w| frame_proximity(w[0], w[1], rect))
            .filter(|&(length, _)| length > EPS)
            .map(|(_, gap)| gap)
            .fold(frames.band, f64::min)
    };
    // Bound both the number of candidate moves and the length of each validation.
    if path.len() < 4 || path.len() > 64 {
        return path;
    }
    for _ in 0..4 {
        let mut best = None;
        let mut best_cost = cost(&path);
        for (i, w) in path
            .windows(4)
            .enumerate()
            .filter(|(_, w)| length(w[1], w[2]) <= 10.0)
            .take(8)
        {
            for corner in [[w[0][0], w[3][1]], [w[3][0], w[0][1]]] {
                let mut candidate = path.clone();
                candidate.splice(i + 1..i + 3, [corner]);
                let next = simplify_hanan_polyline(&candidate);
                let n = next.len();
                let score = cost(&next);
                if n < 2
                    || score + EPS >= best_cost
                    || next.first() != path.first()
                    || next.last() != path.last()
                    || Dir::from_delta(next[0], next[1]) != Dir::from_delta(path[0], path[1])
                    || Dir::from_delta(next[n - 1], next[n - 2])
                        != Dir::from_delta(path[path.len() - 1], path[path.len() - 2])
                    || length(next[0], next[1]) + EPS < length(prep.p_src, prep.s_branch)
                    || length(next[n - 1], next[n - 2]) + EPS < length(prep.p_dst, prep.t_branch)
                {
                    continue;
                }
                if frames
                    .frames
                    .iter()
                    .any(|&(rect, _)| frame_gap(&next, rect) + EPS < frame_gap(&path, rect))
                    || obstacles.iter().any(|o| {
                        next.windows(2)
                            .any(|s| ortho_segment_intersects_rect_interior(s[0], s[1], o.raw))
                            || clearance(&next, o) + EPS < clearance(&path, o)
                    })
                {
                    continue;
                }
                if next
                    .windows(2)
                    .filter(|s| !path.windows(2).any(|old| old == *s))
                    .any(|s| {
                        routed.iter().flat_map(|p| p.windows(2)).any(|t| {
                            segments_properly_cross(s[0], s[1], t[0], t[1])
                                || shared_rail(s[0], s[1], t[0], t[1]) > EPS
                        })
                    })
                {
                    continue;
                }
                best_cost = score;
                best = Some(next);
            }
        }
        let Some(next) = best else { break };
        path = next;
    }
    path
}

/// Deterministic Hanan-local orthogonal cleanup: removes non-finite points, consecutive
/// duplicates, forward-collinear vertices, AND 180-degree zero-width reversal spurs
/// (`p0 -> p1 -> p2` folding back onto `p0 -> p1`) while preserving source/target endpoints.
fn simplify_hanan_polyline(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(points.len());
    for &pt in points {
        if !is_finite_point(pt) {
            continue;
        }
        loop {
            if let Some(&last) = out.last()
                && points_close(last, pt)
            {
                break;
            }
            if out.len() >= 2 {
                let p0 = out[out.len() - 2];
                let p1 = out[out.len() - 1];
                if is_collinear_any(p0, p1, pt) {
                    out.pop();
                    continue;
                }
            }
            out.push(pt);
            break;
        }
    }
    out
}

fn is_collinear_any(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> bool {
    let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
    let d2 = [p2[0] - p1[0], p2[1] - p1[1]];
    let len1 = hypot(d1[0], d1[1]);
    let len2 = hypot(d2[0], d2[1]);
    if len1 <= EPS || len2 <= EPS {
        return true;
    }
    let cross_norm = (d1[0] * d2[1] - d1[1] * d2[0]) / (len1 * len2);
    cross_norm.abs() <= EPS
}

fn reconstruct_path(scratch: &AStarScratch, grid: &HananGrid, goal_state: usize) -> Vec<[f64; 2]> {
    let mut rev_pts: Vec<[f64; 2]> = Vec::new();
    let mut cur = scratch.parent[goal_state];
    while cur != NO_PARENT {
        let state = cur as usize;
        let vertex = state / 5;
        let gy = vertex / scratch.nx;
        let gx = vertex % scratch.nx;
        rev_pts.push([grid.xs[gx], grid.ys[gy]]);
        cur = scratch.parent[state];
    }
    rev_pts.reverse();
    rev_pts
}

fn ensure_valid_polyline(
    poly: Vec<[f64; 2]>,
    req: &RouteRequest,
    prep: &PreparedRequest,
    fallback_router: &OrthogonalStubRouter,
    cfg: &RouteConfig,
) -> Vec<[f64; 2]> {
    let clean = simplify_hanan_polyline(&poly);
    let min_len = if points_close(prep.p_src, prep.p_dst) {
        1
    } else {
        2
    };
    let all_finite = clean.iter().all(|&p| is_finite_point(p));
    let all_ortho = !req.prefer_orthogonal
        || clean
            .windows(2)
            .all(|w| (w[1][0] - w[0][0]).abs() <= EPS || (w[1][1] - w[0][1]).abs() <= EPS);

    if clean.len() >= min_len && all_finite && all_ortho {
        return clean;
    }

    let fb = fallback_router.route_all(&[], std::slice::from_ref(req), cfg);
    fb.into_iter()
        .next()
        .map_or_else(|| vec![prep.p_src, prep.p_dst], |e| e.points)
}

/// Selects the midpoint of the longest obstacle-clear, crossing-free straight interior segment,
/// falling back to [`midpoint_label_anchor`] when no segment qualifies.
fn select_label_anchor(
    edge_idx: usize,
    polylines: &[Vec<[f64; 2]>],
    obstacles: &[IndexedObstacle<'_>],
) -> [f64; 2] {
    let pts = &polylines[edge_idx];
    if pts.len() < 2 {
        return midpoint_label_anchor(pts);
    }

    let seg_count = pts.len() - 1;
    // Tuple: (clear_raw, clear_inflated, no_crossings, is_interior, quantized_len, Reverse(seg_idx))
    let mut best_key: Option<(bool, bool, bool, bool, u64, Reverse<usize>)> = None;
    let mut best_mid: Option<[f64; 2]> = None;

    for seg_idx in 0..seg_count {
        let a = pts[seg_idx];
        let b = pts[seg_idx + 1];
        let len = hypot(b[0] - a[0], b[1] - a[1]);
        if len <= EPS {
            continue;
        }
        let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
        let is_interior = seg_count >= 3 && seg_idx > 0 && seg_idx + 1 < seg_count;

        let clear_raw = obstacles.iter().all(|obs| {
            !point_in_rect(mid, obs.raw) && !ortho_segment_intersects_rect_interior(a, b, obs.raw)
        });
        let clear_inflated = obstacles
            .iter()
            .all(|obs| !point_in_rect(mid, obs.inflated));

        let ax0 = a[0].min(b[0]);
        let ax1 = a[0].max(b[0]);
        let ay0 = a[1].min(b[1]);
        let ay1 = a[1].max(b[1]);

        let mut has_crossing = false;
        'outer: for (other_idx, other_pts) in polylines.iter().enumerate() {
            if other_idx == edge_idx || other_pts.len() < 2 {
                continue;
            }
            for other_seg in other_pts.windows(2) {
                let bx0 = other_seg[0][0].min(other_seg[1][0]);
                let bx1 = other_seg[0][0].max(other_seg[1][0]);
                let by0 = other_seg[0][1].min(other_seg[1][1]);
                let by1 = other_seg[0][1].max(other_seg[1][1]);
                if ax1 < bx0 - EPS || bx1 < ax0 - EPS || ay1 < by0 - EPS || by1 < ay0 - EPS {
                    continue;
                }
                if segments_properly_cross(a, b, other_seg[0], other_seg[1]) {
                    has_crossing = true;
                    break 'outer;
                }
            }
        }

        let key = (
            clear_raw,
            clear_inflated,
            !has_crossing,
            is_interior,
            quantize_cost(len),
            Reverse(seg_idx),
        );
        if best_key.is_none_or(|bk| key > bk) {
            best_key = Some(key);
            best_mid = Some(mid);
        }
    }

    best_mid.unwrap_or_else(|| midpoint_label_anchor(pts))
}

#[inline]
fn point_in_rect(pt: [f64; 2], rect: [f64; 4]) -> bool {
    pt[0] >= rect[0] - EPS
        && pt[0] <= rect[2] + EPS
        && pt[1] >= rect[1] - EPS
        && pt[1] <= rect[3] + EPS
}

#[inline]
fn quantize_cost(val: f64) -> u64 {
    if !val.is_finite() || val <= 0.0 {
        0
    } else {
        (val * COST_SCALE).round().min(MAX_QUANTIZED_COST) as u64
    }
}

#[inline]
fn quantize_signed(val: f64) -> i64 {
    if !val.is_finite() {
        0
    } else {
        (val * COST_SCALE)
            .round()
            .clamp(i64::MIN as f64, i64::MAX as f64) as i64
    }
}

#[cfg(test)]
mod tests {
    use sculta_core::lint::Rect2D;

    use crate::hanan::{
        HananAStarRouter, HananRouterConfig, ortho_segment_intersects_rect_interior,
    };
    use crate::{
        EPS, EdgeRouter, Obstacle, PortAnchor, PortSide, RouteConfig, RouteRequest, is_finite_point,
    };

    fn anchor(node_id: &str, side: PortSide, point: [f64; 2]) -> PortAnchor {
        PortAnchor {
            node_id: node_id.to_owned(),
            port_name: side.as_str().to_owned(),
            point,
            normal: side.outward_normal(),
        }
    }

    fn req(
        id: &str,
        source: PortAnchor,
        target: PortAnchor,
        prefer_orthogonal: bool,
    ) -> RouteRequest {
        RouteRequest {
            id: id.to_owned(),
            source,
            target,
            label: None,
            prefer_orthogonal,
        }
    }

    fn assert_strictly_orthogonal(points: &[[f64; 2]]) {
        assert!(points.len() >= 2, "expected >= 2 points, got {points:?}");
        for &pt in points {
            assert!(is_finite_point(pt), "non-finite point in {points:?}");
        }
        for seg in points.windows(2) {
            let dx = (seg[1][0] - seg[0][0]).abs();
            let dy = (seg[1][1] - seg[0][1]).abs();
            assert!(
                dx <= EPS || dy <= EPS,
                "segment {seg:?} is not orthogonal in {points:?}"
            );
        }
    }

    fn interior_collinear_overlap(a: &[[f64; 2]], b: &[[f64; 2]]) -> bool {
        if a.len() < 2 || b.len() < 2 {
            return false;
        }
        let a_segs: Vec<[[f64; 2]; 2]> = a.windows(2).map(|w| [w[0], w[1]]).collect();
        let b_segs: Vec<[[f64; 2]; 2]> = b.windows(2).map(|w| [w[0], w[1]]).collect();

        let a_slice = if a_segs.len() >= 3 {
            &a_segs[1..(a_segs.len() - 1)]
        } else {
            &a_segs[..]
        };
        let b_slice = if b_segs.len() >= 3 {
            &b_segs[1..(b_segs.len() - 1)]
        } else {
            &b_segs[..]
        };

        for &sa in a_slice {
            for &sb in b_slice {
                let sa_h = (sa[0][1] - sa[1][1]).abs() <= EPS;
                let sb_h = (sb[0][1] - sb[1][1]).abs() <= EPS;
                if sa_h && sb_h && (sa[0][1] - sb[0][1]).abs() <= EPS {
                    let lo = sa[0][0].min(sa[1][0]).max(sb[0][0].min(sb[1][0]));
                    let hi = sa[0][0].max(sa[1][0]).min(sb[0][0].max(sb[1][0]));
                    if hi - lo > EPS {
                        return true;
                    }
                }
                let sa_v = (sa[0][0] - sa[1][0]).abs() <= EPS;
                let sb_v = (sb[0][0] - sb[1][0]).abs() <= EPS;
                if sa_v && sb_v && (sa[0][0] - sb[0][0]).abs() <= EPS {
                    let lo = sa[0][1].min(sa[1][1]).max(sb[0][1].min(sb[1][1]));
                    let hi = sa[0][1].max(sa[1][1]).min(sb[0][1].max(sb[1][1]));
                    if hi - lo > EPS {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[test]
    fn solid_and_permeable_frames_respect_ancestry_in_one_batch() {
        use crate::{FrameClass, RouteFrame};
        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();
        let a = req(
            "external",
            anchor("a", PortSide::East, [0., 0.]),
            anchor("b", PortSide::West, [260., 0.]),
            true,
        );
        let b = req(
            "exit",
            anchor("child", PortSide::Center, [130., 10.]),
            anchor("c", PortSide::West, [260., 10.]),
            true,
        );
        for class in [FrameClass::Solid, FrameClass::Permeable] {
            let frame = RouteFrame {
                id: "body",
                rect: Rect2D::new(60., -20., 200., 20.),
                class,
                descendants: ["child"].into_iter().collect(),
            };
            let result = router.route_all_constrained(&[], &[a.clone(), b.clone()], &cfg, &[frame]);
            assert!(
                result[0]
                    .points
                    .windows(2)
                    .all(|s| !ortho_segment_intersects_rect_interior(
                        s[0],
                        s[1],
                        [60., -20., 200., 20.]
                    ))
            );
            assert_eq!(result[1].points, [[130., 10.], [260., 10.]]);
        }
    }

    #[test]
    fn step_cleanup_preserves_narrow_chicanes_and_foreign_rails() {
        let r = req(
            "step",
            anchor("a", PortSide::East, [0., 0.]),
            anchor("b", PortSide::West, [100., 0.]),
            true,
        );
        let prep = super::prepare_requests(std::slice::from_ref(&r), &[], 10., 18., 8., &[]);
        let frames = super::FrameCosts::new(&[], &r, 10.);
        let step = vec![
            [0., 0.],
            [30., 0.],
            [30., 6.49],
            [70., 6.49],
            [70., 0.],
            [100., 0.],
        ];
        let simplify = |obs: &[Obstacle], rails: &[Vec<[f64; 2]>]| {
            super::simplify_steps(
                step.clone(),
                &prep[0],
                &super::index_obstacles(obs, 0.),
                &frames,
                rails,
                12.,
            )
        };
        assert_eq!(simplify(&[], &[]), [[0., 0.], [100., 0.]]);
        for rect in [
            Rect2D::new(40., -2., 60., 2.),
            Rect2D::new(40., -6., 60., -2.),
        ] {
            assert_eq!(
                simplify(
                    &[Obstacle {
                        id: "wall".into(),
                        rect,
                        margin: 4.
                    }],
                    &[]
                ),
                step
            );
        }
        for rail in [vec![[50., -2.], [50., 2.]], vec![[40., 0.], [60., 0.]]] {
            assert_eq!(simplify(&[], &[rail]), step);
        }
    }

    #[test]
    fn config_defaults_match_spec() {
        let cfg = HananRouterConfig::default();
        assert_eq!(cfg.bus_spacing, 8.0);
        assert_eq!(cfg.overlap_penalty, 500.0);
        assert_eq!(cfg.channel_crowding_penalty, 12.0);
        assert_eq!(cfg.max_expansions, 16_384);
    }

    #[test]
    fn routes_cleanly_around_blocking_obstacle_with_clearance() {
        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        let obstacles = vec![
            Obstacle {
                id: "a".to_owned(),
                rect: Rect2D::new(0.0, 80.0, 80.0, 140.0),
                margin: 10.0,
            },
            Obstacle {
                id: "blocker".to_owned(),
                rect: Rect2D::new(150.0, 60.0, 230.0, 160.0),
                margin: 10.0,
            },
            Obstacle {
                id: "b".to_owned(),
                rect: Rect2D::new(300.0, 80.0, 380.0, 140.0),
                margin: 10.0,
            },
        ];

        let requests = vec![req(
            "e1",
            anchor("a", PortSide::East, [80.0, 110.0]),
            anchor("b", PortSide::West, [300.0, 110.0]),
            true,
        )];

        let routed = router.route_all(&obstacles, &requests, &cfg);
        assert_eq!(routed.len(), 1);
        let pts = &routed[0].points;
        assert_strictly_orthogonal(pts);
        assert!(routed[0].bends >= 2, "must bend around blocker: {pts:?}");

        let blocker_raw = [150.0, 60.0, 230.0, 160.0];
        let blocker_inflated = [140.0, 50.0, 240.0, 170.0];
        for seg in pts.windows(2) {
            assert!(
                !ortho_segment_intersects_rect_interior(seg[0], seg[1], blocker_raw),
                "segment {seg:?} pierced raw blocker in {pts:?}"
            );
            assert!(
                !ortho_segment_intersects_rect_interior(seg[0], seg[1], blocker_inflated),
                "segment {seg:?} violated blocker clearance in {pts:?}"
            );
        }
        // Label anchor should also be clear of the blocker.
        let la = routed[0].label_anchor;
        assert!(
            la[0] < blocker_raw[0]
                || la[0] > blocker_raw[2]
                || la[1] < blocker_raw[1]
                || la[1] > blocker_raw[3],
            "label anchor {la:?} overlaps blocker"
        );
    }

    #[test]
    fn three_parallel_edges_bundle_into_distinct_non_overlapping_lanes() {
        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        let obstacles = vec![
            Obstacle {
                id: "a".to_owned(),
                rect: Rect2D::new(0.0, 60.0, 100.0, 140.0),
                margin: 10.0,
            },
            Obstacle {
                id: "b".to_owned(),
                rect: Rect2D::new(280.0, 60.0, 380.0, 140.0),
                margin: 10.0,
            },
        ];

        let requests = vec![
            req(
                "e1",
                anchor("a", PortSide::East, [100.0, 100.0]),
                anchor("b", PortSide::West, [280.0, 100.0]),
                true,
            ),
            req(
                "e2",
                anchor("a", PortSide::East, [100.0, 100.0]),
                anchor("b", PortSide::West, [280.0, 100.0]),
                true,
            ),
            req(
                "e3",
                anchor("a", PortSide::East, [100.0, 100.0]),
                anchor("b", PortSide::West, [280.0, 100.0]),
                true,
            ),
        ];

        let routed = router.route_all(&obstacles, &requests, &cfg);
        assert_eq!(routed.len(), 3);
        for r in &routed {
            assert_strictly_orthogonal(&r.points);
            assert_eq!(r.crossings, 0, "parallel bus should not cross: {routed:?}");
        }

        // Assert pairwise zero interior collinear overlap across all 3 edges.
        for i in 0..3 {
            for j in (i + 1)..3 {
                assert!(
                    !interior_collinear_overlap(&routed[i].points, &routed[j].points),
                    "parallel edges {i} and {j} share collinear interior lane:\n  {:?}\n  {:?}",
                    routed[i].points,
                    routed[j].points
                );
            }
        }

        // Their label anchors should lie on 3 distinct Y lanes spaced by bus_spacing (8.0).
        let mut ys: Vec<f64> = routed.iter().map(|r| r.label_anchor[1]).collect();
        ys.sort_by(f64::total_cmp);
        assert!((ys[1] - ys[0] - 8.0).abs() <= 1e-2, "ys={ys:?}");
        assert!((ys[2] - ys[1] - 8.0).abs() <= 1e-2, "ys={ys:?}");
    }

    #[test]
    fn crossing_avoidance_detours_when_cheaper_than_crossing() {
        let router = HananAStarRouter::default();
        let cfg = RouteConfig {
            crossing_penalty: 500.0,
            ..RouteConfig::default()
        };

        let obstacles = vec![
            Obstacle {
                id: "left".to_owned(),
                rect: Rect2D::new(40.0, 80.0, 80.0, 120.0),
                margin: 10.0,
            },
            Obstacle {
                id: "right".to_owned(),
                rect: Rect2D::new(140.0, 80.0, 180.0, 120.0),
                margin: 10.0,
            },
            Obstacle {
                id: "top".to_owned(),
                rect: Rect2D::new(90.0, 0.0, 130.0, 40.0),
                margin: 10.0,
            },
            Obstacle {
                id: "bot".to_owned(),
                rect: Rect2D::new(90.0, 160.0, 130.0, 200.0),
                margin: 10.0,
            },
        ];

        // Short horizontal edge routes first; vertical edge detours around `left` or `right`
        // rather than paying `crossing_penalty = 500.0`.
        let requests = vec![
            req(
                "horiz",
                anchor("left", PortSide::East, [80.0, 100.0]),
                anchor("right", PortSide::West, [140.0, 100.0]),
                true,
            ),
            req(
                "vert",
                anchor("top", PortSide::South, [110.0, 40.0]),
                anchor("bot", PortSide::North, [110.0, 160.0]),
                true,
            ),
        ];

        let routed = router.route_all(&obstacles, &requests, &cfg);
        assert_eq!(routed.len(), 2);
        assert_strictly_orthogonal(&routed[0].points);
        assert_strictly_orthogonal(&routed[1].points);
        assert_eq!(
            routed[0].crossings, 0,
            "expected detour to eliminate crossing: {routed:?}"
        );
        assert_eq!(routed[1].crossings, 0);
    }

    #[test]
    fn walled_in_port_falls_back_deterministically_to_stub_router() {
        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        // Completely enclose source node `a` inside a sealed box of overlapping wall obstacles.
        let obstacles = vec![
            Obstacle {
                id: "a".to_owned(),
                rect: Rect2D::new(100.0, 100.0, 140.0, 140.0),
                margin: 10.0,
            },
            Obstacle {
                id: "wall_n".to_owned(),
                rect: Rect2D::new(60.0, 60.0, 180.0, 95.0),
                margin: 10.0,
            },
            Obstacle {
                id: "wall_s".to_owned(),
                rect: Rect2D::new(60.0, 145.0, 180.0, 180.0),
                margin: 10.0,
            },
            Obstacle {
                id: "wall_w".to_owned(),
                rect: Rect2D::new(60.0, 60.0, 95.0, 180.0),
                margin: 10.0,
            },
            Obstacle {
                id: "wall_e".to_owned(),
                rect: Rect2D::new(145.0, 60.0, 180.0, 180.0),
                margin: 10.0,
            },
            Obstacle {
                id: "b".to_owned(),
                rect: Rect2D::new(300.0, 100.0, 360.0, 140.0),
                margin: 10.0,
            },
        ];

        let requests = vec![req(
            "trapped",
            anchor("a", PortSide::East, [140.0, 120.0]),
            anchor("b", PortSide::West, [300.0, 120.0]),
            true,
        )];

        let run1 = router.route_all(&obstacles, &requests, &cfg);
        let run2 = router.route_all(&obstacles, &requests, &cfg);
        assert_eq!(run1, run2);
        assert_eq!(run1.len(), 1);
        assert_strictly_orthogonal(&run1[0].points);
        assert!(is_finite_point(run1[0].label_anchor));
        assert_eq!(run1[0].points.first().copied(), Some([140.0, 120.0]));
        assert_eq!(run1[0].points.last().copied(), Some([300.0, 120.0]));
    }

    #[test]
    fn repeated_invocations_are_byte_identical() {
        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        let obstacles = vec![
            Obstacle {
                id: "n0".to_owned(),
                rect: Rect2D::new(0.0, 0.0, 90.0, 50.0),
                margin: 10.0,
            },
            Obstacle {
                id: "n1".to_owned(),
                rect: Rect2D::new(150.0, 10.0, 240.0, 60.0),
                margin: 10.0,
            },
            Obstacle {
                id: "n2".to_owned(),
                rect: Rect2D::new(300.0, 0.0, 390.0, 50.0),
                margin: 10.0,
            },
        ];
        let requests = vec![
            req(
                "skip",
                anchor("n0", PortSide::East, [90.0, 25.0]),
                anchor("n2", PortSide::West, [300.0, 25.0]),
                true,
            ),
            req(
                "step1",
                anchor("n0", PortSide::South, [45.0, 50.0]),
                anchor("n1", PortSide::West, [150.0, 35.0]),
                true,
            ),
            req(
                "step2",
                anchor("n1", PortSide::East, [240.0, 35.0]),
                anchor("n2", PortSide::South, [345.0, 50.0]),
                true,
            ),
        ];

        let r1 = router.route_all(&obstacles, &requests, &cfg);
        let r2 = router.route_all(&obstacles, &requests, &cfg);
        assert_eq!(r1, r2);
        let j1 = serde_json::to_string(&r1).expect("serialize routed edges");
        let j2 = serde_json::to_string(&r2).expect("serialize routed edges");
        assert_eq!(j1, j2);
    }

    #[test]
    fn dense_40_node_synthetic_grid_routes_cleanly_and_orthogonally() {
        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        let cols = 8usize;
        let rows = 5usize;
        let node_w = 80.0;
        let node_h = 44.0;
        let col_pitch = 140.0;
        let row_pitch = 96.0;

        let mut obstacles = Vec::with_capacity(cols * rows);
        let mut rects = Vec::with_capacity(cols * rows);
        for r in 0..rows {
            for c in 0..cols {
                let x0 = (c as f64) * col_pitch;
                let y0 = (r as f64) * row_pitch;
                let rect = Rect2D::new(x0, y0, x0 + node_w, y0 + node_h);
                let id = format!("n_{r}_{c}");
                obstacles.push(Obstacle {
                    id,
                    rect,
                    margin: 10.0,
                });
                rects.push(rect);
            }
        }

        let mut requests = Vec::new();
        let mut edge_id = 0usize;
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let src_rect = rects[idx];
                let src_id = format!("n_{r}_{c}");
                // Horizontal neighbor.
                if c + 1 < cols {
                    let dst_rect = rects[r * cols + (c + 1)];
                    requests.push(req(
                        &format!("e_{edge_id}"),
                        anchor(
                            &src_id,
                            PortSide::East,
                            [src_rect.x1, 0.5 * (src_rect.y0 + src_rect.y1)],
                        ),
                        anchor(
                            &format!("n_{r}_{}", c + 1),
                            PortSide::West,
                            [dst_rect.x0, 0.5 * (dst_rect.y0 + dst_rect.y1)],
                        ),
                        true,
                    ));
                    edge_id += 1;
                }
                // Vertical neighbor.
                if r + 1 < rows {
                    let dst_rect = rects[(r + 1) * cols + c];
                    requests.push(req(
                        &format!("e_{edge_id}"),
                        anchor(
                            &src_id,
                            PortSide::South,
                            [0.5 * (src_rect.x0 + src_rect.x1), src_rect.y1],
                        ),
                        anchor(
                            &format!("n_{}_{c}", r + 1),
                            PortSide::North,
                            [0.5 * (dst_rect.x0 + dst_rect.x1), dst_rect.y0],
                        ),
                        true,
                    ));
                    edge_id += 1;
                }
                // Skip-column edge every other node to exercise obstacle avoidance.
                if c + 2 < cols && (r + c) % 2 == 0 {
                    let dst_rect = rects[r * cols + (c + 2)];
                    requests.push(req(
                        &format!("e_{edge_id}"),
                        anchor(
                            &src_id,
                            PortSide::East,
                            [src_rect.x1, 0.5 * (src_rect.y0 + src_rect.y1)],
                        ),
                        anchor(
                            &format!("n_{r}_{}", c + 2),
                            PortSide::West,
                            [dst_rect.x0, 0.5 * (dst_rect.y0 + dst_rect.y1)],
                        ),
                        true,
                    ));
                    edge_id += 1;
                }
            }
        }

        assert_eq!(obstacles.len(), 40);
        assert!(requests.len() >= 80);

        let routed = router.route_all(&obstacles, &requests, &cfg);
        assert_eq!(routed.len(), requests.len());

        for (edge, request) in routed.iter().zip(&requests) {
            assert_strictly_orthogonal(&edge.points);
            assert!(is_finite_point(edge.label_anchor));
            // Verify zero raw obstacle piercing for every routed edge.
            for obs in &obstacles {
                if obs.id == request.source.node_id || obs.id == request.target.node_id {
                    continue;
                }
                let raw = [obs.rect.x0, obs.rect.y0, obs.rect.x1, obs.rect.y1];
                for seg in edge.points.windows(2) {
                    assert!(
                        !ortho_segment_intersects_rect_interior(seg[0], seg[1], raw),
                        "edge {} pierced obstacle {} on seg {seg:?}",
                        edge.id,
                        obs.id
                    );
                }
            }
        }
    }

    #[test]
    fn parallel_bus_around_blocking_obstacle_keeps_distinct_clear_lanes() {
        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        let obstacles = vec![
            Obstacle {
                id: "a".to_owned(),
                rect: Rect2D::new(0.0, 60.0, 100.0, 140.0),
                margin: 10.0,
            },
            Obstacle {
                id: "mid".to_owned(),
                rect: Rect2D::new(170.0, 50.0, 230.0, 150.0),
                margin: 10.0,
            },
            Obstacle {
                id: "b".to_owned(),
                rect: Rect2D::new(300.0, 60.0, 400.0, 140.0),
                margin: 10.0,
            },
        ];

        let requests = vec![
            req(
                "bus_0",
                anchor("a", PortSide::East, [100.0, 100.0]),
                anchor("b", PortSide::West, [300.0, 100.0]),
                true,
            ),
            req(
                "bus_1",
                anchor("a", PortSide::East, [100.0, 100.0]),
                anchor("b", PortSide::West, [300.0, 100.0]),
                true,
            ),
            req(
                "bus_2",
                anchor("a", PortSide::East, [100.0, 100.0]),
                anchor("b", PortSide::West, [300.0, 100.0]),
                true,
            ),
        ];

        let routed = router.route_all(&obstacles, &requests, &cfg);
        assert_eq!(routed.len(), 3);
        let mid_raw = [170.0, 50.0, 230.0, 150.0];
        for r in &routed {
            assert_strictly_orthogonal(&r.points);
            for seg in r.points.windows(2) {
                assert!(
                    !ortho_segment_intersects_rect_interior(seg[0], seg[1], mid_raw),
                    "bus edge {} pierced blocker: {:?}",
                    r.id,
                    r.points
                );
            }
        }
        for i in 0..3 {
            for j in (i + 1)..3 {
                assert!(
                    !interior_collinear_overlap(&routed[i].points, &routed[j].points),
                    "detoured bus edges {i} and {j} overlap:\n  {:?}\n  {:?}",
                    routed[i].points,
                    routed[j].points
                );
            }
        }
    }

    #[test]
    fn wrap_around_opposite_ports_never_self_pierces_source_or_target() {
        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        let obstacles = vec![
            Obstacle {
                id: "a".to_owned(),
                rect: Rect2D::new(100.0, 100.0, 180.0, 160.0),
                margin: 10.0,
            },
            Obstacle {
                id: "b".to_owned(),
                rect: Rect2D::new(260.0, 100.0, 340.0, 160.0),
                margin: 10.0,
            },
        ];

        let requests = vec![req(
            "wrap",
            anchor("a", PortSide::West, [100.0, 130.0]),
            anchor("b", PortSide::East, [340.0, 130.0]),
            true,
        )];

        let routed = router.route_all(&obstacles, &requests, &cfg);
        let pts = &routed[0].points;
        assert_strictly_orthogonal(pts);

        let a_raw = [100.0, 100.0, 180.0, 160.0];
        let b_raw = [260.0, 100.0, 340.0, 160.0];
        for seg in pts.windows(2) {
            assert!(
                !ortho_segment_intersects_rect_interior(seg[0], seg[1], a_raw),
                "route self-pierced source A: {pts:?}"
            );
            assert!(
                !ortho_segment_intersects_rect_interior(seg[0], seg[1], b_raw),
                "route self-pierced target B: {pts:?}"
            );
        }
    }

    #[test]
    fn four_bidirectional_parallel_edges_stay_separated() {
        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        let obstacles = vec![
            Obstacle {
                id: "a".to_owned(),
                rect: Rect2D::new(0.0, 60.0, 100.0, 140.0),
                margin: 10.0,
            },
            Obstacle {
                id: "b".to_owned(),
                rect: Rect2D::new(280.0, 60.0, 380.0, 140.0),
                margin: 10.0,
            },
        ];

        let requests = vec![
            req(
                "ab_1",
                anchor("a", PortSide::East, [100.0, 100.0]),
                anchor("b", PortSide::West, [280.0, 100.0]),
                true,
            ),
            req(
                "ba_1",
                anchor("b", PortSide::West, [280.0, 100.0]),
                anchor("a", PortSide::East, [100.0, 100.0]),
                true,
            ),
            req(
                "ab_2",
                anchor("a", PortSide::East, [100.0, 100.0]),
                anchor("b", PortSide::West, [280.0, 100.0]),
                true,
            ),
            req(
                "ba_2",
                anchor("b", PortSide::West, [280.0, 100.0]),
                anchor("a", PortSide::East, [100.0, 100.0]),
                true,
            ),
        ];

        let routed = router.route_all(&obstacles, &requests, &cfg);
        assert_eq!(routed.len(), 4);
        for r in &routed {
            assert_strictly_orthogonal(&r.points);
            assert_eq!(r.crossings, 0, "bidirectional bus crossed: {routed:?}");
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert!(
                    !interior_collinear_overlap(&routed[i].points, &routed[j].points),
                    "bidirectional bus edges {i} and {j} overlap:\n  {:?}\n  {:?}",
                    routed[i].points,
                    routed[j].points
                );
            }
        }
    }

    #[test]
    fn narrow_corridor_routes_via_raw_pass_without_piercing_obstacles() {
        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        // Two obstacles separated by only 14px (< 2 * clearance = 20px), flanked by wide wings
        // so going through the 14px gap is much cheaper than going around.
        let obstacles = vec![
            Obstacle {
                id: "left_wall".to_owned(),
                rect: Rect2D::new(0.0, 80.0, 193.0, 140.0),
                margin: 10.0,
            },
            Obstacle {
                id: "right_wall".to_owned(),
                rect: Rect2D::new(207.0, 80.0, 400.0, 140.0),
                margin: 10.0,
            },
        ];

        let requests = vec![req(
            "squeeze",
            anchor("src", PortSide::South, [200.0, 20.0]),
            anchor("dst", PortSide::North, [200.0, 200.0]),
            true,
        )];

        let routed = router.route_all(&obstacles, &requests, &cfg);
        let pts = &routed[0].points;
        assert_strictly_orthogonal(pts);
        for obs in &obstacles {
            let raw = [obs.rect.x0, obs.rect.y0, obs.rect.x1, obs.rect.y1];
            for seg in pts.windows(2) {
                assert!(
                    !ortho_segment_intersects_rect_interior(seg[0], seg[1], raw),
                    "route pierced narrow-corridor wall {}: {pts:?}",
                    obs.id
                );
            }
        }
    }

    #[test]
    fn exhausted_expansion_budget_and_non_finite_config_fall_back_safely() {
        let tiny_budget = HananAStarRouter {
            config: HananRouterConfig {
                max_expansions: 1,
                ..HananRouterConfig::default()
            },
        };
        let obstacles = vec![Obstacle {
            id: "blk".to_owned(),
            rect: Rect2D::new(140.0, 50.0, 220.0, 150.0),
            margin: 10.0,
        }];
        let requests = vec![req(
            "e1",
            anchor("a", PortSide::East, [80.0, 100.0]),
            anchor("b", PortSide::West, [280.0, 100.0]),
            true,
        )];
        let out = tiny_budget.route_all(&obstacles, &requests, &RouteConfig::default());
        assert_eq!(out.len(), 1);
        assert_strictly_orthogonal(&out[0].points);
        assert!(is_finite_point(out[0].label_anchor));

        let bad_router = HananAStarRouter {
            config: HananRouterConfig {
                bus_spacing: f64::NAN,
                overlap_penalty: f64::INFINITY,
                channel_crowding_penalty: -5.0,
                max_expansions: 100,
            },
        };
        let bad_cfg = RouteConfig {
            clearance: f64::NAN,
            stub_len: -10.0,
            bend_penalty: f64::NEG_INFINITY,
            crossing_penalty: f64::NAN,
        };
        let bad_out = bad_router.route_all(&obstacles, &requests, &bad_cfg);
        assert_eq!(bad_out.len(), 1);
        assert_strictly_orthogonal(&bad_out[0].points);
        assert!(is_finite_point(bad_out[0].label_anchor));
    }

    #[test]
    fn grid_axis_cap_stays_within_160_on_large_obstacle_sets() {
        use crate::hanan::{MAX_GRID_AXIS, build_hanan_grid, index_obstacles, prepare_requests};

        let mut obstacles = Vec::with_capacity(180);
        for i in 0..180 {
            let x = (i as f64) * 37.0;
            let y = (i as f64) * 29.0;
            obstacles.push(Obstacle {
                id: format!("o_{i}"),
                rect: Rect2D::new(x, y, x + 20.0, y + 16.0),
                margin: 6.0,
            });
        }
        let indexed = index_obstacles(&obstacles, 6.0);
        let reqs = vec![req(
            "diag_span",
            anchor("o_0", PortSide::East, [20.0, 8.0]),
            anchor("o_179", PortSide::West, [179.0 * 37.0, 179.0 * 29.0 + 8.0]),
            true,
        )];
        let prepared = prepare_requests(&reqs, &indexed, 6.0, 12.0, 8.0, &[]);
        let grid = build_hanan_grid(&indexed, &prepared, 6.0, 12.0, 8.0, &[]);
        assert!(grid.nx() <= MAX_GRID_AXIS, "nx={} > 160", grid.nx());
        assert!(grid.ny() <= MAX_GRID_AXIS, "ny={} > 160", grid.ny());
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    fn jittered_dense_case(
        seed: u64,
        n_nodes: usize,
        n_edges: usize,
    ) -> (Vec<Obstacle>, Vec<RouteRequest>) {
        let mut r = Lcg(seed);
        let cols = 8usize;
        let mut obstacles = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            let c = i % cols;
            let rr = i / cols;
            let x0 = c as f64 * 150.0 + r.next() * 30.0;
            let y0 = rr as f64 * 110.0 + r.next() * 25.0;
            let w = 60.0 + r.next() * 40.0;
            let h = 30.0 + r.next() * 30.0;
            obstacles.push(Obstacle {
                id: format!("n{i}"),
                rect: Rect2D::new(x0, y0, x0 + w, y0 + h),
                margin: 10.0,
            });
        }
        let mut requests = Vec::with_capacity(n_edges);
        for k in 0..n_edges {
            let s = (r.next() * n_nodes as f64) as usize % n_nodes;
            let mut t = (r.next() * n_nodes as f64) as usize % n_nodes;
            if t == s {
                t = (t + 1) % n_nodes;
            }
            let a = obstacles[s].rect;
            let b = obstacles[t].rect;
            let (acx, acy) = (0.5 * (a.x0 + a.x1), 0.5 * (a.y0 + a.y1));
            let (bcx, bcy) = (0.5 * (b.x0 + b.x1), 0.5 * (b.y0 + b.y1));
            let (sp, tp) = if (bcx - acx).abs() >= (bcy - acy).abs() {
                if bcx > acx {
                    ((PortSide::East, [a.x1, acy]), (PortSide::West, [b.x0, bcy]))
                } else {
                    ((PortSide::West, [a.x0, acy]), (PortSide::East, [b.x1, bcy]))
                }
            } else if bcy > acy {
                (
                    (PortSide::South, [acx, a.y1]),
                    (PortSide::North, [bcx, b.y0]),
                )
            } else {
                (
                    (PortSide::North, [acx, a.y0]),
                    (PortSide::South, [bcx, b.y1]),
                )
            };
            requests.push(req(
                &format!("e{k}"),
                anchor(&obstacles[s].id, sp.0, sp.1),
                anchor(&obstacles[t].id, tp.0, tp.1),
                true,
            ));
        }
        (obstacles, requests)
    }

    fn non_endpoint_raw_pierces(
        points: &[[f64; 2]],
        obstacles: &[Obstacle],
        src_id: &str,
        dst_id: &str,
    ) -> Vec<String> {
        let mut out = Vec::new();
        for obs in obstacles {
            if obs.id == src_id || obs.id == dst_id {
                continue;
            }
            let r = [obs.rect.x0, obs.rect.y0, obs.rect.x1, obs.rect.y1];
            if points
                .windows(2)
                .any(|w| ortho_segment_intersects_rect_interior(w[0], w[1], r))
            {
                out.push(obs.id.clone());
            }
        }
        out
    }

    fn has_reversal_spur(points: &[[f64; 2]]) -> bool {
        for win in points.windows(3) {
            let d1 = [win[1][0] - win[0][0], win[1][1] - win[0][1]];
            let d2 = [win[2][0] - win[1][0], win[2][1] - win[1][1]];
            let len1 = crate::hypot(d1[0], d1[1]);
            let len2 = crate::hypot(d2[0], d2[1]);
            if len1 <= EPS || len2 <= EPS {
                continue;
            }
            let dot_norm = (d1[0] * d2[0] + d1[1] * d2[1]) / (len1 * len2);
            if dot_norm < -EPS {
                return true;
            }
        }
        false
    }

    fn max_interior_overlap_excl_stubs(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
        let sa: Vec<[[f64; 2]; 2]> = a.windows(2).map(|w| [w[0], w[1]]).collect();
        let sb: Vec<[[f64; 2]; 2]> = b.windows(2).map(|w| [w[0], w[1]]).collect();
        let mut best = 0.0f64;
        for (i, &x) in sa.iter().enumerate() {
            if i == 0 || i + 1 == sa.len() {
                continue;
            }
            for (j, &y) in sb.iter().enumerate() {
                if j == 0 || j + 1 == sb.len() {
                    continue;
                }
                let xh = (x[0][1] - x[1][1]).abs() <= EPS;
                let yh = (y[0][1] - y[1][1]).abs() <= EPS;
                if xh && yh && (x[0][1] - y[0][1]).abs() <= EPS {
                    let lo = x[0][0].min(x[1][0]).max(y[0][0].min(y[1][0]));
                    let hi = x[0][0].max(x[1][0]).min(y[0][0].max(y[1][0]));
                    best = best.max(hi - lo);
                }
                let xv = (x[0][0] - x[1][0]).abs() <= EPS;
                let yv = (y[0][0] - y[1][0]).abs() <= EPS;
                if xv && yv && (x[0][0] - y[0][0]).abs() <= EPS {
                    let lo = x[0][1].min(x[1][1]).max(y[0][1].min(y[1][1]));
                    let hi = x[0][1].max(x[1][1]).min(y[0][1].max(y[1][1]));
                    best = best.max(hi - lo);
                }
            }
        }
        best
    }

    #[test]
    fn jittered_dense_layouts_zero_raw_pierces_and_deterministic() {
        use crate::hanan::{build_hanan_grid, index_obstacles, prepare_requests};

        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();
        let cases = [
            (1u64, 20usize, 30usize),
            (2, 40, 60),
            (3, 40, 80),
            (5, 20, 20),
            (6, 20, 20),
            (7, 40, 40),
        ];

        for (seed, nn, ne) in cases {
            let (obstacles, requests) = jittered_dense_case(seed, nn, ne);
            let indexed = index_obstacles(&obstacles, cfg.clearance);
            let prepared = prepare_requests(
                &requests,
                &indexed,
                cfg.clearance,
                cfg.stub_len,
                router.config.bus_spacing,
                &[],
            );
            let grid = build_hanan_grid(
                &indexed,
                &prepared,
                cfg.clearance,
                cfg.stub_len,
                router.config.bus_spacing,
                &[],
            );

            #[cfg(all(test, not(target_arch = "wasm32")))]
            let t0 = std::time::Instant::now();
            let out1 = router.route_all(&obstacles, &requests, &cfg);
            #[cfg(all(test, not(target_arch = "wasm32")))]
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let out2 = router.route_all(&obstacles, &requests, &cfg);
            assert_eq!(out1, out2, "seed={seed} must be byte-identical on repeat");

            let mut pierced = 0usize;
            for (edge, request) in out1.iter().zip(&requests) {
                assert_strictly_orthogonal(&edge.points);
                assert!(
                    !has_reversal_spur(&edge.points),
                    "seed={seed} edge {} has 180-degree spur: {:?}",
                    edge.id,
                    edge.points
                );
                let hits = non_endpoint_raw_pierces(
                    &edge.points,
                    &obstacles,
                    &request.source.node_id,
                    &request.target.node_id,
                );
                if !hits.is_empty() {
                    pierced += 1;
                }
            }

            #[cfg(all(test, not(target_arch = "wasm32")))]
            println!(
                "JITTERED_SEED seed={seed} nodes={nn} edges={ne} grid={}x{} pierced={pierced} ms={elapsed_ms:.3}",
                grid.nx(),
                grid.ny()
            );

            assert_eq!(
                pierced, 0,
                "seed={seed} ({nn} nodes / {ne} edges) had {pierced} non-endpoint raw obstacle pierces"
            );
        }
    }

    #[test]
    fn close_facing_parallel_bus_has_zero_spurs_and_clean_lanes_when_wide() {
        use crate::hanan::simplify_hanan_polyline;

        // Direct unit checks for Hanan-local 180-degree spur collapse.
        assert_eq!(
            simplify_hanan_polyline(&[
                [80.0, 50.0],
                [82.0, 50.0],
                [82.0, 38.0],
                [82.0, 50.0],
                [84.0, 50.0],
            ]),
            vec![[80.0, 50.0], [84.0, 50.0]]
        );
        assert_eq!(
            simplify_hanan_polyline(&[[0.0, 0.0], [10.0, 0.0], [6.0, 0.0], [6.0, 10.0]]),
            vec![[0.0, 0.0], [6.0, 0.0], [6.0, 10.0]]
        );

        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        // Tight/flush gaps (`0, 4, 6`): zero 180-degree spurs and zero interior overlaps.
        for gap in [0.0, 4.0, 6.0] {
            for k in [2usize, 3, 4] {
                let obstacles = vec![
                    Obstacle {
                        id: "a".to_owned(),
                        rect: Rect2D::new(0.0, 0.0, 80.0, 100.0),
                        margin: 10.0,
                    },
                    Obstacle {
                        id: "b".to_owned(),
                        rect: Rect2D::new(80.0 + gap, 0.0, 160.0 + gap, 100.0),
                        margin: 10.0,
                    },
                ];
                let requests: Vec<RouteRequest> = (0..k)
                    .map(|i| {
                        req(
                            &format!("e{i}"),
                            anchor("a", PortSide::East, [80.0, 50.0]),
                            anchor("b", PortSide::West, [80.0 + gap, 50.0]),
                            true,
                        )
                    })
                    .collect();
                let out = router.route_all(&obstacles, &requests, &cfg);
                assert_eq!(out.len(), k);
                for edge in &out {
                    assert!(
                        !has_reversal_spur(&edge.points),
                        "gap={gap} k={k} edge {} has spur: {:?}",
                        edge.id,
                        edge.points
                    );
                    if gap > 0.0 {
                        assert_strictly_orthogonal(&edge.points);
                    }
                }
                for i in 0..k {
                    for j in (i + 1)..k {
                        let ov = max_interior_overlap_excl_stubs(&out[i].points, &out[j].points);
                        assert!(
                            ov <= EPS,
                            "gap={gap} k={k} edges {i}/{j} interior overlap={ov}: {:?} vs {:?}",
                            out[i].points,
                            out[j].points
                        );
                    }
                }
            }
        }

        // Wide enough gaps (`>= 9.0`, including the 11..=14 px window) keep `k` distinct,
        // non-overlapping lanes for k in 2, 3, 4.
        for gap in [9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 20.0] {
            let obstacles = vec![
                Obstacle {
                    id: "a".to_owned(),
                    rect: Rect2D::new(0.0, 0.0, 80.0, 100.0),
                    margin: 10.0,
                },
                Obstacle {
                    id: "b".to_owned(),
                    rect: Rect2D::new(80.0 + gap, 0.0, 160.0 + gap, 100.0),
                    margin: 10.0,
                },
            ];
            for k in [2usize, 3, 4] {
                let requests: Vec<RouteRequest> = (0..k)
                    .map(|i| {
                        req(
                            &format!("e{i}"),
                            anchor("a", PortSide::East, [80.0, 50.0]),
                            anchor("b", PortSide::West, [80.0 + gap, 50.0]),
                            true,
                        )
                    })
                    .collect();
                let out = router.route_all(&obstacles, &requests, &cfg);
                let mut distinct: std::collections::BTreeSet<Vec<[i64; 2]>> =
                    std::collections::BTreeSet::new();
                for edge in &out {
                    assert_strictly_orthogonal(&edge.points);
                    assert!(!has_reversal_spur(&edge.points));
                    let quantized: Vec<[i64; 2]> = edge
                        .points
                        .iter()
                        .map(|p| {
                            [
                                (p[0] * 1000.0).round() as i64,
                                (p[1] * 1000.0).round() as i64,
                            ]
                        })
                        .collect();
                    distinct.insert(quantized);
                }
                assert_eq!(
                    distinct.len(),
                    k,
                    "gap={gap} k={k}: expected {k} distinct polylines, got {}",
                    distinct.len()
                );
                for i in 0..k {
                    for j in (i + 1)..k {
                        assert!(
                            !interior_collinear_overlap(&out[i].points, &out[j].points),
                            "gap={gap} k={k} edges {i}/{j} overlap: {:?} vs {:?}",
                            out[i].points,
                            out[j].points
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_direction_blocked_bus_has_zero_overlap_and_zero_piercing() {
        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        let obstacles = vec![
            Obstacle {
                id: "a".to_owned(),
                rect: Rect2D::new(0.0, 0.0, 80.0, 100.0),
                margin: 10.0,
            },
            Obstacle {
                id: "b".to_owned(),
                rect: Rect2D::new(400.0, 0.0, 480.0, 100.0),
                margin: 10.0,
            },
            Obstacle {
                id: "blk".to_owned(),
                rect: Rect2D::new(180.0, -20.0, 300.0, 120.0),
                margin: 10.0,
            },
        ];

        let mut requests: Vec<RouteRequest> = (0..3)
            .map(|i| {
                req(
                    &format!("f{i}"),
                    anchor("a", PortSide::East, [80.0, 50.0]),
                    anchor("b", PortSide::West, [400.0, 50.0]),
                    true,
                )
            })
            .collect();
        requests.push(req(
            "r0",
            anchor("b", PortSide::West, [400.0, 50.0]),
            anchor("a", PortSide::East, [80.0, 50.0]),
            true,
        ));

        let out = router.route_all(&obstacles, &requests, &cfg);
        assert_eq!(out.len(), 4);

        for (edge, request) in out.iter().zip(&requests) {
            assert_strictly_orthogonal(&edge.points);
            assert!(!has_reversal_spur(&edge.points));
            let hits = non_endpoint_raw_pierces(
                &edge.points,
                &obstacles,
                &request.source.node_id,
                &request.target.node_id,
            );
            assert!(
                hits.is_empty(),
                "edge {} pierced {hits:?}: {:?}",
                edge.id,
                edge.points
            );
        }

        for i in 0..out.len() {
            for j in (i + 1)..out.len() {
                let ov = max_interior_overlap_excl_stubs(&out[i].points, &out[j].points);
                assert!(
                    ov <= EPS,
                    "mixed-dir bus edges {} and {} overlapped by {ov:.3}px:\n  {:?}\n  {:?}",
                    out[i].id,
                    out[j].id,
                    out[i].points,
                    out[j].points
                );
            }
        }
    }

    #[test]
    fn tier0_overflow_retains_obstacle_rails_and_zero_piercing() {
        use crate::hanan::{MAX_GRID_AXIS, build_hanan_grid, index_obstacles, prepare_requests};

        let router = HananAStarRouter::default();
        let cfg = RouteConfig::default();

        // Seed 4 style: 40 jittered nodes / 120 random edges.
        let (obstacles, requests) = jittered_dense_case(4, 40, 120);
        let indexed = index_obstacles(&obstacles, cfg.clearance);
        let prepared = prepare_requests(
            &requests,
            &indexed,
            cfg.clearance,
            cfg.stub_len,
            router.config.bus_spacing,
            &[],
        );
        let grid = build_hanan_grid(
            &indexed,
            &prepared,
            cfg.clearance,
            cfg.stub_len,
            router.config.bus_spacing,
            &[],
        );

        assert!(grid.nx() <= MAX_GRID_AXIS);
        assert!(grid.ny() <= MAX_GRID_AXIS);

        let mut retained_inf = 0usize;
        for obs in &indexed {
            for x in [obs.inflated[0], obs.inflated[2]] {
                if grid.find_x(x).is_some() {
                    retained_inf += 1;
                }
            }
            for y in [obs.inflated[1], obs.inflated[3]] {
                if grid.find_y(y).is_some() {
                    retained_inf += 1;
                }
            }
        }
        assert!(
            retained_inf >= 140,
            "expected inflated obstacle rails retained under >160 coord pressure, got {retained_inf}"
        );

        let out = router.route_all(&obstacles, &requests, &cfg);
        let mut pierced = 0usize;
        for (edge, request) in out.iter().zip(&requests) {
            assert_strictly_orthogonal(&edge.points);
            if !non_endpoint_raw_pierces(
                &edge.points,
                &obstacles,
                &request.source.node_id,
                &request.target.node_id,
            )
            .is_empty()
            {
                pierced += 1;
            }
        }
        assert_eq!(
            pierced, 0,
            "seed 4 (40 nodes / 120 edges) pierced {pierced}"
        );

        // Distinct-port stress test (80 nodes / 40 edges with all-distinct port coordinates).
        let mut obs2 = Vec::with_capacity(80);
        let mut reqs2 = Vec::with_capacity(40);
        for i in 0..40 {
            let x = i as f64 * 37.3;
            let y = i as f64 * 23.7;
            obs2.push(Obstacle {
                id: format!("s{i}"),
                rect: Rect2D::new(x, y, x + 20.0, y + 10.0),
                margin: 10.0,
            });
            let tx = x + 500.0 + i as f64 * 1.1;
            let ty = y + 300.0 + i as f64 * 0.7;
            obs2.push(Obstacle {
                id: format!("t{i}"),
                rect: Rect2D::new(tx, ty, tx + 20.0, ty + 10.0),
                margin: 10.0,
            });
            reqs2.push(req(
                &format!("e{i}"),
                anchor(&format!("s{i}"), PortSide::East, [x + 20.0, y + 5.0]),
                anchor(&format!("t{i}"), PortSide::West, [tx, ty + 5.0]),
                true,
            ));
        }
        let out2 = router.route_all(&obs2, &reqs2, &cfg);
        let mut pierced2 = 0usize;
        for (edge, request) in out2.iter().zip(&reqs2) {
            assert_strictly_orthogonal(&edge.points);
            if !non_endpoint_raw_pierces(
                &edge.points,
                &obs2,
                &request.source.node_id,
                &request.target.node_id,
            )
            .is_empty()
            {
                pierced2 += 1;
            }
        }
        assert_eq!(
            pierced2, 0,
            "80-node all-distinct overflow stress test pierced {pierced2}"
        );
    }

    #[test]
    fn dynamic_penalty_map_charges_perpendicular_turn_vertex_crossings() {
        use crate::hanan::{AStarWeights, Dir, DynamicPenaltyMap, HananGrid, quantize_cost};

        let grid = HananGrid::from_axes(vec![0.0, 50.0, 100.0], vec![0.0, 50.0, 100.0]);
        let weights = AStarWeights {
            bend: quantize_cost(12.0),
            crossing: quantize_cost(40.0),
            overlap: quantize_cost(500.0),
            crowding: quantize_cost(12.0),
            max_expansions: 1024,
        };
        let mut map = DynamicPenaltyMap::new(grid.nx(), grid.ny());
        map.record_polyline(&grid, &[[0.0, 50.0], [100.0, 50.0]], 8.0, &weights);

        // Entering (50, 50) vertically (perpendicular to the horizontal segment) charges crossing
        // whether going straight or turning, while endpoints (0, 50) / (100, 50) remain clean.
        assert_eq!(
            map.vertex_crossing_penalty(1, 1, Dir::South, weights.crossing),
            weights.crossing
        );
        assert_eq!(
            map.vertex_crossing_penalty(1, 1, Dir::North, weights.crossing),
            weights.crossing
        );
        assert_eq!(
            map.vertex_crossing_penalty(1, 1, Dir::East, weights.crossing),
            0
        );
        assert_eq!(
            map.vertex_crossing_penalty(0, 1, Dir::South, weights.crossing),
            0
        );
    }

    #[test]
    fn degenerate_inputs_and_tiny_budget_stay_finite_orthogonal_and_obstacle_clear() {
        let cfg = RouteConfig::default();
        let router = HananAStarRouter::default();

        // Degenerate coordinate cases: huge/MAX/NaN/zero-size/Center/bad-normal.
        let cases: Vec<(&str, Vec<Obstacle>, Vec<RouteRequest>)> = vec![
            (
                "huge",
                vec![Obstacle {
                    id: "blk".to_owned(),
                    rect: Rect2D::new(1e300, 1e300, 1.5e300, 1.5e300),
                    margin: 10.0,
                }],
                vec![req(
                    "e",
                    anchor("a", PortSide::East, [0.0, 0.0]),
                    anchor("b", PortSide::West, [2e300, 2e300]),
                    true,
                )],
            ),
            (
                "max",
                vec![Obstacle {
                    id: "blk".to_owned(),
                    rect: Rect2D::new(-f64::MAX, -f64::MAX, f64::MAX, f64::MAX),
                    margin: 10.0,
                }],
                vec![req(
                    "e",
                    anchor("a", PortSide::East, [0.0, 0.0]),
                    anchor("b", PortSide::West, [10.0, 10.0]),
                    true,
                )],
            ),
            (
                "nan_obs",
                vec![Obstacle {
                    id: "blk".to_owned(),
                    rect: Rect2D::new(f64::NAN, 0.0, 10.0, 10.0),
                    margin: 10.0,
                }],
                vec![req(
                    "e",
                    anchor("a", PortSide::East, [f64::NAN, 0.0]),
                    anchor("b", PortSide::West, [f64::INFINITY, 10.0]),
                    true,
                )],
            ),
            (
                "zero_size",
                vec![Obstacle {
                    id: "blk".to_owned(),
                    rect: Rect2D::new(50.0, 0.0, 50.0, 0.0),
                    margin: 10.0,
                }],
                vec![req(
                    "e",
                    anchor("a", PortSide::East, [0.0, 0.0]),
                    anchor("b", PortSide::West, [100.0, 0.0]),
                    true,
                )],
            ),
            (
                "center_ports",
                vec![
                    Obstacle {
                        id: "a".to_owned(),
                        rect: Rect2D::new(0.0, 0.0, 40.0, 40.0),
                        margin: 10.0,
                    },
                    Obstacle {
                        id: "b".to_owned(),
                        rect: Rect2D::new(200.0, 0.0, 240.0, 40.0),
                        margin: 10.0,
                    },
                    Obstacle {
                        id: "blk".to_owned(),
                        rect: Rect2D::new(100.0, -30.0, 140.0, 70.0),
                        margin: 10.0,
                    },
                ],
                vec![req(
                    "e",
                    anchor("a", PortSide::Center, [20.0, 20.0]),
                    anchor("b", PortSide::Center, [220.0, 20.0]),
                    true,
                )],
            ),
        ];

        for (name, obstacles, requests) in cases {
            let out = router.route_all(&obstacles, &requests, &cfg);
            assert_eq!(out.len(), 1, "{name}");
            assert_strictly_orthogonal(&out[0].points);
            assert!(is_finite_point(out[0].label_anchor), "{name}");
            if name == "center_ports" {
                assert!(
                    non_endpoint_raw_pierces(&out[0].points, &obstacles, "a", "b").is_empty(),
                    "center_ports pierced blk: {:?}",
                    out[0].points
                );
            }
        }

        // Tiny Pass-1 budget still routes cleanly around a blocker via Pass 2/3 without piercing.
        let tiny_router = HananAStarRouter {
            config: HananRouterConfig {
                max_expansions: 2,
                ..HananRouterConfig::default()
            },
        };
        let obstacles = vec![
            Obstacle {
                id: "a".to_owned(),
                rect: Rect2D::new(0.0, 80.0, 80.0, 140.0),
                margin: 10.0,
            },
            Obstacle {
                id: "blk".to_owned(),
                rect: Rect2D::new(150.0, 60.0, 230.0, 160.0),
                margin: 10.0,
            },
            Obstacle {
                id: "b".to_owned(),
                rect: Rect2D::new(300.0, 80.0, 380.0, 140.0),
                margin: 10.0,
            },
        ];
        let requests = vec![req(
            "e1",
            anchor("a", PortSide::East, [80.0, 110.0]),
            anchor("b", PortSide::West, [300.0, 110.0]),
            true,
        )];
        let out = tiny_router.route_all(&obstacles, &requests, &cfg);
        assert_strictly_orthogonal(&out[0].points);
        assert!(
            non_endpoint_raw_pierces(&out[0].points, &obstacles, "a", "b").is_empty(),
            "tiny Pass-1 budget should still avoid blocker via Pass 2/3: {:?}",
            out[0].points
        );
    }
}
