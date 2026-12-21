//! Deterministic Hanan/visibility-grid weighted directional A* orthogonal edge router.
//!
//! Routes edge batches around inflated obstacle rectangles with parallel bus bundling,
//! bend/crossing/overlap/crowding penalties, bounded search expansions, and deterministic
//! fallback to [`OrthogonalStubRouter`] when a port is walled in or search budget is exhausted.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use serde::{Deserialize, Serialize};

use crate::{
    EPS, EdgeRouter, MIN_WRAP_DETOUR, Obstacle, OrthogonalStubRouter, PortSide, RouteConfig,
    RouteRequest, RoutedEdge, classify_side, count_bends, count_crossings, facing_stub_len, hypot,
    is_finite_point, midpoint_label_anchor, points_close, sanitize_non_negative, sanitize_point,
    segments_properly_cross, simplify_orthogonal,
};

/// Maximum number of Hanan grid coordinates retained per axis.
const MAX_GRID_AXIS: usize = 160;
/// Coordinate deduplication tolerance when constructing Hanan grid axes.
const GRID_DEDUP_TOL: f64 = 1e-3;
/// Fixed-point cost scale for deterministic integer A* priority ordering.
const COST_SCALE: f64 = 1000.0;
/// Maximum quantized cost value safe against `g + h` addition overflow.
const MAX_QUANTIZED_COST: f64 = (u64::MAX / 4) as f64;
/// Maximum extra obstacle-skirt parallel rails per obstacle when buses are present.
const MAX_OBSTACLE_BUS_SKIRTS: usize = 3;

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
        let prepared = prepare_requests(requests, &indexed_obs, clearance, stub_len, bus_spacing);

        // Build deterministic Hanan/visibility grid capped at <= 160 coords per axis.
        let grid = build_hanan_grid(&indexed_obs, &prepared, clearance, stub_len, bus_spacing);
        let obs_map = build_obstacle_occupancy(&grid, &indexed_obs);
        let mut penalties = DynamicPenaltyMap::new(grid.nx(), grid.ny());
        let mut scratch = AStarScratch::new(grid.nx(), grid.ny());

        // Deterministic routing order: `(is_same_pair_bus, quantized_manhattan, id, orig_idx)`.
        let mut order: Vec<usize> = (0..requests.len()).collect();
        order.sort_by(|&a, &b| {
            let pa = &prepared[a];
            let pb = &prepared[b];
            pa.is_same_pair_bus
                .cmp(&pb.is_same_pair_bus)
                .then_with(|| pa.manhattan_q.cmp(&pb.manhattan_q))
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

        let mut polylines: Vec<Vec<[f64; 2]>> = vec![Vec::new(); requests.len()];
        let fallback_router = OrthogonalStubRouter;

        for &idx in &order {
            let req = &requests[idx];
            let prep = &prepared[idx];

            let poly = if !req.prefer_orthogonal {
                simplify_orthogonal(&[prep.p_src, prep.p_dst])
            } else if points_close(prep.p_src, prep.p_dst) {
                vec![prep.p_src]
            } else {
                route_single_edge(
                    req,
                    prep,
                    &indexed_obs,
                    &grid,
                    &obs_map,
                    &penalties,
                    &weights,
                    &mut scratch,
                )
                .unwrap_or_else(|| {
                    let fb = fallback_router.route_all(&[], std::slice::from_ref(req), cfg);
                    fb.into_iter()
                        .next()
                        .map_or_else(|| vec![prep.p_src, prep.p_dst], |e| e.points)
                })
            };

            let poly = ensure_valid_polyline(poly, req, prep, &fallback_router, cfg);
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
                let label_anchor = select_label_anchor(idx, &polylines, &indexed_obs);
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
    /// Extra bus-lane coordinates seeded around this edge's endpoints.
    bus_rail_x: Vec<f64>,
    bus_rail_y: Vec<f64>,
    /// Quantized Manhattan distance for deterministic routing order.
    manhattan_q: u64,
}

fn prepare_requests(
    requests: &[RouteRequest],
    obstacles: &[IndexedObstacle<'_>],
    clearance: f64,
    stub_len: f64,
    bus_spacing: f64,
) -> Vec<PreparedRequest> {
    let mut prepared: Vec<PreparedRequest> = requests
        .iter()
        .map(|req| {
            let p_src = sanitize_point(req.source.point);
            let p_dst = sanitize_point(req.target.point);
            let s_side = classify_side(req.source.normal);
            let t_side = classify_side(req.target.normal);

            let (s_eff, s_flush_blocked) = compute_clamped_stub(
                p_src,
                s_side,
                &req.source.node_id,
                p_dst,
                t_side,
                obstacles,
                stub_len,
            );
            let (t_eff, t_flush_blocked) = compute_clamped_stub(
                p_dst,
                t_side,
                &req.target.node_id,
                p_src,
                s_side,
                obstacles,
                stub_len,
            );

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
                bus_rail_x: Vec::new(),
                bus_rail_y: Vec::new(),
                manhattan_q: quantize_cost(manhattan),
            }
        })
        .collect();

    // 1. Group by unordered node pair `(min_id, max_id)` to detect parallel buses.
    let mut pair_groups: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
    // 2. Group by shared exact port `(node_id, port_name)` for fan-out / fan-in rail seeding.
    let mut port_groups: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
    // 3. Group by exact unordered port-anchor pair for symmetric lane fan-out.
    type PortPairKey<'a> = ((&'a str, &'a str), (&'a str, &'a str));
    let mut port_pair_groups: BTreeMap<PortPairKey<'_>, Vec<usize>> = BTreeMap::new();

    for (idx, req) in requests.iter().enumerate() {
        if !req.prefer_orthogonal {
            continue;
        }
        let a = req.source.node_id.as_str();
        let b = req.target.node_id.as_str();
        let node_pair = if a <= b { (a, b) } else { (b, a) };
        pair_groups.entry(node_pair).or_default().push(idx);

        let sp = (req.source.node_id.as_str(), req.source.port_name.as_str());
        let tp = (req.target.node_id.as_str(), req.target.port_name.as_str());
        port_groups.entry(sp).or_default().push(idx);
        if sp != tp {
            port_groups.entry(tp).or_default().push(idx);
        }

        let pp_key = if sp <= tp { (sp, tp) } else { (tp, sp) };
        port_pair_groups.entry(pp_key).or_default().push(idx);
    }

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
    for (&(node_id, port_name), indices) in &port_groups {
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
                    &mut p.bus_rail_x,
                    &mut p.bus_rail_y,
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
                    &mut p.bus_rail_x,
                    &mut p.bus_rail_y,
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
            let is_canonical = sp == pp_key.0;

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
            let s_cur_len = hypot(p.s_branch[0] - p.p_src[0], p.s_branch[1] - p.p_src[1]);
            let t_cur_len = hypot(p.t_branch[0] - p.p_dst[0], p.t_branch[1] - p.p_dst[1]);
            let s_back = if s_cur_len > 4.0 {
                (dist_from_center * (bus_spacing * 0.5)).min(s_cur_len * 0.5)
            } else {
                0.0
            };
            let t_back = if t_cur_len > 4.0 {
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

            // Only apply pre-A* fan-out jog if the jog segment stays free of obstacle raw rects
            // and free of unrelated obstacle inflated rects.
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

/// Computes the clamped outward stub length for a port so it never overshoots facing ports
/// or pierces obstacles directly ahead along the port normal.
fn compute_clamped_stub(
    port_pt: [f64; 2],
    side: PortSide,
    owner_node_id: &str,
    other_pt: [f64; 2],
    other_side: PortSide,
    obstacles: &[IndexedObstacle<'_>],
    stub_len: f64,
) -> (f64, bool) {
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
                let limit = if d > obs.pad + EPS {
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
}

impl HananGrid {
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

fn build_hanan_grid(
    obstacles: &[IndexedObstacle<'_>],
    prepared: &[PreparedRequest],
    clearance: f64,
    stub_len: f64,
    bus_spacing: f64,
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

    let mut tier0_x: Vec<f64> = Vec::new();
    let mut tier0_y: Vec<f64> = Vec::new();
    let mut tier1_x: Vec<f64> = Vec::new();
    let mut tier1_y: Vec<f64> = Vec::new();
    let mut tier2_x: Vec<f64> = Vec::new();
    let mut tier2_y: Vec<f64> = Vec::new();

    let has_any_bus = prepared.iter().any(|p| p.is_same_pair_bus);

    for obs in obstacles {
        update_bounds(obs.inflated[0], obs.inflated[1]);
        update_bounds(obs.inflated[2], obs.inflated[3]);

        // Tier 1: inflated obstacle rails (always prioritized).
        tier1_x.push(obs.inflated[0]);
        tier1_x.push(obs.inflated[2]);
        tier1_y.push(obs.inflated[1]);
        tier1_y.push(obs.inflated[3]);

        // Tier 2: raw obstacle bounds (for tight corridors when inflated boxes touch/overlap).
        tier2_x.push(obs.raw[0]);
        tier2_x.push(obs.raw[2]);
        tier2_y.push(obs.raw[1]);
        tier2_y.push(obs.raw[3]);

        // Extra parallel skirt rails around obstacles when parallel buses exist.
        if has_any_bus && bus_spacing > EPS {
            for k in 1..=MAX_OBSTACLE_BUS_SKIRTS {
                let d = (k as f64) * bus_spacing;
                tier2_x.push(obs.inflated[0] - d);
                tier2_x.push(obs.inflated[2] + d);
                tier2_y.push(obs.inflated[1] - d);
                tier2_y.push(obs.inflated[3] + d);
            }
        }
    }

    for prep in prepared {
        for pt in [
            prep.p_src,
            prep.p_dst,
            prep.s_branch,
            prep.t_branch,
            prep.s_fan,
            prep.t_fan,
        ] {
            update_bounds(pt[0], pt[1]);
            tier0_x.push(pt[0]);
            tier0_y.push(pt[1]);
        }
        // Midpoints between facing stubs help Z-routes center cleanly in free corridors.
        tier2_x.push(0.5 * (prep.s_fan[0] + prep.t_fan[0]));
        tier2_y.push(0.5 * (prep.s_fan[1] + prep.t_fan[1]));

        for &bx in &prep.bus_rail_x {
            if bx.is_finite() {
                update_bounds(bx, prep.p_src[1]);
                tier1_x.push(bx);
            }
        }
        for &by in &prep.bus_rail_y {
            if by.is_finite() {
                update_bounds(prep.p_src[0], by);
                tier1_y.push(by);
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

    // Outer perimeter escape rails (Tier 0 — always retained).
    let outer_pad = clearance + stub_len.max(MIN_WRAP_DETOUR);
    let outer_x0 = min_x - outer_pad;
    let outer_x1 = max_x + outer_pad;
    let outer_y0 = min_y - outer_pad;
    let outer_y1 = max_y + outer_pad;
    tier0_x.push(outer_x0);
    tier0_x.push(outer_x1);
    tier0_y.push(outer_y0);
    tier0_y.push(outer_y1);

    if has_any_bus && bus_spacing > EPS {
        tier1_x.push(outer_x0 - bus_spacing);
        tier1_x.push(outer_x1 + bus_spacing);
        tier1_y.push(outer_y0 - bus_spacing);
        tier1_y.push(outer_y1 + bus_spacing);
    }

    // Inter-obstacle corridor midpoints (both inflated and raw gaps).
    add_corridor_midpoints(obstacles, true, &mut tier2_x, &mut tier2_y);
    add_corridor_midpoints(obstacles, false, &mut tier2_x, &mut tier2_y);

    let xs = finalize_axis_coords(tier0_x, tier1_x, tier2_x, outer_x0, outer_x1);
    let ys = finalize_axis_coords(tier0_y, tier1_y, tier2_y, outer_y0, outer_y1);

    HananGrid { xs, ys }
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
/// at [`MAX_GRID_AXIS`] while always retaining outer rails and higher-priority tiers first.
fn finalize_axis_coords(
    tier0: Vec<f64>,
    tier1: Vec<f64>,
    tier2: Vec<f64>,
    outer_lo: f64,
    outer_hi: f64,
) -> Vec<f64> {
    let mut kept = dedup_sorted_coords(tier0);
    if kept.len() > MAX_GRID_AXIS {
        kept = thin_preserving_extremes(&kept, MAX_GRID_AXIS, outer_lo, outer_hi);
        return kept;
    }

    for extra in [tier1, tier2] {
        let remaining = MAX_GRID_AXIS.saturating_sub(kept.len());
        if remaining == 0 {
            break;
        }
        let dedup_extra = dedup_sorted_coords(extra);
        let novel: Vec<f64> = dedup_extra
            .into_iter()
            .filter(|&v| !contains_close(&kept, v))
            .collect();
        if novel.len() <= remaining {
            kept.extend(novel);
        } else {
            let thinned = thin_evenly(&novel, remaining);
            kept.extend(thinned);
        }
        kept = dedup_sorted_coords(kept);
    }

    if kept.len() > MAX_GRID_AXIS {
        kept = thin_preserving_extremes(&kept, MAX_GRID_AXIS, outer_lo, outer_hi);
    }
    kept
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

fn contains_close(sorted: &[f64], v: f64) -> bool {
    let idx = sorted.partition_point(|&x| x < v - GRID_DEDUP_TOL);
    (idx < sorted.len() && (sorted[idx] - v).abs() <= GRID_DEDUP_TOL)
        || (idx > 0 && (sorted[idx - 1] - v).abs() <= GRID_DEDUP_TOL)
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
    /// Index of the first blocking obstacle (exact when `count == 1`).
    h_inf_first: Vec<u32>,
    /// Number of obstacles whose raw interior blocks horizontal edge `(gx..gx+1, gy)`.
    h_raw_count: Vec<u16>,
    h_raw_first: Vec<u32>,
    /// Number of obstacles whose inflated interior blocks vertical edge `(gx, gy..gy+1)`.
    v_inf_count: Vec<u16>,
    v_inf_first: Vec<u32>,
    /// Number of obstacles whose raw interior blocks vertical edge `(gx, gy..gy+1)`.
    v_raw_count: Vec<u16>,
    v_raw_first: Vec<u32>,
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
            if raw_c == 1 {
                let obs = &ctx.obstacles[self.h_raw_first[idx] as usize];
                let allow = (ctx.src_is_center && obs.id == ctx.src_id)
                    || (ctx.dst_is_center && obs.id == ctx.dst_id);
                if !allow {
                    return true;
                }
            } else {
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

        // 2. Inflated clearance check for all non-endpoint obstacles.
        if ctx.enforce_inflated {
            let inf_c = self.h_inf_count[idx];
            if inf_c > 0 {
                if inf_c == 1 {
                    let obs = &ctx.obstacles[self.h_inf_first[idx] as usize];
                    if obs.id != ctx.src_id && obs.id != ctx.dst_id {
                        return true;
                    }
                } else {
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

        false
    }

    /// Returns `true` if vertical grid edge `(gx, gy..gy+1)` is strictly impassable.
    #[inline]
    fn is_v_blocked(&self, gx: usize, gy: usize, ctx: &EdgeObstacleCtx<'_>) -> bool {
        let idx = self.v_idx(gx, gy);
        let raw_c = self.v_raw_count[idx];
        if raw_c > 0 {
            if raw_c == 1 {
                let obs = &ctx.obstacles[self.v_raw_first[idx] as usize];
                let allow = (ctx.src_is_center && obs.id == ctx.src_id)
                    || (ctx.dst_is_center && obs.id == ctx.dst_id);
                if !allow {
                    return true;
                }
            } else {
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

        if ctx.enforce_inflated {
            let inf_c = self.v_inf_count[idx];
            if inf_c > 0 {
                if inf_c == 1 {
                    let obs = &ctx.obstacles[self.v_inf_first[idx] as usize];
                    if obs.id != ctx.src_id && obs.id != ctx.dst_id {
                        return true;
                    }
                } else {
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

        false
    }

    /// Returns a soft penalty when a horizontal edge enters an obstacle's inflated clearance halo:
    /// - In primary (inflated-enforced) mode, only endpoint obstacles can remain unblocked inside
    ///   their inflated halo, so this gently pushes wrap-around segments out to full clearance
    ///   instead of hugging the source/target raw border.
    /// - In secondary (raw-only) mode, this strongly prefers staying outside all inflated halos.
    #[inline]
    fn h_soft_clearance_penalty(&self, gx: usize, gy: usize, enforce_inflated: bool) -> u64 {
        let c = self.h_inf_count[self.h_idx(gx, gy)] as u64;
        if c == 0 {
            return 0;
        }
        let unit = if enforce_inflated {
            quantize_cost(60.0)
        } else {
            quantize_cost(200.0)
        };
        c.saturating_mul(unit)
    }

    #[inline]
    fn v_soft_clearance_penalty(&self, gx: usize, gy: usize, enforce_inflated: bool) -> u64 {
        let c = self.v_inf_count[self.v_idx(gx, gy)] as u64;
        if c == 0 {
            return 0;
        }
        let unit = if enforce_inflated {
            quantize_cost(60.0)
        } else {
            quantize_cost(200.0)
        };
        c.saturating_mul(unit)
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
        h_raw_count: vec![0; h_len],
        h_raw_first: vec![0; h_len],
        v_inf_count: vec![0; v_len],
        v_inf_first: vec![0; v_len],
        v_raw_count: vec![0; v_len],
        v_raw_first: vec![0; v_len],
    };

    if nx < 2 || ny < 2 {
        return occ;
    }

    for (obs_idx, obs) in obstacles.iter().enumerate() {
        let obs_u32 = obs_idx as u32;
        mark_rect_occupancy(
            grid,
            obs.inflated,
            obs_u32,
            &mut occ.h_inf_count,
            &mut occ.h_inf_first,
            &mut occ.v_inf_count,
            &mut occ.v_inf_first,
        );
        mark_rect_occupancy(
            grid,
            obs.raw,
            obs_u32,
            &mut occ.h_raw_count,
            &mut occ.h_raw_first,
            &mut occ.v_raw_count,
            &mut occ.v_raw_first,
        );
    }

    occ
}

fn mark_rect_occupancy(
    grid: &HananGrid,
    rect: [f64; 4],
    obs_idx: u32,
    h_count: &mut [u16],
    h_first: &mut [u32],
    v_count: &mut [u16],
    v_first: &mut [u32],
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
                if h_count[idx] == 0 {
                    h_first[idx] = obs_idx;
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
                if v_count[idx] == 0 {
                    v_first[idx] = obs_idx;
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
    fn straight_crossing_penalty(&self, gx: usize, gy: usize, dir: Dir, crossing_w: u64) -> u64 {
        let v_idx = gy * self.nx + gx;
        match dir {
            Dir::East | Dir::West => (self.h_cross_vertex[v_idx] as u64).saturating_mul(crossing_w),
            Dir::North | Dir::South => {
                (self.v_cross_vertex[v_idx] as u64).saturating_mul(crossing_w)
            }
            Dir::None => 0,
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

                // Overlap on matching row + crowding on nearby parallel rows.
                for (gy, &row_y) in grid.ys.iter().enumerate() {
                    let dy = (row_y - y).abs();
                    let delta = if dy <= GRID_DEDUP_TOL * 2.0 {
                        weights.overlap
                    } else if crowd_dist > EPS && dy < crowd_dist - EPS {
                        weights.crowding
                    } else {
                        0
                    };
                    if delta > 0 {
                        let base = gy * (self.nx - 1);
                        for gx in gx_lo..gx_hi {
                            if grid.xs[gx + 1] > x0 + EPS && grid.xs[gx] < x1 - EPS {
                                self.h_extra[base + gx] =
                                    self.h_extra[base + gx].saturating_add(delta);
                            }
                        }
                    }
                }

                // Crossings with vertical moves: vertex crossings if aligned with a grid row,
                // otherwise mid-cell vertical edge crossings.
                if let Some(gy) = grid.find_y(y) {
                    let v_gx_start = grid.xs.partition_point(|&x| x < x0 - GRID_DEDUP_TOL);
                    let v_gx_end = grid.xs.partition_point(|&x| x <= x1 + GRID_DEDUP_TOL);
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

                for (gx, &col_x) in grid.xs.iter().enumerate() {
                    let dx = (col_x - x).abs();
                    let delta = if dx <= GRID_DEDUP_TOL * 2.0 {
                        weights.overlap
                    } else if crowd_dist > EPS && dx < crowd_dist - EPS {
                        weights.crowding
                    } else {
                        0
                    };
                    if delta > 0 {
                        let base = gx * (self.ny - 1);
                        for gy in gy_lo..gy_hi {
                            if grid.ys[gy + 1] > y0 + EPS && grid.ys[gy] < y1 - EPS {
                                self.v_extra[base + gy] =
                                    self.v_extra[base + gy].saturating_add(delta);
                            }
                        }
                    }
                }

                if let Some(gx) = grid.find_x(x) {
                    let h_gy_start = grid.ys.partition_point(|&y| y < y0 - GRID_DEDUP_TOL);
                    let h_gy_end = grid.ys.partition_point(|&y| y <= y1 + GRID_DEDUP_TOL);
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HeapEntry {
    f_score: u64,
    g_score: u64,
    bends: u32,
    gx: u16,
    gy: u16,
    dir: u8,
    is_goal: bool,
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

#[expect(
    clippy::too_many_arguments,
    reason = "Internal A* entry point passes immutable borrowed route context without heap-allocating a wrapper."
)]
fn route_single_edge(
    req: &RouteRequest,
    prep: &PreparedRequest,
    obstacles: &[IndexedObstacle<'_>],
    grid: &HananGrid,
    obs_map: &ObstacleOccupancy,
    penalties: &DynamicPenaltyMap,
    weights: &AStarWeights,
    scratch: &mut AStarScratch,
) -> Option<Vec<[f64; 2]>> {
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
        let clean = simplify_orthogonal(&combined);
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

    let start_gx = grid.find_x(start_pt[0])?;
    let start_gy = grid.find_y(start_pt[1])?;
    let goal_gx = grid.find_x(end_pt[0])?;
    let goal_gy = grid.find_y(end_pt[1])?;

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

    let stubs_inflated_clear = prefix.windows(2).chain(suffix.windows(2)).all(|w| {
        segment_clear_of_obstacles(
            w[0],
            w[1],
            obstacles,
            &req.source.node_id,
            &req.target.node_id,
            true,
        )
    });

    // Pass 1: Strict inflated obstacle clearance (preferred).
    let path_coords = if stubs_inflated_clear {
        run_astar(
            start_gx, start_gy, start_dir, goal_gx, goal_gy, exit_dir, req, prep, obstacles, grid,
            obs_map, penalties, weights, true, scratch,
        )
    } else {
        None
    };

    // Pass 2: Fallback to raw-obstacle-strict + soft clearance penalty for narrow corridors
    // where two adjacent obstacles sit closer than `2 * clearance`.
    let path_coords = path_coords.or_else(|| {
        run_astar(
            start_gx, start_gy, start_dir, goal_gx, goal_gy, exit_dir, req, prep, obstacles, grid,
            obs_map, penalties, weights, false, scratch,
        )
    })?;

    let mut full = Vec::with_capacity(prefix.len() + path_coords.len() + suffix.len());
    full.extend_from_slice(&prefix);
    for pt in path_coords {
        full.push(pt);
    }
    full.extend_from_slice(&suffix);

    let simplified = simplify_orthogonal(&full);
    if simplified.len() >= 2 {
        Some(simplified)
    } else {
        None
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Inner A* solver takes flat borrowed grid/occupancy/scratch slices to stay zero-allocation."
)]
fn run_astar(
    start_gx: usize,
    start_gy: usize,
    start_dir: Dir,
    goal_gx: usize,
    goal_gy: usize,
    exit_dir: Dir,
    req: &RouteRequest,
    prep: &PreparedRequest,
    obstacles: &[IndexedObstacle<'_>],
    grid: &HananGrid,
    obs_map: &ObstacleOccupancy,
    penalties: &DynamicPenaltyMap,
    weights: &AStarWeights,
    enforce_inflated: bool,
    scratch: &mut AStarScratch,
) -> Option<Vec<[f64; 2]>> {
    scratch.reset();

    let src_id = req.source.node_id.as_str();
    let dst_id = req.target.node_id.as_str();
    let obs_ctx = EdgeObstacleCtx {
        grid,
        obstacles,
        src_id,
        dst_id,
        src_is_center: prep.s_side == PortSide::Center,
        dst_is_center: prep.t_side == PortSide::Center,
        enforce_inflated,
    };

    let goal_x = grid.xs[goal_gx];
    let goal_y = grid.ys[goal_gy];
    let goal_state = scratch.goal_state_id();

    let start_state = scratch.state_id(start_gx, start_gy, start_dir);
    let h0 = quantize_cost((grid.xs[start_gx] - goal_x).abs() + (grid.ys[start_gy] - goal_y).abs());
    scratch.set_g(start_state, 0, NO_PARENT);
    scratch.heap.push(Reverse(HeapEntry {
        f_score: h0,
        g_score: 0,
        bends: 0,
        gx: start_gx as u16,
        gy: start_gy as u16,
        dir: start_dir as u8,
        is_goal: false,
    }));

    let mut expansions = 0usize;

    while let Some(Reverse(cur)) = scratch.heap.pop() {
        if cur.is_goal {
            if cur.g_score > scratch.get_g(goal_state) {
                continue;
            }
            return Some(reconstruct_path(scratch, grid, goal_state));
        }

        let gx = cur.gx as usize;
        let gy = cur.gy as usize;
        let cur_dir = Dir::from_u8(cur.dir);
        let cur_state = scratch.state_id(gx, gy, cur_dir);

        if cur.g_score > scratch.get_g(cur_state) {
            continue;
        }

        expansions += 1;
        if expansions > weights.max_expansions {
            return None;
        }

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
                let final_g = cur.g_score.saturating_add(term_bend);
                if final_g < scratch.get_g(goal_state) {
                    scratch.set_g(goal_state, final_g, cur_state as u32);
                    scratch.heap.push(Reverse(HeapEntry {
                        f_score: final_g,
                        g_score: final_g,
                        bends: cur.bends + u32::from(term_bend > 0),
                        gx: cur.gx,
                        gy: cur.gy,
                        dir: cur.dir,
                        is_goal: true,
                    }));
                }
            }
        }

        // Expand 4 orthogonal cardinal neighbors.
        let neighbors: [(Dir, Option<(usize, usize)>); 4] = [
            (
                Dir::East,
                if gx + 1 < grid.nx() {
                    Some((gx + 1, gy))
                } else {
                    None
                },
            ),
            (Dir::West, if gx > 0 { Some((gx - 1, gy)) } else { None }),
            (
                Dir::South,
                if gy + 1 < grid.ny() {
                    Some((gx, gy + 1))
                } else {
                    None
                },
            ),
            (Dir::North, if gy > 0 { Some((gx, gy - 1)) } else { None }),
        ];

        for (next_dir, opt_next) in neighbors {
            let Some((nx_i, ny_i)) = opt_next else {
                continue;
            };
            // Never immediately reverse 180 degrees.
            if cur_dir != Dir::None && next_dir == cur_dir.opposite() {
                continue;
            }

            let (blocked, edge_len, dyn_extra, soft_clear) = match next_dir {
                Dir::East => {
                    let b = obs_map.is_h_blocked(gx, gy, &obs_ctx);
                    let len = grid.xs[gx + 1] - grid.xs[gx];
                    let extra = penalties.h_edge_penalty(gx, gy);
                    let soft = obs_map.h_soft_clearance_penalty(gx, gy, enforce_inflated);
                    (b, len, extra, soft)
                }
                Dir::West => {
                    let b = obs_map.is_h_blocked(gx - 1, gy, &obs_ctx);
                    let len = grid.xs[gx] - grid.xs[gx - 1];
                    let extra = penalties.h_edge_penalty(gx - 1, gy);
                    let soft = obs_map.h_soft_clearance_penalty(gx - 1, gy, enforce_inflated);
                    (b, len, extra, soft)
                }
                Dir::South => {
                    let b = obs_map.is_v_blocked(gx, gy, &obs_ctx);
                    let len = grid.ys[gy + 1] - grid.ys[gy];
                    let extra = penalties.v_edge_penalty(gx, gy);
                    let soft = obs_map.v_soft_clearance_penalty(gx, gy, enforce_inflated);
                    (b, len, extra, soft)
                }
                Dir::North => {
                    let b = obs_map.is_v_blocked(gx, gy - 1, &obs_ctx);
                    let len = grid.ys[gy] - grid.ys[gy - 1];
                    let extra = penalties.v_edge_penalty(gx, gy - 1);
                    let soft = obs_map.v_soft_clearance_penalty(gx, gy - 1, enforce_inflated);
                    (b, len, extra, soft)
                }
                Dir::None => continue,
            };

            if blocked {
                continue;
            }

            let is_bend = cur_dir != Dir::None && cur_dir != next_dir;
            let bend_cost = if is_bend { weights.bend } else { 0 };
            let cross_cost = if cur_dir == next_dir {
                penalties.straight_crossing_penalty(gx, gy, next_dir, weights.crossing)
            } else {
                0
            };

            let step_cost = quantize_cost(edge_len)
                .saturating_add(bend_cost)
                .saturating_add(cross_cost)
                .saturating_add(dyn_extra)
                .saturating_add(soft_clear);

            let next_g = cur.g_score.saturating_add(step_cost);
            let next_state = scratch.state_id(nx_i, ny_i, next_dir);
            if next_g < scratch.get_g(next_state) {
                scratch.set_g(next_state, next_g, cur_state as u32);
                let h =
                    quantize_cost((grid.xs[nx_i] - goal_x).abs() + (grid.ys[ny_i] - goal_y).abs());
                scratch.heap.push(Reverse(HeapEntry {
                    f_score: next_g.saturating_add(h),
                    g_score: next_g,
                    bends: cur.bends + u32::from(is_bend),
                    gx: nx_i as u16,
                    gy: ny_i as u16,
                    dir: next_dir as u8,
                    is_goal: false,
                }));
            }
        }
    }

    None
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
    let clean = simplify_orthogonal(&poly);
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

        let mut has_crossing = false;
        'outer: for (other_idx, other_pts) in polylines.iter().enumerate() {
            if other_idx == edge_idx || other_pts.len() < 2 {
                continue;
            }
            for other_seg in other_pts.windows(2) {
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
        let prepared = prepare_requests(&reqs, &indexed, 6.0, 12.0, 8.0);
        let grid = build_hanan_grid(&indexed, &prepared, 6.0, 12.0, 8.0);
        assert!(grid.nx() <= MAX_GRID_AXIS, "nx={} > 160", grid.nx());
        assert!(grid.ny() <= MAX_GRID_AXIS, "ny={} > 160", grid.ny());
    }
}
