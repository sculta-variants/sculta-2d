//! Narrow-waist 2D port/obstacle routing IR, router traits, and deterministic stub router.

use std::collections::BTreeMap;

use sculta_core::lint::Rect2D;
use serde::{Deserialize, Serialize};

/// Geometric tolerance for coordinate coincidence and orthogonality checks.
const EPS: f64 = 1e-6;
/// Minimum vertical/horizontal detour offset for wrap-around orthogonal routes.
const MIN_WRAP_DETOUR: f64 = 24.0;

/// Cardinal port attachment side on a node in 2D y-down SVG coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortSide {
    /// Top edge (`[0.0, -1.0]`).
    North,
    /// Bottom edge (`[0.0, 1.0]`).
    South,
    /// Right edge (`[1.0, 0.0]`).
    East,
    /// Left edge (`[-1.0, 0.0]`).
    West,
    /// Node center (`[0.0, 0.0]`).
    Center,
}

impl PortSide {
    /// Returns the unit outward normal in 2D y-down coordinates.
    #[must_use]
    pub const fn outward_normal(self) -> [f64; 2] {
        match self {
            Self::North => [0.0, -1.0],
            Self::South => [0.0, 1.0],
            Self::East => [1.0, 0.0],
            Self::West => [-1.0, 0.0],
            Self::Center => [0.0, 0.0],
        }
    }

    /// Returns the canonical `snake_case` port side name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::North => "north",
            Self::South => "south",
            Self::East => "east",
            Self::West => "west",
            Self::Center => "center",
        }
    }

    /// Parses a port side name (ASCII case-insensitive, trimmed).
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        if trimmed.eq_ignore_ascii_case("north") {
            Some(Self::North)
        } else if trimmed.eq_ignore_ascii_case("south") {
            Some(Self::South)
        } else if trimmed.eq_ignore_ascii_case("east") {
            Some(Self::East)
        } else if trimmed.eq_ignore_ascii_case("west") {
            Some(Self::West)
        } else if trimmed.eq_ignore_ascii_case("center") {
            Some(Self::Center)
        } else {
            None
        }
    }
}

/// Resolved endpoint anchor for a routed connector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortAnchor {
    /// Owning node identifier.
    pub node_id: String,
    /// Named port on the node.
    pub port_name: String,
    /// Absolute anchor coordinate `[x, y]`.
    pub point: [f64; 2],
    /// Outward exit/entry normal vector `[nx, ny]`.
    pub normal: [f64; 2],
}

/// Axis-aligned obstacle rectangle with routing clearance margin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Obstacle {
    /// Obstacle identifier (typically matching a node ID).
    pub id: String,
    /// Bounding rectangle in scene coordinates.
    pub rect: Rect2D,
    /// Extra clearance padding around `rect`.
    pub margin: f64,
}

/// Single edge routing request submitted to an [`EdgeRouter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteRequest {
    /// Stable edge identifier.
    pub id: String,
    /// Source port anchor.
    pub source: PortAnchor,
    /// Target port anchor.
    pub target: PortAnchor,
    /// Optional edge label text.
    pub label: Option<String>,
    /// When `true`, route using strictly horizontal/vertical segments.
    pub prefer_orthogonal: bool,
}

/// Computed polyline route and summary metrics for a single edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutedEdge {
    /// Stable edge identifier matching the originating [`RouteRequest`].
    pub id: String,
    /// Ordered polyline vertices `[x, y]`.
    pub points: Vec<[f64; 2]>,
    /// Number of direction changes (bends) along `points`.
    pub bends: usize,
    /// Number of proper crossings with other edges in the same routed batch.
    pub crossings: usize,
    /// Arc-length midpoint anchor for placing an edge label.
    pub label_anchor: [f64; 2],
}

/// Tunable geometric parameters and cost weights shared across routers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RouteConfig {
    /// Minimum clearance distance around obstacles and wrap-around detours.
    pub clearance: f64,
    /// Length of the straight exit/entry stub along each port normal.
    pub stub_len: f64,
    /// Cost weight per bend for cost-based routers (Phase 2.2+).
    pub bend_penalty: f64,
    /// Cost weight per edge crossing for cost-based routers (Phase 2.2+).
    pub crossing_penalty: f64,
}

impl Default for RouteConfig {
    fn default() -> Self {
        Self {
            clearance: 10.0,
            stub_len: 18.0,
            bend_penalty: 12.0,
            crossing_penalty: 40.0,
        }
    }
}

/// Narrow-waist edge-routing interface (Phase 2.1 stub router through Phase 2.2 A*).
pub trait EdgeRouter {
    /// Routes a batch of edges deterministically against the given obstacles and config.
    fn route_all(
        &self,
        obstacles: &[Obstacle],
        requests: &[RouteRequest],
        cfg: &RouteConfig,
    ) -> Vec<RoutedEdge>;
}

/// Optional hierarchical rank assignment seeder (implemented in Phase 2.2).
pub trait SugiyamaSeeder {
    /// Assigns non-negative integer ranks for `node_ids` given directed `(source, target)` edges.
    fn assign_ranks(
        &self,
        node_ids: &[String],
        edges: &[(String, String)],
    ) -> BTreeMap<String, usize>;
}

/// Deterministic Phase 2.1 orthogonal port-stub router.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrthogonalStubRouter;

impl EdgeRouter for OrthogonalStubRouter {
    fn route_all(
        &self,
        _obstacles: &[Obstacle],
        requests: &[RouteRequest],
        cfg: &RouteConfig,
    ) -> Vec<RoutedEdge> {
        let stub_len = sanitize_non_negative(cfg.stub_len);
        let detour = sanitize_non_negative(cfg.clearance).max(MIN_WRAP_DETOUR);

        let mut polylines = Vec::with_capacity(requests.len());
        for req in requests {
            let p_src = sanitize_point(req.source.point);
            let p_dst = sanitize_point(req.target.point);

            let raw = if !req.prefer_orthogonal {
                vec![p_src, p_dst]
            } else {
                let s_side = classify_side(req.source.normal);
                let t_side = classify_side(req.target.normal);
                let s_normal = s_side.outward_normal();
                let t_normal = t_side.outward_normal();

                let s_stub = if s_side == PortSide::Center {
                    p_src
                } else {
                    [
                        p_src[0] + s_normal[0] * stub_len,
                        p_src[1] + s_normal[1] * stub_len,
                    ]
                };
                let t_stub = if t_side == PortSide::Center {
                    p_dst
                } else {
                    [
                        p_dst[0] + t_normal[0] * stub_len,
                        p_dst[1] + t_normal[1] * stub_len,
                    ]
                };

                let mut pts = Vec::with_capacity(6);
                pts.push(p_src);
                if s_side != PortSide::Center {
                    pts.push(s_stub);
                }
                append_orthogonal_join(&mut pts, s_stub, s_side, t_stub, t_side, detour);
                if t_side != PortSide::Center {
                    pts.push(t_stub);
                }
                pts.push(p_dst);
                pts
            };

            polylines.push(simplify_orthogonal(&raw));
        }

        let crossings = count_crossings(&polylines);

        requests
            .iter()
            .zip(polylines)
            .zip(crossings)
            .map(|((req, points), edge_crossings)| {
                let bends = count_bends(&points);
                let label_anchor = midpoint_label_anchor(&points);
                RoutedEdge {
                    id: req.id.clone(),
                    points,
                    bends,
                    crossings: edge_crossings,
                    label_anchor,
                }
            })
            .collect()
    }
}

/// Counts direction changes (bends) along a polyline after removing redundant vertices.
#[must_use]
pub fn count_bends(points: &[[f64; 2]]) -> usize {
    let clean = simplify_orthogonal(points);
    if clean.len() < 3 {
        return 0;
    }

    let mut bends = 0;
    for win in clean.windows(3) {
        let d1 = [win[1][0] - win[0][0], win[1][1] - win[0][1]];
        let d2 = [win[2][0] - win[1][0], win[2][1] - win[1][1]];
        let len1 = hypot(d1[0], d1[1]);
        let len2 = hypot(d2[0], d2[1]);
        if len1 <= EPS || len2 <= EPS {
            continue;
        }
        let cross_norm = cross2(d1, d2) / (len1 * len2);
        let dot_norm = dot2(d1, d2) / (len1 * len2);
        if cross_norm.abs() > EPS || dot_norm < 0.0 {
            bends += 1;
        }
    }
    bends
}

/// Returns `true` if open segments `(a0, a1)` and `(b0, b1)` properly cross in their interiors.
///
/// Touching endpoints, shared endpoints, T-junctions, collinear overlaps, and degenerate segments
/// return `false`.
#[must_use]
pub fn segments_properly_cross(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2]) -> bool {
    if !is_finite_point(a0) || !is_finite_point(a1) || !is_finite_point(b0) || !is_finite_point(b1)
    {
        return false;
    }
    if points_close(a0, b0) || points_close(a0, b1) || points_close(a1, b0) || points_close(a1, b1)
    {
        return false;
    }

    let da = [a1[0] - a0[0], a1[1] - a0[1]];
    let db = [b1[0] - b0[0], b1[1] - b0[1]];
    let len_a = hypot(da[0], da[1]);
    let len_b = hypot(db[0], db[1]);
    if len_a <= EPS || len_b <= EPS {
        return false;
    }

    // Signed perpendicular distances from each segment's endpoints to the opposing line.
    let s1 = cross2(da, [b0[0] - a0[0], b0[1] - a0[1]]) / len_a;
    let s2 = cross2(da, [b1[0] - a0[0], b1[1] - a0[1]]) / len_a;
    let s3 = cross2(db, [a0[0] - b0[0], a0[1] - b0[1]]) / len_b;
    let s4 = cross2(db, [a1[0] - b0[0], a1[1] - b0[1]]) / len_b;

    let ab_straddle = (s1 > EPS && s2 < -EPS) || (s1 < -EPS && s2 > EPS);
    let ba_straddle = (s3 > EPS && s4 < -EPS) || (s3 < -EPS && s4 > EPS);
    ab_straddle && ba_straddle
}

/// Counts proper segment crossings involving each edge against all other edges in the batch.
///
/// Shared exact (within tolerance) endpoints and collinear overlaps are ignored.
#[must_use]
pub fn count_crossings(edges: &[Vec<[f64; 2]>]) -> Vec<usize> {
    let mut counts = vec![0usize; edges.len()];
    for i in 0..edges.len() {
        let edge_a = &edges[i];
        if edge_a.len() < 2 {
            continue;
        }
        for j in (i + 1)..edges.len() {
            let edge_b = &edges[j];
            if edge_b.len() < 2 {
                continue;
            }
            for seg_a in edge_a.windows(2) {
                for seg_b in edge_b.windows(2) {
                    if segments_properly_cross(seg_a[0], seg_a[1], seg_b[0], seg_b[1]) {
                        counts[i] += 1;
                        counts[j] += 1;
                    }
                }
            }
        }
    }
    counts
}

/// Computes the arc-length midpoint along a polyline for label placement.
#[must_use]
pub fn midpoint_label_anchor(points: &[[f64; 2]]) -> [f64; 2] {
    let mut first_finite: Option<[f64; 2]> = None;
    let mut last_finite: Option<[f64; 2]> = None;
    let mut total_len = 0.0;
    let mut prev: Option<[f64; 2]> = None;

    for &pt in points {
        if !is_finite_point(pt) {
            continue;
        }
        if first_finite.is_none() {
            first_finite = Some(pt);
        }
        if let Some(p0) = prev {
            total_len += hypot(pt[0] - p0[0], pt[1] - p0[1]);
        }
        prev = Some(pt);
        last_finite = Some(pt);
    }

    let Some(start) = first_finite else {
        return [0.0, 0.0];
    };
    if total_len <= EPS {
        return start;
    }

    let target = total_len * 0.5;
    let mut acc = 0.0;
    let mut seg_prev: Option<[f64; 2]> = None;

    for &pt in points {
        if !is_finite_point(pt) {
            continue;
        }
        if let Some(p0) = seg_prev {
            let seg_len = hypot(pt[0] - p0[0], pt[1] - p0[1]);
            if seg_len > EPS && acc + seg_len >= target {
                let t = ((target - acc) / seg_len).clamp(0.0, 1.0);
                return [p0[0] + (pt[0] - p0[0]) * t, p0[1] + (pt[1] - p0[1]) * t];
            }
            acc += seg_len;
        }
        seg_prev = Some(pt);
    }

    last_finite.unwrap_or(start)
}

/// Drops non-finite points, consecutive duplicates, and collinear forward interior points.
#[must_use]
pub fn simplify_orthogonal(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(points.len());
    for &pt in points {
        if !is_finite_point(pt) {
            continue;
        }
        if let Some(&last) = out.last()
            && points_close(last, pt)
        {
            continue;
        }
        while out.len() >= 2 {
            let p0 = out[out.len() - 2];
            let p1 = out[out.len() - 1];
            if is_collinear_forward(p0, p1, pt) {
                out.pop();
            } else {
                break;
            }
        }
        out.push(pt);
    }
    out
}

fn append_orthogonal_join(
    pts: &mut Vec<[f64; 2]>,
    s_stub: [f64; 2],
    s_side: PortSide,
    t_stub: [f64; 2],
    t_side: PortSide,
    detour: f64,
) {
    let dx = t_stub[0] - s_stub[0];
    let dy = t_stub[1] - s_stub[1];
    if dx.abs() <= EPS && dy.abs() <= EPS {
        return;
    }

    match (s_side, t_side) {
        (PortSide::East, PortSide::West) => {
            if dx >= -EPS {
                if dy.abs() > EPS {
                    let mid_x = 0.5 * (s_stub[0] + t_stub[0]);
                    pts.push([mid_x, s_stub[1]]);
                    pts.push([mid_x, t_stub[1]]);
                }
            } else {
                let lane_y = s_stub[1].max(t_stub[1]) + detour;
                pts.push([s_stub[0], lane_y]);
                pts.push([t_stub[0], lane_y]);
            }
        }
        (PortSide::West, PortSide::East) => {
            if dx <= EPS {
                if dy.abs() > EPS {
                    let mid_x = 0.5 * (s_stub[0] + t_stub[0]);
                    pts.push([mid_x, s_stub[1]]);
                    pts.push([mid_x, t_stub[1]]);
                }
            } else {
                let lane_y = s_stub[1].max(t_stub[1]) + detour;
                pts.push([s_stub[0], lane_y]);
                pts.push([t_stub[0], lane_y]);
            }
        }
        (PortSide::East, PortSide::East) => {
            if dy.abs() <= EPS && dx.abs() > EPS {
                let lane_y = s_stub[1].max(t_stub[1]) + detour;
                pts.push([s_stub[0], lane_y]);
                pts.push([t_stub[0], lane_y]);
            } else {
                let lane_x = s_stub[0].max(t_stub[0]);
                pts.push([lane_x, s_stub[1]]);
                pts.push([lane_x, t_stub[1]]);
            }
        }
        (PortSide::West, PortSide::West) => {
            if dy.abs() <= EPS && dx.abs() > EPS {
                let lane_y = s_stub[1].max(t_stub[1]) + detour;
                pts.push([s_stub[0], lane_y]);
                pts.push([t_stub[0], lane_y]);
            } else {
                let lane_x = s_stub[0].min(t_stub[0]);
                pts.push([lane_x, s_stub[1]]);
                pts.push([lane_x, t_stub[1]]);
            }
        }
        (PortSide::South, PortSide::North) => {
            if dy >= -EPS {
                if dx.abs() > EPS {
                    let mid_y = 0.5 * (s_stub[1] + t_stub[1]);
                    pts.push([s_stub[0], mid_y]);
                    pts.push([t_stub[0], mid_y]);
                }
            } else {
                let lane_x = s_stub[0].max(t_stub[0]) + detour;
                pts.push([lane_x, s_stub[1]]);
                pts.push([lane_x, t_stub[1]]);
            }
        }
        (PortSide::North, PortSide::South) => {
            if dy <= EPS {
                if dx.abs() > EPS {
                    let mid_y = 0.5 * (s_stub[1] + t_stub[1]);
                    pts.push([s_stub[0], mid_y]);
                    pts.push([t_stub[0], mid_y]);
                }
            } else {
                let lane_x = s_stub[0].max(t_stub[0]) + detour;
                pts.push([lane_x, s_stub[1]]);
                pts.push([lane_x, t_stub[1]]);
            }
        }
        (PortSide::South, PortSide::South) => {
            if dx.abs() <= EPS && dy.abs() > EPS {
                let lane_x = s_stub[0].max(t_stub[0]) + detour;
                pts.push([lane_x, s_stub[1]]);
                pts.push([lane_x, t_stub[1]]);
            } else {
                let lane_y = s_stub[1].max(t_stub[1]);
                pts.push([s_stub[0], lane_y]);
                pts.push([t_stub[0], lane_y]);
            }
        }
        (PortSide::North, PortSide::North) => {
            if dx.abs() <= EPS && dy.abs() > EPS {
                let lane_x = s_stub[0].max(t_stub[0]) + detour;
                pts.push([lane_x, s_stub[1]]);
                pts.push([lane_x, t_stub[1]]);
            } else {
                let lane_y = s_stub[1].min(t_stub[1]);
                pts.push([s_stub[0], lane_y]);
                pts.push([t_stub[0], lane_y]);
            }
        }
        (s @ (PortSide::East | PortSide::West), t @ (PortSide::North | PortSide::South)) => {
            let s_nx = s.outward_normal()[0];
            let t_ny = t.outward_normal()[1];
            let s_ok = dx * s_nx >= -EPS;
            let t_ok = dy * (-t_ny) >= -EPS;
            match (s_ok, t_ok) {
                (true, true) => {
                    pts.push([t_stub[0], s_stub[1]]);
                }
                (false, true) => {
                    let lane_y = if dy.abs() <= EPS {
                        t_stub[1] + t_ny * detour
                    } else {
                        0.5 * (s_stub[1] + t_stub[1])
                    };
                    pts.push([s_stub[0], lane_y]);
                    pts.push([t_stub[0], lane_y]);
                }
                (true, false) => {
                    let lane_x = if dx.abs() <= EPS {
                        s_stub[0] + s_nx * detour
                    } else {
                        0.5 * (s_stub[0] + t_stub[0])
                    };
                    pts.push([lane_x, s_stub[1]]);
                    pts.push([lane_x, t_stub[1]]);
                }
                (false, false) => {
                    pts.push([s_stub[0], t_stub[1]]);
                }
            }
        }
        (s @ (PortSide::North | PortSide::South), t @ (PortSide::East | PortSide::West)) => {
            let s_ny = s.outward_normal()[1];
            let t_nx = t.outward_normal()[0];
            let s_ok = dy * s_ny >= -EPS;
            let t_ok = dx * (-t_nx) >= -EPS;
            match (s_ok, t_ok) {
                (true, true) => {
                    pts.push([s_stub[0], t_stub[1]]);
                }
                (false, true) => {
                    let lane_x = if dx.abs() <= EPS {
                        t_stub[0] + t_nx * detour
                    } else {
                        0.5 * (s_stub[0] + t_stub[0])
                    };
                    pts.push([lane_x, s_stub[1]]);
                    pts.push([lane_x, t_stub[1]]);
                }
                (true, false) => {
                    let lane_y = if dy.abs() <= EPS {
                        s_stub[1] + s_ny * detour
                    } else {
                        0.5 * (s_stub[1] + t_stub[1])
                    };
                    pts.push([s_stub[0], lane_y]);
                    pts.push([t_stub[0], lane_y]);
                }
                (false, false) => {
                    pts.push([t_stub[0], s_stub[1]]);
                }
            }
        }
        (PortSide::Center, PortSide::Center) => {
            if dx.abs() > EPS && dy.abs() > EPS {
                pts.push([t_stub[0], s_stub[1]]);
            }
        }
        (PortSide::Center, t @ (PortSide::East | PortSide::West)) => {
            let t_nx = t.outward_normal()[0];
            if dx * (-t_nx) >= -EPS {
                if dx.abs() > EPS && dy.abs() > EPS {
                    pts.push([s_stub[0], t_stub[1]]);
                }
            } else if dy.abs() <= EPS {
                let lane_y = s_stub[1].max(t_stub[1]) + detour;
                pts.push([s_stub[0], lane_y]);
                pts.push([t_stub[0], lane_y]);
            } else {
                pts.push([s_stub[0], t_stub[1]]);
            }
        }
        (PortSide::Center, t @ (PortSide::North | PortSide::South)) => {
            let t_ny = t.outward_normal()[1];
            if dy * (-t_ny) >= -EPS {
                if dx.abs() > EPS && dy.abs() > EPS {
                    pts.push([t_stub[0], s_stub[1]]);
                }
            } else if dx.abs() <= EPS {
                let lane_x = s_stub[0].max(t_stub[0]) + detour;
                pts.push([lane_x, s_stub[1]]);
                pts.push([lane_x, t_stub[1]]);
            } else {
                pts.push([t_stub[0], s_stub[1]]);
            }
        }
        (s @ (PortSide::East | PortSide::West), PortSide::Center) => {
            let s_nx = s.outward_normal()[0];
            if dx * s_nx >= -EPS {
                if dx.abs() > EPS && dy.abs() > EPS {
                    pts.push([t_stub[0], s_stub[1]]);
                }
            } else if dy.abs() <= EPS {
                let lane_y = s_stub[1].max(t_stub[1]) + detour;
                pts.push([s_stub[0], lane_y]);
                pts.push([t_stub[0], lane_y]);
            } else {
                pts.push([s_stub[0], t_stub[1]]);
            }
        }
        (s @ (PortSide::North | PortSide::South), PortSide::Center) => {
            let s_ny = s.outward_normal()[1];
            if dy * s_ny >= -EPS {
                if dx.abs() > EPS && dy.abs() > EPS {
                    pts.push([s_stub[0], t_stub[1]]);
                }
            } else if dx.abs() <= EPS {
                let lane_x = s_stub[0].max(t_stub[0]) + detour;
                pts.push([lane_x, s_stub[1]]);
                pts.push([lane_x, t_stub[1]]);
            } else {
                pts.push([t_stub[0], s_stub[1]]);
            }
        }
    }
}

fn classify_side(normal: [f64; 2]) -> PortSide {
    if !is_finite_point(normal) {
        return PortSide::Center;
    }
    let len = hypot(normal[0], normal[1]);
    if len <= EPS {
        return PortSide::Center;
    }
    if normal[0].abs() >= normal[1].abs() {
        if normal[0] >= 0.0 {
            PortSide::East
        } else {
            PortSide::West
        }
    } else if normal[1] >= 0.0 {
        PortSide::South
    } else {
        PortSide::North
    }
}

fn sanitize_point(pt: [f64; 2]) -> [f64; 2] {
    [
        if pt[0].is_finite() { pt[0] } else { 0.0 },
        if pt[1].is_finite() { pt[1] } else { 0.0 },
    ]
}

fn sanitize_non_negative(val: f64) -> f64 {
    if val.is_finite() && val > 0.0 {
        val
    } else {
        0.0
    }
}

fn is_finite_point(pt: [f64; 2]) -> bool {
    pt[0].is_finite() && pt[1].is_finite()
}

fn points_close(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= EPS && (a[1] - b[1]).abs() <= EPS
}

fn is_collinear_forward(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> bool {
    let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
    let d2 = [p2[0] - p1[0], p2[1] - p1[1]];
    let len1 = hypot(d1[0], d1[1]);
    let len2 = hypot(d2[0], d2[1]);
    if len1 <= EPS || len2 <= EPS {
        return true;
    }
    let cross_norm = cross2(d1, d2) / (len1 * len2);
    let dot_norm = dot2(d1, d2) / (len1 * len2);
    cross_norm.abs() <= EPS && dot_norm > 0.0
}

fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn hypot(dx: f64, dy: f64) -> f64 {
    dx.hypot(dy)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(
            points.len() >= 2,
            "expected at least 2 points, got {points:?}"
        );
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

    fn assert_exit_and_entry_normals(points: &[[f64; 2]], src_side: PortSide, dst_side: PortSide) {
        if src_side != PortSide::Center && points.len() >= 2 {
            let d = [points[1][0] - points[0][0], points[1][1] - points[0][1]];
            let n = src_side.outward_normal();
            assert!(
                dot2(d, n) > EPS,
                "source exit {d:?} does not follow {src_side:?} normal {n:?} in {points:?}"
            );
        }
        if dst_side != PortSide::Center && points.len() >= 2 {
            let k = points.len();
            let d = [
                points[k - 1][0] - points[k - 2][0],
                points[k - 1][1] - points[k - 2][1],
            ];
            let n = dst_side.outward_normal();
            assert!(
                dot2(d, n) < -EPS,
                "target entry {d:?} does not oppose {dst_side:?} normal {n:?} in {points:?}"
            );
        }
    }

    #[test]
    fn port_side_normals_names_and_serde() {
        let cases = [
            (PortSide::North, "north", [0.0, -1.0]),
            (PortSide::South, "south", [0.0, 1.0]),
            (PortSide::East, "east", [1.0, 0.0]),
            (PortSide::West, "west", [-1.0, 0.0]),
            (PortSide::Center, "center", [0.0, 0.0]),
        ];
        for (side, name, normal) in cases {
            assert_eq!(side.as_str(), name);
            assert_eq!(side.outward_normal(), normal);
            assert_eq!(PortSide::parse_name(name), Some(side));
            assert_eq!(
                PortSide::parse_name(&format!("  {} ", name.to_uppercase())),
                Some(side)
            );

            let json = serde_json::to_string(&side).expect("serialize PortSide");
            assert_eq!(json, format!("\"{name}\""));
            let back: PortSide = serde_json::from_str(&json).expect("deserialize PortSide");
            assert_eq!(back, side);
        }
        assert_eq!(PortSide::parse_name("northeast"), None);
        assert_eq!(PortSide::parse_name(""), None);
    }

    #[test]
    fn route_config_default_matches_spec() {
        let cfg = RouteConfig::default();
        assert_eq!(cfg.clearance, 10.0);
        assert_eq!(cfg.stub_len, 18.0);
        assert_eq!(cfg.bend_penalty, 12.0);
        assert_eq!(cfg.crossing_penalty, 40.0);
    }

    #[test]
    fn simplify_orthogonal_drops_duplicates_and_collinear() {
        let input = [
            [0.0, 0.0],
            [0.0, 0.0],
            [5.0, 0.0],
            [10.0, 0.0],
            [10.0, 4.0],
            [10.0, 10.0],
            [10.0, 10.0],
        ];
        assert_eq!(
            simplify_orthogonal(&input),
            vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]
        );
        assert_eq!(simplify_orthogonal(&[]), Vec::<[f64; 2]>::new());
        assert_eq!(simplify_orthogonal(&[[3.0, 4.0]]), vec![[3.0, 4.0]]);
        assert_eq!(
            simplify_orthogonal(&[[0.0, 0.0], [f64::NAN, 1.0], [10.0, 0.0]]),
            vec![[0.0, 0.0], [10.0, 0.0]]
        );
    }

    #[test]
    fn simplify_preserves_reversal_and_count_bends_counts_it() {
        let pts = [[0.0, 0.0], [10.0, 0.0], [5.0, 0.0]];
        assert_eq!(simplify_orthogonal(&pts), pts.to_vec());
        assert_eq!(count_bends(&pts), 1);
    }

    #[test]
    fn count_bends_basic_shapes() {
        assert_eq!(count_bends(&[]), 0);
        assert_eq!(count_bends(&[[0.0, 0.0]]), 0);
        assert_eq!(count_bends(&[[0.0, 0.0], [10.0, 0.0]]), 0);
        assert_eq!(count_bends(&[[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]]), 0);
        assert_eq!(count_bends(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]), 1);
        assert_eq!(
            count_bends(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [20.0, 10.0]]),
            2
        );
    }

    #[test]
    fn segments_properly_cross_cases() {
        // Proper orthogonal cross.
        assert!(segments_properly_cross(
            [0.0, 5.0],
            [10.0, 5.0],
            [5.0, 0.0],
            [5.0, 10.0]
        ));
        // Proper diagonal cross.
        assert!(segments_properly_cross(
            [0.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [10.0, 0.0]
        ));
        // Shared endpoint is NOT a crossing.
        assert!(!segments_properly_cross(
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0]
        ));
        // T-junction is NOT a proper crossing.
        assert!(!segments_properly_cross(
            [0.0, 5.0],
            [10.0, 5.0],
            [5.0, 5.0],
            [5.0, 10.0]
        ));
        // Collinear overlap is NOT a proper crossing.
        assert!(!segments_properly_cross(
            [0.0, 0.0],
            [10.0, 0.0],
            [5.0, 0.0],
            [15.0, 0.0]
        ));
        // Parallel disjoint segments.
        assert!(!segments_properly_cross(
            [0.0, 0.0],
            [10.0, 0.0],
            [0.0, 5.0],
            [10.0, 5.0]
        ));
        // Degenerate and non-finite inputs never panic or report true.
        assert!(!segments_properly_cross(
            [5.0, 5.0],
            [5.0, 5.0],
            [0.0, 5.0],
            [10.0, 5.0]
        ));
        assert!(!segments_properly_cross(
            [f64::NAN, 0.0],
            [10.0, 0.0],
            [5.0, -5.0],
            [5.0, 5.0]
        ));
    }

    #[test]
    fn count_crossings_ignores_shared_endpoints() {
        let edges = vec![
            vec![[0.0, 5.0], [10.0, 5.0]],
            vec![[5.0, 0.0], [5.0, 10.0]],
            vec![[0.0, 5.0], [0.0, 12.0]], // shares (0,5) with edge 0
            vec![[20.0, 0.0], [20.0, 10.0]],
        ];
        assert_eq!(count_crossings(&edges), vec![1, 1, 0, 0]);
        assert_eq!(count_crossings(&[]), Vec::<usize>::new());
    }

    #[test]
    fn midpoint_label_anchor_arc_length() {
        assert_eq!(midpoint_label_anchor(&[]), [0.0, 0.0]);
        assert_eq!(midpoint_label_anchor(&[[7.0, 9.0]]), [7.0, 9.0]);
        assert_eq!(
            midpoint_label_anchor(&[[0.0, 0.0], [10.0, 0.0]]),
            [5.0, 0.0]
        );
        // L-shape with lengths 20 and 80 -> total 100, midpoint at distance 50 => (20, 30).
        let anchor = midpoint_label_anchor(&[[0.0, 0.0], [20.0, 0.0], [20.0, 80.0]]);
        assert!((anchor[0] - 20.0).abs() <= EPS);
        assert!((anchor[1] - 30.0).abs() <= EPS);
        // All-degenerate polyline falls back safely without NaN.
        assert_eq!(midpoint_label_anchor(&[[4.0, 4.0], [4.0, 4.0]]), [4.0, 4.0]);
    }

    #[test]
    fn router_aligned_straight_and_forward_z() {
        let router = OrthogonalStubRouter;
        let cfg = RouteConfig::default();

        let out = router.route_all(
            &[],
            &[
                req(
                    "straight",
                    anchor("a", PortSide::East, [100.0, 50.0]),
                    anchor("b", PortSide::West, [220.0, 50.0]),
                    true,
                ),
                req(
                    "z_horiz",
                    anchor("a", PortSide::East, [100.0, 50.0]),
                    anchor("b", PortSide::West, [220.0, 110.0]),
                    true,
                ),
                req(
                    "z_vert",
                    anchor("a", PortSide::South, [100.0, 50.0]),
                    anchor("b", PortSide::North, [160.0, 180.0]),
                    true,
                ),
            ],
            &cfg,
        );

        assert_eq!(out[0].points, vec![[100.0, 50.0], [220.0, 50.0]]);
        assert_eq!(out[0].bends, 0);
        assert_eq!(out[0].label_anchor, [160.0, 50.0]);

        assert_strictly_orthogonal(&out[1].points);
        assert_exit_and_entry_normals(&out[1].points, PortSide::East, PortSide::West);
        assert_eq!(out[1].bends, 2);

        assert_strictly_orthogonal(&out[2].points);
        assert_exit_and_entry_normals(&out[2].points, PortSide::South, PortSide::North);
        assert_eq!(out[2].bends, 2);
    }

    #[test]
    fn router_wrap_around_east_to_west_detours_cleanly() {
        let router = OrthogonalStubRouter;
        let cfg = RouteConfig::default();
        let out = router.route_all(
            &[],
            &[req(
                "wrap",
                anchor("a", PortSide::East, [200.0, 100.0]),
                anchor("b", PortSide::West, [100.0, 100.0]),
                true,
            )],
            &cfg,
        );
        let edge = &out[0];
        assert_strictly_orthogonal(&edge.points);
        assert_exit_and_entry_normals(&edge.points, PortSide::East, PortSide::West);
        assert_eq!(edge.bends, 4);
        assert!(
            edge.points.iter().any(|p| p[1] >= 100.0 + MIN_WRAP_DETOUR),
            "expected wrap detour >= 24px below, got {:?}",
            edge.points
        );
        assert_eq!(edge.label_anchor, [150.0, 124.0]);
    }

    #[test]
    fn router_all_port_pairs_are_orthogonal_and_respect_normals() {
        let router = OrthogonalStubRouter;
        let cfg = RouteConfig::default();
        let sides = [
            PortSide::North,
            PortSide::South,
            PortSide::East,
            PortSide::West,
            PortSide::Center,
        ];
        let offsets = [
            [120.0, 0.0],
            [-120.0, 0.0],
            [0.0, 120.0],
            [0.0, -120.0],
            [120.0, 90.0],
            [-120.0, 90.0],
            [120.0, -90.0],
            [-120.0, -90.0],
        ];

        for &s in &sides {
            for &t in &sides {
                for &off in &offsets {
                    let src = anchor("a", s, [200.0, 200.0]);
                    let dst = anchor("b", t, [200.0 + off[0], 200.0 + off[1]]);
                    let out = router.route_all(&[], &[req("e", src, dst, true)], &cfg);
                    let edge = &out[0];
                    assert_strictly_orthogonal(&edge.points);
                    assert_exit_and_entry_normals(&edge.points, s, t);
                    assert_eq!(edge.bends, count_bends(&edge.points));
                    assert!(is_finite_point(edge.label_anchor));
                }
            }
        }
    }

    #[test]
    fn router_direct_non_orthogonal_mode() {
        let router = OrthogonalStubRouter;
        let cfg = RouteConfig::default();
        let out = router.route_all(
            &[],
            &[req(
                "diag",
                anchor("a", PortSide::East, [0.0, 0.0]),
                anchor("b", PortSide::West, [100.0, 50.0]),
                false,
            )],
            &cfg,
        );
        assert_eq!(out[0].points, vec![[0.0, 0.0], [100.0, 50.0]]);
        assert_eq!(out[0].bends, 0);
        assert_eq!(out[0].label_anchor, [50.0, 25.0]);
    }

    #[test]
    fn router_populates_batch_crossings_and_is_deterministic() {
        let router = OrthogonalStubRouter;
        let cfg = RouteConfig::default();
        let obstacles = vec![Obstacle {
            id: "obs".to_owned(),
            rect: Rect2D::new(0.0, 0.0, 10.0, 10.0),
            margin: 4.0,
        }];
        let requests = vec![
            req(
                "h",
                anchor("a", PortSide::East, [0.0, 100.0]),
                anchor("b", PortSide::West, [200.0, 100.0]),
                true,
            ),
            req(
                "v",
                anchor("c", PortSide::South, [100.0, 0.0]),
                anchor("d", PortSide::North, [100.0, 200.0]),
                true,
            ),
        ];

        let run1 = router.route_all(&obstacles, &requests, &cfg);
        let run2 = router.route_all(&obstacles, &requests, &cfg);
        assert_eq!(run1, run2);
        assert_eq!(run1[0].crossings, 1);
        assert_eq!(run1[1].crossings, 1);
    }

    #[test]
    fn router_handles_non_finite_and_zero_config_without_panic() {
        let router = OrthogonalStubRouter;
        let cfg = RouteConfig {
            clearance: f64::NAN,
            stub_len: -5.0,
            bend_penalty: f64::INFINITY,
            crossing_penalty: -1.0,
        };
        let requests = vec![req(
            "bad",
            PortAnchor {
                node_id: "a".to_owned(),
                port_name: "weird".to_owned(),
                point: [f64::NAN, f64::INFINITY],
                normal: [0.0, 0.0],
            },
            PortAnchor {
                node_id: "b".to_owned(),
                port_name: "east".to_owned(),
                point: [50.0, 50.0],
                normal: [f64::NEG_INFINITY, 1.0],
            },
            true,
        )];
        let out = router.route_all(&[], &requests, &cfg);
        assert_eq!(out.len(), 1);
        for &pt in &out[0].points {
            assert!(is_finite_point(pt));
        }
        assert!(is_finite_point(out[0].label_anchor));
    }

    #[test]
    fn sugiyama_seeder_trait_is_implementable() {
        struct DummySeeder;
        impl SugiyamaSeeder for DummySeeder {
            fn assign_ranks(
                &self,
                node_ids: &[String],
                _edges: &[(String, String)],
            ) -> BTreeMap<String, usize> {
                node_ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| (id.clone(), i))
                    .collect()
            }
        }
        let ranks = DummySeeder.assign_ranks(&["a".to_owned(), "b".to_owned()], &[]);
        assert_eq!(ranks.get("a"), Some(&0));
        assert_eq!(ranks.get("b"), Some(&1));
    }
}
