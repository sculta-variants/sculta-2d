//! Deterministic `rstar::RTree`-backed multi-slot edge-label placement solver.
//!
//! Scores candidate label slots along each edge's longest qualifying straight segments
//! (plus an anchor fallback ring) against static node/container-header obstacles,
//! routed segments of unrelated edges, incrementally placed sibling labels, and
//! optional explicit canvas bounds.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use rstar::{AABB, RTree, RTreeObject};
use sculta_core::lint::Rect2D;

/// Minimum length of a straight polyline segment eligible for multi-station slot sampling.
const MIN_QUALIFYING_SEGMENT_LEN: f64 = 12.0;

/// Maximum number of longest qualifying segments sampled per label request.
const MAX_SAMPLED_SEGMENTS: usize = 6;

/// Parametric stations sampled along each qualifying straight segment.
const SEGMENT_STATIONS: [f64; 9] = [0.5, 0.35, 0.65, 0.2, 0.8, 0.08, 0.92, 0.0, 1.0];

/// Floating-point tolerance for boundary contact vs strict overlap/overflow.
const GEOM_EPS: f64 = 1e-9;

/// Heavy penalty for overlapping a node/header obstacle or previously placed label within clearance.
const OBSTACLE_OVERLAP_BASE: f64 = 10_000.0;
const OBSTACLE_OVERLAP_AREA_WEIGHT: f64 = 100.0;

/// Strong penalty for touching or crossing an unrelated edge's routed segment.
const FOREIGN_EDGE_BASE: f64 = 500.0;
const FOREIGN_EDGE_LEN_WEIGHT: f64 = 10.0;

/// Milder penalty for sitting inside the `clearance` halo of an unrelated edge segment.
const FOREIGN_EDGE_NEAR_BASE: f64 = 60.0;
const FOREIGN_EDGE_NEAR_LEN_WEIGHT: f64 = 2.0;

/// Tie-break penalty per progressive stacked offset row beyond `d_near`/`d_far` so
/// shifting along the edge at `d_near`/`d_far` is preferred before stacking far away,
/// while stacking still decisively beats crossing a foreign edge or obstacle.
const STACK_TIER_PENALTY_STEP: f64 = 20.0;

/// Heavy penalty for extending outside explicit `canvas_bounds`.
const CANVAS_CLIP_BASE: f64 = 20_000.0;
const CANVAS_CLIP_DIST_WEIGHT: f64 = 100.0;

/// Mild preference penalties for tie-breaking among clean slots.
const OWN_EDGE_CENTER_PENALTY: f64 = 5.0;
const SECONDARY_SIDE_NUDGE: f64 = 0.25;
const FALLBACK_RING_PENALTY: f64 = 80.0;
const ANCHOR_DIST_LINEAR_WEIGHT: f64 = 0.2;
const ANCHOR_DIST_CAP: f64 = 300.0;
const ANCHOR_DIST_TAIL_WEIGHT: f64 = 1e-4;

/// Neighborhood padding used when counting nearby obstacles/labels for constraint ordering.
const CONSTRAINT_NEIGHBOR_PAD: f64 = 32.0;
const CONSTRAINT_DENSITY_WEIGHT: f64 = 24.0;

/// Input request describing a single edge label to place.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelCandidateRequest {
    /// Unique identifier for the label (used as the output map key and deterministic tie-breaker).
    pub id: String,
    /// Identifier of the edge owning this label (excluded from foreign-edge crossing penalties).
    pub edge_id: String,
    /// Routed polyline vertices of the owning edge.
    pub points: Vec<[f64; 2]>,
    /// Preferred anchor coordinate (e.g., polyline midpoint).
    pub anchor: [f64; 2],
    /// Label bounding width.
    pub width: f64,
    /// Label bounding height.
    pub height: f64,
}

/// Static rectangular obstacle (solid node or container header) that edge labels should avoid.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelObstacle {
    /// Identifier of the obstacle (node or container header).
    pub id: String,
    /// Axis-aligned obstacle rectangle.
    pub rect: Rect2D,
}

/// Routed line segment belonging to an edge, used to penalize labels crossing unrelated edges.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeSegmentObstacle {
    /// Identifier of the edge owning this segment.
    pub edge_id: String,
    /// Segment start point `[x, y]`.
    pub p0: [f64; 2],
    /// Segment end point `[x, y]`.
    pub p1: [f64; 2],
}

/// Configuration parameters for [`place_edge_labels`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabelerConfig {
    /// Minimum desired clearance margin around nodes, container headers, and sibling labels.
    pub clearance: f64,
    /// Optional explicit canvas safe-zone rectangle that labels should remain inside.
    pub canvas_bounds: Option<Rect2D>,
}

impl Default for LabelerConfig {
    fn default() -> Self {
        Self {
            clearance: 4.0,
            canvas_bounds: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct IndexedRect {
    rect: Rect2D,
}

impl RTreeObject for IndexedRect {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners([self.rect.x0, self.rect.y0], [self.rect.x1, self.rect.y1])
    }
}

#[derive(Debug, Clone, Copy)]
struct IndexedSegment {
    seg_idx: usize,
    env: AABB<[f64; 2]>,
}

impl RTreeObject for IndexedSegment {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        self.env
    }
}

#[derive(Debug, Clone, Copy)]
struct IndexedAnchor {
    req_idx: usize,
    pos: [f64; 2],
}

impl RTreeObject for IndexedAnchor {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_point(self.pos)
    }
}

#[derive(Debug, Clone, Copy)]
struct StraightSegment {
    seg_idx: usize,
    p0: [f64; 2],
    p1: [f64; 2],
    len: f64,
}

#[derive(Debug, Clone, Copy)]
struct CandidateSlot {
    rect: Rect2D,
    preference_penalty: f64,
}

fn clean_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn sanitize_coord(v: f64) -> f64 {
    if v.is_finite() { clean_zero(v) } else { 0.0 }
}

fn sanitize_extent(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        clean_zero(v)
    } else {
        0.0
    }
}

fn sanitize_clearance(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        clean_zero(v)
    } else {
        0.0
    }
}

fn point_is_finite(p: [f64; 2]) -> bool {
    p[0].is_finite() && p[1].is_finite()
}

fn rect_is_finite(r: Rect2D) -> bool {
    r.x0.is_finite() && r.y0.is_finite() && r.x1.is_finite() && r.y1.is_finite()
}

fn normalize_finite_rect(r: Rect2D) -> Option<Rect2D> {
    if !rect_is_finite(r) {
        return None;
    }
    let norm = Rect2D::new(
        clean_zero(r.x0),
        clean_zero(r.y0),
        clean_zero(r.x1),
        clean_zero(r.y1),
    );
    rect_is_finite(norm).then_some(norm)
}

fn centered_rect(cx: f64, cy: f64, width: f64, height: f64) -> Option<Rect2D> {
    let hw = width * 0.5;
    let hh = height * 0.5;
    let x0 = cx - hw;
    let y0 = cy - hh;
    let x1 = cx + hw;
    let y1 = cy + hh;
    if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
        return None;
    }
    Some(Rect2D::new(
        clean_zero(x0),
        clean_zero(y0),
        clean_zero(x1),
        clean_zero(y1),
    ))
}

fn expand_rect(rect: Rect2D, margin: f64) -> Rect2D {
    Rect2D::new(
        rect.x0 - margin,
        rect.y0 - margin,
        rect.x1 + margin,
        rect.y1 + margin,
    )
}

fn rect_overlap_penalty_against(cand: Rect2D, obs: Rect2D, clearance: f64) -> f64 {
    let inflated = expand_rect(obs, clearance);
    if !rect_is_finite(inflated) {
        return 0.0;
    }
    let overlaps = cand.x0 < inflated.x1 - GEOM_EPS
        && cand.x1 > inflated.x0 + GEOM_EPS
        && cand.y0 < inflated.y1 - GEOM_EPS
        && cand.y1 > inflated.y0 + GEOM_EPS;
    if !overlaps {
        return 0.0;
    }
    let area = cand.intersection_area(&inflated);
    let safe_area = if area.is_finite() { area } else { 0.0 };
    OBSTACLE_OVERLAP_BASE + OBSTACLE_OVERLAP_AREA_WEIGHT * safe_area
}

/// Exact Liang-Barsky segment-vs-AABB clipping.
///
/// Returns `Some(overlap_length)` when segment `[p0, p1]` intersects the closed rectangle `rect`,
/// or `None` when completely disjoint.
fn segment_rect_overlap_len(p0: [f64; 2], p1: [f64; 2], rect: Rect2D) -> Option<f64> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    if !dx.is_finite() || !dy.is_finite() {
        return None;
    }
    let mut t_enter = 0.0_f64;
    let mut t_exit = 1.0_f64;

    if dx == 0.0 {
        if p0[0] < rect.x0 || p0[0] > rect.x1 {
            return None;
        }
    } else {
        let inv = 1.0 / dx;
        let t1 = (rect.x0 - p0[0]) * inv;
        let t2 = (rect.x1 - p0[0]) * inv;
        let (tmin, tmax) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        t_enter = t_enter.max(tmin);
        t_exit = t_exit.min(tmax);
        if t_enter > t_exit {
            return None;
        }
    }

    if dy == 0.0 {
        if p0[1] < rect.y0 || p0[1] > rect.y1 {
            return None;
        }
    } else {
        let inv = 1.0 / dy;
        let t1 = (rect.y0 - p0[1]) * inv;
        let t2 = (rect.y1 - p0[1]) * inv;
        let (tmin, tmax) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        t_enter = t_enter.max(tmin);
        t_exit = t_exit.min(tmax);
        if t_enter > t_exit {
            return None;
        }
    }

    let seg_len = dx.hypot(dy);
    let overlap = ((t_exit - t_enter).max(0.0)) * seg_len;
    Some(if overlap.is_finite() { overlap } else { 0.0 })
}

/// Maximum preferred separation between a pill and its closest owner segment.
#[must_use]
pub fn near_limit(height: f64, clearance: f64) -> f64 {
    height.max(clearance + 10.0)
}

/// Minimum Euclidean distance from a closed label rectangle to a finite polyline.
/// For a disjoint diagonal segment the closest pair includes a corner or an endpoint.
#[must_use]
pub fn owner_gap(rect: Rect2D, points: &[[f64; 2]]) -> f64 {
    let point_gap = |[x, y]: [f64; 2]| {
        (rect.x0 - x)
            .max(x - rect.x1)
            .max(0.0)
            .hypot((rect.y0 - y).max(y - rect.y1).max(0.0))
    };
    if let [p] = points {
        return point_gap(*p);
    }
    let mut gap = f64::INFINITY;
    for w in points.windows(2) {
        let (a, b) = (w[0], w[1]);
        if !point_is_finite(a) || !point_is_finite(b) {
            continue;
        }
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        if dx == 0.0 || dy == 0.0 {
            let x = (rect.x0 - a[0].max(b[0]))
                .max(a[0].min(b[0]) - rect.x1)
                .max(0.0);
            let y = (rect.y0 - a[1].max(b[1]))
                .max(a[1].min(b[1]) - rect.y1)
                .max(0.0);
            gap = gap.min(x.hypot(y));
        } else {
            if segment_rect_overlap_len(a, b, rect).is_some() {
                return 0.0;
            }
            gap = gap.min(point_gap(a)).min(point_gap(b));
            for x in [rect.x0, rect.x1] {
                for y in [rect.y0, rect.y1] {
                    let t =
                        (((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
                    gap = gap.min((x - a[0] - t * dx).hypot(y - a[1] - t * dy));
                }
            }
        }
    }
    gap
}

fn extract_qualifying_segments(points: &[[f64; 2]]) -> Vec<StraightSegment> {
    let mut segs = Vec::new();
    for (seg_idx, window) in points.windows(2).enumerate() {
        let p0 = window[0];
        let p1 = window[1];
        if !point_is_finite(p0) || !point_is_finite(p1) {
            continue;
        }
        let len = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
        if len.is_finite() && len >= MIN_QUALIFYING_SEGMENT_LEN {
            segs.push(StraightSegment {
                seg_idx,
                p0,
                p1,
                len,
            });
        }
    }
    segs.sort_by(|a, b| {
        b.len
            .total_cmp(&a.len)
            .then_with(|| a.seg_idx.cmp(&b.seg_idx))
    });
    segs.truncate(MAX_SAMPLED_SEGMENTS);
    segs
}

fn canonical_normals(dx: f64, dy: f64, len: f64) -> ([f64; 2], [f64; 2]) {
    let tx = dx / len;
    let ty = dy / len;
    if dx.abs() >= dy.abs() {
        // Horizontal-dominant: prefer above (negative Y) before below (positive Y).
        if dy == 0.0 {
            ([0.0, -1.0], [0.0, 1.0])
        } else {
            let mut n = [-ty, tx];
            if n[1] > 0.0 {
                n = [-n[0], -n[1]];
            }
            (n, [-n[0], -n[1]])
        }
    } else {
        // Vertical-dominant: prefer left (negative X) before right (positive X).
        if dx == 0.0 {
            ([-1.0, 0.0], [1.0, 0.0])
        } else {
            let mut n = [-ty, tx];
            if n[0] > 0.0 {
                n = [-n[0], -n[1]];
            }
            (n, [-n[0], -n[1]])
        }
    }
}

fn push_slot(
    slots: &mut Vec<CandidateSlot>,
    cx: f64,
    cy: f64,
    width: f64,
    height: f64,
    preference_penalty: f64,
) {
    if let Some(rect) = centered_rect(cx, cy, width, height) {
        slots.push(CandidateSlot {
            rect,
            preference_penalty,
        });
    }
}

fn generate_candidates(
    segments: &[StraightSegment],
    points: &[[f64; 2]],
    anchor: [f64; 2],
    width: f64,
    height: f64,
    clearance: f64,
) -> Vec<CandidateSlot> {
    let mut slots = Vec::with_capacity(segments.len() * SEGMENT_STATIONS.len() * 11 + 29);
    let hw = width * 0.5;
    let hh = height * 0.5;

    // 1. Multi-station slots along the longest qualifying straight segments.
    for seg in segments {
        let dx = seg.p1[0] - seg.p0[0];
        let dy = seg.p1[1] - seg.p0[1];
        let (n_neg, n_pos) = canonical_normals(dx, dy, seg.len);
        let half_perp = hw * n_neg[0].abs() + hh * n_neg[1].abs();
        let d_near = half_perp + clearance + 2.0;
        let d_far = half_perp + clearance + 10.0;
        let row_pitch = 2.0 * half_perp + clearance + 2.0;
        let lane_step = 8.0;
        let tiers = [
            (d_near, 0.0),
            (d_far, 0.0),
            (
                d_near + 1.0 * (row_pitch + lane_step),
                1.0 * STACK_TIER_PENALTY_STEP,
            ),
            (
                d_near + 2.0 * (row_pitch + lane_step),
                2.0 * STACK_TIER_PENALTY_STEP,
            ),
            (
                d_near + 3.0 * (row_pitch + lane_step),
                3.0 * STACK_TIER_PENALTY_STEP,
            ),
        ];

        // A dogleg can split the free span between facing ports. Project the
        // terminal midpoint too, so both ends of a tight pill have equal room.
        let mid = points
            .first()
            .zip(points.last())
            .map(|(a, b)| {
                let x = (a[0] + b[0]) * 0.5 - seg.p0[0];
                let y = (a[1] + b[1]) * 0.5 - seg.p0[1];
                (x * dx + y * dy) / (seg.len * seg.len)
            })
            .filter(|t| (0.0..=1.0).contains(t) && (*t - 0.5).abs() > GEOM_EPS);
        for t in SEGMENT_STATIONS.into_iter().chain(mid) {
            let sx = seg.p0[0] + t * dx;
            let sy = seg.p0[1] + t * dy;

            // Centered on segment.
            push_slot(&mut slots, sx, sy, width, height, OWN_EDGE_CENTER_PENALTY);

            // Perpendicular offsets: primary side (above / left) then secondary side (below / right).
            for (d, tier_pen) in tiers {
                push_slot(
                    &mut slots,
                    sx + n_neg[0] * d,
                    sy + n_neg[1] * d,
                    width,
                    height,
                    tier_pen,
                );
                push_slot(
                    &mut slots,
                    sx + n_pos[0] * d,
                    sy + n_pos[1] * d,
                    width,
                    height,
                    tier_pen + SECONDARY_SIDE_NUDGE,
                );
            }
        }
    }

    // 2. Fallback ring around anchor (handles degenerate, short, empty-polyline, or tightly boxed edges).
    let base_fallback = if segments.is_empty() {
        0.0
    } else {
        FALLBACK_RING_PENALTY
    };
    let [ax, ay] = anchor;
    push_slot(
        &mut slots,
        ax,
        ay,
        width,
        height,
        base_fallback + OWN_EDGE_CENTER_PENALTY,
    );

    for extra in [2.0, 10.0] {
        let oy = hh + clearance + extra;
        let ox = hw + clearance + extra;
        push_slot(&mut slots, ax, ay - oy, width, height, base_fallback);
        push_slot(
            &mut slots,
            ax,
            ay + oy,
            width,
            height,
            base_fallback + SECONDARY_SIDE_NUDGE,
        );
        push_slot(&mut slots, ax - ox, ay, width, height, base_fallback);
        push_slot(
            &mut slots,
            ax + ox,
            ay,
            width,
            height,
            base_fallback + SECONDARY_SIDE_NUDGE,
        );
    }

    let dx_diag = hw + clearance + 4.0;
    let dy_diag = hh + clearance + 4.0;
    for (sx, sy) in [
        (dx_diag, -dy_diag),
        (-dx_diag, -dy_diag),
        (dx_diag, dy_diag),
        (-dx_diag, dy_diag),
    ] {
        push_slot(
            &mut slots,
            ax + sx,
            ay + sy,
            width,
            height,
            base_fallback + SECONDARY_SIDE_NUDGE,
        );
    }

    let oy_near = hh + clearance + 2.0;
    let ox_near = hw + clearance + 2.0;
    let pitch_y = 2.0 * hh + clearance + 10.0;
    let pitch_x = 2.0 * hw + clearance + 10.0;
    for k in 1..=3 {
        let kf = f64::from(k);
        let pen = base_fallback + kf * STACK_TIER_PENALTY_STEP;
        let sy = oy_near + kf * pitch_y;
        let sx = ox_near + kf * pitch_x;
        push_slot(&mut slots, ax, ay - sy, width, height, pen);
        push_slot(
            &mut slots,
            ax,
            ay + sy,
            width,
            height,
            pen + SECONDARY_SIDE_NUDGE,
        );
        push_slot(&mut slots, ax - sx, ay, width, height, pen);
        push_slot(
            &mut slots,
            ax + sx,
            ay,
            width,
            height,
            pen + SECONDARY_SIDE_NUDGE,
        );
    }

    slots
}

struct ScoringContext<'a> {
    clearance: f64,
    canvas_bounds: Option<Rect2D>,
    obstacle_tree: &'a RTree<IndexedRect>,
    placed_tree: &'a RTree<IndexedRect>,
    edge_seg_tree: &'a RTree<IndexedSegment>,
    exclusions: &'a [Rect2D],
    sanitized_segments: &'a [(&'a str, [f64; 2], [f64; 2])],
}

// Lexicographic order keeps a distant collision-free escape available even
// when every station on the owning edge is obstructed.
#[derive(PartialEq, PartialOrd)]
struct SlotScore {
    collision: bool,
    crosses: bool,
    insufficient_margin: bool,
    detached: bool,
    penalty: f64,
}

fn score_candidate(
    slot: CandidateSlot,
    req: &LabelCandidateRequest,
    anchor: [f64; 2],
    ctx: &ScoringContext<'_>,
) -> SlotScore {
    let cand = slot.rect;
    let mut score = 0.0;

    // 1. Canvas clipping penalty (when explicit bounds are supplied).
    if let Some(bounds) = ctx.canvas_bounds {
        let outside = Rect2D::overflow_amount(cand, bounds);
        if outside > GEOM_EPS {
            let safe_outside = if outside.is_finite() { outside } else { 0.0 };
            score += CANVAS_CLIP_BASE + CANVAS_CLIP_DIST_WEIGHT * safe_outside;
        }
    }

    // 2. Static node/header obstacle overlap within `clearance` and placed sibling label overlap.
    let mut collision = score > 0.0;
    let mut tight = 0.0;
    let expanded_query = expand_rect(cand, ctx.clearance);
    if rect_is_finite(expanded_query) {
        let env = AABB::from_corners(
            [expanded_query.x0, expanded_query.y0],
            [expanded_query.x1, expanded_query.y1],
        );
        for hit in ctx.obstacle_tree.locate_in_envelope_intersecting(&env) {
            // For short links, a pill may fit between solids with less than the
            // preferred margin. Keep two units of free space before considering
            // a distant stack, and always prefer the full clearance when feasible.
            collision |= cand.intersection_area(&hit.rect) > GEOM_EPS;
            let penalty = rect_overlap_penalty_against(cand, hit.rect, ctx.clearance);
            if penalty > 0.0
                && rect_overlap_penalty_against(cand, hit.rect, ctx.clearance.min(2.0)) == 0.0
            {
                tight += penalty;
            } else {
                score += penalty;
            }
        }
        for hit in ctx.placed_tree.locate_in_envelope_intersecting(&env) {
            collision |= cand.intersection_area(&hit.rect) > GEOM_EPS;
            score += rect_overlap_penalty_against(cand, hit.rect, ctx.clearance);
        }
    }

    for &body in ctx.exclusions {
        collision |= cand.intersection_area(&body) > GEOM_EPS;
        score += rect_overlap_penalty_against(cand, body, ctx.clearance);
    }
    let insufficient_margin = score > 0.0;
    let mut crosses = false;
    // 3. Crossing/overlapping unrelated edges' routed segments (plus clearance halo).
    let seg_query = expand_rect(cand, ctx.clearance);
    let query_rect = if rect_is_finite(seg_query) {
        seg_query
    } else {
        cand
    };
    let seg_env = AABB::from_corners(
        [query_rect.x0, query_rect.y0],
        [query_rect.x1, query_rect.y1],
    );
    for hit in ctx.edge_seg_tree.locate_in_envelope_intersecting(&seg_env) {
        let (seg_edge_id, p0, p1) = ctx.sanitized_segments[hit.seg_idx];
        if seg_edge_id == req.edge_id {
            continue;
        }
        if let Some(overlap_len) = segment_rect_overlap_len(p0, p1, cand) {
            crosses = true;
            score += FOREIGN_EDGE_BASE + FOREIGN_EDGE_LEN_WEIGHT * overlap_len;
        } else if ctx.clearance > GEOM_EPS
            && rect_is_finite(seg_query)
            && let Some(near_len) = segment_rect_overlap_len(p0, p1, seg_query)
        {
            score += FOREIGN_EDGE_NEAR_BASE + FOREIGN_EDGE_NEAR_LEN_WEIGHT * near_len;
        }
    }

    // Rank safety before proximity, and clean near slots before any
    // distant stack or ring. Along-edge distance only breaks ties.
    let gap = owner_gap(cand, &req.points);
    let detached = gap > near_limit(cand.height(), ctx.clearance) + GEOM_EPS;
    score += slot.preference_penalty + tight;
    // 4. Mild anchor distance preference (capped so shifting to a clear station beats colliding).
    let cx = (cand.x0 + cand.x1) * 0.5;
    let cy = (cand.y0 + cand.y1) * 0.5;
    let dist = (cx - anchor[0]).hypot(cy - anchor[1]);
    if dist.is_finite() {
        score += (ANCHOR_DIST_LINEAR_WEIGHT * dist).min(ANCHOR_DIST_CAP)
            + ANCHOR_DIST_TAIL_WEIGHT * dist;
    }

    SlotScore {
        collision,
        crosses,
        insufficient_margin,
        detached,
        penalty: if score.is_finite() { score } else { f64::MAX },
    }
}

struct PreparedRequest<'a> {
    req: &'a LabelCandidateRequest,
    anchor: [f64; 2],
    width: f64,
    height: f64,
    segments: Vec<StraightSegment>,
    constraint_score: f64,
    area: f64,
}

fn compare_points(a: &[[f64; 2]], b: &[[f64; 2]]) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| {
        for (pa, pb) in a.iter().zip(b.iter()) {
            let ord = sanitize_coord(pa[0])
                .total_cmp(&sanitize_coord(pb[0]))
                .then_with(|| sanitize_coord(pa[1]).total_cmp(&sanitize_coord(pb[1])))
                .then_with(|| clean_zero(pa[0]).total_cmp(&clean_zero(pb[0])))
                .then_with(|| clean_zero(pa[1]).total_cmp(&clean_zero(pb[1])));
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    })
}

fn compare_prepared(a: &PreparedRequest<'_>, b: &PreparedRequest<'_>) -> Ordering {
    a.constraint_score
        .total_cmp(&b.constraint_score)
        .then_with(|| b.area.total_cmp(&a.area))
        .then_with(|| a.req.id.cmp(&b.req.id))
        .then_with(|| a.req.edge_id.cmp(&b.req.edge_id))
        .then_with(|| a.anchor[0].total_cmp(&b.anchor[0]))
        .then_with(|| a.anchor[1].total_cmp(&b.anchor[1]))
        .then_with(|| a.width.total_cmp(&b.width))
        .then_with(|| a.height.total_cmp(&b.height))
        .then_with(|| compare_points(&a.req.points, &b.req.points))
}

/// Places edge labels deterministically using `rstar` spatial indices and multi-slot scoring.
///
/// Each request should carry a unique `request.id`; if duplicates are passed, tie-breaking
/// includes `points` so output remains deterministic and order-independent.
///
/// Requests are processed most-constrained first (shorter unobstructed span, higher nearby
/// obstacle/label density, larger label area, tie-broken strictly by `request.id`).
/// Returns a deterministic `BTreeMap` mapping each `request.id` to its placed `Rect2D`.
#[must_use]
pub fn place_edge_labels(
    requests: &[LabelCandidateRequest],
    obstacles: &[LabelObstacle],
    edge_segments: &[EdgeSegmentObstacle],
    config: &LabelerConfig,
) -> BTreeMap<String, Rect2D> {
    place_edge_labels_with_exclusions(requests, obstacles, edge_segments, config, &BTreeMap::new())
}

/// Place all labels together, with additional solid bodies keyed by owner edge.
/// Accessible frames retain their ordinary stroke and header obstacles.
#[must_use]
pub fn place_edge_labels_with_exclusions(
    requests: &[LabelCandidateRequest],
    obstacles: &[LabelObstacle],
    edge_segments: &[EdgeSegmentObstacle],
    config: &LabelerConfig,
    exclusions: &BTreeMap<&str, Vec<Rect2D>>,
) -> BTreeMap<String, Rect2D> {
    if requests.is_empty() {
        return BTreeMap::new();
    }

    let clearance = sanitize_clearance(config.clearance);
    let canvas_bounds = config.canvas_bounds.and_then(normalize_finite_rect);

    // Build static obstacle R-tree in canonical sorted order (filtering out non-finite rects).
    let mut obstacle_items: Vec<IndexedRect> = obstacles
        .iter()
        .filter_map(|obs| normalize_finite_rect(obs.rect).map(|rect| IndexedRect { rect }))
        .collect();
    obstacle_items.sort_by(|a, b| {
        a.rect
            .x0
            .total_cmp(&b.rect.x0)
            .then_with(|| a.rect.y0.total_cmp(&b.rect.y0))
            .then_with(|| a.rect.x1.total_cmp(&b.rect.x1))
            .then_with(|| a.rect.y1.total_cmp(&b.rect.y1))
    });
    let obstacle_tree = RTree::bulk_load(obstacle_items);

    // Build static routed edge-segment R-tree in canonical sorted order (filtering non-finite).
    let mut sanitized_segments: Vec<(&str, [f64; 2], [f64; 2])> = edge_segments
        .iter()
        .filter(|seg| point_is_finite(seg.p0) && point_is_finite(seg.p1))
        .map(|seg| {
            (
                seg.edge_id.as_str(),
                [clean_zero(seg.p0[0]), clean_zero(seg.p0[1])],
                [clean_zero(seg.p1[0]), clean_zero(seg.p1[1])],
            )
        })
        .collect();
    sanitized_segments.sort_by(|a, b| {
        a.0.cmp(b.0)
            .then_with(|| a.1[0].total_cmp(&b.1[0]))
            .then_with(|| a.1[1].total_cmp(&b.1[1]))
            .then_with(|| a.2[0].total_cmp(&b.2[0]))
            .then_with(|| a.2[1].total_cmp(&b.2[1]))
    });
    let seg_items: Vec<IndexedSegment> = sanitized_segments
        .iter()
        .enumerate()
        .map(|(seg_idx, &(_, p0, p1))| IndexedSegment {
            seg_idx,
            env: AABB::from_corners(
                [p0[0].min(p1[0]), p0[1].min(p1[1])],
                [p0[0].max(p1[0]), p0[1].max(p1[1])],
            ),
        })
        .collect();
    let edge_seg_tree = RTree::bulk_load(seg_items);

    // Sanitize requests and build an anchor R-tree to count nearby peer labels deterministically.
    let anchor_items: Vec<IndexedAnchor> = requests
        .iter()
        .enumerate()
        .map(|(req_idx, req)| IndexedAnchor {
            req_idx,
            pos: [sanitize_coord(req.anchor[0]), sanitize_coord(req.anchor[1])],
        })
        .collect();
    let anchor_tree = RTree::bulk_load(anchor_items);

    let mut prepared: Vec<PreparedRequest<'_>> = Vec::with_capacity(requests.len());
    for (req_idx, req) in requests.iter().enumerate() {
        let anchor = [sanitize_coord(req.anchor[0]), sanitize_coord(req.anchor[1])];
        let width = sanitize_extent(req.width);
        let height = sanitize_extent(req.height);
        let segments = extract_qualifying_segments(&req.points);
        let longest_seg_len = segments.first().map_or(0.0, |s| s.len);

        let rx = width * 0.5 + clearance + CONSTRAINT_NEIGHBOR_PAD;
        let ry = height * 0.5 + clearance + CONSTRAINT_NEIGHBOR_PAD;
        let nearby_density = if (anchor[0] - rx).is_finite()
            && (anchor[0] + rx).is_finite()
            && (anchor[1] - ry).is_finite()
            && (anchor[1] + ry).is_finite()
        {
            let env = AABB::from_corners(
                [anchor[0] - rx, anchor[1] - ry],
                [anchor[0] + rx, anchor[1] + ry],
            );
            let obs_count = obstacle_tree.locate_in_envelope_intersecting(&env).count();
            let peer_count = anchor_tree
                .locate_in_envelope_intersecting(&env)
                .filter(|item| item.req_idx != req_idx)
                .count();
            obs_count + peer_count
        } else {
            0
        };

        let effective_span = longest_seg_len - width.max(height);
        let raw_score = effective_span - (nearby_density as f64) * CONSTRAINT_DENSITY_WEIGHT;
        let constraint_score = if raw_score.is_finite() {
            raw_score
        } else {
            0.0
        };
        let raw_area = width * height;
        let area = if raw_area.is_finite() { raw_area } else { 0.0 };

        prepared.push(PreparedRequest {
            req,
            anchor,
            width,
            height,
            segments,
            constraint_score,
            area,
        });
    }

    // Sort most-constrained first, tie-breaking strictly by `req.id`.
    prepared.sort_by(compare_prepared);

    let mut placed_tree: RTree<IndexedRect> = RTree::new();
    let mut placements: BTreeMap<String, Rect2D> = BTreeMap::new();

    for item in prepared {
        let candidates = generate_candidates(
            &item.segments,
            &item.req.points,
            item.anchor,
            item.width,
            item.height,
            clearance,
        );

        let mut best_rect = centered_rect(item.anchor[0], item.anchor[1], item.width, item.height)
            .unwrap_or_else(|| Rect2D::new(0.0, 0.0, item.width, item.height));
        let mut best_score = None;

        let ctx = ScoringContext {
            clearance,
            canvas_bounds,
            obstacle_tree: &obstacle_tree,
            placed_tree: &placed_tree,
            edge_seg_tree: &edge_seg_tree,
            sanitized_segments: &sanitized_segments,
            exclusions: exclusions
                .get(item.req.edge_id.as_str())
                .map_or(&[], Vec::as_slice),
        };

        for slot in candidates {
            let score = score_candidate(slot, item.req, item.anchor, &ctx);
            // Strict `<` enforces deterministic tie-break by earliest slot index.
            if best_score.as_ref().is_none_or(|best| score < *best) {
                best_score = Some(score);
                best_rect = slot.rect;
            }
        }

        if rect_is_finite(best_rect) {
            placed_tree.insert(IndexedRect { rect: best_rect });
        }
        placements.insert(item.req.id.clone(), best_rect);
    }

    placements
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use sculta_core::lint::Rect2D;

    use super::{
        EdgeSegmentObstacle, LabelCandidateRequest, LabelObstacle, LabelerConfig,
        place_edge_labels, segment_rect_overlap_len,
    };

    fn rect_gap(a: Rect2D, b: Rect2D) -> f64 {
        let dx = (a.x0 - b.x1).max(b.x0 - a.x1).max(0.0);
        let dy = (a.y0 - b.y1).max(b.y0 - a.y1).max(0.0);
        dx.hypot(dy)
    }

    fn rects_clear_with_margin(a: Rect2D, b: Rect2D, margin: f64) -> bool {
        let dx = (a.x0 - b.x1).max(b.x0 - a.x1);
        let dy = (a.y0 - b.y1).max(b.y0 - a.y1);
        dx >= margin - 1e-6 || dy >= margin - 1e-6
    }

    #[test]
    fn finite_owner_gap_uses_endpoints_and_all_segments() {
        let rect = Rect2D::new(10., 10., 20., 20.);
        assert_eq!(super::owner_gap(rect, &[[0., 6.], [7., 6.]]), 5.);
        assert_eq!(super::owner_gap(rect, &[[0., 6.], [7., 6.], [7., 22.]]), 3.);
        assert_eq!(super::owner_gap(rect, &[[0., 0.], [30., 30.]]), 0.);
        assert_eq!(super::owner_gap(rect, &[[0., 0.], [10., 10.]]), 0.);
    }

    #[test]
    fn handles_empty_degenerate_and_non_finite_inputs_without_panicking() {
        let cfg = LabelerConfig::default();

        // Empty requests.
        let empty = place_edge_labels(&[], &[], &[], &cfg);
        assert!(empty.is_empty());

        // Degenerate zero-length polyline, empty polyline, and non-finite coordinates/extents.
        let requests = vec![
            LabelCandidateRequest {
                id: String::from("lbl_empty_poly"),
                edge_id: String::from("e1"),
                points: Vec::new(),
                anchor: [40.0, 60.0],
                width: 48.0,
                height: 16.0,
            },
            LabelCandidateRequest {
                id: String::from("lbl_zero_seg"),
                edge_id: String::from("e2"),
                points: vec![[120.0, 80.0], [120.0, 80.0]],
                anchor: [120.0, 80.0],
                width: 36.0,
                height: 14.0,
            },
            LabelCandidateRequest {
                id: String::from("lbl_nan_coords"),
                edge_id: String::from("e3"),
                points: vec![[f64::NAN, 10.0], [f64::INFINITY, f64::NEG_INFINITY]],
                anchor: [f64::NAN, f64::INFINITY],
                width: 30.0,
                height: 12.0,
            },
            LabelCandidateRequest {
                id: String::from("lbl_bad_size"),
                edge_id: String::from("e4"),
                points: vec![[0.0, 0.0], [100.0, 0.0]],
                anchor: [50.0, 0.0],
                width: f64::NAN,
                height: -5.0,
            },
        ];

        let obstacles = vec![LabelObstacle {
            id: String::from("bad_obs"),
            rect: Rect2D::new(f64::NAN, 0.0, 50.0, f64::INFINITY),
        }];
        let segs = vec![EdgeSegmentObstacle {
            edge_id: String::from("bad_edge"),
            p0: [f64::NAN, 0.0],
            p1: [10.0, f64::INFINITY],
        }];
        let bad_cfg = LabelerConfig {
            clearance: f64::NAN,
            canvas_bounds: Some(Rect2D::new(f64::NEG_INFINITY, 0.0, 100.0, 100.0)),
        };

        let placed = place_edge_labels(&requests, &obstacles, &segs, &bad_cfg);
        assert_eq!(placed.len(), 4);

        for (id, rect) in &placed {
            assert!(
                rect.x0.is_finite()
                    && rect.y0.is_finite()
                    && rect.x1.is_finite()
                    && rect.y1.is_finite(),
                "label `{id}` has non-finite rect {rect:?}"
            );
            assert!(rect.x0 <= rect.x1 && rect.y0 <= rect.y1);
        }

        let r1 = placed["lbl_empty_poly"];
        assert!((r1.width() - 48.0).abs() < 1e-9);
        assert!((r1.height() - 16.0).abs() < 1e-9);

        let r2 = placed["lbl_zero_seg"];
        assert!((r2.width() - 36.0).abs() < 1e-9);
        assert!((r2.height() - 14.0).abs() < 1e-9);

        let r3 = placed["lbl_nan_coords"];
        assert!((r3.width() - 30.0).abs() < 1e-9);
        assert!((r3.height() - 12.0).abs() < 1e-9);

        let r4 = placed["lbl_bad_size"];
        assert!((r4.width() - 0.0).abs() < 1e-9);
        assert!((r4.height() - 0.0).abs() < 1e-9);
    }

    #[test]
    fn resolves_crowded_parallel_horizontal_and_vertical_bus_labels() {
        let cfg = LabelerConfig {
            clearance: 4.0,
            canvas_bounds: None,
        };

        // 4 crowded parallel horizontal buses between two solid nodes.
        let h_nodes = vec![
            LabelObstacle {
                id: String::from("src"),
                rect: Rect2D::new(0.0, 80.0, 80.0, 180.0),
            },
            LabelObstacle {
                id: String::from("dst"),
                rect: Rect2D::new(280.0, 80.0, 360.0, 180.0),
            },
        ];
        let mut h_requests = Vec::new();
        let mut h_segs = Vec::new();
        for i in 0..4 {
            let y = 100.0 + (i as f64) * 14.0;
            let edge_id = format!("eh_{i}");
            h_requests.push(LabelCandidateRequest {
                id: format!("lbl_eh_{i}"),
                edge_id: edge_id.clone(),
                points: vec![[80.0, y], [280.0, y]],
                anchor: [180.0, y],
                width: 56.0,
                height: 16.0,
            });
            h_segs.push(EdgeSegmentObstacle {
                edge_id,
                p0: [80.0, y],
                p1: [280.0, y],
            });
        }

        let h_placed = place_edge_labels(&h_requests, &h_nodes, &h_segs, &cfg);
        assert_eq!(h_placed.len(), 4);
        let h_rects: Vec<(&String, Rect2D)> = h_placed.iter().map(|(k, &v)| (k, v)).collect();
        for i in 0..h_rects.len() {
            for obs in &h_nodes {
                assert!(
                    rects_clear_with_margin(h_rects[i].1, obs.rect, cfg.clearance),
                    "horizontal label `{}` collided with node `{}`: {:?} vs {:?}",
                    h_rects[i].0,
                    obs.id,
                    h_rects[i].1,
                    obs.rect
                );
            }
            for j in (i + 1)..h_rects.len() {
                assert!(
                    rects_clear_with_margin(h_rects[i].1, h_rects[j].1, cfg.clearance),
                    "horizontal labels `{}` and `{}` overlapped within clearance: {:?} vs {:?} (gap={})",
                    h_rects[i].0,
                    h_rects[j].0,
                    h_rects[i].1,
                    h_rects[j].1,
                    rect_gap(h_rects[i].1, h_rects[j].1)
                );
            }
        }

        // 4 crowded parallel vertical buses between top and bottom solid nodes.
        let v_nodes = vec![
            LabelObstacle {
                id: String::from("top"),
                rect: Rect2D::new(80.0, 0.0, 180.0, 60.0),
            },
            LabelObstacle {
                id: String::from("bot"),
                rect: Rect2D::new(80.0, 280.0, 180.0, 340.0),
            },
        ];
        let mut v_requests = Vec::new();
        let mut v_segs = Vec::new();
        for i in 0..4 {
            let x = 100.0 + (i as f64) * 14.0;
            let edge_id = format!("ev_{i}");
            v_requests.push(LabelCandidateRequest {
                id: format!("lbl_ev_{i}"),
                edge_id: edge_id.clone(),
                points: vec![[x, 60.0], [x, 280.0]],
                anchor: [x, 170.0],
                width: 52.0,
                height: 16.0,
            });
            v_segs.push(EdgeSegmentObstacle {
                edge_id,
                p0: [x, 60.0],
                p1: [x, 280.0],
            });
        }

        let v_placed = place_edge_labels(&v_requests, &v_nodes, &v_segs, &cfg);
        assert_eq!(v_placed.len(), 4);
        let v_rects: Vec<(&String, Rect2D)> = v_placed.iter().map(|(k, &v)| (k, v)).collect();
        for i in 0..v_rects.len() {
            for obs in &v_nodes {
                assert!(
                    rects_clear_with_margin(v_rects[i].1, obs.rect, cfg.clearance),
                    "vertical label `{}` collided with node `{}`: {:?} vs {:?}",
                    v_rects[i].0,
                    obs.id,
                    v_rects[i].1,
                    obs.rect
                );
            }
            for j in (i + 1)..v_rects.len() {
                assert!(
                    rects_clear_with_margin(v_rects[i].1, v_rects[j].1, cfg.clearance),
                    "vertical labels `{}` and `{}` overlapped within clearance: {:?} vs {:?} (gap={})",
                    v_rects[i].0,
                    v_rects[j].0,
                    v_rects[i].1,
                    v_rects[j].1,
                    rect_gap(v_rects[i].1, v_rects[j].1)
                );
            }
        }
    }

    #[test]
    fn shifts_along_segment_when_midpoint_is_blocked_by_node() {
        let cfg = LabelerConfig {
            clearance: 4.0,
            canvas_bounds: None,
        };
        let blocker = LabelObstacle {
            id: String::from("mid_blocker"),
            rect: Rect2D::new(110.0, 40.0, 190.0, 160.0),
        };
        let req = LabelCandidateRequest {
            id: String::from("lbl_main"),
            edge_id: String::from("e_main"),
            points: vec![[0.0, 100.0], [300.0, 100.0]],
            anchor: [150.0, 100.0],
            width: 50.0,
            height: 16.0,
        };

        let placed = place_edge_labels(&[req], std::slice::from_ref(&blocker), &[], &cfg);
        let rect = placed["lbl_main"];
        assert!(
            rects_clear_with_margin(rect, blocker.rect, cfg.clearance),
            "placed label {rect:?} must clear midpoint blocker {:?}",
            blocker.rect
        );
        let cx = (rect.x0 + rect.x1) * 0.5;
        assert!(
            (cx - 150.0).abs() > 30.0 && cx > 0.0 && cx < 300.0,
            "expected label center x={cx} to shift cleanly to a clear station along [0, 300]"
        );
    }

    #[test]
    fn avoids_crossing_unrelated_edge_segment_but_ignores_own_edge() {
        let cfg = LabelerConfig {
            clearance: 4.0,
            canvas_bounds: None,
        };
        let req = LabelCandidateRequest {
            id: String::from("lbl_horiz"),
            edge_id: String::from("e_horiz"),
            points: vec![[0.0, 100.0], [260.0, 100.0]],
            anchor: [130.0, 100.0],
            width: 48.0,
            height: 16.0,
        };
        let crossing_seg = EdgeSegmentObstacle {
            edge_id: String::from("e_foreign"),
            p0: [130.0, 0.0],
            p1: [130.0, 200.0],
        };
        let own_seg = EdgeSegmentObstacle {
            edge_id: String::from("e_horiz"),
            p0: [0.0, 100.0],
            p1: [260.0, 100.0],
        };

        let placed = place_edge_labels(&[req], &[], &[crossing_seg.clone(), own_seg], &cfg);
        let rect = placed["lbl_horiz"];
        assert!(
            segment_rect_overlap_len(crossing_seg.p0, crossing_seg.p1, rect).is_none(),
            "placed label {rect:?} should avoid unrelated crossing segment {:?}",
            crossing_seg
        );
    }

    #[test]
    fn respects_explicit_canvas_bounds_over_off_canvas_midpoint() {
        // Case 1: Edge runs near the top canvas border so "above" and centered clip outside.
        let bounds_top = Rect2D::new(16.0, 16.0, 300.0, 200.0);
        let cfg_top = LabelerConfig {
            clearance: 4.0,
            canvas_bounds: Some(bounds_top),
        };
        let req_top = LabelCandidateRequest {
            id: String::from("lbl_top_edge"),
            edge_id: String::from("e_top"),
            points: vec![[30.0, 20.0], [270.0, 20.0]],
            anchor: [150.0, 20.0],
            width: 48.0,
            height: 16.0,
        };
        let placed_top = place_edge_labels(&[req_top], &[], &[], &cfg_top);
        let rect_top = placed_top["lbl_top_edge"];
        assert!(
            Rect2D::overflow_amount(rect_top, bounds_top) <= 1e-9,
            "top-edge label {rect_top:?} escaped bounds {bounds_top:?}"
        );

        // Case 2: Edge midpoint itself lies outside canvas_bounds, while t=0.75 is strictly inside.
        let bounds_shift = Rect2D::new(120.0, 20.0, 280.0, 180.0);
        let cfg_shift = LabelerConfig {
            clearance: 4.0,
            canvas_bounds: Some(bounds_shift),
        };
        let req_shift = LabelCandidateRequest {
            id: String::from("lbl_shift"),
            edge_id: String::from("e_shift"),
            points: vec![[0.0, 100.0], [260.0, 100.0]],
            anchor: [90.0, 100.0],
            width: 44.0,
            height: 16.0,
        };
        let placed_shift = place_edge_labels(&[req_shift], &[], &[], &cfg_shift);
        let rect_shift = placed_shift["lbl_shift"];
        assert!(
            Rect2D::overflow_amount(rect_shift, bounds_shift) <= 1e-9,
            "shifted label {rect_shift:?} escaped bounds {bounds_shift:?}"
        );
    }

    #[test]
    fn placement_is_bit_identical_across_repeated_and_permuted_calls() {
        let cfg = LabelerConfig {
            clearance: 4.0,
            canvas_bounds: Some(Rect2D::new(0.0, 0.0, 420.0, 260.0)),
        };
        let obstacles = vec![
            LabelObstacle {
                id: String::from("n_left"),
                rect: Rect2D::new(20.0, 80.0, 100.0, 160.0),
            },
            LabelObstacle {
                id: String::from("n_right"),
                rect: Rect2D::new(300.0, 80.0, 380.0, 160.0),
            },
            LabelObstacle {
                id: String::from("n_mid"),
                rect: Rect2D::new(175.0, 30.0, 225.0, 75.0),
            },
        ];
        let mut requests = vec![
            LabelCandidateRequest {
                id: String::from("lbl_a"),
                edge_id: String::from("e_a"),
                points: vec![[100.0, 100.0], [300.0, 100.0]],
                anchor: [200.0, 100.0],
                width: 54.0,
                height: 16.0,
            },
            LabelCandidateRequest {
                id: String::from("lbl_b"),
                edge_id: String::from("e_b"),
                points: vec![[100.0, 114.0], [300.0, 114.0]],
                anchor: [200.0, 114.0],
                width: 44.0,
                height: 16.0,
            },
            LabelCandidateRequest {
                id: String::from("lbl_c"),
                edge_id: String::from("e_c"),
                points: vec![[100.0, 128.0], [300.0, 128.0]],
                anchor: [200.0, 128.0],
                width: 62.0,
                height: 16.0,
            },
            LabelCandidateRequest {
                id: String::from("lbl_d"),
                edge_id: String::from("e_d"),
                points: vec![[200.0, 75.0], [200.0, 220.0]],
                anchor: [200.0, 147.5],
                width: 48.0,
                height: 16.0,
            },
            LabelCandidateRequest {
                id: String::from("lbl_e"),
                edge_id: String::from("e_e"),
                points: vec![[100.0, 142.0], [170.0, 142.0], [170.0, 210.0]],
                anchor: [170.0, 176.0],
                width: 40.0,
                height: 16.0,
            },
        ];
        let segs: Vec<EdgeSegmentObstacle> = requests
            .iter()
            .flat_map(|r| {
                r.points.windows(2).map(|w| EdgeSegmentObstacle {
                    edge_id: r.edge_id.clone(),
                    p0: w[0],
                    p1: w[1],
                })
            })
            .collect();

        let to_bits = |map: &BTreeMap<String, Rect2D>| -> BTreeMap<String, [u64; 4]> {
            map.iter()
                .map(|(k, r)| {
                    (
                        k.clone(),
                        [
                            r.x0.to_bits(),
                            r.y0.to_bits(),
                            r.x1.to_bits(),
                            r.y1.to_bits(),
                        ],
                    )
                })
                .collect()
        };

        let baseline = place_edge_labels(&requests, &obstacles, &segs, &cfg);
        let repeat = place_edge_labels(&requests, &obstacles, &segs, &cfg);
        assert_eq!(to_bits(&baseline), to_bits(&repeat));

        // Reversed request order.
        requests.reverse();
        let reversed = place_edge_labels(&requests, &obstacles, &segs, &cfg);
        assert_eq!(to_bits(&baseline), to_bits(&reversed));

        // Rotated request order.
        requests.rotate_left(2);
        let rotated = place_edge_labels(&requests, &obstacles, &segs, &cfg);
        assert_eq!(to_bits(&baseline), to_bits(&rotated));
    }

    #[test]
    fn three_lane_parallel_bus_sweep_zero_foreign_edge_overlap() {
        let cfg = LabelerConfig {
            clearance: 4.0,
            canvas_bounds: None,
        };
        let label_h = 19.0;
        let lane_spacing = 8.0;

        for horizontal in [true, false] {
            for gap in [72.0_f64, 100.0, 140.0, 200.0, 300.0] {
                for label_w in [30.0_f64, 47.5, 80.0] {
                    let (obstacles, requests, segs) = if horizontal {
                        let obs = vec![
                            LabelObstacle {
                                id: String::from("src"),
                                rect: Rect2D::new(0.0, 29.0, 110.0, 85.0),
                            },
                            LabelObstacle {
                                id: String::from("dst"),
                                rect: Rect2D::new(110.0 + gap, 29.0, 220.0 + gap, 85.0),
                            },
                        ];
                        let ys = [49.0, 49.0 + lane_spacing, 49.0 + 2.0 * lane_spacing];
                        let reqs: Vec<LabelCandidateRequest> = ys
                            .iter()
                            .enumerate()
                            .map(|(i, &y)| LabelCandidateRequest {
                                id: format!("l{i}"),
                                edge_id: format!("e{i}"),
                                points: vec![[110.0, y], [110.0 + gap, y]],
                                anchor: [110.0 + gap * 0.5, y],
                                width: label_w,
                                height: label_h,
                            })
                            .collect();
                        let segs: Vec<EdgeSegmentObstacle> = ys
                            .iter()
                            .enumerate()
                            .map(|(i, &y)| EdgeSegmentObstacle {
                                edge_id: format!("e{i}"),
                                p0: [110.0, y],
                                p1: [110.0 + gap, y],
                            })
                            .collect();
                        (obs, reqs, segs)
                    } else {
                        let obs = vec![
                            LabelObstacle {
                                id: String::from("src"),
                                rect: Rect2D::new(29.0, 0.0, 85.0, 110.0),
                            },
                            LabelObstacle {
                                id: String::from("dst"),
                                rect: Rect2D::new(29.0, 110.0 + gap, 85.0, 220.0 + gap),
                            },
                        ];
                        let xs = [49.0, 49.0 + lane_spacing, 49.0 + 2.0 * lane_spacing];
                        let reqs: Vec<LabelCandidateRequest> = xs
                            .iter()
                            .enumerate()
                            .map(|(i, &x)| LabelCandidateRequest {
                                id: format!("l{i}"),
                                edge_id: format!("e{i}"),
                                points: vec![[x, 110.0], [x, 110.0 + gap]],
                                anchor: [x, 110.0 + gap * 0.5],
                                width: label_w,
                                height: label_h,
                            })
                            .collect();
                        let segs: Vec<EdgeSegmentObstacle> = xs
                            .iter()
                            .enumerate()
                            .map(|(i, &x)| EdgeSegmentObstacle {
                                edge_id: format!("e{i}"),
                                p0: [x, 110.0],
                                p1: [x, 110.0 + gap],
                            })
                            .collect();
                        (obs, reqs, segs)
                    };

                    let placed = place_edge_labels(&requests, &obstacles, &segs, &cfg);
                    let orient = if horizontal { "H" } else { "V" };
                    for req in &requests {
                        let rect = placed[&req.id];
                        for obs in &obstacles {
                            assert!(
                                rects_clear_with_margin(rect, obs.rect, cfg.clearance),
                                "{orient} gap={gap} w={label_w}: `{}` {:?} violates clearance vs `{}` {:?}",
                                req.id,
                                rect,
                                obs.id,
                                obs.rect
                            );
                        }
                        for other in &requests {
                            if other.id > req.id {
                                assert!(
                                    rects_clear_with_margin(rect, placed[&other.id], cfg.clearance),
                                    "{orient} gap={gap} w={label_w}: `{}` {:?} overlaps `{}` {:?} (gap={:.2})",
                                    req.id,
                                    rect,
                                    other.id,
                                    placed[&other.id],
                                    rect_gap(rect, placed[&other.id])
                                );
                            }
                        }
                        for seg in &segs {
                            if seg.edge_id == req.edge_id {
                                continue;
                            }
                            let hit = segment_rect_overlap_len(seg.p0, seg.p1, rect);
                            assert!(
                                hit.is_none(),
                                "{orient} gap={gap} w={label_w}: `{}` {:?} overlaps foreign edge `{}` {:?}->{:?} (len={hit:?})",
                                req.id,
                                rect,
                                seg.edge_id,
                                seg.p0,
                                seg.p1
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn six_lane_parallel_bus_avoids_nodes_siblings_and_foreign_edges() {
        let cfg = LabelerConfig {
            clearance: 4.0,
            canvas_bounds: None,
        };
        let label_w = 48.0;
        let label_h = 19.0;
        let lane_spacing = 8.0;

        for horizontal in [true, false] {
            for gap in [40.0_f64, 60.0, 140.0] {
                let (obstacles, requests, segs) = if horizontal {
                    let obs = vec![
                        LabelObstacle {
                            id: String::from("src"),
                            rect: Rect2D::new(0.0, 10.0, 110.0, 100.0),
                        },
                        LabelObstacle {
                            id: String::from("dst"),
                            rect: Rect2D::new(110.0 + gap, 10.0, 220.0 + gap, 100.0),
                        },
                    ];
                    let ys: Vec<f64> = (0..6).map(|i| 35.0 + (i as f64) * lane_spacing).collect();
                    let reqs: Vec<LabelCandidateRequest> = ys
                        .iter()
                        .enumerate()
                        .map(|(i, &y)| LabelCandidateRequest {
                            id: format!("l{i}"),
                            edge_id: format!("e{i}"),
                            points: vec![[110.0, y], [110.0 + gap, y]],
                            anchor: [110.0 + gap * 0.5, y],
                            width: label_w,
                            height: label_h,
                        })
                        .collect();
                    let segs: Vec<EdgeSegmentObstacle> = ys
                        .iter()
                        .enumerate()
                        .map(|(i, &y)| EdgeSegmentObstacle {
                            edge_id: format!("e{i}"),
                            p0: [110.0, y],
                            p1: [110.0 + gap, y],
                        })
                        .collect();
                    (obs, reqs, segs)
                } else {
                    let obs = vec![
                        LabelObstacle {
                            id: String::from("src"),
                            rect: Rect2D::new(10.0, 0.0, 100.0, 110.0),
                        },
                        LabelObstacle {
                            id: String::from("dst"),
                            rect: Rect2D::new(10.0, 110.0 + gap, 100.0, 220.0 + gap),
                        },
                    ];
                    let xs: Vec<f64> = (0..6).map(|i| 35.0 + (i as f64) * lane_spacing).collect();
                    let reqs: Vec<LabelCandidateRequest> = xs
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| LabelCandidateRequest {
                            id: format!("l{i}"),
                            edge_id: format!("e{i}"),
                            points: vec![[x, 110.0], [x, 110.0 + gap]],
                            anchor: [x, 110.0 + gap * 0.5],
                            width: label_w,
                            height: label_h,
                        })
                        .collect();
                    let segs: Vec<EdgeSegmentObstacle> = xs
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| EdgeSegmentObstacle {
                            edge_id: format!("e{i}"),
                            p0: [x, 110.0],
                            p1: [x, 110.0 + gap],
                        })
                        .collect();
                    (obs, reqs, segs)
                };

                let placed = place_edge_labels(&requests, &obstacles, &segs, &cfg);
                let orient = if horizontal { "H" } else { "V" };
                for req in &requests {
                    let rect = placed[&req.id];
                    for obs in &obstacles {
                        assert!(
                            rects_clear_with_margin(rect, obs.rect, cfg.clearance),
                            "6-lane {orient} gap={gap}: `{}` {:?} violates node `{}` {:?}",
                            req.id,
                            rect,
                            obs.id,
                            obs.rect
                        );
                    }
                    for other in &requests {
                        if other.id > req.id {
                            assert!(
                                rects_clear_with_margin(rect, placed[&other.id], cfg.clearance),
                                "6-lane {orient} gap={gap}: `{}` {:?} overlaps `{}` {:?}",
                                req.id,
                                rect,
                                other.id,
                                placed[&other.id]
                            );
                        }
                    }
                    for seg in &segs {
                        if seg.edge_id == req.edge_id {
                            continue;
                        }
                        let hit = segment_rect_overlap_len(seg.p0, seg.p1, rect);
                        assert!(
                            hit.is_none(),
                            "6-lane {orient} gap={gap}: `{}` {:?} overlaps foreign edge `{}` (len={hit:?})",
                            req.id,
                            rect,
                            seg.edge_id
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn duplicate_request_ids_are_order_independent() {
        let cfg = LabelerConfig::default();
        let req_a = LabelCandidateRequest {
            id: String::from("dup"),
            edge_id: String::from("e1"),
            points: vec![[0.0, 0.0], [100.0, 0.0]],
            anchor: [50.0, 0.0],
            width: 30.0,
            height: 16.0,
        };
        let req_b = LabelCandidateRequest {
            id: String::from("dup"),
            edge_id: String::from("e1"),
            points: vec![[0.0, 20.0], [100.0, 20.0]],
            anchor: [50.0, 0.0],
            width: 30.0,
            height: 16.0,
        };
        let p1 = place_edge_labels(&[req_a.clone(), req_b.clone()], &[], &[], &cfg);
        let p2 = place_edge_labels(&[req_b, req_a], &[], &[], &cfg);
        assert_eq!(p1, p2);

        // Residual P3: NaN coordinate vs 0.0 in duplicate-ID requests must be order-independent.
        let nan_a = LabelCandidateRequest {
            id: String::from("dup"),
            edge_id: String::from("e1"),
            points: vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0]],
            anchor: [50.0, 0.0],
            width: 30.0,
            height: 12.0,
        };
        let nan_b = LabelCandidateRequest {
            id: String::from("dup"),
            edge_id: String::from("e1"),
            points: vec![[f64::NAN, 0.0], [100.0, 0.0], [100.0, 100.0]],
            anchor: [50.0, 0.0],
            width: 30.0,
            height: 12.0,
        };
        let n1 = place_edge_labels(&[nan_a.clone(), nan_b.clone()], &[], &[], &cfg);
        let n2 = place_edge_labels(&[nan_b, nan_a], &[], &[], &cfg);
        assert_eq!(n1["dup"].x0.to_bits(), n2["dup"].x0.to_bits());
        assert_eq!(n1["dup"].y0.to_bits(), n2["dup"].y0.to_bits());
        assert_eq!(n1["dup"].x1.to_bits(), n2["dup"].x1.to_bits());
        assert_eq!(n1["dup"].y1.to_bits(), n2["dup"].y1.to_bits());
    }
}
