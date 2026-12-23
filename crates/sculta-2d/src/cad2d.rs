//! `cad2d` domain pack compiler, contours, fillets, hatch, dimensions, and `import_proj()` bridge.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use sculta_core::host::AssetStore;
use sculta_core::lint::{Diagnostic, DiagnosticCode, Location, Rect2D, Severity};
use sculta_core::meta::ScultaMeta;
use sculta_scene2d::{
    DimensionKind, FontRegistry, NodeKind, Scene2D, SceneGraphic, SceneNode, SourceProvenance,
    StrokeStyle, TextAnchor, TextMeasurer, ThemeTokens,
};

use crate::ast::{Endpoint, Value};
use crate::compile::{CompileConfig, CompileError, CompileOutput};
use crate::lint::{build_lint_report, check_inventory_parity};
use crate::sema::{ResolvedDiagram, ResolvedNode, effective_unit_scale};

const PX_PER_INCH: f64 = 96.0;
const MM_PER_INCH: f64 = 25.4;
const PX_PER_MM: f64 = PX_PER_INCH / MM_PER_INCH;
const PAPER_MARGIN_MM: f64 = 10.0;
const SHEET_WORKING_ORIGIN_MM: f64 = 35.0;
const DEFAULT_MIN_WALL_MM: f64 = 1.5;
const DEFAULT_HATCH_SPACING_MM: f64 = 4.0;
const DEFAULT_CENTERLINE_EXTEND_MM: f64 = 2.0;
const DEFAULT_LINEAR_DIM_OFFSET_MM: f64 = 10.0;
const DEFAULT_RADIAL_DIM_OFFSET_MM: f64 = 8.0;
const MAX_HATCH_LINES_TOTAL: usize = 2000;
const MAX_HATCH_SCANLINES_COUNT: usize = 10_000;
const CUTOUT_SNAP_EPS: f64 = 1e-5;
const MAX_IMPORTS_PER_PROGRAM: usize = 32;
const MAX_AGGREGATE_IMPORT_POLYLINES: usize = 4_096;
const MAX_AGGREGATE_IMPORT_POINTS: usize = 32_768;
const MAX_SIDECAR_BYTES: usize = 4 * 1024 * 1024;
const MAX_WORLD_COORD: f64 = 1e8;
const GEOM_EPS: f64 = 1e-6;
const DEDUP_EPS: f64 = 1e-9;

fn line_opt(prov: &SourceProvenance) -> Option<u32> {
    (prov.span.line > 0).then_some(prov.span.line)
}

#[expect(
    clippy::too_many_arguments,
    reason = "diagnostic constructor mirrors all canonical sculta_core::lint::Diagnostic fields"
)]
fn make_diag(
    code: DiagnosticCode,
    severity: Severity,
    target: Option<String>,
    prov: &SourceProvenance,
    message: String,
    measured: Option<f64>,
    limit: Option<f64>,
    hint: Option<String>,
) -> Diagnostic {
    Diagnostic {
        code,
        severity,
        target,
        location: Some(Location {
            page: None,
            line: line_opt(prov),
            bbox: None,
        }),
        message,
        measured,
        limit,
        hint,
    }
}

fn mm_per_unit(units: &str) -> Option<f64> {
    match units {
        "mm" => Some(1.0),
        "cm" => Some(10.0),
        "m" => Some(1000.0),
        "in" => Some(MM_PER_INCH),
        "ft" => Some(MM_PER_INCH * 12.0),
        "pt" => Some(MM_PER_INCH / 72.0),
        "px" => Some(MM_PER_INCH / PX_PER_INCH),
        _ => None,
    }
}

/// Formats a strictly positive dimension value in `units`, preserving conventional
/// 1-decimal output (`100.0`, `6.0`, `12.0`) for normal `mm`/`px` measurements while
/// increasing precision for sub-tenth values and inch drawings so positive lengths
/// never round down to `"0.0"`.
fn format_dim_value(val: f64, units: &str) -> String {
    if !val.is_finite() || val <= 0.0 {
        return String::from("0.0");
    }
    if units != "in" && val >= 0.1 {
        return format!("{val:.1}");
    }
    let min_decimals = if val < 0.1 { 2usize } else { 1usize };
    let prec = if val >= 0.1 {
        // Inch drawings with val >= 0.1: keep up to 3 decimals (e.g. 0.125, 0.25, 4.0).
        3usize
    } else {
        let leading_zeros = (-val.log10()).floor().max(0.0) as usize;
        let extra = if units == "in" { 3usize } else { 2usize };
        (leading_zeros + extra).clamp(min_decimals, 6)
    };
    let raw = format!("{val:.prec$}");
    if let Some((int_part, frac_part)) = raw.split_once('.') {
        let trimmed = frac_part.trim_end_matches('0');
        let kept = if trimmed.len() >= min_decimals {
            trimmed
        } else {
            &frac_part[..min_decimals.min(frac_part.len())]
        };
        let candidate = format!("{int_part}.{kept}");
        if candidate.parse::<f64>().is_ok_and(|parsed| parsed > 0.0) {
            return candidate;
        }
    }
    format!("{val:.2e}")
}

fn sheet_size_mm(sheet: &str) -> Option<(f64, f64)> {
    match sheet {
        "A4" => Some((297.0, 210.0)),
        "A3" => Some((420.0, 297.0)),
        "Letter" => Some((279.4, 215.9)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
struct CadFrame {
    unit_scale: f64,
    origin_x: f64,
    origin_y: f64,
    scene_w: f64,
    scene_h: f64,
    canvas_pad: f64,
}

impl CadFrame {
    fn to_render(self, pt: [f64; 2]) -> [f64; 2] {
        [
            (pt[0] + self.origin_x) * self.unit_scale,
            self.scene_h - (pt[1] + self.origin_y) * self.unit_scale,
        ]
    }

    fn scale_len(self, len: f64) -> f64 {
        len * self.unit_scale
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct WorldBounds {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    has_any: bool,
}

impl WorldBounds {
    fn include_point(&mut self, pt: [f64; 2]) {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return;
        }
        if !self.has_any {
            self.min_x = pt[0];
            self.max_x = pt[0];
            self.min_y = pt[1];
            self.max_y = pt[1];
            self.has_any = true;
        } else {
            self.min_x = self.min_x.min(pt[0]);
            self.max_x = self.max_x.max(pt[0]);
            self.min_y = self.min_y.min(pt[1]);
            self.max_y = self.max_y.max(pt[1]);
        }
    }

    fn include_circle(&mut self, center: [f64; 2], r: f64) {
        if !r.is_finite() || r < 0.0 {
            return;
        }
        self.include_point([center[0] - r, center[1] - r]);
        self.include_point([center[0] + r, center[1] + r]);
    }
}

fn get_num(map: &BTreeMap<String, Value>, key: &str) -> Option<f64> {
    match map.get(key) {
        Some(Value::Number(n)) if n.is_finite() => Some(*n),
        _ => None,
    }
}

fn get_bool(map: &BTreeMap<String, Value>, key: &str) -> Option<bool> {
    match map.get(key) {
        Some(Value::Bool(b)) => Some(*b),
        _ => None,
    }
}

fn get_str<'a>(map: &'a BTreeMap<String, Value>, key: &str) -> Option<&'a str> {
    match map.get(key) {
        Some(Value::Str(s) | Value::Ident(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn parse_stroke_style(map: &BTreeMap<String, Value>) -> StrokeStyle {
    if let Some(raw) = get_str(map, "style") {
        match raw {
            "dashed" => return StrokeStyle::Dashed,
            "dotted" => return StrokeStyle::Dotted,
            _ => return StrokeStyle::Solid,
        }
    }
    if get_bool(map, "dashed") == Some(true) {
        StrokeStyle::Dashed
    } else {
        StrokeStyle::Solid
    }
}

fn parse_point_val(val: &Value) -> Option<[f64; 2]> {
    let Value::List(coords) = val else {
        return None;
    };
    if coords.len() != 2 {
        return None;
    }
    match (&coords[0], &coords[1]) {
        (Value::Number(x), Value::Number(y)) if x.is_finite() && y.is_finite() => Some([*x, *y]),
        _ => None,
    }
}

fn parse_points_list(val: &Value) -> Vec<[f64; 2]> {
    let Value::List(entries) = val else {
        return Vec::new();
    };
    entries.iter().filter_map(parse_point_val).collect()
}

fn dist2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

fn cross2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn dot2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn signed_area(pts: &[[f64; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    sum * 0.5
}

fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn on_segment_bbox(a: [f64; 2], b: [f64; 2], p: [f64; 2], eps: f64) -> bool {
    p[0] >= a[0].min(b[0]) - eps
        && p[0] <= a[0].max(b[0]) + eps
        && p[1] >= a[1].min(b[1]) - eps
        && p[1] <= a[1].max(b[1]) + eps
}

/// Exact closed segment-segment intersection test (handles proper crossings, endpoint touches,
/// and collinear overlapping segments).
fn segments_intersect(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let scale = dist2d(a, b).max(dist2d(c, d)).max(dist2d(a, c)).max(1.0);
    let area_eps = 1e-9 * scale * scale;
    let coord_eps = 1e-9 * scale;

    if a[0].max(b[0]) + coord_eps < c[0].min(d[0])
        || c[0].max(d[0]) + coord_eps < a[0].min(b[0])
        || a[1].max(b[1]) + coord_eps < c[1].min(d[1])
        || c[1].max(d[1]) + coord_eps < a[1].min(b[1])
    {
        return false;
    }

    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);

    if ((o1 > area_eps && o2 < -area_eps) || (o1 < -area_eps && o2 > area_eps))
        && ((o3 > area_eps && o4 < -area_eps) || (o3 < -area_eps && o4 > area_eps))
    {
        return true;
    }

    if o1.abs() <= area_eps && on_segment_bbox(a, b, c, coord_eps) {
        return true;
    }
    if o2.abs() <= area_eps && on_segment_bbox(a, b, d, coord_eps) {
        return true;
    }
    if o3.abs() <= area_eps && on_segment_bbox(c, d, a, coord_eps) {
        return true;
    }
    if o4.abs() <= area_eps && on_segment_bbox(c, d, b, coord_eps) {
        return true;
    }
    false
}

/// Checks if a polyline/polygon self-intersects (including non-adjacent edge crossing,
/// collinear overlap, or adjacent 180-degree fold-back).
fn has_self_intersection(pts: &[[f64; 2]], closed: bool) -> bool {
    let n = pts.len();
    let seg_count = if closed { n } else { n.saturating_sub(1) };
    if seg_count < 2 {
        return false;
    }

    // Check adjacent 180-degree collinear fold-back.
    let corner_count = if closed { n } else { n.saturating_sub(2) };
    for idx in 0..corner_count {
        let (prev, curr, next) = if closed {
            (pts[(idx + n - 1) % n], pts[idx], pts[(idx + 1) % n])
        } else {
            (pts[idx], pts[idx + 1], pts[idx + 2])
        };
        let l1 = dist2d(curr, prev);
        let l2 = dist2d(curr, next);
        if l1 > DEDUP_EPS && l2 > DEDUP_EPS {
            let u1 = [(prev[0] - curr[0]) / l1, (prev[1] - curr[1]) / l1];
            let u2 = [(next[0] - curr[0]) / l2, (next[1] - curr[1]) / l2];
            // u1 and u2 point in the same direction => edges overlap back onto each other.
            if dot2d(u1, u2) > 1.0 - 1e-7 {
                return true;
            }
        }
    }

    // Check all non-adjacent segment pairs.
    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        for j in (i + 2)..seg_count {
            if closed && i == 0 && j == seg_count - 1 {
                continue;
            }
            let c = pts[j];
            let d = pts[(j + 1) % n];
            if segments_intersect(a, b, c, d) {
                return true;
            }
        }
    }
    false
}

fn dist_point_to_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let len2 = dot2d(ab, ab);
    if len2 <= DEDUP_EPS * DEDUP_EPS {
        return dist2d(p, a);
    }
    let ap = [p[0] - a[0], p[1] - a[1]];
    let t = (dot2d(ap, ab) / len2).clamp(0.0, 1.0);
    let proj = [a[0] + ab[0] * t, a[1] + ab[1] * t];
    dist2d(p, proj)
}

fn world_arc_sweep_deg(start_deg: f64, end_deg: f64, ccw: bool) -> f64 {
    if (end_deg - start_deg).abs() >= 360.0 - GEOM_EPS {
        360.0
    } else if ccw {
        (end_deg - start_deg).rem_euclid(360.0)
    } else {
        (start_deg - end_deg).rem_euclid(360.0)
    }
}

fn angle_on_world_arc_tol(
    angle_deg: f64,
    start_deg: f64,
    end_deg: f64,
    ccw: bool,
    ang_eps: f64,
) -> bool {
    let sweep = world_arc_sweep_deg(start_deg, end_deg, ccw);
    if sweep >= 360.0 - GEOM_EPS {
        return true;
    }
    let offset = if ccw {
        (angle_deg - start_deg).rem_euclid(360.0)
    } else {
        (start_deg - angle_deg).rem_euclid(360.0)
    };
    offset <= sweep + ang_eps || offset >= 360.0 - ang_eps
}

fn angle_on_world_arc(angle_deg: f64, start_deg: f64, end_deg: f64, ccw: bool) -> bool {
    angle_on_world_arc_tol(angle_deg, start_deg, end_deg, ccw, 1e-6)
}

/// Computes all exact analytic intersection points (0, 1, or 2) between segment `a..b`
/// and an arc in CAD Y-up world coordinates.
fn line_arc_intersection_points(
    a: [f64; 2],
    b: [f64; 2],
    center: [f64; 2],
    radius: f64,
    start_deg: f64,
    end_deg: f64,
    ccw: bool,
) -> Vec<[f64; 2]> {
    let mut pts = Vec::with_capacity(2);
    let d = [b[0] - a[0], b[1] - a[1]];
    let seg_len = d[0].hypot(d[1]);
    let tol = 1e-7 * radius.max(seg_len).max(1.0);

    if seg_len <= DEDUP_EPS {
        if (dist2d(a, center) - radius).abs() <= tol {
            let ang = (a[1] - center[1]).atan2(a[0] - center[0]).to_degrees();
            if angle_on_world_arc_tol(ang, start_deg, end_deg, ccw, 1e-5) {
                pts.push(a);
            }
        }
        return pts;
    }

    let u = [d[0] / seg_len, d[1] / seg_len];
    let f = [a[0] - center[0], a[1] - center[1]];
    let t_mid = -dot2d(f, u);
    let closest = [a[0] + u[0] * t_mid, a[1] + u[1] * t_mid];
    let perp = dist2d(closest, center);
    if perp > radius + tol {
        return pts;
    }

    let half_chord = (radius * radius - perp * perp).max(0.0).sqrt();
    let t_eps = 1e-7 * (radius / seg_len).max(1.0);
    for s in [t_mid - half_chord, t_mid + half_chord] {
        let t = s / seg_len;
        if t >= -t_eps && t <= 1.0 + t_eps {
            let tc = t.clamp(0.0, 1.0);
            let pt = [a[0] + d[0] * tc, a[1] + d[1] * tc];
            if (dist2d(pt, center) - radius).abs() <= tol * 10.0 {
                let ang = (pt[1] - center[1]).atan2(pt[0] - center[0]).to_degrees();
                if angle_on_world_arc_tol(ang, start_deg, end_deg, ccw, 1e-5) {
                    pts.push(pt);
                }
            }
        }
    }
    pts
}

/// Analytic segment–arc intersection test in CAD Y-up world coordinates.
fn segment_intersects_arc(
    a: [f64; 2],
    b: [f64; 2],
    center: [f64; 2],
    radius: f64,
    start_deg: f64,
    end_deg: f64,
    ccw: bool,
) -> bool {
    !line_arc_intersection_points(a, b, center, radius, start_deg, end_deg, ccw).is_empty()
}

/// Analytic arc–arc intersection test in CAD Y-up world coordinates (including coincident
/// overlapping arcs and exact tangency).
#[expect(
    clippy::too_many_arguments,
    reason = "analytic circle-circle intersection takes two arc definitions directly"
)]
fn arcs_intersect(
    c1: [f64; 2],
    r1: f64,
    s1: f64,
    e1: f64,
    ccw1: bool,
    c2: [f64; 2],
    r2: f64,
    s2: f64,
    e2: f64,
    ccw2: bool,
) -> bool {
    let d = dist2d(c1, c2);
    let tol = 1e-7 * r1.max(r2).max(1.0);

    if d <= tol {
        if (r1 - r2).abs() > tol {
            return false;
        }
        // Coincident circles intersect iff their angular sweeps overlap.
        return angle_on_world_arc_tol(s1, s2, e2, ccw2, 1e-5)
            || angle_on_world_arc_tol(e1, s2, e2, ccw2, 1e-5)
            || angle_on_world_arc_tol(s2, s1, e1, ccw1, 1e-5)
            || angle_on_world_arc_tol(e2, s1, e1, ccw1, 1e-5);
    }

    if d > r1 + r2 + tol || d < (r1 - r2).abs() - tol {
        return false;
    }

    let a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
    let h = (r1 * r1 - a * a).max(0.0).sqrt();
    let ux = (c2[0] - c1[0]) / d;
    let uy = (c2[1] - c1[1]) / d;
    let vx = -uy;
    let vy = ux;
    let mx = c1[0] + a * ux;
    let my = c1[1] + a * uy;

    for sign in [1.0_f64, -1.0_f64] {
        let pt = [mx + sign * h * vx, my + sign * h * vy];
        let ang1 = (pt[1] - c1[1]).atan2(pt[0] - c1[0]).to_degrees();
        let ang2 = (pt[1] - c2[1]).atan2(pt[0] - c2[0]).to_degrees();
        if angle_on_world_arc_tol(ang1, s1, e1, ccw1, 1e-5)
            && angle_on_world_arc_tol(ang2, s2, e2, ccw2, 1e-5)
        {
            return true;
        }
    }
    false
}

fn contour_elems_intersect(a: &ContourElem, b: &ContourElem) -> bool {
    match (a, b) {
        (ContourElem::Line(p0, p1), ContourElem::Line(q0, q1)) => {
            segments_intersect(*p0, *p1, *q0, *q1)
        }
        (
            ContourElem::Line(p0, p1),
            ContourElem::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
            },
        )
        | (
            ContourElem::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
            },
            ContourElem::Line(p0, p1),
        ) => segment_intersects_arc(*p0, *p1, *center, *radius, *start_deg, *end_deg, *ccw),
        (
            ContourElem::Arc {
                center: c1,
                radius: r1,
                start_deg: s1,
                end_deg: e1,
                ccw: ccw1,
            },
            ContourElem::Arc {
                center: c2,
                radius: r2,
                start_deg: s2,
                end_deg: e2,
                ccw: ccw2,
            },
        ) => arcs_intersect(*c1, *r1, *s1, *e1, *ccw1, *c2, *r2, *s2, *e2, *ccw2),
    }
}

fn bboxes_overlap(a: [f64; 4], b: [f64; 4], pad: f64) -> bool {
    a[2] + pad >= b[0] && b[2] + pad >= a[0] && a[3] + pad >= b[1] && b[3] + pad >= a[1]
}

fn union_bbox(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

fn bbox_pad(a: [f64; 4], b: [f64; 4]) -> f64 {
    let span = (a[2] - a[0])
        .max(a[3] - a[1])
        .max(b[2] - b[0])
        .max(b[3] - b[1])
        .max(1.0);
    (2.0 * CUTOUT_SNAP_EPS).max(1e-6 * span)
}

fn elem_char_scale(elem: &ContourElem) -> f64 {
    match *elem {
        ContourElem::Line(a, b) => dist2d(a, b).max(1.0),
        ContourElem::Arc { radius, .. } => radius.max(1.0),
    }
}

/// Returns `true` if `a` and `b` overlap or intersect at any point outside `allowed_shared`.
fn contour_elems_have_extra_contact(
    a: &ContourElem,
    b: &ContourElem,
    allowed_shared: &[[f64; 2]],
) -> bool {
    if allowed_shared.is_empty() {
        return contour_elems_intersect(a, b);
    }

    let scale = elem_char_scale(a).max(elem_char_scale(b));
    let allowed_tol = (2.0 * CUTOUT_SNAP_EPS).max(1e-7 * scale);
    let matches_allowed =
        |pt: [f64; 2]| allowed_shared.iter().any(|&s| dist2d(pt, s) <= allowed_tol);

    match (a, b) {
        (ContourElem::Line(_, _), ContourElem::Line(_, _)) => {
            if allowed_shared.len() >= 2 {
                // Two straight edges sharing both endpoints always coincide.
                return true;
            }
            contour_elements_overlap_at_shared_vertex(a, b, allowed_shared[0])
        }
        (
            ContourElem::Line(p0, p1),
            ContourElem::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
            },
        )
        | (
            ContourElem::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
            },
            ContourElem::Line(p0, p1),
        ) => line_arc_intersection_points(*p0, *p1, *center, *radius, *start_deg, *end_deg, *ccw)
            .into_iter()
            .any(|pt| !matches_allowed(pt)),
        (
            ContourElem::Arc {
                center: c1,
                radius: r1,
                start_deg: s1,
                end_deg: e1,
                ccw: ccw1,
            },
            ContourElem::Arc {
                center: c2,
                radius: r2,
                start_deg: s2,
                end_deg: e2,
                ccw: ccw2,
            },
        ) => {
            let (c1, r1, s1, e1, ccw1) = (*c1, *r1, *s1, *e1, *ccw1);
            let (c2, r2, s2, e2, ccw2) = (*c2, *r2, *s2, *e2, *ccw2);
            let d = dist2d(c1, c2);
            let tol = 1e-7 * r1.max(r2).max(1.0);

            if d <= tol {
                if (r1 - r2).abs() > tol {
                    return false;
                }
                // Concentric same-radius arcs: reject any interior overlap.
                let m1 = a.midpoint();
                let m2 = b.midpoint();
                let a1 = (m1[1] - c2[1]).atan2(m1[0] - c2[0]).to_degrees();
                let a2 = (m2[1] - c1[1]).atan2(m2[0] - c1[0]).to_degrees();
                if angle_on_world_arc_tol(a1, s2, e2, ccw2, 1e-5)
                    || angle_on_world_arc_tol(a2, s1, e1, ccw1, 1e-5)
                {
                    return true;
                }
                // Also reject any endpoint touching the other arc outside allowed_shared.
                for pt in [a.start_point(), a.end_point()] {
                    let ang = (pt[1] - c2[1]).atan2(pt[0] - c2[0]).to_degrees();
                    if angle_on_world_arc_tol(ang, s2, e2, ccw2, 1e-5) && !matches_allowed(pt) {
                        return true;
                    }
                }
                for pt in [b.start_point(), b.end_point()] {
                    let ang = (pt[1] - c1[1]).atan2(pt[0] - c1[0]).to_degrees();
                    if angle_on_world_arc_tol(ang, s1, e1, ccw1, 1e-5) && !matches_allowed(pt) {
                        return true;
                    }
                }
                return false;
            }

            if d > r1 + r2 + tol || d < (r1 - r2).abs() - tol {
                return false;
            }

            let a_dist = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
            let h = (r1 * r1 - a_dist * a_dist).max(0.0).sqrt();
            let ux = (c2[0] - c1[0]) / d;
            let uy = (c2[1] - c1[1]) / d;
            let vx = -uy;
            let vy = ux;
            let mx = c1[0] + a_dist * ux;
            let my = c1[1] + a_dist * uy;

            for sign in [1.0_f64, -1.0_f64] {
                let pt = [mx + sign * h * vx, my + sign * h * vy];
                let ang1 = (pt[1] - c1[1]).atan2(pt[0] - c1[0]).to_degrees();
                let ang2 = (pt[1] - c2[1]).atan2(pt[0] - c2[0]).to_degrees();
                if angle_on_world_arc_tol(ang1, s1, e1, ccw1, 1e-5)
                    && angle_on_world_arc_tol(ang2, s2, e2, ccw2, 1e-5)
                    && !matches_allowed(pt)
                {
                    return true;
                }
            }
            false
        }
    }
}

/// Checks a finalized mixed line/arc contour for any self-intersection, overlap, or extra
/// intersection between both adjacent and non-adjacent elements. Adjacent elements may share
/// only their intended connecting endpoint (or both connecting endpoints in a closed 2-edge loop).
fn contour_has_self_intersection(contour: &[ContourElem], closed: bool) -> bool {
    let m = contour.len();
    if m < 2 {
        return false;
    }
    if m == 2 {
        return if closed {
            let allowed = [contour[0].start_point(), contour[0].end_point()];
            contour_elems_have_extra_contact(&contour[0], &contour[1], &allowed)
        } else {
            let allowed = [contour[0].end_point()];
            contour_elems_have_extra_contact(&contour[0], &contour[1], &allowed)
        };
    }

    let bboxes: Vec<[f64; 4]> = contour.iter().map(ContourElem::bbox).collect();
    for i in 0..m {
        for j in (i + 1)..m {
            if j == i + 1 {
                let allowed = [contour[i].end_point()];
                if contour_elems_have_extra_contact(&contour[i], &contour[j], &allowed) {
                    return true;
                }
            } else if closed && i == 0 && j == m - 1 {
                let allowed = [contour[m - 1].end_point()];
                if contour_elems_have_extra_contact(&contour[i], &contour[j], &allowed) {
                    return true;
                }
            } else if bboxes_overlap(bboxes[i], bboxes[j], bbox_pad(bboxes[i], bboxes[j]))
                && contour_elems_intersect(&contour[i], &contour[j])
            {
                return true;
            }
        }
    }
    false
}

fn dist_point_to_world_arc(
    p: [f64; 2],
    center: [f64; 2],
    radius: f64,
    start_deg: f64,
    end_deg: f64,
    ccw: bool,
) -> f64 {
    let dx = p[0] - center[0];
    let dy = p[1] - center[1];
    let d_center = dx.hypot(dy);
    if d_center > DEDUP_EPS {
        let ang = dy.atan2(dx).to_degrees();
        if angle_on_world_arc(ang, start_deg, end_deg, ccw) {
            return (d_center - radius).abs();
        }
    }
    let s_rad = start_deg.to_radians();
    let e_rad = end_deg.to_radians();
    let p_start = [
        center[0] + radius * s_rad.cos(),
        center[1] + radius * s_rad.sin(),
    ];
    let p_end = [
        center[0] + radius * e_rad.cos(),
        center[1] + radius * e_rad.sin(),
    ];
    dist2d(p, p_start).min(dist2d(p, p_end))
}

fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x_int = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

#[derive(Debug, Clone)]
enum ContourElem {
    Line([f64; 2], [f64; 2]),
    Arc {
        center: [f64; 2],
        radius: f64,
        start_deg: f64,
        end_deg: f64,
        ccw: bool,
    },
}

impl ContourElem {
    fn distance_to(&self, p: [f64; 2]) -> f64 {
        match *self {
            Self::Line(a, b) => dist_point_to_segment(p, a, b),
            Self::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
            } => dist_point_to_world_arc(p, center, radius, start_deg, end_deg, ccw),
        }
    }

    fn append_sampled_points(&self, out: &mut Vec<[f64; 2]>, arc_segments: usize) {
        match *self {
            Self::Line(a, b) => {
                if out.last().is_none_or(|&prev| dist2d(prev, a) > DEDUP_EPS) {
                    out.push(a);
                }
                if out.last().is_none_or(|&prev| dist2d(prev, b) > DEDUP_EPS) {
                    out.push(b);
                }
            }
            Self::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
            } => {
                let sweep = world_arc_sweep_deg(start_deg, end_deg, ccw);
                let steps = ((sweep / 90.0).ceil() as usize * arc_segments).max(4);
                let dir = if ccw { 1.0 } else { -1.0 };
                for step in 0..=steps {
                    let frac = (step as f64) / (steps as f64);
                    let ang = (start_deg + dir * sweep * frac).to_radians();
                    let pt = [
                        center[0] + radius * ang.cos(),
                        center[1] + radius * ang.sin(),
                    ];
                    if out.last().is_none_or(|&prev| dist2d(prev, pt) > DEDUP_EPS) {
                        out.push(pt);
                    }
                }
            }
        }
    }

    fn start_point(&self) -> [f64; 2] {
        match *self {
            Self::Line(a, _) => a,
            Self::Arc {
                center,
                radius,
                start_deg,
                ..
            } => {
                let rad = start_deg.to_radians();
                [
                    center[0] + radius * rad.cos(),
                    center[1] + radius * rad.sin(),
                ]
            }
        }
    }

    fn end_point(&self) -> [f64; 2] {
        match *self {
            Self::Line(_, b) => b,
            Self::Arc {
                center,
                radius,
                end_deg,
                ..
            } => {
                let rad = end_deg.to_radians();
                [
                    center[0] + radius * rad.cos(),
                    center[1] + radius * rad.sin(),
                ]
            }
        }
    }

    fn midpoint(&self) -> [f64; 2] {
        match *self {
            Self::Line(a, b) => [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5],
            Self::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
            } => {
                let sweep = world_arc_sweep_deg(start_deg, end_deg, ccw);
                let mid_deg = if ccw {
                    start_deg + sweep * 0.5
                } else {
                    start_deg - sweep * 0.5
                };
                let rad = mid_deg.to_radians();
                [
                    center[0] + radius * rad.cos(),
                    center[1] + radius * rad.sin(),
                ]
            }
        }
    }

    fn bbox(&self) -> [f64; 4] {
        match *self {
            Self::Line(a, b) => [
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[0].max(b[0]),
                a[1].max(b[1]),
            ],
            Self::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
            } => {
                let p0 = self.start_point();
                let p1 = self.end_point();
                let mut min_x = p0[0].min(p1[0]);
                let mut max_x = p0[0].max(p1[0]);
                let mut min_y = p0[1].min(p1[1]);
                let mut max_y = p0[1].max(p1[1]);
                for (ang, pt) in [
                    (0.0, [center[0] + radius, center[1]]),
                    (90.0, [center[0], center[1] + radius]),
                    (180.0, [center[0] - radius, center[1]]),
                    (270.0, [center[0], center[1] - radius]),
                ] {
                    if angle_on_world_arc(ang, start_deg, end_deg, ccw) {
                        min_x = min_x.min(pt[0]);
                        max_x = max_x.max(pt[0]);
                        min_y = min_y.min(pt[1]);
                        max_y = max_y.max(pt[1]);
                    }
                }
                [min_x, min_y, max_x, max_y]
            }
        }
    }

    fn reversed(&self) -> Self {
        match *self {
            Self::Line(a, b) => Self::Line(b, a),
            Self::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
            } => Self::Arc {
                center,
                radius,
                start_deg: end_deg,
                end_deg: start_deg,
                ccw: !ccw,
            },
        }
    }
}

/// Exact normal-monotone primitive for analytic scanline clipping.
#[derive(Debug, Clone, Copy)]
enum MonotoneElem {
    Line([f64; 2], [f64; 2]),
    Arc {
        center: [f64; 2],
        radius: f64,
        p0: [f64; 2],
        p1: [f64; 2],
        /// `+1.0` when `dot(p - center, dir) >= 0` across the sub-arc interior, else `-1.0`.
        dir_sign: f64,
    },
}

fn signed_delta_along_arc(start_deg: f64, target_deg: f64, ccw: bool) -> f64 {
    if ccw {
        (target_deg - start_deg).rem_euclid(360.0)
    } else {
        (start_deg - target_deg).rem_euclid(360.0)
    }
}

/// Converts a closed sequence of analytic lines/arcs into `norm`-monotone primitives with
/// bit-identical shared vertices across consecutive segments and exact turning points.
fn contour_to_monotone(
    contour: &[ContourElem],
    angle_deg: f64,
    norm: [f64; 2],
) -> Vec<MonotoneElem> {
    let mut out = Vec::with_capacity(contour.len() + 8);
    let m = contour.len();
    if m == 0 {
        return out;
    }

    // Collect canonical shared endpoints between adjacent elements so floating-point trig
    // noise never opens a hairline gap at a vertex lying on a scanline.
    let shared_starts: Vec<[f64; 2]> = contour.iter().map(ContourElem::start_point).collect();

    let pos_norm_deg = angle_deg + 90.0;
    let neg_norm_deg = angle_deg - 90.0;

    for (i, elem) in contour.iter().enumerate() {
        let p_start = shared_starts[i];
        let p_end = if i + 1 < m {
            let next_start = shared_starts[i + 1];
            if dist2d(elem.end_point(), next_start) <= 1e-5 {
                next_start
            } else {
                elem.end_point()
            }
        } else {
            let first_start = shared_starts[0];
            if dist2d(elem.end_point(), first_start) <= 1e-5 {
                first_start
            } else {
                elem.end_point()
            }
        };

        match *elem {
            ContourElem::Line(_, _) => {
                if dist2d(p_start, p_end) > DEDUP_EPS {
                    out.push(MonotoneElem::Line(p_start, p_end));
                }
            }
            ContourElem::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
            } => {
                let sweep = world_arc_sweep_deg(start_deg, end_deg, ccw);
                if sweep <= GEOM_EPS || radius <= DEDUP_EPS {
                    continue;
                }
                let dir_mul = if ccw { 1.0 } else { -1.0 };
                let mut stops: Vec<(f64, [f64; 2])> = Vec::with_capacity(4);
                stops.push((0.0, p_start));

                let mut splits: Vec<(f64, [f64; 2])> = Vec::with_capacity(2);
                for (cand_deg, sign) in [(pos_norm_deg, 1.0_f64), (neg_norm_deg, -1.0_f64)] {
                    let off = signed_delta_along_arc(start_deg, cand_deg, ccw);
                    if off > 1e-7 && off < sweep - 1e-7 {
                        let tp = [
                            center[0] + sign * radius * norm[0],
                            center[1] + sign * radius * norm[1],
                        ];
                        splits.push((off, tp));
                    }
                }
                splits.sort_by(|a, b| a.0.total_cmp(&b.0));
                stops.extend(splits);
                stops.push((sweep, p_end));

                for win in stops.windows(2) {
                    let (off0, pt0) = win[0];
                    let (off1, pt1) = win[1];
                    if off1 - off0 <= 1e-9 {
                        continue;
                    }
                    let mid_ang_deg = start_deg + dir_mul * (off0 + off1) * 0.5;
                    let dir_sign = if (mid_ang_deg - angle_deg).to_radians().cos() >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    out.push(MonotoneElem::Arc {
                        center,
                        radius,
                        p0: pt0,
                        p1: pt1,
                        dir_sign,
                    });
                }
            }
        }
    }
    out
}

/// Computes exact `[n_min, n_max]` projection extrema of an analytic contour along `norm`.
fn contour_normal_bounds(contour: &[ContourElem], angle_deg: f64, norm: [f64; 2]) -> (f64, f64) {
    let mut n_min = f64::INFINITY;
    let mut n_max = f64::NEG_INFINITY;
    let pos_norm_deg = angle_deg + 90.0;
    let neg_norm_deg = angle_deg - 90.0;

    for elem in contour {
        let p0 = elem.start_point();
        let p1 = elem.end_point();
        let n0 = dot2d(p0, norm);
        let n1 = dot2d(p1, norm);
        n_min = n_min.min(n0).min(n1);
        n_max = n_max.max(n0).max(n1);
        if let ContourElem::Arc {
            center,
            radius,
            start_deg,
            end_deg,
            ccw,
        } = *elem
        {
            let nc = dot2d(center, norm);
            if angle_on_world_arc(pos_norm_deg, start_deg, end_deg, ccw) {
                n_max = n_max.max(nc + radius);
            }
            if angle_on_world_arc(neg_norm_deg, start_deg, end_deg, ccw) {
                n_min = n_min.min(nc - radius);
            }
        }
    }
    (n_min, n_max)
}

/// Computes sorted analytic scanline intersection coordinates along `dir` at offset `c`.
fn contour_scanline_hits(
    monotone: &[MonotoneElem],
    dir: [f64; 2],
    norm: [f64; 2],
    c: f64,
    hits: &mut Vec<f64>,
) {
    hits.clear();
    for elem in monotone {
        match *elem {
            MonotoneElem::Line(a, b) => {
                let na = dot2d(a, norm) - c;
                let nb = dot2d(b, norm) - c;
                if (na <= 0.0 && nb > 0.0) || (nb <= 0.0 && na > 0.0) {
                    let alpha = -na / (nb - na);
                    let pt = [a[0] + alpha * (b[0] - a[0]), a[1] + alpha * (b[1] - a[1])];
                    hits.push(dot2d(pt, dir));
                }
            }
            MonotoneElem::Arc {
                center,
                radius,
                p0,
                p1,
                dir_sign,
            } => {
                let n0 = dot2d(p0, norm) - c;
                let n1 = dot2d(p1, norm) - c;
                if (n0 <= 0.0 && n1 > 0.0) || (n1 <= 0.0 && n0 > 0.0) {
                    let perp = c - dot2d(center, norm);
                    let half_chord = (radius * radius - perp * perp).max(0.0).sqrt();
                    hits.push(dot2d(center, dir) + dir_sign * half_chord);
                }
            }
        }
    }
    hits.sort_by(f64::total_cmp);
}

fn subtract_interval(intervals: &mut Vec<(f64, f64)>, cut_lo: f64, cut_hi: f64, min_piece: f64) {
    if cut_hi <= cut_lo + DEDUP_EPS || intervals.is_empty() {
        return;
    }
    let mut next_intervals = Vec::with_capacity(intervals.len() + 1);
    for &(a, b) in intervals.iter() {
        if cut_hi <= a || cut_lo >= b {
            next_intervals.push((a, b));
        } else {
            if cut_lo - a > min_piece {
                next_intervals.push((a, cut_lo));
            }
            if b - cut_hi > min_piece {
                next_intervals.push((cut_hi, b));
            }
        }
    }
    *intervals = next_intervals;
}

/// Exact analytic point-in-contour test via horizontal even-odd ray casting.
fn point_in_contour_exact(p: [f64; 2], monotone_h: &[MonotoneElem]) -> bool {
    let mut hits = Vec::new();
    contour_scanline_hits(monotone_h, [1.0, 0.0], [0.0, 1.0], p[1], &mut hits);
    let mut inside = false;
    for hx in hits {
        if hx > p[0] {
            inside = !inside;
        }
    }
    inside
}

/// Exact signed area of a closed line/arc contour via Green's theorem (`0.5 ∮ (x dy - y dx)`).
fn contour_signed_area(contour: &[ContourElem]) -> f64 {
    let mut area = 0.0;
    for elem in contour {
        match *elem {
            ContourElem::Line(a, b) => {
                area += 0.5 * (a[0] * b[1] - b[0] * a[1]);
            }
            ContourElem::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
            } => {
                let sweep = world_arc_sweep_deg(start_deg, end_deg, ccw);
                let signed_rad = if ccw {
                    sweep.to_radians()
                } else {
                    -sweep.to_radians()
                };
                let t0 = start_deg.to_radians();
                let t1 = t0 + signed_rad;
                area += 0.5
                    * (radius * radius * signed_rad
                        + radius
                            * (center[0] * (t1.sin() - t0.sin())
                                - center[1] * (t1.cos() - t0.cos())));
            }
        }
    }
    area
}

fn circle_intersects_contour(center: [f64; 2], radius: f64, contour: &[ContourElem]) -> bool {
    for elem in contour {
        match *elem {
            ContourElem::Line(a, b) => {
                let tol = 1e-7 * radius.max(dist2d(a, b)).max(1.0);
                let d_min = dist_point_to_segment(center, a, b);
                let d_max = dist2d(center, a).max(dist2d(center, b));
                if d_min <= radius + tol && d_max >= radius - tol {
                    return true;
                }
            }
            ContourElem::Arc {
                center: c2,
                radius: r2,
                start_deg,
                end_deg,
                ccw,
            } => {
                if arcs_intersect(
                    center, radius, 0.0, 360.0, true, c2, r2, start_deg, end_deg, ccw,
                ) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_non_profile_layer(layer: &str) -> bool {
    let up = layer.to_ascii_uppercase();
    matches!(
        up.as_str(),
        "CENTERLINE"
            | "DIMS"
            | "DIMENSION"
            | "HATCH"
            | "PROJECTION"
            | "ANNOTATIONS"
            | "CONSTRUCTION"
            | "DEFPOINTS"
    )
}

#[derive(Debug, Clone)]
struct ProfileElem {
    elem: ContourElem,
    bbox: [f64; 4],
    owner_id: String,
    comp_id: Option<usize>,
    candidate_idx: Option<usize>,
}

#[derive(Debug, Clone)]
struct CutoutCycle {
    comp_id: usize,
    layer: String,
    contour: Vec<ContourElem>,
    elem_bboxes: Vec<[f64; 4]>,
    bbox: [f64; 4],
    monotone_h: Vec<MonotoneElem>,
    prov: SourceProvenance,
    label: String,
}

#[derive(Debug, Clone)]
struct RejectedCutoutComponent {
    contour: Vec<ContourElem>,
    bbox: [f64; 4],
    prov: SourceProvenance,
    label: String,
    reason: &'static str,
}

#[derive(Debug, Default)]
struct CutoutAnalysis {
    candidates: Vec<CutoutCycle>,
    rejected_components: Vec<RejectedCutoutComponent>,
    profile_elems_by_layer: BTreeMap<String, Vec<ProfileElem>>,
}

fn contour_elements_bbox(elems: &[ContourElem]) -> Option<[f64; 4]> {
    let first = elems.first()?.bbox();
    Some(
        elems[1..]
            .iter()
            .fold(first, |acc, elem| union_bbox(acc, elem.bbox())),
    )
}

fn contour_elements_overlap_at_shared_vertex(
    a: &ContourElem,
    b: &ContourElem,
    shared: [f64; 2],
) -> bool {
    match (a, b) {
        (ContourElem::Line(p0, p1), ContourElem::Line(q0, q1)) => {
            let (p0, p1, q0, q1) = (*p0, *p1, *q0, *q1);
            let other_a = if dist2d(p0, shared) < dist2d(p1, shared) {
                p1
            } else {
                p0
            };
            let other_b = if dist2d(q0, shared) < dist2d(q1, shared) {
                q1
            } else {
                q0
            };
            let l1 = dist2d(shared, other_a);
            let l2 = dist2d(shared, other_b);
            if l1 <= DEDUP_EPS || l2 <= DEDUP_EPS {
                return true;
            }
            let u1 = [(other_a[0] - shared[0]) / l1, (other_a[1] - shared[1]) / l1];
            let u2 = [(other_b[0] - shared[0]) / l2, (other_b[1] - shared[1]) / l2];
            dot2d(u1, u2) > 1.0 - 1e-6
        }
        (
            ContourElem::Arc {
                center: c1,
                radius: r1,
                start_deg: s1,
                end_deg: e1,
                ccw: ccw1,
            },
            ContourElem::Arc {
                center: c2,
                radius: r2,
                start_deg: s2,
                end_deg: e2,
                ccw: ccw2,
            },
        ) => {
            let (c1, r1, s1, e1, ccw1) = (*c1, *r1, *s1, *e1, *ccw1);
            let (c2, r2, s2, e2, ccw2) = (*c2, *r2, *s2, *e2, *ccw2);
            let tol = 1e-7 * r1.max(r2).max(1.0);
            if dist2d(c1, c2) <= tol && (r1 - r2).abs() <= tol {
                let m1 = a.midpoint();
                let m2 = b.midpoint();
                let a1 = (m1[1] - c2[1]).atan2(m1[0] - c2[0]).to_degrees();
                let a2 = (m2[1] - c1[1]).atan2(m2[0] - c1[0]).to_degrees();
                angle_on_world_arc_tol(a1, s2, e2, ccw2, 1e-5)
                    || angle_on_world_arc_tol(a2, s1, e1, ccw1, 1e-5)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn cycle_is_simple(cycle: &[ContourElem]) -> bool {
    cycle.len() >= 2 && !contour_has_self_intersection(cycle, true)
}

/// Extracts simple, strictly degree-2 closed cycles assembled from open profile polylines
/// and standalone non-full arcs grouped by common profile layer (independent of declaration
/// order, winding, or literal layer name), while retaining all profile elements by layer and
/// recording ambiguous branching/non-simple components for warning emission.
fn collect_cutout_analysis(
    polys: &[PolyRecord],
    arcs: &[ArcRecord],
    unit_mm: f64,
) -> CutoutAnalysis {
    struct RawEdge {
        elem: ContourElem,
        bbox: [f64; 4],
        prov: SourceProvenance,
        src_id: String,
        profile_elem_idx: usize,
    }

    let mut by_layer: BTreeMap<String, Vec<RawEdge>> = BTreeMap::new();
    let mut profile_elems_by_layer: BTreeMap<String, Vec<ProfileElem>> = BTreeMap::new();

    for poly in polys {
        if is_non_profile_layer(&poly.layer) {
            continue;
        }
        if poly.closed {
            let prof_elems = profile_elems_by_layer
                .entry(poly.layer.clone())
                .or_default();
            if !poly.contour.is_empty() {
                for elem in &poly.contour {
                    prof_elems.push(ProfileElem {
                        elem: elem.clone(),
                        bbox: elem.bbox(),
                        owner_id: poly.id.clone(),
                        comp_id: None,
                        candidate_idx: None,
                    });
                }
            } else if poly.points.len() >= 2 {
                let n = poly.points.len();
                for i in 0..n {
                    let elem = ContourElem::Line(poly.points[i], poly.points[(i + 1) % n]);
                    prof_elems.push(ProfileElem {
                        bbox: elem.bbox(),
                        elem,
                        owner_id: poly.id.clone(),
                        comp_id: None,
                        candidate_idx: None,
                    });
                }
            }
            continue;
        }

        let edges = by_layer.entry(poly.layer.clone()).or_default();
        let prof_elems = profile_elems_by_layer
            .entry(poly.layer.clone())
            .or_default();
        if !poly.contour.is_empty() {
            for elem in &poly.contour {
                if dist2d(elem.start_point(), elem.end_point()) > GEOM_EPS {
                    let bbox = elem.bbox();
                    let profile_elem_idx = prof_elems.len();
                    prof_elems.push(ProfileElem {
                        elem: elem.clone(),
                        bbox,
                        owner_id: poly.id.clone(),
                        comp_id: None,
                        candidate_idx: None,
                    });
                    edges.push(RawEdge {
                        elem: elem.clone(),
                        bbox,
                        prov: poly.provenance.clone(),
                        src_id: poly.id.clone(),
                        profile_elem_idx,
                    });
                }
            }
        } else {
            for win in poly.points.windows(2) {
                if dist2d(win[0], win[1]) > GEOM_EPS {
                    let elem = ContourElem::Line(win[0], win[1]);
                    let bbox = elem.bbox();
                    let profile_elem_idx = prof_elems.len();
                    prof_elems.push(ProfileElem {
                        elem: elem.clone(),
                        bbox,
                        owner_id: poly.id.clone(),
                        comp_id: None,
                        candidate_idx: None,
                    });
                    edges.push(RawEdge {
                        elem,
                        bbox,
                        prov: poly.provenance.clone(),
                        src_id: poly.id.clone(),
                        profile_elem_idx,
                    });
                }
            }
        }
    }

    for arc in arcs {
        if is_non_profile_layer(&arc.layer) || arc.r <= GEOM_EPS {
            continue;
        }
        let sweep = world_arc_sweep_deg(arc.start_deg, arc.end_deg, arc.ccw);
        if sweep <= GEOM_EPS {
            continue;
        }
        let elem = ContourElem::Arc {
            center: [arc.cx, arc.cy],
            radius: arc.r,
            start_deg: arc.start_deg,
            end_deg: arc.end_deg,
            ccw: arc.ccw,
        };
        let bbox = elem.bbox();
        let prof_elems = profile_elems_by_layer.entry(arc.layer.clone()).or_default();
        if sweep >= 360.0 - GEOM_EPS {
            // Full circles cannot join an open composite cycle, but still block touching cycles.
            prof_elems.push(ProfileElem {
                elem,
                bbox,
                owner_id: arc.id.clone(),
                comp_id: None,
                candidate_idx: None,
            });
            continue;
        }
        let profile_elem_idx = prof_elems.len();
        prof_elems.push(ProfileElem {
            elem: elem.clone(),
            bbox,
            owner_id: arc.id.clone(),
            comp_id: None,
            candidate_idx: None,
        });
        by_layer
            .entry(arc.layer.clone())
            .or_default()
            .push(RawEdge {
                elem,
                bbox,
                prov: arc.provenance.clone(),
                src_id: arc.id.clone(),
                profile_elem_idx,
            });
    }

    let mut candidates = Vec::new();
    let mut rejected_components = Vec::new();
    let mut next_comp_id = 0usize;

    for (layer, raw_edges) in by_layer {
        if raw_edges.is_empty() {
            continue;
        }
        let layer_prof_elems = profile_elems_by_layer
            .get_mut(&layer)
            .expect("layer profile elems populated");

        // Cluster endpoints within tight tolerance `CUTOUT_SNAP_EPS`.
        let mut nodes: Vec<[f64; 2]> = Vec::new();
        let mut find_or_insert = |pt: [f64; 2]| -> usize {
            if let Some(idx) = nodes.iter().position(|&n| dist2d(n, pt) <= CUTOUT_SNAP_EPS) {
                idx
            } else {
                let idx = nodes.len();
                nodes.push(pt);
                idx
            }
        };

        let mut edge_nodes: Vec<(usize, usize)> = Vec::with_capacity(raw_edges.len());
        let mut adj: Vec<Vec<(usize, usize)>> = Vec::new();
        for (e_idx, edge) in raw_edges.iter().enumerate() {
            let u = find_or_insert(edge.elem.start_point());
            let v = find_or_insert(edge.elem.end_point());
            let needed = u.max(v) + 1;
            while adj.len() < needed {
                adj.push(Vec::new());
            }
            edge_nodes.push((u, v));
            adj[u].push((e_idx, v));
            if u != v {
                adj[v].push((e_idx, u));
            } else {
                // Self-loop edge gets degree 2 on its single vertex; push again so it's rejected
                // as a degenerate component rather than masquerading as a valid degree-2 cycle.
                adj[u].push((e_idx, v));
                adj[u].push((e_idx, v));
            }
        }

        // Diagnostic-only links between open ends. Never relax structural snapping:
        // even a tiny gap preserves material. Include drawing-scale misses up to
        // 0.05 mm as well as numerical misses within ten snap tolerances.
        let near_tol = (10.0 * CUTOUT_SNAP_EPS).max(0.05 / unit_mm);
        let mut loose_ends: Vec<_> = (0..nodes.len()).filter(|&i| adj[i].len() == 1).collect();
        // Keep ambiguous groups independent of declaration order and winding.
        loose_ends.sort_by(|&a, &b| {
            nodes[a][0]
                .total_cmp(&nodes[b][0])
                .then(nodes[a][1].total_cmp(&nodes[b][1]))
        });
        let mut near = vec![None; nodes.len()];
        for (i, &u) in loose_ends.iter().enumerate() {
            for &v in loose_ends[..i].iter().rev() {
                if nodes[u][0] - nodes[v][0] > near_tol + GEOM_EPS {
                    break;
                }
                let gap = dist2d(nodes[u], nodes[v]);
                if near[v].is_none() && gap > CUTOUT_SNAP_EPS && gap <= near_tol + GEOM_EPS {
                    near[u] = Some(v);
                    near[v] = Some(u);
                    break;
                }
            }
        }
        let mut visited_nodes = vec![false; nodes.len()];
        for start_node in 0..nodes.len() {
            if visited_nodes[start_node] || adj[start_node].is_empty() {
                continue;
            }
            // BFS connected component.
            let mut comp_nodes = Vec::new();
            let mut comp_edge_set = BTreeSet::new();
            let mut stack = vec![start_node];
            visited_nodes[start_node] = true;
            while let Some(u) = stack.pop() {
                comp_nodes.push(u);
                if let Some(v) = near[u]
                    && !visited_nodes[v]
                {
                    visited_nodes[v] = true;
                    stack.push(v);
                }
                for &(e_idx, v) in &adj[u] {
                    comp_edge_set.insert(e_idx);
                    if !visited_nodes[v] {
                        visited_nodes[v] = true;
                        stack.push(v);
                    }
                }
            }

            let comp_id = next_comp_id;
            next_comp_id += 1;
            for &e_idx in &comp_edge_set {
                layer_prof_elems[raw_edges[e_idx].profile_elem_idx].comp_id = Some(comp_id);
            }

            let mut label_ids: Vec<&str> = comp_edge_set
                .iter()
                .map(|&e| raw_edges[e].src_id.as_str())
                .collect();
            label_ids.sort_unstable();
            label_ids.dedup();
            let label = label_ids.join("+");
            let first_prov = comp_edge_set
                .iter()
                .next()
                .map(|&e| raw_edges[e].prov.clone())
                .unwrap_or_default();

            let has_branch = comp_nodes.iter().any(|&u| adj[u].len() >= 3);
            let has_self_loop = comp_edge_set
                .iter()
                .any(|&e| edge_nodes[e].0 == edge_nodes[e].1);

            // Require strict degree-2 at every vertex and no self-loops.
            if comp_nodes.len() < 2
                || comp_edge_set.len() != comp_nodes.len()
                || comp_nodes.iter().any(|&u| adj[u].len() != 2)
                || has_self_loop
            {
                let near_miss = comp_edge_set.len() >= 2
                    && comp_nodes.iter().any(|&u| near[u].is_some())
                    && comp_nodes
                        .iter()
                        .all(|&u| adj[u].len() == 2 || near[u].is_some());
                if has_branch || has_self_loop || near_miss {
                    let contour: Vec<ContourElem> = comp_edge_set
                        .iter()
                        .map(|&e| raw_edges[e].elem.clone())
                        .collect();
                    if let Some(bbox) = contour_elements_bbox(&contour) {
                        rejected_components.push(RejectedCutoutComponent {
                            contour,
                            bbox,
                            prov: first_prov,
                            label,
                            reason: if has_branch {
                                "contains a branch junction (degree >= 3)"
                            } else if near_miss {
                                "has an open gap beyond the snap tolerance"
                            } else {
                                "contains a degenerate self-loop edge"
                            },
                        });
                    }
                }
                continue;
            }

            // Walk the unique simple topological cycle.
            let mut used_edges = vec![false; raw_edges.len()];
            let mut cycle_elems: Vec<ContourElem> = Vec::with_capacity(comp_edge_set.len());
            let mut elem_bboxes: Vec<[f64; 4]> = Vec::with_capacity(comp_edge_set.len());
            let mut curr = start_node;

            while let Some(&(e_idx, next_v)) = adj[curr].iter().find(|&&(e, _)| !used_edges[e]) {
                used_edges[e_idx] = true;
                let (u, _v) = edge_nodes[e_idx];
                let elem = if u == curr {
                    raw_edges[e_idx].elem.clone()
                } else {
                    raw_edges[e_idx].elem.reversed()
                };
                cycle_elems.push(elem);
                elem_bboxes.push(raw_edges[e_idx].bbox);
                curr = next_v;
                if curr == start_node {
                    break;
                }
            }

            if cycle_elems.len() != comp_edge_set.len() || curr != start_node {
                continue;
            }
            let Some(bbox) = contour_elements_bbox(&cycle_elems) else {
                continue;
            };
            if !cycle_is_simple(&cycle_elems) {
                rejected_components.push(RejectedCutoutComponent {
                    contour: cycle_elems,
                    bbox,
                    prov: first_prov,
                    label,
                    reason: "self-intersects or overlaps an adjacent element",
                });
                continue;
            }
            if contour_signed_area(&cycle_elems).abs() <= GEOM_EPS {
                rejected_components.push(RejectedCutoutComponent {
                    contour: cycle_elems,
                    bbox,
                    prov: first_prov,
                    label,
                    reason: "has zero enclosed area",
                });
                continue;
            }

            let cand_idx = candidates.len();
            for &e_idx in &comp_edge_set {
                layer_prof_elems[raw_edges[e_idx].profile_elem_idx].candidate_idx = Some(cand_idx);
            }
            let monotone_h = contour_to_monotone(&cycle_elems, 0.0, [0.0, 1.0]);
            candidates.push(CutoutCycle {
                comp_id,
                layer: layer.clone(),
                contour: cycle_elems,
                elem_bboxes,
                bbox,
                monotone_h,
                prov: first_prov,
                label,
            });
        }
    }

    CutoutAnalysis {
        candidates,
        rejected_components,
        profile_elems_by_layer,
    }
}

fn contour_elements_disjoint_bbox(
    a: &[ContourElem],
    a_bboxes: &[[f64; 4]],
    b: &[ContourElem],
    b_bboxes: &[[f64; 4]],
) -> bool {
    for (ea, ba) in a.iter().zip(a_bboxes) {
        for (eb, bb) in b.iter().zip(b_bboxes) {
            if bboxes_overlap(*ba, *bb, bbox_pad(*ba, *bb)) && contour_elems_intersect(ea, eb) {
                return false;
            }
        }
    }
    true
}

/// Filters candidate composite cutout cycles to those strictly contained inside `poly`,
/// isolated from all remaining same-layer profile elements (including open and rejected
/// components), mutually disjoint, non-nested, and disjoint from circular holes inside `poly`.
/// Emits one Layer 2 warning per ambiguous component without erasing material.
fn resolve_cutouts_for_poly<'a>(
    poly: &PolyRecord,
    outer_contour: &[ContourElem],
    holes: &[([f64; 2], f64)],
    analysis: &'a CutoutAnalysis,
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<&'a CutoutCycle> {
    let outer_mono_h = contour_to_monotone(outer_contour, 0.0, [0.0, 1.0]);
    let outer_elem_bboxes: Vec<[f64; 4]> = outer_contour.iter().map(ContourElem::bbox).collect();
    let Some(outer_bbox) = contour_elements_bbox(outer_contour) else {
        return Vec::new();
    };

    // Step 0: warn once per rejected ambiguous component (branching, self-loop, non-simple,
    // or zero-area cycle) located inside `poly`.
    for rej in &analysis.rejected_components {
        if !bboxes_overlap(rej.bbox, outer_bbox, bbox_pad(rej.bbox, outer_bbox)) {
            continue;
        }
        let inside = rej.contour.iter().all(|elem| {
            point_in_contour_exact(elem.start_point(), &outer_mono_h)
                && point_in_contour_exact(elem.end_point(), &outer_mono_h)
                && point_in_contour_exact(elem.midpoint(), &outer_mono_h)
                && !outer_contour
                    .iter()
                    .any(|outer| contour_elems_intersect(elem, outer))
        });
        if inside {
            diagnostics.push(make_diag(
                DiagnosticCode::DataInkHygiene,
                Severity::Warning,
                Some(rej.label.clone()),
                &rej.prov,
                format!(
                    "Composite cutout candidate `{}` inside `{}` {}; skipping cutout hatch subtraction.",
                    rej.label, poly.id, rej.reason
                ),
                None,
                None,
                Some(String::from(
                    "Use a simple, strictly closed, non-branching loop for composite cutout hatch subtraction.",
                )),
            ));
        }
    }

    // Step 1: strict geometric containment (disjoint from outer boundary + all sample points inside).
    let mut contained: Vec<(usize, &'a CutoutCycle)> = Vec::new();
    for (cand_idx, cand) in analysis.candidates.iter().enumerate() {
        if !bboxes_overlap(cand.bbox, outer_bbox, bbox_pad(cand.bbox, outer_bbox)) {
            continue;
        }
        if !contour_elements_disjoint_bbox(
            &cand.contour,
            &cand.elem_bboxes,
            outer_contour,
            &outer_elem_bboxes,
        ) {
            continue;
        }
        let all_inside = cand.contour.iter().all(|elem| {
            point_in_contour_exact(elem.start_point(), &outer_mono_h)
                && point_in_contour_exact(elem.midpoint(), &outer_mono_h)
        });
        if all_inside {
            contained.push((cand_idx, cand));
        }
    }
    if contained.is_empty() {
        return Vec::new();
    }

    let contained_cand_indices: BTreeSet<usize> = contained.iter().map(|&(idx, _)| idx).collect();
    let mut ambiguous = vec![false; contained.len()];

    // Step 2: reject any candidate cycle touched or crossed by any remaining same-layer profile
    // element (including open branches, rejected components, full circles, and other closed polys).
    for (i, &(_, cand)) in contained.iter().enumerate() {
        let Some(layer_elems) = analysis.profile_elems_by_layer.get(&cand.layer) else {
            continue;
        };
        let mut touching_ids: Vec<&str> = Vec::new();
        for pe in layer_elems {
            if pe.comp_id == Some(cand.comp_id) || pe.owner_id == poly.id {
                continue;
            }
            if pe
                .candidate_idx
                .is_some_and(|idx| contained_cand_indices.contains(&idx))
            {
                // Mutual contact between contained candidate cycles is handled in Step 3 so each
                // ambiguous pair emits only one warning.
                continue;
            }
            if !bboxes_overlap(pe.bbox, cand.bbox, bbox_pad(pe.bbox, cand.bbox)) {
                continue;
            }
            let hits = cand.contour.iter().zip(&cand.elem_bboxes).any(|(ea, ba)| {
                bboxes_overlap(pe.bbox, *ba, bbox_pad(pe.bbox, *ba))
                    && contour_elems_intersect(ea, &pe.elem)
            });
            if hits {
                touching_ids.push(pe.owner_id.as_str());
            }
        }
        if !touching_ids.is_empty() {
            touching_ids.sort_unstable();
            touching_ids.dedup();
            let touched = touching_ids.join("+");
            ambiguous[i] = true;
            diagnostics.push(make_diag(
                DiagnosticCode::DataInkHygiene,
                Severity::Warning,
                Some(format!("{} <-> {touched}", cand.label)),
                &cand.prov,
                format!(
                    "Composite cutout candidate `{}` inside `{}` touches or crosses same-layer profile element `{touched}`; skipping cutout hatch subtraction.",
                    cand.label, poly.id
                ),
                None,
                None,
                Some(String::from(
                    "Isolate composite cutout loops from open branches and other same-layer profile elements.",
                )),
            ));
        }
    }

    // Step 3: reject any pair that touches, intersects, or nests inside another candidate cycle.
    for i in 0..contained.len() {
        for j in (i + 1)..contained.len() {
            let a = contained[i].1;
            let b = contained[j].1;
            let touches = bboxes_overlap(a.bbox, b.bbox, bbox_pad(a.bbox, b.bbox))
                && !contour_elements_disjoint_bbox(
                    &a.contour,
                    &a.elem_bboxes,
                    &b.contour,
                    &b.elem_bboxes,
                );
            let nested = if touches {
                false
            } else {
                let p_b = b.contour[0].midpoint();
                let p_a = a.contour[0].midpoint();
                point_in_contour_exact(p_b, &a.monotone_h)
                    || point_in_contour_exact(p_a, &b.monotone_h)
            };
            if touches || nested {
                ambiguous[i] = true;
                ambiguous[j] = true;
                diagnostics.push(make_diag(
                    DiagnosticCode::DataInkHygiene,
                    Severity::Warning,
                    Some(format!("{} <-> {}", a.label, b.label)),
                    &b.prov,
                    format!(
                        "Composite cutout candidates `{}` and `{}` inside `{}` touch, overlap, or nest; skipping both for hatch subtraction.",
                        a.label, b.label, poly.id
                    ),
                    None,
                    None,
                    Some(String::from(
                        "Separate composite cutout loops so they are strictly disjoint inside the hatched profile.",
                    )),
                ));
            }
        }
    }

    // Step 4: reject any candidate cycle touching, crossing, or enclosing a circular hole.
    for (i, &(_, cand)) in contained.iter().enumerate() {
        if ambiguous[i] {
            continue;
        }
        for &(hc, hr) in holes {
            let hits_boundary = circle_intersects_contour(hc, hr, &cand.contour);
            let encloses_hole = !hits_boundary && point_in_contour_exact(hc, &cand.monotone_h);
            if hits_boundary || encloses_hole {
                ambiguous[i] = true;
                diagnostics.push(make_diag(
                    DiagnosticCode::DataInkHygiene,
                    Severity::Warning,
                    Some(cand.label.clone()),
                    &cand.prov,
                    format!(
                        "Composite cutout candidate `{}` inside `{}` touches or encloses a circular hole; skipping cutout hatch subtraction.",
                        cand.label, poly.id
                    ),
                    None,
                    None,
                    Some(String::from(
                        "Separate the composite cutout from circular bores inside the hatched profile.",
                    )),
                ));
                break;
            }
        }
    }

    contained
        .into_iter()
        .enumerate()
        .filter_map(|(i, (_, c))| (!ambiguous[i]).then_some(c))
        .collect()
}

#[derive(Debug, Clone)]
struct FilletSpec {
    radius: f64,
    prov: SourceProvenance,
    label_desc: String,
}

#[derive(Debug, Clone)]
enum ExplicitTarget {
    Absent,
    Ident(String),
    Invalid(String),
}

fn parse_explicit_target(map: &BTreeMap<String, Value>, key: &str) -> ExplicitTarget {
    let Some(val) = map.get(key) else {
        return ExplicitTarget::Absent;
    };
    match val {
        Value::Ident(s) | Value::Str(s) => ExplicitTarget::Ident(s.clone()),
        Value::PortRef(ep) => match ep.port.as_deref() {
            None => ExplicitTarget::Ident(ep.node_id.clone()),
            Some(port) => ExplicitTarget::Invalid(format!("{}.{port}", ep.node_id)),
        },
        other => ExplicitTarget::Invalid(format!("{other:?}")),
    }
}

#[derive(Debug, Clone)]
struct PolyRecord {
    id: String,
    explicit_id: Option<String>,
    points: Vec<[f64; 2]>,
    closed: bool,
    layer: String,
    style: StrokeStyle,
    stroke_width: f64,
    corner_fillets: Vec<Option<FilletSpec>>,
    valid_closed: bool,
    raw_self_intersect: bool,
    contour: Vec<ContourElem>,
    sampled_boundary: Vec<[f64; 2]>,
    has_fillets: bool,
    provenance: SourceProvenance,
}

impl PolyRecord {
    fn bbox(&self) -> Option<[f64; 4]> {
        let pts = if !self.sampled_boundary.is_empty() {
            &self.sampled_boundary
        } else {
            &self.points
        };
        if pts.is_empty() {
            return None;
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &p in pts {
            min_x = min_x.min(p[0]);
            min_y = min_y.min(p[1]);
            max_x = max_x.max(p[0]);
            max_y = max_y.max(p[1]);
        }
        Some([min_x, min_y, max_x, max_y])
    }

    fn contains_point(&self, p: [f64; 2]) -> bool {
        if !self.valid_closed {
            return false;
        }
        let boundary = if !self.sampled_boundary.is_empty() {
            &self.sampled_boundary
        } else {
            &self.points
        };
        point_in_polygon(p, boundary)
    }

    fn min_boundary_distance(&self, p: [f64; 2]) -> f64 {
        if !self.contour.is_empty() {
            return self
                .contour
                .iter()
                .map(|elem| elem.distance_to(p))
                .fold(f64::INFINITY, f64::min);
        }
        let n = self.points.len();
        let segs = if self.closed { n } else { n.saturating_sub(1) };
        let mut best = f64::INFINITY;
        for i in 0..segs {
            best = best.min(dist_point_to_segment(
                p,
                self.points[i],
                self.points[(i + 1) % n],
            ));
        }
        best
    }
}

#[derive(Debug, Clone)]
struct ArcRecord {
    id: String,
    explicit_id: Option<String>,
    cx: f64,
    cy: f64,
    r: f64,
    start_deg: f64,
    end_deg: f64,
    ccw: bool,
    layer: String,
    style: StrokeStyle,
    provenance: SourceProvenance,
}

#[derive(Debug, Clone)]
struct HoleRecord {
    id: String,
    explicit_id: Option<String>,
    cx: f64,
    cy: f64,
    r: f64,
    min_wall: f64,
    layer: String,
    label: Option<String>,
    target: ExplicitTarget,
    has_centerline: bool,
    provenance: SourceProvenance,
}

#[derive(Debug, Clone)]
struct ProjectionRecord {
    id: String,
    named: bool,
    label: String,
    layer: String,
    placed_x: f64,
    placed_y: f64,
    placed_w: f64,
    placed_h: f64,
    /// Anchor coordinates in CAD Y-up world space.
    anchors_world: BTreeMap<String, [f64; 2]>,
    /// Flattened geometry in CAD Y-up world space: `(points, closed)`.
    polylines_world: Vec<(Vec<[f64; 2]>, bool)>,
    provenance: SourceProvenance,
}

#[derive(Debug, Clone)]
struct CornerFilletGeom {
    t_in: [f64; 2],
    t_out: [f64; 2],
    setback: f64,
    center: [f64; 2],
    radius: f64,
    start_deg: f64,
    end_deg: f64,
    ccw: bool,
}

fn build_poly_contour(poly: &mut PolyRecord, diagnostics: &mut Vec<Diagnostic>) {
    let n = poly.points.len();
    let seg_count = if poly.closed { n } else { n.saturating_sub(1) };
    if seg_count == 0 {
        return;
    }

    let mut computed: Vec<Option<CornerFilletGeom>> = vec![None; n];
    let mut fillet_ok = true;

    for (i, slot) in computed.iter_mut().enumerate().take(n) {
        let Some(spec) = &poly.corner_fillets[i] else {
            continue;
        };
        if !poly.closed && (i == 0 || i + 1 == n) {
            diagnostics.push(make_diag(
                DiagnosticCode::Clearance,
                Severity::Error,
                Some(poly.id.clone()),
                &spec.prov,
                format!(
                    "Cannot apply fillet {} at open endpoint vertex {i} of `{}`.",
                    spec.label_desc, poly.id
                ),
                Some(spec.radius),
                Some(0.0),
                Some(String::from(
                    "Target an interior vertex or set closed=true on the profile.",
                )),
            ));
            fillet_ok = false;
            continue;
        }
        let prev = poly.points[(i + n - 1) % n];
        let curr = poly.points[i];
        let next = poly.points[(i + 1) % n];
        let len_in = dist2d(curr, prev);
        let len_out = dist2d(curr, next);
        let min_adj = len_in.min(len_out);

        if spec.radius <= 0.0 || !spec.radius.is_finite() {
            diagnostics.push(make_diag(
                DiagnosticCode::Clearance,
                Severity::Error,
                Some(poly.id.clone()),
                &spec.prov,
                format!(
                    "Fillet radius {} on `{}` vertex {i} must be strictly positive.",
                    spec.radius, poly.id
                ),
                Some(spec.radius),
                Some(0.0),
                Some(String::from("Specify a positive fillet radius.")),
            ));
            fillet_ok = false;
            continue;
        }

        if spec.radius > 0.5 * min_adj + GEOM_EPS {
            diagnostics.push(make_diag(
                DiagnosticCode::Clearance,
                Severity::Error,
                Some(poly.id.clone()),
                &spec.prov,
                format!(
                    "Fillet radius {:.3} at vertex {i} of `{}` exceeds half of minimum adjacent edge {:.3} (limit {:.3}).",
                    spec.radius,
                    poly.id,
                    min_adj,
                    0.5 * min_adj
                ),
                Some(spec.radius),
                Some(0.5 * min_adj),
                Some(format!(
                    "Reduce fillet radius to <= {:.3} or lengthen adjacent segments.",
                    0.5 * min_adj
                )),
            ));
            fillet_ok = false;
            continue;
        }

        let u_in = [(prev[0] - curr[0]) / len_in, (prev[1] - curr[1]) / len_in];
        let u_out = [(next[0] - curr[0]) / len_out, (next[1] - curr[1]) / len_out];
        let cos_theta = dot2d(u_in, u_out).clamp(-1.0, 1.0);
        let theta = cos_theta.acos();
        if theta < 1e-4 || (PI - theta) < 1e-4 {
            diagnostics.push(make_diag(
                DiagnosticCode::Clearance,
                Severity::Error,
                Some(poly.id.clone()),
                &spec.prov,
                format!(
                    "Cannot fillet collinear or degenerate corner at vertex {i} of `{}`.",
                    poly.id
                ),
                Some(theta.to_degrees()),
                Some(1.0),
                Some(String::from(
                    "Remove redundant collinear vertices before applying a corner fillet.",
                )),
            ));
            fillet_ok = false;
            continue;
        }

        let half_theta = theta * 0.5;
        let setback = spec.radius / half_theta.tan();

        let t_in = [curr[0] + u_in[0] * setback, curr[1] + u_in[1] * setback];
        let t_out = [curr[0] + u_out[0] * setback, curr[1] + u_out[1] * setback];
        let bis_raw = [u_in[0] + u_out[0], u_in[1] + u_out[1]];
        let bis_len = bis_raw[0].hypot(bis_raw[1]);
        if bis_len <= DEDUP_EPS {
            fillet_ok = false;
            continue;
        }
        let bis = [bis_raw[0] / bis_len, bis_raw[1] / bis_len];
        let center_dist = spec.radius / half_theta.sin();
        let center = [
            curr[0] + bis[0] * center_dist,
            curr[1] + bis[1] * center_dist,
        ];

        let v_start = [t_in[0] - center[0], t_in[1] - center[1]];
        let v_end = [t_out[0] - center[0], t_out[1] - center[1]];
        let start_deg = v_start[1].atan2(v_start[0]).to_degrees();
        let end_deg = v_end[1].atan2(v_end[0]).to_degrees();
        let ccw = cross2d(v_start, v_end) > 0.0;

        *slot = Some(CornerFilletGeom {
            t_in,
            t_out,
            setback,
            center,
            radius: spec.radius,
            start_deg,
            end_deg,
            ccw,
        });
    }

    // Verify adjacent corner setbacks do not overlap along any shared edge.
    for edge_idx in 0..seg_count {
        let i0 = edge_idx;
        let i1 = (edge_idx + 1) % n;
        let edge_len = dist2d(poly.points[i0], poly.points[i1]);
        let s0 = computed[i0].as_ref().map_or(0.0, |g| g.setback);
        let s1 = computed[i1].as_ref().map_or(0.0, |g| g.setback);
        if s0 + s1 > edge_len + GEOM_EPS {
            let prov = poly.corner_fillets[i0]
                .as_ref()
                .or(poly.corner_fillets[i1].as_ref())
                .map_or(&poly.provenance, |s| &s.prov);
            diagnostics.push(make_diag(
                DiagnosticCode::Clearance,
                Severity::Error,
                Some(poly.id.clone()),
                prov,
                format!(
                    "Adjacent fillet setbacks ({s0:.3} + {s1:.3}) exceed edge {i0}->{i1} length ({edge_len:.3}) on `{}`.",
                    poly.id
                ),
                Some(s0 + s1),
                Some(edge_len),
                Some(String::from(
                    "Reduce one or both corner fillet radii so setbacks do not overlap.",
                )),
            ));
            fillet_ok = false;
        }
    }

    let any_fillet = fillet_ok && computed.iter().any(Option::is_some);
    poly.has_fillets = any_fillet;
    poly.contour.clear();
    poly.sampled_boundary.clear();

    if !any_fillet {
        for edge_idx in 0..seg_count {
            let a = poly.points[edge_idx];
            let b = poly.points[(edge_idx + 1) % n];
            poly.contour.push(ContourElem::Line(a, b));
        }
        poly.sampled_boundary = poly.points.clone();
        return;
    }

    for edge_idx in 0..seg_count {
        let i0 = edge_idx;
        let i1 = (edge_idx + 1) % n;
        let p_start = computed[i0].as_ref().map_or(poly.points[i0], |g| g.t_out);
        let p_end = computed[i1].as_ref().map_or(poly.points[i1], |g| g.t_in);
        if dist2d(p_start, p_end) > GEOM_EPS {
            poly.contour.push(ContourElem::Line(p_start, p_end));
        }
        if let Some(fil) = &computed[i1] {
            poly.contour.push(ContourElem::Arc {
                center: fil.center,
                radius: fil.radius,
                start_deg: fil.start_deg,
                end_deg: fil.end_deg,
                ccw: fil.ccw,
            });
        }
    }

    let mut sampled = Vec::new();
    for elem in &poly.contour {
        elem.append_sampled_points(&mut sampled, 12);
    }
    if poly.closed
        && sampled.len() >= 2
        && sampled
            .first()
            .zip(sampled.last())
            .is_some_and(|(&a, &b)| dist2d(a, b) <= DEDUP_EPS)
    {
        sampled.pop();
    }
    poly.sampled_boundary = sampled;

    // Post-fillet analytic self-intersection check on the finalized mixed line/arc contour.
    if !poly.raw_self_intersect && contour_has_self_intersection(&poly.contour, poly.closed) {
        diagnostics.push(make_diag(
            DiagnosticCode::Collision,
            Severity::Error,
            Some(poly.id.clone()),
            &poly.provenance,
            format!(
                "Filleted contour `{}` self-intersects across non-adjacent segments or arcs.",
                poly.id
            ),
            None,
            None,
            Some(String::from(
                "Reduce fillet radii or widen narrow notches so filleted arcs do not cross non-adjacent edges.",
            )),
        ));
        poly.valid_closed = false;
    }
}

struct HatchResult {
    segments: Vec<([f64; 2], [f64; 2])>,
    required_segments: usize,
    scanlines_checked: usize,
    estimated_total_scanlines: usize,
    exceeded: bool,
    scanline_exceeded: bool,
}

/// Generates analytically clipped hatch segments in CAD Y-up world coordinates inside
/// `outer_contour` minus circular `holes` and valid composite `cutouts` at exact declared
/// `spacing`, consuming from the shared global `remaining_budget`.
fn generate_hatch_segments(
    outer_contour: &[ContourElem],
    holes: &[([f64; 2], f64)],
    cutouts: &[&CutoutCycle],
    angles_deg: &[f64],
    spacing: f64,
    remaining_budget: &mut usize,
) -> HatchResult {
    if outer_contour.is_empty() || !spacing.is_finite() || spacing <= 0.0 || angles_deg.is_empty() {
        return HatchResult {
            segments: Vec::new(),
            required_segments: 0,
            scanlines_checked: 0,
            estimated_total_scanlines: 0,
            exceeded: false,
            scanline_exceeded: false,
        };
    }

    let mut out = Vec::new();
    let mut required_segments = 0usize;
    let mut exceeded = false;
    let mut scanline_exceeded = false;
    let mut total_scanlines_checked = 0usize;
    let mut estimated_total_scanlines = 0usize;
    let mut hits = Vec::new();
    let mut cut_hits = Vec::new();

    for &angle_deg in angles_deg {
        let rad = angle_deg.to_radians();
        let dir = [rad.cos(), rad.sin()];
        let norm = [-rad.sin(), rad.cos()];

        let (n_min, n_max) = contour_normal_bounds(outer_contour, angle_deg, norm);
        let span = n_max - n_min;
        if !span.is_finite() || span <= GEOM_EPS {
            continue;
        }

        let total_scanlines_f = ((span / spacing) + 0.5).floor();
        let est_total_k = if total_scanlines_f.is_finite() && total_scanlines_f > 0.0 {
            total_scanlines_f.min((usize::MAX / 4) as f64) as usize
        } else {
            0usize
        };
        estimated_total_scanlines = estimated_total_scanlines.saturating_add(est_total_k);

        if scanline_exceeded {
            if exceeded {
                required_segments = required_segments.saturating_add(est_total_k);
            }
            continue;
        }

        let outer_mono = contour_to_monotone(outer_contour, angle_deg, norm);
        let cutout_monos: Vec<(f64, f64, Vec<MonotoneElem>)> = cutouts
            .iter()
            .map(|c| {
                let (c_min, c_max) = contour_normal_bounds(&c.contour, angle_deg, norm);
                let mono = contour_to_monotone(&c.contour, angle_deg, norm);
                (c_min, c_max, mono)
            })
            .collect();

        let mut k = 0usize;
        loop {
            let c = n_min + ((k as f64) + 0.5) * spacing;
            if c >= n_max {
                break;
            }
            if total_scanlines_checked >= MAX_HATCH_SCANLINES_COUNT {
                scanline_exceeded = true;
                if exceeded {
                    required_segments =
                        required_segments.saturating_add(est_total_k.saturating_sub(k));
                }
                break;
            }
            k += 1;
            total_scanlines_checked += 1;

            contour_scanline_hits(&outer_mono, dir, norm, c, &mut hits);
            if hits.len() < 2 {
                continue;
            }

            let mut intervals: Vec<(f64, f64)> = Vec::new();
            let mut idx = 0;
            while idx + 1 < hits.len() {
                let t0 = hits[idx];
                let t1 = hits[idx + 1];
                if t1 - t0 > 1e-4 {
                    intervals.push((t0, t1));
                }
                idx += 2;
            }
            if intervals.is_empty() {
                continue;
            }

            // Subtract circular holes analytically.
            for &(h_center, h_r) in holes {
                let perp = dot2d(h_center, norm) - c;
                if perp.abs() >= h_r {
                    continue;
                }
                let half_chord = (h_r * h_r - perp * perp).max(0.0).sqrt();
                let tc = dot2d(h_center, dir);
                subtract_interval(&mut intervals, tc - half_chord, tc + half_chord, 1e-4);
                if intervals.is_empty() {
                    break;
                }
            }

            // Subtract valid composite cutouts analytically.
            if !intervals.is_empty() {
                for (cut_min, cut_max, cut_mono) in &cutout_monos {
                    if c <= *cut_min || c >= *cut_max {
                        continue;
                    }
                    contour_scanline_hits(cut_mono, dir, norm, c, &mut cut_hits);
                    let mut cidx = 0;
                    while cidx + 1 < cut_hits.len() {
                        let lo = cut_hits[cidx];
                        let hi = cut_hits[cidx + 1];
                        if hi - lo > DEDUP_EPS {
                            subtract_interval(&mut intervals, lo, hi, 1e-4);
                        }
                        cidx += 2;
                    }
                    if intervals.is_empty() {
                        break;
                    }
                }
            }

            for (t0, t1) in intervals {
                required_segments = required_segments.saturating_add(1);
                if *remaining_budget > 0 {
                    let p0 = [norm[0] * c + dir[0] * t0, norm[1] * c + dir[1] * t0];
                    let p1 = [norm[0] * c + dir[0] * t1, norm[1] * c + dir[1] * t1];
                    out.push((p0, p1));
                    *remaining_budget -= 1;
                } else {
                    exceeded = true;
                }
            }
        }
    }

    HatchResult {
        segments: out,
        required_segments,
        scanlines_checked: total_scanlines_checked,
        estimated_total_scanlines,
        exceeded,
        scanline_exceeded,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DimLabelPrefix {
    None,
    Radius,
    Diameter,
}

/// Attempts to parse a pure numeric / prefixed CAD dimension label (e.g. `"100.0"`, `"R6.0"`,
/// `"Ø12.0"`, `"100 mm"`, `"10 cm"`, `"3.94 in"`). Returns `(prefix, value_in_declared_units,
/// rounding_tol)` when the entire label is a numeric measurement, or `None` for descriptive labels.
fn parse_numeric_dim_label(raw: &str, units: &str) -> Option<(DimLabelPrefix, f64, f64)> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }

    let (prefix, rest) = if let Some(after) = s
        .strip_prefix('Ø')
        .or_else(|| s.strip_prefix('ø'))
        .or_else(|| s.strip_prefix('\u{2300}'))
        .or_else(|| s.strip_prefix('\u{2205}'))
    {
        (DimLabelPrefix::Diameter, after.trim_start())
    } else if s.len() >= 3 && s.is_char_boundary(3) && s[..3].eq_ignore_ascii_case("dia") {
        (DimLabelPrefix::Diameter, s[3..].trim_start())
    } else if let Some(after) = s.strip_prefix('R').or_else(|| s.strip_prefix('r')) {
        let trimmed = after.trim_start();
        if trimmed.starts_with(|c: char| c.is_ascii_digit() || c == '.' || c == '-') {
            (DimLabelPrefix::Radius, trimmed)
        } else {
            return None;
        }
    } else if let Some(after) = s.strip_prefix('D').or_else(|| s.strip_prefix('d')) {
        let trimmed = after.trim_start();
        if trimmed.starts_with(|c: char| c.is_ascii_digit() || c == '.' || c == '-') {
            (DimLabelPrefix::Diameter, trimmed)
        } else {
            return None;
        }
    } else {
        (DimLabelPrefix::None, s)
    };

    // Strip optional trailing unit suffix (case-insensitive, longest suffix first).
    let rest_trimmed = rest.trim_end();
    const UNIT_SUFFIXES: &[(&str, &str)] = &[
        ("mm", "mm"),
        ("cm", "cm"),
        ("in", "in"),
        ("ft", "ft"),
        ("pt", "pt"),
        ("px", "px"),
        ("\"", "in"),
        ("m", "m"),
    ];
    let mut num_part = rest_trimmed;
    let mut parsed_unit: Option<&str> = None;
    for &(suf, canonical) in UNIT_SUFFIXES {
        if rest_trimmed.len() >= suf.len() {
            let split_at = rest_trimmed.len() - suf.len();
            if rest_trimmed.is_char_boundary(split_at)
                && rest_trimmed[split_at..].eq_ignore_ascii_case(suf)
            {
                let before = rest_trimmed[..split_at].trim_end();
                if before.ends_with(|c: char| c.is_ascii_digit() || c == '.') {
                    num_part = before;
                    parsed_unit = Some(canonical);
                    break;
                }
            }
        }
    }

    if num_part.is_empty()
        || !num_part
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'.' || b == b'-' || b == b'+')
    {
        return None;
    }

    let raw_val: f64 = num_part.parse().ok()?;
    if !raw_val.is_finite() {
        return None;
    }

    let scale_factor = if let Some(lbl_u) = parsed_unit {
        let from_mm = mm_per_unit(lbl_u)?;
        let to_mm = mm_per_unit(units)?;
        from_mm / to_mm
    } else {
        1.0
    };
    let val = raw_val * scale_factor;
    if !val.is_finite() {
        return None;
    }
    let decimals = num_part
        .split_once('.')
        .map_or(0usize, |(_, frac)| frac.len().min(6));
    let rounding_tol = (0.5 * 10.0_f64.powi(-(decimals as i32)) + 1e-4) * scale_factor;
    Some((prefix, val, rounding_tol))
}

fn quant_coord(v: f64) -> i64 {
    (v * 1000.0).round() as i64
}

fn quant_pt(pt: [f64; 2]) -> (i64, i64) {
    (quant_coord(pt[0]), quant_coord(pt[1]))
}

type LinearDimKey = (u8, (i64, i64), (i64, i64));

fn safe_midpoint(a: f64, b: f64) -> f64 {
    let diff = b - a;
    if diff.is_finite() {
        a + diff * 0.5
    } else {
        a * 0.5 + b * 0.5
    }
}

fn validate_sidecar_meta(meta: &ScultaMeta, cad_units: &str) -> Result<(), String> {
    if !meta.format.eq_ignore_ascii_case("svg") {
        return Err(format!(
            "unsupported sidecar format `{}` (expected \"svg\")",
            meta.format
        ));
    }
    let Some(meta_mm) = mm_per_unit(&meta.units) else {
        return Err(format!(
            "unsupported sidecar units `{}` (expected mm, cm, m, in, ft, pt, or px)",
            meta.units
        ));
    };
    let cad_mm = mm_per_unit(cad_units).unwrap_or(1.0);
    if let Some(bounds) = &meta.bounds {
        if !bounds.width.is_finite()
            || !bounds.height.is_finite()
            || bounds.width < GEOM_EPS
            || bounds.height < GEOM_EPS
        {
            return Err(format!(
                "sidecar bounds width/height must be finite and >= {GEOM_EPS} (got {}x{})",
                bounds.width, bounds.height
            ));
        }
        let unit_conv = meta_mm / cad_mm;
        let conv_w = bounds.width * unit_conv;
        let conv_h = bounds.height * unit_conv;
        if !conv_w.is_finite()
            || !conv_h.is_finite()
            || conv_w < GEOM_EPS
            || conv_h < GEOM_EPS
            || conv_w > MAX_WORLD_COORD
            || conv_h > MAX_WORLD_COORD
        {
            return Err(format!(
                "sidecar bounds ({}x{} {}) fall outside safe world coordinate range",
                bounds.width, bounds.height, meta.units
            ));
        }
    }
    if !meta.semantic_anchors.is_empty() && meta.bounds.is_none() && meta.units != "px" {
        return Err(format!(
            "sidecar declares semantic_anchors in physical units `{}` without `bounds`; cannot align anchors onto unitless SVG viewBox",
            meta.units
        ));
    }
    for (name, anchor) in &meta.semantic_anchors {
        if matches!(
            name.as_str(),
            "north" | "south" | "east" | "west" | "center"
        ) {
            return Err(format!(
                "sidecar semantic_anchor `{name}` collides with reserved projection port name"
            ));
        }
        if anchor.bbox.iter().any(|v| !v.is_finite()) {
            return Err(format!("non-finite bbox in sidecar anchor `{name}`"));
        }
        if anchor.bbox[0] > anchor.bbox[2] || anchor.bbox[1] > anchor.bbox[3] {
            return Err(format!(
                "inverted bbox [{}, {}, {}, {}] in sidecar anchor `{name}`",
                anchor.bbox[0], anchor.bbox[1], anchor.bbox[2], anchor.bbox[3]
            ));
        }
        if let Some(c) = anchor.center
            && (!c[0].is_finite() || !c[1].is_finite())
        {
            return Err(format!("non-finite center in sidecar anchor `{name}`"));
        }
        for (pname, pt) in &anchor.ports {
            if !pt[0].is_finite()
                || !pt[1].is_finite()
                || pt[0].abs() > MAX_WORLD_COORD
                || pt[1].abs() > MAX_WORLD_COORD
            {
                return Err(format!(
                    "port `{pname}` in sidecar anchor `{name}` is non-finite or exceeds safe coordinate bounds"
                ));
            }
        }
    }
    Ok(())
}

struct CachedSvgAsset {
    parsed: sculta_scene2d::FlattenedSvgProjection,
    sidecar: Option<ScultaMeta>,
}

#[derive(Default)]
struct ProjectionImportContext {
    cache: BTreeMap<String, Result<CachedSvgAsset, String>>,
    import_count: usize,
    total_polylines: usize,
    total_points: usize,
}

#[expect(
    clippy::too_many_arguments,
    reason = "projection loader maps SVG geometry and optional sidecar anchors into CAD world units"
)]
fn load_projection(
    id: String,
    named: bool,
    label: String,
    path: &str,
    layer: String,
    x: f64,
    y: f64,
    explicit_w: Option<f64>,
    explicit_h: Option<f64>,
    explicit_scale: Option<f64>,
    cad_units: &str,
    assets: &dyn AssetStore,
    ctx: &mut ProjectionImportContext,
    prov: &SourceProvenance,
    diagnostics: &mut Vec<Diagnostic>,
) -> ProjectionRecord {
    let fallback_placeholder = |diagnostics: &mut Vec<Diagnostic>,
                                msg: String|
     -> ProjectionRecord {
        diagnostics.push(make_diag(
            DiagnosticCode::AssetIntegrity,
            Severity::Error,
            Some(id.clone()),
            prov,
            msg,
            None,
            None,
            Some(String::from(
                "Ensure the import_proj path is a valid relative SVG inside the sandboxed asset root and any paired .sculta-meta.json sidecar is valid.",
            )),
        ));
        let mut anchors = BTreeMap::new();
        anchors.insert(String::from("north"), [x + 5.0, y + 10.0]);
        anchors.insert(String::from("south"), [x + 5.0, y]);
        anchors.insert(String::from("east"), [x + 10.0, y + 5.0]);
        anchors.insert(String::from("west"), [x, y + 5.0]);
        anchors.insert(String::from("center"), [x + 5.0, y + 5.0]);
        ProjectionRecord {
            id: id.clone(),
            named,
            label: label.clone(),
            layer: layer.clone(),
            placed_x: x,
            placed_y: y,
            placed_w: 10.0,
            placed_h: 10.0,
            anchors_world: anchors,
            polylines_world: Vec::new(),
            provenance: prov.clone(),
        }
    };

    ctx.import_count += 1;
    if ctx.import_count > MAX_IMPORTS_PER_PROGRAM {
        return fallback_placeholder(
            diagnostics,
            format!(
                "Program exceeds maximum import_proj count ({MAX_IMPORTS_PER_PROGRAM}) at `{path}`."
            ),
        );
    }

    let norm_path = match sculta_core::host::normalize_rel_path(path) {
        Ok(p) => p,
        Err(err) => {
            return fallback_placeholder(
                diagnostics,
                format!("Failed to load import_proj asset `{path}`: {err}."),
            );
        }
    };
    if !ctx.cache.contains_key(&norm_path) {
        let loaded = (|| -> Result<CachedSvgAsset, String> {
            let bytes = assets
                .read_bytes(&norm_path)
                .map_err(|err| format!("Failed to load import_proj asset `{norm_path}`: {err}."))?;
            let parsed = sculta_scene2d::flatten_svg_projection(&bytes)
                .map_err(|err| format!("Failed to parse SVG asset `{norm_path}`: {err}."))?;
            if parsed.polylines.is_empty() {
                return Err(format!(
                    "SVG asset `{norm_path}` produced zero visible vector geometry."
                ));
            }
            let sidecar = match assets.read_sidecar_json(&norm_path) {
                Ok(None) => None,
                Ok(Some(json_str)) => {
                    if json_str.len() > MAX_SIDECAR_BYTES {
                        return Err(format!(
                            "Sidecar `{norm_path}.sculta-meta.json` exceeds maximum byte cap ({MAX_SIDECAR_BYTES} bytes)."
                        ));
                    }
                    let meta = ScultaMeta::from_json_str(&json_str).map_err(|err| {
                        format!("Corrupt or invalid sidecar `{norm_path}.sculta-meta.json`: {err}.")
                    })?;
                    validate_sidecar_meta(&meta, cad_units).map_err(|reason| {
                        format!("Invalid sidecar `{norm_path}.sculta-meta.json`: {reason}.")
                    })?;
                    Some(meta)
                }
                Err(err) => {
                    return Err(format!(
                        "Failed to read sidecar `{norm_path}.sculta-meta.json`: {err}."
                    ));
                }
            };
            Ok(CachedSvgAsset { parsed, sidecar })
        })();
        ctx.cache.insert(norm_path.clone(), loaded);
    }

    let cached = match ctx.cache.get(&norm_path) {
        Some(Ok(asset)) => asset,
        Some(Err(msg)) => {
            return fallback_placeholder(diagnostics, msg.clone());
        }
        None => unreachable!("cache entry inserted above"),
    };

    let parsed = &cached.parsed;
    let sidecar_opt = cached.sidecar.as_ref();
    let cad_mm = mm_per_unit(cad_units).unwrap_or(1.0);

    // Determine placed world width/height in CAD authoring units.
    let (placed_w, placed_h) = match (explicit_w, explicit_h, explicit_scale) {
        (Some(w), Some(h), _) => (w, h),
        (Some(w), None, _) => (w, w * (parsed.view_height / parsed.view_width)),
        (None, Some(h), _) => (h * (parsed.view_width / parsed.view_height), h),
        (None, None, Some(s)) => (parsed.view_width * s, parsed.view_height * s),
        (None, None, None) => {
            if let Some(meta) = sidecar_opt
                && let Some(bounds) = &meta.bounds
            {
                let meta_mm = mm_per_unit(&meta.units).unwrap_or(1.0);
                let unit_conv = meta_mm / cad_mm;
                (bounds.width * unit_conv, bounds.height * unit_conv)
            } else if let Some([w_mm, h_mm]) = parsed.physical_size_mm {
                (w_mm / cad_mm, h_mm / cad_mm)
            } else {
                (parsed.view_width, parsed.view_height)
            }
        }
    };

    if !placed_w.is_finite()
        || !placed_h.is_finite()
        || placed_w < GEOM_EPS
        || placed_h < GEOM_EPS
        || placed_w > MAX_WORLD_COORD
        || placed_h > MAX_WORLD_COORD
        || !(x + placed_w).is_finite()
        || !(y + placed_h).is_finite()
        || (x + placed_w).abs() > MAX_WORLD_COORD
        || (y + placed_h).abs() > MAX_WORLD_COORD
    {
        return fallback_placeholder(
            diagnostics,
            format!(
                "Derived placement size ({placed_w}x{placed_h}) for `{norm_path}` is invalid or exceeds safe coordinate bounds."
            ),
        );
    }

    let mut derived_anchors: Vec<(String, [f64; 2])> = Vec::new();
    let mut pending_anchor_warnings: Vec<Diagnostic> = Vec::new();
    if let Some(meta) = sidecar_opt {
        let (meta_w, meta_h) = meta
            .bounds
            .as_ref()
            .map_or((parsed.view_width, parsed.view_height), |b| {
                (b.width, b.height)
            });
        let oob_tol = 1e-3 * meta_w.max(meta_h).max(1.0);
        for (anchor_name, anchor) in &meta.semantic_anchors {
            let pt_meta = anchor.center.unwrap_or([
                safe_midpoint(anchor.bbox[0], anchor.bbox[2]),
                safe_midpoint(anchor.bbox[1], anchor.bbox[3]),
            ]);
            let u = pt_meta[0] / meta_w;
            let v = pt_meta[1] / meta_h;
            let mapped = [x + u * placed_w, y + (1.0 - v) * placed_h];
            if !pt_meta[0].is_finite()
                || !pt_meta[1].is_finite()
                || !u.is_finite()
                || !v.is_finite()
                || !mapped[0].is_finite()
                || !mapped[1].is_finite()
                || mapped[0].abs() > MAX_WORLD_COORD
                || mapped[1].abs() > MAX_WORLD_COORD
            {
                return fallback_placeholder(
                    diagnostics,
                    format!(
                        "Sidecar anchor `{anchor_name}` in `{norm_path}.sculta-meta.json` maps to non-finite or out-of-range world coordinate ([{}, {}]).",
                        mapped[0], mapped[1]
                    ),
                );
            }
            if pt_meta[0] < -oob_tol
                || pt_meta[0] > meta_w + oob_tol
                || pt_meta[1] < -oob_tol
                || pt_meta[1] > meta_h + oob_tol
            {
                pending_anchor_warnings.push(make_diag(
                    DiagnosticCode::DataInkHygiene,
                    Severity::Warning,
                    Some(format!("{id}.{anchor_name}")),
                    prov,
                    format!(
                        "Sidecar anchor `{anchor_name}` center [{:.2}, {:.2}] lies outside declared bounds [0..{meta_w:.2}] × [0..{meta_h:.2}].",
                        pt_meta[0], pt_meta[1]
                    ),
                    None,
                    None,
                    Some(String::from(
                        "Ensure sidecar semantic_anchor coordinates fall within the declared sidecar bounds.",
                    )),
                ));
            }
            derived_anchors.push((anchor_name.clone(), mapped));
        }
    }

    let poly_count = parsed.polylines.len();
    let point_count: usize = parsed.polylines.iter().map(|p| p.points.len()).sum();
    let next_polylines = ctx.total_polylines.saturating_add(poly_count);
    if next_polylines > MAX_AGGREGATE_IMPORT_POLYLINES {
        return fallback_placeholder(
            diagnostics,
            format!(
                "Aggregate import_proj polyline count ({next_polylines}) exceeds program budget ({MAX_AGGREGATE_IMPORT_POLYLINES})."
            ),
        );
    }
    let next_points = ctx.total_points.saturating_add(point_count);
    if next_points > MAX_AGGREGATE_IMPORT_POINTS {
        return fallback_placeholder(
            diagnostics,
            format!(
                "Aggregate import_proj vertex count ({next_points}) exceeds program budget ({MAX_AGGREGATE_IMPORT_POINTS})."
            ),
        );
    }
    ctx.total_polylines = next_polylines;
    ctx.total_points = next_points;

    let sx = placed_w / parsed.view_width;
    let sy = placed_h / parsed.view_height;

    let polylines_world: Vec<(Vec<[f64; 2]>, bool)> = parsed
        .polylines
        .iter()
        .map(|poly| {
            let mapped = poly
                .points
                .iter()
                .map(|&[px, py]| [x + px * sx, y + (parsed.view_height - py) * sy])
                .collect();
            (mapped, poly.closed)
        })
        .collect();

    let mut anchors_world = BTreeMap::new();
    anchors_world.insert(String::from("north"), [x + placed_w * 0.5, y + placed_h]);
    anchors_world.insert(String::from("south"), [x + placed_w * 0.5, y]);
    anchors_world.insert(String::from("east"), [x + placed_w, y + placed_h * 0.5]);
    anchors_world.insert(String::from("west"), [x, y + placed_h * 0.5]);
    anchors_world.insert(
        String::from("center"),
        [x + placed_w * 0.5, y + placed_h * 0.5],
    );

    diagnostics.extend(pending_anchor_warnings);
    for (anchor_name, mapped) in derived_anchors {
        anchors_world.insert(anchor_name, mapped);
    }

    ProjectionRecord {
        id,
        named,
        label,
        layer,
        placed_x: x,
        placed_y: y,
        placed_w,
        placed_h,
        anchors_world,
        polylines_world,
        provenance: prov.clone(),
    }
}

#[derive(Debug, Clone, Copy)]
struct CircleTarget {
    center: [f64; 2],
    radius: f64,
    sweep: Option<(f64, f64, bool)>,
}

struct CadRegistry<'a> {
    polys: &'a [PolyRecord],
    poly_by_id: &'a BTreeMap<String, usize>,
    arcs: &'a [ArcRecord],
    arc_by_id: &'a BTreeMap<String, usize>,
    holes: &'a [HoleRecord],
    hole_by_id: &'a BTreeMap<String, usize>,
    projections: &'a [ProjectionRecord],
    proj_by_id: &'a BTreeMap<String, usize>,
}

impl CadRegistry<'_> {
    fn resolve_point_or_endpoint(&self, val: &Value) -> Result<[f64; 2], String> {
        match val {
            Value::List(_) => {
                parse_point_val(val).ok_or_else(|| String::from("invalid [x, y] coordinate pair"))
            }
            Value::Ident(id) | Value::Str(id) => self.resolve_ident_center(id),
            Value::PortRef(ep) => self.resolve_port_ref(ep),
            _ => Err(String::from("unsupported endpoint value")),
        }
    }

    fn resolve_ident_center(&self, id: &str) -> Result<[f64; 2], String> {
        if let Some(&idx) = self.hole_by_id.get(id) {
            let h = &self.holes[idx];
            return Ok([h.cx, h.cy]);
        }
        if let Some(&idx) = self.arc_by_id.get(id) {
            let a = &self.arcs[idx];
            return Ok([a.cx, a.cy]);
        }
        if let Some(&idx) = self.proj_by_id.get(id) {
            let p = &self.projections[idx];
            return Ok([p.placed_x + p.placed_w * 0.5, p.placed_y + p.placed_h * 0.5]);
        }
        if let Some(&idx) = self.poly_by_id.get(id)
            && let Some(bb) = self.polys[idx].bbox()
        {
            return Ok([(bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5]);
        }
        Err(format!("unknown CAD target `{id}`"))
    }

    fn resolve_port_ref(&self, ep: &Endpoint) -> Result<[f64; 2], String> {
        let Some(port) = ep.port.as_deref() else {
            return self.resolve_ident_center(&ep.node_id);
        };
        if let Some(&idx) = self.proj_by_id.get(&ep.node_id) {
            let p = &self.projections[idx];
            return p.anchors_world.get(port).copied().ok_or_else(|| {
                format!(
                    "projection `{}` has no semantic anchor or port `{port}`",
                    ep.node_id
                )
            });
        }
        if let Some(&idx) = self.hole_by_id.get(&ep.node_id) {
            let h = &self.holes[idx];
            return match port {
                "center" => Ok([h.cx, h.cy]),
                "north" => Ok([h.cx, h.cy + h.r]),
                "south" => Ok([h.cx, h.cy - h.r]),
                "east" => Ok([h.cx + h.r, h.cy]),
                "west" => Ok([h.cx - h.r, h.cy]),
                _ => Err(format!("hole `{}` has no port `{port}`", ep.node_id)),
            };
        }
        if let Some(&idx) = self.arc_by_id.get(&ep.node_id) {
            let a = &self.arcs[idx];
            return match port {
                "center" => Ok([a.cx, a.cy]),
                "north" => Ok([a.cx, a.cy + a.r]),
                "south" => Ok([a.cx, a.cy - a.r]),
                "east" => Ok([a.cx + a.r, a.cy]),
                "west" => Ok([a.cx - a.r, a.cy]),
                _ => Err(format!("arc `{}` has no port `{port}`", ep.node_id)),
            };
        }
        if let Some(&idx) = self.poly_by_id.get(&ep.node_id)
            && let Some(bb) = self.polys[idx].bbox()
        {
            return match port {
                "center" => Ok([(bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5]),
                "north" => Ok([(bb[0] + bb[2]) * 0.5, bb[3]]),
                "south" => Ok([(bb[0] + bb[2]) * 0.5, bb[1]]),
                "east" => Ok([bb[2], (bb[1] + bb[3]) * 0.5]),
                "west" => Ok([bb[0], (bb[1] + bb[3]) * 0.5]),
                _ => Err(format!("poly `{}` has no port `{port}`", ep.node_id)),
            };
        }
        Err(format!("unknown endpoint `{}.{port}`", ep.node_id))
    }

    fn resolve_circle_target(&self, target_id: &str) -> Option<CircleTarget> {
        if let Some(&idx) = self.hole_by_id.get(target_id) {
            let h = &self.holes[idx];
            return Some(CircleTarget {
                center: [h.cx, h.cy],
                radius: h.r,
                sweep: None,
            });
        }
        if let Some(&idx) = self.arc_by_id.get(target_id) {
            let a = &self.arcs[idx];
            return Some(CircleTarget {
                center: [a.cx, a.cy],
                radius: a.r,
                sweep: Some((a.start_deg, a.end_deg, a.ccw)),
            });
        }
        None
    }
}

fn build_cad_frame(
    diagram: &ResolvedDiagram,
    world_bounds: &WorldBounds,
    tokens: ThemeTokens,
) -> CadFrame {
    let unit_scale = effective_unit_scale(&diagram.units, diagram.scale.as_deref());

    if let Some(sheet_name) = diagram.sheet.as_deref()
        && let Some((sheet_w_mm, sheet_h_mm)) = sheet_size_mm(sheet_name)
    {
        let scene_w = diagram
            .canvas_w
            .map_or(sheet_w_mm * PX_PER_MM, |w| w * unit_scale);
        let scene_h = diagram
            .canvas_h
            .map_or(sheet_h_mm * PX_PER_MM, |h| h * unit_scale);
        let canvas_pad = diagram
            .canvas_pad
            .map_or(PAPER_MARGIN_MM * PX_PER_MM, |p| p * unit_scale);
        let origin_x = (SHEET_WORKING_ORIGIN_MM * PX_PER_MM) / unit_scale;
        let origin_y = (SHEET_WORKING_ORIGIN_MM * PX_PER_MM) / unit_scale;
        return CadFrame {
            unit_scale,
            origin_x,
            origin_y,
            scene_w,
            scene_h,
            canvas_pad,
        };
    }

    let canvas_pad = diagram
        .canvas_pad
        .map_or(tokens.canvas_pad, |p| p * unit_scale);
    let extra_px = 20.0;
    let margin_world = (canvas_pad + extra_px) / unit_scale;

    let (min_wx, min_wy, max_wx, max_wy) = if world_bounds.has_any {
        (
            world_bounds.min_x,
            world_bounds.min_y,
            world_bounds.max_x,
            world_bounds.max_y,
        )
    } else {
        (0.0, 0.0, 100.0 / unit_scale, 60.0 / unit_scale)
    };

    let auto_w = ((max_wx - min_wx) + 2.0 * margin_world) * unit_scale;
    let auto_h = ((max_wy - min_wy) + 2.0 * margin_world) * unit_scale;
    let min_canvas_w = 2.0 * canvas_pad + 120.0;
    let min_canvas_h = 2.0 * canvas_pad + 80.0;

    let (scene_w, origin_x) = match diagram.canvas_w {
        Some(w) => (w * unit_scale, margin_world),
        None => (auto_w.max(min_canvas_w), margin_world - min_wx),
    };
    let (scene_h, origin_y) = match diagram.canvas_h {
        Some(h) => (h * unit_scale, margin_world),
        None => (auto_h.max(min_canvas_h), margin_world - min_wy),
    };

    CadFrame {
        unit_scale,
        origin_x,
        origin_y,
        scene_w,
        scene_h,
        canvas_pad,
    }
}

struct WorldLine {
    id: String,
    layer: String,
    p0: [f64; 2],
    p1: [f64; 2],
    stroke: [u8; 3],
    stroke_width: f64,
    style: StrokeStyle,
    prov: SourceProvenance,
}

struct WorldDim {
    id: String,
    layer: String,
    kind: DimensionKind,
    p0: [f64; 2],
    p1: [f64; 2],
    world_offset: f64,
    label: String,
    prov: SourceProvenance,
}

#[expect(
    clippy::too_many_arguments,
    reason = "lowering pass converts all resolved CAD world primitives into a Y-down render frame"
)]
fn lower_cad_scene(
    frame: CadFrame,
    tokens: ThemeTokens,
    fonts: &FontRegistry,
    projections: &[ProjectionRecord],
    hatch_lines: &[WorldLine],
    polys: &[PolyRecord],
    arcs: &[ArcRecord],
    holes: &[HoleRecord],
    centerline_lines: &[WorldLine],
    world_dims: &[WorldDim],
    callout_nodes: &[&ResolvedNode],
) -> Result<(Vec<SceneNode>, Vec<SceneGraphic>), CompileError> {
    let mut scene_nodes: Vec<SceneNode> = Vec::new();
    let mut graphics: Vec<SceneGraphic> = Vec::new();

    // 7a. Projections -> flattened polylines + named `NodeKind::Projection` nodes.
    for (p_idx, proj) in projections.iter().enumerate() {
        for (s_idx, (pts_w, closed)) in proj.polylines_world.iter().enumerate() {
            if pts_w.len() == 2 && !*closed {
                graphics.push(SceneGraphic::Line {
                    id: format!("g_proj_{p_idx:03}_{s_idx:04}"),
                    layer: proj.layer.clone(),
                    p0: frame.to_render(pts_w[0]),
                    p1: frame.to_render(pts_w[1]),
                    stroke: tokens.primary_ink,
                    stroke_width: (tokens.stroke_width * 0.85).max(1.0),
                    style: StrokeStyle::Solid,
                    provenance: proj.provenance.clone(),
                });
            } else if pts_w.len() >= 2 {
                graphics.push(SceneGraphic::Polyline {
                    id: format!("g_proj_{p_idx:03}_{s_idx:04}"),
                    layer: proj.layer.clone(),
                    points: pts_w.iter().map(|&pt| frame.to_render(pt)).collect(),
                    closed: *closed,
                    stroke: tokens.primary_ink,
                    fill: None,
                    stroke_width: (tokens.stroke_width * 0.85).max(1.0),
                    style: StrokeStyle::Solid,
                    provenance: proj.provenance.clone(),
                });
            }
        }

        if proj.named {
            let bl_r = frame.to_render([proj.placed_x, proj.placed_y]);
            let tr_r =
                frame.to_render([proj.placed_x + proj.placed_w, proj.placed_y + proj.placed_h]);
            let rect = Rect2D::new(
                bl_r[0].min(tr_r[0]),
                bl_r[1].min(tr_r[1]),
                bl_r[0].max(tr_r[0]),
                bl_r[1].max(tr_r[1]),
            );
            let ports: BTreeMap<String, [f64; 2]> = proj
                .anchors_world
                .iter()
                .map(|(k, &v)| (k.clone(), frame.to_render(v)))
                .collect();
            scene_nodes.push(SceneNode {
                presentation: Default::default(),
                id: proj.id.clone(),
                kind: NodeKind::Projection,
                label: proj.label.clone(),
                sublabel: None,
                rect,
                parent_id: None,
                z_order: 10,
                fill: NodeKind::Projection.default_fill(tokens),
                stroke: NodeKind::Projection.default_stroke(tokens),
                text_color: tokens.primary_ink,
                font_size: tokens.label_pt,
                radius: NodeKind::Projection.default_radius(tokens),
                dashed: false,
                ports,
                provenance: proj.provenance.clone(),
            });
        }
    }

    // 7b. Hatch lines (behind outline).
    for h in hatch_lines {
        graphics.push(SceneGraphic::Line {
            id: h.id.clone(),
            layer: h.layer.clone(),
            p0: frame.to_render(h.p0),
            p1: frame.to_render(h.p1),
            stroke: h.stroke,
            stroke_width: h.stroke_width,
            style: h.style,
            provenance: h.prov.clone(),
        });
    }

    // 7c. Polygons (unfilleted -> Polyline; filleted -> trimmed Line + circular Arc segments).
    for (p_idx, poly) in polys.iter().enumerate() {
        if !poly.has_fillets {
            if poly.points.len() >= 2 {
                graphics.push(SceneGraphic::Polyline {
                    id: format!("g_poly_{p_idx:03}_{}", poly.id),
                    layer: poly.layer.clone(),
                    points: poly.points.iter().map(|&pt| frame.to_render(pt)).collect(),
                    closed: poly.closed,
                    stroke: tokens.primary_ink,
                    fill: None,
                    stroke_width: poly.stroke_width,
                    style: poly.style,
                    provenance: poly.provenance.clone(),
                });
            }
        } else {
            for (c_idx, elem) in poly.contour.iter().enumerate() {
                match *elem {
                    ContourElem::Line(a, b) => {
                        graphics.push(SceneGraphic::Line {
                            id: format!("g_poly_{p_idx:03}_{}_seg_{c_idx:03}", poly.id),
                            layer: poly.layer.clone(),
                            p0: frame.to_render(a),
                            p1: frame.to_render(b),
                            stroke: tokens.primary_ink,
                            stroke_width: poly.stroke_width,
                            style: poly.style,
                            provenance: poly.provenance.clone(),
                        });
                    }
                    ContourElem::Arc {
                        center,
                        radius,
                        start_deg,
                        end_deg,
                        ccw,
                    } => {
                        graphics.push(SceneGraphic::Arc {
                            id: format!("g_poly_{p_idx:03}_{}_arc_{c_idx:03}", poly.id),
                            layer: poly.layer.clone(),
                            center: frame.to_render(center),
                            radius: frame.scale_len(radius),
                            // Y-up -> Y-down flips angle sign while preserving visual CCW/CW sweep
                            // so both SVG and `dxf.rs::render_arc_to_dxf_angles` round-trip exactly.
                            start_deg: -start_deg,
                            end_deg: -end_deg,
                            ccw,
                            stroke: tokens.primary_ink,
                            stroke_width: poly.stroke_width,
                            style: poly.style,
                            provenance: poly.provenance.clone(),
                        });
                    }
                }
            }
        }
    }

    // 7d. Standalone arcs.
    for (a_idx, arc) in arcs.iter().enumerate() {
        graphics.push(SceneGraphic::Arc {
            id: format!("g_arc_{a_idx:03}_{}", arc.id),
            layer: arc.layer.clone(),
            center: frame.to_render([arc.cx, arc.cy]),
            radius: frame.scale_len(arc.r),
            start_deg: -arc.start_deg,
            end_deg: -arc.end_deg,
            ccw: arc.ccw,
            stroke: tokens.primary_ink,
            stroke_width: tokens.stroke_width,
            style: arc.style,
            provenance: arc.provenance.clone(),
        });
    }

    // 7e. Holes.
    for (h_idx, hole) in holes.iter().enumerate() {
        let center_r = frame.to_render([hole.cx, hole.cy]);
        let r_px = frame.scale_len(hole.r);
        graphics.push(SceneGraphic::Circle {
            id: format!("g_hole_{h_idx:03}_{}", hole.id),
            layer: hole.layer.clone(),
            center: center_r,
            radius: r_px,
            stroke: tokens.primary_ink,
            fill: None,
            stroke_width: tokens.stroke_width,
            style: StrokeStyle::Solid,
            provenance: hole.provenance.clone(),
        });
        if let Some(lbl) = &hole.label {
            graphics.push(SceneGraphic::Text {
                id: format!("g_hole_lbl_{h_idx:03}_{}", hole.id),
                layer: String::from("ANNOTATIONS"),
                pos: [center_r[0], center_r[1] - r_px - 4.0],
                text: lbl.clone(),
                font_size: tokens.mono_pt,
                color: tokens.primary_ink,
                anchor: TextAnchor::Middle,
                rotation_deg: 0.0,
                monospace: true,
                provenance: hole.provenance.clone(),
            });
        }
    }

    // 7f. Centerlines.
    for cl in centerline_lines {
        graphics.push(SceneGraphic::Line {
            id: cl.id.clone(),
            layer: cl.layer.clone(),
            p0: frame.to_render(cl.p0),
            p1: frame.to_render(cl.p1),
            stroke: cl.stroke,
            stroke_width: cl.stroke_width,
            style: cl.style,
            provenance: cl.prov.clone(),
        });
    }

    // 7g. Dimensions (`Linear` negates offset to match Y-up left-normal vs Y-down `render.rs`).
    let dim_ink_measurer = if world_dims.is_empty() {
        None
    } else {
        Some(sculta_scene2d::FontInkMeasurer::new(fonts)?)
    };
    for dim in world_dims {
        let render_offset = match dim.kind {
            DimensionKind::Linear => -frame.scale_len(dim.world_offset),
            DimensionKind::Radial | DimensionKind::Diameter => {
                frame.scale_len(dim.world_offset.abs())
            }
        };
        let label_ink = dim_ink_measurer
            .as_ref()
            .map(|m| m.measure_dimension_ink(&dim.label, tokens.mono_pt))
            .unwrap_or_default();
        graphics.push(SceneGraphic::Dimension {
            label_ink,
            id: dim.id.clone(),
            layer: dim.layer.clone(),
            kind: dim.kind,
            p0: frame.to_render(dim.p0),
            p1: frame.to_render(dim.p1),
            offset: render_offset,
            label: dim.label.clone(),
            stroke: tokens.edge_stroke,
            text_color: tokens.primary_ink,
            font_size: tokens.mono_pt,
            stroke_width: (tokens.stroke_width * 0.8).max(1.0),
            provenance: dim.prov.clone(),
        });
    }

    // 7h. Optional `callout(...)` nodes (placed cleanly inside the top-right safe area).
    if !callout_nodes.is_empty() {
        let mut measurer = TextMeasurer::new(fonts)?;
        let mut cursor_y = frame.canvas_pad + 8.0;
        for cnode in callout_nodes {
            let font_size = cnode.font_size.unwrap_or(tokens.label_pt);
            let pad_x = cnode.pad.unwrap_or(tokens.pad_x);
            let pad_y = cnode.pad.unwrap_or(tokens.pad_y);
            let metrics = measurer.measure_text(&cnode.label, font_size as f32, true, false, None);
            let (sub_w, sub_h) = match cnode.sublabel.as_deref() {
                Some(sub) if !sub.is_empty() => {
                    let sub_sz = (font_size * 0.85).max(9.0);
                    let sm = measurer.measure_text(sub, sub_sz as f32, false, false, None);
                    (sm.width, sm.height + 4.0)
                }
                _ => (0.0, 0.0),
            };
            let w = cnode
                .fixed_w
                .map(|fw| frame.scale_len(fw))
                .unwrap_or((metrics.width.max(sub_w) + 2.0 * pad_x).max(64.0));
            let h = cnode
                .fixed_h
                .map(|fh| frame.scale_len(fh))
                .unwrap_or((metrics.height + sub_h + 2.0 * pad_y).max(32.0));
            let x1 = (frame.scene_w - frame.canvas_pad - 8.0).max(frame.canvas_pad + w);
            let x0 = (x1 - w).max(frame.canvas_pad);
            let y0 = cursor_y;
            let y1 = y0 + h;
            cursor_y = y1 + 12.0;

            let rect = Rect2D::new(x0, y0, x1, y1);
            let cx = (x0 + x1) * 0.5;
            let cy = (y0 + y1) * 0.5;
            let ports = BTreeMap::from([
                (String::from("north"), [cx, y0]),
                (String::from("south"), [cx, y1]),
                (String::from("east"), [x1, cy]),
                (String::from("west"), [x0, cy]),
                (String::from("center"), [cx, cy]),
            ]);
            scene_nodes.push(SceneNode {
                presentation: Default::default(),
                id: cnode.id.clone(),
                kind: NodeKind::Callout,
                label: cnode.label.clone(),
                sublabel: cnode.sublabel.clone(),
                rect,
                parent_id: None,
                z_order: 20,
                fill: NodeKind::Callout.default_fill(tokens),
                stroke: NodeKind::Callout.default_stroke(tokens),
                text_color: tokens.primary_ink,
                font_size,
                radius: NodeKind::Callout.default_radius(tokens),
                dashed: cnode.dashed,
                ports,
                provenance: cnode.provenance.clone(),
            });
        }
    }

    Ok((scene_nodes, graphics))
}

/// Compiles a validated `pack("cad2d")` diagram using sandboxed `assets`.
pub fn compile_cad2d(
    diagram: ResolvedDiagram,
    fonts: &FontRegistry,
    assets: &dyn AssetStore,
    cfg: CompileConfig,
) -> Result<CompileOutput, CompileError> {
    let tokens = ThemeTokens::for_theme(diagram.theme);
    let unit_mm = mm_per_unit(&diagram.units).unwrap_or(1.0);
    let default_min_wall = DEFAULT_MIN_WALL_MM / unit_mm;
    let default_hatch_spacing = DEFAULT_HATCH_SPACING_MM / unit_mm;
    let default_cl_extend = DEFAULT_CENTERLINE_EXTEND_MM / unit_mm;
    let default_lin_offset = DEFAULT_LINEAR_DIM_OFFSET_MM / unit_mm;
    let default_rad_offset = DEFAULT_RADIAL_DIM_OFFSET_MM / unit_mm;

    let mut diagnostics: Vec<Diagnostic> = Vec::new();
    let mut import_ctx = ProjectionImportContext::default();

    // 1. Load named `Projection` nodes and bare `import_proj` items strictly through `assets`.
    let mut projections: Vec<ProjectionRecord> = Vec::new();
    let mut proj_by_id: BTreeMap<String, usize> = BTreeMap::new();
    let mut callout_nodes: Vec<&ResolvedNode> = Vec::new();

    for node in &diagram.nodes {
        match node.kind {
            NodeKind::Projection => {
                let path = get_str(&node.extra_args, "path").unwrap_or("");
                let layer = get_str(&node.extra_args, "layer")
                    .unwrap_or("PROJECTION")
                    .to_owned();
                let x = get_num(&node.extra_args, "x").unwrap_or(0.0);
                let y = get_num(&node.extra_args, "y").unwrap_or(0.0);
                let scale = get_num(&node.extra_args, "scale");
                let rec = load_projection(
                    node.id.clone(),
                    true,
                    node.label.clone(),
                    path,
                    layer,
                    x,
                    y,
                    node.fixed_w,
                    node.fixed_h,
                    scale,
                    &diagram.units,
                    assets,
                    &mut import_ctx,
                    &node.provenance,
                    &mut diagnostics,
                );
                let idx = projections.len();
                proj_by_id.insert(node.id.clone(), idx);
                projections.push(rec);
            }
            NodeKind::Callout => {
                callout_nodes.push(node);
            }
            _ => {}
        }
    }

    let mut anon_proj_idx = 0usize;
    for item in &diagram.items {
        if item.callee != "import_proj" {
            continue;
        }
        anon_proj_idx += 1;
        let id = item
            .id
            .clone()
            .unwrap_or_else(|| format!("proj_{anon_proj_idx:03}"));
        let path = get_str(&item.named_args, "path").unwrap_or("");
        let label = get_str(&item.named_args, "label").unwrap_or("").to_owned();
        let layer = get_str(&item.named_args, "layer")
            .unwrap_or("PROJECTION")
            .to_owned();
        let x = get_num(&item.named_args, "x").unwrap_or(0.0);
        let y = get_num(&item.named_args, "y").unwrap_or(0.0);
        let w = get_num(&item.named_args, "w");
        let h = get_num(&item.named_args, "h");
        let scale = get_num(&item.named_args, "scale");
        let rec = load_projection(
            id,
            false,
            label,
            path,
            layer,
            x,
            y,
            w,
            h,
            scale,
            &diagram.units,
            assets,
            &mut import_ctx,
            &item.provenance,
            &mut diagnostics,
        );
        let idx = projections.len();
        if let Some(explicit) = &item.id {
            proj_by_id.insert(explicit.clone(), idx);
        }
        projections.push(rec);
    }

    // 2. Collect `poly`, `arc`, and `hole` items.
    let mut polys: Vec<PolyRecord> = Vec::new();
    let mut poly_by_id: BTreeMap<String, usize> = BTreeMap::new();
    let mut arcs: Vec<ArcRecord> = Vec::new();
    let mut arc_by_id: BTreeMap<String, usize> = BTreeMap::new();
    let mut holes: Vec<HoleRecord> = Vec::new();
    let mut hole_by_id: BTreeMap<String, usize> = BTreeMap::new();

    let mut poly_seq = 0usize;
    let mut arc_seq = 0usize;
    let mut hole_seq = 0usize;

    for item in &diagram.items {
        match item.callee.as_str() {
            "poly" => {
                poly_seq += 1;
                let id = item
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("poly_{poly_seq:03}"));
                let closed = get_bool(&item.named_args, "closed").unwrap_or(true);
                let layer = get_str(&item.named_args, "layer")
                    .unwrap_or("OUTLINE")
                    .to_owned();
                let style = parse_stroke_style(&item.named_args);
                let stroke_width =
                    get_num(&item.named_args, "stroke_width").unwrap_or(tokens.stroke_width);
                let raw_pts = item
                    .named_args
                    .get("points")
                    .map(parse_points_list)
                    .unwrap_or_default();

                // Deduplicate consecutive vertices within GEOM_EPS (including closing duplicate).
                let mut pts: Vec<[f64; 2]> = Vec::with_capacity(raw_pts.len());
                let mut duplicate_count = 0usize;
                for pt in raw_pts {
                    if pts.last().is_none_or(|&prev| dist2d(prev, pt) > GEOM_EPS) {
                        pts.push(pt);
                    } else {
                        duplicate_count += 1;
                    }
                }
                if closed
                    && pts.len() >= 2
                    && pts
                        .first()
                        .zip(pts.last())
                        .is_some_and(|(&a, &b)| dist2d(a, b) <= GEOM_EPS)
                {
                    pts.pop();
                    duplicate_count += 1;
                }
                if duplicate_count > 0 {
                    diagnostics.push(make_diag(
                        DiagnosticCode::DataInkHygiene,
                        Severity::Warning,
                        Some(id.clone()),
                        &item.provenance,
                        format!(
                            "Profile `{id}` contained {duplicate_count} consecutive duplicate vertex/vertices within {GEOM_EPS:.0e}; deduplicated."
                        ),
                        Some(duplicate_count as f64),
                        Some(0.0),
                        Some(String::from(
                            "Remove repeated consecutive vertices (and redundant closing vertices when closed=true) from points=[...].",
                        )),
                    ));
                }

                let mut valid_closed = false;
                if closed {
                    let area = signed_area(&pts).abs();
                    if pts.len() < 3 || area < GEOM_EPS {
                        diagnostics.push(make_diag(
                            DiagnosticCode::Unconnected,
                            Severity::Error,
                            Some(id.clone()),
                            &item.provenance,
                            format!(
                                "Closed profile `{id}` is open or degenerate ({} distinct vertex/vertices, area {:.6}).",
                                pts.len(),
                                area
                            ),
                            Some(area),
                            Some(GEOM_EPS),
                            Some(String::from(
                                "Provide at least 3 non-collinear vertices for a closed poly(), or set closed=false.",
                            )),
                        ));
                    } else {
                        valid_closed = true;
                    }
                } else if pts.len() < 2 {
                    diagnostics.push(make_diag(
                        DiagnosticCode::Unconnected,
                        Severity::Error,
                        Some(id.clone()),
                        &item.provenance,
                        format!("Open polyline `{id}` has fewer than 2 distinct vertices."),
                        Some(pts.len() as f64),
                        Some(2.0),
                        Some(String::from("Provide at least 2 distinct points.")),
                    ));
                }

                let raw_self_intersect = pts.len() >= 3 && has_self_intersection(&pts, closed);
                if raw_self_intersect {
                    valid_closed = false;
                    diagnostics.push(make_diag(
                        DiagnosticCode::Collision,
                        Severity::Error,
                        Some(id.clone()),
                        &item.provenance,
                        format!("Profile `{id}` is self-intersecting."),
                        None,
                        None,
                        Some(String::from(
                            "Reorder vertices or split the profile so non-adjacent edges do not cross or overlap.",
                        )),
                    ));
                }

                let uniform_fillet = get_num(&item.named_args, "fillet").filter(|&r| r > 0.0);
                let mut corner_fillets: Vec<Option<FilletSpec>> = vec![None; pts.len()];
                if let Some(r) = uniform_fillet {
                    for (idx, slot) in corner_fillets.iter_mut().enumerate() {
                        if closed || (idx > 0 && idx + 1 < pts.len()) {
                            *slot = Some(FilletSpec {
                                radius: r,
                                prov: item.provenance.clone(),
                                label_desc: format!("r={r:.3}"),
                            });
                        }
                    }
                }

                let rec = PolyRecord {
                    id,
                    explicit_id: item.id.clone(),
                    points: pts,
                    closed,
                    layer,
                    style,
                    stroke_width,
                    corner_fillets,
                    valid_closed,
                    raw_self_intersect,
                    contour: Vec::new(),
                    sampled_boundary: Vec::new(),
                    has_fillets: false,
                    provenance: item.provenance.clone(),
                };
                let idx = polys.len();
                if let Some(explicit) = &rec.explicit_id {
                    poly_by_id.insert(explicit.clone(), idx);
                }
                polys.push(rec);
            }
            "arc" => {
                arc_seq += 1;
                let id = item
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("arc_{arc_seq:03}"));
                let cx = get_num(&item.named_args, "cx").unwrap_or(0.0);
                let cy = get_num(&item.named_args, "cy").unwrap_or(0.0);
                let r = get_num(&item.named_args, "r").unwrap_or(0.0);
                let start_deg = get_num(&item.named_args, "start").unwrap_or(0.0);
                let end_deg = get_num(&item.named_args, "end").unwrap_or(0.0);
                let ccw = get_bool(&item.named_args, "ccw").unwrap_or(true);
                let layer = get_str(&item.named_args, "layer")
                    .unwrap_or("OUTLINE")
                    .to_owned();
                let style = parse_stroke_style(&item.named_args);

                let sweep = world_arc_sweep_deg(start_deg, end_deg, ccw);
                if sweep <= GEOM_EPS || r <= 0.0 {
                    diagnostics.push(make_diag(
                        DiagnosticCode::Clearance,
                        Severity::Error,
                        Some(id.clone()),
                        &item.provenance,
                        format!(
                            "Arc `{id}` has a degenerate zero angular sweep (start={start_deg}, end={end_deg})."
                        ),
                        Some(sweep),
                        Some(GEOM_EPS),
                        Some(String::from(
                            "Provide distinct start and end angles so the arc has positive sweep.",
                        )),
                    ));
                    continue;
                }

                let rec = ArcRecord {
                    id,
                    explicit_id: item.id.clone(),
                    cx,
                    cy,
                    r,
                    start_deg,
                    end_deg,
                    ccw,
                    layer,
                    style,
                    provenance: item.provenance.clone(),
                };
                let idx = arcs.len();
                if let Some(explicit) = &rec.explicit_id {
                    arc_by_id.insert(explicit.clone(), idx);
                }
                arcs.push(rec);
            }
            "hole" => {
                hole_seq += 1;
                let id = item
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("hole_{hole_seq:03}"));
                let cx = get_num(&item.named_args, "cx").unwrap_or(0.0);
                let cy = get_num(&item.named_args, "cy").unwrap_or(0.0);
                let r = get_num(&item.named_args, "r")
                    .or_else(|| get_num(&item.named_args, "d").map(|d| d * 0.5))
                    .unwrap_or(0.0);
                let min_wall = get_num(&item.named_args, "min_wall").unwrap_or(default_min_wall);
                let layer = get_str(&item.named_args, "layer")
                    .unwrap_or("HOLES")
                    .to_owned();
                let label = get_str(&item.named_args, "label")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let target = parse_explicit_target(&item.named_args, "target");

                let rec = HoleRecord {
                    id,
                    explicit_id: item.id.clone(),
                    cx,
                    cy,
                    r,
                    min_wall,
                    layer,
                    label,
                    target,
                    has_centerline: false,
                    provenance: item.provenance.clone(),
                };
                let idx = holes.len();
                if let Some(explicit) = &rec.explicit_id {
                    hole_by_id.insert(explicit.clone(), idx);
                }
                holes.push(rec);
            }
            _ => {}
        }
    }

    // 3. Apply standalone `fillet(...)` items onto target polygons before contour construction.
    for item in &diagram.items {
        if item.callee != "fillet" {
            continue;
        }
        let Some(r) = get_num(&item.named_args, "r") else {
            continue;
        };
        let target_arg = parse_explicit_target(&item.named_args, "target");
        let vertex_num =
            get_num(&item.named_args, "vertex").or_else(|| get_num(&item.named_args, "at"));
        let at_pt = item.named_args.get("at").and_then(parse_point_val);

        let poly_idx = match &target_arg {
            ExplicitTarget::Invalid(raw) => {
                diagnostics.push(make_diag(
                    DiagnosticCode::Unconnected,
                    Severity::Error,
                    Some(raw.clone()),
                    &item.provenance,
                    format!(
                        "fillet() target `{raw}` must reference a whole profile identifier, not a port."
                    ),
                    None,
                    None,
                    Some(String::from("Pass a declared poly() identifier without a port suffix.")),
                ));
                None
            }
            ExplicitTarget::Ident(target_name) => match poly_by_id.get(target_name).copied() {
                Some(idx) => Some(idx),
                None => {
                    diagnostics.push(make_diag(
                        DiagnosticCode::Unconnected,
                        Severity::Error,
                        Some(target_name.clone()),
                        &item.provenance,
                        format!("fillet() references unknown profile `{target_name}`."),
                        None,
                        None,
                        Some(String::from("Reference a declared poly() identifier.")),
                    ));
                    None
                }
            },
            ExplicitTarget::Absent => {
                if let Some(pt) = at_pt {
                    polys
                        .iter()
                        .enumerate()
                        .find_map(|(p_idx, p)| {
                            p.points
                                .iter()
                                .any(|&v| dist2d(v, pt) <= 1e-3)
                                .then_some(p_idx)
                        })
                        .or_else(|| {
                            diagnostics.push(make_diag(
                                DiagnosticCode::Unconnected,
                                Severity::Error,
                                None,
                                &item.provenance,
                                format!(
                                    "fillet(at=[{:.2}, {:.2}]) does not match any profile vertex.",
                                    pt[0], pt[1]
                                ),
                                None,
                                None,
                                Some(String::from(
                                    "Pass target=<poly_id> or match an existing vertex coordinate.",
                                )),
                            ));
                            None
                        })
                } else {
                    diagnostics.push(make_diag(
                        DiagnosticCode::Unconnected,
                        Severity::Error,
                        None,
                        &item.provenance,
                        String::from(
                            "fillet() requires a valid target profile or vertex coordinate.",
                        ),
                        None,
                        None,
                        Some(String::from("Specify target=<poly_id> and vertex=<index>.")),
                    ));
                    None
                }
            }
        };

        let Some(p_idx) = poly_idx else {
            continue;
        };
        let poly = &mut polys[p_idx];
        let spec = FilletSpec {
            radius: r,
            prov: item.provenance.clone(),
            label_desc: format!("r={r:.3}"),
        };

        if let Some(v_num) = vertex_num {
            if v_num.fract() != 0.0 || v_num < 0.0 || (v_num as usize) >= poly.points.len() {
                diagnostics.push(make_diag(
                    DiagnosticCode::Unconnected,
                    Severity::Error,
                    Some(poly.id.clone()),
                    &item.provenance,
                    format!(
                        "fillet() vertex index {v_num} is out of range for `{}` ({} vertices).",
                        poly.id,
                        poly.points.len()
                    ),
                    Some(v_num),
                    Some(poly.points.len().saturating_sub(1) as f64),
                    Some(String::from(
                        "Use a zero-based integer vertex index within the polygon's point list.",
                    )),
                ));
            } else {
                poly.corner_fillets[v_num as usize] = Some(spec);
            }
        } else if let Some(pt) = at_pt {
            if let Some(v_idx) = poly.points.iter().position(|&v| dist2d(v, pt) <= 1e-3) {
                poly.corner_fillets[v_idx] = Some(spec);
            } else {
                diagnostics.push(make_diag(
                    DiagnosticCode::Unconnected,
                    Severity::Error,
                    Some(poly.id.clone()),
                    &item.provenance,
                    format!(
                        "fillet() coordinate [{:.2}, {:.2}] does not match any vertex of `{}`.",
                        pt[0], pt[1], poly.id
                    ),
                    None,
                    None,
                    Some(String::from(
                        "Specify exact vertex coordinates or a vertex=<index>.",
                    )),
                ));
            }
        } else {
            let n = poly.points.len();
            for v_idx in 0..n {
                if poly.closed || (v_idx > 0 && v_idx + 1 < n) {
                    poly.corner_fillets[v_idx] = Some(spec.clone());
                }
            }
        }
    }

    // Build exact analytic contours (trimmed segments + circular arcs) for all polys.
    for poly in &mut polys {
        build_poly_contour(poly, &mut diagnostics);
    }

    // 4. Hole containment, wall thickness, and hole-hole checks.
    let valid_closed_polys: Vec<usize> = polys
        .iter()
        .enumerate()
        .filter_map(|(idx, p)| p.valid_closed.then_some(idx))
        .collect();

    for hole in &holes {
        let h_center = [hole.cx, hole.cy];
        let target_poly_idx = match &hole.target {
            ExplicitTarget::Invalid(raw) => {
                diagnostics.push(make_diag(
                    DiagnosticCode::Unconnected,
                    Severity::Error,
                    Some(hole.id.clone()),
                    &hole.provenance,
                    format!(
                        "Hole `{}` target `{raw}` must reference a whole closed profile identifier, not a port.",
                        hole.id
                    ),
                    None,
                    None,
                    Some(String::from("Reference a valid closed poly() identifier without a port suffix.")),
                ));
                None
            }
            ExplicitTarget::Ident(target_name) => match poly_by_id.get(target_name).copied() {
                Some(idx) if polys[idx].valid_closed => Some(idx),
                _ => {
                    diagnostics.push(make_diag(
                        DiagnosticCode::Unconnected,
                        Severity::Error,
                        Some(hole.id.clone()),
                        &hole.provenance,
                        format!(
                            "Hole `{}` target `{target_name}` is not a valid closed profile.",
                            hole.id
                        ),
                        None,
                        None,
                        Some(String::from("Reference a valid closed poly() identifier.")),
                    ));
                    None
                }
            },
            ExplicitTarget::Absent => {
                if !valid_closed_polys.is_empty() {
                    // Prefer an enclosing closed poly; otherwise choose nearest closed poly to flag CLIPPING.
                    valid_closed_polys
                        .iter()
                        .copied()
                        .find(|&p_idx| polys[p_idx].contains_point(h_center))
                        .or_else(|| {
                            valid_closed_polys.iter().copied().min_by(|&a, &b| {
                                polys[a]
                                    .min_boundary_distance(h_center)
                                    .total_cmp(&polys[b].min_boundary_distance(h_center))
                            })
                        })
                } else {
                    None
                }
            }
        };

        if let Some(p_idx) = target_poly_idx {
            let poly = &polys[p_idx];
            let inside = poly.contains_point(h_center);
            let edge_dist = poly.min_boundary_distance(h_center);
            if !inside || edge_dist + GEOM_EPS < hole.r {
                diagnostics.push(make_diag(
                    DiagnosticCode::Clipping,
                    Severity::Error,
                    Some(hole.id.clone()),
                    &hole.provenance,
                    format!(
                        "Hole `{}` (center [{:.2}, {:.2}], r={:.2}) falls outside or breaches profile `{}` (edge distance {:.2}).",
                        hole.id, hole.cx, hole.cy, hole.r, poly.id, edge_dist
                    ),
                    Some(edge_dist - hole.r),
                    Some(0.0),
                    Some(String::from(
                        "Move the hole center inside the closed profile with sufficient wall margin.",
                    )),
                ));
            } else {
                let wall = edge_dist - hole.r;
                if wall + GEOM_EPS < hole.min_wall {
                    diagnostics.push(make_diag(
                        DiagnosticCode::Clearance,
                        Severity::Error,
                        Some(hole.id.clone()),
                        &hole.provenance,
                        format!(
                            "Hole `{}` wall thickness {:.3} to profile `{}` is below min_wall {:.3}.",
                            hole.id, wall, poly.id, hole.min_wall
                        ),
                        Some(wall),
                        Some(hole.min_wall),
                        Some(format!(
                            "Move hole `{}` inward or reduce its radius so wall >= {:.3}.",
                            hole.id, hole.min_wall
                        )),
                    ));
                }
            }
        }
    }

    for i in 0..holes.len() {
        for j in (i + 1)..holes.len() {
            let a = &holes[i];
            let b = &holes[j];
            let d = dist2d([a.cx, a.cy], [b.cx, b.cy]);
            let wall = d - (a.r + b.r);
            let req_wall = a.min_wall.max(b.min_wall);
            if wall < -GEOM_EPS {
                diagnostics.push(make_diag(
                    DiagnosticCode::Collision,
                    Severity::Error,
                    Some(format!("{} <-> {}", a.id, b.id)),
                    &b.provenance,
                    format!(
                        "Holes `{}` and `{}` overlap (center distance {:.3} < combined radii {:.3}).",
                        a.id,
                        b.id,
                        d,
                        a.r + b.r
                    ),
                    Some(d),
                    Some(a.r + b.r),
                    Some(String::from(
                        "Increase center-to-center spacing or reduce hole diameters.",
                    )),
                ));
            } else if wall + GEOM_EPS < req_wall {
                diagnostics.push(make_diag(
                    DiagnosticCode::Clearance,
                    Severity::Error,
                    Some(format!("{} <-> {}", a.id, b.id)),
                    &b.provenance,
                    format!(
                        "Web thickness {:.3} between holes `{}` and `{}` is below min_wall {:.3}.",
                        wall, a.id, b.id, req_wall
                    ),
                    Some(wall),
                    Some(req_wall),
                    Some(format!(
                        "Separate holes `{}` and `{}` so remaining wall >= {:.3}.",
                        a.id, b.id, req_wall
                    )),
                ));
            }
        }
    }

    // 5. Resolve centerlines, hatches, linear dims, and radial dims in CAD Y-up world space
    //    so we know exact world bounds before choosing the CadFrame!
    let mut centerline_lines: Vec<WorldLine> = Vec::new();
    let mut hatch_lines: Vec<WorldLine> = Vec::new();
    let mut world_dims: Vec<WorldDim> = Vec::new();

    // 5a. Centerlines (update `holes[idx].has_centerline`).
    let mut cl_seq = 0usize;
    let mut covered_hole_indices: BTreeSet<usize> = BTreeSet::new();
    {
        let reg = CadRegistry {
            polys: &polys,
            poly_by_id: &poly_by_id,
            arcs: &arcs,
            arc_by_id: &arc_by_id,
            holes: &holes,
            hole_by_id: &hole_by_id,
            projections: &projections,
            proj_by_id: &proj_by_id,
        };

        for item in &diagram.items {
            if item.callee != "centerline" {
                continue;
            }
            let layer = get_str(&item.named_args, "layer")
                .unwrap_or("CENTERLINE")
                .to_owned();
            let extend_opt = get_num(&item.named_args, "extend");

            match parse_explicit_target(&item.named_args, "target") {
                ExplicitTarget::Invalid(raw) => {
                    diagnostics.push(make_diag(
                        DiagnosticCode::Unconnected,
                        Severity::Error,
                        Some(raw.clone()),
                        &item.provenance,
                        format!(
                            "centerline() target `{raw}` must reference a whole hole, arc, or projection identifier, not a port."
                        ),
                        None,
                        None,
                        Some(String::from(
                            "Pass a declared hole, arc, or projection identifier without a port suffix.",
                        )),
                    ));
                    continue;
                }
                ExplicitTarget::Ident(target_id) => {
                    if let Some(&h_idx) = hole_by_id.get(&target_id) {
                        covered_hole_indices.insert(h_idx);
                        let h = &holes[h_idx];
                        let ext = extend_opt.unwrap_or_else(|| (h.r * 0.25).max(default_cl_extend));
                        let span = h.r + ext;
                        cl_seq += 1;
                        centerline_lines.push(WorldLine {
                            id: format!("g_cl_{cl_seq:04}_h"),
                            layer: layer.clone(),
                            p0: [h.cx - span, h.cy],
                            p1: [h.cx + span, h.cy],
                            stroke: tokens.accent,
                            stroke_width: (tokens.stroke_width * 0.65).max(0.8),
                            style: StrokeStyle::Dashed,
                            prov: item.provenance.clone(),
                        });
                        centerline_lines.push(WorldLine {
                            id: format!("g_cl_{cl_seq:04}_v"),
                            layer,
                            p0: [h.cx, h.cy - span],
                            p1: [h.cx, h.cy + span],
                            stroke: tokens.accent,
                            stroke_width: (tokens.stroke_width * 0.65).max(0.8),
                            style: StrokeStyle::Dashed,
                            prov: item.provenance.clone(),
                        });
                    } else if let Some(&a_idx) = arc_by_id.get(&target_id) {
                        let a = &arcs[a_idx];
                        let ext = extend_opt.unwrap_or_else(|| (a.r * 0.25).max(default_cl_extend));
                        let span = a.r + ext;
                        cl_seq += 1;
                        centerline_lines.push(WorldLine {
                            id: format!("g_cl_{cl_seq:04}_h"),
                            layer: layer.clone(),
                            p0: [a.cx - span, a.cy],
                            p1: [a.cx + span, a.cy],
                            stroke: tokens.accent,
                            stroke_width: (tokens.stroke_width * 0.65).max(0.8),
                            style: StrokeStyle::Dashed,
                            prov: item.provenance.clone(),
                        });
                        centerline_lines.push(WorldLine {
                            id: format!("g_cl_{cl_seq:04}_v"),
                            layer,
                            p0: [a.cx, a.cy - span],
                            p1: [a.cx, a.cy + span],
                            stroke: tokens.accent,
                            stroke_width: (tokens.stroke_width * 0.65).max(0.8),
                            style: StrokeStyle::Dashed,
                            prov: item.provenance.clone(),
                        });
                    } else if let Some(&p_idx) = proj_by_id.get(&target_id) {
                        let p = &projections[p_idx];
                        let cx = p.placed_x + p.placed_w * 0.5;
                        let cy = p.placed_y + p.placed_h * 0.5;
                        let ext = extend_opt.unwrap_or(default_cl_extend);
                        cl_seq += 1;
                        centerline_lines.push(WorldLine {
                            id: format!("g_cl_{cl_seq:04}_h"),
                            layer: layer.clone(),
                            p0: [p.placed_x - ext, cy],
                            p1: [p.placed_x + p.placed_w + ext, cy],
                            stroke: tokens.accent,
                            stroke_width: (tokens.stroke_width * 0.65).max(0.8),
                            style: StrokeStyle::Dashed,
                            prov: item.provenance.clone(),
                        });
                        centerline_lines.push(WorldLine {
                            id: format!("g_cl_{cl_seq:04}_v"),
                            layer,
                            p0: [cx, p.placed_y - ext],
                            p1: [cx, p.placed_y + p.placed_h + ext],
                            stroke: tokens.accent,
                            stroke_width: (tokens.stroke_width * 0.65).max(0.8),
                            style: StrokeStyle::Dashed,
                            prov: item.provenance.clone(),
                        });
                    } else {
                        diagnostics.push(make_diag(
                            DiagnosticCode::Unconnected,
                            Severity::Error,
                            Some(target_id.clone()),
                            &item.provenance,
                            format!("centerline() references unknown target `{target_id}`."),
                            None,
                            None,
                            Some(String::from(
                                "Reference a declared hole, arc, or projection.",
                            )),
                        ));
                    }
                    continue;
                }
                ExplicitTarget::Absent => {}
            }

            if let (Some(cx), Some(cy), Some(r)) = (
                get_num(&item.named_args, "cx"),
                get_num(&item.named_args, "cy"),
                get_num(&item.named_args, "r"),
            ) {
                for (h_idx, h) in holes.iter().enumerate() {
                    if dist2d([h.cx, h.cy], [cx, cy]) <= 1e-3 {
                        covered_hole_indices.insert(h_idx);
                    }
                }
                let ext = extend_opt.unwrap_or_else(|| (r * 0.25).max(default_cl_extend));
                let span = r + ext;
                cl_seq += 1;
                centerline_lines.push(WorldLine {
                    id: format!("g_cl_{cl_seq:04}_h"),
                    layer: layer.clone(),
                    p0: [cx - span, cy],
                    p1: [cx + span, cy],
                    stroke: tokens.accent,
                    stroke_width: (tokens.stroke_width * 0.65).max(0.8),
                    style: StrokeStyle::Dashed,
                    prov: item.provenance.clone(),
                });
                centerline_lines.push(WorldLine {
                    id: format!("g_cl_{cl_seq:04}_v"),
                    layer,
                    p0: [cx, cy - span],
                    p1: [cx, cy + span],
                    stroke: tokens.accent,
                    stroke_width: (tokens.stroke_width * 0.65).max(0.8),
                    style: StrokeStyle::Dashed,
                    prov: item.provenance.clone(),
                });
            } else if let (Some(from_v), Some(to_v)) =
                (item.named_args.get("from"), item.named_args.get("to"))
            {
                let p0 = match reg.resolve_point_or_endpoint(from_v) {
                    Ok(p) => p,
                    Err(msg) => {
                        diagnostics.push(make_diag(
                            DiagnosticCode::Unconnected,
                            Severity::Error,
                            None,
                            &item.provenance,
                            format!("centerline() `from` endpoint failed: {msg}."),
                            None,
                            None,
                            Some(String::from("Use a valid [x, y] point or declared target.")),
                        ));
                        continue;
                    }
                };
                let p1 = match reg.resolve_point_or_endpoint(to_v) {
                    Ok(p) => p,
                    Err(msg) => {
                        diagnostics.push(make_diag(
                            DiagnosticCode::Unconnected,
                            Severity::Error,
                            None,
                            &item.provenance,
                            format!("centerline() `to` endpoint failed: {msg}."),
                            None,
                            None,
                            Some(String::from("Use a valid [x, y] point or declared target.")),
                        ));
                        continue;
                    }
                };
                let len = dist2d(p0, p1);
                if len <= GEOM_EPS {
                    diagnostics.push(make_diag(
                        DiagnosticCode::Clearance,
                        Severity::Error,
                        None,
                        &item.provenance,
                        String::from("centerline() endpoints coincide (zero length)."),
                        Some(len),
                        Some(GEOM_EPS),
                        Some(String::from(
                            "Provide distinct `from` and `to` endpoints with positive separation.",
                        )),
                    ));
                    continue;
                }
                let ext = extend_opt.unwrap_or(0.0);
                let ux = (p1[0] - p0[0]) / len;
                let uy = (p1[1] - p0[1]) / len;
                let q0 = [p0[0] - ux * ext, p0[1] - uy * ext];
                let q1 = [p1[0] + ux * ext, p1[1] + uy * ext];
                for (h_idx, h) in holes.iter().enumerate() {
                    if dist_point_to_segment([h.cx, h.cy], q0, q1) <= 1e-3 {
                        covered_hole_indices.insert(h_idx);
                    }
                }
                cl_seq += 1;
                centerline_lines.push(WorldLine {
                    id: format!("g_cl_{cl_seq:04}"),
                    layer,
                    p0: q0,
                    p1: q1,
                    stroke: tokens.accent,
                    stroke_width: (tokens.stroke_width * 0.65).max(0.8),
                    style: StrokeStyle::Dashed,
                    prov: item.provenance.clone(),
                });
            } else if let (Some(x0), Some(y0), Some(x1), Some(y1)) = (
                get_num(&item.named_args, "x0"),
                get_num(&item.named_args, "y0"),
                get_num(&item.named_args, "x1"),
                get_num(&item.named_args, "y1"),
            ) {
                let p0 = [x0, y0];
                let p1 = [x1, y1];
                let len = dist2d(p0, p1);
                if len <= GEOM_EPS {
                    diagnostics.push(make_diag(
                        DiagnosticCode::Clearance,
                        Severity::Error,
                        None,
                        &item.provenance,
                        String::from("centerline() endpoints coincide (zero length)."),
                        Some(len),
                        Some(GEOM_EPS),
                        Some(String::from(
                            "Provide distinct (x0, y0) and (x1, y1) endpoints with positive separation.",
                        )),
                    ));
                    continue;
                }
                let ext = extend_opt.unwrap_or(0.0);
                let ux = (p1[0] - p0[0]) / len;
                let uy = (p1[1] - p0[1]) / len;
                let q0 = [p0[0] - ux * ext, p0[1] - uy * ext];
                let q1 = [p1[0] + ux * ext, p1[1] + uy * ext];
                for (h_idx, h) in holes.iter().enumerate() {
                    if dist_point_to_segment([h.cx, h.cy], q0, q1) <= 1e-3 {
                        covered_hole_indices.insert(h_idx);
                    }
                }
                cl_seq += 1;
                centerline_lines.push(WorldLine {
                    id: format!("g_cl_{cl_seq:04}"),
                    layer,
                    p0: q0,
                    p1: q1,
                    stroke: tokens.accent,
                    stroke_width: (tokens.stroke_width * 0.65).max(0.8),
                    style: StrokeStyle::Dashed,
                    prov: item.provenance.clone(),
                });
            }
        }
    }

    for &h_idx in &covered_hole_indices {
        holes[h_idx].has_centerline = true;
    }

    // Layer 2 warning for every circular hole lacking a centerline.
    for hole in &holes {
        if !hole.has_centerline {
            diagnostics.push(make_diag(
                DiagnosticCode::EvidenceCompleteness,
                Severity::Warning,
                Some(hole.id.clone()),
                &hole.provenance,
                format!(
                    "Circular hole `{}` is missing a centerline crosshair.",
                    hole.id
                ),
                None,
                None,
                Some(format!(
                    "Add `centerline({})` to mark the bore axis.",
                    hole.id
                )),
            ));
        }
    }

    // 5b. Hatches (shared global segment budget, independent scanline work cap,
    // no silent spacing widening, duplicate target warning).
    let cutout_analysis = collect_cutout_analysis(&polys, &arcs, unit_mm);
    let mut hatch_seq = 0usize;
    let mut remaining_hatch_budget = MAX_HATCH_LINES_TOTAL;
    let mut hatched_poly_indices: BTreeSet<usize> = BTreeSet::new();
    for item in &diagram.items {
        if item.callee != "hatch" {
            continue;
        }
        let target_name = match parse_explicit_target(&item.named_args, "target") {
            ExplicitTarget::Ident(name) => name,
            ExplicitTarget::Invalid(raw) => {
                diagnostics.push(make_diag(
                    DiagnosticCode::Unconnected,
                    Severity::Error,
                    Some(raw.clone()),
                    &item.provenance,
                    format!(
                        "hatch() target `{raw}` must reference a whole closed profile identifier, not a port."
                    ),
                    None,
                    None,
                    Some(String::from(
                        "Reference a declared closed poly() identifier without a port suffix.",
                    )),
                ));
                continue;
            }
            ExplicitTarget::Absent => {
                diagnostics.push(make_diag(
                    DiagnosticCode::Unconnected,
                    Severity::Error,
                    None,
                    &item.provenance,
                    String::from("hatch() requires a target closed profile identifier."),
                    None,
                    None,
                    Some(String::from(
                        "Reference a declared closed poly() identifier.",
                    )),
                ));
                continue;
            }
        };
        let Some(&p_idx) = poly_by_id.get(&target_name) else {
            diagnostics.push(make_diag(
                DiagnosticCode::Unconnected,
                Severity::Error,
                Some(target_name.clone()),
                &item.provenance,
                format!("hatch() references unknown profile `{target_name}`."),
                None,
                None,
                Some(String::from(
                    "Reference a declared closed poly() identifier.",
                )),
            ));
            continue;
        };
        let poly = &polys[p_idx];
        if !poly.valid_closed {
            diagnostics.push(make_diag(
                DiagnosticCode::Unconnected,
                Severity::Error,
                Some(poly.id.clone()),
                &item.provenance,
                format!(
                    "hatch() target `{}` is not a valid closed profile.",
                    poly.id
                ),
                None,
                None,
                Some(String::from(
                    "Set closed=true with at least 3 non-collinear vertices on a non-self-intersecting poly().",
                )),
            ));
            continue;
        }

        if !hatched_poly_indices.insert(p_idx) {
            diagnostics.push(make_diag(
                DiagnosticCode::DataInkHygiene,
                Severity::Warning,
                Some(poly.id.clone()),
                &item.provenance,
                format!(
                    "Profile `{}` is hatched more than once; overlapping hatch patterns add visual clutter.",
                    poly.id
                ),
                None,
                None,
                Some(String::from(
                    "Keep a single hatch() per closed profile or use pattern=\"cross\".",
                )),
            ));
        }

        let pattern = get_str(&item.named_args, "pattern").unwrap_or("ansi31");
        let spacing = get_num(&item.named_args, "spacing").unwrap_or(default_hatch_spacing);
        let base_angle = get_num(&item.named_args, "angle").unwrap_or(45.0);
        let layer = get_str(&item.named_args, "layer")
            .unwrap_or("HATCH")
            .to_owned();
        let angles: Vec<f64> = if pattern == "cross" {
            vec![base_angle, base_angle + 90.0]
        } else {
            vec![base_angle]
        };

        let fallback_contour: Vec<ContourElem>;
        let outer_contour: &[ContourElem] = if !poly.contour.is_empty() {
            &poly.contour
        } else {
            let n = poly.points.len();
            fallback_contour = (0..n)
                .map(|i| ContourElem::Line(poly.points[i], poly.points[(i + 1) % n]))
                .collect();
            &fallback_contour
        };
        let hole_disks: Vec<([f64; 2], f64)> = holes
            .iter()
            .filter(|h| {
                poly.contains_point([h.cx, h.cy]) || poly.min_boundary_distance([h.cx, h.cy]) < h.r
            })
            .map(|h| ([h.cx, h.cy], h.r))
            .collect();
        let active_cutouts = resolve_cutouts_for_poly(
            poly,
            outer_contour,
            &hole_disks,
            &cutout_analysis,
            &mut diagnostics,
        );

        let used_before = MAX_HATCH_LINES_TOTAL - remaining_hatch_budget;
        let hatch_res = generate_hatch_segments(
            outer_contour,
            &hole_disks,
            &active_cutouts,
            &angles,
            spacing,
            &mut remaining_hatch_budget,
        );
        if hatch_res.scanline_exceeded {
            let est = hatch_res
                .estimated_total_scanlines
                .max(hatch_res.scanlines_checked.saturating_add(1));
            diagnostics.push(make_diag(
                DiagnosticCode::Clearance,
                Severity::Error,
                Some(poly.id.clone()),
                &item.provenance,
                format!(
                    "Hatch on `{}` at spacing={spacing:.4} requires {est} scanlines across {} direction(s), exceeding the scanline budget of {MAX_HATCH_SCANLINES_COUNT}.",
                    poly.id,
                    angles.len()
                ),
                Some(est as f64),
                Some(MAX_HATCH_SCANLINES_COUNT as f64),
                Some(String::from(
                    "Increase hatch spacing= so total scanlines <= 10000.",
                )),
            ));
        }
        if hatch_res.exceeded {
            let total_required = used_before.saturating_add(hatch_res.required_segments);
            diagnostics.push(make_diag(
                DiagnosticCode::Clearance,
                Severity::Error,
                Some(poly.id.clone()),
                &item.provenance,
                format!(
                    "Hatch on `{}` at spacing={spacing:.4} requires {total_required} total hatch segments, exceeding the global budget of {MAX_HATCH_LINES_TOTAL}.",
                    poly.id
                ),
                Some(total_required as f64),
                Some(MAX_HATCH_LINES_TOTAL as f64),
                Some(String::from(
                    "Increase hatch spacing= or reduce the number of hatched profiles so total segments <= 2000.",
                )),
            ));
        }
        for (p0, p1) in hatch_res.segments {
            hatch_seq += 1;
            hatch_lines.push(WorldLine {
                id: format!("g_hatch_{hatch_seq:04}"),
                layer: layer.clone(),
                p0,
                p1,
                stroke: tokens.border,
                stroke_width: (tokens.stroke_width * 0.55).max(0.65),
                style: StrokeStyle::Solid,
                prov: item.provenance.clone(),
            });
        }
    }

    // 5c. Dimensions (`dim_linear` & `dim_rad`) + contradiction & duplicate checks.
    let reg = CadRegistry {
        polys: &polys,
        poly_by_id: &poly_by_id,
        arcs: &arcs,
        arc_by_id: &arc_by_id,
        holes: &holes,
        hole_by_id: &hole_by_id,
        projections: &projections,
        proj_by_id: &proj_by_id,
    };

    let mut dim_seq = 0usize;
    let mut seen_linear: BTreeSet<LinearDimKey> = BTreeSet::new();
    let mut seen_radial: BTreeSet<(i64, i64, i64)> = BTreeSet::new();

    for item in &diagram.items {
        match item.callee.as_str() {
            "dim_linear" => {
                dim_seq += 1;
                let dim_id = item
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("g_dim_lin_{dim_seq:03}"));
                let Some(from_v) = item.named_args.get("from") else {
                    continue;
                };
                let Some(to_v) = item.named_args.get("to") else {
                    continue;
                };
                let raw_p0 = match reg.resolve_point_or_endpoint(from_v) {
                    Ok(p) => p,
                    Err(msg) => {
                        diagnostics.push(make_diag(
                            DiagnosticCode::Unconnected,
                            Severity::Error,
                            Some(dim_id),
                            &item.provenance,
                            format!("dim_linear() `from` endpoint could not be resolved: {msg}."),
                            None,
                            None,
                            Some(String::from(
                                "Reference a declared target, projection anchor, or [x, y] coordinate.",
                            )),
                        ));
                        continue;
                    }
                };
                let raw_p1 = match reg.resolve_point_or_endpoint(to_v) {
                    Ok(p) => p,
                    Err(msg) => {
                        diagnostics.push(make_diag(
                            DiagnosticCode::Unconnected,
                            Severity::Error,
                            Some(dim_id),
                            &item.provenance,
                            format!("dim_linear() `to` endpoint could not be resolved: {msg}."),
                            None,
                            None,
                            Some(String::from(
                                "Reference a declared target, projection anchor, or [x, y] coordinate.",
                            )),
                        ));
                        continue;
                    }
                };

                let axis = get_str(&item.named_args, "axis").unwrap_or("aligned");
                let (p0, p1) = match axis {
                    "x" => ([raw_p0[0], raw_p0[1]], [raw_p1[0], raw_p0[1]]),
                    "y" => ([raw_p0[0], raw_p0[1]], [raw_p0[0], raw_p1[1]]),
                    _ => (raw_p0, raw_p1),
                };
                let actual = dist2d(p0, p1);
                if actual <= GEOM_EPS {
                    diagnostics.push(make_diag(
                        DiagnosticCode::Clearance,
                        Severity::Error,
                        Some(dim_id),
                        &item.provenance,
                        String::from("dim_linear() endpoints coincide (zero measured length)."),
                        Some(actual),
                        Some(GEOM_EPS),
                        Some(String::from(
                            "Provide two distinct points with non-zero separation.",
                        )),
                    ));
                    continue;
                }

                let formatted_default = format_dim_value(actual, &diagram.units);

                // Contradictory explicit `value=` check.
                if let Some(explicit_val) = get_num(&item.named_args, "value") {
                    let tol = (actual * 1e-4).max(1e-3);
                    if (explicit_val - actual).abs() > tol {
                        diagnostics.push(make_diag(
                            DiagnosticCode::EvidenceCompleteness,
                            Severity::Error,
                            Some(dim_id.clone()),
                            &item.provenance,
                            format!(
                                "dim_linear() explicit value={explicit_val:.3} contradicts geometric distance {actual:.3}."
                            ),
                            Some(explicit_val),
                            Some(actual),
                            Some(format!(
                                "Update value to {actual:.3} or omit value= to derive it from geometry."
                            )),
                        ));
                    }
                }

                // Contradictory numeric `label=` check.
                let label = if let Some(lbl) = get_str(&item.named_args, "label") {
                    if let Some((prefix, parsed_val, tol)) =
                        parse_numeric_dim_label(lbl, &diagram.units)
                        && prefix == DimLabelPrefix::None
                        && (parsed_val - actual).abs() > tol
                    {
                        diagnostics.push(make_diag(
                            DiagnosticCode::EvidenceCompleteness,
                            Severity::Error,
                            Some(dim_id.clone()),
                            &item.provenance,
                            format!(
                                "dim_linear() numeric label `{lbl}` ({parsed_val:.3}) contradicts geometric distance {actual:.3}."
                            ),
                            Some(parsed_val),
                            Some(actual),
                            Some(format!(
                                "Change label to `{formatted_default}` or adjust the measured endpoints."
                            )),
                        ));
                    }
                    lbl.to_owned()
                } else {
                    formatted_default.clone()
                };

                // Duplicate redundant linear dimension warning (Layer 2):
                // normalize raw endpoint order before axis projection, and canonicalize
                // purely horizontal/vertical aligned dimensions identically to axis="x"/"y".
                let (ord_p0, ord_p1) = if quant_pt(raw_p0) <= quant_pt(raw_p1) {
                    (raw_p0, raw_p1)
                } else {
                    (raw_p1, raw_p0)
                };
                let (canon_tag, canon_p0, canon_p1) = match axis {
                    "x" => (1u8, ord_p0, [ord_p1[0], ord_p0[1]]),
                    "y" => (2u8, ord_p0, [ord_p0[0], ord_p1[1]]),
                    _ => {
                        if (ord_p1[1] - ord_p0[1]).abs() <= GEOM_EPS {
                            (1u8, ord_p0, ord_p1)
                        } else if (ord_p1[0] - ord_p0[0]).abs() <= GEOM_EPS {
                            (2u8, ord_p0, ord_p1)
                        } else {
                            (0u8, ord_p0, ord_p1)
                        }
                    }
                };
                let qa = quant_pt(canon_p0);
                let qb = quant_pt(canon_p1);
                let key = if qa <= qb {
                    (canon_tag, qa, qb)
                } else {
                    (canon_tag, qb, qa)
                };
                if !seen_linear.insert(key) {
                    diagnostics.push(make_diag(
                        DiagnosticCode::DataInkHygiene,
                        Severity::Warning,
                        Some(dim_id.clone()),
                        &item.provenance,
                        format!(
                            "Redundant duplicate linear dimension `{dim_id}` measuring the same span ({formatted_default})."
                        ),
                        None,
                        None,
                        Some(String::from(
                            "Remove the duplicate dim_linear() to avoid over-dimensioning the drawing.",
                        )),
                    ));
                }

                let world_offset =
                    get_num(&item.named_args, "offset").unwrap_or(default_lin_offset);
                let layer = get_str(&item.named_args, "layer")
                    .unwrap_or("DIMS")
                    .to_owned();
                world_dims.push(WorldDim {
                    id: dim_id,
                    layer,
                    kind: DimensionKind::Linear,
                    p0,
                    p1,
                    world_offset,
                    label,
                    prov: item.provenance.clone(),
                });
            }
            "dim_rad" => {
                dim_seq += 1;
                let dim_id = item
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("g_dim_rad_{dim_seq:03}"));

                let circle_opt = match parse_explicit_target(&item.named_args, "target") {
                    ExplicitTarget::Invalid(raw) => {
                        diagnostics.push(make_diag(
                            DiagnosticCode::Unconnected,
                            Severity::Error,
                            Some(dim_id),
                            &item.provenance,
                            format!(
                                "dim_rad() target `{raw}` must reference a declared hole or arc identifier, not a port."
                            ),
                            None,
                            None,
                            Some(String::from(
                                "Reference a declared hole() or arc() identifier without a port suffix.",
                            )),
                        ));
                        continue;
                    }
                    ExplicitTarget::Ident(target_id) => match reg.resolve_circle_target(&target_id)
                    {
                        Some(c) => Some(c),
                        None => {
                            diagnostics.push(make_diag(
                                DiagnosticCode::Unconnected,
                                Severity::Error,
                                Some(dim_id.clone()),
                                &item.provenance,
                                format!(
                                    "dim_rad() references unknown hole/arc target `{target_id}`."
                                ),
                                None,
                                None,
                                Some(String::from(
                                    "Reference a declared hole() or arc() identifier, or pass cx/cy/r.",
                                )),
                            ));
                            None
                        }
                    },
                    ExplicitTarget::Absent => {
                        if let (Some(cx), Some(cy), Some(r)) = (
                            get_num(&item.named_args, "cx"),
                            get_num(&item.named_args, "cy"),
                            get_num(&item.named_args, "r"),
                        ) {
                            Some(CircleTarget {
                                center: [cx, cy],
                                radius: r,
                                sweep: None,
                            })
                        } else {
                            None
                        }
                    }
                };

                let Some(circle) = circle_opt else {
                    continue;
                };
                let center = circle.center;
                let r = circle.radius;
                if r <= GEOM_EPS {
                    diagnostics.push(make_diag(
                        DiagnosticCode::Clearance,
                        Severity::Error,
                        Some(dim_id),
                        &item.provenance,
                        String::from("dim_rad() target has zero or non-positive radius."),
                        Some(r),
                        Some(GEOM_EPS),
                        Some(String::from("Specify a strictly positive radius.")),
                    ));
                    continue;
                }

                // Resolve leader angle, defaulting to arc sweep midpoint and validating explicit angles.
                let angle_deg = match get_num(&item.named_args, "angle") {
                    Some(explicit_angle) => {
                        if let Some((start_deg, end_deg, ccw)) = circle.sweep
                            && !angle_on_world_arc_tol(
                                explicit_angle,
                                start_deg,
                                end_deg,
                                ccw,
                                1e-4,
                            )
                        {
                            diagnostics.push(make_diag(
                                DiagnosticCode::Clearance,
                                Severity::Error,
                                Some(dim_id),
                                &item.provenance,
                                format!(
                                    "dim_rad() explicit angle={explicit_angle:.2}° lies outside arc sweep ({start_deg:.2}° -> {end_deg:.2}°, {}).",
                                    if ccw { "CCW" } else { "CW" }
                                ),
                                Some(explicit_angle),
                                None,
                                Some(String::from(
                                    "Choose an angle within the arc's angular sweep or omit angle= to target the arc midpoint.",
                                )),
                            ));
                            continue;
                        }
                        explicit_angle
                    }
                    None => match circle.sweep {
                        Some((start_deg, end_deg, ccw)) => {
                            let sweep = world_arc_sweep_deg(start_deg, end_deg, ccw);
                            if ccw {
                                start_deg + 0.5 * sweep
                            } else {
                                start_deg - 0.5 * sweep
                            }
                        }
                        None => 45.0,
                    },
                };

                let diameter = get_bool(&item.named_args, "diameter").unwrap_or(false);
                let expected = if diameter { 2.0 * r } else { r };
                let default_label = if diameter {
                    format!("Ø{}", format_dim_value(2.0 * r, &diagram.units))
                } else {
                    format!("R{}", format_dim_value(r, &diagram.units))
                };

                if let Some(explicit_val) = get_num(&item.named_args, "value") {
                    let tol = (expected * 1e-4).max(1e-3);
                    if (explicit_val - expected).abs() > tol {
                        diagnostics.push(make_diag(
                            DiagnosticCode::EvidenceCompleteness,
                            Severity::Error,
                            Some(dim_id.clone()),
                            &item.provenance,
                            format!(
                                "dim_rad() explicit value={explicit_val:.3} contradicts geometric {} {expected:.3}.",
                                if diameter { "diameter" } else { "radius" }
                            ),
                            Some(explicit_val),
                            Some(expected),
                            Some(format!(
                                "Update value to {expected:.3} or omit value= to derive it from geometry."
                            )),
                        ));
                    }
                }

                let label = if let Some(lbl) = get_str(&item.named_args, "label") {
                    if let Some((prefix, parsed_val, tol)) =
                        parse_numeric_dim_label(lbl, &diagram.units)
                    {
                        if diameter && prefix == DimLabelPrefix::Radius {
                            diagnostics.push(make_diag(
                                DiagnosticCode::EvidenceCompleteness,
                                Severity::Error,
                                Some(dim_id.clone()),
                                &item.provenance,
                                format!(
                                    "dim_rad() with diameter=true cannot use radius prefix in label `{lbl}`."
                                ),
                                Some(parsed_val),
                                Some(2.0 * r),
                                Some(format!(
                                    "Use a diameter label such as `{default_label}` or set diameter=false."
                                )),
                            ));
                        } else if !diameter && prefix == DimLabelPrefix::Diameter {
                            diagnostics.push(make_diag(
                                DiagnosticCode::EvidenceCompleteness,
                                Severity::Error,
                                Some(dim_id.clone()),
                                &item.provenance,
                                format!(
                                    "dim_rad() with diameter=false cannot use diameter prefix in label `{lbl}`."
                                ),
                                Some(parsed_val),
                                Some(r),
                                Some(format!(
                                    "Set diameter=true or use a radius label such as `{default_label}`."
                                )),
                            ));
                        } else if (parsed_val - expected).abs() > tol {
                            diagnostics.push(make_diag(
                                DiagnosticCode::EvidenceCompleteness,
                                Severity::Error,
                                Some(dim_id.clone()),
                                &item.provenance,
                                format!(
                                    "dim_rad() numeric label `{lbl}` ({parsed_val:.3}) contradicts geometric {} {expected:.3}.",
                                    if diameter { "diameter" } else { "radius" }
                                ),
                                Some(parsed_val),
                                Some(expected),
                                Some(format!(
                                    "Change label to `{default_label}` or update the hole/arc radius."
                                )),
                            ));
                        }
                    }
                    lbl.to_owned()
                } else {
                    default_label
                };

                let rad_key = (
                    quant_coord(center[0]),
                    quant_coord(center[1]),
                    quant_coord(r),
                );
                if !seen_radial.insert(rad_key) {
                    diagnostics.push(make_diag(
                        DiagnosticCode::DataInkHygiene,
                        Severity::Warning,
                        Some(dim_id.clone()),
                        &item.provenance,
                        format!(
                            "Redundant duplicate radial dimension `{dim_id}` on circle at [{:.1}, {:.1}] (R{}).",
                            center[0],
                            center[1],
                            format_dim_value(r, &diagram.units)
                        ),
                        None,
                        None,
                        Some(String::from(
                            "Remove the duplicate dim_rad() to avoid over-dimensioning the bore.",
                        )),
                    ));
                }

                let angle_rad = angle_deg.to_radians();
                let (kind, p0, p1) = if diameter {
                    (
                        DimensionKind::Diameter,
                        [
                            center[0] - r * angle_rad.cos(),
                            center[1] - r * angle_rad.sin(),
                        ],
                        [
                            center[0] + r * angle_rad.cos(),
                            center[1] + r * angle_rad.sin(),
                        ],
                    )
                } else {
                    (
                        DimensionKind::Radial,
                        center,
                        [
                            center[0] + r * angle_rad.cos(),
                            center[1] + r * angle_rad.sin(),
                        ],
                    )
                };
                let world_offset =
                    get_num(&item.named_args, "offset").unwrap_or(default_rad_offset);
                let layer = get_str(&item.named_args, "layer")
                    .unwrap_or("DIMS")
                    .to_owned();
                world_dims.push(WorldDim {
                    id: dim_id,
                    layer,
                    kind,
                    p0,
                    p1,
                    world_offset,
                    label,
                    prov: item.provenance.clone(),
                });
            }
            _ => {}
        }
    }

    // 6. Compute world bounds for auto-fit canvas calculation.
    let mut wb = WorldBounds::default();
    for p in &projections {
        wb.include_point([p.placed_x, p.placed_y]);
        wb.include_point([p.placed_x + p.placed_w, p.placed_y + p.placed_h]);
        for (pts, _) in &p.polylines_world {
            for &pt in pts {
                wb.include_point(pt);
            }
        }
    }
    for poly in &polys {
        for &pt in &poly.points {
            wb.include_point(pt);
        }
        for &pt in &poly.sampled_boundary {
            wb.include_point(pt);
        }
    }
    for arc in &arcs {
        wb.include_circle([arc.cx, arc.cy], arc.r);
    }
    for hole in &holes {
        wb.include_circle([hole.cx, hole.cy], hole.r);
    }
    for ln in &centerline_lines {
        wb.include_point(ln.p0);
        wb.include_point(ln.p1);
    }
    for dim in &world_dims {
        wb.include_point(dim.p0);
        wb.include_point(dim.p1);
        match dim.kind {
            DimensionKind::Linear => {
                let len = dist2d(dim.p0, dim.p1).max(GEOM_EPS);
                let ux = (dim.p1[0] - dim.p0[0]) / len;
                let uy = (dim.p1[1] - dim.p0[1]) / len;
                let nx = -uy;
                let ny = ux;
                wb.include_point([
                    dim.p0[0] + nx * dim.world_offset,
                    dim.p0[1] + ny * dim.world_offset,
                ]);
                wb.include_point([
                    dim.p1[0] + nx * dim.world_offset,
                    dim.p1[1] + ny * dim.world_offset,
                ]);
            }
            DimensionKind::Radial | DimensionKind::Diameter => {
                let len = dist2d(dim.p0, dim.p1).max(GEOM_EPS);
                let ux = (dim.p1[0] - dim.p0[0]) / len;
                let uy = (dim.p1[1] - dim.p0[1]) / len;
                let ext = dim.world_offset.abs();
                wb.include_point([dim.p1[0] + ux * ext, dim.p1[1] + uy * ext]);
            }
        }
    }

    let mut frame = build_cad_frame(&diagram, &wb, tokens);

    // 7. Lower all primitives into Y-down render-space `SceneGraphic`s & `SceneNode`s.
    let (mut scene_nodes, mut graphics) = lower_cad_scene(
        frame,
        tokens,
        fonts,
        &projections,
        &hatch_lines,
        &polys,
        &arcs,
        &holes,
        &centerline_lines,
        &world_dims,
        &callout_nodes,
    )?;

    // 7i. Ink-aware auto-fit expansion when `sheet` is absent and one or both canvas axes are automatic.
    let has_sheet = diagram.sheet.as_deref().and_then(sheet_size_mm).is_some();
    let auto_x = !has_sheet && diagram.canvas_w.is_none();
    let auto_y = !has_sheet && diagram.canvas_h.is_none();
    if auto_x || auto_y {
        let mut graphic_ink: Option<Rect2D> = None;
        for g in &graphics {
            if let Some(r) =
                sculta_scene2d::measure_graphic_ink_bounds(g, &diagram.units, Some(fonts))
            {
                graphic_ink = Some(match graphic_ink {
                    Some(prev) => Rect2D::new(
                        prev.x0.min(r.x0),
                        prev.y0.min(r.y0),
                        prev.x1.max(r.x1),
                        prev.y1.max(r.y1),
                    ),
                    None => r,
                });
            }
        }
        let mut callout_max_w = 0.0_f64;
        let mut callout_max_y1 = 0.0_f64;
        let mut has_callouts = false;
        for n in &scene_nodes {
            match n.kind {
                NodeKind::Projection => {
                    graphic_ink = Some(match graphic_ink {
                        Some(prev) => Rect2D::new(
                            prev.x0.min(n.rect.x0),
                            prev.y0.min(n.rect.y0),
                            prev.x1.max(n.rect.x1),
                            prev.y1.max(n.rect.y1),
                        ),
                        None => n.rect,
                    });
                }
                NodeKind::Callout => {
                    has_callouts = true;
                    callout_max_w = callout_max_w.max(n.rect.x1 - n.rect.x0);
                    callout_max_y1 = callout_max_y1.max(n.rect.y1);
                }
                _ => {}
            }
        }

        let pad = frame.canvas_pad;
        let safe_margin = 4.0;
        let mut updated = frame;

        if auto_x {
            let (need_left, w_for_graphics) = match graphic_ink {
                Some(r) => {
                    let nl = (pad + safe_margin - r.x0).max(0.0);
                    (nl, r.x1 + nl + pad + safe_margin)
                }
                None => (0.0, 0.0),
            };
            let w_for_callouts = if has_callouts {
                2.0 * pad + callout_max_w + 16.0
            } else {
                0.0
            };
            let new_w = frame.scene_w.max(w_for_graphics).max(w_for_callouts);
            if new_w.is_finite() && need_left.is_finite() {
                updated.scene_w = new_w;
                updated.origin_x = frame.origin_x + need_left / frame.unit_scale;
            }
        }
        if auto_y {
            let (need_top, h_for_graphics) = match graphic_ink {
                Some(r) => {
                    let nt = (pad + safe_margin - r.y0).max(0.0);
                    (nt, r.y1 + nt + pad + safe_margin)
                }
                None => (0.0, 0.0),
            };
            let h_for_callouts = if has_callouts {
                callout_max_y1 + pad + safe_margin
            } else {
                0.0
            };
            let new_h = frame.scene_h.max(h_for_graphics).max(h_for_callouts);
            if new_h.is_finite() && need_top.is_finite() {
                updated.scene_h = new_h;
                updated.origin_y =
                    frame.origin_y + ((new_h - frame.scene_h) - need_top) / frame.unit_scale;
            }
        }

        let frame_changed = (updated.scene_w - frame.scene_w).abs() > 1e-6
            || (updated.scene_h - frame.scene_h).abs() > 1e-6
            || (updated.origin_x - frame.origin_x).abs() > 1e-9
            || (updated.origin_y - frame.origin_y).abs() > 1e-9;
        if frame_changed {
            frame = updated;
            (scene_nodes, graphics) = lower_cad_scene(
                frame,
                tokens,
                fonts,
                &projections,
                &hatch_lines,
                &polys,
                &arcs,
                &holes,
                &centerline_lines,
                &world_dims,
                &callout_nodes,
            )?;
        }
    }

    // Sort graphics deterministically by id.
    graphics.sort_by(|a, b| a.id().cmp(b.id()));
    scene_nodes.sort_by(|a, b| a.id.cmp(&b.id));

    let scene = Scene2D {
        units: diagram.units.clone(),
        unit_scale: frame.unit_scale,
        world_origin: Some([frame.origin_x, frame.origin_y]),
        width: frame.scene_w,
        height: frame.scene_h,
        canvas_pad: frame.canvas_pad,
        theme: diagram.theme,
        title: None,
        nodes: scene_nodes,
        edges: Vec::new(),
        labels: Vec::new(),
        graphics,
    };

    diagnostics.extend(sculta_scene2d::lint_scene_with_fonts(&scene, Some(fonts)));
    diagnostics.extend(check_inventory_parity(
        &diagram.declared_node_ids,
        &diagram.valid_declared_edges,
        &scene,
    ));

    let report = build_lint_report(diagnostics, cfg.strict, cfg.elapsed_ms);
    Ok(CompileOutput {
        diagram,
        scene: Some(scene),
        report,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use sculta_core::host::{AssetError, AssetStore, MemoryAssetStore};
    use sculta_core::lint::{DiagnosticCode, Severity};
    use sculta_core::mcp::ExitCode;
    use sculta_core::meta::{BoundsMeta, ProducerMeta, SCHEMA_VERSION, ScultaMeta, SemanticAnchor};
    use sculta_scene2d::{
        DimensionKind, FontRegistry, SceneGraphic, parse_dxf_summary, render_dxf, render_png_proof,
        render_svg,
    };

    use crate::{CompileConfig, compile_source, compile_source_with_assets, topic_reference};

    struct CountingAssetStore<'a> {
        inner: &'a dyn AssetStore,
        read_bytes_calls: AtomicUsize,
        read_sidecar_calls: AtomicUsize,
    }

    impl<'a> CountingAssetStore<'a> {
        fn new(inner: &'a dyn AssetStore) -> Self {
            Self {
                inner,
                read_bytes_calls: AtomicUsize::new(0),
                read_sidecar_calls: AtomicUsize::new(0),
            }
        }
    }

    impl AssetStore for CountingAssetStore<'_> {
        fn read_bytes(&self, rel_path: &str) -> Result<Vec<u8>, AssetError> {
            self.read_bytes_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.read_bytes(rel_path)
        }

        fn read_sidecar_json(&self, rel_path: &str) -> Result<Option<String>, AssetError> {
            self.read_sidecar_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.read_sidecar_json(rel_path)
        }
    }

    #[derive(Debug, Default)]
    struct RawDxfEntity {
        kind: String,
        pairs: Vec<(String, String)>,
    }

    impl RawDxfEntity {
        fn f64_group(&self, code: &str) -> Option<f64> {
            self.pairs
                .iter()
                .find(|(c, _)| c == code)
                .and_then(|(_, v)| v.parse::<f64>().ok())
        }

        fn i32_group(&self, code: &str) -> Option<i32> {
            self.pairs
                .iter()
                .find(|(c, _)| c == code)
                .and_then(|(_, v)| v.parse::<i32>().ok())
        }

        fn str_group(&self, code: &str) -> Option<&str> {
            self.pairs
                .iter()
                .find(|(c, _)| c == code)
                .map(|(_, v)| v.as_str())
        }

        fn lwpolyline_vertices(&self) -> Vec<[f64; 2]> {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for (c, v) in &self.pairs {
                if c == "10"
                    && let Ok(x) = v.parse::<f64>()
                {
                    xs.push(x);
                } else if c == "20"
                    && let Ok(y) = v.parse::<f64>()
                {
                    ys.push(y);
                }
            }
            xs.into_iter().zip(ys).map(|(x, y)| [x, y]).collect()
        }
    }

    /// Parses all entities in the ENTITIES section of a DXF string.
    fn parse_dxf_modelspace_entities(dxf: &str) -> Vec<RawDxfEntity> {
        let lines: Vec<&str> = dxf.lines().collect();
        let mut out = Vec::new();
        let mut in_entities = false;
        let mut i = 0;
        while i + 1 < lines.len() {
            let code = lines[i].trim();
            let val = lines[i + 1].trim();
            if code == "0" && val == "SECTION" && i + 3 < lines.len() {
                if lines[i + 2].trim() == "2" && lines[i + 3].trim() == "ENTITIES" {
                    in_entities = true;
                    i += 4;
                    continue;
                }
            } else if code == "0" && val == "ENDSEC" && in_entities {
                break;
            } else if in_entities && code == "0" {
                let mut ent = RawDxfEntity {
                    kind: val.to_owned(),
                    pairs: Vec::new(),
                };
                i += 2;
                while i + 1 < lines.len() && lines[i].trim() != "0" {
                    ent.pairs
                        .push((lines[i].trim().to_owned(), lines[i + 1].trim().to_owned()));
                    i += 2;
                }
                out.push(ent);
                continue;
            }
            i += 2;
        }
        out
    }

    fn test_fonts() -> FontRegistry {
        FontRegistry::from_slices([
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf")
                .as_slice(),
        ])
    }

    fn sample_projection_svg() -> Vec<u8> {
        br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40" width="80" height="40">
  <g transform="translate(0, 0)">
    <rect x="0" y="0" width="80" height="40" fill="none" stroke="#000"/>
    <circle cx="20" cy="20" r="5" fill="none" stroke="#000"/>
    <circle cx="60" cy="20" r="5" fill="none" stroke="#000"/>
    <path d="M 0 10 L 80 10" fill="none" stroke="#000"/>
  </g>
</svg>"##
            .to_vec()
    }

    fn sample_projection_meta() -> Vec<u8> {
        let mut anchors = BTreeMap::new();
        anchors.insert(
            String::from("bore_a"),
            SemanticAnchor {
                bbox: [15.0, 15.0, 25.0, 25.0],
                center: Some([20.0, 20.0]),
                ports: BTreeMap::new(),
            },
        );
        anchors.insert(
            String::from("bore_b"),
            SemanticAnchor {
                bbox: [55.0, 15.0, 65.0, 25.0],
                center: Some([60.0, 20.0]),
                ports: BTreeMap::new(),
            },
        );
        let meta = ScultaMeta {
            schema_version: String::from(SCHEMA_VERSION),
            producer: ProducerMeta {
                tool: String::from("sculta"),
                version: String::from("0.1.0"),
                source_sha256: String::from(
                    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                ),
            },
            artifact_path: String::from("bracket.svg"),
            format: String::from("svg"),
            units: String::from("mm"),
            bounds: Some(BoundsMeta {
                width: 80.0,
                height: 40.0,
                intrinsic_px: None,
            }),
            semantic_anchors: anchors,
            palette_tokens: BTreeMap::new(),
            safe_zones: Vec::new(),
            timing_cues: Vec::new(),
            keepouts_3d: Vec::new(),
            document_version: None,
        };
        meta.to_json_string()
            .expect("serialize sample meta")
            .into_bytes()
    }

    #[test]
    fn recipe_pack_cad2d_is_clean_deterministic_and_roundtrips_svg_png_dxf() {
        let fonts = test_fonts();
        let topic = topic_reference("pack:cad2d").expect("pack:cad2d topic");
        let recipe = topic["recipe"].as_str().expect("recipe string");

        let out_a = compile_source(recipe, &fonts, CompileConfig::default())
            .expect("RECIPE_PACK_CAD2D compiles");
        let out_b = compile_source(recipe, &fonts, CompileConfig::default())
            .expect("repeat compile succeeds");

        assert!(
            out_a.report.ok && out_a.report.is_clean(),
            "RECIPE_PACK_CAD2D must compile with 0 errors and 0 warnings, got errors={:?} warnings={:?}",
            out_a.report.errors,
            out_a.report.warnings
        );
        assert_eq!(out_a.exit_code(), ExitCode::Success);

        let scene_a = out_a.scene.expect("scene present");
        let scene_b = out_b.scene.expect("scene present");
        let svg_a = render_svg(&scene_a);
        let svg_b = render_svg(&scene_b);
        assert_eq!(svg_a, svg_b, "SVG must be byte-identical across runs");
        assert!(svg_a.contains("data-sculta-units=\"mm\""));

        let (png, w, h) = render_png_proof(&scene_a, &fonts, 512).expect("PNG proof renders");
        assert!(w > 0 && h > 0);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        // Verify linear dimension offset=-12 sits strictly BELOW y=0 in SVG (larger render Y)
        // AND strictly BELOW y=0 in DXF (smaller Y-up world Y).
        let lin_dim = scene_a
            .graphics
            .iter()
            .find_map(|g| match g {
                SceneGraphic::Dimension {
                    kind: DimensionKind::Linear,
                    p0,
                    p1,
                    offset,
                    ..
                } => Some((*p0, *p1, *offset)),
                _ => None,
            })
            .expect("linear dimension graphic present");
        // In Y-down render space, positive offset moves p0->p1 (+X) along normal (0, +1) = DOWN.
        assert!(
            lin_dim.2 > 0.0,
            "offset=-12 on horizontal [0,0]->[100,0] must map to positive Y-down render offset, got {}",
            lin_dim.2
        );
        assert!((lin_dim.0[1] - lin_dim.1[1]).abs() < 1e-6);

        let dxf = render_dxf(&scene_a).expect("DXF renders cleanly");
        let summary = parse_dxf_summary(&dxf).expect("DXF summary parses");
        assert_eq!(summary.acad_version, "AC1024");
        assert_eq!(summary.insunits, 4);
        assert_eq!(summary.entity_counts.get("ARC"), Some(&4));
        assert_eq!(summary.entity_counts.get("CIRCLE"), Some(&1));
        assert_eq!(summary.entity_counts.get("DIMENSION"), Some(&2));
        assert!(summary.layers.contains("OUTLINE"));
        assert!(summary.layers.contains("HOLES"));
        assert!(summary.layers.contains("CENTERLINE"));
        assert!(summary.layers.contains("HATCH"));
        assert!(summary.layers.contains("DIMS"));

        // Verify in DXF that the linear DIMENSION def_point Y (group 20) < measured endpoint Y (group 23).
        let lines: Vec<&str> = dxf.lines().collect();
        let mut found_lin_dim_in_dxf = false;
        let mut idx = 0;
        while idx + 1 < lines.len() {
            if lines[idx] == "0" && lines[idx + 1] == "DIMENSION" {
                let mut g20 = None;
                let mut g23 = None;
                let mut g42 = None;
                let mut g70 = None;
                let mut j = idx + 2;
                while j + 1 < lines.len() && lines[j] != "0" {
                    match lines[j] {
                        "20" => g20 = lines[j + 1].parse::<f64>().ok(),
                        "23" => g23 = lines[j + 1].parse::<f64>().ok(),
                        "42" => g42 = lines[j + 1].parse::<f64>().ok(),
                        "70" => g70 = lines[j + 1].parse::<i32>().ok(),
                        _ => {}
                    }
                    j += 2;
                }
                if g70 == Some(33) {
                    let def_y = g20.expect("linear dim group 20");
                    let ext_y = g23.expect("linear dim group 23");
                    let meas = g42.expect("linear dim group 42");
                    assert!(
                        def_y < ext_y - 11.9 && def_y > ext_y - 12.1,
                        "DXF linear dim def_y ({def_y}) must be 12 mm below ext_y ({ext_y})"
                    );
                    assert!(
                        (meas - 100.0).abs() < 1e-3,
                        "DXF linear dim measurement must be 100.0, got {meas}"
                    );
                    found_lin_dim_in_dxf = true;
                }
                idx = j;
                continue;
            }
            idx += 2;
        }
        assert!(found_lin_dim_in_dxf, "expected linear DIMENSION in DXF");
    }

    #[test]
    fn open_contour_and_self_intersecting_bowtie_fail_layer1() {
        let fonts = test_fonts();

        let src_open = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [50, 0]], closed=true)
"#;
        let out_open = compile_source(src_open, &fonts, CompileConfig::default()).expect("compile");
        assert_eq!(out_open.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_open.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected && d.severity == Severity::Error
            })
        );

        let src_collinear = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [25, 0], [50, 0]], closed=true)
"#;
        let out_col =
            compile_source(src_collinear, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_col.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected && d.severity == Severity::Error
            })
        );

        let src_bowtie = r#"
pack("cad2d")
units("mm")
bowtie = poly(points=[[0, 0], [50, 50], [50, 0], [0, 50]], closed=true)
"#;
        let out_bow =
            compile_source(src_bowtie, &fonts, CompileConfig::default()).expect("compile");
        assert_eq!(out_bow.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_bow
                .report
                .errors
                .iter()
                .any(|d| { d.code == DiagnosticCode::Collision && d.severity == Severity::Error })
        );
    }

    #[test]
    fn hole_outside_breaching_thin_wall_and_hole_hole_checks() {
        let fonts = test_fonts();

        // Hole outside contour -> CLIPPING.
        let src_out = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [80, 0], [80, 50], [0, 50]], closed=true)
h = hole(cx=100, cy=25, d=10)
centerline(h)
"#;
        let out_out = compile_source(src_out, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_out.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("h")
            })
        );

        // Hole breaching profile edge -> CLIPPING.
        let src_breach = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [80, 0], [80, 50], [0, 50]], closed=true)
h = hole(cx=3, cy=25, d=10)
centerline(h)
"#;
        let out_breach =
            compile_source(src_breach, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_breach.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("h")
            })
        );

        // Thin wall < default 1.5 mm -> CLEARANCE.
        let src_thin = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [80, 0], [80, 50], [0, 50]], closed=true)
h = hole(cx=6, cy=25, d=10)
centerline(h)
"#;
        let out_thin = compile_source(src_thin, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_thin.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clearance && d.target.as_deref() == Some("h")
            })
        );

        // Hole-hole overlap -> COLLISION.
        let src_overlap = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [80, 0], [80, 50], [0, 50]], closed=true)
h1 = hole(cx=30, cy=25, d=12)
h2 = hole(cx=38, cy=25, d=12)
centerline(h1)
centerline(h2)
"#;
        let out_overlap =
            compile_source(src_overlap, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_overlap
                .report
                .errors
                .iter()
                .any(|d| { d.code == DiagnosticCode::Collision && d.severity == Severity::Error })
        );

        // Hole-hole thin web (< 1.5 mm) -> CLEARANCE.
        let src_web = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [80, 0], [80, 50], [0, 50]], closed=true)
h1 = hole(cx=30, cy=25, d=10)
h2 = hole(cx=41, cy=25, d=10)
centerline(h1)
centerline(h2)
"#;
        let out_web = compile_source(src_web, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_web
                .report
                .errors
                .iter()
                .any(|d| { d.code == DiagnosticCode::Clearance && d.severity == Severity::Error })
        );
    }

    #[test]
    fn fillets_emit_arcs_and_reject_oversized_radius() {
        let fonts = test_fonts();

        // Inline uniform fillet -> 4 Arcs.
        let src_inline = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [80, 0], [80, 40], [0, 40]], closed=true, fillet=4)
"#;
        let out_inline =
            compile_source(src_inline, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_inline.report.is_clean(),
            "report: {:?}",
            out_inline.report
        );
        let scene_inline = out_inline.scene.expect("scene");
        let arc_count = scene_inline
            .graphics
            .iter()
            .filter(|g| matches!(g, SceneGraphic::Arc { .. }))
            .count();
        assert_eq!(arc_count, 4);

        // Standalone fillet on single vertex -> 1 Arc.
        let src_single = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [80, 0], [80, 40], [0, 40]], closed=true)
fillet(target=plate, r=4, vertex=0)
"#;
        let out_single =
            compile_source(src_single, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_single.report.is_clean(),
            "report: {:?}",
            out_single.report
        );
        let scene_single = out_single.scene.expect("scene");
        let single_arcs = scene_single
            .graphics
            .iter()
            .filter(|g| matches!(g, SceneGraphic::Arc { .. }))
            .count();
        assert_eq!(single_arcs, 1);

        // Oversized fillet r > 0.5 * min_edge (25 > 0.5 * 40 = 20) -> Layer 1 Clearance/Overconstrained.
        let src_big = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [80, 0], [80, 40], [0, 40]], closed=true, fillet=25)
"#;
        let out_big = compile_source(src_big, &fonts, CompileConfig::default()).expect("compile");
        assert_eq!(out_big.exit_code(), ExitCode::StrictLintFailure);
        assert!(out_big.report.errors.iter().any(|d| {
            matches!(
                d.code,
                DiagnosticCode::Clearance | DiagnosticCode::Overconstrained
            ) && d.severity == Severity::Error
        }));
    }

    #[test]
    fn arc_yup_angles_roundtrip_into_dxf() {
        let fonts = test_fonts();
        let src = r#"
pack("cad2d")
units("mm")
a = arc(cx=40, cy=30, r=20, start=30, end=150, ccw=true)
"#;
        let out = compile_source(src, &fonts, CompileConfig::default()).expect("compile");
        assert!(out.report.is_clean(), "report: {:?}", out.report);
        let scene = out.scene.expect("scene");
        let dxf = render_dxf(&scene).expect("DXF");
        let lines: Vec<&str> = dxf.lines().collect();
        let mut found = false;
        let mut i = 0;
        while i + 1 < lines.len() {
            if lines[i] == "0" && lines[i + 1] == "ARC" {
                let mut g50 = None;
                let mut g51 = None;
                let mut j = i + 2;
                while j + 1 < lines.len() && lines[j] != "0" {
                    if lines[j] == "50" {
                        g50 = lines[j + 1].parse::<f64>().ok();
                    } else if lines[j] == "51" {
                        g51 = lines[j + 1].parse::<f64>().ok();
                    }
                    j += 2;
                }
                let start = g50.expect("DXF ARC group 50");
                let end = g51.expect("DXF ARC group 51");
                assert!((start - 30.0).abs() < 1e-4, "expected 30°, got {start}");
                assert!((end - 150.0).abs() < 1e-4, "expected 150°, got {end}");
                found = true;
                break;
            }
            i += 2;
        }
        assert!(found, "expected ARC entity in DXF");
    }

    #[test]
    fn hatch_ansi31_and_cross_clip_around_holes_and_reject_open_target() {
        let fonts = test_fonts();

        let src_ok = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [60, 0], [60, 40], [0, 40]], closed=true)
bore = hole(cx=30, cy=20, d=16)
centerline(bore)
hatch(target=plate, pattern="cross", spacing=5)
"#;
        let out_ok = compile_source(src_ok, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_ok.report.is_clean(), "report: {:?}", out_ok.report);
        let scene = out_ok.scene.expect("scene");

        // Find bore circle in render space and verify NO hatch line segment enters its interior.
        let (bc, br) = scene
            .graphics
            .iter()
            .find_map(|g| match g {
                SceneGraphic::Circle {
                    center,
                    radius,
                    layer,
                    ..
                } if layer == "HOLES" => Some((*center, *radius)),
                _ => None,
            })
            .expect("hole circle");

        let hatch_lines: Vec<([f64; 2], [f64; 2])> = scene
            .graphics
            .iter()
            .filter_map(|g| match g {
                SceneGraphic::Line { p0, p1, layer, .. } if layer == "HATCH" => Some((*p0, *p1)),
                _ => None,
            })
            .collect();
        assert!(hatch_lines.len() >= 20, "expected cross hatch lines");
        for (p0, p1) in hatch_lines {
            let mid = [(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5];
            let d = (mid[0] - bc[0]).hypot(mid[1] - bc[1]);
            assert!(
                d >= br - 1.0,
                "hatch segment midpoint entered hole interior (dist={d:.2} < r={br:.2})"
            );
        }

        // Open target -> UNCONNECTED.
        let src_bad = r#"
pack("cad2d")
units("mm")
open_p = poly(points=[[0, 0], [60, 0], [60, 40]], closed=false)
hatch(target=open_p, pattern="ansi31", spacing=5)
"#;
        let out_bad = compile_source(src_bad, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_bad.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected && d.severity == Severity::Error
            })
        );
    }

    #[test]
    fn sheet_margin_overflow_at_1_to_1_fits_cleanly_at_1_to_2() {
        let fonts = test_fonts();

        let src_1_1 = r#"
pack("cad2d")
units("mm")
canvas(sheet="A4", scale="1:1")
beam = poly(points=[[0, 0], [300, 0], [300, 60], [0, 60]], closed=true)
"#;
        let out_1_1 = compile_source(src_1_1, &fonts, CompileConfig::default()).expect("compile");
        assert_eq!(out_1_1.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_1_1
                .report
                .errors
                .iter()
                .any(|d| { d.code == DiagnosticCode::Clipping && d.severity == Severity::Error })
        );

        let src_1_2 = r#"
pack("cad2d")
units("mm")
canvas(sheet="A4", scale="1:2")
beam = poly(points=[[0, 0], [300, 0], [300, 60], [0, 60]], closed=true)
"#;
        let out_1_2 = compile_source(src_1_2, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_1_2.report.is_clean(),
            "300 mm part must fit cleanly on A4 at 1:2, got {:?}",
            out_1_2.report
        );
    }

    #[test]
    fn contradictory_dims_duplicate_dims_and_missing_centerline_lints() {
        let fonts = test_fonts();

        let src_val_err = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [100, 0], [100, 50], [0, 50]], closed=true)
dim_linear(from=[0, 0], to=[100, 0], offset=-10, value=95.0)
"#;
        let out_val =
            compile_source(src_val_err, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_val.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness && d.severity == Severity::Error
        }));

        let src_lbl_err = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [100, 0], [100, 50], [0, 50]], closed=true)
dim_linear(from=[0, 0], to=[100, 0], offset=-10, label="99.0")
"#;
        let out_lbl =
            compile_source(src_lbl_err, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_lbl.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness && d.severity == Severity::Error
        }));

        // Duplicate dim -> Layer 2 DataInkHygiene warning; hole without centerline -> Layer 2 EvidenceCompleteness warning.
        let src_warns = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [100, 0], [100, 50], [0, 50]], closed=true)
bore = hole(cx=50, cy=25, d=10)
dim_linear(from=[0, 0], to=[100, 0], offset=-10, label="100.0")
dim_linear(from=[100, 0], to=[0, 0], offset=10, label="100.0")
"#;
        let out_warns =
            compile_source(src_warns, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_warns.report.ok,
            "warnings alone must keep report.ok=true"
        );
        assert!(out_warns.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::DataInkHygiene && d.severity == Severity::Warning
        }));
        assert!(out_warns.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness
                && d.severity == Severity::Warning
                && d.target.as_deref() == Some("bore")
        }));
    }

    #[test]
    fn import_proj_valid_sidecar_anchors_and_security_integrity_rejections() {
        let fonts = test_fonts();
        let mut store = MemoryAssetStore::new();
        store
            .insert("parts/bracket.svg", sample_projection_svg())
            .expect("insert svg");
        store
            .insert(
                "parts/bracket.svg.sculta-meta.json",
                sample_projection_meta(),
            )
            .expect("insert meta");
        store
            .insert("parts/malformed.svg", b"<svg><rect></svg>".to_vec())
            .expect("insert malformed");
        store
            .insert("parts/corrupt_meta.svg", sample_projection_svg())
            .expect("insert svg for corrupt meta");
        store
            .insert(
                "parts/corrupt_meta.svg.sculta-meta.json",
                b"{not-valid-json".to_vec(),
            )
            .expect("insert corrupt meta");

        // Valid projection + sidecar anchors dimensioned cleanly!
        let src_ok = r#"
pack("cad2d")
units("mm")
canvas(sheet="A4", scale="1:1")
p = import_proj("parts/bracket.svg", role="elevation", x=10, y=10)
dim_linear(from=p.bore_a, to=p.bore_b, offset=-15, label="40.0")
"#;
        let out_ok = compile_source_with_assets(src_ok, &fonts, &store, CompileConfig::default())
            .expect("valid import_proj compiles");
        assert!(
            out_ok.report.is_clean(),
            "valid import_proj must be clean, got errors={:?} warnings={:?}",
            out_ok.report.errors,
            out_ok.report.warnings
        );
        let scene_ok = out_ok.scene.expect("scene");
        assert!(
            scene_ok
                .nodes
                .iter()
                .any(|n| n.id == "p" && n.ports.contains_key("bore_a"))
        );
        assert!(scene_ok.graphics.iter().any(|g| g.layer() == "PROJECTION"));

        // Missing asset -> AssetIntegrity.
        let src_missing = r#"
pack("cad2d")
units("mm")
p = import_proj("parts/does_not_exist.svg", x=0, y=0)
"#;
        let out_missing =
            compile_source_with_assets(src_missing, &fonts, &store, CompileConfig::default())
                .expect("missing returns CompileOutput");
        assert_eq!(out_missing.exit_code(), ExitCode::StrictLintFailure);
        assert!(out_missing.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
        }));

        // Path traversal `../escape.svg` -> AssetIntegrity.
        let src_escape = r#"
pack("cad2d")
units("mm")
import_proj("../escape.svg", role="plan", x=0, y=0)
"#;
        let out_escape =
            compile_source_with_assets(src_escape, &fonts, &store, CompileConfig::default())
                .expect("traversal returns CompileOutput");
        assert_eq!(out_escape.exit_code(), ExitCode::StrictLintFailure);
        assert!(out_escape.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
        }));

        // Malformed SVG -> AssetIntegrity.
        let src_malformed = r#"
pack("cad2d")
units("mm")
p = import_proj("parts/malformed.svg", x=0, y=0)
"#;
        let out_malformed =
            compile_source_with_assets(src_malformed, &fonts, &store, CompileConfig::default())
                .expect("malformed svg returns CompileOutput");
        assert_eq!(out_malformed.exit_code(), ExitCode::StrictLintFailure);
        assert!(out_malformed.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
        }));

        // Corrupt sidecar -> AssetIntegrity.
        let src_corrupt = r#"
pack("cad2d")
units("mm")
p = import_proj("parts/corrupt_meta.svg", x=0, y=0)
"#;
        let out_corrupt =
            compile_source_with_assets(src_corrupt, &fonts, &store, CompileConfig::default())
                .expect("corrupt sidecar returns CompileOutput");
        assert_eq!(out_corrupt.exit_code(), ExitCode::StrictLintFailure);
        assert!(out_corrupt.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
        }));
    }

    #[test]
    fn inches_and_px_units_compile_cleanly() {
        let fonts = test_fonts();

        let src_in = r#"
pack("cad2d")
units("in")
canvas(sheet="Letter", scale="1:1")
plate = poly(points=[[0, 0], [4, 0], [4, 2.5], [0, 2.5]], closed=true, fillet=0.25)
bore = hole(cx=1.25, cy=1.25, d=0.5)
centerline(bore)
dim_linear(from=[0, 0], to=[4, 0], offset=-0.5, label="4.0")
"#;
        let out_in = compile_source(src_in, &fonts, CompileConfig::default()).expect("in compiles");
        assert!(out_in.report.is_clean(), "in report: {:?}", out_in.report);
        let scene_in = out_in.scene.expect("in scene");
        let dxf_in = render_dxf(&scene_in).expect("in DXF");
        let sum_in = parse_dxf_summary(&dxf_in).expect("in DXF summary");
        assert_eq!(sum_in.insunits, 1);

        let src_px = r#"
pack("cad2d")
units("px")
plate = poly(points=[[0, 0], [200, 0], [200, 120], [0, 120]], closed=true, fillet=8)
bore = hole(cx=60, cy=60, d=24)
centerline(bore)
dim_linear(from=[0, 0], to=[200, 0], offset=-24, label="200.0")
"#;
        let out_px = compile_source(src_px, &fonts, CompileConfig::default()).expect("px compiles");
        assert!(out_px.report.is_clean(), "px report: {:?}", out_px.report);
        let scene_px = out_px.scene.expect("px scene");
        let dxf_px = render_dxf(&scene_px).expect("px DXF");
        let sum_px = parse_dxf_summary(&dxf_px).expect("px DXF summary");
        assert_eq!(sum_px.insunits, 0);
    }

    #[test]
    fn filleted_corner_hole_clipping_doctype_rejection_and_callout_parity() {
        let fonts = test_fonts();

        // Hole inside unfilleted rectangle [0..100]x[0..60] but outside r=20 corner fillet -> CLIPPING.
        let src_corner = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [100, 0], [100, 60], [0, 60]], closed=true, fillet=20)
h = hole(cx=4, cy=4, d=4)
centerline(h)
"#;
        let out_corner =
            compile_source(src_corner, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_corner.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("h")
            })
        );

        // Contradictory dim_rad label and duplicate dim_rad.
        let src_rad = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [80, 0], [80, 60], [0, 60]], closed=true)
bore = hole(cx=40, cy=30, d=12)
centerline(bore)
dim_rad(bore, offset=10, label="R8.0")
dim_rad(bore, offset=14, label="R6.0")
"#;
        let out_rad = compile_source(src_rad, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_rad.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness && d.severity == Severity::Error
        }));
        assert!(out_rad.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::DataInkHygiene && d.severity == Severity::Warning
        }));

        // DOCTYPE/ENTITY SVG, zero-size SVG, and non-SVG root rejected with AssetIntegrity.
        let mut store = MemoryAssetStore::new();
        store
            .insert(
                "evil.svg",
                b"<!DOCTYPE svg [<!ENTITY x \"boom\">]><svg viewBox=\"0 0 10 10\"/>".to_vec(),
            )
            .expect("insert evil");
        store
            .insert("zero_size.svg", b"<svg width=\"0\" height=\"0\"/>".to_vec())
            .expect("insert zero_size");
        store
            .insert("not_svg.svg", b"<html><body/></html>".to_vec())
            .expect("insert not_svg");
        for asset in ["evil.svg", "zero_size.svg", "not_svg.svg"] {
            let src = format!("pack(\"cad2d\")\nunits(\"mm\")\np = import_proj(\"{asset}\")\n");
            let out = compile_source_with_assets(&src, &fonts, &store, CompileConfig::default())
                .expect("compile");
            assert!(
                out.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
                }),
                "asset `{asset}` must fail with AssetIntegrity, got {:?}",
                out.report.errors
            );
        }

        // Callout node in cad2d passes inventory parity and renders cleanly.
        let src_callout = r#"
pack("cad2d")
units("mm")
canvas(sheet="A4", scale="1:1")
plate = poly(points=[[0, 0], [80, 0], [80, 50], [0, 50]], closed=true)
callout("Rev A")
"#;
        let out_callout =
            compile_source(src_callout, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_callout.report.is_clean(),
            "callout in cad2d must be clean: {:?}",
            out_callout.report
        );
    }

    #[test]
    fn import_proj_usvg_transforms_use_circle_bezier_and_dxf_roundtrip() {
        let fonts = test_fonts();
        let rich_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40" width="80" height="40">
  <defs>
    <circle id="bore" cx="0" cy="0" r="5" fill="none" stroke="#000"/>
  </defs>
  <g transform="translate(0, 0)">
    <rect x="0" y="0" width="80" height="40" fill="none" stroke="#000"/>
    <use href="#bore" x="20" y="20"/>
    <g transform="translate(60, 20)">
      <circle cx="0" cy="0" r="5" fill="none" stroke="#000"/>
    </g>
    <path d="M 10 30 C 25 10 55 10 70 30" fill="none" stroke="#000"/>
  </g>
</svg>"##
            .to_vec();

        let mut store = MemoryAssetStore::new();
        store
            .insert("parts/rich_bracket.svg", rich_svg)
            .expect("insert rich svg");
        store
            .insert(
                "parts/rich_bracket.svg.sculta-meta.json",
                sample_projection_meta(),
            )
            .expect("insert rich meta");

        let src = r#"
pack("cad2d")
units("mm")
canvas(sheet="A4", scale="1:1")
p = import_proj("parts/rich_bracket.svg", role="elevation", x=10, y=10)
dim_linear(from=p.bore_a, to=p.bore_b, offset=-15, label="40.0")
"#;
        let out = compile_source_with_assets(src, &fonts, &store, CompileConfig::default())
            .expect("rich import_proj compiles");
        assert!(
            out.report.is_clean(),
            "rich import_proj must compile cleanly, got errors={:?} warnings={:?}",
            out.report.errors,
            out.report.warnings
        );

        let scene = out.scene.expect("scene present");
        let proj_graphics: Vec<&SceneGraphic> = scene
            .graphics
            .iter()
            .filter(|g| g.layer() == "PROJECTION")
            .collect();
        // Expect 4 flattened paths: outer rect + <use> bore + transformed <circle> bore + Bezier <path>.
        assert_eq!(
            proj_graphics.len(),
            4,
            "expected 4 PROJECTION graphics (rect, use-bore, circle-bore, bezier), got {}",
            proj_graphics.len()
        );
        // Verify flattened world-space coordinates match x=10..90, y=10..50 (via scene render -> world).
        let scale = scene.world_scale();
        let mut min_wx = f64::INFINITY;
        let mut max_wx = f64::NEG_INFINITY;
        let mut min_wy = f64::INFINITY;
        let mut max_wy = f64::NEG_INFINITY;
        for g in &proj_graphics {
            if let SceneGraphic::Polyline { points, .. } = g {
                for &[rx, ry] in points {
                    let wx = rx / scale;
                    let wy = (scene.height - ry) / scale;
                    min_wx = min_wx.min(wx);
                    max_wx = max_wx.max(wx);
                    min_wy = min_wy.min(wy);
                    max_wy = max_wy.max(wy);
                }
            }
        }
        assert!(
            ((max_wx - min_wx) - 80.0).abs() < 0.1,
            "expected 80mm projection width, got {}",
            max_wx - min_wx
        );
        assert!(
            ((max_wy - min_wy) - 40.0).abs() < 0.1,
            "expected 40mm projection height, got {}",
            max_wy - min_wy
        );

        // Verify DXF export parses cleanly with PROJECTION and DIMS layers.
        let dxf = render_dxf(&scene).expect("DXF renders cleanly");
        let summary = parse_dxf_summary(&dxf).expect("DXF summary parses");
        assert_eq!(summary.acad_version, "AC1024");
        assert_eq!(summary.insunits, 4);
        assert!(summary.layers.contains("PROJECTION"));
        assert!(summary.layers.contains("DIMS"));
        assert_eq!(summary.entity_counts.get("LWPOLYLINE"), Some(&4));
        assert_eq!(summary.entity_counts.get("DIMENSION"), Some(&1));
    }

    #[test]
    fn c7_f6_dxf_roundtrips_exact_authored_coordinates_across_scales_sheets_negative_and_autofit() {
        let fonts = test_fonts();

        // 1. Standard recipe: bore at exact (25, 30), linear dim endpoints at exact (0,0)->(100,0), def_y = -12.
        let topic = topic_reference("pack:cad2d").expect("pack:cad2d");
        let recipe = topic["recipe"].as_str().expect("recipe");
        let out_recipe = compile_source(recipe, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_recipe.report.is_clean());
        let dxf_recipe = render_dxf(&out_recipe.scene.expect("scene")).expect("dxf");
        let ents = parse_dxf_modelspace_entities(&dxf_recipe);
        let bore = ents
            .iter()
            .find(|e| e.kind == "CIRCLE")
            .expect("CIRCLE entity");
        assert!((bore.f64_group("10").expect("cx") - 25.0).abs() < 1e-4);
        assert!((bore.f64_group("20").expect("cy") - 30.0).abs() < 1e-4);
        assert!((bore.f64_group("40").expect("r") - 6.0).abs() < 1e-4);

        let lin = ents
            .iter()
            .find(|e| e.kind == "DIMENSION" && e.i32_group("70") == Some(33))
            .expect("linear DIMENSION");
        assert!((lin.f64_group("13").expect("x0") - 0.0).abs() < 1e-4);
        assert!((lin.f64_group("23").expect("y0") - 0.0).abs() < 1e-4);
        assert!((lin.f64_group("14").expect("x1") - 100.0).abs() < 1e-4);
        assert!((lin.f64_group("24").expect("y1") - 0.0).abs() < 1e-4);
        assert!((lin.f64_group("20").expect("def_y") - (-12.0)).abs() < 1e-4);

        // 2. Across all scales (1:1, 1:2, 1:5, 2:1) and sheets (A4, A3, Letter) + auto-fit:
        //    authored hole center (25, 30) and triangle vertices stay exact!
        let configs = [
            r#"canvas(sheet="A4", scale="1:1")"#,
            r#"canvas(sheet="A4", scale="1:2")"#,
            r#"canvas(sheet="A4", scale="1:5")"#,
            r#"canvas(sheet="A4", scale="2:1")"#,
            r#"canvas(sheet="A3", scale="1:1")"#,
            r#"canvas(sheet="Letter", scale="1:1")"#,
            "", // auto-fit canvas
        ];
        for cfg_line in configs {
            let src = format!(
                "pack(\"cad2d\")\nunits(\"mm\")\n{cfg_line}\n\
                 tri = poly(points=[[0, 0], [60, 0], [30, 50]], closed=true)\n\
                 h = hole(cx=25, cy=18, r=4)\n\
                 centerline(h)\n"
            );
            let out = compile_source(&src, &fonts, CompileConfig::default()).expect("compile");
            assert!(
                out.report.is_clean(),
                "config `{cfg_line}` failed: {:?}",
                out.report
            );
            let dxf = render_dxf(&out.scene.expect("scene")).expect("dxf");
            let ents = parse_dxf_modelspace_entities(&dxf);
            let circle = ents.iter().find(|e| e.kind == "CIRCLE").expect("CIRCLE");
            assert!(
                (circle.f64_group("10").expect("cx") - 25.0).abs() < 1e-4
                    && (circle.f64_group("20").expect("cy") - 18.0).abs() < 1e-4,
                "config `{cfg_line}` shifted CIRCLE to ({:?}, {:?})",
                circle.f64_group("10"),
                circle.f64_group("20")
            );
            let poly = ents
                .iter()
                .find(|e| e.kind == "LWPOLYLINE")
                .expect("LWPOLYLINE");
            let verts = poly.lwpolyline_vertices();
            assert_eq!(verts.len(), 3);
            assert!((verts[0][0] - 0.0).abs() < 1e-4 && (verts[0][1] - 0.0).abs() < 1e-4);
            assert!((verts[1][0] - 60.0).abs() < 1e-4 && (verts[1][1] - 0.0).abs() < 1e-4);
            assert!((verts[2][0] - 30.0).abs() < 1e-4 && (verts[2][1] - 50.0).abs() < 1e-4);
        }

        // 3. Negative authored coordinates on auto-fit canvas round-trip cleanly.
        let src_neg = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[-30, -20], [10, -20], [10, 15], [-30, 15]], closed=true)
h = hole(cx=-10, cy=-5, r=4)
centerline(h)
"#;
        let out_neg = compile_source(src_neg, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_neg.report.is_clean(), "neg: {:?}", out_neg.report);
        let dxf_neg = render_dxf(&out_neg.scene.expect("scene")).expect("dxf");
        let ents_neg = parse_dxf_modelspace_entities(&dxf_neg);
        let c_neg = ents_neg
            .iter()
            .find(|e| e.kind == "CIRCLE")
            .expect("CIRCLE");
        assert!((c_neg.f64_group("10").expect("cx") - (-10.0)).abs() < 1e-4);
        assert!((c_neg.f64_group("20").expect("cy") - (-5.0)).abs() < 1e-4);
    }

    #[test]
    fn c8_post_fillet_mixed_line_arc_and_arc_arc_self_intersection_detected() {
        let fonts = test_fonts();

        // Exact C8 repro: r=4 fillet at vertex 0 crosses non-adjacent notch walls at x=1 and x=2.
        let src_c8 = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [20, 0], [20, 20], [2, 20], [2, 0.25], [1, 0.25], [1, 20], [0, 20]], closed=true)
fillet(p, r=4, vertex=0)
hatch(target=p, spacing=4)
"#;
        let out_c8 = compile_source(src_c8, &fonts, CompileConfig::default()).expect("compile");
        assert_eq!(out_c8.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_c8
                .report
                .errors
                .iter()
                .any(|d| { d.code == DiagnosticCode::Collision && d.severity == Severity::Error }),
            "expected post-fillet Collision, got {:?}",
            out_c8.report.errors
        );
        // Invalidated profile must be excluded from hatch (0 HATCH lines emitted).
        let scene_c8 = out_c8.scene.expect("scene");
        assert_eq!(
            scene_c8
                .graphics
                .iter()
                .filter(|g| g.layer() == "HATCH")
                .count(),
            0,
            "invalid self-intersecting filleted profile must not be hatched"
        );

        // Reversed winding must also fail with Collision.
        let src_c8_rev = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 20], [1, 20], [1, 0.25], [2, 0.25], [2, 20], [20, 20], [20, 0], [0, 0]], closed=true)
fillet(p, r=4, vertex=7)
"#;
        let out_rev =
            compile_source(src_c8_rev, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_rev
                .report
                .errors
                .iter()
                .any(|d| { d.code == DiagnosticCode::Collision && d.severity == Severity::Error }),
            "reversed winding must also trigger Collision, got {:?}",
            out_rev.report.errors
        );

        // Unfilleted control passes cleanly.
        let src_ctrl = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [20, 0], [20, 20], [2, 20], [2, 0.25], [1, 0.25], [1, 20], [0, 20]], closed=true)
"#;
        let out_ctrl = compile_source(src_ctrl, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_ctrl.report.is_clean(), "control: {:?}", out_ctrl.report);

        // Pure arc-arc post-fillet self-intersection: two non-adjacent fillet arcs cross while
        // all trimmed straight segments remain strictly disjoint.
        let src_aa = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [40, 0], [40, 40], [12, 40], [12, 2], [2, 2], [2, 12], [1, 12], [1, 40], [0, 40]], closed=true)
fillet(p, r=9.9, vertex=0)
fillet(p, r=2.5, vertex=5)
"#;
        let out_aa = compile_source(src_aa, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_aa
                .report
                .errors
                .iter()
                .any(|d| { d.code == DiagnosticCode::Collision && d.severity == Severity::Error }),
            "expected pure arc-arc post-fillet Collision, got {:?}",
            out_aa.report.errors
        );

        // Direct unit check on `arcs_intersect` for non-adjacent crossing and overlapping arcs.
        assert!(super::arcs_intersect(
            [0.0, 0.0],
            5.0,
            0.0,
            90.0,
            true,
            [6.0, 0.0],
            5.0,
            90.0,
            180.0,
            true
        ));
        assert!(super::arcs_intersect(
            [0.0, 0.0],
            5.0,
            0.0,
            90.0,
            true,
            [0.0, 0.0],
            5.0,
            45.0,
            135.0,
            true
        ));
        assert!(!super::arcs_intersect(
            [0.0, 0.0],
            5.0,
            0.0,
            45.0,
            true,
            [6.0, 0.0],
            5.0,
            180.0,
            270.0,
            true
        ));
    }

    #[test]
    fn c9_diameter_dimension_emits_native_diametric_dxf_and_rejects_conflicting_prefixes() {
        let fonts = test_fonts();

        let src_ok = r#"
pack("cad2d")
units("mm")
canvas(sheet="A4", scale="1:1")
h = hole(cx=25, cy=25, r=6)
centerline(h)
dim_rad(h, diameter=true, value=12)
"#;
        let out_ok = compile_source(src_ok, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_ok.report.is_clean(), "report: {:?}", out_ok.report);
        let scene = out_ok.scene.expect("scene");
        assert!(scene.graphics.iter().any(|g| matches!(
            g,
            SceneGraphic::Dimension {
                kind: DimensionKind::Diameter,
                label,
                ..
            } if label == "Ø12.0"
        )));
        let dxf = render_dxf(&scene).expect("dxf");
        let ents = parse_dxf_modelspace_entities(&dxf);
        let diam = ents
            .iter()
            .find(|e| e.kind == "DIMENSION")
            .expect("DIMENSION");
        assert_eq!(
            diam.i32_group("70"),
            Some(35),
            "diameter must use DXF group 70=35"
        );
        assert!(
            (diam.f64_group("42").expect("group 42") - 12.0).abs() < 1e-4,
            "diameter measurement must be 2r=12.0"
        );
        assert_eq!(diam.str_group("1"), Some("Ø12.0"));
        let p0 = [
            diam.f64_group("10").expect("10"),
            diam.f64_group("20").expect("20"),
        ];
        let p1 = [
            diam.f64_group("15").expect("15"),
            diam.f64_group("25").expect("25"),
        ];
        let span = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
        assert!(
            (span - 12.0).abs() < 1e-4,
            "opposite circumference points must span 2r=12.0, got {span}"
        );

        // Conflicting prefix: diameter=true with R prefix -> Layer 1 EVIDENCE_COMPLETENESS.
        let src_bad_r = r#"
pack("cad2d")
units("mm")
h = hole(cx=25, cy=25, r=2)
centerline(h)
dim_rad(h, diameter=true, label="R2", value=4)
"#;
        let out_bad_r =
            compile_source(src_bad_r, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_bad_r.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness && d.severity == Severity::Error
        }));

        // Conflicting prefix: diameter=false with Ø / DIA / D prefix -> Layer 1 EVIDENCE_COMPLETENESS.
        for lbl in ["Ø12", "DIA 12", "D12"] {
            let src_bad_d = format!(
                "pack(\"cad2d\")\nunits(\"mm\")\nh = hole(cx=25, cy=25, r=6)\ncenterline(h)\ndim_rad(h, label=\"{lbl}\")\n"
            );
            let out =
                compile_source(&src_bad_d, &fonts, CompileConfig::default()).expect("compile");
            assert!(
                out.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::EvidenceCompleteness && d.severity == Severity::Error
                }),
                "label `{lbl}` without diameter=true must fail EvidenceCompleteness"
            );
        }
    }

    #[test]
    fn c10_radial_dimension_on_bounded_arc_targets_sweep_midpoint_and_validates_explicit_angle() {
        let fonts = test_fonts();

        // CCW 180->270: midpoint 225° -> tip at (30 - 10*cos45, 30 - 10*sin45).
        let src_ccw = r#"
pack("cad2d")
units("mm")
a = arc(cx=30, cy=30, r=10, start=180, end=270, ccw=true)
dim_rad(a)
"#;
        let out_ccw = compile_source(src_ccw, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_ccw.report.is_clean(), "ccw: {:?}", out_ccw.report);
        let dxf_ccw = render_dxf(&out_ccw.scene.expect("scene")).expect("dxf");
        let ents = parse_dxf_modelspace_entities(&dxf_ccw);
        let rad = ents
            .iter()
            .find(|e| e.kind == "DIMENSION")
            .expect("DIMENSION");
        let expected_tip = [
            30.0 + 10.0 * 225.0_f64.to_radians().cos(),
            30.0 + 10.0 * 225.0_f64.to_radians().sin(),
        ];
        assert!((rad.f64_group("15").expect("15") - expected_tip[0]).abs() < 1e-3);
        assert!((rad.f64_group("25").expect("25") - expected_tip[1]).abs() < 1e-3);

        // CW 270->180: midpoint 225°.
        let src_cw = r#"
pack("cad2d")
units("mm")
a = arc(cx=30, cy=30, r=10, start=270, end=180, ccw=false)
dim_rad(a)
"#;
        let out_cw = compile_source(src_cw, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_cw.report.is_clean(), "cw: {:?}", out_cw.report);
        let dxf_cw = render_dxf(&out_cw.scene.expect("scene")).expect("dxf");
        let rad_cw = parse_dxf_modelspace_entities(&dxf_cw)
            .into_iter()
            .find(|e| e.kind == "DIMENSION")
            .expect("DIMENSION");
        assert!((rad_cw.f64_group("15").expect("15") - expected_tip[0]).abs() < 1e-3);
        assert!((rad_cw.f64_group("25").expect("25") - expected_tip[1]).abs() < 1e-3);

        // Wrap across 0°: CCW 350->30 -> midpoint 10°.
        let src_wrap = r#"
pack("cad2d")
units("mm")
a = arc(cx=30, cy=30, r=10, start=350, end=30, ccw=true)
dim_rad(a)
"#;
        let out_wrap = compile_source(src_wrap, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_wrap.report.is_clean(), "wrap: {:?}", out_wrap.report);
        let dxf_wrap = render_dxf(&out_wrap.scene.expect("scene")).expect("dxf");
        let rad_wrap = parse_dxf_modelspace_entities(&dxf_wrap)
            .into_iter()
            .find(|e| e.kind == "DIMENSION")
            .expect("DIMENSION");
        let wrap_tip = [
            30.0 + 10.0 * 10.0_f64.to_radians().cos(),
            30.0 + 10.0 * 10.0_f64.to_radians().sin(),
        ];
        assert!((rad_wrap.f64_group("15").expect("15") - wrap_tip[0]).abs() < 1e-3);
        assert!((rad_wrap.f64_group("25").expect("25") - wrap_tip[1]).abs() < 1e-3);

        // Off-sweep explicit angle=45 on 180->270 arc -> Layer 1 CLEARANCE.
        let src_off = r#"
pack("cad2d")
units("mm")
a = arc(cx=30, cy=30, r=10, start=180, end=270, ccw=true)
dim_rad(a, angle=45)
"#;
        let out_off = compile_source(src_off, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_off
                .report
                .errors
                .iter()
                .any(|d| { d.code == DiagnosticCode::Clearance && d.severity == Severity::Error })
        );
    }

    #[test]
    fn c11_acute_corner_fillet_setback_passes_single_and_rejects_competing_adjacent() {
        let fonts = test_fonts();

        // Single 60° corner: edge=10, r=4 (<= 5), setback=6.928 <= 10 -> CLEAN.
        let src_60 = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [10, 0], [5, 8.660254]], closed=true)
fillet(p, r=4, vertex=0)
"#;
        let out_60 = compile_source(src_60, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_60.report.is_clean(), "single 60°: {:?}", out_60.report);

        // Two adjacent 60° corners with r=4 -> 6.928 + 6.928 = 13.856 > 10 -> CLEARANCE.
        let src_60_both = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [10, 0], [5, 8.660254]], closed=true)
fillet(p, r=4, vertex=0)
fillet(p, r=4, vertex=1)
"#;
        let out_both =
            compile_source(src_60_both, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_both
                .report
                .errors
                .iter()
                .any(|d| { d.code == DiagnosticCode::Clearance && d.severity == Severity::Error })
        );

        // Equal-to-limit right angles (edge=40, fillet=20 -> s0+s1=40) -> CLEAN.
        let src_eq = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [80, 0], [80, 40], [0, 40]], closed=true, fillet=20)
"#;
        let out_eq = compile_source(src_eq, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_eq.report.is_clean(),
            "equal-to-limit right angles: {:?}",
            out_eq.report
        );
    }

    #[test]
    fn c12_autofit_expands_for_rendered_annotation_ink_while_explicit_axes_stay_strict() {
        let fonts = test_fonts();

        // C12 repro 1: tall vertical linear dim with descriptive label.
        let src_dim = r#"
pack("cad2d")
dim_linear(from=[0, 0], to=[0, 200], label="Nominal height")
"#;
        let out_dim = compile_source(src_dim, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_dim.report.is_clean(),
            "auto-fit vertical dim failed: {:?}",
            out_dim.report
        );

        // C12 repro 2: small hole with wide label.
        let src_hole = r#"
pack("cad2d")
h = hole(cx=10, cy=10, r=2, label="Through hole Ø4 H7")
centerline(h)
"#;
        let out_hole = compile_source(src_hole, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_hole.report.is_clean(),
            "auto-fit labeled hole failed: {:?}",
            out_hole.report
        );

        // Multiline callout on auto-fit canvas.
        let src_callout = r#"
pack("cad2d")
p = poly(points=[[0, 0], [20, 0], [20, 10], [0, 10]], closed=true)
callout("Note 1: Deburr all edges\nNote 2: Break sharp corners 0.5\nNote 3: Material 6061-T6\nNote 4: Anodize Type III")
"#;
        let out_callout =
            compile_source(src_callout, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_callout.report.is_clean(),
            "auto-fit multiline callout failed: {:?}",
            out_callout.report
        );

        // Single fixed axis (w fixed, h auto): wide enough W succeeds, too-narrow W still fails CLIPPING.
        let src_fixed_w_ok = r#"
pack("cad2d")
units("mm")
canvas(w=100)
h = hole(cx=10, cy=10, r=2, label="Through hole Ø4 H7")
centerline(h)
"#;
        let out_fw_ok =
            compile_source(src_fixed_w_ok, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_fw_ok.report.is_clean(),
            "single fixed w ok: {:?}",
            out_fw_ok.report
        );

        let src_fixed_w_bad = r#"
pack("cad2d")
units("mm")
canvas(w=30)
dim_linear(from=[0, 0], to=[100, 0], label="100.0")
"#;
        let out_fw_bad =
            compile_source(src_fixed_w_bad, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_fw_bad
                .report
                .errors
                .iter()
                .any(|d| { d.code == DiagnosticCode::Clipping && d.severity == Severity::Error })
        );
    }

    #[test]
    fn c13_nonzero_default_dimension_formatting_for_small_and_inch_values() {
        let fonts = test_fonts();

        let src = r#"
pack("cad2d")
units("mm")
dim_linear(from=[0, 0], to=[0.01, 0])
dim_linear(from=[0, 5], to=[0.002, 5])
h = hole(cx=1, cy=1, r=0.04)
centerline(h)
dim_rad(h)
"#;
        let out = compile_source(src, &fonts, CompileConfig::default()).expect("compile");
        assert!(out.report.is_clean(), "small dims: {:?}", out.report);
        let scene = out.scene.expect("scene");
        let labels: Vec<String> = scene
            .graphics
            .iter()
            .filter_map(|g| match g {
                SceneGraphic::Dimension { label, .. } => Some(label.clone()),
                _ => None,
            })
            .collect();
        assert!(labels.iter().any(|l| l == "0.01"), "got labels={labels:?}");
        assert!(labels.iter().any(|l| l == "0.002"), "got labels={labels:?}");
        assert!(labels.iter().any(|l| l == "R0.04"), "got labels={labels:?}");
        assert!(
            labels
                .iter()
                .all(|l| l != "0.0" && l != "R0.0" && l != "Ø0.0"),
            "must never round positive value to zero: {labels:?}"
        );

        // Inch drawing preserves 0.125 / 0.25 without premature rounding.
        let src_in = r#"
pack("cad2d")
units("in")
dim_linear(from=[0, 0], to=[0.125, 0])
h = hole(cx=1, cy=1, r=0.0625)
centerline(h)
dim_rad(h, diameter=true)
"#;
        let out_in = compile_source(src_in, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_in.report.is_clean(), "inch dims: {:?}", out_in.report);
        let scene_in = out_in.scene.expect("scene");
        let labels_in: Vec<String> = scene_in
            .graphics
            .iter()
            .filter_map(|g| match g {
                SceneGraphic::Dimension { label, .. } => Some(label.clone()),
                _ => None,
            })
            .collect();
        assert!(
            labels_in.iter().any(|l| l == "0.125"),
            "inch labels={labels_in:?}"
        );
        assert!(
            labels_in.iter().any(|l| l == "Ø0.125"),
            "inch labels={labels_in:?}"
        );
    }

    #[test]
    fn f5_foreign_unit_suffix_conversion_catches_contradictions_and_accepts_equivalents() {
        let fonts = test_fonts();

        for bad_lbl in ["11 cm", "5 in", "100 m", "5\\\""] {
            let src = format!(
                "pack(\"cad2d\")\nunits(\"mm\")\ndim_linear(from=[0, 0], to=[100, 0], label=\"{bad_lbl}\")\n"
            );
            let out = compile_source(&src, &fonts, CompileConfig::default()).expect("compile");
            assert!(
                out.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::EvidenceCompleteness && d.severity == Severity::Error
                }),
                "contradictory foreign-unit label `{bad_lbl}` must fail EvidenceCompleteness"
            );
        }

        for ok_lbl in [
            "10 cm",
            "3.94 in",
            "3.94\\\"",
            "0.1 m",
            "100.0 mm",
            "(90)",
            "Nominal height",
        ] {
            let src = format!(
                "pack(\"cad2d\")\nunits(\"mm\")\ndim_linear(from=[0, 0], to=[100, 0], label=\"{ok_lbl}\")\n"
            );
            let out = compile_source(&src, &fonts, CompileConfig::default()).expect("compile");
            assert!(
                out.report.is_clean(),
                "valid/descriptive label `{ok_lbl}` must be clean, got {:?}",
                out.report
            );
        }
    }

    #[test]
    fn c6_strict_explicit_target_rejects_port_refs_and_unknown_ids_without_fallback() {
        let fonts = test_fonts();

        // Hole with nonexistent.foo target must fail UNCONNECTED (no fallback to p).
        let src_hole = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [15, 0], [15, 15], [0, 15]], closed=true)
h = hole(cx=5, cy=5, r=1, target=nonexistent.foo)
centerline(h)
"#;
        let out_hole = compile_source(src_hole, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_hole.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected && d.severity == Severity::Error
            })
        );

        // Two profiles: hole inside b targeting a.west must fail UNCONNECTED (no fallback to b).
        let src_two = r#"
pack("cad2d")
units("mm")
a = poly(points=[[0, 0], [15, 0], [15, 15], [0, 15]], closed=true)
b = poly(points=[[20, 0], [35, 0], [35, 15], [20, 15]], closed=true)
h = hole(cx=27, cy=7, r=1, target=a.west)
centerline(h)
"#;
        let out_two = compile_source(src_two, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_two.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected && d.severity == Severity::Error
            })
        );

        // Fillet with port target must fail UNCONNECTED (no fallback to at=[0,0]).
        let src_fillet = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [15, 0], [15, 15], [0, 15]], closed=true)
fillet(target=nonexistent.foo, at=[0, 0], r=1)
"#;
        let out_fillet =
            compile_source(src_fillet, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_fillet.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected && d.severity == Severity::Error
            })
        );

        // Hatch and centerline with port targets must fail UNCONNECTED.
        let src_hc = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [15, 0], [15, 15], [0, 15]], closed=true)
h = hole(cx=7, cy=7, r=1)
centerline(target=h.north)
hatch(target=p.east)
"#;
        let out_hc = compile_source(src_hc, &fonts, CompileConfig::default()).expect("compile");
        assert_eq!(
            out_hc
                .report
                .errors
                .iter()
                .filter(|d| d.code == DiagnosticCode::Unconnected)
                .count(),
            2
        );
    }

    #[test]
    fn c14_canonical_duplicate_linear_dimension_warning_handles_aligned_axis_and_reversal() {
        let fonts = test_fonts();

        // Aligned horizontal + explicit axis="x" on same endpoints -> Layer 2 warning.
        let src_aligned_x = r#"
pack("cad2d")
units("mm")
dim_linear(from=[0, 0], to=[30, 0], offset=-8)
dim_linear(from=[0, 0], to=[30, 0], axis="x", offset=-16)
"#;
        let out_ax =
            compile_source(src_aligned_x, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_ax.report.ok);
        assert!(out_ax.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::DataInkHygiene && d.severity == Severity::Warning
        }));

        // Reversed [0,0]<->[30,20] with axis="x" -> Layer 2 warning.
        let src_rev_x = r#"
pack("cad2d")
units("mm")
dim_linear(from=[0, 0], to=[30, 20], axis="x", offset=-8)
dim_linear(from=[30, 20], to=[0, 0], axis="x", offset=8)
"#;
        let out_rx = compile_source(src_rev_x, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_rx.report.ok);
        assert!(out_rx.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::DataInkHygiene && d.severity == Severity::Warning
        }));

        // Unrelated equal-length spans do NOT trigger duplicate warning.
        let src_distinct = r#"
pack("cad2d")
units("mm")
dim_linear(from=[0, 0], to=[30, 0], offset=-8)
dim_linear(from=[0, 50], to=[30, 50], offset=8)
"#;
        let out_dist =
            compile_source(src_distinct, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_dist.report.is_clean());
    }

    #[test]
    fn c17_c18_f7_c22_f8_physical_svg_sidecar_validation_cache_and_aggregate_budgets() {
        let fonts = test_fonts();

        // 1. C17: Physical SVG (width="20mm" height="10mm") without sidecar preserves exact 20mm in mm, in, px.
        let phys_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="20mm" height="10mm" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
</svg>"##
            .to_vec();
        let mut store = MemoryAssetStore::new();
        store.insert("phys.svg", phys_svg).expect("insert phys");

        for (units, expected_len) in [
            ("mm", 20.0_f64),
            ("in", 20.0 / 25.4),
            ("px", 20.0 * 96.0 / 25.4),
        ] {
            let src = format!(
                "pack(\"cad2d\")\nunits(\"{units}\")\np = import_proj(\"phys.svg\", x=0, y=0)\n"
            );
            let out = compile_source_with_assets(&src, &fonts, &store, CompileConfig::default())
                .expect("compile");
            assert!(out.report.is_clean(), "units={units}: {:?}", out.report);
            let dxf = render_dxf(&out.scene.expect("scene")).expect("dxf");
            let line = parse_dxf_modelspace_entities(&dxf)
                .into_iter()
                .find(|e| e.kind == "LINE")
                .expect("LINE");
            let len = (line.f64_group("11").expect("11") - line.f64_group("10").expect("10"))
                .hypot(line.f64_group("21").expect("21") - line.f64_group("20").expect("20"));
            assert!(
                (len - expected_len).abs() < 1e-3,
                "units={units}: expected {expected_len}, got {len}"
            );
        }

        // 2. C18 & F7: Invalid sidecars rejected with ASSET_INTEGRITY.
        let base_meta: ScultaMeta =
            serde_json::from_slice(&sample_projection_meta()).expect("parse base meta");
        let make_bad_case =
            |store: &mut MemoryAssetStore, name: &str, mut_fn: &dyn Fn(&mut ScultaMeta)| {
                store
                    .insert(name, sample_projection_svg())
                    .expect("insert svg");
                let mut m = base_meta.clone();
                mut_fn(&mut m);
                store
                    .insert(
                        &format!("{name}.sculta-meta.json"),
                        m.to_json_string().expect("json").into_bytes(),
                    )
                    .expect("insert meta");
            };

        make_bad_case(&mut store, "bad_fmt.svg", &|m| {
            m.format = String::from("wav");
        });
        make_bad_case(&mut store, "bad_units.svg", &|m| {
            m.units = String::from("bogus");
        });
        make_bad_case(&mut store, "zero_w.svg", &|m| {
            m.bounds.as_mut().expect("bounds").width = 0.0;
        });
        make_bad_case(&mut store, "huge_w.svg", &|m| {
            m.bounds.as_mut().expect("bounds").width = 1e308;
        });
        make_bad_case(&mut store, "no_bounds_m.svg", &|m| {
            m.units = String::from("m");
            m.bounds = None;
        });
        make_bad_case(&mut store, "inv_bbox.svg", &|m| {
            m.semantic_anchors.get_mut("bore_a").expect("bore_a").bbox = [20.0, 20.0, 10.0, 10.0];
        });
        make_bad_case(&mut store, "reserved_port.svg", &|m| {
            m.semantic_anchors.insert(
                String::from("center"),
                SemanticAnchor {
                    bbox: [1.0, 1.0, 5.0, 5.0],
                    center: Some([3.0, 3.0]),
                    ports: BTreeMap::new(),
                },
            );
        });

        for asset in [
            "bad_fmt.svg",
            "bad_units.svg",
            "zero_w.svg",
            "huge_w.svg",
            "no_bounds_m.svg",
            "inv_bbox.svg",
            "reserved_port.svg",
        ] {
            let src = format!("pack(\"cad2d\")\nunits(\"mm\")\np = import_proj(\"{asset}\")\n");
            let out = compile_source_with_assets(&src, &fonts, &store, CompileConfig::default())
                .expect("compile");
            assert!(
                out.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
                }),
                "invalid sidecar `{asset}` must fail AssetIntegrity, got {:?}",
                out.report.errors
            );
        }

        // Sidecar byte cap (> 4 MiB) -> ASSET_INTEGRITY.
        store
            .insert("huge_meta.svg", sample_projection_svg())
            .expect("insert svg");
        store
            .insert(
                "huge_meta.svg.sculta-meta.json",
                vec![b' '; 4 * 1024 * 1024 + 16],
            )
            .expect("insert huge meta");
        let out_huge_meta = compile_source_with_assets(
            "pack(\"cad2d\")\nunits(\"mm\")\np = import_proj(\"huge_meta.svg\")\n",
            &fonts,
            &store,
            CompileConfig::default(),
        )
        .expect("compile");
        assert!(out_huge_meta.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
        }));

        // Valid cm sidecar scales 10 cm -> 100 mm; out-of-bounds anchor warns DATA_INK_HYGIENE.
        make_bad_case(&mut store, "cm_part.svg", &|m| {
            m.units = String::from("cm");
            m.bounds = Some(BoundsMeta {
                width: 10.0,
                height: 5.0,
                intrinsic_px: None,
            });
            m.semantic_anchors.clear();
            m.semantic_anchors.insert(
                String::from("out_anchor"),
                SemanticAnchor {
                    bbox: [11.0, 2.0, 12.0, 3.0],
                    center: None,
                    ports: BTreeMap::new(),
                },
            );
        });
        let out_cm = compile_source_with_assets(
            "pack(\"cad2d\")\nunits(\"mm\")\np = import_proj(\"cm_part.svg\", x=0, y=0)\ndim_linear(from=p.west, to=p.east, label=\"100.0\")\n",
            &fonts,
            &store,
            CompileConfig::default(),
        )
        .expect("compile");
        assert!(
            out_cm.report.ok,
            "cm_part errors: {:?}",
            out_cm.report.errors
        );
        assert!(out_cm.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::DataInkHygiene && d.severity == Severity::Warning
        }));

        // 3. F8 / C22: Cache reads asset once for 20 repeated imports; 33 imports rejected.
        store
            .insert("cached.svg", sample_projection_svg())
            .expect("insert cached");
        let counting = CountingAssetStore::new(&store);
        let mut src_20 = String::from("pack(\"cad2d\")\nunits(\"mm\")\n");
        for k in 0..20 {
            src_20.push_str(&format!("import_proj(\"cached.svg\", x={}, y=0)\n", k * 90));
        }
        let out_20 =
            compile_source_with_assets(&src_20, &fonts, &counting, CompileConfig::default())
                .expect("compile");
        assert!(out_20.report.is_clean(), "20 imports: {:?}", out_20.report);
        assert_eq!(
            counting.read_bytes_calls.load(Ordering::SeqCst),
            1,
            "20 repeated imports of same asset must read/parse only once"
        );

        let mut src_33 = String::from("pack(\"cad2d\")\nunits(\"mm\")\n");
        for k in 0..33 {
            src_33.push_str(&format!("import_proj(\"cached.svg\", x={}, y=0)\n", k * 90));
        }
        let out_33 = compile_source_with_assets(&src_33, &fonts, &store, CompileConfig::default())
            .expect("compile");
        assert!(out_33.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
        }));

        // 4. C22: Aggregate polyline budget across multiple imports (> 4,096) rejected.
        let mut big_svg = String::from(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\" width=\"100\" height=\"100\">\n",
        );
        for k in 0..2500 {
            let y = (k as f64) * 0.03;
            big_svg.push_str(&format!(
                "  <line x1=\"0\" y1=\"{y:.3}\" x2=\"10\" y2=\"{y:.3}\" stroke=\"black\"/>\n"
            ));
        }
        big_svg.push_str("</svg>");
        store
            .insert("many_lines.svg", big_svg.into_bytes())
            .expect("insert many_lines");
        let src_agg = r#"
pack("cad2d")
units("mm")
a = import_proj("many_lines.svg", x=0, y=0)
b = import_proj("many_lines.svg", x=120, y=0)
"#;
        let out_agg = compile_source_with_assets(src_agg, &fonts, &store, CompileConfig::default())
            .expect("compile");
        assert!(out_agg.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
        }));
    }

    #[test]
    fn c20_f9_global_hatch_budget_no_silent_widening_and_duplicate_hatch_warning() {
        let fonts = test_fonts();

        // Exact limit: 40x40 at angle=0, spacing=0.02 -> 2000 lines, clean!
        let src_exact = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [40, 0], [40, 40], [0, 40]], closed=true)
hatch(p, angle=0, spacing=0.02)
"#;
        let out_exact =
            compile_source(src_exact, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_exact.report.is_clean(),
            "exact 2000-line hatch must be clean: {:?}",
            out_exact.report
        );
        let scene_exact = out_exact.scene.expect("scene");
        assert_eq!(
            scene_exact
                .graphics
                .iter()
                .filter(|g| g.layer() == "HATCH")
                .count(),
            2000
        );

        // Over limit (spacing=0.01 -> 4000 lines required): fails Layer 1 CLEARANCE, NO silent widening!
        let src_over = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [40, 0], [40, 40], [0, 40]], closed=true)
hatch(p, angle=0, spacing=0.01)
"#;
        let out_over = compile_source(src_over, &fonts, CompileConfig::default()).expect("compile");
        assert_eq!(out_over.exit_code(), ExitCode::StrictLintFailure);
        let err = out_over
            .report
            .errors
            .iter()
            .find(|d| d.code == DiagnosticCode::Clearance)
            .expect("expected Clearance error");
        assert_eq!(err.measured, Some(4000.0));
        assert_eq!(err.limit, Some(2000.0));
        // Verify emitted lines kept exact 0.01 spacing (not widened to 0.02!).
        let dxf_over = render_dxf(&out_over.scene.expect("scene")).expect("dxf");
        let mut hatch_ys: Vec<f64> = parse_dxf_modelspace_entities(&dxf_over)
            .into_iter()
            .filter(|e| e.kind == "LINE" && e.str_group("8") == Some("HATCH"))
            .map(|e| e.f64_group("20").expect("y0"))
            .collect();
        hatch_ys.sort_by(f64::total_cmp);
        assert_eq!(hatch_ys.len(), 2000);
        assert!(
            (hatch_ys[1] - hatch_ys[0] - 0.01).abs() < 1e-5,
            "spacing must remain exact 0.01, got {}",
            hatch_ys[1] - hatch_ys[0]
        );

        // Multiple hatches share the global 2000 cap + duplicate target warns DATA_INK_HYGIENE.
        let src_multi = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [40, 0], [40, 40], [0, 40]], closed=true)
hatch(p, angle=0, spacing=0.03)
hatch(p, angle=90, spacing=0.03)
"#;
        let out_multi =
            compile_source(src_multi, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_multi
                .report
                .errors
                .iter()
                .any(|d| { d.code == DiagnosticCode::Clearance && d.severity == Severity::Error })
        );
        assert!(out_multi.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::DataInkHygiene && d.severity == Severity::Warning
        }));
        let scene_multi = out_multi.scene.expect("scene");
        assert!(
            scene_multi
                .graphics
                .iter()
                .filter(|g| g.layer() == "HATCH")
                .count()
                <= 2000,
            "total hatch segments across all hatches must never exceed 2000"
        );
    }

    #[test]
    fn c21_zero_length_centerline_rejected_and_f14_duplicate_poly_vertices_warn() {
        let fonts = test_fonts();

        // C21: coincident endpoints (from/to, x0/y0/x1/y1, and port refs) -> Layer 1 CLEARANCE.
        let src_cl = r#"
pack("cad2d")
units("mm")
h = hole(cx=10, cy=10, r=3)
centerline(from=[1, 1], to=[1, 1])
centerline(x0=2, y0=2, x1=2, y1=2)
centerline(from=h.center, to=h)
"#;
        let out_cl = compile_source(src_cl, &fonts, CompileConfig::default()).expect("compile");
        assert_eq!(
            out_cl
                .report
                .errors
                .iter()
                .filter(|d| d.code == DiagnosticCode::Clearance)
                .count(),
            3
        );
        // Missing centerline warning on hole h stays independent.
        assert!(out_cl.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness && d.target.as_deref() == Some("h")
        }));

        // F14: consecutive duplicate poly vertices deduplicated with DATA_INK_HYGIENE warning.
        let src_dup = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [40, 0], [40, 0], [40, 40], [0, 40], [0, 0]], closed=true)
"#;
        let out_dup = compile_source(src_dup, &fonts, CompileConfig::default()).expect("compile");
        assert!(out_dup.report.ok, "errors: {:?}", out_dup.report.errors);
        assert!(out_dup.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::DataInkHygiene && d.severity == Severity::Warning
        }));
        let dxf_dup = render_dxf(&out_dup.scene.expect("scene")).expect("dxf");
        let poly_ent = parse_dxf_modelspace_entities(&dxf_dup)
            .into_iter()
            .find(|e| e.kind == "LWPOLYLINE")
            .expect("LWPOLYLINE");
        assert_eq!(
            poly_ent.lwpolyline_vertices().len(),
            4,
            "duplicate vertices must be stripped from exported DXF LWPOLYLINE"
        );

        // Too few unique vertices remaining after dedup -> Layer 1 UNCONNECTED error + Layer 2 warning.
        let src_degen = r#"
pack("cad2d")
units("mm")
p = poly(points=[[0, 0], [40, 0], [40, 0]], closed=true)
"#;
        let out_degen =
            compile_source(src_degen, &fonts, CompileConfig::default()).expect("compile");
        assert!(
            out_degen.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected && d.severity == Severity::Error
            })
        );
        assert!(out_degen.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::DataInkHygiene && d.severity == Severity::Warning
        }));
    }

    #[test]
    fn c15_c16_f8_f10_svg_projection_fail_closed_clipping_empty_and_use_bomb() {
        let fonts = test_fonts();
        let mut store = MemoryAssetStore::new();

        // C15: Malformed path (`Lnan 1`) and partial malformed path (`L10 10 Lnan 1`) -> ASSET_INTEGRITY.
        store
            .insert(
                "bad_path.svg",
                br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <path d="M0 0 Lnan 1" stroke="black"/>
</svg>"##
                    .to_vec(),
            )
            .expect("insert bad_path");
        store
            .insert(
                "partial_path.svg",
                br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <path d="M0 0 L10 10 Lnan 1" stroke="black"/>
</svg>"##
                    .to_vec(),
            )
            .expect("insert partial_path");
        // F10: Empty / text-only SVG -> ASSET_INTEGRITY.
        store
            .insert(
                "empty.svg",
                br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40"></svg>"##.to_vec(),
            )
            .expect("insert empty");
        store
            .insert(
                "textonly.svg",
                br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40"><text x="10" y="20">Hi</text></svg>"##
                    .to_vec(),
            )
            .expect("insert textonly");
        // C16: <mask> fails closed with ASSET_INTEGRITY.
        store
            .insert(
                "masked.svg",
                br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs><mask id="m"><rect x="0" y="0" width="40" height="40" fill="white"/></mask></defs>
  <g mask="url(#m)"><path d="M0 20H80" stroke="black"/></g>
</svg>"##
                    .to_vec(),
            )
            .expect("insert masked");
        // F8: Exponential <use> bomb fails closed with ASSET_INTEGRITY.
        store
            .insert(
                "use_bomb.svg",
                br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs>
    <g id="g0"><path d="M0 0L10 10" stroke="black"/></g>
    <g id="g1"><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/></g>
    <g id="g2"><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/></g>
    <g id="g3"><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/></g>
    <g id="g4"><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/></g>
  </defs>
  <use href="#g4"/>
</svg>"##
                    .to_vec(),
            )
            .expect("insert use_bomb");

        for asset in [
            "bad_path.svg",
            "partial_path.svg",
            "empty.svg",
            "textonly.svg",
            "masked.svg",
            "use_bomb.svg",
        ] {
            let src = format!("pack(\"cad2d\")\nunits(\"mm\")\np = import_proj(\"{asset}\")\n");
            let out = compile_source_with_assets(&src, &fonts, &store, CompileConfig::default())
                .expect("compile");
            assert!(
                out.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
                }),
                "asset `{asset}` must fail with AssetIntegrity, got {:?}",
                out.report.errors
            );
        }

        // C16: Convex clip-path clips 80mm line strictly to x=20..50 (30mm) in DXF!
        store
            .insert(
                "clipped.svg",
                br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs><clipPath id="c"><rect x="20" y="0" width="30" height="40"/></clipPath></defs>
  <g clip-path="url(#c)"><path d="M0 20H80" stroke="black"/></g>
</svg>"##
                    .to_vec(),
            )
            .expect("insert clipped");
        let src_clip = r#"
pack("cad2d")
units("mm")
canvas(sheet="A4", scale="1:1")
p = import_proj("clipped.svg", x=0, y=0)
"#;
        let out_clip =
            compile_source_with_assets(src_clip, &fonts, &store, CompileConfig::default())
                .expect("compile");
        assert!(out_clip.report.is_clean(), "clip: {:?}", out_clip.report);
        let dxf_clip = render_dxf(&out_clip.scene.expect("scene")).expect("dxf");
        let line = parse_dxf_modelspace_entities(&dxf_clip)
            .into_iter()
            .find(|e| e.kind == "LINE")
            .expect("clipped LINE");
        let x0 = line.f64_group("10").expect("10");
        let x1 = line.f64_group("11").expect("11");
        assert!(
            (x0.min(x1) - 20.0).abs() < 1e-3 && (x0.max(x1) - 50.0).abs() < 1e-3,
            "expected clipped x in [20, 50], got [{x0}, {x1}]"
        );
    }

    #[test]
    fn r1_projection_cache_uses_exact_normalized_key_without_trimming_or_substitution() {
        let fonts = test_fonts();
        let svg_80 = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <path d="M0 20H80" stroke="black"/>
</svg>"##
            .to_vec();
        let svg_20 = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 40">
  <path d="M0 10H20" stroke="black"/>
</svg>"##
            .to_vec();

        // 1. Only `part.svg` exists; `"part.svg "` is missing -> MUST fail AssetIntegrity in BOTH orders.
        let mut store_missing = MemoryAssetStore::new();
        store_missing
            .insert("part.svg", svg_80.clone())
            .expect("insert part.svg");

        let src_ab = r#"
pack("cad2d")
units("mm")
p = import_proj("part.svg")
q = import_proj("part.svg ", x=100)
"#;
        let out_ab =
            compile_source_with_assets(src_ab, &fonts, &store_missing, CompileConfig::default())
                .expect("compile ab");
        assert_eq!(out_ab.exit_code(), ExitCode::StrictLintFailure);
        assert_eq!(
            out_ab
                .report
                .errors
                .iter()
                .filter(|d| d.code == DiagnosticCode::AssetIntegrity)
                .count(),
            1,
            "only missing `part.svg ` must fail AssetIntegrity, got {:?}",
            out_ab.report.errors
        );
        assert_eq!(
            out_ab
                .report
                .errors
                .iter()
                .find(|d| d.code == DiagnosticCode::AssetIntegrity)
                .and_then(|d| d.target.as_deref()),
            Some("q")
        );

        let src_ba = r#"
pack("cad2d")
units("mm")
q = import_proj("part.svg ", x=100)
p = import_proj("part.svg")
"#;
        let out_ba =
            compile_source_with_assets(src_ba, &fonts, &store_missing, CompileConfig::default())
                .expect("compile ba");
        assert_eq!(out_ba.exit_code(), ExitCode::StrictLintFailure);
        assert_eq!(
            out_ba
                .report
                .errors
                .iter()
                .filter(|d| d.code == DiagnosticCode::AssetIntegrity)
                .count(),
            1,
            "reversed order must still only fail missing `part.svg `, got {:?}",
            out_ba.report.errors
        );
        assert_eq!(
            out_ba
                .report
                .errors
                .iter()
                .find(|d| d.code == DiagnosticCode::AssetIntegrity)
                .and_then(|d| d.target.as_deref()),
            Some("q")
        );

        // 2. Two distinct files `part.svg` (80mm) and `" part.svg"` (20mm) in BOTH orders -> exact 80mm + 20mm lines!
        let mut store_both = MemoryAssetStore::new();
        store_both
            .insert("part.svg", svg_80.clone())
            .expect("insert part.svg");
        store_both
            .insert(" part.svg", svg_20)
            .expect("insert leading-space part.svg");

        for (label, src) in [
            (
                "part_then_space",
                "pack(\"cad2d\")\nunits(\"mm\")\np = import_proj(\"part.svg\", x=0, y=0)\nq = import_proj(\" part.svg\", x=100, y=0)\n",
            ),
            (
                "space_then_part",
                "pack(\"cad2d\")\nunits(\"mm\")\nq = import_proj(\" part.svg\", x=100, y=0)\np = import_proj(\"part.svg\", x=0, y=0)\n",
            ),
        ] {
            let out =
                compile_source_with_assets(src, &fonts, &store_both, CompileConfig::default())
                    .expect("compile both");
            assert!(out.report.is_clean(), "{label}: {:?}", out.report);
            let dxf = render_dxf(&out.scene.expect("scene")).expect("dxf");
            let mut lengths: Vec<f64> = parse_dxf_modelspace_entities(&dxf)
                .into_iter()
                .filter(|e| e.kind == "LINE")
                .map(|e| {
                    (e.f64_group("11").expect("11") - e.f64_group("10").expect("10"))
                        .hypot(e.f64_group("21").expect("21") - e.f64_group("20").expect("20"))
                })
                .collect();
            lengths.sort_by(f64::total_cmp);
            assert_eq!(lengths.len(), 2, "{label}: expected 2 lines");
            assert!(
                (lengths[0] - 20.0).abs() < 1e-3 && (lengths[1] - 80.0).abs() < 1e-3,
                "{label}: expected [20, 80], got {lengths:?}"
            );
        }

        // 3. Distinct files with distinct sidecars keep their own anchors/bounds without cross-contamination.
        let mut store_sc = MemoryAssetStore::new();
        store_sc
            .insert("part.svg", svg_80.clone())
            .expect("insert part.svg");
        store_sc
            .insert(" part.svg", svg_80.clone())
            .expect("insert leading-space part.svg");
        let base_meta: ScultaMeta =
            serde_json::from_slice(&sample_projection_meta()).expect("parse base meta");
        let mut meta_a = base_meta.clone();
        meta_a.bounds = Some(BoundsMeta {
            width: 80.0,
            height: 40.0,
            intrinsic_px: None,
        });
        meta_a.semantic_anchors.clear();
        meta_a.semantic_anchors.insert(
            String::from("pin_a"),
            SemanticAnchor {
                bbox: [10.0, 10.0, 30.0, 30.0],
                center: Some([20.0, 20.0]),
                ports: BTreeMap::new(),
            },
        );
        let mut meta_b = base_meta;
        meta_b.bounds = Some(BoundsMeta {
            width: 20.0,
            height: 40.0,
            intrinsic_px: None,
        });
        meta_b.semantic_anchors.clear();
        meta_b.semantic_anchors.insert(
            String::from("pin_b"),
            SemanticAnchor {
                bbox: [5.0, 10.0, 15.0, 30.0],
                center: Some([10.0, 20.0]),
                ports: BTreeMap::new(),
            },
        );
        store_sc
            .insert(
                "part.svg.sculta-meta.json",
                meta_a.to_json_string().expect("json").into_bytes(),
            )
            .expect("insert meta_a");
        store_sc
            .insert(
                " part.svg.sculta-meta.json",
                meta_b.to_json_string().expect("json").into_bytes(),
            )
            .expect("insert meta_b");

        let src_sc = r#"
pack("cad2d")
units("mm")
p = import_proj("part.svg", x=0, y=0)
q = import_proj(" part.svg", x=100, y=0)
dim_linear(from=p.pin_a, to=q.pin_b, offset=-12, label="90.0")
"#;
        let out_sc =
            compile_source_with_assets(src_sc, &fonts, &store_sc, CompileConfig::default())
                .expect("compile distinct sidecars");
        assert!(
            out_sc.report.is_clean(),
            "distinct sidecars: {:?}",
            out_sc.report
        );

        // 4. Normalized slash aliases (`parts/a.svg` vs `parts\a.svg` vs `./parts//a.svg`) read only ONCE.
        let mut store_alias = MemoryAssetStore::new();
        store_alias
            .insert("parts/a.svg", svg_80)
            .expect("insert parts/a.svg");
        let counting_alias = CountingAssetStore::new(&store_alias);
        let src_alias = r#"
pack("cad2d")
units("mm")
a = import_proj("parts/a.svg", x=0, y=0)
b = import_proj("parts\\a.svg", x=100, y=0)
c = import_proj("./parts//a.svg", x=200, y=0)
"#;
        let out_alias = compile_source_with_assets(
            src_alias,
            &fonts,
            &counting_alias,
            CompileConfig::default(),
        )
        .expect("compile slash aliases");
        assert!(
            out_alias.report.is_clean(),
            "aliases: {:?}",
            out_alias.report
        );
        assert_eq!(
            counting_alias.read_bytes_calls.load(Ordering::SeqCst),
            1,
            "normalized slash aliases must hit the same cache entry and read once"
        );
    }

    #[test]
    fn c17_c18_fu_a_fu_c_f13_mixed_units_anchor_overflow_unicode_dia_and_mm_clipping() {
        let fonts = test_fonts();
        let mut store = MemoryAssetStore::new();

        // 1. C17: Mixed root units (`20mm` x `37.7952756px` and `75.590551px` x `10mm`) preserve 20mm line in DXF!
        for (name, svg) in [
            (
                "mix_wh.svg",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="20mm" height="37.7952756px" viewBox="0 0 20 10"><path d="M0 5H20" stroke="black"/></svg>"##
                    .to_vec(),
            ),
            (
                "mix_hw.svg",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="75.590551px" height="10mm" viewBox="0 0 20 10"><path d="M0 5H20" stroke="black"/></svg>"##
                    .to_vec(),
            ),
            (
                "single_w_vb.svg",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="20mm" viewBox="0 0 20 10"><path d="M0 5H20" stroke="black"/></svg>"##
                    .to_vec(),
            ),
            (
                "single_h_vb.svg",
                br##"<svg xmlns="http://www.w3.org/2000/svg" height="10mm" viewBox="0 0 20 10"><path d="M0 5H20" stroke="black"/></svg>"##
                    .to_vec(),
            ),
        ] {
            store.insert(name, svg).expect("insert C17 svg");
            let src = format!(
                "pack(\"cad2d\")\nunits(\"mm\")\np = import_proj(\"{name}\", x=0, y=0)\n"
            );
            let out = compile_source_with_assets(&src, &fonts, &store, CompileConfig::default())
                .expect("compile C17");
            assert!(out.report.is_clean(), "{name}: {:?}", out.report);
            let dxf = render_dxf(&out.scene.expect("scene")).expect("dxf");
            let line = parse_dxf_modelspace_entities(&dxf)
                .into_iter()
                .find(|e| e.kind == "LINE")
                .expect("LINE");
            let len = (line.f64_group("11").expect("11") - line.f64_group("10").expect("10"))
                .hypot(line.f64_group("21").expect("21") - line.f64_group("20").expect("20"));
            assert!(
                (len - 20.0).abs() < 1e-3,
                "{name}: expected 20.0 mm DXF line, got {len}"
            );
        }

        // 2. C18 & FU-C: Overflowing bbox midpoint (1e308), explicit center (1e308/-1e308),
        //    tiny bounds (1e-300), and huge anchor ports (1e9) all fail AssetIntegrity (NOT Clipping!).
        let base_meta: ScultaMeta =
            serde_json::from_slice(&sample_projection_meta()).expect("parse base meta");
        let add_meta_case =
            |store: &mut MemoryAssetStore, name: &str, mut_fn: &dyn Fn(&mut ScultaMeta)| {
                store
                    .insert(name, sample_projection_svg())
                    .expect("insert svg");
                let mut m = base_meta.clone();
                mut_fn(&mut m);
                store
                    .insert(
                        &format!("{name}.sculta-meta.json"),
                        m.to_json_string().expect("json").into_bytes(),
                    )
                    .expect("insert meta");
            };

        add_meta_case(&mut store, "bbox_pos_max.svg", &|m| {
            m.semantic_anchors.clear();
            m.semantic_anchors.insert(
                String::from("bore"),
                SemanticAnchor {
                    bbox: [1e308, 10.0, 1e308, 20.0],
                    center: None,
                    ports: BTreeMap::new(),
                },
            );
        });
        add_meta_case(&mut store, "bbox_neg_max.svg", &|m| {
            m.semantic_anchors.clear();
            m.semantic_anchors.insert(
                String::from("bore"),
                SemanticAnchor {
                    bbox: [-1e308, 10.0, -1e308, 20.0],
                    center: None,
                    ports: BTreeMap::new(),
                },
            );
        });
        add_meta_case(&mut store, "center_pos_max.svg", &|m| {
            m.semantic_anchors.clear();
            m.semantic_anchors.insert(
                String::from("bore"),
                SemanticAnchor {
                    bbox: [0.0, 0.0, 10.0, 10.0],
                    center: Some([1e308, 20.0]),
                    ports: BTreeMap::new(),
                },
            );
        });
        add_meta_case(&mut store, "center_neg_max.svg", &|m| {
            m.semantic_anchors.clear();
            m.semantic_anchors.insert(
                String::from("bore"),
                SemanticAnchor {
                    bbox: [0.0, 0.0, 10.0, 10.0],
                    center: Some([-1e308, 20.0]),
                    ports: BTreeMap::new(),
                },
            );
        });
        add_meta_case(&mut store, "tiny_bounds.svg", &|m| {
            m.bounds = Some(BoundsMeta {
                width: 1e-300,
                height: 1e-300,
                intrinsic_px: None,
            });
        });
        add_meta_case(&mut store, "huge_port.svg", &|m| {
            m.semantic_anchors.clear();
            let mut ports = BTreeMap::new();
            ports.insert(String::from("p"), [1e9, 0.0]);
            m.semantic_anchors.insert(
                String::from("bore"),
                SemanticAnchor {
                    bbox: [10.0, 10.0, 20.0, 20.0],
                    center: Some([15.0, 15.0]),
                    ports,
                },
            );
        });

        for asset in [
            "bbox_pos_max.svg",
            "bbox_neg_max.svg",
            "center_pos_max.svg",
            "center_neg_max.svg",
            "tiny_bounds.svg",
            "huge_port.svg",
        ] {
            let src = format!(
                "pack(\"cad2d\")\nunits(\"mm\")\ncanvas(sheet=\"A4\", scale=\"1:1\")\np = import_proj(\"{asset}\")\n"
            );
            let out = compile_source_with_assets(&src, &fonts, &store, CompileConfig::default())
                .expect("compile C18");
            assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
            assert!(
                out.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
                }),
                "{asset} must emit ASSET_INTEGRITY, got {:?}",
                out.report.errors
            );
            assert!(
                !out.report
                    .errors
                    .iter()
                    .any(|d| d.code == DiagnosticCode::Clipping),
                "{asset} must NOT emit CLIPPING on infinite/overflowing port, got {:?}",
                out.report.errors
            );
        }

        // Modest out-of-bounds anchor center [90, 20] on 80x40 part remains a Layer 2 warning.
        add_meta_case(&mut store, "modest_oob.svg", &|m| {
            m.semantic_anchors.clear();
            m.semantic_anchors.insert(
                String::from("bore"),
                SemanticAnchor {
                    bbox: [85.0, 15.0, 95.0, 25.0],
                    center: Some([90.0, 20.0]),
                    ports: BTreeMap::new(),
                },
            );
        });
        let out_oob = compile_source_with_assets(
            "pack(\"cad2d\")\nunits(\"mm\")\np = import_proj(\"modest_oob.svg\", x=0, y=0)\n",
            &fonts,
            &store,
            CompileConfig::default(),
        )
        .expect("compile modest_oob");
        assert!(
            out_oob.report.ok,
            "modest_oob errors: {:?}",
            out_oob.report.errors
        );
        assert!(out_oob.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::DataInkHygiene && d.severity == Severity::Warning
        }));

        // 3. FU-A: Unicode `⌀` (\u{2300}) and `∅` (\u{2205}) diameter prefixes validated like `Ø`.
        for (glyph, label_ok, label_bad) in [
            ("U+2300", "\u{2300}12.0", "\u{2300}6"),
            ("U+2205", "\u{2205}12.0", "\u{2205}6"),
        ] {
            let src_ok = format!(
                "pack(\"cad2d\")\nunits(\"mm\")\np = poly(points=[[0,0],[40,0],[40,40],[0,40]], closed=true)\nh = hole(cx=20, cy=20, r=6)\ncenterline(h)\ndim_rad(target=h, diameter=true, label=\"{label_ok}\")\n"
            );
            let out_ok =
                compile_source(&src_ok, &fonts, CompileConfig::default()).expect("compile");
            assert!(out_ok.report.is_clean(), "{glyph} ok: {:?}", out_ok.report);

            let src_bad = format!(
                "pack(\"cad2d\")\nunits(\"mm\")\np = poly(points=[[0,0],[40,0],[40,40],[0,40]], closed=true)\nh = hole(cx=20, cy=20, r=6)\ncenterline(h)\ndim_rad(target=h, diameter=true, label=\"{label_bad}\")\n"
            );
            let out_bad =
                compile_source(&src_bad, &fonts, CompileConfig::default()).expect("compile");
            assert_eq!(out_bad.exit_code(), ExitCode::StrictLintFailure);
            assert!(
                out_bad.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::EvidenceCompleteness && d.severity == Severity::Error
                }),
                "{glyph} contradictory diameter must fail EvidenceCompleteness, got {:?}",
                out_bad.report.errors
            );
        }

        // 4. F13: Universal CLIPPING reports declared `mm` units at both 1:1 and 1:2 sheet scales.
        for (scale, poly_w, min_mm, max_mm) in [
            ("1:1", 400.0_f64, 140.0_f64, 160.0_f64),
            ("1:2", 700.0_f64, 150.0_f64, 210.0_f64),
        ] {
            let src_clip = format!(
                "pack(\"cad2d\")\nunits(\"mm\")\ncanvas(sheet=\"A4\", scale=\"{scale}\")\npoly(points=[[0,0],[{poly_w},0],[{poly_w},10]], closed=true)\n"
            );
            let out_clip =
                compile_source(&src_clip, &fonts, CompileConfig::default()).expect("compile");
            assert_eq!(out_clip.exit_code(), ExitCode::StrictLintFailure);
            let clip_diag = out_clip
                .report
                .errors
                .iter()
                .find(|d| d.code == DiagnosticCode::Clipping)
                .expect("expected Clipping diagnostic");
            let measured = clip_diag.measured.expect("measured");
            assert!(
                measured >= min_mm && measured <= max_mm,
                "scale={scale}: expected mm overflow in [{min_mm}, {max_mm}], got {measured} (msg: {})",
                clip_diag.message
            );
            assert!(
                clip_diag.message.contains(" mm ") && !clip_diag.message.contains(" units "),
                "scale={scale}: expected `mm` unit label in message, got {}",
                clip_diag.message
            );
        }
    }
}
