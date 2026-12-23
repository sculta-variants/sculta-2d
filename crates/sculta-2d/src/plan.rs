//! `plan` domain pack compiler, door-swing geometry, ADA clearances, and BFS egress checks.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use kasuari::{
    AddConstraintError, Constraint, Expression, RelationalOperator, Solver, Strength, Term,
    Variable,
};
use sculta_core::lint::{Diagnostic, DiagnosticCode, Location, Rect2D, Severity};
use sculta_scene2d::{
    DimensionKind, FontInkMeasurer, FontRegistry, NodeKind, Scene2D, SceneGraphic, SceneNode,
    SourceProvenance, StrokeStyle, TextAnchor, TextLayout, TextMeasurer, ThemeTokens,
    compute_dimension_geometry, lint_scene_with_fonts, measure_graphic_ink_bounds,
    room_title_is_clear,
};

use crate::ast::{Endpoint, Value};
use crate::compile::{CompileConfig, CompileError, CompileOutput};
use crate::lint::{build_lint_report, check_inventory_parity, diagnostics_for_overconstrained};
use crate::sema::{self, ConstraintOp, FlushSide, ResolvedDiagram, ResolvedItem, ResolvedNode};
use crate::solver::ConflictStatement;

/// ADA minimum clear door width in meters (32 inches ≈ 0.81 m).
const ADA_MIN_DOOR_WIDTH_M: f64 = 0.81;

/// Default ADA minimum corridor clear width in meters (36 inches ≈ 0.91 m).
const DEFAULT_MIN_CORRIDOR_WIDTH_M: f64 = 0.91;

/// Inflated pedestrian/wheelchair egress clearance radius in meters (`diameter = 0.76 m`).
const EGRESS_AGENT_RADIUS_M: f64 = 0.38;

/// Base BFS occupancy grid cell size in meters.
const BFS_BASE_CELL_M: f64 = 0.10;

/// Maximum permitted BFS grid cell size in meters before failing closed.
const BFS_MAX_CELL_M: f64 = 0.25;

/// Maximum per-room BFS cell budget (50×50 m at 0.25 m = 40,000 cells fits; larger rooms fail closed).
const BFS_MAX_CELLS_PER_ROOM: usize = 50_000;

/// Maximum station sampling step along a doorway opening in meters.
const DOOR_STATION_STEP_M: f64 = 0.05;

/// Minimum positive extent enforced on fixed-dimension axes in base axioms.
const PLAN_MIN_FIXED_EXTENT_PX: f64 = 1e-3;

/// Maximum permitted post-solve residual on hard plan pins and constraints (in render px).
const PLAN_HARD_RESIDUAL_TOL_PX: f64 = 1e-3;

/// Maximum wall-adjacency tolerance for `door(between=[a, b])` in meters.
const WALL_ADJ_TOL_M: f64 = 0.02;

/// Boundary-touching tolerance for door-swing intersection checks in meters (5 mm).
const SWING_EPS_M: f64 = 0.005;

/// Allowed child-inside-parent clipping tolerance in render units.
const CHILD_CLIPPING_EPS_PX: f64 = 0.5;

/// Default physical dimensions in meters when `w`/`h` are omitted.
const DEFAULT_ROOM_W_M: f64 = 3.6;
const DEFAULT_ROOM_H_M: f64 = 3.0;
const DEFAULT_CORRIDOR_W_M: f64 = 1.2;
const DEFAULT_CORRIDOR_H_M: f64 = 3.0;
const DEFAULT_WALL_THICKNESS_M: f64 = 0.2;
const DEFAULT_WALL_LENGTH_M: f64 = 2.0;
const DEFAULT_FIXTURE_W_M: f64 = 0.8;
const DEFAULT_FIXTURE_H_M: f64 = 0.6;
const DEFAULT_DOOR_WIDTH_M: f64 = 0.90;
const DEFAULT_WINDOW_WIDTH_M: f64 = 1.20;
const DEFAULT_DIM_OFFSET_M: f64 = 0.40;
const DEFAULT_PLAN_GAP_M: f64 = 0.50;

/// Minimum dimensions for auto-sized callout annotations in render px.
const MIN_CALLOUT_W_PX: f64 = 48.0;
const MIN_CALLOUT_H_PX: f64 = 32.0;

/// Horizontal padding inside room/corridor header titles.
const CONTAINER_HEADER_PAD_X: f64 = 24.0;

/// Far edge of the renderer's corridor inner trim from the wall line (3 px inset plus half
/// of its 0.75 px stroke). Corridor openings erase at least this far on both sides.
const CORRIDOR_TRIM_REACH_PX: f64 = 3.375;

/// Vertical inset reserved around fixed fixture titles (px, both sides combined).
const FIXTURE_TEXT_INSET_Y_PX: f64 = 4.0;

/// Minimum clearance between a relocated room title's ink and the room's own frame (px).
const TITLE_INSET_PX: f64 = 4.0;

/// Grid steps (px) for bounded in-room title candidates.
const TITLE_STEP_X_PX: f64 = 8.0;
const TITLE_STEP_Y_PX: f64 = 6.0;

/// Maximum candidate title origins submitted to the strict painted-geometry test per room.
const TITLE_MAX_CHECKS: usize = 96;

#[derive(Debug, Clone, Copy)]
struct PlanScale {
    unit_scale: f64,
    to_meters: f64,
}

impl PlanScale {
    fn for_units(units: &str) -> Self {
        let unit_scale = sema::effective_unit_scale(units, None);
        let to_meters = match units {
            "m" => 1.0,
            "mm" => 0.001,
            _ => 1.0 / 80.0,
        };
        Self {
            unit_scale,
            to_meters,
        }
    }

    fn world_to_render(self, v: f64) -> f64 {
        v * self.unit_scale
    }

    fn render_to_world(self, px: f64) -> f64 {
        px / self.unit_scale
    }

    fn world_to_meters(self, v: f64) -> f64 {
        v * self.to_meters
    }

    fn meters_to_world(self, m: f64) -> f64 {
        m / self.to_meters
    }

    fn meters_to_render(self, m: f64) -> f64 {
        (m / self.to_meters) * self.unit_scale
    }

    fn render_to_meters(self, px: f64) -> f64 {
        (px / self.unit_scale) * self.to_meters
    }

    fn render_area_to_world(self, area_px2: f64) -> f64 {
        area_px2 / (self.unit_scale * self.unit_scale)
    }

    fn format_world_length(self, units: &str, len_world: f64) -> String {
        match units {
            "m" => format!("{len_world:.2} m"),
            "mm" => format!("{len_world:.1} mm"),
            _ => format!("{len_world:.0} px"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CardinalSide {
    North,
    South,
    East,
    West,
}

impl CardinalSide {
    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "north" | "north_wall" => Some(Self::North),
            "south" | "south_wall" => Some(Self::South),
            "east" | "east_wall" => Some(Self::East),
            "west" | "west_wall" => Some(Self::West),
            _ => None,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::North => "north",
            Self::South => "south",
            Self::East => "east",
            Self::West => "west",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DoorSwingKind {
    InLeft,
    OutLeft,
    InRight,
    OutRight,
    None,
    Sliding,
}

impl DoorSwingKind {
    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "in" | "in_left" => Some(Self::InLeft),
            "out" | "out_left" => Some(Self::OutLeft),
            "in_right" => Some(Self::InRight),
            "out_right" => Some(Self::OutRight),
            "none" => Some(Self::None),
            "sliding" => Some(Self::Sliding),
            _ => None,
        }
    }

    const fn is_hinged(self) -> bool {
        matches!(
            self,
            Self::InLeft | Self::OutLeft | Self::InRight | Self::OutRight
        )
    }
}

#[derive(Debug, Clone)]
struct QuarterDisk {
    hinge: [f64; 2],
    radius: f64,
    u_jamb: [f64; 2],
    u_open: [f64; 2],
}

#[derive(Debug, Clone, Copy)]
struct ShrunkQuarterDisk {
    c0: [f64; 2],
    c1: [f64; 2],
    c2: [f64; 2],
    r_eff: f64,
    l_eff: f64,
}

impl QuarterDisk {
    fn aabb(&self) -> Rect2D {
        let j = [
            self.hinge[0] + self.u_jamb[0] * self.radius,
            self.hinge[1] + self.u_jamb[1] * self.radius,
        ];
        let o = [
            self.hinge[0] + self.u_open[0] * self.radius,
            self.hinge[1] + self.u_open[1] * self.radius,
        ];
        let diag = [
            self.hinge[0] + (self.u_jamb[0] + self.u_open[0]) * self.radius,
            self.hinge[1] + (self.u_jamb[1] + self.u_open[1]) * self.radius,
        ];
        let xs = [self.hinge[0], j[0], o[0], diag[0]];
        let ys = [self.hinge[1], j[1], o[1], diag[1]];
        Rect2D::new(
            xs.into_iter().fold(f64::INFINITY, f64::min),
            ys.into_iter().fold(f64::INFINITY, f64::min),
            xs.into_iter().fold(f64::NEG_INFINITY, f64::max),
            ys.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    }

    /// Exact open-interior quarter-disk vs AABB intersection test with boundary tolerance `eps`.
    ///
    /// Exploits the fact that `u_jamb` and `u_open` are axis-aligned orthonormal vectors in `plan`.
    fn intersects_rect(&self, rect: Rect2D, eps: f64) -> bool {
        if self.radius <= eps {
            return false;
        }
        let corners = [
            [rect.x0, rect.y0],
            [rect.x1, rect.y0],
            [rect.x1, rect.y1],
            [rect.x0, rect.y1],
        ];
        let mut a_min = f64::INFINITY;
        let mut a_max = f64::NEG_INFINITY;
        let mut b_min = f64::INFINITY;
        let mut b_max = f64::NEG_INFINITY;
        for c in corners {
            let vx = c[0] - self.hinge[0];
            let vy = c[1] - self.hinge[1];
            let a = vx * self.u_jamb[0] + vy * self.u_jamb[1];
            let b = vx * self.u_open[0] + vy * self.u_open[1];
            a_min = a_min.min(a);
            a_max = a_max.max(a);
            b_min = b_min.min(b);
            b_max = b_max.max(b);
        }
        let qa0 = a_min.max(eps);
        let qa1 = a_max;
        let qb0 = b_min.max(eps);
        let qb1 = b_max;
        if qa1 <= qa0 || qb1 <= qb0 {
            return false;
        }
        qa0.hypot(qb0) < self.radius - eps
    }

    fn contains_point_strict(&self, pt: [f64; 2], eps: f64) -> bool {
        let vx = pt[0] - self.hinge[0];
        let vy = pt[1] - self.hinge[1];
        let a = vx * self.u_jamb[0] + vy * self.u_jamb[1];
        let b = vx * self.u_open[0] + vy * self.u_open[1];
        a > eps && b > eps && a.hypot(b) < self.radius - eps
    }

    /// Computes the 3 corners `(c0, c1, c2)` and effective `(r_eff, l_eff)` of the inward-shrunk
    /// quarter-disk `{a > eps, b > eps, a^2 + b^2 < (r - eps)^2}`. Returns `None` if empty.
    fn shrunk_boundary(&self, eps: f64) -> Option<ShrunkQuarterDisk> {
        let r_eff = self.radius - eps;
        if r_eff <= eps * std::f64::consts::SQRT_2 + 1e-12 {
            return None;
        }
        let l_eff = (r_eff * r_eff - eps * eps).sqrt();
        let to_world = |a: f64, b: f64| -> [f64; 2] {
            [
                self.hinge[0] + a * self.u_jamb[0] + b * self.u_open[0],
                self.hinge[1] + a * self.u_jamb[1] + b * self.u_open[1],
            ]
        };
        Some(ShrunkQuarterDisk {
            c0: to_world(eps, eps),
            c1: to_world(l_eff, eps),
            c2: to_world(eps, l_eff),
            r_eff,
            l_eff,
        })
    }

    /// Exact analytical test: does the closed line segment `[p0, p1]` intersect the open interior
    /// of this inward-shrunk quarter-disk?
    fn segment_intersects_open(&self, p0: [f64; 2], p1: [f64; 2], eps: f64) -> bool {
        let r_eff = self.radius - eps;
        if r_eff <= eps * std::f64::consts::SQRT_2 + 1e-12 {
            return false;
        }
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;

        // Clip against linear half-planes a(P(t)) > eps and b(P(t)) > eps.
        for axis in [self.u_jamb, self.u_open] {
            let v0 = (p0[0] - self.hinge[0]) * axis[0] + (p0[1] - self.hinge[1]) * axis[1] - eps;
            let dv = dx * axis[0] + dy * axis[1];
            if dv.abs() <= 1e-15 {
                if v0 <= 0.0 {
                    return false;
                }
            } else {
                let t_root = -v0 / dv;
                if dv > 0.0 {
                    lo = lo.max(t_root);
                } else {
                    hi = hi.min(t_root);
                }
                if lo >= hi {
                    return false;
                }
            }
        }

        // Clip against open disk ||P(t) - hinge||^2 < r_eff^2.
        let rx = p0[0] - self.hinge[0];
        let ry = p0[1] - self.hinge[1];
        let qa = dx * dx + dy * dy;
        let qb = 2.0 * (rx * dx + ry * dy);
        let qc = rx * rx + ry * ry - r_eff * r_eff;
        if qa <= 1e-18 {
            return qc < -1e-15 && self.contains_point_strict(p0, eps);
        }
        let disc = qb * qb - 4.0 * qa * qc;
        if disc <= 0.0 {
            return false;
        }
        let sqrt_d = disc.sqrt();
        let t0 = (-qb - sqrt_d) / (2.0 * qa);
        let t1 = (-qb + sqrt_d) / (2.0 * qa);
        lo = lo.max(t0);
        hi = hi.min(t1);
        if hi - lo <= 1e-12 {
            return false;
        }
        let mid = 0.5 * (lo + hi);
        self.contains_point_strict([p0[0] + mid * dx, p0[1] + mid * dy], eps)
    }

    /// Exact analytical test: does the circular arc of `self` (radius `r - eps`, `a >= eps`,
    /// `b >= eps`) pass through the open interior of `other`?
    fn arc_intersects_open(&self, other: &Self, eps: f64) -> bool {
        let Some(ShrunkQuarterDisk {
            r_eff: r1_eff,
            l_eff: l1_eff,
            ..
        }) = self.shrunk_boundary(eps)
        else {
            return false;
        };
        let r2_eff = other.radius - eps;
        if r2_eff <= eps * std::f64::consts::SQRT_2 + 1e-12 {
            return false;
        }

        let theta_min = eps.atan2(l1_eff);
        let theta_max = l1_eff.atan2(eps);
        let mut intervals = vec![(theta_min, theta_max)];

        let clip_cos_gt = |curr: Vec<(f64, f64)>, phi: f64, rhs: f64| -> Vec<(f64, f64)> {
            if rhs >= 1.0 - 1e-15 {
                return Vec::new();
            }
            if rhs <= -1.0 {
                return curr;
            }
            let alpha = rhs.clamp(-1.0, 1.0).acos();
            let mut next = Vec::new();
            let two_pi = std::f64::consts::TAU;
            for (lo, hi) in curr {
                for k in -1..=1 {
                    let shift = (k as f64) * two_pi;
                    let alo = phi - alpha + shift;
                    let ahi = phi + alpha + shift;
                    let nlo = lo.max(alo);
                    let nhi = hi.min(ahi);
                    if nhi - nlo > 1e-12 {
                        next.push((nlo, nhi));
                    }
                }
            }
            next
        };

        // 1. Open disk of `other`: ||P(theta) - H2||^2 < r2_eff^2.
        let vx_w = other.hinge[0] - self.hinge[0];
        let vy_w = other.hinge[1] - self.hinge[1];
        let vx = vx_w * self.u_jamb[0] + vy_w * self.u_jamb[1];
        let vy = vx_w * self.u_open[0] + vy_w * self.u_open[1];
        let d = vx.hypot(vy);
        if d <= 1e-12 {
            if r1_eff >= r2_eff {
                return false;
            }
        } else {
            let rhs = (r1_eff * r1_eff + d * d - r2_eff * r2_eff) / (2.0 * r1_eff * d);
            intervals = clip_cos_gt(intervals, vy.atan2(vx), rhs);
            if intervals.is_empty() {
                return false;
            }
        }

        // 2 & 3. Quadrant half-planes of `other`: u · (P(theta) - H2) > eps.
        for axis in [other.u_jamb, other.u_open] {
            let nx = axis[0] * self.u_jamb[0] + axis[1] * self.u_jamb[1];
            let ny = axis[0] * self.u_open[0] + axis[1] * self.u_open[1];
            let base = (self.hinge[0] - other.hinge[0]) * axis[0]
                + (self.hinge[1] - other.hinge[1]) * axis[1];
            let rhs = (eps - base) / r1_eff;
            intervals = clip_cos_gt(intervals, ny.atan2(nx), rhs);
            if intervals.is_empty() {
                return false;
            }
        }

        // Verify an exact interior midpoint on any surviving sub-arc lies strictly inside `other`.
        for (lo, hi) in intervals {
            let mid = 0.5 * (lo + hi);
            let a = r1_eff * mid.cos();
            let b = r1_eff * mid.sin();
            let pt = [
                self.hinge[0] + a * self.u_jamb[0] + b * self.u_open[0],
                self.hinge[1] + a * self.u_jamb[1] + b * self.u_open[1],
            ];
            if other.contains_point_strict(pt, eps) {
                return true;
            }
        }
        false
    }

    /// Exact analytical open-interior intersection test between two quarter-disks with
    /// inward boundary tolerance `eps`.
    fn intersects_quarter_disk(&self, other: &Self, eps: f64) -> bool {
        let Some(ShrunkQuarterDisk {
            c0: c0_a,
            c1: c1_a,
            c2: c2_a,
            r_eff: r1_eff,
            ..
        }) = self.shrunk_boundary(eps)
        else {
            return false;
        };
        let Some(ShrunkQuarterDisk {
            c0: c0_b,
            c1: c1_b,
            c2: c2_b,
            r_eff: r2_eff,
            ..
        }) = other.shrunk_boundary(eps)
        else {
            return false;
        };
        let hd = (other.hinge[0] - self.hinge[0]).hypot(other.hinge[1] - self.hinge[1]);
        if hd >= r1_eff + r2_eff {
            return false;
        }
        let b1 = self.aabb();
        let b2 = other.aabb();
        let ix0 = b1.x0.max(b2.x0);
        let iy0 = b1.y0.max(b2.y0);
        let ix1 = b1.x1.min(b2.x1);
        let iy1 = b1.y1.min(b2.y1);
        if ix1 - ix0 <= 2.0 * eps || iy1 - iy0 <= 2.0 * eps {
            return false;
        }

        // 1. Interior containment witnesses (handles full containment Q1 ⊆ Q2 or Q2 ⊆ Q1).
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        let mid_arc_a = [
            self.hinge[0] + r1_eff * inv_sqrt2 * (self.u_jamb[0] + self.u_open[0]),
            self.hinge[1] + r1_eff * inv_sqrt2 * (self.u_jamb[1] + self.u_open[1]),
        ];
        let interior_a = [
            (c0_a[0] + mid_arc_a[0]) * 0.5,
            (c0_a[1] + mid_arc_a[1]) * 0.5,
        ];
        if other.contains_point_strict(interior_a, eps) {
            return true;
        }
        let mid_arc_b = [
            other.hinge[0] + r2_eff * inv_sqrt2 * (other.u_jamb[0] + other.u_open[0]),
            other.hinge[1] + r2_eff * inv_sqrt2 * (other.u_jamb[1] + other.u_open[1]),
        ];
        let interior_b = [
            (c0_b[0] + mid_arc_b[0]) * 0.5,
            (c0_b[1] + mid_arc_b[1]) * 0.5,
        ];
        if self.contains_point_strict(interior_b, eps) {
            return true;
        }

        // 2. Straight boundary segments against the opposing open quarter-disk.
        if other.segment_intersects_open(c0_a, c1_a, eps)
            || other.segment_intersects_open(c0_a, c2_a, eps)
            || self.segment_intersects_open(c0_b, c1_b, eps)
            || self.segment_intersects_open(c0_b, c2_b, eps)
        {
            return true;
        }

        // 3. Circular boundary arcs against the opposing open quarter-disk.
        self.arc_intersects_open(other, eps) || other.arc_intersects_open(self, eps)
    }
}

#[derive(Debug, Clone)]
struct ResolvedDoor {
    id: String,
    room_a: String,
    room_b: Option<String>,
    is_exterior: bool,
    egress: bool,
    p_start: [f64; 2],
    p_end: [f64; 2],
    /// Unit normal pointing into `room_b` (for `between`) or into `room_a` (for `on`).
    normal_in: [f64; 2],
    width_m: f64,
    swing_disk: Option<QuarterDisk>,
    /// Receiving room/corridor ID for hinged swing containment check (`None` for exterior out-swing, `none`, `sliding`).
    swing_space: Option<String>,
    provenance: SourceProvenance,
}

struct WallSpan {
    p0: [f64; 2],
    tangent: [f64; 2],
    /// Unit normal pointing into target interior (`room_a` for `on`, `room_b` for `between`).
    normal_in: [f64; 2],
    span_px: f64,
}

fn line_opt(prov: &SourceProvenance) -> Option<u32> {
    (prov.span.line > 0).then_some(prov.span.line)
}

fn clean_zero(v: f64) -> f64 {
    if v.abs() < 1e-9 { 0.0 } else { v }
}

fn shift_rect(rect: Rect2D, dx: f64, dy: f64) -> Rect2D {
    Rect2D::new(
        clean_zero(rect.x0 + dx),
        clean_zero(rect.y0 + dy),
        clean_zero(rect.x1 + dx),
        clean_zero(rect.y1 + dy),
    )
}

fn shift_point(pt: [f64; 2], dx: f64, dy: f64) -> [f64; 2] {
    [clean_zero(pt[0] + dx), clean_zero(pt[1] + dy)]
}

fn shift_graphic(graphic: &mut SceneGraphic, dx: f64, dy: f64) {
    match graphic {
        SceneGraphic::Line { p0, p1, .. } => {
            *p0 = shift_point(*p0, dx, dy);
            *p1 = shift_point(*p1, dx, dy);
        }
        SceneGraphic::Polyline { points, .. } => {
            for pt in points {
                *pt = shift_point(*pt, dx, dy);
            }
        }
        SceneGraphic::Arc { center, .. } | SceneGraphic::Circle { center, .. } => {
            *center = shift_point(*center, dx, dy);
        }
        SceneGraphic::Dimension { p0, p1, .. } => {
            *p0 = shift_point(*p0, dx, dy);
            *p1 = shift_point(*p1, dx, dy);
        }
        SceneGraphic::Text { pos, .. } => {
            *pos = shift_point(*pos, dx, dy);
        }
    }
}

fn union_rect(acc: Option<Rect2D>, r: Rect2D) -> Rect2D {
    match acc {
        Some(prev) => Rect2D::new(
            prev.x0.min(r.x0),
            prev.y0.min(r.y0),
            prev.x1.max(r.x1),
            prev.y1.max(r.y1),
        ),
        None => r,
    }
}

fn extra_num(node: &ResolvedNode, key: &str) -> Option<f64> {
    match node.extra_args.get(key) {
        Some(Value::Number(n)) if n.is_finite() => Some(*n),
        _ => None,
    }
}

fn item_num(item: &ResolvedItem, key: &str) -> Option<f64> {
    match item.named_args.get(key) {
        Some(Value::Number(n)) if n.is_finite() => Some(*n),
        _ => None,
    }
}

fn item_bool(item: &ResolvedItem, key: &str) -> Option<bool> {
    match item.named_args.get(key) {
        Some(Value::Bool(b)) => Some(*b),
        _ => None,
    }
}

fn item_str<'a>(item: &'a ResolvedItem, key: &str) -> Option<&'a str> {
    match item.named_args.get(key) {
        Some(Value::Str(s) | Value::Ident(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn positive_wrap_width(inner: f64) -> Option<f32> {
    let w = inner as f32;
    (inner > 0.0 && w.is_finite() && w > 0.0).then_some(w)
}

fn effective_sublabel_size(font_size: f64) -> f64 {
    (font_size * 0.85).max(9.0)
}

fn node_physical_size_px(
    node: &ResolvedNode,
    scale: PlanScale,
    tokens: ThemeTokens,
    measurer: &mut TextMeasurer,
) -> (f64, f64) {
    match node.kind {
        NodeKind::Room => {
            let w = node.fixed_w.map_or_else(
                || scale.meters_to_render(DEFAULT_ROOM_W_M),
                |v| scale.world_to_render(v),
            );
            let h = node.fixed_h.map_or_else(
                || scale.meters_to_render(DEFAULT_ROOM_H_M),
                |v| scale.world_to_render(v),
            );
            (w, h)
        }
        NodeKind::Corridor => {
            let w = node.fixed_w.map_or_else(
                || scale.meters_to_render(DEFAULT_CORRIDOR_W_M),
                |v| scale.world_to_render(v),
            );
            let h = node.fixed_h.map_or_else(
                || scale.meters_to_render(DEFAULT_CORRIDOR_H_M),
                |v| scale.world_to_render(v),
            );
            (w, h)
        }
        NodeKind::Wall => {
            let thickness_px = extra_num(node, "thickness").map_or_else(
                || scale.meters_to_render(DEFAULT_WALL_THICKNESS_M),
                |v| scale.world_to_render(v),
            );
            let default_len_px = scale.meters_to_render(DEFAULT_WALL_LENGTH_M);
            match (node.fixed_w, node.fixed_h) {
                (Some(w), Some(h)) => (scale.world_to_render(w), scale.world_to_render(h)),
                (Some(w), None) => (scale.world_to_render(w), thickness_px),
                (None, Some(h)) => (thickness_px, scale.world_to_render(h)),
                (None, None) => (thickness_px, default_len_px),
            }
        }
        NodeKind::Fixture => {
            let w = node.fixed_w.map_or_else(
                || scale.meters_to_render(DEFAULT_FIXTURE_W_M),
                |v| scale.world_to_render(v),
            );
            let h = node.fixed_h.map_or_else(
                || scale.meters_to_render(DEFAULT_FIXTURE_H_M),
                |v| scale.world_to_render(v),
            );
            (w, h)
        }
        _ => {
            // Callout or fallback solid node: measured text bounds.
            let font_size = node.font_size.unwrap_or(tokens.label_pt);
            let sub_size = effective_sublabel_size(font_size);
            let pad_x = node.pad.map_or(tokens.pad_x, |p| scale.world_to_render(p));
            let pad_y = node.pad.map_or(tokens.pad_y, |p| scale.world_to_render(p));
            let fixed_w_px = node.fixed_w.map(|v| scale.world_to_render(v));
            let fixed_h_px = node.fixed_h.map(|v| scale.world_to_render(v));
            let wrap = fixed_w_px.and_then(|fw| positive_wrap_width(fw - 2.0 * pad_x));
            let label_layout = if node.label.is_empty() {
                TextLayout::default()
            } else {
                measurer.layout_text(&node.label, font_size as f32, 600, false, wrap)
            };
            let sub_layout = node
                .sublabel
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|sub| measurer.layout_text(sub, sub_size as f32, 400, true, wrap));
            let (sub_w, sub_h) = match sub_layout {
                Some(l) if !l.lines.is_empty() => (l.width, l.height),
                _ => (0.0, 0.0),
            };
            let sub_gap = if !label_layout.lines.is_empty() && sub_h > 0.0 {
                2.0
            } else {
                0.0
            };
            let w = fixed_w_px.unwrap_or_else(|| {
                (label_layout.width.max(sub_w) + 2.0 * pad_x).max(MIN_CALLOUT_W_PX)
            });
            let h = fixed_h_px.unwrap_or_else(|| {
                (label_layout.height + sub_h + sub_gap + 2.0 * pad_y).max(MIN_CALLOUT_H_PX)
            });
            (w, h)
        }
    }
}

/// Returns `(label, sublabel, font_size, fits)`. Fixed fixture titles wrap at word
/// boundaries first, recovering padding and at most two px of size before breaking a word.
fn layout_node_labels(
    node: &ResolvedNode,
    rect: Rect2D,
    tokens: ThemeTokens,
    measurer: &mut TextMeasurer,
) -> (String, Option<String>, f64, bool) {
    let font_size = node.font_size.unwrap_or(if node.kind.is_container() {
        tokens.zone_label_pt
    } else {
        tokens.label_pt
    });
    let sub_size = effective_sublabel_size(font_size);
    let inner_pad = if node.kind.is_container() {
        CONTAINER_HEADER_PAD_X
    } else {
        16.0
    };
    let max_w = positive_wrap_width(rect.width() - inner_pad);
    let sub_layout = node
        .sublabel
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|s| measurer.layout_text(s, sub_size as f32, 400, true, max_w))
        .filter(|l| !l.lines.is_empty());
    let sublabel = sub_layout.as_ref().map(|l| l.lines.join("\n"));
    if node.kind == NodeKind::Fixture && !node.label.is_empty() {
        let sub_block = sub_layout.as_ref().map_or(0.0, |l| l.height + 2.0);
        let fit = measurer.fit_fixture_text(
            &node.label,
            font_size,
            rect.width(),
            (rect.height() - FIXTURE_TEXT_INSET_Y_PX - sub_block).max(0.0),
        );
        return (
            fit.layout.lines.join("\n"),
            sublabel,
            fit.font_size,
            fit.fits,
        );
    }
    let label = if node.label.is_empty() {
        String::new()
    } else {
        measurer
            .layout_text(&node.label, font_size as f32, 600, false, max_w)
            .lines
            .join("\n")
    };
    (label, sublabel, font_size, true)
}

fn constraint_target_id(op: &ConstraintOp) -> &str {
    match op {
        ConstraintOp::EastOf { target, .. }
        | ConstraintOp::WestOf { target, .. }
        | ConstraintOp::NorthOf { target, .. }
        | ConstraintOp::SouthOf { target, .. }
        | ConstraintOp::AlignX { target }
        | ConstraintOp::AlignY { target }
        | ConstraintOp::AlignLeft { target }
        | ConstraintOp::AlignRight { target }
        | ConstraintOp::AlignTop { target }
        | ConstraintOp::AlignBottom { target }
        | ConstraintOp::Flush { target, .. }
        | ConstraintOp::Inside { target, .. } => target.as_str(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlanAxis {
    Left = 0,
    Right = 1,
    Top = 2,
    Bottom = 3,
}

#[derive(Debug, Clone, Copy)]
enum PlanRuleOp {
    Eq,
    Ge,
}

#[derive(Debug, Clone)]
struct PlanLinearRule {
    terms: Vec<(usize, PlanAxis, f64)>,
    op: PlanRuleOp,
    rhs: f64,
    strength: Strength,
}

impl PlanLinearRule {
    fn diff(
        a_node: usize,
        a_axis: PlanAxis,
        b_node: usize,
        b_axis: PlanAxis,
        op: PlanRuleOp,
        rhs: f64,
        strength: Strength,
    ) -> Self {
        Self {
            terms: vec![(a_node, a_axis, 1.0), (b_node, b_axis, -1.0)],
            op,
            rhs,
            strength,
        }
    }

    fn single(node: usize, axis: PlanAxis, op: PlanRuleOp, rhs: f64, strength: Strength) -> Self {
        Self {
            terms: vec![(node, axis, 1.0)],
            op,
            rhs,
            strength,
        }
    }

    fn to_kasuari(&self, vars: &[[Variable; 4]]) -> Constraint {
        let terms: Vec<Term> = self
            .terms
            .iter()
            .map(|&(idx, axis, coeff)| Term::new(vars[idx][axis as usize], coeff))
            .collect();
        let expr = Expression::new(terms, -self.rhs);
        let op = match self.op {
            PlanRuleOp::Eq => RelationalOperator::Equal,
            PlanRuleOp::Ge => RelationalOperator::GreaterOrEqual,
        };
        Constraint::new(expr, op, self.strength)
    }
}

#[derive(Debug, Clone)]
struct PlanTaggedGroup {
    target_id: String,
    description: String,
    provenance: SourceProvenance,
    rules: Vec<PlanLinearRule>,
}

fn check_plan_hard_sat(
    n_nodes: usize,
    base_rules: &[PlanLinearRule],
    groups: &[PlanTaggedGroup],
    active: &[usize],
) -> Result<bool, CompileError> {
    let mut solver = Solver::new();
    let vars: Vec<[Variable; 4]> = (0..n_nodes)
        .map(|_| {
            [
                Variable::new(),
                Variable::new(),
                Variable::new(),
                Variable::new(),
            ]
        })
        .collect();
    for rule in base_rules {
        match solver.add_constraint(rule.to_kasuari(&vars)) {
            Ok(()) | Err(AddConstraintError::DuplicateConstraint) => {}
            Err(AddConstraintError::UnsatisfiableConstraint) => return Ok(false),
            Err(AddConstraintError::InternalSolverError(e)) => {
                return Err(CompileError::SolverInternal(e.to_string()));
            }
        }
    }
    for &g_idx in active {
        for rule in &groups[g_idx].rules {
            match solver.add_constraint(rule.to_kasuari(&vars)) {
                Ok(()) | Err(AddConstraintError::DuplicateConstraint) => {}
                Err(AddConstraintError::UnsatisfiableConstraint) => return Ok(false),
                Err(AddConstraintError::InternalSolverError(e)) => {
                    return Err(CompileError::SolverInternal(e.to_string()));
                }
            }
        }
    }
    Ok(true)
}

fn quickxplain_plan(
    n_nodes: usize,
    base_rules: &[PlanLinearRule],
    groups: &[PlanTaggedGroup],
    bg: &[usize],
    cands: &[usize],
) -> Result<Vec<usize>, CompileError> {
    if !bg.is_empty() && !check_plan_hard_sat(n_nodes, base_rules, groups, bg)? {
        return Ok(Vec::new());
    }
    if cands.len() <= 1 {
        return Ok(cands.to_vec());
    }
    let mid = cands.len() / 2;
    let (c1, c2) = cands.split_at(mid);

    let mut bg_c1 = Vec::with_capacity(bg.len() + c1.len());
    bg_c1.extend_from_slice(bg);
    bg_c1.extend_from_slice(c1);
    let d2 = quickxplain_plan(n_nodes, base_rules, groups, &bg_c1, c2)?;

    let mut bg_d2 = Vec::with_capacity(bg.len() + d2.len());
    bg_d2.extend_from_slice(bg);
    bg_d2.extend_from_slice(&d2);
    let d1 = quickxplain_plan(n_nodes, base_rules, groups, &bg_d2, c1)?;

    let mut out = d1;
    out.extend(d2);
    Ok(out)
}

fn partition_plan_hard_components(n_nodes: usize, groups: &[PlanTaggedGroup]) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..n_nodes).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            let gp = parent[parent[x]];
            parent[x] = gp;
            x = gp;
        }
        x
    }
    for g in groups {
        let mut first: Option<usize> = None;
        for r in &g.rules {
            for &(n_idx, _, _) in &r.terms {
                match first {
                    None => first = Some(n_idx),
                    Some(f) => {
                        let rf = find(&mut parent, f);
                        let rn = find(&mut parent, n_idx);
                        if rf != rn {
                            if rf < rn {
                                parent[rn] = rf;
                            } else {
                                parent[rf] = rn;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (g_idx, g) in groups.iter().enumerate() {
        let rep = g
            .rules
            .iter()
            .flat_map(|r| r.terms.iter().map(|&(n_idx, _, _)| n_idx))
            .next()
            .map_or(0, |n| find(&mut parent, n));
        buckets.entry(rep).or_default().push(g_idx);
    }
    buckets.into_values().collect()
}

fn plan_constraint_gap_px(
    diagram: &ResolvedDiagram,
    node_idx: usize,
    target_idx: usize,
    explicit_gap: Option<f64>,
    scale: PlanScale,
    default_gap_px: f64,
    child_gap_px: f64,
) -> f64 {
    if let Some(g) = explicit_gap {
        return scale.world_to_render(g);
    }
    let same_container = diagram.nodes[node_idx].parent_id.is_some()
        && diagram.nodes[node_idx].parent_id == diagram.nodes[target_idx].parent_id;
    if same_container {
        child_gap_px
    } else {
        default_gap_px
    }
}

fn build_plan_constraint_rules(
    node_idx: usize,
    target_idx: usize,
    op: &ConstraintOp,
    gap_px: f64,
    scale: PlanScale,
) -> Vec<PlanLinearRule> {
    let s = Strength::REQUIRED;
    match op {
        ConstraintOp::EastOf { flush: true, .. } => vec![PlanLinearRule::diff(
            node_idx,
            PlanAxis::Left,
            target_idx,
            PlanAxis::Right,
            PlanRuleOp::Eq,
            0.0,
            s,
        )],
        ConstraintOp::EastOf { flush: false, .. } => vec![PlanLinearRule::diff(
            node_idx,
            PlanAxis::Left,
            target_idx,
            PlanAxis::Right,
            PlanRuleOp::Ge,
            gap_px,
            s,
        )],
        ConstraintOp::WestOf { flush: true, .. } => vec![PlanLinearRule::diff(
            target_idx,
            PlanAxis::Left,
            node_idx,
            PlanAxis::Right,
            PlanRuleOp::Eq,
            0.0,
            s,
        )],
        ConstraintOp::WestOf { flush: false, .. } => vec![PlanLinearRule::diff(
            target_idx,
            PlanAxis::Left,
            node_idx,
            PlanAxis::Right,
            PlanRuleOp::Ge,
            gap_px,
            s,
        )],
        ConstraintOp::NorthOf { flush: true, .. } => vec![PlanLinearRule::diff(
            target_idx,
            PlanAxis::Top,
            node_idx,
            PlanAxis::Bottom,
            PlanRuleOp::Eq,
            0.0,
            s,
        )],
        ConstraintOp::NorthOf { flush: false, .. } => vec![PlanLinearRule::diff(
            target_idx,
            PlanAxis::Top,
            node_idx,
            PlanAxis::Bottom,
            PlanRuleOp::Ge,
            gap_px,
            s,
        )],
        ConstraintOp::SouthOf { flush: true, .. } => vec![PlanLinearRule::diff(
            node_idx,
            PlanAxis::Top,
            target_idx,
            PlanAxis::Bottom,
            PlanRuleOp::Eq,
            0.0,
            s,
        )],
        ConstraintOp::SouthOf { flush: false, .. } => vec![PlanLinearRule::diff(
            node_idx,
            PlanAxis::Top,
            target_idx,
            PlanAxis::Bottom,
            PlanRuleOp::Ge,
            gap_px,
            s,
        )],
        ConstraintOp::AlignX { .. } => vec![PlanLinearRule {
            terms: vec![
                (node_idx, PlanAxis::Left, 1.0),
                (node_idx, PlanAxis::Right, 1.0),
                (target_idx, PlanAxis::Left, -1.0),
                (target_idx, PlanAxis::Right, -1.0),
            ],
            op: PlanRuleOp::Eq,
            rhs: 0.0,
            strength: s,
        }],
        ConstraintOp::AlignY { .. } => vec![PlanLinearRule {
            terms: vec![
                (node_idx, PlanAxis::Top, 1.0),
                (node_idx, PlanAxis::Bottom, 1.0),
                (target_idx, PlanAxis::Top, -1.0),
                (target_idx, PlanAxis::Bottom, -1.0),
            ],
            op: PlanRuleOp::Eq,
            rhs: 0.0,
            strength: s,
        }],
        ConstraintOp::AlignLeft { .. } => vec![PlanLinearRule::diff(
            node_idx,
            PlanAxis::Left,
            target_idx,
            PlanAxis::Left,
            PlanRuleOp::Eq,
            0.0,
            s,
        )],
        ConstraintOp::AlignRight { .. } => vec![PlanLinearRule::diff(
            node_idx,
            PlanAxis::Right,
            target_idx,
            PlanAxis::Right,
            PlanRuleOp::Eq,
            0.0,
            s,
        )],
        ConstraintOp::AlignTop { .. } => vec![PlanLinearRule::diff(
            node_idx,
            PlanAxis::Top,
            target_idx,
            PlanAxis::Top,
            PlanRuleOp::Eq,
            0.0,
            s,
        )],
        ConstraintOp::AlignBottom { .. } => vec![PlanLinearRule::diff(
            node_idx,
            PlanAxis::Bottom,
            target_idx,
            PlanAxis::Bottom,
            PlanRuleOp::Eq,
            0.0,
            s,
        )],
        ConstraintOp::Flush { side, .. } => {
            let rule = match side {
                FlushSide::East => PlanLinearRule::diff(
                    node_idx,
                    PlanAxis::Left,
                    target_idx,
                    PlanAxis::Right,
                    PlanRuleOp::Eq,
                    0.0,
                    s,
                ),
                FlushSide::West => PlanLinearRule::diff(
                    target_idx,
                    PlanAxis::Left,
                    node_idx,
                    PlanAxis::Right,
                    PlanRuleOp::Eq,
                    0.0,
                    s,
                ),
                FlushSide::North => PlanLinearRule::diff(
                    target_idx,
                    PlanAxis::Top,
                    node_idx,
                    PlanAxis::Bottom,
                    PlanRuleOp::Eq,
                    0.0,
                    s,
                ),
                FlushSide::South => PlanLinearRule::diff(
                    node_idx,
                    PlanAxis::Top,
                    target_idx,
                    PlanAxis::Bottom,
                    PlanRuleOp::Eq,
                    0.0,
                    s,
                ),
            };
            vec![rule]
        }
        ConstraintOp::Inside { pad, .. } => {
            let pad_px = pad.map_or(0.0, |p| scale.world_to_render(p));
            vec![
                PlanLinearRule::diff(
                    node_idx,
                    PlanAxis::Left,
                    target_idx,
                    PlanAxis::Left,
                    PlanRuleOp::Ge,
                    pad_px,
                    s,
                ),
                PlanLinearRule::diff(
                    target_idx,
                    PlanAxis::Right,
                    node_idx,
                    PlanAxis::Right,
                    PlanRuleOp::Ge,
                    pad_px,
                    s,
                ),
                PlanLinearRule::diff(
                    node_idx,
                    PlanAxis::Top,
                    target_idx,
                    PlanAxis::Top,
                    PlanRuleOp::Ge,
                    pad_px,
                    s,
                ),
                PlanLinearRule::diff(
                    target_idx,
                    PlanAxis::Bottom,
                    node_idx,
                    PlanAxis::Bottom,
                    PlanRuleOp::Ge,
                    pad_px,
                    s,
                ),
            ]
        }
    }
}

fn dyadic_soft(base_units: u64, seq: usize) -> Strength {
    const DYADIC_SCALE: f64 = 65_536.0;
    let band = (base_units / 64).max(1);
    let drop = (seq as u64).min(band);
    Strength::new(((base_units - drop) as f64) / DYADIC_SCALE)
}

fn verify_plan_layout_residuals(
    diagram: &ResolvedDiagram,
    sizes_px: &[(f64, f64)],
    rects: &BTreeMap<String, Rect2D>,
    id_to_idx: &BTreeMap<&str, usize>,
    scale: PlanScale,
    default_gap_px: f64,
    child_gap_px: f64,
) -> Result<(), CompileError> {
    let tol = PLAN_HARD_RESIDUAL_TOL_PX;

    for (idx, node) in diagram.nodes.iter().enumerate() {
        let Some(&r) = rects.get(&node.id) else {
            return Err(CompileError::SolverInternal(format!(
                "missing solved rectangle for plan node `{}`",
                node.id
            )));
        };
        let (w_px, h_px) = sizes_px[idx];
        if ((r.x1 - r.x0) - w_px).abs() > tol || ((r.y1 - r.y0) - h_px).abs() > tol {
            return Err(CompileError::SolverInternal(format!(
                "fixed extent residual exceeded on `{}`: got ({:.4}, {:.4}), expected ({:.4}, {:.4})",
                node.id,
                r.x1 - r.x0,
                r.y1 - r.y0,
                w_px,
                h_px
            )));
        }
        let parent_rect = node
            .parent_id
            .as_deref()
            .and_then(|pid| rects.get(pid).copied());
        if let Some(x_w) = extra_num(node, "x") {
            let expected_x = parent_rect.map_or(0.0, |p| p.x0) + scale.world_to_render(x_w);
            if (r.x0 - expected_x).abs() > tol {
                return Err(CompileError::SolverInternal(format!(
                    "explicit x pin residual exceeded on `{}`: got {:.4}, expected {:.4}",
                    node.id, r.x0, expected_x
                )));
            }
        }
        if let Some(y_w) = extra_num(node, "y") {
            let expected_y = parent_rect.map_or(0.0, |p| p.y0) + scale.world_to_render(y_w);
            if (r.y0 - expected_y).abs() > tol {
                return Err(CompileError::SolverInternal(format!(
                    "explicit y pin residual exceeded on `{}`: got {:.4}, expected {:.4}",
                    node.id, r.y0, expected_y
                )));
            }
        }
    }

    for c in &diagram.constraints {
        let target_id = constraint_target_id(&c.op);
        let Some(&node_idx) = id_to_idx.get(c.node_id.as_str()) else {
            continue;
        };
        let Some(&target_idx) = id_to_idx.get(target_id) else {
            continue;
        };
        let r = rects[&c.node_id];
        let t = rects[target_id];
        let ok = match &c.op {
            ConstraintOp::EastOf { gap, flush, .. } => {
                if *flush {
                    (r.x0 - t.x1).abs() <= tol
                } else {
                    let g = plan_constraint_gap_px(
                        diagram,
                        node_idx,
                        target_idx,
                        *gap,
                        scale,
                        default_gap_px,
                        child_gap_px,
                    );
                    r.x0 - t.x1 >= g - tol
                }
            }
            ConstraintOp::WestOf { gap, flush, .. } => {
                if *flush {
                    (t.x0 - r.x1).abs() <= tol
                } else {
                    let g = plan_constraint_gap_px(
                        diagram,
                        node_idx,
                        target_idx,
                        *gap,
                        scale,
                        default_gap_px,
                        child_gap_px,
                    );
                    t.x0 - r.x1 >= g - tol
                }
            }
            ConstraintOp::NorthOf { gap, flush, .. } => {
                if *flush {
                    (t.y0 - r.y1).abs() <= tol
                } else {
                    let g = plan_constraint_gap_px(
                        diagram,
                        node_idx,
                        target_idx,
                        *gap,
                        scale,
                        default_gap_px,
                        child_gap_px,
                    );
                    t.y0 - r.y1 >= g - tol
                }
            }
            ConstraintOp::SouthOf { gap, flush, .. } => {
                if *flush {
                    (r.y0 - t.y1).abs() <= tol
                } else {
                    let g = plan_constraint_gap_px(
                        diagram,
                        node_idx,
                        target_idx,
                        *gap,
                        scale,
                        default_gap_px,
                        child_gap_px,
                    );
                    r.y0 - t.y1 >= g - tol
                }
            }
            ConstraintOp::AlignX { .. } => ((r.x0 + r.x1) - (t.x0 + t.x1)).abs() <= tol,
            ConstraintOp::AlignY { .. } => ((r.y0 + r.y1) - (t.y0 + t.y1)).abs() <= tol,
            ConstraintOp::AlignLeft { .. } => (r.x0 - t.x0).abs() <= tol,
            ConstraintOp::AlignRight { .. } => (r.x1 - t.x1).abs() <= tol,
            ConstraintOp::AlignTop { .. } => (r.y0 - t.y0).abs() <= tol,
            ConstraintOp::AlignBottom { .. } => (r.y1 - t.y1).abs() <= tol,
            ConstraintOp::Flush { side, .. } => match side {
                FlushSide::East => (r.x0 - t.x1).abs() <= tol,
                FlushSide::West => (t.x0 - r.x1).abs() <= tol,
                FlushSide::North => (t.y0 - r.y1).abs() <= tol,
                FlushSide::South => (r.y0 - t.y1).abs() <= tol,
            },
            ConstraintOp::Inside { pad, .. } => {
                let pad_px = pad.map_or(0.0, |p| scale.world_to_render(p));
                r.x0 - t.x0 >= pad_px - tol
                    && t.x1 - r.x1 >= pad_px - tol
                    && r.y0 - t.y0 >= pad_px - tol
                    && t.y1 - r.y1 >= pad_px - tol
            }
        };
        if !ok {
            return Err(CompileError::SolverInternal(format!(
                "constraint residual exceeded for `{}` relative to `{target_id}`",
                c.node_id
            )));
        }
    }
    Ok(())
}

enum PlanSolveResult {
    Solved(BTreeMap<String, Rect2D>),
    Overconstrained(Vec<ConflictStatement>),
}

/// Solves ALL top-level and child plan nodes in a single unified `kasuari` system, honoring
/// exact physical extents, explicit top-level and parent-relative `x`/`y` pins, `inside(pad=)`,
/// and cross-scope constraints with QuickXplain MUS extraction and post-solve residual checks.
fn solve_plan_layout(
    diagram: &ResolvedDiagram,
    scale: PlanScale,
    tokens: ThemeTokens,
    measurer: &mut TextMeasurer,
    canvas_pad: f64,
    default_gap_px: f64,
) -> Result<PlanSolveResult, CompileError> {
    let n_nodes = diagram.nodes.len();
    if n_nodes == 0 {
        return Ok(PlanSolveResult::Solved(BTreeMap::new()));
    }

    let child_gap_px = scale.meters_to_render(0.4);
    let id_to_idx: BTreeMap<&str, usize> = diagram
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.as_str(), i))
        .collect();
    let sizes_px: Vec<(f64, f64)> = diagram
        .nodes
        .iter()
        .map(|node| node_physical_size_px(node, scale, tokens, measurer))
        .collect();

    let mut base_rules: Vec<PlanLinearRule> = Vec::with_capacity(n_nodes * 2);
    let mut groups: Vec<PlanTaggedGroup> = Vec::new();

    // 1. Base axioms + fixed extents + explicit top-level & parent-relative x/y pins.
    for (idx, node) in diagram.nodes.iter().enumerate() {
        let (w_px, h_px) = sizes_px[idx];
        base_rules.push(PlanLinearRule::diff(
            idx,
            PlanAxis::Right,
            idx,
            PlanAxis::Left,
            PlanRuleOp::Ge,
            PLAN_MIN_FIXED_EXTENT_PX,
            Strength::REQUIRED,
        ));
        base_rules.push(PlanLinearRule::diff(
            idx,
            PlanAxis::Bottom,
            idx,
            PlanAxis::Top,
            PlanRuleOp::Ge,
            PLAN_MIN_FIXED_EXTENT_PX,
            Strength::REQUIRED,
        ));

        groups.push(PlanTaggedGroup {
            target_id: node.id.clone(),
            description: format!("fixed width of '{}'", node.id),
            provenance: node.provenance.clone(),
            rules: vec![PlanLinearRule::diff(
                idx,
                PlanAxis::Right,
                idx,
                PlanAxis::Left,
                PlanRuleOp::Eq,
                w_px,
                Strength::REQUIRED,
            )],
        });
        groups.push(PlanTaggedGroup {
            target_id: node.id.clone(),
            description: format!("fixed height of '{}'", node.id),
            provenance: node.provenance.clone(),
            rules: vec![PlanLinearRule::diff(
                idx,
                PlanAxis::Bottom,
                idx,
                PlanAxis::Top,
                PlanRuleOp::Eq,
                h_px,
                Strength::REQUIRED,
            )],
        });

        let parent_idx = node
            .parent_id
            .as_deref()
            .and_then(|pid| id_to_idx.get(pid).copied());

        if let Some(x_w) = extra_num(node, "x") {
            let x_px = scale.world_to_render(x_w);
            let (rule, desc) = match parent_idx {
                Some(p_idx) => (
                    PlanLinearRule::diff(
                        idx,
                        PlanAxis::Left,
                        p_idx,
                        PlanAxis::Left,
                        PlanRuleOp::Eq,
                        x_px,
                        Strength::REQUIRED,
                    ),
                    format!(
                        "explicit x={x_w} of '{}' inside '{}'",
                        node.id, diagram.nodes[p_idx].id
                    ),
                ),
                None => (
                    PlanLinearRule::single(
                        idx,
                        PlanAxis::Left,
                        PlanRuleOp::Eq,
                        x_px,
                        Strength::REQUIRED,
                    ),
                    format!("explicit x={x_w} of '{}'", node.id),
                ),
            };
            groups.push(PlanTaggedGroup {
                target_id: node.id.clone(),
                description: desc,
                provenance: node.provenance.clone(),
                rules: vec![rule],
            });
        }

        if let Some(y_w) = extra_num(node, "y") {
            let y_px = scale.world_to_render(y_w);
            let (rule, desc) = match parent_idx {
                Some(p_idx) => (
                    PlanLinearRule::diff(
                        idx,
                        PlanAxis::Top,
                        p_idx,
                        PlanAxis::Top,
                        PlanRuleOp::Eq,
                        y_px,
                        Strength::REQUIRED,
                    ),
                    format!(
                        "explicit y={y_w} of '{}' inside '{}'",
                        node.id, diagram.nodes[p_idx].id
                    ),
                ),
                None => (
                    PlanLinearRule::single(
                        idx,
                        PlanAxis::Top,
                        PlanRuleOp::Eq,
                        y_px,
                        Strength::REQUIRED,
                    ),
                    format!("explicit y={y_w} of '{}'", node.id),
                ),
            };
            groups.push(PlanTaggedGroup {
                target_id: node.id.clone(),
                description: desc,
                provenance: node.provenance.clone(),
                rules: vec![rule],
            });
        }
    }

    // 2. All explicit pipe constraints across all scopes (including Inside(pad=) and cross-parent).
    for c in &diagram.constraints {
        let target_id = constraint_target_id(&c.op);
        let Some(&node_idx) = id_to_idx.get(c.node_id.as_str()) else {
            continue;
        };
        let Some(&target_idx) = id_to_idx.get(target_id) else {
            continue;
        };
        let explicit_gap = match &c.op {
            ConstraintOp::EastOf { gap, .. }
            | ConstraintOp::WestOf { gap, .. }
            | ConstraintOp::NorthOf { gap, .. }
            | ConstraintOp::SouthOf { gap, .. } => *gap,
            _ => None,
        };
        let gap_px = plan_constraint_gap_px(
            diagram,
            node_idx,
            target_idx,
            explicit_gap,
            scale,
            default_gap_px,
            child_gap_px,
        );
        let rules = build_plan_constraint_rules(node_idx, target_idx, &c.op, gap_px, scale);
        let description = c
            .provenance
            .statement
            .clone()
            .filter(|s| !s.is_empty() && !s.contains('\n') && !s.contains('\r') && s.len() <= 120)
            .unwrap_or_else(|| format!("`{}` constrained relative to `{target_id}`", c.node_id));
        groups.push(PlanTaggedGroup {
            target_id: c.node_id.clone(),
            description,
            provenance: c.provenance.clone(),
            rules,
        });
    }

    // 3. Hard satisfiability check per connected component + exact QuickXplain MUS on UNSAT.
    for comp in partition_plan_hard_components(n_nodes, &groups) {
        if !check_plan_hard_sat(n_nodes, &base_rules, &groups, &comp)? {
            let mus = quickxplain_plan(n_nodes, &base_rules, &groups, &[], &comp)?;
            let mut conflicts: Vec<ConflictStatement> = mus
                .into_iter()
                .map(|g_idx| ConflictStatement {
                    target_id: groups[g_idx].target_id.clone(),
                    description: groups[g_idx].description.clone(),
                    provenance: groups[g_idx].provenance.clone(),
                })
                .collect();
            conflicts.sort_by(|a, b| {
                (
                    a.provenance.span.line,
                    a.provenance.span.col,
                    a.target_id.as_str(),
                    a.description.as_str(),
                )
                    .cmp(&(
                        b.provenance.span.line,
                        b.provenance.span.col,
                        b.target_id.as_str(),
                        b.description.as_str(),
                    ))
            });
            return Ok(PlanSolveResult::Overconstrained(conflicts));
        }
    }

    // 4. Deterministic soft preferences (strictly below Strength::REQUIRED).
    let mut soft_rules: Vec<PlanLinearRule> = Vec::new();
    let mut seq_gap = 0usize;
    let mut seq_stagger = 0usize;
    let mut seq_margin = 0usize;
    let mut seq_align = 0usize;
    let mut seq_origin = 0usize;

    // 4a. Preferred exact gap + weak perpendicular alignment for directional constraints.
    for c in &diagram.constraints {
        let target_id = constraint_target_id(&c.op);
        let Some(&node_idx) = id_to_idx.get(c.node_id.as_str()) else {
            continue;
        };
        let Some(&target_idx) = id_to_idx.get(target_id) else {
            continue;
        };
        match &c.op {
            ConstraintOp::EastOf { gap, flush, .. } => {
                if !*flush {
                    let g = plan_constraint_gap_px(
                        diagram,
                        node_idx,
                        target_idx,
                        *gap,
                        scale,
                        default_gap_px,
                        child_gap_px,
                    );
                    soft_rules.push(PlanLinearRule::diff(
                        node_idx,
                        PlanAxis::Left,
                        target_idx,
                        PlanAxis::Right,
                        PlanRuleOp::Eq,
                        g,
                        dyadic_soft(64 * 65_536, seq_gap),
                    ));
                    seq_gap += 1;
                }
                soft_rules.push(PlanLinearRule::diff(
                    node_idx,
                    PlanAxis::Top,
                    target_idx,
                    PlanAxis::Top,
                    PlanRuleOp::Eq,
                    0.0,
                    dyadic_soft(2 * 65_536, seq_align),
                ));
                seq_align += 1;
            }
            ConstraintOp::WestOf { gap, flush, .. } => {
                if !*flush {
                    let g = plan_constraint_gap_px(
                        diagram,
                        node_idx,
                        target_idx,
                        *gap,
                        scale,
                        default_gap_px,
                        child_gap_px,
                    );
                    soft_rules.push(PlanLinearRule::diff(
                        target_idx,
                        PlanAxis::Left,
                        node_idx,
                        PlanAxis::Right,
                        PlanRuleOp::Eq,
                        g,
                        dyadic_soft(64 * 65_536, seq_gap),
                    ));
                    seq_gap += 1;
                }
                soft_rules.push(PlanLinearRule::diff(
                    node_idx,
                    PlanAxis::Top,
                    target_idx,
                    PlanAxis::Top,
                    PlanRuleOp::Eq,
                    0.0,
                    dyadic_soft(2 * 65_536, seq_align),
                ));
                seq_align += 1;
            }
            ConstraintOp::NorthOf { gap, flush, .. } => {
                if !*flush {
                    let g = plan_constraint_gap_px(
                        diagram,
                        node_idx,
                        target_idx,
                        *gap,
                        scale,
                        default_gap_px,
                        child_gap_px,
                    );
                    soft_rules.push(PlanLinearRule::diff(
                        target_idx,
                        PlanAxis::Top,
                        node_idx,
                        PlanAxis::Bottom,
                        PlanRuleOp::Eq,
                        g,
                        dyadic_soft(64 * 65_536, seq_gap),
                    ));
                    seq_gap += 1;
                }
                soft_rules.push(PlanLinearRule::diff(
                    node_idx,
                    PlanAxis::Left,
                    target_idx,
                    PlanAxis::Left,
                    PlanRuleOp::Eq,
                    0.0,
                    dyadic_soft(2 * 65_536, seq_align),
                ));
                seq_align += 1;
            }
            ConstraintOp::SouthOf { gap, flush, .. } => {
                if !*flush {
                    let g = plan_constraint_gap_px(
                        diagram,
                        node_idx,
                        target_idx,
                        *gap,
                        scale,
                        default_gap_px,
                        child_gap_px,
                    );
                    soft_rules.push(PlanLinearRule::diff(
                        node_idx,
                        PlanAxis::Top,
                        target_idx,
                        PlanAxis::Bottom,
                        PlanRuleOp::Eq,
                        g,
                        dyadic_soft(64 * 65_536, seq_gap),
                    ));
                    seq_gap += 1;
                }
                soft_rules.push(PlanLinearRule::diff(
                    node_idx,
                    PlanAxis::Left,
                    target_idx,
                    PlanAxis::Left,
                    PlanRuleOp::Eq,
                    0.0,
                    dyadic_soft(2 * 65_536, seq_align),
                ));
                seq_align += 1;
            }
            _ => {}
        }
    }

    // 4b. Soft non-overlapping staggering per sibling scope (top-level and per parent container).
    let mut scopes: BTreeMap<Option<usize>, Vec<usize>> = BTreeMap::new();
    for (idx, node) in diagram.nodes.iter().enumerate() {
        let p_idx = node
            .parent_id
            .as_deref()
            .and_then(|pid| id_to_idx.get(pid).copied());
        scopes.entry(p_idx).or_default().push(idx);
    }

    // Build global undirected adjacency for constraint connectivity (excluding Inside).
    let mut global_adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for c in &diagram.constraints {
        if matches!(c.op, ConstraintOp::Inside { .. }) {
            continue;
        }
        let target_id = constraint_target_id(&c.op);
        if let (Some(&u), Some(&v)) = (id_to_idx.get(c.node_id.as_str()), id_to_idx.get(target_id))
        {
            global_adj[u].push(v);
            global_adj[v].push(u);
        }
    }

    for (parent_opt, members) in &scopes {
        let member_set: BTreeSet<usize> = members.iter().copied().collect();
        let scope_gap = if parent_opt.is_some() {
            child_gap_px
        } else {
            default_gap_px
        };

        // Group members in this scope into connected components via in-scope constraints.
        let mut visited: BTreeSet<usize> = BTreeSet::new();
        let mut pinned_members: Vec<usize> = Vec::new();
        let mut unpinned_comps: Vec<Vec<usize>> = Vec::new();

        for &start in members {
            if !visited.insert(start) {
                continue;
            }
            let mut comp = Vec::new();
            let mut q = VecDeque::new();
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                comp.push(u);
                for &v in &global_adj[u] {
                    if member_set.contains(&v) && visited.insert(v) {
                        q.push_back(v);
                    }
                }
            }
            let has_pin_or_external = comp.iter().any(|&u| {
                let n = &diagram.nodes[u];
                extra_num(n, "x").is_some()
                    || extra_num(n, "y").is_some()
                    || global_adj[u].iter().any(|v| !member_set.contains(v))
            });
            if has_pin_or_external {
                pinned_members.extend(comp);
            } else {
                unpinned_comps.push(comp);
            }
        }

        // Stagger unpinned components clear of pinned ones and of earlier unpinned components.
        let mut placed: Vec<usize> = pinned_members;
        for comp in unpinned_comps {
            if !placed.is_empty() {
                for &u in &comp {
                    for &prev in &placed {
                        soft_rules.push(PlanLinearRule::diff(
                            u,
                            PlanAxis::Left,
                            prev,
                            PlanAxis::Right,
                            PlanRuleOp::Ge,
                            scope_gap,
                            dyadic_soft(16 * 65_536, seq_stagger),
                        ));
                        seq_stagger += 1;
                    }
                }
            }
            placed.extend(comp);
        }

        // Default parent margin preferences for children (strictly weaker than REQUIRED pins/inside).
        if let Some(p_idx) = parent_opt {
            let p_node = &diagram.nodes[*p_idx];
            let (pw, ph) = sizes_px[*p_idx];
            let has_header = !p_node.label.is_empty() || p_node.sublabel.is_some();
            let margin_x = scale.meters_to_render(0.3).min(pw * 0.15);
            let margin_y = if has_header {
                (tokens.zone_header_h + 8.0).min(ph * 0.25)
            } else {
                scale.meters_to_render(0.3).min(ph * 0.15)
            };
            for &c_idx in members {
                let c_node = &diagram.nodes[c_idx];
                if extra_num(c_node, "x").is_none() {
                    soft_rules.push(PlanLinearRule::diff(
                        c_idx,
                        PlanAxis::Left,
                        *p_idx,
                        PlanAxis::Left,
                        PlanRuleOp::Ge,
                        margin_x,
                        dyadic_soft(8 * 65_536, seq_margin),
                    ));
                    seq_margin += 1;
                    soft_rules.push(PlanLinearRule::diff(
                        c_idx,
                        PlanAxis::Left,
                        *p_idx,
                        PlanAxis::Left,
                        PlanRuleOp::Eq,
                        margin_x,
                        dyadic_soft(65_536, seq_origin),
                    ));
                    seq_origin += 1;
                }
                if extra_num(c_node, "y").is_none() {
                    soft_rules.push(PlanLinearRule::diff(
                        c_idx,
                        PlanAxis::Top,
                        *p_idx,
                        PlanAxis::Top,
                        PlanRuleOp::Ge,
                        margin_y,
                        dyadic_soft(8 * 65_536, seq_margin),
                    ));
                    seq_margin += 1;
                    soft_rules.push(PlanLinearRule::diff(
                        c_idx,
                        PlanAxis::Top,
                        *p_idx,
                        PlanAxis::Top,
                        PlanRuleOp::Eq,
                        margin_y,
                        dyadic_soft(65_536, seq_origin),
                    ));
                    seq_origin += 1;
                }
            }
        }
    }

    // 4c. Weak origin anchor on all top-level nodes so every variable is bounded & deterministic.
    for (idx, node) in diagram.nodes.iter().enumerate() {
        if node.parent_id.is_none() {
            soft_rules.push(PlanLinearRule::single(
                idx,
                PlanAxis::Left,
                PlanRuleOp::Eq,
                canvas_pad,
                dyadic_soft(32_768, seq_origin),
            ));
            seq_origin += 1;
            soft_rules.push(PlanLinearRule::single(
                idx,
                PlanAxis::Top,
                PlanRuleOp::Eq,
                canvas_pad,
                dyadic_soft(32_768, seq_origin),
            ));
            seq_origin += 1;
        }
    }

    // 5. Final unified solve.
    let mut solver = Solver::new();
    let vars: Vec<[Variable; 4]> = (0..n_nodes)
        .map(|_| {
            [
                Variable::new(),
                Variable::new(),
                Variable::new(),
                Variable::new(),
            ]
        })
        .collect();
    for rule in base_rules
        .iter()
        .chain(groups.iter().flat_map(|g| g.rules.iter()))
        .chain(soft_rules.iter())
    {
        match solver.add_constraint(rule.to_kasuari(&vars)) {
            Ok(()) | Err(AddConstraintError::DuplicateConstraint) => {}
            Err(AddConstraintError::UnsatisfiableConstraint) => {
                return Err(CompileError::SolverInternal(String::from(
                    "unified plan solver encountered unexpected unsatisfiable constraint after SAT check",
                )));
            }
            Err(AddConstraintError::InternalSolverError(e)) => {
                return Err(CompileError::SolverInternal(e.to_string()));
            }
        }
    }

    let mut rects = BTreeMap::new();
    for (idx, node) in diagram.nodes.iter().enumerate() {
        let x0 = clean_zero(solver.get_value(vars[idx][PlanAxis::Left as usize]));
        let x1 = clean_zero(solver.get_value(vars[idx][PlanAxis::Right as usize]));
        let y0 = clean_zero(solver.get_value(vars[idx][PlanAxis::Top as usize]));
        let y1 = clean_zero(solver.get_value(vars[idx][PlanAxis::Bottom as usize]));
        rects.insert(node.id.clone(), Rect2D::new(x0, y0, x1, y1));
    }

    // 6. Post-solve residual verification pass on every authored pin and constraint.
    verify_plan_layout_residuals(
        diagram,
        &sizes_px,
        &rects,
        &id_to_idx,
        scale,
        default_gap_px,
        child_gap_px,
    )?;

    Ok(PlanSolveResult::Solved(rects))
}

fn plan_node_ports(
    kind: NodeKind,
    rect: Rect2D,
    allowed: &BTreeSet<String>,
) -> BTreeMap<String, [f64; 2]> {
    let cx = (rect.x0 + rect.x1) * 0.5;
    let cy = (rect.y0 + rect.y1) * 0.5;
    let mut ports = BTreeMap::new();
    for (name, pt) in [
        ("north", [cx, rect.y0]),
        ("south", [cx, rect.y1]),
        ("east", [rect.x1, cy]),
        ("west", [rect.x0, cy]),
        ("center", [cx, cy]),
    ] {
        if allowed.contains(name) {
            ports.insert(name.to_owned(), pt);
        }
    }
    if matches!(kind, NodeKind::Room | NodeKind::Corridor) {
        ports.insert(String::from("north_wall"), [cx, rect.y0]);
        ports.insert(String::from("south_wall"), [cx, rect.y1]);
        ports.insert(String::from("east_wall"), [rect.x1, cy]);
        ports.insert(String::from("west_wall"), [rect.x0, cy]);
    }
    ports
}

fn exterior_wall_span(rect: Rect2D, side: CardinalSide) -> WallSpan {
    match side {
        CardinalSide::North => WallSpan {
            p0: [rect.x0, rect.y0],
            tangent: [1.0, 0.0],
            normal_in: [0.0, 1.0],
            span_px: rect.width(),
        },
        CardinalSide::South => WallSpan {
            p0: [rect.x0, rect.y1],
            tangent: [1.0, 0.0],
            normal_in: [0.0, -1.0],
            span_px: rect.width(),
        },
        CardinalSide::West => WallSpan {
            p0: [rect.x0, rect.y0],
            tangent: [0.0, 1.0],
            normal_in: [1.0, 0.0],
            span_px: rect.height(),
        },
        CardinalSide::East => WallSpan {
            p0: [rect.x1, rect.y0],
            tangent: [0.0, 1.0],
            normal_in: [-1.0, 0.0],
            span_px: rect.height(),
        },
    }
}

fn shared_wall_span(ra: Rect2D, rb: Rect2D, tol_px: f64) -> Option<(CardinalSide, WallSpan)> {
    // East wall of A meets West wall of B.
    if (ra.x1 - rb.x0).abs() <= tol_px {
        let ov0 = ra.y0.max(rb.y0);
        let ov1 = ra.y1.min(rb.y1);
        if ov1 - ov0 > 1e-6 {
            let x = (ra.x1 + rb.x0) * 0.5;
            return Some((
                CardinalSide::East,
                WallSpan {
                    p0: [x, ov0],
                    tangent: [0.0, 1.0],
                    normal_in: [1.0, 0.0],
                    span_px: ov1 - ov0,
                },
            ));
        }
    }
    // West wall of A meets East wall of B.
    if (ra.x0 - rb.x1).abs() <= tol_px {
        let ov0 = ra.y0.max(rb.y0);
        let ov1 = ra.y1.min(rb.y1);
        if ov1 - ov0 > 1e-6 {
            let x = (ra.x0 + rb.x1) * 0.5;
            return Some((
                CardinalSide::West,
                WallSpan {
                    p0: [x, ov0],
                    tangent: [0.0, 1.0],
                    normal_in: [-1.0, 0.0],
                    span_px: ov1 - ov0,
                },
            ));
        }
    }
    // South wall of A meets North wall of B.
    if (ra.y1 - rb.y0).abs() <= tol_px {
        let ov0 = ra.x0.max(rb.x0);
        let ov1 = ra.x1.min(rb.x1);
        if ov1 - ov0 > 1e-6 {
            let y = (ra.y1 + rb.y0) * 0.5;
            return Some((
                CardinalSide::South,
                WallSpan {
                    p0: [ov0, y],
                    tangent: [1.0, 0.0],
                    normal_in: [0.0, 1.0],
                    span_px: ov1 - ov0,
                },
            ));
        }
    }
    // North wall of A meets South wall of B.
    if (ra.y0 - rb.y1).abs() <= tol_px {
        let ov0 = ra.x0.max(rb.x0);
        let ov1 = ra.x1.min(rb.x1);
        if ov1 - ov0 > 1e-6 {
            let y = (ra.y0 + rb.y1) * 0.5;
            return Some((
                CardinalSide::North,
                WallSpan {
                    p0: [ov0, y],
                    tangent: [1.0, 0.0],
                    normal_in: [0.0, -1.0],
                    span_px: ov1 - ov0,
                },
            ));
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OnPortRef {
    Absent,
    Valid(CardinalSide),
    Invalid(String),
}

fn extract_on_target(val: &Value) -> Option<(String, OnPortRef)> {
    match val {
        Value::Ident(id) | Value::Str(id) => Some((id.clone(), OnPortRef::Absent)),
        Value::PortRef(ep) => {
            let port_ref = match ep.port.as_deref() {
                None => OnPortRef::Absent,
                Some(raw) => match CardinalSide::parse(raw) {
                    Some(side) => OnPortRef::Valid(side),
                    None => OnPortRef::Invalid(raw.to_owned()),
                },
            };
            Some((ep.node_id.clone(), port_ref))
        }
        _ => None,
    }
}

fn resolve_on_wall_side(
    kind_label: &str,
    a_id: &str,
    port_ref: OnPortRef,
    explicit_side: Option<CardinalSide>,
) -> Result<CardinalSide, (String, String)> {
    match port_ref {
        OnPortRef::Invalid(bad_port) => Err((
            format!(
                "{kind_label} `on={a_id}.{bad_port}` uses unknown wall port `{bad_port}`; expected north, south, east, west (or *_wall)."
            ),
            String::from(
                "Use a valid wall port (north, south, east, west, or *_wall) or omit the port and pass side=.",
            ),
        )),
        OnPortRef::Valid(ps) => {
            if let Some(es) = explicit_side
                && es != ps
            {
                return Err((
                    format!(
                        "{kind_label} `on={a_id}.{}` conflicts with explicit side=\"{}\".",
                        ps.as_str(),
                        es.as_str()
                    ),
                    format!(
                        "Remove the conflicting side= or match `on={a_id}.{}` with side=\"{}\".",
                        ps.as_str(),
                        ps.as_str()
                    ),
                ));
            }
            Ok(ps)
        }
        OnPortRef::Absent => explicit_side.ok_or_else(|| {
            (
                format!(
                    "{kind_label} on `{a_id}` requires a wall `side` (north, south, east, or west)."
                ),
                String::from("Specify side=\"north\"|\"south\"|\"east\"|\"west\"."),
            )
        }),
    }
}

fn unconnected_diag(
    target: String,
    prov: &SourceProvenance,
    message: String,
    hint: String,
) -> Diagnostic {
    Diagnostic {
        code: DiagnosticCode::Unconnected,
        severity: Severity::Error,
        target: Some(target),
        location: Some(Location {
            page: None,
            line: line_opt(prov),
            bbox: None,
        }),
        message,
        measured: None,
        limit: None,
        hint: Some(hint),
    }
}

fn is_plan_space(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::Room | NodeKind::Corridor)
}

fn resolve_point_value(
    val: &Value,
    node_rects: &BTreeMap<String, Rect2D>,
    scale: PlanScale,
) -> Result<[f64; 2], String> {
    match val {
        Value::List(coords) if coords.len() == 2 => match (&coords[0], &coords[1]) {
            (Value::Number(x), Value::Number(y)) if x.is_finite() && y.is_finite() => {
                Ok([scale.world_to_render(*x), scale.world_to_render(*y)])
            }
            _ => Err(String::from(
                "dimension coordinate pair must be finite numbers",
            )),
        },
        Value::Ident(id) => {
            let rect = node_rects
                .get(id)
                .ok_or_else(|| format!("unknown dimension endpoint node `{id}`"))?;
            Ok([(rect.x0 + rect.x1) * 0.5, (rect.y0 + rect.y1) * 0.5])
        }
        Value::PortRef(ep) => resolve_port_point(ep, node_rects),
        _ => Err(String::from("unsupported dimension endpoint value")),
    }
}

fn resolve_port_point(
    ep: &Endpoint,
    node_rects: &BTreeMap<String, Rect2D>,
) -> Result<[f64; 2], String> {
    let rect = node_rects
        .get(&ep.node_id)
        .ok_or_else(|| format!("unknown node `{}` in dimension endpoint", ep.node_id))?;
    let cx = (rect.x0 + rect.x1) * 0.5;
    let cy = (rect.y0 + rect.y1) * 0.5;
    match ep.port.as_deref() {
        None | Some("center") => Ok([cx, cy]),
        Some("north" | "north_wall") => Ok([cx, rect.y0]),
        Some("south" | "south_wall") => Ok([cx, rect.y1]),
        Some("east" | "east_wall") => Ok([rect.x1, cy]),
        Some("west" | "west_wall") => Ok([rect.x0, cy]),
        Some(other) => Err(format!(
            "unknown port `{other}` on `{}` in dimension endpoint",
            ep.node_id
        )),
    }
}

/// Returns `(p0, p1, default_offset_px, vertical_wall)` for a single named wall.
fn resolve_wall_dim_segment(
    val: &Value,
    node_rects: &BTreeMap<String, Rect2D>,
    default_off_px: f64,
) -> Result<([f64; 2], [f64; 2], f64, bool), String> {
    match val {
        Value::PortRef(ep) => {
            let rect = node_rects
                .get(&ep.node_id)
                .ok_or_else(|| format!("unknown node `{}` in dim()", ep.node_id))?;
            let side = ep
                .port
                .as_deref()
                .and_then(CardinalSide::parse)
                .ok_or_else(|| {
                    format!(
                        "dim() single-endpoint port `{}` on `{}` must name a wall (north_wall, south_wall, east_wall, west_wall)",
                        ep.port.as_deref().unwrap_or(""),
                        ep.node_id
                    )
                })?;
            let (p0, p1, off) = wall_segment_for_side(*rect, side, default_off_px);
            Ok((
                p0,
                p1,
                off,
                matches!(side, CardinalSide::West | CardinalSide::East),
            ))
        }
        Value::Ident(id) => {
            let rect = node_rects
                .get(id)
                .ok_or_else(|| format!("unknown node `{id}` in dim()"))?;
            let (p0, p1, off) = wall_segment_for_side(*rect, CardinalSide::North, default_off_px);
            Ok((p0, p1, off, false))
        }
        _ => Err(String::from(
            "dim() single-endpoint form requires a wall port reference (e.g. lab.north_wall)",
        )),
    }
}

/// Returns `(p0, p1, default_offset_px)` oriented so `compute_dimension_geometry`
/// places `lab.north_wall` with negative offset ABOVE the north wall.
fn wall_segment_for_side(
    rect: Rect2D,
    side: CardinalSide,
    default_off_px: f64,
) -> ([f64; 2], [f64; 2], f64) {
    match side {
        CardinalSide::North => ([rect.x0, rect.y0], [rect.x1, rect.y0], -default_off_px),
        CardinalSide::South => ([rect.x0, rect.y1], [rect.x1, rect.y1], default_off_px),
        CardinalSide::West => ([rect.x0, rect.y0], [rect.x0, rect.y1], default_off_px),
        CardinalSide::East => ([rect.x1, rect.y0], [rect.x1, rect.y1], -default_off_px),
    }
}

/// Scene-space bounding boxes of every dimension's measured text ink.
fn dimension_text_boxes(scene: &Scene2D) -> Vec<Rect2D> {
    scene
        .graphics
        .iter()
        .filter_map(compute_dimension_geometry)
        .flat_map(|geom| geom.text_ink)
        .filter_map(|quad| {
            let xs = quad.iter().map(|p| p[0]);
            let ys = quad.iter().map(|p| p[1]);
            let r = Rect2D::new(
                xs.clone().fold(f64::INFINITY, f64::min),
                ys.clone().fold(f64::INFINITY, f64::min),
                xs.fold(f64::NEG_INFINITY, f64::max),
                ys.fold(f64::NEG_INFINITY, f64::max),
            );
            (r.x0.is_finite() && r.y0.is_finite() && r.x1.is_finite() && r.y1.is_finite())
                .then_some(r)
        })
        .collect()
}

fn local_ink_clear_of(node: &SceneNode, ink: &[Rect2D], boxes: &[Rect2D]) -> bool {
    ink.iter().all(|r| {
        let r = shift_rect(*r, node.rect.x0, node.rect.y0);
        boxes.iter().all(|b| r.intersection_area(b) <= 0.0)
    })
}

/// Resolve each room and corridor title to the first clear slot among bounded in-room
/// candidates. The default top-left origin is kept whenever it is clear. Candidates are
/// ordered by Manhattan distance from the default origin with deterministic ties and only
/// translate the measured header ink; authored room and fixture geometry never moves. When
/// no candidate is clear the default stays, so strict lint still reports `COLLISION`.
fn relocate_room_titles(scene: &mut Scene2D, ink: &FontInkMeasurer) {
    let dim_text = dimension_text_boxes(scene);
    for i in 0..scene.nodes.len() {
        let node = &scene.nodes[i];
        if !matches!(node.kind, NodeKind::Room | NodeKind::Corridor)
            || (node.label.trim().is_empty()
                && node.sublabel.as_deref().is_none_or(|s| s.trim().is_empty()))
        {
            continue;
        }
        let base = ink.measure_header_ink(node);
        if base.is_empty()
            || (room_title_is_clear(node, scene, Some(ink))
                && local_ink_clear_of(node, &base, &dim_text))
        {
            continue;
        }
        if let Some(moved) = find_clear_title_slot(node, &base, scene, ink, &dim_text) {
            scene.nodes[i] = moved;
        }
    }
}

fn find_clear_title_slot(
    node: &SceneNode,
    base: &[Rect2D],
    scene: &Scene2D,
    ink: &FontInkMeasurer,
    dim_text: &[Rect2D],
) -> Option<SceneNode> {
    let [ox, oy] = node
        .presentation
        .header_origin
        .unwrap_or([12.0, node.font_size + 7.0]);
    let bounds = base.iter().copied().reduce(|a, b| union_rect(Some(a), b))?;
    let (w, h) = (node.rect.width(), node.rect.height());
    let (dx_lo, dx_hi) = (TITLE_INSET_PX - bounds.x0, w - TITLE_INSET_PX - bounds.x1);
    let (dy_lo, dy_hi) = (TITLE_INSET_PX - bounds.y0, h - TITLE_INSET_PX - bounds.y1);
    if !(dx_lo <= dx_hi && dy_lo <= dy_hi) {
        return None;
    }
    let axis = |lo: f64, hi: f64, step: f64| -> Vec<f64> {
        let mut v = vec![lo, hi];
        if lo <= 0.0 && 0.0 <= hi {
            v.push(0.0);
        }
        let n = ((hi - lo) / step).floor().min(4096.0) as usize;
        v.extend((1..=n).map(|k| lo + k as f64 * step).filter(|x| *x < hi));
        v.sort_by(f64::total_cmp);
        v.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        v
    };
    let xs = axis(dx_lo, dx_hi, TITLE_STEP_X_PX);
    let ys = axis(dy_lo, dy_hi, TITLE_STEP_Y_PX);
    let mut candidates: Vec<(f64, f64)> = ys
        .iter()
        .flat_map(|dy| xs.iter().map(move |dx| (*dx, *dy)))
        .collect();
    candidates.sort_by(|a, b| {
        (a.0.abs() + a.1.abs())
            .total_cmp(&(b.0.abs() + b.1.abs()))
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.0.total_cmp(&b.0))
    });
    // Filled child fixtures and walls always obstruct; reject those cheaply before the
    // strict painted-geometry test, which also covers doors, swings and annotations.
    let solids: Vec<Rect2D> = scene
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::Fixture | NodeKind::Wall))
        .map(|n| n.rect)
        .collect();
    let mut checks = 0usize;
    for (dx, dy) in candidates {
        let moved_ink: Vec<Rect2D> = base.iter().map(|r| shift_rect(*r, dx, dy)).collect();
        if !local_ink_clear_of(node, &moved_ink, &solids)
            || !local_ink_clear_of(node, &moved_ink, dim_text)
        {
            continue;
        }
        if checks >= TITLE_MAX_CHECKS {
            return None;
        }
        checks += 1;
        let mut moved = node.clone();
        moved.presentation.header_origin = Some([ox + dx, oy + dy]);
        moved.presentation.header_ink = moved_ink;
        if !room_title_is_clear(&moved, scene, Some(ink)) {
            continue;
        }
        // Publish freshly measured ink at the chosen origin and confirm it once more.
        moved.presentation.header_ink = ink.measure_header_ink(&moved);
        if room_title_is_clear(&moved, scene, Some(ink))
            && local_ink_clear_of(&moved, &moved.presentation.header_ink, dim_text)
        {
            return Some(moved);
        }
    }
    None
}

fn rect_to_rect_distance(a: Rect2D, b: Rect2D) -> f64 {
    let dx = (a.x0 - b.x1).max(b.x0 - a.x1).max(0.0);
    let dy = (a.y0 - b.y1).max(b.y0 - a.y1).max(0.0);
    dx.hypot(dy)
}

fn point_to_aabb_distance(p: [f64; 2], rect: Rect2D) -> f64 {
    let dx = (rect.x0 - p[0]).max(0.0).max(p[0] - rect.x1);
    let dy = (rect.y0 - p[1]).max(0.0).max(p[1] - rect.y1);
    dx.hypot(dy)
}

fn point_to_segment_distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len_sq = vx * vx + vy * vy;
    if len_sq <= 1e-18 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len_sq).clamp(0.0, 1.0);
    (p[0] - (a[0] + t * vx)).hypot(p[1] - (a[1] + t * vy))
}

fn segment_intersects_aabb(a: [f64; 2], b: [f64; 2], rect: Rect2D) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut tmin = 0.0_f64;
    let mut tmax = 1.0_f64;
    for (p0, d, r0, r1) in [(a[0], dx, rect.x0, rect.x1), (a[1], dy, rect.y0, rect.y1)] {
        if d.abs() <= 1e-12 {
            if p0 < r0 || p0 > r1 {
                return false;
            }
        } else {
            let inv = 1.0 / d;
            let mut t1 = (r0 - p0) * inv;
            let mut t2 = (r1 - p0) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

/// Exact Euclidean distance between line segment `[a, b]` and axis-aligned rectangle `rect`.
fn segment_to_aabb_distance(a: [f64; 2], b: [f64; 2], rect: Rect2D) -> f64 {
    if segment_intersects_aabb(a, b, rect) {
        return 0.0;
    }
    let mut best = point_to_aabb_distance(a, rect).min(point_to_aabb_distance(b, rect));
    for corner in [
        [rect.x0, rect.y0],
        [rect.x1, rect.y0],
        [rect.x1, rect.y1],
        [rect.x0, rect.y1],
    ] {
        best = best.min(point_to_segment_distance(corner, a, b));
    }
    best
}

/// Checks whether a circle of radius `r` at `(px, py)` stays clear of all `obstacles` (in meters).
fn point_clear_of_obstacles(px: f64, py: f64, radius: f64, obstacles: &[Rect2D]) -> bool {
    const EPS: f64 = 1e-6;
    for obs in obstacles {
        if point_to_aabb_distance([px, py], *obs) < radius - EPS {
            return false;
        }
    }
    true
}

/// Checks whether the continuous swept segment `[a, b]` keeps distance `>= radius - 1e-6`
/// from every obstacle AABB in `obstacles`.
fn segment_clear_of_obstacles(a: [f64; 2], b: [f64; 2], radius: f64, obstacles: &[Rect2D]) -> bool {
    const EPS: f64 = 1e-6;
    let seg_x0 = a[0].min(b[0]) - radius;
    let seg_x1 = a[0].max(b[0]) + radius;
    let seg_y0 = a[1].min(b[1]) - radius;
    let seg_y1 = a[1].max(b[1]) + radius;
    for obs in obstacles {
        if obs.x1 < seg_x0 || obs.x0 > seg_x1 || obs.y1 < seg_y0 || obs.y0 > seg_y1 {
            continue;
        }
        if segment_to_aabb_distance(a, b, *obs) < radius - EPS {
            return false;
        }
    }
    true
}

/// Computes minimum clearance distance from `(px, py)` to room walls and all obstacles.
fn min_clearance_in_room(px: f64, py: f64, room: Rect2D, obstacles: &[Rect2D]) -> f64 {
    let wall_d = (px - room.x0)
        .min(room.x1 - px)
        .min(py - room.y0)
        .min(room.y1 - py);
    let mut best = wall_d;
    for obs in obstacles {
        best = best.min(point_to_aabb_distance([px, py], *obs));
    }
    best
}

/// Selects an exact clear witness point `[x, y]` inside a grid cell for an inflated agent of
/// radius `radius` (preferring cell center, then clamped center, then clear sub-sample).
fn cell_witness(
    room: Rect2D,
    cell_x0: f64,
    cell_y0: f64,
    cell_m: f64,
    radius: f64,
    obstacles: &[Rect2D],
) -> Option<[f64; 2]> {
    const EPS: f64 = 1e-6;
    let cx = cell_x0 + cell_m * 0.5;
    let cy = cell_y0 + cell_m * 0.5;
    let center_clear = min_clearance_in_room(cx, cy, room, obstacles);
    if center_clear >= radius - EPS {
        return Some([cx, cy]);
    }
    // Fast rejection if the entire cell is deep inside a wall or obstacle.
    if center_clear < radius - 0.8 * cell_m {
        return None;
    }
    if room.x0 + radius <= room.x1 - radius && room.y0 + radius <= room.y1 - radius {
        let clamped_x = cx.clamp(room.x0 + radius, room.x1 - radius);
        let clamped_y = cy.clamp(room.y0 + radius, room.y1 - radius);
        if clamped_x >= cell_x0 - EPS
            && clamped_x <= cell_x0 + cell_m + EPS
            && clamped_y >= cell_y0 - EPS
            && clamped_y <= cell_y0 + cell_m + EPS
            && point_clear_of_obstacles(clamped_x, clamped_y, radius, obstacles)
        {
            return Some([clamped_x, clamped_y]);
        }
    }
    // 4×4 boundary sub-sampling selects the clear sub-sample with maximum clearance (tie-broken
    // deterministically by sample order), eliminating aliasing on 0.76..0.95 m legal passages.
    const SUB: [f64; 4] = [0.125, 0.375, 0.625, 0.875];
    let mut best_pt: Option<[f64; 2]> = None;
    let mut best_clear = f64::NEG_INFINITY;
    for fx in SUB {
        let px = cell_x0 + fx * cell_m;
        if px < room.x0 + radius - EPS || px > room.x1 - radius + EPS {
            continue;
        }
        for fy in SUB {
            let py = cell_y0 + fy * cell_m;
            if py < room.y0 + radius - EPS || py > room.y1 - radius + EPS {
                continue;
            }
            let c = min_clearance_in_room(px, py, room, obstacles);
            if c >= radius - EPS && c > best_clear + 1e-12 {
                best_clear = c;
                best_pt = Some([px, py]);
            }
        }
    }
    best_pt
}

/// Computes the finest per-room cell size in `[BFS_BASE_CELL_M, BFS_MAX_CELL_M]` that fits
/// within `BFS_MAX_CELLS_PER_ROOM`. Returns `None` (fail-closed) if even `BFS_MAX_CELL_M` exceeds
/// the per-room cell cap.
fn select_room_grid_resolution(w: f64, h: f64) -> Option<(f64, usize, usize)> {
    let dims = |c: f64| -> (usize, usize) {
        let cols = (w / c).ceil().max(1.0) as usize;
        let rows = (h / c).ceil().max(1.0) as usize;
        (cols, rows)
    };
    let (base_cols, base_rows) = dims(BFS_BASE_CELL_M);
    if base_cols.saturating_mul(base_rows) <= BFS_MAX_CELLS_PER_ROOM {
        return Some((BFS_BASE_CELL_M, base_cols, base_rows));
    }
    let (max_cols, max_rows) = dims(BFS_MAX_CELL_M);
    if max_cols.saturating_mul(max_rows) > BFS_MAX_CELLS_PER_ROOM {
        return None;
    }
    let mut lo = BFS_BASE_CELL_M;
    let mut hi = BFS_MAX_CELL_M;
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        let (c, r) = dims(mid);
        if c.saturating_mul(r) <= BFS_MAX_CELLS_PER_ROOM {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let (cols, rows) = dims(hi);
    Some((hi, cols, rows))
}

/// Subtracts the open interval `(b_lo, b_hi)` from a disjoint list of closed free intervals.
fn subtract_open_interval(intervals: Vec<(f64, f64)>, b_lo: f64, b_hi: f64) -> Vec<(f64, f64)> {
    if b_hi <= b_lo {
        return intervals;
    }
    let mut out = Vec::with_capacity(intervals.len() + 1);
    for (a, b) in intervals {
        if b_hi <= a || b_lo >= b {
            out.push((a, b));
        } else {
            if b_lo >= a {
                out.push((a, b_lo));
            }
            if b_hi <= b {
                out.push((b_hi, b));
            }
        }
    }
    out
}

/// Analytically projects `radius`-inflated obstacle shadows for the swept doorway segment
/// `[P(t), P(t) + depth * normal]` onto doorway parameter `t` and subtracts all blocked
/// open intervals from `free`.
fn subtract_obstacle_shadows_on_door(
    mut free: Vec<(f64, f64)>,
    p0: [f64; 2],
    tangent: [f64; 2],
    normal: [f64; 2],
    depth: f64,
    radius: f64,
    obstacles: &[Rect2D],
) -> Vec<(f64, f64)> {
    if free.is_empty() || obstacles.is_empty() {
        return free;
    }
    let vertical_door = tangent[0].abs() < 0.5;
    for obs in obstacles {
        let (d_perp, obs_t0, obs_t1, p0_t, dir_t) = if vertical_door {
            let seg_x0 = p0[0].min(p0[0] + normal[0] * depth);
            let seg_x1 = p0[0].max(p0[0] + normal[0] * depth);
            let dx = (obs.x0 - seg_x1).max(seg_x0 - obs.x1).max(0.0);
            (dx, obs.y0, obs.y1, p0[1], tangent[1])
        } else {
            let seg_y0 = p0[1].min(p0[1] + normal[1] * depth);
            let seg_y1 = p0[1].max(p0[1] + normal[1] * depth);
            let dy = (obs.y0 - seg_y1).max(seg_y0 - obs.y1).max(0.0);
            (dy, obs.x0, obs.x1, p0[0], tangent[0])
        };
        if d_perp >= radius || dir_t.abs() <= 1e-9 {
            continue;
        }
        let half_tang = (radius * radius - d_perp * d_perp).max(0.0).sqrt();
        let w_lo = obs_t0 - half_tang;
        let w_hi = obs_t1 + half_tang;
        let t_a = (w_lo - p0_t) / dir_t;
        let t_b = (w_hi - p0_t) / dir_t;
        let (b_lo, b_hi) = if t_a <= t_b { (t_a, t_b) } else { (t_b, t_a) };
        free = subtract_open_interval(free, b_lo, b_hi);
        if free.is_empty() {
            break;
        }
    }
    free
}

/// Generates doorway crossing stations `t ∈ [r, door_len - r]` at step `<= DOOR_STATION_STEP_M`,
/// always including both endpoints and the exact midpoint.
fn door_crossing_stations(door_len: f64) -> Vec<f64> {
    const EPS: f64 = 1e-6;
    if door_len + EPS < 2.0 * EGRESS_AGENT_RADIUS_M {
        return Vec::new();
    }
    let t_min = EGRESS_AGENT_RADIUS_M;
    let t_max = (door_len - EGRESS_AGENT_RADIUS_M).max(t_min);
    let span = t_max - t_min;
    if span <= 1e-9 {
        return vec![t_min];
    }
    let raw_steps = (span / DOOR_STATION_STEP_M).ceil().max(2.0) as usize;
    let steps = if raw_steps.is_multiple_of(2) {
        raw_steps
    } else {
        raw_steps + 1
    };
    (0..=steps)
        .map(|i| t_min + span * (i as f64) / (steps as f64))
        .collect()
}

struct RoomGrid {
    cols: usize,
    rows: usize,
    cell_m: f64,
    offset: usize,
    witness: Vec<Option<[f64; 2]>>,
}

impl RoomGrid {
    /// Returns all walkable local cell indices in the 3×3 neighborhood of `pt` whose stored
    /// witness `w` connects to `pt` via an obstacle-free swept segment `[pt, w]`.
    fn reachable_cells_from_point(
        &self,
        room: Rect2D,
        pt: [f64; 2],
        obstacles: &[Rect2D],
    ) -> Vec<usize> {
        if self.cols == 0 || self.rows == 0 {
            return Vec::new();
        }
        let home_c =
            (((pt[0] - room.x0) / self.cell_m).floor() as isize).clamp(0, (self.cols - 1) as isize);
        let home_r =
            (((pt[1] - room.y0) / self.cell_m).floor() as isize).clamp(0, (self.rows - 1) as isize);
        let mut out = Vec::new();
        for dr in -1_isize..=1 {
            let r = home_r + dr;
            if r < 0 || r >= self.rows as isize {
                continue;
            }
            for dc in -1_isize..=1 {
                let c = home_c + dc;
                if c < 0 || c >= self.cols as isize {
                    continue;
                }
                let local = (r as usize) * self.cols + (c as usize);
                if let Some(w) = self.witness[local]
                    && segment_clear_of_obstacles(pt, w, EGRESS_AGENT_RADIUS_M, obstacles)
                {
                    out.push(local);
                }
            }
        }
        out
    }
}

fn run_egress_bfs_lints(
    nodes: &[SceneNode],
    doors: &[ResolvedDoor],
    scale: PlanScale,
    units: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let spaces: Vec<&SceneNode> = nodes.iter().filter(|n| is_plan_space(n.kind)).collect();
    if spaces.is_empty() {
        return;
    }

    // Seed both topological BFS and swept-segment grid BFS ONLY from verified exterior egress doors.
    let egress_doors: Vec<&ResolvedDoor> =
        doors.iter().filter(|d| d.egress && d.is_exterior).collect();
    if egress_doors.is_empty() {
        let first_space = spaces[0];
        diagnostics.push(Diagnostic {
            code: DiagnosticCode::EvidenceCompleteness,
            severity: Severity::Warning,
            target: Some(first_space.id.clone()),
            location: Some(Location {
                page: None,
                line: line_opt(&first_space.provenance),
                bbox: None,
            }),
            message: String::from(
                "Floor plan declares no exterior egress=true door; egress reachability cannot be certified.",
            ),
            measured: Some(0.0),
            limit: Some(1.0),
            hint: Some(String::from(
                "Add an exterior door(..., on=<room>, egress=true) to certify egress reachability.",
            )),
        });
        return;
    }

    let space_idx_map: BTreeMap<&str, usize> = spaces
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.as_str(), i))
        .collect();

    // 1. Topological door-graph reachability (ignoring obstacles & door widths) to distinguish
    //    structurally disconnected rooms (UNCONNECTED) from pinched paths (CLEARANCE).
    let mut topo_adj: Vec<Vec<usize>> = vec![Vec::new(); spaces.len()];
    for d in doors {
        if let (Some(&ia), Some(rb)) = (space_idx_map.get(d.room_a.as_str()), &d.room_b)
            && let Some(&ib) = space_idx_map.get(rb.as_str())
        {
            topo_adj[ia].push(ib);
            topo_adj[ib].push(ia);
        }
    }
    let mut topo_reached = vec![false; spaces.len()];
    let mut topo_queue = VecDeque::new();
    for d in &egress_doors {
        if let Some(&ia) = space_idx_map.get(d.room_a.as_str())
            && !topo_reached[ia]
        {
            topo_reached[ia] = true;
            topo_queue.push_back(ia);
        }
    }
    while let Some(u) = topo_queue.pop_front() {
        for &v in &topo_adj[u] {
            if !topo_reached[v] {
                topo_reached[v] = true;
                topo_queue.push_back(v);
            }
        }
    }

    // 2. Per-room inflated-radius (0.38 m) swept-segment occupancy grids in meters.
    let space_rects_m: Vec<Rect2D> = spaces
        .iter()
        .map(|n| {
            Rect2D::new(
                scale.render_to_meters(n.rect.x0),
                scale.render_to_meters(n.rect.y0),
                scale.render_to_meters(n.rect.x1),
                scale.render_to_meters(n.rect.y1),
            )
        })
        .collect();

    let all_obstacles_m: Vec<Rect2D> = nodes
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::Fixture | NodeKind::Wall))
        .map(|n| {
            Rect2D::new(
                scale.render_to_meters(n.rect.x0),
                scale.render_to_meters(n.rect.y0),
                scale.render_to_meters(n.rect.x1),
                scale.render_to_meters(n.rect.y1),
            )
        })
        .collect();

    // Filter obstacles per room (exact: only obstacles within EGRESS_AGENT_RADIUS_M of room matter).
    let room_obstacles_m: Vec<Vec<Rect2D>> = space_rects_m
        .iter()
        .map(|&room| {
            let pad = EGRESS_AGENT_RADIUS_M + 1e-3;
            all_obstacles_m
                .iter()
                .copied()
                .filter(|obs| {
                    obs.x1 >= room.x0 - pad
                        && obs.x0 <= room.x1 + pad
                        && obs.y1 >= room.y0 - pad
                        && obs.y0 <= room.y1 + pad
                })
                .collect()
        })
        .collect();

    let mut grids: Vec<RoomGrid> = Vec::with_capacity(spaces.len());
    let mut budget_exceeded = vec![false; spaces.len()];
    let mut total_nodes = 0usize;

    for (idx, &room) in space_rects_m.iter().enumerate() {
        let Some((cell_m, cols, rows)) =
            select_room_grid_resolution(room.width().max(0.0), room.height().max(0.0))
        else {
            budget_exceeded[idx] = true;
            let space = spaces[idx];
            let max_cols = (room.width().max(0.0) / BFS_MAX_CELL_M).ceil().max(1.0) as usize;
            let max_rows = (room.height().max(0.0) / BFS_MAX_CELL_M).ceil().max(1.0) as usize;
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Clearance,
                severity: Severity::Error,
                target: Some(space.id.clone()),
                location: Some(Location {
                    page: None,
                    line: line_opt(&space.provenance),
                    bbox: Some([space.rect.x0, space.rect.y0, space.rect.x1, space.rect.y1]),
                }),
                message: format!(
                    "egress BFS resolution budget exceeded for `{}`; cannot certify reachability",
                    space.id
                ),
                measured: Some(max_cols.saturating_mul(max_rows) as f64),
                limit: Some(BFS_MAX_CELLS_PER_ROOM as f64),
                hint: Some(format!(
                    "Subdivide `{}` into smaller rooms/zones so egress certification fits within {BFS_MAX_CELLS_PER_ROOM} cells at <= {BFS_MAX_CELL_M:.2} m resolution.",
                    space.id
                )),
            });
            grids.push(RoomGrid {
                cols: 0,
                rows: 0,
                cell_m: BFS_MAX_CELL_M,
                offset: total_nodes,
                witness: Vec::new(),
            });
            continue;
        };

        let mut witness = vec![None; cols * rows];
        if room.width() + 1e-6 >= 2.0 * EGRESS_AGENT_RADIUS_M
            && room.height() + 1e-6 >= 2.0 * EGRESS_AGENT_RADIUS_M
        {
            let obs = &room_obstacles_m[idx];
            for r in 0..rows {
                let cy0 = room.y0 + (r as f64) * cell_m;
                for c in 0..cols {
                    let cx0 = room.x0 + (c as f64) * cell_m;
                    witness[r * cols + c] =
                        cell_witness(room, cx0, cy0, cell_m, EGRESS_AGENT_RADIUS_M, obs);
                }
            }
        }
        grids.push(RoomGrid {
            cols,
            rows,
            cell_m,
            offset: total_nodes,
            witness,
        });
        total_nodes += cols * rows;
    }

    // 3. Shared-interval multi-station portal bridging and exterior egress seeding.
    let mut portals: Vec<Vec<usize>> = vec![Vec::new(); total_nodes];
    let mut bfs_seeds: Vec<usize> = Vec::new();

    for d in doors {
        let p0_m = [
            scale.render_to_meters(d.p_start[0]),
            scale.render_to_meters(d.p_start[1]),
        ];
        let p1_m = [
            scale.render_to_meters(d.p_end[0]),
            scale.render_to_meters(d.p_end[1]),
        ];
        let dx = p1_m[0] - p0_m[0];
        let dy = p1_m[1] - p0_m[1];
        let door_len = dx.hypot(dy);
        let stations = door_crossing_stations(door_len);
        if stations.is_empty() {
            continue;
        }
        let tx = dx / door_len;
        let ty = dy / door_len;

        if d.is_exterior {
            if !d.egress {
                continue;
            }
            let Some(&ia) = space_idx_map.get(d.room_a.as_str()) else {
                continue;
            };
            if budget_exceeded[ia] {
                continue;
            }
            let room_a = space_rects_m[ia];
            if room_a.width() + 1e-6 < 2.0 * EGRESS_AGENT_RADIUS_M
                || room_a.height() + 1e-6 < 2.0 * EGRESS_AGENT_RADIUS_M
            {
                continue;
            }
            let depth_a = (EGRESS_AGENT_RADIUS_M + 0.005).min(if d.normal_in[0].abs() > 0.5 {
                room_a.width() * 0.5
            } else {
                room_a.height() * 0.5
            });
            let obs_a = &room_obstacles_m[ia];
            let t_min = EGRESS_AGENT_RADIUS_M;
            let t_max = (door_len - EGRESS_AGENT_RADIUS_M).max(t_min);
            let free = subtract_obstacle_shadows_on_door(
                vec![(t_min, t_max)],
                p0_m,
                [tx, ty],
                d.normal_in,
                depth_a,
                EGRESS_AGENT_RADIUS_M,
                obs_a,
            );
            let mut ext_stations = stations;
            for (lo, hi) in free {
                ext_stations.push((lo + hi) * 0.5);
            }
            ext_stations.sort_by(f64::total_cmp);
            ext_stations.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);
            for t in ext_stations {
                let p_t = [p0_m[0] + tx * t, p0_m[1] + ty * t];
                if !point_clear_of_obstacles(p_t[0], p_t[1], EGRESS_AGENT_RADIUS_M, obs_a) {
                    continue;
                }
                let a_t = [
                    p_t[0] + d.normal_in[0] * depth_a,
                    p_t[1] + d.normal_in[1] * depth_a,
                ];
                if a_t[0] < room_a.x0 + EGRESS_AGENT_RADIUS_M - 0.01
                    || a_t[0] > room_a.x1 - EGRESS_AGENT_RADIUS_M + 0.01
                    || a_t[1] < room_a.y0 + EGRESS_AGENT_RADIUS_M - 0.01
                    || a_t[1] > room_a.y1 - EGRESS_AGENT_RADIUS_M + 0.01
                {
                    continue;
                }
                if !segment_clear_of_obstacles(a_t, p_t, EGRESS_AGENT_RADIUS_M, obs_a) {
                    continue;
                }
                for ca in grids[ia].reachable_cells_from_point(room_a, a_t, obs_a) {
                    bfs_seeds.push(grids[ia].offset + ca);
                }
            }
        } else if let (Some(&ia), Some(rb)) = (space_idx_map.get(d.room_a.as_str()), &d.room_b)
            && let Some(&ib) = space_idx_map.get(rb.as_str())
        {
            if budget_exceeded[ia] || budget_exceeded[ib] {
                continue;
            }
            let room_a = space_rects_m[ia];
            let room_b = space_rects_m[ib];
            if room_a.width() + 1e-6 < 2.0 * EGRESS_AGENT_RADIUS_M
                || room_a.height() + 1e-6 < 2.0 * EGRESS_AGENT_RADIUS_M
                || room_b.width() + 1e-6 < 2.0 * EGRESS_AGENT_RADIUS_M
                || room_b.height() + 1e-6 < 2.0 * EGRESS_AGENT_RADIUS_M
            {
                continue;
            }
            let normal_into_a = [-d.normal_in[0], -d.normal_in[1]];
            let normal_into_b = d.normal_in;
            let depth_a = (EGRESS_AGENT_RADIUS_M + 0.005).min(if normal_into_a[0].abs() > 0.5 {
                room_a.width() * 0.5
            } else {
                room_a.height() * 0.5
            });
            let depth_b = (EGRESS_AGENT_RADIUS_M + 0.005).min(if normal_into_b[0].abs() > 0.5 {
                room_b.width() * 0.5
            } else {
                room_b.height() * 0.5
            });
            let obs_a = &room_obstacles_m[ia];
            let obs_b = &room_obstacles_m[ib];
            let t_min = EGRESS_AGENT_RADIUS_M;
            let t_max = (door_len - EGRESS_AGENT_RADIUS_M).max(t_min);
            let free = subtract_obstacle_shadows_on_door(
                vec![(t_min, t_max)],
                p0_m,
                [tx, ty],
                normal_into_a,
                depth_a,
                EGRESS_AGENT_RADIUS_M,
                obs_a,
            );
            let free = subtract_obstacle_shadows_on_door(
                free,
                p0_m,
                [tx, ty],
                normal_into_b,
                depth_b,
                EGRESS_AGENT_RADIUS_M,
                obs_b,
            );
            let mut shared_stations = stations;
            for (lo, hi) in free {
                shared_stations.push((lo + hi) * 0.5);
            }
            shared_stations.sort_by(f64::total_cmp);
            shared_stations.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);

            for t in shared_stations {
                let p_t = [p0_m[0] + tx * t, p0_m[1] + ty * t];
                if !point_clear_of_obstacles(p_t[0], p_t[1], EGRESS_AGENT_RADIUS_M, obs_a)
                    || !point_clear_of_obstacles(p_t[0], p_t[1], EGRESS_AGENT_RADIUS_M, obs_b)
                {
                    continue;
                }
                let a_t = [
                    p_t[0] + normal_into_a[0] * depth_a,
                    p_t[1] + normal_into_a[1] * depth_a,
                ];
                let b_t = [
                    p_t[0] + normal_into_b[0] * depth_b,
                    p_t[1] + normal_into_b[1] * depth_b,
                ];
                if a_t[0] < room_a.x0 + EGRESS_AGENT_RADIUS_M - 0.01
                    || a_t[0] > room_a.x1 - EGRESS_AGENT_RADIUS_M + 0.01
                    || a_t[1] < room_a.y0 + EGRESS_AGENT_RADIUS_M - 0.01
                    || a_t[1] > room_a.y1 - EGRESS_AGENT_RADIUS_M + 0.01
                {
                    continue;
                }
                if b_t[0] < room_b.x0 + EGRESS_AGENT_RADIUS_M - 0.01
                    || b_t[0] > room_b.x1 - EGRESS_AGENT_RADIUS_M + 0.01
                    || b_t[1] < room_b.y0 + EGRESS_AGENT_RADIUS_M - 0.01
                    || b_t[1] > room_b.y1 - EGRESS_AGENT_RADIUS_M + 0.01
                {
                    continue;
                }
                if !segment_clear_of_obstacles(a_t, p_t, EGRESS_AGENT_RADIUS_M, obs_a)
                    || !segment_clear_of_obstacles(p_t, b_t, EGRESS_AGENT_RADIUS_M, obs_b)
                {
                    continue;
                }
                let cells_a = grids[ia].reachable_cells_from_point(room_a, a_t, obs_a);
                if cells_a.is_empty() {
                    continue;
                }
                let cells_b = grids[ib].reachable_cells_from_point(room_b, b_t, obs_b);
                if cells_b.is_empty() {
                    continue;
                }
                for ca in &cells_a {
                    let ga = grids[ia].offset + *ca;
                    for cb in &cells_b {
                        let gb = grids[ib].offset + *cb;
                        if !portals[ga].contains(&gb) {
                            portals[ga].push(gb);
                        }
                        if !portals[gb].contains(&ga) {
                            portals[gb].push(ga);
                        }
                    }
                }
            }
        }
    }

    // 4. Swept-segment 4-neighbor BFS across rooms and verified shared-station portals.
    let mut visited = vec![false; total_nodes];
    let mut space_reached = vec![false; spaces.len()];
    let mut queue = VecDeque::new();

    for seed in bfs_seeds {
        if !visited[seed] {
            visited[seed] = true;
            queue.push_back(seed);
        }
    }

    let find_space = |g_idx: usize| -> usize {
        let pos = grids.partition_point(|g| g.offset <= g_idx);
        pos.saturating_sub(1)
    };

    while let Some(u) = queue.pop_front() {
        let s_idx = find_space(u);
        space_reached[s_idx] = true;
        let g = &grids[s_idx];
        let local = u - g.offset;
        let Some(wu) = g.witness[local] else {
            continue;
        };
        let r = local / g.cols;
        let c = local % g.cols;
        let obs = &room_obstacles_m[s_idx];

        let mut try_push = |nr: usize, nc: usize| {
            let nl = nr * g.cols + nc;
            if let Some(wv) = g.witness[nl] {
                let ng = g.offset + nl;
                if !visited[ng] && segment_clear_of_obstacles(wu, wv, EGRESS_AGENT_RADIUS_M, obs) {
                    visited[ng] = true;
                    queue.push_back(ng);
                }
            }
        };
        if r > 0 {
            try_push(r - 1, c);
        }
        if r + 1 < g.rows {
            try_push(r + 1, c);
        }
        if c > 0 {
            try_push(r, c - 1);
        }
        if c + 1 < g.cols {
            try_push(r, c + 1);
        }

        for &v in &portals[u] {
            if !visited[v] {
                visited[v] = true;
                queue.push_back(v);
            }
        }
    }

    let egress_radius_world = scale.meters_to_world(EGRESS_AGENT_RADIUS_M);
    let egress_width_world = scale.meters_to_world(2.0 * EGRESS_AGENT_RADIUS_M);

    for (idx, space) in spaces.iter().enumerate() {
        if space_reached[idx] || budget_exceeded[idx] {
            continue;
        }
        let line = line_opt(&space.provenance);
        let bbox = Some([space.rect.x0, space.rect.y0, space.rect.x1, space.rect.y1]);
        if !topo_reached[idx] {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Unconnected,
                severity: Severity::Error,
                target: Some(space.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox,
                }),
                message: format!(
                    "{} `{}` has no door path connecting it to an exterior egress=true door.",
                    space.kind.as_str(),
                    space.id
                ),
                measured: Some(0.0),
                limit: Some(1.0),
                hint: Some(format!(
                    "Add a door(between=[..., {}]) connecting `{}` to the egress path.",
                    space.id, space.id
                )),
            });
        } else {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Clearance,
                severity: Severity::Error,
                target: Some(space.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox,
                }),
                message: format!(
                    "{} `{}` is unreachable by inflated-radius ({} radius / {} clear width) egress BFS due to fixture or pinch obstruction.",
                    space.kind.as_str(),
                    space.id,
                    scale.format_world_length(units, egress_radius_world),
                    scale.format_world_length(units, egress_width_world),
                ),
                measured: Some(0.0),
                limit: Some(egress_width_world),
                hint: Some(format!(
                    "Widen the pinch or relocate obstructing fixtures/walls to maintain >= {} continuous clear egress width to `{}`.",
                    scale.format_world_length(units, egress_width_world),
                    space.id
                )),
            });
        }
    }
}

/// Compiles a validated `pack("plan")` diagram.
pub fn compile_plan(
    diagram: ResolvedDiagram,
    fonts: &FontRegistry,
    cfg: CompileConfig,
) -> Result<CompileOutput, CompileError> {
    let mut measurer = TextMeasurer::new(fonts).map_err(CompileError::Font)?;
    let ink_measurer = FontInkMeasurer::new(fonts).map_err(CompileError::Font)?;
    let tokens = ThemeTokens::for_theme(diagram.theme);
    let scale = PlanScale::for_units(&diagram.units);
    let canvas_pad = diagram
        .canvas_pad
        .map_or(tokens.canvas_pad, |p| scale.world_to_render(p));
    let default_gap_px = scale.meters_to_render(DEFAULT_PLAN_GAP_M);

    // 1. Solve ALL top-level and child nodes in one unified kasuari system with exact physical
    //    extents, explicit top-level/parent-relative pins, inside(pad=), and cross-scope constraints.
    let mut rects: BTreeMap<String, Rect2D> = match solve_plan_layout(
        &diagram,
        scale,
        tokens,
        &mut measurer,
        canvas_pad,
        default_gap_px,
    )? {
        PlanSolveResult::Solved(r) => r,
        PlanSolveResult::Overconstrained(conflicts) => {
            let diagnostics = diagnostics_for_overconstrained(&conflicts);
            let report = build_lint_report(diagnostics, cfg.strict, cfg.elapsed_ms);
            return Ok(CompileOutput {
                diagram,
                scene: None,
                report,
            });
        }
    };

    let mut node_by_id: BTreeMap<&str, &ResolvedNode> = BTreeMap::new();
    for node in &diagram.nodes {
        node_by_id.insert(node.id.as_str(), node);
    }

    // 3. Lower openings (door, window) and dimensions (dim) to SceneGraphic primitives,
    //    collecting Layer 1 structural diagnostics as we go.
    let mut diagnostics: Vec<Diagnostic> = Vec::new();
    let mut graphics: Vec<SceneGraphic> = Vec::new();
    let mut resolved_doors: Vec<ResolvedDoor> = Vec::new();
    let wall_tol_px = scale.meters_to_render(WALL_ADJ_TOL_M);
    let default_dim_off_px = scale.meters_to_render(DEFAULT_DIM_OFFSET_M);

    let mut door_seq = 0usize;
    let mut win_seq = 0usize;
    let mut dim_seq = 0usize;

    for item in &diagram.items {
        match item.callee.as_str() {
            "door" => {
                door_seq += 1;
                let door_id = item
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("door_{door_seq:03}"));
                let width_world = item_num(item, "width")
                    .unwrap_or_else(|| scale.meters_to_world(DEFAULT_DOOR_WIDTH_M));
                let width_px = scale.world_to_render(width_world);
                let width_m = scale.world_to_meters(width_world);
                let egress = item_bool(item, "egress").unwrap_or(false);
                let swing_raw = item_str(item, "swing").unwrap_or("in");
                let Some(swing) = DoorSwingKind::parse(swing_raw) else {
                    diagnostics.push(unconnected_diag(
                        door_id,
                        &item.provenance,
                        format!(
                            "Door has unknown swing value `{swing_raw}`; expected in, out, in_right, out_right, none, or sliding."
                        ),
                        String::from(
                            "Set swing to one of \"in\", \"out\", \"in_right\", \"out_right\", \"none\", or \"sliding\".",
                        ),
                    ));
                    continue;
                };
                let explicit_side = item_str(item, "side").and_then(CardinalSide::parse);

                let (room_a, room_b, is_exterior, resolved_side, span) = if let Some(Value::List(
                    pair,
                )) =
                    item.named_args.get("between")
                {
                    let a_id = match &pair[0] {
                        Value::Ident(s) | Value::Str(s) => s.clone(),
                        _ => continue,
                    };
                    let b_id = match &pair[1] {
                        Value::Ident(s) | Value::Str(s) => s.clone(),
                        _ => continue,
                    };
                    if a_id == b_id {
                        diagnostics.push(unconnected_diag(
                                door_id,
                                &item.provenance,
                                format!(
                                    "Door `between=[{a_id}, {b_id}]` must connect two distinct rooms or corridors."
                                ),
                                String::from("Reference two distinct adjacent rooms or corridors."),
                            ));
                        continue;
                    }
                    let Some(na) = node_by_id.get(a_id.as_str()).copied() else {
                        diagnostics.push(unconnected_diag(
                            door_id,
                            &item.provenance,
                            format!("Door references undeclared room/corridor `{a_id}`."),
                            format!("Declare `{a_id}` as a room() or corridor()."),
                        ));
                        continue;
                    };
                    let Some(nb) = node_by_id.get(b_id.as_str()).copied() else {
                        diagnostics.push(unconnected_diag(
                            door_id,
                            &item.provenance,
                            format!("Door references undeclared room/corridor `{b_id}`."),
                            format!("Declare `{b_id}` as a room() or corridor()."),
                        ));
                        continue;
                    };
                    if !is_plan_space(na.kind) || !is_plan_space(nb.kind) {
                        diagnostics.push(unconnected_diag(
                                door_id,
                                &item.provenance,
                                format!(
                                    "Door `between=[{a_id}, {b_id}]` endpoints must be rooms or corridors."
                                ),
                                String::from("Place doors between room() and/or corridor() spaces."),
                            ));
                        continue;
                    }
                    let ra = rects[&a_id];
                    let rb = rects[&b_id];
                    let Some((shared_side, wall_span)) = shared_wall_span(ra, rb, wall_tol_px)
                    else {
                        diagnostics.push(unconnected_diag(
                                door_id,
                                &item.provenance,
                                format!(
                                    "Door `between=[{a_id}, {b_id}]` connects non-adjacent spaces with no shared wall within {}.",
                                    scale.format_world_length(
                                        &diagram.units,
                                        scale.meters_to_world(WALL_ADJ_TOL_M)
                                    )
                                ),
                                format!(
                                    "Flush-align `{a_id}` and `{b_id}` (e.g., `east_of({a_id}, flush=true)`) so they share a wall."
                                ),
                            ));
                        continue;
                    };
                    if let Some(side) = explicit_side
                        && side != shared_side
                    {
                        diagnostics.push(unconnected_diag(
                                door_id,
                                &item.provenance,
                                format!(
                                    "Door `between=[{a_id}, {b_id}]` specifies side=\"{}\" which does not match shared wall orientation (\"{}\" side of `{a_id}`).",
                                    side.as_str(),
                                    shared_side.as_str()
                                ),
                                format!(
                                    "Change side to \"{}\" or omit side= to auto-detect.",
                                    shared_side.as_str()
                                ),
                            ));
                        continue;
                    }
                    (a_id, Some(b_id), false, shared_side, wall_span)
                } else if let Some(on_val) = item.named_args.get("on") {
                    let Some((a_id, port_ref)) = extract_on_target(on_val) else {
                        continue;
                    };
                    let Some(na) = node_by_id.get(a_id.as_str()).copied() else {
                        diagnostics.push(unconnected_diag(
                            door_id,
                            &item.provenance,
                            format!("Door references undeclared room/corridor `{a_id}`."),
                            format!("Declare `{a_id}` as a room() or corridor()."),
                        ));
                        continue;
                    };
                    if !is_plan_space(na.kind) {
                        diagnostics.push(unconnected_diag(
                            door_id,
                            &item.provenance,
                            format!(
                                "Door target `{a_id}` must be a room or corridor (found `{}`).",
                                na.kind.as_str()
                            ),
                            String::from("Mount exterior doors on a room() or corridor()."),
                        ));
                        continue;
                    }
                    let side = match resolve_on_wall_side("Door", &a_id, port_ref, explicit_side) {
                        Ok(s) => s,
                        Err((msg, hint)) => {
                            diagnostics.push(unconnected_diag(
                                door_id,
                                &item.provenance,
                                msg,
                                hint,
                            ));
                            continue;
                        }
                    };
                    let wall_span = exterior_wall_span(rects[&a_id], side);
                    (a_id, None, true, side, wall_span)
                } else {
                    continue;
                };

                let span_world = scale.render_to_world(span.span_px);
                let at_world = item_num(item, "at")
                    .unwrap_or_else(|| ((span_world - width_world) * 0.5).max(0.0));
                if at_world + width_world > span_world + 1e-6 {
                    diagnostics.push(unconnected_diag(
                        door_id,
                        &item.provenance,
                        format!(
                            "Door opening (at={at_world:.2} + width={width_world:.2} = {:.2} {}) exceeds wall span {span_world:.2} {}.",
                            at_world + width_world,
                            diagram.units,
                            diagram.units
                        ),
                        format!(
                            "Reduce `at` or `width`, or lengthen the shared wall to at least {:.2} {}.",
                            at_world + width_world,
                            diagram.units
                        ),
                    ));
                    continue;
                }

                let at_px = scale.world_to_render(at_world);

                // For `door(on=a, side=...)`, verify the opening interval does NOT overlap any
                // shared wall with another room/corridor (prevents interior-wall egress bypass).
                if is_exterior {
                    let ra = rects[&room_a];
                    let mut overlaps_other: Option<String> = None;
                    for other in &diagram.nodes {
                        if other.id == room_a || !is_plan_space(other.kind) {
                            continue;
                        }
                        let Some(&rb) = rects.get(&other.id) else {
                            continue;
                        };
                        if let Some((shared_side, shared_span)) =
                            shared_wall_span(ra, rb, wall_tol_px)
                            && shared_side == resolved_side
                        {
                            let shared_t0 = (shared_span.p0[0] - span.p0[0]) * span.tangent[0]
                                + (shared_span.p0[1] - span.p0[1]) * span.tangent[1];
                            let shared_t1 = shared_t0 + shared_span.span_px;
                            let ov = (at_px + width_px).min(shared_t1) - at_px.max(shared_t0);
                            if ov > 1e-3 {
                                overlaps_other = Some(other.id.clone());
                                break;
                            }
                        }
                    }
                    if let Some(other_id) = overlaps_other {
                        diagnostics.push(unconnected_diag(
                            door_id,
                            &item.provenance,
                            format!(
                                "door on={room_a} side={} opens into {other_id}; use door(between=[{room_a}, {other_id}])",
                                resolved_side.as_str()
                            ),
                            format!(
                                "Replace with door(between=[{room_a}, {other_id}], side=\"{}\", ...) or move the opening outside the shared wall.",
                                resolved_side.as_str()
                            ),
                        ));
                        continue;
                    }
                }

                // ADA minimum door width check (>= 0.81 m), reported in declared units.
                if width_m + 1e-6 < ADA_MIN_DOOR_WIDTH_M {
                    let min_door_world = scale.meters_to_world(ADA_MIN_DOOR_WIDTH_M);
                    diagnostics.push(Diagnostic {
                        code: DiagnosticCode::Clearance,
                        severity: Severity::Error,
                        target: Some(door_id.clone()),
                        location: Some(Location {
                            page: None,
                            line: line_opt(&item.provenance),
                            bbox: None,
                        }),
                        message: format!(
                            "Door `{door_id}` clear width {} is below ADA minimum {}.",
                            scale.format_world_length(&diagram.units, width_world),
                            scale.format_world_length(&diagram.units, min_door_world)
                        ),
                        measured: Some(width_world),
                        limit: Some(min_door_world),
                        hint: Some(format!(
                            "Increase door width to at least {}.",
                            scale.format_world_length(&diagram.units, min_door_world)
                        )),
                    });
                }

                let p_start = [
                    span.p0[0] + span.tangent[0] * at_px,
                    span.p0[1] + span.tangent[1] * at_px,
                ];
                let p_end = [
                    p_start[0] + span.tangent[0] * width_px,
                    p_start[1] + span.tangent[1] * width_px,
                ];

                // Wall break line over the wall stroke. A corridor also paints an inner trim
                // just inside its walls, so the opening erases that too and matches the
                // physical BFS portal exactly (`p_start..p_end`).
                let touches_corridor = [Some(room_a.as_str()), room_b.as_deref()]
                    .into_iter()
                    .flatten()
                    .any(|id| {
                        node_by_id
                            .get(id)
                            .is_some_and(|n| n.kind == NodeKind::Corridor)
                    });
                let base_break = (tokens.stroke_width * 2.2).max(3.5);
                let break_width = if touches_corridor {
                    base_break.max(2.0 * (CORRIDOR_TRIM_REACH_PX + 0.5))
                } else {
                    base_break
                };
                graphics.push(SceneGraphic::Line {
                    id: format!("{door_id}_break"),
                    layer: String::from("DOORS"),
                    p0: p_start,
                    p1: p_end,
                    stroke: tokens.background,
                    stroke_width: break_width,
                    style: StrokeStyle::Solid,
                    provenance: item.provenance.clone(),
                });

                let swing_disk = if swing.is_hinged() {
                    let swing_normal = match swing {
                        DoorSwingKind::InLeft | DoorSwingKind::InRight => span.normal_in,
                        DoorSwingKind::OutLeft | DoorSwingKind::OutRight => {
                            [-span.normal_in[0], -span.normal_in[1]]
                        }
                        DoorSwingKind::None | DoorSwingKind::Sliding => unreachable!(),
                    };
                    let (hinge, jamb, u_jamb) = match swing {
                        DoorSwingKind::InLeft | DoorSwingKind::OutLeft => {
                            (p_start, p_end, span.tangent)
                        }
                        DoorSwingKind::InRight | DoorSwingKind::OutRight => {
                            (p_end, p_start, [-span.tangent[0], -span.tangent[1]])
                        }
                        DoorSwingKind::None | DoorSwingKind::Sliding => unreachable!(),
                    };
                    let _ = jamb;
                    let open_tip = [
                        hinge[0] + swing_normal[0] * width_px,
                        hinge[1] + swing_normal[1] * width_px,
                    ];

                    let start_deg = u_jamb[1].atan2(u_jamb[0]).to_degrees();
                    let end_deg = swing_normal[1].atan2(swing_normal[0]).to_degrees();
                    let cross = u_jamb[0] * swing_normal[1] - u_jamb[1] * swing_normal[0];
                    let ccw = cross < 0.0;

                    graphics.push(SceneGraphic::Line {
                        id: format!("{door_id}_leaf"),
                        layer: String::from("DOORS"),
                        p0: hinge,
                        p1: open_tip,
                        stroke: tokens.accent,
                        stroke_width: 2.0,
                        style: StrokeStyle::Solid,
                        provenance: item.provenance.clone(),
                    });
                    graphics.push(SceneGraphic::Arc {
                        id: format!("{door_id}_swing"),
                        layer: String::from("SWING"),
                        center: hinge,
                        radius: width_px,
                        start_deg,
                        end_deg,
                        ccw,
                        stroke: tokens.muted_ink,
                        stroke_width: 1.0,
                        style: StrokeStyle::Dashed,
                        provenance: item.provenance.clone(),
                    });

                    Some(QuarterDisk {
                        hinge,
                        radius: width_px,
                        u_jamb,
                        u_open: swing_normal,
                    })
                } else if swing == DoorSwingKind::Sliding {
                    let mid = [(p_start[0] + p_end[0]) * 0.5, (p_start[1] + p_end[1]) * 0.5];
                    let off = 2.0;
                    let n = span.normal_in;
                    graphics.push(SceneGraphic::Line {
                        id: format!("{door_id}_leaf_a"),
                        layer: String::from("DOORS"),
                        p0: [p_start[0] + n[0] * off, p_start[1] + n[1] * off],
                        p1: [mid[0] + n[0] * off, mid[1] + n[1] * off],
                        stroke: tokens.accent,
                        stroke_width: 1.75,
                        style: StrokeStyle::Solid,
                        provenance: item.provenance.clone(),
                    });
                    graphics.push(SceneGraphic::Line {
                        id: format!("{door_id}_leaf_b"),
                        layer: String::from("DOORS"),
                        p0: [mid[0] - n[0] * off, mid[1] - n[1] * off],
                        p1: [p_end[0] - n[0] * off, p_end[1] - n[1] * off],
                        stroke: tokens.accent,
                        stroke_width: 1.75,
                        style: StrokeStyle::Solid,
                        provenance: item.provenance.clone(),
                    });
                    None
                } else {
                    None
                };

                if let Some(lbl) = item_str(item, "label").filter(|s| !s.trim().is_empty()) {
                    let mid = [(p_start[0] + p_end[0]) * 0.5, (p_start[1] + p_end[1]) * 0.5];
                    let label_n = if is_exterior {
                        [-span.normal_in[0], -span.normal_in[1]]
                    } else {
                        span.normal_in
                    };
                    graphics.push(SceneGraphic::Text {
                        id: format!("{door_id}_label"),
                        layer: String::from("DOORS"),
                        pos: [mid[0] + label_n[0] * 14.0, mid[1] + label_n[1] * 14.0],
                        text: lbl.to_owned(),
                        font_size: tokens.edge_label_pt,
                        color: tokens.primary_ink,
                        anchor: TextAnchor::Middle,
                        rotation_deg: 0.0,
                        monospace: false,
                        provenance: item.provenance.clone(),
                    });
                }

                let swing_space = if swing.is_hinged() {
                    match (is_exterior, swing) {
                        (false, DoorSwingKind::InLeft | DoorSwingKind::InRight) => room_b.clone(),
                        (false, DoorSwingKind::OutLeft | DoorSwingKind::OutRight) => {
                            Some(room_a.clone())
                        }
                        (true, DoorSwingKind::InLeft | DoorSwingKind::InRight) => {
                            Some(room_a.clone())
                        }
                        (true, DoorSwingKind::OutLeft | DoorSwingKind::OutRight) => None,
                        (_, DoorSwingKind::None | DoorSwingKind::Sliding) => None,
                    }
                } else {
                    None
                };

                resolved_doors.push(ResolvedDoor {
                    id: door_id,
                    room_a,
                    room_b,
                    is_exterior,
                    egress,
                    p_start,
                    p_end,
                    normal_in: span.normal_in,
                    width_m,
                    swing_disk,
                    swing_space,
                    provenance: item.provenance.clone(),
                });
            }
            "window" => {
                win_seq += 1;
                let win_id = item
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("window_{win_seq:03}"));
                let Some(on_val) = item.named_args.get("on") else {
                    continue;
                };
                let Some((a_id, port_ref)) = extract_on_target(on_val) else {
                    continue;
                };
                let Some(na) = node_by_id.get(a_id.as_str()).copied() else {
                    diagnostics.push(unconnected_diag(
                        win_id,
                        &item.provenance,
                        format!("Window references undeclared room/corridor `{a_id}`."),
                        format!("Declare `{a_id}` as a room() or corridor()."),
                    ));
                    continue;
                };
                if !is_plan_space(na.kind) {
                    diagnostics.push(unconnected_diag(
                        win_id,
                        &item.provenance,
                        format!(
                            "Window target `{a_id}` must be a room or corridor (found `{}`).",
                            na.kind.as_str()
                        ),
                        String::from("Mount windows on a room() or corridor()."),
                    ));
                    continue;
                }
                let explicit_side = item_str(item, "side").and_then(CardinalSide::parse);
                let side = match resolve_on_wall_side("Window", &a_id, port_ref, explicit_side) {
                    Ok(s) => s,
                    Err((msg, hint)) => {
                        diagnostics.push(unconnected_diag(win_id, &item.provenance, msg, hint));
                        continue;
                    }
                };
                let span = exterior_wall_span(rects[&a_id], side);
                let span_world = scale.render_to_world(span.span_px);
                let width_world = item_num(item, "width")
                    .unwrap_or_else(|| scale.meters_to_world(DEFAULT_WINDOW_WIDTH_M));
                let at_world = item_num(item, "at")
                    .unwrap_or_else(|| ((span_world - width_world) * 0.5).max(0.0));
                if at_world + width_world > span_world + 1e-6 {
                    diagnostics.push(unconnected_diag(
                        win_id,
                        &item.provenance,
                        format!(
                            "Window opening (at={at_world:.2} + width={width_world:.2} = {:.2} {}) exceeds wall span {span_world:.2} {}.",
                            at_world + width_world,
                            diagram.units,
                            diagram.units
                        ),
                        format!(
                            "Reduce `at` or `width`, or lengthen the wall to at least {:.2} {}.",
                            at_world + width_world,
                            diagram.units
                        ),
                    ));
                    continue;
                }

                let at_px = scale.world_to_render(at_world);
                let width_px = scale.world_to_render(width_world);
                let p_start = [
                    span.p0[0] + span.tangent[0] * at_px,
                    span.p0[1] + span.tangent[1] * at_px,
                ];
                let p_end = [
                    p_start[0] + span.tangent[0] * width_px,
                    p_start[1] + span.tangent[1] * width_px,
                ];
                let off = 2.0;
                let n = span.normal_in;

                graphics.push(SceneGraphic::Line {
                    id: format!("{win_id}_break"),
                    layer: String::from("WINDOWS"),
                    p0: p_start,
                    p1: p_end,
                    stroke: tokens.background,
                    stroke_width: (tokens.stroke_width * 2.2).max(3.5),
                    style: StrokeStyle::Solid,
                    provenance: item.provenance.clone(),
                });
                graphics.push(SceneGraphic::Line {
                    id: format!("{win_id}_pane_a"),
                    layer: String::from("WINDOWS"),
                    p0: [p_start[0] + n[0] * off, p_start[1] + n[1] * off],
                    p1: [p_end[0] + n[0] * off, p_end[1] + n[1] * off],
                    stroke: tokens.accent,
                    stroke_width: 1.25,
                    style: StrokeStyle::Solid,
                    provenance: item.provenance.clone(),
                });
                graphics.push(SceneGraphic::Line {
                    id: format!("{win_id}_pane_b"),
                    layer: String::from("WINDOWS"),
                    p0: [p_start[0] - n[0] * off, p_start[1] - n[1] * off],
                    p1: [p_end[0] - n[0] * off, p_end[1] - n[1] * off],
                    stroke: tokens.accent,
                    stroke_width: 1.25,
                    style: StrokeStyle::Solid,
                    provenance: item.provenance.clone(),
                });

                if let Some(lbl) = item_str(item, "label").filter(|s| !s.trim().is_empty()) {
                    let mid = [(p_start[0] + p_end[0]) * 0.5, (p_start[1] + p_end[1]) * 0.5];
                    graphics.push(SceneGraphic::Text {
                        id: format!("{win_id}_label"),
                        layer: String::from("WINDOWS"),
                        pos: [mid[0] - n[0] * 14.0, mid[1] - n[1] * 14.0],
                        text: lbl.to_owned(),
                        font_size: tokens.edge_label_pt,
                        color: tokens.primary_ink,
                        anchor: TextAnchor::Middle,
                        rotation_deg: 0.0,
                        monospace: false,
                        provenance: item.provenance.clone(),
                    });
                }
            }
            "dim" => {
                dim_seq += 1;
                let dim_id = item
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("dim_{dim_seq:03}"));

                let resolved = if let (Some(from_v), Some(to_v)) =
                    (item.named_args.get("from"), item.named_args.get("to"))
                {
                    resolve_point_value(from_v, &rects, scale).and_then(|p0| {
                        resolve_point_value(to_v, &rects, scale)
                            .map(|p1| (p0, p1, -default_dim_off_px, false))
                    })
                } else if item.positional_args.len() == 2 {
                    resolve_point_value(&item.positional_args[0], &rects, scale).and_then(|p0| {
                        resolve_point_value(&item.positional_args[1], &rects, scale)
                            .map(|p1| (p0, p1, -default_dim_off_px, false))
                    })
                } else if let Some(target_v) = item
                    .named_args
                    .get("target")
                    .or_else(|| item.positional_args.first())
                {
                    resolve_wall_dim_segment(target_v, &rects, default_dim_off_px)
                } else {
                    Err(String::from("dim() missing endpoint specification"))
                };

                let (p0, p1, default_off, vertical_wall) = match resolved {
                    Ok(v) => v,
                    Err(msg) => {
                        diagnostics.push(unconnected_diag(
                            dim_id,
                            &item.provenance,
                            msg,
                            String::from(
                                "Reference an existing wall port (e.g. lab.north_wall) or two valid endpoints.",
                            ),
                        ));
                        continue;
                    }
                };

                let len_px = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                if len_px <= 1e-6 {
                    diagnostics.push(unconnected_diag(
                        dim_id,
                        &item.provenance,
                        String::from("dim() endpoints coincide (zero measured distance)."),
                        String::from("Specify two distinct dimension endpoints."),
                    ));
                    continue;
                }

                // Single named walls use screen axes: positive offsets go down (south) or
                // right (east), negative go up or left. Vertical walls run top to bottom, so
                // their dimension normal points left and explicit offsets are negated here.
                // Two-point dimensions keep their directed normal.
                let offset_px = item_num(item, "offset").map_or(default_off, |v| {
                    let px = scale.world_to_render(v);
                    if vertical_wall { -px } else { px }
                });
                let len_world = scale.render_to_world(len_px);
                let label = item_str(item, "label").map_or_else(
                    || scale.format_world_length(&diagram.units, len_world),
                    str::to_owned,
                );

                let font_size = tokens.edge_label_pt;
                graphics.push(SceneGraphic::Dimension {
                    label_ink: ink_measurer.measure_dimension_ink(&label, font_size),
                    id: dim_id,
                    layer: String::from("DIMS"),
                    kind: DimensionKind::Linear,
                    p0,
                    p1,
                    offset: offset_px,
                    label,
                    stroke: tokens.accent,
                    text_color: tokens.primary_ink,
                    font_size,
                    stroke_width: 1.0,
                    provenance: item.provenance.clone(),
                });
            }
            _ => {}
        }
    }

    // 4. Auto-expand canvas around all nodes + exterior door swings + dimensions when
    //    canvas_w / canvas_h are omitted; preserve explicit canvas_w / canvas_h.
    let mut content_bounds: Option<Rect2D> = None;
    for rect in rects.values() {
        content_bounds = Some(union_rect(content_bounds, *rect));
    }
    // The same painted-ink bounds as strict CLIPPING lint, so auto-fit never clips labels.
    for g in &graphics {
        if let Some(gb) = measure_graphic_ink_bounds(g, &diagram.units, Some(fonts)) {
            content_bounds = Some(union_rect(content_bounds, gb));
        }
    }

    let explicit_w_px = diagram.canvas_w.map(|w| scale.world_to_render(w));
    let explicit_h_px = diagram.canvas_h.map(|h| scale.world_to_render(h));

    let (shift_x, shift_y, scene_w, scene_h) = match content_bounds {
        Some(bounds) => {
            let sx = if explicit_w_px.is_some() {
                0.0
            } else {
                canvas_pad - bounds.x0
            };
            let sy = if explicit_h_px.is_some() {
                0.0
            } else {
                canvas_pad - bounds.y0
            };
            let w = explicit_w_px.unwrap_or_else(|| (bounds.width() + 2.0 * canvas_pad).max(1.0));
            let h = explicit_h_px.unwrap_or_else(|| (bounds.height() + 2.0 * canvas_pad).max(1.0));
            (sx, sy, w, h)
        }
        None => (
            0.0,
            0.0,
            explicit_w_px.unwrap_or(320.0),
            explicit_h_px.unwrap_or(180.0),
        ),
    };

    if shift_x.abs() > 1e-9 || shift_y.abs() > 1e-9 {
        for rect in rects.values_mut() {
            *rect = shift_rect(*rect, shift_x, shift_y);
        }
        for g in &mut graphics {
            shift_graphic(g, shift_x, shift_y);
        }
        for d in &mut resolved_doors {
            d.p_start = shift_point(d.p_start, shift_x, shift_y);
            d.p_end = shift_point(d.p_end, shift_x, shift_y);
            if let Some(disk) = &mut d.swing_disk {
                disk.hinge = shift_point(disk.hinge, shift_x, shift_y);
            }
        }
    }

    // 5. Assemble SceneNodes and deterministic sorted SceneGraphics.
    let mut scene_nodes: Vec<SceneNode> = Vec::with_capacity(diagram.nodes.len());
    for node in &diagram.nodes {
        let Some(&rect) = rects.get(&node.id) else {
            return Err(CompileError::SolverInternal(format!(
                "missing solved rectangle for plan node `{}`",
                node.id
            )));
        };
        let (rendered_label, rendered_sublabel, font_size, label_fits) =
            layout_node_labels(node, rect, tokens, &mut measurer);
        if !label_fits {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Overflow,
                severity: Severity::Error,
                target: Some(node.id.clone()),
                location: Some(Location {
                    page: None,
                    line: line_opt(&node.provenance),
                    bbox: Some([rect.x0, rect.y0, rect.x1, rect.y1]),
                }),
                message: format!(
                    "Fixture `{}` title `{}` does not fit inside its {:.0}x{:.0} px footprint.",
                    node.id,
                    node.label,
                    rect.width(),
                    rect.height()
                ),
                measured: None,
                limit: None,
                hint: Some(String::from(
                    "Shorten the fixture label or enlarge the fixture.",
                )),
            });
        }
        let z_order = match node.kind {
            NodeKind::Room | NodeKind::Corridor => 0,
            NodeKind::Wall => 50,
            NodeKind::Fixture => 100,
            _ => 120,
        };
        let fill = node.kind.default_fill(tokens);
        let stroke = node.kind.default_stroke(tokens);
        let radius = node.kind.default_radius(tokens);
        let text_color = if node.kind == NodeKind::Wall {
            tokens.background
        } else {
            tokens.primary_ink
        };
        let ports = plan_node_ports(node.kind, rect, &node.allowed_ports);

        scene_nodes.push(SceneNode {
            presentation: Default::default(),
            id: node.id.clone(),
            kind: node.kind,
            label: rendered_label,
            sublabel: rendered_sublabel,
            rect,
            parent_id: node.parent_id.clone(),
            z_order,
            fill,
            stroke,
            text_color,
            font_size,
            radius,
            dashed: node.dashed,
            ports,
            provenance: node.provenance.clone(),
        });
    }

    graphics.sort_by(|a, b| a.id().cmp(b.id()));

    let mut scene = Scene2D {
        units: diagram.units.clone(),
        unit_scale: scale.unit_scale,
        world_origin: None,
        width: scene_w,
        height: scene_h,
        canvas_pad,
        theme: diagram.theme,
        title: None,
        nodes: scene_nodes,
        edges: Vec::new(),
        labels: Vec::new(),
        graphics,
    };

    // 5b. Move room/corridor titles off painted fixtures, walls, doors and annotations.
    relocate_room_titles(&mut scene, &ink_measurer);

    // 6. Plan-specific Layer 1 & Layer 2 lints.
    let mut scene_node_map: BTreeMap<&str, &SceneNode> = BTreeMap::new();
    for sn in &scene.nodes {
        scene_node_map.insert(sn.id.as_str(), sn);
    }

    // 6a. Corridor min_width (Clearance), room/corridor min_area/max_area (Error) & target_area (Warning).
    for node in &diagram.nodes {
        let Some(sn) = scene_node_map.get(node.id.as_str()).copied() else {
            continue;
        };
        let line = line_opt(&node.provenance);
        let bbox = Some([sn.rect.x0, sn.rect.y0, sn.rect.x1, sn.rect.y1]);

        if node.kind == NodeKind::Corridor {
            let min_dim_world = scale.render_to_world(sn.rect.width().min(sn.rect.height()));
            let req_world = extra_num(node, "min_width")
                .unwrap_or_else(|| scale.meters_to_world(DEFAULT_MIN_CORRIDOR_WIDTH_M));
            if scale.world_to_meters(min_dim_world) + 1e-6 < scale.world_to_meters(req_world) {
                diagnostics.push(Diagnostic {
                    code: DiagnosticCode::Clearance,
                    severity: Severity::Error,
                    target: Some(node.id.clone()),
                    location: Some(Location {
                        page: None,
                        line,
                        bbox,
                    }),
                    message: format!(
                        "Corridor `{}` clear width {} is below required minimum {}.",
                        node.id,
                        scale.format_world_length(&diagram.units, min_dim_world),
                        scale.format_world_length(&diagram.units, req_world)
                    ),
                    measured: Some(min_dim_world),
                    limit: Some(req_world),
                    hint: Some(format!(
                        "Increase corridor narrow dimension to at least {}.",
                        scale.format_world_length(&diagram.units, req_world)
                    )),
                });
            }
        }

        if is_plan_space(node.kind) {
            let area_world = scale.render_area_to_world(sn.rect.width() * sn.rect.height());
            if let Some(min_area) = extra_num(node, "min_area")
                && area_world + 1e-6 < min_area
            {
                diagnostics.push(Diagnostic {
                    code: DiagnosticCode::EvidenceCompleteness,
                    severity: Severity::Error,
                    target: Some(node.id.clone()),
                    location: Some(Location {
                        page: None,
                        line,
                        bbox,
                    }),
                    message: format!(
                        "{} `{}` area {area_world:.2} {}² is below declared min_area {min_area:.2} {}².",
                        node.kind.as_str(),
                        node.id,
                        diagram.units,
                        diagram.units
                    ),
                    measured: Some(area_world),
                    limit: Some(min_area),
                    hint: Some(format!(
                        "Enlarge `{}` width or height so area >= {min_area:.2} {}².",
                        node.id, diagram.units
                    )),
                });
            }
            if let Some(max_area) = extra_num(node, "max_area")
                && area_world - 1e-6 > max_area
            {
                diagnostics.push(Diagnostic {
                    code: DiagnosticCode::EvidenceCompleteness,
                    severity: Severity::Error,
                    target: Some(node.id.clone()),
                    location: Some(Location {
                        page: None,
                        line,
                        bbox,
                    }),
                    message: format!(
                        "{} `{}` area {area_world:.2} {}² exceeds declared max_area {max_area:.2} {}².",
                        node.kind.as_str(),
                        node.id,
                        diagram.units,
                        diagram.units
                    ),
                    measured: Some(area_world),
                    limit: Some(max_area),
                    hint: Some(format!(
                        "Reduce `{}` width or height so area <= {max_area:.2} {}².",
                        node.id, diagram.units
                    )),
                });
            }
            if let Some(target_area) = extra_num(node, "target_area")
                && target_area > 0.0
            {
                let drift = (area_world - target_area).abs() / target_area;
                if drift > 0.10 + 1e-9 {
                    diagnostics.push(Diagnostic {
                        code: DiagnosticCode::EvidenceCompleteness,
                        severity: Severity::Warning,
                        target: Some(node.id.clone()),
                        location: Some(Location {
                            page: None,
                            line,
                            bbox,
                        }),
                        message: format!(
                            "{} `{}` area {area_world:.2} {}² drifts {:.1}% from target_area {target_area:.2} {}² (> 10%).",
                            node.kind.as_str(),
                            node.id,
                            diagram.units,
                            drift * 100.0,
                            diagram.units
                        ),
                        measured: Some(area_world),
                        limit: Some(target_area),
                        hint: Some(format!(
                            "Adjust `{}` dimensions within ±10% of target_area {target_area:.2} {}².",
                            node.id, diagram.units
                        )),
                    });
                }
            }
        }

        // 6b. Child containment check (Clipping error when child extends outside parent room/corridor).
        if let Some(pid) = node.parent_id.as_deref()
            && let Some(parent_sn) = scene_node_map.get(pid).copied()
        {
            let overflow = Rect2D::overflow_amount(sn.rect, parent_sn.rect);
            if overflow > CHILD_CLIPPING_EPS_PX {
                let overflow_world = scale.render_to_world(overflow);
                diagnostics.push(Diagnostic {
                    code: DiagnosticCode::Clipping,
                    severity: Severity::Error,
                    target: Some(node.id.clone()),
                    location: Some(Location {
                        page: None,
                        line,
                        bbox,
                    }),
                    message: format!(
                        "{} `{}` extends {} outside enclosing {} `{pid}`.",
                        node.kind.as_str(),
                        node.id,
                        scale.format_world_length(&diagram.units, overflow_world),
                        parent_sn.kind.as_str()
                    ),
                    measured: Some(overflow_world),
                    limit: Some(scale.render_to_world(CHILD_CLIPPING_EPS_PX)),
                    hint: Some(format!(
                        "Adjust x/y or w/h of `{}` so it fits completely inside `{pid}`.",
                        node.id
                    )),
                });
            }
        }

        // 6b2. Explicit fixture(clearance=c) check against enclosing space walls and sibling Fixture/Wall nodes.
        if node.kind == NodeKind::Fixture
            && let Some(clearance_world) = extra_num(node, "clearance")
            && clearance_world > 0.0
        {
            let mut min_dist_px = f64::INFINITY;
            let mut closest_desc = String::from("enclosing walls");

            if let Some(pid) = node.parent_id.as_deref()
                && let Some(parent_sn) = scene_node_map.get(pid).copied()
                && is_plan_space(parent_sn.kind)
            {
                let wall_d = (sn.rect.x0 - parent_sn.rect.x0)
                    .min(parent_sn.rect.x1 - sn.rect.x1)
                    .min(sn.rect.y0 - parent_sn.rect.y0)
                    .min(parent_sn.rect.y1 - sn.rect.y1);
                if wall_d < min_dist_px {
                    min_dist_px = wall_d;
                    closest_desc = format!("{} `{pid}` wall", parent_sn.kind.as_str());
                }
            }

            for other in &diagram.nodes {
                if other.id == node.id
                    || other.parent_id != node.parent_id
                    || !matches!(other.kind, NodeKind::Fixture | NodeKind::Wall)
                {
                    continue;
                }
                if let Some(other_sn) = scene_node_map.get(other.id.as_str()).copied() {
                    let d = rect_to_rect_distance(sn.rect, other_sn.rect);
                    if d < min_dist_px {
                        min_dist_px = d;
                        closest_desc = format!("{} `{}`", other.kind.as_str(), other.id);
                    }
                }
            }

            if min_dist_px.is_finite() {
                let min_dist_world = scale.render_to_world(min_dist_px);
                if min_dist_world + 1e-6 < clearance_world {
                    diagnostics.push(Diagnostic {
                        code: DiagnosticCode::Clearance,
                        severity: Severity::Error,
                        target: Some(node.id.clone()),
                        location: Some(Location {
                            page: None,
                            line,
                            bbox,
                        }),
                        message: format!(
                            "Fixture `{}` clear distance {} to {closest_desc} is below declared clearance {}.",
                            node.id,
                            scale.format_world_length(&diagram.units, min_dist_world),
                            scale.format_world_length(&diagram.units, clearance_world)
                        ),
                        measured: Some(min_dist_world),
                        limit: Some(clearance_world),
                        hint: Some(format!(
                            "Reposition `{}` or nearby walls/fixtures to maintain at least {} clearance.",
                            node.id,
                            scale.format_world_length(&diagram.units, clearance_world)
                        )),
                    });
                }
            }
        }
    }

    // 6c. Exact quarter-circle hinged door-swing occlusion against ANY Fixture or Wall rect,
    //     hinged swing containment inside receiving space, and analytical opposing quarter-disk overlap.
    let swing_eps_px = scale.meters_to_render(SWING_EPS_M);
    let swing_obstacles: Vec<&SceneNode> = scene
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::Fixture | NodeKind::Wall))
        .collect();

    for door in &resolved_doors {
        let Some(disk) = &door.swing_disk else {
            continue;
        };
        let width_world = scale.meters_to_world(door.width_m);

        // Hinged door swing must stay within its receiving room/corridor envelope.
        if let Some(space_id) = door.swing_space.as_deref()
            && let Some(space_sn) = scene_node_map.get(space_id).copied()
        {
            let dbox = disk.aabb();
            let overflow = Rect2D::overflow_amount(dbox, space_sn.rect);
            if overflow > swing_eps_px {
                let overflow_world = scale.render_to_world(overflow);
                diagnostics.push(Diagnostic {
                    code: DiagnosticCode::Collision,
                    severity: Severity::Error,
                    target: Some(format!("{} <-> {}", door.id, space_id)),
                    location: Some(Location {
                        page: None,
                        line: line_opt(&door.provenance),
                        bbox: Some([dbox.x0, dbox.y0, dbox.x1, dbox.y1]),
                    }),
                    message: format!(
                        "Door `{}` swing arc (width {}) extends {} outside {} `{space_id}`.",
                        door.id,
                        scale.format_world_length(&diagram.units, width_world),
                        scale.format_world_length(&diagram.units, overflow_world),
                        space_sn.kind.as_str()
                    ),
                    measured: Some(overflow_world),
                    limit: Some(0.0),
                    hint: Some(format!(
                        "Reduce door width, reverse swing direction, use swing=\"sliding\", or widen `{space_id}`."
                    )),
                });
            }
        }

        for obs in &swing_obstacles {
            if disk.intersects_rect(obs.rect, swing_eps_px) {
                diagnostics.push(Diagnostic {
                    code: DiagnosticCode::Collision,
                    severity: Severity::Error,
                    target: Some(format!("{} <-> {}", door.id, obs.id)),
                    location: Some(Location {
                        page: None,
                        line: line_opt(&door.provenance),
                        bbox: Some([obs.rect.x0, obs.rect.y0, obs.rect.x1, obs.rect.y1]),
                    }),
                    message: format!(
                        "Door `{}` swing arc (width {}) collides with {} `{}`.",
                        door.id,
                        scale.format_world_length(&diagram.units, width_world),
                        obs.kind.as_str(),
                        obs.id
                    ),
                    measured: Some(width_world),
                    limit: Some(0.0),
                    hint: Some(format!(
                        "Relocate `{}` outside the door swing clearance, reverse swing direction, or use swing=\"sliding\".",
                        obs.id
                    )),
                });
            }
        }
    }

    for i in 0..resolved_doors.len() {
        let Some(d1) = &resolved_doors[i].swing_disk else {
            continue;
        };
        for j in (i + 1)..resolved_doors.len() {
            let Some(d2) = &resolved_doors[j].swing_disk else {
                continue;
            };
            if d1.intersects_quarter_disk(d2, swing_eps_px) {
                let line = resolved_doors[i]
                    .provenance
                    .span
                    .line
                    .max(resolved_doors[j].provenance.span.line);
                let a_box = d1.aabb();
                diagnostics.push(Diagnostic {
                    code: DiagnosticCode::Collision,
                    severity: Severity::Error,
                    target: Some(format!("{} <-> {}", resolved_doors[i].id, resolved_doors[j].id)),
                    location: Some(Location {
                        page: None,
                        line: (line > 0).then_some(line),
                        bbox: Some([a_box.x0, a_box.y0, a_box.x1, a_box.y1]),
                    }),
                    message: format!(
                        "Opposing hinged door swings `{}` and `{}` intersect.",
                        resolved_doors[i].id, resolved_doors[j].id
                    ),
                    measured: None,
                    limit: Some(0.0),
                    hint: Some(String::from(
                        "Reverse one door's swing direction, offset door positions along the wall, or use swing=\"sliding\".",
                    )),
                });
            }
        }
    }

    // 6d. Inflated-radius (0.38 m) swept-segment BFS egress reachability + missing exterior egress warning.
    run_egress_bfs_lints(
        &scene.nodes,
        &resolved_doors,
        scale,
        &diagram.units,
        &mut diagnostics,
    );

    // 6e. Universal Scene2D lints + declared node inventory parity.
    diagnostics.extend(lint_scene_with_fonts(&scene, Some(fonts)));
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
    use sculta_core::lint::{DiagnosticCode, Severity};
    use sculta_core::mcp::ExitCode;
    use sculta_scene2d::{
        FontRegistry, parse_dxf_summary, render_dxf, render_png_proof, render_svg,
    };

    use crate::compile::{CompileConfig, compile_source};
    use crate::topics::topic_reference;

    fn test_fonts() -> FontRegistry {
        FontRegistry::from_slices([
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf")
                .as_slice(),
        ])
    }

    #[test]
    fn room_title_and_dimension_ink_agree_with_strict_lint() {
        let fonts = test_fonts();
        let ink = sculta_scene2d::FontInkMeasurer::new(&fonts).unwrap();
        let mut scene = compile_source(
            r#"pack("plan")
units("m")
r=room("Studio",w=4,h=3)
door(on=r,side="south",at=1,width=1,swing="none",egress=true)
dim(r.north_wall,offset=-0.45,label="4.00 m")
"#,
            &fonts,
            CompileConfig::default(),
        )
        .unwrap()
        .scene
        .unwrap();
        let room = scene.nodes[0].clone();
        assert!(room.presentation.header_origin.is_none());
        let header = ink.measure_header_ink(&room);
        let title = header[0];
        scene
            .graphics
            .retain(|g| matches!(g, sculta_scene2d::SceneGraphic::Dimension { .. }));
        let graphic = &mut scene.graphics[0];
        let sculta_scene2d::SceneGraphic::Dimension { p0, p1, offset, .. } = graphic else {
            panic!()
        };
        *p0 = [room.rect.x0 + 4., room.rect.y0 + 40.];
        *p1 = [room.rect.x0 + 72., room.rect.y0 + 40.];
        *offset = 0.;
        let dim = super::dimension_text_boxes(&scene)[0];
        let dx = room.rect.x0 + (title.x0 + title.x1 - dim.x0 - dim.x1) * 0.5;
        let dy = room.rect.y0 + title.y1 - dim.y1;
        super::shift_graphic(&mut scene.graphics[0], dx, dy);
        for expected_clear in [false, true] {
            let paint_clear = super::room_title_is_clear(&room, &scene, Some(&ink));
            assert!(paint_clear);
            let clear = paint_clear
                && super::local_ink_clear_of(&room, &header, &super::dimension_text_boxes(&scene));
            let issues = sculta_scene2d::lint_scene_with_fonts(&scene, Some(&fonts));
            assert_eq!(clear, expected_clear);
            assert_eq!(
                clear,
                !issues.iter().any(|d| d.code == DiagnosticCode::Collision
                    && d.target.as_deref().is_some_and(|t| t.contains("r.header"))),
                "{issues:?}"
            );
            super::shift_graphic(&mut scene.graphics[0], 100., 60.);
        }
    }

    #[test]
    fn recipe_pack_plan_compiles_cleanly_deterministically_with_png_and_dxf() {
        let topic = topic_reference("pack:plan").expect("pack:plan topic");
        let recipe = topic["recipe"].as_str().expect("recipe string");
        let fonts = test_fonts();

        let out_a = compile_source(recipe, &fonts, CompileConfig::default())
            .expect("RECIPE_PACK_PLAN must compile");
        let out_b = compile_source(recipe, &fonts, CompileConfig::default())
            .expect("repeat compile must succeed");

        assert!(
            out_a.report.ok && out_a.report.is_clean(),
            "RECIPE_PACK_PLAN must have 0 errors and 0 warnings, got errors={:?} warnings={:?}",
            out_a.report.errors,
            out_a.report.warnings
        );
        assert_eq!(out_a.exit_code(), ExitCode::Success);

        let scene_a = out_a.scene.expect("scene present");
        let scene_b = out_b.scene.expect("scene present");
        assert_eq!(scene_a.units, "m");
        assert!((scene_a.unit_scale - 80.0).abs() < 1e-9);

        let svg_a = render_svg(&scene_a);
        let svg_b = render_svg(&scene_b);
        assert_eq!(svg_a, svg_b, "plan SVG must be byte-identical");
        assert!(
            svg_a.contains("data-sculta-units=\"m\""),
            "SVG must carry physical units metadata"
        );

        let (png, w, h) = render_png_proof(&scene_a, &fonts, 640).expect("PNG proof renders");
        assert!(w > 0 && h > 0);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        let dxf = render_dxf(&scene_a).expect("DXF export succeeds");
        let summary = parse_dxf_summary(&dxf).expect("DXF summary parses");
        assert_eq!(summary.acad_version, "AC1024");
        assert_eq!(summary.insunits, 6);
        assert!(summary.layers.contains("DOORS"));
        assert!(summary.layers.contains("SWING"));
        assert!(summary.layers.contains("WINDOWS"));
        assert!(summary.layers.contains("DIMS"));
        assert!(summary.entity_counts.get("ARC").copied().unwrap_or(0) >= 2);
        assert!(summary.entity_counts.get("DIMENSION").copied().unwrap_or(0) >= 1);
    }

    #[test]
    fn all_plan_units_m_mm_px_compile_cleanly() {
        let fonts = test_fonts();

        let src_m = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.2, h=3.6)
lab = room("Lab", w=4.0, h=3.6) | east_of(hall, flush=true) | align_top(hall)
door(on=hall, side="west", at=1.0, width=0.90, swing="out", egress=true)
door(between=[hall, lab], side="east", at=1.0, width=0.90, swing="in")
dim(lab.north_wall, offset=-0.4)
"#;
        let out_m = compile_source(src_m, &fonts, CompileConfig::default()).expect("m compiles");
        assert!(out_m.report.is_clean(), "m report: {:?}", out_m.report);

        let src_mm = r#"
pack("plan")
units("mm")
hall = corridor("Hall", w=1200, h=3600)
lab = room("Lab", w=4000, h=3600) | east_of(hall, flush=true) | align_top(hall)
door(on=hall, side="west", at=1000, width=900, swing="out", egress=true)
door(between=[hall, lab], side="east", at=1000, width=900, swing="in")
dim(lab.north_wall, offset=-400)
"#;
        let out_mm = compile_source(src_mm, &fonts, CompileConfig::default()).expect("mm compiles");
        assert!(out_mm.report.is_clean(), "mm report: {:?}", out_mm.report);
        let dxf_mm = render_dxf(out_mm.scene.as_ref().expect("scene")).expect("mm dxf");
        assert_eq!(
            parse_dxf_summary(&dxf_mm).expect("mm dxf summary").insunits,
            4
        );

        let src_px = r#"
pack("plan")
units("px")
hall = corridor("Hall", w=96, h=288)
lab = room("Lab", w=320, h=288) | east_of(hall, flush=true) | align_top(hall)
door(on=hall, side="west", at=80, width=72, swing="out", egress=true)
door(between=[hall, lab], side="east", at=80, width=72, swing="in")
dim(lab.north_wall, offset=-32)
"#;
        let out_px = compile_source(src_px, &fonts, CompileConfig::default()).expect("px compiles");
        assert!(out_px.report.is_clean(), "px report: {:?}", out_px.report);
        let dxf_px = render_dxf(out_px.scene.as_ref().expect("scene")).expect("px dxf");
        assert_eq!(
            parse_dxf_summary(&dxf_px).expect("px dxf summary").insunits,
            0
        );
    }

    #[test]
    fn non_adjacent_between_and_undersized_wall_span_emit_unconnected() {
        let fonts = test_fonts();
        let src_non_adj = r#"
pack("plan")
units("m")
a = room("A", w=3.0, h=3.0)
b = room("B", w=3.0, h=3.0) | east_of(a, flush=true) | align_top(a)
c = room("C", w=3.0, h=3.0) | east_of(b, flush=true) | align_top(b)
door(on=a, side="west", at=1.0, width=0.90, swing="out", egress=true)
door(between=[a, b], at=1.0, width=0.90, swing="in")
door(between=[b, c], at=1.0, width=0.90, swing="in")
bad_door = door(between=[a, c], at=1.0, width=0.90, swing="in")
"#;
        let out_non_adj = compile_source(src_non_adj, &fonts, CompileConfig::default())
            .expect("compiles with unconnected");
        assert_eq!(out_non_adj.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_non_adj.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("bad_door")
            }),
            "expected Unconnected for bad_door, got {:?}",
            out_non_adj.report.errors
        );

        let src_span = r#"
pack("plan")
units("m")
a = room("A", w=3.0, h=3.0)
door(on=a, side="west", at=1.0, width=0.90, swing="out", egress=true)
too_wide = door(on=a, side="north", at=2.5, width=0.90, swing="out")
win_wide = window(on=a, side="south", at=2.2, width=1.2)
"#;
        let out_span = compile_source(src_span, &fonts, CompileConfig::default())
            .expect("compiles with span errors");
        assert_eq!(out_span.exit_code(), ExitCode::StrictLintFailure);
        for target in ["too_wide", "win_wide"] {
            assert!(
                out_span.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::Unconnected
                        && d.severity == Severity::Error
                        && d.target.as_deref() == Some(target)
                }),
                "expected Unconnected for {target}, got {:?}",
                out_span.report.errors
            );
        }
    }

    #[test]
    fn ada_door_and_corridor_clearance_boundaries() {
        let fonts = test_fonts();

        // Failing: door 0.78 m (< 0.81 m) and corridor 0.85 m (< 0.91 m) and custom min_width 1.2 m.
        let src_fail = r#"
pack("plan")
units("m")
h1 = corridor("Narrow", w=0.85, h=3.0)
h2 = corridor("Custom", w=1.10, h=3.0, min_width=1.20) | east_of(h1, flush=true) | align_top(h1)
d_narrow = door(on=h1, side="west", at=1.0, width=0.78, swing="out", egress=true)
door(between=[h1, h2], at=1.0, width=0.90, swing="in")
"#;
        let out_fail = compile_source(src_fail, &fonts, CompileConfig::default())
            .expect("compiles with clearance errors");
        assert_eq!(out_fail.exit_code(), ExitCode::StrictLintFailure);
        for target in ["h1", "h2", "d_narrow"] {
            assert!(
                out_fail.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::Clearance
                        && d.severity == Severity::Error
                        && d.target.as_deref() == Some(target)
                }),
                "expected Clearance error on `{target}`, got {:?}",
                out_fail.report.errors
            );
        }

        // Exact ADA minimums (0.81 m door, 0.91 m corridor) must be clean!
        let src_exact = r#"
pack("plan")
units("m")
h = corridor("Hall", w=0.91, h=3.0)
r = room("Room", w=3.0, h=3.0) | east_of(h, flush=true) | align_top(h)
door(on=h, side="west", at=1.0, width=0.81, swing="out", egress=true)
door(between=[h, r], at=1.0, width=0.81, swing="in")
"#;
        let out_exact = compile_source(src_exact, &fonts, CompileConfig::default())
            .expect("exact ADA compiles");
        assert!(
            out_exact.report.is_clean(),
            "exact 0.81 m door & 0.91 m corridor must be clean, got errors={:?} warnings={:?}",
            out_exact.report.errors,
            out_exact.report.warnings
        );
    }

    #[test]
    fn door_swing_collision_with_fixture_opposing_door_and_sliding_bypass() {
        let fonts = test_fonts();

        // Fixture directly inside door swing arc -> Collision.
        let src_fix = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.4, h=4.0)
lab = room("Lab", w=4.0, h=4.0) | east_of(hall, flush=true) | align_top(hall) {
    desk = fixture("Desk", x=0.3, y=1.3, w=1.0, h=0.8)
}
door(on=hall, side="west", at=1.0, width=0.90, swing="out", egress=true)
d_lab = door(between=[hall, lab], side="east", at=1.0, width=0.90, swing="in")
"#;
        let out_fix = compile_source(src_fix, &fonts, CompileConfig::default())
            .expect("compiles with swing collision");
        assert_eq!(out_fix.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_fix.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Collision
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("d_lab <-> desk")
            }),
            "expected swing Collision d_lab <-> desk, got {:?}",
            out_fix.report.errors
        );

        // Sliding door bypasses swing arc collision completely.
        let src_slide = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.4, h=4.0)
lab = room("Lab", w=4.0, h=4.0) | east_of(hall, flush=true) | align_top(hall) {
    desk = fixture("Desk", x=0.8, y=2.2, w=1.0, h=0.8)
}
door(on=hall, side="west", at=1.0, width=0.90, swing="out", egress=true)
d_slide = door(between=[hall, lab], side="east", at=1.0, width=0.90, swing="sliding")
"#;
        let out_slide =
            compile_source(src_slide, &fonts, CompileConfig::default()).expect("sliding compiles");
        assert!(
            !out_slide
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Collision),
            "sliding door must not trigger swing Collision: {:?}",
            out_slide.report.errors
        );

        // Opposing hinged doors swinging into a narrow 1.3 m corridor -> Collision.
        let src_opp = r#"
pack("plan")
units("m")
west_rm = room("West", w=3.0, h=4.0)
hall = corridor("Hall", w=1.3, h=4.0) | east_of(west_rm, flush=true) | align_top(west_rm)
east_rm = room("East", w=3.0, h=4.0) | east_of(hall, flush=true) | align_top(hall)
door(on=hall, side="north", at=0.15, width=0.90, swing="out", egress=true)
d_w = door(between=[west_rm, hall], at=1.5, width=0.90, swing="in")
d_e = door(between=[hall, east_rm], at=1.5, width=0.90, swing="out")
"#;
        let out_opp = compile_source(src_opp, &fonts, CompileConfig::default())
            .expect("compiles with opposing door collision");
        assert_eq!(out_opp.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_opp.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Collision
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("d_w <-> d_e")
            }),
            "expected opposing door swing Collision d_w <-> d_e, got {:?}",
            out_opp.report.errors
        );
    }

    #[test]
    fn bfs_egress_distinguishes_disconnected_room_from_fixture_pinch_and_avoids_081_aliasing() {
        let fonts = test_fonts();

        // 1. Disconnected room (no door to vault) -> Unconnected.
        let src_disconn = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.4, h=4.0)
vault = room("Vault", w=3.0, h=4.0) | east_of(hall, flush=true) | align_top(hall)
door(on=hall, side="west", at=1.0, width=0.90, swing="out", egress=true)
"#;
        let out_disconn = compile_source(src_disconn, &fonts, CompileConfig::default())
            .expect("compiles with disconnected room");
        assert_eq!(out_disconn.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_disconn.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("vault")
            }),
            "expected Unconnected for disconnected vault, got {:?}",
            out_disconn.report.errors
        );

        // 2. Fixture pinches corridor down to 0.55 m (< 0.76 m) between south egress door
        //    and north door to back_room -> Clearance (NOT Unconnected).
        let src_pinch = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.4, h=5.0) {
    blocker = fixture("Cart", x=0.55, y=2.0, w=0.80, h=0.80)
}
back = room("Back", w=3.0, h=3.0) | east_of(hall, flush=true) | align_top(hall)
door(on=hall, side="south", at=0.25, width=0.90, swing="out", egress=true)
door(between=[hall, back], at=0.4, width=0.90, swing="in")
"#;
        let out_pinch = compile_source(src_pinch, &fonts, CompileConfig::default())
            .expect("compiles with pinch clearance error");
        assert_eq!(out_pinch.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_pinch.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clearance
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("back")
            }),
            "expected Clearance for pinched back room, got {:?}",
            out_pinch.report.errors
        );
        assert!(
            !out_pinch
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Unconnected
                    && d.target.as_deref() == Some("back")),
            "pinched room must report Clearance, not Unconnected"
        );

        // 3. Exact 0.81 m doors at non-grid-aligned offsets must NOT be falsely blocked by aliasing.
        let src_081 = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.0, h=4.0)
r1 = room("Lab", w=3.0, h=4.0) | east_of(hall, flush=true) | align_top(hall)
door(on=hall, side="west", at=1.13, width=0.81, swing="out", egress=true)
door(between=[hall, r1], at=1.17, width=0.81, swing="in")
"#;
        let out_081 =
            compile_source(src_081, &fonts, CompileConfig::default()).expect("0.81 m compiles");
        assert!(
            out_081.report.is_clean(),
            "0.81 m doors must not trigger grid-aliasing BFS failures: errors={:?} warnings={:?}",
            out_081.report.errors,
            out_081.report.warnings
        );
    }

    #[test]
    fn area_bounds_and_target_area_drift_and_missing_egress_warning() {
        let fonts = test_fonts();

        // min_area & max_area errors + missing egress warning.
        let src_area = r#"
pack("plan")
units("m")
small = room("Small", w=2.0, h=2.0, min_area=6.0)
big = room("Big", w=4.0, h=4.0, max_area=12.0) | east_of(small, flush=true) | align_top(small)
"#;
        let out_area =
            compile_source(src_area, &fonts, CompileConfig::default()).expect("area compiles");
        assert_eq!(out_area.exit_code(), ExitCode::StrictLintFailure);
        for target in ["small", "big"] {
            assert!(
                out_area.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::EvidenceCompleteness
                        && d.severity == Severity::Error
                        && d.target.as_deref() == Some(target)
                }),
                "expected EvidenceCompleteness area error on `{target}`, got {:?}",
                out_area.report.errors
            );
        }
        assert!(
            out_area.report.warnings.iter().any(|d| {
                d.code == DiagnosticCode::EvidenceCompleteness
                    && d.severity == Severity::Warning
                    && d.message.contains("egress=true")
            }),
            "expected missing egress=true warning, got {:?}",
            out_area.report.warnings
        );

        // target_area drift: > 10% warns, <= 10% (exact 10%) clean.
        let src_drift = r#"
pack("plan")
units("m")
ok_rm = room("Exact10", w=2.2, h=5.0, target_area=10.0)
warn_rm = room("Drift15", w=2.3, h=5.0, target_area=10.0) | east_of(ok_rm, flush=true) | align_top(ok_rm)
door(on=ok_rm, side="west", at=1.0, width=0.90, swing="out", egress=true)
door(between=[ok_rm, warn_rm], at=1.0, width=0.90, swing="in")
"#;
        let out_drift =
            compile_source(src_drift, &fonts, CompileConfig::default()).expect("drift compiles");
        assert!(
            out_drift.report.ok,
            "target_area drift is a warning, not an error: {:?}",
            out_drift.report.errors
        );
        assert!(
            out_drift.report.warnings.iter().any(|d| {
                d.code == DiagnosticCode::EvidenceCompleteness
                    && d.severity == Severity::Warning
                    && d.target.as_deref() == Some("warn_rm")
            }),
            "expected target_area drift warning on warn_rm, got {:?}",
            out_drift.report.warnings
        );
        assert!(
            !out_drift
                .report
                .warnings
                .iter()
                .any(|d| d.target.as_deref() == Some("ok_rm")),
            "exact 10% drift on ok_rm must stay clean: {:?}",
            out_drift.report.warnings
        );
    }

    #[test]
    fn child_fixture_outside_parent_room_emits_clipping_and_overconstrained_returns_mus() {
        let fonts = test_fonts();

        let src_clip = r#"
pack("plan")
units("m")
lab = room("Lab", w=3.0, h=3.0) {
    oversized = fixture("Bench", x=2.5, y=1.0, w=1.2, h=0.8)
}
door(on=lab, side="west", at=1.0, width=0.90, swing="out", egress=true)
"#;
        let out_clip = compile_source(src_clip, &fonts, CompileConfig::default())
            .expect("compiles with child clipping");
        assert_eq!(out_clip.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_clip.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clipping
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("oversized")
            }),
            "expected Clipping error for oversized child fixture, got {:?}",
            out_clip.report.errors
        );

        let src_unsat = r#"
pack("plan")
units("m")
a = room("A", w=3.0, h=3.0)
b = room("B", w=3.0, h=3.0) | east_of(a, gap=1.0) | west_of(a, gap=1.0)
"#;
        let out_unsat = compile_source(src_unsat, &fonts, CompileConfig::default())
            .expect("overconstrained returns CompileOutput");
        assert!(out_unsat.scene.is_none());
        assert_eq!(out_unsat.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_unsat
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overconstrained && d.severity == Severity::Error),
            "expected OVERCONSTRAINED error, got {:?}",
            out_unsat.report.errors
        );
    }

    #[test]
    fn wall_swing_collision_vs_flush_hinge_wall_none_swing_explicit_xy_and_canvas_clipping() {
        let fonts = test_fonts();

        // 1. Standalone Wall obstructing door swing emits Collision; swing="none" bypasses;
        //    Wall resting flush along hinge line does NOT false-positive.
        let src_wall_hit = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.4, h=4.0)
lab = room("Lab", w=4.0, h=4.0) | east_of(hall, flush=true) | align_top(hall) {
    partition = wall("Part", x=0.3, y=1.3, w=0.2, h=1.0)
}
door(on=hall, side="west", at=1.0, width=0.90, swing="out", egress=true)
d_hit = door(between=[hall, lab], at=1.0, width=0.90, swing="in")
"#;
        let out_wall_hit = compile_source(src_wall_hit, &fonts, CompileConfig::default())
            .expect("compiles with wall swing collision");
        assert!(
            out_wall_hit.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Collision
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("d_hit <-> partition")
            }),
            "expected Collision d_hit <-> partition, got {:?}",
            out_wall_hit.report.errors
        );

        let src_none_and_flush = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.4, h=4.0)
lab = room("Lab", w=4.0, h=4.0) | east_of(hall, flush=true) | align_top(hall) {
    hinge_wall = wall("", x=0.0, y=0.0, w=0.2, h=1.0)
}
door(on=hall, side="west", at=1.0, width=0.90, swing="out_right", egress=true)
door(between=[hall, lab], at=1.0, width=0.90, swing="in_right")
door(on=lab, side="east", at=1.0, width=0.90, swing="none")
"#;
        let out_none = compile_source(src_none_and_flush, &fonts, CompileConfig::default())
            .expect("flush hinge wall and swing=none/in_right/out_right compile");
        assert!(
            out_none.report.is_clean(),
            "flush hinge wall and swing=none/in_right/out_right must be clean: errors={:?} warnings={:?}",
            out_none.report.errors,
            out_none.report.warnings
        );

        // 2. Explicit x/y top-level rooms with explicit point dim(from=..., to=...) and
        //    mismatched side= on between=[a, b].
        let src_xy = r#"
pack("plan")
units("m")
r1 = room("A", x=0.0, y=0.0, w=3.0, h=3.0)
r2 = room("B", x=3.0, y=0.0, w=3.0, h=3.0)
door(on=r1, side="west", at=1.0, width=0.90, swing="out", egress=true)
door(between=[r1, r2], at=1.0, width=0.90, swing="in")
dim(from=[0.0, 0.0], to=[6.0, 0.0], offset=-0.4)
"#;
        let out_xy = compile_source(src_xy, &fonts, CompileConfig::default())
            .expect("explicit x/y plan compiles");
        assert!(
            out_xy.report.is_clean(),
            "explicit x/y plan must be clean: errors={:?} warnings={:?}",
            out_xy.report.errors,
            out_xy.report.warnings
        );

        let src_bad_side = r#"
pack("plan")
units("m")
r1 = room("A", w=3.0, h=3.0)
r2 = room("B", w=3.0, h=3.0) | east_of(r1, flush=true) | align_top(r1)
door(on=r1, side="west", at=1.0, width=0.90, swing="out", egress=true)
bad_side = door(between=[r1, r2], side="north", at=1.0, width=0.90, swing="in")
"#;
        let out_bad_side = compile_source(src_bad_side, &fonts, CompileConfig::default())
            .expect("bad side compiles");
        assert!(
            out_bad_side.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("bad_side")
            }),
            "expected Unconnected for bad_side, got {:?}",
            out_bad_side.report.errors
        );

        // 3. Explicit tiny canvas preserves explicit bounds and emits CLIPPING.
        let src_tiny_canvas = r#"
pack("plan")
units("m")
canvas(w=2.0, h=2.0)
lab = room("Lab", w=4.0, h=3.0)
door(on=lab, side="west", at=1.0, width=0.90, swing="out", egress=true)
"#;
        let out_tiny = compile_source(src_tiny_canvas, &fonts, CompileConfig::default())
            .expect("tiny canvas compiles with clipping");
        assert_eq!(out_tiny.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_tiny.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clipping
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("lab")
            }),
            "expected Clipping on explicit tiny canvas, got {:?}",
            out_tiny.report.errors
        );
    }

    #[test]
    fn c1_f3_swept_segment_per_room_bfs_blocks_long_and_multiroom_walls_and_fails_closed() {
        let fonts = test_fonts();

        // 1. C1 repro: 150 m room with 0.1 m full-height wall blocks egress to b.
        let src_150m = r#"
pack("plan")
units("m")
a = room("A", w=150, h=4) {
    w = wall("", x=2.95, y=0, w=0.1, h=4)
}
b = room("B", w=3, h=4) | east_of(a, flush=true) | align_top(a)
door(on=a, side="west", at=1.5, width=0.9, egress=true, swing="none")
door(between=[a, b], at=1.5, width=0.9, swing="none")
"#;
        let out_150 = compile_source(src_150m, &fonts, CompileConfig::default())
            .expect("150 m wall compiles");
        assert_eq!(out_150.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_150.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clearance
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("b")
            }),
            "expected Clearance on b in 150 m room, got {:?}",
            out_150.report.errors
        );

        // 2. Unblocked control on 150 m room passes cleanly.
        let src_150m_ok = r#"
pack("plan")
units("m")
a = room("A", w=150, h=4)
b = room("B", w=3, h=4) | east_of(a, flush=true) | align_top(a)
door(on=a, side="west", at=1.5, width=0.9, egress=true, swing="none")
door(between=[a, b], at=1.5, width=0.9, swing="none")
"#;
        let out_150_ok = compile_source(src_150m_ok, &fonts, CompileConfig::default())
            .expect("unblocked 150 m compiles");
        assert!(
            out_150_ok.report.is_clean(),
            "unblocked 150 m room must be clean: {:?}",
            out_150_ok.report
        );

        // 3. F3 repro: 20 m room + ten 50x50 m filler rooms, full 20-position wall sweep -> 20/20 CLEARANCE on s.
        let mut fillers = String::new();
        for k in 0..10 {
            let fx = k * 60;
            fillers.push_str(&format!(
                "f{k} = room(\"F{k}\", w=50, h=50, x={fx}, y=100)\n\
                 door(on=f{k}, side=\"west\", at=1.0, width=0.9, egress=true, swing=\"none\")\n"
            ));
        }
        for step in 0..20 {
            let wx = 12.0 + (step as f64) * 0.05;
            let src = format!(
                r#"
pack("plan")
units("m")
r = room("R", w=20, h=6, x=0, y=0) {{
    blk = wall("", x={wx:.2}, y=0, w=0.05, h=6)
}}
s = room("S", w=3, h=6) | east_of(r, flush=true) | align_top(r)
door(on=r, side="west", at=2.5, width=0.9, egress=true, swing="none")
door(between=[r, s], at=2.5, width=0.9, swing="none")
{fillers}
"#
            );
            let out = compile_source(&src, &fonts, CompileConfig::default())
                .expect("20-pos sweep compiles");
            assert_eq!(
                out.exit_code(),
                ExitCode::StrictLintFailure,
                "position x={wx:.2} must fail"
            );
            assert!(
                out.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::Clearance
                        && d.severity == Severity::Error
                        && d.target.as_deref() == Some("s")
                }),
                "position x={wx:.2} expected Clearance on s, got {:?}",
                out.report.errors
            );
            // Filler rooms themselves must NOT fail budget or reachability.
            assert!(
                !out.report
                    .errors
                    .iter()
                    .any(|d| d.target.as_deref().is_some_and(|t| t.starts_with('f'))),
                "50x50 filler rooms should certify cleanly at <=0.25m, got {:?}",
                out.report.errors
            );
        }

        // 4. 0.78 m pass vs 0.74 m block pinch boundary.
        let src_pinch_ok = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.4, h=5.0) {
    obs = fixture("Cart", x=0.78, y=2.0, w=0.62, h=0.80)
}
back = room("Back", w=3.0, h=3.0) | east_of(hall, flush=true) | align_top(hall)
door(on=hall, side="south", at=0.25, width=0.90, swing="out", egress=true)
door(between=[hall, back], at=0.4, width=0.90, swing="in")
"#;
        let out_pinch_ok = compile_source(src_pinch_ok, &fonts, CompileConfig::default())
            .expect("0.78 m pinch compiles");
        assert!(
            out_pinch_ok.report.is_clean(),
            "0.78 m clear passage must pass: {:?}",
            out_pinch_ok.report
        );

        let src_pinch_block = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.4, h=5.0) {
    obs = fixture("Cart", x=0.74, y=2.0, w=0.66, h=0.80)
}
back = room("Back", w=3.0, h=3.0) | east_of(hall, flush=true) | align_top(hall)
door(on=hall, side="south", at=0.25, width=0.90, swing="out", egress=true)
door(between=[hall, back], at=0.4, width=0.90, swing="in")
"#;
        let out_pinch_block = compile_source(src_pinch_block, &fonts, CompileConfig::default())
            .expect("0.74 m pinch compiles");
        assert!(
            out_pinch_block.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clearance
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("back")
            }),
            "0.74 m passage must block with Clearance on back: {:?}",
            out_pinch_block.report.errors
        );

        // 5. Budget-exceeded room (100x100 m -> 160,000 cells at 0.25 m > 50,000) fails closed.
        let src_huge = r#"
pack("plan")
units("m")
warehouse = room("Warehouse", w=100, h=100)
door(on=warehouse, side="west", at=1.0, width=0.9, egress=true, swing="none")
"#;
        let out_huge = compile_source(src_huge, &fonts, CompileConfig::default())
            .expect("huge room compiles fail-closed");
        assert_eq!(out_huge.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_huge.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clearance
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("warehouse")
                    && d.message.contains("egress BFS resolution budget exceeded")
            }),
            "expected fail-closed budget error on warehouse, got {:?}",
            out_huge.report.errors
        );
    }

    #[test]
    fn c2_shared_interval_portal_crossing_is_monotonic_and_supports_multilane_wide_doors() {
        let fonts = test_fonts();

        // 1. C2 repro WITHOUT fixture f -> CLEARANCE on c.
        let src_no_f = r#"
pack("plan")
units("m")
a = room("A", w=4, h=4) { w = wall("", x=0, y=1.9, w=3.9, h=0.2) }
b = room("B", w=4, h=4) | east_of(a, flush=true) | align_top(a) {
    z = wall("", x=0.1, y=1.9, w=3.9, h=0.2)
}
c = room("C", w=3, h=4) | east_of(b, flush=true) | align_top(b)
door(on=a, side="west", at=0.45, width=0.9, egress=true, swing="none")
door(between=[a, b], at=0.6, width=2.8, swing="none")
door(between=[b, c], at=2.5, width=0.9, swing="none")
"#;
        let out_no_f =
            compile_source(src_no_f, &fonts, CompileConfig::default()).expect("no_f compiles");
        assert!(
            out_no_f.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clearance && d.target.as_deref() == Some("c")
            }),
            "expected Clearance on c without f, got {:?}",
            out_no_f.report.errors
        );

        // 2. C2 repro WITH fixture f added -> MUST STILL fail CLEARANCE on c (monotonicity!).
        let src_with_f = r#"
pack("plan")
units("m")
a = room("A", w=4, h=4) { w = wall("", x=0, y=1.9, w=3.9, h=0.2) }
b = room("B", w=4, h=4) | east_of(a, flush=true) | align_top(a) {
    z = wall("", x=0.1, y=1.9, w=3.9, h=0.2)
    f = fixture("F", x=0.5, y=0.2, w=1, h=1.3)
}
c = room("C", w=3, h=4) | east_of(b, flush=true) | align_top(b)
door(on=a, side="west", at=0.45, width=0.9, egress=true, swing="none")
door(between=[a, b], at=0.6, width=2.8, swing="none")
door(between=[b, c], at=2.5, width=0.9, swing="none")
"#;
        let out_with_f =
            compile_source(src_with_f, &fonts, CompileConfig::default()).expect("with_f compiles");
        assert_eq!(out_with_f.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_with_f.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Clearance && d.target.as_deref() == Some("c")
            }),
            "adding fixture f must remain Clearance on c (monotonicity), got {:?}",
            out_with_f.report.errors
        );

        // 3. C2 converse: west door at at=2.45 uses the lower opening of the wide portal -> clean!
        let src_lower = r#"
pack("plan")
units("m")
a = room("A", w=4, h=4) { w = wall("", x=0, y=1.9, w=3.9, h=0.2) }
b = room("B", w=4, h=4) | east_of(a, flush=true) | align_top(a)
door(on=a, side="west", at=2.45, width=0.9, egress=true, swing="none")
door(between=[a, b], at=0.6, width=2.8, swing="none")
"#;
        let out_lower =
            compile_source(src_lower, &fonts, CompileConfig::default()).expect("lower compiles");
        assert!(
            out_lower.report.is_clean(),
            "west door at=2.45 should use lower opening cleanly, got {:?}",
            out_lower.report
        );

        // 4. Wide doorway multi-lane: center column splits 3.6 m portal into two 1.6 m lanes;
        //    blocking the top lane still lets egress pass cleanly through the bottom lane.
        let src_multilane = r#"
pack("plan")
units("m")
a = room("A", w=4, h=5) {
    col = fixture("Pillar", x=3.2, y=2.3, w=0.4, h=0.4)
    top_blk = fixture("Desk", x=3.2, y=0.6, w=0.6, h=1.2)
}
b = room("B", w=4, h=5) | east_of(a, flush=true) | align_top(a)
door(on=a, side="west", at=0.5, width=0.9, egress=true, swing="none")
door(between=[a, b], at=0.7, width=3.6, swing="none")
"#;
        let out_multi = compile_source(src_multilane, &fonts, CompileConfig::default())
            .expect("multilane compiles");
        assert!(
            out_multi.report.is_clean(),
            "wide doorway with clear bottom lane must pass, got {:?}",
            out_multi.report
        );
    }

    #[test]
    fn c3_unified_solver_honors_pins_inside_padding_and_cross_parent_constraints() {
        let fonts = test_fonts();

        // 1. Contradictory pins + east_of(a, flush=true) -> OVERCONSTRAINED (scene=None, exit 3).
        let src_conflict = r#"
pack("plan")
units("m")
canvas(w=15, h=8)
a = room("A", x=1, y=1, w=3, h=3)
b = room("B", x=9, y=3, w=3, h=3) | east_of(a, flush=true)
door(between=[a, b])
door(on=a, side="west", egress=true)
"#;
        let out_conflict = compile_source(src_conflict, &fonts, CompileConfig::default())
            .expect("conflict returns CompileOutput");
        assert!(out_conflict.scene.is_none(), "conflict must yield no scene");
        assert_eq!(out_conflict.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_conflict
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overconstrained),
            "expected OVERCONSTRAINED, got {:?}",
            out_conflict.report.errors
        );

        // 2. Consistent independent pins with align_y(a) -> exact authored coordinates.
        let src_pins = r#"
pack("plan")
units("m")
canvas(w=15, h=8)
a = room("A", x=1, y=1, w=3, h=3)
b = room("B", x=9, y=1, w=3, h=3) | align_y(a)
door(on=a, side="west", at=1.0, width=0.9, egress=true, swing="none")
door(on=b, side="east", at=1.0, width=0.9, egress=true, swing="none")
"#;
        let out_pins =
            compile_source(src_pins, &fonts, CompileConfig::default()).expect("pins compile");
        assert!(
            out_pins.report.is_clean(),
            "consistent independent pins must be clean: {:?}",
            out_pins.report
        );
        let scene_pins = out_pins.scene.expect("scene present");
        let b_node = scene_pins.nodes.iter().find(|n| n.id == "b").expect("b");
        assert!((b_node.rect.x0 / scene_pins.unit_scale - 9.0).abs() < 1e-6);
        assert!((b_node.rect.y0 / scene_pins.unit_scale - 1.0).abs() < 1e-6);
        assert!((b_node.rect.x1 / scene_pins.unit_scale - 12.0).abs() < 1e-6);
        assert!((b_node.rect.y1 / scene_pins.unit_scale - 4.0).abs() < 1e-6);

        // 3. inside(a, pad=1.4) on 1x1 fixture inside 3x3 room -> OVERCONSTRAINED.
        let src_pad_fail = r#"
pack("plan")
units("m")
a = room("A", w=3, h=3)
f = fixture("F", x=1, y=1, w=1, h=1) | inside(a, pad=1.4)
door(on=a, side="west", at=1.0, width=0.9, egress=true, swing="none")
"#;
        let out_pad_fail = compile_source(src_pad_fail, &fonts, CompileConfig::default())
            .expect("inside pad fail returns CompileOutput");
        assert!(out_pad_fail.scene.is_none());
        assert_eq!(out_pad_fail.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_pad_fail
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overconstrained),
            "expected OVERCONSTRAINED for inside(a, pad=1.4), got {:?}",
            out_pad_fail.report.errors
        );

        // Satisfiable inside(a, pad=0.5) honors padding cleanly.
        let src_pad_ok = r#"
pack("plan")
units("m")
a = room("A", w=3, h=3)
f = fixture("F", w=1, h=1) | inside(a, pad=0.5)
door(on=a, side="east", at=1.0, width=0.9, egress=true, swing="none")
"#;
        let out_pad_ok =
            compile_source(src_pad_ok, &fonts, CompileConfig::default()).expect("pad ok compiles");
        assert!(
            out_pad_ok.report.is_clean(),
            "satisfiable inside(a, pad=0.5) must be clean: {:?}",
            out_pad_ok.report
        );
        let scene_pad = out_pad_ok.scene.expect("scene present");
        let a_n = scene_pad.nodes.iter().find(|n| n.id == "a").expect("a");
        let f_n = scene_pad.nodes.iter().find(|n| n.id == "f").expect("f");
        assert!(f_n.rect.x0 - a_n.rect.x0 >= 0.5 * scene_pad.unit_scale - 1e-3);
        assert!(a_n.rect.x1 - f_n.rect.x1 >= 0.5 * scene_pad.unit_scale - 1e-3);

        // 4. Cross-parent constraint: fixture g in east room with west_of(f) targeting f in west room
        //    is solved in the unified system (placed west of f -> triggers CLIPPING outside east room).
        let src_cross = r#"
pack("plan")
units("m")
w_rm = room("West", w=4, h=4) {
    f = fixture("F", x=1.5, y=1.5, w=1.0, h=1.0)
}
e_rm = room("East", w=4, h=4) | east_of(w_rm, flush=true) | align_top(w_rm) {
    g = fixture("G", w=0.8, h=0.8) | west_of(f)
}
door(on=w_rm, side="west", at=1.5, width=0.9, egress=true, swing="none")
door(between=[w_rm, e_rm], at=1.5, width=0.9, swing="none")
"#;
        let out_cross = compile_source(src_cross, &fonts, CompileConfig::default())
            .expect("cross-parent compiles");
        let scene_cross = out_cross.scene.as_ref().expect("scene present");
        let f_sn = scene_cross.nodes.iter().find(|n| n.id == "f").expect("f");
        let g_sn = scene_cross.nodes.iter().find(|n| n.id == "g").expect("g");
        assert!(
            g_sn.rect.x1 <= f_sn.rect.x0 + 1e-3,
            "cross-parent west_of(f) must place g west of f: g={:?} f={:?}",
            g_sn.rect,
            f_sn.rect
        );
        assert!(
            out_cross
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("g")),
            "g placed outside e_rm must emit Clipping, got {:?}",
            out_cross.report.errors
        );
    }

    #[test]
    fn c4_f1_f2_exterior_only_egress_and_shared_wall_on_rejection() {
        let fonts = test_fonts();

        // 1. F1 / C4: between=[b, c], egress=true rejected at sema (CompileError::Sema).
        let src_between_egress = r#"
pack("plan")
units("m")
a = room("A", w=3, h=3)
b = room("B", w=3, h=3, x=20, y=0)
c = room("C", w=3, h=3) | east_of(b, flush=true) | align_top(b)
door(on=a, side="west", at=1.0, width=0.9, egress=true)
door(between=[b, c], side="east", at=1.0, width=0.9, egress=true)
"#;
        let err = compile_source(src_between_egress, &fonts, CompileConfig::default())
            .expect_err("between egress=true must fail sema");
        assert!(
            err.to_string()
                .contains("egress=true requires an exterior door"),
            "unexpected error: {err}"
        );

        // 2. F2 / C4: door(on=b, side="east", egress=true) opening into shared wall with a -> UNCONNECTED + no egress bypass.
        let src_shared_on = r#"
pack("plan")
units("m")
a = room("A", w=4, h=3) {
    cab = fixture("Cabinet", x=0.4, y=0.0, w=0.6, h=3.0)
}
b = room("B", w=4, h=3) | west_of(a, flush=true) | align_top(a)
door(on=a, side="east", at=1.0, width=0.9, swing="out", egress=true)
d_bypass = door(on=b, side="east", at=0.8, width=0.9, swing="sliding", egress=true)
"#;
        let out_shared = compile_source(src_shared_on, &fonts, CompileConfig::default())
            .expect("shared on compiles");
        assert_eq!(out_shared.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_shared.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected
                    && d.target.as_deref() == Some("d_bypass")
                    && d.message.contains("opens into a")
            }),
            "expected UNCONNECTED on d_bypass opening into a, got {:?}",
            out_shared.report.errors
        );
        // Room b must also NOT be certified reachable via the rejected door.
        assert!(
            out_shared.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Unconnected && d.target.as_deref() == Some("b")
            }),
            "expected room b unconnected when bypass door rejected, got {:?}",
            out_shared.report.errors
        );

        // 3. Partial shared wall: door(on=a, side="east") strictly OUTSIDE shared interval with b -> clean!
        let src_partial = r#"
pack("plan")
units("m")
a = room("A", w=4, h=6)
b = room("B", w=3, h=3) | east_of(a, flush=true) | align_top(a)
door(between=[a, b], at=1.0, width=0.9, swing="in")
door(on=a, side="east", at=4.2, width=0.9, swing="out", egress=true)
"#;
        let out_partial = compile_source(src_partial, &fonts, CompileConfig::default())
            .expect("partial shared wall compiles");
        assert!(
            out_partial.report.is_clean(),
            "door on partial shared wall outside overlap must be clean, got {:?}",
            out_partial.report
        );

        // 4. True exterior door on b -> clean!
        let src_ext_ok = r#"
pack("plan")
units("m")
a = room("A", w=4, h=3)
b = room("B", w=4, h=3) | west_of(a, flush=true) | align_top(a)
door(on=b, side="west", at=1.0, width=0.9, swing="out", egress=true)
door(between=[b, a], at=1.0, width=0.9, swing="in")
"#;
        let out_ext_ok = compile_source(src_ext_ok, &fonts, CompileConfig::default())
            .expect("true exterior compiles");
        assert!(
            out_ext_ok.report.is_clean(),
            "true exterior door must be clean: {:?}",
            out_ext_ok.report
        );
    }

    #[test]
    fn c5_f4_analytical_quarter_disk_overlap_and_swing_containment() {
        let fonts = test_fonts();

        // 1. C5 repro: thin opposing swing intersection at at=1.862 -> COLLISION.
        let src_c5 = r#"
pack("plan")
units("m")
a = room("A", w=1.2, h=4)
d1 = door(on=a, side="west", at=1, width=0.9, egress=true)
d2 = door(on=a, side="east", at=1.862, width=1)
"#;
        let out_c5 = compile_source(src_c5, &fonts, CompileConfig::default()).expect("C5 compiles");
        assert_eq!(out_c5.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_c5.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Collision && d.target.as_deref() == Some("d1 <-> d2")
            }),
            "expected analytical swing Collision d1 <-> d2 for C5 repro, got {:?}",
            out_c5.report.errors
        );

        // 2. Tangency (just touching at boundary), sliding, and none -> clean.
        //    d1 radius=0.9 at (0,1), d2 radius=1.0 at (1.2, 2.5):
        //    dist = hypot(1.2, 1.5) = 1.9209 > 0.9 + 1.0 = 1.90 -> clean.
        //    Exact tangency: hypot(1.2, dy) = 1.9 => dy = sqrt(1.9^2 - 1.2^2) = sqrt(2.17) = 1.473092.
        let src_tangent = r#"
pack("plan")
units("m")
a = room("A", w=1.2, h=4)
door(on=a, side="west", at=1.0, width=0.9, egress=true)
door(on=a, side="east", at=2.473092, width=1.0)
"#;
        let out_tangent = compile_source(src_tangent, &fonts, CompileConfig::default())
            .expect("tangency compiles");
        assert!(
            !out_tangent
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Collision),
            "exact tangency must not emit Collision: {:?}",
            out_tangent.report.errors
        );

        let src_sliding = r#"
pack("plan")
units("m")
a = room("A", w=1.2, h=4)
door(on=a, side="west", at=1, width=0.9, swing="sliding", egress=true)
door(on=a, side="east", at=1.862, width=1, swing="none")
"#;
        let out_sliding = compile_source(src_sliding, &fonts, CompileConfig::default())
            .expect("sliding/none compiles");
        assert!(
            out_sliding.report.is_clean(),
            "sliding and none must be clean: {:?}",
            out_sliding.report
        );

        // 3. F4 repro: 1.5 m door swinging out into 0.95 m hall -> COLLISION (d_big <-> hall).
        let src_f4_fail = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=0.95, h=5.0)
lab = room("Lab", w=4.0, h=5.0) | east_of(hall, flush=true) | align_top(hall)
door(on=hall, side="south", at=0.05, width=0.85, swing="out", egress=true)
d_big = door(between=[hall, lab], at=1.0, width=1.5, swing="out")
"#;
        let out_f4_fail = compile_source(src_f4_fail, &fonts, CompileConfig::default())
            .expect("F4 fail compiles");
        assert_eq!(out_f4_fail.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_f4_fail.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Collision && d.target.as_deref() == Some("d_big <-> hall")
            }),
            "expected swing containment Collision d_big <-> hall, got {:?}",
            out_f4_fail.report.errors
        );

        // 4. F4 positive control: 0.90 m leaf swinging into 1.4 m hall -> clean.
        let src_f4_ok = r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.4, h=5.0)
lab = room("Lab", w=4.0, h=5.0) | east_of(hall, flush=true) | align_top(hall)
door(on=hall, side="south", at=0.25, width=0.90, swing="out", egress=true)
door(between=[hall, lab], at=1.0, width=0.90, swing="out")
"#;
        let out_f4_ok =
            compile_source(src_f4_ok, &fonts, CompileConfig::default()).expect("F4 ok compiles");
        assert!(
            out_f4_ok.report.is_clean(),
            "0.90 m door into 1.4 m hall must be clean: {:?}",
            out_f4_ok.report
        );
    }

    #[test]
    fn c6_strict_wall_port_validation_on_door_and_window() {
        let fonts = test_fonts();

        let src_bad = r#"
pack("plan")
units("m")
a = room("A", w=4, h=3)
door(on=a, side="north", at=1.0, width=0.9, swing="out", egress=true)
d_nope = door(on=a.nope, side="east", at=1.0, width=0.9, swing="out")
d_conflict = door(on=a.west, side="east", at=1.0, width=0.9, swing="out")
w_nope = window(on=a.nope, side="south", at=1.0, width=1.0)
w_conflict = window(on=a.west, side="south", at=1.0, width=1.0)
"#;
        let out_bad =
            compile_source(src_bad, &fonts, CompileConfig::default()).expect("C6 bad compiles");
        assert_eq!(out_bad.exit_code(), ExitCode::StrictLintFailure);
        for target in ["d_nope", "d_conflict", "w_nope", "w_conflict"] {
            assert!(
                out_bad.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::Unconnected && d.target.as_deref() == Some(target)
                }),
                "expected UNCONNECTED for `{target}`, got {:?}",
                out_bad.report.errors
            );
        }

        // Matching wall aliases (west_wall + side="west", north_wall alone) pass cleanly.
        let src_good = r#"
pack("plan")
units("m")
a = room("A", w=4, h=3)
door(on=a.west_wall, side="west", at=1.0, width=0.9, swing="out", egress=true)
window(on=a.north_wall, at=1.0, width=1.2)
"#;
        let out_good =
            compile_source(src_good, &fonts, CompileConfig::default()).expect("C6 good compiles");
        assert!(
            out_good.report.is_clean(),
            "matching wall aliases must be clean: {:?}",
            out_good.report
        );
    }

    #[test]
    fn c19_f13_fixture_clearance_and_declared_unit_diagnostics() {
        let fonts = test_fonts();

        // 1. C19 repro: fixture(clearance=2) in 3x3 room has only 1 m clearance -> CLEARANCE.
        let src_clr_fail = r#"
pack("plan")
units("m")
a = room("A", w=3, h=3) {
    f = fixture("F", x=1, y=1, w=1, h=1, clearance=2)
}
door(on=a, side="west", at=1.0, width=0.9, egress=true, swing="none")
"#;
        let out_clr_fail = compile_source(src_clr_fail, &fonts, CompileConfig::default())
            .expect("clearance fail compiles");
        assert_eq!(out_clr_fail.exit_code(), ExitCode::StrictLintFailure);
        let clr_diag = out_clr_fail
            .report
            .errors
            .iter()
            .find(|d| d.code == DiagnosticCode::Clearance && d.target.as_deref() == Some("f"))
            .expect("expected Clearance on fixture f");
        assert!((clr_diag.measured.expect("measured") - 1.0).abs() < 1e-6);
        assert!((clr_diag.limit.expect("limit") - 2.0).abs() < 1e-6);

        // 2. fixture(clearance=1.0) and clearance=0 in same room -> clean.
        let src_clr_ok = r#"
pack("plan")
units("m")
a = room("A", w=3, h=3) {
    f = fixture("F", x=1, y=1, w=1, h=1, clearance=1.0)
}
door(on=a, side="west", at=1.0, width=0.9, egress=true, swing="none")
"#;
        let out_clr_ok = compile_source(src_clr_ok, &fonts, CompileConfig::default())
            .expect("clearance ok compiles");
        assert!(
            out_clr_ok.report.is_clean(),
            "fixture with exact 1.0 m clearance must be clean: {:?}",
            out_clr_ok.report
        );

        let src_clr_zero = r#"
pack("plan")
units("m")
a = room("A", w=3, h=3) {
    f = fixture("F", x=1, y=1, w=1, h=1, clearance=0)
}
door(on=a, side="west", at=1.0, width=0.9, egress=true, swing="none")
"#;
        let out_clr_zero = compile_source(src_clr_zero, &fonts, CompileConfig::default())
            .expect("clearance=0 compiles");
        assert!(
            out_clr_zero.report.is_clean(),
            "fixture with clearance=0 must be clean: {:?}",
            out_clr_zero.report
        );

        // 3. F13: mm corridor 850 mm -> CLEARANCE reports measured=850, limit=910 in mm.
        let src_mm = r#"
pack("plan")
units("mm")
h = corridor("Hall", w=850, h=3000)
door(on=h, side="south", at=20, width=810, swing="out", egress=true)
"#;
        let out_mm =
            compile_source(src_mm, &fonts, CompileConfig::default()).expect("mm corridor compiles");
        assert_eq!(out_mm.exit_code(), ExitCode::StrictLintFailure);
        let mm_diag = out_mm
            .report
            .errors
            .iter()
            .find(|d| d.code == DiagnosticCode::Clearance && d.target.as_deref() == Some("h"))
            .expect("expected Clearance on corridor h");
        assert!(
            (mm_diag.measured.expect("measured") - 850.0).abs() < 1e-6,
            "expected measured=850 in mm, got {:?}",
            mm_diag
        );
        assert!(
            (mm_diag.limit.expect("limit") - 910.0).abs() < 1e-6,
            "expected limit=910 in mm, got {:?}",
            mm_diag
        );
        assert!(
            mm_diag.message.contains("850.0 mm") && mm_diag.message.contains("910.0 mm"),
            "message must be in mm: {}",
            mm_diag.message
        );

        // 4. F13: Universal CLIPPING on a 5x5 m plan reports overflow in meters (~2.3 m), NOT px (184).
        let src_clip_m = r#"
pack("plan")
units("m")
canvas(w=5, h=5)
r = room("R", x=4, y=1, w=3, h=3)
door(on=r, side="west", at=1.0, width=0.9, egress=true, swing="none")
"#;
        let out_clip_m =
            compile_source(src_clip_m, &fonts, CompileConfig::default()).expect("clip m compiles");
        assert_eq!(out_clip_m.exit_code(), ExitCode::StrictLintFailure);
        let clip_m = out_clip_m
            .report
            .errors
            .iter()
            .find(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("r"))
            .expect("expected Clipping on room r");
        let meas_m = clip_m.measured.expect("measured");
        assert!(
            (meas_m - 2.3).abs() < 0.25,
            "expected ~2.3 m overflow, got {meas_m} ({})",
            clip_m.message
        );
        assert!(
            clip_m.message.contains(" m ") && !clip_m.message.contains(" units "),
            "expected `m` unit label in message: {}",
            clip_m.message
        );
    }

    #[test]
    fn c2_analytical_free_interval_stations_pass_narrow_078m_slot_and_reject_074m_across_offsets() {
        let fonts = test_fonts();

        // Sweep door `at` across 0.58..0.62:
        // - 0.78 m slot (y in [1.1, 1.88], center window [1.48, 1.50] at r=0.38) MUST pass for ALL offsets.
        // - 0.74 m slot (y in [1.1, 1.84], no valid center at r=0.38) MUST fail CLEARANCE for ALL offsets.
        for at in [0.58_f64, 0.59, 0.60, 0.61, 0.62] {
            let src_pass = format!(
                r#"
pack("plan")
units("m")
a = room("A", w=4, h=4) {{
  t = wall("", x=3.5, y=0, w=0.5, h=1.1)
  btm = wall("", x=3.5, y=1.88, w=0.5, h=2.12)
}}
b = room("B", w=4, h=4) | east_of(a, flush=true) | align_top(a)
door(on=a, side="west", egress=true, swing="none")
door(between=[a, b], at={at:.2}, width=2.8, swing="none")
"#
            );
            let out_pass =
                compile_source(&src_pass, &fonts, CompileConfig::default()).expect("compile 0.78");
            assert!(
                out_pass.report.is_clean(),
                "0.78 m slot at={at:.2} must pass cleanly, got {:?}",
                out_pass.report
            );

            let src_fail = format!(
                r#"
pack("plan")
units("m")
a = room("A", w=4, h=4) {{
  t = wall("", x=3.5, y=0, w=0.5, h=1.1)
  btm = wall("", x=3.5, y=1.84, w=0.5, h=2.16)
}}
b = room("B", w=4, h=4) | east_of(a, flush=true) | align_top(a)
door(on=a, side="west", egress=true, swing="none")
door(between=[a, b], at={at:.2}, width=2.8, swing="none")
"#
            );
            let out_fail =
                compile_source(&src_fail, &fonts, CompileConfig::default()).expect("compile 0.74");
            assert_eq!(
                out_fail.exit_code(),
                ExitCode::StrictLintFailure,
                "0.74 m slot at={at:.2} must fail"
            );
            assert!(
                out_fail.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::Clearance && d.target.as_deref() == Some("b")
                }),
                "0.74 m slot at={at:.2} must emit CLEARANCE on b, got {:?}",
                out_fail.report.errors
            );
        }

        // Off-grid 0.81 m doorway (minimum ADA door width) remains cleanly reachable.
        let src_offgrid = r#"
pack("plan")
units("m")
a = room("A", w=4, h=4)
b = room("B", w=4, h=4) | east_of(a, flush=true) | align_top(a)
door(on=a, side="west", at=1.13, width=0.81, egress=true, swing="none")
door(between=[a, b], at=1.17, width=0.81, swing="none")
"#;
        let out_offgrid =
            compile_source(src_offgrid, &fonts, CompileConfig::default()).expect("compile 0.81");
        assert!(
            out_offgrid.report.is_clean(),
            "off-grid 0.81 m door must pass cleanly: {:?}",
            out_offgrid.report
        );
    }
}
