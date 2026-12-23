//! `figure` pack compiler: glyph measurement, layout solving, port resolution,
//! orthogonal routing, edge-label placement, and `Scene2D` assembly.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use sculta_core::lint::Rect2D;
use sculta_route::{
    FrameClass, HananAStarRouter, LayeredSugiyamaSeeder, Obstacle, PortAnchor, PortSide,
    RouteConfig, RouteFrame, RouteRequest,
};
use sculta_scene2d::{
    EdgeSegmentObstacle, FontError, FontInkMeasurer, FontRegistry, LabelCandidateRequest,
    LabelObstacle, LabelerConfig, NodeKind, Scene2D, SceneEdge, SceneLabel, SceneNode,
    SourceProvenance, SourceSpan, TextLayout, TextMeasurer, ThemeTokens,
    container_header_obstacles, frame_stroke_rects, labeler::place_edge_labels_with_exclusions,
};

use crate::sema::{self, ConstraintOp, LayoutDir, LayoutMode, ResolvedDiagram, ResolvedNode};
use crate::solver::{
    self, ConflictStatement, ConstraintKind, OverflowHint, SoftLayoutSeed, SoftSeedDir,
    SolverConstraint, SolverError, SolverInput, SolverNodeSpec, solve_layout_with_seed,
};

/// Default separation gap (in user units) between constrained nodes when omitted.
const DEFAULT_GAP: f64 = 48.0;

/// Minimum width and height floors for solid nodes (`box`, `node`, `callout`).
const MIN_SOLID_W: f64 = 48.0;
const MIN_SOLID_H: f64 = 32.0;

/// Minimum width and height floors for container nodes (`zone`, `group`).
const MIN_CONTAINER_W: f64 = 80.0;
const MIN_CONTAINER_H: f64 = 48.0;

/// Horizontal total padding inside container headers (`12.0` left + `12.0` right).
const CONTAINER_HEADER_PAD_X: f64 = 24.0;

/// Clearance margin kept around placed edge labels when avoiding obstacles and sibling labels.
pub(crate) const LABEL_CLEARANCE: f64 = 4.0;

/// Routing obstacle margin around container header strips.
const CONTAINER_HEADER_ROUTE_MARGIN: f64 = 4.0;

const MAX_DERIVED_EXTENT: f64 = 1e9;

/// Errors returned by [`compile_figure`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FigureBuildError {
    /// No usable fonts were available in the supplied [`FontRegistry`].
    Font(FontError),
    /// A derived measured extent exceeded the layout solver coordinate ceiling.
    RangeExceeded {
        /// Human-readable error naming the offending node and derived extent.
        message: String,
        /// Source span of the node declaration.
        span: SourceSpan,
    },
    /// Hard layout constraints were unsatisfiable; carries the exact MUS.
    Overconstrained(Vec<ConflictStatement>),
    /// Malformed solver input or unexpected internal solver failure.
    SolverInternal(String),
}

impl fmt::Display for FigureBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Font(err) => write!(f, "{err}"),
            Self::RangeExceeded { message, .. } => write!(f, "{message}"),
            Self::Overconstrained(conflicts) => {
                write!(
                    f,
                    "overconstrained layout ({} conflicting statement(s))",
                    conflicts.len()
                )
            }
            Self::SolverInternal(msg) => write!(f, "layout solver error: {msg}"),
        }
    }
}

impl Error for FigureBuildError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Font(err) => Some(err),
            Self::RangeExceeded { .. } | Self::Overconstrained(_) | Self::SolverInternal(_) => None,
        }
    }
}

/// Output of [`compile_figure`], bundling the assembled scene with solver/router telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct FigureBuild {
    /// Assembled, positioned, routed, and canvas-fitted 2D semantic scene.
    pub scene: Scene2D,
    /// Fixed-size overflow hints reported by the linear layout solver.
    pub overflows: Vec<OverflowHint>,
    /// Per-edge `(edge_id, crossing_count, provenance)` reported by the router.
    pub edge_crossings: Vec<(String, usize, SourceProvenance)>,
}

struct MeasuredNode {
    rendered_label: String,
    rendered_sublabel: Option<String>,
    font_size: f64,
    pad: f64,
    min_w: f64,
    min_h: f64,
    header_reserve: f64,
}

struct MeasuredEdgeLabel {
    text: String,
    width: f64,
    height: f64,
}

fn effective_sublabel_size(font_size: f64) -> f64 {
    (font_size * 0.85).max(9.0)
}

fn map_flush_side(side: sema::FlushSide) -> solver::FlushSide {
    match side {
        sema::FlushSide::East => solver::FlushSide::East,
        sema::FlushSide::West => solver::FlushSide::West,
        sema::FlushSide::North => solver::FlushSide::North,
        sema::FlushSide::South => solver::FlushSide::South,
    }
}

fn format_constraint_op(node_id: &str, op: &ConstraintOp) -> String {
    match op {
        ConstraintOp::EastOf { target, gap, flush } => {
            if *flush {
                format!("`{node_id}` east_of `{target}` (flush)")
            } else {
                format!(
                    "`{node_id}` east_of `{target}` (gap={})",
                    gap.unwrap_or(DEFAULT_GAP)
                )
            }
        }
        ConstraintOp::WestOf { target, gap, flush } => {
            if *flush {
                format!("`{node_id}` west_of `{target}` (flush)")
            } else {
                format!(
                    "`{node_id}` west_of `{target}` (gap={})",
                    gap.unwrap_or(DEFAULT_GAP)
                )
            }
        }
        ConstraintOp::NorthOf { target, gap, flush } => {
            if *flush {
                format!("`{node_id}` north_of `{target}` (flush)")
            } else {
                format!(
                    "`{node_id}` north_of `{target}` (gap={})",
                    gap.unwrap_or(DEFAULT_GAP)
                )
            }
        }
        ConstraintOp::SouthOf { target, gap, flush } => {
            if *flush {
                format!("`{node_id}` south_of `{target}` (flush)")
            } else {
                format!(
                    "`{node_id}` south_of `{target}` (gap={})",
                    gap.unwrap_or(DEFAULT_GAP)
                )
            }
        }
        ConstraintOp::AlignX { target } => format!("`{node_id}` align_x `{target}`"),
        ConstraintOp::AlignY { target } => format!("`{node_id}` align_y `{target}`"),
        ConstraintOp::AlignLeft { target } => format!("`{node_id}` align_left `{target}`"),
        ConstraintOp::AlignRight { target } => format!("`{node_id}` align_right `{target}`"),
        ConstraintOp::AlignTop { target } => format!("`{node_id}` align_top `{target}`"),
        ConstraintOp::AlignBottom { target } => format!("`{node_id}` align_bottom `{target}`"),
        ConstraintOp::Flush { target, side } => format!("`{node_id}` flush `{target}` ({side:?})"),
        ConstraintOp::Inside { target, pad } => match pad {
            Some(p) => format!("`{node_id}` inside `{target}` (pad={p})"),
            None => format!("`{node_id}` inside `{target}`"),
        },
    }
}

fn positive_wrap_width(inner: f64) -> Option<f32> {
    let w = inner as f32;
    (inner > 0.0 && w.is_finite() && w > 0.0).then_some(w)
}

fn measure_node(
    node: &ResolvedNode,
    tokens: ThemeTokens,
    measurer: &mut TextMeasurer,
) -> MeasuredNode {
    let font_size = node.font_size.unwrap_or(if node.kind.is_container() {
        tokens.zone_label_pt
    } else {
        tokens.label_pt
    });
    let sub_size = effective_sublabel_size(font_size);

    let (pad_x, pad_y, container_pad, max_w) = if node.kind.is_container() {
        let pad = node.pad.unwrap_or(tokens.zone_pad);
        let wrap = node
            .fixed_w
            .and_then(|fw| positive_wrap_width(fw - CONTAINER_HEADER_PAD_X));
        (0.0, 0.0, pad, wrap)
    } else {
        let px = node.pad.unwrap_or(tokens.pad_x);
        let py = node.pad.unwrap_or(tokens.pad_y);
        let wrap = node
            .fixed_w
            .and_then(|fw| positive_wrap_width(fw - 2.0 * px));
        (px, py, px, wrap)
    };

    let font_size_f32 = font_size as f32;
    let label_layout: TextLayout =
        if node.label.is_empty() || !font_size_f32.is_finite() || font_size_f32 <= 0.0 {
            TextLayout::default()
        } else {
            measurer.layout_text(&node.label, font_size_f32, 600, false, max_w)
        };
    let rendered_label = label_layout.lines.join("\n");
    let label_lines_count = label_layout.lines.len();

    let sub_size_f32 = sub_size as f32;
    let sub_layout = if !sub_size_f32.is_finite() || sub_size_f32 <= 0.0 {
        None
    } else {
        node.sublabel
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|sub| measurer.layout_text(sub, sub_size_f32, 400, true, max_w))
    };

    let (rendered_sublabel, sub_w, sub_h, sub_lines_count) = match sub_layout {
        Some(layout) if !layout.lines.is_empty() => (
            Some(layout.lines.join("\n")),
            layout.width,
            layout.height,
            layout.lines.len(),
        ),
        _ => (None, 0.0, 0.0, 0),
    };

    let (min_w, min_h, header_reserve) = if node.kind.is_container() {
        let reserve = if label_lines_count == 0 && sub_lines_count == 0 {
            0.0
        } else {
            let mut bottom = 7.0 + (label_lines_count as f64) * (font_size * 1.3);
            if sub_lines_count > 0 {
                let gap = if label_lines_count > 0 { 2.0 } else { 0.0 };
                bottom += gap + (sub_lines_count as f64) * (sub_size * 1.3);
            }
            (bottom + 6.0).max(tokens.zone_header_h)
        };
        let empty = label_lines_count == 0 && sub_lines_count == 0;
        let mw = if node.fixed_w.is_some() {
            if empty {
                1.0
            } else {
                (label_layout.width.max(sub_w) + CONTAINER_HEADER_PAD_X).max(1.0)
            }
        } else {
            (label_layout.width.max(sub_w) + CONTAINER_HEADER_PAD_X).max(MIN_CONTAINER_W)
        };
        let mh = if node.fixed_h.is_some() {
            if empty { 1.0 } else { reserve.max(1.0) }
        } else {
            (reserve + container_pad).max(MIN_CONTAINER_H)
        };
        (mw, mh, reserve)
    } else {
        let sub_gap = if label_lines_count > 0 && sub_lines_count > 0 {
            2.0
        } else {
            0.0
        };
        let sub_block = sub_h + sub_gap;
        let empty = label_lines_count == 0 && sub_lines_count == 0;
        let mw = if node.fixed_w.is_some() {
            if empty {
                1.0
            } else {
                (label_layout.width.max(sub_w) + 2.0 * pad_x).max(1.0)
            }
        } else {
            (label_layout.width.max(sub_w) + 2.0 * pad_x).max(MIN_SOLID_W)
        };
        let mh = if node.fixed_h.is_some() {
            if empty {
                1.0
            } else {
                (label_layout.height + sub_block + 2.0 * pad_y).max(1.0)
            }
        } else {
            (label_layout.height + sub_block + 2.0 * pad_y).max(MIN_SOLID_H)
        };
        (mw, mh, 0.0)
    };

    MeasuredNode {
        rendered_label,
        rendered_sublabel,
        font_size,
        pad: container_pad,
        min_w,
        min_h,
        header_reserve,
    }
}

fn standard_ports(rect: Rect2D) -> BTreeMap<String, [f64; 2]> {
    let cx = (rect.x0 + rect.x1) * 0.5;
    let cy = (rect.y0 + rect.y1) * 0.5;
    BTreeMap::from([
        (String::from("north"), [cx, rect.y0]),
        (String::from("south"), [cx, rect.y1]),
        (String::from("east"), [rect.x1, cy]),
        (String::from("west"), [rect.x0, cy]),
        (String::from("center"), [cx, cy]),
    ])
}

fn port_coord(rect: Rect2D, side: PortSide) -> [f64; 2] {
    let cx = (rect.x0 + rect.x1) * 0.5;
    let cy = (rect.y0 + rect.y1) * 0.5;
    match side {
        PortSide::North => [cx, rect.y0],
        PortSide::South => [cx, rect.y1],
        PortSide::East => [rect.x1, cy],
        PortSide::West => [rect.x0, cy],
        PortSide::Center => [cx, cy],
    }
}

fn pick_allowed_port(allowed: &BTreeSet<String>, preferred: PortSide) -> PortSide {
    if allowed.contains(preferred.as_str()) {
        return preferred;
    }
    if let Some(first) = allowed.iter().next()
        && let Some(side) = PortSide::parse_name(first)
    {
        return side;
    }
    preferred
}

/// Derive the same transitive access policy before routing and after canvas fitting.
pub(crate) fn route_frames(nodes: &[SceneNode]) -> Vec<RouteFrame<'_>> {
    let parents: BTreeMap<_, _> = nodes
        .iter()
        .map(|n| (n.id.as_str(), n.parent_id.as_deref()))
        .collect();
    let mut frames: BTreeMap<_, _> = nodes
        .iter()
        .filter(|n| n.kind.is_container())
        .map(|n| {
            let id = n.id.as_str();
            (
                id,
                RouteFrame {
                    id,
                    rect: n.rect,
                    class: if matches!(n.kind, NodeKind::Screen | NodeKind::Modal) {
                        FrameClass::Solid
                    } else {
                        FrameClass::Permeable
                    },
                    descendants: BTreeSet::new(),
                },
            )
        })
        .collect();
    for n in nodes {
        let mut parent = n.parent_id.as_deref();
        while let Some(id) = parent {
            let Some(frame) = frames.get_mut(id) else {
                break;
            };
            if !frame.descendants.insert(n.id.as_str()) {
                break;
            }
            parent = parents.get(id).copied().flatten();
        }
    }
    frames.into_values().collect()
}

// Resolve slots from the original midpoints at both ends. Never feed a prior
// allocation back into sorting a reverse bus or another shared endpoint.
fn distribute_terminals(requests: &mut [RouteRequest], nodes: &[SceneNode]) {
    struct End<'a> {
        idx: usize,
        target: bool,
        tangent: f64,
        opposite: (&'a str, &'a str),
        id: &'a str,
    }
    let mut groups: BTreeMap<(&str, &str), Vec<End<'_>>> = BTreeMap::new();
    for (idx, req) in requests.iter().enumerate() {
        for (target, here, there) in [
            (false, &req.source, &req.target),
            (true, &req.target, &req.source),
        ] {
            if here.normal == [0.0, 0.0] {
                continue;
            }
            let axis = usize::from(here.normal[0] != 0.0);
            groups
                .entry((&here.node_id, &here.port_name))
                .or_default()
                .push(End {
                    idx,
                    target,
                    tangent: there.point[axis],
                    opposite: (&there.node_id, &there.port_name),
                    id: &req.id,
                });
        }
    }
    let by_id: BTreeMap<_, _> = nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let mut slots = Vec::new();
    for ((id, _), mut ends) in groups {
        if ends.len() < 2 {
            continue;
        }
        let node = by_id[id];
        // With this face fixed, the opposite key orders canonical port pairs.
        ends.sort_by(|a, b| {
            a.tangent
                .total_cmp(&b.tangent)
                .then(a.opposite.cmp(&b.opposite))
                .then(a.id.cmp(b.id))
                .then(a.target.cmp(&b.target))
        });
        let first = &requests[ends[0].idx];
        let anchor = if ends[0].target {
            &first.target
        } else {
            &first.source
        };
        let axis = usize::from(anchor.normal[0] != 0.0);
        let span = [node.rect.width(), node.rect.height()][axis];
        // Leave the rounded corners and half the marker footprint unobstructed.
        let guard = node.radius.max(5.0);
        let intervals = (ends.len() - 1) as f64;
        let pitch = ((span - 2.0 * guard).max(0.0) / intervals).min(14.0);
        for (rank, end) in ends.into_iter().enumerate() {
            slots.push((
                end.idx,
                end.target,
                axis,
                (rank as f64 - intervals * 0.5) * pitch,
            ));
        }
    }
    for (idx, target, axis, offset) in slots {
        let req = &mut requests[idx];
        let anchor = if target {
            &mut req.target
        } else {
            &mut req.source
        };
        anchor.point[axis] += offset;
    }
}

fn ancestor_under_scope<'a>(
    mut node_id: &'a str,
    target_parent: Option<&str>,
    effective_parent: &BTreeMap<&'a str, Option<&'a str>>,
    limit: usize,
) -> Option<&'a str> {
    for _ in 0..=limit {
        let parent = *effective_parent.get(node_id)?;
        if parent == target_parent {
            return Some(node_id);
        }
        node_id = parent?;
    }
    None
}

fn build_soft_layout_seed(diagram: &ResolvedDiagram) -> Option<SoftLayoutSeed> {
    if diagram.layout.mode != LayoutMode::Layered || diagram.nodes.len() < 2 {
        return None;
    }

    let mut effective_parent: BTreeMap<&str, Option<&str>> = diagram
        .nodes
        .iter()
        .map(|n| (n.id.as_str(), None))
        .collect();
    for constraint in &diagram.constraints {
        if let ConstraintOp::Inside { target, .. } = &constraint.op
            && let Some(slot) = effective_parent.get_mut(constraint.node_id.as_str())
            && slot.is_none()
        {
            *slot = Some(target.as_str());
        }
    }
    for node in &diagram.nodes {
        if let Some(parent) = node.parent_id.as_deref()
            && let Some(slot) = effective_parent.get_mut(node.id.as_str())
            && slot.is_none()
        {
            *slot = Some(parent);
        }
    }

    let mut scopes_map: BTreeMap<Option<String>, Vec<String>> = BTreeMap::new();
    for node in &diagram.nodes {
        let parent_key = effective_parent
            .get(node.id.as_str())
            .copied()
            .flatten()
            .map(str::to_owned);
        scopes_map
            .entry(parent_key)
            .or_default()
            .push(node.id.clone());
    }

    let seeder = LayeredSugiyamaSeeder::default();
    let limit = diagram.nodes.len();
    let mut scopes: Vec<(Option<String>, solver::SeedScopeLayers)> = Vec::new();

    for (scope_parent, scope_node_ids) in scopes_map {
        if scope_node_ids.len() < 2 {
            continue;
        }
        let target_parent = scope_parent.as_deref();
        let mut projected_edges: Vec<(String, String)> = Vec::new();
        for edge in &diagram.edges {
            if let (Some(src_child), Some(dst_child)) = (
                ancestor_under_scope(&edge.source_id, target_parent, &effective_parent, limit),
                ancestor_under_scope(&edge.target_id, target_parent, &effective_parent, limit),
            ) && src_child != dst_child
            {
                projected_edges.push((src_child.to_owned(), dst_child.to_owned()));
            }
        }
        let layers = seeder.assign_layers(&scope_node_ids, &projected_edges);
        if !layers.is_empty() {
            scopes.push((scope_parent, layers));
        }
    }

    if scopes.is_empty() {
        return None;
    }

    let dir = match diagram.layout.dir {
        LayoutDir::Lr => SoftSeedDir::Lr,
        LayoutDir::Tb => SoftSeedDir::Tb,
    };

    Some(SoftLayoutSeed {
        dir,
        rank_gap: diagram.layout.rank_gap,
        node_gap: diagram.layout.node_gap,
        scopes,
    })
}

fn compute_depths(nodes: &[ResolvedNode]) -> BTreeMap<String, usize> {
    let parent_map: BTreeMap<&str, &str> = nodes
        .iter()
        .filter_map(|n| n.parent_id.as_deref().map(|p| (n.id.as_str(), p)))
        .collect();
    let mut depths = BTreeMap::new();
    for node in nodes {
        let mut depth = 0usize;
        let mut visited = BTreeSet::new();
        visited.insert(node.id.as_str());
        let mut cursor = node.id.as_str();
        while let Some(&parent) = parent_map.get(cursor) {
            if !visited.insert(parent) {
                break;
            }
            depth += 1;
            cursor = parent;
        }
        depths.insert(node.id.clone(), depth);
    }
    depths
}

fn clean_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn shift_rect(rect: Rect2D, dx: f64, dy: f64) -> Rect2D {
    Rect2D::new(
        clean_zero(rect.x0 + dx),
        clean_zero(rect.y0 + dy),
        clean_zero(rect.x1 + dx),
        clean_zero(rect.y1 + dy),
    )
}

/// Compiles a semantically validated [`ResolvedDiagram`] into a positioned, routed,
/// canvas-fitted [`Scene2D`] using injected `fonts` for deterministic glyph measurement.
pub fn compile_figure(
    diagram: &ResolvedDiagram,
    fonts: &FontRegistry,
) -> Result<FigureBuild, FigureBuildError> {
    let mut measurer = TextMeasurer::new(fonts).map_err(FigureBuildError::Font)?;
    let tokens = ThemeTokens::for_theme(diagram.theme);
    let canvas_pad = diagram.canvas_pad.unwrap_or(tokens.canvas_pad);

    // 1. Measure all node labels and sublabels (D-007 wrapped text parity).
    let mut measured: Vec<MeasuredNode> = Vec::with_capacity(diagram.nodes.len());
    let mut container_pads: BTreeMap<&str, f64> = BTreeMap::new();
    let mut node_map: BTreeMap<&str, &ResolvedNode> = BTreeMap::new();

    for node in &diagram.nodes {
        let m = measure_node(node, tokens, &mut measurer);
        if !m.min_w.is_finite()
            || !m.min_h.is_finite()
            || !m.header_reserve.is_finite()
            || m.min_w > MAX_DERIVED_EXTENT
            || m.min_h > MAX_DERIVED_EXTENT
            || m.header_reserve > MAX_DERIVED_EXTENT
        {
            return Err(FigureBuildError::RangeExceeded {
                message: format!(
                    "node '{}' derived size ({:.1}x{:.1}, header {:.1}) exceeds maximum layout coordinate {MAX_DERIVED_EXTENT}",
                    node.id, m.min_w, m.min_h, m.header_reserve
                ),
                span: node.provenance.span,
            });
        }
        if node.kind.is_container() {
            container_pads.insert(node.id.as_str(), m.pad);
        }
        node_map.insert(node.id.as_str(), node);
        measured.push(m);
    }

    // 2. Build SolverInput and solve linear layout constraints.
    let solver_nodes: Vec<SolverNodeSpec> = diagram
        .nodes
        .iter()
        .zip(&measured)
        .map(|(node, m)| SolverNodeSpec {
            id: node.id.clone(),
            is_container: node.kind.is_container(),
            min_w: m.min_w,
            min_h: m.min_h,
            header_reserve: m.header_reserve,
            fixed_w: node.fixed_w,
            fixed_h: node.fixed_h,
            pad: m.pad,
            parent_id: node.parent_id.clone(),
            provenance: node.provenance.clone(),
        })
        .collect();

    let solver_constraints: Vec<SolverConstraint> = diagram
        .constraints
        .iter()
        .map(|c| {
            let kind = match &c.op {
                ConstraintOp::EastOf { target, gap, flush } => ConstraintKind::EastOf {
                    target: target.clone(),
                    gap: if *flush {
                        0.0
                    } else {
                        gap.unwrap_or(DEFAULT_GAP)
                    },
                    flush: *flush,
                },
                ConstraintOp::WestOf { target, gap, flush } => ConstraintKind::WestOf {
                    target: target.clone(),
                    gap: if *flush {
                        0.0
                    } else {
                        gap.unwrap_or(DEFAULT_GAP)
                    },
                    flush: *flush,
                },
                ConstraintOp::NorthOf { target, gap, flush } => ConstraintKind::NorthOf {
                    target: target.clone(),
                    gap: if *flush {
                        0.0
                    } else {
                        gap.unwrap_or(DEFAULT_GAP)
                    },
                    flush: *flush,
                },
                ConstraintOp::SouthOf { target, gap, flush } => ConstraintKind::SouthOf {
                    target: target.clone(),
                    gap: if *flush {
                        0.0
                    } else {
                        gap.unwrap_or(DEFAULT_GAP)
                    },
                    flush: *flush,
                },
                ConstraintOp::AlignX { target } => ConstraintKind::AlignX {
                    target: target.clone(),
                },
                ConstraintOp::AlignY { target } => ConstraintKind::AlignY {
                    target: target.clone(),
                },
                ConstraintOp::AlignLeft { target } => ConstraintKind::AlignLeft {
                    target: target.clone(),
                },
                ConstraintOp::AlignRight { target } => ConstraintKind::AlignRight {
                    target: target.clone(),
                },
                ConstraintOp::AlignTop { target } => ConstraintKind::AlignTop {
                    target: target.clone(),
                },
                ConstraintOp::AlignBottom { target } => ConstraintKind::AlignBottom {
                    target: target.clone(),
                },
                ConstraintOp::Flush { target, side } => ConstraintKind::Flush {
                    target: target.clone(),
                    side: map_flush_side(*side),
                },
                ConstraintOp::Inside { target, pad } => ConstraintKind::Inside {
                    target: target.clone(),
                    pad: pad.unwrap_or_else(|| {
                        container_pads
                            .get(target.as_str())
                            .copied()
                            .unwrap_or(tokens.zone_pad)
                    }),
                },
            };
            let description = c
                .provenance
                .statement
                .clone()
                .filter(|s| {
                    !s.is_empty() && !s.contains('\n') && !s.contains('\r') && s.len() <= 120
                })
                .unwrap_or_else(|| format_constraint_op(&c.node_id, &c.op));
            SolverConstraint {
                node_id: c.node_id.clone(),
                kind,
                description,
                provenance: c.provenance.clone(),
            }
        })
        .collect();

    let solver_input = SolverInput {
        nodes: solver_nodes,
        constraints: solver_constraints,
        canvas_w: diagram.canvas_w,
        canvas_h: diagram.canvas_h,
        canvas_pad,
        default_gap: DEFAULT_GAP,
    };

    let soft_seed = build_soft_layout_seed(diagram);
    let mut solved =
        solve_layout_with_seed(&solver_input, soft_seed.as_ref()).map_err(|err| match err {
            SolverError::Overconstrained { conflicts } => {
                FigureBuildError::Overconstrained(conflicts)
            }
            SolverError::InvalidInput(msg) | SolverError::Internal(msg) => {
                FigureBuildError::SolverInternal(msg)
            }
        })?;

    // Solver addition order can shift a face by a few ulps, flipping both
    // tangent ties and half-cent SVG rounding. Canonicalize well below the
    // router tolerance before deriving ports, obstacles and label stations.
    if !diagram.edges.is_empty() {
        for r in solved.rects.values_mut() {
            for v in [&mut r.x0, &mut r.y0, &mut r.x1, &mut r.y1] {
                *v = clean_zero((*v * 1e9).round() / 1e9);
            }
        }
    }

    // 3. Build SceneNodes with nesting-aware z_order and allowed ports.
    let depths = compute_depths(&diagram.nodes);
    let mut scene_nodes: Vec<SceneNode> = Vec::with_capacity(diagram.nodes.len());
    let ink_measurer = FontInkMeasurer::new(fonts).map_err(FigureBuildError::Font)?;
    let mut obstacles: Vec<Obstacle> = Vec::new();
    let mut label_obstacles: Vec<LabelObstacle> = Vec::new();

    for (node, m) in diagram.nodes.iter().zip(&measured) {
        let Some(&rect) = solved.rects.get(&node.id) else {
            return Err(FigureBuildError::SolverInternal(format!(
                "solver did not return rectangle for node `{}`",
                node.id
            )));
        };

        let all_ports = standard_ports(rect);
        let filtered_ports: BTreeMap<String, [f64; 2]> = all_ports
            .into_iter()
            .filter(|(name, _)| node.allowed_ports.contains(name))
            .collect();

        let depth = depths.get(&node.id).copied().unwrap_or(0) as i32;
        let z_order = if node.kind.is_container() {
            depth
        } else {
            100 + depth
        };

        let fill = node.kind.default_fill(tokens);
        let stroke = node.kind.default_stroke(tokens);
        let radius = node.kind.default_radius(tokens);

        let mut scene_node = SceneNode {
            presentation: Default::default(),
            id: node.id.clone(),
            kind: node.kind,
            label: m.rendered_label.clone(),
            sublabel: m.rendered_sublabel.clone(),
            rect,
            parent_id: node.parent_id.clone(),
            z_order,
            fill,
            stroke,
            text_color: tokens.primary_ink,
            font_size: m.font_size,
            radius,
            dashed: node.dashed,
            ports: filtered_ports,
            provenance: node.provenance.clone(),
        };
        if node.kind.is_container() {
            if node.kind == NodeKind::Modal
                && let Some(crate::ast::Value::Bool(value)) = node.extra_args.get("dismissible")
            {
                scene_node.presentation.dismissible = Some(*value);
            }
            scene_node.presentation.header_ink = ink_measurer.measure_header_ink(&scene_node);
            for header_rect in container_header_obstacles(&scene_node, Some(&ink_measurer)) {
                obstacles.push(Obstacle {
                    // Header ink remains solid even for a center port on this frame.
                    id: format!("{}.header", node.id),
                    rect: header_rect,
                    margin: CONTAINER_HEADER_ROUTE_MARGIN,
                });
                label_obstacles.push(LabelObstacle {
                    id: node.id.clone(),
                    rect: header_rect,
                });
            }
            for strip in frame_stroke_rects(&scene_node, tokens) {
                label_obstacles.push(LabelObstacle {
                    id: format!("{}.frame", node.id),
                    rect: strip,
                });
            }
        } else {
            obstacles.push(Obstacle {
                id: node.id.clone(),
                rect,
                margin: 10.0,
            });
            label_obstacles.push(LabelObstacle {
                id: node.id.clone(),
                rect,
            });
        }

        scene_nodes.push(scene_node);
    }

    // 4. Resolve facing ports and route all valid edges via HananAStarRouter.
    let mut resolved_ports: Vec<(PortSide, PortSide)> = Vec::with_capacity(diagram.edges.len());
    let mut requests: Vec<RouteRequest> = Vec::with_capacity(diagram.edges.len());

    for edge in &diagram.edges {
        let Some(&src_rect) = solved.rects.get(&edge.source_id) else {
            return Err(FigureBuildError::SolverInternal(format!(
                "missing solved rectangle for edge `{}` source `{}`",
                edge.id, edge.source_id
            )));
        };
        let Some(&dst_rect) = solved.rects.get(&edge.target_id) else {
            return Err(FigureBuildError::SolverInternal(format!(
                "missing solved rectangle for edge `{}` target `{}`",
                edge.id, edge.target_id
            )));
        };
        let src_cx = (src_rect.x0 + src_rect.x1) * 0.5;
        let src_cy = (src_rect.y0 + src_rect.y1) * 0.5;
        let dst_cx = (dst_rect.x0 + dst_rect.x1) * 0.5;
        let dst_cy = (dst_rect.y0 + dst_rect.y1) * 0.5;
        let dx = dst_cx - src_cx;
        let dy = dst_cy - src_cy;

        let (ideal_src, ideal_dst) = if dx.abs() >= dy.abs() {
            if dx >= 0.0 {
                (PortSide::East, PortSide::West)
            } else {
                (PortSide::West, PortSide::East)
            }
        } else if dy >= 0.0 {
            (PortSide::South, PortSide::North)
        } else {
            (PortSide::North, PortSide::South)
        };

        let src_side = match edge.source_port.as_deref() {
            Some(name) => PortSide::parse_name(name).unwrap_or(ideal_src),
            None => match node_map.get(edge.source_id.as_str()) {
                Some(node) => pick_allowed_port(&node.allowed_ports, ideal_src),
                None => ideal_src,
            },
        };
        let dst_side = match edge.target_port.as_deref() {
            Some(name) => PortSide::parse_name(name).unwrap_or(ideal_dst),
            None => match node_map.get(edge.target_id.as_str()) {
                Some(node) => pick_allowed_port(&node.allowed_ports, ideal_dst),
                None => ideal_dst,
            },
        };

        resolved_ports.push((src_side, dst_side));
        requests.push(RouteRequest {
            id: edge.id.clone(),
            source: PortAnchor {
                node_id: edge.source_id.clone(),
                port_name: src_side.as_str().to_owned(),
                point: port_coord(src_rect, src_side),
                normal: src_side.outward_normal(),
            },
            target: PortAnchor {
                node_id: edge.target_id.clone(),
                port_name: dst_side.as_str().to_owned(),
                point: port_coord(dst_rect, dst_side),
                normal: dst_side.outward_normal(),
            },
            label: edge.label.clone(),
            prefer_orthogonal: true,
        });
    }

    let router = HananAStarRouter::default();
    let route_cfg = RouteConfig::default();
    distribute_terminals(&mut requests, &scene_nodes);
    let frames = route_frames(&scene_nodes);
    let routed = router.route_all_constrained(&obstacles, &requests, &route_cfg, &frames);

    let mut edge_crossings: Vec<(String, usize, SourceProvenance)> =
        Vec::with_capacity(routed.len());
    let mut scene_edges: Vec<SceneEdge> = Vec::with_capacity(diagram.edges.len());
    let mut edge_segments: Vec<EdgeSegmentObstacle> = Vec::new();

    // 5. Measure non-empty edge labels and collect routed edge segments.
    let mut labeled_indices: Vec<usize> = Vec::new();
    let mut measured_edge_labels: Vec<MeasuredEdgeLabel> = Vec::new();

    for (idx, ((edge, route), &(src_side, dst_side))) in diagram
        .edges
        .iter()
        .zip(&routed)
        .zip(&resolved_ports)
        .enumerate()
    {
        edge_crossings.push((edge.id.clone(), route.crossings, edge.provenance.clone()));

        for win in route.points.windows(2) {
            edge_segments.push(EdgeSegmentObstacle {
                edge_id: edge.id.clone(),
                p0: win[0],
                p1: win[1],
            });
        }

        if let Some(raw_lbl) = edge.label.as_deref().filter(|s| !s.trim().is_empty()) {
            let layout =
                measurer.layout_text(raw_lbl, tokens.edge_label_pt as f32, 400, false, None);
            let pw = (layout.width + 12.0).max(20.0);
            let ph = (layout.height + 6.0).max(14.0);
            labeled_indices.push(idx);
            measured_edge_labels.push(MeasuredEdgeLabel {
                text: layout.lines.join("\n"),
                width: pw,
                height: ph,
            });
        }

        scene_edges.push(SceneEdge {
            id: edge.id.clone(),
            source_id: edge.source_id.clone(),
            source_port: src_side.as_str().to_owned(),
            target_id: edge.target_id.clone(),
            target_port: dst_side.as_str().to_owned(),
            points: route.points.clone(),
            label: edge.label.clone(),
            label_rect: None,
            role: edge.role,
            style: edge.style,
            bidirectional: edge.bidirectional,
            stroke: tokens.edge_stroke,
            provenance: edge.provenance.clone(),
        });
    }

    // 6. Place edge labels via `rstar` multi-slot solver against nodes, headers, foreign edges,
    // sibling labels, and optional explicit canvas safe bounds.
    let mut used_label_ids: BTreeSet<String> = scene_nodes
        .iter()
        .map(|n| n.id.clone())
        .chain(scene_edges.iter().map(|e| e.id.clone()))
        .collect();
    let mut label_requests: Vec<LabelCandidateRequest> = Vec::with_capacity(labeled_indices.len());
    let mut label_records: Vec<(usize, String, String, [f64; 2], f64, f64)> =
        Vec::with_capacity(labeled_indices.len());

    for (pos, &edge_idx) in labeled_indices.iter().enumerate() {
        let lbl = &measured_edge_labels[pos];
        let edge = &scene_edges[edge_idx];
        let route = &routed[edge_idx];

        let mut label_id = format!("lbl_{}", edge.id);
        let mut suffix = 2_usize;
        while used_label_ids.contains(&label_id) {
            label_id = format!("lbl_{}_{suffix}", edge.id);
            suffix += 1;
        }
        used_label_ids.insert(label_id.clone());

        label_requests.push(LabelCandidateRequest {
            id: label_id.clone(),
            edge_id: edge.id.clone(),
            points: route.points.clone(),
            anchor: route.label_anchor,
            width: lbl.width,
            height: lbl.height,
        });
        label_records.push((
            edge_idx,
            label_id,
            lbl.text.clone(),
            route.label_anchor,
            lbl.width,
            lbl.height,
        ));
    }

    let canvas_bounds = match (diagram.canvas_w, diagram.canvas_h) {
        (Some(explicit_w), Some(explicit_h)) => {
            let mut pre_min_x = f64::INFINITY;
            let mut pre_min_y = f64::INFINITY;
            let mut pre_max_x = f64::NEG_INFINITY;
            let mut pre_max_y = f64::NEG_INFINITY;
            for node in &scene_nodes {
                pre_min_x = pre_min_x.min(node.rect.x0);
                pre_min_y = pre_min_y.min(node.rect.y0);
                pre_max_x = pre_max_x.max(node.rect.x1);
                pre_max_y = pre_max_y.max(node.rect.y1);
            }
            for edge in &scene_edges {
                for &pt in &edge.points {
                    pre_min_x = pre_min_x.min(pt[0]);
                    pre_min_y = pre_min_y.min(pt[1]);
                    pre_max_x = pre_max_x.max(pt[0]);
                    pre_max_y = pre_max_y.max(pt[1]);
                }
            }
            let inner_w = explicit_w - 2.0 * canvas_pad;
            let inner_h = explicit_h - 2.0 * canvas_pad;
            if inner_w > 0.0 && inner_h > 0.0 {
                let (x_lo, x_hi) = if pre_min_x.is_finite()
                    && pre_max_x.is_finite()
                    && (pre_max_x - pre_min_x).max(0.0) <= inner_w + 1e-6
                {
                    (pre_min_x, pre_min_x + inner_w)
                } else {
                    (canvas_pad, explicit_w - canvas_pad)
                };
                let (y_lo, y_hi) = if pre_min_y.is_finite()
                    && pre_max_y.is_finite()
                    && (pre_max_y - pre_min_y).max(0.0) <= inner_h + 1e-6
                {
                    (pre_min_y, pre_min_y + inner_h)
                } else {
                    (canvas_pad, explicit_h - canvas_pad)
                };
                Some(Rect2D::new(x_lo, y_lo, x_hi, y_hi))
            } else {
                None
            }
        }
        _ => None,
    };

    let labeler_cfg = LabelerConfig {
        clearance: LABEL_CLEARANCE,
        canvas_bounds,
    };
    let mut exclusions = BTreeMap::new();
    for &idx in &labeled_indices {
        let edge = &scene_edges[idx];
        for frame in &frames {
            if frame.class == FrameClass::Solid && !frame.permits(&edge.source_id, &edge.target_id)
            {
                exclusions
                    .entry(edge.id.as_str())
                    .or_insert_with(Vec::new)
                    .push(frame.rect);
            }
        }
    }
    let placed_map = place_edge_labels_with_exclusions(
        &label_requests,
        &label_obstacles,
        &edge_segments,
        &labeler_cfg,
        &exclusions,
    );

    let mut scene_labels: Vec<SceneLabel> = Vec::with_capacity(label_records.len());
    for (edge_idx, label_id, text, anchor, pw, ph) in label_records {
        let chosen_rect = placed_map.get(&label_id).copied().unwrap_or_else(|| {
            Rect2D::new(
                anchor[0] - pw * 0.5,
                anchor[1] - ph * 0.5,
                anchor[0] + pw * 0.5,
                anchor[1] + ph * 0.5,
            )
        });
        let edge = &mut scene_edges[edge_idx];
        edge.label_rect = Some(chosen_rect);
        scene_labels.push(SceneLabel {
            id: label_id,
            owner_id: edge.id.clone(),
            text,
            rect: chosen_rect,
            color: tokens.primary_ink,
            bg_color: tokens.surface,
            font_size: tokens.edge_label_pt,
            provenance: edge.provenance.clone(),
        });
    }

    // 7. Lockstep auto-canvas fit across all nodes, routed edges, and labels.
    let mut union_min_x = f64::INFINITY;
    let mut union_min_y = f64::INFINITY;
    let mut union_max_x = f64::NEG_INFINITY;
    let mut union_max_y = f64::NEG_INFINITY;

    for node in &scene_nodes {
        union_min_x = union_min_x.min(node.rect.x0);
        union_min_y = union_min_y.min(node.rect.y0);
        union_max_x = union_max_x.max(node.rect.x1);
        union_max_y = union_max_y.max(node.rect.y1);
    }
    for edge in &scene_edges {
        for &pt in &edge.points {
            union_min_x = union_min_x.min(pt[0]);
            union_min_y = union_min_y.min(pt[1]);
            union_max_x = union_max_x.max(pt[0]);
            union_max_y = union_max_y.max(pt[1]);
        }
    }
    for label in &scene_labels {
        union_min_x = union_min_x.min(label.rect.x0);
        union_min_y = union_min_y.min(label.rect.y0);
        union_max_x = union_max_x.max(label.rect.x1);
        union_max_y = union_max_y.max(label.rect.y1);
    }

    let (canvas_w, canvas_h, shift_x, shift_y) = if union_min_x.is_finite()
        && union_min_y.is_finite()
        && union_max_x.is_finite()
        && union_max_y.is_finite()
    {
        let union_w = (union_max_x - union_min_x).max(0.0);
        let union_h = (union_max_y - union_min_y).max(0.0);

        let (cw, dx) = match diagram.canvas_w {
            None => (
                clean_zero((union_w + 2.0 * canvas_pad).max(1.0)),
                canvas_pad - union_min_x,
            ),
            Some(explicit_w) => {
                let fits = union_w + 2.0 * canvas_pad <= explicit_w + 1e-6;
                let dx = if fits { canvas_pad - union_min_x } else { 0.0 };
                (explicit_w, dx)
            }
        };

        let (ch, dy) = match diagram.canvas_h {
            None => (
                clean_zero((union_h + 2.0 * canvas_pad).max(1.0)),
                canvas_pad - union_min_y,
            ),
            Some(explicit_h) => {
                let fits = union_h + 2.0 * canvas_pad <= explicit_h + 1e-6;
                let dy = if fits { canvas_pad - union_min_y } else { 0.0 };
                (explicit_h, dy)
            }
        };

        (cw, ch, dx, dy)
    } else {
        (solved.width.max(1.0), solved.height.max(1.0), 0.0, 0.0)
    };

    if shift_x.abs() > 1e-12 || shift_y.abs() > 1e-12 {
        for node in &mut scene_nodes {
            node.rect = shift_rect(node.rect, shift_x, shift_y);
            for coord in node.ports.values_mut() {
                coord[0] = clean_zero(coord[0] + shift_x);
                coord[1] = clean_zero(coord[1] + shift_y);
            }
        }
        for edge in &mut scene_edges {
            for pt in &mut edge.points {
                pt[0] = clean_zero(pt[0] + shift_x);
                pt[1] = clean_zero(pt[1] + shift_y);
            }
            if let Some(lr) = edge.label_rect {
                edge.label_rect = Some(shift_rect(lr, shift_x, shift_y));
            }
        }
        for label in &mut scene_labels {
            label.rect = shift_rect(label.rect, shift_x, shift_y);
        }
    }

    let scene = Scene2D {
        units: diagram.units.clone(),
        unit_scale: 1.0,
        world_origin: None,
        width: canvas_w,
        height: canvas_h,
        canvas_pad,
        theme: diagram.theme,
        title: None,
        nodes: scene_nodes,
        edges: scene_edges,
        labels: scene_labels,
        graphics: Vec::new(),
    };

    Ok(FigureBuild {
        scene,
        overflows: solved.overflows,
        edge_crossings,
    })
}
