//! `wire` domain pack compiler and wireframe accessibility/layout lints.

use std::collections::{BTreeMap, BTreeSet};

use sculta_core::lint::{Diagnostic, DiagnosticCode, Location, Rect2D, Severity};
use sculta_scene2d::lint::has_required_marker;
use sculta_scene2d::{
    FontInkMeasurer, FontRegistry, NodeKind, Scene2D, SceneNode, SourceProvenance, TextLayout,
    TextMeasurer, ThemeTokens,
};

use crate::ast::Value;
use crate::compile::{CompileConfig, CompileError, CompileOutput};
use crate::figure::{FigureBuildError, compile_figure};
use crate::lint::{
    build_lint_report, diagnostics_for_dangling_endpoints, diagnostics_for_overconstrained,
    lint_figure_scene_with_fonts,
};
use crate::sema::{ConstraintOp, ResolvedDiagram, ResolvedNode, SemaError};

const CLIPPING_EPS: f64 = 0.5;
const OVERLAP_EPS_AREA: f64 = 1e-3;
const FOCUS_EPS: f64 = 1e-9;
const MIN_SOLID_W: f64 = 48.0;
const MIN_SOLID_H: f64 = 32.0;

fn line_opt(prov: &SourceProvenance) -> Option<u32> {
    (prov.span.line > 0).then_some(prov.span.line)
}

fn rect_is_finite(rect: Rect2D) -> bool {
    rect.x0.is_finite() && rect.y0.is_finite() && rect.x1.is_finite() && rect.y1.is_finite()
}

fn rect_is_valid(rect: Rect2D) -> bool {
    rect_is_finite(rect) && rect.x0 <= rect.x1 && rect.y0 <= rect.y1
}

fn bbox_of(rect: Rect2D) -> [f64; 4] {
    [rect.x0, rect.y0, rect.x1, rect.y1]
}

fn screen_preset(device: &str) -> Option<(f64, f64)> {
    match device {
        "mobile" => Some((360.0, 640.0)),
        "tablet" => Some((768.0, 1024.0)),
        "desktop" => Some((1280.0, 800.0)),
        _ => None,
    }
}

fn header_font_size(level: f64, unit_f: f64) -> f64 {
    let base = if (level - 1.0).abs() < 1e-6 {
        18.0
    } else if (level - 2.0).abs() < 1e-6 {
        15.0
    } else if (level - 3.0).abs() < 1e-6 {
        13.5
    } else {
        12.0
    };
    base * unit_f
}

fn is_interactive(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::Btn | NodeKind::FormField)
}

fn is_focusable(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::Btn | NodeKind::FormField | NodeKind::Nav)
}

fn effective_sublabel_size(font_size: f64) -> f64 {
    (font_size * 0.85).max(9.0)
}

fn positive_wrap_width(inner: f64) -> Option<f32> {
    let w = inner as f32;
    (inner > 0.0 && w.is_finite() && w > 0.0).then_some(w)
}

/// Computes natural `(min_w, min_h, label_lines)` for a non-container wire control
/// matching `figure.rs::measure_node` identically.
fn measure_solid_bounds(
    node: &ResolvedNode,
    label: &str,
    tokens: ThemeTokens,
    measurer: &mut TextMeasurer,
) -> (f64, f64, usize) {
    let font_size = node.font_size.unwrap_or(tokens.label_pt);
    let sub_size = effective_sublabel_size(font_size);

    let pad_x = node.pad.unwrap_or(tokens.pad_x);
    let pad_y = node.pad.unwrap_or(tokens.pad_y);
    let max_w = node
        .fixed_w
        .and_then(|fw| positive_wrap_width(fw - 2.0 * pad_x));

    let font_size_f32 = font_size as f32;
    let label_layout: TextLayout =
        if label.is_empty() || !font_size_f32.is_finite() || font_size_f32 <= 0.0 {
            TextLayout::default()
        } else {
            measurer.layout_text(label, font_size_f32, 600, false, max_w)
        };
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

    let (sub_w, sub_h, sub_lines_count) = match sub_layout {
        Some(layout) if !layout.lines.is_empty() => {
            (layout.width, layout.height, layout.lines.len())
        }
        _ => (0.0, 0.0, 0),
    };

    let sub_gap = if label_lines_count > 0 && sub_lines_count > 0 {
        2.0
    } else {
        0.0
    };
    let sub_block = sub_h + sub_gap;
    let empty = label_lines_count == 0 && sub_lines_count == 0;

    let min_w = if node.fixed_w.is_some() {
        if empty {
            1.0
        } else {
            (label_layout.width.max(sub_w) + 2.0 * pad_x).max(1.0)
        }
    } else {
        (label_layout.width.max(sub_w) + 2.0 * pad_x).max(MIN_SOLID_W)
    };
    let min_h = if node.fixed_h.is_some() {
        if empty {
            1.0
        } else {
            (label_layout.height + sub_block + 2.0 * pad_y).max(1.0)
        }
    } else {
        (label_layout.height + sub_block + 2.0 * pad_y).max(MIN_SOLID_H)
    };

    (min_w, min_h, label_lines_count)
}

fn apply_interactive_target_floor(
    node: &mut ResolvedNode,
    target_floor: f64,
    tokens: ThemeTokens,
    measurer: &mut TextMeasurer,
) {
    if node.fixed_w.is_some() && node.fixed_h.is_some() {
        return;
    }
    let (natural_w, mut natural_h, _) = measure_solid_bounds(node, &node.label, tokens, measurer);
    if node.fixed_w.is_none() && natural_w + 1e-6 < target_floor {
        node.fixed_w = Some(target_floor);
        let (_, remeasured_h, _) = measure_solid_bounds(node, &node.label, tokens, measurer);
        natural_h = remeasured_h;
    }
    if node.fixed_h.is_none() && natural_h + 1e-6 < target_floor {
        node.fixed_h = Some(target_floor);
    }
}

fn prepare_wire_diagram(
    diagram: &ResolvedDiagram,
    fonts: &FontRegistry,
    unit_f: f64,
    synthesize_required_markers: bool,
) -> Result<(ResolvedDiagram, bool), CompileError> {
    let mut measurer = TextMeasurer::new(fonts).map_err(CompileError::Font)?;
    let tokens = ThemeTokens::for_theme(diagram.theme);
    let target_floor = if diagram.units == "pt" { 33.0 } else { 44.0 };
    let mut prepared = diagram.clone();
    let mut synthesized_required = false;

    for node in &mut prepared.nodes {
        match node.kind {
            NodeKind::Screen => {
                if let Some(Value::Str(device)) = node.extra_args.get("device")
                    && let Some((preset_w, preset_h)) = screen_preset(device)
                {
                    if node.fixed_w.is_none() {
                        node.fixed_w = Some(preset_w * unit_f);
                    }
                    if node.fixed_h.is_none() {
                        node.fixed_h = Some(preset_h * unit_f);
                    }
                }
            }
            NodeKind::Modal => {
                if node.label.is_empty()
                    && let Some(Value::Str(title)) = node.extra_args.get("title")
                    && !title.is_empty()
                {
                    node.label = title.clone();
                }
            }
            NodeKind::Header => {
                if node.font_size.is_none()
                    && let Some(Value::Number(level)) = node.extra_args.get("level")
                {
                    node.font_size = Some(header_font_size(*level, unit_f));
                }
            }
            NodeKind::Nav => {
                // A positional heading comes first, then every item in declared order.
                if let Some(Value::List(items)) = node.extra_args.get("items") {
                    let mut labels: Vec<&str> = items
                        .iter()
                        .filter_map(|v| match v {
                            Value::Str(s) => Some(s.as_str()),
                            _ => None,
                        })
                        .collect();
                    if !labels.is_empty() {
                        let sep = match node.extra_args.get("orientation") {
                            Some(Value::Str(o)) if o == "vertical" => "\n",
                            _ => " · ",
                        };
                        if !node.label.is_empty() {
                            labels.insert(0, node.label.as_str());
                        }
                        node.label = labels.join(sep);
                    }
                }
            }
            NodeKind::FormField => {
                if node.sublabel.is_none()
                    && let Some(Value::Str(placeholder)) = node.extra_args.get("placeholder")
                    && !placeholder.is_empty()
                {
                    node.sublabel = Some(placeholder.clone());
                }
                if node.fixed_h.is_some() && node.pad.is_none() {
                    node.pad = Some(6.0 * unit_f);
                }
                if synthesize_required_markers
                    && node.extra_args.get("required") == Some(&Value::Bool(true))
                    && !node.label.is_empty()
                    && !has_required_marker(&node.label, node.sublabel.as_deref())
                {
                    let candidate = format!("{} *", node.label);
                    let fits = if node.fixed_w.is_none() && node.fixed_h.is_none() {
                        true
                    } else {
                        let (_, _, orig_lines) =
                            measure_solid_bounds(node, &node.label, tokens, &mut measurer);
                        let (cw, ch, cand_lines) =
                            measure_solid_bounds(node, &candidate, tokens, &mut measurer);
                        cand_lines <= orig_lines
                            && node.fixed_w.is_none_or(|fw| cw <= fw)
                            && node.fixed_h.is_none_or(|fh| ch <= fh)
                    };
                    if fits {
                        node.label = candidate;
                        synthesized_required = true;
                    }
                }
                apply_interactive_target_floor(node, target_floor, tokens, &mut measurer);
            }
            NodeKind::Btn => {
                apply_interactive_target_floor(node, target_floor, tokens, &mut measurer);
            }
            _ => {}
        }
    }
    Ok((prepared, synthesized_required))
}

fn enclosing_wire_container<'a>(
    node_id: &str,
    node_map: &BTreeMap<&'a str, &'a SceneNode>,
) -> Option<&'a SceneNode> {
    let mut cursor = node_map.get(node_id)?.parent_id.as_deref();
    let mut visited = BTreeSet::new();
    visited.insert(node_id);
    while let Some(parent_id) = cursor {
        if !visited.insert(parent_id) {
            return None;
        }
        let parent = node_map.get(parent_id)?;
        if matches!(parent.kind, NodeKind::Screen | NodeKind::Modal) {
            return Some(*parent);
        }
        cursor = parent.parent_id.as_deref();
    }
    None
}

fn canonical_pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_owned(), b.to_owned())
    } else {
        (b.to_owned(), a.to_owned())
    }
}

struct VisualRow<'a> {
    anchor_y0: f64,
    anchor_y1: f64,
    anchor_cy: f64,
    members: Vec<&'a SceneNode>,
}

fn compute_reading_ranks<'a>(nodes: &[&'a SceneNode], band_tol: f64) -> BTreeMap<&'a str, usize> {
    let mut sorted: Vec<&'a SceneNode> = nodes.to_vec();
    sorted.sort_by(|a, b| {
        let a_cy = (a.rect.y0 + a.rect.y1) * 0.5;
        let b_cy = (b.rect.y0 + b.rect.y1) * 0.5;
        a_cy.total_cmp(&b_cy)
            .then_with(|| a.rect.y0.total_cmp(&b.rect.y0))
            .then_with(|| a.rect.x0.total_cmp(&b.rect.x0))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut rows: Vec<VisualRow<'a>> = Vec::new();
    for node in sorted {
        let y0 = node.rect.y0;
        let y1 = node.rect.y1;
        let cy = (y0 + y1) * 0.5;
        let joins_current = rows.last().is_some_and(|row| {
            let overlaps_y = y0 < row.anchor_y1 && row.anchor_y0 < y1;
            let aligned = (cy - row.anchor_cy).abs() <= band_tol
                || (y0 - row.anchor_y0).abs() <= band_tol
                || (y1 - row.anchor_y1).abs() <= band_tol;
            overlaps_y && aligned
        });
        if joins_current {
            if let Some(last) = rows.last_mut() {
                last.members.push(node);
            }
        } else {
            rows.push(VisualRow {
                anchor_y0: y0,
                anchor_y1: y1,
                anchor_cy: cy,
                members: vec![node],
            });
        }
    }

    let mut ranks: BTreeMap<&'a str, usize> = BTreeMap::new();
    let mut rank = 0usize;
    for row in &mut rows {
        row.members.sort_by(|a, b| {
            a.rect
                .x0
                .total_cmp(&b.rect.x0)
                .then_with(|| a.id.cmp(&b.id))
        });
        for node in &row.members {
            ranks.insert(node.id.as_str(), rank);
            rank += 1;
        }
    }
    ranks
}

fn focus_inversions(
    group: &[(f64, &SceneNode)],
    reading_rank: &BTreeMap<&str, usize>,
    scope_desc: &str,
) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    for pair in group.windows(2) {
        let (prev_fo, prev) = pair[0];
        let (curr_fo, curr) = pair[1];
        if (curr_fo - prev_fo).abs() <= FOCUS_EPS {
            continue;
        }
        let prev_rank = reading_rank.get(prev.id.as_str()).copied().unwrap_or(0);
        let curr_rank = reading_rank.get(curr.id.as_str()).copied().unwrap_or(0);
        if curr_rank < prev_rank {
            out.push(Diagnostic {
                code: DiagnosticCode::Alignment,
                severity: Severity::Warning,
                target: Some(curr.id.clone()),
                location: Some(Location {
                    page: None,
                    line: line_opt(&curr.provenance),
                    bbox: Some(bbox_of(curr.rect)),
                }),
                message: format!(
                    "focus_order inversion in {scope_desc}: `{}` (focus_order={curr_fo}) precedes `{}` (focus_order={prev_fo}) in reading order.",
                    curr.id, prev.id
                ),
                measured: Some(curr_fo),
                limit: Some(prev_fo),
                hint: Some(String::from(
                    "Order focus_order top-to-bottom, left-to-right, or pane by pane for side-by-side groups.",
                )),
            });
        }
    }
    out
}

/// The ancestor of `node_id` (possibly itself) whose parent is `container_id`.
fn child_block_of<'a>(
    node_id: &'a str,
    container_id: &str,
    node_map: &BTreeMap<&'a str, &'a SceneNode>,
) -> Option<&'a str> {
    let mut cursor = node_id;
    let mut visited = BTreeSet::new();
    loop {
        if !visited.insert(cursor) {
            return None;
        }
        let parent = node_map.get(cursor)?.parent_id.as_deref()?;
        if parent == container_id {
            return Some(cursor);
        }
        cursor = node_map.get(parent).map(|n| n.id.as_str())?;
    }
}

/// Pane-by-pane reading order: rank the child blocks of `container_id` holding focusable
/// members row-first, then recurse into each block. `None` when sibling blocks overlap,
/// because overlapping panes have no coherent block order.
fn grouped_reading_ranks<'a>(
    container_id: &str,
    members: &[&'a SceneNode],
    node_map: &BTreeMap<&'a str, &'a SceneNode>,
    band_tol: f64,
    depth: usize,
) -> Option<BTreeMap<&'a str, usize>> {
    if depth > 32 {
        return None;
    }
    let mut blocks: BTreeMap<&'a str, Vec<&'a SceneNode>> = BTreeMap::new();
    for member in members {
        let block = child_block_of(member.id.as_str(), container_id, node_map)?;
        blocks.entry(block).or_default().push(*member);
    }
    let units: Vec<&'a SceneNode> = blocks
        .keys()
        .map(|id| node_map.get(id).copied())
        .collect::<Option<_>>()?;
    for (i, a) in units.iter().enumerate() {
        if !rect_is_valid(a.rect) {
            return None;
        }
        for b in &units[i + 1..] {
            if a.rect.intersection_area(&b.rect) > OVERLAP_EPS_AREA {
                return None;
            }
        }
    }
    let unit_rank = compute_reading_ranks(&units, band_tol);
    let mut ordered: Vec<&'a SceneNode> = units;
    ordered.sort_by_key(|u| unit_rank.get(u.id.as_str()).copied().unwrap_or(usize::MAX));
    let mut ranks = BTreeMap::new();
    for unit in ordered {
        let inner = &blocks[unit.id.as_str()];
        if inner.len() == 1 && inner[0].id == unit.id {
            let next = ranks.len();
            ranks.insert(unit.id.as_str(), next);
            continue;
        }
        let sub = grouped_reading_ranks(&unit.id, inner, node_map, band_tol, depth + 1)?;
        let mut sub: Vec<(&'a str, usize)> = sub.into_iter().collect();
        sub.sort_by_key(|(_, r)| *r);
        for (id, _) in sub {
            let next = ranks.len();
            ranks.insert(id, next);
        }
    }
    Some(ranks)
}

fn diagnostics_for_fixed_container_clipping(prepared: &ResolvedDiagram) -> Vec<Diagnostic> {
    let mut node_map: BTreeMap<&str, &ResolvedNode> = BTreeMap::new();
    let mut effective_parent: BTreeMap<&str, Option<&str>> = BTreeMap::new();
    for node in &prepared.nodes {
        node_map.insert(node.id.as_str(), node);
        effective_parent.insert(node.id.as_str(), node.parent_id.as_deref());
    }
    for constraint in &prepared.constraints {
        if let ConstraintOp::Inside { target, .. } = &constraint.op
            && let Some(slot) = effective_parent.get_mut(constraint.node_id.as_str())
            && slot.is_none()
        {
            *slot = Some(target.as_str());
        }
    }

    let mut nodes_sorted: Vec<&ResolvedNode> = prepared.nodes.iter().collect();
    nodes_sorted.sort_by(|a, b| a.id.cmp(&b.id));

    let mut diagnostics = Vec::new();
    for child in nodes_sorted {
        let mut cursor = effective_parent.get(child.id.as_str()).copied().flatten();
        let mut visited = BTreeSet::new();
        visited.insert(child.id.as_str());
        while let Some(anc_id) = cursor {
            if !visited.insert(anc_id) {
                break;
            }
            let Some(anc) = node_map.get(anc_id).copied() else {
                break;
            };
            if matches!(anc.kind, NodeKind::Screen | NodeKind::Modal) {
                let over_w = match (child.fixed_w, anc.fixed_w) {
                    (Some(cw), Some(aw)) if cw > aw + 1e-6 => Some((cw, aw)),
                    _ => None,
                };
                let over_h = match (child.fixed_h, anc.fixed_h) {
                    (Some(ch), Some(ah)) if ch > ah + 1e-6 => Some((ch, ah)),
                    _ => None,
                };
                if over_w.is_some() || over_h.is_some() {
                    let (desc, measured, limit) = match (over_w, over_h) {
                        (Some((cw, aw)), Some((ch, ah))) => {
                            let (m, l) = if (cw - aw) >= (ch - ah) {
                                (cw, aw)
                            } else {
                                (ch, ah)
                            };
                            (
                                format!(
                                    "width {cw:.1} > {aw:.1} and height {ch:.1} > {ah:.1} {}",
                                    prepared.units
                                ),
                                m,
                                l,
                            )
                        }
                        (Some((cw, aw)), None) => (
                            format!("width {cw:.1} exceeds {aw:.1} {}", prepared.units),
                            cw,
                            aw,
                        ),
                        (None, Some((ch, ah))) => (
                            format!("height {ch:.1} exceeds {ah:.1} {}", prepared.units),
                            ch,
                            ah,
                        ),
                        (None, None) => unreachable!(),
                    };
                    diagnostics.push(Diagnostic {
                        code: DiagnosticCode::Clipping,
                        severity: Severity::Error,
                        target: Some(child.id.clone()),
                        location: Some(Location {
                            page: None,
                            line: line_opt(&child.provenance),
                            bbox: None,
                        }),
                        message: format!(
                            "Node `{}` fixed {desc} of enclosing {} `{}`.",
                            child.id,
                            anc.kind.as_str(),
                            anc.id
                        ),
                        measured: Some(measured),
                        limit: Some(limit),
                        hint: Some(format!(
                            "Reduce `{}` dimensions to fit inside {} `{}` or enlarge `{}`.",
                            child.id,
                            anc.kind.as_str(),
                            anc.id,
                            anc.id
                        )),
                    });
                    break;
                }
            }
            cursor = effective_parent.get(anc_id).copied().flatten();
        }
    }
    diagnostics
}

fn append_wire_lints(
    diagram: &ResolvedDiagram,
    scene: &Scene2D,
    unit_f: f64,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let target_floor = if diagram.units == "pt" { 33.0 } else { 44.0 };
    let min_gap = 8.0 * unit_f;
    let band_tol = 8.0 * unit_f;

    let mut nodes_sorted: Vec<&SceneNode> = scene.nodes.iter().collect();
    nodes_sorted.sort_by(|a, b| a.id.cmp(&b.id));

    let node_map: BTreeMap<&str, &SceneNode> =
        nodes_sorted.iter().map(|n| (n.id.as_str(), *n)).collect();
    let resolved_map: BTreeMap<&str, &ResolvedNode> =
        diagram.nodes.iter().map(|n| (n.id.as_str(), n)).collect();

    // 1. Layer 1 interactive target minimum hit-area (Clearance) and container containment (Clipping).
    for node in &nodes_sorted {
        if !rect_is_valid(node.rect) {
            continue;
        }
        let line = line_opt(&node.provenance);
        let bbox = Some(bbox_of(node.rect));

        if is_interactive(node.kind) {
            let w = node.rect.width();
            let h = node.rect.height();
            if w + 1e-6 < target_floor || h + 1e-6 < target_floor {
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
                        "Interactive {} `{}` is {w:.1}x{h:.1} {}, below minimum touch target {target_floor:.0}x{target_floor:.0} {}.",
                        node.kind.as_str(),
                        node.id,
                        diagram.units,
                        diagram.units
                    ),
                    measured: Some(w.min(h)),
                    limit: Some(target_floor),
                    hint: Some(format!(
                        "Increase width and height to at least {target_floor:.0} {} (or omit fixed size for auto-sizing).",
                        diagram.units
                    )),
                });
            }
        }

        if let Some(container) = enclosing_wire_container(&node.id, &node_map)
            && rect_is_valid(container.rect)
        {
            let overflow = Rect2D::overflow_amount(node.rect, container.rect);
            if overflow > CLIPPING_EPS {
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
                        "Node `{}` extends {overflow:.1} {} outside enclosing {} `{}`.",
                        node.id,
                        diagram.units,
                        container.kind.as_str(),
                        container.id
                    ),
                    measured: Some(overflow),
                    limit: Some(CLIPPING_EPS),
                    hint: Some(format!(
                        "Move or resize `{}` inside {} `{}` or enlarge `{}`.",
                        node.id,
                        container.kind.as_str(),
                        container.id,
                        container.id
                    )),
                });
            }
        }
    }

    // 2. Layer 2 focus_order duplicates and deterministic reading-order inversions (Alignment).
    let mut focus_groups: BTreeMap<Option<String>, Vec<(f64, &SceneNode)>> = BTreeMap::new();
    for node in &nodes_sorted {
        if !is_focusable(node.kind) || !rect_is_valid(node.rect) {
            continue;
        }
        let Some(resolved) = resolved_map.get(node.id.as_str()) else {
            continue;
        };
        let Some(Value::Number(fo)) = resolved.extra_args.get("focus_order") else {
            continue;
        };
        if !fo.is_finite() {
            continue;
        }
        let scope = enclosing_wire_container(&node.id, &node_map).map(|c| c.id.clone());
        focus_groups.entry(scope).or_default().push((*fo, *node));
    }

    for (scope, mut group) in focus_groups {
        let scope_nodes: Vec<&SceneNode> = group.iter().map(|(_, node)| *node).collect();
        let flat_rank = compute_reading_ranks(&scope_nodes, band_tol);
        let pane_rank = scope.as_deref().and_then(|scope_id| {
            grouped_reading_ranks(scope_id, &scope_nodes, &node_map, band_tol, 0)
        });

        group.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.id.cmp(&b.1.id)));
        let scope_desc = scope
            .as_deref()
            .map_or_else(|| String::from("root"), |id| format!("`{id}`"));
        // Duplicates are checked across the whole screen or modal scope.
        for pair in group.windows(2) {
            let (prev_fo, prev) = pair[0];
            let (curr_fo, curr) = pair[1];
            if (curr_fo - prev_fo).abs() <= FOCUS_EPS {
                let line = prev.provenance.span.line.max(curr.provenance.span.line);
                diagnostics.push(Diagnostic {
                    code: DiagnosticCode::Alignment,
                    severity: Severity::Warning,
                    target: Some(format!("{} <-> {}", prev.id, curr.id)),
                    location: Some(Location {
                        page: None,
                        line: (line > 0).then_some(line),
                        bbox: Some(bbox_of(curr.rect)),
                    }),
                    message: format!(
                        "Duplicate focus_order {curr_fo} on `{}` and `{}` within {scope_desc}.",
                        prev.id, curr.id
                    ),
                    measured: Some(curr_fo),
                    limit: None,
                    hint: Some(String::from(
                        "Assign unique sequential focus_order values within each screen or modal.",
                    )),
                });
            }
        }
        // Accept either a coherent row-first traversal or a pane-by-pane traversal of
        // non-overlapping sibling groups. Otherwise report the smaller set of inversions.
        let flat = focus_inversions(&group, &flat_rank, &scope_desc);
        let inversions = match pane_rank.map(|ranks| focus_inversions(&group, &ranks, &scope_desc))
        {
            Some(panes) if panes.len() < flat.len() => panes,
            _ => flat,
        };
        diagnostics.extend(inversions);
    }

    // 3. Layer 2 adjacent interactive target gap < 8 px / 6 pt within the same wire container
    //    scope (NearGap, replacing any matching generic NearGap diagnostic).
    let mut scoped_targets: BTreeMap<Option<&str>, Vec<&SceneNode>> = BTreeMap::new();
    for node in &nodes_sorted {
        if is_interactive(node.kind) && rect_is_valid(node.rect) {
            let scope = enclosing_wire_container(&node.id, &node_map).map(|c| c.id.as_str());
            scoped_targets.entry(scope).or_default().push(*node);
        }
    }

    let mut replaced_near_gap_pairs: BTreeSet<(String, String)> = BTreeSet::new();
    let mut wire_near_gaps: Vec<Diagnostic> = Vec::new();
    for group in scoped_targets.into_values() {
        for i in 0..group.len() {
            for j in (i + 1)..group.len() {
                let a = group[i];
                let b = group[j];
                if a.rect.intersection_area(&b.rect) > OVERLAP_EPS_AREA {
                    continue;
                }
                let dx = (b.rect.x0 - a.rect.x1).max(a.rect.x0 - b.rect.x1).max(0.0);
                let dy = (b.rect.y0 - a.rect.y1).max(a.rect.y0 - b.rect.y1).max(0.0);
                let gap = dx.hypot(dy);
                if gap >= 0.0 && gap + 1e-6 < min_gap {
                    let (first, second) = canonical_pair(&a.id, &b.id);
                    if replaced_near_gap_pairs.insert((first.clone(), second.clone())) {
                        let line = a.provenance.span.line.max(b.provenance.span.line);
                        wire_near_gaps.push(Diagnostic {
                            code: DiagnosticCode::NearGap,
                            severity: Severity::Warning,
                            target: Some(format!("{first} <-> {second}")),
                            location: Some(Location {
                                page: None,
                                line: (line > 0).then_some(line),
                                bbox: Some(bbox_of(a.rect)),
                            }),
                            message: format!(
                                "Adjacent interactive targets `{first}` and `{second}` are separated by {gap:.2} {}, below recommended minimum {min_gap:.1} {}.",
                                diagram.units, diagram.units
                            ),
                            measured: Some(gap),
                            limit: Some(min_gap),
                            hint: Some(format!(
                                "Widen spacing between interactive targets to at least {min_gap:.1} {}.",
                                diagram.units
                            )),
                        });
                    }
                }
            }
        }
    }

    if !replaced_near_gap_pairs.is_empty() {
        diagnostics.retain(|diag| {
            if diag.code != DiagnosticCode::NearGap {
                return true;
            }
            let Some(target) = diag.target.as_deref() else {
                return true;
            };
            let Some((lhs, rhs)) = target.split_once(" <-> ") else {
                return true;
            };
            !replaced_near_gap_pairs.contains(&canonical_pair(lhs, rhs))
        });
        diagnostics.extend(wire_near_gaps);
    }
}

fn fit_error_count(diagnostics: &[Diagnostic]) -> usize {
    diagnostics
        .iter()
        .filter(|d| {
            d.severity == Severity::Error
                && matches!(
                    d.code,
                    DiagnosticCode::Overconstrained
                        | DiagnosticCode::Clipping
                        | DiagnosticCode::Overflow
                )
        })
        .count()
}

/// Resolve accepted wire arguments into final scene paint and presentation before lint:
/// button variant/disabled treatments, modal dismissibility, and a measured corner star for
/// every `required=true` field whose label still lacks one after layout. A required field
/// with no safe corner reports `OVERFLOW` rather than silently dropping the marker.
fn decorate_wire_scene(
    prepared: &ResolvedDiagram,
    scene: &mut Scene2D,
    ink: Option<&FontInkMeasurer>,
) -> Vec<Diagnostic> {
    let tokens = ThemeTokens::for_theme(scene.theme);
    let resolved: BTreeMap<&str, &ResolvedNode> =
        prepared.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let mut diagnostics = Vec::new();
    for node in &mut scene.nodes {
        let Some(src) = resolved.get(node.id.as_str()) else {
            continue;
        };
        match node.kind {
            NodeKind::Btn => {
                let variant = match src.extra_args.get("variant") {
                    Some(Value::Str(v)) => Some(v.as_str()),
                    _ => None,
                };
                let disabled = src.extra_args.get("disabled") == Some(&Value::Bool(true));
                node.set_button_style(tokens, variant, disabled);
            }
            NodeKind::Modal => {
                if let Some(Value::Bool(b)) = src.extra_args.get("dismissible") {
                    node.presentation.dismissible = Some(*b);
                }
            }
            NodeKind::FormField if has_required_marker(&src.label, src.sublabel.as_deref()) => {
                // Text shaping trims trailing spaces. Restore authored text where
                // shaping did not introduce a necessary line wrap.
                if node.label == src.label.trim_end() {
                    node.label.clone_from(&src.label);
                }
                if node.sublabel.as_deref() == src.sublabel.as_deref().map(str::trim_end) {
                    node.sublabel.clone_from(&src.sublabel);
                }
            }
            NodeKind::FormField if src.extra_args.get("required") == Some(&Value::Bool(true)) => {
                let Some(ink) = ink else {
                    continue;
                };
                node.presentation.required_marker = ink.required_marker(node);
                if node.presentation.required_marker.is_none() {
                    diagnostics.push(Diagnostic {
                        code: DiagnosticCode::Overflow,
                        severity: Severity::Error,
                        target: Some(format!("{}.required", node.id)),
                        location: Some(Location {
                            page: None,
                            line: line_opt(&node.provenance),
                            bbox: Some(bbox_of(node.rect)),
                        }),
                        message: format!(
                            "Required field `{}` has no room for its required marker clear of the text and border.",
                            node.id
                        ),
                        measured: None,
                        limit: None,
                        hint: Some(String::from(
                            "Increase the field width or height, or shorten its label or placeholder.",
                        )),
                    });
                }
            }
            _ => {}
        }
    }
    diagnostics
}

fn compile_wire_attempt(
    diagram: &ResolvedDiagram,
    prepared: &ResolvedDiagram,
    fonts: &FontRegistry,
    ink: Option<&FontInkMeasurer>,
    unit_f: f64,
) -> Result<(Option<Scene2D>, Vec<Diagnostic>), CompileError> {
    match compile_figure(prepared, fonts) {
        Ok(mut built) => {
            let marker_overflows = decorate_wire_scene(prepared, &mut built.scene, ink);
            let mut diagnostics = lint_figure_scene_with_fonts(
                diagram,
                &built.scene,
                &built.overflows,
                &built.edge_crossings,
                Some(fonts),
            );
            diagnostics.extend(marker_overflows);
            append_wire_lints(diagram, &built.scene, unit_f, &mut diagnostics);
            Ok((Some(built.scene), diagnostics))
        }
        Err(FigureBuildError::Overconstrained(conflicts)) => {
            let mut diagnostics = diagnostics_for_overconstrained(&conflicts);
            diagnostics.extend(diagnostics_for_dangling_endpoints(
                &diagram.dangling_endpoints,
            ));
            diagnostics.extend(diagnostics_for_fixed_container_clipping(prepared));
            Ok((None, diagnostics))
        }
        Err(FigureBuildError::Font(err)) => Err(CompileError::Font(err)),
        Err(FigureBuildError::RangeExceeded { message, span }) => {
            Err(CompileError::Sema(SemaError {
                message,
                span,
                hint: Some(String::from(
                    "Reduce node padding, font size, or label length so derived bounds stay within solver limits.",
                )),
            }))
        }
        Err(FigureBuildError::SolverInternal(msg)) => Err(CompileError::SolverInternal(msg)),
    }
}

/// Compiles a validated `pack("wire")` diagram.
pub fn compile_wire(
    diagram: ResolvedDiagram,
    fonts: &FontRegistry,
    cfg: CompileConfig,
) -> Result<CompileOutput, CompileError> {
    let unit_f = if diagram.units == "pt" { 0.75 } else { 1.0 };
    let ink = FontInkMeasurer::new(fonts).map_err(CompileError::Font)?;
    let (prepared, synthesized_required) = prepare_wire_diagram(&diagram, fonts, unit_f, true)?;
    let (mut scene, mut diagnostics) =
        compile_wire_attempt(&diagram, &prepared, fonts, Some(&ink), unit_f)?;

    if synthesized_required && fit_error_count(&diagnostics) > 0 {
        let (fallback_prepared, _) = prepare_wire_diagram(&diagram, fonts, unit_f, false)?;
        let (fb_scene, fb_diagnostics) =
            compile_wire_attempt(&diagram, &fallback_prepared, fonts, Some(&ink), unit_f)?;
        if fit_error_count(&fb_diagnostics) < fit_error_count(&diagnostics) {
            scene = fb_scene;
            diagnostics = fb_diagnostics;
        }
    }

    let report = build_lint_report(diagnostics, cfg.strict, cfg.elapsed_ms);
    Ok(CompileOutput {
        diagram,
        scene,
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
    fn recipe_pack_wire_is_clean_deterministic_and_round_trips() {
        let fonts = test_fonts();
        let topic = topic_reference("pack:wire").expect("pack:wire topic");
        let recipe = topic["recipe"].as_str().expect("pack:wire recipe");

        let out_a = compile_source(recipe, &fonts, CompileConfig::default())
            .expect("RECIPE_PACK_WIRE should compile");
        let out_b = compile_source(recipe, &fonts, CompileConfig::default())
            .expect("repeat compile should succeed");

        assert!(
            out_a.report.ok && out_a.report.is_clean(),
            "RECIPE_PACK_WIRE must have 0 errors and 0 warnings, got errors={:?} warnings={:?}",
            out_a.report.errors,
            out_a.report.warnings
        );
        assert_eq!(out_a.exit_code(), ExitCode::Success);

        let scene_a = out_a.scene.expect("scene present");
        let scene_b = out_b.scene.expect("scene present");

        let svg_a = render_svg(&scene_a);
        let svg_b = render_svg(&scene_b);
        assert_eq!(svg_a, svg_b, "SVG output must be byte-identical");

        let email_node = scene_a
            .nodes
            .iter()
            .find(|n| n.id == "email")
            .expect("email node present");
        assert_eq!(email_node.label, "Email *");

        let (png_a, w, h) = render_png_proof(&scene_a, &fonts, 480).expect("PNG proof renders");
        let (png_b, _, _) = render_png_proof(&scene_b, &fonts, 480).expect("PNG proof repeat");
        assert!(w > 0 && h > 0);
        assert_eq!(&png_a[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(png_a, png_b, "PNG output must be byte-identical");

        let dxf_a = render_dxf(&scene_a).expect("DXF renders");
        let dxf_b = render_dxf(&scene_b).expect("DXF repeat renders");
        assert_eq!(dxf_a, dxf_b, "DXF output must be byte-identical");
        let summary = parse_dxf_summary(&dxf_a).expect("DXF round-trip parses");
        assert_eq!(summary.acad_version, "AC1024");
        assert!(summary.entity_counts.values().sum::<usize>() > 0);
    }

    #[test]
    fn interactive_target_minimum_size_enforced_in_px_and_pt() {
        let fonts = test_fonts();

        let small_px = r#"
pack("wire")
units("px")
s = screen("App", device="mobile") {
    b = btn("X", w=32, h=28, pad=4)
    f = form_field("E", w=40, h=44, pad=4) | south_of(b, gap=16) | align_left(b)
}
"#;
        let out_px = compile_source(small_px, &fonts, CompileConfig::default())
            .expect("small px targets compile to lint report");
        assert_eq!(out_px.exit_code(), ExitCode::StrictLintFailure);
        let clearance_px: Vec<_> = out_px
            .report
            .errors
            .iter()
            .filter(|d| d.code == DiagnosticCode::Clearance && d.severity == Severity::Error)
            .filter_map(|d| d.target.as_deref())
            .collect();
        assert!(
            clearance_px.contains(&"b") && clearance_px.contains(&"f"),
            "expected Clearance errors for b and f, got {:?}",
            out_px.report.errors
        );

        let exact_px = r#"
pack("wire")
units("px")
s = screen("App", device="mobile") {
    b = btn("OK", w=44, h=44, pad=4)
    f = form_field("E", w=44, h=44, pad=4) | south_of(b, gap=16) | align_left(b)
}
"#;
        let out_exact_px = compile_source(exact_px, &fonts, CompileConfig::default())
            .expect("exact 44x44 px compiles");
        assert!(
            out_exact_px.report.is_clean(),
            "exact 44x44 px targets must be clean, got errors={:?} warnings={:?}",
            out_exact_px.report.errors,
            out_exact_px.report.warnings
        );

        let small_pt = r#"
pack("wire")
units("pt")
s = screen("App", device="mobile") {
    b = btn("X", w=32, h=33, pad=3)
    f = form_field("E", w=33, h=30, pad=3) | south_of(b, gap=12) | align_left(b)
}
"#;
        let out_pt = compile_source(small_pt, &fonts, CompileConfig::default())
            .expect("small pt targets compile to lint report");
        assert_eq!(out_pt.exit_code(), ExitCode::StrictLintFailure);
        let clearance_pt: Vec<_> = out_pt
            .report
            .errors
            .iter()
            .filter(|d| d.code == DiagnosticCode::Clearance && d.severity == Severity::Error)
            .filter_map(|d| d.target.as_deref())
            .collect();
        assert!(
            clearance_pt.contains(&"b") && clearance_pt.contains(&"f"),
            "expected Clearance errors for b and f in pt, got {:?}",
            out_pt.report.errors
        );

        let exact_pt = r#"
pack("wire")
units("pt")
s = screen("App", device="mobile") {
    b = btn("X", w=33, h=33, pad=3)
    f = form_field("E", w=33, h=33, pad=3) | south_of(b, gap=12) | align_left(b)
}
"#;
        let out_exact_pt = compile_source(exact_pt, &fonts, CompileConfig::default())
            .expect("exact 33x33 pt compiles");
        assert!(
            out_exact_pt.report.is_clean(),
            "exact 33x33 pt targets must be clean, got errors={:?} warnings={:?}",
            out_exact_pt.report.errors,
            out_exact_pt.report.warnings
        );
    }

    #[test]
    fn unsized_interactive_targets_auto_size_above_floor() {
        let fonts = test_fonts();
        for (units, floor) in [("px", 44.0), ("pt", 33.0)] {
            let src = format!(
                r#"
pack("wire")
units("{units}")
s = screen("Form", device="mobile") {{
    f = form_field("Name")
    b = btn("OK") | south_of(f, gap=16) | align_left(f)
}}
"#
            );
            let out = compile_source(&src, &fonts, CompileConfig::default())
                .expect("unsized interactive targets compile");
            assert!(
                out.report.is_clean(),
                "units={units} expected clean report, got errors={:?} warnings={:?}",
                out.report.errors,
                out.report.warnings
            );
            let scene = out.scene.expect("scene present");
            for id in ["b", "f"] {
                let node = scene
                    .nodes
                    .iter()
                    .find(|n| n.id == id)
                    .expect("node present");
                assert!(
                    node.rect.width() + 1e-6 >= floor && node.rect.height() + 1e-6 >= floor,
                    "units={units} node `{id}` size {}x{} < {floor}",
                    node.rect.width(),
                    node.rect.height()
                );
            }
        }
    }

    #[test]
    fn undersized_btn_emits_overflow_error() {
        let fonts = test_fonts();
        let src = r#"
pack("wire")
units("px")
s = screen("Overflow", device="mobile") {
    b = btn("Submit Registration Form Now", w=48, h=48)
}
"#;
        let out = compile_source(src, &fonts, CompileConfig::default())
            .expect("overflow case compiles to lint report");
        assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out.report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overflow
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("b")),
            "expected OVERFLOW error on btn `b`, got {:?}",
            out.report.errors
        );
    }

    #[test]
    fn focus_order_inversion_and_duplicates_warn_with_alignment() {
        let fonts = test_fonts();

        // Vertical inversion: bottom button has lower focus_order than top button.
        let vert_src = r#"
pack("wire")
units("px")
s = screen("Vert", device="mobile") {
    top_btn = btn("Top", w=120, h=48, focus_order=2)
    bot_btn = btn("Bottom", w=120, h=48, focus_order=1) | south_of(top_btn, gap=24) | align_left(top_btn)
}
"#;
        let out_vert = compile_source(vert_src, &fonts, CompileConfig::default())
            .expect("vertical inversion compiles");
        assert!(out_vert.report.ok, "Alignment is a warning, not an error");
        assert!(
            out_vert
                .report
                .warnings
                .iter()
                .any(|d| d.code == DiagnosticCode::Alignment
                    && d.severity == Severity::Warning
                    && d.target.as_deref() == Some("top_btn")
                    && d.message.contains("inversion")),
            "expected vertical focus_order inversion warning, got {:?}",
            out_vert.report.warnings
        );

        // Same-row horizontal inversion: right button focused before left button.
        let horiz_src = r#"
pack("wire")
units("px")
s = screen("Horiz", device="desktop") {
    left_btn = btn("Back", w=100, h=48, focus_order=2)
    right_btn = btn("Next", w=100, h=48, focus_order=1) | east_of(left_btn, gap=20) | align_top(left_btn)
}
"#;
        let out_horiz = compile_source(horiz_src, &fonts, CompileConfig::default())
            .expect("horizontal inversion compiles");
        assert!(out_horiz.report.ok);
        assert!(
            out_horiz
                .report
                .warnings
                .iter()
                .any(|d| d.code == DiagnosticCode::Alignment
                    && d.severity == Severity::Warning
                    && d.target.as_deref() == Some("left_btn")
                    && d.message.contains("inversion")),
            "expected horizontal focus_order inversion warning, got {:?}",
            out_horiz.report.warnings
        );

        // Duplicate focus_order within the same container scope.
        let dup_src = r#"
pack("wire")
units("px")
s = screen("Dup", device="mobile") {
    a = btn("First", w=120, h=48, focus_order=1)
    b = btn("Second", w=120, h=48, focus_order=1) | south_of(a, gap=16) | align_left(a)
}
"#;
        let out_dup = compile_source(dup_src, &fonts, CompileConfig::default())
            .expect("duplicate focus_order compiles");
        assert!(out_dup.report.ok);
        assert!(
            out_dup
                .report
                .warnings
                .iter()
                .any(|d| d.code == DiagnosticCode::Alignment
                    && d.severity == Severity::Warning
                    && d.message.contains("Duplicate focus_order")),
            "expected duplicate focus_order warning, got {:?}",
            out_dup.report.warnings
        );
    }

    #[test]
    fn adjacent_interactive_target_gap_warns_deduplicated_and_clears_at_floor() {
        let fonts = test_fonts();

        // 4 px gap overlaps both universal NEAR_GAP (0.1..6.0) and wire NEAR_GAP (< 8.0);
        // assert exactly one deduplicated diagnostic.
        let tight_px = r#"
pack("wire")
units("px")
s = screen("Tight", device="mobile") {
    a = btn("Cancel", w=100, h=48)
    b = btn("Save", w=100, h=48) | east_of(a, gap=4) | align_top(a)
}
"#;
        let out_tight =
            compile_source(tight_px, &fonts, CompileConfig::default()).expect("tight gap compiles");
        assert!(out_tight.report.ok);
        let gaps: Vec<_> = out_tight
            .report
            .warnings
            .iter()
            .filter(|d| d.code == DiagnosticCode::NearGap)
            .collect();
        assert_eq!(
            gaps.len(),
            1,
            "expected exactly one deduplicated NearGap warning for a <-> b, got {gaps:?}"
        );
        assert_eq!(gaps[0].target.as_deref(), Some("a <-> b"));

        // 7 px gap is outside universal NEAR_GAP (< 6.0) but caught by wire NEAR_GAP (< 8.0).
        let mid_px = r#"
pack("wire")
units("px")
s = screen("Mid", device="mobile") {
    a = btn("Cancel", w=100, h=48)
    b = btn("Save", w=100, h=48) | east_of(a, gap=7) | align_top(a)
}
"#;
        let out_mid =
            compile_source(mid_px, &fonts, CompileConfig::default()).expect("7px gap compiles");
        assert_eq!(
            out_mid
                .report
                .warnings
                .iter()
                .filter(|d| d.code == DiagnosticCode::NearGap)
                .count(),
            1
        );

        // 8 px gap is clean.
        let ok_px = r#"
pack("wire")
units("px")
s = screen("Ok", device="mobile") {
    a = btn("Cancel", w=100, h=48)
    b = btn("Save", w=100, h=48) | east_of(a, gap=8) | align_top(a)
}
"#;
        let out_ok =
            compile_source(ok_px, &fonts, CompileConfig::default()).expect("8px gap compiles");
        assert!(
            out_ok.report.is_clean(),
            "8px gap should be clean, got {:?}",
            out_ok.report
        );

        // pt units: 5 pt gap warns (< 6 pt), 6 pt gap is clean.
        let tight_pt = r#"
pack("wire")
units("pt")
s = screen("TightPt", device="mobile") {
    a = btn("Cancel", w=80, h=40)
    b = btn("Save", w=80, h=40) | east_of(a, gap=5) | align_top(a)
}
"#;
        let out_tight_pt =
            compile_source(tight_pt, &fonts, CompileConfig::default()).expect("5pt gap compiles");
        assert!(
            out_tight_pt.report.ok,
            "5pt gap should only warn, got errors={:?}",
            out_tight_pt.report.errors
        );
        assert_eq!(
            out_tight_pt
                .report
                .warnings
                .iter()
                .filter(|d| d.code == DiagnosticCode::NearGap)
                .count(),
            1
        );

        let ok_pt = r#"
pack("wire")
units("pt")
s = screen("OkPt", device="mobile") {
    a = btn("Cancel", w=80, h=40)
    b = btn("Save", w=80, h=40) | east_of(a, gap=6) | align_top(a)
}
"#;
        let out_ok_pt =
            compile_source(ok_pt, &fonts, CompileConfig::default()).expect("6pt gap compiles");
        assert!(
            out_ok_pt.report.is_clean(),
            "6pt gap should be clean, got {:?}",
            out_ok_pt.report
        );
    }

    #[test]
    fn nav_header_modal_and_screen_presets_lower_correctly() {
        let fonts = test_fonts();
        let src = r#"
pack("wire")
units("px")
mob = screen("Mobile", device="mobile") {
    h1 = header("Title 1", level=1)
    h2 = header("Title 2", level=2) | south_of(h1, gap=12) | align_left(h1)
    h3 = header("Title 3", level=3) | south_of(h2, gap=12) | align_left(h2)
    nav_h = nav(items=["Home", "Docs", "API"], orientation="horizontal") | south_of(h3, gap=12) | align_left(h3)
    nav_v = nav(items=["One", "Two"], orientation="vertical") | south_of(nav_h, gap=12) | align_left(nav_h)
    dlg = modal("Confirm", dismissible=true) | south_of(nav_v, gap=16) | align_left(nav_v) {
        ok = btn("Yes", w=80, h=44)
    }
}
tab = screen("Tablet", device="tablet") | east_of(mob, gap=48) | align_top(mob)
desk = screen("Desktop", device="desktop") | east_of(tab, gap=48) | align_top(tab)
"#;
        let out = compile_source(src, &fonts, CompileConfig::default())
            .expect("wire presets and components compile");
        assert!(
            out.report.is_clean(),
            "expected clean compile, got errors={:?} warnings={:?}",
            out.report.errors,
            out.report.warnings
        );
        let scene = out.scene.expect("scene present");
        let find = |id: &str| {
            scene
                .nodes
                .iter()
                .find(|n| n.id == id)
                .unwrap_or_else(|| panic!("missing node {id}"))
        };

        assert!((find("mob").rect.width() - 360.0).abs() < 1e-6);
        assert!((find("mob").rect.height() - 640.0).abs() < 1e-6);
        assert!((find("tab").rect.width() - 768.0).abs() < 1e-6);
        assert!((find("tab").rect.height() - 1024.0).abs() < 1e-6);
        assert!((find("desk").rect.width() - 1280.0).abs() < 1e-6);
        assert!((find("desk").rect.height() - 800.0).abs() < 1e-6);

        assert!((find("h1").font_size - 18.0).abs() < 1e-6);
        assert!((find("h2").font_size - 15.0).abs() < 1e-6);
        assert!((find("h3").font_size - 13.5).abs() < 1e-6);

        assert_eq!(find("nav_h").label, "Home · Docs · API");
        assert_eq!(find("nav_v").label, "One\nTwo");
        assert_eq!(find("ok").parent_id.as_deref(), Some("dlg"));
    }

    #[test]
    fn grouped_reading_ranks_orders_panes_and_rejects_overlapping_blocks() {
        use std::collections::BTreeMap;

        use sculta_core::lint::Rect2D;
        use sculta_scene2d::{NodeKind, SceneNode, SourceProvenance, ThemeId, ThemeTokens};

        use super::{compute_reading_ranks, grouped_reading_ranks};

        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let mk = |id: &str, kind: NodeKind, rect: Rect2D, parent: Option<&str>| SceneNode {
            presentation: Default::default(),
            id: id.to_owned(),
            kind,
            label: id.to_owned(),
            sublabel: None,
            rect,
            parent_id: parent.map(str::to_owned),
            z_order: 0,
            fill: kind.default_fill(tokens),
            stroke: kind.default_stroke(tokens),
            text_color: tokens.primary_ink,
            font_size: 12.0,
            radius: 0.0,
            dashed: false,
            ports: BTreeMap::new(),
            provenance: SourceProvenance::default(),
        };
        let build = |b_x0: f64| {
            vec![
                mk(
                    "s",
                    NodeKind::Screen,
                    Rect2D::new(0.0, 0.0, 400.0, 300.0),
                    None,
                ),
                mk(
                    "top",
                    NodeKind::Nav,
                    Rect2D::new(10.0, 10.0, 390.0, 50.0),
                    Some("s"),
                ),
                mk(
                    "a",
                    NodeKind::Group,
                    Rect2D::new(10.0, 60.0, 150.0, 290.0),
                    Some("s"),
                ),
                mk(
                    "a1",
                    NodeKind::Btn,
                    Rect2D::new(20.0, 80.0, 140.0, 124.0),
                    Some("a"),
                ),
                mk(
                    "a2",
                    NodeKind::Btn,
                    Rect2D::new(20.0, 140.0, 140.0, 184.0),
                    Some("a"),
                ),
                mk(
                    "b",
                    NodeKind::Group,
                    Rect2D::new(b_x0, 60.0, b_x0 + 140.0, 290.0),
                    Some("s"),
                ),
                mk(
                    "b1",
                    NodeKind::Btn,
                    Rect2D::new(b_x0 + 10.0, 80.0, b_x0 + 130.0, 124.0),
                    Some("b"),
                ),
            ]
        };
        let rank_of = |nodes: &[SceneNode]| {
            let map: BTreeMap<&str, &SceneNode> =
                nodes.iter().map(|n| (n.id.as_str(), n)).collect();
            let members: Vec<&SceneNode> = nodes
                .iter()
                .filter(|n| matches!(n.kind, NodeKind::Btn | NodeKind::Nav))
                .collect();
            let flat = compute_reading_ranks(&members, 8.0);
            let flat: Vec<&str> = {
                let mut v: Vec<(&str, usize)> = flat.into_iter().collect();
                v.sort_by_key(|(_, r)| *r);
                v.into_iter().map(|(id, _)| id).collect()
            };
            let panes = grouped_reading_ranks("s", &members, &map, 8.0, 0).map(|ranks| {
                let mut v: Vec<(&str, usize)> = ranks.into_iter().collect();
                v.sort_by_key(|(_, r)| *r);
                v.into_iter()
                    .map(|(id, _)| id.to_owned())
                    .collect::<Vec<_>>()
            });
            (
                flat.into_iter().map(str::to_owned).collect::<Vec<_>>(),
                panes,
            )
        };

        // Side-by-side panes: row-first interleaves, pane order finishes `a` before `b`.
        let apart = build(170.0);
        let (flat, panes) = rank_of(&apart);
        assert_eq!(flat, ["top", "a1", "b1", "a2"]);
        assert_eq!(panes.expect("coherent panes"), ["top", "a1", "a2", "b1"]);

        // Overlapping sibling blocks have no coherent pane order.
        let overlapping = build(120.0);
        assert!(rank_of(&overlapping).1.is_none());
    }

    #[test]
    fn child_outside_screen_and_modal_emits_clipping_error() {
        use std::collections::BTreeMap;

        use sculta_core::lint::Rect2D;
        use sculta_scene2d::{
            NodeKind, Scene2D, SceneNode, SourceProvenance, ThemeId, ThemeTokens,
        };

        use super::append_wire_lints;
        use crate::parser::parse;
        use crate::sema::analyze;

        let src = r#"
pack("wire")
units("px")
s = screen("App", device="mobile") {
    m = modal("Dialog") {
        b = btn("OK", w=80, h=44)
    }
}
"#;
        let diagram = analyze(&parse(src).expect("parse")).expect("sema");
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let mk = |id: &str, kind: NodeKind, rect: Rect2D, parent: Option<&str>| SceneNode {
            presentation: Default::default(),
            id: id.to_owned(),
            kind,
            label: id.to_owned(),
            sublabel: None,
            rect,
            parent_id: parent.map(str::to_owned),
            z_order: 0,
            fill: kind.default_fill(tokens),
            stroke: kind.default_stroke(tokens),
            text_color: tokens.primary_ink,
            font_size: 12.0,
            radius: 0.0,
            dashed: false,
            ports: BTreeMap::new(),
            provenance: SourceProvenance::default(),
        };
        let scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 500.0,
            height: 500.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![
                mk(
                    "s",
                    NodeKind::Screen,
                    Rect2D::new(20.0, 20.0, 220.0, 320.0),
                    None,
                ),
                // Modal extends past screen's right edge (260 > 220).
                mk(
                    "m",
                    NodeKind::Modal,
                    Rect2D::new(40.0, 60.0, 260.0, 180.0),
                    Some("s"),
                ),
                // Button extends past modal's bottom edge (200 > 180).
                mk(
                    "b",
                    NodeKind::Btn,
                    Rect2D::new(60.0, 150.0, 140.0, 200.0),
                    Some("m"),
                ),
            ],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };

        let mut diags = Vec::new();
        append_wire_lints(&diagram, &scene, 1.0, &mut diags);

        let clipped: Vec<_> = diags
            .iter()
            .filter(|d| d.code == DiagnosticCode::Clipping && d.severity == Severity::Error)
            .filter_map(|d| d.target.as_deref())
            .collect();
        assert!(
            clipped.contains(&"m") && clipped.contains(&"b"),
            "expected Clipping errors for modal `m` outside `s` and btn `b` outside `m`, got {diags:?}"
        );
    }

    #[test]
    fn overconstrained_wire_returns_ok_without_scene_and_exit_3() {
        let fonts = test_fonts();
        let src = r#"
pack("wire")
units("px")
s = screen("Conflict", device="mobile") {
    a = btn("Alpha", w=120, h=48)
    b = btn("Beta", w=120, h=48) | east_of(a, gap=20) | west_of(a, gap=20)
}
"#;
        let out = compile_source(src, &fonts, CompileConfig::default())
            .expect("overconstrained should return CompileOutput, not Err");
        assert!(out.scene.is_none());
        assert!(!out.report.ok);
        assert!(out.report.strict_failed);
        assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out.report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overconstrained),
            "expected OVERCONSTRAINED error, got {:?}",
            out.report.errors
        );
    }

    #[test]
    fn c2_measurement_backed_floor_covers_unsized_variants_without_overflow() {
        let fonts = test_fonts();

        for (units, floor) in [("px", 44.0), ("pt", 33.0)] {
            let src = format!(
                r#"
pack("wire")
units("{units}")
a = form_field(placeholder="Name")
b = btn() | south_of(a, gap=16) | align_left(a)
c = form_field() | south_of(b, gap=16) | align_left(b)
d = btn("OK", pad=4) | south_of(c, gap=16) | align_left(c)
e = btn("OK", font_size=10) | south_of(d, gap=16) | align_left(d)
f = btn("OK", w=60) | south_of(e, gap=16) | align_left(e)
g = btn("Submit complete registration details now", w=120) | south_of(f, gap=16) | align_left(f)
h = btn("Line 1\nLine 2\nLine 3\nLine 4") | south_of(g, gap=16) | align_left(g)
p_tight = btn("Authored Padding Width Check", pad=4) | east_of(a, gap=24) | align_top(a)
p_default = btn("Authored Padding Width Check") | south_of(p_tight, gap=16) | align_left(p_tight)
"#
            );
            let out = compile_source(&src, &fonts, CompileConfig::default())
                .expect("C2 variants should compile");
            assert!(
                out.report.is_clean(),
                "units={units} expected 0 errors and 0 warnings, got errors={:?} warnings={:?}",
                out.report.errors,
                out.report.warnings
            );

            let scene = out.scene.expect("scene present");
            let find = |id: &str| {
                scene
                    .nodes
                    .iter()
                    .find(|n| n.id == id)
                    .unwrap_or_else(|| panic!("missing node `{id}`"))
            };

            for id in [
                "a",
                "b",
                "c",
                "d",
                "e",
                "f",
                "g",
                "h",
                "p_tight",
                "p_default",
            ] {
                let node = find(id);
                assert!(
                    node.rect.width() + 1e-6 >= floor && node.rect.height() + 1e-6 >= floor,
                    "units={units} node `{id}` size {:.2}x{:.2} fell below floor {floor}",
                    node.rect.width(),
                    node.rect.height()
                );
            }

            // Width-only short button honors authored width and floors height.
            assert!((find("f").rect.width() - 60.0).abs() < 1e-6);
            // Wrapped multiline and tall labels grow freely above the floor.
            assert!(
                find("g").rect.height() > floor + 1.0,
                "units={units} wrapped multiline button `g` should grow taller than {floor}, got {}",
                find("g").rect.height()
            );
            assert!(
                find("h").rect.height() > floor + 10.0,
                "units={units} tall multiline button `h` should grow freely, got {}",
                find("h").rect.height()
            );
            // Authored pad=4 is preserved (narrower than default pad_x by 2 * (pad_x - 4)).
            let default_pad_x =
                sculta_scene2d::ThemeTokens::for_theme(sculta_scene2d::ThemeId::CleanLight).pad_x;
            let expected_diff = 2.0 * (default_pad_x - 4.0);
            let width_diff = find("p_default").rect.width() - find("p_tight").rect.width();
            assert!(
                (width_diff - expected_diff).abs() < 1e-3,
                "units={units} expected authored pad=4 to be preserved (width diff ~{expected_diff}), got {width_diff}"
            );
        }

        // Explicitly small width-only or height-only targets still emit strict CLEARANCE.
        let small_explicit = r#"
pack("wire")
units("px")
a = btn("X", w=32, pad=4)
b = btn("X", h=28, pad=4) | south_of(a, gap=16) | align_left(a)
"#;
        let out_small = compile_source(small_explicit, &fonts, CompileConfig::default())
            .expect("explicit small targets compile to report");
        assert_eq!(out_small.exit_code(), ExitCode::StrictLintFailure);
        let clearance_ids: Vec<_> = out_small
            .report
            .errors
            .iter()
            .filter(|d| d.code == DiagnosticCode::Clearance && d.severity == Severity::Error)
            .filter_map(|d| d.target.as_deref())
            .collect();
        assert!(
            clearance_ids.contains(&"a") && clearance_ids.contains(&"b"),
            "expected strict CLEARANCE for explicit small `a` and `b`, got {:?}",
            out_small.report.errors
        );

        // Empty font registry propagates CompileError::Font cleanly without panicking.
        let empty_fonts = FontRegistry::from_slices::<_, &[u8]>([]);
        let err = compile_source(
            "pack(\"wire\")\na = btn(\"OK\")",
            &empty_fonts,
            CompileConfig::default(),
        )
        .expect_err("empty fonts must return CompileError::Font");
        assert!(
            matches!(err, crate::compile::CompileError::Font(_)),
            "expected CompileError::Font, got {err:?}"
        );
    }

    #[test]
    fn c4_p2_2_touching_cross_group_near_gap_replaces_generic_hint_and_respects_scopes() {
        let fonts = test_fonts();

        // Check 0, 4, 6, 7, 8 px and 0, 5, 6 pt across horizontal/vertical and reversed IDs.
        type GapCase = (&'static str, f64, &'static [(f64, bool)]);
        let cases: &[GapCase] = &[
            (
                "px",
                8.0,
                &[
                    (0.0, true),
                    (4.0, true),
                    (6.0, true),
                    (7.0, true),
                    (8.0, false),
                ],
            ),
            ("pt", 6.0, &[(0.0, true), (5.0, true), (6.0, false)]),
        ];
        for &(units, limit, gaps) in cases {
            for &(gap, should_warn) in gaps {
                for (dir, align) in [("east_of", "align_top"), ("south_of", "align_left")] {
                    for (first_id, second_id) in [("a", "b"), ("z_btn", "a_btn")] {
                        let expected_target = if first_id <= second_id {
                            format!("{first_id} <-> {second_id}")
                        } else {
                            format!("{second_id} <-> {first_id}")
                        };
                        let src = format!(
                            r#"
pack("wire")
units("{units}")
{first_id} = btn("First", w=80, h=48)
{second_id} = btn("Second", w=80, h=48) | {dir}({first_id}, gap={gap}) | {align}({first_id})
"#
                        );
                        let out = compile_source(&src, &fonts, CompileConfig::default())
                            .expect("gap case should compile");
                        assert!(
                            out.report.ok,
                            "units={units} gap={gap} dir={dir} expected no errors, got {:?}",
                            out.report.errors
                        );
                        let near_gaps: Vec<_> = out
                            .report
                            .warnings
                            .iter()
                            .filter(|d| d.code == DiagnosticCode::NearGap)
                            .collect();
                        if should_warn {
                            assert_eq!(
                                near_gaps.len(),
                                1,
                                "units={units} gap={gap} dir={dir} ids=({first_id},{second_id}) expected 1 NearGap, got {near_gaps:?}"
                            );
                            let diag = near_gaps[0];
                            assert_eq!(diag.target.as_deref(), Some(expected_target.as_str()));
                            assert!(
                                (diag.measured.unwrap_or(-1.0) - gap).abs() < 1e-3,
                                "expected measured={gap}, got {:?}",
                                diag.measured
                            );
                            assert_eq!(diag.limit, Some(limit));
                            let hint = diag.hint.as_deref().unwrap_or("");
                            assert!(
                                hint.contains(&format!("{limit:.1} {units}"))
                                    && !hint.contains("flush-align"),
                                "expected wire hint with {limit:.1} {units}, got `{hint}`"
                            );
                        } else {
                            assert!(
                                near_gaps.is_empty(),
                                "units={units} gap={gap} dir={dir} expected 0 NearGap warnings, got {near_gaps:?}"
                            );
                        }
                    }
                }
            }
        }

        // flush(a) produces touching interactive targets (gap=0) -> 1 wire NearGap warning.
        let flush_src = r#"
pack("wire")
units("px")
a = btn("A", w=80, h=48)
b = btn("B", w=80, h=48) | flush(a) | align_top(a)
"#;
        let out_flush = compile_source(flush_src, &fonts, CompileConfig::default())
            .expect("flush case compiles");
        assert!(out_flush.report.ok);
        let flush_gaps: Vec<_> = out_flush
            .report
            .warnings
            .iter()
            .filter(|d| d.code == DiagnosticCode::NearGap)
            .collect();
        assert_eq!(flush_gaps.len(), 1, "got {flush_gaps:?}");
        assert_eq!(flush_gaps[0].limit, Some(8.0));
        assert!(flush_gaps[0].measured.unwrap_or(1.0).abs() < 1e-6);

        // Cross-group controls inside the same screen: 7 px warns once, 8 px is clean.
        let cross_group_7 = r#"
pack("wire")
units("px")
s = screen("App", device="desktop") {
    b0 = btn("Zero", w=80, h=48)
    g = group("", pad=0) | east_of(b0, gap=7) | align_y(b0) {
        b1 = btn("One", w=80, h=48)
    }
}
"#;
        let out_cg7 = compile_source(cross_group_7, &fonts, CompileConfig::default())
            .expect("cross-group 7px compiles");
        assert!(out_cg7.report.ok, "errors={:?}", out_cg7.report.errors);
        let cg7_gaps: Vec<_> = out_cg7
            .report
            .warnings
            .iter()
            .filter(|d| d.code == DiagnosticCode::NearGap)
            .collect();
        assert_eq!(
            cg7_gaps.len(),
            1,
            "expected 1 cross-group NearGap warning, got {cg7_gaps:?}"
        );
        assert_eq!(cg7_gaps[0].target.as_deref(), Some("b0 <-> b1"));
        assert_eq!(cg7_gaps[0].limit, Some(8.0));

        let cross_group_8 = r#"
pack("wire")
units("px")
s = screen("App", device="desktop") {
    b0 = btn("Zero", w=80, h=48)
    g = group("", pad=0) | east_of(b0, gap=8) | align_y(b0) {
        b1 = btn("One", w=80, h=48)
    }
}
"#;
        let out_cg8 = compile_source(cross_group_8, &fonts, CompileConfig::default())
            .expect("cross-group 8px compiles");
        assert!(
            out_cg8.report.is_clean(),
            "cross-group 8px must be clean, got {:?}",
            out_cg8.report
        );

        // Controls across two separate screens are never compared against each other.
        let two_screens = r#"
pack("wire")
units("px")
s1 = screen("", pad=0, w=100, h=100) {
    b1 = btn("One", w=100, h=48)
}
s2 = screen("", pad=0, w=100, h=100) | east_of(s1, gap=6) | align_top(s1) {
    b2 = btn("Two", w=100, h=48)
}
"#;
        let out_two = compile_source(two_screens, &fonts, CompileConfig::default())
            .expect("two screens compile");
        assert!(
            !out_two
                .report
                .warnings
                .iter()
                .any(|d| d.code == DiagnosticCode::NearGap
                    && d.target.as_deref() == Some("b1 <-> b2")),
            "controls across two screens must never emit NearGap, got {:?}",
            out_two.report.warnings
        );

        // Overlapping controls stay COLLISION without duplicate NEAR_GAP.
        let overlap_src = r#"
pack("wire")
units("px")
a = btn("A", w=100, h=48)
b = btn("B", w=100, h=48) | align_left(a) | align_top(a)
"#;
        let out_overlap = compile_source(overlap_src, &fonts, CompileConfig::default())
            .expect("overlapping pair compiles");
        assert!(
            out_overlap
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Collision),
            "expected COLLISION error, got {:?}",
            out_overlap.report.errors
        );
        assert!(
            !out_overlap
                .report
                .warnings
                .iter()
                .any(|d| d.code == DiagnosticCode::NearGap),
            "overlapping pair must not also emit NEAR_GAP, got {:?}",
            out_overlap.report.warnings
        );

        // Unrelated non-interactive NearGap is preserved while interactive NearGap is replaced.
        let mixed_src = r#"
pack("wire")
units("px")
s = screen("Mixed", device="desktop") {
    h1 = header("Title 1", level=2)
    h2 = header("Title 2", level=2) | east_of(h1, gap=4) | align_top(h1)
    b1 = btn("Cancel", w=100, h=48) | south_of(h1, gap=24) | align_left(h1)
    b2 = btn("Save", w=100, h=48) | east_of(b1, gap=4) | align_top(b1)
}
"#;
        let out_mixed = compile_source(mixed_src, &fonts, CompileConfig::default())
            .expect("mixed near gap compiles");
        let mixed_gaps: Vec<_> = out_mixed
            .report
            .warnings
            .iter()
            .filter(|d| d.code == DiagnosticCode::NearGap)
            .collect();
        assert_eq!(mixed_gaps.len(), 2, "got {mixed_gaps:?}");
        let hdr_gap = mixed_gaps
            .iter()
            .find(|d| d.target.as_deref() == Some("h1 <-> h2"))
            .expect("non-interactive h1 <-> h2 NearGap preserved");
        assert_eq!(hdr_gap.limit, Some(6.0));
        let btn_gap = mixed_gaps
            .iter()
            .find(|d| d.target.as_deref() == Some("b1 <-> b2"))
            .expect("interactive b1 <-> b2 NearGap replaced with wire diagnostic");
        assert_eq!(btn_gap.limit, Some(8.0));
    }

    #[test]
    fn c5_reading_order_rank_handles_equal_center_equal_top_and_scopes() {
        let fonts = test_fonts();

        // Critic's exact h=48 / h=88 align_y repro: right-to-left (2 -> 1) MUST warn.
        let center_inverted = r#"
pack("wire")
a = btn("A", w=100, h=48, focus_order=2)
b = btn("B", w=100, h=88, focus_order=1) | east_of(a, gap=12) | align_y(a)
"#;
        let out_ci = compile_source(center_inverted, &fonts, CompileConfig::default())
            .expect("center inverted compiles");
        assert!(out_ci.report.ok);
        assert!(
            out_ci
                .report
                .warnings
                .iter()
                .any(|d| d.code == DiagnosticCode::Alignment
                    && d.target.as_deref() == Some("a")
                    && d.message.contains("inversion")),
            "expected Alignment inversion warning on `a`, got {:?}",
            out_ci.report.warnings
        );

        // Same geometry left-to-right (1 -> 2) MUST be completely clean.
        let center_ok = r#"
pack("wire")
a = btn("A", w=100, h=48, focus_order=1)
b = btn("B", w=100, h=88, focus_order=2) | east_of(a, gap=12) | align_y(a)
"#;
        let out_co = compile_source(center_ok, &fonts, CompileConfig::default())
            .expect("center left-to-right compiles");
        assert!(
            out_co.report.is_clean(),
            "left-to-right align_y pair must be clean, got errors={:?} warnings={:?}",
            out_co.report.errors,
            out_co.report.warnings
        );

        // Equal-top mixed heights: left-to-right clean, right-to-left warns.
        let top_ok = r#"
pack("wire")
a = form_field("Name", w=140, h=48, focus_order=1)
b = btn("Go", w=100, h=88, focus_order=2) | east_of(a, gap=12) | align_top(a)
"#;
        let out_to = compile_source(top_ok, &fonts, CompileConfig::default())
            .expect("equal-top left-to-right compiles");
        assert!(
            out_to.report.is_clean(),
            "equal-top left-to-right must be clean, got {:?}",
            out_to.report
        );

        let top_inv = r#"
pack("wire")
a = form_field("Name", w=140, h=48, focus_order=2)
b = btn("Go", w=100, h=88, focus_order=1) | east_of(a, gap=12) | align_top(a)
"#;
        let out_ti = compile_source(top_inv, &fonts, CompileConfig::default())
            .expect("equal-top inverted compiles");
        assert!(out_ti.report.ok);
        assert!(
            out_ti
                .report
                .warnings
                .iter()
                .any(|d| d.code == DiagnosticCode::Alignment && d.target.as_deref() == Some("a")),
            "expected equal-top inversion warning on `a`, got {:?}",
            out_ti.report.warnings
        );

        // Separate screen and modal scopes have independent focus_order sequences.
        let scoped = r#"
pack("wire")
s = screen("Main", device="desktop") {
    a = btn("First", w=100, h=48, focus_order=1)
    b = btn("Second", w=100, h=48, focus_order=2) | south_of(a, gap=16) | align_left(a)
    m = modal(title="Confirm") | east_of(a, gap=48) | align_top(a) {
        c = btn("Cancel", w=100, h=48, focus_order=1)
        d = btn("OK", w=100, h=48, focus_order=2) | east_of(c, gap=12) | align_y(c)
    }
}
"#;
        let out_scoped = compile_source(scoped, &fonts, CompileConfig::default())
            .expect("separate modal/screen scopes compile");
        assert!(
            out_scoped.report.is_clean(),
            "separate screen/modal focus scopes must be clean, got errors={:?} warnings={:?}",
            out_scoped.report.errors,
            out_scoped.report.warnings
        );
    }

    #[test]
    fn c7_provably_oversized_fixed_child_emits_clipping_on_overconstrained_path() {
        let fonts = test_fonts();

        // Direct screen overflow.
        let screen_over = r#"
pack("wire")
s = screen(w=200, h=100) {
    b = btn(w=100, h=150)
}
"#;
        let out_s = compile_source(screen_over, &fonts, CompileConfig::default())
            .expect("screen overflow returns CompileOutput");
        assert!(out_s.scene.is_none());
        assert_eq!(out_s.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_s
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overconstrained),
            "expected MUS Overconstrained alongside Clipping, got {:?}",
            out_s.report.errors
        );
        let clip_s = out_s
            .report
            .errors
            .iter()
            .find(|d| d.code == DiagnosticCode::Clipping && d.severity == Severity::Error)
            .expect("expected child-targeted CLIPPING error for screen overflow");
        assert_eq!(clip_s.target.as_deref(), Some("b"));
        assert_eq!(clip_s.measured, Some(150.0));
        assert_eq!(clip_s.limit, Some(100.0));
        assert!(clip_s.message.contains("screen `s`"));
        let loc_s = clip_s.location.as_ref().expect("location present");
        assert_eq!(loc_s.line, Some(4));
        assert!(loc_s.bbox.is_none());

        // Direct modal overflow.
        let modal_over = r#"
pack("wire")
m = modal(w=200, h=100) {
    b = btn(w=100, h=150)
}
"#;
        let out_m = compile_source(modal_over, &fonts, CompileConfig::default())
            .expect("modal overflow returns CompileOutput");
        assert!(out_m.scene.is_none());
        assert_eq!(out_m.exit_code(), ExitCode::StrictLintFailure);
        let clip_m = out_m
            .report
            .errors
            .iter()
            .find(|d| d.code == DiagnosticCode::Clipping && d.severity == Severity::Error)
            .expect("expected child-targeted CLIPPING error for modal overflow");
        assert_eq!(clip_m.target.as_deref(), Some("b"));
        assert!(clip_m.message.contains("modal `m`"));

        // Device-derived screen width overflow (mobile = 360px in px, 270pt in pt).
        let device_over = r#"
pack("wire")
units("pt")
s = screen("Mobile", device="mobile") {
    b = btn("Wide", w=300, h=40)
}
"#;
        let out_dev = compile_source(device_over, &fonts, CompileConfig::default())
            .expect("device preset overflow returns CompileOutput");
        assert!(out_dev.scene.is_none());
        assert_eq!(out_dev.exit_code(), ExitCode::StrictLintFailure);
        let clip_dev = out_dev
            .report
            .errors
            .iter()
            .find(|d| d.code == DiagnosticCode::Clipping)
            .expect("expected CLIPPING error for device-preset overflow");
        assert_eq!(clip_dev.target.as_deref(), Some("b"));
        assert_eq!(clip_dev.measured, Some(300.0));
        assert_eq!(clip_dev.limit, Some(270.0));

        // Explicit inside() containment overflow.
        let inside_over = r#"
pack("wire")
s = screen("S", w=200, h=100)
b = btn("Tall", w=100, h=150) | inside(s)
"#;
        let out_in = compile_source(inside_over, &fonts, CompileConfig::default())
            .expect("inside() overflow returns CompileOutput");
        assert!(out_in.scene.is_none());
        assert_eq!(out_in.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_in
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("b")),
            "expected CLIPPING on `b` via inside(), got {:?}",
            out_in.report.errors
        );

        // Exact fit with zero padding compiles cleanly (no CLIPPING, no OVERCONSTRAINED).
        let exact_fit = r#"
pack("wire")
s = screen("", pad=0, w=200, h=100) {
    b = btn("Fit", w=200, h=100)
}
"#;
        let out_exact = compile_source(exact_fit, &fonts, CompileConfig::default())
            .expect("exact fit compiles");
        assert!(
            out_exact.report.is_clean(),
            "exact zero-pad fit must be clean, got {:?}",
            out_exact.report
        );

        // Padding-only conflict (child == parent raw dimensions, fails only due to header/padding)
        // must NOT be classified as CLIPPING.
        let pad_conflict = r#"
pack("wire")
s = screen("Header", w=200, h=100) {
    b = btn("Fit", w=200, h=100)
}
"#;
        let out_pad = compile_source(pad_conflict, &fonts, CompileConfig::default())
            .expect("padding conflict returns CompileOutput");
        assert!(out_pad.scene.is_none());
        assert!(
            out_pad
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overconstrained)
        );
        assert!(
            !out_pad
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping),
            "padding-only conflict must not emit CLIPPING, got {:?}",
            out_pad.report.errors
        );

        // Unrelated directional conflict inside screen must NOT emit CLIPPING.
        let dir_conflict = r#"
pack("wire")
s = screen("Conflict", device="mobile") {
    a = btn("A", w=100, h=48)
    b = btn("B", w=100, h=48) | east_of(a, gap=16) | west_of(a, gap=16)
}
"#;
        let out_dir = compile_source(dir_conflict, &fonts, CompileConfig::default())
            .expect("directional conflict returns CompileOutput");
        assert!(out_dir.scene.is_none());
        assert!(
            !out_dir
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping),
            "directional conflict must not emit CLIPPING, got {:?}",
            out_dir.report.errors
        );
    }

    #[test]
    fn p3_1_modal_title_and_required_form_field_polish() {
        let fonts = test_fonts();
        let src = r#"
pack("wire")
m1 = modal(title="Confirm") {
    f1 = form_field("Email", required=true)
    f2 = form_field("Code *", required=true) | south_of(f1, gap=16) | align_left(f1)
    f3 = form_field("Name", required=false) | south_of(f2, gap=16) | align_left(f2)
}
m2 = modal("Explicit", title="Fallback") | east_of(m1, gap=48) | align_top(m1) {
    ok = btn("OK")
}
"#;
        let out = compile_source(src, &fonts, CompileConfig::default())
            .expect("P3-1 polish test compiles");
        assert!(
            out.report.is_clean(),
            "P3-1 polish test must be clean, got errors={:?} warnings={:?}",
            out.report.errors,
            out.report.warnings
        );
        let scene = out.scene.expect("scene present");
        let label_of = |id: &str| {
            scene
                .nodes
                .iter()
                .find(|n| n.id == id)
                .unwrap_or_else(|| panic!("missing `{id}`"))
                .label
                .as_str()
        };
        assert_eq!(label_of("m1"), "Confirm");
        assert_eq!(label_of("m2"), "Explicit");
        assert_eq!(label_of("f1"), "Email *");
        assert_eq!(label_of("f2"), "Code *");
        assert_eq!(label_of("f3"), "Name");

        // Tight fixed-width form_field where appending " *" would overflow stays clean without
        // false OVERFLOW (leaves label without " *").
        let tight_req = r#"
pack("wire")
f_tight = form_field("Email", required=true, w=45, h=48)
"#;
        let out_tight = compile_source(tight_req, &fonts, CompileConfig::default())
            .expect("tight required field compiles");
        assert!(
            out_tight.report.is_clean(),
            "tight fixed-width required=true must not cause false OVERFLOW, got errors={:?} warnings={:?}",
            out_tight.report.errors,
            out_tight.report.warnings
        );
        let tight_scene = out_tight.scene.expect("scene present");
        let tight_node = tight_scene
            .nodes
            .iter()
            .find(|n| n.id == "f_tight")
            .expect("f_tight present");
        assert_eq!(tight_node.label, "Email");
    }

    #[test]
    fn r1_required_marker_bounded_fallback_on_constrained_layouts() {
        let fonts = test_fonts();

        // 1. Constrained canvas repro from Critic R1.
        let canvas_src = r#"
pack("wire")
canvas(w=140,h=100)
a=form_field("Username",pad=15,required=true)
"#;
        let out_canvas = compile_source(canvas_src, &fonts, CompileConfig::default())
            .expect("constrained canvas compiles via fallback");
        assert!(
            out_canvas.report.is_clean(),
            "R1 canvas repro must compile clean, got errors={:?} warnings={:?}",
            out_canvas.report.errors,
            out_canvas.report.warnings
        );
        assert_eq!(out_canvas.exit_code(), ExitCode::Success);
        let a_canvas = out_canvas
            .scene
            .as_ref()
            .expect("scene present")
            .nodes
            .iter()
            .find(|n| n.id == "a")
            .expect("node a present");
        assert_eq!(a_canvas.label, "Username");
        assert!(a_canvas.rect.height() >= 44.0);

        // 2. Constrained screen repro from Critic R1.
        let screen_src = r#"
pack("wire")
s=screen("",pad=0,w=92,h=48){a=form_field("Username",pad=15,required=true)}
"#;
        let out_screen = compile_source(screen_src, &fonts, CompileConfig::default())
            .expect("constrained screen compiles via fallback");
        assert!(
            out_screen.report.is_clean(),
            "R1 screen repro must compile clean, got errors={:?} warnings={:?}",
            out_screen.report.errors,
            out_screen.report.warnings
        );
        assert_eq!(out_screen.exit_code(), ExitCode::Success);
        let a_screen = out_screen
            .scene
            .as_ref()
            .expect("scene present")
            .nodes
            .iter()
            .find(|n| n.id == "a")
            .expect("node a present");
        assert_eq!(a_screen.label, "Username");

        // 3. Nested fixed ancestor.
        let nested_src = r#"
pack("wire")
s=screen("",pad=0,w=96,h=120){g=group("",pad=0){a=form_field("Username",pad=15,required=true)}}
"#;
        let out_nested = compile_source(nested_src, &fonts, CompileConfig::default())
            .expect("nested fixed ancestor compiles via fallback");
        assert!(
            out_nested.report.is_clean(),
            "R1 nested ancestor must compile clean, got errors={:?} warnings={:?}",
            out_nested.report.errors,
            out_nested.report.warnings
        );
        assert_eq!(
            out_nested
                .scene
                .as_ref()
                .expect("scene present")
                .nodes
                .iter()
                .find(|n| n.id == "a")
                .expect("node a present")
                .label,
            "Username"
        );

        // 4. Authored literal trailing star still fails with CLIPPING.
        let literal_star_src = r#"
pack("wire")
canvas(w=140,h=100)
a=form_field("Username *",pad=15,required=true)
"#;
        let out_star = compile_source(literal_star_src, &fonts, CompileConfig::default())
            .expect("authored star returns CompileOutput");
        assert_eq!(out_star.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_star
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("a")),
            "authored literal '*' must still CLIP, got {:?}",
            out_star.report.errors
        );

        // 5. Oversized authored label still fails with CLIPPING.
        let oversized_src = r#"
pack("wire")
canvas(w=140,h=100)
a=form_field("Very Long Authored Label That Clips",pad=15,required=true)
"#;
        let out_over = compile_source(oversized_src, &fonts, CompileConfig::default())
            .expect("oversized authored label returns CompileOutput");
        assert_eq!(out_over.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_over
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("a")),
            "oversized authored label must still CLIP, got {:?}",
            out_over.report.errors
        );

        // 6. Author-supplied modal(title=...) is NOT stripped on fallback and still clips.
        let modal_src = r#"
pack("wire")
canvas(w=100,h=80)
m=modal(title="Very Long Modal Title Overflowing Small Canvas")
"#;
        let out_modal = compile_source(modal_src, &fonts, CompileConfig::default())
            .expect("modal title returns CompileOutput");
        assert_eq!(out_modal.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_modal
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("m")),
            "author-supplied modal title must still CLIP, got {:?}",
            out_modal.report.errors
        );

        // 7. Unconstrained required field keeps generated " *".
        let uncon_src = r#"
pack("wire")
a=form_field("Username",pad=15,required=true)
"#;
        let out_uncon = compile_source(uncon_src, &fonts, CompileConfig::default())
            .expect("unconstrained required field compiles");
        assert!(out_uncon.report.is_clean());
        assert_eq!(
            out_uncon
                .scene
                .as_ref()
                .expect("scene present")
                .nodes
                .iter()
                .find(|n| n.id == "a")
                .expect("node a present")
                .label,
            "Username *"
        );
    }
}
