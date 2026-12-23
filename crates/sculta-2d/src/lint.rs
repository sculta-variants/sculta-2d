//! Pack-level lints for `Sculta-2D`: MUS conflict formatting, fixed-size overflow,
//! dangling endpoints, crossings, inventory parity, arrow semantics, and `LintReport` assembly.

use std::collections::{BTreeMap, BTreeSet};

use sculta_core::lint::{Diagnostic, DiagnosticCode, LintReport, Location, Rect2D, Severity};
use sculta_route::{FrameClass, frame_proximity, shared_rail};
use sculta_scene2d::labeler::{near_limit, owner_gap};
use sculta_scene2d::{
    EdgeRole, FontRegistry, Scene2D, SceneEdge, SourceProvenance, container_header_obstacles,
    lint_scene_with_fonts,
};

use crate::figure::{LABEL_CLEARANCE, route_frames};
use crate::sema::{DanglingEndpoint, ResolvedDiagram};
use crate::solver::{ConflictStatement, OverflowAxis, OverflowHint};

fn line_opt(prov: &SourceProvenance) -> Option<u32> {
    (prov.span.line > 0).then_some(prov.span.line)
}

/// Converts an irreducible MUS conflict list into `OVERCONSTRAINED` error diagnostics.
#[must_use]
pub fn diagnostics_for_overconstrained(conflicts: &[ConflictStatement]) -> Vec<Diagnostic> {
    if conflicts.is_empty() {
        return Vec::new();
    }

    let mut conflict_lines: Vec<u32> = conflicts
        .iter()
        .map(|c| c.provenance.span.line)
        .filter(|&line| line > 0)
        .collect();
    conflict_lines.sort_unstable();
    conflict_lines.dedup();

    let lines_summary = if conflict_lines.is_empty() {
        String::from("unspecified")
    } else {
        conflict_lines
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };

    conflicts
        .iter()
        .map(|c| {
            let line = line_opt(&c.provenance);
            Diagnostic {
                code: DiagnosticCode::Overconstrained,
                severity: Severity::Error,
                target: Some(c.target_id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: None,
                }),
                message: format!(
                    "Overconstrained layout on `{}`: {} (conflicts within irreducible set [lines {lines_summary}]).",
                    c.target_id, c.description
                ),
                measured: Some(conflicts.len() as f64),
                limit: Some(0.0),
                hint: Some(format!(
                    "Relax or remove at least one constraint in conflicting lines [{lines_summary}]."
                )),
            }
        })
        .collect()
}

/// Converts solver fixed-dimension under-sizing hints into `OVERFLOW` error diagnostics.
#[must_use]
pub fn diagnostics_for_overflows(overflows: &[OverflowHint]) -> Vec<Diagnostic> {
    overflows
        .iter()
        .map(|h| {
            let axis_name = match h.axis {
                OverflowAxis::Width => "width",
                OverflowAxis::Height => "height",
            };
            Diagnostic {
                code: DiagnosticCode::Overflow,
                severity: Severity::Error,
                target: Some(h.node_id.clone()),
                location: Some(Location {
                    page: None,
                    line: line_opt(&h.provenance),
                    bbox: None,
                }),
                message: format!(
                    "Node `{}` fixed {axis_name} {:.1} is smaller than required content minimum {:.1}.",
                    h.node_id, h.fixed, h.required_min
                ),
                measured: Some(h.required_min),
                limit: Some(h.fixed),
                hint: Some(format!(
                    "Increase {axis_name} to at least {:.1}, shorten the label, or omit the fixed size.",
                    h.required_min.ceil()
                )),
            }
        })
        .collect()
}

/// Converts deferred dangling/disallowed edge endpoints into `UNCONNECTED` error diagnostics.
#[must_use]
pub fn diagnostics_for_dangling_endpoints(dangling: &[DanglingEndpoint]) -> Vec<Diagnostic> {
    dangling
        .iter()
        .map(|d| Diagnostic {
            code: DiagnosticCode::Unconnected,
            severity: Severity::Error,
            target: Some(d.target_desc.clone()),
            location: Some(Location {
                page: None,
                line: line_opt(&d.provenance),
                bbox: None,
            }),
            message: d.message.clone(),
            measured: None,
            limit: None,
            hint: Some(format!(
                "Declare endpoint `{}` or adjust edge `{}` to reference an allowed port on an existing node.",
                d.target_desc, d.edge_id
            )),
        })
        .collect()
}

/// Converts routed edge crossing counts into `CROSSING` warning diagnostics.
#[must_use]
pub fn diagnostics_for_crossings(
    edge_crossings: &[(String, usize, SourceProvenance)],
) -> Vec<Diagnostic> {
    edge_crossings
        .iter()
        .filter(|(_, count, _)| *count > 0)
        .map(|(edge_id, count, prov)| Diagnostic {
            code: DiagnosticCode::Crossing,
            severity: Severity::Warning,
            target: Some(edge_id.clone()),
            location: Some(Location {
                page: None,
                line: line_opt(prov),
                bbox: None,
            }),
            message: format!("Edge `{edge_id}` crosses {count} other edge segment(s)."),
            measured: Some(*count as f64),
            limit: Some(0.0),
            hint: Some(String::from(
                "Reorder nodes or choose explicit facing ports to eliminate edge crossings.",
            )),
        })
        .collect()
}

fn svg_quantize(val: f64) -> f64 {
    let clean = if val.abs() < 1e-9 { 0.0 } else { val };
    let parsed = format!("{clean:.2}").parse::<f64>().unwrap_or(clean);
    if parsed == 0.0 { 0.0 } else { parsed }
}

fn is_drawable_edge(edge: &SceneEdge) -> bool {
    if edge.points.len() < 2 {
        return false;
    }
    if edge
        .points
        .iter()
        .any(|pt| !pt[0].is_finite() || !pt[1].is_finite())
    {
        return false;
    }
    let arc_len: f64 = edge
        .points
        .windows(2)
        .map(|w| {
            let x0 = svg_quantize(w[0][0]);
            let y0 = svg_quantize(w[0][1]);
            let x1 = svg_quantize(w[1][0]);
            let y1 = svg_quantize(w[1][1]);
            (x1 - x0).hypot(y1 - y0)
        })
        .sum();
    arc_len.is_finite() && arc_len > 1e-6
}

/// Verifies exact node-ID set and directed edge multiset parity between declaration and scene.
#[must_use]
pub fn check_inventory_parity(
    declared_nodes: &BTreeSet<String>,
    declared_edges: &[(String, String)],
    scene: &Scene2D,
) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();

    let scene_nodes: BTreeSet<&str> = scene.nodes.iter().map(|n| n.id.as_str()).collect();
    for id in declared_nodes {
        if !scene_nodes.contains(id.as_str()) {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::EvidenceCompleteness,
                severity: Severity::Error,
                target: Some(id.clone()),
                location: None,
                message: format!("Declared node `{id}` is missing from the compiled scene."),
                measured: Some(0.0),
                limit: Some(1.0),
                hint: Some(String::from(
                    "Ensure every declared node is lowered into Scene2D.",
                )),
            });
        }
    }
    for id in &scene_nodes {
        if !declared_nodes.contains(*id) {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::EvidenceCompleteness,
                severity: Severity::Error,
                target: Some((*id).to_owned()),
                location: None,
                message: format!(
                    "Unexpected node `{id}` appears in the compiled scene without a declaration."
                ),
                measured: Some(1.0),
                limit: Some(0.0),
                hint: Some(String::from(
                    "Remove undeclared synthetic nodes or include them in declared_nodes.",
                )),
            });
        }
    }

    let mut declared_counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for (src, dst) in declared_edges {
        *declared_counts
            .entry((src.as_str(), dst.as_str()))
            .or_insert(0) += 1;
    }

    let mut scene_counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for edge in &scene.edges {
        if !is_drawable_edge(edge) {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::EvidenceCompleteness,
                severity: Severity::Error,
                target: Some(edge.id.clone()),
                location: Some(Location {
                    page: None,
                    line: line_opt(&edge.provenance),
                    bbox: None,
                }),
                message: format!(
                    "Edge `{}` ({} -> {}) has a degenerate unrenderable route ({} point(s)) and is omitted by SVG rendering.",
                    edge.id,
                    edge.source_id,
                    edge.target_id,
                    edge.points.len()
                ),
                measured: Some(edge.points.len() as f64),
                limit: Some(2.0),
                hint: Some(String::from(
                    "Add a positive gap between nodes or choose non-coincident ports so the route has drawable length.",
                )),
            });
            continue;
        }
        *scene_counts
            .entry((edge.source_id.as_str(), edge.target_id.as_str()))
            .or_insert(0) += 1;
    }

    let all_pairs: BTreeSet<(&str, &str)> = declared_counts
        .keys()
        .chain(scene_counts.keys())
        .copied()
        .collect();

    for (src, dst) in all_pairs {
        let decl_n = declared_counts.get(&(src, dst)).copied().unwrap_or(0);
        let scene_n = scene_counts.get(&(src, dst)).copied().unwrap_or(0);
        if scene_n < decl_n {
            let rev_surplus = scene_counts.get(&(dst, src)).copied().unwrap_or(0)
                > declared_counts.get(&(dst, src)).copied().unwrap_or(0);
            let hint = if rev_surplus {
                format!("Check edge direction: found extra reversed edge `{dst} -> {src}`.")
            } else {
                format!("Ensure edge `{src} -> {dst}` is lowered into Scene2D.")
            };
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::EvidenceCompleteness,
                severity: Severity::Error,
                target: Some(format!("{src} -> {dst}")),
                location: None,
                message: format!(
                    "Directed edge `{src} -> {dst}` count mismatch: scene has {scene_n}, declared {decl_n}."
                ),
                measured: Some(scene_n as f64),
                limit: Some(decl_n as f64),
                hint: Some(hint),
            });
        } else if scene_n > decl_n {
            let rev_missing = scene_counts.get(&(dst, src)).copied().unwrap_or(0)
                < declared_counts.get(&(dst, src)).copied().unwrap_or(0);
            let hint = if rev_missing {
                format!(
                    "Edge direction may be reversed: declared edge `{dst} -> {src}` is missing."
                )
            } else {
                format!("Remove extra edge `{src} -> {dst}` or declare it explicitly.")
            };
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::EvidenceCompleteness,
                severity: Severity::Error,
                target: Some(format!("{src} -> {dst}")),
                location: None,
                message: format!(
                    "Unexpected extra directed edge `{src} -> {dst}`: scene has {scene_n}, declared {decl_n}."
                ),
                measured: Some(scene_n as f64),
                limit: Some(decl_n as f64),
                hint: Some(hint),
            });
        }
    }

    diagnostics
}

/// Checks semantic clarity warnings on `flow` and `causal` edges.
#[must_use]
pub fn check_arrow_semantics(scene: &Scene2D) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let mut edges_sorted: Vec<_> = scene.edges.iter().collect();
    edges_sorted.sort_by(|a, b| a.id.cmp(&b.id));

    for edge in edges_sorted {
        if !matches!(edge.role, EdgeRole::Flow | EdgeRole::Causal) {
            continue;
        }
        let line = line_opt(&edge.provenance);
        let role_name = edge.role.as_str();

        if edge
            .label
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
        {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::EvidenceCompleteness,
                severity: Severity::Warning,
                target: Some(edge.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: None,
                }),
                message: format!(
                    "Edge `{}` with role=\"{role_name}\" is missing a label describing the relation.",
                    edge.id
                ),
                measured: None,
                limit: None,
                hint: Some(String::from(
                    "Add an action-verb label (e.g., label=\"queries\" or label=\"triggers\").",
                )),
            });
        }

        if edge.bidirectional {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::EvidenceCompleteness,
                severity: Severity::Warning,
                target: Some(edge.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: None,
                }),
                message: format!(
                    "Edge `{}` with role=\"{role_name}\" is bidirectional, obscuring directionality.",
                    edge.id
                ),
                measured: None,
                limit: None,
                hint: Some(String::from(
                    "Replace with two explicit directed edges or set role=\"assoc\".",
                )),
            });
        }
    }

    diagnostics
}

// Detect physical terminal conflicts independently of the logical directed
// fan-out budget. A bidirectional edge contributes both roles at each end,
// but cannot conflict with itself.
pub(crate) fn terminal_diagnostics(scene: &Scene2D) -> Vec<Diagnostic> {
    struct End<'a> {
        edge: &'a SceneEdge,
        point: [f64; 2],
        inbound: bool,
        outbound: bool,
    }
    let mut ports: BTreeMap<(&str, &str), Vec<End<'_>>> = BTreeMap::new();
    for edge in &scene.edges {
        for (node, side, point, inbound) in [
            (
                &edge.source_id,
                &edge.source_port,
                edge.points.first(),
                false,
            ),
            (&edge.target_id, &edge.target_port, edge.points.last(), true),
        ] {
            if let Some(&point) = point {
                ports.entry((node, side)).or_default().push(End {
                    edge,
                    point,
                    inbound: inbound || edge.bidirectional,
                    outbound: !inbound || edge.bidirectional,
                });
            }
        }
    }
    let mut out = Vec::new();
    for ((node, side), mut ends) in ports {
        const MARKER_WIDTH: f64 = 7.0;
        if !ends.iter().any(|end| end.inbound) {
            continue;
        }
        ends.sort_by_key(|end| &end.edge.id);
        let mut conflict: Option<(&End<'_>, &End<'_>, bool, f64)> = None;
        for (i, a) in ends.iter().enumerate() {
            for b in &ends[..i] {
                if a.edge.id == b.edge.id {
                    continue;
                }
                let gap = (a.point[0] - b.point[0]).hypot(a.point[1] - b.point[1]);
                let mixed = (a.inbound && b.outbound) || (b.inbound && a.outbound);
                if gap < MARKER_WIDTH
                    && conflict.as_ref().is_none_or(|&(_, _, old_mixed, old_gap)| {
                        gap < old_gap || (gap == old_gap && mixed && !old_mixed)
                    })
                {
                    conflict = Some((a, b, mixed, gap));
                }
            }
        }
        if let Some((a, b, mixed, gap)) = conflict {
            let role = if mixed {
                "inbound and outbound"
            } else {
                "shared"
            };
            out.push(Diagnostic {
                code: DiagnosticCode::Clearance,
                severity: Severity::Warning,
                target: Some(format!("{node}.{side}")),
                location: Some(Location {
                    page: None,
                    line: line_opt(&a.edge.provenance),
                    bbox: None,
                }),
                message: format!(
                    "Port `{node}.{side}` has insufficient arrow clearance between {role} terminals on `{}` and `{}`.",
                    b.edge.id, a.edge.id
                ),
                measured: Some(gap),
                limit: Some(MARKER_WIDTH),
                hint: Some("Choose another side or enlarge the usable port face.".into()),
            });
        }
    }
    out
}

fn pierces(edge: &SceneEdge, r: Rect2D) -> bool {
    let eps = 1e-6;
    r.width() > 2.0 * eps
        && r.height() > 2.0 * eps
        && owner_gap(
            Rect2D::new(r.x0 + eps, r.y0 + eps, r.x1 - eps, r.y1 - eps),
            &edge.points,
        ) == 0.0
}

fn route_collision(edge: &SceneEdge, owner: &str, rect: Rect2D, part: &str) -> Diagnostic {
    Diagnostic {
        code: DiagnosticCode::Collision,
        severity: Severity::Error,
        target: Some(format!("{} <-> {owner}", edge.id)),
        location: Some(Location {
            page: None,
            line: line_opt(&edge.provenance),
            bbox: Some([rect.x0, rect.y0, rect.x1, rect.y1]),
        }),
        message: format!(
            "Edge `{}` {part} enters the protected area of `{owner}`.",
            edge.id
        ),
        measured: None,
        limit: None,
        hint: Some("Move the intervening obstacle or choose a free port.".into()),
    }
}

fn route_diagnostics(scene: &Scene2D) -> Vec<Diagnostic> {
    let frames = route_frames(&scene.nodes);
    // Validate the actual output, including the stub fallback. Use the cached
    // node-local ink translated to the final fitted canvas.
    let headers: BTreeMap<_, _> = scene
        .nodes
        .iter()
        .filter(|node| node.kind.is_container())
        .map(|node| (node.id.as_str(), container_header_obstacles(node, None)))
        .collect();
    let mut edges: Vec<_> = scene.edges.iter().collect();
    edges.sort_by_key(|edge| &edge.id);
    let labels: BTreeMap<_, _> = scene
        .labels
        .iter()
        .map(|l| (l.owner_id.as_str(), l.rect))
        .collect();
    let mut out = Vec::new();
    for (i, edge) in edges.iter().enumerate() {
        let label = labels.get(edge.id.as_str()).copied().or(edge.label_rect);
        let location = |bbox| {
            Some(Location {
                page: None,
                line: line_opt(&edge.provenance),
                bbox,
            })
        };
        if let Some(rect) = label {
            let gap = owner_gap(rect, &edge.points);
            let limit = near_limit(rect.height(), LABEL_CLEARANCE);
            if gap.is_finite() && gap > limit + 1e-6 {
                out.push(Diagnostic {
                    code: DiagnosticCode::NearGap,
                    severity: Severity::Warning,
                    target: Some(edge.id.clone()),
                    location: location(Some([rect.x0, rect.y0, rect.x1, rect.y1])),
                    message: format!(
                        "Label on `{}` is detached from its nearest segment by {gap:.1} units.",
                        edge.id
                    ),
                    measured: Some(gap),
                    limit: Some(limit),
                    hint: Some(
                        "Shorten the caption or increase the free space alongside its route."
                            .into(),
                    ),
                });
            }
        }
        for node in &scene.nodes {
            if !node.kind.is_container()
                && node.id != edge.source_id
                && node.id != edge.target_id
                && pierces(edge, node.rect)
            {
                out.push(route_collision(edge, &node.id, node.rect, "route"));
            }
        }
        for frame in &frames {
            let r = frame.rect;
            if frame.class == FrameClass::Solid && !frame.permits(&edge.source_id, &edge.target_id)
            {
                let pierced = pierces(edge, r);
                if pierced || label.is_some_and(|rect| rect.intersection_area(&r) > 1e-6) {
                    let part = if pierced { "route" } else { "label" };
                    out.push(route_collision(edge, frame.id, r, part));
                    continue;
                }
            }
            if let Some(&ink) = headers[frame.id].iter().find(|&&ink| pierces(edge, ink)) {
                out.push(route_collision(
                    edge,
                    &format!("{}.header", frame.id),
                    ink,
                    "route",
                ));
            }
            let hug = edge
                .points
                .windows(2)
                .map(|s| frame_proximity(s[0], s[1], r))
                .filter(|&(length, gap)| length >= 24.0 && gap <= 4.0)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((length, gap)) = hug {
                out.push(Diagnostic {
                    code: DiagnosticCode::NearGap,
                    severity: Severity::Warning,
                    target: Some(format!("{} <-> {}.frame", edge.id, frame.id)),
                    location: location(None),
                    message: format!(
                        "Edge `{}` runs {length:.1} units alongside frame `{}` at a gap of {gap:.1}.",
                        edge.id, frame.id
                    ),
                    measured: Some(gap),
                    limit: Some(4.0),
                    hint: Some("Increase frame padding or move the parallel route away from the border.".into()),
                });
            }
        }
        for other in &edges[..i] {
            let length = edge
                .points
                .windows(2)
                .flat_map(|s| {
                    other
                        .points
                        .windows(2)
                        .map(move |t| shared_rail(s[0], s[1], t[0], t[1]))
                })
                .fold(0.0, f64::max);
            if length >= 4.0 {
                out.push(Diagnostic {
                    code: DiagnosticCode::Clearance,
                    severity: Severity::Warning,
                    target: Some(format!("{} <-> {}", other.id, edge.id)),
                    location: location(None),
                    message: format!(
                        "Edges `{}` and `{}` overlap on a shared rail for {length:.1} units.",
                        other.id, edge.id
                    ),
                    measured: Some(length),
                    limit: Some(4.0),
                    hint: Some("Separate the lanes or choose different ports.".into()),
                });
            }
        }
    }
    out
}

/// Runs the complete `figure` pack lint suite over a compiled [`Scene2D`].
#[must_use]
pub fn lint_figure_scene(
    diagram: &ResolvedDiagram,
    scene: &Scene2D,
    overflows: &[OverflowHint],
    edge_crossings: &[(String, usize, SourceProvenance)],
) -> Vec<Diagnostic> {
    lint_figure_scene_with_fonts(diagram, scene, overflows, edge_crossings, None)
}

/// Runs the complete `figure` pack lint suite over a compiled [`Scene2D`] using optional
/// caller-supplied `fonts` for exact font-aware graphic bounds (native and WASM).
#[must_use]
pub fn lint_figure_scene_with_fonts(
    diagram: &ResolvedDiagram,
    scene: &Scene2D,
    overflows: &[OverflowHint],
    edge_crossings: &[(String, usize, SourceProvenance)],
    fonts: Option<&FontRegistry>,
) -> Vec<Diagnostic> {
    let mut diagnostics = lint_scene_with_fonts(scene, fonts);
    diagnostics.extend(diagnostics_for_overflows(overflows));
    diagnostics.extend(diagnostics_for_dangling_endpoints(
        &diagram.dangling_endpoints,
    ));
    diagnostics.extend(diagnostics_for_crossings(edge_crossings));
    diagnostics.extend(route_diagnostics(scene));
    if diagram.pack_id != crate::PackId::Arch {
        diagnostics.extend(terminal_diagnostics(scene));
    }
    diagnostics.extend(check_inventory_parity(
        &diagram.declared_node_ids,
        &diagram.valid_declared_edges,
        scene,
    ));
    diagnostics.extend(check_arrow_semantics(scene));
    diagnostics
}

/// Assembles a canonical silent-when-clean [`LintReport`] for `sculta-2d`.
#[must_use]
pub fn build_lint_report(
    diagnostics: Vec<Diagnostic>,
    strict: bool,
    elapsed_ms: Option<u64>,
) -> LintReport {
    LintReport::from_diagnostics("sculta-2d", strict, elapsed_ms, diagnostics)
}

#[cfg(test)]
mod tests {
    use sculta_core::lint::{DiagnosticCode, Severity};
    use sculta_scene2d::{
        FontRegistry, Scene2D, SceneGraphic, SourceProvenance, TextAnchor, ThemeId,
    };

    use super::lint_figure_scene_with_fonts;
    use crate::parser::parse;
    use crate::sema::analyze;

    fn test_fonts() -> FontRegistry {
        FontRegistry::from_slices([
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf")
                .as_slice(),
        ])
    }

    #[test]
    fn lint_figure_scene_with_fonts_forwards_injected_fonts_for_graphic_bounds() {
        let diag = analyze(&parse(r#"pack("figure")"#).expect("parse")).expect("sema");
        let fonts = test_fonts();
        let scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 100.0,
            height: 100.0,
            canvas_pad: 0.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![SceneGraphic::Text {
                id: String::from("g_txt"),
                layer: String::from("NOTES"),
                pos: [95.0, 50.0],
                text: String::from("MACHINE"),
                font_size: 12.0,
                color: [15, 23, 42],
                anchor: TextAnchor::Start,
                rotation_deg: 0.0,
                monospace: false,
                provenance: SourceProvenance::default(),
            }],
        };

        let diags = lint_figure_scene_with_fonts(&diag, &scene, &[], &[], Some(&fonts));
        assert!(
            diags.iter().any(|d| d.code == DiagnosticCode::Clipping
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("g_txt")),
            "expected CLIPPING for overflowing graphic text with injected fonts, got: {diags:?}"
        );
    }
}
