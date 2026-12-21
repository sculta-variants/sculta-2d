//! Deterministic `rstar` spatial, contrast, legibility, and CVD lint checks over [`Scene2D`].

use std::collections::{BTreeMap, BTreeSet};

use rstar::{AABB, RTree, RTreeObject};
use sculta_core::lint::{
    Diagnostic, DiagnosticCode, Location, Rect2D, Severity, SpatialItem, WCAG_AA_LARGE,
    WCAG_AA_NORMAL, contrast_ratio, find_overlaps, min_cvd_contrast_ratio,
};

use crate::ir::{Scene2D, SceneEdge, SceneNode};
use crate::render::{effective_sublabel_size, split_lines};
use crate::theme::ThemeTokens;

const OVERLAP_EPS_AREA: f64 = 0.5;
const CLIPPING_EPS: f64 = 0.5;
const NEAR_GAP_MIN: f64 = 0.1;
const NEAR_GAP_MAX: f64 = 6.0;
const MIN_LEGIBLE_FONT_PX: f64 = 9.0;
const LARGE_TEXT_REGULAR_PT: f64 = 18.0;
const LARGE_TEXT_BOLD_PT: f64 = 14.0;
const NODE_TITLE_WEIGHT: u16 = 600;
const SUBLABEL_WEIGHT: u16 = 400;
const SCENE_LABEL_WEIGHT: u16 = 400;

/// Returns `true` when `units` is a supported scene coordinate unit (`"px"` or `"pt"`).
#[must_use]
pub fn is_supported_units(units: &str) -> bool {
    matches!(units, "px" | "pt")
}

/// Returns the hard inner safe-zone rectangle `[pad, pad, width - pad, height - pad]`
/// when canvas dimensions and `canvas_pad` are finite and leave positive interior area.
#[must_use]
pub fn hard_inner_bounds(scene: &Scene2D) -> Option<Rect2D> {
    if !scene.width.is_finite()
        || !scene.height.is_finite()
        || !scene.canvas_pad.is_finite()
        || scene.width <= 0.0
        || scene.height <= 0.0
        || scene.canvas_pad < 0.0
        || 2.0 * scene.canvas_pad >= scene.width
        || 2.0 * scene.canvas_pad >= scene.height
    {
        return None;
    }
    let pad = scene.canvas_pad;
    Some(Rect2D::new(pad, pad, scene.width - pad, scene.height - pad))
}

fn bbox_of(rect: Rect2D) -> [f64; 4] {
    [rect.x0, rect.y0, rect.x1, rect.y1]
}

fn rect_is_finite(rect: Rect2D) -> bool {
    rect.x0.is_finite() && rect.y0.is_finite() && rect.x1.is_finite() && rect.y1.is_finite()
}

pub(crate) fn rect_is_valid(rect: Rect2D) -> bool {
    rect_is_finite(rect) && rect.x0 <= rect.x1 && rect.y0 <= rect.y1
}

/// Returns the conservative bounding rectangle covering a `Zone`/`Group` container's
/// rendered top-left multiline title and optional multiline sublabel.
///
/// Mirrors the baseline origin and line-height arithmetic in `render_container_svg`.
pub(crate) fn container_header_rect(node: &SceneNode, _tokens: &ThemeTokens) -> Option<Rect2D> {
    if !node.kind.is_container() || !rect_is_valid(node.rect) {
        return None;
    }

    let label_lines = split_lines(&node.label);
    let label_first = label_lines.iter().position(|l| !l.is_empty());
    let label_last = label_lines.iter().rposition(|l| !l.is_empty());

    let sub_lines = node
        .sublabel
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(split_lines)
        .unwrap_or_default();
    let sub_first = sub_lines.iter().position(|l| !l.is_empty());
    let sub_last = sub_lines.iter().rposition(|l| !l.is_empty());

    if label_first.is_none() && sub_first.is_none() {
        return None;
    }

    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut has_header_text = false;

    let valid_label_size = node.font_size.is_finite() && node.font_size > 0.0;
    if valid_label_size && let (Some(first), Some(last)) = (label_first, label_last) {
        let label_y0 = node.rect.y0 + node.font_size + 7.0;
        let label_lh = node.font_size * 1.3;
        min_y = min_y.min(label_y0 + (first as f64) * label_lh - node.font_size);
        max_y = max_y.max(label_y0 + (last as f64) * label_lh + node.font_size * 0.3);
        has_header_text = true;
    }

    if let (Some(first), Some(last)) = (sub_first, sub_last) {
        let sub_size = effective_sublabel_size(node.font_size);
        let sub_lh = sub_size * 1.3;
        let sub_y0 = if !label_lines.is_empty() && valid_label_size {
            let label_y0 = node.rect.y0 + node.font_size + 7.0;
            label_y0 + ((label_lines.len() - 1) as f64) * (node.font_size * 1.3) + sub_lh + 2.0
        } else {
            node.rect.y0 + sub_size + 7.0
        };
        min_y = min_y.min(sub_y0 + (first as f64) * sub_lh - sub_size);
        max_y = max_y.max(sub_y0 + (last as f64) * sub_lh + sub_size * 0.3);
        has_header_text = true;
    }

    if !min_y.is_finite() || !max_y.is_finite() || !has_header_text {
        return None;
    }

    // Reserve the full horizontal header band across the container (inset by 8 units when wide
    // enough, falling back to full node width when narrow) so wide glyphs (e.g. `WWW`) cannot be
    // obscured by edge labels, while keeping the container body below `y1` exempt from collisions.
    let (x0, x1) = if node.rect.width() > 16.0 {
        (node.rect.x0 + 8.0, node.rect.x1 - 8.0)
    } else {
        (node.rect.x0, node.rect.x1)
    };
    let y0 = min_y.max(node.rect.y0).min(node.rect.y1);
    let y1 = max_y.min(node.rect.y1).max(y0);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(Rect2D::new(x0, y0, x1, y1))
}

fn rect_gap(a: Rect2D, b: Rect2D) -> f64 {
    let dx = (a.x0 - b.x1).max(b.x0 - a.x1).max(0.0);
    let dy = (a.y0 - b.y1).max(b.y0 - a.y1).max(0.0);
    (dx * dx + dy * dy).sqrt()
}

fn to_pt(size: f64, units: &str) -> f64 {
    if units == "pt" { size } else { size * 0.75 }
}

fn to_px(size: f64, units: &str) -> f64 {
    if units == "pt" {
        size * (4.0 / 3.0)
    } else {
        size
    }
}

fn is_large_text(size: f64, units: &str, weight: u16) -> bool {
    let pt = to_pt(size, units);
    if !pt.is_finite() {
        return false;
    }
    let threshold = if weight >= 700 {
        LARGE_TEXT_BOLD_PT
    } else {
        LARGE_TEXT_REGULAR_PT
    };
    pt >= threshold
}

fn required_contrast(size: f64, units: &str, weight: u16) -> f64 {
    if is_large_text(size, units, weight) {
        WCAG_AA_LARGE
    } else {
        WCAG_AA_NORMAL
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared text contrast, CVD, and legibility check for nodes, sublabels, and standalone labels"
)]
fn check_text_accessibility(
    diagnostics: &mut Vec<Diagnostic>,
    target: &str,
    descriptor: &str,
    line: Option<u32>,
    bbox: Option<[f64; 4]>,
    fg: [u8; 3],
    bg: [u8; 3],
    font_size: f64,
    weight: u16,
    units: &str,
    contrast_hint: &str,
    cvd_hint: &str,
    legibility_hint: &str,
) {
    let required = required_contrast(font_size, units, weight);
    let ratio = contrast_ratio(fg, bg);
    if ratio < required {
        diagnostics.push(Diagnostic {
            code: DiagnosticCode::Contrast,
            severity: Severity::Error,
            target: Some(target.to_owned()),
            location: Some(Location {
                page: None,
                line,
                bbox,
            }),
            message: format!(
                "{descriptor} text contrast {ratio:.2}:1 is below WCAG AA floor {required:.1}:1."
            ),
            measured: Some(ratio),
            limit: Some(required),
            hint: Some(contrast_hint.to_owned()),
        });
    }

    let cvd_min = min_cvd_contrast_ratio(fg, bg);
    if cvd_min < WCAG_AA_LARGE {
        diagnostics.push(Diagnostic {
            code: DiagnosticCode::PerceptualEncoding,
            severity: Severity::Warning,
            target: Some(target.to_owned()),
            location: Some(Location {
                page: None,
                line,
                bbox,
            }),
            message: format!(
                "{descriptor} minimum CVD contrast {cvd_min:.2}:1 falls below {WCAG_AA_LARGE:.1}:1."
            ),
            measured: Some(cvd_min),
            limit: Some(WCAG_AA_LARGE),
            hint: Some(cvd_hint.to_owned()),
        });
    }

    if !font_size.is_finite() || font_size <= 0.0 {
        diagnostics.push(Diagnostic {
            code: DiagnosticCode::Legibility,
            severity: Severity::Error,
            target: Some(target.to_owned()),
            location: Some(Location {
                page: None,
                line,
                bbox,
            }),
            message: format!(
                "{descriptor}: Font size must be finite and positive (got {font_size})."
            ),
            measured: font_size.is_finite().then_some(font_size),
            limit: Some(0.0),
            hint: Some(String::from("Set a finite positive font_size.")),
        });
    } else {
        let px = to_px(font_size, units);
        if !px.is_finite() || px < 1.0 {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Legibility,
                severity: Severity::Error,
                target: Some(target.to_owned()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox,
                }),
                message: format!(
                    "{descriptor} font size {px:.3}px is below minimum visible 1.0px floor."
                ),
                measured: px.is_finite().then_some(px),
                limit: Some(1.0),
                hint: Some(legibility_hint.to_owned()),
            });
        } else if px < MIN_LEGIBLE_FONT_PX {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Legibility,
                severity: Severity::Warning,
                target: Some(target.to_owned()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox,
                }),
                message: format!(
                    "{descriptor} font size {px:.1}px is below legibility floor {MIN_LEGIBLE_FONT_PX:.1}px."
                ),
                measured: Some(px),
                limit: Some(MIN_LEGIBLE_FONT_PX),
                hint: Some(legibility_hint.to_owned()),
            });
        }
    }
}

/// Runs universal spatial, clipping, contrast, legibility, near-gap, and CVD checks on `scene`.
#[must_use]
pub fn lint_scene(scene: &Scene2D) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let tokens = ThemeTokens::for_theme(scene.theme);

    if !is_supported_units(&scene.units) {
        diagnostics.push(Diagnostic {
            code: DiagnosticCode::Clipping,
            severity: Severity::Error,
            target: Some(String::from("canvas")),
            location: None,
            message: format!(
                "Unsupported scene units `{}`; expected \"px\" or \"pt\".",
                scene.units
            ),
            measured: None,
            limit: None,
            hint: Some(String::from("Set scene.units to \"px\" or \"pt\".")),
        });
    }

    let canvas_valid = scene.width.is_finite()
        && scene.height.is_finite()
        && scene.width > 0.0
        && scene.height > 0.0;
    let inner_bounds = hard_inner_bounds(scene);
    let pad_valid = scene.canvas_pad.is_finite()
        && scene.canvas_pad >= 0.0
        && (!canvas_valid || inner_bounds.is_some());
    if !canvas_valid || !pad_valid {
        diagnostics.push(Diagnostic {
            code: DiagnosticCode::Clipping,
            severity: Severity::Error,
            target: Some(String::from("canvas")),
            location: None,
            message: format!(
                "Canvas dimensions/padding must be finite and valid (width={}, height={}, canvas_pad={}).",
                scene.width, scene.height, scene.canvas_pad
            ),
            measured: None,
            limit: None,
            hint: Some(String::from(
                "Set finite positive canvas width/height and non-negative finite canvas_pad < half of width and height.",
            )),
        });
    }

    let mut nodes_sorted: Vec<&SceneNode> = scene.nodes.iter().collect();
    nodes_sorted.sort_by(|a, b| a.id.cmp(&b.id));

    let node_map: BTreeMap<&str, &SceneNode> =
        nodes_sorted.iter().map(|n| (n.id.as_str(), *n)).collect();

    let node_items: Vec<SpatialItem<String>> = nodes_sorted
        .iter()
        .filter(|n| rect_is_valid(n.rect))
        .map(|n| SpatialItem {
            id: n.id.clone(),
            rect: n.rect,
        })
        .collect();

    // 1. Sibling node-on-node COLLISION (error).
    for (a_id, b_id, area) in find_overlaps(&node_items, OVERLAP_EPS_AREA) {
        if scene.is_ancestor(&a_id, &b_id) || scene.is_ancestor(&b_id, &a_id) {
            continue;
        }
        let Some(a) = node_map.get(a_id.as_str()) else {
            continue;
        };
        let Some(b) = node_map.get(b_id.as_str()) else {
            continue;
        };
        let line = a.provenance.span.line.max(b.provenance.span.line);
        let ix0 = a.rect.x0.max(b.rect.x0);
        let iy0 = a.rect.y0.max(b.rect.y0);
        let ix1 = a.rect.x1.min(b.rect.x1);
        let iy1 = a.rect.y1.min(b.rect.y1);
        diagnostics.push(Diagnostic {
            code: DiagnosticCode::Collision,
            severity: Severity::Error,
            target: Some(format!("{a_id} <-> {b_id}")),
            location: Some(Location {
                page: None,
                line: (line > 0).then_some(line),
                bbox: Some([ix0, iy0, ix1, iy1]),
            }),
            message: format!("Sibling nodes `{a_id}` and `{b_id}` overlap by {area:.1} sq units."),
            measured: Some(area),
            limit: Some(OVERLAP_EPS_AREA),
            hint: Some(String::from(
                "Increase spacing or adjust placement constraints.",
            )),
        });
    }

    let mut labels_sorted: Vec<_> = scene.labels.iter().collect();
    labels_sorted.sort_by(|a, b| a.id.cmp(&b.id));

    let label_items: Vec<SpatialItem<String>> = labels_sorted
        .iter()
        .filter(|l| rect_is_valid(l.rect))
        .map(|l| SpatialItem {
            id: l.id.clone(),
            rect: l.rect,
        })
        .collect();
    let label_map: BTreeMap<&str, _> = labels_sorted.iter().map(|l| (l.id.as_str(), *l)).collect();

    // 2. Label-on-label COLLISION (error).
    for (a_id, b_id, area) in find_overlaps(&label_items, OVERLAP_EPS_AREA) {
        let Some(a) = label_map.get(a_id.as_str()) else {
            continue;
        };
        let Some(b) = label_map.get(b_id.as_str()) else {
            continue;
        };
        let line = a.provenance.span.line.max(b.provenance.span.line);
        let ix0 = a.rect.x0.max(b.rect.x0);
        let iy0 = a.rect.y0.max(b.rect.y0);
        let ix1 = a.rect.x1.min(b.rect.x1);
        let iy1 = a.rect.y1.min(b.rect.y1);
        diagnostics.push(Diagnostic {
            code: DiagnosticCode::Collision,
            severity: Severity::Error,
            target: Some(format!("{a_id} <-> {b_id}")),
            location: Some(Location {
                page: None,
                line: (line > 0).then_some(line),
                bbox: Some([ix0, iy0, ix1, iy1]),
            }),
            message: format!("Labels `{a_id}` and `{b_id}` overlap by {area:.1} sq units."),
            measured: Some(area),
            limit: Some(OVERLAP_EPS_AREA),
            hint: Some(String::from("Offset or shorten one of the edge labels.")),
        });
    }

    // 3. Label-on-unrelated-solid-node and container-header COLLISION (error) using R-tree lookup.
    let node_tree = RTree::bulk_load(node_items.clone());
    for label in &labels_sorted {
        if !rect_is_valid(label.rect) {
            continue;
        }
        let env = AABB::from_corners(
            [label.rect.x0, label.rect.y0],
            [label.rect.x1, label.rect.y1],
        );
        let mut hits: Vec<(String, f64, bool)> = Vec::new();
        for candidate in node_tree.locate_in_envelope_intersecting(&env) {
            let Some(node) = node_map.get(candidate.id.as_str()) else {
                continue;
            };
            if node.id == label.owner_id {
                continue;
            }
            if node.kind.is_container() {
                if let Some(header_rect) = container_header_rect(node, &tokens) {
                    let area = label.rect.intersection_area(&header_rect);
                    if area > OVERLAP_EPS_AREA {
                        hits.push((format!("{}.header", node.id), area, true));
                    }
                }
                continue;
            }
            let area = label.rect.intersection_area(&node.rect);
            if area > OVERLAP_EPS_AREA {
                hits.push((node.id.clone(), area, false));
            }
        }
        hits.sort_by(|a, b| a.0.cmp(&b.0));
        for (target_id, area, is_header) in hits {
            let line = label.provenance.span.line;
            let message = if is_header {
                format!(
                    "Label `{}` overlaps container header `{target_id}` by {area:.1} sq units.",
                    label.id
                )
            } else {
                format!(
                    "Label `{}` overlaps unrelated node `{target_id}` by {area:.1} sq units.",
                    label.id
                )
            };
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Collision,
                severity: Severity::Error,
                target: Some(format!("{} <-> {target_id}", label.id)),
                location: Some(Location {
                    page: None,
                    line: (line > 0).then_some(line),
                    bbox: Some(bbox_of(label.rect)),
                }),
                message,
                measured: Some(area),
                limit: Some(OVERLAP_EPS_AREA),
                hint: Some(String::from(
                    "Increase gap between nodes or shorten the label text.",
                )),
            });
        }
    }

    // 4. Artboard CLIPPING (error), 5. CONTRAST (error), 6. LEGIBILITY (warning/error),
    //    8. PERCEPTUAL_ENCODING (warning) for nodes, ports, and rendered sublabels.
    for node in &nodes_sorted {
        let line = (node.provenance.span.line > 0).then_some(node.provenance.span.line);
        let valid_rect = rect_is_valid(node.rect);
        let bbox = rect_is_finite(node.rect).then(|| bbox_of(node.rect));

        if !valid_rect {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Clipping,
                severity: Severity::Error,
                target: Some(node.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox,
                }),
                message: format!("Invalid or inverted rectangle on node `{}`.", node.id),
                measured: None,
                limit: None,
                hint: Some(String::from(
                    "Ensure all node rectangle coordinates are finite with x0 <= x1 and y0 <= y1.",
                )),
            });
        } else if let Some(inner) = inner_bounds {
            let overflow = Rect2D::overflow_amount(node.rect, inner);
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
                        "Node `{}` extends {overflow:.1} units outside canvas safe zone ([{:.1}, {:.1}, {:.1}, {:.1}]).",
                        node.id, inner.x0, inner.y0, inner.x1, inner.y1
                    ),
                    measured: Some(overflow),
                    limit: Some(CLIPPING_EPS),
                    hint: Some(String::from(
                        "Expand canvas dimensions, reduce canvas_pad, or move node inward.",
                    )),
                });
            }
        }

        for (port_name, &[px, py]) in &node.ports {
            if !px.is_finite() || !py.is_finite() {
                diagnostics.push(Diagnostic {
                    code: DiagnosticCode::Clipping,
                    severity: Severity::Error,
                    target: Some(format!("{}.{port_name}", node.id)),
                    location: Some(Location {
                        page: None,
                        line,
                        bbox,
                    }),
                    message: format!(
                        "Non-finite port coordinate on `{}` port `{port_name}` ([{px}, {py}]).",
                        node.id
                    ),
                    measured: None,
                    limit: None,
                    hint: Some(String::from(
                        "Ensure all port coordinates are finite numbers.",
                    )),
                });
            }
        }

        check_text_accessibility(
            &mut diagnostics,
            &node.id,
            &format!("Node `{}`", node.id),
            line,
            bbox,
            node.text_color,
            node.fill,
            node.font_size,
            NODE_TITLE_WEIGHT,
            &scene.units,
            "Use a theme palette token pair with higher luminance contrast.",
            "Increase lightness separation rather than relying on hue alone.",
            "Increase font size to at least 9.0px.",
        );

        if node.sublabel.as_deref().is_some_and(|s| !s.is_empty()) {
            let sub_size = effective_sublabel_size(node.font_size);
            let sub_target = format!("{}.sublabel", node.id);
            check_text_accessibility(
                &mut diagnostics,
                &sub_target,
                &format!("Node `{}` sublabel", node.id),
                line,
                bbox,
                tokens.muted_ink,
                node.fill,
                sub_size,
                SUBLABEL_WEIGHT,
                &scene.units,
                "Choose a node fill with higher luminance contrast against muted_ink.",
                "Increase lightness separation between muted_ink and the node fill.",
                "Increase sublabel font size to at least 9.0px.",
            );
        }
    }

    // Routed edges: finite vertices and canvas-bounds CLIPPING (error).
    let mut edges_sorted: Vec<&SceneEdge> = scene.edges.iter().collect();
    edges_sorted.sort_by(|a, b| a.id.cmp(&b.id));
    for edge in edges_sorted {
        let line = (edge.provenance.span.line > 0).then_some(edge.provenance.span.line);
        let mut non_finite = false;
        let mut max_overflow = 0.0_f64;
        let mut worst_pt: Option<[f64; 2]> = None;

        for &pt in &edge.points {
            if !pt[0].is_finite() || !pt[1].is_finite() {
                non_finite = true;
                break;
            }
            if let Some(inner) = inner_bounds {
                let ox = (inner.x0 - pt[0]).max(pt[0] - inner.x1).max(0.0);
                let oy = (inner.y0 - pt[1]).max(pt[1] - inner.y1).max(0.0);
                let overflow = ox.max(oy);
                if overflow > max_overflow {
                    max_overflow = overflow;
                    worst_pt = Some(pt);
                }
            }
        }

        if non_finite {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Clipping,
                severity: Severity::Error,
                target: Some(edge.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: None,
                }),
                message: format!("Edge `{}` contains non-finite vertex coordinates.", edge.id),
                measured: None,
                limit: None,
                hint: Some(String::from("Ensure all routed edge vertices are finite.")),
            });
        } else if max_overflow > CLIPPING_EPS {
            let bbox = worst_pt.map(|pt| [pt[0], pt[1], pt[0], pt[1]]);
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Clipping,
                severity: Severity::Error,
                target: Some(edge.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox,
                }),
                message: format!(
                    "Edge `{}` extends {max_overflow:.1} units outside canvas safe zone ({:.0}x{:.0}, pad={:.1}).",
                    edge.id, scene.width, scene.height, scene.canvas_pad
                ),
                measured: Some(max_overflow),
                limit: Some(CLIPPING_EPS),
                hint: Some(String::from(
                    "Expand canvas dimensions or adjust node placement/routing.",
                )),
            });
        }
    }

    // Labels: CLIPPING, CONTRAST, PERCEPTUAL_ENCODING, LEGIBILITY.
    for label in &labels_sorted {
        let line = (label.provenance.span.line > 0).then_some(label.provenance.span.line);
        let valid_rect = rect_is_valid(label.rect);
        let bbox = rect_is_finite(label.rect).then(|| bbox_of(label.rect));

        if !valid_rect {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Clipping,
                severity: Severity::Error,
                target: Some(label.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox,
                }),
                message: format!("Invalid or inverted rectangle on label `{}`.", label.id),
                measured: None,
                limit: None,
                hint: Some(String::from(
                    "Ensure all label rectangle coordinates are finite with x0 <= x1 and y0 <= y1.",
                )),
            });
        } else if let Some(inner) = inner_bounds {
            let overflow = Rect2D::overflow_amount(label.rect, inner);
            if overflow > CLIPPING_EPS {
                diagnostics.push(Diagnostic {
                    code: DiagnosticCode::Clipping,
                    severity: Severity::Error,
                    target: Some(label.id.clone()),
                    location: Some(Location {
                        page: None,
                        line,
                        bbox,
                    }),
                    message: format!(
                        "Label `{}` extends {overflow:.1} units outside canvas safe zone ([{:.1}, {:.1}, {:.1}, {:.1}]).",
                        label.id, inner.x0, inner.y0, inner.x1, inner.y1
                    ),
                    measured: Some(overflow),
                    limit: Some(CLIPPING_EPS),
                    hint: Some(String::from(
                        "Expand canvas dimensions, reduce canvas_pad, or adjust label placement.",
                    )),
                });
            }
        }

        check_text_accessibility(
            &mut diagnostics,
            &label.id,
            &format!("Label `{}`", label.id),
            line,
            bbox,
            label.color,
            label.bg_color,
            label.font_size,
            SCENE_LABEL_WEIGHT,
            &scene.units,
            "Use a darker ink or brighter background pill for the label.",
            "Ensure label foreground/background maintain luminance contrast under CVD.",
            "Increase label font size to at least 9.0px.",
        );
    }

    // 7. NEAR_GAP (warning): non-ancestor, non-overlapping sibling nodes with gap in (0.1, 6.0).
    let mut seen_gaps = BTreeSet::new();
    let mut near_gaps: Vec<(String, String, f64, u32, [f64; 4])> = Vec::new();
    for item in &node_items {
        let env = AABB::from_corners(
            [item.rect.x0 - NEAR_GAP_MAX, item.rect.y0 - NEAR_GAP_MAX],
            [item.rect.x1 + NEAR_GAP_MAX, item.rect.y1 + NEAR_GAP_MAX],
        );
        for other in node_tree.locate_in_envelope_intersecting(&env) {
            if item.id >= other.id {
                continue;
            }
            if scene.is_ancestor(&item.id, &other.id) || scene.is_ancestor(&other.id, &item.id) {
                continue;
            }
            if item.rect.intersection_area(&other.rect) > OVERLAP_EPS_AREA {
                continue;
            }
            let gap = rect_gap(item.rect, other.rect);
            if gap > NEAR_GAP_MIN
                && gap < NEAR_GAP_MAX
                && seen_gaps.insert((item.id.clone(), other.id.clone()))
            {
                let line = node_map
                    .get(item.id.as_str())
                    .zip(node_map.get(other.id.as_str()))
                    .map_or(0, |(a, b)| {
                        a.provenance.span.line.max(b.provenance.span.line)
                    });
                near_gaps.push((
                    item.id.clone(),
                    other.id.clone(),
                    gap,
                    line,
                    bbox_of(item.rect),
                ));
            }
        }
    }
    near_gaps.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (a_id, b_id, gap, line, bbox) in near_gaps {
        diagnostics.push(Diagnostic {
            code: DiagnosticCode::NearGap,
            severity: Severity::Warning,
            target: Some(format!("{a_id} <-> {b_id}")),
            location: Some(Location {
                page: None,
                line: (line > 0).then_some(line),
                bbox: Some(bbox),
            }),
            message: format!(
                "Sibling nodes `{a_id}` and `{b_id}` are separated by only {gap:.2} units."
            ),
            measured: Some(gap),
            limit: Some(NEAR_GAP_MAX),
            hint: Some(String::from(
                "Either flush-align the pair or widen the gap to at least 6.0 units.",
            )),
        });
    }

    diagnostics
}

#[derive(Debug, Clone, Copy)]
struct IndexedPoint {
    idx: usize,
    pos: [f64; 2],
}

impl RTreeObject for IndexedPoint {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_point(self.pos)
    }
}

/// Deterministic iterative R-tree point repulsion helper for beeswarm/callout placement.
///
/// Coincident points are separated using a deterministic golden-angle seed derived from
/// their index pair so repeated runs always produce bit-identical coordinates.
#[must_use]
pub fn repel_points_rstar(points: &[[f64; 2]], min_dist: f64, max_iters: usize) -> Vec<[f64; 2]> {
    let mut out = points.to_vec();
    if out.len() <= 1 || !min_dist.is_finite() || min_dist <= 0.0 || max_iters == 0 {
        return out;
    }

    for _ in 0..max_iters {
        let entries: Vec<IndexedPoint> = out
            .iter()
            .enumerate()
            .map(|(idx, &pos)| IndexedPoint { idx, pos })
            .collect();
        let tree = RTree::bulk_load(entries);
        let mut disp = vec![[0.0_f64; 2]; out.len()];
        let mut moved = false;

        for (i, &pos_i) in out.iter().enumerate() {
            let env = AABB::from_corners(
                [pos_i[0] - min_dist, pos_i[1] - min_dist],
                [pos_i[0] + min_dist, pos_i[1] + min_dist],
            );
            for other in tree.locate_in_envelope_intersecting(&env) {
                let j = other.idx;
                if i >= j {
                    continue;
                }
                let dx = other.pos[0] - pos_i[0];
                let dy = other.pos[1] - pos_i[1];
                let dist = (dx * dx + dy * dy).sqrt();
                if dist >= min_dist {
                    continue;
                }

                let (nx, ny) = if dist < 1e-9 {
                    let seed = (i.wrapping_mul(7).wrapping_add(j.wrapping_mul(13))) as f64;
                    let angle = seed * 2.399_963_229_728_653;
                    (angle.cos(), angle.sin())
                } else {
                    (dx / dist, dy / dist)
                };

                let push = (min_dist - dist) * 0.5;
                disp[i][0] -= nx * push;
                disp[i][1] -= ny * push;
                disp[j][0] += nx * push;
                disp[j][1] += ny * push;
                moved = true;
            }
        }

        if !moved {
            break;
        }

        let mut max_step = 0.0_f64;
        for (pos, delta) in out.iter_mut().zip(disp.iter()) {
            pos[0] += delta[0];
            pos[1] += delta[1];
            max_step = max_step.max(delta[0].hypot(delta[1]));
        }
        if max_step < 1e-6 {
            break;
        }
    }

    out
}
