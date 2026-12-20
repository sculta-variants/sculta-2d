//! Deterministic `rstar` spatial, contrast, legibility, and CVD lint checks over [`Scene2D`].

use std::collections::{BTreeMap, BTreeSet};

use rstar::{AABB, RTree, RTreeObject};
use sculta_core::lint::{
    Diagnostic, DiagnosticCode, Location, Rect2D, Severity, SpatialItem, WCAG_AA_LARGE,
    WCAG_AA_NORMAL, contrast_ratio, find_overlaps, min_cvd_contrast_ratio,
};

use crate::ir::{Scene2D, SceneEdge, SceneNode};

const OVERLAP_EPS_AREA: f64 = 0.5;
const CLIPPING_EPS: f64 = 0.5;
const NEAR_GAP_MIN: f64 = 0.1;
const NEAR_GAP_MAX: f64 = 6.0;
const MIN_LEGIBLE_FONT_SIZE: f64 = 9.0;
const LARGE_TEXT_THRESHOLD: f64 = 18.0;

fn bbox_of(rect: Rect2D) -> [f64; 4] {
    [rect.x0, rect.y0, rect.x1, rect.y1]
}

fn rect_gap(a: Rect2D, b: Rect2D) -> f64 {
    let dx = (a.x0 - b.x1).max(b.x0 - a.x1).max(0.0);
    let dy = (a.y0 - b.y1).max(b.y0 - a.y1).max(0.0);
    (dx * dx + dy * dy).sqrt()
}

fn node_is_in_container(scene: &Scene2D, container_id: &str, node_id: &str) -> bool {
    container_id == node_id || scene.is_ancestor(container_id, node_id)
}

fn label_owned_or_enclosing(
    scene: &Scene2D,
    edge_map: &BTreeMap<&str, &SceneEdge>,
    owner_id: &str,
    node: &SceneNode,
) -> bool {
    if node.id == owner_id {
        return true;
    }
    if !node.kind.is_container() {
        return false;
    }
    if scene.is_ancestor(&node.id, owner_id) {
        return true;
    }
    if let Some(edge) = edge_map.get(owner_id)
        && node_is_in_container(scene, &node.id, &edge.source_id)
        && node_is_in_container(scene, &node.id, &edge.target_id)
    {
        return true;
    }
    false
}

/// Runs universal spatial, clipping, contrast, legibility, near-gap, and CVD checks on `scene`.
#[must_use]
pub fn lint_scene(scene: &Scene2D) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let canvas_rect = Rect2D::new(0.0, 0.0, scene.width, scene.height);

    let mut nodes_sorted: Vec<&SceneNode> = scene.nodes.iter().collect();
    nodes_sorted.sort_by(|a, b| a.id.cmp(&b.id));

    let node_map: BTreeMap<&str, &SceneNode> =
        nodes_sorted.iter().map(|n| (n.id.as_str(), *n)).collect();
    let edge_map: BTreeMap<&str, &SceneEdge> =
        scene.edges.iter().map(|e| (e.id.as_str(), e)).collect();

    let node_items: Vec<SpatialItem<String>> = nodes_sorted
        .iter()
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

    // 3. Label-on-unrelated-node COLLISION (error) using R-tree lookup.
    let node_tree = RTree::bulk_load(node_items.clone());
    for label in &labels_sorted {
        let env = AABB::from_corners(
            [label.rect.x0, label.rect.y0],
            [label.rect.x1, label.rect.y1],
        );
        let mut hits: Vec<(&str, f64)> = Vec::new();
        for candidate in node_tree.locate_in_envelope_intersecting(&env) {
            let Some(node) = node_map.get(candidate.id.as_str()) else {
                continue;
            };
            if label_owned_or_enclosing(scene, &edge_map, &label.owner_id, node) {
                continue;
            }
            let area = label.rect.intersection_area(&node.rect);
            if area > OVERLAP_EPS_AREA {
                hits.push((node.id.as_str(), area));
            }
        }
        hits.sort_by(|a, b| a.0.cmp(b.0));
        for (node_id, area) in hits {
            let line = label.provenance.span.line;
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Collision,
                severity: Severity::Error,
                target: Some(format!("{} <-> {node_id}", label.id)),
                location: Some(Location {
                    page: None,
                    line: (line > 0).then_some(line),
                    bbox: Some(bbox_of(label.rect)),
                }),
                message: format!(
                    "Label `{}` overlaps unrelated node `{node_id}` by {area:.1} sq units.",
                    label.id
                ),
                measured: Some(area),
                limit: Some(OVERLAP_EPS_AREA),
                hint: Some(String::from(
                    "Increase gap between nodes or shorten the label text.",
                )),
            });
        }
    }

    // 4. Artboard CLIPPING (error), 5. CONTRAST (error), 6. LEGIBILITY (warning),
    //    8. PERCEPTUAL_ENCODING (warning) for nodes.
    for node in &nodes_sorted {
        let line = (node.provenance.span.line > 0).then_some(node.provenance.span.line);
        let overflow = Rect2D::overflow_amount(node.rect, canvas_rect);
        if overflow > CLIPPING_EPS {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Clipping,
                severity: Severity::Error,
                target: Some(node.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: Some(bbox_of(node.rect)),
                }),
                message: format!(
                    "Node `{}` extends {overflow:.1} units outside canvas bounds ({:.0}x{:.0}).",
                    node.id, scene.width, scene.height
                ),
                measured: Some(overflow),
                limit: Some(CLIPPING_EPS),
                hint: Some(String::from(
                    "Expand canvas dimensions or move node inward.",
                )),
            });
        }

        let required = if node.font_size >= LARGE_TEXT_THRESHOLD {
            WCAG_AA_LARGE
        } else {
            WCAG_AA_NORMAL
        };
        let ratio = contrast_ratio(node.text_color, node.fill);
        if ratio < required {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Contrast,
                severity: Severity::Error,
                target: Some(node.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: Some(bbox_of(node.rect)),
                }),
                message: format!(
                    "Node `{}` text contrast {ratio:.2}:1 is below WCAG AA floor {required:.1}:1.",
                    node.id
                ),
                measured: Some(ratio),
                limit: Some(required),
                hint: Some(String::from(
                    "Use a theme palette token pair with higher luminance contrast.",
                )),
            });
        }

        let cvd_min = min_cvd_contrast_ratio(node.text_color, node.fill);
        if cvd_min < WCAG_AA_LARGE {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::PerceptualEncoding,
                severity: Severity::Warning,
                target: Some(node.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: Some(bbox_of(node.rect)),
                }),
                message: format!(
                    "Node `{}` minimum CVD contrast {cvd_min:.2}:1 falls below {:.1}:1.",
                    node.id, WCAG_AA_LARGE
                ),
                measured: Some(cvd_min),
                limit: Some(WCAG_AA_LARGE),
                hint: Some(String::from(
                    "Increase lightness separation rather than relying on hue alone.",
                )),
            });
        }

        if node.font_size < MIN_LEGIBLE_FONT_SIZE {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Legibility,
                severity: Severity::Warning,
                target: Some(node.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: Some(bbox_of(node.rect)),
                }),
                message: format!(
                    "Node `{}` font size {:.1} is below legibility floor {MIN_LEGIBLE_FONT_SIZE:.1}.",
                    node.id, node.font_size
                ),
                measured: Some(node.font_size),
                limit: Some(MIN_LEGIBLE_FONT_SIZE),
                hint: Some(String::from("Increase font size to at least 9.0.")),
            });
        }
    }

    // Labels: CLIPPING, CONTRAST, PERCEPTUAL_ENCODING, LEGIBILITY.
    for label in &labels_sorted {
        let line = (label.provenance.span.line > 0).then_some(label.provenance.span.line);
        let overflow = Rect2D::overflow_amount(label.rect, canvas_rect);
        if overflow > CLIPPING_EPS {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Clipping,
                severity: Severity::Error,
                target: Some(label.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: Some(bbox_of(label.rect)),
                }),
                message: format!(
                    "Label `{}` extends {overflow:.1} units outside canvas bounds ({:.0}x{:.0}).",
                    label.id, scene.width, scene.height
                ),
                measured: Some(overflow),
                limit: Some(CLIPPING_EPS),
                hint: Some(String::from(
                    "Expand canvas dimensions or adjust label placement.",
                )),
            });
        }

        let required = if label.font_size >= LARGE_TEXT_THRESHOLD {
            WCAG_AA_LARGE
        } else {
            WCAG_AA_NORMAL
        };
        let ratio = contrast_ratio(label.color, label.bg_color);
        if ratio < required {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Contrast,
                severity: Severity::Error,
                target: Some(label.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: Some(bbox_of(label.rect)),
                }),
                message: format!(
                    "Label `{}` text contrast {ratio:.2}:1 is below WCAG AA floor {required:.1}:1.",
                    label.id
                ),
                measured: Some(ratio),
                limit: Some(required),
                hint: Some(String::from(
                    "Use a darker ink or brighter background pill for the label.",
                )),
            });
        }

        let cvd_min = min_cvd_contrast_ratio(label.color, label.bg_color);
        if cvd_min < WCAG_AA_LARGE {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::PerceptualEncoding,
                severity: Severity::Warning,
                target: Some(label.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: Some(bbox_of(label.rect)),
                }),
                message: format!(
                    "Label `{}` minimum CVD contrast {cvd_min:.2}:1 falls below {:.1}:1.",
                    label.id, WCAG_AA_LARGE
                ),
                measured: Some(cvd_min),
                limit: Some(WCAG_AA_LARGE),
                hint: Some(String::from(
                    "Ensure label foreground/background maintain luminance contrast under CVD.",
                )),
            });
        }

        if label.font_size < MIN_LEGIBLE_FONT_SIZE {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Legibility,
                severity: Severity::Warning,
                target: Some(label.id.clone()),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: Some(bbox_of(label.rect)),
                }),
                message: format!(
                    "Label `{}` font size {:.1} is below legibility floor {MIN_LEGIBLE_FONT_SIZE:.1}.",
                    label.id, label.font_size
                ),
                measured: Some(label.font_size),
                limit: Some(MIN_LEGIBLE_FONT_SIZE),
                hint: Some(String::from("Increase label font size to at least 9.0.")),
            });
        }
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
