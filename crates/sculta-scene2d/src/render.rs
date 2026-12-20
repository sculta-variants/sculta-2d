//! Deterministic SVG emitter, `tiny-skia` PNG proof renderer, and `.sculta-meta.json` builder.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Write as _};
use std::sync::Arc;

use sculta_core::meta::{
    BoundsMeta, ProducerMeta, SCHEMA_VERSION, SafeZone, ScultaMeta, SemanticAnchor,
};
use sculta_core::proof::{RgbaImage, encode_png};

use crate::fonts::FontRegistry;
use crate::ir::{NodeKind, Scene2D, SceneEdge, SceneNode, StrokeStyle};
use crate::theme::{ThemeId, ThemeTokens, hex_rgb};

/// Errors produced during SVG parsing, raster allocation, font validation, or PNG encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderError {
    /// Scene geometry is invalid for rasterization (e.g., non-finite or non-positive canvas).
    InvalidScene(String),
    /// Scene contains text but the injected font registry has no parseable font faces.
    NoUsableFonts(String),
    /// `usvg` failed to parse the emitted SVG document.
    SvgParse(String),
    /// `tiny-skia` failed to allocate a pixel buffer.
    PixmapAlloc(String),
    /// PNG encoding or premultiplied-alpha conversion failed.
    PngEncode(String),
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidScene(msg) => write!(f, "invalid scene: {msg}"),
            Self::NoUsableFonts(msg) => write!(f, "no usable fonts: {msg}"),
            Self::SvgParse(msg) => write!(f, "SVG parse error: {msg}"),
            Self::PixmapAlloc(msg) => write!(f, "pixmap allocation error: {msg}"),
            Self::PngEncode(msg) => write!(f, "PNG encode error: {msg}"),
        }
    }
}

impl Error for RenderError {}

pub(crate) fn effective_sublabel_size(label_font_size: f64) -> f64 {
    if !label_font_size.is_finite() || label_font_size <= 0.0 {
        9.0
    } else {
        (label_font_size * 0.85).max(9.0)
    }
}

fn is_valid_xml_char(ch: char) -> bool {
    matches!(
        ch,
        '\t' | '\n' | '\r' | '\u{20}'..='\u{D7FF}' | '\u{E000}'..='\u{FFFD}' | '\u{10000}'..='\u{10FFFF}'
    )
}

fn escape_xml(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if !is_valid_xml_char(ch) {
            continue;
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn split_lines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    text.split('\n')
        .map(|line| line.trim_end_matches('\r'))
        .collect()
}

fn format_num(val: f64) -> String {
    if !val.is_finite() {
        return String::from("0");
    }
    let clean = if val.abs() < 1e-9 { 0.0 } else { val };
    let formatted = format!("{clean:.2}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        String::from("0")
    } else {
        trimmed.to_owned()
    }
}

fn dash_attr(style: StrokeStyle) -> &'static str {
    match style {
        StrokeStyle::Solid => "",
        StrokeStyle::Dashed => " stroke-dasharray=\"6 4\"",
        StrokeStyle::Dotted => " stroke-dasharray=\"2 3\"",
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SVG multiline text emission requires explicit anchor, typography, and color inputs"
)]
fn write_multiline_text(
    out: &mut String,
    indent: &str,
    x: &str,
    y0: f64,
    text_anchor: Option<&str>,
    font_family: &str,
    font_size: f64,
    font_weight: u16,
    fill: &str,
    lines: &[&str],
) {
    if lines.is_empty() || lines.iter().all(|l| l.is_empty()) {
        return;
    }
    let anchor_attr = match text_anchor {
        Some(a) => format!(" text-anchor=\"{a}\""),
        None => String::new(),
    };
    let line_height = font_size * 1.3;
    let _ = write!(
        out,
        "{indent}<text x=\"{x}\" y=\"{}\"{anchor_attr} font-family=\"{font_family}\" font-size=\"{}\" font-weight=\"{font_weight}\" fill=\"{fill}\">",
        format_num(y0),
        format_num(font_size),
    );
    let mut emitted = false;
    let mut pending_steps = 0_usize;
    for line in lines {
        if line.is_empty() {
            pending_steps += 1;
            continue;
        }
        let dy = if !emitted {
            if pending_steps == 0 {
                String::from("0")
            } else {
                format_num((pending_steps as f64) * line_height)
            }
        } else {
            format_num(((1 + pending_steps) as f64) * line_height)
        };
        let _ = write!(
            out,
            "<tspan x=\"{x}\" dy=\"{dy}\">{}</tspan>",
            escape_xml(line)
        );
        emitted = true;
        pending_steps = 0;
    }
    let _ = writeln!(out, "</text>");
}

fn render_edge_svg(out: &mut String, edge: &SceneEdge, stroke_width: f64) {
    if edge.points.len() < 2
        || edge
            .points
            .iter()
            .any(|pt| !pt[0].is_finite() || !pt[1].is_finite())
    {
        return;
    }
    let mut path_data = String::new();
    for (idx, pt) in edge.points.iter().enumerate() {
        let cmd = if idx == 0 { 'M' } else { 'L' };
        let _ = write!(
            path_data,
            "{cmd} {} {} ",
            format_num(pt[0]),
            format_num(pt[1])
        );
    }
    let path_data = path_data.trim_end();
    let stroke_hex = hex_rgb(edge.stroke);
    let marker_start = if edge.bidirectional {
        " marker-start=\"url(#sculta-arrow-start)\""
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "    <path data-sculta-id=\"{}\" data-role=\"{}\" data-source=\"{}\" data-target=\"{}\" d=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\" stroke-linejoin=\"round\" stroke-linecap=\"round\"{}{marker_start} marker-end=\"url(#sculta-arrow)\"/>",
        escape_xml(&edge.id),
        edge.role.as_str(),
        escape_xml(&edge.source_id),
        escape_xml(&edge.target_id),
        path_data,
        stroke_hex,
        format_num(stroke_width),
        dash_attr(edge.style),
    );
}

fn render_container_svg(out: &mut String, node: &SceneNode, tokens: ThemeTokens) {
    let x = format_num(node.rect.x0);
    let y = format_num(node.rect.y0);
    let w = format_num(node.rect.width());
    let h = format_num(node.rect.height());
    let r = format_num(node.radius);
    let fill = hex_rgb(node.fill);
    let stroke = hex_rgb(node.stroke);
    let text_color = hex_rgb(node.text_color);
    let dash = if node.dashed {
        " stroke-dasharray=\"6 4\""
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "    <g data-sculta-id=\"{}\" data-role=\"{}\">",
        escape_xml(&node.id),
        node.kind.as_str(),
    );
    let _ = writeln!(
        out,
        "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"{r}\" ry=\"{r}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{}\"{dash}/>",
        format_num(tokens.zone_stroke_width),
    );

    let tx = format_num(node.rect.x0 + 12.0);
    let label_y0 = node.rect.y0 + node.font_size + 7.0;
    let label_lines = split_lines(&node.label);
    let label_line_count = label_lines.len();
    if !label_lines.is_empty() {
        write_multiline_text(
            out,
            "      ",
            &tx,
            label_y0,
            None,
            "IBM Plex Sans, sans-serif",
            node.font_size,
            600,
            &text_color,
            &label_lines,
        );
    }

    if let Some(sub) = node.sublabel.as_deref().filter(|s| !s.is_empty()) {
        let sub_lines = split_lines(sub);
        let sub_size = effective_sublabel_size(node.font_size);
        let sub_lh = sub_size * 1.3;
        let sub_y0 = if label_line_count > 0 {
            label_y0 + ((label_line_count - 1) as f64) * (node.font_size * 1.3) + sub_lh + 2.0
        } else {
            node.rect.y0 + sub_size + 7.0
        };
        let muted_color = hex_rgb(tokens.muted_ink);
        write_multiline_text(
            out,
            "      ",
            &tx,
            sub_y0,
            None,
            "JetBrains Mono, IBM Plex Sans, monospace",
            sub_size,
            400,
            &muted_color,
            &sub_lines,
        );
    }

    let _ = writeln!(out, "    </g>");
}

fn render_solid_node_svg(out: &mut String, node: &SceneNode, tokens: ThemeTokens) {
    let x = format_num(node.rect.x0);
    let y = format_num(node.rect.y0);
    let w = format_num(node.rect.width());
    let h = format_num(node.rect.height());
    let r = format_num(node.radius);
    let fill = hex_rgb(node.fill);
    let stroke = hex_rgb(node.stroke);
    let text_color = hex_rgb(node.text_color);
    let muted_color = hex_rgb(tokens.muted_ink);
    let dash = if node.dashed {
        " stroke-dasharray=\"5 3\""
    } else {
        ""
    };
    let cx = format_num((node.rect.x0 + node.rect.x1) * 0.5);
    let cy = (node.rect.y0 + node.rect.y1) * 0.5;

    let _ = writeln!(
        out,
        "    <g data-sculta-id=\"{}\" data-role=\"{}\">",
        escape_xml(&node.id),
        node.kind.as_str(),
    );
    let _ = writeln!(
        out,
        "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"{r}\" ry=\"{r}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{}\"{dash}/>",
        format_num(tokens.stroke_width),
    );

    let label_lines = split_lines(&node.label);
    let sub_lines = node
        .sublabel
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(split_lines)
        .unwrap_or_default();

    let label_lh = node.font_size * 1.3;
    let sub_size = effective_sublabel_size(node.font_size);
    let sub_lh = sub_size * 1.3;
    let label_h = (label_lines.len() as f64) * label_lh;
    let sub_h = (sub_lines.len() as f64) * sub_lh;
    let gap = if !label_lines.is_empty() && !sub_lines.is_empty() {
        2.0
    } else {
        0.0
    };
    let top_y = cy - (label_h + gap + sub_h) * 0.5;

    if !label_lines.is_empty() {
        let label_y0 = top_y + label_lh * 0.5 + node.font_size * 0.35;
        write_multiline_text(
            out,
            "      ",
            &cx,
            label_y0,
            Some("middle"),
            "IBM Plex Sans, sans-serif",
            node.font_size,
            600,
            &text_color,
            &label_lines,
        );
    }
    if !sub_lines.is_empty() {
        let sub_y0 = top_y + label_h + gap + sub_lh * 0.5 + sub_size * 0.35;
        write_multiline_text(
            out,
            "      ",
            &cx,
            sub_y0,
            Some("middle"),
            "JetBrains Mono, IBM Plex Sans, monospace",
            sub_size,
            400,
            &muted_color,
            &sub_lines,
        );
    }

    let _ = writeln!(out, "    </g>");
}

/// Emits a deterministic, self-contained SVG 1.1 representation of `scene`.
#[must_use]
pub fn render_svg(scene: &Scene2D) -> String {
    let tokens = ThemeTokens::for_theme(scene.theme);
    let unit = if scene.units == "pt" { "pt" } else { "px" };
    let safe_w = if scene.width.is_finite() && scene.width > 0.0 {
        scene.width
    } else {
        0.0
    };
    let safe_h = if scene.height.is_finite() && scene.height > 0.0 {
        scene.height
    } else {
        0.0
    };
    let w_str = format_num(safe_w);
    let h_str = format_num(safe_h);
    let title = scene.title.as_deref().unwrap_or("Sculta-2D Figure");
    let bg_hex = hex_rgb(tokens.background);
    let arrow_hex = hex_rgb(tokens.edge_stroke);

    let mut out = String::with_capacity(2048);
    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w_str}{unit}\" height=\"{h_str}{unit}\" viewBox=\"0 0 {w_str} {h_str}\">"
    );
    let _ = writeln!(out, "  <title>{}</title>", escape_xml(title));
    let _ = writeln!(
        out,
        "  <desc>Generated by sculta-2d ({} nodes, {} edges, theme: {}).</desc>",
        scene.nodes.len(),
        scene.edges.len(),
        scene.theme.as_str(),
    );
    let _ = writeln!(out, "  <defs>");
    let _ = writeln!(
        out,
        "    <marker id=\"sculta-arrow\" viewBox=\"0 0 10 10\" refX=\"9\" refY=\"5\" markerWidth=\"7\" markerHeight=\"7\" orient=\"auto\">"
    );
    let _ = writeln!(
        out,
        "      <path d=\"M 0 1 L 10 5 L 0 9 z\" fill=\"{arrow_hex}\"/>"
    );
    let _ = writeln!(out, "    </marker>");
    let _ = writeln!(
        out,
        "    <marker id=\"sculta-arrow-start\" viewBox=\"0 0 10 10\" refX=\"1\" refY=\"5\" markerWidth=\"7\" markerHeight=\"7\" orient=\"auto\">"
    );
    let _ = writeln!(
        out,
        "      <path d=\"M 10 1 L 0 5 L 10 9 z\" fill=\"{arrow_hex}\"/>"
    );
    let _ = writeln!(out, "    </marker>");
    if scene.theme == ThemeId::Blueprint {
        let grid_hex = hex_rgb(tokens.accent);
        let _ = writeln!(
            out,
            "    <pattern id=\"sculta-bp-grid\" width=\"24\" height=\"24\" patternUnits=\"userSpaceOnUse\">"
        );
        let _ = writeln!(
            out,
            "      <path d=\"M 24 0 L 0 0 0 24\" fill=\"none\" stroke=\"{grid_hex}\" stroke-width=\"0.6\"/>"
        );
        let _ = writeln!(out, "    </pattern>");
    }
    let _ = writeln!(out, "  </defs>");
    let _ = writeln!(
        out,
        "  <rect x=\"0\" y=\"0\" width=\"{w_str}\" height=\"{h_str}\" fill=\"{bg_hex}\"/>"
    );

    if scene.theme == ThemeId::Blueprint {
        let _ = writeln!(
            out,
            "  <rect id=\"sculta-blueprint-grid\" x=\"0\" y=\"0\" width=\"100%\" height=\"100%\" fill=\"url(#sculta-bp-grid)\" opacity=\"0.14\"/>"
        );
    }

    let mut nodes_ordered: Vec<&SceneNode> = scene.nodes.iter().collect();
    nodes_ordered.sort_by(|a, b| a.z_order.cmp(&b.z_order).then_with(|| a.id.cmp(&b.id)));

    // Layer 1: containers (zones & groups).
    let _ = writeln!(out, "  <g id=\"sculta-layer-zones\">");
    for node in nodes_ordered.iter().filter(|n| n.kind.is_container()) {
        render_container_svg(&mut out, node, tokens);
    }
    let _ = writeln!(out, "  </g>");

    // Layer 2: edges.
    let mut edges_ordered: Vec<&SceneEdge> = scene.edges.iter().collect();
    edges_ordered.sort_by(|a, b| a.id.cmp(&b.id));
    let _ = writeln!(out, "  <g id=\"sculta-layer-edges\">");
    for edge in edges_ordered {
        render_edge_svg(&mut out, edge, tokens.stroke_width);
    }
    let _ = writeln!(out, "  </g>");

    // Layer 3: solid nodes & callouts.
    let _ = writeln!(out, "  <g id=\"sculta-layer-nodes\">");
    for node in nodes_ordered
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::Box | NodeKind::Node | NodeKind::Callout))
    {
        render_solid_node_svg(&mut out, node, tokens);
    }
    let _ = writeln!(out, "  </g>");

    // Layer 4: labels on top.
    let mut labels_ordered: Vec<_> = scene.labels.iter().collect();
    labels_ordered.sort_by(|a, b| a.id.cmp(&b.id));
    let _ = writeln!(out, "  <g id=\"sculta-layer-labels\">");
    for label in labels_ordered {
        let x = format_num(label.rect.x0);
        let y = format_num(label.rect.y0);
        let w = format_num(label.rect.width());
        let h = format_num(label.rect.height());
        let cx = format_num((label.rect.x0 + label.rect.x1) * 0.5);
        let cy = (label.rect.y0 + label.rect.y1) * 0.5;
        let lines = split_lines(&label.text);
        let lh = label.font_size * 1.3;
        let total_h = (lines.len() as f64) * lh;
        let y0 = cy - total_h * 0.5 + lh * 0.5 + label.font_size * 0.35;
        let label_color = hex_rgb(label.color);
        let _ = writeln!(
            out,
            "    <g data-sculta-id=\"{}\" data-owner=\"{}\">",
            escape_xml(&label.id),
            escape_xml(&label.owner_id),
        );
        let _ = writeln!(
            out,
            "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"3\" ry=\"3\" fill=\"{}\"/>",
            hex_rgb(label.bg_color),
        );
        write_multiline_text(
            &mut out,
            "      ",
            &cx,
            y0,
            Some("middle"),
            "IBM Plex Sans, sans-serif",
            label.font_size,
            400,
            &label_color,
            &lines,
        );
        let _ = writeln!(out, "    </g>");
    }
    let _ = writeln!(out, "  </g>");

    let _ = writeln!(out, "</svg>");
    out
}

fn scene_has_rendered_text(scene: &Scene2D) -> bool {
    scene.nodes.iter().any(|n| {
        n.label
            .chars()
            .any(|c| is_valid_xml_char(c) && !c.is_whitespace())
            || n.sublabel.as_deref().is_some_and(|s| {
                s.chars()
                    .any(|c| is_valid_xml_char(c) && !c.is_whitespace())
            })
    }) || scene.labels.iter().any(|l| {
        l.text
            .chars()
            .any(|c| is_valid_xml_char(c) && !c.is_whitespace())
    })
}

/// Rasterizes `scene` into an RGBA PNG proof image using only injected `fonts`.
///
/// Returns `(png_bytes, width_px, height_px)`.
pub fn render_png_proof(
    scene: &Scene2D,
    fonts: &FontRegistry,
    max_edge_px: u32,
) -> Result<(Vec<u8>, u32, u32), RenderError> {
    if !scene.width.is_finite()
        || !scene.height.is_finite()
        || scene.width <= 0.0
        || scene.height <= 0.0
    {
        return Err(RenderError::InvalidScene(format!(
            "canvas dimensions must be finite and positive, got {}x{}",
            scene.width, scene.height
        )));
    }

    let mut db = usvg::fontdb::Database::new();
    for font_bytes in fonts.slices() {
        db.load_font_data(font_bytes.clone());
    }
    if scene_has_rendered_text(scene) && db.faces().count() == 0 {
        return Err(RenderError::NoUsableFonts(String::from(
            "scene contains text but font registry has no parseable font faces",
        )));
    }

    let opt = usvg::Options {
        font_family: String::from("IBM Plex Sans"),
        fontdb: Arc::new(db),
        ..usvg::Options::default()
    };

    let svg = render_svg(scene);
    let tree =
        usvg::Tree::from_str(&svg, &opt).map_err(|e| RenderError::SvgParse(e.to_string()))?;

    let size = tree.size();
    let svg_w = f64::from(size.width()).max(1.0);
    let svg_h = f64::from(size.height()).max(1.0);
    let target = f64::from(max_edge_px.max(1));
    let scale = target / svg_w.max(svg_h);

    let px_w = ((svg_w * scale).round() as u32).max(1);
    let px_h = ((svg_h * scale).round() as u32).max(1);

    let mut pixmap = tiny_skia::Pixmap::new(px_w, px_h).ok_or_else(|| {
        RenderError::PixmapAlloc(format!("failed to allocate {px_w}x{px_h} pixmap"))
    })?;

    let scale_f32 = scale as f32;
    let transform = tiny_skia::Transform::from_scale(scale_f32, scale_f32);
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    let rgba = RgbaImage::from_premultiplied_rgba(px_w, px_h, pixmap.data())
        .map_err(|e| RenderError::PngEncode(e.to_string()))?;
    let png = encode_png(&rgba).map_err(|e| RenderError::PngEncode(e.to_string()))?;
    Ok((png, px_w, px_h))
}

/// Builds the cross-tool `.sculta-meta.json` sidecar descriptor for a rendered [`Scene2D`].
#[must_use]
pub fn build_sculta_meta(
    scene: &Scene2D,
    tool_version: &str,
    source_sha256: &str,
    artifact_path: &str,
    format: &str,
    intrinsic_px: Option<[u32; 2]>,
) -> ScultaMeta {
    let tokens = ThemeTokens::for_theme(scene.theme);
    let mut semantic_anchors = BTreeMap::new();
    for node in &scene.nodes {
        semantic_anchors.insert(
            node.id.clone(),
            SemanticAnchor {
                bbox: [node.rect.x0, node.rect.y0, node.rect.x1, node.rect.y1],
                center: Some([
                    (node.rect.x0 + node.rect.x1) * 0.5,
                    (node.rect.y0 + node.rect.y1) * 0.5,
                ]),
                ports: node.ports.clone(),
            },
        );
    }

    let palette_tokens = BTreeMap::from([
        (String::from("background"), hex_rgb(tokens.background)),
        (String::from("surface"), hex_rgb(tokens.surface)),
        (String::from("primary_ink"), hex_rgb(tokens.primary_ink)),
        (String::from("muted_ink"), hex_rgb(tokens.muted_ink)),
        (String::from("accent"), hex_rgb(tokens.accent)),
        (String::from("border"), hex_rgb(tokens.border)),
    ]);

    let pad = scene.canvas_pad.max(0.0);
    let inner_x1 = (scene.width - pad).max(pad);
    let inner_y1 = (scene.height - pad).max(pad);
    let safe_zones = vec![SafeZone {
        name: String::from("canvas_inner"),
        bbox: [pad, pad, inner_x1, inner_y1],
    }];

    ScultaMeta {
        schema_version: String::from(SCHEMA_VERSION),
        producer: ProducerMeta {
            tool: String::from("sculta-2d"),
            version: tool_version.to_owned(),
            source_sha256: source_sha256.to_owned(),
        },
        artifact_path: artifact_path.to_owned(),
        format: format.to_owned(),
        units: scene.units.clone(),
        bounds: Some(BoundsMeta {
            width: scene.width,
            height: scene.height,
            intrinsic_px,
        }),
        semantic_anchors,
        palette_tokens,
        safe_zones,
        timing_cues: Vec::new(),
        keepouts_3d: Vec::new(),
        document_version: None,
    }
}
