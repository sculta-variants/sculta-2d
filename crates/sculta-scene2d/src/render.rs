//! Deterministic SVG emitter, `tiny-skia` PNG proof renderer, and `.sculta-meta.json` builder.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Write as _};
use std::sync::Arc;

use sculta_core::lint::Rect2D;
use sculta_core::meta::{
    BoundsMeta, ProducerMeta, SCHEMA_VERSION, SafeZone, ScultaMeta, SemanticAnchor,
};
use sculta_core::proof::{RgbaImage, encode_png};

use crate::fonts::{FontInkMeasurer, FontRegistry, verify_font_registry};
use crate::ir::{
    DimensionKind, NodeKind, Scene2D, SceneEdge, SceneGraphic, SceneNode, StrokeStyle, TextAnchor,
};
use crate::lint::{
    arc_sweep_deg, hard_inner_bounds, is_full_circle_arc, is_supported_units, rect_is_valid,
    unit_scale_is_valid, validate_graphic,
};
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

pub(crate) fn escape_xml(input: &str) -> String {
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

pub(crate) fn split_lines(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut ends_with_break = false;
    for (range, ending) in cosmic_text::LineIter::new(text) {
        lines.push(text[range].to_owned());
        ends_with_break = ending != cosmic_text::LineEnding::None;
    }
    if ends_with_break {
        lines.push(String::new());
    }
    lines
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

fn format_scale(val: f64) -> String {
    if !val.is_finite() {
        return String::from("1");
    }
    let clean = if val.abs() < 1e-9 { 0.0 } else { val };
    let formatted = format!("{clean:.6}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        String::from("0")
    } else {
        trimmed.to_owned()
    }
}

/// Shared derived geometry for linear, radial, and diametric [`SceneGraphic::Dimension`]
/// annotations, consumed uniformly by `lint.rs`, `render.rs`, and `dxf.rs`.
#[derive(Debug, Clone)]
pub struct DimensionGeometry {
    /// Extension lines (linear dimensions when `offset.abs() > 1e-6`).
    pub extension_lines: Vec<([f64; 2], [f64; 2])>,
    /// Main dimension line (`Linear`: `d0 -> d1`, `Radial`: `p0 -> end`, `Diameter`: `p0 -> end`).
    pub main_line: ([f64; 2], [f64; 2]),
    /// Filled triangular arrowhead wedges (`[tip, base_left, base_right]`).
    pub wedges: Vec<[[f64; 2]; 3]>,
    /// Center-mark cross segments (`Radial`: at `p0`; `Diameter`: at midpoint of `p0` and `p1`).
    pub center_marks: Vec<([f64; 2], [f64; 2])>,
    /// Label anchor position (horizontal `Middle`, baseline `text_pos[1]`).
    pub text_pos: [f64; 2],
    /// Clockwise angle of the readable baseline.
    pub rotation_deg: f64,
    /// Measured, rotated ink quad per nonblank line in scene coordinates.
    pub text_ink: Vec<[[f64; 2]; 4]>,
    /// DXF `DIMENSION` definition point (`Linear`: `d1`, `Radial`: `p0`, `Diameter`: `p0`).
    pub def_point: [f64; 2],
    /// Measured physical distance in render units (`|p1 - p0|`).
    pub measurement_render: f64,
    /// Radial/diametric leader extension length in render units (`0.0` for linear).
    pub leader_len_render: f64,
}

fn pt_is_finite(pt: [f64; 2]) -> bool {
    pt[0].is_finite() && pt[1].is_finite()
}

fn dim_arrow_wedge(tip: [f64; 2], dir_x: f64, dir_y: f64) -> [[f64; 2]; 3] {
    let len = 6.0;
    let half_w = 2.4;
    let bx = tip[0] - dir_x * len;
    let by = tip[1] - dir_y * len;
    let px = -dir_y * half_w;
    let py = dir_x * half_w;
    [tip, [bx + px, by + py], [bx - px, by - py]]
}

impl FontInkMeasurer {
    /// Measure dimension text before translation or rotation. Store on the dimension so
    /// font-free SVG and DXF export use the very same metrics as the producer.
    #[must_use]
    pub fn measure_dimension_ink(&self, label: &str, font_size: f64) -> Vec<Rect2D> {
        dimension_lines(label, font_size, Some(self))
    }
}

fn dimension_lines(label: &str, size: f64, fonts: Option<&FontInkMeasurer>) -> Vec<Rect2D> {
    split_lines(label)
        .iter()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, line)| {
            let y = i as f64 * size * 1.3;
            fonts
                .and_then(|m| {
                    m.measure_graphic_text_ink(
                        [0.0, y],
                        line,
                        size,
                        500,
                        true,
                        TextAnchor::Middle,
                        0.0,
                    )
                })
                .unwrap_or_else(|| {
                    // Default mono advances are 0.6 em. Reserve the full line
                    // cell for diacritics and a descent for letters below the baseline.
                    let half = line.chars().count() as f64 * size * 0.30;
                    let ascent = if line.is_ascii() { 0.8 } else { 1.0 };
                    let desc = if line.is_ascii()
                        && !line.contains(['g', 'j', 'p', 'q', 'y', ',', '_', '(', ')', '[', ']'])
                    {
                        0.02
                    } else {
                        0.25
                    };
                    Rect2D::new(-half, y - size * ascent, half, y + size * desc)
                })
        })
        .collect()
}

/// Single pose for SVG, proof, anonymous DXF blocks, clipping, and strict collision tests.
/// Old scenes without baked metrics use the bundled faces or conservative mono metrics.
#[must_use]
pub fn compute_dimension_geometry(graphic: &SceneGraphic) -> Option<DimensionGeometry> {
    let SceneGraphic::Dimension {
        kind,
        p0,
        p1,
        offset,
        label,
        label_ink,
        font_size,
        stroke_width,
        ..
    } = graphic
    else {
        return None;
    };
    let (p0, p1, offset) = (*p0, *p1, *offset);
    if !pt_is_finite(p0)
        || !pt_is_finite(p1)
        || !offset.is_finite()
        || !font_size.is_finite()
        || *font_size <= 0.0
        || !stroke_width.is_finite()
        || *stroke_width <= 0.0
    {
        return None;
    }
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len = dx.hypot(dy);
    if !len.is_finite() || len <= 1e-9 {
        return None;
    }
    let (ux, uy) = (dx / len, dy / len);
    let measured;
    // Cached ink must cover exactly the painted lines, including after deserialization.
    let lines = if label_ink.is_empty()
        || label_ink.len()
            != cosmic_text::LineIter::new(label)
                .filter(|(range, _)| !label[range.clone()].trim().is_empty())
                .count()
    {
        #[cfg(feature = "bundled-fonts")]
        let fonts = crate::lint::bundled_ink_measurer();
        #[cfg(not(feature = "bundled-fonts"))]
        let fonts = None;
        measured = dimension_lines(label, *font_size, fonts);
        &measured
    } else {
        label_ink
    };
    if lines.iter().any(|&r| !rect_is_valid(r)) {
        return None;
    }
    let ink = lines
        .iter()
        .copied()
        .reduce(|a, b| {
            Rect2D::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        })
        .unwrap_or(Rect2D::new(0.0, 0.0, 0.0, 0.0));
    let gap = stroke_width * 0.5 + 3.0;
    let mut geom = DimensionGeometry {
        extension_lines: Vec::new(),
        main_line: (p0, p1),
        wedges: vec![dim_arrow_wedge(p1, ux, uy)],
        center_marks: Vec::new(),
        text_pos: p1,
        rotation_deg: 0.0,
        text_ink: Vec::new(),
        def_point: p0,
        measurement_render: len,
        leader_len_render: 0.0,
    };
    match kind {
        DimensionKind::Linear => {
            let d0 = [p0[0] - uy * offset, p0[1] + ux * offset];
            let d1 = [p1[0] - uy * offset, p1[1] + ux * offset];
            geom.main_line = (d0, d1);
            geom.def_point = d1;
            geom.wedges = vec![dim_arrow_wedge(d0, -ux, -uy), dim_arrow_wedge(d1, ux, uy)];
            if offset.abs() > 1e-6 {
                geom.extension_lines = vec![(p0, d0), (p1, d1)];
            }
            // Canonical half-turn: reversed witnesses cannot invert the text.
            geom.rotation_deg = (dy.atan2(dx).to_degrees() + 90.0).rem_euclid(180.0) - 90.0;
            let (sin, cos) = geom.rotation_deg.to_radians().sin_cos();
            // Compact dimensions sit above the shaft. When there is enough
            // witness length for a full line and both clearances, place below
            // with a bounded standoff. Reversing the span never flips the label.
            let clearance = gap.max(stroke_width * 0.5 + (offset.abs() / 4.0).min(0.8 * font_size));
            let short = ink.width() + 2.0 * gap > len;
            let below =
                !short && offset.abs() >= ink.height().max(font_size * 1.3) + 2.0 * clearance;
            let shift = if below {
                clearance - ink.y0
            } else {
                -gap - ink.y1
            };
            // When the text cannot fit between witnesses, end before the first arrow.
            let along = if short {
                -len * 0.5 - gap - ink.x1
            } else {
                0.0
            };
            geom.text_pos = [
                (d0[0] + d1[0]) * 0.5 - sin * shift + cos * along,
                (d0[1] + d1[1]) * 0.5 + cos * shift + sin * along,
            ];
        }
        DimensionKind::Radial | DimensionKind::Diameter => {
            let end = [p1[0] + ux * offset.abs(), p1[1] + uy * offset.abs()];
            geom.main_line = (p0, end);
            geom.leader_len_render = offset.abs();
            let [cx, cy] = if *kind == DimensionKind::Diameter {
                geom.wedges.insert(0, dim_arrow_wedge(p0, -ux, -uy));
                [(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5]
            } else {
                p0
            };
            geom.center_marks = vec![
                ([cx - 3.0, cy], [cx + 3.0, cy]),
                ([cx, cy - 3.0], [cx, cy + 3.0]),
            ];
            // A horizontal label beyond the terminal Y plane clears the entire leader.
            // For shallow leaders also keep the near edge past the circumference.
            let x = if ux.abs() <= uy.abs() {
                end[0]
            } else if ux > 0.0 {
                end[0].max(p1[0] + gap - ink.x0)
            } else {
                end[0].min(p1[0] - gap - ink.x1)
            };
            let y = if uy > 0.0 {
                end[1] + gap - ink.y0
            } else {
                end[1] - gap - ink.y1
            };
            geom.text_pos = [x, y];
        }
    }
    let (sin, cos) = geom.rotation_deg.to_radians().sin_cos();
    for r in lines {
        let quad = [[r.x0, r.y0], [r.x1, r.y0], [r.x1, r.y1], [r.x0, r.y1]].map(|[x, y]| {
            [
                geom.text_pos[0] + cos * x - sin * y,
                geom.text_pos[1] + sin * x + cos * y,
            ]
        });
        if !quad.iter().copied().all(pt_is_finite) {
            return None;
        }
        geom.text_ink.push(quad);
    }

    let all_finite = geom
        .extension_lines
        .iter()
        .all(|&(a, b)| pt_is_finite(a) && pt_is_finite(b))
        && pt_is_finite(geom.main_line.0)
        && pt_is_finite(geom.main_line.1)
        && geom
            .wedges
            .iter()
            .all(|w| pt_is_finite(w[0]) && pt_is_finite(w[1]) && pt_is_finite(w[2]))
        && geom
            .center_marks
            .iter()
            .all(|&(a, b)| pt_is_finite(a) && pt_is_finite(b))
        && pt_is_finite(geom.text_pos)
        && pt_is_finite(geom.def_point)
        && geom.measurement_render.is_finite()
        && geom.leader_len_render.is_finite();

    all_finite.then_some(geom)
}

fn dash_attr(style: StrokeStyle) -> &'static str {
    match style {
        StrokeStyle::Solid => "",
        StrokeStyle::Dashed => " stroke-dasharray=\"6 4\"",
        StrokeStyle::Dotted => " stroke-dasharray=\"2 3\"",
    }
}

pub(crate) fn font_family_attrs(sans_family: &str, mono_family: &str) -> (String, String) {
    let sans_attr = format!("{}, sans-serif", escape_xml(sans_family));
    let mono_attr = if mono_family == sans_family {
        format!("{}, monospace", escape_xml(mono_family))
    } else {
        format!(
            "{}, {}, monospace",
            escape_xml(mono_family),
            escape_xml(sans_family)
        )
    };
    (sans_attr, mono_attr)
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared graphic text SVG emission ensures render and lint produce identical markup"
)]
pub(crate) fn write_graphic_text_svg(
    out: &mut String,
    indent: &str,
    group_attrs: &str,
    pos: [f64; 2],
    text: &str,
    font_size: f64,
    font_weight: u16,
    anchor: TextAnchor,
    rotation_deg: f64,
    font_family: &str,
    fill: &str,
) -> bool {
    if text.is_empty() {
        return false;
    }
    let lines = split_lines(text);
    if lines.is_empty() || lines.iter().all(|l| l.is_empty()) {
        return false;
    }
    let x_str = format_num(pos[0]);
    let transform = if rotation_deg.abs() > 1e-6 {
        format!(
            " transform=\"rotate({} {} {})\"",
            format_num(rotation_deg),
            x_str,
            format_num(pos[1])
        )
    } else {
        String::new()
    };
    if !group_attrs.is_empty() || !transform.is_empty() {
        let _ = writeln!(out, "{indent}<g{group_attrs}{transform}>");
        let inner_indent = format!("{indent}  ");
        write_multiline_text(
            out,
            &inner_indent,
            &x_str,
            pos[1],
            Some(anchor.as_str()),
            font_family,
            font_size,
            font_weight,
            fill,
            &lines,
        );
        let _ = writeln!(out, "{indent}</g>");
    } else {
        write_multiline_text(
            out,
            indent,
            &x_str,
            pos[1],
            Some(anchor.as_str()),
            font_family,
            font_size,
            font_weight,
            fill,
            &lines,
        );
    }
    true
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
    lines: &[String],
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

/// Local first title and subtitle baselines, including leading/trailing blank lines.
pub(crate) fn header_baselines(node: &SceneNode) -> (f64, f64, f64) {
    let [x, y] = node
        .presentation
        .header_origin
        .unwrap_or([12.0, node.font_size + 7.0]);
    let count = split_lines(&node.label).len();
    let sub = effective_sublabel_size(node.font_size);
    let sy = if count == 0 {
        y - node.font_size + sub
    } else {
        y + (count - 1) as f64 * node.font_size * 1.3 + sub * 1.3 + 2.0
    };
    (x, y, sy)
}

pub(crate) fn frame_stroke_width(kind: NodeKind, tokens: ThemeTokens) -> f64 {
    match kind {
        NodeKind::Room => tokens.stroke_width.max(1.5),
        NodeKind::Corridor => tokens.stroke_width.max(1.25),
        NodeKind::Modal => (tokens.stroke_width * 1.25).max(1.75),
        NodeKind::Screen => tokens.stroke_width,
        _ => tokens.zone_stroke_width,
    }
}

pub(crate) enum HeaderControl {
    Dots,
    Close,
    None,
}

pub(crate) fn header_chrome(node: &SceneNode) -> Option<(f64, HeaderControl)> {
    let bar = node.font_size + 14.0;
    if !matches!(node.kind, NodeKind::Modal | NodeKind::Screen)
        || bar <= 4.0
        || bar >= node.rect.height()
    {
        return None;
    }
    let control = match node.kind {
        NodeKind::Screen if node.rect.width() >= 80.0 && node.rect.height() >= 36.0 => {
            HeaderControl::Dots
        }
        NodeKind::Modal
            if node.presentation.dismissible != Some(false)
                && node.rect.width() >= 60.0
                && node.rect.height() >= 36.0 =>
        {
            HeaderControl::Close
        }
        _ => HeaderControl::None,
    };
    Some((bar, control))
}

fn render_container_svg(
    out: &mut String,
    node: &SceneNode,
    tokens: ThemeTokens,
    sans_attr: &str,
    mono_attr: &str,
) {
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
    let stroke_width = frame_stroke_width(node.kind, tokens);
    let _ = writeln!(
        out,
        "    <g data-sculta-id=\"{}\" data-role=\"{}\">",
        escape_xml(&node.id),
        node.kind.as_str(),
    );
    if node.kind == NodeKind::Corridor {
        let sw = format_num(stroke_width);
        let _ = writeln!(
            out,
            "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"{dash}/>",
        );
        if node.rect.width() >= 24.0 && node.rect.height() >= 24.0 {
            let inset = 3.0;
            let _ = writeln!(
                out,
                "      <rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"0.75\" opacity=\"0.35\"/>",
                format_num(node.rect.x0 + inset),
                format_num(node.rect.y0 + inset),
                format_num(node.rect.width() - 2.0 * inset),
                format_num(node.rect.height() - 2.0 * inset),
            );
        }
    } else {
        let _ = writeln!(
            out,
            "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"{r}\" ry=\"{r}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{}\"{dash}/>",
            format_num(stroke_width),
        );
    }
    if let Some((bar, control)) = header_chrome(node) {
        let bar_y = node.rect.y0 + bar;
        let _ = writeln!(
            out,
            "      <line x1=\"{x}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{stroke}\" stroke-width=\"1\"/>",
            format_num(bar_y),
            format_num(node.rect.x1),
            format_num(bar_y),
        );
        let ctrl_cy = (node.rect.y0 + bar_y) * 0.5;
        if matches!(control, HeaderControl::Dots) {
            for offset in [28.0_f64, 20.0, 12.0] {
                let _ = writeln!(
                    out,
                    "      <circle cx=\"{}\" cy=\"{}\" r=\"2.2\" fill=\"{stroke}\" opacity=\"0.45\"/>",
                    format_num(node.rect.x1 - offset),
                    format_num(ctrl_cy),
                );
            }
        } else if matches!(control, HeaderControl::Close) {
            let cx = node.rect.x1 - 14.0;
            let d = 3.5;
            let _ = writeln!(
                out,
                "      <path d=\"M {} {} L {} {} M {} {} L {} {}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"1.2\" stroke-linecap=\"round\"/>",
                format_num(cx - d),
                format_num(ctrl_cy - d),
                format_num(cx + d),
                format_num(ctrl_cy + d),
                format_num(cx + d),
                format_num(ctrl_cy - d),
                format_num(cx - d),
                format_num(ctrl_cy + d),
            );
        }
    }

    let (local_x, title_y, subtitle_y) = header_baselines(node);
    let tx = format_num(node.rect.x0 + local_x);
    let label_y0 = node.rect.y0 + title_y;
    let label_lines = split_lines(&node.label);
    if !label_lines.is_empty() {
        write_multiline_text(
            out,
            "      ",
            &tx,
            label_y0,
            None,
            sans_attr,
            node.font_size,
            600,
            &text_color,
            &label_lines,
        );
    }

    if let Some(sub) = node.sublabel.as_deref().filter(|s| !s.is_empty()) {
        let sub_lines = split_lines(sub);
        let sub_size = effective_sublabel_size(node.font_size);
        let sub_y0 = node.rect.y0 + subtitle_y;
        let muted_color = hex_rgb(tokens.muted_ink);
        write_multiline_text(
            out,
            "      ",
            &tx,
            sub_y0,
            None,
            mono_attr,
            sub_size,
            400,
            &muted_color,
            &sub_lines,
        );
    }

    let _ = writeln!(out, "    </g>");
}

pub(crate) fn solid_baselines(
    node: &SceneNode,
    cy: f64,
    titles: usize,
    subtitles: usize,
) -> (f64, f64) {
    let label_lh = node.font_size * 1.3;
    let sub_size = effective_sublabel_size(node.font_size);
    let sub_lh = sub_size * 1.3;
    let label_h = (titles as f64) * label_lh;
    let sub_h = (subtitles as f64) * sub_lh;
    let gap = if titles > 0 && subtitles > 0 {
        2.0
    } else {
        0.0
    };
    let top_y = cy - (label_h + gap + sub_h) * 0.5;

    (
        top_y + label_lh * 0.5 + node.font_size * 0.35,
        top_y + label_h + gap + sub_lh * 0.5 + sub_size * 0.35,
    )
}

fn render_solid_node_svg(
    out: &mut String,
    node: &SceneNode,
    tokens: ThemeTokens,
    sans_attr: &str,
    mono_attr: &str,
) {
    let rect_w = node.rect.width();
    let rect_h = node.rect.height();
    let x = format_num(node.rect.x0);
    let y = format_num(node.rect.y0);
    let w = format_num(rect_w);
    let h = format_num(rect_h);
    let r = format_num(node.radius);
    let fill = hex_rgb(node.fill);
    let stroke = hex_rgb(node.stroke);
    let text_color = hex_rgb(node.text_color);
    let muted_color = hex_rgb(tokens.muted_ink);
    let accent_color = hex_rgb(tokens.accent);
    let dash = if node.dashed {
        " stroke-dasharray=\"5 3\""
    } else {
        ""
    };
    let cx = format_num((node.rect.x0 + node.rect.x1) * 0.5);
    let mut cy = (node.rect.y0 + node.rect.y1) * 0.5;

    let _ = writeln!(
        out,
        "    <g data-sculta-id=\"{}\" data-role=\"{}\">",
        escape_xml(&node.id),
        node.kind.as_str(),
    );

    match node.kind {
        NodeKind::Projection => {
            // Borderless anchor container so flattened projection graphics remain unobstructed.
        }
        NodeKind::Store if rect_w >= 20.0 && rect_h >= 24.0 => {
            let rx = rect_w * 0.5;
            let ry = (rect_h * 0.14).clamp(4.0, 10.0);
            let top_cy = node.rect.y0 + ry;
            let bot_cy = node.rect.y1 - ry;
            let sw = format_num(tokens.stroke_width);
            let _ = writeln!(
                out,
                "      <path d=\"M {x} {} L {x} {} A {} {} 0 0 0 {} {} L {} {} Z\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"{dash}/>",
                format_num(top_cy),
                format_num(bot_cy),
                format_num(rx),
                format_num(ry),
                format_num(node.rect.x1),
                format_num(bot_cy),
                format_num(node.rect.x1),
                format_num(top_cy),
            );
            let _ = writeln!(
                out,
                "      <ellipse cx=\"{cx}\" cy=\"{}\" rx=\"{}\" ry=\"{}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"{dash}/>",
                format_num(top_cy),
                format_num(rx),
                format_num(ry),
            );
            cy += ry * 0.5;
        }
        NodeKind::Queue => {
            let sw = format_num(tokens.stroke_width);
            let _ = writeln!(
                out,
                "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"{r}\" ry=\"{r}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"{dash}/>",
            );
            if rect_w >= 28.0 {
                let inset = (rect_w * 0.12).clamp(6.0, 12.0);
                let lx = format_num(node.rect.x0 + inset);
                let rx1 = format_num(node.rect.x1 - inset);
                let y1 = format_num(node.rect.y1);
                let _ = writeln!(
                    out,
                    "      <line x1=\"{lx}\" y1=\"{y}\" x2=\"{lx}\" y2=\"{y1}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"/>",
                );
                let _ = writeln!(
                    out,
                    "      <line x1=\"{rx1}\" y1=\"{y}\" x2=\"{rx1}\" y2=\"{y1}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"/>",
                );
                if rect_w >= 48.0 {
                    let rx2 = format_num(node.rect.x1 - inset * 1.65);
                    let _ = writeln!(
                        out,
                        "      <line x1=\"{rx2}\" y1=\"{y}\" x2=\"{rx2}\" y2=\"{y1}\" stroke=\"{stroke}\" stroke-width=\"{sw}\" opacity=\"0.65\"/>",
                    );
                }
            }
        }
        NodeKind::Actor => {
            let actor_r = node.radius.max(8.0).min(rect_h * 0.4);
            let ar = format_num(actor_r);
            let sw = format_num(tokens.stroke_width);
            let _ = writeln!(
                out,
                "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"{ar}\" ry=\"{ar}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"{dash}/>",
            );
            if rect_w >= 20.0 && rect_h >= 20.0 {
                let stripe_h = (rect_h * 0.16).clamp(4.0, 7.0);
                let pad_x = (actor_r * 0.6).min(rect_w * 0.2);
                let _ = writeln!(
                    out,
                    "      <rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" rx=\"2\" ry=\"2\" fill=\"{accent_color}\" opacity=\"0.3\"/>",
                    format_num(node.rect.x0 + pad_x),
                    format_num(node.rect.y0 + 2.0),
                    format_num((rect_w - 2.0 * pad_x).max(4.0)),
                    format_num(stripe_h),
                );
            }
        }
        NodeKind::Service => {
            let sw = format_num(tokens.stroke_width);
            let _ = writeln!(
                out,
                "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"{r}\" ry=\"{r}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"{dash}/>",
            );
            if rect_w >= 24.0 && rect_h >= 16.0 {
                let inset_y = (node.radius * 0.6).min(rect_h * 0.25);
                let _ = writeln!(
                    out,
                    "      <rect x=\"{}\" y=\"{}\" width=\"3\" height=\"{}\" rx=\"1.5\" ry=\"1.5\" fill=\"{accent_color}\"/>",
                    format_num(node.rect.x0 + 2.0),
                    format_num(node.rect.y0 + inset_y),
                    format_num((rect_h - 2.0 * inset_y).max(4.0)),
                );
            }
        }
        NodeKind::Wall => {
            let sw = format_num(tokens.stroke_width);
            let _ = writeln!(
                out,
                "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"/>",
            );
        }
        NodeKind::Fixture => {
            let sw = format_num((tokens.stroke_width * 0.85).max(1.0));
            let _ = writeln!(
                out,
                "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"{r}\" ry=\"{r}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\" stroke-dasharray=\"4 3\"/>",
            );
        }
        NodeKind::Header => {
            let sw = format_num(tokens.stroke_width);
            let _ = writeln!(
                out,
                "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"2\" ry=\"2\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"{dash}/>",
            );
            let y1 = format_num(node.rect.y1);
            let _ = writeln!(
                out,
                "      <line x1=\"{x}\" y1=\"{y1}\" x2=\"{}\" y2=\"{y1}\" stroke=\"{accent_color}\" stroke-width=\"1.5\"/>",
                format_num(node.rect.x1),
            );
        }
        NodeKind::Nav => {
            let sw = format_num(tokens.stroke_width);
            let _ = writeln!(
                out,
                "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"2\" ry=\"2\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"{dash}/>",
            );
            if rect_h >= 12.0 {
                let _ = writeln!(
                    out,
                    "      <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{accent_color}\" stroke-width=\"2\"/>",
                    format_num(node.rect.x0 + 2.0),
                    format_num(node.rect.y0 + 3.0),
                    format_num(node.rect.x0 + 2.0),
                    format_num(node.rect.y1 - 3.0),
                );
            }
        }
        NodeKind::FormField => {
            let sw = format_num(tokens.stroke_width);
            let _ = writeln!(
                out,
                "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"3\" ry=\"3\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"{dash}/>",
            );
            if rect_w >= 12.0 && rect_h >= 10.0 {
                let _ = writeln!(
                    out,
                    "      <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{stroke}\" stroke-width=\"1\" opacity=\"0.35\"/>",
                    format_num(node.rect.x0 + 3.0),
                    format_num(node.rect.y0 + 2.0),
                    format_num(node.rect.x1 - 3.0),
                    format_num(node.rect.y0 + 2.0),
                );
            }
        }
        NodeKind::Btn => {
            let btn_sw = format_num((tokens.stroke_width * 1.25).max(1.75));
            use crate::ButtonVariant;
            // Shape remains distinguishable in grayscale, without changing target size.
            let btn_r = format_num(match node.presentation.button_variant {
                Some(ButtonVariant::Primary) => rect_h.min(rect_w) * 0.5,
                Some(ButtonVariant::Danger) => 1.0,
                Some(ButtonVariant::Secondary) => 4.0,
                None => node.radius.max(5.0),
            });
            let dash = if node.presentation.disabled {
                " stroke-dasharray=\"2 3\""
            } else {
                dash
            };
            let _ = writeln!(
                out,
                "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"{btn_r}\" ry=\"{btn_r}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{btn_sw}\"{dash}/>",
            );
        }
        _ => {
            let _ = writeln!(
                out,
                "      <rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"{h}\" rx=\"{r}\" ry=\"{r}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{}\"{dash}/>",
                format_num(tokens.stroke_width),
            );
        }
    }

    let label_lines = split_lines(&node.label);
    let sub_lines = node
        .sublabel
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(split_lines)
        .unwrap_or_default();

    let (label_y0, sub_y0) = solid_baselines(node, cy, label_lines.len(), sub_lines.len());
    let sub_size = effective_sublabel_size(node.font_size);
    if !label_lines.is_empty() {
        write_multiline_text(
            out,
            "      ",
            &cx,
            label_y0,
            Some("middle"),
            sans_attr,
            node.font_size,
            600,
            &text_color,
            &label_lines,
        );
    }
    if !sub_lines.is_empty() {
        write_multiline_text(
            out,
            "      ",
            &cx,
            sub_y0,
            Some("middle"),
            mono_attr,
            sub_size,
            400,
            &muted_color,
            &sub_lines,
        );
    }

    if let Some(marker) = node.presentation.required_marker {
        write_graphic_text_svg(
            out,
            "      ",
            "",
            [node.rect.x0 + marker.pos[0], node.rect.y0 + marker.pos[1]],
            "*",
            marker.font_size,
            600,
            TextAnchor::Start,
            0.0,
            sans_attr,
            &text_color,
        );
    }
    let _ = writeln!(out, "    </g>");
}

fn write_dim_wedge_polygon(out: &mut String, wedge: &[[f64; 2]; 3], color: &str) {
    let _ = writeln!(
        out,
        "      <polygon points=\"{},{} {},{} {},{}\" fill=\"{color}\"/>",
        format_num(wedge[0][0]),
        format_num(wedge[0][1]),
        format_num(wedge[1][0]),
        format_num(wedge[1][1]),
        format_num(wedge[2][0]),
        format_num(wedge[2][1]),
    );
}

fn render_graphic_svg(out: &mut String, graphic: &SceneGraphic, sans_attr: &str, mono_attr: &str) {
    if validate_graphic(graphic).is_err() {
        return;
    }
    match graphic {
        SceneGraphic::Line {
            id,
            layer,
            p0,
            p1,
            stroke,
            stroke_width,
            style,
            ..
        } => {
            let cap = if matches!(layer.as_str(), "DOORS" | "WINDOWS") && id.ends_with("_break") {
                "butt"
            } else {
                "round"
            };
            let _ = writeln!(
                out,
                "    <line data-sculta-id=\"{}\" data-layer=\"{}\" x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"{}\" stroke-linecap=\"{cap}\"{}/>",
                escape_xml(id),
                escape_xml(layer),
                format_num(p0[0]),
                format_num(p0[1]),
                format_num(p1[0]),
                format_num(p1[1]),
                hex_rgb(*stroke),
                format_num(*stroke_width),
                dash_attr(*style),
            );
        }
        SceneGraphic::Polyline {
            id,
            layer,
            points,
            closed,
            stroke,
            fill,
            stroke_width,
            style,
            ..
        } => {
            let mut path_data = String::new();
            for (idx, pt) in points.iter().enumerate() {
                let cmd = if idx == 0 { 'M' } else { 'L' };
                let _ = write!(
                    path_data,
                    "{cmd} {} {} ",
                    format_num(pt[0]),
                    format_num(pt[1])
                );
            }
            if *closed {
                path_data.push('Z');
            }
            let path_data = path_data.trim_end();
            let fill_attr = fill.map_or_else(|| String::from("none"), hex_rgb);
            let _ = writeln!(
                out,
                "    <path data-sculta-id=\"{}\" data-layer=\"{}\" d=\"{path_data}\" fill=\"{fill_attr}\" stroke=\"{}\" stroke-width=\"{}\" stroke-linejoin=\"round\" stroke-linecap=\"round\"{}/>",
                escape_xml(id),
                escape_xml(layer),
                hex_rgb(*stroke),
                format_num(*stroke_width),
                dash_attr(*style),
            );
        }
        SceneGraphic::Arc {
            id,
            layer,
            center,
            radius,
            start_deg,
            end_deg,
            ccw,
            stroke,
            stroke_width,
            style,
            ..
        } => {
            if is_full_circle_arc(*start_deg, *end_deg, *ccw) {
                let _ = writeln!(
                    out,
                    "    <circle data-sculta-id=\"{}\" data-layer=\"{}\" cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\"{}/>",
                    escape_xml(id),
                    escape_xml(layer),
                    format_num(center[0]),
                    format_num(center[1]),
                    format_num(*radius),
                    hex_rgb(*stroke),
                    format_num(*stroke_width),
                    dash_attr(*style),
                );
                return;
            }
            let s_rad = start_deg.to_radians();
            let e_rad = end_deg.to_radians();
            let sx = center[0] + radius * s_rad.cos();
            let sy = center[1] + radius * s_rad.sin();
            let ex = center[0] + radius * e_rad.cos();
            let ey = center[1] + radius * e_rad.sin();
            let span = arc_sweep_deg(*start_deg, *end_deg, *ccw);
            let sweep_flag = u8::from(!*ccw);
            let large_arc = u8::from(span > 180.0);
            let r_str = format_num(*radius);
            let d = format!(
                "M {} {} A {r_str} {r_str} 0 {large_arc} {sweep_flag} {} {}",
                format_num(sx),
                format_num(sy),
                format_num(ex),
                format_num(ey),
            );
            let _ = writeln!(
                out,
                "    <path data-sculta-id=\"{}\" data-layer=\"{}\" d=\"{d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\" stroke-linecap=\"round\"{}/>",
                escape_xml(id),
                escape_xml(layer),
                hex_rgb(*stroke),
                format_num(*stroke_width),
                dash_attr(*style),
            );
        }
        SceneGraphic::Circle {
            id,
            layer,
            center,
            radius,
            stroke,
            fill,
            stroke_width,
            style,
            ..
        } => {
            let fill_attr = fill.map_or_else(|| String::from("none"), hex_rgb);
            let _ = writeln!(
                out,
                "    <circle data-sculta-id=\"{}\" data-layer=\"{}\" cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"{fill_attr}\" stroke=\"{}\" stroke-width=\"{}\"{}/>",
                escape_xml(id),
                escape_xml(layer),
                format_num(center[0]),
                format_num(center[1]),
                format_num(*radius),
                hex_rgb(*stroke),
                format_num(*stroke_width),
                dash_attr(*style),
            );
        }
        SceneGraphic::Dimension {
            id,
            layer,
            kind,
            label,
            stroke,
            text_color,
            font_size,
            stroke_width,
            ..
        } => {
            let Some(geom) = compute_dimension_geometry(graphic) else {
                return;
            };
            let stroke_hex = hex_rgb(*stroke);
            let text_hex = hex_rgb(*text_color);
            let ext_sw = format_num((*stroke_width * 0.75).max(0.75));
            let main_sw = format_num(*stroke_width);
            let _ = writeln!(
                out,
                "    <g data-sculta-id=\"{}\" data-layer=\"{}\" data-role=\"dimension-{}\">",
                escape_xml(id),
                escape_xml(layer),
                kind.as_str(),
            );
            if !geom.center_marks.is_empty() {
                let mut d = String::new();
                for &(a, b) in &geom.center_marks {
                    if !d.is_empty() {
                        d.push(' ');
                    }
                    let _ = write!(
                        d,
                        "M {} {} L {} {}",
                        format_num(a[0]),
                        format_num(a[1]),
                        format_num(b[0]),
                        format_num(b[1]),
                    );
                }
                let _ = writeln!(
                    out,
                    "      <path d=\"{d}\" fill=\"none\" stroke=\"{stroke_hex}\" stroke-width=\"{ext_sw}\"/>",
                );
            }
            for &(a, b) in &geom.extension_lines {
                let _ = writeln!(
                    out,
                    "      <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{stroke_hex}\" stroke-width=\"{ext_sw}\"/>",
                    format_num(a[0]),
                    format_num(a[1]),
                    format_num(b[0]),
                    format_num(b[1]),
                );
            }
            let _ = writeln!(
                out,
                "      <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{stroke_hex}\" stroke-width=\"{main_sw}\"/>",
                format_num(geom.main_line.0[0]),
                format_num(geom.main_line.0[1]),
                format_num(geom.main_line.1[0]),
                format_num(geom.main_line.1[1]),
            );
            for wedge in &geom.wedges {
                write_dim_wedge_polygon(out, wedge, &stroke_hex);
            }
            if !label.is_empty() {
                write_graphic_text_svg(
                    out,
                    "      ",
                    "",
                    geom.text_pos,
                    label,
                    *font_size,
                    500,
                    TextAnchor::Middle,
                    geom.rotation_deg,
                    mono_attr,
                    &text_hex,
                );
            }
            let _ = writeln!(out, "    </g>");
        }
        SceneGraphic::Text {
            id,
            layer,
            pos,
            text,
            font_size,
            color,
            anchor,
            rotation_deg,
            monospace,
            ..
        } => {
            let family = if *monospace { mono_attr } else { sans_attr };
            let fill = hex_rgb(*color);
            let group_attrs = format!(
                " data-sculta-id=\"{}\" data-layer=\"{}\"",
                escape_xml(id),
                escape_xml(layer),
            );
            write_graphic_text_svg(
                out,
                "    ",
                &group_attrs,
                *pos,
                text,
                *font_size,
                400,
                *anchor,
                *rotation_deg,
                family,
                &fill,
            );
        }
    }
}

/// Emits a deterministic, self-contained SVG 1.1 representation of `scene` using the
/// default `IBM Plex Sans` / `JetBrains Mono` family stacks.
#[must_use]
pub fn render_svg(scene: &Scene2D) -> String {
    render_svg_with_families(scene, "IBM Plex Sans", "JetBrains Mono", false)
}

pub(crate) fn render_svg_with_families(
    scene: &Scene2D,
    sans_family: &str,
    mono_family: &str,
    proof: bool,
) -> String {
    let (sans_attr, mono_attr) = font_family_attrs(sans_family, mono_family);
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
    if matches!(scene.units.as_str(), "mm" | "m" | "in") {
        let _ = writeln!(
            out,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w_str}px\" height=\"{h_str}px\" viewBox=\"0 0 {w_str} {h_str}\" data-sculta-units=\"{}\" data-sculta-unit-scale=\"{}\">",
            escape_xml(&scene.units),
            format_scale(scene.world_scale()),
        );
    } else {
        let _ = writeln!(
            out,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w_str}{unit}\" height=\"{h_str}{unit}\" viewBox=\"0 0 {w_str} {h_str}\">"
        );
    }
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
    // The backdrop is opaque. Blend once, avoiding an isolated full-canvas layer.
    let grid_hex = hex_rgb(std::array::from_fn(|i| {
        (0.14 * f64::from(tokens.accent[i]) + 0.86 * f64::from(tokens.background[i])).round() as u8
    }));
    // resvg samples a tiled pattern at every pixel. Emit its sparse strokes
    // directly for proofs, keeping expansion bounded on very large canvases.
    let direct_grid = proof && safe_w + safe_h <= 24.0 * 4096.0;
    if scene.theme == ThemeId::Blueprint && !direct_grid {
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

    if scene.theme == ThemeId::Blueprint && direct_grid {
        // The tile clips the outer half of its 0.6-unit top and left strokes.
        let _ = writeln!(out, "  <g fill=\"{grid_hex}\">");
        for x in (0..safe_w.ceil() as usize).step_by(24) {
            let _ = writeln!(
                out,
                "    <rect x=\"{x}\" width=\"0.3\" height=\"{h_str}\"/>"
            );
        }
        for y in (0..safe_h.ceil() as usize).step_by(24) {
            let _ = writeln!(
                out,
                "    <rect y=\"{y}\" width=\"{w_str}\" height=\"0.3\"/>"
            );
        }
        let _ = writeln!(out, "  </g>");
    } else if scene.theme == ThemeId::Blueprint {
        let _ = writeln!(
            out,
            "  <rect id=\"sculta-blueprint-grid\" x=\"0\" y=\"0\" width=\"100%\" height=\"100%\" fill=\"url(#sculta-bp-grid)\"/>"
        );
    }

    let mut nodes_ordered: Vec<&SceneNode> = scene.nodes.iter().collect();
    nodes_ordered.sort_by(|a, b| a.z_order.cmp(&b.z_order).then_with(|| a.id.cmp(&b.id)));

    // Layer 1: containers (zones & groups).
    let _ = writeln!(out, "  <g id=\"sculta-layer-zones\">");
    for node in nodes_ordered.iter().filter(|n| n.kind.is_container()) {
        render_container_svg(&mut out, node, tokens, &sans_attr, &mono_attr);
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
    for node in nodes_ordered.iter().filter(|n| !n.kind.is_container()) {
        render_solid_node_svg(&mut out, node, tokens, &sans_attr, &mono_attr);
    }
    let _ = writeln!(out, "  </g>");

    // Layer 3.5: vector/CAD/architectural graphics (omitted when empty for byte-identical Phase 2.2 SVG).
    if !scene.graphics.is_empty() {
        let mut graphics_ordered: Vec<&SceneGraphic> = scene.graphics.iter().collect();
        graphics_ordered.sort_by(|a, b| a.id().cmp(b.id()));
        let _ = writeln!(out, "  <g id=\"sculta-layer-graphics\">");
        for graphic in graphics_ordered {
            render_graphic_svg(&mut out, graphic, &sans_attr, &mono_attr);
        }
        let _ = writeln!(out, "  </g>");
    }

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
            &sans_attr,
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

fn has_visible_xml_text(s: &str) -> bool {
    s.chars()
        .any(|c| is_valid_xml_char(c) && !c.is_whitespace())
}

fn scene_has_rendered_text(scene: &Scene2D) -> bool {
    scene.nodes.iter().any(|n| {
        n.presentation.required_marker.is_some()
            || has_visible_xml_text(&n.label)
            || n.sublabel.as_deref().is_some_and(has_visible_xml_text)
    }) || scene.labels.iter().any(|l| has_visible_xml_text(&l.text))
        || scene.graphics.iter().any(|g| match g {
            SceneGraphic::Dimension { label, .. } => has_visible_xml_text(label),
            SceneGraphic::Text { text, .. } => has_visible_xml_text(text),
            SceneGraphic::Line { .. }
            | SceneGraphic::Polyline { .. }
            | SceneGraphic::Arc { .. }
            | SceneGraphic::Circle { .. } => false,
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
    if !is_supported_units(&scene.units) {
        return Err(RenderError::InvalidScene(format!(
            "unsupported scene units `{}`; expected one of \"px\", \"pt\", \"mm\", \"m\", or \"in\"",
            scene.units
        )));
    }
    if !unit_scale_is_valid(&scene.units, scene.unit_scale) {
        return Err(RenderError::InvalidScene(format!(
            "scene unit_scale {} is invalid for units `{}`",
            scene.unit_scale, scene.units
        )));
    }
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
    let scale = scene.world_scale();
    if !(scene.width / scale).is_finite() || !(scene.height / scale).is_finite() {
        return Err(RenderError::InvalidScene(format!(
            "projected canvas bounds overflow finite range for {}x{} at unit_scale={}",
            scene.width, scene.height, scale
        )));
    }
    for node in &scene.nodes {
        if !node.font_size.is_finite() || node.font_size <= 0.0 {
            return Err(RenderError::InvalidScene(format!(
                "invalid font_size on node `{}`",
                node.id
            )));
        }
    }
    for label in &scene.labels {
        if !label.font_size.is_finite() || label.font_size <= 0.0 {
            return Err(RenderError::InvalidScene(format!(
                "invalid font_size on label `{}`",
                label.id
            )));
        }
    }
    for graphic in &scene.graphics {
        if let Err(reason) = validate_graphic(graphic) {
            return Err(RenderError::InvalidScene(format!(
                "graphic `{}` has {reason}",
                graphic.id()
            )));
        }
    }

    let (opt, svg) = if scene_has_rendered_text(scene) {
        let verified =
            verify_font_registry(fonts).map_err(|e| RenderError::NoUsableFonts(e.to_string()))?;
        let fontdb = verified.build_usvg_fontdb();
        let svg =
            render_svg_with_families(scene, &verified.sans_family, &verified.mono_family, true);
        let opt = usvg::Options {
            font_family: verified.sans_family,
            fontdb,
            ..usvg::Options::default()
        };
        (opt, svg)
    } else {
        let opt = usvg::Options {
            font_family: String::from("IBM Plex Sans"),
            fontdb: Arc::new(usvg::fontdb::Database::new()),
            ..usvg::Options::default()
        };
        (
            opt,
            render_svg_with_families(scene, "IBM Plex Sans", "JetBrains Mono", true),
        )
    };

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
///
/// Validates supported units, finite positive canvas bounds with valid `canvas_pad`,
/// finite non-inverted node rectangles, and finite port coordinates before emitting metadata.
pub fn build_sculta_meta(
    scene: &Scene2D,
    tool_version: &str,
    source_sha256: &str,
    artifact_path: &str,
    format: &str,
    intrinsic_px: Option<[u32; 2]>,
) -> Result<ScultaMeta, RenderError> {
    if !is_supported_units(&scene.units) {
        return Err(RenderError::InvalidScene(format!(
            "unsupported scene units `{}`; expected one of \"px\", \"pt\", \"mm\", \"m\", or \"in\"",
            scene.units
        )));
    }
    if !unit_scale_is_valid(&scene.units, scene.unit_scale) {
        return Err(RenderError::InvalidScene(format!(
            "scene unit_scale {} is invalid for units `{}`",
            scene.unit_scale, scene.units
        )));
    }
    let scale = scene.world_scale();
    let inner = hard_inner_bounds(scene).ok_or_else(|| {
        RenderError::InvalidScene(format!(
            "canvas dimensions/padding must be finite and leave positive interior area (width={}, height={}, canvas_pad={})",
            scene.width, scene.height, scene.canvas_pad
        ))
    })?;

    let world_w = scene.width / scale;
    let world_h = scene.height / scale;
    let safe_bbox = [
        inner.x0 / scale,
        inner.y0 / scale,
        inner.x1 / scale,
        inner.y1 / scale,
    ];
    if !world_w.is_finite() || !world_h.is_finite() || safe_bbox.iter().any(|v| !v.is_finite()) {
        return Err(RenderError::InvalidScene(format!(
            "projected canvas or safe-zone bounds overflow finite range at unit_scale={scale}"
        )));
    }

    for node in &scene.nodes {
        if !rect_is_valid(node.rect) {
            return Err(RenderError::InvalidScene(format!(
                "invalid or inverted rectangle on node `{}`",
                node.id
            )));
        }
        for (port_name, &[px, py]) in &node.ports {
            if !px.is_finite() || !py.is_finite() {
                return Err(RenderError::InvalidScene(format!(
                    "non-finite port coordinate on `{}.{port_name}` ([{px}, {py}])",
                    node.id
                )));
            }
        }
    }

    let tokens = ThemeTokens::for_theme(scene.theme);
    let mut semantic_anchors = BTreeMap::new();
    for node in &scene.nodes {
        let bbox = [
            node.rect.x0 / scale,
            node.rect.y0 / scale,
            node.rect.x1 / scale,
            node.rect.y1 / scale,
        ];
        let center = [
            ((node.rect.x0 + node.rect.x1) * 0.5) / scale,
            ((node.rect.y0 + node.rect.y1) * 0.5) / scale,
        ];
        if bbox.iter().any(|v| !v.is_finite()) || center.iter().any(|v| !v.is_finite()) {
            return Err(RenderError::InvalidScene(format!(
                "projected anchor bounds overflow finite range on node `{}`",
                node.id
            )));
        }
        let mut scaled_ports = BTreeMap::new();
        for (k, &[px, py]) in &node.ports {
            let sp = [px / scale, py / scale];
            if !sp[0].is_finite() || !sp[1].is_finite() {
                return Err(RenderError::InvalidScene(format!(
                    "projected port `{}.{k}` overflows finite range",
                    node.id
                )));
            }
            scaled_ports.insert(k.clone(), sp);
        }
        semantic_anchors.insert(
            node.id.clone(),
            SemanticAnchor {
                bbox,
                center: Some(center),
                ports: scaled_ports,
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

    let safe_zones = vec![SafeZone {
        name: String::from("canvas_inner"),
        bbox: safe_bbox,
    }];

    Ok(ScultaMeta {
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
            width: world_w,
            height: world_h,
            intrinsic_px,
        }),
        semantic_anchors,
        palette_tokens,
        safe_zones,
        timing_cues: Vec::new(),
        keepouts_3d: Vec::new(),
        document_version: None,
    })
}
