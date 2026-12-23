//! Zero-dependency, WASM-clean pure-Rust AutoCAD R2010 (`AC1024`) ASCII DXF writer
//! and structural validator (`parse_dxf_summary`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ir::{DimensionKind, NodeKind, Scene2D, SceneGraphic, StrokeStyle, TextAnchor};
use crate::lint::{
    is_full_circle_arc, is_supported_units, rect_is_valid, unit_scale_is_valid, validate_graphic,
};
use crate::render::{
    DimensionGeometry, RenderError, compute_dimension_geometry, effective_sublabel_size,
    split_lines,
};
use crate::theme::ThemeTokens;

const DXF_MAX_LAYER_BYTES: usize = 255;
const DXF_TEXT_MAX_CHARS: usize = 255;
const DXF_MTEXT_CHUNK_MAX_CHARS: usize = 250;
// SVG multiline advance is `1.3 * font_size`; DXF MTEXT default (1.0x) line spacing is `(5/3) * height`.
// Under exact spacing (`73 = 2`), `44 = 1.3 / (5/3) = 0.78` matches `1.3 * height` exactly.
const DXF_MTEXT_LINE_SPACING_EXACT: i64 = 2;
const DXF_MTEXT_LINE_SPACING_FACTOR: f64 = 0.78;

/// Structural summary parsed from an ASCII DXF document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxfSummary {
    /// AutoCAD version string from `$ACADVER` (e.g., `"AC1024"`).
    pub acad_version: String,
    /// Drawing insertion units from `$INSUNITS` (`0`=unitless, `1`=in, `4`=mm, `6`=m).
    pub insunits: i32,
    /// Declared layer names from the `TABLES` / `LAYER` table.
    pub layers: BTreeSet<String>,
    /// Declared block names from the `BLOCKS` section.
    pub blocks: BTreeSet<String>,
    /// Declared dimension style names from the `TABLES` / `DIMSTYLE` table.
    pub dimstyles: BTreeSet<String>,
    /// Entity counts in `ENTITIES` keyed by DXF entity type (e.g., `"LINE"`, `"LWPOLYLINE"`, `"ARC"`).
    pub entity_counts: BTreeMap<String, usize>,
}

fn is_forbidden_dxf_control(ch: char) -> bool {
    ch.is_control() || matches!(ch, '\u{0085}' | '\u{2028}' | '\u{2029}' | '\u{FEFF}')
}

fn is_forbidden_dxf_layer_char(ch: char) -> bool {
    matches!(
        ch,
        '<' | '>' | '/' | '\\' | '"' | ':' | ';' | '?' | '*' | '|' | '=' | ',' | '`'
    )
}

fn is_reserved_builtin_layer_upper(upper: &str) -> bool {
    matches!(upper, "0" | "DEFPOINTS" | "NODES" | "EDGES" | "LABELS")
}

/// Validates a user-authored CAD/export layer name against DXF R2010 symbol-table rules.
///
/// Rejects empty/whitespace-only names, names exceeding 255 bytes, DXF-forbidden symbol
/// characters (`< > / \ " : ; ? * | = , \``), control or Unicode line/paragraph/BOM
/// separator characters, and case-insensitive collisions with reserved built-in layers
/// (`0`, `DEFPOINTS`, `NODES`, `EDGES`, `LABELS`).
pub fn validate_layer_name(raw: &str) -> Result<(), &'static str> {
    if raw.trim().is_empty() {
        return Err("layer name must not be empty");
    }
    if raw.len() > DXF_MAX_LAYER_BYTES {
        return Err("layer name exceeds 255-byte DXF limit");
    }
    for ch in raw.chars() {
        if is_forbidden_dxf_control(ch) {
            return Err("layer name contains control or Unicode separator characters");
        }
        if is_forbidden_dxf_layer_char(ch) {
            return Err("layer name contains DXF-forbidden symbol characters");
        }
    }
    let upper = raw.trim().to_ascii_uppercase();
    if is_reserved_builtin_layer_upper(&upper) {
        return Err("layer name collides with reserved built-in DXF layer");
    }
    Ok(())
}

fn is_valid_dxf_table_layer_name(name: &str) -> bool {
    if name.trim().is_empty() || name.len() > DXF_MAX_LAYER_BYTES {
        return false;
    }
    !name
        .chars()
        .any(|ch| is_forbidden_dxf_control(ch) || is_forbidden_dxf_layer_char(ch))
}

fn truncate_utf8_bytes(s: &mut String, max_bytes: usize) {
    if s.len() <= max_bytes {
        return;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
}

/// Canonicalizes a user graphic layer name for DXF export so it is guaranteed legal and
/// never collides with built-in layers (`0`, `DEFPOINTS`, `NODES`, `EDGES`, `LABELS`).
fn canonicalize_user_layer(raw: &str) -> String {
    let replaced: String = raw
        .chars()
        .map(|ch| {
            if is_forbidden_dxf_control(ch) || is_forbidden_dxf_layer_char(ch) {
                '_'
            } else {
                ch
            }
        })
        .collect();
    let trimmed = replaced.trim();
    let mut upper = if trimmed.is_empty() {
        String::from("USER_LAYER")
    } else {
        trimmed.to_ascii_uppercase()
    };
    if is_reserved_builtin_layer_upper(&upper) {
        upper = format!("USER_{upper}");
    }
    truncate_utf8_bytes(&mut upper, DXF_MAX_LAYER_BYTES);
    if upper.trim().is_empty() {
        String::from("USER_LAYER")
    } else {
        upper
    }
}

struct HandleGen(u64);

impl HandleGen {
    const fn new() -> Self {
        Self(0x100)
    }

    fn next(&mut self) -> String {
        let handle = self.0;
        self.0 += 1;
        format!("{handle:X}")
    }

    fn peek(&self) -> String {
        format!("{:X}", self.0)
    }
}

struct WorldExtents {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl WorldExtents {
    fn new(world_w: f64, world_h: f64, origin: [f64; 2]) -> Self {
        Self {
            min_x: clean_zero(-origin[0]),
            min_y: clean_zero(-origin[1]),
            max_x: clean_zero(world_w - origin[0]),
            max_y: clean_zero(world_h - origin[1]),
        }
    }

    fn include_point(&mut self, pt: [f64; 2]) -> Result<(), RenderError> {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Err(RenderError::InvalidScene(String::from(
                "projected DXF coordinate overflowed finite range",
            )));
        }
        self.min_x = self.min_x.min(pt[0]);
        self.min_y = self.min_y.min(pt[1]);
        self.max_x = self.max_x.max(pt[0]);
        self.max_y = self.max_y.max(pt[1]);
        Ok(())
    }

    fn include_circle(&mut self, center: [f64; 2], radius: f64) -> Result<(), RenderError> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(RenderError::InvalidScene(String::from(
                "projected DXF radius overflowed finite range",
            )));
        }
        self.include_point([center[0] - radius, center[1] - radius])?;
        self.include_point([center[0] + radius, center[1] + radius])
    }

    fn ensure_finite(&self) -> Result<(), RenderError> {
        if self.min_x.is_finite()
            && self.min_y.is_finite()
            && self.max_x.is_finite()
            && self.max_y.is_finite()
        {
            Ok(())
        } else {
            Err(RenderError::InvalidScene(String::from(
                "projected DXF header extents overflowed finite range",
            )))
        }
    }
}

fn insunits_for(units: &str) -> i32 {
    match units {
        "mm" => 4,
        "m" => 6,
        "in" => 1,
        _ => 0,
    }
}

fn linetype_for_style(style: StrokeStyle) -> Option<&'static str> {
    match style {
        StrokeStyle::Solid => None,
        StrokeStyle::Dashed => Some("DASHED"),
        StrokeStyle::Dotted => Some("DOTTED"),
    }
}

fn clean_zero(val: f64) -> f64 {
    if val.abs() < 1e-9 { 0.0 } else { val }
}

fn format_float(val: f64) -> String {
    let clean = clean_zero(val);
    let raw = format!("{clean:.6}");
    let trimmed = raw.trim_end_matches('0');
    let out = if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_owned()
    };
    if out == "-0.0" {
        String::from("0.0")
    } else {
        out
    }
}

/// Normalizes an angle in degrees strictly into `[0.0, 360.0)` at the 6-decimal DXF
/// serialization precision so rounding can never produce `360.0`.
fn normalize_deg(deg: f64) -> f64 {
    let rem = deg.rem_euclid(360.0);
    let rounded = (rem * 1_000_000.0).round() / 1_000_000.0;
    if rounded <= 0.0 || rounded >= 360.0 {
        0.0
    } else {
        rounded
    }
}

/// Converts render-space Y-down `(x, y)` to physical Y-up world coordinates
/// `(x / s - origin[0], (H - y) / s - origin[1])`, rejecting overflow to `±inf` or `NaN`.
fn to_world_checked(
    pt: [f64; 2],
    scene_h: f64,
    scale: f64,
    origin: [f64; 2],
) -> Result<[f64; 2], RenderError> {
    let wx = clean_zero(pt[0] / scale - origin[0]);
    let wy = clean_zero((scene_h - pt[1]) / scale - origin[1]);
    if !wx.is_finite() || !wy.is_finite() {
        return Err(RenderError::InvalidScene(format!(
            "projected DXF coordinate [{}, {}] overflows finite range at unit_scale={scale}",
            pt[0], pt[1]
        )));
    }
    Ok([wx, wy])
}

fn scale_positive_checked(val: f64, scale: f64, what: &str) -> Result<f64, RenderError> {
    let out = val / scale;
    if !out.is_finite() || out <= 0.0 {
        return Err(RenderError::InvalidScene(format!(
            "projected DXF {what} ({val} / {scale}) is non-finite or non-positive"
        )));
    }
    Ok(out)
}

fn scale_nonneg_checked(val: f64, scale: f64, what: &str) -> Result<f64, RenderError> {
    let out = clean_zero(val / scale);
    if !out.is_finite() || out < 0.0 {
        return Err(RenderError::InvalidScene(format!(
            "projected DXF {what} ({val} / {scale}) is non-finite or negative"
        )));
    }
    Ok(out)
}

/// Converts render-space arc angles (`0°` = +X, `90°` = +Y down) and sweep direction into
/// DXF CCW Y-up `(start_deg, end_deg)` strictly in `[0.0, 360.0)`.
fn render_arc_to_dxf_angles(start_deg: f64, end_deg: f64, ccw: bool) -> (f64, f64) {
    if ccw {
        (normalize_deg(-start_deg), normalize_deg(-end_deg))
    } else {
        (normalize_deg(-end_deg), normalize_deg(-start_deg))
    }
}

fn rgb24(rgb: [u8; 3]) -> u32 {
    (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2])
}

fn sanitize_line_controls(line: &str) -> String {
    line.chars()
        .map(|ch| {
            if is_forbidden_dxf_control(ch) {
                ' '
            } else {
                ch
            }
        })
        .collect()
}

fn sanitized_lines(text: &str) -> Vec<String> {
    split_lines(text)
        .into_iter()
        .map(|l| sanitize_line_controls(&l))
        .collect()
}

fn has_visible_content(lines: &[String]) -> bool {
    lines.iter().any(|l| !l.trim().is_empty())
}

/// Escapes a single sanitized line for DXF `TEXT` (`%%` -> `%%%`, `^` -> `^ `).
fn escape_dxf_single_line_text(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len());
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == '^' {
            out.push_str("^ ");
        } else if ch == '%' && chars.get(idx + 1) == Some(&'%') {
            out.push_str("%%%");
        } else {
            out.push(ch);
        }
    }
    out
}

/// Encodes sanitized lines as atomic DXF `MTEXT` tokens and chunks them into pieces of at most
/// `DXF_MTEXT_CHUNK_MAX_CHARS` chars without splitting UTF-8 code points or escape sequences.
fn encode_mtext_chunks(lines: &[String], escape_dim_brackets: bool) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut current_chars = 0usize;

    let mut push_token = |tok: &str| {
        let tok_chars = tok.chars().count();
        if current_chars + tok_chars > DXF_MTEXT_CHUNK_MAX_CHARS && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
            current_chars = 0;
        }
        current.push_str(tok);
        current_chars += tok_chars;
    };

    for (line_idx, line) in lines.iter().enumerate() {
        if line_idx > 0 {
            push_token("\\P");
        }
        let chars: Vec<char> = line.chars().collect();
        let mut idx = 0usize;
        while idx < chars.len() {
            let ch = chars[idx];
            if escape_dim_brackets && ch == '<' && chars.get(idx + 1) == Some(&'>') {
                // Empty MTEXT formatting group breaks DXF `<>` measurement substitution while
                // decoding back to literal `<>` in `plain_text()`.
                push_token("<{}>");
                idx += 2;
                continue;
            }
            match ch {
                '\\' => push_token("\\\\"),
                '{' => push_token("\\{"),
                '}' => push_token("\\}"),
                '^' => push_token("^ "),
                '%' if chars.get(idx + 1) == Some(&'%') => push_token("%%%"),
                other => {
                    let mut buf = [0u8; 4];
                    push_token(other.encode_utf8(&mut buf));
                }
            }
            idx += 1;
        }
    }

    if !current.is_empty() || chunks.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn encode_dimension_override_text(label: &str) -> String {
    let lines = sanitized_lines(label);
    if !has_visible_content(&lines) {
        return String::from(" ");
    }
    let chunks = encode_mtext_chunks(&lines, true);
    chunks.concat()
}

fn write_pair(out: &mut String, code: i32, value: &str) {
    let _ = writeln!(out, "{code}");
    let _ = writeln!(out, "{value}");
}

fn write_float_pair(out: &mut String, code: i32, value: f64) {
    let _ = writeln!(out, "{code}");
    let _ = writeln!(out, "{}", format_float(value));
}

fn write_int_pair(out: &mut String, code: i32, value: i64) {
    let _ = writeln!(out, "{code}");
    let _ = writeln!(out, "{value}");
}

fn write_entity_header(
    out: &mut String,
    entity_type: &str,
    handles: &mut HandleGen,
    owner_handle: &str,
    layer: &str,
    linetype: Option<&str>,
    color: [u8; 3],
) {
    write_pair(out, 0, entity_type);
    write_pair(out, 5, &handles.next());
    write_pair(out, 330, owner_handle);
    write_pair(out, 100, "AcDbEntity");
    write_pair(out, 8, layer);
    if let Some(lt) = linetype {
        write_pair(out, 6, lt);
    }
    write_int_pair(out, 420, i64::from(rgb24(color)));
}

#[expect(
    clippy::too_many_arguments,
    reason = "DXF LINE entity emission requires explicit owner, layer, linetype, color, and endpoints"
)]
fn write_line_entity(
    out: &mut String,
    handles: &mut HandleGen,
    owner_handle: &str,
    layer: &str,
    linetype: Option<&str>,
    color: [u8; 3],
    p0: [f64; 2],
    p1: [f64; 2],
) {
    write_entity_header(out, "LINE", handles, owner_handle, layer, linetype, color);
    write_pair(out, 100, "AcDbLine");
    write_float_pair(out, 10, p0[0]);
    write_float_pair(out, 20, p0[1]);
    write_float_pair(out, 30, 0.0);
    write_float_pair(out, 11, p1[0]);
    write_float_pair(out, 21, p1[1]);
    write_float_pair(out, 31, 0.0);
}

#[expect(
    clippy::too_many_arguments,
    reason = "DXF LWPOLYLINE entity emission requires explicit owner, layer, linetype, color, vertices, and closure"
)]
fn write_lwpolyline_entity(
    out: &mut String,
    handles: &mut HandleGen,
    owner_handle: &str,
    layer: &str,
    linetype: Option<&str>,
    color: [u8; 3],
    points: &[[f64; 2]],
    closed: bool,
) {
    if points.len() < 2 {
        return;
    }
    write_entity_header(
        out,
        "LWPOLYLINE",
        handles,
        owner_handle,
        layer,
        linetype,
        color,
    );
    write_pair(out, 100, "AcDbPolyline");
    write_int_pair(out, 90, points.len() as i64);
    write_int_pair(out, 70, i64::from(closed));
    for &pt in points {
        write_float_pair(out, 10, pt[0]);
        write_float_pair(out, 20, pt[1]);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "DXF CIRCLE entity emission requires explicit owner, layer, linetype, color, center, and radius"
)]
fn write_circle_entity(
    out: &mut String,
    handles: &mut HandleGen,
    owner_handle: &str,
    layer: &str,
    linetype: Option<&str>,
    color: [u8; 3],
    center: [f64; 2],
    radius: f64,
) {
    write_entity_header(out, "CIRCLE", handles, owner_handle, layer, linetype, color);
    write_pair(out, 100, "AcDbCircle");
    write_float_pair(out, 10, center[0]);
    write_float_pair(out, 20, center[1]);
    write_float_pair(out, 30, 0.0);
    write_float_pair(out, 40, radius);
}

#[expect(
    clippy::too_many_arguments,
    reason = "DXF ARC entity emission requires explicit owner, layer, linetype, color, center, radius, and sweep angles"
)]
fn write_arc_entity(
    out: &mut String,
    handles: &mut HandleGen,
    owner_handle: &str,
    layer: &str,
    linetype: Option<&str>,
    color: [u8; 3],
    center: [f64; 2],
    radius: f64,
    start_deg: f64,
    end_deg: f64,
) {
    write_entity_header(out, "ARC", handles, owner_handle, layer, linetype, color);
    write_pair(out, 100, "AcDbCircle");
    write_float_pair(out, 10, center[0]);
    write_float_pair(out, 20, center[1]);
    write_float_pair(out, 30, 0.0);
    write_float_pair(out, 40, radius);
    write_pair(out, 100, "AcDbArc");
    write_float_pair(out, 50, start_deg);
    write_float_pair(out, 51, end_deg);
}

#[expect(
    clippy::too_many_arguments,
    reason = "DXF TEXT/MTEXT dispatch requires explicit owner, layer, color, anchor, height, rotation, text, and extents"
)]
fn write_text_or_mtext_entity(
    out: &mut String,
    handles: &mut HandleGen,
    owner_handle: &str,
    layer: &str,
    color: [u8; 3],
    pos: [f64; 2],
    height: f64,
    text: &str,
    anchor: TextAnchor,
    rotation_deg: f64,
    extents: &mut WorldExtents,
) -> Result<(), RenderError> {
    let lines = sanitized_lines(text);
    if !has_visible_content(&lines) {
        return Ok(());
    }

    if lines.len() == 1 {
        let escaped = escape_dxf_single_line_text(&lines[0]);
        // Promote >255-char strings (DXF TEXT limit) or trailing carets (stripped by single-line
        // TEXT decoders) to MTEXT so literal content round-trips without truncation or loss.
        if escaped.chars().count() <= DXF_TEXT_MAX_CHARS && !lines[0].ends_with('^') {
            let h_justify = match anchor {
                TextAnchor::Start => 0,
                TextAnchor::Middle => 1,
                TextAnchor::End => 2,
            };
            write_entity_header(out, "TEXT", handles, owner_handle, layer, None, color);
            write_pair(out, 100, "AcDbText");
            write_float_pair(out, 10, pos[0]);
            write_float_pair(out, 20, pos[1]);
            write_float_pair(out, 30, 0.0);
            write_float_pair(out, 40, height);
            write_pair(out, 1, &escaped);
            write_float_pair(out, 50, normalize_deg(-rotation_deg));
            write_int_pair(out, 72, h_justify);
            write_float_pair(out, 11, pos[0]);
            write_float_pair(out, 21, pos[1]);
            write_float_pair(out, 31, 0.0);
            write_pair(out, 100, "AcDbText");
            return Ok(());
        }
    }

    let chunks = encode_mtext_chunks(&lines, false);
    let attachment = match anchor {
        TextAnchor::Start => 1,
        TextAnchor::Middle => 2,
        TextAnchor::End => 3,
    };
    // Project the first-line baseline `pos` to the Top-attachment (`71 = 1|2|3`) MTEXT insertion
    // point by shifting `+height` along text-local `+Y` rotated by `dxf_rot = (-rotation_deg)`.
    let dxf_rot = (-rotation_deg).to_radians();
    let (sin_r, cos_r) = dxf_rot.sin_cos();
    let insert = [
        clean_zero(pos[0] - sin_r * height),
        clean_zero(pos[1] + cos_r * height),
    ];
    if !insert[0].is_finite() || !insert[1].is_finite() {
        return Err(RenderError::InvalidScene(String::from(
            "projected DXF MTEXT insertion point overflowed finite range",
        )));
    }
    extents.include_point(insert)?;

    write_entity_header(out, "MTEXT", handles, owner_handle, layer, None, color);
    write_pair(out, 100, "AcDbMText");
    write_float_pair(out, 10, insert[0]);
    write_float_pair(out, 20, insert[1]);
    write_float_pair(out, 30, 0.0);
    write_float_pair(out, 40, height);
    write_int_pair(out, 71, attachment);
    for prefix in &chunks[..chunks.len() - 1] {
        write_pair(out, 3, prefix);
    }
    write_pair(out, 1, &chunks[chunks.len() - 1]);
    write_float_pair(out, 50, normalize_deg(-rotation_deg));
    write_int_pair(out, 73, DXF_MTEXT_LINE_SPACING_EXACT);
    write_float_pair(out, 44, DXF_MTEXT_LINE_SPACING_FACTOR);
    Ok(())
}

struct PreparedDimension {
    block_name: String,
    layer: String,
    kind: DimensionKind,
    wp0: [f64; 2],
    wp1: [f64; 2],
    wdef: [f64; 2],
    wtext: [f64; 2],
    rotation_deg: f64,
    w_extension_lines: Vec<([f64; 2], [f64; 2])>,
    w_main_line: ([f64; 2], [f64; 2]),
    w_center_marks: Vec<([f64; 2], [f64; 2])>,
    w_wedges: Vec<[[f64; 2]; 3]>,
    measurement: f64,
    leader_len: f64,
    text_height: f64,
    label: String,
    stroke: [u8; 3],
    text_color: [u8; 3],
}

#[expect(
    clippy::too_many_arguments,
    reason = "dimension preparation projects all shared geometry into finite DXF world coordinates"
)]
fn prepare_dimension(
    block_name: String,
    layer: String,
    kind: DimensionKind,
    p0: [f64; 2],
    p1: [f64; 2],
    label: &str,
    stroke: [u8; 3],
    text_color: [u8; 3],
    font_size: f64,
    geom: &DimensionGeometry,
    scene_h: f64,
    scale: f64,
    origin: [f64; 2],
    extents: &mut WorldExtents,
) -> Result<PreparedDimension, RenderError> {
    let wp0 = to_world_checked(p0, scene_h, scale, origin)?;
    let wp1 = to_world_checked(p1, scene_h, scale, origin)?;
    let wdef = to_world_checked(geom.def_point, scene_h, scale, origin)?;
    let wtext = to_world_checked(geom.text_pos, scene_h, scale, origin)?;
    let measurement = scale_positive_checked(geom.measurement_render, scale, "dimension length")?;
    let leader_len = scale_nonneg_checked(geom.leader_len_render, scale, "radial leader length")?;
    let text_height = scale_positive_checked(font_size, scale, "dimension text height")?;

    extents.include_point(wp0)?;
    extents.include_point(wp1)?;
    extents.include_point(wdef)?;
    extents.include_point(wtext)?;
    for &pt in geom.text_ink.iter().flatten() {
        extents.include_point(to_world_checked(pt, scene_h, scale, origin)?)?;
    }

    let mut w_extension_lines = Vec::with_capacity(geom.extension_lines.len());
    for &(a, b) in &geom.extension_lines {
        let wa = to_world_checked(a, scene_h, scale, origin)?;
        let wb = to_world_checked(b, scene_h, scale, origin)?;
        extents.include_point(wa)?;
        extents.include_point(wb)?;
        w_extension_lines.push((wa, wb));
    }

    let w_main_line = (
        to_world_checked(geom.main_line.0, scene_h, scale, origin)?,
        to_world_checked(geom.main_line.1, scene_h, scale, origin)?,
    );
    extents.include_point(w_main_line.0)?;
    extents.include_point(w_main_line.1)?;

    let mut w_center_marks = Vec::with_capacity(geom.center_marks.len());
    for &(a, b) in &geom.center_marks {
        let wa = to_world_checked(a, scene_h, scale, origin)?;
        let wb = to_world_checked(b, scene_h, scale, origin)?;
        extents.include_point(wa)?;
        extents.include_point(wb)?;
        w_center_marks.push((wa, wb));
    }

    let mut w_wedges = Vec::with_capacity(geom.wedges.len());
    for wedge in &geom.wedges {
        let w0 = to_world_checked(wedge[0], scene_h, scale, origin)?;
        let w1 = to_world_checked(wedge[1], scene_h, scale, origin)?;
        let w2 = to_world_checked(wedge[2], scene_h, scale, origin)?;
        extents.include_point(w0)?;
        extents.include_point(w1)?;
        extents.include_point(w2)?;
        w_wedges.push([w0, w1, w2]);
    }

    Ok(PreparedDimension {
        block_name,
        layer,
        kind,
        wp0,
        wp1,
        wdef,
        wtext,
        rotation_deg: geom.rotation_deg,
        w_extension_lines,
        w_main_line,
        w_center_marks,
        w_wedges,
        measurement,
        leader_len,
        text_height,
        label: label.to_owned(),
        stroke,
        text_color,
    })
}

fn write_dimension_block(
    out: &mut String,
    handles: &mut HandleGen,
    block_record_handle: &str,
    dim: &PreparedDimension,
    extents: &mut WorldExtents,
) -> Result<(), RenderError> {
    write_pair(out, 0, "BLOCK");
    write_pair(out, 5, &handles.next());
    write_pair(out, 330, block_record_handle);
    write_pair(out, 100, "AcDbEntity");
    write_pair(out, 8, "0");
    write_pair(out, 100, "AcDbBlockBegin");
    write_pair(out, 2, &dim.block_name);
    write_int_pair(out, 70, 1);
    write_float_pair(out, 10, 0.0);
    write_float_pair(out, 20, 0.0);
    write_float_pair(out, 30, 0.0);
    write_pair(out, 3, &dim.block_name);
    write_pair(out, 1, "");

    for &(a, b) in &dim.w_extension_lines {
        write_line_entity(
            out,
            handles,
            block_record_handle,
            &dim.layer,
            None,
            dim.stroke,
            a,
            b,
        );
    }
    for &(a, b) in &dim.w_center_marks {
        write_line_entity(
            out,
            handles,
            block_record_handle,
            &dim.layer,
            None,
            dim.stroke,
            a,
            b,
        );
    }
    write_line_entity(
        out,
        handles,
        block_record_handle,
        &dim.layer,
        None,
        dim.stroke,
        dim.w_main_line.0,
        dim.w_main_line.1,
    );
    for wedge in &dim.w_wedges {
        write_lwpolyline_entity(
            out,
            handles,
            block_record_handle,
            &dim.layer,
            None,
            dim.stroke,
            wedge,
            true,
        );
    }
    write_text_or_mtext_entity(
        out,
        handles,
        block_record_handle,
        &dim.layer,
        dim.text_color,
        dim.wtext,
        dim.text_height,
        &dim.label,
        TextAnchor::Middle,
        dim.rotation_deg,
        extents,
    )?;

    write_pair(out, 0, "ENDBLK");
    write_pair(out, 5, &handles.next());
    write_pair(out, 330, block_record_handle);
    write_pair(out, 100, "AcDbEntity");
    write_pair(out, 8, "0");
    write_pair(out, 100, "AcDbBlockEnd");
    Ok(())
}

fn write_dimension_entity(
    out: &mut String,
    handles: &mut HandleGen,
    owner_handle: &str,
    dim: &PreparedDimension,
) {
    let dim_text = encode_dimension_override_text(&dim.label);
    write_entity_header(
        out,
        "DIMENSION",
        handles,
        owner_handle,
        &dim.layer,
        None,
        dim.stroke,
    );
    write_pair(out, 100, "AcDbDimension");
    write_pair(out, 2, &dim.block_name);
    write_float_pair(out, 10, dim.wdef[0]);
    write_float_pair(out, 20, dim.wdef[1]);
    write_float_pair(out, 30, 0.0);
    write_float_pair(out, 11, dim.wtext[0]);
    write_float_pair(out, 21, dim.wtext[1]);
    write_float_pair(out, 31, 0.0);
    match dim.kind {
        DimensionKind::Linear => {
            let dx = dim.wp1[0] - dim.wp0[0];
            let dy = dim.wp1[1] - dim.wp0[1];
            write_int_pair(out, 70, if dy == 0.0 { 33 } else { 32 });
            write_pair(out, 1, &dim_text);
            write_float_pair(out, 42, dim.measurement);
            write_pair(out, 3, "STANDARD");
            write_pair(out, 100, "AcDbAlignedDimension");
            write_float_pair(out, 13, dim.wp0[0]);
            write_float_pair(out, 23, dim.wp0[1]);
            write_float_pair(out, 33, 0.0);
            write_float_pair(out, 14, dim.wp1[0]);
            write_float_pair(out, 24, dim.wp1[1]);
            write_float_pair(out, 34, 0.0);
            if dy != 0.0 {
                write_float_pair(out, 50, dy.atan2(dx).to_degrees());
                write_pair(out, 100, "AcDbRotatedDimension");
            }
        }
        DimensionKind::Radial => {
            write_int_pair(out, 70, 36);
            write_pair(out, 1, &dim_text);
            write_float_pair(out, 42, dim.measurement);
            write_pair(out, 3, "STANDARD");
            write_pair(out, 100, "AcDbRadialDimension");
            write_float_pair(out, 15, dim.wp1[0]);
            write_float_pair(out, 25, dim.wp1[1]);
            write_float_pair(out, 35, 0.0);
            write_float_pair(out, 40, dim.leader_len);
        }
        DimensionKind::Diameter => {
            write_int_pair(out, 70, 35);
            write_pair(out, 1, &dim_text);
            write_float_pair(out, 42, dim.measurement);
            write_pair(out, 3, "STANDARD");
            write_pair(out, 100, "AcDbDiametricDimension");
            write_float_pair(out, 15, dim.wp1[0]);
            write_float_pair(out, 25, dim.wp1[1]);
            write_float_pair(out, 35, 0.0);
            write_float_pair(out, 40, dim.leader_len);
        }
    }
}

fn write_empty_space_block(
    out: &mut String,
    handles: &mut HandleGen,
    block_record_handle: &str,
    name: &str,
) {
    write_pair(out, 0, "BLOCK");
    write_pair(out, 5, &handles.next());
    write_pair(out, 330, block_record_handle);
    write_pair(out, 100, "AcDbEntity");
    write_pair(out, 8, "0");
    write_pair(out, 100, "AcDbBlockBegin");
    write_pair(out, 2, name);
    write_int_pair(out, 70, 0);
    write_float_pair(out, 10, 0.0);
    write_float_pair(out, 20, 0.0);
    write_float_pair(out, 30, 0.0);
    write_pair(out, 3, name);
    write_pair(out, 1, "");
    write_pair(out, 0, "ENDBLK");
    write_pair(out, 5, &handles.next());
    write_pair(out, 330, block_record_handle);
    write_pair(out, 100, "AcDbEntity");
    write_pair(out, 8, "0");
    write_pair(out, 100, "AcDbBlockEnd");
}

fn validate_scene_for_dxf(scene: &Scene2D) -> Result<(), RenderError> {
    if !is_supported_units(&scene.units) {
        return Err(RenderError::InvalidScene(format!(
            "unsupported scene units `{}`; expected one of \"px\", \"pt\", \"mm\", \"m\", or \"in\"",
            scene.units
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
    if !unit_scale_is_valid(&scene.units, scene.unit_scale) {
        return Err(RenderError::InvalidScene(format!(
            "scene unit_scale {} is invalid for units `{}`",
            scene.unit_scale, scene.units
        )));
    }
    let scale = scene.world_scale();
    let world_w = scene.width / scale;
    let world_h = scene.height / scale;
    if !world_w.is_finite() || !world_h.is_finite() {
        return Err(RenderError::InvalidScene(format!(
            "projected canvas bounds overflow finite range for {}x{} at unit_scale={scale}",
            scene.width, scene.height
        )));
    }
    if let Some(origin) = scene.world_origin {
        if !origin[0].is_finite() || !origin[1].is_finite() {
            return Err(RenderError::InvalidScene(format!(
                "scene world_origin must have finite components, got [{}, {}]",
                origin[0], origin[1]
            )));
        }
        if !(world_w - origin[0]).is_finite() || !(world_h - origin[1]).is_finite() {
            return Err(RenderError::InvalidScene(format!(
                "projected canvas extents overflow finite range with world_origin=[{}, {}]",
                origin[0], origin[1]
            )));
        }
    }

    for node in &scene.nodes {
        if !rect_is_valid(node.rect) {
            return Err(RenderError::InvalidScene(format!(
                "invalid or inverted rectangle on node `{}`",
                node.id
            )));
        }
        if !node.font_size.is_finite() || node.font_size <= 0.0 {
            return Err(RenderError::InvalidScene(format!(
                "invalid font_size on node `{}`",
                node.id
            )));
        }
    }
    for edge in &scene.edges {
        if edge
            .points
            .iter()
            .any(|pt| !pt[0].is_finite() || !pt[1].is_finite())
        {
            return Err(RenderError::InvalidScene(format!(
                "non-finite point on edge `{}`",
                edge.id
            )));
        }
    }
    for label in &scene.labels {
        if !rect_is_valid(label.rect) || !label.font_size.is_finite() || label.font_size <= 0.0 {
            return Err(RenderError::InvalidScene(format!(
                "invalid rectangle or font_size on label `{}`",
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

    Ok(())
}

/// Renders `scene` into a deterministic AutoCAD R2010 (`AC1024`) ASCII DXF document in
/// Y-up physical world coordinates (`(x / unit_scale - ox, (height - y) / unit_scale - oy)`).
pub fn render_dxf(scene: &Scene2D) -> Result<String, RenderError> {
    validate_scene_for_dxf(scene)?;

    let scale = scene.world_scale();
    let origin = scene.world_origin.unwrap_or([0.0, 0.0]);
    let scene_h = scene.height;
    let world_w = scene.width / scale;
    let world_h = scene.height / scale;
    let insunits = insunits_for(&scene.units);
    let tokens = ThemeTokens::for_theme(scene.theme);

    let mut nodes_sorted: Vec<_> = scene.nodes.iter().collect();
    nodes_sorted.sort_by(|a, b| a.id.cmp(&b.id));
    let mut edges_sorted: Vec<_> = scene.edges.iter().collect();
    edges_sorted.sort_by(|a, b| a.id.cmp(&b.id));
    let mut labels_sorted: Vec<_> = scene.labels.iter().collect();
    labels_sorted.sort_by(|a, b| a.id.cmp(&b.id));
    let mut graphics_sorted: Vec<_> = scene.graphics.iter().collect();
    graphics_sorted.sort_by(|a, b| a.id().cmp(b.id()));

    // Collect canonical layers in deterministic sorted order with case-insensitive dedup.
    let mut layer_by_lower: BTreeMap<String, String> = BTreeMap::new();
    let mut register_layer = |name: String| -> String {
        let key = name.to_lowercase();
        layer_by_lower.entry(key).or_insert(name).clone()
    };
    register_layer(String::from("0"));
    register_layer(String::from("DEFPOINTS"));
    if nodes_sorted.iter().any(|n| {
        n.kind != NodeKind::Projection
            || has_visible_content(&sanitized_lines(&n.label))
            || n.sublabel
                .as_deref()
                .is_some_and(|s| has_visible_content(&sanitized_lines(s)))
    }) {
        register_layer(String::from("NODES"));
    }
    if edges_sorted.iter().any(|e| e.points.len() >= 2) {
        register_layer(String::from("EDGES"));
    }
    if labels_sorted
        .iter()
        .any(|l| has_visible_content(&sanitized_lines(&l.text)))
    {
        register_layer(String::from("LABELS"));
    }

    let mut graphic_layers: Vec<String> = Vec::with_capacity(graphics_sorted.len());
    for graphic in &graphics_sorted {
        let canonical = canonicalize_user_layer(graphic.layer());
        let resolved = register_layer(canonical);
        graphic_layers.push(resolved);
    }

    let layers: BTreeSet<String> = layer_by_lower.into_values().collect();
    let mut extents = WorldExtents::new(world_w, world_h, origin);

    // Pre-compute and validate all dimension blocks in deterministic sorted graphic order.
    let mut prepared_dims: Vec<PreparedDimension> = Vec::new();
    let mut graphic_dim_index: Vec<Option<usize>> = Vec::with_capacity(graphics_sorted.len());
    for (idx, graphic) in graphics_sorted.iter().enumerate() {
        if let SceneGraphic::Dimension {
            kind,
            p0,
            p1,
            label,
            stroke,
            text_color,
            font_size,
            ..
        } = graphic
        {
            let geom = compute_dimension_geometry(graphic).ok_or_else(|| {
                RenderError::InvalidScene(format!(
                    "degenerate dimension geometry on graphic `{}`",
                    graphic.id()
                ))
            })?;
            let dim_idx = prepared_dims.len();
            let block_name = format!("*D{dim_idx}");
            let prepared = prepare_dimension(
                block_name,
                graphic_layers[idx].clone(),
                *kind,
                *p0,
                *p1,
                label,
                *stroke,
                *text_color,
                *font_size,
                &geom,
                scene_h,
                scale,
                origin,
                &mut extents,
            )?;
            prepared_dims.push(prepared);
            graphic_dim_index.push(Some(dim_idx));
        } else {
            graphic_dim_index.push(None);
        }
    }

    let mut handles = HandleGen::new();

    // 1. TABLES section (complete minimal R2010 symbol tables).
    let mut tables = String::with_capacity(2048);
    write_pair(&mut tables, 0, "SECTION");
    write_pair(&mut tables, 2, "TABLES");

    // VPORT table (empty).
    let vport_tbl = handles.next();
    write_pair(&mut tables, 0, "TABLE");
    write_pair(&mut tables, 2, "VPORT");
    write_pair(&mut tables, 5, &vport_tbl);
    write_pair(&mut tables, 330, "0");
    write_pair(&mut tables, 100, "AcDbSymbolTable");
    write_int_pair(&mut tables, 70, 0);
    write_pair(&mut tables, 0, "ENDTAB");

    // LTYPE table (BYBLOCK, BYLAYER, CONTINUOUS, DASHED, DOTTED).
    let ltype_tbl = handles.next();
    let ltypes: [(&str, &str, f64, &[f64]); 5] = [
        ("BYBLOCK", "", 0.0, &[]),
        ("BYLAYER", "", 0.0, &[]),
        ("CONTINUOUS", "Solid line", 0.0, &[]),
        ("DASHED", "Dashed __ __ __", 10.0, &[6.0, -4.0]),
        ("DOTTED", "Dotted . . . .", 5.0, &[0.0, -5.0]),
    ];
    write_pair(&mut tables, 0, "TABLE");
    write_pair(&mut tables, 2, "LTYPE");
    write_pair(&mut tables, 5, &ltype_tbl);
    write_pair(&mut tables, 330, "0");
    write_pair(&mut tables, 100, "AcDbSymbolTable");
    write_int_pair(&mut tables, 70, ltypes.len() as i64);
    for (name, desc, pat_len, elems) in ltypes {
        write_pair(&mut tables, 0, "LTYPE");
        write_pair(&mut tables, 5, &handles.next());
        write_pair(&mut tables, 330, &ltype_tbl);
        write_pair(&mut tables, 100, "AcDbSymbolTableRecord");
        write_pair(&mut tables, 100, "AcDbLinetypeTableRecord");
        write_pair(&mut tables, 2, name);
        write_int_pair(&mut tables, 70, 0);
        write_pair(&mut tables, 3, desc);
        write_int_pair(&mut tables, 72, 65);
        write_int_pair(&mut tables, 73, elems.len() as i64);
        write_float_pair(&mut tables, 40, pat_len);
        for &elem in elems {
            write_float_pair(&mut tables, 49, elem);
            write_int_pair(&mut tables, 74, 0);
        }
    }
    write_pair(&mut tables, 0, "ENDTAB");

    // LAYER table.
    let layer_tbl = handles.next();
    write_pair(&mut tables, 0, "TABLE");
    write_pair(&mut tables, 2, "LAYER");
    write_pair(&mut tables, 5, &layer_tbl);
    write_pair(&mut tables, 330, "0");
    write_pair(&mut tables, 100, "AcDbSymbolTable");
    write_int_pair(&mut tables, 70, layers.len() as i64);
    for layer in &layers {
        write_pair(&mut tables, 0, "LAYER");
        write_pair(&mut tables, 5, &handles.next());
        write_pair(&mut tables, 330, &layer_tbl);
        write_pair(&mut tables, 100, "AcDbSymbolTableRecord");
        write_pair(&mut tables, 100, "AcDbLayerTableRecord");
        write_pair(&mut tables, 2, layer);
        write_int_pair(&mut tables, 70, 0);
        write_int_pair(&mut tables, 62, 7);
        write_pair(&mut tables, 6, "CONTINUOUS");
    }
    write_pair(&mut tables, 0, "ENDTAB");

    // STYLE table (STANDARD).
    let style_tbl = handles.next();
    let std_style = handles.next();
    write_pair(&mut tables, 0, "TABLE");
    write_pair(&mut tables, 2, "STYLE");
    write_pair(&mut tables, 5, &style_tbl);
    write_pair(&mut tables, 330, "0");
    write_pair(&mut tables, 100, "AcDbSymbolTable");
    write_int_pair(&mut tables, 70, 1);
    write_pair(&mut tables, 0, "STYLE");
    write_pair(&mut tables, 5, &std_style);
    write_pair(&mut tables, 330, &style_tbl);
    write_pair(&mut tables, 100, "AcDbSymbolTableRecord");
    write_pair(&mut tables, 100, "AcDbTextStyleTableRecord");
    write_pair(&mut tables, 2, "STANDARD");
    write_int_pair(&mut tables, 70, 0);
    write_float_pair(&mut tables, 40, 0.0);
    write_float_pair(&mut tables, 41, 1.0);
    write_float_pair(&mut tables, 50, 0.0);
    write_int_pair(&mut tables, 71, 0);
    write_float_pair(&mut tables, 42, 2.5);
    write_pair(&mut tables, 3, "txt");
    write_pair(&mut tables, 4, "");
    write_pair(&mut tables, 0, "ENDTAB");

    // APPID table (ACAD).
    let appid_tbl = handles.next();
    write_pair(&mut tables, 0, "TABLE");
    write_pair(&mut tables, 2, "APPID");
    write_pair(&mut tables, 5, &appid_tbl);
    write_pair(&mut tables, 330, "0");
    write_pair(&mut tables, 100, "AcDbSymbolTable");
    write_int_pair(&mut tables, 70, 1);
    write_pair(&mut tables, 0, "APPID");
    write_pair(&mut tables, 5, &handles.next());
    write_pair(&mut tables, 330, &appid_tbl);
    write_pair(&mut tables, 100, "AcDbSymbolTableRecord");
    write_pair(&mut tables, 100, "AcDbRegAppTableRecord");
    write_pair(&mut tables, 2, "ACAD");
    write_int_pair(&mut tables, 70, 0);
    write_pair(&mut tables, 0, "ENDTAB");

    // DIMSTYLE table (STANDARD using group 105 handle per R2000+ spec).
    let dimstyle_tbl = handles.next();
    let std_dimstyle = handles.next();
    write_pair(&mut tables, 0, "TABLE");
    write_pair(&mut tables, 2, "DIMSTYLE");
    write_pair(&mut tables, 5, &dimstyle_tbl);
    write_pair(&mut tables, 330, "0");
    write_pair(&mut tables, 100, "AcDbSymbolTable");
    write_int_pair(&mut tables, 70, 1);
    write_pair(&mut tables, 100, "AcDbDimStyleTable");
    write_int_pair(&mut tables, 71, 1);
    write_pair(&mut tables, 0, "DIMSTYLE");
    write_pair(&mut tables, 105, &std_dimstyle);
    write_pair(&mut tables, 330, &dimstyle_tbl);
    write_pair(&mut tables, 100, "AcDbSymbolTableRecord");
    write_pair(&mut tables, 100, "AcDbDimStyleTableRecord");
    write_pair(&mut tables, 2, "STANDARD");
    write_int_pair(&mut tables, 70, 0);
    write_pair(&mut tables, 340, &std_style);
    write_pair(&mut tables, 0, "ENDTAB");

    // BLOCK_RECORD table (*Model_Space, *Paper_Space, plus *D<n> per DIMENSION).
    let br_tbl = handles.next();
    let ms_br = handles.next();
    let ps_br = handles.next();
    let mut dim_br_handles: Vec<String> = Vec::with_capacity(prepared_dims.len());
    for _ in 0..prepared_dims.len() {
        dim_br_handles.push(handles.next());
    }
    write_pair(&mut tables, 0, "TABLE");
    write_pair(&mut tables, 2, "BLOCK_RECORD");
    write_pair(&mut tables, 5, &br_tbl);
    write_pair(&mut tables, 330, "0");
    write_pair(&mut tables, 100, "AcDbSymbolTable");
    write_int_pair(&mut tables, 70, (2 + prepared_dims.len()) as i64);
    for (br_h, name) in [(&ms_br, "*Model_Space"), (&ps_br, "*Paper_Space")] {
        write_pair(&mut tables, 0, "BLOCK_RECORD");
        write_pair(&mut tables, 5, br_h);
        write_pair(&mut tables, 330, &br_tbl);
        write_pair(&mut tables, 100, "AcDbSymbolTableRecord");
        write_pair(&mut tables, 100, "AcDbBlockTableRecord");
        write_pair(&mut tables, 2, name);
    }
    for (br_h, dim) in dim_br_handles.iter().zip(prepared_dims.iter()) {
        write_pair(&mut tables, 0, "BLOCK_RECORD");
        write_pair(&mut tables, 5, br_h);
        write_pair(&mut tables, 330, &br_tbl);
        write_pair(&mut tables, 100, "AcDbSymbolTableRecord");
        write_pair(&mut tables, 100, "AcDbBlockTableRecord");
        write_pair(&mut tables, 2, &dim.block_name);
    }
    write_pair(&mut tables, 0, "ENDTAB");
    write_pair(&mut tables, 0, "ENDSEC");

    // 2. BLOCKS section (*Model_Space, *Paper_Space, and *D<n> dimension geometry blocks).
    let mut blocks = String::with_capacity(1024);
    write_pair(&mut blocks, 0, "SECTION");
    write_pair(&mut blocks, 2, "BLOCKS");
    write_empty_space_block(&mut blocks, &mut handles, &ms_br, "*Model_Space");
    write_empty_space_block(&mut blocks, &mut handles, &ps_br, "*Paper_Space");
    for (br_h, dim) in dim_br_handles.iter().zip(prepared_dims.iter()) {
        write_dimension_block(&mut blocks, &mut handles, br_h, dim, &mut extents)?;
    }
    write_pair(&mut blocks, 0, "ENDSEC");

    // 3. ENTITIES section.
    let mut entities = String::with_capacity(2048);
    write_pair(&mut entities, 0, "SECTION");
    write_pair(&mut entities, 2, "ENTITIES");

    for node in nodes_sorted {
        if node.kind != NodeKind::Projection {
            let corners = [
                to_world_checked([node.rect.x0, node.rect.y0], scene_h, scale, origin)?,
                to_world_checked([node.rect.x1, node.rect.y0], scene_h, scale, origin)?,
                to_world_checked([node.rect.x1, node.rect.y1], scene_h, scale, origin)?,
                to_world_checked([node.rect.x0, node.rect.y1], scene_h, scale, origin)?,
            ];
            for &c in &corners {
                extents.include_point(c)?;
            }
            let lt = if node.dashed || node.kind == NodeKind::Fixture {
                Some("DASHED")
            } else {
                None
            };
            write_lwpolyline_entity(
                &mut entities,
                &mut handles,
                &ms_br,
                "NODES",
                lt,
                node.stroke,
                &corners,
                true,
            );
        }

        // Emit visible node primary label and sublabel using the exact baseline/alignment
        // geometry from `render.rs`.
        let label_lines = split_lines(&node.label);
        let sub_lines = node
            .sublabel
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(split_lines)
            .unwrap_or_default();
        let sub_size = effective_sublabel_size(node.font_size);

        if node.kind.is_container() {
            let (local_x, title_y, subtitle_y) = crate::render::header_baselines(node);
            let tx = node.rect.x0 + local_x;
            let label_y0 = node.rect.y0 + title_y;
            if has_visible_content(&sanitized_lines(&node.label)) {
                let wpos = to_world_checked([tx, label_y0], scene_h, scale, origin)?;
                let h = scale_positive_checked(node.font_size, scale, "node label height")?;
                extents.include_point(wpos)?;
                write_text_or_mtext_entity(
                    &mut entities,
                    &mut handles,
                    &ms_br,
                    "NODES",
                    node.text_color,
                    wpos,
                    h,
                    &node.label,
                    TextAnchor::Start,
                    0.0,
                    &mut extents,
                )?;
            }
            if let Some(sub) = node.sublabel.as_deref()
                && has_visible_content(&sanitized_lines(sub))
            {
                let sub_y0 = node.rect.y0 + subtitle_y;
                let wpos = to_world_checked([tx, sub_y0], scene_h, scale, origin)?;
                let h = scale_positive_checked(sub_size, scale, "node sublabel height")?;
                extents.include_point(wpos)?;
                write_text_or_mtext_entity(
                    &mut entities,
                    &mut handles,
                    &ms_br,
                    "NODES",
                    tokens.muted_ink,
                    wpos,
                    h,
                    sub,
                    TextAnchor::Start,
                    0.0,
                    &mut extents,
                )?;
            }
        } else {
            let cx = (node.rect.x0 + node.rect.x1) * 0.5;
            let rect_w = node.rect.width();
            let rect_h = node.rect.height();
            let mut cy = (node.rect.y0 + node.rect.y1) * 0.5;
            if node.kind == NodeKind::Store && rect_w >= 20.0 && rect_h >= 24.0 {
                let ry = (rect_h * 0.14).clamp(4.0, 10.0);
                cy += ry * 0.5;
            }
            let label_lh = node.font_size * 1.3;
            let sub_lh = sub_size * 1.3;
            let label_h = (label_lines.len() as f64) * label_lh;
            let sub_h = (sub_lines.len() as f64) * sub_lh;
            let gap = if !label_lines.is_empty() && !sub_lines.is_empty() {
                2.0
            } else {
                0.0
            };
            let top_y = cy - (label_h + gap + sub_h) * 0.5;

            if has_visible_content(&sanitized_lines(&node.label)) {
                let label_y0 = top_y + label_lh * 0.5 + node.font_size * 0.35;
                let wpos = to_world_checked([cx, label_y0], scene_h, scale, origin)?;
                let h = scale_positive_checked(node.font_size, scale, "node label height")?;
                extents.include_point(wpos)?;
                write_text_or_mtext_entity(
                    &mut entities,
                    &mut handles,
                    &ms_br,
                    "NODES",
                    node.text_color,
                    wpos,
                    h,
                    &node.label,
                    TextAnchor::Middle,
                    0.0,
                    &mut extents,
                )?;
            }
            if let Some(sub) = node.sublabel.as_deref()
                && has_visible_content(&sanitized_lines(sub))
            {
                let sub_y0 = top_y + label_h + gap + sub_lh * 0.5 + sub_size * 0.35;
                let wpos = to_world_checked([cx, sub_y0], scene_h, scale, origin)?;
                let h = scale_positive_checked(sub_size, scale, "node sublabel height")?;
                extents.include_point(wpos)?;
                write_text_or_mtext_entity(
                    &mut entities,
                    &mut handles,
                    &ms_br,
                    "NODES",
                    tokens.muted_ink,
                    wpos,
                    h,
                    sub,
                    TextAnchor::Middle,
                    0.0,
                    &mut extents,
                )?;
            }
        }
    }

    for edge in edges_sorted {
        if edge.points.len() < 2 {
            continue;
        }
        let mut world_pts = Vec::with_capacity(edge.points.len());
        for &pt in &edge.points {
            let wp = to_world_checked(pt, scene_h, scale, origin)?;
            extents.include_point(wp)?;
            world_pts.push(wp);
        }
        write_lwpolyline_entity(
            &mut entities,
            &mut handles,
            &ms_br,
            "EDGES",
            linetype_for_style(edge.style),
            edge.stroke,
            &world_pts,
            false,
        );
    }

    for label in labels_sorted {
        if !has_visible_content(&sanitized_lines(&label.text)) {
            continue;
        }
        let cx = (label.rect.x0 + label.rect.x1) * 0.5;
        let cy = (label.rect.y0 + label.rect.y1) * 0.5;
        let lines = split_lines(&label.text);
        let lh = label.font_size * 1.3;
        let total_h = (lines.len() as f64) * lh;
        let y0 = cy - total_h * 0.5 + lh * 0.5 + label.font_size * 0.35;
        let wpos = to_world_checked([cx, y0], scene_h, scale, origin)?;
        let h = scale_positive_checked(label.font_size, scale, "edge label height")?;
        extents.include_point(wpos)?;
        write_text_or_mtext_entity(
            &mut entities,
            &mut handles,
            &ms_br,
            "LABELS",
            label.color,
            wpos,
            h,
            &label.text,
            TextAnchor::Middle,
            0.0,
            &mut extents,
        )?;
    }

    for (idx, graphic) in graphics_sorted.iter().enumerate() {
        let layer = &graphic_layers[idx];
        match graphic {
            SceneGraphic::Line {
                p0,
                p1,
                stroke,
                style,
                ..
            } => {
                let wp0 = to_world_checked(*p0, scene_h, scale, origin)?;
                let wp1 = to_world_checked(*p1, scene_h, scale, origin)?;
                extents.include_point(wp0)?;
                extents.include_point(wp1)?;
                write_line_entity(
                    &mut entities,
                    &mut handles,
                    &ms_br,
                    layer,
                    linetype_for_style(*style),
                    *stroke,
                    wp0,
                    wp1,
                );
            }
            SceneGraphic::Polyline {
                points,
                closed,
                stroke,
                style,
                ..
            } => {
                let mut world_pts = Vec::with_capacity(points.len());
                for &pt in points {
                    let wp = to_world_checked(pt, scene_h, scale, origin)?;
                    extents.include_point(wp)?;
                    world_pts.push(wp);
                }
                write_lwpolyline_entity(
                    &mut entities,
                    &mut handles,
                    &ms_br,
                    layer,
                    linetype_for_style(*style),
                    *stroke,
                    &world_pts,
                    *closed,
                );
            }
            SceneGraphic::Arc {
                center,
                radius,
                start_deg,
                end_deg,
                ccw,
                stroke,
                style,
                ..
            } => {
                let wcenter = to_world_checked(*center, scene_h, scale, origin)?;
                let wradius = scale_positive_checked(*radius, scale, "arc radius")?;
                extents.include_circle(wcenter, wradius)?;
                let lt = linetype_for_style(*style);
                if is_full_circle_arc(*start_deg, *end_deg, *ccw) {
                    write_circle_entity(
                        &mut entities,
                        &mut handles,
                        &ms_br,
                        layer,
                        lt,
                        *stroke,
                        wcenter,
                        wradius,
                    );
                } else {
                    let (dxf_start, dxf_end) = render_arc_to_dxf_angles(*start_deg, *end_deg, *ccw);
                    write_arc_entity(
                        &mut entities,
                        &mut handles,
                        &ms_br,
                        layer,
                        lt,
                        *stroke,
                        wcenter,
                        wradius,
                        dxf_start,
                        dxf_end,
                    );
                }
            }
            SceneGraphic::Circle {
                center,
                radius,
                stroke,
                style,
                ..
            } => {
                let wcenter = to_world_checked(*center, scene_h, scale, origin)?;
                let wradius = scale_positive_checked(*radius, scale, "circle radius")?;
                extents.include_circle(wcenter, wradius)?;
                write_circle_entity(
                    &mut entities,
                    &mut handles,
                    &ms_br,
                    layer,
                    linetype_for_style(*style),
                    *stroke,
                    wcenter,
                    wradius,
                );
            }
            SceneGraphic::Dimension { .. } => {
                if let Some(dim_idx) = graphic_dim_index[idx] {
                    write_dimension_entity(
                        &mut entities,
                        &mut handles,
                        &ms_br,
                        &prepared_dims[dim_idx],
                    );
                }
            }
            SceneGraphic::Text {
                pos,
                text,
                font_size,
                color,
                anchor,
                rotation_deg,
                ..
            } => {
                let wpos = to_world_checked(*pos, scene_h, scale, origin)?;
                let height = scale_positive_checked(*font_size, scale, "text height")?;
                extents.include_point(wpos)?;
                write_text_or_mtext_entity(
                    &mut entities,
                    &mut handles,
                    &ms_br,
                    layer,
                    *color,
                    wpos,
                    height,
                    text,
                    *anchor,
                    *rotation_deg,
                    &mut extents,
                )?;
            }
        }
    }

    write_pair(&mut entities, 0, "ENDSEC");

    // 4. OBJECTS section (root dictionary + empty ACAD_GROUP dictionary).
    let mut objects = String::with_capacity(256);
    let root_dict = handles.next();
    let group_dict = handles.next();
    write_pair(&mut objects, 0, "SECTION");
    write_pair(&mut objects, 2, "OBJECTS");
    write_pair(&mut objects, 0, "DICTIONARY");
    write_pair(&mut objects, 5, &root_dict);
    write_pair(&mut objects, 330, "0");
    write_pair(&mut objects, 100, "AcDbDictionary");
    write_int_pair(&mut objects, 281, 1);
    write_pair(&mut objects, 3, "ACAD_GROUP");
    write_pair(&mut objects, 350, &group_dict);
    write_pair(&mut objects, 0, "DICTIONARY");
    write_pair(&mut objects, 5, &group_dict);
    write_pair(&mut objects, 330, &root_dict);
    write_pair(&mut objects, 100, "AcDbDictionary");
    write_int_pair(&mut objects, 281, 1);
    write_pair(&mut objects, 0, "ENDSEC");

    extents.ensure_finite()?;

    // 5. Assemble final HEADER + TABLES + BLOCKS + ENTITIES + OBJECTS + EOF.
    let mut out =
        String::with_capacity(tables.len() + blocks.len() + entities.len() + objects.len() + 256);
    write_pair(&mut out, 0, "SECTION");
    write_pair(&mut out, 2, "HEADER");
    write_pair(&mut out, 9, "$ACADVER");
    write_pair(&mut out, 1, "AC1024");
    write_pair(&mut out, 9, "$INSUNITS");
    write_int_pair(&mut out, 70, i64::from(insunits));
    write_pair(&mut out, 9, "$HANDSEED");
    write_pair(&mut out, 5, &handles.peek());
    write_pair(&mut out, 9, "$EXTMIN");
    write_float_pair(&mut out, 10, extents.min_x);
    write_float_pair(&mut out, 20, extents.min_y);
    write_float_pair(&mut out, 30, 0.0);
    write_pair(&mut out, 9, "$EXTMAX");
    write_float_pair(&mut out, 10, extents.max_x);
    write_float_pair(&mut out, 20, extents.max_y);
    write_float_pair(&mut out, 30, 0.0);
    write_pair(&mut out, 0, "ENDSEC");

    out.push_str(&tables);
    out.push_str(&blocks);
    out.push_str(&entities);
    out.push_str(&objects);
    write_pair(&mut out, 0, "EOF");
    Ok(out)
}

fn is_numeric_float_group(code: i32) -> bool {
    matches!(
        code,
        10 | 20
            | 30
            | 11
            | 21
            | 31
            | 13
            | 23
            | 33
            | 14
            | 24
            | 34
            | 15
            | 25
            | 35
            | 40
            | 42
            | 44
            | 50
            | 51
    )
}

fn parse_hex_handle(raw: &str, pair_idx: usize, code: i32) -> Result<u64, String> {
    if raw.is_empty() {
        return Err(format!("empty handle for group {code} at pair {pair_idx}"));
    }
    let val = u64::from_str_radix(raw, 16).map_err(|err| {
        format!("invalid hex handle `{raw}` for group {code} at pair {pair_idx}: {err}")
    })?;
    if val == 0 {
        return Err(format!(
            "zero handle `{raw}` for group {code} at pair {pair_idx}"
        ));
    }
    Ok(val)
}

#[derive(Default)]
struct ActiveEntityCheck {
    entity_type: String,
    start_pair: usize,
    layer: Option<String>,
    dim_block: Option<String>,
    dim_style: Option<String>,
}

/// Validates and parses the structural summary of an ASCII R2010 (`AC1024`) DXF document.
pub fn parse_dxf_summary(dxf: &str) -> Result<DxfSummary, String> {
    let normalized = dxf.replace("\r\n", "\n");
    let trimmed = normalized.strip_suffix('\n').unwrap_or(&normalized);
    if trimmed.is_empty() {
        return Err(String::from("DXF content is empty"));
    }
    let lines: Vec<&str> = trimmed.split('\n').collect();
    if !lines.len().is_multiple_of(2) {
        return Err(format!(
            "DXF must have an even number of lines (group code + value pairs), got {}",
            lines.len()
        ));
    }

    let (chunks, _) = lines.as_chunks::<2>();
    let mut pairs: Vec<(i32, &str)> = Vec::with_capacity(chunks.len());
    for (idx, &[raw_code, raw_val]) in chunks.iter().enumerate() {
        let code = raw_code.trim().parse::<i32>().map_err(|err| {
            format!(
                "invalid integer group code `{raw_code}` at line {}: {err}",
                idx * 2 + 1
            )
        })?;
        pairs.push((code, raw_val));
    }

    let mut has_header = false;
    let mut has_tables = false;
    let mut has_layer_table = false;
    let mut has_blocks = false;
    let mut has_entities = false;
    let mut saw_eof = false;

    let mut acad_version: Option<String> = None;
    let mut insunits: Option<i32> = None;
    let mut handseed: Option<u64> = None;
    let mut seen_handles: BTreeSet<u64> = BTreeSet::new();
    let mut max_handle: u64 = 0;

    let mut layers: BTreeSet<String> = BTreeSet::new();
    let mut layers_lower: BTreeSet<String> = BTreeSet::new();
    let mut dimstyles: BTreeSet<String> = BTreeSet::new();
    let mut dimstyles_lower: BTreeSet<String> = BTreeSet::new();
    let mut block_records_lower: BTreeSet<String> = BTreeSet::new();
    let mut blocks: BTreeSet<String> = BTreeSet::new();
    let mut blocks_lower: BTreeSet<String> = BTreeSet::new();
    let mut entity_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut entity_layer_refs: Vec<(String, usize, String)> = Vec::new();
    let mut dim_refs: Vec<(usize, String, String)> = Vec::new();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        Header,
        Tables,
        Blocks,
        Entities,
        Objects,
        Other,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum TableKind {
        Layer,
        DimStyle,
        BlockRecord,
        Other,
    }

    let mut section = Section::None;
    let mut expect_section_name = false;
    let mut current_var: Option<&str> = None;

    // TABLES state.
    let mut in_table = false;
    let mut expect_table_name = false;
    let mut table_kind = TableKind::Other;
    let mut table_record: Option<&str> = None;

    // BLOCKS state.
    let mut in_block = false;
    let mut in_block_header = false;
    let mut block_name_recorded = false;
    let mut block_entity: Option<ActiveEntityCheck> = None;

    // ENTITIES state.
    let mut active_entity: Option<ActiveEntityCheck> = None;

    let finalize_entity = |ent: ActiveEntityCheck,
                           in_entities_section: bool,
                           layer_refs: &mut Vec<(String, usize, String)>,
                           dims: &mut Vec<(usize, String, String)>|
     -> Result<(), String> {
        let layer = ent.layer.ok_or_else(|| {
            format!(
                "entity `{}` at pair {} is missing required group 8 layer",
                ent.entity_type, ent.start_pair
            )
        })?;
        if !is_valid_dxf_table_layer_name(&layer) {
            return Err(format!(
                "entity `{}` at pair {} has invalid group 8 layer `{layer}`",
                ent.entity_type, ent.start_pair
            ));
        }
        layer_refs.push((ent.entity_type.clone(), ent.start_pair, layer));
        if in_entities_section && ent.entity_type == "DIMENSION" {
            let blk = ent.dim_block.ok_or_else(|| {
                format!(
                    "DIMENSION at pair {} is missing required group 2 geometry block name",
                    ent.start_pair
                )
            })?;
            if blk.is_empty() {
                return Err(format!(
                    "DIMENSION at pair {} has empty group 2 geometry block name",
                    ent.start_pair
                ));
            }
            let style = ent.dim_style.ok_or_else(|| {
                format!(
                    "DIMENSION at pair {} is missing required group 3 dimstyle name",
                    ent.start_pair
                )
            })?;
            if style.is_empty() {
                return Err(format!(
                    "DIMENSION at pair {} has empty group 3 dimstyle name",
                    ent.start_pair
                ));
            }
            dims.push((ent.start_pair, blk, style));
        }
        Ok(())
    };

    for (pair_idx, &(code, val)) in pairs.iter().enumerate() {
        if saw_eof {
            return Err(format!(
                "unexpected trailing DXF data after EOF at pair {pair_idx}"
            ));
        }
        let val_trim = val.trim();

        if is_numeric_float_group(code) {
            let parsed = val_trim.parse::<f64>().map_err(|err| {
                format!("invalid float `{val_trim}` for group {code} at pair {pair_idx}: {err}")
            })?;
            if !parsed.is_finite() {
                return Err(format!(
                    "non-finite float `{val_trim}` for group {code} at pair {pair_idx}"
                ));
            }
        }

        if expect_section_name {
            if code != 2 {
                return Err(format!(
                    "expected group code 2 section name after SECTION at pair {pair_idx}, got {code}"
                ));
            }
            expect_section_name = false;
            section = match val_trim {
                "HEADER" => {
                    has_header = true;
                    Section::Header
                }
                "TABLES" => {
                    has_tables = true;
                    Section::Tables
                }
                "BLOCKS" => {
                    has_blocks = true;
                    Section::Blocks
                }
                "ENTITIES" => {
                    has_entities = true;
                    Section::Entities
                }
                "OBJECTS" => Section::Objects,
                _ => Section::Other,
            };
            current_var = None;
            continue;
        }

        // Track global handles outside HEADER (where group 5 is $HANDSEED).
        if section != Section::Header && (code == 5 || code == 105) {
            let h = parse_hex_handle(val_trim, pair_idx, code)?;
            if !seen_handles.insert(h) {
                return Err(format!(
                    "duplicate DXF handle `{val_trim}` (0x{h:X}) at pair {pair_idx}"
                ));
            }
            max_handle = max_handle.max(h);
        }

        if code == 0 {
            match val_trim {
                "SECTION" => {
                    if section != Section::None {
                        return Err(format!("nested SECTION before ENDSEC at pair {pair_idx}"));
                    }
                    expect_section_name = true;
                    continue;
                }
                "ENDSEC" => {
                    if section == Section::None {
                        return Err(format!("ENDSEC outside SECTION at pair {pair_idx}"));
                    }
                    if in_table || expect_table_name {
                        return Err(format!(
                            "unclosed TABLE encountered at ENDSEC (pair {pair_idx})"
                        ));
                    }
                    if in_block {
                        return Err(format!(
                            "unclosed BLOCK encountered at ENDSEC (pair {pair_idx})"
                        ));
                    }
                    if let Some(ent) = block_entity.take() {
                        finalize_entity(ent, false, &mut entity_layer_refs, &mut dim_refs)?;
                    }
                    if let Some(ent) = active_entity.take() {
                        finalize_entity(ent, true, &mut entity_layer_refs, &mut dim_refs)?;
                    }
                    section = Section::None;
                    current_var = None;
                    table_record = None;
                    continue;
                }
                "EOF" => {
                    if section != Section::None {
                        return Err(String::from("EOF encountered before ENDSEC"));
                    }
                    saw_eof = true;
                    continue;
                }
                _ => {}
            }
        }

        match section {
            Section::None => {
                return Err(format!(
                    "unexpected group pair ({code}, `{val_trim}`) outside SECTION at pair {pair_idx}"
                ));
            }
            Section::Header => {
                if code == 9 {
                    current_var = Some(val_trim);
                } else if current_var == Some("$ACADVER") && code == 1 {
                    acad_version = Some(val_trim.to_owned());
                } else if current_var == Some("$INSUNITS") && code == 70 {
                    let parsed = val_trim
                        .parse::<i32>()
                        .map_err(|e| format!("invalid $INSUNITS value `{val_trim}`: {e}"))?;
                    insunits = Some(parsed);
                } else if current_var == Some("$HANDSEED") && code == 5 {
                    handseed = Some(parse_hex_handle(val_trim, pair_idx, 5)?);
                }
            }
            Section::Tables => {
                if expect_table_name {
                    if code != 2 {
                        return Err(format!(
                            "expected group 2 table name after TABLE at pair {pair_idx}, got {code}"
                        ));
                    }
                    expect_table_name = false;
                    table_kind = match val_trim {
                        "LAYER" => {
                            has_layer_table = true;
                            TableKind::Layer
                        }
                        "DIMSTYLE" => TableKind::DimStyle,
                        "BLOCK_RECORD" => TableKind::BlockRecord,
                        _ => TableKind::Other,
                    };
                    continue;
                }
                if code == 0 {
                    match val_trim {
                        "TABLE" => {
                            if in_table {
                                return Err(format!(
                                    "nested TABLE before ENDTAB at pair {pair_idx}"
                                ));
                            }
                            in_table = true;
                            expect_table_name = true;
                            table_record = None;
                        }
                        "ENDTAB" => {
                            if !in_table {
                                return Err(format!("ENDTAB outside TABLE at pair {pair_idx}"));
                            }
                            in_table = false;
                            expect_table_name = false;
                            table_kind = TableKind::Other;
                            table_record = None;
                        }
                        rec => {
                            if !in_table {
                                return Err(format!(
                                    "unexpected table record `{rec}` outside TABLE at pair {pair_idx}"
                                ));
                            }
                            table_record = Some(rec);
                        }
                    }
                } else if code == 2 {
                    match (table_kind, table_record) {
                        (TableKind::Layer, Some("LAYER")) => {
                            if !is_valid_dxf_table_layer_name(val_trim) {
                                return Err(format!(
                                    "illegal DXF layer name `{val_trim}` in TABLES/LAYER at pair {pair_idx}"
                                ));
                            }
                            if !layers_lower.insert(val_trim.to_lowercase()) {
                                return Err(format!(
                                    "duplicate case-folded LAYER record `{val_trim}` at pair {pair_idx}"
                                ));
                            }
                            layers.insert(val_trim.to_owned());
                            table_record = None;
                        }
                        (TableKind::DimStyle, Some("DIMSTYLE")) => {
                            if val_trim.is_empty() {
                                return Err(format!("empty DIMSTYLE name at pair {pair_idx}"));
                            }
                            dimstyles_lower.insert(val_trim.to_lowercase());
                            dimstyles.insert(val_trim.to_owned());
                            table_record = None;
                        }
                        (TableKind::BlockRecord, Some("BLOCK_RECORD")) => {
                            if val_trim.is_empty() {
                                return Err(format!("empty BLOCK_RECORD name at pair {pair_idx}"));
                            }
                            block_records_lower.insert(val_trim.to_lowercase());
                            table_record = None;
                        }
                        _ => {}
                    }
                }
            }
            Section::Blocks => {
                if code == 0 {
                    if let Some(ent) = block_entity.take() {
                        finalize_entity(ent, false, &mut entity_layer_refs, &mut dim_refs)?;
                    }
                    match val_trim {
                        "BLOCK" => {
                            if in_block {
                                return Err(format!(
                                    "nested BLOCK before ENDBLK at pair {pair_idx}"
                                ));
                            }
                            in_block = true;
                            in_block_header = true;
                            block_name_recorded = false;
                            block_entity = Some(ActiveEntityCheck {
                                entity_type: String::from("BLOCK"),
                                start_pair: pair_idx,
                                ..ActiveEntityCheck::default()
                            });
                        }
                        "ENDBLK" => {
                            if !in_block {
                                return Err(format!("ENDBLK outside BLOCK at pair {pair_idx}"));
                            }
                            if !block_name_recorded {
                                return Err(format!(
                                    "BLOCK closed at pair {pair_idx} without group 2 block name"
                                ));
                            }
                            in_block = false;
                            in_block_header = false;
                            block_entity = Some(ActiveEntityCheck {
                                entity_type: String::from("ENDBLK"),
                                start_pair: pair_idx,
                                ..ActiveEntityCheck::default()
                            });
                        }
                        ent_type => {
                            if !in_block {
                                return Err(format!(
                                    "entity `{ent_type}` outside BLOCK in BLOCKS section at pair {pair_idx}"
                                ));
                            }
                            in_block_header = false;
                            block_entity = Some(ActiveEntityCheck {
                                entity_type: ent_type.to_owned(),
                                start_pair: pair_idx,
                                ..ActiveEntityCheck::default()
                            });
                        }
                    }
                } else {
                    if in_block_header && code == 2 && !block_name_recorded {
                        if val_trim.is_empty() {
                            return Err(format!("empty BLOCK name at pair {pair_idx}"));
                        }
                        blocks_lower.insert(val_trim.to_lowercase());
                        blocks.insert(val_trim.to_owned());
                        block_name_recorded = true;
                    }
                    if code == 8
                        && let Some(ent) = block_entity.as_mut()
                    {
                        ent.layer = Some(val_trim.to_owned());
                    }
                }
            }
            Section::Entities => {
                if code == 0 {
                    if let Some(ent) = active_entity.take() {
                        finalize_entity(ent, true, &mut entity_layer_refs, &mut dim_refs)?;
                    }
                    *entity_counts.entry(val_trim.to_owned()).or_insert(0) += 1;
                    active_entity = Some(ActiveEntityCheck {
                        entity_type: val_trim.to_owned(),
                        start_pair: pair_idx,
                        ..ActiveEntityCheck::default()
                    });
                } else if let Some(ent) = active_entity.as_mut() {
                    if code == 8 {
                        ent.layer = Some(val_trim.to_owned());
                    } else if ent.entity_type == "DIMENSION" && code == 2 {
                        ent.dim_block = Some(val_trim.to_owned());
                    } else if ent.entity_type == "DIMENSION" && code == 3 {
                        ent.dim_style = Some(val_trim.to_owned());
                    }
                }
            }
            Section::Objects | Section::Other => {}
        }
    }

    if let Some(ent) = block_entity.take() {
        finalize_entity(ent, false, &mut entity_layer_refs, &mut dim_refs)?;
    }

    if !saw_eof {
        return Err(String::from("missing required EOF marker"));
    }
    if !has_header {
        return Err(String::from("missing required HEADER section"));
    }
    let acad_version =
        acad_version.ok_or_else(|| String::from("missing $ACADVER in HEADER section"))?;
    if acad_version != "AC1024" {
        return Err(format!(
            "unsupported $ACADVER `{acad_version}`; expected `AC1024`"
        ));
    }
    let insunits = insunits.ok_or_else(|| String::from("missing $INSUNITS in HEADER section"))?;
    let handseed = handseed.ok_or_else(|| String::from("missing $HANDSEED in HEADER section"))?;
    if handseed <= max_handle {
        return Err(format!(
            "$HANDSEED (0x{handseed:X}) must be strictly greater than max entity handle (0x{max_handle:X})"
        ));
    }
    if !has_tables || !has_layer_table {
        return Err(String::from("missing required TABLES / LAYER table"));
    }
    if !has_blocks {
        return Err(String::from("missing required BLOCKS section"));
    }
    if !has_entities {
        return Err(String::from("missing required ENTITIES section"));
    }

    for (ent_type, pair_idx, layer) in &entity_layer_refs {
        if !layers_lower.contains(&layer.to_lowercase()) {
            return Err(format!(
                "entity `{ent_type}` at pair {pair_idx} references undeclared layer `{layer}` not present in TABLES/LAYER"
            ));
        }
    }
    for (pair_idx, blk, style) in &dim_refs {
        let blk_lower = blk.to_lowercase();
        if !block_records_lower.contains(&blk_lower) {
            return Err(format!(
                "DIMENSION at pair {pair_idx} references block `{blk}` missing from TABLES/BLOCK_RECORD"
            ));
        }
        if !blocks_lower.contains(&blk_lower) {
            return Err(format!(
                "DIMENSION at pair {pair_idx} references block `{blk}` missing from BLOCKS"
            ));
        }
        if !dimstyles_lower.contains(&style.to_lowercase()) {
            return Err(format!(
                "DIMENSION at pair {pair_idx} references dimstyle `{style}` missing from TABLES/DIMSTYLE"
            ));
        }
    }

    Ok(DxfSummary {
        acad_version,
        insunits,
        layers,
        blocks,
        dimstyles,
        entity_counts,
    })
}
