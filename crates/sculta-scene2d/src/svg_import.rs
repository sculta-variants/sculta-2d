//! Sandboxed, WASM-safe `usvg`-backed SVG projection geometry flattener.
//!
//! Parses external SVG projection assets strictly in-memory with zero system fonts,
//! zero filesystem/network/data-URI reads, and zero raw XML passthrough, returning
//! deterministic numeric polylines in normalized `[0..view_width] × [0..view_height]`
//! Y-down canvas coordinates.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use usvg::tiny_skia_path::{PathSegment, Point};

/// Maximum accepted SVG asset byte size (4 MiB).
const MAX_SVG_BYTES: usize = 4 * 1024 * 1024;
/// Maximum number of flattened polylines produced from a single SVG asset.
const MAX_POLYLINES: usize = 4_096;
/// Maximum total number of flattened vertices produced across all polylines.
const MAX_TOTAL_POINTS: usize = 32_768;
/// Defensive recursion cap on XML/`usvg::Group` nesting depth.
const MAX_TREE_DEPTH: usize = 128;
/// Maximum raw `<use>` elements allowed in a single SVG asset.
const MAX_USE_ELEMENTS: usize = 512;
/// Maximum chained `<use>` reference depth allowed in a single SVG asset.
const MAX_USE_DEPTH: usize = 16;
/// Maximum `<clipPath>` elements allowed in a single SVG asset.
const MAX_CLIP_PATH_ELEMENTS: usize = 64;
/// Maximum `clipPathUnits="objectBoundingBox"` `<clipPath>` elements allowed in a single SVG asset.
const MAX_OBB_CLIP_PATH_ELEMENTS: usize = 8;
/// Maximum total elements bearing a `clip-path` attribute allowed in a single SVG asset.
const MAX_CLIP_PATH_REFS: usize = MAX_POLYLINES;
/// Maximum raw XML elements scanned in a single SVG asset.
const MAX_TOTAL_XML_ELEMENTS: usize = 16_384;
/// Minimum curve subdivision steps for non-collinear quadratic/cubic segments.
const MIN_CURVE_STEPS: usize = 4;
/// Maximum curve subdivision steps per quadratic/cubic segment.
const MAX_CURVE_STEPS: usize = 16;
/// Tolerance for deduplicating consecutive identical points and closing vertices.
const DEDUP_EPS: f64 = 1e-9;
/// Tolerance for convex clip half-plane inclusion tests.
const CLIP_EPS: f64 = 1e-7;

/// A single flattened vector subpath in normalized SVG canvas coordinates (Y-down).
#[derive(Debug, Clone, PartialEq)]
pub struct FlattenedSvgPolyline {
    /// Ordered 2D vertices in `[0..view_width] × [0..view_height]` canvas space.
    pub points: Vec<[f64; 2]>,
    /// Whether the subpath was closed via `Z` / closed SVG primitive.
    pub closed: bool,
}

/// Result of parsing and flattening an SVG projection asset via `usvg`.
#[derive(Debug, Clone, PartialEq)]
pub struct FlattenedSvgProjection {
    /// Positive finite viewport width resolved by `usvg`.
    pub view_width: f64,
    /// Positive finite viewport height resolved by `usvg`.
    pub view_height: f64,
    /// Explicit physical `[width_mm, height_mm]` declared on the root `<svg>` element
    /// when at least one root axis uses a physical length unit (`mm`, `cm`, `in`, `pt`, `pc`).
    pub physical_size_mm: Option<[f64; 2]>,
    /// Flattened visible vector polylines in deterministic document order.
    pub polylines: Vec<FlattenedSvgPolyline>,
}

fn contains_ascii_case_insensitive(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|win| win.eq_ignore_ascii_case(needle))
}

fn dist2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

fn cross2d(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn lerp2d(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

fn polygon_signed_area2(pts: &[[f64; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    sum
}

// ============================================================================
// Pre-parse XML, root viewport, <use> bomb, and strict geometry validation
// ============================================================================

/// Millimeters per CSS pixel at the SVG/CSS standard 96 dpi.
const MM_PER_CSS_PX: f64 = 25.4 / 96.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SvgLengthUnit {
    /// Physical length unit converted directly to millimeters (`mm`, `cm`, `in`, `pt`, `pc`).
    PhysicalMm,
    /// Unitless or CSS `px` (convertible to mm at 96 dpi when paired with a physical axis).
    CssPx,
    /// Percentage length (`%`).
    Percent,
    /// Font-relative or other non-px non-physical CSS length (`em`, `ex`, `rem`, `q`).
    Other,
}

#[derive(Debug, Clone, Copy)]
struct ParsedSvgLength {
    value: f64,
    unit: SvgLengthUnit,
    mm: Option<f64>,
}

fn is_svg_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C)
}

fn skip_svg_ws(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && is_svg_ws(bytes[pos]) {
        pos += 1;
    }
    pos
}

/// Scans a single finite SVG float starting at `pos`, returning `(value, next_pos)`.
fn scan_svg_number(bytes: &[u8], pos: usize) -> Result<(f64, usize), String> {
    let start = pos;
    let mut i = pos;
    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
        i += 1;
    }
    let int_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let has_int = i > int_start;
    let mut has_frac = false;
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        has_frac = i > frac_start;
    }
    if !has_int && !has_frac {
        return Err(String::from(
            "expected finite numeric token in SVG geometry",
        ));
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        let exp_pos = i;
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let exp_digits = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_digits {
            return Err(format!(
                "malformed scientific exponent at byte {exp_pos} in SVG numeric token"
            ));
        }
    }
    let slice = std::str::from_utf8(&bytes[start..i])
        .map_err(|_| String::from("invalid UTF-8 in SVG numeric token"))?;
    let val = slice
        .parse::<f64>()
        .map_err(|_| format!("invalid SVG numeric token `{slice}`"))?;
    if !val.is_finite() {
        return Err(format!("non-finite SVG numeric token `{slice}`"));
    }
    Ok((val, i))
}

fn parse_svg_length_attr(raw: &str, attr_name: &str) -> Result<ParsedSvgLength, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("SVG attribute `{attr_name}` must not be empty"));
    }
    let bytes = trimmed.as_bytes();
    let (value, next) = scan_svg_number(bytes, 0)
        .map_err(|e| format!("invalid SVG length `{raw}` on `{attr_name}`: {e}"))?;
    let unit_raw = &trimmed[next..];
    if unit_raw.bytes().any(is_svg_ws) {
        return Err(format!(
            "unexpected trailing tokens in SVG length `{raw}` on `{attr_name}`"
        ));
    }
    let unit = unit_raw.to_ascii_lowercase();
    let (length_unit, mm) = match unit.as_str() {
        "" | "px" => (SvgLengthUnit::CssPx, None),
        "em" | "ex" | "rem" | "q" => (SvgLengthUnit::Other, None),
        "%" => (SvgLengthUnit::Percent, None),
        "mm" => (SvgLengthUnit::PhysicalMm, Some(value)),
        "cm" => (SvgLengthUnit::PhysicalMm, Some(value * 10.0)),
        "in" => (SvgLengthUnit::PhysicalMm, Some(value * 25.4)),
        "pt" => (SvgLengthUnit::PhysicalMm, Some(value * (25.4 / 72.0))),
        "pc" => (SvgLengthUnit::PhysicalMm, Some(value * (25.4 / 6.0))),
        _ => {
            return Err(format!(
                "unsupported unit `{unit_raw}` in SVG length `{raw}` on `{attr_name}`"
            ));
        }
    };
    if let Some(mm_val) = mm
        && !mm_val.is_finite()
    {
        return Err(format!(
            "physical SVG length `{raw}` on `{attr_name}` overflows finite range"
        ));
    }
    Ok(ParsedSvgLength {
        value,
        unit: length_unit,
        mm,
    })
}

fn parse_svg_number_list(raw: &str, attr_name: &str) -> Result<Vec<f64>, String> {
    let bytes = raw.as_bytes();
    let mut pos = skip_svg_ws(bytes, 0);
    let mut nums = Vec::new();
    while pos < bytes.len() {
        if !nums.is_empty() && bytes[pos] == b',' {
            pos = skip_svg_ws(bytes, pos + 1);
            if pos >= bytes.len() {
                return Err(format!(
                    "trailing comma in SVG `{attr_name}` attribute `{raw}`"
                ));
            }
        } else if bytes[pos] == b',' {
            return Err(format!(
                "leading comma in SVG `{attr_name}` attribute `{raw}`"
            ));
        }
        let (val, next) = scan_svg_number(bytes, pos)
            .map_err(|e| format!("invalid number in SVG `{attr_name}` attribute: {e}"))?;
        nums.push(val);
        pos = skip_svg_ws(bytes, next);
    }
    Ok(nums)
}

fn skip_path_comma_wsp(bytes: &[u8], pos: usize) -> Result<(usize, bool), String> {
    let p = skip_svg_ws(bytes, pos);
    if p < bytes.len() && bytes[p] == b',' {
        let after = skip_svg_ws(bytes, p + 1);
        if after >= bytes.len() || bytes[after] == b',' {
            return Err(String::from("stray or duplicate comma in SVG path data"));
        }
        Ok((after, true))
    } else {
        Ok((p, false))
    }
}

fn scan_path_arc_flag(bytes: &[u8], pos: usize) -> Result<usize, String> {
    if pos >= bytes.len() {
        return Err(String::from("incomplete arc flag in SVG path data"));
    }
    if matches!(bytes[pos], b'0' | b'1') {
        Ok(pos + 1)
    } else {
        Err(format!(
            "invalid arc flag `{}` in SVG path data (expected 0 or 1)",
            bytes[pos] as char
        ))
    }
}

fn is_path_command(b: u8) -> bool {
    matches!(
        b,
        b'M' | b'm'
            | b'L'
            | b'l'
            | b'H'
            | b'h'
            | b'V'
            | b'v'
            | b'C'
            | b'c'
            | b'S'
            | b's'
            | b'Q'
            | b'q'
            | b'T'
            | b't'
            | b'A'
            | b'a'
            | b'Z'
            | b'z'
    )
}

fn can_start_svg_number(b: u8) -> bool {
    b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.')
}

/// Strictly validates SVG 1.1/2 `<path d="...">` syntax and finite numeric operands
/// before permissive `usvg` parsing so malformed/partial paths fail closed.
fn validate_svg_path_data(d: &str) -> Result<(), String> {
    let bytes = d.as_bytes();
    let mut pos = skip_svg_ws(bytes, 0);
    if pos >= bytes.len() {
        return Ok(());
    }
    if !matches!(bytes[pos], b'M' | b'm') {
        return Err(format!(
            "SVG path data must begin with M/m command, found `{}`",
            bytes[pos] as char
        ));
    }

    while pos < bytes.len() {
        let cmd = bytes[pos];
        if !is_path_command(cmd) {
            return Err(format!(
                "invalid command or token `{}` in SVG path data",
                cmd as char
            ));
        }
        pos = skip_svg_ws(bytes, pos + 1);

        if matches!(cmd, b'Z' | b'z') {
            if pos < bytes.len() && !is_path_command(bytes[pos]) {
                return Err(format!(
                    "unexpected operand `{}` after Z/z in SVG path data",
                    bytes[pos] as char
                ));
            }
            continue;
        }

        // At least one parameter tuple is required after any non-Z command.
        if pos >= bytes.len() || !can_start_svg_number(bytes[pos]) {
            return Err(format!(
                "SVG path command `{}` is missing required numeric parameters",
                cmd as char
            ));
        }

        let mut tuple_idx = 0usize;
        loop {
            if tuple_idx > 0 {
                let (next_p, had_comma) = skip_path_comma_wsp(bytes, pos)?;
                if next_p >= bytes.len() {
                    if had_comma {
                        return Err(String::from("trailing comma in SVG path data"));
                    }
                    pos = next_p;
                    break;
                }
                if is_path_command(bytes[next_p]) {
                    if had_comma {
                        return Err(String::from(
                            "unexpected trailing comma before next command in SVG path data",
                        ));
                    }
                    pos = next_p;
                    break;
                }
                if !can_start_svg_number(bytes[next_p]) {
                    return Err(format!(
                        "unexpected character `{}` in SVG path data",
                        bytes[next_p] as char
                    ));
                }
                pos = next_p;
            }

            match cmd {
                b'H' | b'h' | b'V' | b'v' => {
                    let (_, n1) = scan_svg_number(bytes, pos)?;
                    pos = n1;
                }
                b'M' | b'm' | b'L' | b'l' | b'T' | b't' => {
                    let (_, n1) = scan_svg_number(bytes, pos)?;
                    let (p2, _) = skip_path_comma_wsp(bytes, n1)?;
                    let (_, n2) = scan_svg_number(bytes, p2)?;
                    pos = n2;
                }
                b'S' | b's' | b'Q' | b'q' => {
                    for arg_i in 0..4 {
                        if arg_i > 0 {
                            let (p_next, _) = skip_path_comma_wsp(bytes, pos)?;
                            pos = p_next;
                        }
                        let (_, n) = scan_svg_number(bytes, pos)?;
                        pos = n;
                    }
                }
                b'C' | b'c' => {
                    for arg_i in 0..6 {
                        if arg_i > 0 {
                            let (p_next, _) = skip_path_comma_wsp(bytes, pos)?;
                            pos = p_next;
                        }
                        let (_, n) = scan_svg_number(bytes, pos)?;
                        pos = n;
                    }
                }
                b'A' | b'a' => {
                    // rx, ry, x-axis-rotation, large-arc-flag, sweep-flag, x, y
                    let (_, n1) = scan_svg_number(bytes, pos)?;
                    let (p2, _) = skip_path_comma_wsp(bytes, n1)?;
                    let (_, n2) = scan_svg_number(bytes, p2)?;
                    let (p3, _) = skip_path_comma_wsp(bytes, n2)?;
                    let (_, n3) = scan_svg_number(bytes, p3)?;
                    let (p4, _) = skip_path_comma_wsp(bytes, n3)?;
                    let n4 = scan_path_arc_flag(bytes, p4)?;
                    let (p5, _) = skip_path_comma_wsp(bytes, n4)?;
                    let n5 = scan_path_arc_flag(bytes, p5)?;
                    let (p6, _) = skip_path_comma_wsp(bytes, n5)?;
                    let (_, n6) = scan_svg_number(bytes, p6)?;
                    let (p7, _) = skip_path_comma_wsp(bytes, n6)?;
                    let (_, n7) = scan_svg_number(bytes, p7)?;
                    pos = n7;
                }
                _ => unreachable!("handled above"),
            }
            tuple_idx += 1;
        }
    }

    Ok(())
}

fn is_svg_leaf_primitive_ci(local_name: &str) -> bool {
    local_name.eq_ignore_ascii_case("rect")
        || local_name.eq_ignore_ascii_case("polygon")
        || local_name.eq_ignore_ascii_case("polyline")
        || local_name.eq_ignore_ascii_case("path")
        || local_name.eq_ignore_ascii_case("circle")
        || local_name.eq_ignore_ascii_case("ellipse")
        || local_name.eq_ignore_ascii_case("line")
}

/// Decodes CSS backslash escape sequences (`\XXXXXX` up to 6 hex digits plus optional single
/// CSS whitespace, or `\c`) inside a property identifier.
fn decode_css_ident(raw: &str) -> String {
    let trimmed = raw.trim();
    if !trimmed.contains('\\') {
        return trimmed.to_owned();
    }
    let bytes = trimmed.as_bytes();
    let mut out = String::with_capacity(trimmed.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            if bytes[i].is_ascii_hexdigit() {
                let hex_start = i;
                let mut count = 0usize;
                while i < bytes.len() && count < 6 && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                    count += 1;
                }
                if let Ok(hex_str) = std::str::from_utf8(&bytes[hex_start..i])
                    && let Ok(code) = u32::from_str_radix(hex_str, 16)
                    && code != 0
                    && let Some(ch) = char::from_u32(code)
                {
                    out.push(ch);
                }
                if i < bytes.len() {
                    if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                        i += 2;
                    } else if matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0C) {
                        i += 1;
                    }
                }
            } else if bytes[i] == b'\r' || bytes[i] == b'\n' || bytes[i] == 0x0C {
                if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    i += 2;
                } else {
                    i += 1;
                }
            } else if let Some(ch) = trimmed[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
        } else if let Some(ch) = trimmed[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out.trim().to_owned()
}

/// Strips CSS `/* ... */` comments (unclosed comments run to EOF) without dropping surrounding bytes,
/// so split tokens like `u/*x*/rl(#c)` reassemble cleanly.
fn strip_css_comments(css: &str) -> String {
    let bytes = css.as_bytes();
    let mut out = String::with_capacity(css.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = if i + 1 < bytes.len() {
                i + 2
            } else {
                bytes.len()
            };
        } else if let Some(ch) = css[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Returns `true` iff ASCII-lowercased text contains `url` followed by optional ASCII whitespace
/// and `(`.
fn has_url_call(lowercased: &str) -> bool {
    let bytes = lowercased.as_bytes();
    let mut i = 0usize;
    while i + 3 < bytes.len() {
        if let Some(rel) = lowercased[i..].find("url") {
            let mut pos = i + rel + 3;
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < bytes.len() && bytes[pos] == b'(' {
                return true;
            }
            i += rel + 3;
        } else {
            break;
        }
    }
    false
}

/// Returns `true` iff a `<style>` stylesheet contains any `url(...)` functional reference
/// (after CSS backslash decoding) in either the raw text or comment-stripped text.
///
/// Intentionally performs **zero** quote, brace, or declaration-splitting parsing so no
/// `simplecss 0.2.2` quirk (e.g. `"\\" "`, `f(") ; clip-path:url(#c) ; x(")`, `*clip-path:`,
/// or `!important clip-path:` without `;`) can hide a `url(#...)` clip-path reference.
fn css_contains_url_func(css: &str) -> bool {
    let decoded_raw = decode_css_ident(css).to_ascii_lowercase();
    if has_url_call(&decoded_raw) {
        return true;
    }
    let stripped = strip_css_comments(css);
    let decoded_stripped = decode_css_ident(&stripped).to_ascii_lowercase();
    has_url_call(&decoded_stripped)
}

fn node_has_clip_path_or_style(node: usvg::roxmltree::Node<'_, '_>) -> bool {
    node.attributes().any(|attr| {
        let name = attr.name();
        name.eq_ignore_ascii_case("clip-path") || name.eq_ignore_ascii_case("style")
    })
}

fn node_elem_id(node: usvg::roxmltree::Node<'_, '_>) -> Option<String> {
    if let Some(val) = node.attribute("id") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    node.attributes()
        .find(|a| a.name() == "id")
        .map(|a| a.value().trim().to_owned())
        .filter(|v| !v.is_empty())
}

#[derive(Default)]
struct IdUseNode {
    direct_shapes: usize,
    contained_ids: Vec<String>,
    direct_uses: Vec<String>,
}

struct ValidatedSvgDoc {
    physical_size_mm: Option<[f64; 2]>,
    /// Optional `(insert_byte_offset, attr_snippet)` anchored to the `roxmltree` range of the
    /// present root physical axis so a single physical axis + `viewBox` resolves without
    /// letterboxing in `usvg::Tree::from_xmltree`.
    root_axis_patch: Option<(usize, String)>,
}

fn validate_shape_attributes(tag: &str, node: usvg::roxmltree::Node<'_, '_>) -> Result<(), String> {
    match tag {
        "path" => {
            if let Some(val) = node.attribute("d") {
                validate_svg_path_data(val)?;
            }
        }
        "line" | "rect" | "circle" | "ellipse" | "polygon" | "polyline" => {
            for attr in node.attributes() {
                if attr.namespace().is_some() {
                    continue;
                }
                let name = attr.name();
                let val = attr.value();
                match name {
                    "x" | "y" | "x1" | "y1" | "x2" | "y2" | "cx" | "cy" => {
                        let _ = parse_svg_length_attr(val, name)?;
                    }
                    "r" | "rx" | "ry" | "width" | "height" => {
                        let parsed = parse_svg_length_attr(val, name)?;
                        if parsed.value < 0.0 {
                            return Err(format!("negative SVG `{name}` value `{val}` on <{tag}>"));
                        }
                    }
                    "points" if matches!(tag, "polygon" | "polyline") => {
                        let nums = parse_svg_number_list(val, "points")?;
                        if !nums.len().is_multiple_of(2) {
                            return Err(format!(
                                "SVG <{tag}> points attribute has odd number of coordinates ({})",
                                nums.len()
                            ));
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn eval_use_node(
    id: &str,
    nodes: &BTreeMap<String, IdUseNode>,
    disallowed_ids: &BTreeSet<String>,
    visiting: &mut BTreeSet<String>,
    memo: &mut BTreeMap<String, (usize, usize)>,
) -> Result<(usize, usize), String> {
    if disallowed_ids.contains(id) {
        return Err(format!(
            "SVG <use> references unknown or disallowed target '#{id}'"
        ));
    }
    if let Some(&cached) = memo.get(id) {
        return Ok(cached);
    }
    let Some(node) = nodes.get(id) else {
        return Err(format!(
            "SVG <use> references unknown or disallowed target '#{id}'"
        ));
    };
    if !visiting.insert(id.to_owned()) {
        return Err(format!(
            "SVG <use> contains a cyclic reference through `#{id}`"
        ));
    }

    let mut total = node.direct_shapes;
    let mut max_depth = 0usize;

    for child_id in &node.contained_ids {
        let (c_count, c_depth) = eval_use_node(child_id, nodes, disallowed_ids, visiting, memo)?;
        total = total.saturating_add(c_count);
        max_depth = max_depth.max(c_depth);
        if total > MAX_POLYLINES {
            return Err(format!(
                "SVG <use> expansion exceeds maximum instance budget ({MAX_POLYLINES})"
            ));
        }
    }

    for target_id in &node.direct_uses {
        let (t_count, t_depth) = eval_use_node(target_id, nodes, disallowed_ids, visiting, memo)?;
        let depth_here = t_depth.saturating_add(1);
        if depth_here > MAX_USE_DEPTH {
            return Err(format!(
                "SVG <use> reference depth exceeds maximum ({MAX_USE_DEPTH})"
            ));
        }
        total = total.saturating_add(t_count.max(1));
        max_depth = max_depth.max(depth_here);
        if total > MAX_POLYLINES {
            return Err(format!(
                "SVG <use> expansion exceeds maximum instance budget ({MAX_POLYLINES})"
            ));
        }
    }

    visiting.remove(id);
    let result = (total.max(1), max_depth);
    memo.insert(id.to_owned(), result);
    Ok(result)
}

fn validate_root_viewport(root: usvg::roxmltree::Node<'_, '_>) -> Result<ValidatedSvgDoc, String> {
    let root_name = root.tag_name().name();
    if !root_name.eq_ignore_ascii_case("svg") {
        return Err(format!(
            "SVG root element must be <svg>, found <{root_name}>"
        ));
    }

    let mut viewbox_dims: Option<[f64; 2]> = None;
    let mut parsed_width: Option<(ParsedSvgLength, usize)> = None;
    let mut parsed_height: Option<(ParsedSvgLength, usize)> = None;

    if let Some(v) = root.attribute("viewBox") {
        let nums = parse_svg_number_list(v, "viewBox")?;
        if nums.len() != 4 {
            return Err(format!(
                "SVG root viewBox must contain exactly 4 finite numbers, got {}",
                nums.len()
            ));
        }
        if nums[2] <= 0.0 || nums[3] <= 0.0 {
            return Err(format!(
                "SVG root viewBox dimensions must be strictly positive, got {}x{}",
                nums[2], nums[3]
            ));
        }
        viewbox_dims = Some([nums[2], nums[3]]);
    }

    for attr in root.attributes() {
        if attr.namespace().is_some() {
            continue;
        }
        match attr.name() {
            "width" => {
                let w = parse_svg_length_attr(attr.value(), "width")?;
                if w.value <= 0.0 {
                    return Err(format!(
                        "SVG root width must be strictly positive, got `{}`",
                        attr.value()
                    ));
                }
                parsed_width = Some((w, attr.range().end));
            }
            "height" => {
                let h = parse_svg_length_attr(attr.value(), "height")?;
                if h.value <= 0.0 {
                    return Err(format!(
                        "SVG root height must be strictly positive, got `{}`",
                        attr.value()
                    ));
                }
                parsed_height = Some((h, attr.range().end));
            }
            _ => {}
        }
    }

    let has_explicit_wh = parsed_width.is_some_and(|(w, _)| w.unit != SvgLengthUnit::Percent)
        && parsed_height.is_some_and(|(h, _)| h.unit != SvgLengthUnit::Percent);
    if viewbox_dims.is_none() && !has_explicit_wh {
        return Err(String::from(
            "SVG root <svg> must specify a valid positive viewBox or positive width and height",
        ));
    }

    let width_mm = parsed_width.and_then(|(w, _)| w.mm);
    let height_mm = parsed_height.and_then(|(h, _)| h.mm);
    let mut physical_size_mm: Option<[f64; 2]> = None;
    let mut root_axis_patch: Option<(usize, String)> = None;

    match (width_mm, height_mm) {
        (Some(w_mm), Some(h_mm)) => {
            if !w_mm.is_finite() || !h_mm.is_finite() || w_mm <= 0.0 || h_mm <= 0.0 {
                return Err(String::from(
                    "SVG root physical width/height must be finite and strictly positive",
                ));
            }
            physical_size_mm = Some([w_mm, h_mm]);
        }
        (Some(w_mm), None) => {
            let h_mm = match parsed_height {
                Some((h, _)) if h.unit == SvgLengthUnit::CssPx => h.value * MM_PER_CSS_PX,
                Some(_) => {
                    return Err(String::from(
                        "SVG root <svg> mixes physical width with ambiguous height unit; use physical units, px/unitless, or omit height with a viewBox",
                    ));
                }
                None => {
                    let Some([vb_w, vb_h]) = viewbox_dims else {
                        return Err(String::from(
                            "SVG root <svg> specifies physical width without height or viewBox",
                        ));
                    };
                    w_mm * (vb_h / vb_w)
                }
            };
            if !h_mm.is_finite() || h_mm <= 0.0 {
                return Err(String::from(
                    "derived SVG root physical height overflows finite positive range",
                ));
            }
            if parsed_height.is_none()
                && let Some((_, width_end)) = parsed_width
            {
                root_axis_patch = Some((width_end, format!(" height=\"{h_mm}mm\"")));
            }
            physical_size_mm = Some([w_mm, h_mm]);
        }
        (None, Some(h_mm)) => {
            let w_mm = match parsed_width {
                Some((w, _)) if w.unit == SvgLengthUnit::CssPx => w.value * MM_PER_CSS_PX,
                Some(_) => {
                    return Err(String::from(
                        "SVG root <svg> mixes physical height with ambiguous width unit; use physical units, px/unitless, or omit width with a viewBox",
                    ));
                }
                None => {
                    let Some([vb_w, vb_h]) = viewbox_dims else {
                        return Err(String::from(
                            "SVG root <svg> specifies physical height without width or viewBox",
                        ));
                    };
                    h_mm * (vb_w / vb_h)
                }
            };
            if !w_mm.is_finite() || w_mm <= 0.0 {
                return Err(String::from(
                    "derived SVG root physical width overflows finite positive range",
                ));
            }
            if parsed_width.is_none()
                && let Some((_, height_end)) = parsed_height
            {
                root_axis_patch = Some((height_end, format!(" width=\"{w_mm}mm\"")));
            }
            physical_size_mm = Some([w_mm, h_mm]);
        }
        (None, None) => {}
    }

    Ok(ValidatedSvgDoc {
        physical_size_mm,
        root_axis_patch,
    })
}

fn validate_svg_document(doc: &usvg::roxmltree::Document<'_>) -> Result<ValidatedSvgDoc, String> {
    let root = doc.root_element();
    let validated = validate_root_viewport(root)?;

    struct WalkFrame<'a, 'input> {
        node: usvg::roxmltree::Node<'a, 'input>,
        depth: usize,
        in_skipped_container: bool,
        inside_non_rendering: bool,
        nearest_ancestor_id: Option<String>,
    }

    let mut stack: Vec<WalkFrame<'_, '_>> = vec![WalkFrame {
        node: root,
        depth: 0,
        in_skipped_container: false,
        inside_non_rendering: false,
        nearest_ancestor_id: None,
    }];

    let mut total_xml_elements = 0usize;
    let mut clip_path_count = 0usize;
    let mut obb_clip_path_count = 0usize;
    let mut clip_path_ref_count = 0usize;
    let mut saw_style_clip_path = false;
    let mut total_use_elements = 0usize;
    let mut id_nodes: BTreeMap<String, IdUseNode> = BTreeMap::new();
    let mut disallowed_ids: BTreeSet<String> = BTreeSet::new();
    let mut root_use_targets: Vec<String> = Vec::new();
    let mut all_use_targets: Vec<String> = Vec::new();

    while let Some(frame) = stack.pop() {
        let node = frame.node;
        if frame.depth > MAX_TREE_DEPTH {
            return Err(format!(
                "SVG element nesting exceeds maximum depth ({MAX_TREE_DEPTH})"
            ));
        }

        total_xml_elements += 1;
        if total_xml_elements > MAX_TOTAL_XML_ELEMENTS {
            return Err(format!(
                "SVG asset exceeds maximum XML element budget ({MAX_TOTAL_XML_ELEMENTS})"
            ));
        }

        let local_name = node.tag_name().name();

        // Disallowed elements are rejected anywhere in the XML document (including inside
        // <script>, <style>, and <foreignObject>).
        let forbidden_tag = if local_name.eq_ignore_ascii_case("marker") {
            Some("marker")
        } else if local_name.eq_ignore_ascii_case("filter") {
            Some("filter")
        } else if local_name.eq_ignore_ascii_case("feimage") {
            Some("feImage")
        } else if local_name.eq_ignore_ascii_case("pattern") {
            Some("pattern")
        } else if local_name.eq_ignore_ascii_case("mask") {
            Some("mask")
        } else {
            None
        };
        if let Some(forbidden) = forbidden_tag {
            return Err(format!(
                "SVG projection contains an unsupported <{forbidden}> element"
            ));
        }

        // Check <style> stylesheets anywhere in the document (matching usvg's xml.descendants()).
        if local_name.eq_ignore_ascii_case("style") {
            let mut css = String::new();
            for child in node.children() {
                if child.is_text()
                    && let Some(t) = child.text()
                {
                    css.push_str(t);
                }
            }
            if css_contains_url_func(&css) {
                saw_style_clip_path = true;
            }
        }

        // Enforce independent cap on clip-path attribute references across the document.
        if node
            .attributes()
            .any(|attr| attr.name().eq_ignore_ascii_case("clip-path"))
        {
            clip_path_ref_count += 1;
            if clip_path_ref_count > MAX_CLIP_PATH_REFS {
                return Err(format!(
                    "SVG asset exceeds maximum clip-path reference budget ({MAX_CLIP_PATH_REFS})"
                ));
            }
        }

        // Enforce strict structural bounds on every <clipPath> element anywhere in the document.
        let is_clip_path = local_name.eq_ignore_ascii_case("clippath");
        if is_clip_path {
            clip_path_count += 1;
            if clip_path_count > MAX_CLIP_PATH_ELEMENTS {
                return Err(format!(
                    "SVG asset exceeds maximum <clipPath> element budget ({MAX_CLIP_PATH_ELEMENTS})"
                ));
            }
            if node.attributes().any(|a| {
                a.name().eq_ignore_ascii_case("clipPathUnits")
                    && a.value().trim().eq_ignore_ascii_case("objectboundingbox")
            }) {
                obb_clip_path_count += 1;
                if obb_clip_path_count > MAX_OBB_CLIP_PATH_ELEMENTS {
                    return Err(format!(
                        "SVG asset exceeds maximum objectBoundingBox <clipPath> budget ({MAX_OBB_CLIP_PATH_ELEMENTS})"
                    ));
                }
            }
            if node_has_clip_path_or_style(node) {
                return Err(String::from(
                    "SVG <clipPath> must not specify a clip-path or style attribute",
                ));
            }
            let mut child_elems = node.children().filter(|c| c.is_element());
            if let Some(child) = child_elems.next() {
                if child_elems.next().is_some() {
                    return Err(String::from(
                        "SVG <clipPath> must contain at most one leaf vector primitive",
                    ));
                }
                let child_name = child.tag_name().name();
                if !is_svg_leaf_primitive_ci(child_name) {
                    return Err(format!(
                        "SVG <clipPath> contains unsupported child element <{child_name}>"
                    ));
                }
                if child.children().any(|grandchild| grandchild.is_element()) {
                    return Err(format!(
                        "SVG <clipPath> leaf primitive <{child_name}> must not contain child elements"
                    ));
                }
                if node_has_clip_path_or_style(child) {
                    return Err(String::from(
                        "SVG <clipPath> descendant must not specify a clip-path or style attribute",
                    ));
                }
            }
        }

        let is_skipped_self = local_name.eq_ignore_ascii_case("script")
            || local_name.eq_ignore_ascii_case("style")
            || local_name.eq_ignore_ascii_case("foreignobject");
        let in_skipped = frame.in_skipped_container || is_skipped_self;

        let elem_id = node_elem_id(node);
        let (child_ancestor_id, child_inside_non_rendering) = if in_skipped {
            if let Some(id) = elem_id {
                disallowed_ids.insert(id);
            }
            (None, true)
        } else {
            if let Some(ref id) = elem_id {
                id_nodes.entry(id.clone()).or_default();
                if let Some(ref parent_id) = frame.nearest_ancestor_id
                    && parent_id != id
                {
                    id_nodes
                        .entry(parent_id.clone())
                        .or_default()
                        .contained_ids
                        .push(id.clone());
                }
            }

            if matches!(
                local_name,
                "path" | "line" | "rect" | "circle" | "ellipse" | "polygon" | "polyline"
            ) {
                validate_shape_attributes(local_name, node)?;
                let owner_id = elem_id.as_deref().or(frame.nearest_ancestor_id.as_deref());
                if let Some(oid) = owner_id {
                    let entry = id_nodes.entry(oid.to_owned()).or_default();
                    entry.direct_shapes = entry.direct_shapes.saturating_add(1);
                }
            } else if local_name == "use" {
                total_use_elements += 1;
                if total_use_elements > MAX_USE_ELEMENTS {
                    return Err(format!(
                        "SVG asset exceeds maximum <use> element budget ({MAX_USE_ELEMENTS})"
                    ));
                }
                for attr in node
                    .attributes()
                    .filter(|a| a.name().eq_ignore_ascii_case("href"))
                {
                    let href = attr.value().trim();
                    if let Some(target_id) = href.strip_prefix('#').filter(|s| !s.is_empty()) {
                        all_use_targets.push(target_id.to_owned());
                        if let Some(ref own_id) = elem_id {
                            id_nodes
                                .entry(own_id.clone())
                                .or_default()
                                .direct_uses
                                .push(target_id.to_owned());
                        } else if let Some(ref parent_id) = frame.nearest_ancestor_id {
                            id_nodes
                                .entry(parent_id.clone())
                                .or_default()
                                .direct_uses
                                .push(target_id.to_owned());
                        }
                        if !frame.inside_non_rendering {
                            root_use_targets.push(target_id.to_owned());
                        }
                    }
                }
            }

            (
                elem_id.or(frame.nearest_ancestor_id),
                frame.inside_non_rendering
                    || matches!(local_name, "defs" | "symbol")
                    || is_clip_path,
            )
        };

        // Push element children in reverse order so the stack visits them in document pre-order.
        let child_depth = frame.depth + 1;
        let mut child_opt = node.last_child();
        while let Some(child) = child_opt {
            if child.is_element() {
                stack.push(WalkFrame {
                    node: child,
                    depth: child_depth,
                    in_skipped_container: in_skipped,
                    inside_non_rendering: child_inside_non_rendering,
                    nearest_ancestor_id: child_ancestor_id.clone(),
                });
            }
            child_opt = child.prev_sibling();
        }
    }

    if saw_style_clip_path && clip_path_count > 0 {
        return Err(String::from(
            "SVG <style> must not contain url(...) / clip-path references when <clipPath> elements are present",
        ));
    }

    // Validate <use> DAG for cycles, unknown/disallowed targets, depth, and amplification.
    let mut memo: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut visiting: BTreeSet<String> = BTreeSet::new();
    for target in &all_use_targets {
        let (_, depth_below) =
            eval_use_node(target, &id_nodes, &disallowed_ids, &mut visiting, &mut memo)?;
        if depth_below.saturating_add(1) > MAX_USE_DEPTH {
            return Err(format!(
                "SVG <use> reference depth exceeds maximum ({MAX_USE_DEPTH})"
            ));
        }
    }
    let mut root_expanded = 0usize;
    for target in &root_use_targets {
        let (count, _) =
            eval_use_node(target, &id_nodes, &disallowed_ids, &mut visiting, &mut memo)?;
        root_expanded = root_expanded.saturating_add(count.max(1));
        if root_expanded > MAX_POLYLINES {
            return Err(format!(
                "SVG <use> expansion exceeds maximum instance budget ({MAX_POLYLINES})"
            ));
        }
    }

    Ok(validated)
}

fn xml_parsing_options<'a>() -> usvg::roxmltree::ParsingOptions<'a> {
    usvg::roxmltree::ParsingOptions {
        allow_dtd: false,
        nodes_limit: 65_536,
        ..Default::default()
    }
}

// ============================================================================
// Convex clip-path extraction & exact clipping (Sutherland-Hodgman / Cyrus-Beck)
// ============================================================================

/// Convex clip polygon in tree coordinates, canonically oriented so `polygon_signed_area2 > 0`
/// (interior points satisfy `cross2d(edge_a, edge_b, p) >= 0`).
#[derive(Debug, Clone)]
struct ConvexClipPoly {
    vertices: Vec<[f64; 2]>,
}

impl ConvexClipPoly {
    fn contains_point(&self, pt: [f64; 2]) -> bool {
        let n = self.vertices.len();
        for i in 0..n {
            let a = self.vertices[i];
            let b = self.vertices[(i + 1) % n];
            let edge_len = dist2d(a, b).max(1.0);
            if cross2d(a, b, pt) < -CLIP_EPS * edge_len {
                return false;
            }
        }
        true
    }
}

fn collect_clip_paths<'a>(
    group: &'a usvg::Group,
    ts: usvg::Transform,
    depth: usize,
    out: &mut Vec<(&'a usvg::Path, usvg::Transform)>,
) -> Result<(), String> {
    if depth > MAX_TREE_DEPTH {
        return Err(String::from("SVG clip-path nesting exceeds maximum depth"));
    }
    for child in group.children() {
        match child {
            usvg::Node::Path(path) => {
                if path.is_visible() {
                    out.push((path, ts));
                }
            }
            usvg::Node::Group(cg) => {
                if cg.clip_path().is_some() || cg.mask().is_some() {
                    return Err(String::from(
                        "SVG projection contains an unsupported nested clip-path",
                    ));
                }
                let child_ts = ts.pre_concat(cg.transform());
                collect_clip_paths(cg, child_ts, depth + 1, out)?;
            }
            usvg::Node::Text(_) | usvg::Node::Image(_) => {
                return Err(String::from(
                    "SVG projection contains an unsupported clip-path",
                ));
            }
        }
    }
    Ok(())
}

fn extract_convex_clip_polygon(
    clip: &usvg::ClipPath,
    group_abs_ts: usvg::Transform,
) -> Result<ConvexClipPoly, String> {
    if clip.clip_path().is_some() {
        return Err(String::from(
            "SVG projection contains an unsupported nested clip-path",
        ));
    }

    let base_ts = group_abs_ts
        .pre_concat(clip.transform())
        .pre_concat(clip.root().transform());
    let mut paths = Vec::new();
    collect_clip_paths(clip.root(), base_ts, 0, &mut paths)?;
    if paths.len() != 1 {
        return Err(String::from(
            "SVG projection contains an unsupported multi-shape or empty clip-path",
        ));
    }

    let (path, ts) = paths[0];
    let mut verts: Vec<[f64; 2]> = Vec::new();
    let mut subpath_count = 0usize;
    let mut closed = false;

    for seg in path.data().segments() {
        match seg {
            PathSegment::MoveTo(p) => {
                if subpath_count > 0 {
                    return Err(String::from(
                        "SVG projection contains an unsupported multi-subpath clip-path",
                    ));
                }
                subpath_count += 1;
                verts.push(apply_transform(ts, p)?);
            }
            PathSegment::LineTo(p) => {
                let pt = apply_transform(ts, p)?;
                if verts
                    .last()
                    .is_none_or(|&prev| dist2d(prev, pt) > DEDUP_EPS)
                {
                    verts.push(pt);
                }
            }
            PathSegment::Close => {
                closed = true;
            }
            PathSegment::QuadTo(_, _) | PathSegment::CubicTo(_, _, _) => {
                return Err(String::from(
                    "SVG projection contains an unsupported curved clip-path",
                ));
            }
        }
    }

    if verts.len() >= 2
        && verts
            .first()
            .zip(verts.last())
            .is_some_and(|(&a, &b)| dist2d(a, b) <= DEDUP_EPS)
    {
        verts.pop();
        closed = true;
    }
    if !closed || verts.len() < 3 {
        return Err(String::from(
            "SVG projection contains an unsupported open or degenerate clip-path",
        ));
    }

    // Simplify strictly collinear intermediate vertices along straight clip edges.
    let mut simplified: Vec<[f64; 2]> = Vec::with_capacity(verts.len());
    let n_raw = verts.len();
    for i in 0..n_raw {
        let prev = verts[(i + n_raw - 1) % n_raw];
        let curr = verts[i];
        let next = verts[(i + 1) % n_raw];
        let v1 = [curr[0] - prev[0], curr[1] - prev[1]];
        let v2 = [next[0] - curr[0], next[1] - curr[1]];
        let cross = v1[0] * v2[1] - v1[1] * v2[0];
        let dot = v1[0] * v2[0] + v1[1] * v2[1];
        let scale = v1[0].hypot(v1[1]) * v2[0].hypot(v2[1]);
        if scale > 0.0 && cross.abs() <= 1e-9 * scale && dot > 0.0 {
            continue;
        }
        simplified.push(curr);
    }
    if simplified.len() < 3 {
        return Err(String::from(
            "SVG projection contains a degenerate clip-path",
        ));
    }

    let area2 = polygon_signed_area2(&simplified);
    if !area2.is_finite() || area2.abs() <= 1e-9 {
        return Err(String::from(
            "SVG projection contains a zero-area clip-path",
        ));
    }
    if area2 < 0.0 {
        simplified.reverse();
    }

    // Verify convexity and simplicity: every vertex must lie on the inside half-plane of every edge.
    let n = simplified.len();
    for i in 0..n {
        let a = simplified[i];
        let b = simplified[(i + 1) % n];
        let edge_len = dist2d(a, b);
        if edge_len <= DEDUP_EPS {
            return Err(String::from(
                "SVG projection contains a degenerate clip-path edge",
            ));
        }
        for &pt in &simplified {
            if cross2d(a, b, pt) < -1e-6 * edge_len {
                return Err(String::from(
                    "SVG projection contains an unsupported non-convex clip-path",
                ));
            }
        }
    }

    Ok(ConvexClipPoly {
        vertices: simplified,
    })
}

fn dedup_polygon_vertices(pts: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for pt in pts {
        if out.last().is_none_or(|&prev| dist2d(prev, pt) > DEDUP_EPS) {
            out.push(pt);
        }
    }
    if out.len() >= 2
        && out
            .first()
            .zip(out.last())
            .is_some_and(|(&a, &b)| dist2d(a, b) <= DEDUP_EPS)
    {
        out.pop();
    }
    out
}

/// Exact Sutherland–Hodgman clipping of a closed polygon against a convex clip polygon.
fn clip_closed_polygon(mut subject: Vec<[f64; 2]>, clip: &ConvexClipPoly) -> Vec<[f64; 2]> {
    let n_clip = clip.vertices.len();
    for i in 0..n_clip {
        if subject.is_empty() {
            break;
        }
        let a = clip.vertices[i];
        let b = clip.vertices[(i + 1) % n_clip];
        let edge_len = dist2d(a, b).max(1.0);
        let tol = CLIP_EPS * edge_len;
        let mut next: Vec<[f64; 2]> = Vec::with_capacity(subject.len() + 2);
        let mut s = *subject.last().expect("non-empty subject");
        let mut d_s = cross2d(a, b, s);
        let mut in_s = d_s >= -tol;

        for &e in &subject {
            let d_e = cross2d(a, b, e);
            let in_e = d_e >= -tol;
            if in_s && in_e {
                next.push(e);
            } else if in_s && !in_e {
                let denom = d_s - d_e;
                if denom.abs() > 1e-15 {
                    let t = (d_s / denom).clamp(0.0, 1.0);
                    next.push(lerp2d(s, e, t));
                }
            } else if !in_s && in_e {
                let denom = d_s - d_e;
                if denom.abs() > 1e-15 {
                    let t = (d_s / denom).clamp(0.0, 1.0);
                    next.push(lerp2d(s, e, t));
                }
                next.push(e);
            }
            s = e;
            d_s = d_e;
            in_s = in_e;
        }
        subject = dedup_polygon_vertices(next);
    }
    subject
}

/// Exact Cyrus–Beck clipping of a line segment against a convex clip polygon.
fn clip_segment_cyrus_beck(
    p0: [f64; 2],
    p1: [f64; 2],
    clip: &ConvexClipPoly,
) -> Option<([f64; 2], [f64; 2])> {
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let n = clip.vertices.len();

    for i in 0..n {
        let a = clip.vertices[i];
        let b = clip.vertices[(i + 1) % n];
        let edge_len = dist2d(a, b).max(1.0);
        let tol = CLIP_EPS * edge_len;
        let f0 = cross2d(a, b, p0);
        let f1 = cross2d(a, b, p1);
        let df = f1 - f0;

        if df.abs() <= 1e-12 * edge_len {
            if f0 < -tol {
                return None;
            }
        } else {
            let t_hit = -f0 / df;
            if df > 0.0 {
                t0 = t0.max(t_hit);
            } else {
                t1 = t1.min(t_hit);
            }
            if t0 > t1 + 1e-12 {
                return None;
            }
        }
    }

    t0 = t0.clamp(0.0, 1.0);
    t1 = t1.clamp(0.0, 1.0);
    if t1 <= t0 + 1e-12 {
        return None;
    }
    let q0 = lerp2d(p0, p1, t0);
    let q1 = lerp2d(p0, p1, t1);
    if dist2d(q0, q1) <= DEDUP_EPS {
        return None;
    }
    Some((q0, q1))
}

fn clip_open_polyline_against_one(pts: &[[f64; 2]], clip: &ConvexClipPoly) -> Vec<Vec<[f64; 2]>> {
    let mut pieces: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut current: Vec<[f64; 2]> = Vec::new();

    for win in pts.windows(2) {
        if let Some((q0, q1)) = clip_segment_cyrus_beck(win[0], win[1], clip) {
            if current.last().is_some_and(|&prev| dist2d(prev, q0) <= 1e-6) {
                if dist2d(*current.last().expect("non-empty"), q1) > DEDUP_EPS {
                    current.push(q1);
                }
            } else {
                if current.len() >= 2 {
                    pieces.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
                current.push(q0);
                current.push(q1);
            }
        } else if current.len() >= 2 {
            pieces.push(std::mem::take(&mut current));
        } else {
            current.clear();
        }
    }

    if current.len() >= 2 {
        pieces.push(current);
    }
    pieces
}

// ============================================================================
// usvg path flattening
// ============================================================================

fn apply_transform(ts: usvg::Transform, pt: Point) -> Result<[f64; 2], String> {
    let x = f64::from(pt.x);
    let y = f64::from(pt.y);
    let mx = x * f64::from(ts.sx) + y * f64::from(ts.kx) + f64::from(ts.tx);
    let my = x * f64::from(ts.ky) + y * f64::from(ts.sy) + f64::from(ts.ty);
    if !mx.is_finite() || !my.is_finite() {
        return Err(String::from(
            "SVG path produced non-finite transformed coordinates",
        ));
    }
    Ok([mx, my])
}

fn push_point(
    active: &mut Vec<[f64; 2]>,
    pt: [f64; 2],
    committed_points: usize,
) -> Result<(), String> {
    if !pt[0].is_finite() || !pt[1].is_finite() {
        return Err(String::from("SVG path produced non-finite coordinates"));
    }
    if active
        .last()
        .is_none_or(|&prev| dist2d(prev, pt) > DEDUP_EPS)
    {
        if committed_points.saturating_add(active.len()) >= MAX_TOTAL_POINTS {
            return Err(format!(
                "SVG asset exceeds maximum point budget ({MAX_TOTAL_POINTS})"
            ));
        }
        active.push(pt);
    }
    Ok(())
}

fn flatten_quad(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    tol: f64,
    active: &mut Vec<[f64; 2]>,
    committed_points: usize,
) -> Result<(), String> {
    let ddx = p0[0] - 2.0 * p1[0] + p2[0];
    let ddy = p0[1] - 2.0 * p1[1] + p2[1];
    let dev = ddx.hypot(ddy);
    let steps = if dev <= DEDUP_EPS {
        1
    } else {
        let est = (dev / (8.0 * tol)).sqrt().ceil();
        (est as usize).clamp(MIN_CURVE_STEPS, MAX_CURVE_STEPS)
    };
    for i in 1..=steps {
        let t = (i as f64) / (steps as f64);
        let mt = 1.0 - t;
        let x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0];
        let y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1];
        push_point(active, [x, y], committed_points)?;
    }
    Ok(())
}

fn flatten_cubic(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    tol: f64,
    active: &mut Vec<[f64; 2]>,
    committed_points: usize,
) -> Result<(), String> {
    let d1 = (p0[0] - 2.0 * p1[0] + p2[0]).hypot(p0[1] - 2.0 * p1[1] + p2[1]);
    let d2 = (p1[0] - 2.0 * p2[0] + p3[0]).hypot(p1[1] - 2.0 * p2[1] + p3[1]);
    let dev = d1.max(d2);
    let steps = if dev <= DEDUP_EPS {
        1
    } else {
        let est = (0.75 * dev / tol).sqrt().ceil();
        (est as usize).clamp(MIN_CURVE_STEPS, MAX_CURVE_STEPS)
    };
    for i in 1..=steps {
        let t = (i as f64) / (steps as f64);
        let mt = 1.0 - t;
        let x = mt * mt * mt * p0[0]
            + 3.0 * mt * mt * t * p1[0]
            + 3.0 * mt * t * t * p2[0]
            + t * t * t * p3[0];
        let y = mt * mt * mt * p0[1]
            + 3.0 * mt * mt * t * p1[1]
            + 3.0 * mt * t * t * p2[1]
            + t * t * t * p3[1];
        push_point(active, [x, y], committed_points)?;
    }
    Ok(())
}

fn commit_polyline(
    points: Vec<[f64; 2]>,
    closed: bool,
    polylines: &mut Vec<FlattenedSvgPolyline>,
    total_points: &mut usize,
) -> Result<(), String> {
    if points.len() < 2 {
        return Ok(());
    }
    if polylines.len() >= MAX_POLYLINES {
        return Err(format!(
            "SVG asset exceeds maximum polyline budget ({MAX_POLYLINES})"
        ));
    }
    let next_total = total_points.saturating_add(points.len());
    if next_total > MAX_TOTAL_POINTS {
        return Err(format!(
            "SVG asset exceeds maximum point budget ({MAX_TOTAL_POINTS})"
        ));
    }
    *total_points = next_total;
    polylines.push(FlattenedSvgPolyline { points, closed });
    Ok(())
}

fn finalize_subpath(
    active: &mut Vec<[f64; 2]>,
    closed: bool,
    has_visible_fill: bool,
    clip_stack: &[ConvexClipPoly],
    polylines: &mut Vec<FlattenedSvgPolyline>,
    total_points: &mut usize,
) -> Result<(), String> {
    let mut points = std::mem::take(active);
    if closed
        && points.len() >= 2
        && points
            .first()
            .zip(points.last())
            .is_some_and(|(&a, &b)| dist2d(a, b) <= DEDUP_EPS)
    {
        points.pop();
    }
    if points.len() < 2 {
        return Ok(());
    }

    if clip_stack.is_empty() {
        return commit_polyline(points, closed, polylines, total_points);
    }

    if closed && has_visible_fill {
        let mut poly = points;
        for clip in clip_stack {
            poly = clip_closed_polygon(poly, clip);
            if poly.len() < 3 {
                return Ok(());
            }
        }
        if poly.len() >= 3 && polygon_signed_area2(&poly).abs() > 1e-9 {
            commit_polyline(poly, true, polylines, total_points)?;
        }
        return Ok(());
    }

    if closed {
        // Stroke-only closed subpath: if every vertex lies inside all active convex clips,
        // keep the closed loop intact; otherwise clip its boundary segments via Cyrus-Beck.
        let all_inside = points
            .iter()
            .all(|&pt| clip_stack.iter().all(|clip| clip.contains_point(pt)));
        if all_inside {
            return commit_polyline(points, true, polylines, total_points);
        }
        let first = points[0];
        points.push(first);
    }

    let mut pieces = vec![points];
    for clip in clip_stack {
        let mut next_pieces = Vec::new();
        for piece in &pieces {
            next_pieces.extend(clip_open_polyline_against_one(piece, clip));
        }
        pieces = next_pieces;
        if pieces.is_empty() {
            return Ok(());
        }
    }
    for piece in pieces {
        commit_polyline(piece, false, polylines, total_points)?;
    }
    Ok(())
}

fn collect_path_polylines(
    path: &usvg::Path,
    ts: usvg::Transform,
    curve_tol: f64,
    clip_stack: &[ConvexClipPoly],
    polylines: &mut Vec<FlattenedSvgPolyline>,
    total_points: &mut usize,
) -> Result<(), String> {
    let has_visible_fill = path.fill().is_some_and(|f| f.opacity().get() > 0.0);
    let has_visible_stroke = path.stroke().is_some_and(|s| s.opacity().get() > 0.0);
    if !path.is_visible() || (!has_visible_fill && !has_visible_stroke) {
        return Ok(());
    }

    let mut active: Vec<[f64; 2]> = Vec::new();
    let mut current = [0.0_f64, 0.0_f64];
    let mut subpath_start = [0.0_f64, 0.0_f64];
    let mut has_current = false;

    for seg in path.data().segments() {
        match seg {
            PathSegment::MoveTo(p) => {
                finalize_subpath(
                    &mut active,
                    false,
                    has_visible_fill,
                    clip_stack,
                    polylines,
                    total_points,
                )?;
                let pt = apply_transform(ts, p)?;
                push_point(&mut active, pt, *total_points)?;
                current = pt;
                subpath_start = pt;
                has_current = true;
            }
            PathSegment::LineTo(p) => {
                let pt = apply_transform(ts, p)?;
                if !has_current {
                    push_point(&mut active, pt, *total_points)?;
                    subpath_start = pt;
                    has_current = true;
                } else {
                    if active.is_empty() {
                        push_point(&mut active, current, *total_points)?;
                    }
                    push_point(&mut active, pt, *total_points)?;
                }
                current = pt;
            }
            PathSegment::QuadTo(p1, p2) => {
                let c1 = apply_transform(ts, p1)?;
                let end = apply_transform(ts, p2)?;
                if !has_current {
                    push_point(&mut active, end, *total_points)?;
                    subpath_start = end;
                    has_current = true;
                } else {
                    if active.is_empty() {
                        push_point(&mut active, current, *total_points)?;
                    }
                    flatten_quad(current, c1, end, curve_tol, &mut active, *total_points)?;
                }
                current = end;
            }
            PathSegment::CubicTo(p1, p2, p3) => {
                let c1 = apply_transform(ts, p1)?;
                let c2 = apply_transform(ts, p2)?;
                let end = apply_transform(ts, p3)?;
                if !has_current {
                    push_point(&mut active, end, *total_points)?;
                    subpath_start = end;
                    has_current = true;
                } else {
                    if active.is_empty() {
                        push_point(&mut active, current, *total_points)?;
                    }
                    flatten_cubic(current, c1, c2, end, curve_tol, &mut active, *total_points)?;
                }
                current = end;
            }
            PathSegment::Close => {
                finalize_subpath(
                    &mut active,
                    true,
                    has_visible_fill,
                    clip_stack,
                    polylines,
                    total_points,
                )?;
                current = subpath_start;
            }
        }
    }

    finalize_subpath(
        &mut active,
        false,
        has_visible_fill,
        clip_stack,
        polylines,
        total_points,
    )?;
    Ok(())
}

fn collect_group_polylines(
    group: &usvg::Group,
    parent_ts: usvg::Transform,
    depth: usize,
    curve_tol: f64,
    clip_stack: &mut Vec<ConvexClipPoly>,
    polylines: &mut Vec<FlattenedSvgPolyline>,
    total_points: &mut usize,
) -> Result<(), String> {
    if depth > MAX_TREE_DEPTH {
        return Err(format!(
            "SVG group nesting exceeds maximum depth ({MAX_TREE_DEPTH})"
        ));
    }
    if group.opacity().get() == 0.0 {
        return Ok(());
    }
    if group.mask().is_some() {
        return Err(String::from(
            "SVG projection contains an unsupported <mask> element",
        ));
    }

    // Compose local group transforms once from root instead of reading cached
    // `abs_transform()`, which double-applies explicit `<use transform=...>` in usvg 0.47.
    let group_ts = parent_ts.pre_concat(group.transform());

    let pushed_clip = if let Some(clip) = group.clip_path() {
        let poly = extract_convex_clip_polygon(clip, group_ts)?;
        clip_stack.push(poly);
        true
    } else {
        false
    };

    let result = (|| -> Result<(), String> {
        for node in group.children() {
            match node {
                usvg::Node::Group(child_group) => {
                    collect_group_polylines(
                        child_group,
                        group_ts,
                        depth + 1,
                        curve_tol,
                        clip_stack,
                        polylines,
                        total_points,
                    )?;
                }
                usvg::Node::Path(path) => {
                    collect_path_polylines(
                        path,
                        group_ts,
                        curve_tol,
                        clip_stack,
                        polylines,
                        total_points,
                    )?;
                }
                usvg::Node::Image(_) | usvg::Node::Text(_) => {
                    // External/data-URI images are blocked by `ImageHrefResolver`; text is skipped
                    // (empty sandboxed `fontdb`, projection geometry is vector paths only).
                }
            }
        }
        Ok(())
    })();

    if pushed_clip {
        clip_stack.pop();
    }
    result
}

/// Parses an SVG byte slice in a sandboxed `usvg` context and flattens all visible vector paths
/// into deterministic numeric polylines in `[0..view_width] × [0..view_height]` canvas coordinates.
///
/// Security & determinism invariants:
/// - Rejects empty, oversized (`> 4 MiB`), invalid UTF-8, DTD/`<!DOCTYPE`/`<!ENTITY`,
///   malformed XML/path/shape operands, invalid or missing root viewport dimensions,
///   `<use>` amplification bombs/cycles, `<marker>`, `<filter>`, `<feImage>`, `<pattern>`,
///   `<mask>`, unsupported `clip-path`, and empty projections.
/// - Applies exact convex `clip-path` clipping in transformed tree coordinates.
/// - Loads zero system fonts (`fontdb` is empty), reads zero filesystem/network paths
///   (`resources_dir: None`), and blocks `<image>` string and data-URI resolution.
/// - Caps flattened geometry at `4,096` polylines and `32,768` total vertices.
pub fn flatten_svg_projection(bytes: &[u8]) -> Result<FlattenedSvgProjection, String> {
    if bytes.is_empty() {
        return Err(String::from("SVG asset is empty"));
    }
    if bytes.len() > MAX_SVG_BYTES {
        return Err(format!(
            "SVG asset exceeds maximum allowed size ({MAX_SVG_BYTES} bytes)"
        ));
    }
    let src =
        std::str::from_utf8(bytes).map_err(|e| format!("SVG asset is not valid UTF-8: {e}"))?;
    let trimmed = src.trim_start_matches('\u{FEFF}');
    if contains_ascii_case_insensitive(trimmed.as_bytes(), b"<!doctype")
        || contains_ascii_case_insensitive(trimmed.as_bytes(), b"<!entity")
    {
        return Err(String::from(
            "SVG asset must not contain DOCTYPE or ENTITY declarations",
        ));
    }

    let doc = usvg::roxmltree::Document::parse_with_options(trimmed, xml_parsing_options())
        .map_err(|err| format!("failed to parse SVG XML: {err}"))?;
    let validated = validate_svg_document(&doc)?;

    let mut opt = usvg::Options {
        resources_dir: None,
        fontdb: Arc::new(usvg::fontdb::Database::new()),
        image_href_resolver: usvg::ImageHrefResolver {
            resolve_data: Box::new(|_, _, _| None),
            resolve_string: Box::new(|_, _| None),
        },
        ..usvg::Options::default()
    };
    if let Some([w_mm, h_mm]) = validated.physical_size_mm {
        let w_px = (w_mm / MM_PER_CSS_PX) as f32;
        let h_px = (h_mm / MM_PER_CSS_PX) as f32;
        if let Some(sz) = usvg::Size::from_wh(w_px, h_px) {
            opt.default_size = sz;
        }
    }

    let tree = if let Some((insert_pos, snippet)) = &validated.root_axis_patch {
        let mut patched = String::with_capacity(trimmed.len() + snippet.len());
        patched.push_str(&trimmed[..*insert_pos]);
        patched.push_str(snippet);
        patched.push_str(&trimmed[*insert_pos..]);
        let patched_doc =
            usvg::roxmltree::Document::parse_with_options(&patched, xml_parsing_options())
                .map_err(|err| format!("failed to parse SVG XML: {err}"))?;
        usvg::Tree::from_xmltree(&patched_doc, &opt)
    } else {
        usvg::Tree::from_xmltree(&doc, &opt)
    }
    .map_err(|e| format!("failed to parse SVG: {e}"))?;

    let size = tree.size();
    let view_width = f64::from(size.width());
    let view_height = f64::from(size.height());
    if !view_width.is_finite()
        || !view_height.is_finite()
        || view_width <= 0.0
        || view_height <= 0.0
    {
        return Err(format!(
            "SVG has invalid or non-positive viewport dimensions ({view_width}x{view_height})"
        ));
    }

    let curve_tol = (view_width.max(view_height) * 1e-3).clamp(1e-4, 0.25);
    let mut polylines = Vec::new();
    let mut total_points = 0usize;
    let mut clip_stack = Vec::new();
    collect_group_polylines(
        tree.root(),
        usvg::Transform::identity(),
        0,
        curve_tol,
        &mut clip_stack,
        &mut polylines,
        &mut total_points,
    )?;

    if polylines.is_empty() {
        return Err(String::from(
            "SVG projection contains no visible vector geometry",
        ));
    }

    Ok(FlattenedSvgProjection {
        view_width,
        view_height,
        physical_size_mm: validated.physical_size_mm,
        polylines,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    fn bounds_of(pts: &[[f64; 2]]) -> [f64; 4] {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &[x, y] in pts {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        [min_x, min_y, max_x, max_y]
    }

    #[test]
    fn flattens_basic_shapes_and_curves_including_arc() {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 80" width="120" height="80">
  <rect x="2" y="4" width="20" height="10" fill="none" stroke="#000"/>
  <circle cx="50" cy="40" r="10" fill="none" stroke="#000"/>
  <line x1="0" y1="70" x2="100" y2="70" stroke="#000"/>
  <polygon points="80,10 100,10 90,30" fill="none" stroke="#000"/>
  <path d="M 10 50 Q 20 35 30 50 C 40 65 50 35 60 50 A 10 10 0 0 1 80 50" fill="none" stroke="#000"/>
</svg>"##;

        let out = flatten_svg_projection(svg).expect("valid shapes flatten");
        assert!(approx_eq(out.view_width, 120.0, 1e-6));
        assert!(approx_eq(out.view_height, 80.0, 1e-6));
        assert_eq!(out.physical_size_mm, None);
        assert_eq!(out.polylines.len(), 5);

        // Rect: closed 4-vertex polygon [2..22] x [4..14].
        assert!(out.polylines[0].closed);
        assert_eq!(out.polylines[0].points.len(), 4);
        let rb = bounds_of(&out.polylines[0].points);
        assert!(approx_eq(rb[0], 2.0, 1e-4) && approx_eq(rb[2], 22.0, 1e-4));
        assert!(approx_eq(rb[1], 4.0, 1e-4) && approx_eq(rb[3], 14.0, 1e-4));

        // Circle: closed, smooth, centered at (50, 40) with r=10.
        assert!(out.polylines[1].closed);
        assert!(out.polylines[1].points.len() >= 16);
        for &[x, y] in &out.polylines[1].points {
            let r = (x - 50.0).hypot(y - 40.0);
            assert!(approx_eq(r, 10.0, 0.2), "circle point radius drift: {r}");
        }

        // Line: open 2-point segment.
        assert!(!out.polylines[2].closed);
        assert_eq!(out.polylines[2].points.len(), 2);
        assert!(approx_eq(out.polylines[2].points[0][0], 0.0, 1e-4));
        assert!(approx_eq(out.polylines[2].points[1][0], 100.0, 1e-4));

        // Polygon: closed 3-vertex triangle.
        assert!(out.polylines[3].closed);
        assert_eq!(out.polylines[3].points.len(), 3);

        // Path with Q, C, and A: open, starts at (10, 50), ends at (80, 50), smoothly subdivided.
        assert!(!out.polylines[4].closed);
        assert!(out.polylines[4].points.len() >= 12);
        let first = out.polylines[4].points.first().expect("path start");
        let last = out.polylines[4].points.last().expect("path end");
        assert!(approx_eq(first[0], 10.0, 1e-4) && approx_eq(first[1], 50.0, 1e-4));
        assert!(approx_eq(last[0], 80.0, 1e-4) && approx_eq(last[1], 50.0, 1e-4));
    }

    #[test]
    fn resolves_nested_group_transforms() {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <g transform="translate(30, 40)">
    <g transform="rotate(90)">
      <g transform="scale(2)">
        <line x1="0" y1="0" x2="10" y2="0" stroke="#000"/>
      </g>
    </g>
  </g>
</svg>"##;
        let out = flatten_svg_projection(svg).expect("nested transforms flatten");
        assert_eq!(out.polylines.len(), 1);
        let pts = &out.polylines[0].points;
        assert_eq!(pts.len(), 2);
        assert!(approx_eq(pts[0][0], 30.0, 1e-4) && approx_eq(pts[0][1], 40.0, 1e-4));
        assert!(approx_eq(pts[1][0], 30.0, 1e-4) && approx_eq(pts[1][1], 60.0, 1e-4));
    }

    #[test]
    fn expands_use_referencing_defs_geometry() {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50">
  <defs>
    <rect id="pad" x="0" y="0" width="10" height="6" fill="none" stroke="#000"/>
  </defs>
  <use href="#pad" x="15" y="10"/>
  <use href="#pad" x="55" y="25"/>
</svg>"##;
        let out = flatten_svg_projection(svg).expect("<use> flattens");
        assert_eq!(out.polylines.len(), 2);
        let b0 = bounds_of(&out.polylines[0].points);
        let b1 = bounds_of(&out.polylines[1].points);
        assert!(approx_eq(b0[0], 15.0, 1e-4) && approx_eq(b0[1], 10.0, 1e-4));
        assert!(approx_eq(b0[2], 25.0, 1e-4) && approx_eq(b0[3], 16.0, 1e-4));
        assert!(approx_eq(b1[0], 55.0, 1e-4) && approx_eq(b1[1], 25.0, 1e-4));
        assert!(approx_eq(b1[2], 65.0, 1e-4) && approx_eq(b1[3], 31.0, 1e-4));
    }

    #[test]
    fn normalizes_nonzero_viewbox_origin() {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="10 20 100 50">
  <rect x="10" y="20" width="100" height="50" fill="none" stroke="#000"/>
  <line x1="25" y1="35" x2="85" y2="55" stroke="#000"/>
</svg>"##;
        let out = flatten_svg_projection(svg).expect("non-zero viewBox flattens");
        assert!(approx_eq(out.view_width, 100.0, 1e-5));
        assert!(approx_eq(out.view_height, 50.0, 1e-5));
        assert_eq!(out.polylines.len(), 2);

        let rb = bounds_of(&out.polylines[0].points);
        assert!(approx_eq(rb[0], 0.0, 1e-4) && approx_eq(rb[1], 0.0, 1e-4));
        assert!(approx_eq(rb[2], 100.0, 1e-4) && approx_eq(rb[3], 50.0, 1e-4));

        let line = &out.polylines[1].points;
        assert!(approx_eq(line[0][0], 15.0, 1e-4) && approx_eq(line[0][1], 15.0, 1e-4));
        assert!(approx_eq(line[1][0], 75.0, 1e-4) && approx_eq(line[1][1], 35.0, 1e-4));
    }

    #[test]
    fn skips_hidden_and_zero_opacity_elements() {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <rect x="1" y="1" width="10" height="10" display="none" stroke="#000"/>
  <rect x="2" y="2" width="10" height="10" visibility="hidden" stroke="#000"/>
  <g opacity="0">
    <rect x="3" y="3" width="10" height="10" stroke="#000"/>
  </g>
  <rect x="4" y="4" width="10" height="10" opacity="0" stroke="#000"/>
  <rect x="5" y="5" width="10" height="10" fill="none" stroke="none"/>
  <rect x="20" y="20" width="30" height="15" fill="none" stroke="#000"/>
</svg>"##;
        let out = flatten_svg_projection(svg).expect("hidden filtering succeeds");
        assert_eq!(
            out.polylines.len(),
            1,
            "only the single visible rect should remain"
        );
        let rb = bounds_of(&out.polylines[0].points);
        assert!(approx_eq(rb[0], 20.0, 1e-4) && approx_eq(rb[1], 20.0, 1e-4));
        assert!(approx_eq(rb[2], 50.0, 1e-4) && approx_eq(rb[3], 35.0, 1e-4));
    }

    #[test]
    fn ignores_script_foreign_object_and_external_or_data_images() {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 80 40">
  <script>alert("xss")</script>
  <foreignObject x="0" y="0" width="40" height="40"><div xmlns="http://www.w3.org/1999/xhtml">html</div></foreignObject>
  <image xlink:href="/etc/passwd" x="0" y="0" width="20" height="20"/>
  <image href="data:image/svg+xml;base64,PHN2ZyB2aWV3Qm94PSIwIDAgMTAgMTAiPjxyZWN0IHdpZHRoPSIxMCIgaGVpZ2h0PSIxMCIvPjwvc3ZnPg==" x="0" y="0" width="20" height="20"/>
  <line x1="5" y1="5" x2="75" y2="35" stroke="#000"/>
</svg>"##;
        let out = flatten_svg_projection(svg).expect("sanitized SVG flattens cleanly");
        assert_eq!(out.polylines.len(), 1);
        assert_eq!(out.polylines[0].points.len(), 2);
        assert!(approx_eq(out.polylines[0].points[0][0], 5.0, 1e-4));
        assert!(approx_eq(out.polylines[0].points[1][0], 75.0, 1e-4));
    }

    #[test]
    fn rejects_malformed_xxe_empty_utf8_oversized_and_geometry_bombs() {
        // Empty input.
        assert!(flatten_svg_projection(b"").is_err());

        // Invalid UTF-8.
        assert!(flatten_svg_projection(&[0xFF, 0xFE, 0x00]).is_err());

        // Oversized (> 4 MiB).
        let huge = vec![b' '; MAX_SVG_BYTES + 1];
        assert!(flatten_svg_projection(&huge).is_err());

        // Malformed XML & non-SVG root.
        assert!(flatten_svg_projection(b"<svg><rect></svg>").is_err());
        assert!(flatten_svg_projection(b"<html><body/></html>").is_err());

        // DOCTYPE / ENTITY XXE payloads (both uppercase and lowercase).
        assert!(
            flatten_svg_projection(
                b"<!DOCTYPE svg [<!ENTITY x \"boom\">]><svg viewBox=\"0 0 10 10\"/>"
            )
            .is_err()
        );
        assert!(flatten_svg_projection(b"<!doctype svg><svg viewBox=\"0 0 10 10\"/>").is_err());
        assert!(
            flatten_svg_projection(b"<!entity x \"boom\"><svg viewBox=\"0 0 10 10\"/>").is_err()
        );

        // Polyline budget bomb (> MAX_POLYLINES = 4,096).
        let mut poly_bomb =
            String::from("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\">");
        for _ in 0..=MAX_POLYLINES {
            poly_bomb.push_str("<line x1=\"0\" y1=\"0\" x2=\"10\" y2=\"10\" stroke=\"#000\"/>");
        }
        poly_bomb.push_str("</svg>");
        let poly_err = flatten_svg_projection(poly_bomb.as_bytes())
            .expect_err("polyline bomb must be rejected");
        assert!(
            poly_err.contains("polyline budget"),
            "unexpected error: {poly_err}"
        );

        // Point budget bomb (> MAX_TOTAL_POINTS = 32,768 in a single path).
        let mut pt_bomb = String::from(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><path stroke=\"#000\" fill=\"none\" d=\"M 0 0",
        );
        for i in 1..=(MAX_TOTAL_POINTS + 10) {
            use std::fmt::Write as _;
            let _ = write!(pt_bomb, " L {} {}", i % 100, (i / 100) % 100);
        }
        pt_bomb.push_str("\"/></svg>");
        let pt_err =
            flatten_svg_projection(pt_bomb.as_bytes()).expect_err("point bomb must be rejected");
        assert!(
            pt_err.contains("point budget"),
            "unexpected error: {pt_err}"
        );
    }

    #[test]
    fn rejects_malformed_path_nan_first_tail_and_valid_sibling() {
        // Invalid first segment.
        let bad_first = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <path d="M0 0 Lnan 1" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(bad_first).is_err());

        // Valid prefix followed by malformed tail segment.
        let bad_tail = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <path d="M0 0L10 10 Lnan 1" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(bad_tail).is_err());

        // Valid sibling path alongside malformed path must still reject.
        let bad_with_sibling = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <path d="M0 0 L40 20" stroke="black"/>
  <path d="M0 0 L10 10 Linf 5" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(bad_with_sibling).is_err());

        // Leading non-M command and incomplete tuple.
        let bad_leading = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <path d="L10 10" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(bad_leading).is_err());

        let bad_shape_nan = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <line x1="0" y1="0" x2="nan" y2="10" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(bad_shape_nan).is_err());
    }

    #[test]
    fn rejects_empty_and_text_only_svgs() {
        let empty = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40"></svg>"##;
        let err = flatten_svg_projection(empty).expect_err("empty SVG must fail");
        assert!(err.contains("no visible vector geometry"), "got: {err}");

        let text_only = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <text x="10" y="20">Hello</text>
</svg>"##;
        let err2 = flatten_svg_projection(text_only).expect_err("text-only SVG must fail");
        assert!(err2.contains("no visible vector geometry"), "got: {err2}");

        let all_hidden = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <rect x="5" y="5" width="20" height="10" display="none" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(all_hidden).is_err());
    }

    #[test]
    fn rejects_invalid_or_missing_root_viewport_dimensions() {
        let zero_vb = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 0 0">
  <line x1="0" y1="0" x2="10" y2="10" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(zero_vb).is_err());

        let neg_vb = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 -80 40">
  <line x1="0" y1="0" x2="10" y2="10" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(neg_vb).is_err());

        let missing_all = br##"<svg xmlns="http://www.w3.org/2000/svg">
  <line x1="0" y1="0" x2="10" y2="10" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(missing_all).is_err());

        let pct_only = br##"<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="100%">
  <line x1="0" y1="0" x2="10" y2="10" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(pct_only).is_err());
    }

    #[test]
    fn rejects_use_billion_laughs_bomb_fast() {
        let bomb = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <defs>
    <g id="a"><rect x="0" y="0" width="1" height="1" stroke="#000"/></g>
    <g id="b"><use href="#a"/><use href="#a"/><use href="#a"/><use href="#a"/><use href="#a"/><use href="#a"/><use href="#a"/><use href="#a"/><use href="#a"/><use href="#a"/></g>
    <g id="c"><use href="#b"/><use href="#b"/><use href="#b"/><use href="#b"/><use href="#b"/><use href="#b"/><use href="#b"/><use href="#b"/><use href="#b"/><use href="#b"/></g>
    <g id="d"><use href="#c"/><use href="#c"/><use href="#c"/><use href="#c"/><use href="#c"/><use href="#c"/><use href="#c"/><use href="#c"/><use href="#c"/><use href="#c"/></g>
    <g id="e"><use href="#d"/><use href="#d"/><use href="#d"/><use href="#d"/><use href="#d"/><use href="#d"/><use href="#d"/><use href="#d"/><use href="#d"/><use href="#d"/></g>
    <g id="f"><use href="#e"/><use href="#e"/><use href="#e"/><use href="#e"/><use href="#e"/><use href="#e"/><use href="#e"/><use href="#e"/><use href="#e"/><use href="#e"/></g>
  </defs>
  <use href="#f"/>
</svg>"##;
        let t0 = std::time::Instant::now();
        let err = flatten_svg_projection(bomb.as_bytes()).expect_err("10^5 use bomb must fail");
        let elapsed = t0.elapsed();
        assert!(
            err.contains("instance budget") || err.contains("<use>"),
            "unexpected error: {err}"
        );
        assert!(
            elapsed.as_millis() < 50,
            "use bomb rejection took too long: {elapsed:?}"
        );

        // Cyclic <use> reference.
        let cycle = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <defs>
    <g id="x"><use href="#y"/></g>
    <g id="y"><use href="#x"/></g>
  </defs>
  <use href="#x"/>
</svg>"##;
        assert!(flatten_svg_projection(cycle).is_err());
    }

    #[test]
    fn applies_exact_convex_clip_path_and_rejects_mask_and_non_convex_clip() {
        // Exact m3-critic C16 repro: 80x40 viewport, M0 20H80 clipped to rect(20,0,30,40) -> [20,20]..[50,20].
        let c16 = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs><clipPath id="c"><rect x="20" y="0" width="30" height="40"/></clipPath></defs>
  <g clip-path="url(#c)"><path d="M0 20H80" stroke="black"/></g>
</svg>"##;
        let out = flatten_svg_projection(c16).expect("convex rect clip succeeds");
        assert_eq!(out.polylines.len(), 1);
        assert!(!out.polylines[0].closed);
        assert_eq!(out.polylines[0].points.len(), 2);
        assert!(approx_eq(out.polylines[0].points[0][0], 20.0, 1e-4));
        assert!(approx_eq(out.polylines[0].points[0][1], 20.0, 1e-4));
        assert!(approx_eq(out.polylines[0].points[1][0], 50.0, 1e-4));
        assert!(approx_eq(out.polylines[0].points[1][1], 20.0, 1e-4));

        // Translated <g transform="translate(10,5)" clip-path="url(#c)"> + unclipped sibling.
        // In local <g> coords: M0 20H80 clipped by x=[20,50] -> [20,20]..[50,20];
        // translated by (10,5) -> [30,25]..[60,25].
        let translated = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 60">
  <defs><clipPath id="c"><rect x="20" y="0" width="30" height="40"/></clipPath></defs>
  <g transform="translate(10, 5)" clip-path="url(#c)">
    <path d="M0 20H80" stroke="black"/>
  </g>
  <line x1="0" y1="50" x2="100" y2="50" stroke="black"/>
</svg>"##;
        let out_t = flatten_svg_projection(translated).expect("translated clip succeeds");
        assert_eq!(out_t.polylines.len(), 2);
        assert!(approx_eq(out_t.polylines[0].points[0][0], 30.0, 1e-4));
        assert!(approx_eq(out_t.polylines[0].points[0][1], 25.0, 1e-4));
        assert!(approx_eq(out_t.polylines[0].points[1][0], 60.0, 1e-4));
        assert!(approx_eq(out_t.polylines[0].points[1][1], 25.0, 1e-4));
        // Unclipped sibling stays full width [0,50]..[100,50].
        assert!(approx_eq(out_t.polylines[1].points[0][0], 0.0, 1e-4));
        assert!(approx_eq(out_t.polylines[1].points[1][0], 100.0, 1e-4));

        // Closed filled rect clipped to smaller rect -> closed clipped rect [10..20]x[10..20].
        let closed_clip = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <defs><clipPath id="c"><rect x="10" y="10" width="10" height="10"/></clipPath></defs>
  <g clip-path="url(#c)"><rect x="0" y="0" width="100" height="100" fill="black"/></g>
</svg>"##;
        let out_c = flatten_svg_projection(closed_clip).expect("closed rect clip succeeds");
        assert_eq!(out_c.polylines.len(), 1);
        assert!(out_c.polylines[0].closed);
        let cb = bounds_of(&out_c.polylines[0].points);
        assert!(approx_eq(cb[0], 10.0, 1e-4) && approx_eq(cb[1], 10.0, 1e-4));
        assert!(approx_eq(cb[2], 20.0, 1e-4) && approx_eq(cb[3], 20.0, 1e-4));

        // <mask> fails closed.
        let masked = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs><mask id="m"><rect x="0" y="0" width="40" height="40" fill="white"/></mask></defs>
  <g mask="url(#m)"><line x1="0" y1="20" x2="80" y2="20" stroke="black"/></g>
</svg>"##;
        let mask_err = flatten_svg_projection(masked).expect_err("<mask> must fail closed");
        assert!(mask_err.contains("mask"), "unexpected error: {mask_err}");

        // Non-convex (L-shaped) <clipPath> fails closed.
        let non_convex = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs><clipPath id="nc"><polygon points="0,0 40,0 40,10 10,10 10,40 0,40"/></clipPath></defs>
  <g clip-path="url(#nc)"><line x1="0" y1="20" x2="80" y2="20" stroke="black"/></g>
</svg>"##;
        let nc_err =
            flatten_svg_projection(non_convex).expect_err("non-convex clipPath must fail closed");
        assert!(nc_err.contains("clip-path"), "unexpected error: {nc_err}");

        // Nested <svg> viewport clips child geometry to its rect.
        let nested_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 60">
  <svg x="10" y="10" width="30" height="20">
    <line x1="-20" y1="10" x2="60" y2="10" stroke="black"/>
  </svg>
</svg>"##;
        let out_nested = flatten_svg_projection(nested_svg).expect("nested <svg> viewport clips");
        assert_eq!(out_nested.polylines.len(), 1);
        assert!(approx_eq(out_nested.polylines[0].points[0][0], 10.0, 1e-4));
        assert!(approx_eq(out_nested.polylines[0].points[0][1], 20.0, 1e-4));
        assert!(approx_eq(out_nested.polylines[0].points[1][0], 40.0, 1e-4));
        assert!(approx_eq(out_nested.polylines[0].points[1][1], 20.0, 1e-4));
    }

    #[test]
    fn extracts_explicit_physical_size_mm_when_both_axes_use_physical_units() {
        let mm_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="20mm" height="10mm" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
</svg>"##;
        let out = flatten_svg_projection(mm_svg).expect("physical mm SVG flattens");
        let phys = out
            .physical_size_mm
            .expect("physical_size_mm must be present");
        assert!(approx_eq(phys[0], 20.0, 1e-9));
        assert!(approx_eq(phys[1], 10.0, 1e-9));

        let in_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="2in" height="1in" viewBox="0 0 2 1">
  <path d="M0 0.5H2" stroke="black"/>
</svg>"##;
        let out_in = flatten_svg_projection(in_svg).expect("physical in SVG flattens");
        let phys_in = out_in
            .physical_size_mm
            .expect("physical_size_mm for inches");
        assert!(approx_eq(phys_in[0], 50.8, 1e-9));
        assert!(approx_eq(phys_in[1], 25.4, 1e-9));

        let px_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="20px" height="10px" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
</svg>"##;
        assert_eq!(
            flatten_svg_projection(px_svg)
                .expect("px SVG")
                .physical_size_mm,
            None
        );

        let mixed_wh_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="20mm" height="37.7952756px" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
</svg>"##;
        let phys_wh = flatten_svg_projection(mixed_wh_svg)
            .expect("mixed mm+px SVG")
            .physical_size_mm
            .expect("mixed mm+px physical_size_mm");
        assert!(approx_eq(phys_wh[0], 20.0, 1e-6));
        assert!(approx_eq(phys_wh[1], 10.0, 1e-5));

        let mixed_hw_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="75.590551px" height="10mm" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
</svg>"##;
        let phys_hw = flatten_svg_projection(mixed_hw_svg)
            .expect("mixed px+mm SVG")
            .physical_size_mm
            .expect("mixed px+mm physical_size_mm");
        assert!(approx_eq(phys_hw[0], 20.0, 1e-5));
        assert!(approx_eq(phys_hw[1], 10.0, 1e-6));

        let mixed_unitless_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="20mm" height="37.7952756" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
</svg>"##;
        let phys_unitless = flatten_svg_projection(mixed_unitless_svg)
            .expect("mixed mm+unitless SVG")
            .physical_size_mm
            .expect("mixed mm+unitless physical_size_mm");
        assert!(approx_eq(phys_unitless[0], 20.0, 1e-6));
        assert!(approx_eq(phys_unitless[1], 10.0, 1e-5));

        // Single physical axis + viewBox derives missing axis from viewBox aspect ratio
        // with zero letterboxing in flattened geometry.
        let single_w_vb =
            br##"<svg xmlns="http://www.w3.org/2000/svg" width="20mm" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
  <path d="M10 0V10" stroke="black"/>
</svg>"##;
        let out_sw = flatten_svg_projection(single_w_vb).expect("single physical width + viewBox");
        let phys_sw = out_sw
            .physical_size_mm
            .expect("single physical width physical_size_mm");
        assert!(approx_eq(phys_sw[0], 20.0, 1e-6));
        assert!(approx_eq(phys_sw[1], 10.0, 1e-6));
        assert!(approx_eq(out_sw.view_width / out_sw.view_height, 2.0, 1e-5));
        assert_eq!(out_sw.polylines.len(), 2);
        let sw_h = &out_sw.polylines[0].points;
        assert!(approx_eq(sw_h[0][0], 0.0, 1e-4));
        assert!(approx_eq(sw_h[1][0], out_sw.view_width, 1e-4));
        assert!(approx_eq(sw_h[0][1], out_sw.view_height * 0.5, 1e-4));
        let sw_v = &out_sw.polylines[1].points;
        assert!(approx_eq(sw_v[0][0], out_sw.view_width * 0.5, 1e-4));
        assert!(approx_eq(sw_v[0][1], 0.0, 1e-4));
        assert!(approx_eq(sw_v[1][1], out_sw.view_height, 1e-4));

        let single_h_vb =
            br##"<svg xmlns="http://www.w3.org/2000/svg" height="10mm" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
  <path d="M10 0V10" stroke="black"/>
</svg>"##;
        let out_sh = flatten_svg_projection(single_h_vb).expect("single physical height + viewBox");
        let phys_sh = out_sh
            .physical_size_mm
            .expect("single physical height physical_size_mm");
        assert!(approx_eq(phys_sh[0], 20.0, 1e-6));
        assert!(approx_eq(phys_sh[1], 10.0, 1e-6));
        assert!(approx_eq(out_sh.view_width / out_sh.view_height, 2.0, 1e-5));
        assert_eq!(out_sh.polylines.len(), 2);
        let sh_h = &out_sh.polylines[0].points;
        assert!(approx_eq(sh_h[0][0], 0.0, 1e-4));
        assert!(approx_eq(sh_h[1][0], out_sh.view_width, 1e-4));
        assert!(approx_eq(sh_h[0][1], out_sh.view_height * 0.5, 1e-4));
        let sh_v = &out_sh.polylines[1].points;
        assert!(approx_eq(sh_v[0][0], out_sh.view_width * 0.5, 1e-4));
        assert!(approx_eq(sh_v[0][1], 0.0, 1e-4));
        assert!(approx_eq(sh_v[1][1], out_sh.view_height, 1e-4));

        // Unitless / viewBox-only / percent+viewBox keep physical_size_mm = None.
        let vb_only = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
</svg>"##;
        assert_eq!(
            flatten_svg_projection(vb_only)
                .expect("viewBox-only SVG")
                .physical_size_mm,
            None
        );

        let pct_vb = br##"<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="100%" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
</svg>"##;
        assert_eq!(
            flatten_svg_projection(pct_vb)
                .expect("percent+viewBox SVG")
                .physical_size_mm,
            None
        );

        // Physical axis paired with `%` or missing viewBox fails closed.
        let phys_pct = br##"<svg xmlns="http://www.w3.org/2000/svg" width="20mm" height="100%" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(phys_pct).is_err());

        let pct_phys = br##"<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="10mm" viewBox="0 0 20 10">
  <path d="M0 5H20" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(pct_phys).is_err());

        let phys_no_vb = br##"<svg xmlns="http://www.w3.org/2000/svg" width="20mm">
  <path d="M0 5H20" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(phys_no_vb).is_err());
    }

    #[test]
    fn rejects_marker_filter_feimage_pattern_and_namespaced_amplifiers_fast() {
        use std::fmt::Write as _;

        // 1. ~136 KB <marker> 8,000-vertex x 1,000-path bomb rejected in < 50 ms before usvg.
        let mut marker_bomb = String::from(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><marker id="m" markerWidth="4" markerHeight="4">"##,
        );
        for i in 0..1000 {
            let _ = write!(
                marker_bomb,
                r##"<path d="M0 0L{} 1" stroke="#000"/>"##,
                i % 9 + 1
            );
        }
        marker_bomb.push_str(r##"</marker></defs><polyline marker-mid="url(#m)" fill="none" stroke="#000" points=""##);
        for i in 0..8000 {
            let _ = write!(marker_bomb, "{},{} ", i % 100, (i / 100) % 100);
        }
        marker_bomb.push_str(r##""/></svg>"##);
        let t0 = std::time::Instant::now();
        let err = flatten_svg_projection(marker_bomb.as_bytes())
            .expect_err("marker bomb must be rejected before usvg");
        let elapsed = t0.elapsed();
        assert!(err.contains("<marker>"), "unexpected error: {err}");
        assert!(
            elapsed.as_millis() < 50,
            "marker bomb rejection took too long: {elapsed:?}"
        );

        // 2. CSS <style>-applied <marker> (no marker-* attribute on polyline).
        let css_marker = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <style>polyline { marker-mid: url(#m); }</style>
  <defs><marker id="m"><path d="M0 0L2 2" stroke="#000"/></marker></defs>
  <polyline points="0,0 10,10 20,0 30,10" fill="none" stroke="#000"/>
</svg>"##;
        let t1 = std::time::Instant::now();
        let css_err =
            flatten_svg_projection(css_marker).expect_err("CSS-applied marker must be rejected");
        assert!(css_err.contains("<marker>"), "unexpected error: {css_err}");
        assert!(t1.elapsed().as_millis() < 50);

        // 3. <filter> + <feImage> 500-path x 2,000-rect bomb rejected in < 50 ms before usvg.
        let mut fe_bomb = String::from(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><g id="g">"##,
        );
        for i in 0..500 {
            let _ = write!(
                fe_bomb,
                r##"<path d="M0 0L{} 2" stroke="#000"/>"##,
                i % 9 + 1
            );
        }
        fe_bomb.push_str(r##"</g><filter id="f"><feImage href="#g"/></filter></defs>"##);
        for i in 0..2000 {
            let _ = write!(
                fe_bomb,
                r##"<rect x="{}" y="{}" width="1" height="1" filter="url(#f)" stroke="#000"/>"##,
                i % 100,
                (i / 100) % 100
            );
        }
        fe_bomb.push_str("</svg>");
        let t2 = std::time::Instant::now();
        let fe_err = flatten_svg_projection(fe_bomb.as_bytes())
            .expect_err("filter/feImage bomb must be rejected before usvg");
        let elapsed_fe = t2.elapsed();
        assert!(
            fe_err.contains("<filter>") || fe_err.contains("<feImage>"),
            "unexpected error: {fe_err}"
        );
        assert!(
            elapsed_fe.as_millis() < 50,
            "filter/feImage bomb rejection took too long: {elapsed_fe:?}"
        );

        // Standalone self-closing <feImage/> (case-insensitive) and namespaced <svg:marker> / <pattern>.
        let self_closing_fe = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20">
  <FEIMAGE href="#g"/>
  <line x1="0" y1="0" x2="10" y2="10" stroke="#000"/>
</svg>"##;
        assert!(
            flatten_svg_projection(self_closing_fe)
                .expect_err("standalone feImage must be rejected")
                .contains("<feImage>")
        );

        let ns_marker = br##"<svg:svg xmlns:svg="http://www.w3.org/2000/svg" viewBox="0 0 20 20">
  <svg:defs><svg:marker id="m"><svg:path d="M0 0L2 2"/></svg:marker></svg:defs>
  <svg:line x1="0" y1="0" x2="10" y2="10" stroke="#000"/>
</svg:svg>"##;
        assert!(
            flatten_svg_projection(ns_marker)
                .expect_err("namespaced <svg:marker> must be rejected")
                .contains("<marker>")
        );

        let pattern_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20">
  <defs><pattern id="p" width="4" height="4"><rect width="2" height="2"/></pattern></defs>
  <rect x="0" y="0" width="20" height="20" fill="url(#p)" stroke="#000"/>
</svg>"##;
        assert!(
            flatten_svg_projection(pattern_svg)
                .expect_err("<pattern> must be rejected")
                .contains("<pattern>")
        );
    }

    #[test]
    fn rejects_clip_path_amplifiers_and_unknown_use_targets_fast() {
        use std::fmt::Write as _;

        // 1. Nested objectBoundingBox L=6 (attribute form) rejected in < 50 ms before usvg.
        let mut obb_attr = String::from(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs>"##,
        );
        obb_attr.push_str(
            r##"<clipPath id="c0" clipPathUnits="objectBoundingBox"><rect x="0" y="0" width="1" height="1"/></clipPath>"##,
        );
        for level in 1..=6 {
            let _ = write!(
                obb_attr,
                r##"<clipPath id="c{level}" clipPathUnits="objectBoundingBox">"##
            );
            for _ in 0..8 {
                let _ = write!(
                    obb_attr,
                    r##"<rect x="0" y="0" width="1" height="1" clip-path="url(#c{})"/>"##,
                    level - 1
                );
            }
            obb_attr.push_str("</clipPath>");
        }
        obb_attr.push_str(
            r##"</defs><rect x="0" y="0" width="100" height="100" clip-path="url(#c6)" stroke="#000"/></svg>"##,
        );
        let t0 = std::time::Instant::now();
        let err_attr = flatten_svg_projection(obb_attr.as_bytes())
            .expect_err("nested obb L=6 attr bomb must be rejected");
        assert!(
            err_attr.contains("clip-path") || err_attr.contains("<clipPath>"),
            "got: {err_attr}"
        );
        assert!(t0.elapsed().as_millis() < 50, "took {:?}", t0.elapsed());

        // 2. Nested objectBoundingBox L=5 (CSS <style> form) rejected in < 50 ms before usvg.
        let mut obb_css = String::from(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><style>"##,
        );
        for level in 1..=5 {
            let _ = write!(obb_css, ".k{level}{{clip-path:url(#c{})}}", level - 1);
        }
        obb_css.push_str(
            r##"</style><defs><clipPath id="c0" clipPathUnits="objectBoundingBox"><rect x="0" y="0" width="1" height="1"/></clipPath>"##,
        );
        for level in 1..=5 {
            let _ = write!(
                obb_css,
                r##"<clipPath id="c{level}" clipPathUnits="objectBoundingBox"><rect class="k{level}" x="0" y="0" width="1" height="1"/></clipPath>"##
            );
        }
        obb_css.push_str(
            r##"</defs><rect x="0" y="0" width="100" height="100" clip-path="url(#c5)" stroke="#000"/></svg>"##,
        );
        let t1 = std::time::Instant::now();
        let err_css = flatten_svg_projection(obb_css.as_bytes())
            .expect_err("nested obb L=5 CSS bomb must be rejected");
        assert!(
            err_css.contains("<style>") && err_css.contains("clip-path"),
            "got: {err_css}"
        );
        assert!(t1.elapsed().as_millis() < 50, "took {:?}", t1.elapsed());

        // Also reject when <style> with clip-path appears AFTER <clipPath>.
        let css_after = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <defs><clipPath id="c0"><rect x="0" y="0" width="50" height="50"/></clipPath></defs>
  <style>.k { CLIP-PATH: url(#c0); }</style>
  <rect class="k" x="0" y="0" width="100" height="100" stroke="#000"/>
</svg>"##;
        assert!(flatten_svg_projection(css_after).is_err());

        // 3. Flat 1,000-rect x 2,000-element objectBoundingBox rejected in < 50 ms before usvg.
        let mut flat_obb = String::from(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><clipPath id="big" clipPathUnits="objectBoundingBox">"##,
        );
        for i in 0..1000 {
            let _ = write!(
                flat_obb,
                r##"<rect x="0.{:03}" y="0" width="0.1" height="0.1"/>"##,
                i
            );
        }
        flat_obb.push_str("</clipPath></defs>");
        for i in 0..2000 {
            let _ = write!(
                flat_obb,
                r##"<rect x="{}" y="{}" width="1" height="1" clip-path="url(#big)" stroke="#000"/>"##,
                i % 100,
                (i / 100) % 100
            );
        }
        flat_obb.push_str("</svg>");
        let t2 = std::time::Instant::now();
        let err_flat = flatten_svg_projection(flat_obb.as_bytes())
            .expect_err("flat 1000x2000 obb bomb must be rejected");
        assert!(err_flat.contains("<clipPath>"), "got: {err_flat}");
        assert!(t2.elapsed().as_millis() < 50, "took {:?}", t2.elapsed());

        // 4. Multi-child <clipPath>, <clipPath> with <g>/<use>/nested <clipPath>, own clip-path attr/style, >64 clipPaths.
        let multi_child = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs><clipPath id="c"><rect x="0" y="0" width="20" height="20"/><rect x="20" y="0" width="20" height="20"/></clipPath></defs>
  <g clip-path="url(#c)"><line x1="0" y1="10" x2="80" y2="10" stroke="#000"/></g>
</svg>"##;
        assert!(flatten_svg_projection(multi_child).is_err());

        let clip_with_g = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs><clipPath id="c"><g><rect x="0" y="0" width="20" height="20"/></g></clipPath></defs>
  <g clip-path="url(#c)"><line x1="0" y1="10" x2="80" y2="10" stroke="#000"/></g>
</svg>"##;
        assert!(flatten_svg_projection(clip_with_g).is_err());

        let clip_with_use = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs>
    <rect id="r" x="0" y="0" width="20" height="20"/>
    <clipPath id="c"><use href="#r"/></clipPath>
  </defs>
  <g clip-path="url(#c)"><line x1="0" y1="10" x2="80" y2="10" stroke="#000"/></g>
</svg>"##;
        assert!(flatten_svg_projection(clip_with_use).is_err());

        let clip_with_own_attr = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs>
    <clipPath id="c0"><rect x="0" y="0" width="40" height="40"/></clipPath>
    <clipPath id="c1" clip-path="url(#c0)"><rect x="10" y="0" width="20" height="40"/></clipPath>
  </defs>
  <g clip-path="url(#c1)"><line x1="0" y1="10" x2="80" y2="10" stroke="#000"/></g>
</svg>"##;
        assert!(flatten_svg_projection(clip_with_own_attr).is_err());

        let clip_with_own_style = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs>
    <clipPath id="c0"><rect x="0" y="0" width="40" height="40"/></clipPath>
    <clipPath id="c1" style="clip-path: url(#c0)"><rect x="10" y="0" width="20" height="40"/></clipPath>
  </defs>
  <g clip-path="url(#c1)"><line x1="0" y1="10" x2="80" y2="10" stroke="#000"/></g>
</svg>"##;
        assert!(flatten_svg_projection(clip_with_own_style).is_err());

        let mut too_many_clips =
            String::from(r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40"><defs>"##);
        for i in 0..=MAX_CLIP_PATH_ELEMENTS {
            let _ = write!(
                too_many_clips,
                r##"<clipPath id="c{i}"><rect x="0" y="0" width="10" height="10"/></clipPath>"##
            );
        }
        too_many_clips
            .push_str(r##"</defs><line x1="0" y1="10" x2="80" y2="10" stroke="#000"/></svg>"##);
        assert!(flatten_svg_projection(too_many_clips.as_bytes()).is_err());

        let mut too_many_elems =
            String::from(r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">"##);
        for _ in 0..MAX_TOTAL_XML_ELEMENTS {
            too_many_elems.push_str("<g/>");
        }
        too_many_elems.push_str(r##"<line x1="0" y1="10" x2="80" y2="10" stroke="#000"/></svg>"##);
        let t_elems = std::time::Instant::now();
        let err_elems = flatten_svg_projection(too_many_elems.as_bytes())
            .expect_err("excessive XML element count must be rejected");
        assert!(err_elems.contains("XML element budget"), "got: {err_elems}");
        assert!(
            t_elems.elapsed().as_millis() < 50,
            "took {:?}",
            t_elems.elapsed()
        );

        // 5. OBS-4: <use> referencing an ID inside <script>, <style>, <foreignObject>, or unknown ID.
        for container in ["script", "style", "foreignObject"] {
            let hidden_use_bomb = format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <{container}>
    <g id="g0"><rect x="0" y="0" width="1" height="1" stroke="#000"/></g>
    <g id="g1"><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/><use href="#g0"/></g>
    <g id="g2"><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/><use href="#g1"/></g>
    <g id="g3"><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/><use href="#g2"/></g>
    <g id="g4"><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/><use href="#g3"/></g>
    <g id="g5"><use href="#g4"/><use href="#g4"/><use href="#g4"/><use href="#g4"/><use href="#g4"/><use href="#g4"/><use href="#g4"/><use href="#g4"/><use href="#g4"/><use href="#g4"/></g>
  </{container}>
  <use href="#g5"/>
</svg>"##
            );
            let t_u = std::time::Instant::now();
            let err_u = flatten_svg_projection(hidden_use_bomb.as_bytes())
                .expect_err("hidden <use> target must be rejected");
            assert!(
                err_u.contains("unknown or disallowed target '#g5'"),
                "container={container}: unexpected error: {err_u}"
            );
            assert!(
                t_u.elapsed().as_millis() < 50,
                "container={container}: took {:?}",
                t_u.elapsed()
            );
        }

        // 6. Positive controls:
        // (a) Single-rect objectBoundingBox convex clip (plus a benign self-closing <clipPath/>)
        //     passes and clips accurately.
        let obb_ok = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <defs>
    <clipPath id="unused"/>
    <clipPath id="c" clipPathUnits="objectBoundingBox"><rect x="0.25" y="0" width="0.5" height="1"/></clipPath>
  </defs>
  <g clip-path="url(#c)"><rect x="0" y="10" width="80" height="20" fill="black"/></g>
</svg>"##;
        let out_obb = flatten_svg_projection(obb_ok).expect("single-rect obb clip must pass");
        assert_eq!(out_obb.polylines.len(), 1);
        let ob = bounds_of(&out_obb.polylines[0].points);
        assert!(approx_eq(ob[0], 20.0, 1e-4) && approx_eq(ob[2], 60.0, 1e-4));
        assert!(approx_eq(ob[1], 10.0, 1e-4) && approx_eq(ob[3], 30.0, 1e-4));

        // (b) CSS stroke rule <style>.s { stroke: black; }</style> passes even alongside a valid <clipPath>.
        let css_stroke_ok = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <style>.s { stroke: black; }</style>
  <defs><clipPath id="c"><rect x="20" y="0" width="30" height="40"/></clipPath></defs>
  <g clip-path="url(#c)"><path class="s" d="M0 20H80"/></g>
</svg>"##;
        let out_css =
            flatten_svg_projection(css_stroke_ok).expect("CSS stroke rule must continue to pass");
        assert_eq!(out_css.polylines.len(), 1);
        assert!(approx_eq(out_css.polylines[0].points[0][0], 20.0, 1e-4));
        assert!(approx_eq(out_css.polylines[0].points[1][0], 50.0, 1e-4));
    }

    #[test]
    fn rejects_xml_cdata_comment_pi_and_nested_container_desync_bypasses_fast() {
        use std::fmt::Write as _;

        // Build the Challenger R2 L=6 objectBoundingBox clipPath bomb payload.
        let mut r2_defs = String::from(
            r##"<defs><clipPath id="c0" clipPathUnits="objectBoundingBox"><rect x="0" y="0" width="1" height="1"/></clipPath>"##,
        );
        for level in 1..=6 {
            let _ = write!(
                r2_defs,
                r##"<clipPath id="c{level}" clipPathUnits="objectBoundingBox">"##
            );
            for _ in 0..8 {
                let _ = write!(
                    r2_defs,
                    r##"<rect x="0" y="0" width="1" height="1" clip-path="url(#c{})"/>"##,
                    level - 1
                );
            }
            r2_defs.push_str("</clipPath>");
        }
        r2_defs.push_str("</defs>");

        let wrappers = [
            (
                "cdata-fake-foreignObject",
                "<script><![CDATA[</script><foreignObject>]]></script>",
                "<!-- </foreignObject> -->",
            ),
            (
                "comment-fake-foreignObject",
                "<script><!-- </script><foreignObject> --></script>",
                "<!-- </foreignObject> -->",
            ),
            (
                "style-to-script-comment",
                "<style><!-- </style><script> --></style>",
                "<!-- </script> -->",
            ),
            (
                "pi-fake-foreignObject",
                "<script><?x </script><foreignObject> ?></script>",
                "<!-- </foreignObject> -->",
            ),
            (
                "nested-same-name-foreignObject",
                "<foreignObject><foreignObject></foreignObject>",
                "</foreignObject>",
            ),
        ];

        for (label, open_wrap, close_wrap) in wrappers {
            let svg = format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" width="80mm" height="40mm" viewBox="0 0 80 40">
  {open_wrap}
  {r2_defs}
  {close_wrap}
  <rect clip-path="url(#c6)" x="10" y="10" width="20" height="10" fill="none" stroke="black"/>
</svg>"##
            );
            let t0 = std::time::Instant::now();
            let err = flatten_svg_projection(svg.as_bytes())
                .expect_err("desync L=6 obb clipPath bomb must be rejected");
            let elapsed = t0.elapsed();
            assert!(
                err.contains("clip-path") || err.contains("<clipPath>"),
                "{label}: unexpected error: {err}"
            );
            assert!(
                elapsed.as_millis() < 50,
                "{label}: took too long ({elapsed:?})"
            );
        }

        // Flat 1,000x2,000 obb clipPath hidden behind CDATA fake skip wrapper.
        let mut flat_desync = String::from(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><script><![CDATA[</script><foreignObject>]]></script><defs><clipPath id="big" clipPathUnits="objectBoundingBox">"##,
        );
        for i in 0..1000 {
            let _ = write!(
                flat_desync,
                r##"<rect x="0.{:03}" y="0" width="0.1" height="0.1"/>"##,
                i
            );
        }
        flat_desync.push_str("</clipPath></defs><!-- </foreignObject> -->");
        for i in 0..2000 {
            let _ = write!(
                flat_desync,
                r##"<rect x="{}" y="{}" width="1" height="1" clip-path="url(#big)" stroke="#000"/>"##,
                i % 100,
                (i / 100) % 100
            );
        }
        flat_desync.push_str("</svg>");
        let t_flat = std::time::Instant::now();
        assert!(flatten_svg_projection(flat_desync.as_bytes()).is_err());
        assert!(t_flat.elapsed().as_millis() < 50);

        // OBS-5: 10^5 <use> expansion hidden via CDATA fake skip, extra-pop, and fake-push wrappers.
        let use_defs = r##"<defs>
    <g id="u0"><rect x="0" y="0" width="1" height="1" stroke="#000"/></g>
    <g id="u1"><use href="#u0"/><use href="#u0"/><use href="#u0"/><use href="#u0"/><use href="#u0"/><use href="#u0"/><use href="#u0"/><use href="#u0"/><use href="#u0"/><use href="#u0"/></g>
    <g id="u2"><use href="#u1"/><use href="#u1"/><use href="#u1"/><use href="#u1"/><use href="#u1"/><use href="#u1"/><use href="#u1"/><use href="#u1"/><use href="#u1"/><use href="#u1"/></g>
    <g id="u3"><use href="#u2"/><use href="#u2"/><use href="#u2"/><use href="#u2"/><use href="#u2"/><use href="#u2"/><use href="#u2"/><use href="#u2"/><use href="#u2"/><use href="#u2"/></g>
    <g id="u4"><use href="#u3"/><use href="#u3"/><use href="#u3"/><use href="#u3"/><use href="#u3"/><use href="#u3"/><use href="#u3"/><use href="#u3"/><use href="#u3"/><use href="#u3"/></g>
    <g id="u5"><use href="#u4"/><use href="#u4"/><use href="#u4"/><use href="#u4"/><use href="#u4"/><use href="#u4"/><use href="#u4"/><use href="#u4"/><use href="#u4"/><use href="#u4"/></g>
  </defs>"##;

        let cdata_use_bomb = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <script><![CDATA[</script><foreignObject>]]></script>
  {use_defs}
  <!-- </foreignObject> -->
  <use href="#u5"/>
</svg>"##
        );
        let t_u1 = std::time::Instant::now();
        assert!(flatten_svg_projection(cdata_use_bomb.as_bytes()).is_err());
        assert!(t_u1.elapsed().as_millis() < 50);

        let mut extra_pop_use = String::from(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><g id="u0"><rect x="0" y="0" width="1" height="1" stroke="#000"/></g>"##,
        );
        for level in 1..=5 {
            let _ = write!(
                extra_pop_use,
                r##"<g id="u{level}"><g><script><![CDATA[</script>]]></script></g>"##
            );
            for _ in 0..10 {
                let _ = write!(extra_pop_use, r##"<use href="#u{}"/>"##, level - 1);
            }
            extra_pop_use.push_str("</g>");
        }
        extra_pop_use.push_str(r##"</defs><use href="#u5"/></svg>"##);
        let t_u2 = std::time::Instant::now();
        assert!(flatten_svg_projection(extra_pop_use.as_bytes()).is_err());
        assert!(t_u2.elapsed().as_millis() < 50);

        let fake_push_use = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <script><![CDATA[</script><defs><defs>]]></script>
  {use_defs}
  <use href="#u5"/>
</svg>"##
        );
        let t_u3 = std::time::Instant::now();
        assert!(flatten_svg_projection(fake_push_use.as_bytes()).is_err());
        assert!(t_u3.elapsed().as_millis() < 50);

        // Duplicate-ID bypass: bomb hidden inside <script> shadowed by harmless <defs> ID.
        let dup_id_bomb = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <script>{use_defs}</script>
  <defs><g id="u5"><rect x="0" y="0" width="10" height="10" stroke="#000"/></g></defs>
  <use href="#u5"/>
</svg>"##
        );
        let t_u4 = std::time::Instant::now();
        let err_dup = flatten_svg_projection(dup_id_bomb.as_bytes())
            .expect_err("duplicate-ID hidden <use> bomb must be rejected");
        assert!(err_dup.contains("unknown or disallowed target '#u5'"));
        assert!(t_u4.elapsed().as_millis() < 50);

        // Control: <marker> text in comments, CDATA, and attribute values still passes cleanly.
        let benign_marker_text = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <!-- <marker id="m"/> -->
  <script><![CDATA[<marker id="m2"/>]]></script>
  <line data-note="&lt;marker/&gt;" x1="0" y1="20" x2="80" y2="20" stroke="black"/>
</svg>"##;
        assert!(flatten_svg_projection(benign_marker_text).is_ok());
    }

    #[test]
    fn counts_skipped_container_descendants_in_xml_element_budget() {
        // Exactly 16,384 elements including <foreignObject><div/></foreignObject> -> Ok.
        // Breakdown: 1 <svg> + 16,380 <g/> + 1 <foreignObject> + 1 <div/> + 1 <line/> = 16,384.
        let build_mixed = |g_count: usize| -> String {
            let mut svg = String::with_capacity(g_count * 4 + 256);
            svg.push_str(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40"><!-- comment -->"##,
            );
            for _ in 0..g_count {
                svg.push_str("<g/>");
            }
            svg.push_str(r##"<foreignObject width="4" height="4"><div xmlns="http://www.w3.org/1999/xhtml"/></foreignObject>"##);
            svg.push_str(r##"<line x1="0" y1="20" x2="80" y2="20" stroke="black"/></svg>"##);
            svg
        };

        let exact_limit = build_mixed(MAX_TOTAL_XML_ELEMENTS - 4);
        assert!(
            flatten_svg_projection(exact_limit.as_bytes()).is_ok(),
            "16,384 mixed elements (including <foreignObject><div/></foreignObject>) must pass"
        );

        let over_limit = build_mixed(MAX_TOTAL_XML_ELEMENTS - 3);
        let err = flatten_svg_projection(over_limit.as_bytes())
            .expect_err("16,385 mixed elements must fail XML element budget");
        assert!(err.contains("XML element budget"), "got: {err}");
    }

    #[test]
    fn css_clip_path_checker_distinguishes_declarations_from_comments_and_selectors() {
        // Direct unit tests of zero-parser css_contains_url_func.
        assert!(!css_contains_url_func(
            "/* clip-path */ .s { stroke: black; }"
        ));
        assert!(!css_contains_url_func(
            ".clip-path-outline { stroke: black; }"
        ));
        assert!(!css_contains_url_func(
            ".clip-path:hover { stroke: black; }"
        ));
        assert!(!css_contains_url_func(
            "@media screen { .clip-path-outline:hover { stroke: black; } }"
        ));
        assert!(!css_contains_url_func(
            r#".s { content: "clip-path"; stroke: black; }"#
        ));

        assert!(css_contains_url_func(".k { clip-path: url(#c); }"));
        assert!(css_contains_url_func(".k { CLIP-PATH : url(#c); }"));
        assert!(css_contains_url_func(r".k { u\72 l(#c); }"));
        assert!(css_contains_url_func(r".k { url\28 #c); }"));
        assert!(css_contains_url_func(".k { clip-path: url/*x*/(#c); }"));
        assert!(css_contains_url_func(".k { clip-path: u/*x*/rl(#c); }"));
        assert!(css_contains_url_func(".k { /* x */ clip-path: url(#c); }"));
        assert!(css_contains_url_func(
            r#".k { a:"\\"; clip-path:url(#c); b:"\"" }"#
        ));
        assert!(css_contains_url_func(
            r#".k { f(") ; clip-path:url(#c) ; x(") }"#
        ));
        assert!(css_contains_url_func(
            r#".k { a:"/*"; clip-path:url(#c); b:"*/" }"#
        ));
        assert!(css_contains_url_func(
            "@media screen { .k { clip-path: url(#c) } }"
        ));
        assert!(css_contains_url_func(
            r#".s { content: "}; clip-path: url(#c)"; stroke: black; }"#
        ));

        // End-to-end SVG controls alongside a valid single-rect <clipPath>.
        for ok_style in [
            "/* clip-path */ .s {stroke:black}",
            ".clip-path-outline {stroke:black}",
        ] {
            let svg = format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <style>{ok_style}</style>
  <defs><clipPath id="c" clipPathUnits="userSpaceOnUse"><rect x="20" width="30" height="40"/></clipPath></defs>
  <g clip-path="url(#c)"><path class="s clip-path-outline" d="M0 20H80"/></g>
</svg>"##
            );
            let out = flatten_svg_projection(svg.as_bytes())
                .unwrap_or_else(|e| panic!("style `{ok_style}` should pass, got: {e}"));
            assert_eq!(out.polylines.len(), 1);
            assert!(approx_eq(out.polylines[0].points[0][0], 20.0, 1e-4));
            assert!(approx_eq(out.polylines[0].points[1][0], 50.0, 1e-4));
        }

        for bad_style in [
            ".k { clip-path: url(#c); }",
            ".k { CLIP-PATH : url(#c); }",
            r".k { u\72 l(#c); }",
            r".k { url\28 #c); }",
            ".k { clip-path: url/*x*/(#c); }",
            ".k { /* x */ clip-path: url(#c); }",
            r#".k { a:"\\"; clip-path:url(#c); b:"\"" }"#,
            r#".k { f(") ; clip-path:url(#c) ; x(") }"#,
            r#".k { a:"/*"; clip-path:url(#c); b:"*/" }"#,
        ] {
            let svg = format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40">
  <style>{bad_style}</style>
  <defs><clipPath id="c" clipPathUnits="userSpaceOnUse"><rect x="20" width="30" height="40"/></clipPath></defs>
  <g class="k"><path d="M0 20H80" stroke="black"/></g>
</svg>"##
            );
            let err = flatten_svg_projection(svg.as_bytes())
                .err()
                .unwrap_or_else(|| panic!("style `{bad_style}` should fail"));
            assert!(
                err.contains("<style>") && err.contains("url("),
                "style `{bad_style}`: unexpected error: {err}"
            );
        }
    }

    #[test]
    fn rejects_r3_css_star_hack_important_no_semi_and_clip_caps_fast() {
        use std::fmt::Write as _;

        // 1. Direct CSS helper assertions for simplecss 0.2.2 quirks.
        assert!(css_contains_url_func("*clip-path:url(#c)"));
        assert!(css_contains_url_func(".k { *clip-path: url(#c); }"));
        assert!(css_contains_url_func(
            "fill:none !important clip-path:url(#c)"
        ));
        assert!(css_contains_url_func("fill:none!clip-path:url(#c)"));
        assert!(css_contains_url_func(
            ".k { fill:none !important clip-path:url(#c) }"
        ));
        assert!(css_contains_url_func(".k { fill:url(#c) }"));

        // 1b. R3b L=63 userSpaceOnUse chain hidden via simplecss function-quote quirk in one <style>.
        let mut r3b_style = String::new();
        let mut r3b_defs = String::from(
            r##"<clipPath id="c0" clipPathUnits="userSpaceOnUse"><rect x="0" y="0" width="100" height="100"/></clipPath>"##,
        );
        for level in 1..=63 {
            let prev = level - 1;
            let _ = write!(
                r3b_style,
                r##".k{level}{{f(") ; clip-path:url(#c{prev}) ; x(")}}"##
            );
            let _ = write!(
                r3b_defs,
                r##"<clipPath id="c{level}" class="k{level}" clipPathUnits="userSpaceOnUse"><rect class="k{level}" x="0" y="0" width="100" height="100"/></clipPath>"##
            );
        }
        let r3b_svg = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><style>{r3b_style}</style><defs>{r3b_defs}</defs><rect x="0" y="0" width="100" height="100" clip-path="url(#c63)" fill="#000"/></svg>"##
        );
        let t_r3b = std::time::Instant::now();
        let err_r3b = flatten_svg_projection(r3b_svg.as_bytes())
            .expect_err("R3b L=63 function-quote userSpaceOnUse chain must fail fast");
        assert!(
            t_r3b.elapsed().as_millis() < 50,
            "R3b took {:?}",
            t_r3b.elapsed()
        );
        assert!(err_r3b.contains("<style>"), "got: {err_r3b}");

        // 1c. Critic Re-Audit 5 P2: namespaced meta:clipPathUnits must never shadow objectBoundingBox.
        for meta_first in [true, false] {
            for count in [8usize, 9usize] {
                let mut s = String::from(
                    r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:meta="urn:metadata" viewBox="0 0 100 100"><defs>"##,
                );
                for i in 0..count {
                    let attrs = if i + 1 == count {
                        if meta_first {
                            r#"meta:clipPathUnits="userSpaceOnUse" clipPathUnits="objectBoundingBox""#
                        } else {
                            r#"clipPathUnits="objectBoundingBox" meta:clipPathUnits="userSpaceOnUse""#
                        }
                    } else {
                        r#"clipPathUnits="objectBoundingBox""#
                    };
                    let _ = write!(
                        s,
                        r##"<clipPath id="m{i}" {attrs}><rect x="0" y="0" width="1" height="1"/></clipPath>"##
                    );
                }
                s.push_str(
                    r##"</defs><rect x="0" y="0" width="100" height="100" clip-path="url(#m0)" fill="none" stroke="#000"/></svg>"##,
                );
                let res = flatten_svg_projection(s.as_bytes());
                if count == 8 {
                    assert!(
                        res.is_ok(),
                        "8 obb (meta_first={meta_first}) must pass: {res:?}"
                    );
                } else {
                    let err = res.expect_err("9 obb (meta_first={meta_first}) must fail");
                    assert!(err.contains("objectBoundingBox"), "got: {err}");
                }
            }
        }

        // 2. L=20 inline style doubling payloads (star hack and missing semicolon after ! / !important).
        for (label, decl_fn) in [
            (
                "inline_star",
                (|prev: usize| format!("*clip-path:url(#c{prev})")) as fn(usize) -> String,
            ),
            (
                "inline_important_no_semi",
                (|prev: usize| format!("fill:none !important clip-path:url(#c{prev})"))
                    as fn(usize) -> String,
            ),
            (
                "inline_bang_no_semi",
                (|prev: usize| format!("fill:none!clip-path:url(#c{prev})")) as fn(usize) -> String,
            ),
        ] {
            let mut svg = String::from(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs>"##,
            );
            svg.push_str(
                r##"<clipPath id="c0" clipPathUnits="objectBoundingBox"><rect x="0" y="0" width="1" height="1"/></clipPath>"##,
            );
            for level in 1..=20 {
                let d = decl_fn(level - 1);
                let _ = write!(
                    svg,
                    r##"<clipPath id="c{level}" clipPathUnits="objectBoundingBox" style="{d}"><rect x="0" y="0" width="1" height="1" style="{d}"/></clipPath>"##
                );
            }
            svg.push_str(
                r##"</defs><rect x="0" y="0" width="100" height="100" clip-path="url(#c20)" fill="#000"/></svg>"##,
            );
            let t0 = std::time::Instant::now();
            let err = flatten_svg_projection(svg.as_bytes())
                .err()
                .unwrap_or_else(|| panic!("{label} L=20 must fail"));
            assert!(
                t0.elapsed().as_millis() < 50,
                "{label} took {:?}",
                t0.elapsed()
            );
            assert!(
                err.contains("clip-path") || err.contains("style"),
                "got: {err}"
            );
        }

        // 3. L=16 <style> CSS payloads (star hack and !important without semicolon).
        for (label, rule_fn) in [
            (
                "style_star",
                (|level: usize, prev: usize| format!(".k{level}{{*clip-path:url(#c{prev})}}"))
                    as fn(usize, usize) -> String,
            ),
            (
                "style_important_no_semi",
                (|level: usize, prev: usize| {
                    format!(".k{level}{{fill:none !important clip-path:url(#c{prev})}}")
                }) as fn(usize, usize) -> String,
            ),
        ] {
            let mut svg_l6 = String::from(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><style>"##,
            );
            for level in 1..=6 {
                svg_l6.push_str(&rule_fn(level, level - 1));
            }
            svg_l6.push_str(
                r##"</style><defs><clipPath id="c0" clipPathUnits="objectBoundingBox"><rect x="0" y="0" width="1" height="1"/></clipPath>"##,
            );
            for level in 1..=6 {
                let _ = write!(
                    svg_l6,
                    r##"<clipPath id="c{level}" class="k{level}" clipPathUnits="objectBoundingBox"><rect class="k{level}" x="0" y="0" width="1" height="1"/></clipPath>"##
                );
            }
            svg_l6.push_str(
                r##"</defs><rect x="0" y="0" width="100" height="100" clip-path="url(#c6)" fill="#000"/></svg>"##,
            );
            let t6 = std::time::Instant::now();
            let err6 = flatten_svg_projection(svg_l6.as_bytes())
                .err()
                .unwrap_or_else(|| panic!("{label} L=6 must fail"));
            assert!(
                t6.elapsed().as_millis() < 50,
                "{label} L=6 took {:?}",
                t6.elapsed()
            );
            assert!(
                err6.contains("<style>") && err6.contains("clip-path"),
                "got: {err6}"
            );

            let mut svg = String::from(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><style>"##,
            );
            for level in 1..=16 {
                svg.push_str(&rule_fn(level, level - 1));
            }
            svg.push_str(
                r##"</style><defs><clipPath id="c0" clipPathUnits="objectBoundingBox"><rect x="0" y="0" width="1" height="1"/></clipPath>"##,
            );
            for level in 1..=16 {
                let _ = write!(
                    svg,
                    r##"<clipPath id="c{level}" class="k{level}" clipPathUnits="objectBoundingBox"><rect class="k{level}" x="0" y="0" width="1" height="1"/></clipPath>"##
                );
            }
            svg.push_str(
                r##"</defs><rect x="0" y="0" width="100" height="100" clip-path="url(#c16)" fill="#000"/></svg>"##,
            );
            let t0 = std::time::Instant::now();
            let err = flatten_svg_projection(svg.as_bytes())
                .err()
                .unwrap_or_else(|| panic!("{label} L=16 must fail"));
            assert!(
                t0.elapsed().as_millis() < 50,
                "{label} took {:?}",
                t0.elapsed()
            );
            assert!(
                err.contains("objectBoundingBox") || err.contains("clip-path"),
                "got: {err}"
            );
        }

        // 4. Independent caps: >8 objectBoundingBox <clipPath>s and >4,096 clip-path references.
        let build_obb = |n: usize| {
            let mut s = String::from(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs>"##,
            );
            for i in 0..n {
                let _ = write!(
                    s,
                    r##"<clipPath id="o{i}" clipPathUnits="objectBoundingBox"><rect x="0" y="0" width="1" height="1"/></clipPath>"##
                );
            }
            s.push_str(r##"</defs><line x1="0" y1="50" x2="100" y2="50" stroke="#000"/></svg>"##);
            s
        };
        assert!(flatten_svg_projection(build_obb(MAX_OBB_CLIP_PATH_ELEMENTS).as_bytes()).is_ok());
        let err_obb = flatten_svg_projection(build_obb(MAX_OBB_CLIP_PATH_ELEMENTS + 1).as_bytes())
            .expect_err("9 objectBoundingBox clipPaths must fail");
        assert!(err_obb.contains("objectBoundingBox"), "got: {err_obb}");

        let mut many_refs = String::from(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><clipPath id="c"><rect x="0" y="0" width="100" height="100"/></clipPath></defs>"##,
        );
        for _ in 0..=MAX_CLIP_PATH_REFS {
            many_refs.push_str(r##"<g clip-path="url(#c)"/>"##);
        }
        many_refs.push_str(r##"<line x1="0" y1="50" x2="100" y2="50" stroke="#000"/></svg>"##);
        let t_refs = std::time::Instant::now();
        let err_refs = flatten_svg_projection(many_refs.as_bytes())
            .expect_err("4,097 clip-path refs must fail");
        assert!(t_refs.elapsed().as_millis() < 50);
        assert!(
            err_refs.contains("clip-path reference budget"),
            "got: {err_refs}"
        );
    }

    #[test]
    fn use_transform_applied_once_for_geometry_nested_symbol_and_clip() {
        // 1. Direct <use transform="translate(...)"> must match direct geometry (CAD-D01 / FU-016 F2).
        let use_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="45" viewBox="0 0 100 45">
  <defs><rect id="profile" width="13" height="8" fill="none" stroke="#000"/></defs>
  <use href="#profile" transform="translate(15 10)"/>
  <rect x="55" y="10" width="13" height="8" fill="none" stroke="#000"/>
</svg>"##;
        let out = flatten_svg_projection(use_svg).expect("use transform flattens");
        assert_eq!(out.polylines.len(), 2);
        let b0 = bounds_of(&out.polylines[0].points);
        let b1 = bounds_of(&out.polylines[1].points);
        assert!(approx_eq(b0[0], 15.0, 1e-4) && approx_eq(b0[2], 28.0, 1e-4));
        assert!(approx_eq(b0[1], 10.0, 1e-4) && approx_eq(b0[3], 18.0, 1e-4));
        assert!(approx_eq(b1[0], 55.0, 1e-4) && approx_eq(b1[2], 68.0, 1e-4));
        assert!(approx_eq(b1[1], 10.0, 1e-4) && approx_eq(b1[3], 18.0, 1e-4));

        // 2. Combined parent <g>, <use x/y + transform>, nested <use>, and <symbol viewBox>.
        let combo_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 120">
  <defs>
    <rect id="leaf" x="2" y="3" width="10" height="6" fill="none" stroke="#000"/>
    <g id="inner"><use href="#leaf" x="4" y="5" transform="translate(6 7)"/></g>
    <symbol id="sym" viewBox="0 0 20 10"><rect x="0" y="0" width="20" height="10" fill="none" stroke="#000"/></symbol>
  </defs>
  <g transform="translate(10 20)">
    <use href="#inner" transform="translate(3 4)"/>
    <use href="#sym" x="10" y="5" width="40" height="20" transform="translate(5 15)"/>
  </g>
</svg>"##;
        let combo = flatten_svg_projection(combo_svg).expect("combo use flattens");
        assert_eq!(combo.polylines.len(), 2);
        // Leaf: (2,3)+(4,5)+(6,7)+(3,4)+(10,20) = (25, 39)..(35, 45).
        let lb = bounds_of(&combo.polylines[0].points);
        assert!(approx_eq(lb[0], 25.0, 1e-4) && approx_eq(lb[1], 39.0, 1e-4));
        assert!(approx_eq(lb[2], 35.0, 1e-4) && approx_eq(lb[3], 45.0, 1e-4));
        // Symbol (scaled 2x): (0,0)->(40,20) + (10,5) + (5,15) + (10,20) = (25, 40)..(65, 60).
        let sb = bounds_of(&combo.polylines[1].points);
        assert!(approx_eq(sb[0], 25.0, 1e-4) && approx_eq(sb[1], 40.0, 1e-4));
        assert!(approx_eq(sb[2], 65.0, 1e-4) && approx_eq(sb[3], 60.0, 1e-4));

        // 3. Clip path inside <use transform="translate(...)"> must clip at the single-applied position.
        let clip_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 80">
  <defs>
    <clipPath id="c"><rect x="10" y="10" width="20" height="20"/></clipPath>
    <g id="clipped" clip-path="url(#c)">
      <line x1="0" y1="20" x2="50" y2="20" stroke="#000"/>
    </g>
  </defs>
  <use href="#clipped" transform="translate(30 15)"/>
</svg>"##;
        let clipped = flatten_svg_projection(clip_svg).expect("clipped use flattens");
        assert_eq!(clipped.polylines.len(), 1);
        let pts = &clipped.polylines[0].points;
        assert_eq!(pts.len(), 2);
        assert!(approx_eq(pts[0][0], 40.0, 1e-4) && approx_eq(pts[0][1], 35.0, 1e-4));
        assert!(approx_eq(pts[1][0], 60.0, 1e-4) && approx_eq(pts[1][1], 35.0, 1e-4));

        // 4. Clip path directly on <use transform="translate(...)">.
        let clip_on_use = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 80">
  <defs>
    <clipPath id="c2"><rect x="10" y="10" width="20" height="20"/></clipPath>
    <line id="ln" x1="0" y1="20" x2="50" y2="20" stroke="#000"/>
  </defs>
  <use href="#ln" transform="translate(20 10)" clip-path="url(#c2)"/>
</svg>"##;
        let cou = flatten_svg_projection(clip_on_use).expect("clip on use flattens");
        assert_eq!(cou.polylines.len(), 1);
        let cpts = &cou.polylines[0].points;
        assert_eq!(cpts.len(), 2);
        assert!(approx_eq(cpts[0][0], 30.0, 1e-4) && approx_eq(cpts[0][1], 30.0, 1e-4));
        assert!(approx_eq(cpts[1][0], 50.0, 1e-4) && approx_eq(cpts[1][1], 30.0, 1e-4));
    }
}
