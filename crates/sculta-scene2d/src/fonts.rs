//! Injected OFL font registry and deterministic `cosmic-text` measurement.
//!
//! Never performs system font discovery; works identically on native and `wasm32`.

use std::error::Error;
use std::fmt;
use std::sync::Arc;

use cosmic_text::{Attrs, Buffer, Family, FontSystem, Metrics, Shaping, Weight, Wrap, fontdb};
use sculta_core::lint::Rect2D;
use serde::{Deserialize, Serialize};

use crate::ir::TextAnchor;
use crate::render::{escape_xml, font_family_attrs, write_graphic_text_svg};

/// Errors produced while validating or initializing an injected [`FontRegistry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FontError {
    /// No parseable font faces were found in the supplied registry.
    NoUsableFonts(String),
}

impl fmt::Display for FontError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoUsableFonts(msg) => write!(f, "no usable fonts: {msg}"),
        }
    }
}

impl Error for FontError {}

/// Container of raw font byte slices (OTF/TTF) injected explicitly into layout and rasterization.
#[derive(Debug, Clone, Default)]
pub struct FontRegistry {
    slices: Vec<Vec<u8>>,
}

impl FontRegistry {
    /// Builds a registry strictly from caller-supplied font byte buffers.
    #[must_use]
    pub fn from_slices<I, B>(slices: I) -> Self
    where
        I: IntoIterator<Item = B>,
        B: AsRef<[u8]>,
    {
        Self {
            slices: slices
                .into_iter()
                .map(|bytes| bytes.as_ref().to_vec())
                .collect(),
        }
    }

    /// Returns `true` when no font slices are loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slices.is_empty()
    }

    /// Returns the injected font byte buffers.
    #[must_use]
    pub fn slices(&self) -> &[Vec<u8>] {
        &self.slices
    }

    /// Returns the bundled OFL subset (`IBM Plex Sans` + `JetBrains Mono`).
    #[cfg(feature = "bundled-fonts")]
    #[must_use]
    pub fn bundled() -> Self {
        Self::from_slices([
            include_bytes!("../assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
            include_bytes!("../assets/fonts/IBMPlexSans-Medium.otf").as_slice(),
            include_bytes!("../assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
            include_bytes!("../assets/fonts/IBMPlexSans-Bold.otf").as_slice(),
            include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf").as_slice(),
        ])
    }
}

/// Measured bounding dimensions of a laid-out text run.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct TextMetrics {
    /// Widest shaped line advance width in user pixels.
    pub width: f64,
    /// Total height across all shaped lines (`line_count * font_size * 1.3`).
    pub height: f64,
    /// Number of laid-out lines.
    pub line_count: usize,
}

/// Resolved visual lines and bounding dimensions of a shaped text run.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TextLayout {
    /// Visual lines in top-to-bottom order (explicit `\n` breaks and soft wraps preserved).
    pub lines: Vec<String>,
    /// Widest shaped line advance width in user pixels.
    pub width: f64,
    /// Total height across all shaped lines (`lines.len() * line_height`).
    pub height: f64,
    /// Per-line vertical advance (`font_size_px * 1.3`).
    pub line_height: f64,
}

/// Verified font slices and resolved default family names shared by measurement and rendering.
#[derive(Debug, Clone)]
pub(crate) struct VerifiedFonts {
    pub slices: Vec<Vec<u8>>,
    pub sans_family: String,
    pub mono_family: String,
}

impl VerifiedFonts {
    /// Builds an isolated `usvg::fontdb::Database` containing only the verified injected faces.
    pub(crate) fn build_usvg_fontdb(&self) -> Arc<usvg::fontdb::Database> {
        let mut db = usvg::fontdb::Database::new();
        for font_bytes in &self.slices {
            db.load_font_data(font_bytes.clone());
        }
        db.set_sans_serif_family(&self.sans_family);
        db.set_monospace_family(&self.mono_family);
        Arc::new(db)
    }
}

/// Font-backed exact glyph ink-bounds measurer using `usvg` and injected fonts only.
#[derive(Debug, Clone)]
pub struct FontInkMeasurer {
    fontdb: Arc<usvg::fontdb::Database>,
    sans_family: String,
    mono_family: String,
}

impl FontInkMeasurer {
    /// Initializes an isolated `usvg` font database strictly from verified faces in `registry`.
    pub fn new(registry: &FontRegistry) -> Result<Self, FontError> {
        let verified = verify_font_registry(registry)?;
        let fontdb = verified.build_usvg_fontdb();
        Ok(Self {
            fontdb,
            sans_family: verified.sans_family,
            mono_family: verified.mono_family,
        })
    }

    /// Measures exact shaped glyph outline ink bounds for a graphic text or dimension label
    /// using the same `<text>`/`<tspan>` markup emitted by `render_svg`.
    ///
    /// Returns `None` when text produces zero painted ink (e.g. whitespace-only) or exceeds
    /// safe `f32` `usvg` coordinate bounds, signaling callers to use the deterministic fallback.
    #[expect(
        clippy::too_many_arguments,
        reason = "exact SVG text ink probe requires position, text, typography, anchor, and rotation"
    )]
    pub(crate) fn measure_graphic_text_ink(
        &self,
        pos: [f64; 2],
        text: &str,
        font_size: f64,
        font_weight: u16,
        monospace: bool,
        anchor: TextAnchor,
        rotation_deg: f64,
    ) -> Option<Rect2D> {
        if !pos[0].is_finite()
            || !pos[1].is_finite()
            || !font_size.is_finite()
            || font_size <= 0.0
            || !rotation_deg.is_finite()
            || pos[0].abs() > 1e7
            || pos[1].abs() > 1e7
            || font_size > 1e6
        {
            return None;
        }
        let (sans_attr, mono_attr) = font_family_attrs(&self.sans_family, &self.mono_family);
        let font_family = if monospace { &mono_attr } else { &sans_attr };
        let mut svg = String::with_capacity(256 + text.len());
        svg.push_str("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1000\" height=\"1000\">\n");
        let emitted = write_graphic_text_svg(
            &mut svg,
            "  ",
            "",
            pos,
            text,
            font_size,
            font_weight,
            anchor,
            rotation_deg,
            font_family,
            "#000000",
        );
        if !emitted {
            return None;
        }
        svg.push_str("</svg>\n");

        let opt = usvg::Options {
            font_family: self.sans_family.clone(),
            fontdb: Arc::clone(&self.fontdb),
            ..usvg::Options::default()
        };
        let tree = usvg::Tree::from_str(&svg, &opt).ok()?;
        // SVG text boxes include line metrics and side bearings. For untransformed
        // probes use the actual glyph paths, including italic overhang and accents.
        let bb = match tree.root().children() {
            [usvg::Node::Text(t)] if rotation_deg == 0.0 => t.flattened().abs_stroke_bounding_box(),
            _ => tree.root().abs_stroke_bounding_box(),
        };
        if !(bb.width() > 0.0 || bb.height() > 0.0) {
            return None;
        }
        let x0 = f64::from(bb.left());
        let y0 = f64::from(bb.top());
        let x1 = f64::from(bb.right());
        let y1 = f64::from(bb.bottom());
        if x0.is_finite()
            && y0.is_finite()
            && x1.is_finite()
            && y1.is_finite()
            && x0 <= x1
            && y0 <= y1
        {
            Some(Rect2D::new(x0, y0, x1, y1))
        } else {
            None
        }
    }
}

fn read_be_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_be_bytes([slice[0], slice[1]]))
}

fn read_be_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn check_sfnt_offset_table(bytes: &[u8], table_start: usize) -> bool {
    let Some(sfnt) = bytes.get(table_start..table_start.saturating_add(4)) else {
        return false;
    };
    if !matches!(sfnt, [0x00, 0x01, 0x00, 0x00] | b"OTTO" | b"true") {
        return false;
    }
    let Some(num_tables) = read_be_u16(bytes, table_start + 4) else {
        return false;
    };
    if num_tables == 0 {
        return false;
    }
    let Some(dir_start) = table_start.checked_add(12) else {
        return false;
    };
    let Some(dir_bytes) = usize::from(num_tables).checked_mul(16) else {
        return false;
    };
    let Some(dir_end) = dir_start.checked_add(dir_bytes) else {
        return false;
    };
    if dir_end > bytes.len() {
        return false;
    }
    for idx in 0..usize::from(num_tables) {
        let rec = dir_start + idx * 16;
        let Some(offset) = read_be_u32(bytes, rec + 8).map(|v| v as usize) else {
            return false;
        };
        let Some(length) = read_be_u32(bytes, rec + 12).map(|v| v as usize) else {
            return false;
        };
        let Some(end) = offset.checked_add(length) else {
            return false;
        };
        if end > bytes.len() {
            return false;
        }
    }
    true
}

/// Ensures every SFNT table record `(offset, length)` lies completely within `bytes`.
///
/// Rejects fonts truncated in trailing tables (such as `hmtx`) even if outline tables still parse.
fn sfnt_tables_within_bounds(bytes: &[u8]) -> bool {
    if bytes.len() < 12 {
        return false;
    }
    if &bytes[0..4] == b"ttcf" {
        let Some(num_fonts) = read_be_u32(bytes, 8).map(|v| v as usize) else {
            return false;
        };
        if num_fonts == 0 {
            return false;
        }
        let Some(offsets_bytes) = num_fonts.checked_mul(4) else {
            return false;
        };
        let Some(offsets_end) = 12usize.checked_add(offsets_bytes) else {
            return false;
        };
        if offsets_end > bytes.len() {
            return false;
        }
        for idx in 0..num_fonts {
            let Some(table_start) = read_be_u32(bytes, 12 + idx * 4).map(|v| v as usize) else {
                return false;
            };
            if !check_sfnt_offset_table(bytes, table_start) {
                return false;
            }
        }
        return true;
    }
    check_sfnt_offset_table(bytes, 0)
}

/// Validates each slice in `registry` by checking SFNT table bounds, probing glyph outline
/// generation in `usvg`, and confirming `usvg`/`cosmic-text` width agreement on `"Hello World"`.
///
/// Returns [`FontError::NoUsableFonts`] when zero usable slices remain.
pub(crate) fn verify_font_registry(registry: &FontRegistry) -> Result<VerifiedFonts, FontError> {
    const PROBE_TEXT: &str = "Hello World";

    let mut verified_slices: Vec<Vec<u8>> = Vec::new();
    let mut verified_families: Vec<String> = Vec::new();

    for slice in registry.slices() {
        if !sfnt_tables_within_bounds(slice) {
            continue;
        }
        let mut probe_db = usvg::fontdb::Database::new();
        probe_db.load_font_data(slice.clone());
        if probe_db.faces().count() == 0 {
            continue;
        }

        let mut families: Vec<String> = Vec::new();
        for face in probe_db.faces() {
            for (name, _) in &face.families {
                if !name.is_empty() && !families.contains(name) {
                    families.push(name.clone());
                }
            }
        }
        if families.is_empty() {
            continue;
        }

        let mut c_db = fontdb::Database::new();
        c_db.load_font_data(slice.clone());
        if c_db.faces().count() == 0 {
            continue;
        }
        let mut c_fs = FontSystem::new_with_locale_and_db(String::from("en-US"), c_db);

        let shared_db = Arc::new(probe_db);
        let mut slice_usable = false;
        for family in &families {
            let escaped = escape_xml(family);
            let probe_svg = format!(
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"512\" height=\"48\"><text x=\"4\" y=\"32\" font-size=\"18\" font-family=\"{escaped}\">{PROBE_TEXT}</text></svg>"
            );
            let opt = usvg::Options {
                font_family: family.clone(),
                fontdb: Arc::clone(&shared_db),
                ..usvg::Options::default()
            };
            if let Ok(tree) = usvg::Tree::from_str(&probe_svg, &opt) {
                let bb = tree.root().bounding_box();
                let usvg_w = f64::from(bb.width());
                let usvg_h = f64::from(bb.height());
                if usvg_w <= 0.0 || usvg_h <= 0.0 {
                    continue;
                }
                let mut buf = Buffer::new(&mut c_fs, Metrics::new(18.0, 18.0 * 1.3));
                buf.set_size(None, None);
                buf.set_wrap(Wrap::None);
                let attrs = Attrs::new()
                    .family(Family::Name(family))
                    .weight(Weight::NORMAL);
                buf.set_text(PROBE_TEXT, &attrs, Shaping::Advanced, None);
                buf.shape_until_scroll(&mut c_fs, false);
                let cosmic_w = buf
                    .layout_runs()
                    .map(|r| f64::from(r.line_w))
                    .fold(0.0_f64, f64::max);
                if cosmic_w > 0.0 && usvg_w >= 0.65 * cosmic_w && usvg_w <= 1.30 * cosmic_w {
                    slice_usable = true;
                    if !verified_families.contains(family) {
                        verified_families.push(family.clone());
                    }
                }
            }
        }

        if slice_usable {
            verified_slices.push(slice.clone());
        }
    }

    if verified_slices.is_empty() || verified_families.is_empty() {
        return Err(FontError::NoUsableFonts(String::from(
            "font registry contains no font faces with usable glyph outlines",
        )));
    }

    let sans_family = if verified_families.iter().any(|f| f == "IBM Plex Sans") {
        String::from("IBM Plex Sans")
    } else {
        verified_families[0].clone()
    };
    let mono_family = if verified_families.iter().any(|f| f == "JetBrains Mono") {
        String::from("JetBrains Mono")
    } else {
        sans_family.clone()
    };

    Ok(VerifiedFonts {
        slices: verified_slices,
        sans_family,
        mono_family,
    })
}

/// Result of fixed fixture fitting. A false `fits` calls for an OVERFLOW diagnostic.
#[derive(Debug, Clone, PartialEq)]
pub struct FixtureFit {
    pub layout: TextLayout,
    pub font_size: f64,
    /// Total horizontal inset, both sides combined.
    pub padding: f64,
    pub fits: bool,
}

/// Deterministic glyph measurer backed by `cosmic-text` using only injected fonts.
pub struct TextMeasurer {
    font_system: FontSystem,
    sans_family: String,
    mono_family: String,
}

impl fmt::Debug for TextMeasurer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextMeasurer")
            .field("sans_family", &self.sans_family)
            .field("mono_family", &self.mono_family)
            .finish_non_exhaustive()
    }
}

impl TextMeasurer {
    /// Initializes a `FontSystem` populated exclusively from verified usable slices in `registry`.
    ///
    /// Returns [`FontError::NoUsableFonts`] when the registry is empty or contains no faces
    /// with usable glyph outlines.
    pub fn new(registry: &FontRegistry) -> Result<Self, FontError> {
        let verified = verify_font_registry(registry)?;
        let mut db = fontdb::Database::new();
        for font_bytes in verified.slices {
            db.load_font_data(font_bytes);
        }
        db.set_sans_serif_family(&verified.sans_family);
        db.set_monospace_family(&verified.mono_family);
        let font_system = FontSystem::new_with_locale_and_db(String::from("en-US"), db);
        Ok(Self {
            font_system,
            sans_family: verified.sans_family,
            mono_family: verified.mono_family,
        })
    }

    /// Shapes and lays out `text` using the resolved sans family (or mono family when `mono=true`),
    /// preserving explicit line breaks (`\r\n`, `\n`, `\r`) and soft wraps constrained by `max_width`.
    #[must_use]
    pub fn layout_text(
        &mut self,
        text: &str,
        font_size_px: f32,
        weight: u16,
        mono: bool,
        max_width: Option<f32>,
    ) -> TextLayout {
        self.layout_wrapped(
            text,
            font_size_px,
            weight,
            mono,
            max_width,
            Wrap::WordOrGlyph,
        )
    }

    /// Fit a semibold plan fixture title. Supply the full width and the height available
    /// after reserving any subtitle and vertical insets. Ordinary and wire layout are unchanged.
    #[must_use]
    pub fn fit_fixture_text(
        &mut self,
        text: &str,
        font_size: f64,
        width: f64,
        height: f64,
    ) -> FixtureFit {
        // Recover at most six pixels on either side. Never shrink by more than two px.
        let floor = (font_size - 2.0).max(9.0).min(font_size);
        let attempts = [
            (font_size, 16.0),
            (font_size, 10.0),
            (font_size, 4.0),
            ((font_size - 1.0).max(floor), 4.0),
            (floor, 4.0),
        ];
        let mut fallback = None;
        for wrap in [Wrap::Word, Wrap::WordOrGlyph] {
            for (size, padding) in attempts {
                let available = width - padding;
                if available <= 0.0 && padding > 4.0 {
                    continue;
                }
                let layout = self.layout_wrapped(
                    text,
                    size as f32,
                    600,
                    false,
                    Some(available as f32),
                    wrap,
                );
                let fits = size.is_finite()
                    && size > 0.0
                    && layout.width <= available + 1e-5
                    && layout.height <= height + 1e-5;
                let fit = FixtureFit {
                    layout,
                    font_size: size,
                    padding,
                    fits,
                };
                if fits {
                    return fit;
                }
                fallback = Some(fit);
            }
        }
        fallback.expect("last attempt always uses minimum padding")
    }

    fn layout_wrapped(
        &mut self,
        text: &str,
        font_size_px: f32,
        weight: u16,
        mono: bool,
        max_width: Option<f32>,
        wrap: Wrap,
    ) -> TextLayout {
        if text.is_empty() || !font_size_px.is_finite() || font_size_px <= 0.0 {
            return TextLayout::default();
        }

        let line_height = font_size_px * 1.3;
        let metrics = Metrics::new(font_size_px, line_height);
        let mut buffer = Buffer::new_empty(metrics);
        let eff_max_width = max_width.filter(|w| w.is_finite() && *w > 0.0);
        let wrap = if eff_max_width.is_some() {
            wrap
        } else {
            Wrap::None
        };
        buffer.set_wrap(wrap);
        buffer.set_size(eff_max_width, None);

        let family = if mono {
            Family::Name(&self.mono_family)
        } else {
            Family::Name(&self.sans_family)
        };
        let attrs = Attrs::new().family(family).weight(Weight(weight));

        buffer.set_text(text, &attrs, Shaping::Advanced, None);
        buffer.shape_until_scroll(&mut self.font_system, false);

        let mut lines = Vec::new();
        let mut max_w = 0.0_f64;
        for run in buffer.layout_runs() {
            max_w = max_w.max(f64::from(run.line_w));
            let line_text = if run.glyphs.is_empty() {
                String::new()
            } else {
                let start = run.glyphs.iter().map(|g| g.start).min().unwrap_or(0);
                let end = run.glyphs.iter().map(|g| g.end).max().unwrap_or(0);
                if start <= end
                    && run.text.is_char_boundary(start)
                    && run.text.is_char_boundary(end)
                {
                    run.text[start..end].trim_end().to_owned()
                } else {
                    run.text.trim_end().to_owned()
                }
            };
            lines.push(line_text);
        }

        let line_height_f64 = f64::from(line_height);
        let height = (lines.len() as f64) * line_height_f64;
        TextLayout {
            lines,
            width: max_w,
            height,
            line_height: line_height_f64,
        }
    }

    /// Shapes and measures `text` using `IBM Plex Sans` (or `JetBrains Mono` when `mono=true`).
    #[must_use]
    pub fn measure_text(
        &mut self,
        text: &str,
        font_size_px: f32,
        bold: bool,
        mono: bool,
        max_width: Option<f32>,
    ) -> TextMetrics {
        let weight = if bold {
            Weight::BOLD.0
        } else {
            Weight::NORMAL.0
        };
        let layout = self.layout_text(text, font_size_px, weight, mono, max_width);
        TextMetrics {
            width: layout.width,
            height: layout.height,
            line_count: layout.lines.len(),
        }
    }
}
