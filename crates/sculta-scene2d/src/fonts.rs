//! Injected OFL font registry and deterministic `cosmic-text` measurement.
//!
//! Never performs system font discovery; works identically on native and `wasm32`.

use std::error::Error;
use std::fmt;

use cosmic_text::{Attrs, Buffer, Family, FontSystem, Metrics, Shaping, Weight, Wrap, fontdb};
use serde::{Deserialize, Serialize};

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

/// Deterministic glyph measurer backed by `cosmic-text` using only injected fonts.
pub struct TextMeasurer {
    font_system: FontSystem,
}

impl fmt::Debug for TextMeasurer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextMeasurer").finish_non_exhaustive()
    }
}

impl TextMeasurer {
    /// Initializes a `FontSystem` populated exclusively from `registry.slices()`.
    ///
    /// Returns [`FontError::NoUsableFonts`] before constructing `FontSystem` when the
    /// registry is empty or contains no parseable font faces.
    pub fn new(registry: &FontRegistry) -> Result<Self, FontError> {
        let mut db = fontdb::Database::new();
        for font_bytes in registry.slices() {
            db.load_font_data(font_bytes.clone());
        }
        if db.faces().count() == 0 {
            return Err(FontError::NoUsableFonts(String::from(
                "font registry contains no parseable font faces",
            )));
        }
        let font_system = FontSystem::new_with_locale_and_db(String::from("en-US"), db);
        Ok(Self { font_system })
    }

    /// Shapes and lays out `text` using `IBM Plex Sans` (or `JetBrains Mono` when `mono=true`),
    /// preserving explicit `\n` breaks and soft wraps constrained by `max_width`.
    #[must_use]
    pub fn layout_text(
        &mut self,
        text: &str,
        font_size_px: f32,
        weight: u16,
        mono: bool,
        max_width: Option<f32>,
    ) -> TextLayout {
        if text.is_empty() || !font_size_px.is_finite() || font_size_px <= 0.0 {
            return TextLayout::default();
        }

        let line_height = font_size_px * 1.3;
        let metrics = Metrics::new(font_size_px, line_height);
        let mut buffer = Buffer::new_empty(metrics);
        let eff_max_width = max_width.filter(|w| w.is_finite() && *w > 0.0);
        let wrap = if eff_max_width.is_some() {
            Wrap::WordOrGlyph
        } else {
            Wrap::None
        };
        buffer.set_wrap(wrap);
        buffer.set_size(eff_max_width, None);

        let family = if mono {
            Family::Name("JetBrains Mono")
        } else {
            Family::Name("IBM Plex Sans")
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
