//! Injected OFL font registry and deterministic `cosmic-text` measurement.
//!
//! Never performs system font discovery; works identically on native and `wasm32`.

use std::fmt;

use cosmic_text::{Attrs, Buffer, Family, FontSystem, Metrics, Shaping, Weight, Wrap, fontdb};
use serde::{Deserialize, Serialize};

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
    #[must_use]
    pub fn new(registry: &FontRegistry) -> Self {
        let mut db = fontdb::Database::new();
        for font_bytes in registry.slices() {
            db.load_font_data(font_bytes.clone());
        }
        let font_system = FontSystem::new_with_locale_and_db(String::from("en-US"), db);
        Self { font_system }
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
        if text.is_empty() || !font_size_px.is_finite() || font_size_px <= 0.0 {
            return TextMetrics::default();
        }

        let line_height = font_size_px * 1.3;
        let metrics = Metrics::new(font_size_px, line_height);
        let mut buffer = Buffer::new_empty(metrics);
        let wrap = if max_width.is_some() {
            Wrap::WordOrGlyph
        } else {
            Wrap::None
        };
        buffer.set_wrap(wrap);
        buffer.set_size(max_width, None);

        let family = if mono {
            Family::Name("JetBrains Mono")
        } else {
            Family::Name("IBM Plex Sans")
        };
        let weight = if bold { Weight::BOLD } else { Weight::NORMAL };
        let attrs = Attrs::new().family(family).weight(weight);

        buffer.set_text(text, &attrs, Shaping::Advanced, None);
        buffer.shape_until_scroll(&mut self.font_system, false);

        let mut max_w = 0.0_f64;
        let mut line_count = 0_usize;
        for run in buffer.layout_runs() {
            max_w = max_w.max(f64::from(run.line_w));
            line_count += 1;
        }

        TextMetrics {
            width: max_w,
            height: (line_count as f64) * f64::from(line_height),
            line_count,
        }
    }
}
