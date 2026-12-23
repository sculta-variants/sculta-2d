//! Day-1 Layer 3 craft-floor themes and design tokens for `Sculta-2D`.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

/// Supported built-in Layer 3 themes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThemeId {
    /// Crisp white/slate drafting paper theme.
    #[default]
    CleanLight,
    /// High-contrast deep slate dark theme.
    CleanDark,
    /// Diazo blueprint technical theme with drafting grid.
    Blueprint,
}

impl ThemeId {
    /// Parses a kebab-case theme identifier string.
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "clean-light" => Some(Self::CleanLight),
            "clean-dark" => Some(Self::CleanDark),
            "blueprint" => Some(Self::Blueprint),
            _ => None,
        }
    }

    /// Returns the canonical kebab-case theme name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CleanLight => "clean-light",
            Self::CleanDark => "clean-dark",
            Self::Blueprint => "blueprint",
        }
    }
}

/// Complete palette and typographic/spacing token set for a [`ThemeId`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThemeTokens {
    /// Canvas background color (RGB).
    pub background: [u8; 3],
    /// Primary node surface fill color (RGB).
    pub surface: [u8; 3],
    /// Secondary/alternate node surface fill color (RGB).
    pub surface_alt: [u8; 3],
    /// Zone/group container fill color (RGB).
    pub zone_fill: [u8; 3],
    /// Zone/group container border stroke color (RGB).
    pub zone_stroke: [u8; 3],
    /// Primary foreground ink color (RGB).
    pub primary_ink: [u8; 3],
    /// Secondary muted text color (RGB).
    pub muted_ink: [u8; 3],
    /// Theme accent color (RGB).
    pub accent: [u8; 3],
    /// Soft accent wash color (RGB).
    pub accent_soft: [u8; 3],
    /// Default solid node border color (RGB).
    pub border: [u8; 3],
    /// Connector/edge stroke color (RGB).
    pub edge_stroke: [u8; 3],
    /// Callout box fill color (RGB).
    pub callout_fill: [u8; 3],
    /// Callout box stroke color (RGB).
    pub callout_stroke: [u8; 3],
    /// Diagram title font size (pt/px user units).
    pub title_pt: f64,
    /// Primary node label font size.
    pub label_pt: f64,
    /// Edge label font size.
    pub edge_label_pt: f64,
    /// Zone/group header label font size.
    pub zone_label_pt: f64,
    /// Monospace sublabel/code font size.
    pub mono_pt: f64,
    /// Corner radius for solid nodes and callouts.
    pub node_radius: f64,
    /// Corner radius for zone/group containers.
    pub zone_radius: f64,
    /// Default stroke width for solid nodes and edges.
    pub stroke_width: f64,
    /// Stroke width for zone/group container outlines.
    pub zone_stroke_width: f64,
    /// Horizontal inner padding for nodes.
    pub pad_x: f64,
    /// Vertical inner padding for nodes.
    pub pad_y: f64,
    /// Inner padding around child items inside zones/groups.
    pub zone_pad: f64,
    /// Top header band height reserved for zone/group titles.
    pub zone_header_h: f64,
    /// Default outer canvas margin/safe-zone padding.
    pub canvas_pad: f64,
}

impl ThemeTokens {
    /// Returns the token table for `id`.
    #[must_use]
    pub const fn for_theme(id: ThemeId) -> Self {
        match id {
            ThemeId::CleanLight => Self {
                background: [255, 255, 255],    // #FFFFFF
                surface: [248, 250, 252],       // #F8FAFC
                surface_alt: [241, 245, 249],   // #F1F5F9
                zone_fill: [241, 245, 249],     // #F1F5F9
                zone_stroke: [148, 163, 184],   // #94A3B8
                primary_ink: [15, 23, 42],      // #0F172A
                muted_ink: [71, 85, 105],       // #475569
                accent: [29, 78, 216],          // #1D4ED8
                accent_soft: [219, 234, 254],   // #DBEAFE
                border: [148, 163, 184],        // #94A3B8
                edge_stroke: [51, 65, 85],      // #334155
                callout_fill: [239, 246, 255],  // #EFF6FF
                callout_stroke: [59, 130, 246], // #3B82F6
                title_pt: 18.0,
                label_pt: 12.0,
                edge_label_pt: 10.0,
                zone_label_pt: 11.0,
                mono_pt: 10.5,
                node_radius: 6.0,
                zone_radius: 10.0,
                stroke_width: 1.5,
                zone_stroke_width: 1.25,
                pad_x: 16.0,
                pad_y: 12.0,
                zone_pad: 20.0,
                zone_header_h: 28.0,
                canvas_pad: 24.0,
            },
            ThemeId::CleanDark => Self {
                background: [15, 23, 42],       // #0F172A
                surface: [30, 41, 59],          // #1E293B
                surface_alt: [51, 65, 85],      // #334155
                zone_fill: [23, 34, 52],        // #172234
                zone_stroke: [100, 116, 139],   // #64748B
                primary_ink: [248, 250, 252],   // #F8FAFC
                muted_ink: [203, 213, 225],     // #CBD5E1
                accent: [96, 165, 250],         // #60A5FA
                accent_soft: [30, 58, 138],     // #1E3A8A
                border: [100, 116, 139],        // #64748B
                edge_stroke: [148, 163, 184],   // #94A3B8
                callout_fill: [23, 37, 84],     // #172554
                callout_stroke: [96, 165, 250], // #60A5FA
                title_pt: 18.0,
                label_pt: 12.0,
                edge_label_pt: 10.0,
                zone_label_pt: 11.0,
                mono_pt: 10.5,
                node_radius: 6.0,
                zone_radius: 10.0,
                stroke_width: 1.5,
                zone_stroke_width: 1.25,
                pad_x: 16.0,
                pad_y: 12.0,
                zone_pad: 20.0,
                zone_header_h: 28.0,
                canvas_pad: 24.0,
            },
            ThemeId::Blueprint => Self {
                background: [13, 45, 83],        // #0D2D53
                surface: [19, 58, 104],          // #133A68
                surface_alt: [26, 72, 126],      // #1A487E
                zone_fill: [15, 50, 91],         // #0F325B
                zone_stroke: [125, 211, 252],    // #7DD3FC
                primary_ink: [241, 245, 249],    // #F1F5F9
                muted_ink: [203, 213, 225],      // #CBD5E1
                accent: [125, 211, 252],         // #7DD3FC
                accent_soft: [28, 78, 128],      // #1C4E80
                border: [147, 197, 253],         // #93C5FD
                edge_stroke: [186, 230, 253],    // #BAE6FD
                callout_fill: [11, 36, 68],      // #0B2444
                callout_stroke: [125, 211, 252], // #7DD3FC
                title_pt: 18.0,
                label_pt: 12.0,
                edge_label_pt: 10.0,
                zone_label_pt: 11.0,
                mono_pt: 10.5,
                node_radius: 4.0,
                zone_radius: 6.0,
                stroke_width: 1.5,
                zone_stroke_width: 1.25,
                pad_x: 16.0,
                pad_y: 12.0,
                zone_pad: 20.0,
                zone_header_h: 28.0,
                canvas_pad: 24.0,
            },
        }
    }
}

/// Formats an 8-bit RGB triplet as a lowercase `#rrggbb` hex color string.
#[must_use]
pub fn hex_rgb(rgb: [u8; 3]) -> String {
    let mut out = String::with_capacity(7);
    let _ = write!(out, "#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2]);
    out
}

impl crate::SceneNode {
    /// Resolve semantic wire styling into the actual scene paint before lint and export.
    /// Unknown variants retain the normal button treatment.
    pub fn set_button_style(&mut self, tokens: ThemeTokens, variant: Option<&str>, disabled: bool) {
        use crate::ButtonVariant;
        if self.kind != crate::NodeKind::Btn {
            return;
        }
        let variant = match variant {
            Some("primary") => Some(ButtonVariant::Primary),
            Some("secondary") => Some(ButtonVariant::Secondary),
            Some("danger") => Some(ButtonVariant::Danger),
            _ => None,
        };
        self.presentation.button_variant = variant;
        self.presentation.disabled = disabled;
        // Invert foreground and background for a solid action on a dark canvas.
        let light = tokens.background[0] > 128;
        let danger = if light {
            [171, 29, 52]
        } else {
            [255, 158, 163]
        };
        (self.fill, self.stroke, self.text_color) = if disabled {
            (tokens.surface_alt, tokens.muted_ink, tokens.muted_ink)
        } else {
            match variant {
                Some(ButtonVariant::Primary) => (tokens.accent, tokens.accent, tokens.background),
                Some(ButtonVariant::Secondary) => {
                    (tokens.surface, tokens.accent, tokens.primary_ink)
                }
                Some(ButtonVariant::Danger) => (danger, danger, tokens.background),
                None => (tokens.accent_soft, tokens.accent, tokens.primary_ink),
            }
        };
    }
}
