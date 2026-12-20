//! Typed narrow-waist 2D Semantic Scene IR shared by compilers, linters, and renderers.

use std::collections::{BTreeMap, BTreeSet};

use sculta_core::lint::Rect2D;
use serde::{Deserialize, Serialize};

use crate::provenance::SourceProvenance;
use crate::theme::ThemeId;

/// Semantic kind of a [`SceneNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    /// Generic rectangular container box.
    Box,
    /// Primary architectural/system node.
    Node,
    /// Lightweight grouping container.
    Group,
    /// Named boundary/region container.
    Zone,
    /// Annotation callout box.
    Callout,
}

impl NodeKind {
    /// Returns `true` for container kinds (`group`, `zone`) that may enclose child nodes.
    #[must_use]
    pub const fn is_container(self) -> bool {
        matches!(self, Self::Group | Self::Zone)
    }

    /// Returns the canonical snake_case name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Node => "node",
            Self::Group => "group",
            Self::Zone => "zone",
            Self::Callout => "callout",
        }
    }
}

/// Semantic role of a [`SceneEdge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeRole {
    /// Undirected or neutral association.
    #[default]
    Assoc,
    /// Directed data/material/control flow.
    Flow,
    /// Directed causal relationship.
    Causal,
}

impl EdgeRole {
    /// Returns the canonical snake_case name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Assoc => "assoc",
            Self::Flow => "flow",
            Self::Causal => "causal",
        }
    }
}

/// Line dash style for a [`SceneEdge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrokeStyle {
    /// Continuous solid stroke.
    #[default]
    Solid,
    /// Dashed stroke pattern.
    Dashed,
    /// Dotted stroke pattern.
    Dotted,
}

impl StrokeStyle {
    /// Returns the canonical snake_case name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Solid => "solid",
            Self::Dashed => "dashed",
            Self::Dotted => "dotted",
        }
    }
}

/// Positioned node or container within a [`Scene2D`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneNode {
    /// Unique node identifier.
    pub id: String,
    /// Semantic node classification.
    pub kind: NodeKind,
    /// Primary display label.
    pub label: String,
    /// Optional secondary sublabel (rendered in monospace/muted ink).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sublabel: Option<String>,
    /// Axis-aligned bounding rectangle in scene coordinates.
    pub rect: Rect2D,
    /// Optional enclosing container node identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    /// Paint order layer index (lower renders behind higher).
    pub z_order: i32,
    /// Fill RGB color.
    pub fill: [u8; 3],
    /// Border stroke RGB color.
    pub stroke: [u8; 3],
    /// Label text RGB color.
    pub text_color: [u8; 3],
    /// Label font size in user units.
    pub font_size: f64,
    /// Corner radius in user units.
    pub radius: f64,
    /// Whether the node border is dashed.
    pub dashed: bool,
    /// Named connection ports in scene coordinates.
    #[serde(default)]
    pub ports: BTreeMap<String, [f64; 2]>,
    /// Originating source provenance.
    #[serde(default)]
    pub provenance: SourceProvenance,
}

/// Routed connector edge between two [`SceneNode`] ports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneEdge {
    /// Unique edge identifier.
    pub id: String,
    /// Source node identifier.
    pub source_id: String,
    /// Source port name (e.g., `"east"`).
    pub source_port: String,
    /// Target node identifier.
    pub target_id: String,
    /// Target port name (e.g., `"west"`).
    pub target_port: String,
    /// Ordered polyline vertices in scene coordinates.
    pub points: Vec<[f64; 2]>,
    /// Optional edge label text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Optional placed bounding rectangle for the edge label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_rect: Option<Rect2D>,
    /// Semantic edge role.
    pub role: EdgeRole,
    /// Stroke dash style.
    pub style: StrokeStyle,
    /// Whether arrowheads appear on both ends.
    pub bidirectional: bool,
    /// Stroke RGB color.
    pub stroke: [u8; 3],
    /// Originating source provenance.
    #[serde(default)]
    pub provenance: SourceProvenance,
}

/// Standalone placed label (e.g., edge labels or annotations) rendered above geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneLabel {
    /// Unique label identifier.
    pub id: String,
    /// Identifier of the owning node or edge.
    pub owner_id: String,
    /// Display text.
    pub text: String,
    /// Bounding rectangle in scene coordinates.
    pub rect: Rect2D,
    /// Foreground text RGB color.
    pub color: [u8; 3],
    /// Background pill/halo RGB color used for legibility and contrast checks.
    pub bg_color: [u8; 3],
    /// Font size in user units.
    pub font_size: f64,
    /// Originating source provenance.
    #[serde(default)]
    pub provenance: SourceProvenance,
}

/// Complete resolved 2D semantic scene ready for linting, SVG emission, and PNG proof rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scene2D {
    /// Coordinate unit string (e.g., `"px"`, `"pt"`).
    pub units: String,
    /// Artboard width in `units`.
    pub width: f64,
    /// Artboard height in `units`.
    pub height: f64,
    /// Outer safe-zone margin inside the artboard.
    pub canvas_pad: f64,
    /// Active Layer 3 theme identifier.
    pub theme: ThemeId,
    /// Optional document/figure title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// All scene nodes and containers.
    #[serde(default)]
    pub nodes: Vec<SceneNode>,
    /// All routed edges.
    #[serde(default)]
    pub edges: Vec<SceneEdge>,
    /// All standalone placed labels.
    #[serde(default)]
    pub labels: Vec<SceneLabel>,
}

impl Scene2D {
    /// Returns `true` when `ancestor_id` is a strict parent/ancestor of `descendant_id`.
    ///
    /// Guards against malformed cyclic `parent_id` chains via a visited set.
    #[must_use]
    pub fn is_ancestor(&self, ancestor_id: &str, descendant_id: &str) -> bool {
        if ancestor_id == descendant_id {
            return false;
        }
        let parent_map: BTreeMap<&str, &str> = self
            .nodes
            .iter()
            .filter_map(|n| n.parent_id.as_deref().map(|p| (n.id.as_str(), p)))
            .collect();

        let mut visited = BTreeSet::new();
        visited.insert(descendant_id);
        let mut cursor = descendant_id;

        while let Some(&parent) = parent_map.get(cursor) {
            if parent == ancestor_id {
                return true;
            }
            if !visited.insert(parent) {
                return false;
            }
            cursor = parent;
        }

        false
    }
}
