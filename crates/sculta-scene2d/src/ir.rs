//! Typed narrow-waist 2D Semantic Scene IR shared by compilers, linters, and renderers.

use std::collections::{BTreeMap, BTreeSet};

use sculta_core::lint::Rect2D;
use serde::{Deserialize, Serialize};

use crate::provenance::SourceProvenance;
use crate::theme::{ThemeId, ThemeTokens};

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
    /// Architectural service or compute component (`arch`).
    Service,
    /// Persistent data store or database (`arch`).
    Store,
    /// Message broker or queue (`arch`).
    Queue,
    /// External human or system actor (`arch`).
    Actor,
    /// Enclosed architectural room container (`plan`).
    Room,
    /// Circulation corridor container (`plan`).
    Corridor,
    /// Solid structural wall (`plan`).
    Wall,
    /// Architectural fixture footprint (`plan`).
    Fixture,
    /// Wireframe viewport screen container (`wire`).
    Screen,
    /// Wireframe header bar (`wire`).
    Header,
    /// Wireframe navigation strip (`wire`).
    Nav,
    /// Wireframe form input field (`wire`).
    FormField,
    /// Wireframe action button (`wire`).
    Btn,
    /// Wireframe modal dialog container (`wire`).
    Modal,
    /// Imported 3D-to-2D projection anchor container (`cad2d`).
    Projection,
}

impl NodeKind {
    /// Returns `true` for container kinds (`group`, `zone`, `room`, `corridor`, `screen`, `modal`)
    /// that may enclose child nodes.
    #[must_use]
    pub const fn is_container(self) -> bool {
        matches!(
            self,
            Self::Group | Self::Zone | Self::Room | Self::Corridor | Self::Screen | Self::Modal
        )
    }

    /// Returns `true` when this node kind defaults to a dashed border (`group` and `zone`).
    ///
    /// Architectural (`room`, `corridor`) and wireframe (`screen`, `modal`) containers default to
    /// crisp solid borders while still honoring explicit `dashed = true` overrides.
    #[must_use]
    pub const fn default_dashed(self) -> bool {
        matches!(self, Self::Group | Self::Zone)
    }

    /// Returns the default fill RGB color for this node kind under `tokens`.
    #[must_use]
    pub const fn default_fill(self, tokens: ThemeTokens) -> [u8; 3] {
        match self {
            Self::Group | Self::Zone | Self::Room | Self::Corridor | Self::Screen | Self::Modal => {
                tokens.zone_fill
            }
            Self::Callout => tokens.callout_fill,
            Self::Wall => tokens.primary_ink,
            Self::Btn => tokens.accent_soft,
            Self::Projection => tokens.background,
            Self::Box
            | Self::Node
            | Self::Service
            | Self::Store
            | Self::Queue
            | Self::Actor
            | Self::Fixture
            | Self::Header
            | Self::Nav
            | Self::FormField => tokens.surface,
        }
    }

    /// Returns the default stroke RGB color for this node kind under `tokens`.
    #[must_use]
    pub const fn default_stroke(self, tokens: ThemeTokens) -> [u8; 3] {
        match self {
            Self::Group | Self::Zone | Self::Room | Self::Corridor | Self::Screen | Self::Modal => {
                tokens.zone_stroke
            }
            Self::Callout => tokens.callout_stroke,
            Self::Btn => tokens.accent,
            Self::Box
            | Self::Node
            | Self::Service
            | Self::Store
            | Self::Queue
            | Self::Actor
            | Self::Wall
            | Self::Fixture
            | Self::Header
            | Self::Nav
            | Self::FormField
            | Self::Projection => tokens.border,
        }
    }

    /// Returns the default corner radius for this node kind under `tokens`.
    #[must_use]
    pub const fn default_radius(self, tokens: ThemeTokens) -> f64 {
        match self {
            Self::Room | Self::Corridor | Self::Wall | Self::Projection => 0.0,
            Self::Group | Self::Zone | Self::Screen | Self::Modal => tokens.zone_radius,
            Self::Box
            | Self::Node
            | Self::Callout
            | Self::Service
            | Self::Store
            | Self::Queue
            | Self::Actor
            | Self::Fixture
            | Self::Header
            | Self::Nav
            | Self::FormField
            | Self::Btn => tokens.node_radius,
        }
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
            Self::Service => "service",
            Self::Store => "store",
            Self::Queue => "queue",
            Self::Actor => "actor",
            Self::Room => "room",
            Self::Corridor => "corridor",
            Self::Wall => "wall",
            Self::Fixture => "fixture",
            Self::Screen => "screen",
            Self::Header => "header",
            Self::Nav => "nav",
            Self::FormField => "form_field",
            Self::Btn => "btn",
            Self::Modal => "modal",
            Self::Projection => "projection",
        }
    }
}

/// Kind of CAD/architectural [`SceneGraphic::Dimension`] annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DimensionKind {
    /// Linear point-to-point dimension with extension lines.
    #[default]
    Linear,
    /// Radial dimension from center (`p0`) to circumference (`p1`).
    Radial,
    /// Diametric dimension between opposite circumference points (`p0` and `p1`, `|p1 - p0| = 2r`).
    Diameter,
}

impl DimensionKind {
    /// Returns the canonical snake_case name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Radial => "radial",
            Self::Diameter => "diameter",
        }
    }
}

/// Horizontal text alignment anchor for [`SceneGraphic::Text`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextAnchor {
    /// Left-aligned (`start`).
    #[default]
    Start,
    /// Center-aligned (`middle`).
    Middle,
    /// Right-aligned (`end`).
    End,
}

impl TextAnchor {
    /// Returns the canonical SVG `text-anchor` value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Middle => "middle",
            Self::End => "end",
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

/// Optional resolved presentation. All coordinates are relative to the node's top left.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NodePresentation {
    /// First title baseline (default is [12, font_size + 7]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header_origin: Option<[f64; 2]>,
    /// Guarded title and subtitle ink, one rectangle per nonblank line, excluding chrome.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub header_ink: Vec<Rect2D>,
    /// Resolved button treatment. Colors live on the node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub button_variant: Option<ButtonVariant>,
    /// Disabled controls retain their target and focus geometry.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disabled: bool,
    /// Omitted modals retain the historical close affordance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dismissible: Option<bool>,
    /// Separate star when the inline required marker cannot fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_marker: Option<RequiredMarker>,
}

impl NodePresentation {
    fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Recognized wire button variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ButtonVariant {
    Primary,
    Secondary,
    Danger,
}

/// Position and measured bounds of a corner star in node-local coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RequiredMarker {
    /// Left-aligned baseline.
    pub pos: [f64; 2],
    pub font_size: f64,
    pub ink: Rect2D,
}

/// Positioned node or container within a [`Scene2D`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneNode {
    /// Additional layout and styling facts, omitted on undecorated nodes.
    #[serde(default, skip_serializing_if = "NodePresentation::is_empty")]
    pub presentation: NodePresentation,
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

/// Vector, architectural, and CAD graphic primitive in render space (`px`/`pt`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SceneGraphic {
    /// Straight line segment between `p0` and `p1`.
    Line {
        /// Unique graphic identifier.
        id: String,
        /// Target CAD/export layer name (e.g., `"WALLS"`, `"CENTERLINE"`, `"PROJECTION"`).
        layer: String,
        /// Start point in render coordinates.
        p0: [f64; 2],
        /// End point in render coordinates.
        p1: [f64; 2],
        /// Stroke RGB color.
        stroke: [u8; 3],
        /// Stroke width in render units.
        stroke_width: f64,
        /// Stroke dash style.
        #[serde(default)]
        style: StrokeStyle,
        /// Originating source provenance.
        #[serde(default)]
        provenance: SourceProvenance,
    },
    /// Open or closed multi-vertex polyline.
    Polyline {
        /// Unique graphic identifier.
        id: String,
        /// Target CAD/export layer name.
        layer: String,
        /// Ordered vertices in render coordinates.
        points: Vec<[f64; 2]>,
        /// Whether the final vertex closes back to the first vertex.
        #[serde(default)]
        closed: bool,
        /// Stroke RGB color.
        stroke: [u8; 3],
        /// Optional interior fill RGB color.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fill: Option<[u8; 3]>,
        /// Stroke width in render units.
        stroke_width: f64,
        /// Stroke dash style.
        #[serde(default)]
        style: StrokeStyle,
        /// Originating source provenance.
        #[serde(default)]
        provenance: SourceProvenance,
    },
    /// Circular arc centered at `center` with `radius` and degree angles in render space
    /// (`0°` = +X, `90°` = +Y down).
    Arc {
        /// Unique graphic identifier.
        id: String,
        /// Target CAD/export layer name.
        layer: String,
        /// Center point in render coordinates.
        center: [f64; 2],
        /// Arc radius in render units.
        radius: f64,
        /// Start angle in degrees in render space (`0°` = +X, `90°` = +Y down).
        start_deg: f64,
        /// End angle in degrees in render space (`0°` = +X, `90°` = +Y down).
        end_deg: f64,
        /// Sweep direction in screen coordinates: `false` = clockwise (increasing render angle),
        /// `true` = counter-clockwise (decreasing render angle).
        #[serde(default)]
        ccw: bool,
        /// Stroke RGB color.
        stroke: [u8; 3],
        /// Stroke width in render units.
        stroke_width: f64,
        /// Stroke dash style.
        #[serde(default)]
        style: StrokeStyle,
        /// Originating source provenance.
        #[serde(default)]
        provenance: SourceProvenance,
    },
    /// Full circle centered at `center` with `radius`.
    Circle {
        /// Unique graphic identifier.
        id: String,
        /// Target CAD/export layer name.
        layer: String,
        /// Center point in render coordinates.
        center: [f64; 2],
        /// Circle radius in render units.
        radius: f64,
        /// Stroke RGB color.
        stroke: [u8; 3],
        /// Optional interior fill RGB color.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fill: Option<[u8; 3]>,
        /// Stroke width in render units.
        stroke_width: f64,
        /// Stroke dash style.
        #[serde(default)]
        style: StrokeStyle,
        /// Originating source provenance.
        #[serde(default)]
        provenance: SourceProvenance,
    },
    /// Linear, radial, or diametric CAD/architectural dimension annotation.
    Dimension {
        /// Unique graphic identifier.
        id: String,
        /// Target CAD/export layer name.
        layer: String,
        /// Linear, radial, or diametric dimension style.
        kind: DimensionKind,
        /// First measured point (`Linear`), center (`Radial`), or first circumference point (`Diameter`) in render coordinates.
        p0: [f64; 2],
        /// Second measured point (`Linear`), circumference point (`Radial`), or opposite circumference point (`Diameter`) in render coordinates.
        p1: [f64; 2],
        /// Perpendicular dimension-line offset (`Linear`) or leader extension (`Radial`/`Diameter`) in render units.
        offset: f64,
        /// Nonblank line ink relative to the unrotated first baseline (middle anchor).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        label_ink: Vec<Rect2D>,
        /// Formatted measurement text.
        label: String,
        /// Extension/dimension line stroke RGB color.
        stroke: [u8; 3],
        /// Label text RGB color.
        text_color: [u8; 3],
        /// Label font size in render units.
        font_size: f64,
        /// Stroke width in render units.
        stroke_width: f64,
        /// Originating source provenance.
        #[serde(default)]
        provenance: SourceProvenance,
    },
    /// Standalone single-line or multiline vector/CAD text annotation.
    Text {
        /// Unique graphic identifier.
        id: String,
        /// Target CAD/export layer name.
        layer: String,
        /// Anchor point in render coordinates.
        pos: [f64; 2],
        /// Display text (multiline when containing line breaks).
        text: String,
        /// Font size in render units.
        font_size: f64,
        /// Foreground text RGB color.
        color: [u8; 3],
        /// Horizontal text alignment anchor.
        #[serde(default)]
        anchor: TextAnchor,
        /// Clockwise rotation angle in degrees in render space.
        #[serde(default)]
        rotation_deg: f64,
        /// Whether to render using the monospace font stack.
        #[serde(default)]
        monospace: bool,
        /// Originating source provenance.
        #[serde(default)]
        provenance: SourceProvenance,
    },
}

impl SceneGraphic {
    /// Returns the unique graphic identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Self::Line { id, .. }
            | Self::Polyline { id, .. }
            | Self::Arc { id, .. }
            | Self::Circle { id, .. }
            | Self::Dimension { id, .. }
            | Self::Text { id, .. } => id,
        }
    }

    /// Returns the target CAD/export layer name.
    #[must_use]
    pub fn layer(&self) -> &str {
        match self {
            Self::Line { layer, .. }
            | Self::Polyline { layer, .. }
            | Self::Arc { layer, .. }
            | Self::Circle { layer, .. }
            | Self::Dimension { layer, .. }
            | Self::Text { layer, .. } => layer,
        }
    }

    /// Returns the originating source provenance.
    #[must_use]
    pub const fn provenance(&self) -> &SourceProvenance {
        match self {
            Self::Line { provenance, .. }
            | Self::Polyline { provenance, .. }
            | Self::Arc { provenance, .. }
            | Self::Circle { provenance, .. }
            | Self::Dimension { provenance, .. }
            | Self::Text { provenance, .. } => provenance,
        }
    }
}

/// Default render-space-per-world-unit scale (`1.0` for `"px"` and `"pt"`).
#[must_use]
pub const fn default_unit_scale() -> f64 {
    1.0
}

/// Complete resolved 2D semantic scene ready for linting, SVG/DXF emission, and PNG proof rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scene2D {
    /// Coordinate unit string (`"px"`, `"pt"`, `"mm"`, `"m"`, or `"in"`).
    pub units: String,
    /// Render-space units per declared world unit (`1.0` for `"px"`/`"pt"`).
    #[serde(default = "default_unit_scale")]
    pub unit_scale: f64,
    /// Optional world-unit offset `[ox, oy]` subtracted by DXF projection so
    /// render-space `[(wx + ox) * s, H - (wy + oy) * s]` round-trips to exact `[wx, wy]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_origin: Option<[f64; 2]>,
    /// Artboard width in render space (`px` or `pt`).
    pub width: f64,
    /// Artboard height in render space (`px` or `pt`).
    pub height: f64,
    /// Outer safe-zone margin inside the artboard in render space.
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
    /// All vector, architectural, and CAD graphic primitives in render space.
    #[serde(default)]
    pub graphics: Vec<SceneGraphic>,
}

impl Scene2D {
    /// Returns the effective positive finite world scale (`render_units / world_units`),
    /// falling back to `1.0` if `unit_scale` is non-finite or non-positive.
    #[must_use]
    pub fn world_scale(&self) -> f64 {
        if self.unit_scale.is_finite() && self.unit_scale > 0.0 {
            self.unit_scale
        } else {
            1.0
        }
    }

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
