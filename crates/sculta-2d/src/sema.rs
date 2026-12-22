//! Static Type-1 semantic analysis for Sculta-Pipe 2D v0.2.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use sculta_scene2d::{EdgeRole, NodeKind, SourceProvenance, SourceSpan, StrokeStyle, ThemeId};
use serde::{Deserialize, Serialize};

use crate::ast::{
    Arg, Decl, Directive, EdgeStmt, Endpoint, ItemStmt, PipeCall, Program, Stmt, Value,
};

const KNOWN_PORTS: &[&str] = &["north", "south", "east", "west", "center"];
const VALID_SHEETS: &[&str] = &["A4", "A3", "Letter"];
const VALID_SCALES: &[&str] = &["1:1", "1:2", "1:5", "2:1"];
const MIN_EXTENT: f64 = 1e-3;
const MAX_LAYOUT_COORD: f64 = 1e8;
const MAX_FONT_SIZE: f64 = 1e4;

/// Domain pack identifier selected by `pack("...")`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackId {
    /// Default architectural/technical figure pack (`pack("figure")`).
    #[default]
    Figure,
    /// Systems architecture & trust-boundary pack (`pack("arch")`).
    Arch,
    /// Architectural floorplan & egress pack (`pack("plan")`).
    Plan,
    /// Technical 2D CAD drawing & projection pack (`pack("cad2d")`).
    Cad2d,
    /// UI wireframe & focus-flow pack (`pack("wire")`).
    Wire,
}

impl PackId {
    /// Returns the canonical lowercase pack identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Figure => "figure",
            Self::Arch => "arch",
            Self::Plan => "plan",
            Self::Cad2d => "cad2d",
            Self::Wire => "wire",
        }
    }

    /// Parses a canonical lowercase pack identifier.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "figure" => Some(Self::Figure),
            "arch" => Some(Self::Arch),
            "plan" => Some(Self::Plan),
            "cad2d" => Some(Self::Cad2d),
            "wire" => Some(Self::Wire),
            _ => None,
        }
    }

    /// Default coordinate units when `units(...)` is omitted.
    #[must_use]
    pub const fn default_units(self) -> &'static str {
        match self {
            Self::Figure | Self::Arch | Self::Wire => "px",
            Self::Plan => "m",
            Self::Cad2d => "mm",
        }
    }

    /// Allowed coordinate units for this pack.
    #[must_use]
    pub const fn allowed_units(self) -> &'static [&'static str] {
        match self {
            Self::Figure | Self::Arch | Self::Wire => &["px", "pt"],
            Self::Plan => &["m", "mm", "px"],
            Self::Cad2d => &["mm", "in", "px"],
        }
    }
}

/// Static semantic validation error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemaError {
    /// Human-readable error message.
    pub message: String,
    /// Offending source span.
    pub span: SourceSpan,
    /// Optional actionable fix hint.
    pub hint: Option<String>,
}

impl SemaError {
    fn new(message: impl Into<String>, span: SourceSpan) -> Self {
        Self {
            message: message.into(),
            span,
            hint: None,
        }
    }

    fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }
}

impl fmt::Display for SemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "semantic error at {}:{}: {}",
            self.span.line, self.span.col, self.message
        )?;
        if let Some(hint) = &self.hint {
            write!(f, " (hint: {hint})")?;
        }
        Ok(())
    }
}

impl Error for SemaError {}

/// Side on which a `flush(target, side=...)` constraint contacts its target node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlushSide {
    /// Flush against the target's east (right) edge.
    #[default]
    East,
    /// Flush against the target's west (left) edge.
    West,
    /// Flush against the target's north (top) edge.
    North,
    /// Flush against the target's south (bottom) edge.
    South,
}

/// Layout arrangement mode selected by the top-level `layout(...)` directive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutMode {
    /// Manual coordinate placement governed strictly by pipe constraints.
    #[default]
    Manual,
    /// Layered Sugiyama auto-arrangement seeded beneath explicit pipe constraints.
    Layered,
}

/// Flow direction for layered auto-arrangement (`layout(dir=...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutDir {
    /// Left-to-right rank progression.
    #[default]
    Lr,
    /// Top-to-bottom rank progression.
    Tb,
}

/// Validated `layout(...)` directive settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct LayoutDirective {
    /// Manual or layered auto-arrangement mode.
    pub mode: LayoutMode,
    /// Rank progression direction (`lr` or `tb`).
    pub dir: LayoutDir,
    /// Separation between adjacent ranks (finite, `>= 0`, `<= MAX_LAYOUT_COORD`).
    pub rank_gap: f64,
    /// Separation between sibling nodes within a rank (finite, `>= 0`, `<= MAX_LAYOUT_COORD`).
    pub node_gap: f64,
}

impl Default for LayoutDirective {
    fn default() -> Self {
        Self {
            mode: LayoutMode::Manual,
            dir: LayoutDir::Lr,
            rank_gap: 72.0,
            node_gap: 36.0,
        }
    }
}

/// Validated, flat-namespace diagram ready for layout solving and routing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedDiagram {
    /// Active pack name (`"figure"`, `"arch"`, `"plan"`, `"cad2d"`, or `"wire"`).
    pub pack: String,
    /// Strongly typed active pack identifier.
    pub pack_id: PackId,
    /// Active coordinate units (`"px"`, `"pt"`, `"mm"`, `"m"`, or `"in"`).
    pub units: String,
    /// Active Layer 3 theme identifier.
    pub theme: ThemeId,
    /// Optional fixed canvas width.
    pub canvas_w: Option<f64>,
    /// Optional fixed canvas height.
    pub canvas_h: Option<f64>,
    /// Optional outer canvas padding override.
    pub canvas_pad: Option<f64>,
    /// Optional CAD drawing sheet preset (`"A4"`, `"A3"`, `"Letter"`).
    pub sheet: Option<String>,
    /// Optional CAD drawing scale preset (`"1:1"`, `"1:2"`, `"1:5"`, `"2:1"`).
    pub scale: Option<String>,
    /// Top-level layout arrangement settings.
    pub layout: LayoutDirective,
    /// All resolved nodes and containers.
    pub nodes: Vec<ResolvedNode>,
    /// All resolved pack-specific geometry/opening/annotation items.
    pub items: Vec<ResolvedItem>,
    /// All resolved relational and containment constraints.
    pub constraints: Vec<ResolvedConstraint>,
    /// Valid, routable edges (dangling edges omitted).
    pub edges: Vec<ResolvedEdge>,
    /// Edges referencing undeclared nodes or invalid/disallowed ports.
    pub dangling_endpoints: Vec<DanglingEndpoint>,
    /// Exact inventory of all declared node IDs (including synthetic callout IDs).
    pub declared_node_ids: BTreeSet<String>,
    /// Exact inventory of all declared directed `(source_id, target_id)` pairs (including dangling).
    pub declared_edges: Vec<(String, String)>,
    /// Directed `(source_id, target_id)` pairs for valid edges only.
    pub valid_declared_edges: Vec<(String, String)>,
    /// Deduplicated, sorted virtual asset paths referenced via `import_proj(...)`.
    pub imported_assets: Vec<String>,
}

/// Resolved pack item statement (e.g., `door`, `window`, `dim`, `poly`, `arc`, `hole`,
/// `fillet`, `centerline`, `hatch`, `dim_linear`, `dim_rad`, bare `import_proj`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedItem {
    /// Optional identifier if declared via `id = item(...)`; `None` for bare items.
    pub id: Option<String>,
    /// Item callee identifier.
    pub callee: String,
    /// Positional arguments in source order.
    pub positional_args: Vec<Value>,
    /// Named arguments keyed by parameter name.
    pub named_args: BTreeMap<String, Value>,
    /// Attached pipe clauses (preserved for pack compilers).
    pub pipes: Vec<PipeCall>,
    /// Enclosing container node ID, if declared inside a `{ ... }` block.
    pub parent_id: Option<String>,
    /// Originating source provenance.
    pub provenance: SourceProvenance,
}

/// Resolved entity node before constraint solving.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedNode {
    /// Unique identifier within the flat diagram namespace.
    pub id: String,
    /// Semantic node classification.
    pub kind: NodeKind,
    /// Primary display label.
    pub label: String,
    /// Optional secondary sublabel.
    pub sublabel: Option<String>,
    /// Enclosing container node ID (from lexical nesting or `inside(...)`).
    pub parent_id: Option<String>,
    /// Optional explicit width constraint.
    pub fixed_w: Option<f64>,
    /// Optional explicit height constraint.
    pub fixed_h: Option<f64>,
    /// Optional container inner padding override.
    pub pad: Option<f64>,
    /// Allowed named ports for this node.
    pub allowed_ports: BTreeSet<String>,
    /// Whether the node outline is dashed.
    pub dashed: bool,
    /// Optional explicit font size override.
    pub font_size: Option<f64>,
    /// Pack-specific validated keyword arguments (e.g., `trust`, `replicas`, `device`, `min_area`).
    pub extra_args: BTreeMap<String, Value>,
    /// Originating source provenance.
    pub provenance: SourceProvenance,
}

/// Resolved pipe constraint operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConstraintOp {
    /// Place this node to the east (right) of `target`.
    EastOf {
        /// Target node ID.
        target: String,
        /// Optional minimum gap.
        gap: Option<f64>,
        /// Contact flush with zero gap.
        flush: bool,
    },
    /// Place this node to the west (left) of `target`.
    WestOf {
        /// Target node ID.
        target: String,
        /// Optional minimum gap.
        gap: Option<f64>,
        /// Contact flush with zero gap.
        flush: bool,
    },
    /// Place this node to the north (above) `target`.
    NorthOf {
        /// Target node ID.
        target: String,
        /// Optional minimum gap.
        gap: Option<f64>,
        /// Contact flush with zero gap.
        flush: bool,
    },
    /// Place this node to the south (below) `target`.
    SouthOf {
        /// Target node ID.
        target: String,
        /// Optional minimum gap.
        gap: Option<f64>,
        /// Contact flush with zero gap.
        flush: bool,
    },
    /// Align horizontal center X with `target`.
    AlignX {
        /// Target node ID.
        target: String,
    },
    /// Align vertical center Y with `target`.
    AlignY {
        /// Target node ID.
        target: String,
    },
    /// Align left edge with `target`.
    AlignLeft {
        /// Target node ID.
        target: String,
    },
    /// Align right edge with `target`.
    AlignRight {
        /// Target node ID.
        target: String,
    },
    /// Align top edge with `target`.
    AlignTop {
        /// Target node ID.
        target: String,
    },
    /// Align bottom edge with `target`.
    AlignBottom {
        /// Target node ID.
        target: String,
    },
    /// Place flush against the specified side of `target`.
    Flush {
        /// Target node ID.
        target: String,
        /// Contact side on `target`.
        side: FlushSide,
    },
    /// Enclose this node inside container `target`.
    Inside {
        /// Target container node ID (`zone` or `group`).
        target: String,
        /// Optional inner container padding override.
        pad: Option<f64>,
    },
}

/// Pipe constraint bound to its owning node and provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedConstraint {
    /// Subject node ID carrying the pipe clause.
    pub node_id: String,
    /// Constraint operation and parameters.
    pub op: ConstraintOp,
    /// Originating source provenance of the pipe call.
    pub provenance: SourceProvenance,
}

/// Validated edge ready for port resolution and routing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedEdge {
    /// Unique edge identifier (explicit or synthetic `edge_N`).
    pub id: String,
    /// Originating edge verb (`route`, `arrow`, `flow`, or `flow_link`).
    pub callee: String,
    /// Source node ID.
    pub source_id: String,
    /// Optional explicit source port name.
    pub source_port: Option<String>,
    /// Target node ID.
    pub target_id: String,
    /// Optional explicit target port name.
    pub target_port: Option<String>,
    /// Optional edge label text.
    pub label: Option<String>,
    /// Semantic edge role.
    pub role: EdgeRole,
    /// Stroke dash style.
    pub style: StrokeStyle,
    /// Whether arrowheads appear on both ends.
    pub bidirectional: bool,
    /// Pack-specific validated keyword arguments (e.g., `protocol`, `encrypted`, `trigger`).
    pub extra_args: BTreeMap<String, Value>,
    /// Originating source provenance.
    pub provenance: SourceProvenance,
}

/// Deferred `UNCONNECTED` record emitted when an edge references a missing node or bad port.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DanglingEndpoint {
    /// Identifier of the edge carrying the dangling endpoint.
    pub edge_id: String,
    /// Formatted endpoint reference (e.g., `"missing.east"`).
    pub target_desc: String,
    /// Human-readable reason the endpoint is unconnected.
    pub message: String,
    /// Originating source provenance.
    pub provenance: SourceProvenance,
}

struct PendingPipe {
    node_id: String,
    instance_path: String,
    pipe: PipeCall,
}

struct PendingEdge {
    edge: EdgeStmt,
    instance_path: String,
}

struct ResolvedEdges {
    edges: Vec<ResolvedEdge>,
    dangling: Vec<DanglingEndpoint>,
    declared_edges: Vec<(String, String)>,
    valid_declared_edges: Vec<(String, String)>,
}

struct SemaState {
    pack_id: PackId,
    effective_unit_scale: f64,
    pack_seen: bool,
    units: Option<String>,
    theme: Option<ThemeId>,
    canvas_seen: bool,
    canvas_w: Option<f64>,
    canvas_h: Option<f64>,
    canvas_pad: Option<f64>,
    sheet: Option<String>,
    scale: Option<String>,
    layout: Option<LayoutDirective>,

    claimed_ids: BTreeSet<String>,
    next_callout_num: usize,
    next_edge_num: usize,

    nodes: Vec<ResolvedNode>,
    node_index: BTreeMap<String, usize>,
    items: Vec<ResolvedItem>,
    named_item_ids: BTreeSet<String>,
    imported_assets: BTreeSet<String>,
    pending_pipes: Vec<PendingPipe>,
    pending_edges: Vec<PendingEdge>,
    seen_explicit_edge_ids: BTreeSet<String>,
}

impl SemaState {
    fn new(pack_id: PackId, effective_unit_scale: f64) -> Self {
        Self {
            pack_id,
            effective_unit_scale,
            pack_seen: false,
            units: None,
            theme: None,
            canvas_seen: false,
            canvas_w: None,
            canvas_h: None,
            canvas_pad: None,
            sheet: None,
            scale: None,
            layout: None,
            claimed_ids: BTreeSet::new(),
            next_callout_num: 1,
            next_edge_num: 1,
            nodes: Vec::new(),
            node_index: BTreeMap::new(),
            items: Vec::new(),
            named_item_ids: BTreeSet::new(),
            imported_assets: BTreeSet::new(),
            pending_pipes: Vec::new(),
            pending_edges: Vec::new(),
            seen_explicit_edge_ids: BTreeSet::new(),
        }
    }

    fn is_valid_edge_id(s: &str) -> bool {
        let mut chars = s.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        (first.is_ascii_alphabetic() || first == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    }

    fn precollect_claimed_ids(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            match stmt {
                Stmt::Decl(decl) => {
                    self.claimed_ids.insert(decl.id.clone());
                    self.precollect_claimed_ids(&decl.children);
                }
                Stmt::Edge(edge) => {
                    for arg in &edge.named_args {
                        if arg.name.as_deref() == Some("id")
                            && let Value::Str(id) = &arg.value
                            && Self::is_valid_edge_id(id)
                        {
                            self.claimed_ids.insert(id.clone());
                        }
                    }
                }
                Stmt::Directive(_) | Stmt::Item(_) => {}
            }
        }
    }

    fn alloc_callout_id(&mut self) -> String {
        loop {
            let candidate = format!("callout_{}", self.next_callout_num);
            self.next_callout_num += 1;
            if self.claimed_ids.insert(candidate.clone()) {
                return candidate;
            }
        }
    }

    fn alloc_edge_id(&mut self) -> String {
        loop {
            let candidate = format!("edge_{}", self.next_edge_num);
            self.next_edge_num += 1;
            if self.claimed_ids.insert(candidate.clone()) {
                return candidate;
            }
        }
    }

    fn collect_stmts(
        &mut self,
        stmts: &[Stmt],
        parent_id: Option<&str>,
        parent_path: Option<&str>,
    ) -> Result<(), SemaError> {
        for stmt in stmts {
            match stmt {
                Stmt::Directive(dir) => {
                    if parent_id.is_some() {
                        return Err(SemaError::new(
                            format!("directive '{}' is only allowed at top level", dir.name),
                            dir.span,
                        ));
                    }
                    self.apply_directive(dir)?;
                }
                Stmt::Decl(decl) => {
                    self.collect_decl(decl, parent_id, parent_path)?;
                }
                Stmt::Item(item) => {
                    self.collect_item(item, parent_id, parent_path)?;
                }
                Stmt::Edge(edge) => {
                    self.validate_edge_verb(edge)?;
                    let path = match parent_path {
                        Some(p) => format!("{p}.{}", edge.callee),
                        None => edge.callee.clone(),
                    };
                    self.pending_edges.push(PendingEdge {
                        edge: edge.clone(),
                        instance_path: path,
                    });
                }
            }
        }
        Ok(())
    }

    fn validate_edge_verb(&self, edge: &EdgeStmt) -> Result<(), SemaError> {
        let allowed = matches!(
            (self.pack_id, edge.callee.as_str()),
            (PackId::Figure, "route" | "arrow")
                | (PackId::Arch, "flow" | "route" | "arrow")
                | (PackId::Wire, "flow_link" | "route" | "arrow")
        );
        if allowed {
            return Ok(());
        }
        let hint = match edge.callee.as_str() {
            "flow" => format!(
                "flow() is only valid in pack(\"arch\"); active pack is \"{}\"",
                self.pack_id.as_str()
            ),
            "flow_link" => format!(
                "flow_link() is only valid in pack(\"wire\"); active pack is \"{}\"",
                self.pack_id.as_str()
            ),
            _ => match self.pack_id {
                PackId::Plan => String::from(
                    "pack(\"plan\") uses door(...), window(...), and spatial pipe constraints rather than route/arrow edges",
                ),
                PackId::Cad2d => String::from(
                    "pack(\"cad2d\") uses geometric primitives and dim_linear/dim_rad rather than route/arrow edges",
                ),
                _ => String::from("use route() or arrow() for connectors in this pack"),
            },
        };
        Err(SemaError::new(
            format!(
                "edge verb '{}()' is not allowed in pack '{}'",
                edge.callee,
                self.pack_id.as_str()
            ),
            edge.span,
        )
        .with_hint(hint))
    }

    fn apply_directive(&mut self, dir: &Directive) -> Result<(), SemaError> {
        match dir.name.as_str() {
            "pack" => {
                if self.pack_seen {
                    return Err(SemaError::new("duplicate 'pack' directive", dir.span));
                }
                let pack = expect_single_str_arg(dir)?;
                let Some(pack_id) = PackId::parse(&pack) else {
                    return Err(SemaError::new(format!("unknown pack '{pack}'"), dir.span)
                        .with_hint(
                            "supported packs: \"figure\", \"arch\", \"plan\", \"cad2d\", \"wire\"",
                        ));
                };
                self.pack_id = pack_id;
                self.pack_seen = true;
                Ok(())
            }
            "units" => {
                if self.units.is_some() {
                    return Err(SemaError::new("duplicate 'units' directive", dir.span));
                }
                let units = expect_single_str_arg(dir)?;
                let allowed = self.pack_id.allowed_units();
                if allowed.contains(&units.as_str()) {
                    self.units = Some(units);
                    Ok(())
                } else {
                    let expected = match self.pack_id {
                        PackId::Figure | PackId::Arch | PackId::Wire => "\"px\" or \"pt\"",
                        PackId::Plan => "\"m\", \"mm\", or \"px\"",
                        PackId::Cad2d => "\"mm\", \"in\", or \"px\"",
                    };
                    Err(SemaError::new(
                        format!("unsupported units '{units}'; expected {expected}"),
                        dir.span,
                    ))
                }
            }
            "theme" => {
                if self.theme.is_some() {
                    return Err(SemaError::new("duplicate 'theme' directive", dir.span));
                }
                let raw = expect_single_str_arg(dir)?;
                let Some(theme) = ThemeId::parse_name(&raw) else {
                    return Err(SemaError::new(
                        format!(
                            "unknown theme '{raw}'; expected \"clean-light\", \"clean-dark\", or \"blueprint\""
                        ),
                        dir.span,
                    ));
                };
                self.theme = Some(theme);
                Ok(())
            }
            "canvas" => {
                if self.canvas_seen {
                    return Err(SemaError::new("duplicate 'canvas' directive", dir.span));
                }
                self.canvas_seen = true;
                let mut seen = BTreeSet::new();
                for arg in &dir.args {
                    let Some(name) = arg.name.as_deref() else {
                        return Err(SemaError::new(
                            "canvas() accepts named arguments only (w, h, pad, sheet, scale)",
                            arg.span,
                        ));
                    };
                    if !seen.insert(name.to_owned()) {
                        return Err(SemaError::new(
                            format!("duplicate argument '{name}' in canvas()"),
                            arg.span,
                        ));
                    }
                    match name {
                        "w" => {
                            self.canvas_w = Some(expect_bounded_extent_scaled(
                                &arg.value,
                                "w",
                                arg.span,
                                self.effective_unit_scale,
                            )?)
                        }
                        "h" => {
                            self.canvas_h = Some(expect_bounded_extent_scaled(
                                &arg.value,
                                "h",
                                arg.span,
                                self.effective_unit_scale,
                            )?)
                        }
                        "pad" => {
                            self.canvas_pad = Some(expect_bounded_nonneg_scaled(
                                &arg.value,
                                "pad",
                                arg.span,
                                self.effective_unit_scale,
                            )?)
                        }
                        "sheet" => {
                            if self.pack_id != PackId::Cad2d {
                                return Err(SemaError::new(
                                    format!(
                                        "argument 'sheet' in canvas() is only supported in pack 'cad2d', not '{}'",
                                        self.pack_id.as_str()
                                    ),
                                    arg.span,
                                ));
                            }
                            let raw = expect_str(&arg.value, "sheet", arg.span)?;
                            if !VALID_SHEETS.contains(&raw.as_str()) {
                                return Err(SemaError::new(
                                    format!(
                                        "unknown canvas sheet '{raw}'; expected \"A4\", \"A3\", or \"Letter\""
                                    ),
                                    arg.span,
                                ));
                            }
                            self.sheet = Some(raw);
                        }
                        "scale" => {
                            if self.pack_id != PackId::Cad2d {
                                return Err(SemaError::new(
                                    format!(
                                        "argument 'scale' in canvas() is only supported in pack 'cad2d', not '{}'",
                                        self.pack_id.as_str()
                                    ),
                                    arg.span,
                                ));
                            }
                            let raw = expect_str(&arg.value, "scale", arg.span)?;
                            if !VALID_SCALES.contains(&raw.as_str()) {
                                return Err(SemaError::new(
                                    format!(
                                        "unknown canvas scale '{raw}'; expected \"1:1\", \"1:2\", \"1:5\", or \"2:1\""
                                    ),
                                    arg.span,
                                ));
                            }
                            self.scale = Some(raw);
                        }
                        other => {
                            return Err(SemaError::new(
                                format!("unknown argument '{other}' in canvas()"),
                                arg.span,
                            ));
                        }
                    }
                }
                Ok(())
            }
            "layout" => {
                if self.layout.is_some() {
                    return Err(SemaError::new("duplicate 'layout' directive", dir.span));
                }
                self.layout = Some(parse_layout_directive(dir, self.effective_unit_scale)?);
                Ok(())
            }
            other => Err(SemaError::new(
                format!("unknown directive '{other}'"),
                dir.span,
            )),
        }
    }

    fn collect_decl(
        &mut self,
        decl: &Decl,
        parent_id: Option<&str>,
        parent_path: Option<&str>,
    ) -> Result<(), SemaError> {
        if self.node_index.contains_key(&decl.id) || self.named_item_ids.contains(&decl.id) {
            return Err(SemaError::new(
                format!("duplicate node identifier '{}'", decl.id),
                decl.span,
            ));
        }

        let instance_path = match parent_path {
            Some(p) => format!("{p}.{}", decl.id),
            None => decl.id.clone(),
        };

        // Check if this declaration is a named pack item (e.g. `plate = poly(...)`, `front = door(...)`).
        if is_pack_item_callee(self.pack_id, &decl.callee) {
            if decl.has_body {
                return Err(SemaError::new(
                    format!(
                        "item '{}' in pack '{}' does not accept a '{{ ... }}' child block",
                        decl.callee,
                        self.pack_id.as_str()
                    ),
                    decl.span,
                ));
            }
            let prov = SourceProvenance {
                span: decl.span,
                instance_path: Some(instance_path),
                statement: Some(decl.statement.clone()),
            };
            let item = validate_pack_item(
                self.pack_id,
                Some(decl.id.clone()),
                &decl.callee,
                &decl.args,
                &decl.pipes,
                parent_id.map(str::to_owned),
                prov,
                self.effective_unit_scale,
                &mut self.imported_assets,
            )?;
            self.named_item_ids.insert(decl.id.clone());
            self.items.push(item);
            return Ok(());
        }

        let Some(kind) = resolve_node_kind(self.pack_id, &decl.callee) else {
            return Err(SemaError::new(
                format!(
                    "unknown entity constructor '{}' in pack '{}' (expected {})",
                    decl.callee,
                    self.pack_id.as_str(),
                    expected_entities_for_pack(self.pack_id)
                ),
                decl.span,
            ));
        };

        if decl.has_body && !kind.is_container() {
            let msg = if self.pack_id == PackId::Figure {
                format!(
                    "only 'zone' and 'group' containers accept a '{{ ... }}' child block, not '{}'",
                    decl.callee
                )
            } else {
                format!(
                    "only container entities accept a '{{ ... }}' child block, not '{}'",
                    decl.callee
                )
            };
            return Err(SemaError::new(msg, decl.span));
        }

        let prov = SourceProvenance {
            span: decl.span,
            instance_path: Some(instance_path.clone()),
            statement: Some(decl.statement.clone()),
        };

        let node = if kind == NodeKind::Projection {
            build_projection_node(
                decl.id.clone(),
                &decl.args,
                parent_id.map(str::to_owned),
                prov,
                self.effective_unit_scale,
                &mut self.imported_assets,
            )?
        } else {
            build_node(
                self.pack_id,
                decl.id.clone(),
                kind,
                &decl.args,
                parent_id.map(str::to_owned),
                prov,
                self.effective_unit_scale,
            )?
        };

        let idx = self.nodes.len();
        self.node_index.insert(node.id.clone(), idx);
        self.nodes.push(node);

        if self.pack_id == PackId::Cad2d
            && let Some(first_pipe) = decl.pipes.first()
        {
            return Err(SemaError::new(
                format!(
                    "{} '{}' in pack 'cad2d' does not support layout pipe constraint '{}()'",
                    kind.as_str(),
                    decl.id,
                    first_pipe.name
                ),
                first_pipe.span,
            )
            .with_hint(
                "position cad2d projections and callouts with explicit coordinates rather than layout pipes",
            ));
        }

        for pipe in &decl.pipes {
            self.pending_pipes.push(PendingPipe {
                node_id: decl.id.clone(),
                instance_path: instance_path.clone(),
                pipe: pipe.clone(),
            });
        }

        if !decl.children.is_empty() {
            self.collect_stmts(&decl.children, Some(&decl.id), Some(&instance_path))?;
        }
        Ok(())
    }

    fn collect_item(
        &mut self,
        item: &ItemStmt,
        parent_id: Option<&str>,
        parent_path: Option<&str>,
    ) -> Result<(), SemaError> {
        if item.callee == "callout" {
            let id = self.alloc_callout_id();
            let instance_path = match parent_path {
                Some(p) => format!("{p}.{id}"),
                None => id.clone(),
            };
            let node = build_node(
                self.pack_id,
                id.clone(),
                NodeKind::Callout,
                &item.args,
                parent_id.map(str::to_owned),
                SourceProvenance {
                    span: item.span,
                    instance_path: Some(instance_path.clone()),
                    statement: Some(item.statement.clone()),
                },
                self.effective_unit_scale,
            )?;
            let idx = self.nodes.len();
            self.node_index.insert(id.clone(), idx);
            self.nodes.push(node);

            if self.pack_id == PackId::Cad2d
                && let Some(first_pipe) = item.pipes.first()
            {
                return Err(SemaError::new(
                    format!(
                        "callout() in pack 'cad2d' does not support layout pipe constraint '{}()'",
                        first_pipe.name
                    ),
                    first_pipe.span,
                )
                .with_hint("remove layout pipes from callout() in pack 'cad2d'"));
            }

            for pipe in &item.pipes {
                self.pending_pipes.push(PendingPipe {
                    node_id: id.clone(),
                    instance_path: instance_path.clone(),
                    pipe: pipe.clone(),
                });
            }
            return Ok(());
        }

        if self.pack_id == PackId::Cad2d && item.callee == "import_proj" {
            let instance_path = match parent_path {
                Some(p) => format!("{p}.import_proj"),
                None => String::from("import_proj"),
            };
            let prov = SourceProvenance {
                span: item.span,
                instance_path: Some(instance_path),
                statement: Some(item.statement.clone()),
            };
            let resolved = validate_pack_item(
                self.pack_id,
                None,
                &item.callee,
                &item.args,
                &item.pipes,
                parent_id.map(str::to_owned),
                prov,
                self.effective_unit_scale,
                &mut self.imported_assets,
            )?;
            self.items.push(resolved);
            return Ok(());
        }

        if is_pack_item_callee(self.pack_id, &item.callee) {
            let instance_path = match parent_path {
                Some(p) => format!("{p}.{}", item.callee),
                None => item.callee.clone(),
            };
            let prov = SourceProvenance {
                span: item.span,
                instance_path: Some(instance_path),
                statement: Some(item.statement.clone()),
            };
            let resolved = validate_pack_item(
                self.pack_id,
                None,
                &item.callee,
                &item.args,
                &item.pipes,
                parent_id.map(str::to_owned),
                prov,
                self.effective_unit_scale,
                &mut self.imported_assets,
            )?;
            self.items.push(resolved);
            return Ok(());
        }

        Err(SemaError::new(
            format!(
                "unknown statement '{}' in pack '{}'",
                item.callee,
                self.pack_id.as_str()
            ),
            item.span,
        ))
    }

    fn resolve_pipes(&mut self) -> Result<Vec<ResolvedConstraint>, SemaError> {
        let mut constraints = Vec::with_capacity(self.pending_pipes.len());
        let pending = std::mem::take(&mut self.pending_pipes);

        for item in pending {
            let op = self.resolve_single_pipe(&item.node_id, &item.pipe)?;
            constraints.push(ResolvedConstraint {
                node_id: item.node_id,
                op,
                provenance: SourceProvenance {
                    span: item.pipe.span,
                    instance_path: Some(item.instance_path),
                    statement: Some(item.pipe.statement),
                },
            });
        }
        Ok(constraints)
    }

    fn resolve_single_pipe(
        &mut self,
        node_id: &str,
        pipe: &PipeCall,
    ) -> Result<ConstraintOp, SemaError> {
        let (target, rest) = expect_target_arg(pipe)?;
        let Some(&target_idx) = self.node_index.get(&target) else {
            return Err(SemaError::new(
                format!("unknown constraint target '{target}' in {}()", pipe.name),
                pipe.span,
            ));
        };
        if target == node_id {
            return Err(SemaError::new(
                format!(
                    "node '{node_id}' cannot constrain itself with {}()",
                    pipe.name
                ),
                pipe.span,
            ));
        }

        match pipe.name.as_str() {
            "east_of" | "west_of" | "north_of" | "south_of" => {
                let (gap, flush) = parse_directional_args(pipe, rest, self.effective_unit_scale)?;
                if flush && gap.is_some_and(|g| g > 0.0) {
                    return Err(SemaError::new(
                        format!(
                            "cannot combine flush=true with positive gap in {}()",
                            pipe.name
                        ),
                        pipe.span,
                    )
                    .with_hint("remove gap or set flush=false"));
                }
                Ok(match pipe.name.as_str() {
                    "east_of" => ConstraintOp::EastOf { target, gap, flush },
                    "west_of" => ConstraintOp::WestOf { target, gap, flush },
                    "north_of" => ConstraintOp::NorthOf { target, gap, flush },
                    _ => ConstraintOp::SouthOf { target, gap, flush },
                })
            }
            "align_x" | "align_y" | "align_left" | "align_right" | "align_top" | "align_bottom" => {
                if let Some(extra) = rest.first() {
                    return Err(SemaError::new(
                        format!("{}() takes only a target argument", pipe.name),
                        extra.span,
                    ));
                }
                Ok(match pipe.name.as_str() {
                    "align_x" => ConstraintOp::AlignX { target },
                    "align_y" => ConstraintOp::AlignY { target },
                    "align_left" => ConstraintOp::AlignLeft { target },
                    "align_right" => ConstraintOp::AlignRight { target },
                    "align_top" => ConstraintOp::AlignTop { target },
                    _ => ConstraintOp::AlignBottom { target },
                })
            }
            "flush" => {
                let side = parse_flush_side_args(rest)?;
                Ok(ConstraintOp::Flush { target, side })
            }
            "inside" => {
                let pad = parse_inside_args(rest, self.effective_unit_scale)?;
                let target_kind = self.nodes[target_idx].kind;
                if !target_kind.is_container() {
                    return Err(SemaError::new(
                        format!(
                            "inside() target '{target}' must be a zone or group container, found '{}'",
                            target_kind.as_str()
                        ),
                        pipe.span,
                    ));
                }
                let node_idx = self.node_index[node_id];
                if let Some(existing) = self.nodes[node_idx].parent_id.as_deref() {
                    if existing != target {
                        return Err(SemaError::new(
                            format!(
                                "node '{node_id}' is already inside container '{existing}', cannot also be inside '{target}'"
                            ),
                            pipe.span,
                        ));
                    }
                } else {
                    self.nodes[node_idx].parent_id = Some(target.clone());
                }
                Ok(ConstraintOp::Inside { target, pad })
            }
            other => Err(SemaError::new(
                format!("unknown pipe constraint '{other}'"),
                pipe.span,
            )),
        }
    }

    fn check_containment_cycles(&self) -> Result<(), SemaError> {
        let mut state = vec![0u8; self.nodes.len()]; // 0 = unvisited, 1 = visiting, 2 = done
        for start in 0..self.nodes.len() {
            if state[start] != 0 {
                continue;
            }
            let mut cursor = Some(start);
            let mut trail = Vec::new();
            while let Some(idx) = cursor {
                match state[idx] {
                    1 => {
                        let node = &self.nodes[idx];
                        let parent = node.parent_id.as_deref().unwrap_or("");
                        return Err(SemaError::new(
                            format!(
                                "containment cycle detected involving '{}' and '{parent}'",
                                node.id
                            ),
                            node.provenance.span,
                        ));
                    }
                    2 => break,
                    _ => {
                        state[idx] = 1;
                        trail.push(idx);
                        cursor = self.nodes[idx]
                            .parent_id
                            .as_deref()
                            .and_then(|pid| self.node_index.get(pid).copied());
                    }
                }
            }
            for idx in trail {
                state[idx] = 2;
            }
        }
        Ok(())
    }

    fn resolve_edges(&mut self) -> Result<ResolvedEdges, SemaError> {
        let pending = std::mem::take(&mut self.pending_edges);
        let mut edges = Vec::new();
        let mut dangling = Vec::new();
        let mut declared_edges = Vec::with_capacity(pending.len());
        let mut valid_declared_edges = Vec::new();

        for item in pending {
            let stmt = item.edge;
            let mut seen = BTreeSet::new();
            let mut explicit_id = None;
            let mut label = None;
            let mut role = if matches!(stmt.callee.as_str(), "flow" | "flow_link") {
                EdgeRole::Flow
            } else {
                EdgeRole::Assoc
            };
            let mut style = StrokeStyle::Solid;
            let mut bidirectional = false;
            let mut extra_args = BTreeMap::new();

            for arg in &stmt.named_args {
                let Some(name) = arg.name.as_deref() else {
                    return Err(SemaError::new(
                        format!("{}() trailing arguments must be named", stmt.callee),
                        arg.span,
                    ));
                };
                if !seen.insert(name.to_owned()) {
                    return Err(SemaError::new(
                        format!("duplicate argument '{name}' in {}()", stmt.callee),
                        arg.span,
                    ));
                }
                match name {
                    "id" => {
                        let s = expect_str(&arg.value, "id", arg.span)?;
                        if s.is_empty() {
                            return Err(SemaError::new("edge id must not be empty", arg.span));
                        }
                        if !Self::is_valid_edge_id(&s) {
                            return Err(SemaError::new(
                                format!(
                                    "invalid edge id '{s}': must be a bare identifier matching [A-Za-z_][A-Za-z0-9_]* (no dots or whitespace)"
                                ),
                                arg.span,
                            ));
                        }
                        if self.node_index.contains_key(&s) || self.named_item_ids.contains(&s) {
                            return Err(SemaError::new(
                                format!(
                                    "duplicate identifier '{s}' (node and edge IDs share one namespace)"
                                ),
                                arg.span,
                            ));
                        }
                        if !self.seen_explicit_edge_ids.insert(s.clone()) {
                            return Err(SemaError::new(
                                format!("duplicate edge identifier '{s}'"),
                                arg.span,
                            ));
                        }
                        explicit_id = Some(s);
                    }
                    "label" => {
                        label = Some(expect_str(&arg.value, "label", arg.span)?);
                    }
                    "role" => {
                        let raw = expect_ident_or_str(&arg.value, "role", arg.span)?;
                        role = match raw.as_str() {
                            "assoc" => EdgeRole::Assoc,
                            "flow" => EdgeRole::Flow,
                            "causal" => EdgeRole::Causal,
                            other => {
                                return Err(SemaError::new(
                                    format!(
                                        "unknown edge role '{other}'; expected \"assoc\", \"flow\", or \"causal\""
                                    ),
                                    arg.span,
                                ));
                            }
                        };
                    }
                    "style" => {
                        let raw = expect_ident_or_str(&arg.value, "style", arg.span)?;
                        style = match raw.as_str() {
                            "solid" => StrokeStyle::Solid,
                            "dashed" => StrokeStyle::Dashed,
                            "dotted" => StrokeStyle::Dotted,
                            other => {
                                return Err(SemaError::new(
                                    format!(
                                        "unknown edge style '{other}'; expected \"solid\", \"dashed\", or \"dotted\""
                                    ),
                                    arg.span,
                                ));
                            }
                        };
                    }
                    "bidirectional" => {
                        bidirectional = expect_bool(&arg.value, "bidirectional", arg.span)?;
                    }
                    "protocol" if self.pack_id == PackId::Arch => {
                        if stmt.callee != "flow" {
                            return Err(SemaError::new(
                                "'protocol' is only valid on flow(); use flow(...) for data paths",
                                arg.span,
                            ));
                        }
                        let s = expect_str(&arg.value, "protocol", arg.span)?;
                        extra_args.insert(String::from("protocol"), Value::Str(s));
                    }
                    "encrypted" if self.pack_id == PackId::Arch => {
                        if stmt.callee != "flow" {
                            return Err(SemaError::new(
                                "'encrypted' is only valid on flow(); use flow(...) for data paths",
                                arg.span,
                            ));
                        }
                        let b = expect_bool(&arg.value, "encrypted", arg.span)?;
                        extra_args.insert(String::from("encrypted"), Value::Bool(b));
                    }
                    "trigger" if self.pack_id == PackId::Wire => {
                        let s = expect_str(&arg.value, "trigger", arg.span)?;
                        extra_args.insert(String::from("trigger"), Value::Str(s));
                    }
                    other => {
                        return Err(SemaError::new(
                            format!("unknown argument '{other}' in {}()", stmt.callee),
                            arg.span,
                        ));
                    }
                }
            }

            let edge_id = match explicit_id {
                Some(id) => id,
                None => self.alloc_edge_id(),
            };
            let prov = SourceProvenance {
                span: stmt.span,
                instance_path: Some(item.instance_path),
                statement: Some(stmt.statement),
            };

            declared_edges.push((stmt.source.node_id.clone(), stmt.target.node_id.clone()));

            let mut is_valid = true;
            if let Some(d) = self.check_endpoint(&edge_id, &stmt.source, "source", &prov) {
                dangling.push(d);
                is_valid = false;
            }
            if let Some(d) = self.check_endpoint(&edge_id, &stmt.target, "target", &prov) {
                dangling.push(d);
                is_valid = false;
            }

            if is_valid {
                valid_declared_edges
                    .push((stmt.source.node_id.clone(), stmt.target.node_id.clone()));
                edges.push(ResolvedEdge {
                    id: edge_id,
                    callee: stmt.callee,
                    source_id: stmt.source.node_id,
                    source_port: stmt.source.port,
                    target_id: stmt.target.node_id,
                    target_port: stmt.target.port,
                    label,
                    role,
                    style,
                    bidirectional,
                    extra_args,
                    provenance: prov,
                });
            }
        }

        Ok(ResolvedEdges {
            edges,
            dangling,
            declared_edges,
            valid_declared_edges,
        })
    }

    fn check_endpoint(
        &self,
        edge_id: &str,
        endpoint: &Endpoint,
        side: &str,
        prov: &SourceProvenance,
    ) -> Option<DanglingEndpoint> {
        let target_desc = format_endpoint(endpoint);
        let Some(&node_idx) = self.node_index.get(&endpoint.node_id) else {
            return Some(DanglingEndpoint {
                edge_id: edge_id.to_owned(),
                target_desc,
                message: format!(
                    "edge '{edge_id}' {side} references undeclared node '{}'",
                    endpoint.node_id
                ),
                provenance: prov.clone(),
            });
        };

        if let Some(port) = &endpoint.port {
            if !KNOWN_PORTS.contains(&port.as_str()) {
                return Some(DanglingEndpoint {
                    edge_id: edge_id.to_owned(),
                    target_desc,
                    message: format!(
                        "edge '{edge_id}' {side} uses unknown port '{port}' on node '{}'",
                        endpoint.node_id
                    ),
                    provenance: prov.clone(),
                });
            }
            if !self.nodes[node_idx].allowed_ports.contains(port) {
                return Some(DanglingEndpoint {
                    edge_id: edge_id.to_owned(),
                    target_desc,
                    message: format!(
                        "edge '{edge_id}' {side} uses disallowed port '{port}' on node '{}'",
                        endpoint.node_id
                    ),
                    provenance: prov.clone(),
                });
            }
        } else if self.nodes[node_idx].allowed_ports.is_empty() {
            return Some(DanglingEndpoint {
                edge_id: edge_id.to_owned(),
                target_desc,
                message: format!(
                    "edge '{edge_id}' {side} targets node '{}' which declares no allowed ports (ports=[])",
                    endpoint.node_id
                ),
                provenance: prov.clone(),
            });
        }
        None
    }
}

fn format_endpoint(ep: &Endpoint) -> String {
    match &ep.port {
        Some(port) => format!("{}.{port}", ep.node_id),
        None => ep.node_id.clone(),
    }
}

fn default_ports() -> BTreeSet<String> {
    KNOWN_PORTS.iter().map(|&p| p.to_owned()).collect()
}

fn resolve_node_kind(pack_id: PackId, callee: &str) -> Option<NodeKind> {
    match (pack_id, callee) {
        (PackId::Figure, "box") => Some(NodeKind::Box),
        (PackId::Figure, "node") => Some(NodeKind::Node),
        (PackId::Figure, "group") => Some(NodeKind::Group),
        (PackId::Figure, "zone") => Some(NodeKind::Zone),
        (PackId::Figure, "callout") => Some(NodeKind::Callout),

        (PackId::Arch, "zone") => Some(NodeKind::Zone),
        (PackId::Arch, "group") => Some(NodeKind::Group),
        (PackId::Arch, "service") => Some(NodeKind::Service),
        (PackId::Arch, "store") => Some(NodeKind::Store),
        (PackId::Arch, "queue") => Some(NodeKind::Queue),
        (PackId::Arch, "actor") => Some(NodeKind::Actor),
        (PackId::Arch, "callout") => Some(NodeKind::Callout),

        (PackId::Wire, "screen") => Some(NodeKind::Screen),
        (PackId::Wire, "modal") => Some(NodeKind::Modal),
        (PackId::Wire, "group") => Some(NodeKind::Group),
        (PackId::Wire, "header") => Some(NodeKind::Header),
        (PackId::Wire, "nav") => Some(NodeKind::Nav),
        (PackId::Wire, "form_field") => Some(NodeKind::FormField),
        (PackId::Wire, "btn") => Some(NodeKind::Btn),
        (PackId::Wire, "callout") => Some(NodeKind::Callout),

        (PackId::Plan, "room") => Some(NodeKind::Room),
        (PackId::Plan, "corridor") => Some(NodeKind::Corridor),
        (PackId::Plan, "wall") => Some(NodeKind::Wall),
        (PackId::Plan, "fixture") => Some(NodeKind::Fixture),
        (PackId::Plan, "callout") => Some(NodeKind::Callout),

        (PackId::Cad2d, "import_proj") => Some(NodeKind::Projection),
        (PackId::Cad2d, "callout") => Some(NodeKind::Callout),
        _ => None,
    }
}

fn expected_entities_for_pack(pack_id: PackId) -> &'static str {
    match pack_id {
        PackId::Figure => "box, node, group, zone, or callout",
        PackId::Arch => "zone, group, service, store, queue, actor, or callout",
        PackId::Wire => "screen, modal, group, header, nav, form_field, btn, or callout",
        PackId::Plan => "room, corridor, wall, fixture, door, window, dim, or callout",
        PackId::Cad2d => {
            "import_proj, poly, arc, hole, fillet, centerline, hatch, dim_linear, dim_rad, or callout"
        }
    }
}

fn is_pack_item_callee(pack_id: PackId, callee: &str) -> bool {
    match pack_id {
        PackId::Plan => matches!(callee, "door" | "window" | "dim"),
        PackId::Cad2d => matches!(
            callee,
            "poly" | "arc" | "hole" | "fillet" | "centerline" | "hatch" | "dim_linear" | "dim_rad"
        ),
        PackId::Figure | PackId::Arch | PackId::Wire => false,
    }
}

fn build_projection_node(
    id: String,
    args: &[Arg],
    parent_id: Option<String>,
    provenance: SourceProvenance,
    unit_scale: f64,
    imported_assets: &mut BTreeSet<String>,
) -> Result<ResolvedNode, SemaError> {
    let mut seen = BTreeSet::new();
    let mut saw_positional = false;
    let mut path: Option<String> = None;
    let mut label = None;
    let mut fixed_w = None;
    let mut fixed_h = None;
    let mut extra_args = BTreeMap::new();

    for arg in args {
        match arg.name.as_deref() {
            None => {
                if saw_positional {
                    return Err(SemaError::new(
                        "import_proj() accepts at most one positional argument (path)",
                        arg.span,
                    ));
                }
                if !seen.insert(String::from("path")) {
                    return Err(SemaError::new(
                        "duplicate argument 'path' in import_proj()",
                        arg.span,
                    ));
                }
                saw_positional = true;
                path = Some(expect_str(&arg.value, "path", arg.span)?);
            }
            Some(name) => {
                if !seen.insert(name.to_owned()) {
                    return Err(SemaError::new(
                        format!("duplicate argument '{name}' in import_proj()"),
                        arg.span,
                    ));
                }
                match name {
                    "path" => path = Some(expect_str(&arg.value, "path", arg.span)?),
                    "role" => {
                        let raw = expect_ident_or_str(&arg.value, "role", arg.span)?;
                        if !matches!(raw.as_str(), "elevation" | "plan" | "section") {
                            return Err(SemaError::new(
                                format!(
                                    "unknown import_proj role '{raw}'; expected \"elevation\", \"plan\", or \"section\""
                                ),
                                arg.span,
                            ));
                        }
                        extra_args.insert(String::from("role"), Value::Str(raw));
                    }
                    "x" => {
                        let v = expect_bounded_coord_scaled(&arg.value, "x", arg.span, unit_scale)?;
                        extra_args.insert(String::from("x"), Value::Number(v));
                    }
                    "y" => {
                        let v = expect_bounded_coord_scaled(&arg.value, "y", arg.span, unit_scale)?;
                        extra_args.insert(String::from("y"), Value::Number(v));
                    }
                    "w" => {
                        fixed_w = Some(expect_bounded_extent_scaled(
                            &arg.value, "w", arg.span, unit_scale,
                        )?)
                    }
                    "h" => {
                        fixed_h = Some(expect_bounded_extent_scaled(
                            &arg.value, "h", arg.span, unit_scale,
                        )?)
                    }
                    "scale" => {
                        let v = expect_bounded_extent(&arg.value, "scale", arg.span)?;
                        extra_args.insert(String::from("scale"), Value::Number(v));
                    }
                    "label" => label = Some(expect_str(&arg.value, "label", arg.span)?),
                    "layer" => {
                        let s = expect_layer_name(&arg.value, arg.span)?;
                        extra_args.insert(String::from("layer"), Value::Str(s));
                    }
                    other => {
                        return Err(SemaError::new(
                            format!("unknown argument '{other}' in import_proj()"),
                            arg.span,
                        ));
                    }
                }
            }
        }
    }

    let Some(asset_path) = path else {
        return Err(SemaError::new(
            "import_proj() requires a string asset path argument",
            provenance.span,
        ));
    };
    imported_assets.insert(asset_path.clone());
    extra_args.insert(String::from("path"), Value::Str(asset_path));

    Ok(ResolvedNode {
        id,
        kind: NodeKind::Projection,
        label: label.unwrap_or_default(),
        sublabel: None,
        parent_id,
        fixed_w,
        fixed_h,
        pad: None,
        allowed_ports: default_ports(),
        dashed: false,
        font_size: None,
        extra_args,
        provenance,
    })
}

fn validate_extra_node_arg(
    pack_id: PackId,
    kind: NodeKind,
    name: &str,
    value: &Value,
    span: SourceSpan,
    unit_scale: f64,
) -> Result<Option<Value>, SemaError> {
    match (pack_id, kind, name) {
        (PackId::Arch, NodeKind::Zone | NodeKind::Actor, "trust") => {
            let s = expect_str(value, "trust", span)?;
            if s.trim().is_empty() {
                return Err(SemaError::new("argument 'trust' must not be empty", span));
            }
            Ok(Some(Value::Str(s)))
        }
        (PackId::Arch, NodeKind::Service | NodeKind::Store | NodeKind::Queue, "replicas") => {
            let n = expect_bounded_nonneg(value, "replicas", span)?;
            if n.fract() != 0.0 {
                return Err(SemaError::new(
                    "argument 'replicas' must be a whole number",
                    span,
                ));
            }
            Ok(Some(Value::Number(n)))
        }
        (PackId::Arch, NodeKind::Service | NodeKind::Store | NodeKind::Queue, "ha" | "spof") => {
            let b = expect_bool(value, name, span)?;
            Ok(Some(Value::Bool(b)))
        }
        (PackId::Arch, NodeKind::Service, "tier" | "protocol")
        | (PackId::Arch, NodeKind::Store, "engine")
        | (PackId::Arch, NodeKind::Queue, "protocol") => {
            let s = expect_str(value, name, span)?;
            Ok(Some(Value::Str(s)))
        }
        (PackId::Arch, NodeKind::Store, "encrypted")
        | (PackId::Arch, NodeKind::Actor, "external") => {
            let b = expect_bool(value, name, span)?;
            Ok(Some(Value::Bool(b)))
        }

        (PackId::Wire, NodeKind::Screen, "device") => {
            let raw = expect_ident_or_str(value, "device", span)?;
            if !matches!(raw.as_str(), "desktop" | "tablet" | "mobile") {
                return Err(SemaError::new(
                    format!(
                        "unknown screen device '{raw}'; expected \"desktop\", \"tablet\", or \"mobile\""
                    ),
                    span,
                ));
            }
            Ok(Some(Value::Str(raw)))
        }
        (PackId::Wire, NodeKind::Modal, "dismissible")
        | (PackId::Wire, NodeKind::FormField, "required")
        | (PackId::Wire, NodeKind::Btn, "disabled") => {
            let b = expect_bool(value, name, span)?;
            Ok(Some(Value::Bool(b)))
        }
        (PackId::Wire, NodeKind::Modal, "title")
        | (PackId::Wire, NodeKind::FormField, "placeholder" | "kind" | "input_type")
        | (PackId::Wire, NodeKind::Btn, "variant") => {
            let s = expect_str(value, name, span)?;
            Ok(Some(Value::Str(s)))
        }
        (PackId::Wire, NodeKind::Header, "level") => {
            let Value::Number(n) = value else {
                return Err(SemaError::new("argument 'level' must be a number", span));
            };
            if !n.is_finite() || n.fract() != 0.0 || !(1.0..=6.0).contains(n) {
                return Err(SemaError::new(
                    "argument 'level' must be a whole integer in 1..=6",
                    span,
                ));
            }
            Ok(Some(Value::Number(*n)))
        }
        (PackId::Wire, NodeKind::Nav, "items") => {
            let Value::List(entries) = value else {
                return Err(SemaError::new(
                    "argument 'items' must be a list of strings",
                    span,
                ));
            };
            let mut out = Vec::with_capacity(entries.len());
            for entry in entries {
                out.push(Value::Str(expect_str(entry, "items[]", span)?));
            }
            Ok(Some(Value::List(out)))
        }
        (PackId::Wire, NodeKind::Nav, "orientation") => {
            let raw = expect_ident_or_str(value, "orientation", span)?;
            if !matches!(raw.as_str(), "horizontal" | "vertical") {
                return Err(SemaError::new(
                    format!(
                        "unknown nav orientation '{raw}'; expected \"horizontal\" or \"vertical\""
                    ),
                    span,
                ));
            }
            Ok(Some(Value::Str(raw)))
        }
        (PackId::Wire, NodeKind::Btn | NodeKind::FormField | NodeKind::Nav, "focus_order") => {
            let n = expect_bounded_nonneg(value, "focus_order", span)?;
            Ok(Some(Value::Number(n)))
        }

        (
            PackId::Plan,
            NodeKind::Room | NodeKind::Corridor,
            "min_area" | "max_area" | "target_area",
        ) => {
            let n = expect_bounded_extent(value, name, span)?;
            Ok(Some(Value::Number(n)))
        }
        (PackId::Plan, NodeKind::Corridor, "min_width")
        | (PackId::Plan, NodeKind::Wall, "thickness") => {
            let n = expect_bounded_extent_scaled(value, name, span, unit_scale)?;
            Ok(Some(Value::Number(n)))
        }
        (PackId::Plan, NodeKind::Fixture, "clearance") => {
            let n = expect_bounded_nonneg_scaled(value, "clearance", span, unit_scale)?;
            Ok(Some(Value::Number(n)))
        }
        (PackId::Plan, NodeKind::Fixture, "kind") => {
            let s = expect_str(value, "kind", span)?;
            Ok(Some(Value::Str(s)))
        }
        (
            PackId::Plan,
            NodeKind::Room | NodeKind::Corridor | NodeKind::Wall | NodeKind::Fixture,
            "x" | "y",
        ) => {
            let n = expect_bounded_coord_scaled(value, name, span, unit_scale)?;
            Ok(Some(Value::Number(n)))
        }
        _ => Ok(None),
    }
}

fn claim_canonical_arg(
    seen: &mut BTreeSet<&'static str>,
    canonical: &'static str,
    callee: &str,
    span: SourceSpan,
) -> Result<(), SemaError> {
    if !seen.insert(canonical) {
        return Err(SemaError::new(
            format!("duplicate argument '{canonical}' in {callee}()"),
            span,
        ));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "pack item validation carries pack context, optional ID, AST args/pipes, parent container, provenance, unit scale, and imported asset collector"
)]
fn validate_pack_item(
    pack_id: PackId,
    id: Option<String>,
    callee: &str,
    args: &[Arg],
    pipes: &[PipeCall],
    parent_id: Option<String>,
    provenance: SourceProvenance,
    unit_scale: f64,
    imported_assets: &mut BTreeSet<String>,
) -> Result<ResolvedItem, SemaError> {
    let mut positional_args = Vec::new();
    let mut named_args = BTreeMap::new();
    let mut seen: BTreeSet<&'static str> = BTreeSet::new();

    if let Some(first_pipe) = pipes.first() {
        return Err(SemaError::new(
            format!(
                "item '{}()' in pack '{}' does not support pipe constraint '{}()'",
                callee,
                pack_id.as_str(),
                first_pipe.name
            ),
            first_pipe.span,
        )
        .with_hint("remove pipe constraints from geometric, opening, or dimension items"));
    }

    match (pack_id, callee) {
        (PackId::Plan, "door") => {
            let mut egress_true_span: Option<SourceSpan> = None;
            for arg in args {
                let Some(name) = arg.name.as_deref() else {
                    return Err(SemaError::new(
                        "door() accepts named arguments only (between, on, side, at, width, swing, egress, label)",
                        arg.span,
                    ));
                };
                match name {
                    "between" => {
                        claim_canonical_arg(&mut seen, "between", "door", arg.span)?;
                        if seen.contains("on") {
                            return Err(SemaError::new(
                                "door() cannot specify both 'between' and 'on'",
                                arg.span,
                            ));
                        }
                        let Value::List(pair) = &arg.value else {
                            return Err(SemaError::new(
                                "door() argument 'between' must be a 2-element list [room_a, room_b]",
                                arg.span,
                            ));
                        };
                        if pair.len() != 2
                            || !pair
                                .iter()
                                .all(|e| matches!(e, Value::Ident(_) | Value::Str(_)))
                        {
                            return Err(SemaError::new(
                                "door() argument 'between' must contain exactly two room/corridor identifiers",
                                arg.span,
                            ));
                        }
                        named_args.insert(String::from("between"), arg.value.clone());
                    }
                    "on" => {
                        claim_canonical_arg(&mut seen, "on", "door", arg.span)?;
                        if seen.contains("between") {
                            return Err(SemaError::new(
                                "door() cannot specify both 'between' and 'on'",
                                arg.span,
                            ));
                        }
                        expect_endpoint_or_ident(&arg.value, "on", arg.span)?;
                        named_args.insert(String::from("on"), arg.value.clone());
                    }
                    "side" => {
                        claim_canonical_arg(&mut seen, "side", "door", arg.span)?;
                        expect_cardinal_side(&arg.value, "side", arg.span)?;
                        named_args.insert(String::from("side"), arg.value.clone());
                    }
                    "at" => {
                        claim_canonical_arg(&mut seen, "at", "door", arg.span)?;
                        expect_bounded_nonneg_scaled(&arg.value, "at", arg.span, unit_scale)?;
                        named_args.insert(String::from("at"), arg.value.clone());
                    }
                    "width" => {
                        claim_canonical_arg(&mut seen, "width", "door", arg.span)?;
                        expect_bounded_extent_scaled(&arg.value, "width", arg.span, unit_scale)?;
                        named_args.insert(String::from("width"), arg.value.clone());
                    }
                    "swing" => {
                        claim_canonical_arg(&mut seen, "swing", "door", arg.span)?;
                        expect_ident_or_str(&arg.value, "swing", arg.span)?;
                        named_args.insert(String::from("swing"), arg.value.clone());
                    }
                    "egress" => {
                        claim_canonical_arg(&mut seen, "egress", "door", arg.span)?;
                        if expect_bool(&arg.value, "egress", arg.span)? {
                            egress_true_span = Some(arg.span);
                        }
                        named_args.insert(String::from("egress"), arg.value.clone());
                    }
                    "label" => {
                        claim_canonical_arg(&mut seen, "label", "door", arg.span)?;
                        expect_str(&arg.value, "label", arg.span)?;
                        named_args.insert(String::from("label"), arg.value.clone());
                    }
                    other => {
                        return Err(SemaError::new(
                            format!("unknown argument '{other}' in door()"),
                            arg.span,
                        ));
                    }
                }
            }
            if !seen.contains("between") && !seen.contains("on") {
                return Err(SemaError::new(
                    "door() requires either 'between=[a, b]' or 'on=room'",
                    provenance.span,
                ));
            }
            if seen.contains("between")
                && let Some(egress_span) = egress_true_span
            {
                return Err(SemaError::new(
                    "egress=true requires an exterior door(on=room, side=...); between=[...] doors are interior",
                    egress_span,
                )
                .with_hint(
                    "set egress=false (or omit egress) on interior between=[...] doors, and mark an exterior door(on=room, side=..., egress=true)",
                ));
            }
        }
        (PackId::Plan, "window") => {
            for arg in args {
                let Some(name) = arg.name.as_deref() else {
                    return Err(SemaError::new(
                        "window() accepts named arguments only (on, side, at, width, label)",
                        arg.span,
                    ));
                };
                match name {
                    "on" => {
                        claim_canonical_arg(&mut seen, "on", "window", arg.span)?;
                        expect_endpoint_or_ident(&arg.value, "on", arg.span)?;
                        named_args.insert(String::from("on"), arg.value.clone());
                    }
                    "side" => {
                        claim_canonical_arg(&mut seen, "side", "window", arg.span)?;
                        expect_cardinal_side(&arg.value, "side", arg.span)?;
                        named_args.insert(String::from("side"), arg.value.clone());
                    }
                    "at" => {
                        claim_canonical_arg(&mut seen, "at", "window", arg.span)?;
                        expect_bounded_nonneg_scaled(&arg.value, "at", arg.span, unit_scale)?;
                        named_args.insert(String::from("at"), arg.value.clone());
                    }
                    "width" => {
                        claim_canonical_arg(&mut seen, "width", "window", arg.span)?;
                        expect_bounded_extent_scaled(&arg.value, "width", arg.span, unit_scale)?;
                        named_args.insert(String::from("width"), arg.value.clone());
                    }
                    "label" => {
                        claim_canonical_arg(&mut seen, "label", "window", arg.span)?;
                        expect_str(&arg.value, "label", arg.span)?;
                        named_args.insert(String::from("label"), arg.value.clone());
                    }
                    other => {
                        return Err(SemaError::new(
                            format!("unknown argument '{other}' in window()"),
                            arg.span,
                        ));
                    }
                }
            }
            if !seen.contains("on") {
                return Err(SemaError::new(
                    "window() requires named argument 'on'",
                    provenance.span,
                ));
            }
        }
        (PackId::Plan, "dim") => {
            for arg in args {
                match arg.name.as_deref() {
                    None => {
                        if seen.contains("target") {
                            return Err(SemaError::new(
                                "duplicate argument 'target' in dim()",
                                arg.span,
                            ));
                        }
                        if seen.contains("from") || seen.contains("to") {
                            return Err(SemaError::new(
                                "dim() cannot combine positional endpoints with 'from'/'to'",
                                arg.span,
                            ));
                        }
                        if positional_args.len() >= 2 {
                            return Err(SemaError::new(
                                "dim() accepts at most two positional endpoint arguments",
                                arg.span,
                            ));
                        }
                        expect_endpoint_or_point_scaled(
                            &arg.value, "target", arg.span, unit_scale,
                        )?;
                        positional_args.push(arg.value.clone());
                    }
                    Some(name) => match name {
                        "target" => {
                            if !positional_args.is_empty() {
                                return Err(SemaError::new(
                                    "duplicate argument 'target' in dim()",
                                    arg.span,
                                ));
                            }
                            claim_canonical_arg(&mut seen, "target", "dim", arg.span)?;
                            if seen.contains("from") || seen.contains("to") {
                                return Err(SemaError::new(
                                    "dim() cannot combine 'target' with 'from'/'to'",
                                    arg.span,
                                ));
                            }
                            expect_endpoint_or_point_scaled(
                                &arg.value, "target", arg.span, unit_scale,
                            )?;
                            named_args.insert(String::from("target"), arg.value.clone());
                        }
                        "from" => {
                            if !positional_args.is_empty() {
                                return Err(SemaError::new(
                                    "dim() cannot combine positional endpoints with 'from'/'to'",
                                    arg.span,
                                ));
                            }
                            claim_canonical_arg(&mut seen, "from", "dim", arg.span)?;
                            if seen.contains("target") {
                                return Err(SemaError::new(
                                    "dim() cannot combine 'target' with 'from'/'to'",
                                    arg.span,
                                ));
                            }
                            expect_endpoint_or_point_scaled(
                                &arg.value, "from", arg.span, unit_scale,
                            )?;
                            named_args.insert(String::from("from"), arg.value.clone());
                        }
                        "to" => {
                            if !positional_args.is_empty() {
                                return Err(SemaError::new(
                                    "dim() cannot combine positional endpoints with 'from'/'to'",
                                    arg.span,
                                ));
                            }
                            claim_canonical_arg(&mut seen, "to", "dim", arg.span)?;
                            if seen.contains("target") {
                                return Err(SemaError::new(
                                    "dim() cannot combine 'target' with 'from'/'to'",
                                    arg.span,
                                ));
                            }
                            expect_endpoint_or_point_scaled(
                                &arg.value, "to", arg.span, unit_scale,
                            )?;
                            named_args.insert(String::from("to"), arg.value.clone());
                        }
                        "label" => {
                            claim_canonical_arg(&mut seen, "label", "dim", arg.span)?;
                            expect_str(&arg.value, "label", arg.span)?;
                            named_args.insert(String::from("label"), arg.value.clone());
                        }
                        "offset" => {
                            claim_canonical_arg(&mut seen, "offset", "dim", arg.span)?;
                            expect_bounded_coord_scaled(
                                &arg.value, "offset", arg.span, unit_scale,
                            )?;
                            named_args.insert(String::from("offset"), arg.value.clone());
                        }
                        other => {
                            return Err(SemaError::new(
                                format!("unknown argument '{other}' in dim()"),
                                arg.span,
                            ));
                        }
                    },
                }
            }
            let has_from = seen.contains("from");
            let has_to = seen.contains("to");
            if has_from != has_to {
                return Err(SemaError::new(
                    "dim() requires both 'from' and 'to' when specifying endpoints",
                    provenance.span,
                ));
            }
            if positional_args.is_empty() && !seen.contains("target") && !(has_from && has_to) {
                return Err(SemaError::new(
                    "dim() requires a target wall/endpoint, positional endpoint(s), or both 'from' and 'to'",
                    provenance.span,
                ));
            }
        }
        (PackId::Cad2d, "poly") => {
            for arg in args {
                let Some(name) = arg.name.as_deref() else {
                    return Err(SemaError::new(
                        "poly() accepts named arguments only (points, closed, fillet, layer, style, dashed, stroke_width)",
                        arg.span,
                    ));
                };
                match name {
                    "points" => {
                        claim_canonical_arg(&mut seen, "points", "poly", arg.span)?;
                        expect_point_list_scaled(&arg.value, arg.span, unit_scale)?;
                        named_args.insert(String::from("points"), arg.value.clone());
                    }
                    "closed" => {
                        claim_canonical_arg(&mut seen, "closed", "poly", arg.span)?;
                        expect_bool(&arg.value, "closed", arg.span)?;
                        named_args.insert(String::from("closed"), arg.value.clone());
                    }
                    "dashed" => {
                        claim_canonical_arg(&mut seen, "dashed", "poly", arg.span)?;
                        expect_bool(&arg.value, "dashed", arg.span)?;
                        named_args.insert(String::from("dashed"), arg.value.clone());
                    }
                    "fillet" => {
                        claim_canonical_arg(&mut seen, "fillet", "poly", arg.span)?;
                        expect_bounded_nonneg_scaled(&arg.value, "fillet", arg.span, unit_scale)?;
                        named_args.insert(String::from("fillet"), arg.value.clone());
                    }
                    "layer" => {
                        claim_canonical_arg(&mut seen, "layer", "poly", arg.span)?;
                        expect_layer_name(&arg.value, arg.span)?;
                        named_args.insert(String::from("layer"), arg.value.clone());
                    }
                    "style" => {
                        claim_canonical_arg(&mut seen, "style", "poly", arg.span)?;
                        let raw = expect_ident_or_str(&arg.value, "style", arg.span)?;
                        if !matches!(raw.as_str(), "solid" | "dashed" | "dotted") {
                            return Err(SemaError::new(
                                format!(
                                    "unknown poly style '{raw}'; expected \"solid\", \"dashed\", or \"dotted\""
                                ),
                                arg.span,
                            ));
                        }
                        named_args.insert(String::from("style"), arg.value.clone());
                    }
                    "stroke_width" => {
                        claim_canonical_arg(&mut seen, "stroke_width", "poly", arg.span)?;
                        expect_bounded_extent(&arg.value, "stroke_width", arg.span)?;
                        named_args.insert(String::from("stroke_width"), arg.value.clone());
                    }
                    other => {
                        return Err(SemaError::new(
                            format!("unknown argument '{other}' in poly()"),
                            arg.span,
                        ));
                    }
                }
            }
            if !seen.contains("points") {
                return Err(SemaError::new(
                    "poly() requires named argument 'points=[[x, y], ...]'",
                    provenance.span,
                ));
            }
        }
        (PackId::Cad2d, "arc") => {
            for arg in args {
                let Some(name) = arg.name.as_deref() else {
                    return Err(SemaError::new(
                        "arc() accepts named arguments only (cx, cy, r, radius, start, end, start_deg, end_deg, ccw, layer, style)",
                        arg.span,
                    ));
                };
                match name {
                    "cx" => {
                        claim_canonical_arg(&mut seen, "cx", "arc", arg.span)?;
                        expect_bounded_coord_scaled(&arg.value, "cx", arg.span, unit_scale)?;
                        named_args.insert(String::from("cx"), arg.value.clone());
                    }
                    "cy" => {
                        claim_canonical_arg(&mut seen, "cy", "arc", arg.span)?;
                        expect_bounded_coord_scaled(&arg.value, "cy", arg.span, unit_scale)?;
                        named_args.insert(String::from("cy"), arg.value.clone());
                    }
                    "r" | "radius" => {
                        claim_canonical_arg(&mut seen, "r", "arc", arg.span)?;
                        expect_bounded_extent_scaled(&arg.value, name, arg.span, unit_scale)?;
                        named_args.insert(String::from("r"), arg.value.clone());
                    }
                    "start" | "start_deg" => {
                        claim_canonical_arg(&mut seen, "start", "arc", arg.span)?;
                        expect_bounded_coord(&arg.value, name, arg.span)?;
                        named_args.insert(String::from("start"), arg.value.clone());
                    }
                    "end" | "end_deg" => {
                        claim_canonical_arg(&mut seen, "end", "arc", arg.span)?;
                        expect_bounded_coord(&arg.value, name, arg.span)?;
                        named_args.insert(String::from("end"), arg.value.clone());
                    }
                    "ccw" => {
                        claim_canonical_arg(&mut seen, "ccw", "arc", arg.span)?;
                        expect_bool(&arg.value, "ccw", arg.span)?;
                        named_args.insert(String::from("ccw"), arg.value.clone());
                    }
                    "layer" => {
                        claim_canonical_arg(&mut seen, "layer", "arc", arg.span)?;
                        expect_layer_name(&arg.value, arg.span)?;
                        named_args.insert(String::from("layer"), arg.value.clone());
                    }
                    "style" => {
                        claim_canonical_arg(&mut seen, "style", "arc", arg.span)?;
                        let raw = expect_ident_or_str(&arg.value, "style", arg.span)?;
                        if !matches!(raw.as_str(), "solid" | "dashed" | "dotted") {
                            return Err(SemaError::new(
                                format!("unknown arc style '{raw}'"),
                                arg.span,
                            ));
                        }
                        named_args.insert(String::from("style"), arg.value.clone());
                    }
                    other => {
                        return Err(SemaError::new(
                            format!("unknown argument '{other}' in arc()"),
                            arg.span,
                        ));
                    }
                }
            }
            if !seen.contains("cx")
                || !seen.contains("cy")
                || !seen.contains("r")
                || !seen.contains("start")
                || !seen.contains("end")
            {
                return Err(SemaError::new(
                    "arc() requires named arguments 'cx', 'cy', 'r' (or 'radius'), 'start' (or 'start_deg'), and 'end' (or 'end_deg')",
                    provenance.span,
                ));
            }
        }
        (PackId::Cad2d, "hole") => {
            for arg in args {
                let Some(name) = arg.name.as_deref() else {
                    return Err(SemaError::new(
                        "hole() accepts named arguments only (cx, cy, d, r, min_wall, layer, label, target)",
                        arg.span,
                    ));
                };
                match name {
                    "cx" => {
                        claim_canonical_arg(&mut seen, "cx", "hole", arg.span)?;
                        expect_bounded_coord_scaled(&arg.value, "cx", arg.span, unit_scale)?;
                        named_args.insert(String::from("cx"), arg.value.clone());
                    }
                    "cy" => {
                        claim_canonical_arg(&mut seen, "cy", "hole", arg.span)?;
                        expect_bounded_coord_scaled(&arg.value, "cy", arg.span, unit_scale)?;
                        named_args.insert(String::from("cy"), arg.value.clone());
                    }
                    "d" => {
                        claim_canonical_arg(&mut seen, "d", "hole", arg.span)?;
                        if seen.contains("r") {
                            return Err(SemaError::new(
                                "hole() cannot specify both diameter 'd' and radius 'r'",
                                arg.span,
                            ));
                        }
                        expect_bounded_extent_scaled(&arg.value, "d", arg.span, unit_scale)?;
                        named_args.insert(String::from("d"), arg.value.clone());
                    }
                    "r" => {
                        claim_canonical_arg(&mut seen, "r", "hole", arg.span)?;
                        if seen.contains("d") {
                            return Err(SemaError::new(
                                "hole() cannot specify both diameter 'd' and radius 'r'",
                                arg.span,
                            ));
                        }
                        expect_bounded_extent_scaled(&arg.value, "r", arg.span, unit_scale)?;
                        named_args.insert(String::from("r"), arg.value.clone());
                    }
                    "min_wall" => {
                        claim_canonical_arg(&mut seen, "min_wall", "hole", arg.span)?;
                        expect_bounded_extent_scaled(&arg.value, "min_wall", arg.span, unit_scale)?;
                        named_args.insert(String::from("min_wall"), arg.value.clone());
                    }
                    "layer" => {
                        claim_canonical_arg(&mut seen, "layer", "hole", arg.span)?;
                        expect_layer_name(&arg.value, arg.span)?;
                        named_args.insert(String::from("layer"), arg.value.clone());
                    }
                    "label" => {
                        claim_canonical_arg(&mut seen, "label", "hole", arg.span)?;
                        expect_str(&arg.value, "label", arg.span)?;
                        named_args.insert(String::from("label"), arg.value.clone());
                    }
                    "target" => {
                        claim_canonical_arg(&mut seen, "target", "hole", arg.span)?;
                        expect_endpoint_or_ident(&arg.value, "target", arg.span)?;
                        named_args.insert(String::from("target"), arg.value.clone());
                    }
                    other => {
                        return Err(SemaError::new(
                            format!("unknown argument '{other}' in hole()"),
                            arg.span,
                        ));
                    }
                }
            }
            if !seen.contains("cx")
                || !seen.contains("cy")
                || (!seen.contains("d") && !seen.contains("r"))
            {
                return Err(SemaError::new(
                    "hole() requires 'cx', 'cy', and either 'd' or 'r'",
                    provenance.span,
                ));
            }
        }
        (PackId::Cad2d, "fillet") => {
            for arg in args {
                match arg.name.as_deref() {
                    None => {
                        if !positional_args.is_empty() {
                            return Err(SemaError::new(
                                "fillet() accepts at most one positional target argument",
                                arg.span,
                            ));
                        }
                        claim_canonical_arg(&mut seen, "target", "fillet", arg.span)?;
                        expect_endpoint_or_ident(&arg.value, "target", arg.span)?;
                        positional_args.push(arg.value.clone());
                        named_args.insert(String::from("target"), arg.value.clone());
                    }
                    Some(name) => match name {
                        "target" => {
                            claim_canonical_arg(&mut seen, "target", "fillet", arg.span)?;
                            expect_endpoint_or_ident(&arg.value, "target", arg.span)?;
                            named_args.insert(String::from("target"), arg.value.clone());
                        }
                        "r" | "radius" => {
                            claim_canonical_arg(&mut seen, "r", "fillet", arg.span)?;
                            expect_bounded_extent_scaled(&arg.value, name, arg.span, unit_scale)?;
                            named_args.insert(String::from("r"), arg.value.clone());
                        }
                        "vertex" => {
                            claim_canonical_arg(&mut seen, "vertex", "fillet", arg.span)?;
                            expect_bounded_nonneg(&arg.value, "vertex", arg.span)?;
                            named_args.insert(String::from("vertex"), arg.value.clone());
                        }
                        "at" => {
                            claim_canonical_arg(&mut seen, "vertex", "fillet", arg.span)?;
                            if matches!(&arg.value, Value::List(_)) {
                                expect_point_2d_scaled(&arg.value, "at", arg.span, unit_scale)?;
                            } else {
                                expect_bounded_nonneg(&arg.value, "at", arg.span)?;
                            }
                            named_args.insert(String::from("at"), arg.value.clone());
                        }
                        "layer" => {
                            claim_canonical_arg(&mut seen, "layer", "fillet", arg.span)?;
                            expect_layer_name(&arg.value, arg.span)?;
                            named_args.insert(String::from("layer"), arg.value.clone());
                        }
                        other => {
                            return Err(SemaError::new(
                                format!("unknown argument '{other}' in fillet()"),
                                arg.span,
                            ));
                        }
                    },
                }
            }
            if !seen.contains("r") {
                return Err(SemaError::new(
                    "fillet() requires radius argument 'r' (or 'radius')",
                    provenance.span,
                ));
            }
            if !seen.contains("target") && !seen.contains("vertex") {
                return Err(SemaError::new(
                    "fillet() requires a target profile or vertex/at location",
                    provenance.span,
                ));
            }
        }
        (PackId::Cad2d, "centerline") => {
            let mut form: Option<&'static str> = None;
            for arg in args {
                match arg.name.as_deref() {
                    None => {
                        if !positional_args.is_empty() {
                            return Err(SemaError::new(
                                "centerline() accepts at most one positional target argument",
                                arg.span,
                            ));
                        }
                        claim_canonical_arg(&mut seen, "target", "centerline", arg.span)?;
                        if let Some(existing) = form
                            && existing != "target"
                        {
                            return Err(SemaError::new(
                                format!("centerline() cannot combine 'target' with {existing}"),
                                arg.span,
                            ));
                        }
                        form = Some("target");
                        expect_endpoint_or_ident(&arg.value, "target", arg.span)?;
                        positional_args.push(arg.value.clone());
                        named_args.insert(String::from("target"), arg.value.clone());
                    }
                    Some(name) => match name {
                        "target" => {
                            claim_canonical_arg(&mut seen, "target", "centerline", arg.span)?;
                            if let Some(existing) = form
                                && existing != "target"
                            {
                                return Err(SemaError::new(
                                    format!("centerline() cannot combine 'target' with {existing}"),
                                    arg.span,
                                ));
                            }
                            form = Some("target");
                            expect_endpoint_or_ident(&arg.value, "target", arg.span)?;
                            named_args.insert(String::from("target"), arg.value.clone());
                        }
                        "from" => {
                            claim_canonical_arg(&mut seen, "from", "centerline", arg.span)?;
                            if let Some(existing) = form
                                && existing != "from/to"
                            {
                                return Err(SemaError::new(
                                    format!(
                                        "centerline() cannot combine 'from'/'to' with {existing}"
                                    ),
                                    arg.span,
                                ));
                            }
                            form = Some("from/to");
                            expect_endpoint_or_point_scaled(
                                &arg.value, "from", arg.span, unit_scale,
                            )?;
                            named_args.insert(String::from("from"), arg.value.clone());
                        }
                        "to" => {
                            claim_canonical_arg(&mut seen, "to", "centerline", arg.span)?;
                            if let Some(existing) = form
                                && existing != "from/to"
                            {
                                return Err(SemaError::new(
                                    format!(
                                        "centerline() cannot combine 'from'/'to' with {existing}"
                                    ),
                                    arg.span,
                                ));
                            }
                            form = Some("from/to");
                            expect_endpoint_or_point_scaled(
                                &arg.value, "to", arg.span, unit_scale,
                            )?;
                            named_args.insert(String::from("to"), arg.value.clone());
                        }
                        "x0" | "y0" | "x1" | "y1" => {
                            let key = match name {
                                "x0" => "x0",
                                "y0" => "y0",
                                "x1" => "x1",
                                _ => "y1",
                            };
                            claim_canonical_arg(&mut seen, key, "centerline", arg.span)?;
                            if let Some(existing) = form
                                && existing != "x0/y0/x1/y1"
                            {
                                return Err(SemaError::new(
                                    format!(
                                        "centerline() cannot combine explicit coordinates with {existing}"
                                    ),
                                    arg.span,
                                ));
                            }
                            form = Some("x0/y0/x1/y1");
                            expect_bounded_coord_scaled(&arg.value, key, arg.span, unit_scale)?;
                            named_args.insert(key.to_owned(), arg.value.clone());
                        }
                        "cx" | "cy" => {
                            let key = if name == "cx" { "cx" } else { "cy" };
                            claim_canonical_arg(&mut seen, key, "centerline", arg.span)?;
                            if let Some(existing) = form
                                && existing != "cx/cy/r"
                            {
                                return Err(SemaError::new(
                                    format!(
                                        "centerline() cannot combine explicit circle 'cx'/'cy'/'r' with {existing}"
                                    ),
                                    arg.span,
                                ));
                            }
                            form = Some("cx/cy/r");
                            expect_bounded_coord_scaled(&arg.value, key, arg.span, unit_scale)?;
                            named_args.insert(key.to_owned(), arg.value.clone());
                        }
                        "r" => {
                            claim_canonical_arg(&mut seen, "r", "centerline", arg.span)?;
                            if let Some(existing) = form
                                && existing != "cx/cy/r"
                            {
                                return Err(SemaError::new(
                                    format!(
                                        "centerline() cannot combine explicit circle 'cx'/'cy'/'r' with {existing}"
                                    ),
                                    arg.span,
                                ));
                            }
                            form = Some("cx/cy/r");
                            expect_bounded_extent_scaled(&arg.value, "r", arg.span, unit_scale)?;
                            named_args.insert(String::from("r"), arg.value.clone());
                        }
                        "extend" => {
                            claim_canonical_arg(&mut seen, "extend", "centerline", arg.span)?;
                            expect_bounded_nonneg_scaled(
                                &arg.value, "extend", arg.span, unit_scale,
                            )?;
                            named_args.insert(String::from("extend"), arg.value.clone());
                        }
                        "layer" => {
                            claim_canonical_arg(&mut seen, "layer", "centerline", arg.span)?;
                            expect_layer_name(&arg.value, arg.span)?;
                            named_args.insert(String::from("layer"), arg.value.clone());
                        }
                        other => {
                            return Err(SemaError::new(
                                format!("unknown argument '{other}' in centerline()"),
                                arg.span,
                            ));
                        }
                    },
                }
            }
            match form {
                None => {
                    return Err(SemaError::new(
                        "centerline() requires a target identifier, both 'from' and 'to', explicit 'x0'/'y0'/'x1'/'y1', or explicit 'cx'/'cy'/'r'",
                        provenance.span,
                    ));
                }
                Some("target") => {}
                Some("from/to") => {
                    if !seen.contains("from") || !seen.contains("to") {
                        return Err(SemaError::new(
                            "centerline() requires both 'from' and 'to' endpoints",
                            provenance.span,
                        ));
                    }
                }
                Some("x0/y0/x1/y1") => {
                    if !seen.contains("x0")
                        || !seen.contains("y0")
                        || !seen.contains("x1")
                        || !seen.contains("y1")
                    {
                        return Err(SemaError::new(
                            "centerline() requires all of 'x0', 'y0', 'x1', and 'y1'",
                            provenance.span,
                        ));
                    }
                }
                Some("cx/cy/r") => {
                    if !seen.contains("cx") || !seen.contains("cy") || !seen.contains("r") {
                        return Err(SemaError::new(
                            "centerline() requires all of 'cx', 'cy', and 'r'",
                            provenance.span,
                        ));
                    }
                }
                Some(_) => {}
            }
        }
        (PackId::Cad2d, "hatch") => {
            for arg in args {
                match arg.name.as_deref() {
                    None => {
                        if !positional_args.is_empty() {
                            return Err(SemaError::new(
                                "hatch() accepts at most one positional target argument",
                                arg.span,
                            ));
                        }
                        claim_canonical_arg(&mut seen, "target", "hatch", arg.span)?;
                        expect_endpoint_or_ident(&arg.value, "target", arg.span)?;
                        positional_args.push(arg.value.clone());
                        named_args.insert(String::from("target"), arg.value.clone());
                    }
                    Some(name) => match name {
                        "target" => {
                            claim_canonical_arg(&mut seen, "target", "hatch", arg.span)?;
                            expect_endpoint_or_ident(&arg.value, "target", arg.span)?;
                            named_args.insert(String::from("target"), arg.value.clone());
                        }
                        "pattern" => {
                            claim_canonical_arg(&mut seen, "pattern", "hatch", arg.span)?;
                            let raw = expect_ident_or_str(&arg.value, "pattern", arg.span)?;
                            if !matches!(raw.as_str(), "ansi31" | "cross") {
                                return Err(SemaError::new(
                                    format!(
                                        "unknown hatch pattern '{raw}'; expected \"ansi31\" or \"cross\""
                                    ),
                                    arg.span,
                                ));
                            }
                            named_args.insert(String::from("pattern"), arg.value.clone());
                        }
                        "spacing" => {
                            claim_canonical_arg(&mut seen, "spacing", "hatch", arg.span)?;
                            expect_bounded_extent_scaled(
                                &arg.value, "spacing", arg.span, unit_scale,
                            )?;
                            named_args.insert(String::from("spacing"), arg.value.clone());
                        }
                        "angle" => {
                            claim_canonical_arg(&mut seen, "angle", "hatch", arg.span)?;
                            expect_bounded_coord(&arg.value, "angle", arg.span)?;
                            named_args.insert(String::from("angle"), arg.value.clone());
                        }
                        "layer" => {
                            claim_canonical_arg(&mut seen, "layer", "hatch", arg.span)?;
                            expect_layer_name(&arg.value, arg.span)?;
                            named_args.insert(String::from("layer"), arg.value.clone());
                        }
                        other => {
                            return Err(SemaError::new(
                                format!("unknown argument '{other}' in hatch()"),
                                arg.span,
                            ));
                        }
                    },
                }
            }
            if !seen.contains("target") {
                return Err(SemaError::new(
                    "hatch() requires a target profile identifier",
                    provenance.span,
                ));
            }
        }
        (PackId::Cad2d, "dim_linear") => {
            for arg in args {
                let Some(name) = arg.name.as_deref() else {
                    return Err(SemaError::new(
                        "dim_linear() accepts named arguments only (from, to, offset, label, value, axis, layer)",
                        arg.span,
                    ));
                };
                match name {
                    "from" => {
                        claim_canonical_arg(&mut seen, "from", "dim_linear", arg.span)?;
                        expect_endpoint_or_point_scaled(&arg.value, "from", arg.span, unit_scale)?;
                        named_args.insert(String::from("from"), arg.value.clone());
                    }
                    "to" => {
                        claim_canonical_arg(&mut seen, "to", "dim_linear", arg.span)?;
                        expect_endpoint_or_point_scaled(&arg.value, "to", arg.span, unit_scale)?;
                        named_args.insert(String::from("to"), arg.value.clone());
                    }
                    "offset" => {
                        claim_canonical_arg(&mut seen, "offset", "dim_linear", arg.span)?;
                        expect_bounded_coord_scaled(&arg.value, "offset", arg.span, unit_scale)?;
                        named_args.insert(String::from("offset"), arg.value.clone());
                    }
                    "value" => {
                        claim_canonical_arg(&mut seen, "value", "dim_linear", arg.span)?;
                        expect_bounded_extent_scaled(&arg.value, "value", arg.span, unit_scale)?;
                        named_args.insert(String::from("value"), arg.value.clone());
                    }
                    "label" => {
                        claim_canonical_arg(&mut seen, "label", "dim_linear", arg.span)?;
                        expect_str(&arg.value, "label", arg.span)?;
                        named_args.insert(String::from("label"), arg.value.clone());
                    }
                    "layer" => {
                        claim_canonical_arg(&mut seen, "layer", "dim_linear", arg.span)?;
                        expect_layer_name(&arg.value, arg.span)?;
                        named_args.insert(String::from("layer"), arg.value.clone());
                    }
                    "axis" => {
                        claim_canonical_arg(&mut seen, "axis", "dim_linear", arg.span)?;
                        let raw = expect_ident_or_str(&arg.value, "axis", arg.span)?;
                        if !matches!(raw.as_str(), "x" | "y" | "aligned") {
                            return Err(SemaError::new(
                                format!(
                                    "unknown dim_linear axis '{raw}'; expected \"x\", \"y\", or \"aligned\""
                                ),
                                arg.span,
                            ));
                        }
                        named_args.insert(String::from("axis"), arg.value.clone());
                    }
                    other => {
                        return Err(SemaError::new(
                            format!("unknown argument '{other}' in dim_linear()"),
                            arg.span,
                        ));
                    }
                }
            }
            if !seen.contains("from") || !seen.contains("to") {
                return Err(SemaError::new(
                    "dim_linear() requires named arguments 'from' and 'to'",
                    provenance.span,
                ));
            }
        }
        (PackId::Cad2d, "dim_rad") => {
            let mut form: Option<&'static str> = None;
            for arg in args {
                match arg.name.as_deref() {
                    None => {
                        if !positional_args.is_empty() {
                            return Err(SemaError::new(
                                "dim_rad() accepts at most one positional target argument",
                                arg.span,
                            ));
                        }
                        claim_canonical_arg(&mut seen, "target", "dim_rad", arg.span)?;
                        if let Some(existing) = form
                            && existing != "target"
                        {
                            return Err(SemaError::new(
                                format!("dim_rad() cannot combine 'target' with {existing}"),
                                arg.span,
                            ));
                        }
                        form = Some("target");
                        expect_endpoint_or_ident(&arg.value, "target", arg.span)?;
                        positional_args.push(arg.value.clone());
                        named_args.insert(String::from("target"), arg.value.clone());
                    }
                    Some(name) => match name {
                        "target" => {
                            claim_canonical_arg(&mut seen, "target", "dim_rad", arg.span)?;
                            if let Some(existing) = form
                                && existing != "target"
                            {
                                return Err(SemaError::new(
                                    format!("dim_rad() cannot combine 'target' with {existing}"),
                                    arg.span,
                                ));
                            }
                            form = Some("target");
                            expect_endpoint_or_ident(&arg.value, "target", arg.span)?;
                            named_args.insert(String::from("target"), arg.value.clone());
                        }
                        "cx" | "cy" => {
                            let key = if name == "cx" { "cx" } else { "cy" };
                            claim_canonical_arg(&mut seen, key, "dim_rad", arg.span)?;
                            if let Some(existing) = form
                                && existing != "cx/cy/r"
                            {
                                return Err(SemaError::new(
                                    format!(
                                        "dim_rad() cannot combine explicit 'cx'/'cy'/'r' with {existing}"
                                    ),
                                    arg.span,
                                ));
                            }
                            form = Some("cx/cy/r");
                            expect_bounded_coord_scaled(&arg.value, key, arg.span, unit_scale)?;
                            named_args.insert(key.to_owned(), arg.value.clone());
                        }
                        "r" => {
                            claim_canonical_arg(&mut seen, "r", "dim_rad", arg.span)?;
                            if let Some(existing) = form
                                && existing != "cx/cy/r"
                            {
                                return Err(SemaError::new(
                                    format!(
                                        "dim_rad() cannot combine explicit 'cx'/'cy'/'r' with {existing}"
                                    ),
                                    arg.span,
                                ));
                            }
                            form = Some("cx/cy/r");
                            expect_bounded_extent_scaled(&arg.value, "r", arg.span, unit_scale)?;
                            named_args.insert(String::from("r"), arg.value.clone());
                        }
                        "angle" => {
                            claim_canonical_arg(&mut seen, "angle", "dim_rad", arg.span)?;
                            expect_bounded_coord(&arg.value, "angle", arg.span)?;
                            named_args.insert(String::from("angle"), arg.value.clone());
                        }
                        "offset" => {
                            claim_canonical_arg(&mut seen, "offset", "dim_rad", arg.span)?;
                            expect_bounded_coord_scaled(
                                &arg.value, "offset", arg.span, unit_scale,
                            )?;
                            named_args.insert(String::from("offset"), arg.value.clone());
                        }
                        "value" => {
                            claim_canonical_arg(&mut seen, "value", "dim_rad", arg.span)?;
                            expect_bounded_extent_scaled(
                                &arg.value, "value", arg.span, unit_scale,
                            )?;
                            named_args.insert(String::from("value"), arg.value.clone());
                        }
                        "diameter" => {
                            claim_canonical_arg(&mut seen, "diameter", "dim_rad", arg.span)?;
                            expect_bool(&arg.value, "diameter", arg.span)?;
                            named_args.insert(String::from("diameter"), arg.value.clone());
                        }
                        "label" => {
                            claim_canonical_arg(&mut seen, "label", "dim_rad", arg.span)?;
                            expect_str(&arg.value, "label", arg.span)?;
                            named_args.insert(String::from("label"), arg.value.clone());
                        }
                        "layer" => {
                            claim_canonical_arg(&mut seen, "layer", "dim_rad", arg.span)?;
                            expect_layer_name(&arg.value, arg.span)?;
                            named_args.insert(String::from("layer"), arg.value.clone());
                        }
                        other => {
                            return Err(SemaError::new(
                                format!("unknown argument '{other}' in dim_rad()"),
                                arg.span,
                            ));
                        }
                    },
                }
            }
            match form {
                None => {
                    return Err(SemaError::new(
                        "dim_rad() requires a target hole/arc or explicit 'cx', 'cy', 'r'",
                        provenance.span,
                    ));
                }
                Some("target") => {}
                Some("cx/cy/r") => {
                    if !seen.contains("cx") || !seen.contains("cy") || !seen.contains("r") {
                        return Err(SemaError::new(
                            "dim_rad() requires all of 'cx', 'cy', and 'r'",
                            provenance.span,
                        ));
                    }
                }
                Some(_) => {}
            }
        }
        (PackId::Cad2d, "import_proj") => {
            let mut asset_path: Option<String> = None;
            for arg in args {
                match arg.name.as_deref() {
                    None => {
                        if !positional_args.is_empty() {
                            return Err(SemaError::new(
                                "import_proj() accepts at most one positional argument (path)",
                                arg.span,
                            ));
                        }
                        claim_canonical_arg(&mut seen, "path", "import_proj", arg.span)?;
                        let p = expect_str(&arg.value, "path", arg.span)?;
                        asset_path = Some(p);
                        positional_args.push(arg.value.clone());
                        named_args.insert(String::from("path"), arg.value.clone());
                    }
                    Some(name) => match name {
                        "path" => {
                            claim_canonical_arg(&mut seen, "path", "import_proj", arg.span)?;
                            let p = expect_str(&arg.value, "path", arg.span)?;
                            asset_path = Some(p);
                            named_args.insert(String::from("path"), arg.value.clone());
                        }
                        "label" => {
                            claim_canonical_arg(&mut seen, "label", "import_proj", arg.span)?;
                            expect_str(&arg.value, "label", arg.span)?;
                            named_args.insert(String::from("label"), arg.value.clone());
                        }
                        "layer" => {
                            claim_canonical_arg(&mut seen, "layer", "import_proj", arg.span)?;
                            expect_layer_name(&arg.value, arg.span)?;
                            named_args.insert(String::from("layer"), arg.value.clone());
                        }
                        "role" => {
                            claim_canonical_arg(&mut seen, "role", "import_proj", arg.span)?;
                            let raw = expect_ident_or_str(&arg.value, "role", arg.span)?;
                            if !matches!(raw.as_str(), "elevation" | "plan" | "section") {
                                return Err(SemaError::new(
                                    format!(
                                        "unknown import_proj role '{raw}'; expected \"elevation\", \"plan\", or \"section\""
                                    ),
                                    arg.span,
                                ));
                            }
                            named_args.insert(String::from("role"), arg.value.clone());
                        }
                        "x" => {
                            claim_canonical_arg(&mut seen, "x", "import_proj", arg.span)?;
                            expect_bounded_coord_scaled(&arg.value, "x", arg.span, unit_scale)?;
                            named_args.insert(String::from("x"), arg.value.clone());
                        }
                        "y" => {
                            claim_canonical_arg(&mut seen, "y", "import_proj", arg.span)?;
                            expect_bounded_coord_scaled(&arg.value, "y", arg.span, unit_scale)?;
                            named_args.insert(String::from("y"), arg.value.clone());
                        }
                        "w" => {
                            claim_canonical_arg(&mut seen, "w", "import_proj", arg.span)?;
                            expect_bounded_extent_scaled(&arg.value, "w", arg.span, unit_scale)?;
                            named_args.insert(String::from("w"), arg.value.clone());
                        }
                        "h" => {
                            claim_canonical_arg(&mut seen, "h", "import_proj", arg.span)?;
                            expect_bounded_extent_scaled(&arg.value, "h", arg.span, unit_scale)?;
                            named_args.insert(String::from("h"), arg.value.clone());
                        }
                        "scale" => {
                            claim_canonical_arg(&mut seen, "scale", "import_proj", arg.span)?;
                            expect_bounded_extent(&arg.value, "scale", arg.span)?;
                            named_args.insert(String::from("scale"), arg.value.clone());
                        }
                        other => {
                            return Err(SemaError::new(
                                format!("unknown argument '{other}' in import_proj()"),
                                arg.span,
                            ));
                        }
                    },
                }
            }
            let Some(path) = asset_path else {
                return Err(SemaError::new(
                    "import_proj() requires a string asset path argument",
                    provenance.span,
                ));
            };
            imported_assets.insert(path);
        }
        _ => {
            return Err(SemaError::new(
                format!("unknown item '{callee}' in pack '{}'", pack_id.as_str()),
                provenance.span,
            ));
        }
    }

    Ok(ResolvedItem {
        id,
        callee: callee.to_owned(),
        positional_args,
        named_args,
        pipes: pipes.to_vec(),
        parent_id,
        provenance,
    })
}

fn build_node(
    pack_id: PackId,
    id: String,
    kind: NodeKind,
    args: &[Arg],
    parent_id: Option<String>,
    provenance: SourceProvenance,
    unit_scale: f64,
) -> Result<ResolvedNode, SemaError> {
    let mut seen = BTreeSet::new();
    let mut saw_positional = false;
    let mut label = None;
    let mut sublabel = None;
    let mut fixed_w = None;
    let mut fixed_h = None;
    let mut pad = None;
    let mut allowed_ports = None;
    let mut dashed = None;
    let mut font_size = None;
    let mut extra_args = BTreeMap::new();

    for arg in args {
        match arg.name.as_deref() {
            None => {
                if saw_positional {
                    return Err(SemaError::new(
                        format!(
                            "{}() accepts at most one positional argument (label)",
                            kind.as_str()
                        ),
                        arg.span,
                    ));
                }
                if !seen.insert(String::from("label")) {
                    return Err(SemaError::new("duplicate argument 'label'", arg.span));
                }
                saw_positional = true;
                label = Some(expect_str(&arg.value, "label", arg.span)?);
            }
            Some(name) => {
                if !seen.insert(name.to_owned()) {
                    return Err(SemaError::new(
                        format!("duplicate argument '{name}' in {}()", kind.as_str()),
                        arg.span,
                    ));
                }
                match name {
                    "label" => label = Some(expect_str(&arg.value, "label", arg.span)?),
                    "sublabel" => sublabel = Some(expect_str(&arg.value, "sublabel", arg.span)?),
                    "w" => {
                        fixed_w = Some(expect_bounded_extent_scaled(
                            &arg.value, "w", arg.span, unit_scale,
                        )?)
                    }
                    "h" => {
                        fixed_h = Some(expect_bounded_extent_scaled(
                            &arg.value, "h", arg.span, unit_scale,
                        )?)
                    }
                    "pad" => {
                        pad = Some(expect_bounded_nonneg_scaled(
                            &arg.value, "pad", arg.span, unit_scale,
                        )?)
                    }
                    "ports" => allowed_ports = Some(expect_ports_list(&arg.value, arg.span)?),
                    "dashed" => dashed = Some(expect_bool(&arg.value, "dashed", arg.span)?),
                    "font_size" => {
                        font_size =
                            Some(expect_bounded_font_size(&arg.value, "font_size", arg.span)?)
                    }
                    other => {
                        if let Some(validated) = validate_extra_node_arg(
                            pack_id, kind, other, &arg.value, arg.span, unit_scale,
                        )? {
                            extra_args.insert(other.to_owned(), validated);
                        } else {
                            return Err(SemaError::new(
                                format!("unknown argument '{other}' in {}()", kind.as_str()),
                                arg.span,
                            ));
                        }
                    }
                }
            }
        }
    }

    if let (Some(Value::Number(min_a)), Some(Value::Number(max_a))) =
        (extra_args.get("min_area"), extra_args.get("max_area"))
        && min_a > max_a
    {
        return Err(SemaError::new(
            format!(
                "min_area ({min_a}) must be <= max_area ({max_a}) on {} '{}'",
                kind.as_str(),
                id
            ),
            provenance.span,
        ));
    }

    Ok(ResolvedNode {
        id,
        kind,
        label: label.unwrap_or_default(),
        sublabel,
        parent_id,
        fixed_w,
        fixed_h,
        pad,
        allowed_ports: allowed_ports.unwrap_or_else(default_ports),
        dashed: dashed.unwrap_or_else(|| kind.default_dashed()),
        font_size,
        extra_args,
        provenance,
    })
}

fn expect_single_str_arg(dir: &Directive) -> Result<String, SemaError> {
    if dir.args.len() != 1 {
        return Err(SemaError::new(
            format!("{}() requires exactly one string argument", dir.name),
            dir.span,
        ));
    }
    let arg = &dir.args[0];
    if arg.name.is_some() {
        return Err(SemaError::new(
            format!("{}() expects a positional string argument", dir.name),
            arg.span,
        ));
    }
    expect_str(&arg.value, &dir.name, arg.span)
}

fn parse_layout_mode(val: &Value, span: SourceSpan) -> Result<LayoutMode, SemaError> {
    let raw = expect_str(val, "mode", span)?;
    match raw.as_str() {
        "manual" => Ok(LayoutMode::Manual),
        "layered" => Ok(LayoutMode::Layered),
        other => Err(SemaError::new(
            format!("unknown layout mode '{other}'; expected \"manual\" or \"layered\""),
            span,
        )),
    }
}

fn parse_layout_dir(val: &Value, span: SourceSpan) -> Result<LayoutDir, SemaError> {
    let raw = expect_str(val, "dir", span)?;
    match raw.as_str() {
        "lr" => Ok(LayoutDir::Lr),
        "tb" => Ok(LayoutDir::Tb),
        other => Err(SemaError::new(
            format!("unknown layout dir '{other}'; expected \"lr\" or \"tb\""),
            span,
        )),
    }
}

fn parse_layout_directive(dir: &Directive, unit_scale: f64) -> Result<LayoutDirective, SemaError> {
    let mut layout = LayoutDirective::default();
    let mut seen = BTreeSet::new();
    let mut saw_positional = false;

    for arg in &dir.args {
        match arg.name.as_deref() {
            None => {
                if saw_positional {
                    return Err(SemaError::new(
                        "layout() accepts at most one positional argument (mode)",
                        arg.span,
                    ));
                }
                if !seen.insert(String::from("mode")) {
                    return Err(SemaError::new(
                        "duplicate argument 'mode' in layout()",
                        arg.span,
                    ));
                }
                saw_positional = true;
                layout.mode = parse_layout_mode(&arg.value, arg.span)?;
            }
            Some(name) => {
                if !seen.insert(name.to_owned()) {
                    return Err(SemaError::new(
                        format!("duplicate argument '{name}' in layout()"),
                        arg.span,
                    ));
                }
                match name {
                    "mode" => layout.mode = parse_layout_mode(&arg.value, arg.span)?,
                    "dir" => layout.dir = parse_layout_dir(&arg.value, arg.span)?,
                    "rank_gap" => {
                        layout.rank_gap = expect_bounded_nonneg_scaled(
                            &arg.value, "rank_gap", arg.span, unit_scale,
                        )?
                    }
                    "node_gap" => {
                        layout.node_gap = expect_bounded_nonneg_scaled(
                            &arg.value, "node_gap", arg.span, unit_scale,
                        )?
                    }
                    other => {
                        return Err(SemaError::new(
                            format!("unknown argument '{other}' in layout()"),
                            arg.span,
                        ));
                    }
                }
            }
        }
    }

    Ok(layout)
}

fn expect_target_arg(pipe: &PipeCall) -> Result<(String, &[Arg]), SemaError> {
    let Some(first) = pipe.args.first() else {
        return Err(SemaError::new(
            format!("{}() requires a target node identifier", pipe.name),
            pipe.span,
        ));
    };
    if first.name.is_some() {
        return Err(SemaError::new(
            format!(
                "{}() first argument must be a positional target node identifier",
                pipe.name
            ),
            first.span,
        ));
    }
    let Value::Ident(target) = &first.value else {
        return Err(SemaError::new(
            format!("{}() target must be a node identifier", pipe.name),
            first.span,
        ));
    };
    Ok((target.clone(), &pipe.args[1..]))
}

fn parse_directional_args(
    pipe: &PipeCall,
    args: &[Arg],
    unit_scale: f64,
) -> Result<(Option<f64>, bool), SemaError> {
    let mut seen = BTreeSet::new();
    let mut gap = None;
    let mut flush = false;
    for arg in args {
        let Some(name) = arg.name.as_deref() else {
            return Err(SemaError::new(
                format!(
                    "{}() optional arguments must be named (gap, flush)",
                    pipe.name
                ),
                arg.span,
            ));
        };
        if !seen.insert(name.to_owned()) {
            return Err(SemaError::new(
                format!("duplicate argument '{name}' in {}()", pipe.name),
                arg.span,
            ));
        }
        match name {
            "gap" => {
                gap = Some(expect_bounded_nonneg_scaled(
                    &arg.value, "gap", arg.span, unit_scale,
                )?)
            }
            "flush" => flush = expect_bool(&arg.value, "flush", arg.span)?,
            other => {
                return Err(SemaError::new(
                    format!("unknown argument '{other}' in {}()", pipe.name),
                    arg.span,
                ));
            }
        }
    }
    Ok((gap, flush))
}

fn parse_flush_side_args(args: &[Arg]) -> Result<FlushSide, SemaError> {
    let mut side = FlushSide::East;
    let mut seen = false;
    for arg in args {
        let Some(name) = arg.name.as_deref() else {
            return Err(SemaError::new(
                "flush() optional argument must be named (side)",
                arg.span,
            ));
        };
        match name {
            "side" => {
                if seen {
                    return Err(SemaError::new(
                        "duplicate argument 'side' in flush()",
                        arg.span,
                    ));
                }
                seen = true;
                let raw = expect_ident_or_str(&arg.value, "side", arg.span)?;
                side = match raw.as_str() {
                    "east" => FlushSide::East,
                    "west" => FlushSide::West,
                    "north" => FlushSide::North,
                    "south" => FlushSide::South,
                    other => {
                        return Err(SemaError::new(
                            format!(
                                "invalid flush side '{other}'; expected east, west, north, or south"
                            ),
                            arg.span,
                        ));
                    }
                };
            }
            other => {
                return Err(SemaError::new(
                    format!("unknown argument '{other}' in flush()"),
                    arg.span,
                ));
            }
        }
    }
    Ok(side)
}

fn parse_inside_args(args: &[Arg], unit_scale: f64) -> Result<Option<f64>, SemaError> {
    let mut pad = None;
    let mut seen = false;
    for arg in args {
        let Some(name) = arg.name.as_deref() else {
            return Err(SemaError::new(
                "inside() optional argument must be named (pad)",
                arg.span,
            ));
        };
        match name {
            "pad" => {
                if seen {
                    return Err(SemaError::new(
                        "duplicate argument 'pad' in inside()",
                        arg.span,
                    ));
                }
                seen = true;
                pad = Some(expect_bounded_nonneg_scaled(
                    &arg.value, "pad", arg.span, unit_scale,
                )?);
            }
            other => {
                return Err(SemaError::new(
                    format!("unknown argument '{other}' in inside()"),
                    arg.span,
                ));
            }
        }
    }
    Ok(pad)
}

fn expect_str(val: &Value, name: &str, span: SourceSpan) -> Result<String, SemaError> {
    match val {
        Value::Str(s) => Ok(s.clone()),
        _ => Err(SemaError::new(
            format!("argument '{name}' must be a string"),
            span,
        )),
    }
}

fn expect_ident_or_str(val: &Value, name: &str, span: SourceSpan) -> Result<String, SemaError> {
    match val {
        Value::Str(s) | Value::Ident(s) => Ok(s.clone()),
        _ => Err(SemaError::new(
            format!("argument '{name}' must be a string or identifier"),
            span,
        )),
    }
}

fn expect_bool(val: &Value, name: &str, span: SourceSpan) -> Result<bool, SemaError> {
    match val {
        Value::Bool(b) => Ok(*b),
        _ => Err(SemaError::new(
            format!("argument '{name}' must be a boolean"),
            span,
        )),
    }
}

fn expect_pos_number(val: &Value, name: &str, span: SourceSpan) -> Result<f64, SemaError> {
    let Value::Number(n) = val else {
        return Err(SemaError::new(
            format!("argument '{name}' must be a number"),
            span,
        ));
    };
    if !n.is_finite() || *n <= 0.0 {
        return Err(SemaError::new(
            format!("argument '{name}' must be a finite number > 0"),
            span,
        ));
    }
    Ok(*n)
}

fn expect_nonneg_number(val: &Value, name: &str, span: SourceSpan) -> Result<f64, SemaError> {
    let Value::Number(n) = val else {
        return Err(SemaError::new(
            format!("argument '{name}' must be a number"),
            span,
        ));
    };
    if !n.is_finite() || *n < 0.0 {
        return Err(SemaError::new(
            format!("argument '{name}' must be a finite number >= 0"),
            span,
        ));
    }
    Ok(*n)
}

fn expect_bounded_extent(val: &Value, name: &str, span: SourceSpan) -> Result<f64, SemaError> {
    let n = expect_pos_number(val, name, span)?;
    if n < MIN_EXTENT {
        return Err(SemaError::new(
            format!("argument '{name}' must be >= {MIN_EXTENT}"),
            span,
        ));
    }
    if n > MAX_LAYOUT_COORD {
        return Err(SemaError::new(
            format!("argument '{name}' must be <= {MAX_LAYOUT_COORD}"),
            span,
        ));
    }
    Ok(n)
}

fn expect_bounded_nonneg(val: &Value, name: &str, span: SourceSpan) -> Result<f64, SemaError> {
    let n = expect_nonneg_number(val, name, span)?;
    if n > MAX_LAYOUT_COORD {
        return Err(SemaError::new(
            format!("argument '{name}' must be <= {MAX_LAYOUT_COORD}"),
            span,
        ));
    }
    Ok(n)
}

fn expect_bounded_font_size(val: &Value, name: &str, span: SourceSpan) -> Result<f64, SemaError> {
    let n = expect_pos_number(val, name, span)?;
    if n < MIN_EXTENT {
        return Err(SemaError::new(
            format!("argument '{name}' must be >= {MIN_EXTENT}"),
            span,
        ));
    }
    if n > MAX_FONT_SIZE {
        return Err(SemaError::new(
            format!("argument '{name}' must be <= {MAX_FONT_SIZE}"),
            span,
        ));
    }
    Ok(n)
}

fn expect_ports_list(val: &Value, span: SourceSpan) -> Result<BTreeSet<String>, SemaError> {
    let Value::List(items) = val else {
        return Err(SemaError::new(
            "argument 'ports' must be a list of port names",
            span,
        ));
    };
    let mut ports = BTreeSet::new();
    for item in items {
        let port = match item {
            Value::Ident(p) | Value::Str(p) => p.as_str(),
            _ => {
                return Err(SemaError::new(
                    "entries in 'ports' must be port identifiers or strings",
                    span,
                ));
            }
        };
        if !KNOWN_PORTS.contains(&port) {
            return Err(SemaError::new(
                format!("unknown port '{port}'; expected one of north, south, east, west, center"),
                span,
            ));
        }
        if !ports.insert(port.to_owned()) {
            return Err(SemaError::new(
                format!("duplicate port '{port}' in 'ports' list"),
                span,
            ));
        }
    }
    Ok(ports)
}

fn expect_bounded_coord(val: &Value, name: &str, span: SourceSpan) -> Result<f64, SemaError> {
    let Value::Number(n) = val else {
        return Err(SemaError::new(
            format!("argument '{name}' must be a number"),
            span,
        ));
    };
    if !n.is_finite() {
        return Err(SemaError::new(
            format!("argument '{name}' must be a finite number"),
            span,
        ));
    }
    if n.abs() > MAX_LAYOUT_COORD {
        return Err(SemaError::new(
            format!("argument '{name}' magnitude must be <= {MAX_LAYOUT_COORD}"),
            span,
        ));
    }
    Ok(*n)
}

fn expect_cardinal_side(val: &Value, name: &str, span: SourceSpan) -> Result<(), SemaError> {
    let raw = expect_ident_or_str(val, name, span)?;
    if matches!(raw.as_str(), "north" | "south" | "east" | "west") {
        Ok(())
    } else {
        Err(SemaError::new(
            format!("invalid {name} '{raw}'; expected north, south, east, or west"),
            span,
        ))
    }
}

fn expect_endpoint_or_ident(val: &Value, name: &str, span: SourceSpan) -> Result<(), SemaError> {
    match val {
        Value::Ident(_) | Value::PortRef(_) | Value::Str(_) => Ok(()),
        _ => Err(SemaError::new(
            format!("argument '{name}' must be an identifier or endpoint reference"),
            span,
        )),
    }
}

fn sheet_scale_factor(scale: Option<&str>) -> f64 {
    match scale {
        Some("1:2") => 0.5,
        Some("1:5") => 0.2,
        Some("2:1") => 2.0,
        _ => 1.0,
    }
}

/// Computes the effective render-space-per-world-unit scale for `(units, scale)`.
#[must_use]
pub(crate) fn effective_unit_scale(units: &str, scale: Option<&str>) -> f64 {
    match units {
        "px" | "pt" => sculta_scene2d::default_unit_scale(),
        "mm" => (96.0 / 25.4) * sheet_scale_factor(scale),
        "m" => 80.0,
        "in" => 96.0 * sheet_scale_factor(scale),
        _ => sculta_scene2d::default_unit_scale(),
    }
}

fn check_scaled_limit(
    val: f64,
    unit_scale: f64,
    name: &str,
    span: SourceSpan,
) -> Result<(), SemaError> {
    let scaled = val.abs() * unit_scale;
    if !scaled.is_finite() || scaled > MAX_LAYOUT_COORD {
        return Err(SemaError::new(
            format!(
                "argument '{name}' scaled magnitude ({scaled:.3e} in render space) must be <= {MAX_LAYOUT_COORD}"
            ),
            span,
        ));
    }
    Ok(())
}

fn expect_bounded_extent_scaled(
    val: &Value,
    name: &str,
    span: SourceSpan,
    unit_scale: f64,
) -> Result<f64, SemaError> {
    let n = expect_bounded_extent(val, name, span)?;
    check_scaled_limit(n, unit_scale, name, span)?;
    Ok(n)
}

fn expect_bounded_nonneg_scaled(
    val: &Value,
    name: &str,
    span: SourceSpan,
    unit_scale: f64,
) -> Result<f64, SemaError> {
    let n = expect_bounded_nonneg(val, name, span)?;
    check_scaled_limit(n, unit_scale, name, span)?;
    Ok(n)
}

fn expect_bounded_coord_scaled(
    val: &Value,
    name: &str,
    span: SourceSpan,
    unit_scale: f64,
) -> Result<f64, SemaError> {
    let n = expect_bounded_coord(val, name, span)?;
    check_scaled_limit(n, unit_scale, name, span)?;
    Ok(n)
}

fn expect_layer_name(val: &Value, span: SourceSpan) -> Result<String, SemaError> {
    let raw = expect_str(val, "layer", span)?;
    sculta_scene2d::validate_layer_name(&raw).map_err(|reason| {
        SemaError::new(format!("invalid layer name '{raw}': {reason}"), span).with_hint(
            "use a valid DXF layer name without forbidden characters (<>/\\\":;?*|=,`) or reserved built-ins (0, DEFPOINTS, NODES, EDGES, LABELS)",
        )
    })?;
    Ok(raw)
}

fn expect_point_2d_scaled(
    val: &Value,
    name: &str,
    span: SourceSpan,
    unit_scale: f64,
) -> Result<(), SemaError> {
    let Value::List(coords) = val else {
        return Err(SemaError::new(
            format!("argument '{name}' must be a [x, y] coordinate pair"),
            span,
        ));
    };
    if coords.len() != 2 {
        return Err(SemaError::new(
            format!("argument '{name}' must have exactly 2 coordinates [x, y]"),
            span,
        ));
    }
    expect_bounded_coord_scaled(&coords[0], name, span, unit_scale)?;
    expect_bounded_coord_scaled(&coords[1], name, span, unit_scale)?;
    Ok(())
}

fn expect_endpoint_or_point_scaled(
    val: &Value,
    name: &str,
    span: SourceSpan,
    unit_scale: f64,
) -> Result<(), SemaError> {
    match val {
        Value::Ident(_) | Value::PortRef(_) => Ok(()),
        Value::List(_) => expect_point_2d_scaled(val, name, span, unit_scale),
        _ => Err(SemaError::new(
            format!("argument '{name}' must be an endpoint reference or [x, y] coordinate pair"),
            span,
        )),
    }
}

fn expect_point_list_scaled(
    val: &Value,
    span: SourceSpan,
    unit_scale: f64,
) -> Result<(), SemaError> {
    let Value::List(points) = val else {
        return Err(SemaError::new(
            "argument 'points' must be a list of [x, y] coordinate pairs",
            span,
        ));
    };
    if points.len() < 2 {
        return Err(SemaError::new(
            "argument 'points' must contain at least 2 [x, y] coordinate pairs",
            span,
        ));
    }
    for pt in points {
        expect_point_2d_scaled(pt, "points[]", span, unit_scale)?;
    }
    Ok(())
}

fn detect_effective_unit_scale(pack_id: PackId, stmts: &[Stmt]) -> f64 {
    let mut units: Option<&str> = None;
    let mut scale: Option<&str> = None;
    for stmt in stmts {
        if let Stmt::Directive(dir) = stmt {
            if dir.name == "units"
                && units.is_none()
                && dir.args.len() == 1
                && dir.args[0].name.is_none()
                && let Value::Str(u) = &dir.args[0].value
                && pack_id.allowed_units().contains(&u.as_str())
            {
                units = Some(u.as_str());
            } else if dir.name == "canvas" && scale.is_none() && pack_id == PackId::Cad2d {
                for arg in &dir.args {
                    if arg.name.as_deref() == Some("scale")
                        && let Value::Str(s) = &arg.value
                        && VALID_SCALES.contains(&s.as_str())
                    {
                        scale = Some(s.as_str());
                    }
                }
            }
        }
    }
    let resolved_units = units.unwrap_or_else(|| pack_id.default_units());
    effective_unit_scale(resolved_units, scale)
}

fn detect_pack_id(stmts: &[Stmt]) -> Result<PackId, SemaError> {
    let mut detected = None;
    for stmt in stmts {
        if let Stmt::Directive(dir) = stmt
            && dir.name == "pack"
        {
            if detected.is_some() {
                return Err(SemaError::new("duplicate 'pack' directive", dir.span));
            }
            let raw = expect_single_str_arg(dir)?;
            let Some(pack_id) = PackId::parse(&raw) else {
                return Err(
                    SemaError::new(format!("unknown pack '{raw}'"), dir.span).with_hint(
                        "supported packs: \"figure\", \"arch\", \"plan\", \"cad2d\", \"wire\"",
                    ),
                );
            };
            detected = Some(pack_id);
        }
    }
    Ok(detected.unwrap_or(PackId::Figure))
}

/// Runs static Type-1 semantic validation and lowering over a parsed [`Program`].
pub fn analyze(program: &Program) -> Result<ResolvedDiagram, SemaError> {
    let pack_id = detect_pack_id(&program.stmts)?;
    let unit_scale = detect_effective_unit_scale(pack_id, &program.stmts);
    let mut state = SemaState::new(pack_id, unit_scale);
    state.precollect_claimed_ids(&program.stmts);
    state.collect_stmts(&program.stmts, None, None)?;
    let constraints = state.resolve_pipes()?;
    state.check_containment_cycles()?;
    let resolved_edges = state.resolve_edges()?;

    let declared_node_ids = state.nodes.iter().map(|n| n.id.clone()).collect();
    let units = state
        .units
        .unwrap_or_else(|| state.pack_id.default_units().to_owned());

    Ok(ResolvedDiagram {
        pack: state.pack_id.as_str().to_owned(),
        pack_id: state.pack_id,
        units,
        theme: state.theme.unwrap_or(ThemeId::CleanLight),
        canvas_w: state.canvas_w,
        canvas_h: state.canvas_h,
        canvas_pad: state.canvas_pad,
        sheet: state.sheet,
        scale: state.scale,
        layout: state.layout.unwrap_or_default(),
        nodes: state.nodes,
        items: state.items,
        constraints,
        edges: resolved_edges.edges,
        dangling_endpoints: resolved_edges.dangling,
        declared_node_ids,
        declared_edges: resolved_edges.declared_edges,
        valid_declared_edges: resolved_edges.valid_declared_edges,
        imported_assets: state.imported_assets.into_iter().collect(),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use sculta_scene2d::{EdgeRole, NodeKind, StrokeStyle, ThemeId};

    use super::{
        ConstraintOp, FlushSide, LayoutDir, LayoutDirective, LayoutMode, SemaError, analyze,
    };
    use crate::parser::parse;

    fn must_analyze(src: &str) -> super::ResolvedDiagram {
        let prog = parse(src).expect("expected valid syntax");
        analyze(&prog).expect("expected valid semantics")
    }

    fn must_fail(src: &str) -> SemaError {
        let prog = parse(src).expect("expected valid syntax");
        analyze(&prog).expect_err("expected semantic error")
    }

    #[test]
    fn defaults_and_complete_inventory_parity() {
        let src = r#"
a = box("Alpha", sublabel="svc", w=120, h=60, ports=[east, west], font_size=13)
b = node("Beta", dashed=true) | east_of(a, gap=24) | flush(a, side=east)
callout("Note") | north_of(a)
route(a.east -> b.west, role="flow", style="dashed", bidirectional=true, label="req")
"#;
        let diag = must_analyze(src);
        assert_eq!(diag.pack, "figure");
        assert_eq!(diag.units, "px");
        assert_eq!(diag.theme, ThemeId::CleanLight);
        assert_eq!(
            diag.layout,
            LayoutDirective {
                mode: LayoutMode::Manual,
                dir: LayoutDir::Lr,
                rank_gap: 72.0,
                node_gap: 36.0,
            }
        );
        assert_eq!(diag.nodes.len(), 3);
        assert_eq!(
            diag.declared_node_ids,
            BTreeSet::from([
                String::from("a"),
                String::from("b"),
                String::from("callout_1"),
            ])
        );
        assert_eq!(
            diag.declared_edges,
            vec![(String::from("a"), String::from("b"))]
        );
        assert_eq!(diag.valid_declared_edges, diag.declared_edges);
        assert!(diag.dangling_endpoints.is_empty());
        assert_eq!(diag.edges.len(), 1);
        assert_eq!(diag.edges[0].id, "edge_1");
        assert_eq!(diag.edges[0].role, EdgeRole::Flow);
        assert_eq!(diag.edges[0].style, StrokeStyle::Dashed);
        assert!(diag.edges[0].bidirectional);
        assert_eq!(diag.edges[0].label.as_deref(), Some("req"));
        assert!(matches!(
            diag.constraints[1].op,
            ConstraintOp::Flush { ref target, side: FlushSide::East } if target == "a"
        ));
    }

    #[test]
    fn synthetic_ids_skip_user_claimed_forward_declarations() {
        let src = r#"
callout("first")
callout_1 = box("Claimed Callout")
arrow(callout_1 -> callout_2)
arrow(callout_1 -> callout_2, id="edge_1")
"#;
        let diag = must_analyze(src);
        assert!(diag.declared_node_ids.contains("callout_1"));
        assert!(diag.declared_node_ids.contains("callout_2"));
        assert_eq!(diag.edges.len(), 2);
        assert_eq!(diag.edges[0].id, "edge_2");
        assert_eq!(diag.edges[1].id, "edge_1");
    }

    #[test]
    fn rejects_duplicate_node_and_edge_ids_across_blocks() {
        let err = must_fail(
            r#"
z1 = zone("Z1") { a = box("A1") }
z2 = zone("Z2") { a = box("A2") }
"#,
        );
        assert!(err.message.contains("duplicate node identifier 'a'"));

        let err = must_fail(
            r#"
a = box("A")
b = box("B")
arrow(a -> b, id="e1")
arrow(b -> a, id="e1")
"#,
        );
        assert!(err.message.contains("duplicate edge identifier 'e1'"));
    }

    #[test]
    fn pack_selection_units_canvas_and_invalid_directives() {
        for (pack, default_unit) in [
            ("figure", "px"),
            ("arch", "px"),
            ("wire", "px"),
            ("plan", "m"),
            ("cad2d", "mm"),
        ] {
            let diag = must_analyze(&format!("pack(\"{pack}\")"));
            assert_eq!(diag.pack, pack);
            assert_eq!(diag.pack_id.as_str(), pack);
            assert_eq!(diag.units, default_unit);
        }

        assert!(
            must_fail("pack(\"unknown\")")
                .message
                .contains("unknown pack")
        );
        assert!(
            must_fail("units(\"cm\")")
                .message
                .contains("unsupported units")
        );
        assert!(
            must_fail("pack(\"figure\")\nunits(\"mm\")")
                .message
                .contains("unsupported units")
        );
        assert!(
            must_fail("pack(\"plan\")\nunits(\"in\")")
                .message
                .contains("unsupported units")
        );
        assert!(
            must_fail("pack(\"cad2d\")\nunits(\"m\")")
                .message
                .contains("unsupported units")
        );
        assert!(
            must_fail("pack(\"cad2d\")\ncanvas(sheet=\"B5\")")
                .message
                .contains("unknown canvas sheet")
        );
        assert!(
            must_fail("pack(\"cad2d\")\ncanvas(scale=\"1:3\")")
                .message
                .contains("unknown canvas scale")
        );
        assert!(
            must_fail("pack(\"figure\")\ncanvas(sheet=\"A4\")")
                .message
                .contains("only supported in pack 'cad2d'")
        );
        assert!(
            must_fail("theme(\"neon\")")
                .message
                .contains("unknown theme")
        );
        assert!(must_fail("canvas(w=0, h=100)").message.contains("> 0"));
        assert!(must_fail("canvas(w=100, h=-1)").message.contains("> 0"));
        assert!(must_fail("canvas(pad=-5)").message.contains(">= 0"));
        assert!(
            must_fail("pack(\"figure\")\npack(\"figure\")")
                .message
                .contains("duplicate 'pack'")
        );
        assert!(
            must_fail("z = zone(\"Z\") { theme(\"blueprint\") }")
                .message
                .contains("top level")
        );
    }

    #[test]
    fn validates_all_four_new_packs_and_edge_verb_scoping() {
        // arch pack
        let arch = must_analyze(
            r#"
pack("arch")
units("px")
dmz = zone("DMZ", trust="dmz") {
    gw = service("Gateway", replicas=2, ha=true, spof=false)
}
core = zone("Core", trust="private") {
    q = queue("Events", replicas=3)
    db = store("Primary DB", engine="pg17", encrypted=true)
}
u = actor("User", external=true)
flow(u.east -> gw.west, protocol="https", encrypted=true, label="request")
flow(gw.east -> q.west, protocol="grpc", encrypted=true, label="publish")
"#,
        );
        assert_eq!(arch.pack_id, super::PackId::Arch);
        assert_eq!(arch.edges.len(), 2);
        assert_eq!(arch.edges[0].callee, "flow");
        assert_eq!(arch.edges[0].role, EdgeRole::Flow);
        assert!(arch.edges[0].extra_args.contains_key("protocol"));
        assert!(
            must_fail("pack(\"arch\")\na = service(\"A\")\nb = service(\"B\")\nflow_link(a->b)")
                .message
                .contains("flow_link")
        );

        // wire pack
        let wire = must_analyze(
            r#"
pack("wire")
units("pt")
s1 = screen("Login", device="mobile", w=390, h=844) {
    hdr = header("Sign In", level=1)
    email = form_field("Email", placeholder="you@example.com", required=true, focus_order=1)
    go = btn("Continue", variant="primary", focus_order=2)
}
s2 = screen("Home", device="mobile", w=390, h=844)
flow_link(go.east -> s2.west, label="submit")
"#,
        );
        assert_eq!(wire.pack_id, super::PackId::Wire);
        assert_eq!(wire.edges.len(), 1);
        assert_eq!(wire.edges[0].callee, "flow_link");
        assert!(
            must_fail("pack(\"wire\")\ns = screen(\"S\", device=\"watch\")")
                .message
                .contains("unknown screen device")
        );
        assert!(
            must_fail("pack(\"wire\")\na = screen(\"A\")\nb = screen(\"B\")\nflow(a->b)")
                .message
                .contains("flow")
        );

        // plan pack
        let plan = must_analyze(
            r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.5, h=6.0, min_width=1.0)
lab = room("Lab", w=4.5, h=3.2, min_area=12.0, max_area=20.0, target_area=14.4) | east_of(hall, flush=true) {
    bench = fixture("Bench", x=0.5, y=0.5, w=1.8, h=0.8)
}
door(between=[hall, lab], side="east", at=1.0, width=0.9, swing="in", egress=false)
door(on=hall, side="west", at=2.0, width=1.0, swing="out", egress=true)
window(on=lab, side="north", at=1.2, width=1.5)
dim(lab.north_wall, label="4.50 m", offset=-0.4)
"#,
        );
        assert_eq!(plan.pack_id, super::PackId::Plan);
        assert_eq!(plan.items.len(), 4);
        assert!(
            must_fail("pack(\"plan\")\na = room(\"A\")\nb = room(\"B\")\nroute(a->b)")
                .message
                .contains("not allowed in pack 'plan'")
        );

        // cad2d pack + import_proj asset collection
        let cad = must_analyze(
            r#"
pack("cad2d")
units("mm")
canvas(sheet="A4", scale="1:1")
plate = poly(points=[[0, 0], [100, 0], [100, 60], [0, 60]], closed=true, fillet=4, layer="OUTLINE")
bore = hole(cx=25, cy=30, d=10, min_wall=3.0)
centerline(bore)
hatch(target=plate, pattern="ansi31", spacing=5)
p = import_proj("parts/bracket.svg", role="elevation", x=120, y=10)
import_proj("parts/bracket.svg", role="plan", x=120, y=80)
dim_linear(from=p.bore_a, to=p.bore_b, offset=-12.5, label="50.0")
dim_rad(bore, offset=10, label="R5")
"#,
        );
        assert_eq!(cad.pack_id, super::PackId::Cad2d);
        assert_eq!(cad.sheet.as_deref(), Some("A4"));
        assert_eq!(cad.scale.as_deref(), Some("1:1"));
        assert_eq!(cad.imported_assets, vec![String::from("parts/bracket.svg")]);
        assert!(
            cad.nodes
                .iter()
                .any(|n| n.id == "p" && n.kind == NodeKind::Projection)
        );
        assert!(
            must_fail("pack(\"cad2d\")\nimport_proj(role=\"plan\")")
                .message
                .contains("asset path")
        );
        assert!(
            must_fail("pack(\"cad2d\")\nhole(cx=10, cy=10, d=5, r=2.5)")
                .message
                .contains("both diameter 'd' and radius 'r'")
        );
        assert!(must_fail("pack(\"cad2d\")\na = import_proj(\"x.svg\")\nb = import_proj(\"y.svg\")\narrow(a->b)")
            .message
            .contains("not allowed in pack 'cad2d'"));
    }

    #[test]
    fn flush_and_positive_gap_conflict() {
        let err = must_fail(
            r#"
a = box("A")
b = box("B") | east_of(a, flush=true, gap=10)
"#,
        );
        assert!(err.message.contains("flush=true") && err.message.contains("gap"));

        let ok = must_analyze(
            r#"
a = box("A")
b = box("B") | east_of(a, flush=true, gap=0)
"#,
        );
        assert_eq!(ok.constraints.len(), 1);
    }

    #[test]
    fn containment_cycles_non_container_and_parent_conflict() {
        let err = must_fail(
            r#"
a = zone("A") | inside(b)
b = group("B") | inside(a)
"#,
        );
        assert!(err.message.contains("containment cycle"));

        let err = must_fail(
            r#"
a = box("A")
b = box("B") | inside(a)
"#,
        );
        assert!(err.message.contains("must be a zone or group"));

        let err = must_fail(
            r#"
z1 = zone("Z1") { a = box("A") | inside(z2) }
z2 = zone("Z2")
"#,
        );
        assert!(err.message.contains("already inside container 'z1'"));

        let ok = must_analyze(
            r#"
z1 = zone("Z1") { a = box("A") | inside(z1) }
"#,
        );
        let a = ok.nodes.iter().find(|n| n.id == "a").expect("missing a");
        assert_eq!(a.kind, NodeKind::Box);
        assert_eq!(a.parent_id.as_deref(), Some("z1"));
    }

    #[test]
    fn dangling_node_and_ports_recorded_without_sema_error() {
        let src = r#"
a = box("A", ports=[east])
b = box("B")
arrow(a.east -> ghost)
arrow(a.north -> b.west)
arrow(a.east -> b.diagonal)
arrow(a.east -> b.west)
"#;
        let diag = must_analyze(src);
        assert_eq!(diag.declared_edges.len(), 4);
        assert_eq!(diag.valid_declared_edges.len(), 1);
        assert_eq!(
            diag.valid_declared_edges,
            vec![(String::from("a"), String::from("b"))]
        );
        assert_eq!(diag.edges.len(), 1);
        assert_eq!(diag.edges[0].id, "edge_4");
        assert_eq!(diag.dangling_endpoints.len(), 3);
        assert!(
            diag.dangling_endpoints[0]
                .message
                .contains("undeclared node 'ghost'")
        );
        assert!(
            diag.dangling_endpoints[1]
                .message
                .contains("disallowed port 'north'")
        );
        assert!(
            diag.dangling_endpoints[2]
                .message
                .contains("unknown port 'diagonal'")
        );
    }

    #[test]
    fn supports_forward_references_and_all_alignment_constraints() {
        let src = r#"
a = box("A") | align_x(b) | align_y(b) | align_left(b) | align_right(b) | align_top(b) | align_bottom(b)
b = box("B")
"#;
        let diag = must_analyze(src);
        assert_eq!(diag.constraints.len(), 6);
    }

    #[test]
    fn rejects_duplicate_ports_and_flags_empty_ports_target() {
        let dup_src = r#"a = box("A", ports=[east, east])"#;
        let err = must_fail(dup_src);
        assert!(err.message.contains("duplicate port 'east'"), "{err}");

        let empty_src = r#"
a = box("A", ports=[])
b = box("B")
route(a -> b)
"#;
        let diag = must_analyze(empty_src);
        assert_eq!(diag.edges.len(), 0);
        assert_eq!(diag.valid_declared_edges.len(), 0);
        assert_eq!(diag.dangling_endpoints.len(), 1);
        assert!(
            diag.dangling_endpoints[0].message.contains("ports=[]"),
            "{:?}",
            diag.dangling_endpoints
        );
    }

    #[test]
    fn unified_namespace_rejects_cross_kind_collisions_and_skips_reserved_ids() {
        let err = must_fail(
            r#"
a = box("A")
b = box("B")
route(a -> b, id="b")
"#,
        );
        assert!(
            err.message
                .contains("duplicate identifier 'b' (node and edge IDs share one namespace)"),
            "unexpected error: {err}"
        );

        let err_fwd = must_fail(
            r#"
route(a -> b, id="b")
a = box("A")
b = box("B")
"#,
        );
        assert!(
            err_fwd
                .message
                .contains("duplicate identifier 'b' (node and edge IDs share one namespace)"),
            "unexpected error: {err_fwd}"
        );

        let diag = must_analyze(
            r#"
a = box("A")
edge_1 = box("Middle", w=200, h=200) | east_of(a)
b = box("B") | east_of(edge_1)
arrow(a -> b, label="X")
callout("Note")
route(a -> b, id="callout_1")
"#,
        );
        assert!(
            diag.declared_node_ids.contains("callout_2"),
            "synthetic callout should skip explicit edge id callout_1: {:?}",
            diag.declared_node_ids
        );
        let arrow = diag
            .edges
            .iter()
            .find(|e| e.label.as_deref() == Some("X"))
            .expect("missing labeled arrow");
        assert_eq!(arrow.id, "edge_2", "synthetic edge should skip node edge_1");
    }

    #[test]
    fn rejects_non_identifier_edge_ids() {
        for bad_id in ["a.east", "a.extra", "a <-> b", "a -> b", "1bad", ""] {
            let src = format!(
                r#"
a = box("A")
b = box("B") | east_of(a)
arrow(a.east -> b.west, id="{bad_id}")
"#
            );
            let err = must_fail(&src);
            assert!(
                err.message.contains("invalid edge id")
                    || err.message.contains("edge id must not be empty"),
                "id={bad_id:?} returned unexpected error: {err}"
            );
        }

        let ok = must_analyze(
            r#"
a = box("A")
b = box("B") | east_of(a)
c = box("C") | east_of(b)
arrow(a.east -> b.west, id="e_1")
route(b.east -> c.west, id="_edge2")
"#,
        );
        assert_eq!(ok.edges[0].id, "e_1");
        assert_eq!(ok.edges[1].id, "_edge2");
    }

    #[test]
    fn rejects_out_of_range_dimensions_gaps_and_font_sizes() {
        assert!(
            must_fail(
                r#"
a = box("A")
b = box("B") | east_of(a, gap=1000000000000000000)
"#
            )
            .message
            .contains("<=")
        );
        assert!(
            must_fail(r#"a = box("X", font_size=1000000000000000000000000000000000000000)"#)
                .message
                .contains("<=")
        );
        assert!(
            must_fail(r#"a = box("X", w=0.000001)"#)
                .message
                .contains(">=")
        );
        assert!(
            must_fail(r#"a = box("X", h=0.000001)"#)
                .message
                .contains(">=")
        );
        assert!(
            must_fail(r#"canvas(w=0.000001, h=100)"#)
                .message
                .contains(">=")
        );
        assert!(
            must_fail(r#"canvas(w=10000000000, h=100)"#)
                .message
                .contains("<=")
        );
        assert!(
            must_fail(r#"canvas(pad=10000000000)"#)
                .message
                .contains("<=")
        );
        assert!(
            must_fail(r#"a = box("X", font_size=0.000001)"#)
                .message
                .contains(">=")
        );
        // Sub-pixel font size >= MIN_EXTENT still passes sema for Layer 1 legibility linting.
        assert!(
            parse(r#"a = box("X", font_size=0.004)"#)
                .and_then(|p| analyze(&p).map_err(|e| crate::ParseError {
                    message: e.message,
                    span: e.span
                }))
                .is_ok()
        );
    }

    #[test]
    fn layout_directive_accepts_valid_positional_and_named_forms() {
        let diag_default = must_analyze(r#"a = box("A")"#);
        assert_eq!(diag_default.layout, LayoutDirective::default());
        assert_eq!(diag_default.layout.mode, LayoutMode::Manual);
        assert_eq!(diag_default.layout.dir, LayoutDir::Lr);
        assert_eq!(diag_default.layout.rank_gap, 72.0);
        assert_eq!(diag_default.layout.node_gap, 36.0);

        let diag_empty = must_analyze("layout()");
        assert_eq!(diag_empty.layout, LayoutDirective::default());

        let diag_pos = must_analyze(r#"layout("layered", dir="tb", rank_gap=96, node_gap=40)"#);
        assert_eq!(
            diag_pos.layout,
            LayoutDirective {
                mode: LayoutMode::Layered,
                dir: LayoutDir::Tb,
                rank_gap: 96.0,
                node_gap: 40.0,
            }
        );

        let diag_named =
            must_analyze(r#"layout(mode="layered", dir="lr", rank_gap=0, node_gap=12)"#);
        assert_eq!(
            diag_named.layout,
            LayoutDirective {
                mode: LayoutMode::Layered,
                dir: LayoutDir::Lr,
                rank_gap: 0.0,
                node_gap: 12.0,
            }
        );
    }

    #[test]
    fn layout_directive_rejects_invalid_duplicate_nested_and_out_of_range_args() {
        assert!(
            must_fail("layout(\"manual\")\nlayout(\"layered\")")
                .message
                .contains("duplicate 'layout'")
        );
        assert!(
            must_fail("z = zone(\"Z\") { layout(\"layered\") }")
                .message
                .contains("top level")
        );
        assert!(
            must_fail("layout(\"layered\", mode=\"manual\")")
                .message
                .contains("duplicate argument 'mode'")
        );
        assert!(
            must_fail("layout(mode=\"manual\", \"layered\")")
                .message
                .contains("duplicate argument 'mode'")
        );
        assert!(
            must_fail("layout(\"manual\", \"layered\")")
                .message
                .contains("at most one positional argument")
        );
        assert!(
            must_fail("layout(\"force\")")
                .message
                .contains("unknown layout mode 'force'")
        );
        assert!(
            must_fail("layout(\"layered\", dir=\"rl\")")
                .message
                .contains("unknown layout dir 'rl'")
        );
        assert!(
            must_fail("layout(\"layered\", bogus=1)")
                .message
                .contains("unknown argument 'bogus'")
        );
        assert!(
            must_fail("layout(mode=123)")
                .message
                .contains("must be a string")
        );
        assert!(
            must_fail("layout(dir=true)")
                .message
                .contains("must be a string")
        );
        assert!(
            must_fail("layout(rank_gap=-1)")
                .message
                .contains("finite number >= 0")
        );
        assert!(
            must_fail("layout(node_gap=-0.5)")
                .message
                .contains("finite number >= 0")
        );
        assert!(
            must_fail("layout(rank_gap=10000000000)")
                .message
                .contains("<=")
        );
        assert!(
            must_fail("layout(node_gap=10000000000)")
                .message
                .contains("<=")
        );
        assert!(
            must_fail("layout(rank_gap=\"wide\")")
                .message
                .contains("must be a number")
        );

        for nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut prog = parse("layout(rank_gap=0)").expect("base layout parses");
            let crate::ast::Stmt::Directive(dir) = &mut prog.stmts[0] else {
                panic!("expected directive");
            };
            dir.args[0].value = crate::ast::Value::Number(nonfinite);
            let err = analyze(&prog).expect_err("non-finite rank_gap must fail");
            assert!(
                err.message.contains("finite number >= 0"),
                "unexpected error for {nonfinite}: {err}"
            );
        }
    }

    #[test]
    fn c4_rejects_ambiguous_and_incomplete_pack_items_with_arg_spans_and_accepts_valid_forms() {
        // 1. All 6 critic C4 repros + reversed orders + named declarations + audited siblings.
        let invalid_cases: &[(&str, &str)] = &[
            // plan dim
            (r#"pack("plan") dim()"#, "requires a target"),
            (r#"pack("plan") d = dim()"#, "requires a target"),
            (r#"pack("plan") dim(label="4m")"#, "requires a target"),
            (
                r#"pack("plan") dim(lab.north_wall, target=hall.north_wall)"#,
                "duplicate argument 'target'",
            ),
            (
                r#"pack("plan") dim(target=hall.north_wall, lab.north_wall)"#,
                "duplicate argument 'target'",
            ),
            (
                r#"pack("plan") dim(lab.north_wall, from=a, to=b)"#,
                "cannot combine positional",
            ),
            (
                r#"pack("plan") dim(target=lab.north_wall, from=a, to=b)"#,
                "cannot combine 'target'",
            ),
            (
                r#"pack("plan") dim(from=a)"#,
                "requires both 'from' and 'to'",
            ),
            (r#"pack("plan") dim(to=b)"#, "requires both 'from' and 'to'"),
            // cad2d centerline
            (r#"pack("cad2d") centerline()"#, "requires a target"),
            (r#"pack("cad2d") cl = centerline()"#, "requires a target"),
            (
                r#"pack("cad2d") centerline(a, target=b)"#,
                "duplicate argument 'target'",
            ),
            (
                r#"pack("cad2d") centerline(target=b, a)"#,
                "duplicate argument 'target'",
            ),
            (
                r#"pack("cad2d") centerline(bore, from=[0, 0], to=[10, 0])"#,
                "cannot combine",
            ),
            (
                r#"pack("cad2d") centerline(from=[0, 0], to=[10, 0], target=bore)"#,
                "cannot combine",
            ),
            (
                r#"pack("cad2d") centerline(from=[0, 0])"#,
                "requires both 'from' and 'to'",
            ),
            (
                r#"pack("cad2d") centerline(x0=0, y0=0)"#,
                "requires all of 'x0'",
            ),
            (
                r#"pack("cad2d") centerline(cx=5, cy=5)"#,
                "requires all of 'cx'",
            ),
            // cad2d fillet
            (
                r#"pack("cad2d") fillet(r=1, radius=2)"#,
                "duplicate argument 'r'",
            ),
            (
                r#"pack("cad2d") f = fillet(radius=2, r=1)"#,
                "duplicate argument 'r'",
            ),
            (
                r#"pack("cad2d") fillet(plate, r=2, vertex=0, at=[0, 0])"#,
                "duplicate argument 'vertex'",
            ),
            (
                r#"pack("cad2d") f = fillet(plate, r=2, at=[0, 0], vertex=0)"#,
                "duplicate argument 'vertex'",
            ),
            (
                r#"pack("cad2d") fillet(a, target=b, r=2)"#,
                "duplicate argument 'target'",
            ),
            (
                r#"pack("cad2d") fillet(target=b, a, r=2)"#,
                "duplicate argument 'target'",
            ),
            (r#"pack("cad2d") fillet(r=2)"#, "requires a target profile"),
            (r#"pack("cad2d") fillet(plate)"#, "requires radius"),
            // cad2d hatch
            (
                r#"pack("cad2d") hatch(a, target=b)"#,
                "duplicate argument 'target'",
            ),
            (
                r#"pack("cad2d") h = hatch(target=b, a)"#,
                "duplicate argument 'target'",
            ),
            (r#"pack("cad2d") hatch()"#, "requires a target profile"),
            // cad2d dim_rad
            (
                r#"pack("cad2d") dim_rad(a, target=b)"#,
                "duplicate argument 'target'",
            ),
            (
                r#"pack("cad2d") dr = dim_rad(target=b, a)"#,
                "duplicate argument 'target'",
            ),
            (
                r#"pack("cad2d") dim_rad(bore, cx=10, cy=10, r=5)"#,
                "cannot combine",
            ),
            (
                r#"pack("cad2d") dim_rad(cx=10, cy=10)"#,
                "requires all of 'cx'",
            ),
            (r#"pack("cad2d") dim_rad()"#, "requires a target"),
            // cad2d arc
            (
                r#"pack("cad2d") arc(cx=0, cy=0, r=1, start=10, start_deg=20, end=90)"#,
                "duplicate argument 'start'",
            ),
            (
                r#"pack("cad2d") a = arc(cx=0, cy=0, r=1, start_deg=20, start=10, end=90)"#,
                "duplicate argument 'start'",
            ),
            (
                r#"pack("cad2d") arc(cx=0, cy=0, r=1, start=10, end=90, end_deg=180)"#,
                "duplicate argument 'end'",
            ),
            (
                r#"pack("cad2d") arc(cx=0, cy=0, r=1, radius=2, start=0, end=90)"#,
                "duplicate argument 'r'",
            ),
            (
                r#"pack("cad2d") arc(cx=0, cy=0, r=1, start=0)"#,
                "requires named arguments",
            ),
            (
                r#"pack("cad2d") arc(cx=0, cy=0, r=1)"#,
                "requires named arguments",
            ),
            // Audited siblings: dim_linear, hole, poly, door, window, import_proj
            (
                r#"pack("cad2d") dim_linear(from=[0, 0])"#,
                "requires named arguments 'from' and 'to'",
            ),
            (
                r#"pack("cad2d") hole(cx=10, cy=10)"#,
                "requires 'cx', 'cy', and either 'd' or 'r'",
            ),
            (
                r#"pack("cad2d") poly(closed=true)"#,
                "requires named argument 'points",
            ),
            (r#"pack("plan") door()"#, "requires either 'between"),
            (
                r#"pack("plan") door(between=[a, b], on=a)"#,
                "cannot specify both 'between' and 'on'",
            ),
            (
                r#"pack("plan") window(side="north")"#,
                "requires named argument 'on'",
            ),
            (
                r#"pack("cad2d") import_proj("a.svg", path="b.svg")"#,
                "duplicate argument 'path'",
            ),
            (
                r#"pack("cad2d") p = import_proj(path="b.svg", "a.svg")"#,
                "duplicate argument 'path'",
            ),
        ];

        for &(src, expected_substr) in invalid_cases {
            let err = must_fail(src);
            assert!(
                err.message.contains(expected_substr),
                "source `{src}` expected substring `{expected_substr}`, got: {err}"
            );
        }

        // F8: argument-level error span points to the offending argument, not col 1 of statement.
        let arg_span_err =
            must_fail("pack(\"cad2d\")\narc(cx=0, cy=0, r=1, start=10, start_deg=20, end=90)\n");
        assert_eq!(arg_span_err.span.line, 2);
        assert!(
            arg_span_err.span.col > 1,
            "expected offending arg column > 1, got {:?}",
            arg_span_err.span
        );

        // Positive cases for every documented form (bare + named + forward refs + PortRef + aliases).
        let plan_ok = must_analyze(
            r#"
pack("plan")
units("m")
hall = corridor("Hall", w=1.5, h=5.0)
lab = room("Lab", w=4.0, h=3.0) | east_of(hall, flush=true)
d1 = door(on=hall, side="west", at=1.0, width=0.95, egress=true)
door(between=[hall, lab], side="east", at=1.0, width=0.90)
window(on=lab, side="north", at=1.2, width=1.4)
dim(lab.north_wall, label="4.0 m", offset=-0.4)
dim(target=hall.south_wall, label="1.5 m")
dim(hall.west, lab.east, offset=0.5)
dim(from=[0, 0], to=[5.5, 0], offset=-0.6)
"#,
        );
        assert_eq!(plan_ok.items.len(), 7);

        let cad_ok = must_analyze(
            r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0, 0], [100, 0], [100, 60], [0, 60]], closed=true, layer="OUTLINE")
a1 = arc(cx=50, cy=30, r=15, start=0, end=90, ccw=true)
a2 = arc(cx=50, cy=30, radius=20, start_deg=90, end_deg=180)
bore = hole(cx=25, cy=30, d=12, min_wall=4.0)
f1 = fillet(plate, r=4, vertex=0)
f2 = fillet(target=plate, radius=3, at=[100, 0])
f3 = fillet(plate, r=2)
f4 = fillet(r=2, at=[100, 60])
centerline(bore)
centerline(target=bore, extend=3)
centerline(from=[0, 30], to=[100, 30])
centerline(x0=25, y0=0, x1=25, y1=60)
centerline(cx=25, cy=30, r=6)
hatch(plate, pattern="cross", spacing=5)
hatch(target=plate, pattern="ansi31", spacing=6)
dim_linear(from=p.bore_a, to=p.bore_b, offset=-10)
dim_rad(bore, offset=8)
dim_rad(target=bore, offset=10)
dim_rad(cx=25, cy=30, r=6, offset=10)
p = import_proj("part.svg", role="elevation", x=120, y=0)
import_proj(path="part.svg", role="plan", x=120, y=80)
"#,
        );
        assert_eq!(cad_ok.items.len(), 20);
        assert!(
            cad_ok
                .nodes
                .iter()
                .any(|n| n.id == "p" && n.kind == NodeKind::Projection)
        );
        // Verify alias normalization in ResolvedItem.named_args for arc and fillet.
        let a2 = cad_ok
            .items
            .iter()
            .find(|i| i.id.as_deref() == Some("a2"))
            .expect("a2 arc");
        assert!(a2.named_args.contains_key("r"));
        assert!(a2.named_args.contains_key("start"));
        assert!(a2.named_args.contains_key("end"));
    }

    #[test]
    fn c5_rejects_invalid_and_reserved_dxf_layer_names_at_arg_span() {
        let bad_layers = [
            "",
            "   ",
            "BAD/LAYER",
            "a<b>:c*?",
            "L\\nX",
            "L\\tX",
            "L\x07X",
            "0",
            "DEFPOINTS",
            "defpoints",
            "nodes",
            "NODES",
            "edges",
            "EDGES",
            "labels",
            "LABELS",
        ];
        for bad in bad_layers {
            let src_poly =
                format!("pack(\"cad2d\")\npoly(points=[[0, 0], [10, 0]], layer=\"{bad}\")\n");
            let err = must_fail(&src_poly);
            assert!(
                err.message.contains("invalid layer name"),
                "layer={bad:?} expected invalid layer name error, got: {err}"
            );
            assert_eq!(err.span.line, 2);
            assert!(err.span.col > 1, "expected arg span col > 1 for {bad:?}");

            let src_proj =
                format!("pack(\"cad2d\")\np = import_proj(\"part.svg\", layer=\"{bad}\")\n");
            let err_proj = must_fail(&src_proj);
            assert!(
                err_proj.message.contains("invalid layer name"),
                "import_proj layer={bad:?} expected invalid layer name error, got: {err_proj}"
            );
        }

        // Valid custom layers pass cleanly.
        let ok = must_analyze(
            r#"
pack("cad2d")
p = import_proj("part.svg", layer="PROJ_1")
poly(points=[[0, 0], [10, 0]], layer="OUTLINE")
hole(cx=5, cy=5, d=2, layer="Hole-A")
"#,
        );
        assert_eq!(ok.items.len(), 2);
    }

    #[test]
    fn f6_enforces_scale_aware_coordinate_cap() {
        // units("in") has scale = 96.0 -> 5e7 * 96 = 4.8e9 > 1e8.
        let err_in = must_fail(
            r#"
pack("cad2d")
units("in")
p = import_proj("part.svg", x=50000000, y=0)
"#,
        );
        assert!(
            err_in.message.contains("scaled magnitude") && err_in.message.contains("<="),
            "expected scaled magnitude cap error for units(\"in\") x=5e7, got: {err_in}"
        );

        let err_hole = must_fail(
            r#"
pack("cad2d")
units("in")
hole(cx=50000000, cy=0, d=1)
"#,
        );
        assert!(err_hole.message.contains("scaled magnitude"));

        // Directive order independence: units("in") declared AFTER the item still enforces scale!
        let err_late_units = must_fail(
            r#"
pack("cad2d")
poly(points=[[0, 0], [50000000, 0]])
units("in")
"#,
        );
        assert!(err_late_units.message.contains("scaled magnitude"));

        // units("m") default scale = 80.0 -> 2e6 * 80 = 1.6e8 > 1e8.
        let err_m = must_fail(
            r#"
pack("plan")
r = room("Huge", x=2000000, w=10, h=10)
"#,
        );
        assert!(err_m.message.contains("scaled magnitude"));

        // units("mm") + canvas(scale="2:1") -> scale ~7.559 -> 2e7 * 7.559 > 1e8.
        let err_mm_2_1 = must_fail(
            r#"
pack("cad2d")
units("mm")
canvas(scale="2:1")
poly(points=[[0, 0], [20000000, 0]])
"#,
        );
        assert!(err_mm_2_1.message.contains("scaled magnitude"));

        // Realistic physical coordinates pass cleanly.
        let ok = must_analyze(
            r#"
pack("cad2d")
units("in")
hole(cx=100, cy=50, d=2)
"#,
        );
        assert_eq!(ok.items.len(), 1);
    }

    #[test]
    fn c9_container_dashed_defaults_solid_for_plan_and_wire_and_dashed_for_group_zone() {
        let fig = must_analyze(
            r#"
pack("figure")
z = zone("Zone")
g = group("Group")
z_solid = zone("Solid Zone", dashed=false)
"#,
        );
        assert!(fig.nodes.iter().find(|n| n.id == "z").expect("z").dashed);
        assert!(fig.nodes.iter().find(|n| n.id == "g").expect("g").dashed);
        assert!(
            !fig.nodes
                .iter()
                .find(|n| n.id == "z_solid")
                .expect("z_solid")
                .dashed
        );

        let plan = must_analyze(
            r#"
pack("plan")
r = room("Lab", w=4.0, h=3.0)
c = corridor("Hall", w=1.5, h=4.0)
r_dashed = room("Future", w=4.0, h=3.0, dashed=true)
"#,
        );
        assert!(!plan.nodes.iter().find(|n| n.id == "r").expect("r").dashed);
        assert!(!plan.nodes.iter().find(|n| n.id == "c").expect("c").dashed);
        assert!(
            plan.nodes
                .iter()
                .find(|n| n.id == "r_dashed")
                .expect("r_dashed")
                .dashed
        );

        let wire = must_analyze(
            r#"
pack("wire")
s = screen("Login", w=360, h=640)
m = modal("Confirm", w=280, h=200)
s_dashed = screen("Draft", w=360, h=640, dashed=true)
"#,
        );
        assert!(!wire.nodes.iter().find(|n| n.id == "s").expect("s").dashed);
        assert!(!wire.nodes.iter().find(|n| n.id == "m").expect("m").dashed);
        assert!(
            wire.nodes
                .iter()
                .find(|n| n.id == "s_dashed")
                .expect("s_dashed")
                .dashed
        );
    }

    #[test]
    fn m2_refine_validates_replicas_header_level_and_arch_edge_security_args() {
        // P1-1 / C8: replicas must be a whole number >= 0 across service, store, queue.
        let ok_replicas = must_analyze(
            r#"
pack("arch")
s0 = service("S0", replicas=0)
s1 = service("S1", replicas=1)
s2 = store("S2", replicas=2)
q2 = queue("Q2", replicas=2.0)
"#,
        );
        assert_eq!(ok_replicas.nodes.len(), 4);

        for src in [
            "pack(\"arch\")\ns = service(\"API\", replicas=1.5)\n",
            "pack(\"arch\")\ns = store(\"DB\", replicas=1.0000000001)\n",
            "pack(\"arch\")\nq = queue(\"Q\", replicas=0.5)\n",
        ] {
            let err = must_fail(src);
            assert_eq!(err.message, "argument 'replicas' must be a whole number");
            assert_eq!(err.span.line, 2);
            assert!(
                err.span.col > 1,
                "expected arg-level span col > 1, got {:?}",
                err.span
            );
        }

        // P3-2: header(level=) must be a whole integer in 1..=6.
        let ok_levels = must_analyze(
            r#"
pack("wire")
h1 = header("H1", level=1)
h2 = header("H2", level=2)
h3 = header("H3", level=3)
h4 = header("H4", level=4)
h5 = header("H5", level=5)
h6 = header("H6", level=6)
h2f = header("H2f", level=2.0)
"#,
        );
        assert_eq!(ok_levels.nodes.len(), 7);

        for bad_level in ["1.5", "0", "7", "-1", "6.5"] {
            let src = format!("pack(\"wire\")\nh = header(\"Title\", level={bad_level})\n");
            let err = must_fail(&src);
            assert!(
                err.message.contains("whole integer in 1..=6"),
                "level={bad_level} unexpected error: {err}"
            );
            assert_eq!(err.span.line, 2);
            assert!(
                err.span.col > 1,
                "expected arg-level span col > 1 for level={bad_level}, got {:?}",
                err.span
            );
        }

        // P2-1 / D-008: protocol= and encrypted= in pack("arch") are valid ONLY on flow().
        let ok_arch_edges = must_analyze(
            r#"
pack("arch")
a = service("A")
b = service("B")
flow(a.east -> b.west, protocol="grpc", encrypted=true, label="rpc")
route(a.south -> b.south, label="depends")
arrow(a.north -> b.north, label="sync")
"#,
        );
        assert_eq!(ok_arch_edges.edges.len(), 3);

        for (src, expected) in [
            (
                "pack(\"arch\")\na = service(\"A\")\nb = service(\"B\")\nroute(a.east -> b.west, encrypted=false)\n",
                "'encrypted' is only valid on flow(); use flow(...) for data paths",
            ),
            (
                "pack(\"arch\")\na = service(\"A\")\nb = service(\"B\")\narrow(a.east -> b.west, encrypted=true)\n",
                "'encrypted' is only valid on flow(); use flow(...) for data paths",
            ),
            (
                "pack(\"arch\")\na = service(\"A\")\nb = service(\"B\")\nroute(a.east -> b.west, protocol=\"grpc\")\n",
                "'protocol' is only valid on flow(); use flow(...) for data paths",
            ),
            (
                "pack(\"arch\")\na = service(\"A\")\nb = service(\"B\")\narrow(a.east -> b.west, protocol=\"https\")\n",
                "'protocol' is only valid on flow(); use flow(...) for data paths",
            ),
        ] {
            let err = must_fail(src);
            assert_eq!(err.message, expected);
            assert_eq!(err.span.line, 4);
            assert!(
                err.span.col > 1,
                "expected arg-level span col > 1 for `{src}`, got {:?}",
                err.span
            );
        }
    }

    #[test]
    fn m3_refine_rejects_interior_between_egress_and_unsupported_pipes() {
        // C4 / F1: egress=true on door(between=[...]) must fail at the egress argument span.
        let src_interior_egress = r#"pack("plan")
a = room("A", w=3, h=3)
b = room("B", w=3, h=3) | east_of(a, flush=true)
door(between=[a, b], side="east", at=1.0, width=0.9, egress=true)
"#;
        let err = must_fail(src_interior_egress);
        assert!(
            err.message
                .contains("egress=true requires an exterior door"),
            "unexpected error: {err}"
        );
        assert_eq!(err.span.line, 4);
        assert!(
            err.span.col > 1,
            "expected egress argument span col > 1, got {:?}",
            err.span
        );

        // Interior door with egress=false remains valid.
        let ok_interior = must_analyze(
            r#"pack("plan")
a = room("A", w=3, h=3)
b = room("B", w=3, h=3) | east_of(a, flush=true)
door(between=[a, b], side="east", at=1.0, width=0.9, egress=false)
"#,
        );
        assert_eq!(ok_interior.items.len(), 1);

        // C19: non-empty pipes on pack items (plan & cad2d) and cad2d callout/import_proj must fail.
        let bad_pipe_cases = [
            (
                "pack(\"plan\")\na = room(\"A\", w=3, h=3)\ndoor(on=a, side=\"west\") | invalid_pipe()\n",
                3,
                "does not support pipe constraint 'invalid_pipe()'",
            ),
            (
                "pack(\"plan\")\na = room(\"A\", w=3, h=3)\nwindow(on=a, side=\"north\") | east_of(a)\n",
                3,
                "does not support pipe constraint 'east_of()'",
            ),
            (
                "pack(\"plan\")\na = room(\"A\", w=3, h=3)\ndim(a.north_wall) | north_of(a)\n",
                3,
                "does not support pipe constraint 'north_of()'",
            ),
            (
                "pack(\"cad2d\")\npoly(points=[[0,0],[10,10]], closed=false) | invalid_pipe()\n",
                2,
                "does not support pipe constraint 'invalid_pipe()'",
            ),
            (
                "pack(\"cad2d\")\np = poly(points=[[0,0],[10,0],[10,10]]) | east_of(p)\n",
                2,
                "does not support pipe constraint 'east_of()'",
            ),
            (
                "pack(\"cad2d\")\na = callout(\"Alpha\")\nb = callout(\"Beta\") | north_of(a)\n",
                3,
                "does not support layout pipe constraint 'north_of()'",
            ),
            (
                "pack(\"cad2d\")\na = callout(\"Alpha\")\ncallout(\"Beta\") | south_of(a)\n",
                3,
                "does not support layout pipe constraint 'south_of()'",
            ),
            (
                "pack(\"cad2d\")\np = import_proj(\"part.svg\")\nq = import_proj(\"part.svg\") | east_of(p, gap=10)\n",
                3,
                "does not support layout pipe constraint 'east_of()'",
            ),
            (
                "pack(\"cad2d\")\np = import_proj(\"part.svg\")\nimport_proj(\"part.svg\") | east_of(p)\n",
                3,
                "does not support pipe constraint 'east_of()'",
            ),
        ];
        for (src, expected_line, expected_substr) in bad_pipe_cases {
            let err = must_fail(src);
            assert!(
                err.message.contains(expected_substr),
                "source `{src}` expected `{expected_substr}`, got: {err}"
            );
            assert_eq!(err.span.line, expected_line, "source `{src}` span: {err}");
            assert!(
                err.span.col > 1,
                "expected pipe-level span col > 1 for `{src}`, got {:?}",
                err.span
            );
        }

        // Legacy pack pipes (figure callout, plan room) remain valid.
        let ok_fig = must_analyze(
            r#"pack("figure")
a = box("A")
callout("Note") | north_of(a)
"#,
        );
        assert_eq!(ok_fig.constraints.len(), 1);
    }
}
