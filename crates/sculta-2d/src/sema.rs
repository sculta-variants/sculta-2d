//! Static Type-1 semantic analysis for Sculta-Pipe 2D v0.1.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use sculta_scene2d::{EdgeRole, NodeKind, SourceProvenance, SourceSpan, StrokeStyle, ThemeId};
use serde::{Deserialize, Serialize};

use crate::ast::{
    Arg, CalloutStmt, Decl, Directive, EdgeStmt, Endpoint, PipeCall, Program, Stmt, Value,
};

const KNOWN_PORTS: &[&str] = &["north", "south", "east", "west", "center"];
const FUTURE_PACKS: &[&str] = &["arch", "plan", "cad2d", "wire"];
const MIN_EXTENT: f64 = 1e-3;
const MAX_LAYOUT_COORD: f64 = 1e8;
const MAX_FONT_SIZE: f64 = 1e4;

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
    /// Active pack name (always `"figure"` in Phase 2.1).
    pub pack: String,
    /// Active coordinate units (`"px"` or `"pt"`).
    pub units: String,
    /// Active Layer 3 theme identifier.
    pub theme: ThemeId,
    /// Optional fixed canvas width.
    pub canvas_w: Option<f64>,
    /// Optional fixed canvas height.
    pub canvas_h: Option<f64>,
    /// Optional outer canvas padding override.
    pub canvas_pad: Option<f64>,
    /// Top-level layout arrangement settings.
    pub layout: LayoutDirective,
    /// All resolved nodes and containers.
    pub nodes: Vec<ResolvedNode>,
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedEdge {
    /// Unique edge identifier (explicit or synthetic `edge_N`).
    pub id: String,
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
    pack: Option<String>,
    units: Option<String>,
    theme: Option<ThemeId>,
    canvas_seen: bool,
    canvas_w: Option<f64>,
    canvas_h: Option<f64>,
    canvas_pad: Option<f64>,
    layout: Option<LayoutDirective>,

    claimed_ids: BTreeSet<String>,
    next_callout_num: usize,
    next_edge_num: usize,

    nodes: Vec<ResolvedNode>,
    node_index: BTreeMap<String, usize>,
    pending_pipes: Vec<PendingPipe>,
    pending_edges: Vec<PendingEdge>,
    seen_explicit_edge_ids: BTreeSet<String>,
}

impl SemaState {
    fn new() -> Self {
        Self {
            pack: None,
            units: None,
            theme: None,
            canvas_seen: false,
            canvas_w: None,
            canvas_h: None,
            canvas_pad: None,
            layout: None,
            claimed_ids: BTreeSet::new(),
            next_callout_num: 1,
            next_edge_num: 1,
            nodes: Vec::new(),
            node_index: BTreeMap::new(),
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
                Stmt::Directive(_) | Stmt::Callout(_) => {}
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
                Stmt::Callout(callout) => {
                    self.collect_callout(callout, parent_id, parent_path)?;
                }
                Stmt::Edge(edge) => {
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

    fn apply_directive(&mut self, dir: &Directive) -> Result<(), SemaError> {
        match dir.name.as_str() {
            "pack" => {
                if self.pack.is_some() {
                    return Err(SemaError::new("duplicate 'pack' directive", dir.span));
                }
                let pack = expect_single_str_arg(dir)?;
                if pack == "figure" {
                    self.pack = Some(pack);
                    Ok(())
                } else if FUTURE_PACKS.contains(&pack.as_str()) {
                    Err(SemaError::new(
                        format!(
                            "pack '{pack}' is not implemented in Phase 2.1 (planned for Phase 2.3)"
                        ),
                        dir.span,
                    )
                    .with_hint("use pack(\"figure\") for Phase 2.1"))
                } else {
                    Err(SemaError::new(format!("unknown pack '{pack}'"), dir.span)
                        .with_hint("supported Phase 2.1 pack: \"figure\""))
                }
            }
            "units" => {
                if self.units.is_some() {
                    return Err(SemaError::new("duplicate 'units' directive", dir.span));
                }
                let units = expect_single_str_arg(dir)?;
                if units == "px" || units == "pt" {
                    self.units = Some(units);
                    Ok(())
                } else {
                    Err(SemaError::new(
                        format!("unsupported units '{units}'; expected \"px\" or \"pt\""),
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
                            "canvas() accepts named arguments only (w, h, pad)",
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
                            self.canvas_w = Some(expect_bounded_extent(&arg.value, "w", arg.span)?)
                        }
                        "h" => {
                            self.canvas_h = Some(expect_bounded_extent(&arg.value, "h", arg.span)?)
                        }
                        "pad" => {
                            self.canvas_pad =
                                Some(expect_bounded_nonneg(&arg.value, "pad", arg.span)?)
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
                self.layout = Some(parse_layout_directive(dir)?);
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
        let kind = match decl.callee.as_str() {
            "box" => NodeKind::Box,
            "node" => NodeKind::Node,
            "group" => NodeKind::Group,
            "zone" => NodeKind::Zone,
            "callout" => NodeKind::Callout,
            other => {
                return Err(SemaError::new(
                    format!(
                        "unknown entity constructor '{other}' in pack 'figure' (expected box, node, group, zone, or callout)"
                    ),
                    decl.span,
                ));
            }
        };

        if self.node_index.contains_key(&decl.id) {
            return Err(SemaError::new(
                format!("duplicate node identifier '{}'", decl.id),
                decl.span,
            ));
        }

        let instance_path = match parent_path {
            Some(p) => format!("{p}.{}", decl.id),
            None => decl.id.clone(),
        };

        let node = build_node(
            decl.id.clone(),
            kind,
            &decl.args,
            parent_id.map(str::to_owned),
            SourceProvenance {
                span: decl.span,
                instance_path: Some(instance_path.clone()),
                statement: Some(decl.statement.clone()),
            },
        )?;

        let idx = self.nodes.len();
        self.node_index.insert(node.id.clone(), idx);
        self.nodes.push(node);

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

    fn collect_callout(
        &mut self,
        callout: &CalloutStmt,
        parent_id: Option<&str>,
        parent_path: Option<&str>,
    ) -> Result<(), SemaError> {
        let id = self.alloc_callout_id();
        let instance_path = match parent_path {
            Some(p) => format!("{p}.{id}"),
            None => id.clone(),
        };

        let node = build_node(
            id.clone(),
            NodeKind::Callout,
            &callout.args,
            parent_id.map(str::to_owned),
            SourceProvenance {
                span: callout.span,
                instance_path: Some(instance_path.clone()),
                statement: Some(callout.statement.clone()),
            },
        )?;

        let idx = self.nodes.len();
        self.node_index.insert(id.clone(), idx);
        self.nodes.push(node);

        for pipe in &callout.pipes {
            self.pending_pipes.push(PendingPipe {
                node_id: id.clone(),
                instance_path: instance_path.clone(),
                pipe: pipe.clone(),
            });
        }
        Ok(())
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
                let (gap, flush) = parse_directional_args(pipe, rest)?;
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
                let pad = parse_inside_args(rest)?;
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
            let mut role = EdgeRole::Assoc;
            let mut style = StrokeStyle::Solid;
            let mut bidirectional = false;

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
                        if self.node_index.contains_key(&s) {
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
                    source_id: stmt.source.node_id,
                    source_port: stmt.source.port,
                    target_id: stmt.target.node_id,
                    target_port: stmt.target.port,
                    label,
                    role,
                    style,
                    bidirectional,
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

fn build_node(
    id: String,
    kind: NodeKind,
    args: &[Arg],
    parent_id: Option<String>,
    provenance: SourceProvenance,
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
                    "w" => fixed_w = Some(expect_bounded_extent(&arg.value, "w", arg.span)?),
                    "h" => fixed_h = Some(expect_bounded_extent(&arg.value, "h", arg.span)?),
                    "pad" => pad = Some(expect_bounded_nonneg(&arg.value, "pad", arg.span)?),
                    "ports" => allowed_ports = Some(expect_ports_list(&arg.value, arg.span)?),
                    "dashed" => dashed = Some(expect_bool(&arg.value, "dashed", arg.span)?),
                    "font_size" => {
                        font_size =
                            Some(expect_bounded_font_size(&arg.value, "font_size", arg.span)?)
                    }
                    other => {
                        return Err(SemaError::new(
                            format!("unknown argument '{other}' in {}()", kind.as_str()),
                            arg.span,
                        ));
                    }
                }
            }
        }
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
        dashed: dashed.unwrap_or_else(|| kind.is_container()),
        font_size,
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

fn parse_layout_directive(dir: &Directive) -> Result<LayoutDirective, SemaError> {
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
                        layout.rank_gap = expect_bounded_nonneg(&arg.value, "rank_gap", arg.span)?
                    }
                    "node_gap" => {
                        layout.node_gap = expect_bounded_nonneg(&arg.value, "node_gap", arg.span)?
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

fn parse_directional_args(pipe: &PipeCall, args: &[Arg]) -> Result<(Option<f64>, bool), SemaError> {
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
            "gap" => gap = Some(expect_bounded_nonneg(&arg.value, "gap", arg.span)?),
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

fn parse_inside_args(args: &[Arg]) -> Result<Option<f64>, SemaError> {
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
                pad = Some(expect_bounded_nonneg(&arg.value, "pad", arg.span)?);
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

/// Runs static Type-1 semantic validation and lowering over a parsed [`Program`].
pub fn analyze(program: &Program) -> Result<ResolvedDiagram, SemaError> {
    let mut state = SemaState::new();
    state.precollect_claimed_ids(&program.stmts);
    state.collect_stmts(&program.stmts, None, None)?;
    let constraints = state.resolve_pipes()?;
    state.check_containment_cycles()?;
    let resolved_edges = state.resolve_edges()?;

    let declared_node_ids = state.nodes.iter().map(|n| n.id.clone()).collect();

    Ok(ResolvedDiagram {
        pack: state.pack.unwrap_or_else(|| String::from("figure")),
        units: state.units.unwrap_or_else(|| String::from("px")),
        theme: state.theme.unwrap_or(ThemeId::CleanLight),
        canvas_w: state.canvas_w,
        canvas_h: state.canvas_h,
        canvas_pad: state.canvas_pad,
        layout: state.layout.unwrap_or_default(),
        nodes: state.nodes,
        constraints,
        edges: resolved_edges.edges,
        dangling_endpoints: resolved_edges.dangling,
        declared_node_ids,
        declared_edges: resolved_edges.declared_edges,
        valid_declared_edges: resolved_edges.valid_declared_edges,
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
    fn future_packs_and_invalid_directives() {
        for pack in ["arch", "plan", "cad2d", "wire"] {
            let err = must_fail(&format!("pack(\"{pack}\")"));
            assert!(
                err.message.contains("Phase 2.3") && err.message.contains(pack),
                "unexpected error for {pack}: {}",
                err.message
            );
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
}
