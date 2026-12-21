//! AST types for Sculta-Pipe 2D v0.2.

use sculta_scene2d::SourceSpan;
use serde::{Deserialize, Serialize};

/// Complete parsed Sculta-Pipe 2D program.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Program {
    /// Ordered top-level statements.
    pub stmts: Vec<Stmt>,
}

/// Top-level or container-scoped statement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Stmt {
    /// File-level directive (`pack`, `units`, `theme`, `canvas`, `layout`).
    Directive(Directive),
    /// Named entity declaration (`id = callee(...) | pipe(...) { ... }`).
    Decl(Decl),
    /// Directed connector statement (`route(...)`, `arrow(...)`, `flow(...)`, or `flow_link(...)`).
    Edge(EdgeStmt),
    /// Bare (anonymous) pack item statement (`callout(...)`, `door(...)`, `poly(...)`, etc.).
    Item(ItemStmt),
}

/// File-level directive statement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Directive {
    /// Directive name (`pack`, `units`, `theme`, `canvas`, or `layout`).
    pub name: String,
    /// Positional and named directive arguments.
    pub args: Vec<Arg>,
    /// Source span covering the directive call.
    pub span: SourceSpan,
    /// Exact trimmed source snippet.
    pub statement: String,
}

/// Named entity declaration with optional constraint pipes and container child statements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decl {
    /// Declared identifier in the flat diagram namespace.
    pub id: String,
    /// Entity constructor callee (e.g., `box`, `node`, `group`, `zone`, `callout`).
    pub callee: String,
    /// Positional and named constructor arguments.
    pub args: Vec<Arg>,
    /// Attached layout pipe constraints.
    pub pipes: Vec<PipeCall>,
    /// Child statements inside a `{ ... }` container block.
    pub children: Vec<Stmt>,
    /// Whether a `{ ... }` body block was explicitly written (distinguishes empty `{}` from omitted).
    #[serde(default)]
    pub has_body: bool,
    /// Source span covering the entire declaration (including any child block).
    pub span: SourceSpan,
    /// Exact trimmed source snippet.
    pub statement: String,
}

/// Single `| constraint(...)` clause attached to a declaration or callout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipeCall {
    /// Constraint name (e.g., `east_of`, `align_x`, `inside`, `flush`).
    pub name: String,
    /// Positional and named constraint arguments.
    pub args: Vec<Arg>,
    /// Source span covering `| name(...)`.
    pub span: SourceSpan,
    /// Exact trimmed source snippet.
    pub statement: String,
}

/// Edge statement (`route`, `arrow`, `flow`, or `flow_link`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeStmt {
    /// Statement callee (`route`, `arrow`, `flow`, or `flow_link`).
    pub callee: String,
    /// Source node and optional port.
    pub source: Endpoint,
    /// Target node and optional port.
    pub target: Endpoint,
    /// Optional trailing named arguments (`id`, `label`, `role`, `style`, `bidirectional`, etc.).
    pub named_args: Vec<Arg>,
    /// Source span covering the edge statement.
    pub span: SourceSpan,
    /// Exact trimmed source snippet.
    pub statement: String,
}

/// Bare (anonymous) pack item statement with optional pipe constraints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemStmt {
    /// Item constructor callee (e.g., `callout`, `door`, `window`, `dim`, `poly`, `hole`).
    pub callee: String,
    /// Positional and named item arguments.
    pub args: Vec<Arg>,
    /// Attached layout pipe constraints.
    pub pipes: Vec<PipeCall>,
    /// Source span covering the item statement and its pipe chain.
    pub span: SourceSpan,
    /// Exact trimmed source snippet.
    pub statement: String,
}

/// Edge endpoint referencing a node identifier and optional named port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Endpoint {
    /// Referenced node identifier.
    pub node_id: String,
    /// Optional port name after `.`.
    pub port: Option<String>,
    /// Source span covering the endpoint.
    pub span: SourceSpan,
}

/// Positional or named argument passed to a directive, entity, pipe, or edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Arg {
    /// Optional parameter name (`Some("w")` for `w=120`, `None` for positional).
    pub name: Option<String>,
    /// Argument value expression.
    pub value: Value,
    /// Source span covering the argument.
    pub span: SourceSpan,
}

/// Literal, identifier, endpoint, or list value in Sculta-Pipe 2D v0.2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Value {
    /// String literal value.
    Str(String),
    /// Numeric literal value.
    Number(f64),
    /// Boolean literal value.
    Bool(bool),
    /// Bare identifier value (e.g., node target or port name).
    Ident(String),
    /// Dotted endpoint reference (`node_id.port`, e.g., `lab.north_wall` or `p.bore_a`).
    PortRef(Endpoint),
    /// List literal (`[v1, v2, ...]`).
    List(Vec<Value>),
}
