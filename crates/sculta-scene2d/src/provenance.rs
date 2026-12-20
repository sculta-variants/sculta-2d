//! Source provenance metadata attached to compiled 2D scene elements.

use serde::{Deserialize, Serialize};

/// Exact byte and line/column span inside a `Sculta-Pipe` source document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SourceSpan {
    /// 1-based source line number.
    pub line: u32,
    /// 1-based source column number.
    pub col: u32,
    /// Inclusive UTF-8 byte offset where the construct starts.
    pub byte_start: usize,
    /// Exclusive UTF-8 byte offset where the construct ends.
    pub byte_end: usize,
}

/// Provenance linking a lowered scene primitive back to its source construct.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SourceProvenance {
    /// Source span of the originating declaration or statement.
    pub span: SourceSpan,
    /// Optional hierarchical instance path (e.g., `"zone_api.gateway"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instance_path: Option<String>,
    /// Optional short snippet of the originating statement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statement: Option<String>,
}
