//! End-to-end stratified single-pass compiler for `Sculta-2D`.

use std::error::Error;
use std::fmt;

use sculta_core::host::{AssetStore, MemoryAssetStore};
use sculta_core::lint::LintReport;
use sculta_core::mcp::ExitCode;
use sculta_scene2d::{FontError, FontRegistry, Scene2D, SourceSpan};

use crate::ast::Stmt;
use crate::figure::{FigureBuildError, compile_figure};
use crate::lint::{
    build_lint_report, diagnostics_for_dangling_endpoints, diagnostics_for_overconstrained,
    lint_figure_scene_with_fonts,
};
use crate::parser::{ParseError, parse};
use crate::sema::{PackId, ResolvedDiagram, SemaError, analyze};

/// Compilation options controlling strictness and optional timing metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileConfig {
    /// When `true`, any error diagnostic sets `report.strict_failed = true` and yields exit code `3`.
    pub strict: bool,
    /// Optional elapsed duration in milliseconds attached to the returned [`LintReport`].
    pub elapsed_ms: Option<u64>,
}

impl Default for CompileConfig {
    fn default() -> Self {
        Self {
            strict: true,
            elapsed_ms: None,
        }
    }
}

/// Hard compilation errors that prevent scene assembly and lint reporting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompileError {
    /// Syntax or Sub-Turing violation detected by the lexer/parser.
    Parse(ParseError),
    /// Static semantic validation error.
    Sema(SemaError),
    /// Injected font registry contained no usable fonts.
    Font(FontError),
    /// Malformed solver input or unexpected internal solver failure.
    SolverInternal(String),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(err) => write!(f, "{err}"),
            Self::Sema(err) => write!(f, "{err}"),
            Self::Font(err) => write!(f, "{err}"),
            Self::SolverInternal(msg) => write!(f, "layout solver error: {msg}"),
        }
    }
}

impl Error for CompileError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Parse(err) => Some(err),
            Self::Sema(err) => Some(err),
            Self::Font(err) => Some(err),
            Self::SolverInternal(_) => None,
        }
    }
}

impl From<ParseError> for CompileError {
    fn from(err: ParseError) -> Self {
        Self::Parse(err)
    }
}

impl From<SemaError> for CompileError {
    fn from(err: SemaError) -> Self {
        Self::Sema(err)
    }
}

impl From<FontError> for CompileError {
    fn from(err: FontError) -> Self {
        Self::Font(err)
    }
}

/// Result of compiling a syntactically and semantically valid `Sculta-2D` program.
#[derive(Debug, Clone, PartialEq)]
pub struct CompileOutput {
    /// Semantically resolved diagram (including inventory and dangling endpoints).
    pub diagram: ResolvedDiagram,
    /// Assembled [`Scene2D`] when layout solving succeeded; `None` when `OVERCONSTRAINED`.
    pub scene: Option<Scene2D>,
    /// Deterministic lint envelope covering spatial, optical, parity, and conflict checks.
    pub report: LintReport,
}

impl CompileOutput {
    /// Maps the compilation outcome to the standardized `sculta-core` process [`ExitCode`].
    #[must_use]
    pub fn exit_code(&self) -> ExitCode {
        if self.report.ok {
            ExitCode::Success
        } else if self.report.strict_failed || self.scene.is_none() {
            ExitCode::StrictLintFailure
        } else {
            ExitCode::Success
        }
    }
}

/// Compiles `source` end-to-end using caller-supplied `fonts` and sandboxed `assets`.
pub fn compile_source_with_assets(
    source: &str,
    fonts: &FontRegistry,
    assets: &dyn AssetStore,
    cfg: CompileConfig,
) -> Result<CompileOutput, CompileError> {
    let _ = assets;
    let program = parse(source)?;
    let diagram = analyze(&program)?;

    let pack_span = program
        .stmts
        .iter()
        .find_map(|stmt| match stmt {
            Stmt::Directive(dir) if dir.name == "pack" => Some(dir.span),
            _ => None,
        })
        .unwrap_or(SourceSpan {
            line: 1,
            col: 1,
            byte_start: 0,
            byte_end: 0,
        });

    match diagram.pack_id {
        PackId::Figure => match compile_figure(&diagram, fonts) {
            Ok(built) => {
                let diagnostics = lint_figure_scene_with_fonts(
                    &diagram,
                    &built.scene,
                    &built.overflows,
                    &built.edge_crossings,
                    Some(fonts),
                );
                let report = build_lint_report(diagnostics, cfg.strict, cfg.elapsed_ms);
                Ok(CompileOutput {
                    diagram,
                    scene: Some(built.scene),
                    report,
                })
            }
            Err(FigureBuildError::Overconstrained(conflicts)) => {
                let mut diagnostics = diagnostics_for_overconstrained(&conflicts);
                diagnostics.extend(diagnostics_for_dangling_endpoints(
                    &diagram.dangling_endpoints,
                ));
                let report = build_lint_report(diagnostics, cfg.strict, cfg.elapsed_ms);
                Ok(CompileOutput {
                    diagram,
                    scene: None,
                    report,
                })
            }
            Err(FigureBuildError::Font(err)) => Err(CompileError::Font(err)),
            Err(FigureBuildError::RangeExceeded { message, span }) => {
                Err(CompileError::Sema(SemaError {
                    message,
                    span,
                    hint: Some(String::from(
                        "Reduce node padding, font size, or label length so derived bounds stay within solver limits.",
                    )),
                }))
            }
            Err(FigureBuildError::SolverInternal(msg)) => Err(CompileError::SolverInternal(msg)),
        },
        PackId::Arch | PackId::Wire => Err(CompileError::Sema(SemaError {
            message: format!(
                "pack '{}' is parsed and validated in Phase 2.3 M1B; compiler dispatch lands in M2",
                diagram.pack_id.as_str()
            ),
            span: pack_span,
            hint: Some(String::from(
                "use pack(\"figure\") for full compilation until Phase 2.3 M2 lands",
            )),
        })),
        PackId::Plan | PackId::Cad2d => Err(CompileError::Sema(SemaError {
            message: format!(
                "pack '{}' is parsed and validated in Phase 2.3 M1B; compiler dispatch lands in M3",
                diagram.pack_id.as_str()
            ),
            span: pack_span,
            hint: Some(String::from(
                "use pack(\"figure\") for full compilation until Phase 2.3 M3 lands",
            )),
        })),
    }
}

/// Compiles `source` end-to-end using caller-supplied `fonts` (no OS/filesystem access).
pub fn compile_source(
    source: &str,
    fonts: &FontRegistry,
    cfg: CompileConfig,
) -> Result<CompileOutput, CompileError> {
    let assets = MemoryAssetStore::new();
    compile_source_with_assets(source, fonts, &assets, cfg)
}

/// Compiles `source` end-to-end using the bundled OFL font subset.
#[cfg(feature = "bundled-fonts")]
pub fn compile_source_bundled(
    source: &str,
    cfg: CompileConfig,
) -> Result<CompileOutput, CompileError> {
    let fonts = FontRegistry::bundled();
    compile_source(source, &fonts, cfg)
}
