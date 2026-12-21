//! Stateful copy-on-write [`TxStack`] session for `Sculta-2D`.
//!
//! Core compilation, inspection, transaction control, and in-memory export work on
//! `wasm32-unknown-unknown` with `--no-default-features`. Filesystem writes are gated
//! behind `#[cfg(feature = "native")]`.

#[cfg(feature = "native")]
use std::collections::BTreeSet;
#[cfg(feature = "native")]
use std::path::Path;

use sculta_core::host::Clock;
#[cfg(not(feature = "native"))]
use sculta_core::host::FixedClock;
#[cfg(feature = "native")]
use sculta_core::host::SystemClock;
use sculta_core::lint::{Diagnostic, LintReport};
use sculta_core::mcp::ExitCode;
use sculta_core::meta::sha256_hex;
#[cfg(feature = "native")]
use sculta_core::meta::sidecar_path_for;
use sculta_core::proof::DEFAULT_PROOF_SIZE_PX;
use sculta_core::tx::{TxAction, TxError, TxStack, TxStatus};
use sculta_scene2d::{FontRegistry, render_png_proof, render_svg};
#[cfg(feature = "native")]
use sculta_scene2d::{Scene2D, build_sculta_meta};
use serde_json::{Value, json};

use crate::TOOL_NAME;
use crate::compile::{CompileConfig, CompileOutput, compile_source};
use crate::topics;

/// Maximum permitted longest-edge PNG proof dimension in pixels.
pub const MAX_PROOF_SIZE_PX: u32 = 16_384;

/// Copy-on-write session state managed inside [`TxStack`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SceneState {
    /// Active `Sculta-Pipe` 2D source code.
    pub source: String,
}

/// Request arguments for [`SceneSession::eval`].
#[derive(Debug, Clone)]
pub struct EvalRequest {
    /// `Sculta-Pipe` source code to compile.
    pub code: String,
    /// Roll back atomically on exit `1` or exit `3` failures (default `true`).
    pub strict: bool,
    /// Run deterministic structural and perceptual lints (default `true`).
    pub lint: bool,
    /// Output paths (`.svg`, `.png`). `.png` also attaches inline PNG bytes.
    pub out: Vec<String>,
    /// Longest-edge PNG proof pixel dimension (default `1200`).
    pub size: u32,
    /// Emit `.sculta-meta.json` sidecar files alongside exported artifacts (default `true`).
    pub emit_meta: bool,
}

impl Default for EvalRequest {
    fn default() -> Self {
        Self {
            code: String::new(),
            strict: true,
            lint: true,
            out: Vec::new(),
            size: DEFAULT_PROOF_SIZE_PX,
            emit_meta: true,
        }
    }
}

/// Request arguments for [`SceneSession::inspect`].
#[derive(Debug, Clone)]
pub struct InspectRequest {
    /// Include lint diagnostics in the inspection payload (default `true`).
    pub lint: bool,
    /// Optional semantic element ID filter.
    pub target: Option<String>,
    /// Optional lazy topic reference (`grammar`, `recipes`, `primitives`, `themes`, `lints`, `sidecars`).
    pub topic: Option<String>,
}

impl Default for InspectRequest {
    fn default() -> Self {
        Self {
            lint: true,
            target: None,
            topic: None,
        }
    }
}

/// Request arguments for [`SceneSession::export_current`].
#[derive(Debug, Clone)]
pub struct ExportRequest {
    /// Output paths (`.svg`, `.png`).
    pub paths: Vec<String>,
    /// Longest-edge PNG proof pixel dimension (default `1200`).
    pub size: u32,
    /// Emit `.sculta-meta.json` sidecar files alongside exported artifacts (default `true`).
    pub emit_meta: bool,
}

impl Default for ExportRequest {
    fn default() -> Self {
        Self {
            paths: Vec::new(),
            size: DEFAULT_PROOF_SIZE_PX,
            emit_meta: true,
        }
    }
}

/// Outcome returned by [`SceneSession::eval`].
#[derive(Debug, Clone)]
pub struct EvalOutcome {
    /// Standardized exit code (`0`, `1`, `2`, or `3`).
    pub exit_code: ExitCode,
    /// Canonical JSON response payload.
    pub json: Value,
    /// Inline PNG proof buffers generated for `.png` exports.
    pub inline_pngs: Vec<Vec<u8>>,
}

/// Successful outcome returned by [`SceneSession::export_current`].
#[derive(Debug, Clone)]
pub struct ExportOutcome {
    /// JSON response listing exported artifacts and optional sidecars.
    pub json: Value,
    /// Inline PNG proof buffers generated for `.png` exports.
    pub inline_pngs: Vec<Vec<u8>>,
}

/// Error outcome returned by export methods.
#[derive(Debug, Clone)]
pub struct ExportError {
    /// Standardized exit code (`1`, `2`, or `3`).
    pub exit_code: ExitCode,
    /// Structured JSON error envelope.
    pub json: Value,
}

#[cfg(feature = "native")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportFormat {
    Svg,
    Png,
}

#[cfg(feature = "native")]
impl ExportFormat {
    fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?;
        if ext.eq_ignore_ascii_case("svg") {
            Some(Self::Svg)
        } else if ext.eq_ignore_ascii_case("png") {
            Some(Self::Png)
        } else {
            None
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Svg => "svg",
            Self::Png => "png",
        }
    }
}

#[cfg(feature = "native")]
struct PlannedExport {
    raw_path: String,
    format: ExportFormat,
    artifact_name: String,
    sidecar_path: Option<String>,
}

#[cfg(not(feature = "native"))]
struct PlannedExport;

#[cfg(feature = "native")]
struct PreparedArtifact {
    raw_path: String,
    bytes: Vec<u8>,
    sidecar: Option<(String, Vec<u8>)>,
    inline_png: Option<Vec<u8>>,
}

#[cfg(not(feature = "native"))]
struct PreparedArtifact;

struct WrittenArtifacts {
    exported: Vec<String>,
    sidecars: Vec<String>,
    inline_pngs: Vec<Vec<u8>>,
}

/// Stateful `Sculta-2D` session holding CoW source history, fonts, clock, and compile cache.
pub struct SceneSession {
    tx: TxStack<SceneState>,
    fonts: FontRegistry,
    clock: Box<dyn Clock>,
    cache: Option<(String, CompileOutput)>,
}

#[cfg(feature = "bundled-fonts")]
impl Default for SceneSession {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneSession {
    /// Creates a new session using the bundled OFL font subset.
    #[cfg(feature = "bundled-fonts")]
    #[must_use]
    pub fn new() -> Self {
        Self::with_fonts(FontRegistry::bundled())
    }

    /// Creates a new session with caller-supplied fonts and the platform default clock.
    #[must_use]
    pub fn with_fonts(fonts: FontRegistry) -> Self {
        #[cfg(feature = "native")]
        let clock: Box<dyn Clock> = Box::new(SystemClock::new());
        #[cfg(not(feature = "native"))]
        let clock: Box<dyn Clock> = Box::new(FixedClock::new("1970-01-01"));
        Self::with_fonts_and_clock(fonts, clock)
    }

    /// Creates a new session with explicit fonts and clock (useful for deterministic hosts/tests).
    #[must_use]
    pub fn with_fonts_and_clock(fonts: FontRegistry, clock: Box<dyn Clock>) -> Self {
        Self {
            tx: TxStack::new(SceneState::default()),
            fonts,
            clock,
            cache: None,
        }
    }

    /// Returns the monotonic CoW transaction revision counter.
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.tx.revision()
    }

    /// Returns the active `Sculta-Pipe` source string.
    #[must_use]
    pub fn active_source(&self) -> &str {
        &self.tx.state().source
    }

    /// Evaluates `req.code`, runs lints, optionally exports artifacts, and commits CoW state.
    pub fn eval(&mut self, req: EvalRequest) -> EvalOutcome {
        let planned = match preflight_outputs(&req.out, req.size, req.emit_meta) {
            Ok(v) => v,
            Err(msg) => {
                return EvalOutcome {
                    exit_code: ExitCode::CliIoError,
                    json: error_envelope(msg, self.tx.revision()),
                    inline_pngs: Vec::new(),
                };
            }
        };

        let t0 = self.clock.elapsed_ms();
        let compiled = compile_source(
            &req.code,
            &self.fonts,
            CompileConfig {
                strict: req.strict,
                elapsed_ms: None,
            },
        );
        let elapsed_ms = match (t0, self.clock.elapsed_ms()) {
            (Some(start), Some(end)) => Some(end.saturating_sub(start)),
            _ => None,
        };

        let mut output = match compiled {
            Ok(mut out) => {
                out.report.summary.elapsed_ms = elapsed_ms;
                out
            }
            Err(err) => {
                let err_msg = err.to_string();
                let mut mutated = false;
                let _: Result<(), ()> = self.tx.apply(req.strict, |state| {
                    state.source = req.code.clone();
                    mutated = !req.strict;
                    Err(())
                });
                if mutated {
                    self.cache = None;
                }
                return EvalOutcome {
                    exit_code: ExitCode::EvalError,
                    json: error_envelope(err_msg, self.tx.revision()),
                    inline_pngs: Vec::new(),
                };
            }
        };

        if output.scene.is_none() {
            let mut retained = false;
            let _: Result<(), ()> = self.tx.apply(req.strict, |state| {
                state.source = req.code.clone();
                retained = !req.strict;
                Err(())
            });
            if retained {
                self.cache = Some((req.code, output.clone()));
            }
            return EvalOutcome {
                exit_code: ExitCode::StrictLintFailure,
                json: output.report.to_compact_json(),
                inline_pngs: Vec::new(),
            };
        }

        if req.lint && req.strict && !output.report.ok {
            let _: Result<(), ()> = self.tx.apply(true, |state| {
                state.source = req.code.clone();
                Err(())
            });
            return EvalOutcome {
                exit_code: ExitCode::StrictLintFailure,
                json: output.report.to_compact_json(),
                inline_pngs: Vec::new(),
            };
        }

        let Some(scene) = output.scene.as_ref() else {
            return EvalOutcome {
                exit_code: ExitCode::StrictLintFailure,
                json: output.report.to_compact_json(),
                inline_pngs: Vec::new(),
            };
        };

        let source_sha256 = sha256_hex(req.code.as_bytes());
        let prepared =
            match prepare_artifacts(scene, &self.fonts, &source_sha256, &planned, req.size) {
                Ok(items) => items,
                Err(err_msg) => {
                    let mut retained = false;
                    let _: Result<(), ()> = self.tx.apply(req.strict, |state| {
                        state.source = req.code.clone();
                        retained = !req.strict;
                        Err(())
                    });
                    if retained {
                        self.cache = None;
                    }
                    return EvalOutcome {
                        exit_code: ExitCode::EvalError,
                        json: error_envelope(err_msg, self.tx.revision()),
                        inline_pngs: Vec::new(),
                    };
                }
            };

        let WrittenArtifacts {
            exported,
            sidecars,
            inline_pngs,
        } = match write_prepared_artifacts(&prepared) {
            Ok(v) => v,
            Err(err_msg) => {
                let mut retained = false;
                let _: Result<(), ()> = self.tx.apply(req.strict, |state| {
                    state.source = req.code.clone();
                    retained = !req.strict;
                    Err(())
                });
                if retained {
                    self.cache = None;
                }
                return EvalOutcome {
                    exit_code: ExitCode::CliIoError,
                    json: error_envelope(err_msg, self.tx.revision()),
                    inline_pngs: Vec::new(),
                };
            }
        };

        let code_for_cache = req.code.clone();
        let _: Result<(), ()> = self.tx.apply(true, |state| {
            state.source = req.code;
            Ok(())
        });

        let mut payload = if req.lint {
            output.report.to_compact_json()
        } else {
            let mut clean = LintReport::clean(TOOL_NAME);
            clean.summary.elapsed_ms = elapsed_ms;
            clean.to_compact_json()
        };

        // Keep cache report fresh for subsequent inspect() calls.
        output.report.summary.elapsed_ms = elapsed_ms;
        self.cache = Some((code_for_cache, output));

        if !exported.is_empty()
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert(
                String::from("exported"),
                Value::Array(exported.into_iter().map(Value::String).collect()),
            );
            if req.emit_meta {
                obj.insert(
                    String::from("sidecars"),
                    Value::Array(sidecars.into_iter().map(Value::String).collect()),
                );
            }
        }

        EvalOutcome {
            exit_code: ExitCode::Success,
            json: payload,
            inline_pngs,
        }
    }

    /// Executes a CoW transaction operation and clears the compile cache on state restoration.
    pub fn tx(&mut self, action: TxAction, tag: Option<String>) -> Result<TxStatus, TxError> {
        let status = self.tx.execute(action, tag)?;
        if matches!(
            action,
            TxAction::Rollback | TxAction::Undo | TxAction::Reset
        ) {
            self.cache = None;
        }
        Ok(status)
    }

    /// Queries active scene geometry/lints or returns a lazy reference topic.
    pub fn inspect(&mut self, req: InspectRequest) -> Result<Value, String> {
        if let Some(topic) = req.topic {
            return topics::topic_reference(&topic);
        }

        let output = self.ensure_compiled()?;
        let target = req.target.as_deref();

        let (units, theme, width, height, canvas_pad, nodes, edges, labels) = match &output.scene {
            Some(scene) => (
                scene.units.as_str(),
                scene.theme.as_str(),
                scene.width,
                scene.height,
                scene.canvas_pad,
                scene
                    .nodes
                    .iter()
                    .filter(|n| target.is_none_or(|t| n.id == t))
                    .map(|n| {
                        json!({
                            "id": n.id,
                            "kind": n.kind.as_str(),
                            "label": n.label,
                            "sublabel": n.sublabel,
                            "parent_id": n.parent_id,
                            "bbox": [n.rect.x0, n.rect.y0, n.rect.x1, n.rect.y1],
                            "ports": n.ports,
                        })
                    })
                    .collect::<Vec<_>>(),
                scene
                    .edges
                    .iter()
                    .filter(|e| {
                        target.is_none_or(|t| e.id == t || e.source_id == t || e.target_id == t)
                    })
                    .map(|e| {
                        json!({
                            "id": e.id,
                            "source_id": e.source_id,
                            "source_port": e.source_port,
                            "target_id": e.target_id,
                            "target_port": e.target_port,
                            "role": e.role.as_str(),
                            "style": e.style.as_str(),
                            "label": e.label,
                            "bidirectional": e.bidirectional,
                        })
                    })
                    .collect::<Vec<_>>(),
                scene
                    .labels
                    .iter()
                    .filter(|l| target.is_none_or(|t| l.id == t || l.owner_id == t))
                    .map(|l| {
                        json!({
                            "id": l.id,
                            "owner_id": l.owner_id,
                            "text": l.text,
                            "bbox": [l.rect.x0, l.rect.y0, l.rect.x1, l.rect.y1],
                            "font_size": l.font_size,
                        })
                    })
                    .collect::<Vec<_>>(),
            ),
            None => (
                output.diagram.units.as_str(),
                output.diagram.theme.as_str(),
                0.0,
                0.0,
                output.diagram.canvas_pad.unwrap_or(0.0),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
        };

        let mut payload = json!({
            "tool": TOOL_NAME,
            "revision": self.tx.revision(),
            "units": units,
            "theme": theme,
            "width": width,
            "height": height,
            "canvas_pad": canvas_pad,
            "nodes": nodes,
            "edges": edges,
            "labels": labels,
        });

        if req.lint {
            let lint_val = filtered_lint_json(&output.report, target);
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(String::from("lint"), lint_val);
            }
        }

        Ok(payload)
    }

    /// Exports the active clean scene to requested `.svg`/`.png` paths (strict parity).
    pub fn export_current(&mut self, req: ExportRequest) -> Result<ExportOutcome, ExportError> {
        if self.tx.state().source.trim().is_empty() {
            return Err(ExportError {
                exit_code: ExitCode::EvalError,
                json: error_envelope("no active scene; call eval first", self.tx.revision()),
            });
        }
        if req.paths.is_empty() {
            return Err(ExportError {
                exit_code: ExitCode::CliIoError,
                json: error_envelope("at least one output path is required", self.tx.revision()),
            });
        }

        let planned =
            preflight_outputs(&req.paths, req.size, req.emit_meta).map_err(|msg| ExportError {
                exit_code: ExitCode::CliIoError,
                json: error_envelope(msg, self.tx.revision()),
            })?;

        let source_sha256 = sha256_hex(self.tx.state().source.as_bytes());
        let output = self.ensure_compiled().map_err(|msg| ExportError {
            exit_code: ExitCode::EvalError,
            json: error_envelope(msg, self.tx.revision()),
        })?;

        if !output.report.ok || output.scene.is_none() {
            return Err(ExportError {
                exit_code: ExitCode::StrictLintFailure,
                json: output.report.to_compact_json(),
            });
        }

        let Some(scene) = output.scene.as_ref() else {
            return Err(ExportError {
                exit_code: ExitCode::StrictLintFailure,
                json: output.report.to_compact_json(),
            });
        };

        let prepared = prepare_artifacts(scene, &self.fonts, &source_sha256, &planned, req.size)
            .map_err(|msg| ExportError {
                exit_code: ExitCode::EvalError,
                json: error_envelope(msg, self.tx.revision()),
            })?;

        let WrittenArtifacts {
            exported,
            sidecars,
            inline_pngs,
        } = write_prepared_artifacts(&prepared).map_err(|msg| ExportError {
            exit_code: ExitCode::CliIoError,
            json: error_envelope(msg, self.tx.revision()),
        })?;

        let mut payload = json!({
            "ok": true,
            "tool": TOOL_NAME,
            "exported": exported,
        });
        if req.emit_meta
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert(
                String::from("sidecars"),
                Value::Array(sidecars.into_iter().map(Value::String).collect()),
            );
        }

        Ok(ExportOutcome {
            json: payload,
            inline_pngs,
        })
    }

    /// Exports the active clean scene to an in-memory SVG string (WASM-friendly).
    pub fn export_svg_memory(&mut self) -> Result<String, ExportError> {
        let output = self.require_clean_scene()?;
        let Some(scene) = output.scene.as_ref() else {
            return Err(ExportError {
                exit_code: ExitCode::StrictLintFailure,
                json: output.report.to_compact_json(),
            });
        };
        Ok(render_svg(scene))
    }

    /// Exports the active clean scene to in-memory PNG bytes (WASM-friendly).
    pub fn export_png_memory(&mut self, size: u32) -> Result<Vec<u8>, ExportError> {
        validate_png_size(size).map_err(|msg| ExportError {
            exit_code: ExitCode::CliIoError,
            json: error_envelope(msg, self.tx.revision()),
        })?;
        let output = self.require_clean_scene()?;
        let Some(scene) = output.scene.as_ref() else {
            return Err(ExportError {
                exit_code: ExitCode::StrictLintFailure,
                json: output.report.to_compact_json(),
            });
        };
        let (png, _, _) =
            render_png_proof(scene, &self.fonts, size).map_err(|err| ExportError {
                exit_code: ExitCode::EvalError,
                json: error_envelope(err.to_string(), self.tx.revision()),
            })?;
        Ok(png)
    }

    fn require_clean_scene(&mut self) -> Result<CompileOutput, ExportError> {
        if self.tx.state().source.trim().is_empty() {
            return Err(ExportError {
                exit_code: ExitCode::EvalError,
                json: error_envelope("no active scene; call eval first", self.tx.revision()),
            });
        }
        let output = self.ensure_compiled().map_err(|msg| ExportError {
            exit_code: ExitCode::EvalError,
            json: error_envelope(msg, self.tx.revision()),
        })?;
        if !output.report.ok || output.scene.is_none() {
            return Err(ExportError {
                exit_code: ExitCode::StrictLintFailure,
                json: output.report.to_compact_json(),
            });
        }
        Ok(output)
    }

    fn ensure_compiled(&mut self) -> Result<CompileOutput, String> {
        let active = self.tx.state().source.clone();
        if active.trim().is_empty() {
            return Err(String::from(
                "no active scene; call eval first or pass topic=...",
            ));
        }
        if let Some((cached_src, cached_out)) = &self.cache
            && cached_src == &active
        {
            return Ok(cached_out.clone());
        }
        let output = compile_source(&active, &self.fonts, CompileConfig::default())
            .map_err(|e| e.to_string())?;
        self.cache = Some((active, output.clone()));
        Ok(output)
    }
}

fn error_envelope(message: impl Into<String>, revision: u64) -> Value {
    json!({
        "ok": false,
        "tool": TOOL_NAME,
        "error": message.into(),
        "revision": revision,
    })
}

fn validate_png_size(size: u32) -> Result<(), String> {
    if size == 0 || size > MAX_PROOF_SIZE_PX {
        return Err(format!(
            "invalid PNG size {size}; expected integer in 1..={MAX_PROOF_SIZE_PX}"
        ));
    }
    Ok(())
}

fn diag_matches_target(diag: &Diagnostic, target: &str) -> bool {
    let Some(raw) = diag.target.as_deref() else {
        return false;
    };
    let segment_matches = |seg: &str| {
        seg == target
            || seg
                .strip_prefix(target)
                .is_some_and(|rest| rest.starts_with('.'))
    };
    segment_matches(raw)
        || raw.split(" <-> ").any(segment_matches)
        || raw.split(" -> ").any(segment_matches)
}

fn filtered_lint_json(report: &LintReport, target: Option<&str>) -> Value {
    let Some(t) = target else {
        return report.to_compact_json();
    };
    let errors: Vec<Diagnostic> = report
        .errors
        .iter()
        .filter(|d| diag_matches_target(d, t))
        .cloned()
        .collect();
    let warnings: Vec<Diagnostic> = report
        .warnings
        .iter()
        .filter(|d| diag_matches_target(d, t))
        .cloned()
        .collect();
    let filtered = LintReport::from_diagnostics(
        report.tool.clone(),
        report.strict_failed,
        report.summary.elapsed_ms,
        errors.into_iter().chain(warnings).collect(),
    );
    filtered.to_compact_json()
}

#[cfg(feature = "native")]
fn dedup_key(path: &Path) -> String {
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        let base = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(canon_parent) = std::fs::canonicalize(base) {
            return canon_parent.join(name).to_string_lossy().into_owned();
        }
    }
    path.to_string_lossy().into_owned()
}

fn preflight_outputs(
    raw_paths: &[String],
    size: u32,
    emit_meta: bool,
) -> Result<Vec<PlannedExport>, String> {
    if raw_paths.is_empty() {
        return Ok(Vec::new());
    }

    #[cfg(not(feature = "native"))]
    {
        let _ = (size, emit_meta);
        Err(String::from(
            "filesystem export is unavailable without the `native` feature; use pure-memory export helpers",
        ))
    }

    #[cfg(feature = "native")]
    {
        let mut planned = Vec::with_capacity(raw_paths.len());
        let mut seen_outputs = BTreeSet::new();
        let mut seen_sidecars = BTreeSet::new();
        let mut needs_png = false;

        for raw in raw_paths {
            if raw.trim().is_empty() {
                return Err(String::from("output path must not be empty"));
            }
            let path = Path::new(raw);
            let Some(format) = ExportFormat::from_path(path) else {
                return Err(format!(
                    "unsupported output extension for `{raw}`; expected .svg or .png"
                ));
            };
            if format == ExportFormat::Png {
                needs_png = true;
            }
            if path.is_dir() {
                return Err(format!("output path `{raw}` is a directory"));
            }
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                return Err(format!("output path `{raw}` has no valid file name"));
            };
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
                && !parent.is_dir()
            {
                return Err(format!(
                    "parent directory `{}` does not exist for output `{raw}`",
                    parent.display()
                ));
            }

            let out_key = dedup_key(path);
            if !seen_outputs.insert(out_key.clone()) {
                return Err(format!("duplicate output path `{raw}`"));
            }

            let sidecar_path = if emit_meta {
                let sc = sidecar_path_for(path);
                if sc.is_dir() {
                    return Err(format!("sidecar path `{}` is a directory", sc.display()));
                }
                let sc_key = dedup_key(&sc);
                if !seen_sidecars.insert(sc_key.clone()) || seen_outputs.contains(&sc_key) {
                    return Err(format!(
                        "duplicate or conflicting sidecar path `{}`",
                        sc.display()
                    ));
                }
                Some(sc.to_string_lossy().into_owned())
            } else {
                None
            };

            planned.push(PlannedExport {
                raw_path: raw.clone(),
                format,
                artifact_name: file_name.to_owned(),
                sidecar_path,
            });
        }

        if needs_png {
            validate_png_size(size)?;
        }

        // Guard against an earlier sidecar colliding with a later output path.
        if emit_meta {
            for sc in &seen_sidecars {
                if seen_outputs.contains(sc) {
                    return Err(format!(
                        "output path collides with generated sidecar path `{sc}`"
                    ));
                }
            }
        }

        Ok(planned)
    }
}

#[cfg(feature = "native")]
fn prepare_artifacts(
    scene: &Scene2D,
    fonts: &FontRegistry,
    source_sha256: &str,
    planned: &[PlannedExport],
    size: u32,
) -> Result<Vec<PreparedArtifact>, String> {
    let mut prepared = Vec::with_capacity(planned.len());
    let mut cached_svg: Option<String> = None;
    let mut cached_png: Option<(Vec<u8>, [u32; 2])> = None;

    for item in planned {
        let (bytes, intrinsic_px, inline_png) = match item.format {
            ExportFormat::Svg => {
                let svg = cached_svg.get_or_insert_with(|| render_svg(scene));
                (svg.as_bytes().to_vec(), None, None)
            }
            ExportFormat::Png => {
                let (png, w, h) = match &cached_png {
                    Some((buf, dims)) => (buf.clone(), dims[0], dims[1]),
                    None => {
                        let rendered =
                            render_png_proof(scene, fonts, size).map_err(|e| e.to_string())?;
                        cached_png = Some((rendered.0.clone(), [rendered.1, rendered.2]));
                        rendered
                    }
                };
                (png.clone(), Some([w, h]), Some(png))
            }
        };

        let sidecar = match &item.sidecar_path {
            Some(sc_path) => {
                let meta = build_sculta_meta(
                    scene,
                    env!("CARGO_PKG_VERSION"),
                    source_sha256,
                    &item.artifact_name,
                    item.format.as_str(),
                    intrinsic_px,
                )
                .map_err(|e| e.to_string())?;
                let json_bytes = meta
                    .to_json_string()
                    .map_err(|e| e.to_string())?
                    .into_bytes();
                Some((sc_path.clone(), json_bytes))
            }
            None => None,
        };

        prepared.push(PreparedArtifact {
            raw_path: item.raw_path.clone(),
            bytes,
            sidecar,
            inline_png,
        });
    }

    Ok(prepared)
}

#[cfg(not(feature = "native"))]
fn prepare_artifacts(
    _scene: &sculta_scene2d::Scene2D,
    _fonts: &FontRegistry,
    _source_sha256: &str,
    planned: &[PlannedExport],
    _size: u32,
) -> Result<Vec<PreparedArtifact>, String> {
    if !planned.is_empty() {
        return Err(String::from(
            "filesystem export is unavailable without the `native` feature",
        ));
    }
    Ok(Vec::new())
}

#[cfg(feature = "native")]
fn write_prepared_artifacts(prepared: &[PreparedArtifact]) -> Result<WrittenArtifacts, String> {
    let mut created_files: Vec<std::path::PathBuf> = Vec::new();
    let mut exported = Vec::with_capacity(prepared.len());
    let mut sidecars = Vec::new();
    let mut inline_pngs = Vec::new();

    for item in prepared {
        let out_path = Path::new(&item.raw_path);
        let existed = out_path.exists();
        if let Err(err) = std::fs::write(out_path, &item.bytes) {
            for created in &created_files {
                let _ = std::fs::remove_file(created);
            }
            return Err(format!("failed to write `{}`: {err}", item.raw_path));
        }
        if !existed {
            created_files.push(out_path.to_path_buf());
        }
        exported.push(item.raw_path.clone());

        if let Some((sc_path_str, sc_bytes)) = &item.sidecar {
            let sc_path = Path::new(sc_path_str);
            let sc_existed = sc_path.exists();
            if let Err(err) = std::fs::write(sc_path, sc_bytes) {
                for created in &created_files {
                    let _ = std::fs::remove_file(created);
                }
                return Err(format!("failed to write sidecar `{sc_path_str}`: {err}"));
            }
            if !sc_existed {
                created_files.push(sc_path.to_path_buf());
            }
            sidecars.push(sc_path_str.clone());
        }

        if let Some(png) = &item.inline_png {
            inline_pngs.push(png.clone());
        }
    }

    Ok(WrittenArtifacts {
        exported,
        sidecars,
        inline_pngs,
    })
}

#[cfg(not(feature = "native"))]
fn write_prepared_artifacts(prepared: &[PreparedArtifact]) -> Result<WrittenArtifacts, String> {
    if !prepared.is_empty() {
        return Err(String::from(
            "filesystem export is unavailable without the `native` feature",
        ));
    }
    Ok(WrittenArtifacts {
        exported: Vec::new(),
        sidecars: Vec::new(),
        inline_pngs: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use sculta_core::mcp::ExitCode;
    use sculta_core::tx::TxAction;
    use sculta_scene2d::FontRegistry;

    #[cfg(feature = "native")]
    use super::ExportRequest;
    use super::{EvalRequest, InspectRequest, SceneSession};

    const CLEAN_SRC: &str = r#"
pack("figure")
units("px")
theme("clean-light")
a = box("Alpha")
b = box("Beta") | east_of(a, gap=72) | align_y(a)
arrow(a.east -> b.west, role="flow", label="next")
"#;

    const CLEAN_SRC_V2: &str = r#"
pack("figure")
units("px")
theme("clean-dark")
x = node("Origin")
"#;

    const OVERCONSTRAINED_SRC: &str = r#"
pack("figure")
a = box("A")
b = box("B") | east_of(a, gap=20) | west_of(a, gap=20)
"#;

    fn test_fonts() -> FontRegistry {
        FontRegistry::from_slices([
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf")
                .as_slice(),
        ])
    }

    #[test]
    fn strict_rollback_preserves_prior_revision_and_scene_on_exit_1_and_3() {
        let mut session = SceneSession::with_fonts(test_fonts());
        let ok = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            ..EvalRequest::default()
        });
        assert_eq!(ok.exit_code, ExitCode::Success);
        assert_eq!(ok.json["ok"], true);
        assert_eq!(ok.json["summary"]["errors"], 0);
        assert_eq!(ok.json["summary"]["warnings"], 0);
        assert!(ok.json.get("errors").is_none());
        let rev1 = session.revision();

        // Exit 1: parse error with strict=true rolls back cleanly.
        let err1 = session.eval(EvalRequest {
            code: String::from("for i = 1"),
            strict: true,
            ..EvalRequest::default()
        });
        assert_eq!(err1.exit_code, ExitCode::EvalError);
        assert_eq!(session.revision(), rev1);
        assert_eq!(session.active_source(), CLEAN_SRC);

        // Exit 3: OVERCONSTRAINED with strict=true rolls back cleanly.
        let err3 = session.eval(EvalRequest {
            code: String::from(OVERCONSTRAINED_SRC),
            strict: true,
            ..EvalRequest::default()
        });
        assert_eq!(err3.exit_code, ExitCode::StrictLintFailure);
        assert_eq!(session.revision(), rev1);
        assert_eq!(session.active_source(), CLEAN_SRC);

        // Inspect still sees the original Alpha/Beta nodes.
        let info = session
            .inspect(InspectRequest::default())
            .expect("inspect should still work");
        assert_eq!(info["nodes"].as_array().expect("nodes array").len(), 2);
    }

    #[test]
    fn tx_undo_rollback_reset_clears_cache_for_inspect() {
        let mut session = SceneSession::with_fonts(test_fonts());
        assert_eq!(
            session
                .eval(EvalRequest {
                    code: String::from(CLEAN_SRC),
                    ..EvalRequest::default()
                })
                .exit_code,
            ExitCode::Success
        );
        session
            .tx(TxAction::Checkpoint, Some(String::from("v1")))
            .expect("checkpoint");

        assert_eq!(
            session
                .eval(EvalRequest {
                    code: String::from(CLEAN_SRC_V2),
                    ..EvalRequest::default()
                })
                .exit_code,
            ExitCode::Success
        );
        let v2 = session.inspect(InspectRequest::default()).expect("v2");
        assert_eq!(v2["theme"], "clean-dark");
        assert_eq!(v2["nodes"].as_array().expect("nodes").len(), 1);

        session.tx(TxAction::Undo, None).expect("undo");
        let after_undo = session
            .inspect(InspectRequest::default())
            .expect("after undo");
        assert_eq!(after_undo["theme"], "clean-light");
        assert_eq!(after_undo["nodes"].as_array().expect("nodes").len(), 2);

        // Re-apply v2 then rollback to checkpoint v1.
        session.eval(EvalRequest {
            code: String::from(CLEAN_SRC_V2),
            ..EvalRequest::default()
        });
        session
            .tx(TxAction::Rollback, Some(String::from("v1")))
            .expect("rollback");
        let after_rb = session
            .inspect(InspectRequest::default())
            .expect("after rollback");
        assert_eq!(after_rb["theme"], "clean-light");

        session.tx(TxAction::Reset, None).expect("reset");
        assert!(session.inspect(InspectRequest::default()).is_err());
    }

    #[test]
    fn non_strict_overconstrained_still_exits_3_and_lint_false_bypasses_soft_errors() {
        let mut session = SceneSession::with_fonts(test_fonts());
        let oc = session.eval(EvalRequest {
            code: String::from(OVERCONSTRAINED_SRC),
            strict: false,
            ..EvalRequest::default()
        });
        assert_eq!(oc.exit_code, ExitCode::StrictLintFailure);

        let overflow_src = "pack(\"figure\")\na = box(\"Very Long Overflow Label Text\", w=20)\n";
        let strict_fail = session.eval(EvalRequest {
            code: String::from(overflow_src),
            strict: true,
            lint: true,
            ..EvalRequest::default()
        });
        assert_eq!(strict_fail.exit_code, ExitCode::StrictLintFailure);

        let non_strict_ok = session.eval(EvalRequest {
            code: String::from(overflow_src),
            strict: false,
            lint: true,
            ..EvalRequest::default()
        });
        assert_eq!(non_strict_ok.exit_code, ExitCode::Success);
        assert_eq!(non_strict_ok.json["ok"], false);

        let no_lint_ok = session.eval(EvalRequest {
            code: String::from(overflow_src),
            strict: true,
            lint: false,
            ..EvalRequest::default()
        });
        assert_eq!(no_lint_ok.exit_code, ExitCode::Success);
        assert_eq!(no_lint_ok.json["ok"], true);
    }

    #[test]
    fn memory_exports_work_without_filesystem() {
        let mut session = SceneSession::with_fonts(test_fonts());
        session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            ..EvalRequest::default()
        });
        let svg = session.export_svg_memory().expect("svg memory");
        assert!(svg.contains("<svg"));
        let png = session.export_png_memory(320).expect("png memory");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let bad = session.export_png_memory(0).expect_err("size=0 rejected");
        assert_eq!(bad.exit_code, ExitCode::CliIoError);
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn non_native_rejects_filesystem_export_with_exit_2() {
        let mut session = SceneSession::with_fonts(test_fonts());
        let out = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![String::from("out.svg")],
            ..EvalRequest::default()
        });
        assert_eq!(out.exit_code, ExitCode::CliIoError);
    }

    #[cfg(feature = "native")]
    #[test]
    fn preflight_rejects_invalid_outputs_with_exit_2_and_zero_files() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sculta-2d-session-test-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let mut session = SceneSession::with_fonts(test_fonts());

        // Bad extension
        let bad_ext = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![dir.join("out.pdf").to_string_lossy().into_owned()],
            ..EvalRequest::default()
        });
        assert_eq!(bad_ext.exit_code, ExitCode::CliIoError);

        // size=0 for PNG
        let bad_size = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![dir.join("out.png").to_string_lossy().into_owned()],
            size: 0,
            ..EvalRequest::default()
        });
        assert_eq!(bad_size.exit_code, ExitCode::CliIoError);

        // Missing parent directory
        let missing_dir = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![
                dir.join("no-such-dir")
                    .join("out.svg")
                    .to_string_lossy()
                    .into_owned(),
            ],
            ..EvalRequest::default()
        });
        assert_eq!(missing_dir.exit_code, ExitCode::CliIoError);

        // Duplicate output path (even with mixed valid first entry)
        let dup_path = dir.join("dup.svg").to_string_lossy().into_owned();
        let dup = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![dup_path.clone(), dup_path],
            ..EvalRequest::default()
        });
        assert_eq!(dup.exit_code, ExitCode::CliIoError);

        // Verify zero files created in temp dir.
        let entries: Vec<_> = std::fs::read_dir(&dir).expect("read_dir").collect();
        assert!(
            entries.is_empty(),
            "expected zero partial files, got {entries:?}"
        );

        // Valid export writes artifact + sidecar cleanly.
        let ok = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![dir.join("ok.svg").to_string_lossy().into_owned()],
            ..EvalRequest::default()
        });
        assert_eq!(ok.exit_code, ExitCode::Success);
        assert!(dir.join("ok.svg").is_file());
        assert!(dir.join("ok.svg.sculta-meta.json").is_file());

        // export_current works with png and returns inline bytes.
        let exp = session
            .export_current(ExportRequest {
                paths: vec![dir.join("ok.png").to_string_lossy().into_owned()],
                size: 320,
                emit_meta: true,
            })
            .expect("export_current png");
        assert_eq!(exp.inline_pngs.len(), 1);
        assert!(dir.join("ok.png").is_file());
        assert!(dir.join("ok.png.sculta-meta.json").is_file());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
