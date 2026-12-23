//! Stateful copy-on-write [`TxStack`] session for `Sculta-2D`.
//!
//! Core compilation, inspection, transaction control, and in-memory export work on
//! `wasm32-unknown-unknown` with `--no-default-features`. Filesystem writes are gated
//! behind `#[cfg(feature = "native")]`.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "native")]
use std::io::Write;
#[cfg(feature = "native")]
use std::path::{Path, PathBuf};
#[cfg(feature = "native")]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(not(feature = "native"))]
use sculta_core::host::FixedClock;
#[cfg(feature = "native")]
use sculta_core::host::SystemClock;
use sculta_core::host::{AssetStore, Clock, MemoryAssetStore};
use sculta_core::lint::{Diagnostic, LintReport};
use sculta_core::mcp::ExitCode;
use sculta_core::meta::sha256_hex;
#[cfg(feature = "native")]
use sculta_core::meta::sidecar_path_for;
use sculta_core::proof::DEFAULT_PROOF_SIZE_PX;
use sculta_core::tx::{TxAction, TxError, TxStack, TxStatus};
use sculta_scene2d::{FontRegistry, SceneGraphic, render_dxf, render_png_proof, render_svg};
#[cfg(feature = "native")]
use sculta_scene2d::{Scene2D, build_sculta_meta};
use serde_json::{Value, json};

use crate::TOOL_NAME;
use crate::compile::{CompileConfig, CompileOutput, compile_source_with_assets};
use crate::topics;

/// Maximum permitted longest-edge PNG proof dimension in pixels.
pub const MAX_PROOF_SIZE_PX: u32 = 16_384;

const MAX_INSPECT_GRAPHICS: usize = 64;

/// Copy-on-write session state managed inside [`TxStack`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneState {
    /// Active `Sculta-Pipe` 2D source code.
    pub source: String,
    /// Whether an `eval` has committed a scene (distinguishes an empty program from reset state).
    pub active: bool,
    /// Strictness policy of the `eval` that produced this snapshot.
    pub strict: bool,
}

impl Default for SceneState {
    fn default() -> Self {
        Self {
            source: String::new(),
            active: false,
            strict: true,
        }
    }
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
    Dxf,
}

#[cfg(feature = "native")]
impl ExportFormat {
    fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?;
        if ext.eq_ignore_ascii_case("svg") {
            Some(Self::Svg)
        } else if ext.eq_ignore_ascii_case("png") {
            Some(Self::Png)
        } else if ext.eq_ignore_ascii_case("dxf") {
            Some(Self::Dxf)
        } else {
            None
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Svg => "svg",
            Self::Png => "png",
            Self::Dxf => "dxf",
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

/// Stateful `Sculta-2D` session holding CoW source history, fonts, clock, sandboxed assets, and compile cache.
pub struct SceneSession {
    tx: TxStack<SceneState>,
    fonts: FontRegistry,
    clock: Box<dyn Clock>,
    assets: Box<dyn AssetStore>,
    cache: Option<(String, CompileOutput)>,
}

#[cfg(feature = "bundled-fonts")]
impl Default for SceneSession {
    fn default() -> Self {
        Self::new()
    }
}

fn default_clock() -> Box<dyn Clock> {
    #[cfg(feature = "native")]
    {
        Box::new(SystemClock::new())
    }
    #[cfg(not(feature = "native"))]
    {
        Box::new(FixedClock::new("1970-01-01"))
    }
}

impl SceneSession {
    /// Creates a new session using the bundled OFL font subset and empty in-memory asset store.
    #[cfg(feature = "bundled-fonts")]
    #[must_use]
    pub fn new() -> Self {
        Self::with_fonts(FontRegistry::bundled())
    }

    /// Creates a new session using the bundled OFL font subset and a sandboxed [`AssetStore`].
    #[cfg(feature = "bundled-fonts")]
    #[must_use]
    pub fn with_assets(assets: Box<dyn AssetStore>) -> Self {
        Self::with_fonts_and_assets(FontRegistry::bundled(), assets)
    }

    /// Creates a new session with caller-supplied fonts, platform default clock, and empty asset store.
    #[must_use]
    pub fn with_fonts(fonts: FontRegistry) -> Self {
        Self::with_fonts_clock_and_assets(fonts, default_clock(), Box::new(MemoryAssetStore::new()))
    }

    /// Creates a new session with caller-supplied fonts and a sandboxed [`AssetStore`].
    #[must_use]
    pub fn with_fonts_and_assets(fonts: FontRegistry, assets: Box<dyn AssetStore>) -> Self {
        Self::with_fonts_clock_and_assets(fonts, default_clock(), assets)
    }

    /// Creates a new session with explicit fonts and clock (empty in-memory asset store).
    #[must_use]
    pub fn with_fonts_and_clock(fonts: FontRegistry, clock: Box<dyn Clock>) -> Self {
        Self::with_fonts_clock_and_assets(fonts, clock, Box::new(MemoryAssetStore::new()))
    }

    /// Creates a new session with explicit fonts, clock, and sandboxed [`AssetStore`].
    #[must_use]
    pub fn with_fonts_clock_and_assets(
        fonts: FontRegistry,
        clock: Box<dyn Clock>,
        assets: Box<dyn AssetStore>,
    ) -> Self {
        Self {
            tx: TxStack::new(SceneState::default()),
            fonts,
            clock,
            assets,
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
        let compiled = compile_source_with_assets(
            &req.code,
            &self.fonts,
            self.assets.as_ref(),
            CompileConfig {
                strict: req.strict,
                elapsed_ms: None,
            },
        );
        let elapsed_ms = match (t0, self.clock.elapsed_ms()) {
            (Some(start), Some(end)) => Some(end.saturating_sub(start)),
            _ => None,
        };

        let output = match compiled {
            Ok(mut out) => {
                out.report.summary.elapsed_ms = elapsed_ms;
                out
            }
            Err(err) => {
                let err_msg = err.to_string();
                let mut mutated = false;
                let _: Result<(), ()> = self.tx.apply(req.strict, |state| {
                    state.source = req.code.clone();
                    state.active = true;
                    state.strict = req.strict;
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
                state.active = true;
                state.strict = req.strict;
                retained = !req.strict;
                Err(())
            });
            if retained {
                if output.diagram.imported_assets.is_empty() {
                    self.cache = Some((req.code, output.clone()));
                } else {
                    self.cache = None;
                }
            }
            return EvalOutcome {
                exit_code: ExitCode::StrictLintFailure,
                json: strict_failure_report_json(&output.report),
                inline_pngs: Vec::new(),
            };
        }

        if req.lint && req.strict && !output.report.ok {
            let _: Result<(), ()> = self.tx.apply(true, |state| {
                state.source = req.code.clone();
                state.active = true;
                state.strict = req.strict;
                Err(())
            });
            return EvalOutcome {
                exit_code: ExitCode::StrictLintFailure,
                json: strict_failure_report_json(&output.report),
                inline_pngs: Vec::new(),
            };
        }

        let Some(scene) = output.scene.as_ref() else {
            return EvalOutcome {
                exit_code: ExitCode::StrictLintFailure,
                json: strict_failure_report_json(&output.report),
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
                        state.active = true;
                        state.strict = req.strict;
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
                // Exit 2 (filesystem I/O failure) must never transition state,
                // revision, history, or cache regardless of `req.strict`.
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
            state.active = true;
            state.strict = req.strict;
            Ok(())
        });

        let mut payload = if req.lint {
            output.report.to_compact_json()
        } else {
            let mut clean = LintReport::clean(TOOL_NAME);
            clean.summary.elapsed_ms = elapsed_ms;
            clean.to_compact_json()
        };

        // Compact clean reports omit timing. Keep any measured duration without
        // adding the verbose diagnostic arrays to a successful response.
        if let Some(ms) = elapsed_ms {
            payload["summary"]["elapsed_ms"] = json!(ms);
        }
        // External imports must be revalidated on the next inspect.
        if output.diagram.imported_assets.is_empty() {
            self.cache = Some((code_for_cache, output));
        } else {
            self.cache = None;
        }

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

        let mut graphics = Vec::new();
        if let Some(scene) = &output.scene {
            payload["unit_scale"] = json!(scene.world_scale());
            payload["world_origin"] = json!(scene.world_origin);
            let mut hatches = BTreeMap::<&str, (usize, Option<[f64; 4]>)>::new();
            let mut omitted = 0usize;
            // CAD and plan already emit graphics in stable ID order.
            for graphic in scene
                .graphics
                .iter()
                .filter(|g| target.is_none_or(|id| g.id() == id))
            {
                // hatch() allows custom layers, so use the producer's generated line ID.
                let hatch = target.is_none()
                    && matches!(graphic, SceneGraphic::Line { id, .. } if id.starts_with("g_hatch_"));
                if target.is_none() && !hatch && graphics.len() >= MAX_INSPECT_GRAPHICS {
                    omitted += 1;
                    continue;
                }
                let bbox =
                    sculta_scene2d::measure_graphic_ink_bounds(graphic, units, Some(&self.fonts))
                        .map(|r| [r.x0, r.y0, r.x1, r.y1]);
                if hatch {
                    let (count, bounds) = hatches.entry(graphic.layer()).or_default();
                    *count += 1;
                    if let Some([x0, y0, x1, y1]) = bbox {
                        let b = bounds.get_or_insert([x0, y0, x1, y1]);
                        *b = [b[0].min(x0), b[1].min(y0), b[2].max(x1), b[3].max(y1)];
                    }
                    continue;
                }
                graphics.push(json!({
                    "id": graphic.id(),
                    "layer": graphic.layer(),
                    "bbox": bbox,
                }));
            }
            for (layer, (count, bbox)) in hatches {
                graphics.push(json!({
                    "kind": "hatch_group", "layer": layer, "count": count, "bbox": bbox,
                }));
            }
            if omitted > 0 {
                payload["graphics_omitted"] = json!(omitted);
            }
        }
        payload["graphics"] = Value::Array(graphics);

        if req.lint {
            let known_ids: BTreeSet<&str> = output
                .diagram
                .nodes
                .iter()
                .map(|n| n.id.as_str())
                .chain(output.diagram.edges.iter().map(|e| e.id.as_str()))
                .chain(output.scene.iter().flat_map(|scene| {
                    scene
                        .nodes
                        .iter()
                        .map(|n| n.id.as_str())
                        .chain(scene.edges.iter().map(|e| e.id.as_str()))
                        .chain(scene.labels.iter().map(|l| l.id.as_str()))
                        .chain(scene.graphics.iter().map(|g| g.id()))
                }))
                .collect();
            let lint_val = filtered_lint_json(&output.report, target, &known_ids);
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(String::from("lint"), lint_val);
            }
        }

        Ok(payload)
    }

    /// Exports the active clean scene to requested `.svg`/`.png` paths (strict parity).
    pub fn export_current(&mut self, req: ExportRequest) -> Result<ExportOutcome, ExportError> {
        if !self.tx.state().active {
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
                json: strict_failure_report_json(&output.report),
            });
        }

        let Some(scene) = output.scene.as_ref() else {
            return Err(ExportError {
                exit_code: ExitCode::StrictLintFailure,
                json: strict_failure_report_json(&output.report),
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
                json: strict_failure_report_json(&output.report),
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
                json: strict_failure_report_json(&output.report),
            });
        };
        let (png, _, _) =
            render_png_proof(scene, &self.fonts, size).map_err(|err| ExportError {
                exit_code: ExitCode::EvalError,
                json: error_envelope(err.to_string(), self.tx.revision()),
            })?;
        Ok(png)
    }

    /// Exports the active clean scene to an in-memory R2010 (`AC1024`) ASCII DXF string (WASM-friendly).
    pub fn export_dxf_memory(&mut self) -> Result<String, ExportError> {
        let output = self.require_clean_scene()?;
        let Some(scene) = output.scene.as_ref() else {
            return Err(ExportError {
                exit_code: ExitCode::StrictLintFailure,
                json: strict_failure_report_json(&output.report),
            });
        };
        render_dxf(scene).map_err(|err| ExportError {
            exit_code: ExitCode::EvalError,
            json: error_envelope(err.to_string(), self.tx.revision()),
        })
    }

    fn require_clean_scene(&mut self) -> Result<CompileOutput, ExportError> {
        if !self.tx.state().active {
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
                json: strict_failure_report_json(&output.report),
            });
        }
        Ok(output)
    }

    fn ensure_compiled(&mut self) -> Result<CompileOutput, String> {
        if !self.tx.state().active {
            return Err(String::from(
                "no active scene; call eval first or pass topic=...",
            ));
        }
        let active = self.tx.state().source.clone();
        if let Some((cached_src, cached_out)) = &self.cache
            && cached_src == &active
            && cached_out.diagram.imported_assets.is_empty()
        {
            return Ok(cached_out.clone());
        }
        let output = compile_source_with_assets(
            &active,
            &self.fonts,
            self.assets.as_ref(),
            CompileConfig {
                strict: self.tx.state().strict,
                elapsed_ms: None,
            },
        )
        .map_err(|e| e.to_string())?;
        if output.diagram.imported_assets.is_empty() {
            self.cache = Some((active, output.clone()));
        } else {
            self.cache = None;
        }
        Ok(output)
    }
}

fn strict_failure_report_json(report: &LintReport) -> Value {
    let mut strict_report = report.clone();
    strict_report.strict_failed = !strict_report.ok;
    strict_report.to_compact_json()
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

fn diag_matches_target(diag: &Diagnostic, target: &str, known_ids: &BTreeSet<&str>) -> bool {
    let Some(raw) = diag.target.as_deref() else {
        return false;
    };
    if raw == target {
        return true;
    }
    if known_ids.contains(raw) {
        return false;
    }
    let segment_matches = |seg: &str| {
        seg == target
            || (!known_ids.contains(seg)
                && seg
                    .strip_prefix(target)
                    .is_some_and(|rest| rest.starts_with('.')))
    };
    if raw.contains(" <-> ") {
        raw.split(" <-> ").any(segment_matches)
    } else if raw.contains(" -> ") {
        raw.split(" -> ").any(segment_matches)
    } else {
        segment_matches(raw)
    }
}

fn filtered_lint_json(
    report: &LintReport,
    target: Option<&str>,
    known_ids: &BTreeSet<&str>,
) -> Value {
    let Some(t) = target else {
        return report.to_compact_json();
    };
    let errors: Vec<Diagnostic> = report
        .errors
        .iter()
        .filter(|d| diag_matches_target(d, t, known_ids))
        .cloned()
        .collect();
    let warnings: Vec<Diagnostic> = report
        .warnings
        .iter()
        .filter(|d| diag_matches_target(d, t, known_ids))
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
    let key = if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        let base = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(canon_parent) = std::fs::canonicalize(base) {
            canon_parent.join(name).to_string_lossy().into_owned()
        } else {
            path.to_string_lossy().into_owned()
        }
    } else {
        path.to_string_lossy().into_owned()
    };
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        key.to_lowercase()
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        key
    }
}

#[cfg(all(feature = "native", target_os = "macos"))]
mod macos_fs {
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::io;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    const AT_FDCWD: c_int = -2;
    const AT_EACCESS: c_int = 0x0010;
    const AT_SYMLINK_NOFOLLOW: c_int = 0x0020;
    const DARWIN_WRITE_OK: c_int = 1 << 10;
    const DARWIN_DELETE_OK: c_int = 1 << 12;
    const DARWIN_RMFILE_OK: c_int = 1 << 14;
    const ACL_TYPE_EXTENDED: c_int = 0x0000_0100;
    const ACL_FIRST_ENTRY: c_int = 0;
    const ACL_NEXT_ENTRY: c_int = -1;
    const ACL_ENTRY_FILE_INHERIT: c_int = 1 << 5;
    const ENOTSUP: i32 = 45;
    const EOPNOTSUPP: i32 = 102;

    unsafe extern "C" {
        fn faccessat(dirfd: c_int, pathname: *const c_char, mode: c_int, flags: c_int) -> c_int;
        fn acl_get_file(path_p: *const c_char, acl_type: c_int) -> *mut c_void;
        fn acl_get_link_np(path_p: *const c_char, acl_type: c_int) -> *mut c_void;
        fn acl_set_link_np(path_p: *const c_char, acl_type: c_int, acl: *mut c_void) -> c_int;
        fn acl_init(count: c_int) -> *mut c_void;
        fn acl_get_entry(acl: *mut c_void, entry_id: c_int, entry_p: *mut *mut c_void) -> c_int;
        fn acl_get_flagset_np(obj_p: *mut c_void, flagset_p: *mut *mut c_void) -> c_int;
        fn acl_get_flag_np(flagset_d: *mut c_void, flag: c_int) -> c_int;
        fn acl_free(obj_p: *mut c_void) -> c_int;
    }

    fn path_cstring(path: &Path) -> Result<CString, io::Error> {
        CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"))
    }

    /// Rejects parent directories carrying any `ACL_ENTRY_FILE_INHERIT` extended ACL entry.
    ///
    /// This fail-closed check is intentional: newly created sibling staging files would inherit
    /// directory ACL entries at creation time, which can leave unremovable staging residue
    /// (inherited `deny delete`) or expose private replacement contents before permissions and
    /// target ACLs are copied (inherited `allow read`).
    fn parent_has_file_inherit_acl(c_path: &CString) -> Result<bool, io::Error> {
        // SAFETY: `c_path` is a valid NUL-terminated path; returned handle is owned by us if non-null.
        let acl = unsafe { acl_get_file(c_path.as_ptr(), ACL_TYPE_EXTENDED) };
        if acl.is_null() {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::NotFound
                || matches!(err.raw_os_error(), Some(ENOTSUP | EOPNOTSUPP))
            {
                return Ok(false);
            }
            return Err(err);
        }

        let mut result = Ok(false);
        let mut entry_id = ACL_FIRST_ENTRY;
        loop {
            let mut entry: *mut c_void = std::ptr::null_mut();
            // SAFETY: `acl` is a live handle returned by `acl_get_file` and `entry` points to valid stack storage.
            let rc = unsafe { acl_get_entry(acl, entry_id, &mut entry) };
            if rc != 0 {
                break;
            }
            entry_id = ACL_NEXT_ENTRY;

            let mut flagset: *mut c_void = std::ptr::null_mut();
            // SAFETY: `entry` was populated by `acl_get_entry` for live `acl`, and `flagset` is valid stack storage.
            let fs_rc = unsafe { acl_get_flagset_np(entry, &mut flagset) };
            if fs_rc != 0 {
                result = Err(io::Error::last_os_error());
                break;
            }

            // SAFETY: `flagset` was populated by `acl_get_flagset_np` for live `entry`.
            let flag = unsafe { acl_get_flag_np(flagset, ACL_ENTRY_FILE_INHERIT) };
            if flag < 0 {
                result = Err(io::Error::last_os_error());
                break;
            }
            if flag == 1 {
                result = Ok(true);
                break;
            }
        }

        // SAFETY: `acl` was returned non-null by `acl_get_file` and is freed exactly once here.
        let _ = unsafe { acl_free(acl) };
        result
    }

    fn clear_extended_acl(dst_c: &CString) -> Result<(), io::Error> {
        // SAFETY: `acl_init(0)` allocates an empty ACL handle owned by us when non-null.
        let empty = unsafe { acl_init(0) };
        if empty.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `dst_c` is a valid NUL-terminated path and `empty` is a live handle from `acl_init`.
        let rc = unsafe { acl_set_link_np(dst_c.as_ptr(), ACL_TYPE_EXTENDED, empty) };
        let set_err = (rc != 0).then(io::Error::last_os_error);
        // SAFETY: `empty` was returned non-null by `acl_init` and is freed exactly once here.
        let _ = unsafe { acl_free(empty) };
        if let Some(err) = set_err
            && !matches!(err.raw_os_error(), Some(ENOTSUP | EOPNOTSUPP))
        {
            return Err(err);
        }
        Ok(())
    }

    pub(super) fn check_parent_stageable(parent: &Path) -> Result<(), String> {
        let c_path = path_cstring(parent).map_err(|e| {
            format!(
                "parent directory `{}` does not allow staging and cleanup: {e}",
                parent.display()
            )
        })?;
        // SAFETY: `c_path` is a valid NUL-terminated path passed to `faccessat` for reading only.
        let rc = unsafe {
            faccessat(
                AT_FDCWD,
                c_path.as_ptr(),
                DARWIN_WRITE_OK | DARWIN_RMFILE_OK,
                AT_EACCESS,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            return Err(format!(
                "parent directory `{}` does not allow staging and cleanup: {err}",
                parent.display()
            ));
        }
        match parent_has_file_inherit_acl(&c_path) {
            Ok(true) => Err(format!(
                "parent directory `{}` has file-inheritable ACL entries that prevent safe private staging and cleanup; export to a directory without file_inherit ACLs (inspect with 'ls -led')",
                parent.display()
            )),
            Ok(false) => Ok(()),
            Err(err) => Err(format!(
                "cannot inspect ACL on parent directory `{}`: {err}",
                parent.display()
            )),
        }
    }

    pub(super) fn check_existing_target_replaceable(
        path: &Path,
        label: &str,
    ) -> Result<(), String> {
        let c_path = path_cstring(path).map_err(|e| {
            format!(
                "{label} `{}` cannot be replaced or deleted: {e}",
                path.display()
            )
        })?;
        // SAFETY: `c_path` is a valid NUL-terminated path passed to `faccessat` with AT_SYMLINK_NOFOLLOW.
        let rc = unsafe {
            faccessat(
                AT_FDCWD,
                c_path.as_ptr(),
                DARWIN_WRITE_OK | DARWIN_DELETE_OK,
                AT_EACCESS | AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            return Err(format!(
                "{label} `{}` cannot be replaced or deleted: {err}",
                path.display()
            ));
        }
        Ok(())
    }

    pub(super) fn copy_extended_acl(src: &Path, dst: &Path) -> Result<(), io::Error> {
        let src_c = path_cstring(src)?;
        let dst_c = path_cstring(dst)?;
        // SAFETY: `src_c` is a valid NUL-terminated path; returned handle is owned by us if non-null.
        let acl = unsafe { acl_get_link_np(src_c.as_ptr(), ACL_TYPE_EXTENDED) };
        if acl.is_null() {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::NotFound {
                return clear_extended_acl(&dst_c);
            }
            if matches!(err.raw_os_error(), Some(ENOTSUP | EOPNOTSUPP)) {
                return Ok(());
            }
            return Err(err);
        }
        // SAFETY: `dst_c` is a valid NUL-terminated path and `acl` is a live handle from `acl_get_link_np`.
        let rc = unsafe { acl_set_link_np(dst_c.as_ptr(), ACL_TYPE_EXTENDED, acl) };
        let set_err = (rc != 0).then(io::Error::last_os_error);
        // SAFETY: `acl` was returned non-null by `acl_get_link_np` and is freed exactly once here.
        let _ = unsafe { acl_free(acl) };
        if let Some(err) = set_err {
            return Err(err);
        }
        Ok(())
    }
}

#[cfg(all(feature = "native", not(target_os = "macos")))]
mod macos_fs {
    use std::io;
    use std::path::Path;

    pub(super) fn check_parent_stageable(_parent: &Path) -> Result<(), String> {
        Ok(())
    }

    pub(super) fn check_existing_target_replaceable(
        _path: &Path,
        _label: &str,
    ) -> Result<(), String> {
        Ok(())
    }

    pub(super) fn copy_extended_acl(_src: &Path, _dst: &Path) -> Result<(), io::Error> {
        Ok(())
    }
}

#[cfg(feature = "native")]
fn parent_dir_for(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

#[cfg(feature = "native")]
fn check_target_path(
    path: &Path,
    label: &str,
    seen_inodes: Option<&mut BTreeSet<(u64, u64)>>,
) -> Result<(), String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "{label} `{}` must not be a symlink",
                    path.display()
                ));
            }
            if meta.file_type().is_dir() {
                return Err(format!("{label} `{}` is a directory", path.display()));
            }
            if !meta.file_type().is_file() {
                return Err(format!(
                    "{label} `{}` is not a regular file",
                    path.display()
                ));
            }
            if meta.permissions().readonly() {
                return Err(format!("{label} `{}` is read-only", path.display()));
            }
            macos_fs::check_existing_target_replaceable(path, label)?;
            #[cfg(unix)]
            if let Some(inodes) = seen_inodes {
                use std::os::unix::fs::MetadataExt;
                if !inodes.insert((meta.dev(), meta.ino())) {
                    return Err(format!(
                        "{label} `{}` aliases another output or sidecar",
                        path.display()
                    ));
                }
            }
            #[cfg(not(unix))]
            let _ = seen_inodes;
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("cannot inspect {label} `{}`: {e}", path.display())),
    }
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
        let mut seen_inodes = BTreeSet::new();
        let mut needs_png = false;

        for raw in raw_paths {
            if raw.trim().is_empty() {
                return Err(String::from("output path must not be empty"));
            }
            let path = Path::new(raw);
            let Some(format) = ExportFormat::from_path(path) else {
                return Err(format!(
                    "unsupported output extension for `{raw}`; expected .svg, .png, or .dxf"
                ));
            };
            if format == ExportFormat::Png {
                needs_png = true;
            }
            check_target_path(path, "output path", Some(&mut seen_inodes))?;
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
            macos_fs::check_parent_stageable(parent_dir_for(path))?;

            let out_key = dedup_key(path);
            if !seen_outputs.insert(out_key) {
                return Err(format!("duplicate output path `{raw}`"));
            }

            let sidecar_path = if emit_meta {
                let sc = sidecar_path_for(path);
                check_target_path(&sc, "sidecar path", Some(&mut seen_inodes))?;
                let sc_key = dedup_key(&sc);
                if seen_outputs.contains(&sc_key) || !seen_sidecars.insert(sc_key) {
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
    let mut cached_dxf: Option<String> = None;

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
            ExportFormat::Dxf => {
                let dxf = match &cached_dxf {
                    Some(existing) => existing.as_bytes().to_vec(),
                    None => {
                        let rendered = render_dxf(scene).map_err(|e| e.to_string())?;
                        let out_bytes = rendered.as_bytes().to_vec();
                        cached_dxf = Some(rendered);
                        out_bytes
                    }
                };
                (dxf, None, None)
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
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "native")]
struct FileWriteEntry<'a> {
    dest: PathBuf,
    label: String,
    bytes: &'a [u8],
}

#[cfg(feature = "native")]
struct StagedEntry {
    dest: PathBuf,
    label: String,
    temp: PathBuf,
}

#[cfg(feature = "native")]
enum BackupKind {
    HardLink(PathBuf),
    Renamed(PathBuf),
}

#[cfg(feature = "native")]
struct PublishedEntry {
    dest: PathBuf,
    backup: Option<BackupKind>,
}

#[cfg(feature = "native")]
fn sibling_path_candidate(dest: &Path, tag: &str) -> Result<PathBuf, std::io::Error> {
    let parent = parent_dir_for(dest);
    if dest.file_name().and_then(|n| n.to_str()).is_none() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "invalid file name",
        ));
    }
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    Ok(parent.join(format!(".sculta-{tag}-{}-{seq}.tmp", std::process::id())))
}

#[cfg(feature = "native")]
fn create_unique_sibling_temp(
    dest: &Path,
    tag: &str,
) -> Result<(PathBuf, std::fs::File), std::io::Error> {
    for _ in 0..64 {
        let candidate = sibling_path_candidate(dest, tag)?;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // Intentionally fail-closed private mode (`0o600`): fresh staging files must not
            // open an exposure window before atomic publication or before Phase 2 copies the
            // mode/ACL of an existing target file on replacement.
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not allocate unique staging file name",
    ))
}

#[cfg(feature = "native")]
fn remove_file_checked(path: &Path, role: &str, errs: &mut Vec<String>) {
    if let Err(err) = std::fs::remove_file(path)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        errs.push(format!(
            "failed to remove {role} `{}`: {err}",
            path.display()
        ));
    }
}

#[cfg(feature = "native")]
fn append_cleanup_errors(primary: String, cleanup_errors: &[String]) -> String {
    if cleanup_errors.is_empty() {
        primary
    } else {
        format!("{primary}; cleanup errors: {}", cleanup_errors.join("; "))
    }
}

#[cfg(feature = "native")]
fn backup_existing_file(dest: &Path) -> Result<Option<BackupKind>, std::io::Error> {
    for _ in 0..64 {
        let bak = sibling_path_candidate(dest, "bak")?;
        match std::fs::hard_link(dest, &bak) {
            Ok(()) => return Ok(Some(BackupKind::HardLink(bak))),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => match std::fs::symlink_metadata(&bak) {
                Ok(_) => continue,
                Err(meta_err) if meta_err.kind() == std::io::ErrorKind::NotFound => {
                    std::fs::rename(dest, &bak)?;
                    return Ok(Some(BackupKind::Renamed(bak)));
                }
                Err(meta_err) => return Err(meta_err),
            },
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not allocate unique backup file name",
    ))
}

#[cfg(feature = "native")]
fn rollback_publication(
    staged: &[StagedEntry],
    current_idx: usize,
    current_backup: Option<BackupKind>,
    published: Vec<PublishedEntry>,
) -> Vec<String> {
    let mut errs = Vec::new();
    for item in &staged[current_idx..] {
        remove_file_checked(&item.temp, "staging file", &mut errs);
    }
    match current_backup {
        Some(BackupKind::HardLink(bak)) => {
            remove_file_checked(&bak, "backup file", &mut errs);
        }
        Some(BackupKind::Renamed(bak)) => {
            if let Err(err) = std::fs::rename(&bak, &staged[current_idx].dest) {
                errs.push(format!(
                    "failed to restore `{}` from `{}`: {err}",
                    staged[current_idx].dest.display(),
                    bak.display()
                ));
            }
        }
        None => {}
    }
    for entry in published.into_iter().rev() {
        match entry.backup {
            Some(BackupKind::HardLink(bak) | BackupKind::Renamed(bak)) => {
                if let Err(err) = std::fs::rename(&bak, &entry.dest) {
                    errs.push(format!(
                        "failed to restore `{}` from `{}`: {err}",
                        entry.dest.display(),
                        bak.display()
                    ));
                }
            }
            None => {
                remove_file_checked(&entry.dest, "published file", &mut errs);
            }
        }
    }
    errs
}

#[cfg(feature = "native")]
fn write_files_atomically(
    entries: &[FileWriteEntry<'_>],
    fail_on_publish_idx: Option<usize>,
) -> Result<(), String> {
    #[cfg(not(test))]
    let _ = fail_on_publish_idx;
    let mut staged: Vec<StagedEntry> = Vec::with_capacity(entries.len());
    let mut seen_inodes = BTreeSet::new();

    // Phase 1: stage every artifact and sidecar to a unique restrictive sibling temp file.
    for entry in entries {
        if let Err(msg) = macos_fs::check_parent_stageable(parent_dir_for(&entry.dest)) {
            let mut cleanup_errs = Vec::new();
            for prev in &staged {
                remove_file_checked(&prev.temp, "staging file", &mut cleanup_errs);
            }
            return Err(append_cleanup_errors(msg, &cleanup_errs));
        }
        if let Err(msg) = check_target_path(&entry.dest, "output path", Some(&mut seen_inodes)) {
            let mut cleanup_errs = Vec::new();
            for prev in &staged {
                remove_file_checked(&prev.temp, "staging file", &mut cleanup_errs);
            }
            return Err(append_cleanup_errors(msg, &cleanup_errs));
        }

        let (temp_path, mut file) = match create_unique_sibling_temp(&entry.dest, "stage") {
            Ok(pair) => pair,
            Err(err) => {
                let mut cleanup_errs = Vec::new();
                for prev in &staged {
                    remove_file_checked(&prev.temp, "staging file", &mut cleanup_errs);
                }
                return Err(append_cleanup_errors(
                    format!("failed to write `{}`: {err}", entry.label),
                    &cleanup_errs,
                ));
            }
        };

        let write_res = file.write_all(entry.bytes).and_then(|()| file.flush());
        drop(file);
        if let Err(err) = write_res {
            let mut cleanup_errs = Vec::new();
            remove_file_checked(&temp_path, "staging file", &mut cleanup_errs);
            for prev in &staged {
                remove_file_checked(&prev.temp, "staging file", &mut cleanup_errs);
            }
            return Err(append_cleanup_errors(
                format!("failed to write `{}`: {err}", entry.label),
                &cleanup_errs,
            ));
        }

        staged.push(StagedEntry {
            dest: entry.dest.clone(),
            label: entry.label.clone(),
            temp: temp_path,
        });
    }

    // Phase 2: preserve modes/ACLs, detect fresh Unicode aliases, back up, and rename.
    let mut published: Vec<PublishedEntry> = Vec::with_capacity(staged.len());
    #[cfg(unix)]
    let mut published_inodes: BTreeSet<(u64, u64)> = BTreeSet::new();

    for (idx, item) in staged.iter().enumerate() {
        #[cfg(unix)]
        let temp_inode = {
            use std::os::unix::fs::MetadataExt;
            match std::fs::symlink_metadata(&item.temp) {
                Ok(meta) => (meta.dev(), meta.ino()),
                Err(err) => {
                    let cleanup_errs = rollback_publication(&staged, idx, None, published);
                    return Err(append_cleanup_errors(
                        format!("cannot inspect staging file for `{}`: {err}", item.label),
                        &cleanup_errs,
                    ));
                }
            }
        };

        let backup = match std::fs::symlink_metadata(&item.dest) {
            Ok(meta) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    if published_inodes.contains(&(meta.dev(), meta.ino())) {
                        let cleanup_errs = rollback_publication(&staged, idx, None, published);
                        return Err(append_cleanup_errors(
                            format!(
                                "output path `{}` aliases another output or sidecar",
                                item.label
                            ),
                            &cleanup_errs,
                        ));
                    }
                }
                if meta.file_type().is_symlink()
                    || !meta.file_type().is_file()
                    || meta.permissions().readonly()
                {
                    let cleanup_errs = rollback_publication(&staged, idx, None, published);
                    return Err(append_cleanup_errors(
                        format!(
                            "output path `{}` changed to an unwritable target before publish",
                            item.label
                        ),
                        &cleanup_errs,
                    ));
                }
                if let Err(msg) =
                    macos_fs::check_existing_target_replaceable(&item.dest, "output path")
                {
                    let cleanup_errs = rollback_publication(&staged, idx, None, published);
                    return Err(append_cleanup_errors(msg, &cleanup_errs));
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let mode = meta.permissions().mode() & 0o777;
                    if let Err(err) =
                        std::fs::set_permissions(&item.temp, std::fs::Permissions::from_mode(mode))
                    {
                        let cleanup_errs = rollback_publication(&staged, idx, None, published);
                        return Err(append_cleanup_errors(
                            format!("failed to preserve permissions for `{}`: {err}", item.label),
                            &cleanup_errs,
                        ));
                    }
                }
                if let Err(err) = macos_fs::copy_extended_acl(&item.dest, &item.temp) {
                    let cleanup_errs = rollback_publication(&staged, idx, None, published);
                    return Err(append_cleanup_errors(
                        format!("failed to preserve ACL for `{}`: {err}", item.label),
                        &cleanup_errs,
                    ));
                }
                match backup_existing_file(&item.dest) {
                    Ok(bak) => bak,
                    Err(err) => {
                        let cleanup_errs = rollback_publication(&staged, idx, None, published);
                        return Err(append_cleanup_errors(
                            format!("failed to back up `{}`: {err}", item.label),
                            &cleanup_errs,
                        ));
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => {
                let cleanup_errs = rollback_publication(&staged, idx, None, published);
                return Err(append_cleanup_errors(
                    format!("cannot inspect `{}`: {err}", item.label),
                    &cleanup_errs,
                ));
            }
        };

        let rename_res = if cfg!(test) && fail_on_publish_idx == Some(idx) {
            Err(std::io::Error::other("injected publish failure"))
        } else {
            std::fs::rename(&item.temp, &item.dest)
        };
        if let Err(err) = rename_res {
            let cleanup_errs = rollback_publication(&staged, idx, backup, published);
            return Err(append_cleanup_errors(
                format!("failed to publish `{}`: {err}", item.label),
                &cleanup_errs,
            ));
        }

        #[cfg(unix)]
        published_inodes.insert(temp_inode);
        published.push(PublishedEntry {
            dest: item.dest.clone(),
            backup,
        });
    }

    let mut cleanup_errs = Vec::new();
    for entry in published {
        if let Some(BackupKind::HardLink(bak) | BackupKind::Renamed(bak)) = entry.backup {
            remove_file_checked(&bak, "backup file", &mut cleanup_errs);
        }
    }
    if !cleanup_errs.is_empty() {
        return Err(format!(
            "published outputs but failed to remove temporary backups: {}",
            cleanup_errs.join("; ")
        ));
    }

    Ok(())
}

#[cfg(feature = "native")]
fn write_prepared_artifacts(prepared: &[PreparedArtifact]) -> Result<WrittenArtifacts, String> {
    let mut entries = Vec::with_capacity(prepared.len() * 2);
    let mut exported = Vec::with_capacity(prepared.len());
    let mut sidecars = Vec::new();
    let mut inline_pngs = Vec::new();

    for item in prepared {
        entries.push(FileWriteEntry {
            dest: PathBuf::from(&item.raw_path),
            label: item.raw_path.clone(),
            bytes: &item.bytes,
        });
        exported.push(item.raw_path.clone());

        if let Some((sc_path_str, sc_bytes)) = &item.sidecar {
            entries.push(FileWriteEntry {
                dest: PathBuf::from(sc_path_str),
                label: sc_path_str.clone(),
                bytes: sc_bytes,
            });
            sidecars.push(sc_path_str.clone());
        }

        if let Some(png) = &item.inline_png {
            inline_pngs.push(png.clone());
        }
    }

    write_files_atomically(&entries, None)?;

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

    #[cfg(feature = "native")]
    #[test]
    fn exit_2_write_failure_preserves_state_even_when_strict_false() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            use std::sync::atomic::{AtomicU64, Ordering};

            static SEQ: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "sculta-2d-exit2-state-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let ro = dir.join("ro");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&ro).expect("mkdir ro");
            std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555))
                .expect("chmod 555 ro");

            let mut session = SceneSession::with_fonts(test_fonts());
            let ok = session.eval(EvalRequest {
                code: String::from(CLEAN_SRC),
                ..EvalRequest::default()
            });
            assert_eq!(ok.exit_code, ExitCode::Success);
            let rev_before = session.revision();

            let fail = session.eval(EvalRequest {
                code: String::from(CLEAN_SRC_V2),
                strict: false,
                out: vec![ro.join("blocked.svg").to_string_lossy().into_owned()],
                ..EvalRequest::default()
            });
            assert_eq!(fail.exit_code, ExitCode::CliIoError);
            assert_eq!(session.revision(), rev_before);
            assert_eq!(session.active_source(), CLEAN_SRC);

            let info = session.inspect(InspectRequest::default()).expect("inspect");
            assert_eq!(info["theme"], "clean-light");
            assert_eq!(info["nodes"].as_array().expect("nodes").len(), 2);

            let _ = std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[cfg(feature = "native")]
    #[test]
    fn failed_export_preserves_preexisting_files_and_rejects_symlinks_and_case_dups() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sculta-2d-atomic-preserve-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let mut session = SceneSession::with_fonts(test_fonts());

        // Pre-existing artifact + sidecar with read-only second target dir.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let ro = dir.join("ro");
            std::fs::create_dir_all(&ro).expect("mkdir ro");
            std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555))
                .expect("chmod 555 ro");

            let a_svg = dir.join("a.svg");
            let a_meta = dir.join("a.svg.sculta-meta.json");
            std::fs::write(&a_svg, b"OLD_SVG").expect("write a.svg");
            std::fs::write(&a_meta, b"OLD_META").expect("write a.meta");

            let fail = session.eval(EvalRequest {
                code: String::from(CLEAN_SRC),
                out: vec![
                    a_svg.to_string_lossy().into_owned(),
                    ro.join("b.svg").to_string_lossy().into_owned(),
                ],
                ..EvalRequest::default()
            });
            assert_eq!(fail.exit_code, ExitCode::CliIoError);
            assert_eq!(std::fs::read(&a_svg).expect("read a.svg"), b"OLD_SVG");
            assert_eq!(std::fs::read(&a_meta).expect("read a.meta"), b"OLD_META");
            assert_eq!(
                std::fs::read_dir(&ro).expect("read ro").count(),
                0,
                "ro dir must remain empty"
            );
            let mut root_names: Vec<_> = std::fs::read_dir(&dir)
                .expect("read dir")
                .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
                .collect();
            root_names.sort();
            assert_eq!(root_names, vec!["a.svg", "a.svg.sculta-meta.json", "ro"]);

            // Pre-existing read-only sidecar rejects before modifying artifact.
            let ro_svg = dir.join("ro_meta.svg");
            let ro_sc = dir.join("ro_meta.svg.sculta-meta.json");
            std::fs::write(&ro_svg, b"KEEP_SVG").expect("write ro_svg");
            std::fs::write(&ro_sc, b"KEEP_META").expect("write ro_sc");
            std::fs::set_permissions(&ro_sc, std::fs::Permissions::from_mode(0o444))
                .expect("chmod 444 sidecar");
            let fail_sc = session.eval(EvalRequest {
                code: String::from(CLEAN_SRC),
                out: vec![ro_svg.to_string_lossy().into_owned()],
                ..EvalRequest::default()
            });
            assert_eq!(fail_sc.exit_code, ExitCode::CliIoError);
            assert_eq!(std::fs::read(&ro_svg).expect("read ro_svg"), b"KEEP_SVG");
            assert_eq!(std::fs::read(&ro_sc).expect("read ro_sc"), b"KEEP_META");
            let _ = std::fs::set_permissions(&ro_sc, std::fs::Permissions::from_mode(0o644));

            // Dangling symlink output after valid first output.
            let bad_link = dir.join("bad_link.svg");
            std::os::unix::fs::symlink(dir.join("missing/target.svg"), &bad_link)
                .expect("symlink dangling");
            let fail_link = session.eval(EvalRequest {
                code: String::from(CLEAN_SRC),
                out: vec![
                    a_svg.to_string_lossy().into_owned(),
                    bad_link.to_string_lossy().into_owned(),
                ],
                ..EvalRequest::default()
            });
            assert_eq!(fail_link.exit_code, ExitCode::CliIoError);
            assert_eq!(std::fs::read(&a_svg).expect("read a.svg"), b"OLD_SVG");
            assert_eq!(std::fs::read(&a_meta).expect("read a.meta"), b"OLD_META");

            // Sidecar symlink aliasing the SVG output.
            let sym_svg = dir.join("sym.svg");
            let sym_meta = dir.join("sym.svg.sculta-meta.json");
            std::fs::write(&sym_svg, b"ORIG_SYM_SVG").expect("write sym.svg");
            std::os::unix::fs::symlink(&sym_svg, &sym_meta).expect("symlink sidecar->svg");
            let fail_alias = session.eval(EvalRequest {
                code: String::from(CLEAN_SRC),
                out: vec![sym_svg.to_string_lossy().into_owned()],
                ..EvalRequest::default()
            });
            assert_eq!(fail_alias.exit_code, ExitCode::CliIoError);
            assert_eq!(
                std::fs::read(&sym_svg).expect("read sym.svg"),
                b"ORIG_SYM_SVG"
            );

            let _ = std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755));
        }

        // Case-insensitive duplicate path guard on macOS/Windows.
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        {
            let case_dir = dir.join("case");
            std::fs::create_dir_all(&case_dir).expect("mkdir case");
            let dup = session.eval(EvalRequest {
                code: String::from(CLEAN_SRC),
                out: vec![
                    case_dir.join("x.svg").to_string_lossy().into_owned(),
                    case_dir.join("X.svg").to_string_lossy().into_owned(),
                ],
                ..EvalRequest::default()
            });
            assert_eq!(dup.exit_code, ExitCode::CliIoError);
            assert_eq!(std::fs::read_dir(&case_dir).expect("read case").count(), 0);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "native")]
    #[test]
    fn publish_rollback_restores_existing_and_removes_new_files() {
        use std::sync::atomic::{AtomicU64, Ordering};

        use super::{FileWriteEntry, write_files_atomically};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sculta-2d-publish-rb-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let existing = dir.join("existing.svg");
        let created = dir.join("new.svg");
        let second = dir.join("second.svg");
        std::fs::write(&existing, b"ORIGINAL").expect("write existing");
        std::fs::write(&second, b"SECOND_ORIG").expect("write second");

        let entries = [
            FileWriteEntry {
                dest: existing.clone(),
                label: existing.to_string_lossy().into_owned(),
                bytes: b"NEW_EXISTING",
            },
            FileWriteEntry {
                dest: created.clone(),
                label: created.to_string_lossy().into_owned(),
                bytes: b"NEW_CREATED",
            },
            FileWriteEntry {
                dest: second.clone(),
                label: second.to_string_lossy().into_owned(),
                bytes: b"NEW_SECOND",
            },
        ];

        let err = write_files_atomically(&entries, Some(2)).expect_err("must fail at index 2");
        assert!(err.contains("failed to publish"), "unexpected error: {err}");
        assert_eq!(
            std::fs::read(&existing).expect("read existing"),
            b"ORIGINAL"
        );
        assert!(!created.exists(), "newly created file must be removed");
        assert_eq!(std::fs::read(&second).expect("read second"), b"SECOND_ORIG");
        let mut remaining: Vec<_> = std::fs::read_dir(&dir)
            .expect("read dir")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        remaining.sort();
        assert_eq!(remaining, vec!["existing.svg", "second.svg"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn diag_matches_target_respects_explicit_ids() {
        let mut session = SceneSession::with_fonts(test_fonts());

        // Dotted explicit edge IDs (including Challenger P2-A `id="a.east"`) are rejected at sema.
        for bad_id in ["a.extra", "a.east"] {
            let bad_src = format!(
                r#"
pack("figure")
a = box("Alpha", ports=[])
b = box("Beta") | east_of(a, gap=80) | align_y(a)
c = box("Gamma") | east_of(b, gap=80) | align_y(b)
arrow(a.east -> b.west, role="flow", label="bad")
arrow(b.east -> c.west, id="{bad_id}", role="flow")
"#
            );
            let bad = session.eval(EvalRequest {
                code: bad_src,
                ..EvalRequest::default()
            });
            assert_eq!(bad.exit_code, ExitCode::EvalError);
        }

        // Valid bare edge IDs keep node port diagnostics and edge warnings distinct.
        let src = r#"
pack("figure")
a = box("Alpha", ports=[])
b = box("Beta") | east_of(a, gap=80) | align_y(a)
c = box("Gamma") | east_of(b, gap=80) | align_y(b)
arrow(a.east -> b.west, role="flow", label="bad")
arrow(b.east -> c.west, id="e_bc", role="flow")
"#;
        let out = session.eval(EvalRequest {
            code: String::from(src),
            strict: false,
            ..EvalRequest::default()
        });
        assert_eq!(out.exit_code, ExitCode::Success);

        let insp_a = session
            .inspect(InspectRequest {
                lint: true,
                target: Some(String::from("a")),
                topic: None,
            })
            .expect("inspect a");
        assert_eq!(insp_a["lint"]["summary"]["errors"], 1);
        assert_eq!(insp_a["lint"]["summary"]["warnings"], 0);

        let insp_edge = session
            .inspect(InspectRequest {
                lint: true,
                target: Some(String::from("e_bc")),
                topic: None,
            })
            .expect("inspect e_bc");
        assert_eq!(insp_edge["edges"].as_array().expect("edges").len(), 1);
        assert_eq!(insp_edge["lint"]["summary"]["warnings"], 1);
    }

    #[test]
    fn strict_failed_is_independent_of_cached_eval_strictness() {
        let mut session = SceneSession::with_fonts(test_fonts());
        let unconnected = r#"
pack("figure")
a = box("Alpha", ports=[])
b = box("Beta") | east_of(a, gap=80) | align_y(a)
arrow(a.east -> b.west, role="flow", label="bad")
"#;
        let non_strict = session.eval(EvalRequest {
            code: String::from(unconnected),
            strict: false,
            ..EvalRequest::default()
        });
        assert_eq!(non_strict.exit_code, ExitCode::Success);

        let mem_err = session
            .export_svg_memory()
            .expect_err("must reject unconnected");
        assert_eq!(mem_err.exit_code, ExitCode::StrictLintFailure);
        assert_eq!(mem_err.json["strict_failed"], true);

        let insp_before = session
            .inspect(InspectRequest {
                lint: true,
                target: Some(String::from("a")),
                topic: None,
            })
            .expect("inspect before");
        assert_eq!(insp_before["lint"]["strict_failed"], false);

        #[cfg(feature = "native")]
        {
            use std::sync::atomic::{AtomicU64, Ordering};

            static SEQ: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "sculta-2d-strict-flag-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("mkdir");
            let out_svg = dir.join("out.svg");

            let err1 = session
                .export_current(ExportRequest {
                    paths: vec![out_svg.to_string_lossy().into_owned()],
                    size: 320,
                    emit_meta: true,
                })
                .expect_err("must reject");
            assert_eq!(err1.exit_code, ExitCode::StrictLintFailure);
            assert_eq!(err1.json["strict_failed"], true);
            assert!(!out_svg.exists());

            // Clean eval then undo back to unconnected draft must preserve both
            // inspect strict_failed=false (snapshot policy) and export strict_failed=true.
            let clean = session.eval(EvalRequest {
                code: String::from(CLEAN_SRC),
                ..EvalRequest::default()
            });
            assert_eq!(clean.exit_code, ExitCode::Success);
            session.tx(TxAction::Undo, None).expect("undo");

            let insp_after = session
                .inspect(InspectRequest {
                    lint: true,
                    target: Some(String::from("a")),
                    topic: None,
                })
                .expect("inspect after undo");
            assert_eq!(insp_after["lint"]["strict_failed"], false);

            let err2 = session
                .export_current(ExportRequest {
                    paths: vec![out_svg.to_string_lossy().into_owned()],
                    size: 320,
                    emit_meta: true,
                })
                .expect_err("must reject after undo");
            assert_eq!(err2.exit_code, ExitCode::StrictLintFailure);
            assert_eq!(err2.json["strict_failed"], true);
            assert!(!out_svg.exists());

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[cfg(all(feature = "native", unix))]
    #[test]
    fn export_preserves_private_permissions_long_names_and_rejects_fresh_unicode_aliases() {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sculta-2d-perms-nfc-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let mut session = SceneSession::with_fonts(test_fonts());

        // 1. Pre-existing private artifact (0600) and sidecar (0640) preserve modes.
        let priv_svg = dir.join("priv.svg");
        let priv_meta = dir.join("priv.svg.sculta-meta.json");
        std::fs::write(&priv_svg, b"OLD_PRIV").expect("write priv svg");
        std::fs::write(&priv_meta, b"OLD_META").expect("write priv meta");
        std::fs::set_permissions(&priv_svg, std::fs::Permissions::from_mode(0o600))
            .expect("chmod 600 svg");
        std::fs::set_permissions(&priv_meta, std::fs::Permissions::from_mode(0o640))
            .expect("chmod 640 meta");

        #[cfg(target_os = "macos")]
        {
            let status = std::process::Command::new("/bin/chmod")
                .args(["+a", "group:nobody deny read"])
                .arg(&priv_svg)
                .status()
                .expect("/bin/chmod +a");
            assert!(status.success(), "/bin/chmod +a failed");
        }

        let ok = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![priv_svg.to_string_lossy().into_owned()],
            ..EvalRequest::default()
        });
        assert_eq!(ok.exit_code, ExitCode::Success);
        assert_eq!(
            std::fs::symlink_metadata(&priv_svg)
                .expect("meta svg")
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        assert_eq!(
            std::fs::symlink_metadata(&priv_meta)
                .expect("meta sc")
                .permissions()
                .mode()
                & 0o777,
            0o640
        );

        #[cfg(target_os = "macos")]
        {
            let acl_out = std::process::Command::new("/bin/ls")
                .args(["-le"])
                .arg(&priv_svg)
                .output()
                .expect("/bin/ls -le");
            let acl_text = String::from_utf8_lossy(&acl_out.stdout);
            assert!(
                acl_text.contains("group:nobody deny read"),
                "expected ACL preserved on priv.svg, got:\n{acl_text}"
            );
            let _ = std::process::Command::new("/bin/chmod")
                .args(["-N"])
                .arg(&priv_svg)
                .status();
        }

        // 2. Valid 249-byte filename succeeds with short sibling temp names.
        let long_dir = dir.join("long");
        std::fs::create_dir_all(&long_dir).expect("mkdir long");
        let long_name = format!("{}.svg", "x".repeat(245));
        assert_eq!(long_name.len(), 249);
        let long_path = long_dir.join(&long_name);
        let long_res = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![long_path.to_string_lossy().into_owned()],
            emit_meta: false,
            ..EvalRequest::default()
        });
        assert_eq!(
            long_res.exit_code,
            ExitCode::Success,
            "249-byte export failed: {}",
            long_res.json
        );
        let long_entries: Vec<_> = std::fs::read_dir(&long_dir)
            .expect("read long")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(long_entries, vec![long_name]);

        // 3. Fresh NFC/NFD Unicode alias on APFS rolls back cleanly with exit 2.
        #[cfg(target_os = "macos")]
        {
            let nfc_dir = dir.join("nfc");
            std::fs::create_dir_all(&nfc_dir).expect("mkdir nfc");
            let nfc = nfc_dir.join("caf\u{00e9}.svg");
            let nfd = nfc_dir.join("cafe\u{0301}.svg");
            let alias_res = session.eval(EvalRequest {
                code: String::from(CLEAN_SRC),
                out: vec![
                    nfc.to_string_lossy().into_owned(),
                    nfd.to_string_lossy().into_owned(),
                ],
                ..EvalRequest::default()
            });
            assert_eq!(alias_res.exit_code, ExitCode::CliIoError);
            assert_eq!(
                std::fs::read_dir(&nfc_dir).expect("read nfc").count(),
                0,
                "NFC/NFD alias rollback must leave dir empty"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(feature = "native", target_os = "macos"))]
    #[test]
    fn macos_acl_deny_delete_child_and_deny_delete_leave_zero_residue() {
        use std::os::unix::fs::MetadataExt;
        use std::sync::atomic::{AtomicU64, Ordering};

        struct AclDirGuard(std::path::PathBuf);
        impl Drop for AclDirGuard {
            fn drop(&mut self) {
                let _ = std::process::Command::new("/bin/chmod")
                    .args(["-RN"])
                    .arg(&self.0)
                    .status();
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sculta-2d-macos-acl-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let _guard = AclDirGuard(dir.clone());

        let user_out = std::process::Command::new("/usr/bin/id")
            .arg("-un")
            .output()
            .expect("/usr/bin/id -un");
        assert!(user_out.status.success());
        let user = String::from_utf8_lossy(&user_out.stdout).trim().to_owned();

        let mut session = SceneSession::with_fonts(test_fonts());

        // Case 1: deny delete_child on destination directory.
        let dc_dir = dir.join("deny_dc");
        std::fs::create_dir_all(&dc_dir).expect("mkdir deny_dc");
        let st1 = std::process::Command::new("/bin/chmod")
            .args(["+a", &format!("user:{user} deny delete_child")])
            .arg(&dc_dir)
            .status()
            .expect("/bin/chmod +a deny delete_child");
        assert!(st1.success());

        let dc_res = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![dc_dir.join("fig.svg").to_string_lossy().into_owned()],
            ..EvalRequest::default()
        });
        assert_eq!(dc_res.exit_code, ExitCode::CliIoError);
        assert_eq!(
            std::fs::read_dir(&dc_dir).expect("read dc_dir").count(),
            0,
            "deny delete_child must fail before creating any stage file"
        );

        // Case 2: deny delete on second existing target leaves originals intact and nlink==1.
        let dd_dir = dir.join("deny_del");
        std::fs::create_dir_all(&dd_dir).expect("mkdir deny_del");
        let a_svg = dd_dir.join("a.svg");
        let a_meta = dd_dir.join("a.svg.sculta-meta.json");
        let b_svg = dd_dir.join("b.svg");
        std::fs::write(&a_svg, b"ORIG_A").expect("write a.svg");
        std::fs::write(&a_meta, b"ORIG_META").expect("write a.meta");
        std::fs::write(&b_svg, b"ORIG_B").expect("write b.svg");
        let st2 = std::process::Command::new("/bin/chmod")
            .args(["+a", &format!("user:{user} deny delete")])
            .arg(&b_svg)
            .status()
            .expect("/bin/chmod +a deny delete");
        assert!(st2.success());

        let dd_res = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![
                a_svg.to_string_lossy().into_owned(),
                b_svg.to_string_lossy().into_owned(),
            ],
            ..EvalRequest::default()
        });
        assert_eq!(dd_res.exit_code, ExitCode::CliIoError);
        assert_eq!(std::fs::read(&a_svg).expect("read a"), b"ORIG_A");
        assert_eq!(std::fs::read(&a_meta).expect("read meta"), b"ORIG_META");
        assert_eq!(std::fs::read(&b_svg).expect("read b"), b"ORIG_B");
        assert_eq!(
            std::fs::symlink_metadata(&b_svg).expect("meta b").nlink(),
            1,
            "b.svg must not gain a hard-link backup"
        );
        let mut names: Vec<_> = std::fs::read_dir(&dd_dir)
            .expect("read dd_dir")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, vec!["a.svg", "a.svg.sculta-meta.json", "b.svg"]);
    }

    #[cfg(all(feature = "native", target_os = "macos"))]
    #[test]
    fn macos_file_inherit_acls_are_rejected_and_absent_acl_is_cleared() {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicU64, Ordering};

        struct AclDirGuard(std::path::PathBuf);
        impl Drop for AclDirGuard {
            fn drop(&mut self) {
                let _ = std::process::Command::new("/bin/chmod")
                    .args(["-RN"])
                    .arg(&self.0)
                    .status();
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sculta-2d-macos-inherit-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let _guard = AclDirGuard(dir.clone());

        let user_out = std::process::Command::new("/usr/bin/id")
            .arg("-un")
            .output()
            .expect("/usr/bin/id -un");
        assert!(user_out.status.success());
        let user = String::from_utf8_lossy(&user_out.stdout).trim().to_owned();

        let mut session = SceneSession::with_fonts(test_fonts());

        // Case 1: inherited deny delete on empty directory leaves zero files.
        let dd_inh = dir.join("deny_del_inherit");
        std::fs::create_dir_all(&dd_inh).expect("mkdir deny_del_inherit");
        assert!(
            std::process::Command::new("/bin/chmod")
                .args([
                    "+a",
                    &format!("user:{user} deny delete,file_inherit,only_inherit")
                ])
                .arg(&dd_inh)
                .status()
                .expect("/bin/chmod +a")
                .success()
        );
        let res1 = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![dd_inh.join("fig.svg").to_string_lossy().into_owned()],
            ..EvalRequest::default()
        });
        assert_eq!(res1.exit_code, ExitCode::CliIoError);
        let err1 = res1.json["error"].as_str().expect("error string");
        assert!(
            err1.contains(
                "file-inheritable ACL entries that prevent safe private staging and cleanup"
            ),
            "expected preserved ACL prefix, got: {err1}"
        );
        assert!(
            err1.contains("ls -led"),
            "expected actionable `ls -led` hint, got: {err1}"
        );
        assert_eq!(std::fs::read_dir(&dd_inh).expect("read dd_inh").count(), 0);

        // Case 2: cross-dir with normal first dir and file_inherit second dir leaves both clean.
        let normal = dir.join("normal");
        std::fs::create_dir_all(&normal).expect("mkdir normal");
        let n_svg = normal.join("a.svg");
        let n_meta = normal.join("a.svg.sculta-meta.json");
        std::fs::write(&n_svg, b"ORIG_A").expect("write a.svg");
        std::fs::write(&n_meta, b"ORIG_META").expect("write a.meta");
        let res2 = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![
                n_svg.to_string_lossy().into_owned(),
                dd_inh.join("b.svg").to_string_lossy().into_owned(),
            ],
            ..EvalRequest::default()
        });
        assert_eq!(res2.exit_code, ExitCode::CliIoError);
        assert_eq!(std::fs::read(&n_svg).expect("read n_svg"), b"ORIG_A");
        assert_eq!(std::fs::read(&n_meta).expect("read n_meta"), b"ORIG_META");
        assert_eq!(std::fs::read_dir(&dd_inh).expect("read dd_inh").count(), 0);

        // Case 3: inherited everyone allow read over ACL-free private 0600/0640 files is rejected.
        let rd_inh = dir.join("allow_read_inherit");
        std::fs::create_dir_all(&rd_inh).expect("mkdir allow_read_inherit");
        let p_svg = rd_inh.join("a.svg");
        let p_meta = rd_inh.join("a.svg.sculta-meta.json");
        std::fs::write(&p_svg, b"PRIV_A").expect("write priv a.svg");
        std::fs::write(&p_meta, b"PRIV_META").expect("write priv a.meta");
        std::fs::set_permissions(&p_svg, std::fs::Permissions::from_mode(0o600))
            .expect("chmod 600");
        std::fs::set_permissions(&p_meta, std::fs::Permissions::from_mode(0o640))
            .expect("chmod 640");
        assert!(
            std::process::Command::new("/bin/chmod")
                .args(["+a", "group:everyone allow read,file_inherit,only_inherit"])
                .arg(&rd_inh)
                .status()
                .expect("/bin/chmod +a allow read")
                .success()
        );
        let res3 = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            out: vec![p_svg.to_string_lossy().into_owned()],
            ..EvalRequest::default()
        });
        assert_eq!(res3.exit_code, ExitCode::CliIoError);
        assert_eq!(std::fs::read(&p_svg).expect("read p_svg"), b"PRIV_A");
        assert_eq!(std::fs::read(&p_meta).expect("read p_meta"), b"PRIV_META");
        assert_eq!(
            std::fs::symlink_metadata(&p_svg)
                .expect("meta p_svg")
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        assert_eq!(
            std::fs::symlink_metadata(&p_meta)
                .expect("meta p_meta")
                .permissions()
                .mode()
                & 0o777,
            0o640
        );
        let ls_out = std::process::Command::new("/bin/ls")
            .args(["-le"])
            .arg(&p_svg)
            .output()
            .expect("/bin/ls -le");
        assert!(
            !String::from_utf8_lossy(&ls_out.stdout).contains("everyone"),
            "p_svg must remain ACL-free"
        );
        assert_eq!(std::fs::read_dir(&rd_inh).expect("read rd_inh").count(), 2);

        // Case 4: copy_extended_acl clears an existing destination ACL when source has none.
        let src_no_acl = normal.join("src_clean");
        let dst_with_acl = normal.join("dst_acl");
        std::fs::write(&src_no_acl, b"s").expect("write src_clean");
        std::fs::write(&dst_with_acl, b"d").expect("write dst_acl");
        assert!(
            std::process::Command::new("/bin/chmod")
                .args(["+a", "group:nobody deny read"])
                .arg(&dst_with_acl)
                .status()
                .expect("/bin/chmod +a dst")
                .success()
        );
        super::macos_fs::copy_extended_acl(&src_no_acl, &dst_with_acl)
            .expect("copy absent ACL should clear destination ACL");
        let dst_ls = std::process::Command::new("/bin/ls")
            .args(["-le"])
            .arg(&dst_with_acl)
            .output()
            .expect("/bin/ls -le dst");
        assert!(
            !String::from_utf8_lossy(&dst_ls.stdout).contains("group:nobody"),
            "destination ACL must be cleared when source has no ACL, got:\n{}",
            String::from_utf8_lossy(&dst_ls.stdout)
        );
    }

    #[test]
    fn committed_empty_program_is_distinct_from_reset_state() {
        let mut session = SceneSession::with_fonts(test_fonts());
        assert!(session.inspect(InspectRequest::default()).is_err());
        assert!(session.export_svg_memory().is_err());

        let empty = session.eval(EvalRequest {
            code: String::from("  \n# empty diagram\n"),
            ..EvalRequest::default()
        });
        assert_eq!(empty.exit_code, ExitCode::Success);

        let info = session
            .inspect(InspectRequest::default())
            .expect("committed empty scene should be inspectable");
        assert_eq!(info["nodes"].as_array().expect("nodes").len(), 0);
        assert_eq!(info["edges"].as_array().expect("edges").len(), 0);
        let svg = session
            .export_svg_memory()
            .expect("committed empty scene should export svg");
        assert!(svg.contains("<svg"));

        session.tx(TxAction::Reset, None).expect("reset");
        assert!(session.inspect(InspectRequest::default()).is_err());
        assert!(session.export_svg_memory().is_err());
        assert!(session.export_dxf_memory().is_err());
    }

    #[test]
    fn export_dxf_memory_and_native_sidecar_roundtrip() {
        let mut session = SceneSession::with_fonts(test_fonts());
        let eval = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            ..EvalRequest::default()
        });
        assert_eq!(eval.exit_code, ExitCode::Success);

        let dxf = session
            .export_dxf_memory()
            .expect("clean scene should export DXF in memory");
        let summary = sculta_scene2d::parse_dxf_summary(&dxf).expect("valid R2010 DXF");
        assert_eq!(summary.acad_version, "AC1024");
        assert!(summary.layers.contains("NODES"));

        #[cfg(feature = "native")]
        {
            let dir =
                std::env::temp_dir().join(format!("sculta-2d-dxf-export-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("mkdir dxf temp");
            let dxf_path = dir.join("diagram.dxf");
            let meta_path = dir.join("diagram.dxf.sculta-meta.json");

            let out = session
                .export_current(ExportRequest {
                    paths: vec![dxf_path.to_string_lossy().into_owned()],
                    ..ExportRequest::default()
                })
                .expect("native DXF export should succeed");
            assert_eq!(out.json["ok"], true);
            assert!(dxf_path.is_file());
            assert!(meta_path.is_file());

            let written = std::fs::read_to_string(&dxf_path).expect("read dxf");
            assert_eq!(written, dxf);
            let meta_raw = std::fs::read_to_string(&meta_path).expect("read dxf sidecar");
            let meta: serde_json::Value =
                serde_json::from_str(&meta_raw).expect("parse dxf sidecar");
            assert_eq!(meta["format"], "dxf");
            assert_eq!(meta["artifact_path"], "diagram.dxf");

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn clean_eval_includes_only_measured_timing_and_counts() {
        struct Ticks(std::cell::Cell<u64>);
        impl sculta_core::host::Clock for Ticks {
            fn utc_date(&self) -> String {
                "2026-01-01".into()
            }
            fn elapsed_ms(&self) -> Option<u64> {
                Some(self.0.replace(self.0.get() + 17))
            }
        }
        let mut session = SceneSession::with_fonts_and_clock(
            test_fonts(),
            Box::new(Ticks(std::cell::Cell::new(0))),
        );
        for lint in [true, false] {
            let out = session.eval(EvalRequest {
                code: CLEAN_SRC.into(),
                lint,
                ..Default::default()
            });
            assert_eq!(
                out.json,
                serde_json::json!({"ok":true,"strict_failed":false,"summary":{"errors":0,"warnings":0,"elapsed_ms":17}})
            );
        }
        let mut fixed = SceneSession::with_fonts_and_clock(
            test_fonts(),
            Box::new(sculta_core::host::FixedClock::new("2026-01-01")),
        );
        let out = fixed.eval(EvalRequest {
            code: CLEAN_SRC.into(),
            ..Default::default()
        });
        assert!(out.json["summary"].get("elapsed_ms").is_none());
    }

    #[test]
    fn inspect_projection_node_and_individual_graphic_bounds() {
        let mut assets = sculta_core::host::MemoryAssetStore::new();
        assets
            .insert(
                "part.svg",
                include_bytes!("../tests/specimens_v2/cad2d/assets/use_translation.svg").to_vec(),
            )
            .unwrap();
        let mut session = SceneSession::with_fonts_and_assets(test_fonts(), Box::new(assets));
        let out = session.eval(EvalRequest {
            code: "pack(\"cad2d\")\nunits(\"mm\")\ncanvas(sheet=\"A4\",scale=\"1:1\")\nview=import_proj(\"part.svg\",role=\"plan\",x=20,y=20)".into(),
            ..Default::default()
        });
        assert_eq!(out.exit_code, ExitCode::Success, "{}", out.json);
        let all = session.inspect(InspectRequest::default()).unwrap();
        assert_eq!(all["graphics"].as_array().unwrap().len(), 2);
        assert_eq!(all["nodes"][0]["id"], "view");
        let id = all["graphics"][0]["id"].as_str().unwrap();
        let one = session
            .inspect(InspectRequest {
                target: Some(id.into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(one["graphics"], serde_json::json!([all["graphics"][0]]));
        assert_eq!(one["nodes"], serde_json::json!([]));
        let bbox = one["graphics"][0]["bbox"].as_array().unwrap();
        let scale = one["unit_scale"].as_f64().unwrap();
        let origin = one["world_origin"].as_array().unwrap();
        let cx = (bbox[0].as_f64().unwrap() + bbox[2].as_f64().unwrap()) / 2.;
        let cy = (bbox[1].as_f64().unwrap() + bbox[3].as_f64().unwrap()) / 2.;
        assert!((cx / scale - origin[0].as_f64().unwrap() - 41.5).abs() < 1e-6);
        assert!(
            ((one["height"].as_f64().unwrap() - cy) / scale - origin[1].as_f64().unwrap() - 51.)
                .abs()
                < 1e-6
        );
        let view = session
            .inspect(InspectRequest {
                target: Some("view".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(view["nodes"][0]["kind"], "projection");
        assert_eq!(view["graphics"], serde_json::json!([]));
    }

    #[test]
    fn custom_asset_store_and_clock_constructors_work_and_bypass_cache_on_imports() {
        use sculta_core::host::{FixedClock, MemoryAssetStore};

        let mut store = MemoryAssetStore::new();
        store
            .insert("part.svg", b"<svg></svg>".to_vec())
            .expect("insert virtual asset");
        let mut session = SceneSession::with_fonts_clock_and_assets(
            test_fonts(),
            Box::new(FixedClock::new("2026-01-01")),
            Box::new(store),
        );
        let ok = session.eval(EvalRequest {
            code: String::from(CLEAN_SRC),
            ..EvalRequest::default()
        });
        assert_eq!(ok.exit_code, ExitCode::Success);
        assert!(
            session.cache.is_some(),
            "non-importing figure caches cleanly"
        );

        // Verify simulated imported_assets bypasses cache in ensure_compiled.
        if let Some((_, cached)) = session.cache.as_mut() {
            cached
                .diagram
                .imported_assets
                .push(String::from("part.svg"));
        }
        let recompiled = session
            .inspect(InspectRequest::default())
            .expect("inspect recompiles when cached diagram has imported_assets");
        assert_eq!(recompiled["nodes"].as_array().expect("nodes").len(), 2);
    }
}
