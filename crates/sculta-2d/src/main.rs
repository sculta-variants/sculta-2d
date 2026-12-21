//! CLI entrypoint for `sculta-2d`.

use std::ffi::OsString;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use sculta_2d::TOOL_NAME;
use sculta_2d::mcp::Sculta2dMcp;
use sculta_2d::session::{EvalRequest, InspectRequest, SceneSession};
use sculta_core::host::FsAssetStore;
use sculta_core::mcp::{ExitCode, serve_stdio};
use sculta_core::proof::DEFAULT_PROOF_SIZE_PX;

#[derive(Parser)]
#[command(
    name = "sculta-2d",
    version,
    about = "Sub-Turing constraint-driven 2D figures, plans, and diagrams"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Compile Sculta-Pipe source, run lints, and optionally export artifacts
    Eval {
        /// Source file path or `-` for stdin
        file: String,
        /// Enforce strict rollback on lint failures (default behavior)
        #[arg(long, conflicts_with = "no_strict")]
        strict: bool,
        /// Disable strict rollback on lint failures
        #[arg(long)]
        no_strict: bool,
        /// Disable deterministic lint checks
        #[arg(long)]
        no_lint: bool,
        /// Output paths (.svg, .png, .dxf); repeatable
        #[arg(long = "out", value_name = "PATH")]
        out: Vec<String>,
        /// Sandboxed asset root directory for import_proj() (or SCULTA_2D_ROOT env)
        #[arg(long, value_name = "DIR")]
        root: Option<PathBuf>,
        /// Longest-edge PNG proof pixel dimension
        #[arg(long, default_value_t = DEFAULT_PROOF_SIZE_PX)]
        size: u32,
        /// Suppress writing .sculta-meta.json sidecar files
        #[arg(long)]
        no_meta: bool,
        /// Emit pretty JSON output
        #[arg(long)]
        json: bool,
    },
    /// Inspect scene geometry, lints, or lazy Sculta-Pipe topics
    Inspect {
        /// Optional source file path or `-` for stdin
        file: Option<String>,
        /// Sandboxed asset root directory for import_proj() (or SCULTA_2D_ROOT env)
        #[arg(long, value_name = "DIR")]
        root: Option<PathBuf>,
        /// Include lint diagnostics
        #[arg(long)]
        lint: bool,
        /// Filter to semantic element identifier
        #[arg(long)]
        target: Option<String>,
        /// Lazy reference topic (grammar|recipes|primitives|themes|lints|sidecars|pack:*)
        #[arg(long)]
        topic: Option<String>,
        /// Emit pretty JSON output
        #[arg(long)]
        json: bool,
    },
    /// Strictly compile and export SVG/PNG/DXF artifacts + .sculta-meta.json
    Export {
        /// Source file path or `-` for stdin
        file: String,
        /// Output paths (.svg, .png, .dxf); repeatable
        #[arg(long = "out", required = true, value_name = "PATH")]
        out: Vec<String>,
        /// Sandboxed asset root directory for import_proj() (or SCULTA_2D_ROOT env)
        #[arg(long, value_name = "DIR")]
        root: Option<PathBuf>,
        /// Longest-edge PNG pixel dimension
        #[arg(long, default_value_t = DEFAULT_PROOF_SIZE_PX)]
        size: u32,
        /// Suppress writing .sculta-meta.json sidecar files
        #[arg(long)]
        no_meta: bool,
        /// Emit pretty JSON output
        #[arg(long)]
        json: bool,
    },
    /// Run the 4-tool stdio JSON-RPC 2.0 MCP server
    Mcp {
        /// Serve over stdin/stdout (default transport)
        #[arg(long)]
        stdio: bool,
        /// Sandboxed asset root directory for import_proj() (or SCULTA_2D_ROOT env)
        #[arg(long, value_name = "DIR")]
        root: Option<PathBuf>,
    },
}

fn resolve_root_with_env(cli_root: Option<PathBuf>, env_root: Option<OsString>) -> Option<PathBuf> {
    cli_root.or_else(|| env_root.filter(|v| !v.is_empty()).map(PathBuf::from))
}

fn resolve_root(cli_root: Option<PathBuf>) -> Option<PathBuf> {
    resolve_root_with_env(cli_root, std::env::var_os("SCULTA_2D_ROOT"))
}

fn build_session_with_env(
    cli_root: Option<PathBuf>,
    env_root: Option<OsString>,
) -> Result<SceneSession, String> {
    match resolve_root_with_env(cli_root, env_root) {
        Some(dir) => {
            let store = FsAssetStore::new(&dir)
                .map_err(|e| format!("invalid --root `{}`: {e}", dir.display()))?;
            Ok(SceneSession::with_assets(Box::new(store)))
        }
        None => Ok(SceneSession::new()),
    }
}

fn build_session(cli_root: Option<PathBuf>) -> Result<SceneSession, String> {
    match resolve_root(cli_root) {
        Some(dir) => {
            let store = FsAssetStore::new(&dir)
                .map_err(|e| format!("invalid --root `{}`: {e}", dir.display()))?;
            Ok(SceneSession::with_assets(Box::new(store)))
        }
        None => Ok(SceneSession::new()),
    }
}

fn run_inspect(
    file: Option<String>,
    root: Option<PathBuf>,
    env_root: Option<OsString>,
    lint: bool,
    target: Option<String>,
    topic: Option<String>,
    json: bool,
) -> (ExitCode, Option<String>, Option<String>) {
    if file.is_none() && topic.is_none() {
        return (
            ExitCode::CliIoError,
            None,
            Some(format!(
                "{TOOL_NAME}: inspect requires a source file or --topic"
            )),
        );
    }

    // Topic-only inspect never reads filesystem assets, so skip FsAssetStore setup
    // even when SCULTA_2D_ROOT points to an invalid path.
    if file.is_none()
        && let Some(topic_name) = topic
    {
        return match sculta_2d::topics::topic_reference(&topic_name) {
            Ok(val) => (ExitCode::Success, Some(format_json(&val, json)), None),
            Err(err) => (
                ExitCode::CliIoError,
                None,
                Some(format!("{TOOL_NAME}: {err}")),
            ),
        };
    }

    let has_topic = topic.is_some();
    let mut session = match build_session_with_env(root, env_root) {
        Ok(s) => s,
        Err(err) => {
            return (
                ExitCode::CliIoError,
                None,
                Some(format!("{TOOL_NAME}: {err}")),
            );
        }
    };
    if let Some(spec) = file {
        let code = match read_input(&spec) {
            Ok(v) => v,
            Err(err) => {
                return (
                    ExitCode::CliIoError,
                    None,
                    Some(format!("{TOOL_NAME}: {err}")),
                );
            }
        };
        let outcome = session.eval(EvalRequest {
            code,
            strict: false,
            lint: true,
            ..EvalRequest::default()
        });
        if outcome.exit_code == ExitCode::EvalError {
            return (
                ExitCode::EvalError,
                None,
                Some(format_json(&outcome.json, json)),
            );
        }
    }

    match session.inspect(InspectRequest {
        lint,
        target,
        topic,
    }) {
        Ok(val) => (ExitCode::Success, Some(format_json(&val, json)), None),
        Err(err) => (
            if has_topic {
                ExitCode::CliIoError
            } else {
                ExitCode::EvalError
            },
            None,
            Some(format!("{TOOL_NAME}: {err}")),
        ),
    }
}

fn read_input(spec: &str) -> Result<String, String> {
    if spec == "-" {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        Ok(buf)
    } else {
        fs::read_to_string(spec).map_err(|e| format!("failed to read `{spec}`: {e}"))
    }
}

fn format_json(value: &serde_json::Value, pretty: bool) -> String {
    if pretty {
        serde_json::to_string_pretty(value).unwrap_or_default()
    } else {
        serde_json::to_string(value).unwrap_or_default()
    }
}

fn run() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(parsed) => parsed,
        Err(err) => {
            let code = match err.kind() {
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion => {
                    ExitCode::Success
                }
                _ => ExitCode::CliIoError,
            };
            let _ = err.print();
            return code;
        }
    };

    match cli.command {
        Commands::Eval {
            file,
            strict,
            no_strict,
            no_lint,
            out,
            root,
            size,
            no_meta,
            json,
        } => {
            let _ = strict;
            let code = match read_input(&file) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{TOOL_NAME}: {err}");
                    return ExitCode::CliIoError;
                }
            };
            let mut session = match build_session(root) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("{TOOL_NAME}: {err}");
                    return ExitCode::CliIoError;
                }
            };
            let outcome = session.eval(EvalRequest {
                code,
                strict: !no_strict,
                lint: !no_lint,
                out,
                size,
                emit_meta: !no_meta,
            });
            let text = format_json(&outcome.json, json);
            if outcome.exit_code == ExitCode::Success {
                println!("{text}");
            } else {
                eprintln!("{text}");
            }
            outcome.exit_code
        }
        Commands::Inspect {
            file,
            root,
            lint,
            target,
            topic,
            json,
        } => {
            let (code, stdout, stderr) = run_inspect(
                file,
                root,
                std::env::var_os("SCULTA_2D_ROOT"),
                lint,
                target,
                topic,
                json,
            );
            if let Some(out) = stdout {
                println!("{out}");
            }
            if let Some(err) = stderr {
                eprintln!("{err}");
            }
            code
        }
        Commands::Export {
            file,
            out,
            root,
            size,
            no_meta,
            json,
        } => {
            let code = match read_input(&file) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{TOOL_NAME}: {err}");
                    return ExitCode::CliIoError;
                }
            };
            let mut session = match build_session(root) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("{TOOL_NAME}: {err}");
                    return ExitCode::CliIoError;
                }
            };
            let outcome = session.eval(EvalRequest {
                code,
                strict: true,
                lint: true,
                out,
                size,
                emit_meta: !no_meta,
            });
            let text = format_json(&outcome.json, json);
            if outcome.exit_code == ExitCode::Success {
                println!("{text}");
            } else {
                eprintln!("{text}");
            }
            outcome.exit_code
        }
        Commands::Mcp { stdio: _, root } => {
            let session = match build_session(root) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("{TOOL_NAME}: {err}");
                    return ExitCode::CliIoError;
                }
            };
            let mut server = Sculta2dMcp::with_session(session);
            if let Err(err) = serve_stdio(&mut server) {
                eprintln!("{TOOL_NAME} mcp I/O error: {err}");
                return ExitCode::CliIoError;
            }
            ExitCode::Success
        }
    }
}

fn main() -> std::process::ExitCode {
    run().into()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use clap::Parser;

    use super::{Cli, Commands, build_session};

    #[test]
    fn cli_accepts_root_flag_on_all_subcommands_and_dxf_outputs() {
        let eval = Cli::try_parse_from([
            "sculta-2d",
            "eval",
            "-",
            "--root",
            "/tmp",
            "--out",
            "part.dxf",
        ])
        .expect("eval --root --out .dxf parses");
        assert!(matches!(
            eval.command,
            Commands::Eval { root: Some(ref p), ref out, .. }
                if p == &PathBuf::from("/tmp") && out == &vec![String::from("part.dxf")]
        ));

        let inspect = Cli::try_parse_from([
            "sculta-2d",
            "inspect",
            "--root",
            "/tmp",
            "--topic",
            "pack:cad2d",
        ])
        .expect("inspect --root parses");
        assert!(matches!(
            inspect.command,
            Commands::Inspect { root: Some(ref p), topic: Some(ref t), .. }
                if p == &PathBuf::from("/tmp") && t == "pack:cad2d"
        ));

        let export = Cli::try_parse_from([
            "sculta-2d",
            "export",
            "fig.sp",
            "--root",
            "/tmp",
            "--out",
            "fig.dxf",
        ])
        .expect("export --root --out .dxf parses");
        assert!(matches!(
            export.command,
            Commands::Export { root: Some(ref p), ref out, .. }
                if p == &PathBuf::from("/tmp") && out == &vec![String::from("fig.dxf")]
        ));

        let mcp = Cli::try_parse_from(["sculta-2d", "mcp", "--stdio", "--root", "/tmp"])
            .expect("mcp --root parses");
        assert!(matches!(
            mcp.command,
            Commands::Mcp { root: Some(ref p), .. } if p == &PathBuf::from("/tmp")
        ));
    }

    #[test]
    fn build_session_rejects_nonexistent_root_and_accepts_valid_dir() {
        let missing = PathBuf::from("/tmp/sculta-2d-nonexistent-root-dir-999999");
        let err = build_session(Some(missing))
            .err()
            .expect("missing root must fail");
        assert!(err.contains("invalid --root"), "unexpected error: {err}");

        assert!(build_session(Some(std::env::temp_dir())).is_ok());
    }

    #[test]
    fn topic_only_inspect_ignores_bad_env_root() {
        let bad_env = Some(std::ffi::OsString::from(
            "/tmp/sculta-2d-nonexistent-root-dir-999999",
        ));
        let (code, stdout, stderr) = super::run_inspect(
            None,
            None,
            bad_env.clone(),
            false,
            None,
            Some(String::from("grammar")),
            false,
        );
        assert_eq!(code, sculta_core::mcp::ExitCode::Success);
        assert!(stderr.is_none(), "unexpected stderr: {stderr:?}");
        let body = stdout.expect("grammar payload on stdout");
        let val: serde_json::Value = serde_json::from_str(&body).expect("valid grammar JSON");
        assert_eq!(val["topic"], "grammar");

        // File-backed inspect still validates the bad root and exits 2.
        let (file_code, _, file_err) = super::run_inspect(
            Some(String::from("nonexistent.sp")),
            None,
            bad_env,
            false,
            None,
            None,
            false,
        );
        assert_eq!(file_code, sculta_core::mcp::ExitCode::CliIoError);
        assert!(
            file_err
                .as_deref()
                .is_some_and(|e| e.contains("invalid --root")),
            "expected invalid --root error, got {file_err:?}"
        );
    }
}
