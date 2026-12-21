//! CLI entrypoint for `sculta-2d`.

use std::fs;
use std::io::{self, Read};

use clap::{Parser, Subcommand};
use sculta_2d::TOOL_NAME;
use sculta_2d::mcp::Sculta2dMcp;
use sculta_2d::session::{EvalRequest, InspectRequest, SceneSession};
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
        /// Output paths (.svg, .png); repeatable
        #[arg(long = "out", value_name = "PATH")]
        out: Vec<String>,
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
        /// Include lint diagnostics
        #[arg(long)]
        lint: bool,
        /// Filter to semantic element identifier
        #[arg(long)]
        target: Option<String>,
        /// Lazy reference topic (grammar|recipes|primitives|themes|lints|sidecars)
        #[arg(long)]
        topic: Option<String>,
        /// Emit pretty JSON output
        #[arg(long)]
        json: bool,
    },
    /// Strictly compile and export SVG/PNG artifacts + .sculta-meta.json
    Export {
        /// Source file path or `-` for stdin
        file: String,
        /// Output paths (.svg, .png); repeatable
        #[arg(long = "out", required = true, value_name = "PATH")]
        out: Vec<String>,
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
    },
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
            let mut session = SceneSession::new();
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
            lint,
            target,
            topic,
            json,
        } => {
            if file.is_none() && topic.is_none() {
                eprintln!("{TOOL_NAME}: inspect requires a source file or --topic");
                return ExitCode::CliIoError;
            }
            let has_topic = topic.is_some();
            let mut session = SceneSession::new();
            if let Some(spec) = file {
                let code = match read_input(&spec) {
                    Ok(v) => v,
                    Err(err) => {
                        eprintln!("{TOOL_NAME}: {err}");
                        return ExitCode::CliIoError;
                    }
                };
                let outcome = session.eval(EvalRequest {
                    code,
                    strict: false,
                    lint: true,
                    ..EvalRequest::default()
                });
                if outcome.exit_code == ExitCode::EvalError {
                    eprintln!("{}", format_json(&outcome.json, json));
                    return ExitCode::EvalError;
                }
            }

            match session.inspect(InspectRequest {
                lint,
                target,
                topic,
            }) {
                Ok(val) => {
                    println!("{}", format_json(&val, json));
                    ExitCode::Success
                }
                Err(err) => {
                    eprintln!("{TOOL_NAME}: {err}");
                    if has_topic {
                        ExitCode::CliIoError
                    } else {
                        ExitCode::EvalError
                    }
                }
            }
        }
        Commands::Export {
            file,
            out,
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
            let mut session = SceneSession::new();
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
        Commands::Mcp { stdio: _ } => {
            let mut server = Sculta2dMcp::new();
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
