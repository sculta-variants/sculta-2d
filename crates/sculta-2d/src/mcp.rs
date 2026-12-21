//! 4-tool WASM-clean MCP server for `sculta-2d` (`<= 950` schema tokens).

use sculta_core::mcp::{ExitCode, McpBackend, ToolCallResult, ToolDef};
use sculta_core::proof::DEFAULT_PROOF_SIZE_PX;
use sculta_core::tx::TxAction;
use sculta_scene2d::FontRegistry;
use serde_json::{Value, json};

use crate::TOOL_NAME;
use crate::session::{EvalRequest, ExportRequest, InspectRequest, SceneSession};

/// Maximum permitted MCP tool-suite schema token budget for `sculta-2d`.
pub const SCHEMA_TOKEN_BUDGET: usize = 950;

/// MCP backend wrapper around [`SceneSession`].
pub struct Sculta2dMcp {
    session: SceneSession,
}

#[cfg(feature = "bundled-fonts")]
impl Default for Sculta2dMcp {
    fn default() -> Self {
        Self::new()
    }
}

impl Sculta2dMcp {
    /// Creates an MCP server backed by the bundled OFL font subset.
    #[cfg(feature = "bundled-fonts")]
    #[must_use]
    pub fn new() -> Self {
        Self::with_session(SceneSession::new())
    }

    /// Creates an MCP server backed by caller-supplied font slices.
    #[must_use]
    pub fn with_fonts(fonts: FontRegistry) -> Self {
        Self::with_session(SceneSession::with_fonts(fonts))
    }

    /// Creates an MCP server wrapping an existing [`SceneSession`].
    #[must_use]
    pub fn with_session(session: SceneSession) -> Self {
        Self { session }
    }
}

fn opt_bool(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    default: bool,
) -> Result<bool, String> {
    match obj.get(key) {
        None => Ok(default),
        Some(Value::Bool(v)) => Ok(*v),
        Some(_) => Err(format!("`{key}` must be a boolean")),
    }
}

fn opt_string(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match obj.get(key) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("`{key}` must be a string")),
    }
}

fn opt_u32(obj: &serde_json::Map<String, Value>, key: &str, default: u32) -> Result<u32, String> {
    match obj.get(key) {
        None => Ok(default),
        Some(Value::Number(n)) => n
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("`{key}` must be a non-negative 32-bit integer")),
        Some(_) => Err(format!("`{key}` must be an integer")),
    }
}

fn opt_string_array(
    obj: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Vec<String>, String> {
    match obj.get(key) {
        None => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let Some(s) = item.as_str() else {
                    return Err(format!("`{key}[{idx}]` must be a string"));
                };
                out.push(s.to_owned());
            }
            Ok(out)
        }
        Some(_) => Err(format!("`{key}` must be an array of strings")),
    }
}

impl McpBackend for Sculta2dMcp {
    fn server_name(&self) -> &str {
        TOOL_NAME
    }

    fn server_version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn tools(&self) -> Vec<ToolDef> {
        vec![
            ToolDef {
                name: "eval",
                description: String::from("Eval lint .svg/.png/.dxf png inline"),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "code": { "type": "string" },
                        "strict": { "type": "boolean" },
                        "lint": { "type": "boolean" },
                        "out": { "type": "array", "items": { "type": "string" } },
                        "size": { "type": "integer" },
                        "emit_meta": { "type": "boolean" }
                    },
                    "required": ["code"]
                }),
            },
            ToolDef {
                name: "inspect",
                description: String::from("Scene or topic"),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "lint": { "type": "boolean" },
                        "target": { "type": "string" },
                        "topic": {
                            "type": "string",
                            "enum": [
                                "grammar",
                                "recipes",
                                "primitives",
                                "themes",
                                "lints",
                                "sidecars",
                                "pack:figure",
                                "pack:arch",
                                "pack:plan",
                                "pack:cad2d",
                                "pack:wire"
                            ]
                        }
                    }
                }),
            },
            ToolDef {
                name: "tx",
                description: String::from("CoW state"),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["checkpoint", "rollback", "undo", "reset"]
                        },
                        "tag": { "type": "string" }
                    },
                    "required": ["action"]
                }),
            },
            ToolDef {
                name: "export",
                description: String::from("Export .svg/.png/.dxf"),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "paths": { "type": "array", "items": { "type": "string" } },
                        "size": { "type": "integer" },
                        "emit_meta": { "type": "boolean" }
                    }
                }),
            },
        ]
    }

    fn call_tool(&mut self, name: &str, args: Value) -> ToolCallResult {
        let Some(obj) = args.as_object() else {
            return ToolCallResult::err("tool arguments must be a JSON object");
        };

        match name {
            "eval" => {
                let Some(code) = obj.get("code").and_then(Value::as_str) else {
                    return ToolCallResult::err("missing required string `code`");
                };
                let strict = match opt_bool(obj, "strict", true) {
                    Ok(v) => v,
                    Err(e) => return ToolCallResult::err(e),
                };
                let lint = match opt_bool(obj, "lint", true) {
                    Ok(v) => v,
                    Err(e) => return ToolCallResult::err(e),
                };
                let out = match opt_string_array(obj, "out") {
                    Ok(v) => v,
                    Err(e) => return ToolCallResult::err(e),
                };
                let size = match opt_u32(obj, "size", DEFAULT_PROOF_SIZE_PX) {
                    Ok(v) => v,
                    Err(e) => return ToolCallResult::err(e),
                };
                let emit_meta = match opt_bool(obj, "emit_meta", true) {
                    Ok(v) => v,
                    Err(e) => return ToolCallResult::err(e),
                };

                let outcome = self.session.eval(EvalRequest {
                    code: code.to_owned(),
                    strict,
                    lint,
                    out,
                    size,
                    emit_meta,
                });

                let text = serde_json::to_string(&outcome.json).unwrap_or_default();
                if outcome.exit_code == ExitCode::Success {
                    ToolCallResult::ok_with_pngs(text, outcome.inline_pngs)
                } else {
                    ToolCallResult::err(text)
                }
            }
            "inspect" => {
                let lint = match opt_bool(obj, "lint", true) {
                    Ok(v) => v,
                    Err(e) => return ToolCallResult::err(e),
                };
                let target = match opt_string(obj, "target") {
                    Ok(v) => v,
                    Err(e) => return ToolCallResult::err(e),
                };
                let topic = match opt_string(obj, "topic") {
                    Ok(v) => v,
                    Err(e) => return ToolCallResult::err(e),
                };

                match self.session.inspect(InspectRequest {
                    lint,
                    target,
                    topic,
                }) {
                    Ok(val) => ToolCallResult::ok(serde_json::to_string(&val).unwrap_or_default()),
                    Err(err) => ToolCallResult::err(err),
                }
            }
            "tx" => {
                let Some(action_str) = obj.get("action").and_then(Value::as_str) else {
                    return ToolCallResult::err("missing required string `action`");
                };
                let action = match action_str {
                    "checkpoint" => TxAction::Checkpoint,
                    "rollback" => TxAction::Rollback,
                    "undo" => TxAction::Undo,
                    "reset" => TxAction::Reset,
                    _ => {
                        return ToolCallResult::err(
                            "invalid `action` (expected checkpoint, rollback, undo, or reset)",
                        );
                    }
                };
                let tag = match opt_string(obj, "tag") {
                    Ok(v) => v,
                    Err(e) => return ToolCallResult::err(e),
                };

                match self.session.tx(action, tag) {
                    Ok(status) => {
                        ToolCallResult::ok(serde_json::to_string(&status).unwrap_or_default())
                    }
                    Err(err) => ToolCallResult::err(err.to_string()),
                }
            }
            "export" => {
                let mut paths = Vec::new();
                match opt_string(obj, "path") {
                    Ok(Some(p)) => paths.push(p),
                    Ok(None) => {}
                    Err(e) => return ToolCallResult::err(e),
                }
                match opt_string_array(obj, "paths") {
                    Ok(extra) => paths.extend(extra),
                    Err(e) => return ToolCallResult::err(e),
                }
                let size = match opt_u32(obj, "size", DEFAULT_PROOF_SIZE_PX) {
                    Ok(v) => v,
                    Err(e) => return ToolCallResult::err(e),
                };
                let emit_meta = match opt_bool(obj, "emit_meta", true) {
                    Ok(v) => v,
                    Err(e) => return ToolCallResult::err(e),
                };

                match self.session.export_current(ExportRequest {
                    paths,
                    size,
                    emit_meta,
                }) {
                    Ok(outcome) => ToolCallResult::ok_with_pngs(
                        serde_json::to_string(&outcome.json).unwrap_or_default(),
                        outcome.inline_pngs,
                    ),
                    Err(err) => ToolCallResult::err(err.json.to_string()),
                }
            }
            other => ToolCallResult::err(format!("unknown tool `{other}`")),
        }
    }
}

#[cfg(test)]
mod tests {
    use sculta_core::mcp::{McpBackend, handle_jsonrpc_value, validate_tool_suite};
    use sculta_scene2d::FontRegistry;
    use serde_json::{Value, json};

    use super::{SCHEMA_TOKEN_BUDGET, Sculta2dMcp};

    const SAMPLE: &str = r#"
pack("figure")
a = box("Alpha")
b = box("Beta") | east_of(a, gap=64) | align_y(a)
arrow(a.east -> b.west, role="flow", label="send")
"#;

    fn test_fonts() -> FontRegistry {
        FontRegistry::from_slices([
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf")
                .as_slice(),
        ])
    }

    fn call(server: &mut Sculta2dMcp, id: u64, name: &str, args: Value) -> Value {
        handle_jsonrpc_value(
            server,
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": args }
            }),
        )
        .expect("jsonrpc response")
    }

    #[test]
    fn mcp_schema_stays_within_950_token_budget() {
        let server = Sculta2dMcp::with_fonts(test_fonts());
        let tools = server.tools();
        let estimated =
            validate_tool_suite(&tools, SCHEMA_TOKEN_BUDGET).expect("within 950 token budget");
        assert!(
            estimated <= SCHEMA_TOKEN_BUDGET,
            "expected <= {SCHEMA_TOKEN_BUDGET}, got {estimated}"
        );
        assert!(
            estimated <= 516,
            "expected <= 516 MCP schema tokens, got {estimated}"
        );

        let eval_tool = tools
            .iter()
            .find(|t| t.name == "eval")
            .expect("eval tool present");
        let export_tool = tools
            .iter()
            .find(|t| t.name == "export")
            .expect("export tool present");
        for (name, desc) in [
            ("eval", eval_tool.description.as_str()),
            ("export", export_tool.description.as_str()),
        ] {
            assert!(
                desc.contains(".svg") && desc.contains(".png") && desc.contains(".dxf"),
                "{name} description must list .svg/.png/.dxf: {desc:?}"
            );
        }
        assert!(
            eval_tool.description.contains("png inline"),
            "eval description must preserve PNG inline guidance: {:?}",
            eval_tool.description
        );

        let inspect_tool = tools
            .iter()
            .find(|t| t.name == "inspect")
            .expect("inspect tool present");
        let topic_enum: Vec<&str> = inspect_tool.input_schema["properties"]["topic"]["enum"]
            .as_array()
            .expect("topic enum array")
            .iter()
            .map(|v| v.as_str().expect("topic string"))
            .collect();
        assert_eq!(topic_enum, crate::topics::AVAILABLE_TOPICS);
        assert_eq!(topic_enum.len(), 11);
    }

    #[test]
    fn jsonrpc_roundtrips_all_four_tools_and_rejects_bad_types() {
        let mut server = Sculta2dMcp::with_fonts(test_fonts());

        let init = handle_jsonrpc_value(
            &mut server,
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize" }),
        )
        .expect("initialize response");
        assert_eq!(init["result"]["serverInfo"]["name"], "sculta-2d");

        let list = handle_jsonrpc_value(
            &mut server,
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        )
        .expect("tools/list response");
        assert_eq!(list["result"]["tools"].as_array().expect("tools").len(), 4);

        let grammar = call(&mut server, 3, "inspect", json!({ "topic": "grammar" }));
        assert_eq!(grammar["result"]["isError"], false);
        let grammar_text = grammar["result"]["content"][0]["text"]
            .as_str()
            .expect("grammar text");
        assert!(grammar_text.contains("\"topic\":\"grammar\""));

        let eval_ok = call(&mut server, 4, "eval", json!({ "code": SAMPLE }));
        assert_eq!(eval_ok["result"]["isError"], false);

        let cp = call(
            &mut server,
            5,
            "tx",
            json!({ "action": "checkpoint", "tag": "base" }),
        );
        assert_eq!(cp["result"]["isError"], false);

        let _ = call(
            &mut server,
            6,
            "eval",
            json!({ "code": "pack(\"figure\")\nx = node(\"Solo\")" }),
        );
        let rb = call(
            &mut server,
            7,
            "tx",
            json!({ "action": "rollback", "tag": "base" }),
        );
        assert_eq!(rb["result"]["isError"], false);

        let undo = call(&mut server, 8, "tx", json!({ "action": "undo" }));
        assert_eq!(undo["result"]["isError"], false);

        let reset = call(&mut server, 9, "tx", json!({ "action": "reset" }));
        assert_eq!(reset["result"]["isError"], false);

        // Export without active scene errors cleanly.
        let exp_empty = call(&mut server, 10, "export", json!({ "path": "a.svg" }));
        assert_eq!(exp_empty["result"]["isError"], true);

        // Strict argument type validation.
        assert_eq!(
            call(&mut server, 11, "eval", json!({ "code": 123 }))["result"]["isError"],
            true
        );
        assert_eq!(
            call(
                &mut server,
                12,
                "eval",
                json!({ "code": SAMPLE, "out": [123] })
            )["result"]["isError"],
            true
        );
        assert_eq!(
            call(
                &mut server,
                13,
                "eval",
                json!({ "code": SAMPLE, "size": "big" })
            )["result"]["isError"],
            true
        );
        assert_eq!(
            call(&mut server, 14, "tx", json!({ "action": "finalize" }))["result"]["isError"],
            true
        );
        assert_eq!(
            call(&mut server, 15, "export", json!({ "paths": "not-array" }))["result"]["isError"],
            true
        );
        assert_eq!(
            call(&mut server, 16, "unknown", json!({}))["result"]["isError"],
            true
        );
        assert_eq!(
            handle_jsonrpc_value(
                &mut server,
                json!({
                    "jsonrpc": "2.0",
                    "id": 17,
                    "method": "tools/call",
                    "params": { "name": "eval", "arguments": "bad" }
                })
            )
            .expect("resp")["result"]["isError"],
            true
        );
    }

    #[test]
    fn explicit_null_args_are_rejected_without_mutating_state() {
        let mut server = Sculta2dMcp::with_fonts(test_fonts());
        let ok = call(&mut server, 1, "eval", json!({ "code": SAMPLE }));
        assert_eq!(ok["result"]["isError"], false);

        let before = call(&mut server, 2, "inspect", json!({}));
        assert_eq!(before["result"]["isError"], false);
        let before_val: Value = serde_json::from_str(
            before["result"]["content"][0]["text"]
                .as_str()
                .expect("text"),
        )
        .expect("inspect json");
        let rev_before = before_val["revision"].as_u64().expect("revision");
        assert_eq!(before_val["nodes"].as_array().expect("nodes").len(), 2);

        let null_cases = [
            ("eval", json!({ "code": SAMPLE, "strict": null })),
            ("eval", json!({ "code": SAMPLE, "lint": null })),
            ("eval", json!({ "code": SAMPLE, "out": null })),
            ("eval", json!({ "code": SAMPLE, "size": null })),
            ("eval", json!({ "code": SAMPLE, "emit_meta": null })),
            ("inspect", json!({ "lint": null })),
            ("inspect", json!({ "target": null })),
            ("inspect", json!({ "topic": null })),
            ("tx", json!({ "action": "reset", "tag": null })),
            ("export", json!({ "path": null })),
            ("export", json!({ "paths": null })),
            ("export", json!({ "size": null })),
            ("export", json!({ "emit_meta": null })),
        ];

        for (idx, (tool, args)) in null_cases.into_iter().enumerate() {
            let resp = call(&mut server, 100 + idx as u64, tool, args.clone());
            assert_eq!(
                resp["result"]["isError"], true,
                "tool `{tool}` with args {args} must reject explicit null"
            );
        }

        let after = call(&mut server, 200, "inspect", json!({}));
        assert_eq!(after["result"]["isError"], false);
        let after_val: Value = serde_json::from_str(
            after["result"]["content"][0]["text"]
                .as_str()
                .expect("text"),
        )
        .expect("inspect json");
        assert_eq!(after_val["revision"].as_u64(), Some(rev_before));
        assert_eq!(after_val["nodes"].as_array().expect("nodes").len(), 2);
    }
}
