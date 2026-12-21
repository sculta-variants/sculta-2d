//! Phase 2.1 end-to-end integration tests for `sculta-2d`.
//!
//! Pure-memory MCP, CoW, MUS, lint, and topic tests run unconditionally under
//! both default features and `--no-default-features`. CLI subprocess, filesystem
//! export, and live stdio JSON-RPC tests are gated behind `cli` + `bundled-fonts`.

use std::collections::BTreeSet;

use sculta_2d::mcp::SCHEMA_TOKEN_BUDGET;
use sculta_2d::topics::{AVAILABLE_TOPICS, count_lexical_tokens, grammar_text, topic_reference};
use sculta_2d::{
    CompileConfig, EvalRequest, InspectRequest, SceneSession, Sculta2dMcp, check_inventory_parity,
    compile_source,
};
use sculta_core::lint::{DiagnosticCode, Severity};
use sculta_core::mcp::{ExitCode, McpBackend, validate_tool_suite};
use sculta_core::tx::TxAction;
use sculta_scene2d::FontRegistry;
use serde_json::{Value, json};

const CLEAN_V1: &str = r#"
pack("figure")
units("px")
theme("clean-light")

gw = node("Gateway", sublabel="HTTPS :443")
db = box("Primary DB", sublabel="pg17") | east_of(gw, gap=72) | align_y(gw)
arrow(gw.east -> db.west, role="flow", label="query")
"#;

const CLEAN_V2: &str = r#"
pack("figure")
units("px")
theme("clean-dark")

solo = node("Solo Service", sublabel="v2")
"#;

const OVERCONSTRAINED_DISTRACTORS: &str = r#"pack("figure")
d1 = box("Distractor One")
d2 = box("Distractor Two") | south_of(d1, gap=80)
a = box("Alpha")
b = box("Beta") | east_of(a, gap=20) | west_of(a, gap=20)
d3 = box("Distractor Three") | south_of(d2, gap=40)
"#;

const COLLISION_SRC: &str = r#"
pack("figure")
a = box("Alpha", w=80, h=40)
b = box("Beta", w=80, h=40) | align_x(a) | align_y(a)
"#;

const OVERFLOW_SRC: &str = r#"
pack("figure")
narrow = box("Very Long Service Name That Definitely Overflows", w=20)
"#;

const UNCONNECTED_SRC: &str = r#"
pack("figure")
a = box("Alpha", ports=[east])
b = box("Beta") | east_of(a, gap=60)
route(a.east -> ghost.west)
route(a.west -> b.west)
"#;

fn test_fonts() -> FontRegistry {
    FontRegistry::from_slices([
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf").as_slice(),
    ])
}

fn assert_clean_silent_envelope(val: &Value) {
    assert_eq!(val["ok"], true, "expected ok=true, got {val}");
    assert_eq!(val["summary"]["errors"], 0, "expected 0 errors: {val}");
    assert_eq!(val["summary"]["warnings"], 0, "expected 0 warnings: {val}");
    assert!(
        val.get("errors").is_none(),
        "silent-when-clean envelope must omit `errors`: {val}"
    );
    assert!(
        val.get("warnings").is_none(),
        "silent-when-clean envelope must omit `warnings`: {val}"
    );
}

fn assert_mus_exact_single_line(report_json: &Value, expected_lines: &BTreeSet<u64>) {
    assert_eq!(report_json["ok"], false, "expected ok=false: {report_json}");
    let errors = report_json["errors"]
        .as_array()
        .expect("errors array present");
    let overconstrained: Vec<&Value> = errors
        .iter()
        .filter(|d| d["code"] == "OVERCONSTRAINED")
        .collect();
    assert!(
        !overconstrained.is_empty(),
        "expected OVERCONSTRAINED diagnostics: {report_json}"
    );

    let mut cited_lines = BTreeSet::new();
    let mut seen_messages = BTreeSet::new();
    for diag in overconstrained {
        let line = diag["location"]["line"]
            .as_u64()
            .expect("OVERCONSTRAINED must cite a source line");
        cited_lines.insert(line);
        let msg = diag["message"]
            .as_str()
            .expect("OVERCONSTRAINED must carry a string message");
        assert!(
            !msg.contains('\n') && !msg.contains('\r'),
            "OVERCONSTRAINED message must be single-line: {msg:?}"
        );
        assert!(
            !msg.contains('{') && !msg.contains('}'),
            "OVERCONSTRAINED message must not dump block braces: {msg:?}"
        );
        assert!(
            seen_messages.insert(msg.to_owned()),
            "OVERCONSTRAINED messages must be distinct; duplicate: {msg:?}"
        );
    }

    assert_eq!(
        cited_lines, *expected_lines,
        "MUS must cite ONLY irreducible conflicting lines; got report={report_json}"
    );
}

// ---------------------------------------------------------------------------
// 1. MCP Schema & Lazy Topic Budgets (unconditional)
// ---------------------------------------------------------------------------

#[test]
fn mcp_schema_and_lazy_topic_budgets() {
    let mut mcp = Sculta2dMcp::with_fonts(test_fonts());
    let tools = mcp.tools();
    let names: Vec<&str> = tools.iter().map(|t| t.name).collect();
    assert_eq!(names, vec!["eval", "inspect", "tx", "export"]);
    let estimated = validate_tool_suite(&tools, SCHEMA_TOKEN_BUDGET)
        .expect("4-tool schema must stay within 950 tokens");
    assert!(estimated <= SCHEMA_TOKEN_BUDGET);

    let grammar_res = mcp.call_tool("inspect", json!({ "topic": "grammar" }));
    assert!(!grammar_res.is_error, "grammar topic must succeed");
    let grammar_json: Value =
        serde_json::from_str(&grammar_res.text).expect("valid grammar JSON payload");
    assert_eq!(grammar_json["topic"], "grammar");
    let reported_tokens = grammar_json["lexical_tokens"]
        .as_u64()
        .expect("lexical_tokens integer");
    let ebnf = grammar_text();
    assert!(
        ebnf.contains("[(val (, val)* ,?)?]"),
        "grammar EBNF must allow empty [] arrays"
    );
    let actual_tokens = count_lexical_tokens(ebnf) as u64;
    assert_eq!(reported_tokens, actual_tokens);
    assert!(reported_tokens > 0 && reported_tokens < 250);
    let payload_tokens = count_lexical_tokens(&grammar_res.text);
    assert!(
        payload_tokens > 0 && payload_tokens < 250,
        "full grammar topic JSON payload ({payload_tokens} tokens) must be < 250"
    );

    assert_eq!(
        AVAILABLE_TOPICS,
        &[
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
    );
    for topic in AVAILABLE_TOPICS {
        let res = mcp.call_tool("inspect", json!({ "topic": topic }));
        assert!(!res.is_error, "topic `{topic}` must succeed: {}", res.text);
        let val: Value = serde_json::from_str(&res.text).expect("topic JSON");
        assert_eq!(val["topic"], *topic);
    }

    let unknown = mcp.call_tool("inspect", json!({ "topic": "nonexistent" }));
    assert!(unknown.is_error, "unknown topic must return error");

    let fonts = test_fonts();
    let recipes_val = topic_reference("recipes").expect("recipes topic exists");
    let recipes = recipes_val["recipes"].as_array().expect("recipes array");
    assert_eq!(recipes.len(), 4);
    for recipe in recipes {
        let name = recipe["name"].as_str().expect("recipe name");
        let code = recipe["code"].as_str().expect("recipe code");
        let out =
            compile_source(code, &fonts, CompileConfig::default()).expect("recipe should compile");
        assert!(
            out.report.ok && out.report.errors.is_empty() && out.report.warnings.is_empty(),
            "recipe `{name}` must compile cleanly, got errors={:?} warnings={:?}",
            out.report.errors,
            out.report.warnings
        );
        assert!(out.scene.is_some(), "recipe `{name}` must emit a scene");
    }
}

// ---------------------------------------------------------------------------
// 2. CoW Strict Rollback, Cache Coherency & Exact Target Filtering (unconditional)
// ---------------------------------------------------------------------------

#[test]
fn cow_strict_rollback_cache_coherency_and_tx_lifecycle() {
    let mut session = SceneSession::with_fonts(test_fonts());

    let v1 = session.eval(EvalRequest {
        code: String::from(CLEAN_V1),
        ..EvalRequest::default()
    });
    assert_eq!(v1.exit_code, ExitCode::Success);
    assert_clean_silent_envelope(&v1.json);
    assert_eq!(session.revision(), 1);

    session
        .tx(TxAction::Checkpoint, Some(String::from("v1")))
        .expect("checkpoint v1");

    // Syntax error with strict=true (exit 1) preserves rev 1 and v1 scene.
    let syntax_err = session.eval(EvalRequest {
        code: String::from("a = box(\"unterminated"),
        strict: true,
        ..EvalRequest::default()
    });
    assert_eq!(syntax_err.exit_code, ExitCode::EvalError);
    assert_eq!(session.revision(), 1);
    let info_after_syntax = session
        .inspect(InspectRequest::default())
        .expect("inspect after syntax rollback");
    let node_ids: BTreeSet<&str> = info_after_syntax["nodes"]
        .as_array()
        .expect("nodes array")
        .iter()
        .filter_map(|n| n["id"].as_str())
        .collect();
    assert_eq!(node_ids, BTreeSet::from(["gw", "db"]));

    // OVERCONSTRAINED with strict=true (exit 3) preserves rev 1 and v1 scene.
    let oc = session.eval(EvalRequest {
        code: String::from(OVERCONSTRAINED_DISTRACTORS),
        strict: true,
        ..EvalRequest::default()
    });
    assert_eq!(oc.exit_code, ExitCode::StrictLintFailure);
    assert_eq!(session.revision(), 1);
    assert_eq!(session.active_source(), CLEAN_V1);

    // COLLISION with strict=true (exit 3) preserves rev 1 and v1 scene.
    let col = session.eval(EvalRequest {
        code: String::from(COLLISION_SRC),
        strict: true,
        ..EvalRequest::default()
    });
    assert_eq!(col.exit_code, ExitCode::StrictLintFailure);
    assert_eq!(session.revision(), 1);
    let info_after_col = session
        .inspect(InspectRequest::default())
        .expect("inspect after collision rollback");
    assert_eq!(info_after_col["theme"], "clean-light");
    assert_eq!(
        info_after_col["nodes"]
            .as_array()
            .expect("nodes array")
            .len(),
        2
    );

    // Clean v2 advances to rev 2.
    let v2 = session.eval(EvalRequest {
        code: String::from(CLEAN_V2),
        ..EvalRequest::default()
    });
    assert_eq!(v2.exit_code, ExitCode::Success);
    assert_eq!(session.revision(), 2);
    let info_v2 = session
        .inspect(InspectRequest::default())
        .expect("inspect v2");
    assert_eq!(info_v2["theme"], "clean-dark");
    assert_eq!(info_v2["nodes"][0]["id"], "solo");

    // Undo invalidates compile cache so inspect immediately reflects v1.
    session.tx(TxAction::Undo, None).expect("undo");
    let info_undo = session
        .inspect(InspectRequest::default())
        .expect("inspect after undo");
    assert_eq!(info_undo["theme"], "clean-light");
    let undo_ids: BTreeSet<&str> = info_undo["nodes"]
        .as_array()
        .expect("nodes")
        .iter()
        .filter_map(|n| n["id"].as_str())
        .collect();
    assert_eq!(undo_ids, BTreeSet::from(["gw", "db"]));

    // Re-apply v2, then rollback to named checkpoint "v1".
    let v2_again = session.eval(EvalRequest {
        code: String::from(CLEAN_V2),
        ..EvalRequest::default()
    });
    assert_eq!(v2_again.exit_code, ExitCode::Success);
    assert_eq!(
        session
            .inspect(InspectRequest::default())
            .expect("v2 again")["theme"],
        "clean-dark"
    );
    session
        .tx(TxAction::Rollback, Some(String::from("v1")))
        .expect("rollback v1");
    let info_rb = session
        .inspect(InspectRequest::default())
        .expect("inspect after rollback");
    assert_eq!(info_rb["theme"], "clean-light");
    assert_eq!(info_rb["nodes"].as_array().expect("nodes").len(), 2);

    // Reset clears active state cleanly.
    session.tx(TxAction::Reset, None).expect("reset");
    assert!(session.active_source().is_empty());
    assert!(session.inspect(InspectRequest::default()).is_err());
}

#[test]
fn inspect_target_filtering_excludes_prefix_collisions() {
    let src = r#"
pack("figure")
a = box("Very Long Alpha Label Overflowing", w=20, ports=[east])
api = box("Very Long API Label Overflowing", w=20, ports=[east]) | east_of(a, gap=80)
route(a.west -> api.west)
"#;
    let mut session = SceneSession::with_fonts(test_fonts());
    let eval = session.eval(EvalRequest {
        code: String::from(src),
        strict: false,
        lint: true,
        ..EvalRequest::default()
    });
    assert_eq!(eval.exit_code, ExitCode::Success);

    let filter_a = session
        .inspect(InspectRequest {
            lint: true,
            target: Some(String::from("a")),
            topic: None,
        })
        .expect("inspect target=a");
    let a_nodes: Vec<&str> = filter_a["nodes"]
        .as_array()
        .expect("nodes")
        .iter()
        .filter_map(|n| n["id"].as_str())
        .collect();
    assert_eq!(a_nodes, vec!["a"]);

    let a_targets: BTreeSet<&str> = filter_a["lint"]["errors"]
        .as_array()
        .expect("lint.errors")
        .iter()
        .filter_map(|d| d["target"].as_str())
        .collect();
    assert!(a_targets.contains("a"), "expected `a` in {a_targets:?}");
    assert!(
        a_targets.contains("a.west"),
        "expected `a.west` in {a_targets:?}"
    );
    assert!(
        !a_targets.iter().any(|t| t.starts_with("api")),
        "target=a must NOT match `api`: {a_targets:?}"
    );

    let filter_api = session
        .inspect(InspectRequest {
            lint: true,
            target: Some(String::from("api")),
            topic: None,
        })
        .expect("inspect target=api");
    let api_targets: BTreeSet<&str> = filter_api["lint"]["errors"]
        .as_array()
        .expect("lint.errors")
        .iter()
        .filter_map(|d| d["target"].as_str())
        .collect();
    assert!(
        api_targets.contains("api") && api_targets.contains("api.west"),
        "expected `api` and `api.west` in {api_targets:?}"
    );
    assert!(
        !api_targets.contains("a") && !api_targets.contains("a.west"),
        "target=api must NOT match `a`: {api_targets:?}"
    );
}

// ---------------------------------------------------------------------------
// 3. Exact MUS OVERCONSTRAINED Attribution (unconditional)
// ---------------------------------------------------------------------------

#[test]
fn mus_overconstrained_attribution_is_exact_and_single_line() {
    let mut session = SceneSession::with_fonts(test_fonts());
    let outcome = session.eval(EvalRequest {
        code: String::from(OVERCONSTRAINED_DISTRACTORS),
        strict: true,
        ..EvalRequest::default()
    });
    assert_eq!(outcome.exit_code, ExitCode::StrictLintFailure);
    assert_mus_exact_single_line(&outcome.json, &BTreeSet::from([5]));

    let zone_conflict = r#"pack("figure")
d = box("Unrelated Distractor") | north_of(z, gap=40)
z = zone("Zone", w=200) {
    x = box("X", w=120)
    y = box("Y", w=120) | east_of(x, gap=10)
}
"#;
    let zone_out = session.eval(EvalRequest {
        code: String::from(zone_conflict),
        strict: true,
        ..EvalRequest::default()
    });
    assert_eq!(zone_out.exit_code, ExitCode::StrictLintFailure);
    assert_mus_exact_single_line(&zone_out.json, &BTreeSet::from([3, 4, 5]));
}

// ---------------------------------------------------------------------------
// 4. Universal & Pack Lints End-to-End (unconditional)
// ---------------------------------------------------------------------------

#[test]
fn universal_and_pack_lints_end_to_end() {
    let fonts = test_fonts();

    // COLLISION
    let col = compile_source(COLLISION_SRC, &fonts, CompileConfig::default())
        .expect("collision returns CompileOutput");
    assert_eq!(col.exit_code(), ExitCode::StrictLintFailure);
    assert!(
        col.report
            .errors
            .iter()
            .any(|d| d.code == DiagnosticCode::Collision && d.severity == Severity::Error),
        "expected COLLISION error: {:?}",
        col.report.errors
    );

    // UNCONNECTED: missing node + disallowed port + ports=[]
    let unconn = compile_source(UNCONNECTED_SRC, &fonts, CompileConfig::default())
        .expect("unconnected returns CompileOutput");
    assert_eq!(unconn.exit_code(), ExitCode::StrictLintFailure);
    let unconn_targets: BTreeSet<&str> = unconn
        .report
        .errors
        .iter()
        .filter(|d| d.code == DiagnosticCode::Unconnected && d.severity == Severity::Error)
        .filter_map(|d| d.target.as_deref())
        .collect();
    assert!(
        unconn_targets.contains("ghost.west") && unconn_targets.contains("a.west"),
        "expected ghost.west and a.west UNCONNECTED: {unconn_targets:?}"
    );

    let empty_ports_src = r#"
pack("figure")
a = box("A", ports=[])
b = box("B") | east_of(a, gap=60)
route(a -> b)
"#;
    let empty_ports = compile_source(empty_ports_src, &fonts, CompileConfig::default())
        .expect("empty ports returns CompileOutput");
    assert_eq!(empty_ports.exit_code(), ExitCode::StrictLintFailure);
    assert!(empty_ports.report.errors.iter().any(|d| {
        d.code == DiagnosticCode::Unconnected
            && d.severity == Severity::Error
            && d.message.contains("ports=[]")
    }));

    // OVERFLOW
    let overflow = compile_source(OVERFLOW_SRC, &fonts, CompileConfig::default())
        .expect("overflow returns CompileOutput");
    assert_eq!(overflow.exit_code(), ExitCode::StrictLintFailure);
    assert!(overflow.report.errors.iter().any(|d| {
        d.code == DiagnosticCode::Overflow
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("narrow")
    }));

    // CLIPPING
    let clip_src = r#"
pack("figure")
canvas(w=80, h=60)
big = box("Wide Node Exceeding Tiny Canvas")
"#;
    let clip = compile_source(clip_src, &fonts, CompileConfig::default())
        .expect("clipping returns CompileOutput");
    assert_eq!(clip.exit_code(), ExitCode::StrictLintFailure);
    assert!(clip.report.errors.iter().any(|d| {
        d.code == DiagnosticCode::Clipping
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("big")
    }));

    // CROSSING (Layer 2 warning; exit 0)
    let cross_src = r#"
pack("figure")
a = box("A", w=60, h=40)
b = box("B", w=60, h=40) | east_of(a, gap=40) | north_of(a, gap=40)
c = box("C", w=60, h=40) | east_of(b, gap=40) | align_y(a)
d = box("D", w=60, h=40) | align_x(b) | south_of(a, gap=40)
route(a.east -> c.west, id="e_ac")
route(b.south -> d.north, id="e_bd")
"#;
    let cross =
        compile_source(cross_src, &fonts, CompileConfig::default()).expect("crossing compiles");
    assert!(cross.report.ok);
    assert_eq!(cross.exit_code(), ExitCode::Success);
    let crossing_warns: Vec<_> = cross
        .report
        .warnings
        .iter()
        .filter(|d| d.code == DiagnosticCode::Crossing && d.severity == Severity::Warning)
        .collect();
    assert_eq!(crossing_warns.len(), 2);
    for w in crossing_warns {
        assert_eq!(w.measured, Some(1.0));
    }

    // EVIDENCE_COMPLETENESS: degenerate flush route
    let flush_src = r#"
pack("figure")
a = box()
b = box() | east_of(a, flush=true)
arrow(a -> b)
"#;
    let flush = compile_source(flush_src, &fonts, CompileConfig::default())
        .expect("flush route returns CompileOutput");
    assert_eq!(flush.exit_code(), ExitCode::StrictLintFailure);
    assert!(flush.report.errors.iter().any(|d| {
        d.code == DiagnosticCode::EvidenceCompleteness
            && d.severity == Severity::Error
            && d.message.contains("degenerate unrenderable route")
    }));

    // EVIDENCE_COMPLETENESS: sub-cent route
    let subcent_src = r#"
pack("figure")
a = box()
b = box() | east_of(a, gap=0.004)
arrow(a -> b)
"#;
    let subcent = compile_source(subcent_src, &fonts, CompileConfig::default())
        .expect("sub-cent route returns CompileOutput");
    assert_eq!(subcent.exit_code(), ExitCode::StrictLintFailure);
    assert!(
        subcent.report.errors.iter().any(
            |d| d.code == DiagnosticCode::EvidenceCompleteness && d.severity == Severity::Error
        )
    );

    // EVIDENCE_COMPLETENESS: arrow-semantics warnings
    let arrow_src = r#"
pack("figure")
a = box("A")
b = box("B") | east_of(a, gap=64) | align_y(a)
c = box("C") | east_of(b, gap=64) | align_y(b)
d = box("D") | south_of(a, gap=64) | align_x(a)
arrow(a.east -> b.west, id="e_flow_unlabeled", role="flow")
arrow(b.east -> c.west, id="e_causal_bidir", role="causal", label="causes", bidirectional=true)
route(a.south -> d.north, id="e_assoc_unlabeled", role="assoc")
"#;
    let arrow_out = compile_source(arrow_src, &fonts, CompileConfig::default())
        .expect("arrow semantics compiles");
    assert!(arrow_out.report.ok);
    let arrow_warn_targets: Vec<Option<&str>> = arrow_out
        .report
        .warnings
        .iter()
        .filter(|d| d.code == DiagnosticCode::EvidenceCompleteness)
        .map(|d| d.target.as_deref())
        .collect();
    assert!(arrow_warn_targets.contains(&Some("e_flow_unlabeled")));
    assert!(arrow_warn_targets.contains(&Some("e_causal_bidir")));
    assert!(!arrow_warn_targets.contains(&Some("e_assoc_unlabeled")));

    // check_inventory_parity: clean match + missing/extra node + reversed edge
    let base =
        compile_source(CLEAN_V1, &fonts, CompileConfig::default()).expect("clean base compiles");
    let scene = base.scene.expect("scene present");
    let exact_nodes = BTreeSet::from([String::from("gw"), String::from("db")]);
    let exact_edges = vec![(String::from("gw"), String::from("db"))];
    assert!(
        check_inventory_parity(&exact_nodes, &exact_edges, &scene).is_empty(),
        "matching inventory must produce zero parity errors"
    );

    let mismatch_nodes = BTreeSet::from([String::from("gw"), String::from("ghost")]);
    let node_diags = check_inventory_parity(&mismatch_nodes, &exact_edges, &scene);
    assert!(node_diags.iter().any(|d| {
        d.code == DiagnosticCode::EvidenceCompleteness
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("ghost")
    }));
    assert!(node_diags.iter().any(|d| {
        d.code == DiagnosticCode::EvidenceCompleteness
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("db")
    }));

    let reversed_edges = vec![(String::from("db"), String::from("gw"))];
    let rev_diags = check_inventory_parity(&exact_nodes, &reversed_edges, &scene);
    assert!(rev_diags.iter().any(|d| {
        d.code == DiagnosticCode::EvidenceCompleteness
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("db -> gw")
    }));
    assert!(rev_diags.iter().any(|d| {
        d.code == DiagnosticCode::EvidenceCompleteness
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("gw -> db")
    }));
}

// ---------------------------------------------------------------------------
// 5–8. CLI Subprocess, Preflight, Exports & Live Stdio MCP (`cli` + `bundled-fonts`)
// ---------------------------------------------------------------------------

#[cfg(all(feature = "cli", feature = "bundled-fonts"))]
mod cli_tests {
    use std::collections::BTreeSet;
    use std::fs;
    use std::io::{BufRead, BufReader, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Output, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::{Value, json};

    use super::{
        CLEAN_V1, CLEAN_V2, COLLISION_SRC, OVERCONSTRAINED_DISTRACTORS, OVERFLOW_SRC,
        UNCONNECTED_SRC, assert_clean_silent_envelope, assert_mus_exact_single_line,
    };

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("sculta-2d-p21-{label}-{}-{id}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn write_file(&self, name: &str, contents: &str) -> PathBuf {
            let p = self.path.join(name);
            fs::write(&p, contents).expect("write fixture file");
            p
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn bin() -> &'static str {
        env!("CARGO_BIN_EXE_sculta-2d")
    }

    fn run_cli(args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
        let mut cmd = Command::new(bin());
        cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
        if stdin_bytes.is_some() {
            cmd.stdin(Stdio::piped());
        } else {
            cmd.stdin(Stdio::null());
        }
        let mut child = cmd.spawn().expect("spawn sculta-2d CLI");
        if let Some(bytes) = stdin_bytes {
            let mut stdin = child.stdin.take().expect("piped stdin");
            stdin.write_all(bytes).expect("write stdin");
        }
        child.wait_with_output().expect("wait for sculta-2d CLI")
    }

    fn png_ihdr_dims(bytes: &[u8]) -> (u32, u32) {
        assert!(bytes.len() >= 24, "PNG too short: {} bytes", bytes.len());
        assert_eq!(
            &bytes[..8],
            b"\x89PNG\r\n\x1a\n",
            "invalid PNG magic header"
        );
        assert_eq!(&bytes[12..16], b"IHDR", "missing PNG IHDR chunk");
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        (w, h)
    }

    fn decode_base64(input: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(input.len() * 3 / 4);
        let mut buf = 0_u32;
        let mut bits = 0_u8;
        for b in input.bytes() {
            let val = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
                other => panic!("invalid base64 byte: {other}"),
            };
            buf = (buf << 6) | u32::from(val);
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push(((buf >> bits) & 0xFF) as u8);
            }
        }
        out
    }

    fn is_lowercase_hex_color(s: &str) -> bool {
        s.len() == 7
            && s.starts_with('#')
            && s[1..]
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }

    #[test]
    fn cli_mus_overconstrained_attribution() {
        let dir = TempDirGuard::new("cli-mus");
        let file = dir.write_file("oc.sp", OVERCONSTRAINED_DISTRACTORS);
        let file_s = file.to_string_lossy();
        let out = run_cli(&["eval", &file_s], None);
        assert_eq!(out.status.code(), Some(3));
        let stderr = String::from_utf8_lossy(&out.stderr);
        let val: Value = serde_json::from_str(stderr.trim()).expect("stderr JSON");
        assert_mus_exact_single_line(&val, &BTreeSet::from([5]));
    }

    #[test]
    fn cli_exit_codes_0_1_2_3_and_stdin() {
        let dir = TempDirGuard::new("exit-codes");
        let clean = dir.write_file("clean.sp", CLEAN_V1);
        let clean_s = clean.to_string_lossy();

        // Exit 0: file eval, stdin eval, inspect --topic grammar, --help, --version
        let eval_file = run_cli(&["eval", &clean_s], None);
        assert_eq!(eval_file.status.code(), Some(0));
        let eval_file_json: Value =
            serde_json::from_slice(&eval_file.stdout).expect("eval file JSON");
        assert_clean_silent_envelope(&eval_file_json);

        let eval_stdin = run_cli(&["eval", "-"], Some(CLEAN_V1.as_bytes()));
        assert_eq!(eval_stdin.status.code(), Some(0));
        let eval_stdin_json: Value =
            serde_json::from_slice(&eval_stdin.stdout).expect("eval stdin JSON");
        assert_clean_silent_envelope(&eval_stdin_json);

        let topic_grammar = run_cli(&["inspect", "--topic", "grammar"], None);
        assert_eq!(topic_grammar.status.code(), Some(0));
        let grammar_json: Value =
            serde_json::from_slice(&topic_grammar.stdout).expect("grammar JSON");
        assert_eq!(grammar_json["topic"], "grammar");
        assert!(grammar_json["lexical_tokens"].as_u64().expect("tokens") < 250);
        let compact_grammar = serde_json::to_string(&grammar_json).expect("compact grammar JSON");
        assert!(
            super::count_lexical_tokens(&compact_grammar) < 250,
            "full CLI grammar topic payload must be < 250 lexical tokens"
        );

        assert_eq!(run_cli(&["--help"], None).status.code(), Some(0));
        assert_eq!(run_cli(&["--version"], None).status.code(), Some(0));

        // Exit 1: syntax error, Sub-Turing keywords, Phase 2.3 pack("arch")
        for (idx, bad_src) in [
            "a = box(\"unterminated",
            "for i = 1",
            "while true",
            "if a = 1",
            "pack(\"arch\")\na = box(\"Room\")",
        ]
        .iter()
        .enumerate()
        {
            let p = dir.write_file(&format!("exit1_{idx}.sp"), bad_src);
            let ps = p.to_string_lossy();
            let res = run_cli(&["eval", &ps], None);
            assert_eq!(
                res.status.code(),
                Some(1),
                "expected exit 1 for `{bad_src}`, stderr={}",
                String::from_utf8_lossy(&res.stderr)
            );
        }

        // Exit 2: CLI / I/O / preflight errors
        let missing = dir.path().join("does-not-exist.sp");
        let missing_s = missing.to_string_lossy();
        assert_eq!(run_cli(&["eval", &missing_s], None).status.code(), Some(2));
        assert_eq!(
            run_cli(&["--definitely-invalid-flag"], None).status.code(),
            Some(2)
        );
        assert_eq!(run_cli(&["inspect"], None).status.code(), Some(2));
        assert_eq!(
            run_cli(&["inspect", "--topic", "bogus"], None)
                .status
                .code(),
            Some(2)
        );

        let bad_ext = dir.path().join("out.pdf");
        let bad_ext_s = bad_ext.to_string_lossy();
        assert_eq!(
            run_cli(&["export", &clean_s, "--out", &bad_ext_s], None)
                .status
                .code(),
            Some(2)
        );

        let png_out = dir.path().join("zero.png");
        let png_out_s = png_out.to_string_lossy();
        assert_eq!(
            run_cli(
                &["export", &clean_s, "--out", &png_out_s, "--size", "0"],
                None
            )
            .status
            .code(),
            Some(2)
        );

        let missing_parent = dir.path().join("missing-parent").join("out.svg");
        let missing_parent_s = missing_parent.to_string_lossy();
        assert_eq!(
            run_cli(&["export", &clean_s, "--out", &missing_parent_s], None)
                .status
                .code(),
            Some(2)
        );

        // Exit 3: strict eval and export on OVERCONSTRAINED, COLLISION, UNCONNECTED, OVERFLOW
        for (name, src) in [
            ("overconstrained", OVERCONSTRAINED_DISTRACTORS),
            ("collision", COLLISION_SRC),
            ("unconnected", UNCONNECTED_SRC),
            ("overflow", OVERFLOW_SRC),
        ] {
            let p = dir.write_file(&format!("{name}.sp"), src);
            let ps = p.to_string_lossy();
            let ev = run_cli(&["eval", &ps], None);
            assert_eq!(ev.status.code(), Some(3), "strict eval {name} must exit 3");

            let out_svg = dir.path().join(format!("{name}.svg"));
            let out_svg_s = out_svg.to_string_lossy();
            let exp = run_cli(&["export", &ps, "--out", &out_svg_s], None);
            assert_eq!(exp.status.code(), Some(3), "export {name} must exit 3");
            assert!(
                !out_svg.exists(),
                "failing export must not write {name}.svg"
            );
        }
    }

    #[test]
    fn cli_preflight_zero_partial_files() {
        let dir = TempDirGuard::new("preflight-zero");
        let clean = dir.write_file("clean.sp", CLEAN_V1);
        let clean_s = clean.to_string_lossy();
        let out_dir = dir.path().join("out_mixed");
        fs::create_dir_all(&out_dir).expect("create out_mixed");

        let good_svg = out_dir.join("good.svg");
        let good_meta = out_dir.join("good.svg.sculta-meta.json");
        let bad_pdf = out_dir.join("bad.pdf");
        let mixed = run_cli(
            &[
                "export",
                &clean_s,
                "--out",
                &good_svg.to_string_lossy(),
                "--out",
                &bad_pdf.to_string_lossy(),
            ],
            None,
        );
        assert_eq!(mixed.status.code(), Some(2));
        assert!(!good_svg.exists());
        assert!(!good_meta.exists());
        assert!(!bad_pdf.exists());
        assert_eq!(
            fs::read_dir(&out_dir).expect("read out_mixed").count(),
            0,
            "mixed invalid export must leave zero files"
        );

        let fail_src = dir.write_file("fail.sp", COLLISION_SRC);
        let fail_s = fail_src.to_string_lossy();
        let fail_dir = dir.path().join("out_strict");
        fs::create_dir_all(&fail_dir).expect("create out_strict");
        let fail_svg = fail_dir.join("fail.svg");
        let fail_png = fail_dir.join("fail.png");
        let strict_res = run_cli(
            &[
                "export",
                &fail_s,
                "--out",
                &fail_svg.to_string_lossy(),
                "--out",
                &fail_png.to_string_lossy(),
            ],
            None,
        );
        assert_eq!(strict_res.status.code(), Some(3));
        assert_eq!(
            fs::read_dir(&fail_dir).expect("read out_strict").count(),
            0,
            "strict-failing export must leave zero files"
        );
    }

    #[test]
    fn cli_deterministic_svg_png_proof_and_sidecar_export() {
        let dir = TempDirGuard::new("deterministic-export");
        let src = dir.write_file("fig.sp", CLEAN_V1);
        let src_s = src.to_string_lossy();

        let dir_a = dir.path().join("a");
        let dir_b = dir.path().join("b");
        let dir_nometa = dir.path().join("nometa");
        fs::create_dir_all(&dir_a).expect("mkdir a");
        fs::create_dir_all(&dir_b).expect("mkdir b");
        fs::create_dir_all(&dir_nometa).expect("mkdir nometa");

        for target_dir in [&dir_a, &dir_b] {
            let res = run_cli(
                &[
                    "export",
                    &src_s,
                    "--out",
                    &target_dir.join("fig.svg").to_string_lossy(),
                    "--out",
                    &target_dir.join("fig.png").to_string_lossy(),
                    "--size",
                    "480",
                ],
                None,
            );
            assert_eq!(
                res.status.code(),
                Some(0),
                "export failed: {}",
                String::from_utf8_lossy(&res.stderr)
            );
        }

        let svg_a = fs::read(dir_a.join("fig.svg")).expect("read svg_a");
        let svg_b = fs::read(dir_b.join("fig.svg")).expect("read svg_b");
        assert_eq!(
            svg_a, svg_b,
            "SVG export must be byte-identical across runs"
        );

        let png_bytes = fs::read(dir_a.join("fig.png")).expect("read fig.png");
        let (w, h) = png_ihdr_dims(&png_bytes);
        assert!(w > 0 && h > 0, "PNG dimensions must be non-zero: {w}x{h}");

        for sidecar_name in ["fig.svg.sculta-meta.json", "fig.png.sculta-meta.json"] {
            let raw = fs::read_to_string(dir_a.join(sidecar_name)).expect("read sidecar");
            let meta: Value = serde_json::from_str(&raw).expect("parse sidecar JSON");
            assert_eq!(meta["schema_version"], "1.0");
            assert_eq!(meta["producer"]["tool"], "sculta-2d");
            let anchors = meta["semantic_anchors"]
                .as_object()
                .expect("semantic_anchors object");
            assert!(anchors.contains_key("gw") && anchors.contains_key("db"));
            let bg = meta["palette_tokens"]["background"]
                .as_str()
                .expect("palette_tokens.background string");
            assert!(
                is_lowercase_hex_color(bg),
                "background token must be lowercase #rrggbb: {bg}"
            );
            let safe_zones = meta["safe_zones"].as_array().expect("safe_zones array");
            assert!(
                safe_zones.iter().any(|z| z["name"] == "canvas_inner"),
                "expected canvas_inner safe zone: {safe_zones:?}"
            );
        }

        // --no-meta suppresses sidecars.
        let nometa = run_cli(
            &[
                "export",
                &src_s,
                "--out",
                &dir_nometa.join("fig.svg").to_string_lossy(),
                "--out",
                &dir_nometa.join("fig.png").to_string_lossy(),
                "--size",
                "320",
                "--no-meta",
            ],
            None,
        );
        assert_eq!(nometa.status.code(), Some(0));
        assert!(dir_nometa.join("fig.svg").is_file());
        assert!(dir_nometa.join("fig.png").is_file());
        assert!(!dir_nometa.join("fig.svg.sculta-meta.json").exists());
        assert!(!dir_nometa.join("fig.png.sculta-meta.json").exists());
    }

    #[cfg(unix)]
    #[test]
    fn cli_atomic_export_and_late_failure_safety() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let dir = TempDirGuard::new("atomic-export");
        let clean = dir.write_file("clean.sp", CLEAN_V1);
        let clean_s = clean.to_string_lossy();

        // 1. Pre-existing SVG + sidecar preserved when second target dir is read-only.
        let ro = dir.path().join("ro");
        fs::create_dir_all(&ro).expect("mkdir ro");
        fs::set_permissions(&ro, fs::Permissions::from_mode(0o555)).expect("chmod 555 ro");
        let a_svg = dir.path().join("a.svg");
        let a_meta = dir.path().join("a.svg.sculta-meta.json");
        fs::write(&a_svg, b"OLD_SVG").expect("write a.svg");
        fs::write(&a_meta, b"OLD_META").expect("write a.meta");

        let res_ro = run_cli(
            &[
                "export",
                &clean_s,
                "--out",
                &a_svg.to_string_lossy(),
                "--out",
                &ro.join("b.svg").to_string_lossy(),
            ],
            None,
        );
        assert_eq!(res_ro.status.code(), Some(2));
        assert_eq!(fs::read(&a_svg).expect("read a.svg"), b"OLD_SVG");
        assert_eq!(fs::read(&a_meta).expect("read a.meta"), b"OLD_META");
        assert_eq!(fs::read_dir(&ro).expect("read ro").count(), 0);

        // 2. Dangling symlink output leaves prior outputs untouched.
        let bad_link = dir.path().join("bad_link.svg");
        symlink(dir.path().join("missing/target.svg"), &bad_link).expect("symlink dangling");
        let res_link = run_cli(
            &[
                "export",
                &clean_s,
                "--out",
                &a_svg.to_string_lossy(),
                "--out",
                &bad_link.to_string_lossy(),
            ],
            None,
        );
        assert_eq!(res_link.status.code(), Some(2));
        assert_eq!(fs::read(&a_svg).expect("read a.svg"), b"OLD_SVG");
        assert_eq!(fs::read(&a_meta).expect("read a.meta"), b"OLD_META");

        // 3. Sidecar symlink pointing to SVG is rejected without overwriting SVG.
        let sym_svg = dir.path().join("sym.svg");
        let sym_meta = dir.path().join("sym.svg.sculta-meta.json");
        fs::write(&sym_svg, b"KEEP_SVG").expect("write sym.svg");
        symlink(&sym_svg, &sym_meta).expect("symlink sidecar->svg");
        let res_alias = run_cli(
            &["export", &clean_s, "--out", &sym_svg.to_string_lossy()],
            None,
        );
        assert_eq!(res_alias.status.code(), Some(2));
        assert_eq!(fs::read(&sym_svg).expect("read sym.svg"), b"KEEP_SVG");

        // 4. Late write failure (RLIMIT_FSIZE=128 with SIGXFSZ ignored) leaves zero truncated/temp files.
        let lim_fresh = dir.path().join("lim_fresh");
        let lim_existing = dir.path().join("lim_existing");
        fs::create_dir_all(&lim_fresh).expect("mkdir lim_fresh");
        fs::create_dir_all(&lim_existing).expect("mkdir lim_existing");
        let existing_svg = lim_existing.join("fig.svg");
        fs::write(&existing_svg, b"PRIOR_SVG").expect("write prior svg");

        let py_script = r#"
import resource, signal, subprocess, sys
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (128, 128))
p = subprocess.run([sys.argv[1], "export", sys.argv[2], "--out", sys.argv[3]], restore_signals=False)
sys.exit(p.returncode)
"#;
        let fresh_out = lim_fresh.join("fig.svg");
        let lim1 = Command::new("python3")
            .args([
                "-c",
                py_script,
                bin(),
                &clean_s,
                &fresh_out.to_string_lossy(),
            ])
            .output()
            .expect("run python3 rlimit fresh");
        assert_eq!(
            lim1.status.code(),
            Some(2),
            "rlimit fresh export must exit 2: stderr={}",
            String::from_utf8_lossy(&lim1.stderr)
        );
        assert_eq!(
            fs::read_dir(&lim_fresh).expect("read lim_fresh").count(),
            0,
            "rlimit failure must leave zero truncated or temp files"
        );

        let lim2 = Command::new("python3")
            .args([
                "-c",
                py_script,
                bin(),
                &clean_s,
                &existing_svg.to_string_lossy(),
            ])
            .output()
            .expect("run python3 rlimit existing");
        assert_eq!(
            lim2.status.code(),
            Some(2),
            "rlimit overwrite export must exit 2: stderr={}",
            String::from_utf8_lossy(&lim2.stderr)
        );
        assert_eq!(
            fs::read(&existing_svg).expect("read existing_svg"),
            b"PRIOR_SVG"
        );
        assert_eq!(
            fs::read_dir(&lim_existing)
                .expect("read lim_existing")
                .count(),
            1,
            "rlimit failure must leave only the untouched pre-existing file"
        );

        let _ = fs::set_permissions(&ro, fs::Permissions::from_mode(0o755));

        // 5. Private 0600 SVG + 0640 sidecar preserve modes after CLI export.
        let priv_svg = dir.path().join("priv.svg");
        let priv_meta = dir.path().join("priv.svg.sculta-meta.json");
        fs::write(&priv_svg, b"OLD_PRIV").expect("write priv svg");
        fs::write(&priv_meta, b"OLD_META").expect("write priv meta");
        fs::set_permissions(&priv_svg, fs::Permissions::from_mode(0o600)).expect("chmod 600");
        fs::set_permissions(&priv_meta, fs::Permissions::from_mode(0o640)).expect("chmod 640");
        let priv_res = run_cli(
            &["export", &clean_s, "--out", &priv_svg.to_string_lossy()],
            None,
        );
        assert_eq!(priv_res.status.code(), Some(0));
        assert_eq!(
            fs::symlink_metadata(&priv_svg)
                .expect("meta svg")
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        assert_eq!(
            fs::symlink_metadata(&priv_meta)
                .expect("meta sc")
                .permissions()
                .mode()
                & 0o777,
            0o640
        );

        // 6. Dotted edge ID (Challenger P2-A) is rejected at sema (exit 1).
        let dotted_src = dir.write_file(
            "dotted.sp",
            r#"
pack("figure")
a = box("Alpha", ports=[])
b = box("Beta") | east_of(a, gap=80) | align_y(a)
c = box("Gamma") | east_of(b, gap=80) | align_y(b)
arrow(a.east -> b.west, role="flow", label="bad")
arrow(b.east -> c.west, id="a.east", role="flow", label="ok")
"#,
        );
        let dotted_res = run_cli(&["eval", &dotted_src.to_string_lossy()], None);
        assert_eq!(dotted_res.status.code(), Some(1));

        // 7. macOS ACL & APFS NFC/NFD regressions.
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::fs::MetadataExt;

            struct AclGuard(PathBuf);
            impl Drop for AclGuard {
                fn drop(&mut self) {
                    let _ = Command::new("/bin/chmod")
                        .args(["-RN"])
                        .arg(&self.0)
                        .status();
                }
            }

            let acl_root = dir.path().join("acl");
            fs::create_dir_all(&acl_root).expect("mkdir acl");
            let _acl_guard = AclGuard(acl_root.clone());
            let user_out = Command::new("/usr/bin/id")
                .arg("-un")
                .output()
                .expect("id -un");
            let user = String::from_utf8_lossy(&user_out.stdout).trim().to_owned();

            // 7a. deny delete_child with and without RLIMIT_FSIZE=128 leaves zero files.
            let dc_dir = acl_root.join("dc");
            fs::create_dir_all(&dc_dir).expect("mkdir dc");
            assert!(
                Command::new("/bin/chmod")
                    .args(["+a", &format!("user:{user} deny delete_child")])
                    .arg(&dc_dir)
                    .status()
                    .expect("/bin/chmod +a")
                    .success()
            );
            let dc_out = dc_dir.join("fig.svg");
            let dc_plain = run_cli(
                &["export", &clean_s, "--out", &dc_out.to_string_lossy()],
                None,
            );
            assert_eq!(dc_plain.status.code(), Some(2));
            assert_eq!(fs::read_dir(&dc_dir).expect("read dc").count(), 0);

            let dc_lim = Command::new("python3")
                .args(["-c", py_script, bin(), &clean_s, &dc_out.to_string_lossy()])
                .output()
                .expect("run python3 acl rlimit");
            assert_eq!(dc_lim.status.code(), Some(2));
            assert_eq!(fs::read_dir(&dc_dir).expect("read dc").count(), 0);

            // 7b. deny delete on b.svg leaves originals untouched and nlink==1.
            let dd_dir = acl_root.join("dd");
            fs::create_dir_all(&dd_dir).expect("mkdir dd");
            let dd_a = dd_dir.join("a.svg");
            let dd_meta = dd_dir.join("a.svg.sculta-meta.json");
            let dd_b = dd_dir.join("b.svg");
            fs::write(&dd_a, b"ORIG_A").expect("write dd_a");
            fs::write(&dd_meta, b"ORIG_META").expect("write dd_meta");
            fs::write(&dd_b, b"ORIG_B").expect("write dd_b");
            assert!(
                Command::new("/bin/chmod")
                    .args(["+a", &format!("user:{user} deny delete")])
                    .arg(&dd_b)
                    .status()
                    .expect("/bin/chmod +a deny delete")
                    .success()
            );
            let dd_res = run_cli(
                &[
                    "export",
                    &clean_s,
                    "--out",
                    &dd_a.to_string_lossy(),
                    "--out",
                    &dd_b.to_string_lossy(),
                ],
                None,
            );
            assert_eq!(dd_res.status.code(), Some(2));
            assert_eq!(fs::read(&dd_a).expect("read dd_a"), b"ORIG_A");
            assert_eq!(fs::read(&dd_meta).expect("read dd_meta"), b"ORIG_META");
            assert_eq!(fs::read(&dd_b).expect("read dd_b"), b"ORIG_B");
            assert_eq!(fs::symlink_metadata(&dd_b).expect("meta dd_b").nlink(), 1);
            assert_eq!(fs::read_dir(&dd_dir).expect("read dd_dir").count(), 3);

            // 7c. Fresh NFC/NFD Unicode alias returns exit 2 and leaves dir empty.
            let nfc_dir = dir.path().join("nfc");
            fs::create_dir_all(&nfc_dir).expect("mkdir nfc");
            let nfc_res = run_cli(
                &[
                    "export",
                    &clean_s,
                    "--out",
                    &nfc_dir.join("caf\u{00e9}.svg").to_string_lossy(),
                    "--out",
                    &nfc_dir.join("cafe\u{0301}.svg").to_string_lossy(),
                ],
                None,
            );
            assert_eq!(nfc_res.status.code(), Some(2));
            assert_eq!(fs::read_dir(&nfc_dir).expect("read nfc").count(), 0);

            // 7d. Inherited deny delete ACL leaves zero staging files with or without RLIMIT_FSIZE=128.
            let ddi_dir = acl_root.join("ddi");
            fs::create_dir_all(&ddi_dir).expect("mkdir ddi");
            assert!(
                Command::new("/bin/chmod")
                    .args([
                        "+a",
                        &format!("user:{user} deny delete,file_inherit,only_inherit")
                    ])
                    .arg(&ddi_dir)
                    .status()
                    .expect("/bin/chmod +a ddi")
                    .success()
            );
            let ddi_out = ddi_dir.join("a.svg");
            let ddi_plain = run_cli(
                &["export", &clean_s, "--out", &ddi_out.to_string_lossy()],
                None,
            );
            assert_eq!(ddi_plain.status.code(), Some(2));
            assert_eq!(fs::read_dir(&ddi_dir).expect("read ddi").count(), 0);

            let ddi_lim = Command::new("python3")
                .args(["-c", py_script, bin(), &clean_s, &ddi_out.to_string_lossy()])
                .output()
                .expect("run python3 ddi rlimit");
            assert_eq!(ddi_lim.status.code(), Some(2));
            assert_eq!(fs::read_dir(&ddi_dir).expect("read ddi").count(), 0);

            // 7e. Inherited everyone allow read (alone & combined with deny delete) rejects cleanly.
            let rdi_dir = acl_root.join("rdi");
            fs::create_dir_all(&rdi_dir).expect("mkdir rdi");
            let rdi_svg = rdi_dir.join("a.svg");
            let rdi_meta = rdi_dir.join("a.svg.sculta-meta.json");
            fs::write(&rdi_svg, b"PRIV_A").expect("write rdi_svg");
            fs::write(&rdi_meta, b"PRIV_META").expect("write rdi_meta");
            fs::set_permissions(&rdi_svg, fs::Permissions::from_mode(0o600)).expect("chmod 600");
            fs::set_permissions(&rdi_meta, fs::Permissions::from_mode(0o640)).expect("chmod 640");
            assert!(
                Command::new("/bin/chmod")
                    .args(["+a", "group:everyone allow read,file_inherit,only_inherit"])
                    .arg(&rdi_dir)
                    .status()
                    .expect("/bin/chmod +a rdi")
                    .success()
            );
            let rdi_res = run_cli(
                &["export", &clean_s, "--out", &rdi_svg.to_string_lossy()],
                None,
            );
            assert_eq!(rdi_res.status.code(), Some(2));
            assert_eq!(fs::read(&rdi_svg).expect("read rdi_svg"), b"PRIV_A");
            assert_eq!(fs::read(&rdi_meta).expect("read rdi_meta"), b"PRIV_META");
            let rdi_ls = Command::new("/bin/ls")
                .args(["-le"])
                .arg(&rdi_svg)
                .output()
                .expect("/bin/ls -le rdi");
            assert!(!String::from_utf8_lossy(&rdi_ls.stdout).contains("everyone"));
            assert_eq!(fs::read_dir(&rdi_dir).expect("read rdi").count(), 2);

            assert!(
                Command::new("/bin/chmod")
                    .args([
                        "+a",
                        &format!("user:{user} deny delete,file_inherit,only_inherit")
                    ])
                    .arg(&rdi_dir)
                    .status()
                    .expect("/bin/chmod +a rdi combined")
                    .success()
            );
            let rdi_comb_lim = Command::new("python3")
                .args(["-c", py_script, bin(), &clean_s, &rdi_svg.to_string_lossy()])
                .output()
                .expect("run python3 rdi combined rlimit");
            assert_eq!(rdi_comb_lim.status.code(), Some(2));
            assert_eq!(fs::read(&rdi_svg).expect("read rdi_svg"), b"PRIV_A");
            assert_eq!(fs::read(&rdi_meta).expect("read rdi_meta"), b"PRIV_META");
            assert_eq!(fs::read_dir(&rdi_dir).expect("read rdi").count(), 2);
        }
    }

    #[test]
    fn cli_live_stdio_mcp_jsonrpc_roundtrip() {
        let dir = TempDirGuard::new("mcp-stdio");
        let png_path = dir.path().join("proof.png");
        let svg_path = dir.path().join("final.svg");
        let svg_meta_path = dir.path().join("final.svg.sculta-meta.json");

        let mut child = Command::new(bin())
            .args(["mcp", "--stdio"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn sculta-2d mcp --stdio");

        let mut stdin = child.stdin.take().expect("piped stdin");
        let mut stdout = BufReader::new(child.stdout.take().expect("piped stdout"));

        let mut send = |msg: &Value| {
            let line = serde_json::to_string(msg).expect("serialize JSON-RPC");
            writeln!(stdin, "{line}").expect("write JSON-RPC line");
            stdin.flush().expect("flush stdin");
        };
        let mut recv = || -> Value {
            let mut line = String::new();
            let n = stdout.read_line(&mut line).expect("read JSON-RPC response");
            assert!(n > 0, "unexpected EOF from MCP stdio server");
            serde_json::from_str(&line).expect("parse JSON-RPC response")
        };

        // initialize
        send(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize" }));
        let init = recv();
        assert_eq!(init["jsonrpc"], "2.0");
        assert_eq!(init["id"], 1);
        assert_eq!(init["result"]["serverInfo"]["name"], "sculta-2d");

        // notification (no response)
        send(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));

        // tools/list
        send(&json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }));
        let list = recv();
        assert_eq!(list["jsonrpc"], "2.0");
        assert_eq!(list["id"], 2);
        let tool_names: Vec<&str> = list["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert_eq!(tool_names, vec!["eval", "inspect", "tx", "export"]);

        // inspect topic
        send(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "inspect", "arguments": { "topic": "grammar" } }
        }));
        let grammar = recv();
        assert_eq!(grammar["result"]["isError"], false);
        let g_text = grammar["result"]["content"][0]["text"]
            .as_str()
            .expect("grammar text");
        let g_val: Value = serde_json::from_str(g_text).expect("grammar JSON");
        assert_eq!(g_val["topic"], "grammar");

        // eval with .png returns inline base64 image block
        send(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": CLEAN_V1,
                    "out": [png_path.to_string_lossy()],
                    "size": 320
                }
            }
        }));
        let eval_png = recv();
        assert_eq!(eval_png["result"]["isError"], false);
        let content = eval_png["result"]["content"]
            .as_array()
            .expect("content array");
        let img_block = content
            .iter()
            .find(|c| c["type"] == "image")
            .expect("inline image content block");
        assert_eq!(img_block["mimeType"], "image/png");
        let b64 = img_block["data"].as_str().expect("base64 image data");
        let decoded = decode_base64(b64);
        let (pw, ph) = png_ihdr_dims(&decoded);
        assert!(pw > 0 && ph > 0);
        assert!(png_path.is_file());

        // tx checkpoint -> eval v2 -> tx rollback
        send(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": { "name": "tx", "arguments": { "action": "checkpoint", "tag": "v1" } }
        }));
        assert_eq!(recv()["result"]["isError"], false);

        send(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": { "name": "eval", "arguments": { "code": CLEAN_V2 } }
        }));
        assert_eq!(recv()["result"]["isError"], false);

        send(&json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": { "name": "tx", "arguments": { "action": "rollback", "tag": "v1" } }
        }));
        assert_eq!(recv()["result"]["isError"], false);

        // inspect verifies rollback restored v1
        send(&json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": { "name": "inspect", "arguments": {} }
        }));
        let insp = recv();
        assert_eq!(insp["result"]["isError"], false);
        let insp_json: Value = serde_json::from_str(
            insp["result"]["content"][0]["text"]
                .as_str()
                .expect("inspect text"),
        )
        .expect("inspect JSON");
        assert_eq!(insp_json["theme"], "clean-light");
        assert_eq!(insp_json["nodes"].as_array().expect("nodes").len(), 2);
        let rev_v1 = insp_json["revision"].as_u64().expect("v1 revision");

        // Explicit null arguments are rejected without mutating or resetting state.
        send(&json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": { "name": "eval", "arguments": { "code": CLEAN_V2, "strict": null } }
        }));
        assert_eq!(recv()["result"]["isError"], true);

        send(&json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": { "name": "tx", "arguments": { "action": "reset", "tag": null } }
        }));
        assert_eq!(recv()["result"]["isError"], true);

        // Exit-2 write failure with strict=false preserves active scene and revision.
        #[cfg(unix)]
        let ro_guard = {
            use std::os::unix::fs::PermissionsExt;
            let ro = dir.path().join("ro");
            fs::create_dir_all(&ro).expect("mkdir ro");
            fs::set_permissions(&ro, fs::Permissions::from_mode(0o555)).expect("chmod 555 ro");
            send(&json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "eval",
                    "arguments": {
                        "code": CLEAN_V2,
                        "strict": false,
                        "out": [ro.join("blocked.svg").to_string_lossy()]
                    }
                }
            }));
            assert_eq!(recv()["result"]["isError"], true);
            ro
        };

        send(&json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": { "name": "inspect", "arguments": {} }
        }));
        let after_err = recv();
        assert_eq!(after_err["result"]["isError"], false);
        let after_err_json: Value = serde_json::from_str(
            after_err["result"]["content"][0]["text"]
                .as_str()
                .expect("inspect text"),
        )
        .expect("inspect JSON");
        assert_eq!(after_err_json["revision"].as_u64(), Some(rev_v1));
        assert_eq!(after_err_json["theme"], "clean-light");
        assert_eq!(after_err_json["nodes"].as_array().expect("nodes").len(), 2);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&ro_guard, fs::Permissions::from_mode(0o755));
        }

        // export current clean scene to svg + sidecar
        send(&json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "export",
                "arguments": { "path": svg_path.to_string_lossy() }
            }
        }));
        let exp = recv();
        assert_eq!(exp["result"]["isError"], false);
        assert!(svg_path.is_file());
        assert!(svg_meta_path.is_file());

        // Close stdin (EOF) and verify clean exit 0.
        drop(stdin);
        let status = child.wait().expect("wait MCP child");
        assert_eq!(status.code(), Some(0));
    }
}
