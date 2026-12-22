//! `Sculta-2D`: Sub-Turing constraint-driven 2D figures, plans, and diagrams.

/// Canonical tool identifier used across lint envelopes, sidecars, and MCP `initialize`.
pub const TOOL_NAME: &str = "sculta-2d";

pub mod arch;
pub mod ast;
pub mod cad2d;
pub mod compile;
pub mod figure;
pub mod lexer;
pub mod lint;
pub mod mcp;
pub mod parser;
pub mod plan;
pub mod sema;
pub mod session;
pub mod solver;
pub mod topics;
pub mod wire;

pub use arch::compile_arch;
pub use ast::ItemStmt;
pub use cad2d::compile_cad2d;
#[cfg(feature = "bundled-fonts")]
pub use compile::compile_source_bundled;
pub use compile::{
    CompileConfig, CompileError, CompileOutput, compile_source, compile_source_with_assets,
};
pub use lint::{check_arrow_semantics, check_inventory_parity, lint_figure_scene};
pub use mcp::Sculta2dMcp;
pub use parser::{ParseError, parse};
pub use plan::compile_plan;
pub use sema::{
    LayoutDir, LayoutDirective, LayoutMode, PackId, ResolvedDiagram, ResolvedItem, SemaError,
    analyze,
};
pub use session::{
    EvalOutcome, EvalRequest, ExportError, ExportOutcome, ExportRequest, InspectRequest,
    SceneSession, SceneState,
};
pub use solver::{
    SoftLayoutSeed, SoftSeedDir, SolvedLayout, SolverError, SolverInput, solve_layout,
    solve_layout_with_seed,
};
pub use topics::{AVAILABLE_TOPICS, grammar_text, topic_reference};
pub use wire::compile_wire;

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use sculta_core::lint::{DiagnosticCode, Severity};
    use sculta_core::mcp::ExitCode;
    use sculta_scene2d::{FontError, FontRegistry, ThemeId};

    use crate::{CompileConfig, CompileError, check_inventory_parity, compile_source};

    fn test_fonts() -> FontRegistry {
        FontRegistry::from_slices([
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf")
                .as_slice(),
        ])
    }

    #[test]
    fn clean_multi_zone_figure_compiles_deterministically() {
        let src = r#"
pack("figure")
units("px")
theme("clean-light")

zone_api = zone("API Tier", sublabel="edge-vpc") {
    gw = node("Gateway", sublabel="HTTPS :443")
    auth = box("Auth Service") | east_of(gw, gap=72) | align_y(gw)
}

zone_data = group("Data Tier") | south_of(zone_api, gap=64) {
    db = box("Primary DB", sublabel="pg17")
    callout("Read replica pending") | east_of(db, gap=48) | align_y(db)
}

arrow(gw.east -> auth.west, role="flow", label="verify")
route(auth.south -> db.north, role="flow", label="query")
"#;
        let fonts = test_fonts();
        let out_a = compile_source(src, &fonts, CompileConfig::default())
            .expect("clean multi-zone figure should compile");
        let out_b = compile_source(src, &fonts, CompileConfig::default())
            .expect("repeat compile should succeed");

        assert!(
            out_a.report.ok && out_a.report.is_clean(),
            "expected clean report, got errors={:?} warnings={:?}",
            out_a.report.errors,
            out_a.report.warnings
        );
        assert_eq!(out_a.exit_code(), ExitCode::Success);
        let scene_a = out_a.scene.expect("scene should be present");
        let scene_b = out_b.scene.expect("scene should be present");

        let svg_a = sculta_scene2d::render_svg(&scene_a);
        let svg_b = sculta_scene2d::render_svg(&scene_b);
        assert_eq!(svg_a, svg_b, "SVG output must be bit-identical");

        let meta = sculta_scene2d::build_sculta_meta(
            &scene_a,
            "0.1.0",
            "deadbeef",
            "diagram.svg",
            "svg",
            None,
        )
        .expect("sculta-meta should build");
        meta.validate().expect("sculta-meta should validate");
        assert_eq!(meta.semantic_anchors.len(), 6);
    }

    #[cfg(feature = "bundled-fonts")]
    #[test]
    fn bundled_fonts_compile_and_render_valid_png_proof() {
        let src = r#"
pack("figure")
units("px")
theme("clean-light")

a = box("Ingest")
b = box("Transform") | east_of(a, gap=72) | align_y(a)
arrow(a.east -> b.west, role="flow", label="stream")
"#;
        let out = crate::compile_source_bundled(src, CompileConfig::default())
            .expect("bundled compile should succeed");
        assert!(out.report.is_clean(), "report: {:?}", out.report);
        let scene = out.scene.expect("scene present");
        let (png, w, h) = sculta_scene2d::render_png_proof(&scene, &FontRegistry::bundled(), 480)
            .expect("PNG proof should render");
        assert!(w > 0 && h > 0);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn all_themes_and_units_compile_cleanly() {
        let fonts = test_fonts();
        for theme in ["clean-light", "clean-dark", "blueprint"] {
            for units in ["px", "pt"] {
                let src = format!(
                    r#"
pack("figure")
units("{units}")
theme("{theme}")

z = zone("Core") {{
    a = box("Alpha")
    b = node("Beta") | east_of(a, gap=64) | align_y(a)
}}
arrow(a.east -> b.west, role="flow", label="sync")
"#
                );
                let out = compile_source(&src, &fonts, CompileConfig::default())
                    .expect("theme/units compile should succeed");
                assert!(
                    out.report.is_clean(),
                    "theme={theme} units={units} expected clean report, got {:?}",
                    out.report
                );
                let scene = out.scene.expect("scene present");
                assert_eq!(
                    scene.theme,
                    ThemeId::parse_name(theme).expect("valid theme")
                );
                assert_eq!(scene.units, units);
            }
        }
    }

    #[test]
    fn overconstrained_attributes_exact_conflict_without_distractors() {
        let src = r#"
pack("figure")
d1 = box("Distractor One")
d2 = box("Distractor Two") | south_of(d1, gap=80)
a = box("Alpha")
b = box("Beta") | east_of(a, gap=20) | west_of(a, gap=20)
d3 = box("Distractor Three") | south_of(d2, gap=40)
"#;
        let out = compile_source(src, &test_fonts(), CompileConfig::default())
            .expect("overconstrained should return CompileOutput, not Err");
        assert!(out.scene.is_none());
        assert!(!out.report.ok);
        assert!(out.report.strict_failed);
        assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);

        let lines: BTreeSet<u32> = out
            .report
            .errors
            .iter()
            .filter(|d| d.code == DiagnosticCode::Overconstrained)
            .filter_map(|d| d.location.as_ref().and_then(|l| l.line))
            .collect();
        assert_eq!(
            lines,
            BTreeSet::from([6]),
            "expected only conflicting line 6, got errors={:?}",
            out.report.errors
        );
    }

    #[test]
    fn overflow_emitted_when_fixed_size_undersizes_label() {
        let src = r#"
pack("figure")
narrow = box("Very Long Service Name That Overflows", w=20)
"#;
        let out = compile_source(src, &test_fonts(), CompileConfig::default())
            .expect("overflow should still produce a CompileOutput");
        assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out.report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overflow
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("narrow")),
            "expected OVERFLOW error, got {:?}",
            out.report.errors
        );
    }

    #[test]
    fn unconnected_emitted_for_missing_node_and_disallowed_port() {
        let src = r#"
pack("figure")
a = box("Alpha", ports=[east])
b = box("Beta") | east_of(a, gap=60)
route(a.east -> ghost.west)
route(a.west -> b.west)
"#;
        let out = compile_source(src, &test_fonts(), CompileConfig::default())
            .expect("dangling endpoints must be UNCONNECTED lint errors, not SemaError");
        assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
        let targets: BTreeSet<&str> = out
            .report
            .errors
            .iter()
            .filter(|d| d.code == DiagnosticCode::Unconnected && d.severity == Severity::Error)
            .filter_map(|d| d.target.as_deref())
            .collect();
        assert!(
            targets.contains("ghost.west") && targets.contains("a.west"),
            "expected both ghost.west and a.west UNCONNECTED, got {targets:?}"
        );
    }

    #[test]
    fn clipping_emitted_for_tiny_explicit_canvas() {
        let src = r#"
pack("figure")
canvas(w=80, h=60)
big = box("Wide Node Label Exceeding Tiny Canvas")
"#;
        let out = compile_source(src, &test_fonts(), CompileConfig::default())
            .expect("clipping should produce CompileOutput");
        assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out.report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("big")),
            "expected CLIPPING error for big, got {:?}",
            out.report.errors
        );
    }

    #[test]
    fn crossing_warning_reports_exact_crossing_count() {
        let src = r#"
pack("figure")
a = box("A", w=60, h=40)
b = box("B", w=60, h=40) | east_of(a, gap=40) | north_of(a, gap=40)
c = box("C", w=60, h=40) | east_of(b, gap=40) | align_y(a)
d = box("D", w=60, h=40) | align_x(b) | south_of(a, gap=40)
route(a.east -> c.west, id="e_ac")
route(b.south -> d.north, id="e_bd")
"#;
        let out = compile_source(src, &test_fonts(), CompileConfig::default())
            .expect("crossing figure should compile");
        assert!(out.report.ok, "crossing is a warning, not an error");
        let crossings: Vec<_> = out
            .report
            .warnings
            .iter()
            .filter(|d| d.code == DiagnosticCode::Crossing && d.severity == Severity::Warning)
            .collect();
        assert_eq!(
            crossings.len(),
            2,
            "expected both crossing edges to warn, got {:?}",
            out.report.warnings
        );
        for diag in crossings {
            assert_eq!(diag.measured, Some(1.0));
        }
    }

    #[test]
    fn arrow_semantics_warnings_apply_only_to_flow_and_causal() {
        let src = r#"
pack("figure")
a = box("A")
b = box("B") | east_of(a, gap=64) | align_y(a)
c = box("C") | east_of(b, gap=64) | align_y(b)
d = box("D") | south_of(a, gap=64) | align_x(a)
arrow(a.east -> b.west, id="e_flow_unlabeled", role="flow")
arrow(b.east -> c.west, id="e_causal_bidir", role="causal", label="causes", bidirectional=true)
route(a.south -> d.north, id="e_assoc_unlabeled", role="assoc")
"#;
        let out = compile_source(src, &test_fonts(), CompileConfig::default())
            .expect("arrow semantics test should compile");
        assert!(out.report.ok);
        let warned_targets: Vec<Option<&str>> = out
            .report
            .warnings
            .iter()
            .filter(|d| d.code == DiagnosticCode::EvidenceCompleteness)
            .map(|d| d.target.as_deref())
            .collect();
        assert!(warned_targets.contains(&Some("e_flow_unlabeled")));
        assert!(warned_targets.contains(&Some("e_causal_bidir")));
        assert!(!warned_targets.contains(&Some("e_assoc_unlabeled")));
    }

    #[test]
    fn check_inventory_parity_detects_missing_extra_and_reversed_entries() {
        let src = r#"
pack("figure")
a = box("A")
b = box("B") | east_of(a, gap=64) | align_y(a)
route(a.east -> b.west)
"#;
        let out = compile_source(src, &test_fonts(), CompileConfig::default())
            .expect("base diagram should compile");
        let scene = out.scene.expect("scene present");

        // Missing declared node + extra hallucinated scene node.
        let mut declared_nodes = BTreeSet::from([String::from("a"), String::from("missing_node")]);
        let diags = check_inventory_parity(
            &declared_nodes,
            &[(String::from("a"), String::from("b"))],
            &scene,
        );
        assert!(diags.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("missing_node")
        }));
        assert!(diags.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("b")
        }));

        // Reversed declared edge (b -> a instead of a -> b).
        declared_nodes = BTreeSet::from([String::from("a"), String::from("b")]);
        let rev_diags = check_inventory_parity(
            &declared_nodes,
            &[(String::from("b"), String::from("a"))],
            &scene,
        );
        assert!(rev_diags.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("b -> a")
        }));
        assert!(rev_diags.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("a -> b")
        }));

        // Missing edge + extra edge.
        let diff_diags = check_inventory_parity(
            &declared_nodes,
            &[
                (String::from("a"), String::from("b")),
                (String::from("a"), String::from("b")),
            ],
            &scene,
        );
        assert!(diff_diags.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("a -> b")
        }));
    }

    #[test]
    fn sub_turing_keywords_rejected_at_parse_stage() {
        let fonts = test_fonts();
        for kw in ["for", "while", "if", "fn", "let"] {
            let src = format!("{kw} x = 1");
            let err = compile_source(&src, &fonts, CompileConfig::default())
                .expect_err("Sub-Turing keyword must fail parse");
            assert!(
                matches!(err, CompileError::Parse(_)),
                "keyword `{kw}` returned {err:?}"
            );
        }
    }

    #[test]
    fn empty_and_corrupt_font_registry_returns_font_error_without_panic() {
        let src = r#"
pack("figure")
a = box("Hello")
"#;
        let empty = FontRegistry::default();
        assert!(matches!(
            compile_source(src, &empty, CompileConfig::default()),
            Err(CompileError::Font(FontError::NoUsableFonts(_)))
        ));

        let corrupt = FontRegistry::from_slices([b"definitely-not-a-font".as_slice()]);
        assert!(matches!(
            compile_source(src, &corrupt, CompileConfig::default()),
            Err(CompileError::Font(FontError::NoUsableFonts(_)))
        ));
    }

    #[test]
    fn empty_ports_empty_fixed_box_and_whitespace_edge_label() {
        let fonts = test_fonts();
        let src_unconn = r#"
pack("figure")
a = box("A", ports=[])
b = box("B")
route(a -> b)
"#;
        let out_unconn = compile_source(src_unconn, &fonts, CompileConfig::default())
            .expect("empty ports should emit UNCONNECTED rather than sema error");
        assert!(out_unconn.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::Unconnected
                && d.severity == Severity::Error
                && d.message.contains("ports=[]")
        }));

        let src_small = r#"
pack("figure")
a = box("", w=24, h=24)
b = box("", w=24, h=24) | east_of(a, gap=40)
route(a -> b, label="   ")
"#;
        let out_small = compile_source(src_small, &fonts, CompileConfig::default())
            .expect("empty fixed box compiles cleanly");
        assert!(
            !out_small
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overflow),
            "empty fixed box must not trigger OVERFLOW: {:?}",
            out_small.report.errors
        );
        let scene = out_small.scene.expect("scene exists");
        assert!(
            scene.labels.is_empty(),
            "whitespace-only edge label must not emit a SceneLabel pill: {:?}",
            scene.labels
        );
    }

    #[test]
    fn synthetic_edge_skips_node_id_and_preserves_label_collision() {
        // Under Hanan A*, collinear middle node `edge_1` is routed around cleanly while
        // the synthetic edge skips the occupied node ID `edge_1` -> `edge_2`.
        let bypass_src = r#"
a=box(h=200)
edge_1=box("Middle",w=200,h=200)|east_of(a)
b=box(h=200)|east_of(edge_1)
arrow(a->b,label="X")
"#;
        let bypass_out = compile_source(bypass_src, &test_fonts(), CompileConfig::default())
            .expect("should compile with synthetic edge_2");
        assert_eq!(bypass_out.exit_code(), ExitCode::Success);
        let bypass_scene = bypass_out.scene.expect("scene should be present");
        assert!(
            bypass_scene.edges.iter().any(|e| e.id == "edge_2"),
            "expected synthetic edge_2, got {:?}",
            bypass_scene.edges.iter().map(|e| &e.id).collect::<Vec<_>>()
        );

        // When a label is forced onto node `edge_1` (every candidate slot falls inside `edge_1`),
        // synthetic edge ID `edge_2` must NOT falsely exempt `edge_1` from COLLISION.
        let collide_src = r#"
a=box("", w=20, h=20)
b=box("", w=20, h=20)|east_of(a, gap=40)|align_y(a)
edge_1=box("", w=500, h=500)|align_x(a)|align_y(a)
arrow(a.east->b.west, label="X")
"#;
        let out = compile_source(collide_src, &test_fonts(), CompileConfig::default())
            .expect("should compile with synthetic edge_2 and forced collision");
        assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
        let scene = out.scene.expect("scene should be present");
        assert!(
            scene.edges.iter().any(|e| e.id == "edge_2"),
            "expected synthetic edge_2, got {:?}",
            scene.edges.iter().map(|e| &e.id).collect::<Vec<_>>()
        );
        assert!(
            out.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::Collision
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("lbl_edge_2 <-> edge_1")
            }),
            "expected COLLISION error `lbl_edge_2 <-> edge_1`, got {:?}",
            out.report.errors
        );
    }

    #[test]
    fn degenerate_flush_route_fails_layer1_inventory_parity() {
        let src = r#"
a=box()
b=box()|east_of(a,flush=true)
arrow(a->b)
"#;
        let out = compile_source(src, &test_fonts(), CompileConfig::default())
            .expect("flush arrow should return CompileOutput");
        assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::EvidenceCompleteness
                    && d.severity == Severity::Error
                    && d.message.contains("degenerate unrenderable route")
            }),
            "expected degenerate route EvidenceCompleteness error, got {:?}",
            out.report.errors
        );
    }

    #[test]
    fn overconstrained_messages_are_distinct_single_line_and_actionable() {
        let src = r#"
z = zone("Zone", w=200) {
    a = box("A", w=120)
    b = box("B", w=120) | east_of(a, gap=10)
}
"#;
        let out = compile_source(src, &test_fonts(), CompileConfig::default())
            .expect("overconstrained zone should return CompileOutput");
        assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
        let msgs: Vec<&str> = out
            .report
            .errors
            .iter()
            .filter(|d| d.code == DiagnosticCode::Overconstrained)
            .map(|d| d.message.as_str())
            .collect();
        assert!(!msgs.is_empty(), "expected OVERCONSTRAINED diagnostics");
        let unique: BTreeSet<&str> = msgs.iter().copied().collect();
        assert_eq!(
            unique.len(),
            msgs.len(),
            "expected no byte-identical duplicate OVERCONSTRAINED messages: {msgs:#?}"
        );
        for msg in &msgs {
            assert!(
                !msg.contains('\n') && !msg.contains('\r') && !msg.contains('{'),
                "OVERCONSTRAINED message must be single-line with no block dump: {msg}"
            );
        }
        assert!(
            msgs.iter().any(|m| m.contains("fixed width")),
            "expected fixed width conflict description: {msgs:#?}"
        );
        assert!(
            msgs.iter().any(|m| m.contains("inside")),
            "expected inside conflict description: {msgs:#?}"
        );
        assert!(
            msgs.iter().any(|m| m.contains("east_of")),
            "expected east_of conflict description: {msgs:#?}"
        );
    }

    #[test]
    fn sublabel_only_and_narrow_wrap_compile_without_overflow() {
        let fonts = test_fonts();
        let src_sub = r#"a=box(sublabel="b", pad=0, h=14)"#;
        let out_sub = compile_source(src_sub, &fonts, CompileConfig::default())
            .expect("sublabel-only box should compile");
        assert!(
            !out_sub
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overflow),
            "sublabel-only h=14 pad=0 must not trigger OVERFLOW: {:?}",
            out_sub.report.errors
        );

        let src_wrap = r#"a=box(w=8, pad=0, label="iiiii", h=100)"#;
        let out_wrap = compile_source(src_wrap, &fonts, CompileConfig::default())
            .expect("narrow wrap box should compile");
        assert!(
            !out_wrap
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overflow),
            "narrow wrap w=8 pad=0 label=iiiii h=100 must not trigger OVERFLOW: {:?}",
            out_wrap.report.errors
        );
    }

    #[test]
    fn quantized_drawability_parity_catches_sub_cent_svg_collapse() {
        let fonts = test_fonts();
        for gap in ["0.001", "0.004"] {
            let src = format!(
                r#"
pack("figure")
a = box()
b = box() | east_of(a, gap={gap})
arrow(a -> b)
"#
            );
            let out = compile_source(&src, &fonts, CompileConfig::default())
                .expect("compiles with parity error");
            assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
            assert!(
                out.report
                    .errors
                    .iter()
                    .any(|d| d.code == DiagnosticCode::EvidenceCompleteness),
                "gap={gap} must fail quantized drawability parity: {:?}",
                out.report.errors
            );
        }

        let src_ok = r#"
pack("figure")
a = box()
b = box() | east_of(a, gap=0.01)
arrow(a -> b)
"#;
        let out_ok =
            compile_source(src_ok, &fonts, CompileConfig::default()).expect("gap=0.01 compiles");
        assert!(
            out_ok.report.ok,
            "gap=0.01 must stay clean: {:?}",
            out_ok.report.errors
        );
        let svg = sculta_scene2d::render_svg(out_ok.scene.as_ref().expect("scene exists"));
        assert!(
            svg.contains("d=\"M 72 40 L 72.01 40\""),
            "SVG path must have distinct endpoints: {svg}"
        );
    }

    #[test]
    fn flush_peer_last_derived_pad_bounds_and_unique_lbl_ids() {
        let fonts = test_fonts();
        let src_flush_last = r#"
pack("figure")
a = box()
b = box() | east_of(a) | align_top(a)
c = box(w=120) | east_of(a, flush=true) | align_top(a)
"#;
        let out = compile_source(src_flush_last, &fonts, CompileConfig::default())
            .expect("flush peer last compiles");
        assert!(
            out.report.ok,
            "flush-last peer must not collide: {:?}",
            out.report.errors
        );
        assert_eq!(out.exit_code(), ExitCode::Success);

        for pad in ["1000000000", "500000000"] {
            let src_pad = format!(
                r#"
pack("figure")
a = box("Hello", pad={pad})
"#
            );
            let err = compile_source(&src_pad, &fonts, CompileConfig::default())
                .expect_err("oversized derived pad must fail as SemaError");
            assert!(
                matches!(err, CompileError::Sema(_)),
                "pad={pad} must return CompileError::Sema, got {err:?}"
            );
        }

        let src_lbl = r#"
pack("figure")
lbl_e1 = box("X")
a = box("A") | east_of(lbl_e1)
b = box("B") | east_of(a)
route(a -> b, id="e1", label="go")
"#;
        let out_lbl = compile_source(src_lbl, &fonts, CompileConfig::default())
            .expect("lbl_e1 node + edge e1 compiles");
        assert!(
            out_lbl.report.ok,
            "expected clean compile: {:?}",
            out_lbl.report.errors
        );
        let scene = out_lbl.scene.expect("scene exists");
        assert_eq!(scene.labels.len(), 1);
        assert_ne!(
            scene.labels[0].id, "lbl_e1",
            "edge label ID must avoid colliding with user node lbl_e1"
        );
        let svg = sculta_scene2d::render_svg(&scene);
        assert_eq!(
            svg.matches("data-sculta-id=\"lbl_e1\"").count(),
            1,
            "data-sculta-id=\"lbl_e1\" must appear only once in SVG: {svg}"
        );
    }
}
