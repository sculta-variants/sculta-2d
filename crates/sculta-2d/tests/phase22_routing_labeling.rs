//! Phase 2.2 end-to-end integration tests for `sculta-2d`:
//! Hanan A* obstacle-avoiding routing, parallel bus bundling, hierarchical Sugiyama
//! layered auto-arrangement, `rstar` multi-slot edge-label placement, `FU-008`
//! end-to-end tree-chain peer staggering, dense 20/40-node latency & geometry checks,
//! and MCP/grammar/recipe budgets.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use sculta_2d::mcp::SCHEMA_TOKEN_BUDGET;
use sculta_2d::topics::{count_lexical_tokens, grammar_text, topic_reference};
use sculta_2d::{CompileConfig, Sculta2dMcp, compile_source};
use sculta_core::lint::{DiagnosticCode, Rect2D};
use sculta_core::mcp::{ExitCode, McpBackend, validate_tool_suite};
use sculta_scene2d::{FontRegistry, Scene2D};
use serde_json::Value;

const GEOM_EPS: f64 = 1e-3;

fn test_fonts() -> FontRegistry {
    FontRegistry::from_slices([
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf").as_slice(),
    ])
}

fn node_rect<'a>(scene: &'a Scene2D, id: &str) -> &'a Rect2D {
    &scene
        .nodes
        .iter()
        .find(|n| n.id == id)
        .unwrap_or_else(|| panic!("missing node `{id}`"))
        .rect
}

/// Returns `true` if the open segment `(p0, p1)` intersects the strict interior of `rect`
/// shrunk by `inset` on every side.
fn segment_pierces_rect_interior(p0: [f64; 2], p1: [f64; 2], rect: Rect2D, inset: f64) -> bool {
    let rx0 = rect.x0 + inset;
    let ry0 = rect.y0 + inset;
    let rx1 = rect.x1 - inset;
    let ry1 = rect.y1 - inset;
    if rx1 <= rx0 || ry1 <= ry0 {
        return false;
    }

    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let mut t_enter = 0.0_f64;
    let mut t_exit = 1.0_f64;

    if dx.abs() <= 1e-12 {
        if p0[0] <= rx0 || p0[0] >= rx1 {
            return false;
        }
    } else {
        let inv = 1.0 / dx;
        let t1 = (rx0 - p0[0]) * inv;
        let t2 = (rx1 - p0[0]) * inv;
        let (tmin, tmax) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        t_enter = t_enter.max(tmin);
        t_exit = t_exit.min(tmax);
        if t_enter >= t_exit {
            return false;
        }
    }

    if dy.abs() <= 1e-12 {
        if p0[1] <= ry0 || p0[1] >= ry1 {
            return false;
        }
    } else {
        let inv = 1.0 / dy;
        let t1 = (ry0 - p0[1]) * inv;
        let t2 = (ry1 - p0[1]) * inv;
        let (tmin, tmax) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        t_enter = t_enter.max(tmin);
        t_exit = t_exit.min(tmax);
        if t_enter >= t_exit {
            return false;
        }
    }

    t_exit > t_enter + 1e-6
}

fn assert_no_node_piercing_segments(scene: &Scene2D, label: &str) {
    let solid_nodes: Vec<(&str, Rect2D)> = scene
        .nodes
        .iter()
        .filter(|n| !n.kind.is_container())
        .map(|n| (n.id.as_str(), n.rect))
        .collect();

    for edge in &scene.edges {
        for win in edge.points.windows(2) {
            for &(node_id, rect) in &solid_nodes {
                if node_id == edge.source_id || node_id == edge.target_id {
                    continue;
                }
                assert!(
                    !segment_pierces_rect_interior(win[0], win[1], rect, 0.5),
                    "{label}: edge `{}` ({} -> {}) segment {:?}->{:?} pierces node `{node_id}` {:?}",
                    edge.id,
                    edge.source_id,
                    edge.target_id,
                    win[0],
                    win[1],
                    rect
                );
            }
        }
    }
}

/// Returns `true` if the closed segment `[p0, p1]` intersects the closed rectangle `rect`.
fn segment_intersects_rect(p0: [f64; 2], p1: [f64; 2], rect: Rect2D) -> bool {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let mut t_enter = 0.0_f64;
    let mut t_exit = 1.0_f64;

    if dx.abs() <= 1e-12 {
        if p0[0] < rect.x0 || p0[0] > rect.x1 {
            return false;
        }
    } else {
        let inv = 1.0 / dx;
        let t1 = (rect.x0 - p0[0]) * inv;
        let t2 = (rect.x1 - p0[0]) * inv;
        let (tmin, tmax) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        t_enter = t_enter.max(tmin);
        t_exit = t_exit.min(tmax);
        if t_enter > t_exit {
            return false;
        }
    }

    if dy.abs() <= 1e-12 {
        if p0[1] < rect.y0 || p0[1] > rect.y1 {
            return false;
        }
    } else {
        let inv = 1.0 / dy;
        let t1 = (rect.y0 - p0[1]) * inv;
        let t2 = (rect.y1 - p0[1]) * inv;
        let (tmin, tmax) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        t_enter = t_enter.max(tmin);
        t_exit = t_exit.min(tmax);
        if t_enter > t_exit {
            return false;
        }
    }

    t_exit >= t_enter
}

fn assert_no_label_foreign_edge_overlap(scene: &Scene2D, label: &str) {
    for lbl in &scene.labels {
        for edge in &scene.edges {
            if lbl.owner_id == edge.id {
                continue;
            }
            for win in edge.points.windows(2) {
                assert!(
                    !segment_intersects_rect(win[0], win[1], lbl.rect),
                    "{label}: label `{}` {:?} overlaps foreign edge `{}` segment {:?}->{:?}",
                    lbl.id,
                    lbl.rect,
                    edge.id,
                    win[0],
                    win[1]
                );
            }
        }
    }
}

fn assert_no_label_collisions(scene: &Scene2D, label: &str) {
    for i in 0..scene.labels.len() {
        for j in (i + 1)..scene.labels.len() {
            let area = scene.labels[i]
                .rect
                .intersection_area(&scene.labels[j].rect);
            assert!(
                area <= 0.5,
                "{label}: label `{}` overlaps label `{}` (area={area:.2}): {:?} vs {:?}",
                scene.labels[i].id,
                scene.labels[j].id,
                scene.labels[i].rect,
                scene.labels[j].rect
            );
        }
        for node in &scene.nodes {
            if node.kind.is_container() {
                continue;
            }
            let area = scene.labels[i].rect.intersection_area(&node.rect);
            assert!(
                area <= 0.5,
                "{label}: label `{}` overlaps solid node `{}` (area={area:.2}): {:?} vs {:?}",
                scene.labels[i].id,
                node.id,
                scene.labels[i].rect,
                node.rect
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Obstacle-Avoiding Routing End-to-End
// ---------------------------------------------------------------------------

#[test]
fn obstacle_avoiding_routing_bypasses_collinear_middle_node() {
    let src = r#"
pack("figure")
units("px")
theme("clean-light")

a = box("Alpha", w=90, h=48)
b = box("Blocker", w=120, h=64) | east_of(a, gap=56) | align_y(a)
c = box("Gamma", w=90, h=48) | east_of(b, gap=56) | align_y(a)

arrow(a.east -> c.west, id="bypass", role="flow", label="bypass")
"#;
    let out = compile_source(src, &test_fonts(), CompileConfig::default())
        .expect("collinear obstacle-avoiding figure compiles");
    assert_eq!(out.exit_code(), ExitCode::Success);
    assert!(
        out.report.is_clean(),
        "expected 0 errors and 0 warnings, got errors={:?} warnings={:?}",
        out.report.errors,
        out.report.warnings
    );

    let scene = out.scene.expect("scene present");
    let rect_b = *node_rect(&scene, "b");
    let edge = scene
        .edges
        .iter()
        .find(|e| e.id == "bypass")
        .expect("bypass edge present");
    assert!(
        edge.points.len() >= 4,
        "bypass route must detour around `b`, got {:?}",
        edge.points
    );
    for win in edge.points.windows(2) {
        assert!(
            !segment_pierces_rect_interior(win[0], win[1], rect_b, 0.0),
            "bypass segment {:?}->{:?} must not intersect `b` {:?}",
            win[0],
            win[1],
            rect_b
        );
    }
    assert_no_node_piercing_segments(&scene, "obstacle_bypass");
    assert_no_label_collisions(&scene, "obstacle_bypass");
}

// ---------------------------------------------------------------------------
// 2. Parallel Bus Bundling + Multi-Slot Labels
// ---------------------------------------------------------------------------

#[test]
fn parallel_bus_bundling_and_multi_slot_labels_separate_cleanly() {
    let src = r#"
pack("figure")
units("px")
theme("clean-light")

a = box("Producer", w=110, h=56)
b = box("Consumer", w=110, h=56) | east_of(a, gap=140) | align_y(a)

arrow(a.east -> b.west, id="e1", role="flow", label="control")
arrow(a.east -> b.west, id="e2", role="flow", label="payload")
arrow(a.east -> b.west, id="e3", role="flow", label="metrics")
"#;
    let out = compile_source(src, &test_fonts(), CompileConfig::default())
        .expect("parallel bus diagram compiles");
    assert_eq!(out.exit_code(), ExitCode::Success);
    assert!(
        out.report.is_clean(),
        "expected 0 errors and 0 warnings, got errors={:?} warnings={:?}",
        out.report.errors,
        out.report.warnings
    );

    let scene = out.scene.expect("scene present");
    assert_eq!(scene.edges.len(), 3);
    assert_eq!(scene.labels.len(), 3);

    // Extract the longest horizontal corridor Y coordinate for each parallel bus lane.
    let mut lane_ys: Vec<i64> = Vec::new();
    for edge in &scene.edges {
        let best_h_seg = edge
            .points
            .windows(2)
            .filter(|w| (w[0][1] - w[1][1]).abs() <= 1e-3)
            .max_by(|a, b| {
                let la = (a[1][0] - a[0][0]).abs();
                let lb = (b[1][0] - b[0][0]).abs();
                la.total_cmp(&lb)
            })
            .unwrap_or_else(|| {
                panic!(
                    "expected horizontal corridor segment on `{}`: {:?}",
                    edge.id, edge.points
                )
            });
        lane_ys.push((best_h_seg[0][1] * 100.0).round() as i64);
    }
    let unique_lanes: BTreeSet<i64> = lane_ys.iter().copied().collect();
    assert_eq!(
        unique_lanes.len(),
        3,
        "expected 3 distinct parallel bus corridor lanes, got lane_ys={lane_ys:?}"
    );
    let mut sorted_lanes: Vec<f64> = unique_lanes
        .into_iter()
        .map(|v| (v as f64) / 100.0)
        .collect();
    sorted_lanes.sort_by(f64::total_cmp);
    for win in sorted_lanes.windows(2) {
        assert!(
            win[1] - win[0] >= 4.0,
            "adjacent parallel bus lanes should have clear spacing: {sorted_lanes:?}"
        );
    }

    assert_no_node_piercing_segments(&scene, "parallel_bus");
    assert_no_label_collisions(&scene, "parallel_bus");
    assert_no_label_foreign_edge_overlap(&scene, "parallel_bus");

    // Also verify tight 3-lane bus at gap=72 (default layered rank_gap).
    let tight_src = r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")

client = box("Client")
api = box("API")
arrow(client -> api, id="e1", role="flow", label="control")
arrow(client -> api, id="e2", role="flow", label="telemetry")
arrow(client -> api, id="e3", role="flow", label="metrics")
"#;
    let tight = compile_source(tight_src, &test_fonts(), CompileConfig::default())
        .expect("tight 3-lane layered bus compiles");
    assert_eq!(tight.exit_code(), ExitCode::Success);
    assert!(
        tight.report.is_clean(),
        "tight 3-lane layered bus expected clean report, got errors={:?} warnings={:?}",
        tight.report.errors,
        tight.report.warnings
    );
    let tight_scene = tight.scene.expect("tight bus scene present");
    assert_no_node_piercing_segments(&tight_scene, "parallel_bus_gap72");
    assert_no_label_collisions(&tight_scene, "parallel_bus_gap72");
    assert_no_label_foreign_edge_overlap(&tight_scene, "parallel_bus_gap72");
}

// ---------------------------------------------------------------------------
// 3. `layout("layered")` (`lr`, `tb`, cycles, zoned architectures)
// ---------------------------------------------------------------------------

#[test]
fn layered_layout_dag_lr_and_tb_enforce_rank_monotonicity() {
    let fonts = test_fonts();

    let lr_src = r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr", rank_gap=76, node_gap=36)

src = node("Source")
m1 = box("Parse")
m2 = box("Validate")
sink = node("Persist")

arrow(src -> m1, role="flow", label="raw")
arrow(src -> m2, role="flow", label="schema")
arrow(m1 -> sink, role="flow", label="ast")
arrow(m2 -> sink, role="flow", label="checks")
"#;
    let lr =
        compile_source(lr_src, &fonts, CompileConfig::default()).expect("layered LR DAG compiles");
    assert_eq!(lr.exit_code(), ExitCode::Success);
    assert!(
        lr.report.is_clean(),
        "LR DAG expected clean report, got errors={:?} warnings={:?}",
        lr.report.errors,
        lr.report.warnings
    );
    let lr_scene = lr.scene.expect("LR scene");
    let r_src = node_rect(&lr_scene, "src");
    let r_m1 = node_rect(&lr_scene, "m1");
    let r_m2 = node_rect(&lr_scene, "m2");
    let r_sink = node_rect(&lr_scene, "sink");
    assert!(
        r_m1.x0 >= r_src.x1 + 76.0 - GEOM_EPS && r_m2.x0 >= r_src.x1 + 76.0 - GEOM_EPS,
        "LR rank 1 must sit east of rank 0: src={r_src:?} m1={r_m1:?} m2={r_m2:?}"
    );
    assert!(
        (r_m1.x0 - r_m2.x0).abs() <= GEOM_EPS,
        "same-rank nodes should align on leading edge: m1={r_m1:?} m2={r_m2:?}"
    );
    assert!(
        r_sink.x0 >= r_m1.x1.max(r_m2.x1) + 76.0 - GEOM_EPS,
        "LR rank 2 must sit east of rank 1: m1={r_m1:?} m2={r_m2:?} sink={r_sink:?}"
    );
    assert_no_node_piercing_segments(&lr_scene, "layered_lr_dag");
    assert_no_label_collisions(&lr_scene, "layered_lr_dag");

    let tb_src = r#"
pack("figure")
units("px")
theme("clean-dark")
layout("layered", dir="tb", rank_gap=68, node_gap=40)

src = node("Source")
m1 = box("Parse")
m2 = box("Validate")
sink = node("Persist")

arrow(src -> m1, role="flow", label="raw")
arrow(src -> m2, role="flow", label="schema")
arrow(m1 -> sink, role="flow", label="ast")
arrow(m2 -> sink, role="flow", label="checks")
"#;
    let tb =
        compile_source(tb_src, &fonts, CompileConfig::default()).expect("layered TB DAG compiles");
    assert_eq!(tb.exit_code(), ExitCode::Success);
    assert!(
        tb.report.is_clean(),
        "TB DAG expected clean report, got errors={:?} warnings={:?}",
        tb.report.errors,
        tb.report.warnings
    );
    let tb_scene = tb.scene.expect("TB scene");
    let t_src = node_rect(&tb_scene, "src");
    let t_m1 = node_rect(&tb_scene, "m1");
    let t_m2 = node_rect(&tb_scene, "m2");
    let t_sink = node_rect(&tb_scene, "sink");
    assert!(
        t_m1.y0 >= t_src.y1 + 68.0 - GEOM_EPS && t_m2.y0 >= t_src.y1 + 68.0 - GEOM_EPS,
        "TB rank 1 must sit south of rank 0: src={t_src:?} m1={t_m1:?} m2={t_m2:?}"
    );
    assert!(
        (t_m1.y0 - t_m2.y0).abs() <= GEOM_EPS,
        "TB same-rank nodes should align on top edge: m1={t_m1:?} m2={t_m2:?}"
    );
    assert!(
        t_sink.y0 >= t_m1.y1.max(t_m2.y1) + 68.0 - GEOM_EPS,
        "TB rank 2 must sit south of rank 1: m1={t_m1:?} m2={t_m2:?} sink={t_sink:?}"
    );
    assert_no_node_piercing_segments(&tb_scene, "layered_tb_dag");
    assert_no_label_collisions(&tb_scene, "layered_tb_dag");
}

#[test]
fn layered_layout_cyclic_graph_terminates_cleanly_without_collisions() {
    let src = r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")

a = box("Plan")
b = box("Execute")
c = box("Verify")
d = box("Archive")

arrow(a -> b, role="flow", label="dispatch")
arrow(b -> c, role="flow", label="evaluate")
arrow(c -> a, role="flow", label="retry")
arrow(c -> d, role="flow", label="commit")
"#;
    let fonts = test_fonts();
    let out_a = compile_source(src, &fonts, CompileConfig::default())
        .expect("cyclic layered graph compiles");
    let out_b = compile_source(src, &fonts, CompileConfig::default())
        .expect("repeat cyclic layered graph compiles");

    assert_eq!(out_a.exit_code(), ExitCode::Success);
    assert!(
        out_a.report.errors.is_empty(),
        "cyclic layered graph must have 0 errors, got {:?}",
        out_a.report.errors
    );
    let scene_a = out_a.scene.expect("scene A");
    let scene_b = out_b.scene.expect("scene B");
    assert_eq!(
        sculta_scene2d::render_svg(&scene_a),
        sculta_scene2d::render_svg(&scene_b),
        "cyclic layered graph SVG must be deterministic"
    );
    assert_no_node_piercing_segments(&scene_a, "layered_cyclic");
    assert_no_label_collisions(&scene_a, "layered_cyclic");
}

#[test]
fn layered_layout_zoned_architecture_scopes_hierarchically() {
    let src = r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr", rank_gap=72, node_gap=32)

edge_tier = zone("Edge Tier", sublabel="ingress") {
    cdn = node("CDN")
    gw = box("API Gateway")
}

core_tier = zone("Core Tier", sublabel="compute") {
    svc = box("Order Service")
    db = box("Ledger DB")
}

arrow(cdn -> gw, role="flow", label="tls")
arrow(gw -> svc, role="flow", label="grpc")
arrow(svc -> db, role="flow", label="sql")
"#;
    let out = compile_source(src, &test_fonts(), CompileConfig::default())
        .expect("zoned layered architecture compiles");
    assert_eq!(out.exit_code(), ExitCode::Success);
    assert!(
        out.report.is_clean(),
        "zoned layered architecture expected 0 errors and 0 warnings, got errors={:?} warnings={:?}",
        out.report.errors,
        out.report.warnings
    );

    let scene = out.scene.expect("scene present");
    let r_edge = node_rect(&scene, "edge_tier");
    let r_core = node_rect(&scene, "core_tier");
    let r_cdn = node_rect(&scene, "cdn");
    let r_gw = node_rect(&scene, "gw");
    let r_svc = node_rect(&scene, "svc");
    let r_db = node_rect(&scene, "db");

    assert!(
        r_core.x0 >= r_edge.x1 + 72.0 - GEOM_EPS,
        "core_tier should rank east of edge_tier: edge={r_edge:?} core={r_core:?}"
    );
    assert!(
        r_gw.x0 >= r_cdn.x1 + 72.0 - GEOM_EPS,
        "gw should rank east of cdn inside edge_tier: cdn={r_cdn:?} gw={r_gw:?}"
    );
    assert!(
        r_db.x0 >= r_svc.x1 + 72.0 - GEOM_EPS,
        "db should rank east of svc inside core_tier: svc={r_svc:?} db={r_db:?}"
    );
    assert_no_node_piercing_segments(&scene, "layered_zoned");
    assert_no_label_collisions(&scene, "layered_zoned");
}

// ---------------------------------------------------------------------------
// 4. `layout("layered")` + Explicit User Constraint Override
// ---------------------------------------------------------------------------

#[test]
fn layered_layout_respects_explicit_user_constraint_override_without_overconstrained() {
    let fonts = test_fonts();

    let pair_src = r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")

a = box("Alpha")
b = box("Beta") | west_of(a, gap=64)
arrow(a -> b, role="flow", label="override")
"#;
    let out = compile_source(pair_src, &fonts, CompileConfig::default())
        .expect("explicit override under layered layout compiles");
    assert_eq!(out.exit_code(), ExitCode::Success);
    assert!(
        out.report.errors.is_empty(),
        "explicit override must have 0 errors (no spurious OVERCONSTRAINED): {:?}",
        out.report.errors
    );
    assert!(
        !out.report
            .errors
            .iter()
            .any(|d| d.code == DiagnosticCode::Overconstrained),
        "soft layered seeding must never trigger OVERCONSTRAINED"
    );
    let scene = out.scene.expect("scene present");
    let ra = node_rect(&scene, "a");
    let rb = node_rect(&scene, "b");
    assert!(
        rb.x1 <= ra.x0 + GEOM_EPS,
        "explicit `b | west_of(a)` must win over `arrow(a -> b)`: a={ra:?} b={rb:?}"
    );

    let trio_src = r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")

a = box("Alpha")
b = box("Beta") | west_of(a, gap=64)
c = box("Gamma")
arrow(a -> b, role="flow", label="back")
arrow(a -> c, role="flow", label="forward")
"#;
    let trio = compile_source(trio_src, &fonts, CompileConfig::default())
        .expect("3-node override under layered layout compiles");
    assert_eq!(trio.exit_code(), ExitCode::Success);
    assert!(
        trio.report.is_clean(),
        "3-node override expected clean report, got errors={:?} warnings={:?}",
        trio.report.errors,
        trio.report.warnings
    );
    let trio_scene = trio.scene.expect("trio scene");
    let ta = node_rect(&trio_scene, "a");
    let tb = node_rect(&trio_scene, "b");
    let tc = node_rect(&trio_scene, "c");
    assert!(tb.x1 <= ta.x0 + GEOM_EPS, "b must stay west of a");
    assert!(tc.x0 >= ta.x1 + GEOM_EPS, "c must stay east of a");
}

#[test]
fn layered_layout_respects_hard_alignment_overrides_with_zero_collisions() {
    let fonts = test_fonts();
    let cases: &[(&str, &str)] = &[
        (
            "lr_align_x",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B") | align_x(a)
arrow(a -> b)
"#,
        ),
        (
            "lr_align_left",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B") | align_left(a)
arrow(a -> b)
"#,
        ),
        (
            "lr_align_right",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B") | align_right(a)
arrow(a -> b)
"#,
        ),
        (
            "lr_within_rank_align_y",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B")
c = box("C") | align_y(b)
arrow(a -> b)
arrow(a -> c)
"#,
        ),
        (
            "tb_align_y",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="tb")
a = box("A")
b = box("B") | align_y(a)
arrow(a -> b)
"#,
        ),
        (
            "tb_align_top",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="tb")
a = box("A")
b = box("B") | align_top(a)
arrow(a -> b)
"#,
        ),
        (
            "tb_within_rank_align_x",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="tb")
a = box("A")
b = box("B")
c = box("C") | align_x(b)
arrow(a -> b)
arrow(a -> c)
"#,
        ),
        (
            "lr_no_edge_align_y",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B") | align_y(a)
"#,
        ),
        (
            "lr_chain_align_x",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B")
c = box("C") | align_x(a)
arrow(a -> b)
arrow(b -> c)
"#,
        ),
        (
            "zoned_lr_align_x",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
z = zone("Zone") {
  a = box("A")
  b = box("B") | align_x(a)
  arrow(a -> b)
}
"#,
        ),
    ];

    for &(name, src) in cases {
        let out = compile_source(src, &fonts, CompileConfig::default())
            .unwrap_or_else(|e| panic!("{name} failed to compile: {e}"));
        assert_eq!(
            out.exit_code(),
            ExitCode::Success,
            "{name}: expected exit 0, got errors={:?} warnings={:?}",
            out.report.errors,
            out.report.warnings
        );
        assert!(
            out.report.errors.is_empty(),
            "{name}: expected 0 errors, got {:?}",
            out.report.errors
        );
        let scene = out.scene.expect("scene present");
        let ra = node_rect(&scene, "a");
        let rb = node_rect(&scene, "b");
        if name.ends_with("align_x") && !name.contains("chain") && !name.contains("within") {
            let diff = ((ra.x0 + ra.x1) - (rb.x0 + rb.x1)).abs();
            assert!(diff <= 1e-2, "{name}: align_x violated ({diff})");
        } else if name.ends_with("align_left") {
            assert!((ra.x0 - rb.x0).abs() <= 1e-2, "{name}: align_left violated");
        } else if name.ends_with("align_right") {
            assert!(
                (ra.x1 - rb.x1).abs() <= 1e-2,
                "{name}: align_right violated"
            );
        } else if name.ends_with("align_top") {
            assert!((ra.y0 - rb.y0).abs() <= 1e-2, "{name}: align_top violated");
        } else if name.ends_with("tb_align_y") || name.ends_with("no_edge_align_y") {
            let diff = ((ra.y0 + ra.y1) - (rb.y0 + rb.y1)).abs();
            assert!(diff <= 1e-2, "{name}: align_y violated ({diff})");
        } else if name == "lr_within_rank_align_y" {
            let rc = node_rect(&scene, "c");
            let diff = ((rb.y0 + rb.y1) - (rc.y0 + rc.y1)).abs();
            assert!(diff <= 1e-2, "{name}: align_y(b) violated ({diff})");
        } else if name == "tb_within_rank_align_x" {
            let rc = node_rect(&scene, "c");
            let diff = ((rb.x0 + rb.x1) - (rc.x0 + rc.x1)).abs();
            assert!(diff <= 1e-2, "{name}: align_x(b) violated ({diff})");
        } else if name == "lr_chain_align_x" {
            let rc = node_rect(&scene, "c");
            let diff = ((ra.x0 + ra.x1) - (rc.x0 + rc.x1)).abs();
            assert!(diff <= 1e-2, "{name}: chain align_x(a) violated ({diff})");
        }
        assert_no_node_piercing_segments(&scene, name);
        assert_no_label_collisions(&scene, name);
    }
}

#[test]
fn layered_layout_respects_mixed_directional_and_cross_rank_overrides() {
    let fonts = test_fonts();
    let cases: &[(&str, &str)] = &[
        (
            "critic_a_lr_north_align_x",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B") | north_of(a)
c = box("C") | align_x(b)
arrow(a -> b)
"#,
        ),
        (
            "critic_a_lr_connected",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B") | north_of(a)
c = box("C") | align_x(b)
arrow(a -> b)
arrow(c -> b)
"#,
        ),
        (
            "critic_a_tb_west_align_y",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="tb")
a = box("A")
b = box("B") | west_of(a)
c = box("C") | align_y(b)
arrow(a -> b)
"#,
        ),
        (
            "critic_b_opposing_cross_rank_align_y",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B")
c = box("C") | align_y(b)
d = box("D") | align_y(a)
arrow(a -> c)
arrow(b -> d)
"#,
        ),
        (
            "critic_c_east_of_gap20_squeeze",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B")
c = box("C") | east_of(a, gap=20)
arrow(a -> b)
arrow(b -> c)
"#,
        ),
        (
            "critic_c_var1_omitted_west_of_b",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B")
c = box("C") | west_of(b)
arrow(a -> b)
arrow(b -> c)
"#,
        ),
        (
            "critic_c_var2_north_no_edges",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B")
c = box("C") | north_of(a)
"#,
        ),
        (
            "challenger_p2b_tb_west_of",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="tb")
a = box("A")
b = box("B")
c = box("C") | west_of(a, gap=30)
"#,
        ),
        (
            "challenger_p2b_tb_east_of",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="tb")
a = box("A")
b = box("B")
c = box("C") | east_of(a, gap=30)
"#,
        ),
        (
            "challenger_p2b_omitted_c_a_b",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")
a = box("A")
b = box("B") | west_of(a, gap=30)
c = box("C")
arrow(c -> a)
arrow(a -> b)
"#,
        ),
        (
            "challenger_p2a_prime_tb",
            r#"
pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="tb")
a = box("A", w=98)
b = box("B", w=56)
c = box("C", w=96) | align_left(b)
d = box("D", w=89)
e = box("E", w=98) | align_x(a)
arrow(a -> c)
arrow(d -> e)
"#,
        ),
    ];

    for &(name, src) in cases {
        let out = compile_source(src, &fonts, CompileConfig::default())
            .unwrap_or_else(|e| panic!("{name} failed to compile: {e}"));
        assert_eq!(
            out.exit_code(),
            ExitCode::Success,
            "{name}: expected exit 0, got errors={:?} warnings={:?}",
            out.report.errors,
            out.report.warnings
        );
        assert!(
            out.report.errors.is_empty(),
            "{name}: expected 0 errors, got {:?}",
            out.report.errors
        );
        let scene = out.scene.expect("scene present");
        if name == "critic_c_east_of_gap20_squeeze" {
            let ra = node_rect(&scene, "a");
            let rc = node_rect(&scene, "c");
            assert!(
                ((rc.x0 - ra.x1) - 20.0).abs() <= 1e-2,
                "{name}: exact east_of gap=20 violated: a={ra:?} c={rc:?}"
            );
        }
        assert_no_node_piercing_segments(&scene, name);
        assert_no_label_collisions(&scene, name);
    }
}

// ---------------------------------------------------------------------------
// 5. `FU-008` End-to-End Tree-Chain Peer Staggering
// ---------------------------------------------------------------------------

#[test]
fn fu008_tree_chain_peer_stagger_compiles_cleanly_end_to_end() {
    let src = r#"
pack("figure")
units("px")
theme("clean-light")

hub = box("Hub")
p1 = box("Peer 1") | south_of(hub, gap=36) | align_x(hub)
p2 = box("Peer 2") | south_of(hub, gap=36) | align_x(hub)
q = box("Child Q") | south_of(p1, gap=36) | align_x(p1)
"#;
    let out = compile_source(src, &test_fonts(), CompileConfig::default())
        .expect("FU-008 tree-chain figure compiles");
    assert_eq!(out.exit_code(), ExitCode::Success);
    assert!(
        out.report.is_clean(),
        "FU-008 figure expected 0 errors and 0 warnings, got errors={:?} warnings={:?}",
        out.report.errors,
        out.report.warnings
    );

    let scene = out.scene.expect("scene present");
    let r_hub = node_rect(&scene, "hub");
    let r_p1 = node_rect(&scene, "p1");
    let r_q = node_rect(&scene, "q");
    let r_p2 = node_rect(&scene, "p2");

    assert!(r_p1.y0 >= r_hub.y1 + 36.0 - GEOM_EPS);
    assert!(r_q.y0 >= r_p1.y1 + 36.0 - GEOM_EPS);
    assert!(
        r_p2.y0 >= r_q.y1 - GEOM_EPS,
        "p2 must stagger past p1's descendant q without colliding: p1={r_p1:?} q={r_q:?} p2={r_p2:?}"
    );
}

// ---------------------------------------------------------------------------
// 6. Dense 20-Node and 40-Node Diagrams (Layered + Manual Grid + Timing)
// ---------------------------------------------------------------------------

fn build_dense_layered_dag(cols: usize, rows: usize) -> String {
    let mut src = String::from(
        "pack(\"figure\")\nunits(\"px\")\ntheme(\"clean-light\")\nlayout(\"layered\", dir=\"lr\", rank_gap=84, node_gap=32)\n\n",
    );
    for c in 0..cols {
        for r in 0..rows {
            let _ = writeln!(src, "n_{c}_{r} = box(\"S{c}.{r}\", w=92, h=40)");
        }
    }
    src.push('\n');
    for c in 0..(cols - 1) {
        for r in 0..rows {
            let _ = writeln!(
                src,
                "arrow(n_{c}_{r} -> n_{}_{r}, role=\"flow\", label=\"f{c}_{r}\")",
                c + 1
            );
            // Add controlled diagonal fan-out on even columns without creating cycles.
            if c % 2 == 0 && r + 1 < rows {
                let _ = writeln!(
                    src,
                    "route(n_{c}_{r} -> n_{}_{}, role=\"assoc\")",
                    c + 1,
                    r + 1
                );
            }
        }
    }
    src
}

fn build_dense_manual_grid(cols: usize, rows: usize) -> String {
    let mut src = String::from("pack(\"figure\")\nunits(\"px\")\ntheme(\"clean-light\")\n\n");
    for r in 0..rows {
        for c in 0..cols {
            let id = format!("g_{r}_{c}");
            let label = format!("N{r}.{c}");
            if r == 0 && c == 0 {
                let _ = writeln!(src, "{id} = box(\"{label}\", w=88, h=42)");
            } else if c == 0 {
                let _ = writeln!(
                    src,
                    "{id} = box(\"{label}\", w=88, h=42) | south_of(g_{}_0, gap=44) | align_left(g_{}_0)",
                    r - 1,
                    r - 1
                );
            } else {
                let _ = writeln!(
                    src,
                    "{id} = box(\"{label}\", w=88, h=42) | east_of(g_{r}_{}, gap=84) | align_y(g_{r}_{})",
                    c - 1,
                    c - 1
                );
            }
        }
    }
    src.push('\n');
    for r in 0..rows {
        for c in 0..(cols - 1) {
            let _ = writeln!(
                src,
                "arrow(g_{r}_{c}.east -> g_{r}_{}.west, role=\"flow\", label=\"e{r}_{c}\")",
                c + 1
            );
        }
    }
    for r in 0..(rows - 1) {
        let c_mid = cols / 2;
        let _ = writeln!(
            src,
            "route(g_{r}_{c_mid}.south -> g_{}_{c_mid}.north, role=\"assoc\")",
            r + 1
        );
    }
    src
}

fn verify_dense_diagram(name: &str, src: &str, expected_nodes: usize, fonts: &FontRegistry) {
    let out = compile_source(src, fonts, CompileConfig::default())
        .unwrap_or_else(|e| panic!("{name} failed to compile: {e}"));
    assert_eq!(
        out.exit_code(),
        ExitCode::Success,
        "{name} must succeed; errors={:?}",
        out.report.errors
    );
    assert!(
        out.report.errors.is_empty(),
        "{name} must have 0 errors, got {:?}",
        out.report.errors
    );
    let scene = out.scene.expect("dense scene present");
    assert_eq!(scene.nodes.len(), expected_nodes);
    assert_no_node_piercing_segments(&scene, name);
    assert_no_label_collisions(&scene, name);
}

#[test]
fn dense_20_and_40_node_diagrams_compile_with_zero_errors_piercing_or_label_collisions() {
    let fonts = test_fonts();

    let layered_20 = build_dense_layered_dag(5, 4);
    let manual_20 = build_dense_manual_grid(5, 4);
    let layered_40 = build_dense_layered_dag(8, 5);
    let manual_40 = build_dense_manual_grid(8, 5);

    verify_dense_diagram("layered_20", &layered_20, 20, &fonts);
    verify_dense_diagram("manual_20", &manual_20, 20, &fonts);
    verify_dense_diagram("layered_40", &layered_40, 40, &fonts);
    verify_dense_diagram("manual_40", &manual_40, 40, &fonts);
}

fn build_dense_layered_with_pipes(
    cols: usize,
    rows: usize,
    pipe_cols: &[usize],
    pipe_rows: usize,
) -> String {
    let mut src = build_dense_layered_dag(cols, rows);
    for &c in pipe_cols {
        for r in 0..pipe_rows {
            let decl = format!("n_{c}_{r} = box(\"S{c}.{r}\", w=92, h=40)");
            assert!(src.contains(&decl), "missing decl {decl}");
            src = src.replace(&decl, &format!("{decl} | east_of(n_{}_{r}, gap=20)", c - 2));
        }
    }
    src
}

fn build_layered_20_zoned_conflict() -> String {
    let mut src = String::from(
        "pack(\"figure\")\nunits(\"px\")\ntheme(\"clean-light\")\nlayout(\"layered\", dir=\"lr\", rank_gap=84, node_gap=32)\n\n",
    );
    src.push_str("z1 = zone(\"Conflicting\") {\n");
    for c in 0..4 {
        for r in 0..4 {
            if c == 2 && r < 2 {
                let _ = writeln!(
                    src,
                    "  a_{c}_{r} = box(\"A{c}.{r}\", w=88, h=40) | east_of(a_0_{r}, gap=20)"
                );
            } else {
                let _ = writeln!(src, "  a_{c}_{r} = box(\"A{c}.{r}\", w=88, h=40)");
            }
        }
    }
    for c in 0..3 {
        for r in 0..4 {
            let _ = writeln!(src, "  arrow(a_{c}_{r} -> a_{}_{r}, role=\"flow\")", c + 1);
        }
    }
    src.push_str("}\n\nz2 = zone(\"Clean\") {\n");
    src.push_str("  p = box(\"P\", w=80, h=40)\n");
    src.push_str("  q = box(\"Q\", w=80, h=40)\n");
    src.push_str("  r = box(\"R\", w=80, h=40)\n");
    src.push_str("  arrow(p -> q, role=\"flow\")\n");
    src.push_str("  arrow(q -> r, role=\"flow\")\n");
    src.push_str("}\n");
    src
}

#[test]
fn challenger_p2c_9node_repro_svg_is_byte_identical_across_40_runs() {
    let fonts = test_fonts();
    let src = r#"
pack("figure")
units("px")
layout("layered", dir="lr")
n0 = box("N0", w=61, h=41)
n1 = box("N1", w=54, h=51)
n2 = box("N2", w=74, h=48) | east_of(n1, gap=28)
n3 = box("N3", w=90, h=42)
n4 = box("N4", w=63, h=50)
n5 = box("N5", w=55, h=44)
n6 = box("N6", w=100, h=48)
n7 = box("N7", w=98, h=51)
n8 = box("N8", w=48, h=56)
arrow(n0 -> n3)
arrow(n6 -> n7, label="l1")
arrow(n3 -> n6)
arrow(n7 -> n8)
arrow(n2 -> n8, label="l4")
"#;
    let first = compile_source(src, &fonts, CompileConfig::default()).expect("first compile");
    assert_eq!(first.exit_code(), ExitCode::Success);
    assert!(first.report.errors.is_empty(), "{:?}", first.report.errors);
    let first_svg = sculta_scene2d::render_svg(first.scene.as_ref().expect("scene"));

    for run in 1..40 {
        let out = compile_source(src, &fonts, CompileConfig::default())
            .unwrap_or_else(|e| panic!("run {run} compile failed: {e}"));
        assert_eq!(out.exit_code(), ExitCode::Success);
        let svg = sculta_scene2d::render_svg(out.scene.as_ref().expect("scene"));
        assert_eq!(svg, first_svg, "SVG bytes diverged on run {run}");
    }
}

fn build_zoned_four_cols_4pipes() -> String {
    let flat = build_dense_layered_with_pipes(4, 10, &[2, 3], 2);
    let (head, body) = flat.split_once("\n\n").expect("split header/body");
    let clean = build_layered_20_zoned_conflict();
    let (_, z2) = clean.split_once("z2 = ").expect("split clean z2");
    format!("{head}\n\nz1 = zone(\"Conflicting\") {{\n{body}}}\n\nz2 = {z2}")
}

#[test]
fn layer2_incremental_repair_12node_fixture_is_byte_identical_across_20_runs() {
    let fonts = test_fonts();
    let src = build_dense_layered_with_pipes(4, 3, &[2], 2);
    let first = compile_source(&src, &fonts, CompileConfig::default()).expect("first compile");
    assert_eq!(first.exit_code(), ExitCode::Success);
    assert!(first.report.errors.is_empty(), "{:?}", first.report.errors);
    let first_scene = first.scene.as_ref().expect("scene");
    for r in 0..2 {
        let ra = node_rect(first_scene, &format!("n_0_{r}"));
        let rc = node_rect(first_scene, &format!("n_2_{r}"));
        assert!(
            ((rc.x0 - ra.x1) - 20.0).abs() <= 1e-2,
            "exact east_of gap=20 violated for r={r}: {ra:?} -> {rc:?}"
        );
    }
    let first_svg = sculta_scene2d::render_svg(first_scene);

    for run in 1..20 {
        let out = compile_source(&src, &fonts, CompileConfig::default())
            .unwrap_or_else(|e| panic!("run {run} compile failed: {e}"));
        assert_eq!(out.exit_code(), ExitCode::Success);
        let svg = sculta_scene2d::render_svg(out.scene.as_ref().expect("scene"));
        assert_eq!(svg, first_svg, "SVG bytes diverged on run {run}");
    }
}

#[test]
fn layered_20_zoned_conflict_is_byte_identical_across_20_runs() {
    let fonts = test_fonts();
    let src = build_layered_20_zoned_conflict();
    let first = compile_source(&src, &fonts, CompileConfig::default()).expect("first compile");
    assert_eq!(first.exit_code(), ExitCode::Success);
    assert!(first.report.errors.is_empty(), "{:?}", first.report.errors);
    let first_svg = sculta_scene2d::render_svg(first.scene.as_ref().expect("scene"));
    for run in 1..20 {
        let out = compile_source(&src, &fonts, CompileConfig::default())
            .unwrap_or_else(|e| panic!("run {run} compile failed: {e}"));
        assert_eq!(out.exit_code(), ExitCode::Success);
        let svg = sculta_scene2d::render_svg(out.scene.as_ref().expect("scene"));
        assert_eq!(svg, first_svg, "SVG bytes diverged on run {run}");
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn dense_20_and_40_node_warm_render_and_lint_latency_report() {
    use std::time::Instant;

    let fonts = test_fonts();
    let cases = [
        ("layered_20", build_dense_layered_dag(5, 4)),
        (
            "four_cols_4pipes",
            build_dense_layered_with_pipes(4, 10, &[2, 3], 2),
        ),
        (
            "four_cols_10pipes",
            build_dense_layered_with_pipes(4, 10, &[2, 3], 5),
        ),
        (
            "four_cols_20pipes",
            build_dense_layered_with_pipes(4, 10, &[2, 3], 10),
        ),
        ("manual_20", build_dense_manual_grid(5, 4)),
        ("layered_40", build_dense_layered_dag(8, 5)),
        ("manual_40", build_dense_manual_grid(8, 5)),
        (
            "layered_40_4pipes",
            build_dense_layered_with_pipes(8, 5, &[2, 5], 2),
        ),
        (
            "layered_40_2pipes_4x10",
            build_dense_layered_with_pipes(4, 10, &[2], 2),
        ),
        (
            "layered_40_15pipes",
            build_dense_layered_with_pipes(8, 5, &[2, 4, 6], 5),
        ),
        (
            "layered_20_zoned_conflict",
            build_layered_20_zoned_conflict(),
        ),
        ("zoned_four_cols_4pipes", build_zoned_four_cols_4pipes()),
    ];

    let mut medians: BTreeMap<&str, f64> = BTreeMap::new();
    for (name, src) in &cases {
        // Warmup run
        let warm = compile_source(src, &fonts, CompileConfig::default()).expect("warmup compile");
        assert!(
            warm.report.errors.is_empty(),
            "{name} warmup errors: {:?}",
            warm.report.errors
        );
        let warm_scene = warm.scene.as_ref().expect("warmup scene");
        let pipe_checks: &[(&[usize], usize)] = match *name {
            "layered_40_4pipes" => &[(&[2, 5], 2)],
            "layered_40_2pipes_4x10" => &[(&[2], 2)],
            "four_cols_4pipes" | "zoned_four_cols_4pipes" => &[(&[2, 3], 2)],
            "four_cols_10pipes" => &[(&[2, 3], 5)],
            "four_cols_20pipes" => &[(&[2, 3], 10)],
            _ => &[],
        };
        for &(cols, rows) in pipe_checks {
            for &c in cols {
                for r in 0..rows {
                    let ra = node_rect(warm_scene, &format!("n_{}_{r}", c - 2));
                    let rc = node_rect(warm_scene, &format!("n_{c}_{r}"));
                    assert!(
                        ((rc.x0 - ra.x1) - 20.0).abs() <= 1e-2,
                        "{name}: exact east_of gap=20 violated for c={c} r={r}: {ra:?} -> {rc:?}"
                    );
                }
            }
        }
        if *name == "zoned_four_cols_4pipes" {
            let rp = node_rect(warm_scene, "p");
            let rq = node_rect(warm_scene, "q");
            let rr = node_rect(warm_scene, "r");
            assert!(
                ((rq.x0 - rp.x1) - 84.0).abs() <= 1e-2
                    && ((rr.x0 - rq.x1) - 84.0).abs() <= 1e-2
                    && (rp.y0 - rq.y0).abs() <= 1e-2
                    && (rq.y0 - rr.y0).abs() <= 1e-2,
                "{name}: clean zone z2 lost layered 84px spacing: p={rp:?} q={rq:?} r={rr:?}"
            );
        }
        let warm_svg = sculta_scene2d::render_svg(warm_scene);
        assert!(!warm_svg.is_empty());

        let mut samples_ms: Vec<f64> = Vec::with_capacity(5);
        for run in 0..5 {
            let t0 = Instant::now();
            let out = compile_source(src, &fonts, CompileConfig::default()).expect("timed compile");
            assert!(out.report.errors.is_empty());
            let svg = sculta_scene2d::render_svg(out.scene.as_ref().expect("timed scene"));
            assert_eq!(svg, warm_svg, "{name} SVG diverged on timed run {run}");
            std::hint::black_box(svg.len());
            samples_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
        samples_ms.sort_by(f64::total_cmp);
        let median_ms = samples_ms[samples_ms.len() / 2];
        medians.insert(*name, median_ms);
        println!(
            "phase22_perf {name}: median={median_ms:.2}ms samples={:?}",
            samples_ms
                .iter()
                .map(|v| format!("{v:.2}"))
                .collect::<Vec<_>>()
        );
    }

    #[cfg(not(debug_assertions))]
    for (name, median_ms) in &medians {
        assert!(
            *median_ms < 50.0,
            "warm --release render+lint latency for {name} was {median_ms:.2} ms (budget < 50 ms)"
        );
    }
}

// ---------------------------------------------------------------------------
// 7. MCP Schema, Grammar Token Budgets & All 4 Recipes
// ---------------------------------------------------------------------------

#[test]
fn phase22_mcp_schema_grammar_and_four_recipes_within_budgets() {
    let fonts = test_fonts();
    let mcp = Sculta2dMcp::with_fonts(fonts.clone());
    let tools = mcp.tools();
    let mcp_tokens = validate_tool_suite(&tools, SCHEMA_TOKEN_BUDGET)
        .expect("4-tool MCP schema must remain within 950 token budget");
    assert!(
        mcp_tokens <= 516,
        "MCP schema tokens ({mcp_tokens}) must stay <= 516 baseline"
    );

    let ebnf = grammar_text();
    let ebnf_tokens = count_lexical_tokens(ebnf);
    assert!(
        ebnf_tokens < 250,
        "grammar EBNF tokens ({ebnf_tokens}) must stay < 250"
    );
    let grammar_payload = topic_reference("grammar").expect("grammar topic");
    let grammar_json = serde_json::to_string(&grammar_payload).expect("serialize grammar JSON");
    let full_json_tokens = count_lexical_tokens(&grammar_json);
    assert!(
        full_json_tokens < 250,
        "full grammar topic JSON tokens ({full_json_tokens}) must stay < 250"
    );

    let recipes_val = topic_reference("recipes").expect("recipes topic");
    let recipes = recipes_val["recipes"].as_array().expect("recipes array");
    assert_eq!(recipes.len(), 4, "expected 4 clean recipes in Phase 2.2");
    assert!(
        recipes
            .iter()
            .any(|r| r["name"] == Value::String(String::from("layered-auto-arranged-dag"))),
        "missing layered-auto-arranged-dag recipe"
    );

    for recipe in recipes {
        let name = recipe["name"].as_str().expect("recipe name");
        let code = recipe["code"].as_str().expect("recipe code");
        let out = compile_source(code, &fonts, CompileConfig::default())
            .unwrap_or_else(|e| panic!("recipe `{name}` failed: {e}"));
        assert!(
            out.report.is_clean(),
            "recipe `{name}` must have 0 errors and 0 warnings, got errors={:?} warnings={:?}",
            out.report.errors,
            out.report.warnings
        );
        let scene = out.scene.expect("recipe scene present");
        assert_no_node_piercing_segments(&scene, name);
        assert_no_label_collisions(&scene, name);
    }

    println!(
        "phase22_budgets mcp_tokens={mcp_tokens} grammar_ebnf_tokens={ebnf_tokens} grammar_json_tokens={full_json_tokens} recipes={}",
        recipes.len()
    );
}
