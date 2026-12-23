//! Regression matrix for frame-aware routes, shared terminals and label affinity.
use sculta_2d::{CompileConfig, CompileOutput, compile_source, lint_figure_scene};
use sculta_core::lint::{DiagnosticCode, Rect2D};
use sculta_scene2d::{
    FontRegistry, Scene2D, SceneEdge, ThemeTokens, frame_stroke_rects, render_svg,
};

fn fonts() -> FontRegistry {
    FontRegistry::from_slices([
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf").as_slice(),
    ])
}

fn gap(edge: &SceneEdge) -> f64 {
    let rect = edge.label_rect.expect("placed edge pill");
    edge.points
        .windows(2)
        .map(|w| {
            let dx = (rect.x0 - w[0][0].max(w[1][0]))
                .max(w[0][0].min(w[1][0]) - rect.x1)
                .max(0.0);
            let dy = (rect.y0 - w[0][1].max(w[1][1]))
                .max(w[0][1].min(w[1][1]) - rect.y1)
                .max(0.0);
            dx.hypot(dy)
        })
        .fold(f64::INFINITY, f64::min)
}

fn edge<'a>(scene: &'a Scene2D, label: &str) -> &'a SceneEdge {
    scene
        .edges
        .iter()
        .find(|e| e.label.as_deref() == Some(label))
        .unwrap_or_else(|| panic!("missing edge with label {label}"))
}

fn near(e: &SceneEdge) {
    assert!(
        gap(e) <= e.label_rect.expect("placed edge pill").height().max(14.0) + 1e-6,
        "{} gap {} {:?}",
        e.id,
        gap(e),
        e
    );
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).abs() + (a[1] - b[1]).abs()
}
fn length(e: &SceneEdge) -> f64 {
    e.points.windows(2).map(|w| distance(w[0], w[1])).sum()
}
fn ratio(e: &SceneEdge) -> f64 {
    length(e) / distance(e.points[0], *e.points.last().expect("routed edge"))
}

fn compile(src: &str) -> CompileOutput {
    let out = compile_source(src, &fonts(), CompileConfig::default()).expect("valid specimen");
    let scene = out.scene.as_ref().expect("solved scene");
    assert!(out.report.ok, "{:?}", out.report.errors);
    for node in scene.nodes.iter().filter(|n| n.kind.is_container()) {
        for r in sculta_scene2d::container_header_obstacles(node, None) {
            for e in &scene.edges {
                for w in e.points.windows(2) {
                    let a = w[0];
                    let b = w[1];
                    assert!(
                        a[0].max(b[0]) <= r.x0 + 1e-6
                            || a[0].min(b[0]) >= r.x1 - 1e-6
                            || a[1].max(b[1]) <= r.y0 + 1e-6
                            || a[1].min(b[1]) >= r.y1 - 1e-6,
                        "{} pierces {} header",
                        e.id,
                        node.id
                    );
                }
            }
        }
        for r in frame_stroke_rects(node, ThemeTokens::for_theme(scene.theme)) {
            for l in &scene.labels {
                assert_eq!(r.intersection_area(&l.rect), 0.0, "{} {}", node.id, l.text);
            }
        }
    }
    out
}

fn separated(scene: &Scene2D, id: &str, side: &str, n: usize) {
    let midpoint = scene
        .nodes
        .iter()
        .find(|node| node.id == id)
        .expect("port owner")
        .ports[side];
    let mut points = Vec::new();
    for e in &scene.edges {
        if e.source_id == id && e.source_port == side {
            points.push(e.points[0]);
        }
        if e.target_id == id && e.target_port == side {
            points.push(*e.points.last().expect("routed edge"));
        }
    }
    assert_eq!(points.len(), n);
    for (i, p) in points.iter().enumerate() {
        assert!(points[..i].iter().all(|q| distance(*p, *q) >= 4.0));
    }
    for axis in 0..2 {
        assert!(
            (points.iter().map(|p| p[axis]).sum::<f64>() / n as f64 - midpoint[axis]).abs() < 1e-6
        );
    }
}

fn no_hug(scene: &Scene2D) {
    for e in &scene.edges {
        for w in e.points.windows(2) {
            for n in scene.nodes.iter().filter(|n| n.kind.is_container()) {
                let (length, gap) = sculta_route::frame_proximity(w[0], w[1], n.rect);
                assert!(length < 24.0 || gap > 4.0, "{} hugs {}", e.id, n.id);
            }
        }
    }
}

fn crossings(scene: &Scene2D) -> usize {
    scene
        .edges
        .iter()
        .enumerate()
        .map(|(i, e)| {
            e.points
                .windows(2)
                .map(|a| {
                    scene.edges[..i]
                        .iter()
                        .flat_map(|other| other.points.windows(2))
                        .filter(|b| sculta_route::segments_properly_cross(a[0], a[1], b[0], b[1]))
                        .count()
                })
                .sum::<usize>()
        })
        .sum()
}

fn check_draft(src: &str) -> CompileOutput {
    let out = compile(src);
    let s = out.scene.as_ref().expect("solved scene");
    let repeat = render_svg(compile(src).scene.as_ref().expect("solved scene"));
    assert!(render_svg(s) == repeat, "draft SVG changed on repeat");
    let declared = src.replace("units(\"px\")", "units(\"px\")\ncanvas(w=1800, h=1200)");
    assert_eq!(
        compile(&declared)
            .scene
            .expect("declared canvas")
            .edges
            .len(),
        s.edges.len()
    );
    no_hug(s);
    let mut proper = 0;
    for (i, e) in s.edges.iter().enumerate() {
        let mut hits = 0;
        for (j, other) in s.edges.iter().enumerate() {
            if i == j {
                continue;
            }
            for a in e.points.windows(2) {
                for b in other.points.windows(2) {
                    assert_eq!(sculta_route::shared_rail(a[0], a[1], b[0], b[1]), 0.0);
                    if sculta_route::segments_properly_cross(a[0], a[1], b[0], b[1]) {
                        hits += 1;
                    }
                }
            }
        }
        let count = out
            .report
            .warnings
            .iter()
            .find(|w| w.code == DiagnosticCode::Crossing && w.target.as_ref() == Some(&e.id))
            .and_then(|w| w.measured)
            .unwrap_or(0.0);
        assert_eq!(count, hits as f64, "{}", e.id);
        proper += hits;
    }
    assert_eq!(proper % 2, 0);
    out
}

#[test]
fn figure_repro_01_full_width_zone_header_detour() {
    let src =
        include_str!("specimens_v2/figure/repros/repro_01_full_width_zone_header_detour.pipe");
    let s = compile(src).scene.unwrap();
    let e = &s.edges[0];
    assert!(e.points.len() <= 4 && (length(e) - 214.19).abs() < 1.0);
    assert!((ratio(e) - 1.).abs() < 1e-6);
    let long = src.replace("short header", &"W".repeat(56));
    assert!(ratio(&compile(&long).scene.unwrap().edges[0]) > 1.01);
}

#[test]
fn figure_repro_02_detached_edge_label() {
    let out = compile(include_str!(
        "specimens_v2/figure/repros/repro_02_detached_edge_label.pipe"
    ));
    let mut scene = out.scene.unwrap();
    let e = edge(&scene, "mem_done");
    near(e);
    let id = e.id.clone();
    scene
        .labels
        .iter_mut()
        .find(|l| l.owner_id == id)
        .unwrap()
        .rect = Rect2D::new(3000., 3000., 3050., 3020.);
    assert!(
        lint_figure_scene(&out.diagram, &scene, &[], &[])
            .iter()
            .any(|d| d.code == DiagnosticCode::NearGap && d.target.as_ref() == Some(&id))
    );
}

#[test]
fn figure_repro_03_label_straddles_zone_border() {
    let out = compile(include_str!(
        "specimens_v2/figure/repros/repro_03_label_straddles_zone_border.pipe"
    ));
    let mut scene = out.scene.unwrap();
    let r = scene
        .nodes
        .iter()
        .find(|n| n.id == "mem_commit")
        .unwrap()
        .rect;
    let label = scene
        .labels
        .iter_mut()
        .find(|l| l.text == "ld_req")
        .unwrap();
    label.rect = Rect2D::new(r.x0 + 30., r.y1 - 5., r.x0 + 80., r.y1 + 14.);
    assert!(
        lint_figure_scene(&out.diagram, &scene, &[], &[])
            .iter()
            .any(|d| d.code == DiagnosticCode::Collision
                && d.target
                    .as_ref()
                    .is_some_and(|t| t.contains("mem_commit.frame")))
    );
}

#[test]
fn figure_repro_04_multiline_callout_oracle_false_positive() {
    let s = compile(include_str!(
        "specimens_v2/figure/repros/repro_04_multiline_callout_oracle_false_positive.pipe"
    ))
    .scene
    .unwrap();
    let svg = render_svg(&s);
    assert_eq!(s.nodes[0].label.lines().count(), 3);
    let advances: Vec<f64> = svg
        .split("<tspan ")
        .skip(1)
        .map(|line| {
            line.split("dy=\"")
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap()
                .parse()
                .unwrap()
        })
        .collect();
    assert_eq!(advances.len(), 3);
    assert_eq!(advances[0], 0.0);
    assert!(advances[1..].iter().all(|dy| *dy > s.nodes[0].font_size));
    assert!(advances.iter().sum::<f64>() + s.nodes[0].font_size < s.nodes[0].rect.height());
}

#[test]
fn figure_repro_05_shared_port_bidirectional_overlap() {
    let src =
        include_str!("specimens_v2/figure/repros/repro_05_shared_port_bidirectional_overlap.pipe");
    let s = compile(src).scene.unwrap();
    assert_eq!(crossings(&s), 0);
    separated(&s, "lsu", "south", 3);
    separated(&s, "l1d", "north", 3);
    assert_eq!(render_svg(&s).matches("marker-end=").count(), 3);
    assert_eq!(edge(&s, "ld_resp").target_id, "lsu");
    assert_eq!(edge(&s, "ld_req").target_id, "l1d");
    let (prefix, routes) = src.split_at(src.find("route(").unwrap());
    let mut lines: Vec<_> = routes
        .lines()
        .enumerate()
        .map(|(i, l)| l.replace("role=", &format!("id=\"edge_{}\", role=", i + 1)))
        .collect();
    lines.reverse();
    let reverse = compile(&format!("{prefix}{}", lines.join("\n")))
        .scene
        .unwrap();
    for e in s.edges {
        assert_eq!(e.points, edge(&reverse, e.label.as_ref().unwrap()).points);
    }
}

#[test]
fn figure_repro_06_uhook_micro_step_zigzag() {
    let s = compile(include_str!(
        "specimens_v2/figure/repros/repro_06_uhook_micro_step_zigzag.pipe"
    ))
    .scene
    .unwrap();
    assert_eq!(crossings(&s), 0);
    separated(&s, "iq", "south", 3);
    assert!(ratio(edge(&s, "int_uop")) < 2.30);
    assert!(ratio(edge(&s, "fp_uop")) < 2.16);
}

#[test]
fn figure_repro_07_zone_border_hugging() {
    let s = compile(include_str!(
        "specimens_v2/figure/repros/repro_07_zone_border_hugging.pipe"
    ))
    .scene
    .unwrap();
    no_hug(&s);
}

#[test]
fn figure_repro_08_parallel_bus_collapsed_stubs() {
    let s = compile(include_str!(
        "specimens_v2/figure/repros/repro_08_parallel_bus_collapsed_stubs.pipe"
    ))
    .scene
    .unwrap();
    separated(&s, "decode", "east", 2);
    separated(&s, "rename", "west", 2);
    assert_eq!(edge(&s, "br_meta").role, sculta_scene2d::EdgeRole::Assoc);
    assert_eq!(edge(&s, "uops[4]").role, sculta_scene2d::EdgeRole::Flow);
    assert_eq!(render_svg(&s).matches("marker-end=").count(), 2);
    assert!(s.edges.iter().all(|e| e.points.len() == 2));
}

#[test]
fn figure_draft() {
    let out = check_draft(include_str!("specimens_v2/figure/draft.pipe"));
    let s = out.scene.as_ref().expect("solved scene");
    assert!(crossings(s) <= 17);
    assert_eq!((s.nodes.len(), s.edges.len()), (16, 20));
    near(edge(s, "mem_done"));
    assert!(ratio(edge(s, "int_uop")) < 2.0);
    assert!(edge(s, "int_uop").points.len() <= 8);
    near(edge(s, "br_flush"));
}

#[test]
fn arch_repro_01_label_straddles_zone_border() {
    let s = compile(include_str!(
        "specimens_v2/arch/repros/repro_01_label_straddles_zone_border.pipe"
    ))
    .scene
    .unwrap();
    near(edge(&s, "WORM audit"));
}

#[test]
fn arch_repro_02_detached_label_far_from_edge() {
    let s = compile(include_str!(
        "specimens_v2/arch/repros/repro_02_detached_label_far_from_edge.pipe"
    ))
    .scene
    .unwrap();
    near(edge(&s, "failover"));
    near(edge(&s, "alerts"));
}

#[test]
fn arch_repro_03_shared_port_in_out_bidirectional_arrowheads() {
    let s = compile(include_str!(
        "specimens_v2/arch/repros/repro_03_shared_port_in_out_bidirectional_arrowheads.pipe"
    ))
    .scene
    .unwrap();
    separated(&s, "fapi", "east", 2);
    let svg = render_svg(&s);
    assert_eq!(svg.matches("marker-end=").count(), 2);
    assert!(!svg.contains("marker-start="));
}

#[test]
fn arch_repro_04_port_fanout_gt4() {
    let src = include_str!("specimens_v2/arch/repros/repro_04_port_fanout_gt4.pipe");
    let warns = |s: &str| {
        compile(s).report.warnings.iter().any(|w| {
            w.code == DiagnosticCode::Clearance && w.target.as_deref() == Some("hub.south")
        })
    };
    let scene = compile(src).scene.unwrap();
    assert_eq!(crossings(&scene), 0);
    // Only the original 6.28 px offset to the almost aligned central target.
    assert_eq!(
        scene
            .edges
            .iter()
            .flat_map(|e| e.points.windows(2))
            .filter(|w| distance(w[0], w[1]) < 10. - 1e-6)
            .count(),
        1
    );
    assert!(warns(src));
    assert!(!warns(
        src.split("flow(hub.south -> e.north").next().unwrap()
    ));
    let mut reversed = src.to_owned();
    for id in ['a', 'b', 'c', 'd', 'e', 'f'] {
        reversed = reversed.replace(
            &format!("hub.south -> {id}.north"),
            &format!("{id}.north -> hub.south"),
        );
    }
    let incoming = compile(&reversed);
    assert!(
        !incoming.report.warnings.iter().any(
            |w| w.code == DiagnosticCode::Clearance && w.target.as_deref() == Some("hub.south")
        )
    );
    let reversed_scene = incoming.scene.unwrap();
    for e in &scene.edges {
        assert_eq!(
            e.points.first(),
            edge(&reversed_scene, e.label.as_deref().unwrap())
                .points
                .last()
        );
    }
}

#[test]
fn arch_repro_05_edge_collinear_with_zone_border() {
    let s = compile(include_str!(
        "specimens_v2/arch/repros/repro_05_edge_collinear_with_zone_border.pipe"
    ))
    .scene
    .unwrap();
    no_hug(&s);
    assert_eq!(s.edges[2].source_id, "partner_in");
    assert!(ratio(&s.edges[1]) < 1.2);
}

#[test]
fn arch_repro_06_microjog_and_overlap_on_shared_port() {
    let s = compile(include_str!(
        "specimens_v2/arch/repros/repro_06_microjog_and_overlap_on_shared_port.pipe"
    ))
    .scene
    .unwrap();
    assert!(crossings(&s) <= 2);
    separated(&s, "signer", "north", 2);
    no_hug(&s);
}

#[test]
fn arch_draft() {
    let src = include_str!("specimens_v2/arch/draft.pipe");
    let out = check_draft(src);
    let s = out.scene.as_ref().expect("solved scene");
    assert!(crossings(s) <= 22);
    assert_eq!(s.edges.len(), 22);
    assert!(
        out.report
            .warnings
            .iter()
            .any(|w| w.code == DiagnosticCode::EvidenceCompleteness && w.measured == Some(5.))
    );
    near(edge(s, "failover"));
    near(edge(s, "WORM audit"));
    assert!(
        s.nodes
            .iter()
            .any(|n| n.id == "ingest" && n.parent_id.as_deref() == Some("data"))
    );
    assert!(
        s.nodes
            .iter()
            .any(|n| n.id == "gw" && n.parent_id.as_deref() == Some("ingest"))
    );
    for id in ["edge_15", "edge_17", "edge_21"] {
        let e = s.edges.iter().find(|e| e.id == id).unwrap();
        assert!(
            e.points[1..e.points.len() - 1]
                .windows(2)
                .all(|w| distance(w[0], w[1]) > 7.0)
        );
    }
    let insecure = src.replace(
        "protocol=\"mqtt\", encrypted=true",
        "protocol=\"mqtt\", encrypted=false",
    );
    let rejected = compile_source(&insecure, &fonts(), CompileConfig::default()).unwrap();
    assert!(
        rejected.report.strict_failed
            && rejected
                .report
                .errors
                .iter()
                .any(|d| d.message.contains("trust-boundary"))
    );
}

#[test]
fn blocked_screen_fallback_rolls_back_and_body_excludes_pills() {
    use sculta_2d::{EvalRequest, SceneSession};
    use sculta_core::mcp::ExitCode;
    let good = r#"
pack("wire")
a = screen("Home", w=180, h=180)
b = modal("Blocking modal", w=180, h=180) | east_of(a, gap=54) | align_top(a)
c = screen("Next", w=180, h=180) | east_of(b, gap=54) | align_top(b)
flow_link(a.east -> c.west, id="skip", label="Next")
"#;
    let out = compile(good);
    let mut scene = out.scene.unwrap();
    let r = scene.nodes.iter().find(|n| n.id == "b").unwrap().rect;
    scene.labels[0].rect = Rect2D::new(r.x0 + 30., r.y0 + 80., r.x0 + 80., r.y0 + 99.);
    let diags = lint_figure_scene(&out.diagram, &scene, &[], &[]);
    assert!(
        diags
            .iter()
            .any(|d| d.code == DiagnosticCode::Collision
                && d.target.as_deref() == Some("skip <-> b"))
    );

    let mut session = SceneSession::with_fonts(fonts());
    let eval = |code: String| EvalRequest {
        code,
        ..Default::default()
    };
    assert_eq!(session.eval(eval(good.into())).exit_code, ExitCode::Success);
    let revision = session.revision();
    let blocked = good.replace("east_of(a, gap=54)", "east_of(a, flush=true)");
    let failure = session.eval(eval(blocked.clone()));
    assert_eq!(failure.exit_code, ExitCode::StrictLintFailure);
    assert_eq!(session.revision(), revision);
    assert_eq!(session.active_source(), good);
    let loose = compile_source(
        &blocked,
        &fonts(),
        CompileConfig {
            strict: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(loose.exit_code(), ExitCode::Success);
    assert!(
        loose
            .report
            .errors
            .iter()
            .any(|d| d.code == DiagnosticCode::Collision
                && d.target.as_deref() == Some("skip <-> b"))
    );
}

#[test]
fn route_advisories_are_distinct_from_proper_crossings() {
    let out = compile(include_str!(
        "specimens_v2/figure/repros/repro_05_shared_port_bidirectional_overlap.pipe"
    ));
    let mut scene = out.scene.unwrap();
    let r = scene.nodes.iter().find(|n| n.id == "top").unwrap().rect;
    let rail = vec![
        [r.x0, r.y1 - 2.],
        [r.x1, r.y1 - 2.],
        [r.x1, r.y1 + 2.],
        [r.x0, r.y1 + 2.],
    ];
    scene.edges[0].points = rail.clone();
    scene.edges[2].points = rail.into_iter().rev().collect();
    let diags = lint_figure_scene(&out.diagram, &scene, &[], &[]);
    assert!(!diags.iter().any(|d| d.code == DiagnosticCode::Crossing));
    for (code, target) in [
        (DiagnosticCode::Clearance, "edge_1 <-> edge_3"),
        (DiagnosticCode::NearGap, "edge_1 <-> top.frame"),
        (DiagnosticCode::Clearance, "lsu.south"),
    ] {
        assert_eq!(
            diags
                .iter()
                .filter(|d| d.code == code && d.target.as_deref() == Some(target))
                .count(),
            1
        );
    }
}

fn stacked_fan(offset: i32, height: usize, count: usize, reverse: bool) -> String {
    let mut src = format!("pack(\"figure\")\nhub=box(\"H\",w=80,h={height},pad=0)\n");
    for i in 0..count {
        let y = offset + (i as i32) * 80;
        let side = if y < 0 { "north_of" } else { "south_of" };
        let gap = y.unsigned_abs() as usize - height / 2 - 20;
        src.push_str(&format!(
            "t{i}=box(\"T\",w=60,h=40,pad=0) | east_of(hub,gap=160) | {side}(hub,gap={gap})\n"
        ));
    }
    for i in 0..count {
        let pair = if reverse {
            format!("t{i}.west -> hub.east")
        } else {
            format!("hub.east -> t{i}.west")
        };
        src.push_str(&format!("route({pair},id=\"e{i}\")\n"));
    }
    src
}

#[test]
fn stacked_fans_nest_in_both_directions_and_across_the_center() {
    for offset in [120, -520, -200] {
        let src = stacked_fan(offset, 40, 6, false);
        let scene = compile(&src).scene.unwrap();
        assert_eq!(crossings(&scene), 0);
        for e in &scene.edges {
            assert!(
                e.points
                    .windows(2)
                    .all(|w| distance(w[0], w[1]) >= 10. - 1e-6)
            );
        }
    }
}

#[test]
fn reverse_edge_retains_its_slot_across_three_permutations() {
    let src = stacked_fan(120, 120, 6, false);
    let expected = compile(&src).scene.unwrap();
    let src = src.replace("hub.east -> t2.west", "t2.west -> hub.east");
    let (nodes, edges) = src.split_at(src.find("route(").unwrap());
    let mut lines: Vec<_> = edges.lines().collect();
    let mut reference = None;
    for _ in 0..3 {
        let scene = compile(&format!("{nodes}{}", lines.join("\n")))
            .scene
            .unwrap();
        let paths: std::collections::BTreeMap<_, _> =
            scene.edges.iter().map(|e| (&e.id, &e.points)).collect();
        let bytes = serde_json::to_vec(&paths).unwrap();
        assert_eq!(&bytes, reference.get_or_insert_with(|| bytes.clone()));
        let original = expected.edges.iter().find(|e| e.id == "e2").unwrap();
        assert_eq!(paths[&original.id].last(), original.points.first());
        assert_eq!(crossings(&scene), 0);
        lines.rotate_left(2);
    }
}

#[test]
fn terminal_clearance_depends_on_pitch_and_arrow_presence() {
    for (height, count, inbound, warn) in [
        (40, 6, true, true),
        (40, 6, false, false),
        (120, 3, true, false),
        (40, 5, true, false),
    ] {
        let out = compile(&stacked_fan(120, height, count, inbound));
        let diags: Vec<_> = out
            .report
            .warnings
            .iter()
            .filter(|d| {
                d.code == DiagnosticCode::Clearance && d.target.as_deref() == Some("hub.east")
            })
            .collect();
        assert_eq!(
            diags.len(),
            usize::from(warn),
            "{height} {count} {inbound}: {diags:?}"
        );
        if warn {
            assert_eq!(diags[0].limit, Some(7.));
            assert!((diags[0].measured.unwrap() - 5.6).abs() < 1e-6);
        }
    }
}
