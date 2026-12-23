//! Phase 3 permanent `plan` and `wire` specimen regressions (`SYNTHESIS.md` §4).
//!
//! Every repro and draft is an exact copy under `tests/specimens_v2/`, embedded with
//! `include_str!`, so no test reads agent paths or prior release output. Each negative
//! asserts the strict rejection, CoW rollback, and a non-strict rerun that still produces a
//! scene, then pairs it with a minimally repaired companion. External SVG verdicts belong to
//! the independent oracle suite in `sculta-bench`.

use sculta_2d::{CompileConfig, CompileOutput, EvalRequest, SceneSession, compile_source};
use sculta_core::lint::{DiagnosticCode, Rect2D, Severity};
use sculta_core::mcp::ExitCode;
use sculta_scene2d::{
    ButtonVariant, FontRegistry, NodeKind, Scene2D, SceneGraphic, SceneNode, ThemeId, ThemeTokens,
    compute_dimension_geometry, container_header_obstacles, frame_stroke_rects, render_svg,
};

fn test_fonts() -> FontRegistry {
    FontRegistry::from_slices([
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf").as_slice(),
    ])
}

macro_rules! specimen {
    ($path:literal) => {
        include_str!(concat!("specimens_v2/", $path))
    };
}

const PLAN_01: &str = specimen!("plan/repros/repro_01_vertical_dim_offset_sign.pipe");
const PLAN_02: &str = specimen!("plan/repros/repro_02_vertical_dim_label_crossing.pipe");
const PLAN_03: &str = specimen!("plan/repros/repro_03_wrapped_tspan_oracle_teleport.pipe");
const PLAN_04: &str = specimen!("plan/repros/repro_04_room_label_occluded_by_fixture.pipe");
const PLAN_05: &str = specimen!("plan/repros/repro_05_door_leaf_crosses_room_label.pipe");
const PLAN_06: &str = specimen!("plan/repros/repro_06_sliding_door_oracle_blocked.pipe");
const PLAN_06B: &str = specimen!("plan/repros/repro_06b_sliding_door_large_canvas.pipe");
const PLAN_07: &str = specimen!("plan/repros/repro_07_flush_l_corridor_junction.pipe");
const PLAN_08: &str = specimen!("plan/repros/repro_08_fixture_clearance_against_walls.pipe");
const PLAN_09: &str = specimen!("plan/repros/repro_09_dim_crosses_exterior_door_swing.pipe");
const PLAN_10: &str = specimen!("plan/repros/repro_10_dim_text_courtyard_anchor_inflation.pipe");
const PLAN_DRAFT: &str = specimen!("plan/draft.pipe");

const WIRE_01: &str = specimen!("wire/repros/repro_01_button_variants.pipe");
const WIRE_02: &str = specimen!("wire/repros/repro_02_disabled_button.pipe");
const WIRE_03: &str = specimen!("wire/repros/repro_03_modal_dismissible.pipe");
const WIRE_04: &str = specimen!("wire/repros/repro_04_nav_title_hides_items.pipe");
const WIRE_05: &str = specimen!("wire/repros/repro_05_required_marker.pipe");
const WIRE_06: &str = specimen!("wire/repros/repro_06_column_focus_order.pipe");
const WIRE_07: &str = specimen!("wire/repros/repro_07_label_crosses_frame.pipe");
const WIRE_08: &str = specimen!("wire/repros/repro_08_route_crosses_other_screen.pipe");
const WIRE_09: &str = specimen!("wire/repros/repro_09_oracle_misclassifies_touch_targets.pipe");
const WIRE_10: &str = specimen!("wire/repros/repro_10_oracle_wrapped_placeholder.pipe");
const WIRE_11: &str = specimen!("wire/repros/repro_11_placeholder_overflow_control.pipe");
const WIRE_12: &str = specimen!("wire/repros/repro_12_touch_target_control.pipe");
const WIRE_13: &str = specimen!("wire/repros/repro_13_oracle_edge_pill_touch_target.pipe");
const WIRE_DRAFT: &str = specimen!("wire/draft.pipe");

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

fn compile(name: &str, src: &str) -> CompileOutput {
    compile_source(src, &test_fonts(), CompileConfig::default())
        .unwrap_or_else(|e| panic!("{name}: compile error {e:?}"))
}

fn summary(out: &CompileOutput) -> Vec<String> {
    out.report
        .errors
        .iter()
        .chain(&out.report.warnings)
        .map(|d| {
            format!(
                "{:?} {} {}",
                d.severity,
                d.code.as_str(),
                d.target.as_deref().unwrap_or("-")
            )
        })
        .collect()
}

fn has(out: &CompileOutput, severity: Severity, code: DiagnosticCode, target: &str) -> bool {
    out.report
        .errors
        .iter()
        .chain(&out.report.warnings)
        .any(|d| d.severity == severity && d.code == code && d.target.as_deref() == Some(target))
}

/// Target `0`: strict success with no errors or warnings.
fn assert_clean(name: &str, src: &str) -> Scene2D {
    let out = compile(name, src);
    assert!(
        out.report.is_clean(),
        "{name}: expected 0, got {:?}",
        summary(&out)
    );
    assert_eq!(out.exit_code(), ExitCode::Success, "{name}");
    out.scene.unwrap_or_else(|| panic!("{name}: scene"))
}

/// Target `W`: strict success carrying the named warning.
fn assert_warns(name: &str, src: &str, code: DiagnosticCode, target: &str) -> CompileOutput {
    let out = compile(name, src);
    assert!(
        out.report.errors.is_empty(),
        "{name}: expected W, got {:?}",
        summary(&out)
    );
    assert_eq!(out.exit_code(), ExitCode::Success, "{name}");
    assert!(
        has(&out, Severity::Warning, code, target),
        "{name}: missing warning {} {target}, got {:?}",
        code.as_str(),
        summary(&out)
    );
    out
}

/// Target `3`: exactly the expected error set, atomic session rollback with no committed
/// scene to export, then a non-strict rerun that grades the same errors and exports SVG.
fn assert_strict_negative(
    name: &str,
    src: &str,
    expected: &[(DiagnosticCode, &str)],
) -> CompileOutput {
    let out = compile(name, src);
    assert_eq!(out.exit_code(), ExitCode::StrictLintFailure, "{name}");
    let mut got: Vec<(DiagnosticCode, String)> = out
        .report
        .errors
        .iter()
        .map(|d| (d.code, d.target.clone().unwrap_or_default()))
        .collect();
    got.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()).then_with(|| a.1.cmp(&b.1)));
    let mut want: Vec<(DiagnosticCode, String)> = expected
        .iter()
        .map(|(c, t)| (*c, (*t).to_owned()))
        .collect();
    want.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()).then_with(|| a.1.cmp(&b.1)));
    assert_eq!(
        got,
        want,
        "{name}: strict error set; all = {:?}",
        summary(&out)
    );

    let mut session = SceneSession::with_fonts(test_fonts());
    let strict = session.eval(EvalRequest {
        code: src.to_owned(),
        ..EvalRequest::default()
    });
    assert_eq!(strict.exit_code, ExitCode::StrictLintFailure, "{name}");
    assert_eq!(
        session.revision(),
        0,
        "{name}: strict failure must roll back"
    );
    assert!(
        session.active_source().is_empty(),
        "{name}: no committed source"
    );
    assert!(
        session.export_svg_memory().is_err(),
        "{name}: no strict artifact may be exportable"
    );

    let loose = compile_source(
        src,
        &test_fonts(),
        CompileConfig {
            strict: false,
            elapsed_ms: None,
        },
    )
    .unwrap_or_else(|e| panic!("{name}: non-strict compile {e:?}"));
    assert_eq!(
        loose.exit_code(),
        ExitCode::Success,
        "{name}: non-strict rerun"
    );
    assert_eq!(loose.report.errors.len(), out.report.errors.len(), "{name}");
    let relaxed = session.eval(EvalRequest {
        code: src.to_owned(),
        strict: false,
        ..EvalRequest::default()
    });
    assert_eq!(
        relaxed.exit_code,
        ExitCode::Success,
        "{name}: non-strict eval"
    );
    assert_eq!(session.revision(), 1, "{name}: non-strict eval commits");
    let svg = render_svg(loose.scene.as_ref().expect("non-strict scene"));
    assert!(
        svg.contains("<svg"),
        "{name}: non-strict SVG for external grading"
    );
    out
}

fn node<'a>(scene: &'a Scene2D, id: &str) -> &'a SceneNode {
    scene
        .nodes
        .iter()
        .find(|n| n.id == id)
        .unwrap_or_else(|| panic!("missing node `{id}`"))
}

fn graphic<'a>(scene: &'a Scene2D, id: &str) -> &'a SceneGraphic {
    scene
        .graphics
        .iter()
        .find(|g| g.id() == id)
        .unwrap_or_else(|| panic!("missing graphic `{id}`"))
}

fn header_rects(node: &SceneNode) -> Vec<Rect2D> {
    node.presentation
        .header_ink
        .iter()
        .map(|r| {
            Rect2D::new(
                r.x0 + node.rect.x0,
                r.y0 + node.rect.y0,
                r.x1 + node.rect.x0,
                r.y1 + node.rect.y0,
            )
        })
        .collect()
}

fn seg_hits_rect(a: [f64; 2], b: [f64; 2], r: Rect2D) -> bool {
    (0..=200).any(|i| {
        let t = f64::from(i) / 200.0;
        let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        p[0] >= r.x0 && p[0] <= r.x1 && p[1] >= r.y0 && p[1] <= r.y1
    })
}

fn rooms(scene: &Scene2D) -> usize {
    scene
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::Room | NodeKind::Corridor))
        .count()
}

/// Main dimension line `(a, b)` of a linear dimension.
fn dim_line(scene: &Scene2D, id: &str) -> ([f64; 2], [f64; 2]) {
    compute_dimension_geometry(graphic(scene, id))
        .unwrap_or_else(|| panic!("`{id}` geometry"))
        .main_line
}

// ---------------------------------------------------------------------------------------
// plan
// ---------------------------------------------------------------------------------------

#[test]
fn plan_repro_01_vertical_dim_offset_sign() {
    // W/0 target: all four named-wall offsets outward, plus the separate south swing warning.
    let out = compile("plan/repro_01", PLAN_01);
    assert!(
        has(
            &out,
            Severity::Warning,
            DiagnosticCode::Crossing,
            "dim_002 <-> door_001"
        ),
        "south swing warning retained: {:?}",
        summary(&out)
    );
    assert!(
        !out.report.errors.iter().any(|d| d
            .target
            .as_deref()
            .is_some_and(|t| t.contains("dim_003")
                || t.contains("dim_004")
                || t.contains("header"))),
        "vertical dimensions and the room title must be clear: {:?}",
        summary(&out)
    );
    let scene = out.scene.expect("scene");
    let room = node(&scene, "r").rect;
    let (n0, _) = dim_line(&scene, "dim_001");
    let (s0, _) = dim_line(&scene, "dim_002");
    let (w0, w1) = dim_line(&scene, "dim_003");
    let (e0, e1) = dim_line(&scene, "dim_004");
    assert!(n0[1] < room.y0, "north outward (up)");
    assert!(s0[1] > room.y1, "south outward (down)");
    assert!(
        w0[0] < room.x0 && w1[0] < room.x0,
        "west offset=-0.45 goes left (outward)"
    );
    assert!(
        e0[0] > room.x1 && e1[0] > room.x1,
        "east offset=+0.45 goes right (outward)"
    );
    // 0.45 m at 80 px/m.
    assert!((room.x0 - w0[0] - 36.0).abs() < 1e-6 && (e0[0] - room.x1 - 36.0).abs() < 1e-6);

    // Screen-axis convention is symmetric: explicit inward signs still go inward,
    // omitted offsets keep the outward defaults, and two-point dimensions keep their normal.
    let inward = assert_clean(
        "plan/repro_01 inward control",
        r#"pack("plan")
units("m")
r = room("Studio", x=0.0, y=0.0, w=4.0, h=3.0)
door(on=r, side="north", at=1.5, width=0.9, swing="out", egress=true)
dim(r.west_wall, label="3.00 m", offset=1.2)
dim(r.east_wall, label="3.00 m")
dim(from=[0.0, 0.0], to=[0.0, 3.0], offset=0.4, label="3.00 m")
"#,
    );
    let room = node(&inward, "r").rect;
    assert!(
        dim_line(&inward, "dim_001").0[0] > room.x0,
        "west +1.2 goes right (inward)"
    );
    assert!(
        dim_line(&inward, "dim_002").0[0] > room.x1,
        "east default stays outward"
    );
    assert!(
        dim_line(&inward, "dim_003").0[0] < room.x0,
        "two-point keeps directed normal"
    );
}

/// The repro's south dimension text sits on the dashed swing arc, graded as a `CROSSING`
/// warning rather than a hard `COLLISION` error (§4 target `W/0`).
#[test]
fn plan_repro_01_strict_target_w() {
    assert_warns(
        "plan/repro_01",
        PLAN_01,
        DiagnosticCode::Crossing,
        "dim_002 <-> door_001",
    );
}

#[test]
fn plan_repro_02_vertical_dim_label_crossing() {
    let scene = assert_clean("plan/repro_02", PLAN_02);
    let room = node(&scene, "r").rect;
    for (id, outward_left) in [("dim_001", true), ("dim_002", false)] {
        let geom = compute_dimension_geometry(graphic(&scene, id)).expect("geometry");
        assert!(
            (geom.rotation_deg.abs() - 90.0).abs() < 1e-6,
            "{id}: readable rotated baseline, got {}",
            geom.rotation_deg
        );
        let (a, b) = geom.main_line;
        if outward_left {
            assert!(a[0] < room.x0 && b[0] < room.x0, "{id} outward");
        } else {
            assert!(a[0] > room.x1 && b[0] > room.x1, "{id} outward");
        }
        for quad in &geom.text_ink {
            let xs = quad.iter().map(|p| p[0]);
            let (lo, hi) = (
                xs.clone().fold(f64::INFINITY, f64::min),
                xs.fold(f64::NEG_INFINITY, f64::max),
            );
            assert!(
                hi < a[0] - 0.5 || lo > a[0] + 0.5,
                "{id}: positive clearance from its vertical shaft"
            );
        }
    }
}

#[test]
fn plan_repro_03_coffee_table_wraps_on_word_boundary() {
    let scene = assert_clean("plan/repro_03", PLAN_03);
    let coffee = node(&scene, "coffee");
    assert_eq!(coffee.label, "Coffee\nTable", "keep both words whole");
    assert!(coffee.font_size >= 9.0);
    // A truly unbreakable identifier still falls back to glyph wrapping and diagnoses overflow
    // only when it cannot fit at all.
    let tiny = compile(
        "plan/repro_03 overflow control",
        r#"pack("plan")
units("m")
r = room("Living", x=0.0, y=0.0, w=4.0, h=3.6) {
    coffee = fixture("Coffee Table With A Very Long Name", x=1.5, y=1.2, w=0.3, h=0.2)
}
door(on=r, side="south", at=0.4, width=0.9, swing="out", egress=true)
"#,
    );
    assert!(
        has(&tiny, Severity::Error, DiagnosticCode::Overflow, "coffee"),
        "genuine overflow is diagnosed: {:?}",
        summary(&tiny)
    );
}

#[test]
fn plan_repro_04_room_title_moves_off_fixture() {
    let scene = assert_clean("plan/repro_04", PLAN_04);
    let room = node(&scene, "r");
    let bench = node(&scene, "dark_bench").rect;
    assert!(room.presentation.header_origin.is_some(), "title relocated");
    let ink = header_rects(room);
    assert!(!ink.is_empty());
    for r in &ink {
        assert!(
            r.intersection_area(&bench) <= 0.0,
            "title clear of dark_bench"
        );
        assert!(
            Rect2D::overflow_amount(*r, room.rect) == 0.0,
            "title stays in the room"
        );
    }
    // Authored geometry never moves.
    assert!((bench.x0 - room.rect.x0 - 12.0).abs() < 1e-6);

    // With no free in-room location the default stays and strict lint reports COLLISION.
    let out = compile(
        "plan/repro_04 no free slot",
        r#"pack("plan")
units("m")
r = room("Tool / Darkroom Alcove", x=0.0, y=0.0, w=3.2, h=2.8) {
    dark_bench = fixture("Darkroom Bench", x=0.05, y=0.05, w=3.1, h=2.7)
}
door(on=r, side="south", at=1.1, width=0.9, swing="out", egress=true)
"#,
    );
    assert!(
        has(
            &out,
            Severity::Error,
            DiagnosticCode::Collision,
            "r.header <-> dark_bench"
        ),
        "{:?}",
        summary(&out)
    );
    let scene = out.scene.expect("scene");
    assert!(node(&scene, "r").presentation.header_origin.is_none());
}

#[test]
fn plan_repro_05_room_title_moves_off_door_leaf_and_arc() {
    let scene = assert_clean("plan/repro_05", PLAN_05);
    let living = node(&scene, "living");
    assert!(
        living.presentation.header_origin.is_some(),
        "title relocated"
    );
    let ink = header_rects(living);
    let SceneGraphic::Line { p0, p1, .. } = graphic(&scene, "door_002_leaf") else {
        panic!("leaf is a line");
    };
    let SceneGraphic::Arc {
        center,
        radius,
        start_deg,
        end_deg,
        ccw,
        ..
    } = graphic(&scene, "door_002_swing")
    else {
        panic!("swing is an arc");
    };
    let sweep = if *ccw {
        (start_deg - end_deg).rem_euclid(360.0)
    } else {
        (end_deg - start_deg).rem_euclid(360.0)
    };
    for r in &ink {
        assert!(!seg_hits_rect(*p0, *p1, *r), "title clear of the leaf");
        for i in 0..=360 {
            let t = f64::from(i) / 360.0 * sweep;
            let a = if *ccw { start_deg - t } else { start_deg + t }.to_radians();
            let p = [center[0] + radius * a.cos(), center[1] + radius * a.sin()];
            assert!(
                !(p[0] >= r.x0 && p[0] <= r.x1 && p[1] >= r.y0 && p[1] <= r.y1),
                "title clear of the swing arc"
            );
        }
    }
}

#[test]
fn plan_repro_06_sliding_doors_traversable() {
    for (name, src) in [("plan/repro_06", PLAN_06), ("plan/repro_06b", PLAN_06B)] {
        let scene = assert_clean(name, src);
        assert_eq!(rooms(&scene), 4, "{name}: four real spaces");
    }
}

#[test]
fn plan_repro_07_flush_corridors_need_explicit_opening() {
    assert_strict_negative(
        "plan/repro_07",
        PLAN_07,
        &[(DiagnosticCode::Unconnected, "foyer")],
    );
    // Explicit flush opening between the corridors (T4 contract).
    let repaired = PLAN_07.replace(
        "door(on=gallery,",
        "door(between=[foyer, gallery], side=\"east\", at=0.2, width=1.0, swing=\"none\")\ndoor(on=gallery,",
    );
    let scene = assert_clean("plan/repro_07 repaired", &repaired);
    let tokens = ThemeTokens::for_theme(scene.theme);
    let SceneGraphic::Line {
        p0,
        p1,
        stroke_width,
        stroke,
        ..
    } = graphic(&scene, "door_001_break")
    else {
        panic!("break is a line");
    };
    assert_eq!(*stroke, tokens.background);
    // The opening spans exactly the portal and erases both corridors' inner trim (3 px
    // inset, 0.75 px stroke) as well as the shared wall stroke.
    assert!(((p1[1] - p0[1]).abs() - 80.0).abs() < 1e-6 && (p0[0] - p1[0]).abs() < 1e-9);
    assert!(
        *stroke_width * 0.5 > 3.0 + 0.375,
        "break covers inner trims"
    );
}

#[test]
fn plan_break_paint_stops_at_both_jambs_on_each_axis() {
    for (side, axis, at) in [("east", 1, 0.2), ("south", 0, 0.2), ("south", 0, 0.01)] {
        let src = format!(
            r#"pack("plan")
units("m")
hall=corridor("Hall",w=4,h=4,min_width=1)
door(on=hall,side="{side}",at={at},width=1,swing="none",egress=true)
window(on=hall,side="north",at=1,width=1)
"#
        );
        let scene = assert_clean("jambs", &src);
        let svg = render_svg(&scene);
        let SceneGraphic::Line {
            p0,
            p1,
            stroke_width,
            ..
        } = graphic(&scene, "door_001_break")
        else {
            panic!()
        };
        assert_eq!(p0[1 - axis], p1[1 - axis]);
        assert!(((p1[axis] - p0[axis]).abs() - 80.).abs() < 1e-6);
        let eraser = svg
            .lines()
            .find(|l| l.contains("data-sculta-id=\"door_001_break\""))
            .unwrap();
        let attr = |key: &str| {
            eraser
                .split(&format!("{key}=\""))
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };
        // SVG coordinates are rounded to two decimal places.
        let tolerance = 0.005 + 1e-9;
        for (point, x, y) in [(p0, "x1", "y1"), (p1, "x2", "y2")] {
            assert!((attr(x) - point[0]).abs() <= tolerance);
            assert!((attr(y) - point[1]).abs() <= tolerance);
        }
        assert!((attr("stroke-width") - stroke_width).abs() <= tolerance);
        // At the centerline and either trim a butt cap ends at the authored station.
        for offset in [-3.375_f64, 0., 3.375] {
            assert!(offset.abs() < stroke_width / 2.);
        }
        for line in svg.lines().filter(|line| line.contains("<line ")) {
            if line.contains("_break\"") {
                assert!(line.contains("stroke-linecap=\"butt\""), "{line}");
            } else {
                assert!(line.contains("stroke-linecap=\"round\""), "{line}");
            }
        }
        assert_eq!(svg.matches("stroke-linecap=\"butt\"").count(), 2);
    }
}

#[test]
fn plan_repro_08_fixture_clearance_against_walls() {
    let out = assert_strict_negative(
        "plan/repro_08",
        PLAN_08,
        &[
            (DiagnosticCode::Clearance, "bench_n"),
            (DiagnosticCode::Clearance, "bench_e"),
        ],
    );
    let measured = |id: &str| {
        out.report
            .errors
            .iter()
            .find(|d| d.target.as_deref() == Some(id))
            .and_then(|d| Some((d.measured?, d.limit?)))
            .expect("measured clearance")
    };
    let (m_n, l_n) = measured("bench_n");
    let (m_e, l_e) = measured("bench_e");
    assert!(
        (m_n - 0.20).abs() < 1e-6 && (l_n - 0.40).abs() < 1e-9,
        "wall pinch"
    );
    assert!(
        (m_e - 0.25).abs() < 1e-6 && (l_e - 0.40).abs() < 1e-9,
        "sibling pinch"
    );

    assert_clean(
        "plan/repro_08 repaired",
        r#"pack("plan")
units("m")
theme("blueprint")
maker = room("Maker Studio", x=0.0, y=0.0, w=5.0, h=4.0) {
    bench_n = fixture("L-Bench N", x=0.4, y=0.4, w=3.0, h=0.75, clearance=0.4)
    bench_e = fixture("L-Bench E", x=3.8, y=1.2, w=0.8, h=2.0, clearance=0.4)
}
door(on=maker, side="south", at=1.5, width=0.92, swing="out", egress=true)
"#,
    );
}

#[test]
fn plan_repro_09_dim_crosses_exterior_door_swing() {
    assert_warns(
        "plan/repro_09",
        PLAN_09,
        DiagnosticCode::Crossing,
        "dim_001 <-> door_001",
    );
    // Offset past the 0.95 m sweep clears the warning.
    assert_clean(
        "plan/repro_09 offset past sweep",
        &PLAN_09.replace("offset=0.45", "offset=1.3"),
    );
}

#[test]
fn plan_repro_10_dim_text_on_south_wing_wall() {
    let out = assert_strict_negative(
        "plan/repro_10",
        PLAN_10,
        &[(DiagnosticCode::Collision, "dim_001 <-> south.frame")],
    );
    let scene = out.scene.expect("scene");
    assert_eq!(rooms(&scene), 2, "exactly two spaces");
    assert_clean(
        "plan/repro_10 moved clear",
        &PLAN_10.replace(
            "dim(north.south_wall, label=\"8.00 m\", offset=0.45)",
            "dim(north.north_wall, label=\"8.00 m\", offset=-1.3)",
        ),
    );
}

const PLAN_DRAFT_CLEARANCE: [&str; 14] = [
    "dark_bench",
    "rack",
    "bench_n",
    "bench_e",
    "bed",
    "desk",
    "wardrobe",
    "vanity",
    "shower",
    "sofa",
    "coffee",
    "counter_n",
    "island",
    "dining",
];

#[test]
fn plan_draft_retains_physical_errors_and_clears_text() {
    let mut expected: Vec<(DiagnosticCode, &str)> = PLAN_DRAFT_CLEARANCE
        .iter()
        .map(|id| (DiagnosticCode::Clearance, *id))
        .collect();
    // Swept-path egress failures.
    expected.push((DiagnosticCode::Clearance, "alcove"));
    expected.push((DiagnosticCode::Clearance, "kitchen"));
    let out = assert_strict_negative("plan/draft", PLAN_DRAFT, &expected);
    // Every measured graphic stays on the auto-fit canvas.
    assert!(
        !summary(&out).iter().any(|s| s.contains("CLIPPING")),
        "{:?}",
        summary(&out)
    );
    let scene = out.scene.expect("scene");
    assert_eq!(rooms(&scene), 9, "nine spaces");
    // Vertical named-wall offsets land outside their walls.
    for (dim, room, west) in [
        ("dim_007", "alcove", true),
        ("dim_008", "foyer", true),
        ("dim_009", "living", true),
        ("dim_010", "bedroom", false),
        ("dim_011", "bath", false),
        ("dim_012", "kitchen", false),
    ] {
        let r = node(&scene, room).rect;
        let (a, _) = dim_line(&scene, dim);
        assert!(
            if west { a[0] < r.x0 } else { a[0] > r.x1 },
            "{dim} outward of {room}"
        );
    }
}

#[test]
fn plan_draft_repaired_companion_is_clean() {
    let repaired = PLAN_DRAFT_REPAIRED;
    let scene = assert_clean("plan/draft repaired", repaired);
    assert_eq!(rooms(&scene), 9);
}

/// Draft with fixture spacing, egress paths and annotations repaired. Room layout, doors,
/// windows and the full dimension string are unchanged.
const PLAN_DRAFT_REPAIRED: &str = r#"pack("plan")
units("m")
theme("blueprint")

alcove = room("Tool / Darkroom Alcove", x=0.0, y=0.0, w=2.6, h=2.8, min_area=6.0, target_area=7.28) {
    dark_bench = fixture("Darkroom Bench", x=0.4, y=0.4, w=1.2, h=0.5, clearance=0.4)
    rack = fixture("Tool Rack", x=0.4, y=1.9, w=0.5, h=0.5, clearance=0.35)
}

maker = room("Maker Studio", w=5.0, h=4.6, min_area=20.0, target_area=23.0) | east_of(alcove, flush=true) | align_top(alcove) {
    bench_n = fixture("L-Bench N", x=1.6, y=0.4, w=2.0, h=0.6, clearance=0.4)
    bench_e = fixture("L-Bench E", x=4.0, y=1.4, w=0.6, h=1.6, clearance=0.4)
    cnc = fixture("CNC Table", x=1.4, y=1.9, w=1.4, h=0.9, clearance=0.5)
}

gallery = corridor("Gallery Hall", w=1.4, h=6.0, min_width=1.0) | east_of(maker, flush=true) | align_top(maker)
foyer = corridor("Entry Foyer", w=5.0, h=1.4, min_width=1.0) | south_of(maker, flush=true) | align_left(maker)

bedroom = room("Primary Bedroom", w=5.0, h=3.6, min_area=15.0, target_area=18.0) | east_of(gallery, flush=true) | align_top(gallery) {
    bed = fixture("Queen Bed", x=2.8, y=0.5, w=1.6, h=2.0, clearance=0.5)
    desk = fixture("Desk", x=0.4, y=1.2, w=1.3, h=0.6, clearance=0.4)
}

closet = room("Walk-In Closet", w=2.2, h=2.4, min_area=4.5, target_area=5.28) | south_of(bedroom, flush=true) | align_left(bedroom) {
    wardrobe = fixture("Wardrobe S", x=1.2, y=1.55, w=0.6, h=0.45, clearance=0.35)
}

bath = room("En-Suite Bath", w=2.8, h=2.4, min_area=5.5, target_area=6.72) | east_of(closet, flush=true) | align_top(closet) {
    vanity = fixture("Vanity", x=1.6, y=0.4, w=0.8, h=0.5, clearance=0.4)
    shower = fixture("Shower", x=1.6, y=1.3, w=0.8, h=0.7, clearance=0.35)
}

living = room("Living Room", w=4.0, h=4.2, min_area=14.0, target_area=16.8) | south_of(gallery, flush=true) | align_left(gallery) {
    sofa = fixture("Sofa", x=2.6, y=2.2, w=0.6, h=1.5, clearance=0.45)
    coffee = fixture("Coffee Table", x=1.2, y=2.0, w=0.65, h=1.15, clearance=0.4)
}

kitchen = room("Open Kitchen / Dining", w=4.6, h=3.6, min_area=14.0, target_area=16.56) | east_of(living, flush=true) | align_top(living) {
    counter_n = fixture("Counter", x=1.4, y=0.4, w=2.0, h=0.5, clearance=0.4)
    dining = fixture("Dining Table", x=3.0, y=1.4, w=1.0, h=1.5, clearance=0.5)
}

door(on=foyer, side="south", at=1.2, width=0.95, swing="out", egress=true)
door(on=gallery, side="north", at=0.22, width=0.92, swing="out", egress=true)

door(between=[foyer, maker], side="north", at=0.35, width=0.92, swing="in_right", egress=false)
door(between=[maker, alcove], side="west", at=0.25, width=0.86, swing="sliding", egress=false)
door(between=[gallery, bedroom], side="east", at=2.5, width=0.92, swing="in_right", egress=false)
door(between=[bedroom, closet], side="south", at=0.65, width=0.86, swing="sliding", egress=false)
door(between=[closet, bath], side="east", at=0.55, width=0.84, swing="in", egress=false)
door(between=[gallery, living], side="south", at=0.22, width=0.96, swing="in", egress=false)
door(between=[living, kitchen], side="east", at=0.95, width=1.05, swing="in_right", egress=false)

window(on=living, side="west", at=0.8, width=2.4)
window(on=foyer, side="south", at=2.8, width=1.4)
window(on=maker, side="north", at=1.1, width=2.0)
window(on=bedroom, side="north", at=1.6, width=1.8)
window(on=kitchen, side="south", at=1.4, width=2.0)
window(on=kitchen, side="east", at=1.0, width=1.4)

dim(alcove.north_wall, label="2.60 m", offset=-0.45)
dim(maker.north_wall, label="5.00 m", offset=-0.45)
dim(bedroom.north_wall, label="5.00 m", offset=-0.45)
dim(foyer.south_wall, label="5.00 m", offset=1.3)
dim(living.south_wall, label="4.00 m", offset=0.45)
dim(kitchen.south_wall, label="4.60 m", offset=0.45)

dim(alcove.west_wall, label="2.80 m", offset=-0.45)
dim(foyer.west_wall, label="1.40 m", offset=-0.45)
dim(living.west_wall, label="4.20 m", offset=-0.45)
dim(bedroom.east_wall, label="3.60 m", offset=0.45)
dim(bath.east_wall, label="2.40 m", offset=0.45)
dim(kitchen.east_wall, label="3.60 m", offset=0.45)
"#;

// ---------------------------------------------------------------------------------------
// wire
// ---------------------------------------------------------------------------------------

#[test]
fn wire_repro_01_button_variants_are_distinct_in_every_theme() {
    for theme in ["clean-light", "clean-dark", "blueprint"] {
        let src = WIRE_01.replace("theme(\"clean-dark\")", &format!("theme(\"{theme}\")"));
        let scene = assert_clean(&format!("wire/repro_01 {theme}"), &src);
        let ids = ["primary", "secondary", "danger"];
        let nodes: Vec<&SceneNode> = ids.iter().map(|id| node(&scene, id)).collect();
        assert_eq!(
            nodes
                .iter()
                .map(|n| n.presentation.button_variant)
                .collect::<Vec<_>>(),
            vec![
                Some(ButtonVariant::Primary),
                Some(ButtonVariant::Secondary),
                Some(ButtonVariant::Danger)
            ]
        );
        for i in 0..3 {
            for j in (i + 1)..3 {
                let (a, b) = (nodes[i], nodes[j]);
                assert_ne!(
                    (a.fill, a.stroke, a.text_color),
                    (b.fill, b.stroke, b.text_color),
                    "{theme}: {} vs {}",
                    a.id,
                    b.id
                );
                assert_eq!(a.label, b.label);
                assert!((a.rect.width() - b.rect.width()).abs() < 1e-9);
                assert!((a.rect.height() - b.rect.height()).abs() < 1e-9);
            }
        }
    }
    // Unrecognized variants retain the default treatment.
    let scene = assert_clean(
        "wire/repro_01 unknown variant",
        "pack(\"wire\")\na = btn(\"Run\", variant=\"ghost\", w=136, h=48)\nb = btn(\"Run\", w=136, h=48) | east_of(a, gap=16) | align_top(a)\n",
    );
    let (a, b) = (node(&scene, "a"), node(&scene, "b"));
    assert_eq!(
        (a.fill, a.stroke, a.text_color),
        (b.fill, b.stroke, b.text_color)
    );
    assert_eq!(a.presentation.button_variant, None);
}

#[test]
fn wire_repro_02_disabled_button_is_distinct_and_keeps_target() {
    let scene = assert_clean("wire/repro_02", WIRE_02);
    let (on, off) = (node(&scene, "enabled"), node(&scene, "disabled"));
    assert!(!on.presentation.disabled && off.presentation.disabled);
    assert_ne!(
        (on.fill, on.stroke, on.text_color),
        (off.fill, off.stroke, off.text_color)
    );
    assert_eq!(on.label, off.label);
    assert!(off.rect.width() >= 44.0 && off.rect.height() >= 44.0);
    assert_eq!(on.rect.width(), off.rect.width());
    // A disabled style does not exempt a control from geometry checks.
    let out = compile(
        "wire/repro_02 undersized disabled",
        "pack(\"wire\")\nd = btn(\"Run\", disabled=true, w=136, h=40)\n",
    );
    assert!(has(&out, Severity::Error, DiagnosticCode::Clearance, "d"));
}

#[test]
fn wire_repro_03_close_affordance_only_on_dismissible_modal() {
    let scene = assert_clean("wire/repro_03", WIRE_03);
    let (closable, locked) = (node(&scene, "closable"), node(&scene, "locked"));
    assert_eq!(closable.presentation.dismissible, Some(true));
    assert_eq!(locked.presentation.dismissible, Some(false));
    let chrome = |n: &SceneNode| container_header_obstacles(n, None).len();
    assert_eq!(
        chrome(closable),
        chrome(locked) + 1,
        "X and its obstacle only when dismissible"
    );

    // Omitted modals keep the historical X; screens keep their dots.
    let scene = assert_clean(
        "wire/repro_03 defaults",
        "pack(\"wire\")\nm = modal(\"Confirm\", w=184, h=88)\nx = modal(\"Confirm\", dismissible=true, w=184, h=88) | east_of(m, gap=24) | align_top(m)\ns = screen(\"Home\", w=184, h=88) | east_of(x, gap=24) | align_top(x)\n",
    );
    assert_eq!(node(&scene, "m").presentation.dismissible, None);
    assert_eq!(chrome(node(&scene, "m")), chrome(node(&scene, "x")));
    assert!(chrome(node(&scene, "s")) > 1, "screen dots retained");
}

#[test]
fn wire_repro_04_nav_heading_keeps_items() {
    let scene = assert_clean("wire/repro_04", WIRE_04);
    assert_eq!(node(&scene, "items_only").label, "Queue\nAudit");
    assert_eq!(
        node(&scene, "items_and_title").label,
        "Sections\nQueue\nAudit"
    );
    let scene = assert_clean(
        "wire/repro_04 horizontal",
        "pack(\"wire\")\nn = nav(\"Sections\", items=[\"Queue\", \"Audit\"], focus_order=1)\nt = nav(\"Only title\", focus_order=2) | south_of(n, gap=16) | align_left(n)\n",
    );
    assert_eq!(node(&scene, "n").label, "Sections · Queue · Audit");
    assert_eq!(node(&scene, "t").label, "Only title");
}

#[test]
fn wire_repro_05_one_star_per_required_field() {
    let scene = assert_clean("wire/repro_05", WIRE_05);
    let (req, opt, wide) = (
        node(&scene, "required"),
        node(&scene, "optional"),
        node(&scene, "wide_required"),
    );
    // 78 px: inline star cannot fit, so a separate measured corner marker is attached.
    assert_eq!(req.label, "Responder");
    let marker = req
        .presentation
        .required_marker
        .expect("corner marker at 78 px");
    assert!(marker.ink.x0 >= 3.0 && marker.ink.x1 <= req.rect.width() - 3.0);
    assert!(marker.ink.y0 >= 3.0 && marker.ink.y1 <= req.rect.height() - 3.0);
    // 124 px: inline star, never duplicated.
    assert_eq!(wide.label, "Responder *");
    assert!(wide.presentation.required_marker.is_none());
    // Optional: none.
    assert_eq!(opt.label, "Responder");
    assert!(opt.presentation.required_marker.is_none());

    // No safe corner: OVERFLOW instead of silently dropping the marker.
    let out = compile(
        "wire/repro_05 no room",
        "pack(\"wire\")\nf = form_field(\"Responder on call\", placeholder=\"Primary\", required=true, w=96, h=44)\n",
    );
    let scene = out.scene.as_ref().expect("scene");
    let f = node(scene, "f");
    assert!(
        f.label.contains('*')
            || f.presentation.required_marker.is_some()
            || has(
                &out,
                Severity::Error,
                DiagnosticCode::Overflow,
                "f.required"
            ),
        "required state must be visible or diagnosed: {:?}",
        summary(&out)
    );
}

#[test]
fn authored_required_stars_survive_fit_and_retry_verbatim() {
    for (label, placeholder) in [
        ("* Email", ""),
        ("Email*", ""),
        ("Email* ", ""),
        ("Email", "* required"),
    ] {
        let src = format!(
            "pack(\"wire\")\nf=form_field(\"{label}\",placeholder=\"{placeholder}\",required=true,w=160,h=64)\n"
        );
        for extra in [
            "",
            "s=screen(\"\",pad=0,w=92,h=48) | east_of(f,gap=32) { u=form_field(\"Username\",pad=15,required=true) }\n",
        ] {
            let scene = assert_clean("authored marker", &format!("{src}{extra}"));
            let field = node(&scene, "f");
            assert_eq!(field.label, label);
            assert_eq!(field.sublabel.as_deref().unwrap_or(""), placeholder);
            assert!(field.presentation.required_marker.is_none());
            assert_eq!(
                render_svg(&scene).matches('*').count(),
                if extra.is_empty() { 1 } else { 2 }
            );
            if !extra.is_empty() {
                let u = node(&scene, "u");
                assert_eq!(u.label, "Username");
                assert!(u.presentation.required_marker.is_some());
            }
        }
    }
    let email = assert_clean(
        "constrained email",
        "pack(\"wire\")\nf=form_field(\"Email\",required=true,w=45,h=48)",
    );
    assert_eq!(node(&email, "f").label, "Email");
    assert!(node(&email, "f").presentation.required_marker.is_some());
    let no_fit = compile(
        "no fit",
        "pack(\"wire\")\nf=form_field(\"MMMMM\",placeholder=\"MMMMM\",required=true,w=44,h=44)",
    );
    assert!(has(
        &no_fit,
        Severity::Error,
        DiagnosticCode::Overflow,
        "f.required"
    ));
}

#[test]
fn wire_repro_06_pane_focus_order() {
    assert_clean("wire/repro_06", WIRE_06);
    // A genuine within-pane inversion still warns.
    let swapped = WIRE_06
        .replace("focus_order=1)", "focus_order=9)")
        .replace("focus_order=2)", "focus_order=1)")
        .replace("focus_order=9)", "focus_order=2)");
    let out = compile("wire/repro_06 same-pane inversion", &swapped);
    assert!(
        has(&out, Severity::Warning, DiagnosticCode::Alignment, "queues"),
        "{:?}",
        summary(&out)
    );
    // Duplicates are checked across groups within the whole screen.
    let dup = WIRE_06.replace("focus_order=3)", "focus_order=2)");
    let out = compile("wire/repro_06 duplicate across panes", &dup);
    assert!(
        has(
            &out,
            Severity::Warning,
            DiagnosticCode::Alignment,
            "archive <-> query"
        ),
        "{:?}",
        summary(&out)
    );
    // Overlapping sibling panes fall back to row-first ranking: see
    // `wire::tests::grouped_reading_ranks_orders_panes_and_rejects_overlapping_blocks`.
    // Independent modal scopes keep their own sequence.
    assert_clean(
        "wire/repro_06 modal scope",
        &format!(
            "{WIRE_06}m = modal(\"M\", w=200, h=140) | east_of(workspace, gap=40) | align_top(workspace) {{\n    ok = btn(\"OK\", w=102, h=44, focus_order=1)\n}}\n"
        ),
    );
}

#[test]
fn wire_repro_07_fork_labels_clear_frames() {
    let scene = assert_clean("wire/repro_07", WIRE_07);
    let tokens = ThemeTokens::for_theme(ThemeId::CleanDark);
    for label in &scene.labels {
        for frame in scene.nodes.iter().filter(|n| n.kind.is_container()) {
            for strip in frame_stroke_rects(frame, tokens) {
                assert!(
                    label.rect.intersection_area(&strip) <= 0.0,
                    "{} crosses {} frame",
                    label.id,
                    frame.id
                );
            }
        }
    }
}

#[test]
fn wire_repro_08_route_avoids_unrelated_screen() {
    let scene = assert_clean("wire/repro_08", WIRE_08);
    let body = node(&scene, "unrelated").rect;
    for edge in &scene.edges {
        for pair in edge.points.windows(2) {
            assert!(
                !seg_hits_rect(pair[0], pair[1], body),
                "{} enters `unrelated`",
                edge.id
            );
        }
    }
    for label in &scene.labels {
        assert!(
            label.rect.intersection_area(&body) <= 0.0,
            "{} on `unrelated`",
            label.id
        );
    }
}

#[test]
fn wire_oracle_repros_compile_clean() {
    // 09, 10 and 13 are external-oracle classifications. The producer output is clean.
    let scene = assert_clean("wire/repro_09", WIRE_09);
    assert!(node(&scene, "confirm").rect.height() >= 44.0);
    assert_clean("wire/repro_10", WIRE_10);
    let scene = assert_clean("wire/repro_13", WIRE_13);
    let start = node(&scene, "start").rect;
    assert!((start.width() - 136.0).abs() < 1e-9 && (start.height() - 44.0).abs() < 1e-9);
}

#[test]
fn wire_repro_11_placeholder_overflow_control() {
    let out = assert_strict_negative(
        "wire/repro_11",
        WIRE_11,
        &[(DiagnosticCode::Overflow, "reason")],
    );
    let d = &out.report.errors[0];
    assert!((d.measured.unwrap_or_default() - 56.12).abs() < 0.05 || d.message.contains("56.1"));
    assert_clean("wire/repro_11 at 64 px", &WIRE_11.replace("h=46", "h=64"));
}

#[test]
fn wire_repro_12_touch_target_control() {
    assert_strict_negative(
        "wire/repro_12",
        WIRE_12,
        &[(DiagnosticCode::Clearance, "ack")],
    );
    assert_clean("wire/repro_12 at 44 px", &WIRE_12.replace("h=40", "h=44"));
}

#[test]
fn wire_draft_retains_overflow_and_pager_clearance() {
    assert_strict_negative(
        "wire/draft",
        WIRE_DRAFT,
        &[
            (DiagnosticCode::Overflow, "reason"),
            (DiagnosticCode::Clearance, "ack"),
        ],
    );
    let out = compile("wire/draft", WIRE_DRAFT);
    assert!(
        out.report
            .warnings
            .iter()
            .all(|d| d.code != DiagnosticCode::Alignment),
        "pane-by-pane focus order is coherent: {:?}",
        summary(&out)
    );
    let scene = out.scene.expect("scene");
    // Required fields: severity has a star, owner too; reason is optional.
    for id in ["severity", "owner"] {
        let n = node(&scene, id);
        assert!(
            n.label.contains('*') ^ n.presentation.required_marker.is_some(),
            "{id}: exactly one visible star"
        );
    }
    assert_eq!(
        node(&scene, "approval").presentation.dismissible,
        Some(true)
    );
    assert!(node(&scene, "archive").presentation.disabled);
    assert_eq!(
        node(&scene, "close_incident").presentation.button_variant,
        Some(ButtonVariant::Danger)
    );

    let repaired = WIRE_DRAFT
        .replace(
            "required=false, w=228, h=46, focus_order=9",
            "required=false, w=228, h=64, focus_order=9",
        )
        .replace("w=264, h=40, focus_order=2", "w=264, h=44, focus_order=2")
        .replace(
            "inspector = group(\"Incident inspector\", w=266, h=304",
            "inspector = group(\"Incident inspector\", w=266, h=330",
        )
        .replace(
            "sidebar = group(\"Queues\", w=182, h=304",
            "sidebar = group(\"Queues\", w=182, h=330",
        )
        .replace(
            "results = group(\"Search and filters\", w=294, h=304",
            "results = group(\"Search and filters\", w=294, h=330",
        )
        .replace("w=822, h=548", "w=822, h=574");
    assert_clean("wire/draft repaired", &repaired);
}
