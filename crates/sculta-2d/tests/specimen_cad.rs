//! Permanent Phase 3 regression suite for `cad2d` specimens v2 (`CAD-D01`–`CAD-D07`, `draft.pipe`).

use sculta_2d::{
    CompileConfig, EvalRequest, InspectRequest, SceneSession, compile_source,
    compile_source_with_assets,
};
use sculta_core::host::MemoryAssetStore;
use sculta_core::lint::{DiagnosticCode, Severity};
use sculta_core::mcp::ExitCode;
use sculta_scene2d::{
    FontRegistry, Scene2D, SceneGraphic, compute_dimension_geometry, parse_dxf_summary, render_dxf,
    render_svg,
};

fn test_fonts() -> FontRegistry {
    FontRegistry::from_slices([
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf").as_slice(),
    ])
}

fn specimen_assets() -> MemoryAssetStore {
    let mut store = MemoryAssetStore::new();
    store
        .insert(
            "assets/use_translation.svg",
            include_bytes!("specimens_v2/cad2d/assets/use_translation.svg").to_vec(),
        )
        .expect("insert use_translation.svg");
    store
        .insert(
            "assets/manifold_plan.svg",
            include_bytes!("specimens_v2/cad2d/assets/manifold_plan.svg").to_vec(),
        )
        .expect("insert manifold_plan.svg");
    store
        .insert(
            "assets/manifold_plan.svg.sculta-meta.json",
            include_bytes!("specimens_v2/cad2d/assets/manifold_plan.svg.sculta-meta.json").to_vec(),
        )
        .expect("insert manifold_plan.svg.sculta-meta.json");
    store
        .insert(
            "assets/manifold_plan_control.svg",
            include_bytes!("specimens_v2/cad2d/assets/manifold_plan_control.svg").to_vec(),
        )
        .expect("insert manifold_plan_control.svg");
    store
        .insert(
            "assets/manifold_plan_control.svg.sculta-meta.json",
            include_bytes!("specimens_v2/cad2d/assets/manifold_plan_control.svg.sculta-meta.json")
                .to_vec(),
        )
        .expect("insert manifold_plan_control.svg.sculta-meta.json");
    store
        .insert(
            "assets/manifold_elevation.svg",
            include_bytes!("specimens_v2/cad2d/assets/manifold_elevation.svg").to_vec(),
        )
        .expect("insert manifold_elevation.svg");
    store
        .insert(
            "assets/manifold_elevation.svg.sculta-meta.json",
            include_bytes!("specimens_v2/cad2d/assets/manifold_elevation.svg.sculta-meta.json")
                .to_vec(),
        )
        .expect("insert manifold_elevation.svg.sculta-meta.json");
    store
}

fn to_world(scene: &Scene2D, pt: [f64; 2]) -> [f64; 2] {
    let origin = scene.world_origin.unwrap_or([0.0, 0.0]);
    let s = scene.unit_scale;
    [
        pt[0] / s - origin[0],
        (scene.height - pt[1]) / s - origin[1],
    ]
}

fn bounds_world(pts: &[[f64; 2]]) -> [f64; 4] {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in pts {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    [min_x, min_y, max_x, max_y]
}

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn scene_hatch_lines_world(scene: &Scene2D) -> Vec<([f64; 2], [f64; 2])> {
    scene
        .graphics
        .iter()
        .filter_map(|g| match g {
            SceneGraphic::Line { layer, p0, p1, .. } if layer == "HATCH" => {
                Some((to_world(scene, *p0), to_world(scene, *p1)))
            }
            _ => None,
        })
        .collect()
}

fn point_inside_obround(p: [f64; 2], x_left: f64, x_right: f64, cy: f64, r: f64, tol: f64) -> bool {
    let inner_r = (r - tol).max(0.0);
    if p[0] >= x_left && p[0] <= x_right && (p[1] - cy).abs() < inner_r {
        return true;
    }
    if (p[0] - x_left).hypot(p[1] - cy) < inner_r {
        return true;
    }
    if (p[0] - x_right).hypot(p[1] - cy) < inner_r {
        return true;
    }
    false
}

fn hatch_length_inside_obround(
    segs: &[([f64; 2], [f64; 2])],
    x_left: f64,
    x_right: f64,
    cy: f64,
    r: f64,
) -> f64 {
    let mut inside_len = 0.0;
    for &(a, b) in segs {
        let steps = 64usize;
        let seg_len = (b[0] - a[0]).hypot(b[1] - a[1]);
        let ds = seg_len / steps as f64;
        for i in 0..steps {
            let t = (i as f64 + 0.5) / steps as f64;
            let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            if point_inside_obround(p, x_left, x_right, cy, r, 1e-4) {
                inside_len += ds;
            }
        }
    }
    inside_len
}

#[derive(Debug, Default)]
struct DxfEntity {
    kind: String,
    pairs: Vec<(String, String)>,
}

impl DxfEntity {
    fn f64_group(&self, code: &str) -> Option<f64> {
        self.pairs
            .iter()
            .find(|(c, _)| c == code)
            .and_then(|(_, v)| v.parse::<f64>().ok())
    }

    fn i32_group(&self, code: &str) -> Option<i32> {
        self.pairs
            .iter()
            .find(|(c, _)| c == code)
            .and_then(|(_, v)| v.parse::<i32>().ok())
    }

    fn str_group(&self, code: &str) -> Option<&str> {
        self.pairs
            .iter()
            .find(|(c, _)| c == code)
            .map(|(_, v)| v.as_str())
    }

    fn has_pair(&self, code: &str, value: &str) -> bool {
        self.pairs.iter().any(|(c, v)| c == code && v == value)
    }

    fn lwpolyline_vertices(&self) -> Vec<[f64; 2]> {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for (c, v) in &self.pairs {
            if c == "10"
                && let Ok(x) = v.parse::<f64>()
            {
                xs.push(x);
            } else if c == "20"
                && let Ok(y) = v.parse::<f64>()
            {
                ys.push(y);
            }
        }
        xs.into_iter().zip(ys).map(|(x, y)| [x, y]).collect()
    }
}

fn parse_dxf_section_entities(dxf: &str, section_name: &str) -> Vec<DxfEntity> {
    let lines: Vec<&str> = dxf.lines().collect();
    let mut out = Vec::new();
    let mut in_section = false;
    let mut i = 0;
    while i + 1 < lines.len() {
        let code = lines[i].trim();
        let val = lines[i + 1].trim();
        if code == "0" && val == "SECTION" && i + 3 < lines.len() {
            if lines[i + 2].trim() == "2" && lines[i + 3].trim() == section_name {
                in_section = true;
                i += 4;
                continue;
            }
        } else if code == "0" && val == "ENDSEC" && in_section {
            break;
        } else if in_section && code == "0" {
            let mut ent = DxfEntity {
                kind: val.to_owned(),
                pairs: Vec::new(),
            };
            i += 2;
            while i + 1 < lines.len() && lines[i].trim() != "0" {
                ent.pairs
                    .push((lines[i].trim().to_owned(), lines[i + 1].trim().to_owned()));
                i += 2;
            }
            out.push(ent);
            continue;
        }
        i += 2;
    }
    out
}

fn assert_cad_strict_rollback(
    name: &str,
    src: &str,
    assets: Option<MemoryAssetStore>,
    expected_errors: &[(DiagnosticCode, &str)],
) -> (String, String) {
    let compile_with_mode = |strict: bool| match &assets {
        Some(store) => compile_source_with_assets(
            src,
            &test_fonts(),
            store,
            CompileConfig {
                strict,
                ..CompileConfig::default()
            },
        ),
        None => compile_source(
            src,
            &test_fonts(),
            CompileConfig {
                strict,
                ..CompileConfig::default()
            },
        ),
    };
    let out = compile_with_mode(true).unwrap_or_else(|e| panic!("{name}: compile error {e:?}"));
    assert_eq!(out.exit_code(), ExitCode::StrictLintFailure, "{name}");
    let mut got: Vec<(DiagnosticCode, String)> = out
        .report
        .errors
        .iter()
        .map(|d| (d.code, d.target.clone().unwrap_or_default()))
        .collect();
    got.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()).then_with(|| a.1.cmp(&b.1)));
    let mut want: Vec<(DiagnosticCode, String)> = expected_errors
        .iter()
        .map(|(c, t)| (*c, (*t).to_owned()))
        .collect();
    want.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()).then_with(|| a.1.cmp(&b.1)));
    assert_eq!(
        got, want,
        "{name}: unexpected strict error set: {:?}",
        out.report.errors
    );

    let mut session = match assets.clone() {
        Some(store) => SceneSession::with_fonts_and_assets(test_fonts(), Box::new(store)),
        None => SceneSession::with_fonts(test_fonts()),
    };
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
        "{name}: strict failure must leave no committed source"
    );
    assert!(
        session.export_svg_memory().is_err(),
        "{name}: strict failure must leave no exportable SVG"
    );
    assert!(
        session.export_dxf_memory().is_err(),
        "{name}: strict failure must leave no exportable DXF"
    );

    let loose = compile_with_mode(false).unwrap_or_else(|e| panic!("{name}: loose compile {e:?}"));
    assert_eq!(
        loose.exit_code(),
        ExitCode::Success,
        "{name}: non-strict rerun must succeed"
    );
    let mut got_loose: Vec<(DiagnosticCode, String)> = loose
        .report
        .errors
        .iter()
        .map(|d| (d.code, d.target.clone().unwrap_or_default()))
        .collect();
    got_loose.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()).then_with(|| a.1.cmp(&b.1)));
    assert_eq!(
        got_loose, got,
        "{name}: non-strict rerun must retain identical error set"
    );

    let relaxed = session.eval(EvalRequest {
        code: src.to_owned(),
        strict: false,
        ..EvalRequest::default()
    });
    assert_eq!(
        relaxed.exit_code,
        ExitCode::Success,
        "{name}: non-strict eval must succeed"
    );
    assert_eq!(session.revision(), 1, "{name}: non-strict eval commits");
    let loose_scene = loose.scene.as_ref().expect("non-strict scene");
    let svg = render_svg(loose_scene);
    assert!(svg.contains("<svg"), "{name}: non-strict SVG");
    let dxf = render_dxf(loose_scene).expect("non-strict DXF");
    assert!(dxf.contains("ENTITIES"), "{name}: non-strict DXF");
    (svg, dxf)
}

fn dxf_hatch_lines(dxf: &str) -> Vec<([f64; 2], [f64; 2])> {
    parse_dxf_section_entities(dxf, "ENTITIES")
        .into_iter()
        .filter(|e| e.kind == "LINE" && e.str_group("8") == Some("HATCH"))
        .map(|e| {
            (
                [
                    e.f64_group("10").expect("dxf line x0"),
                    e.f64_group("20").expect("dxf line y0"),
                ],
                [
                    e.f64_group("11").expect("dxf line x1"),
                    e.f64_group("21").expect("dxf line y1"),
                ],
            )
        })
        .collect()
}

fn assert_intact_horizontal_hatch_span(
    label: &str,
    scene: &Scene2D,
    y_target: f64,
    x_min_expected: f64,
    x_max_expected: f64,
) {
    let svg_spans: Vec<(f64, f64)> = scene_hatch_lines_world(scene)
        .into_iter()
        .filter(|&(a, b)| approx(a[1], b[1], 1e-5) && approx(a[1], y_target, 1e-3))
        .map(|(a, b)| (a[0].min(b[0]), a[0].max(b[0])))
        .collect();
    assert_eq!(
        svg_spans.len(),
        1,
        "{label}: expected 1 intact SVG hatch span at Y={y_target}, got {svg_spans:?}"
    );
    assert!(
        approx(svg_spans[0].0, x_min_expected, 1e-4)
            && approx(svg_spans[0].1, x_max_expected, 1e-4),
        "{label}: SVG span at Y={y_target} got {:?}, expected [{x_min_expected}, {x_max_expected}]",
        svg_spans[0]
    );

    let dxf = render_dxf(scene).expect("dxf");
    let dxf_spans: Vec<(f64, f64)> = dxf_hatch_lines(&dxf)
        .into_iter()
        .filter(|&(a, b)| approx(a[1], b[1], 1e-5) && approx(a[1], y_target, 1e-3))
        .map(|(a, b)| (a[0].min(b[0]), a[0].max(b[0])))
        .collect();
    assert_eq!(
        dxf_spans.len(),
        1,
        "{label}: expected 1 intact DXF hatch span at Y={y_target}, got {dxf_spans:?}"
    );
    assert!(
        approx(dxf_spans[0].0, x_min_expected, 1e-4)
            && approx(dxf_spans[0].1, x_max_expected, 1e-4),
        "{label}: DXF span at Y={y_target} got {:?}, expected [{x_min_expected}, {x_max_expected}]",
        dxf_spans[0]
    );
}

fn count_dxf_closed_contours(dxf: &str) -> usize {
    let is_profile_layer = |layer: &str| {
        let up = layer.to_ascii_uppercase();
        !matches!(
            up.as_str(),
            "CENTERLINE"
                | "DIMS"
                | "DIMENSION"
                | "HATCH"
                | "PROJECTION"
                | "ANNOTATIONS"
                | "CONSTRUCTION"
                | "DEFPOINTS"
        )
    };
    let entities = parse_dxf_section_entities(dxf, "ENTITIES");
    let mut count = 0usize;
    let mut open_edges: Vec<([f64; 2], [f64; 2])> = Vec::new();
    for ent in &entities {
        let layer = ent.str_group("8").unwrap_or("0");
        if !is_profile_layer(layer) {
            continue;
        }
        match ent.kind.as_str() {
            "LWPOLYLINE" => {
                let closed = ent.i32_group("70").is_some_and(|f| (f & 1) != 0);
                let verts = ent.lwpolyline_vertices();
                if closed && verts.len() >= 3 {
                    count += 1;
                } else if verts.len() >= 2 {
                    for win in verts.windows(2) {
                        open_edges.push((win[0], win[1]));
                    }
                }
            }
            "CIRCLE" => count += 1,
            "LINE" => {
                if let (Some(x0), Some(y0), Some(x1), Some(y1)) = (
                    ent.f64_group("10"),
                    ent.f64_group("20"),
                    ent.f64_group("11"),
                    ent.f64_group("21"),
                ) {
                    open_edges.push(([x0, y0], [x1, y1]));
                }
            }
            "ARC" => {
                if let (Some(cx), Some(cy), Some(r), Some(s_deg), Some(e_deg)) = (
                    ent.f64_group("10"),
                    ent.f64_group("20"),
                    ent.f64_group("40"),
                    ent.f64_group("50"),
                    ent.f64_group("51"),
                ) {
                    let s = s_deg.to_radians();
                    let e = e_deg.to_radians();
                    open_edges.push((
                        [cx + r * s.cos(), cy + r * s.sin()],
                        [cx + r * e.cos(), cy + r * e.sin()],
                    ));
                }
            }
            _ => {}
        }
    }

    // Count connected strictly degree-2 closed loops among open profile edges.
    let mut nodes: Vec<[f64; 2]> = Vec::new();
    let mut adj: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut get_node = |pt: [f64; 2]| -> usize {
        if let Some(idx) = nodes
            .iter()
            .position(|&n| (n[0] - pt[0]).hypot(n[1] - pt[1]) <= 1e-4)
        {
            idx
        } else {
            let idx = nodes.len();
            nodes.push(pt);
            idx
        }
    };
    for (ei, &(p0, p1)) in open_edges.iter().enumerate() {
        let u = get_node(p0);
        let v = get_node(p1);
        let needed = u.max(v) + 1;
        while adj.len() < needed {
            adj.push(Vec::new());
        }
        adj[u].push((ei, v));
        if u != v {
            adj[v].push((ei, u));
        }
    }
    let mut visited = vec![false; nodes.len()];
    for start in 0..nodes.len() {
        if visited[start] || adj[start].is_empty() {
            continue;
        }
        let mut comp_nodes = Vec::new();
        let mut comp_edges = std::collections::BTreeSet::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(u) = stack.pop() {
            comp_nodes.push(u);
            for &(ei, v) in &adj[u] {
                comp_edges.insert(ei);
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        if comp_nodes.len() >= 2
            && comp_edges.len() == comp_nodes.len()
            && comp_nodes.iter().all(|&u| adj[u].len() == 2)
        {
            count += 1;
        }
    }
    count
}

#[test]
fn cad_repro_01_use_translation_matches_direct_group() {
    let fonts = test_fonts();
    let mut assets = specimen_assets();
    let direct_svg =
        br##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="45" viewBox="0 0 100 45">
  <g transform="translate(15 10)"><rect width="13" height="8" fill="none" stroke="#000"/></g>
  <rect x="55" y="10" width="13" height="8" fill="none" stroke="#000"/>
</svg>"##;
    assets
        .insert("assets/use_direct_control.svg", direct_svg.to_vec())
        .expect("insert direct control");

    let src = include_str!("specimens_v2/cad2d/repros/repro_01_use_translation.pipe");
    let control_src = src.replace("use_translation.svg", "use_direct_control.svg");

    let out = compile_source_with_assets(src, &fonts, &assets, CompileConfig::default())
        .expect("repro_01 compiles");
    let ctrl = compile_source_with_assets(&control_src, &fonts, &assets, CompileConfig::default())
        .expect("control compiles");

    assert!(out.report.ok && out.report.is_clean(), "{:?}", out.report);
    assert!(
        ctrl.report.ok && ctrl.report.is_clean(),
        "{:?}",
        ctrl.report
    );

    let scene = out.scene.expect("scene");
    let ctrl_scene = ctrl.scene.expect("control scene");

    let mut rect_bounds: Vec<[f64; 4]> = scene
        .graphics
        .iter()
        .filter_map(|g| match g {
            SceneGraphic::Polyline { layer, points, .. } if layer == "PROJECTION" => {
                let wpts: Vec<[f64; 2]> = points.iter().map(|&p| to_world(&scene, p)).collect();
                Some(bounds_world(&wpts))
            }
            _ => None,
        })
        .collect();
    rect_bounds.sort_by(|a, b| a[0].total_cmp(&b[0]));
    assert_eq!(rect_bounds.len(), 2);

    // Target world bounds: X 35..48 and 75..88, both Y 47..55 mm.
    for (got, expected) in rect_bounds
        .iter()
        .zip([[35.0, 47.0, 48.0, 55.0], [75.0, 47.0, 88.0, 55.0]])
    {
        for k in 0..4 {
            assert!(
                approx(got[k], expected[k], 1e-3),
                "repro_01 rect bound[{k}] got {}, expected {} (all={rect_bounds:?})",
                got[k],
                expected[k]
            );
        }
    }

    // Exact parity against direct-group control SVG & DXF.
    let mut ctrl_bounds: Vec<[f64; 4]> = ctrl_scene
        .graphics
        .iter()
        .filter_map(|g| match g {
            SceneGraphic::Polyline { layer, points, .. } if layer == "PROJECTION" => {
                let wpts: Vec<[f64; 2]> =
                    points.iter().map(|&p| to_world(&ctrl_scene, p)).collect();
                Some(bounds_world(&wpts))
            }
            _ => None,
        })
        .collect();
    ctrl_bounds.sort_by(|a, b| a[0].total_cmp(&b[0]));
    assert_eq!(rect_bounds.len(), ctrl_bounds.len());
    for (a, b) in rect_bounds.iter().zip(ctrl_bounds.iter()) {
        for k in 0..4 {
            assert!(approx(a[k], b[k], 1e-6), "parity drift: {a:?} vs {b:?}");
        }
    }

    let dxf = render_dxf(&scene).expect("dxf");
    let dxf_summary = parse_dxf_summary(&dxf).expect("dxf summary");
    assert_eq!(dxf_summary.insunits, 4);
    let dxf_polys: Vec<[f64; 4]> = parse_dxf_section_entities(&dxf, "ENTITIES")
        .into_iter()
        .filter(|e| e.kind == "LWPOLYLINE" && e.str_group("8") == Some("PROJECTION"))
        .map(|e| bounds_world(&e.lwpolyline_vertices()))
        .collect();
    assert_eq!(dxf_polys.len(), 2);
}

#[test]
fn cad_repro_02_aligned_dimension_rotation() {
    let fonts = test_fonts();
    let src = include_str!("specimens_v2/cad2d/repros/repro_02_aligned_dimension_rotation.pipe");
    let out = compile_source(src, &fonts, CompileConfig::default()).expect("repro_02 compiles");
    assert!(
        out.report.ok && out.report.errors.is_empty(),
        "repro_02 must pass strict, got errors={:?} warnings={:?}",
        out.report.errors,
        out.report.warnings
    );

    let scene = out.scene.expect("scene");
    // Every dimension must carry baked FontInkMeasurer label_ink.
    for g in &scene.graphics {
        if let SceneGraphic::Dimension { label_ink, .. } = g {
            assert!(
                !label_ink.is_empty(),
                "expected populated label_ink on {g:?}"
            );
        }
    }

    let dxf = render_dxf(&scene).expect("dxf");
    let entities = parse_dxf_section_entities(&dxf, "ENTITIES");
    let dims: Vec<&DxfEntity> = entities.iter().filter(|e| e.kind == "DIMENSION").collect();
    assert_eq!(dims.len(), 3);

    // Witness lengths 40 (0 deg), 30 (90 deg), 50 (53.130102 deg).
    let mut found_40 = false;
    let mut found_30 = false;
    let mut found_50 = false;
    for d in dims {
        let meas = d.f64_group("42").expect("group 42");
        let x1 = d.f64_group("13").expect("group 13");
        let y1 = d.f64_group("23").expect("group 23");
        let x2 = d.f64_group("14").expect("group 14");
        let y2 = d.f64_group("24").expect("group 24");
        let witness_len = (x2 - x1).hypot(y2 - y1);
        let witness_ang = (y2 - y1).atan2(x2 - x1).to_degrees().rem_euclid(180.0);
        assert!(approx(meas, witness_len, 1e-4));

        if approx(witness_len, 40.0, 1e-3) {
            assert!(approx(witness_ang, 0.0, 1e-3));
            assert_eq!(d.i32_group("70"), Some(33));
            found_40 = true;
        } else if approx(witness_len, 30.0, 1e-3) {
            assert!(approx(witness_ang, 90.0, 1e-3));
            assert_eq!(d.i32_group("70"), Some(32));
            assert!(d.has_pair("100", "AcDbRotatedDimension"));
            let g50 = d.f64_group("50").expect("group 50 on vertical dim");
            assert!(approx(g50.rem_euclid(180.0), 90.0, 1e-4), "got {g50}");
            found_30 = true;
        } else if approx(witness_len, 50.0, 1e-3) {
            assert!(approx(witness_ang, 53.130102, 1e-4));
            assert_eq!(d.i32_group("70"), Some(32));
            assert!(d.has_pair("100", "AcDbRotatedDimension"));
            let g50 = d.f64_group("50").expect("group 50 on diagonal dim");
            assert!(approx(g50, 53.130102, 1e-4), "got {g50}");
            found_50 = true;
        }
    }
    assert!(found_40 && found_30 && found_50);
}

#[test]
fn cad_repro_03_stacked_dimension_overlap_and_companion() {
    let fonts = test_fonts();
    let src = include_str!("specimens_v2/cad2d/repros/repro_03_stacked_dimension_overlap.pipe");
    let out = compile_source(src, &fonts, CompileConfig::default()).expect("repro_03 compiles");
    assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
    assert!(
        out.report
            .errors
            .iter()
            .any(|d| d.code == DiagnosticCode::Collision && d.severity == Severity::Error),
        "expected COLLISION on stacked dims, got {:?}",
        out.report.errors
    );
    let expected: Vec<(DiagnosticCode, &str)> = out
        .report
        .errors
        .iter()
        .map(|d| (d.code, d.target.as_deref().unwrap_or("")))
        .collect();
    assert_cad_strict_rollback("cad_repro_03", src, None, &expected);

    let repaired = src.replace("offset=-8", "offset=-22");
    let ok = compile_source(&repaired, &fonts, CompileConfig::default()).expect("companion");
    assert!(ok.report.ok && ok.report.is_clean(), "{:?}", ok.report);
}

#[test]
fn cad_repro_04_dimension_outline_overlap_and_companion() {
    let fonts = test_fonts();
    let src = include_str!("specimens_v2/cad2d/repros/repro_04_dimension_outline_overlap.pipe");
    let out = compile_source(src, &fonts, CompileConfig::default()).expect("repro_04 compiles");
    assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
    assert!(
        out.report
            .errors
            .iter()
            .any(|d| d.code == DiagnosticCode::Collision && d.severity == Severity::Error),
        "expected COLLISION on outline vs 40 mm dim, got {:?}",
        out.report.errors
    );
    let expected: Vec<(DiagnosticCode, &str)> = out
        .report
        .errors
        .iter()
        .map(|d| (d.code, d.target.as_deref().unwrap_or("")))
        .collect();
    assert_cad_strict_rollback("cad_repro_04", src, None, &expected);

    let repaired = src.replace("offset=0", "offset=-28");
    let ok = compile_source(&repaired, &fonts, CompileConfig::default()).expect("companion");
    assert!(ok.report.ok && ok.report.is_clean(), "{:?}", ok.report);
    let dxf = render_dxf(ok.scene.as_ref().expect("scene")).expect("dxf");
    let dims: Vec<DxfEntity> = parse_dxf_section_entities(&dxf, "ENTITIES")
        .into_iter()
        .filter(|e| e.kind == "DIMENSION")
        .collect();
    assert_eq!(dims.len(), 1);
    let meas = dims[0].f64_group("42").expect("group 42 measurement");
    assert!(
        approx(meas, 40.0, 1e-4),
        "repaired cad_repro_04 must preserve original 40 mm measured span, got {meas}"
    );
}

#[test]
fn cad_repro_05_dimension_self_overlap_and_block_pose() {
    let fonts = test_fonts();
    let src = include_str!("specimens_v2/cad2d/repros/repro_05_dimension_self_overlap.pipe");
    let out = compile_source(src, &fonts, CompileConfig::default()).expect("repro_05 compiles");
    assert!(
        out.report.ok && out.report.errors.is_empty(),
        "repro_05 must pass strict, got errors={:?} warnings={:?}",
        out.report.errors,
        out.report.warnings
    );

    let scene = out.scene.expect("scene");
    let dims: Vec<_> = scene
        .graphics
        .iter()
        .filter_map(|g| match g {
            SceneGraphic::Dimension {
                label, label_ink, ..
            } => {
                assert!(!label_ink.is_empty(), "missing baked label_ink on {label}");
                let geom = compute_dimension_geometry(g).expect("dim geometry");
                Some((label.clone(), geom))
            }
            _ => None,
        })
        .collect();
    assert_eq!(dims.len(), 2);

    // Ensure vertical 75 mm label is rotated to readable ±90°.
    let lin = dims.iter().find(|(l, _)| l == "75 mm").expect("75 mm dim");
    assert!(
        approx(lin.1.rotation_deg.abs(), 90.0, 1e-3),
        "expected ±90° rotation for vertical 75 mm, got {}",
        lin.1.rotation_deg
    );

    // DXF anonymous block must contain rotated TEXT/MTEXT matching scene pose.
    let dxf = render_dxf(&scene).expect("dxf");
    let blocks = parse_dxf_section_entities(&dxf, "BLOCKS");
    let block_texts: Vec<&DxfEntity> = blocks
        .iter()
        .filter(|e| e.kind == "TEXT" || e.kind == "MTEXT")
        .collect();
    assert!(
        block_texts.len() >= 2,
        "expected >= 2 block text entities, got {}",
        block_texts.len()
    );
    assert!(
        block_texts
            .iter()
            .any(|t| t
                .f64_group("50")
                .is_some_and(|ang| approx(ang.abs(), 90.0, 1e-2))),
        "expected rotated 90° dimension text inside DXF anonymous block"
    );
}

#[test]
fn cad_repro_06_composite_slot_hatch_and_negative_controls() {
    let fonts = test_fonts();
    let src = include_str!("specimens_v2/cad2d/repros/repro_06_composite_slot_hatch.pipe");
    let out = compile_source(src, &fonts, CompileConfig::default()).expect("repro_06 compiles");
    assert!(out.report.ok && out.report.is_clean(), "{:?}", out.report);

    let scene = out.scene.expect("scene");
    let segs = scene_hatch_lines_world(&scene);
    assert!(!segs.is_empty(), "expected outer plate hatch segments");
    let leaked = hatch_length_inside_obround(&segs, 44.0, 77.0, 47.0, 9.0);
    assert!(
        leaked <= 1e-6,
        "expected zero hatch length inside obround slot core & semicircles, got {leaked}"
    );

    // Verify DXF carries the exact same cleared slot.
    let dxf = render_dxf(&scene).expect("dxf");
    let dxf_hatch: Vec<([f64; 2], [f64; 2])> = parse_dxf_section_entities(&dxf, "ENTITIES")
        .into_iter()
        .filter(|e| e.kind == "LINE" && e.str_group("8") == Some("HATCH"))
        .map(|e| {
            (
                [e.f64_group("10").unwrap(), e.f64_group("20").unwrap()],
                [e.f64_group("11").unwrap(), e.f64_group("21").unwrap()],
            )
        })
        .collect();
    assert_eq!(dxf_hatch.len(), segs.len());
    assert!(hatch_length_inside_obround(&dxf_hatch, 44.0, 77.0, 47.0, 9.0) <= 1e-6);

    // Control 1: reordered segments + reversed winding + separate custom layer ("SLOT").
    let reordered = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true, layer="OUTLINE")
bottom = poly(points=[[77,38],[44,38]], closed=false, layer="SLOT")
right = arc(cx=77, cy=47, r=9, start=270, end=90, ccw=true, layer="SLOT")
top = poly(points=[[44,56],[77,56]], closed=false, layer="SLOT")
left = arc(cx=44, cy=47, r=9, start=270, end=90, ccw=false, layer="SLOT")
hatch(target=plate, pattern="ansi31", spacing=6)
"#;
    let out_r = compile_source(reordered, &fonts, CompileConfig::default()).expect("reordered");
    assert!(
        out_r.report.ok && out_r.report.is_clean(),
        "{:?}",
        out_r.report
    );
    let segs_r = scene_hatch_lines_world(&out_r.scene.expect("scene"));
    assert_eq!(segs_r.len(), segs.len());
    assert!(hatch_length_inside_obround(&segs_r, 44.0, 77.0, 47.0, 9.0) <= 1e-6);

    // Control 2: open near-miss (0.05 mm gap) must NOT erase material!
    let open_miss = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true, layer="OUTLINE")
left = arc(cx=44, cy=47, r=9, start=90, end=270, ccw=true, layer="OUTLINE")
right = arc(cx=77, cy=47, r=9, start=90, end=270, ccw=false, layer="OUTLINE")
top = poly(points=[[44,56],[76.95,56]], closed=false, layer="OUTLINE")
bottom = poly(points=[[44,38],[77,38]], closed=false, layer="OUTLINE")
hatch(target=plate, pattern="ansi31", spacing=6)
"#;
    let out_open = compile_source(open_miss, &fonts, CompileConfig::default()).expect("open miss");
    assert_eq!(out_open.report.warnings.len(), 1);
    assert_eq!(
        out_open.report.warnings[0].code,
        DiagnosticCode::DataInkHygiene
    );
    let segs_open = scene_hatch_lines_world(&out_open.scene.expect("scene"));
    assert!(
        hatch_length_inside_obround(&segs_open, 44.0, 77.0, 47.0, 9.0) > 20.0,
        "open near-miss must NOT silently erase hatch material"
    );

    let plate = open_miss.split("left =").next().unwrap();
    let hatch = "hatch(target=plate, pattern=\"ansi31\", spacing=6)";
    let control =
        compile_source(&format!("{plate}{hatch}"), &fonts, CompileConfig::default()).unwrap();
    let intact = scene_hatch_lines_world(&control.scene.unwrap());
    assert_eq!(segs_open, intact);
    for (extra, expected) in [
        (
            "a=poly(points=[[44,38],[77,56],[44,56]],closed=false)\nb=poly(points=[[44,56],[77,38],[44,38]],closed=false)",
            1,
        ),
        (
            "a=poly(points=[[44,38],[77,38],[77,56]],closed=false)\nb=poly(points=[[77,56.00005],[44,56],[44,38.00005]],closed=false)",
            1,
        ),
        (
            "a=poly(points=[[44,38],[77,38],[77,56],[44,56],[44,38.2]],closed=false)",
            0,
        ),
        (
            "a=poly(points=[[144,38],[177,56],[144,56]],closed=false)\nb=poly(points=[[144,56],[177,38],[144,38]],closed=false)",
            0,
        ),
    ] {
        let out = compile_source(
            &format!("{plate}{extra}\n{hatch}"),
            &fonts,
            CompileConfig::default(),
        )
        .unwrap();
        assert_eq!(
            out.report
                .warnings
                .iter()
                .filter(|w| w.code == DiagnosticCode::DataInkHygiene)
                .count(),
            expected,
            "{extra}: {:?}",
            out.report
        );
        assert_eq!(scene_hatch_lines_world(&out.scene.unwrap()), intact);
    }

    // Control 3: standalone closed poly inside plate must NOT erase material!
    let closed_inner = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true, layer="OUTLINE")
inner = poly(points=[[44,38],[77,38],[77,56],[44,56]], closed=true, layer="OUTLINE")
hatch(target=plate, pattern="ansi31", spacing=6)
"#;
    let out_closed =
        compile_source(closed_inner, &fonts, CompileConfig::default()).expect("closed inner");
    let segs_closed = scene_hatch_lines_world(&out_closed.scene.expect("scene"));
    assert!(
        hatch_length_inside_obround(&segs_closed, 44.0, 77.0, 47.0, 9.0) > 20.0,
        "standalone closed part must NOT be subtracted as composite cutout"
    );

    // Control 4: branching T-junction component must NOT erase material!
    let branching = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true, layer="OUTLINE")
left = arc(cx=44, cy=47, r=9, start=90, end=270, ccw=true, layer="SLOT")
right = arc(cx=77, cy=47, r=9, start=90, end=270, ccw=false, layer="SLOT")
top = poly(points=[[44,56],[77,56]], closed=false, layer="SLOT")
bottom = poly(points=[[44,38],[77,38]], closed=false, layer="SLOT")
branch = poly(points=[[44,56],[60,64]], closed=false, layer="SLOT")
hatch(target=plate, pattern="ansi31", spacing=6)
"#;
    let out_branch =
        compile_source(branching, &fonts, CompileConfig::default()).expect("branching");
    assert_eq!(out_branch.report.warnings.len(), 1);
    assert_eq!(
        out_branch.report.warnings[0].code,
        DiagnosticCode::DataInkHygiene
    );
    let segs_branch = scene_hatch_lines_world(&out_branch.scene.expect("scene"));
    assert_eq!(segs_branch, intact);
    assert!(
        hatch_length_inside_obround(&segs_branch, 44.0, 77.0, 47.0, 9.0) > 20.0,
        "branching component must NOT erase hatch material"
    );

    // Control 5: touching cycles warn and do NOT silently erase material.
    let touching = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0,0],[120,0],[120,80],[0,80]], closed=true)
s1a = poly(points=[[20,20],[50,20],[50,50]], closed=false, layer="SLOT")
s1b = poly(points=[[50,50],[20,50],[20,20]], closed=false, layer="SLOT")
s2a = poly(points=[[50,20],[80,20],[80,50]], closed=false, layer="CUT2")
s2b = poly(points=[[80,50],[50,50],[50,20]], closed=false, layer="CUT2")
hatch(target=plate, pattern="ansi31", spacing=6)
"#;
    let out_touch = compile_source(touching, &fonts, CompileConfig::default()).expect("touching");
    assert!(
        out_touch
            .report
            .warnings
            .iter()
            .any(|d| d.code == DiagnosticCode::DataInkHygiene),
        "expected ambiguity warning for touching composite cutouts, got {:?}",
        out_touch.report.warnings
    );
    let segs_touch = scene_hatch_lines_world(&out_touch.scene.expect("scene"));
    assert!(
        segs_touch.iter().any(|&(a, b)| {
            let mx = (a[0] + b[0]) * 0.5;
            let my = (a[1] + b[1]) * 0.5;
            mx > 25.0 && mx < 45.0 && my > 25.0 && my < 45.0
        }),
        "ambiguous touching cycles must NOT erase hatch material"
    );
}

#[test]
fn cad_repro_07_concave_fillet_hatch_precision_and_tangency() {
    let fonts = test_fonts();
    let src = include_str!("specimens_v2/cad2d/repros/repro_07_concave_fillet_hatch.pipe");
    let out = compile_source(src, &fonts, CompileConfig::default()).expect("repro_07 compiles");
    assert!(out.report.ok && out.report.is_clean(), "{:?}", out.report);

    let scene = out.scene.expect("scene");
    let segs = scene_hatch_lines_world(&scene);
    let expected_x = 165.0 - (45.0_f64 * 45.0 - 33.0 * 33.0).sqrt();
    assert!(approx(expected_x, 134.405883, 1e-6));

    // Horizontal scanline at Y=112.0 mm must terminate at X=134.405883 within 0.00001 mm.
    let y112: Vec<_> = segs
        .iter()
        .copied()
        .filter(|&(a, b)| approx(a[1], b[1], 1e-6) && approx(a[1], 112.0, 1e-4))
        .collect();
    assert_eq!(
        y112.len(),
        1,
        "expected 1 horizontal hatch segment at Y=112"
    );
    let (a, b) = y112[0];
    let x_lo = a[0].min(b[0]);
    let x_hi = a[0].max(b[0]);
    assert!(approx(x_lo, 0.0, 1e-5));
    assert!(
        (x_hi - expected_x).abs() <= 1e-5,
        "Y=112 endpoint X={x_hi:.8}, expected {expected_x:.8}, err={:.8}",
        (x_hi - expected_x).abs()
    );

    // Cross-hatch pitch must preserve both 0° and 90° directions at authored spacing.
    let mut h_ys: Vec<f64> = segs
        .iter()
        .filter(|&&(p0, p1)| approx(p0[1], p1[1], 1e-6))
        .map(|&(p0, _)| p0[1])
        .collect();
    h_ys.sort_by(f64::total_cmp);
    h_ys.dedup_by(|x, y| (*x - *y).abs() < 1e-6);
    assert!(h_ys.len() >= 10);
    assert!(approx(h_ys[1] - h_ys[0], 6.054054054054054, 1e-6));

    let mut v_xs: Vec<f64> = segs
        .iter()
        .filter(|&&(p0, p1)| approx(p0[0], p1[0], 1e-6))
        .map(|&(p0, _)| p0[0])
        .collect();
    v_xs.sort_by(f64::total_cmp);
    v_xs.dedup_by(|x, y| (*x - *y).abs() < 1e-6);
    assert!(v_xs.len() >= 10);
    assert!(approx(v_xs[1] - v_xs[0], 6.054054054054054, 1e-6));

    // Verify DXF shares the exact analytic Y=112 endpoint.
    let dxf = render_dxf(&scene).expect("dxf");
    let dxf_y112: Vec<_> = parse_dxf_section_entities(&dxf, "ENTITIES")
        .into_iter()
        .filter(|e| e.kind == "LINE" && e.str_group("8") == Some("HATCH"))
        .map(|e| {
            (
                [e.f64_group("10").unwrap(), e.f64_group("20").unwrap()],
                [e.f64_group("11").unwrap(), e.f64_group("21").unwrap()],
            )
        })
        .filter(|&(p0, p1)| approx(p0[1], p1[1], 1e-5) && approx(p0[1], 112.0, 1e-4))
        .collect();
    assert_eq!(dxf_y112.len(), 1);
    let dxf_hi = dxf_y112[0].0[0].max(dxf_y112[0].1[0]);
    assert!(
        (dxf_hi - expected_x).abs() <= 1e-5,
        "DXF Y=112 endpoint X={dxf_hi:.8}, expected {expected_x:.8}"
    );

    // Mirrored convex corner + tangency scanline (spacing=10 on 0..100 hits turning point at Y=45).
    let convex_tan = r#"
pack("cad2d")
units("mm")
body = poly(points=[[0,0],[100,0],[100,100],[0,100]], closed=true)
fillet(target=body, vertex=2, r=40)
hatch(target=body, pattern="cross", angle=0, spacing=10)
"#;
    let out_c = compile_source(convex_tan, &fonts, CompileConfig::default()).expect("convex");
    assert!(
        out_c.report.ok && out_c.report.is_clean(),
        "{:?}",
        out_c.report
    );
    let segs_c = scene_hatch_lines_world(&out_c.scene.expect("scene"));
    // At Y=75 (center Y=60, r=40, dy=15): right X = 60 + sqrt(40^2 - 15^2) = 97.0809924.
    let y75: Vec<_> = segs_c
        .iter()
        .filter(|&&(p0, p1)| approx(p0[1], p1[1], 1e-6) && approx(p0[1], 75.0, 1e-5))
        .collect();
    assert_eq!(y75.len(), 1);
    let exp_c = 60.0 + (40.0_f64 * 40.0 - 15.0 * 15.0).sqrt();
    let got_c = y75[0].0[0].max(y75[0].1[0]);
    assert!((got_c - exp_c).abs() <= 1e-5);
}

#[test]
fn inspect_dense_hatch_summarizes_ink_but_retains_exact_target() {
    let mut session = SceneSession::with_fonts(test_fonts());
    let out = session.eval(EvalRequest {
        code: r#"pack("cad2d")
units("mm")
plate=poly(points=[[0,0],[100,0],[100,99],[0,99]],closed=true)
hatch(target=plate,angle=0,spacing=0.0505)"#
            .into(),
        ..Default::default()
    });
    assert_eq!(out.exit_code, ExitCode::Success, "{}", out.json);
    let all = session.inspect(InspectRequest::default()).unwrap();
    let bytes = serde_json::to_vec(&all).unwrap();
    assert!(bytes.len() < 8 * 1024);
    let again = session.inspect(InspectRequest::default()).unwrap();
    assert_eq!(bytes, serde_json::to_vec(&again).unwrap());
    assert!(all.get("graphics_omitted").is_none());
    assert_eq!(all["graphics"].as_array().unwrap().len(), 2);
    let group = &all["graphics"][1];
    assert_eq!(group["kind"], "hatch_group");
    assert_eq!(group["layer"], "HATCH");
    assert_eq!(group["count"], 1960);
    let bounds = [
        43.5875,
        43.758523622047186,
        422.3652559055119,
        418.4902952755906,
    ];
    for (i, expected) in bounds.into_iter().enumerate() {
        assert!(approx(group["bbox"][i].as_f64().unwrap(), expected, 1e-9));
    }

    let one = session
        .inspect(InspectRequest {
            target: Some("g_hatch_1960".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(one["graphics"].as_array().unwrap().len(), 1);
    let line = &one["graphics"][0];
    assert_eq!(line["id"], "g_hatch_1960");
    assert_eq!(line["layer"], "HATCH");
    assert_eq!(line["bbox"][1], group["bbox"][1]);
    assert_ne!(line["bbox"], group["bbox"]);
}

#[test]
fn inspect_cad_draft_caps_individuals_and_preserves_projection_lookup() {
    let mut session =
        SceneSession::with_fonts_and_assets(test_fonts(), Box::new(specimen_assets()));
    let out = session.eval(EvalRequest {
        code: include_str!("specimens_v2/cad2d/draft.pipe").into(),
        strict: false,
        ..Default::default()
    });
    assert_eq!(out.exit_code, ExitCode::Success, "{}", out.json);
    let all = session.inspect(InspectRequest::default()).unwrap();
    assert!(serde_json::to_vec(&all).unwrap().len() < 16 * 1024);
    let graphics = all["graphics"].as_array().unwrap();
    // The draft emits 849 individual graphics and 78 hatch segments.
    assert_eq!(graphics.len(), 64 + 1);
    assert_eq!(graphics[64]["count"], 78);
    assert_eq!(all["graphics_omitted"], 849 - 64);
    let id = "g_proj_001_0409";
    assert!(!graphics.iter().any(|g| g["id"] == id));
    let one = session
        .inspect(InspectRequest {
            target: Some(id.into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(one["graphics"].as_array().unwrap().len(), 1);
    assert_eq!(one["graphics"][0]["id"], id);
    assert!(one.get("graphics_omitted").is_none());
}

#[test]
fn cad_draft_projection_fixed_and_repaired_companion() {
    let fonts = test_fonts();
    let assets = specimen_assets();
    let src = include_str!("specimens_v2/cad2d/draft.pipe");

    // Strict must reject authored annotation collisions (98 mm / 60 mm etc.),
    // with ZERO projection CLIPPING errors (CAD-D01 fixed!).
    let strict_out = compile_source_with_assets(src, &fonts, &assets, CompileConfig::default())
        .expect("draft strict");
    assert_eq!(strict_out.exit_code(), ExitCode::StrictLintFailure);
    assert!(
        !strict_out
            .report
            .errors
            .iter()
            .any(|d| d.code == DiagnosticCode::Clipping),
        "all 23 projection CLIPPING errors must be gone! got {:?}",
        strict_out.report.errors
    );
    assert!(
        strict_out
            .report
            .errors
            .iter()
            .any(|d| d.code == DiagnosticCode::Collision),
        "expected authored dimension COLLISION, got {:?}",
        strict_out.report.errors
    );
    let (_loose_svg, loose_dxf) = assert_cad_strict_rollback(
        "cad_draft",
        src,
        Some(specimen_assets()),
        &[(DiagnosticCode::Collision, "g_dim_lin_006 <-> g_dim_lin_007")],
    );
    assert_eq!(
        count_dxf_closed_contours(&loose_dxf),
        8,
        "cad_draft DXF must report 8 closed contours"
    );

    // Non-strict run verifies geometry invariants.
    let out = compile_source_with_assets(
        src,
        &fonts,
        &assets,
        CompileConfig {
            strict: false,
            ..CompileConfig::default()
        },
    )
    .expect("draft non-strict");
    let scene = out.scene.expect("scene");

    // 14 dimensions including 94.641429 mm diagonal.
    let dim_count = scene
        .graphics
        .iter()
        .filter(|g| matches!(g, SceneGraphic::Dimension { .. }))
        .count();
    assert_eq!(dim_count, 14);
    let has_port_centers = scene.graphics.iter().any(|g| {
        if let SceneGraphic::Dimension { label, .. } = g
            && label == "PORT CENTERS"
        {
            let geom = compute_dimension_geometry(g).expect("dim geom");
            approx(geom.measurement_render / scene.unit_scale, 94.641429, 1e-3)
        } else {
            false
        }
    });
    assert!(has_port_centers, "expected 94.641429 mm PORT CENTERS dim");

    // All 5 circular bores and the SLOT composite cutout must be clear of hatch.
    let hatch_segs = scene_hatch_lines_world(&scene);
    assert!(
        hatch_length_inside_obround(&hatch_segs, 80.0, 101.0, 147.0, 6.0) <= 1e-6,
        "SLOT composite cutout must be clear of hatch"
    );
    for (cx, cy, r) in [
        (51.0, 126.0, 9.0),
        (110.0, 200.0, 6.5),
        (145.0, 145.0, 5.0),
        (93.0, 181.0, 10.0),
        (96.0, 59.0, 7.0),
    ] {
        let bore_hit = hatch_segs.iter().any(|&(a, b)| {
            (1..64).any(|i| {
                let t = i as f64 / 64.0;
                let px = a[0] + (b[0] - a[0]) * t;
                let py = a[1] + (b[1] - a[1]) * t;
                (px - cx).hypot(py - cy) < r - 1e-4
            })
        });
        assert!(!bore_hit, "hatch intruded into bore at ({cx}, {cy}) r={r}");
    }

    // Plan projection bounds must be (224,137)..(372,231) within 0.01 mm and match control.
    let plan_node = scene
        .nodes
        .iter()
        .find(|n| n.id == "plan")
        .expect("plan node");
    let bl = to_world(&scene, [plan_node.rect.x0, plan_node.rect.y1]);
    let tr = to_world(&scene, [plan_node.rect.x1, plan_node.rect.y0]);
    for (got, exp) in [
        (bl[0], 224.0),
        (bl[1], 137.0),
        (tr[0], 372.0),
        (tr[1], 231.0),
    ] {
        assert!(approx(got, exp, 0.01), "plan bound got {got}, exp {exp}");
    }

    let ctrl_src = src.replace("manifold_plan.svg", "manifold_plan_control.svg");
    let ctrl_out = compile_source_with_assets(
        &ctrl_src,
        &fonts,
        &assets,
        CompileConfig {
            strict: false,
            ..CompileConfig::default()
        },
    )
    .expect("draft control");
    let ctrl_scene = ctrl_out.scene.expect("ctrl scene");
    // Geometry of every plan projection polyline must match the direct-group control!
    let proj_polylines = |s: &Scene2D| -> Vec<Vec<[f64; 2]>> {
        let mut out: Vec<Vec<[f64; 2]>> = s
            .graphics
            .iter()
            .filter_map(|g| match g {
                SceneGraphic::Line { layer, p0, p1, .. } if layer == "PROJECTION" => {
                    Some(vec![to_world(s, *p0), to_world(s, *p1)])
                }
                SceneGraphic::Polyline { layer, points, .. } if layer == "PROJECTION" => {
                    Some(points.iter().map(|&p| to_world(s, p)).collect())
                }
                _ => None,
            })
            .collect();
        out.sort_by(|a, b| {
            a[0][0]
                .total_cmp(&b[0][0])
                .then(a[0][1].total_cmp(&b[0][1]))
        });
        out
    };
    let p_a = proj_polylines(&scene);
    let p_b = proj_polylines(&ctrl_scene);
    assert_eq!(p_a.len(), p_b.len());
    for (pa, pb) in p_a.iter().zip(p_b.iter()) {
        assert_eq!(pa.len(), pb.len());
        for (qa, qb) in pa.iter().zip(pb.iter()) {
            assert!(
                approx(qa[0], qb[0], 1e-4) && approx(qa[1], qb[1], 1e-4),
                "plan projection mismatch vs direct-group control: {qa:?} vs {qb:?}"
            );
        }
    }

    // Repaired companion: separate conflicting authored annotations (98/60 stack & outline crosses).
    let repaired = src
        .replace(
            "dim_linear(from=[28,115], to=[28,209], offset=12, label=\"94 mm\")",
            "dim_linear(from=[28,115], to=[28,209], offset=18, label=\"94 mm\")",
        )
        .replace(
            "dim_linear(from=[120,172], to=[120,209], offset=-15, label=\"37 mm\")",
            "dim_linear(from=[120,172], to=[120,209], offset=-20, label=\"37 mm\")",
        )
        .replace(
            "dim_linear(from=[51,126], to=[110,200], offset=14, label=\"PORT CENTERS\")",
            "dim_linear(from=[51,126], to=[110,200], offset=14, label=\"94.6 mm\")",
        )
        .replace(
            "dim_linear(from=[53,153], to=[151,153], offset=0, label=\"98 mm\")",
            "dim_linear(from=[28,209], to=[120,209], offset=14, label=\"92 mm\")",
        )
        .replace(
            "dim_linear(from=[72,150], to=[132,150], offset=3, label=\"60 mm\")",
            "dim_linear(from=[74,147], to=[107,147], offset=-24, label=\"33 mm\")",
        )
        .replace(
            "dim_rad(outlet, offset=11, angle=35, label=\"R6.5 mm\")",
            "dim_rad(outlet, offset=20, angle=60, label=\"R6.5 mm\")",
        )
        .replace(
            "dim_rad(tap, offset=8, angle=300, label=\"R5 mm\")",
            "dim_rad(tap, offset=36, angle=355, label=\"R5 mm\")",
        )
        .replace(
            "dim_rad(insert_bore, offset=10, angle=220, label=\"R7 mm\")",
            "dim_rad(insert_bore, offset=22, angle=135, label=\"R7 mm\")",
        )
        .replace(
            "dim_linear(from=[224,57], to=[224,98], offset=11, label=\"41 mm\")",
            "dim_linear(from=[224,57], to=[224,98], offset=18, label=\"41 mm\")",
        );
    let rep_out = compile_source_with_assets(&repaired, &fonts, &assets, CompileConfig::default())
        .expect("repaired draft");
    assert!(
        rep_out.report.ok && rep_out.report.errors.is_empty(),
        "repaired draft must pass strict with 0 errors, got {:?}",
        rep_out.report.errors
    );
}

#[test]
fn cad_p1_1_interior_branch_and_adjacent_self_crossing_closure() {
    let fonts = test_fonts();

    // 1. Codex repro 1: interior T-branch at [60, 56] on `top` (unsplit & split vertex,
    // both windings, branch declared first & last) must preserve full [20, 105] span at Y=47
    // in both SVG and DXF and emit exactly 1 DATA_INK_HYGIENE warning.
    let cases_branch = [
        (
            "unsplit_branch_last",
            r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
left = arc(cx=44, cy=47, r=9, start=90, end=270, ccw=true, layer="OUTLINE")
right = arc(cx=77, cy=47, r=9, start=90, end=270, ccw=false, layer="OUTLINE")
top = poly(points=[[44,56],[77,56]], closed=false, layer="OUTLINE")
bottom = poly(points=[[44,38],[77,38]], closed=false, layer="OUTLINE")
branch = poly(points=[[60,56],[60,64]], closed=false, layer="OUTLINE")
hatch(target=plate, angle=0, spacing=6)
"#,
        ),
        (
            "unsplit_branch_first_rev_winding",
            r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
branch = poly(points=[[60,64],[60,56]], closed=false, layer="OUTLINE")
bottom = poly(points=[[77,38],[44,38]], closed=false, layer="OUTLINE")
right = arc(cx=77, cy=47, r=9, start=270, end=90, ccw=true, layer="OUTLINE")
top = poly(points=[[77,56],[44,56]], closed=false, layer="OUTLINE")
left = arc(cx=44, cy=47, r=9, start=270, end=90, ccw=false, layer="OUTLINE")
hatch(target=plate, angle=0, spacing=6)
"#,
        ),
        (
            "split_vertex_branch_last",
            r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
left = arc(cx=44, cy=47, r=9, start=90, end=270, ccw=true, layer="OUTLINE")
right = arc(cx=77, cy=47, r=9, start=90, end=270, ccw=false, layer="OUTLINE")
top = poly(points=[[44,56],[60,56],[77,56]], closed=false, layer="OUTLINE")
bottom = poly(points=[[44,38],[77,38]], closed=false, layer="OUTLINE")
branch = poly(points=[[60,56],[60,64]], closed=false, layer="OUTLINE")
hatch(target=plate, angle=0, spacing=6)
"#,
        ),
        (
            "split_vertex_branch_first_rev_winding",
            r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
branch = poly(points=[[60,56],[60,64]], closed=false, layer="OUTLINE")
top = poly(points=[[77,56],[60,56],[44,56]], closed=false, layer="OUTLINE")
bottom = poly(points=[[77,38],[44,38]], closed=false, layer="OUTLINE")
right = arc(cx=77, cy=47, r=9, start=270, end=90, ccw=true, layer="OUTLINE")
left = arc(cx=44, cy=47, r=9, start=270, end=90, ccw=false, layer="OUTLINE")
hatch(target=plate, angle=0, spacing=6)
"#,
        ),
        (
            "arc_interior_branch_last",
            r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
left = arc(cx=44, cy=47, r=9, start=90, end=270, ccw=true, layer="OUTLINE")
right = arc(cx=77, cy=47, r=9, start=90, end=270, ccw=false, layer="OUTLINE")
top = poly(points=[[44,56],[77,56]], closed=false, layer="OUTLINE")
bottom = poly(points=[[44,38],[77,38]], closed=false, layer="OUTLINE")
branch = poly(points=[[35,47],[60,64]], closed=false, layer="OUTLINE")
hatch(target=plate, angle=0, spacing=6)
"#,
        ),
        (
            "arc_interior_branch_first_rev_winding",
            r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
branch = poly(points=[[60,64],[35,47]], closed=false, layer="OUTLINE")
left = arc(cx=44, cy=47, r=9, start=270, end=90, ccw=false, layer="OUTLINE")
right = arc(cx=77, cy=47, r=9, start=270, end=90, ccw=true, layer="OUTLINE")
top = poly(points=[[77,56],[44,56]], closed=false, layer="OUTLINE")
bottom = poly(points=[[77,38],[44,38]], closed=false, layer="OUTLINE")
hatch(target=plate, angle=0, spacing=6)
"#,
        ),
    ];

    for (label, src) in cases_branch {
        let out = compile_source(src, &fonts, CompileConfig::default()).expect(label);
        assert!(out.report.ok, "{label}: expected ok, got {:?}", out.report);
        let warns: Vec<_> = out
            .report
            .warnings
            .iter()
            .filter(|d| d.code == DiagnosticCode::DataInkHygiene)
            .collect();
        assert_eq!(
            warns.len(),
            1,
            "{label}: expected exactly 1 DATA_INK_HYGIENE warning, got {warns:?}"
        );
        let target = warns[0].target.as_deref().unwrap_or("");
        assert!(
            !target.contains("top+top"),
            "{label}: diagnostic target must deduplicate source IDs (P3-3), got {target}"
        );
        assert_intact_horizontal_hatch_span(
            label,
            out.scene.as_ref().expect("scene"),
            47.0,
            20.0,
            105.0,
        );
    }

    // 2. Codex repro 2: adjacent line-arc second intersection (both windings).
    let cases_line_arc = [
        (
            "line_arc_repro_ccw",
            r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
a = arc(cx=50, cy=47, r=20, start=0, end=180, ccw=true, layer="SLOT")
b = poly(points=[[30,47],[75,60],[70,47]], closed=false, layer="SLOT")
hatch(target=plate, angle=0, spacing=6)
"#,
        ),
        (
            "line_arc_repro_rev",
            r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
b = poly(points=[[70,47],[75,60],[30,47]], closed=false, layer="SLOT")
a = arc(cx=50, cy=47, r=20, start=180, end=0, ccw=false, layer="SLOT")
hatch(target=plate, angle=0, spacing=6)
"#,
        ),
    ];

    for (label, src) in cases_line_arc {
        let out = compile_source(src, &fonts, CompileConfig::default()).expect(label);
        assert!(out.report.ok, "{label}: expected ok, got {:?}", out.report);
        let warns: Vec<_> = out
            .report
            .warnings
            .iter()
            .filter(|d| d.code == DiagnosticCode::DataInkHygiene)
            .collect();
        assert_eq!(
            warns.len(),
            1,
            "{label}: expected 1 DATA_INK_HYGIENE warning, got {warns:?}"
        );
        assert_eq!(
            warns[0].target.as_deref(),
            Some("a+b"),
            "{label}: diagnostic target should dedup multi-segment poly IDs"
        );
        assert_intact_horizontal_hatch_span(
            label,
            out.scene.as_ref().expect("scene"),
            53.0,
            20.0,
            105.0,
        );
    }

    // 3. Adjacent arc-arc second intersection on different circles (exact integer crossing at [50, 57]).
    let cases_arc_arc = [
        (
            "arc_arc_crossing_ccw",
            r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
a = arc(cx=50, cy=47, r=10, start=0, end=180, ccw=true, layer="SLOT")
b = arc(cx=40, cy=57, r=10, start=270, end=90, ccw=true, layer="SLOT")
c = poly(points=[[40,67],[60,67],[60,47]], closed=false, layer="SLOT")
hatch(target=plate, angle=0, spacing=6)
"#,
        ),
        (
            "arc_arc_crossing_rev",
            r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
c = poly(points=[[60,47],[60,67],[40,67]], closed=false, layer="SLOT")
b = arc(cx=40, cy=57, r=10, start=90, end=270, ccw=false, layer="SLOT")
a = arc(cx=50, cy=47, r=10, start=180, end=0, ccw=false, layer="SLOT")
hatch(target=plate, angle=0, spacing=6)
"#,
        ),
    ];

    for (label, src) in cases_arc_arc {
        let out = compile_source(src, &fonts, CompileConfig::default()).expect(label);
        assert!(out.report.ok, "{label}: expected ok, got {:?}", out.report);
        let warns: Vec<_> = out
            .report
            .warnings
            .iter()
            .filter(|d| d.code == DiagnosticCode::DataInkHygiene)
            .collect();
        assert_eq!(
            warns.len(),
            1,
            "{label}: expected 1 DATA_INK_HYGIENE warning, got {warns:?}"
        );
        assert_intact_horizontal_hatch_span(
            label,
            out.scene.as_ref().expect("scene"),
            53.0,
            20.0,
            105.0,
        );
    }

    // 4. Positive control: detached branch at [60, 57] leaves valid slot cutout active with 0 warnings.
    let detached = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
left = arc(cx=44, cy=47, r=9, start=90, end=270, ccw=true, layer="OUTLINE")
right = arc(cx=77, cy=47, r=9, start=90, end=270, ccw=false, layer="OUTLINE")
top = poly(points=[[44,56],[77,56]], closed=false, layer="OUTLINE")
bottom = poly(points=[[44,38],[77,38]], closed=false, layer="OUTLINE")
branch = poly(points=[[60,57],[60,64]], closed=false, layer="OUTLINE")
hatch(target=plate, angle=0, spacing=6)
"#;
    let out_detached =
        compile_source(detached, &fonts, CompileConfig::default()).expect("detached");
    assert!(
        out_detached.report.is_clean(),
        "detached branch at [60,57] must stay clean, got {:?}",
        out_detached.report
    );
    let segs_detached = scene_hatch_lines_world(out_detached.scene.as_ref().expect("scene"));
    assert!(
        hatch_length_inside_obround(&segs_detached, 44.0, 77.0, 47.0, 9.0) <= 1e-6,
        "detached branch must leave slot cutout active"
    );

    // 5. Positive control: two-semicircle circle cutout, hole, and centerline stay clean and active.
    let two_semi = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[20,20],[105,20],[105,74],[20,74]], closed=true)
a = arc(cx=50, cy=47, r=12, start=90, end=270, ccw=true, layer="SLOT")
b = arc(cx=50, cy=47, r=12, start=270, end=90, ccw=true, layer="SLOT")
h = hole(cx=85, cy=47, r=6)
centerline(h)
hatch(target=plate, angle=0, spacing=6)
"#;
    let out_semi = compile_source(two_semi, &fonts, CompileConfig::default()).expect("two semi");
    assert!(
        out_semi.report.is_clean(),
        "two-semicircle cutout + hole + centerline must be clean, got {:?}",
        out_semi.report
    );
    let segs_semi = scene_hatch_lines_world(out_semi.scene.as_ref().expect("scene"));
    let inside_semi = hatch_length_inside_obround(&segs_semi, 50.0, 50.0, 47.0, 12.0);
    assert!(
        inside_semi <= 1e-6,
        "two-semicircle cutout must clear hatch, got {inside_semi}"
    );

    // 6. P3-3: nested multi-segment composite cutouts deduplicate source IDs in diagnostic target.
    let nested = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0,0],[120,0],[120,80],[0,80]], closed=true)
a1 = poly(points=[[10,10],[100,10],[100,70]], closed=false, layer="OUT")
a2 = poly(points=[[100,70],[10,70],[10,10]], closed=false, layer="OUT")
b1 = poly(points=[[30,25],[80,25],[80,55]], closed=false, layer="IN")
b2 = poly(points=[[80,55],[30,55],[30,25]], closed=false, layer="IN")
hatch(target=plate, angle=0, spacing=6)
"#;
    let out_nested = compile_source(nested, &fonts, CompileConfig::default()).expect("nested");
    let nested_warn = out_nested
        .report
        .warnings
        .iter()
        .find(|d| d.code == DiagnosticCode::DataInkHygiene)
        .expect("nested warning");
    let nt = nested_warn.target.as_deref().unwrap_or("");
    assert!(
        nt == "a1+a2 <-> b1+b2" || nt == "b1+b2 <-> a1+a2",
        "expected deduped nested target, got {nt}"
    );
}

#[test]
fn cad_p2_3_scanline_budget_independent_of_emitted_segments() {
    let fonts = test_fonts();

    // 1. Sparse exact boundary: 10,000 scanlines (height 10.0, spacing 0.001) -> clean!
    let sparse_ok = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0,0],[10,0],[10,10],[0,10]], closed=true)
a = poly(points=[[0.00005,0.1],[9.99995,0.1],[9.99995,9.9]], closed=false)
b = poly(points=[[9.99995,9.9],[0.00005,9.9],[0.00005,0.1]], closed=false)
hatch(target=plate, angle=0, spacing=0.001)
"#;
    let out_ok = compile_source(sparse_ok, &fonts, CompileConfig::default()).expect("sparse ok");
    assert!(
        out_ok.report.is_clean(),
        "exact 10,000 sparse scanlines must pass clean, got {:?}",
        out_ok.report
    );
    assert_eq!(
        scene_hatch_lines_world(out_ok.scene.as_ref().expect("scene")).len(),
        200
    );

    // 2. Sparse 1-over boundary (10,001 scanlines) -> strict rollback, no silent widening.
    let sparse_over_1 = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0,0],[10,0],[10,10.001],[0,10.001]], closed=true)
a = poly(points=[[0.00005,0.1],[9.99995,0.1],[9.99995,9.901]], closed=false)
b = poly(points=[[9.99995,9.901],[0.00005,9.901],[0.00005,0.1]], closed=false)
hatch(target=plate, angle=0, spacing=0.001)
"#;
    let out_over_1 =
        compile_source(sparse_over_1, &fonts, CompileConfig::default()).expect("sparse 10001");
    assert_eq!(out_over_1.exit_code(), ExitCode::StrictLintFailure);
    let err_1 = out_over_1
        .report
        .errors
        .iter()
        .find(|d| d.code == DiagnosticCode::Clearance && d.limit == Some(10_000.0))
        .expect("expected scanline budget error");
    assert_eq!(err_1.measured, Some(10_001.0));
    assert_cad_strict_rollback(
        "cad_p2_3_sparse_10001",
        sparse_over_1,
        None,
        &[(DiagnosticCode::Clearance, "plate")],
    );

    // 3. Exact Codex repro (11,000 scanlines, only 200 emitted) -> strict rollback, exact spacing.
    let codex_sparse = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0,0],[10,0],[10,11],[0,11]], closed=true)
a = poly(points=[[0.00005,0.1],[9.99995,0.1],[9.99995,10.9]], closed=false)
b = poly(points=[[9.99995,10.9],[0.00005,10.9],[0.00005,0.1]], closed=false)
hatch(target=plate, angle=0, spacing=0.001)
"#;
    let out_codex =
        compile_source(codex_sparse, &fonts, CompileConfig::default()).expect("codex sparse");
    assert_eq!(out_codex.exit_code(), ExitCode::StrictLintFailure);
    let err_c = out_codex
        .report
        .errors
        .iter()
        .find(|d| d.code == DiagnosticCode::Clearance && d.limit == Some(10_000.0))
        .expect("expected scanline budget error");
    assert_eq!(err_c.measured, Some(11_000.0));
    // Emitted segments prior to cap must keep exact spacing 0.001 (no silent widening).
    let mut ys: Vec<f64> = scene_hatch_lines_world(out_codex.scene.as_ref().expect("scene"))
        .into_iter()
        .map(|(a, _)| a[1])
        .collect();
    ys.sort_by(f64::total_cmp);
    assert!(ys.len() >= 2);
    assert!(
        approx(ys[1] - ys[0], 0.001, 1e-6),
        "pitch must remain exact 0.001, got {}",
        ys[1] - ys[0]
    );

    // 4. Multi-direction (cross) scanline budget: 5,000 + 5,000 ok; 5,001 + 5,000 rejected.
    let cross_ok = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0,0],[5,0],[5,5],[0,5]], closed=true)
a = poly(points=[[0.00005,0.00005],[4.99995,0.00005],[4.99995,4.99995]], closed=false)
b = poly(points=[[4.99995,4.99995],[0.00005,4.99995],[0.00005,0.00005]], closed=false)
hatch(target=plate, pattern="cross", angle=0, spacing=0.001)
"#;
    let out_cross_ok =
        compile_source(cross_ok, &fonts, CompileConfig::default()).expect("cross ok");
    assert!(
        out_cross_ok.report.is_clean(),
        "cross 5000+5000 sparse scanlines must pass clean, got {:?}",
        out_cross_ok.report
    );

    let cross_over = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0,0],[5,0],[5,5.001],[0,5.001]], closed=true)
a = poly(points=[[0.00005,0.00005],[4.99995,0.00005],[4.99995,5.00095]], closed=false)
b = poly(points=[[4.99995,5.00095],[0.00005,5.00095],[0.00005,0.00005]], closed=false)
hatch(target=plate, pattern="cross", angle=0, spacing=0.001)
"#;
    let out_cross_over =
        compile_source(cross_over, &fonts, CompileConfig::default()).expect("cross over");
    assert_eq!(out_cross_over.exit_code(), ExitCode::StrictLintFailure);
    let err_xo = out_cross_over
        .report
        .errors
        .iter()
        .find(|d| d.code == DiagnosticCode::Clearance && d.limit == Some(10_000.0))
        .expect("expected cross scanline budget error");
    assert_eq!(err_xo.measured, Some(10_001.0));

    // 5. Dense 1-over (10,001 scanlines, no cutout) triggers scanline budget error AND preserves
    // exact spacing.
    let dense_over = r#"
pack("cad2d")
units("mm")
plate = poly(points=[[0,0],[10,0],[10,10.001],[0,10.001]], closed=true)
hatch(target=plate, angle=0, spacing=0.001)
"#;
    let out_dense =
        compile_source(dense_over, &fonts, CompileConfig::default()).expect("dense over");
    assert_eq!(out_dense.exit_code(), ExitCode::StrictLintFailure);
    let err_d = out_dense
        .report
        .errors
        .iter()
        .find(|d| d.code == DiagnosticCode::Clearance && d.limit == Some(10_000.0))
        .expect("expected dense scanline budget error");
    assert_eq!(err_d.measured, Some(10_001.0));
}
