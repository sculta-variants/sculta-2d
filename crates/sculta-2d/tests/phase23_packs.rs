//! Stage 2, Phase 2.3 Milestone 4 end-to-end integration, performance, sandbox,
//! projection-bridge, and `Sculta-2D -> Sculta-Doc` handoff tests.
//!
//! Pure-memory library tests run unconditionally under both default features and
//! `--no-default-features`. PNG rasterization assertions are gated behind
//! `bundled-fonts`, and CLI / `FsAssetStore` / live stdio MCP tests are gated
//! behind `cli` (with symlink escape guarded behind `unix`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use sculta_2d::topics::{AVAILABLE_TOPICS, count_lexical_tokens, grammar_text, topic_reference};
use sculta_2d::{CompileConfig, Sculta2dMcp, compile_source, compile_source_with_assets};
use sculta_core::host::MemoryAssetStore;
use sculta_core::lint::{DiagnosticCode, Severity};
use sculta_core::mcp::{
    ExitCode, McpBackend, estimate_schema_tokens, handle_jsonrpc_value, validate_tool_suite,
};
use sculta_core::meta::{BoundsMeta, ProducerMeta, SCHEMA_VERSION, ScultaMeta, SemanticAnchor};
use sculta_scene2d::{FontRegistry, build_sculta_meta, parse_dxf_summary, render_dxf, render_svg};
use serde_json::{Value, json};

const ALL_PACKS: &[(&str, &str, i32)] = &[
    ("figure", "px", 0),
    ("arch", "px", 0),
    ("wire", "px", 0),
    ("plan", "m", 6),
    ("cad2d", "mm", 4),
];

fn test_fonts() -> FontRegistry {
    FontRegistry::from_slices([
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
        include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf").as_slice(),
    ])
}

fn pack_recipe(pack: &str) -> String {
    let topic = topic_reference(&format!("pack:{pack}"))
        .unwrap_or_else(|e| panic!("topic pack:{pack} should exist: {e}"));
    topic["recipe"]
        .as_str()
        .unwrap_or_else(|| panic!("topic pack:{pack} missing `recipe` string"))
        .to_owned()
}

fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() <= eps
}

#[derive(Debug, Clone)]
struct RawDxfEntity {
    kind: String,
    pairs: Vec<(String, String)>,
}

impl RawDxfEntity {
    fn str_group(&self, code: &str) -> Option<&str> {
        self.pairs
            .iter()
            .find(|(c, _)| c == code)
            .map(|(_, v)| v.as_str())
    }

    fn f64_group(&self, code: &str) -> Option<f64> {
        self.str_group(code).and_then(|v| v.parse::<f64>().ok())
    }

    fn i32_group(&self, code: &str) -> Option<i32> {
        self.str_group(code).and_then(|v| v.parse::<i32>().ok())
    }

    fn layer(&self) -> &str {
        self.str_group("8").unwrap_or("")
    }

    fn xy_pairs(&self) -> Vec<[f64; 2]> {
        let mut pts = Vec::new();
        let mut pending_x: Option<f64> = None;
        for (c, v) in &self.pairs {
            if c == "10" {
                pending_x = v.parse::<f64>().ok();
            } else if c == "20"
                && let (Some(x), Ok(y)) = (pending_x.take(), v.parse::<f64>())
            {
                pts.push([x, y]);
            }
        }
        pts
    }
}

fn parse_dxf_modelspace_entities(dxf: &str) -> Vec<RawDxfEntity> {
    let lines: Vec<&str> = dxf.lines().collect();
    let mut out = Vec::new();
    let mut in_entities = false;
    let mut i = 0;
    while i + 1 < lines.len() {
        let code = lines[i].trim();
        let val = lines[i + 1].trim();
        if code == "0" && val == "SECTION" && i + 3 < lines.len() {
            if lines[i + 2].trim() == "2" && lines[i + 3].trim() == "ENTITIES" {
                in_entities = true;
                i += 4;
                continue;
            }
        } else if code == "0" && val == "ENDSEC" && in_entities {
            break;
        } else if in_entities && code == "0" {
            let mut ent = RawDxfEntity {
                kind: val.to_owned(),
                pairs: Vec::new(),
            };
            i += 2;
            while i + 1 < lines.len() {
                let c = lines[i].trim();
                let v = lines[i + 1].trim();
                if c == "0" {
                    break;
                }
                ent.pairs.push((c.to_owned(), v.to_owned()));
                i += 2;
            }
            out.push(ent);
            continue;
        }
        i += 2;
    }
    out
}

fn assert_valid_svg_markup(svg: &str, expected_units: &str) {
    let trimmed = svg.trim();
    assert!(
        trimmed.starts_with("<svg ") && trimmed.ends_with("</svg>"),
        "SVG must be well-formed root <svg>...</svg>"
    );
    assert!(
        trimmed.contains("xmlns=\"http://www.w3.org/2000/svg\""),
        "SVG missing XML namespace"
    );
    assert!(trimmed.contains("viewBox=\""), "SVG missing viewBox");
    assert!(trimmed.contains("width=\""), "SVG missing width");
    assert!(trimmed.contains("height=\""), "SVG missing height");
    if matches!(expected_units, "mm" | "m" | "in") {
        assert!(
            trimmed.contains(&format!("data-sculta-units=\"{expected_units}\"")),
            "SVG missing expected data-sculta-units=\"{expected_units}\""
        );
    }
}

/// Realistic 3D `sculta`-style projection SVG exercising:
/// `<defs>` + `<use href="#...">`, `<g transform="translate(...) scale(...)">`,
/// `<circle>`, and Bezier `<path>`.
///
/// Viewport is `80 × 40` mm (Y-down):
/// - `bore_a` center at `(20, 15)` -> Y-up at `x=10, y=10` maps to `(30, 35)`.
/// - `bore_b` center at `(60, 15)` -> Y-up at `x=10, y=10` maps to `(70, 35)`.
fn realistic_projection_svg() -> Vec<u8> {
    br##"<svg xmlns="http://www.w3.org/2000/svg" width="80mm" height="40mm" viewBox="0 0 80 40">
  <defs>
    <g id="mounting-bore">
      <circle cx="0" cy="0" r="4" fill="none" stroke="#111111" stroke-width="0.5"/>
    </g>
  </defs>
  <g transform="translate(0 0) scale(1 1)">
    <path d="M 6 4 L 74 4 C 77 4 78 6 78 10 L 78 30 C 78 34 77 36 74 36 L 6 36 C 3 36 2 34 2 30 L 2 10 C 2 6 3 4 6 4 Z" fill="none" stroke="#111111" stroke-width="0.8"/>
    <use href="#mounting-bore" transform="translate(20 15)"/>
    <use href="#mounting-bore" transform="translate(60 15)"/>
    <circle cx="40" cy="24" r="5" fill="none" stroke="#111111" stroke-width="0.6"/>
  </g>
</svg>"##
        .to_vec()
}

fn realistic_projection_meta() -> Vec<u8> {
    let mut anchors = BTreeMap::new();
    anchors.insert(
        String::from("bore_a"),
        SemanticAnchor {
            bbox: [16.0, 11.0, 24.0, 19.0],
            center: Some([20.0, 15.0]),
            ports: BTreeMap::new(),
        },
    );
    anchors.insert(
        String::from("bore_b"),
        SemanticAnchor {
            bbox: [56.0, 11.0, 64.0, 19.0],
            center: Some([60.0, 15.0]),
            ports: BTreeMap::new(),
        },
    );
    let meta = ScultaMeta {
        schema_version: String::from(SCHEMA_VERSION),
        producer: ProducerMeta {
            tool: String::from("sculta"),
            version: String::from("0.1.0"),
            source_sha256: String::from(
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            ),
        },
        artifact_path: String::from("bracket.svg"),
        format: String::from("svg"),
        units: String::from("mm"),
        bounds: Some(BoundsMeta {
            width: 80.0,
            height: 40.0,
            intrinsic_px: None,
        }),
        semantic_anchors: anchors,
        palette_tokens: BTreeMap::new(),
        safe_zones: Vec::new(),
        timing_cues: Vec::new(),
        keepouts_3d: Vec::new(),
        document_version: None,
    };
    meta.to_json_string()
        .expect("serialize projection sidecar")
        .into_bytes()
}

// ---------------------------------------------------------------------------
// 1. All 5 packs end-to-end (compile, SVG, PNG, DXF, sidecar, exact CAD coords)
// ---------------------------------------------------------------------------

#[test]
fn all_five_packs_end_to_end_export_and_cad2d_exact_dxf_coordinates() {
    let fonts = test_fonts();
    #[cfg(feature = "bundled-fonts")]
    let bundled = FontRegistry::bundled();

    for &(pack, expected_units, expected_insunits) in ALL_PACKS {
        let recipe = pack_recipe(pack);
        let out = compile_source(&recipe, &fonts, CompileConfig::default())
            .unwrap_or_else(|e| panic!("pack `{pack}` recipe failed to compile: {e}"));
        assert!(
            out.report.is_clean(),
            "pack `{pack}` must compile with 0 errors and 0 warnings, got errors={:?} warnings={:?}",
            out.report.errors,
            out.report.warnings
        );
        assert_eq!(out.exit_code(), ExitCode::Success);

        let scene = out.scene.expect("clean pack must yield scene");
        assert_eq!(scene.units, expected_units);

        // SVG
        let svg = render_svg(&scene);
        assert_valid_svg_markup(&svg, expected_units);

        // PNG proof (bundled-fonts)
        #[cfg(feature = "bundled-fonts")]
        {
            let (png, w, h) = sculta_scene2d::render_png_proof(&scene, &bundled, 480)
                .unwrap_or_else(|e| panic!("pack `{pack}` PNG proof failed: {e}"));
            assert!(w > 0 && h > 0, "pack `{pack}` PNG dims must be positive");
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "pack `{pack}` PNG header");
        }

        // DXF
        let dxf =
            render_dxf(&scene).unwrap_or_else(|e| panic!("pack `{pack}` DXF export failed: {e}"));
        let summary = parse_dxf_summary(&dxf)
            .unwrap_or_else(|e| panic!("pack `{pack}` DXF parse failed: {e}"));
        assert_eq!(summary.acad_version, "AC1024", "pack `{pack}` ACADVER");
        assert_eq!(
            summary.insunits, expected_insunits,
            "pack `{pack}` INSUNITS"
        );
        let total_entities: usize = summary.entity_counts.values().sum();
        assert!(
            total_entities > 0,
            "pack `{pack}` DXF must contain non-empty entities"
        );

        // .sculta-meta.json sidecar
        let meta = build_sculta_meta(
            &scene,
            env!("CARGO_PKG_VERSION"),
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            &format!("{pack}.svg"),
            "svg",
            None,
        )
        .unwrap_or_else(|e| panic!("pack `{pack}` build_sculta_meta failed: {e}"));
        meta.validate()
            .unwrap_or_else(|e| panic!("pack `{pack}` sidecar validate failed: {e}"));
        let roundtrip =
            ScultaMeta::from_json_str(&meta.to_json_string().expect("serialize sidecar"))
                .expect("parse sidecar JSON");
        assert_eq!(roundtrip.units, expected_units);

        // Exact authored coordinate assertions on cad2d recipe DXF.
        if pack == "cad2d" {
            let ents = parse_dxf_modelspace_entities(&dxf);

            // hole(cx=25, cy=30, d=12) -> CIRCLE at (25.0, 30.0), r=6.0
            let bore = ents
                .iter()
                .find(|e| e.kind == "CIRCLE")
                .expect("cad2d DXF must contain CIRCLE for hole(25, 30)");
            assert!(
                approx_eq(bore.f64_group("10").expect("cx"), 25.0, 1e-4),
                "bore cx: {:?}",
                bore.pairs
            );
            assert!(
                approx_eq(bore.f64_group("20").expect("cy"), 30.0, 1e-4),
                "bore cy: {:?}",
                bore.pairs
            );
            assert!(
                approx_eq(bore.f64_group("40").expect("r"), 6.0, 1e-4),
                "bore radius: {:?}",
                bore.pairs
            );

            // poly([[0,0],[100,0],[100,60],[0,60]], closed=true, fillet=4, layer="OUTLINE"):
            // 4 corner fillet ARCs (r=4.0 at centers (4,4), (96,4), (96,56), (4,56))
            // plus LINE/LWPOLYLINE edges spanning exact [0, 100] x [0, 60].
            let outline_arcs: Vec<&RawDxfEntity> = ents
                .iter()
                .filter(|e| e.kind == "ARC" && e.layer() == "OUTLINE")
                .collect();
            assert_eq!(outline_arcs.len(), 4, "expected 4 R4 corner fillet ARCs");
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for arc in &outline_arcs {
                let cx = arc.f64_group("10").expect("arc cx");
                let cy = arc.f64_group("20").expect("arc cy");
                let r = arc.f64_group("40").expect("arc r");
                assert!(approx_eq(r, 4.0, 1e-4), "expected R4 fillet arc, got {r}");
                min_x = min_x.min(cx - r);
                max_x = max_x.max(cx + r);
                min_y = min_y.min(cy - r);
                max_y = max_y.max(cy + r);
            }
            let expected_centers = [
                (4.0, 4.0, 180.0, 270.0),
                (96.0, 4.0, 270.0, 0.0),
                (96.0, 56.0, 0.0, 90.0),
                (4.0, 56.0, 90.0, 180.0),
            ];
            for (ex, ey, start_deg, end_deg) in expected_centers {
                assert!(
                    outline_arcs.iter().any(|a| {
                        approx_eq(a.f64_group("10").unwrap_or(-1.0), ex, 1e-4)
                            && approx_eq(a.f64_group("20").unwrap_or(-1.0), ey, 1e-4)
                            && approx_eq(a.f64_group("50").unwrap_or(-1.0), start_deg, 1e-4)
                            && approx_eq(a.f64_group("51").unwrap_or(-1.0), end_deg, 1e-4)
                    }),
                    "missing fillet ARC centered at ({ex}, {ey}) sweep {start_deg}->{end_deg}: {:?}",
                    outline_arcs.iter().map(|a| &a.pairs).collect::<Vec<_>>()
                );
            }
            let outline_lines: Vec<([f64; 2], [f64; 2])> = ents
                .iter()
                .filter(|e| e.kind == "LINE" && e.layer() == "OUTLINE")
                .map(|e| {
                    (
                        [
                            e.f64_group("10").expect("lx0"),
                            e.f64_group("20").expect("ly0"),
                        ],
                        [
                            e.f64_group("11").expect("lx1"),
                            e.f64_group("21").expect("ly1"),
                        ],
                    )
                })
                .collect();
            let seg_matches = |a: [f64; 2], b: [f64; 2]| -> bool {
                outline_lines.iter().any(|&(p, q)| {
                    (approx_eq(p[0], a[0], 1e-4)
                        && approx_eq(p[1], a[1], 1e-4)
                        && approx_eq(q[0], b[0], 1e-4)
                        && approx_eq(q[1], b[1], 1e-4))
                        || (approx_eq(p[0], b[0], 1e-4)
                            && approx_eq(p[1], b[1], 1e-4)
                            && approx_eq(q[0], a[0], 1e-4)
                            && approx_eq(q[1], a[1], 1e-4))
                })
            };
            for (p0, p1) in [
                ([4.0, 0.0], [96.0, 0.0]),
                ([100.0, 4.0], [100.0, 56.0]),
                ([96.0, 60.0], [4.0, 60.0]),
                ([0.0, 56.0], [0.0, 4.0]),
            ] {
                assert!(
                    seg_matches(p0, p1),
                    "missing trimmed OUTLINE tangent LINE {p0:?}->{p1:?}; found {outline_lines:?}"
                );
            }
            for ent in ents.iter().filter(|e| e.layer() == "OUTLINE") {
                if ent.kind == "LINE" {
                    for (gx, gy) in [("10", "20"), ("11", "21")] {
                        if let (Some(x), Some(y)) = (ent.f64_group(gx), ent.f64_group(gy)) {
                            min_x = min_x.min(x);
                            max_x = max_x.max(x);
                            min_y = min_y.min(y);
                            max_y = max_y.max(y);
                        }
                    }
                } else if ent.kind == "LWPOLYLINE" {
                    for [x, y] in ent.xy_pairs() {
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
            assert!(
                approx_eq(min_x, 0.0, 1e-4)
                    && approx_eq(max_x, 100.0, 1e-4)
                    && approx_eq(min_y, 0.0, 1e-4)
                    && approx_eq(max_y, 60.0, 1e-4),
                "expected OUTLINE bbox [0,100]x[0,60], got [{min_x},{max_x}]x[{min_y},{max_y}]"
            );

            // dim_linear(from=[0, 0], to=[100, 0], offset=-12, label="100.0")
            let lin = ents
                .iter()
                .find(|e| e.kind == "DIMENSION" && e.i32_group("70") == Some(33))
                .expect("linear DIMENSION (70=33)");
            assert!(approx_eq(lin.f64_group("13").expect("x0"), 0.0, 1e-4));
            assert!(approx_eq(lin.f64_group("23").expect("y0"), 0.0, 1e-4));
            assert!(approx_eq(lin.f64_group("14").expect("x1"), 100.0, 1e-4));
            assert!(approx_eq(lin.f64_group("24").expect("y1"), 0.0, 1e-4));
            assert!(approx_eq(lin.f64_group("20").expect("def_y"), -12.0, 1e-4));
            assert!(approx_eq(lin.f64_group("42").expect("meas"), 100.0, 1e-4));
            assert_eq!(lin.str_group("1"), Some("100.0"));

            // dim_rad(bore, offset=10, label="R6.0") -> 70=36, 42=6.0, 1="R6.0"
            let rad = ents
                .iter()
                .find(|e| e.kind == "DIMENSION" && e.i32_group("70") == Some(36))
                .expect("radial DIMENSION (70=36)");
            assert!(approx_eq(rad.f64_group("42").expect("rad meas"), 6.0, 1e-4));
            assert_eq!(rad.str_group("1"), Some("R6.0"));
            assert!(approx_eq(rad.f64_group("10").expect("rad cx"), 25.0, 1e-4));
            assert!(approx_eq(rad.f64_group("20").expect("rad cy"), 30.0, 1e-4));
        }
    }

    // Separate cad2d DXF check: diameter=true -> group 70 = 35, group 42 = 12.0.
    let diam_src = r#"pack("cad2d")
units("mm")
theme("blueprint")
canvas(sheet="A4", scale="1:1")

plate = poly(points=[[0, 0], [100, 0], [100, 60], [0, 60]], closed=true, layer="OUTLINE")
bore = hole(cx=25, cy=30, d=12, min_wall=4.0)
centerline(bore)
dim_rad(bore, offset=10, diameter=true)
"#;
    let diam_out =
        compile_source(diam_src, &fonts, CompileConfig::default()).expect("diameter cad2d compile");
    assert!(
        diam_out.report.is_clean(),
        "diameter cad2d must be clean: {:?}",
        diam_out.report
    );
    let diam_dxf = render_dxf(diam_out.scene.as_ref().expect("scene")).expect("diameter DXF");
    let diam_summary = parse_dxf_summary(&diam_dxf).expect("parse diameter DXF");
    assert_eq!(diam_summary.acad_version, "AC1024");
    assert_eq!(diam_summary.insunits, 4);
    let diam_ents = parse_dxf_modelspace_entities(&diam_dxf);
    let diam_dim = diam_ents
        .iter()
        .find(|e| e.kind == "DIMENSION" && e.i32_group("70") == Some(35))
        .expect("diametric DIMENSION (70=35) must be emitted");
    assert!(
        approx_eq(diam_dim.f64_group("42").expect("diam meas"), 12.0, 1e-4),
        "expected diameter measurement 12.0, got {:?}",
        diam_dim.f64_group("42")
    );
    // Also verify unfilleted poly vertices exact [0,0], [100,0], [100,60], [0,60] in DXF.
    let poly_ent = diam_ents
        .iter()
        .find(|e| e.kind == "LWPOLYLINE" && e.layer() == "OUTLINE")
        .expect("OUTLINE LWPOLYLINE");
    let pts = poly_ent.xy_pairs();
    assert_eq!(pts.len(), 4);
    for (got, expected) in pts
        .iter()
        .zip([[0.0, 0.0], [100.0, 0.0], [100.0, 60.0], [0.0, 60.0]])
    {
        assert!(
            approx_eq(got[0], expected[0], 1e-4) && approx_eq(got[1], expected[1], 1e-4),
            "expected vertex {expected:?}, got {got:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Warm --release render+lint < 50 ms performance gate across ALL 5 packs
// ---------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn warm_release_render_and_lint_under_50ms_for_all_five_packs() {
    use std::time::Instant;

    #[cfg(feature = "bundled-fonts")]
    let fonts = FontRegistry::bundled();
    #[cfg(not(feature = "bundled-fonts"))]
    let fonts = test_fonts();

    let run_pack_pipeline = |recipe: &str| {
        let out = compile_source(recipe, &fonts, CompileConfig::default())
            .expect("pack compile should succeed");
        assert!(
            out.report.is_clean(),
            "pack must compile cleanly in perf gate: {:?}",
            out.report
        );
        let scene = out.scene.expect("scene present");
        let svg = render_svg(&scene);
        assert!(!svg.is_empty());
        let dxf = render_dxf(&scene).expect("DXF render");
        assert!(!dxf.is_empty());
        #[cfg(feature = "bundled-fonts")]
        {
            let (png, w, h) =
                sculta_scene2d::render_png_proof(&scene, &fonts, 480).expect("PNG render");
            assert!(w > 0 && h > 0 && !png.is_empty());
        }
    };

    for &(pack, _, _) in ALL_PACKS {
        let recipe = pack_recipe(pack);

        #[cfg(not(debug_assertions))]
        {
            // 1 warmup iteration + 5 measured iterations.
            run_pack_pipeline(&recipe);
            let mut samples_ms = [0.0_f64; 5];
            for slot in &mut samples_ms {
                let t0 = Instant::now();
                run_pack_pipeline(&recipe);
                *slot = t0.elapsed().as_secs_f64() * 1_000.0;
            }
            samples_ms.sort_by(f64::total_cmp);
            let median_ms = samples_ms[2];
            println!("PACK_PERF pack={pack} median_ms={median_ms:.2}");
            assert!(
                median_ms < 50.0,
                "pack `{pack}` warm --release median {median_ms:.2} ms exceeded 50 ms gate (samples={samples_ms:?})"
            );
        }

        #[cfg(debug_assertions)]
        {
            let t0 = Instant::now();
            run_pack_pipeline(&recipe);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            println!("PACK_PERF_DEBUG pack={pack} elapsed_ms={elapsed_ms:.2}");
        }
    }
}

// ---------------------------------------------------------------------------
// 3. OBS-11 CSS regression tests via cad2d import_proj (< 50 ms, ASSET_INTEGRITY)
// ---------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn obs11_css_escape_and_function_quote_chains_fail_fast_in_cad2d() {
    use std::time::Instant;

    let fonts = test_fonts();
    // Warm up font registry outside the timed window.
    let _ = compile_source(
        "pack(\"cad2d\")\nunits(\"mm\")\n",
        &fonts,
        CompileConfig::default(),
    );

    // Payload A: Exact Refine 5 `"\\" "` escape quirk (one <style> per level, L=63 userSpaceOnUse chain).
    let mut refine5_styles = String::new();
    let mut refine5_defs = String::from(
        r##"<clipPath id="c0" clipPathUnits="userSpaceOnUse"><rect x="0" y="0" width="100" height="100"/></clipPath>"##,
    );
    for level in 1..=63 {
        let prev = level - 1;
        let _ = write!(
            refine5_styles,
            r##"<style>.k{level}{{ font-family:"\\" "; clip-path:url(#c{prev}) }}</style>"##
        );
        let _ = write!(
            refine5_defs,
            r##"<clipPath id="c{level}" class="k{level}" clipPathUnits="userSpaceOnUse"><rect class="k{level}" x="0" y="0" width="100" height="100"/></clipPath>"##
        );
    }
    let refine5_svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">{refine5_styles}<defs>{refine5_defs}</defs><rect x="0" y="0" width="100" height="100" clip-path="url(#c63)" fill="#000"/></svg>"##
    );

    // Payload B: Single-<style> L=63 `f(") ; clip-path:url(#c{prev}) ; x(")` userSpaceOnUse chain.
    let mut fnquote_style = String::new();
    let mut fnquote_defs = String::from(
        r##"<clipPath id="c0" clipPathUnits="userSpaceOnUse"><rect x="0" y="0" width="100" height="100"/></clipPath>"##,
    );
    for level in 1..=63 {
        let prev = level - 1;
        let _ = write!(
            fnquote_style,
            r##".k{level}{{font-family:f(") ; clip-path:url(#c{prev}) ; stroke-opacity:x(")}}"##
        );
        let _ = write!(
            fnquote_defs,
            r##"<clipPath id="c{level}" class="k{level}" clipPathUnits="userSpaceOnUse"><rect class="k{level}" x="0" y="0" width="100" height="100"/></clipPath>"##
        );
    }
    let fnquote_svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><style>{fnquote_style}</style><defs>{fnquote_defs}</defs><rect x="0" y="0" width="100" height="100" clip-path="url(#c63)" fill="#000"/></svg>"##
    );

    let mut store = MemoryAssetStore::new();
    store
        .insert("parts/obs11_refine5.svg", refine5_svg.into_bytes())
        .expect("insert refine5 svg");
    store
        .insert("parts/obs11_fnquote.svg", fnquote_svg.into_bytes())
        .expect("insert fnquote svg");

    for (label, asset) in [
        ("refine5_escape_l63", "parts/obs11_refine5.svg"),
        ("single_style_fnquote_l63", "parts/obs11_fnquote.svg"),
    ] {
        let src = format!(
            "pack(\"cad2d\")\nunits(\"mm\")\np = import_proj(\"{asset}\", role=\"elevation\", x=0, y=0)\n"
        );
        // Unconditional correctness assertion (debug + release).
        let out = compile_source_with_assets(&src, &fonts, &store, CompileConfig::default())
            .unwrap_or_else(|e| panic!("{label} should return CompileOutput, got {e}"));
        assert_eq!(
            out.exit_code(),
            ExitCode::StrictLintFailure,
            "{label} must fail strict lint"
        );
        assert!(
            out.report.errors.iter().any(|d| {
                d.code == DiagnosticCode::AssetIntegrity && d.severity == Severity::Error
            }),
            "{label} must emit Layer 1 ASSET_INTEGRITY, got {:?}",
            out.report.errors
        );

        // Timing assertion gated on warmed release median to avoid debug scheduler flake.
        #[cfg(not(debug_assertions))]
        {
            let mut samples = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                let timed =
                    compile_source_with_assets(&src, &fonts, &store, CompileConfig::default())
                        .expect("timed compile");
                samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
                assert_eq!(timed.exit_code(), ExitCode::StrictLintFailure);
            }
            samples.sort_by(f64::total_cmp);
            let median_ms = samples[samples.len() / 2];
            println!("OBS11_PERF case={label} median_ms={median_ms:.2}");
            assert!(
                median_ms < 50.0,
                "{label} release median {median_ms:.2} ms >= 50.0 ms"
            );
        }
        #[cfg(debug_assertions)]
        {
            let t0 = Instant::now();
            let _ = compile_source_with_assets(&src, &fonts, &store, CompileConfig::default());
            println!(
                "OBS11_PERF_DEBUG case={label} elapsed_ms={:.2}",
                t0.elapsed().as_secs_f64() * 1_000.0
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Realistic 3D sculta-style projection bridge (import_proj)
// ---------------------------------------------------------------------------

#[test]
fn realistic_3d_sculta_projection_bridge_emits_exact_anchor_dxf_and_meta() {
    let fonts = test_fonts();
    let mut store = MemoryAssetStore::new();
    store
        .insert("parts/bracket.svg", realistic_projection_svg())
        .expect("insert bracket.svg");
    store
        .insert(
            "parts/bracket.svg.sculta-meta.json",
            realistic_projection_meta(),
        )
        .expect("insert bracket sidecar");

    let src = r#"pack("cad2d")
units("mm")
theme("blueprint")
canvas(sheet="A4", scale="1:1")

p = import_proj("parts/bracket.svg", role="elevation", x=10, y=10)
dim_linear(from=p.bore_a, to=p.bore_b, offset=-12, label="40.0")
"#;

    let out = compile_source_with_assets(src, &fonts, &store, CompileConfig::default())
        .expect("projection bridge compile");
    assert!(
        out.report.is_clean(),
        "projection bridge must compile with 0 errors and 0 warnings, got errors={:?} warnings={:?}",
        out.report.errors,
        out.report.warnings
    );
    assert_eq!(out.exit_code(), ExitCode::Success);
    let scene = out.scene.expect("projection scene");

    // SVG output
    let svg = render_svg(&scene);
    assert_valid_svg_markup(&svg, "mm");
    assert!(svg.contains("40.0"), "SVG should contain 40.0 dimension");

    // DXF output with exact authored coordinates: bore_a=(30, 35), bore_b=(70, 35)
    let dxf = render_dxf(&scene).expect("projection DXF");
    let summary = parse_dxf_summary(&dxf).expect("parse projection DXF");
    assert_eq!(summary.acad_version, "AC1024");
    assert_eq!(summary.insunits, 4);
    assert!(summary.layers.contains("PROJECTION"));
    assert!(summary.layers.contains("DIMS"));
    assert!(
        summary
            .entity_counts
            .get("LWPOLYLINE")
            .copied()
            .unwrap_or(0)
            >= 4,
        "expected flattened outline + 3 circular/use features, got {:?}",
        summary.entity_counts
    );

    let ents = parse_dxf_modelspace_entities(&dxf);
    let lin = ents
        .iter()
        .find(|e| e.kind == "DIMENSION" && e.i32_group("70") == Some(33))
        .expect("linear DIMENSION for bore_a -> bore_b");
    assert!(
        approx_eq(lin.f64_group("13").expect("bore_a x"), 30.0, 1e-4)
            && approx_eq(lin.f64_group("23").expect("bore_a y"), 35.0, 1e-4),
        "expected bore_a=(30,35), got ({:?}, {:?})",
        lin.f64_group("13"),
        lin.f64_group("23")
    );
    assert!(
        approx_eq(lin.f64_group("14").expect("bore_b x"), 70.0, 1e-4)
            && approx_eq(lin.f64_group("24").expect("bore_b y"), 35.0, 1e-4),
        "expected bore_b=(70,35), got ({:?}, {:?})",
        lin.f64_group("14"),
        lin.f64_group("24")
    );
    assert!(approx_eq(lin.f64_group("42").expect("meas"), 40.0, 1e-4));
    assert_eq!(lin.str_group("1"), Some("40.0"));
    // offset=-12 below y=35 -> def_y = 23.0
    assert!(approx_eq(lin.f64_group("20").expect("def_y"), 23.0, 1e-4));

    // Sidecar validation
    let meta = build_sculta_meta(
        &scene,
        env!("CARGO_PKG_VERSION"),
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "bracket_drawing.svg",
        "svg",
        None,
    )
    .expect("build sidecar");
    meta.validate().expect("validate sidecar");
    let parsed =
        ScultaMeta::from_json_str(&meta.to_json_string().expect("serialize")).expect("parse");
    assert_eq!(parsed.units, "mm");
    let p_anchor = parsed
        .semantic_anchors
        .get("p")
        .expect("sidecar should expose projection node `p`");
    assert!(p_anchor.ports.contains_key("bore_a"));
    assert!(p_anchor.ports.contains_key("bore_b"));
}

// ---------------------------------------------------------------------------
// 5. Automated Sculta-2D -> Sculta-Doc cross-tool handoff contract (FU-012 P3-1)
// ---------------------------------------------------------------------------

#[test]
fn sculta_2d_to_sculta_doc_handoff_sidecar_and_svg_contract() {
    let fonts = test_fonts();
    #[cfg(feature = "bundled-fonts")]
    let bundled = FontRegistry::bundled();

    let mut store = MemoryAssetStore::new();
    store
        .insert("parts/bracket.svg", realistic_projection_svg())
        .expect("insert bracket.svg");
    store
        .insert(
            "parts/bracket.svg.sculta-meta.json",
            realistic_projection_meta(),
        )
        .expect("insert bracket sidecar");

    // `cad2d` with `import_proj` exports semantic anchors for the projection node alongside
    // physical mm bounds; we also verify the pure-geometry `cad2d` starter recipe below.
    let cad2d_anchored_src = r#"pack("cad2d")
units("mm")
theme("blueprint")
canvas(sheet="A4", scale="1:1")

p = import_proj("parts/bracket.svg", role="elevation", x=10, y=10)
dim_linear(from=p.bore_a, to=p.bore_b, offset=-12, label="40.0")
"#;

    let cases: [(&str, &str, String, bool); 6] = [
        ("figure", "px", pack_recipe("figure"), true),
        ("arch", "px", pack_recipe("arch"), true),
        ("wire", "px", pack_recipe("wire"), true),
        ("plan", "m", pack_recipe("plan"), true),
        ("cad2d", "mm", cad2d_anchored_src.to_owned(), true),
        ("cad2d_recipe", "mm", pack_recipe("cad2d"), false),
    ];

    for (label, expected_units, src, require_anchors) in &cases {
        let out = compile_source_with_assets(src, &fonts, &store, CompileConfig::default())
            .unwrap_or_else(|e| panic!("handoff case `{label}` compile failed: {e}"));
        assert!(
            out.report.is_clean(),
            "handoff case `{label}` must be clean: {:?}",
            out.report
        );
        let scene = out.scene.expect("scene present");

        let svg = render_svg(&scene);
        assert_valid_svg_markup(&svg, expected_units);

        let artifact = format!("{label}.svg");
        let meta = build_sculta_meta(
            &scene,
            env!("CARGO_PKG_VERSION"),
            "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            &artifact,
            "svg",
            None,
        )
        .unwrap_or_else(|e| panic!("handoff case `{label}` sidecar build failed: {e}"));
        let raw_json = meta.to_json_string().expect("serialize sidecar");
        let parsed = ScultaMeta::from_json_str(&raw_json)
            .unwrap_or_else(|e| panic!("handoff case `{label}` sidecar parse failed: {e}"));
        parsed
            .validate()
            .unwrap_or_else(|e| panic!("handoff case `{label}` sidecar validate failed: {e}"));

        assert_eq!(parsed.schema_version, "1.0");
        assert_eq!(parsed.producer.tool, "sculta-2d");
        assert_eq!(parsed.format, "svg");
        assert_eq!(parsed.units, *expected_units);
        let bounds = parsed.bounds.expect("sidecar bounds required");
        assert!(
            bounds.width.is_finite()
                && bounds.width > 0.0
                && bounds.height.is_finite()
                && bounds.height > 0.0,
            "case `{label}` bounds must be strictly positive finite: {bounds:?}"
        );
        assert!(
            !parsed.safe_zones.is_empty(),
            "case `{label}` sidecar must expose safe_zones"
        );
        if *require_anchors {
            assert!(
                !parsed.semantic_anchors.is_empty(),
                "case `{label}` sidecar must expose non-empty semantic_anchors"
            );
        }

        // When bundled-fonts is active, prove usvg + resvg rasterize the SVG cleanly.
        #[cfg(feature = "bundled-fonts")]
        {
            let (png, w, h) = sculta_scene2d::render_png_proof(&scene, &bundled, 480)
                .unwrap_or_else(|e| panic!("handoff case `{label}` resvg proof failed: {e}"));
            assert!(w > 0 && h > 0);
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        }
    }
}

// ---------------------------------------------------------------------------
// 6. MCP schema budget (<= 516), grammar tokens (< 250), and all 11 topics
// ---------------------------------------------------------------------------

#[test]
fn mcp_schema_budget_516_grammar_tokens_and_all_11_lazy_topics() {
    let mut server = Sculta2dMcp::with_fonts(test_fonts());
    let tools = server.tools();
    assert_eq!(tools.len(), 4);
    let schema_tokens =
        validate_tool_suite(&tools, 516).expect("4-tool MCP schema must stay within <= 516 tokens");
    assert_eq!(schema_tokens, estimate_schema_tokens(&tools));
    assert!(
        schema_tokens <= 516,
        "MCP schema token count {schema_tokens} exceeded 516"
    );

    // Verify tools/list JSON-RPC response matches.
    let list_resp = handle_jsonrpc_value(
        &mut server,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }),
    )
    .expect("tools/list response");
    let listed_names: Vec<&str> = list_resp["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(listed_names, vec!["eval", "inspect", "tx", "export"]);

    // Verify grammar raw EBNF < 250 and full serialized JSON < 250 lexical tokens.
    let raw_ebnf_tokens = count_lexical_tokens(grammar_text());
    assert!(
        raw_ebnf_tokens > 0 && raw_ebnf_tokens < 250,
        "raw grammar EBNF tokens ({raw_ebnf_tokens}) must be < 250"
    );
    let grammar_res = server.call_tool("inspect", json!({ "topic": "grammar" }));
    assert!(!grammar_res.is_error, "grammar topic must succeed");
    let full_json_tokens = count_lexical_tokens(&grammar_res.text);
    assert!(
        full_json_tokens > 0 && full_json_tokens < 250,
        "full grammar JSON payload tokens ({full_json_tokens}) must be < 250"
    );

    // All 11 lazy topics return valid JSON.
    assert_eq!(AVAILABLE_TOPICS.len(), 11);
    for topic in AVAILABLE_TOPICS {
        let res = server.call_tool("inspect", json!({ "topic": topic }));
        assert!(
            !res.is_error,
            "topic `{topic}` must return valid response, got: {}",
            res.text
        );
        let parsed: Value = serde_json::from_str(&res.text)
            .unwrap_or_else(|e| panic!("topic `{topic}` returned invalid JSON: {e}"));
        assert_eq!(parsed["topic"], *topic);
    }
}

// ---------------------------------------------------------------------------
// 7. CLI sandbox (--root, SCULTA_2D_ROOT), MCP strict rollback, exit codes
// ---------------------------------------------------------------------------

#[cfg(feature = "cli")]
mod cli_tests {
    use std::fs;
    use std::io::{BufRead, BufReader, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Output, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::{Value, json};

    use super::{pack_recipe, realistic_projection_meta, realistic_projection_svg};

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            loop {
                let id = SEQ.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!(
                    "sculta-2d-p23-m4-{label}-{}-{id}",
                    std::process::id()
                ));
                match fs::create_dir(&path) {
                    Ok(()) => return Self { path },
                    Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(err) => panic!("create temp test dir {}: {err}", path.display()),
                }
            }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn write_text(&self, rel: &str, contents: &str) -> PathBuf {
            let p = self.path.join(rel);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).expect("create parent dirs");
            }
            fs::write(&p, contents).expect("write text file");
            p
        }

        fn write_bytes(&self, rel: &str, bytes: &[u8]) -> PathBuf {
            let p = self.path.join(rel);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).expect("create parent dirs");
            }
            fs::write(&p, bytes).expect("write binary file");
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

    fn run_cli_with_env(args: &[&str], env_root: Option<&Path>) -> Output {
        let mut cmd = Command::new(bin());
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd.env_remove("SCULTA_2D_ROOT");
        if let Some(root) = env_root {
            cmd.env("SCULTA_2D_ROOT", root);
        }
        cmd.output().expect("execute sculta-2d CLI")
    }

    fn assert_asset_integrity_error(stderr: &[u8], context: &str) {
        let val: Value = serde_json::from_slice(stderr).unwrap_or_else(|e| {
            panic!(
                "{context}: expected JSON stderr, got `{}` ({e})",
                String::from_utf8_lossy(stderr)
            )
        });
        assert_eq!(val["ok"], false, "{context}: expected ok=false: {val}");
        let errors = val["errors"].as_array().expect("errors array");
        assert!(
            errors
                .iter()
                .any(|d| d["code"] == "ASSET_INTEGRITY" && d["severity"] == "error"),
            "{context}: expected Layer 1 ASSET_INTEGRITY, got {val}"
        );
    }

    #[test]
    fn cli_fs_asset_store_sandbox_root_flag_env_and_escape_blocks() {
        let work = TempDirGuard::new("sandbox");
        let root_dir = work.path().join("asset_root");
        let outside_dir = work.path().join("outside");
        let out_dir = work.path().join("outputs");
        fs::create_dir_all(root_dir.join("parts")).expect("mkdir asset_root/parts");
        fs::create_dir_all(&outside_dir).expect("mkdir outside");
        fs::create_dir_all(&out_dir).expect("mkdir outputs");

        fs::write(
            root_dir.join("parts/bracket.svg"),
            realistic_projection_svg(),
        )
        .expect("write bracket.svg");
        fs::write(
            root_dir.join("parts/bracket.svg.sculta-meta.json"),
            realistic_projection_meta(),
        )
        .expect("write bracket sidecar");
        fs::write(outside_dir.join("escape.svg"), realistic_projection_svg())
            .expect("write outside escape.svg");

        let valid_src = work.write_text(
            "valid_import.sp",
            r#"pack("cad2d")
units("mm")
canvas(sheet="A4", scale="1:1")
p = import_proj("parts/bracket.svg", role="elevation", x=10, y=10)
dim_linear(from=p.bore_a, to=p.bore_b, offset=-12, label="40.0")
"#,
        );

        // 1a. Valid relative SVG + sidecar passes exit 0 via `--root`.
        let out_flag_svg = out_dir.join("ok_flag.svg");
        let res_flag = run_cli_with_env(
            &[
                "export",
                &valid_src.to_string_lossy(),
                "--root",
                &root_dir.to_string_lossy(),
                "--out",
                &out_flag_svg.to_string_lossy(),
            ],
            None,
        );
        assert_eq!(
            res_flag.status.code(),
            Some(0),
            "--root valid import must exit 0, stderr={}",
            String::from_utf8_lossy(&res_flag.stderr)
        );
        assert!(out_flag_svg.is_file());
        assert!(out_dir.join("ok_flag.svg.sculta-meta.json").is_file());

        // 1b. Valid relative SVG + sidecar passes exit 0 via `SCULTA_2D_ROOT` env var.
        let out_env_svg = out_dir.join("ok_env.svg");
        let res_env = run_cli_with_env(
            &[
                "export",
                &valid_src.to_string_lossy(),
                "--out",
                &out_env_svg.to_string_lossy(),
            ],
            Some(&root_dir),
        );
        assert_eq!(
            res_env.status.code(),
            Some(0),
            "SCULTA_2D_ROOT valid import must exit 0, stderr={}",
            String::from_utf8_lossy(&res_env.stderr)
        );
        assert!(out_env_svg.is_file());
        assert!(out_dir.join("ok_env.svg.sculta-meta.json").is_file());

        // 2. Escape cases MUST all fail with Layer 1 ASSET_INTEGRITY (exit 3) and write ZERO files.
        let mut escape_cases: Vec<(&str, String)> = vec![
            ("parent_traversal", String::from("../outside/escape.svg")),
            ("absolute_etc_hosts", String::from("/etc/hosts")),
            ("windows_drive_prefix", String::from(r"C:\\foo.svg")),
        ];

        #[cfg(unix)]
        {
            let link_path = root_dir.join("parts/escape_link.svg");
            std::os::unix::fs::symlink(outside_dir.join("escape.svg"), &link_path)
                .expect("create escaping symlink");
            escape_cases.push(("unix_symlink_escape", String::from("parts/escape_link.svg")));
        }

        for (label, escaped_path) in &escape_cases {
            let src_file = work.write_text(
                &format!("bad_{label}.sp"),
                &format!(
                    "pack(\"cad2d\")\nunits(\"mm\")\np = import_proj(\"{escaped_path}\", x=0, y=0)\n"
                ),
            );
            let out_svg = out_dir.join(format!("should_not_exist_{label}.svg"));
            let out_meta = out_dir.join(format!("should_not_exist_{label}.svg.sculta-meta.json"));

            let res = run_cli_with_env(
                &[
                    "export",
                    &src_file.to_string_lossy(),
                    "--root",
                    &root_dir.to_string_lossy(),
                    "--out",
                    &out_svg.to_string_lossy(),
                ],
                None,
            );
            assert_eq!(
                res.status.code(),
                Some(3),
                "{label} must fail with exit 3, stderr={}",
                String::from_utf8_lossy(&res.stderr)
            );
            assert_asset_integrity_error(&res.stderr, label);
            let err_str = String::from_utf8_lossy(&res.stderr);
            assert!(
                err_str.contains("outside root")
                    || err_str.contains("escape")
                    || err_str.contains("absolute")
                    || err_str.contains("drive")
                    || err_str.contains("parent"),
                "{label}: expected sandbox rejection reason in stderr, got: {err_str}"
            );
            assert!(
                !out_svg.exists() && !out_meta.exists(),
                "{label} must write ZERO output files or sidecars"
            );

            // Also verify via SCULTA_2D_ROOT env var for parent traversal.
            if *label == "parent_traversal" {
                let env_out_svg = out_dir.join("should_not_exist_env_escape.svg");
                let env_out_meta = out_dir.join("should_not_exist_env_escape.svg.sculta-meta.json");
                let res_e = run_cli_with_env(
                    &[
                        "export",
                        &src_file.to_string_lossy(),
                        "--out",
                        &env_out_svg.to_string_lossy(),
                    ],
                    Some(&root_dir),
                );
                assert_eq!(res_e.status.code(), Some(3));
                assert_asset_integrity_error(&res_e.stderr, "env_parent_traversal");
                assert!(!env_out_svg.exists() && !env_out_meta.exists());
            }
        }
    }

    #[test]
    fn cli_mcp_strict_cow_rollback_preserves_prior_plan_scene_byte_identically() {
        let work = TempDirGuard::new("mcp-rollback");
        let root_dir = work.path().join("root");
        fs::create_dir_all(&root_dir).expect("mkdir root");
        work.write_bytes("escape.svg", &realistic_projection_svg());

        let mut child = Command::new(bin())
            .args(["mcp", "--stdio", "--root", &root_dir.to_string_lossy()])
            .env_remove("SCULTA_2D_ROOT")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn sculta-2d mcp --stdio --root");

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

        send(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize" }));
        assert_eq!(recv()["result"]["serverInfo"]["name"], "sculta-2d");
        send(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));

        // Commit clean `plan` scene.
        let plan_code = pack_recipe("plan");
        send(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": { "code": plan_code, "strict": true }
            }
        }));
        let eval_plan = recv();
        assert_eq!(
            eval_plan["result"]["isError"], false,
            "clean plan eval must succeed: {eval_plan}"
        );

        // Snapshot committed scene via inspect AND exported DXF bytes.
        send(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "inspect", "arguments": {} }
        }));
        let before_resp = recv();
        assert_eq!(before_resp["result"]["isError"], false);
        let before_text = before_resp["result"]["content"][0]["text"]
            .as_str()
            .expect("inspect text before")
            .to_owned();
        assert!(
            before_text.contains("\"hall\"") && before_text.contains("\"lab\""),
            "expected committed plan nodes in inspect: {before_text}"
        );
        let dxf_before_path = work.path().join("rollback_before.dxf");
        send(&json!({
            "jsonrpc": "2.0",
            "id": 31,
            "method": "tools/call",
            "params": {
                "name": "export",
                "arguments": { "path": dxf_before_path.to_string_lossy(), "format": "dxf" }
            }
        }));
        let exp_before = recv();
        assert_eq!(
            exp_before["result"]["isError"], false,
            "export before rollback must succeed: {exp_before}"
        );
        let dxf_before = fs::read(&dxf_before_path).expect("read rollback_before.dxf");

        // Failing import_proj("../escape.svg") under strict=true must error and roll back.
        let bad_cad =
            "pack(\"cad2d\")\nunits(\"mm\")\np = import_proj(\"../escape.svg\", x=0, y=0)\n";
        send(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": { "code": bad_cad, "strict": true }
            }
        }));
        let fail_resp = recv();
        assert_eq!(
            fail_resp["result"]["isError"], true,
            "escaped import_proj must return isError=true: {fail_resp}"
        );
        let fail_text = fail_resp["result"]["content"][0]["text"]
            .as_str()
            .expect("error payload text");
        assert!(
            fail_text.contains("ASSET_INTEGRITY"),
            "expected ASSET_INTEGRITY in error payload: {fail_text}"
        );

        // Verify inspect AND exported DXF bytes match the prior committed plan scene identically.
        send(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": { "name": "inspect", "arguments": {} }
        }));
        let after_resp = recv();
        assert_eq!(after_resp["result"]["isError"], false);
        let after_text = after_resp["result"]["content"][0]["text"]
            .as_str()
            .expect("inspect text after");
        assert_eq!(
            after_text, before_text,
            "strict=true CoW rollback must restore prior committed scene byte-identically"
        );
        let dxf_after_path = work.path().join("rollback_after.dxf");
        send(&json!({
            "jsonrpc": "2.0",
            "id": 51,
            "method": "tools/call",
            "params": {
                "name": "export",
                "arguments": { "path": dxf_after_path.to_string_lossy(), "format": "dxf" }
            }
        }));
        let exp_after = recv();
        assert_eq!(
            exp_after["result"]["isError"], false,
            "export after rollback must succeed: {exp_after}"
        );
        let dxf_after = fs::read(&dxf_after_path).expect("read rollback_after.dxf");
        assert_eq!(
            dxf_after, dxf_before,
            "strict=true CoW rollback must preserve exported DXF bytes identically"
        );

        drop(stdin);
        let status = child.wait().expect("wait MCP child");
        assert_eq!(status.code(), Some(0));
    }

    #[test]
    fn cli_exit_codes_0_1_2_3_across_phase23_packs() {
        let work = TempDirGuard::new("exit-codes");

        // Exit 0: clean pack eval + topic inspect.
        let clean_file = work.write_text("clean_arch.sp", &pack_recipe("arch"));
        let r0 = run_cli_with_env(&["eval", &clean_file.to_string_lossy()], None);
        assert_eq!(r0.status.code(), Some(0));

        let r0_topic = run_cli_with_env(&["inspect", "--topic", "pack:cad2d"], None);
        assert_eq!(r0_topic.status.code(), Some(0));

        // Exit 1: syntax error and static sema error.
        let syntax_file = work.write_text("syntax_err.sp", "pack(\"cad2d\")\npoly(points=[[0, 0]");
        let r1_syn = run_cli_with_env(&["eval", &syntax_file.to_string_lossy()], None);
        assert_eq!(r1_syn.status.code(), Some(1));

        let sema_file = work.write_text(
            "sema_err.sp",
            "pack(\"arch\")\na = box(\"NotValidInArch\")\n",
        );
        let r1_sema = run_cli_with_env(&["eval", &sema_file.to_string_lossy()], None);
        assert_eq!(r1_sema.status.code(), Some(1));

        // Exit 2: CLI usage error and missing input file.
        let r2_usage = run_cli_with_env(&["eval", "--unknown-flag-xyz"], None);
        assert_eq!(r2_usage.status.code(), Some(2));

        let missing_path = work.path().join("does_not_exist.sp");
        let r2_missing = run_cli_with_env(&["eval", &missing_path.to_string_lossy()], None);
        assert_eq!(r2_missing.status.code(), Some(2));

        // Exit 3: strict lint error (undersized wire button < 44x44 px -> CLEARANCE).
        let lint_file = work.write_text(
            "strict_lint_fail.sp",
            r#"pack("wire")
units("px")
s = screen("Tiny", device="mobile", w=360, h=640) {
    b = btn("Go", w=20, h=20)
}
"#,
        );
        let r3 = run_cli_with_env(&["eval", &lint_file.to_string_lossy()], None);
        assert_eq!(
            r3.status.code(),
            Some(3),
            "expected exit 3 on strict lint failure, stderr={}",
            String::from_utf8_lossy(&r3.stderr)
        );
        let r3_json: Value = serde_json::from_slice(&r3.stderr).expect("exit 3 stderr JSON");
        assert_eq!(r3_json["ok"], false);
        let r3_errors = r3_json["errors"].as_array().expect("errors array");
        assert!(
            r3_errors
                .iter()
                .any(|d| d["code"] == "CLEARANCE" && d["target"] == "b"),
            "expected CLEARANCE targeting tiny button `b`, got {r3_json}"
        );
    }
}
