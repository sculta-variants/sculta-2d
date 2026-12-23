//! Narrow-waist typed 2D Semantic Scene IR, glyph measurement, lints, and SVG/PNG/DXF renderers.

pub mod dxf;
pub mod fonts;
pub mod ir;
pub mod labeler;
pub mod lint;
pub mod provenance;
pub mod render;
pub mod svg_import;
pub mod theme;

pub use dxf::{DxfSummary, parse_dxf_summary, render_dxf, validate_layer_name};
pub use fonts::{
    FixtureFit, FontError, FontInkMeasurer, FontRegistry, TextLayout, TextMeasurer, TextMetrics,
};
pub use ir::{
    ButtonVariant, DimensionKind, EdgeRole, NodeKind, NodePresentation, RequiredMarker, Scene2D,
    SceneEdge, SceneGraphic, SceneLabel, SceneNode, StrokeStyle, TextAnchor, default_unit_scale,
};
pub use labeler::{
    EdgeSegmentObstacle, LabelCandidateRequest, LabelObstacle, LabelerConfig, place_edge_labels,
};
pub use lint::{
    container_header_obstacles, frame_stroke_rects, hard_inner_bounds, is_supported_units,
    lint_scene, lint_scene_with_fonts, measure_graphic_ink_bounds, repel_points_rstar,
    room_title_is_clear,
};
pub use provenance::{SourceProvenance, SourceSpan};
pub use render::{
    DimensionGeometry, RenderError, build_sculta_meta, compute_dimension_geometry,
    render_png_proof, render_svg,
};
pub use svg_import::{FlattenedSvgPolyline, FlattenedSvgProjection, flatten_svg_projection};
pub use theme::{ThemeId, ThemeTokens, hex_rgb};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use sculta_core::lint::{
        DiagnosticCode, Rect2D, Severity, contrast_ratio, min_cvd_contrast_ratio,
    };
    use sculta_core::meta::SCHEMA_VERSION;

    use crate::{
        DimensionKind, EdgeRole, NodeKind, Scene2D, SceneEdge, SceneGraphic, SceneLabel, SceneNode,
        SourceProvenance, SourceSpan, StrokeStyle, TextAnchor, ThemeId, ThemeTokens,
        build_sculta_meta, hex_rgb, is_supported_units, lint_scene, lint_scene_with_fonts,
        measure_graphic_ink_bounds, parse_dxf_summary, render_dxf, render_svg, repel_points_rstar,
        validate_layer_name,
    };

    fn make_node(
        id: &str,
        kind: NodeKind,
        label: &str,
        rect: Rect2D,
        parent_id: Option<&str>,
        tokens: ThemeTokens,
    ) -> SceneNode {
        let fill = kind.default_fill(tokens);
        let stroke = kind.default_stroke(tokens);
        let cx = (rect.x0 + rect.x1) * 0.5;
        let cy = (rect.y0 + rect.y1) * 0.5;
        let ports = BTreeMap::from([
            (String::from("north"), [cx, rect.y0]),
            (String::from("south"), [cx, rect.y1]),
            (String::from("east"), [rect.x1, cy]),
            (String::from("west"), [rect.x0, cy]),
            (String::from("center"), [cx, cy]),
        ]);
        SceneNode {
            presentation: Default::default(),
            id: id.to_owned(),
            kind,
            label: label.to_owned(),
            sublabel: None,
            rect,
            parent_id: parent_id.map(str::to_owned),
            z_order: if kind.is_container() { 0 } else { 10 },
            fill,
            stroke,
            text_color: tokens.primary_ink,
            font_size: if kind.is_container() {
                tokens.zone_label_pt
            } else {
                tokens.label_pt
            },
            radius: kind.default_radius(tokens),
            dashed: kind.default_dashed(),
            ports,
            provenance: SourceProvenance {
                span: SourceSpan {
                    line: 1,
                    col: 1,
                    byte_start: 0,
                    byte_end: 10,
                },
                instance_path: Some(id.to_owned()),
                statement: None,
            },
        }
    }

    fn clean_sample_scene(theme: ThemeId) -> Scene2D {
        let tokens = ThemeTokens::for_theme(theme);
        let zone = make_node(
            "zone_core",
            NodeKind::Zone,
            "Core Services",
            Rect2D::new(30.0, 30.0, 470.0, 210.0),
            None,
            tokens,
        );
        let mut api = make_node(
            "api",
            NodeKind::Node,
            "API Gateway",
            Rect2D::new(60.0, 90.0, 200.0, 160.0),
            Some("zone_core"),
            tokens,
        );
        api.sublabel = Some(String::from("HTTPS :443"));
        let db = make_node(
            "db",
            NodeKind::Box,
            "Primary DB",
            Rect2D::new(300.0, 90.0, 440.0, 160.0),
            Some("zone_core"),
            tokens,
        );
        let edge = SceneEdge {
            id: String::from("e_api_db"),
            source_id: String::from("api"),
            source_port: String::from("east"),
            target_id: String::from("db"),
            target_port: String::from("west"),
            points: vec![[200.0, 125.0], [300.0, 125.0]],
            label: Some(String::from("SQL")),
            label_rect: Some(Rect2D::new(228.0, 114.0, 272.0, 136.0)),
            role: EdgeRole::Flow,
            style: StrokeStyle::Solid,
            bidirectional: false,
            stroke: tokens.edge_stroke,
            provenance: SourceProvenance::default(),
        };
        let label = SceneLabel {
            id: String::from("lbl_e_api_db"),
            owner_id: String::from("e_api_db"),
            text: String::from("SQL"),
            rect: Rect2D::new(228.0, 114.0, 272.0, 136.0),
            color: tokens.primary_ink,
            bg_color: tokens.zone_fill,
            font_size: tokens.edge_label_pt,
            provenance: SourceProvenance::default(),
        };

        Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 500.0,
            height: 240.0,
            canvas_pad: tokens.canvas_pad,
            theme,
            title: Some(String::from("Sample <Arch> & Flow")),
            nodes: vec![zone, api, db],
            edges: vec![edge],
            labels: vec![label],
            graphics: Vec::new(),
        }
    }

    #[test]
    fn all_themes_pass_wcag_and_cvd_floors() {
        assert_eq!(ThemeId::default(), ThemeId::CleanLight);
        assert_eq!(
            ThemeId::parse_name("clean-light"),
            Some(ThemeId::CleanLight)
        );
        assert_eq!(ThemeId::parse_name("CLEAN-DARK"), Some(ThemeId::CleanDark));
        assert_eq!(ThemeId::parse_name("blueprint"), Some(ThemeId::Blueprint));
        assert_eq!(ThemeId::parse_name("unknown"), None);
        assert_eq!(hex_rgb([15, 23, 42]), "#0f172a");

        for theme in [ThemeId::CleanLight, ThemeId::CleanDark, ThemeId::Blueprint] {
            let t = ThemeTokens::for_theme(theme);
            let name = theme.as_str();
            assert!(
                contrast_ratio(t.primary_ink, t.background) >= 4.5,
                "{name}: primary_ink/background"
            );
            assert!(
                contrast_ratio(t.primary_ink, t.surface) >= 4.5,
                "{name}: primary_ink/surface"
            );
            assert!(
                contrast_ratio(t.primary_ink, t.callout_fill) >= 4.5,
                "{name}: primary_ink/callout_fill"
            );
            assert!(
                contrast_ratio(t.muted_ink, t.surface) >= 4.5,
                "{name}: muted_ink/surface"
            );
            assert!(
                contrast_ratio(t.primary_ink, t.zone_fill) >= 4.5,
                "{name}: primary_ink/zone_fill"
            );
            assert!(
                min_cvd_contrast_ratio(t.primary_ink, t.surface) >= 3.0,
                "{name}: min_cvd primary_ink/surface"
            );
        }
    }

    #[test]
    fn is_ancestor_handles_nesting_and_cycles() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let mut a = make_node(
            "a",
            NodeKind::Zone,
            "A",
            Rect2D::new(0.0, 0.0, 100.0, 100.0),
            None,
            tokens,
        );
        let b = make_node(
            "b",
            NodeKind::Zone,
            "B",
            Rect2D::new(10.0, 10.0, 90.0, 90.0),
            Some("a"),
            tokens,
        );
        let c = make_node(
            "c",
            NodeKind::Node,
            "C",
            Rect2D::new(20.0, 20.0, 80.0, 80.0),
            Some("b"),
            tokens,
        );

        let scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 200.0,
            height: 200.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![a.clone(), b.clone(), c.clone()],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        assert!(scene.is_ancestor("a", "b"));
        assert!(scene.is_ancestor("a", "c"));
        assert!(!scene.is_ancestor("c", "a"));
        assert!(!scene.is_ancestor("a", "a"));

        // Introduce cycle a -> c -> b -> a and verify termination.
        a.parent_id = Some(String::from("c"));
        let cyclic = Scene2D {
            nodes: vec![a, b, c],
            ..scene
        };
        assert!(cyclic.is_ancestor("a", "b"));
        assert!(!cyclic.is_ancestor("nonexistent", "b"));
    }

    #[test]
    fn lint_scene_clean_when_valid_across_themes() {
        for theme in [ThemeId::CleanLight, ThemeId::CleanDark, ThemeId::Blueprint] {
            let scene = clean_sample_scene(theme);
            let diags = lint_scene(&scene);
            assert!(
                diags.is_empty(),
                "expected clean lint for {theme:?}, got {diags:?}"
            );
        }
    }

    #[test]
    fn lint_scene_catches_collision_clipping_contrast_legibility_near_gap_and_cvd() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let n1 = make_node(
            "n1",
            NodeKind::Node,
            "One",
            Rect2D::new(10.0, 10.0, 110.0, 60.0),
            None,
            tokens,
        );
        // Overlaps n1.
        let n2 = make_node(
            "n2",
            NodeKind::Node,
            "Two",
            Rect2D::new(90.0, 30.0, 190.0, 80.0),
            None,
            tokens,
        );
        // Near-gap (3.0 units east of n2) and clipped past right edge (240.0).
        let mut n3 = make_node(
            "n3",
            NodeKind::Box,
            "Three",
            Rect2D::new(193.0, 30.0, 260.0, 80.0),
            None,
            tokens,
        );
        // Low contrast + CVD warning + small font legibility warning.
        n3.text_color = [220, 38, 38];
        n3.fill = [22, 163, 74];
        n3.font_size = 7.5;

        let foreign_label = SceneLabel {
            id: String::from("lbl_foreign"),
            owner_id: String::from("some_edge"),
            text: String::from("Overlap"),
            rect: Rect2D::new(20.0, 20.0, 70.0, 40.0),
            color: tokens.primary_ink,
            bg_color: tokens.surface,
            font_size: 10.0,
            provenance: SourceProvenance::default(),
        };
        let label_dup = SceneLabel {
            id: String::from("lbl_dup"),
            owner_id: String::from("other_edge"),
            text: String::from("Dup"),
            rect: Rect2D::new(30.0, 22.0, 80.0, 42.0),
            color: tokens.primary_ink,
            bg_color: tokens.surface,
            font_size: 10.0,
            provenance: SourceProvenance::default(),
        };

        let scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 240.0,
            height: 200.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![n1, n2, n3],
            edges: Vec::new(),
            labels: vec![foreign_label, label_dup],
            graphics: Vec::new(),
        };

        let diags = lint_scene(&scene);
        assert!(diags.iter().any(|d| d.code == DiagnosticCode::Collision
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("n1 <-> n2")));
        assert!(diags.iter().any(|d| d.code == DiagnosticCode::Collision
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("lbl_dup <-> lbl_foreign")));
        assert!(diags.iter().any(|d| d.code == DiagnosticCode::Collision
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("lbl_foreign <-> n1")));
        assert!(diags.iter().any(|d| d.code == DiagnosticCode::Clipping
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("n3")));
        assert!(diags.iter().any(|d| d.code == DiagnosticCode::Contrast
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("n3")));
        assert!(
            diags
                .iter()
                .any(|d| d.code == DiagnosticCode::PerceptualEncoding
                    && d.severity == Severity::Warning
                    && d.target.as_deref() == Some("n3"))
        );
        assert!(diags.iter().any(|d| d.code == DiagnosticCode::Legibility
            && d.severity == Severity::Warning
            && d.target.as_deref() == Some("n3")));
        assert!(diags.iter().any(|d| d.code == DiagnosticCode::NearGap
            && d.severity == Severity::Warning
            && d.target.as_deref() == Some("n2 <-> n3")));
    }

    #[test]
    fn repel_points_separates_coincident_points_deterministically() {
        let pts = [[10.0, 10.0], [10.0, 10.0], [10.0, 10.0], [12.0, 10.0]];
        let out_a = repel_points_rstar(&pts, 20.0, 80);
        let out_b = repel_points_rstar(&pts, 20.0, 80);
        assert_eq!(out_a, out_b);
        for i in 0..out_a.len() {
            for j in (i + 1)..out_a.len() {
                let d = (out_a[j][0] - out_a[i][0]).hypot(out_a[j][1] - out_a[i][1]);
                assert!(d >= 19.5, "pair ({i}, {j}) distance {d} < 19.5");
            }
        }
    }

    #[test]
    fn render_svg_escapes_xml_and_emits_layers_and_blueprint_grid() {
        let light = clean_sample_scene(ThemeId::CleanLight);
        let svg_light = render_svg(&light);
        assert!(svg_light.contains("xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg_light.contains("<title>Sample &lt;Arch&gt; &amp; Flow</title>"));
        assert!(svg_light.contains("data-sculta-id=\"e_api_db\""));
        assert!(svg_light.contains("data-source=\"api\""));
        assert!(svg_light.contains("data-target=\"db\""));
        assert!(svg_light.contains("font-family=\"IBM Plex Sans, sans-serif\""));
        assert!(!svg_light.contains("sculta-blueprint-grid"));

        let bp = clean_sample_scene(ThemeId::Blueprint);
        let svg_bp = render_svg(&bp);
        assert!(svg_bp.contains("sculta-blueprint-grid"));
        assert!(svg_bp.contains("id=\"sculta-bp-grid\""));
        assert!(svg_bp.contains("patternUnits=\"userSpaceOnUse\""));
        assert!(!svg_bp.contains("opacity=\"0.14\""));
        assert!(svg_bp.contains("stroke=\"#1d446b\""));
    }

    #[test]
    fn font_registry_rejects_empty_and_corrupt_slices() {
        let empty = crate::FontRegistry::default();
        assert!(matches!(
            crate::TextMeasurer::new(&empty),
            Err(crate::FontError::NoUsableFonts(_))
        ));

        let corrupt = crate::FontRegistry::from_slices([b"not-a-valid-font-file".as_slice()]);
        assert!(matches!(
            crate::TextMeasurer::new(&corrupt),
            Err(crate::FontError::NoUsableFonts(_))
        ));

        let scene_with_text = clean_sample_scene(ThemeId::CleanLight);
        assert!(matches!(
            crate::render_png_proof(&scene_with_text, &empty, 256),
            Err(crate::RenderError::NoUsableFonts(_))
        ));
        assert!(matches!(
            crate::render_png_proof(&scene_with_text, &corrupt, 256),
            Err(crate::RenderError::NoUsableFonts(_))
        ));

        let textless_scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 120.0,
            height: 80.0,
            canvas_pad: 8.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let (png, w, h) = crate::render_png_proof(&textless_scene, &empty, 120)
            .expect("textless scene renders without fonts");
        assert_eq!(w, 120);
        assert_eq!(h, 80);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn render_svg_emits_zone_sublabel_units_and_sanitizes_xml_controls() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let mut zone = make_node(
            "z1",
            NodeKind::Zone,
            "Data\nPlane",
            Rect2D::new(10.0, 10.0, 190.0, 110.0),
            None,
            tokens,
        );
        zone.sublabel = Some(String::from("vpc-01\u{7}\u{0}\u{1B}\u{FFFE}\u{FFFF}"));

        let scene_pt = Scene2D {
            units: String::from("pt"),
            unit_scale: 1.0,
            world_origin: None,
            width: 72.0,
            height: 36.0,
            canvas_pad: 4.0,
            theme: ThemeId::CleanLight,
            title: Some(String::from("Bell\u{7}Title")),
            nodes: vec![zone],
            edges: vec![
                SceneEdge {
                    id: String::from("e_short"),
                    source_id: String::from("a"),
                    source_port: String::from("east"),
                    target_id: String::from("b"),
                    target_port: String::from("west"),
                    points: vec![[10.0, 10.0]],
                    label: None,
                    label_rect: None,
                    role: EdgeRole::Flow,
                    style: StrokeStyle::Solid,
                    bidirectional: false,
                    stroke: tokens.edge_stroke,
                    provenance: SourceProvenance::default(),
                },
                SceneEdge {
                    id: String::from("e_nan"),
                    source_id: String::from("a"),
                    source_port: String::from("east"),
                    target_id: String::from("b"),
                    target_port: String::from("west"),
                    points: vec![[10.0, 10.0], [f64::NAN, 20.0]],
                    label: None,
                    label_rect: None,
                    role: EdgeRole::Flow,
                    style: StrokeStyle::Solid,
                    bidirectional: false,
                    stroke: tokens.edge_stroke,
                    provenance: SourceProvenance::default(),
                },
            ],
            labels: Vec::new(),
            graphics: Vec::new(),
        };

        let svg_pt = render_svg(&scene_pt);
        assert!(svg_pt.contains("width=\"72pt\" height=\"36pt\" viewBox=\"0 0 72 36\""));
        assert!(svg_pt.contains("vpc-01"));
        assert!(svg_pt.contains("font-weight=\"600\""));
        assert!(svg_pt.contains("font-weight=\"400\""));
        assert!(svg_pt.contains("<tspan"));
        assert!(!svg_pt.contains('\u{7}'));
        assert!(!svg_pt.contains('\u{0}'));
        assert!(!svg_pt.contains('\u{1B}'));
        assert!(!svg_pt.contains('\u{FFFE}'));
        assert!(!svg_pt.contains('\u{FFFF}'));
        assert!(!svg_pt.contains("e_short"));
        assert!(!svg_pt.contains("e_nan"));

        // Verify usvg parses the sanitized SVG and resolves 72pt == 96px.
        let opt = usvg::Options::default();
        let tree_pt = usvg::Tree::from_str(&svg_pt, &opt).expect("sanitized pt SVG parses");
        assert!((tree_pt.size().width() - 96.0).abs() < 0.01);

        let scene_px = Scene2D {
            units: String::from("px"),
            width: 96.0,
            height: 48.0,
            ..scene_pt
        };
        let svg_px = render_svg(&scene_px);
        assert!(svg_px.contains("width=\"96px\" height=\"48px\" viewBox=\"0 0 96 48\""));
        let tree_px = usvg::Tree::from_str(&svg_px, &opt).expect("sanitized px SVG parses");
        assert!((tree_px.size().width() - 96.0).abs() < 0.01);
        assert!((tree_pt.size().width() - tree_px.size().width()).abs() < 0.01);
    }

    #[test]
    fn lint_wcag_large_text_respects_px_vs_pt_units_and_sublabel_contrast() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let label_px = SceneLabel {
            id: String::from("l_gray"),
            owner_id: String::from("e1"),
            text: String::from("18 unit text"),
            rect: Rect2D::new(10.0, 10.0, 120.0, 40.0),
            color: [136, 136, 136], // #888888 on #ffffff = 3.54:1
            bg_color: [255, 255, 255],
            font_size: 18.0,
            provenance: SourceProvenance::default(),
        };

        let scene_px = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 200.0,
            height: 100.0,
            canvas_pad: 8.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: vec![label_px.clone()],
            graphics: Vec::new(),
        };
        let diags_px = lint_scene(&scene_px);
        assert!(
            diags_px.iter().any(|d| d.code == DiagnosticCode::Contrast
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("l_gray")),
            "18px regular text (#888888 on white) must fail 4.5:1 AA: {diags_px:?}"
        );

        let scene_pt = Scene2D {
            units: String::from("pt"),
            labels: vec![label_px],
            ..scene_px
        };
        let diags_pt = lint_scene(&scene_pt);
        assert!(
            !diags_pt
                .iter()
                .any(|d| d.code == DiagnosticCode::Contrast && d.severity == Severity::Error),
            "18pt regular text (#888888 on white) should pass 3.0:1 AA large: {diags_pt:?}"
        );

        // Node sublabel contrast check uses ThemeTokens::muted_ink on node.fill.
        let mut dark_node = make_node(
            "n_sub",
            NodeKind::Node,
            "Host",
            Rect2D::new(10.0, 10.0, 120.0, 60.0),
            None,
            tokens,
        );
        dark_node.fill = [71, 85, 105]; // matches CleanLight muted_ink -> 1.0:1 sublabel contrast
        dark_node.text_color = [255, 255, 255]; // primary label passes
        dark_node.sublabel = Some(String::from("low contrast"));
        let sub_scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 200.0,
            height: 100.0,
            canvas_pad: 8.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![dark_node],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let sub_diags = lint_scene(&sub_scene);
        assert!(sub_diags.iter().any(|d| d.code == DiagnosticCode::Contrast
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("n_sub.sublabel")));
    }

    #[test]
    fn lint_catches_out_of_bounds_edges_and_non_finite_geometry() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let edge_oob = SceneEdge {
            id: String::from("e_wrap"),
            source_id: String::from("a"),
            source_port: String::from("east"),
            target_id: String::from("b"),
            target_port: String::from("west"),
            points: vec![
                [200.0, 100.0],
                [218.0, 124.0],
                [82.0, 124.0],
                [100.0, 100.0],
            ],
            label: None,
            label_rect: None,
            role: EdgeRole::Flow,
            style: StrokeStyle::Solid,
            bidirectional: false,
            stroke: tokens.edge_stroke,
            provenance: SourceProvenance {
                span: SourceSpan {
                    line: 17,
                    col: 1,
                    byte_start: 0,
                    byte_end: 10,
                },
                instance_path: None,
                statement: None,
            },
        };
        let scene_oob = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 300.0,
            height: 120.0,
            canvas_pad: 0.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: vec![edge_oob],
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let diags_oob = lint_scene(&scene_oob);
        assert!(diags_oob.iter().any(|d| d.code == DiagnosticCode::Clipping
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("e_wrap")
            && d.location.as_ref().and_then(|l| l.line) == Some(17)));

        // Non-finite node rect & infinite blueprint canvas do not panic or hang.
        let nan_node = make_node(
            "n_nan",
            NodeKind::Node,
            "Bad",
            Rect2D::new(f64::NAN, 0.0, f64::NAN, 10.0),
            None,
            tokens,
        );
        let inf_scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: f64::INFINITY,
            height: 200.0,
            canvas_pad: 10.0,
            theme: ThemeId::Blueprint,
            title: None,
            nodes: vec![nan_node],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let inf_diags = lint_scene(&inf_scene);
        assert!(
            inf_diags.iter().any(
                |d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("canvas")
            )
        );
        assert!(
            inf_diags
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("n_nan"))
        );
        let inf_svg = render_svg(&inf_scene);
        assert!(inf_svg.contains("id=\"sculta-bp-grid\""));
        assert!(inf_svg.contains("width=\"0px\""));
        assert!(matches!(
            crate::render_png_proof(&inf_scene, &crate::FontRegistry::default(), 256),
            Err(crate::RenderError::InvalidScene(_))
        ));
    }

    #[test]
    fn lint_exempts_zone_body_from_label_collision_but_flags_solid_nodes() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let zone_a = make_node(
            "zone_a",
            NodeKind::Zone,
            "Zone A",
            Rect2D::new(20.0, 20.0, 180.0, 160.0),
            None,
            tokens,
        );
        let a = make_node(
            "a",
            NodeKind::Node,
            "A",
            Rect2D::new(40.0, 70.0, 120.0, 120.0),
            Some("zone_a"),
            tokens,
        );
        let b = make_node(
            "b",
            NodeKind::Box,
            "B",
            Rect2D::new(240.0, 70.0, 320.0, 120.0),
            None,
            tokens,
        );
        let edge = SceneEdge {
            id: String::from("e_cross"),
            source_id: String::from("a"),
            source_port: String::from("east"),
            target_id: String::from("b"),
            target_port: String::from("west"),
            points: vec![[120.0, 95.0], [240.0, 95.0]],
            label: Some(String::from("cross")),
            label_rect: Some(Rect2D::new(130.0, 84.0, 175.0, 106.0)),
            role: EdgeRole::Flow,
            style: StrokeStyle::Solid,
            bidirectional: false,
            stroke: tokens.edge_stroke,
            provenance: SourceProvenance::default(),
        };
        let label_in_zone = SceneLabel {
            id: String::from("lbl_cross"),
            owner_id: String::from("e_cross"),
            text: String::from("cross"),
            rect: Rect2D::new(130.0, 84.0, 175.0, 106.0),
            color: tokens.primary_ink,
            bg_color: tokens.zone_fill,
            font_size: 10.0,
            provenance: SourceProvenance::default(),
        };
        let label_on_solid = SceneLabel {
            id: String::from("lbl_bad"),
            owner_id: String::from("e_cross"),
            text: String::from("bad"),
            rect: Rect2D::new(250.0, 80.0, 300.0, 102.0),
            color: tokens.primary_ink,
            bg_color: tokens.surface,
            font_size: 10.0,
            provenance: SourceProvenance::default(),
        };

        let scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 360.0,
            height: 200.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![zone_a, a, b],
            edges: vec![edge],
            labels: vec![label_in_zone, label_on_solid],
            graphics: Vec::new(),
        };
        let diags = lint_scene(&scene);
        assert!(
            !diags.iter().any(|d| d.code == DiagnosticCode::Collision
                && d.target.as_deref() == Some("lbl_cross <-> zone_a")),
            "cross-boundary edge label over zone body must not collide: {diags:?}"
        );
        assert!(
            diags.iter().any(|d| d.code == DiagnosticCode::Collision
                && d.target.as_deref() == Some("lbl_bad <-> b")),
            "label overlapping solid box must still collide: {diags:?}"
        );
    }

    #[test]
    fn build_sculta_meta_populates_anchors_tokens_and_safe_zone() {
        let scene = clean_sample_scene(ThemeId::CleanLight);
        let meta = build_sculta_meta(
            &scene,
            "0.1.0",
            "abc123",
            "arch.svg",
            "svg",
            Some([1000, 480]),
        )
        .expect("valid scene emits ScultaMeta");
        meta.validate().expect("valid ScultaMeta");
        assert_eq!(meta.schema_version, SCHEMA_VERSION);
        assert_eq!(meta.producer.tool, "sculta-2d");
        assert_eq!(meta.semantic_anchors.len(), 3);
        assert!(meta.semantic_anchors["api"].ports.contains_key("east"));
        assert_eq!(meta.palette_tokens.len(), 6);
        assert_eq!(meta.safe_zones[0].name, "canvas_inner");
        assert_eq!(
            meta.bounds.as_ref().and_then(|b| b.intrinsic_px),
            Some([1000, 480])
        );
    }

    #[cfg(feature = "bundled-fonts")]
    #[test]
    fn text_measurer_is_deterministic_and_handles_empty_and_wrap() {
        let registry = crate::FontRegistry::bundled();
        assert_eq!(registry.slices().len(), 5);

        let mut measurer = crate::TextMeasurer::new(&registry).expect("bundled fonts load");
        let empty = measurer.measure_text("", 12.0, false, false, None);
        assert_eq!(empty.width, 0.0);
        assert_eq!(empty.height, 0.0);
        assert_eq!(empty.line_count, 0);

        let single = measurer.measure_text("API Gateway", 12.0, true, false, None);
        let repeat = measurer.measure_text("API Gateway", 12.0, true, false, None);
        assert_eq!(single, repeat);
        assert_eq!(single.line_count, 1);
        assert!(single.width > 30.0);
        assert!((single.height - 12.0 * 1.3).abs() < 1e-3);

        let wrapped = measurer.measure_text(
            "Long descriptive node label that wraps across lines",
            12.0,
            false,
            false,
            Some(90.0),
        );
        assert!(wrapped.line_count >= 2);
        assert!(wrapped.width <= 95.0);

        let mono = measurer.measure_text("0xDEAD", 10.5, false, true, None);
        assert!(mono.width > 15.0);

        let explicit = measurer.layout_text("0123456789\n0123456789", 18.0, 600, false, None);
        assert_eq!(explicit.lines, vec!["0123456789", "0123456789"]);
        assert!((explicit.line_height - 18.0 * 1.3).abs() < 1e-3);
        assert!((explicit.height - 36.0 * 1.3).abs() < 1e-3);
    }

    #[cfg(feature = "bundled-fonts")]
    #[test]
    fn render_png_proof_distinguishes_multiline_label_from_single_line() {
        let registry = crate::FontRegistry::bundled();
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let multi_node = make_node(
            "n_txt",
            NodeKind::Node,
            "0123456789\n0123456789",
            Rect2D::new(20.0, 20.0, 280.0, 120.0),
            None,
            tokens,
        );
        let single_node = make_node(
            "n_txt",
            NodeKind::Node,
            "0123456789 0123456789",
            Rect2D::new(20.0, 20.0, 280.0, 120.0),
            None,
            tokens,
        );
        let multi_scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 300.0,
            height: 140.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![multi_node],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let single_scene = Scene2D {
            nodes: vec![single_node],
            ..multi_scene.clone()
        };

        let multi_svg = render_svg(&multi_scene);
        assert!(multi_svg.contains("<tspan"));
        assert!(multi_svg.contains("dy=\"15.6\""));

        let (png_multi, _, _) =
            crate::render_png_proof(&multi_scene, &registry, 300).expect("render multiline PNG");
        let (png_single, _, _) =
            crate::render_png_proof(&single_scene, &registry, 300).expect("render singleline PNG");
        assert_ne!(
            png_multi, png_single,
            "multiline label PNG must differ from single-line space-separated label PNG"
        );
    }

    #[cfg(feature = "bundled-fonts")]
    #[test]
    fn render_png_proof_produces_valid_png_with_bundled_fonts() {
        let registry = crate::FontRegistry::bundled();
        let scene = clean_sample_scene(ThemeId::Blueprint);
        let (png, w, h) =
            crate::render_png_proof(&scene, &registry, 500).expect("render PNG proof succeeds");
        assert_eq!(w, 500);
        assert_eq!(h, 240);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let decoded = sculta_core::proof::decode_png(&png).expect("decode emitted PNG");
        assert_eq!(decoded.width, 500);
        assert_eq!(decoded.height, 240);
    }

    #[test]
    fn mono_only_registry_renders_visible_text_and_rejects_corrupt_or_truncated_plex() {
        let mono_bytes = include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf").as_slice();
        let plex_bytes = include_bytes!("../assets/fonts/IBMPlexSans-Regular.otf").as_slice();
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);

        let text_scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 300.0,
            height: 140.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![{
                let mut n = make_node(
                    "n_t",
                    NodeKind::Node,
                    "Test",
                    Rect2D::new(20.0, 20.0, 280.0, 120.0),
                    None,
                    tokens,
                );
                n.font_size = 18.0;
                n
            }],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let control_scene = Scene2D {
            nodes: vec![{
                let mut n = text_scene.nodes[0].clone();
                n.label = String::new();
                n
            }],
            ..text_scene.clone()
        };

        // 1. JetBrains-Mono-only registry renders visible text distinct from the textless control.
        let mono_only = crate::FontRegistry::from_slices([mono_bytes]);
        let mut measurer =
            crate::TextMeasurer::new(&mono_only).expect("mono-only registry is usable");
        assert!(
            measurer
                .measure_text("Test", 18.0, false, false, None)
                .width
                > 10.0
        );

        let (png_mono, _, _) =
            crate::render_png_proof(&text_scene, &mono_only, 300).expect("mono-only PNG succeeds");
        let (png_ctrl, _, _) =
            crate::render_png_proof(&control_scene, &mono_only, 300).expect("control PNG succeeds");
        assert_ne!(
            png_mono, png_ctrl,
            "mono-only proof must visibly render text instead of matching textless control"
        );

        // 2. Corrupted CFF table tag is rejected by both TextMeasurer and render_png_proof.
        let mut corrupt_cff = plex_bytes.to_vec();
        let cff_pos = corrupt_cff
            .windows(4)
            .position(|w| w == b"CFF ")
            .expect("IBMPlexSans contains CFF table tag");
        corrupt_cff[cff_pos] = b'X';
        let corrupt_reg = crate::FontRegistry::from_slices([corrupt_cff.as_slice()]);
        assert!(matches!(
            crate::TextMeasurer::new(&corrupt_reg),
            Err(crate::FontError::NoUsableFonts(_))
        ));
        assert!(matches!(
            crate::render_png_proof(&text_scene, &corrupt_reg, 300),
            Err(crate::RenderError::NoUsableFonts(_))
        ));

        // 3. Truncated IBMPlexSans-Regular.otf across 5%..=99% (including missing trailing hmtx)
        // is rejected by both paths.
        for pct in [5usize, 15, 50, 75, 99] {
            let trunc_len = (plex_bytes.len() * pct) / 100;
            let trunc_reg = crate::FontRegistry::from_slices([&plex_bytes[..trunc_len]]);
            assert!(
                matches!(
                    crate::TextMeasurer::new(&trunc_reg),
                    Err(crate::FontError::NoUsableFonts(_))
                ),
                "expected NoUsableFonts for {pct}% truncated Plex in TextMeasurer"
            );
            assert!(
                matches!(
                    crate::render_png_proof(&text_scene, &trunc_reg, 300),
                    Err(crate::RenderError::NoUsableFonts(_))
                ),
                "expected NoUsableFonts for {pct}% truncated Plex in render_png_proof"
            );
        }

        // 4. Mixed [corrupt, valid_jetbrains_mono] skips the corrupt slice and succeeds.
        let mixed_reg = crate::FontRegistry::from_slices([corrupt_cff.as_slice(), mono_bytes]);
        assert!(crate::TextMeasurer::new(&mixed_reg).is_ok());
        let (png_mixed, _, _) =
            crate::render_png_proof(&text_scene, &mixed_reg, 300).expect("mixed PNG succeeds");
        assert_ne!(png_mixed, png_ctrl);
    }

    #[test]
    fn lint_and_meta_reject_invalid_font_size_rects_ports_and_units() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);

        // Invalid font sizes on nodes and labels emit Error; 8.0px emits Warning only.
        for bad_size in [f64::NAN, f64::INFINITY, 0.0, -5.0] {
            let mut node = make_node(
                "n_fs",
                NodeKind::Node,
                "Text",
                Rect2D::new(20.0, 20.0, 140.0, 80.0),
                None,
                tokens,
            );
            node.font_size = bad_size;
            let lbl = SceneLabel {
                id: String::from("l_fs"),
                owner_id: String::from("e1"),
                text: String::from("Lbl"),
                rect: Rect2D::new(160.0, 20.0, 240.0, 60.0),
                color: tokens.primary_ink,
                bg_color: tokens.surface,
                font_size: bad_size,
                provenance: SourceProvenance::default(),
            };
            let scene = Scene2D {
                units: String::from("px"),
                unit_scale: 1.0,
                world_origin: None,
                width: 300.0,
                height: 120.0,
                canvas_pad: 10.0,
                theme: ThemeId::CleanLight,
                title: None,
                nodes: vec![node],
                edges: Vec::new(),
                labels: vec![lbl],
                graphics: Vec::new(),
            };
            let diags = lint_scene(&scene);
            assert!(
                diags.iter().any(|d| d.code == DiagnosticCode::Legibility
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("n_fs")),
                "node font_size={bad_size} must emit Legibility Error: {diags:?}"
            );
            assert!(
                diags.iter().any(|d| d.code == DiagnosticCode::Legibility
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("l_fs")),
                "label font_size={bad_size} must emit Legibility Error: {diags:?}"
            );
        }

        let mut small_node = make_node(
            "n_small",
            NodeKind::Node,
            "Tiny",
            Rect2D::new(20.0, 20.0, 140.0, 80.0),
            None,
            tokens,
        );
        small_node.font_size = 8.0;
        let small_scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 300.0,
            height: 120.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![small_node],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let small_diags = lint_scene(&small_scene);
        assert!(
            small_diags
                .iter()
                .any(|d| d.code == DiagnosticCode::Legibility
                    && d.severity == Severity::Warning
                    && d.target.as_deref() == Some("n_small"))
        );
        assert!(
            !small_diags
                .iter()
                .any(|d| d.code == DiagnosticCode::Legibility && d.severity == Severity::Error)
        );

        // Inverted rect (struct literal bypassing Rect2D::new normalization), NaN port coord, and unsupported units ("cm").
        let inverted = make_node(
            "n_inv",
            NodeKind::Node,
            "Inv",
            Rect2D {
                x0: 290.0,
                y0: 20.0,
                x1: 280.0,
                y1: 80.0,
            },
            None,
            tokens,
        );
        let inv_scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 320.0,
            height: 120.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![inverted],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        assert!(
            lint_scene(&inv_scene)
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("n_inv"))
        );
        assert!(matches!(
            build_sculta_meta(&inv_scene, "0.1.0", "sha", "a.svg", "svg", None),
            Err(crate::RenderError::InvalidScene(_))
        ));

        let mut nan_port = make_node(
            "n_port",
            NodeKind::Node,
            "Port",
            Rect2D::new(20.0, 20.0, 140.0, 80.0),
            None,
            tokens,
        );
        nan_port
            .ports
            .insert(String::from("east"), [f64::NAN, 50.0]);
        let port_scene = Scene2D {
            nodes: vec![nan_port],
            ..inv_scene.clone()
        };
        assert!(
            lint_scene(&port_scene)
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("n_port.east"))
        );
        assert!(matches!(
            build_sculta_meta(&port_scene, "0.1.0", "sha", "a.svg", "svg", None),
            Err(crate::RenderError::InvalidScene(_))
        ));

        let bad_units_scene = Scene2D {
            units: String::from("cm"),
            nodes: Vec::new(),
            ..inv_scene
        };
        assert!(
            lint_scene(&bad_units_scene)
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("canvas"))
        );
        assert!(matches!(
            build_sculta_meta(&bad_units_scene, "0.1.0", "sha", "a.svg", "svg", None),
            Err(crate::RenderError::InvalidScene(_))
        ));
        assert!(matches!(
            crate::render_png_proof(&bad_units_scene, &crate::FontRegistry::default(), 256),
            Err(crate::RenderError::InvalidScene(_))
        ));
    }

    #[test]
    fn lint_enforces_hard_canvas_pad_safe_zone_for_nodes_and_edges() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let n_margin = make_node(
            "n_left",
            NodeKind::Node,
            "L",
            Rect2D::new(2.0, 30.0, 80.0, 70.0),
            None,
            tokens,
        );
        let e_pad = SceneEdge {
            id: String::from("e_wrap_pad"),
            source_id: String::from("a"),
            source_port: String::from("east"),
            target_id: String::from("b"),
            target_port: String::from("west"),
            points: vec![
                [200.0, 100.0],
                [218.0, 124.0],
                [82.0, 124.0],
                [100.0, 100.0],
            ],
            label: None,
            label_rect: None,
            role: EdgeRole::Flow,
            style: StrokeStyle::Solid,
            bidirectional: false,
            stroke: tokens.edge_stroke,
            provenance: SourceProvenance::default(),
        };
        let tight = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 300.0,
            height: 130.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![n_margin],
            edges: vec![e_pad.clone()],
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let diags_tight = lint_scene(&tight);
        assert!(
            diags_tight
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("n_left")),
            "node at x=2 with pad=10 must clip: {diags_tight:?}"
        );
        assert!(
            diags_tight
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("e_wrap_pad")),
            "edge at y=124 on 300x130 with pad=10 must clip: {diags_tight:?}"
        );

        let roomier = Scene2D {
            width: 300.0,
            height: 140.0,
            canvas_pad: 10.0,
            nodes: Vec::new(),
            edges: vec![e_pad],
            ..tight
        };
        let diags_roomier = lint_scene(&roomier);
        assert!(
            diags_roomier.is_empty(),
            "edge at y=124 on 300x140 with pad=10 must be clean: {diags_roomier:?}"
        );
    }

    #[test]
    fn lint_checks_container_header_collisions_while_keeping_body_exempt() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        for kind in [NodeKind::Zone, NodeKind::Group] {
            let mut container = make_node(
                "ctr",
                kind,
                "Test",
                Rect2D::new(20.0, 20.0, 250.0, 165.0),
                None,
                tokens,
            );
            container.font_size = 18.0;
            let child = make_node(
                "child",
                NodeKind::Node,
                "C",
                Rect2D::new(50.0, 80.0, 140.0, 130.0),
                Some("ctr"),
                tokens,
            );
            let lbl_hdr = SceneLabel {
                id: String::from("lbl_hdr"),
                owner_id: String::from("e_foreign"),
                text: String::from("Over"),
                rect: Rect2D::new(30.0, 25.0, 92.0, 52.0),
                color: tokens.primary_ink,
                bg_color: tokens.surface,
                font_size: 10.0,
                provenance: SourceProvenance::default(),
            };
            let lbl_body = SceneLabel {
                id: String::from("lbl_body"),
                owner_id: String::from("e_cross"),
                text: String::from("Body"),
                rect: Rect2D::new(168.0, 95.0, 230.0, 115.0),
                color: tokens.primary_ink,
                bg_color: tokens.zone_fill,
                font_size: 10.0,
                provenance: SourceProvenance::default(),
            };
            let lbl_child = SceneLabel {
                id: String::from("lbl_child"),
                owner_id: String::from("e_other"),
                text: String::from("Hit"),
                rect: Rect2D::new(70.0, 95.0, 132.0, 115.0),
                color: tokens.primary_ink,
                bg_color: tokens.surface,
                font_size: 10.0,
                provenance: SourceProvenance::default(),
            };
            let scene = Scene2D {
                units: String::from("px"),
                unit_scale: 1.0,
                world_origin: None,
                width: 280.0,
                height: 195.0,
                canvas_pad: 10.0,
                theme: ThemeId::CleanLight,
                title: None,
                nodes: vec![container, child],
                edges: Vec::new(),
                labels: vec![lbl_hdr, lbl_body, lbl_child],
                graphics: Vec::new(),
            };
            let diags = lint_scene(&scene);
            assert!(
                diags.iter().any(|d| d.code == DiagnosticCode::Collision
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("lbl_hdr <-> ctr.header")),
                "{kind:?} header collision must be flagged: {diags:?}"
            );
            assert!(
                !diags.iter().any(|d| d.code == DiagnosticCode::Collision
                    && d.target
                        .as_deref()
                        .is_some_and(|t| t.starts_with("lbl_body <->"))),
                "{kind:?} body label must remain clean: {diags:?}"
            );
            assert!(
                diags.iter().any(|d| d.code == DiagnosticCode::Collision
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some("lbl_child <-> child")),
                "{kind:?} solid child collision must be flagged: {diags:?}"
            );
        }
    }

    #[test]
    fn lone_cr_and_mixed_endings_match_cosmic_text_line_iter() {
        let mono_bytes = include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf").as_slice();
        let reg = crate::FontRegistry::from_slices([mono_bytes]);
        let mut measurer = crate::TextMeasurer::new(&reg).expect("mono registry loads");
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);

        for (sample, expected_lines) in [
            ("alpha\rbeta", vec!["alpha", "beta"]),
            ("a\n\rb", vec!["a", "b"]),
            ("a\r\nb", vec!["a", "b"]),
            ("a\r\n\rb", vec!["a", "", "b"]),
            ("a\n", vec!["a", ""]),
            ("a\r", vec!["a", ""]),
            ("a\r\n", vec!["a", ""]),
            ("a\n\r", vec!["a", ""]),
            ("\n", vec!["", ""]),
        ] {
            let layout = measurer.layout_text(sample, 12.0, 400, true, None);
            assert_eq!(
                layout.lines, expected_lines,
                "layout mismatch for {sample:?}"
            );
            assert_eq!(
                crate::render::split_lines(sample),
                layout.lines,
                "split_lines mismatch for {sample:?}"
            );

            let node = make_node(
                "n_cr",
                NodeKind::Node,
                sample,
                Rect2D::new(20.0, 20.0, 160.0, 110.0),
                None,
                tokens,
            );
            let scene = Scene2D {
                units: String::from("px"),
                unit_scale: 1.0,
                world_origin: None,
                width: 200.0,
                height: 140.0,
                canvas_pad: 10.0,
                theme: ThemeId::CleanLight,
                title: None,
                nodes: vec![node],
                edges: Vec::new(),
                labels: Vec::new(),
                graphics: Vec::new(),
            };
            let svg = render_svg(&scene);
            let non_empty_count = layout.lines.iter().filter(|l| !l.is_empty()).count();
            assert_eq!(
                svg.matches("<tspan").count(),
                non_empty_count,
                "SVG non-empty tspan count must match layout_text for {sample:?}: {svg}"
            );
            if sample == "a\r\n\rb" {
                assert!(
                    svg.contains("dy=\"31.2\">b</tspan>"),
                    "blank middle line must advance dy by two line heights (31.2): {svg}"
                );
            }
        }
    }

    #[test]
    fn wide_container_header_band_and_subpixel_font_floor() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        for kind in [NodeKind::Zone, NodeKind::Group] {
            for (title, lbl_rect) in [
                ("WWW", Rect2D::new(73.0, 25.0, 135.0, 52.0)),
                ("WWW DNS", Rect2D::new(119.0, 25.0, 181.0, 52.0)),
            ] {
                let mut container = make_node(
                    "ctr",
                    kind,
                    title,
                    Rect2D::new(20.0, 20.0, 250.0, 165.0),
                    None,
                    tokens,
                );
                container.font_size = 18.0;
                let lbl = SceneLabel {
                    id: String::from("lbl"),
                    owner_id: String::from("e_cross"),
                    text: String::from("Over"),
                    rect: lbl_rect,
                    color: tokens.primary_ink,
                    bg_color: tokens.surface,
                    font_size: 10.0,
                    provenance: SourceProvenance::default(),
                };
                let scene = Scene2D {
                    units: String::from("px"),
                    unit_scale: 1.0,
                    world_origin: None,
                    width: 300.0,
                    height: 200.0,
                    canvas_pad: 10.0,
                    theme: ThemeId::CleanLight,
                    title: None,
                    nodes: vec![container],
                    edges: Vec::new(),
                    labels: vec![lbl],
                    graphics: Vec::new(),
                };
                let diags = lint_scene(&scene);
                assert!(
                    diags.iter().any(|d| d.code == DiagnosticCode::Collision
                        && d.severity == Severity::Error
                        && d.target.as_deref() == Some("lbl <-> ctr.header")),
                    "{kind:?} wide header `{title}` collision missed: {diags:?}"
                );
            }

            // Narrow container right-edge regression (critic re-audit 3):
            // `ctr` [20,20,85,165] with title `WWW` at 18px has ink through x=82;
            // a foreign label at x=78 must collide with `ctr.header` without any inset.
            let mut narrow_ctr = make_node(
                "ctr",
                kind,
                "WWW",
                Rect2D::new(20.0, 20.0, 85.0, 165.0),
                None,
                tokens,
            );
            narrow_ctr.font_size = 18.0;
            let child_a = make_node(
                "a",
                NodeKind::Node,
                "A",
                Rect2D::new(34.0, 80.0, 72.0, 130.0),
                Some("ctr"),
                tokens,
            );
            let node_b = make_node(
                "b",
                NodeKind::Node,
                "B",
                Rect2D::new(295.0, 80.0, 385.0, 130.0),
                None,
                tokens,
            );
            let e_cross = SceneEdge {
                id: String::from("e_cross"),
                source_id: String::from("a"),
                source_port: String::from("north"),
                target_id: String::from("b"),
                target_port: String::from("north"),
                points: vec![[53.0, 80.0], [53.0, 54.0], [340.0, 54.0], [340.0, 80.0]],
                label: Some(String::from("Over")),
                label_rect: Some(Rect2D::new(78.0, 25.0, 140.0, 52.0)),
                role: EdgeRole::Flow,
                style: StrokeStyle::Solid,
                bidirectional: false,
                stroke: tokens.edge_stroke,
                provenance: SourceProvenance::default(),
            };
            let lbl_edge = SceneLabel {
                id: String::from("lbl"),
                owner_id: String::from("e_cross"),
                text: String::from("Over"),
                rect: Rect2D::new(78.0, 25.0, 140.0, 52.0),
                color: tokens.primary_ink,
                bg_color: tokens.surface,
                font_size: 10.0,
                provenance: SourceProvenance::default(),
            };
            let narrow_scene = Scene2D {
                units: String::from("px"),
                unit_scale: 1.0,
                world_origin: None,
                width: 420.0,
                height: 220.0,
                canvas_pad: 10.0,
                theme: ThemeId::CleanLight,
                title: None,
                nodes: vec![narrow_ctr, child_a, node_b],
                edges: vec![e_cross],
                labels: vec![lbl_edge],
                graphics: Vec::new(),
            };
            let narrow_diags = lint_scene(&narrow_scene);
            assert!(
                narrow_diags
                    .iter()
                    .any(|d| d.code == DiagnosticCode::Collision
                        && d.severity == Severity::Error
                        && d.target.as_deref() == Some("lbl <-> ctr.header")),
                "{kind:?} narrow container right-edge header collision missed: {narrow_diags:?}"
            );

            // Retain clean-body and solid-child controls for `ctr` [20,20,250,165].
            let mut wide_ctr = make_node(
                "ctr",
                kind,
                "WWW",
                Rect2D::new(20.0, 20.0, 250.0, 165.0),
                None,
                tokens,
            );
            wide_ctr.font_size = 18.0;
            let ctrl_child = make_node(
                "a",
                NodeKind::Node,
                "A",
                Rect2D::new(34.0, 80.0, 90.0, 130.0),
                Some("ctr"),
                tokens,
            );
            let lbl_body = SceneLabel {
                id: String::from("lbl_body"),
                owner_id: String::from("e_cross"),
                text: String::from("Body"),
                rect: Rect2D::new(168.0, 95.0, 230.0, 115.0),
                color: tokens.primary_ink,
                bg_color: tokens.surface,
                font_size: 10.0,
                provenance: SourceProvenance::default(),
            };
            let lbl_child = SceneLabel {
                id: String::from("lbl_child"),
                owner_id: String::from("e_cross"),
                text: String::from("Hit"),
                rect: Rect2D::new(40.0, 95.0, 102.0, 115.0),
                color: tokens.primary_ink,
                bg_color: tokens.surface,
                font_size: 10.0,
                provenance: SourceProvenance::default(),
            };
            let ctrl_scene = Scene2D {
                units: String::from("px"),
                unit_scale: 1.0,
                world_origin: None,
                width: 420.0,
                height: 220.0,
                canvas_pad: 10.0,
                theme: ThemeId::CleanLight,
                title: None,
                nodes: vec![wide_ctr, ctrl_child],
                edges: Vec::new(),
                labels: vec![lbl_body, lbl_child],
                graphics: Vec::new(),
            };
            let ctrl_diags = lint_scene(&ctrl_scene);
            assert!(
                !ctrl_diags
                    .iter()
                    .any(|d| d.code == DiagnosticCode::Collision
                        && d.target
                            .as_deref()
                            .is_some_and(|t| t.starts_with("lbl_body <->"))),
                "{kind:?} body label control must stay clean: {ctrl_diags:?}"
            );
            assert!(
                ctrl_diags
                    .iter()
                    .any(|d| d.code == DiagnosticCode::Collision
                        && d.severity == Severity::Error
                        && d.target.as_deref() == Some("lbl_child <-> a")),
                "{kind:?} solid child control collision missed: {ctrl_diags:?}"
            );
        }

        // Sub-pixel font size (< 1.0px) must be Error, while 8.0px stays Warning.
        let mut subpx = make_node(
            "n_subpx",
            NodeKind::Node,
            "Invisible",
            Rect2D::new(20.0, 20.0, 140.0, 80.0),
            None,
            tokens,
        );
        subpx.font_size = 0.001;
        let scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 200.0,
            height: 120.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![subpx],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let diags = lint_scene(&scene);
        assert!(
            diags.iter().any(|d| d.code == DiagnosticCode::Legibility
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("n_subpx")),
            "expected sub-pixel Legibility Error: {diags:?}"
        );
    }

    #[test]
    fn phase23_node_kinds_containers_and_svg_silhouettes() {
        let containers = [
            (NodeKind::Group, "group"),
            (NodeKind::Zone, "zone"),
            (NodeKind::Room, "room"),
            (NodeKind::Corridor, "corridor"),
            (NodeKind::Screen, "screen"),
            (NodeKind::Modal, "modal"),
        ];
        for (kind, name) in containers {
            assert!(kind.is_container(), "{name} must be a container");
            assert_eq!(kind.as_str(), name);
        }

        let solids = [
            (NodeKind::Box, "box"),
            (NodeKind::Node, "node"),
            (NodeKind::Callout, "callout"),
            (NodeKind::Service, "service"),
            (NodeKind::Store, "store"),
            (NodeKind::Queue, "queue"),
            (NodeKind::Actor, "actor"),
            (NodeKind::Wall, "wall"),
            (NodeKind::Fixture, "fixture"),
            (NodeKind::Header, "header"),
            (NodeKind::Nav, "nav"),
            (NodeKind::FormField, "form_field"),
            (NodeKind::Btn, "btn"),
            (NodeKind::Projection, "projection"),
        ];
        for (kind, name) in solids {
            assert!(!kind.is_container(), "{name} must not be a container");
            assert_eq!(kind.as_str(), name);
        }

        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let room = make_node(
            "r_lab",
            NodeKind::Room,
            "Lab",
            Rect2D::new(20.0, 20.0, 240.0, 180.0),
            None,
            tokens,
        );
        let corridor = make_node(
            "c_hall",
            NodeKind::Corridor,
            "Hall",
            Rect2D::new(260.0, 20.0, 380.0, 180.0),
            None,
            tokens,
        );
        let screen = make_node(
            "s_dash",
            NodeKind::Screen,
            "Dashboard",
            Rect2D::new(400.0, 20.0, 620.0, 200.0),
            None,
            tokens,
        );
        let modal = make_node(
            "m_confirm",
            NodeKind::Modal,
            "Confirm",
            Rect2D::new(640.0, 20.0, 820.0, 160.0),
            None,
            tokens,
        );
        let wall = make_node(
            "w_north",
            NodeKind::Wall,
            "",
            Rect2D::new(30.0, 60.0, 220.0, 72.0),
            Some("r_lab"),
            tokens,
        );
        let fixture = make_node(
            "f_bench",
            NodeKind::Fixture,
            "Bench",
            Rect2D::new(40.0, 90.0, 160.0, 150.0),
            Some("r_lab"),
            tokens,
        );
        let header = make_node(
            "h_top",
            NodeKind::Header,
            "Top Bar",
            Rect2D::new(420.0, 60.0, 600.0, 90.0),
            Some("s_dash"),
            tokens,
        );
        let nav = make_node(
            "nav_side",
            NodeKind::Nav,
            "Nav",
            Rect2D::new(420.0, 100.0, 480.0, 180.0),
            Some("s_dash"),
            tokens,
        );
        let field = make_node(
            "fld_email",
            NodeKind::FormField,
            "Email",
            Rect2D::new(490.0, 100.0, 600.0, 136.0),
            Some("s_dash"),
            tokens,
        );
        let btn = make_node(
            "btn_save",
            NodeKind::Btn,
            "Save",
            Rect2D::new(490.0, 146.0, 600.0, 182.0),
            Some("s_dash"),
            tokens,
        );
        let svc = make_node(
            "svc_api",
            NodeKind::Service,
            "API",
            Rect2D::new(20.0, 220.0, 140.0, 280.0),
            None,
            tokens,
        );
        let store = make_node(
            "db_pg",
            NodeKind::Store,
            "Postgres",
            Rect2D::new(160.0, 220.0, 280.0, 280.0),
            None,
            tokens,
        );
        let queue = make_node(
            "q_jobs",
            NodeKind::Queue,
            "Jobs",
            Rect2D::new(300.0, 220.0, 420.0, 280.0),
            None,
            tokens,
        );
        let actor = make_node(
            "act_user",
            NodeKind::Actor,
            "Operator",
            Rect2D::new(440.0, 220.0, 560.0, 280.0),
            None,
            tokens,
        );
        let proj = make_node(
            "p_elev",
            NodeKind::Projection,
            "",
            Rect2D::new(580.0, 220.0, 720.0, 280.0),
            None,
            tokens,
        );

        let scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 860.0,
            height: 320.0,
            canvas_pad: 12.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![
                room, corridor, screen, modal, wall, fixture, header, nav, field, btn, svc, store,
                queue, actor, proj,
            ],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };

        let diags = lint_scene(&scene);
        assert!(
            diags.is_empty(),
            "all new node kinds including unlabeled Wall and Projection must lint clean: {diags:?}"
        );

        let svg = render_svg(&scene);
        assert!(svg.contains("data-role=\"store\""));
        assert!(svg.contains("<ellipse"));
        assert!(svg.contains("data-role=\"queue\""));
        assert!(svg.contains("data-role=\"actor\""));
        assert!(svg.contains("data-role=\"room\""));
        assert!(svg.contains("data-role=\"corridor\""));
        assert!(svg.contains("data-role=\"wall\""));
        assert!(svg.contains("data-role=\"fixture\""));
        assert!(svg.contains("data-role=\"screen\""));
        assert!(svg.contains("data-role=\"modal\""));
        assert!(svg.contains("data-role=\"btn\""));
        assert!(svg.contains("data-role=\"form_field\""));
        assert!(svg.contains("data-role=\"projection\""));
        // Projection must be borderless (no <rect> inside its <g>).
        let proj_section = svg
            .split("data-sculta-id=\"p_elev\"")
            .nth(1)
            .and_then(|rest| rest.split("</g>").next())
            .expect("projection group exists");
        assert!(
            !proj_section.contains("<rect"),
            "Projection must not render a clutter border rect: {proj_section}"
        );
        // Empty graphics omits <g id="sculta-layer-graphics"> for Phase 2.2 byte-identity.
        assert!(!svg.contains("sculta-layer-graphics"));
        assert!(!svg.contains("data-sculta-units"));

        let tree = usvg::Tree::from_str(&svg, &usvg::Options::default())
            .expect("all new node silhouettes must parse cleanly in usvg");
        assert!((tree.size().width() - 860.0).abs() < 0.01);
    }

    #[test]
    fn physical_units_svg_meta_scaling_and_invalid_unit_scale() {
        for u in ["px", "pt", "mm", "m", "in"] {
            assert!(is_supported_units(u), "{u} should be supported");
        }
        assert!(!is_supported_units("cm"));

        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let scale = 80.0; // 80 px per meter
        let room = make_node(
            "r1",
            NodeKind::Room,
            "Studio",
            Rect2D::new(80.0, 80.0, 400.0, 240.0), // [1m, 1m, 5m, 3m]
            None,
            tokens,
        );
        let scene = Scene2D {
            units: String::from("m"),
            unit_scale: scale,
            world_origin: None,
            width: 480.0,     // 6.0 m
            height: 320.0,    // 4.0 m
            canvas_pad: 40.0, // 0.5 m
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![room],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };

        assert_eq!(scene.world_scale(), 80.0);
        assert!(lint_scene(&scene).is_empty());

        let svg = render_svg(&scene);
        assert!(
            svg.contains("width=\"480px\" height=\"320px\" viewBox=\"0 0 480 320\" data-sculta-units=\"m\" data-sculta-unit-scale=\"80\""),
            "physical SVG root must emit px dimensions plus data-sculta-units/scale: {svg}"
        );
        let tree = usvg::Tree::from_str(&svg, &usvg::Options::default())
            .expect("physical-unit SVG must parse cleanly in usvg");
        assert!((tree.size().width() - 480.0).abs() < 0.01);

        let meta = build_sculta_meta(&scene, "0.1.0", "sha", "plan.svg", "svg", Some([480, 320]))
            .expect("physical scene builds ScultaMeta");
        meta.validate().expect("physical ScultaMeta validates");
        assert_eq!(meta.units, "m");
        let bounds = meta.bounds.as_ref().expect("bounds present");
        assert!((bounds.width - 6.0).abs() < 1e-9);
        assert!((bounds.height - 4.0).abs() < 1e-9);
        assert_eq!(meta.safe_zones[0].bbox, [0.5, 0.5, 5.5, 3.5]);
        let anchor = &meta.semantic_anchors["r1"];
        assert_eq!(anchor.bbox, [1.0, 1.0, 5.0, 3.0]);
        assert_eq!(anchor.center, Some([3.0, 2.0]));
        assert_eq!(anchor.ports["east"], [5.0, 2.0]);

        for bad_scale in [0.0, -2.0, f64::NAN, f64::INFINITY] {
            let bad = Scene2D {
                unit_scale: bad_scale,
                ..scene.clone()
            };
            assert_eq!(bad.world_scale(), 1.0);
            assert!(matches!(
                build_sculta_meta(&bad, "0.1.0", "sha", "plan.svg", "svg", None),
                Err(crate::RenderError::InvalidScene(_))
            ));
            assert!(matches!(
                render_dxf(&bad),
                Err(crate::RenderError::InvalidScene(_))
            ));
            assert!(lint_scene(&bad).iter().any(
                |d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("canvas")
            ));
        }
    }

    #[test]
    fn scene_graphics_render_clip_and_dxf_round_trip_all_entities() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let scale = 4.0; // 4 px/mm (easy exact arithmetic)
        let node = make_node(
            "n_box",
            NodeKind::Box,
            "Plate",
            Rect2D::new(40.0, 40.0, 120.0, 80.0), // world x=[10,30], y_up=[(200-80)/4=30, (200-40)/4=40]
            None,
            tokens,
        );
        let edge = SceneEdge {
            id: String::from("e_1"),
            source_id: String::from("n_box"),
            source_port: String::from("east"),
            target_id: String::from("n_box"),
            target_port: String::from("east"),
            points: vec![[120.0, 60.0], [160.0, 60.0]],
            label: None,
            label_rect: None,
            role: EdgeRole::Assoc,
            style: StrokeStyle::Solid,
            bidirectional: false,
            stroke: tokens.edge_stroke,
            provenance: SourceProvenance::default(),
        };
        let label = SceneLabel {
            id: String::from("lbl_1"),
            owner_id: String::from("e_1"),
            text: String::from("Ref"),
            rect: Rect2D::new(130.0, 42.0, 160.0, 56.0),
            color: tokens.primary_ink,
            bg_color: tokens.surface,
            font_size: 10.0,
            provenance: SourceProvenance::default(),
        };

        let graphics = vec![
            SceneGraphic::Line {
                id: String::from("g_line"),
                layer: String::from("CENTERLINE"),
                p0: [40.0, 120.0],
                p1: [240.0, 120.0],
                stroke: tokens.accent,
                stroke_width: 1.0,
                style: StrokeStyle::Dashed,
                provenance: SourceProvenance::default(),
            },
            SceneGraphic::Polyline {
                id: String::from("g_poly"),
                layer: String::from("PROFILE"),
                points: vec![[60.0, 100.0], [180.0, 100.0], [180.0, 160.0], [60.0, 160.0]],
                closed: true,
                stroke: tokens.primary_ink,
                fill: None,
                stroke_width: 1.5,
                style: StrokeStyle::Solid,
                provenance: SourceProvenance::default(),
            },
            // CW in render space: 0° (east) -> 90° (south) => DXF CCW Y-up: 270° -> 0°
            SceneGraphic::Arc {
                id: String::from("g_arc_cw"),
                layer: String::from("SWING"),
                center: [200.0, 100.0], // world (50, 25)
                radius: 40.0,           // world r=10
                start_deg: 0.0,
                end_deg: 90.0,
                ccw: false,
                stroke: tokens.edge_stroke,
                stroke_width: 1.0,
                style: StrokeStyle::Dashed,
                provenance: SourceProvenance::default(),
            },
            // CCW in render space: 0° (east) -> 270° (north) => DXF CCW Y-up: 0° -> 90°
            SceneGraphic::Arc {
                id: String::from("g_arc_ccw"),
                layer: String::from("SWING"),
                center: [200.0, 100.0],
                radius: 20.0,
                start_deg: 0.0,
                end_deg: 270.0,
                ccw: true,
                stroke: tokens.edge_stroke,
                stroke_width: 1.0,
                style: StrokeStyle::Solid,
                provenance: SourceProvenance::default(),
            },
            SceneGraphic::Circle {
                id: String::from("g_hole"),
                layer: String::from("HOLES"),
                center: [120.0, 130.0],
                radius: 12.0,
                stroke: tokens.primary_ink,
                fill: None,
                stroke_width: 1.2,
                style: StrokeStyle::Solid,
                provenance: SourceProvenance::default(),
            },
            SceneGraphic::Dimension {
                label_ink: Default::default(),
                id: String::from("g_dim_lin"),
                layer: String::from("DIMS"),
                kind: DimensionKind::Linear,
                p0: [60.0, 160.0],
                p1: [180.0, 160.0],
                offset: 16.0,
                label: String::from("30.0 mm"),
                stroke: tokens.muted_ink,
                text_color: tokens.primary_ink,
                font_size: 10.0,
                stroke_width: 1.0,
                provenance: SourceProvenance::default(),
            },
            SceneGraphic::Dimension {
                label_ink: Default::default(),
                id: String::from("g_dim_rad"),
                layer: String::from("DIMS"),
                kind: DimensionKind::Radial,
                p0: [120.0, 130.0],
                p1: [132.0, 130.0],
                offset: 12.0,
                label: String::from("R3.0 mm"),
                stroke: tokens.muted_ink,
                text_color: tokens.primary_ink,
                font_size: 10.0,
                stroke_width: 1.0,
                provenance: SourceProvenance::default(),
            },
            SceneGraphic::Text {
                id: String::from("g_txt_single"),
                layer: String::from("NOTES"),
                pos: [60.0, 185.0],
                text: String::from("ALL DIMS MM"),
                font_size: 10.0,
                color: tokens.primary_ink,
                anchor: TextAnchor::Start,
                rotation_deg: 0.0,
                monospace: true,
                provenance: SourceProvenance::default(),
            },
            SceneGraphic::Text {
                id: String::from("g_txt_multi"),
                layer: String::from("NOTES"),
                pos: [220.0, 160.0],
                text: String::from("MAT: 6061-T6\nTOL: ±0.1"),
                font_size: 10.0,
                color: tokens.primary_ink,
                anchor: TextAnchor::Middle,
                rotation_deg: 0.0,
                monospace: false,
                provenance: SourceProvenance::default(),
            },
        ];

        let scene = Scene2D {
            units: String::from("mm"),
            unit_scale: scale,
            world_origin: None,
            width: 320.0,  // 80 mm
            height: 200.0, // 50 mm
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: Some(String::from("Bracket")),
            nodes: vec![node],
            edges: vec![edge],
            labels: vec![label],
            graphics,
        };

        assert!(
            lint_scene(&scene).is_empty(),
            "valid graphics scene must lint clean: {:?}",
            lint_scene(&scene)
        );

        // Verify JSON serde round-trip preserves all SceneGraphic variants and unit_scale.
        let json = serde_json::to_string(&scene).expect("Scene2D serializes");
        let roundtrip: Scene2D = serde_json::from_str(&json).expect("Scene2D deserializes");
        assert_eq!(roundtrip, scene);

        let svg = render_svg(&scene);
        assert!(svg.contains("<g id=\"sculta-layer-graphics\">"));
        assert!(svg.contains("data-sculta-id=\"g_line\""));
        assert!(svg.contains("data-sculta-id=\"g_poly\""));
        assert!(svg.contains("data-sculta-id=\"g_arc_cw\""));
        assert!(svg.contains("data-sculta-id=\"g_hole\""));
        assert!(svg.contains("data-role=\"dimension-linear\""));
        assert!(svg.contains("data-role=\"dimension-radial\""));
        assert!(svg.contains("MAT: 6061-T6"));
        usvg::Tree::from_str(&svg, &usvg::Options::default())
            .expect("SVG with all SceneGraphic primitives parses cleanly");

        // DXF export determinism & structural round-trip covering all 7 entity types.
        let dxf_a = render_dxf(&scene).expect("render_dxf succeeds");
        let dxf_b = render_dxf(&scene).expect("render_dxf deterministic repeat");
        assert_eq!(
            dxf_a, dxf_b,
            "DXF output must be byte-for-byte deterministic"
        );

        let summary = parse_dxf_summary(&dxf_a).expect("parse_dxf_summary succeeds");
        assert_eq!(summary.acad_version, "AC1024");
        assert_eq!(summary.insunits, 4);
        for expected_layer in [
            "0",
            "CENTERLINE",
            "DIMS",
            "EDGES",
            "HOLES",
            "LABELS",
            "NODES",
            "NOTES",
            "PROFILE",
            "SWING",
        ] {
            assert!(
                summary.layers.contains(expected_layer),
                "missing layer `{expected_layer}` in {:?}",
                summary.layers
            );
        }
        for expected_entity in [
            "LINE",
            "LWPOLYLINE",
            "ARC",
            "CIRCLE",
            "TEXT",
            "MTEXT",
            "DIMENSION",
        ] {
            assert!(
                summary
                    .entity_counts
                    .get(expected_entity)
                    .copied()
                    .unwrap_or(0)
                    >= 1,
                "missing DXF entity `{expected_entity}` in {:?}",
                summary.entity_counts
            );
        }
        // Verify sequential hex handle starts at 100.
        assert!(dxf_a.contains("\n5\n100\n"), "handles must start at 100");
        // Verify Y-up physical coordinates for g_line: (40,120)->(240,120) at H=200, s=4 => (10,20)->(60,20).
        assert!(
            dxf_a.contains("AcDbLine\n10\n10.0\n20\n20.0\n30\n0.0\n11\n60.0\n21\n20.0\n31\n0.0\n"),
            "Y-up physical LINE coordinates mismatch:\n{dxf_a}"
        );
        // Verify arc angles: g_arc_cw (0->90 CW render => 270->0 CCW Y-up) and g_arc_ccw (0->270 CCW render => 0->90 CCW Y-up).
        assert!(
            dxf_a.contains("AcDbArc\n50\n270.0\n51\n0.0\n"),
            "CW render arc must convert to 270..0 CCW Y-up in DXF:\n{dxf_a}"
        );
        assert!(
            dxf_a.contains("AcDbArc\n50\n0.0\n51\n90.0\n"),
            "CCW render arc must convert to 0..90 CCW Y-up in DXF:\n{dxf_a}"
        );

        // Verify $INSUNITS mapping across all 5 supported unit systems.
        for (unit, expected_insunits) in [("mm", 4), ("m", 6), ("in", 1), ("px", 0), ("pt", 0)] {
            let s = Scene2D {
                units: String::from(unit),
                unit_scale: if matches!(unit, "px" | "pt") {
                    1.0
                } else {
                    scale
                },
                ..scene.clone()
            };
            let parsed = parse_dxf_summary(&render_dxf(&s).expect("dxf ok")).expect("summary ok");
            assert_eq!(parsed.insunits, expected_insunits, "insunits for {unit}");
        }

        // Verify graphics-only text triggers font check in render_png_proof.
        let text_graphic_only = Scene2D {
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![SceneGraphic::Text {
                id: String::from("t1"),
                layer: String::from("NOTES"),
                pos: [40.0, 40.0],
                text: String::from("CAD"),
                font_size: 12.0,
                color: tokens.primary_ink,
                anchor: TextAnchor::Start,
                rotation_deg: 0.0,
                monospace: false,
                provenance: SourceProvenance::default(),
            }],
            ..scene.clone()
        };
        assert!(matches!(
            crate::render_png_proof(&text_graphic_only, &crate::FontRegistry::default(), 200),
            Err(crate::RenderError::NoUsableFonts(_))
        ));

        // Verify SceneGraphic clipping catches out-of-bounds arc/circle and non-finite geometry.
        let clipped_scene = Scene2D {
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![
                // Arc centered at (20, 20) with r=15 sweeping across 180° hits x=5 < pad=10.
                SceneGraphic::Arc {
                    id: String::from("arc_clip"),
                    layer: String::from("SWING"),
                    center: [20.0, 20.0],
                    radius: 15.0,
                    start_deg: 135.0,
                    end_deg: 225.0,
                    ccw: false,
                    stroke: tokens.primary_ink,
                    stroke_width: 1.0,
                    style: StrokeStyle::Solid,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Line {
                    id: String::from("line_nan"),
                    layer: String::from("ERR"),
                    p0: [f64::NAN, 20.0],
                    p1: [40.0, 20.0],
                    stroke: tokens.primary_ink,
                    stroke_width: 1.0,
                    style: StrokeStyle::Solid,
                    provenance: SourceProvenance::default(),
                },
            ],
            ..scene
        };
        let clip_diags = lint_scene(&clipped_scene);
        assert!(
            clip_diags
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping
                    && d.target.as_deref() == Some("arc_clip"))
        );
        assert!(
            clip_diags
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping
                    && d.target.as_deref() == Some("line_nan"))
        );
        assert!(matches!(
            render_dxf(&clipped_scene),
            Err(crate::RenderError::InvalidScene(_))
        ));

        // Verify parse_dxf_summary rejects malformed DXF inputs.
        assert!(parse_dxf_summary("").is_err());
        assert!(parse_dxf_summary("0\nSECTION\n2").is_err());
        assert!(parse_dxf_summary(&dxf_a.replace("AC1024", "AC1015")).is_err());
        assert!(parse_dxf_summary(&dxf_a.replace("\n0\nEOF\n", "\n")).is_err());
        assert!(parse_dxf_summary(&dxf_a.replace("\n8\nHOLES\n", "\n8\nUNDECLARED\n")).is_err());
    }

    #[test]
    fn dxf_dimension_blocks_and_structural_mutations_c1_c6_f1() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let scale = 4.0;
        let mut plate = make_node(
            "n_box",
            NodeKind::Box,
            "Plate",
            Rect2D::new(40.0, 40.0, 120.0, 80.0),
            None,
            tokens,
        );
        plate.sublabel = Some(String::from("Bore 10 mm"));
        let scene = Scene2D {
            units: String::from("mm"),
            unit_scale: scale,
            world_origin: None,
            width: 320.0,
            height: 200.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: Some(String::from("Bracket")),
            nodes: vec![plate],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![
                SceneGraphic::Line {
                    id: String::from("g_dash"),
                    layer: String::from("CENTERLINE"),
                    p0: [40.0, 120.0],
                    p1: [240.0, 120.0],
                    stroke: tokens.accent,
                    stroke_width: 1.0,
                    style: StrokeStyle::Dashed,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Line {
                    id: String::from("g_dot"),
                    layer: String::from("CENTERLINE"),
                    p0: [40.0, 110.0],
                    p1: [240.0, 110.0],
                    stroke: tokens.accent,
                    stroke_width: 1.0,
                    style: StrokeStyle::Dotted,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Circle {
                    id: String::from("g_hole"),
                    layer: String::from("HOLES"),
                    center: [120.0, 130.0],
                    radius: 12.0,
                    stroke: tokens.primary_ink,
                    fill: None,
                    stroke_width: 1.2,
                    style: StrokeStyle::Solid,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Dimension {
                    label_ink: Default::default(),
                    id: String::from("g_dim_lin"),
                    layer: String::from("DIMS"),
                    kind: DimensionKind::Linear,
                    p0: [60.0, 160.0],
                    p1: [180.0, 160.0],
                    offset: 16.0,
                    label: String::from("30.0 mm"),
                    stroke: tokens.muted_ink,
                    text_color: tokens.primary_ink,
                    font_size: 10.0,
                    stroke_width: 1.0,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Dimension {
                    label_ink: Default::default(),
                    id: String::from("g_dim_rad"),
                    layer: String::from("DIMS"),
                    kind: DimensionKind::Radial,
                    p0: [120.0, 130.0],
                    p1: [132.0, 130.0],
                    offset: 12.0,
                    label: String::from("R3.0 mm"),
                    stroke: tokens.muted_ink,
                    text_color: tokens.primary_ink,
                    font_size: 10.0,
                    stroke_width: 1.0,
                    provenance: SourceProvenance::default(),
                },
            ],
        };

        let dxf = render_dxf(&scene).expect("render_dxf succeeds");
        let summary = parse_dxf_summary(&dxf).expect("parse_dxf_summary succeeds");
        assert!(summary.layers.contains("0"));
        assert!(summary.layers.contains("DEFPOINTS"));
        assert!(summary.blocks.contains("*Model_Space"));
        assert!(summary.blocks.contains("*Paper_Space"));
        assert!(summary.blocks.contains("*D0"));
        assert!(summary.blocks.contains("*D1"));
        assert!(summary.dimstyles.contains("STANDARD"));
        assert_eq!(summary.entity_counts.get("DIMENSION").copied(), Some(2));
        // Only the 2 explicit LINE graphics exist in ENTITIES; dimension lines live inside *D<n>.
        assert_eq!(summary.entity_counts.get("LINE").copied(), Some(2));
        assert!(dxf.contains("\n6\nDASHED\n"));
        assert!(dxf.contains("\n6\nDOTTED\n"));
        assert!(dxf.contains("\n105\n"));
        assert!(dxf.contains("\n0\nOBJECTS\n") || dxf.contains("\n2\nOBJECTS\n"));
        assert!(dxf.contains("\n3\nACAD_GROUP\n"));
        assert!(dxf.contains("\n42\n30.0\n"));
        assert!(dxf.contains("\n42\n3.0\n"));

        // CRLF normalization must match LF summary identically.
        let crlf = dxf.replace('\n', "\r\n");
        assert_eq!(parse_dxf_summary(&crlf).expect("CRLF DXF parses"), summary);

        // Hardened structural validator mutations (C1 + C6 + F1).
        assert!(
            parse_dxf_summary(&dxf.replacen("0\nENDTAB\n", "", 1)).is_err(),
            "missing ENDTAB must fail"
        );
        assert!(
            parse_dxf_summary(&dxf.replacen("0\nENDBLK\n", "", 1)).is_err(),
            "missing ENDBLK must fail"
        );
        assert!(
            parse_dxf_summary(&dxf.replacen("8\nHOLES\n", "", 1)).is_err(),
            "missing entity group 8 layer must fail"
        );
        assert!(
            parse_dxf_summary(&dxf.replacen("5\n100\n", "5\n101\n", 1)).is_err(),
            "duplicate handle must fail"
        );
        assert!(
            parse_dxf_summary(&dxf.replacen(
                "$HANDSEED\n5\n",
                "$HANDSEED\n5\n100\n9\n$IGNORED\n1\n",
                1
            ))
            .is_err(),
            "$HANDSEED <= max_handle must fail"
        );
        assert!(
            parse_dxf_summary(&dxf.replacen("10\n10.0\n", "10\nNaN\n", 1)).is_err(),
            "NaN float coordinate must fail"
        );
        assert!(
            parse_dxf_summary(&dxf.replacen("10\n10.0\n", "10\ninf\n", 1)).is_err(),
            "inf float coordinate must fail"
        );
        assert!(
            parse_dxf_summary(&dxf.replacen(
                "100\nAcDbDimension\n2\n*D0\n",
                "100\nAcDbDimension\n2\n*D99\n",
                1
            ))
            .is_err(),
            "missing dimension geometry block must fail"
        );
        assert!(
            parse_dxf_summary(&dxf.replacen(
                "3\nSTANDARD\n100\nAcDbAlignedDimension\n",
                "3\nNO_STYLE\n100\nAcDbAlignedDimension\n",
                1
            ))
            .is_err(),
            "missing DIMSTYLE must fail"
        );
        let dup_layer = dxf.replacen(
            "2\nHOLES\n",
            "2\nHOLES\n70\n0\n62\n7\n6\nCONTINUOUS\n0\nLAYER\n5\nFFF\n330\n100\n100\nAcDbSymbolTableRecord\n100\nAcDbLayerTableRecord\n2\nholes\n",
            1,
        );
        assert!(
            parse_dxf_summary(&dup_layer).is_err(),
            "duplicate case-folded LAYER record must fail"
        );
        assert!(
            parse_dxf_summary(&dxf.replacen("2\nHOLES\n", "2\nBAD/LAYER\n", 1)).is_err(),
            "illegal DXF layer name in LAYER table must fail"
        );
    }

    #[test]
    fn dxf_text_escaping_controls_chunking_sublabels_and_extents_c3_f2_f8() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let mut node = make_node(
            "n_sub",
            NodeKind::Box,
            "Line1\nLine2",
            Rect2D::new(20.0, 20.0, 140.0, 80.0),
            None,
            tokens,
        );
        node.sublabel = Some(String::from("Bore 10 mm"));
        let mut ctr = make_node(
            "z_sub",
            NodeKind::Zone,
            "ZoneTitle",
            Rect2D::new(160.0, 20.0, 280.0, 100.0),
            None,
            tokens,
        );
        ctr.sublabel = Some(String::from("sub-vpc"));
        let long_400 = format!("{}{}", "A±".repeat(140), "B\\{x}".repeat(30));
        let ctrl_payload = "a\u{0b}0\u{0b}EOF\u{2028}0\u{2028}EOF\u{85}x\u{1b}y\u{feff}";

        let scene = Scene2D {
            units: String::from("mm"),
            unit_scale: 4.0,
            world_origin: None,
            width: 320.0,
            height: 200.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![node, ctr],
            edges: Vec::new(),
            labels: vec![SceneLabel {
                id: String::from("lbl_multi"),
                owner_id: String::from("e1"),
                text: String::from("EdgeA\nEdgeB"),
                rect: Rect2D::new(20.0, 100.0, 100.0, 130.0),
                color: tokens.primary_ink,
                bg_color: tokens.surface,
                font_size: 10.0,
                provenance: SourceProvenance::default(),
            }],
            graphics: vec![
                SceneGraphic::Text {
                    id: String::from("t_esc1"),
                    layer: String::from("NOTES"),
                    pos: [40.0, 150.0],
                    text: String::from("C:\\Pfad\\L{x}\nline2 %%c ^J"),
                    font_size: 10.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::Start,
                    rotation_deg: 0.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Text {
                    id: String::from("t_esc2"),
                    layer: String::from("NOTES"),
                    pos: [40.0, 170.0],
                    text: String::from("A\\PZ\nB{C}"),
                    font_size: 10.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::Start,
                    rotation_deg: 0.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Text {
                    id: String::from("t_ctrl"),
                    layer: String::from("NOTES"),
                    pos: [40.0, 180.0],
                    text: ctrl_payload.to_owned(),
                    font_size: 10.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::Start,
                    rotation_deg: 0.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Text {
                    id: String::from("t_long"),
                    layer: String::from("NOTES"),
                    pos: [40.0, 190.0],
                    text: long_400,
                    font_size: 10.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::Start,
                    rotation_deg: 0.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Dimension {
                    label_ink: Default::default(),
                    id: String::from("d_brackets"),
                    layer: String::from("DIMS"),
                    kind: DimensionKind::Linear,
                    p0: [160.0, 140.0],
                    p1: [240.0, 140.0],
                    offset: 12.0,
                    label: String::from("gap <> 20"),
                    stroke: tokens.muted_ink,
                    text_color: tokens.primary_ink,
                    font_size: 10.0,
                    stroke_width: 1.0,
                    provenance: SourceProvenance::default(),
                },
                // Non-strict out-of-canvas line extending to render x=500 -> world x=125.0.
                SceneGraphic::Line {
                    id: String::from("g_oob"),
                    layer: String::from("OUT"),
                    p0: [40.0, 120.0],
                    p1: [500.0, 120.0],
                    stroke: tokens.primary_ink,
                    stroke_width: 1.0,
                    style: StrokeStyle::Solid,
                    provenance: SourceProvenance::default(),
                },
            ],
        };

        let dxf = render_dxf(&scene).expect("render_dxf succeeds");
        let summary = parse_dxf_summary(&dxf).expect("parse_dxf_summary succeeds");
        // Sublabels are preserved; multiline node & edge labels promoted to MTEXT.
        assert!(dxf.contains("Bore 10 mm"), "node sublabel must be exported");
        assert!(
            dxf.contains("sub-vpc"),
            "container sublabel must be exported"
        );
        assert!(
            dxf.contains("Line1\\PLine2"),
            "multiline node label preserved"
        );
        assert!(
            dxf.contains("EdgeA\\PEdgeB"),
            "multiline edge label preserved"
        );
        assert!(dxf.contains("C:\\\\Pfad\\\\L\\{x\\}\\Pline2 %%%%c ^ J"));
        assert!(dxf.contains("A\\\\PZ\\PB\\{C\\}"));
        assert!(
            dxf.contains("\n1\ngap <{}> 20\n"),
            "DIMENSION group 1 must neutralize literal <>"
        );
        // No raw control/Unicode-separator characters anywhere in DXF output (other than \n).
        assert!(
            !dxf.chars().any(|c| c != '\n'
                && (c.is_control()
                    || matches!(c, '\u{0085}' | '\u{2028}' | '\u{2029}' | '\u{FEFF}'))),
            "DXF output must not contain raw control or Unicode separator chars"
        );
        // Long text chunked with group 3 chunks <= 250 chars before final group 1.
        assert!(dxf.contains("\n3\n"), "long MTEXT must emit group 3 chunks");
        let lines: Vec<&str> = dxf.lines().collect();
        for pair in lines.as_chunks::<2>().0 {
            if pair[0] == "3"
                && pair[1] != "ACAD_GROUP"
                && pair[1] != "STANDARD"
                && pair[1] != "txt"
                && !pair[1].starts_with('*')
                && pair[1] != "Solid line"
                && !pair[1].starts_with("Dashed")
                && !pair[1].starts_with("Dotted")
            {
                assert!(
                    pair[1].chars().count() <= 250,
                    "MTEXT group 3 chunk exceeded 250 chars: {}",
                    pair[1].chars().count()
                );
            }
        }
        // $EXTMAX must include out-of-canvas line x=125.0 (> canvas 80.0).
        assert!(
            dxf.contains("$EXTMAX\n10\n125.0\n"),
            "$EXTMAX must union out-of-canvas model-space geometry"
        );
        assert_eq!(summary.entity_counts.get("DIMENSION").copied(), Some(1));
    }

    #[test]
    fn layer_validation_and_dxf_canonicalization_c5_f3() {
        for good in ["WALLS", "PROFILE_1", "Door-Swing", "A$B", "Layer 2"] {
            assert!(
                validate_layer_name(good).is_ok(),
                "`{good}` should be valid"
            );
        }
        let too_long = "A".repeat(256);
        for bad in [
            "",
            "   ",
            too_long.as_str(),
            "BAD/LAYER",
            "a<b>:c*?",
            "x\\y",
            "x\"y",
            "x;y",
            "x|y",
            "x=y",
            "x,y",
            "x`y",
            "a\nb",
            "a\u{2028}b",
            "a\u{feff}b",
            "0",
            "defpoints",
            "DEFPOINTS",
            "nodes",
            "NODES",
            "Edges",
            "labels",
        ] {
            assert!(
                validate_layer_name(bad).is_err(),
                "`{bad:?}` should be rejected by validate_layer_name"
            );
        }

        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let probe_layers = [
            "walls",
            "WALLS",
            "Hole",
            "HOLE",
            "nodes",
            "0",
            "a<b>:c*?",
            "BAD/LAYER",
            "",
        ];
        let graphics: Vec<SceneGraphic> = probe_layers
            .iter()
            .enumerate()
            .map(|(i, &lay)| SceneGraphic::Line {
                id: format!("l_{i}"),
                layer: lay.to_owned(),
                p0: [10.0, 10.0 + (i as f64) * 5.0],
                p1: [50.0, 10.0 + (i as f64) * 5.0],
                stroke: tokens.primary_ink,
                stroke_width: 1.0,
                style: StrokeStyle::Solid,
                provenance: SourceProvenance::default(),
            })
            .collect();
        let scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 120.0,
            height: 120.0,
            canvas_pad: 4.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics,
        };
        let dxf = render_dxf(&scene).expect("render_dxf canonicalizes layers");
        let summary = parse_dxf_summary(&dxf).expect("canonicalized DXF validates cleanly");
        for expected in [
            "0",
            "DEFPOINTS",
            "WALLS",
            "HOLE",
            "USER_NODES",
            "USER_0",
            "A_B__C__",
            "BAD_LAYER",
            "USER_LAYER",
        ] {
            assert!(
                summary.layers.contains(expected),
                "expected canonical layer `{expected}` in {:?}",
                summary.layers
            );
        }
        assert!(!summary.layers.contains("walls"));
        assert!(!summary.layers.contains("Hole"));
        assert!(!summary.layers.contains("BAD/LAYER"));
    }

    #[test]
    fn unified_graphic_validation_and_projection_finiteness_c7_f4() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let base_scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 100.0,
            height: 100.0,
            canvas_pad: 0.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };

        let degenerate_graphics = vec![
            SceneGraphic::Circle {
                id: String::from("c0"),
                layer: String::from("G"),
                center: [50.0, 50.0],
                radius: 0.0,
                stroke: tokens.primary_ink,
                fill: None,
                stroke_width: 1.0,
                style: StrokeStyle::Solid,
                provenance: SourceProvenance::default(),
            },
            SceneGraphic::Text {
                id: String::from("t0"),
                layer: String::from("G"),
                pos: [50.0, 50.0],
                text: String::from("hi"),
                font_size: 0.0,
                color: tokens.primary_ink,
                anchor: TextAnchor::Start,
                rotation_deg: 0.0,
                monospace: false,
                provenance: SourceProvenance::default(),
            },
            SceneGraphic::Line {
                id: String::from("l0"),
                layer: String::from("G"),
                p0: [10.0, 10.0],
                p1: [50.0, 10.0],
                stroke: tokens.primary_ink,
                stroke_width: -2.0,
                style: StrokeStyle::Solid,
                provenance: SourceProvenance::default(),
            },
            SceneGraphic::Polyline {
                id: String::from("p1"),
                layer: String::from("G"),
                points: vec![[10.0, 10.0]],
                closed: false,
                stroke: tokens.primary_ink,
                fill: None,
                stroke_width: 1.0,
                style: StrokeStyle::Solid,
                provenance: SourceProvenance::default(),
            },
            SceneGraphic::Arc {
                id: String::from("a0"),
                layer: String::from("G"),
                center: [50.0, 50.0],
                radius: 20.0,
                start_deg: 45.0,
                end_deg: 45.0,
                ccw: false,
                stroke: tokens.primary_ink,
                stroke_width: 1.0,
                style: StrokeStyle::Solid,
                provenance: SourceProvenance::default(),
            },
            SceneGraphic::Dimension {
                label_ink: Default::default(),
                id: String::from("d0"),
                layer: String::from("G"),
                kind: DimensionKind::Linear,
                p0: [30.0, 30.0],
                p1: [30.0, 30.0],
                offset: 10.0,
                label: String::from("0"),
                stroke: tokens.primary_ink,
                text_color: tokens.primary_ink,
                font_size: 10.0,
                stroke_width: 1.0,
                provenance: SourceProvenance::default(),
            },
        ];

        for g in degenerate_graphics {
            let gid = g.id().to_owned();
            let s = Scene2D {
                graphics: vec![g],
                ..base_scene.clone()
            };
            let diags = lint_scene(&s);
            assert!(
                diags.iter().any(|d| d.severity == Severity::Error),
                "degenerate graphic `{gid}` must fail lint: {diags:?}"
            );
            assert!(
                matches!(render_dxf(&s), Err(crate::RenderError::InvalidScene(_))),
                "degenerate graphic `{gid}` must fail render_dxf"
            );
            assert!(
                matches!(
                    crate::render_png_proof(&s, &crate::FontRegistry::default(), 100),
                    Err(crate::RenderError::InvalidScene(_))
                ),
                "degenerate graphic `{gid}` must fail render_png_proof"
            );
        }

        // Incoherent unit_scale for px/pt must fail lint, DXF, PNG, and ScultaMeta.
        for unit in ["px", "pt"] {
            let incoherent = Scene2D {
                units: String::from(unit),
                unit_scale: 3.78,
                ..base_scene.clone()
            };
            assert!(
                lint_scene(&incoherent)
                    .iter()
                    .any(|d| d.severity == Severity::Error && d.target.as_deref() == Some("canvas")),
                "{unit} with unit_scale=3.78 must fail lint"
            );
            assert!(matches!(
                render_dxf(&incoherent),
                Err(crate::RenderError::InvalidScene(_))
            ));
            assert!(matches!(
                build_sculta_meta(&incoherent, "0.1.0", "sha", "a.svg", "svg", None),
                Err(crate::RenderError::InvalidScene(_))
            ));
        }

        // Tiny positive scale overflow (unit_scale = 1e-310) must fail cleanly instead of writing inf.
        let overflow_scene = Scene2D {
            units: String::from("mm"),
            unit_scale: 1e-310,
            graphics: vec![SceneGraphic::Text {
                id: String::from("t_ovf"),
                layer: String::from("NOTES"),
                pos: [20.0, 50.0],
                text: String::from("A"),
                font_size: 10.0,
                color: tokens.primary_ink,
                anchor: TextAnchor::Start,
                rotation_deg: 0.0,
                monospace: false,
                provenance: SourceProvenance::default(),
            }],
            ..base_scene.clone()
        };
        assert!(
            lint_scene(&overflow_scene)
                .iter()
                .any(|d| d.severity == Severity::Error && d.target.as_deref() == Some("canvas"))
        );
        assert!(matches!(
            render_dxf(&overflow_scene),
            Err(crate::RenderError::InvalidScene(_))
        ));
        assert!(matches!(
            build_sculta_meta(&overflow_scene, "0.1.0", "sha", "a.dxf", "dxf", None),
            Err(crate::RenderError::InvalidScene(_))
        ));

        // Arc angle quantization must stay strictly in [0.0, 360.0) (never 360.0 or -0.0).
        let arc_scene = Scene2D {
            graphics: vec![
                SceneGraphic::Arc {
                    id: String::from("arc_eps"),
                    layer: String::from("SWING"),
                    center: [50.0, 50.0],
                    radius: 20.0,
                    start_deg: 0.000_000_1,
                    end_deg: 90.0,
                    ccw: true,
                    stroke: tokens.primary_ink,
                    stroke_width: 1.0,
                    style: StrokeStyle::Solid,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Arc {
                    id: String::from("arc_neg_zero"),
                    layer: String::from("SWING"),
                    center: [50.0, 50.0],
                    radius: 15.0,
                    start_deg: -0.0,
                    end_deg: 90.0,
                    ccw: false,
                    stroke: tokens.primary_ink,
                    stroke_width: 1.0,
                    style: StrokeStyle::Solid,
                    provenance: SourceProvenance::default(),
                },
            ],
            ..base_scene
        };
        let arc_dxf = render_dxf(&arc_scene).expect("arc DXF succeeds");
        parse_dxf_summary(&arc_dxf).expect("arc DXF parses");
        let lines: Vec<&str> = arc_dxf.lines().collect();
        let mut saw_arc_angle = false;
        for pair in lines.as_chunks::<2>().0 {
            if pair[0] == "50" || pair[0] == "51" {
                let ang: f64 = pair[1].parse().expect("finite angle");
                assert!(
                    (0.0..360.0).contains(&ang),
                    "DXF angle group {} out of [0, 360): {}",
                    pair[0],
                    pair[1]
                );
                assert_ne!(pair[1], "-0.0");
                saw_arc_angle = true;
            }
        }
        assert!(saw_arc_angle);
    }

    #[test]
    fn graphic_bounds_text_contrast_and_usvg_parity_c2_f5() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let mk = |g: SceneGraphic| Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 100.0,
            height: 100.0,
            canvas_pad: 0.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![g],
        };

        // All 5 Critic C2 overflow probes must emit CLIPPING, and inward translations stay clean.
        let probes: Vec<(&str, SceneGraphic, SceneGraphic)> = vec![
            (
                "start_text",
                SceneGraphic::Text {
                    id: String::from("t_right"),
                    layer: String::from("N"),
                    pos: [99.0, 50.0],
                    text: String::from("MACHINE"),
                    font_size: 10.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::Start,
                    rotation_deg: 0.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Text {
                    id: String::from("t_right"),
                    layer: String::from("N"),
                    pos: [20.0, 50.0],
                    text: String::from("MACHINE"),
                    font_size: 10.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::Start,
                    rotation_deg: 0.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
            ),
            (
                "linear_dim_label",
                SceneGraphic::Dimension {
                    label_ink: Default::default(),
                    id: String::from("d_top"),
                    layer: String::from("D"),
                    kind: DimensionKind::Linear,
                    p0: [20.0, 10.0],
                    p1: [80.0, 10.0],
                    offset: -9.0,
                    label: String::from("30.0 mm"),
                    stroke: tokens.muted_ink,
                    text_color: tokens.primary_ink,
                    font_size: 10.0,
                    stroke_width: 1.0,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Dimension {
                    label_ink: Default::default(),
                    id: String::from("d_top"),
                    layer: String::from("D"),
                    kind: DimensionKind::Linear,
                    p0: [20.0, 40.0],
                    p1: [80.0, 40.0],
                    offset: -9.0,
                    label: String::from("30.0 mm"),
                    stroke: tokens.muted_ink,
                    text_color: tokens.primary_ink,
                    font_size: 10.0,
                    stroke_width: 1.0,
                    provenance: SourceProvenance::default(),
                },
            ),
            (
                "radial_dim_label",
                SceneGraphic::Dimension {
                    label_ink: Default::default(),
                    id: String::from("d_rad"),
                    layer: String::from("D"),
                    kind: DimensionKind::Radial,
                    p0: [20.0, 10.0],
                    p1: [80.0, 10.0],
                    offset: 19.0,
                    label: String::from("R3.0 mm"),
                    stroke: tokens.muted_ink,
                    text_color: tokens.primary_ink,
                    font_size: 10.0,
                    stroke_width: 1.0,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Dimension {
                    label_ink: Default::default(),
                    id: String::from("d_rad"),
                    layer: String::from("D"),
                    kind: DimensionKind::Radial,
                    p0: [20.0, 40.0],
                    p1: [40.0, 40.0],
                    offset: 10.0,
                    label: String::from("R3.0 mm"),
                    stroke: tokens.muted_ink,
                    text_color: tokens.primary_ink,
                    font_size: 10.0,
                    stroke_width: 1.0,
                    provenance: SourceProvenance::default(),
                },
            ),
            (
                "thick_line_stroke",
                SceneGraphic::Line {
                    id: String::from("l_thick"),
                    layer: String::from("G"),
                    p0: [1.0, 10.0],
                    p1: [1.0, 90.0],
                    stroke: tokens.primary_ink,
                    stroke_width: 12.0,
                    style: StrokeStyle::Solid,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Line {
                    id: String::from("l_thick"),
                    layer: String::from("G"),
                    p0: [10.0, 10.0],
                    p1: [10.0, 90.0],
                    stroke: tokens.primary_ink,
                    stroke_width: 12.0,
                    style: StrokeStyle::Solid,
                    provenance: SourceProvenance::default(),
                },
            ),
            (
                "near_full_circle_ccw_arc",
                SceneGraphic::Arc {
                    id: String::from("a_full"),
                    layer: String::from("G"),
                    center: [10.0, 50.0],
                    radius: 20.0,
                    start_deg: 0.0,
                    end_deg: 359.999_999_5,
                    ccw: true,
                    stroke: tokens.primary_ink,
                    stroke_width: 1.0,
                    style: StrokeStyle::Solid,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Arc {
                    id: String::from("a_full"),
                    layer: String::from("G"),
                    center: [50.0, 50.0],
                    radius: 20.0,
                    start_deg: 0.0,
                    end_deg: 359.999_999_5,
                    ccw: true,
                    stroke: tokens.primary_ink,
                    stroke_width: 1.0,
                    style: StrokeStyle::Solid,
                    provenance: SourceProvenance::default(),
                },
            ),
            (
                "rotated_multiline_end_text",
                SceneGraphic::Text {
                    id: String::from("t_rot"),
                    layer: String::from("N"),
                    pos: [10.0, 10.0],
                    text: String::from("VERTICAL\nSTACKED"),
                    font_size: 10.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::End,
                    rotation_deg: 90.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Text {
                    id: String::from("t_rot"),
                    layer: String::from("N"),
                    pos: [50.0, 80.0],
                    text: String::from("VERTICAL\nSTACKED"),
                    font_size: 10.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::End,
                    rotation_deg: 90.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
            ),
        ];

        for (name, clip_g, ok_g) in probes {
            let clip_diags = lint_scene(&mk(clip_g));
            assert!(
                clip_diags
                    .iter()
                    .any(|d| d.code == DiagnosticCode::Clipping && d.severity == Severity::Error),
                "probe `{name}` must emit CLIPPING error: {clip_diags:?}"
            );
            let ok_diags = lint_scene(&mk(ok_g));
            assert!(
                ok_diags.is_empty(),
                "inward control `{name}` must lint clean: {ok_diags:?}"
            );
        }

        // Partial arc whose unused west quadrant crosses x < 0 stays clean.
        let partial_clean = mk(SceneGraphic::Arc {
            id: String::from("a_partial"),
            layer: String::from("G"),
            center: [10.0, 50.0],
            radius: 20.0,
            start_deg: -45.0,
            end_deg: 45.0,
            ccw: false,
            stroke: tokens.primary_ink,
            stroke_width: 1.0,
            style: StrokeStyle::Solid,
            provenance: SourceProvenance::default(),
        });
        assert!(
            lint_scene(&partial_clean).is_empty(),
            "partial right-side arc must not clip on unused west quadrant"
        );

        // F5 probes: white 2px text on white canvas -> CONTRAST Error + LEGIBILITY Warning.
        let low_contrast = mk(SceneGraphic::Text {
            id: String::from("t_white"),
            layer: String::from("N"),
            pos: [20.0, 50.0],
            text: String::from("Invisible"),
            font_size: 2.0,
            color: [255, 255, 255],
            anchor: TextAnchor::Start,
            rotation_deg: 0.0,
            monospace: false,
            provenance: SourceProvenance::default(),
        });
        let lc_diags = lint_scene(&low_contrast);
        assert!(lc_diags.iter().any(|d| d.code == DiagnosticCode::Contrast
            && d.severity == Severity::Error
            && d.target.as_deref() == Some("t_white")));
        assert!(lc_diags.iter().any(|d| d.code == DiagnosticCode::Legibility
            && d.severity == Severity::Warning
            && d.target.as_deref() == Some("t_white")));

        // White text inside a dark node checks against containing node fill and passes contrast.
        let mut dark_box = make_node(
            "dark_bg",
            NodeKind::Box,
            "Host",
            Rect2D::new(10.0, 10.0, 90.0, 90.0),
            None,
            tokens,
        );
        dark_box.fill = [15, 23, 42];
        dark_box.text_color = [255, 255, 255];
        let on_dark = Scene2D {
            nodes: vec![dark_box],
            graphics: vec![SceneGraphic::Text {
                id: String::from("t_on_dark"),
                layer: String::from("N"),
                pos: [20.0, 50.0],
                text: String::from("OK"),
                font_size: 12.0,
                color: [255, 255, 255],
                anchor: TextAnchor::Start,
                rotation_deg: 0.0,
                monospace: false,
                provenance: SourceProvenance::default(),
            }],
            ..mk(SceneGraphic::Line {
                id: String::from("unused"),
                layer: String::from("G"),
                p0: [10.0, 10.0],
                p1: [20.0, 10.0],
                stroke: tokens.primary_ink,
                stroke_width: 1.0,
                style: StrokeStyle::Solid,
                provenance: SourceProvenance::default(),
            })
        };
        assert!(
            lint_scene_with_fonts(&on_dark, None).is_empty(),
            "white text over dark node fill must pass contrast: {:?}",
            lint_scene_with_fonts(&on_dark, None)
        );

        // Both linear and radial dimension kinds enforce CONTRAST error + LEGIBILITY warning,
        // while inward dark controls stay clean.
        for (id, kind, p0, p1, offset) in [
            (
                "d_lin_acc",
                DimensionKind::Linear,
                [20.0, 50.0],
                [80.0, 50.0],
                -10.0,
            ),
            (
                "d_rad_acc",
                DimensionKind::Radial,
                [30.0, 50.0],
                [50.0, 50.0],
                10.0,
            ),
        ] {
            let bad_dim = mk(SceneGraphic::Dimension {
                label_ink: Default::default(),
                id: String::from(id),
                layer: String::from("D"),
                kind,
                p0,
                p1,
                offset,
                label: String::from("10 mm"),
                stroke: tokens.muted_ink,
                text_color: [255, 255, 255],
                font_size: 2.0,
                stroke_width: 1.0,
                provenance: SourceProvenance::default(),
            });
            let bad_diags = lint_scene(&bad_dim);
            assert!(
                bad_diags.iter().any(|d| d.code == DiagnosticCode::Contrast
                    && d.severity == Severity::Error
                    && d.target.as_deref() == Some(id)),
                "white {kind:?} dimension label must emit CONTRAST error: {bad_diags:?}"
            );
            assert!(
                bad_diags
                    .iter()
                    .any(|d| d.code == DiagnosticCode::Legibility
                        && d.severity == Severity::Warning
                        && d.target.as_deref() == Some(id)),
                "2px {kind:?} dimension label must emit LEGIBILITY warning: {bad_diags:?}"
            );

            let ok_dim = mk(SceneGraphic::Dimension {
                label_ink: Default::default(),
                id: String::from(id),
                layer: String::from("D"),
                kind,
                p0,
                p1,
                offset,
                label: String::from("10 mm"),
                stroke: tokens.muted_ink,
                text_color: tokens.primary_ink,
                font_size: 10.0,
                stroke_width: 1.0,
                provenance: SourceProvenance::default(),
            });
            assert!(
                lint_scene(&ok_dim).is_empty(),
                "dark 10px {kind:?} dimension control must lint clean"
            );
        }
    }

    #[test]
    fn lint_scene_with_injected_fonts_catches_diacritic_ink_clipping_and_matches_resvg_c2_f5() {
        // Runs in BOTH `default` and `--no-default-features` builds via explicitly injected slices.
        let fonts = crate::FontRegistry::from_slices([
            include_bytes!("../assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
            include_bytes!("../assets/fonts/IBMPlexSans-Medium.otf").as_slice(),
            include_bytes!("../assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
            include_bytes!("../assets/fonts/IBMPlexSans-Bold.otf").as_slice(),
            include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf").as_slice(),
        ]);
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);

        let mut db = usvg::fontdb::Database::new();
        for slice in fonts.slices() {
            db.load_font_data(slice.clone());
        }
        db.set_sans_serif_family("IBM Plex Sans");
        db.set_monospace_family("JetBrains Mono");
        let fontdb = std::sync::Arc::new(db);

        let cases: [([f64; 2], f64, bool); 4] = [
            ([50.0, 16.0], 0.0, true),
            ([50.0, 25.0], 0.0, false),
            ([84.0, 50.0], 90.0, true),
            ([75.0, 50.0], 90.0, false),
        ];

        for (pos, rotation_deg, expect_clip) in cases {
            let scene = Scene2D {
                units: String::from("px"),
                unit_scale: 1.0,
                world_origin: None,
                width: 100.0,
                height: 100.0,
                canvas_pad: 0.0,
                theme: ThemeId::CleanLight,
                title: None,
                nodes: Vec::new(),
                edges: Vec::new(),
                labels: Vec::new(),
                graphics: vec![SceneGraphic::Text {
                    id: String::from("note"),
                    layer: String::from("notes"),
                    pos,
                    text: String::from("\u{00C9}\nX"),
                    font_size: 20.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::Middle,
                    rotation_deg,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                }],
            };

            let diags = lint_scene_with_fonts(&scene, Some(&fonts));
            if expect_clip {
                let clip = diags
                    .iter()
                    .find(|d| {
                        d.code == DiagnosticCode::Clipping
                            && d.severity == Severity::Error
                            && d.target.as_deref() == Some("note")
                    })
                    .unwrap_or_else(|| {
                        panic!(
                            "expected CLIPPING targeted to `note` for pos={pos:?} rot={rotation_deg}: {diags:?}"
                        )
                    });
                assert!(
                    clip.location.as_ref().and_then(|l| l.bbox).is_some(),
                    "CLIPPING diagnostic must include exact ink bbox"
                );
            } else {
                assert!(
                    diags.is_empty(),
                    "expected clean lint for control pos={pos:?} rot={rotation_deg}, got {diags:?}"
                );
            }

            // Independent resvg raster verification in a transparent 120x120 pixmap translated by (10, 10)
            // (stripping the opaque canvas background rect so only graphic ink pixels have alpha > 0).
            let svg = render_svg(&scene);
            let bg_rect = format!(
                "  <rect x=\"0\" y=\"0\" width=\"100\" height=\"100\" fill=\"{}\"/>\n",
                hex_rgb(tokens.background)
            );
            assert!(svg.contains(&bg_rect));
            let transparent_svg = svg.replacen(&bg_rect, "", 1);
            let opt = usvg::Options {
                font_family: String::from("IBM Plex Sans"),
                fontdb: std::sync::Arc::clone(&fontdb),
                ..usvg::Options::default()
            };
            let tree = usvg::Tree::from_str(&transparent_svg, &opt).expect("usvg parses SVG");
            let mut pixmap = tiny_skia::Pixmap::new(120, 120).expect("120x120 pixmap");
            resvg::render(
                &tree,
                tiny_skia::Transform::from_translate(10.0, 10.0),
                &mut pixmap.as_mut(),
            );
            let mut outside_pixels = 0usize;
            for y in 0..120u32 {
                for x in 0..120u32 {
                    if !(10..110).contains(&x) || !(10..110).contains(&y) {
                        let px = pixmap.pixel(x, y).expect("pixel in bounds");
                        if px.alpha() > 0 {
                            outside_pixels += 1;
                        }
                    }
                }
            }
            if expect_clip {
                assert!(
                    outside_pixels > 0,
                    "expected painted ink outside canvas for pos={pos:?} rot={rotation_deg}, got 0"
                );
            } else {
                assert_eq!(
                    outside_pixels, 0,
                    "expected 0 painted ink pixels outside canvas for pos={pos:?} rot={rotation_deg}"
                );
            }
        }

        // Dimension labels also use exact shaped ink bounds (accented "É" clipping top edge).
        let dim_clip = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 100.0,
            height: 100.0,
            canvas_pad: 0.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![SceneGraphic::Dimension {
                label_ink: Default::default(),
                id: String::from("dim_accent"),
                layer: String::from("dims"),
                kind: DimensionKind::Linear,
                p0: [20.0, 20.0],
                p1: [80.0, 20.0],
                offset: 0.0,
                label: String::from("\u{00C9}"),
                stroke: tokens.muted_ink,
                text_color: tokens.primary_ink,
                font_size: 20.0,
                stroke_width: 1.0,
                provenance: SourceProvenance::default(),
            }],
        };
        let dim_diags = lint_scene_with_fonts(&dim_clip, Some(&fonts));
        assert!(
            dim_diags.iter().any(|d| d.code == DiagnosticCode::Clipping
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("dim_accent")),
            "dimension label with accented glyph overflowing top must emit CLIPPING: {dim_diags:?}"
        );

        // Whitespace-only text with injected fonts falls back cleanly without false origin bounds.
        let ws_scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 100.0,
            height: 100.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![SceneGraphic::Text {
                id: String::from("ws_note"),
                layer: String::from("notes"),
                pos: [50.0, 50.0],
                text: String::from("   "),
                font_size: 12.0,
                color: tokens.primary_ink,
                anchor: TextAnchor::Middle,
                rotation_deg: 0.0,
                monospace: false,
                provenance: SourceProvenance::default(),
            }],
        };
        assert!(
            lint_scene_with_fonts(&ws_scene, Some(&fonts)).is_empty(),
            "inward whitespace-only text must lint clean via fallback"
        );
    }

    #[test]
    fn dxf_mtext_baseline_projection_spacing_and_extents_c3() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);

        #[derive(Debug)]
        struct ParsedMtext {
            section: String,
            x: f64,
            y: f64,
            height: f64,
            attachment: i64,
            rotation: f64,
            spacing_style: Option<i64>,
            spacing_factor: Option<f64>,
            text: String,
        }

        let parse_mtexts = |dxf: &str| -> Vec<ParsedMtext> {
            let lines: Vec<&str> = dxf.lines().collect();
            let pairs: Vec<(i32, &str)> = lines
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[c, v]| (c.trim().parse::<i32>().expect("group code"), v))
                .collect();

            let mut section = String::new();
            let mut expect_sec = false;
            let mut out = Vec::new();
            let mut cur: Option<ParsedMtext> = None;

            for (code, val) in pairs {
                if expect_sec && code == 2 {
                    section = val.trim().to_owned();
                    expect_sec = false;
                    continue;
                }
                if code == 0 {
                    if let Some(m) = cur.take() {
                        out.push(m);
                    }
                    if val == "SECTION" {
                        expect_sec = true;
                    } else if val == "MTEXT" {
                        cur = Some(ParsedMtext {
                            section: section.clone(),
                            x: f64::NAN,
                            y: f64::NAN,
                            height: f64::NAN,
                            attachment: 0,
                            rotation: f64::NAN,
                            spacing_style: None,
                            spacing_factor: None,
                            text: String::new(),
                        });
                    }
                    continue;
                }
                if let Some(m) = cur.as_mut() {
                    match code {
                        10 => m.x = val.trim().parse().expect("10"),
                        20 => m.y = val.trim().parse().expect("20"),
                        40 => m.height = val.trim().parse().expect("40"),
                        71 => m.attachment = val.trim().parse().expect("71"),
                        50 => m.rotation = val.trim().parse().expect("50"),
                        73 => m.spacing_style = Some(val.trim().parse().expect("73")),
                        44 => m.spacing_factor = Some(val.trim().parse().expect("44")),
                        3 | 1 => m.text.push_str(val),
                        _ => {}
                    }
                }
            }
            if let Some(m) = cur {
                out.push(m);
            }
            out
        };

        // 1. Equivalent of `pack("figure") a=box("Line1\nLine2", sublabel="Bore 10 mm")`:
        //    height=118.46, node rect [20, 20, 180, 98.46] -> cy = 59.23, font_size = 12.0, sub_size = 10.2.
        //    label_lh = 15.6, label_h = 31.2, sub_lh = 13.26, gap = 2.0, total = 46.46 -> top_y = 36.0.
        //    SVG baselines: Line1 = 48.0, Line2 = 63.6, sublabel = 79.4 -> DXF Y: 70.46, 54.86, 39.06.
        let mut fig_box = make_node(
            "a",
            NodeKind::Box,
            "Line1\nLine2",
            Rect2D::new(20.0, 20.0, 180.0, 98.46),
            None,
            tokens,
        );
        fig_box.font_size = 12.0;
        fig_box.sublabel = Some(String::from("Bore 10 mm"));
        let long_single = "L".repeat(280);
        let fig_scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 220.0,
            height: 118.46,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![fig_box],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![
                // Rotated 90 deg SVG (DXF rot = 270 deg, sin=-1, cos=0 => insert = [x + h, y]).
                SceneGraphic::Text {
                    id: String::from("t_rot90"),
                    layer: String::from("NOTES"),
                    pos: [50.0, 68.46], // world (50.0, 50.0)
                    text: String::from("Rot1\nRot2"),
                    font_size: 10.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::Start,
                    rotation_deg: 90.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
                // Rotated 35 deg SVG (DXF rot = -35 deg).
                SceneGraphic::Text {
                    id: String::from("t_rot35"),
                    layer: String::from("NOTES"),
                    pos: [120.0, 68.46], // world (120.0, 50.0)
                    text: String::from("Ang1\nAng2"),
                    font_size: 10.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::Middle,
                    rotation_deg: 35.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
                // Promoted long single-line string (> 255 chars).
                SceneGraphic::Text {
                    id: String::from("t_long_single"),
                    layer: String::from("NOTES"),
                    pos: [30.0, 18.46], // world (30.0, 100.0)
                    text: long_single.clone(),
                    font_size: 10.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::Start,
                    rotation_deg: 0.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
                // Multiline dimension picture inside *D0 block.
                SceneGraphic::Dimension {
                    label_ink: Default::default(),
                    id: String::from("d_multi"),
                    layer: String::from("DIMS"),
                    kind: DimensionKind::Linear,
                    p0: [40.0, 100.0],
                    p1: [160.0, 100.0],
                    offset: -10.0,
                    label: String::from("120.0 mm\n+/- 0.1"),
                    stroke: tokens.muted_ink,
                    text_color: tokens.primary_ink,
                    font_size: 10.0,
                    stroke_width: 1.0,
                    provenance: SourceProvenance::default(),
                },
                // Near-top MTEXT whose projected insert exceeds canvas height (118.46 -> 125.0).
                SceneGraphic::Text {
                    id: String::from("t_ext"),
                    layer: String::from("NOTES"),
                    pos: [20.0, 5.46], // world y = 113.0, height = 12.0 => insert y = 125.0
                    text: String::from("Top1\nTop2"),
                    font_size: 12.0,
                    color: tokens.primary_ink,
                    anchor: TextAnchor::Start,
                    rotation_deg: 0.0,
                    monospace: false,
                    provenance: SourceProvenance::default(),
                },
            ],
        };

        let dxf = render_dxf(&fig_scene).expect("render_dxf succeeds");
        parse_dxf_summary(&dxf).expect("parse_dxf_summary succeeds");
        let mtexts = parse_mtexts(&dxf);
        assert_eq!(mtexts.len(), 6, "expected 6 MTEXT entities: {mtexts:?}");

        // Check box title MTEXT: baseline Y = 70.46, height = 12.0 => insert Y = 82.46, 73=2, 44=0.78.
        let title = mtexts
            .iter()
            .find(|m| m.text == "Line1\\PLine2")
            .expect("title MTEXT");
        assert_eq!(title.section, "ENTITIES");
        assert_eq!(title.attachment, 2);
        assert_eq!(title.spacing_style, Some(2));
        assert_eq!(title.spacing_factor, Some(0.78));
        assert!((title.x - 100.0).abs() < 1e-5);
        assert!((title.y - 82.46).abs() < 1e-5, "got {}", title.y);
        let line1_baseline = title.y - title.height;
        let line2_baseline = line1_baseline - title.height * 1.3;
        assert!((line1_baseline - 70.46).abs() < 1e-5);
        assert!((line2_baseline - 54.86).abs() < 1e-5);
        assert!(
            line2_baseline > 39.06 + 10.0,
            "Line 2 ({line2_baseline}) must sit strictly above sublabel (39.06)"
        );

        // Check rotated 90 deg MTEXT: world baseline (50, 50), dxf_rot=-90 => insert = (60, 50).
        let rot90 = mtexts
            .iter()
            .find(|m| m.text == "Rot1\\PRot2")
            .expect("rot90 MTEXT");
        assert_eq!(rot90.attachment, 1);
        assert_eq!(rot90.spacing_style, Some(2));
        assert_eq!(rot90.spacing_factor, Some(0.78));
        assert!((rot90.x - 60.0).abs() < 1e-5, "got {}", rot90.x);
        assert!((rot90.y - 50.0).abs() < 1e-5, "got {}", rot90.y);
        assert!((rot90.rotation - 270.0).abs() < 1e-5);

        // Check rotated 35 deg MTEXT: world baseline (120, 50), dxf_rot=-35 deg.
        let rot35 = mtexts
            .iter()
            .find(|m| m.text == "Ang1\\PAng2")
            .expect("rot35 MTEXT");
        let rad35 = (-35.0_f64).to_radians();
        assert!((rot35.x - (120.0 - rad35.sin() * 10.0)).abs() < 1e-5);
        assert!((rot35.y - (50.0 + rad35.cos() * 10.0)).abs() < 1e-5);
        assert_eq!(rot35.spacing_style, Some(2));
        assert_eq!(rot35.spacing_factor, Some(0.78));

        // Check promoted long single-line MTEXT: world baseline (30, 100), height=10 => insert (30, 110).
        let long_m = mtexts
            .iter()
            .find(|m| m.text == long_single)
            .expect("promoted long single-line MTEXT");
        assert_eq!(long_m.attachment, 1);
        assert_eq!(long_m.spacing_style, Some(2));
        assert_eq!(long_m.spacing_factor, Some(0.78));
        assert!((long_m.x - 30.0).abs() < 1e-5);
        assert!((long_m.y - 110.0).abs() < 1e-5);

        // Check multiline dimension picture inside BLOCKS (*D0):
        // Both lines clear the shaft at y=90. Top attachment adds one text height
        // to the projected first baseline (world Y points up).
        let dim_m = mtexts
            .iter()
            .find(|m| m.text == "120.0 mm\\P+/- 0.1")
            .expect("multiline dimension MTEXT in BLOCKS");
        assert_eq!(dim_m.section, "BLOCKS");
        assert_eq!(dim_m.attachment, 2);
        assert_eq!(dim_m.spacing_style, Some(2));
        assert_eq!(dim_m.spacing_factor, Some(0.78));
        assert!((dim_m.x - 100.0).abs() < 1e-5);
        let geom = fig_scene
            .graphics
            .iter()
            .find_map(crate::compute_dimension_geometry)
            .expect("dimension layout");
        assert_eq!(geom.text_ink.len(), 2);
        assert!(geom.text_ink.iter().flatten().all(|p| p[1] < 89.5));
        assert!(
            (dim_m.y - (118.46 - geom.text_pos[1] + 10.0)).abs() < 1e-5,
            "got {}",
            dim_m.y
        );

        // Check $EXTMAX includes projected MTEXT insert y = 125.0 (> canvas height 118.46).
        assert!(
            dxf.contains("$EXTMAX\n10\n220.0\n20\n125.0\n"),
            "$EXTMAX must include projected MTEXT insert y=125.0:\n{}",
            dxf.lines().take(40).collect::<Vec<_>>().join("\n")
        );

        // Check overflow guard on projected MTEXT insert point.
        let overflow_mtext = Scene2D {
            units: String::from("mm"),
            unit_scale: 1e-100,
            world_origin: None,
            width: 100.0,
            height: 100.0,
            canvas_pad: 0.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![SceneGraphic::Text {
                id: String::from("t_ovf"),
                layer: String::from("NOTES"),
                pos: [0.0, -1e208], // world y = (100 - (-1e208)) / 1e-100 = 1e308
                text: String::from("A\nB"),
                font_size: 1e208, // world h = 1e308 => insert y = 2e308 => +inf
                color: tokens.primary_ink,
                anchor: TextAnchor::Start,
                rotation_deg: 0.0,
                monospace: false,
                provenance: SourceProvenance::default(),
            }],
        };
        assert!(matches!(
            render_dxf(&overflow_mtext),
            Err(crate::RenderError::InvalidScene(_))
        ));
    }

    #[cfg(feature = "bundled-fonts")]
    #[test]
    fn lint_scene_with_bundled_fonts_matches_usvg_text_extents() {
        let fonts = crate::FontRegistry::bundled();
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let scene = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 100.0,
            height: 100.0,
            canvas_pad: 0.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![SceneGraphic::Text {
                id: String::from("t_usvg"),
                layer: String::from("N"),
                pos: [99.0, 50.0],
                text: String::from("MACHINE"),
                font_size: 10.0,
                color: tokens.primary_ink,
                anchor: TextAnchor::Start,
                rotation_deg: 0.0,
                monospace: false,
                provenance: SourceProvenance::default(),
            }],
        };

        let diags = lint_scene_with_fonts(&scene, Some(&fonts));
        let clip = diags
            .iter()
            .find(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("t_usvg"))
            .expect("bundled-font lint catches text overflow");
        let lint_right = clip
            .location
            .as_ref()
            .and_then(|l| l.bbox)
            .expect("bbox present")[2];

        let mut db = usvg::fontdb::Database::new();
        for slice in fonts.slices() {
            db.load_font_data(slice.clone());
        }
        db.set_sans_serif_family("IBM Plex Sans");
        db.set_monospace_family("JetBrains Mono");
        let opt = usvg::Options {
            font_family: String::from("IBM Plex Sans"),
            fontdb: std::sync::Arc::new(db),
            ..usvg::Options::default()
        };
        let tree = usvg::Tree::from_str(&render_svg(&scene), &opt).expect("usvg parses SVG");
        let usvg_right = f64::from(tree.root().abs_stroke_bounding_box().right());
        assert!(
            (lint_right - usvg_right).abs() < 4.0,
            "lint right bound ({lint_right:.2}) should agree closely with usvg ({usvg_right:.2})"
        );
    }

    #[test]
    fn empty_label_scope_and_container_styling_c8_c9() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);

        // Legacy empty-title nodes (box("", font_size=1) and zone(" ", font_size=1)) must still warn.
        for (kind, text) in [(NodeKind::Box, ""), (NodeKind::Zone, " ")] {
            let mut n = make_node(
                "n_empty",
                kind,
                text,
                Rect2D::new(20.0, 20.0, 120.0, 80.0),
                None,
                tokens,
            );
            n.font_size = 1.0;
            let s = Scene2D {
                units: String::from("px"),
                unit_scale: 1.0,
                world_origin: None,
                width: 200.0,
                height: 120.0,
                canvas_pad: 10.0,
                theme: ThemeId::CleanLight,
                title: None,
                nodes: vec![n],
                edges: Vec::new(),
                labels: Vec::new(),
                graphics: Vec::new(),
            };
            let diags = lint_scene(&s);
            assert!(
                diags.iter().any(
                    |d| d.code == DiagnosticCode::Legibility && d.severity == Severity::Warning
                ),
                "legacy empty-title {kind:?} with font_size=1 must still emit LEGIBILITY warning: {diags:?}"
            );
        }

        // Unlabeled Wall and Projection stay clean with valid font_size, but fail invalid font_size <= 0.
        for kind in [NodeKind::Wall, NodeKind::Projection] {
            let valid_n = make_node(
                "n_ok",
                kind,
                "",
                Rect2D::new(20.0, 20.0, 120.0, 40.0),
                None,
                tokens,
            );
            let s_ok = Scene2D {
                units: String::from("px"),
                unit_scale: 1.0,
                world_origin: None,
                width: 200.0,
                height: 120.0,
                canvas_pad: 10.0,
                theme: ThemeId::CleanLight,
                title: None,
                nodes: vec![valid_n.clone()],
                edges: Vec::new(),
                labels: Vec::new(),
                graphics: Vec::new(),
            };
            assert!(
                lint_scene(&s_ok).is_empty(),
                "unlabeled {kind:?} should be clean"
            );

            let mut bad_fs = valid_n;
            bad_fs.font_size = 0.0;
            let s_bad = Scene2D {
                nodes: vec![bad_fs],
                ..s_ok
            };
            assert!(
                lint_scene(&s_bad)
                    .iter()
                    .any(|d| d.code == DiagnosticCode::Legibility && d.severity == Severity::Error),
                "unlabeled {kind:?} with font_size=0 must still fail Legibility"
            );
        }

        // Default dashed flags: only Group and Zone default to dashed.
        assert!(NodeKind::Group.default_dashed());
        assert!(NodeKind::Zone.default_dashed());
        for solid_container in [
            NodeKind::Room,
            NodeKind::Corridor,
            NodeKind::Screen,
            NodeKind::Modal,
        ] {
            assert!(
                !solid_container.default_dashed(),
                "{solid_container:?} must default to solid border"
            );
        }

        // Corridor gets dedicated solid architectural framing (and honors dashed override).
        let corridor = make_node(
            "c_main",
            NodeKind::Corridor,
            "Main Hall",
            Rect2D::new(20.0, 20.0, 220.0, 100.0),
            None,
            tokens,
        );
        let mut corridor_dashed = corridor.clone();
        corridor_dashed.id = String::from("c_dash");
        corridor_dashed.rect = Rect2D::new(240.0, 20.0, 360.0, 100.0);
        corridor_dashed.dashed = true;

        let s_corr = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 400.0,
            height: 140.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![corridor, corridor_dashed],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let svg = render_svg(&s_corr);
        let main_group = svg
            .split("data-sculta-id=\"c_main\"")
            .nth(1)
            .and_then(|r| r.split("</g>").next())
            .expect("c_main group exists");
        assert!(
            !main_group.contains("stroke-dasharray"),
            "default Corridor must be solid, not dashed: {main_group}"
        );
        assert_eq!(
            main_group.matches("<rect").count(),
            2,
            "Corridor must emit dedicated outer + inner architectural frame rects: {main_group}"
        );
        let dash_group = svg
            .split("data-sculta-id=\"c_dash\"")
            .nth(1)
            .and_then(|r| r.split("</g>").next())
            .expect("c_dash group exists");
        assert!(
            dash_group.contains("stroke-dasharray=\"6 4\""),
            "Corridor must honor explicit dashed=true override: {dash_group}"
        );
    }

    fn dxf_pairs(dxf: &str) -> Vec<(i32, String)> {
        let lines: Vec<&str> = dxf.trim_end_matches('\n').split('\n').collect();
        lines
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                (
                    c[0].trim().parse::<i32>().expect("group code"),
                    c[1].to_owned(),
                )
            })
            .collect()
    }

    fn header_extents(dxf: &str) -> ([f64; 2], [f64; 2]) {
        let pairs = dxf_pairs(dxf);
        let mut extmin = [f64::NAN; 2];
        let mut extmax = [f64::NAN; 2];
        let mut var = "";
        for (code, val) in &pairs {
            if *code == 0 && val == "ENDSEC" {
                break;
            }
            if *code == 9 {
                var = val.as_str();
            } else if var == "$EXTMIN" && *code == 10 {
                extmin[0] = val.parse().expect("extmin x");
            } else if var == "$EXTMIN" && *code == 20 {
                extmin[1] = val.parse().expect("extmin y");
            } else if var == "$EXTMAX" && *code == 10 {
                extmax[0] = val.parse().expect("extmax x");
            } else if var == "$EXTMAX" && *code == 20 {
                extmax[1] = val.parse().expect("extmax y");
            }
        }
        (extmin, extmax)
    }

    #[test]
    fn world_origin_dxf_roundtrip_scales_negative_empty_and_none_byte_identical() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);

        // 1. world_origin: None omits JSON key and leaves DXF identical to explicit [0, 0].
        let base = clean_sample_scene(ThemeId::CleanLight);
        let base_json = serde_json::to_string(&base).expect("serialize base");
        assert!(
            !base_json.contains("world_origin"),
            "world_origin: None must be omitted from JSON"
        );
        let dxf_none = render_dxf(&base).expect("dxf none");
        let mut explicit_zero = base;
        explicit_zero.world_origin = Some([0.0, 0.0]);
        let dxf_zero = render_dxf(&explicit_zero).expect("dxf zero");
        assert_eq!(dxf_none, dxf_zero);

        // 2. Round-trip exact physical coords at 1:1, 1:2, and 2:1 including negative coords.
        let base_px_per_mm = 96.0 / 25.4;
        for (scale_factor, ox, oy, hole_w, neg_pt) in [
            (1.0_f64, 35.0_f64, 35.0_f64, [25.0, 30.0], [-10.0, -5.0]),
            (0.5_f64, 70.0_f64, 70.0_f64, [25.0, 30.0], [-15.0, -20.0]),
            (2.0_f64, 17.5_f64, 17.5_f64, [25.0, 30.0], [-5.0, -2.5]),
        ] {
            let unit_scale = base_px_per_mm * scale_factor;
            let world_w = 297.0 / scale_factor;
            let world_h = 210.0 / scale_factor;
            let scene_w = world_w * unit_scale;
            let scene_h = world_h * unit_scale;
            let to_render =
                |w: [f64; 2]| [(w[0] + ox) * unit_scale, scene_h - (w[1] + oy) * unit_scale];

            let scene = Scene2D {
                units: String::from("mm"),
                unit_scale,
                world_origin: Some([ox, oy]),
                width: scene_w,
                height: scene_h,
                canvas_pad: 10.0,
                theme: ThemeId::CleanLight,
                title: None,
                nodes: Vec::new(),
                edges: Vec::new(),
                labels: Vec::new(),
                graphics: vec![
                    SceneGraphic::Circle {
                        id: String::from("g_bore"),
                        layer: String::from("HOLES"),
                        center: to_render(hole_w),
                        radius: 6.0 * unit_scale,
                        stroke: tokens.primary_ink,
                        fill: None,
                        stroke_width: 1.5,
                        style: StrokeStyle::Solid,
                        provenance: SourceProvenance::default(),
                    },
                    SceneGraphic::Line {
                        id: String::from("g_neg"),
                        layer: String::from("GEOM"),
                        p0: to_render(neg_pt),
                        p1: to_render([100.0, 0.0]),
                        stroke: tokens.primary_ink,
                        stroke_width: 1.5,
                        style: StrokeStyle::Solid,
                        provenance: SourceProvenance::default(),
                    },
                ],
            };
            let diags = lint_scene(&scene);
            assert!(
                diags.iter().all(|d| d.severity != Severity::Error),
                "scale={scale_factor} expected clean lint, got {diags:?}"
            );

            let dxf = render_dxf(&scene).expect("render dxf");
            let summary = parse_dxf_summary(&dxf).expect("valid dxf");
            assert_eq!(summary.insunits, 4);
            assert_eq!(summary.entity_counts.get("CIRCLE"), Some(&1));
            assert_eq!(summary.entity_counts.get("LINE"), Some(&1));

            // Parse exact CIRCLE center and LINE endpoints from ENTITIES.
            let pairs = dxf_pairs(&dxf);
            let mut in_entities = false;
            let mut ent = "";
            let mut circ = [f64::NAN; 3];
            let mut line = [f64::NAN; 4];
            for (code, val) in &pairs {
                if *code == 2 && val == "ENTITIES" {
                    in_entities = true;
                    continue;
                }
                if !in_entities {
                    continue;
                }
                if *code == 0 {
                    ent = val.as_str();
                    if ent == "ENDSEC" {
                        break;
                    }
                    continue;
                }
                if ent == "CIRCLE" {
                    match *code {
                        10 => circ[0] = val.parse().expect("cx"),
                        20 => circ[1] = val.parse().expect("cy"),
                        40 => circ[2] = val.parse().expect("r"),
                        _ => {}
                    }
                } else if ent == "LINE" {
                    match *code {
                        10 => line[0] = val.parse().expect("x0"),
                        20 => line[1] = val.parse().expect("y0"),
                        11 => line[2] = val.parse().expect("x1"),
                        21 => line[3] = val.parse().expect("y1"),
                        _ => {}
                    }
                }
            }
            assert!(
                (circ[0] - hole_w[0]).abs() < 1e-4,
                "scale={scale_factor} cx={}",
                circ[0]
            );
            assert!(
                (circ[1] - hole_w[1]).abs() < 1e-4,
                "scale={scale_factor} cy={}",
                circ[1]
            );
            assert!(
                (circ[2] - 6.0).abs() < 1e-4,
                "scale={scale_factor} r={}",
                circ[2]
            );
            assert!(
                (line[0] - neg_pt[0]).abs() < 1e-4,
                "scale={scale_factor} x0={}",
                line[0]
            );
            assert!(
                (line[1] - neg_pt[1]).abs() < 1e-4,
                "scale={scale_factor} y0={}",
                line[1]
            );
            assert!(
                (line[2] - 100.0).abs() < 1e-4,
                "scale={scale_factor} x1={}",
                line[2]
            );
            assert!(
                (line[3] - 0.0).abs() < 1e-4,
                "scale={scale_factor} y1={}",
                line[3]
            );
        }

        // 3. Empty scene extents respect world_origin.
        let empty = Scene2D {
            units: String::from("mm"),
            unit_scale: 2.0,
            world_origin: Some([35.0, 20.0]),
            width: 400.0,  // 200 mm
            height: 200.0, // 100 mm
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let empty_dxf = render_dxf(&empty).expect("empty shifted dxf");
        let (extmin, extmax) = header_extents(&empty_dxf);
        assert!((extmin[0] - (-35.0)).abs() < 1e-5);
        assert!((extmin[1] - (-20.0)).abs() < 1e-5);
        assert!((extmax[0] - 165.0).abs() < 1e-5);
        assert!((extmax[1] - 80.0).abs() < 1e-5);

        // 4. Non-finite world_origin rejected by both DXF and lint.
        let mut bad_origin = empty;
        bad_origin.world_origin = Some([f64::NAN, 10.0]);
        assert!(matches!(
            render_dxf(&bad_origin),
            Err(crate::RenderError::InvalidScene(_))
        ));
        let bad_diags = lint_scene(&bad_origin);
        assert!(bad_diags.iter().any(|d| {
            d.code == DiagnosticCode::Clipping
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("canvas")
        }));
    }

    #[test]
    fn dimension_kind_diameter_svg_dxf_and_clean_lint() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let scale = 4.0_f64; // 4 px/mm
        let r_mm = 6.0_f64;
        let cx_px = 160.0_f64;
        let cy_px = 120.0_f64;
        let r_px = r_mm * scale;
        let diag = std::f64::consts::FRAC_1_SQRT_2;
        // Opposite circumference points at 225° and 45° (Y-up) => (-diag, +diag) and (+diag, -diag) in Y-down.
        let p0 = [cx_px - r_px * diag, cy_px + r_px * diag];
        let p1 = [cx_px + r_px * diag, cy_px - r_px * diag];

        let scene = Scene2D {
            units: String::from("mm"),
            unit_scale: scale,
            world_origin: Some([10.0, 10.0]),
            width: 360.0,
            height: 240.0,
            canvas_pad: 12.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![
                SceneGraphic::Circle {
                    id: String::from("g_hole"),
                    layer: String::from("HOLES"),
                    center: [cx_px, cy_px],
                    radius: r_px,
                    stroke: tokens.primary_ink,
                    fill: None,
                    stroke_width: 1.5,
                    style: StrokeStyle::Solid,
                    provenance: SourceProvenance::default(),
                },
                SceneGraphic::Dimension {
                    label_ink: Default::default(),
                    id: String::from("g_diam"),
                    layer: String::from("DIMENSIONS"),
                    kind: DimensionKind::Diameter,
                    p0,
                    p1,
                    offset: 18.0,
                    label: String::from("Ø12.0"),
                    stroke: tokens.edge_stroke,
                    text_color: tokens.primary_ink,
                    font_size: 10.0,
                    stroke_width: 1.0,
                    provenance: SourceProvenance::default(),
                },
            ],
        };

        let diags = lint_scene(&scene);
        assert!(
            diags.is_empty(),
            "diameter scene must lint clean: {diags:?}"
        );

        let svg = render_svg(&scene);
        assert!(svg.contains("data-role=\"dimension-diameter\""));
        assert!(svg.contains("Ø12.0"));
        // Two opposing arrowhead wedge polygons.
        let dim_block = svg
            .split("data-role=\"dimension-diameter\"")
            .nth(1)
            .and_then(|s| s.split("</g>").next())
            .expect("diameter group");
        assert_eq!(dim_block.matches("<polygon").count(), 2);

        let dxf = render_dxf(&scene).expect("diameter DXF");
        let summary = parse_dxf_summary(&dxf).expect("valid diameter DXF");
        assert_eq!(summary.entity_counts.get("DIMENSION"), Some(&1));
        assert!(summary.blocks.contains("*D0"));

        let pairs = dxf_pairs(&dxf);
        let dim_start = pairs
            .iter()
            .position(|(c, v)| *c == 0 && v == "DIMENSION")
            .expect("DIMENSION entity");
        let dim_slice = &pairs[dim_start..];
        let dim_end = dim_slice
            .iter()
            .skip(1)
            .position(|(c, _)| *c == 0)
            .map_or(dim_slice.len(), |idx| idx + 1);
        let dim_pairs = &dim_slice[..dim_end];

        assert!(dim_pairs.iter().any(|(c, v)| *c == 70 && v == "35"));
        assert!(
            dim_pairs
                .iter()
                .any(|(c, v)| *c == 100 && v == "AcDbDiametricDimension")
        );
        let g42: f64 = dim_pairs
            .iter()
            .find(|(c, _)| *c == 42)
            .expect("group 42")
            .1
            .parse()
            .expect("float 42");
        assert!((g42 - 12.0).abs() < 1e-4, "expected 42=12.0, got {g42}");

        // Also verify downward-pointing leader (uy > 0) and zero-leader (offset = 0) lint cleanly.
        for (dp0, dp1, off) in [
            ([160.0, 96.0], [160.0, 144.0], 16.0),
            ([136.0, 120.0], [184.0, 120.0], 0.0),
        ] {
            let mut s2 = scene.clone();
            s2.graphics = vec![SceneGraphic::Dimension {
                label_ink: Default::default(),
                id: String::from("g_diam_angle"),
                layer: String::from("DIMENSIONS"),
                kind: DimensionKind::Diameter,
                p0: dp0,
                p1: dp1,
                offset: off,
                label: String::from("Ø12.0"),
                stroke: tokens.edge_stroke,
                text_color: tokens.primary_ink,
                font_size: 10.0,
                stroke_width: 1.0,
                provenance: SourceProvenance::default(),
            }];
            let d2 = lint_scene(&s2);
            assert!(d2.is_empty(), "diameter off={off} must lint clean: {d2:?}");
            let dxf2 = render_dxf(&s2).expect("diameter dxf");
            assert!(parse_dxf_summary(&dxf2).is_ok());
        }
    }

    #[test]
    fn measure_graphic_ink_bounds_covers_dimensions_multiline_rotated_text_and_strokes() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        #[cfg(feature = "bundled-fonts")]
        let bundled = crate::FontRegistry::bundled();
        #[cfg(feature = "bundled-fonts")]
        let fonts_opt = Some(&bundled);
        #[cfg(not(feature = "bundled-fonts"))]
        let fonts_opt: Option<&crate::FontRegistry> = None;

        // 1. Stroked Line and Circle include stroke half-width.
        let line = SceneGraphic::Line {
            id: String::from("l1"),
            layer: String::from("GEOM"),
            p0: [10.0, 20.0],
            p1: [50.0, 20.0],
            stroke: tokens.primary_ink,
            stroke_width: 4.0,
            style: StrokeStyle::Solid,
            provenance: SourceProvenance::default(),
        };
        let lb = measure_graphic_ink_bounds(&line, "mm", fonts_opt).expect("line bounds");
        assert!((lb.x0 - 8.0).abs() < 1e-6);
        assert!((lb.y0 - 18.0).abs() < 1e-6);
        assert!((lb.x1 - 52.0).abs() < 1e-6);
        assert!((lb.y1 - 22.0).abs() < 1e-6);

        let circle = SceneGraphic::Circle {
            id: String::from("c1"),
            layer: String::from("HOLES"),
            center: [30.0, 40.0],
            radius: 10.0,
            stroke: tokens.primary_ink,
            fill: None,
            stroke_width: 2.0,
            style: StrokeStyle::Solid,
            provenance: SourceProvenance::default(),
        };
        let cb = measure_graphic_ink_bounds(&circle, "mm", fonts_opt).expect("circle bounds");
        assert!((cb.x0 - 19.0).abs() < 1e-6 && (cb.x1 - 41.0).abs() < 1e-6);
        assert!((cb.y0 - 29.0).abs() < 1e-6 && (cb.y1 - 51.0).abs() < 1e-6);

        // 2. Linear, Radial, and Diameter dimensions include text ink beyond raw endpoints.
        for (kind, p0, p1, offset, label) in [
            (
                DimensionKind::Linear,
                [100.0, 50.0],
                [100.0, 250.0],
                20.0,
                "Nominal height 200.0 mm",
            ),
            (
                DimensionKind::Radial,
                [100.0, 100.0],
                [120.0, 100.0],
                15.0,
                "R20.0 H7",
            ),
            (
                DimensionKind::Diameter,
                [80.0, 100.0],
                [120.0, 100.0],
                15.0,
                "Through hole Ø40.0 H7",
            ),
        ] {
            let dim = SceneGraphic::Dimension {
                label_ink: Default::default(),
                id: String::from("d1"),
                layer: String::from("DIMENSIONS"),
                kind,
                p0,
                p1,
                offset,
                label: String::from(label),
                stroke: tokens.edge_stroke,
                text_color: tokens.primary_ink,
                font_size: 11.0,
                stroke_width: 1.0,
                provenance: SourceProvenance::default(),
            };
            let db = measure_graphic_ink_bounds(&dim, "mm", fonts_opt).expect("dim bounds");
            let raw_max_x = p0[0].max(p1[0]);
            assert!(
                if kind == DimensionKind::Linear {
                    db.x0 < p0[0] - offset - 10.0 && db.x1 < raw_max_x + 1.0
                } else {
                    db.x1 > raw_max_x + 15.0
                },
                "{kind:?} bounds must include wide text ink: {db:?}"
            );
        }

        // 3. Multiline and rotated Text bounds expand vertically/horizontally accurately.
        let multi_txt = SceneGraphic::Text {
            id: String::from("t_multi"),
            layer: String::from("NOTES"),
            pos: [50.0, 50.0],
            text: String::from("Line One\nLine Two\nLine Three"),
            font_size: 12.0,
            color: tokens.primary_ink,
            anchor: TextAnchor::Start,
            rotation_deg: 0.0,
            monospace: false,
            provenance: SourceProvenance::default(),
        };
        let mb = measure_graphic_ink_bounds(&multi_txt, "px", fonts_opt).expect("multiline bounds");
        assert!(mb.height() > 28.0, "3 lines at 12px must be tall: {mb:?}");
        assert!(mb.width() > 35.0, "text width must be positive: {mb:?}");

        let rot_txt = SceneGraphic::Text {
            id: String::from("t_rot"),
            layer: String::from("NOTES"),
            pos: [50.0, 50.0],
            text: String::from("VERTICAL LABEL"),
            font_size: 12.0,
            color: tokens.primary_ink,
            anchor: TextAnchor::Start,
            rotation_deg: 90.0,
            monospace: false,
            provenance: SourceProvenance::default(),
        };
        let rb = measure_graphic_ink_bounds(&rot_txt, "px", fonts_opt).expect("rotated bounds");
        assert!(
            rb.height() > rb.width() * 2.0,
            "90-deg rotated text should be taller than wide: {rb:?}"
        );

        // 4. Degenerate / non-finite graphics return None.
        let bad_dim = SceneGraphic::Dimension {
            label_ink: Default::default(),
            id: String::from("d_bad"),
            layer: String::from("DIMENSIONS"),
            kind: DimensionKind::Diameter,
            p0: [10.0, 10.0],
            p1: [10.0, 10.0],
            offset: 10.0,
            label: String::from("Ø0"),
            stroke: tokens.edge_stroke,
            text_color: tokens.primary_ink,
            font_size: 10.0,
            stroke_width: 1.0,
            provenance: SourceProvenance::default(),
        };
        assert_eq!(measure_graphic_ink_bounds(&bad_dim, "mm", fonts_opt), None);

        let bad_line = SceneGraphic::Line {
            id: String::from("l_nan"),
            layer: String::from("GEOM"),
            p0: [f64::NAN, 0.0],
            p1: [10.0, 0.0],
            stroke: tokens.primary_ink,
            stroke_width: 1.0,
            style: StrokeStyle::Solid,
            provenance: SourceProvenance::default(),
        };
        assert_eq!(measure_graphic_ink_bounds(&bad_line, "mm", fonts_opt), None);
    }

    #[test]
    fn f13_universal_clipping_reports_world_units_across_nodes_edges_graphics_and_labels() {
        let tokens = ThemeTokens::for_theme(ThemeId::CleanLight);
        let scale = 4.0_f64; // e.g., 4 render px per 1 mm

        let node = make_node(
            "n_out",
            NodeKind::Node,
            "N",
            Rect2D::new(40.0, 40.0, 420.0, 120.0), // exceeds inner.x1 = 380 by 40 px = 10 mm
            None,
            tokens,
        );
        let edge = SceneEdge {
            id: String::from("e_out"),
            source_id: String::from("a"),
            source_port: String::from("east"),
            target_id: String::from("b"),
            target_port: String::from("west"),
            points: vec![[40.0, 100.0], [440.0, 100.0]], // exceeds inner.x1 = 380 by 60 px = 15 mm
            label: None,
            label_rect: None,
            role: EdgeRole::Flow,
            style: StrokeStyle::Solid,
            bidirectional: false,
            stroke: tokens.edge_stroke,
            provenance: SourceProvenance::default(),
        };
        let graphic = SceneGraphic::Line {
            id: String::from("g_out"),
            layer: String::from("GEOM"),
            p0: [40.0, 150.0],
            p1: [459.0, 150.0], // stroke_width=2.0 -> half-stroke=1.0 -> visual x1=460 -> exceeds inner.x1=380 by 80 px = 20 mm
            stroke: tokens.primary_ink,
            stroke_width: 2.0,
            style: StrokeStyle::Solid,
            provenance: SourceProvenance::default(),
        };
        let label = SceneLabel {
            id: String::from("l_out"),
            owner_id: String::from("e_out"),
            text: String::from("Lbl"),
            rect: Rect2D::new(360.0, 200.0, 480.0, 220.0), // exceeds inner.x1 = 380 by 100 px = 25 mm
            color: tokens.primary_ink,
            bg_color: tokens.surface,
            font_size: 10.0,
            provenance: SourceProvenance::default(),
        };

        let scene_mm = Scene2D {
            units: String::from("mm"),
            unit_scale: scale,
            world_origin: None,
            width: 400.0,
            height: 300.0,
            canvas_pad: 20.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![node.clone()],
            edges: vec![edge],
            labels: vec![label],
            graphics: vec![graphic],
        };
        let diags_mm = lint_scene(&scene_mm);
        for (target, expected_mm, expected_render_x1) in [
            ("n_out", 10.0_f64, 420.0_f64),
            ("e_out", 15.0_f64, 440.0_f64),
            ("g_out", 20.0_f64, 460.0_f64),
            ("l_out", 25.0_f64, 480.0_f64),
        ] {
            let d = diags_mm
                .iter()
                .find(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some(target))
                .unwrap_or_else(|| panic!("missing Clipping diag for {target}: {diags_mm:?}"));
            assert!(
                (d.measured.expect("measured") - expected_mm).abs() < 1e-6,
                "{target}: expected {expected_mm} mm, got {:?}",
                d.measured
            );
            assert!(
                (d.limit.expect("limit") - 0.5 / scale).abs() < 1e-6,
                "{target}: expected limit {} mm, got {:?}",
                0.5 / scale,
                d.limit
            );
            assert!(
                d.message.contains(" mm ") && !d.message.contains(" units "),
                "{target}: expected mm unit label, got {}",
                d.message
            );
            // Location bbox remains in render space.
            let loc_bbox = d.location.as_ref().and_then(|l| l.bbox).expect("bbox");
            assert!(
                (loc_bbox[2] - expected_render_x1).abs() < 1e-6,
                "{target}: location bbox must stay in render space, got {loc_bbox:?}"
            );
        }

        // For px/pt (world_scale == 1.0), numeric values are preserved and unit name matches scene.units.
        for unit in ["px", "pt"] {
            let scene_u = Scene2D {
                units: String::from(unit),
                unit_scale: 1.0,
                world_origin: None,
                width: 400.0,
                height: 300.0,
                canvas_pad: 20.0,
                theme: ThemeId::CleanLight,
                title: None,
                nodes: vec![node.clone()],
                edges: Vec::new(),
                labels: Vec::new(),
                graphics: Vec::new(),
            };
            let d = lint_scene(&scene_u)
                .into_iter()
                .find(|d| {
                    d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("n_out")
                })
                .expect("px/pt node clipping");
            assert!((d.measured.expect("measured") - 40.0).abs() < 1e-6);
            assert!((d.limit.expect("limit") - 0.5).abs() < 1e-6);
            assert!(
                d.message.contains(&format!(" {unit} ")),
                "unit={unit}: message={}",
                d.message
            );
        }

        // Small positive clipping distances across all 4 sites must never display as "0.0",
        // while ordinary-scale distances remain unchanged at 1 decimal place.
        let extract_printed = |msg: &str| -> (String, f64) {
            let after = msg
                .split(" extends ")
                .nth(1)
                .expect("clipping message must contain ` extends `");
            let token = after.split_whitespace().next().expect("distance token");
            let parsed: f64 = token.parse().expect("printed distance must parse as f64");
            (token.to_owned(), parsed)
        };

        // Plan m (80 px/m, 5x5 m canvas, pad=0.3 m -> safe [0.3, 0.3, 4.7, 4.7] m):
        // - node a: x=1.71, w=3 -> x1=4.71 -> overflow 0.01 m
        // - node b: x=1.74, w=3 -> x1=4.74 -> overflow 0.04 m
        // - node c: x=4.0, w=3 -> x1=7.0 -> overflow 2.3 m (ordinary control)
        // - edge e_small: x1=4.715 -> overflow 0.015 m
        // - label l_small: x1=4.72 -> overflow 0.02 m
        let plan_scale = 80.0_f64;
        let small_plan_scene = Scene2D {
            units: String::from("m"),
            unit_scale: plan_scale,
            world_origin: None,
            width: 5.0 * plan_scale,
            height: 5.0 * plan_scale,
            canvas_pad: 0.3 * plan_scale,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![
                make_node(
                    "a",
                    NodeKind::Node,
                    "A",
                    Rect2D::new(
                        1.71 * plan_scale,
                        1.0 * plan_scale,
                        4.71 * plan_scale,
                        4.0 * plan_scale,
                    ),
                    None,
                    tokens,
                ),
                make_node(
                    "b",
                    NodeKind::Node,
                    "B",
                    Rect2D::new(
                        1.74 * plan_scale,
                        1.0 * plan_scale,
                        4.74 * plan_scale,
                        4.0 * plan_scale,
                    ),
                    None,
                    tokens,
                ),
                make_node(
                    "c",
                    NodeKind::Node,
                    "C",
                    Rect2D::new(
                        4.0 * plan_scale,
                        1.0 * plan_scale,
                        7.0 * plan_scale,
                        4.0 * plan_scale,
                    ),
                    None,
                    tokens,
                ),
            ],
            edges: vec![SceneEdge {
                id: String::from("e_small"),
                source_id: String::from("a"),
                source_port: String::from("east"),
                target_id: String::from("b"),
                target_port: String::from("west"),
                points: vec![
                    [1.0 * plan_scale, 2.0 * plan_scale],
                    [4.715 * plan_scale, 2.0 * plan_scale],
                ],
                label: None,
                label_rect: None,
                role: EdgeRole::Flow,
                style: StrokeStyle::Solid,
                bidirectional: false,
                stroke: tokens.edge_stroke,
                provenance: SourceProvenance::default(),
            }],
            labels: vec![SceneLabel {
                id: String::from("l_small"),
                owner_id: String::from("e_small"),
                text: String::from("S"),
                rect: Rect2D::new(
                    4.5 * plan_scale,
                    2.5 * plan_scale,
                    4.72 * plan_scale,
                    2.75 * plan_scale,
                ),
                color: tokens.primary_ink,
                bg_color: tokens.surface,
                font_size: 10.0,
                provenance: SourceProvenance::default(),
            }],
            graphics: Vec::new(),
        };
        let plan_diags = lint_scene(&small_plan_scene);
        for (target, expected_str, tol) in [
            ("a", "0.01", 1e-3),
            ("b", "0.04", 1e-3),
            ("c", "2.3", 1e-2),
            ("e_small", "0.015", 1e-4),
            ("l_small", "0.02", 1e-3),
        ] {
            let d = plan_diags
                .iter()
                .find(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some(target))
                .unwrap_or_else(|| panic!("missing Clipping diag for {target}: {plan_diags:?}"));
            let (printed_str, printed_val) = extract_printed(&d.message);
            assert_eq!(printed_str, expected_str, "{target}: message={}", d.message);
            assert!(
                printed_val > 0.0,
                "{target}: printed distance must be positive"
            );
            assert!(
                (printed_val - d.measured.expect("measured")).abs() <= tol,
                "{target}: printed {printed_val} disagrees with measured {:?}",
                d.measured
            );
        }

        // Graphic in inches (A4 1:1 in `in`, 96 px/in): stroke_width=1.0 px adds 0.5 px half-stroke,
        // so setting safe_x1_in to (9.94 + 0.5 / in_scale - 0.0265526574803161) yields exact overflow
        // 0.0265526574803161 in -> "0.027 in".
        let in_scale = 96.0_f64;
        let stroke_w = 1.0_f64;
        let safe_x1_in = 9.94 + (0.5 * stroke_w) / in_scale - 0.0265526574803161;
        let pad_in = 0.4;
        let g_small_in = Scene2D {
            units: String::from("in"),
            unit_scale: in_scale,
            world_origin: None,
            width: (safe_x1_in + pad_in) * in_scale,
            height: 8.0 * in_scale,
            canvas_pad: pad_in * in_scale,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: vec![SceneGraphic::Polyline {
                id: String::from("g_small_in"),
                layer: String::from("GEOM"),
                points: vec![
                    [pad_in * in_scale, 1.0 * in_scale],
                    [9.94 * in_scale, 1.0 * in_scale],
                    [9.94 * in_scale, 2.0 * in_scale],
                ],
                closed: true,
                stroke: tokens.primary_ink,
                fill: None,
                stroke_width: stroke_w,
                style: StrokeStyle::Solid,
                provenance: SourceProvenance::default(),
            }],
        };
        let d_in = lint_scene(&g_small_in)
            .into_iter()
            .find(|d| {
                d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("g_small_in")
            })
            .expect("small inch graphic clipping");
        let (in_str, in_val) = extract_printed(&d_in.message);
        assert_eq!(in_str, "0.027", "message={}", d_in.message);
        assert!(in_val > 0.0);
        assert!((in_val - d_in.measured.expect("measured")).abs() <= 0.001);

        // Ordinary-scale controls: 148.2 mm and 78.0 px remain 1-decimal formatted.
        let mm_scale = 96.0 / 25.4;
        let ord_mm = Scene2D {
            units: String::from("mm"),
            unit_scale: mm_scale,
            world_origin: None,
            width: 297.0 * mm_scale,
            height: 210.0 * mm_scale,
            canvas_pad: 10.0 * mm_scale,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![make_node(
                "n_a4",
                NodeKind::Node,
                "A4",
                Rect2D::new(
                    10.0 * mm_scale,
                    10.0 * mm_scale,
                    (287.0 + 148.1984375) * mm_scale,
                    100.0 * mm_scale,
                ),
                None,
                tokens,
            )],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let d_a4 = lint_scene(&ord_mm)
            .into_iter()
            .find(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("n_a4"))
            .expect("A4 mm clipping");
        assert!(
            d_a4.message.contains(" extends 148.2 mm "),
            "ordinary A4 mm message changed: {}",
            d_a4.message
        );

        let ord_px = Scene2D {
            units: String::from("px"),
            unit_scale: 1.0,
            world_origin: None,
            width: 150.0,
            height: 150.0,
            canvas_pad: 24.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![make_node(
                "n_px",
                NodeKind::Node,
                "PX",
                Rect2D::new(24.0, 24.0, 204.0, 80.0),
                None,
                tokens,
            )],
            edges: Vec::new(),
            labels: Vec::new(),
            graphics: Vec::new(),
        };
        let d_px = lint_scene(&ord_px)
            .into_iter()
            .find(|d| d.code == DiagnosticCode::Clipping && d.target.as_deref() == Some("n_px"))
            .expect("px clipping");
        assert!(
            d_px.message.contains(" extends 78.0 px "),
            "ordinary px message changed: {}",
            d_px.message
        );
    }

    use crate::{
        ButtonVariant, FontInkMeasurer, FontRegistry, NodePresentation, compute_dimension_geometry,
        container_header_obstacles,
    };

    #[test]
    fn old_node_json_round_trips_without_presentation() {
        let old = serde_json::json!({
            "id":"save", "kind":"btn", "label":"Save", "z_order":0,
            "rect":{"x0":0.0,"y0":0.0,"x1":120.0,"y1":44.0},
            "fill":[255,255,255],"stroke":[0,0,0],"text_color":[0,0,0],
            "font_size":12.0,"radius":5.0,"dashed":false, "ports":{},
            "provenance":crate::SourceProvenance::default()
        });
        let mut node: SceneNode = serde_json::from_value(old.clone()).expect("legacy node");
        assert_eq!(node.presentation, NodePresentation::default());
        assert_eq!(serde_json::to_value(&node).expect("encode"), old);
        node.presentation.button_variant = Some(ButtonVariant::Danger);
        node.presentation.disabled = true;
        let json = serde_json::to_string(&node).expect("encode");
        assert_eq!(
            serde_json::from_str::<SceneNode>(&json).expect("decode"),
            node
        );
    }
    fn injected() -> FontRegistry {
        FontRegistry::from_slices([
            include_bytes!("../assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
            include_bytes!("../assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
            include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf").as_slice(),
        ])
    }

    fn empty_scene() -> Scene2D {
        Scene2D {
            width: 500.0,
            height: 400.0,
            canvas_pad: 0.0,
            units: "px".into(),
            unit_scale: 1.0,
            world_origin: None,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![],
            edges: vec![],
            labels: vec![],
            graphics: vec![],
        }
    }

    fn dimension(id: &str, p0: [f64; 2], p1: [f64; 2], offset: f64) -> SceneGraphic {
        SceneGraphic::Dimension {
            id: id.into(),
            layer: "DIMS".into(),
            kind: DimensionKind::Linear,
            p0,
            p1,
            offset,
            label: "40".into(),
            label_ink: vec![],
            stroke: [0; 3],
            text_color: [0; 3],
            font_size: 10.,
            stroke_width: 1.,
            provenance: SourceProvenance::default(),
        }
    }

    #[test]
    fn header_metrics_cover_nonblank_lines_and_survive_translation() {
        let fonts = injected();
        let probe = FontInkMeasurer::new(&fonts).expect("fonts");
        let mut s = empty_scene();
        let t = ThemeTokens::for_theme(s.theme);
        let mut node = make_node(
            "zone",
            NodeKind::Zone,
            "Équipe\n\nW",
            Rect2D::new(20., 40., 340., 220.),
            None,
            t,
        );
        node.sublabel = Some(" \nsub".into());
        let ink = probe.measure_header_ink(&node);
        assert_eq!(ink.len(), 3);
        assert!(ink[0].x0 <= 12.0 && ink[0].x1 < 70.0 && ink[0].y0 < 10.);
        assert!(ink[1].y0 > ink[0].y1 + 10.0 && ink[2].y0 > ink[1].y1 + 10.0);
        assert_eq!(container_header_obstacles(&node, None)[0].width(), 320.);
        node.rect.x0 += 50.;
        node.rect.x1 += 50.;
        assert_eq!(probe.measure_header_ink(&node), ink);
        s.nodes.push(node);
        s.labels.push(SceneLabel {
            id: "pill".into(),
            owner_id: "edge".into(),
            text: "Free".into(),
            rect: Rect2D::new(250., 48., 300., 65.),
            color: t.primary_ink,
            bg_color: t.surface,
            font_size: 10.,
            provenance: SourceProvenance::default(),
        });
        assert!(lint_scene_with_fonts(&s, Some(&fonts)).is_empty());
        assert!(
            lint_scene_with_fonts(&s, None)
                .iter()
                .any(|d| d.code == DiagnosticCode::Collision)
        );
        s.nodes[0].presentation.header_ink = ink;
        assert!(lint_scene_with_fonts(&s, None).is_empty());
        for (y, hit) in [(190., false), (215., true), (225., false)] {
            s.labels[0].rect = Rect2D::new(250., y, 300., y + 15.);
            let ds = lint_scene(&s);
            assert_eq!(
                ds.iter()
                    .any(|d| d.target.as_deref() == Some("pill <-> zone.frame")),
                hit,
                "{ds:?}"
            );
        }
    }

    #[test]
    fn wire_paints_and_chrome_match_geometry() {
        let probe = FontInkMeasurer::new(&injected()).expect("fonts");
        let mut s = empty_scene();
        for theme in [ThemeId::CleanLight, ThemeId::CleanDark, ThemeId::Blueprint] {
            let t = ThemeTokens::for_theme(theme);
            s.theme = theme;
            let mut paints = std::collections::BTreeSet::new();
            for variant in ["primary", "secondary", "danger"] {
                let mut btn = make_node(
                    "button",
                    NodeKind::Btn,
                    "Send",
                    Rect2D::new(20., 30., 120., 74.),
                    None,
                    t,
                );
                btn.set_button_style(t, Some(variant), false);
                assert!(contrast_ratio(btn.fill, btn.text_color) >= 4.5);
                s.nodes = vec![btn];
                let svg = render_svg(&s);
                assert!(paints.insert(svg.clone()));
                s.nodes[0].set_button_style(t, Some(variant), true);
                assert!(contrast_ratio(s.nodes[0].fill, s.nodes[0].text_color) >= 4.5);
                assert!(render_svg(&s).contains("stroke-dasharray=\"2 3\""));
                assert_ne!(svg, render_svg(&s));
                assert_eq!(s.nodes[0].rect.height(), 44.);
            }
        }
        let t = ThemeTokens::for_theme(s.theme);
        s.nodes = vec![make_node(
            "m",
            NodeKind::Modal,
            "Dialog",
            Rect2D::new(20., 30., 180., 160.),
            None,
            t,
        )];
        let obstacles = |s: &Scene2D| container_header_obstacles(&s.nodes[0], Some(&probe));
        assert_eq!(obstacles(&s).len(), 3);
        assert!(render_svg(&s).contains("stroke-width=\"1.2\""));
        s.nodes[0].presentation.dismissible = Some(false);
        assert_eq!(obstacles(&s).len(), 2);
        assert!(!render_svg(&s).contains("stroke-width=\"1.2\""));
        s.nodes[0].kind = NodeKind::Screen;
        assert_eq!(obstacles(&s).len(), 5);
        assert_eq!(render_svg(&s).matches("r=\"2.2\"").count(), 3);
        let mut field = make_node(
            "field",
            NodeKind::FormField,
            "Responder",
            Rect2D::new(30., 30., 108., 74.),
            None,
            t,
        );
        field.presentation.required_marker =
            Some(probe.required_marker(&field).expect("corner star"));
        s.nodes = vec![field];
        assert_eq!(render_svg(&s).matches(">*</tspan>").count(), 1);
        assert!(lint_scene_with_fonts(&s, Some(&injected())).is_empty());
        s.nodes[0].label.push('*');
        assert!(probe.required_marker(&s.nodes[0]).is_none());
        s.nodes[0].label.clear();
        s.nodes[0].rect.x1 = 36.;
        assert!(probe.required_marker(&s.nodes[0]).is_none());
        assert!(
            lint_scene(&s)
                .iter()
                .any(|d| d.code == DiagnosticCode::Overflow)
        );
    }

    #[test]
    fn fixture_fitting_recovers_padding_before_glyph_wrap() {
        let mut m = crate::TextMeasurer::new(&injected()).expect("fonts");
        let before = m.layout_text("Coffee Table", 12., 600, false, Some(36.));
        let fit = m.fit_fixture_text("Coffee Table", 12., 52., 60.);
        assert!(fit.fits && fit.padding < 16.0, "{fit:?}");
        assert_eq!(fit.layout.lines, ["Coffee", "Table"]);
        assert_eq!(
            m.layout_text("Coffee Table", 12., 600, false, Some(36.)),
            before
        );
        let explicit = m.fit_fixture_text("One\n\nTwo", 12., 100., 64.);
        assert_eq!(explicit.layout.lines, ["One", "", "Two"]);
        let long = m.fit_fixture_text("UNBREAKABLE_123456", 12., 48., 200.);
        assert!(long.fits && long.font_size >= 9.);
        assert_eq!(long.layout.lines.concat(), "UNBREAKABLE_123456");
        assert!(!m.fit_fixture_text("WW", 12., 8., 5.).fits);
    }

    #[test]
    fn readable_dimension_poses_and_world_witness_axes() {
        let probe = FontInkMeasurer::new(&injected()).expect("fonts");
        for (dx, dy) in [(40., 0.), (0., 30.), (30., 40.), (-30., -40.), (59., 74.)] {
            let mut s = empty_scene();
            let mut dim = dimension("d", [180., 200.], [180. + dx, 200. - dy], -20.);
            if let SceneGraphic::Dimension {
                label_ink,
                label,
                font_size,
                ..
            } = &mut dim
            {
                *label_ink = probe.measure_dimension_ink(label, *font_size);
            }
            let pose = compute_dimension_geometry(&dim).expect("pose");
            assert!((-90.0..90.0).contains(&pose.rotation_deg));
            assert_eq!(pose.text_ink.len(), 1);
            s.graphics.push(dim);
            if dy != 0.0 {
                assert!(render_svg(&s).contains("transform=\"rotate("));
            }
            assert!(lint_scene(&s).is_empty());
            let pairs = dxf_pairs(&render_dxf(&s).expect("dxf"));
            let entity = |name: &str| {
                let i = pairs
                    .iter()
                    .position(|(c, v)| *c == 0 && v == name)
                    .expect("entity");
                pairs[i + 1..]
                    .iter()
                    .take_while(|(c, _)| *c != 0)
                    .map(|(c, v)| (*c, v.as_str()))
                    .collect::<BTreeMap<_, _>>()
            };
            let d = entity("DIMENSION");
            let number = |c| d[&c].parse::<f64>().expect("group");
            let x = number(14) - number(13);
            let y = number(24) - number(23);
            assert_eq!((x, y), (dx, dy));
            assert_eq!(number(70), if dy == 0.0 { 33. } else { 32. });
            let angle = if dy == 0.0 {
                0.
            } else {
                assert_eq!(d[&100], "AcDbRotatedDimension");
                assert!((number(50) - dy.atan2(dx).to_degrees()).abs() < 1e-5);
                number(50).to_radians()
            };
            assert!((x * angle.cos() + y * angle.sin() - dx.hypot(dy)).abs() < 1e-5);
            assert!((number(42) - dx.hypot(dy)).abs() < 1e-5);
            let rotation = entity("TEXT")[&50].parse::<f64>().expect("rotation");
            assert!((rotation - (-pose.rotation_deg).rem_euclid(360.)).abs() < 1e-5);
        }
    }

    #[test]
    fn radial_and_diameter_multiline_ink_clears_leaders() {
        for kind in [DimensionKind::Radial, DimensionKind::Diameter] {
            for end in [
                [185., 240.],
                [240., 185.],
                [110., 160.],
                [150., 100.],
                [100., 200.],
            ] {
                for offset in [0., -12., 22.] {
                    let mut d = dimension("radius", [150., 200.], end, offset);
                    if let SceneGraphic::Dimension { kind: k, label, .. } = &mut d {
                        *k = kind;
                        *label = "Ø5 mm\nH7".into();
                    }
                    let pose = compute_dimension_geometry(&d).expect("pose");
                    assert_eq!(pose.text_ink.len(), 2);
                    let tip = pose.main_line.1;
                    assert!(pose.text_ink.iter().flatten().all(|p| if end[1] > 200. {
                        p[1] > tip[1] + 3.
                    } else {
                        p[1] < tip[1] - 3.
                    }));
                    let mut s = empty_scene();
                    s.graphics.push(d);
                    assert!(lint_scene(&s).is_empty());
                }
            }
        }
    }

    #[test]
    fn stale_dimension_metrics_remeasure_both_nonblank_lines() {
        let mut s = empty_scene();
        let mut dim = dimension("dim", [40., 160.], [240., 160.], 0.);
        if let SceneGraphic::Dimension {
            label, label_ink, ..
        } = &mut dim
        {
            *label = "one\n \ntwo".into();
            label_ink.push(Rect2D::new(-1., -1., 1., 1.));
        }
        let ink = compute_dimension_geometry(&dim).unwrap().text_ink;
        assert_eq!(ink.len(), 2);
        s.graphics.push(dim);
        for (i, q) in ink.iter().enumerate() {
            let y = (q[0][1] + q[2][1]) * 0.5;
            s.graphics.push(SceneGraphic::Line {
                id: format!("line{i}"),
                layer: "OUTLINE".into(),
                p0: [120., y],
                p1: [160., y],
                stroke: [0; 3],
                stroke_width: 1.,
                style: StrokeStyle::Solid,
                provenance: SourceProvenance::default(),
            });
        }
        let issues = lint_scene(&s);
        for id in ["line0", "line1"] {
            assert!(
                issues.iter().any(|d| d.code == DiagnosticCode::Collision
                    && d.target.as_deref() == Some(&format!("dim <-> {id}"))),
                "{issues:?}"
            );
        }
    }

    #[test]
    fn oriented_dimension_collision_and_closed_outline() {
        let mut s = empty_scene();
        s.graphics
            .push(dimension("a", [100., 180.], [300., 180.], 0.));
        s.graphics
            .push(dimension("b", [120., 180.], [280., 180.], 0.));
        let collision = |s: &Scene2D| {
            lint_scene(s)
                .iter()
                .any(|d| d.code == DiagnosticCode::Collision)
        };
        assert!(collision(&s));
        s.graphics[1] = SceneGraphic::Polyline {
            id: "part".into(),
            layer: "SLOT".into(),
            points: vec![[201., 125.], [260., 125.], [260., 195.], [201., 195.]],
            closed: true,
            stroke: [0; 3],
            fill: None,
            stroke_width: 1.,
            style: StrokeStyle::Solid,
            provenance: SourceProvenance::default(),
        };
        assert!(collision(&s));
        if let SceneGraphic::Polyline { closed, .. } = &mut s.graphics[1] {
            *closed = false;
        }
        assert!(!collision(&s));
        // Parallel, disjoint sloping text footprints with overlapping AABBs.
        s.graphics.clear();
        for (id, y) in [("first", 120.), ("second", 155.)] {
            let mut g = dimension(id, [100., y], [280., y + 180.], 0.);
            if let SceneGraphic::Dimension { label, .. } = &mut g {
                *label = "long diagonal".into();
            }
            s.graphics.push(g);
        }
        assert!(!collision(&s));
    }

    #[test]
    fn room_titles_avoid_fixture_leaf_and_signed_arc_and_swing_crossing_is_advisory() {
        let probe = FontInkMeasurer::new(&injected()).expect("fonts");
        let mut s = empty_scene();
        let t = ThemeTokens::for_theme(s.theme);
        let mut room = make_node(
            "room",
            NodeKind::Room,
            "Lab",
            Rect2D::new(20., 20., 380., 280.),
            None,
            t,
        );
        room.presentation.header_ink = probe.measure_header_ink(&room);
        s.nodes.push(room);
        let check = |s: &Scene2D, clear: bool| {
            assert_eq!(
                crate::room_title_is_clear(&s.nodes[0], s, Some(&probe)),
                clear
            );
            assert_eq!(
                lint_scene(s)
                    .iter()
                    .any(|d| d.code == DiagnosticCode::Collision),
                !clear
            );
        };
        s.nodes.push(make_node(
            "desk",
            NodeKind::Fixture,
            "Desk",
            Rect2D::new(30., 25., 90., 55.),
            Some("room"),
            t,
        ));
        check(&s, false);
        s.nodes.pop();
        s.graphics.push(SceneGraphic::Line {
            id: "door_leaf".into(),
            layer: "DOORS".into(),
            p0: [40., 20.],
            p1: [40., 90.],
            stroke: [0; 3],
            stroke_width: 2.,
            style: StrokeStyle::Solid,
            provenance: SourceProvenance::default(),
        });
        check(&s, false);
        s.graphics.clear();
        s.graphics.push(SceneGraphic::Arc {
            id: "door_swing".into(),
            layer: "SWING".into(),
            center: [40., 75.],
            radius: 40.,
            start_deg: 180.,
            end_deg: 360.,
            ccw: false,
            stroke: [0; 3],
            stroke_width: 1.,
            style: StrokeStyle::Dashed,
            provenance: SourceProvenance::default(),
        });
        check(&s, false);
        if let SceneGraphic::Arc { ccw, .. } = &mut s.graphics[0] {
            *ccw = true;
        }
        check(&s, true);
        s.nodes[0].presentation.header_origin = Some([90., 30.]);
        s.nodes[0].presentation.header_ink = probe.measure_header_ink(&s.nodes[0]);
        assert!(render_svg(&s).contains("x=\"110\" y=\"50\""));
        s.graphics
            .push(dimension("outside", [30., 105.], [330., 105.], 0.));
        let issues = lint_scene(&s);
        assert!(
            issues
                .iter()
                .any(|d| d.code == DiagnosticCode::Crossing && d.severity == Severity::Warning)
        );
        assert!(
            !issues.iter().any(|d| d.severity == Severity::Error),
            "{issues:?}"
        );
    }

    #[test]
    fn dimension_text_on_swing_arc_warns_while_door_leaf_collides() {
        let mut s = empty_scene();
        let dim = dimension("dim_t", [40., 160.], [240., 160.], 0.);
        let geom = compute_dimension_geometry(&dim).expect("dim geometry");
        let q = geom.text_ink[0];
        let tc = [
            (q[0][0] + q[1][0] + q[2][0] + q[3][0]) * 0.25,
            (q[0][1] + q[1][1] + q[2][1] + q[3][1]) * 0.25,
        ];
        let shaft_y = geom.main_line.0[1];
        let side = if tc[1] >= shaft_y { 1.0 } else { -1.0 };
        let cy = tc[1] + side * 30.0;
        let mid_deg = if side > 0.0 { 270.0 } else { 90.0 };
        s.graphics.push(dim);
        s.graphics.push(SceneGraphic::Arc {
            id: "d1_swing".into(),
            layer: "SWING".into(),
            center: [tc[0], cy],
            radius: 30.0,
            start_deg: mid_deg - 20.0,
            end_deg: mid_deg + 20.0,
            ccw: false,
            stroke: [0; 3],
            stroke_width: 1.0,
            style: StrokeStyle::Dashed,
            provenance: SourceProvenance::default(),
        });
        let issues = lint_scene(&s);
        assert!(
            issues.iter().any(|d| d.code == DiagnosticCode::Crossing
                && d.severity == Severity::Warning
                && d.target.as_deref() == Some("dim_t <-> d1")),
            "{issues:?}"
        );
        assert!(
            !issues.iter().any(|d| d.severity == Severity::Error),
            "{issues:?}"
        );

        s.graphics.push(SceneGraphic::Line {
            id: "d1_leaf".into(),
            layer: "DOORS".into(),
            p0: [tc[0], tc[1] + side * 0.5],
            p1: [tc[0], tc[1] + side * 20.0],
            stroke: [0; 3],
            stroke_width: 2.0,
            style: StrokeStyle::Solid,
            provenance: SourceProvenance::default(),
        });
        let issues = lint_scene(&s);
        assert!(issues.iter().any(|d| d.code == DiagnosticCode::Crossing
            && d.severity == Severity::Warning
            && d.target.as_deref() == Some("dim_t <-> d1")));
        assert!(
            issues.iter().any(|d| d.code == DiagnosticCode::Collision
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("dim_t <-> d1")),
            "{issues:?}"
        );
    }
}
