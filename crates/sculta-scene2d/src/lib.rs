//! Narrow-waist typed 2D Semantic Scene IR, glyph measurement, lints, and SVG/PNG renderers.

pub mod fonts;
pub mod ir;
pub mod lint;
pub mod provenance;
pub mod render;
pub mod theme;

pub use fonts::{FontError, FontRegistry, TextLayout, TextMeasurer, TextMetrics};
pub use ir::{EdgeRole, NodeKind, Scene2D, SceneEdge, SceneLabel, SceneNode, StrokeStyle};
pub use lint::{lint_scene, repel_points_rstar};
pub use provenance::{SourceProvenance, SourceSpan};
pub use render::{RenderError, build_sculta_meta, render_png_proof, render_svg};
pub use theme::{ThemeId, ThemeTokens, hex_rgb};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use sculta_core::lint::{
        DiagnosticCode, Rect2D, Severity, contrast_ratio, min_cvd_contrast_ratio,
    };
    use sculta_core::meta::SCHEMA_VERSION;

    use crate::{
        EdgeRole, NodeKind, Scene2D, SceneEdge, SceneLabel, SceneNode, SourceProvenance,
        SourceSpan, StrokeStyle, ThemeId, ThemeTokens, build_sculta_meta, hex_rgb, lint_scene,
        render_svg, repel_points_rstar,
    };

    fn make_node(
        id: &str,
        kind: NodeKind,
        label: &str,
        rect: Rect2D,
        parent_id: Option<&str>,
        tokens: ThemeTokens,
    ) -> SceneNode {
        let fill = match kind {
            NodeKind::Group | NodeKind::Zone => tokens.zone_fill,
            NodeKind::Callout => tokens.callout_fill,
            NodeKind::Box | NodeKind::Node => tokens.surface,
        };
        let stroke = match kind {
            NodeKind::Group | NodeKind::Zone => tokens.zone_stroke,
            NodeKind::Callout => tokens.callout_stroke,
            NodeKind::Box | NodeKind::Node => tokens.border,
        };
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
            radius: if kind.is_container() {
                tokens.zone_radius
            } else {
                tokens.node_radius
            },
            dashed: kind.is_container(),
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
            width: 500.0,
            height: 240.0,
            canvas_pad: tokens.canvas_pad,
            theme,
            title: Some(String::from("Sample <Arch> & Flow")),
            nodes: vec![zone, api, db],
            edges: vec![edge],
            labels: vec![label],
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
            width: 200.0,
            height: 200.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![a.clone(), b.clone(), c.clone()],
            edges: Vec::new(),
            labels: Vec::new(),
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
            width: 240.0,
            height: 200.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![n1, n2, n3],
            edges: Vec::new(),
            labels: vec![foreign_label, label_dup],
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
            width: 120.0,
            height: 80.0,
            canvas_pad: 8.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: Vec::new(),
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
            width: 200.0,
            height: 100.0,
            canvas_pad: 8.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            labels: vec![label_px.clone()],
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
            width: 200.0,
            height: 100.0,
            canvas_pad: 8.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![dark_node],
            edges: Vec::new(),
            labels: Vec::new(),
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
            width: 300.0,
            height: 120.0,
            canvas_pad: 0.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: Vec::new(),
            edges: vec![edge_oob],
            labels: Vec::new(),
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
            width: f64::INFINITY,
            height: 200.0,
            canvas_pad: 10.0,
            theme: ThemeId::Blueprint,
            title: None,
            nodes: vec![nan_node],
            edges: Vec::new(),
            labels: Vec::new(),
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
            width: 360.0,
            height: 200.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![zone_a, a, b],
            edges: vec![edge],
            labels: vec![label_in_zone, label_on_solid],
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
        );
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
            width: 300.0,
            height: 140.0,
            canvas_pad: 10.0,
            theme: ThemeId::CleanLight,
            title: None,
            nodes: vec![multi_node],
            edges: Vec::new(),
            labels: Vec::new(),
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
}
