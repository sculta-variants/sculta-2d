//! Pure-memory lazy reference topics and EBNF grammar for `Sculta-Pipe` 2D.
//!
//! Zero filesystem or OS dependencies; compiles identically on native and `wasm32`.

use sculta_scene2d::{ThemeId, ThemeTokens, hex_rgb};
use serde_json::{Value, json};

/// Canonical topic identifiers accepted by `inspect(topic=...)`.
pub const AVAILABLE_TOPICS: &[&str] = &[
    "grammar",
    "recipes",
    "primitives",
    "themes",
    "lints",
    "sidecars",
];

const GRAMMAR_EBNF: &str = "\
program = stmt* EOF
stmt = directive | decl | edge | callout
directive = (pack|units|theme|canvas|layout)(args?)
decl = ID = expr pipe* | ID = (zone|group)(args?) pipe* { stmt* }
pipe = | ID(args?)
edge = (route|arrow)(endpoint -> endpoint (, named)*)
callout = callout(args?) pipe*
expr = ID(args?)
endpoint = ID(.ID)?
args = arg (, arg)* ,?
arg = (ID=)? val
named = ID=val
val = STR | NUM | BOOL | ID | [(val (, val)* ,?)?]
# comment: #..EOL; escapes: \\\" \\n \\t \\\\ (no \\r); no trailing comma in route/arrow
# rejected: for while if else fn def let mut return";

const RECIPE_CLEAN_LIGHT_ZONE: &str = r#"pack("figure")
units("px")
theme("clean-light")

api_zone = zone("API Tier", sublabel="edge-vpc") {
    gw = node("Gateway", sublabel="HTTPS :443")
    auth = box("Auth Service") | east_of(gw, gap=72) | align_y(gw)
}

data_zone = zone("Data Tier") | south_of(api_zone, gap=64) | align_left(api_zone) {
    db = box("Primary DB", sublabel="pg17")
}

arrow(gw.east -> auth.west, role="flow", label="verify")
route(auth.south -> db.north, role="flow", label="query")"#;

const RECIPE_CLEAN_DARK_PIPELINE: &str = r#"pack("figure")
units("px")
theme("clean-dark")

ingest = node("Ingest", sublabel="Kafka")
transform = box("Transform", sublabel="Rust") | east_of(ingest, gap=80) | align_y(ingest)
sink = node("Warehouse", sublabel="Parquet") | east_of(transform, gap=80) | align_y(transform)

arrow(ingest.east -> transform.west, role="flow", label="events")
arrow(transform.east -> sink.west, role="flow", label="batches")"#;

const RECIPE_BLUEPRINT_SCHEMATIC: &str = r#"pack("figure")
units("px")
theme("blueprint")

core = group("Signal Path") {
    src = box("Sensor", sublabel="ADC 16b")
    dsp = node("Filter", sublabel="FIR-32") | east_of(src, gap=76) | align_y(src)
    callout("Target 1 kHz") | south_of(dsp, gap=36) | align_x(dsp)
}

arrow(src.east -> dsp.west, role="flow", label="samples")"#;

const RECIPE_LAYERED_AUTO_DAG: &str = r#"pack("figure")
units("px")
theme("clean-light")
layout("layered", dir="lr")

client = node("Client", sublabel="Web / CLI")
api = box("API Gateway", sublabel="REST + gRPC")
worker = box("Job Worker", sublabel="async")
db = box("Primary DB", sublabel="pg17")

arrow(client -> api, role="flow", label="request")
arrow(client -> api, role="flow", label="telemetry")
arrow(api -> worker, role="flow", label="enqueue")
arrow(api -> db, role="flow", label="read")
arrow(worker -> db, role="flow", label="write")"#;

/// Counts lexical tokens using the same estimator as `sculta-mcp`.
///
/// Contiguous ASCII alphanumeric/`_` runs count as 1 token; each non-whitespace
/// punctuation character counts as 1 token.
#[must_use]
pub fn count_lexical_tokens(s: &str) -> usize {
    let mut count = 0_usize;
    let mut in_word = false;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if !in_word {
                count += 1;
                in_word = true;
            }
        } else {
            in_word = false;
            if !ch.is_whitespace() {
                count += 1;
            }
        }
    }
    count
}

/// Returns the authoritative `Sculta-Pipe` 2D v0.1 EBNF grammar and lexical notes.
#[must_use]
pub const fn grammar_text() -> &'static str {
    GRAMMAR_EBNF
}

fn theme_entry(id: ThemeId, description: &str) -> Value {
    let t = ThemeTokens::for_theme(id);
    json!({
        "name": id.as_str(),
        "description": description,
        "palette": {
            "background": hex_rgb(t.background),
            "surface": hex_rgb(t.surface),
            "zone_fill": hex_rgb(t.zone_fill),
            "primary_ink": hex_rgb(t.primary_ink),
            "muted_ink": hex_rgb(t.muted_ink),
            "accent": hex_rgb(t.accent),
            "border": hex_rgb(t.border),
            "edge_stroke": hex_rgb(t.edge_stroke),
            "callout_fill": hex_rgb(t.callout_fill),
            "callout_stroke": hex_rgb(t.callout_stroke),
        },
        "typography": {
            "label_pt": t.label_pt,
            "edge_label_pt": t.edge_label_pt,
            "zone_label_pt": t.zone_label_pt,
            "mono_pt": t.mono_pt,
        },
        "spacing": {
            "node_radius": t.node_radius,
            "zone_radius": t.zone_radius,
            "pad_x": t.pad_x,
            "pad_y": t.pad_y,
            "zone_pad": t.zone_pad,
            "zone_header_h": t.zone_header_h,
            "canvas_pad": t.canvas_pad,
        }
    })
}

/// Looks up a lazy reference topic (trimmed ASCII case-insensitive).
pub fn topic_reference(topic: &str) -> Result<Value, String> {
    let key = topic.trim().to_ascii_lowercase();
    match key.as_str() {
        "grammar" => {
            let ebnf = grammar_text();
            Ok(json!({
                "topic": "grammar",
                "lexical_tokens": count_lexical_tokens(ebnf),
                "ebnf": ebnf,
            }))
        }
        "recipes" => Ok(json!({
            "topic": "recipes",
            "recipes": [
                {
                    "name": "clean-light-zone-architecture",
                    "theme": "clean-light",
                    "description": "Two stacked service zones with gateway, auth, and primary database.",
                    "code": RECIPE_CLEAN_LIGHT_ZONE
                },
                {
                    "name": "clean-dark-flow-pipeline",
                    "theme": "clean-dark",
                    "description": "Horizontal three-stage labeled flow pipeline.",
                    "code": RECIPE_CLEAN_DARK_PIPELINE
                },
                {
                    "name": "blueprint-group-callout-schematic",
                    "theme": "blueprint",
                    "description": "Grouped technical signal path with an aligned callout note.",
                    "code": RECIPE_BLUEPRINT_SCHEMATIC
                },
                {
                    "name": "layered-auto-arranged-dag",
                    "theme": "clean-light",
                    "description": "Constraint-free layered DAG with parallel bus bundling and multi-slot edge labels.",
                    "code": RECIPE_LAYERED_AUTO_DAG
                }
            ]
        })),
        "primitives" => Ok(json!({
            "topic": "primitives",
            "directives": {
                "pack": "pack(\"figure\") (arch/plan/cad2d/wire deferred to Phase 2.3)",
                "units": "units(\"px\" | \"pt\")",
                "theme": "theme(\"clean-light\" | \"clean-dark\" | \"blueprint\")",
                "canvas": "canvas(w=NUM, h=NUM, pad=NUM)",
                "layout": "layout(\"manual\"|\"layered\", dir=\"lr\"|\"tb\", rank_gap=NUM, node_gap=NUM)"
            },
            "entities": {
                "kinds": ["box", "node", "group", "zone", "callout"],
                "args": ["label (positional or named)", "sublabel", "w", "h", "pad", "ports", "dashed", "font_size"],
                "containers": "zone(...) { ... } and group(...) { ... } enclose nested statements"
            },
            "ports": ["north", "south", "east", "west", "center"],
            "pipe_constraints": {
                "relative": ["east_of(target, gap=NUM, flush=BOOL)", "west_of(...)", "north_of(...)", "south_of(...)"],
                "alignment": ["align_x(target)", "align_y(target)", "align_left(target)", "align_right(target)", "align_top(target)", "align_bottom(target)"],
                "contact": "flush(target, side=\"east\"|\"west\"|\"north\"|\"south\") (defaults to \"east\")",
                "containment": "inside(target, pad=NUM)"
            },
            "edges": {
                "forms": ["route(src -> dst, ...)", "arrow(src -> dst, ...)"],
                "args": ["id", "label", "role=\"assoc\"|\"flow\"|\"causal\"", "style=\"solid\"|\"dashed\"|\"dotted\"", "bidirectional=BOOL"]
            }
        })),
        "themes" => Ok(json!({
            "topic": "themes",
            "default": "clean-light",
            "themes": [
                theme_entry(ThemeId::CleanLight, "Crisp white/slate drafting paper theme."),
                theme_entry(ThemeId::CleanDark, "High-contrast deep slate dark theme."),
                theme_entry(ThemeId::Blueprint, "Diazo blueprint technical theme with drafting grid.")
            ]
        })),
        "lints" => Ok(json!({
            "topic": "lints",
            "strict_behavior": {
                "strict_true": "Any Layer 1 error triggers exit 3 with atomic CoW rollback and zero files written.",
                "strict_false": "Exits 0 with warnings/errors when a solved scene exists; still exits 3 when OVERCONSTRAINED yields no scene."
            },
            "layer_1_errors": [
                { "code": "OVERCONSTRAINED", "detail": "Exact QuickXplain MUS conflicting source lines; no scene emitted." },
                { "code": "COLLISION", "detail": "Sibling node-on-node, label-on-label, or label-on-unrelated-node overlap." },
                { "code": "CLIPPING", "detail": "Node, edge, or label extending outside canvas safe bounds or non-finite geometry." },
                { "code": "OVERFLOW", "detail": "Explicit fixed w/h smaller than measured glyph minimum bounds." },
                { "code": "UNCONNECTED", "detail": "Dangling edge target or disallowed/unknown port reference." },
                { "code": "CONTRAST", "detail": "WCAG 2.1 luminance ratio below AA (4.5:1 normal, 3.0:1 large)." },
                { "code": "EVIDENCE_COMPLETENESS", "detail": "Exact declared node-ID set, directed edge multiset parity, and SVG drawability." }
            ],
            "layer_2_warnings": [
                { "code": "NEAR_GAP", "detail": "Suspicious near-contact spacing (0.1..6.0 units)." },
                { "code": "CROSSING", "detail": "Non-zero routed edge segment crossings." },
                { "code": "LEGIBILITY", "detail": "Text size below 9.0 user units." },
                { "code": "PERCEPTUAL_ENCODING", "detail": "CVD/grayscale minimum contrast ratio below 3.0:1." },
                { "code": "EVIDENCE_COMPLETENESS", "detail": "Unlabeled or bidirectional flow/causal connectors." }
            ]
        })),
        "sidecars" => Ok(json!({
            "topic": "sidecars",
            "suffix": ".sculta-meta.json",
            "schema_version": "1.0",
            "fields": {
                "producer": "{ tool: \"sculta-2d\", version, source_sha256 }",
                "artifact_path": "Paired artifact file name (.svg or .png)",
                "format": "\"svg\" or \"png\"",
                "units": "\"px\" or \"pt\"",
                "bounds": "{ width, height, intrinsic_px? }",
                "semantic_anchors": "Map of node_id -> { bbox: [x0,y0,x1,y1], center: [cx,cy], ports }",
                "palette_tokens": "Theme hex colors (background, surface, primary_ink, muted_ink, accent, border)",
                "safe_zones": "[{ name: \"canvas_inner\", bbox: [x0,y0,x1,y1] }]"
            },
            "handoff": {
                "producer_cmd": "sculta-2d export fig.sp --out fig.svg",
                "consumer_typst": "#figure-ref(\"fig.svg\")"
            }
        })),
        other => Err(format!(
            "unknown topic `{other}`; valid topics: {}",
            AVAILABLE_TOPICS.join(", ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use sculta_scene2d::FontRegistry;

    use super::{AVAILABLE_TOPICS, count_lexical_tokens, grammar_text, topic_reference};
    use crate::{CompileConfig, compile_source};

    fn test_fonts() -> FontRegistry {
        FontRegistry::from_slices([
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf")
                .as_slice(),
        ])
    }

    #[test]
    fn grammar_stays_under_250_lexical_tokens() {
        let ebnf = grammar_text();
        let count = count_lexical_tokens(ebnf);
        assert!(
            count > 0 && count < 250,
            "grammar lexical token count {count} must be strictly < 250"
        );
        assert!(
            ebnf.contains("[(val (, val)* ,?)?]"),
            "grammar array production must permit empty []"
        );
        let payload = topic_reference("grammar").expect("grammar topic");
        let compact = serde_json::to_string(&payload).expect("serialize grammar topic");
        let payload_tokens = count_lexical_tokens(&compact);
        assert!(
            payload_tokens > 0 && payload_tokens < 250,
            "full grammar topic JSON token count {payload_tokens} must be strictly < 250: {compact}"
        );
    }

    #[test]
    fn all_topics_resolve_case_insensitively_and_unknown_errors() {
        for topic in AVAILABLE_TOPICS {
            let upper = format!("  {}  ", topic.to_ascii_uppercase());
            let val = topic_reference(&upper).expect("valid topic should succeed");
            assert_eq!(val["topic"], *topic);
        }
        let err = topic_reference("bogus").expect_err("unknown topic must error");
        for topic in AVAILABLE_TOPICS {
            assert!(err.contains(topic), "error `{err}` should list `{topic}`");
        }
    }

    #[test]
    fn all_recipes_compile_with_zero_errors_and_zero_warnings() {
        let fonts = test_fonts();
        let val = topic_reference("recipes").expect("recipes topic exists");
        let recipes = val["recipes"].as_array().expect("recipes array");
        assert_eq!(recipes.len(), 4);
        for recipe in recipes {
            let name = recipe["name"].as_str().expect("recipe name");
            let code = recipe["code"].as_str().expect("recipe code");
            let out = compile_source(code, &fonts, CompileConfig::default())
                .unwrap_or_else(|e| panic!("recipe `{name}` failed to compile: {e}"));
            assert!(
                out.report.is_clean(),
                "recipe `{name}` must have 0 errors and 0 warnings, got errors={:?} warnings={:?}",
                out.report.errors,
                out.report.warnings
            );
            assert!(out.scene.is_some(), "recipe `{name}` must yield a scene");
        }
    }

    #[test]
    fn primitives_documents_layout_and_lints_aligns_quickxplain_wording() {
        let primitives = topic_reference("primitives").expect("primitives topic");
        assert!(
            primitives["directives"]["layout"]
                .as_str()
                .is_some_and(|s| s.contains("layout(\"manual\"|\"layered\"")),
            "primitives.directives.layout missing or malformed: {primitives}"
        );

        let lints = topic_reference("lints").expect("lints topic");
        let overconstrained_detail = lints["layer_1_errors"]
            .as_array()
            .expect("layer_1_errors array")
            .iter()
            .find(|e| e["code"] == "OVERCONSTRAINED")
            .and_then(|e| e["detail"].as_str())
            .expect("OVERCONSTRAINED detail");
        assert!(overconstrained_detail.contains("Exact QuickXplain MUS"));
        assert!(!overconstrained_detail.contains("deletion-based"));
    }
}
