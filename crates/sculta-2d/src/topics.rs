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
    "pack:figure",
    "pack:arch",
    "pack:plan",
    "pack:cad2d",
    "pack:wire",
];

const GRAMMAR_EBNF: &str = "\
program = stmt* EOF
stmt = directive | decl | edge | item
directive = (pack|units|theme|canvas|layout)(args?)
decl = ID = expr pipe* ({ stmt* })?
item = expr pipe*
pipe = | ID(args?)
edge = (route|arrow|flow|flow_link)(endpoint -> endpoint (, named)*)
expr = ID(args?)
endpoint = ID(.ID)?
args = arg (, arg)* ,?
arg = (ID=)? val
named = ID=val
val = STR | NUM | BOOL | endpoint | [(val (, val)* ,?)?]
# comment: #..EOL; escapes: \\\" \\n \\t \\\\ (no \\r); no trailing comma in edge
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

const RECIPE_PACK_ARCH: &str = r#"pack("arch")
units("px")
theme("clean-light")

user = actor("Web Client", external=true)
dmz = zone("DMZ", trust="dmz") | east_of(user, gap=72) {
    gw = service("API Gateway", replicas=2, ha=true, spof=false)
}
core = zone("Core", trust="private") | east_of(dmz, gap=72) {
    jobs = queue("Events", replicas=3, ha=true)
    db = store("Primary DB", engine="pg17", encrypted=true) | south_of(jobs, gap=48) | align_x(jobs)
}

flow(user.east -> gw.west, protocol="https", encrypted=true, label="HTTPS")
flow(gw.east -> jobs.west, protocol="grpc", encrypted=true, label="publish")
flow(jobs.south -> db.north, protocol="sql", encrypted=true, label="persist")"#;

const RECIPE_PACK_PLAN: &str = r#"pack("plan")
units("m")
theme("blueprint")

hall = corridor("Entry Hall", w=1.4, h=5.0, min_width=1.0)
lab = room("Bench Lab", w=4.5, h=3.6, min_area=14.0, target_area=16.2) | east_of(hall, flush=true) | align_top(hall) {
    bench = fixture("Workbench", x=1.2, y=0.6, w=2.0, h=0.8)
}

door(on=hall, side="west", at=1.0, width=0.95, swing="out", egress=true)
door(between=[hall, lab], side="east", at=1.2, width=0.90, swing="in", egress=false)
window(on=lab, side="north", at=1.5, width=1.6)
dim(lab.north_wall, label="4.50 m", offset=-0.4)"#;

const RECIPE_PACK_CAD2D: &str = r#"pack("cad2d")
units("mm")
theme("blueprint")
canvas(sheet="A4", scale="1:1")

plate = poly(points=[[0, 0], [100, 0], [100, 60], [0, 60]], closed=true, fillet=4, layer="OUTLINE")
bore = hole(cx=25, cy=30, d=12, min_wall=4.0)
centerline(bore)
hatch(target=plate, pattern="ansi31", spacing=6)
dim_linear(from=[0, 0], to=[100, 0], offset=-12, label="100.0")
dim_rad(bore, offset=10, label="R6.0")"#;

const RECIPE_PACK_WIRE: &str = r#"pack("wire")
units("px")
theme("clean-light")

login = screen("Sign In", device="mobile", w=360, h=640) {
    hdr = header("Welcome", level=1)
    email = form_field("Email", placeholder="name@example.com", required=true, w=280, h=48, focus_order=1) | south_of(hdr, gap=24) | align_left(hdr)
    go = btn("Continue", variant="primary", w=280, h=48, focus_order=2) | south_of(email, gap=16) | align_left(email)
}
home = screen("Dashboard", device="mobile", w=360, h=640) | east_of(login, gap=72) | align_top(login)

flow_link(go.east -> home.west, label="authenticate")"#;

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

/// Returns the authoritative `Sculta-Pipe` 2D v0.2 EBNF grammar and lexical notes.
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
                "pack": "pack(\"figure\" | \"arch\" | \"plan\" | \"cad2d\" | \"wire\")",
                "units": "units(\"px\" | \"pt\" | \"mm\" | \"m\" | \"in\") (pack-scoped; see pack:<name>)",
                "theme": "theme(\"clean-light\" | \"clean-dark\" | \"blueprint\")",
                "canvas": "canvas(w=NUM, h=NUM, pad=NUM, sheet=\"A4\"|\"A3\"|\"Letter\", scale=\"1:1\"|\"1:2\"|\"1:5\"|\"2:1\")",
                "layout": "layout(\"manual\"|\"layered\", dir=\"lr\"|\"tb\", rank_gap=NUM, node_gap=NUM)"
            },
            "entities": {
                "figure": ["box", "node", "group", "zone", "callout"],
                "arch": ["zone", "group", "service", "store", "queue", "actor", "callout"],
                "wire": ["screen", "modal", "group", "header", "nav", "form_field", "btn", "callout"],
                "plan": ["room", "corridor", "wall", "fixture", "door", "window", "dim", "callout"],
                "cad2d": ["import_proj", "poly", "arc", "hole", "fillet", "centerline", "hatch", "dim_linear", "dim_rad", "callout"],
                "common_args": ["label (positional or named)", "sublabel", "w", "h", "pad", "ports", "dashed", "font_size"],
                "containers": "zone, group, room, corridor, screen, and modal accept { stmt* } blocks"
            },
            "ports": ["north", "south", "east", "west", "center"],
            "pipe_constraints": {
                "relative": ["east_of(target, gap=NUM, flush=BOOL)", "west_of(...)", "north_of(...)", "south_of(...)"],
                "alignment": ["align_x(target)", "align_y(target)", "align_left(target)", "align_right(target)", "align_top(target)", "align_bottom(target)"],
                "contact": "flush(target, side=\"east\"|\"west\"|\"north\"|\"south\") (defaults to \"east\")",
                "containment": "inside(target, pad=NUM)"
            },
            "edges": {
                "forms": ["route(src -> dst, ...)", "arrow(src -> dst, ...)", "flow(src -> dst, ...) [arch]", "flow_link(src -> dst, ...) [wire]"],
                "args": ["id", "label", "role=\"assoc\"|\"flow\"|\"causal\"", "style=\"solid\"|\"dashed\"|\"dotted\"", "bidirectional=BOOL"]
            },
            "pack_topics": ["pack:figure", "pack:arch", "pack:plan", "pack:cad2d", "pack:wire"]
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
            "coordinate_frame": "semantic_anchors and safe_zones are always in the SVG/render frame (Y-down, top-left origin) in declared units regardless of export format (including dxf, whose model-space geometry is Y-up)",
            "fields": {
                "producer": "{ tool: \"sculta-2d\", version, source_sha256 }",
                "artifact_path": "Paired artifact file name (.svg, .png, or .dxf)",
                "format": "\"svg\", \"png\", or \"dxf\"",
                "units": "\"px\", \"pt\", \"mm\", \"m\", or \"in\"",
                "bounds": "{ width, height, intrinsic_px? } (physical world units)",
                "semantic_anchors": "Map of node_id -> { bbox: [x0,y0,x1,y1], center: [cx,cy], ports } (always in SVG/render frame: Y-down, top-left origin, regardless of format)",
                "palette_tokens": "Theme hex colors (background, surface, primary_ink, muted_ink, accent, border)",
                "safe_zones": "[{ name: \"canvas_inner\", bbox: [x0,y0,x1,y1] }]"
            },
            "handoff": {
                "producer_cmd": "sculta-2d export fig.sp --out fig.svg",
                "consumer_typst": "#figure-ref(\"fig.svg\")"
            }
        })),
        "pack:figure" => Ok(json!({
            "topic": "pack:figure",
            "pack": "figure",
            "units": ["px", "pt"],
            "default_units": "px",
            "entities": ["box", "node", "group", "zone", "callout"],
            "containers": ["group", "zone"],
            "edges": ["route", "arrow"],
            "layer_1_lints": ["OVERCONSTRAINED", "COLLISION", "CLIPPING", "OVERFLOW", "UNCONNECTED", "CONTRAST", "EVIDENCE_COMPLETENESS"],
            "layer_2_lints": ["NEAR_GAP", "CROSSING", "LEGIBILITY", "PERCEPTUAL_ENCODING", "EVIDENCE_COMPLETENESS"],
            "recipe": RECIPE_CLEAN_LIGHT_ZONE
        })),
        "pack:arch" => Ok(json!({
            "topic": "pack:arch",
            "pack": "arch",
            "units": ["px", "pt"],
            "default_units": "px",
            "entities": {
                "zone": "trust=STR { ... }",
                "group": "label=STR { ... }",
                "service": "replicas=NUM, ha=BOOL, spof=BOOL, tier=STR, protocol=STR",
                "store": "replicas=NUM, ha=BOOL, spof=BOOL, engine=STR, encrypted=BOOL",
                "queue": "replicas=NUM, ha=BOOL, spof=BOOL, protocol=STR",
                "actor": "trust=STR, external=BOOL",
                "callout": "label=STR"
            },
            "edges": {
                "verbs": ["flow", "route", "arrow"],
                "extra_args": ["protocol=STR", "encrypted=BOOL"]
            },
            "layer_1_lints": [
                "Cross-trust-boundary flow with encrypted=false or undeclared (EVIDENCE_COMPLETENESS)",
                "Declared spof=false or ha=true with replicas <= 1 (EVIDENCE_COMPLETENESS)",
                "Universal OVERCONSTRAINED / COLLISION / UNCONNECTED / CLIPPING / CONTRAST"
            ],
            "layer_2_lints": [
                "Cyclic service dependency (EVIDENCE_COMPLETENESS)",
                "Port fan-out > 4 (CLEARANCE)",
                "Orphan empty zone (DATA_INK_HYGIENE)",
                "Unlabeled flow (EVIDENCE_COMPLETENESS)"
            ],
            "recipe": RECIPE_PACK_ARCH
        })),
        "pack:plan" => Ok(json!({
            "topic": "pack:plan",
            "pack": "plan",
            "units": ["m", "mm", "px"],
            "default_units": "m",
            "area_units": "min_area, max_area, and target_area are in declared units² (m² for units(\"m\"), mm² for units(\"mm\"), px² for units(\"px\"))",
            "entities": {
                "room": "min_area=NUM, max_area=NUM, target_area=NUM, x=NUM, y=NUM, w=NUM, h=NUM { ... }",
                "corridor": "min_width=NUM, x=NUM, y=NUM, w=NUM, h=NUM { ... }",
                "wall": "thickness=NUM, x=NUM, y=NUM, w=NUM, h=NUM",
                "fixture": "x=NUM, y=NUM, w=NUM, h=NUM, clearance=NUM (min gap to every parent wall and sibling fixture/wall; equal passes)"
            },
            "items": {
                "door": "between=[a,b]|on=a, side=north|south|east|west, at=NUM, width=NUM, swing=\"in\"|\"out\"|\"in_right\"|\"out_right\"|\"none\"|\"sliding\", egress=BOOL (egress=true requires exterior on= door). Flush spaces connect only through a door; swing=\"none\" is an open portal",
                "window": "on=a, side=north|south|east|west, at=NUM, width=NUM",
                "dim": "from=PT, to=PT | a.north_wall|south_wall|east_wall|west_wall, label=STR, offset=NUM (named wall: +down/right, -up/left; omitted = outward)"
            },
            "layer_1_lints": [
                "Non-adjacent, undersized, invalid wall port, or shared-wall on= door (UNCONNECTED)",
                "door < 0.81 m, corridor < min_width (default 0.91 m), or fixture clearance breach (CLEARANCE)",
                "Quarter-circle hinged door-swing occlusion, opposing swing overlap, or swing outside receiving space (COLLISION)",
                "Inflated-radius (0.38 m) swept-segment BFS egress reachability from verified exterior egress=true doors (UNCONNECTED/CLEARANCE)",
                "min_area / max_area breach (EVIDENCE_COMPLETENESS)"
            ],
            "layer_2_lints": [
                "Missing egress=true exterior door (EVIDENCE_COMPLETENESS)",
                "Soft target_area drift > 10% (EVIDENCE_COMPLETENESS)"
            ],
            "recipe": RECIPE_PACK_PLAN
        })),
        "pack:cad2d" => Ok(json!({
            "topic": "pack:cad2d",
            "pack": "cad2d",
            "units": ["mm", "in", "px"],
            "default_units": "mm",
            "coordinate_frame": "Cartesian Y-up physical authoring frame (origin bottom-left of sheet working area + margin), lowered to Y-down render space for SVG/PNG and round-tripped back to Y-up physical coordinates in DXF",
            "inspect": "inspect(target=ID) shows import_proj nodes or graphics by ID with render-space bbox. World x=X/unit_scale-ox, y=(height-Y)/unit_scale-oy using world_origin [ox,oy].",
            "dimension_notes": "Explicit numeric dimension labels with recognizable length units (mm, cm, m, in, ft, pt, px) are verified against geometry; reference conventions like \"(90)\", \"90*\", or \"≈90\" are treated as descriptive.",
            "canvas": "canvas(sheet=\"A4\"|\"A3\"|\"Letter\", scale=\"1:1\"|\"1:2\"|\"1:5\"|\"2:1\", w=NUM, h=NUM, pad=NUM)",
            "items": {
                "poly": "points=[[x,y],...], closed=BOOL, fillet=NUM, layer=STR",
                "arc": "cx=NUM, cy=NUM, r=NUM (alias radius=), start=NUM (alias start_deg=), end=NUM (alias end_deg=), ccw=BOOL, layer=STR",
                "hole": "cx=NUM, cy=NUM, d=NUM|r=NUM, min_wall=NUM, layer=STR",
                "fillet": "target=ID, r=NUM (alias radius=), vertex=NUM|at=[x,y]",
                "centerline": "target=ID|from=PT, to=PT, extend=NUM",
                "hatch": "target=ID, pattern=\"ansi31\"|\"cross\", spacing=NUM",
                "dim_linear": "from=EP|PT, to=EP|PT, offset=NUM, label=STR, value=NUM",
                "dim_rad": "target=ID, offset=NUM, label=STR, value=NUM",
                "import_proj": "import_proj(\"part.svg\", role=\"elevation\"|\"plan\"|\"section\", x=NUM, y=NUM) (sandboxed AssetStore)"
            },
            "exports": [".svg", ".png", ".dxf (R2010 AC1024) + .sculta-meta.json"],
            "layer_1_lints": [
                "Open contour when closed=true (UNCONNECTED)",
                "Self-intersecting profile (COLLISION)",
                "Hole outside profile or < min_wall (default 1.5 mm) (CLIPPING/CLEARANCE)",
                "Invalid/escaped/malformed import_proj asset (ASSET_INTEGRITY)",
                "Sheet margin overflow (CLIPPING)",
                "Contradictory explicit dimension value (EVIDENCE_COMPLETENESS)",
                "Fillet radius > 0.5 * min adjacent edge (OVERCONSTRAINED/CLEARANCE)"
            ],
            "layer_2_lints": [
                "Duplicate redundant dimension (DATA_INK_HYGIENE)",
                "Circular hole lacking centerline (EVIDENCE_COMPLETENESS)"
            ],
            "recipe": RECIPE_PACK_CAD2D
        })),
        "pack:wire" => Ok(json!({
            "topic": "pack:wire",
            "pack": "wire",
            "units": ["px", "pt"],
            "default_units": "px",
            "entities": {
                "screen": "device=\"desktop\"|\"tablet\"|\"mobile\", w=NUM, h=NUM { ... }",
                "modal": "dismissible=BOOL (false removes the close X), w=NUM, h=NUM { ... }",
                "header": "level=NUM",
                "nav": "\"Heading\"?, items=[STR,...] (heading first), orientation=\"horizontal\"|\"vertical\", focus_order=NUM",
                "form_field": "placeholder=STR, required=BOOL (inline or corner *; OVERFLOW if neither fits), focus_order=NUM",
                "btn": "variant=\"primary\"|\"secondary\"|\"danger\", disabled=BOOL, focus_order=NUM",
                "callout": "label=STR"
            },
            "edges": {
                "verbs": ["flow_link", "route", "arrow"],
                "extra_args": ["trigger=STR"]
            },
            "layer_1_lints": [
                "Interactive target (btn/form_field) < 44x44 px or 33x33 pt (CLEARANCE)",
                "Text truncation (OVERFLOW)",
                "Child outside screen/modal (CLIPPING)",
                "Sibling overlap (COLLISION)",
                "WCAG contrast (CONTRAST)"
            ],
            "layer_2_lints": [
                "Duplicate focus_order, or inversion of row-first and pane-by-pane reading order (ALIGNMENT)",
                "Adjacent interactive target gap < 8 px (NEAR_GAP)"
            ],
            "recipe": RECIPE_PACK_WIRE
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

    #[test]
    fn all_pack_topic_starter_recipes_parse_and_validate() {
        let fonts = test_fonts();
        for topic in [
            "pack:figure",
            "pack:arch",
            "pack:plan",
            "pack:cad2d",
            "pack:wire",
        ] {
            let val = topic_reference(topic).expect("pack topic exists");
            let code = val["recipe"].as_str().expect("pack recipe string");
            let prog = crate::parse(code)
                .unwrap_or_else(|e| panic!("recipe for `{topic}` failed parse: {e}"));
            let diag = crate::analyze(&prog)
                .unwrap_or_else(|e| panic!("recipe for `{topic}` failed sema: {e}"));
            assert_eq!(diag.pack, val["pack"].as_str().expect("pack field"));
            if topic == "pack:figure" {
                let out = compile_source(code, &fonts, CompileConfig::default())
                    .expect("pack:figure recipe compiles");
                assert!(out.report.is_clean(), "pack:figure recipe must be clean");
            }
        }
    }

    #[test]
    fn plan_and_wire_topics_document_phase3_conventions_within_budget() {
        let plan = topic_reference("pack:plan").expect("pack:plan");
        let dim = plan["items"]["dim"].as_str().expect("dim doc");
        assert!(dim.contains("+down/right") && dim.contains("-up/left") && dim.contains("outward"));
        let door = plan["items"]["door"].as_str().expect("door doc");
        assert!(door.contains("swing=\"none\" is an open portal"));
        let fixture = plan["entities"]["fixture"].as_str().expect("fixture doc");
        assert!(fixture.contains("parent wall") && fixture.contains("sibling"));

        let wire = topic_reference("pack:wire").expect("pack:wire");
        assert!(
            wire["entities"]["btn"]
                .as_str()
                .is_some_and(|d| d.contains("danger"))
        );
        assert!(
            wire["entities"]["nav"]
                .as_str()
                .is_some_and(|d| d.contains("heading first"))
        );
        assert!(
            wire["entities"]["modal"]
                .as_str()
                .is_some_and(|d| d.contains("close X"))
        );
        assert!(
            wire["layer_2_lints"][0]
                .as_str()
                .is_some_and(|d| d.contains("pane-by-pane"))
        );

        // Lazy topics stay compact (recipes excluded), and the grammar budget is unchanged.
        for topic in [plan, wire] {
            let mut doc = topic.clone();
            doc.as_object_mut().expect("object").remove("recipe");
            let tokens = count_lexical_tokens(&doc.to_string());
            assert!(
                tokens < 1_000,
                "{} topic uses {tokens} tokens",
                topic["topic"]
            );
        }
        assert!(count_lexical_tokens(grammar_text()) < 250);
    }

    #[test]
    fn sidecars_plan_and_cad2d_topics_document_frames_and_aliases() {
        let sidecars = topic_reference("sidecars").expect("sidecars topic");
        let frame = sidecars["coordinate_frame"]
            .as_str()
            .expect("sidecars coordinate_frame");
        assert!(frame.contains("Y-down") && frame.contains("top-left"));
        let anchors_doc = sidecars["fields"]["semantic_anchors"]
            .as_str()
            .expect("semantic_anchors doc");
        assert!(anchors_doc.contains("Y-down") && anchors_doc.contains("SVG/render"));

        let plan = topic_reference("pack:plan").expect("pack:plan topic");
        assert!(
            plan["area_units"]
                .as_str()
                .is_some_and(|s| s.contains("declared units²")),
            "pack:plan must document declared area units: {plan}"
        );
        let door_doc = plan["items"]["door"].as_str().expect("pack:plan door doc");
        assert!(
            door_doc.contains("sliding") && door_doc.contains("exterior"),
            "pack:plan.door must document swing vocabulary and exterior egress: {door_doc}"
        );
        for entity in ["room", "corridor", "wall", "fixture"] {
            let doc = plan["entities"][entity]
                .as_str()
                .unwrap_or_else(|| panic!("missing pack:plan entity doc for {entity}"));
            assert!(
                doc.contains("x=NUM") && doc.contains("y=NUM"),
                "pack:plan.{entity} must document x=/y=: {doc}"
            );
        }

        let cad = topic_reference("pack:cad2d").expect("pack:cad2d topic");
        assert!(
            cad["dimension_notes"]
                .as_str()
                .is_some_and(|s| s.contains("(90)") && s.contains("descriptive")),
            "pack:cad2d must document reference dimension conventions: {cad}"
        );
        let cad_frame = cad["coordinate_frame"]
            .as_str()
            .expect("pack:cad2d coordinate_frame");
        assert!(
            cad_frame.contains("Y-up") && cad_frame.contains("Y-down") && cad_frame.contains("DXF"),
            "pack:cad2d coordinate_frame missing D-006 round-trip note: {cad_frame}"
        );
        let arc_doc = cad["items"]["arc"].as_str().expect("pack:cad2d arc doc");
        assert!(
            arc_doc.contains("start=NUM")
                && arc_doc.contains("start_deg=")
                && arc_doc.contains("end=NUM")
                && arc_doc.contains("end_deg="),
            "pack:cad2d.arc must document canonical start/end and start_deg/end_deg aliases: {arc_doc}"
        );
    }
}
