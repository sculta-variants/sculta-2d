//! `arch` domain pack compiler and architecture/security lints.

use std::collections::{BTreeMap, BTreeSet};

use sculta_core::lint::{Diagnostic, DiagnosticCode, Location, Severity};
use sculta_scene2d::{EdgeRole, FontRegistry, NodeKind, Scene2D, SourceProvenance};

use crate::ast::Value;
use crate::compile::{CompileConfig, CompileError, CompileOutput};
use crate::figure::{FigureBuildError, compile_figure};
use crate::lint::{
    build_lint_report, diagnostics_for_dangling_endpoints, diagnostics_for_overconstrained,
    lint_figure_scene_with_fonts,
};
use crate::sema::{ResolvedDiagram, ResolvedNode, SemaError};

const PORT_FANOUT_LIMIT: usize = 4;

fn line_opt(prov: &SourceProvenance) -> Option<u32> {
    (prov.span.line > 0).then_some(prov.span.line)
}

fn format_replicas(r: f64) -> String {
    if r.is_finite() && r.fract() == 0.0 {
        let normalized = if r == 0.0 { 0.0 } else { r };
        format!("{normalized:.0}")
    } else {
        format!("{r}")
    }
}

fn synthesize_arch_sublabel(node: &ResolvedNode) -> Option<String> {
    if node.sublabel.is_some() || node.fixed_w.is_some() || node.fixed_h.is_some() {
        return None;
    }
    match node.kind {
        NodeKind::Zone => match node.extra_args.get("trust") {
            Some(Value::Str(raw)) => {
                let t = raw.trim();
                (!t.is_empty()).then(|| format!("trust: {t}"))
            }
            _ => None,
        },
        NodeKind::Store => match node.extra_args.get("engine") {
            Some(Value::Str(raw)) => {
                let e = raw.trim();
                (!e.is_empty()).then(|| e.to_owned())
            }
            _ => None,
        },
        NodeKind::Service | NodeKind::Queue => {
            let replicas = match node.extra_args.get("replicas") {
                Some(Value::Number(n)) if n.is_finite() => Some(*n),
                _ => None,
            };
            let ha = matches!(node.extra_args.get("ha"), Some(Value::Bool(true)));
            match (replicas, ha) {
                (Some(n), true) => Some(format!("x{} · HA", format_replicas(n))),
                (Some(n), false) if n.to_bits() != 1.0_f64.to_bits() => {
                    Some(format!("x{}", format_replicas(n)))
                }
                (None, true) => Some(String::from("HA")),
                _ => None,
            }
        }
        NodeKind::Actor => (node.extra_args.get("external") == Some(&Value::Bool(true)))
            .then(|| String::from("external")),
        _ => None,
    }
}

fn prepare_arch_diagram(diagram: &ResolvedDiagram) -> (ResolvedDiagram, bool) {
    let mut prepared = diagram.clone();
    let mut synthesized_any = false;
    for node in &mut prepared.nodes {
        if let Some(sub) = synthesize_arch_sublabel(node) {
            node.sublabel = Some(sub);
            synthesized_any = true;
        }
    }
    (prepared, synthesized_any)
}

fn explicit_trust(node: &ResolvedNode) -> Option<String> {
    match node.extra_args.get("trust") {
        Some(Value::Str(raw)) => {
            let normalized = raw.trim().to_ascii_lowercase();
            (!normalized.is_empty()).then_some(normalized)
        }
        _ => None,
    }
}

fn resolve_trust_domain(node_id: &str, node_map: &BTreeMap<&str, &ResolvedNode>) -> Option<String> {
    let mut visited = BTreeSet::new();
    let mut cursor = Some(node_id);
    while let Some(id) = cursor {
        if !visited.insert(id) {
            break;
        }
        let node = node_map.get(id)?;
        if id == node_id
            && node.kind == NodeKind::Actor
            && node.extra_args.get("external") == Some(&Value::Bool(true))
        {
            return Some(String::from("external"));
        }
        if let Some(trust) = explicit_trust(node) {
            return Some(trust);
        }
        cursor = node.parent_id.as_deref();
    }
    None
}

fn is_arch_dep_node(kind: NodeKind) -> bool {
    matches!(
        kind,
        NodeKind::Service | NodeKind::Store | NodeKind::Queue | NodeKind::Actor
    )
}

fn tarjan_scc<'a>(
    vertices: &[&'a str],
    adj: &BTreeMap<&'a str, BTreeSet<&'a str>>,
) -> Vec<Vec<&'a str>> {
    let n = vertices.len();
    let idx_of: BTreeMap<&'a str, usize> =
        vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let adj_idx: Vec<Vec<usize>> = vertices
        .iter()
        .map(|v| {
            adj.get(v)
                .into_iter()
                .flat_map(|nbrs| nbrs.iter())
                .filter_map(|nbr| idx_of.get(nbr).copied())
                .collect()
        })
        .collect();

    let mut index = 0usize;
    let mut indices: Vec<Option<usize>> = vec![None; n];
    let mut lowlink: Vec<usize> = vec![0; n];
    let mut on_stack: Vec<bool> = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut call_stack: Vec<(usize, usize)> = Vec::new();
    let mut sccs: Vec<Vec<&'a str>> = Vec::new();

    for start in 0..n {
        if indices[start].is_some() {
            continue;
        }
        indices[start] = Some(index);
        lowlink[start] = index;
        index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, next_edge)) = call_stack.last_mut() {
            let v = *v;
            if *next_edge < adj_idx[v].len() {
                let w = adj_idx[v][*next_edge];
                *next_edge += 1;
                if indices[w].is_none() {
                    indices[w] = Some(index);
                    lowlink[w] = index;
                    index += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w]
                    && let Some(wi) = indices[w]
                {
                    lowlink[v] = lowlink[v].min(wi);
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
                if indices[v] == Some(lowlink[v]) {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(vertices[w]);
                        if w == v {
                            break;
                        }
                    }
                    comp.sort_unstable();
                    sccs.push(comp);
                }
            }
        }
    }

    sccs
}

fn lint_arch_rules(diagram: &ResolvedDiagram, scene: &Scene2D) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let node_map: BTreeMap<&str, &ResolvedNode> =
        diagram.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let trust_map: BTreeMap<&str, Option<String>> = diagram
        .nodes
        .iter()
        .map(|n| (n.id.as_str(), resolve_trust_domain(&n.id, &node_map)))
        .collect();

    // Layer 1: Cross-trust-boundary flow without encrypted=true.
    for edge in &diagram.edges {
        let is_flow = edge.callee == "flow"
            || edge.role == EdgeRole::Flow
            || edge.extra_args.contains_key("encrypted")
            || edge.extra_args.contains_key("protocol");
        if !is_flow {
            continue;
        }
        let src_trust = trust_map
            .get(edge.source_id.as_str())
            .and_then(Option::as_deref);
        let dst_trust = trust_map
            .get(edge.target_id.as_str())
            .and_then(Option::as_deref);
        let crosses_boundary =
            src_trust != dst_trust && (src_trust.is_some() || dst_trust.is_some());
        if !crosses_boundary {
            continue;
        }
        if edge.extra_args.get("encrypted") != Some(&Value::Bool(true)) {
            let reason = match edge.extra_args.get("encrypted") {
                Some(Value::Bool(false)) => "encrypted=false",
                _ => "encrypted is undeclared",
            };
            let src_label = src_trust.unwrap_or("untagged");
            let dst_label = dst_trust.unwrap_or("untagged");
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::EvidenceCompleteness,
                severity: Severity::Error,
                target: Some(edge.id.clone()),
                location: Some(Location {
                    page: None,
                    line: line_opt(&edge.provenance),
                    bbox: None,
                }),
                message: format!(
                    "Cross-trust-boundary flow `{}` ({src_label} -> {dst_label}) violates encryption policy: {reason}.",
                    edge.id
                ),
                measured: None,
                limit: None,
                hint: Some(String::from(
                    "Set encrypted=true on cross-trust-boundary flows (e.g., TLS/mTLS), or place source and target in the same trust domain.",
                )),
            });
        }
    }

    // Layer 1: Declared spof=false or ha=true with replicas < 2.
    for node in &diagram.nodes {
        if !matches!(
            node.kind,
            NodeKind::Service | NodeKind::Store | NodeKind::Queue
        ) {
            continue;
        }
        let ha_declared = node.extra_args.get("ha") == Some(&Value::Bool(true));
        let no_spof_declared = node.extra_args.get("spof") == Some(&Value::Bool(false));
        if !ha_declared && !no_spof_declared {
            continue;
        }
        let replicas = match node.extra_args.get("replicas") {
            Some(Value::Number(n)) if n.is_finite() => *n,
            _ => 1.0,
        };
        if replicas < 2.0 {
            let claim = match (ha_declared, no_spof_declared) {
                (true, true) => "ha=true, spof=false",
                (true, false) => "ha=true",
                (false, true) => "spof=false",
                (false, false) => unreachable!(),
            };
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::EvidenceCompleteness,
                severity: Severity::Error,
                target: Some(node.id.clone()),
                location: Some(Location {
                    page: None,
                    line: line_opt(&node.provenance),
                    bbox: None,
                }),
                message: format!(
                    "Node `{}` declares {claim} but has replicas={}; redundancy requires at least 2 replicas.",
                    node.id,
                    format_replicas(replicas)
                ),
                measured: Some(replicas),
                limit: Some(2.0),
                hint: Some(String::from(
                    "Increase replicas to at least 2, or remove ha=true / spof=false.",
                )),
            });
        }
    }

    // Layer 2: Cyclic service dependency (deterministic Tarjan SCC).
    let mut dep_vertices: BTreeSet<&str> = BTreeSet::new();
    for node in &diagram.nodes {
        if is_arch_dep_node(node.kind) {
            dep_vertices.insert(node.id.as_str());
        }
    }
    let mut adj: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for edge in &diagram.edges {
        let src_ok = node_map
            .get(edge.source_id.as_str())
            .is_some_and(|n| is_arch_dep_node(n.kind));
        let dst_ok = node_map
            .get(edge.target_id.as_str())
            .is_some_and(|n| is_arch_dep_node(n.kind));
        if src_ok && dst_ok {
            adj.entry(edge.source_id.as_str())
                .or_default()
                .insert(edge.target_id.as_str());
        }
    }
    let sorted_vertices: Vec<&str> = dep_vertices.into_iter().collect();
    let mut cycles: Vec<Vec<&str>> = tarjan_scc(&sorted_vertices, &adj)
        .into_iter()
        .filter(|comp| {
            comp.len() >= 2
                || (comp.len() == 1 && adj.get(comp[0]).is_some_and(|nbrs| nbrs.contains(comp[0])))
        })
        .collect();
    cycles.sort_by(|a, b| a[0].cmp(b[0]));

    for comp in cycles {
        let first_line = node_map.get(comp[0]).and_then(|n| line_opt(&n.provenance));
        let members = comp.join(", ");
        diagnostics.push(Diagnostic {
            code: DiagnosticCode::EvidenceCompleteness,
            severity: Severity::Warning,
            target: Some(comp[0].to_owned()),
            location: Some(Location {
                page: None,
                line: first_line,
                bbox: None,
            }),
            message: format!("Cyclic service dependency detected among [{members}]."),
            measured: Some(comp.len() as f64),
            limit: Some(0.0),
            hint: Some(String::from(
                "Break the dependency cycle via an event queue, interface inversion, or clearer ownership boundary.",
            )),
        });
    }

    // Physical conflicts depend on the final slots of both directions. Keep
    // them independent of the logical source-only fan-out budget below.
    diagnostics.extend(crate::lint::terminal_diagnostics(scene));

    // Layer 2: Directed port fan-out > 4 across routed source ports.
    let mut fanout: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for edge in &scene.edges {
        *fanout
            .entry((edge.source_id.as_str(), edge.source_port.as_str()))
            .or_insert(0) += 1;
    }
    for ((node_id, port), count) in fanout {
        if count > PORT_FANOUT_LIMIT {
            let line = node_map.get(node_id).and_then(|n| line_opt(&n.provenance));
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::Clearance,
                severity: Severity::Warning,
                target: Some(format!("{node_id}.{port}")),
                location: Some(Location {
                    page: None,
                    line,
                    bbox: None,
                }),
                message: format!(
                    "Port `{node_id}.{port}` has fan-out {count}, exceeding recommended limit {PORT_FANOUT_LIMIT}."
                ),
                measured: Some(count as f64),
                limit: Some(PORT_FANOUT_LIMIT as f64),
                hint: Some(String::from(
                    "Distribute connections across multiple ports or introduce an intermediate aggregator node.",
                )),
            });
        }
    }

    // Layer 2: Orphan empty zone.
    let parent_ids: BTreeSet<&str> = diagram
        .nodes
        .iter()
        .filter_map(|n| n.parent_id.as_deref())
        .collect();
    for node in &diagram.nodes {
        if node.kind == NodeKind::Zone && !parent_ids.contains(node.id.as_str()) {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::DataInkHygiene,
                severity: Severity::Warning,
                target: Some(node.id.clone()),
                location: Some(Location {
                    page: None,
                    line: line_opt(&node.provenance),
                    bbox: None,
                }),
                message: format!("Zone `{}` is empty and contains no child nodes.", node.id),
                measured: Some(0.0),
                limit: Some(1.0),
                hint: Some(String::from(
                    "Add at least one child node inside this zone or remove the unused container.",
                )),
            });
        }
    }

    // Layer 2: Unlabeled flow (structurally deduplicated against check_arrow_semantics,
    // which already checks all EdgeRole::Flow and EdgeRole::Causal edges).
    let mut flow_edges_sorted: Vec<_> = diagram
        .edges
        .iter()
        .filter(|e| e.callee == "flow" && !matches!(e.role, EdgeRole::Flow | EdgeRole::Causal))
        .collect();
    flow_edges_sorted.sort_by(|a, b| a.id.cmp(&b.id));

    for edge in flow_edges_sorted {
        let is_unlabeled = edge
            .label
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty();
        if is_unlabeled {
            diagnostics.push(Diagnostic {
                code: DiagnosticCode::EvidenceCompleteness,
                severity: Severity::Warning,
                target: Some(edge.id.clone()),
                location: Some(Location {
                    page: None,
                    line: line_opt(&edge.provenance),
                    bbox: None,
                }),
                message: format!(
                    "Flow `{}` is missing a label describing the transmitted data or protocol.",
                    edge.id
                ),
                measured: None,
                limit: None,
                hint: Some(String::from(
                    "Add an explicit label (e.g., label=\"HTTPS\" or label=\"publish\").",
                )),
            });
        }
    }

    diagnostics
}

#[cfg_attr(
    target_pointer_width = "64",
    expect(
        clippy::large_enum_variant,
        reason = "short-lived local build attempt holding the resolved Scene2D"
    )
)]
enum ArchBuildAttempt {
    Solved {
        scene: Scene2D,
        diagnostics: Vec<Diagnostic>,
    },
    Overconstrained {
        diagnostics: Vec<Diagnostic>,
    },
}

impl ArchBuildAttempt {
    fn fit_error_count(&self) -> usize {
        let diags = match self {
            Self::Solved { diagnostics, .. } | Self::Overconstrained { diagnostics } => diagnostics,
        };
        diags
            .iter()
            .filter(|d| {
                d.severity == Severity::Error
                    && matches!(
                        d.code,
                        DiagnosticCode::Overconstrained
                            | DiagnosticCode::Clipping
                            | DiagnosticCode::Overflow
                    )
            })
            .count()
    }
}

fn try_build_arch_attempt(
    authored: &ResolvedDiagram,
    candidate: &ResolvedDiagram,
    fonts: &FontRegistry,
) -> Result<ArchBuildAttempt, CompileError> {
    match compile_figure(candidate, fonts) {
        Ok(built) => {
            let diagnostics = lint_figure_scene_with_fonts(
                authored,
                &built.scene,
                &built.overflows,
                &built.edge_crossings,
                Some(fonts),
            );
            Ok(ArchBuildAttempt::Solved {
                scene: built.scene,
                diagnostics,
            })
        }
        Err(FigureBuildError::Overconstrained(conflicts)) => {
            let mut diagnostics = diagnostics_for_overconstrained(&conflicts);
            diagnostics.extend(diagnostics_for_dangling_endpoints(
                &authored.dangling_endpoints,
            ));
            Ok(ArchBuildAttempt::Overconstrained { diagnostics })
        }
        Err(FigureBuildError::Font(err)) => Err(CompileError::Font(err)),
        Err(FigureBuildError::RangeExceeded { message, span }) => {
            Err(CompileError::Sema(SemaError {
                message,
                span,
                hint: Some(String::from(
                    "Reduce node padding, font size, or label length so derived bounds stay within solver limits.",
                )),
            }))
        }
        Err(FigureBuildError::SolverInternal(msg)) => Err(CompileError::SolverInternal(msg)),
    }
}

/// Compiles a validated `pack("arch")` diagram.
pub fn compile_arch(
    diagram: ResolvedDiagram,
    fonts: &FontRegistry,
    cfg: CompileConfig,
) -> Result<CompileOutput, CompileError> {
    let (prepared, synthesized_any) = prepare_arch_diagram(&diagram);
    let mut chosen = try_build_arch_attempt(&diagram, &prepared, fonts)?;
    let primary_fit_errors = chosen.fit_error_count();
    if synthesized_any
        && (matches!(chosen, ArchBuildAttempt::Overconstrained { .. }) || primary_fit_errors > 0)
    {
        let fallback = try_build_arch_attempt(&diagram, &diagram, fonts)?;
        if fallback.fit_error_count() < primary_fit_errors {
            chosen = fallback;
        }
    }

    match chosen {
        ArchBuildAttempt::Solved {
            scene,
            mut diagnostics,
        } => {
            let arch_diags = lint_arch_rules(&diagram, &scene);
            diagnostics.extend(arch_diags);
            let report = build_lint_report(diagnostics, cfg.strict, cfg.elapsed_ms);
            Ok(CompileOutput {
                diagram,
                scene: Some(scene),
                report,
            })
        }
        ArchBuildAttempt::Overconstrained { diagnostics } => {
            let report = build_lint_report(diagnostics, cfg.strict, cfg.elapsed_ms);
            Ok(CompileOutput {
                diagram,
                scene: None,
                report,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use sculta_core::lint::{DiagnosticCode, Severity};
    use sculta_core::mcp::ExitCode;
    use sculta_scene2d::{EdgeRole, FontRegistry, parse_dxf_summary, render_dxf, render_svg};

    use super::{compile_arch, format_replicas, lint_arch_rules};
    use crate::ast::Value;
    use crate::compile::{CompileConfig, compile_source};
    use crate::parser::parse;
    use crate::sema::analyze;
    use crate::topics::topic_reference;

    fn test_fonts() -> FontRegistry {
        FontRegistry::from_slices([
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-Regular.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/IBMPlexSans-SemiBold.otf").as_slice(),
            include_bytes!("../../sculta-scene2d/assets/fonts/JetBrainsMono-Regular.ttf")
                .as_slice(),
        ])
    }

    #[test]
    fn recipe_pack_arch_compiles_cleanly_deterministically_with_dxf_roundtrip() {
        let topic = topic_reference("pack:arch").expect("pack:arch topic");
        let recipe = topic["recipe"].as_str().expect("recipe string");
        let fonts = test_fonts();

        let out_a = compile_source(recipe, &fonts, CompileConfig::default())
            .expect("RECIPE_PACK_ARCH must compile");
        let out_b = compile_source(recipe, &fonts, CompileConfig::default())
            .expect("repeat compile must succeed");

        assert!(
            out_a.report.ok && out_a.report.is_clean(),
            "RECIPE_PACK_ARCH must have 0 errors and 0 warnings, got errors={:?} warnings={:?}",
            out_a.report.errors,
            out_a.report.warnings
        );
        assert_eq!(out_a.exit_code(), ExitCode::Success);

        let scene_a = out_a.scene.expect("scene present");
        let scene_b = out_b.scene.expect("scene present");

        // Verify Layer 3 synthesized sublabels.
        let sub_of = |id: &str| {
            scene_a
                .nodes
                .iter()
                .find(|n| n.id == id)
                .and_then(|n| n.sublabel.as_deref())
        };
        assert_eq!(sub_of("user"), Some("external"));
        assert_eq!(sub_of("dmz"), Some("trust: dmz"));
        assert_eq!(sub_of("gw"), Some("x2 · HA"));
        assert_eq!(sub_of("core"), Some("trust: private"));
        assert_eq!(sub_of("jobs"), Some("x3 · HA"));
        assert_eq!(sub_of("db"), Some("pg17"));

        let svg_a = render_svg(&scene_a);
        let svg_b = render_svg(&scene_b);
        assert_eq!(svg_a, svg_b, "arch SVG output must be byte-identical");
        assert!(svg_a.contains("<svg"));

        let dxf = render_dxf(&scene_a).expect("DXF export must succeed");
        let summary = parse_dxf_summary(&dxf).expect("DXF summary parse must succeed");
        assert_eq!(summary.acad_version, "AC1024");
        assert_eq!(summary.insunits, 0);
        assert!(!summary.entity_counts.is_empty());

        #[cfg(feature = "bundled-fonts")]
        {
            let (png, w, h) =
                sculta_scene2d::render_png_proof(&scene_a, &FontRegistry::bundled(), 640)
                    .expect("PNG proof must render");
            assert!(w > 0 && h > 0);
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        }
    }

    #[test]
    fn fixed_size_and_explicit_sublabel_skip_synthesis() {
        let src = r#"
pack("arch")
units("px")

z = zone("Core", trust="private") {
    a = service("Fixed", w=120, h=60, replicas=3, ha=true)
    b = store("Custom", engine="pg17", sublabel="primary") | east_of(a, gap=64) | align_y(a)
}
"#;
        let out =
            compile_source(src, &test_fonts(), CompileConfig::default()).expect("should compile");
        let scene = out.scene.expect("scene present");
        let node_a = scene.nodes.iter().find(|n| n.id == "a").expect("node a");
        let node_b = scene.nodes.iter().find(|n| n.id == "b").expect("node b");
        assert_eq!(node_a.sublabel, None);
        assert_eq!(node_b.sublabel.as_deref(), Some("primary"));
    }

    #[test]
    fn cross_trust_boundary_encryption_enforcement() {
        let fonts = test_fonts();

        // Cross-trust with encrypted=false -> Error.
        let src_false = r#"
pack("arch")
z1 = zone("DMZ", trust="dmz") {
    gw = service("Gateway")
}
z2 = zone("Core", trust="private") | east_of(z1, gap=72) {
    api = service("API")
}
flow(gw.east -> api.west, id="f_false", encrypted=false, label="rpc")
"#;
        let out_false = compile_source(src_false, &fonts, CompileConfig::default())
            .expect("compiles with lint error");
        assert_eq!(out_false.exit_code(), ExitCode::StrictLintFailure);
        assert!(out_false.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("f_false")
                && d.message.contains("dmz")
                && d.message.contains("private")
        }));

        // Cross-trust with omitted encrypted -> Error.
        let src_omit = r#"
pack("arch")
z1 = zone("DMZ", trust="dmz") {
    gw = service("Gateway")
}
z2 = zone("Core", trust="private") | east_of(z1, gap=72) {
    api = service("API")
}
flow(gw.east -> api.west, id="f_omit", label="rpc")
"#;
        let out_omit = compile_source(src_omit, &fonts, CompileConfig::default())
            .expect("compiles with lint error");
        assert_eq!(out_omit.exit_code(), ExitCode::StrictLintFailure);
        assert!(out_omit.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("f_omit")
                && d.message.contains("undeclared")
        }));

        // External actor -> trusted zone unencrypted -> Error.
        let src_ext = r#"
pack("arch")
u = actor("Customer", external=true)
z = zone("Core", trust="private") | east_of(u, gap=72) {
    api = service("API")
}
flow(u.east -> api.west, id="f_ext", label="https")
"#;
        let out_ext = compile_source(src_ext, &fonts, CompileConfig::default())
            .expect("compiles with lint error");
        assert_eq!(out_ext.exit_code(), ExitCode::StrictLintFailure);
        assert!(out_ext.report.errors.iter().any(|d| {
            d.code == DiagnosticCode::EvidenceCompleteness
                && d.severity == Severity::Error
                && d.target.as_deref() == Some("f_ext")
                && d.message.contains("external")
                && d.message.contains("private")
        }));

        // Same trust unencrypted -> Allowed.
        let src_same = r#"
pack("arch")
z = zone("Core", trust="private") {
    a = service("Svc A")
    b = service("Svc B") | east_of(a, gap=72) | align_y(a)
}
flow(a.east -> b.west, id="f_same", encrypted=false, label="internal")
"#;
        let out_same = compile_source(src_same, &fonts, CompileConfig::default())
            .expect("same-trust unencrypted compiles");
        assert!(
            out_same.report.ok && out_same.report.is_clean(),
            "same-trust unencrypted should be clean, got {:?}",
            out_same.report
        );

        // Cross-trust with encrypted=true -> Clean.
        let src_enc = r#"
pack("arch")
z1 = zone("DMZ", trust="dmz") {
    gw = service("Gateway")
}
z2 = zone("Core", trust="private") | east_of(z1, gap=72) {
    api = service("API")
}
flow(gw.east -> api.west, id="f_enc", encrypted=true, label="mTLS")
"#;
        let out_enc = compile_source(src_enc, &fonts, CompileConfig::default())
            .expect("cross-trust encrypted compiles");
        assert!(
            out_enc.report.ok && out_enc.report.is_clean(),
            "cross-trust encrypted=true should be clean, got {:?}",
            out_enc.report
        );
    }

    #[test]
    fn ha_and_spof_replica_policy_checks() {
        let fonts = test_fonts();

        let src_fail = r#"
pack("arch")
s1 = service("One", ha=true, replicas=1)
s2 = store("Two", ha=true) | east_of(s1, gap=64) | align_y(s1)
s3 = queue("Three", spof=false, replicas=1) | east_of(s2, gap=64) | align_y(s2)
"#;
        let out_fail = compile_source(src_fail, &fonts, CompileConfig::default())
            .expect("compiles with replica errors");
        assert_eq!(out_fail.exit_code(), ExitCode::StrictLintFailure);

        for target in ["s1", "s2", "s3"] {
            assert!(
                out_fail.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::EvidenceCompleteness
                        && d.severity == Severity::Error
                        && d.target.as_deref() == Some(target)
                        && d.measured == Some(1.0)
                        && d.limit == Some(2.0)
                }),
                "expected replica policy error for `{target}`, got {:?}",
                out_fail.report.errors
            );
        }

        let src_ok = r#"
pack("arch")
s1 = service("One", ha=true, spof=false, replicas=2)
s2 = store("Two", ha=true, replicas=2) | east_of(s1, gap=64) | align_y(s1)
s3 = queue("Three", spof=false, replicas=3) | east_of(s2, gap=64) | align_y(s2)
"#;
        let out_ok = compile_source(src_ok, &fonts, CompileConfig::default())
            .expect("valid replicas compile");
        assert!(
            out_ok.report.ok && out_ok.report.is_clean(),
            "expected clean report for replicas >= 2, got {:?}",
            out_ok.report
        );
    }

    #[test]
    fn cyclic_service_dependency_warnings_and_acyclic_clean() {
        let fonts = test_fonts();

        // 2-cycle.
        let src_2 = r#"
pack("arch")
a = service("A")
b = service("B") | east_of(a, gap=72) | align_y(a)
flow(a.east -> b.west, label="call")
flow(b.south -> a.south, label="cb")
"#;
        let out_2 = compile_source(src_2, &fonts, CompileConfig::default()).expect("2-cycle");
        assert!(out_2.report.ok);
        let c2: Vec<_> = out_2
            .report
            .warnings
            .iter()
            .filter(|d| {
                d.code == DiagnosticCode::EvidenceCompleteness
                    && d.message.contains("Cyclic service dependency")
            })
            .collect();
        assert_eq!(c2.len(), 1, "expected 1 cycle warning, got {c2:?}");
        assert!(c2[0].message.contains("a, b"));

        // 3-cycle.
        let src_3 = r#"
pack("arch")
a = service("A")
b = service("B") | east_of(a, gap=72) | align_y(a)
c = service("C") | east_of(b, gap=72) | align_y(b)
flow(a.east -> b.west, label="ab")
flow(b.east -> c.west, label="bc")
flow(c.south -> a.south, label="ca")
"#;
        let out_3 = compile_source(src_3, &fonts, CompileConfig::default()).expect("3-cycle");
        let c3: Vec<_> = out_3
            .report
            .warnings
            .iter()
            .filter(|d| {
                d.code == DiagnosticCode::EvidenceCompleteness
                    && d.message.contains("Cyclic service dependency")
            })
            .collect();
        assert_eq!(c3.len(), 1, "expected 1 cycle warning, got {c3:?}");
        assert!(c3[0].message.contains("a, b, c"));

        // Self-loop.
        let src_self = r#"
pack("arch")
a = service("A")
flow(a.east -> a.north, label="retry")
"#;
        let out_self =
            compile_source(src_self, &fonts, CompileConfig::default()).expect("self-loop");
        let cself: Vec<_> = out_self
            .report
            .warnings
            .iter()
            .filter(|d| {
                d.code == DiagnosticCode::EvidenceCompleteness
                    && d.message.contains("Cyclic service dependency")
            })
            .collect();
        assert_eq!(
            cself.len(),
            1,
            "expected 1 self-loop warning, got {cself:?}"
        );
        assert!(cself[0].message.contains("[a]"));

        // Acyclic DAG -> clean.
        let src_dag = r#"
pack("arch")
a = service("A")
b = service("B") | east_of(a, gap=72) | align_y(a)
c = store("C") | east_of(b, gap=72) | align_y(b)
flow(a.east -> b.west, label="ab")
flow(b.east -> c.west, label="bc")
"#;
        let out_dag = compile_source(src_dag, &fonts, CompileConfig::default()).expect("dag");
        assert!(
            !out_dag
                .report
                .warnings
                .iter()
                .any(|d| d.message.contains("Cyclic service dependency")),
            "acyclic DAG must not warn on cycles: {:?}",
            out_dag.report.warnings
        );
    }

    #[test]
    fn port_fanout_warning_threshold_four_vs_five() {
        let fonts = test_fonts();

        let src_4 = r#"
pack("arch")
hub = service("Hub")
t1 = service("T1") | east_of(hub, gap=96) | north_of(hub, gap=60)
t2 = service("T2") | east_of(hub, gap=96) | align_y(hub)
t3 = service("T3") | east_of(hub, gap=96) | south_of(t2, gap=40)
t4 = service("T4") | east_of(hub, gap=96) | south_of(t3, gap=40)
flow(hub.east -> t1.west, label="f1")
flow(hub.east -> t2.west, label="f2")
flow(hub.east -> t3.west, label="f3")
flow(hub.east -> t4.west, label="f4")
"#;
        let out_4 = compile_source(src_4, &fonts, CompileConfig::default()).expect("fanout 4");
        assert!(
            !out_4.report.warnings.iter().any(|d| {
                d.code == DiagnosticCode::Clearance && d.target.as_deref() == Some("hub.east")
            }),
            "fan-out 4 must not warn: {:?}",
            out_4.report.warnings
        );

        let src_5 = r#"
pack("arch")
hub = service("Hub")
t1 = service("T1") | east_of(hub, gap=96) | north_of(hub, gap=96)
t2 = service("T2") | east_of(hub, gap=96) | south_of(t1, gap=36)
t3 = service("T3") | east_of(hub, gap=96) | south_of(t2, gap=36)
t4 = service("T4") | east_of(hub, gap=96) | south_of(t3, gap=36)
t5 = service("T5") | east_of(hub, gap=96) | south_of(t4, gap=36)
flow(hub.east -> t1.west, label="f1")
flow(hub.east -> t2.west, label="f2")
flow(hub.east -> t3.west, label="f3")
flow(hub.east -> t4.west, label="f4")
flow(hub.east -> t5.west, label="f5")
"#;
        let out_5 = compile_source(src_5, &fonts, CompileConfig::default()).expect("fanout 5");
        assert!(
            out_5.report.warnings.iter().any(|d| {
                d.code == DiagnosticCode::Clearance
                    && d.severity == Severity::Warning
                    && d.target.as_deref() == Some("hub.east")
                    && d.measured == Some(5.0)
                    && d.limit == Some(4.0)
            }),
            "fan-out 5 must warn with measured=5.0, limit=4.0: {:?}",
            out_5.report.warnings
        );
    }

    #[test]
    fn orphan_empty_zone_emits_data_ink_hygiene_warning() {
        let src = r#"
pack("arch")
empty = zone("Unused", trust="dmz") {}
"#;
        let out =
            compile_source(src, &test_fonts(), CompileConfig::default()).expect("orphan zone");
        assert!(out.report.ok);
        assert!(out.report.warnings.iter().any(|d| {
            d.code == DiagnosticCode::DataInkHygiene
                && d.severity == Severity::Warning
                && d.target.as_deref() == Some("empty")
        }));
    }

    #[test]
    fn unlabeled_flow_warns_exactly_once_without_duplication() {
        let src = r#"
pack("arch")
a = service("A")
b = service("B") | east_of(a, gap=72) | align_y(a)
c = service("C") | east_of(b, gap=72) | align_y(b)
d = service("D") | east_of(c, gap=72) | align_y(c)
flow(a.east -> b.west, id="f_default_role")
flow(b.east -> c.west, id="f_causal_role", role="causal")
flow(c.east -> d.west, id="f_assoc_role", role="assoc")
"#;
        let out =
            compile_source(src, &test_fonts(), CompileConfig::default()).expect("unlabeled flows");
        assert!(out.report.ok);

        let count_for = |id: &str| {
            out.report
                .warnings
                .iter()
                .filter(|d| {
                    d.code == DiagnosticCode::EvidenceCompleteness
                        && d.severity == Severity::Warning
                        && d.target.as_deref() == Some(id)
                })
                .count()
        };
        assert_eq!(
            count_for("f_default_role"),
            1,
            "default flow role must emit exactly 1 unlabeled warning: {:?}",
            out.report.warnings
        );
        assert_eq!(
            count_for("f_causal_role"),
            1,
            "flow with role=\"causal\" must emit exactly 1 unlabeled warning: {:?}",
            out.report.warnings
        );
        assert_eq!(
            count_for("f_assoc_role"),
            1,
            "flow with role=\"assoc\" must still emit exactly 1 unlabeled warning: {:?}",
            out.report.warnings
        );

        // P3-3 structural dedup proof: lint_arch_rules itself does not inspect English message
        // text and emits an unlabeled-flow warning ONLY for non-(Flow|Causal) flow() edges.
        let scene = out.scene.as_ref().expect("scene present");
        let arch_only = lint_arch_rules(&out.diagram, scene);
        let arch_targets: Vec<Option<&str>> = arch_only
            .iter()
            .filter(|d| {
                d.code == DiagnosticCode::EvidenceCompleteness && d.severity == Severity::Warning
            })
            .map(|d| d.target.as_deref())
            .collect();
        assert_eq!(
            arch_targets,
            vec![Some("f_assoc_role")],
            "lint_arch_rules must structurally skip Flow/Causal edges and warn only on assoc flow"
        );
    }

    #[test]
    fn c1_external_actor_precedence_over_explicit_trust() {
        let fonts = test_fonts();

        let assert_single_policy_error = |src: &str, edge_id: &str, case: &str| {
            let out = compile_source(src, &fonts, CompileConfig::default())
                .unwrap_or_else(|e| panic!("{case}: expected compile output, got {e}"));
            assert_eq!(
                out.exit_code(),
                ExitCode::StrictLintFailure,
                "{case}: expected strict exit 3, got {:?}",
                out.report
            );
            let policy_errs: Vec<_> = out
                .report
                .errors
                .iter()
                .filter(|d| {
                    d.code == DiagnosticCode::EvidenceCompleteness
                        && d.severity == Severity::Error
                        && d.target.as_deref() == Some(edge_id)
                })
                .collect();
            assert_eq!(
                policy_errs.len(),
                1,
                "{case}: expected exactly 1 policy error on `{edge_id}`, got {:?}",
                out.report.errors
            );
            assert!(
                policy_errs[0].message.contains("external")
                    && policy_errs[0].message.contains("private"),
                "{case}: expected external <-> private message, got {:?}",
                policy_errs[0].message
            );
        };

        // 1. Top-level external actor with conflicting trust="private" -> private zone (encrypted=false).
        assert_single_policy_error(
            r#"
pack("arch")
u = actor("User", external=true, trust="private")
z = zone("Core", trust="private") | east_of(u, gap=96) {
    a = service("API")
}
flow(u.east -> a.west, id="e_fwd_false", label="rpc", encrypted=false)
"#,
            "e_fwd_false",
            "top-level external actor -> private zone (encrypted=false)",
        );

        // 2. Same with omitted encrypted.
        assert_single_policy_error(
            r#"
pack("arch")
u = actor("User", external=true, trust="private")
z = zone("Core", trust="private") | east_of(u, gap=96) {
    a = service("API")
}
flow(u.east -> a.west, id="e_fwd_omit", label="rpc")
"#,
            "e_fwd_omit",
            "top-level external actor -> private zone (encrypted omitted)",
        );

        // 3. Reverse direction: private zone -> external actor with trust="private".
        assert_single_policy_error(
            r#"
pack("arch")
u = actor("User", external=true, trust="private")
z = zone("Core", trust="private") | east_of(u, gap=96) {
    a = service("API")
}
flow(a.west -> u.east, id="e_rev_false", label="webhook", encrypted=false)
"#,
            "e_rev_false",
            "private zone -> external actor (encrypted=false)",
        );

        // 4. Nested external actor inside private zone (both directions + omitted encryption).
        assert_single_policy_error(
            r#"
pack("arch")
z = zone("Core", trust="private") {
    u = actor("Partner", external=true, trust="private")
    a = service("API") | east_of(u, gap=96) | align_y(u)
}
flow(u.east -> a.west, id="e_nested_fwd", label="rpc")
"#,
            "e_nested_fwd",
            "nested external actor -> sibling in private zone",
        );

        assert_single_policy_error(
            r#"
pack("arch")
z = zone("Core", trust="private") {
    u = actor("Partner", external=true, trust="private")
    a = service("API") | east_of(u, gap=96) | align_y(u)
}
flow(a.west -> u.east, id="e_nested_rev", label="resp", encrypted=false)
"#,
            "e_nested_rev",
            "sibling in private zone -> nested external actor",
        );

        // 5. Overridden role="assoc" on flow still enforces policy.
        assert_single_policy_error(
            r#"
pack("arch")
u = actor("User", external=true, trust="private")
z = zone("Core", trust="private") | east_of(u, gap=96) {
    a = service("API")
}
flow(u.east -> a.west, id="e_assoc", role="assoc", label="rpc", encrypted=false)
"#,
            "e_assoc",
            "flow with role=\"assoc\" still enforces external precedence",
        );

        // 6. encrypted=true is clean.
        let out_enc = compile_source(
            r#"
pack("arch")
u = actor("User", external=true, trust="private")
z = zone("Core", trust="private") | east_of(u, gap=96) {
    a = service("API")
}
flow(u.east -> a.west, id="e_ok", label="tls", encrypted=true)
"#,
            &fonts,
            CompileConfig::default(),
        )
        .expect("encrypted=true");
        assert!(
            out_enc.report.ok && out_enc.report.is_clean(),
            "encrypted=true must be clean: {:?}",
            out_enc.report
        );

        // 7. External-to-external is clean even with differing explicit trust tags.
        let out_ext_ext = compile_source(
            r#"
pack("arch")
u1 = actor("Browser", external=true, trust="private")
u2 = actor("Mobile", external=true, trust="dmz") | east_of(u1, gap=96) | align_y(u1)
flow(u1.east -> u2.west, id="e_ext_ext", label="p2p", encrypted=false)
"#,
            &fonts,
            CompileConfig::default(),
        )
        .expect("external-to-external");
        assert!(
            out_ext_ext.report.ok && out_ext_ext.report.is_clean(),
            "external-to-external must be clean: {:?}",
            out_ext_ext.report
        );

        // 8. Non-external actor with matching explicit trust is clean.
        let out_non_ext = compile_source(
            r#"
pack("arch")
u = actor("Admin", external=false, trust="private")
z = zone("Core", trust="private") | east_of(u, gap=96) {
    a = service("API")
}
flow(u.east -> a.west, id="e_internal", label="admin", encrypted=false)
"#,
            &fonts,
            CompileConfig::default(),
        )
        .expect("non-external matching trust");
        assert!(
            out_non_ext.report.ok && out_non_ext.report.is_clean(),
            "non-external actor with matching trust must be clean: {:?}",
            out_non_ext.report
        );
    }

    #[test]
    fn c3_bounded_fallback_drops_synthesized_sublabels_on_constrained_layouts() {
        let fonts = test_fonts();

        // 1. Tight fixed canvas (120x96).
        let out_canvas = compile_source(
            r#"
pack("arch")
canvas(w=120, h=96)
a = service("API", replicas=2, ha=true)
"#,
            &fonts,
            CompileConfig::default(),
        )
        .expect("fixed canvas 120x96");
        assert!(
            out_canvas.report.ok && out_canvas.report.is_clean(),
            "fixed canvas 120x96 should fall back cleanly, got {:?}",
            out_canvas.report
        );
        let scene_canvas = out_canvas.scene.expect("scene present");
        let a_canvas = scene_canvas
            .nodes
            .iter()
            .find(|n| n.id == "a")
            .expect("node a");
        assert_eq!(a_canvas.sublabel, None);

        // 2. Fixed parent zone (180x120).
        let out_zone = compile_source(
            r#"
pack("arch")
z = zone("Z", w=180, h=120, trust="dmz") {
    a = service("A", replicas=2, ha=true)
}
"#,
            &fonts,
            CompileConfig::default(),
        )
        .expect("fixed parent zone 180x120");
        assert!(
            out_zone.report.ok && out_zone.report.is_clean(),
            "fixed parent zone 180x120 should fall back cleanly, got {:?}",
            out_zone.report
        );
        let scene_zone = out_zone.scene.expect("scene present");
        let a_zone = scene_zone
            .nodes
            .iter()
            .find(|n| n.id == "a")
            .expect("node a");
        assert_eq!(a_zone.sublabel, None);

        // 3. Nested group with fixed grandparent: verify authored sublabel fails, synthesized falls back cleanly.
        let nested_with_authored_sub = r#"
pack("arch")
z = zone("Z", w=220, h=180, trust="dmz") {
    g = group("G") {
        a = service("A", replicas=2, ha=true, sublabel="x2 · HA")
    }
}
"#;
        let out_nested_authored =
            compile_source(nested_with_authored_sub, &fonts, CompileConfig::default())
                .expect("nested authored sublabel");
        assert_eq!(
            out_nested_authored.exit_code(),
            ExitCode::StrictLintFailure,
            "explicit sublabel in tight grandparent must still fail: {:?}",
            out_nested_authored.report
        );

        let nested_synthesized = r#"
pack("arch")
z = zone("Z", w=220, h=180, trust="dmz") {
    g = group("G") {
        a = service("A", replicas=2, ha=true)
    }
}
"#;
        let out_nested = compile_source(nested_synthesized, &fonts, CompileConfig::default())
            .expect("nested group with fixed grandparent");
        assert!(
            out_nested.report.ok && out_nested.report.is_clean(),
            "nested group with fixed grandparent should fall back cleanly, got {:?}",
            out_nested.report
        );
        let scene_nested = out_nested.scene.expect("scene present");
        let a_nested = scene_nested
            .nodes
            .iter()
            .find(|n| n.id == "a")
            .expect("node a");
        assert_eq!(a_nested.sublabel, None);

        // 4. Intentionally oversized authored label must still fail strict lint.
        let out_oversized = compile_source(
            r#"
pack("arch")
canvas(w=120, h=96)
a = service("An Intentionally Very Oversized Authored Label", replicas=2, ha=true)
"#,
            &fonts,
            CompileConfig::default(),
        )
        .expect("oversized authored label");
        assert_eq!(
            out_oversized.exit_code(),
            ExitCode::StrictLintFailure,
            "oversized authored label must still fail: {:?}",
            out_oversized.report
        );
        assert!(
            out_oversized
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Clipping),
            "expected Clipping error for oversized authored label, got {:?}",
            out_oversized.report.errors
        );

        // 5. Fallback must still enforce arch Layer 1 policies (e.g., HA/SPOF).
        let out_ha_fail = compile_source(
            r#"
pack("arch")
canvas(w=120, h=96)
a = service("API", replicas=1, ha=true)
"#,
            &fonts,
            CompileConfig::default(),
        )
        .expect("fallback still runs arch lints");
        assert_eq!(out_ha_fail.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out_ha_fail
                .report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::EvidenceCompleteness),
            "expected HA policy error even after geometry fallback, got {:?}",
            out_ha_fail.report.errors
        );
    }

    #[test]
    fn c6_directed_port_fanout_ignores_fanin_and_splits_across_ports() {
        let fonts = test_fonts();

        // 0 out / 5 in -> no directed warning. Closely spaced arrows still warn.
        let src_0_out_5_in = r#"
pack("arch")
hub = service("Hub")
t1 = service("T1") | east_of(hub, gap=96) | north_of(hub, gap=96)
t2 = service("T2") | east_of(hub, gap=96) | south_of(t1, gap=36)
t3 = service("T3") | east_of(hub, gap=96) | south_of(t2, gap=36)
t4 = service("T4") | east_of(hub, gap=96) | south_of(t3, gap=36)
t5 = service("T5") | east_of(hub, gap=96) | south_of(t4, gap=36)
flow(t1.west -> hub.east, label="f1")
flow(t2.west -> hub.east, label="f2")
flow(t3.west -> hub.east, label="f3")
flow(t4.west -> hub.east, label="f4")
flow(t5.west -> hub.east, label="f5")
"#;
        let out_0_5 =
            compile_source(src_0_out_5_in, &fonts, CompileConfig::default()).expect("0 out / 5 in");
        assert!(
            !out_0_5.report.warnings.iter().any(|d| {
                d.code == DiagnosticCode::Clearance
                    && d.limit == Some(4.)
                    && d.target.as_deref() == Some("hub.east")
            }),
            "0 out / 5 in must not trigger fan-out warning on hub.east: {:?}",
            out_0_5.report.warnings
        );

        // 4 out / 1 in -> no directed warning.
        let src_4_out_1_in = r#"
pack("arch")
hub = service("Hub")
t1 = service("T1") | east_of(hub, gap=96) | north_of(hub, gap=96)
t2 = service("T2") | east_of(hub, gap=96) | south_of(t1, gap=36)
t3 = service("T3") | east_of(hub, gap=96) | south_of(t2, gap=36)
t4 = service("T4") | east_of(hub, gap=96) | south_of(t3, gap=36)
t5 = service("T5") | east_of(hub, gap=96) | south_of(t4, gap=36)
flow(hub.east -> t1.west, label="f1")
flow(hub.east -> t2.west, label="f2")
flow(hub.east -> t3.west, label="f3")
flow(hub.east -> t4.west, label="f4")
flow(t5.west -> hub.east, label="f5")
"#;
        let out_4_1 =
            compile_source(src_4_out_1_in, &fonts, CompileConfig::default()).expect("4 out / 1 in");
        assert!(
            !out_4_1.report.warnings.iter().any(|d| {
                d.code == DiagnosticCode::Clearance
                    && d.limit == Some(4.)
                    && d.target.as_deref() == Some("hub.east")
            }),
            "4 out / 1 in must not trigger fan-out warning on hub.east: {:?}",
            out_4_1.report.warnings
        );

        // 6 outgoing split across 2 source ports (3 on hub.east, 3 on hub.south) -> clean.
        let src_split = r#"
pack("arch")
hub = service("Hub")
e1 = service("E1") | east_of(hub, gap=96) | north_of(hub, gap=48)
e2 = service("E2") | east_of(hub, gap=96) | align_y(hub)
e3 = service("E3") | east_of(hub, gap=96) | south_of(e2, gap=36)
s1 = service("S1") | south_of(hub, gap=96) | align_left(hub)
s2 = service("S2") | south_of(hub, gap=96) | east_of(s1, gap=36)
s3 = service("S3") | south_of(hub, gap=96) | east_of(s2, gap=36)
flow(hub.east -> e1.west, label="e1")
flow(hub.east -> e2.west, label="e2")
flow(hub.east -> e3.west, label="e3")
flow(hub.south -> s1.north, label="s1")
flow(hub.south -> s2.north, label="s2")
flow(hub.south -> s3.north, label="s3")
"#;
        let out_split =
            compile_source(src_split, &fonts, CompileConfig::default()).expect("split 2 ports");
        assert!(
            !out_split
                .report
                .warnings
                .iter()
                .any(|d| d.code == DiagnosticCode::Clearance),
            "3+3 split across hub.east and hub.south must not warn: {:?}",
            out_split.report.warnings
        );
    }

    #[test]
    fn p1_1_c8_and_p2_1_direct_ir_replica_bounds_lossless_formatting_and_edge_policy() {
        let fonts = test_fonts();

        assert_eq!(format_replicas(1.0), "1");
        assert_eq!(format_replicas(1.0000000001), "1.0000000001");
        assert_eq!(format_replicas(1.5), "1.5");
        assert_eq!(format_replicas(2.0), "2");

        let base_src = r#"
pack("arch")
s_ha = service("SvcHA", ha=true, replicas=2)
s_plain = service("SvcPlain", replicas=2) | east_of(s_ha, gap=72) | align_y(s_ha)
q_spof = queue("Queue", spof=false, replicas=2) | east_of(s_plain, gap=72) | align_y(s_plain)
st_ha = store("Store", ha=true, replicas=2) | east_of(q_spof, gap=72) | align_y(q_spof)
"#;
        let base_prog = parse(base_src).expect("base arch parses");
        let base_diag = analyze(&base_prog).expect("base arch analyzes");

        for (val, expected_fail, expected_ha_sub, expected_plain_sub, expected_q_sub) in [
            (1.0_f64, true, Some("x1 · HA"), None, None),
            (
                1.0000000001_f64,
                true,
                Some("x1.0000000001 · HA"),
                Some("x1.0000000001"),
                Some("x1.0000000001"),
            ),
            (1.5_f64, true, Some("x1.5 · HA"), Some("x1.5"), Some("x1.5")),
            (2.0_f64, false, Some("x2 · HA"), Some("x2"), Some("x2")),
        ] {
            let mut diag = base_diag.clone();
            for node in &mut diag.nodes {
                node.extra_args
                    .insert(String::from("replicas"), Value::Number(val));
            }
            let out = compile_arch(diag, &fonts, CompileConfig::default())
                .expect("direct IR compile_arch");
            let scene = out.scene.as_ref().expect("scene present");
            let sub_of = |id: &str| {
                scene
                    .nodes
                    .iter()
                    .find(|n| n.id == id)
                    .and_then(|n| n.sublabel.as_deref())
            };
            assert_eq!(sub_of("s_ha"), expected_ha_sub, "s_ha sublabel for {val}");
            assert_eq!(
                sub_of("s_plain"),
                expected_plain_sub,
                "s_plain sublabel for {val}"
            );
            assert_eq!(
                sub_of("q_spof"),
                expected_q_sub,
                "q_spof sublabel for {val}"
            );

            if expected_fail {
                assert_eq!(
                    out.exit_code(),
                    ExitCode::StrictLintFailure,
                    "replicas={val} must fail HA/SPOF"
                );
                for target in ["s_ha", "q_spof", "st_ha"] {
                    assert!(
                        out.report.errors.iter().any(|d| {
                            d.code == DiagnosticCode::EvidenceCompleteness
                                && d.severity == Severity::Error
                                && d.target.as_deref() == Some(target)
                                && d.measured == Some(val)
                                && d.limit == Some(2.0)
                                && d.message
                                    .contains(&format!("replicas={}", format_replicas(val)))
                        }),
                        "expected HA/SPOF error on `{target}` for replicas={val}, got {:?}",
                        out.report.errors
                    );
                }
            } else {
                assert!(
                    out.report.ok && out.report.is_clean(),
                    "replicas={val} must be clean, got {:?}",
                    out.report
                );
            }
        }

        // P2-1 belt-and-braces direct IR check: even if a non-flow edge carries encrypted/protocol
        // in IR, cross-trust encryption policy is still enforced.
        let route_src = r#"
pack("arch")
z1 = zone("DMZ", trust="dmz") { gw = service("GW") }
z2 = zone("Core", trust="private") | east_of(z1, gap=72) { api = service("API") }
route(gw.east -> api.west, id="r_enc", label="rpc")
route(gw.south -> api.south, id="r_proto", label="grpc")
"#;
        let mut route_diag = analyze(&parse(route_src).expect("parse")).expect("analyze");
        for edge in &mut route_diag.edges {
            assert_eq!(edge.callee, "route");
            assert_eq!(edge.role, EdgeRole::Assoc);
            if edge.id == "r_enc" {
                edge.extra_args
                    .insert(String::from("encrypted"), Value::Bool(false));
            } else if edge.id == "r_proto" {
                edge.extra_args
                    .insert(String::from("protocol"), Value::Str(String::from("grpc")));
            }
        }
        let out_route = compile_arch(route_diag, &fonts, CompileConfig::default())
            .expect("belt-and-braces route IR compile");
        assert_eq!(out_route.exit_code(), ExitCode::StrictLintFailure);
        for id in ["r_enc", "r_proto"] {
            assert!(
                out_route.report.errors.iter().any(|d| {
                    d.code == DiagnosticCode::EvidenceCompleteness
                        && d.severity == Severity::Error
                        && d.target.as_deref() == Some(id)
                }),
                "expected belt-and-braces policy error on `{id}`, got {:?}",
                out_route.report.errors
            );
        }
    }

    #[test]
    fn overconstrained_arch_returns_ok_without_scene_and_exit_3() {
        let src = r#"
pack("arch")
a = service("Alpha")
b = service("Beta") | east_of(a, gap=24) | west_of(a, gap=24)
"#;
        let out = compile_source(src, &test_fonts(), CompileConfig::default())
            .expect("overconstrained arch must return Ok(CompileOutput)");
        assert!(out.scene.is_none());
        assert!(!out.report.ok);
        assert!(out.report.strict_failed);
        assert_eq!(out.exit_code(), ExitCode::StrictLintFailure);
        assert!(
            out.report
                .errors
                .iter()
                .any(|d| d.code == DiagnosticCode::Overconstrained)
        );
    }
}
