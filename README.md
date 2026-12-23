# `sculta-2d` — Constraint-Driven 2D Figures, Plans, CAD & Diagrams

Stage 2 module of [`sculta-variants`](https://github.com/sculta-variants/sculta-variants), licensed under **AGPL-3.0-only**.

## Stage 2 Crates (Phases 2.1–2.4)

- **`sculta-scene2d`:** Typed 2D Semantic Scene IR, `SourceProvenance`, Day-1 WCAG/CVD-verified themes (`clean-light`, `clean-dark`, `blueprint`), `cosmic-text` measurement strictly from injected OFL fonts (`IBM Plex Sans`, `JetBrains Mono`), `rstar` spatial lints + `repel_points_rstar` + multi-slot `place_edge_labels`, deterministic SVG, `tiny-skia` PNG proofs, zero-dep pure-Rust R2010 (`AC1024`) DXF writer, sandboxed `usvg::roxmltree` `import_proj()` 3D bridge via `AssetStore`, and `.sculta-meta.json` emitters.
- **`sculta-route`:** Narrow-waist port/obstacle routing IR, `EdgeRouter` / `SugiyamaSeeder` traits, tunable `RouteConfig` objective weights, `HananAStarRouter` (3-pass obstacle-aware A\* with parallel bus bundling), `LayeredSugiyamaSeeder`, and `OrthogonalStubRouter`.
- **`sculta-2d`:** Generalized unambiguous LL(1) Sub-Turing `Sculta-Pipe` v0.2 compiler (`layout("manual"|"layered")`, `182` raw / `227` full JSON grammar lex tokens `< 250`, 11 pack-scoped lazy topics), `kasuari` linear constraint solver with deterministic dyadic layered seeding and exact QuickXplain MUS `OVERCONSTRAINED` conflict attribution, all 5 domain packs (`figure`, `arch`, `wire`, `plan`, `cad2d`), CoW `tx`, 4-tool MCP server (`515 <= 950` schema tokens), and CLI (`exit 0/1/2/3`).

## Verification & Gate 2 Systems Status

- **Workspace gates:** `407/407` default, `384/384` `--no-default-features`, and `407/407` `--release` tests passing; `WASM_TREE_CLEAN` (`wasm32-unknown-unknown --no-default-features`); automated 6-asset `Sculta-2D -> Sculta-Doc` `check-handoff` CI gate.
- **Gate 2 Systems Benchmark (`PASS`):** `25/25` independent `usvg`/`resvg 0.51.0` SVG oracle passes (`25/25` `data-*`-stripped parity), `4/4` `ezdxf 1.4.4` DXF oracle passes, `25/25` `.sculta-meta.json` sidecars, `0.0%` structural defects, and `6.10 ms` warm `p50` (`25.34 ms` `p95`, `15.32 ms` cold `p50`). Live multi-provider Gate 2 agent panel is **`PENDING — Quota-Gated`** ([`sculta-bench/GATE2_CERTIFICATION.md`](https://github.com/sculta-variants/sculta-bench/blob/main/GATE2_CERTIFICATION.md)).

## Quickstart (CLI & MCP)

```bash
# Build release CLI (with bundled OFL fonts)
cargo build --locked --release -p sculta-2d --features cli

# Inspect starter recipes or pack-specific reference lazily
./target/release/sculta-2d inspect --topic recipes
./target/release/sculta-2d inspect --topic pack:arch

# Compile, strictly lint, and export SVG + PNG + .sculta-meta.json sidecar
./target/release/sculta-2d eval ./diagram.pipe --root . --strict \
  --out ./diagram.svg --out ./diagram.png

# Run stdio MCP server scoped to a project root
./target/release/sculta-2d mcp --stdio --root /path/to/project
```

## Build & Check

```bash
nix develop --command cargo test --workspace
nix develop --command cargo check --workspace --target wasm32-unknown-unknown --no-default-features
```
