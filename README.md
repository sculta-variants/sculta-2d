# `sculta-2d` — Constraint-Driven 2D Figures, Plans & Diagrams

Stage 2 module of [`sculta-variants`](https://github.com/sculta-variants/sculta-variants), licensed under **AGPL-3.0-only**.

## Phase 2.2 Crates

- **`sculta-scene2d`:** Typed 2D Semantic Scene IR, `SourceProvenance`, Day-1 WCAG/CVD-verified themes (`clean-light`, `clean-dark`, `blueprint`), `cosmic-text` measurement strictly from injected OFL fonts (`IBM Plex Sans`, `JetBrains Mono`), `rstar` spatial lints + `repel_points_rstar` + multi-slot `place_edge_labels`, deterministic SVG, `tiny-skia` PNG proofs, and `.sculta-meta.json` emitters.
- **`sculta-route`:** Narrow-waist port/obstacle routing IR, `EdgeRouter` / `SugiyamaSeeder` traits, tunable `RouteConfig` objective weights, `HananAStarRouter` (3-pass obstacle-aware A\* with parallel bus bundling), `LayeredSugiyamaSeeder`, and `OrthogonalStubRouter`.
- **`sculta-2d`:** Unambiguous LL(1) Sub-Turing `Sculta-Pipe` compiler (with `layout(...)` directive; `195` EBNF / `240` full JSON grammar tokens), `kasuari` linear constraint solver with exact QuickXplain MUS `OVERCONSTRAINED` conflict attribution, `figure` pack basics, `EVIDENCE_COMPLETENESS` parity & arrow-semantics checks, CoW `tx`, 4-tool MCP server (`516 <= 950` schema tokens), and CLI (`exit 0/1/2/3`).

## Build & Check

```bash
nix develop --command cargo test --workspace
nix develop --command cargo check --workspace --target wasm32-unknown-unknown --no-default-features
```
