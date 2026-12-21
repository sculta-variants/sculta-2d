# `sculta-2d` Agent Instructions

Stage 2 `Sculta-2D` workspace (`AGPL-3.0-only`) containing three crates:

- `crates/sculta-scene2d/` — Narrow-waist typed 2D Semantic Scene IR, `cosmic-text` measurement from injected OFL fonts, `rstar` spatial/contrast lints + repulsion, and SVG/PNG/`.sculta-meta.json` emitters.
- `crates/sculta-route/` — Narrow-waist port/obstacle routing IR, `EdgeRouter` / `SugiyamaSeeder` traits, `HananAStarRouter` (3-pass obstacle-aware A\* with parallel bus bundling), `LayeredSugiyamaSeeder`, and legacy `OrthogonalStubRouter`.
- `crates/sculta-2d/` — Sub-Turing `Sculta-Pipe` parser/sema (including `layout(...)` directive; `195` EBNF / `240` full JSON grammar lexical tokens), `kasuari` linear solver with exact QuickXplain MUS `OVERCONSTRAINED` conflict attribution, `figure` pack, `rstar` multi-slot edge-label placement, CoW `tx` session, 4-tool MCP server (`516 <= 950` schema tokens), and CLI (`exit 0/1/2/3`).

## Non-Negotiable Rules

- Keep `sculta-core` and `sculta-scene2d` dependencies configured with `default-features = false` so `cargo check --workspace --target wasm32-unknown-unknown --no-default-features` compiles cleanly with zero `native`/`libc`/`clap` features.
- Keep `Sculta-Pipe` strictly Sub-Turing (`total_bounded`, unambiguous LL(1) CFG, zero loops/recursion/conditionals/branching on solved coords).
- Never invoke system font discovery (`fontdb::load_system_fonts`); all text measurement and rasterization use injected font slices.
- Signed Conventional Commits only (`commit.gpgsign = true`, `format.signoff = true`).

## Verification (Nix devShell)

```bash
nix develop --command bash -c '
  cargo fmt --all -- --check &&
  cargo clippy --workspace --all-targets -- -D warnings &&
  cargo test --workspace &&
  cargo check --workspace --target wasm32-unknown-unknown --no-default-features
'
```
