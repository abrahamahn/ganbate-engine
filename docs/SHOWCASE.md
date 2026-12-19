# Open-World & Simulation Showcase Guide

Ganbate Engine ships a self-contained, zero-dependency reference showcase generator ([`examples/open_world_showcase.rs`](../examples/open_world_showcase.rs)) that constructs a complete Ganbate Studio project (`ganbate.project.json`, object-preserving `.glb`, canonical `.scene.json`, dual `StandardGGX + AgX` and `StylizedRamp` Look files, and a `ganbate.semantic.graph.v2` world graph), verifies bit-exact `160 Hz` deterministic rigid-body and articulated-hinge physics, and renders native Vulkan high-resolution stills.

## 1. Generate, Verify, Cook, and Render the Simulation Courtyard

```sh
# 1. Generate the Ganbate Studio project, verify bit-exact 160 Hz physics, and render 4 Vulkan PNGs
cargo run --locked --offline --release --example open_world_showcase -- artifacts/open-world-showcase

# 2. Cook the canonical scene to a compact GBEW v4 world binary (preserving the runtime entity table)
mkdir -p artifacts/open-world-showcase/cooked
cargo run --locked --offline --release --bin ganbate-build -- \
  cook-scene --compact --keep-images \
  artifacts/open-world-showcase \
  content/scenes/simulation-courtyard.scene.json \
  artifacts/open-world-showcase/cooked/simulation-courtyard.gbew

# 3. Inspect the cooked entity table and mesh/light counts
cargo run --locked --offline --release --bin ganbate-build -- \
  inspect artifacts/open-world-showcase/cooked/simulation-courtyard.gbew
```

Outputs written to `artifacts/open-world-showcase/`:

- `ganbate.project.json` — Opens directly in **Ganbate Studio** (`cargo run --release --manifest-path ../ganbate-studio/Cargo.toml -p ganbate-studio -- artifacts/open-world-showcase`).
- `content/scenes/simulation-courtyard.scene.json` — Object-preserving canonical scene document with `rigid_body`, `collider`, `camera`, and `environment` components.
- `cooked/simulation-courtyard.gbew` — Cooked `GBEW v4` world binary (`33,776` bytes, 41 persistent 64-bit entities, 17 physics bodies: static deck + 15 dynamic limestone pyramid blocks + high-velocity CCD bronze sphere) verified by `open_world_showcase` to produce exact 480-step `160 Hz` `ScenePhysics` 64-bit `state_hash` `7f2f02ed54589f36` (matching the browser WebAssembly runtime bit-for-bit).
- `content/looks/photoreal-agx.look.json` & `content/looks/stylized.look.json` — Unified data-driven Look files toggling `StandardGGX + AgX + EV100` vs. `StylizedRamp` on identical geometry.
- `content/graphs/world.semantic.json` — Compact `ganbate.semantic.graph.v2` relational scene graph (`on_top_of`, `right_of`, `in_front_of`).
- `renders/shading-pbr-agx.png` & `renders/shading-stylized.png` — `1600×900` 4× supersampled native Vulkan Look comparison.
- `renders/physics-sim-hero.png` & `renders/physics-sim-sequence.png` — Native Vulkan renders of the `160 Hz` (`6.25 ms` step) masonry impact + motorized 2-link hinge rig simulation with verified 64-bit `state_hash` (`0108a87280ac5545`, `~55.7 µs/step` / `~17,900 steps/s` single-core headless throughput).

## 2. Native Vulkan Coastal Open-World Renders (`ganbate-render`)

Any cooked `.gbew` v4 open-world scene (with PNG-encoded textures for native Vulkan decoding) can be rendered across surface BRDFs, tonemappers, times of day, and weather presets from the command line:

```sh
# Physically-based StandardGGX + AgX + physical EV100 exposure at sunset
cargo run --locked --offline --release --bin ganbate-render -- \
  --scene world.gbew --look look.json \
  --view bridge-reflection --time 17.55 --weather clear \
  --surface standard_ggx --tonemap agx --ev100 13.0 \
  --width 1600 --height 900 --samples 4 --out sunset-agx.png

# Identical camera and geometry rendered with StylizedRamp + outlines
cargo run --locked --offline --release --bin ganbate-render -- \
  --scene world.gbew --look look.json \
  --view bridge-reflection --time 17.55 --weather clear \
  --surface stylized --tonemap stylized \
  --width 1600 --height 900 --samples 4 --out sunset-stylized.png

# Atmospheric weather sweep (clear, cloudy, overcast, mist, rain, storm, petals)
cargo run --locked --offline --release --bin ganbate-render -- \
  --scene world.gbew --look look.json \
  --view harbor --time 6.35 --weather mist \
  --surface standard_ggx --tonemap agx --width 1600 --height 900 --samples 4 --out dawn-mist.png
```
