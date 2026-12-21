//! Pure-Rust playable Open-World Vertical Slice (`examples/open_world_playable.rs`, M4b).
//!
//! Demonstrates the complete zero-dependency Ganbate Engine stack with **0 lines of TypeScript**:
//! 1. Generates an editable `256 m × 256 m` sculpted coastal archipelago (`TerrainField`) with
//!    4-channel biome splatmaps and installs it directly into `ganbate-physics` (`Shape::Heightfield`).
//! 2. Streams spatial cells (`128 m` grid) with `ActiveFull` terrain + rule-based biome foliage
//!    (`coastal_cherry_tree`, `meadow_grass_tuft`, `coastal_boulder`, `highland_stone_cairn`) and
//!    merged `HlodProxy` far-ring terrain meshes under a strict RAM ceiling.
//! 3. Spawns a playable `PlayerController` + `AnimGraphRuntime` (`Idle ↔ Walk ↔ Run ↔ Airborne` +
//!    Verlet `SpringChain`) + `SpringArmCamera` with physics raycast wall pullback.
//! 4. Evaluates an in-engine retained multi-script HUD (`ganbate-runtime::ui`, Latin + Hangul)
//!    pinned to live 3D→2D projected anchors.
//! 5. Runs a deterministic 240-step (`1.5 s` at `160 Hz`) walk → sprint → jump → sculpt tour and
//!    reports exact telemetry and 64-bit `state_hash`.
//!
//! ```sh
//! cargo run --locked --offline --release --example open_world_playable
//! ```

use std::collections::BTreeMap;
use std::path::PathBuf;

use ganbate_engine::gpu::Device;
use ganbate_engine::json::Value;
use ganbate_engine::render::{
    Environment, Look, Output, Quality, Renderer, StageRendererBridge, SurfaceModel, TimeOfDay,
    ToneMap, UiOverlayRenderer, View, Weather,
};
use ganbate_engine::world::World;
use ganbate_physics::character::CharacterSettings;
use ganbate_runtime::animgraph::SpringChain;
use ganbate_runtime::character::LocomotionConfig;
use ganbate_runtime::foliage::FoliageRule;
use ganbate_runtime::game_stage::{GameCommand, GamePlugin, HostedGame};
use ganbate_runtime::input::Action;
use ganbate_runtime::streaming::StreamingConfig;
use ganbate_runtime::terrain::{SculptBrush, TerrainField};
use ganbate_runtime::ui::{FlexAxis, UiKind, UiNode, UiStyle, layout_ui};
use ganbate_runtime::{DEFAULT_FIXED_DT, StageRuntime, StageTickReport};

struct CoastalOpenWorldPlugin {
    seed: u64,
    landmarks_visited: u32,
}

impl GamePlugin for CoastalOpenWorldPlugin {
    fn plugin_id(&self) -> &'static str {
        "coastal_open_world_archipelago"
    }

    fn on_mount(&mut self, rt: &mut StageRuntime) -> Result<(), String> {
        let terrain = TerrainField::generate_coastal_island(65, 65, 4.0, self.seed)?;
        let rules = vec![
            FoliageRule::coastal_cherry_tree(),
            FoliageRule::meadow_grass_tuft(),
            FoliageRule::coastal_boulder(),
            FoliageRule::highland_lantern_stone(),
        ];
        rt.attach_open_world_terrain(terrain, rules, StreamingConfig::default(), self.seed)?;

        // Register a landmark entity with a 3D→2D projected screen anchor.
        let landmark_y = rt.terrain().map_or(2.0, |t| t.height_at(0.0, -14.0));
        rt.stage_mut().upsert_entity(
            "harbor_overlook",
            "Harbor Overlook",
            None,
            ganbate_runtime::stage::LocalTransform {
                translation: [0.0, landmark_y, -14.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            BTreeMap::new(),
        );
        rt.register_anchor("landmark_pin", "harbor_overlook", [0.0, 2.2, 0.0]);

        // Spawn playable character on the central plateau with a trailing Verlet spring scarf.
        rt.spawn_player(
            "player",
            [0.0, 2.35, 0.0],
            CharacterSettings::default(),
            LocomotionConfig::default(),
        );
        rt.anim_graph_mut().look_target = Some([0.0, landmark_y + 1.8, -14.0]);
        rt.anim_graph_mut().add_spring_chain(SpringChain::new(
            "traveler_scarf",
            [0.0, 3.8, 0.0],
            3,
            0.18,
            24.0,
            0.12,
        ));
        Ok(())
    }

    fn on_command(&mut self, rt: &mut StageRuntime, command: &GameCommand) -> Result<(), String> {
        match command.kind.as_str() {
            "sculpt_raise" => {
                let x = command
                    .payload
                    .get("x")
                    .and_then(|v| v.float().ok())
                    .unwrap_or(18.0);
                let z = command
                    .payload
                    .get("z")
                    .and_then(|v| v.float().ok())
                    .unwrap_or(-18.0);
                rt.sculpt_terrain(SculptBrush::Raise, x, z, 10.0, 3.5)?;
                Ok(())
            }
            "visit_landmark" => {
                self.landmarks_visited += 1;
                Ok(())
            }
            other => Err(format!("unknown open-world command '{other}'")),
        }
    }

    fn build_ui(&self, report: &StageTickReport) -> Option<UiNode> {
        let ch = report.character?;
        let st = report.streaming?;
        let state_label = report
            .anim_graph
            .as_ref()
            .map_or("idle", |a| a.state.as_str());
        Some(UiNode {
            id: "hud_root".into(),
            kind: UiKind::Panel,
            style: UiStyle {
                axis: FlexAxis::Column,
                width: Some(360.0),
                ..UiStyle::default()
            },
            children: vec![
                UiNode {
                    id: "hud_title".into(),
                    kind: UiKind::Label {
                        text: format!(
                            "Ganbate Open-World · 상태: {state_label} ({:.2} m/s)",
                            ch.horizontal_speed
                        ),
                    },
                    style: UiStyle::default(),
                    children: Vec::new(),
                },
                UiNode {
                    id: "hud_stream".into(),
                    kind: UiKind::Label {
                        text: format!(
                            "Cells: {} full / {} HLOD · Foliage: {} · RAM: {} KB",
                            st.active_full_cells,
                            st.hlod_proxy_cells,
                            st.resident_foliage,
                            st.resident_bytes / 1024
                        ),
                    },
                    style: UiStyle::default(),
                    children: Vec::new(),
                },
                UiNode {
                    id: "hud_sculpt_btn".into(),
                    kind: UiKind::Button {
                        label: "Sculpt Ridge +3.5m".into(),
                        action_id: "sculpt_raise".into(),
                    },
                    style: UiStyle::default(),
                    children: Vec::new(),
                },
                UiNode {
                    id: "landmark_badge".into(),
                    kind: UiKind::AnchorPin {
                        anchor_id: "landmark_pin".into(),
                        label: format!("Harbor Overlook ({} visited)", self.landmarks_visited),
                    },
                    style: UiStyle::default(),
                    children: Vec::new(),
                },
            ],
        })
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut render_dir: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--render-dir" {
            let dir = args
                .next()
                .ok_or("--render-dir requires an output directory")?;
            render_dir = Some(PathBuf::from(dir));
        }
    }

    let plugin = CoastalOpenWorldPlugin {
        seed: 2026,
        landmarks_visited: 0,
    };
    let mut game = HostedGame::mount(StageRuntime::new(DEFAULT_FIXED_DT), plugin)?;

    // Phase 1: Settle onto the Shape::Heightfield plateau (40 steps = 0.25 s)
    let r0 = game.step_fixed(40);
    // Phase 2: Sprint forward across the plateau toward Harbor Overlook (120 steps = 0.75 s)
    game.runtime.set_action(Action::MoveForward, true);
    game.runtime.set_action(Action::Sprint, true);
    let _ = game.step_fixed(60);
    let r1 = game.step_fixed(60);
    // Phase 3: Jump + apply live Studio terrain sculpt command (80 steps = 0.50 s)
    game.runtime.set_action(Action::Jump, true);
    game.dispatch(&GameCommand {
        kind: "sculpt_raise".into(),
        payload: Value::Object(BTreeMap::from([
            ("x".into(), Value::Number(18.0)),
            ("z".into(), Value::Number(-18.0)),
        ])),
    })?;
    game.dispatch(&GameCommand {
        kind: "visit_landmark".into(),
        payload: Value::Null,
    })?;
    let _ = game.step_fixed(40);
    let r2 = game.step_fixed(40);

    let ui_tree = game.build_ui(&r2).expect("HUD UI tree");
    let laid_out = layout_ui(&ui_tree, 1280.0, 720.0, &r2.anchors);

    println!("=== Ganbate Pure-Rust Open-World Playable Vertical Slice ===");
    println!("Plugin:      {}", game.plugin.plugin_id());
    println!(
        "Settled:     grounded={} feet={:?}",
        r0.character.unwrap().grounded,
        r0.character.unwrap().feet_position
    );
    println!(
        "Sprinting:   speed={:.2} m/s anim={} feet={:?}",
        r1.character.unwrap().horizontal_speed,
        r1.anim_graph.as_ref().unwrap().state.as_str(),
        r1.character.unwrap().feet_position
    );
    println!(
        "Final (240): state_hash={:016x} steps={} stream_cells={}full/{}hlod foliage={} ram={}KB ui_cmds={} a11y={}",
        r2.state_hash,
        r2.total_steps,
        r2.streaming.unwrap().active_full_cells,
        r2.streaming.unwrap().hlod_proxy_cells,
        r2.streaming.unwrap().resident_foliage,
        r2.streaming.unwrap().resident_bytes / 1024,
        laid_out.commands.len(),
        laid_out.a11y.len()
    );

    if let Some(dir) = render_dir {
        render_vulkan_proof(&dir, &mut game, &r2)?;
    }
    Ok(())
}

fn render_vulkan_proof(
    out_dir: &PathBuf,
    game: &mut HostedGame<CoastalOpenWorldPlugin>,
    report: &StageTickReport,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(out_dir)?;

    // Spawn a warm lantern ember VFX emitter right beside the player to prove GPU billboard rendering.
    const EMBER_VFX_JSON: &[u8] = br#"{
      "schema": "ganbate.vfx/1",
      "id": "courtyard_embers",
      "name": "Courtyard Embers",
      "durationS": 4.0,
      "looping": true,
      "warmupS": 0.6,
      "seed": 2026,
      "budgetMaxParticles": 96,
      "emitters": [{
        "id": "ember_updraft",
        "enabled": true,
        "blendMode": "additive",
        "maxParticles": 96,
        "spawnRate": 28,
        "bursts": [],
        "lifetimeS": [1.2, 2.4],
        "speed": [0.6, 1.4],
        "direction": [0, 1, 0],
        "gravity": [0, 0.35, 0],
        "drag": 0.3,
        "offset": [0, 0, 0],
        "shape": { "kind": "disc", "radius": 0.45 },
        "sizeBase": [0.08, 0.16],
        "sizeOverLife": [{ "t": 0, "value": 0.6 }, { "t": 0.3, "value": 1.0 }, { "t": 1, "value": 0 }],
        "colorOverLife": [
          { "t": 0, "rgba": [1.0, 0.92, 0.55, 0.95] },
          { "t": 0.5, "rgba": [1.0, 0.55, 0.18, 0.9] },
          { "t": 1, "rgba": [0.7, 0.15, 0.04, 0.0] }
        ],
        "initialRotationDeg": [0, 360],
        "angularVelocityDeg": [-90, 90],
        "curlNoise": { "amplitude": 0.6, "frequency": 1.2, "scrollSpeed": 0.8 }
      }]
    }"#;
    game.runtime.register_vfx_json(EMBER_VFX_JSON)?;
    let feet = report
        .character
        .map_or([0.0, 2.0, 0.0], |c| c.feet_position);
    game.runtime.spawn_vfx_at(
        "hero_embers",
        "courtyard_embers",
        [feet[0] + 1.4, feet[1] + 0.6, feet[2] - 1.5],
        1.2,
    )?;
    let _ = game.runtime.populate_island_landmarks()?;
    game.runtime.spawn_dynamic_prop(
        "dropped_crate",
        ganbate_runtime::world_props::DynamicPropShape::Box {
            half_extents: [0.45, 0.45, 0.45],
        },
        [feet[0] - 2.6, feet[1] + 3.5, feet[2] - 2.2],
        [0.72, 0.48, 0.24, 1.0],
        "wood",
    )?;
    let r_before = game.step_fixed(48);

    let mut device = Device::headless()?;
    let look = Look {
        surface_model: SurfaceModel::StandardGGX,
        tonemap: ToneMap::AgX,
        ..Look::default()
    };
    let world = World::default();
    let (w, h) = (1280u32, 720u32);
    let mut renderer = Renderer::new(
        &mut device,
        &world,
        look,
        Quality::realtime(),
        (w, h),
        Output::Still,
    )?;
    let mut bridge = StageRendererBridge::new();
    let mut hud = UiOverlayRenderer::new(w, h);

    let time = TimeOfDay {
        hours: 16.4,
        day_of_year: 112.0,
        latitude_deg: 35.0,
        ..TimeOfDay::default()
    };
    let weather = Weather {
        clouds: 0.25,
        rain: 0.0,
        mist: 0.02,
        wind: 1.4,
        petals: 0.35,
    };
    let env = Environment::resolve(&time, &weather, &renderer.look().palette, 2.5);
    let view = View {
        name: "open_world_hero".into(),
        eye: [feet[0] + 10.5, feet[1] + 5.8, feet[2] + 14.5],
        target: [feet[0], feet[1] + 1.4, feet[2] - 4.0],
        fov: 46.0,
        ..View::default()
    };

    let stats_before = bridge.sync(&mut device, &mut renderer, &game.runtime, &r_before)?;
    let ui_before = game.build_ui(&r_before).expect("HUD tree");
    let layout_before = layout_ui(&ui_before, w as f32, h as f32, &r_before.anchors);
    hud.sync(
        &mut device,
        &mut renderer,
        &view,
        &layout_before,
        (w as f32, h as f32),
    )?;
    let px_before = renderer.render_still(&mut device, &view, &env, 1)?;
    let png_before = ganbate_engine::assets::png::encode(w, h, &px_before)?;
    let before_path = out_dir.join("open-world-before-sculpt.png");
    std::fs::write(&before_path, png_before)?;

    // Live interactive terrain sculpt right in front of the camera (+7.5 m basalt ridge) & re-sync GPU!
    game.runtime
        .sculpt_terrain(SculptBrush::Raise, feet[0] + 6.5, feet[2] - 11.5, 13.0, 7.5)?;
    let r_after = game.step_fixed(16);
    let stats_after = bridge.sync(&mut device, &mut renderer, &game.runtime, &r_after)?;
    let ui_after = game.build_ui(&r_after).expect("HUD tree");
    let layout_after = layout_ui(&ui_after, w as f32, h as f32, &r_after.anchors);
    hud.sync(
        &mut device,
        &mut renderer,
        &view,
        &layout_after,
        (w as f32, h as f32),
    )?;
    let px_after = renderer.render_still(&mut device, &view, &env, 1)?;
    let png_after = ganbate_engine::assets::png::encode(w, h, &px_after)?;
    let after_path = out_dir.join("open-world-after-sculpt.png");
    std::fs::write(&after_path, png_after)?;

    let changed_px = px_before
        .chunks_exact(4)
        .zip(px_after.chunks_exact(4))
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 8 || a[1].abs_diff(b[1]) > 8 || a[2].abs_diff(b[2]) > 8
        })
        .count();

    hud.destroy(&mut device, &mut renderer);
    bridge.destroy(&mut device, &mut renderer);

    println!(
        "Vulkan GPU:  device={} before={:?} after={:?} changed_pixels={} out={}",
        device.name(),
        stats_before,
        stats_after,
        changed_px,
        out_dir.display()
    );
    if changed_px < 1000 {
        return Err(format!(
            "expected visible GPU sculpt delta, got only {changed_px} changed pixels"
        )
        .into());
    }
    Ok(())
}
