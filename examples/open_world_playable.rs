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

use ganbate_engine::json::Value;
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
                if let Some(t) = rt.terrain_mut() {
                    t.sculpt_brush(SculptBrush::Raise, x, z, 10.0, 3.5);
                }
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
    Ok(())
}
