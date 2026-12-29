use super::*;
use ganbate_core::json;
use ganbate_seq::{
    AudioTrigger, CameraSection, CurveSpec, SkeletalSection, Track, TransformSection, VfxTrigger,
};
use ganbate_vfx::{EmitterSpec, VfxAsset};

fn sample_prefab() -> Value {
    json::parse(
        br#"{
          "ganbate": "prefab",
          "version": 1,
          "id": "prefab_beacon",
          "name": "BeaconRig",
          "entities": {
            "root": {
              "name": "BeaconRoot",
              "order": "V",
              "components": {
                "transform": { "translation": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1] }
              }
            },
            "lamp": {
              "name": "BeaconLamp",
              "parent": "root",
              "order": "V",
              "components": {
                "transform": { "translation": [0, 2.0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1] },
                "anchor": { "id": "beacon_label", "offset": [0, 0.5, 0] }
              }
            }
          }
        }"#,
    )
    .expect("valid prefab json")
}

fn sample_sequence() -> Sequence {
    Sequence {
        name: "IntroSweep".into(),
        duration_ms: 1000,
        fps: 60,
        looping: false,
        markers: Vec::new(),
        tracks: vec![
            Track::Camera {
                id: "cam".into(),
                label: "MainCam".into(),
                muted: false,
                sections: vec![CameraSection {
                    id: "c1".into(),
                    start_ms: 0,
                    end_ms: 1000,
                    view: "hero".into(),
                    from_eye: [0.0, 3.0, 10.0],
                    to_eye: [4.0, 3.5, 8.0],
                    from_target: [0.0, 1.5, 0.0],
                    to_target: [1.0, 1.5, 0.0],
                    fov_from: 45.0,
                    fov_to: 40.0,
                    curve: CurveSpec::SmoothStep,
                }],
            },
            Track::TransformCurve {
                id: "move_root".into(),
                label: "BeaconSlide".into(),
                target: "beacon_a".into(),
                muted: false,
                sections: vec![TransformSection {
                    id: "t1".into(),
                    start_ms: 0,
                    end_ms: 1000,
                    from_pos: [0.0, 0.0, 0.0],
                    to_pos: [2.0, 0.0, -1.0],
                    arc_lift: 0.5,
                    from_euler_deg: [0.0, 0.0, 0.0],
                    to_euler_deg: [0.0, 90.0, 0.0],
                    from_scale: [1.0, 1.0, 1.0],
                    to_scale: [1.0, 1.0, 1.0],
                    curve: CurveSpec::EaseOutQuart,
                }],
            },
            Track::SkeletalAnim {
                id: "anim".into(),
                label: "RigIdle".into(),
                target: "beacon_a".into(),
                muted: false,
                sections: vec![SkeletalSection {
                    id: "s1".into(),
                    clip: "idle_pulse".into(),
                    secondary_clip: None,
                    start_ms: 0,
                    end_ms: 1000,
                    clip_offset_s: 0.0,
                    speed: 1.0,
                    weight: 1.0,
                    blend_in_ms: 100,
                    blend_out_ms: 100,
                }],
            },
            Track::Vfx {
                id: "vfx_t".into(),
                label: "Sparks".into(),
                target: "beacon_a".into(),
                muted: false,
                triggers: vec![VfxTrigger {
                    id: "v1".into(),
                    effect: "ember_fx".into(),
                    at_ms: 0,
                    duration_ms: 1000,
                    scale: 1.0,
                    burst_multiplier: 1.0,
                }],
            },
            Track::Audio {
                id: "aud_t".into(),
                label: "Chime".into(),
                bus: "sfx".into(),
                muted: false,
                triggers: vec![AudioTrigger {
                    id: "a1".into(),
                    cue: "beacon_chime".into(),
                    at_ms: 50,
                    gain_db: -3.0,
                    pitch_semitones: 0.0,
                }],
            },
        ],
    }
}

fn build_test_runtime() -> StageRuntime {
    let mut rt = StageRuntime::new(DEFAULT_FIXED_DT);
    rt.register_prefab("prefab_beacon", sample_prefab())
        .expect("register prefab");
    let spawned = rt
        .spawn_prefab("prefab_beacon", "beacon_a", None, None, &BTreeMap::new())
        .expect("spawn prefab");
    assert_eq!(spawned.len(), 2);

    rt.register_vfx_asset(VfxAsset {
        id: "ember_fx".into(),
        name: "Ember".into(),
        seed: 42,
        duration_s: 2.0,
        looping: false,
        warmup_s: 0.0,
        budget_max_particles: 128,
        emitters: vec![EmitterSpec::preset_ember_updraft()],
        ..VfxAsset::default()
    })
    .expect("register vfx");

    rt.register_sequence("intro", sample_sequence())
        .expect("register sequence");
    rt.play_sequence("intro", 1.0).expect("play sequence");
    rt
}

#[test]
fn unified_stage_runtime_is_bit_exact_and_drives_all_subsystems() {
    let mut a = build_test_runtime();
    let mut b = build_test_runtime();

    // Advance 80 fixed 160 Hz steps (0.500 s) in two different batch shapes.
    let rep_a = a.step_fixed(40);
    let rep_a2 = a.step_fixed(40);

    let mut rep_b = b.step_fixed(1);
    let mut total_audio_b = rep_b.fired_audio.len();
    let mut total_vfx_b = rep_b.fired_vfx.len();
    for _ in 1..80 {
        rep_b = b.step_fixed(1);
        total_audio_b += rep_b.fired_audio.len();
        total_vfx_b += rep_b.fired_vfx.len();
    }

    assert_eq!(rep_a2.total_steps, 80);
    assert_eq!(rep_a2.state_hash, rep_b.state_hash);
    assert_eq!(rep_a.fired_vfx.len() + rep_a2.fired_vfx.len(), 1);
    assert_eq!(rep_a.fired_audio.len() + rep_a2.fired_audio.len(), 1);
    assert_eq!(total_vfx_b, 1);
    assert_eq!(total_audio_b, 1);

    // Child lamp entity moved along with sequence-driven parent root (`y = 2.0 + arc_lift`).
    let lamp_id = ganbate_core::id::derived("beacon_a", "lamp");
    let lamp = a.stage().entity(&lamp_id).expect("derived child lamp");
    assert!(
        lamp.world_position()[0] > 1.0,
        "parent X propagated to child"
    );
    assert!(
        lamp.world_position()[1] > 2.2,
        "parent arc lift propagated to child"
    );

    // Named 3D anchor on derived child projected onto screen cleanly.
    assert_eq!(rep_a2.anchors.len(), 1);
    assert_eq!(rep_a2.anchors[0].id, "beacon_label");
    assert!(rep_a2.anchors[0].visible);
    assert!(rep_a2.anchors[0].depth > 0.0);

    // VFX particles spawned and ticked deterministically; skeletal track evaluated; JSON encodes cleanly.
    assert!(rep_a2.vfx_stats.active_particles > 0);
    assert_eq!(rep_a2.skeletal_layers.len(), 1);
    assert_eq!(rep_a2.skeletal_layers[0].clip, "idle_pulse");

    let json_out = snapshot::report_to_compact_json(&rep_a2, None).expect("compact json");
    assert!(json_out.contains("beacon_label"));
    assert!(json_out.contains("a888718b4e1a8594"));
    assert_eq!(format!("{:016x}", rep_a2.state_hash), "a888718b4e1a8594");
}

#[test]
fn prefab_overrides_scrub_and_despawn_subtree_work_deterministically() {
    let mut rt = StageRuntime::new(DEFAULT_FIXED_DT);
    rt.register_prefab("prefab_beacon", sample_prefab())
        .expect("register prefab");

    // Spawn with JSON request + override on child lamp translation.
    let spawned = rt
        .spawn_prefab_json(
            br#"{
              "prefab": "prefab_beacon",
              "instance_id": "beacon_b",
              "transform": { "translation": [3, 0, -2], "rotation": [0, 0, 0], "scale": [1, 1, 1] },
              "overrides": {
                "lamp": {
                  "transform": { "translation": [0, 4.0, 0] }
                }
              }
            }"#,
        )
        .expect("spawn with override");
    assert_eq!(spawned.len(), 2);

    let lamp_id = ganbate_core::id::derived("beacon_b", "lamp");
    let lamp_pos = rt.stage().entity(&lamp_id).expect("lamp").world_position();
    assert!((lamp_pos[0] - 3.0).abs() < 1e-4);
    assert!((lamp_pos[1] - 4.0).abs() < 1e-4);
    assert!((lamp_pos[2] + 2.0).abs() < 1e-4);

    // Scrub sequence to 500 ms without firing past audio/VFX cues.
    rt.register_sequence("intro", sample_sequence())
        .expect("register seq");
    let scrubbed = rt.scrub_sequence("intro", 500.0).expect("scrub");
    assert_eq!(scrubbed.fired_audio.len(), 0);
    assert_eq!(scrubbed.fired_vfx.len(), 0);
    assert!(scrubbed.camera.eye[0] > 1.0);

    // Despawn root removes both parent and derived child cleanly.
    assert_eq!(rt.despawn("beacon_b"), 2);
    assert!(rt.stage().is_empty());
}

#[test]
fn player_controller_animgraph_springs_and_spring_arm_camera_work_with_physics() {
    use crate::animgraph::{LocomotionState, SpringChain};
    use ganbate_physics::{
        BodyDesc, BodyKind, ColliderDesc, PhysicsWorld, Settings, Shape, Vec3 as PhysVec3,
    };

    let mut phys = PhysicsWorld::new(Settings::default());
    // Static floor slab (`y = 0` top surface)
    let floor = phys
        .create_body(&BodyDesc {
            kind: BodyKind::Static,
            position: PhysVec3::new(0.0, -0.5, 0.0),
            ..BodyDesc::default()
        })
        .expect("floor");
    phys.add_collider(
        floor,
        &ColliderDesc::new(Shape::Box {
            half_extents: PhysVec3::new(40.0, 0.5, 40.0),
        }),
    )
    .expect("floor collider");
    // Occluding stone pillar directly behind the spawn point to verify SpringArm pullback
    let wall = phys
        .create_body(&BodyDesc {
            kind: BodyKind::Static,
            position: PhysVec3::new(0.0, 2.0, 2.5),
            ..BodyDesc::default()
        })
        .expect("wall");
    phys.add_collider(
        wall,
        &ColliderDesc::new(Shape::Box {
            half_extents: PhysVec3::new(3.0, 2.5, 0.4),
        }),
    )
    .expect("wall collider");
    // Low step (`0.22 m` tall) ahead of the player to verify step-up climbing
    let step = phys
        .create_body(&BodyDesc {
            kind: BodyKind::Static,
            position: PhysVec3::new(0.0, 0.11, -2.5),
            ..BodyDesc::default()
        })
        .expect("step");
    phys.add_collider(
        step,
        &ColliderDesc::new(Shape::Box {
            half_extents: PhysVec3::new(2.0, 0.11, 1.0),
        }),
    )
    .expect("step collider");

    let mut rt = StageRuntime::new(DEFAULT_FIXED_DT);
    rt.attach_physics(
        ScenePhysics {
            world: phys,
            bodies: Vec::new(),
        },
        BTreeMap::new(),
    );
    rt.spawn_player(
        "player",
        [0.0, 0.05, 0.0],
        CharacterSettings::default(),
        LocomotionConfig::default(),
    );
    rt.anim_graph_mut().look_target = Some([4.0, 1.8, -5.0]);
    rt.anim_graph_mut().add_spring_chain(SpringChain::new(
        "scarf",
        [0.0, 1.55, 0.0],
        3,
        0.18,
        22.0,
        0.12,
    ));

    // 1. Settle onto floor -> Idle + spring-arm camera pulled in by pillar at z=2.5.
    let idle_rep = rt.step_fixed(32);
    let ch_idle = idle_rep.character.expect("character snapshot");
    assert!(ch_idle.grounded, "player should land on static floor");
    assert_eq!(
        idle_rep.anim_graph.as_ref().expect("anim").state,
        LocomotionState::Idle
    );
    assert!(
        idle_rep.camera.eye[2] < 2.2,
        "spring-arm camera must pull in ahead of wall at z=2.1 (got z={})",
        idle_rep.camera.eye[2]
    );

    // 2. Sprint forward (`-Z`) up onto the 0.22 m step -> Run state + spring chain trailing.
    rt.set_action(Action::MoveForward, true);
    rt.set_action(Action::Sprint, true);
    let _ = rt.step_fixed(64);
    let run_rep = rt.step_fixed(48);
    let ch_run = run_rep.character.expect("run snapshot");
    assert!(
        ch_run.feet_position[2] < -1.8,
        "player should travel forward"
    );
    assert!(ch_run.horizontal_speed > 5.8, "sprinting speed reached");
    assert_eq!(
        run_rep.anim_graph.as_ref().expect("anim").state,
        LocomotionState::Run
    );
    let spring_tip = run_rep.anim_graph.as_ref().expect("anim").spring_tips[0].1;
    assert!(
        spring_tip[2] > ch_run.feet_position[2],
        "scarf spring tip should trail behind sprinting player"
    );

    // 3. Jump -> Airborne state and positive vertical gain.
    rt.set_action(Action::Jump, true);
    let jump_rep = rt.step_fixed(20);
    let ch_jump = jump_rep.character.expect("jump snapshot");
    assert!(!ch_jump.grounded, "player should be airborne after jump");
    assert!(ch_jump.feet_position[1] > 0.35);
    assert_eq!(
        jump_rep.anim_graph.as_ref().expect("anim").state,
        LocomotionState::Airborne
    );
}

#[test]
fn open_world_terrain_sculpting_physics_heightfield_and_foliage_lod_culling() {
    use crate::foliage::{
        FoliageRule, cull_foliage_lods, evaluate_wind_sway, scatter_foliage_cell,
    };
    use crate::terrain::{SPLAT_STONE, SculptBrush, TerrainField};
    use ganbate_jobs::cull::{Frustum, Plane};

    let mut terrain =
        TerrainField::generate_coastal_island(65, 65, 4.0, 2026).expect("coastal island");
    // Central courtyard plateau sits cleanly at y = 2.0 m with stone splat weight.
    let center_h = terrain.height_at(0.0, 0.0);
    assert!((center_h - 2.0).abs() < 0.05, "courtyard height={center_h}");
    assert!(terrain.splat_at(0.0, 0.0)[SPLAT_STONE] > 0.5);

    // Studio sculpting brush raises a hillside mound and updates normals/splats.
    let before = terrain.height_at(48.0, -32.0);
    terrain.sculpt_brush(SculptBrush::Raise, 48.0, -32.0, 14.0, 6.0);
    assert!(terrain.height_at(48.0, -32.0) > before + 5.0);

    // LOD 4 HLOD patch has drastically fewer triangles than LOD 1 full patch.
    let full_patch = terrain.build_mesh_patch(-64.0, -64.0, 64.0, 64.0, 1);
    let hlod_patch = terrain.build_mesh_patch(-64.0, -64.0, 64.0, 64.0, 4);
    assert!(hlod_patch.indices.len() * 10 < full_patch.indices.len());

    // Rule-based biome foliage scattering & SIMD frustum/LOD culling.
    let rules = vec![
        FoliageRule::coastal_cherry_tree(),
        FoliageRule::meadow_grass_tuft(),
        FoliageRule::coastal_boulder(),
    ];
    let scattered = scatter_foliage_cell(&terrain, -96.0, -96.0, 96.0, 96.0, &rules, 77);
    assert!(scattered.len() > 20, "expected biome foliage instances");
    let sway = evaluate_wind_sway(&scattered[0], 1.0, 1.25);
    assert!(sway[0].is_finite() && sway[1].is_finite());

    // Wide open frustum enclosing the island around origin.
    let frustum = Frustum {
        planes: [
            Plane::from_unnormalized(1.0, 0.0, 0.0, 200.0),
            Plane::from_unnormalized(-1.0, 0.0, 0.0, 200.0),
            Plane::from_unnormalized(0.0, 1.0, 0.0, 200.0),
            Plane::from_unnormalized(0.0, -1.0, 0.0, 200.0),
            Plane::from_unnormalized(0.0, 0.0, -1.0, 200.0),
            Plane::from_unnormalized(0.0, 0.0, 1.0, 200.0),
        ],
    };
    let cull = cull_foliage_lods(&scattered, &rules, [0.0, 4.0, 0.0], &frustum);
    assert_eq!(cull.total_instances, scattered.len());
    assert!(cull.lod0_visible + cull.lod1_visible + cull.impostor_visible > 0);

    // Attach terrain directly to StageRuntime (installs Shape::Heightfield into PhysicsWorld)
    // and walk the playable character across the live heightfield collider!
    let mut rt = StageRuntime::new(DEFAULT_FIXED_DT);
    let tel = rt
        .attach_open_world_terrain(terrain, rules, StreamingConfig::default(), 2026)
        .expect("attach open-world terrain");
    assert_eq!(tel.active_full_cells, 9);
    assert!(tel.hlod_proxy_cells > 0);

    rt.spawn_player(
        "player",
        [0.0, 2.35, 0.0],
        CharacterSettings::default(),
        LocomotionConfig::default(),
    );
    let settled = rt.step_fixed(48);
    let ch = settled.character.expect("player on heightfield");
    assert!(
        ch.grounded,
        "character should land cleanly on Shape::Heightfield"
    );
    assert!(
        (ch.feet_position[1] - 2.0).abs() < 0.15,
        "feet should rest on y=2.0 plateau (got {})",
        ch.feet_position[1]
    );
}

#[test]
fn open_world_cell_streaming_hlod_and_floating_origin_bounded_soak() {
    use crate::foliage::FoliageRule;
    use crate::streaming::{FloatingOrigin, StreamingConfig, WorldPartitionStreamer};
    use crate::terrain::TerrainField;

    let terrain = TerrainField::generate_coastal_island(65, 65, 8.0, 99).expect("terrain");
    let rules = vec![
        FoliageRule::coastal_cherry_tree(),
        FoliageRule::meadow_grass_tuft(),
    ];
    let cfg = StreamingConfig {
        cell_size_m: 128.0,
        active_radius_cells: 1,
        hlod_radius_cells: 2,
        max_resident_bytes: 8 * 1024 * 1024,
        hlod_terrain_stride: 4,
    };
    let mut streamer = WorldPartitionStreamer::new(cfg);
    let mut origin = FloatingOrigin::new(256.0);
    let mut local_x = 0.0f32;

    let mut initial_bytes = 0usize;
    // Simulate continuous 1,600 m roam across 13 streaming cells in 32 m increments.
    for step in 0..50 {
        local_x += 32.0;
        if let Some(shift) = origin.maybe_rebase([local_x, 0.0, 0.0], 128.0) {
            local_x -= shift[0];
        }
        let world = origin.local_to_world([local_x, 2.0, 0.0]);
        let expected_world_x = (step as f64 + 1.0) * 32.0;
        assert!(
            (world[0] - expected_world_x).abs() < 1e-3,
            "f64 world coordinate preserved across floating-origin rebase"
        );

        let tel = streamer.update(world, &terrain, &rules, 99);
        if step == 0 {
            initial_bytes = tel.resident_bytes;
        }
        assert_eq!(tel.active_full_cells, 9);
        assert_eq!(tel.hlod_proxy_cells, 16);
        assert!(tel.resident_bytes <= cfg.max_resident_bytes);
    }

    assert!(
        origin.rebase_count >= 5,
        "expected >=5 floating-origin rebases over 1.6 km"
    );
    let final_tel = streamer.last_telemetry();
    // Memory stays flat/bounded regardless of total travel distance!
    assert!(
        final_tel.resident_bytes <= initial_bytes.saturating_mul(2).max(512 * 1024),
        "resident memory must remain flat over 1.6 km travel (init={}, final={})",
        initial_bytes,
        final_tel.resident_bytes
    );
}

#[test]
fn retained_ui_layout_hit_testing_multilingual_text_and_game_plugin_work() {
    use crate::game_stage::{GameCommand, GamePlugin, HostedGame};
    use crate::ui::{
        A11yRole, FlexAxis, UiKind, UiNode, UiStyle, layout_ui, measure_text_width_px,
    };

    struct DummyPlugin {
        pings: u32,
    }
    impl GamePlugin for DummyPlugin {
        fn plugin_id(&self) -> &'static str {
            "dummy_stage"
        }
        fn on_mount(&mut self, rt: &mut StageRuntime) -> Result<(), String> {
            rt.stage_mut().upsert_entity(
                "beacon",
                "Beacon",
                None,
                LocalTransform {
                    translation: [0.0, 1.5, 0.0],
                    ..LocalTransform::default()
                },
                BTreeMap::new(),
            );
            rt.register_anchor("beacon_pin", "beacon", [0.0, 0.5, 0.0]);
            Ok(())
        }
        fn on_command(&mut self, _rt: &mut StageRuntime, cmd: &GameCommand) -> Result<(), String> {
            if cmd.kind == "ping" {
                self.pings += 1;
                Ok(())
            } else {
                Err("unknown".into())
            }
        }
        fn build_ui(&self, _report: &StageTickReport) -> Option<UiNode> {
            Some(UiNode {
                id: "root".into(),
                kind: UiKind::Panel,
                style: UiStyle {
                    axis: FlexAxis::Column,
                    width: Some(300.0),
                    ..UiStyle::default()
                },
                children: vec![
                    UiNode {
                        id: "title".into(),
                        kind: UiKind::Label {
                            text: "Ganbate 엔진 · テスト".into(),
                        },
                        style: UiStyle::default(),
                        children: Vec::new(),
                    },
                    UiNode {
                        id: "go_btn".into(),
                        kind: UiKind::Button {
                            label: "Ping".into(),
                            action_id: "ping".into(),
                        },
                        style: UiStyle::default(),
                        children: Vec::new(),
                    },
                    UiNode {
                        id: "pin".into(),
                        kind: UiKind::AnchorPin {
                            anchor_id: "beacon_pin".into(),
                            label: "Beacon".into(),
                        },
                        style: UiStyle::default(),
                        children: Vec::new(),
                    },
                ],
            })
        }
    }

    assert!(measure_text_width_px("엔진", 14.0) > measure_text_width_px("en", 14.0));
    let mut game = HostedGame::mount(
        StageRuntime::new(DEFAULT_FIXED_DT),
        DummyPlugin { pings: 0 },
    )
    .expect("mount");
    game.dispatch(&GameCommand {
        kind: "ping".into(),
        payload: Value::Null,
    })
    .expect("dispatch");
    assert_eq!(game.plugin.pings, 1);

    let report = game.step_fixed(1);
    let ui = game.build_ui(&report).expect("ui");
    let out = layout_ui(&ui, 1280.0, 720.0, &report.anchors);
    let btn_node = out
        .a11y
        .iter()
        .find(|n| n.role == A11yRole::Button)
        .expect("button a11y");
    assert_eq!(
        out.hit_test(
            btn_node.rect.x + btn_node.rect.w * 0.5,
            btn_node.rect.y + btn_node.rect.h * 0.5,
        ),
        Some("ping")
    );
    assert!(out.a11y.iter().any(|n| n.id == "pin"));
}

#[test]
fn open_world_soundscape_footsteps_prop_impacts_and_landmark_discovery() {
    use crate::foliage::FoliageRule;
    use crate::terrain::{SculptBrush, TerrainField};
    use crate::world_props::DynamicPropShape;

    let terrain = TerrainField::generate_coastal_island(65, 65, 4.0, 2026).expect("coastal island");
    let mut rt = StageRuntime::new(DEFAULT_FIXED_DT);
    rt.attach_open_world_terrain(
        terrain,
        vec![FoliageRule::meadow_grass_tuft()],
        StreamingConfig::default(),
        2026,
    )
    .expect("attach terrain");
    let landmarks = rt.populate_island_landmarks().expect("populate landmarks");
    assert!(landmarks >= 18);

    // Spawn player on central courtyard, walk toward the northern Shrine Gate (z = -12).
    rt.spawn_player(
        "player",
        [0.0, 2.35, 0.0],
        CharacterSettings::default(),
        LocomotionConfig::default(),
    );
    let _ = rt.step_fixed(48);

    // Sculpt earth nearby -> fires sculpt audio + sculpt VFX particles.
    let _ = rt
        .sculpt_terrain(SculptBrush::Raise, 4.0, 4.0, 6.0, 1.5)
        .expect("sculpt");
    assert!(rt.fx().active_voice_count() > 0);

    // Drop a heavy dynamic boulder from height -> impacts terrain and triggers impact audio+VFX.
    rt.spawn_dynamic_prop(
        "boulder_test",
        DynamicPropShape::Sphere { radius: 0.6 },
        [2.0, 8.5, 2.0],
        [0.6, 0.58, 0.54, 1.0],
        "matte",
    )
    .expect("spawn boulder");

    // Sprint north toward shrine_gate while boulder falls & lands.
    rt.set_action(Action::MoveForward, true);
    rt.set_action(Action::Sprint, true);
    let mut saw_footstep = false;
    let mut saw_prop_impact = false;
    let mut saw_shrine = false;
    for _ in 0..8 {
        let rep = rt.step_fixed(40);
        for cue in &rep.fired_audio {
            if cue.cue.starts_with("ow_footstep_") {
                saw_footstep = true;
            }
            if cue.cue == "ow_prop_impact_stone" {
                saw_prop_impact = true;
            }
        }
        if let Some(lm) = &rep.landmarks
            && lm.discovered.iter().any(|id| id == "shrine_gate")
        {
            saw_shrine = true;
        }
    }
    assert!(saw_footstep, "expected stride-synced terrain footsteps");
    assert!(saw_prop_impact, "expected boulder terrain impact audio");
    assert!(saw_shrine, "expected shrine_gate landmark discovery");
    // Verify autonomous coastal AI agents moved cleanly on the deterministic clock.
    let bird = rt.stage().entity("ai_bird_0").expect("ai_bird_0 entity");
    let wisp = rt
        .stage()
        .entity("ai_wisp_north")
        .expect("ai_wisp_north entity");
    assert!(bird.world_position()[1] > 8.0);
    assert!(wisp.world_position()[1] > 2.0);
}

#[test]
fn open_world_environment_cycle_and_save_load_snapshot() {
    use crate::foliage::FoliageRule;
    use crate::terrain::{SculptBrush, TerrainField};

    let terrain = TerrainField::generate_coastal_island(65, 65, 4.0, 2026).expect("island");
    let mut rt = StageRuntime::new(DEFAULT_FIXED_DT);
    rt.attach_open_world_terrain(
        terrain,
        vec![FoliageRule::meadow_grass_tuft()],
        StreamingConfig::default(),
        2026,
    )
    .expect("attach");
    rt.spawn_player(
        "player",
        [0.0, 2.35, 0.0],
        CharacterSettings::default(),
        LocomotionConfig::default(),
    );
    rt.set_environment(16.0, 1.0, "rain", 0.25)
        .expect("set env");
    let sculpted_h = rt
        .sculpt_terrain(SculptBrush::Raise, 8.0, -8.0, 10.0, 3.5)
        .expect("sculpt");
    let rep = rt.step_fixed(64); // 0.4 s -> +0.4 h solar advance
    let env = rep.env.expect("env in tick report");
    assert!((env.time_of_day_hours - 16.4).abs() < 0.02);
    assert_eq!(env.weather, "rain");

    let saved = rt.export_world_state_json().expect("export");
    assert!(saved.contains("\"rain\""));

    // Create a brand new runtime, restore from snapshot, and verify terrain + atmosphere match!
    let mut restored = StageRuntime::new(DEFAULT_FIXED_DT);
    let fresh = TerrainField::generate_coastal_island(65, 65, 4.0, 2026).expect("fresh island");
    restored
        .attach_open_world_terrain(
            fresh,
            vec![FoliageRule::meadow_grass_tuft()],
            StreamingConfig::default(),
            2026,
        )
        .expect("attach fresh");
    restored.spawn_player(
        "player",
        [5.0, 2.35, 5.0],
        CharacterSettings::default(),
        LocomotionConfig::default(),
    );
    let deltas = restored
        .import_world_state_json(saved.as_bytes())
        .expect("import");
    assert!(deltas > 0, "expected sculpted terrain deltas restored");
    let h_after = restored.terrain().expect("terrain").height_at(8.0, -8.0);
    assert!(
        (h_after - sculpted_h).abs() < 0.05,
        "expected restored sculpt height ~{sculpted_h}, got {h_after}"
    );
    assert_eq!(restored.environment().weather, "rain");
}

#[test]
fn open_world_water_buoyancy_camera_modes_and_landmark_warp() {
    use crate::camera::CameraMode;
    use crate::foliage::FoliageRule;
    use crate::terrain::TerrainField;

    let terrain = TerrainField::generate_coastal_island(65, 65, 4.0, 2026).expect("island");
    let sea_y = terrain.sea_level_y;
    let mut rt = StageRuntime::new(DEFAULT_FIXED_DT);
    rt.attach_open_world_terrain(
        terrain,
        vec![FoliageRule::meadow_grass_tuft()],
        StreamingConfig::default(),
        2026,
    )
    .expect("attach");
    rt.populate_island_landmarks().expect("landmarks");
    rt.spawn_player(
        "player",
        [0.0, 2.35, 0.0],
        CharacterSettings::default(),
        LocomotionConfig::default(),
    );

    // Cycle camera modes and verify geometry changes cleanly.
    rt.set_camera_mode(CameraMode::FirstPerson);
    let fp = rt.step_fixed(4);
    assert_eq!(fp.camera_mode, Some(CameraMode::FirstPerson));
    rt.set_camera_mode(CameraMode::AerialOverlook);
    let aerial = rt.step_fixed(4);
    assert_eq!(aerial.camera_mode, Some(CameraMode::AerialOverlook));
    assert!(aerial.camera.eye[1] > fp.camera.eye[1] + 5.0);
    rt.set_camera_mode(CameraMode::ThirdPerson);

    // Warp directly to Harbor Pier: verify pier stands over deep lagoon AND player settles grounded on the pier deck!
    let feet = rt.warp_to_landmark("harbor_pier").expect("warp");
    assert!(
        feet[2] > 20.0,
        "expected warp onto harbor pier, got {feet:?}"
    );
    let settled = rt.step_fixed(40);
    let ch = settled.character.expect("character after harbor pier warp");
    assert!(
        ch.grounded,
        "expected player grounded on harbor pier static collider, got feet={:?}",
        ch.feet_position
    );
    let water_z = feet[2] + 7.5;
    let seabed = rt.terrain().expect("terrain").height_at(feet[0], water_z);
    assert!(
        seabed < sea_y - 0.8,
        "expected deep harbor lagoon ahead of pier (z={water_z}), got seabed={seabed}"
    );

    rt.spawn_dynamic_prop(
        "float_crate",
        DynamicPropShape::Box {
            half_extents: [0.45, 0.45, 0.45],
        },
        [feet[0], sea_y + 2.4, water_z],
        [0.62, 0.44, 0.26, 1.0],
        "wood",
    )
    .expect("crate");
    rt.spawn_dynamic_prop(
        "sink_boulder",
        DynamicPropShape::Sphere { radius: 0.45 },
        [feet[0] + 2.0, sea_y + 2.4, water_z],
        [0.52, 0.50, 0.48, 1.0],
        "matte",
    )
    .expect("boulder");

    let mut saw_splash = false;
    for _ in 0..8 {
        let rep = rt.step_fixed(60);
        if rep.fired_audio.iter().any(|c| c.cue == "ow_water_splash") {
            saw_splash = true;
        }
    }
    assert!(saw_splash, "expected water entry splash audio cue");
    let crate_y = rt
        .stage()
        .entity("float_crate")
        .expect("crate entity")
        .world_position()[1];
    let boulder_y = rt
        .stage()
        .entity("sink_boulder")
        .expect("boulder entity")
        .world_position()[1];
    assert!(
        crate_y > sea_y - 0.55 && crate_y < sea_y + 0.65,
        "expected wooden crate to float near sea level ({sea_y}), got {crate_y}"
    );
    assert!(
        boulder_y < crate_y - 0.4,
        "expected stone boulder ({boulder_y}) to sink deeper than floating wood crate ({crate_y})"
    );
}

#[test]
fn open_world_weather_wind_scarf_and_cinematic_camera_tour() {
    use crate::animgraph::SpringChain;
    use crate::camera::{CameraFlightStop, interpolate_camera_path};
    use crate::foliage::FoliageRule;
    use crate::terrain::TerrainField;

    // 1. Multi-stop Catmull-Rom camera rail hits endpoints exactly and blends smoothly mid-flight.
    let stops = [
        CameraFlightStop {
            eye: [0.0, 2.0, 10.0],
            target: [0.0, 1.0, 0.0],
            fov_y_deg: 46.0,
        },
        CameraFlightStop {
            eye: [12.0, 8.0, 4.0],
            target: [0.0, 2.0, -4.0],
            fov_y_deg: 54.0,
        },
        CameraFlightStop {
            eye: [-6.0, 12.0, -10.0],
            target: [0.0, 1.0, 0.0],
            fov_y_deg: 48.0,
        },
    ];
    let c0 = interpolate_camera_path(&stops, 0.0, 16.0 / 9.0).expect("t=0");
    let cm = interpolate_camera_path(&stops, 0.5, 16.0 / 9.0).expect("t=0.5");
    let c1 = interpolate_camera_path(&stops, 1.0, 16.0 / 9.0).expect("t=1");
    assert_eq!(c0.eye, stops[0].eye);
    assert!((cm.eye[0] - stops[1].eye[0]).abs() < 1e-4);
    assert_eq!(c1.eye, stops[2].eye);

    // 2. Storm weather wind bends the player's Verlet scarf strictly farther than calm clear weather.
    let build_world = |weather: &str| {
        let terrain = TerrainField::generate_coastal_island(65, 65, 4.0, 2026).expect("island");
        let mut rt = StageRuntime::new(DEFAULT_FIXED_DT);
        rt.attach_open_world_terrain(
            terrain,
            vec![FoliageRule::meadow_grass_tuft()],
            StreamingConfig::default(),
            2026,
        )
        .expect("attach");
        rt.populate_island_landmarks().expect("landmarks");
        rt.spawn_player(
            "player",
            [0.0, 2.35, 0.0],
            CharacterSettings::default(),
            LocomotionConfig::default(),
        );
        rt.anim_graph_mut().add_spring_chain(SpringChain::new(
            "traveler_scarf",
            [0.0, 3.75, 0.0],
            3,
            0.18,
            24.0,
            0.12,
        ));
        rt.set_environment(15.0, 0.0, weather, 0.4).expect("env");
        rt
    };

    let mut clear_rt = build_world("clear");
    let mut storm_rt = build_world("storm");
    let r_clear = clear_rt.step_fixed(120);
    let r_storm = storm_rt.step_fixed(120);
    let clear_tip = r_clear.anim_graph.expect("anim").spring_tips[0].1;
    let storm_tip = r_storm.anim_graph.expect("anim").spring_tips[0].1;
    let clear_deflect = clear_tip[0].hypot(clear_tip[2]);
    let storm_deflect = storm_tip[0].hypot(storm_tip[2]);
    assert!(
        storm_deflect > clear_deflect + 0.08,
        "expected storm wind to deflect scarf farther ({storm_deflect}) than clear ({clear_deflect})"
    );

    // 3. Landmark cinematic tour sweeps smoothly above the island and auto-cancels on player move.
    let stop_count = clear_rt.start_landmark_camera_tour(4.0).expect("tour");
    assert!(stop_count >= 5);
    assert!(clear_rt.is_camera_flight_active());
    for _ in 0..4 {
        clear_rt.step_fixed(64);
    }
    let mid_tour = clear_rt.step_fixed(64); // 2.0 s midpoint of 4.0 s tour
    assert!(
        mid_tour.camera.eye[1] > 9.0,
        "expected elevated aerial tour eye, got {:?}",
        mid_tour.camera.eye
    );
    clear_rt.set_analog_move(1.0, 0.0);
    clear_rt.step_fixed(2);
    assert!(
        !clear_rt.is_camera_flight_active(),
        "expected player movement input to cancel active camera tour"
    );
}

#[test]
fn cooked_chunk_manifest_hysteresis_priority_eviction_and_parity_are_deterministic() {
    use crate::streaming::{CellCoord, CellTier, StreamingChunkLoader, WorldChunkManifest};

    let terrain = TerrainField::generate_coastal_island(65, 65, 4.0, 2026).expect("island");
    let manifest = WorldChunkManifest::from_terrain_grid("coastal_island", &terrain, 64.0, -2, 2);
    assert_eq!(manifest.chunks.len(), 25);

    // JSON round-trip preserves exact manifest hash.
    let encoded = ganbate_core::json::to_compact(&manifest.to_json()).expect("encode");
    let decoded = WorldChunkManifest::from_json_bytes(encoded.as_bytes()).expect("decode");
    assert_eq!(decoded.manifest_hash, manifest.manifest_hash);
    assert_eq!(decoded.chunks.len(), 25);

    // Priority ordering: ActiveFull near chunks appear strictly before HlodProxy chunks.
    let mut loader = StreamingChunkLoader::new(decoded, 400_000);
    let diff0 = loader.reconcile([0.0, 0.0, 0.0]);
    assert!(!diff0.load.is_empty());
    assert_eq!(diff0.load[0].tier, CellTier::ActiveFull);
    let first_hlod = diff0
        .load
        .iter()
        .position(|r| r.tier == CellTier::HlodProxy);
    let last_active = diff0
        .load
        .iter()
        .rposition(|r| r.tier == CellTier::ActiveFull);
    if let (Some(a), Some(h)) = (last_active, first_hlod) {
        assert!(
            a < h,
            "all ActiveFull chunks must be prioritized before HlodProxy chunks"
        );
    }

    // Mark a boundary chunk resident as ActiveFull and verify LOD hysteresis prevents thrashing
    // when stepping slightly past active_radius_m (within hysteresis_m).
    let origin_cell = CellCoord { cx: 0, cz: 0 };
    assert!(loader.mark_loaded(origin_cell, CellTier::ActiveFull, 120_000, 0x1111));
    let cell_center = loader.manifest().chunks[&origin_cell].center_world();
    let edge_x = cell_center[0] + f64::from(loader.manifest().active_radius_m) + 3.0;
    let diff_hyst = loader.reconcile([edge_x, 0.0, cell_center[2]]);
    assert!(
        !diff_hyst.load.iter().any(|r| r.coord == origin_cell),
        "hysteresis band must prevent thrashing origin chunk down to HLOD"
    );

    // Hard memory budget eviction removes farthest chunks first while keeping nearest resident.
    let near = CellCoord { cx: 0, cz: 0 };
    let mid = CellCoord { cx: 1, cz: 0 };
    let far = CellCoord { cx: 2, cz: 2 };
    let _ = loader.reconcile([32.0, 0.0, 32.0]);
    loader.mark_loaded(near, CellTier::ActiveFull, 180_000, 1);
    loader.mark_loaded(mid, CellTier::ActiveFull, 180_000, 2);
    loader.mark_loaded(far, CellTier::HlodProxy, 180_000, 3);
    let diff_budget = loader.reconcile([32.0, 0.0, 32.0]);
    assert!(
        diff_budget.resident_bytes <= 400_000,
        "resident_bytes {} exceeded 400_000 budget",
        diff_budget.resident_bytes
    );
    assert!(
        loader.resident_chunks().contains_key(&near),
        "nearest chunk must be retained under memory pressure"
    );

    // Canonical open-world parity scenario is 100% deterministic across repeated runs.
    let a = crate::parity::run_canonical_open_world_parity_scenario().expect("parity a");
    let b = crate::parity::run_canonical_open_world_parity_scenario().expect("parity b");
    assert_eq!(a, b);
    assert_eq!(a.total_steps, 128);
    assert!(a.resident_chunks >= 4);
    assert!(a.nav_waypoints >= 2);
    assert!(a.landmarks_total >= 3);
}
