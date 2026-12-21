//! Unified deterministic runtime for Ganbate Engine (`ganbate-runtime`).
//!
//! Connects Ganbate's modular zero-dependency crates into one portable, headless-testable runtime
//! loop that executes identically on native Vulkan/Metal hosts and `wasm32-unknown-unknown`:
//!
//! - **Stage & Prefabs** ([`stage`]): Live entity hierarchy with `ganbate-scene` prefab expansion,
//!   overrides, despawning, and deterministic parent-before-child world matrix propagation.
//! - **Sequencer Playback** ([`playback`]): Multi-track `ganbate.sequence/1` evaluation driving
//!   cameras, entity transform curves, skeletal blend layers, VFX triggers, and audio cues.
//! - **VFX & Spatial Audio** ([`fx`]): Deterministic `ganbate-vfx` particle simulation and
//!   `ganbate-audio` spatial `VoicePool` mixing synced to the active camera listener.
//! - **Deterministic Physics** (`ganbate-physics`): Optional `160 Hz` fixed-step [`ScenePhysics`]
//!   synchronized directly onto stage entities.
//! - **3D-to-2D Anchors** ([`anchor`]): Named screen-space anchor projections for thin web/native
//!   HUD overlays.

pub mod anchor;
pub mod animgraph;
pub mod camera;
pub mod character;
pub mod choreography;
pub mod foliage;
pub mod fx;
pub mod game_stage;
pub mod input;
pub mod math;
pub mod playback;
pub mod snapshot;
pub mod stage;
pub mod streaming;
pub mod terrain;
pub mod ui;
pub mod world_audio;
pub mod world_props;

use std::collections::{BTreeMap, BTreeSet};

use ganbate_audio::SoundBank;
use ganbate_core::json::Value;
use ganbate_physics::character::CharacterSettings;
use ganbate_physics::math::Vec3 as PhysVec3;
use ganbate_physics::scene::{MAX_STEPS_PER_CALL, ScenePhysics};
use ganbate_physics::shape::Shape;
use ganbate_physics::world::{BodyDesc, BodyKind, ColliderDesc};
use ganbate_physics::{BodyId, PhysicsWorld, Settings as PhysicsSettings};
use ganbate_seq::{EvaluatedSkeletalLayer, Sequence};
use ganbate_vfx::{VfxAsset, VfxStats};

use crate::anchor::{AnchorRegistry, ProjectedAnchor};
use crate::animgraph::{AnimGraphConfig, AnimGraphOutput, AnimGraphRuntime};
use crate::camera::SpringArmCamera;
use crate::character::{CharacterSnapshot, LocomotionConfig, PlayerController};
use crate::foliage::FoliageRule;
use crate::fx::{DispatchedAudioCue, DispatchedVfxBurst, FxRuntime, WorldParticle};
use crate::input::{Action, InputAccumulator, InputState};
use crate::math::{CameraFrame, StateHasher, Vec3};
use crate::playback::SequencePlayer;
use crate::stage::{LocalTransform, PrefabLibrary, StageEntity, StageWorld};
use crate::streaming::{StreamTelemetry, StreamingConfig, WorldPartitionStreamer};
use crate::terrain::TerrainField;
use crate::world_props::{
    DynamicPropShape, TriggerEvent, TriggerEventKind, TriggerVolume, make_primitive_component,
    populate_island_landmarks,
};

/// Default fixed simulation step (`160 Hz` = `6.25 ms`), matching Ganbate's deterministic physics.
pub const DEFAULT_FIXED_DT: f32 = 1.0 / 160.0;

/// Maximum fixed sub-steps executed in a single [`StageRuntime::advance`] call.
pub const MAX_SUBSTEPS_PER_ADVANCE: u32 = MAX_STEPS_PER_CALL;

/// Open-world landmark discovery state reported per tick when trigger volumes are active.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LandmarkStatus {
    pub active_id: Option<String>,
    pub active_label: Option<String>,
    pub discovered: Vec<String>,
    pub total: usize,
    pub recent_events: Vec<TriggerEvent>,
}

/// Deterministic summary emitted after stepping [`StageRuntime`].
#[derive(Clone, Debug)]
pub struct StageTickReport {
    pub steps_run: u32,
    pub total_steps: u64,
    pub sim_time_s: f32,
    pub state_hash: u64,
    pub physics_hash: Option<u64>,
    pub camera: CameraFrame,
    pub anchors: Vec<ProjectedAnchor>,
    pub skeletal_layers: Vec<EvaluatedSkeletalLayer>,
    pub vfx_stats: VfxStats,
    pub fired_vfx: Vec<DispatchedVfxBurst>,
    pub active_audio_voices: usize,
    pub audio_peak_db: f32,
    pub fired_audio: Vec<DispatchedAudioCue>,
    pub character: Option<CharacterSnapshot>,
    pub anim_graph: Option<AnimGraphOutput>,
    pub streaming: Option<StreamTelemetry>,
    pub landmarks: Option<LandmarkStatus>,
    pub physics_impacts: u64,
}

/// Unified pure-Rust game & simulation runtime shared across native desktop/mobile and WebAssembly.
pub struct StageRuntime {
    fixed_dt: f32,
    accumulator: f32,
    total_steps: u64,
    camera: CameraFrame,
    prefabs: PrefabLibrary,
    stage: StageWorld,
    anchors: AnchorRegistry,
    sequences: SequencePlayer,
    fx: FxRuntime,
    physics: Option<ScenePhysics>,
    /// Mapping from `ScenePhysics` body index -> live `StageWorld` entity ID.
    physics_bindings: BTreeMap<usize, String>,
    last_skeletal: Vec<EvaluatedSkeletalLayer>,
    input: InputAccumulator,
    player: Option<PlayerController>,
    anim_graph: AnimGraphRuntime,
    spring_arm: Option<SpringArmCamera>,
    last_character: Option<CharacterSnapshot>,
    last_anim_output: Option<AnimGraphOutput>,
    terrain: Option<TerrainField>,
    terrain_body: Option<BodyId>,
    foliage_rules: Vec<FoliageRule>,
    streamer: Option<WorldPartitionStreamer>,
    world_seed: u64,
    last_stream: Option<StreamTelemetry>,
    /// Live dynamic physics entities bound directly to `StageWorld` entities (`entity_id -> (BodyId, visual_scale)`).
    dynamic_entities: BTreeMap<String, (BodyId, Vec3)>,
    /// Previous vertical kinematics `(prev_y, prev_vy, material_tag)` per dynamic prop for impact audio/VFX.
    dynamic_kinematics: BTreeMap<String, (f32, f32, String)>,
    triggers: Vec<TriggerVolume>,
    last_trigger_events: Vec<TriggerEvent>,
    discovered_landmarks: BTreeSet<String>,
    footstep_stride_m: f32,
    was_grounded: bool,
    physics_impacts: u64,
    world_audio_ready: bool,
    world_vfx_seq: u64,
}

impl Default for StageRuntime {
    fn default() -> Self {
        Self::new(DEFAULT_FIXED_DT)
    }
}

impl StageRuntime {
    pub fn new(fixed_dt: f32) -> Self {
        let dt = if fixed_dt.is_finite() && fixed_dt > 1e-5 {
            fixed_dt
        } else {
            DEFAULT_FIXED_DT
        };
        Self {
            fixed_dt: dt,
            accumulator: 0.0,
            total_steps: 0,
            camera: CameraFrame::default(),
            prefabs: PrefabLibrary::default(),
            stage: StageWorld::new(),
            anchors: AnchorRegistry::new(),
            sequences: SequencePlayer::new(),
            fx: FxRuntime::default(),
            physics: None,
            physics_bindings: BTreeMap::new(),
            last_skeletal: Vec::new(),
            input: InputAccumulator::new(),
            player: None,
            anim_graph: AnimGraphRuntime::default(),
            spring_arm: None,
            last_character: None,
            last_anim_output: None,
            terrain: None,
            terrain_body: None,
            foliage_rules: Vec::new(),
            streamer: None,
            world_seed: 1337,
            last_stream: None,
            dynamic_entities: BTreeMap::new(),
            dynamic_kinematics: BTreeMap::new(),
            triggers: Vec::new(),
            last_trigger_events: Vec::new(),
            discovered_landmarks: BTreeSet::new(),
            footstep_stride_m: 0.0,
            was_grounded: true,
            physics_impacts: 0,
            world_audio_ready: false,
            world_vfx_seq: 1,
        }
    }

    fn ensure_world_audio(&mut self) {
        if !self.world_audio_ready {
            world_audio::register_open_world_soundscape(&mut self.fx);
            world_audio::register_open_world_vfx(&mut self.fx);
            self.world_audio_ready = true;
        }
    }

    fn spawn_world_vfx_burst(&mut self, asset_id: &str, pos: Vec3, scale: f32) {
        self.world_vfx_seq += 1;
        let id = format!("ow_{asset_id}_{}", self.world_vfx_seq);
        let _ = self.fx.spawn_vfx(id, asset_id, None, pos, scale);
    }

    pub fn with_soundbank(mut self, bank: SoundBank, max_voices: usize) -> Self {
        self.fx = FxRuntime::new(bank, max_voices);
        self
    }

    pub fn fixed_dt(&self) -> f32 {
        self.fixed_dt
    }

    pub fn total_steps(&self) -> u64 {
        self.total_steps
    }

    pub fn sim_time_s(&self) -> f32 {
        self.total_steps as f32 * self.fixed_dt
    }

    pub fn camera(&self) -> &CameraFrame {
        &self.camera
    }

    pub fn set_camera(&mut self, camera: CameraFrame) {
        self.camera = camera;
        self.fx.sync_listener(&self.camera);
    }

    pub fn prefabs(&self) -> &PrefabLibrary {
        &self.prefabs
    }

    pub fn stage(&self) -> &StageWorld {
        &self.stage
    }

    pub fn stage_mut(&mut self) -> &mut StageWorld {
        &mut self.stage
    }

    pub fn anchors(&self) -> &AnchorRegistry {
        &self.anchors
    }

    pub fn anchors_mut(&mut self) -> &mut AnchorRegistry {
        &mut self.anchors
    }

    pub fn sequences(&self) -> &SequencePlayer {
        &self.sequences
    }

    pub fn fx(&self) -> &FxRuntime {
        &self.fx
    }

    pub fn fx_mut(&mut self) -> &mut FxRuntime {
        &mut self.fx
    }

    pub fn register_prefab(
        &mut self,
        asset_id: impl Into<String>,
        doc: Value,
    ) -> Result<(), String> {
        self.prefabs.register(asset_id, doc)
    }

    pub fn register_prefab_json(
        &mut self,
        asset_id: impl Into<String>,
        bytes: &[u8],
    ) -> Result<(), String> {
        let doc = ganbate_core::json::parse(bytes)?;
        self.register_prefab(asset_id, doc)
    }

    pub fn load_scene_document(&mut self, scene_doc: &Value) -> Result<usize, String> {
        self.stage.load_scene_document(scene_doc, &self.prefabs)
    }

    pub fn load_scene_json(&mut self, bytes: &[u8]) -> Result<usize, String> {
        let doc = ganbate_core::json::parse(bytes)?;
        self.load_scene_document(&doc)
    }

    /// Spawns a prefab from a compact JSON request:
    /// `{"prefab":"...","instance_id":"...","parent":null,"transform":{"translation":[...],"rotation":[...],"scale":[...]},"overrides":{...}}`
    pub fn spawn_prefab_json(&mut self, bytes: &[u8]) -> Result<Vec<String>, String> {
        let root = ganbate_core::json::parse(bytes)?;
        let prefab = root
            .get("prefab")
            .ok_or_else(|| "spawn_prefab requires 'prefab'".to_string())?
            .string()?;
        let instance_id = root
            .get("instance_id")
            .ok_or_else(|| "spawn_prefab requires 'instance_id'".to_string())?
            .string()?;
        let parent = match root.get("parent") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        };
        let root_transform = root
            .get("transform")
            .filter(|v| !matches!(v, Value::Null))
            .map(LocalTransform::from_component_value);
        let mut overrides: BTreeMap<String, BTreeMap<String, Value>> = BTreeMap::new();
        if let Some(Value::Object(map)) = root.get("overrides") {
            for (ent_id, comps) in map {
                if let Value::Object(comp_map) = comps {
                    overrides.insert(ent_id.clone(), comp_map.clone());
                }
            }
        }
        self.spawn_prefab(prefab, instance_id, parent, root_transform, &overrides)
    }

    pub fn register_vfx_json(&mut self, bytes: &[u8]) -> Result<(), String> {
        let raw = std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 VFX json: {e}"))?;
        let asset = VfxAsset::from_json_str(raw)?;
        self.register_vfx_asset(asset)
    }

    pub fn register_synth_recipe_json(
        &mut self,
        cue_id: impl Into<String>,
        bytes: &[u8],
    ) -> Result<usize, String> {
        self.fx.register_synth_recipe_json(cue_id, bytes)
    }

    pub fn register_sequence_json(
        &mut self,
        id: impl Into<String>,
        bytes: &[u8],
    ) -> Result<(), String> {
        let seq = Sequence::from_json_bytes(bytes)?;
        self.register_sequence(id, seq)
    }

    pub fn scrub_sequence(&mut self, id: &str, time_ms: f32) -> Result<StageTickReport, String> {
        let frame = self.sequences.scrub(id, time_ms)?;
        if let Some(cam) = frame.camera {
            self.camera.eye = cam.eye;
            self.camera.target = cam.target;
            self.camera.fov_y_deg = cam.fov;
        }
        for tr in frame.transforms {
            self.stage.set_local_transform(
                &tr.target,
                LocalTransform {
                    translation: tr.position,
                    rotation_deg: tr.euler_deg,
                    scale: tr.scale,
                },
            );
        }
        self.last_skeletal = frame.skeletal;
        self.stage.recompute_world_matrices();
        self.fx.sync_listener(&self.camera);
        Ok(self.step_fixed(0))
    }

    pub fn spawn_prefab(
        &mut self,
        prefab_asset_id: &str,
        instance_id: &str,
        parent: Option<String>,
        root_transform: Option<LocalTransform>,
        overrides: &BTreeMap<String, BTreeMap<String, Value>>,
    ) -> Result<Vec<String>, String> {
        self.stage.spawn_prefab(
            &self.prefabs,
            prefab_asset_id,
            instance_id,
            parent,
            root_transform,
            overrides,
        )
    }

    pub fn despawn(&mut self, root_id: &str) -> usize {
        if let Some((body_id, _)) = self.dynamic_entities.remove(root_id)
            && let Some(phys) = self.physics.as_mut()
        {
            phys.world.destroy_body(body_id);
        }
        self.stage.despawn_subtree(root_id)
    }

    /// Upserts a single entity directly from JSON:
    /// `{"id":"...","name":"...","parent":null,"transform":{...},"components":{...}}`.
    pub fn upsert_entity_json(&mut self, bytes: &[u8]) -> Result<(), String> {
        let root = ganbate_core::json::parse(bytes)?;
        let id = root
            .get("id")
            .ok_or_else(|| "upsert_entity requires 'id'".to_string())?
            .string()?;
        let name = root.get("name").and_then(|v| v.string().ok()).unwrap_or(id);
        let parent = match root.get("parent") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        };
        let local = root
            .get("transform")
            .filter(|v| !matches!(v, Value::Null))
            .map(LocalTransform::from_component_value)
            .unwrap_or_default();
        let mut components = BTreeMap::new();
        if let Some(Value::Object(map)) = root.get("components") {
            components = map.clone();
        }
        self.stage
            .upsert_entity(id, name, parent, local, components);
        self.stage.recompute_world_matrices();
        Ok(())
    }

    /// Casts a screen-space ray through `(ndc_x, ndc_y)` (`[-1..1]`) from the active camera onto
    /// the attached open-world [`TerrainField`].
    pub fn raycast_terrain_screen(&self, ndc_x: f32, ndc_y: f32) -> Option<Vec3> {
        let terrain = self.terrain.as_ref()?;
        let (origin, dir) = crate::math::ray_from_camera(&self.camera, ndc_x, ndc_y);
        terrain.raycast(origin, dir, 380.0)
    }

    /// Populates pure-data open-world architectural landmarks (Shrine Gate, Stone Lanterns, Harbor
    /// Pier, Highland Overlook) and registers interactive trigger volumes around each landmark.
    pub fn populate_island_landmarks(&mut self) -> Result<usize, String> {
        let Some(terrain) = self.terrain.as_ref() else {
            return Err("no open-world terrain attached".into());
        };
        let (count, triggers) = populate_island_landmarks(&mut self.stage, terrain);
        self.triggers = triggers;
        self.discovered_landmarks.clear();
        self.ensure_world_audio();
        Ok(count)
    }

    /// Spawns a live 160 Hz dynamic rigid-body prop (rolling boulder or physics crate) in
    /// `ganbate-physics` and binds it to a rendered `"primitive"` entity in `StageWorld`.
    pub fn spawn_dynamic_prop(
        &mut self,
        id: impl Into<String>,
        shape: DynamicPropShape,
        position: Vec3,
        color_rgba: [f32; 4],
        material: &str,
    ) -> Result<(), String> {
        let id = id.into();
        if self.physics.is_none() {
            self.physics = Some(ScenePhysics {
                world: PhysicsWorld::new(PhysicsSettings::default()),
                bodies: Vec::new(),
            });
        }
        let phys = self.physics.as_mut().expect("physics initialized");
        if let Some((old_body, _)) = self.dynamic_entities.remove(&id) {
            phys.world.destroy_body(old_body);
        }
        let body = phys.world.create_body(&BodyDesc {
            kind: BodyKind::Dynamic,
            position: PhysVec3::new(position[0], position[1], position[2]),
            linear_damping: 0.12,
            angular_damping: 0.16,
            ..BodyDesc::default()
        })?;
        let (phys_shape, prim_kind, visual_scale) = match shape {
            DynamicPropShape::Sphere { radius } => {
                let r = radius.clamp(0.15, 4.0);
                (Shape::Sphere { radius: r }, "sphere", [r, r, r])
            }
            DynamicPropShape::Box { half_extents } => {
                let hx = half_extents[0].clamp(0.1, 4.0);
                let hy = half_extents[1].clamp(0.1, 4.0);
                let hz = half_extents[2].clamp(0.1, 4.0);
                (
                    Shape::Box {
                        half_extents: PhysVec3::new(hx, hy, hz),
                    },
                    "box",
                    [hx * 2.0, hy * 2.0, hz * 2.0],
                )
            }
        };
        let mut cdesc = ColliderDesc::new(phys_shape);
        cdesc.restitution = 0.25;
        cdesc.friction = 0.65;
        phys.world.add_collider(body, &cdesc)?;
        let pose_m = phys
            .world
            .body_pose(body)
            .map(|iso| iso.to_matrix())
            .unwrap_or(crate::math::IDENTITY_MAT4);
        let scaled = scale_matrix_columns(pose_m, visual_scale);
        self.stage.upsert_entity(
            id.clone(),
            id.clone(),
            None,
            LocalTransform {
                translation: position,
                rotation_deg: [0.0; 3],
                scale: visual_scale,
            },
            make_primitive_component(prim_kind, color_rgba, material),
        );
        self.stage.set_world_matrix_override(&id, Some(scaled));
        self.stage.recompute_world_matrices();
        self.dynamic_kinematics
            .insert(id.clone(), (position[1], 0.0, material.to_string()));
        self.dynamic_entities.insert(id, (body, visual_scale));
        Ok(())
    }

    pub fn add_trigger_volume(&mut self, trigger: TriggerVolume) {
        self.triggers.push(trigger);
    }

    pub fn trigger_events(&self) -> &[TriggerEvent] {
        &self.last_trigger_events
    }

    pub fn register_anchor(
        &mut self,
        id: impl Into<String>,
        entity_id: impl Into<String>,
        local_offset: Vec3,
    ) {
        self.anchors.register(id, entity_id, local_offset);
    }

    pub fn register_sequence(
        &mut self,
        id: impl Into<String>,
        seq: Sequence,
    ) -> Result<(), String> {
        self.sequences.register(id, seq)
    }

    pub fn play_sequence(&mut self, id: &str, speed: f32) -> Result<(), String> {
        self.sequences.play(id, speed)
    }

    pub fn stop_sequence(&mut self, id: &str) -> bool {
        self.sequences.stop(id)
    }

    pub fn register_vfx_asset(&mut self, asset: VfxAsset) -> Result<(), String> {
        self.fx.register_vfx_asset(asset)
    }

    /// Attaches a cooked `ganbate-physics` [`ScenePhysics`] simulation and maps body indices to
    /// stage entity IDs.
    pub fn attach_physics(&mut self, physics: ScenePhysics, bindings: BTreeMap<usize, String>) {
        self.physics = Some(physics);
        self.physics_bindings = bindings;
    }

    pub fn physics(&self) -> Option<&ScenePhysics> {
        self.physics.as_ref()
    }

    pub fn physics_mut(&mut self) -> Option<&mut ScenePhysics> {
        self.physics.as_mut()
    }

    /// Spawns and binds a playable third-person/first-person [`PlayerController`] + [`SpringArmCamera`].
    pub fn spawn_player(
        &mut self,
        entity_id: impl Into<String>,
        spawn_feet: Vec3,
        settings: CharacterSettings,
        locomotion: LocomotionConfig,
    ) {
        let id = entity_id.into();
        let ctrl = PlayerController::new(id.clone(), spawn_feet, settings, locomotion);
        let tr = ctrl.entity_transform();
        if self.stage.entity(&id).is_none() {
            self.stage
                .upsert_entity(id.clone(), "Player", None, tr, BTreeMap::new());
        } else {
            self.stage.set_local_transform(&id, tr);
        }
        self.last_character = Some(ctrl.snapshot());
        self.player = Some(ctrl);
        if self.spring_arm.is_none() {
            self.spring_arm = Some(SpringArmCamera::default());
        }
        self.stage.recompute_world_matrices();
    }

    pub fn set_anim_graph(&mut self, config: AnimGraphConfig) {
        self.anim_graph = AnimGraphRuntime::new(config);
    }

    pub fn anim_graph_mut(&mut self) -> &mut AnimGraphRuntime {
        &mut self.anim_graph
    }

    pub fn anim_graph_ref_springs(&self) -> Option<&Vec<crate::animgraph::SpringChain>> {
        Some(&self.anim_graph.springs)
    }

    pub fn spring_arm_mut(&mut self) -> Option<&mut SpringArmCamera> {
        self.spring_arm.as_mut()
    }

    pub fn set_spring_arm(&mut self, arm: Option<SpringArmCamera>) {
        self.spring_arm = arm;
    }

    pub fn set_action(&mut self, action: Action, pressed: bool) {
        self.input.set_action(action, pressed);
    }

    pub fn set_analog_move(&mut self, x: f32, z: f32) {
        self.input.set_analog_move(x, z);
    }

    pub fn add_look_delta(&mut self, yaw_rad: f32, pitch_rad: f32) {
        self.input.add_look_delta(yaw_rad, pitch_rad);
    }

    pub fn input_mut(&mut self) -> &mut InputAccumulator {
        &mut self.input
    }

    pub fn player(&self) -> Option<&PlayerController> {
        self.player.as_ref()
    }

    /// Attaches an editable open-world [`TerrainField`], biome foliage scattering rules, and a
    /// [`WorldPartitionStreamer`], automatically installing the terrain's `Shape::Heightfield`
    /// collider into `ganbate-physics`.
    pub fn attach_open_world_terrain(
        &mut self,
        terrain: TerrainField,
        foliage_rules: Vec<FoliageRule>,
        streaming: StreamingConfig,
        seed: u64,
    ) -> Result<StreamTelemetry, String> {
        if self.physics.is_none() {
            self.physics = Some(ScenePhysics {
                world: PhysicsWorld::new(PhysicsSettings::default()),
                bodies: Vec::new(),
            });
        }
        if let Some(phys) = &mut self.physics {
            if let Some(old) = self.terrain_body.take() {
                phys.world.destroy_body(old);
            }
            self.terrain_body = Some(terrain.attach_to_physics(&mut phys.world)?);
        }
        let mut streamer = WorldPartitionStreamer::new(streaming);
        let focus = self
            .last_character
            .map(|c| streamer.origin.local_to_world(c.feet_position))
            .unwrap_or([0.0, 0.0, 0.0]);
        let tel = streamer.update(focus, &terrain, &foliage_rules, seed);
        self.terrain = Some(terrain);
        self.foliage_rules = foliage_rules;
        self.streamer = Some(streamer);
        self.world_seed = seed;
        self.last_stream = Some(tel);
        self.ensure_world_audio();
        Ok(tel)
    }

    pub fn terrain(&self) -> Option<&TerrainField> {
        self.terrain.as_ref()
    }

    pub fn terrain_mut(&mut self) -> Option<&mut TerrainField> {
        self.terrain.as_mut()
    }

    /// Applies an interactive sculpting brush, invalidates affected streamed cell meshes, and
    /// rebuilds the live `Shape::Heightfield` collider cleanly in `ganbate-physics`.
    pub fn sculpt_terrain(
        &mut self,
        brush: crate::terrain::SculptBrush,
        cx: f32,
        cz: f32,
        radius_m: f32,
        strength: f32,
    ) -> Result<f32, String> {
        let Some(terrain) = self.terrain.as_mut() else {
            return Err("no open-world terrain attached".into());
        };
        terrain.sculpt_brush(brush, cx, cz, radius_m, strength);
        let new_h = terrain.height_at(cx, cz);
        if let Some(phys) = self.physics.as_mut() {
            if let Some(old) = self.terrain_body.take() {
                phys.world.destroy_body(old);
            }
            self.terrain_body = Some(terrain.attach_to_physics(&mut phys.world)?);
        }
        if let Some(streamer) = self.streamer.as_mut() {
            streamer.invalidate_all_cells();
            let focus = self
                .last_character
                .map(|c| streamer.origin.local_to_world(c.feet_position))
                .unwrap_or([0.0, 0.0, 0.0]);
            self.last_stream =
                Some(streamer.update(focus, terrain, &self.foliage_rules, self.world_seed));
        }
        self.ensure_world_audio();
        self.fx
            .trigger_audio_cue("sfx", "ow_sculpt_earth", -6.0, 0.0, Some([cx, new_h, cz]));
        self.spawn_world_vfx_burst("ow_sculpt_sparks", [cx, new_h + 0.15, cz], 1.0);
        Ok(new_h)
    }

    pub fn streamer(&self) -> Option<&WorldPartitionStreamer> {
        self.streamer.as_ref()
    }

    pub fn audio_sample_rate(&self) -> u32 {
        self.fx.sample_rate()
    }

    pub fn trigger_audio(
        &mut self,
        bus: &str,
        cue: &str,
        gain_db: f32,
        pitch_semitones: f32,
        world_pos: Option<Vec3>,
    ) -> DispatchedAudioCue {
        self.fx
            .trigger_audio_cue(bus, cue, gain_db, pitch_semitones, world_pos)
    }

    pub fn spawn_vfx_at(
        &mut self,
        instance_id: impl Into<String>,
        asset_id: &str,
        world_origin: Vec3,
        scale: f32,
    ) -> Result<(), String> {
        self.fx
            .spawn_vfx(instance_id, asset_id, None, world_origin, scale)
    }

    pub fn pull_audio_pcm_interleaved(&mut self, block_frames: usize) -> Vec<f32> {
        self.fx.pull_audio_pcm_interleaved(block_frames)
    }

    /// Collects all active world-space particles for renderer submission.
    pub fn world_particles(&self) -> Vec<WorldParticle> {
        self.fx.collect_world_particles()
    }

    /// Advances the runtime by `dt_s` wall-clock seconds using the fixed-timestep accumulator
    /// (capped at [`MAX_SUBSTEPS_PER_ADVANCE`] steps).
    pub fn advance(&mut self, dt_s: f32) -> StageTickReport {
        if dt_s.is_finite() && dt_s > 0.0 {
            let max_window = self.fixed_dt * MAX_SUBSTEPS_PER_ADVANCE as f32;
            self.accumulator = (self.accumulator + dt_s.min(max_window)).min(max_window);
        }
        let mut steps = 0u32;
        while self.accumulator + 1e-7 >= self.fixed_dt && steps < MAX_SUBSTEPS_PER_ADVANCE {
            self.accumulator = (self.accumulator - self.fixed_dt).max(0.0);
            steps += 1;
        }
        self.step_fixed(steps)
    }

    /// Runs exactly `steps` fixed-dt (`self.fixed_dt`) simulation ticks deterministically.
    pub fn step_fixed(&mut self, steps: u32) -> StageTickReport {
        let clamped = steps.min(MAX_SUBSTEPS_PER_ADVANCE);
        let mut fired_audio = Vec::new();
        let mut fired_vfx = Vec::new();

        for _ in 0..clamped {
            self.step_once(&mut fired_audio, &mut fired_vfx);
        }

        self.stage.recompute_world_matrices();
        let anchors = self.anchors.project_all(&self.stage, &self.camera);
        let physics_hash = self.physics.as_ref().map(|p| p.world.state_hash());
        let state_hash = self.compute_state_hash(&anchors, physics_hash);

        let landmarks = if self.triggers.is_empty() {
            None
        } else {
            let active = self.triggers.iter().find(|t| t.inside);
            Some(LandmarkStatus {
                active_id: active.map(|t| t.id.clone()),
                active_label: active.map(|t| t.label.clone()),
                discovered: self.discovered_landmarks.iter().cloned().collect(),
                total: self.triggers.len(),
                recent_events: self.last_trigger_events.clone(),
            })
        };

        StageTickReport {
            steps_run: clamped,
            total_steps: self.total_steps,
            sim_time_s: self.sim_time_s(),
            state_hash,
            physics_hash,
            camera: self.camera.clone(),
            anchors,
            skeletal_layers: self.last_skeletal.clone(),
            vfx_stats: self.fx.aggregate_vfx_stats(),
            fired_vfx,
            active_audio_voices: self.fx.active_voice_count(),
            audio_peak_db: self.fx.last_audio_peak_db(),
            fired_audio,
            character: self.last_character,
            anim_graph: self.last_anim_output.clone(),
            streaming: self.last_stream,
            landmarks,
            physics_impacts: self.physics_impacts,
        }
    }

    /// Computes a deterministic 64-bit state digest across entities, camera, sequences, VFX,
    /// physics, audio, and projected anchors — identical across native x86_64/arm64 and wasm32.
    pub fn state_hash(&mut self) -> u64 {
        self.stage.recompute_world_matrices();
        let anchors = self.anchors.project_all(&self.stage, &self.camera);
        let physics_hash = self.physics.as_ref().map(|p| p.world.state_hash());
        self.compute_state_hash(&anchors, physics_hash)
    }

    /// Returns stage entities in deterministic topological order.
    pub fn ordered_entities(&mut self) -> Vec<&StageEntity> {
        self.stage.recompute_world_matrices();
        self.stage
            .ordered_ids()
            .iter()
            .filter_map(|id| self.stage.entity(id))
            .collect()
    }

    fn step_once(
        &mut self,
        fired_audio: &mut Vec<DispatchedAudioCue>,
        fired_vfx: &mut Vec<DispatchedVfxBurst>,
    ) {
        let dt = self.fixed_dt;
        self.total_steps += 1;

        // 1. Evaluate active sequences (camera, transform curves, skeletal layers, discrete cues).
        let eval = self.sequences.advance(dt);
        let mut sequence_drove_camera = false;
        self.last_skeletal.clear();
        for (_seq_id, frame) in eval.frames {
            if let Some(cam) = frame.camera {
                self.camera.eye = cam.eye;
                self.camera.target = cam.target;
                self.camera.fov_y_deg = cam.fov;
                sequence_drove_camera = true;
            }
            for tr in frame.transforms {
                self.stage.set_local_transform(
                    &tr.target,
                    LocalTransform {
                        translation: tr.position,
                        rotation_deg: tr.euler_deg,
                        scale: tr.scale,
                    },
                );
            }
            self.last_skeletal.extend(frame.skeletal);
        }

        // 2. Step fixed-dt rigid-body physics and sync bound entities.
        if let Some(phys) = &mut self.physics {
            phys.world.step(dt);
            for (&body_idx, ent_id) in &self.physics_bindings {
                if let Some(body) = phys.bodies.get(body_idx)
                    && let Some(mat) = phys.instance_matrix(body_idx, &crate::math::IDENTITY_MAT4)
                {
                    let _ = body;
                    self.stage.set_world_matrix_override(ent_id, Some(mat));
                }
            }
            let mut pending_impacts: Vec<(Vec3, f32, bool)> = Vec::new();
            for (ent_id, &(body_id, visual_scale)) in &self.dynamic_entities {
                if let Some(iso) = phys.world.body_pose(body_id) {
                    let mat = scale_matrix_columns(iso.to_matrix(), visual_scale);
                    self.stage.set_world_matrix_override(ent_id, Some(mat));
                    let cur_y = iso.position.y;
                    if let Some((prev_y, prev_vy, mat_tag)) =
                        self.dynamic_kinematics.get_mut(ent_id)
                    {
                        let cur_vy = (cur_y - *prev_y) / dt;
                        let delta_vy = cur_vy - *prev_vy;
                        if *prev_vy < -1.8 && delta_vy > 1.4 {
                            let is_wood = mat_tag == "wood";
                            let pos = [
                                iso.position.x,
                                cur_y - visual_scale[1] * 0.4,
                                iso.position.z,
                            ];
                            pending_impacts.push((pos, (-*prev_vy).min(14.0), is_wood));
                        }
                        *prev_y = cur_y;
                        *prev_vy = cur_vy;
                    }
                }
            }
            for (pos, speed, is_wood) in pending_impacts {
                self.physics_impacts += 1;
                if self.world_audio_ready {
                    let cue_id = if is_wood {
                        "ow_prop_impact_wood"
                    } else {
                        "ow_prop_impact_stone"
                    };
                    let gain_db = (-14.0 + (speed / 12.0) * 10.0).clamp(-14.0, -2.0);
                    let pitch = ((self.physics_impacts % 5) as f32 - 2.0) * 0.6;
                    let cue = self
                        .fx
                        .trigger_audio_cue("sfx", cue_id, gain_db, pitch, Some(pos));
                    fired_audio.push(cue);
                    self.spawn_world_vfx_burst("ow_dust_puff", pos, (0.65 + speed * 0.08).min(1.6));
                }
            }
        }

        // 2b. Step playable character controller, animation graph & spring-arm collision camera.
        let input_tick: InputState = self.input.sample_tick();
        if let Some(arm) = &mut self.spring_arm {
            arm.apply_look_delta(input_tick.look_yaw_delta, input_tick.look_pitch_delta);
        }
        let cam_yaw = self.spring_arm.as_ref().map_or(0.0, |a| a.yaw_rad);
        let terrain_ref = self.terrain.as_ref();
        if let Some(player) = &mut self.player {
            let phys_world = self.physics.as_mut().map(|p| &mut p.world);
            let snap = player.step(dt, input_tick, cam_yaw, phys_world, |x, z| {
                terrain_ref.map_or(0.0, |t| t.height_at(x, z))
            });
            let tr = player.entity_transform();
            let ent_id = player.entity_id.clone();
            self.stage.set_local_transform(&ent_id, tr);
            let anim_out = self.anim_graph.step(dt, &snap);
            if !sequence_drove_camera && let Some(arm) = &mut self.spring_arm {
                let phys_ref = self.physics.as_ref().map(|p| &p.world);
                self.camera = arm.step(dt, snap.feet_position, phys_ref, |x, z| {
                    terrain_ref.map_or(0.0, |t| t.height_at(x, z))
                });
            }
            self.last_character = Some(snap);
            self.last_anim_output = Some(anim_out);

            // Stride-synced open-world footsteps, jump whoosh, and landing impact dust/audio.
            if self.world_audio_ready {
                if self.was_grounded && !snap.grounded && snap.velocity[1] > 1.5 {
                    let cue = self.fx.trigger_audio_cue(
                        "foley",
                        "ow_jump_whoosh",
                        -7.0,
                        0.0,
                        Some(snap.feet_position),
                    );
                    fired_audio.push(cue);
                    self.footstep_stride_m = 0.0;
                } else if !self.was_grounded && snap.grounded {
                    let cue = self.fx.trigger_audio_cue(
                        "foley",
                        "ow_land_thud",
                        -5.0,
                        0.0,
                        Some(snap.feet_position),
                    );
                    fired_audio.push(cue);
                    self.spawn_world_vfx_burst("ow_dust_puff", snap.feet_position, 0.9);
                    self.footstep_stride_m = 0.0;
                } else if snap.grounded && snap.horizontal_speed > 0.45 {
                    self.footstep_stride_m += snap.horizontal_speed * dt;
                    let stride_len = if snap.sprinting { 1.45 } else { 1.75 };
                    if self.footstep_stride_m >= stride_len {
                        self.footstep_stride_m -= stride_len;
                        let splat = self
                            .terrain
                            .as_ref()
                            .map(|t| t.splat_at(snap.feet_position[0], snap.feet_position[2]))
                            .unwrap_or([0.0, 1.0, 0.0, 0.0]);
                        let step_cue = world_audio::surface_footstep_cue(splat);
                        let pitch = if (self.total_steps & 1) == 0 {
                            -0.5
                        } else {
                            0.5
                        };
                        let cue = self.fx.trigger_audio_cue(
                            "foley",
                            step_cue,
                            if snap.sprinting { -7.0 } else { -10.5 },
                            pitch,
                            Some(snap.feet_position),
                        );
                        fired_audio.push(cue);
                    }
                }
            }
            self.was_grounded = snap.grounded;

            // Evaluate open-world trigger volumes around player feet.
            self.last_trigger_events.clear();
            let mut landmark_bursts: Vec<Vec3> = Vec::new();
            for trig in &mut self.triggers {
                let dx = snap.feet_position[0] - trig.center[0];
                let dy = snap.feet_position[1] - trig.center[1];
                let dz = snap.feet_position[2] - trig.center[2];
                let now_inside = (dx * dx + dy * dy + dz * dz) <= trig.radius * trig.radius;
                if now_inside != trig.inside {
                    trig.inside = now_inside;
                    let kind = if now_inside {
                        TriggerEventKind::Entered
                    } else {
                        TriggerEventKind::Exited
                    };
                    self.last_trigger_events.push(TriggerEvent {
                        id: trig.id.clone(),
                        label: trig.label.clone(),
                        kind,
                    });
                    if now_inside {
                        self.discovered_landmarks.insert(trig.id.clone());
                        let cue = self.fx.trigger_audio_cue(
                            "sfx",
                            "landmark_chime",
                            -4.0,
                            0.0,
                            Some(trig.center),
                        );
                        fired_audio.push(cue);
                        landmark_bursts.push(trig.center);
                    }
                }
            }
            for center in landmark_bursts {
                if self.world_audio_ready {
                    self.spawn_world_vfx_burst("ow_landmark_sparkle", center, 1.0);
                }
            }
        }

        // 2c. Update open-world streaming cells & floating-origin tracking around the active focus.
        if let (Some(streamer), Some(terrain)) = (&mut self.streamer, &self.terrain) {
            let local_focus = self
                .last_character
                .map(|c| c.feet_position)
                .unwrap_or(self.camera.eye);
            let world_focus = streamer.origin.local_to_world(local_focus);
            self.last_stream =
                Some(streamer.update(world_focus, terrain, &self.foliage_rules, self.world_seed));
        }

        // 3. Recompute world hierarchy before spawning VFX / spatial audio at world positions.
        self.stage.recompute_world_matrices();
        self.fx.sync_listener(&self.camera);

        // 4. Dispatch sequence-triggered VFX bursts and audio cues.
        for vfx_tr in eval.triggers.vfx {
            if let Ok(dispatched) = self.fx.trigger_vfx_burst(
                &vfx_tr.trigger.effect,
                &vfx_tr.target,
                vfx_tr.trigger.scale,
                &self.stage,
            ) {
                fired_vfx.push(dispatched);
            }
        }
        for aud_tr in eval.triggers.audio {
            let cue = self.fx.trigger_audio_cue(
                &aud_tr.bus,
                &aud_tr.trigger.cue,
                aud_tr.trigger.gain_db,
                aud_tr.trigger.pitch_semitones,
                None,
            );
            fired_audio.push(cue);
        }

        // 5. Tick VFX particle simulators & spatial audio voice mixer on the same fixed clock.
        self.fx.step(dt, &self.stage);
    }

    fn compute_state_hash(&self, anchors: &[ProjectedAnchor], physics_hash: Option<u64>) -> u64 {
        let mut h = StateHasher::new();
        h.write_u64(self.total_steps);
        h.write_vec3(self.camera.eye);
        h.write_vec3(self.camera.target);
        h.write_f32_quantized(self.camera.fov_y_deg);

        for id in self.stage.ordered_ids() {
            if let Some(ent) = self.stage.entity(id) {
                h.write_str(&ent.id);
                h.write_bool(ent.world_visible);
                h.write_mat4(&ent.world_matrix);
            }
        }

        for a in anchors {
            h.write_str(&a.id);
            h.write_bool(a.visible);
            h.write_f32_quantized(a.x);
            h.write_f32_quantized(a.y);
            h.write_f32_quantized(a.depth);
        }

        for (id, pb) in self.sequences.active() {
            h.write_str(id);
            h.write_f32_quantized(pb.time_ms);
            h.write_bool(pb.finished);
        }

        let particles = self.fx.collect_world_particles();
        h.write_u64(particles.len() as u64);
        for p in &particles {
            h.write_vec3(p.position);
            h.write_f32_quantized(p.size);
            h.write_bool(p.additive);
        }

        h.write_u64(self.fx.active_voice_count() as u64);
        h.write_u64(self.fx.total_audio_frames_mixed() as u64);
        if let Some(ph) = physics_hash {
            h.write_bool(true);
            h.write_u64(ph);
        } else {
            h.write_bool(false);
        }
        if let Some(ch) = &self.last_character {
            h.write_bool(true);
            h.write_vec3(ch.position);
            h.write_vec3(ch.velocity);
            h.write_f32_quantized(ch.facing_yaw_rad);
            h.write_bool(ch.grounded);
        }
        h.finish()
    }
}

fn scale_matrix_columns(mut m: crate::math::Mat4, s: Vec3) -> crate::math::Mat4 {
    for r in 0..3 {
        m[r] *= s[0];
        m[4 + r] *= s[1];
        m[8 + r] *= s[2];
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use ganbate_core::json;
    use ganbate_seq::{
        AudioTrigger, CameraSection, CurveSpec, SkeletalSection, Track, TransformSection,
        VfxTrigger,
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
            fn on_command(
                &mut self,
                _rt: &mut StageRuntime,
                cmd: &GameCommand,
            ) -> Result<(), String> {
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

        let terrain =
            TerrainField::generate_coastal_island(65, 65, 4.0, 2026).expect("coastal island");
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
    }
}
