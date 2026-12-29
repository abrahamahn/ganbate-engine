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
pub mod navigation;
pub mod parity;
pub mod playback;
pub mod snapshot;
pub mod stage;
pub mod streaming;
pub mod terrain;
pub mod ui;
pub mod world_ai;
pub mod world_audio;
pub mod world_env;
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
use crate::camera::{CameraFlight, CameraFlightStop, CameraMode, SpringArmCamera};
use crate::character::{CharacterSnapshot, LocomotionConfig, PlayerController};
use crate::foliage::FoliageRule;
use crate::fx::{DispatchedAudioCue, DispatchedVfxBurst, FxRuntime, WorldParticle};
use crate::input::{Action, InputAccumulator, InputState};
use crate::math::{CameraFrame, StateHasher, Vec3};
use crate::playback::SequencePlayer;
use crate::stage::{LocalTransform, PrefabLibrary, StageEntity, StageWorld};
use crate::streaming::{
    CellCoord, CellTier, ChunkResidencyDiff, StreamTelemetry, StreamingChunkLoader,
    StreamingConfig, WorldChunkManifest, WorldPartitionStreamer,
};
use crate::terrain::TerrainField;
use crate::world_ai::WorldAiSystem;
use crate::world_env::WorldEnvironment;
use crate::world_props::{
    DynamicPropShape, TriggerEvent, TriggerEventKind, TriggerVolume, make_primitive_component,
    populate_island_landmarks,
};

/// Default fixed simulation step (`160 Hz` = `6.25 ms`), matching Ganbate's deterministic physics.
pub const DEFAULT_FIXED_DT: f32 = 1.0 / 160.0;

/// Maximum fixed sub-steps executed in a single [`StageRuntime::advance`] call.
pub const MAX_SUBSTEPS_PER_ADVANCE: u32 = MAX_STEPS_PER_CALL;

/// Compass bearing & distance to the nearest undiscovered landmark.
#[derive(Clone, Debug, PartialEq)]
pub struct LandmarkCompass {
    pub id: String,
    pub label: String,
    pub distance_m: f32,
    pub bearing_deg: f32,
}

/// Open-world landmark discovery state reported per tick when trigger volumes are active.
#[derive(Clone, Debug, PartialEq)]
pub struct LandmarkStatus {
    pub active_id: Option<String>,
    pub active_label: Option<String>,
    pub discovered: Vec<String>,
    pub total: usize,
    pub recent_events: Vec<TriggerEvent>,
    pub nearest_undiscovered: Option<LandmarkCompass>,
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
    pub env: Option<WorldEnvironment>,
    pub camera_mode: Option<CameraMode>,
}

/// Per-prop vertical kinematics & fluid-immersion state for impact/splash audio and buoyancy.
struct DynamicPropState {
    prev_y: f32,
    prev_vy: f32,
    material: String,
    submerged: bool,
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
    chunk_loader: Option<StreamingChunkLoader>,
    world_seed: u64,
    last_stream: Option<StreamTelemetry>,
    /// Live dynamic physics entities bound directly to `StageWorld` entities (`entity_id -> (BodyId, visual_scale)`).
    dynamic_entities: BTreeMap<String, (BodyId, Vec3)>,
    /// Previous vertical kinematics & immersion state per dynamic prop for impact/splash audio & buoyancy.
    dynamic_kinematics: BTreeMap<String, DynamicPropState>,
    triggers: Vec<TriggerVolume>,
    last_trigger_events: Vec<TriggerEvent>,
    discovered_landmarks: BTreeSet<String>,
    footstep_stride_m: f32,
    was_grounded: bool,
    physics_impacts: u64,
    world_audio_ready: bool,
    world_vfx_seq: u64,
    env: WorldEnvironment,
    ai: WorldAiSystem,
    active_guide_markers: usize,
    camera_flight: Option<CameraFlight>,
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
            chunk_loader: None,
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
            env: WorldEnvironment::default(),
            ai: WorldAiSystem::new(),
            active_guide_markers: 0,
            camera_flight: None,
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
        let ai_count = self.ai.populate_coastal_island(&mut self.stage, terrain);
        if let Some(pier) = self.stage.entity("harbor_pier_deck")
            && let Some(phys) = self.physics.as_mut()
        {
            let p = pier.world_position();
            if let Ok(body) = phys.world.create_body(&BodyDesc {
                kind: BodyKind::Static,
                position: PhysVec3::new(p[0], p[1], p[2]),
                ..BodyDesc::default()
            }) {
                let mut cdesc = ColliderDesc::new(Shape::Box {
                    half_extents: PhysVec3::new(2.1, 0.14, 9.0),
                });
                cdesc.friction = 0.8;
                let _ = phys.world.add_collider(body, &cdesc);
            }
        }
        self.triggers = triggers;
        self.discovered_landmarks.clear();
        self.ensure_world_audio();
        Ok(count + ai_count)
    }

    /// Populates autonomous terrain-following patrol NPC walkers on the attached island terrain.
    pub fn populate_island_npcs(&mut self) -> Result<usize, String> {
        let Some(terrain) = self.terrain.as_ref() else {
            return Err("no open-world terrain attached".into());
        };
        let count = self.ai.populate_island_walkers(&mut self.stage, terrain);
        self.stage.recompute_world_matrices();
        Ok(count)
    }

    /// Evaluates current terrain-grounded poses for all autonomous NPC patrol walkers.
    pub fn npc_walker_poses(&self) -> Vec<crate::world_ai::NpcWalkerPose> {
        self.ai
            .walker_poses(self.sim_time_s(), self.terrain.as_ref())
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
        self.dynamic_kinematics.insert(
            id.clone(),
            DynamicPropState {
                prev_y: position[1],
                prev_vy: 0.0,
                material: material.to_string(),
                submerged: false,
            },
        );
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

    /// Switches the active open-world camera mode (`ThirdPerson`, `FirstPerson`, `AerialOverlook`).
    pub fn set_camera_mode(&mut self, mode: CameraMode) -> CameraMode {
        let arm = self.spring_arm.get_or_insert_with(SpringArmCamera::default);
        arm.set_mode(mode);
        if let Some(ch) = self.last_character {
            let phys_ref = self.physics.as_ref().map(|p| &p.world);
            let terrain_ref = self.terrain.as_ref();
            self.camera = arm.step(self.fixed_dt, ch.feet_position, phys_ref, |x, z| {
                terrain_ref.map_or(0.0, |t| t.height_at(x, z))
            });
        }
        mode
    }

    pub fn camera_mode(&self) -> Option<CameraMode> {
        self.spring_arm.as_ref().map(|a| a.mode)
    }

    /// Fast-travels the playable character to a registered landmark trigger (`id` or `"next"` to
    /// jump to the nearest undiscovered landmark / cycle), returning the new feet position.
    pub fn warp_to_landmark(&mut self, landmark_id: &str) -> Result<Vec3, String> {
        let target = if landmark_id == "next" {
            let origin = self
                .last_character
                .map(|c| c.feet_position)
                .unwrap_or([0.0, 0.0, 0.0]);
            self.triggers
                .iter()
                .filter(|t| !self.discovered_landmarks.contains(&t.id))
                .min_by(|a, b| {
                    let da = (a.center[0] - origin[0]).hypot(a.center[2] - origin[2]);
                    let db = (b.center[0] - origin[0]).hypot(b.center[2] - origin[2]);
                    da.total_cmp(&db)
                })
                .or_else(|| self.triggers.first())
                .cloned()
        } else {
            self.triggers.iter().find(|t| t.id == landmark_id).cloned()
        }
        .ok_or_else(|| format!("unknown landmark '{landmark_id}'"))?;

        let terrain_h = |x: f32, z: f32| self.terrain.as_ref().map_or(0.0, |t| t.height_at(x, z));
        let sea_y = self.terrain.as_ref().map_or(0.0, |t| t.sea_level_y);
        let (mut feet, yaw) = match target.id.as_str() {
            "harbor_pier" => {
                let deck = self
                    .stage
                    .entity("harbor_pier_deck")
                    .map(|e| e.world_position())
                    .unwrap_or([12.0, sea_y + 0.92, 34.0]);
                // Stand on the outer half of the timber pier deck facing south (+Z) over the open lagoon.
                (
                    [deck[0], deck[1] + 0.2, deck[2] + 3.0],
                    std::f32::consts::PI,
                )
            }
            "shrine_gate" => ([0.0, terrain_h(0.0, -9.2), -9.2], 0.0),
            "overlook_monolith" => ([-15.8, terrain_h(-15.8, -21.2), -21.2], -0.45),
            "courtyard_waystone" => ([0.0, terrain_h(0.0, -4.6), -4.6], 0.18),
            _ => (
                [
                    target.center[0],
                    terrain_h(target.center[0], target.center[2] + 1.5).max(target.center[1]),
                    target.center[2] + 1.5,
                ],
                0.0,
            ),
        };
        // Never warp beneath the live terrain surface.
        feet[1] = feet[1].max(terrain_h(feet[0], feet[2]) + 0.08);
        let Some(player) = self.player.as_mut() else {
            return Err("no player spawned".into());
        };
        let center_y = feet[1] + player.body.settings.half_height + player.body.settings.radius;
        player.body.position = PhysVec3::new(feet[0], center_y, feet[2]);
        player.body.grounded = true;
        player.velocity = [0.0; 3];
        player.facing_yaw_rad = yaw;
        let tr = player.entity_transform();
        let ent_id = player.entity_id.clone();
        let snap = player.snapshot();
        self.stage.set_local_transform(&ent_id, tr);
        self.last_character = Some(snap);
        if let Some(arm) = self.spring_arm.as_mut() {
            arm.yaw_rad = yaw;
            let phys_ref = self.physics.as_ref().map(|p| &p.world);
            let terrain_ref = self.terrain.as_ref();
            self.camera = arm.step(self.fixed_dt, snap.feet_position, phys_ref, |x, z| {
                terrain_ref.map_or(0.0, |t| t.height_at(x, z))
            });
        }
        if let (Some(streamer), Some(terrain)) = (&mut self.streamer, &self.terrain) {
            let world_focus = streamer.origin.local_to_world(snap.feet_position);
            self.last_stream =
                Some(streamer.update(world_focus, terrain, &self.foliage_rules, self.world_seed));
        }
        self.ensure_world_audio();
        self.fx
            .trigger_audio_cue("foley", "ow_jump_whoosh", -6.0, 2.0, Some(feet));
        self.spawn_world_vfx_burst(
            "ow_landmark_sparkle",
            [feet[0], feet[1] + 0.6, feet[2]],
            0.85,
        );
        self.stage.recompute_world_matrices();
        Ok(feet)
    }

    /// Computes a slope- and water-aware A* path over [`TerrainField`] from the player to a
    /// landmark (`id` or `"next"` for nearest undiscovered) and populates luminous guide beacons
    /// along the route in [`StageWorld`].
    pub fn guide_to_landmark(&mut self, landmark_id: &str) -> Result<navigation::NavPath, String> {
        let Some(terrain) = self.terrain.as_ref() else {
            return Err("no open-world terrain attached".into());
        };
        let origin = self.last_character.map(|c| c.feet_position).unwrap_or([
            0.0,
            terrain.height_at(0.0, 0.0),
            0.0,
        ]);
        let target = if landmark_id == "next" {
            self.triggers
                .iter()
                .filter(|t| !self.discovered_landmarks.contains(&t.id))
                .min_by(|a, b| {
                    let da = (a.center[0] - origin[0]).hypot(a.center[2] - origin[2]);
                    let db = (b.center[0] - origin[0]).hypot(b.center[2] - origin[2]);
                    da.total_cmp(&db)
                })
                .or_else(|| self.triggers.first())
                .cloned()
        } else {
            self.triggers.iter().find(|t| t.id == landmark_id).cloned()
        }
        .ok_or_else(|| format!("unknown landmark '{landmark_id}'"))?;

        let path = navigation::find_terrain_path(
            terrain,
            origin,
            target.center,
            navigation::NavConfig::default(),
        )?;
        let markers = navigation::sample_trail_markers(terrain, &path, 14);
        for i in 0..self.active_guide_markers {
            self.despawn(&format!("nav_guide_{i}"));
        }
        for (i, pos) in markers.iter().enumerate() {
            self.stage.upsert_entity(
                format!("nav_guide_{i}"),
                "Nav Guide Beacon",
                None,
                LocalTransform {
                    translation: *pos,
                    rotation_deg: [0.0; 3],
                    scale: [0.22, 0.22, 0.22],
                },
                make_primitive_component("sphere", [0.35, 0.94, 1.0, 1.0], "emissive"),
            );
        }
        self.active_guide_markers = markers.len();
        self.ensure_world_audio();
        self.fx
            .trigger_audio_cue("sfx", "landmark_chime", -7.0, 4.0, Some(origin));
        self.stage.recompute_world_matrices();
        Ok(path)
    }

    /// Starts a timed smooth Catmull-Rom camera flight across explicit keyframe stops.
    pub fn start_camera_flight(&mut self, stops: Vec<CameraFlightStop>, duration_s: f32) {
        if stops.len() >= 2 {
            self.camera_flight = Some(CameraFlight::new(stops, duration_s));
        }
    }

    /// Launches a smooth cinematic aerial flyover across all registered island landmarks and
    /// returns gracefully to the current camera pose. Any movement/look input cancels it cleanly.
    pub fn start_landmark_camera_tour(&mut self, duration_s: f32) -> Result<usize, String> {
        if self.triggers.is_empty() {
            return Err("no landmarks registered for camera tour".into());
        }
        let start_stop = CameraFlightStop {
            eye: self.camera.eye,
            target: self.camera.target,
            fov_y_deg: self.camera.fov_y_deg,
        };
        let mut stops = Vec::with_capacity(self.triggers.len() + 2);
        stops.push(start_stop);
        for (idx, trig) in self.triggers.iter().enumerate() {
            let angle = (idx as f32) * 1.45 + 0.55;
            let (sa, ca) = angle.sin_cos();
            let radius = 15.0;
            let eye_x = trig.center[0] + ca * radius;
            let eye_z = trig.center[2] + sa * radius;
            let ground_h = self
                .terrain
                .as_ref()
                .map_or(0.0, |t| t.height_at(eye_x, eye_z));
            let eye_y = trig.center[1].max(ground_h) + 9.5;
            stops.push(CameraFlightStop {
                eye: [eye_x, eye_y, eye_z],
                target: [trig.center[0], trig.center[1] + 1.4, trig.center[2]],
                fov_y_deg: 48.0,
            });
        }
        stops.push(start_stop);
        let count = stops.len();
        self.camera_flight = Some(CameraFlight::new(stops, duration_s.clamp(1.5, 60.0)));
        Ok(count)
    }

    /// Cancels any active cinematic camera flight immediately.
    pub fn cancel_camera_flight(&mut self) {
        self.camera_flight = None;
    }

    /// Whether a cinematic camera flight is currently driving the active camera.
    pub fn is_camera_flight_active(&self) -> bool {
        self.camera_flight
            .as_ref()
            .is_some_and(|f| !f.is_finished())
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
        self.env.configured = true;
        self.ensure_world_audio();
        Ok(tel)
    }

    pub fn environment(&self) -> &WorldEnvironment {
        &self.env
    }

    /// Attaches a cooked multi-cell `.gbew` [`WorldChunkManifest`] and reconciles initial residency.
    pub fn attach_chunk_manifest(
        &mut self,
        manifest: WorldChunkManifest,
        max_resident_bytes: usize,
    ) -> ChunkResidencyDiff {
        let mut loader = StreamingChunkLoader::new(manifest, max_resident_bytes);
        let focus = self.current_focus_world();
        let diff = loader.reconcile(focus);
        self.chunk_loader = Some(loader);
        diff
    }

    /// Parses and attaches a JSON `ganbate.world-manifest/1` chunk manifest.
    pub fn attach_chunk_manifest_json(
        &mut self,
        bytes: &[u8],
        max_resident_bytes: usize,
    ) -> Result<ChunkResidencyDiff, String> {
        let manifest = WorldChunkManifest::from_json_bytes(bytes)?;
        Ok(self.attach_chunk_manifest(manifest, max_resident_bytes))
    }

    /// Reconciles the attached [`StreamingChunkLoader`] around the current player/camera focus.
    pub fn reconcile_chunk_loader(&mut self) -> Option<ChunkResidencyDiff> {
        let focus = self.current_focus_world();
        self.chunk_loader.as_mut().map(|l| l.reconcile(focus))
    }

    /// Records a cooked chunk as resident in the attached [`StreamingChunkLoader`].
    pub fn mark_chunk_loaded(
        &mut self,
        cx: i32,
        cz: i32,
        tier: CellTier,
        byte_len: usize,
        payload_hash: u64,
    ) -> bool {
        self.chunk_loader
            .as_mut()
            .is_some_and(|l| l.mark_loaded(CellCoord { cx, cz }, tier, byte_len, payload_hash))
    }

    pub fn chunk_loader(&self) -> Option<&StreamingChunkLoader> {
        self.chunk_loader.as_ref()
    }

    fn current_focus_world(&self) -> [f64; 3] {
        let local_focus = self
            .last_character
            .map(|c| c.feet_position)
            .unwrap_or(self.camera.eye);
        if let Some(streamer) = &self.streamer {
            streamer.origin.local_to_world(local_focus)
        } else {
            [
                f64::from(local_focus[0]),
                f64::from(local_focus[1]),
                f64::from(local_focus[2]),
            ]
        }
    }

    /// Configures deterministic time-of-day, day-cycle speed (hours/sec), weather preset, and
    /// drifting petal density on the stage runtime.
    pub fn set_environment(
        &mut self,
        hours: f32,
        day_cycle_speed: f32,
        weather: &str,
        petals: f32,
    ) -> Result<(), String> {
        self.env.configure(hours, day_cycle_speed, weather, petals)
    }

    /// Serializes open-world sculpted terrain deltas, player pose, discovered landmarks, and
    /// atmosphere into compact UTF-8 JSON.
    pub fn export_world_state_json(&self) -> Result<String, String> {
        let player_feet = self
            .last_character
            .map(|c| c.feet_position)
            .or_else(|| self.player.as_ref().map(|p| p.snapshot().feet_position));
        let player_yaw = self.player.as_ref().map(|p| p.facing_yaw_rad);
        world_env::encode_world_state_json(
            &self.env,
            self.terrain.as_ref(),
            self.world_seed,
            player_feet,
            player_yaw,
            &self.discovered_landmarks,
            self.physics_impacts,
        )
    }

    /// Restores open-world sculpted terrain deltas, player pose, discovered landmarks, and
    /// atmosphere from a JSON snapshot previously produced by [`Self::export_world_state_json`].
    pub fn import_world_state_json(&mut self, raw: &[u8]) -> Result<usize, String> {
        let decoded = world_env::parse_world_state_json(raw)?;
        if let Some((hours, speed, weather, petals)) = decoded.env {
            self.env.configure(hours, speed, &weather, petals)?;
        }
        let mut applied_deltas = 0usize;
        if let Some(terrain) = self.terrain.as_mut() {
            let base = TerrainField::generate_coastal_island(
                terrain.columns,
                terrain.rows,
                terrain.cell_size_m,
                self.world_seed,
            )?;
            terrain.heights.copy_from_slice(&base.heights);
            for &(idx, h) in &decoded.terrain_deltas {
                if let Some(slot) = terrain.heights.get_mut(idx) {
                    *slot = h;
                    applied_deltas += 1;
                }
            }
            terrain.recompute_splatmaps();
            terrain.revision = terrain.revision.saturating_add(1);
            if let Some(phys) = self.physics.as_mut() {
                if let Some(old) = self.terrain_body.take() {
                    phys.world.destroy_body(old);
                }
                self.terrain_body = Some(terrain.attach_to_physics(&mut phys.world)?);
            }
            if let Some(streamer) = self.streamer.as_mut() {
                streamer.invalidate_all_cells();
                let focus = decoded
                    .player_feet
                    .or_else(|| self.last_character.map(|c| c.feet_position))
                    .unwrap_or([0.0, 0.0, 0.0]);
                let world_focus = streamer.origin.local_to_world(focus);
                self.last_stream = Some(streamer.update(
                    world_focus,
                    terrain,
                    &self.foliage_rules,
                    self.world_seed,
                ));
            }
        }
        if let (Some(player), Some(feet)) = (self.player.as_mut(), decoded.player_feet) {
            let center_y = feet[1] + player.body.settings.half_height + player.body.settings.radius;
            player.body.position = PhysVec3::new(feet[0], center_y, feet[2]);
            player.velocity = [0.0; 3];
            if let Some(yaw) = decoded.player_yaw {
                player.facing_yaw_rad = yaw;
            }
            self.last_character = Some(player.snapshot());
        }
        self.discovered_landmarks.clear();
        for id in decoded.discovered_landmarks {
            self.discovered_landmarks.insert(id);
        }
        Ok(applied_deltas)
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
            let origin = self
                .last_character
                .map(|c| c.feet_position)
                .unwrap_or(self.camera.eye);
            let nearest_undiscovered = self
                .triggers
                .iter()
                .filter(|t| !self.discovered_landmarks.contains(&t.id))
                .map(|t| {
                    let dx = t.center[0] - origin[0];
                    let dz = t.center[2] - origin[2];
                    let dist = (dx * dx + dz * dz).sqrt();
                    let bearing = dx.atan2(-dz).to_degrees().rem_euclid(360.0);
                    (
                        dist,
                        LandmarkCompass {
                            id: t.id.clone(),
                            label: t.label.clone(),
                            distance_m: dist,
                            bearing_deg: bearing,
                        },
                    )
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, c)| c);
            Some(LandmarkStatus {
                active_id: active.map(|t| t.id.clone()),
                active_label: active.map(|t| t.label.clone()),
                discovered: self.discovered_landmarks.iter().cloned().collect(),
                total: self.triggers.len(),
                recent_events: self.last_trigger_events.clone(),
                nearest_undiscovered,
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
            env: if self.env.configured {
                Some(self.env.clone())
            } else {
                None
            },
            camera_mode: self.spring_arm.as_ref().map(|a| a.mode),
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
        self.env.step(dt);
        self.ai
            .step(self.sim_time_s(), &mut self.stage, self.terrain.as_ref());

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

        // 2. Apply deterministic open-world fluid buoyancy/drag, step 160 Hz rigid-body physics,
        //    and sync bound entities + impact/splash audio & VFX.
        let sim_t = self.sim_time_s();
        let sea_level = self.terrain.as_ref().map(|t| t.sea_level_y);
        if let Some(phys) = &mut self.physics {
            let mut pending_splashes: Vec<(Vec3, f32)> = Vec::new();
            if let Some(sea_y) = sea_level {
                for (ent_id, &(body_id, visual_scale)) in &self.dynamic_entities {
                    let Some(iso) = phys.world.body_pose(body_id) else {
                        continue;
                    };
                    let Some(mass) = phys.world.mass(body_id) else {
                        continue;
                    };
                    let wave_amp = self.env.wave_amplitude();
                    let wave_y = sea_y
                        + wave_amp
                            * (sim_t * 2.1 + iso.position.x * 0.35 + iso.position.z * 0.25).sin();
                    let half_h = (visual_scale[1] * 0.5).max(0.15);
                    let sub =
                        ((wave_y - (iso.position.y - half_h)) / (2.0 * half_h)).clamp(0.0, 1.0);
                    if let Some(st) = self.dynamic_kinematics.get_mut(ent_id) {
                        if sub > 0.0 {
                            let buoyancy_ratio = if st.material == "wood" { 1.65 } else { 0.42 };
                            let f_buoy = mass * 9.81 * buoyancy_ratio * sub;
                            phys.world
                                .apply_force(body_id, PhysVec3::new(0.0, f_buoy, 0.0));
                            if let Some(v) = phys.world.linear_velocity(body_id) {
                                let damp = (1.0 - 2.6 * sub * dt).max(0.85);
                                phys.world.set_linear_velocity(
                                    body_id,
                                    PhysVec3::new(v.x * damp, v.y * damp, v.z * damp),
                                );
                                if !st.submerged && sub > 0.05 && v.y < -0.5 {
                                    st.submerged = true;
                                    pending_splashes.push((
                                        [iso.position.x, wave_y + 0.05, iso.position.z],
                                        (-v.y).min(12.0),
                                    ));
                                }
                            }
                            if let Some(w) = phys.world.angular_velocity(body_id) {
                                let adamp = (1.0 - 3.2 * sub * dt).max(0.85);
                                phys.world.set_angular_velocity(
                                    body_id,
                                    PhysVec3::new(w.x * adamp, w.y * adamp, w.z * adamp),
                                );
                            }
                        } else {
                            st.submerged = false;
                        }
                    }
                }
            }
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
                    if let Some(st) = self.dynamic_kinematics.get_mut(ent_id) {
                        let cur_vy = (cur_y - st.prev_y) / dt;
                        let delta_vy = cur_vy - st.prev_vy;
                        if st.prev_vy < -1.8 && delta_vy > 1.4 {
                            let is_wood = st.material == "wood";
                            let pos = [
                                iso.position.x,
                                cur_y - visual_scale[1] * 0.4,
                                iso.position.z,
                            ];
                            pending_impacts.push((pos, (-st.prev_vy).min(14.0), is_wood));
                        }
                        st.prev_y = cur_y;
                        st.prev_vy = cur_vy;
                    }
                }
            }
            for (pos, speed) in pending_splashes {
                self.physics_impacts += 1;
                if self.world_audio_ready {
                    let gain_db = (-12.0 + (speed / 10.0) * 9.0).clamp(-12.0, -2.0);
                    let cue = self.fx.trigger_audio_cue(
                        "sfx",
                        "ow_water_splash",
                        gain_db,
                        0.0,
                        Some(pos),
                    );
                    fired_audio.push(cue);
                    self.spawn_world_vfx_burst(
                        "ow_water_spray",
                        pos,
                        (0.75 + speed * 0.09).min(1.65),
                    );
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
        if self.camera_flight.is_some()
            && (input_tick.move_x.abs() > 0.05
                || input_tick.move_z.abs() > 0.05
                || input_tick.look_yaw_delta.abs() > 0.005
                || input_tick.look_pitch_delta.abs() > 0.005
                || input_tick.jump_just_pressed)
        {
            self.camera_flight = None;
        }
        let mut flight_drove_camera = false;
        if let Some(flight) = &mut self.camera_flight {
            if let Some(cam) = flight.step(dt, self.camera.aspect) {
                self.camera = cam;
                flight_drove_camera = true;
            }
            if flight.is_finished() {
                self.camera_flight = None;
            }
        }
        if let Some(arm) = &mut self.spring_arm {
            arm.apply_look_delta(input_tick.look_yaw_delta, input_tick.look_pitch_delta);
        }
        let cam_yaw = self.spring_arm.as_ref().map_or(0.0, |a| a.yaw_rad);
        let terrain_ref = self.terrain.as_ref();
        let wind_accel = self.env.wind_acceleration(sim_t);
        if let Some(player) = &mut self.player {
            let phys_world = self.physics.as_mut().map(|p| &mut p.world);
            let snap = player.step(dt, input_tick, cam_yaw, phys_world, |x, z| {
                terrain_ref.map_or(0.0, |t| t.height_at(x, z))
            });
            let tr = player.entity_transform();
            let ent_id = player.entity_id.clone();
            self.stage.set_local_transform(&ent_id, tr);
            let anim_out = self.anim_graph.step_with_wind(dt, &snap, wind_accel);
            if !sequence_drove_camera
                && !flight_drove_camera
                && let Some(arm) = &mut self.spring_arm
            {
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
        let focus_world = self.current_focus_world();
        if let (Some(streamer), Some(terrain)) = (&mut self.streamer, &self.terrain) {
            self.last_stream =
                Some(streamer.update(focus_world, terrain, &self.foliage_rules, self.world_seed));
        }
        if let Some(loader) = &mut self.chunk_loader {
            let _ = loader.reconcile(focus_world);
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
        if let Some(loader) = &self.chunk_loader {
            h.write_bool(true);
            h.write_u64(loader.state_hash());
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
mod tests;
