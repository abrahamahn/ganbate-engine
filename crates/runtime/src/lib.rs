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
pub mod fx;
pub mod math;
pub mod playback;
pub mod snapshot;
pub mod stage;

use std::collections::BTreeMap;

use ganbate_audio::SoundBank;
use ganbate_core::json::Value;
use ganbate_physics::scene::{MAX_STEPS_PER_CALL, ScenePhysics};
use ganbate_seq::{EvaluatedSkeletalLayer, Sequence};
use ganbate_vfx::{VfxAsset, VfxStats};

use crate::anchor::{AnchorRegistry, ProjectedAnchor};
use crate::fx::{DispatchedAudioCue, DispatchedVfxBurst, FxRuntime, WorldParticle};
use crate::math::{CameraFrame, StateHasher, Vec3};
use crate::playback::SequencePlayer;
use crate::stage::{LocalTransform, PrefabLibrary, StageEntity, StageWorld};

/// Default fixed simulation step (`160 Hz` = `6.25 ms`), matching Ganbate's deterministic physics.
pub const DEFAULT_FIXED_DT: f32 = 1.0 / 160.0;

/// Maximum fixed sub-steps executed in a single [`StageRuntime::advance`] call.
pub const MAX_SUBSTEPS_PER_ADVANCE: u32 = MAX_STEPS_PER_CALL;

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
        }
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
        self.stage.despawn_subtree(root_id)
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
        self.last_skeletal.clear();
        for (_seq_id, frame) in eval.frames {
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
        h.finish()
    }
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
}
