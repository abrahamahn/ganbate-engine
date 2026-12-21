//! Live deterministic VFX (`ganbate-vfx`) and Spatial Audio (`ganbate-audio`) subsystem ticked
//! on the shared `StageRuntime` clock.

use std::collections::{BTreeMap, VecDeque};

use ganbate_audio::mixer::synthesize_fallback_take;
use ganbate_audio::{
    AudioBuffer, DistanceModel, Listener3D, SoundBank, SpatialEmitter3D, VoiceHandle, VoicePool,
    VoiceTriggerSpec,
};
use ganbate_core::Vec3 as CoreVec3;
use ganbate_vfx::{Particle, VfxAsset, VfxSimulator, VfxStats};

use crate::math::{CameraFrame, Vec3, add3, normalize3, sub3};
use crate::stage::StageWorld;

/// One active VFX emitter instance bound either to a stage entity or a fixed world origin.
#[derive(Clone, Debug)]
pub struct ActiveVfxInstance {
    pub id: String,
    pub asset_id: String,
    pub target_entity: Option<String>,
    pub world_origin: Vec3,
    pub scale: f32,
    pub sim: VfxSimulator,
}

/// Flattened world-space particle emitted for renderer consumption or deterministic hashing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldParticle {
    pub position: Vec3,
    pub size: f32,
    pub rotation_deg: f32,
    pub rgba: [f32; 4],
    pub additive: bool,
}

/// Summary of an audio cue dispatched during the current tick.
#[derive(Clone, Debug, PartialEq)]
pub struct DispatchedAudioCue {
    pub bus: String,
    pub cue: String,
    pub gain_db: f32,
    pub pitch_semitones: f32,
    pub voice_handle: Option<u64>,
}

/// Summary of a VFX burst triggered during the current tick.
#[derive(Clone, Debug, PartialEq)]
pub struct DispatchedVfxBurst {
    pub instance_id: String,
    pub effect: String,
    pub target: String,
}

/// Unified deterministic VFX + Spatial Audio manager.
pub struct FxRuntime {
    vfx_assets: BTreeMap<String, VfxAsset>,
    vfx_instances: BTreeMap<String, ActiveVfxInstance>,
    audio_clips: BTreeMap<String, AudioBuffer>,
    voice_pool: VoicePool,
    sample_rate: u32,
    pending_pcm: VecDeque<[f32; 2]>,
    last_audio_peak_db: f32,
    last_audio_frames_mixed: usize,
    next_burst_seq: u64,
}

impl Default for FxRuntime {
    fn default() -> Self {
        Self::new(SoundBank::starter("runtime_default", "Runtime Default"), 32)
    }
}

impl FxRuntime {
    pub fn new(bank: SoundBank, max_voices: usize) -> Self {
        let sample_rate = bank.sample_rate.max(8_000);
        let voice_pool = VoicePool::from_soundbank(&bank, max_voices.max(4));
        Self {
            vfx_assets: BTreeMap::new(),
            vfx_instances: BTreeMap::new(),
            audio_clips: BTreeMap::new(),
            voice_pool,
            sample_rate,
            pending_pcm: VecDeque::new(),
            last_audio_peak_db: -120.0,
            last_audio_frames_mixed: 0,
            next_burst_seq: 1,
        }
    }

    pub fn register_vfx_asset(&mut self, asset: VfxAsset) -> Result<(), String> {
        asset.validate()?;
        self.vfx_assets.insert(asset.id.clone(), asset);
        Ok(())
    }

    pub fn register_audio_clip(&mut self, cue_id: impl Into<String>, clip: AudioBuffer) {
        self.audio_clips.insert(cue_id.into(), clip);
    }

    /// Parses a declarative `SynthRecipe` JSON document, synthesizes deterministic stereo PCM
    /// in pure Rust via `ganbate-audio`, and registers it as a playable clip under `cue_id`.
    pub fn register_synth_recipe_json(
        &mut self,
        cue_id: impl Into<String>,
        recipe_json: &[u8],
    ) -> Result<usize, String> {
        let recipe = ganbate_audio::SynthRecipe::from_json_bytes(recipe_json)?;
        let clip = ganbate_audio::synthesize_recipe(&recipe, self.sample_rate, 1.0);
        let frames = clip.frames.len();
        self.audio_clips.insert(cue_id.into(), clip);
        Ok(frames)
    }

    pub fn spawn_vfx(
        &mut self,
        instance_id: impl Into<String>,
        asset_id: &str,
        target_entity: Option<String>,
        world_origin: Vec3,
        scale: f32,
    ) -> Result<(), String> {
        let asset = self
            .vfx_assets
            .get(asset_id)
            .ok_or_else(|| format!("unknown VFX asset '{asset_id}'"))?
            .clone();
        let id = instance_id.into();
        let sim = VfxSimulator::new(asset);
        self.vfx_instances.insert(
            id.clone(),
            ActiveVfxInstance {
                id,
                asset_id: asset_id.to_string(),
                target_entity,
                world_origin,
                scale: if scale.is_finite() && scale > 0.0 {
                    scale
                } else {
                    1.0
                },
                sim,
            },
        );
        Ok(())
    }

    /// Spawns a one-shot or sequence-triggered VFX burst attached to `target`.
    pub fn trigger_vfx_burst(
        &mut self,
        effect: &str,
        target: &str,
        scale: f32,
        stage: &StageWorld,
    ) -> Result<DispatchedVfxBurst, String> {
        let origin = stage
            .entity(target)
            .map(|e| e.world_position())
            .unwrap_or([0.0, 0.0, 0.0]);
        let instance_id = format!("burst_{}_{}", effect, self.next_burst_seq);
        self.next_burst_seq += 1;
        let target_entity = stage.entity(target).map(|_| target.to_string());
        self.spawn_vfx(instance_id.clone(), effect, target_entity, origin, scale)?;
        Ok(DispatchedVfxBurst {
            instance_id,
            effect: effect.to_string(),
            target: target.to_string(),
        })
    }

    pub fn stop_vfx(&mut self, instance_id: &str) -> bool {
        self.vfx_instances.remove(instance_id).is_some()
    }

    /// Triggers a spatial or non-spatial audio cue through `ganbate-audio`'s [`VoicePool`].
    pub fn trigger_audio_cue(
        &mut self,
        bus: &str,
        cue: &str,
        gain_db: f32,
        pitch_semitones: f32,
        world_pos: Option<Vec3>,
    ) -> DispatchedAudioCue {
        let clip = self
            .audio_clips
            .get(cue)
            .cloned()
            .unwrap_or_else(|| synthesize_fallback_take(cue, self.sample_rate, 180.0));

        let spatial = world_pos.map(|position| SpatialEmitter3D {
            position: CoreVec3(position[0], position[1], position[2]),
            ref_distance: 1.0,
            max_distance: 48.0,
            rolloff_factor: 1.0,
            model: DistanceModel::InverseClamped,
            air_absorption: 0.35,
        });

        let spec = VoiceTriggerSpec {
            bus: bus.to_string(),
            gain_db,
            pitch_semitones,
            spatial,
            ..VoiceTriggerSpec::default()
        };

        let handle: Option<VoiceHandle> = self.voice_pool.spawn_clip(&clip, spec);
        DispatchedAudioCue {
            bus: bus.to_string(),
            cue: cue.to_string(),
            gain_db,
            pitch_semitones,
            voice_handle: handle.map(|h| h.0),
        }
    }

    pub fn sync_listener(&mut self, camera: &CameraFrame) {
        let forward = normalize3(sub3(camera.target, camera.eye));
        let up = normalize3(camera.up);
        self.voice_pool.set_listener(Listener3D {
            position: CoreVec3(camera.eye[0], camera.eye[1], camera.eye[2]),
            forward: CoreVec3(forward[0], forward[1], forward[2]),
            up: CoreVec3(up[0], up[1], up[2]),
        });
    }

    /// Steps all active VFX simulators by `dt_s`, updates entity-attached origins, and mixes a
    /// deterministic block of stereo audio frames matching `dt_s`.
    pub fn step(&mut self, dt_s: f32, stage: &StageWorld) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        let mut finished = Vec::new();
        for (id, inst) in &mut self.vfx_instances {
            if let Some(target_id) = &inst.target_entity
                && let Some(ent) = stage.entity(target_id)
            {
                inst.world_origin = ent.world_position();
            }
            inst.sim.step(dt_s);
            let asset = inst.sim.asset();
            if !asset.looping
                && inst.sim.time_s() >= asset.duration_s
                && inst.sim.particles().is_empty()
            {
                finished.push(id.clone());
            }
        }
        for id in finished {
            self.vfx_instances.remove(&id);
        }

        // Advance audio voice pool deterministically in exact sync with the simulation tick.
        if self.voice_pool.active_voice_count() > 0 {
            let block_frames = ((dt_s * self.sample_rate as f32).round() as usize).clamp(1, 4096);
            let mixed = self.voice_pool.render_block(block_frames);
            let meter = ganbate_audio::analyze_stereo_frames(&mixed.frames, 0.0);
            self.last_audio_peak_db = meter.peak_l_db.max(meter.peak_r_db);
            self.last_audio_frames_mixed += mixed.frames.len();
            let max_ring = (self.sample_rate as usize / 12).clamp(1024, 4096);
            self.pending_pcm.extend(mixed.frames.iter().copied());
            while self.pending_pcm.len() > max_ring {
                self.pending_pcm.pop_front();
            }
        } else {
            self.last_audio_peak_db = -120.0;
        }
    }

    pub fn active_vfx_instances(&self) -> &BTreeMap<String, ActiveVfxInstance> {
        &self.vfx_instances
    }

    pub fn active_voice_count(&self) -> usize {
        self.voice_pool.active_voice_count()
    }

    pub fn last_audio_peak_db(&self) -> f32 {
        self.last_audio_peak_db
    }

    pub fn total_audio_frames_mixed(&self) -> usize {
        self.last_audio_frames_mixed
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Mixes `block_frames` stereo samples from `ganbate-audio`'s live [`VoicePool`] into
    /// interleaved `[L0, R0, L1, R1, ...]` `f32` PCM ready for WebAudio or native OS audio output.
    /// Drains any simulation-stepped frames first so audio never double-advances.
    pub fn pull_audio_pcm_interleaved(&mut self, block_frames: usize) -> Vec<f32> {
        let frames = block_frames.clamp(1, 4096);
        let mut pcm = Vec::with_capacity(frames * 2);
        let from_ring = self.pending_pcm.len().min(frames);
        for _ in 0..from_ring {
            if let Some([l, r]) = self.pending_pcm.pop_front() {
                pcm.push(l.clamp(-1.0, 1.0));
                pcm.push(r.clamp(-1.0, 1.0));
            }
        }
        let rem = frames - from_ring;
        if rem > 0 {
            if self.voice_pool.active_voice_count() > 0 {
                let mixed = self.voice_pool.render_block(rem);
                let meter = ganbate_audio::analyze_stereo_frames(&mixed.frames, 0.0);
                self.last_audio_peak_db = meter.peak_l_db.max(meter.peak_r_db);
                self.last_audio_frames_mixed += mixed.frames.len();
                for [l, r] in mixed.frames {
                    pcm.push(l.clamp(-1.0, 1.0));
                    pcm.push(r.clamp(-1.0, 1.0));
                }
            } else {
                pcm.resize(frames * 2, 0.0);
            }
        }
        pcm
    }

    /// Collects all world-space active particles across all emitters.
    pub fn collect_world_particles(&self) -> Vec<WorldParticle> {
        let mut out = Vec::new();
        for inst in self.vfx_instances.values() {
            let emitters = &inst.sim.asset().emitters;
            for p in inst.sim.particles() {
                out.push(project_particle(inst, emitters, p));
            }
        }
        out
    }

    /// Aggregated particle statistics across all live emitters.
    pub fn aggregate_vfx_stats(&self) -> VfxStats {
        let mut active = 0usize;
        let mut additive = 0usize;
        let mut alpha = 0usize;
        let mut overdraw = 0.0f32;
        let mut within = true;
        for inst in self.vfx_instances.values() {
            let s = inst.sim.stats();
            active += s.active_particles;
            additive += s.additive_particles;
            alpha += s.alpha_particles;
            overdraw += s.estimated_overdraw_score;
            within &= s.within_budget;
        }
        VfxStats {
            active_particles: active,
            additive_particles: additive,
            alpha_particles: alpha,
            estimated_overdraw_score: overdraw,
            within_budget: within,
        }
    }
}

fn project_particle(
    inst: &ActiveVfxInstance,
    emitters: &[ganbate_vfx::EmitterSpec],
    p: &Particle,
) -> WorldParticle {
    let additive = emitters
        .get(p.emitter_index)
        .is_some_and(|e| e.blend_mode == ganbate_vfx::BlendMode::Additive);
    let scaled_local = [
        p.position[0] * inst.scale,
        p.position[1] * inst.scale,
        p.position[2] * inst.scale,
    ];
    WorldParticle {
        position: add3(inst.world_origin, scaled_local),
        size: p.size * inst.scale,
        rotation_deg: p.rotation_deg,
        rgba: p.rgba,
        additive,
    }
}

/// Synthesizes a declarative `SynthRecipe` JSON payload into interleaved stereo `[L0, R0, ...]`
/// `f32` PCM via pure-Rust `ganbate-audio`.
pub fn synthesize_recipe_interleaved(
    recipe_json: &[u8],
    sample_rate: u32,
    pitch_rate: f32,
) -> Result<Vec<f32>, String> {
    let recipe = ganbate_audio::SynthRecipe::from_json_bytes(recipe_json)?;
    let buf = ganbate_audio::synthesize_recipe(&recipe, sample_rate, pitch_rate);
    let mut pcm = Vec::with_capacity(buf.frames.len() * 2);
    for [l, r] in buf.frames {
        pcm.push(l);
        pcm.push(r);
    }
    Ok(pcm)
}

/// Synthesizes a deterministic stereo exponentially decaying room reverb impulse response into
/// interleaved `[L0, R0, ...]` `f32` PCM via pure-Rust `ganbate-audio`.
pub fn synthesize_reverb_impulse_interleaved(
    sample_rate: u32,
    seconds: f32,
    seed: u64,
) -> Vec<f32> {
    let buf = ganbate_audio::synthesize_reverb_impulse(sample_rate, seconds, seed);
    let mut pcm = Vec::with_capacity(buf.frames.len() * 2);
    for [l, r] in buf.frames {
        pcm.push(l);
        pcm.push(r);
    }
    pcm
}
