//! Data-driven Character Animation Graph (`ganbate.animgraph/1`), 1D locomotion blend spaces,
//! damped spring chains (hair/cloth/ribbon secondary motion), and anatomical Look-At / Two-Bone IK
//! targets evaluated deterministically inside `ganbate-runtime`.

use ganbate_core::json::{self, Value};

use crate::character::CharacterSnapshot;
use crate::math::{Vec3, add3, dot3, normalize3, sub3};

pub const ANIMGRAPH_SCHEMA: &str = "ganbate.animgraph/1";

/// Locomotion state evaluated by the animation state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocomotionState {
    Idle,
    Walk,
    Run,
    Crouch,
    Airborne,
}

impl LocomotionState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Walk => "walk",
            Self::Run => "run",
            Self::Crouch => "crouch",
            Self::Airborne => "airborne",
        }
    }
}

/// One clip layer produced by evaluating the animation graph at the current tick.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimClipWeight {
    pub clip: String,
    pub weight: f32,
    pub time_s: f32,
}

/// Configuration for a locomotion animation graph (`ganbate.animgraph/1`).
#[derive(Clone, Debug, PartialEq)]
pub struct AnimGraphConfig {
    pub idle_clip: String,
    pub walk_clip: String,
    pub run_clip: String,
    pub crouch_clip: String,
    pub airborne_clip: String,
    pub walk_threshold: f32,
    pub run_threshold: f32,
    pub crossfade_s: f32,
    pub max_gaze_yaw_deg: f32,
    pub max_gaze_pitch_deg: f32,
}

impl Default for AnimGraphConfig {
    fn default() -> Self {
        Self {
            idle_clip: "locomotion_idle".into(),
            walk_clip: "locomotion_walk".into(),
            run_clip: "locomotion_run".into(),
            crouch_clip: "locomotion_crouch".into(),
            airborne_clip: "locomotion_airborne".into(),
            walk_threshold: 0.25,
            run_threshold: 5.8,
            crossfade_s: 0.18,
            max_gaze_yaw_deg: 55.0,
            max_gaze_pitch_deg: 32.0,
        }
    }
}

impl AnimGraphConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = json::parse(bytes)?;
        let mut cfg = Self::default();
        if let Some(s) = root.get("idleClip").and_then(|v| v.string().ok()) {
            cfg.idle_clip = s.to_string();
        }
        if let Some(s) = root.get("walkClip").and_then(|v| v.string().ok()) {
            cfg.walk_clip = s.to_string();
        }
        if let Some(s) = root.get("runClip").and_then(|v| v.string().ok()) {
            cfg.run_clip = s.to_string();
        }
        if let Some(s) = root.get("crouchClip").and_then(|v| v.string().ok()) {
            cfg.crouch_clip = s.to_string();
        }
        if let Some(s) = root.get("airborneClip").and_then(|v| v.string().ok()) {
            cfg.airborne_clip = s.to_string();
        }
        if let Some(v) = root.get("walkThreshold").and_then(|v| v.float().ok()) {
            cfg.walk_threshold = v.max(0.01);
        }
        if let Some(v) = root.get("runThreshold").and_then(|v| v.float().ok()) {
            cfg.run_threshold = v.max(cfg.walk_threshold + 0.1);
        }
        if let Some(v) = root.get("crossfadeS").and_then(|v| v.float().ok()) {
            cfg.crossfade_s = v.max(0.01);
        }
        Ok(cfg)
    }

    pub fn to_json(&self) -> Value {
        Value::Object(
            [
                ("schema", Value::String(ANIMGRAPH_SCHEMA.into())),
                ("idleClip", Value::String(self.idle_clip.clone())),
                ("walkClip", Value::String(self.walk_clip.clone())),
                ("runClip", Value::String(self.run_clip.clone())),
                ("crouchClip", Value::String(self.crouch_clip.clone())),
                ("airborneClip", Value::String(self.airborne_clip.clone())),
                (
                    "walkThreshold",
                    Value::Number(f64::from(self.walk_threshold)),
                ),
                ("runThreshold", Value::Number(f64::from(self.run_threshold))),
                ("crossfadeS", Value::Number(f64::from(self.crossfade_s))),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
        )
    }
}

/// One node in a damped secondary-motion spring chain (hair, scarf, cape, lantern tether).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringNode {
    pub position: Vec3,
    pub prev_position: Vec3,
    pub rest_offset: Vec3,
}

/// Deterministic Verlet spring chain anchored to a parent bone world position.
#[derive(Clone, Debug)]
pub struct SpringChain {
    pub id: String,
    pub stiffness: f32,
    pub damping: f32,
    pub gravity: Vec3,
    pub segment_length: f32,
    pub nodes: Vec<SpringNode>,
}

impl SpringChain {
    pub fn new(
        id: impl Into<String>,
        anchor_world: Vec3,
        count: usize,
        segment_length: f32,
        stiffness: f32,
        damping: f32,
    ) -> Self {
        let len = segment_length.max(0.02);
        let mut nodes = Vec::with_capacity(count.max(1));
        for i in 0..count.max(1) {
            let offset = [0.0, -(i as f32 + 1.0) * len, 0.0];
            let pos = add3(anchor_world, offset);
            nodes.push(SpringNode {
                position: pos,
                prev_position: pos,
                rest_offset: [0.0, -len, 0.0],
            });
        }
        Self {
            id: id.into(),
            stiffness: stiffness.clamp(0.0, 60.0),
            damping: damping.clamp(0.01, 0.99),
            gravity: [0.0, -9.81, 0.0],
            segment_length: len,
            nodes,
        }
    }

    pub fn step(&mut self, dt: f32, anchor_world: Vec3) {
        self.step_with_force(dt, anchor_world, [0.0; 3]);
    }

    /// Steps the Verlet spring chain with an additional world-space acceleration (e.g. weather wind).
    pub fn step_with_force(&mut self, dt: f32, anchor_world: Vec3, external_accel: Vec3) {
        if !dt.is_finite() || dt <= 0.0 || self.nodes.is_empty() {
            return;
        }
        let dt_sq = dt * dt;
        let retain = 1.0 - self.damping.clamp(0.0, 0.95);
        let mut parent_pos = anchor_world;

        for node in &mut self.nodes {
            let vel = sub3(node.position, node.prev_position);
            let rest_world = add3(parent_pos, node.rest_offset);
            let spring_force = sub3(rest_world, node.position);
            let next = [
                node.position[0]
                    + vel[0] * retain
                    + (self.gravity[0] + external_accel[0] + spring_force[0] * self.stiffness)
                        * dt_sq,
                node.position[1]
                    + vel[1] * retain
                    + (self.gravity[1] + external_accel[1] + spring_force[1] * self.stiffness)
                        * dt_sq,
                node.position[2]
                    + vel[2] * retain
                    + (self.gravity[2] + external_accel[2] + spring_force[2] * self.stiffness)
                        * dt_sq,
            ];
            // Distance constraint back to parent bone preserves exact bone length.
            let dir = normalize3(sub3(next, parent_pos));
            let constrained = [
                parent_pos[0] + dir[0] * self.segment_length,
                parent_pos[1] + dir[1] * self.segment_length,
                parent_pos[2] + dir[2] * self.segment_length,
            ];
            node.prev_position = node.position;
            node.position = constrained;
            parent_pos = constrained;
        }
    }

    pub fn tip_position(&self) -> Vec3 {
        self.nodes.last().map(|n| n.position).unwrap_or([0.0; 3])
    }
}

/// Evaluated character animation state, blend weights, gaze angles, and spring tip positions.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimGraphOutput {
    pub state: LocomotionState,
    pub clips: Vec<AnimClipWeight>,
    pub gaze_yaw_deg: f32,
    pub gaze_pitch_deg: f32,
    pub spring_tips: Vec<(String, Vec3)>,
}

/// Live deterministic animation graph runner coupled to [`PlayerController`].
#[derive(Clone, Debug)]
pub struct AnimGraphRuntime {
    pub config: AnimGraphConfig,
    state: LocomotionState,
    prev_state: LocomotionState,
    blend_elapsed: f32,
    state_time_s: f32,
    prev_time_s: f32,
    pub look_target: Option<Vec3>,
    pub springs: Vec<SpringChain>,
}

impl Default for AnimGraphRuntime {
    fn default() -> Self {
        Self::new(AnimGraphConfig::default())
    }
}

impl AnimGraphRuntime {
    pub fn new(config: AnimGraphConfig) -> Self {
        Self {
            config,
            state: LocomotionState::Idle,
            prev_state: LocomotionState::Idle,
            blend_elapsed: 1.0,
            state_time_s: 0.0,
            prev_time_s: 0.0,
            look_target: None,
            springs: Vec::new(),
        }
    }

    pub fn add_spring_chain(&mut self, chain: SpringChain) {
        self.springs.push(chain);
    }

    pub fn step(&mut self, dt: f32, ch: &CharacterSnapshot) -> AnimGraphOutput {
        self.step_with_wind(dt, ch, [0.0; 3])
    }

    pub fn step_with_wind(
        &mut self,
        dt: f32,
        ch: &CharacterSnapshot,
        wind_accel: Vec3,
    ) -> AnimGraphOutput {
        let desired = if !ch.grounded {
            LocomotionState::Airborne
        } else if ch.crouching {
            LocomotionState::Crouch
        } else if ch.horizontal_speed >= self.config.run_threshold {
            LocomotionState::Run
        } else if ch.horizontal_speed >= self.config.walk_threshold {
            LocomotionState::Walk
        } else {
            LocomotionState::Idle
        };

        if desired != self.state {
            self.prev_state = self.state;
            self.prev_time_s = self.state_time_s;
            self.state = desired;
            self.state_time_s = 0.0;
            self.blend_elapsed = 0.0;
        }

        let rate = match self.state {
            LocomotionState::Walk => (ch.horizontal_speed / 3.2).clamp(0.5, 1.6),
            LocomotionState::Run => (ch.horizontal_speed / 6.2).clamp(0.8, 1.5),
            _ => 1.0,
        };
        self.state_time_s += dt * rate;
        self.prev_time_s += dt;
        self.blend_elapsed = (self.blend_elapsed + dt).min(self.config.crossfade_s);

        let u = (self.blend_elapsed / self.config.crossfade_s.max(1e-4)).clamp(0.0, 1.0);
        let w_curr = u * u * (3.0 - 2.0 * u); // C1 Hermite cross-fade
        let w_prev = 1.0 - w_curr;

        let mut clips = Vec::with_capacity(2);
        if w_prev > 1e-4 && self.prev_state != self.state {
            clips.push(AnimClipWeight {
                clip: self.clip_for(self.prev_state).to_string(),
                weight: w_prev,
                time_s: self.prev_time_s,
            });
        }
        clips.push(AnimClipWeight {
            clip: self.clip_for(self.state).to_string(),
            weight: if clips.is_empty() { 1.0 } else { w_curr },
            time_s: self.state_time_s,
        });

        // Evaluate anatomically clamped head Look-At gaze relative to character facing yaw.
        let head_pos = [
            ch.feet_position[0],
            ch.feet_position[1] + 1.55,
            ch.feet_position[2],
        ];
        let (gaze_yaw_deg, gaze_pitch_deg) = match self.look_target {
            Some(target) => {
                let to = normalize3(sub3(target, head_pos));
                let (sy, cy) = ch.facing_yaw_rad.sin_cos();
                let fwd = [sy, 0.0, -cy];
                let right = [cy, 0.0, sy];
                let local_z = dot3(to, fwd);
                let local_x = dot3(to, right);
                let yaw = local_x.atan2(local_z.max(1e-4)).to_degrees();
                let pitch = to[1].clamp(-1.0, 1.0).asin().to_degrees();
                (
                    yaw.clamp(-self.config.max_gaze_yaw_deg, self.config.max_gaze_yaw_deg),
                    pitch.clamp(
                        -self.config.max_gaze_pitch_deg,
                        self.config.max_gaze_pitch_deg,
                    ),
                )
            }
            None => (0.0, 0.0),
        };

        let mut spring_tips = Vec::with_capacity(self.springs.len());
        for chain in &mut self.springs {
            chain.step_with_force(dt, head_pos, wind_accel);
            spring_tips.push((chain.id.clone(), chain.tip_position()));
        }

        AnimGraphOutput {
            state: self.state,
            clips,
            gaze_yaw_deg,
            gaze_pitch_deg,
            spring_tips,
        }
    }

    fn clip_for(&self, s: LocomotionState) -> &str {
        match s {
            LocomotionState::Idle => &self.config.idle_clip,
            LocomotionState::Walk => &self.config.walk_clip,
            LocomotionState::Run => &self.config.run_clip,
            LocomotionState::Crouch => &self.config.crouch_clip,
            LocomotionState::Airborne => &self.config.airborne_clip,
        }
    }
}
