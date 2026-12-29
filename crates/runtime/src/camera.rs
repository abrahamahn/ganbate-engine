//! Spring-arm third-person collision camera (`SpringArmCamera`).
//!
//! Orbits smoothly around a character pivot and performs deterministic raycast pullback against
//! `ganbate-physics::PhysicsWorld` so the camera never clips inside terrain, pillars, or walls.

use ganbate_physics::math::Vec3 as PhysVec3;
use ganbate_physics::world::{PhysicsWorld, QueryFilter};

use crate::math::{CameraFrame, Vec3, add3, normalize3, sub3};

/// Selectable open-world camera modes driven directly by [`SpringArmCamera`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraMode {
    ThirdPerson,
    FirstPerson,
    AerialOverlook,
}

impl CameraMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ThirdPerson => "third_person",
            Self::FirstPerson => "first_person",
            Self::AerialOverlook => "aerial_overlook",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "third_person" | "third" | "3rd" => Some(Self::ThirdPerson),
            "first_person" | "first" | "1st" => Some(Self::FirstPerson),
            "aerial_overlook" | "aerial" | "overlook" => Some(Self::AerialOverlook),
            _ => None,
        }
    }
}

/// Third-person / first-person / aerial spring-arm camera controller with instant wall pull-in
/// and smooth spring recovery.
#[derive(Clone, Debug, PartialEq)]
pub struct SpringArmCamera {
    pub mode: CameraMode,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub min_pitch_rad: f32,
    pub max_pitch_rad: f32,
    pub target_arm_length: f32,
    pub current_arm_length: f32,
    pub min_arm_length: f32,
    pub wall_margin: f32,
    pub recover_rate: f32,
    pub pivot_offset: Vec3,
    pub shoulder_right: f32,
    pub fov_y_deg: f32,
    pub aspect: f32,
}

impl Default for SpringArmCamera {
    fn default() -> Self {
        Self {
            mode: CameraMode::ThirdPerson,
            yaw_rad: 0.0,
            pitch_rad: -0.22,
            min_pitch_rad: -1.15,
            max_pitch_rad: 0.85,
            target_arm_length: 5.4,
            current_arm_length: 5.4,
            min_arm_length: 0.85,
            wall_margin: 0.28,
            recover_rate: 7.5,
            pivot_offset: [0.0, 1.55, 0.0],
            shoulder_right: 0.35,
            fov_y_deg: 46.0,
            aspect: 16.0 / 9.0,
        }
    }
}

impl SpringArmCamera {
    pub fn set_mode(&mut self, mode: CameraMode) {
        self.mode = mode;
        match mode {
            CameraMode::ThirdPerson => {
                self.target_arm_length = 5.4;
                self.shoulder_right = 0.35;
                self.fov_y_deg = 46.0;
            }
            CameraMode::FirstPerson => {
                self.shoulder_right = 0.0;
                self.fov_y_deg = 62.0;
            }
            CameraMode::AerialOverlook => {
                self.target_arm_length = 18.0;
                self.current_arm_length = self.current_arm_length.max(12.0);
                self.shoulder_right = 0.0;
                self.fov_y_deg = 48.0;
            }
        }
    }

    pub fn apply_look_delta(&mut self, yaw_delta: f32, pitch_delta: f32) {
        if yaw_delta.is_finite() {
            self.yaw_rad = (self.yaw_rad + yaw_delta).rem_euclid(std::f32::consts::TAU);
        }
        if pitch_delta.is_finite() {
            self.pitch_rad =
                (self.pitch_rad + pitch_delta).clamp(self.min_pitch_rad, self.max_pitch_rad);
        }
    }

    /// Evaluates the collision-free [`CameraFrame`] around `anchor_feet`.
    pub fn step<F>(
        &mut self,
        dt: f32,
        anchor_feet: Vec3,
        physics: Option<&PhysicsWorld>,
        terrain_height_fn: F,
    ) -> CameraFrame
    where
        F: Fn(f32, f32) -> f32,
    {
        let (sy, cy) = self.yaw_rad.sin_cos();
        let eff_pitch = if self.mode == CameraMode::AerialOverlook {
            self.pitch_rad.min(-0.56)
        } else {
            self.pitch_rad
        };
        let (sp, cp) = eff_pitch.sin_cos();

        if self.mode == CameraMode::FirstPerson {
            let forward = [cp * sy, sp, -cp * cy];
            let eye = [anchor_feet[0], anchor_feet[1] + 1.68, anchor_feet[2]];
            let look_target = add3(eye, [forward[0] * 4.0, forward[1] * 4.0, forward[2] * 4.0]);
            return CameraFrame {
                eye,
                target: look_target,
                up: [0.0, 1.0, 0.0],
                fov_y_deg: self.fov_y_deg,
                aspect: self.aspect,
                near: 0.1,
                far: 800.0,
            };
        }

        let right = [cy, 0.0, sy];
        let pivot_y = if self.mode == CameraMode::AerialOverlook {
            self.pivot_offset[1] + 0.85
        } else {
            self.pivot_offset[1]
        };
        let pivot = [
            anchor_feet[0] + self.pivot_offset[0] + right[0] * self.shoulder_right,
            anchor_feet[1] + pivot_y,
            anchor_feet[2] + self.pivot_offset[2] + right[2] * self.shoulder_right,
        ];

        // Forward view vector looking from eye -> pivot; arm points opposite forward.
        let forward = [cp * sy, sp, -cp * cy];
        let arm_dir = normalize3([-forward[0], -forward[1], -forward[2]]);

        let mut allowed_len = self.target_arm_length.max(self.min_arm_length);
        if self.mode == CameraMode::ThirdPerson
            && let Some(world) = physics
        {
            let origin = PhysVec3::new(pivot[0], pivot[1], pivot[2]);
            let dir = PhysVec3::new(arm_dir[0], arm_dir[1], arm_dir[2]);
            if let Some(hit) = world.raycast(origin, dir, allowed_len, &QueryFilter::default()) {
                allowed_len = (hit.distance - self.wall_margin).max(self.min_arm_length);
            }
        }

        // Pull in instantaneously on occlusion; recover smoothly when the wall clears.
        if allowed_len < self.current_arm_length {
            self.current_arm_length = allowed_len;
        } else {
            let alpha = (self.recover_rate * dt).clamp(0.0, 1.0);
            self.current_arm_length += (allowed_len - self.current_arm_length) * alpha;
        }

        let mut eye = add3(
            pivot,
            [
                arm_dir[0] * self.current_arm_length,
                arm_dir[1] * self.current_arm_length,
                arm_dir[2] * self.current_arm_length,
            ],
        );

        // Keep eye strictly above procedural/heightfield terrain floor too.
        let floor_y = terrain_height_fn(eye[0], eye[2]) + self.wall_margin;
        if eye[1] < floor_y {
            eye[1] = floor_y;
        }

        // Look slightly past the pivot along forward so the player stays well-framed.
        let look_target = sub3(
            pivot,
            [arm_dir[0] * 1.5, arm_dir[1] * 0.4, arm_dir[2] * 1.5],
        );

        CameraFrame {
            eye,
            target: look_target,
            up: [0.0, 1.0, 0.0],
            fov_y_deg: self.fov_y_deg,
            aspect: self.aspect,
            near: 0.1,
            far: 800.0,
        }
    }
}

/// One camera keyframe stop along a multi-stop cinematic camera rail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraFlightStop {
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_y_deg: f32,
}

fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

fn catmull_rom3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    [
        catmull_rom(p0[0], p1[0], p2[0], p3[0], t),
        catmull_rom(p0[1], p1[1], p2[1], p3[1], t),
        catmull_rom(p0[2], p1[2], p2[2], p3[2], t),
    ]
}

/// Evaluates a C1-smooth Catmull-Rom spline camera path across `stops` at normalized `progress`
/// in `[0.0, 1.0]`. Deterministic across native and WASM targets.
pub fn interpolate_camera_path(
    stops: &[CameraFlightStop],
    progress: f32,
    aspect: f32,
) -> Option<CameraFrame> {
    if stops.is_empty() {
        return None;
    }
    let u = progress.clamp(0.0, 1.0);
    // Smoothstep timing curve for gentle departure and arrival easing.
    let eased = u * u * (3.0 - 2.0 * u);
    let safe_aspect = if aspect.is_finite() && aspect > 0.1 {
        aspect
    } else {
        16.0 / 9.0
    };
    if stops.len() == 1 {
        let s = stops[0];
        return Some(CameraFrame {
            eye: s.eye,
            target: s.target,
            up: [0.0, 1.0, 0.0],
            fov_y_deg: s.fov_y_deg,
            aspect: safe_aspect,
            near: 0.1,
            far: 800.0,
        });
    }
    let segments = (stops.len() - 1) as f32;
    let scaled = eased * segments;
    let idx = (scaled.floor() as usize).min(stops.len() - 2);
    let local_t = (scaled - idx as f32).clamp(0.0, 1.0);
    let p0 = stops[idx.saturating_sub(1)];
    let p1 = stops[idx];
    let p2 = stops[idx + 1];
    let p3 = stops[(idx + 2).min(stops.len() - 1)];
    Some(CameraFrame {
        eye: catmull_rom3(p0.eye, p1.eye, p2.eye, p3.eye, local_t),
        target: catmull_rom3(p0.target, p1.target, p2.target, p3.target, local_t),
        up: [0.0, 1.0, 0.0],
        fov_y_deg: catmull_rom(
            p0.fov_y_deg,
            p1.fov_y_deg,
            p2.fov_y_deg,
            p3.fov_y_deg,
            local_t,
        )
        .clamp(15.0, 110.0),
        aspect: safe_aspect,
        near: 0.1,
        far: 800.0,
    })
}

/// Active timed multi-stop camera flight driven on the unified 160 Hz runtime clock.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraFlight {
    pub stops: Vec<CameraFlightStop>,
    pub duration_s: f32,
    pub elapsed_s: f32,
}

impl CameraFlight {
    pub fn new(stops: Vec<CameraFlightStop>, duration_s: f32) -> Self {
        Self {
            stops,
            duration_s: duration_s.max(0.05),
            elapsed_s: 0.0,
        }
    }

    pub fn is_finished(&self) -> bool {
        self.stops.len() < 2 || self.elapsed_s >= self.duration_s
    }

    pub fn step(&mut self, dt: f32, aspect: f32) -> Option<CameraFrame> {
        if self.stops.is_empty() {
            return None;
        }
        self.elapsed_s = (self.elapsed_s + dt.max(0.0)).min(self.duration_s);
        let progress = (self.elapsed_s / self.duration_s).clamp(0.0, 1.0);
        interpolate_camera_path(&self.stops, progress, aspect)
    }
}
