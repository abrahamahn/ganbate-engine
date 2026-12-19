//! Spring-arm third-person collision camera (`SpringArmCamera`).
//!
//! Orbits smoothly around a character pivot and performs deterministic raycast pullback against
//! `ganbate-physics::PhysicsWorld` so the camera never clips inside terrain, pillars, or walls.

use ganbate_physics::math::Vec3 as PhysVec3;
use ganbate_physics::world::{PhysicsWorld, QueryFilter};

use crate::math::{CameraFrame, Vec3, add3, normalize3, sub3};

/// Third-person spring-arm camera controller with instant wall pull-in and smooth spring recovery.
#[derive(Clone, Debug, PartialEq)]
pub struct SpringArmCamera {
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
            yaw_rad: 0.0,
            pitch_rad: -0.22,
            min_pitch_rad: -1.15,
            max_pitch_rad: 0.85,
            target_arm_length: 5.2,
            current_arm_length: 5.2,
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
        let (sp, cp) = self.pitch_rad.sin_cos();

        let right = [cy, 0.0, sy];
        let pivot = [
            anchor_feet[0] + self.pivot_offset[0] + right[0] * self.shoulder_right,
            anchor_feet[1] + self.pivot_offset[1],
            anchor_feet[2] + self.pivot_offset[2] + right[2] * self.shoulder_right,
        ];

        // Forward view vector looking from eye -> pivot; arm points opposite forward.
        let forward = [cp * sy, sp, -cp * cy];
        let arm_dir = normalize3([-forward[0], -forward[1], -forward[2]]);

        let mut allowed_len = self.target_arm_length.max(self.min_arm_length);
        if let Some(world) = physics {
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
