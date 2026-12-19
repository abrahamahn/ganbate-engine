//! Deterministic physics-driven playable character controller (`PlayerController`).
//!
//! Wraps `ganbate-physics::character::Character` (capsule sweep, step-up stairs, slope clamping,
//! moving platform riding, and dynamic rigid-body pushing) with responsive locomotion mechanics
//! (coyote time, jump buffering, walk/sprint/crouch speeds, smooth facing yaw) on the fixed `160 Hz`
//! clock.

use ganbate_physics::character::{Character, CharacterSettings, MoveResult};
use ganbate_physics::math::Vec3 as PhysVec3;
use ganbate_physics::world::PhysicsWorld;

use crate::input::InputState;
use crate::math::Vec3;
use crate::stage::LocalTransform;

/// Tunable movement parameters for a third-person / first-person playable character.
#[derive(Clone, Debug, PartialEq)]
pub struct LocomotionConfig {
    pub walk_speed: f32,
    pub sprint_speed: f32,
    pub crouch_speed: f32,
    pub ground_accel: f32,
    pub air_accel: f32,
    pub gravity: f32,
    pub jump_speed: f32,
    pub coyote_time_s: f32,
    pub jump_buffer_s: f32,
    pub turn_rate_rad_s: f32,
}

impl Default for LocomotionConfig {
    fn default() -> Self {
        Self {
            walk_speed: 4.6,
            sprint_speed: 7.8,
            crouch_speed: 2.3,
            ground_accel: 28.0,
            air_accel: 10.0,
            gravity: -20.0,
            jump_speed: 7.6,
            coyote_time_s: 0.10,
            jump_buffer_s: 0.12,
            turn_rate_rad_s: 12.0,
        }
    }
}

/// Snapshot of the character's kinematic & animation-relevant state after a fixed tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterSnapshot {
    pub position: Vec3,
    pub feet_position: Vec3,
    pub velocity: Vec3,
    pub facing_yaw_rad: f32,
    pub horizontal_speed: f32,
    pub grounded: bool,
    pub sprinting: bool,
    pub crouching: bool,
    pub stepped_up: bool,
}

/// Playable character controller synced to a stage entity and `ganbate-physics::PhysicsWorld`.
#[derive(Clone, Debug)]
pub struct PlayerController {
    pub entity_id: String,
    pub config: LocomotionConfig,
    pub body: Character,
    pub velocity: Vec3,
    pub facing_yaw_rad: f32,
    coyote_timer: f32,
    jump_buffer_timer: f32,
    last_stepped_up: bool,
    last_sprinting: bool,
    last_crouching: bool,
}

impl PlayerController {
    pub fn new(
        entity_id: impl Into<String>,
        spawn_feet: Vec3,
        settings: CharacterSettings,
        config: LocomotionConfig,
    ) -> Self {
        let center_y = spawn_feet[1] + settings.half_height + settings.radius;
        let body = Character::new(
            PhysVec3::new(spawn_feet[0], center_y, spawn_feet[2]),
            settings,
        );
        Self {
            entity_id: entity_id.into(),
            config,
            body,
            velocity: [0.0, 0.0, 0.0],
            facing_yaw_rad: 0.0,
            coyote_timer: 0.0,
            jump_buffer_timer: 0.0,
            last_stepped_up: false,
            last_sprinting: false,
            last_crouching: false,
        }
    }

    pub fn snapshot(&self) -> CharacterSnapshot {
        let pos = self.body.position;
        let feet = self.body.feet();
        let h_speed =
            (self.velocity[0] * self.velocity[0] + self.velocity[2] * self.velocity[2]).sqrt();
        CharacterSnapshot {
            position: [pos.x, pos.y, pos.z],
            feet_position: [feet.x, feet.y, feet.z],
            velocity: self.velocity,
            facing_yaw_rad: self.facing_yaw_rad,
            horizontal_speed: h_speed,
            grounded: self.body.grounded,
            sprinting: self.last_sprinting,
            crouching: self.last_crouching,
            stepped_up: self.last_stepped_up,
        }
    }

    pub fn entity_transform(&self) -> LocalTransform {
        let feet = self.body.feet();
        LocalTransform {
            translation: [feet.x, feet.y, feet.z],
            rotation_deg: [0.0, self.facing_yaw_rad.to_degrees(), 0.0],
            scale: [1.0, if self.last_crouching { 0.72 } else { 1.0 }, 1.0],
        }
    }

    /// Advances the character by one fixed `dt` step relative to `camera_yaw_rad`.
    /// When `physics_world` is `Some`, uses full `Character::move_and_slide` capsule collision;
    /// otherwise falls back cleanly to `ground_height_fn(x, z)` for lightweight terrain-only tests.
    pub fn step<F>(
        &mut self,
        dt: f32,
        input: InputState,
        camera_yaw_rad: f32,
        physics_world: Option<&mut PhysicsWorld>,
        ground_height_fn: F,
    ) -> CharacterSnapshot
    where
        F: Fn(f32, f32) -> f32,
    {
        let (ix, iz) = input.clamped_move_xz();
        let has_input = ix * ix + iz * iz > 1e-4;

        // Camera-relative horizontal basis (`forward = (sin yaw, 0, -cos yaw)`, `right = (cos yaw, 0, sin yaw)`).
        let (sy, cy) = camera_yaw_rad.sin_cos();
        let fwd_x = sy;
        let fwd_z = -cy;
        let right_x = cy;
        let right_z = sy;

        let wish_x = right_x * ix + fwd_x * iz;
        let wish_z = right_z * ix + fwd_z * iz;

        let max_speed = if input.crouch {
            self.config.crouch_speed
        } else if input.sprint && has_input {
            self.config.sprint_speed
        } else {
            self.config.walk_speed
        };
        self.last_crouching = input.crouch;
        self.last_sprinting = input.sprint && has_input && !input.crouch;

        let target_vx = wish_x * max_speed;
        let target_vz = wish_z * max_speed;

        let accel = if self.body.grounded {
            self.config.ground_accel
        } else {
            self.config.air_accel
        };
        let alpha = (accel * dt).clamp(0.0, 1.0);
        self.velocity[0] += (target_vx - self.velocity[0]) * alpha;
        self.velocity[2] += (target_vz - self.velocity[2]) * alpha;

        // Coyote time & jump buffer for crisp, forgiving platforming feel.
        if self.body.grounded {
            self.coyote_timer = self.config.coyote_time_s;
        } else {
            self.coyote_timer = (self.coyote_timer - dt).max(0.0);
        }
        if input.jump_just_pressed {
            self.jump_buffer_timer = self.config.jump_buffer_s;
        } else {
            self.jump_buffer_timer = (self.jump_buffer_timer - dt).max(0.0);
        }

        if self.jump_buffer_timer > 0.0 && self.coyote_timer > 0.0 {
            self.velocity[1] = self.config.jump_speed;
            self.body.grounded = false;
            self.coyote_timer = 0.0;
            self.jump_buffer_timer = 0.0;
        } else {
            self.velocity[1] += self.config.gravity * dt;
            if self.body.grounded && self.velocity[1] < -0.5 {
                self.velocity[1] = -0.5;
            }
        }

        let disp = PhysVec3::new(
            self.velocity[0] * dt,
            self.velocity[1] * dt,
            self.velocity[2] * dt,
        );

        let mut stepped_up = false;
        if let Some(world) = physics_world {
            let res: MoveResult = self.body.move_and_slide(world, disp, dt);
            stepped_up = res.stepped;
            if res.grounded && self.velocity[1] < 0.0 {
                self.velocity[1] = 0.0;
            } else if !res.grounded && disp.y > 0.0 && res.moved.y < disp.y * 0.25 {
                // Ceiling bump kills upward velocity cleanly.
                self.velocity[1] = 0.0;
            }
        } else {
            let next_x = self.body.position.x + disp.x;
            let next_z = self.body.position.z + disp.z;
            let capsule_half_total = self.body.settings.half_height + self.body.settings.radius;
            let ground_y = ground_height_fn(next_x, next_z) + capsule_half_total;
            let next_y = self.body.position.y + disp.y;
            if next_y <= ground_y {
                self.body.position = PhysVec3::new(next_x, ground_y, next_z);
                self.body.grounded = true;
                self.body.ground_normal = PhysVec3::Y;
                if self.velocity[1] < 0.0 {
                    self.velocity[1] = 0.0;
                }
            } else {
                self.body.position = PhysVec3::new(next_x, next_y, next_z);
                self.body.grounded = false;
            }
        }
        self.last_stepped_up = stepped_up;

        // Rotate facing yaw smoothly toward wish direction.
        if has_input {
            let desired_yaw = wish_x.atan2(-wish_z);
            let mut delta = desired_yaw - self.facing_yaw_rad;
            while delta > std::f32::consts::PI {
                delta -= std::f32::consts::TAU;
            }
            while delta < -std::f32::consts::PI {
                delta += std::f32::consts::TAU;
            }
            let max_step = self.config.turn_rate_rad_s * dt;
            self.facing_yaw_rad += delta.clamp(-max_step, max_step);
        }

        self.snapshot()
    }
}
