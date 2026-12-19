//! Platform-neutral input action mapping (`WASD` / mouse / touch / gamepad -> semantic actions).
//!
//! Keeps input handling 100% deterministic across Native desktop/mobile and WebAssembly: host
//! shells forward raw button/axis updates, and `StageRuntime` consumes one canonical [`InputState`]
//! snapshot per fixed `160 Hz` tick.

use std::collections::BTreeSet;

/// Semantic gameplay actions bound from keyboard, gamepad, or touch controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Action {
    MoveForward,
    MoveBackward,
    MoveLeft,
    MoveRight,
    Jump,
    Sprint,
    Crouch,
    Interact,
}

impl Action {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "move_forward" | "forward" | "w" => Some(Self::MoveForward),
            "move_backward" | "backward" | "s" => Some(Self::MoveBackward),
            "move_left" | "left" | "a" => Some(Self::MoveLeft),
            "move_right" | "right" | "d" => Some(Self::MoveRight),
            "jump" | "space" => Some(Self::Jump),
            "sprint" | "shift" => Some(Self::Sprint),
            "crouch" | "ctrl" => Some(Self::Crouch),
            "interact" | "e" => Some(Self::Interact),
            _ => None,
        }
    }
}

/// Canonical per-tick player input consumed by [`crate::character::PlayerController`] and
/// [`crate::camera::SpringArmCamera`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InputState {
    /// Right (+1) / Left (-1) movement intent in camera-local XZ plane.
    pub move_x: f32,
    /// Forward (+1) / Backward (-1) movement intent in camera-local XZ plane.
    pub move_z: f32,
    /// Accumulated horizontal camera look delta (radians) since previous tick.
    pub look_yaw_delta: f32,
    /// Accumulated vertical camera look delta (radians) since previous tick.
    pub look_pitch_delta: f32,
    pub jump_held: bool,
    pub jump_just_pressed: bool,
    pub sprint: bool,
    pub crouch: bool,
    pub interact_just_pressed: bool,
}

impl InputState {
    /// Returns a unit-clamped `(x, z)` horizontal input vector so diagonal movement never exceeds
    /// magnitude `1.0`.
    pub fn clamped_move_xz(&self) -> (f32, f32) {
        let x = if self.move_x.is_finite() {
            self.move_x.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let z = if self.move_z.is_finite() {
            self.move_z.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let len_sq = x * x + z * z;
        if len_sq > 1.0 {
            let inv = 1.0 / len_sq.sqrt();
            (x * inv, z * inv)
        } else {
            (x, z)
        }
    }
}

/// Stateful input aggregator supporting both discrete digital actions (keyboard) and analog stick
/// axes (gamepad / touch virtual joystick).
#[derive(Clone, Debug, Default)]
pub struct InputAccumulator {
    held: BTreeSet<Action>,
    analog_move: (f32, f32),
    pending_look: (f32, f32),
    pending_jump_press: bool,
    pending_interact_press: bool,
}

impl InputAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_action(&mut self, action: Action, pressed: bool) {
        if pressed {
            let newly = self.held.insert(action);
            if newly && action == Action::Jump {
                self.pending_jump_press = true;
            }
            if newly && action == Action::Interact {
                self.pending_interact_press = true;
            }
        } else {
            self.held.remove(&action);
        }
    }

    pub fn set_analog_move(&mut self, x: f32, z: f32) {
        self.analog_move = (
            if x.is_finite() {
                x.clamp(-1.0, 1.0)
            } else {
                0.0
            },
            if z.is_finite() {
                z.clamp(-1.0, 1.0)
            } else {
                0.0
            },
        );
    }

    pub fn add_look_delta(&mut self, yaw_rad: f32, pitch_rad: f32) {
        if yaw_rad.is_finite() {
            self.pending_look.0 += yaw_rad;
        }
        if pitch_rad.is_finite() {
            self.pending_look.1 += pitch_rad;
        }
    }

    pub fn clear(&mut self) {
        self.held.clear();
        self.analog_move = (0.0, 0.0);
        self.pending_look = (0.0, 0.0);
        self.pending_jump_press = false;
        self.pending_interact_press = false;
    }

    /// Consumes accumulated deltas and edge-triggered presses for one fixed tick.
    pub fn sample_tick(&mut self) -> InputState {
        let mut mx = self.analog_move.0;
        let mut mz = self.analog_move.1;
        if self.held.contains(&Action::MoveRight) {
            mx += 1.0;
        }
        if self.held.contains(&Action::MoveLeft) {
            mx -= 1.0;
        }
        if self.held.contains(&Action::MoveForward) {
            mz += 1.0;
        }
        if self.held.contains(&Action::MoveBackward) {
            mz -= 1.0;
        }
        let state = InputState {
            move_x: mx.clamp(-1.0, 1.0),
            move_z: mz.clamp(-1.0, 1.0),
            look_yaw_delta: self.pending_look.0,
            look_pitch_delta: self.pending_look.1,
            jump_held: self.held.contains(&Action::Jump),
            jump_just_pressed: self.pending_jump_press,
            sprint: self.held.contains(&Action::Sprint),
            crouch: self.held.contains(&Action::Crouch),
            interact_just_pressed: self.pending_interact_press,
        };
        self.pending_look = (0.0, 0.0);
        self.pending_jump_press = false;
        self.pending_interact_press = false;
        state
    }
}
