//! Genre-neutral pure-Rust [`GamePlugin`] extension boundary (`ganbate-runtime::game_stage`).
//!
//! Allows any game — an open-world adventure, a deterministic robotics sandbox, or a multiplayer
//! table/card game — to plug cleanly into [`crate::StageRuntime`] without embedding game names or
//! game rules into `ganbate-engine`, and without needing a TypeScript 3D orchestration layer.

use ganbate_core::json::Value;

use crate::ui::UiNode;
use crate::{StageRuntime, StageTickReport};

/// High-level semantic command dispatched from a server protocol, native UI, or thin web HUD into
/// a pure-Rust [`GamePlugin`].
#[derive(Clone, Debug, PartialEq)]
pub struct GameCommand {
    pub kind: String,
    pub payload: Value,
}

/// Genre-neutral contract implemented by pure-Rust game crates running on [`StageRuntime`].
pub trait GamePlugin {
    /// Human-readable plugin identifier (e.g. `"open_world_archipelago"` or `"table_stage"`).
    fn plugin_id(&self) -> &'static str;

    /// Called once when mounted onto `runtime` to register prefabs, sequences, VFX, terrain, or
    /// initial camera/player state.
    fn on_mount(&mut self, runtime: &mut StageRuntime) -> Result<(), String>;

    /// Handles an authoritative server snapshot or player UI command (`GameCommand`).
    fn on_command(
        &mut self,
        runtime: &mut StageRuntime,
        command: &GameCommand,
    ) -> Result<(), String>;

    /// Optional per-tick hook invoked after `StageRuntime::step_fixed` completes.
    fn on_after_tick(&mut self, _runtime: &mut StageRuntime, _report: &StageTickReport) {}

    /// Builds an optional retained in-engine [`UiNode`] overlay tree for native/canvas presentation.
    fn build_ui(&self, _report: &StageTickReport) -> Option<UiNode> {
        None
    }
}

/// Host wrapper binding one [`GamePlugin`] to a [`StageRuntime`].
pub struct HostedGame<P: GamePlugin> {
    pub runtime: StageRuntime,
    pub plugin: P,
}

impl<P: GamePlugin> HostedGame<P> {
    pub fn mount(mut runtime: StageRuntime, mut plugin: P) -> Result<Self, String> {
        plugin.on_mount(&mut runtime)?;
        Ok(Self { runtime, plugin })
    }

    pub fn dispatch(&mut self, command: &GameCommand) -> Result<(), String> {
        self.plugin.on_command(&mut self.runtime, command)
    }

    pub fn step_fixed(&mut self, steps: u32) -> StageTickReport {
        let report = self.runtime.step_fixed(steps);
        self.plugin.on_after_tick(&mut self.runtime, &report);
        report
    }

    pub fn build_ui(&self, report: &StageTickReport) -> Option<UiNode> {
        self.plugin.build_ui(report)
    }
}
