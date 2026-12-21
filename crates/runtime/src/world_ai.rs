//! Deterministic pure-Rust open-world ambient AI & autonomous patrol agents (`WorldAiSystem`).
//!
//! Drives terrain-following courtyard lantern wisps and banking coastal seabirds directly on
//! `StageWorld` entities on the fixed `160 Hz` simulation clock — identical across native
//! x86_64/arm64 and WebAssembly, automatically rendered on GPU by `StageRendererBridge`.

use std::f32::consts::{PI, TAU};

use crate::math::Vec3;
use crate::stage::{LocalTransform, StageWorld};
use crate::terrain::TerrainField;
use crate::world_props::make_primitive_component;

/// Autonomous agent archetype simulated by [`WorldAiSystem`].
#[derive(Clone, Debug)]
pub enum WorldAgentKind {
    /// Soaring coastal seabird circling an aerial anchor with banked roll.
    CirclingBird {
        center: [f32; 2],
        radius_x: f32,
        radius_z: f32,
        altitude_m: f32,
        angular_speed: f32,
        phase: f32,
    },
    /// Terrain-following glowing lantern wisp patrolling a smooth closed loop.
    PatrolWisp {
        center: [f32; 2],
        radius: f32,
        hover_m: f32,
        angular_speed: f32,
        phase: f32,
    },
}

/// One deterministic autonomous entity tracked in [`WorldAiSystem`].
#[derive(Clone, Debug)]
pub struct WorldAgent {
    pub id: String,
    pub label: String,
    pub kind: WorldAgentKind,
}

/// Deterministic ambient wildlife & patrol controller for open-world stages.
#[derive(Clone, Debug, Default)]
pub struct WorldAiSystem {
    agents: Vec<WorldAgent>,
}

impl WorldAiSystem {
    pub fn new() -> Self {
        Self { agents: Vec::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.agents.is_empty()
    }

    pub fn len(&self) -> usize {
        self.agents.len()
    }

    /// Populates the coastal archipelago with 6 circling seabirds and 2 patrolling courtyard wisps.
    pub fn populate_coastal_island(
        &mut self,
        stage: &mut StageWorld,
        terrain: &TerrainField,
    ) -> usize {
        self.agents.clear();
        let birds = [
            (
                "ai_bird_0",
                "Harbor Gull 1",
                [8.0, 14.0],
                14.0,
                11.0,
                12.5,
                0.34,
                0.0,
            ),
            (
                "ai_bird_1",
                "Harbor Gull 2",
                [10.0, 18.0],
                17.0,
                13.0,
                14.0,
                0.28,
                1.4,
            ),
            (
                "ai_bird_2",
                "Cliff Tern 1",
                [-12.0, -18.0],
                16.0,
                12.0,
                16.5,
                -0.30,
                2.7,
            ),
            (
                "ai_bird_3",
                "Cliff Tern 2",
                [-8.0, -14.0],
                13.0,
                10.0,
                15.0,
                -0.36,
                4.1,
            ),
            (
                "ai_bird_4",
                "Lagoon Gull",
                [14.0, 26.0],
                12.0,
                9.0,
                10.5,
                0.40,
                5.2,
            ),
            (
                "ai_bird_5",
                "Courtyard Swift",
                [0.0, -4.0],
                15.0,
                15.0,
                13.5,
                0.32,
                0.9,
            ),
        ];
        for (id, label, center, rx, rz, alt, speed, phase) in birds {
            self.agents.push(WorldAgent {
                id: id.into(),
                label: label.into(),
                kind: WorldAgentKind::CirclingBird {
                    center,
                    radius_x: rx,
                    radius_z: rz,
                    altitude_m: alt,
                    angular_speed: speed,
                    phase,
                },
            });
            stage.upsert_entity(
                id,
                label,
                None,
                LocalTransform {
                    translation: [center[0] + rx, alt, center[1]],
                    rotation_deg: [0.0; 3],
                    scale: [1.35, 0.14, 0.42],
                },
                make_primitive_component("box", [0.90, 0.92, 0.95, 1.0], "matte"),
            );
        }

        let wisps = [
            (
                "ai_wisp_north",
                "Courtyard Lantern Wisp",
                [0.0, -8.5],
                4.8,
                1.9,
                0.52,
                0.0,
            ),
            (
                "ai_wisp_plaza",
                "Plaza Guide Wisp",
                [0.0, 0.5],
                6.4,
                1.7,
                -0.42,
                PI,
            ),
        ];
        for (id, label, center, radius, hover_m, speed, phase) in wisps {
            self.agents.push(WorldAgent {
                id: id.into(),
                label: label.into(),
                kind: WorldAgentKind::PatrolWisp {
                    center,
                    radius,
                    hover_m,
                    angular_speed: speed,
                    phase,
                },
            });
            let y = terrain.height_at(center[0] + radius, center[1]) + hover_m;
            stage.upsert_entity(
                id,
                label,
                None,
                LocalTransform {
                    translation: [center[0] + radius, y, center[1]],
                    rotation_deg: [0.0; 3],
                    scale: [0.28, 0.28, 0.28],
                },
                make_primitive_component("sphere", [1.0, 0.82, 0.42, 1.0], "emissive"),
            );
        }

        self.step(0.0, stage, Some(terrain));
        self.agents.len()
    }

    /// Evaluates deterministic closed-form steering/orbit poses at `sim_time_s` and updates `stage`.
    pub fn step(&self, sim_time_s: f32, stage: &mut StageWorld, terrain: Option<&TerrainField>) {
        if self.agents.is_empty() {
            return;
        }
        for agent in &self.agents {
            match agent.kind {
                WorldAgentKind::CirclingBird {
                    center,
                    radius_x,
                    radius_z,
                    altitude_m,
                    angular_speed,
                    phase,
                } => {
                    let a = (phase + sim_time_s * angular_speed).rem_euclid(TAU);
                    let (sa, ca) = a.sin_cos();
                    let wx = center[0] + radius_x * ca;
                    let wz = center[1] + radius_z * sa;
                    let vx = -radius_x * sa * angular_speed;
                    let vz = radius_z * ca * angular_speed;
                    let yaw_deg = vx.atan2(vz).to_degrees();
                    let bank_deg = if angular_speed >= 0.0 { 16.0 } else { -16.0 };
                    let flap_y = (sim_time_s * 4.5 + phase).sin() * 0.28;
                    let ground_y = terrain.map_or(0.0, |t| t.height_at(wx, wz));
                    let wy = (ground_y + 6.0).max(altitude_m) + flap_y;
                    stage.set_local_transform(
                        &agent.id,
                        LocalTransform {
                            translation: [wx, wy, wz],
                            rotation_deg: [flap_y * 10.0, yaw_deg, bank_deg],
                            scale: [1.35, 0.14, 0.42],
                        },
                    );
                }
                WorldAgentKind::PatrolWisp {
                    center,
                    radius,
                    hover_m,
                    angular_speed,
                    phase,
                } => {
                    let a = (phase + sim_time_s * angular_speed).rem_euclid(TAU);
                    let (sa, ca) = a.sin_cos();
                    let wx = center[0] + radius * ca;
                    let wz = center[1] + radius * sa;
                    let ground_y = terrain.map_or(2.0, |t| t.height_at(wx, wz));
                    let bob = (sim_time_s * 2.4 + phase).sin() * 0.22;
                    let pulse = 0.26 + (sim_time_s * 3.1 + phase).cos() * 0.03;
                    let pos: Vec3 = [wx, ground_y + hover_m + bob, wz];
                    stage.set_local_transform(
                        &agent.id,
                        LocalTransform {
                            translation: pos,
                            rotation_deg: [0.0, a.to_degrees(), 0.0],
                            scale: [pulse, pulse, pulse],
                        },
                    );
                }
            }
        }
    }
}
