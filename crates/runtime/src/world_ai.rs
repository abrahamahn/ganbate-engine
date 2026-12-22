//! Deterministic pure-Rust open-world ambient AI & autonomous patrol agents (`WorldAiSystem`).
//!
//! Drives terrain-following courtyard lantern wisps and banking coastal seabirds directly on
//! `StageWorld` entities on the fixed `160 Hz` simulation clock — identical across native
//! x86_64/arm64 and WebAssembly, automatically rendered on GPU by `StageRendererBridge`.

use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};

use ganbate_core::json::Value;

use crate::math::Vec3;
use crate::stage::{LocalTransform, StageWorld};
use crate::terrain::TerrainField;
use crate::world_props::make_primitive_component;

/// Evaluated pose of a terrain-following autonomous NPC patrol walker for GPU-skinned rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct NpcWalkerPose {
    pub id: String,
    pub feet: Vec3,
    pub yaw_rad: f32,
    pub speed_m_s: f32,
    pub walk_time_s: f32,
    pub palette: u8,
}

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
    /// Grounded humanoid patrol explorer traversing a closed terrain waypoint circuit.
    PatrolWalker {
        waypoints: Vec<[f32; 2]>,
        speed_m_s: f32,
        phase: f32,
        palette: u8,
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

    /// Spawns 3 deterministic terrain-following autonomous patrol walkers rendered as 16-joint
    /// GPU-skinned explorer avatars in distinct field palettes. Opt-in so canonical parity hashes
    /// remain unchanged when walkers are not requested.
    pub fn populate_island_walkers(
        &mut self,
        stage: &mut StageWorld,
        terrain: &TerrainField,
    ) -> usize {
        self.agents
            .retain(|a| !matches!(a.kind, WorldAgentKind::PatrolWalker { .. }));
        let routes = [
            (
                "npc_scout_courtyard",
                "Courtyard Scout",
                &[[-4.5, -4.5], [5.5, -6.5], [6.5, 4.0], [-5.0, 3.5]][..],
                2.15_f32,
                0.0_f32,
                0_u8,
            ),
            (
                "npc_surveyor_ridge",
                "Ridge Surveyor",
                &[[-6.0, -10.5], [2.5, -16.5], [10.0, -12.0], [3.0, -7.0]][..],
                1.95_f32,
                0.33_f32,
                1_u8,
            ),
            (
                "npc_keeper_harbor",
                "Harbor Keeper",
                &[[-8.0, 6.0], [0.5, 11.5], [8.5, 7.0], [2.0, 2.5]][..],
                1.80_f32,
                0.66_f32,
                2_u8,
            ),
        ];
        for (id, label, pts, speed_m_s, phase, palette) in routes {
            let waypoints = pts.to_vec();
            let start = waypoints[0];
            let y = terrain.height_at(start[0], start[1]);
            self.agents.push(WorldAgent {
                id: id.into(),
                label: label.into(),
                kind: WorldAgentKind::PatrolWalker {
                    waypoints,
                    speed_m_s,
                    phase,
                    palette,
                },
            });
            let mut comps = BTreeMap::new();
            comps.insert(
                "npc_walker".to_string(),
                Value::Object(BTreeMap::from([(
                    "palette".to_string(),
                    Value::Number(f64::from(palette)),
                )])),
            );
            stage.upsert_entity(
                id,
                label,
                None,
                LocalTransform {
                    translation: [start[0], y, start[1]],
                    rotation_deg: [0.0; 3],
                    scale: [1.0, 1.0, 1.0],
                },
                comps,
            );
        }
        self.step(0.0, stage, Some(terrain));
        3
    }

    /// Evaluates current terrain-grounded poses for all active autonomous NPC patrol walkers.
    pub fn walker_poses(
        &self,
        sim_time_s: f32,
        terrain: Option<&TerrainField>,
    ) -> Vec<NpcWalkerPose> {
        let mut out = Vec::new();
        for agent in &self.agents {
            if let WorldAgentKind::PatrolWalker {
                waypoints,
                speed_m_s,
                phase,
                palette,
            } = &agent.kind
                && let Some((wx, wz, yaw_rad)) =
                    sample_closed_patrol(waypoints, *speed_m_s, *phase, sim_time_s)
            {
                let wy = terrain.map_or(0.0, |t| t.height_at(wx, wz));
                out.push(NpcWalkerPose {
                    id: agent.id.clone(),
                    feet: [wx, wy, wz],
                    yaw_rad,
                    speed_m_s: *speed_m_s,
                    walk_time_s: sim_time_s * (*speed_m_s / 2.0) + *phase * 3.0,
                    palette: *palette,
                });
            }
        }
        out
    }

    /// Evaluates deterministic closed-form steering/orbit poses at `sim_time_s` and updates `stage`.
    pub fn step(&self, sim_time_s: f32, stage: &mut StageWorld, terrain: Option<&TerrainField>) {
        if self.agents.is_empty() {
            return;
        }
        for agent in &self.agents {
            match &agent.kind {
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
                    let bank_deg = if *angular_speed >= 0.0 { 16.0 } else { -16.0 };
                    let flap_y = (sim_time_s * 4.5 + phase).sin() * 0.28;
                    let ground_y = terrain.map_or(0.0, |t| t.height_at(wx, wz));
                    let wy = (ground_y + 6.0).max(*altitude_m) + flap_y;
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
                WorldAgentKind::PatrolWalker {
                    waypoints,
                    speed_m_s,
                    phase,
                    ..
                } => {
                    if let Some((wx, wz, yaw_rad)) =
                        sample_closed_patrol(waypoints, *speed_m_s, *phase, sim_time_s)
                    {
                        let ground_y = terrain.map_or(0.0, |t| t.height_at(wx, wz));
                        stage.set_local_transform(
                            &agent.id,
                            LocalTransform {
                                translation: [wx, ground_y, wz],
                                rotation_deg: [0.0, yaw_rad.to_degrees(), 0.0],
                                scale: [1.0, 1.0, 1.0],
                            },
                        );
                    }
                }
            }
        }
    }
}

fn sample_closed_patrol(
    waypoints: &[[f32; 2]],
    speed_m_s: f32,
    phase: f32,
    sim_time_s: f32,
) -> Option<(f32, f32, f32)> {
    let n = waypoints.len();
    if n < 2 {
        return None;
    }
    let mut seg_lens = Vec::with_capacity(n);
    let mut total_len = 0.0_f32;
    for i in 0..n {
        let a = waypoints[i];
        let b = waypoints[(i + 1) % n];
        let len = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-4);
        seg_lens.push(len);
        total_len += len;
    }
    if total_len <= 1e-4 {
        return None;
    }
    let mut dist = (phase * total_len + sim_time_s * speed_m_s.max(0.1)).rem_euclid(total_len);
    for (i, &len) in seg_lens.iter().enumerate() {
        if dist <= len || i + 1 == n {
            let t = (dist / len).clamp(0.0, 1.0);
            let a = waypoints[i];
            let b = waypoints[(i + 1) % n];
            let wx = a[0] + (b[0] - a[0]) * t;
            let wz = a[1] + (b[1] - a[1]) * t;
            let dx = b[0] - a[0];
            let dz = b[1] - a[1];
            // Explorer avatar faces `-Z` at yaw 0, so facing `(dx, dz)` uses `atan2(-dx, -dz)`.
            let yaw_rad = (-dx).atan2(-dz);
            return Some((wx, wz, yaw_rad));
        }
        dist -= len;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patrol_walkers_follow_terrain_and_advance_deterministically() {
        let terrain = TerrainField::generate_coastal_island(33, 33, 4.0, 2026).unwrap();
        let mut stage = StageWorld::new();
        let mut ai = WorldAiSystem::new();
        assert_eq!(ai.populate_island_walkers(&mut stage, &terrain), 3);
        let p0 = ai.walker_poses(0.0, Some(&terrain));
        let p1 = ai.walker_poses(2.5, Some(&terrain));
        assert_eq!(p0.len(), 3);
        assert_eq!(p1.len(), 3);
        for (a, b) in p0.iter().zip(p1.iter()) {
            let moved = (b.feet[0] - a.feet[0]).hypot(b.feet[2] - a.feet[2]);
            assert!(moved > 1.0, "walker {} should advance over 2.5s", a.id);
            let expected_y = terrain.height_at(b.feet[0], b.feet[2]);
            assert!((b.feet[1] - expected_y).abs() < 1e-4);
        }
    }
}
