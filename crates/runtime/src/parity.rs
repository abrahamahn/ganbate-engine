//! Canonical deterministic open-world verification scenario shared verbatim across native
//! `x86_64`/`arm64` binaries (`ganbate-player --verify-parity`) and browser `ganbate_web.wasm`
//! (`ganbate_stage_run_parity_scenario`).

use std::collections::BTreeMap;

use ganbate_core::json::{self, Value};
use ganbate_physics::character::CharacterSettings;

use crate::animgraph::SpringChain;
use crate::character::LocomotionConfig;
use crate::foliage::FoliageRule;
use crate::input::Action;
use crate::math::Vec3;
use crate::streaming::{StreamingConfig, WorldChunkManifest};
use crate::terrain::{SculptBrush, TerrainField};
use crate::world_props::DynamicPropShape;
use crate::{DEFAULT_FIXED_DT, StageRuntime};

/// Canonical deterministic summary produced by [`run_canonical_open_world_parity_scenario`].
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalParitySummary {
    pub total_steps: u64,
    pub state_hash: u64,
    pub physics_hash: Option<u64>,
    pub chunk_manifest_hash: u64,
    pub resident_chunks: usize,
    pub resident_chunk_bytes: usize,
    pub active_full_cells: usize,
    pub hlod_proxy_cells: usize,
    pub nav_waypoints: usize,
    pub landmarks_total: usize,
    pub physics_impacts: u64,
    pub player_feet: Vec3,
    pub camera_eye: Vec3,
}

impl CanonicalParitySummary {
    pub fn to_json_value(&self) -> Value {
        let mut map = BTreeMap::new();
        map.insert("total_steps".into(), Value::Number(self.total_steps as f64));
        map.insert(
            "state_hash".into(),
            Value::String(format!("{:016x}", self.state_hash)),
        );
        map.insert(
            "physics_hash".into(),
            match self.physics_hash {
                Some(h) => Value::String(format!("{h:016x}")),
                None => Value::Null,
            },
        );
        map.insert(
            "chunk_manifest_hash".into(),
            Value::String(format!("{:016x}", self.chunk_manifest_hash)),
        );
        map.insert(
            "resident_chunks".into(),
            Value::Number(self.resident_chunks as f64),
        );
        map.insert(
            "resident_chunk_bytes".into(),
            Value::Number(self.resident_chunk_bytes as f64),
        );
        map.insert(
            "active_full_cells".into(),
            Value::Number(self.active_full_cells as f64),
        );
        map.insert(
            "hlod_proxy_cells".into(),
            Value::Number(self.hlod_proxy_cells as f64),
        );
        map.insert(
            "nav_waypoints".into(),
            Value::Number(self.nav_waypoints as f64),
        );
        map.insert(
            "landmarks_total".into(),
            Value::Number(self.landmarks_total as f64),
        );
        map.insert(
            "physics_impacts".into(),
            Value::Number(self.physics_impacts as f64),
        );
        map.insert(
            "player_feet".into(),
            Value::Array(
                self.player_feet
                    .into_iter()
                    .map(|v| Value::Number(f64::from(v)))
                    .collect(),
            ),
        );
        map.insert(
            "camera_eye".into(),
            Value::Array(
                self.camera_eye
                    .into_iter()
                    .map(|v| Value::Number(f64::from(v)))
                    .collect(),
            ),
        );
        Value::Object(map)
    }

    pub fn to_json_compact(&self) -> Result<String, String> {
        json::to_compact(&self.to_json_value())
    }
}

/// Executes one deterministic multi-system open-world workload at fixed `160 Hz` covering:
/// procedural heightfield island, 4 biome foliage rules, cooked `.gbew` chunk manifest streaming,
/// live terrain sculpting, dynamic boulder & buoyant ocean crate, A* terrain navigation,
/// third-person sprint/jump locomotion, Verlet wind scarf, and cinematic landmark camera tour.
pub fn run_canonical_open_world_parity_scenario() -> Result<CanonicalParitySummary, String> {
    let mut stage = StageRuntime::new(DEFAULT_FIXED_DT);
    let terrain = TerrainField::generate_coastal_island(65, 65, 4.0, 2026)?;
    let manifest = WorldChunkManifest::from_terrain_grid("coastal_island", &terrain, 64.0, -2, 2);
    let rules = vec![
        FoliageRule::coastal_cherry_tree(),
        FoliageRule::meadow_grass_tuft(),
        FoliageRule::coastal_boulder(),
        FoliageRule::highland_lantern_stone(),
    ];
    stage.attach_open_world_terrain(terrain, rules, StreamingConfig::default(), 2026)?;
    let initial_diff = stage.attach_chunk_manifest(manifest, 8 * 1024 * 1024);
    for req in initial_diff.load.iter().take(6) {
        let h = u64::from_str_radix(&req.content_hash, 16).unwrap_or(0);
        stage.mark_chunk_loaded(
            req.coord.cx,
            req.coord.cz,
            req.tier,
            req.byte_length as usize,
            h,
        );
    }

    let _ = stage.populate_island_landmarks()?;
    stage.spawn_player(
        "player",
        [0.0, 2.35, 0.0],
        CharacterSettings::default(),
        LocomotionConfig::default(),
    );
    stage.anim_graph_mut().add_spring_chain(SpringChain::new(
        "traveler_scarf",
        [0.0, 3.8, 0.0],
        3,
        0.18,
        24.0,
        0.12,
    ));
    stage.set_environment(17.5, 0.5, "mist", 0.35)?;

    // 1. Settle player on plateau & sculpt a ridge live.
    let _ = stage.step_fixed(32);
    let _ = stage.sculpt_terrain(SculptBrush::Raise, 18.0, -14.0, 10.0, 3.5)?;

    // 2. Spawn dynamic 160 Hz stone boulder + buoyant wooden crate in coastal lagoon.
    stage.spawn_dynamic_prop(
        "parity_boulder",
        DynamicPropShape::Sphere { radius: 0.55 },
        [2.5, 6.5, -3.0],
        [0.54, 0.52, 0.49, 1.0],
        "matte",
    )?;
    stage.spawn_dynamic_prop(
        "parity_crate",
        DynamicPropShape::Box {
            half_extents: [0.45, 0.45, 0.45],
        },
        [12.0, 3.0, 44.0],
        [0.62, 0.44, 0.28, 1.0],
        "wood",
    )?;

    // 3. Compute slope/water-aware A* route to the highland overlook.
    let nav = stage.guide_to_landmark("overlook_monolith")?;

    // 4. Sprint forward, look slightly right, and jump.
    stage.set_action(Action::MoveForward, true);
    stage.set_action(Action::Sprint, true);
    stage.add_look_delta(0.18, -0.05);
    let _ = stage.step_fixed(48);
    stage.set_action(Action::Jump, true);
    let _ = stage.step_fixed(16);
    stage.set_action(Action::Jump, false);
    stage.set_action(Action::MoveForward, false);
    stage.set_action(Action::Sprint, false);

    // 5. Run a deterministic slice of the cinematic landmark camera tour & reconcile chunks.
    let _ = stage.start_landmark_camera_tour(6.0)?;
    let final_report = stage.step_fixed(32);

    let (manifest_hash, resident_chunks, resident_chunk_bytes) = stage
        .chunk_loader()
        .map_or((0, 0, 0), |l| {
            (
                l.manifest().manifest_hash,
                l.resident_chunks().len(),
                l.resident_bytes(),
            )
        });
    let (active_full_cells, hlod_proxy_cells) = final_report
        .streaming
        .map_or((0, 0), |s| (s.active_full_cells, s.hlod_proxy_cells));

    Ok(CanonicalParitySummary {
        total_steps: final_report.total_steps,
        state_hash: final_report.state_hash,
        physics_hash: final_report.physics_hash,
        chunk_manifest_hash: manifest_hash,
        resident_chunks,
        resident_chunk_bytes,
        active_full_cells,
        hlod_proxy_cells,
        nav_waypoints: nav.waypoints.len(),
        landmarks_total: final_report.landmarks.as_ref().map_or(0, |l| l.total),
        physics_impacts: final_report.physics_impacts,
        player_feet: final_report
            .character
            .map_or([0.0; 3], |c| c.feet_position),
        camera_eye: final_report.camera.eye,
    })
}
