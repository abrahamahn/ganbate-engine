//! Open-world dynamic physics props, trigger volumes, and data-driven architectural landmark
//! builders (`StageWorld` entities rendered automatically on GPU by `StageRendererBridge`).

use std::collections::BTreeMap;

use ganbate_core::json::Value;

use crate::math::Vec3;
use crate::stage::{LocalTransform, StageWorld};
use crate::terrain::TerrainField;

/// Collider + visual primitive shape for dynamically spawned rigid-body props.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DynamicPropShape {
    Box { half_extents: Vec3 },
    Sphere { radius: f32 },
}

/// Spherical spatial trigger volume evaluated deterministically on each fixed tick.
#[derive(Clone, Debug, PartialEq)]
pub struct TriggerVolume {
    pub id: String,
    pub label: String,
    pub center: Vec3,
    pub radius: f32,
    pub inside: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriggerEventKind {
    Entered,
    Exited,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TriggerEvent {
    pub id: String,
    pub label: String,
    pub kind: TriggerEventKind,
}

/// Builds a canonical `"primitive"` entity component recognized by `StageRendererBridge`.
/// `material`: `"matte"` | `"wood"` | `"metal"` | `"emissive"`.
pub fn make_primitive_component(
    kind: &str,
    color_rgba: [f32; 4],
    material: &str,
) -> BTreeMap<String, Value> {
    let prim = Value::Object(BTreeMap::from([
        ("kind".to_string(), Value::String(kind.to_string())),
        (
            "color".to_string(),
            Value::Array(
                color_rgba
                    .into_iter()
                    .map(|c| Value::Number(f64::from(c)))
                    .collect(),
            ),
        ),
        ("material".to_string(), Value::String(material.to_string())),
    ]));
    BTreeMap::from([("primitive".to_string(), prim)])
}

/// Populates the coastal open-world island with pure-data architectural landmarks on `stage`:
/// - Vermilion Shrine Archway framing the northern courtyard approach
/// - Four glowing stone courtyard lanterns
/// - Timber harbor pier & glowing dock beacon extending over the southern lagoon
/// - Highland stone overlook pavilion with glowing brazier
///
/// Returns the number of entities created and a list of suggested [`TriggerVolume`]s.
pub fn populate_island_landmarks(
    stage: &mut StageWorld,
    terrain: &TerrainField,
) -> (usize, Vec<TriggerVolume>) {
    let mut count = 0usize;
    let mut put = |id: &str,
                   name: &str,
                   pos: Vec3,
                   rot: Vec3,
                   scale: Vec3,
                   kind: &str,
                   color: [f32; 4],
                   mat: &str| {
        stage.upsert_entity(
            id,
            name,
            None,
            LocalTransform {
                translation: pos,
                rotation_deg: rot,
                scale,
            },
            make_primitive_component(kind, color, mat),
        );
        count += 1;
    };

    // 1. Courtyard Vermilion Shrine Gate (z = -12 m)
    let gate_z = -12.0;
    let gate_y = terrain.height_at(0.0, gate_z);
    let vermilion = [0.78, 0.19, 0.14, 1.0];
    let dark_roof = [0.16, 0.17, 0.21, 1.0];
    put(
        "shrine_pillar_l",
        "Shrine Pillar Left",
        [-2.8, gate_y, gate_z],
        [0.0; 3],
        [0.42, 4.6, 0.42],
        "cylinder",
        vermilion,
        "wood",
    );
    put(
        "shrine_pillar_r",
        "Shrine Pillar Right",
        [2.8, gate_y, gate_z],
        [0.0; 3],
        [0.42, 4.6, 0.42],
        "cylinder",
        vermilion,
        "wood",
    );
    put(
        "shrine_lintel_lower",
        "Shrine Lower Lintel",
        [0.0, gate_y + 3.65, gate_z],
        [0.0; 3],
        [7.2, 0.36, 0.45],
        "box",
        vermilion,
        "wood",
    );
    put(
        "shrine_lintel_top",
        "Shrine Upper Beam",
        [0.0, gate_y + 4.55, gate_z],
        [0.0; 3],
        [8.4, 0.48, 0.72],
        "box",
        dark_roof,
        "matte",
    );

    // 2. Four warm glowing stone lanterns framing the central courtyard plaza
    let lantern_coords = [(-6.2, -5.5), (6.2, -5.5), (-6.2, 5.5), (6.2, 5.5)];
    for (idx, (lx, lz)) in lantern_coords.iter().enumerate() {
        let ly = terrain.height_at(*lx, *lz);
        put(
            &format!("courtyard_lantern_base_{idx}"),
            "Stone Lantern Base",
            [*lx, ly + 0.65, *lz],
            [0.0; 3],
            [0.52, 1.3, 0.52],
            "box",
            [0.58, 0.56, 0.53, 1.0],
            "matte",
        );
        put(
            &format!("courtyard_lantern_glow_{idx}"),
            "Stone Lantern Core",
            [*lx, ly + 1.55, *lz],
            [0.0; 3],
            [0.36, 0.42, 0.36],
            "box",
            [1.0, 0.78, 0.36, 1.0],
            "emissive",
        );
        put(
            &format!("courtyard_lantern_cap_{idx}"),
            "Stone Lantern Cap",
            [*lx, ly + 1.92, *lz],
            [0.0; 3],
            [0.78, 0.24, 0.78],
            "box",
            dark_roof,
            "matte",
        );
    }

    // 3. Southern Harbor Timber Pier extending from the sandy shoreline out over the deep lagoon (+Z)
    let pier_x = 12.0;
    let pier_y = (terrain.sea_level_y + 0.92).max(0.92);
    let mut shore_z = 26.0f32;
    let mut z_scan = 18.0f32;
    while z_scan <= 56.0 {
        if terrain.height_at(pier_x, z_scan) <= terrain.sea_level_y + 0.45 {
            shore_z = z_scan;
            break;
        }
        z_scan += 1.0;
    }
    let pier_center_z = shore_z + 8.5;
    let timber = [0.42, 0.29, 0.18, 1.0];
    put(
        "harbor_pier_deck",
        "Harbor Pier Deck",
        [pier_x, pier_y, pier_center_z],
        [0.0; 3],
        [4.2, 0.28, 18.0],
        "box",
        timber,
        "wood",
    );
    for (i, dz) in [-6.5f32, 0.0, 7.0].iter().enumerate() {
        let pz = pier_center_z + *dz;
        for (side, dx) in [("l", -1.85f32), ("r", 1.85f32)] {
            put(
                &format!("harbor_post_{i}_{side}"),
                "Harbor Pier Post",
                [pier_x + dx, pier_y - 2.2, pz],
                [0.0; 3],
                [0.24, 3.3, 0.24],
                "cylinder",
                timber,
                "wood",
            );
        }
    }
    put(
        "harbor_beacon_lamp",
        "Harbor Beacon",
        [pier_x + 1.85, pier_y + 1.35, pier_center_z + 7.5],
        [0.0; 3],
        [0.34, 0.34, 0.34],
        "sphere",
        [1.0, 0.84, 0.46, 1.0],
        "emissive",
    );

    // 4. Stepped stone courtyard plinths & highland overlook cairn
    let hill_x = -18.0;
    let hill_z = -24.0;
    let hill_y = terrain.height_at(hill_x, hill_z);
    put(
        "overlook_monolith",
        "Overlook Monolith",
        [hill_x, hill_y + 1.4, hill_z],
        [0.0, 22.0, 0.0],
        [1.1, 2.8, 0.8],
        "box",
        [0.52, 0.54, 0.58, 1.0],
        "matte",
    );
    put(
        "overlook_brazier",
        "Overlook Brazier",
        [hill_x, hill_y + 3.0, hill_z],
        [0.0; 3],
        [0.45, 0.45, 0.45],
        "sphere",
        [1.0, 0.65, 0.25, 1.0],
        "emissive",
    );

    // 4b. Courtyard Waystone plinth flanking the northern promenade (`x = 2.4, z = -5.8 m`)
    let ws_x = 2.4;
    let ws_z = -5.8;
    let ws_y = terrain.height_at(ws_x, ws_z);
    put(
        "courtyard_waystone_base",
        "Courtyard Waystone Plinth",
        [ws_x, ws_y + 0.55, ws_z],
        [0.0; 3],
        [0.72, 1.1, 0.72],
        "box",
        [0.36, 0.37, 0.40, 1.0],
        "matte",
    );
    put(
        "courtyard_waystone_orb",
        "Courtyard Waystone Beacon",
        [ws_x, ws_y + 1.38, ws_z],
        [0.0; 3],
        [0.32, 0.32, 0.32],
        "sphere",
        [0.45, 0.88, 1.0, 1.0],
        "emissive",
    );

    stage.recompute_world_matrices();

    let triggers = vec![
        TriggerVolume {
            id: "courtyard_waystone".into(),
            label: "Courtyard Waystone".into(),
            center: [1.6, ws_y + 1.0, ws_z],
            radius: 4.2,
            inside: false,
        },
        TriggerVolume {
            id: "shrine_gate".into(),
            label: "Shrine Archway".into(),
            center: [0.0, gate_y + 1.0, gate_z],
            radius: 4.5,
            inside: false,
        },
        TriggerVolume {
            id: "harbor_pier".into(),
            label: "Harbor Pier".into(),
            center: [pier_x, pier_y + 0.8, pier_center_z],
            radius: 6.5,
            inside: false,
        },
        TriggerVolume {
            id: "overlook_monolith".into(),
            label: "Highland Overlook".into(),
            center: [hill_x, hill_y + 1.0, hill_z],
            radius: 5.5,
            inside: false,
        },
    ];

    (count, triggers)
}
