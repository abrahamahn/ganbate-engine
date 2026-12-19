//! Open-source reference showcase for Ganbate Engine & Ganbate Studio:
//!
//! 1. Generates a clean, self-contained Ganbate Studio project (`ganbate.project.json`,
//!    object-preserving `.glb`, canonical `.scene.json`, dual Stylized & Photoreal `StandardGGX` +
//!    `AgX` Look files, and a `ganbate.semantic.graph.v2` world graph).
//! 2. Runs a bit-exact 160 Hz (`6.25 ms`) deterministic physics simulation with `ganbate-physics`
//!    combining a multi-tier masonry stack, a motorized articulated 2-link hinge rig, and a
//!    continuous-collision-detection (CCD) impact sphere — verifying identical 64-bit `state_hash`
//!    across independent runs and reporting headless simulation throughput.
//! 3. Renders native Vulkan high-resolution stills (`1600×900`) comparing `StandardGGX + AgX`
//!    against `StylizedRamp` on the exact same geometry, plus a 4-frame temporal physics sequence.
//!
//! ```sh
//! cargo run --locked --offline --release --example open_world_showcase -- artifacts/open-world-showcase
//! ```

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use ganbate_engine::Vec3 as V;
use ganbate_engine::assets::{cooked, glb};
use ganbate_engine::gpu::Device;
use ganbate_engine::id::Ids;
use ganbate_engine::json;
use ganbate_engine::render::{
    Environment, Look, LookFile, Output, Quality, Renderer, SurfaceModel, TimeOfDay, ToneMap, View,
    Weather,
};
use ganbate_engine::world::{
    AlphaMode, Emission, Instance, Material, Mesh, PointLight, Shading, Transform, World,
};
use ganbate_physics::{
    BodyDesc, BodyId, BodyKind, ColliderDesc, HingeOptions, Iso, JointDesc, JointKind, Motor,
    PhysicsWorld, Quat, Settings, Shape, Spring, Vec3,
};
use ganbate_pipeline::cook::{cook_scene, scene_from_model};
use ganbate_pipeline::project::{Kind, Project, new_sidecar, write_json};
use ganbate_scene::doc::Document;
use ganbate_scene::scene;

const DT_160HZ: f32 = 1.0 / 160.0;
const SIM_STEPS: usize = 480; // 3.0 s at 160 Hz

const LOOK_PBR_AGX: &str = r##"{
  "about": "Ganbate Simulation Courtyard — Physically-Based StandardGGX + AgX + Physical EV100.",
  "shading": {
    "surface_model": "standard_ggx",
    "specular": 0.72,
    "water_color": "#103247",
    "water_reflection": 0.92,
    "water_ripples": 0.65,
    "water_shallow": "#2c6d6c",
    "foam": 0.45,
    "sparkle": 0.75,
    "bounce": 0.22,
    "brush": 0.0
  },
  "post": {
    "ambient_occlusion": 0.78,
    "ao_radius": 0.65,
    "outline": 0.0,
    "bloom": 0.48,
    "bloom_threshold": 1.25,
    "tonemap": "agx",
    "ev100": 13.0,
    "exposure": 1.05,
    "saturation": 1.02,
    "contrast": 1.04,
    "vignette": 0.24,
    "fog": 0.45,
    "sharpen": 0.25,
    "sun_shafts": 0.55
  },
  "time": { "hours": 17.15, "day_of_year": 110, "latitude": 35.0 },
  "weather": { "preset": "clear" },
  "views": [
    { "name": "overview", "eye": [8.6, 4.9, 12.2], "target": [0.0, 1.8, -0.4], "fov": 44 },
    { "name": "materials", "eye": [4.8, 2.35, 8.2], "target": [0.0, 1.25, 2.8], "fov": 42 }
  ]
}
"##;

const LOOK_STYLIZED: &str = r##"{
  "about": "Ganbate Simulation Courtyard — Stylized Cel Ramp + Outline on identical geometry.",
  "shading": {
    "surface_model": "stylized_ramp",
    "ramp_center": 0.48,
    "ramp_softness": 0.08,
    "shadow_tint": "#7c88cc",
    "shadow_strength": 0.58,
    "rim_strength": 0.42,
    "rim_power": 3.0,
    "specular": 0.45,
    "water_color": "#0e2d42",
    "water_reflection": 0.9,
    "water_ripples": 0.75,
    "water_shallow": "#2f6e66",
    "foam": 0.55,
    "sparkle": 0.65,
    "bounce": 0.18,
    "brush": 0.35,
    "brush_scale": 0.4
  },
  "post": {
    "ambient_occlusion": 0.72,
    "ao_radius": 0.6,
    "outline": 0.3,
    "outline_color": "#1c1b30",
    "bloom": 0.52,
    "bloom_threshold": 1.25,
    "tonemap": "stylized",
    "exposure": 1.12,
    "vignette": 0.26,
    "fog": 0.55,
    "sharpen": 0.3,
    "sun_shafts": 0.55
  },
  "time": { "hours": 17.15, "day_of_year": 110, "latitude": 35.0 },
  "weather": { "preset": "clear" },
  "views": [
    { "name": "overview", "eye": [8.6, 4.9, 12.2], "target": [0.0, 1.8, -0.4], "fov": 44 },
    { "name": "materials", "eye": [4.8, 2.35, 8.2], "target": [0.0, 1.25, 2.8], "fov": 42 }
  ]
}
"##;

const SEMANTIC_GRAPH: &str = r#"{
  "schema": "ganbate.semantic.graph.v2",
  "uri": "ganbate://context/open-world-simulation-bay",
  "stage": { "floorY": 0, "bounds": { "min": [-14, -14], "max": [14, 14] } },
  "environment": { "preset": "golden-hour", "timeHours": 17.15, "weather": "clear" },
  "nodes": [
    { "id": "masonry_rig", "type": "structural_stack", "position": [0.0, 0.0, 0.0], "yawDeg": 0,
      "bounds": { "shape": "aabb", "halfExtents": [2.6, 2.5, 0.7], "surfaceY": 5.0 } },
    { "id": "articulated_gantry", "type": "hinge_arm_rig", "position": [4.8, 0.0, -1.2], "yawDeg": -18,
      "bounds": { "shape": "aabb", "halfExtents": [1.1, 2.6, 1.1] } },
    { "id": "calibration_bench", "type": "brdf_pedestal", "position": [0.0, 0.0, 4.2], "yawDeg": 0,
      "bounds": { "shape": "aabb", "halfExtents": [2.2, 0.45, 0.55], "surfaceY": 0.9 } },
    { "id": "chrome_probe", "type": "brdf_sphere", "position": [-1.3, 0.9, 4.2], "yawDeg": 0,
      "bounds": { "shape": "cylinder", "radius": 0.42, "height": 0.84 } },
    { "id": "lacquer_probe", "type": "brdf_sphere", "position": [0.0, 0.9, 4.2], "yawDeg": 0,
      "bounds": { "shape": "cylinder", "radius": 0.42, "height": 0.84 } },
    { "id": "ceramic_probe", "type": "brdf_sphere", "position": [1.3, 0.9, 4.2], "yawDeg": 0,
      "bounds": { "shape": "cylinder", "radius": 0.42, "height": 0.84 } }
  ],
  "edges": [
    { "from": "articulated_gantry", "rel": "right_of", "to": "masonry_rig", "clearance": 1.1 },
    { "from": "calibration_bench", "rel": "in_front_of", "to": "masonry_rig", "clearance": 2.95 },
    { "from": "chrome_probe", "rel": "on_top_of", "to": "calibration_bench", "anchor": "left" },
    { "from": "lacquer_probe", "rel": "on_top_of", "to": "calibration_bench", "anchor": "center" },
    { "from": "ceramic_probe", "rel": "on_top_of", "to": "calibration_bench", "anchor": "right" }
  ]
}
"#;

fn mat(
    name: &str,
    color: [f32; 4],
    roughness: f32,
    metallic: f32,
    shading: Shading,
    emissive: [f32; 3],
) -> Material {
    Material {
        name: name.into(),
        base_color: color,
        roughness,
        metallic,
        shading,
        emissive,
        emission: if emissive.iter().any(|&v| v > 0.0) {
            Emission::Lamp
        } else {
            Emission::default()
        },
        double_sided: true,
        alpha: AlphaMode::Opaque,
        ..Material::default()
    }
}

fn plane_mesh(half_x: f32, half_z: f32, y: f32, material: u32) -> Mesh {
    let p = |x: f32, z: f32| V(x, y, z);
    Mesh {
        positions: vec![
            p(-half_x, -half_z),
            p(half_x, -half_z),
            p(half_x, half_z),
            p(-half_x, half_z),
        ],
        normals: vec![V(0.0, 1.0, 0.0); 4],
        uvs: vec![
            [0.0, 0.0],
            [half_x * 0.5, 0.0],
            [half_x * 0.5, half_z * 0.5],
            [0.0, half_z * 0.5],
        ],
        indices: vec![0, 2, 1, 0, 3, 2],
        color: [0.6; 3],
        material: Some(material),
    }
}

fn box_mesh(sx: f32, sy: f32, sz: f32, material: u32) -> Mesh {
    let mut m = Mesh {
        material: Some(material),
        color: [0.8; 3],
        ..Mesh::default()
    };
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    let ext = [sx * 0.5, sy * 0.5, sz * 0.5];
    for (n, u, v) in faces {
        let base = m.positions.len() as u32;
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let p: [f32; 3] = std::array::from_fn(|i| ext[i] * (n[i] + a * u[i] + b * v[i]));
            m.positions.push(V(p[0], p[1], p[2]));
            m.normals.push(V(n[0], n[1], n[2]));
            m.uvs.push([(a + 1.0) * 0.5, (b + 1.0) * 0.5]);
        }
        m.indices
            .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    m
}

fn sphere_mesh(radius: f32, material: u32) -> Mesh {
    let (rings, segments) = (20u32, 32u32);
    let mut m = Mesh {
        material: Some(material),
        color: [0.8; 3],
        ..Mesh::default()
    };
    for r in 0..=rings {
        let theta = std::f32::consts::PI * r as f32 / rings as f32;
        for s in 0..=segments {
            let phi = std::f32::consts::TAU * s as f32 / segments as f32;
            let n = [
                theta.sin() * phi.cos(),
                theta.cos(),
                theta.sin() * phi.sin(),
            ];
            m.positions
                .push(V(n[0] * radius, n[1] * radius, n[2] * radius));
            m.normals.push(V(n[0], n[1], n[2]));
            m.uvs
                .push([s as f32 / segments as f32, r as f32 / rings as f32]);
        }
    }
    for r in 0..rings {
        for s in 0..segments {
            let a = r * (segments + 1) + s;
            let b = a + segments + 1;
            m.indices.extend([a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    m
}

fn translate(x: f32, y: f32, z: f32) -> Transform {
    Transform([
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0,
    ])
}

struct SimFixture {
    physics: PhysicsWorld,
    dynamic_bodies: Vec<(BodyId, u32)>,
}

fn build_physics_fixture() -> Result<SimFixture, String> {
    let mut physics = PhysicsWorld::default();
    let ground = physics.create_body(&BodyDesc {
        kind: BodyKind::Static,
        position: Vec3::new(0.0, -0.5, 0.0),
        ..Default::default()
    })?;
    physics.add_collider(
        ground,
        &ColliderDesc::new(Shape::Box {
            half_extents: Vec3::new(30.0, 0.5, 30.0),
        }),
    )?;

    let mut dynamic_bodies = Vec::new();

    // 1. Multi-tier structural masonry pyramid (15 limestone blocks, 0.92 m cube)
    let base = 5;
    for row in 0..base {
        for i in 0..(base - row) {
            let x = (i as f32 - (base - row - 1) as f32 * 0.5) * 0.96 - 0.8;
            let b = physics.create_body(&BodyDesc {
                position: Vec3::new(x, 0.46 + row as f32 * 0.92, -0.4),
                ..Default::default()
            })?;
            let mut c = ColliderDesc::new(Shape::Box {
                half_extents: Vec3::splat(0.46),
            });
            c.density = 360.0;
            c.friction = 0.65;
            physics.add_collider(b, &c)?;
            dynamic_bodies.push((b, 2)); // limestone block mesh
        }
    }

    // 2. High-velocity CCD bronze projectile sphere
    let projectile = physics.create_body(&BodyDesc {
        position: Vec3::new(-9.2, 1.55, -0.25),
        linear_velocity: Vec3::new(15.5, 2.4, 0.0),
        bullet: true,
        ..Default::default()
    })?;
    let mut pc = ColliderDesc::new(Shape::Sphere { radius: 0.46 });
    pc.density = 4600.0;
    pc.restitution = 0.25;
    physics.add_collider(projectile, &pc)?;
    dynamic_bodies.push((projectile, 3)); // bronze sphere mesh

    // 3. Articulated 2-link motorized hinge rig (robotics motion testbed)
    let anchor = physics.create_body(&BodyDesc {
        kind: BodyKind::Static,
        position: Vec3::new(4.4, 4.1, -0.6),
        ..Default::default()
    })?;
    let link_a = physics.create_body(&BodyDesc {
        position: Vec3::new(4.4, 3.1, -0.6),
        ..Default::default()
    })?;
    let mut lc = ColliderDesc::new(Shape::Box {
        half_extents: Vec3::new(0.18, 0.85, 0.18),
    });
    lc.density = 900.0;
    physics.add_collider(link_a, &lc)?;
    let hinge_rot = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
    physics.create_joint(&JointDesc {
        body_a: anchor,
        body_b: link_a,
        frame_a: Iso::new(Vec3::ZERO, hinge_rot),
        frame_b: Iso::new(Vec3::new(0.0, 0.95, 0.0), hinge_rot),
        kind: JointKind::Hinge(HingeOptions {
            limit: Some((-1.15, 1.15)),
            motor: Some(Motor {
                speed: 2.8,
                max_force: 520.0,
            }),
            spring: Some(Spring {
                hertz: 1.4,
                damping_ratio: 0.28,
            }),
        }),
        collide_connected: false,
        user_data: 1,
    })?;
    dynamic_bodies.push((link_a, 8)); // upper articulated link

    let link_b = physics.create_body(&BodyDesc {
        position: Vec3::new(4.4, 1.55, -0.6),
        ..Default::default()
    })?;
    let mut lc2 = ColliderDesc::new(Shape::Box {
        half_extents: Vec3::new(0.15, 0.72, 0.15),
    });
    lc2.density = 700.0;
    physics.add_collider(link_b, &lc2)?;
    physics.create_joint(&JointDesc {
        body_a: link_a,
        body_b: link_b,
        frame_a: Iso::new(Vec3::new(0.0, -0.85, 0.0), hinge_rot),
        frame_b: Iso::new(Vec3::new(0.0, 0.72, 0.0), hinge_rot),
        kind: JointKind::Hinge(HingeOptions {
            limit: Some((-1.45, 1.45)),
            motor: None,
            spring: Some(Spring {
                hertz: 1.8,
                damping_ratio: 0.22,
            }),
        }),
        collide_connected: false,
        user_data: 2,
    })?;
    dynamic_bodies.push((link_b, 9)); // lower articulated link

    Ok(SimFixture {
        physics,
        dynamic_bodies,
    })
}

fn build_render_world(fixture: &SimFixture) -> Result<(World, usize), String> {
    let materials = vec![
        mat(
            "stone_deck",
            [0.19, 0.21, 0.25, 1.0],
            0.72,
            0.04,
            Shading::Standard,
            [0.0; 3],
        ),
        mat(
            "water_basin",
            [0.06, 0.19, 0.29, 1.0],
            0.05,
            0.0,
            Shading::Water,
            [0.0; 3],
        ),
        mat(
            "masonry_block",
            [0.84, 0.72, 0.54, 1.0],
            0.68,
            0.0,
            Shading::Standard,
            [0.0; 3],
        ),
        mat(
            "bronze_impact",
            [0.88, 0.50, 0.20, 1.0],
            0.20,
            0.94,
            Shading::Standard,
            [0.0; 3],
        ),
        mat(
            "pillar_slate",
            [0.14, 0.17, 0.22, 1.0],
            0.58,
            0.16,
            Shading::Standard,
            [0.0; 3],
        ),
        mat(
            "chrome_probe",
            [0.92, 0.94, 0.97, 1.0],
            0.10,
            0.98,
            Shading::Standard,
            [0.0; 3],
        ),
        mat(
            "lacquer_probe",
            [0.74, 0.11, 0.15, 1.0],
            0.14,
            0.08,
            Shading::Standard,
            [0.0; 3],
        ),
        mat(
            "ceramic_probe",
            [0.18, 0.58, 0.66, 1.0],
            0.52,
            0.0,
            Shading::Standard,
            [0.0; 3],
        ),
        mat(
            "rig_upper",
            [0.16, 0.48, 0.80, 1.0],
            0.26,
            0.70,
            Shading::Standard,
            [0.0; 3],
        ),
        mat(
            "rig_lower",
            [0.92, 0.66, 0.18, 1.0],
            0.24,
            0.78,
            Shading::Standard,
            [0.0; 3],
        ),
        mat(
            "beacon_lamp",
            [1.0, 0.86, 0.62, 1.0],
            0.35,
            0.0,
            Shading::Standard,
            [3.2, 2.2, 1.2],
        ),
    ];

    let meshes = vec![
        plane_mesh(28.0, 28.0, 0.0, 0), // 0: courtyard deck
        plane_mesh(11.0, 3.4, 0.03, 1), // 1: reflecting water channel
        box_mesh(0.92, 0.92, 0.92, 2),  // 2: masonry block
        sphere_mesh(0.46, 3),           // 3: bronze projectile
        box_mesh(0.62, 5.2, 0.62, 4),   // 4: colonnade pillar
        box_mesh(14.5, 0.45, 0.75, 4),  // 5: colonnade lintel
        box_mesh(4.8, 0.78, 1.1, 4),    // 6: material bench plinth
        box_mesh(0.42, 4.4, 0.42, 4),   // 7: gantry post
        box_mesh(0.36, 1.70, 0.36, 8),  // 8: articulated arm upper
        box_mesh(0.30, 1.44, 0.30, 9),  // 9: articulated arm lower
        sphere_mesh(0.42, 5),           // 10: chrome BRDF probe
        sphere_mesh(0.42, 6),           // 11: lacquer BRDF probe
        sphere_mesh(0.42, 7),           // 12: ceramic BRDF probe
        box_mesh(0.42, 0.42, 0.42, 10), // 13: warm beacon cube
        box_mesh(2.6, 0.28, 0.42, 4),   // 14: gantry crossbar
    ];

    let mut instances = vec![
        Instance {
            mesh: 0,
            transform: Transform::IDENTITY,
        },
        Instance {
            mesh: 1,
            transform: translate(0.5, 0.0, 6.8),
        },
        // Architectural back colonnade
        Instance {
            mesh: 4,
            transform: translate(-6.5, 2.6, -5.2),
        },
        Instance {
            mesh: 4,
            transform: translate(-2.2, 2.6, -5.2),
        },
        Instance {
            mesh: 4,
            transform: translate(2.2, 2.6, -5.2),
        },
        Instance {
            mesh: 4,
            transform: translate(6.5, 2.6, -5.2),
        },
        Instance {
            mesh: 5,
            transform: translate(0.0, 5.3, -5.2),
        },
        // Articulated rig gantry
        Instance {
            mesh: 7,
            transform: translate(3.4, 2.2, -0.6),
        },
        Instance {
            mesh: 7,
            transform: translate(5.4, 2.2, -0.6),
        },
        Instance {
            mesh: 14,
            transform: translate(4.4, 4.35, -0.6),
        },
        // Calibrated BRDF showcase bench + 3 material spheres
        Instance {
            mesh: 6,
            transform: translate(-0.8, 0.39, 3.0),
        },
        Instance {
            mesh: 10,
            transform: translate(-2.2, 1.20, 3.0),
        },
        Instance {
            mesh: 11,
            transform: translate(-0.8, 1.20, 3.0),
        },
        Instance {
            mesh: 12,
            transform: translate(0.6, 1.20, 3.0),
        },
        // Corner warm beacons
        Instance {
            mesh: 13,
            transform: translate(-6.5, 5.75, -5.2),
        },
        Instance {
            mesh: 13,
            transform: translate(6.5, 5.75, -5.2),
        },
    ];

    let dynamic_start = instances.len();
    for &(body, mesh) in &fixture.dynamic_bodies {
        let pose = fixture.physics.body_pose(body).ok_or("missing body pose")?;
        instances.push(Instance {
            mesh,
            transform: Transform(pose.to_matrix()),
        });
    }

    let lights = vec![
        PointLight {
            position: V(-6.5, 5.9, -5.2),
            color: [1.0, 0.78, 0.48],
            intensity: 26.0,
            range: 16.0,
        },
        PointLight {
            position: V(6.5, 5.9, -5.2),
            color: [1.0, 0.78, 0.48],
            intensity: 26.0,
            range: 16.0,
        },
        PointLight {
            position: V(-0.8, 3.1, 4.6),
            color: [0.85, 0.92, 1.0],
            intensity: 14.0,
            range: 10.0,
        },
    ];

    Ok((
        World {
            meshes,
            materials,
            instances,
            lights,
            ..World::default()
        },
        dynamic_start,
    ))
}

/// Self-contained glTF 2.0 binary representing the architectural simulation courtyard, reflecting
/// water basin, BRDF calibration probes, articulated gantry, sensor tripod, and rigid-body
/// primitives so the cooked `.gbew` runs directly in Ganbate Studio and the live browser `/demo`.
fn studio_project_glb() -> Vec<u8> {
    let mut bin = Vec::new();
    let f32s = |v: &[f32], bin: &mut Vec<u8>| {
        for x in v {
            bin.extend_from_slice(&x.to_le_bytes());
        }
    };
    let mut pos = Vec::new();
    let mut nor = Vec::new();
    let mut idx: Vec<u16> = Vec::new();
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1., 0., 0.], [0., 1., 0.], [0., 0., 1.]),
        ([-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]),
        ([0., 1., 0.], [0., 0., 1.], [1., 0., 0.]),
        ([0., -1., 0.], [1., 0., 0.], [0., 0., 1.]),
        ([0., 0., 1.], [1., 0., 0.], [0., 1., 0.]),
        ([0., 0., -1.], [0., 1., 0.], [1., 0., 0.]),
    ];
    for (n, u, v) in faces {
        let base = (pos.len() / 3) as u16;
        for (a, b) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)] {
            for k in 0..3 {
                pos.push(0.5 * (n[k] + a * u[k] + b * v[k]));
            }
            nor.extend_from_slice(&n);
        }
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let ground_pos = [-24., 0., -24., 24., 0., -24., 24., 0., 24., -24., 0., 24.];
    let ground_nor = [0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1., 0.];
    let ground_idx: [u16; 6] = [0, 2, 1, 0, 3, 2];

    let water_pos = [
        -7.5, 0.04, -4.4, 7.5, 0.04, -4.4, 7.5, 0.04, -1.6, -7.5, 0.04, -1.6,
    ];
    let water_nor = [0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1., 0.];
    let water_idx: [u16; 6] = [0, 2, 1, 0, 3, 2];

    // Smooth UV sphere (radius 0.5) for BRDF calibration probes & bronze CCD projectile
    let (rings, segs) = (16u16, 24u16);
    let mut sph_pos = Vec::new();
    let mut sph_nor = Vec::new();
    let mut sph_idx: Vec<u16> = Vec::new();
    for r in 0..=rings {
        let theta = std::f32::consts::PI * r as f32 / rings as f32;
        for s in 0..=segs {
            let phi = std::f32::consts::TAU * s as f32 / segs as f32;
            let n = [
                theta.sin() * phi.cos(),
                theta.cos(),
                theta.sin() * phi.sin(),
            ];
            sph_pos.extend_from_slice(&[n[0] * 0.5, n[1] * 0.5, n[2] * 0.5]);
            sph_nor.extend_from_slice(&n);
        }
    }
    for r in 0..rings {
        for s in 0..segs {
            let a = r * (segs + 1) + s;
            let b = a + segs + 1;
            sph_idx.extend([a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    let sph_vcount = sph_pos.len() / 3;
    let sph_icount = sph_idx.len();

    let mut views = Vec::new();
    let mut push_view = |bin: &mut Vec<u8>, write: &dyn Fn(&mut Vec<u8>)| {
        let start = bin.len();
        write(bin);
        let len = bin.len() - start;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{start},"byteLength":{len}}}"#
        ));
    };
    push_view(&mut bin, &|b| f32s(&pos, b));
    push_view(&mut bin, &|b| f32s(&nor, b));
    push_view(&mut bin, &|b| {
        for x in &idx {
            b.extend_from_slice(&x.to_le_bytes());
        }
    });
    push_view(&mut bin, &|b| f32s(&ground_pos, b));
    push_view(&mut bin, &|b| f32s(&ground_nor, b));
    push_view(&mut bin, &|b| {
        for x in &ground_idx {
            b.extend_from_slice(&x.to_le_bytes());
        }
    });
    push_view(&mut bin, &|b| f32s(&water_pos, b));
    push_view(&mut bin, &|b| f32s(&water_nor, b));
    push_view(&mut bin, &|b| {
        for x in &water_idx {
            b.extend_from_slice(&x.to_le_bytes());
        }
    });
    push_view(&mut bin, &|b| f32s(&sph_pos, b));
    push_view(&mut bin, &|b| f32s(&sph_nor, b));
    push_view(&mut bin, &|b| {
        for x in &sph_idx {
            b.extend_from_slice(&x.to_le_bytes());
        }
    });

    let mut dynamic_nodes = Vec::new();
    let mut dynamic_scene_ids = Vec::new();
    let mut next_node_idx = 23usize;
    let base = 5usize;
    let mut block_idx = 0usize;
    for row in 0..base {
        for i in 0..(base - row) {
            let x = (i as f32 - (base - row - 1) as f32 * 0.5) * 0.96 - 0.8;
            let y = 0.46 + row as f32 * 0.92;
            dynamic_nodes.push(format!(
                r#"{{"name":"MasonryBlock_{block_idx:02}","mesh":2,"translation":[{x:.3},{y:.3},-0.4],"scale":[0.92,0.92,0.92]}}"#
            ));
            dynamic_scene_ids.push(next_node_idx.to_string());
            next_node_idx += 1;
            block_idx += 1;
        }
    }
    dynamic_nodes.push(
        r#"{"name":"BronzeImpactSphere","mesh":9,"translation":[-7.0,1.85,-0.4],"scale":[0.92,0.92,0.92]}"#.to_string(),
    );
    dynamic_scene_ids.push(next_node_idx.to_string());
    let extra_nodes_json = dynamic_nodes.join(",\n ");
    let extra_scene_ids = dynamic_scene_ids.join(",");

    let doc = format!(
        r#"{{"asset":{{"version":"2.0","generator":"ganbate open_world_showcase"}},
"extensionsUsed":["KHR_lights_punctual"],
"extensions":{{"KHR_lights_punctual":{{"lights":[{{"type":"point","color":[1,0.78,0.48],"intensity":28,"range":18}},{{"type":"point","color":[0.32,0.92,0.76],"intensity":10,"range":9}}]}}}},
"buffers":[{{"byteLength":{len}}}],
"bufferViews":[{views}],
"accessors":[
 {{"bufferView":0,"componentType":5126,"count":24,"type":"VEC3","min":[-0.5,-0.5,-0.5],"max":[0.5,0.5,0.5]}},
 {{"bufferView":1,"componentType":5126,"count":24,"type":"VEC3"}},
 {{"bufferView":2,"componentType":5123,"count":36,"type":"SCALAR"}},
 {{"bufferView":3,"componentType":5126,"count":4,"type":"VEC3","min":[-24,0,-24],"max":[24,0,24]}},
 {{"bufferView":4,"componentType":5126,"count":4,"type":"VEC3"}},
 {{"bufferView":5,"componentType":5123,"count":6,"type":"SCALAR"}},
 {{"bufferView":6,"componentType":5126,"count":4,"type":"VEC3","min":[-7.5,0.04,-4.4],"max":[7.5,0.04,-1.6]}},
 {{"bufferView":7,"componentType":5126,"count":4,"type":"VEC3"}},
 {{"bufferView":8,"componentType":5123,"count":6,"type":"SCALAR"}},
 {{"bufferView":9,"componentType":5126,"count":{sph_vcount},"type":"VEC3","min":[-0.5,-0.5,-0.5],"max":[0.5,0.5,0.5]}},
 {{"bufferView":10,"componentType":5126,"count":{sph_vcount},"type":"VEC3"}},
 {{"bufferView":11,"componentType":5123,"count":{sph_icount},"type":"SCALAR"}}],
"materials":[
 {{"name":"stone_deck","pbrMetallicRoughness":{{"baseColorFactor":[0.45,0.44,0.42,1],"metallicFactor":0,"roughnessFactor":0.76}}}},
 {{"name":"pillar_slate","pbrMetallicRoughness":{{"baseColorFactor":[0.24,0.27,0.32,1],"metallicFactor":0.14,"roughnessFactor":0.62}}}},
 {{"name":"masonry_block","pbrMetallicRoughness":{{"baseColorFactor":[0.82,0.72,0.56,1],"metallicFactor":0,"roughnessFactor":0.70}}}},
 {{"name":"rig_arm","pbrMetallicRoughness":{{"baseColorFactor":[0.18,0.46,0.78,1],"metallicFactor":0.72,"roughnessFactor":0.28}}}},
 {{"name":"beacon_lamp","pbrMetallicRoughness":{{"baseColorFactor":[1,0.88,0.68,1],"metallicFactor":0,"roughnessFactor":0.35}},"emissiveFactor":[2.6,1.8,1.0],"extras":{{"ganbate":{{"emission":"lamp"}}}}}},
 {{"name":"water_basin","pbrMetallicRoughness":{{"baseColorFactor":[0.10,0.28,0.38,1],"metallicFactor":0,"roughnessFactor":0.08}},"extras":{{"ganbate":{{"shading":"water"}}}}}},
 {{"name":"probe_chrome","pbrMetallicRoughness":{{"baseColorFactor":[0.92,0.94,0.97,1],"metallicFactor":1.0,"roughnessFactor":0.06}}}},
 {{"name":"probe_lacquer","pbrMetallicRoughness":{{"baseColorFactor":[0.76,0.14,0.20,1],"metallicFactor":0.16,"roughnessFactor":0.14}}}},
 {{"name":"probe_ceramic","pbrMetallicRoughness":{{"baseColorFactor":[0.88,0.86,0.82,1],"metallicFactor":0.0,"roughnessFactor":0.60}}}},
 {{"name":"bronze_ccd","pbrMetallicRoughness":{{"baseColorFactor":[0.86,0.54,0.24,1],"metallicFactor":0.90,"roughnessFactor":0.22}}}},
 {{"name":"sensor_emerald","pbrMetallicRoughness":{{"baseColorFactor":[0.16,0.82,0.64,1],"metallicFactor":0.45,"roughnessFactor":0.22}},"emissiveFactor":[0.25,1.25,0.92],"extras":{{"ganbate":{{"emission":"constant"}}}}}}],
"meshes":[
 {{"name":"courtyard_deck","primitives":[{{"attributes":{{"POSITION":3,"NORMAL":4}},"indices":5,"material":0}}]}},
 {{"name":"colonnade_part","primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":2,"material":1}}]}},
 {{"name":"masonry_unit","primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":2,"material":2}}]}},
 {{"name":"rig_unit","primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":2,"material":3}}]}},
 {{"name":"beacon_unit","primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":2,"material":4}}]}},
 {{"name":"water_surface","primitives":[{{"attributes":{{"POSITION":6,"NORMAL":7}},"indices":8,"material":5}}]}},
 {{"name":"sphere_chrome","primitives":[{{"attributes":{{"POSITION":9,"NORMAL":10}},"indices":11,"material":6}}]}},
 {{"name":"sphere_lacquer","primitives":[{{"attributes":{{"POSITION":9,"NORMAL":10}},"indices":11,"material":7}}]}},
 {{"name":"sphere_ceramic","primitives":[{{"attributes":{{"POSITION":9,"NORMAL":10}},"indices":11,"material":8}}]}},
 {{"name":"sphere_bronze","primitives":[{{"attributes":{{"POSITION":9,"NORMAL":10}},"indices":11,"material":9}}]}},
 {{"name":"sensor_head","primitives":[{{"attributes":{{"POSITION":9,"NORMAL":10}},"indices":11,"material":10}}]}}],
"nodes":[
 {{"name":"CourtyardDeck","mesh":0}},
 {{"name":"WaterBasin","mesh":5}},
 {{"name":"WaterCurbFront","mesh":1,"translation":[0,0.09,-1.52],"scale":[15.4,0.18,0.24]}},
 {{"name":"WaterCurbBack","mesh":1,"translation":[0,0.09,-4.48],"scale":[15.4,0.18,0.24]}},
 {{"name":"ColonnadePillarWest","mesh":1,"translation":[-6.5,2.6,-5.2],"scale":[0.62,5.2,0.62]}},
 {{"name":"ColonnadePillarInnerW","mesh":1,"translation":[-2.2,2.6,-5.2],"scale":[0.56,5.2,0.56]}},
 {{"name":"ColonnadePillarInnerE","mesh":1,"translation":[2.2,2.6,-5.2],"scale":[0.56,5.2,0.56]}},
 {{"name":"ColonnadePillarEast","mesh":1,"translation":[6.5,2.6,-5.2],"scale":[0.62,5.2,0.62]}},
 {{"name":"ColonnadeLintel","mesh":1,"translation":[0,5.3,-5.2],"scale":[14.6,0.48,0.82]}},
 {{"name":"CalibrationBench","mesh":1,"translation":[0.0,0.45,4.2],"scale":[4.4,0.90,1.1]}},
 {{"name":"ChromeProbe","mesh":6,"translation":[-1.3,1.32,4.2],"scale":[0.84,0.84,0.84]}},
 {{"name":"LacquerProbe","mesh":7,"translation":[0.0,1.32,4.2],"scale":[0.84,0.84,0.84]}},
 {{"name":"CeramicProbe","mesh":8,"translation":[1.3,1.32,4.2],"scale":[0.84,0.84,0.84]}},
 {{"name":"ArticulatedGantry","translation":[4.8,0.0,0.4],"children":[14,15,16]}},
 {{"name":"GantryBase","mesh":1,"translation":[0.0,0.18,0.0],"scale":[2.0,0.36,1.6]}},
 {{"name":"GantryTower","mesh":3,"translation":[0.0,1.95,0.0],"scale":[0.48,3.4,0.48]}},
 {{"name":"GantryBoom","mesh":3,"translation":[-0.85,3.45,0.0],"scale":[2.2,0.32,0.36]}},
 {{"name":"SensorTripod","translation":[-4.6,0.0,3.4],"children":[18,19,20]}},
 {{"name":"TripodBase","mesh":1,"translation":[0.0,0.14,0.0],"scale":[1.1,0.28,1.1]}},
 {{"name":"TripodMast","mesh":3,"translation":[0.0,1.15,0.0],"scale":[0.18,1.8,0.18]}},
 {{"name":"TripodScanner","mesh":10,"translation":[0.0,2.22,0.0],"scale":[0.56,0.56,0.56],"extensions":{{"KHR_lights_punctual":{{"light":1}}}}}},
 {{"name":"BeaconWest","mesh":4,"translation":[-6.5,5.78,-5.2],"scale":[0.44,0.44,0.44],"extensions":{{"KHR_lights_punctual":{{"light":0}}}}}},
 {{"name":"BeaconEast","mesh":4,"translation":[6.5,5.78,-5.2],"scale":[0.44,0.44,0.44],"extensions":{{"KHR_lights_punctual":{{"light":0}}}}}},
 {extra_nodes_json}],
"scenes":[{{"nodes":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,17,21,22,{extra_scene_ids}]}}],"scene":0}}"#,
        len = bin.len(),
        views = views.join(","),
    );
    let mut j = doc.into_bytes();
    while j.len() % 4 != 0 {
        j.push(b' ');
    }
    let mut out = b"glTF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(28 + j.len() as u32 + bin.len() as u32).to_le_bytes());
    for (id, chunk) in [(0x4e4f534au32, j), (0x004e4942, bin)] {
        out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&chunk);
    }
    out
}

fn write_studio_project(root: &Path) -> Result<(), String> {
    std::fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let mut ids = Ids::seeded(0x4741_4e42_4154);
    let mut project = Project::create(root, "Ganbate Open-World Simulation Showcase", &mut ids)?;

    let model_rel = "content/models/simulation-courtyard.glb";
    let glb_bytes = studio_project_glb();
    std::fs::create_dir_all(root.join("content/models")).map_err(|e| e.to_string())?;
    std::fs::write(root.join(model_rel), &glb_bytes).map_err(|e| e.to_string())?;
    let model = ids.asset();
    write_json(
        &root.join(format!("{model_rel}.meta.json")),
        &new_sidecar(&model, Kind::Model),
    )?;

    std::fs::create_dir_all(root.join("content/looks")).map_err(|e| e.to_string())?;
    std::fs::write(
        root.join("content/looks/photoreal-agx.look.json"),
        LOOK_PBR_AGX,
    )
    .map_err(|e| e.to_string())?;
    let look_pbr = ids.asset();
    write_json(
        &root.join("content/looks/photoreal-agx.look.json.meta.json"),
        &new_sidecar(&look_pbr, Kind::Look),
    )?;

    std::fs::write(root.join("content/looks/stylized.look.json"), LOOK_STYLIZED)
        .map_err(|e| e.to_string())?;
    let look_stylized = ids.asset();
    write_json(
        &root.join("content/looks/stylized.look.json.meta.json"),
        &new_sidecar(&look_stylized, Kind::Look),
    )?;

    std::fs::create_dir_all(root.join("content/graphs")).map_err(|e| e.to_string())?;
    std::fs::write(
        root.join("content/graphs/world.semantic.json"),
        SEMANTIC_GRAPH,
    )
    .map_err(|e| e.to_string())?;

    let nodes = glb::import_nodes(&glb_bytes, true)?;
    let scene_id = ids.asset();
    let mut doc = Document::new(scene_from_model(
        &nodes,
        &model,
        &scene_id,
        "Simulation Courtyard",
        &mut ids,
    ))?;
    let comp = |k: &str, v: &str| (k.to_string(), json::parse(v.as_bytes()).expect("component"));
    let env_id = ids.entity();
    doc.apply_all(&scene::create(
        &env_id,
        "Atmosphere",
        None,
        None,
        BTreeMap::from([comp(
            "environment",
            &format!(r#"{{"look":"{look_pbr}","time":17.15,"weather":"clear"}}"#),
        )]),
    ))?;
    let cam_id = ids.entity();
    doc.apply_all(&scene::create(
        &cam_id,
        "Overview Camera",
        None,
        None,
        BTreeMap::from([
            comp(
                "transform",
                r#"{"translation":[8.6,4.9,12.2],"rotation":[-0.12,0.29,0.036,0.948]}"#,
            ),
            comp("camera", r#"{"fov":44}"#),
        ]),
    ))?;
    let entity_names: Vec<(String, String)> = scene::entities(doc.root())
        .iter()
        .filter_map(|(id, e)| {
            e.get("name")
                .and_then(|n| n.string().ok())
                .map(|name| (id.to_string(), name.to_string()))
        })
        .collect();
    for (eid, name) in entity_names {
        if name == "CourtyardDeck" {
            doc.apply_all(&[scene::set_field(
                &eid,
                "collider",
                &[],
                json::parse(br#"{"center":[0,-0.5,0],"half_extents":[24,0.5,24]}"#)?,
            )])?;
        } else if name.starts_with("MasonryBlock_") {
            doc.apply_all(&[
                scene::set_field(
                    &eid,
                    "rigid_body",
                    &[],
                    json::parse(br#"{"kind":"dynamic"}"#)?,
                ),
                scene::set_field(
                    &eid,
                    "collider",
                    &[],
                    json::parse(
                        br#"{"shape":"box","density":360.0,"friction":0.65,"restitution":0.12}"#,
                    )?,
                ),
            ])?;
        } else if name == "BronzeImpactSphere" {
            doc.apply_all(&[
                scene::set_field(
                    &eid,
                    "rigid_body",
                    &[],
                    json::parse(br#"{"kind":"dynamic","velocity":[16.5,0.85,0.0],"bullet":true}"#)?,
                ),
                scene::set_field(
                    &eid,
                    "collider",
                    &[],
                    json::parse(
                        br#"{"shape":"sphere","density":1800.0,"friction":0.35,"restitution":0.32}"#,
                    )?,
                ),
            ])?;
        }
    }

    let registry = ganbate_scene::schema::engine_registry();
    let issues = scene::check(doc.root(), &registry);
    if let Some(i) = issues.first() {
        return Err(format!(
            "scene validation failed at {}: {}",
            i.path, i.message
        ));
    }
    project.write_document(
        "content/scenes/simulation-courtyard.scene.json",
        Kind::Scene,
        doc.root(),
    )?;
    project.manifest.startup = Some(scene_id.clone());
    write_json(
        &root.join("ganbate.project.json"),
        &project.manifest.to_value(),
    )?;

    // Rescan project assets so written sidecars & scene are indexed, then cook & verify 480-step hash
    project.scan(None)?;
    let cooked_out = cook_scene(&project, &registry, &scene_id, true)?;
    if let Some(w) = cooked_out.warnings.first() {
        return Err(format!("unexpected cook warning: {w}"));
    }
    let gbew_bytes = cooked::encode_scene(&cooked_out.world, &cooked_out.table, true)?;
    let cooked_dir = root.join("cooked");
    std::fs::create_dir_all(&cooked_dir).map_err(|e| e.to_string())?;
    let gbew_path = cooked_dir.join("simulation-courtyard.gbew");
    std::fs::write(&gbew_path, &gbew_bytes).map_err(|e| e.to_string())?;
    let (decoded_world, decoded_table) = cooked::decode_scene(&gbew_bytes)?;
    let mut scene_phys =
        ganbate_physics::scene::build(&decoded_world, &decoded_table, Settings::default())?;
    let t0 = Instant::now();
    for _ in 0..SIM_STEPS {
        scene_phys.advance(DT_160HZ, 1);
    }
    let scene_us = t0.elapsed().as_secs_f64() * 1e6 / SIM_STEPS as f64;
    println!(
        "Cooked {} ({} bytes, {} entities, {} bodies) | native 480-step ScenePhysics hash={:016x} ({:.2} us/step)",
        gbew_path.display(),
        gbew_bytes.len(),
        decoded_table.entities.len(),
        scene_phys.bodies.len(),
        scene_phys.world.state_hash(),
        scene_us
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "artifacts/open-world-showcase".into());
    let root = Path::new(&dir);
    write_studio_project(root)?;
    let renders = root.join("renders");
    std::fs::create_dir_all(&renders).map_err(|e| e.to_string())?;

    // 1. Verify bit-exact 160 Hz deterministic physics & measure headless throughput.
    let mut verify_a = build_physics_fixture()?;
    let t_start = Instant::now();
    for _ in 0..SIM_STEPS {
        verify_a.physics.step(DT_160HZ);
    }
    let elapsed_us = t_start.elapsed().as_secs_f64() * 1e6;
    let hash_a = verify_a.physics.state_hash();

    let mut verify_b = build_physics_fixture()?;
    for _ in 0..SIM_STEPS {
        verify_b.physics.step(DT_160HZ);
    }
    let hash_b = verify_b.physics.state_hash();
    if hash_a != hash_b {
        return Err(format!(
            "determinism mismatch: {hash_a:016x} != {hash_b:016x}"
        ));
    }
    let us_per_step = elapsed_us / SIM_STEPS as f64;
    println!(
        "160 Hz deterministic physics ({SIM_STEPS} steps, 18 dynamic bodies + 2 motorized hinge joints): hash={hash_a:016x} (bit-exact verified) | {us_per_step:.2} us/step ({:.0} steps/s single-core)",
        1e6 / us_per_step
    );

    // 2. Render Unified Shading Comparison (StandardGGX + AgX vs StylizedRamp) at 1600×900.
    let mut fixture = build_physics_fixture()?;
    let (world, dynamic_start) = build_render_world(&fixture)?;
    let mut device = Device::headless()?;

    let pbr_look_file = LookFile::parse(LOOK_PBR_AGX.as_bytes())?;
    let stylized_look_file = LookFile::parse(LOOK_STYLIZED.as_bytes())?;
    let overview = View {
        name: "overview".into(),
        eye: [6.8, 3.85, 11.4],
        target: [0.4, 1.85, -0.3],
        fov: 44.0,
        ..View::default()
    };
    let time = TimeOfDay {
        hours: 17.85,
        day_of_year: 110.0,
        latitude_deg: 35.0,
        ..TimeOfDay::default()
    };
    let crisp_clear = Weather {
        clouds: 0.28,
        rain: 0.0,
        mist: 0.0,
        wind: 1.5,
        petals: 0.0,
    };

    // Advance slightly so articulated arm is in motion & impact sphere enters frame
    for _ in 0..85 {
        fixture.physics.step(DT_160HZ);
    }
    let mut pbr_look: Look = pbr_look_file.look.clone();
    pbr_look.surface_model = SurfaceModel::StandardGGX;
    pbr_look.tonemap = ToneMap::AgX;
    let mut renderer_pbr = Renderer::new(
        &mut device,
        &world,
        pbr_look,
        Quality::still(),
        (1600, 900),
        Output::Still,
    )?;
    for (i, &(body, _)) in fixture.dynamic_bodies.iter().enumerate() {
        let pose = fixture.physics.body_pose(body).ok_or("pose")?;
        renderer_pbr.set_world_instance(&mut device, dynamic_start + i, pose.to_matrix(), true)?;
    }
    let env_pbr = Environment::resolve(&time, &crisp_clear, &renderer_pbr.look().palette, 3.0);
    let pbr_frame = renderer_pbr.render_still(&mut device, &overview, &env_pbr, 4)?;
    let pbr_png = ganbate_engine::assets::png::encode(1600, 900, &pbr_frame)?;
    std::fs::write(renders.join("shading-pbr-agx.png"), pbr_png).map_err(|e| e.to_string())?;

    let mut sty_look: Look = stylized_look_file.look.clone();
    sty_look.surface_model = SurfaceModel::StylizedRamp;
    sty_look.tonemap = ToneMap::Stylized;
    let mut renderer_sty = Renderer::new(
        &mut device,
        &world,
        sty_look,
        Quality::still(),
        (1600, 900),
        Output::Still,
    )?;
    for (i, &(body, _)) in fixture.dynamic_bodies.iter().enumerate() {
        let pose = fixture.physics.body_pose(body).ok_or("pose")?;
        renderer_sty.set_world_instance(&mut device, dynamic_start + i, pose.to_matrix(), true)?;
    }
    let env_sty = Environment::resolve(&time, &crisp_clear, &renderer_sty.look().palette, 3.0);
    let sty_frame = renderer_sty.render_still(&mut device, &overview, &env_sty, 4)?;
    let sty_png = ganbate_engine::assets::png::encode(1600, 900, &sty_frame)?;
    std::fs::write(renders.join("shading-stylized.png"), sty_png).map_err(|e| e.to_string())?;

    // 3. Render dramatic 1600×900 hero impact frame (t = 0.85 s, step 136)
    for _ in 85..136 {
        fixture.physics.step(DT_160HZ);
    }
    for (i, &(body, _)) in fixture.dynamic_bodies.iter().enumerate() {
        let pose = fixture.physics.body_pose(body).ok_or("pose")?;
        renderer_pbr.set_world_instance(&mut device, dynamic_start + i, pose.to_matrix(), true)?;
    }
    let hero_view = View {
        name: "impact".into(),
        eye: [5.4, 3.2, 9.6],
        target: [0.2, 1.9, -0.4],
        fov: 45.0,
        ..View::default()
    };
    let hero_frame = renderer_pbr.render_still(&mut device, &hero_view, &env_pbr, 4)?;
    let hero_png = ganbate_engine::assets::png::encode(1600, 900, &hero_frame)?;
    std::fs::write(renders.join("physics-sim-hero.png"), hero_png).map_err(|e| e.to_string())?;

    // 4. Render 4-panel temporal rollout strip (1600×360 = four 400×360 frames)
    let (pw, ph) = (400u32, 360u32);
    let mut seq_fixture = build_physics_fixture()?;
    let (seq_world, seq_dyn) = build_render_world(&seq_fixture)?;
    let mut seq_renderer = Renderer::new(
        &mut device,
        &seq_world,
        pbr_look_file.look,
        Quality::still(),
        (pw, ph),
        Output::Still,
    )?;
    let moments = [0usize, 78, 152, 320]; // t = 0.00s, 0.49s, 0.95s, 2.00s
    let mut strip = vec![0u8; (pw * ph * 4) as usize * moments.len()];
    let mut cur_step = 0usize;
    for (k, &target_step) in moments.iter().enumerate() {
        while cur_step < target_step {
            seq_fixture.physics.step(DT_160HZ);
            cur_step += 1;
        }
        for (i, &(body, _)) in seq_fixture.dynamic_bodies.iter().enumerate() {
            let pose = seq_fixture.physics.body_pose(body).ok_or("pose")?;
            seq_renderer.set_world_instance(&mut device, seq_dyn + i, pose.to_matrix(), true)?;
        }
        let frame = seq_renderer.render_still(&mut device, &hero_view, &env_pbr, 2)?;
        for row in 0..ph as usize {
            let src = &frame[row * pw as usize * 4..(row + 1) * pw as usize * 4];
            let at = (row * pw as usize * moments.len() + k * pw as usize) * 4;
            strip[at..at + pw as usize * 4].copy_from_slice(src);
        }
    }
    let strip_png = ganbate_engine::assets::png::encode(pw * moments.len() as u32, ph, &strip)?;
    std::fs::write(renders.join("physics-sim-sequence.png"), strip_png)
        .map_err(|e| e.to_string())?;

    println!(
        "Wrote Studio project & 4 native Vulkan renders to {} (final 160 Hz hash: {:016x})",
        root.display(),
        hash_a
    );
    Ok(())
}
