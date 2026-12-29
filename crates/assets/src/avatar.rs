//! Procedural GPU-skinned humanoid explorer avatar generator (`ganbate-assets`).
//!
//! Builds a complete glTF-2.0-compatible [`Model`] with a 16-node skeletal hierarchy, exact
//! inverse-bind matrices, smooth dual-weight skinned PBR limb/coat/head/visor primitives, and
//! five cyclic locomotion animation clips (`locomotion_idle`, `locomotion_walk`,
//! `locomotion_run`, `locomotion_crouch`, `locomotion_airborne`) matching `ganbate-runtime`'s
//! `AnimGraphConfig` defaults with zero external files or dependencies.

use std::f32::consts::{PI, TAU};

use crate::model::{
    AlphaMode, Channel, Clip, Interpolation, Material, Mesh, Model, Node, Path, Primitive, Skin,
};

const NODE_ROOT: usize = 0;
const NODE_PELVIS: usize = 1;
const NODE_SPINE_01: usize = 2;
const NODE_SPINE_03: usize = 3;
const NODE_NECK: usize = 4;
const NODE_HEAD: usize = 5;
const NODE_SHOULDER_L: usize = 6;
const NODE_UPPER_ARM_L: usize = 7;
const NODE_FOREARM_L: usize = 8;
const NODE_SHOULDER_R: usize = 9;
const NODE_UPPER_ARM_R: usize = 10;
const NODE_FOREARM_R: usize = 11;
const NODE_THIGH_L: usize = 12;
const NODE_SHIN_L: usize = 13;
const NODE_THIGH_R: usize = 14;
const NODE_SHIN_R: usize = 15;
const NODE_MESH: usize = 16;

const JOINT_COUNT: usize = 16;

/// Builds the built-in stylized GPU-skinned explorer character [`Model`] ready for
/// `Renderer::create_model` + `StageRendererBridge::attach_player_model`.
pub fn build_explorer_avatar_model() -> Model {
    build_explorer_avatar_with_palette(
        [0.14, 0.22, 0.39, 1.0],
        [0.68, 0.49, 0.24, 1.0],
        [0.22, 0.84, 0.96, 1.0],
        [0.28, 0.72, 0.90],
    )
}

/// Builds the procedural 16-joint GPU-skinned explorer [`Model`] with custom coat, accent, and
/// visor colors so autonomous open-world NPC walkers share the exact rig with distinct silhouettes.
pub fn build_explorer_avatar_with_palette(
    coat_color: [f32; 4],
    accent_color: [f32; 4],
    visor_color: [f32; 4],
    visor_emissive: [f32; 3],
) -> Model {
    let nodes = build_skeleton_nodes();
    let world_pos = compute_rest_world_positions(&nodes);

    let mut inverse_bind = Vec::with_capacity(JOINT_COUNT);
    for wp in world_pos.iter().take(JOINT_COUNT) {
        inverse_bind.push([
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            -wp[0], -wp[1], -wp[2], 1.0,
        ]);
    }

    let materials = vec![
        // 0: Stylized field coat & trousers
        Material {
            name: "explorer_coat".into(),
            base_color: coat_color,
            metallic: 0.04,
            roughness: 0.62,
            alpha_mode: AlphaMode::Opaque,
            ..Material::default()
        },
        // 1: Warm brass / leather pack, boots & mantle accents
        Material {
            name: "explorer_accent".into(),
            base_color: accent_color,
            metallic: 0.38,
            roughness: 0.42,
            alpha_mode: AlphaMode::Opaque,
            ..Material::default()
        },
        // 2: Warm ceramic head & articulated hands
        Material {
            name: "explorer_head_hands".into(),
            base_color: [0.91, 0.86, 0.79, 1.0],
            metallic: 0.02,
            roughness: 0.46,
            alpha_mode: AlphaMode::Opaque,
            ..Material::default()
        },
        // 3: Luminous telemetry visor & compass badge
        Material {
            name: "explorer_visor".into(),
            base_color: visor_color,
            emissive: visor_emissive,
            metallic: 0.15,
            roughness: 0.18,
            alpha_mode: AlphaMode::Opaque,
            ..Material::default()
        },
    ];

    let mut coat = PrimitiveBuilder::new(0);
    let mut accent = PrimitiveBuilder::new(1);
    let mut ceramic = PrimitiveBuilder::new(2);
    let mut visor = PrimitiveBuilder::new(3);

    // Coat torso & flared hem (pelvis -> spine_01 -> spine_03 blended cleanly)
    coat.add_tapered_limb(
        [0.0, 0.66, 0.0],
        [0.0, 0.96, 0.0],
        0.24,
        0.19,
        14,
        NODE_PELVIS,
        NODE_SPINE_01,
        0.25,
    );
    coat.add_tapered_limb(
        [0.0, 0.95, 0.0],
        [0.0, 1.38, 0.0],
        0.19,
        0.22,
        14,
        NODE_SPINE_01,
        NODE_SPINE_03,
        0.85,
    );
    // Shoulder mantle collar + field backpack on spine_03
    accent.add_tapered_limb(
        [0.0, 1.31, 0.0],
        [0.0, 1.44, 0.0],
        0.26,
        0.18,
        14,
        NODE_SPINE_03,
        NODE_NECK,
        0.20,
    );
    accent.add_rounded_box([0.0, 1.15, 0.21], [0.26, 0.30, 0.14], NODE_SPINE_03);
    // Compass glow crest on backpack & chest
    visor.add_rounded_box([0.0, 1.24, -0.21], [0.09, 0.06, 0.04], NODE_SPINE_03);
    visor.add_rounded_box([0.0, 1.22, 0.28], [0.10, 0.05, 0.03], NODE_SPINE_03);
    // Belt band around waist
    accent.add_tapered_limb(
        [0.0, 0.92, 0.0],
        [0.0, 0.99, 0.0],
        0.205,
        0.205,
        14,
        NODE_PELVIS,
        NODE_SPINE_01,
        0.5,
    );

    // Neck + sculpted head + forward-facing visor (`-Z` forward)
    ceramic.add_tapered_limb(
        [0.0, 1.42, 0.0],
        [0.0, 1.54, 0.0],
        0.075,
        0.068,
        10,
        NODE_NECK,
        NODE_HEAD,
        0.6,
    );
    ceramic.add_sphere([0.0, 1.65, 0.0], [0.145, 0.165, 0.155], 14, 10, NODE_HEAD);
    accent.add_sphere([0.0, 1.71, 0.02], [0.158, 0.12, 0.165], 14, 8, NODE_HEAD);
    visor.add_rounded_box([0.0, 1.65, -0.14], [0.19, 0.065, 0.05], NODE_HEAD);

    // Left & right arms (shoulder -> upper arm -> elbow -> forearm -> hand)
    for (sign, sh, ua, fa) in [
        (-1.0_f32, NODE_SHOULDER_L, NODE_UPPER_ARM_L, NODE_FOREARM_L),
        (1.0_f32, NODE_SHOULDER_R, NODE_UPPER_ARM_R, NODE_FOREARM_R),
    ] {
        let sx = sign * 0.25;
        accent.add_sphere([sign * 0.22, 1.36, 0.0], [0.085, 0.075, 0.085], 10, 7, sh);
        coat.add_tapered_limb(
            [sx, 1.34, 0.0],
            [sx, 1.06, 0.0],
            0.068,
            0.056,
            10,
            ua,
            fa,
            0.18,
        );
        coat.add_tapered_limb(
            [sx, 1.06, 0.0],
            [sx, 0.80, 0.0],
            0.055,
            0.044,
            10,
            fa,
            fa,
            0.0,
        );
        accent.add_tapered_limb(
            [sx, 0.86, 0.0],
            [sx, 0.80, 0.0],
            0.054,
            0.050,
            10,
            fa,
            fa,
            0.0,
        );
        ceramic.add_sphere([sx, 0.76, 0.0], [0.048, 0.055, 0.048], 8, 6, fa);
    }

    // Left & right legs (pelvis -> thigh -> knee -> shin -> boot)
    for (sign, th, sh) in [
        (-1.0_f32, NODE_THIGH_L, NODE_SHIN_L),
        (1.0_f32, NODE_THIGH_R, NODE_SHIN_R),
    ] {
        let lx = sign * 0.11;
        coat.add_tapered_limb(
            [lx, 0.90, 0.0],
            [lx, 0.48, 0.0],
            0.088,
            0.068,
            10,
            th,
            sh,
            0.20,
        );
        coat.add_tapered_limb(
            [lx, 0.48, 0.0],
            [lx, 0.14, 0.0],
            0.066,
            0.054,
            10,
            sh,
            sh,
            0.0,
        );
        accent.add_tapered_limb(
            [lx, 0.22, 0.0],
            [lx, 0.03, 0.0],
            0.064,
            0.062,
            10,
            sh,
            sh,
            0.0,
        );
        accent.add_rounded_box([lx, 0.045, -0.045], [0.11, 0.09, 0.21], sh);
    }

    let mesh = Mesh {
        name: "ExplorerAvatar".into(),
        primitives: vec![
            coat.finish(),
            accent.finish(),
            ceramic.finish(),
            visor.finish(),
        ],
        weights: Vec::new(),
        target_names: Vec::new(),
    };

    let skin = Skin {
        name: "ExplorerSkeleton".into(),
        joints: (0..JOINT_COUNT).collect(),
        inverse_bind,
    };

    let clips = vec![
        build_idle_clip(),
        build_walk_clip(),
        build_run_clip(),
        build_crouch_clip(),
        build_airborne_clip(),
    ];

    Model {
        nodes,
        roots: vec![NODE_ROOT, NODE_MESH],
        meshes: vec![mesh],
        materials,
        textures: Vec::new(),
        images: Vec::new(),
        skins: vec![skin],
        clips,
    }
}

fn build_skeleton_nodes() -> Vec<Node> {
    let mut nodes = vec![
        node("root", None, vec![NODE_PELVIS], [0.0, 0.0, 0.0]),
        node(
            "pelvis",
            Some(NODE_ROOT),
            vec![NODE_SPINE_01, NODE_THIGH_L, NODE_THIGH_R],
            [0.0, 0.94, 0.0],
        ),
        node(
            "spine_01",
            Some(NODE_PELVIS),
            vec![NODE_SPINE_03],
            [0.0, 0.16, 0.0],
        ),
        node(
            "spine_03",
            Some(NODE_SPINE_01),
            vec![NODE_NECK, NODE_SHOULDER_L, NODE_SHOULDER_R],
            [0.0, 0.24, 0.0],
        ),
        node(
            "neck",
            Some(NODE_SPINE_03),
            vec![NODE_HEAD],
            [0.0, 0.12, 0.0],
        ),
        node("head", Some(NODE_NECK), vec![], [0.0, 0.12, 0.0]),
        node(
            "shoulder_l",
            Some(NODE_SPINE_03),
            vec![NODE_UPPER_ARM_L],
            [-0.21, 0.02, 0.0],
        ),
        node(
            "upper_arm_l",
            Some(NODE_SHOULDER_L),
            vec![NODE_FOREARM_L],
            [-0.04, -0.02, 0.0],
        ),
        node(
            "forearm_l",
            Some(NODE_UPPER_ARM_L),
            vec![],
            [0.0, -0.28, 0.0],
        ),
        node(
            "shoulder_r",
            Some(NODE_SPINE_03),
            vec![NODE_UPPER_ARM_R],
            [0.21, 0.02, 0.0],
        ),
        node(
            "upper_arm_r",
            Some(NODE_SHOULDER_R),
            vec![NODE_FOREARM_R],
            [0.04, -0.02, 0.0],
        ),
        node(
            "forearm_r",
            Some(NODE_UPPER_ARM_R),
            vec![],
            [0.0, -0.28, 0.0],
        ),
        node(
            "thigh_l",
            Some(NODE_PELVIS),
            vec![NODE_SHIN_L],
            [-0.11, -0.04, 0.0],
        ),
        node("shin_l", Some(NODE_THIGH_L), vec![], [0.0, -0.42, 0.0]),
        node(
            "thigh_r",
            Some(NODE_PELVIS),
            vec![NODE_SHIN_R],
            [0.11, -0.04, 0.0],
        ),
        node("shin_r", Some(NODE_THIGH_R), vec![], [0.0, -0.42, 0.0]),
        Node {
            name: "explorer_mesh".into(),
            parent: None,
            children: Vec::new(),
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
            mesh: Some(0),
            skin: Some(0),
            weights: None,
        },
    ];
    debug_assert_eq!(nodes.len(), NODE_MESH + 1);
    // Keep clippy/compiler happy without mutating nodes unnecessarily.
    let _ = &mut nodes;
    nodes
}

fn node(name: &str, parent: Option<usize>, children: Vec<usize>, translation: [f32; 3]) -> Node {
    Node {
        name: name.into(),
        parent,
        children,
        translation,
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0; 3],
        mesh: None,
        skin: None,
        weights: None,
    }
}

fn compute_rest_world_positions(nodes: &[Node]) -> Vec<[f32; 3]> {
    let mut pos = vec![[0.0f32; 3]; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        let p = n.parent.map_or([0.0; 3], |pi| pos[pi]);
        pos[i] = [
            p[0] + n.translation[0],
            p[1] + n.translation[1],
            p[2] + n.translation[2],
        ];
    }
    pos
}

struct PrimitiveBuilder {
    material: usize,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
}

impl PrimitiveBuilder {
    fn new(material: usize) -> Self {
        Self {
            material,
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
        }
    }

    fn push_vert(
        &mut self,
        p: [f32; 3],
        n: [f32; 3],
        uv: [f32; 2],
        j0: usize,
        j1: usize,
        w1: f32,
    ) -> u32 {
        let idx = self.positions.len() as u32;
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let inv = if len > 1e-6 { 1.0 / len } else { 1.0 };
        let b = w1.clamp(0.0, 1.0);
        let a = 1.0 - b;
        self.positions.push(p);
        self.normals.push([n[0] * inv, n[1] * inv, n[2] * inv]);
        self.uvs.push(uv);
        self.joints.push([j0 as u16, j1 as u16, 0, 0]);
        self.weights.push([a, b, 0.0, 0.0]);
        idx
    }

    #[allow(clippy::too_many_arguments)]
    fn add_tapered_limb(
        &mut self,
        from: [f32; 3],
        to: [f32; 3],
        r_from: f32,
        r_to: f32,
        segs: u32,
        j0: usize,
        j1: usize,
        end_blend: f32,
    ) {
        let rings = 4u32;
        let base = self.positions.len() as u32;
        for r in 0..=rings {
            let t = r as f32 / rings as f32;
            let rad = r_from + (r_to - r_from) * t;
            let cx = from[0] + (to[0] - from[0]) * t;
            let cy = from[1] + (to[1] - from[1]) * t;
            let cz = from[2] + (to[2] - from[2]) * t;
            let w1 = end_blend * t;
            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let a = u * TAU;
                let (sa, ca) = a.sin_cos();
                self.push_vert(
                    [cx + ca * rad, cy, cz + sa * rad],
                    [ca, 0.0, sa],
                    [u, t],
                    j0,
                    j1,
                    w1,
                );
            }
        }
        let stride = segs + 1;
        for r in 0..rings {
            for s in 0..segs {
                let a = base + r * stride + s;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                self.indices.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
        // End caps
        for (center, r_cap, ny, w_cap, flip) in [
            (from, r_from, -1.0_f32, 0.0_f32, false),
            (to, r_to, 1.0_f32, end_blend, true),
        ] {
            let c_idx = self.push_vert(center, [0.0, ny, 0.0], [0.5, 0.5], j0, j1, w_cap);
            let ring_start = self.positions.len() as u32;
            for s in 0..=segs {
                let a = (s as f32 / segs as f32) * TAU;
                let (sa, ca) = a.sin_cos();
                self.push_vert(
                    [center[0] + ca * r_cap, center[1], center[2] + sa * r_cap],
                    [0.0, ny, 0.0],
                    [0.5 + ca * 0.5, 0.5 + sa * 0.5],
                    j0,
                    j1,
                    w_cap,
                );
            }
            for s in 0..segs {
                let v0 = ring_start + s;
                let v1 = v0 + 1;
                if flip {
                    self.indices.extend_from_slice(&[c_idx, v1, v0]);
                } else {
                    self.indices.extend_from_slice(&[c_idx, v0, v1]);
                }
            }
        }
    }

    fn add_sphere(
        &mut self,
        center: [f32; 3],
        radii: [f32; 3],
        segs: u32,
        rings: u32,
        joint: usize,
    ) {
        let base = self.positions.len() as u32;
        for r in 0..=rings {
            let v = r as f32 / rings as f32;
            let phi = v * PI;
            let (sp, cp) = phi.sin_cos();
            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let theta = u * TAU;
                let (st, ct) = theta.sin_cos();
                let n = [sp * ct, cp, sp * st];
                self.push_vert(
                    [
                        center[0] + n[0] * radii[0],
                        center[1] + n[1] * radii[1],
                        center[2] + n[2] * radii[2],
                    ],
                    n,
                    [u, v],
                    joint,
                    joint,
                    0.0,
                );
            }
        }
        let stride = segs + 1;
        for r in 0..rings {
            for s in 0..segs {
                let a = base + r * stride + s;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                self.indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
    }

    fn add_rounded_box(&mut self, center: [f32; 3], size: [f32; 3], joint: usize) {
        let (hx, hy, hz) = (size[0] * 0.5, size[1] * 0.5, size[2] * 0.5);
        let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
            (
                [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
                [0.0, 0.0, 1.0],
            ),
            (
                [
                    [hx, -hy, -hz],
                    [-hx, -hy, -hz],
                    [-hx, hy, -hz],
                    [hx, hy, -hz],
                ],
                [0.0, 0.0, -1.0],
            ),
            (
                [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
                [1.0, 0.0, 0.0],
            ),
            (
                [
                    [-hx, -hy, -hz],
                    [-hx, -hy, hz],
                    [-hx, hy, hz],
                    [-hx, hy, -hz],
                ],
                [-1.0, 0.0, 0.0],
            ),
            (
                [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
                [0.0, 1.0, 0.0],
            ),
            (
                [
                    [-hx, -hy, -hz],
                    [hx, -hy, -hz],
                    [hx, -hy, hz],
                    [-hx, -hy, hz],
                ],
                [0.0, -1.0, 0.0],
            ),
        ];
        for (verts, n) in faces {
            let base = self.positions.len() as u32;
            let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
            for (v, uv) in verts.iter().zip(uvs) {
                self.push_vert(
                    [center[0] + v[0], center[1] + v[1], center[2] + v[2]],
                    n,
                    uv,
                    joint,
                    joint,
                    0.0,
                );
            }
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    fn finish(self) -> Primitive {
        Primitive {
            positions: self.positions,
            normals: self.normals,
            uvs: self.uvs,
            indices: self.indices,
            material: Some(self.material),
            joints: self.joints,
            weights: self.weights,
            targets: Vec::new(),
        }
    }
}

fn quat_euler_xyz(rx_deg: f32, ry_deg: f32, rz_deg: f32) -> [f32; 4] {
    let (sx, cx) = (rx_deg.to_radians() * 0.5).sin_cos();
    let (sy, cy) = (ry_deg.to_radians() * 0.5).sin_cos();
    let (sz, cz) = (rz_deg.to_radians() * 0.5).sin_cos();
    [
        sx * cy * cz + cx * sy * sz,
        cx * sy * cz - sx * cy * sz,
        cx * cy * sz + sx * sy * cz,
        cx * cy * cz - sx * sy * sz,
    ]
}

fn rot_channel(node: usize, duration: f32, keys: &[[f32; 3]]) -> Channel {
    let n = keys.len().max(2);
    let mut times = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n * 4);
    for (i, &[rx, ry, rz]) in keys.iter().enumerate() {
        times.push(duration * (i as f32 / (n - 1) as f32));
        values.extend_from_slice(&quat_euler_xyz(rx, ry, rz));
    }
    Channel {
        node,
        path: Path::Rotation,
        interpolation: Interpolation::Linear,
        times,
        values,
        width: 4,
    }
}

fn trans_channel(node: usize, duration: f32, keys: &[[f32; 3]]) -> Channel {
    let n = keys.len().max(2);
    let mut times = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n * 3);
    for (i, &p) in keys.iter().enumerate() {
        times.push(duration * (i as f32 / (n - 1) as f32));
        values.extend_from_slice(&p);
    }
    Channel {
        node,
        path: Path::Translation,
        interpolation: Interpolation::Linear,
        times,
        values,
        width: 3,
    }
}

fn build_idle_clip() -> Clip {
    let d = 2.4_f32;
    Clip {
        name: "locomotion_idle".into(),
        duration: d,
        channels: vec![
            trans_channel(
                NODE_PELVIS,
                d,
                &[[0.0, 0.94, 0.0], [0.0, 0.952, 0.0], [0.0, 0.94, 0.0]],
            ),
            rot_channel(
                NODE_SPINE_03,
                d,
                &[[0.0, 0.0, 0.0], [-2.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_UPPER_ARM_L,
                d,
                &[[2.0, 0.0, 5.0], [-2.0, 0.0, 7.5], [2.0, 0.0, 5.0]],
            ),
            rot_channel(
                NODE_UPPER_ARM_R,
                d,
                &[[-2.0, 0.0, -5.0], [2.0, 0.0, -7.5], [-2.0, 0.0, -5.0]],
            ),
            rot_channel(
                NODE_FOREARM_L,
                d,
                &[[-10.0, 0.0, 0.0], [-14.0, 0.0, 0.0], [-10.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_FOREARM_R,
                d,
                &[[-10.0, 0.0, 0.0], [-14.0, 0.0, 0.0], [-10.0, 0.0, 0.0]],
            ),
        ],
    }
}

fn build_walk_clip() -> Clip {
    let d = 0.92_f32;
    Clip {
        name: "locomotion_walk".into(),
        duration: d,
        channels: vec![
            trans_channel(
                NODE_PELVIS,
                d,
                &[
                    [0.0, 0.93, 0.0],
                    [0.0, 0.965, 0.0],
                    [0.0, 0.93, 0.0],
                    [0.0, 0.965, 0.0],
                    [0.0, 0.93, 0.0],
                ],
            ),
            rot_channel(
                NODE_SPINE_01,
                d,
                &[
                    [5.0, -6.0, 0.0],
                    [4.0, 0.0, 0.0],
                    [5.0, 6.0, 0.0],
                    [4.0, 0.0, 0.0],
                    [5.0, -6.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_THIGH_L,
                d,
                &[
                    [-26.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [24.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0],
                    [-26.0, 0.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_SHIN_L,
                d,
                &[
                    [10.0, 0.0, 0.0],
                    [34.0, 0.0, 0.0],
                    [12.0, 0.0, 0.0],
                    [26.0, 0.0, 0.0],
                    [10.0, 0.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_THIGH_R,
                d,
                &[
                    [24.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0],
                    [-26.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [24.0, 0.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_SHIN_R,
                d,
                &[
                    [12.0, 0.0, 0.0],
                    [26.0, 0.0, 0.0],
                    [10.0, 0.0, 0.0],
                    [34.0, 0.0, 0.0],
                    [12.0, 0.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_UPPER_ARM_L,
                d,
                &[
                    [22.0, 0.0, 6.0],
                    [0.0, 0.0, 6.0],
                    [-22.0, 0.0, 6.0],
                    [0.0, 0.0, 6.0],
                    [22.0, 0.0, 6.0],
                ],
            ),
            rot_channel(
                NODE_FOREARM_L,
                d,
                &[
                    [-18.0, 0.0, 0.0],
                    [-28.0, 0.0, 0.0],
                    [-36.0, 0.0, 0.0],
                    [-24.0, 0.0, 0.0],
                    [-18.0, 0.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_UPPER_ARM_R,
                d,
                &[
                    [-22.0, 0.0, -6.0],
                    [0.0, 0.0, -6.0],
                    [22.0, 0.0, -6.0],
                    [0.0, 0.0, -6.0],
                    [-22.0, 0.0, -6.0],
                ],
            ),
            rot_channel(
                NODE_FOREARM_R,
                d,
                &[
                    [-36.0, 0.0, 0.0],
                    [-24.0, 0.0, 0.0],
                    [-18.0, 0.0, 0.0],
                    [-28.0, 0.0, 0.0],
                    [-36.0, 0.0, 0.0],
                ],
            ),
        ],
    }
}

fn build_run_clip() -> Clip {
    let d = 0.58_f32;
    Clip {
        name: "locomotion_run".into(),
        duration: d,
        channels: vec![
            trans_channel(
                NODE_PELVIS,
                d,
                &[
                    [0.0, 0.89, 0.0],
                    [0.0, 0.99, 0.0],
                    [0.0, 0.89, 0.0],
                    [0.0, 0.99, 0.0],
                    [0.0, 0.89, 0.0],
                ],
            ),
            rot_channel(
                NODE_SPINE_01,
                d,
                &[
                    [15.0, -10.0, 0.0],
                    [13.0, 0.0, 0.0],
                    [15.0, 10.0, 0.0],
                    [13.0, 0.0, 0.0],
                    [15.0, -10.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_THIGH_L,
                d,
                &[
                    [-48.0, 0.0, 0.0],
                    [-8.0, 0.0, 0.0],
                    [40.0, 0.0, 0.0],
                    [-6.0, 0.0, 0.0],
                    [-48.0, 0.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_SHIN_L,
                d,
                &[
                    [28.0, 0.0, 0.0],
                    [72.0, 0.0, 0.0],
                    [24.0, 0.0, 0.0],
                    [62.0, 0.0, 0.0],
                    [28.0, 0.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_THIGH_R,
                d,
                &[
                    [40.0, 0.0, 0.0],
                    [-6.0, 0.0, 0.0],
                    [-48.0, 0.0, 0.0],
                    [-8.0, 0.0, 0.0],
                    [40.0, 0.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_SHIN_R,
                d,
                &[
                    [24.0, 0.0, 0.0],
                    [62.0, 0.0, 0.0],
                    [28.0, 0.0, 0.0],
                    [72.0, 0.0, 0.0],
                    [24.0, 0.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_UPPER_ARM_L,
                d,
                &[
                    [42.0, 0.0, 8.0],
                    [0.0, 0.0, 8.0],
                    [-44.0, 0.0, 8.0],
                    [0.0, 0.0, 8.0],
                    [42.0, 0.0, 8.0],
                ],
            ),
            rot_channel(
                NODE_FOREARM_L,
                d,
                &[
                    [-55.0, 0.0, 0.0],
                    [-72.0, 0.0, 0.0],
                    [-82.0, 0.0, 0.0],
                    [-65.0, 0.0, 0.0],
                    [-55.0, 0.0, 0.0],
                ],
            ),
            rot_channel(
                NODE_UPPER_ARM_R,
                d,
                &[
                    [-44.0, 0.0, -8.0],
                    [0.0, 0.0, -8.0],
                    [42.0, 0.0, -8.0],
                    [0.0, 0.0, -8.0],
                    [-44.0, 0.0, -8.0],
                ],
            ),
            rot_channel(
                NODE_FOREARM_R,
                d,
                &[
                    [-82.0, 0.0, 0.0],
                    [-65.0, 0.0, 0.0],
                    [-55.0, 0.0, 0.0],
                    [-72.0, 0.0, 0.0],
                    [-82.0, 0.0, 0.0],
                ],
            ),
        ],
    }
}

fn build_crouch_clip() -> Clip {
    let d = 1.6_f32;
    Clip {
        name: "locomotion_crouch".into(),
        duration: d,
        channels: vec![
            trans_channel(
                NODE_PELVIS,
                d,
                &[[0.0, 0.68, 0.0], [0.0, 0.695, 0.0], [0.0, 0.68, 0.0]],
            ),
            rot_channel(
                NODE_SPINE_01,
                d,
                &[[18.0, 0.0, 0.0], [16.0, 0.0, 0.0], [18.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_THIGH_L,
                d,
                &[[-46.0, 0.0, 0.0], [-44.0, 0.0, 0.0], [-46.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_SHIN_L,
                d,
                &[[68.0, 0.0, 0.0], [66.0, 0.0, 0.0], [68.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_THIGH_R,
                d,
                &[[-46.0, 0.0, 0.0], [-44.0, 0.0, 0.0], [-46.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_SHIN_R,
                d,
                &[[68.0, 0.0, 0.0], [66.0, 0.0, 0.0], [68.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_UPPER_ARM_L,
                d,
                &[[-14.0, 0.0, 12.0], [-12.0, 0.0, 14.0], [-14.0, 0.0, 12.0]],
            ),
            rot_channel(
                NODE_UPPER_ARM_R,
                d,
                &[
                    [-14.0, 0.0, -12.0],
                    [-12.0, 0.0, -14.0],
                    [-14.0, 0.0, -12.0],
                ],
            ),
        ],
    }
}

fn build_airborne_clip() -> Clip {
    let d = 0.8_f32;
    Clip {
        name: "locomotion_airborne".into(),
        duration: d,
        channels: vec![
            trans_channel(
                NODE_PELVIS,
                d,
                &[[0.0, 0.98, 0.0], [0.0, 1.02, 0.0], [0.0, 0.98, 0.0]],
            ),
            rot_channel(
                NODE_SPINE_01,
                d,
                &[[8.0, 0.0, 0.0], [12.0, 0.0, 0.0], [8.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_THIGH_L,
                d,
                &[[-38.0, 0.0, 0.0], [-44.0, 0.0, 0.0], [-38.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_SHIN_L,
                d,
                &[[56.0, 0.0, 0.0], [64.0, 0.0, 0.0], [56.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_THIGH_R,
                d,
                &[[-18.0, 0.0, 0.0], [-24.0, 0.0, 0.0], [-18.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_SHIN_R,
                d,
                &[[32.0, 0.0, 0.0], [40.0, 0.0, 0.0], [32.0, 0.0, 0.0]],
            ),
            rot_channel(
                NODE_UPPER_ARM_L,
                d,
                &[[-24.0, 0.0, 32.0], [-30.0, 0.0, 38.0], [-24.0, 0.0, 32.0]],
            ),
            rot_channel(
                NODE_UPPER_ARM_R,
                d,
                &[
                    [-24.0, 0.0, -32.0],
                    [-30.0, 0.0, -38.0],
                    [-24.0, 0.0, -32.0],
                ],
            ),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explorer_avatar_has_valid_skin_weights_and_five_locomotion_clips() {
        let model = build_explorer_avatar_model();
        assert_eq!(model.skins.len(), 1);
        assert_eq!(model.skins[0].joints.len(), JOINT_COUNT);
        assert_eq!(model.skins[0].inverse_bind.len(), JOINT_COUNT);
        assert_eq!(model.clips.len(), 5);
        let names: Vec<&str> = model.clips.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "locomotion_idle",
                "locomotion_walk",
                "locomotion_run",
                "locomotion_crouch",
                "locomotion_airborne",
            ]
        );
        let mesh = &model.meshes[0];
        assert_eq!(mesh.primitives.len(), 4);
        let total_verts: usize = mesh.primitives.iter().map(|p| p.positions.len()).sum();
        assert!(
            total_verts > 800,
            "expected detailed avatar mesh, got {total_verts} verts"
        );
        for prim in &mesh.primitives {
            assert_eq!(prim.positions.len(), prim.normals.len());
            assert_eq!(prim.positions.len(), prim.uvs.len());
            assert_eq!(prim.positions.len(), prim.joints.len());
            assert_eq!(prim.positions.len(), prim.weights.len());
            for w in &prim.weights {
                let s = w[0] + w[1] + w[2] + w[3];
                assert!(
                    (s - 1.0).abs() < 1e-4,
                    "skin weights must sum to 1, got {s}"
                );
            }
            for &idx in &prim.indices {
                assert!((idx as usize) < prim.positions.len());
            }
        }
    }
}
