//! Procedural open-world terrain splatmap baker and foliage/landmark mesh builders shared by
//! [`super::stage_bridge::StageRendererBridge`].

use ganbate_runtime::terrain::{SPLAT_CLIFF, SPLAT_GRASS, SPLAT_SAND, SPLAT_STONE, TerrainField};

use super::math::V3;

pub type RawMesh = (Vec<V3>, Vec<V3>, Vec<[f32; 2]>, Vec<u32>);

/// Bakes the 4-channel biome splatmap (`sand`, `grass`, `stone`, `cliff`) + carved courtyard
/// flagstones, stratified basalt cliffs, shoreline wetness, and slope micro-AO into an sRGB RGBA8
/// terrain albedo texture (PBR-calibrated so sunlit stone never clips to white).
pub fn bake_terrain_splat_rgba(terrain: &TerrainField, size: u32) -> Vec<u8> {
    let (span_x, span_z) = terrain.world_span();
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    for py in 0..size {
        let v = py as f32 / (size - 1).max(1) as f32;
        let wz = terrain.origin_z + v * span_z;
        for px in 0..size {
            let u = px as f32 / (size - 1).max(1) as f32;
            let wx = terrain.origin_x + u * span_x;
            let sp = terrain.splat_at(wx, wz);
            let h = terrain.height_at(wx, wz);
            let nrm = terrain.normal_at(wx, wz);

            let macro_var = ((wx * 0.11).sin() * (wz * 0.11).cos()) * 0.5 + 0.5;
            let micro_grain =
                ((wx * 1.15 + wz * 0.73).sin() * (wz * 1.27 - wx * 0.61).cos()) * 0.04;

            let tx = (wx * 0.5).rem_euclid(1.0);
            let tz = (wz * 0.5).rem_euclid(1.0);
            let grout = if !(0.06..=0.94).contains(&tx) || !(0.06..=0.94).contains(&tz) {
                0.72
            } else {
                let tile_id = ((wx * 0.5).floor() as i32 * 31) ^ ((wz * 0.5).floor() as i32 * 17);
                0.94 + ((tile_id.unsigned_abs() % 7) as f32) * 0.018
            };
            let dist = (wx * wx + wz * wz).sqrt();
            let ring_accent = if (dist - 10.5).abs() < 0.45 {
                0.84
            } else {
                1.0
            };

            let strata = 0.86 + ((h * 2.4 + macro_var * 1.8).sin() * 0.14);

            let sand = [0.58 + macro_var * 0.05, 0.48 + macro_var * 0.04, 0.33];
            let grass = [
                0.15 + macro_var * 0.06,
                0.33 + macro_var * 0.07,
                0.13 + macro_var * 0.03,
            ];
            let stone = [
                0.35 * grout * ring_accent,
                0.34 * grout * ring_accent,
                0.32 * grout * ring_accent,
            ];
            let cliff = [0.20 * strata, 0.21 * strata, 0.24 * strata];

            let mut r = sand[0] * sp[SPLAT_SAND]
                + grass[0] * sp[SPLAT_GRASS]
                + stone[0] * sp[SPLAT_STONE]
                + cliff[0] * sp[SPLAT_CLIFF];
            let mut g = sand[1] * sp[SPLAT_SAND]
                + grass[1] * sp[SPLAT_GRASS]
                + stone[1] * sp[SPLAT_STONE]
                + cliff[1] * sp[SPLAT_CLIFF];
            let mut b = sand[2] * sp[SPLAT_SAND]
                + grass[2] * sp[SPLAT_GRASS]
                + stone[2] * sp[SPLAT_STONE]
                + cliff[2] * sp[SPLAT_CLIFF];

            let above_sea = h - terrain.sea_level_y;
            let wet = if above_sea < 0.08 {
                0.68
            } else if above_sea < 0.75 {
                0.68 + ((above_sea - 0.08) / 0.67) * 0.32
            } else {
                1.0
            };
            let slope_ao = 0.78 + nrm[1].clamp(0.0, 1.0) * 0.22;

            r = ((r + micro_grain) * wet * slope_ao).clamp(0.0, 1.0);
            g = ((g + micro_grain) * wet * slope_ao).clamp(0.0, 1.0);
            b = ((b + micro_grain) * wet * slope_ao).clamp(0.0, 1.0);

            let off = ((py * size + px) * 4) as usize;
            rgba[off] = (r * 255.0).round() as u8;
            rgba[off + 1] = (g * 255.0).round() as u8;
            rgba[off + 2] = (b * 255.0).round() as u8;
            rgba[off + 3] = 255;
        }
    }
    rgba
}

pub fn build_plane_mesh(w: f32, d: f32) -> RawMesh {
    let hw = w * 0.5;
    let hd = d * 0.5;
    (
        vec![
            [-hw, 0.0, -hd],
            [hw, 0.0, -hd],
            [hw, 0.0, hd],
            [-hw, 0.0, hd],
        ],
        vec![[0.0, 1.0, 0.0]; 4],
        vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        vec![0, 3, 1, 1, 3, 2],
    )
}

pub fn build_quad_mesh() -> RawMesh {
    (
        vec![
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ],
        vec![[0.0, 0.0, 1.0]; 4],
        vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        vec![0, 1, 2, 0, 2, 3],
    )
}

pub fn build_box_mesh(sx: f32, sy: f32, sz: f32) -> RawMesh {
    let (hx, hy, hz) = (sx * 0.5, sy * 0.5, sz * 0.5);
    let faces: [([V3; 4], V3); 6] = [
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
    let mut pos = Vec::with_capacity(24);
    let mut norm = Vec::with_capacity(24);
    let mut uv = Vec::with_capacity(24);
    let mut idx = Vec::with_capacity(36);
    for (verts, n) in faces {
        let base = pos.len() as u32;
        pos.extend_from_slice(&verts);
        norm.extend_from_slice(&[n; 4]);
        uv.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (pos, norm, uv, idx)
}

pub fn build_sphere_mesh(radius: f32, segs: u32, rings: u32) -> RawMesh {
    let mut pos = Vec::new();
    let mut norm = Vec::new();
    let mut uv = Vec::new();
    let mut idx = Vec::new();
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let theta = u * std::f32::consts::TAU;
            let (st, ct) = theta.sin_cos();
            let n = [sp * ct, cp, sp * st];
            pos.push([n[0] * radius, n[1] * radius, n[2] * radius]);
            norm.push(n);
            uv.push([u, v]);
        }
    }
    let row = segs + 1;
    for r in 0..rings {
        for s in 0..segs {
            let a = r * row + s;
            let b = a + 1;
            let c = a + row;
            let d = c + 1;
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    (pos, norm, uv, idx)
}

pub fn build_cylinder_mesh(r_bot: f32, r_top: f32, height: f32, segs: u32) -> RawMesh {
    let mut pos = Vec::new();
    let mut norm = Vec::new();
    let mut uv = Vec::new();
    let mut idx = Vec::new();
    for s in 0..=segs {
        let u = s as f32 / segs as f32;
        let a = u * std::f32::consts::TAU;
        let (sa, ca) = a.sin_cos();
        pos.push([ca * r_bot, 0.0, sa * r_bot]);
        norm.push([ca, 0.15, sa]);
        uv.push([u, 0.0]);
        pos.push([ca * r_top, height, sa * r_top]);
        norm.push([ca, 0.15, sa]);
        uv.push([u, 1.0]);
    }
    for s in 0..segs {
        let b = s * 2;
        idx.extend_from_slice(&[b, b + 2, b + 1, b + 1, b + 2, b + 3]);
    }
    (pos, norm, uv, idx)
}

pub fn build_grass_tuft_mesh() -> RawMesh {
    let mut pos = Vec::new();
    let mut norm = Vec::new();
    let mut uv = Vec::new();
    let mut idx = Vec::new();
    for k in 0..3 {
        let a = (k as f32) * std::f32::consts::FRAC_PI_3;
        let (sa, ca) = a.sin_cos();
        let w = 0.28;
        let h = 0.62;
        let base = pos.len() as u32;
        pos.push([-ca * w, 0.0, -sa * w]);
        pos.push([ca * w, 0.0, sa * w]);
        pos.push([0.0, h, 0.0]);
        norm.extend_from_slice(&[[0.0, 1.0, 0.0]; 3]);
        uv.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]);
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 1]);
    }
    (pos, norm, uv, idx)
}

pub fn bake_soft_glow_rgba(size: u32) -> Vec<u8> {
    let mut out = vec![0u8; (size * size * 4) as usize];
    let half = (size as f32 - 1.0) * 0.5;
    for y in 0..size {
        for x in 0..size {
            let dx = (x as f32 - half) / half.max(1.0);
            let dy = (y as f32 - half) / half.max(1.0);
            let r2 = dx * dx + dy * dy;
            let falloff = (1.0 - r2).max(0.0).powi(2);
            let off = ((y * size + x) * 4) as usize;
            let c = (falloff.sqrt() * 255.0).round() as u8;
            out[off] = 255;
            out[off + 1] = 245;
            out[off + 2] = 225;
            out[off + 3] = c;
        }
    }
    out
}

pub fn build_cherry_canopy_mesh() -> RawMesh {
    let lobes: [(V3, f32); 4] = [
        ([0.0, 0.55, 0.0], 1.55),
        ([1.05, 0.05, 0.45], 1.18),
        ([-0.95, 0.12, 0.55], 1.15),
        ([0.1, 0.0, -1.05], 1.22),
    ];
    let mut pos = Vec::new();
    let mut norm = Vec::new();
    let mut uv = Vec::new();
    let mut idx = Vec::new();
    for (offset, radius) in lobes {
        let (lp, ln, lu, li) = build_sphere_mesh(radius, 9, 6);
        let base = pos.len() as u32;
        for p in lp {
            pos.push([p[0] + offset[0], p[1] * 0.78 + offset[1], p[2] + offset[2]]);
        }
        norm.extend(ln);
        uv.extend(lu);
        idx.extend(li.into_iter().map(|i| i + base));
    }
    (pos, norm, uv, idx)
}
