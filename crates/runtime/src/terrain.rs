//! Editable open-world heightfield terrain (`TerrainField`) with 4-channel biome splatmaps,
//! Studio sculpting brushes, `ganbate-physics::mesh::Heightfield` collider export, and multi-LOD
//! chunked triangle mesh extraction.

use std::sync::Arc;

use ganbate_physics::math::Vec3 as PhysVec3;
use ganbate_physics::mesh::Heightfield;
use ganbate_physics::shape::Shape;
use ganbate_physics::world::{BodyDesc, BodyId, BodyKind, ColliderDesc, PhysicsWorld};

use crate::math::{Vec3, normalize3};

/// Biome splat channel indices (`[sand, grass, stone, cliff]`, normalized to sum to 1.0).
pub const SPLAT_SAND: usize = 0;
pub const SPLAT_GRASS: usize = 1;
pub const SPLAT_STONE: usize = 2;
pub const SPLAT_CLIFF: usize = 3;

/// Studio terrain sculpting brush operations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SculptBrush {
    Raise,
    Lower,
    Smooth,
    Flatten { target_y: f32 },
}

/// Chunked indexed triangle mesh generated from a heightfield patch at a chosen LOD stride.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainMeshPatch {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<[f32; 2]>,
    pub splats: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub lod_step: u32,
}

/// Editable heightfield terrain with deterministic bilinear queries, splatmaps, and physics export.
#[derive(Clone, Debug)]
pub struct TerrainField {
    pub columns: u32,
    pub rows: u32,
    pub cell_size_m: f32,
    pub origin_x: f32,
    pub origin_z: f32,
    pub sea_level_y: f32,
    pub revision: u64,
    pub heights: Vec<f32>,
    pub splats: Vec<[f32; 4]>,
}

impl TerrainField {
    /// Creates a flat terrain centered at `(0, 0)` spanning `(columns-1)*cell_size_m` meters per side.
    pub fn flat(
        columns: u32,
        rows: u32,
        cell_size_m: f32,
        elevation_y: f32,
    ) -> Result<Self, String> {
        if columns < 2 || rows < 2 {
            return Err("terrain requires at least 2x2 samples".into());
        }
        if !cell_size_m.is_finite() || cell_size_m <= 0.0 {
            return Err("terrain cell_size_m must be positive".into());
        }
        let n = columns as usize * rows as usize;
        let half_x = (columns - 1) as f32 * cell_size_m * 0.5;
        let half_z = (rows - 1) as f32 * cell_size_m * 0.5;
        let mut field = Self {
            columns,
            rows,
            cell_size_m,
            origin_x: -half_x,
            origin_z: -half_z,
            sea_level_y: 0.0,
            revision: 1,
            heights: vec![elevation_y; n],
            splats: vec![[0.0, 1.0, 0.0, 0.0]; n],
        };
        field.recompute_splatmaps();
        Ok(field)
    }

    /// Generates a deterministic coastal archipelago island with a flat central simulation courtyard
    /// plateau around `(0, 0)`, rolling meadows, rocky ridges, and a harbor lagoon descending cleanly
    /// below `sea_level_y`.
    pub fn generate_coastal_island(
        columns: u32,
        rows: u32,
        cell_size_m: f32,
        seed: u64,
    ) -> Result<Self, String> {
        let mut field = Self::flat(columns, rows, cell_size_m, 0.0)?;
        let span_x = (columns - 1) as f32 * cell_size_m;
        let span_z = (rows - 1) as f32 * cell_size_m;
        let island_radius = span_x.min(span_z) * 0.44;

        for j in 0..rows {
            for i in 0..columns {
                let wx = field.origin_x + i as f32 * cell_size_m;
                let wz = field.origin_z + j as f32 * cell_size_m;
                let dist = (wx * wx + wz * wz).sqrt();

                // Smooth island radial envelope dropping beneath sea level at the coast.
                let radial = 1.0 - smoothstep(island_radius * 0.55, island_radius, dist);
                let macro_hills = fbm2d(wx * 0.0065, wz * 0.0065, seed, 4) * 26.0;
                let ridge_detail = fbm2d(wx * 0.022, wz * 0.022, seed ^ 0x9e37_79b9, 3) * 4.2;

                // Carve a calm southern harbor lagoon (+Z, centered around x=12, z=44) and raise northern cliffs (-Z).
                let bay_dist = ((wx - 12.0).powi(2) + (wz - 48.0).powi(2)).sqrt();
                let bay_cut = (1.0 - smoothstep(14.0, 48.0, bay_dist)) * 12.5;
                let north_ridge = smoothstep(-10.0, -island_radius * 0.55, wz) * 14.0;

                let raw_h =
                    -3.8 + radial * (5.2 + macro_hills + ridge_detail + north_ridge) - bay_cut;

                // Blend a clean, level stone courtyard plateau (`y = 2.0 m`, radius `18 m`) at origin.
                let courtyard_blend = 1.0 - smoothstep(14.0, 26.0, dist);
                let h = raw_h * (1.0 - courtyard_blend) + 2.0 * courtyard_blend;

                field.heights[(j * columns + i) as usize] = h;
            }
        }
        field.recompute_splatmaps();
        Ok(field)
    }

    pub fn world_span(&self) -> (f32, f32) {
        (
            (self.columns - 1) as f32 * self.cell_size_m,
            (self.rows - 1) as f32 * self.cell_size_m,
        )
    }

    /// Bilinearly interpolates world elevation at `(world_x, world_z)`.
    pub fn height_at(&self, world_x: f32, world_z: f32) -> f32 {
        let fx =
            ((world_x - self.origin_x) / self.cell_size_m).clamp(0.0, (self.columns - 1) as f32);
        let fz = ((world_z - self.origin_z) / self.cell_size_m).clamp(0.0, (self.rows - 1) as f32);
        let i0 = (fx.floor() as u32).min(self.columns - 2);
        let j0 = (fz.floor() as u32).min(self.rows - 2);
        let tx = fx - i0 as f32;
        let tz = fz - j0 as f32;

        let h00 = self.sample_raw(i0, j0);
        let h10 = self.sample_raw(i0 + 1, j0);
        let h01 = self.sample_raw(i0, j0 + 1);
        let h11 = self.sample_raw(i0 + 1, j0 + 1);

        let a = h00 + (h10 - h00) * tx;
        let b = h01 + (h11 - h01) * tx;
        a + (b - a) * tz
    }

    /// Casts a world-space ray `(origin, dir)` against this heightfield up to `max_dist` metres
    /// using coarse ray-marching followed by binary-search refinement.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<Vec3> {
        let dir = normalize3(dir);
        let limit = max_dist.clamp(1.0, 1000.0);
        let step = (self.cell_size_m * 0.45).clamp(0.4, 2.5);
        let (span_x, span_z) = self.world_span();
        let max_x = self.origin_x + span_x;
        let max_z = self.origin_z + span_z;

        let mut prev_t = 0.0f32;
        let mut prev_diff = origin[1] - self.height_at(origin[0], origin[2]);
        let mut t = step;
        while t <= limit {
            let p = [
                origin[0] + dir[0] * t,
                origin[1] + dir[1] * t,
                origin[2] + dir[2] * t,
            ];
            let inside =
                p[0] >= self.origin_x && p[0] <= max_x && p[2] >= self.origin_z && p[2] <= max_z;
            let diff = p[1] - self.height_at(p[0], p[2]);
            if inside && diff <= 0.0 && prev_diff >= 0.0 {
                let mut lo = prev_t;
                let mut hi = t;
                for _ in 0..8 {
                    let mid = 0.5 * (lo + hi);
                    let mp = [
                        origin[0] + dir[0] * mid,
                        origin[1] + dir[1] * mid,
                        origin[2] + dir[2] * mid,
                    ];
                    if mp[1] > self.height_at(mp[0], mp[2]) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let hit_t = 0.5 * (lo + hi);
                let hx = origin[0] + dir[0] * hit_t;
                let hz = origin[2] + dir[2] * hit_t;
                return Some([hx, self.height_at(hx, hz), hz]);
            }
            prev_t = t;
            prev_diff = diff;
            t += step;
        }
        None
    }

    /// Computes the unit surface normal at `(world_x, world_z)` via central finite differences.
    pub fn normal_at(&self, world_x: f32, world_z: f32) -> Vec3 {
        let eps = (self.cell_size_m * 0.5).max(0.1);
        let hl = self.height_at(world_x - eps, world_z);
        let hr = self.height_at(world_x + eps, world_z);
        let hd = self.height_at(world_x, world_z - eps);
        let hu = self.height_at(world_x, world_z + eps);
        normalize3([hl - hr, 2.0 * eps, hd - hu])
    }

    /// Returns interpolated 4-channel biome splat weights `[sand, grass, stone, cliff]`.
    pub fn splat_at(&self, world_x: f32, world_z: f32) -> [f32; 4] {
        let fx =
            ((world_x - self.origin_x) / self.cell_size_m).clamp(0.0, (self.columns - 1) as f32);
        let fz = ((world_z - self.origin_z) / self.cell_size_m).clamp(0.0, (self.rows - 1) as f32);
        let i = (fx.round() as u32).min(self.columns - 1);
        let j = (fz.round() as u32).min(self.rows - 1);
        self.splats[(j * self.columns + i) as usize]
    }

    /// Applies an interactive Studio sculpting brush and refreshes affected splatmap weights.
    pub fn sculpt_brush(
        &mut self,
        brush: SculptBrush,
        center_x: f32,
        center_z: f32,
        radius_m: f32,
        strength: f32,
    ) {
        if !radius_m.is_finite() || radius_m <= 0.0 || !strength.is_finite() {
            return;
        }
        let min_i = (((center_x - radius_m - self.origin_x) / self.cell_size_m).floor() as i64)
            .clamp(0, (self.columns - 1) as i64) as u32;
        let max_i = (((center_x + radius_m - self.origin_x) / self.cell_size_m).ceil() as i64)
            .clamp(0, (self.columns - 1) as i64) as u32;
        let min_j = (((center_z - radius_m - self.origin_z) / self.cell_size_m).floor() as i64)
            .clamp(0, (self.rows - 1) as i64) as u32;
        let max_j = (((center_z + radius_m - self.origin_z) / self.cell_size_m).ceil() as i64)
            .clamp(0, (self.rows - 1) as i64) as u32;

        let snapshot = matches!(brush, SculptBrush::Smooth).then(|| self.heights.clone());

        for j in min_j..=max_j {
            for i in min_i..=max_i {
                let wx = self.origin_x + i as f32 * self.cell_size_m;
                let wz = self.origin_z + j as f32 * self.cell_size_m;
                let dist = ((wx - center_x).powi(2) + (wz - center_z).powi(2)).sqrt();
                if dist >= radius_m {
                    continue;
                }
                let falloff = 1.0 - smoothstep(0.0, radius_m, dist);
                let idx = (j * self.columns + i) as usize;
                match brush {
                    SculptBrush::Raise => self.heights[idx] += strength * falloff,
                    SculptBrush::Lower => self.heights[idx] -= strength * falloff,
                    SculptBrush::Flatten { target_y } => {
                        let a = (strength * falloff).clamp(0.0, 1.0);
                        self.heights[idx] += (target_y - self.heights[idx]) * a;
                    }
                    SculptBrush::Smooth => {
                        if let Some(ref src) = snapshot {
                            let mut sum = 0.0f32;
                            let mut cnt = 0.0f32;
                            for dj in -1i32..=1 {
                                for di in -1i32..=1 {
                                    let ni =
                                        (i as i32 + di).clamp(0, (self.columns - 1) as i32) as u32;
                                    let nj =
                                        (j as i32 + dj).clamp(0, (self.rows - 1) as i32) as u32;
                                    sum += src[(nj * self.columns + ni) as usize];
                                    cnt += 1.0;
                                }
                            }
                            let avg = sum / cnt;
                            let a = (strength * falloff).clamp(0.0, 1.0);
                            self.heights[idx] += (avg - self.heights[idx]) * a;
                        }
                    }
                }
            }
        }
        self.revision = self.revision.wrapping_add(1);
        self.recompute_splatmaps();
    }

    /// Recomputes biome splatmap channels (`[sand, grass, stone, cliff]`) from elevation & slope.
    pub fn recompute_splatmaps(&mut self) {
        for j in 0..self.rows {
            for i in 0..self.columns {
                let wx = self.origin_x + i as f32 * self.cell_size_m;
                let wz = self.origin_z + j as f32 * self.cell_size_m;
                let h = self.sample_raw(i, j);
                let n = self.normal_at(wx, wz);

                let cliff = smoothstep(0.82, 0.58, n[1]);
                let sand = (1.0 - smoothstep(self.sea_level_y + 0.4, self.sea_level_y + 2.2, h))
                    * (1.0 - cliff);
                let dist_origin = (wx * wx + wz * wz).sqrt();
                let courtyard = (1.0 - smoothstep(14.0, 22.0, dist_origin)) * (1.0 - cliff);
                let highland_stone = smoothstep(14.0, 24.0, h) * (1.0 - cliff);
                let stone = (courtyard + highland_stone).min(1.0);
                let grass = (1.0 - cliff - sand - stone).max(0.0);

                let sum = (sand + grass + stone + cliff).max(1e-5);
                self.splats[(j * self.columns + i) as usize] =
                    [sand / sum, grass / sum, stone / sum, cliff / sum];
            }
        }
    }

    /// Builds a `ganbate-physics` [`Heightfield`] collider matching this terrain 1:1.
    pub fn build_physics_heightfield(&self) -> Result<Arc<Heightfield>, String> {
        let hf = Heightfield::new(
            self.columns,
            self.rows,
            self.heights.clone(),
            PhysVec3::new(self.cell_size_m, 1.0, self.cell_size_m),
        )?;
        Ok(Arc::new(hf))
    }

    /// Installs this terrain as a static [`Shape::Heightfield`] body inside `world` at its exact
    /// world origin `(origin_x, 0.0, origin_z)`.
    pub fn attach_to_physics(&self, world: &mut PhysicsWorld) -> Result<BodyId, String> {
        let hf = self.build_physics_heightfield()?;
        let body = world.create_body(&BodyDesc {
            kind: BodyKind::Static,
            position: PhysVec3::new(self.origin_x, 0.0, self.origin_z),
            ..BodyDesc::default()
        })?;
        world.add_collider(body, &ColliderDesc::new(Shape::Heightfield(hf)))?;
        Ok(body)
    }

    /// Extracts an indexed triangle mesh for a world-space rectangle at `lod_step` (`1` = full
    /// detail, `2` = half, `4` = HLOD).
    pub fn build_mesh_patch(
        &self,
        min_x: f32,
        min_z: f32,
        max_x: f32,
        max_z: f32,
        lod_step: u32,
    ) -> TerrainMeshPatch {
        let step = lod_step.max(1);
        let i0 = (((min_x - self.origin_x) / self.cell_size_m).floor() as i64)
            .clamp(0, (self.columns - 2) as i64) as u32;
        let j0 = (((min_z - self.origin_z) / self.cell_size_m).floor() as i64)
            .clamp(0, (self.rows - 2) as i64) as u32;
        let i1 = (((max_x - self.origin_x) / self.cell_size_m).ceil() as i64)
            .clamp((i0 + 1) as i64, (self.columns - 1) as i64) as u32;
        let j1 = (((max_z - self.origin_z) / self.cell_size_m).ceil() as i64)
            .clamp((j0 + 1) as i64, (self.rows - 1) as i64) as u32;

        let mut xs = Vec::new();
        let mut i = i0;
        while i < i1 {
            xs.push(i);
            i += step;
        }
        xs.push(i1);

        let mut zs = Vec::new();
        let mut j = j0;
        while j < j1 {
            zs.push(j);
            j += step;
        }
        zs.push(j1);

        let nx = xs.len();
        let nz = zs.len();
        let mut positions = Vec::with_capacity(nx * nz);
        let mut normals = Vec::with_capacity(nx * nz);
        let mut uvs = Vec::with_capacity(nx * nz);
        let mut splats = Vec::with_capacity(nx * nz);
        let (span_x, span_z) = self.world_span();

        for &gj in &zs {
            for &gi in &xs {
                let wx = self.origin_x + gi as f32 * self.cell_size_m;
                let wz = self.origin_z + gj as f32 * self.cell_size_m;
                let wy = self.sample_raw(gi, gj);
                positions.push([wx, wy, wz]);
                normals.push(self.normal_at(wx, wz));
                uvs.push([
                    (wx - self.origin_x) / span_x.max(1.0),
                    (wz - self.origin_z) / span_z.max(1.0),
                ]);
                splats.push(self.splats[(gj * self.columns + gi) as usize]);
            }
        }

        let mut indices = Vec::with_capacity((nx - 1) * (nz - 1) * 6);
        for r in 0..(nz - 1) {
            for c in 0..(nx - 1) {
                let v00 = (r * nx + c) as u32;
                let v10 = v00 + 1;
                let v01 = ((r + 1) * nx + c) as u32;
                let v11 = v01 + 1;
                // Counter-clockwise +Y upward facing winding.
                indices.extend_from_slice(&[v00, v01, v10, v10, v01, v11]);
            }
        }

        TerrainMeshPatch {
            positions,
            normals,
            uvs,
            splats,
            indices,
            lod_step: step,
        }
    }

    #[inline]
    fn sample_raw(&self, i: u32, j: u32) -> f32 {
        self.heights[(j * self.columns + i) as usize]
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() <= 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash2d(ix: i32, iz: i32, seed: u64) -> f32 {
    let mut x = (ix as i64 as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((iz as i64 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ seed;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x >> 40) as f32 / ((1u64 << 24) as f32)
}

fn value_noise2d(x: f32, z: f32, seed: u64) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fz = z - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let a = hash2d(ix, iz, seed);
    let b = hash2d(ix + 1, iz, seed);
    let c = hash2d(ix, iz + 1, seed);
    let d = hash2d(ix + 1, iz + 1, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uz
}

fn fbm2d(mut x: f32, mut z: f32, seed: u64, octaves: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    for o in 0..octaves {
        sum += value_noise2d(x, z, seed.wrapping_add(u64::from(o) * 1013)) * amp;
        norm += amp;
        x *= 2.03;
        z *= 2.03;
        amp *= 0.5;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}
