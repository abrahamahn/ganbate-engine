//! Rule-based instanced biome foliage scattering (`FoliageRule`, `scatter_foliage_cell`) and
//! `ganbate-jobs` SIMD distance/LOD culling with deterministic wind sway.

use ganbate_jobs::cull::{Aabb, AabbSoa8, CullConfig, Frustum, cull_frustum_soa, pack_aabbs_soa};

use crate::math::Vec3;
use crate::terrain::{SPLAT_GRASS, SPLAT_SAND, SPLAT_STONE, TerrainField};

/// Placement & LOD rule for one vegetation or biome prop species.
#[derive(Clone, Debug, PartialEq)]
pub struct FoliageRule {
    pub species_id: String,
    /// Target spawn attempts per `100 m²` (`10 m × 10 m`).
    pub density_per_100m2: f32,
    pub min_altitude: f32,
    pub max_altitude: f32,
    /// Minimum surface normal Y (`cos(max_slope)`).
    pub min_slope_cos: f32,
    /// Which splat channel (`0=sand, 1=grass, 2=stone, 3=cliff`) must exceed `min_splat_weight`.
    pub biome_channel: usize,
    pub min_splat_weight: f32,
    pub min_spacing_m: f32,
    pub scale_range: [f32; 2],
    pub bounding_radius_m: f32,
    pub lod0_dist_m: f32,
    pub lod1_dist_m: f32,
    pub cull_dist_m: f32,
    pub wind_sway: f32,
}

impl FoliageRule {
    pub fn coastal_cherry_tree() -> Self {
        Self {
            species_id: "coastal_cherry_tree".into(),
            density_per_100m2: 0.45,
            min_altitude: 2.2,
            max_altitude: 22.0,
            min_slope_cos: 0.78,
            biome_channel: SPLAT_GRASS,
            min_splat_weight: 0.45,
            min_spacing_m: 6.5,
            scale_range: [0.85, 1.35],
            bounding_radius_m: 4.5,
            lod0_dist_m: 55.0,
            lod1_dist_m: 140.0,
            cull_dist_m: 320.0,
            wind_sway: 0.16,
        }
    }

    pub fn meadow_grass_tuft() -> Self {
        Self {
            species_id: "meadow_grass_tuft".into(),
            density_per_100m2: 9.0,
            min_altitude: 1.5,
            max_altitude: 18.0,
            min_slope_cos: 0.72,
            biome_channel: SPLAT_GRASS,
            min_splat_weight: 0.50,
            min_spacing_m: 1.4,
            scale_range: [0.75, 1.3],
            bounding_radius_m: 0.65,
            lod0_dist_m: 28.0,
            lod1_dist_m: 60.0,
            cull_dist_m: 95.0,
            wind_sway: 0.35,
        }
    }

    pub fn coastal_boulder() -> Self {
        Self {
            species_id: "coastal_boulder".into(),
            density_per_100m2: 0.35,
            min_altitude: -0.2,
            max_altitude: 28.0,
            min_slope_cos: 0.55,
            biome_channel: SPLAT_SAND,
            min_splat_weight: 0.25,
            min_spacing_m: 5.0,
            scale_range: [0.7, 1.8],
            bounding_radius_m: 1.6,
            lod0_dist_m: 65.0,
            lod1_dist_m: 160.0,
            cull_dist_m: 340.0,
            wind_sway: 0.0,
        }
    }

    pub fn highland_lantern_stone() -> Self {
        Self {
            species_id: "highland_stone_cairn".into(),
            density_per_100m2: 0.15,
            min_altitude: 8.0,
            max_altitude: 30.0,
            min_slope_cos: 0.80,
            biome_channel: SPLAT_STONE,
            min_splat_weight: 0.25,
            min_spacing_m: 10.0,
            scale_range: [0.9, 1.25],
            bounding_radius_m: 1.2,
            lod0_dist_m: 60.0,
            lod1_dist_m: 150.0,
            cull_dist_m: 280.0,
            wind_sway: 0.0,
        }
    }
}

/// Deterministic scattered vegetation instance in world coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct FoliageInstance {
    pub species_index: u16,
    pub position: Vec3,
    pub normal: Vec3,
    pub yaw_rad: f32,
    pub scale: f32,
    pub wind_phase: f32,
    pub bounding_radius: f32,
}

/// Level-of-detail visibility bucket produced per frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoliageLod {
    Lod0,
    Lod1,
    Impostor,
}

/// Visible foliage summary produced after frustum + distance + LOD culling.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FoliageCullSummary {
    pub total_instances: usize,
    pub lod0_visible: usize,
    pub lod1_visible: usize,
    pub impostor_visible: usize,
    pub culled: usize,
}

/// Deterministically scatters instanced foliage inside world cell `[min_x..max_x] × [min_z..max_z]`
/// respecting altitude, slope, biome splat weights, and minimum spacing constraints.
pub fn scatter_foliage_cell(
    terrain: &TerrainField,
    min_x: f32,
    min_z: f32,
    max_x: f32,
    max_z: f32,
    rules: &[FoliageRule],
    seed: u64,
) -> Vec<FoliageInstance> {
    let width = (max_x - min_x).max(0.0);
    let depth = (max_z - min_z).max(0.0);
    let area_100m2 = (width * depth) / 100.0;
    if area_100m2 <= 0.0 || rules.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut rng =
        SplitMix64::new(seed ^ ((min_x.to_bits() as u64) << 32) ^ (min_z.to_bits() as u64));

    for (rule_idx, rule) in rules.iter().enumerate() {
        let attempts = ((rule.density_per_100m2 * area_100m2).round() as usize).min(2048);
        let min_sq = rule.min_spacing_m.max(0.1).powi(2);
        let start_of_species = out.len();

        for _ in 0..attempts {
            let x = min_x + rng.next_f32() * width;
            let z = min_z + rng.next_f32() * depth;
            let y = terrain.height_at(x, z);
            if y < rule.min_altitude || y > rule.max_altitude {
                continue;
            }
            let normal = terrain.normal_at(x, z);
            if normal[1] < rule.min_slope_cos {
                continue;
            }
            let splat = terrain.splat_at(x, z);
            let ch = rule.biome_channel.min(3);
            if splat[ch] < rule.min_splat_weight {
                continue;
            }

            // Enforce minimum spacing against already placed instances of this species in the cell.
            let too_close = out[start_of_species..]
                .iter()
                .any(|prev: &FoliageInstance| {
                    let dx = prev.position[0] - x;
                    let dz = prev.position[2] - z;
                    dx * dx + dz * dz < min_sq
                });
            if too_close {
                continue;
            }

            let yaw_rad = rng.next_f32() * std::f32::consts::TAU;
            let scale = rule.scale_range[0]
                + rng.next_f32() * (rule.scale_range[1] - rule.scale_range[0]).max(0.0);
            let wind_phase = rng.next_f32() * std::f32::consts::TAU;
            out.push(FoliageInstance {
                species_index: rule_idx as u16,
                position: [x, y, z],
                normal,
                yaw_rad,
                scale,
                wind_phase,
                bounding_radius: rule.bounding_radius_m * scale,
            });
        }
    }
    out
}

/// Evaluates wind sway displacement `[dx, dz]` for a foliage instance at `sim_time_s`.
#[inline]
pub fn evaluate_wind_sway(inst: &FoliageInstance, wind_strength: f32, sim_time_s: f32) -> [f32; 2] {
    let phase =
        sim_time_s * 1.8 + inst.wind_phase + inst.position[0] * 0.13 + inst.position[2] * 0.11;
    let gust = phase.sin() + 0.35 * (phase * 2.3).cos();
    let amp = wind_strength * 0.12 * inst.scale;
    [gust * amp, (phase * 0.7).cos() * amp * 0.5]
}

/// Runs `ganbate-jobs` SIMD frustum/distance culling over `instances` and buckets surviving props
/// into `Lod0`, `Lod1`, and `Impostor` tiers.
pub fn cull_foliage_lods(
    instances: &[FoliageInstance],
    rules: &[FoliageRule],
    camera_eye: Vec3,
    frustum: &Frustum,
) -> FoliageCullSummary {
    if instances.is_empty() {
        return FoliageCullSummary::default();
    }

    let aabbs: Vec<Aabb> = instances
        .iter()
        .map(|inst| {
            let r = inst.bounding_radius;
            Aabb {
                min: [inst.position[0] - r, inst.position[1], inst.position[2] - r],
                max: [
                    inst.position[0] + r,
                    inst.position[1] + r * 2.0,
                    inst.position[2] + r,
                ],
            }
        })
        .collect();
    let mut soa: Vec<AabbSoa8> = Vec::new();
    pack_aabbs_soa(&aabbs, &mut soa);
    let max_cull = rules.iter().map(|r| r.cull_dist_m).fold(100.0f32, f32::max);
    let cfg = CullConfig {
        camera_pos: camera_eye,
        max_distance: max_cull,
        min_screen_px: 0.0,
        ..CullConfig::default()
    };
    let mut visible_indices: Vec<(u32, u16)> = Vec::new();
    let _stats = cull_frustum_soa(frustum, &cfg, &soa, instances.len(), &mut visible_indices);

    let mut summary = FoliageCullSummary {
        total_instances: instances.len(),
        ..FoliageCullSummary::default()
    };

    for (idx, _depth_key) in visible_indices {
        let inst = &instances[idx as usize];
        let Some(rule) = rules.get(inst.species_index as usize) else {
            continue;
        };
        let dx = inst.position[0] - camera_eye[0];
        let dy = inst.position[1] - camera_eye[1];
        let dz = inst.position[2] - camera_eye[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist > rule.cull_dist_m {
            continue;
        }
        if dist <= rule.lod0_dist_m {
            summary.lod0_visible += 1;
        } else if dist <= rule.lod1_dist_m {
            summary.lod1_visible += 1;
        } else {
            summary.impostor_visible += 1;
        }
    }
    let kept = summary.lod0_visible + summary.lod1_visible + summary.impostor_visible;
    summary.culled = summary.total_instances.saturating_sub(kept);
    summary
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32)
    }
}
