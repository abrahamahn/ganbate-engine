//! Open-world spatial partitioning (`WorldPartitionStreamer`), HLOD proxy tiering, bounded memory
//! residency eviction, and `f64` floating-origin shifting (`FloatingOrigin`).
//!
//! Enables unbounded multi-kilometer open worlds without `f32` coordinate jitter or unbounded RAM
//! growth: near cells load full-resolution terrain + foliage (`ActiveFull`), mid-distance rings
//! swap to merged low-poly HLOD terrain proxies (`HlodProxy`), and far cells unload cleanly.

use std::collections::BTreeMap;

use crate::foliage::{FoliageInstance, FoliageRule, scatter_foliage_cell};
use crate::math::{StateHasher, Vec3};
use crate::terrain::{TerrainField, TerrainMeshPatch};

/// Integer grid coordinate of one streaming cell (`cell_size_m × cell_size_m`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellCoord {
    pub cx: i32,
    pub cz: i32,
}

/// Residency tier of a streamed open-world cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellTier {
    ActiveFull,
    HlodProxy,
}

/// Double-precision world origin tracker that rebases local `f32` coordinates cleanly whenever
/// the player moves past `rebase_threshold_m` from local `(0, 0, 0)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatingOrigin {
    pub origin_world: [f64; 3],
    pub rebase_threshold_m: f64,
    pub rebase_count: u64,
}

impl Default for FloatingOrigin {
    fn default() -> Self {
        Self {
            origin_world: [0.0, 0.0, 0.0],
            rebase_threshold_m: 256.0,
            rebase_count: 0,
        }
    }
}

impl FloatingOrigin {
    pub fn new(rebase_threshold_m: f64) -> Self {
        Self {
            origin_world: [0.0, 0.0, 0.0],
            rebase_threshold_m: rebase_threshold_m.max(32.0),
            rebase_count: 0,
        }
    }

    #[inline]
    pub fn local_to_world(&self, local: Vec3) -> [f64; 3] {
        [
            self.origin_world[0] + f64::from(local[0]),
            self.origin_world[1] + f64::from(local[1]),
            self.origin_world[2] + f64::from(local[2]),
        ]
    }

    #[inline]
    pub fn world_to_local(&self, world: [f64; 3]) -> Vec3 {
        [
            (world[0] - self.origin_world[0]) as f32,
            (world[1] - self.origin_world[1]) as f32,
            (world[2] - self.origin_world[2]) as f32,
        ]
    }

    /// Checks whether `local_focus` exceeded `rebase_threshold_m` on XZ; if so, updates
    /// `origin_world` by a quantized cell-aligned shift and returns `Some(shift_delta_local)` to
    /// subtract from all local-space objects.
    pub fn maybe_rebase(&mut self, local_focus: Vec3, snap_m: f64) -> Option<Vec3> {
        let dist_sq = f64::from(local_focus[0]).powi(2) + f64::from(local_focus[2]).powi(2);
        if dist_sq < self.rebase_threshold_m * self.rebase_threshold_m {
            return None;
        }
        let step = snap_m.max(1.0);
        let sx = (f64::from(local_focus[0]) / step).round() * step;
        let sz = (f64::from(local_focus[2]) / step).round() * step;
        if sx == 0.0 && sz == 0.0 {
            return None;
        }
        self.origin_world[0] += sx;
        self.origin_world[2] += sz;
        self.rebase_count += 1;
        Some([sx as f32, 0.0, sz as f32])
    }
}

/// Configuration for open-world spatial cell streaming.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamingConfig {
    pub cell_size_m: f32,
    /// Chebyshev cell radius kept in `ActiveFull` (full terrain LOD + instanced foliage).
    pub active_radius_cells: i32,
    /// Chebyshev cell radius kept in `HlodProxy` (merged coarse terrain mesh, 0 foliage).
    pub hlod_radius_cells: i32,
    /// Hard memory residency cap (bytes) enforcing farthest-first eviction.
    pub max_resident_bytes: usize,
    /// Terrain stride for HLOD proxy cells (`4` => 16× fewer triangles).
    pub hlod_terrain_stride: u32,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            cell_size_m: 128.0,
            active_radius_cells: 1,
            hlod_radius_cells: 3,
            max_resident_bytes: 32 * 1024 * 1024,
            hlod_terrain_stride: 4,
        }
    }
}

/// One currently resident streamed open-world cell.
#[derive(Clone, Debug)]
pub struct StreamedCell {
    pub coord: CellCoord,
    pub tier: CellTier,
    pub terrain_mesh: TerrainMeshPatch,
    pub foliage: Vec<FoliageInstance>,
    pub estimated_bytes: usize,
    pub digest: u64,
}

/// Telemetry emitted every time [`WorldPartitionStreamer::update`] reconciles residency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamTelemetry {
    pub center_cell: Option<CellCoord>,
    pub active_full_cells: usize,
    pub hlod_proxy_cells: usize,
    pub loaded_this_tick: usize,
    pub evicted_this_tick: usize,
    pub resident_bytes: usize,
    pub peak_resident_bytes: usize,
    pub resident_foliage: usize,
    pub origin_rebases: u64,
}

/// Deterministic spatial partition streamer managing near full cells, far HLOD cells, and memory
/// ceilings across unbounded open-world travel.
#[derive(Clone, Debug)]
pub struct WorldPartitionStreamer {
    pub config: StreamingConfig,
    pub origin: FloatingOrigin,
    cells: BTreeMap<CellCoord, StreamedCell>,
    peak_resident_bytes: usize,
    last_telemetry: StreamTelemetry,
}

impl Default for WorldPartitionStreamer {
    fn default() -> Self {
        Self::new(StreamingConfig::default())
    }
}

impl WorldPartitionStreamer {
    pub fn new(config: StreamingConfig) -> Self {
        Self {
            origin: FloatingOrigin::new(f64::from(config.cell_size_m) * 2.0),
            config,
            cells: BTreeMap::new(),
            peak_resident_bytes: 0,
            last_telemetry: StreamTelemetry::default(),
        }
    }

    pub fn cell_of_world(&self, world_x: f64, world_z: f64) -> CellCoord {
        let s = f64::from(self.config.cell_size_m.max(1.0));
        CellCoord {
            cx: (world_x / s).floor() as i32,
            cz: (world_z / s).floor() as i32,
        }
    }

    pub fn cells(&self) -> &BTreeMap<CellCoord, StreamedCell> {
        &self.cells
    }

    pub fn last_telemetry(&self) -> StreamTelemetry {
        self.last_telemetry
    }

    /// Reconciles cell tiers around `focus_world` (`[x, y, z]` in `f64` meters), loading newly
    /// entered cells, promoting/demoting between `ActiveFull` and `HlodProxy`, and evicting far
    /// cells to keep RAM strictly bounded below `config.max_resident_bytes`.
    pub fn invalidate_all_cells(&mut self) {
        self.cells.clear();
    }

    pub fn update(
        &mut self,
        focus_world: [f64; 3],
        terrain: &TerrainField,
        rules: &[FoliageRule],
        seed: u64,
    ) -> StreamTelemetry {
        let center = self.cell_of_world(focus_world[0], focus_world[2]);
        let r_active = self.config.active_radius_cells.max(0);
        let r_hlod = self.config.hlod_radius_cells.max(r_active);

        let mut loaded_this_tick = 0usize;
        let mut evicted_this_tick = 0usize;

        // 1. Evict cells outside HLOD horizon.
        let outside: Vec<CellCoord> = self
            .cells
            .keys()
            .copied()
            .filter(|c| chebyshev(*c, center) > r_hlod)
            .collect();
        for c in outside {
            self.cells.remove(&c);
            evicted_this_tick += 1;
        }

        // 2. Ensure every cell within `r_hlod` has the exact required residency tier.
        for dz in -r_hlod..=r_hlod {
            for dx in -r_hlod..=r_hlod {
                let coord = CellCoord {
                    cx: center.cx + dx,
                    cz: center.cz + dz,
                };
                let desired_tier = if dx.abs().max(dz.abs()) <= r_active {
                    CellTier::ActiveFull
                } else {
                    CellTier::HlodProxy
                };
                let needs_build = match self.cells.get(&coord) {
                    Some(existing) => existing.tier != desired_tier,
                    None => true,
                };
                if needs_build {
                    let cell = self.build_cell(coord, desired_tier, terrain, rules, seed);
                    self.cells.insert(coord, cell);
                    loaded_this_tick += 1;
                }
            }
        }

        // 3. Enforce strict memory budget by evicting farthest HLOD cells first if over cap.
        let mut resident_bytes: usize = self.cells.values().map(|c| c.estimated_bytes).sum();
        if resident_bytes > self.config.max_resident_bytes {
            let mut candidates: Vec<(i32, CellCoord)> = self
                .cells
                .keys()
                .copied()
                .map(|c| (chebyshev(c, center), c))
                .collect();
            candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (dist, coord) in candidates {
                if resident_bytes <= self.config.max_resident_bytes || dist == 0 {
                    break;
                }
                if let Some(removed) = self.cells.remove(&coord) {
                    resident_bytes = resident_bytes.saturating_sub(removed.estimated_bytes);
                    evicted_this_tick += 1;
                }
            }
        }

        self.peak_resident_bytes = self.peak_resident_bytes.max(resident_bytes);

        let mut active_full_cells = 0usize;
        let mut hlod_proxy_cells = 0usize;
        let mut resident_foliage = 0usize;
        for c in self.cells.values() {
            match c.tier {
                CellTier::ActiveFull => active_full_cells += 1,
                CellTier::HlodProxy => hlod_proxy_cells += 1,
            }
            resident_foliage += c.foliage.len();
        }

        self.last_telemetry = StreamTelemetry {
            center_cell: Some(center),
            active_full_cells,
            hlod_proxy_cells,
            loaded_this_tick,
            evicted_this_tick,
            resident_bytes,
            peak_resident_bytes: self.peak_resident_bytes,
            resident_foliage,
            origin_rebases: self.origin.rebase_count,
        };
        self.last_telemetry
    }

    fn build_cell(
        &self,
        coord: CellCoord,
        tier: CellTier,
        terrain: &TerrainField,
        rules: &[FoliageRule],
        seed: u64,
    ) -> StreamedCell {
        let s = self.config.cell_size_m;
        let min_x = coord.cx as f32 * s;
        let min_z = coord.cz as f32 * s;
        let max_x = min_x + s;
        let max_z = min_z + s;

        let stride = match tier {
            CellTier::ActiveFull => 1,
            CellTier::HlodProxy => self.config.hlod_terrain_stride.max(2),
        };
        let terrain_mesh = terrain.build_mesh_patch(min_x, min_z, max_x, max_z, stride);
        let foliage = match tier {
            CellTier::ActiveFull => {
                scatter_foliage_cell(terrain, min_x, min_z, max_x, max_z, rules, seed)
            }
            CellTier::HlodProxy => Vec::new(),
        };

        let mesh_bytes =
            terrain_mesh.positions.len() * (12 + 12 + 8 + 16) + terrain_mesh.indices.len() * 4;
        let foliage_bytes = foliage.len() * std::mem::size_of::<FoliageInstance>();
        let estimated_bytes = mesh_bytes + foliage_bytes;

        let mut h = StateHasher::new();
        h.write_u64(coord.cx as i64 as u64);
        h.write_u64(coord.cz as i64 as u64);
        h.write_u64(u64::from(stride));
        h.write_u64(terrain_mesh.indices.len() as u64);
        h.write_u64(foliage.len() as u64);
        let digest = h.finish();

        StreamedCell {
            coord,
            tier,
            terrain_mesh,
            foliage,
            estimated_bytes,
            digest,
        }
    }
}

#[inline]
fn chebyshev(a: CellCoord, b: CellCoord) -> i32 {
    (a.cx - b.cx).abs().max((a.cz - b.cz).abs())
}
