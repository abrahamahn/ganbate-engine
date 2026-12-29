//! Open-world spatial partitioning (`WorldPartitionStreamer`), HLOD proxy tiering, bounded memory
//! residency eviction, and `f64` floating-origin shifting (`FloatingOrigin`).
//!
//! Enables unbounded multi-kilometer open worlds without `f32` coordinate jitter or unbounded RAM
//! growth: near cells load full-resolution terrain + foliage (`ActiveFull`), mid-distance rings
//! swap to merged low-poly HLOD terrain proxies (`HlodProxy`), and far cells unload cleanly.

use std::collections::BTreeMap;

use ganbate_core::json::{self, Value};

use crate::foliage::{FoliageInstance, FoliageRule, scatter_foliage_cell};
use crate::math::{StateHasher, Vec3};
use crate::terrain::{TerrainField, TerrainMeshPatch};

/// Schema identifier for cooked multi-cell `.gbew` open-world streaming manifests.
pub const WORLD_MANIFEST_SCHEMA: &str = "ganbate.world-manifest/1";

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

/// Byte-range and content-hash locator for one cooked `.gbew` LOD chunk payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkLodEntry {
    pub url: String,
    pub byte_offset: u64,
    pub byte_length: u64,
    pub content_hash: String,
}

impl ChunkLodEntry {
    fn from_json(v: &Value) -> Result<Self, String> {
        let url = v
            .get("url")
            .ok_or("chunk lod missing 'url'")?
            .string()?
            .to_string();
        let byte_offset = v
            .get("byteOffset")
            .and_then(|x| x.float().ok())
            .unwrap_or(0.0)
            .max(0.0) as u64;
        let byte_length = v
            .get("byteLength")
            .and_then(|x| x.float().ok())
            .unwrap_or(0.0)
            .max(0.0) as u64;
        let content_hash = v
            .get("contentHash")
            .and_then(|x| x.string().ok())
            .unwrap_or("")
            .to_string();
        Ok(Self {
            url,
            byte_offset,
            byte_length,
            content_hash,
        })
    }

    fn to_json(&self) -> Value {
        Value::Object(BTreeMap::from([
            ("url".into(), Value::String(self.url.clone())),
            ("byteOffset".into(), Value::Number(self.byte_offset as f64)),
            ("byteLength".into(), Value::Number(self.byte_length as f64)),
            (
                "contentHash".into(),
                Value::String(self.content_hash.clone()),
            ),
        ]))
    }
}

/// Spatial bounds and active/HLOD `.gbew` chunk locators for one world grid cell.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldChunkEntry {
    pub coord: CellCoord,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub active_lod: ChunkLodEntry,
    pub hlod_lod: Option<ChunkLodEntry>,
    pub estimated_bytes: usize,
}

impl WorldChunkEntry {
    pub fn center_world(&self) -> [f64; 3] {
        [
            0.5 * (f64::from(self.bounds_min[0]) + f64::from(self.bounds_max[0])),
            0.5 * (f64::from(self.bounds_min[1]) + f64::from(self.bounds_max[1])),
            0.5 * (f64::from(self.bounds_min[2]) + f64::from(self.bounds_max[2])),
        ]
    }

    pub fn lod_for(&self, tier: CellTier) -> &ChunkLodEntry {
        match tier {
            CellTier::ActiveFull => &self.active_lod,
            CellTier::HlodProxy => self.hlod_lod.as_ref().unwrap_or(&self.active_lod),
        }
    }
}

/// Cooked multi-cell `.gbew` open-world chunk manifest (`ganbate.world-manifest/1`).
#[derive(Clone, Debug, PartialEq)]
pub struct WorldChunkManifest {
    pub schema: String,
    pub world_id: String,
    pub cell_size_m: f32,
    pub active_radius_m: f32,
    pub hlod_radius_m: f32,
    pub hysteresis_m: f32,
    pub chunks: BTreeMap<CellCoord, WorldChunkEntry>,
    pub manifest_hash: u64,
}

impl WorldChunkManifest {
    /// Generates a deterministic multi-cell `.gbew` chunk manifest directly from a [`TerrainField`].
    pub fn from_terrain_grid(
        world_id: impl Into<String>,
        terrain: &TerrainField,
        cell_size_m: f32,
        min_cell: i32,
        max_cell: i32,
    ) -> Self {
        let world_id = world_id.into();
        let size = cell_size_m.max(8.0);
        let lo = min_cell.min(max_cell);
        let hi = min_cell.max(max_cell);
        let mut chunks = BTreeMap::new();
        let mut byte_cursor = 0u64;

        for cz in lo..=hi {
            for cx in lo..=hi {
                let min_x = cx as f32 * size;
                let min_z = cz as f32 * size;
                let max_x = min_x + size;
                let max_z = min_z + size;
                let h_c = terrain.height_at(min_x + size * 0.5, min_z + size * 0.5);
                let h_nw = terrain.height_at(min_x, min_z);
                let h_se = terrain.height_at(max_x, max_z);
                let min_y = h_c.min(h_nw).min(h_se) - 2.0;
                let max_y = h_c.max(h_nw).max(h_se) + 12.0;

                let mut ah = StateHasher::new();
                ah.write_str(&world_id);
                ah.write_u64(cx as i64 as u64);
                ah.write_u64(cz as i64 as u64);
                ah.write_f32_quantized(min_y);
                ah.write_f32_quantized(max_y);
                let active_digest = ah.finish();

                let mut hh = StateHasher::new();
                hh.write_u64(active_digest);
                hh.write_str("hlod");
                let hlod_digest = hh.finish();

                let active_len = 65_536u64 + ((active_digest & 0x3fff) * 4);
                let hlod_len = 16_384u64 + ((hlod_digest & 0x0fff) * 2);

                let active_lod = ChunkLodEntry {
                    url: format!("chunks/{world_id}/c_{cx}_{cz}.gbew"),
                    byte_offset: byte_cursor,
                    byte_length: active_len,
                    content_hash: format!("{active_digest:016x}"),
                };
                byte_cursor += active_len;

                let hlod_lod = ChunkLodEntry {
                    url: format!("chunks/{world_id}/c_{cx}_{cz}.hlod.gbew"),
                    byte_offset: byte_cursor,
                    byte_length: hlod_len,
                    content_hash: format!("{hlod_digest:016x}"),
                };
                byte_cursor += hlod_len;

                let coord = CellCoord { cx, cz };
                chunks.insert(
                    coord,
                    WorldChunkEntry {
                        coord,
                        bounds_min: [min_x, min_y, min_z],
                        bounds_max: [max_x, max_y, max_z],
                        estimated_bytes: active_len as usize,
                        active_lod,
                        hlod_lod: Some(hlod_lod),
                    },
                );
            }
        }

        let mut manifest = Self {
            schema: WORLD_MANIFEST_SCHEMA.into(),
            world_id,
            cell_size_m: size,
            active_radius_m: size * 1.5,
            hlod_radius_m: size * 3.25,
            hysteresis_m: (size * 0.15).max(4.0),
            chunks,
            manifest_hash: 0,
        };
        manifest.manifest_hash = manifest.compute_hash();
        manifest
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = json::parse(bytes)?;
        let schema = root
            .get("schema")
            .and_then(|v| v.string().ok())
            .unwrap_or(WORLD_MANIFEST_SCHEMA);
        if schema != WORLD_MANIFEST_SCHEMA {
            return Err(format!(
                "unsupported world manifest schema '{schema}' (expected '{WORLD_MANIFEST_SCHEMA}')"
            ));
        }
        let world_id = root
            .get("worldId")
            .ok_or("world manifest requires 'worldId'")?
            .string()?
            .to_string();
        let cell_size_m = root
            .get("cellSizeM")
            .and_then(|v| v.float().ok())
            .unwrap_or(128.0)
            .max(8.0);
        let active_radius_m = root
            .get("activeRadiusM")
            .and_then(|v| v.float().ok())
            .unwrap_or(cell_size_m * 1.5)
            .max(cell_size_m * 0.5);
        let hlod_radius_m = root
            .get("hlodRadiusM")
            .and_then(|v| v.float().ok())
            .unwrap_or(cell_size_m * 3.25)
            .max(active_radius_m);
        let hysteresis_m = root
            .get("hysteresisM")
            .and_then(|v| v.float().ok())
            .unwrap_or(12.0)
            .max(0.0);

        let arr = root
            .get("chunks")
            .ok_or("world manifest requires 'chunks' array")?
            .array()?;
        let mut chunks = BTreeMap::new();
        for item in arr {
            let cx = item
                .get("cx")
                .ok_or("chunk entry missing 'cx'")?
                .float()?
                .round() as i32;
            let cz = item
                .get("cz")
                .ok_or("chunk entry missing 'cz'")?
                .float()?
                .round() as i32;
            let coord = CellCoord { cx, cz };
            let parse_v3 = |key: &str, fallback: Vec3| -> Vec3 {
                item.get(key)
                    .and_then(|v| v.array().ok())
                    .filter(|a| a.len() >= 3)
                    .map(|a| {
                        [
                            a[0].float().unwrap_or(fallback[0]),
                            a[1].float().unwrap_or(fallback[1]),
                            a[2].float().unwrap_or(fallback[2]),
                        ]
                    })
                    .unwrap_or(fallback)
            };
            let min_x = cx as f32 * cell_size_m;
            let min_z = cz as f32 * cell_size_m;
            let bounds_min = parse_v3("boundsMin", [min_x, -16.0, min_z]);
            let bounds_max = parse_v3(
                "boundsMax",
                [min_x + cell_size_m, 64.0, min_z + cell_size_m],
            );
            let active_lod = ChunkLodEntry::from_json(
                item.get("activeLod")
                    .ok_or("chunk entry missing 'activeLod'")?,
            )?;
            let hlod_lod = match item.get("hlodLod") {
                Some(v) if !matches!(v, Value::Null) => Some(ChunkLodEntry::from_json(v)?),
                _ => None,
            };
            let estimated_bytes = item
                .get("estimatedBytes")
                .and_then(|v| v.float().ok())
                .map(|v| v.max(0.0) as usize)
                .unwrap_or(active_lod.byte_length as usize);
            chunks.insert(
                coord,
                WorldChunkEntry {
                    coord,
                    bounds_min,
                    bounds_max,
                    active_lod,
                    hlod_lod,
                    estimated_bytes,
                },
            );
        }

        let mut manifest = Self {
            schema: schema.to_string(),
            world_id,
            cell_size_m,
            active_radius_m,
            hlod_radius_m,
            hysteresis_m,
            chunks,
            manifest_hash: 0,
        };
        manifest.manifest_hash = manifest.compute_hash();
        Ok(manifest)
    }

    pub fn to_json(&self) -> Value {
        let chunks = Value::Array(
            self.chunks
                .values()
                .map(|c| {
                    let mut m = BTreeMap::new();
                    m.insert("cx".into(), Value::Number(f64::from(c.coord.cx)));
                    m.insert("cz".into(), Value::Number(f64::from(c.coord.cz)));
                    m.insert(
                        "boundsMin".into(),
                        Value::Array(
                            c.bounds_min
                                .into_iter()
                                .map(|v| Value::Number(f64::from(v)))
                                .collect(),
                        ),
                    );
                    m.insert(
                        "boundsMax".into(),
                        Value::Array(
                            c.bounds_max
                                .into_iter()
                                .map(|v| Value::Number(f64::from(v)))
                                .collect(),
                        ),
                    );
                    m.insert("activeLod".into(), c.active_lod.to_json());
                    if let Some(h) = &c.hlod_lod {
                        m.insert("hlodLod".into(), h.to_json());
                    }
                    m.insert(
                        "estimatedBytes".into(),
                        Value::Number(c.estimated_bytes as f64),
                    );
                    Value::Object(m)
                })
                .collect(),
        );
        Value::Object(BTreeMap::from([
            ("schema".into(), Value::String(self.schema.clone())),
            ("worldId".into(), Value::String(self.world_id.clone())),
            (
                "cellSizeM".into(),
                Value::Number(f64::from(self.cell_size_m)),
            ),
            (
                "activeRadiusM".into(),
                Value::Number(f64::from(self.active_radius_m)),
            ),
            (
                "hlodRadiusM".into(),
                Value::Number(f64::from(self.hlod_radius_m)),
            ),
            (
                "hysteresisM".into(),
                Value::Number(f64::from(self.hysteresis_m)),
            ),
            (
                "manifestHash".into(),
                Value::String(format!("{:016x}", self.manifest_hash)),
            ),
            ("chunks".into(), chunks),
        ]))
    }

    fn compute_hash(&self) -> u64 {
        let mut h = StateHasher::new();
        h.write_str(&self.schema);
        h.write_str(&self.world_id);
        h.write_f32_quantized(self.cell_size_m);
        h.write_f32_quantized(self.active_radius_m);
        h.write_f32_quantized(self.hlod_radius_m);
        h.write_f32_quantized(self.hysteresis_m);
        for (coord, entry) in &self.chunks {
            h.write_u64(coord.cx as i64 as u64);
            h.write_u64(coord.cz as i64 as u64);
            h.write_str(&entry.active_lod.url);
            h.write_u64(entry.active_lod.byte_offset);
            h.write_u64(entry.active_lod.byte_length);
            h.write_str(&entry.active_lod.content_hash);
            if let Some(hlod) = &entry.hlod_lod {
                h.write_bool(true);
                h.write_str(&hlod.url);
                h.write_u64(hlod.byte_length);
                h.write_str(&hlod.content_hash);
            } else {
                h.write_bool(false);
            }
        }
        h.finish()
    }
}

/// Priority-ordered fetch/decode request emitted by [`StreamingChunkLoader::reconcile`].
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkLoadRequest {
    pub coord: CellCoord,
    pub tier: CellTier,
    pub url: String,
    pub byte_offset: u64,
    pub byte_length: u64,
    pub content_hash: String,
    pub distance_m: f32,
}

/// Bookkeeping record for a currently resident cooked `.gbew` chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentChunk {
    pub coord: CellCoord,
    pub tier: CellTier,
    pub bytes: usize,
    pub payload_hash: u64,
}

/// Load/unload residency diff returned by [`StreamingChunkLoader::reconcile`].
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkResidencyDiff {
    pub load: Vec<ChunkLoadRequest>,
    pub unload: Vec<CellCoord>,
    pub resident_count: usize,
    pub resident_bytes: usize,
    pub manifest_hash: u64,
}

impl ChunkResidencyDiff {
    pub fn to_json(&self) -> Value {
        let load = Value::Array(
            self.load
                .iter()
                .map(|r| {
                    Value::Object(BTreeMap::from([
                        ("cx".into(), Value::Number(f64::from(r.coord.cx))),
                        ("cz".into(), Value::Number(f64::from(r.coord.cz))),
                        (
                            "tier".into(),
                            Value::String(
                                match r.tier {
                                    CellTier::ActiveFull => "active_full",
                                    CellTier::HlodProxy => "hlod_proxy",
                                }
                                .into(),
                            ),
                        ),
                        ("url".into(), Value::String(r.url.clone())),
                        ("byteOffset".into(), Value::Number(r.byte_offset as f64)),
                        ("byteLength".into(), Value::Number(r.byte_length as f64)),
                        ("contentHash".into(), Value::String(r.content_hash.clone())),
                        ("distanceM".into(), Value::Number(f64::from(r.distance_m))),
                    ]))
                })
                .collect(),
        );
        let unload = Value::Array(
            self.unload
                .iter()
                .map(|c| {
                    Value::Object(BTreeMap::from([
                        ("cx".into(), Value::Number(f64::from(c.cx))),
                        ("cz".into(), Value::Number(f64::from(c.cz))),
                    ]))
                })
                .collect(),
        );
        Value::Object(BTreeMap::from([
            (
                "manifest_hash".into(),
                Value::String(format!("{:016x}", self.manifest_hash)),
            ),
            ("load".into(), load),
            ("unload".into(), unload),
            (
                "resident_count".into(),
                Value::Number(self.resident_count as f64),
            ),
            (
                "resident_bytes".into(),
                Value::Number(self.resident_bytes as f64),
            ),
        ]))
    }
}

/// Spatial residency manager for cooked multi-cell `.gbew` chunks with distance priority queues,
/// LOD hysteresis bands (preventing tier thrashing on boundaries), hard memory-budget eviction,
/// and deterministic state hashing.
#[derive(Clone, Debug)]
pub struct StreamingChunkLoader {
    manifest: WorldChunkManifest,
    max_resident_bytes: usize,
    resident: BTreeMap<CellCoord, ResidentChunk>,
    last_focus_world: [f64; 3],
}

impl StreamingChunkLoader {
    pub fn new(manifest: WorldChunkManifest, max_resident_bytes: usize) -> Self {
        Self {
            manifest,
            max_resident_bytes: max_resident_bytes.max(64 * 1024),
            resident: BTreeMap::new(),
            last_focus_world: [0.0; 3],
        }
    }

    pub fn manifest(&self) -> &WorldChunkManifest {
        &self.manifest
    }

    pub fn resident_chunks(&self) -> &BTreeMap<CellCoord, ResidentChunk> {
        &self.resident
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident.values().map(|c| c.bytes).sum()
    }

    /// Reconciles resident chunks against `focus_world` (`[x, y, z]` in meters), returning priority-
    /// ordered load requests and unload coordinates while enforcing LOD hysteresis & RAM caps.
    pub fn reconcile(&mut self, focus_world: [f64; 3]) -> ChunkResidencyDiff {
        self.last_focus_world = focus_world;
        let active_r = f64::from(self.manifest.active_radius_m);
        let hlod_r = f64::from(self.manifest.hlod_radius_m);
        let hyst = f64::from(self.manifest.hysteresis_m);

        let mut unload = Vec::new();
        let mut load = Vec::new();

        // 1. Evaluate all manifest chunks for desired tier with hysteresis.
        let mut keep_distances: Vec<(f64, CellCoord)> = Vec::new();
        for (&coord, entry) in &self.manifest.chunks {
            let center = entry.center_world();
            let dist = (center[0] - focus_world[0]).hypot(center[2] - focus_world[2]);
            let current = self.resident.get(&coord).copied();

            let desired = match current {
                Some(res) => match res.tier {
                    CellTier::ActiveFull => {
                        if dist <= active_r + hyst {
                            Some(CellTier::ActiveFull)
                        } else if dist <= hlod_r + hyst {
                            Some(CellTier::HlodProxy)
                        } else {
                            None
                        }
                    }
                    CellTier::HlodProxy => {
                        if dist <= active_r {
                            Some(CellTier::ActiveFull)
                        } else if dist <= hlod_r + hyst {
                            Some(CellTier::HlodProxy)
                        } else {
                            None
                        }
                    }
                },
                None => {
                    if dist <= active_r {
                        Some(CellTier::ActiveFull)
                    } else if dist <= hlod_r {
                        Some(CellTier::HlodProxy)
                    } else {
                        None
                    }
                }
            };

            match (current, desired) {
                (Some(_), None) => {
                    self.resident.remove(&coord);
                    unload.push(coord);
                }
                (Some(res), Some(tier)) if res.tier == tier => {
                    keep_distances.push((dist, coord));
                }
                (_, Some(tier)) => {
                    let lod = entry.lod_for(tier);
                    load.push(ChunkLoadRequest {
                        coord,
                        tier,
                        url: lod.url.clone(),
                        byte_offset: lod.byte_offset,
                        byte_length: lod.byte_length,
                        content_hash: lod.content_hash.clone(),
                        distance_m: dist as f32,
                    });
                    if current.is_some() {
                        keep_distances.push((dist, coord));
                    }
                }
                (None, None) => {}
            }
        }

        // 2. Enforce strict memory budget by evicting farthest resident chunks first.
        let mut resident_bytes = self.resident_bytes();
        if resident_bytes > self.max_resident_bytes {
            keep_distances.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            for (_, coord) in keep_distances {
                if resident_bytes <= self.max_resident_bytes || self.resident.len() <= 1 {
                    break;
                }
                if let Some(removed) = self.resident.remove(&coord) {
                    resident_bytes = resident_bytes.saturating_sub(removed.bytes);
                    unload.push(coord);
                }
            }
        }

        // 3. Priority-sort load queue: nearest ActiveFull first, then nearest HlodProxy, deterministic coord tie-break.
        load.sort_by(|a, b| {
            let ta = u8::from(a.tier != CellTier::ActiveFull);
            let tb = u8::from(b.tier != CellTier::ActiveFull);
            ta.cmp(&tb)
                .then_with(|| a.distance_m.total_cmp(&b.distance_m))
                .then_with(|| a.coord.cmp(&b.coord))
        });
        unload.sort();

        ChunkResidencyDiff {
            load,
            unload,
            resident_count: self.resident.len(),
            resident_bytes,
            manifest_hash: self.manifest.manifest_hash,
        }
    }

    /// Marks a cooked chunk resident after host fetch/decode, enforcing the RAM budget by evicting
    /// farthest chunks first if necessary.
    pub fn mark_loaded(
        &mut self,
        coord: CellCoord,
        tier: CellTier,
        bytes: usize,
        payload_hash: u64,
    ) -> bool {
        if !self.manifest.chunks.contains_key(&coord) {
            return false;
        }
        self.resident.insert(
            coord,
            ResidentChunk {
                coord,
                tier,
                bytes,
                payload_hash,
            },
        );
        let focus = self.last_focus_world;
        let mut total = self.resident_bytes();
        if total > self.max_resident_bytes && self.resident.len() > 1 {
            let mut candidates: Vec<(f64, CellCoord)> = self
                .resident
                .keys()
                .copied()
                .filter(|&c| c != coord)
                .map(|c| {
                    let dist = self.manifest.chunks.get(&c).map_or(f64::MAX, |e| {
                        let p = e.center_world();
                        (p[0] - focus[0]).hypot(p[2] - focus[2])
                    });
                    (dist, c)
                })
                .collect();
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            for (_, evict_coord) in candidates {
                if total <= self.max_resident_bytes {
                    break;
                }
                if let Some(removed) = self.resident.remove(&evict_coord) {
                    total = total.saturating_sub(removed.bytes);
                }
            }
        }
        true
    }

    pub fn evict(&mut self, coord: CellCoord) -> bool {
        self.resident.remove(&coord).is_some()
    }

    /// Deterministic 64-bit residency hash folded into `StageRuntime::compute_state_hash`.
    pub fn state_hash(&self) -> u64 {
        let mut h = StateHasher::new();
        h.write_u64(self.manifest.manifest_hash);
        h.write_u64(self.resident.len() as u64);
        for res in self.resident.values() {
            h.write_u64(res.coord.cx as i64 as u64);
            h.write_u64(res.coord.cz as i64 as u64);
            h.write_u64(u64::from(res.tier == CellTier::ActiveFull));
            h.write_u64(res.bytes as u64);
            h.write_u64(res.payload_hash);
        }
        h.finish()
    }
}
