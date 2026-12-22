//! Live GPU synchronization bridge between pure-Rust [`StageRuntime`] and [`Renderer`].
//!
//! Eliminates CPU-only simulation islands by uploading and managing real GPU resources across all
//! four backends (Vulkan, Metal, WebGPU, WebGL 2):
//! - Per-cell streamed heightfield terrain meshes (`ActiveFull` & `HlodProxy`) + live biome
//!   splatmap albedo texture updates whenever Studio/demo brushes sculpt the terrain.
//! - Planar reflecting coastal ocean (`Shading::Water`) around the sculpted archipelago.
//! - Hardware-instanced biome foliage (cherry tree trunks & blossom crowns, meadow grass tufts,
//!   coastal boulders, highland stone cairns) with automatic eviction as cells stream out.
//! - Articulated 3D playable character rig + trailing Verlet `SpringChain` scarf segments.
//! - Live camera-facing additive/alpha VFX particle billboards synced from `ganbate-vfx`.

use std::collections::{BTreeMap, BTreeSet};

use ganbate_core::json::Value;
use ganbate_runtime::foliage::evaluate_wind_sway;
use ganbate_runtime::math::{mat4_from_trs_deg, mat4_mul, normalize3, sub3};
use ganbate_runtime::streaming::{CellCoord, CellTier};
use ganbate_runtime::terrain::TerrainField;
use ganbate_runtime::{StageRuntime, StageTickReport};

use super::lights::{GameLight, LightDesc};
use super::math::{M4, V3, cross, normalize};
use super::models::{ModelId, ModelInstance};
use super::props::{
    BlendMode, MaterialDesc, MeshData, PropInstance, PropMaterial, PropMesh, PropTexture,
};
use super::renderer::Renderer;
pub use super::stage_meshes::bake_terrain_splat_rgba;
use super::stage_meshes::{
    bake_soft_glow_rgba, build_box_mesh, build_cherry_canopy_mesh, build_cylinder_mesh,
    build_grass_tuft_mesh, build_plane_mesh, build_quad_mesh, build_sphere_mesh,
};
use crate::anim::Pose;
use crate::gpu::{Device, Result};
use crate::world::Shading;

const TERRAIN_TEX_SIZE: u32 = 512;
const MAX_GPU_PARTICLES: usize = 192;
const MAX_FOLIAGE_PER_CELL: usize = 160;
const MAX_LANDMARK_LIGHTS: usize = 16;
const SCARF_SEGMENTS: usize = 3;

struct GpuCell {
    tier: CellTier,
    digest: u64,
    terrain_mesh: PropMesh,
    terrain_inst: PropInstance,
    foliage_insts: Vec<PropInstance>,
}

struct CookedGpuChunk {
    tier: CellTier,
    hash: u64,
    meshes: Vec<PropMesh>,
    insts: Vec<PropInstance>,
}

struct GpuNpcWalker {
    instance: ModelInstance,
    walk_clip: Option<usize>,
}

struct GpuEntity {
    kind: u8,
    mat_kind: u8,
    inst: PropInstance,
}

struct AttachedPlayerModel {
    instance: ModelInstance,
    scale: f32,
    yaw_offset_deg: f32,
    head_node: Option<usize>,
    neck_node: Option<usize>,
    scarf_node: Option<usize>,
    clip_map: BTreeMap<String, usize>,
}

struct SharedAssets {
    terrain_tex: PropTexture,
    terrain_mat: PropMaterial,
    water_mesh: PropMesh,
    water_mat: PropMaterial,
    water_inst: PropInstance,
    trunk_mesh: PropMesh,
    trunk_mat: PropMaterial,
    blossom_mesh: PropMesh,
    blossom_mat: PropMaterial,
    grass_mesh: PropMesh,
    grass_mat: PropMaterial,
    boulder_mesh: PropMesh,
    boulder_mat: PropMaterial,
    cairn_mesh: PropMesh,
    cairn_mat: PropMaterial,
    player_body_mesh: PropMesh,
    player_body_mat: PropMaterial,
    player_body_inst: PropInstance,
    player_limbs: [PropInstance; 5],
    player_head_mesh: PropMesh,
    player_head_mat: PropMaterial,
    player_head_inst: PropInstance,
    scarf_mesh: PropMesh,
    scarf_mat: PropMaterial,
    scarf_insts: Vec<PropInstance>,
    entity_cyl_mesh: PropMesh,
    entity_matte_mat: PropMaterial,
    entity_wood_mat: PropMaterial,
    entity_metal_mat: PropMaterial,
    entity_emissive_mat: PropMaterial,
    particle_tex: PropTexture,
    particle_mesh: PropMesh,
    particle_add_mat: PropMaterial,
    particle_alpha_mat: PropMaterial,
    particle_insts: Vec<PropInstance>,
}

/// Telemetry of GPU resources actively synchronized by [`StageRendererBridge`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageGpuStats {
    pub gpu_cells: usize,
    pub gpu_foliage_instances: usize,
    pub gpu_entities: usize,
    pub gpu_particles: usize,
    pub terrain_revision: u64,
    pub gpu_cooked_chunks: usize,
    pub gpu_npc_walkers: usize,
}

/// Synchronizes a live [`StageRuntime`] into a [`Renderer`] every frame across Vulkan, Metal,
/// WebGPU, and WebGL 2.
pub struct StageRendererBridge {
    assets: Option<SharedAssets>,
    cells: BTreeMap<CellCoord, GpuCell>,
    cooked_chunks: BTreeMap<CellCoord, CookedGpuChunk>,
    entities: BTreeMap<String, GpuEntity>,
    landmark_lights: BTreeMap<String, GameLight>,
    player_model: Option<AttachedPlayerModel>,
    owned_player_model: Option<ModelId>,
    npc_models: Vec<(ModelId, Option<usize>)>,
    npc_walkers: BTreeMap<String, GpuNpcWalker>,
    terrain_revision: u64,
    last_stats: StageGpuStats,
}

impl Default for StageRendererBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl StageRendererBridge {
    pub fn new() -> Self {
        Self {
            assets: None,
            cells: BTreeMap::new(),
            cooked_chunks: BTreeMap::new(),
            entities: BTreeMap::new(),
            landmark_lights: BTreeMap::new(),
            player_model: None,
            owned_player_model: None,
            npc_models: Vec::new(),
            npc_walkers: BTreeMap::new(),
            terrain_revision: 0,
            last_stats: StageGpuStats::default(),
        }
    }

    /// Decodes a cooked binary `.gbew` open-world terrain chunk, verifies its 64-bit FNV-1a hash
    /// (when `expected_hash != 0`), and uploads its meshes directly onto the active GPU renderer,
    /// replacing any procedural fallback or prior LOD tier for `coord`.
    pub fn upload_chunk_gbew(
        &mut self,
        device: &mut Device<'_>,
        renderer: &mut Renderer,
        coord: CellCoord,
        tier: CellTier,
        bytes: &[u8],
        expected_hash: u64,
    ) -> Result<(usize, usize)> {
        let actual_hash = ganbate_core::digest::fnv1a64(bytes);
        if expected_hash != 0 && actual_hash != expected_hash {
            return Err(format!(
                "chunk ({},{}) integrity mismatch: expected {expected_hash:016x}, got {actual_hash:016x}",
                coord.cx, coord.cz
            ));
        }
        if let Some(existing) = self.cooked_chunks.get(&coord)
            && existing.tier == tier
            && existing.hash == actual_hash
        {
            return Ok((self.cooked_chunks.len(), existing.meshes.len()));
        }
        let world = crate::assets::cooked::decode(bytes)?;
        if self.assets.is_none() {
            self.assets = Some(create_shared_assets(device, renderer, None)?);
        }
        let terrain_mat = self.assets.as_ref().expect("assets initialized").terrain_mat;
        if let Some(old) = self.cooked_chunks.remove(&coord) {
            for inst in old.insts {
                renderer.destroy_prop_instance(inst);
            }
            for mesh in old.meshes {
                renderer.destroy_prop_mesh(device, mesh);
            }
        }
        let mut meshes = Vec::with_capacity(world.meshes.len());
        let mut insts = Vec::with_capacity(world.instances.len().max(world.meshes.len()));
        for wmesh in &world.meshes {
            let positions: Vec<[f32; 3]> = wmesh.positions.iter().map(|p| [p.0, p.1, p.2]).collect();
            let normals: Vec<[f32; 3]> = wmesh.normals.iter().map(|n| [n.0, n.1, n.2]).collect();
            let prop_mesh = renderer.create_prop_mesh(
                device,
                &MeshData {
                    positions: &positions,
                    normals: &normals,
                    uvs: &wmesh.uvs,
                    indices: &wmesh.indices,
                },
            )?;
            meshes.push(prop_mesh);
        }
        if world.instances.is_empty() {
            let identity = mat4_from_trs_deg([0.0; 3], [0.0; 3], [1.0; 3]);
            for &prop_mesh in &meshes {
                insts.push(renderer.create_prop_instance(prop_mesh, terrain_mat, &identity)?);
            }
        } else {
            for winst in &world.instances {
                if let Some(&prop_mesh) = meshes.get(winst.mesh as usize) {
                    insts.push(renderer.create_prop_instance(
                        prop_mesh,
                        terrain_mat,
                        &winst.transform.0,
                    )?);
                }
            }
        }
        let uploaded_meshes = meshes.len();
        self.cooked_chunks.insert(
            coord,
            CookedGpuChunk {
                tier,
                hash: actual_hash,
                meshes,
                insts,
            },
        );
        if let Some(cell) = self.cells.get(&coord) {
            let identity = mat4_from_trs_deg([0.0; 3], [0.0; 3], [1.0; 3]);
            let _ = renderer.set_prop_instance(cell.terrain_inst, &identity, false);
        }
        self.last_stats.gpu_cooked_chunks = self.cooked_chunks.len();
        Ok((self.cooked_chunks.len(), uploaded_meshes))
    }

    pub fn stats(&self) -> StageGpuStats {
        self.last_stats
    }

    pub fn has_player_model(&self) -> bool {
        self.player_model.is_some()
    }

    pub fn active_landmark_lights(&self) -> usize {
        self.landmark_lights.len()
    }

    /// Uploads and binds the engine's procedural 16-joint GPU-skinned explorer avatar model
    /// (`ganbate_assets::avatar::build_explorer_avatar_model`) with five locomotion animation clips.
    pub fn attach_builtin_explorer_avatar(
        &mut self,
        device: &mut Device<'_>,
        renderer: &mut Renderer,
    ) -> Result<ModelInstance> {
        self.detach_player_model(device, renderer);
        let model = crate::assets::avatar::build_explorer_avatar_model();
        let model_id = renderer.create_model(device, model, &[])?;
        match self.attach_player_model(device, renderer, model_id, 1.0, 0.0) {
            Ok(inst) => {
                self.owned_player_model = Some(model_id);
                Ok(inst)
            }
            Err(e) => {
                renderer.destroy_model(device, model_id);
                Err(e)
            }
        }
    }

    /// Binds a real skinned glTF/GLB [`ModelId`] to the live open-world playable character rig so
    /// [`StageRuntime`]'s locomotion `AnimGraphRuntime` clip blends, neck/head gaze rotation, and
    /// Verlet scarf anchor drive the skinned skeleton directly on the GPU render path.
    pub fn attach_player_model(
        &mut self,
        device: &mut Device<'_>,
        renderer: &mut Renderer,
        model: ModelId,
        scale: f32,
        yaw_offset_deg: f32,
    ) -> Result<ModelInstance> {
        self.detach_player_model(device, renderer);
        let (head_node, neck_node, scarf_node, clip_map) = {
            let m = renderer.model(model)?;
            let mut head = None;
            let mut neck = None;
            let mut scarf = None;
            for (idx, n) in m.nodes.iter().enumerate() {
                let lower = n.name.to_ascii_lowercase();
                if head.is_none() && lower.contains("head") {
                    head = Some(idx);
                }
                if neck.is_none() && lower.contains("neck") {
                    neck = Some(idx);
                }
                if scarf.is_none()
                    && (lower.contains("scarf")
                        || lower.contains("spine_03")
                        || lower.contains("chest")
                        || lower.contains("collar"))
                {
                    scarf = Some(idx);
                }
            }
            let mut clips = BTreeMap::new();
            for (idx, c) in m.clips.iter().enumerate() {
                clips.insert(c.name.to_ascii_lowercase(), idx);
            }
            (head, neck, scarf, clips)
        };
        let hidden = mat4_from_trs_deg([0.0; 3], [0.0; 3], [0.001; 3]);
        let instance = renderer.create_model_instance(device, model, &hidden)?;
        renderer.set_model_instance(instance, &hidden, false)?;
        self.player_model = Some(AttachedPlayerModel {
            instance,
            scale: if scale.is_finite() && scale > 0.01 {
                scale
            } else {
                1.0
            },
            yaw_offset_deg: if yaw_offset_deg.is_finite() {
                yaw_offset_deg
            } else {
                0.0
            },
            head_node,
            neck_node,
            scarf_node,
            clip_map,
        });
        Ok(instance)
    }

    /// Detaches any bound skinned GLB player avatar, reverting cleanly to the articulated fallback rig.
    pub fn detach_player_model(&mut self, device: &mut Device<'_>, renderer: &mut Renderer) {
        if let Some(pm) = self.player_model.take() {
            renderer.destroy_model_instance(device, pm.instance);
        }
        if let Some(owned) = self.owned_player_model.take() {
            renderer.destroy_model(device, owned);
        }
    }

    /// Releases all GPU meshes, materials, textures, and prop instances owned by this bridge.
    pub fn destroy(&mut self, device: &mut Device<'_>, renderer: &mut Renderer) {
        self.detach_player_model(device, renderer);
        for walker in self.npc_walkers.values() {
            renderer.destroy_model_instance(device, walker.instance);
        }
        self.npc_walkers.clear();
        for &(model_id, _) in &self.npc_models {
            renderer.destroy_model(device, model_id);
        }
        self.npc_models.clear();
        for chunk in self.cooked_chunks.values() {
            for &inst in &chunk.insts {
                renderer.destroy_prop_instance(inst);
            }
            for &mesh in &chunk.meshes {
                renderer.destroy_prop_mesh(device, mesh);
            }
        }
        self.cooked_chunks.clear();
        for light in self.landmark_lights.values().copied() {
            renderer.destroy_light(light);
        }
        self.landmark_lights.clear();
        for cell in self.cells.values() {
            renderer.destroy_prop_instance(cell.terrain_inst);
            renderer.destroy_prop_mesh(device, cell.terrain_mesh);
            for &fi in &cell.foliage_insts {
                renderer.destroy_prop_instance(fi);
            }
        }
        self.cells.clear();
        for ent in self.entities.values() {
            renderer.destroy_prop_instance(ent.inst);
        }
        self.entities.clear();

        if let Some(a) = self.assets.take() {
            renderer.destroy_prop_instance(a.water_inst);
            renderer.destroy_prop_instance(a.player_body_inst);
            for limb in a.player_limbs {
                renderer.destroy_prop_instance(limb);
            }
            renderer.destroy_prop_instance(a.player_head_inst);
            for s in a.scarf_insts {
                renderer.destroy_prop_instance(s);
            }
            for p in a.particle_insts {
                renderer.destroy_prop_instance(p);
            }
            for mat in [
                a.terrain_mat,
                a.water_mat,
                a.trunk_mat,
                a.blossom_mat,
                a.grass_mat,
                a.boulder_mat,
                a.cairn_mat,
                a.player_body_mat,
                a.player_head_mat,
                a.scarf_mat,
                a.entity_matte_mat,
                a.entity_wood_mat,
                a.entity_metal_mat,
                a.entity_emissive_mat,
                a.particle_add_mat,
                a.particle_alpha_mat,
            ] {
                renderer.destroy_prop_material(device, mat);
            }
            for mesh in [
                a.water_mesh,
                a.trunk_mesh,
                a.blossom_mesh,
                a.grass_mesh,
                a.boulder_mesh,
                a.cairn_mesh,
                a.player_body_mesh,
                a.player_head_mesh,
                a.scarf_mesh,
                a.entity_cyl_mesh,
                a.particle_mesh,
            ] {
                renderer.destroy_prop_mesh(device, mesh);
            }
            renderer.destroy_prop_texture(device, a.terrain_tex);
            renderer.destroy_prop_texture(device, a.particle_tex);
        }
        self.terrain_revision = 0;
        self.last_stats = StageGpuStats::default();
    }

    /// Synchronizes streamed terrain cells, splatmap texture, foliage, playable character rig,
    /// trailing scarf, and live VFX particle billboards to `renderer`.
    pub fn sync(
        &mut self,
        device: &mut Device<'_>,
        renderer: &mut Renderer,
        runtime: &StageRuntime,
        report: &StageTickReport,
    ) -> Result<StageGpuStats> {
        if self.assets.is_none() {
            self.assets = Some(create_shared_assets(device, renderer, runtime.terrain())?);
            self.terrain_revision = runtime.terrain().map_or(0, |t| t.revision);
        }

        // 1. Update terrain splatmap albedo texture & invalidate cell GPU meshes on sculpt.
        if let Some(terrain) = runtime.terrain()
            && terrain.revision != self.terrain_revision
        {
            if let Some(a) = &self.assets {
                let rgba = bake_terrain_splat_rgba(terrain, TERRAIN_TEX_SIZE);
                renderer.update_prop_texture(device, a.terrain_tex, &rgba)?;
            }
            for cell in self.cells.values() {
                renderer.destroy_prop_instance(cell.terrain_inst);
                renderer.destroy_prop_mesh(device, cell.terrain_mesh);
                for &fi in &cell.foliage_insts {
                    renderer.destroy_prop_instance(fi);
                }
            }
            self.cells.clear();
            for chunk in self.cooked_chunks.values() {
                for &inst in &chunk.insts {
                    renderer.destroy_prop_instance(inst);
                }
                for &mesh in &chunk.meshes {
                    renderer.destroy_prop_mesh(device, mesh);
                }
            }
            self.cooked_chunks.clear();
            self.terrain_revision = terrain.revision;
        }

        // 1b. Evict GPU cooked `.gbew` chunks no longer resident in `StreamingChunkLoader`.
        if let Some(loader) = runtime.chunk_loader() {
            let stale_chunks: Vec<CellCoord> = self
                .cooked_chunks
                .keys()
                .copied()
                .filter(|c| !loader.resident_chunks().contains_key(c))
                .collect();
            let identity = mat4_from_trs_deg([0.0; 3], [0.0; 3], [1.0; 3]);
            for coord in stale_chunks {
                if let Some(old) = self.cooked_chunks.remove(&coord) {
                    for inst in old.insts {
                        renderer.destroy_prop_instance(inst);
                    }
                    for mesh in old.meshes {
                        renderer.destroy_prop_mesh(device, mesh);
                    }
                }
                if let Some(cell) = self.cells.get(&coord) {
                    let _ = renderer.set_prop_instance(cell.terrain_inst, &identity, true);
                }
            }
        }

        // 2. Sync WorldPartitionStreamer cells (evict stale, upload newly streamed ActiveFull/HLOD).
        let mut foliage_total = 0usize;
        if let Some(streamer) = runtime.streamer() {
            let live_coords: BTreeSet<CellCoord> = streamer.cells().keys().copied().collect();
            let stale: Vec<CellCoord> = self
                .cells
                .keys()
                .copied()
                .filter(|c| !live_coords.contains(c))
                .collect();
            for coord in stale {
                if let Some(old) = self.cells.remove(&coord) {
                    renderer.destroy_prop_instance(old.terrain_inst);
                    renderer.destroy_prop_mesh(device, old.terrain_mesh);
                    for fi in old.foliage_insts {
                        renderer.destroy_prop_instance(fi);
                    }
                }
            }

            let assets = self.assets.as_ref().expect("assets initialized");
            let terrain_mat = assets.terrain_mat;
            let trunk_mesh = assets.trunk_mesh;
            let trunk_mat = assets.trunk_mat;
            let blossom_mesh = assets.blossom_mesh;
            let blossom_mat = assets.blossom_mat;
            let grass_mesh = assets.grass_mesh;
            let grass_mat = assets.grass_mat;
            let boulder_mesh = assets.boulder_mesh;
            let boulder_mat = assets.boulder_mat;
            let cairn_mesh = assets.cairn_mesh;
            let cairn_mat = assets.cairn_mat;

            for (&coord, cell) in streamer.cells() {
                let up_to_date = self
                    .cells
                    .get(&coord)
                    .is_some_and(|g| g.tier == cell.tier && g.digest == cell.digest);
                if up_to_date {
                    continue;
                }
                if let Some(old) = self.cells.remove(&coord) {
                    renderer.destroy_prop_instance(old.terrain_inst);
                    renderer.destroy_prop_mesh(device, old.terrain_mesh);
                    for fi in old.foliage_insts {
                        renderer.destroy_prop_instance(fi);
                    }
                }

                let mesh_data = MeshData {
                    positions: &cell.terrain_mesh.positions,
                    normals: &cell.terrain_mesh.normals,
                    uvs: &cell.terrain_mesh.uvs,
                    indices: &cell.terrain_mesh.indices,
                };
                let terrain_mesh = renderer.create_prop_mesh(device, &mesh_data)?;
                let identity = mat4_from_trs_deg([0.0; 3], [0.0; 3], [1.0; 3]);
                let terrain_inst =
                    renderer.create_prop_instance(terrain_mesh, terrain_mat, &identity)?;
                if self.cooked_chunks.contains_key(&coord) {
                    renderer.set_prop_instance(terrain_inst, &identity, false)?;
                }

                let mut foliage_insts = Vec::new();
                if cell.tier == CellTier::ActiveFull {
                    for f in cell.foliage.iter().take(MAX_FOLIAGE_PER_CELL) {
                        let yaw_deg = f.yaw_rad.to_degrees();
                        let sway = evaluate_wind_sway(f, 0.85, report.sim_time_s);
                        let m = mat4_from_trs_deg(
                            f.position,
                            [sway[0] * 18.0, yaw_deg, sway[1] * 18.0],
                            [f.scale, f.scale, f.scale],
                        );
                        match f.species_index {
                            0 => {
                                // Cherry tree: trunk + blossom crown
                                foliage_insts.push(
                                    renderer.create_prop_instance(trunk_mesh, trunk_mat, &m)?,
                                );
                                let crown_m = mat4_from_trs_deg(
                                    [f.position[0], f.position[1] + 2.7 * f.scale, f.position[2]],
                                    [sway[0] * 24.0, yaw_deg, sway[1] * 24.0],
                                    [f.scale, f.scale, f.scale],
                                );
                                foliage_insts.push(renderer.create_prop_instance(
                                    blossom_mesh,
                                    blossom_mat,
                                    &crown_m,
                                )?);
                            }
                            1 => {
                                foliage_insts.push(
                                    renderer.create_prop_instance(grass_mesh, grass_mat, &m)?,
                                );
                            }
                            2 => {
                                foliage_insts.push(renderer.create_prop_instance(
                                    boulder_mesh,
                                    boulder_mat,
                                    &m,
                                )?);
                            }
                            _ => {
                                foliage_insts.push(
                                    renderer.create_prop_instance(cairn_mesh, cairn_mat, &m)?,
                                );
                            }
                        }
                    }
                }
                self.cells.insert(
                    coord,
                    GpuCell {
                        tier: cell.tier,
                        digest: cell.digest,
                        terrain_mesh,
                        terrain_inst,
                        foliage_insts,
                    },
                );
            }

            for cell in self.cells.values() {
                foliage_total += cell.foliage_insts.len();
            }
        }

        // 3. Sync playable character rig (attached skinned GLB avatar OR articulated multi-limb
        //    procedural traveler rig) + gaze head + trailing Verlet wind scarf.
        let assets = self.assets.as_ref().expect("assets initialized");
        let zero = mat4_from_trs_deg([0.0; 3], [0.0; 3], [0.001; 3]);
        if let Some(ch) = &report.character {
            let yaw_deg = ch.facing_yaw_rad.to_degrees();
            let crouch_y = if ch.crouching { 0.72 } else { 1.0 };
            let stride_amp = if !ch.grounded {
                0.35
            } else {
                (ch.horizontal_speed / 6.5).clamp(0.0, 1.0)
            };
            let stride_phase = report.sim_time_s * (6.5 + ch.horizontal_speed * 1.15);
            let swing_deg = stride_phase.sin() * 34.0 * stride_amp;
            let bob = if ch.grounded && ch.horizontal_speed > 0.35 {
                stride_phase.sin().abs() * 0.065 * stride_amp
            } else {
                0.0
            };
            let gaze_yaw = report.anim_graph.as_ref().map_or(0.0, |a| a.gaze_yaw_deg);
            let gaze_pitch = report.anim_graph.as_ref().map_or(0.0, |a| a.gaze_pitch_deg);
            let mut scarf_anchor_world: Option<V3> = None;

            if let Some(pm) = &self.player_model {
                // Hide procedural box/sphere fallback while a real skinned GLB avatar is bound.
                renderer.set_prop_instance(assets.player_body_inst, &zero, false)?;
                for &inst in &assets.player_limbs {
                    renderer.set_prop_instance(inst, &zero, false)?;
                }
                renderer.set_prop_instance(assets.player_head_inst, &zero, false)?;

                let model_m = mat4_from_trs_deg(
                    ch.feet_position,
                    [0.0, yaw_deg + pm.yaw_offset_deg, 0.0],
                    [pm.scale, pm.scale * crouch_y, pm.scale],
                );
                {
                    let (pose, model) = renderer.model_pose_and_model(pm.instance)?;
                    *pose = Pose::rest(model);
                    if let Some(ag) = &report.anim_graph {
                        for layer in &ag.clips {
                            if let Some(clip_idx) = resolve_clip_index(&pm.clip_map, &layer.clip) {
                                let dur = model.clips[clip_idx].duration.max(1e-4);
                                let t = layer.time_s.rem_euclid(dur);
                                pose.apply(model, clip_idx, t, layer.weight);
                            }
                        }
                    }
                    let yaw_rad = gaze_yaw.to_radians();
                    let pitch_rad = gaze_pitch.to_radians();
                    if let Some(neck) = pm.neck_node
                        && neck < pose.rotation.len()
                    {
                        let q = quat_from_euler_yxz(yaw_rad * 0.35, pitch_rad * 0.35);
                        pose.rotation[neck] = quat_mul(pose.rotation[neck], q);
                    }
                    if let Some(head) = pm.head_node
                        && head < pose.rotation.len()
                    {
                        let q = quat_from_euler_yxz(yaw_rad * 0.65, pitch_rad * 0.65);
                        pose.rotation[head] = quat_mul(pose.rotation[head], q);
                    }
                }
                renderer.set_model_instance(pm.instance, &model_m, true)?;
                renderer.update_model_instance(device, pm.instance)?;
                if let Some(anchor_node) = pm.scarf_node.or(pm.neck_node)
                    && let Ok(world_m) = renderer.model_node_world(pm.instance, anchor_node)
                {
                    scarf_anchor_world = Some([world_m[12], world_m[13], world_m[14]]);
                }
            } else {
                let root_m = mat4_from_trs_deg(
                    [
                        ch.feet_position[0],
                        ch.feet_position[1] + bob,
                        ch.feet_position[2],
                    ],
                    [0.0, yaw_deg, 0.0],
                    [1.0, 1.0, 1.0],
                );

                // Cloak torso
                let body_m = mat4_mul(
                    &root_m,
                    &mat4_from_trs_deg(
                        [0.0, 0.96 * crouch_y, 0.0],
                        [stride_amp * 6.0, 0.0, 0.0],
                        [0.38, 0.62 * crouch_y, 0.26],
                    ),
                );
                renderer.set_prop_instance(assets.player_body_inst, &body_m, true)?;

                // Shoulders mantle + Left/Right arms + Left/Right striding legs
                let limb_locals = [
                    // 0: shoulder mantle
                    mat4_from_trs_deg([0.0, 1.24 * crouch_y, 0.0], [0.0; 3], [0.54, 0.14, 0.30]),
                    // 1: left arm
                    mat4_from_trs_deg(
                        [-0.28, 0.94 * crouch_y, 0.0],
                        [swing_deg, 0.0, 6.0],
                        [0.12, 0.48 * crouch_y, 0.12],
                    ),
                    // 2: right arm
                    mat4_from_trs_deg(
                        [0.28, 0.94 * crouch_y, 0.0],
                        [-swing_deg, 0.0, -6.0],
                        [0.12, 0.48 * crouch_y, 0.12],
                    ),
                    // 3: left leg
                    mat4_from_trs_deg(
                        [-0.12, 0.34 * crouch_y, 0.0],
                        [-swing_deg * 1.15, 0.0, 0.0],
                        [0.14, 0.66 * crouch_y, 0.15],
                    ),
                    // 4: right leg
                    mat4_from_trs_deg(
                        [0.12, 0.34 * crouch_y, 0.0],
                        [swing_deg * 1.15, 0.0, 0.0],
                        [0.14, 0.66 * crouch_y, 0.15],
                    ),
                ];
                for (&inst, local) in assets.player_limbs.iter().zip(limb_locals.iter()) {
                    let m = mat4_mul(&root_m, local);
                    renderer.set_prop_instance(inst, &m, true)?;
                }

                let head_m = mat4_from_trs_deg(
                    [
                        ch.feet_position[0],
                        ch.feet_position[1] + 1.54 * crouch_y + bob,
                        ch.feet_position[2],
                    ],
                    [0.0, yaw_deg + gaze_yaw, 0.0],
                    [0.21, 0.23, 0.21],
                );
                renderer.set_prop_instance(assets.player_head_inst, &head_m, true)?;
            }

            let spring_nodes = runtime
                .anim_graph_ref_springs()
                .map(|s| s.as_slice())
                .unwrap_or(&[]);
            for (i, &inst) in assets.scarf_insts.iter().enumerate() {
                if let Some(chain) = spring_nodes.first()
                    && let Some(node) = chain.nodes.get(i)
                {
                    let pos = if let Some(anchor) = scarf_anchor_world
                        && let Some(first) = chain.nodes.first()
                    {
                        [
                            anchor[0] + (node.position[0] - first.position[0]),
                            anchor[1] + (node.position[1] - first.position[1]),
                            anchor[2] + (node.position[2] - first.position[2]),
                        ]
                    } else {
                        node.position
                    };
                    let scale = (0.14 - i as f32 * 0.025).max(0.06);
                    let sm = mat4_from_trs_deg(
                        pos,
                        [0.0, yaw_deg, 0.0],
                        [scale, scale * 0.45, scale * 1.4],
                    );
                    renderer.set_prop_instance(inst, &sm, true)?;
                } else {
                    let base = scarf_anchor_world.unwrap_or([
                        ch.feet_position[0],
                        ch.feet_position[1] + 1.35 * crouch_y + bob,
                        ch.feet_position[2],
                    ]);
                    let behind = [
                        base[0] - ch.facing_yaw_rad.sin() * (0.22 + i as f32 * 0.16),
                        base[1] - i as f32 * 0.16 * crouch_y,
                        base[2] + ch.facing_yaw_rad.cos() * (0.22 + i as f32 * 0.16),
                    ];
                    let sm = mat4_from_trs_deg(behind, [0.0, yaw_deg, 0.0], [0.12, 0.05, 0.18]);
                    renderer.set_prop_instance(inst, &sm, true)?;
                }
            }
        } else {
            if let Some(pm) = &self.player_model {
                renderer.set_model_instance(pm.instance, &zero, false)?;
            }
            renderer.set_prop_instance(assets.player_body_inst, &zero, false)?;
            for &inst in &assets.player_limbs {
                renderer.set_prop_instance(inst, &zero, false)?;
            }
            renderer.set_prop_instance(assets.player_head_inst, &zero, false)?;
            for &inst in &assets.scarf_insts {
                renderer.set_prop_instance(inst, &zero, false)?;
            }
        }

        // 3b. Sync StageWorld `"primitive"` entities (architectural prefabs, dynamic 160 Hz rigid
        //     bodies, sequencer-animated stage props) with batched shared materials & tinting,
        //     plus dynamic tiled point lights on emissive shrine/lantern/beacon entities.
        let hours = report
            .env
            .as_ref()
            .map_or(16.5, |e| e.time_of_day_hours);
        let dusk_factor = dusk_lantern_factor(hours);
        let mut live_ent_ids = BTreeSet::new();
        let mut live_light_ids = BTreeSet::new();
        for (id, ent) in runtime.stage().entities() {
            let Some(prim) = ent.components.get("primitive") else {
                continue;
            };
            live_ent_ids.insert(id.clone());
            let kind_str = prim
                .get("kind")
                .and_then(|v| v.string().ok())
                .unwrap_or("box");
            let mat_str = prim
                .get("material")
                .and_then(|v| v.string().ok())
                .unwrap_or("matte");
            let kind_code: u8 = match kind_str {
                "sphere" => 1,
                "cylinder" => 2,
                _ => 0,
            };
            let mat_code: u8 = match mat_str {
                "wood" => 1,
                "metal" => 2,
                "emissive" => 3,
                _ => 0,
            };
            let mesh = match kind_code {
                1 => assets.player_head_mesh,
                2 => assets.entity_cyl_mesh,
                _ => assets.player_body_mesh,
            };
            let mat = match mat_code {
                1 => assets.entity_wood_mat,
                2 => assets.entity_metal_mat,
                3 => assets.entity_emissive_mat,
                _ => assets.entity_matte_mat,
            };
            let tint = parse_rgba(prim.get("color"));
            let needs_create = self
                .entities
                .get(id)
                .is_none_or(|g| g.kind != kind_code || g.mat_kind != mat_code);
            if needs_create {
                if let Some(old) = self.entities.remove(id) {
                    renderer.destroy_prop_instance(old.inst);
                }
                let inst = renderer.create_prop_instance(mesh, mat, &ent.world_matrix)?;
                renderer.set_prop_instance(inst, &ent.world_matrix, ent.world_visible)?;
                renderer.set_prop_instance_tint(inst, tint)?;
                self.entities.insert(
                    id.clone(),
                    GpuEntity {
                        kind: kind_code,
                        mat_kind: mat_code,
                        inst,
                    },
                );
            } else if let Some(gpu_ent) = self.entities.get(id) {
                renderer.set_prop_instance(gpu_ent.inst, &ent.world_matrix, ent.world_visible)?;
                renderer.set_prop_instance_tint(gpu_ent.inst, tint)?;
            }
            if mat_code == 3
                && ent.world_visible
                && (self.landmark_lights.contains_key(id)
                    || live_light_ids.len() < MAX_LANDMARK_LIGHTS)
            {
                let pos = [
                    ent.world_matrix[12],
                    ent.world_matrix[13] + 0.15,
                    ent.world_matrix[14],
                ];
                let is_guide = id.starts_with("nav_guide_");
                let desc = LightDesc {
                    position: pos,
                    range: if is_guide { 7.5 } else { 15.0 },
                    color: [
                        tint[0].max(0.25),
                        tint[1].max(0.22),
                        tint[2].max(0.14),
                    ],
                    intensity: if is_guide {
                        1.8 + dusk_factor * 2.2
                    } else {
                        2.4 + dusk_factor * 5.2
                    },
                    spot: None,
                    follows_lamps: false,
                    shadow: 0.0,
                };
                if let Some(&light_id) = self.landmark_lights.get(id) {
                    let _ = renderer.set_light(light_id, &desc);
                    live_light_ids.insert(id.clone());
                } else if let Ok(light_id) = renderer.create_light(&desc) {
                    self.landmark_lights.insert(id.clone(), light_id);
                    live_light_ids.insert(id.clone());
                }
            }
        }
        let stale_lights: Vec<String> = self
            .landmark_lights
            .keys()
            .filter(|id| !live_light_ids.contains(*id))
            .cloned()
            .collect();
        for id in stale_lights {
            if let Some(light_id) = self.landmark_lights.remove(&id) {
                renderer.destroy_light(light_id);
            }
        }
        let stale_ents: Vec<String> = self
            .entities
            .keys()
            .filter(|id| !live_ent_ids.contains(*id))
            .cloned()
            .collect();
        for id in stale_ents {
            if let Some(old) = self.entities.remove(&id) {
                renderer.destroy_prop_instance(old.inst);
            }
        }

        // 3c. Sync autonomous GPU-skinned NPC patrol walkers onto shared 16-joint explorer rigs.
        let walker_poses = runtime.npc_walker_poses();
        let mut live_walkers = BTreeSet::new();
        if !walker_poses.is_empty() && self.npc_models.is_empty() {
            let palettes = [
                (
                    [0.52, 0.16, 0.20, 1.0],
                    [0.84, 0.68, 0.30, 1.0],
                    [0.98, 0.72, 0.32, 1.0],
                    [0.85, 0.52, 0.18],
                ),
                (
                    [0.16, 0.38, 0.32, 1.0],
                    [0.74, 0.62, 0.38, 1.0],
                    [0.32, 0.94, 0.72, 1.0],
                    [0.24, 0.78, 0.56],
                ),
                (
                    [0.44, 0.30, 0.16, 1.0],
                    [0.32, 0.44, 0.58, 1.0],
                    [0.95, 0.84, 0.42, 1.0],
                    [0.82, 0.64, 0.22],
                ),
            ];
            for (coat, accent, visor, emissive) in palettes {
                let model = crate::assets::avatar::build_explorer_avatar_with_palette(
                    coat, accent, visor, emissive,
                );
                let walk_clip = model
                    .clips
                    .iter()
                    .position(|c| c.name.eq_ignore_ascii_case("locomotion_walk"));
                let model_id = renderer.create_model(device, model, &[])?;
                self.npc_models.push((model_id, walk_clip));
            }
        }
        for w in &walker_poses {
            live_walkers.insert(w.id.clone());
            let palette_idx = (w.palette as usize) % self.npc_models.len().max(1);
            let m = mat4_from_trs_deg(
                w.feet,
                [0.0, w.yaw_rad.to_degrees(), 0.0],
                [0.96, 0.96, 0.96],
            );
            if !self.npc_walkers.contains_key(&w.id)
                && let Some(&(model_id, walk_clip)) = self.npc_models.get(palette_idx)
            {
                let instance = renderer.create_model_instance(device, model_id, &m)?;
                self.npc_walkers.insert(
                    w.id.clone(),
                    GpuNpcWalker {
                        instance,
                        walk_clip,
                    },
                );
            }
            if let Some(gpu_w) = self.npc_walkers.get(&w.id) {
                {
                    let (pose, model) = renderer.model_pose_and_model(gpu_w.instance)?;
                    *pose = Pose::rest(model);
                    if let Some(clip_idx) = gpu_w.walk_clip
                        && clip_idx < model.clips.len()
                    {
                        let dur = model.clips[clip_idx].duration.max(1e-4);
                        pose.apply(model, clip_idx, w.walk_time_s.rem_euclid(dur), 1.0);
                    }
                }
                renderer.set_model_instance(gpu_w.instance, &m, true)?;
                renderer.update_model_instance(device, gpu_w.instance)?;
            }
        }
        let stale_walkers: Vec<String> = self
            .npc_walkers
            .keys()
            .filter(|id| !live_walkers.contains(*id))
            .cloned()
            .collect();
        for id in stale_walkers {
            if let Some(old) = self.npc_walkers.remove(&id) {
                renderer.destroy_model_instance(device, old.instance);
            }
        }

        // 4. Sync live VFX particle billboards oriented toward the active camera.
        let particles = runtime.world_particles();
        let cam_eye = report.camera.eye;
        let cam_fwd = normalize3(sub3(report.camera.target, cam_eye));
        let cam_right = normalize(cross(cam_fwd, [0.0, 1.0, 0.0]));
        let cam_up = normalize(cross(cam_right, cam_fwd));
        let active_p = particles.len().min(assets.particle_insts.len());

        for (idx, &inst) in assets.particle_insts.iter().enumerate() {
            if let Some(p) = particles.get(idx) {
                let mat = if p.additive {
                    assets.particle_add_mat
                } else {
                    assets.particle_alpha_mat
                };
                renderer.set_prop_instance_material(inst, mat)?;
                let m = billboard_matrix(p.position, cam_right, cam_up, cam_fwd, p.size * 2.4);
                renderer.set_prop_instance(inst, &m, true)?;
                renderer.set_prop_instance_tint(inst, p.rgba)?;
            } else {
                let hidden = mat4_from_trs_deg([0.0; 3], [0.0; 3], [0.001; 3]);
                renderer.set_prop_instance(inst, &hidden, false)?;
            }
        }

        self.last_stats = StageGpuStats {
            gpu_cells: self.cells.len(),
            gpu_foliage_instances: foliage_total,
            gpu_entities: self.entities.len(),
            gpu_particles: active_p,
            terrain_revision: self.terrain_revision,
            gpu_cooked_chunks: self.cooked_chunks.len(),
            gpu_npc_walkers: self.npc_walkers.len(),
        };
        Ok(self.last_stats)
    }
}

fn dusk_lantern_factor(hours: f32) -> f32 {
    let h = hours.rem_euclid(24.0);
    if !(6.0..=18.5).contains(&h) {
        1.0
    } else if h < 8.0 {
        ((8.0 - h) / 2.0).clamp(0.0, 1.0)
    } else if h > 16.0 {
        ((h - 16.0) / 2.5).clamp(0.0, 1.0)
    } else {
        0.15
    }
}

fn resolve_clip_index(clip_map: &BTreeMap<String, usize>, clip_name: &str) -> Option<usize> {
    let key = clip_name.to_ascii_lowercase();
    if let Some(&idx) = clip_map.get(&key) {
        return Some(idx);
    }
    let suffix = key.rsplit('_').next().unwrap_or(&key);
    if let Some(&idx) = clip_map.get(suffix) {
        return Some(idx);
    }
    clip_map
        .iter()
        .find(|(name, _)| name.contains(suffix) || (suffix == "airborne" && name.contains("jump")))
        .map(|(_, &idx)| idx)
}

fn quat_from_euler_yxz(yaw: f32, pitch: f32) -> [f32; 4] {
    let (sy, cy) = (yaw * 0.5).sin_cos();
    let (sp, cp) = (pitch * 0.5).sin_cos();
    [cy * sp, sy * cp, -sy * sp, cy * cp]
}

fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn parse_rgba(val: Option<&Value>) -> [f32; 4] {
    let Some(arr) = val.and_then(|v| v.array().ok()) else {
        return [1.0, 1.0, 1.0, 1.0];
    };
    if arr.len() < 3 {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let r = arr[0].float().unwrap_or(1.0).clamp(0.0, 1.0);
    let g = arr[1].float().unwrap_or(1.0).clamp(0.0, 1.0);
    let b = arr[2].float().unwrap_or(1.0).clamp(0.0, 1.0);
    let a = arr
        .get(3)
        .and_then(|v| v.float().ok())
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);
    [r, g, b, a]
}

fn billboard_matrix(pos: V3, right: V3, up: V3, fwd: V3, size: f32) -> M4 {
    let s = size.max(0.01);
    [
        right[0] * s,
        right[1] * s,
        right[2] * s,
        0.0,
        up[0] * s,
        up[1] * s,
        up[2] * s,
        0.0,
        -fwd[0] * s,
        -fwd[1] * s,
        -fwd[2] * s,
        0.0,
        pos[0],
        pos[1],
        pos[2],
        1.0,
    ]
}

fn create_shared_assets(
    device: &mut Device<'_>,
    renderer: &mut Renderer,
    terrain: Option<&TerrainField>,
) -> Result<SharedAssets> {
    let rgba = match terrain {
        Some(t) => bake_terrain_splat_rgba(t, TERRAIN_TEX_SIZE),
        None => vec![180u8; (TERRAIN_TEX_SIZE * TERRAIN_TEX_SIZE * 4) as usize],
    };
    let terrain_tex =
        renderer.create_prop_texture(device, (TERRAIN_TEX_SIZE, TERRAIN_TEX_SIZE), &rgba, true)?;
    let terrain_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "openworld_terrain".into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.88,
            metallic: 0.0,
            base_texture: Some(terrain_tex),
            casts_shadow: true,
            ..MaterialDesc::default()
        },
    )?;

    let (wp, wn, wu, wi) = build_plane_mesh(640.0, 640.0);
    let water_mesh = renderer.create_prop_mesh(
        device,
        &MeshData {
            positions: &wp,
            normals: &wn,
            uvs: &wu,
            indices: &wi,
        },
    )?;
    let water_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "openworld_ocean".into(),
            base_color: [0.12, 0.34, 0.46, 0.94],
            roughness: 0.14,
            metallic: 0.05,
            shading: Shading::Water,
            casts_shadow: false,
            ..MaterialDesc::default()
        },
    )?;
    let sea_y = terrain.map_or(0.0, |t| t.sea_level_y);
    let water_inst = renderer.create_prop_instance(
        water_mesh,
        water_mat,
        &mat4_from_trs_deg([0.0, sea_y, 0.0], [0.0; 3], [1.0; 3]),
    )?;

    let (tp, tn, tu, ti) = build_cylinder_mesh(0.26, 0.14, 2.8, 7);
    let trunk_mesh = renderer.create_prop_mesh(
        device,
        &MeshData {
            positions: &tp,
            normals: &tn,
            uvs: &tu,
            indices: &ti,
        },
    )?;
    let trunk_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "bark_trunk".into(),
            base_color: [0.24, 0.16, 0.12, 1.0],
            roughness: 0.9,
            ..MaterialDesc::default()
        },
    )?;

    let (bp, bn, bu, bi) = build_cherry_canopy_mesh();
    let blossom_mesh = renderer.create_prop_mesh(
        device,
        &MeshData {
            positions: &bp,
            normals: &bn,
            uvs: &bu,
            indices: &bi,
        },
    )?;
    let blossom_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "cherry_blossom".into(),
            base_color: [0.98, 0.68, 0.78, 1.0],
            roughness: 0.62,
            subsurface: Some(0.55),
            ..MaterialDesc::default()
        },
    )?;

    let (gp, gn, gu, gi) = build_grass_tuft_mesh();
    let grass_mesh = renderer.create_prop_mesh(
        device,
        &MeshData {
            positions: &gp,
            normals: &gn,
            uvs: &gu,
            indices: &gi,
        },
    )?;
    let grass_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "meadow_grass".into(),
            base_color: [0.22, 0.48, 0.21, 1.0],
            roughness: 0.78,
            casts_shadow: false,
            ..MaterialDesc::default()
        },
    )?;

    let (rp, rn, ru, ri) = build_sphere_mesh(0.95, 7, 5);
    let boulder_mesh = renderer.create_prop_mesh(
        device,
        &MeshData {
            positions: &rp,
            normals: &rn,
            uvs: &ru,
            indices: &ri,
        },
    )?;
    let boulder_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "coastal_boulder".into(),
            base_color: [0.36, 0.37, 0.39, 1.0],
            roughness: 0.86,
            ..MaterialDesc::default()
        },
    )?;

    let (cp, cn, cu, ci) = build_box_mesh(0.65, 1.35, 0.65);
    let cairn_mesh = renderer.create_prop_mesh(
        device,
        &MeshData {
            positions: &cp,
            normals: &cn,
            uvs: &cu,
            indices: &ci,
        },
    )?;
    let cairn_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "highland_cairn".into(),
            base_color: [0.68, 0.66, 0.62, 1.0],
            emissive: [0.85, 0.56, 0.22],
            lamp: true,
            roughness: 0.72,
            ..MaterialDesc::default()
        },
    )?;

    let (pbp, pbn, pbu, pbi) = build_box_mesh(1.0, 1.0, 1.0);
    let player_body_mesh = renderer.create_prop_mesh(
        device,
        &MeshData {
            positions: &pbp,
            normals: &pbn,
            uvs: &pbu,
            indices: &pbi,
        },
    )?;
    let player_body_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "traveler_cloak".into(),
            base_color: [0.16, 0.24, 0.42, 1.0],
            roughness: 0.55,
            sheen: Some(0.35),
            ..MaterialDesc::default()
        },
    )?;
    let hidden = mat4_from_trs_deg([0.0; 3], [0.0; 3], [0.001; 3]);
    let player_body_inst =
        renderer.create_prop_instance(player_body_mesh, player_body_mat, &hidden)?;
    renderer.set_prop_instance(player_body_inst, &hidden, false)?;
    let mut player_limbs = [player_body_inst; 5];
    for slot in &mut player_limbs {
        let inst = renderer.create_prop_instance(player_body_mesh, player_body_mat, &hidden)?;
        renderer.set_prop_instance(inst, &hidden, false)?;
        *slot = inst;
    }

    let (ecp, ecn, ecu, eci) = build_cylinder_mesh(0.5, 0.5, 1.0, 12);
    let entity_cyl_mesh = renderer.create_prop_mesh(
        device,
        &MeshData {
            positions: &ecp,
            normals: &ecn,
            uvs: &ecu,
            indices: &eci,
        },
    )?;
    let entity_matte_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "stage_entity_matte".into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.78,
            metallic: 0.0,
            ..MaterialDesc::default()
        },
    )?;
    let entity_wood_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "stage_entity_wood".into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.58,
            metallic: 0.04,
            ..MaterialDesc::default()
        },
    )?;
    let entity_metal_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "stage_entity_metal".into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.24,
            metallic: 0.92,
            ..MaterialDesc::default()
        },
    )?;
    let entity_emissive_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "stage_entity_emissive".into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            emissive: [1.6, 1.25, 0.75],
            lamp: true,
            roughness: 0.35,
            ..MaterialDesc::default()
        },
    )?;

    let (php, phn, phu, phi) = build_sphere_mesh(1.0, 12, 8);
    let player_head_mesh = renderer.create_prop_mesh(
        device,
        &MeshData {
            positions: &php,
            normals: &phn,
            uvs: &phu,
            indices: &phi,
        },
    )?;
    let player_head_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "traveler_head".into(),
            base_color: [0.92, 0.88, 0.82, 1.0],
            roughness: 0.42,
            ..MaterialDesc::default()
        },
    )?;
    let player_head_inst =
        renderer.create_prop_instance(player_head_mesh, player_head_mat, &hidden)?;
    renderer.set_prop_instance(player_head_inst, &hidden, false)?;

    let scarf_mesh = renderer.create_prop_mesh(
        device,
        &MeshData {
            positions: &pbp,
            normals: &pbn,
            uvs: &pbu,
            indices: &pbi,
        },
    )?;
    let scarf_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "traveler_scarf".into(),
            base_color: [0.86, 0.22, 0.24, 1.0],
            emissive: [0.16, 0.03, 0.04],
            roughness: 0.5,
            ..MaterialDesc::default()
        },
    )?;
    let mut scarf_insts = Vec::with_capacity(SCARF_SEGMENTS);
    for _ in 0..SCARF_SEGMENTS {
        let inst = renderer.create_prop_instance(scarf_mesh, scarf_mat, &hidden)?;
        renderer.set_prop_instance(inst, &hidden, false)?;
        scarf_insts.push(inst);
    }

    let particle_rgba = bake_soft_glow_rgba(32);
    let particle_tex = renderer.create_prop_texture(device, (32, 32), &particle_rgba, true)?;
    let (qp, qn, qu, qi) = build_quad_mesh();
    let particle_mesh = renderer.create_prop_mesh(
        device,
        &MeshData {
            positions: &qp,
            normals: &qn,
            uvs: &qu,
            indices: &qi,
        },
    )?;
    let particle_add_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "vfx_additive".into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            base_texture: Some(particle_tex),
            emissive: [1.4, 0.95, 0.55],
            blend: BlendMode::Add,
            casts_shadow: false,
            depth_write: false,
            ..MaterialDesc::default()
        },
    )?;
    let particle_alpha_mat = renderer.create_prop_material(
        device,
        &MaterialDesc {
            name: "vfx_alpha".into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            base_texture: Some(particle_tex),
            blend: BlendMode::Alpha,
            casts_shadow: false,
            depth_write: false,
            ..MaterialDesc::default()
        },
    )?;
    let mut particle_insts = Vec::with_capacity(MAX_GPU_PARTICLES);
    for _ in 0..MAX_GPU_PARTICLES {
        let inst = renderer.create_prop_instance(particle_mesh, particle_add_mat, &hidden)?;
        renderer.set_prop_instance(inst, &hidden, false)?;
        particle_insts.push(inst);
    }

    Ok(SharedAssets {
        terrain_tex,
        terrain_mat,
        water_mesh,
        water_mat,
        water_inst,
        trunk_mesh,
        trunk_mat,
        blossom_mesh,
        blossom_mat,
        grass_mesh,
        grass_mat,
        boulder_mesh,
        boulder_mat,
        cairn_mesh,
        cairn_mat,
        player_body_mesh,
        player_body_mat,
        player_body_inst,
        player_limbs,
        player_head_mesh,
        player_head_mat,
        player_head_inst,
        scarf_mesh,
        scarf_mat,
        scarf_insts,
        entity_cyl_mesh,
        entity_matte_mat,
        entity_wood_mat,
        entity_metal_mat,
        entity_emissive_mat,
        particle_tex,
        particle_mesh,
        particle_add_mat,
        particle_alpha_mat,
        particle_insts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ganbate_runtime::terrain::SculptBrush;

    #[test]
    fn splatmap_bakes_distinct_biomes_and_updates_on_sculpt() {
        let mut terrain = TerrainField::generate_coastal_island(33, 33, 4.0, 2026).unwrap();
        let before = bake_terrain_splat_rgba(&terrain, 64);
        assert_eq!(before.len(), 64 * 64 * 4);
        let distinct_colors = before
            .chunks_exact(4)
            .map(|c| (c[0] >> 4, c[1] >> 4, c[2] >> 4))
            .collect::<BTreeSet<_>>()
            .len();
        assert!(
            distinct_colors >= 4,
            "expected multi-biome terrain splatmap, got {distinct_colors} color buckets"
        );

        terrain.sculpt_brush(SculptBrush::Raise, 16.0, -16.0, 14.0, 12.0);
        let after = bake_terrain_splat_rgba(&terrain, 64);
        assert_ne!(before, after, "sculpting must update baked splatmap pixels");
    }

    #[test]
    fn skinned_avatar_clip_resolution_and_gaze_quaternions_are_valid() {
        let clips = BTreeMap::from([
            ("idle_breath".to_string(), 0usize),
            ("walk_loop".to_string(), 1usize),
            ("run_fast".to_string(), 2usize),
            ("jump_air".to_string(), 3usize),
        ]);
        assert_eq!(resolve_clip_index(&clips, "locomotion_idle"), Some(0));
        assert_eq!(resolve_clip_index(&clips, "locomotion_walk"), Some(1));
        assert_eq!(resolve_clip_index(&clips, "locomotion_run"), Some(2));
        assert_eq!(resolve_clip_index(&clips, "locomotion_airborne"), Some(3));

        let q = quat_from_euler_yxz(0.35, -0.15);
        let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "gaze quaternion must be unit length");
        let combined = quat_mul([0.0, 0.0, 0.0, 1.0], q);
        assert_eq!(combined, q);
        assert!(dusk_lantern_factor(21.0) > 0.95);
        assert!(dusk_lantern_factor(12.0) < 0.25);
        assert!(dusk_lantern_factor(17.5) > dusk_lantern_factor(12.0));
    }
}
