//! Live runtime entity world & prefab spawner backed by `ganbate-scene` documents.
//!
//! Entities carry deterministic string IDs (derived deterministically on prefab spawn via
//! `ganbate_core::id::derived`), parent links, local TRS transforms, visibility flags, component
//! payloads, and propagated column-major world matrices recomputed in parent-before-child order.

use std::collections::{BTreeMap, BTreeSet};

use ganbate_core::id::derived;
use ganbate_core::json::Value;
use ganbate_scene::scene::{self, Resolved};

use crate::math::{IDENTITY_MAT4, Mat4, Vec3, mat4_from_trs_deg, mat4_mul};

/// Local transform decomposed into translation, XYZ Euler angles (degrees), and scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalTransform {
    pub translation: Vec3,
    pub rotation_deg: Vec3,
    pub scale: Vec3,
}

impl Default for LocalTransform {
    fn default() -> Self {
        Self {
            translation: [0.0, 0.0, 0.0],
            rotation_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

impl LocalTransform {
    pub fn matrix(&self) -> Mat4 {
        mat4_from_trs_deg(self.translation, self.rotation_deg, self.scale)
    }

    pub fn from_component_value(v: &Value) -> Self {
        let mut out = Self::default();
        if let Some(t) = read_vec3(v.get("translation")) {
            out.translation = t;
        }
        if let Some(r) = read_vec3(v.get("rotation_deg").or_else(|| v.get("rotation"))) {
            out.rotation_deg = r;
        }
        if let Some(s) = read_vec3(v.get("scale")) {
            out.scale = s;
        }
        out
    }
}

fn read_vec3(val: Option<&Value>) -> Option<Vec3> {
    let arr = val?.array().ok()?;
    if arr.len() < 3 {
        return None;
    }
    let x = arr[0].float().ok()?;
    let y = arr[1].float().ok()?;
    let z = arr[2].float().ok()?;
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some([x, y, z])
    } else {
        None
    }
}

/// A live entity managed by [`StageWorld`].
#[derive(Clone, Debug, PartialEq)]
pub struct StageEntity {
    pub id: String,
    pub name: String,
    pub parent: Option<String>,
    pub local: LocalTransform,
    /// Optional raw matrix override (e.g., driven directly by `ganbate-physics` rigid body).
    pub matrix_override: Option<Mat4>,
    pub visible: bool,
    pub components: BTreeMap<String, Value>,
    pub world_matrix: Mat4,
    pub world_visible: bool,
}

impl StageEntity {
    pub fn world_position(&self) -> Vec3 {
        [
            self.world_matrix[12],
            self.world_matrix[13],
            self.world_matrix[14],
        ]
    }
}

/// Registry of authored `ganbate-scene` prefab JSON documents (`"ganbate": "prefab"`).
#[derive(Clone, Debug, Default)]
pub struct PrefabLibrary {
    prefabs: BTreeMap<String, Value>,
}

impl PrefabLibrary {
    pub fn register(&mut self, asset_id: impl Into<String>, doc: Value) -> Result<(), String> {
        if scene::kind(&doc) != Some(scene::Kind::Prefab) {
            return Err("prefab document must have \"ganbate\": \"prefab\"".into());
        }
        self.prefabs.insert(asset_id.into(), doc);
        Ok(())
    }

    pub fn get(&self, asset_id: &str) -> Option<&Value> {
        self.prefabs.get(asset_id)
    }

    pub fn len(&self) -> usize {
        self.prefabs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.prefabs.is_empty()
    }
}

/// Live hierarchical entity world with deterministic topological world-matrix propagation.
#[derive(Clone, Debug, Default)]
pub struct StageWorld {
    entities: BTreeMap<String, StageEntity>,
    /// Topological ordering (`parent` always appears before `child`).
    order: Vec<String>,
    dirty: bool,
}

impl StageWorld {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.entities.clear();
        self.order.clear();
        self.dirty = false;
    }

    pub fn len(&self) -> usize {
        self.entities.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    pub fn entity(&self, id: &str) -> Option<&StageEntity> {
        self.entities.get(id)
    }

    pub fn entities(&self) -> &BTreeMap<String, StageEntity> {
        &self.entities
    }

    pub fn ordered_ids(&self) -> &[String] {
        &self.order
    }

    /// Inserts or replaces a single entity.
    pub fn upsert_entity(
        &mut self,
        id: impl Into<String>,
        name: impl Into<String>,
        parent: Option<String>,
        local: LocalTransform,
        components: BTreeMap<String, Value>,
    ) {
        let id = id.into();
        let visible = components
            .get("visible")
            .and_then(|v| match v {
                Value::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(true);
        self.entities.insert(
            id.clone(),
            StageEntity {
                id,
                name: name.into(),
                parent,
                local,
                matrix_override: None,
                visible,
                components,
                world_matrix: IDENTITY_MAT4,
                world_visible: visible,
            },
        );
        self.dirty = true;
    }

    /// Loads a full canonical `ganbate-scene` document (`"ganbate": "scene"`), expanding any
    /// nested prefab instances via [`PrefabLibrary`].
    pub fn load_scene_document(
        &mut self,
        scene_doc: &Value,
        prefabs: &PrefabLibrary,
    ) -> Result<usize, String> {
        let resolved = scene::flatten(scene_doc, &|id| prefabs.get(id).cloned())?;
        self.clear();
        for item in resolved {
            self.insert_resolved(item);
        }
        self.recompute_world_matrices();
        Ok(self.entities.len())
    }

    /// Spawns a registered prefab at runtime under `parent`, applying optional root transform and
    /// per-entity component overrides (`overrides` maps prefab entity id -> component map).
    /// Returns the list of spawned live entity IDs (root first).
    pub fn spawn_prefab(
        &mut self,
        prefabs: &PrefabLibrary,
        prefab_asset_id: &str,
        instance_id: &str,
        parent: Option<String>,
        root_transform: Option<LocalTransform>,
        overrides: &BTreeMap<String, BTreeMap<String, Value>>,
    ) -> Result<Vec<String>, String> {
        let prefab_doc = prefabs
            .get(prefab_asset_id)
            .ok_or_else(|| format!("unknown prefab '{prefab_asset_id}'"))?;
        if self.entities.contains_key(instance_id) {
            return Err(format!("entity '{instance_id}' already exists on stage"));
        }

        let resolved = scene::flatten(prefab_doc, &|id| prefabs.get(id).cloned())?;
        if resolved.is_empty() {
            return Err(format!("prefab '{prefab_asset_id}' contains no entities"));
        }

        let root_src_id = resolved[0].id.clone();
        let mut id_map: BTreeMap<String, String> = BTreeMap::new();
        for item in &resolved {
            let live_id = if item.id == root_src_id {
                instance_id.to_string()
            } else {
                derived(instance_id, &item.id)
            };
            id_map.insert(item.id.clone(), live_id);
        }

        let mut spawned = Vec::with_capacity(resolved.len());
        for mut item in resolved {
            let src_id = item.id.clone();
            let live_id = id_map
                .get(&src_id)
                .cloned()
                .unwrap_or_else(|| derived(instance_id, &src_id));
            let is_root = src_id == root_src_id;

            if let Some(patch_map) = overrides.get(&src_id) {
                for (comp_name, comp_val) in patch_map {
                    match item.components.get_mut(comp_name) {
                        Some(existing) => scene::merge(existing, comp_val),
                        None => {
                            item.components.insert(comp_name.clone(), comp_val.clone());
                        }
                    }
                }
            }

            let mut local = item
                .components
                .get("transform")
                .map(LocalTransform::from_component_value)
                .unwrap_or_default();
            if is_root && let Some(rt) = root_transform {
                local = rt;
            }

            let live_parent = if is_root {
                parent.clone()
            } else {
                item.parent
                    .as_ref()
                    .and_then(|p| id_map.get(p).cloned())
                    .or_else(|| Some(instance_id.to_string()))
            };

            self.upsert_entity(
                live_id.clone(),
                item.name,
                live_parent,
                local,
                item.components,
            );
            spawned.push(live_id);
        }

        self.recompute_world_matrices();
        Ok(spawned)
    }

    /// Removes `root_id` and all of its descendants from the stage. Returns removed entity count.
    pub fn despawn_subtree(&mut self, root_id: &str) -> usize {
        if !self.entities.contains_key(root_id) {
            return 0;
        }
        let mut to_remove: BTreeSet<String> = BTreeSet::new();
        to_remove.insert(root_id.to_string());
        loop {
            let before = to_remove.len();
            for (id, ent) in &self.entities {
                if let Some(p) = &ent.parent
                    && to_remove.contains(p)
                {
                    to_remove.insert(id.clone());
                }
            }
            if to_remove.len() == before {
                break;
            }
        }
        for id in &to_remove {
            self.entities.remove(id);
        }
        self.dirty = true;
        self.recompute_world_matrices();
        to_remove.len()
    }

    pub fn set_local_transform(&mut self, id: &str, local: LocalTransform) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        ent.local = local;
        ent.matrix_override = None;
        self.dirty = true;
        true
    }

    pub fn set_world_matrix_override(&mut self, id: &str, world_mat: Option<Mat4>) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        ent.matrix_override = world_mat;
        self.dirty = true;
        true
    }

    pub fn set_visible(&mut self, id: &str, visible: bool) -> bool {
        let Some(ent) = self.entities.get_mut(id) else {
            return false;
        };
        ent.visible = visible;
        self.dirty = true;
        true
    }

    /// Propagates local transforms down the hierarchy in deterministic topological order.
    pub fn recompute_world_matrices(&mut self) {
        if !self.dirty && self.order.len() == self.entities.len() {
            return;
        }
        self.order = self.compute_topological_order();
        for id in &self.order {
            let (parent_mat, parent_vis) =
                match self.entities.get(id).and_then(|e| e.parent.as_ref()) {
                    Some(pid) => match self.entities.get(pid) {
                        Some(parent) => (parent.world_matrix, parent.world_visible),
                        None => (IDENTITY_MAT4, true),
                    },
                    None => (IDENTITY_MAT4, true),
                };
            if let Some(ent) = self.entities.get_mut(id) {
                ent.world_visible = parent_vis && ent.visible;
                ent.world_matrix = match ent.matrix_override {
                    Some(m) => m,
                    None => mat4_mul(&parent_mat, &ent.local.matrix()),
                };
            }
        }
        self.dirty = false;
    }

    fn insert_resolved(&mut self, item: Resolved) {
        let local = item
            .components
            .get("transform")
            .map(LocalTransform::from_component_value)
            .unwrap_or_default();
        self.upsert_entity(item.id, item.name, item.parent, local, item.components);
    }

    fn compute_topological_order(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.entities.len());
        let mut visited = BTreeSet::new();
        let mut visiting = BTreeSet::new();

        fn visit(
            id: &str,
            entities: &BTreeMap<String, StageEntity>,
            visited: &mut BTreeSet<String>,
            visiting: &mut BTreeSet<String>,
            out: &mut Vec<String>,
        ) {
            if visited.contains(id) || !visiting.insert(id.to_string()) {
                return;
            }
            if let Some(ent) = entities.get(id)
                && let Some(pid) = &ent.parent
                && entities.contains_key(pid)
            {
                visit(pid, entities, visited, visiting, out);
            }
            visiting.remove(id);
            visited.insert(id.to_string());
            out.push(id.to_string());
        }

        for id in self.entities.keys() {
            visit(id, &self.entities, &mut visited, &mut visiting, &mut out);
        }
        out
    }
}
