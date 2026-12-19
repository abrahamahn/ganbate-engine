//! Named 3D-to-2D screen anchor projection.
//!
//! Replaces client-side TypeScript anchor/layout projection math (`ganbateGraphicsAnchors.ts`,
//! `ganbateScreenLayout.ts`): games author named anchor entities (or register anchor offsets on
//! stage entities) and thin web/native HUDs simply read projected normalized coordinates each tick.

use std::collections::BTreeMap;

use crate::math::{CameraFrame, Vec3, mat4_transform_point, project_world_to_screen};
use crate::stage::StageWorld;

/// Anchor definition attached to a live stage entity.
#[derive(Clone, Debug, PartialEq)]
pub struct AnchorSpec {
    pub id: String,
    pub entity_id: String,
    pub local_offset: Vec3,
}

/// Projected 2D screen anchor emitted on every runtime tick.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedAnchor {
    pub id: String,
    pub entity_id: String,
    pub world_pos: Vec3,
    pub x: f32,
    pub y: f32,
    pub depth: f32,
    pub visible: bool,
    pub on_screen: bool,
}

/// Deterministic anchor registry projected against the active [`CameraFrame`].
#[derive(Clone, Debug, Default)]
pub struct AnchorRegistry {
    anchors: BTreeMap<String, AnchorSpec>,
}

impl AnchorRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &mut self,
        id: impl Into<String>,
        entity_id: impl Into<String>,
        local_offset: Vec3,
    ) {
        let id = id.into();
        self.anchors.insert(
            id.clone(),
            AnchorSpec {
                id,
                entity_id: entity_id.into(),
                local_offset,
            },
        );
    }

    pub fn remove(&mut self, id: &str) -> bool {
        self.anchors.remove(id).is_some()
    }

    pub fn clear(&mut self) {
        self.anchors.clear();
    }

    pub fn len(&self) -> usize {
        self.anchors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.anchors.is_empty()
    }

    /// Projects all registered anchors plus any stage entity carrying an `"anchor"` component.
    pub fn project_all(&self, stage: &StageWorld, camera: &CameraFrame) -> Vec<ProjectedAnchor> {
        let mut combined: BTreeMap<String, AnchorSpec> = self.anchors.clone();

        for ent in stage.entities().values() {
            if let Some(comp) = ent.components.get("anchor") {
                let anchor_id = comp
                    .get("id")
                    .and_then(|v| v.string().ok())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| ent.id.clone());
                let offset = read_offset(comp.get("offset")).unwrap_or([0.0, 0.0, 0.0]);
                combined.entry(anchor_id.clone()).or_insert(AnchorSpec {
                    id: anchor_id,
                    entity_id: ent.id.clone(),
                    local_offset: offset,
                });
            }
        }

        let mut out = Vec::with_capacity(combined.len());
        for spec in combined.values() {
            let Some(ent) = stage.entity(&spec.entity_id) else {
                continue;
            };
            let world_pos = mat4_transform_point(&ent.world_matrix, spec.local_offset);
            let screen = project_world_to_screen(camera, world_pos);
            let visible = ent.world_visible && screen.on_screen;
            out.push(ProjectedAnchor {
                id: spec.id.clone(),
                entity_id: spec.entity_id.clone(),
                world_pos,
                x: screen.x,
                y: screen.y,
                depth: screen.depth,
                visible,
                on_screen: screen.on_screen,
            });
        }
        out
    }
}

fn read_offset(val: Option<&ganbate_core::json::Value>) -> Option<Vec3> {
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
