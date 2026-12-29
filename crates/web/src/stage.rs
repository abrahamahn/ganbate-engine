//! Unified `ganbate-runtime` (`StageRuntime`) exports for `ganbate_web.wasm`.
//!
//! Exposes pure-Rust prefab instantiation, entity hierarchy propagation, `ganbate-seq` timeline
//! playback, `ganbate-vfx` particle simulation, `ganbate-audio` spatial mixing, and 3D-to-2D
//! anchor projection through one deterministic clock matching native x86_64/arm64 bit-for-bit.

use std::cell::RefCell;
use std::collections::BTreeMap;

use ganbate_engine::json::{self, Value};
use ganbate_physics::character::CharacterSettings;
use ganbate_runtime::animgraph::SpringChain;
use ganbate_runtime::camera::{CameraFlightStop, CameraMode, interpolate_camera_path};
use ganbate_runtime::character::LocomotionConfig;
use ganbate_runtime::foliage::FoliageRule;
use ganbate_runtime::input::Action;
use ganbate_runtime::math::CameraFrame;
use ganbate_runtime::streaming::{CellTier, StreamingConfig};
use ganbate_runtime::terrain::{SculptBrush, TerrainField};
use ganbate_runtime::world_props::DynamicPropShape;
use ganbate_runtime::{DEFAULT_FIXED_DT, StageRuntime, StageTickReport, snapshot};

thread_local! {
    static STAGE: RefCell<StageRuntime> = RefCell::new(StageRuntime::new(DEFAULT_FIXED_DT));
    static LAST_REPORT: RefCell<Option<StageTickReport>> = const { RefCell::new(None) };
    static OUTCOME: RefCell<String> = const { RefCell::new(String::new()) };
    static PCM_OUT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static U32_OUT: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

/// # Safety
/// `ptr` must address `len` readable bytes (any pointer when `len == 0`).
unsafe fn bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        // SAFETY: caller guarantees `len` readable bytes at `ptr`.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

fn keep_json(result: Result<String, String>) -> u32 {
    let text = match result {
        Ok(compact) => compact,
        Err(err) => {
            let v = Value::Object(BTreeMap::from([("error".to_string(), Value::String(err))]));
            json::to_compact(&v).unwrap_or_default()
        }
    };
    OUTCOME.with(|cell| {
        *cell.borrow_mut() = text;
        cell.borrow().len() as u32
    })
}

fn keep_ok(value: Value) -> u32 {
    keep_json(json::to_compact(&value))
}

fn utf8_str<'a>(raw: &'a [u8], label: &str) -> Result<&'a str, String> {
    std::str::from_utf8(raw).map_err(|e| format!("{label}: invalid UTF-8 ({e})"))
}

#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_reset(fixed_dt: f32) -> u32 {
    STAGE.with(|cell| {
        *cell.borrow_mut() = StageRuntime::new(fixed_dt);
    });
    LAST_REPORT.with(|cell| *cell.borrow_mut() = None);
    keep_ok(Value::Object(BTreeMap::from([(
        "ok".to_string(),
        Value::Bool(true),
    )])))
}

/// # Safety
/// `id` and `doc` must address `id_len` and `doc_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_register_prefab(
    id: *const u8,
    id_len: usize,
    doc: *const u8,
    doc_len: usize,
) -> u32 {
    let (id_raw, doc_raw) = unsafe { (bytes(id, id_len), bytes(doc, doc_len)) };
    keep_json((|| {
        let id = utf8_str(id_raw, "prefab id")?;
        STAGE.with(|cell| cell.borrow_mut().register_prefab_json(id, doc_raw))?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".to_string(),
            Value::Bool(true),
        )])))
    })())
}

/// # Safety
/// `doc` must address `doc_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_load_scene(doc: *const u8, doc_len: usize) -> u32 {
    let doc_raw = unsafe { bytes(doc, doc_len) };
    keep_json((|| {
        let count = STAGE.with(|cell| cell.borrow_mut().load_scene_json(doc_raw))?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "entities".to_string(),
            Value::Number(count as f64),
        )])))
    })())
}

/// # Safety
/// `req` must address `req_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_spawn_prefab(req: *const u8, req_len: usize) -> u32 {
    let req_raw = unsafe { bytes(req, req_len) };
    keep_json((|| {
        let spawned = STAGE.with(|cell| cell.borrow_mut().spawn_prefab_json(req_raw))?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "spawned".to_string(),
            Value::Array(spawned.into_iter().map(Value::String).collect()),
        )])))
    })())
}

/// # Safety
/// `id` must address `id_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_despawn(id: *const u8, id_len: usize) -> u32 {
    let id_raw = unsafe { bytes(id, id_len) };
    keep_json((|| {
        let id = utf8_str(id_raw, "entity id")?;
        let removed = STAGE.with(|cell| cell.borrow_mut().despawn(id));
        json::to_compact(&Value::Object(BTreeMap::from([(
            "removed".to_string(),
            Value::Number(removed as f64),
        )])))
    })())
}

/// # Safety
/// `doc` must address `doc_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_register_vfx(doc: *const u8, doc_len: usize) -> u32 {
    let doc_raw = unsafe { bytes(doc, doc_len) };
    keep_json((|| {
        STAGE.with(|cell| cell.borrow_mut().register_vfx_json(doc_raw))?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".to_string(),
            Value::Bool(true),
        )])))
    })())
}

/// # Safety
/// `id` and `doc` must address `id_len` and `doc_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_register_sequence(
    id: *const u8,
    id_len: usize,
    doc: *const u8,
    doc_len: usize,
) -> u32 {
    let (id_raw, doc_raw) = unsafe { (bytes(id, id_len), bytes(doc, doc_len)) };
    keep_json((|| {
        let id = utf8_str(id_raw, "sequence id")?;
        STAGE.with(|cell| cell.borrow_mut().register_sequence_json(id, doc_raw))?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".to_string(),
            Value::Bool(true),
        )])))
    })())
}

/// # Safety
/// `id` must address `id_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_play_sequence(
    id: *const u8,
    id_len: usize,
    speed: f32,
) -> u32 {
    let id_raw = unsafe { bytes(id, id_len) };
    keep_json((|| {
        let id = utf8_str(id_raw, "sequence id")?;
        STAGE.with(|cell| cell.borrow_mut().play_sequence(id, speed))?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".to_string(),
            Value::Bool(true),
        )])))
    })())
}

/// # Safety
/// `id` must address `id_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_scrub_sequence(
    id: *const u8,
    id_len: usize,
    time_ms: f32,
    include_entities: u32,
) -> u32 {
    let id_raw = unsafe { bytes(id, id_len) };
    keep_json((|| {
        let id = utf8_str(id_raw, "sequence id")?;
        STAGE.with(|cell| {
            let mut rt = cell.borrow_mut();
            let report = rt.scrub_sequence(id, time_ms)?;
            LAST_REPORT.with(|r| *r.borrow_mut() = Some(report.clone()));
            if include_entities != 0 {
                let ents = rt.ordered_entities();
                snapshot::report_to_compact_json(&report, Some(&ents))
            } else {
                snapshot::report_to_compact_json(&report, None)
            }
        })
    })())
}

/// # Safety
/// `id` must address `id_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_stop_sequence(id: *const u8, id_len: usize) -> u32 {
    let id_raw = unsafe { bytes(id, id_len) };
    keep_json((|| {
        let id = utf8_str(id_raw, "sequence id")?;
        let stopped = STAGE.with(|cell| cell.borrow_mut().stop_sequence(id));
        json::to_compact(&Value::Object(BTreeMap::from([(
            "stopped".to_string(),
            Value::Bool(stopped),
        )])))
    })())
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn ganbate_stage_set_camera(
    eye_x: f32,
    eye_y: f32,
    eye_z: f32,
    target_x: f32,
    target_y: f32,
    target_z: f32,
    fov_y_deg: f32,
    aspect: f32,
) -> u32 {
    STAGE.with(|cell| {
        cell.borrow_mut().set_camera(CameraFrame {
            eye: [eye_x, eye_y, eye_z],
            target: [target_x, target_y, target_z],
            fov_y_deg,
            aspect,
            ..CameraFrame::default()
        });
    });
    keep_ok(Value::Object(BTreeMap::from([(
        "ok".to_string(),
        Value::Bool(true),
    )])))
}

/// # Safety
/// `id` and `entity_id` must address `id_len` and `entity_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_register_anchor(
    id: *const u8,
    id_len: usize,
    entity_id: *const u8,
    entity_len: usize,
    ox: f32,
    oy: f32,
    oz: f32,
) -> u32 {
    let (id_raw, ent_raw) = unsafe { (bytes(id, id_len), bytes(entity_id, entity_len)) };
    keep_json((|| {
        let id = utf8_str(id_raw, "anchor id")?;
        let ent = utf8_str(ent_raw, "entity id")?;
        STAGE.with(|cell| cell.borrow_mut().register_anchor(id, ent, [ox, oy, oz]));
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".to_string(),
            Value::Bool(true),
        )])))
    })())
}

#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_step_fixed(steps: u32, include_entities: u32) -> u32 {
    keep_json(STAGE.with(|cell| {
        let mut rt = cell.borrow_mut();
        let report = rt.step_fixed(steps);
        LAST_REPORT.with(|r| *r.borrow_mut() = Some(report.clone()));
        if include_entities != 0 {
            let ents = rt.ordered_entities();
            snapshot::report_to_compact_json(&report, Some(&ents))
        } else {
            snapshot::report_to_compact_json(&report, None)
        }
    }))
}

#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_advance(dt_s: f32, include_entities: u32) -> u32 {
    keep_json(STAGE.with(|cell| {
        let mut rt = cell.borrow_mut();
        let report = rt.advance(dt_s);
        LAST_REPORT.with(|r| *r.borrow_mut() = Some(report.clone()));
        if include_entities != 0 {
            let ents = rt.ordered_entities();
            snapshot::report_to_compact_json(&report, Some(&ents))
        } else {
            snapshot::report_to_compact_json(&report, None)
        }
    }))
}

/// Copies the compact JSON outcome of the last `ganbate_stage_*` call to `out`.
///
/// # Safety
/// `out` must address `cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_result(out: *mut u8, cap: usize) -> u32 {
    OUTCOME.with(|cell| unsafe { crate::give(cell.borrow().as_bytes(), out, cap) })
}

/// # Safety
/// `id` must address `id_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_spawn_player(
    id: *const u8,
    id_len: usize,
    x: f32,
    y: f32,
    z: f32,
) -> u32 {
    let id_raw = unsafe { bytes(id, id_len) };
    keep_json((|| {
        let id = utf8_str(id_raw, "player id")?;
        STAGE.with(|cell| {
            let mut rt = cell.borrow_mut();
            rt.spawn_player(
                id,
                [x, y, z],
                CharacterSettings::default(),
                LocomotionConfig::default(),
            );
            if rt.anim_graph_mut().springs.is_empty() {
                rt.anim_graph_mut().add_spring_chain(SpringChain::new(
                    "traveler_scarf",
                    [x, y + 1.4, z],
                    3,
                    0.18,
                    24.0,
                    0.12,
                ));
            }
        });
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".to_string(),
            Value::Bool(true),
        )])))
    })())
}

/// # Safety
/// `action` must address `action_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_set_action(
    action: *const u8,
    action_len: usize,
    pressed: u32,
) -> u32 {
    let raw = unsafe { bytes(action, action_len) };
    keep_json((|| {
        let name = utf8_str(raw, "action")?;
        let act = Action::parse(name).ok_or_else(|| format!("unknown action '{name}'"))?;
        STAGE.with(|cell| cell.borrow_mut().set_action(act, pressed != 0));
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".to_string(),
            Value::Bool(true),
        )])))
    })())
}

#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_set_analog_move(x: f32, z: f32) -> u32 {
    STAGE.with(|cell| cell.borrow_mut().set_analog_move(x, z));
    keep_ok(Value::Object(BTreeMap::from([(
        "ok".to_string(),
        Value::Bool(true),
    )])))
}

#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_add_look_delta(yaw_rad: f32, pitch_rad: f32) -> u32 {
    STAGE.with(|cell| cell.borrow_mut().add_look_delta(yaw_rad, pitch_rad));
    keep_ok(Value::Object(BTreeMap::from([(
        "ok".to_string(),
        Value::Bool(true),
    )])))
}

#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_init_open_world_island(
    columns: u32,
    rows: u32,
    cell_size_m: f32,
    seed: u32,
) -> u32 {
    keep_json((|| {
        let terrain = TerrainField::generate_coastal_island(
            columns.clamp(8, 257),
            rows.clamp(8, 257),
            cell_size_m.clamp(0.5, 64.0),
            u64::from(seed),
        )?;
        let rules = vec![
            FoliageRule::coastal_cherry_tree(),
            FoliageRule::meadow_grass_tuft(),
            FoliageRule::coastal_boulder(),
            FoliageRule::highland_lantern_stone(),
        ];
        let tel = STAGE.with(|cell| {
            cell.borrow_mut().attach_open_world_terrain(
                terrain,
                rules,
                StreamingConfig::default(),
                u64::from(seed),
            )
        })?;
        json::to_compact(&Value::Object(BTreeMap::from([
            (
                "active_full_cells".to_string(),
                Value::Number(tel.active_full_cells as f64),
            ),
            (
                "hlod_proxy_cells".to_string(),
                Value::Number(tel.hlod_proxy_cells as f64),
            ),
            (
                "resident_bytes".to_string(),
                Value::Number(tel.resident_bytes as f64),
            ),
            (
                "resident_foliage".to_string(),
                Value::Number(tel.resident_foliage as f64),
            ),
        ])))
    })())
}

#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_sculpt_terrain(
    brush_code: u32,
    cx: f32,
    cz: f32,
    radius_m: f32,
    strength: f32,
    target_y: f32,
) -> u32 {
    keep_json((|| {
        let brush = match brush_code {
            0 => SculptBrush::Raise,
            1 => SculptBrush::Lower,
            2 => SculptBrush::Smooth,
            _ => SculptBrush::Flatten { target_y },
        };
        let new_h = STAGE.with(|cell| {
            let mut rt = cell.borrow_mut();
            rt.sculpt_terrain(brush, cx, cz, radius_m, strength)
        })?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "height".to_string(),
            Value::Number(f64::from(new_h)),
        )])))
    })())
}

#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_terrain_height(x: f32, z: f32) -> f32 {
    STAGE.with(|cell| cell.borrow().terrain().map_or(0.0, |t| t.height_at(x, z)))
}

/// Synchronizes `STAGE` (streamed terrain cells, biome splatmap, water, foliage, player rig,
/// Verlet scarf, and VFX particle billboards) directly into the active GPU `Renderer`.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_sync_renderer(sync_camera: u32) -> u32 {
    keep_json((|| {
        let report = LAST_REPORT
            .with(|cell| cell.borrow().clone())
            .unwrap_or_else(|| STAGE.with(|cell| cell.borrow_mut().step_fixed(0)));
        let stats = STAGE.with(|cell| {
            let rt = cell.borrow();
            crate::runtime::sync_stage_to_renderer(&rt, &report, sync_camera != 0)
        })?;
        json::to_compact(&Value::Object(BTreeMap::from([
            (
                "gpu_cells".to_string(),
                Value::Number(stats.gpu_cells as f64),
            ),
            (
                "gpu_foliage_instances".to_string(),
                Value::Number(stats.gpu_foliage_instances as f64),
            ),
            (
                "gpu_entities".to_string(),
                Value::Number(stats.gpu_entities as f64),
            ),
            (
                "gpu_particles".to_string(),
                Value::Number(stats.gpu_particles as f64),
            ),
            (
                "terrain_revision".to_string(),
                Value::Number(stats.terrain_revision as f64),
            ),
            (
                "gpu_cooked_chunks".to_string(),
                Value::Number(stats.gpu_cooked_chunks as f64),
            ),
            (
                "gpu_npc_walkers".to_string(),
                Value::Number(stats.gpu_npc_walkers as f64),
            ),
        ])))
    })())
}

/// Releases all GPU props owned by the stage-to-renderer bridge without stopping the renderer.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_clear_renderer() -> u32 {
    keep_json((|| {
        crate::runtime::clear_stage_renderer()?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".to_string(),
            Value::Bool(true),
        )])))
    })())
}

/// Triggers a spatial or non-spatial audio cue directly in `ganbate-audio`'s `VoicePool`.
///
/// # Safety
/// `bus` and `cue` must address `bus_len` and `cue_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_trigger_audio(
    bus: *const u8,
    bus_len: usize,
    cue: *const u8,
    cue_len: usize,
    gain_db: f32,
    pitch_semitones: f32,
) -> u32 {
    let (bus_raw, cue_raw) = unsafe { (bytes(bus, bus_len), bytes(cue, cue_len)) };
    keep_json((|| {
        let bus = utf8_str(bus_raw, "audio bus")?;
        let cue = utf8_str(cue_raw, "audio cue")?;
        let dispatched = STAGE.with(|cell| {
            cell.borrow_mut()
                .trigger_audio(bus, cue, gain_db, pitch_semitones, None)
        });
        json::to_compact(&Value::Object(BTreeMap::from([
            ("bus".to_string(), Value::String(dispatched.bus)),
            ("cue".to_string(), Value::String(dispatched.cue)),
            (
                "active".to_string(),
                Value::Bool(dispatched.voice_handle.is_some()),
            ),
        ])))
    })())
}

/// Spawns a world-space VFX emitter instance from a previously registered `ganbate.vfx/1` asset.
///
/// # Safety
/// `inst` and `asset` must address `inst_len` and `asset_len` readable bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ganbate_stage_spawn_vfx(
    inst: *const u8,
    inst_len: usize,
    asset: *const u8,
    asset_len: usize,
    x: f32,
    y: f32,
    z: f32,
    scale: f32,
) -> u32 {
    let (inst_raw, asset_raw) = unsafe { (bytes(inst, inst_len), bytes(asset, asset_len)) };
    keep_json((|| {
        let inst = utf8_str(inst_raw, "vfx instance")?;
        let asset = utf8_str(asset_raw, "vfx asset")?;
        STAGE.with(|cell| {
            cell.borrow_mut()
                .spawn_vfx_at(inst, asset, [x, y, z], scale)
        })?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".to_string(),
            Value::Bool(true),
        )])))
    })())
}

/// Returns the active sample rate (Hz) of `ganbate-audio`'s stereo mixer.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_audio_sample_rate() -> u32 {
    STAGE.with(|cell| cell.borrow().audio_sample_rate())
}

/// Pulls up to `frames` stereo interleaved `f32` PCM frames (`frames * 2` floats) mixed by
/// `ganbate-audio` into `out_ptr`, returning the number of stereo frames written.
///
/// # Safety
/// `out_ptr` must address `frames * 2 * 4` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_audio_pull_pcm(out_ptr: *mut u8, frames: u32) -> u32 {
    if out_ptr.is_null() || frames == 0 {
        return 0;
    }
    let requested = (frames as usize).clamp(1, 4096);
    let pcm = STAGE.with(|cell| cell.borrow_mut().pull_audio_pcm_interleaved(requested));
    let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_ptr, pcm.len() * 4) };
    for (dst, sample) in out_bytes.chunks_exact_mut(4).zip(pcm.iter()) {
        dst.copy_from_slice(&sample.to_le_bytes());
    }
    (pcm.len() / 2) as u32
}

/// Upserts a single live `StageWorld` entity from JSON (`id`, `name`, `parent`, `transform`, `components`).
///
/// # Safety
/// `req` must address `req_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_upsert_entity(req: *const u8, req_len: usize) -> u32 {
    let raw = unsafe { bytes(req, req_len) };
    keep_json((|| {
        STAGE.with(|cell| cell.borrow_mut().upsert_entity_json(raw))?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".to_string(),
            Value::Bool(true),
        )])))
    })())
}

/// Casts a screen-space ray `(ndc_x, ndc_y)` (`[-1..1]`) from the active stage camera onto the
/// attached open-world heightfield terrain.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_raycast_terrain_screen(ndc_x: f32, ndc_y: f32) -> u32 {
    let hit = STAGE.with(|cell| cell.borrow().raycast_terrain_screen(ndc_x, ndc_y));
    let val = match hit {
        Some([x, y, z]) => Value::Array(vec![
            Value::Number(f64::from(x)),
            Value::Number(f64::from(y)),
            Value::Number(f64::from(z)),
        ]),
        None => Value::Null,
    };
    keep_ok(Value::Object(BTreeMap::from([("hit".to_string(), val)])))
}

/// Populates the open-world island with pure-data architectural landmarks (Shrine Gate, Stone
/// Lanterns, Harbor Pier, Highland Overlook) rendered automatically by `StageRendererBridge`.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_populate_island_landmarks() -> u32 {
    keep_json((|| {
        let count = STAGE.with(|cell| cell.borrow_mut().populate_island_landmarks())?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "entities".to_string(),
            Value::Number(count as f64),
        )])))
    })())
}

/// Spawns a live 160 Hz dynamic rigid-body prop (`shape_code`: `0` = sphere, `1` = box) into
/// `ganbate-physics` and binds it to a rendered `"primitive"` entity in `StageWorld`.
///
/// # Safety
/// `id` must address `id_len` readable bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ganbate_stage_spawn_dynamic_prop(
    id: *const u8,
    id_len: usize,
    shape_code: u32,
    x: f32,
    y: f32,
    z: f32,
    size: f32,
    r: f32,
    g: f32,
    b: f32,
) -> u32 {
    let id_raw = unsafe { bytes(id, id_len) };
    keep_json((|| {
        let id = utf8_str(id_raw, "prop id")?;
        let s = size.clamp(0.2, 3.0);
        let shape = if shape_code == 0 {
            DynamicPropShape::Sphere { radius: s }
        } else {
            DynamicPropShape::Box {
                half_extents: [s * 0.5, s * 0.5, s * 0.5],
            }
        };
        let mat = if shape_code == 0 { "matte" } else { "wood" };
        STAGE.with(|cell| {
            cell.borrow_mut()
                .spawn_dynamic_prop(id, shape, [x, y, z], [r, g, b, 1.0], mat)
        })?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".to_string(),
            Value::Bool(true),
        )])))
    })())
}

/// Registers a declarative procedural `SynthRecipe` JSON under `id` in `ganbate-audio`.
///
/// # Safety
/// `id` and `doc` must address `id_len` and `doc_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_register_synth_recipe(
    id: *const u8,
    id_len: usize,
    doc: *const u8,
    doc_len: usize,
) -> u32 {
    let (id_raw, doc_raw) = unsafe { (bytes(id, id_len), bytes(doc, doc_len)) };
    keep_json((|| {
        let id = utf8_str(id_raw, "synth cue id")?;
        let frames =
            STAGE.with(|cell| cell.borrow_mut().register_synth_recipe_json(id, doc_raw))?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "frames".to_string(),
            Value::Number(frames as f64),
        )])))
    })())
}

/// Synthesizes a declarative `SynthRecipe` JSON into `PCM_OUT` (interleaved stereo `f32`) and
/// returns the total stereo frame count (`0` on error; inspect `ganbate_stage_result` on error).
///
/// # Safety
/// `doc` must address `doc_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_synthesize_recipe(
    doc: *const u8,
    doc_len: usize,
    sample_rate: u32,
    pitch_rate: f32,
) -> u32 {
    let doc_raw = unsafe { bytes(doc, doc_len) };
    match ganbate_runtime::fx::synthesize_recipe_interleaved(doc_raw, sample_rate, pitch_rate) {
        Ok(pcm) => {
            let frames = (pcm.len() / 2) as u32;
            PCM_OUT.with(|cell| *cell.borrow_mut() = pcm);
            frames
        }
        Err(err) => {
            PCM_OUT.with(|cell| cell.borrow_mut().clear());
            let _ = keep_json(Err(err));
            0
        }
    }
}

/// Synthesizes a deterministic stereo room reverb impulse into `PCM_OUT` and returns stereo frames.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_synthesize_reverb_impulse(
    sample_rate: u32,
    seconds: f32,
    seed: u32,
) -> u32 {
    let pcm = ganbate_runtime::fx::synthesize_reverb_impulse_interleaved(
        sample_rate,
        seconds,
        u64::from(seed),
    );
    let frames = (pcm.len() / 2) as u32;
    PCM_OUT.with(|cell| *cell.borrow_mut() = pcm);
    frames
}

/// Copies up to `max_floats` `f32` samples from `PCM_OUT` into `out_ptr`, returning floats written.
///
/// # Safety
/// `out_ptr` must address `max_floats * 4` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_pcm_copy(out_ptr: *mut u8, max_floats: u32) -> u32 {
    if out_ptr.is_null() || max_floats == 0 {
        return 0;
    }
    PCM_OUT.with(|cell| {
        let pcm = cell.borrow();
        let n = pcm.len().min(max_floats as usize);
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_ptr, n * 4) };
        for (dst, sample) in out_bytes.chunks_exact_mut(4).zip(pcm.iter().take(n)) {
            dst.copy_from_slice(&sample.to_le_bytes());
        }
        n as u32
    })
}

/// Evaluates a packed ballistic particle batch (`20 f32` stride input -> `12 f32` stride output)
/// in pure Rust without JSON serialization. Returns the number of alive particles.
///
/// # Safety
/// `in_ptr` must address `in_floats * 4` readable bytes; `out_ptr` must address `out_cap * 4` writable bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ganbate_stage_eval_ballistic_burst(
    in_ptr: *const u8,
    in_floats: u32,
    age_s: f32,
    qx: f32,
    qy: f32,
    qz: f32,
    qw: f32,
    out_ptr: *mut u8,
    out_cap: u32,
) -> u32 {
    if in_ptr.is_null() || out_ptr.is_null() || in_floats == 0 || out_cap == 0 {
        return 0;
    }
    let raw = unsafe { bytes(in_ptr, in_floats as usize * 4) };
    let inputs: Vec<f32> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mut out = Vec::new();
    let alive = ganbate_runtime::choreography::eval_ballistic_burst_packed(
        &inputs,
        age_s,
        [qx, qy, qz, qw],
        &mut out,
    );
    let n = out.len().min(out_cap as usize);
    let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_ptr, n * 4) };
    for (dst, val) in out_bytes.chunks_exact_mut(4).zip(out.iter().take(n)) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
    alive
}

/// Evaluates a packed exponential-drag flutter/drift particle batch (`13 f32` stride input ->
/// `11 f32` stride output) in pure Rust. Returns the number of enabled particles.
///
/// # Safety
/// `in_ptr` must address `in_floats * 4` readable bytes; `out_ptr` must address `out_cap * 4` writable bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ganbate_stage_eval_flutter_drift(
    in_ptr: *const u8,
    in_floats: u32,
    time_s: f32,
    total_duration_s: f32,
    fade_duration_s: f32,
    ground_y: f32,
    drag: f32,
    out_ptr: *mut u8,
    out_cap: u32,
) -> u32 {
    if in_ptr.is_null() || out_ptr.is_null() || in_floats == 0 || out_cap == 0 {
        return 0;
    }
    let raw = unsafe { bytes(in_ptr, in_floats as usize * 4) };
    let inputs: Vec<f32> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mut out = Vec::new();
    let enabled = ganbate_runtime::choreography::eval_flutter_drift_packed(
        &inputs,
        time_s,
        total_duration_s,
        fade_duration_s,
        ground_y,
        drag,
        &mut out,
    );
    let n = out.len().min(out_cap as usize);
    let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_ptr, n * 4) };
    for (dst, val) in out_bytes.chunks_exact_mut(4).zip(out.iter().take(n)) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
    enabled
}

/// Copies up to `max_u32s` `u32` elements from `U32_OUT` into `out_ptr`, returning elements written.
///
/// # Safety
/// `out_ptr` must address `max_u32s * 4` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_u32_copy(out_ptr: *mut u8, max_u32s: u32) -> u32 {
    if out_ptr.is_null() || max_u32s == 0 {
        return 0;
    }
    U32_OUT.with(|cell| {
        let buf = cell.borrow();
        let n = buf.len().min(max_u32s as usize);
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_ptr, n * 4) };
        for (dst, val) in out_bytes.chunks_exact_mut(4).zip(buf.iter().take(n)) {
            dst.copy_from_slice(&val.to_le_bytes());
        }
        n as u32
    })
}

/// Decodes a GLB asset in pure Rust (`ganbate_engine::assets::model::load_glb`), extracts the first
/// node's first mesh primitive transformed into that node's frame (translation, rotation, scale),
/// writes packed `[positions, normals, uvs]` floats into `PCM_OUT` and triangle indices into
/// `U32_OUT`, and returns compact JSON metadata `{ vertex_count, has_normals, has_uvs, index_count }`.
///
/// # Safety
/// `ptr` must address `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_extract_glb_mesh(ptr: *const u8, len: usize) -> u32 {
    let raw = unsafe { bytes(ptr, len) };
    keep_json((|| {
        let model = ganbate_engine::assets::model::load_glb(raw)?;
        let node = model.nodes.iter().find(|n| n.mesh.is_some());
        let mesh_idx = node.and_then(|n| n.mesh).unwrap_or(0);
        let prim = model
            .meshes
            .get(mesh_idx)
            .and_then(|m| m.primitives.first())
            .ok_or_else(|| "glb: no mesh".to_string())?;
        let (t, r, s) = node.map_or(([0.0f32; 3], [0.0f32, 0.0, 0.0, 1.0], [1.0f32; 3]), |n| {
            (n.translation, n.rotation, n.scale)
        });
        let vertex_count = prim.positions.len();
        let has_normals = !prim.normals.is_empty();
        let has_uvs = !prim.uvs.is_empty();
        let mut floats = Vec::with_capacity(
            vertex_count * (3 + usize::from(has_normals) * 3 + usize::from(has_uvs) * 2),
        );
        for p in &prim.positions {
            let rot = ganbate_runtime::choreography::quat_rotate_vec(
                r,
                [p[0] * s[0], p[1] * s[1], p[2] * s[2]],
            );
            floats.extend_from_slice(&[rot[0] + t[0], rot[1] + t[1], rot[2] + t[2]]);
        }
        if has_normals {
            let inv = |v: f32| if v.abs() > 1e-6 { 1.0 / v } else { 1.0 };
            let is = [inv(s[0]), inv(s[1]), inv(s[2])];
            for n in &prim.normals {
                let rot = ganbate_runtime::choreography::quat_rotate_vec(
                    r,
                    [n[0] * is[0], n[1] * is[1], n[2] * is[2]],
                );
                let l = (rot[0] * rot[0] + rot[1] * rot[1] + rot[2] * rot[2]).sqrt();
                let k = if l > 1e-6 { 1.0 / l } else { 1.0 };
                floats.extend_from_slice(&[rot[0] * k, rot[1] * k, rot[2] * k]);
            }
        }
        if has_uvs {
            for uv in &prim.uvs {
                floats.extend_from_slice(uv);
            }
        }
        let index_count = prim.indices.len();
        PCM_OUT.with(|cell| *cell.borrow_mut() = floats);
        U32_OUT.with(|cell| *cell.borrow_mut() = prim.indices.clone());
        json::to_compact(&Value::Object(BTreeMap::from([
            ("vertex_count".into(), Value::Number(vertex_count as f64)),
            ("has_normals".into(), Value::Bool(has_normals)),
            ("has_uvs".into(), Value::Bool(has_uvs)),
            ("index_count".into(), Value::Number(index_count as f64)),
        ])))
    })())
}

/// Configures time-of-day (hours), solar cycle speed (hours/sec), weather preset, and petals density.
///
/// # Safety
/// `weather_ptr` must address `weather_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_set_environment(
    hours: f32,
    cycle_speed: f32,
    weather_ptr: *const u8,
    weather_len: usize,
    petals: f32,
) -> u32 {
    let raw = unsafe { bytes(weather_ptr, weather_len) };
    keep_json((|| {
        let weather = utf8_str(raw, "weather")?;
        STAGE.with(|cell| {
            cell.borrow_mut()
                .set_environment(hours, cycle_speed, weather, petals)
        })?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "ok".into(),
            Value::Bool(true),
        )])))
    })())
}

/// Exports sculpted terrain deltas, player pose, discovered landmarks, and atmosphere as compact JSON.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_export_world_state() -> u32 {
    keep_json(STAGE.with(|cell| cell.borrow().export_world_state_json()))
}

/// Restores sculpted terrain deltas, player pose, discovered landmarks, and atmosphere from JSON.
///
/// # Safety
/// `doc_ptr` must address `doc_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_import_world_state(
    doc_ptr: *const u8,
    doc_len: usize,
) -> u32 {
    let raw = unsafe { bytes(doc_ptr, doc_len) };
    keep_json((|| {
        let deltas = STAGE.with(|cell| cell.borrow_mut().import_world_state_json(raw))?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "applied_deltas".into(),
            Value::Number(deltas as f64),
        )])))
    })())
}

/// Switches the active open-world camera mode (`"third_person"`, `"first_person"`, `"aerial_overlook"`).
///
/// # Safety
/// `mode_ptr` must address `mode_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_set_camera_mode(
    mode_ptr: *const u8,
    mode_len: usize,
) -> u32 {
    let raw = unsafe { bytes(mode_ptr, mode_len) };
    keep_json((|| {
        let name = utf8_str(raw, "camera mode")?;
        let mode =
            CameraMode::parse(name).ok_or_else(|| format!("unknown camera mode '{name}'"))?;
        STAGE.with(|cell| cell.borrow_mut().set_camera_mode(mode));
        json::to_compact(&Value::Object(BTreeMap::from([(
            "camera_mode".into(),
            Value::String(mode.as_str().into()),
        )])))
    })())
}

/// Fast-travels the playable character to a registered landmark trigger (`id` or `"next"`).
///
/// # Safety
/// `id_ptr` must address `id_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_warp_to_landmark(id_ptr: *const u8, id_len: usize) -> u32 {
    let raw = unsafe { bytes(id_ptr, id_len) };
    keep_json((|| {
        let id = utf8_str(raw, "landmark id")?;
        let feet = STAGE.with(|cell| cell.borrow_mut().warp_to_landmark(id))?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "feet".into(),
            Value::Array(
                feet.into_iter()
                    .map(|v| Value::Number(f64::from(v)))
                    .collect(),
            ),
        )])))
    })())
}

/// Computes an A* terrain path from the player to a landmark (`id` or `"next"`) and places
/// luminous guide beacons along the smoothed route in `StageWorld`.
///
/// # Safety
/// `id_ptr` must address `id_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_guide_to_landmark(id_ptr: *const u8, id_len: usize) -> u32 {
    let raw = unsafe { bytes(id_ptr, id_len) };
    keep_json((|| {
        let id = utf8_str(raw, "landmark id")?;
        let path = STAGE.with(|cell| cell.borrow_mut().guide_to_landmark(id))?;
        let waypoints = Value::Array(
            path.waypoints
                .iter()
                .map(|p| {
                    Value::Array(vec![
                        Value::Number(f64::from(p[0])),
                        Value::Number(f64::from(p[1])),
                        Value::Number(f64::from(p[2])),
                    ])
                })
                .collect(),
        );
        json::to_compact(&Value::Object(BTreeMap::from([
            ("waypoints".into(), waypoints),
            (
                "total_length_m".into(),
                Value::Number(f64::from(path.total_length_m)),
            ),
            (
                "nodes_expanded".into(),
                Value::Number(path.nodes_expanded as f64),
            ),
        ])))
    })())
}

/// Launches a smooth multi-stop cinematic aerial camera tour over all registered island landmarks.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_start_camera_tour(duration_s: f32) -> u32 {
    keep_json((|| {
        let stops = STAGE.with(|cell| cell.borrow_mut().start_landmark_camera_tour(duration_s))?;
        json::to_compact(&Value::Object(BTreeMap::from([
            ("stops".into(), Value::Number(stops as f64)),
            ("active".into(), Value::Bool(true)),
        ])))
    })())
}

/// Cancels any active cinematic camera flight immediately.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_cancel_camera_flight() -> u32 {
    STAGE.with(|cell| cell.borrow_mut().cancel_camera_flight());
    keep_ok(Value::Object(BTreeMap::from([(
        "ok".into(),
        Value::Bool(true),
    )])))
}

/// Evaluates a pure-Rust C1-smooth Catmull-Rom camera rail over JSON keyframe stops
/// (`[{"eye":[x,y,z],"target":[x,y,z],"fov_y_deg":46}, ...]`) at normalized `progress` in `[0,1]`.
///
/// # Safety
/// `stops_ptr` must address `stops_len` readable UTF-8 JSON bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_eval_camera_path(
    stops_ptr: *const u8,
    stops_len: usize,
    progress: f32,
    aspect: f32,
) -> u32 {
    let raw = unsafe { bytes(stops_ptr, stops_len) };
    keep_json((|| {
        let parsed = json::parse(raw)?;
        let arr = parsed.array()?;
        let mut stops = Vec::with_capacity(arr.len());
        for item in arr {
            let eye_arr = item.get("eye").ok_or("missing eye")?.array()?;
            let tgt_arr = item.get("target").ok_or("missing target")?.array()?;
            if eye_arr.len() != 3 || tgt_arr.len() != 3 {
                return Err("camera stop eye and target must be 3-element arrays".into());
            }
            let fov = item
                .get("fov_y_deg")
                .and_then(|v| v.float().ok())
                .unwrap_or(46.0);
            stops.push(CameraFlightStop {
                eye: [
                    eye_arr[0].float()?,
                    eye_arr[1].float()?,
                    eye_arr[2].float()?,
                ],
                target: [
                    tgt_arr[0].float()?,
                    tgt_arr[1].float()?,
                    tgt_arr[2].float()?,
                ],
                fov_y_deg: fov,
            });
        }
        let cam = interpolate_camera_path(&stops, progress, aspect)
            .ok_or("camera path requires at least one stop")?;
        json::to_compact(&Value::Object(BTreeMap::from([
            (
                "eye".into(),
                Value::Array(
                    cam.eye
                        .into_iter()
                        .map(|v| Value::Number(f64::from(v)))
                        .collect(),
                ),
            ),
            (
                "target".into(),
                Value::Array(
                    cam.target
                        .into_iter()
                        .map(|v| Value::Number(f64::from(v)))
                        .collect(),
                ),
            ),
            ("fov_y_deg".into(), Value::Number(f64::from(cam.fov_y_deg))),
        ])))
    })())
}

/// Parses and attaches a cooked multi-cell `.gbew` chunk manifest (`ganbate.world-manifest/1`),
/// returning the initial priority-ordered residency diff JSON.
///
/// # Safety
/// `doc_ptr` must address `doc_len` readable UTF-8 JSON bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_attach_chunk_manifest(
    doc_ptr: *const u8,
    doc_len: usize,
    max_resident_bytes: u32,
) -> u32 {
    let raw = unsafe { bytes(doc_ptr, doc_len) };
    keep_json((|| {
        let diff = STAGE.with(|cell| {
            cell.borrow_mut()
                .attach_chunk_manifest_json(raw, max_resident_bytes as usize)
        })?;
        json::to_compact(&diff.to_json())
    })())
}

/// Reconciles the attached [`StreamingChunkLoader`] around the current player/camera focus,
/// returning priority-ordered load/unload residency diff JSON.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_reconcile_chunks() -> u32 {
    keep_json((|| {
        let diff = STAGE
            .with(|cell| cell.borrow_mut().reconcile_chunk_loader())
            .ok_or("no chunk manifest attached")?;
        json::to_compact(&diff.to_json())
    })())
}

/// Marks a cooked `.gbew` chunk as resident (`tier_code`: `0` = `ActiveFull`, `1` = `HlodProxy`).
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_mark_chunk_loaded(
    cx: i32,
    cz: i32,
    tier_code: u32,
    byte_len: u32,
    payload_hash_lo: u32,
    payload_hash_hi: u32,
) -> u32 {
    let tier = if tier_code == 0 {
        CellTier::ActiveFull
    } else {
        CellTier::HlodProxy
    };
    let hash = (u64::from(payload_hash_hi) << 32) | u64::from(payload_hash_lo);
    let (ok, count, bytes_total) = STAGE.with(|cell| {
        let mut rt = cell.borrow_mut();
        let ok = rt.mark_chunk_loaded(cx, cz, tier, byte_len as usize, hash);
        let (c, b) = rt
            .chunk_loader()
            .map_or((0, 0), |l| (l.resident_chunks().len(), l.resident_bytes()));
        (ok, c, b)
    });
    keep_ok(Value::Object(BTreeMap::from([
        ("ok".into(), Value::Bool(ok)),
        ("resident_count".into(), Value::Number(count as f64)),
        ("resident_bytes".into(), Value::Number(bytes_total as f64)),
    ])))
}

/// Decodes a fetched binary `.gbew` chunk payload, verifies its 64-bit FNV-1a integrity hash,
/// uploads its meshes to the GPU renderer bridge (when active), and marks the chunk resident.
///
/// # Safety
/// `ptr` must address `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ganbate_stage_upload_chunk_gbew(
    cx: i32,
    cz: i32,
    tier_code: u32,
    ptr: *const u8,
    len: usize,
    payload_hash_lo: u32,
    payload_hash_hi: u32,
) -> u32 {
    let raw = unsafe { bytes(ptr, len) };
    let tier = if tier_code == 0 {
        CellTier::ActiveFull
    } else {
        CellTier::HlodProxy
    };
    let expected_hash = (u64::from(payload_hash_hi) << 32) | u64::from(payload_hash_lo);
    keep_json((|| {
        let (gpu_cooked_chunks, uploaded_meshes) =
            crate::runtime::upload_stage_chunk_gbew(cx, cz, tier, raw, expected_hash)?;
        let actual_hash = ganbate_engine::digest::fnv1a64(raw);
        let (ok, count, bytes_total) = STAGE.with(|cell| {
            let mut rt = cell.borrow_mut();
            let ok = rt.mark_chunk_loaded(cx, cz, tier, raw.len(), actual_hash);
            let (c, b) = rt
                .chunk_loader()
                .map_or((0, 0), |l| (l.resident_chunks().len(), l.resident_bytes()));
            (ok, c, b)
        });
        json::to_compact(&Value::Object(BTreeMap::from([
            ("ok".into(), Value::Bool(ok)),
            ("resident_count".into(), Value::Number(count as f64)),
            ("resident_bytes".into(), Value::Number(bytes_total as f64)),
            (
                "gpu_cooked_chunks".into(),
                Value::Number(gpu_cooked_chunks as f64),
            ),
            (
                "uploaded_meshes".into(),
                Value::Number(uploaded_meshes as f64),
            ),
        ])))
    })())
}

/// Populates autonomous terrain-following GPU-skinned NPC patrol walkers on the open-world island.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_populate_island_npcs() -> u32 {
    keep_json((|| {
        let walkers = STAGE.with(|cell| cell.borrow_mut().populate_island_npcs())?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "walkers".into(),
            Value::Number(walkers as f64),
        )])))
    })())
}

/// Attaches a loaded skinned glTF/GLB model (`modelId`) to the open-world playable character rig.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_attach_player_model(
    model_id: u32,
    scale: f32,
    yaw_offset_deg: f32,
) -> u32 {
    keep_json((|| {
        let inst = crate::runtime::attach_stage_player_model(model_id, scale, yaw_offset_deg)?;
        json::to_compact(&Value::Object(BTreeMap::from([
            ("instance".into(), Value::Number(f64::from(inst))),
            ("attached".into(), Value::Bool(true)),
        ])))
    })())
}

/// Attaches the engine's built-in 16-joint GPU-skinned explorer avatar with 5 locomotion clips.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_attach_builtin_avatar() -> u32 {
    keep_json((|| {
        let inst = crate::runtime::attach_stage_builtin_avatar()?;
        json::to_compact(&Value::Object(BTreeMap::from([
            ("instance".into(), Value::Number(f64::from(inst))),
            ("attached".into(), Value::Bool(true)),
        ])))
    })())
}

/// Detaches any bound skinned glTF/GLB player avatar from the open-world stage bridge.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_detach_player_model() -> u32 {
    keep_json((|| {
        crate::runtime::detach_stage_player_model()?;
        json::to_compact(&Value::Object(BTreeMap::from([(
            "detached".into(),
            Value::Bool(true),
        )])))
    })())
}

/// Runs the canonical open-world determinism parity scenario identically to native
/// `ganbate-player --verify-parity` and returns compact JSON containing the exact 64-bit `state_hash`.
#[unsafe(no_mangle)]
pub extern "C" fn ganbate_stage_run_parity_scenario() -> u32 {
    keep_json((|| {
        let summary = ganbate_runtime::parity::run_canonical_open_world_parity_scenario()?;
        summary.to_json_compact()
    })())
}
