//! Unified `ganbate-runtime` (`StageRuntime`) exports for `ganbate_web.wasm`.
//!
//! Exposes pure-Rust prefab instantiation, entity hierarchy propagation, `ganbate-seq` timeline
//! playback, `ganbate-vfx` particle simulation, `ganbate-audio` spatial mixing, and 3D-to-2D
//! anchor projection through one deterministic clock matching native x86_64/arm64 bit-for-bit.

use std::cell::RefCell;
use std::collections::BTreeMap;

use ganbate_engine::json::{self, Value};
use ganbate_physics::character::CharacterSettings;
use ganbate_runtime::character::LocomotionConfig;
use ganbate_runtime::foliage::FoliageRule;
use ganbate_runtime::input::Action;
use ganbate_runtime::math::CameraFrame;
use ganbate_runtime::streaming::StreamingConfig;
use ganbate_runtime::terrain::{SculptBrush, TerrainField};
use ganbate_runtime::{DEFAULT_FIXED_DT, StageRuntime, snapshot};

thread_local! {
    static STAGE: RefCell<StageRuntime> = RefCell::new(StageRuntime::new(DEFAULT_FIXED_DT));
    static OUTCOME: RefCell<String> = const { RefCell::new(String::new()) };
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
            cell.borrow_mut().spawn_player(
                id,
                [x, y, z],
                CharacterSettings::default(),
                LocomotionConfig::default(),
            );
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
            let t = rt
                .terrain_mut()
                .ok_or_else(|| "no open-world terrain attached".to_string())?;
            t.sculpt_brush(brush, cx, cz, radius_m, strength);
            Ok::<f32, String>(t.height_at(cx, cz))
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
