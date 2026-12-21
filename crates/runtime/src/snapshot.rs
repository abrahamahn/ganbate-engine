//! Canonical JSON serialization of [`StageTickReport`] using `ganbate-core::json` (zero serde
//! dependencies), shared across Studio hosts, CLI verification tools, and `ganbate-web` WASM.

use std::collections::BTreeMap;

use ganbate_core::json::{self, Value};

use crate::LandmarkStatus;
use crate::StageTickReport;
use crate::anchor::ProjectedAnchor;
use crate::animgraph::AnimGraphOutput;
use crate::character::CharacterSnapshot;
use crate::fx::{DispatchedAudioCue, DispatchedVfxBurst};
use crate::math::{CameraFrame, Mat4, Vec3};
use crate::stage::StageEntity;
use crate::streaming::StreamTelemetry;
use crate::world_props::TriggerEventKind;

fn num(v: f32) -> Value {
    let n = if v.is_finite() { f64::from(v) } else { 0.0 };
    // Normalize -0.0 to +0.0 for canonical JSON stability.
    Value::Number(if n == 0.0 { 0.0 } else { n })
}

fn vec3_val(v: Vec3) -> Value {
    Value::Array(vec![num(v[0]), num(v[1]), num(v[2])])
}

fn mat4_val(m: &Mat4) -> Value {
    Value::Array(m.iter().copied().map(num).collect())
}

fn obj(pairs: impl IntoIterator<Item = (&'static str, Value)>) -> Value {
    Value::Object(
        pairs
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<BTreeMap<_, _>>(),
    )
}

fn camera_val(cam: &CameraFrame) -> Value {
    obj([
        ("eye", vec3_val(cam.eye)),
        ("target", vec3_val(cam.target)),
        ("up", vec3_val(cam.up)),
        ("fov_y_deg", num(cam.fov_y_deg)),
        ("aspect", num(cam.aspect)),
    ])
}

fn anchor_val(a: &ProjectedAnchor) -> Value {
    obj([
        ("id", Value::String(a.id.clone())),
        ("entity_id", Value::String(a.entity_id.clone())),
        ("world_pos", vec3_val(a.world_pos)),
        ("x", num(a.x)),
        ("y", num(a.y)),
        ("depth", num(a.depth)),
        ("visible", Value::Bool(a.visible)),
        ("on_screen", Value::Bool(a.on_screen)),
    ])
}

fn audio_cue_val(c: &DispatchedAudioCue) -> Value {
    obj([
        ("bus", Value::String(c.bus.clone())),
        ("cue", Value::String(c.cue.clone())),
        ("gain_db", num(c.gain_db)),
        ("pitch_semitones", num(c.pitch_semitones)),
        (
            "voice_handle",
            c.voice_handle
                .map(|h| Value::Number(h as f64))
                .unwrap_or(Value::Null),
        ),
    ])
}

fn vfx_burst_val(b: &DispatchedVfxBurst) -> Value {
    obj([
        ("instance_id", Value::String(b.instance_id.clone())),
        ("effect", Value::String(b.effect.clone())),
        ("target", Value::String(b.target.clone())),
    ])
}

fn entity_val(ent: &StageEntity) -> Value {
    obj([
        ("id", Value::String(ent.id.clone())),
        ("name", Value::String(ent.name.clone())),
        (
            "parent",
            ent.parent
                .as_ref()
                .map(|p| Value::String(p.clone()))
                .unwrap_or(Value::Null),
        ),
        ("visible", Value::Bool(ent.world_visible)),
        ("world_pos", vec3_val(ent.world_position())),
        ("world_matrix", mat4_val(&ent.world_matrix)),
    ])
}

fn character_val(ch: &CharacterSnapshot, anim: Option<&AnimGraphOutput>) -> Value {
    let mut map = BTreeMap::new();
    map.insert("position".into(), vec3_val(ch.position));
    map.insert("feet".into(), vec3_val(ch.feet_position));
    map.insert("velocity".into(), vec3_val(ch.velocity));
    map.insert("facing_yaw_rad".into(), num(ch.facing_yaw_rad));
    map.insert("horizontal_speed".into(), num(ch.horizontal_speed));
    map.insert("grounded".into(), Value::Bool(ch.grounded));
    map.insert("sprinting".into(), Value::Bool(ch.sprinting));
    map.insert("crouching".into(), Value::Bool(ch.crouching));
    map.insert("stepped_up".into(), Value::Bool(ch.stepped_up));
    if let Some(a) = anim {
        map.insert("anim_state".into(), Value::String(a.state.as_str().into()));
        map.insert("gaze_yaw_deg".into(), num(a.gaze_yaw_deg));
        map.insert("gaze_pitch_deg".into(), num(a.gaze_pitch_deg));
        map.insert(
            "anim_clips".into(),
            Value::Array(
                a.clips
                    .iter()
                    .map(|c| {
                        obj([
                            ("clip", Value::String(c.clip.clone())),
                            ("weight", num(c.weight)),
                            ("time_s", num(c.time_s)),
                        ])
                    })
                    .collect(),
            ),
        );
    }
    Value::Object(map)
}

fn stream_val(st: &StreamTelemetry) -> Value {
    obj([
        (
            "center_cell",
            st.center_cell
                .map(|c| {
                    Value::Array(vec![
                        Value::Number(f64::from(c.cx)),
                        Value::Number(f64::from(c.cz)),
                    ])
                })
                .unwrap_or(Value::Null),
        ),
        (
            "active_full_cells",
            Value::Number(st.active_full_cells as f64),
        ),
        (
            "hlod_proxy_cells",
            Value::Number(st.hlod_proxy_cells as f64),
        ),
        (
            "loaded_this_tick",
            Value::Number(st.loaded_this_tick as f64),
        ),
        (
            "evicted_this_tick",
            Value::Number(st.evicted_this_tick as f64),
        ),
        ("resident_bytes", Value::Number(st.resident_bytes as f64)),
        (
            "peak_resident_bytes",
            Value::Number(st.peak_resident_bytes as f64),
        ),
        (
            "resident_foliage",
            Value::Number(st.resident_foliage as f64),
        ),
        ("origin_rebases", Value::Number(st.origin_rebases as f64)),
    ])
}

fn landmarks_val(lm: &LandmarkStatus) -> Value {
    obj([
        (
            "active_id",
            lm.active_id
                .as_ref()
                .map(|s| Value::String(s.clone()))
                .unwrap_or(Value::Null),
        ),
        (
            "active_label",
            lm.active_label
                .as_ref()
                .map(|s| Value::String(s.clone()))
                .unwrap_or(Value::Null),
        ),
        (
            "discovered",
            Value::Array(lm.discovered.iter().cloned().map(Value::String).collect()),
        ),
        ("total", Value::Number(lm.total as f64)),
        (
            "recent_events",
            Value::Array(
                lm.recent_events
                    .iter()
                    .map(|e| {
                        obj([
                            ("id", Value::String(e.id.clone())),
                            ("label", Value::String(e.label.clone())),
                            (
                                "kind",
                                Value::String(match e.kind {
                                    TriggerEventKind::Entered => "entered".into(),
                                    TriggerEventKind::Exited => "exited".into(),
                                }),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "nearest_undiscovered",
            lm.nearest_undiscovered
                .as_ref()
                .map(|c| {
                    obj([
                        ("id", Value::String(c.id.clone())),
                        ("label", Value::String(c.label.clone())),
                        ("distance_m", num(c.distance_m)),
                        ("bearing_deg", num(c.bearing_deg)),
                    ])
                })
                .unwrap_or(Value::Null),
        ),
    ])
}

/// Encodes a [`StageTickReport`] (plus optional entity list) into a canonical `ganbate-core` JSON
/// value.
pub fn report_to_json(report: &StageTickReport, entities: Option<&[&StageEntity]>) -> Value {
    let mut map = BTreeMap::new();
    map.insert("steps".into(), Value::Number(report.steps_run as f64));
    map.insert(
        "total_steps".into(),
        Value::Number(report.total_steps as f64),
    );
    map.insert("sim_time_s".into(), num(report.sim_time_s));
    map.insert(
        "state_hash".into(),
        Value::String(format!("{:016x}", report.state_hash)),
    );
    map.insert(
        "physics_hash".into(),
        report
            .physics_hash
            .map(|h| Value::String(format!("{h:016x}")))
            .unwrap_or(Value::Null),
    );
    map.insert("camera".into(), camera_val(&report.camera));
    map.insert(
        "anchors".into(),
        Value::Array(report.anchors.iter().map(anchor_val).collect()),
    );
    map.insert(
        "skeletal".into(),
        Value::Array(
            report
                .skeletal_layers
                .iter()
                .map(|s| {
                    obj([
                        ("target", Value::String(s.target.clone())),
                        ("clip", Value::String(s.clip.clone())),
                        ("clip_time_s", num(s.clip_time_s)),
                        ("weight", num(s.weight)),
                    ])
                })
                .collect(),
        ),
    );
    map.insert(
        "vfx".into(),
        obj([
            (
                "active_particles",
                Value::Number(report.vfx_stats.active_particles as f64),
            ),
            (
                "additive_particles",
                Value::Number(report.vfx_stats.additive_particles as f64),
            ),
            (
                "alpha_particles",
                Value::Number(report.vfx_stats.alpha_particles as f64),
            ),
            ("within_budget", Value::Bool(report.vfx_stats.within_budget)),
            (
                "fired_bursts",
                Value::Array(report.fired_vfx.iter().map(vfx_burst_val).collect()),
            ),
        ]),
    );
    map.insert(
        "audio".into(),
        obj([
            (
                "active_voices",
                Value::Number(report.active_audio_voices as f64),
            ),
            ("peak_db", num(report.audio_peak_db)),
            (
                "fired_cues",
                Value::Array(report.fired_audio.iter().map(audio_cue_val).collect()),
            ),
        ]),
    );
    if let Some(ch) = &report.character {
        map.insert(
            "character".into(),
            character_val(ch, report.anim_graph.as_ref()),
        );
    }
    if let Some(st) = &report.streaming {
        map.insert("streaming".into(), stream_val(st));
    }
    if let Some(lm) = &report.landmarks {
        map.insert("landmarks".into(), landmarks_val(lm));
    }
    if report.physics_impacts > 0 {
        map.insert(
            "physics_impacts".into(),
            Value::Number(report.physics_impacts as f64),
        );
    }
    if let Some(env) = &report.env {
        map.insert("env".into(), env.to_json_value());
    }
    if let Some(mode) = report.camera_mode {
        map.insert("camera_mode".into(), Value::String(mode.as_str().into()));
    }
    if let Some(list) = entities {
        map.insert(
            "entities".into(),
            Value::Array(list.iter().map(|e| entity_val(e)).collect()),
        );
    }
    Value::Object(map)
}

/// Encodes a [`StageTickReport`] directly into compact UTF-8 JSON for WASM/CLI transport.
pub fn report_to_compact_json(
    report: &StageTickReport,
    entities: Option<&[&StageEntity]>,
) -> Result<String, String> {
    json::to_compact(&report_to_json(report, entities))
}
