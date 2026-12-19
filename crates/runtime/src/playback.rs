//! Live multi-track sequence playback (`ganbate-seq`) on the unified `StageRuntime` clock.

use std::collections::BTreeMap;

use ganbate_seq::{Sequence, SequenceFrame, TriggerSlice};

/// One currently playing sequence instance.
#[derive(Clone, Debug)]
pub struct ActivePlayback {
    pub sequence_id: String,
    /// Current raw playback time in milliseconds (`< 0.0` prior to first advance so `t = 0` cues fire once).
    pub prev_ms: f32,
    pub time_ms: f32,
    pub speed: f32,
    pub paused: bool,
    pub finished: bool,
}

/// Output of advancing all active sequences during a single runtime step.
#[derive(Clone, Debug, Default)]
pub struct PlaybackEvaluation {
    pub frames: Vec<(String, SequenceFrame)>,
    pub triggers: TriggerSlice,
}

/// Registry and deterministic player for `ganbate.sequence/1` assets.
#[derive(Clone, Debug, Default)]
pub struct SequencePlayer {
    library: BTreeMap<String, Sequence>,
    active: BTreeMap<String, ActivePlayback>,
}

impl SequencePlayer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, id: impl Into<String>, seq: Sequence) -> Result<(), String> {
        seq.validate()?;
        self.library.insert(id.into(), seq);
        Ok(())
    }

    pub fn get(&self, id: &str) -> Option<&Sequence> {
        self.library.get(id)
    }

    /// Starts (or restarts) a registered sequence by ID.
    pub fn play(&mut self, id: &str, speed: f32) -> Result<(), String> {
        if !self.library.contains_key(id) {
            return Err(format!("unknown sequence '{id}'"));
        }
        let speed = if speed.is_finite() && speed > 0.0 {
            speed
        } else {
            1.0
        };
        self.active.insert(
            id.to_string(),
            ActivePlayback {
                sequence_id: id.to_string(),
                prev_ms: -1.0,
                time_ms: 0.0,
                speed,
                paused: false,
                finished: false,
            },
        );
        Ok(())
    }

    /// Scrubs an active (or starts a paused) sequence directly to `time_ms` without re-firing past cues.
    pub fn scrub(&mut self, id: &str, time_ms: f32) -> Result<SequenceFrame, String> {
        let seq = self
            .library
            .get(id)
            .ok_or_else(|| format!("unknown sequence '{id}'"))?;
        let clamped = seq.normalize_time_ms(time_ms);
        self.active.insert(
            id.to_string(),
            ActivePlayback {
                sequence_id: id.to_string(),
                prev_ms: clamped,
                time_ms: clamped,
                speed: 1.0,
                paused: true,
                finished: !seq.looping && clamped >= seq.duration_ms as f32,
            },
        );
        Ok(seq.evaluate(clamped))
    }

    pub fn stop(&mut self, id: &str) -> bool {
        self.active.remove(id).is_some()
    }

    pub fn active(&self) -> &BTreeMap<String, ActivePlayback> {
        &self.active
    }

    /// Advances all active sequences by `dt_s` seconds and collects evaluated frames + discrete
    /// VFX/audio triggers fired across `(prev_ms, next_ms]`.
    pub fn advance(&mut self, dt_s: f32) -> PlaybackEvaluation {
        let mut out = PlaybackEvaluation::default();
        let dt_ms = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s * 1000.0
        } else {
            0.0
        };

        for (id, pb) in &mut self.active {
            let Some(seq) = self.library.get(id) else {
                continue;
            };
            if !pb.paused && !pb.finished && dt_ms > 0.0 {
                let next_ms = pb.time_ms + dt_ms * pb.speed;
                let triggers = seq.triggers_between(pb.prev_ms, next_ms);
                out.triggers.audio.extend(triggers.audio);
                out.triggers.vfx.extend(triggers.vfx);

                pb.prev_ms = next_ms;
                if !seq.looping && next_ms >= seq.duration_ms as f32 {
                    pb.time_ms = seq.duration_ms as f32;
                    pb.finished = true;
                } else {
                    pb.time_ms = next_ms;
                }
            }
            let frame = seq.evaluate(pb.time_ms);
            out.frames.push((id.clone(), frame));
        }

        out
    }
}
