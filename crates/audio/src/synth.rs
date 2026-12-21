//! Deterministic zero-dependency procedural audio recipe synthesizer.
//!
//! Renders declarative multi-voice recipes (single-oscillator tones, detuned oscillator pairs,
//! and biquad-swept/soft-clipped noise transients) and stereo room impulse responses directly
//! into sample-accurate `AudioBuffer` PCM on both native targets and WebAssembly.

use std::f64::consts::TAU;

use ganbate_core::json::{self, Value};

use crate::codec::AudioBuffer;
use crate::dsp::BiquadCoeffs;
use crate::mixer::AudioRng;

/// Maximum duration of a synthesized procedural recipe (seconds).
pub const MAX_SYNTH_DURATION_S: f32 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthWave {
    Sine,
    Triangle,
    Sawtooth,
    Square,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthFilter {
    Lowpass,
    Bandpass,
    Highpass,
}

/// One voice inside a procedural [`SynthRecipe`].
#[derive(Clone, Debug, PartialEq)]
pub enum SynthVoice {
    Tone {
        wave: SynthWave,
        from_hz: f32,
        to_hz: Option<f32>,
        at_s: f32,
        duration_s: f32,
        peak: f32,
        attack_s: f32,
        cutoff_hz: Option<f32>,
        cutoff_end_hz: Option<f32>,
    },
    Pair {
        wave: SynthWave,
        from_hz: f32,
        to_hz: Option<f32>,
        at_s: f32,
        duration_s: f32,
        peak: f32,
        spread_cents: f32,
        attack_s: f32,
        cutoff_hz: Option<f32>,
        cutoff_end_hz: Option<f32>,
    },
    Noise {
        at_s: f32,
        duration_s: f32,
        peak: f32,
        attack_s: f32,
        filter: SynthFilter,
        cutoff_hz: f32,
        cutoff_end_hz: Option<f32>,
        q: f32,
        drive: Option<f32>,
    },
}

/// Declarative procedural sound recipe parsed from JSON or constructed directly in Rust.
#[derive(Clone, Debug, PartialEq)]
pub struct SynthRecipe {
    pub seed: u64,
    pub voices: Vec<SynthVoice>,
}

impl SynthRecipe {
    /// Parses a compact JSON recipe:
    /// `{"seed": 123, "voices": [{"kind":"tone"|"pair"|"noise", ...}]}`.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = json::parse(bytes)?;
        let seed = root
            .get("seed")
            .and_then(|v| match v {
                Value::Number(n) if n.is_finite() && *n >= 0.0 => Some(*n as u64),
                _ => None,
            })
            .unwrap_or_else(|| ganbate_core::digest::fnv1a64(bytes));
        let arr = root
            .get("voices")
            .ok_or_else(|| "synth recipe requires 'voices' array".to_string())?
            .array()?;
        let mut voices = Vec::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            voices.push(parse_voice(item).map_err(|e| format!("voice[{idx}]: {e}"))?);
        }
        Ok(Self { seed, voices })
    }
}

fn parse_wave(raw: &str) -> Result<SynthWave, String> {
    match raw {
        "sine" => Ok(SynthWave::Sine),
        "triangle" => Ok(SynthWave::Triangle),
        "sawtooth" => Ok(SynthWave::Sawtooth),
        "square" => Ok(SynthWave::Square),
        other => Err(format!("unknown wave '{other}'")),
    }
}

fn parse_filter(raw: &str) -> Result<SynthFilter, String> {
    match raw {
        "lowpass" => Ok(SynthFilter::Lowpass),
        "bandpass" => Ok(SynthFilter::Bandpass),
        "highpass" => Ok(SynthFilter::Highpass),
        other => Err(format!("unknown filter '{other}'")),
    }
}

fn opt_f32(v: &Value, key: &str) -> Option<f32> {
    match v.get(key) {
        Some(Value::Number(n)) if n.is_finite() => Some(*n as f32),
        _ => None,
    }
}

fn parse_voice(v: &Value) -> Result<SynthVoice, String> {
    let kind = v
        .get("kind")
        .ok_or_else(|| "missing 'kind'".to_string())?
        .string()?;
    let at_s = opt_f32(v, "at")
        .unwrap_or(0.0)
        .clamp(0.0, MAX_SYNTH_DURATION_S);
    let duration_s = opt_f32(v, "duration")
        .unwrap_or(0.1)
        .clamp(0.002, MAX_SYNTH_DURATION_S);
    let peak = opt_f32(v, "peak").unwrap_or(0.25).clamp(0.0, 2.0);
    match kind {
        "tone" => {
            let wave = parse_wave(
                v.get("type")
                    .and_then(|val| val.string().ok())
                    .unwrap_or("sine"),
            )?;
            let from_hz = opt_f32(v, "from").unwrap_or(440.0).clamp(15.0, 20_000.0);
            let to_hz = opt_f32(v, "to").map(|n| n.clamp(15.0, 20_000.0));
            let attack_s = opt_f32(v, "attack")
                .unwrap_or(0.008)
                .clamp(0.0005, duration_s);
            let cutoff_hz = opt_f32(v, "cutoff").map(|n| n.clamp(20.0, 20_000.0));
            let cutoff_end_hz = opt_f32(v, "cutoffEnd").map(|n| n.clamp(20.0, 20_000.0));
            Ok(SynthVoice::Tone {
                wave,
                from_hz,
                to_hz,
                at_s,
                duration_s,
                peak,
                attack_s,
                cutoff_hz,
                cutoff_end_hz,
            })
        }
        "pair" => {
            let wave = parse_wave(
                v.get("type")
                    .and_then(|val| val.string().ok())
                    .unwrap_or("sine"),
            )?;
            let from_hz = opt_f32(v, "from").unwrap_or(440.0).clamp(15.0, 20_000.0);
            let to_hz = opt_f32(v, "to").map(|n| n.clamp(15.0, 20_000.0));
            let spread_cents = opt_f32(v, "spread").unwrap_or(7.0).clamp(0.0, 120.0);
            let attack_s = opt_f32(v, "attack")
                .unwrap_or(0.008)
                .clamp(0.0005, duration_s);
            let cutoff_hz = opt_f32(v, "cutoff").map(|n| n.clamp(20.0, 20_000.0));
            let cutoff_end_hz = opt_f32(v, "cutoffEnd").map(|n| n.clamp(20.0, 20_000.0));
            Ok(SynthVoice::Pair {
                wave,
                from_hz,
                to_hz,
                at_s,
                duration_s,
                peak,
                spread_cents,
                attack_s,
                cutoff_hz,
                cutoff_end_hz,
            })
        }
        "noise" => {
            let filter = parse_filter(
                v.get("filterType")
                    .and_then(|val| val.string().ok())
                    .unwrap_or("lowpass"),
            )?;
            let attack_s = opt_f32(v, "attack")
                .unwrap_or(0.002)
                .clamp(0.0004, duration_s);
            let cutoff_hz = opt_f32(v, "cutoff").unwrap_or(1800.0).clamp(20.0, 20_000.0);
            let cutoff_end_hz = opt_f32(v, "cutoffEnd").map(|n| n.clamp(20.0, 20_000.0));
            let q = opt_f32(v, "q").unwrap_or(0.707).clamp(0.1, 24.0);
            let drive = opt_f32(v, "drive").map(|n| n.clamp(0.1, 20.0));
            Ok(SynthVoice::Noise {
                at_s,
                duration_s,
                peak,
                attack_s,
                filter,
                cutoff_hz,
                cutoff_end_hz,
                q,
                drive,
            })
        }
        other => Err(format!("unknown voice kind '{other}'")),
    }
}

#[inline]
fn eval_wave(wave: SynthWave, phase: f64) -> f64 {
    let frac = phase.rem_euclid(1.0);
    match wave {
        SynthWave::Sine => (frac * TAU).sin(),
        SynthWave::Triangle => 4.0 * (frac - 0.5).abs() - 1.0,
        SynthWave::Sawtooth => 2.0 * frac - 1.0,
        SynthWave::Square => {
            if frac < 0.5 {
                1.0
            } else {
                -1.0
            }
        }
    }
}

#[inline]
fn exp_ramp(start: f64, end: f64, t01: f64) -> f64 {
    let s = start.max(1e-5);
    let e = end.max(1e-5);
    s * (e / s).powf(t01.clamp(0.0, 1.0))
}

#[inline]
fn envelope_gain(t_s: f64, attack_s: f64, duration_s: f64, peak: f64) -> f64 {
    if t_s < 0.0 || t_s >= duration_s {
        return 0.0;
    }
    if t_s < attack_s && attack_s > 0.0 {
        peak * (t_s / attack_s)
    } else {
        let decay_span = (duration_s - attack_s).max(1e-4);
        let u = ((t_s - attack_s) / decay_span).clamp(0.0, 1.0);
        exp_ramp(peak.max(1e-5), 0.0001, u)
    }
}

fn filter_coeffs(filter: SynthFilter, sr: f64, freq_hz: f64, q: f64) -> BiquadCoeffs {
    match filter {
        SynthFilter::Lowpass => BiquadCoeffs::lowpass(sr, freq_hz, q),
        SynthFilter::Bandpass => BiquadCoeffs::bandpass(sr, freq_hz, q),
        SynthFilter::Highpass => BiquadCoeffs::highpass(sr, freq_hz, q),
    }
}

struct BiquadState {
    z1: f64,
    z2: f64,
}

impl BiquadState {
    fn new() -> Self {
        Self { z1: 0.0, z2: 0.0 }
    }

    #[inline]
    fn tick(&mut self, c: &BiquadCoeffs, x: f64) -> f64 {
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        y
    }
}

/// Synthesizes a [`SynthRecipe`] into a deterministic stereo [`AudioBuffer`] at `sample_rate`.
pub fn synthesize_recipe(recipe: &SynthRecipe, sample_rate: u32, pitch_rate: f32) -> AudioBuffer {
    let sr = sample_rate.clamp(8_000, 96_000);
    let sr_f = sr as f64;
    let pitch = if pitch_rate.is_finite() {
        f64::from(pitch_rate.clamp(0.25, 4.0))
    } else {
        1.0
    };

    let mut total_s = 0.02_f32;
    for voice in &recipe.voices {
        let end = match voice {
            SynthVoice::Tone {
                at_s, duration_s, ..
            }
            | SynthVoice::Pair {
                at_s, duration_s, ..
            }
            | SynthVoice::Noise {
                at_s, duration_s, ..
            } => at_s + duration_s + 0.02,
        };
        if end > total_s {
            total_s = end;
        }
    }
    let total_frames = ((total_s.min(MAX_SYNTH_DURATION_S + 0.1) as f64) * sr_f).ceil() as usize;
    let mut frames = vec![[0.0_f32, 0.0_f32]; total_frames.max(16)];
    let mut rng = AudioRng::seeded(recipe.seed ^ 0x517c_c1b7_2722_0a95);

    for voice in &recipe.voices {
        match *voice {
            SynthVoice::Tone {
                wave,
                from_hz,
                to_hz,
                at_s,
                duration_s,
                peak,
                attack_s,
                cutoff_hz,
                cutoff_end_hz,
            } => {
                let start_idx = ((at_s as f64) * sr_f).round() as usize;
                let len = (((duration_s as f64) * sr_f).round() as usize).max(1);
                let dur = f64::from(duration_s);
                let atk = f64::from(attack_s);
                let pk = f64::from(peak);
                let f0 = f64::from(from_hz) * pitch;
                let f1 = f64::from(to_hz.unwrap_or(from_hz)) * pitch;
                let mut phase = 0.0_f64;
                let mut flt = BiquadState::new();
                let mut coeffs =
                    cutoff_hz.map(|c| BiquadCoeffs::lowpass(sr_f, f64::from(c), 0.707));
                for i in 0..len {
                    let dst = start_idx + i;
                    if dst >= frames.len() {
                        break;
                    }
                    let t_s = (i as f64) / sr_f;
                    let u = (t_s / dur).clamp(0.0, 1.0);
                    let freq = if to_hz.is_some() {
                        exp_ramp(f0, f1, u)
                    } else {
                        f0
                    };
                    phase += freq / sr_f;
                    let mut s = eval_wave(wave, phase);
                    if let Some(c0) = cutoff_hz {
                        if let Some(c1) = cutoff_end_hz
                            && i % 16 == 0
                        {
                            let cf = exp_ramp(f64::from(c0), f64::from(c1), u);
                            coeffs = Some(BiquadCoeffs::lowpass(sr_f, cf, 0.707));
                        }
                        if let Some(ref c) = coeffs {
                            s = flt.tick(c, s);
                        }
                    }
                    let out = (s * envelope_gain(t_s, atk, dur, pk)) as f32;
                    frames[dst][0] += out;
                    frames[dst][1] += out;
                }
            }
            SynthVoice::Pair {
                wave,
                from_hz,
                to_hz,
                at_s,
                duration_s,
                peak,
                spread_cents,
                attack_s,
                cutoff_hz,
                cutoff_end_hz,
            } => {
                let start_idx = ((at_s as f64) * sr_f).round() as usize;
                let len = (((duration_s as f64) * sr_f).round() as usize).max(1);
                let dur = f64::from(duration_s);
                let atk = f64::from(attack_s);
                let pk = f64::from(peak) * 0.5;
                let detune_lo = 2.0_f64.powf(-f64::from(spread_cents) / 1200.0);
                let detune_hi = 2.0_f64.powf(f64::from(spread_cents) / 1200.0);
                let f0 = f64::from(from_hz) * pitch;
                let f1 = f64::from(to_hz.unwrap_or(from_hz)) * pitch;
                let mut p_lo = 0.0_f64;
                let mut p_hi = 0.0_f64;
                let mut flt_l = BiquadState::new();
                let mut flt_r = BiquadState::new();
                let mut coeffs =
                    cutoff_hz.map(|c| BiquadCoeffs::lowpass(sr_f, f64::from(c), 0.707));
                for i in 0..len {
                    let dst = start_idx + i;
                    if dst >= frames.len() {
                        break;
                    }
                    let t_s = (i as f64) / sr_f;
                    let u = (t_s / dur).clamp(0.0, 1.0);
                    let freq = if to_hz.is_some() {
                        exp_ramp(f0, f1, u)
                    } else {
                        f0
                    };
                    p_lo += (freq * detune_lo) / sr_f;
                    p_hi += (freq * detune_hi) / sr_f;
                    let w_lo = eval_wave(wave, p_lo);
                    let w_hi = eval_wave(wave, p_hi);
                    // Subtle stereo width from the detuned pair while remaining mono-compatible.
                    let mut sl = w_lo * 0.62 + w_hi * 0.38;
                    let mut sr_s = w_lo * 0.38 + w_hi * 0.62;
                    if let Some(c0) = cutoff_hz {
                        if let Some(c1) = cutoff_end_hz
                            && i % 16 == 0
                        {
                            let cf = exp_ramp(f64::from(c0), f64::from(c1), u);
                            coeffs = Some(BiquadCoeffs::lowpass(sr_f, cf, 0.707));
                        }
                        if let Some(ref c) = coeffs {
                            sl = flt_l.tick(c, sl);
                            sr_s = flt_r.tick(c, sr_s);
                        }
                    }
                    let env = envelope_gain(t_s, atk, dur, pk);
                    frames[dst][0] += (sl * env) as f32;
                    frames[dst][1] += (sr_s * env) as f32;
                }
            }
            SynthVoice::Noise {
                at_s,
                duration_s,
                peak,
                attack_s,
                filter,
                cutoff_hz,
                cutoff_end_hz,
                q,
                drive,
            } => {
                let start_idx = ((at_s as f64) * sr_f).round() as usize;
                let len = (((duration_s as f64) * sr_f).round() as usize).max(1);
                let dur = f64::from(duration_s);
                let atk = f64::from(attack_s);
                let pk = f64::from(peak);
                let qv = f64::from(q);
                let mut flt = BiquadState::new();
                let mut coeffs = filter_coeffs(filter, sr_f, f64::from(cutoff_hz), qv);
                for i in 0..len {
                    let dst = start_idx + i;
                    if dst >= frames.len() {
                        break;
                    }
                    let t_s = (i as f64) / sr_f;
                    let u = (t_s / dur).clamp(0.0, 1.0);
                    if let Some(c1) = cutoff_end_hz
                        && i % 16 == 0
                    {
                        let cf = exp_ramp(f64::from(cutoff_hz), f64::from(c1), u);
                        coeffs = filter_coeffs(filter, sr_f, cf, qv);
                    }
                    let white = f64::from(rng.next_bipolar_f32());
                    let mut s = flt.tick(&coeffs, white);
                    if let Some(d) = drive {
                        s = (f64::from(d) * s).tanh();
                    }
                    let out = (s * envelope_gain(t_s, atk, dur, pk)) as f32;
                    frames[dst][0] += out;
                    frames[dst][1] += out;
                }
            }
        }
    }

    for frame in &mut frames {
        frame[0] = frame[0].clamp(-1.0, 1.0);
        frame[1] = frame[1].clamp(-1.0, 1.0);
    }

    AudioBuffer {
        sample_rate: sr,
        frames,
    }
}

/// Synthesizes a deterministic stereo exponentially decaying room reverb impulse response.
pub fn synthesize_reverb_impulse(sample_rate: u32, seconds: f32, seed: u64) -> AudioBuffer {
    let sr = sample_rate.clamp(8_000, 96_000);
    let safe_s = if seconds.is_finite() && seconds > 0.0 {
        seconds.clamp(0.05, 8.0)
    } else {
        0.05
    };
    let len = ((f64::from(safe_s) * f64::from(sr)).floor() as usize).max(1);
    let mut rng_l = AudioRng::seeded(seed ^ 0xa076_1d64_78bd_642f);
    let mut rng_r = AudioRng::seeded(seed ^ 0xe703_7ed1_a0b4_28db);
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (len as f32);
        let env = (-5.0 * t).exp() * (1.0 - t);
        frames.push([
            rng_l.next_bipolar_f32() * env,
            rng_r.next_bipolar_f32() * env,
        ]);
    }
    AudioBuffer {
        sample_rate: sr,
        frames,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meter::analyze_stereo_frames;

    #[test]
    fn recipe_json_synthesizes_finite_audible_stereo_pcm() {
        let raw = br#"{
            "seed": 42,
            "voices": [
                {"kind":"noise","at":0,"duration":0.03,"peak":0.3,"filterType":"bandpass","cutoff":2400,"cutoffEnd":900,"q":2.0,"drive":2.5},
                {"kind":"pair","type":"triangle","from":620,"to":940,"at":0.01,"duration":0.12,"peak":0.35,"spread":8,"cutoff":4800},
                {"kind":"tone","type":"sine","from":150,"to":45,"at":0,"duration":0.2,"peak":0.4}
            ]
        }"#;
        let recipe = SynthRecipe::from_json_bytes(raw).expect("valid recipe");
        assert_eq!(recipe.voices.len(), 3);
        let a = synthesize_recipe(&recipe, 48_000, 1.0);
        let b = synthesize_recipe(&recipe, 48_000, 1.0);
        assert_eq!(a.frames, b.frames, "synthesis must be bit-deterministic");
        assert!(a.frames.len() >= 9600);
        let meter = analyze_stereo_frames(&a.frames, 0.0);
        assert!(meter.peak_l_db > -25.0 && meter.peak_l_db <= 0.0);
        assert!(meter.peak_r_db > -25.0 && meter.peak_r_db <= 0.0);
    }

    #[test]
    fn reverb_impulse_decays_to_zero_without_clicks() {
        let ir = synthesize_reverb_impulse(24_000, 1.0, 99);
        assert_eq!(ir.frames.len(), 24_000);
        let head = ir.frames[..512]
            .iter()
            .map(|f| f[0].abs().max(f[1].abs()))
            .fold(0.0_f32, f32::max);
        let tail = ir.frames[23_500..]
            .iter()
            .map(|f| f[0].abs().max(f[1].abs()))
            .fold(0.0_f32, f32::max);
        assert!(head > 0.4, "head={head}");
        assert!(tail < 0.005, "tail={tail}");
    }
}
