//! Pure-Rust procedural open-world soundscape (`ganbate-audio::synth`) and world interaction VFX
//! presets (`ganbate-vfx`) registered automatically when open-world terrain or landmarks attach.

use ganbate_audio::{SynthFilter, SynthRecipe, SynthVoice, SynthWave, synthesize_recipe};
use ganbate_vfx::{
    BlendMode, Burst, ColorStop, CurlNoiseSpec, EmitterSpec, ScalarPoint, SpawnShape, VFX_SCHEMA,
    VfxAsset,
};

use crate::fx::FxRuntime;
use crate::terrain::{SPLAT_CLIFF, SPLAT_GRASS, SPLAT_SAND, SPLAT_STONE};

/// Chooses the procedural footstep cue ID from normalized terrain splat weights
/// (`[sand, grass, stone, cliff]`).
pub fn surface_footstep_cue(splat: [f32; 4]) -> &'static str {
    let stone_w = splat[SPLAT_STONE] + splat[SPLAT_CLIFF];
    if stone_w >= splat[SPLAT_GRASS] && stone_w >= splat[SPLAT_SAND] {
        "ow_footstep_stone"
    } else if splat[SPLAT_SAND] >= splat[SPLAT_GRASS] {
        "ow_footstep_sand"
    } else {
        "ow_footstep_grass"
    }
}

/// Registers all built-in pure-Rust procedural open-world audio clips into `fx`.
pub fn register_open_world_soundscape(fx: &mut FxRuntime) {
    let sr = fx.sample_rate();
    for (id, recipe) in open_world_recipes() {
        let clip = synthesize_recipe(&recipe, sr, 1.0);
        fx.register_audio_clip(id, clip);
    }
}

/// Registers built-in pure-Rust open-world VFX bursts (dust puffs, sculpt sparks, landmark shimmer,
/// and water splash spray).
pub fn register_open_world_vfx(fx: &mut FxRuntime) {
    for asset in [
        dust_puff_vfx(),
        sculpt_sparks_vfx(),
        landmark_sparkle_vfx(),
        water_spray_vfx(),
    ] {
        let _ = fx.register_vfx_asset(asset);
    }
}

fn open_world_recipes() -> [(&'static str, SynthRecipe); 10] {
    [
        (
            "ow_footstep_grass",
            SynthRecipe {
                seed: 20261,
                voices: vec![
                    SynthVoice::Noise {
                        at_s: 0.0,
                        duration_s: 0.065,
                        peak: 0.19,
                        attack_s: 0.004,
                        filter: SynthFilter::Bandpass,
                        cutoff_hz: 1150.0,
                        cutoff_end_hz: Some(680.0),
                        q: 1.4,
                        drive: None,
                    },
                    SynthVoice::Tone {
                        wave: SynthWave::Sine,
                        from_hz: 112.0,
                        to_hz: Some(58.0),
                        at_s: 0.0,
                        duration_s: 0.05,
                        peak: 0.14,
                        attack_s: 0.003,
                        cutoff_hz: Some(320.0),
                        cutoff_end_hz: None,
                    },
                ],
            },
        ),
        (
            "ow_footstep_stone",
            SynthRecipe {
                seed: 20262,
                voices: vec![
                    SynthVoice::Noise {
                        at_s: 0.0,
                        duration_s: 0.045,
                        peak: 0.24,
                        attack_s: 0.001,
                        filter: SynthFilter::Bandpass,
                        cutoff_hz: 2600.0,
                        cutoff_end_hz: Some(1400.0),
                        q: 2.6,
                        drive: Some(1.6),
                    },
                    SynthVoice::Tone {
                        wave: SynthWave::Triangle,
                        from_hz: 195.0,
                        to_hz: Some(82.0),
                        at_s: 0.0,
                        duration_s: 0.04,
                        peak: 0.18,
                        attack_s: 0.001,
                        cutoff_hz: Some(580.0),
                        cutoff_end_hz: None,
                    },
                ],
            },
        ),
        (
            "ow_footstep_sand",
            SynthRecipe {
                seed: 20263,
                voices: vec![SynthVoice::Noise {
                    at_s: 0.0,
                    duration_s: 0.095,
                    peak: 0.21,
                    attack_s: 0.008,
                    filter: SynthFilter::Highpass,
                    cutoff_hz: 1950.0,
                    cutoff_end_hz: Some(1200.0),
                    q: 0.9,
                    drive: None,
                }],
            },
        ),
        (
            "ow_jump_whoosh",
            SynthRecipe {
                seed: 20264,
                voices: vec![
                    SynthVoice::Noise {
                        at_s: 0.0,
                        duration_s: 0.16,
                        peak: 0.22,
                        attack_s: 0.015,
                        filter: SynthFilter::Bandpass,
                        cutoff_hz: 420.0,
                        cutoff_end_hz: Some(1650.0),
                        q: 1.6,
                        drive: None,
                    },
                    SynthVoice::Tone {
                        wave: SynthWave::Sine,
                        from_hz: 150.0,
                        to_hz: Some(290.0),
                        at_s: 0.0,
                        duration_s: 0.12,
                        peak: 0.12,
                        attack_s: 0.01,
                        cutoff_hz: Some(500.0),
                        cutoff_end_hz: None,
                    },
                ],
            },
        ),
        (
            "ow_land_thud",
            SynthRecipe {
                seed: 20265,
                voices: vec![
                    SynthVoice::Tone {
                        wave: SynthWave::Sine,
                        from_hz: 128.0,
                        to_hz: Some(42.0),
                        at_s: 0.0,
                        duration_s: 0.15,
                        peak: 0.34,
                        attack_s: 0.002,
                        cutoff_hz: Some(260.0),
                        cutoff_end_hz: Some(90.0),
                    },
                    SynthVoice::Noise {
                        at_s: 0.005,
                        duration_s: 0.11,
                        peak: 0.22,
                        attack_s: 0.002,
                        filter: SynthFilter::Lowpass,
                        cutoff_hz: 900.0,
                        cutoff_end_hz: Some(320.0),
                        q: 1.0,
                        drive: Some(1.4),
                    },
                ],
            },
        ),
        (
            "ow_sculpt_earth",
            SynthRecipe {
                seed: 20266,
                voices: vec![
                    SynthVoice::Tone {
                        wave: SynthWave::Triangle,
                        from_hz: 96.0,
                        to_hz: Some(64.0),
                        at_s: 0.0,
                        duration_s: 0.22,
                        peak: 0.28,
                        attack_s: 0.006,
                        cutoff_hz: Some(300.0),
                        cutoff_end_hz: Some(140.0),
                    },
                    SynthVoice::Noise {
                        at_s: 0.0,
                        duration_s: 0.24,
                        peak: 0.24,
                        attack_s: 0.01,
                        filter: SynthFilter::Bandpass,
                        cutoff_hz: 680.0,
                        cutoff_end_hz: Some(420.0),
                        q: 1.3,
                        drive: Some(1.8),
                    },
                ],
            },
        ),
        (
            "ow_prop_impact_stone",
            SynthRecipe {
                seed: 20267,
                voices: vec![
                    SynthVoice::Tone {
                        wave: SynthWave::Triangle,
                        from_hz: 165.0,
                        to_hz: Some(52.0),
                        at_s: 0.0,
                        duration_s: 0.14,
                        peak: 0.36,
                        attack_s: 0.001,
                        cutoff_hz: Some(480.0),
                        cutoff_end_hz: Some(120.0),
                    },
                    SynthVoice::Noise {
                        at_s: 0.0,
                        duration_s: 0.09,
                        peak: 0.30,
                        attack_s: 0.001,
                        filter: SynthFilter::Bandpass,
                        cutoff_hz: 1900.0,
                        cutoff_end_hz: Some(720.0),
                        q: 2.2,
                        drive: Some(2.0),
                    },
                ],
            },
        ),
        (
            "ow_prop_impact_wood",
            SynthRecipe {
                seed: 20268,
                voices: vec![
                    SynthVoice::Pair {
                        wave: SynthWave::Triangle,
                        from_hz: 240.0,
                        to_hz: Some(118.0),
                        at_s: 0.0,
                        duration_s: 0.12,
                        peak: 0.32,
                        spread_cents: 11.0,
                        attack_s: 0.001,
                        cutoff_hz: Some(820.0),
                        cutoff_end_hz: Some(260.0),
                    },
                    SynthVoice::Noise {
                        at_s: 0.0,
                        duration_s: 0.055,
                        peak: 0.20,
                        attack_s: 0.001,
                        filter: SynthFilter::Bandpass,
                        cutoff_hz: 1450.0,
                        cutoff_end_hz: Some(650.0),
                        q: 2.8,
                        drive: Some(1.3),
                    },
                ],
            },
        ),
        (
            "landmark_chime",
            SynthRecipe {
                seed: 20269,
                voices: vec![
                    SynthVoice::Pair {
                        wave: SynthWave::Sine,
                        from_hz: 587.33,
                        to_hz: None,
                        at_s: 0.0,
                        duration_s: 0.85,
                        peak: 0.24,
                        spread_cents: 6.0,
                        attack_s: 0.008,
                        cutoff_hz: Some(2800.0),
                        cutoff_end_hz: Some(1400.0),
                    },
                    SynthVoice::Pair {
                        wave: SynthWave::Sine,
                        from_hz: 880.0,
                        to_hz: None,
                        at_s: 0.075,
                        duration_s: 0.95,
                        peak: 0.20,
                        spread_cents: 8.0,
                        attack_s: 0.008,
                        cutoff_hz: Some(3600.0),
                        cutoff_end_hz: Some(1600.0),
                    },
                    SynthVoice::Tone {
                        wave: SynthWave::Sine,
                        from_hz: 1174.66,
                        to_hz: None,
                        at_s: 0.16,
                        duration_s: 1.05,
                        peak: 0.14,
                        attack_s: 0.012,
                        cutoff_hz: Some(4200.0),
                        cutoff_end_hz: Some(2000.0),
                    },
                ],
            },
        ),
        (
            "ow_water_splash",
            SynthRecipe {
                seed: 20270,
                voices: vec![
                    SynthVoice::Noise {
                        at_s: 0.0,
                        duration_s: 0.42,
                        peak: 0.32,
                        attack_s: 0.008,
                        filter: SynthFilter::Bandpass,
                        cutoff_hz: 1800.0,
                        cutoff_end_hz: Some(520.0),
                        q: 1.1,
                        drive: None,
                    },
                    SynthVoice::Tone {
                        wave: SynthWave::Sine,
                        from_hz: 210.0,
                        to_hz: Some(68.0),
                        at_s: 0.0,
                        duration_s: 0.18,
                        peak: 0.24,
                        attack_s: 0.003,
                        cutoff_hz: Some(420.0),
                        cutoff_end_hz: Some(140.0),
                    },
                ],
            },
        ),
    ]
}

fn dust_puff_vfx() -> VfxAsset {
    VfxAsset {
        schema: VFX_SCHEMA.into(),
        id: "ow_dust_puff".into(),
        name: "Open-World Impact Dust".into(),
        seed: 4101,
        duration_s: 0.95,
        looping: false,
        warmup_s: 0.0,
        budget_max_particles: 48,
        emitters: vec![EmitterSpec {
            id: "dust_ring".into(),
            enabled: true,
            blend_mode: BlendMode::Alpha,
            max_particles: 32,
            spawn_rate: 0.0,
            bursts: vec![Burst {
                time_s: 0.0,
                count: 14,
            }],
            lifetime_s: [0.35, 0.8],
            shape: SpawnShape::Disc { radius: 0.35 },
            offset: [0.0, 0.08, 0.0],
            direction: [0.0, 1.0, 0.0],
            speed: [0.9, 2.2],
            gravity: [0.0, -2.4, 0.0],
            drag: 1.6,
            curl_noise: CurlNoiseSpec {
                amplitude: 0.35,
                frequency: 1.4,
                scroll_speed: 0.6,
            },
            initial_rotation_deg: [-180.0, 180.0],
            angular_velocity_deg: [-60.0, 60.0],
            size_base: [0.12, 0.24],
            size_over_life: vec![
                ScalarPoint { t: 0.0, value: 0.5 },
                ScalarPoint {
                    t: 0.35,
                    value: 1.0,
                },
                ScalarPoint { t: 1.0, value: 1.4 },
            ],
            color_over_life: vec![
                ColorStop {
                    t: 0.0,
                    rgba: [0.88, 0.84, 0.74, 0.72],
                },
                ColorStop {
                    t: 0.45,
                    rgba: [0.80, 0.76, 0.68, 0.42],
                },
                ColorStop {
                    t: 1.0,
                    rgba: [0.74, 0.70, 0.64, 0.0],
                },
            ],
        }],
    }
}

fn sculpt_sparks_vfx() -> VfxAsset {
    VfxAsset {
        schema: VFX_SCHEMA.into(),
        id: "ow_sculpt_sparks".into(),
        name: "Terrain Sculpt Sparks".into(),
        seed: 4102,
        duration_s: 1.1,
        looping: false,
        warmup_s: 0.0,
        budget_max_particles: 64,
        emitters: vec![EmitterSpec {
            id: "mineral_burst".into(),
            enabled: true,
            blend_mode: BlendMode::Additive,
            max_particles: 48,
            spawn_rate: 0.0,
            bursts: vec![Burst {
                time_s: 0.0,
                count: 22,
            }],
            lifetime_s: [0.45, 0.95],
            shape: SpawnShape::Cone {
                angle_deg: 62.0,
                radius: 0.9,
            },
            offset: [0.0, 0.15, 0.0],
            direction: [0.0, 1.0, 0.0],
            speed: [1.6, 3.8],
            gravity: [0.0, -3.2, 0.0],
            drag: 0.9,
            curl_noise: CurlNoiseSpec {
                amplitude: 0.45,
                frequency: 1.1,
                scroll_speed: 0.8,
            },
            initial_rotation_deg: [-180.0, 180.0],
            angular_velocity_deg: [-120.0, 120.0],
            size_base: [0.08, 0.16],
            size_over_life: vec![
                ScalarPoint { t: 0.0, value: 0.6 },
                ScalarPoint {
                    t: 0.25,
                    value: 1.0,
                },
                ScalarPoint { t: 1.0, value: 0.0 },
            ],
            color_over_life: vec![
                ColorStop {
                    t: 0.0,
                    rgba: [0.68, 0.96, 0.74, 0.95],
                },
                ColorStop {
                    t: 0.5,
                    rgba: [0.98, 0.84, 0.48, 0.72],
                },
                ColorStop {
                    t: 1.0,
                    rgba: [0.95, 0.65, 0.30, 0.0],
                },
            ],
        }],
    }
}

fn landmark_sparkle_vfx() -> VfxAsset {
    VfxAsset {
        schema: VFX_SCHEMA.into(),
        id: "ow_landmark_sparkle".into(),
        name: "Landmark Discovery Shimmer".into(),
        seed: 4103,
        duration_s: 1.8,
        looping: false,
        warmup_s: 0.0,
        budget_max_particles: 96,
        emitters: vec![EmitterSpec {
            id: "lantern_embers".into(),
            enabled: true,
            blend_mode: BlendMode::Additive,
            max_particles: 64,
            spawn_rate: 0.0,
            bursts: vec![Burst {
                time_s: 0.0,
                count: 34,
            }],
            lifetime_s: [0.9, 1.65],
            shape: SpawnShape::Disc { radius: 2.2 },
            offset: [0.0, 0.6, 0.0],
            direction: [0.0, 1.0, 0.0],
            speed: [1.2, 2.8],
            gravity: [0.0, 0.25, 0.0],
            drag: 0.75,
            curl_noise: CurlNoiseSpec {
                amplitude: 0.65,
                frequency: 0.8,
                scroll_speed: 0.45,
            },
            initial_rotation_deg: [-180.0, 180.0],
            angular_velocity_deg: [-90.0, 90.0],
            size_base: [0.09, 0.18],
            size_over_life: vec![
                ScalarPoint { t: 0.0, value: 0.3 },
                ScalarPoint {
                    t: 0.25,
                    value: 1.1,
                },
                ScalarPoint { t: 1.0, value: 0.0 },
            ],
            color_over_life: vec![
                ColorStop {
                    t: 0.0,
                    rgba: [1.0, 0.94, 0.66, 0.95],
                },
                ColorStop {
                    t: 0.55,
                    rgba: [1.0, 0.72, 0.34, 0.78],
                },
                ColorStop {
                    t: 1.0,
                    rgba: [0.96, 0.46, 0.22, 0.0],
                },
            ],
        }],
    }
}

fn water_spray_vfx() -> VfxAsset {
    VfxAsset {
        schema: VFX_SCHEMA.into(),
        id: "ow_water_spray".into(),
        name: "Water Splash Spray".into(),
        seed: 4104,
        duration_s: 1.15,
        looping: false,
        warmup_s: 0.0,
        budget_max_particles: 72,
        emitters: vec![EmitterSpec {
            id: "splash_droplets".into(),
            enabled: true,
            blend_mode: BlendMode::Additive,
            max_particles: 48,
            spawn_rate: 0.0,
            bursts: vec![Burst {
                time_s: 0.0,
                count: 28,
            }],
            lifetime_s: [0.45, 0.95],
            shape: SpawnShape::Disc { radius: 0.55 },
            offset: [0.0, 0.08, 0.0],
            direction: [0.0, 1.0, 0.0],
            speed: [2.2, 4.6],
            gravity: [0.0, -8.8, 0.0],
            drag: 0.45,
            curl_noise: CurlNoiseSpec {
                amplitude: 0.35,
                frequency: 1.4,
                scroll_speed: 0.8,
            },
            initial_rotation_deg: [-180.0, 180.0],
            angular_velocity_deg: [-120.0, 120.0],
            size_base: [0.08, 0.16],
            size_over_life: vec![
                ScalarPoint { t: 0.0, value: 0.7 },
                ScalarPoint { t: 0.3, value: 1.2 },
                ScalarPoint { t: 1.0, value: 0.0 },
            ],
            color_over_life: vec![
                ColorStop {
                    t: 0.0,
                    rgba: [0.84, 0.96, 1.0, 0.92],
                },
                ColorStop {
                    t: 0.5,
                    rgba: [0.56, 0.86, 0.98, 0.68],
                },
                ColorStop {
                    t: 1.0,
                    rgba: [0.38, 0.72, 0.92, 0.0],
                },
            ],
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soundscape_and_vfx_presets_register_cleanly_with_audible_clips() {
        let mut fx = FxRuntime::default();
        register_open_world_soundscape(&mut fx);
        register_open_world_vfx(&mut fx);
        assert_eq!(
            surface_footstep_cue([0.1, 0.8, 0.05, 0.05]),
            "ow_footstep_grass"
        );
        assert_eq!(
            surface_footstep_cue([0.1, 0.1, 0.7, 0.1]),
            "ow_footstep_stone"
        );
        assert_eq!(
            surface_footstep_cue([0.75, 0.15, 0.05, 0.05]),
            "ow_footstep_sand"
        );
        let cue = fx.trigger_audio_cue("sfx", "landmark_chime", -3.0, 0.0, None);
        assert!(cue.voice_handle.is_some());
        let pcm = fx.pull_audio_pcm_interleaved(512);
        let peak = pcm.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        assert!(peak > 0.01, "expected audible landmark chime (peak={peak})");
    }
}
