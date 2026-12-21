//! Open-world atmospheric time-of-day cycle, weather state, and deterministic world-state
//! snapshot serialization/restoration (terrain sculpt deltas, player pose, landmarks, atmosphere).

use std::collections::{BTreeMap, BTreeSet};

use ganbate_core::json::{self, Value};

use crate::math::Vec3;
use crate::terrain::TerrainField;

/// Validated weather presets matching `ganbate-engine`'s `Weather::PRESETS`.
pub const WEATHER_PRESETS: [&str; 7] = [
    "clear", "cloudy", "overcast", "mist", "rain", "storm", "petals",
];

/// Deterministic open-world atmosphere & time-of-day state owned by [`crate::StageRuntime`].
#[derive(Clone, Debug, PartialEq)]
pub struct WorldEnvironment {
    /// Local solar clock in hours `[0.0, 24.0)`.
    pub time_of_day_hours: f32,
    /// Simulated hours elapsed per real second (`0.0` = paused).
    pub day_cycle_speed: f32,
    /// Active weather preset (`clear`, `cloudy`, `overcast`, `mist`, `rain`, `storm`, `petals`).
    pub weather: String,
    /// Drifting blossom petal density in `[0.0, 1.0]`.
    pub petals: f32,
    /// Whether this environment overrides renderer defaults when synced.
    pub configured: bool,
}

impl Default for WorldEnvironment {
    fn default() -> Self {
        Self {
            time_of_day_hours: 15.5,
            day_cycle_speed: 0.0,
            weather: "petals".to_string(),
            petals: 0.45,
            configured: false,
        }
    }
}

impl WorldEnvironment {
    /// Advances the solar clock deterministically by `dt_s` seconds when `day_cycle_speed != 0`.
    pub fn step(&mut self, dt_s: f32) {
        if self.day_cycle_speed.abs() > 1e-6 && dt_s.is_finite() && dt_s > 0.0 {
            self.time_of_day_hours =
                (self.time_of_day_hours + self.day_cycle_speed * dt_s).rem_euclid(24.0);
        }
    }

    /// Updates time-of-day, cycle speed, weather preset, and petal density.
    pub fn configure(
        &mut self,
        hours: f32,
        day_cycle_speed: f32,
        weather: &str,
        petals: f32,
    ) -> Result<(), String> {
        if !hours.is_finite() {
            return Err("time_of_day_hours must be finite".into());
        }
        if !day_cycle_speed.is_finite() {
            return Err("day_cycle_speed must be finite".into());
        }
        let normalized_weather = if weather.is_empty() {
            self.weather.as_str()
        } else if WEATHER_PRESETS.contains(&weather) {
            weather
        } else {
            return Err(format!("unknown weather preset {weather:?}"));
        };
        self.time_of_day_hours = hours.rem_euclid(24.0);
        self.day_cycle_speed = day_cycle_speed.clamp(-24.0, 24.0);
        self.weather = normalized_weather.to_string();
        self.petals = if petals.is_finite() {
            petals.clamp(0.0, 1.0)
        } else {
            self.petals
        };
        self.configured = true;
        Ok(())
    }

    /// Base wind speed (m/s) associated with the active weather preset.
    pub fn wind_speed_ms(&self) -> f32 {
        match self.weather.as_str() {
            "clear" => 1.2,
            "petals" => 2.8,
            "cloudy" => 2.2,
            "mist" => 1.6,
            "overcast" => 3.6,
            "rain" => 6.4,
            "storm" => 11.5,
            _ => 1.8,
        }
    }

    /// Deterministic physical wind acceleration vector (`m/s^2`) with gentle gust modulation for
    /// Verlet cloth/scarf and foliage coupling.
    pub fn wind_acceleration(&self, sim_time_s: f32) -> Vec3 {
        let base = self.wind_speed_ms();
        let gust = 1.0
            + 0.28 * (sim_time_s * 1.15).sin()
            + 0.14 * (sim_time_s * 2.73 + 0.8).cos();
        let mag = base * gust;
        // Predominantly coastal breeze from SW (+X, -Z) with subtle vertical turbulence.
        let dir_angle = 0.42 + 0.18 * (sim_time_s * 0.37).sin();
        let (sa, ca) = dir_angle.sin_cos();
        [mag * ca, (sim_time_s * 3.1).sin() * base * 0.08, -mag * sa]
    }

    /// Surface wave vertical amplitude (`m`) driven by the active weather preset.
    pub fn wave_amplitude(&self) -> f32 {
        match self.weather.as_str() {
            "storm" => 0.18,
            "rain" => 0.11,
            "overcast" => 0.08,
            _ => 0.05,
        }
    }

    pub fn to_json_value(&self) -> Value {
        let mut map = BTreeMap::new();
        map.insert(
            "time_of_day_hours".into(),
            Value::Number(f64::from(self.time_of_day_hours)),
        );
        map.insert(
            "day_cycle_speed".into(),
            Value::Number(f64::from(self.day_cycle_speed)),
        );
        map.insert("weather".into(), Value::String(self.weather.clone()));
        map.insert("petals".into(), Value::Number(f64::from(self.petals)));
        map.insert(
            "wind_speed_ms".into(),
            Value::Number(f64::from(self.wind_speed_ms())),
        );
        Value::Object(map)
    }
}

/// Decoded open-world state snapshot returned by [`parse_world_state_json`].
#[derive(Clone, Debug)]
pub struct DecodedWorldState {
    pub env: Option<(f32, f32, String, f32)>,
    pub terrain_deltas: Vec<(usize, f32)>,
    pub player_feet: Option<Vec3>,
    pub player_yaw: Option<f32>,
    pub discovered_landmarks: Vec<String>,
}

/// Encodes open-world terrain sculpt deltas, player pose, discovered landmarks, and atmosphere
/// into compact UTF-8 JSON for deterministic save/load.
pub fn encode_world_state_json(
    env: &WorldEnvironment,
    terrain: Option<&TerrainField>,
    world_seed: u64,
    player_feet: Option<Vec3>,
    player_yaw: Option<f32>,
    discovered: &BTreeSet<String>,
    physics_impacts: u64,
) -> Result<String, String> {
    let mut root = BTreeMap::new();
    root.insert("version".into(), Value::Number(1.0));
    root.insert("env".into(), env.to_json_value());
    root.insert(
        "physics_impacts".into(),
        Value::Number(physics_impacts as f64),
    );
    root.insert(
        "discovered_landmarks".into(),
        Value::Array(discovered.iter().cloned().map(Value::String).collect()),
    );

    if let Some(feet) = player_feet {
        let mut p = BTreeMap::new();
        p.insert(
            "feet".into(),
            Value::Array(feet.iter().map(|&v| Value::Number(f64::from(v))).collect()),
        );
        if let Some(yaw) = player_yaw {
            p.insert("yaw".into(), Value::Number(f64::from(yaw)));
        }
        root.insert("player".into(), Value::Object(p));
    }

    if let Some(field) = terrain {
        let base = TerrainField::generate_coastal_island(
            field.columns,
            field.rows,
            field.cell_size_m,
            world_seed,
        )?;
        let mut deltas = Vec::new();
        for (idx, (&cur, &orig)) in field.heights.iter().zip(base.heights.iter()).enumerate() {
            if (cur - orig).abs() > 1e-4 {
                deltas.push(Value::Array(vec![
                    Value::Number(idx as f64),
                    Value::Number(f64::from((cur * 1000.0).round() / 1000.0)),
                ]));
            }
        }
        let mut t = BTreeMap::new();
        t.insert("columns".into(), Value::Number(f64::from(field.columns)));
        t.insert("rows".into(), Value::Number(f64::from(field.rows)));
        t.insert(
            "cell_size_m".into(),
            Value::Number(f64::from(field.cell_size_m)),
        );
        t.insert("seed".into(), Value::Number(world_seed as f64));
        t.insert("deltas".into(), Value::Array(deltas));
        root.insert("terrain".into(), Value::Object(t));
    }

    json::to_compact(&Value::Object(root))
}

/// Parses a compact UTF-8 JSON world snapshot created by [`encode_world_state_json`].
pub fn parse_world_state_json(raw: &[u8]) -> Result<DecodedWorldState, String> {
    let doc = json::parse(raw)?;
    let mut env = None;
    if let Some(e) = doc.get("env") {
        let hours = e
            .get("time_of_day_hours")
            .and_then(|v| v.float().ok())
            .unwrap_or(15.5);
        let speed = e
            .get("day_cycle_speed")
            .and_then(|v| v.float().ok())
            .unwrap_or(0.0);
        let weather = e
            .get("weather")
            .and_then(|v| v.string().ok())
            .unwrap_or("petals")
            .to_string();
        let petals = e.get("petals").and_then(|v| v.float().ok()).unwrap_or(0.45);
        env = Some((hours, speed, weather, petals));
    }

    let mut terrain_deltas = Vec::new();
    if let Some(t) = doc.get("terrain")
        && let Some(arr) = t.get("deltas").and_then(|v| v.array().ok())
    {
        for item in arr {
            let pair = item.array()?;
            if pair.len() != 2 {
                return Err("terrain delta must be [index, height]".into());
            }
            let idx = pair[0].integer()?;
            let h = pair[1].float()?;
            if !h.is_finite() {
                return Err("terrain delta height must be finite".into());
            }
            terrain_deltas.push((idx, h));
        }
    }

    let mut player_feet = None;
    let mut player_yaw = None;
    if let Some(p) = doc.get("player") {
        if let Some(f) = p.get("feet").and_then(|v| v.array().ok())
            && f.len() == 3
        {
            player_feet = Some([f[0].float()?, f[1].float()?, f[2].float()?]);
        }
        player_yaw = p.get("yaw").and_then(|v| v.float().ok());
    }

    let mut discovered_landmarks = Vec::new();
    if let Some(arr) = doc.get("discovered_landmarks").and_then(|v| v.array().ok()) {
        for item in arr {
            if let Ok(s) = item.string() {
                discovered_landmarks.push(s.to_string());
            }
        }
    }

    Ok(DecodedWorldState {
        env,
        terrain_deltas,
        player_feet,
        player_yaw,
        discovered_landmarks,
    })
}
