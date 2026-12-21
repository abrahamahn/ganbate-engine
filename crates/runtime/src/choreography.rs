//! Generic, game-agnostic pure-Rust 3D choreography, ballistic/flutter particle evaluation,
//! parabolic arc flights, and controller ray-plane intersection math.
//!
//! Designed for zero-allocation batched evaluation across both native hosts and WebAssembly so
//! thin web/native shells never duplicate 3D trajectory, quaternion slerp, or ray math.

use std::f32::consts::TAU;

use crate::math::{Vec3, normalize3};

/// Unit quaternion `[x, y, z, w]`.
pub type Quat = [f32; 4];

#[inline]
pub fn quat_normalize(q: Quat) -> Quat {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !len.is_finite() || len < 1e-6 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        let inv = 1.0 / len;
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    }
}

#[inline]
pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline]
pub fn quat_from_axis_angle(axis: Vec3, angle_rad: f32) -> Quat {
    let u = normalize3(axis);
    let half = angle_rad * 0.5;
    let (s, c) = half.sin_cos();
    [u[0] * s, u[1] * s, u[2] * s, c]
}

#[inline]
pub fn quat_rotate_vec(q: Quat, v: Vec3) -> Vec3 {
    let [qx, qy, qz, qw] = q;
    let tx = 2.0 * (qy * v[2] - qz * v[1]);
    let ty = 2.0 * (qz * v[0] - qx * v[2]);
    let tz = 2.0 * (qx * v[1] - qy * v[0]);
    [
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx),
    ]
}

#[inline]
pub fn quat_slerp(a: Quat, b: Quat, t: f32) -> Quat {
    let t = t.clamp(0.0, 1.0);
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let mut target = b;
    if dot < 0.0 {
        dot = -dot;
        target = [-b[0], -b[1], -b[2], -b[3]];
    }
    if dot > 0.9995 {
        return quat_normalize([
            a[0] + (target[0] - a[0]) * t,
            a[1] + (target[1] - a[1]) * t,
            a[2] + (target[2] - a[2]) * t,
            a[3] + (target[3] - a[3]) * t,
        ]);
    }
    let theta = dot.clamp(-1.0, 1.0).acos();
    let sin_theta = theta.sin().max(1e-6);
    let wa = ((1.0 - t) * theta).sin() / sin_theta;
    let wb = (t * theta).sin() / sin_theta;
    [
        a[0] * wa + target[0] * wb,
        a[1] * wa + target[1] * wb,
        a[2] * wa + target[2] * wb,
        a[3] * wa + target[3] * wb,
    ]
}

/// Forward ray (`-Z` in local space) derived from a rigid-body position + unit quaternion.
pub fn ray_from_rigid_transform(pos: Vec3, rot: Quat) -> (Vec3, Vec3) {
    let [x, y, z, w] = quat_normalize(rot);
    let dir = normalize3([
        -2.0 * (x * z + y * w),
        -2.0 * (y * z - x * w),
        2.0 * (x * x + y * y) - 1.0,
    ]);
    let clean = |v: f32| {
        if !v.is_finite() || v.abs() < 1e-12 {
            0.0
        } else {
            v
        }
    };
    (
        [clean(pos[0]), clean(pos[1]), clean(pos[2])],
        [clean(dir[0]), clean(dir[1]), clean(dir[2])],
    )
}

/// Intersects a 3D ray with a horizontal plane `y = plane_y` within `(0, max_distance]`.
pub fn intersect_horizontal_plane(
    origin: Vec3,
    direction: Vec3,
    plane_y: f32,
    max_distance: f32,
) -> Option<(Vec3, f32)> {
    if !origin.iter().all(|v| v.is_finite())
        || !direction.iter().all(|v| v.is_finite())
        || !plane_y.is_finite()
        || !max_distance.is_finite()
        || max_distance <= 0.0
    {
        return None;
    }
    let len =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    if len < 1e-6 {
        return None;
    }
    let dy = direction[1] / len;
    if dy.abs() < 1e-6 {
        return None;
    }
    let t = (plane_y - origin[1]) / dy;
    if !(t > 0.0 && t <= max_distance) {
        return None;
    }
    let hit = [
        origin[0] + (direction[0] / len) * t,
        plane_y,
        origin[2] + (direction[2] / len) * t,
    ];
    Some((hit, t))
}

/// Packed input stride for [`eval_ballistic_burst_packed`]:
/// `[from(3), vel(3), gravity(3), life(1), color(4), dead_color(4), angle(1), spin(1)] = 20 f32`.
pub const BALLISTIC_INPUT_STRIDE: usize = 20;
/// Packed output stride for [`eval_ballistic_burst_packed`]:
/// `[pos(3), quat(4), rgba(4), alive(1)] = 12 f32`.
pub const BALLISTIC_OUTPUT_STRIDE: usize = 12;

/// Evaluates a batch of ballistic billboard particles at `age_s` facing `cam_facing`.
/// Returns the count of alive particles.
pub fn eval_ballistic_burst_packed(
    inputs: &[f32],
    age_s: f32,
    cam_facing: Quat,
    out: &mut Vec<f32>,
) -> u32 {
    let count = inputs.len() / BALLISTIC_INPUT_STRIDE;
    out.clear();
    out.reserve(count * BALLISTIC_OUTPUT_STRIDE);
    let half = 0.5 * age_s * age_s;
    let mut alive_count = 0u32;

    for i in 0..count {
        let base = i * BALLISTIC_INPUT_STRIDE;
        let life = inputs[base + 9];
        let live = age_s >= 0.0 && age_s < life && life > 1e-6;
        if !live {
            out.extend_from_slice(&[0.0; BALLISTIC_OUTPUT_STRIDE]);
            continue;
        }
        alive_count += 1;
        let px = inputs[base] + inputs[base + 3] * age_s + inputs[base + 6] * half;
        let py = inputs[base + 1] + inputs[base + 4] * age_s + inputs[base + 7] * half;
        let pz = inputs[base + 2] + inputs[base + 5] * age_s + inputs[base + 8] * half;
        let angle = inputs[base + 18];
        let spin = inputs[base + 19];
        let q = if spin == 0.0 {
            cam_facing
        } else {
            quat_mul(
                cam_facing,
                quat_from_axis_angle([0.0, 0.0, 1.0], angle + spin * age_s),
            )
        };
        let u = (age_s / life).clamp(0.0, 1.0);
        let r = inputs[base + 10] + (inputs[base + 14] - inputs[base + 10]) * u;
        let g = inputs[base + 11] + (inputs[base + 15] - inputs[base + 11]) * u;
        let b = inputs[base + 12] + (inputs[base + 16] - inputs[base + 12]) * u;
        let a = (inputs[base + 13] + (inputs[base + 17] - inputs[base + 13]) * u).max(0.0);
        out.extend_from_slice(&[px, py, pz, q[0], q[1], q[2], q[3], r, g, b, a, 1.0]);
    }
    alive_count
}

/// Packed input stride for [`eval_flutter_drift_packed`]:
/// `[from(3), launch(3), drift(3), delay(1), spin(1), phase_seed(1), size_seed(1)] = 13 f32`.
pub const FLUTTER_INPUT_STRIDE: usize = 13;
/// Packed output stride for [`eval_flutter_drift_packed`]:
/// `[pos(3), quat(4), scale(1), light(1), alpha(1), enabled(1)] = 11 f32`.
pub const FLUTTER_OUTPUT_STRIDE: usize = 11;

/// Evaluates exponential-drag tumbling/drifting leaves or petals settling onto `ground_y`.
/// Returns the count of enabled particles.
pub fn eval_flutter_drift_packed(
    inputs: &[f32],
    time_s: f32,
    total_duration_s: f32,
    fade_duration_s: f32,
    ground_y: f32,
    drag: f32,
    out: &mut Vec<f32>,
) -> u32 {
    let count = inputs.len() / FLUTTER_INPUT_STRIDE;
    out.clear();
    out.reserve(count * FLUTTER_OUTPUT_STRIDE);
    let fade = if fade_duration_s > 1e-6 {
        ((total_duration_s - time_s) / fade_duration_s).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let safe_drag = drag.max(1e-4);
    let mut enabled_count = 0u32;

    for i in 0..count {
        let b = i * FLUTTER_INPUT_STRIDE;
        let delay = inputs[b + 9];
        if time_s < delay {
            out.extend_from_slice(&[0.0; FLUTTER_OUTPUT_STRIDE]);
            continue;
        }
        enabled_count += 1;
        let t = (time_s - delay).max(0.0);
        let spin = inputs[b + 10];
        let phase_seed = inputs[b + 11];
        let size_seed = inputs[b + 12];
        let slowed = (1.0 - (-safe_drag * t).exp()) / safe_drag;
        let mut px = inputs[b] + inputs[b + 6] * t + (inputs[b + 3] - inputs[b + 6]) * slowed;
        let mut py = inputs[b + 1] + inputs[b + 7] * t + (inputs[b + 4] - inputs[b + 7]) * slowed;
        let mut pz = inputs[b + 2] + inputs[b + 8] * t + (inputs[b + 5] - inputs[b + 8]) * slowed;

        let rise = ((py - ground_y) / 0.3).clamp(0.0, 1.0);
        let air = rise * rise * (3.0 - 2.0 * rise);
        let phase = phase_seed * TAU;
        let sway = (1.0 - (-1.6 * t).exp()) * 0.3 * air;
        px += (t * 2.9 + phase).sin() * sway;
        pz += (t * 2.1 + phase).cos() * sway;
        py = py.max(ground_y);

        let axis = normalize3([phase.sin(), 0.7, (phase * 1.7).cos()]);
        let angle = spin * TAU + t * (2.5 + 4.0 * spin);
        let tumbling = quat_from_axis_angle(axis, angle);
        let lying = quat_from_axis_angle([0.0, 1.0, 0.0], angle * 0.2);
        let q = quat_slerp(lying, tumbling, air);
        let scale = 0.1 + 0.07 * size_seed;
        let up_y = quat_rotate_vec(tumbling, [0.0, 1.0, 0.0])[1];
        let light = (1.0 + (up_y - 1.0) * air).abs();
        let alpha = (t / 0.12).min(1.0) * fade;
        out.extend_from_slice(&[px, py, pz, q[0], q[1], q[2], q[3], scale, light, alpha, 1.0]);
    }
    enabled_count
}

/// Evaluates cubic-eased parabolic arc flight from `from` to `to` with peak vertical `lift`.
/// Returns `(position, eased_progress, height_fraction)`.
pub fn eval_parabolic_arc(from: Vec3, to: Vec3, progress: f32, lift: f32) -> (Vec3, f32, f32) {
    let t = progress.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    let eased = 1.0 - inv * inv * inv;
    let arc = 4.0 * t * inv;
    let pos = [
        from[0] + (to[0] - from[0]) * eased,
        from[1] + (to[1] - from[1]) * eased + lift * arc,
        from[2] + (to[2] - from[2]) * eased,
    ];
    (pos, eased, arc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_and_horizontal_plane_intersection_are_exact() {
        let pitch_down = quat_from_axis_angle([1.0, 0.0, 0.0], -std::f32::consts::FRAC_PI_4);
        let (origin, dir) = ray_from_rigid_transform([0.0, 2.0, 0.0], pitch_down);
        assert!(dir[1] < -0.7 && dir[2] < -0.7);
        let (hit, dist) = intersect_horizontal_plane(origin, dir, 0.0, 12.0).expect("hit");
        assert!(hit[1].abs() < 1e-5);
        assert!((hit[2] + 2.0).abs() < 1e-3);
        assert!((dist - 2.0 * std::f32::consts::SQRT_2).abs() < 1e-3);
    }

    #[test]
    fn ballistic_and_flutter_batches_are_deterministic_and_finite() {
        let mut out = Vec::new();
        let input = [
            0.0, 0.5, 0.0, // from
            1.0, 2.0, -0.5, // vel
            0.0, -1.0, 0.0, // gravity
            1.2, // life
            1.0, 0.9, 0.5, 1.0, // color
            0.8, 0.3, 0.1, 0.0, // dead
            0.25, 2.0, // angle, spin
        ];
        let alive = eval_ballistic_burst_packed(&input, 0.5, [0.0, 0.0, 0.0, 1.0], &mut out);
        assert_eq!(alive, 1);
        assert_eq!(out.len(), BALLISTIC_OUTPUT_STRIDE);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!((out[0] - 0.5).abs() < 1e-5);
        assert!((out[1] - 1.375).abs() < 1e-5);

        let flutter_in = [
            0.0, 2.0, 0.0, // from
            1.5, 4.0, -1.0, // launch
            0.2, -1.0, -0.2, // drift
            0.05, 0.4, 0.25, 0.6, // delay, spin, phase, size
        ];
        let mut fout = Vec::new();
        let enabled = eval_flutter_drift_packed(&flutter_in, 0.4, 2.8, 0.7, 0.02, 2.2, &mut fout);
        assert_eq!(enabled, 1);
        assert_eq!(fout.len(), FLUTTER_OUTPUT_STRIDE);
        assert!(fout.iter().all(|v| v.is_finite()));
        assert!(fout[1] >= 0.02);
    }
}
