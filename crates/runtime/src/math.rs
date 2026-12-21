//! Deterministic column-major 3D transform math, perspective camera projection, and canonical
//! 64-bit state hashing shared identically across native x86_64/arm64 and wasm32 runtimes.

pub type Vec3 = [f32; 3];
pub type Mat4 = [f32; 16];

pub const IDENTITY_MAT4: Mat4 = [
    1.0, 0.0, 0.0, 0.0, // col 0
    0.0, 1.0, 0.0, 0.0, // col 1
    0.0, 0.0, 1.0, 0.0, // col 2
    0.0, 0.0, 0.0, 1.0, // col 3
];

/// Camera parameters for anchor projection and sequence camera evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraFrame {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y_deg: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for CameraFrame {
    fn default() -> Self {
        Self {
            eye: [0.0, 3.0, 8.0],
            target: [0.0, 1.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_deg: 45.0,
            aspect: 16.0 / 9.0,
            near: 0.1,
            far: 500.0,
        }
    }
}

/// Result of projecting a 3D world point through a [`CameraFrame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenPoint {
    /// Normalized horizontal screen coordinate (`0.0` = left edge, `1.0` = right edge).
    pub x: f32,
    /// Normalized vertical screen coordinate (`0.0` = top edge, `1.0` = bottom edge).
    pub y: f32,
    /// Positive view-space distance in front of the camera (`<= 0.0` means behind camera).
    pub depth: f32,
    /// True when the point lies in front of the near plane and inside `[0..1] × [0..1]`.
    pub on_screen: bool,
}

#[inline]
pub fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn dot3(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn normalize3(v: Vec3) -> Vec3 {
    let len_sq = dot3(v, v);
    if len_sq <= 1e-12 || !len_sq.is_finite() {
        return [0.0, 0.0, -1.0];
    }
    let inv = 1.0 / len_sq.sqrt();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

/// Composes a column-major TRS matrix from translation, XYZ intrinsic Euler angles in degrees
/// (`Rz * Ry * Rx`), and non-uniform scale.
pub fn mat4_from_trs_deg(translation: Vec3, euler_deg: Vec3, scale: Vec3) -> Mat4 {
    let rx = euler_deg[0].to_radians();
    let ry = euler_deg[1].to_radians();
    let rz = euler_deg[2].to_radians();

    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();

    // R = Rz * Ry * Rx
    let r00 = cz * cy;
    let r01 = cz * sy * sx - sz * cx;
    let r02 = cz * sy * cx + sz * sx;

    let r10 = sz * cy;
    let r11 = sz * sy * sx + cz * cx;
    let r12 = sz * sy * cx - cz * sx;

    let r20 = -sy;
    let r21 = cy * sx;
    let r22 = cy * cx;

    [
        r00 * scale[0],
        r10 * scale[0],
        r20 * scale[0],
        0.0,
        r01 * scale[1],
        r11 * scale[1],
        r21 * scale[1],
        0.0,
        r02 * scale[2],
        r12 * scale[2],
        r22 * scale[2],
        0.0,
        translation[0],
        translation[1],
        translation[2],
        1.0,
    ]
}

/// Multiplies two column-major 4×4 matrices (`a * b`).
pub fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0.0_f32; 16];
    for col in 0..4 {
        let b0 = b[col * 4];
        let b1 = b[col * 4 + 1];
        let b2 = b[col * 4 + 2];
        let b3 = b[col * 4 + 3];
        for row in 0..4 {
            out[col * 4 + row] = a[row] * b0 + a[4 + row] * b1 + a[8 + row] * b2 + a[12 + row] * b3;
        }
    }
    out
}

/// Transforms a 3D point by a column-major affine matrix.
#[inline]
pub fn mat4_transform_point(m: &Mat4, p: Vec3) -> Vec3 {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

/// Projects a 3D world-space point into normalized `[0..1] × [0..1]` top-left screen coordinates.
pub fn project_world_to_screen(camera: &CameraFrame, world_pos: Vec3) -> ScreenPoint {
    let forward = normalize3(sub3(camera.target, camera.eye));
    let up_hint = normalize3(camera.up);
    let mut right = cross3(forward, up_hint);
    if dot3(right, right) <= 1e-10 {
        right = cross3(forward, [0.0, 0.0, 1.0]);
    }
    right = normalize3(right);
    let true_up = cross3(right, forward);

    let rel = sub3(world_pos, camera.eye);
    let cam_x = dot3(rel, right);
    let cam_y = dot3(rel, true_up);
    let cam_z = dot3(rel, forward);

    if !cam_z.is_finite() || cam_z <= 1e-5 {
        return ScreenPoint {
            x: 0.5,
            y: 0.5,
            depth: cam_z,
            on_screen: false,
        };
    }

    let fov_rad = camera.fov_y_deg.clamp(1.0, 175.0).to_radians();
    let half_tan = (fov_rad * 0.5).tan();
    let aspect = if camera.aspect.is_finite() && camera.aspect > 1e-4 {
        camera.aspect
    } else {
        16.0 / 9.0
    };

    let ndc_x = cam_x / (cam_z * half_tan * aspect);
    let ndc_y = cam_y / (cam_z * half_tan);

    let x = 0.5 * (ndc_x + 1.0);
    let y = 0.5 * (1.0 - ndc_y);
    let on_screen = cam_z >= camera.near
        && cam_z <= camera.far
        && (0.0..=1.0).contains(&x)
        && (0.0..=1.0).contains(&y);

    ScreenPoint {
        x,
        y,
        depth: cam_z,
        on_screen,
    }
}

/// Computes a world-space ray `(origin, unit_dir)` passing through normalized device coordinates
/// (`ndc_x` in `[-1..1]` left→right, `ndc_y` in `[-1..1]` bottom→top) of `camera`.
pub fn ray_from_camera(camera: &CameraFrame, ndc_x: f32, ndc_y: f32) -> (Vec3, Vec3) {
    let forward = normalize3(sub3(camera.target, camera.eye));
    let up_hint = normalize3(camera.up);
    let mut right = cross3(forward, up_hint);
    if dot3(right, right) <= 1e-10 {
        right = cross3(forward, [0.0, 0.0, 1.0]);
    }
    right = normalize3(right);
    let true_up = cross3(right, forward);
    let fov_rad = camera.fov_y_deg.clamp(1.0, 175.0).to_radians();
    let half_tan = (fov_rad * 0.5).tan();
    let aspect = if camera.aspect.is_finite() && camera.aspect > 1e-4 {
        camera.aspect
    } else {
        16.0 / 9.0
    };
    let rx = ndc_x * half_tan * aspect;
    let ry = ndc_y * half_tan;
    let dir = normalize3([
        forward[0] + right[0] * rx + true_up[0] * ry,
        forward[1] + right[1] * rx + true_up[1] * ry,
        forward[2] + right[2] * rx + true_up[2] * ry,
    ]);
    (camera.eye, dir)
}

/// Deterministic 64-bit FNV-1a hasher with IEEE-754 float canonicalization (`-0.0 -> +0.0`,
/// `NaN -> canonical qNaN`, quantized `1e-5` rounding option) for cross-ISA parity.
#[derive(Clone, Copy, Debug)]
pub struct StateHasher(u64);

impl Default for StateHasher {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl StateHasher {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    #[inline]
    pub fn write_str(&mut self, text: &str) {
        self.write_u64(text.len() as u64);
        self.write_bytes(text.as_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_bool(&mut self, v: bool) {
        self.write_bytes(&[u8::from(v)]);
    }

    /// Quantizes floats to 1e-5 units before hashing so tiny libm `sin`/`cos` ULP differences
    /// between x86_64 glibc and wasm32 musl never cause false-positive hash drift while catching
    /// any real behavioral divergence (`>= 0.01 mm`).
    #[inline]
    pub fn write_f32_quantized(&mut self, v: f32) {
        let q: i64 = if !v.is_finite() {
            i64::MIN
        } else {
            let scaled = (v as f64 * 100_000.0).round();
            if scaled == 0.0 {
                0
            } else {
                scaled.clamp((i64::MIN + 1) as f64, i64::MAX as f64) as i64
            }
        };
        self.write_bytes(&q.to_le_bytes());
    }

    #[inline]
    pub fn write_vec3(&mut self, v: Vec3) {
        self.write_f32_quantized(v[0]);
        self.write_f32_quantized(v[1]);
        self.write_f32_quantized(v[2]);
    }

    #[inline]
    pub fn write_mat4(&mut self, m: &Mat4) {
        for &v in m {
            self.write_f32_quantized(v);
        }
    }

    #[inline]
    pub fn finish(self) -> u64 {
        self.0
    }
}
