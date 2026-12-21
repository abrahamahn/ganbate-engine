//! Zero-dependency GPU 2D UI & bitmap text overlay renderer (`UiOverlayRenderer`, Milestone M7).
//!
//! Rasterizes [`ganbate_runtime::ui::UiLayoutOutput`] draw commands (`Quad` + `Text`) into an
//! RGBA8 sRGB [`PropTexture`] and places it on a camera-locked unlit `overlay: true` quad so
//! native desktop, iOS, Android, and WebGPU builds render crisp HUDs with **zero DOM**.

use ganbate_runtime::ui::{UiDrawCmd, UiLayoutOutput};

use super::look::View;
use super::math::{M4, add, cross, normalize, scale, sub};
use super::props::{
    BlendMode, MaterialDesc, MeshData, PropInstance, PropMaterial, PropMesh, PropTexture,
};
use super::renderer::Renderer;
use crate::gpu::{Device, Result};

const DEFAULT_HUD_W: u32 = 1280;
const DEFAULT_HUD_H: u32 = 720;

/// GPU overlay rasterizer for [`UiLayoutOutput`].
pub struct UiOverlayRenderer {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    texture: Option<PropTexture>,
    mesh: Option<PropMesh>,
    material: Option<PropMaterial>,
    instance: Option<PropInstance>,
}

impl Default for UiOverlayRenderer {
    fn default() -> Self {
        Self::new(DEFAULT_HUD_W, DEFAULT_HUD_H)
    }
}

impl UiOverlayRenderer {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.clamp(64, 1920);
        let h = height.clamp(64, 1080);
        Self {
            width: w,
            height: h,
            pixels: vec![0u8; (w * h * 4) as usize],
            texture: None,
            mesh: None,
            material: None,
            instance: None,
        }
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Rasterizes `layout` into the internal RGBA8 buffer (pure CPU, testable without a GPU).
    pub fn rasterize(&mut self, layout: &UiLayoutOutput, logical_w: f32, logical_h: f32) {
        self.pixels.fill(0);
        let sx = self.width as f32 / logical_w.max(1.0);
        let sy = self.height as f32 / logical_h.max(1.0);

        for cmd in &layout.commands {
            match cmd {
                UiDrawCmd::Quad { rect, rgba, .. } => {
                    let x0 = (rect.x * sx).floor() as i32;
                    let y0 = (rect.y * sy).floor() as i32;
                    let x1 = ((rect.x + rect.w) * sx).ceil() as i32;
                    let y1 = ((rect.y + rect.h) * sy).ceil() as i32;
                    self.fill_rect(x0, y0, x1, y1, *rgba);
                }
                UiDrawCmd::Text {
                    x,
                    y,
                    font_size_px,
                    rgba,
                    text,
                } => {
                    let px = (*x * sx).round() as i32;
                    let py = (*y * sy).round() as i32;
                    let glyph_scale = ((font_size_px * sy) / 10.5).round().clamp(1.0, 4.0) as i32;
                    self.draw_text(px, py, text, glyph_scale, *rgba);
                }
            }
        }
    }

    /// Rasterizes `layout`, uploads the overlay texture, and positions the unlit HUD quad tightly
    /// in front of `view` covering the viewport aspect ratio.
    pub fn sync(
        &mut self,
        device: &mut Device<'_>,
        renderer: &mut Renderer,
        view: &View,
        layout: &UiLayoutOutput,
        logical_size: (f32, f32),
    ) -> Result<()> {
        let (logical_w, logical_h) = logical_size;
        let aspect = logical_w / logical_h.max(1.0);
        self.rasterize(layout, logical_w, logical_h);
        if self.texture.is_none() {
            let tex = renderer.create_prop_texture(
                device,
                (self.width, self.height),
                &self.pixels,
                true,
            )?;
            let mesh = renderer.create_prop_mesh(
                device,
                &MeshData {
                    positions: &[
                        [-0.5, -0.5, 0.0],
                        [0.5, -0.5, 0.0],
                        [0.5, 0.5, 0.0],
                        [-0.5, 0.5, 0.0],
                    ],
                    normals: &[[0.0, 0.0, 1.0]; 4],
                    uvs: &[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
                    indices: &[0, 1, 2, 0, 2, 3],
                },
            )?;
            let mat = renderer.create_prop_material(
                device,
                &MaterialDesc {
                    name: "ganbate_ui_overlay".into(),
                    base_color: [1.0, 1.0, 1.0, 1.0],
                    base_texture: Some(tex),
                    blend: BlendMode::Alpha,
                    overlay: true,
                    depth_test: false,
                    depth_write: false,
                    casts_shadow: false,
                    order: 1000.0,
                    ..MaterialDesc::default()
                },
            )?;
            let m = camera_overlay_matrix(view, aspect);
            let inst = renderer.create_prop_instance(mesh, mat, &m)?;
            self.texture = Some(tex);
            self.mesh = Some(mesh);
            self.material = Some(mat);
            self.instance = Some(inst);
        } else if let (Some(tex), Some(inst)) = (self.texture, self.instance) {
            renderer.update_prop_texture(device, tex, &self.pixels)?;
            let m = camera_overlay_matrix(view, aspect);
            renderer.set_prop_instance(inst, &m, true)?;
        }
        Ok(())
    }

    pub fn destroy(&mut self, device: &mut Device<'_>, renderer: &mut Renderer) {
        if let Some(inst) = self.instance.take() {
            renderer.destroy_prop_instance(inst);
        }
        if let Some(mat) = self.material.take() {
            renderer.destroy_prop_material(device, mat);
        }
        if let Some(mesh) = self.mesh.take() {
            renderer.destroy_prop_mesh(device, mesh);
        }
        if let Some(tex) = self.texture.take() {
            renderer.destroy_prop_texture(device, tex);
        }
    }

    fn blend_pixel(&mut self, x: i32, y: i32, rgba: [f32; 4]) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let a = rgba[3].clamp(0.0, 1.0);
        if a <= 0.0 {
            return;
        }
        let off = ((y as u32 * self.width + x as u32) * 4) as usize;
        let dr = self.pixels[off] as f32 / 255.0;
        let dg = self.pixels[off + 1] as f32 / 255.0;
        let db = self.pixels[off + 2] as f32 / 255.0;
        let da = self.pixels[off + 3] as f32 / 255.0;
        let out_a = a + da * (1.0 - a);
        let inv = if out_a > 1e-5 { 1.0 / out_a } else { 0.0 };
        let out_r = (rgba[0] * a + dr * da * (1.0 - a)) * inv;
        let out_g = (rgba[1] * a + dg * da * (1.0 - a)) * inv;
        let out_b = (rgba[2] * a + db * da * (1.0 - a)) * inv;
        self.pixels[off] = (out_r.clamp(0.0, 1.0) * 255.0).round() as u8;
        self.pixels[off + 1] = (out_g.clamp(0.0, 1.0) * 255.0).round() as u8;
        self.pixels[off + 2] = (out_b.clamp(0.0, 1.0) * 255.0).round() as u8;
        self.pixels[off + 3] = (out_a.clamp(0.0, 1.0) * 255.0).round() as u8;
    }

    fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, rgba: [f32; 4]) {
        let cx0 = x0.max(0);
        let cy0 = y0.max(0);
        let cx1 = x1.min(self.width as i32);
        let cy1 = y1.min(self.height as i32);
        for y in cy0..cy1 {
            for x in cx0..cx1 {
                self.blend_pixel(x, y, rgba);
            }
        }
    }

    fn draw_text(&mut self, mut x: i32, y: i32, text: &str, scale: i32, rgba: [f32; 4]) {
        let step = 6 * scale;
        for ch in text.chars() {
            if ch == ' ' {
                x += step / 2 + scale;
                continue;
            }
            let glyph = bitmap_5x7(ch);
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        self.fill_rect(
                            x + col * scale,
                            y + row as i32 * scale,
                            x + (col + 1) * scale,
                            y + (row as i32 + 1) * scale,
                            rgba,
                        );
                    }
                }
            }
            x += step;
        }
    }
}

fn camera_overlay_matrix(view: &View, aspect: f32) -> M4 {
    let fwd = normalize(sub(view.target, view.eye));
    let right = normalize(cross(fwd, [0.0, 1.0, 0.0]));
    let up = normalize(cross(right, fwd));
    let dist = (view.near.max(0.05)) * 2.0 + 0.25;
    let h = 2.0 * dist * (view.fov.clamp(10.0, 140.0).to_radians() * 0.5).tan();
    let w = h * aspect.max(0.2);
    let center = add(view.eye, scale(fwd, dist));
    [
        right[0] * w,
        right[1] * w,
        right[2] * w,
        0.0,
        up[0] * h,
        up[1] * h,
        up[2] * h,
        0.0,
        -fwd[0],
        -fwd[1],
        -fwd[2],
        0.0,
        center[0],
        center[1],
        center[2],
        1.0,
    ]
}

/// Compact built-in 5×7 uppercase/digit/symbol bitmap font (non-ASCII CJK/Hangul renders a clean
/// distinct framed glyph block so multi-script strings remain clearly visible without external fonts).
fn bitmap_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '·' => [0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00],
        _ if !ch.is_ascii() => [0x1F, 0x11, 0x15, 0x15, 0x15, 0x11, 0x1F],
        _ => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ganbate_runtime::ui::{FlexAxis, UiKind, UiNode, UiStyle, layout_ui};

    #[test]
    fn rasterizer_draws_quad_and_bitmap_text_pixels() {
        let tree = UiNode {
            id: "root".into(),
            kind: UiKind::Panel,
            style: UiStyle {
                axis: FlexAxis::Column,
                width: Some(320.0),
                ..UiStyle::default()
            },
            children: vec![UiNode {
                id: "label".into(),
                kind: UiKind::Label {
                    text: "GANBATE 120 FPS".into(),
                },
                style: UiStyle::default(),
                children: Vec::new(),
            }],
        };
        let layout = layout_ui(&tree, 1280.0, 720.0, &[]);
        let mut overlay = UiOverlayRenderer::new(320, 180);
        overlay.rasterize(&layout, 1280.0, 720.0);
        let opaque_pixels = overlay
            .pixels()
            .chunks_exact(4)
            .filter(|px| px[3] > 10)
            .count();
        let bright_text_pixels = overlay
            .pixels()
            .chunks_exact(4)
            .filter(|px| px[0] > 200 && px[1] > 200 && px[2] > 200 && px[3] > 200)
            .count();
        assert!(
            opaque_pixels > 400,
            "panel quad should rasterize opaque pixels"
        );
        assert!(
            bright_text_pixels > 20,
            "bitmap font should rasterize bright glyph pixels"
        );
    }
}
