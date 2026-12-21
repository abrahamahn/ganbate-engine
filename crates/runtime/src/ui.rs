//! In-engine retained UI & multi-script text layout (`ganbate-runtime::ui`, Milestone M7).
//!
//! Provides a zero-dependency, platform-agnostic UI tree (`Panel`, `Label`, `Button`,
//! `ProgressBar`, `AnchorOverlay`) with Latin/Hangul/Japanese glyph width estimation, deterministic
//! box layout, pointer hit-testing, accessibility tree extraction, and renderer-agnostic draw
//! commands (`UiDrawCmd`) usable identically on native Vulkan/Metal/iOS/Android and WebAssembly.

use crate::anchor::ProjectedAnchor;

/// Semantic accessibility role bridged to native VoiceOver / TalkBack / ATK or Web ARIA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A11yRole {
    Region,
    Heading,
    Button,
    Status,
    ProgressBar,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UiRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl UiRect {
    #[inline]
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlexAxis {
    Row,
    Column,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiStyle {
    pub axis: FlexAxis,
    pub padding: f32,
    pub gap: f32,
    pub width: Option<f32>,
    pub height: Option<f32>,
    pub bg_rgba: [f32; 4],
    pub fg_rgba: [f32; 4],
    pub font_size_px: f32,
    pub corner_radius_px: f32,
}

impl Default for UiStyle {
    fn default() -> Self {
        Self {
            axis: FlexAxis::Column,
            padding: 10.0,
            gap: 6.0,
            width: None,
            height: None,
            bg_rgba: [0.06, 0.08, 0.12, 0.86],
            fg_rgba: [0.94, 0.96, 1.0, 1.0],
            font_size_px: 14.0,
            corner_radius_px: 8.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum UiKind {
    Panel,
    Label {
        text: String,
    },
    Button {
        label: String,
        action_id: String,
    },
    ProgressBar {
        value_01: f32,
        label: String,
    },
    /// Pins a child badge to a named 3D-to-2D [`ProjectedAnchor`] screen position.
    AnchorPin {
        anchor_id: String,
        label: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct UiNode {
    pub id: String,
    pub kind: UiKind,
    pub style: UiStyle,
    pub children: Vec<UiNode>,
}

/// Renderer-agnostic 2D primitive emitted by [`layout_ui`].
#[derive(Clone, Debug, PartialEq)]
pub enum UiDrawCmd {
    Quad {
        rect: UiRect,
        rgba: [f32; 4],
        radius_px: f32,
    },
    Text {
        x: f32,
        y: f32,
        font_size_px: f32,
        rgba: [f32; 4],
        text: String,
    },
}

/// Accessibility node exposed to native OS screen readers.
#[derive(Clone, Debug, PartialEq)]
pub struct A11yNode {
    pub id: String,
    pub role: A11yRole,
    pub label: String,
    pub rect: UiRect,
    pub action_id: Option<String>,
}

/// Output of laying out a [`UiNode`] tree for a viewport.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UiLayoutOutput {
    pub commands: Vec<UiDrawCmd>,
    pub a11y: Vec<A11yNode>,
    hit_targets: Vec<(UiRect, String)>,
}

impl UiLayoutOutput {
    /// Returns the topmost interactive `action_id` under pointer coordinates `(px, py)`.
    pub fn hit_test(&self, px: f32, py: f32) -> Option<&str> {
        self.hit_targets
            .iter()
            .rev()
            .find(|(r, _)| r.contains(px, py))
            .map(|(_, action)| action.as_str())
    }
}

/// Estimates display advance width (px) supporting Latin, Hangul Syllables (`U+AC00..U+D7A3`),
/// CJK Unified Ideographs (`U+4E00..U+9FFF`), and Hiragana/Katakana (`U+3040..U+30FF`).
pub fn measure_text_width_px(text: &str, font_size_px: f32) -> f32 {
    let mut advance = 0.0f32;
    for ch in text.chars() {
        let wide = matches!(
            ch as u32,
            0x1100..=0x11FF
                | 0x3040..=0x30FF
                | 0x3130..=0x318F
                | 0x4E00..=0x9FFF
                | 0xAC00..=0xD7A3
                | 0xFF01..=0xFF60
        );
        advance += if wide {
            font_size_px * 0.96
        } else if ch.is_whitespace() {
            font_size_px * 0.32
        } else {
            font_size_px * 0.56
        };
    }
    advance
}

/// Performs deterministic layout of `root` within `(viewport_w, viewport_h)`, resolving any
/// `UiKind::AnchorPin` nodes against live `anchors`.
pub fn layout_ui(
    root: &UiNode,
    viewport_w: f32,
    viewport_h: f32,
    anchors: &[ProjectedAnchor],
) -> UiLayoutOutput {
    let mut out = UiLayoutOutput::default();
    let (iw, ih) = intrinsic_size(root);
    let max_w = (viewport_w - 32.0).max(64.0);
    let max_h = (viewport_h - 32.0).max(48.0);
    let origin = UiRect {
        x: 16.0,
        y: 16.0,
        w: root.style.width.map_or(iw, |w| w.max(iw)).min(max_w),
        h: root.style.height.unwrap_or(ih).min(max_h),
    };
    layout_node(root, origin, viewport_w, viewport_h, anchors, &mut out);
    out
}

fn intrinsic_size(node: &UiNode) -> (f32, f32) {
    let pad2 = node.style.padding * 2.0;
    match &node.kind {
        UiKind::Label { text } => (
            node.style
                .width
                .unwrap_or(measure_text_width_px(text, node.style.font_size_px) + pad2),
            node.style
                .height
                .unwrap_or(node.style.font_size_px * 1.4 + pad2 * 0.5),
        ),
        UiKind::Button { label, .. } => (
            node.style
                .width
                .unwrap_or(measure_text_width_px(label, node.style.font_size_px) + pad2 + 16.0),
            node.style
                .height
                .unwrap_or(node.style.font_size_px * 1.6 + pad2),
        ),
        UiKind::ProgressBar { .. } => (
            node.style.width.unwrap_or(180.0),
            node.style.height.unwrap_or(24.0),
        ),
        UiKind::AnchorPin { label, .. } => (
            measure_text_width_px(label, node.style.font_size_px) + pad2,
            node.style.font_size_px * 1.4 + pad2 * 0.5,
        ),
        UiKind::Panel => {
            let mut max_w = 0.0f32;
            let mut max_h = 0.0f32;
            let mut sum_w = 0.0f32;
            let mut sum_h = 0.0f32;
            for (idx, child) in node.children.iter().enumerate() {
                if matches!(child.kind, UiKind::AnchorPin { .. }) {
                    continue;
                }
                let (cw, ch) = intrinsic_size(child);
                let gap = if idx > 0 { node.style.gap } else { 0.0 };
                max_w = max_w.max(cw);
                max_h = max_h.max(ch);
                sum_w += cw + gap;
                sum_h += ch + gap;
            }
            let (auto_w, auto_h) = match node.style.axis {
                FlexAxis::Row => (sum_w + pad2, max_h + pad2),
                FlexAxis::Column => (max_w + pad2, sum_h + pad2),
            };
            (
                node.style.width.unwrap_or(auto_w.max(64.0)),
                node.style.height.unwrap_or(auto_h.max(32.0)),
            )
        }
    }
}

fn layout_node(
    node: &UiNode,
    rect: UiRect,
    viewport_w: f32,
    viewport_h: f32,
    anchors: &[ProjectedAnchor],
    out: &mut UiLayoutOutput,
) {
    match &node.kind {
        UiKind::AnchorPin { anchor_id, label } => {
            let Some(anchor) = anchors.iter().find(|a| a.id == *anchor_id && a.visible) else {
                return;
            };
            let (w, h) = intrinsic_size(node);
            let pin_rect = UiRect {
                x: (anchor.x * viewport_w - w * 0.5).clamp(4.0, (viewport_w - w - 4.0).max(4.0)),
                y: (anchor.y * viewport_h - h - 8.0).clamp(4.0, (viewport_h - h - 4.0).max(4.0)),
                w,
                h,
            };
            out.commands.push(UiDrawCmd::Quad {
                rect: pin_rect,
                rgba: node.style.bg_rgba,
                radius_px: node.style.corner_radius_px,
            });
            out.commands.push(UiDrawCmd::Text {
                x: pin_rect.x + node.style.padding,
                y: pin_rect.y + node.style.padding * 0.5,
                font_size_px: node.style.font_size_px,
                rgba: node.style.fg_rgba,
                text: label.clone(),
            });
            out.a11y.push(A11yNode {
                id: node.id.clone(),
                role: A11yRole::Status,
                label: label.clone(),
                rect: pin_rect,
                action_id: None,
            });
        }
        UiKind::Label { text } => {
            out.commands.push(UiDrawCmd::Text {
                x: rect.x + node.style.padding,
                y: rect.y + node.style.padding * 0.5,
                font_size_px: node.style.font_size_px,
                rgba: node.style.fg_rgba,
                text: text.clone(),
            });
            out.a11y.push(A11yNode {
                id: node.id.clone(),
                role: A11yRole::Status,
                label: text.clone(),
                rect,
                action_id: None,
            });
        }
        UiKind::Button { label, action_id } => {
            out.commands.push(UiDrawCmd::Quad {
                rect,
                rgba: node.style.bg_rgba,
                radius_px: node.style.corner_radius_px,
            });
            out.commands.push(UiDrawCmd::Text {
                x: rect.x + node.style.padding + 8.0,
                y: rect.y + node.style.padding,
                font_size_px: node.style.font_size_px,
                rgba: node.style.fg_rgba,
                text: label.clone(),
            });
            out.hit_targets.push((rect, action_id.clone()));
            out.a11y.push(A11yNode {
                id: node.id.clone(),
                role: A11yRole::Button,
                label: label.clone(),
                rect,
                action_id: Some(action_id.clone()),
            });
        }
        UiKind::ProgressBar { value_01, label } => {
            let v = value_01.clamp(0.0, 1.0);
            out.commands.push(UiDrawCmd::Quad {
                rect,
                rgba: node.style.bg_rgba,
                radius_px: node.style.corner_radius_px,
            });
            out.commands.push(UiDrawCmd::Quad {
                rect: UiRect {
                    x: rect.x + 2.0,
                    y: rect.y + 2.0,
                    w: ((rect.w - 4.0) * v).max(0.0),
                    h: (rect.h - 4.0).max(0.0),
                },
                rgba: [0.28, 0.72, 0.96, 0.95],
                radius_px: (node.style.corner_radius_px - 2.0).max(0.0),
            });
            out.a11y.push(A11yNode {
                id: node.id.clone(),
                role: A11yRole::ProgressBar,
                label: label.clone(),
                rect,
                action_id: None,
            });
        }
        UiKind::Panel => {
            if node.style.bg_rgba[3] > 0.0 {
                out.commands.push(UiDrawCmd::Quad {
                    rect,
                    rgba: node.style.bg_rgba,
                    radius_px: node.style.corner_radius_px,
                });
            }
            out.a11y.push(A11yNode {
                id: node.id.clone(),
                role: A11yRole::Region,
                label: node.id.clone(),
                rect,
                action_id: None,
            });
            let mut cursor_x = rect.x + node.style.padding;
            let mut cursor_y = rect.y + node.style.padding;
            for child in &node.children {
                if matches!(child.kind, UiKind::AnchorPin { .. }) {
                    layout_node(child, rect, viewport_w, viewport_h, anchors, out);
                    continue;
                }
                let (cw, ch) = intrinsic_size(child);
                let child_rect = UiRect {
                    x: cursor_x,
                    y: cursor_y,
                    w: cw.min((rect.w - node.style.padding * 2.0).max(cw)),
                    h: ch,
                };
                layout_node(child, child_rect, viewport_w, viewport_h, anchors, out);
                match node.style.axis {
                    FlexAxis::Row => cursor_x += child_rect.w + node.style.gap,
                    FlexAxis::Column => cursor_y += child_rect.h + node.style.gap,
                }
            }
        }
    }
}
