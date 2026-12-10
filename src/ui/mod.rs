pub mod app;
pub mod assets;
pub mod editor_view;
pub mod timeline;

use crate::ui::assets::icon_image;
use egui::{
    Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, Response, Sense, Stroke,
    TextureHandle, Ui, Vec2, Visuals,
};

pub const ACCENT_LIME: Color32 = Color32::from_rgb(218, 248, 56);
pub const STATUS_GREEN: Color32 = Color32::from_rgb(34, 197, 94);
pub const STATUS_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
pub const STATUS_RED: Color32 = Color32::from_rgb(239, 68, 68);
pub const STATUS_CYAN: Color32 = Color32::from_rgb(56, 189, 248);

/// Loka Clip-inspired Obsidian Dark + Electric Lime-Yellow palette.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub canvas: Color32,
    pub chrome: Color32,
    pub hairline: Color32,
    pub card: Color32,
    pub card_border: Color32,
    pub control: Color32,
    pub control_border: Color32,
    pub control_hover: Color32,
    pub input_bg: Color32,
    pub text: Color32,
    pub muted: Color32,
    pub micro: Color32,
    pub accent: Color32,
    pub accent_text: Color32,
}

impl Palette {
    pub fn dark() -> Self {
        Self {
            canvas: Color32::from_rgb(11, 12, 14),
            chrome: Color32::from_rgb(15, 16, 19),
            hairline: Color32::from_rgb(30, 32, 40),
            card: Color32::from_rgb(20, 22, 26),
            card_border: Color32::from_rgb(35, 38, 47),
            control: Color32::from_rgb(26, 28, 34),
            control_border: Color32::from_rgb(42, 46, 56),
            control_hover: Color32::from_rgb(35, 38, 48),
            input_bg: Color32::from_rgb(15, 17, 21),
            text: Color32::from_rgb(244, 246, 249),
            muted: Color32::from_rgb(141, 147, 160),
            micro: Color32::from_rgb(102, 108, 122),
            accent: ACCENT_LIME,
            accent_text: Color32::from_rgb(11, 12, 14),
        }
    }
}

/// Applies the Obsidian Dark Loka Clip studio visuals to `egui::Context`.
pub fn apply_theme(ctx: &egui::Context) {
    let pal = Palette::dark();
    let mut style = (*ctx.style()).clone();

    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(12.0, 7.0);
    style.spacing.interact_size = egui::vec2(36.0, 28.0);
    style.spacing.window_margin = Margin::same(16);

    let mut v = Visuals::dark();

    v.panel_fill = pal.canvas;
    v.window_fill = pal.card;
    v.extreme_bg_color = pal.input_bg;
    v.faint_bg_color = pal.control;

    v.widgets.noninteractive.bg_fill = pal.card;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, pal.card_border);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, pal.text);

    v.widgets.inactive.bg_fill = pal.control;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, pal.control_border);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, pal.text);

    v.widgets.hovered.bg_fill = pal.control_hover;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, pal.muted);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, pal.text);

    v.widgets.active.bg_fill = pal.control_hover;
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, pal.accent);
    v.widgets.active.fg_stroke = Stroke::new(1.0_f32, pal.text);

    v.selection.bg_fill = Color32::from_rgba_unmultiplied(pal.accent.r(), pal.accent.g(), pal.accent.b(), 55);
    v.selection.stroke = Stroke::new(1.0_f32, pal.accent);

    let cr = CornerRadius::same(8);
    v.widgets.noninteractive.corner_radius = cr;
    v.widgets.inactive.corner_radius = cr;
    v.widgets.hovered.corner_radius = cr;
    v.widgets.active.corner_radius = cr;
    v.window_corner_radius = CornerRadius::same(14);
    v.window_stroke = Stroke::new(1.0_f32, pal.card_border);

    style.visuals = v;
    ctx.set_style(style);
}

pub fn card_frame(pal: &Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(pal.card)
        .stroke(Stroke::new(1.0_f32, pal.card_border))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::same(18))
}

pub fn pill_frame(pal: &Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(pal.control)
        .stroke(Stroke::new(1.0_f32, pal.control_border))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 6))
}

pub fn lime_button(text: &str) -> egui::Button<'_> {
    egui::Button::new(
        egui::RichText::new(text)
            .color(Color32::from_rgb(11, 12, 14))
            .strong(),
    )
    .fill(ACCENT_LIME)
    .stroke(Stroke::NONE)
    .corner_radius(CornerRadius::same(8))
}

pub fn lime_icon_button<'a>(tex: &'a TextureHandle, text: &str) -> egui::Button<'a> {
    let dark = Color32::from_rgb(11, 12, 14);
    egui::Button::image_and_text(
        icon_image(tex, 15.0, Some(dark)),
        egui::RichText::new(text).color(dark).strong(),
    )
    .fill(ACCENT_LIME)
    .stroke(Stroke::NONE)
    .corner_radius(CornerRadius::same(8))
}

pub fn secondary_button<'a>(text: &'a str, pal: &Palette) -> egui::Button<'a> {
    egui::Button::new(egui::RichText::new(text).color(pal.text))
        .fill(pal.control)
        .stroke(Stroke::new(1.0_f32, pal.control_border))
        .corner_radius(CornerRadius::same(8))
}

pub fn secondary_icon_button<'a>(
    tex: &'a TextureHandle,
    text: &'a str,
    pal: &Palette,
) -> egui::Button<'a> {
    egui::Button::image_and_text(
        icon_image(tex, 14.0, Some(pal.text)),
        egui::RichText::new(text).color(pal.text),
    )
    .fill(pal.control)
    .stroke(Stroke::new(1.0_f32, pal.control_border))
    .corner_radius(CornerRadius::same(8))
}

/// Renders the embedded brand logo (`assets/brand/logo.png`) at 36x36 in the sidebar header.
pub fn brand_logo(ui: &mut Ui, tex: &TextureHandle) {
    ui.add(
        egui::Image::new(tex)
            .fit_to_exact_size(Vec2::new(36.0, 36.0))
            .corner_radius(CornerRadius::same(9)),
    );
}

/// Renders a crisp Loka Clip sidebar navigation button with custom PNG icon + label.
pub fn nav_rail_item(
    ui: &mut Ui,
    icon_tex: &TextureHandle,
    label: &str,
    active: bool,
    badge_dot: bool,
    pal: &Palette,
) -> Response {
    let size = Vec2::new(56.0, 50.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter();

    let bg = if active {
        pal.control_hover
    } else if response.hovered() {
        pal.control
    } else {
        Color32::TRANSPARENT
    };
    let border = if active {
        Stroke::new(1.0_f32, pal.control_border)
    } else {
        Stroke::NONE
    };
    painter.rect(rect, CornerRadius::same(10), bg, border, egui::StrokeKind::Inside);

    let fg = if active || response.hovered() {
        pal.text
    } else {
        pal.muted
    };

    let tex_sz = icon_tex.size_vec2();
    let max_dim = 19.0_f32;
    let scale = (max_dim / tex_sz.x.max(1.0)).min(max_dim / tex_sz.y.max(1.0));
    let draw_sz = tex_sz * scale;
    let icon_rect = Rect::from_center_size(Pos2::new(rect.center().x, rect.top() + 17.5), draw_sz);
    painter.image(
        icon_tex.id(),
        icon_rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        fg,
    );

    if badge_dot {
        painter.circle_filled(Pos2::new(rect.right() - 11.0, rect.top() + 10.0), 3.0, pal.accent);
    }

    painter.text(
        Pos2::new(rect.center().x, rect.bottom() - 8.5),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(10.5),
        fg,
    );

    response
}

/// Sleek pill toggle switch inspired by Loka Clip's inline switches.
pub fn toggle_switch(ui: &mut Ui, on: &mut bool, pal: &Palette) -> Response {
    let desired_size = Vec2::new(34.0, 18.0);
    let (rect, mut response) = ui.allocate_exact_size(desired_size, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }

    let how_on = ui.ctx().animate_bool_responsive(response.id, *on);
    let bg = if *on {
        pal.accent
    } else {
        pal.control_border
    };
    let radius = rect.height() * 0.5;
    ui.painter().rect_filled(rect, CornerRadius::same(radius as u8), bg);

    let circle_x = egui::lerp((rect.left() + radius)..=(rect.right() - radius), how_on);
    let knob_color = if *on { pal.accent_text } else { pal.text };
    ui.painter()
        .circle_filled(Pos2::new(circle_x, rect.center().y), radius - 2.5, knob_color);

    response
}

/// Renders a numbered circular onboarding step (`01`, `02`, `03`) for the empty Highlights board.
pub fn step_circle(ui: &mut Ui, num: &str, title: &str, subtitle: &str, pal: &Palette) {
    ui.horizontal(|ui| {
        let (circle_rect, _) = ui.allocate_exact_size(Vec2::new(30.0, 30.0), Sense::hover());
        let p = ui.painter();
        let tint_bg = Color32::from_rgba_unmultiplied(pal.accent.r(), pal.accent.g(), pal.accent.b(), 26);
        let tint_border = Color32::from_rgba_unmultiplied(pal.accent.r(), pal.accent.g(), pal.accent.b(), 110);
        p.circle(
            circle_rect.center(),
            14.0,
            tint_bg,
            Stroke::new(1.0_f32, tint_border),
        );
        p.text(
            circle_rect.center(),
            Align2::CENTER_CENTER,
            num,
            FontId::proportional(11.0),
            pal.accent,
        );

        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            ui.label(egui::RichText::new(title).size(12.5).strong().color(pal.text));
            ui.label(egui::RichText::new(subtitle).size(11.0).color(pal.muted));
        });
    });
}

/// Crisp vector-painted media/editor symbols (avoids missing Unicode glyph boxes on Windows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaIcon {
    Play,
    Pause,
    Stop,
    VolumeOn,
    VolumeOff,
    Loop,
    Expand,
    Undo,
    Redo,
    SplitCut,
    Trash,
    ZoomIn,
    ZoomOut,
}

pub fn draw_media_icon(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    icon: MediaIcon,
    color: Color32,
) {
    let r = radius.max(4.0_f32);
    let sw = (r * 0.22_f32).clamp(1.3_f32, 2.2_f32);
    let stroke = Stroke::new(sw, color);

    match icon {
        MediaIcon::Play => {
            let pts = vec![
                Pos2::new(center.x - r * 0.42_f32, center.y - r * 0.62_f32),
                Pos2::new(center.x + r * 0.68_f32, center.y),
                Pos2::new(center.x - r * 0.42_f32, center.y + r * 0.62_f32),
            ];
            painter.add(egui::Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        MediaIcon::Pause => {
            let bar_w = (r * 0.34_f32).max(2.2_f32);
            let half_h = r * 0.58_f32;
            let gap = r * 0.22_f32;
            let left = Rect::from_min_max(
                Pos2::new(center.x - gap - bar_w, center.y - half_h),
                Pos2::new(center.x - gap, center.y + half_h),
            );
            let right = Rect::from_min_max(
                Pos2::new(center.x + gap, center.y - half_h),
                Pos2::new(center.x + gap + bar_w, center.y + half_h),
            );
            painter.rect_filled(left, CornerRadius::same(1), color);
            painter.rect_filled(right, CornerRadius::same(1), color);
        }
        MediaIcon::Stop => {
            let sq = Rect::from_center_size(center, Vec2::splat(r * 1.08_f32));
            painter.rect_filled(sq, CornerRadius::same(2), color);
        }
        MediaIcon::VolumeOn => {
            let spk = vec![
                Pos2::new(center.x - r * 0.72_f32, center.y - r * 0.26_f32),
                Pos2::new(center.x - r * 0.35_f32, center.y - r * 0.26_f32),
                Pos2::new(center.x + r * 0.05_f32, center.y - r * 0.62_f32),
                Pos2::new(center.x + r * 0.05_f32, center.y + r * 0.62_f32),
                Pos2::new(center.x - r * 0.35_f32, center.y + r * 0.26_f32),
                Pos2::new(center.x - r * 0.72_f32, center.y + r * 0.26_f32),
            ];
            painter.add(egui::Shape::convex_polygon(spk, color, Stroke::NONE));
            painter.line_segment(
                [
                    Pos2::new(center.x + r * 0.32_f32, center.y - r * 0.28_f32),
                    Pos2::new(center.x + r * 0.42_f32, center.y),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x + r * 0.42_f32, center.y),
                    Pos2::new(center.x + r * 0.32_f32, center.y + r * 0.28_f32),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x + r * 0.56_f32, center.y - r * 0.50_f32),
                    Pos2::new(center.x + r * 0.72_f32, center.y),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x + r * 0.72_f32, center.y),
                    Pos2::new(center.x + r * 0.56_f32, center.y + r * 0.50_f32),
                ],
                stroke,
            );
        }
        MediaIcon::VolumeOff => {
            let spk = vec![
                Pos2::new(center.x - r * 0.72_f32, center.y - r * 0.26_f32),
                Pos2::new(center.x - r * 0.35_f32, center.y - r * 0.26_f32),
                Pos2::new(center.x + r * 0.02_f32, center.y - r * 0.60_f32),
                Pos2::new(center.x + r * 0.02_f32, center.y + r * 0.60_f32),
                Pos2::new(center.x - r * 0.35_f32, center.y + r * 0.26_f32),
                Pos2::new(center.x - r * 0.72_f32, center.y + r * 0.26_f32),
            ];
            painter.add(egui::Shape::convex_polygon(spk, color, Stroke::NONE));
            painter.line_segment(
                [
                    Pos2::new(center.x + r * 0.24_f32, center.y - r * 0.30_f32),
                    Pos2::new(center.x + r * 0.72_f32, center.y + r * 0.30_f32),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x + r * 0.72_f32, center.y - r * 0.30_f32),
                    Pos2::new(center.x + r * 0.24_f32, center.y + r * 0.30_f32),
                ],
                stroke,
            );
        }
        MediaIcon::Loop => {
            let loop_r = Rect::from_center_size(center, Vec2::new(r * 1.38_f32, r * 0.92_f32));
            painter.rect_stroke(loop_r, CornerRadius::same(4), stroke, egui::StrokeKind::Middle);
            let top_tip = Pos2::new(loop_r.right() - r * 0.14_f32, loop_r.top());
            painter.line_segment(
                [top_tip, Pos2::new(top_tip.x - r * 0.28_f32, top_tip.y - r * 0.22_f32)],
                stroke,
            );
            painter.line_segment(
                [top_tip, Pos2::new(top_tip.x - r * 0.28_f32, top_tip.y + r * 0.22_f32)],
                stroke,
            );
            let bot_tip = Pos2::new(loop_r.left() + r * 0.14_f32, loop_r.bottom());
            painter.line_segment(
                [bot_tip, Pos2::new(bot_tip.x + r * 0.28_f32, bot_tip.y - r * 0.22_f32)],
                stroke,
            );
            painter.line_segment(
                [bot_tip, Pos2::new(bot_tip.x + r * 0.28_f32, bot_tip.y + r * 0.22_f32)],
                stroke,
            );
        }
        MediaIcon::Expand => {
            let arm = r * 0.36_f32;
            let k = r * 0.62_f32;
            for (sx, sy) in [(-1.0_f32, -1.0_f32), (1.0_f32, -1.0_f32), (-1.0_f32, 1.0_f32), (1.0_f32, 1.0_f32)] {
                let corner = Pos2::new(center.x + sx * k, center.y + sy * k);
                painter.line_segment([corner, Pos2::new(corner.x - sx * arm, corner.y)], stroke);
                painter.line_segment([corner, Pos2::new(corner.x, corner.y - sy * arm)], stroke);
            }
        }
        MediaIcon::Undo => {
            let tip = Pos2::new(center.x - r * 0.65_f32, center.y - r * 0.18_f32);
            painter.line_segment(
                [tip, Pos2::new(center.x + r * 0.35_f32, center.y - r * 0.18_f32)],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x + r * 0.35_f32, center.y - r * 0.18_f32),
                    Pos2::new(center.x + r * 0.56_f32, center.y + r * 0.10_f32),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x + r * 0.56_f32, center.y + r * 0.10_f32),
                    Pos2::new(center.x + r * 0.30_f32, center.y + r * 0.48_f32),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x + r * 0.30_f32, center.y + r * 0.48_f32),
                    Pos2::new(center.x - r * 0.15_f32, center.y + r * 0.48_f32),
                ],
                stroke,
            );
            painter.line_segment(
                [tip, Pos2::new(tip.x + r * 0.28_f32, tip.y - r * 0.28_f32)],
                stroke,
            );
            painter.line_segment(
                [tip, Pos2::new(tip.x + r * 0.28_f32, tip.y + r * 0.28_f32)],
                stroke,
            );
        }
        MediaIcon::Redo => {
            let tip = Pos2::new(center.x + r * 0.65_f32, center.y - r * 0.18_f32);
            painter.line_segment(
                [tip, Pos2::new(center.x - r * 0.35_f32, center.y - r * 0.18_f32)],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x - r * 0.35_f32, center.y - r * 0.18_f32),
                    Pos2::new(center.x - r * 0.56_f32, center.y + r * 0.10_f32),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x - r * 0.56_f32, center.y + r * 0.10_f32),
                    Pos2::new(center.x - r * 0.30_f32, center.y + r * 0.48_f32),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x - r * 0.30_f32, center.y + r * 0.48_f32),
                    Pos2::new(center.x + r * 0.15_f32, center.y + r * 0.48_f32),
                ],
                stroke,
            );
            painter.line_segment(
                [tip, Pos2::new(tip.x - r * 0.28_f32, tip.y - r * 0.28_f32)],
                stroke,
            );
            painter.line_segment(
                [tip, Pos2::new(tip.x - r * 0.28_f32, tip.y + r * 0.28_f32)],
                stroke,
            );
        }
        MediaIcon::SplitCut => {
            // CapCut-style split mark: vertical cut blade + flanking bracket halves
            painter.line_segment(
                [
                    Pos2::new(center.x, center.y - r * 0.72_f32),
                    Pos2::new(center.x, center.y + r * 0.72_f32),
                ],
                Stroke::new((sw * 1.15_f32).clamp(1.6_f32, 2.5_f32), color),
            );
            let h = r * 0.44_f32;
            let w = r * 0.34_f32;
            let gx = r * 0.24_f32;
            // Left bracket
            painter.line_segment(
                [Pos2::new(center.x - gx, center.y - h), Pos2::new(center.x - gx - w, center.y - h)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x - gx - w, center.y - h), Pos2::new(center.x - gx - w, center.y + h)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x - gx - w, center.y + h), Pos2::new(center.x - gx, center.y + h)],
                stroke,
            );
            // Right bracket
            painter.line_segment(
                [Pos2::new(center.x + gx, center.y - h), Pos2::new(center.x + gx + w, center.y - h)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x + gx + w, center.y - h), Pos2::new(center.x + gx + w, center.y + h)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x + gx + w, center.y + h), Pos2::new(center.x + gx, center.y + h)],
                stroke,
            );
        }
        MediaIcon::Trash => {
            // Lid + handle
            painter.line_segment(
                [
                    Pos2::new(center.x - r * 0.24_f32, center.y - r * 0.58_f32),
                    Pos2::new(center.x + r * 0.24_f32, center.y - r * 0.58_f32),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x - r * 0.58_f32, center.y - r * 0.38_f32),
                    Pos2::new(center.x + r * 0.58_f32, center.y - r * 0.38_f32),
                ],
                stroke,
            );
            let body = Rect::from_min_max(
                Pos2::new(center.x - r * 0.42_f32, center.y - r * 0.34_f32),
                Pos2::new(center.x + r * 0.42_f32, center.y + r * 0.58_f32),
            );
            painter.rect_stroke(body, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [
                    Pos2::new(center.x - r * 0.14_f32, center.y - r * 0.12_f32),
                    Pos2::new(center.x - r * 0.14_f32, center.y + r * 0.36_f32),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x + r * 0.14_f32, center.y - r * 0.12_f32),
                    Pos2::new(center.x + r * 0.14_f32, center.y + r * 0.36_f32),
                ],
                stroke,
            );
        }
        MediaIcon::ZoomIn => {
            painter.line_segment(
                [
                    Pos2::new(center.x - r * 0.48_f32, center.y),
                    Pos2::new(center.x + r * 0.48_f32, center.y),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x, center.y - r * 0.48_f32),
                    Pos2::new(center.x, center.y + r * 0.48_f32),
                ],
                stroke,
            );
        }
        MediaIcon::ZoomOut => {
            painter.line_segment(
                [
                    Pos2::new(center.x - r * 0.48_f32, center.y),
                    Pos2::new(center.x + r * 0.48_f32, center.y),
                ],
                stroke,
            );
        }
    }
}

/// Renders a symbol-only compact icon button with crisp vector geometry.
pub fn vector_icon_button(
    ui: &mut Ui,
    icon: MediaIcon,
    size: Vec2,
    active: bool,
    accent_fill: bool,
    pal: &Palette,
) -> Response {
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let enabled = ui.is_enabled();
    let painter = ui.painter();

    let bg = if !enabled {
        Color32::from_rgba_unmultiplied(pal.control.r(), pal.control.g(), pal.control.b(), 130)
    } else if accent_fill || active {
        if response.hovered() {
            Color32::from_rgb(232, 255, 92)
        } else {
            pal.accent
        }
    } else if response.hovered() {
        pal.control_hover
    } else {
        pal.control
    };

    let border = if accent_fill || active {
        Stroke::NONE
    } else if response.hovered() && enabled {
        Stroke::new(1.0_f32, pal.muted)
    } else {
        Stroke::new(1.0_f32, pal.control_border)
    };

    painter.rect(rect, CornerRadius::same(7), bg, border, egui::StrokeKind::Inside);

    let fg = if !enabled {
        pal.micro
    } else if accent_fill || active {
        pal.accent_text
    } else if response.hovered() {
        pal.text
    } else {
        pal.muted
    };

    let r = (size.x.min(size.y) * 0.30_f32).clamp(5.0_f32, 9.0_f32);
    draw_media_icon(painter, rect.center(), r, icon, fg);
    response
}
