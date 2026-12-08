use crate::time_utils::format_timestamp;
use crate::ui::{Palette, STATUS_CYAN};
use crate::ytdlp::{Chapter, ClipPart, HeatmapPoint, ViralRecommendation};
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Shape, Stroke, Ui, Vec2};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScrubHandle {
    Start,
    End,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TimelineOutput {
    pub changed: bool,
    pub active_scrub: Option<(ScrubHandle, f64)>,
    pub clicked_peak_idx: Option<usize>,
}

/// Interactive dual-handle range timeline styled in Obsidian + Electric Lime-Yellow.
#[allow(clippy::too_many_arguments)]
pub fn range_timeline(
    ui: &mut Ui,
    total_duration: f64,
    start_sec: &mut f64,
    end_sec: &mut f64,
    clips: &[ClipPart],
    active_idx: usize,
    chapters: &[Chapter],
    heatmap: &[HeatmapPoint],
    viral_peaks: &[ViralRecommendation],
    playhead_sec: Option<f64>,
    pal: &Palette,
) -> TimelineOutput {
    let total = total_duration.max(1.0);
    let min_gap = (1.0_f64).min(total * 0.5);

    *start_sec = (*start_sec).clamp(0.0, (total - min_gap).max(0.0));
    *end_sec = (*end_sec).clamp(*start_sec + min_gap, total);

    let has_heatmap = !heatmap.is_empty();
    let desired_width = ui.available_width().max(200.0);
    let total_height = if has_heatmap { 92.0 } else { 68.0 };
    let (response, painter) = ui.allocate_painter(
        Vec2::new(desired_width, total_height),
        Sense::click_and_drag(),
    );

    let rect = response.rect;
    let h_pad = 22.0;
    let track_left = rect.left() + h_pad;
    let track_right = rect.right() - h_pad;
    let track_width = (track_right - track_left).max(1.0);
    let track_center_y = rect.top() + if has_heatmap { 58.0 } else { 36.0 };
    let track_height = 10.0;
    let track_rect = Rect::from_min_max(
        Pos2::new(track_left, track_center_y - track_height * 0.5),
        Pos2::new(track_right, track_center_y + track_height * 0.5),
    );

    let sec_to_x = |s: f64| -> f32 {
        let frac = (s / total).clamp(0.0, 1.0) as f32;
        track_left + frac * track_width
    };
    let x_to_sec = |x: f32| -> f64 {
        let frac = ((x - track_left) / track_width).clamp(0.0, 1.0) as f64;
        frac * total
    };

    // Most-Replayed Heatmap waveform sitting neatly above the track
    let wave_base_y = track_rect.top() - 2.0;
    let max_wave_h = 22.0_f32;
    if has_heatmap {
        let mut top_pts: Vec<Pos2> = Vec::with_capacity(heatmap.len() + 2);
        top_pts.push(Pos2::new(track_left, wave_base_y));
        for pt in heatmap {
            let mid = (pt.start_time + pt.end_time) * 0.5;
            let x = sec_to_x(mid);
            let h = (pt.value.clamp(0.0, 1.0) as f32) * max_wave_h;
            top_pts.push(Pos2::new(x, wave_base_y - h));
        }
        top_pts.push(Pos2::new(track_right, wave_base_y));

        let wave_fill =
            Color32::from_rgba_unmultiplied(pal.accent.r(), pal.accent.g(), pal.accent.b(), 38);
        let wave_stroke =
            Color32::from_rgba_unmultiplied(pal.accent.r(), pal.accent.g(), pal.accent.b(), 165);
        for w in top_pts.windows(2) {
            let p0 = w[0];
            let p1 = w[1];
            if p1.x > p0.x {
                painter.add(Shape::convex_polygon(
                    vec![p0, p1, Pos2::new(p1.x, wave_base_y), Pos2::new(p0.x, wave_base_y)],
                    wave_fill,
                    Stroke::NONE,
                ));
            }
        }
        painter.add(Shape::line(top_pts, Stroke::new(1.5_f32, wave_stroke)));
    }

    // Recessed base track
    painter.rect(
        track_rect,
        CornerRadius::same(5),
        pal.input_bg,
        Stroke::new(1.0_f32, pal.control_border),
        egui::StrokeKind::Inside,
    );

    // Chapter tick markers
    let tick_color = Color32::from_rgba_unmultiplied(255, 255, 255, 48);
    for ch in chapters {
        if ch.start_time > 0.0 && ch.start_time < total {
            let x = sec_to_x(ch.start_time);
            painter.line_segment(
                [
                    Pos2::new(x, track_rect.top() - 3.0),
                    Pos2::new(x, track_rect.bottom() + 3.0),
                ],
                Stroke::new(1.5_f32, tick_color),
            );
        }
    }

    // Other queued clips (muted cyan overlay)
    let other_fill = Color32::from_rgba_unmultiplied(
        STATUS_CYAN.r(),
        STATUS_CYAN.g(),
        STATUS_CYAN.b(),
        72,
    );
    for (i, clip) in clips.iter().enumerate() {
        if i == active_idx {
            continue;
        }
        let x1 = sec_to_x(clip.start_sec);
        let x2 = sec_to_x(clip.end_sec).max(x1 + 2.0);
        let r = Rect::from_min_max(
            Pos2::new(x1, track_rect.top() + 1.0),
            Pos2::new(x2, track_rect.bottom() - 1.0),
        );
        painter.rect_filled(r, CornerRadius::same(4), other_fill);
    }

    // Handle interaction state
    let drag_id = response.id.with("active_handle");
    let mut active_handle: Option<u8> = ui.data(|d| d.get_temp(drag_id));
    let mut changed = false;
    let mut active_scrub: Option<(ScrubHandle, f64)> = None;
    let mut clicked_peak_idx: Option<usize> = None;

    let find_hovered_peak = |pos: Pos2| -> Option<usize> {
        if !has_heatmap || viral_peaks.is_empty() || pos.y >= track_rect.top() - 1.0 {
            return None;
        }
        viral_peaks
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let d = (pos.x - sec_to_x(p.peak_sec)).abs();
                if d <= 16.0 {
                    Some((i, d))
                } else {
                    None
                }
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    };

    if response.clicked() {
        if let Some(pos) = response.interact_pointer_pos() {
            clicked_peak_idx = find_hovered_peak(pos);
        }
    }

    if clicked_peak_idx.is_none() && (response.drag_started() || response.clicked()) {
        if let Some(pos) = response.interact_pointer_pos() {
            let sx = sec_to_x(*start_sec);
            let ex = sec_to_x(*end_sec);
            let dist_start = (pos.x - sx).abs();
            let dist_end = (pos.x - ex).abs();
            let chosen = if dist_start <= dist_end { 0 } else { 1 };
            active_handle = Some(chosen);
            ui.data_mut(|d| d.insert_temp(drag_id, chosen));

            if response.clicked() {
                let target_sec = x_to_sec(pos.x);
                if chosen == 0 {
                    *start_sec = target_sec.clamp(0.0, *end_sec - min_gap).round();
                    active_scrub = Some((ScrubHandle::Start, *start_sec));
                } else {
                    *end_sec = target_sec.clamp(*start_sec + min_gap, total).round();
                    active_scrub = Some((ScrubHandle::End, *end_sec));
                }
                changed = true;
            }
        }
    }

    if response.dragged() {
        if let Some(pos) = response.interact_pointer_pos() {
            let chosen = active_handle.unwrap_or_else(|| {
                let sx = sec_to_x(*start_sec);
                let ex = sec_to_x(*end_sec);
                if (pos.x - sx).abs() <= (pos.x - ex).abs() {
                    0
                } else {
                    1
                }
            });
            let target_sec = x_to_sec(pos.x);
            if chosen == 0 {
                let new_val = target_sec.clamp(0.0, *end_sec - min_gap).round();
                if (new_val - *start_sec).abs() >= 0.5 {
                    *start_sec = new_val;
                    changed = true;
                }
                active_scrub = Some((ScrubHandle::Start, *start_sec));
            } else {
                let new_val = target_sec.clamp(*start_sec + min_gap, total).round();
                if (new_val - *end_sec).abs() >= 0.5 {
                    *end_sec = new_val;
                    changed = true;
                }
                active_scrub = Some((ScrubHandle::End, *end_sec));
            }
        }
    }

    if response.drag_stopped() || (!response.dragged() && response.clicked()) {
        ui.data_mut(|d| d.remove::<u8>(drag_id));
    }

    let start_x = sec_to_x(*start_sec);
    let end_x = sec_to_x(*end_sec);

    // Active highlighted range (Electric Lime-Yellow)
    let active_rect = Rect::from_min_max(
        Pos2::new(start_x, track_rect.top()),
        Pos2::new(end_x.max(start_x + 2.0), track_rect.bottom()),
    );
    painter.rect_filled(active_rect, CornerRadius::same(5), pal.accent);

    // Drag handles
    let start_pos = Pos2::new(start_x, track_center_y);
    let end_pos = Pos2::new(end_x, track_center_y);

    let handle_radius = if response.hovered() || response.dragged() {
        9.5
    } else {
        8.5
    };

    painter.circle(
        start_pos,
        handle_radius,
        Color32::WHITE,
        Stroke::new(2.5_f32, pal.accent),
    );
    painter.circle(
        end_pos,
        handle_radius,
        pal.accent,
        Stroke::new(2.0_f32, pal.accent_text),
    );

    // Timestamp badges
    let start_label = format_timestamp(*start_sec);
    let end_label = format_timestamp(*end_sec);
    let font = FontId::proportional(11.0);
    let badge_bg = Color32::from_rgb(24, 27, 34);

    let close_together = (end_x - start_x) < 64.0;
    let start_badge_y = rect.top() + 11.0;
    let end_badge_y = if close_together {
        rect.bottom() - 10.0
    } else {
        rect.top() + 11.0
    };

    draw_badge(
        &painter,
        Pos2::new(start_x.clamp(track_left + 18.0, track_right - 18.0), start_badge_y),
        &start_label,
        &font,
        badge_bg,
        pal.accent,
    );
    draw_badge(
        &painter,
        Pos2::new(end_x.clamp(track_left + 18.0, track_right - 18.0), end_badge_y),
        &end_label,
        &font,
        badge_bg,
        pal.control_border,
    );

    if !close_together {
        painter.text(
            Pos2::new(track_left, rect.bottom() - 2.0),
            Align2::LEFT_BOTTOM,
            "00:00",
            FontId::proportional(10.5),
            pal.micro,
        );
        painter.text(
            Pos2::new(track_right, rect.bottom() - 2.0),
            Align2::RIGHT_BOTTOM,
            format_timestamp(total),
            FontId::proportional(10.5),
            pal.micro,
        );
    }

    // Numbered Most-Replayed Peak Pins on the heatmap
    let hover_pos = response.hover_pos();
    let hovered_peak = hover_pos.and_then(find_hovered_peak);
    if has_heatmap && !viral_peaks.is_empty() {
        let pin_font = FontId::proportional(9.5);
        for (i, peak) in viral_peaks.iter().enumerate() {
            let px = sec_to_x(peak.peak_sec);
            let py = wave_base_y - (peak.intensity.clamp(0.0, 1.0) as f32) * max_wave_h;
            let is_top = peak.rank == 1;
            let is_hov = hovered_peak == Some(i);
            let col = if is_top { pal.accent } else { STATUS_CYAN };
            let stem_col = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 150);

            painter.line_segment(
                [Pos2::new(px, py), Pos2::new(px, wave_base_y)],
                Stroke::new(1.2_f32, stem_col),
            );
            if is_top || is_hov {
                painter.circle_filled(
                    Pos2::new(px, py),
                    7.0,
                    Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 55),
                );
            }
            painter.circle(
                Pos2::new(px, py),
                if is_hov { 4.5 } else { 3.5 },
                col,
                Stroke::new(1.0_f32, Color32::from_rgb(15, 17, 22)),
            );

            let tag = format!("#{}", peak.rank);
            let tag_y = (py - 11.0).max(rect.top() + 8.0);
            let galley = painter.layout_no_wrap(tag, pin_font.clone(), Color32::from_rgb(14, 16, 20));
            let tag_size = galley.size() + Vec2::new(6.0, 2.0);
            let tag_rect = Rect::from_center_size(Pos2::new(px, tag_y), tag_size);
            painter.rect_filled(tag_rect, CornerRadius::same(4), col);
            painter.galley(tag_rect.min + Vec2::new(3.0, 1.0), galley, Color32::from_rgb(14, 16, 20));
        }
    }

    // Heatmap hover guide hairline
    if let Some(pos) = hover_pos {
        if has_heatmap && pos.y < track_rect.top() - 1.0 && pos.x >= track_left && pos.x <= track_right {
            painter.line_segment(
                [Pos2::new(pos.x, rect.top() + 18.0), Pos2::new(pos.x, wave_base_y)],
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 85)),
            );
        }
    }

    // Live Preview Playhead
    if let Some(ph_sec) = playhead_sec {
        if ph_sec >= 0.0 && ph_sec <= total {
            let ph_x = sec_to_x(ph_sec);
            painter.line_segment(
                [
                    Pos2::new(ph_x, track_rect.top() - 6.0),
                    Pos2::new(ph_x, track_rect.bottom() + 6.0),
                ],
                Stroke::new(2.0_f32, Color32::WHITE),
            );
            painter.circle_filled(Pos2::new(ph_x, track_rect.top() - 6.0), 3.2, Color32::WHITE);
        }
    }

    // Hover tooltip on heatmap / peak pins
    if let Some(pos) = hover_pos {
        if let Some(idx) = hovered_peak {
            let peak = &viral_peaks[idx];
            let pct = (peak.intensity * 100.0).round() as u32;
            response.on_hover_text(format!(
                "Puncak #{} Most Replayed · {} (Intensitas {pct}%)\nKlik untuk auto-posisi ke {} – {}",
                peak.rank,
                format_timestamp(peak.peak_sec),
                format_timestamp(peak.start_sec),
                format_timestamp(peak.end_sec),
            ));
        } else if has_heatmap && pos.y < track_rect.top() - 1.0 && pos.x >= track_left && pos.x <= track_right {
            let sec = x_to_sec(pos.x);
            let val = heatmap
                .iter()
                .min_by(|a, b| {
                    let da = ((a.start_time + a.end_time) * 0.5 - sec).abs();
                    let db = ((b.start_time + b.end_time) * 0.5 - sec).abs();
                    da.total_cmp(&db)
                })
                .map(|h| (h.value * 100.0).round() as u32)
                .unwrap_or(0);
            response.on_hover_text(format!(
                "Replay heatmap @ {}: {val}%",
                format_timestamp(sec)
            ));
        }
    }

    TimelineOutput {
        changed,
        active_scrub,
        clicked_peak_idx,
    }
}

fn draw_badge(
    painter: &egui::Painter,
    center: Pos2,
    text: &str,
    font: &FontId,
    bg: Color32,
    border: Color32,
) {
    let galley = painter.layout_no_wrap(text.to_string(), font.clone(), Color32::WHITE);
    let pad = Vec2::new(6.0, 2.0);
    let size = galley.size() + pad * 2.0;
    let rect = Rect::from_center_size(center, size);
    painter.rect(
        rect,
        CornerRadius::same(5),
        bg,
        Stroke::new(1.0_f32, border),
        egui::StrokeKind::Outside,
    );
    painter.galley(rect.min + pad, galley, Color32::WHITE);
}
