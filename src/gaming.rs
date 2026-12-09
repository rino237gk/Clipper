use crate::config::WebcamCorner;
use crate::tools::CREATE_NO_WINDOW;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Stdio;
use tokio::process::Command;

pub const GAMING_CAM_CMD_FILENAME: &str = "_clipper_gaming_cam.cmd";
pub const GAMING_AUTO_WEBCAM_VF: &str = "split[cam][game];[cam]sendcmd=f=_clipper_gaming_cam.cmd,crop@cam=w=iw*0.28:h=ih*0.32:x=0:y=ih*0.68,scale=1080:640:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:640[top];[game]scale=1080:1280:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:1280[bot];[top][bot]vstack";

const SAMPLE_W: usize = 160;
const SAMPLE_H: usize = 90;
const FRAME_BYTES: usize = SAMPLE_W * SAMPLE_H * 3;
const ANALYSIS_FPS: f64 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GamingCamKey {
    pub start_sec: f64,
    pub x_frac: f64,
    pub y_frac: f64,
}

/// YCbCr skin-tone predicate tuned to catch webcam faces reliably while rejecting saturated flat orange/red HUDs.
pub fn is_skin_rgb(r: u8, g: u8, b: u8) -> bool {
    let rf = f64::from(r);
    let gf = f64::from(g);
    let bf = f64::from(b);
    let y = 0.299 * rf + 0.587 * gf + 0.114 * bf;
    let cb = 128.0 - 0.168736 * rf - 0.331264 * gf + 0.5 * bf;
    let cr = 128.0 + 0.5 * rf - 0.418688 * gf - 0.081312 * bf;

    y > 42.0
        && (77.0..=127.0).contains(&cb)
        && (133.0..=174.0).contains(&cr)
        && r > g
        && r > b
        && (i32::from(r) - i32::from(g)) <= 95
}

fn rect_sum(sat: &[u64], stride: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> u64 {
    if x1 <= x0 || y1 <= y0 {
        return 0;
    }
    sat[y1 * stride + x1] + sat[y0 * stride + x0] - sat[y0 * stride + x1] - sat[y1 * stride + x0]
}

fn luma_at(rgb: &[u8], w: usize, x: usize, y: usize) -> i32 {
    let idx = (y * w + x) * 3;
    let r = i32::from(rgb[idx]);
    let g = i32::from(rgb[idx + 1]);
    let b = i32::from(rgb[idx + 2]);
    (299 * r + 587 * g + 114 * b) / 1000
}

fn border_contrast_score(rgb: &[u8], w: usize, h: usize, x: usize, y: usize, bw: usize, bh: usize) -> f64 {
    let mut sum = 0_i64;
    let mut count = 0_i64;

    if x >= 2 && x + 2 < w {
        for yy in (y..y + bh).step_by(3) {
            let d = (luma_at(rgb, w, x + 1, yy) - luma_at(rgb, w, x - 2, yy)).abs();
            sum += i64::from(d);
            count += 1;
        }
    }
    let rx = x + bw;
    if rx >= 2 && rx + 2 < w {
        for yy in (y..y + bh).step_by(3) {
            let d = (luma_at(rgb, w, rx - 2, yy) - luma_at(rgb, w, rx + 1, yy)).abs();
            sum += i64::from(d);
            count += 1;
        }
    }
    if y >= 2 && y + 2 < h {
        for xx in (x..x + bw).step_by(3) {
            let d = (luma_at(rgb, w, xx, y + 1) - luma_at(rgb, w, xx, y - 2)).abs();
            sum += i64::from(d);
            count += 1;
        }
    }
    let by = y + bh;
    if by >= 2 && by + 2 < h {
        for xx in (x..x + bw).step_by(3) {
            let d = (luma_at(rgb, w, xx, by - 2) - luma_at(rgb, w, xx, by + 1)).abs();
            sum += i64::from(d);
            count += 1;
        }
    }

    if count == 0 {
        0.0
    } else {
        sum as f64 / count as f64
    }
}

fn build_scan_coords(max_val: usize, step: usize) -> Vec<usize> {
    let mut coords: Vec<usize> = (0..=max_val).step_by(step.max(1)).collect();
    if coords.last().copied() != Some(max_val) {
        coords.push(max_val);
    }
    coords
}

fn spatial_overlay_prior(xf: f64, yf: f64, core_skin: f64) -> f64 {
    if core_skin > 0.65 {
        return 1.0;
    }
    let dx = xf - 0.50;
    let dy = yf - 0.42;
    let d2 = (dx * dx) / 0.06 + (dy * dy) / 0.05;
    (1.0 - 0.35 * (-d2).exp()).clamp(0.65, 1.0)
}

/// Multi-frame temporal-persistence streamer overlay detector:
/// finds regions that keep persistent human skin + stable overlay pixels across changing game scenes
/// (even for green-screen streamers like Windah Basudara), while down-weighting dead-center game
/// characters, frozen static logos/minimaps, and transient world scenery.
pub fn detect_webcam_box_temporal(frames: &[&[u8]], w: usize, h: usize) -> Option<(f64, f64, f64)> {
    if frames.is_empty() || w < 24 || h < 20 {
        return None;
    }
    if frames.len() == 1 {
        return detect_webcam_center_rgb(frames[0], None, w, h);
    }

    let n = frames.len();
    let expected_bytes = w * h * 3;
    if frames.iter().any(|f| f.len() < expected_bytes) {
        return None;
    }

    let npix = w * h;
    let stride = w + 1;
    let far_step = (n / 3).max(1);

    let mut skin_sat = vec![0_u64; stride * (h + 1)];
    let mut stability_sat = vec![0_u64; stride * (h + 1)];
    let mut short_diff_sat = vec![0_u64; stride * (h + 1)];

    for y in 0..h {
        let mut row_skin = 0_u64;
        let mut row_stab = 0_u64;
        let mut row_sdiff = 0_u64;
        for x in 0..w {
            let p = y * w + x;
            let idx = p * 3;

            let mut skin_cnt = 0_u64;
            let mut far_sum = 0_u64;
            let mut short_sum = 0_u64;

            for t in 0..n {
                let cur = frames[t];
                let r = cur[idx];
                let g = cur[idx + 1];
                let b = cur[idx + 2];
                if is_skin_rgb(r, g, b) {
                    skin_cnt += 1;
                }

                let far = frames[(t + far_step) % n];
                let df = u64::from(r.abs_diff(far[idx]))
                    + u64::from(g.abs_diff(far[idx + 1]))
                    + u64::from(b.abs_diff(far[idx + 2]));
                far_sum += df / 3;

                if t + 1 < n {
                    let nxt = frames[t + 1];
                    let ds = u64::from(r.abs_diff(nxt[idx]))
                        + u64::from(g.abs_diff(nxt[idx + 1]))
                        + u64::from(b.abs_diff(nxt[idx + 2]));
                    short_sum += ds / 3;
                }
            }

            // Store values scaled x1000 cleanly inside u64 SATs
            let skin_freq_milli = (skin_cnt * 1000) / (n as u64);
            let mean_far = far_sum as f64 / (n as f64);
            let stab_milli = ((1.0 - mean_far / 85.0).clamp(0.0, 1.0) * 1000.0).round() as u64;
            let sdiff_milli = ((short_sum * 1000) / ((n - 1).max(1) as u64)).min(255_000);

            row_skin += skin_freq_milli;
            row_stab += stab_milli;
            row_sdiff += sdiff_milli;

            let dst = (y + 1) * stride + (x + 1);
            skin_sat[dst] = skin_sat[y * stride + (x + 1)] + row_skin;
            stability_sat[dst] = stability_sat[y * stride + (x + 1)] + row_stab;
            short_diff_sat[dst] = short_diff_sat[y * stride + (x + 1)] + row_sdiff;
        }
    }

    let _ = npix;
    let bw = ((w as f64) * 0.28).round().max(12.0) as usize;
    let bh = ((h as f64) * 0.32).round().max(10.0) as usize;
    let max_x = w.saturating_sub(bw);
    let max_y = h.saturating_sub(bh);

    let xs = build_scan_coords(max_x, 4);
    let ys = build_scan_coords(max_y, 4);

    let mut best_score = 0.0_f64;
    let mut best_xy = (0_usize, 0_usize);

    for &y in &ys {
        for &x in &xs {
            let cx0 = x + (bw * 20) / 100;
            let cx1 = (x + (bw * 80) / 100).max(cx0 + 1);
            let cy0 = y + (bh * 10) / 100;
            let cy1 = (y + (bh * 78) / 100).max(cy0 + 1);
            let core_area = ((cx1 - cx0) * (cy1 - cy0)).max(1) as f64;
            let core_skin_freq =
                (rect_sum(&skin_sat, stride, cx0, cy0, cx1, cy1) as f64) / (core_area * 1000.0);

            if core_skin_freq < 0.035 {
                continue;
            }

            let ox0 = x.saturating_sub(8);
            let oy0 = y.saturating_sub(8);
            let ox1 = (x + bw + 8).min(w);
            let oy1 = (y + bh + 8).min(h);
            let box_skin_cnt = rect_sum(&skin_sat, stride, x, y, x + bw, y + bh);
            let outer_total_cnt = rect_sum(&skin_sat, stride, ox0, oy0, ox1, oy1);
            let outer_ring_area = ((ox1 - ox0) * (oy1 - oy0)).saturating_sub(bw * bh);
            let outer_skin_freq = if outer_ring_area > 0 {
                (outer_total_cnt.saturating_sub(box_skin_cnt) as f64)
                    / (outer_ring_area as f64 * 1000.0)
            } else {
                0.0
            };

            let skin_contrast = (core_skin_freq - outer_skin_freq * 0.70).max(0.0);

            let persistence_score = if core_skin_freq > 0.75 {
                (1.0 - core_skin_freq).max(0.0) * 0.35
            } else if core_skin_freq <= 0.24 {
                (core_skin_freq / 0.24).powf(1.5)
            } else {
                (1.0 - ((core_skin_freq - 0.24) / 0.65) * 0.5).max(0.25)
            };

            let box_area = (bw * bh).max(1) as f64;
            let overlay_stability =
                (rect_sum(&stability_sat, stride, x, y, x + bw, y + bh) as f64)
                    / (box_area * 1000.0);
            let mean_short_diff =
                (rect_sum(&short_diff_sat, stride, x, y, x + bw, y + bh) as f64)
                    / (box_area * 1000.0);

            let hud_factor = if n >= 4 && mean_short_diff < 1.2 {
                0.35
            } else {
                1.0
            };

            let xf = if max_x == 0 {
                0.0
            } else {
                x as f64 / max_x as f64
            };
            let yf = if max_y == 0 {
                0.0
            } else {
                y as f64 / max_y as f64
            };
            let prior = spatial_overlay_prior(xf, yf, core_skin_freq);

            let total = (persistence_score * 3.0 + skin_contrast * 3.2 + overlay_stability * 1.4)
                * hud_factor
                * prior;
            if total > best_score {
                best_score = total;
                best_xy = (x, y);
            }
        }
    }

    if best_score < 0.15 {
        None
    } else {
        let xf = if max_x == 0 {
            0.0
        } else {
            (best_xy.0 as f64 / max_x as f64).clamp(0.0, 1.0)
        };
        let yf = if max_y == 0 {
            0.0
        } else {
            (best_xy.1 as f64 / max_y as f64).clamp(0.0, 1.0)
        };
        Some((xf, yf, best_score))
    }
}

/// Scans a single frame to locate the streamer's webcam face box (used when only 1 thumbnail is loaded yet).
/// Penalizes dead-center protagonist zones when edge/corner face candidates exist.
pub fn detect_webcam_center_rgb(
    rgb: &[u8],
    prev_rgb: Option<&[u8]>,
    w: usize,
    h: usize,
) -> Option<(f64, f64, f64)> {
    if w < 24 || h < 20 || rgb.len() < w * h * 3 {
        return None;
    }

    let stride = w + 1;
    let mut skin_sat = vec![0_u64; stride * (h + 1)];
    let mut motion_sat = prev_rgb
        .filter(|p| p.len() >= w * h * 3)
        .map(|_| vec![0_u64; stride * (h + 1)]);

    let mut global_skin = 0_u64;
    for y in 0..h {
        let mut row_skin = 0_u64;
        let mut row_mot = 0_u64;
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let s = u64::from(is_skin_rgb(rgb[idx], rgb[idx + 1], rgb[idx + 2]));
            row_skin += s;
            global_skin += s;
            let dst = (y + 1) * stride + (x + 1);
            skin_sat[dst] = skin_sat[y * stride + (x + 1)] + row_skin;

            if let (Some(prev), Some(ref mut m_sat)) = (prev_rgb, motion_sat.as_mut()) {
                let m = u64::from(rgb[idx].abs_diff(prev[idx]))
                    + u64::from(rgb[idx + 1].abs_diff(prev[idx + 1]))
                    + u64::from(rgb[idx + 2].abs_diff(prev[idx + 2]));
                row_mot += m;
                m_sat[dst] = m_sat[y * stride + (x + 1)] + row_mot;
            }
        }
    }

    let global_skin_ratio = global_skin as f64 / (w * h) as f64;
    let min_contrast = if global_skin_ratio > 0.50 { 0.08 } else { 0.0 };

    let bw = ((w as f64) * 0.28).round().max(12.0) as usize;
    let bh = ((h as f64) * 0.32).round().max(10.0) as usize;
    let max_x = w.saturating_sub(bw);
    let max_y = h.saturating_sub(bh);

    let xs = build_scan_coords(max_x, 4);
    let ys = build_scan_coords(max_y, 4);

    let mut best_score = 0.0_f64;
    let mut best_xy = (0_usize, 0_usize);

    for &y in &ys {
        for &x in &xs {
            let cx0 = x + (bw * 20) / 100;
            let cx1 = (x + (bw * 80) / 100).max(cx0 + 1);
            let cy0 = y + (bh * 10) / 100;
            let cy1 = (y + (bh * 78) / 100).max(cy0 + 1);
            let core_area = ((cx1 - cx0) * (cy1 - cy0)).max(1) as f64;
            let core_skin = rect_sum(&skin_sat, stride, cx0, cy0, cx1, cy1) as f64 / core_area;

            if core_skin < 0.03 {
                continue;
            }

            let ox0 = x.saturating_sub(8);
            let oy0 = y.saturating_sub(8);
            let ox1 = (x + bw + 8).min(w);
            let oy1 = (y + bh + 8).min(h);
            let box_skin_cnt = rect_sum(&skin_sat, stride, x, y, x + bw, y + bh);
            let outer_total_cnt = rect_sum(&skin_sat, stride, ox0, oy0, ox1, oy1);
            let outer_ring_area = ((ox1 - ox0) * (oy1 - oy0)).saturating_sub(bw * bh);
            let outer_skin = if outer_ring_area > 0 {
                outer_total_cnt.saturating_sub(box_skin_cnt) as f64 / outer_ring_area as f64
            } else {
                0.0
            };

            let contrast = (core_skin - outer_skin * 0.75).max(0.0);
            if contrast < min_contrast {
                continue;
            }

            let face_score = if core_skin > 0.72 {
                (1.0 - core_skin).max(0.0) * 0.4
            } else if core_skin <= 0.24 {
                core_skin / 0.24
            } else {
                (1.0 - (core_skin - 0.24) / 0.50).max(0.2)
            };

            let b_score = border_contrast_score(rgb, w, h, x, y, bw, bh).min(60.0);
            let m_score = if let Some(ref m_sat) = motion_sat {
                let box_area = (bw * bh).max(1) as f64;
                (rect_sum(m_sat, stride, x, y, x + bw, y + bh) as f64 / box_area).min(45.0)
            } else {
                0.0
            };

            let xf = if max_x == 0 {
                0.0
            } else {
                x as f64 / max_x as f64
            };
            let yf = if max_y == 0 {
                0.0
            } else {
                y as f64 / max_y as f64
            };
            let prior = spatial_overlay_prior(xf, yf, core_skin);

            let total = (face_score * 2.2 + contrast * 2.5 + b_score * 0.015 + m_score * 0.012)
                * prior;
            if total > best_score {
                best_score = total;
                best_xy = (x, y);
            }
        }
    }

    if best_score < 0.08 {
        None
    } else {
        let x_frac = if max_x == 0 {
            0.0
        } else {
            (best_xy.0 as f64 / max_x as f64).clamp(0.0, 1.0)
        };
        let y_frac = if max_y == 0 {
            0.0
        } else {
            (best_xy.1 as f64 / max_y as f64).clamp(0.0, 1.0)
        };
        Some((x_frac, y_frac, best_score))
    }
}

fn downsample_rgba_region_to_rgb(
    rgba: &[u8],
    img_w: usize,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    dw: usize,
    dh: usize,
) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(dw * dh * 3);
    for dy in 0..dh {
        let sy = y0 + (dy * rh) / dh;
        for dx in 0..dw {
            let sx = x0 + (dx * rw) / dw;
            let idx = (sy * img_w + sx) * 4;
            rgb.push(rgba[idx]);
            rgb.push(rgba[idx + 1]);
            rgb.push(rgba[idx + 2]);
        }
    }
    rgb
}

fn frac_to_webcam_uv(xf: f64, yf: f64) -> (f32, f32, f32, f32) {
    let u0 = ((xf as f32) * (1.0 - 0.28)).clamp(0.0, 0.72);
    let v0 = ((yf as f32) * (1.0 - 0.32)).clamp(0.0, 0.68);
    (u0, v0, u0 + 0.28, v0 + 0.32)
}

/// Detects the webcam box UV `(u0, v0, u1, v1)` on a single loaded RGBA thumbnail.
pub fn detect_webcam_uv_in_rgba(
    rgba: &[u8],
    img_w: usize,
    img_h: usize,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
) -> (f32, f32, f32, f32) {
    if rw < 16 || rh < 12 || x0 + rw > img_w || y0 + rh > img_h || rgba.len() < img_w * img_h * 4
    {
        return WebcamCorner::BottomLeft.uv_rect();
    }

    let (dw, dh) = (120_usize, 68_usize);
    let rgb = downsample_rgba_region_to_rgb(rgba, img_w, x0, y0, rw, rh, dw, dh);
    if let Some((xf, yf, _)) = detect_webcam_center_rgb(&rgb, None, dw, dh) {
        frac_to_webcam_uv(xf, yf)
    } else {
        WebcamCorner::BottomLeft.uv_rect()
    }
}

/// Evaluates up to 25 evenly spaced tiles in a loaded YouTube storyboard sprite sheet using
/// multi-frame temporal persistence so live UI previews lock onto the streamer's webcam rather than game characters!
#[allow(clippy::too_many_arguments)]
pub fn detect_webcam_uv_in_storyboard_sheet(
    rgba: &[u8],
    sheet_w: usize,
    sheet_h: usize,
    tile_w: usize,
    tile_h: usize,
    cols: usize,
    rows: usize,
) -> (f32, f32, f32, f32) {
    if tile_w < 16 || tile_h < 12 || cols == 0 || rows == 0 || rgba.len() < sheet_w * sheet_h * 4 {
        return WebcamCorner::BottomLeft.uv_rect();
    }

    let (dw, dh) = (96_usize, 54_usize);
    let mut tile_rgbs: Vec<Vec<u8>> = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let x0 = c * tile_w;
            let y0 = r * tile_h;
            if x0 + tile_w <= sheet_w && y0 + tile_h <= sheet_h {
                let rgb = downsample_rgba_region_to_rgb(rgba, sheet_w, x0, y0, tile_w, tile_h, dw, dh);
                // Skip pure-black unpopulated storyboard tail tiles
                let luma_sum: u64 = rgb.iter().take(600).map(|&b| u64::from(b)).sum();
                if luma_sum > 2500 {
                    tile_rgbs.push(rgb);
                }
            }
            if tile_rgbs.len() >= 25 {
                break;
            }
        }
        if tile_rgbs.len() >= 25 {
            break;
        }
    }

    if tile_rgbs.is_empty() {
        return WebcamCorner::BottomLeft.uv_rect();
    }
    let refs: Vec<&[u8]> = tile_rgbs.iter().map(Vec::as_slice).collect();
    if let Some((xf, yf, _)) = detect_webcam_box_temporal(&refs, dw, dh) {
        frac_to_webcam_uv(xf, yf)
    } else {
        WebcamCorner::BottomLeft.uv_rect()
    }
}

/// Converts per-window/frame `(x_frac, y_frac, score)` detections into rock-steady keyframes,
/// switching only when a new candidate position beats the current one cleanly and stays consistent.
pub fn compute_gaming_cam_keyframes(
    samples: &[Option<(f64, f64, f64)>],
    fps: f64,
    hold_secs: f64,
) -> Vec<GamingCamKey> {
    let dt = if fps > 0.0 { 1.0 / fps } else { 2.0 };
    let hold_steps = ((hold_secs * fps.max(0.25)).round() as usize).max(2);

    let mut iter_valid = samples.iter().flatten();
    let (mut cur_x, mut cur_y, mut cur_score) = if let Some(&(fx, fy, fs)) = iter_valid.next() {
        let mut cluster = vec![(fx, fy, fs)];
        for &(nx, ny, ns) in iter_valid.take(3) {
            let d = ((nx - fx).powi(2) + (ny - fy).powi(2)).sqrt();
            if d <= 0.25 {
                cluster.push((nx, ny, ns));
            } else {
                break;
            }
        }
        let mut xs: Vec<f64> = cluster.iter().map(|v| v.0).collect();
        let mut ys: Vec<f64> = cluster.iter().map(|v| v.1).collect();
        let mut ss: Vec<f64> = cluster.iter().map(|v| v.2).collect();
        xs.sort_by(|a, b| a.total_cmp(b));
        ys.sort_by(|a, b| a.total_cmp(b));
        ss.sort_by(|a, b| a.total_cmp(b));
        (xs[xs.len() / 2], ys[ys.len() / 2], ss[ss.len() / 2])
    } else {
        (0.0, 1.0, 0.2)
    };

    let mut keys = vec![GamingCamKey {
        start_sec: 0.0,
        x_frac: cur_x,
        y_frac: cur_y,
    }];

    let mut cand_pos: Option<(f64, f64, f64)> = None;
    let mut cand_streak = 0_usize;
    let mut cand_start_idx = 0_usize;

    for (i, sample) in samples.iter().enumerate() {
        let Some((nx, ny, nscore)) = *sample else {
            cand_pos = None;
            cand_streak = 0;
            continue;
        };

        let dist_cur = ((nx - cur_x).powi(2) + (ny - cur_y).powi(2)).sqrt();
        if dist_cur <= 0.16 {
            cur_score = cur_score * 0.7 + nscore * 0.3;
            cand_pos = None;
            cand_streak = 0;
            continue;
        }

        // Ignore transient weak spikes against an established streamer overlay
        if nscore < cur_score * 1.10 && nscore < 1.2 {
            cand_pos = None;
            cand_streak = 0;
            continue;
        }

        if let Some((cx, cy, cs)) = cand_pos {
            let dist_cand = ((nx - cx).powi(2) + (ny - cy).powi(2)).sqrt();
            if dist_cand <= 0.16 {
                cand_streak += 1;
                cand_pos = Some((cx * 0.6 + nx * 0.4, cy * 0.6 + ny * 0.4, cs.max(nscore)));
            } else {
                cand_pos = Some((nx, ny, nscore));
                cand_streak = 1;
                cand_start_idx = i;
            }
        } else {
            cand_pos = Some((nx, ny, nscore));
            cand_streak = 1;
            cand_start_idx = i;
        }

        if cand_streak >= hold_steps {
            if let Some((fx, fy, fs)) = cand_pos {
                cur_x = fx;
                cur_y = fy;
                cur_score = fs;
                keys.push(GamingCamKey {
                    start_sec: (cand_start_idx as f64) * dt,
                    x_frac: cur_x,
                    y_frac: cur_y,
                });
                cand_pos = None;
                cand_streak = 0;
            }
        }
    }

    keys
}

/// Generates the FFmpeg `sendcmd` script updating `crop@cam`'s `x` and `y` expressions across time.
pub fn format_gaming_sendcmd_script(keys: &[GamingCamKey]) -> String {
    let mut out = String::new();
    let list = if keys.is_empty() {
        vec![GamingCamKey {
            start_sec: 0.0,
            x_frac: 0.0,
            y_frac: 1.0,
        }]
    } else {
        keys.to_vec()
    };

    for k in list {
        let t = k.start_sec.max(0.0);
        let xf = k.x_frac.clamp(0.0, 1.0);
        let yf = k.y_frac.clamp(0.0, 1.0);
        let _ = writeln!(out, "{t:.3} [enter] crop@cam x (iw-ow)*{xf:.3};");
        let _ = writeln!(out, "{t:.3} [enter] crop@cam y (ih-oh)*{yf:.3};");
    }
    out
}

/// Decodes video frames at `160x90 @ 2fps` via FFmpeg and locates the persistent streamer
/// webcam overlay using temporal persistence across whole clips / 8s sliding windows.
pub async fn analyze_gaming_webcam(
    ffmpeg_path: &Path,
    video_path: &Path,
    clip_range: Option<(f64, f64)>,
) -> Result<Vec<GamingCamKey>, String> {
    let mut cmd = Command::new(ffmpeg_path);
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    if let Some((start, dur)) = clip_range {
        cmd.args([
            "-ss",
            &format!("{:.3}", start.max(0.0)),
            "-t",
            &format!("{:.3}", dur.max(0.1)),
        ]);
    }
    cmd.arg("-i")
        .arg(video_path)
        .args([
            "-vf",
            "fps=2,scale=160:90:flags=fast_bilinear",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = cmd
        .output()
        .await
        .map_err(|e| format!("Gagal menjalankan analisis webcam gaming: {e}"))?;

    if !output.status.success() {
        return Err("FFmpeg gagal membaca frame analisis gaming.".to_string());
    }

    let raw = output.stdout;
    if raw.len() < FRAME_BYTES {
        return Ok(vec![GamingCamKey {
            start_sec: 0.0,
            x_frac: 0.0,
            y_frac: 1.0,
        }]);
    }

    let frame_count = (raw.len() / FRAME_BYTES).min(600);
    let frames: Vec<&[u8]> = (0..frame_count)
        .map(|i| &raw[i * FRAME_BYTES..(i + 1) * FRAME_BYTES])
        .collect();

    // Short clips (<= 12s): evaluate full clip in one temporal pass to lock onto streamer rock-steadily
    if frame_count <= 24 {
        if let Some((xf, yf, _)) = detect_webcam_box_temporal(&frames, SAMPLE_W, SAMPLE_H) {
            return Ok(vec![GamingCamKey {
                start_sec: 0.0,
                x_frac: xf,
                y_frac: yf,
            }]);
        }
        return Ok(vec![GamingCamKey {
            start_sec: 0.0,
            x_frac: 0.0,
            y_frac: 1.0,
        }]);
    }

    // Longer clips: sliding 8-second temporal windows (16 frames, step 4 = 2s per window)
    let win_len = 16_usize;
    let step = 4_usize;
    let mut window_samples: Vec<Option<(f64, f64, f64)>> = Vec::new();
    let mut idx = 0_usize;
    while idx < frame_count {
        let end = (idx + win_len).min(frame_count);
        let slice_start = if end - idx < 8 {
            end.saturating_sub(win_len)
        } else {
            idx
        };
        let res = detect_webcam_box_temporal(&frames[slice_start..end], SAMPLE_W, SAMPLE_H);
        window_samples.push(res);
        idx += step;
    }

    let win_fps = ANALYSIS_FPS / (step as f64); // 0.5 windows/sec (1 window = 2s)
    Ok(compute_gaming_cam_keyframes(&window_samples, win_fps, 4.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paint_face_box(rgb: &mut [u8], w: usize, h: usize, cx_frac: f64, cy_frac: f64, border: bool) {
        let bw = (w as f64 * 0.22) as usize;
        let bh = (h as f64 * 0.24) as usize;
        let x0 = ((w - bw) as f64 * cx_frac).round() as usize;
        let y0 = ((h - bh) as f64 * cy_frac).round() as usize;

        for y in y0..(y0 + bh).min(h) {
            for x in x0..(x0 + bw).min(w) {
                let idx = (y * w + x) * 3;
                if border && (x == x0 || x + 1 == x0 + bw || y == y0 || y + 1 == y0 + bh) {
                    rgb[idx] = 240;
                    rgb[idx + 1] = 240;
                    rgb[idx + 2] = 240;
                } else {
                    let dx = (x as f64 - (x0 as f64 + bw as f64 * 0.5)) / (bw as f64 * 0.35);
                    let dy = (y as f64 - (y0 as f64 + bh as f64 * 0.45)) / (bh as f64 * 0.35);
                    if dx * dx + dy * dy <= 1.0 {
                        rgb[idx] = 212;
                        rgb[idx + 1] = 160;
                        rgb[idx + 2] = 128;
                    } else if border {
                        rgb[idx] = 35;
                        rgb[idx + 1] = 40;
                        rgb[idx + 2] = 55;
                    }
                }
            }
        }
    }

    #[test]
    fn test_detect_webcam_center_and_corners() {
        let (w, h) = (160, 90);
        let base: Vec<u8> = [22_u8, 45_u8, 70_u8].repeat(w * h);

        // 1. Face placed right in the middle with nothing on edges -> still detected
        let mut center_frame = base.clone();
        paint_face_box(&mut center_frame, w, h, 0.5, 0.5, true);
        let (xf, yf, _) = detect_webcam_center_rgb(&center_frame, None, w, h)
            .expect("should detect webcam in center");
        assert!((xf - 0.5).abs() < 0.18, "expected x near 0.5, got {xf}");
        assert!((yf - 0.5).abs() < 0.18, "expected y near 0.5, got {yf}");

        // 2. Face placed at top-right corner
        let mut tr_frame = base;
        paint_face_box(&mut tr_frame, w, h, 0.96, 0.04, true);
        let (xf2, yf2, _) = detect_webcam_center_rgb(&tr_frame, None, w, h)
            .expect("should detect webcam in top-right");
        assert!(xf2 > 0.72, "expected x on right, got {xf2}");
        assert!(yf2 < 0.25, "expected y near top, got {yf2}");
    }

    #[test]
    fn test_temporal_detector_ignores_moving_game_character_and_locks_streamer() {
        let (w, h) = (160, 90);
        let mut owned_frames: Vec<Vec<u8>> = Vec::new();

        for t in 0..10 {
            // Changing game scenes (grass, sky, car, dark interior)
            let bg_r = ((t * 43 + 30) % 180) as u8;
            let bg_g = ((t * 67 + 40) % 190) as u8;
            let bg_b = ((t * 29 + 50) % 200) as u8;
            let mut frame = [bg_r, bg_g, bg_b].repeat(w * h);

            // Moving game protagonist / skin-toned object around dead-center (like GTA 6 Jason)
            let char_x = 0.35 + ((t % 3) as f64) * 0.12;
            let char_y = 0.25 + ((t % 2) as f64) * 0.18;
            paint_face_box(&mut frame, w, h, char_x, char_y, false);

            // Persistent green-screen streamer (NO border, like Windah Basudara on right-middle)
            paint_face_box(&mut frame, w, h, 0.94, 0.62, false);
            owned_frames.push(frame);
        }

        let refs: Vec<&[u8]> = owned_frames.iter().map(Vec::as_slice).collect();
        let (xf, yf, _) = detect_webcam_box_temporal(&refs, w, h)
            .expect("should lock onto persistent streamer overlay");
        assert!(
            xf > 0.72 && yf > 0.40,
            "should lock onto right-middle streamer rather than center game character, got ({xf:.2}, {yf:.2})"
        );
    }

    #[test]
    fn test_compute_gaming_cam_keyframes_tracks_webcam_move() {
        // 4s at bottom-left, then 6s at center-right
        let samples = vec![
            Some((0.02, 0.96, 2.0)),
            Some((0.03, 0.95, 2.1)),
            Some((0.68, 0.48, 2.5)),
            Some((0.70, 0.50, 2.6)),
            Some((0.69, 0.49, 2.5)),
        ];
        let keys = compute_gaming_cam_keyframes(&samples, 0.5, 4.0);
        assert_eq!(keys.len(), 2);
        assert!((keys[0].x_frac - 0.025).abs() < 0.05);
        assert!((keys[1].start_sec - 4.0).abs() < 0.05);
        assert!(keys[1].x_frac > 0.60 && keys[1].y_frac < 0.60);

        let script = format_gaming_sendcmd_script(&keys);
        assert!(script.contains("crop@cam x (iw-ow)*"));
        assert!(script.contains("crop@cam y (ih-oh)*"));
    }
}
