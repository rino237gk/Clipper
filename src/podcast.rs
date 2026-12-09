use crate::tools::CREATE_NO_WINDOW;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Stdio;
use tokio::process::Command;

pub const CAM_CMD_FILENAME: &str = "_clipper_cam.cmd";
pub const PODCAST_AUTO_SPEAKER_VF: &str =
    "sendcmd=f=_clipper_cam.cmd,crop=w=min(iw\\,ih*9/16):h=min(ih\\,iw*16/9):x=(iw-ow)*0.5,scale=1080:1920:flags=bilinear";

const SAMPLE_W: usize = 160;
const SAMPLE_H: usize = 90;
const FRAME_BYTES: usize = SAMPLE_W * SAMPLE_H;
const ANALYSIS_FPS: f64 = 5.0;
const SCENE_CUT_DIFF_THRESHOLD: f64 = 18.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShotLayout {
    #[default]
    SoloCenter,
    SoloLeft,
    SoloRight,
    WideTwoPerson,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraZone {
    Left,
    Center,
    Right,
}

impl CameraZone {
    pub fn x_frac(self) -> f64 {
        match self {
            CameraZone::Left => 0.14,
            CameraZone::Center => 0.50,
            CameraZone::Right => 0.86,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoneMotion {
    pub left: f64,
    pub center: f64,
    pub right: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoneEdge {
    pub left: f64,
    pub center: f64,
    pub gap: f64,
    pub right: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraCut {
    pub start_sec: f64,
    pub zone: CameraZone,
}

/// Computes horizontal edge detail density across Left, Center, upper-middle Gap, and Right regions.
pub fn compute_gray_zone_edge(frame: &[u8], w: usize, h: usize) -> ZoneEdge {
    if w < 16 || h < 16 || frame.len() < w * h {
        return ZoneEdge {
            left: 0.0,
            center: 0.0,
            gap: 0.0,
            right: 0.0,
        };
    }

    let y0 = (h * 13) / 100;
    let y1 = ((h * 84) / 100).min(h - 1);
    let gap_y0 = (h * 15) / 100;
    let gap_y1 = ((h * 69) / 100).min(h - 1);

    let lx0 = (w * 5) / 100;
    let lx1 = ((w * 325) / 1000).min(w - 1);
    let cx0 = (w * 35) / 100;
    let cx1 = ((w * 65) / 100).min(w - 1);
    let gx0 = (w * 412) / 1000;
    let gx1 = ((w * 588) / 1000).min(w - 1);
    let rx0 = (w * 675) / 1000;
    let rx1 = ((w * 95) / 100).min(w - 1);

    let (mut ls, mut ln) = (0_u64, 0_u64);
    let (mut cs, mut cn) = (0_u64, 0_u64);
    let (mut gs, mut gn) = (0_u64, 0_u64);
    let (mut rs, mut rn) = (0_u64, 0_u64);

    for y in y0..y1 {
        let row = y * w;
        let next_row = (y + 1) * w;
        for x in 0..(w - 1) {
            let cur = frame[row + x];
            let g = u64::from(frame[row + x + 1].abs_diff(cur))
                + u64::from(frame[next_row + x].abs_diff(cur));
            if (lx0..lx1).contains(&x) {
                ls += g;
                ln += 1;
            }
            if (cx0..cx1).contains(&x) {
                cs += g;
                cn += 1;
            }
            if (gap_y0..gap_y1).contains(&y) && (gx0..gx1).contains(&x) {
                gs += g;
                gn += 1;
            }
            if (rx0..rx1).contains(&x) {
                rs += g;
                rn += 1;
            }
        }
    }

    ZoneEdge {
        left: (ls as f64) / (ln.max(1) as f64),
        center: (cs as f64) / (cn.max(1) as f64),
        gap: (gs as f64) / (gn.max(1) as f64),
        right: (rs as f64) / (rn.max(1) as f64),
    }
}

/// Classifies whether a shot is a centered solo close-up, left solo, right solo, or a 2-person wide shot.
pub fn classify_shot_layout(edge: ZoneEdge, motion: Option<ZoneMotion>) -> ShotLayout {
    if edge.left.min(edge.right) > edge.gap * 1.55 + 1.8
        && edge.center < edge.left.max(edge.right) * 1.20
    {
        return ShotLayout::WideTwoPerson;
    }
    if edge.left > edge.right * 2.4 + 3.5 && edge.left > edge.center * 1.15 {
        return ShotLayout::SoloLeft;
    }
    if edge.right > edge.left * 2.4 + 3.5 && edge.right > edge.center * 1.15 {
        return ShotLayout::SoloRight;
    }
    if edge.center > edge.left.max(edge.right) * 1.10
        || edge.gap > edge.left.min(edge.right) * 1.25 + 1.5
    {
        return ShotLayout::SoloCenter;
    }
    if let Some(m) = motion {
        if m.center > m.left * 1.20 && m.center > m.right * 1.20 {
            return ShotLayout::SoloCenter;
        }
        if m.left > 0.5 && m.right > 0.5 {
            return ShotLayout::WideTwoPerson;
        }
    }
    ShotLayout::SoloCenter
}

/// Fast one-shot classifier for an RGBA sub-region (used on thumbnails and storyboard tiles on load).
pub fn classify_rgba_region_layout(
    rgba: &[u8],
    img_w: usize,
    img_h: usize,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
) -> ShotLayout {
    if img_w == 0 || img_h == 0 || rw < 8 || rh < 8 || rgba.len() < img_w * img_h * 4 {
        return ShotLayout::SoloCenter;
    }

    const GW: usize = 80;
    const GH: usize = 45;
    let mut gray = vec![0_u8; GW * GH];

    for gy in 0..GH {
        let sy = (y0 + (gy * rh) / GH).min(img_h - 1);
        for gx in 0..GW {
            let sx = (x0 + (gx * rw) / GW).min(img_w - 1);
            let off = (sy * img_w + sx) * 4;
            let r = u32::from(rgba[off]);
            let g = u32::from(rgba[off + 1]);
            let b = u32::from(rgba[off + 2]);
            gray[gy * GW + gx] = ((r * 77 + g * 150 + b * 29) >> 8) as u8;
        }
    }

    let edge = compute_gray_zone_edge(&gray, GW, GH);
    classify_shot_layout(edge, None)
}

/// Decodes a video at low-res grayscale (160x90 @ 5fps) via FFmpeg, splits camera scene cuts,
/// classifies solo vs 2-person wide shots, and tracks left/right speakers inside wide shots.
pub async fn analyze_podcast_speakers(
    ffmpeg_path: &Path,
    video_path: &Path,
    clip_range: Option<(f64, f64)>,
) -> Result<Vec<CameraCut>, String> {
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
            "fps=5,scale=160:90:flags=fast_bilinear",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = cmd
        .output()
        .await
        .map_err(|e| format!("Gagal menganalisis pembicara podcast: {e}"))?;

    if !output.status.success() || output.stdout.len() < FRAME_BYTES * 2 {
        return Err("Data frame tidak cukup untuk analisis kamera podcast.".to_string());
    }

    let raw = output.stdout;
    tokio::task::spawn_blocking(move || {
        let frame_count = raw.len() / FRAME_BYTES;
        let mut edges = Vec::with_capacity(frame_count);
        let mut motions = Vec::with_capacity(frame_count);
        let mut global_diffs = Vec::with_capacity(frame_count);

        for idx in 0..frame_count {
            let curr = &raw[idx * FRAME_BYTES..(idx + 1) * FRAME_BYTES];
            edges.push(compute_gray_zone_edge(curr, SAMPLE_W, SAMPLE_H));

            if idx == 0 {
                motions.push(ZoneMotion {
                    left: 0.0,
                    center: 0.0,
                    right: 0.0,
                });
                global_diffs.push(0.0);
                continue;
            }

            let prev = &raw[(idx - 1) * FRAME_BYTES..idx * FRAME_BYTES];
            let mut sum_global = 0_u64;
            let mut left_sum = 0.0_f64;
            let mut center_sum = 0.0_f64;
            let mut right_sum = 0.0_f64;
            let mut left_n = 0_u64;
            let mut center_n = 0_u64;
            let mut right_n = 0_u64;

            for y in 12..78 {
                let row = y * SAMPLE_W;
                for x in 0..SAMPLE_W {
                    let diff = prev[row + x].abs_diff(curr[row + x]);
                    sum_global += u64::from(diff);
                    let score = if diff >= 6 { f64::from(diff) } else { 0.0 };

                    if (6..72).contains(&x) {
                        left_sum += score;
                        left_n += 1;
                    }
                    if (48..112).contains(&x) {
                        center_sum += score;
                        center_n += 1;
                    }
                    if (88..154).contains(&x) {
                        right_sum += score;
                        right_n += 1;
                    }
                }
            }

            let sampled_pixels = ((78 - 12) * SAMPLE_W) as f64;
            let global_mean = (sum_global as f64) / sampled_pixels;
            global_diffs.push(global_mean);
            if global_mean > SCENE_CUT_DIFF_THRESHOLD {
                motions.push(ZoneMotion {
                    left: 0.0,
                    center: 0.0,
                    right: 0.0,
                });
            } else {
                motions.push(ZoneMotion {
                    left: left_sum / (left_n.max(1) as f64),
                    center: center_sum / (center_n.max(1) as f64),
                    right: right_sum / (right_n.max(1) as f64),
                });
            }
        }

        Ok(compute_adaptive_camera_cuts(
            &edges,
            &motions,
            &global_diffs,
            ANALYSIS_FPS,
        ))
    })
    .await
    .map_err(|e| format!("Task analisis podcast gagal: {e}"))?
}

/// Splits continuous shots at scene cuts, snaps solo shots immediately to Center/Left/Right,
/// and tracks Left<->Right speakers smoothly within WideTwoPerson shots.
pub fn compute_adaptive_camera_cuts(
    edges: &[ZoneEdge],
    motions: &[ZoneMotion],
    global_diffs: &[f64],
    fps: f64,
) -> Vec<CameraCut> {
    let n = edges.len().min(motions.len()).min(global_diffs.len());
    if n == 0 || fps <= 0.0 {
        return vec![CameraCut {
            start_sec: 0.0,
            zone: CameraZone::Center,
        }];
    }

    let mut cut_starts = vec![0_usize];
    for (idx, &diff) in global_diffs.iter().enumerate().take(n).skip(1) {
        if diff > SCENE_CUT_DIFF_THRESHOLD {
            // Merge micro-flashes (< 2 frames) into the next stable shot boundary
            if idx - cut_starts[cut_starts.len() - 1] >= 2 {
                cut_starts.push(idx);
            } else {
                let last = cut_starts.len() - 1;
                cut_starts[last] = idx;
            }
        }
    }

    let mut raw_cuts: Vec<CameraCut> = Vec::new();
    for (s_idx, &shot_start) in cut_starts.iter().enumerate() {
        let shot_end = cut_starts.get(s_idx + 1).copied().unwrap_or(n);
        if shot_end <= shot_start {
            continue;
        }

        let shot_len = shot_end - shot_start;
        let sample_step = (shot_len / 8).max(1);
        let (mut el, mut ec, mut eg, mut er, mut en) = (0.0, 0.0, 0.0, 0.0, 0_usize);
        for i in (shot_start..shot_end).step_by(sample_step) {
            el += edges[i].left;
            ec += edges[i].center;
            eg += edges[i].gap;
            er += edges[i].right;
            en += 1;
        }
        let avg_edge = ZoneEdge {
            left: el / (en.max(1) as f64),
            center: ec / (en.max(1) as f64),
            gap: eg / (en.max(1) as f64),
            right: er / (en.max(1) as f64),
        };

        let mut avg_motion = ZoneMotion {
            left: 0.0,
            center: 0.0,
            right: 0.0,
        };
        let motion_slice_start = (shot_start + 1).min(shot_end);
        let m_len = shot_end - motion_slice_start;
        if m_len > 0 {
            for m in &motions[motion_slice_start..shot_end] {
                avg_motion.left += m.left;
                avg_motion.center += m.center;
                avg_motion.right += m.right;
            }
            avg_motion.left /= m_len as f64;
            avg_motion.center /= m_len as f64;
            avg_motion.right /= m_len as f64;
        }

        let layout = classify_shot_layout(avg_edge, Some(avg_motion));
        let start_sec = (shot_start as f64) / fps;

        match layout {
            ShotLayout::SoloCenter => raw_cuts.push(CameraCut {
                start_sec,
                zone: CameraZone::Center,
            }),
            ShotLayout::SoloLeft => raw_cuts.push(CameraCut {
                start_sec,
                zone: CameraZone::Left,
            }),
            ShotLayout::SoloRight => raw_cuts.push(CameraCut {
                start_sec,
                zone: CameraZone::Right,
            }),
            ShotLayout::WideTwoPerson => {
                let sub_cuts = compute_two_speaker_cuts(&motions[shot_start..shot_end], fps);
                for mut c in sub_cuts {
                    c.start_sec += start_sec;
                    raw_cuts.push(c);
                }
            }
        }
    }

    let mut coalesced: Vec<CameraCut> = Vec::with_capacity(raw_cuts.len());
    for cut in raw_cuts {
        if coalesced.last().is_none_or(|prev| prev.zone != cut.zone) {
            coalesced.push(cut);
        }
    }

    if coalesced.is_empty() {
        vec![CameraCut {
            start_sec: 0.0,
            zone: CameraZone::Center,
        }]
    } else {
        coalesced[0].start_sec = 0.0;
        coalesced
    }
}

fn compute_two_speaker_cuts(samples: &[ZoneMotion], fps: f64) -> Vec<CameraCut> {
    if samples.is_empty() || fps <= 0.0 {
        return vec![CameraCut {
            start_sec: 0.0,
            zone: CameraZone::Left,
        }];
    }

    let radius: usize = 3;
    let mut smoothed = Vec::with_capacity(samples.len());
    for i in 0..samples.len() {
        let lo = i.saturating_sub(radius);
        let hi = (i + radius + 1).min(samples.len());
        let len = (hi - lo) as f64;
        let (mut l, mut r) = (0.0, 0.0);
        for s in &samples[lo..hi] {
            l += s.left;
            r += s.right;
        }
        smoothed.push((l / len, r / len));
    }

    let init_end = ((fps * 1.5).round() as usize).clamp(1, smoothed.len());
    let (mut init_l, mut init_r) = (0.0, 0.0);
    for &(l, r) in &smoothed[..init_end] {
        init_l += l;
        init_r += r;
    }

    let mut current_zone = if init_l >= init_r {
        CameraZone::Left
    } else {
        CameraZone::Right
    };

    let min_hold_frames = (fps * 2.2).round().max(1.0) as usize;
    let mut last_switch_frame = 0_usize;
    let mut cuts = vec![CameraCut {
        start_sec: 0.0,
        zone: current_zone,
    }];

    for (i, &(l, r)) in smoothed.iter().enumerate() {
        if i.saturating_sub(last_switch_frame) < min_hold_frames {
            continue;
        }
        let next_zone = match current_zone {
            CameraZone::Left if r > l * 1.25 + 0.35 => CameraZone::Right,
            CameraZone::Right if l > r * 1.25 + 0.35 => CameraZone::Left,
            _ => current_zone,
        };
        if next_zone != current_zone {
            current_zone = next_zone;
            last_switch_frame = i;
            cuts.push(CameraCut {
                start_sec: (i as f64) / fps,
                zone: current_zone,
            });
        }
    }

    cuts
}

/// Computes smoothed, hysteresis-filtered Left/Center/Right camera cut timestamps with a 2.2s minimum hold.
#[cfg(test)]
pub fn compute_camera_cuts(samples: &[ZoneMotion], fps: f64) -> Vec<CameraCut> {
    if samples.is_empty() || fps <= 0.0 {
        return vec![CameraCut {
            start_sec: 0.0,
            zone: CameraZone::Center,
        }];
    }

    let radius: usize = 3;
    let mut smoothed = Vec::with_capacity(samples.len());
    for i in 0..samples.len() {
        let lo = i.saturating_sub(radius);
        let hi = (i + radius + 1).min(samples.len());
        let len = (hi - lo) as f64;
        let (mut l, mut c, mut r) = (0.0, 0.0, 0.0);
        for s in &samples[lo..hi] {
            l += s.left;
            c += s.center;
            r += s.right;
        }
        smoothed.push(ZoneMotion {
            left: l / len,
            center: c / len,
            right: r / len,
        });
    }

    let init_end = ((fps * 2.0).round() as usize).clamp(1, smoothed.len());
    let (mut init_l, mut init_c, mut init_r) = (0.0, 0.0, 0.0);
    for s in &smoothed[..init_end] {
        init_l += s.left;
        init_c += s.center;
        init_r += s.right;
    }
    init_l /= init_end as f64;
    init_c /= init_end as f64;
    init_r /= init_end as f64;

    let mut current_zone = if init_c > init_l.max(init_r) * 1.45 + 0.5 {
        CameraZone::Center
    } else if init_l >= init_r {
        CameraZone::Left
    } else {
        CameraZone::Right
    };

    let min_hold_frames = (fps * 2.2).round().max(1.0) as usize;
    let mut last_switch_frame = 0_usize;
    let mut cuts = vec![CameraCut {
        start_sec: 0.0,
        zone: current_zone,
    }];

    for (i, s) in smoothed.iter().enumerate() {
        if i.saturating_sub(last_switch_frame) < min_hold_frames {
            continue;
        }

        let next_zone = match current_zone {
            CameraZone::Left => {
                if s.center > s.left * 1.45 + 0.5 && s.center > s.right * 1.45 + 0.5 {
                    CameraZone::Center
                } else if s.right > s.left * 1.25 + 0.35 {
                    CameraZone::Right
                } else {
                    CameraZone::Left
                }
            }
            CameraZone::Right => {
                if s.center > s.left * 1.45 + 0.5 && s.center > s.right * 1.45 + 0.5 {
                    CameraZone::Center
                } else if s.left > s.right * 1.25 + 0.35 {
                    CameraZone::Left
                } else {
                    CameraZone::Right
                }
            }
            CameraZone::Center => {
                if s.left > s.right * 1.30 + 0.35 && s.left > s.center * 0.85 {
                    CameraZone::Left
                } else if s.right > s.left * 1.30 + 0.35 && s.right > s.center * 0.85 {
                    CameraZone::Right
                } else {
                    CameraZone::Center
                }
            }
        };

        if next_zone != current_zone {
            current_zone = next_zone;
            last_switch_frame = i;
            cuts.push(CameraCut {
                start_sec: (i as f64) / fps,
                zone: current_zone,
            });
        }
    }

    cuts
}

/// Formats `CameraCut` events as an FFmpeg `sendcmd` script adjusting horizontal `crop` position.
pub fn format_sendcmd_script(cuts: &[CameraCut]) -> String {
    if cuts.is_empty() {
        return "0.000 crop x (iw-ow)*0.50;\n".to_string();
    }
    let mut out = String::new();
    for cut in cuts {
        let t = cut.start_sec.max(0.0);
        let _ = writeln!(out, "{t:.3} crop x (iw-ow)*{:.2};", cut.zone.x_frac());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_camera_cuts_switches_left_right_with_hold() {
        let mut samples = Vec::new();
        for _ in 0..20 {
            samples.push(ZoneMotion {
                left: 8.0,
                center: 1.0,
                right: 1.5,
            });
        }
        for _ in 0..20 {
            samples.push(ZoneMotion {
                left: 1.2,
                center: 1.0,
                right: 8.5,
            });
        }
        for _ in 0..2 {
            samples.push(ZoneMotion {
                left: 9.0,
                center: 1.0,
                right: 1.0,
            });
        }
        for _ in 0..8 {
            samples.push(ZoneMotion {
                left: 1.0,
                center: 1.0,
                right: 7.5,
            });
        }
        for _ in 0..20 {
            samples.push(ZoneMotion {
                left: 9.0,
                center: 1.0,
                right: 1.0,
            });
        }

        let cuts = compute_camera_cuts(&samples, 4.0);
        let zones: Vec<CameraZone> = cuts.iter().map(|c| c.zone).collect();
        assert_eq!(zones, vec![CameraZone::Left, CameraZone::Right, CameraZone::Left]);
        assert!((cuts[1].start_sec - 4.75).abs() <= 0.75);
        assert!(cuts[2].start_sec >= 11.5);
    }

    #[test]
    fn test_classify_shot_layout_real_podcast_profiles() {
        // Real measured Raditya Dika solo close-up profile
        let solo_center = ZoneEdge {
            left: 8.73,
            center: 24.93,
            gap: 18.38,
            right: 3.73,
        };
        assert_eq!(classify_shot_layout(solo_center, None), ShotLayout::SoloCenter);

        // Real measured 2-person wide table shot profile
        let wide = ZoneEdge {
            left: 25.19,
            center: 13.49,
            gap: 3.55,
            right: 16.95,
        };
        assert_eq!(classify_shot_layout(wide, None), ShotLayout::WideTwoPerson);

        let solo_left = ZoneEdge {
            left: 22.0,
            center: 9.0,
            gap: 4.0,
            right: 3.0,
        };
        assert_eq!(classify_shot_layout(solo_left, None), ShotLayout::SoloLeft);

        let solo_right = ZoneEdge {
            left: 3.5,
            center: 8.5,
            gap: 4.0,
            right: 21.0,
        };
        assert_eq!(classify_shot_layout(solo_right, None), ShotLayout::SoloRight);
    }

    #[test]
    fn test_adaptive_cuts_snaps_immediately_on_scene_cut() {
        let wide_edge = ZoneEdge {
            left: 25.0,
            center: 13.0,
            gap: 3.5,
            right: 17.0,
        };
        let solo_edge = ZoneEdge {
            left: 8.5,
            center: 25.0,
            gap: 18.0,
            right: 3.5,
        };

        let mut edges = Vec::new();
        let mut motions = Vec::new();
        let mut diffs = Vec::new();

        // 0..3s (15 frames @ 5fps): Wide shot, Left speaker talking
        for i in 0..15 {
            edges.push(wide_edge);
            motions.push(ZoneMotion {
                left: 8.0,
                center: 1.0,
                right: 1.5,
            });
            diffs.push(if i == 0 { 0.0 } else { 2.0 });
        }
        // 3..6s (15 frames): Hard camera cut to Solo Close-Up (Center)
        for i in 0..15 {
            edges.push(solo_edge);
            motions.push(ZoneMotion {
                left: 2.0,
                center: 7.0,
                right: 1.5,
            });
            diffs.push(if i == 0 { 35.0 } else { 2.0 });
        }
        // 6..9s (15 frames): Hard camera cut back to Wide shot, Right speaker talking
        for i in 0..15 {
            edges.push(wide_edge);
            motions.push(ZoneMotion {
                left: 1.0,
                center: 1.0,
                right: 9.0,
            });
            diffs.push(if i == 0 { 36.0 } else { 2.0 });
        }

        let cuts = compute_adaptive_camera_cuts(&edges, &motions, &diffs, 5.0);
        assert_eq!(
            cuts,
            vec![
                CameraCut {
                    start_sec: 0.0,
                    zone: CameraZone::Left,
                },
                CameraCut {
                    start_sec: 3.0,
                    zone: CameraZone::Center,
                },
                CameraCut {
                    start_sec: 6.0,
                    zone: CameraZone::Right,
                },
            ]
        );
    }

    #[test]
    fn test_format_sendcmd_script() {
        let cuts = vec![
            CameraCut {
                start_sec: 0.0,
                zone: CameraZone::Left,
            },
            CameraCut {
                start_sec: 4.5,
                zone: CameraZone::Right,
            },
        ];
        let script = format_sendcmd_script(&cuts);
        assert!(script.contains("0.000 crop x (iw-ow)*0.14;"));
        assert!(script.contains("4.500 crop x (iw-ow)*0.86;"));
    }
}
