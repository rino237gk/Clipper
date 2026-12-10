use crate::captions::{
    generate_styled_ass, group_words_into_chunks, sanitize_and_normalize_timed_words,
    shift_timed_words, TimedWord,
};
use crate::config::{AspectRatioMode, SubtitleDisplayMode, SubtitleStyleConfig, WebcamCorner};
use crate::local_video::{
    run_ffmpeg_cmd_with_cancel_watch, run_ffmpeg_render_ratio_watch, FfmpegRunError,
    SubtitleBurnSpec,
};
use crate::projects::{
    copy_to_custom_export_dir, effective_timeline_duration, has_custom_video_cuts,
    normalized_video_cuts, segments_to_timed_words, CaptionSegment, EditableClip, PhotoOverlay,
};
use crate::tools::{find_ffprobe_path, GpuEncoder, CREATE_NO_WINDOW};
use crate::ytdlp::DownloadEvent;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use tokio::sync::{mpsc, oneshot, watch};

/// Word + highlight state for rendering the live WYSIWYG subtitle overlay inside the 9:16 preview.
#[derive(Debug, Clone, PartialEq)]
pub struct PreviewCaptionWord {
    pub text: String,
    pub highlighted: bool,
}

/// Complete caption line ready for painting over the live video preview at `playhead_sec`.
#[derive(Debug, Clone, PartialEq)]
pub struct PreviewCaptionRender {
    pub words: Vec<PreviewCaptionWord>,
    pub raw_line: String,
}

/// Computes the exact subtitle words/highlight state visible at `playhead_sec` for all 4 display modes.
pub fn active_caption_preview_state(
    segments: &[CaptionSegment],
    style: &SubtitleStyleConfig,
    playhead_sec: f64,
    is_vertical: bool,
) -> Option<PreviewCaptionRender> {
    let words = segments_to_timed_words(segments);
    let shifted = sanitize_and_normalize_timed_words(shift_timed_words(&words, style.timing_offset_sec));
    if shifted.is_empty() {
        return None;
    }

    let (res_x, eff_font) = if is_vertical {
        (1080.0_f32, style.font_size.clamp(28, 120) as f32)
    } else {
        (
            1920.0_f32,
            (style.font_size.clamp(28, 120) as f32 * 0.82).round().max(24.0),
        )
    };
    let max_chars = (((res_x) * (style.box_width_pct.clamp(40.0, 96.0) / 100.0))
        / (eff_font * 0.58))
        .round()
        .clamp(10.0, 42.0) as usize;

    let fmt_word = |raw: &str| -> String {
        if style.uppercase {
            raw.to_uppercase()
        } else {
            raw.to_string()
        }
    };

    match style.display_mode {
        SubtitleDisplayMode::PerWord => {
            let mut prev_end = 0.0_f64;
            for idx in 0..shifted.len() {
                let s = shifted[idx].start.max(prev_end).max(0.0);
                let mut e = shifted[idx].end;
                if let Some(next_w) = shifted.get(idx + 1) {
                    if next_w.start > s + 0.02 {
                        e = e.min(next_w.start);
                    }
                }
                e = e.max(s + 0.06);
                prev_end = e;
                if playhead_sec >= s && playhead_sec <= e {
                    let t = fmt_word(&shifted[idx].text);
                    return Some(PreviewCaptionRender {
                        words: vec![PreviewCaptionWord {
                            text: t.clone(),
                            highlighted: true,
                        }],
                        raw_line: t,
                    });
                }
            }
            None
        }
        SubtitleDisplayMode::KaraokePhrase | SubtitleDisplayMode::Cumulative => {
            let chunks = group_words_into_chunks(&shifted, max_chars);
            let mut prev_end = 0.0_f64;
            for (chunk_idx, chunk) in chunks.iter().enumerate() {
                let next_chunk_start = chunks
                    .get(chunk_idx + 1)
                    .and_then(|c| c.first())
                    .map(|w| w.start);
                for k in 0..chunk.len() {
                    let s = chunk[k].start.max(prev_end).max(0.0);
                    let mut e = if let Some(next_w) = chunk.get(k + 1) {
                        if next_w.start > s + 0.02 {
                            next_w.start
                        } else {
                            s + 0.04
                        }
                    } else {
                        chunk[k].end
                    };
                    if let Some(next_cs) = next_chunk_start {
                        if k + 1 == chunk.len() && next_cs > s + 0.02 {
                            e = e.min(next_cs);
                        }
                    }
                    e = e.max(s + 0.05);
                    prev_end = e;
                    if playhead_sec >= s && playhead_sec <= e {
                        let visible_slice = if style.display_mode == SubtitleDisplayMode::Cumulative {
                            &chunk[..=k]
                        } else {
                            *chunk
                        };
                        let rendered_words: Vec<PreviewCaptionWord> = visible_slice
                            .iter()
                            .enumerate()
                            .map(|(j, w)| PreviewCaptionWord {
                                text: fmt_word(&w.text),
                                highlighted: j == k,
                            })
                            .collect();
                        let raw_line = rendered_words
                            .iter()
                            .map(|w| w.text.as_str())
                            .collect::<Vec<_>>()
                            .join(" ");
                        return Some(PreviewCaptionRender {
                            words: rendered_words,
                            raw_line,
                        });
                    }
                }
            }
            None
        }
        SubtitleDisplayMode::StaticSentence => {
            let mut segs = segments.to_vec();
            segs.sort_by(|a, b| a.start.total_cmp(&b.start));
            let shifted_t = playhead_sec - style.timing_offset_sec;
            let mut prev_end = 0.0_f64;
            for idx in 0..segs.len() {
                let t = segs[idx].text.trim();
                if t.is_empty() {
                    continue;
                }
                let s = segs[idx].start.max(prev_end).max(0.0);
                let mut e = segs[idx].end.max(s + 0.1);
                if let Some(next_s) = segs.get(idx + 1) {
                    if next_s.start > s + 0.02 {
                        e = e.min(next_s.start);
                    }
                }
                e = e.max(s + 0.1);
                prev_end = e;
                if shifted_t >= s && shifted_t <= e {
                    let mut rendered_words = Vec::new();
                    for tok in t.split_whitespace() {
                        rendered_words.push(PreviewCaptionWord {
                            text: fmt_word(tok),
                            highlighted: false,
                        });
                    }
                    let raw_line = rendered_words
                        .iter()
                        .map(|w| w.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    return Some(PreviewCaptionRender {
                        words: rendered_words,
                        raw_line,
                    });
                }
            }
            None
        }
    }
}

/// Probes actual `(width, height)` of a local video via `ffprobe` (with `ffmpeg -i` stderr fallback).
pub fn probe_video_dimensions(ffmpeg_path: &Path, video_path: &Path) -> Option<(u32, u32)> {
    if let Some(ffprobe) = find_ffprobe_path(Some(ffmpeg_path)) {
        let mut cmd = Command::new(ffprobe);
        cmd.args([
            "-v",
            "quiet",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
        ])
        .arg(video_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        if let Ok(out) = cmd.output() {
            let txt = String::from_utf8_lossy(&out.stdout);
            for line in txt.lines() {
                if let Some(dims) = parse_wxh_token(line.trim()) {
                    return Some(dims);
                }
            }
        }
    }

    let mut cmd = Command::new(ffmpeg_path);
    cmd.args(["-hide_banner", "-i"])
        .arg(video_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    if let Ok(out) = cmd.output() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        for line in stderr.lines() {
            if !line.contains("Video:") {
                continue;
            }
            for part in line.split(',') {
                for tok in part.split_whitespace() {
                    if let Some(dims) = parse_wxh_token(tok) {
                        return Some(dims);
                    }
                }
            }
        }
    }

    None
}

fn parse_wxh_token(tok: &str) -> Option<(u32, u32)> {
    let cleaned = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    let (lhs, rhs) = cleaned.split_once('x')?;
    if lhs.is_empty() || rhs.is_empty() {
        return None;
    }
    if !lhs.chars().all(|c| c.is_ascii_digit()) || !rhs.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let w = lhs.parse::<u32>().ok()?;
    let h = rhs.parse::<u32>().ok()?;
    if (64..=15360).contains(&w) && (64..=15360).contains(&h) {
        Some((w, h))
    } else {
        None
    }
}

/// Builds a synchronous FFmpeg `-vf` graph when switching `AspectRatioMode` in the Editor
/// (returns `None` for 16:9->16:9 `Original` and for dynamic AI tracking modes handled asynchronously).
pub fn build_static_editor_ratio_vf(
    ratio: AspectRatioMode,
    webcam_corner: WebcamCorner,
    src_is_vertical: bool,
) -> Option<String> {
    match ratio {
        AspectRatioMode::Original => {
            if src_is_vertical {
                Some(
                    "split[bg][fg];[bg]scale=480:270:force_original_aspect_ratio=increase:flags=fast_bilinear,crop=480:270,boxblur=6:2,scale=1920:1080:flags=fast_bilinear[bgb];[fg]scale=-2:1080:flags=bilinear[fg2];[bgb][fg2]overlay=(W-w)/2:(H-h)/2:shortest=1"
                        .to_string(),
                )
            } else {
                None
            }
        }
        _ => ratio.ffmpeg_vf_with_webcam(webcam_corner),
    }
}

/// Generates normalized `0.0..=1.0` waveform peak bins via hidden FFmpeg PCM pipe.
pub async fn extract_audio_waveform(
    ffmpeg_path: &Path,
    video_path: &Path,
    bins: usize,
) -> Result<Vec<f32>, String> {
    let ff = ffmpeg_path.to_path_buf();
    let vid = video_path.to_path_buf();
    let target_bins = bins.clamp(32, 480);

    tokio::task::spawn_blocking(move || -> Result<Vec<f32>, String> {
        let mut cmd = Command::new(&ff);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
        ])
        .arg(&vid)
        .args([
            "-vn",
            "-ac",
            "1",
            "-ar",
            "4000",
            "-f",
            "s16le",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let out = cmd
            .output()
            .map_err(|e| format!("Gagal mengekstrak waveform audio: {e}"))?;
        if out.stdout.len() < 4 {
            return Ok(vec![0.08; target_bins]);
        }

        let sample_count = out.stdout.len() / 2;
        let samples_per_bin = (sample_count / target_bins).max(1);
        let mut peaks = vec![0.0_f32; target_bins];

        for (bin_idx, peak) in peaks.iter_mut().enumerate() {
            let start_s = bin_idx * samples_per_bin;
            if start_s >= sample_count {
                break;
            }
            let end_s = ((bin_idx + 1) * samples_per_bin).min(sample_count);
            let mut max_abs = 0_i32;
            for s in start_s..end_s {
                let b0 = out.stdout[s * 2];
                let b1 = out.stdout[s * 2 + 1];
                let val = i16::from_le_bytes([b0, b1]) as i32;
                let a = val.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            *peak = (max_abs as f32 / 32768.0).clamp(0.0, 1.0);
        }

        let global_max = peaks.iter().copied().fold(0.0_f32, f32::max);
        if global_max > 0.01 {
            for p in &mut peaks {
                *p = (*p / global_max).clamp(0.06, 1.0);
            }
        } else {
            for p in &mut peaks {
                *p = 0.08;
            }
        }

        Ok(peaks)
    })
    .await
    .map_err(|e| format!("Task waveform gagal: {e}"))?
}

/// Extracts filmstrip RGBA thumbnails across the clip for the Video track in Timeline Multi-Track.
pub async fn extract_video_filmstrip(
    ffmpeg_path: &Path,
    video_path: &Path,
    duration_sec: f64,
    count: usize,
    vertical: bool,
    vf_base: Option<&str>,
    work_dir: Option<&Path>,
) -> Result<Vec<(Vec<u8>, [usize; 2])>, String> {
    let ff = ffmpeg_path.to_path_buf();
    let vid = video_path.to_path_buf();
    let vf_owned = vf_base.map(str::to_string);
    let wd_owned = work_dir.map(Path::to_path_buf);
    let target_count = count.clamp(4, 18);

    tokio::task::spawn_blocking(move || -> Result<Vec<(Vec<u8>, [usize; 2])>, String> {
        let (w, h) = if vertical { (54_usize, 96_usize) } else { (96_usize, 54_usize) };
        let fps = (target_count as f64 / duration_sec.max(1.0)).clamp(0.04, 4.0);
        let scale_crop =
            format!("fps={fps:.4},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}");
        let vf = match vf_owned.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(base) => format!("{base},{scale_crop}"),
            None => scale_crop,
        };

        let mut cmd = Command::new(&ff);
        cmd.args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(&vid)
            .args([
                "-an",
                "-vf",
                &vf,
                "-frames:v",
                &target_count.to_string(),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "pipe:1",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(ref wd) = wd_owned {
            if wd.is_dir() {
                cmd.current_dir(wd);
            }
        }
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let out = cmd
            .output()
            .map_err(|e| format!("Gagal mengekstrak filmstrip video: {e}"))?;

        let frame_bytes = w * h * 4;
        let mut frames = Vec::new();
        for chunk in out.stdout.chunks_exact(frame_bytes) {
            frames.push((chunk.to_vec(), [w, h]));
        }
        Ok(frames)
    })
    .await
    .map_err(|e| format!("Task filmstrip gagal: {e}"))?
}

/// Extracts a single still preview frame at `time_sec` for instant caption-click / scrub feedback.
#[allow(clippy::too_many_arguments)]
pub async fn extract_single_frame_rgba(
    ffmpeg_path: &Path,
    video_path: &Path,
    time_sec: f64,
    width: usize,
    height: usize,
    vf_base: Option<&str>,
    work_dir: Option<&Path>,
) -> Result<(Vec<u8>, [usize; 2]), String> {
    let ff = ffmpeg_path.to_path_buf();
    let vid = video_path.to_path_buf();
    let vf_owned = vf_base.map(str::to_string);
    let wd_owned = work_dir.map(Path::to_path_buf);
    let w = width.max(16);
    let h = height.max(16);

    tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, [usize; 2]), String> {
        let scale_pad = format!(
            "scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black"
        );
        let vf = match vf_owned.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(base) => format!("{base},{scale_pad}"),
            None => scale_pad,
        };

        let mut cmd = Command::new(&ff);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            &format!("{:.3}", time_sec.max(0.0)),
            "-i",
        ])
        .arg(&vid)
        .args([
            "-frames:v",
            "1",
            "-an",
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        if let Some(ref wd) = wd_owned {
            if wd.is_dir() {
                cmd.current_dir(wd);
            }
        }
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let out = cmd
            .output()
            .map_err(|e| format!("Gagal memuat frame pratinjau: {e}"))?;
        let expected = w * h * 4;
        if out.stdout.len() < expected {
            return Err("Frame pratinjau tidak tersedia pada posisi ini.".to_string());
        }
        Ok((out.stdout[..expected].to_vec(), [w, h]))
    })
    .await
    .map_err(|e| format!("Task frame pratinjau gagal: {e}"))?
}

/// Builds a collision-free `.mp4` path in `output_dir`.
pub fn build_unique_export_path(output_dir: &Path, desired_stem: &str) -> PathBuf {
    let clean = crate::time_utils::sanitize_filename(desired_stem);
    let stem = if clean.is_empty() {
        "clip_edited".to_string()
    } else {
        clean
    };
    let mut path = output_dir.join(format!("{stem}.mp4"));
    let mut counter = 2_usize;
    while path.exists() {
        path = output_dir.join(format!("{stem} ({counter}).mp4"));
        counter += 1;
    }
    path
}

/// Compiled FFmpeg filter_complex graph for edited clips (cuts, photo overlays, captions).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditorFilterPlan {
    pub extra_inputs: Vec<PathBuf>,
    pub filter_complex: String,
    pub video_map: String,
    pub audio_map: Option<String>,
    pub reencode_audio: bool,
}

/// Builds an FFmpeg `filter_complex` pipeline supporting video segment cuts/deletes,
/// optional dynamic framing (`vf_base`), timed photo overlays, and burned-in ASS subtitles.
pub fn build_editor_filter_plan(
    clip: &EditableClip,
    has_audio: bool,
    ass_name: Option<&str>,
    valid_photos: &[&PhotoOverlay],
) -> EditorFilterPlan {
    let cuts = normalized_video_cuts(clip);
    let has_cuts = has_custom_video_cuts(clip);
    let out_w = if clip.aspect_ratio.is_vertical() {
        1080_u32
    } else {
        clip.width.clamp(320, 3840)
    };
    let vf_base = clip.vf_base.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let uses_sendcmd = vf_base.is_some_and(|s| s.contains("sendcmd"));

    let mut chains: Vec<String> = Vec::new();
    let mut cur_v: String;
    let mut audio_map = if has_audio {
        Some("0:a?".to_string())
    } else {
        None
    };
    let mut reencode_audio = false;

    if has_cuts {
        if uses_sendcmd {
            if let Some(vf) = vf_base {
                chains.push(format!("[0:v]{vf}[vframed]"));
                if cuts.len() > 1 {
                    let split_outs: String =
                        (0..cuts.len()).map(|i| format!("[vs{i}]")).collect();
                    chains.push(format!("[vframed]split={}{split_outs}", cuts.len()));
                    let mut concat_inputs = String::new();
                    for (i, c) in cuts.iter().enumerate() {
                        chains.push(format!(
                            "[vs{i}]trim=start={:.3}:end={:.3},setpts=PTS-STARTPTS[vc{i}]",
                            c.src_start.max(0.0),
                            c.src_end.max(c.src_start + 0.05)
                        ));
                        concat_inputs.push_str(&format!("[vc{i}]"));
                        if has_audio {
                            chains.push(format!(
                                "[0:a]atrim=start={:.3}:end={:.3},asetpts=PTS-STARTPTS[ac{i}]",
                                c.src_start.max(0.0),
                                c.src_end.max(c.src_start + 0.05)
                            ));
                            concat_inputs.push_str(&format!("[ac{i}]"));
                        }
                    }
                    let a_n = if has_audio { 1 } else { 0 };
                    let a_out = if has_audio { "[acat]" } else { "" };
                    chains.push(format!(
                        "{concat_inputs}concat=n={}:v=1:a={a_n}[vbase]{a_out}",
                        cuts.len()
                    ));
                    cur_v = "vbase".to_string();
                } else {
                    let c = &cuts[0];
                    chains.push(format!(
                        "[vframed]trim=start={:.3}:end={:.3},setpts=PTS-STARTPTS[vbase]",
                        c.src_start.max(0.0),
                        c.src_end.max(c.src_start + 0.05)
                    ));
                    if has_audio {
                        chains.push(format!(
                            "[0:a]atrim=start={:.3}:end={:.3},asetpts=PTS-STARTPTS[acat]",
                            c.src_start.max(0.0),
                            c.src_end.max(c.src_start + 0.05)
                        ));
                    }
                    cur_v = "vbase".to_string();
                }
            } else {
                cur_v = "0:v".to_string();
            }
        } else {
            if cuts.len() > 1 {
                let mut concat_inputs = String::new();
                for (i, c) in cuts.iter().enumerate() {
                    chains.push(format!(
                        "[0:v]trim=start={:.3}:end={:.3},setpts=PTS-STARTPTS[vc{i}]",
                        c.src_start.max(0.0),
                        c.src_end.max(c.src_start + 0.05)
                    ));
                    concat_inputs.push_str(&format!("[vc{i}]"));
                    if has_audio {
                        chains.push(format!(
                            "[0:a]atrim=start={:.3}:end={:.3},asetpts=PTS-STARTPTS[ac{i}]",
                            c.src_start.max(0.0),
                            c.src_end.max(c.src_start + 0.05)
                        ));
                        concat_inputs.push_str(&format!("[ac{i}]"));
                    }
                }
                let a_n = if has_audio { 1 } else { 0 };
                let a_out = if has_audio { "[acat]" } else { "" };
                chains.push(format!(
                    "{concat_inputs}concat=n={}:v=1:a={a_n}[vcat]{a_out}",
                    cuts.len()
                ));
            } else {
                let c = &cuts[0];
                chains.push(format!(
                    "[0:v]trim=start={:.3}:end={:.3},setpts=PTS-STARTPTS[vcat]",
                    c.src_start.max(0.0),
                    c.src_end.max(c.src_start + 0.05)
                ));
                if has_audio {
                    chains.push(format!(
                        "[0:a]atrim=start={:.3}:end={:.3},asetpts=PTS-STARTPTS[acat]",
                        c.src_start.max(0.0),
                        c.src_end.max(c.src_start + 0.05)
                    ));
                }
            }
            if let Some(vf) = vf_base {
                chains.push(format!("[vcat]{vf}[vbase]"));
                cur_v = "vbase".to_string();
            } else {
                cur_v = "vcat".to_string();
            }
        }
        if has_audio {
            audio_map = Some("[acat]".to_string());
            reencode_audio = true;
        }
    } else if let Some(vf) = vf_base {
        chains.push(format!("[0:v]{vf}[vbase]"));
        cur_v = "vbase".to_string();
    } else {
        cur_v = "0:v".to_string();
    }

    let mut extra_inputs = Vec::with_capacity(valid_photos.len());
    for (idx, photo) in valid_photos.iter().enumerate() {
        let in_idx = 1 + idx;
        extra_inputs.push(photo.path.clone());
        let target_w = (((out_w as f32) * (photo.scale_pct.clamp(8.0, 95.0) / 100.0)).round()
            as u32)
            .max(24)
            & !1;
        let op = photo.opacity.clamp(0.1, 1.0);
        let alpha_part = if op < 0.99 {
            format!(",colorchannelmixer=aa={op:.2}")
        } else {
            String::new()
        };
        chains.push(format!(
            "[{in_idx}:v]scale={target_w}:-2:flags=bilinear,format=rgba{alpha_part}[ov{idx}]"
        ));
        let px = photo.pos_x_pct.clamp(5.0, 95.0) / 100.0;
        let py = photo.pos_y_pct.clamp(5.0, 95.0) / 100.0;
        let s = photo.start_sec.max(0.0);
        let e = photo.end_sec.max(s + 0.08);
        chains.push(format!(
            "[{cur_v}][ov{idx}]overlay=x='(W*{px:.4}-w/2)':y='(H*{py:.4}-h/2)':shortest=0:repeatlast=1:enable='between(t,{s:.3},{e:.3})'[vov{idx}]"
        ));
        cur_v = format!("vov{idx}");
    }

    if let Some(ass) = ass_name.map(str::trim).filter(|s| !s.is_empty()) {
        chains.push(format!("[{cur_v}]ass={ass}[vout]"));
        cur_v = "vout".to_string();
    } else if cur_v == "0:v" {
        chains.push("[0:v]null[vout]".to_string());
        cur_v = "vout".to_string();
    }

    EditorFilterPlan {
        extra_inputs,
        filter_complex: chains.join(";"),
        video_map: format!("[{cur_v}]"),
        audio_map,
        reencode_audio,
    }
}

fn probe_has_audio_stream(ffmpeg_path: &Path, video_path: &Path) -> bool {
    let mut cmd = Command::new(ffmpeg_path);
    cmd.args(["-hide_banner", "-i"])
        .arg(video_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    match cmd.output() {
        Ok(out) => String::from_utf8_lossy(&out.stderr).contains("Audio:"),
        Err(_) => true,
    }
}

/// Re-renders an edited clip into a new `.mp4` file without re-downloading from YouTube,
/// applying video segment cuts/deletes, photo overlays, edited caption segments, and custom styling.
#[allow(clippy::too_many_arguments)]
pub async fn render_edited_clip(
    ffmpeg_path: &Path,
    clip: &EditableClip,
    output_dir: &Path,
    desired_stem: &str,
    custom_export_dir: Option<&Path>,
    mut encoder: GpuEncoder,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<(PathBuf, Option<PathBuf>), FfmpegRunError> {
    if !clip.base_video_path.is_file() {
        return Err(FfmpegRunError::Failed(format!(
            "File video dasar tidak ditemukan: {}",
            clip.base_video_path.display()
        )));
    }
    std::fs::create_dir_all(output_dir)
        .map_err(|e| FfmpegRunError::Failed(format!("Gagal membuat folder output: {e}")))?;

    let out_path = build_unique_export_path(output_dir, desired_stem);
    let words: Vec<TimedWord> = segments_to_timed_words(&clip.segments);

    let work_dir = clip
        .sendcmd_work_dir
        .as_deref()
        .filter(|d| d.is_dir())
        .unwrap_or(output_dir);

    let ass_name = format!("_clipper_ed_{}.ass", std::process::id());
    let ass_path = work_dir.join(&ass_name);
    let _ = std::fs::remove_file(&ass_path);

    let sub_spec = if !words.is_empty() {
        let ass_text = generate_styled_ass(
            &words,
            &clip.subtitle_style,
            clip.aspect_ratio.is_vertical(),
        );
        std::fs::write(&ass_path, ass_text).map_err(|e| {
            FfmpegRunError::Failed(format!("Gagal menulis file subtitle ASS sementara: {e}"))
        })?;
        Some(SubtitleBurnSpec::Ass(ass_name.clone()))
    } else {
        None
    };

    let valid_photos: Vec<&PhotoOverlay> = clip
        .photo_overlays
        .iter()
        .filter(|p| p.path.is_file() && p.end_sec > p.start_sec + 0.04)
        .collect();
    let has_cuts = has_custom_video_cuts(clip);
    let eff_dur = effective_timeline_duration(clip);
    let (cancel_tx, cancel_watch) = watch::channel(false);

    let outcome = if !has_cuts && valid_photos.is_empty() {
        let expected_dur = (eff_dur > 0.1).then_some(eff_dur);
        let render_fut = run_ffmpeg_render_ratio_watch(
            ffmpeg_path,
            &clip.base_video_path,
            &out_path,
            work_dir,
            None,
            true,
            clip.vf_base.as_deref(),
            sub_spec.as_ref(),
            expected_dur,
            0,
            1,
            &clip.label,
            &mut encoder,
            event_tx,
            cancel_watch,
        );

        tokio::pin!(render_fut);
        tokio::select! {
            _ = &mut *cancel_rx => {
                let _ = cancel_tx.send(true);
                let _ = render_fut.await;
                Err(FfmpegRunError::Cancelled)
            }
            res = &mut render_fut => res,
        }
    } else {
        let has_audio = probe_has_audio_stream(ffmpeg_path, &clip.base_video_path);
        let plan = build_editor_filter_plan(
            clip,
            has_audio,
            sub_spec.as_ref().map(|_| ass_name.as_str()),
            &valid_photos,
        );
        let tmp_name = format!(
            "{}._clipper_ed_tmp.mp4",
            out_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("clip")
        );
        let tmp_path = work_dir.join(tmp_name);
        let _ = std::fs::remove_file(&tmp_path);

        let build_args = |enc: GpuEncoder| -> Vec<String> {
            let mut args = vec![
                "-y".to_string(),
                "-hide_banner".to_string(),
                "-loglevel".to_string(),
                "info".to_string(),
                "-i".to_string(),
                clip.base_video_path.display().to_string(),
            ];
            for extra in &plan.extra_inputs {
                args.push("-i".to_string());
                args.push(extra.display().to_string());
            }
            args.push("-filter_complex".to_string());
            args.push(plan.filter_complex.clone());
            args.push("-map".to_string());
            args.push(plan.video_map.clone());
            if let Some(ref amap) = plan.audio_map {
                args.push("-map".to_string());
                args.push(amap.clone());
            } else {
                args.push("-an".to_string());
            }
            args.extend(enc.ffmpeg_video_only_args().iter().map(|s| (*s).to_string()));
            if plan.audio_map.is_some() {
                if !plan.reencode_audio && crate::local_video::can_copy_audio_to_mp4(&clip.base_video_path) {
                    args.extend(["-c:a".to_string(), "copy".to_string()]);
                } else {
                    args.extend([
                        "-c:a".to_string(),
                        "aac".to_string(),
                        "-b:a".to_string(),
                        "192k".to_string(),
                    ]);
                }
            }
            args.extend(["-movflags".to_string(), "+faststart".to_string()]);
            args.push(tmp_path.display().to_string());
            args
        };

        let expected_dur = (eff_dur > 0.1).then_some(eff_dur);
        let first_args = build_args(encoder);
        let fut1 = run_ffmpeg_cmd_with_cancel_watch(
            ffmpeg_path,
            &first_args,
            Some(work_dir),
            expected_dur,
            0,
            1,
            &clip.label,
            event_tx,
            cancel_watch.clone(),
        );

        let mut res1 = {
            tokio::pin!(fut1);
            tokio::select! {
                _ = &mut *cancel_rx => {
                    let _ = cancel_tx.send(true);
                    let _ = fut1.await;
                    Err(FfmpegRunError::Cancelled)
                }
                r = &mut fut1 => r,
            }
        };

        if let Err(FfmpegRunError::Failed(_)) = &res1 {
            if encoder.is_gpu() {
                let _ = std::fs::remove_file(&tmp_path);
                let _ = event_tx.send(DownloadEvent::Log(format!(
                    "Encoder {} gagal pada komposisi kompleks, mencoba ulang dengan CPU...",
                    encoder.display_label()
                )));
                let cpu_args = build_args(GpuEncoder::Cpu);
                let fut2 = run_ffmpeg_cmd_with_cancel_watch(
                    ffmpeg_path,
                    &cpu_args,
                    Some(work_dir),
                    expected_dur,
                    0,
                    1,
                    &clip.label,
                    event_tx,
                    cancel_watch.clone(),
                );
                res1 = {
                    tokio::pin!(fut2);
                    tokio::select! {
                        _ = &mut *cancel_rx => {
                            let _ = cancel_tx.send(true);
                            let _ = fut2.await;
                            Err(FfmpegRunError::Cancelled)
                        }
                        r = &mut fut2 => r,
                    }
                };
            }
        }

        match res1 {
            Ok(()) => {
                if out_path.exists() {
                    let _ = std::fs::remove_file(&out_path);
                }
                if let Err(_) = std::fs::rename(&tmp_path, &out_path) {
                    std::fs::copy(&tmp_path, &out_path).map_err(|e| {
                        FfmpegRunError::Failed(format!("Gagal memindahkan hasil ekspor: {e}"))
                    })?;
                    let _ = std::fs::remove_file(&tmp_path);
                }
                Ok(out_path.clone())
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp_path);
                Err(e)
            }
        }
    };

    let _ = std::fs::remove_file(&ass_path);
    let final_path = outcome?;

    let copied_export = if let Some(dest_dir) = custom_export_dir {
        match copy_to_custom_export_dir(&final_path, dest_dir) {
            Ok(p) => Some(p),
            Err(e) => {
                let _ = event_tx.send(DownloadEvent::Log(format!(
                    "Catatan folder export: {e}"
                )));
                None
            }
        }
    } else {
        None
    };

    Ok((final_path, copied_export))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SubtitleStylePreset;
    use crate::projects::segments_from_timed_words;

    #[test]
    fn test_active_caption_preview_state_all_modes() {
        let words = vec![
            TimedWord { start: 1.0, end: 1.4, text: "Main".into() },
            TimedWord { start: 1.4, end: 1.9, text: "game".into() },
            TimedWord { start: 1.9, end: 2.5, text: "seru!".into() },
        ];
        let segs = segments_from_timed_words(&words);

        // KaraokePhrase highlights active word "game" at t=1.55
        let mut style = SubtitleStyleConfig::from_preset(SubtitleStylePreset::TikTokViral);
        let state = active_caption_preview_state(&segs, &style, 1.55, true).expect("caption visible");
        assert_eq!(state.words.len(), 3);
        assert!(state.words[1].highlighted);
        assert_eq!(state.words[1].text, "GAME");

        // PerWord renders single word only
        style.display_mode = SubtitleDisplayMode::PerWord;
        let pw = active_caption_preview_state(&segs, &style, 1.55, true).expect("per word visible");
        assert_eq!(pw.words.len(), 1);
        assert_eq!(pw.words[0].text, "GAME");

        // Cumulative shows 2 words at second word timestamp
        style.display_mode = SubtitleDisplayMode::Cumulative;
        style.uppercase = false;
        let cum = active_caption_preview_state(&segs, &style, 1.55, false).expect("cumulative visible");
        assert_eq!(cum.words.len(), 2);
        assert_eq!(cum.raw_line, "Main game");

        // StaticSentence shows whole line
        style.display_mode = SubtitleDisplayMode::StaticSentence;
        let stat = active_caption_preview_state(&segs, &style, 1.55, true).expect("static visible");
        assert_eq!(stat.raw_line, "Main game seru!");

        // Timing offset shifts display window forward by +1.0s
        style.timing_offset_sec = 1.0;
        assert!(active_caption_preview_state(&segs, &style, 1.55, true).is_none());
        assert!(active_caption_preview_state(&segs, &style, 2.55, true).is_some());
    }

    #[test]
    fn test_build_unique_export_path() {
        let tmp = std::env::temp_dir().join("clipper_export_path_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let p1 = build_unique_export_path(&tmp, "Klips:*?Baru");
        assert_eq!(p1.file_name().unwrap().to_str().unwrap(), "Klips Baru.mp4");
        std::fs::write(&p1, b"1").unwrap();

        let p2 = build_unique_export_path(&tmp, "Klips:*?Baru");
        assert_eq!(p2.file_name().unwrap().to_str().unwrap(), "Klips Baru (2).mp4");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_build_editor_filter_plan_cuts_photos_and_ass() {
        use crate::config::AspectRatioMode;
        use crate::projects::VideoCutSegment;

        let clip = EditableClip {
            id: "c_plan".into(),
            aspect_ratio: AspectRatioMode::VerticalCrop,
            duration_sec: 15.0,
            video_cuts: vec![
                VideoCutSegment { id: 1, src_start: 0.0, src_end: 4.0 },
                VideoCutSegment { id: 2, src_start: 7.0, src_end: 13.0 },
            ],
            ..EditableClip::default()
        };
        let p = PhotoOverlay {
            id: 1,
            path: PathBuf::from("logo.png"),
            label: "logo".into(),
            start_sec: 1.5,
            end_sec: 5.5,
            pos_x_pct: 50.0,
            pos_y_pct: 25.0,
            scale_pct: 40.0,
            opacity: 0.85,
        };
        let plan = build_editor_filter_plan(&clip, true, Some("_clipper_ed.ass"), &[&p]);
        assert_eq!(plan.extra_inputs, vec![PathBuf::from("logo.png")]);
        assert_eq!(plan.video_map, "[vout]");
        assert_eq!(plan.audio_map.as_deref(), Some("[acat]"));
        assert!(plan.reencode_audio);
        assert!(plan.filter_complex.contains("concat=n=2:v=1:a=1"));
        assert!(plan.filter_complex.contains("trim=start=0.000:end=4.000"));
        assert!(plan.filter_complex.contains("trim=start=7.000:end=13.000"));
        assert!(plan.filter_complex.contains("colorchannelmixer=aa=0.85"));
        assert!(plan.filter_complex.contains("enable='between(t,1.500,5.500)'"));
        assert!(plan.filter_complex.contains("ass=_clipper_ed.ass[vout]"));
    }

    #[test]
    fn test_build_static_editor_ratio_vf_landscape_and_vertical_sources() {
        use crate::config::{AspectRatioMode, WebcamCorner};

        assert!(build_static_editor_ratio_vf(
            AspectRatioMode::Original,
            WebcamCorner::BottomLeft,
            false
        )
        .is_none());

        let orig_from_vert = build_static_editor_ratio_vf(
            AspectRatioMode::Original,
            WebcamCorner::BottomLeft,
            true,
        )
        .expect("vertical source to 16:9 blur pillarbox");
        assert!(orig_from_vert.contains("1920:1080"));
        assert!(orig_from_vert.contains("boxblur"));

        assert!(build_static_editor_ratio_vf(
            AspectRatioMode::VerticalCrop,
            WebcamCorner::BottomLeft,
            false
        )
        .is_some());
        assert!(build_static_editor_ratio_vf(
            AspectRatioMode::VerticalBlur,
            WebcamCorner::BottomLeft,
            false
        )
        .is_some());
        assert!(build_static_editor_ratio_vf(
            AspectRatioMode::PodcastSplit,
            WebcamCorner::BottomLeft,
            false
        )
        .is_some());
        assert!(build_static_editor_ratio_vf(
            AspectRatioMode::GamingWebcam,
            WebcamCorner::TopRight,
            false
        )
        .is_some());
        assert!(build_static_editor_ratio_vf(
            AspectRatioMode::PodcastAutoSpeaker,
            WebcamCorner::BottomLeft,
            false
        )
        .is_none());
        assert!(build_static_editor_ratio_vf(
            AspectRatioMode::GamingWebcam,
            WebcamCorner::AutoFace,
            false
        )
        .is_none());
    }

    #[test]
    fn test_build_editor_filter_plan_with_switched_ratio_and_cuts() {
        use crate::config::{AspectRatioMode, WebcamCorner};
        use crate::projects::VideoCutSegment;

        let vf = build_static_editor_ratio_vf(
            AspectRatioMode::PodcastSplit,
            WebcamCorner::BottomLeft,
            false,
        );
        let clip = EditableClip {
            id: "c_switch".into(),
            aspect_ratio: AspectRatioMode::PodcastSplit,
            vf_base: vf,
            duration_sec: 14.0,
            video_cuts: vec![
                VideoCutSegment { id: 1, src_start: 1.0, src_end: 5.0 },
                VideoCutSegment { id: 2, src_start: 8.0, src_end: 12.0 },
            ],
            ..EditableClip::default()
        };
        let plan = build_editor_filter_plan(&clip, true, Some("_ed.ass"), &[]);
        assert_eq!(plan.video_map, "[vout]");
        assert_eq!(plan.audio_map.as_deref(), Some("[acat]"));
        assert!(plan.filter_complex.contains("vstack"));
        assert!(plan.filter_complex.contains("concat=n=2:v=1:a=1"));
        assert!(plan.filter_complex.contains("ass=_ed.ass[vout]"));
    }
}
