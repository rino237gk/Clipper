use std::fmt::Write as _;

/// Progress update parsed from yt-dlp or ffmpeg stdout/stderr lines.
#[derive(Debug, Clone, PartialEq)]
pub struct ProgressUpdate {
    pub percent: Option<f32>,
    pub speed: Option<String>,
    pub eta: Option<String>,
    pub eta_secs: Option<f64>,
}

/// Parses a timestamp string (`SS`, `MM:SS`, or `HH:MM:SS`, optionally with `.fraction`)
/// into total seconds. Rejects negative or malformed inputs.
pub fn parse_timestamp(input: &str) -> Option<f64> {
    let trimmed = input.trim();
    if trimmed.is_empty() || trimmed.starts_with('-') {
        return None;
    }

    let parts: Vec<&str> = trimmed.split(':').collect();
    if parts.is_empty() || parts.len() > 3 {
        return None;
    }

    match parts.len() {
        1 => {
            let secs: f64 = parts[0].trim().parse().ok()?;
            if secs.is_finite() && secs >= 0.0 {
                Some(secs)
            } else {
                None
            }
        }
        2 => {
            let mins: u64 = parts[0].trim().parse().ok()?;
            let secs: f64 = parts[1].trim().parse().ok()?;
            if secs.is_finite() && (0.0..60.0).contains(&secs) {
                Some((mins as f64) * 60.0 + secs)
            } else {
                None
            }
        }
        3 => {
            let hours: u64 = parts[0].trim().parse().ok()?;
            let mins: u64 = parts[1].trim().parse().ok()?;
            let secs: f64 = parts[2].trim().parse().ok()?;
            if mins < 60 && secs.is_finite() && (0.0..60.0).contains(&secs) {
                Some((hours as f64) * 3600.0 + (mins as f64) * 60.0 + secs)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Formats seconds into a human-friendly display timestamp (`MM:SS` or `HH:MM:SS`).
pub fn format_timestamp(seconds: f64) -> String {
    let clamped = if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.0
    };
    let total_secs = clamped.round() as u64;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;

    if hours > 0 {
        format!("{hours:02}:{mins:02}:{secs:02}")
    } else {
        format!("{mins:02}:{secs:02}")
    }
}

/// Formats seconds for `yt-dlp --download-sections` (`HH:MM:SS` or `HH:MM:SS.d` when fractional).
pub fn format_ytdlp_timestamp(seconds: f64) -> String {
    let clamped = if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.0
    };
    let whole_tenths = (clamped * 10.0).round() as u64;
    let tenths = whole_tenths % 10;
    let total_secs = whole_tenths / 10;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;

    if tenths == 0 {
        format!("{hours:02}:{mins:02}:{secs:02}")
    } else {
        format!("{hours:02}:{mins:02}:{secs:02}.{tenths}")
    }
}

/// Formats seconds into a filename-safe compact tag (e.g. `01m30s` or `1h02m05s`).
pub fn format_filename_time(seconds: f64) -> String {
    let clamped = if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.0
    };
    let total_secs = clamped.round() as u64;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;

    if hours > 0 {
        format!("{hours}h{mins:02}m{secs:02}s")
    } else {
        format!("{mins:02}m{secs:02}s")
    }
}

/// Sanitizes a string for safe Windows filenames: removes illegal characters,
/// collapses whitespace, trims trailing dots/spaces, caps at 100 chars, and falls back to `"video"`.
pub fn sanitize_filename(name: &str) -> String {
    let mut cleaned = String::with_capacity(name.len());
    let mut last_was_space = false;

    for ch in name.chars() {
        let is_illegal = matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')
            || ch.is_control();
        if is_illegal {
            if !last_was_space && !cleaned.is_empty() {
                cleaned.push(' ');
                last_was_space = true;
            }
        } else if ch.is_whitespace() {
            if !last_was_space && !cleaned.is_empty() {
                cleaned.push(' ');
                last_was_space = true;
            }
        } else {
            cleaned.push(ch);
            last_was_space = false;
        }
    }

    let trimmed = cleaned.trim().trim_end_matches(['.', ' ']);
    let mut result = String::new();
    for (idx, ch) in trimmed.chars().enumerate() {
        if idx >= 100 {
            break;
        }
        let _ = result.write_char(ch);
    }

    let final_str = result.trim_end_matches(['.', ' ']).to_string();
    if final_str.is_empty() {
        "video".to_string()
    } else {
        final_str
    }
}

/// Parses a single line of `yt-dlp` or `ffmpeg` output for download/encode progress.
pub fn parse_progress_line(line: &str, clip_duration_secs: Option<f64>) -> Option<ProgressUpdate> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Try yt-dlp progress line: "[download]  45.2% of ~12.34MiB at  2.34MiB/s ETA 00:12"
    if trimmed.contains("[download]") && trimmed.contains('%') {
        let mut percent = None;
        for token in trimmed.split_whitespace() {
            if let Some(num_str) = token.strip_suffix('%') {
                if let Ok(p) = num_str.parse::<f32>() {
                    percent = Some(p.clamp(0.0, 100.0));
                    break;
                }
            }
        }

        let speed = extract_token_after(trimmed, "at").map(|s| s.to_string());
        let eta = extract_token_after(trimmed, "ETA").map(|s| s.to_string());
        let eta_secs = eta.as_deref().and_then(parse_timestamp);

        if percent.is_some() || speed.is_some() || eta.is_some() {
            return Some(ProgressUpdate {
                percent,
                speed,
                eta,
                eta_secs,
            });
        }
    }

    // 2. Try ffmpeg progress line: "frame=  312 fps= 60 ... time=00:00:12.50 bitrate=... speed=2.14x"
    if let Some(time_pos) = trimmed.find("time=") {
        let after_time = &trimmed[time_pos + 5..];
        let time_token = after_time.split_whitespace().next().unwrap_or("");
        if let Some(elapsed_secs) = parse_timestamp(time_token) {
            let percent = clip_duration_secs.and_then(|dur| {
                if dur > 0.0 {
                    Some(((elapsed_secs / dur).clamp(0.0, 1.0) * 100.0) as f32)
                } else {
                    None
                }
            });
            let speed = trimmed.find("speed=").and_then(|idx| {
                let s = trimmed[idx + 6..].split_whitespace().next()?;
                if s.is_empty() || s == "N/A" {
                    None
                } else {
                    Some(s.to_string())
                }
            });

            let speed_mult = speed
                .as_deref()
                .and_then(|s| s.strip_suffix('x'))
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.01);

            let eta_secs = match (clip_duration_secs, speed_mult) {
                (Some(dur), Some(mult)) if dur > 0.0 => {
                    let rem = (dur - elapsed_secs).max(0.0);
                    Some(rem / mult)
                }
                _ => None,
            };
            let eta = eta_secs.map(format_timestamp);

            return Some(ProgressUpdate {
                percent,
                speed,
                eta,
                eta_secs,
            });
        }
    }

    None
}

/// Estimates total render/download wall-clock duration range `(min_secs, max_secs)`
/// before a job starts, based on media duration, cut precision, aspect ratio, and GPU vs CPU encoding.
pub fn estimate_render_duration_secs(
    total_media_secs: f64,
    part_count: usize,
    precise_cut: bool,
    is_gpu: bool,
    is_audio: bool,
    is_full_video: bool,
    is_vertical: bool,
) -> (f64, f64) {
    let dur = if total_media_secs.is_finite() && total_media_secs > 0.0 {
        total_media_secs
    } else {
        0.0
    };
    let startup = (part_count.max(1) as f64) * 2.5;
    let needs_reencode = !is_audio && (is_vertical || (!is_full_video && precise_cut));
    let (lo_mult, hi_mult) = if is_audio {
        (0.05, 0.14)
    } else if !needs_reencode {
        (0.06, 0.16)
    } else if is_vertical {
        if is_gpu {
            (0.24, 0.55)
        } else {
            (0.80, 1.85)
        }
    } else if is_gpu {
        (0.16, 0.40)
    } else {
        (0.55, 1.40)
    };

    let min_s = (startup + dur * lo_mult).max(2.0);
    let max_s = (startup + dur * hi_mult).max(min_s + 2.0);
    (min_s, max_s)
}

/// Companion render duration estimator supporting multiple simultaneous output ratios
/// and optional Whisper AI caption transcription overhead.
#[allow(clippy::too_many_arguments)]
pub fn estimate_multi_ratio_render_secs(
    total_media_secs: f64,
    part_count: usize,
    ratio_count: usize,
    precise_cut: bool,
    is_gpu: bool,
    is_audio: bool,
    is_full_video: bool,
    any_vertical: bool,
    uses_whisper_ai: bool,
) -> (f64, f64) {
    let (base_lo, base_hi) = estimate_render_duration_secs(
        total_media_secs,
        part_count,
        precise_cut,
        is_gpu,
        is_audio,
        is_full_video,
        any_vertical,
    );
    if is_audio {
        return (base_lo, base_hi);
    }

    let extra_ratios = ratio_count.saturating_sub(1) as f64;
    let dur = if total_media_secs.is_finite() && total_media_secs > 0.0 {
        total_media_secs
    } else {
        0.0
    };
    let (per_ratio_lo, per_ratio_hi) = if is_gpu { (0.14, 0.35) } else { (0.50, 1.25) };
    let extra_lo = extra_ratios * (1.5 * part_count.max(1) as f64 + dur * per_ratio_lo);
    let extra_hi = extra_ratios * (2.5 * part_count.max(1) as f64 + dur * per_ratio_hi);

    let (ai_lo, ai_hi) = if uses_whisper_ai {
        (dur * 0.15 + 2.0, dur * 0.40 + 5.0)
    } else {
        (0.0, 0.0)
    };

    let lo = (base_lo + extra_lo + ai_lo).max(2.0);
    let hi = (base_hi + extra_hi + ai_hi).max(lo + 2.0);
    (lo, hi)
}

/// Parses an SRT timestamp (`HH:MM:SS,mmm` or `HH:MM:SS.mmm`) into seconds.
pub fn parse_srt_timestamp(s: &str) -> Option<f64> {
    let normalized = s.trim().replace(',', ".");
    parse_timestamp(&normalized)
}

/// Formats seconds into standard SRT timestamp format (`HH:MM:SS,mmm`).
pub fn format_srt_timestamp(secs: f64) -> String {
    let clamped = if secs.is_finite() && secs > 0.0 {
        secs
    } else {
        0.0
    };
    let total_millis = (clamped * 1000.0).round() as u64;
    let millis = total_millis % 1000;
    let total_secs = total_millis / 1000;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    format!("{hours:02}:{mins:02}:{s:02},{millis:03}")
}

/// Filters SRT cues overlapping `[start_sec, end_sec]`, shifts timestamps to `00:00:00,000`,
/// and renumbers cues starting from `1`.
pub fn slice_and_shift_srt(srt_content: &str, start_sec: f64, end_sec: f64) -> String {
    let normalized = srt_content.replace("\r\n", "\n").replace('\r', "\n");
    let clip_dur = (end_sec - start_sec).max(0.0);
    if clip_dur <= 0.0 {
        return String::new();
    }

    let mut out = String::new();
    let mut cue_idx = 1_usize;

    for raw_block in normalized.split("\n\n") {
        let lines: Vec<&str> = raw_block
            .lines()
            .map(str::trim_end)
            .filter(|l| !l.trim().is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }

        let Some(arrow_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let timing_line = lines[arrow_idx];
        let Some((lhs, rhs_full)) = timing_line.split_once("-->") else {
            continue;
        };
        let rhs = rhs_full.split_whitespace().next().unwrap_or("");
        let (Some(cue_start), Some(cue_end)) = (parse_srt_timestamp(lhs), parse_srt_timestamp(rhs))
        else {
            continue;
        };

        if cue_end <= start_sec || cue_start >= end_sec {
            continue;
        }

        let shifted_start = (cue_start - start_sec).max(0.0);
        let shifted_end = (cue_end - start_sec).min(clip_dur);
        if shifted_end <= shifted_start {
            continue;
        }

        let text_lines = &lines[arrow_idx + 1..];
        if text_lines.is_empty() {
            continue;
        }

        let _ = writeln!(
            out,
            "{cue_idx}\n{} --> {}\n{}\n",
            format_srt_timestamp(shifted_start),
            format_srt_timestamp(shifted_end),
            text_lines.join("\n")
        );
        cue_idx += 1;
    }

    out.trim_end().to_string()
}

/// Formats seconds into a compact Indonesian duration string (e.g. `18 dtk`, `1 mnt 24 dtk`, `1 jam 5 mnt`).
pub fn format_compact_duration_id(seconds: f64) -> String {
    let clamped = if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.0
    };
    let total_secs = clamped.round() as u64;
    if total_secs < 60 {
        return format!("{total_secs} dtk");
    }
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;

    if hours == 0 {
        if secs == 0 {
            format!("{mins} mnt")
        } else {
            format!("{mins} mnt {secs} dtk")
        }
    } else if mins == 0 {
        format!("{hours} jam")
    } else {
        format!("{hours} jam {mins} mnt")
    }
}

/// Formats an estimated `(min_secs, max_secs)` range cleanly in Bahasa Indonesia.
pub fn format_duration_range_id(min_secs: f64, max_secs: f64) -> String {
    if max_secs.is_finite() && max_secs < 60.0 {
        format!(
            "~{}–{} dtk",
            min_secs.max(0.0).round() as u64,
            max_secs.max(0.0).round() as u64
        )
    } else {
        format!(
            "~{} – {}",
            format_compact_duration_id(min_secs),
            format_compact_duration_id(max_secs)
        )
    }
}

fn extract_token_after<'a>(line: &'a str, marker: &str) -> Option<&'a str> {
    let mut iter = line.split_whitespace();
    while let Some(tok) = iter.next() {
        if tok == marker {
            let val = iter.next()?;
            if val != "Unknown" && val != "N/A" {
                return Some(val);
            }
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_timestamp() {
        assert_eq!(parse_timestamp("45"), Some(45.0));
        assert_eq!(parse_timestamp("01:30"), Some(90.0));
        assert_eq!(parse_timestamp("1:02:03.5"), Some(3723.5));
        assert_eq!(parse_timestamp("00:00:12.50"), Some(12.5));
        assert_eq!(parse_timestamp("-5"), None);
        assert_eq!(parse_timestamp("01:60"), None);
        assert_eq!(parse_timestamp("1:2:3:4"), None);
        assert_eq!(parse_timestamp(""), None);
    }

    #[test]
    fn test_format_timestamps() {
        assert_eq!(format_timestamp(0.0), "00:00");
        assert_eq!(format_timestamp(90.0), "01:30");
        assert_eq!(format_timestamp(3723.0), "01:02:03");

        assert_eq!(format_ytdlp_timestamp(90.0), "00:01:30");
        assert_eq!(format_ytdlp_timestamp(90.5), "00:01:30.5");

        assert_eq!(format_filename_time(90.0), "01m30s");
        assert_eq!(format_filename_time(3725.0), "1h02m05s");
    }

    #[test]
    fn test_sanitize_filename() {
        assert_eq!(
            sanitize_filename(r#"Video: <Test> / "Demo" | Part? 1..."#),
            "Video Test Demo Part 1"
        );
        assert_eq!(sanitize_filename("   ***   "), "video");
        let long = "a".repeat(150);
        assert_eq!(sanitize_filename(&long).len(), 100);
    }

    #[test]
    fn test_parse_ytdlp_progress() {
        let line = "[download]  45.2% of ~ 12.34MiB at  2.34MiB/s ETA 00:12";
        let upd = parse_progress_line(line, None).expect("should parse ytdlp");
        assert!((upd.percent.unwrap() - 45.2).abs() < 0.01);
        assert_eq!(upd.speed.as_deref(), Some("2.34MiB/s"));
        assert_eq!(upd.eta.as_deref(), Some("00:12"));
        assert_eq!(upd.eta_secs, Some(12.0));
    }

    #[test]
    fn test_parse_ffmpeg_progress() {
        let line = "frame=  312 fps= 60 q=28.0 size=   1024kB time=00:00:12.50 bitrate= 671.1kbits/s speed=2.14x";
        let upd = parse_progress_line(line, Some(25.0)).expect("should parse ffmpeg");
        assert!((upd.percent.unwrap() - 50.0).abs() < 0.1);
        assert_eq!(upd.speed.as_deref(), Some("2.14x"));
        assert_eq!(upd.eta.as_deref(), Some("00:06"));
        assert!((upd.eta_secs.unwrap() - 5.841).abs() < 0.05);
    }

    #[test]
    fn test_estimate_render_duration_and_format() {
        let (gpu_lo, gpu_hi) =
            estimate_render_duration_secs(60.0, 1, true, true, false, false, false);
        let (cpu_lo, cpu_hi) =
            estimate_render_duration_secs(60.0, 1, true, false, false, false, false);
        let (fast_lo, fast_hi) =
            estimate_render_duration_secs(60.0, 1, false, true, false, false, false);
        let (vert_lo, vert_hi) =
            estimate_render_duration_secs(60.0, 1, true, true, false, false, true);

        assert!(gpu_lo < cpu_lo && gpu_hi < cpu_hi);
        assert!(fast_lo < gpu_lo && fast_hi < gpu_hi);
        assert!(vert_lo > gpu_lo && vert_hi > gpu_hi);

        assert_eq!(format_duration_range_id(10.0, 24.0), "~10–24 dtk");
        assert_eq!(format_duration_range_id(65.0, 120.0), "~1 mnt 5 dtk – 2 mnt");
    }

    #[test]
    fn test_slice_and_shift_srt() {
        let srt = "1\r\n00:00:05,000 --> 00:00:09,000\r\nSebelum\r\n\r\n2\r\n00:00:12,500 --> 00:00:16,000\r\nMasuk klip\r\n\r\n3\r\n00:00:24,000 --> 00:00:32,000\r\nTerpotong akhir\r\n";
        let sliced = slice_and_shift_srt(srt, 10.0, 28.0);
        assert!(!sliced.contains("Sebelum"));
        assert!(sliced.starts_with("1\n00:00:02,500 --> 00:00:06,000\nMasuk klip"));
        assert!(sliced.contains("2\n00:00:14,000 --> 00:00:18,000\nTerpotong akhir"));
    }
}
