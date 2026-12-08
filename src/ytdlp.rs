use crate::captions::{
    cleanup_whisper_temp_files, generate_capcut_ass, parse_vtt_to_srt, srt_to_timed_words,
    timed_words_to_srt, transcribe_clip_with_whisper, TimedWord, WHISPER_OUT_JSON, WHISPER_OUT_SRT,
    WHISPER_WAV_FILENAME,
};
use crate::config::{
    AspectRatioMode, BrowserCookieSource, QualityPreset, SubtitleLang, SubtitleMode, WebcamCorner,
};
use crate::gaming::{
    analyze_gaming_webcam, format_gaming_sendcmd_script, GAMING_AUTO_WEBCAM_VF,
    GAMING_CAM_CMD_FILENAME,
};
use crate::local_video::{
    ratio_output_path, run_ffmpeg_render_ratio, run_local_download_job, FfmpegRunError,
    SubtitleBurnSpec,
};
use crate::podcast::{
    analyze_podcast_speakers, format_sendcmd_script, CAM_CMD_FILENAME, PODCAST_AUTO_SPEAKER_VF,
};
use crate::time_utils::{
    format_filename_time, format_ytdlp_timestamp, parse_progress_line, sanitize_filename,
    slice_and_shift_srt,
};
use crate::tools::{resolve_job_output_dir, GpuEncoder, ToolsState, CREATE_NO_WINDOW};
use image::imageops::FilterType;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot};

/// A YouTube chapter extracted from video metadata.
#[derive(Debug, Clone)]
pub struct Chapter {
    pub title: String,
    pub start_time: f64,
    pub end_time: f64,
}

/// Single storyboard sprite sheet fragment from YouTube metadata.
#[derive(Debug, Clone)]
pub struct StoryboardFragment {
    pub url: String,
    pub duration: f64,
}

/// Best-resolution storyboard metadata extracted from `yt-dlp` JSON formats.
#[derive(Debug, Clone)]
pub struct StoryboardInfo {
    pub tile_width: u32,
    pub tile_height: u32,
    pub rows: u32,
    pub columns: u32,
    pub fps: f64,
    pub fragments: Vec<StoryboardFragment>,
}

/// Grid position of a frame within a storyboard fragment sprite sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoryboardFrame {
    pub fragment_index: usize,
    pub row: u32,
    pub col: u32,
}

impl StoryboardInfo {
    /// Resolves a video timestamp (in seconds) into `(fragment_index, row, col)`.
    pub fn lookup_frame(&self, sec: f64) -> Option<StoryboardFrame> {
        if self.fragments.is_empty() || self.rows == 0 || self.columns == 0 || self.fps <= 0.0 {
            return None;
        }

        let target = sec.max(0.0);
        let mut elapsed = 0.0_f64;
        let mut chosen_idx = self.fragments.len() - 1;
        let mut local_t = self.fragments[chosen_idx].duration.max(0.0);

        for (idx, frag) in self.fragments.iter().enumerate() {
            let frag_dur = frag.duration.max(0.0);
            if target < elapsed + frag_dur || idx == self.fragments.len() - 1 {
                chosen_idx = idx;
                local_t = (target - elapsed).clamp(0.0, frag_dur);
                break;
            }
            elapsed += frag_dur;
        }

        let frames_per_sheet = (self.rows * self.columns).max(1);
        let frag_dur = self.fragments[chosen_idx].duration.max(0.1);
        let max_frames_in_frag =
            ((frag_dur * self.fps).ceil() as u32).clamp(1, frames_per_sheet);
        let frame_idx = ((local_t * self.fps).floor() as u32).min(max_frames_in_frag - 1);

        Some(StoryboardFrame {
            fragment_index: chosen_idx,
            row: frame_idx / self.columns,
            col: frame_idx % self.columns,
        })
    }
}

/// Origin of the loaded media (YouTube URL or local file on disk).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoSource {
    YouTube(String),
    LocalFile(PathBuf),
}

impl Default for VideoSource {
    fn default() -> Self {
        VideoSource::YouTube(String::new())
    }
}

/// Normalized Most-Replayed intensity marker from YouTube metadata.
#[derive(Debug, Clone, Copy)]
pub struct HeatmapPoint {
    pub start_time: f64,
    pub end_time: f64,
    pub value: f64,
}

/// A single entry expanded from a playlist or multi-link input.
#[derive(Debug, Clone)]
pub struct PlaylistEntry {
    pub url: String,
    pub title: String,
    pub duration: Option<f64>,
}

/// Direct subtitle track metadata extracted from `yt-dlp --dump-single-json`.
#[derive(Debug, Clone)]
pub struct SubtitleTrack {
    pub lang: String,
    pub is_auto: bool,
    pub ext: String,
    pub url: String,
}

/// Direct playable preview stream URL(s) extracted from `yt-dlp` JSON `formats`.
#[derive(Debug, Clone)]
pub struct PreviewStreamUrls {
    pub video_url: String,
    /// `None` when `video_url` is a muxed stream containing both video and audio (e.g. itag 18).
    /// `Some(url)` when video and audio are separate DASH streams.
    pub audio_url: Option<String>,
    pub user_agent: Option<String>,
}

/// Fetched video metadata (YouTube or local file).
#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub source: VideoSource,
    pub url: String,
    pub title: String,
    pub uploader: String,
    pub duration: f64,
    pub thumbnail_url: Option<String>,
    pub chapters: Vec<Chapter>,
    pub available_heights: Vec<u32>,
    pub storyboard: Option<StoryboardInfo>,
    pub preview_stream: Option<PreviewStreamUrls>,
    pub heatmap: Vec<HeatmapPoint>,
    pub subtitle_tracks: Vec<SubtitleTrack>,
}

/// A single user-defined clip range inside the video.
#[derive(Debug, Clone)]
pub struct ClipPart {
    pub label: String,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Whether to download one or more cut parts, or the entire video.
#[derive(Debug, Clone)]
pub enum DownloadMode {
    Clips(Vec<ClipPart>),
    FullVideo,
}

/// Complete download job specification sent from the UI to the async worker.
#[derive(Debug, Clone)]
pub struct DownloadRequest {
    pub source: VideoSource,
    pub url: String,
    pub video_title: String,
    pub total_duration: f64,
    pub mode: DownloadMode,
    pub quality: QualityPreset,
    pub precise_cut: bool,
    pub aspect_ratios: Vec<AspectRatioMode>,
    pub webcam_corner: WebcamCorner,
    pub subtitle_mode: SubtitleMode,
    pub subtitle_lang: SubtitleLang,
    pub browser_cookies: BrowserCookieSource,
    pub subfolder_per_video: bool,
    pub encoder: GpuEncoder,
    pub output_dir: PathBuf,
    pub tools: ToolsState,
    pub enable_ejs_remote: bool,
    pub subtitle_tracks: Vec<SubtitleTrack>,
}

impl DownloadRequest {
    /// Returns deduplicated target aspect ratios in canonical order (always `[Original]` for MP3).
    pub fn resolved_ratios(&self) -> Vec<AspectRatioMode> {
        if self.quality == QualityPreset::AudioMp3 {
            return vec![AspectRatioMode::Original];
        }
        let mut out = Vec::new();
        for &cand in &AspectRatioMode::ALL {
            if self.aspect_ratios.contains(&cand) && !out.contains(&cand) {
                out.push(cand);
            }
        }
        if out.is_empty() {
            out.push(AspectRatioMode::Original);
        }
        out
    }
}

/// Events streamed back to the UI during a download job.
#[derive(Debug, Clone)]
pub enum DownloadEvent {
    StartedPart {
        index: usize,
        total: usize,
        label: String,
        encoder: GpuEncoder,
    },
    EncoderFallback {
        from: GpuEncoder,
        to: GpuEncoder,
    },
    Progress {
        index: usize,
        total: usize,
        label: String,
        percent: Option<f32>,
        speed: Option<String>,
        eta: Option<String>,
        eta_secs: Option<f64>,
    },
    Log(String),
    PartFinished {
        index: usize,
        output_path: Option<PathBuf>,
    },
    AllFinished {
        saved_count: usize,
        output_dir: PathBuf,
    },
    Cancelled,
    Error(String),
}

const FFMPEG_INPUT_NET_ARGS: &str =
    "ffmpeg_i:-rw_timeout 15000000 -reconnect 1 -reconnect_streamed 1 -reconnect_on_network_error 1 -reconnect_delay_max 5";
const FORMAT_SORT_PREFER_H264: &str = "res,vcodec:h264,proto:https,fps,acodec:aac";
const FORMAT_SORT_SAFE_HTTPS_H264: &str = "proto:https,vcodec:h264,res,fps,acodec:aac";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DownloadCompatMode {
    Normal,
    SafeSectionCopy,
}

/// Builds common `yt-dlp` flags integrating IPv4, Deno (`--js-runtimes`), FFmpeg (`--ffmpeg-location`), and browser cookies.
pub fn build_base_args(
    tools: &ToolsState,
    enable_ejs_remote: bool,
    cookies: BrowserCookieSource,
) -> Vec<String> {
    build_base_args_inner(tools, enable_ejs_remote, cookies, true)
}

fn build_base_args_inner(
    tools: &ToolsState,
    enable_ejs_remote: bool,
    cookies: BrowserCookieSource,
    no_playlist: bool,
) -> Vec<String> {
    let mut args = vec!["--force-ipv4".to_string()];
    if no_playlist {
        args.push("--no-playlist".to_string());
    }

    if let Some(browser) = cookies.ytdlp_arg() {
        args.push("--cookies-from-browser".to_string());
        args.push(browser.to_string());
    }

    if let Some(deno_path) = &tools.deno.path {
        args.push("--js-runtimes".to_string());
        args.push(format!("deno:{}", deno_path.display()));
        if enable_ejs_remote {
            args.push("--remote-components".to_string());
            args.push("ejs:github".to_string());
        }
    }

    if let Some(ffmpeg_path) = &tools.ffmpeg.path {
        let loc = ffmpeg_path.parent().unwrap_or(ffmpeg_path);
        args.push("--ffmpeg-location".to_string());
        args.push(loc.display().to_string());
    }

    args
}

#[cfg(test)]
pub fn build_download_args(
    req: &DownloadRequest,
    clip: Option<&ClipPart>,
    effective_output_dir: &Path,
) -> Vec<String> {
    build_download_args_with_mode(req, clip, effective_output_dir, DownloadCompatMode::Normal)
}

pub(crate) fn build_download_args_with_mode(
    req: &DownloadRequest,
    clip: Option<&ClipPart>,
    effective_output_dir: &Path,
    mode: DownloadCompatMode,
) -> Vec<String> {
    let mut args = build_base_args(&req.tools, req.enable_ejs_remote, req.browser_cookies);
    args.push("--newline".to_string());
    args.push("--progress".to_string());

    let safe_copy = mode == DownloadCompatMode::SafeSectionCopy;
    match req.quality {
        QualityPreset::BestMp4 => {
            args.push("-f".to_string());
            if safe_copy {
                args.push(
                    "bv*[vcodec^=avc1][ext=mp4]+ba[ext=m4a]/bv*[vcodec!*=av01][ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*[vcodec!*=av01]+ba/b"
                        .to_string(),
                );
            } else {
                args.push("bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b".to_string());
            }
            args.push("--merge-output-format".to_string());
            args.push("mp4".to_string());
            args.push("-S".to_string());
            args.push(
                if safe_copy {
                    FORMAT_SORT_SAFE_HTTPS_H264
                } else {
                    FORMAT_SORT_PREFER_H264
                }
                .to_string(),
            );
        }
        QualityPreset::P1080 => {
            args.push("-f".to_string());
            if safe_copy {
                args.push(
                    "bv*[height<=1080][vcodec^=avc1][ext=mp4]+ba[ext=m4a]/bv*[height<=1080][vcodec!*=av01][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*[height<=1080][vcodec!*=av01]+ba/b"
                        .to_string(),
                );
            } else {
                args.push(
                    "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b"
                        .to_string(),
                );
            }
            args.push("--merge-output-format".to_string());
            args.push("mp4".to_string());
            args.push("-S".to_string());
            args.push(
                if safe_copy {
                    FORMAT_SORT_SAFE_HTTPS_H264
                } else {
                    FORMAT_SORT_PREFER_H264
                }
                .to_string(),
            );
        }
        QualityPreset::P720 => {
            args.push("-f".to_string());
            if safe_copy {
                args.push(
                    "bv*[height<=720][vcodec^=avc1][ext=mp4]+ba[ext=m4a]/bv*[height<=720][vcodec!*=av01][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/bv*[height<=720][vcodec!*=av01]+ba/b"
                        .to_string(),
                );
            } else {
                args.push(
                    "bv*[height<=720][ext=mp4]+ba[ext=m4a]/bv*[height<=720]+ba/b[height<=720]/b"
                        .to_string(),
                );
            }
            args.push("--merge-output-format".to_string());
            args.push("mp4".to_string());
            args.push("-S".to_string());
            args.push(
                if safe_copy {
                    FORMAT_SORT_SAFE_HTTPS_H264
                } else {
                    FORMAT_SORT_PREFER_H264
                }
                .to_string(),
            );
        }
        QualityPreset::P480 => {
            args.push("-f".to_string());
            if safe_copy {
                args.push(
                    "bv*[height<=480][vcodec^=avc1][ext=mp4]+ba[ext=m4a]/bv*[height<=480][vcodec!*=av01][ext=mp4]+ba[ext=m4a]/b[height<=480][ext=mp4]/bv*[height<=480][vcodec!*=av01]+ba/b"
                        .to_string(),
                );
            } else {
                args.push(
                    "bv*[height<=480][ext=mp4]+ba[ext=m4a]/bv*[height<=480]+ba/b[height<=480]/b"
                        .to_string(),
                );
            }
            args.push("--merge-output-format".to_string());
            args.push("mp4".to_string());
            args.push("-S".to_string());
            args.push(
                if safe_copy {
                    FORMAT_SORT_SAFE_HTTPS_H264
                } else {
                    FORMAT_SORT_PREFER_H264
                }
                .to_string(),
            );
        }
        QualityPreset::AudioMp3 => {
            args.push("-f".to_string());
            args.push("ba/b".to_string());
            args.push("-x".to_string());
            args.push("--audio-format".to_string());
            args.push("mp3".to_string());
            args.push("--audio-quality".to_string());
            args.push("0".to_string());
        }
    }

    let ratios = req.resolved_ratios();
    let safe_title = sanitize_filename(&req.video_title);

    let output_template = if let Some(part) = clip {
        args.push("--download-sections".to_string());
        args.push(format!(
            "*{}-{}",
            format_ytdlp_timestamp(part.start_sec),
            format_ytdlp_timestamp(part.end_sec)
        ));
        // Bake static framing directly in yt-dlp only when single-ratio + no subtitle burn-in + Normal mode.
        let static_vf = if !safe_copy && ratios.len() == 1 && req.subtitle_mode == SubtitleMode::Off
        {
            ratios[0].ffmpeg_vf_with_webcam(req.webcam_corner)
        } else {
            None
        };
        let force_reencode = !safe_copy
            && req.quality != QualityPreset::AudioMp3
            && (req.precise_cut || static_vf.is_some());
        if force_reencode {
            args.push("--force-keyframes-at-cuts".to_string());
        }
        args.push("--downloader-args".to_string());
        args.push(FFMPEG_INPUT_NET_ARGS.to_string());
        if force_reencode {
            if let Some(out_args) = req.encoder.build_ytdlp_ffmpeg_o_arg(static_vf.as_deref()) {
                args.push("--downloader-args".to_string());
                args.push(out_args);
            }
        }

        let safe_label = sanitize_filename(&part.label);
        let start_tag = format_filename_time(part.start_sec);
        let end_tag = format_filename_time(part.end_sec);
        effective_output_dir.join(format!(
            "{safe_title} - {safe_label} ({start_tag}_{end_tag}).%(ext)s"
        ))
    } else {
        effective_output_dir.join(format!("{safe_title}.%(ext)s"))
    };

    args.push("-o".to_string());
    args.push(output_template.display().to_string());
    args.push(req.url.clone());
    args
}

/// Fetches video metadata using `yt-dlp --dump-single-json`.
pub async fn fetch_video_info(
    url: &str,
    tools: &ToolsState,
    enable_ejs_remote: bool,
    cookies: BrowserCookieSource,
) -> Result<VideoInfo, String> {
    let trimmed_url = url.trim();
    if trimmed_url.is_empty() {
        return Err("Masukkan link YouTube terlebih dahulu.".to_string());
    }

    let ytdlp_path = tools.ytdlp.path.as_ref().ok_or_else(|| {
        "yt-dlp tidak ditemukan. Pastikan yt-dlp sudah terpasang atau atur lokasinya di Pengaturan Alat."
            .to_string()
    })?;

    let mut args = build_base_args(tools, enable_ejs_remote, cookies);
    args.extend([
        "--dump-single-json".to_string(),
        "--no-warnings".to_string(),
        "--skip-download".to_string(),
        trimmed_url.to_string(),
    ]);

    let mut cmd = Command::new(ytdlp_path);
    cmd.args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = cmd
        .output()
        .await
        .map_err(|e| format!("Gagal menjalankan yt-dlp: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(friendly_ytdlp_error(&stderr));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let json: Value = serde_json::from_str(&stdout)
        .map_err(|e| format!("Gagal membaca informasi video dari yt-dlp: {e}"))?;

    let title = json
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or("Video YouTube")
        .to_string();
    let uploader = json
        .get("uploader")
        .or_else(|| json.get("channel"))
        .and_then(|v| v.as_str())
        .unwrap_or("Tidak diketahui")
        .to_string();
    let duration = json
        .get("duration")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let thumbnail_url = json
        .get("thumbnail")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| {
            json.get("thumbnails")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.last())
                .and_then(|item| item.get("url"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        });

    let mut chapters = Vec::new();
    if let Some(ch_arr) = json.get("chapters").and_then(|v| v.as_array()) {
        for ch in ch_arr {
            let ch_title = ch
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("Chapter")
                .to_string();
            let start = ch.get("start_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let end = ch
                .get("end_time")
                .and_then(|v| v.as_f64())
                .unwrap_or(duration);
            if end > start {
                chapters.push(Chapter {
                    title: ch_title,
                    start_time: start,
                    end_time: end,
                });
            }
        }
    }

    let mut heights: Vec<u32> = Vec::new();
    let formats_slice = json.get("formats").and_then(|v| v.as_array());
    let storyboard = formats_slice.and_then(|formats| {
        for fmt in formats {
            if let Some(h) = fmt.get("height").and_then(|v| v.as_u64()) {
                let h_u32 = h as u32;
                if h_u32 >= 144 && !heights.contains(&h_u32) {
                    heights.push(h_u32);
                }
            }
        }
        parse_best_storyboard(formats)
    });
    let preview_stream = formats_slice.and_then(|formats| parse_preview_stream_urls(formats));
    heights.sort_unstable();
    heights.reverse();

    let mut heatmap = Vec::new();
    if let Some(hm_arr) = json.get("heatmap").and_then(|v| v.as_array()) {
        for item in hm_arr {
            let start = item.get("start_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let end = item.get("end_time").and_then(|v| v.as_f64()).unwrap_or(start);
            let val = item.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0);
            if end > start && val.is_finite() {
                heatmap.push(HeatmapPoint {
                    start_time: start,
                    end_time: end,
                    value: val.clamp(0.0, 1.0),
                });
            }
        }
    }

    let subtitle_tracks = extract_subtitle_tracks_from_json(&json);

    Ok(VideoInfo {
        source: VideoSource::YouTube(trimmed_url.to_string()),
        url: trimmed_url.to_string(),
        title,
        uploader,
        duration,
        thumbnail_url,
        chapters,
        available_heights: heights,
        storyboard,
        preview_stream,
        heatmap,
        subtitle_tracks,
    })
}

/// Extracts `vtt`/`srt` subtitle track URLs (`id*` / `en*`) from `yt-dlp` JSON `subtitles` & `automatic_captions`.
pub fn extract_subtitle_tracks_from_json(json: &Value) -> Vec<SubtitleTrack> {
    let mut tracks = Vec::new();
    for (field, is_auto) in [("subtitles", false), ("automatic_captions", true)] {
        let Some(map) = json.get(field).and_then(|v| v.as_object()) else {
            continue;
        };
        for (lang_key, list_val) in map {
            let lower_lang = lang_key.to_ascii_lowercase();
            let is_supported = lower_lang == "id"
                || lower_lang.starts_with("id-")
                || lower_lang == "en"
                || lower_lang.starts_with("en-");
            if !is_supported {
                continue;
            }
            let Some(arr) = list_val.as_array() else {
                continue;
            };
            for item in arr {
                let Some(ext) = item.get("ext").and_then(|v| v.as_str()) else {
                    continue;
                };
                let Some(url) = item.get("url").and_then(|v| v.as_str()) else {
                    continue;
                };
                if (ext.eq_ignore_ascii_case("vtt") || ext.eq_ignore_ascii_case("srt"))
                    && (url.starts_with("http://") || url.starts_with("https://"))
                {
                    tracks.push(SubtitleTrack {
                        lang: lower_lang.clone(),
                        is_auto,
                        ext: ext.to_ascii_lowercase(),
                        url: url.to_string(),
                    });
                }
            }
        }
    }
    tracks
}

/// Ranks available subtitle tracks by manual-first, preferred language, and `srt` > `vtt`.
pub fn select_best_subtitle_tracks<'a>(
    tracks: &'a [SubtitleTrack],
    lang: SubtitleLang,
) -> Vec<&'a SubtitleTrack> {
    let mut scored: Vec<(i32, &'a SubtitleTrack)> = tracks
        .iter()
        .filter_map(|t| {
            let is_id = t.lang == "id" || t.lang.starts_with("id-");
            let is_en = t.lang == "en" || t.lang.starts_with("en-");
            let lang_score = match lang {
                SubtitleLang::Id if is_id => {
                    if t.lang == "id" { 60 } else { 50 }
                }
                SubtitleLang::En if is_en => {
                    if t.lang == "en" { 60 } else { 50 }
                }
                SubtitleLang::IdEn => {
                    if is_id {
                        if t.lang == "id" { 70 } else { 60 }
                    } else if is_en {
                        if t.lang == "en" { 50 } else { 40 }
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            let manual_bonus = if t.is_auto { 0 } else { 100 };
            let ext_bonus = if t.ext == "srt" { 10 } else { 5 };
            Some((manual_bonus + lang_score + ext_bonus, t))
        })
        .collect();

    scored.sort_by(|a, b| b.0.cmp(&a.0));
    scored.into_iter().take(3).map(|(_, t)| t).collect()
}

/// Expands multi-line URLs and YouTube playlist links into individual queue entries (capped at 50 items per playlist).
pub async fn expand_playlist_or_urls(
    raw_input: &str,
    tools: &ToolsState,
    enable_ejs_remote: bool,
    cookies: BrowserCookieSource,
) -> Result<Vec<PlaylistEntry>, String> {
    let raw_urls: Vec<&str> = raw_input
        .split_whitespace()
        .map(str::trim)
        .filter(|s| s.starts_with("http://") || s.starts_with("https://"))
        .collect();

    if raw_urls.is_empty() {
        return Err("Tempel minimal satu link YouTube atau link playlist yang valid.".to_string());
    }

    let ytdlp_path = tools.ytdlp.path.as_ref().ok_or_else(|| {
        "yt-dlp tidak ditemukan. Buka Pengaturan Alat terlebih dahulu.".to_string()
    })?;

    let mut result = Vec::new();
    for raw_url in raw_urls {
        let lower = raw_url.to_lowercase();
        if lower.contains("list=") || lower.contains("/playlist") {
            let mut args = build_base_args_inner(tools, enable_ejs_remote, cookies, false);
            args.extend([
                "--flat-playlist".to_string(),
                "--dump-single-json".to_string(),
                "--playlist-end".to_string(),
                "50".to_string(),
                "--no-warnings".to_string(),
                raw_url.to_string(),
            ]);

            let mut cmd = Command::new(ytdlp_path);
            cmd.args(&args)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            #[cfg(windows)]
            cmd.creation_flags(CREATE_NO_WINDOW);

            let output = cmd
                .output()
                .await
                .map_err(|e| format!("Gagal membaca playlist: {e}"))?;

            if output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                if let Ok(json) = serde_json::from_str::<Value>(&stdout) {
                    if let Some(entries) = json.get("entries").and_then(|v| v.as_array()) {
                        for entry in entries.iter().take(50) {
                            let id_or_url = entry
                                .get("webpage_url")
                                .or_else(|| entry.get("url"))
                                .or_else(|| entry.get("id"))
                                .and_then(|v| v.as_str());
                            let Some(raw_item) = id_or_url else {
                                continue;
                            };
                            let item_url = if raw_item.starts_with("http") {
                                raw_item.to_string()
                            } else {
                                format!("https://www.youtube.com/watch?v={raw_item}")
                            };
                            let title = entry
                                .get("title")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty() && *s != "[Deleted video]")
                                .unwrap_or(&item_url)
                                .to_string();
                            let duration = entry.get("duration").and_then(|v| v.as_f64());
                            result.push(PlaylistEntry {
                                url: item_url,
                                title,
                                duration,
                            });
                        }
                        continue;
                    }
                }
            }
        }

        result.push(PlaylistEntry {
            url: raw_url.to_string(),
            title: raw_url.to_string(),
            duration: None,
        });
    }

    if result.is_empty() {
        return Err("Tidak ada video yang bisa ditambahkan dari link tersebut.".to_string());
    }
    Ok(result)
}

/// Ranked high-replay moment derived from YouTube Most-Replayed heatmap data.
#[derive(Debug, Clone)]
pub struct ViralRecommendation {
    pub rank: usize,
    pub peak_sec: f64,
    pub start_sec: f64,
    pub end_sec: f64,
    pub intensity: f64,
}

/// Extracts ranked non-overlapping high-replay recommendations from YouTube's Most-Replayed `heatmap`.
/// Uses 3-point smoothing + local maxima detection and frames each clip with a ~35% lead-in before the peak.
pub fn extract_viral_recommendations(
    heatmap: &[HeatmapPoint],
    total_duration: f64,
    count: usize,
    clip_secs: f64,
) -> Vec<ViralRecommendation> {
    if heatmap.is_empty() || count == 0 || total_duration <= 1.0 {
        return Vec::new();
    }

    let mut points: Vec<&HeatmapPoint> = heatmap
        .iter()
        .filter(|h| h.end_time > h.start_time && h.value.is_finite())
        .collect();
    if points.is_empty() {
        return Vec::new();
    }
    points.sort_by(|a, b| a.start_time.total_cmp(&b.start_time));

    let max_val = points
        .iter()
        .map(|h| h.value.max(0.0))
        .fold(0.0_f64, f64::max)
        .max(1e-6);

    let len = points.len();
    let mut smoothed = Vec::with_capacity(len);
    for i in 0..len {
        let prev = if i > 0 { points[i - 1].value } else { points[i].value };
        let cur = points[i].value;
        let next = if i + 1 < len { points[i + 1].value } else { points[i].value };
        smoothed.push(0.2 * prev + 0.6 * cur + 0.2 * next);
    }

    let mut local_max: Vec<(f64, f64, f64)> = Vec::new();
    for i in 0..len {
        let is_peak = (i == 0 || smoothed[i] >= smoothed[i - 1])
            && (i + 1 == len || smoothed[i] >= smoothed[i + 1]);
        if is_peak && points[i].value > 0.12 * max_val {
            let peak_sec = ((points[i].start_time + points[i].end_time) * 0.5).clamp(0.0, total_duration);
            local_max.push((peak_sec, smoothed[i], points[i].value));
        }
    }

    let mut candidates = if local_max.len() >= count {
        local_max
    } else {
        points
            .iter()
            .enumerate()
            .map(|(i, h)| {
                let peak_sec = ((h.start_time + h.end_time) * 0.5).clamp(0.0, total_duration);
                (peak_sec, smoothed[i], h.value)
            })
            .collect()
    };

    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));

    let target_len = clip_secs.max(5.0).min(total_duration);
    let min_gap = (target_len * 0.85).max(12.0);
    let mut picked: Vec<(f64, f64)> = Vec::new();
    for (peak_sec, _score, raw_val) in candidates {
        if picked.len() >= count {
            break;
        }
        if picked.iter().all(|(p, _)| (p - peak_sec).abs() >= min_gap) {
            picked.push((peak_sec, raw_val));
        }
    }

    picked
        .into_iter()
        .enumerate()
        .map(|(i, (peak_sec, raw_val))| {
            let mut start = (peak_sec - target_len * 0.35).max(0.0);
            let mut end = start + target_len;
            if end > total_duration {
                end = total_duration;
                start = (end - target_len).max(0.0);
            }
            let start_rounded = start.round();
            let end_rounded = end.round().max(start_rounded + 1.0).min(total_duration.max(1.0));
            ViralRecommendation {
                rank: i + 1,
                peak_sec,
                start_sec: start_rounded,
                end_sec: end_rounded,
                intensity: (raw_val / max_val).clamp(0.0, 1.0),
            }
        })
        .collect()
}

/// Extracts top non-overlapping high-intensity moments from YouTube's Most-Replayed `heatmap`.
pub fn extract_viral_moments(
    heatmap: &[HeatmapPoint],
    total_duration: f64,
    count: usize,
    clip_secs: f64,
) -> Vec<ClipPart> {
    let mut recs = extract_viral_recommendations(heatmap, total_duration, count, clip_secs);
    recs.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
    recs.into_iter()
        .enumerate()
        .map(|(i, rec)| ClipPart {
            label: format!("Momen Viral {}", i + 1),
            start_sec: rec.start_sec,
            end_sec: rec.end_sec,
        })
        .collect()
}

struct ParsedFmtCandidate<'a> {
    url: &'a str,
    vcodec: &'a str,
    acodec: &'a str,
    height: u32,
    abr: f64,
    protocol: &'a str,
    ext: &'a str,
    user_agent: Option<String>,
}

fn extract_format_candidate<'a>(fmt: &'a Value) -> Option<ParsedFmtCandidate<'a>> {
    let note = fmt.get("format_note").and_then(|v| v.as_str()).unwrap_or("");
    let ext = fmt.get("ext").and_then(|v| v.as_str()).unwrap_or("");
    if note == "storyboard" || ext == "mhtml" {
        return None;
    }
    let url = fmt
        .get("url")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let vcodec = fmt.get("vcodec").and_then(|v| v.as_str()).unwrap_or("none");
    let acodec = fmt.get("acodec").and_then(|v| v.as_str()).unwrap_or("none");
    let height = fmt.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let abr = fmt.get("abr").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let protocol = fmt.get("protocol").and_then(|v| v.as_str()).unwrap_or("");
    let user_agent = fmt
        .get("http_headers")
        .and_then(|h| h.get("User-Agent"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    Some(ParsedFmtCandidate {
        url,
        vcodec,
        acodec,
        height,
        abr,
        protocol,
        ext,
        user_agent,
    })
}

/// Picks lightweight playable video(+audio) stream URL(s) from `yt-dlp` `formats` JSON for instant preview.
pub fn parse_preview_stream_urls(formats: &[Value]) -> Option<PreviewStreamUrls> {
    let candidates: Vec<ParsedFmtCandidate<'_>> = formats
        .iter()
        .filter_map(extract_format_candidate)
        .collect();

    let is_http = |p: &str| matches!(p, "https" | "http");
    let is_hls = |p: &str| matches!(p, "m3u8" | "m3u8_native");
    let height_dist = |h: u32| -> u32 {
        if (360..=480).contains(&h) {
            0
        } else if h < 360 {
            360 - h
        } else {
            h - 480
        }
    };

    // Priority 1: Muxed HTTP/HTTPS stream (144..=720p), preferring mp4 + 360..480p (e.g. itag 18)
    let best_muxed_http = candidates
        .iter()
        .filter(|c| {
            is_http(c.protocol)
                && c.vcodec != "none"
                && c.acodec != "none"
                && (144..=720).contains(&c.height)
        })
        .min_by_key(|c| {
            let ext_pen = if c.ext == "mp4" { 0_u32 } else { 100_u32 };
            ext_pen + height_dist(c.height)
        });
    if let Some(m) = best_muxed_http {
        return Some(PreviewStreamUrls {
            video_url: m.url.to_string(),
            audio_url: None,
            user_agent: m.user_agent.clone(),
        });
    }

    // Priority 2: Paired HTTP/HTTPS DASH video-only (144..=480p) + audio-only
    let best_video = candidates
        .iter()
        .filter(|c| {
            is_http(c.protocol)
                && c.vcodec != "none"
                && c.acodec == "none"
                && (144..=480).contains(&c.height)
        })
        .min_by_key(|c| {
            let codec_pen = if c.ext == "mp4" || c.vcodec.contains("avc1") {
                0_u32
            } else {
                120_u32
            };
            codec_pen + height_dist(c.height)
        });
    let best_audio = candidates
        .iter()
        .filter(|c| is_http(c.protocol) && c.acodec != "none" && c.vcodec == "none")
        .min_by_key(|c| {
            let container_pen = if c.ext == "m4a" || c.acodec.contains("mp4a") {
                0_u32
            } else if c.ext == "webm" {
                50_u32
            } else {
                120_u32
            };
            let abr_pen = if c.abr > 160.0 {
                (c.abr - 160.0) as u32 + 40
            } else {
                (160.0 - c.abr.max(32.0)) as u32 / 8
            };
            container_pen + abr_pen
        });
    if let (Some(v), Some(a)) = (best_video, best_audio) {
        return Some(PreviewStreamUrls {
            video_url: v.url.to_string(),
            audio_url: Some(a.url.to_string()),
            user_agent: v.user_agent.clone().or_else(|| a.user_agent.clone()),
        });
    }

    // Priority 3: Muxed HLS (<= 720p)
    let best_hls = candidates
        .iter()
        .filter(|c| {
            is_hls(c.protocol) && c.vcodec != "none" && c.acodec != "none" && c.height <= 720
        })
        .min_by_key(|c| height_dist(c.height));
    best_hls.map(|h| PreviewStreamUrls {
        video_url: h.url.to_string(),
        audio_url: None,
        user_agent: h.user_agent.clone(),
    })
}

/// Selects the highest-resolution storyboard format from `yt-dlp`'s `formats` JSON array.
pub fn parse_best_storyboard(formats: &[Value]) -> Option<StoryboardInfo> {
    let mut best: Option<(u64, StoryboardInfo)> = None;

    for fmt in formats {
        let is_sb = fmt
            .get("format_note")
            .and_then(|v| v.as_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("storyboard"))
            || fmt
                .get("protocol")
                .and_then(|v| v.as_str())
                .is_some_and(|p| p == "mhtml");
        if !is_sb {
            continue;
        }

        let tile_width = fmt.get("width").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let tile_height = fmt.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let rows = fmt.get("rows").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let columns = fmt.get("columns").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        if tile_width == 0 || tile_height == 0 || rows == 0 || columns == 0 {
            continue;
        }

        let Some(frag_arr) = fmt.get("fragments").and_then(|v| v.as_array()) else {
            continue;
        };
        let mut fragments = Vec::with_capacity(frag_arr.len());
        for frag in frag_arr {
            let Some(url) = frag.get("url").and_then(|v| v.as_str()) else {
                continue;
            };
            let dur = frag.get("duration").and_then(|v| v.as_f64()).unwrap_or(0.0);
            if !url.is_empty() && dur > 0.0 {
                fragments.push(StoryboardFragment {
                    url: url.to_string(),
                    duration: dur,
                });
            }
        }
        if fragments.is_empty() {
            continue;
        }

        let fps = fmt
            .get("fps")
            .and_then(|v| v.as_f64())
            .filter(|f| *f > 0.0)
            .unwrap_or_else(|| {
                let first_dur = fragments[0].duration.max(1.0);
                ((rows * columns) as f64) / first_dur
            });

        let area = u64::from(tile_width) * u64::from(tile_height);
        let candidate = StoryboardInfo {
            tile_width,
            tile_height,
            rows,
            columns,
            fps,
            fragments,
        };

        if best.as_ref().is_none_or(|(best_area, _)| area > *best_area) {
            best = Some((area, candidate));
        }
    }

    best.map(|(_, info)| info)
}

/// Splits `total_duration` into sequential clips of `segment_secs` (merging tiny <2s remainders, max 60 parts).
pub fn generate_auto_split_parts(total_duration: f64, segment_secs: f64) -> Vec<ClipPart> {
    if total_duration <= 0.5 {
        return Vec::new();
    }
    let step = segment_secs.max(5.0);
    let mut parts: Vec<ClipPart> = Vec::new();
    let mut cursor = 0.0_f64;

    while cursor < total_duration - 0.5 && parts.len() < 60 {
        let remaining = total_duration - cursor;
        if remaining <= step + 2.0 && !parts.is_empty() {
            // Take the entire remaining duration in this final part
            let idx = parts.len() + 1;
            parts.push(ClipPart {
                label: format!("Part {idx}"),
                start_sec: cursor,
                end_sec: total_duration,
            });
            break;
        }

        let end = (cursor + step).min(total_duration);
        let tail = total_duration - end;
        let actual_end = if tail > 0.0 && tail < 2.0 {
            total_duration
        } else {
            end
        };

        let idx = parts.len() + 1;
        parts.push(ClipPart {
            label: format!("Part {idx}"),
            start_sec: cursor,
            end_sec: actual_end,
        });
        cursor = actual_end;
    }

    parts
}

async fn download_image_bytes(url: &str, label: &str) -> Result<Vec<u8>, String> {
    let client = crate::tools::shared_http_client()?;
    let bytes = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("Gagal mengunduh {label}: {e}"))?
        .bytes()
        .await
        .map_err(|e| format!("Gagal membaca data {label}: {e}"))?;

    Ok(bytes.to_vec())
}

/// Downloads and decodes a YouTube thumbnail (including `.webp`) into RGBA pixels.
pub async fn fetch_thumbnail_rgba(url: &str) -> Result<(Vec<u8>, [usize; 2]), String> {
    let bytes = download_image_bytes(url, "thumbnail").await?;

    tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, [usize; 2]), String> {
        let img = image::load_from_memory(&bytes)
            .map_err(|e| format!("Format gambar thumbnail tidak didukung: {e}"))?;
        let resized = if img.width() > 480 {
            let new_h = ((img.height() as f32) * (480.0 / img.width() as f32)).round() as u32;
            img.resize(480, new_h.max(1), FilterType::Triangle)
        } else {
            img
        };
        let rgba = resized.to_rgba8();
        let size = [rgba.width() as usize, rgba.height() as usize];
        Ok((rgba.into_raw(), size))
    })
    .await
    .map_err(|e| format!("Gagal memproses thumbnail: {e}"))?
}

/// Downloads and decodes a storyboard sprite sheet preserving exact original pixel dimensions for UV slicing.
pub async fn fetch_storyboard_sheet_rgba(url: &str) -> Result<(Vec<u8>, [usize; 2]), String> {
    let bytes = download_image_bytes(url, "storyboard").await?;

    tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, [usize; 2]), String> {
        let img = image::load_from_memory(&bytes)
            .map_err(|e| format!("Format storyboard tidak didukung: {e}"))?;
        let rgba = img.to_rgba8();
        let size = [rgba.width() as usize, rgba.height() as usize];
        Ok((rgba.into_raw(), size))
    })
    .await
    .map_err(|e| format!("Gagal memproses storyboard: {e}"))?
}

enum PartAttemptOutcome {
    Finished(Option<PathBuf>),
    Cancelled,
    Stalled { after_secs: u64 },
    Failed { tail: String },
    SpawnOrWaitError(String),
}

fn cleanup_stalled_part_file(dest_opt: Option<&Path>) {
    let Some(dest) = dest_opt else {
        return;
    };
    let part_path = PathBuf::from(format!("{}.part", dest.display()));
    let _ = std::fs::remove_file(part_path);
    if std::fs::metadata(dest).is_ok_and(|m| m.len() < 512) {
        let _ = std::fs::remove_file(dest);
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_single_part_attempt(
    ytdlp_path: &PathBuf,
    req: &DownloadRequest,
    clip_opt: Option<&ClipPart>,
    effective_output_dir: &Path,
    expected_dur: Option<f64>,
    idx: usize,
    total: usize,
    label: &str,
    compat_mode: DownloadCompatMode,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> PartAttemptOutcome {
    let args = build_download_args_with_mode(req, clip_opt, effective_output_dir, compat_mode);
    let _ = event_tx.send(DownloadEvent::Log(format!(
        "> \"{}\" {}",
        ytdlp_path.display(),
        args.join(" ")
    )));

    let mut cmd = Command::new(ytdlp_path);
    cmd.args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return PartAttemptOutcome::SpawnOrWaitError(format!(
                "Gagal menjalankan yt-dlp untuk \"{label}\": {e}"
            ));
        }
    };

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (line_tx, mut line_rx) = mpsc::unbounded_channel::<String>();

    if let Some(out) = stdout {
        let tx = line_tx.clone();
        tokio::spawn(async move {
            read_cr_lf_stream(out, tx).await;
        });
    }
    if let Some(err) = stderr {
        let tx = line_tx.clone();
        tokio::spawn(async move {
            read_cr_lf_stream(err, tx).await;
        });
    }
    drop(line_tx);

    let mut last_lines: Vec<String> = Vec::new();
    let mut detected_dest: Option<PathBuf> = None;
    let mut cancelled = false;
    let mut stalled_after_secs: Option<u64> = None;
    let mut seen_destination = false;
    let mut seek_hint_logged = false;
    let mut last_activity = tokio::time::Instant::now();

    loop {
        let elapsed_idle = last_activity.elapsed();
        let stall_limit_secs: u64 = if clip_opt.is_some() && seen_destination {
            45
        } else {
            90
        };
        let stall_limit = Duration::from_secs(stall_limit_secs);
        let stall_sleep = tokio::time::sleep(stall_limit.saturating_sub(elapsed_idle));

        let show_seek_hint = clip_opt.is_some() && seen_destination && !seek_hint_logged;
        let seek_wait = if show_seek_hint {
            Duration::from_secs(12).saturating_sub(elapsed_idle)
        } else {
            Duration::from_secs(86_400)
        };
        let seek_sleep = tokio::time::sleep(seek_wait);

        tokio::select! {
            _ = &mut *cancel_rx => {
                cancelled = true;
                kill_process_tree(&mut child).await;
                break;
            }
            _ = stall_sleep => {
                stalled_after_secs = Some(stall_limit_secs);
                kill_process_tree(&mut child).await;
                cleanup_stalled_part_file(detected_dest.as_deref());
                break;
            }
            _ = seek_sleep, if show_seek_hint => {
                seek_hint_logged = true;
                let _ = event_tx.send(DownloadEvent::Log(
                    "FFmpeg sedang membuka stream & mencari posisi timestamp...".to_string(),
                ));
            }
            maybe_line = line_rx.recv() => {
                match maybe_line {
                    Some(line) => {
                        last_activity = tokio::time::Instant::now();
                        if line.trim().starts_with("[download] Destination:") {
                            seen_destination = true;
                            seek_hint_logged = false;
                        }
                        if let Some(dest) = extract_destination_path(&line) {
                            detected_dest = Some(dest);
                        }
                        if let Some(prog) = parse_progress_line(&line, expected_dur) {
                            let _ = event_tx.send(DownloadEvent::Progress {
                                index: idx,
                                total,
                                label: label.to_string(),
                                percent: prog.percent,
                                speed: prog.speed,
                                eta: prog.eta,
                                eta_secs: prog.eta_secs,
                            });
                        }
                        if !line.trim().is_empty() {
                            if last_lines.len() >= 15 {
                                last_lines.remove(0);
                            }
                            last_lines.push(line.clone());
                            let _ = event_tx.send(DownloadEvent::Log(line));
                        }
                    }
                    None => break,
                }
            }
        }
    }

    if cancelled {
        return PartAttemptOutcome::Cancelled;
    }
    if let Some(after_secs) = stalled_after_secs {
        return PartAttemptOutcome::Stalled { after_secs };
    }

    let status = match child.wait().await {
        Ok(s) => s,
        Err(e) => {
            return PartAttemptOutcome::SpawnOrWaitError(format!(
                "Proses unduhan terganggu pada \"{label}\": {e}"
            ));
        }
    };

    if status.success() {
        PartAttemptOutcome::Finished(detected_dest)
    } else {
        PartAttemptOutcome::Failed {
            tail: last_lines.join("\n"),
        }
    }
}

enum SubFetchOutcome {
    Found(String),
    NotFound(String),
    Cancelled,
}

async fn fetch_subtitle_direct_http(
    tracks: &[SubtitleTrack],
    lang: SubtitleLang,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> SubFetchOutcome {
    let ranked = select_best_subtitle_tracks(tracks, lang);
    if ranked.is_empty() {
        return SubFetchOutcome::NotFound(
            "Tidak ada URL track subtitle yang cocok di metadata video.".to_string(),
        );
    }

    let client = match crate::tools::ipv4_http_client() {
        Ok(c) => c,
        Err(e) => return SubFetchOutcome::NotFound(e),
    };

    let mut last_err = String::new();
    for track in ranked {
        let _ = event_tx.send(DownloadEvent::Log(format!(
            "Mengunduh subtitle langsung (IPv4): {} ({})...",
            track.lang,
            if track.is_auto { "auto" } else { "manual" }
        )));

        let fetch_fut = async {
            let resp = client.get(&track.url).send().await.map_err(|e| e.to_string())?;
            if !resp.status().is_success() {
                return Err(format!("HTTP {}", resp.status()));
            }
            resp.text().await.map_err(|e| e.to_string())
        };

        tokio::select! {
            _ = &mut *cancel_rx => {
                return SubFetchOutcome::Cancelled;
            }
            res = fetch_fut => {
                match res {
                    Ok(body) if !body.trim().is_empty() => {
                        let srt = if track.ext == "vtt" {
                            parse_vtt_to_srt(&body)
                        } else {
                            body
                        };
                        if !srt.trim().is_empty() {
                            return SubFetchOutcome::Found(srt);
                        }
                    }
                    Ok(_) => {
                        last_err = "Isi file subtitle kosong.".to_string();
                    }
                    Err(e) => {
                        last_err = e;
                    }
                }
            }
        }
    }

    SubFetchOutcome::NotFound(if last_err.is_empty() {
        "Gagal mengunduh subtitle langsung.".to_string()
    } else {
        last_err
    })
}

#[allow(clippy::too_many_arguments)]
async fn fetch_youtube_subtitle_cancellable(
    url: &str,
    lang: SubtitleLang,
    tools: &ToolsState,
    enable_ejs_remote: bool,
    cookies: BrowserCookieSource,
    work_dir: &Path,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> SubFetchOutcome {
    let Some(ytdlp_path) = tools.ytdlp.path.as_ref() else {
        return SubFetchOutcome::NotFound("yt-dlp tidak ditemukan.".to_string());
    };
    cleanup_temp_sub_fetches(work_dir);

    let mut args = build_base_args(tools, enable_ejs_remote, cookies);
    let out_tmpl = work_dir.join("_clipper_sub_fetch.%(ext)s");
    args.extend([
        "--skip-download".to_string(),
        "--no-warnings".to_string(),
        "--ignore-errors".to_string(),
        "--socket-timeout".to_string(),
        "10".to_string(),
        "--retries".to_string(),
        "1".to_string(),
        "--extractor-retries".to_string(),
        "1".to_string(),
        "--write-subs".to_string(),
        "--write-auto-subs".to_string(),
        "--sub-langs".to_string(),
        lang.ytdlp_code().to_string(),
        "--sub-format".to_string(),
        "vtt/srt/best".to_string(),
        "-o".to_string(),
        out_tmpl.display().to_string(),
        url.to_string(),
    ]);

    let mut cmd = Command::new(ytdlp_path);
    cmd.args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            cleanup_temp_sub_fetches(work_dir);
            return SubFetchOutcome::NotFound(format!("Gagal menjalankan yt-dlp subtitle: {e}"));
        }
    };

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (line_tx, mut line_rx) = mpsc::unbounded_channel::<String>();

    if let Some(out) = stdout {
        let tx = line_tx.clone();
        tokio::spawn(async move {
            read_cr_lf_stream(out, tx).await;
        });
    }
    if let Some(err) = stderr {
        let tx = line_tx.clone();
        tokio::spawn(async move {
            read_cr_lf_stream(err, tx).await;
        });
    }
    drop(line_tx);

    let timeout = tokio::time::sleep(Duration::from_secs(20));
    tokio::pin!(timeout);

    let mut timed_out = false;
    let mut cancelled = false;
    let mut last_msg = String::new();

    loop {
        tokio::select! {
            _ = &mut *cancel_rx => {
                cancelled = true;
                kill_process_tree(&mut child).await;
                break;
            }
            _ = &mut timeout => {
                timed_out = true;
                kill_process_tree(&mut child).await;
                break;
            }
            maybe_line = line_rx.recv() => {
                match maybe_line {
                    Some(line) => {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            last_msg = trimmed.to_string();
                            let _ = event_tx.send(DownloadEvent::Log(line));
                        }
                    }
                    None => break,
                }
            }
        }
    }

    if cancelled {
        cleanup_temp_sub_fetches(work_dir);
        return SubFetchOutcome::Cancelled;
    }

    let _ = child.wait().await;

    let mut candidates: Vec<(i32, PathBuf)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(work_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    let lower = name.to_ascii_lowercase();
                    if lower.starts_with("_clipper_sub_fetch")
                        && (lower.ends_with(".srt") || lower.ends_with(".vtt"))
                    {
                        let mut score = if lower.ends_with(".srt") { 10 } else { 5 };
                        if lang == SubtitleLang::IdEn && lower.contains(".id.") {
                            score += 2;
                        }
                        candidates.push((score, p));
                    }
                }
            }
        }
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0));

    let mut found_srt: Option<String> = None;
    for (_, path) in candidates {
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if !raw.trim().is_empty() {
                let converted = if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("vtt"))
                {
                    parse_vtt_to_srt(&raw)
                } else {
                    raw
                };
                if !converted.trim().is_empty() {
                    found_srt = Some(converted);
                    break;
                }
            }
        }
    }

    cleanup_temp_sub_fetches(work_dir);

    match found_srt {
        Some(srt) => SubFetchOutcome::Found(srt),
        None if timed_out => SubFetchOutcome::NotFound(
            "Waktu habis (20 dtk) saat mengambil subtitle YouTube.".to_string(),
        ),
        None if !last_msg.is_empty() => SubFetchOutcome::NotFound(last_msg),
        None => SubFetchOutcome::NotFound("Subtitle tidak tersedia pada video ini.".to_string()),
    }
}

fn cleanup_temp_sub_fetches(work_dir: &Path) {
    if let Ok(entries) = std::fs::read_dir(work_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    if name.starts_with("_clipper_sub_fetch")
                        || name == "_clipper_sub_tmp.srt"
                        || name == "_clipper_sub_tmp.ass"
                        || name == CAM_CMD_FILENAME
                        || name == GAMING_CAM_CMD_FILENAME
                        || name == WHISPER_WAV_FILENAME
                        || name == WHISPER_OUT_JSON
                        || name == WHISPER_OUT_SRT
                    {
                        let _ = std::fs::remove_file(p);
                    }
                }
            }
        }
    }
    cleanup_whisper_temp_files(work_dir);
}

fn expected_output_video_path(
    req: &DownloadRequest,
    clip_opt: Option<&ClipPart>,
    effective_output_dir: &Path,
) -> PathBuf {
    let safe_title = sanitize_filename(&req.video_title);
    let ext = if req.quality == QualityPreset::AudioMp3 {
        "mp3"
    } else {
        "mp4"
    };
    if let Some(part) = clip_opt {
        let safe_label = sanitize_filename(&part.label);
        let start_tag = format_filename_time(part.start_sec);
        let end_tag = format_filename_time(part.end_sec);
        effective_output_dir.join(format!(
            "{safe_title} - {safe_label} ({start_tag}_{end_tag}).{ext}"
        ))
    } else {
        effective_output_dir.join(format!("{safe_title}.{ext}"))
    }
}

/// Executes a full-video or multi-part clip download sequentially, streaming progress & logs,
/// with cancellable YouTube subtitle fetch, Whisper AI CapCut captions, and multi-ratio rendering.
pub async fn run_download_job(
    req: DownloadRequest,
    event_tx: mpsc::UnboundedSender<DownloadEvent>,
    mut cancel_rx: oneshot::Receiver<()>,
) {
    if matches!(req.source, VideoSource::LocalFile(_)) {
        run_local_download_job(req, event_tx, cancel_rx).await;
        return;
    }

    let Some(ytdlp_path) = req.tools.ytdlp.path.clone() else {
        let _ = event_tx.send(DownloadEvent::Error(
            "yt-dlp tidak ditemukan. Buka Pengaturan Alat untuk mengecek.".to_string(),
        ));
        return;
    };

    if !req.tools.ffmpeg.found {
        let _ = event_tx.send(DownloadEvent::Error(
            "ffmpeg tidak ditemukan. Clipper membutuhkan ffmpeg untuk memotong dan menggabungkan video.".to_string(),
        ));
        return;
    }

    let effective_output_dir =
        resolve_job_output_dir(&req.output_dir, &req.video_title, req.subfolder_per_video);
    if let Err(e) = std::fs::create_dir_all(&effective_output_dir) {
        let _ = event_tx.send(DownloadEvent::Error(format!(
            "Gagal membuat folder tujuan {}: {e}",
            effective_output_dir.display()
        )));
        return;
    }

    let items: Vec<(String, Option<ClipPart>, Option<f64>)> = match &req.mode {
        DownloadMode::Clips(parts) => parts
            .iter()
            .map(|p| {
                let dur = (p.end_sec - p.start_sec).max(0.1);
                (p.label.clone(), Some(p.clone()), Some(dur))
            })
            .collect(),
        DownloadMode::FullVideo => {
            let dur = if req.total_duration > 0.0 {
                Some(req.total_duration)
            } else {
                None
            };
            vec![("Full Video".to_string(), None, dur)]
        }
    };

    if items.is_empty() {
        let _ = event_tx.send(DownloadEvent::Error(
            "Tidak ada bagian video yang dipilih untuk diunduh.".to_string(),
        ));
        return;
    }

    let is_audio = req.quality == QualityPreset::AudioMp3;
    let ratios = req.resolved_ratios();
    let multi_ratio = !is_audio && ratios.len() > 1;
    let total_steps = items.len() * ratios.len();
    let mut active_encoder = req.encoder;

    // Only fetch YouTube subtitles when needed and not superseded by installed Whisper AI in CapCut mode
    let should_fetch_yt_sub = !is_audio
        && req.subtitle_mode != SubtitleMode::Off
        && !(req.subtitle_mode == SubtitleMode::CapCutAutoCaption && req.tools.whisper_ready());

    let master_srt = if should_fetch_yt_sub {
        let _ = event_tx.send(DownloadEvent::StartedPart {
            index: 0,
            total: total_steps,
            label: "Mengambil subtitle YouTube...".to_string(),
            encoder: active_encoder,
        });

        // Try direct IPv4 HTTP track fetch first to bypass slow/timing-out IPv6 curl inside yt-dlp
        let direct_res = fetch_subtitle_direct_http(
            &req.subtitle_tracks,
            req.subtitle_lang,
            &event_tx,
            &mut cancel_rx,
        )
        .await;

        let sub_res = match direct_res {
            SubFetchOutcome::Found(srt) => SubFetchOutcome::Found(srt),
            SubFetchOutcome::Cancelled => SubFetchOutcome::Cancelled,
            SubFetchOutcome::NotFound(direct_reason) => {
                let _ = event_tx.send(DownloadEvent::Log(format!(
                    "Direct subtitle dilewati ({direct_reason}), mencoba yt-dlp --force-ipv4..."
                )));
                fetch_youtube_subtitle_cancellable(
                    &req.url,
                    req.subtitle_lang,
                    &req.tools,
                    req.enable_ejs_remote,
                    req.browser_cookies,
                    &effective_output_dir,
                    &event_tx,
                    &mut cancel_rx,
                )
                .await
            }
        };

        match sub_res {
            SubFetchOutcome::Found(srt) => Some(srt),
            SubFetchOutcome::Cancelled => {
                cleanup_temp_sub_fetches(&effective_output_dir);
                let _ = event_tx.send(DownloadEvent::Log(
                    "Pengambilan subtitle dibatalkan oleh pengguna.".to_string(),
                ));
                let _ = event_tx.send(DownloadEvent::Cancelled);
                return;
            }
            SubFetchOutcome::NotFound(reason) => {
                let fallback_note = if req.tools.whisper_ready() {
                    "Beralih ke AI Auto Caption (Whisper)."
                } else {
                    "Melanjutkan tanpa subtitle YouTube."
                };
                let _ = event_tx.send(DownloadEvent::Log(format!(
                    "Subtitle YouTube dilewati ({reason}). {fallback_note}"
                )));
                None
            }
        }
    } else {
        None
    };

    for (idx, (label, clip_opt, expected_dur)) in items.iter().enumerate() {
        let baked_in_ytdlp = !is_audio
            && !multi_ratio
            && req.subtitle_mode == SubtitleMode::Off
            && clip_opt.is_some()
            && ratios[0].ffmpeg_vf_with_webcam(req.webcam_corner).is_some();

        let part_uses_reencode = !is_audio
            && ((clip_opt.is_some()
                && (req.precise_cut || baked_in_ytdlp))
                || (clip_opt.is_none() && (multi_ratio || ratios[0].is_vertical())));
        let effective_enc = if part_uses_reencode {
            active_encoder
        } else {
            GpuEncoder::Cpu
        };

        let base_step_idx = idx * ratios.len();
        let _ = event_tx.send(DownloadEvent::StartedPart {
            index: base_step_idx,
            total: total_steps,
            label: if multi_ratio {
                format!("{label} (unduh sumber)")
            } else {
                label.clone()
            },
            encoder: effective_enc,
        });

        let mut part_req = req.clone();
        part_req.encoder = effective_enc;
        let mut used_safe_copy_fallback = false;

        let mut outcome = run_single_part_attempt(
            &ytdlp_path,
            &part_req,
            clip_opt.as_ref(),
            &effective_output_dir,
            *expected_dur,
            base_step_idx,
            total_steps,
            label,
            DownloadCompatMode::Normal,
            &event_tx,
            &mut cancel_rx,
        )
        .await;

        if let PartAttemptOutcome::Failed { ref tail } = outcome {
            if clip_opt.is_some()
                && !is_audio
                && (req.precise_cut || baked_in_ytdlp)
                && effective_enc.is_gpu()
                && !is_non_encoder_error(tail)
            {
                active_encoder = GpuEncoder::Cpu;
                let _ = event_tx.send(DownloadEvent::Log(format!(
                    "Encoder {} gagal memproses \"{label}\", otomatis beralih ke CPU (libx264)...",
                    effective_enc.display_label()
                )));
                let _ = event_tx.send(DownloadEvent::EncoderFallback {
                    from: effective_enc,
                    to: GpuEncoder::Cpu,
                });
                let _ = event_tx.send(DownloadEvent::StartedPart {
                    index: base_step_idx,
                    total: total_steps,
                    label: label.clone(),
                    encoder: GpuEncoder::Cpu,
                });

                part_req.encoder = GpuEncoder::Cpu;
                outcome = run_single_part_attempt(
                    &ytdlp_path,
                    &part_req,
                    clip_opt.as_ref(),
                    &effective_output_dir,
                    *expected_dur,
                    base_step_idx,
                    total_steps,
                    label,
                    DownloadCompatMode::Normal,
                    &event_tx,
                    &mut cancel_rx,
                )
                .await;
            }
        }

        // Recover automatically when ffmpeg/yt-dlp hangs or emits a tiny (<512B) corrupt clip
        let tiny_corrupt_path = match &outcome {
            PartAttemptOutcome::Finished(dest_opt) if clip_opt.is_some() && !is_audio => {
                let candidate = dest_opt.clone().or_else(|| {
                    let fb = expected_output_video_path(
                        &req,
                        clip_opt.as_ref(),
                        &effective_output_dir,
                    );
                    fb.is_file().then_some(fb)
                });
                candidate.filter(|p| {
                    std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() < 512)
                })
            }
            _ => None,
        };

        let should_retry_safe_copy = clip_opt.is_some()
            && !is_audio
            && (matches!(outcome, PartAttemptOutcome::Stalled { .. })
                || tiny_corrupt_path.is_some());

        if should_retry_safe_copy {
            if let Some(bad_path) = tiny_corrupt_path {
                let _ = std::fs::remove_file(&bad_path);
                let _ = event_tx.send(DownloadEvent::Log(format!(
                    "File hasil potongan \"{label}\" kosong/rusak (<512 B, kemungkinan bug FFmpeg 8.1 atau stream macet). Mencoba ulang dengan mode kompatibel (H.264 HTTPS tanpa re-encode jaringan)..."
                )));
            } else if let PartAttemptOutcome::Stalled { after_secs } = &outcome {
                let _ = event_tx.send(DownloadEvent::Log(format!(
                    "Proses unduhan \"{label}\" tidak merespons selama {after_secs} dtk (kemungkinan stream AV1/m3u8 atau encoder GPU macet). Mencoba ulang dengan mode kompatibel (H.264 HTTPS tanpa re-encode jaringan)..."
                )));
            }

            used_safe_copy_fallback = true;
            let _ = event_tx.send(DownloadEvent::StartedPart {
                index: base_step_idx,
                total: total_steps,
                label: label.clone(),
                encoder: GpuEncoder::Cpu,
            });
            part_req.encoder = GpuEncoder::Cpu;
            outcome = run_single_part_attempt(
                &ytdlp_path,
                &part_req,
                clip_opt.as_ref(),
                &effective_output_dir,
                *expected_dur,
                base_step_idx,
                total_steps,
                label,
                DownloadCompatMode::SafeSectionCopy,
                &event_tx,
                &mut cancel_rx,
            )
            .await;
        }

        let detected_dest = match outcome {
            PartAttemptOutcome::Finished(dest) => dest.or_else(|| {
                let fallback =
                    expected_output_video_path(&req, clip_opt.as_ref(), &effective_output_dir);
                fallback.is_file().then_some(fallback)
            }),
            PartAttemptOutcome::Cancelled => {
                cleanup_temp_sub_fetches(&effective_output_dir);
                let _ = event_tx.send(DownloadEvent::Log(
                    "Unduhan dibatalkan oleh pengguna.".to_string(),
                ));
                let _ = event_tx.send(DownloadEvent::Cancelled);
                return;
            }
            PartAttemptOutcome::Stalled { after_secs } => {
                cleanup_temp_sub_fetches(&effective_output_dir);
                let _ = event_tx.send(DownloadEvent::Error(friendly_stall_error(
                    label,
                    &req.tools,
                    after_secs,
                )));
                return;
            }
            PartAttemptOutcome::Failed { tail } => {
                cleanup_temp_sub_fetches(&effective_output_dir);
                let msg = friendly_ytdlp_error(&tail);
                let _ = event_tx.send(DownloadEvent::Error(format!(
                    "Gagal mengunduh \"{label}\": {msg}"
                )));
                return;
            }
            PartAttemptOutcome::SpawnOrWaitError(msg) => {
                cleanup_temp_sub_fetches(&effective_output_dir);
                let _ = event_tx.send(DownloadEvent::Error(msg));
                return;
            }
        };

        let Some(src_path) = detected_dest else {
            let _ = event_tx.send(DownloadEvent::PartFinished {
                index: base_step_idx,
                output_path: None,
            });
            continue;
        };

        if is_audio || !src_path.is_file() {
            let _ = event_tx.send(DownloadEvent::PartFinished {
                index: base_step_idx,
                output_path: Some(src_path),
            });
            continue;
        }

        let single_needs_postprocess = req.subtitle_mode != SubtitleMode::Off
            || ratios[0].uses_dynamic_filter(req.webcam_corner)
            || (clip_opt.is_none() && ratios[0].is_vertical())
            || (used_safe_copy_fallback && ratios[0].is_vertical());

        if !multi_ratio && !single_needs_postprocess {
            let _ = event_tx.send(DownloadEvent::PartFinished {
                index: base_step_idx,
                output_path: Some(src_path),
            });
            continue;
        }

        // Resolve captions ONCE per downloaded clip across all selected ratios
        let mut sliced_srt = master_srt.as_deref().map(|all_srt| {
            if let Some(part) = clip_opt {
                slice_and_shift_srt(all_srt, part.start_sec, part.end_sec)
            } else {
                all_srt.to_string()
            }
        });
        if sliced_srt.as_deref().is_some_and(|s| s.trim().is_empty()) {
            sliced_srt = None;
        }

        let mut timed_words: Vec<TimedWord> = Vec::new();
        if req.subtitle_mode != SubtitleMode::Off {
            let use_whisper = match req.subtitle_mode {
                SubtitleMode::CapCutAutoCaption => req.tools.whisper_ready(),
                SubtitleMode::BurnIn | SubtitleMode::DownloadSrt => {
                    sliced_srt.is_none() && req.tools.whisper_ready()
                }
                SubtitleMode::Off => false,
            };

            if use_whisper {
                if let (Some(ffmpeg_path), Some(w_bin), Some(w_model)) = (
                    req.tools.ffmpeg.path.as_ref(),
                    req.tools.whisper.path.as_ref(),
                    req.tools.whisper_model.path.as_ref(),
                ) {
                    match transcribe_clip_with_whisper(
                        ffmpeg_path,
                        w_bin,
                        w_model,
                        &src_path,
                        &effective_output_dir,
                        req.subtitle_lang,
                        *expected_dur,
                        base_step_idx,
                        total_steps,
                        label,
                        &event_tx,
                        &mut cancel_rx,
                    )
                    .await
                    {
                        Ok(words) if !words.is_empty() => {
                            if sliced_srt.is_none() {
                                sliced_srt = Some(timed_words_to_srt(&words));
                            }
                            timed_words = words;
                        }
                        Ok(_) => {}
                        Err(FfmpegRunError::Cancelled) => {
                            cleanup_temp_sub_fetches(&effective_output_dir);
                            let _ = std::fs::remove_file(&src_path);
                            let _ = event_tx.send(DownloadEvent::Cancelled);
                            return;
                        }
                        Err(FfmpegRunError::Failed(err)) => {
                            let _ = event_tx.send(DownloadEvent::Log(format!(
                                "Whisper AI Caption gagal ({err}); mencoba subtitle YouTube jika ada."
                            )));
                        }
                    }
                }
            }

            if timed_words.is_empty() && req.subtitle_mode == SubtitleMode::CapCutAutoCaption {
                if let Some(ref srt_txt) = sliced_srt {
                    timed_words = srt_to_timed_words(srt_txt);
                } else if !req.tools.whisper_ready() {
                    let _ = event_tx.send(DownloadEvent::Log(
                        "AI Caption tidak tersedia (video tanpa subtitle YouTube & Whisper AI belum terpasang di Alat)."
                            .to_string(),
                    ));
                }
            }
        }

        let Some(ffmpeg_path) = req.tools.ffmpeg.path.clone() else {
            let _ = event_tx.send(DownloadEvent::PartFinished {
                index: base_step_idx,
                output_path: Some(src_path),
            });
            continue;
        };

        let src_stem = src_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video")
            .to_string();

        for (r_idx, &ratio) in ratios.iter().enumerate() {
            let step_idx = idx * ratios.len() + r_idx;
            let step_label = if multi_ratio {
                format!("{label} [{}]", ratio.file_tag())
            } else {
                label.clone()
            };

            if r_idx > 0 || multi_ratio {
                let _ = event_tx.send(DownloadEvent::StartedPart {
                    index: step_idx,
                    total: total_steps,
                    label: step_label.clone(),
                    encoder: active_encoder,
                });
            }

            let out_path = if multi_ratio {
                ratio_output_path(&effective_output_dir, &src_stem, ratio, true, "mp4")
            } else {
                src_path.clone()
            };

            if req.subtitle_mode == SubtitleMode::DownloadSrt {
                if let Some(ref srt_txt) = sliced_srt {
                    if !srt_txt.trim().is_empty() {
                        let srt_path = out_path.with_extension("srt");
                        if std::fs::write(&srt_path, srt_txt).is_ok() {
                            let _ = event_tx.send(DownloadEvent::Log(format!(
                                "Subtitle disimpan: {}",
                                srt_path.display()
                            )));
                        }
                    }
                }
            }

            let cmd_path = effective_output_dir.join(CAM_CMD_FILENAME);
            let gaming_cmd_path = effective_output_dir.join(GAMING_CAM_CMD_FILENAME);
            let _ = std::fs::remove_file(&cmd_path);
            let _ = std::fs::remove_file(&gaming_cmd_path);

            let vf_base: Option<String> = if ratio.uses_dynamic_speaker_tracking() {
                let _ = event_tx.send(DownloadEvent::Log(
                    "Menganalisis pembicara aktif (Podcast Auto-Kamera)...".to_string(),
                ));
                match analyze_podcast_speakers(&ffmpeg_path, &src_path).await {
                    Ok(cuts) if std::fs::write(&cmd_path, format_sendcmd_script(&cuts)).is_ok() => {
                        let _ = event_tx.send(DownloadEvent::Log(format!(
                            "Podcast Auto-Kamera: {} pergantian kamera terdeteksi.",
                            cuts.len()
                        )));
                        Some(PODCAST_AUTO_SPEAKER_VF.to_string())
                    }
                    Ok(_) | Err(_) => {
                        let _ = event_tx.send(DownloadEvent::Log(
                            "Analisis podcast fallback ke Crop Tengah.".to_string(),
                        ));
                        AspectRatioMode::VerticalCrop.ffmpeg_vf()
                    }
                }
            } else if ratio == AspectRatioMode::GamingWebcam
                && req.webcam_corner == WebcamCorner::AutoFace
            {
                let _ = event_tx.send(DownloadEvent::Log(
                    "Mendeteksi posisi wajah/webcam otomatis di seluruh layar (Gaming AutoFace)..."
                        .to_string(),
                ));
                match analyze_gaming_webcam(&ffmpeg_path, &src_path).await {
                    Ok(keys)
                        if std::fs::write(&gaming_cmd_path, format_gaming_sendcmd_script(&keys))
                            .is_ok() =>
                    {
                        let _ = event_tx.send(DownloadEvent::Log(format!(
                            "Gaming AutoFace: {} posisi webcam terdeteksi.",
                            keys.len()
                        )));
                        Some(GAMING_AUTO_WEBCAM_VF.to_string())
                    }
                    _ => AspectRatioMode::GamingWebcam
                        .ffmpeg_vf_with_webcam(WebcamCorner::BottomLeft),
                }
            } else {
                ratio.ffmpeg_vf_with_webcam(req.webcam_corner)
            };

            let tmp_ass_path = effective_output_dir.join("_clipper_sub_tmp.ass");
            let tmp_srt_path = effective_output_dir.join("_clipper_sub_tmp.srt");
            let _ = std::fs::remove_file(&tmp_ass_path);
            let _ = std::fs::remove_file(&tmp_srt_path);

            let sub_spec = match req.subtitle_mode {
                SubtitleMode::CapCutAutoCaption if !timed_words.is_empty() => {
                    let ass_txt = generate_capcut_ass(&timed_words, ratio.is_vertical());
                    if std::fs::write(&tmp_ass_path, ass_txt).is_ok() {
                        Some(SubtitleBurnSpec::Ass("_clipper_sub_tmp.ass"))
                    } else {
                        None
                    }
                }
                SubtitleMode::BurnIn => {
                    if let Some(ref srt_txt) = sliced_srt {
                        if !srt_txt.trim().is_empty()
                            && std::fs::write(&tmp_srt_path, srt_txt).is_ok()
                        {
                            Some(SubtitleBurnSpec::Srt("_clipper_sub_tmp.srt"))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };

            if vf_base.is_some() || sub_spec.is_some() || src_path != out_path {
                let _ = event_tx.send(DownloadEvent::Log(format!(
                    "Memproses {} (framing/caption)...",
                    step_label
                )));
                match run_ffmpeg_render_ratio(
                    &ffmpeg_path,
                    &src_path,
                    &out_path,
                    &effective_output_dir,
                    vf_base.as_deref(),
                    sub_spec,
                    *expected_dur,
                    step_idx,
                    total_steps,
                    &step_label,
                    &mut active_encoder,
                    &event_tx,
                    &mut cancel_rx,
                )
                .await
                {
                    Ok(rendered_path) => {
                        let _ = event_tx.send(DownloadEvent::PartFinished {
                            index: step_idx,
                            output_path: Some(rendered_path),
                        });
                    }
                    Err(FfmpegRunError::Cancelled) => {
                        cleanup_temp_sub_fetches(&effective_output_dir);
                        if multi_ratio {
                            let _ = std::fs::remove_file(&src_path);
                        }
                        let _ = event_tx.send(DownloadEvent::Log(
                            "Unduhan dibatalkan oleh pengguna.".to_string(),
                        ));
                        let _ = event_tx.send(DownloadEvent::Cancelled);
                        return;
                    }
                    Err(FfmpegRunError::Failed(e)) => {
                        cleanup_temp_sub_fetches(&effective_output_dir);
                        let _ = event_tx.send(DownloadEvent::Error(format!(
                            "Gagal memproses \"{step_label}\": {e}"
                        )));
                        return;
                    }
                }
            } else {
                let _ = event_tx.send(DownloadEvent::PartFinished {
                    index: step_idx,
                    output_path: Some(out_path),
                });
            }

            let _ = std::fs::remove_file(&cmd_path);
            let _ = std::fs::remove_file(&gaming_cmd_path);
            let _ = std::fs::remove_file(&tmp_ass_path);
            let _ = std::fs::remove_file(&tmp_srt_path);
        }

        if multi_ratio {
            let _ = std::fs::remove_file(&src_path);
        }
        cleanup_temp_sub_fetches(&effective_output_dir);
    }

    cleanup_temp_sub_fetches(&effective_output_dir);
    let _ = event_tx.send(DownloadEvent::AllFinished {
        saved_count: total_steps,
        output_dir: effective_output_dir,
    });
}

fn is_non_encoder_error(raw: &str) -> bool {
    let lower = raw.to_lowercase();
    lower.contains("3436169992")
        || lower.contains("-858797304")
        || lower.contains("403 forbidden")
        || lower.contains("http error 403")
        || lower.contains("n challenge solving failed")
        || lower.contains("private video")
        || lower.contains("sign in to confirm")
        || lower.contains("video unavailable")
        || lower.contains("this video is not available")
        || lower.contains("urlopen error")
        || lower.contains("timed out")
        || lower.contains("failed to resolve")
        || lower.contains("is not a valid url")
        || lower.contains("unsupported url")
}

/// Reads an async stream and emits lines split on BOTH `\n` and `\r`,
/// ensuring carriage-return progress updates from `ffmpeg` are received immediately.
pub(crate) async fn read_cr_lf_stream<R: AsyncRead + Unpin>(
    mut reader: R,
    tx: mpsc::UnboundedSender<String>,
) {
    let mut buf = [0u8; 2048];
    let mut current: Vec<u8> = Vec::with_capacity(512);

    loop {
        match reader.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                for &b in &buf[..n] {
                    if b == b'\n' || b == b'\r' {
                        if !current.is_empty() {
                            let line = String::from_utf8_lossy(&current).into_owned();
                            let _ = tx.send(line);
                            current.clear();
                        }
                    } else {
                        current.push(b);
                    }
                }
            }
            Err(_) => break,
        }
    }

    if !current.is_empty() {
        let line = String::from_utf8_lossy(&current).into_owned();
        let _ = tx.send(line);
    }
}

/// Terminates the spawned `yt-dlp` process and any child `ffmpeg` processes cleanly.
pub(crate) async fn kill_process_tree(child: &mut tokio::process::Child) {
    #[cfg(windows)]
    if let Some(pid) = child.id() {
        let mut tk = Command::new("taskkill");
        tk.args(["/F", "/T", "/PID", &pid.to_string()]);
        tk.creation_flags(CREATE_NO_WINDOW);
        let _ = tk.output().await;
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

fn extract_destination_path(line: &str) -> Option<PathBuf> {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix("[Merger] Merging formats into \"") {
        return rest.strip_suffix('"').map(PathBuf::from);
    }
    if let Some(rest) = trimmed.strip_prefix("[ffmpeg] Merging formats into \"") {
        return rest.strip_suffix('"').map(PathBuf::from);
    }
    if let Some(rest) = trimmed.strip_prefix("[ExtractAudio] Destination: ") {
        return Some(PathBuf::from(rest.trim()));
    }
    if let Some(rest) = trimmed.strip_prefix("[download] Destination: ") {
        return Some(PathBuf::from(rest.trim()));
    }
    None
}

/// Explains a hung/stalled download/encode cleanly, highlighting FFmpeg 8.1 regressions when detected.
pub fn friendly_stall_error(label: &str, tools: &ToolsState, after_secs: u64) -> String {
    if tools.ffmpeg_known_bug {
        return format!(
            "Unduhan \"{label}\" macet (tidak merespons {after_secs} dtk) bahkan setelah mode kompatibel.\n\nFFmpeg 8.1 terdeteksi di PC ini — versi tersebut diketahui memiliki bug hang saat memotong stream YouTube (--download-sections).\nSolusi: Buka Pengaturan Alat (ikon Alat di kiri bawah) lalu klik \"Pasang FFmpeg 8.0.1 Stabil\" (1 klik), kemudian coba lagi."
        );
    }
    format!(
        "Unduhan \"{label}\" macet tanpa progres selama {after_secs} dtk (kemungkinan stream YouTube/m3u8 terputus atau encoder GPU menunggu frame terlalu lama).\n\nSaran:\n1. Pastikan koneksi internet stabil dan yt-dlp/FFmpeg terbaru (buka Alat -> Update yt-dlp / Pasang FFmpeg 8.0.1 Stabil).\n2. Untuk video Live/VOD panjang, coba ubah Presisi Potongan ke \"Cepat\" atau ubah Encoder ke CPU (libx264)."
    )
}

/// Converts raw `yt-dlp` stderr text into a clearer Indonesian explanation with technical details.
pub fn friendly_ytdlp_error(raw: &str) -> String {
    let lower = raw.to_lowercase();
    let detail = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .last()
        .unwrap_or(raw)
        .trim();

    if lower.contains("3436169992")
        || lower.contains("-858797304")
        || lower.contains("403 forbidden")
        || lower.contains("http error 403")
        || lower.contains("n challenge solving failed")
    {
        format!(
            "YouTube menolak akses unduhan (HTTP 403 / kode ffmpeg 3436169992). Ini biasanya terjadi karena versi yt-dlp sudah lawas sehingga tantangan YouTube gagal diselesaikan. Klik tombol \"Update yt-dlp Otomatis\" lalu coba unduh lagi.\nDetail: {detail}"
        )
    } else if lower.contains("could not copy") && lower.contains("cookie") {
        format!(
            "Gagal membaca database cookies browser karena browser masih berjalan. Tutup browser tersebut (Chrome/Edge) atau nonaktifkan Cookies Browser di Pengaturan Alat.\nDetail: {detail}"
        )
    } else if lower.contains("sign in to confirm")
        || lower.contains("not a bot")
        || lower.contains("confirm your age")
        || lower.contains("members-only")
        || lower.contains("private video")
    {
        format!(
            "Video memerlukan login / verifikasi YouTube (anti-bot, 18+, atau khusus member). Aktifkan \"Cookies Browser\" di Pengaturan Alat lalu coba lagi.\nDetail: {detail}"
        )
    } else if lower.contains("is not a valid url") || lower.contains("unsupported url") {
        format!("Link tidak valid atau tidak didukung. Pastikan URL video YouTube benar.\nDetail: {detail}")
    } else if lower.contains("video unavailable") || lower.contains("this video is not available") {
        format!("Video tidak tersedia atau telah dihapus.\nDetail: {detail}")
    } else if lower.contains("urlopen error")
        || lower.contains("timed out")
        || lower.contains("failed to resolve")
        || lower.contains("connection")
    {
        format!("Gagal terhubung ke internet atau YouTube. Periksa koneksi Anda.\nDetail: {detail}")
    } else if detail.is_empty() {
        "Terjadi kesalahan yang tidak diketahui saat menjalankan yt-dlp.".to_string()
    } else {
        detail.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ToolStatus;

    fn mock_tools(with_deno: bool, with_ffmpeg: bool) -> ToolsState {
        ToolsState {
            ytdlp: ToolStatus {
                found: true,
                path: Some(PathBuf::from(r"C:\tools\yt-dlp.exe")),
                version: Some("2026.03.17".to_string()),
            },
            ytdlp_outdated: true,
            ffmpeg: ToolStatus {
                found: with_ffmpeg,
                path: if with_ffmpeg {
                    Some(PathBuf::from(r"C:\ffmpeg\bin\ffmpeg.exe"))
                } else {
                    None
                },
                version: None,
            },
            ffmpeg_known_bug: false,
            deno: ToolStatus {
                found: with_deno,
                path: if with_deno {
                    Some(PathBuf::from(r"C:\deno\deno.exe"))
                } else {
                    None
                },
                version: None,
            },
            whisper: ToolStatus::default(),
            whisper_model: ToolStatus::default(),
            whisper_model_matches_preset: false,
        }
    }

    #[test]
    fn test_build_base_args_with_deno_and_ffmpeg() {
        let tools = mock_tools(true, true);
        let args = build_base_args(&tools, true, BrowserCookieSource::None);
        assert!(args.contains(&"--force-ipv4".to_string()));
        assert!(args.contains(&"--no-playlist".to_string()));
        assert!(!args.contains(&"--cookies-from-browser".to_string()));
        assert!(args.windows(2).any(|w| w[0] == "--js-runtimes" && w[1] == r"deno:C:\deno\deno.exe"));
        assert!(args.windows(2).any(|w| w[0] == "--remote-components" && w[1] == "ejs:github"));
        assert!(args.windows(2).any(|w| w[0] == "--ffmpeg-location" && w[1] == r"C:\ffmpeg\bin"));
    }

    #[test]
    fn test_build_base_args_without_deno() {
        let tools = mock_tools(false, true);
        let args = build_base_args(&tools, true, BrowserCookieSource::None);
        assert!(!args.contains(&"--js-runtimes".to_string()));
        assert!(!args.contains(&"--remote-components".to_string()));
    }

    #[test]
    fn test_build_base_args_with_cookies() {
        let tools = mock_tools(true, true);
        let args = build_base_args(&tools, false, BrowserCookieSource::Chrome);
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--cookies-from-browser" && w[1] == "chrome"));
    }

    fn base_req(tools: ToolsState) -> DownloadRequest {
        DownloadRequest {
            source: VideoSource::YouTube("https://www.youtube.com/watch?v=dQw4w9WgXcQ".to_string()),
            url: "https://www.youtube.com/watch?v=dQw4w9WgXcQ".to_string(),
            video_title: "Video: Test/Demo".to_string(),
            total_duration: 300.0,
            mode: DownloadMode::FullVideo,
            quality: QualityPreset::P1080,
            precise_cut: true,
            aspect_ratios: vec![AspectRatioMode::Original],
            webcam_corner: WebcamCorner::BottomLeft,
            subtitle_mode: SubtitleMode::Off,
            subtitle_lang: SubtitleLang::IdEn,
            browser_cookies: BrowserCookieSource::None,
            subfolder_per_video: false,
            encoder: GpuEncoder::Cpu,
            output_dir: PathBuf::from(r"D:\Videos\Clipper"),
            tools,
            enable_ejs_remote: true,
            subtitle_tracks: Vec::new(),
        }
    }

    #[test]
    fn test_build_download_args_clip_precise() {
        let clip = ClipPart {
            label: "Intro Seru".to_string(),
            start_sec: 90.0,
            end_sec: 150.5,
        };
        let mut req = base_req(mock_tools(true, true));
        req.mode = DownloadMode::Clips(vec![clip.clone()]);

        let args = build_download_args(&req, Some(&clip), &req.output_dir);
        assert!(!args.contains(&"--no-warnings".to_string()));
        assert!(args.contains(&"--force-ipv4".to_string()));
        assert!(args
            .windows(2)
            .any(|w| w[0] == "-S" && w[1] == FORMAT_SORT_PREFER_H264));
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--download-sections" && w[1] == "*00:01:30-00:02:30.5"));
        assert!(args.contains(&"--force-keyframes-at-cuts".to_string()));
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--downloader-args" && w[1] == FFMPEG_INPUT_NET_ARGS));
        assert!(!args.iter().any(|a| a.starts_with("ffmpeg_o:")));
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--merge-output-format" && w[1] == "mp4"));
        let out_idx = args.iter().position(|a| a == "-o").unwrap();
        assert!(args[out_idx + 1].contains("Video Test Demo - Intro Seru (01m30s_02m31s).%(ext)s"));
    }

    #[test]
    fn test_build_download_args_gpu_nvenc_precise() {
        let clip = ClipPart {
            label: "Bagian GPU".to_string(),
            start_sec: 10.0,
            end_sec: 40.0,
        };
        let mut req = base_req(mock_tools(true, true));
        req.video_title = "GPU Demo".to_string();
        req.mode = DownloadMode::Clips(vec![clip.clone()]);
        req.encoder = GpuEncoder::Nvenc;

        let args = build_download_args(&req, Some(&clip), &req.output_dir);
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--downloader-args" && w[1] == FFMPEG_INPUT_NET_ARGS));
        assert!(args.windows(2).any(|w| {
            w[0] == "--downloader-args"
                && w[1].starts_with("ffmpeg_o:")
                && w[1].contains("h264_nvenc")
        }));
    }

    #[test]
    fn test_build_download_args_safe_section_copy_fallback() {
        let clip = ClipPart {
            label: "Fallback".to_string(),
            start_sec: 711.0,
            end_sec: 715.0,
        };
        let mut req = base_req(mock_tools(true, true));
        req.mode = DownloadMode::Clips(vec![clip.clone()]);
        req.quality = QualityPreset::BestMp4;
        req.precise_cut = true;
        req.aspect_ratios = vec![AspectRatioMode::VerticalCrop];
        req.encoder = GpuEncoder::Nvenc;

        let args = build_download_args_with_mode(
            &req,
            Some(&clip),
            &req.output_dir,
            DownloadCompatMode::SafeSectionCopy,
        );
        assert!(args
            .windows(2)
            .any(|w| w[0] == "-f" && w[1].contains("vcodec^=avc1") && w[1].contains("vcodec!*=av01")));
        assert!(args
            .windows(2)
            .any(|w| w[0] == "-S" && w[1] == FORMAT_SORT_SAFE_HTTPS_H264));
        assert!(args.contains(&"--download-sections".to_string()));
        assert!(!args.contains(&"--force-keyframes-at-cuts".to_string()));
        assert!(!args.iter().any(|a| a.starts_with("ffmpeg_o:")));
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--downloader-args" && w[1] == FFMPEG_INPUT_NET_ARGS));
    }

    #[test]
    fn test_friendly_stall_error_mentions_ffmpeg_8_1() {
        let mut tools = mock_tools(true, true);
        tools.ffmpeg_known_bug = true;
        let msg_buggy = friendly_stall_error("Part 1", &tools, 45);
        assert!(msg_buggy.contains("8.1"));
        assert!(msg_buggy.contains("Pasang FFmpeg 8.0.1 Stabil"));

        tools.ffmpeg_known_bug = false;
        let msg_normal = friendly_stall_error("Part 1", &tools, 45);
        assert!(msg_normal.contains("45 dtk"));
        assert!(msg_normal.contains("CPU (libx264)"));
    }

    #[test]
    fn test_build_download_args_vertical_crop_and_blur() {
        let clip = ClipPart {
            label: "Shorts".to_string(),
            start_sec: 10.0,
            end_sec: 40.0,
        };
        let mut req = base_req(mock_tools(true, true));
        req.mode = DownloadMode::Clips(vec![clip.clone()]);
        req.precise_cut = false;
        req.aspect_ratios = vec![AspectRatioMode::VerticalCrop];
        req.encoder = GpuEncoder::Nvenc;

        let crop_args = build_download_args(&req, Some(&clip), &req.output_dir);
        assert!(crop_args.contains(&"--force-keyframes-at-cuts".to_string()));
        assert!(crop_args.iter().any(|a| {
            a.starts_with("ffmpeg_o:") && a.contains("crop=1080:1920") && a.contains("h264_nvenc")
        }));

        req.aspect_ratios = vec![AspectRatioMode::VerticalBlur];
        let blur_args = build_download_args(&req, Some(&clip), &req.output_dir);
        assert!(blur_args.iter().any(|a| {
            a.starts_with("ffmpeg_o:") && a.contains("boxblur=25:5") && a.contains("h264_nvenc")
        }));
    }

    #[test]
    fn test_build_download_args_podcast_split_auto_gaming_and_multi_ratio() {
        let clip = ClipPart {
            label: "Podcast".to_string(),
            start_sec: 10.0,
            end_sec: 40.0,
        };
        let mut req = base_req(mock_tools(true, true));
        req.mode = DownloadMode::Clips(vec![clip.clone()]);
        req.precise_cut = false;
        req.encoder = GpuEncoder::Nvenc;

        req.aspect_ratios = vec![AspectRatioMode::PodcastSplit];
        let split_args = build_download_args(&req, Some(&clip), &req.output_dir);
        assert!(split_args.contains(&"--force-keyframes-at-cuts".to_string()));
        assert!(split_args.iter().any(|a| {
            a.starts_with("ffmpeg_o:") && a.contains("vstack") && a.contains("h264_nvenc")
        }));

        req.aspect_ratios = vec![AspectRatioMode::GamingWebcam];
        req.webcam_corner = WebcamCorner::TopLeft;
        let game_args = build_download_args(&req, Some(&clip), &req.output_dir);
        assert!(game_args.iter().any(|a| {
            a.starts_with("ffmpeg_o:") && a.contains("1080:640") && a.contains("1080:1280")
        }));

        // GamingWebcam + AutoFace must skip static -vf so sendcmd full-frame face detector runs post-download
        req.webcam_corner = WebcamCorner::AutoFace;
        let game_auto_args = build_download_args(&req, Some(&clip), &req.output_dir);
        assert!(!game_auto_args.iter().any(|a| a.contains("-vf")));

        req.aspect_ratios = vec![AspectRatioMode::PodcastAutoSpeaker];
        let auto_args = build_download_args(&req, Some(&clip), &req.output_dir);
        // Dynamic speaker tracking runs post-download/cut via sendcmd, so yt-dlp shouldn't inject a static -vf
        assert!(!auto_args.iter().any(|a| a.contains("-vf")));

        // Multi-ratio must also skip static -vf in yt-dlp so post-processor renders all selected ratios from clean 16:9
        req.aspect_ratios = vec![AspectRatioMode::Original, AspectRatioMode::GamingWebcam];
        let multi_args = build_download_args(&req, Some(&clip), &req.output_dir);
        assert!(!multi_args.iter().any(|a| a.contains("-vf")));
    }

    #[test]
    fn test_extract_and_select_subtitle_tracks() {
        let json = serde_json::json!({
            "subtitles": {
                "id": [
                    {"ext": "vtt", "url": "https://www.youtube.com/api/timedtext?lang=id"},
                    {"ext": "srv3", "url": "https://www.youtube.com/api/timedtext?fmt=srv3"}
                ]
            },
            "automatic_captions": {
                "id": [
                    {"ext": "vtt", "url": "https://www.youtube.com/api/timedtext?kind=asr&lang=id"}
                ],
                "en-US": [
                    {"ext": "srt", "url": "https://www.youtube.com/api/timedtext?lang=en&fmt=srt"}
                ]
            }
        });
        let tracks = extract_subtitle_tracks_from_json(&json);
        assert_eq!(tracks.len(), 3);
        let picked = select_best_subtitle_tracks(&tracks, SubtitleLang::IdEn);
        assert_eq!(picked[0].lang, "id");
        assert!(!picked[0].is_auto);
    }

    #[test]
    fn test_build_download_args_gpu_skipped_when_fast_or_audio() {
        let clip = ClipPart {
            label: "Cepat".to_string(),
            start_sec: 10.0,
            end_sec: 40.0,
        };
        let mut fast_req = base_req(mock_tools(true, true));
        fast_req.video_title = "Fast Demo".to_string();
        fast_req.mode = DownloadMode::Clips(vec![clip.clone()]);
        fast_req.precise_cut = false;
        fast_req.encoder = GpuEncoder::Nvenc;
        let fast_args = build_download_args(&fast_req, Some(&clip), &fast_req.output_dir);
        assert!(!fast_args.iter().any(|a| a.starts_with("ffmpeg_o:")));

        let mut audio_req = fast_req.clone();
        audio_req.video_title = "Audio Demo".to_string();
        audio_req.quality = QualityPreset::AudioMp3;
        audio_req.precise_cut = true;
        audio_req.aspect_ratios = vec![AspectRatioMode::VerticalCrop];
        let audio_args = build_download_args(&audio_req, Some(&clip), &audio_req.output_dir);
        assert!(!audio_args.iter().any(|a| a.starts_with("ffmpeg_o:")));

        let full_args = build_download_args(&fast_req, None, &fast_req.output_dir);
        assert!(!full_args.iter().any(|a| a.starts_with("ffmpeg_o:")));
    }

    #[test]
    fn test_extract_viral_moments() {
        let heatmap = vec![
            HeatmapPoint { start_time: 0.0, end_time: 20.0, value: 0.2 },
            HeatmapPoint { start_time: 20.0, end_time: 40.0, value: 0.95 },
            HeatmapPoint { start_time: 40.0, end_time: 60.0, value: 0.90 },
            HeatmapPoint { start_time: 100.0, end_time: 120.0, value: 0.85 },
            HeatmapPoint { start_time: 200.0, end_time: 220.0, value: 0.70 },
        ];
        let clips = extract_viral_moments(&heatmap, 250.0, 3, 30.0);
        assert_eq!(clips.len(), 3);
        assert!(clips[0].start_sec < clips[1].start_sec);
        assert!(clips[1].start_sec < clips[2].start_sec);
        assert_eq!(clips[0].label, "Momen Viral 1");
    }

    #[test]
    fn test_friendly_ytdlp_error_ffmpeg_403() {
        let msg = friendly_ytdlp_error("ERROR: ffmpeg exited with code 3436169992");
        assert!(msg.contains("3436169992"));
        assert!(msg.contains("Update yt-dlp Otomatis"));
    }

    #[test]
    fn test_build_download_args_full_mp3() {
        let mut req = base_req(mock_tools(false, true));
        req.url = "https://youtu.be/abc123".to_string();
        req.video_title = "Lagu Santai".to_string();
        req.total_duration = 200.0;
        req.quality = QualityPreset::AudioMp3;
        req.precise_cut = false;
        req.output_dir = PathBuf::from(r"D:\Music");
        req.enable_ejs_remote = false;

        let args = build_download_args(&req, None, &req.output_dir);
        assert!(!args.contains(&"--download-sections".to_string()));
        assert!(!args.contains(&"--force-keyframes-at-cuts".to_string()));
        assert!(args.contains(&"-x".to_string()));
        assert!(args.windows(2).any(|w| w[0] == "--audio-format" && w[1] == "mp3"));
        assert_eq!(args.last().unwrap(), "https://youtu.be/abc123");
    }

    #[test]
    fn test_parse_best_storyboard_and_lookup() {
        let formats: Vec<Value> = serde_json::from_str(
            r#"[
                {
                    "format_note": "storyboard",
                    "width": 80, "height": 45, "rows": 5, "columns": 5, "fps": 1.0,
                    "fragments": [{"url": "https://i.ytimg.com/sb0.jpg", "duration": 25.0}]
                },
                {
                    "format_note": "storyboard",
                    "width": 160, "height": 90, "rows": 3, "columns": 4, "fps": 0.5,
                    "fragments": [
                        {"url": "https://i.ytimg.com/sb1_0.jpg", "duration": 24.0},
                        {"url": "https://i.ytimg.com/sb1_1.jpg", "duration": 10.0}
                    ]
                }
            ]"#,
        )
        .unwrap();

        let sb = parse_best_storyboard(&formats).expect("should pick 160x90 storyboard");
        assert_eq!(sb.tile_width, 160);
        assert_eq!(sb.tile_height, 90);
        assert_eq!(
            sb.lookup_frame(0.0),
            Some(StoryboardFrame {
                fragment_index: 0,
                row: 0,
                col: 0
            })
        );
        // At 10.0s -> frame 5 (10 * 0.5) in 4 cols -> row 1, col 1
        assert_eq!(
            sb.lookup_frame(10.0),
            Some(StoryboardFrame {
                fragment_index: 0,
                row: 1,
                col: 1
            })
        );
        // At 26.0s -> 2.0s into fragment 1 -> frame 1 -> row 0, col 1
        assert_eq!(
            sb.lookup_frame(26.0),
            Some(StoryboardFrame {
                fragment_index: 1,
                row: 0,
                col: 1
            })
        );
        // Overflow past video end clamps cleanly inside fragment 1 (10s * 0.5fps = 5 frames max -> idx 4 -> row 1, col 0)
        assert_eq!(
            sb.lookup_frame(999.0),
            Some(StoryboardFrame {
                fragment_index: 1,
                row: 1,
                col: 0
            })
        );
    }

    #[test]
    fn test_generate_auto_split_parts() {
        let exact = generate_auto_split_parts(120.0, 60.0);
        assert_eq!(exact.len(), 2);
        assert_eq!(exact[0].start_sec, 0.0);
        assert_eq!(exact[0].end_sec, 60.0);
        assert_eq!(exact[1].start_sec, 60.0);
        assert_eq!(exact[1].end_sec, 120.0);

        // Tiny remainder (<2s) gets merged cleanly
        let merged = generate_auto_split_parts(61.5, 30.0);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[1].end_sec, 61.5);

        // Caps at 60 parts max
        let capped = generate_auto_split_parts(10_000.0, 10.0);
        assert_eq!(capped.len(), 60);
    }

    #[test]
    fn test_parse_preview_stream_urls_prefers_muxed_360p() {
        let formats: Vec<Value> = serde_json::from_str(
            r#"[
                {"format_note": "storyboard", "ext": "mhtml", "url": "https://example.com/sb.jpg"},
                {"url": "https://example.com/v1080.mp4", "vcodec": "avc1", "acodec": "none", "height": 1080, "protocol": "https", "ext": "mp4"},
                {"url": "https://example.com/mux720.webm", "vcodec": "vp9", "acodec": "opus", "height": 720, "protocol": "https", "ext": "webm"},
                {"url": "https://example.com/mux360.mp4", "vcodec": "avc1.42001E", "acodec": "mp4a.40.2", "height": 360, "protocol": "https", "ext": "mp4", "http_headers": {"User-Agent": "TestUA/1.0"}}
            ]"#,
        )
        .unwrap();

        let parsed = parse_preview_stream_urls(&formats).expect("should find muxed 360p");
        assert_eq!(parsed.video_url, "https://example.com/mux360.mp4");
        assert!(parsed.audio_url.is_none());
        assert_eq!(parsed.user_agent.as_deref(), Some("TestUA/1.0"));
    }

    #[test]
    fn test_parse_preview_stream_urls_falls_back_to_dash_pair() {
        let formats: Vec<Value> = serde_json::from_str(
            r#"[
                {"url": "https://example.com/v480.mp4", "vcodec": "avc1.4d401f", "acodec": "none", "height": 480, "protocol": "https", "ext": "mp4"},
                {"url": "https://example.com/v1080.mp4", "vcodec": "avc1.640028", "acodec": "none", "height": 1080, "protocol": "https", "ext": "mp4"},
                {"url": "https://example.com/a128.m4a", "vcodec": "none", "acodec": "mp4a.40.2", "abr": 128.0, "protocol": "https", "ext": "m4a"},
                {"url": "https://example.com/a64.webm", "vcodec": "none", "acodec": "opus", "abr": 64.0, "protocol": "https", "ext": "webm"}
            ]"#,
        )
        .unwrap();

        let parsed = parse_preview_stream_urls(&formats).expect("should pair 480p + m4a");
        assert_eq!(parsed.video_url, "https://example.com/v480.mp4");
        assert_eq!(parsed.audio_url.as_deref(), Some("https://example.com/a128.m4a"));
    }

    #[test]
    fn test_extract_viral_recommendations_ranked_and_smart_lead_in() {
        let heatmap = vec![
            HeatmapPoint { start_time: 0.0, end_time: 10.0, value: 0.15 },
            HeatmapPoint { start_time: 10.0, end_time: 20.0, value: 0.40 },
            HeatmapPoint { start_time: 20.0, end_time: 30.0, value: 0.30 },
            HeatmapPoint { start_time: 80.0, end_time: 90.0, value: 0.50 },
            HeatmapPoint { start_time: 90.0, end_time: 100.0, value: 1.00 },
            HeatmapPoint { start_time: 100.0, end_time: 110.0, value: 0.60 },
            HeatmapPoint { start_time: 180.0, end_time: 190.0, value: 0.35 },
            HeatmapPoint { start_time: 190.0, end_time: 200.0, value: 0.78 },
            HeatmapPoint { start_time: 200.0, end_time: 210.0, value: 0.45 },
        ];
        let recs = extract_viral_recommendations(&heatmap, 300.0, 3, 40.0);
        assert_eq!(recs.len(), 3);
        // Rank 1 must be the peak around 95s (smart 35% lead-in => 95 - 14 = 81s .. 121s)
        assert_eq!(recs[0].rank, 1);
        assert!((recs[0].peak_sec - 95.0).abs() < 0.1);
        assert!((recs[0].start_sec - 81.0).abs() <= 1.0);
        assert!((recs[0].end_sec - 121.0).abs() <= 1.0);
        assert!((recs[0].intensity - 1.0).abs() < 0.01);
        // Rank 2 must be the peak around 195s
        assert_eq!(recs[1].rank, 2);
        assert!((recs[1].peak_sec - 195.0).abs() < 0.1);
    }
}
