use crate::captions::parse_vtt_to_srt;
use crate::config::{is_auto_model, AiProvider, AiSettings, BrowserCookieSource, SubtitleLang};
use crate::local_ai::{
    cached_or_detect_hardware_profile, ensure_ollama_running, is_local_ollama_url,
    normalize_ollama_root, unload_ollama_model, HardwareProfile, LocalAiTier,
};
use crate::time_utils::{format_timestamp, parse_srt_timestamp, parse_timestamp};
use crate::tools::{ipv4_http_client, ToolsState, CREATE_NO_WINDOW};
use crate::ytdlp::{
    build_base_args, extract_viral_recommendations, kill_process_tree, read_cr_lf_stream,
    select_best_subtitle_tracks, HeatmapPoint, SubtitleTrack, VideoInfo, VideoSource,
};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot};

static AI_HTTP_CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
static OLLAMA_INFERENCE_CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
static DISCOVERED_MODELS_CACHE: OnceLock<Mutex<HashMap<String, Vec<String>>>> = OnceLock::new();

/// Single timestamped transcript cue parsed from SRT/VTT subtitles.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptCue {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
}

/// Compacted transcript block sent to LLM and displayed in the transcript viewer.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptBlock {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub peak_heatmap: f64,
}

/// Complete Stage 1 transcript output ready for LLM analysis.
#[derive(Debug, Clone)]
pub struct TranscriptResult {
    pub source_label: String,
    pub cues: Vec<TranscriptCue>,
    pub blocks: Vec<TranscriptBlock>,
    pub formatted_text: String,
}

/// Single AI-curated trending clip candidate returned by Stage 2.
#[derive(Debug, Clone, PartialEq)]
pub struct AiViralClip {
    pub rank: usize,
    pub title: String,
    pub hook: String,
    pub reason: String,
    pub category: String,
    pub viral_score: u8,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Final combined result returned to the UI.
#[derive(Debug, Clone)]
pub struct AiViralResult {
    pub provider_label: String,
    pub model_name: String,
    pub transcript_source: String,
    pub transcript_cue_count: usize,
    pub transcript_text: String,
    pub clips: Vec<AiViralClip>,
}

/// Detailed result returned by `test_ai_connection` and surfaced in Settings UI.
#[derive(Debug, Clone)]
pub struct AiConnectionTestResult {
    pub message: String,
    pub resolved_model: String,
    pub auto_healed_to_auto: bool,
    pub discovered_models: Vec<String>,
}

/// Shared HTTP client for cloud LLM APIs and local endpoints (Ollama/LM Studio).
pub fn ai_http_client() -> Result<&'static reqwest::Client, String> {
    let res = AI_HTTP_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent("Clipper/1.0")
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|e| format!("Gagal menginisialisasi HTTP client AI: {e}"))
    });
    match res {
        Ok(client) => Ok(client),
        Err(err) => Err(err.clone()),
    }
}

/// Long-timeout HTTP client for local Ollama inference (large 14B/32B models or CPU fallback).
fn ollama_inference_http_client() -> Result<&'static reqwest::Client, String> {
    let res = OLLAMA_INFERENCE_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent("Clipper/1.0")
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(600))
            .build()
            .map_err(|e| format!("Gagal menginisialisasi HTTP client Ollama: {e}"))
    });
    match res {
        Ok(client) => Ok(client),
        Err(err) => Err(err.clone()),
    }
}

/// Parses clean SRT subtitle text into timestamped `TranscriptCue`s, merging adjacent duplicates.
pub fn parse_srt_to_cues(srt: &str) -> Vec<TranscriptCue> {
    let normalized = srt
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");

    let mut cues: Vec<TranscriptCue> = Vec::new();

    for raw_block in normalized.split("\n\n") {
        let lines: Vec<&str> = raw_block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        let Some(arrow_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let Some((lhs, rhs_full)) = lines[arrow_idx].split_once("-->") else {
            continue;
        };
        let rhs = rhs_full.split_whitespace().next().unwrap_or("");
        let (Some(start_sec), Some(end_sec)) = (parse_srt_timestamp(lhs), parse_srt_timestamp(rhs))
        else {
            continue;
        };
        if !start_sec.is_finite() || !end_sec.is_finite() || end_sec <= start_sec {
            continue;
        }
        let joined = lines[arrow_idx + 1..]
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let clean = strip_inline_markup(&joined);
        if clean.is_empty() || is_bracket_noise_only(&clean) {
            continue;
        }
        if let Some(prev) = cues.last_mut() {
            if prev.text.eq_ignore_ascii_case(&clean) && start_sec <= prev.end_sec + 1.5 {
                prev.end_sec = prev.end_sec.max(end_sec);
                continue;
            }
        }
        cues.push(TranscriptCue {
            start_sec,
            end_sec,
            text: clean,
        });
    }

    cues
}

fn strip_inline_markup(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_angle = false;
    let mut in_brace = false;
    for ch in s.chars() {
        match ch {
            '<' => in_angle = true,
            '>' => in_angle = false,
            '{' => in_brace = true,
            '}' => in_brace = false,
            _ if !in_angle && !in_brace => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_bracket_noise_only(s: &str) -> bool {
    let t = s.trim();
    if (t.starts_with('[') && t.ends_with(']')) || (t.starts_with('(') && t.ends_with(')')) {
        let inner = t[1..t.len().saturating_sub(1)].trim();
        return inner.len() <= 24;
    }
    false
}

/// Groups dense word/line subtitle cues into ~12–15 second readable blocks and annotates heatmap peaks.
pub fn compact_cues_into_blocks(
    cues: &[TranscriptCue],
    heatmap: &[HeatmapPoint],
    use_heatmap_boost: bool,
) -> Vec<TranscriptBlock> {
    if cues.is_empty() {
        return Vec::new();
    }

    const TARGET_BLOCK_SECS: f64 = 13.5;
    const MAX_GAP_SECS: f64 = 4.0;
    const MAX_BLOCK_CHARS: usize = 360;

    let mut blocks: Vec<TranscriptBlock> = Vec::new();
    let mut cur_start = cues[0].start_sec;
    let mut cur_end = cues[0].end_sec;
    let mut cur_text = cues[0].text.clone();

    for cue in &cues[1..] {
        let gap = (cue.start_sec - cur_end).max(0.0);
        let spanned = cue.end_sec - cur_start;
        let would_exceed = spanned > TARGET_BLOCK_SECS
            || gap > MAX_GAP_SECS
            || (cur_text.len() + 1 + cue.text.len()) > MAX_BLOCK_CHARS;

        if would_exceed {
            blocks.push(TranscriptBlock {
                start_sec: cur_start,
                end_sec: cur_end,
                text: cur_text,
                peak_heatmap: if use_heatmap_boost {
                    peak_heatmap_in_range(heatmap, cur_start, cur_end)
                } else {
                    0.0
                },
            });
            cur_start = cue.start_sec;
            cur_end = cue.end_sec;
            cur_text = cue.text.clone();
        } else {
            cur_end = cur_end.max(cue.end_sec);
            if !cur_text.is_empty() {
                cur_text.push(' ');
            }
            cur_text.push_str(&cue.text);
        }
    }

    blocks.push(TranscriptBlock {
        start_sec: cur_start,
        end_sec: cur_end,
        text: cur_text,
        peak_heatmap: if use_heatmap_boost {
            peak_heatmap_in_range(heatmap, cur_start, cur_end)
        } else {
            0.0
        },
    });

    blocks
}

fn peak_heatmap_in_range(heatmap: &[HeatmapPoint], start_sec: f64, end_sec: f64) -> f64 {
    let mut peak = 0.0_f64;
    for pt in heatmap {
        if pt.end_time >= start_sec && pt.start_time <= end_sec && pt.value.is_finite() {
            peak = peak.max(pt.value.clamp(0.0, 1.0));
        }
    }
    peak
}

/// Formats blocks into clean timestamped lines (optionally prefixed with heatmap tags).
pub fn format_blocks_text(blocks: &[TranscriptBlock], include_heatmap_tags: bool) -> String {
    let mut out = String::new();
    for b in blocks {
        let ts = format_timestamp(b.start_sec);
        if include_heatmap_tags && b.peak_heatmap >= 0.65 {
            let pct = (b.peak_heatmap * 100.0).round() as u32;
            let _ = writeln!(out, "[{ts}] [★ Replay {pct}%] {}", b.text);
        } else {
            let _ = writeln!(out, "[{ts}] {}", b.text);
        }
    }
    out.trim_end().to_string()
}

/// Splits transcript lines into overlapping chunks respecting `max_chars` per LLM call.
/// For extreme-length videos exceeding 6 chunks, prioritizes chunks with Most Replayed signals
/// or distributes 6 representative chunks evenly across the timeline.
pub fn split_transcript_into_chunks(
    formatted_lines: &str,
    max_chars: usize,
    max_chunks: usize,
) -> Vec<String> {
    let max_chars = max_chars.max(2_000);
    if formatted_lines.len() <= max_chars {
        return vec![formatted_lines.to_string()];
    }

    let lines: Vec<&str> = formatted_lines
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut raw_chunks: Vec<(f64, String)> = Vec::new();
    let mut idx = 0_usize;

    while idx < lines.len() {
        let mut chunk = String::new();
        let mut end_idx = idx;
        let mut replay_score = 0.0_f64;

        while end_idx < lines.len() {
            let line = lines[end_idx];
            if !chunk.is_empty() && chunk.len() + line.len() + 1 > max_chars {
                break;
            }
            if !chunk.is_empty() {
                chunk.push('\n');
            }
            chunk.push_str(line);
            if line.contains("[★ Replay") {
                replay_score += 1.0;
            }
            end_idx += 1;
        }

        if end_idx == idx {
            let truncated: String = lines[idx].chars().take(max_chars).collect();
            raw_chunks.push((0.0, truncated));
            idx += 1;
            continue;
        }

        raw_chunks.push((replay_score, chunk));
        if end_idx >= lines.len() {
            break;
        }

        // Backtrack ~1,500 chars for smooth conversational overlap across chunk borders
        let mut overlap_chars = 0_usize;
        let mut next_idx = end_idx;
        while next_idx > idx + 1 && overlap_chars < 1_500 {
            next_idx -= 1;
            overlap_chars += lines[next_idx].len() + 1;
        }
        idx = next_idx;
    }

    let cap = max_chunks.max(1);
    if raw_chunks.len() <= cap {
        return raw_chunks.into_iter().map(|(_, c)| c).collect();
    }

    let has_replay = raw_chunks.iter().any(|(score, _)| *score > 0.0);
    if has_replay {
        let mut indexed: Vec<(usize, f64)> = raw_chunks
            .iter()
            .enumerate()
            .map(|(i, (score, _))| (i, *score))
            .collect();
        indexed.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut keep_indices: Vec<usize> = indexed.into_iter().take(cap).map(|(i, _)| i).collect();
        keep_indices.sort_unstable();
        return keep_indices
            .into_iter()
            .map(|i| raw_chunks[i].1.clone())
            .collect();
    }

    // Evenly sample `cap` chunks from start to end
    let n = raw_chunks.len();
    let mut picked = Vec::with_capacity(cap);
    for k in 0..cap {
        let pos = if cap == 1 {
            0
        } else {
            (k * (n - 1)) / (cap - 1)
        };
        if let Some((_, chunk)) = raw_chunks.get(pos) {
            picked.push(chunk.clone());
        }
    }
    picked
}

/// RAII temp-dir guard so temporary subtitle downloads are always deleted.
struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Stage 1: Fast subtitle-to-transcript fetcher (direct HTTP tracks first, yt-dlp `--skip-download` fallback, or local `.srt`/`.vtt`).
#[allow(clippy::too_many_arguments)]
pub async fn fetch_transcript_fast(
    video: &VideoInfo,
    preferred_lang: SubtitleLang,
    tools: &ToolsState,
    enable_ejs_remote: bool,
    cookies: BrowserCookieSource,
    use_heatmap_boost: bool,
    progress_tx: &mpsc::UnboundedSender<String>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<TranscriptResult, String> {
    let build_result = |source_label: String, cues: Vec<TranscriptCue>| -> TranscriptResult {
        let blocks = compact_cues_into_blocks(&cues, &video.heatmap, use_heatmap_boost);
        let formatted_text = format_blocks_text(&blocks, false);
        TranscriptResult {
            source_label,
            cues,
            blocks,
            formatted_text,
        }
    };

    match &video.source {
        VideoSource::LocalFile(path) => {
            let _ = progress_tx.send("Mencari file subtitle lokal (.srt / .vtt)...".to_string());
            for ext in ["srt", "vtt"] {
                let candidate = path.with_extension(ext);
                if candidate.is_file() {
                    let raw = std::fs::read_to_string(&candidate)
                        .map_err(|e| format!("Gagal membaca subtitle lokal: {e}"))?;
                    let srt = if ext == "vtt" {
                        parse_vtt_to_srt(&raw)
                    } else {
                        raw
                    };
                    let cues = parse_srt_to_cues(&srt);
                    if !cues.is_empty() {
                        return Ok(build_result(
                            format!(
                                "Subtitle lokal ({})",
                                candidate
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or(ext)
                            ),
                            cues,
                        ));
                    }
                }
            }
            Err(
                "Jalur Cepat Subtitle untuk video lokal membutuhkan file `.srt` atau `.vtt` dengan nama yang sama di folder video tersebut."
                    .to_string(),
            )
        }
        VideoSource::YouTube(url) => {
            // Path A: Direct HTTP subtitle track download from already-fetched VideoInfo metadata
            if !video.subtitle_tracks.is_empty() {
                let mut candidates: Vec<&SubtitleTrack> =
                    select_best_subtitle_tracks(&video.subtitle_tracks, preferred_lang);
                if candidates.is_empty() {
                    candidates =
                        select_best_subtitle_tracks(&video.subtitle_tracks, SubtitleLang::IdEn);
                }
                if candidates.is_empty() {
                    candidates = video.subtitle_tracks.iter().take(3).collect();
                }

                if !candidates.is_empty() {
                    if let Ok(client) = ipv4_http_client() {
                        for track in candidates {
                            let _ = progress_tx.send(format!(
                                "Mengambil transkrip YouTube ({}, {})...",
                                track.lang,
                                if track.is_auto { "auto-caption" } else { "manual" }
                            ));

                            let req_fut = async {
                                let resp =
                                    client.get(&track.url).send().await.map_err(|e| e.to_string())?;
                                if !resp.status().is_success() {
                                    return Err(format!("HTTP {}", resp.status()));
                                }
                                resp.text().await.map_err(|e| e.to_string())
                            };

                            let body_res = tokio::select! {
                                _ = &mut *cancel_rx => {
                                    return Err("Analisis AI dibatalkan.".to_string());
                                }
                                r = req_fut => r,
                            };

                            if let Ok(body) = body_res {
                                let srt = if track.ext.eq_ignore_ascii_case("vtt") {
                                    parse_vtt_to_srt(&body)
                                } else {
                                    body
                                };
                                let cues = parse_srt_to_cues(&srt);
                                if !cues.is_empty() {
                                    let kind = if track.is_auto { "auto" } else { "manual" };
                                    return Ok(build_result(
                                        format!("Subtitle YouTube ({} · {kind})", track.lang),
                                        cues,
                                    ));
                                }
                            }
                        }
                    }
                }
            }

            // Path B: Fallback yt-dlp --skip-download --write-subs --write-auto-subs
            let _ = progress_tx.send("Mengambil transkrip via yt-dlp (tanpa unduh video)...".to_string());
            let (lang_label, cues) = fetch_subtitle_via_ytdlp_temp(
                url,
                preferred_lang,
                tools,
                enable_ejs_remote,
                cookies,
                cancel_rx,
            )
            .await?;

            Ok(build_result(format!("Subtitle yt-dlp ({lang_label})"), cues))
        }
    }
}

async fn fetch_subtitle_via_ytdlp_temp(
    url: &str,
    preferred_lang: SubtitleLang,
    tools: &ToolsState,
    enable_ejs_remote: bool,
    cookies: BrowserCookieSource,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<(String, Vec<TranscriptCue>), String> {
    let ytdlp_path = tools
        .ytdlp
        .path
        .as_ref()
        .ok_or_else(|| "yt-dlp tidak ditemukan.".to_string())?;

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let temp_dir = std::env::temp_dir().join(format!("clipper_ai_sub_{}_{}", std::process::id(), stamp));
    std::fs::create_dir_all(&temp_dir)
        .map_err(|e| format!("Gagal membuat folder sementara subtitle: {e}"))?;
    let _guard = TempDirGuard(temp_dir.clone());

    let sub_langs_owned = match preferred_lang {
        SubtitleLang::Id | SubtitleLang::IdEn | SubtitleLang::Auto => {
            "id,en,id.*,en.*".to_string()
        }
        SubtitleLang::En => "en,id,en.*,id.*".to_string(),
        other => format!("{c},{c}.*,en,id", c = other.whisper_code()),
    };
    let sub_langs = sub_langs_owned.as_str();
    let out_tmpl = temp_dir.join("sub.%(ext)s");
    let mut args = build_base_args(tools, enable_ejs_remote, cookies);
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
        sub_langs.to_string(),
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

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Gagal menjalankan yt-dlp untuk mengambil subtitle: {e}"))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (line_tx, mut line_rx) = mpsc::unbounded_channel::<String>();
    if let Some(out) = stdout {
        let tx = line_tx.clone();
        tokio::spawn(async move { read_cr_lf_stream(out, tx).await });
    }
    if let Some(err) = stderr {
        let tx = line_tx.clone();
        tokio::spawn(async move { read_cr_lf_stream(err, tx).await });
    }
    drop(line_tx);

    let timeout = tokio::time::sleep(Duration::from_secs(25));
    tokio::pin!(timeout);

    let mut timed_out = false;
    let mut last_line = String::new();

    loop {
        tokio::select! {
            _ = &mut *cancel_rx => {
                kill_process_tree(&mut child).await;
                return Err("Analisis AI dibatalkan.".to_string());
            }
            _ = &mut timeout => {
                timed_out = true;
                kill_process_tree(&mut child).await;
                break;
            }
            maybe_line = line_rx.recv() => {
                match maybe_line {
                    Some(line) => {
                        let t = line.trim();
                        if !t.is_empty() {
                            last_line = t.to_string();
                        }
                    }
                    None => break,
                }
            }
        }
    }

    let _ = child.wait().await;

    let mut files: Vec<(i32, String, PathBuf)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&temp_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let lower = name.to_ascii_lowercase();
            if !(lower.ends_with(".srt") || lower.ends_with(".vtt")) {
                continue;
            }
            let mut score = if lower.ends_with(".srt") { 10 } else { 5 };
            let lang_tag = if lower.contains(".id") {
                if matches!(preferred_lang, SubtitleLang::Id | SubtitleLang::IdEn) {
                    score += 5;
                }
                "id"
            } else if lower.contains(".en") {
                if preferred_lang == SubtitleLang::En {
                    score += 5;
                }
                "en"
            } else {
                "auto"
            };
            files.push((score, lang_tag.to_string(), p));
        }
    }
    files.sort_by(|a, b| b.0.cmp(&a.0));

    for (_, lang_tag, path) in files {
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if raw.trim().is_empty() {
                continue;
            }
            let is_vtt = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("vtt"));
            let srt = if is_vtt {
                parse_vtt_to_srt(&raw)
            } else {
                raw
            };
            let cues = parse_srt_to_cues(&srt);
            if !cues.is_empty() {
                return Ok((lang_tag, cues));
            }
        }
    }

    if timed_out {
        Err("Waktu habis (25 dtk) saat mengambil subtitle YouTube. Coba aktifkan Cookies Browser jika video terbatas.".to_string())
    } else if !last_line.is_empty() {
        Err(format!(
            "Subtitle/transkrip tidak tersedia untuk video ini ({last_line})."
        ))
    } else {
        Err("Video ini tidak memiliki subtitle atau auto-caption YouTube.".to_string())
    }
}

/// Computes the OpenAI-compatible chat completions URL for non-Gemini providers.
pub fn openai_compatible_endpoint(provider: AiProvider, base_url: &str) -> String {
    let base = base_url.trim().trim_end_matches('/');
    match provider {
        AiProvider::Ollama => {
            if base.ends_with("/v1") {
                format!("{base}/chat/completions")
            } else {
                format!("{base}/v1/chat/completions")
            }
        }
        AiProvider::CustomOpenAi => {
            if base.ends_with("/chat/completions") {
                base.to_string()
            } else {
                format!("{base}/chat/completions")
            }
        }
        _ => format!("{base}/chat/completions"),
    }
}

fn validate_ai_settings(ai: &AiSettings) -> Result<String, String> {
    let p = ai.provider;
    let base_url = ai.effective_base_url(p);

    if p.requires_api_key() && ai.api_key(p).trim().is_empty() {
        return Err(format!(
            "API Key untuk {} belum diisi. Buka Pengaturan -> AI Viral Finder.",
            p.label()
        ));
    }
    if p.uses_custom_base_url() && base_url.is_empty() {
        return Err(format!("Base URL untuk {} belum diisi.", p.label()));
    }
    Ok(base_url)
}

fn key_fingerprint(raw: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in raw.trim().as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn provider_cache_key(ai: &AiSettings) -> String {
    let p = ai.provider;
    let base = ai.effective_base_url(p);
    let fp = key_fingerprint(ai.api_key(p));
    format!("{}:{base}:{fp:016x}", p.label())
}

fn cached_models_map() -> &'static Mutex<HashMap<String, Vec<String>>> {
    DISCOVERED_MODELS_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Discovers live models supported by the configured provider & credentials, ranked best + cheapest first.
pub async fn discover_provider_models(
    ai: &AiSettings,
    force_refresh: bool,
) -> Result<Vec<String>, String> {
    let base_url = validate_ai_settings(ai)?;
    let cache_key = provider_cache_key(ai);
    if !force_refresh {
        if let Ok(guard) = cached_models_map().lock() {
            if let Some(hit) = guard.get(&cache_key) {
                if !hit.is_empty() {
                    return Ok(hit.clone());
                }
            }
        }
    }

    let client = ai_http_client()?;
    let provider = ai.provider;
    let api_key = ai.api_key(provider).trim().to_string();

    if provider == AiProvider::Ollama && is_local_ollama_url(&base_url) {
        ensure_ollama_running(&base_url).await?;
    }

    let discovered = match provider {
        AiProvider::Gemini => fetch_gemini_models(client, &base_url, &api_key).await?,
        AiProvider::Ollama => fetch_ollama_models(client, &base_url).await?,
        AiProvider::OpenRouter => fetch_openrouter_models(client, &base_url, &api_key).await?,
        _ => fetch_openai_family_models(client, provider, &base_url, &api_key).await?,
    };

    if discovered.is_empty() {
        return Err(if provider == AiProvider::Ollama {
            "Belum ada model AI lokal terpasang di Ollama. Klik \"Pasang Ollama & Unduh Model\" di Pengaturan -> AI Viral Finder."
                .to_string()
        } else {
            format!(
                "Tidak ada model chat yang cocok ditemukan pada akun {}.",
                provider.label()
            )
        });
    }

    if let Ok(mut guard) = cached_models_map().lock() {
        guard.insert(cache_key, discovered.clone());
    }
    Ok(discovered)
}

async fn fetch_gemini_models(
    client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
) -> Result<Vec<String>, String> {
    let url = format!(
        "{}/v1beta/models?pageSize=100",
        base_url.trim_end_matches('/')
    );
    let resp = client
        .get(&url)
        .header("x-goog-api-key", api_key)
        .send()
        .await
        .map_err(|e| format!("Gagal mengambil daftar model Gemini: {e}"))?;

    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("Gagal membaca daftar model Gemini: {e}"))?;
    if !status.is_success() {
        return Err(map_llm_http_error(AiProvider::Gemini, status.as_u16(), &text));
    }

    let val: Value = serde_json::from_str(&text)
        .map_err(|e| format!("JSON daftar model Gemini tidak valid: {e}"))?;
    Ok(rank_gemini_models(&val))
}

async fn fetch_ollama_models(
    client: &reqwest::Client,
    base_url: &str,
) -> Result<Vec<String>, String> {
    let root = normalize_ollama_root(base_url);
    let tags_url = format!("{root}/api/tags");
    let hw = cached_or_detect_hardware_profile();

    if let Ok(resp) = client.get(&tags_url).send().await {
        if resp.status().is_success() {
            if let Ok(text) = resp.text().await {
                if let Ok(val) = serde_json::from_str::<Value>(&text) {
                    return Ok(rank_ollama_models_for_hardware(&val, Some(&hw)));
                }
            }
        }
    }

    let base = base_url.trim_end_matches('/');
    let v1_url = if base.ends_with("/v1") {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    };
    let resp = client.get(&v1_url).send().await.map_err(|e| {
        format!("Gagal terhubung ke Ollama di {base}: {e}. Pastikan `ollama serve` sedang berjalan.")
    })?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("Gagal membaca model Ollama: {e}"))?;
    if !status.is_success() {
        return Err(map_llm_http_error(AiProvider::Ollama, status.as_u16(), &text));
    }
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| format!("JSON model Ollama tidak valid: {e}"))?;
    Ok(rank_ollama_models_for_hardware(&val, Some(&hw)))
}

async fn fetch_openrouter_models(
    client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
) -> Result<Vec<String>, String> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let mut req = client.get(&url);
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Gagal mengambil daftar model OpenRouter: {e}"))?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("Gagal membaca model OpenRouter: {e}"))?;
    if !status.is_success() {
        return Err(map_llm_http_error(
            AiProvider::OpenRouter,
            status.as_u16(),
            &text,
        ));
    }
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| format!("JSON model OpenRouter tidak valid: {e}"))?;
    Ok(rank_openrouter_models(&val))
}

async fn fetch_openai_family_models(
    client: &reqwest::Client,
    provider: AiProvider,
    base_url: &str,
    api_key: &str,
) -> Result<Vec<String>, String> {
    let base = base_url
        .trim_end_matches('/')
        .trim_end_matches("/chat/completions")
        .trim_end_matches('/');
    let url = format!("{base}/models");
    let mut req = client.get(&url);
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Gagal mengambil daftar model {}: {e}", provider.label()))?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("Gagal membaca daftar model {}: {e}", provider.label()))?;
    if !status.is_success() {
        return Err(map_llm_http_error(provider, status.as_u16(), &text));
    }
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| format!("JSON daftar model {} tidak valid: {e}", provider.label()))?;
    Ok(rank_openai_family_models(provider, &val))
}

/// Ranks live Gemini `/v1beta/models` entries prioritizing newest, cheapest/fastest stable Flash models.
pub fn rank_gemini_models(val: &Value) -> Vec<String> {
    let Some(arr) = val.get("models").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut scored: Vec<(i32, String)> = Vec::new();
    let mut seen = HashSet::new();

    for m in arr {
        let supports_gen = m
            .get("supportedGenerationMethods")
            .and_then(|v| v.as_array())
            .is_some_and(|methods| {
                methods
                    .iter()
                    .any(|item| item.as_str() == Some("generateContent"))
            });
        if !supports_gen {
            continue;
        }
        let Some(raw_name) = m.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let id = raw_name.strip_prefix("models/").unwrap_or(raw_name).trim();
        if id.is_empty() {
            continue;
        }
        let low = id.to_ascii_lowercase();
        if [
            "embedding",
            "aqa",
            "imagen",
            "veo",
            "tts",
            "audio",
            "image",
            "live",
            "robotics",
            "computer-use",
            "deep-research",
            "nano-banana",
            "vision",
        ]
        .iter()
        .any(|bad| low.contains(bad))
        {
            continue;
        }
        if !seen.insert(low.clone()) {
            continue;
        }

        let (major, minor) = parse_gemini_version(&low);
        let tier = if low.contains("flash-lite") {
            320
        } else if low.contains("flash") {
            300
        } else if low.contains("pro") {
            120
        } else if low.starts_with("gemini-") {
            60
        } else if low.starts_with("gemma-") {
            10
        } else {
            0
        };

        let mut stability = 0_i32;
        if low.contains("exp") {
            stability -= 35;
        }
        if low.contains("preview") {
            stability -= 15;
        }
        if has_dated_snapshot_suffix(&low) {
            stability -= 12;
        }
        if low.ends_with("-latest") {
            stability += 5;
        }
        let ctx_bonus = if m
            .get("inputTokenLimit")
            .and_then(|v| v.as_u64())
            .is_some_and(|tok| tok >= 500_000)
        {
            10
        } else {
            0
        };

        let score = major * 100 + minor * 10 + tier + stability + ctx_bonus;
        scored.push((score, id.to_string()));
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, id)| id).collect()
}

fn parse_gemini_version(low_id: &str) -> (i32, i32) {
    let Some(rest) = low_id.strip_prefix("gemini-") else {
        return (0, 0);
    };
    let ver_tok = rest.split('-').next().unwrap_or("");
    let mut parts = ver_tok.split('.');
    let major = parts
        .next()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0);
    let minor = parts
        .next()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0);
    (major, minor)
}

fn has_dated_snapshot_suffix(low_id: &str) -> bool {
    let segs: Vec<&str> = low_id.split('-').collect();
    for seg in &segs {
        if seg.len() >= 3 && seg.chars().all(|c| c.is_ascii_digit()) {
            return true;
        }
    }
    for win in segs.windows(2) {
        if win[0].len() == 2
            && win[1].len() == 2
            && win[0].chars().all(|c| c.is_ascii_digit())
            && win[1].chars().all(|c| c.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

/// Ranks local Ollama models from `/api/tags` or `/v1/models`, excluding embeddings.
#[cfg(test)]
pub fn rank_ollama_models(val: &Value) -> Vec<String> {
    rank_ollama_models_for_hardware(val, None)
}

/// Ranks local Ollama models considering detected RAM/VRAM hardware tier when available.
pub fn rank_ollama_models_for_hardware(
    val: &Value,
    hw: Option<&HardwareProfile>,
) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let mut seen = HashSet::new();

    if let Some(arr) = val.get("models").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(n) = item.get("name").and_then(|v| v.as_str()) {
                let low = n.to_ascii_lowercase();
                if !is_embedding_model(&low) && seen.insert(low) {
                    names.push(n.to_string());
                }
            }
        }
    } else if let Some(arr) = val.get("data").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                let low = id.to_ascii_lowercase();
                if !is_embedding_model(&low) && seen.insert(low) {
                    names.push(id.to_string());
                }
            }
        }
    }

    names.sort_by(|a, b| {
        ollama_score(b, hw)
            .cmp(&ollama_score(a, hw))
            .then_with(|| a.cmp(b))
    });
    names
}

fn ollama_param_billions(low: &str) -> Option<f32> {
    for part in low.split([':', '-', '_']) {
        if let Some(num) = part.strip_suffix('b') {
            if let Ok(b) = num.parse::<f32>() {
                if (0.5..=200.0).contains(&b) {
                    return Some(b);
                }
            }
        }
    }
    None
}

fn ollama_score(name: &str, hw: Option<&HardwareProfile>) -> i32 {
    let low = name.to_ascii_lowercase();
    let family = if low.contains("qwen") {
        50
    } else if low.contains("llama") {
        40
    } else if low.contains("gemma") {
        38
    } else if low.contains("deepseek") {
        30
    } else if low.contains("mistral") || low.contains("phi") {
        20
    } else {
        5
    };

    let Some(hw) = hw else {
        return family;
    };

    let exact_primary = if low.starts_with(hw.primary_model_id()) {
        120
    } else {
        0
    };
    let size_fit = match ollama_param_billions(&low) {
        Some(b) => match hw.tier {
            LocalAiTier::Ultra24Plus => {
                if b >= 24.0 && b <= 36.0 {
                    95
                } else if b >= 12.0 {
                    70
                } else if b >= 7.0 {
                    45
                } else {
                    15
                }
            }
            LocalAiTier::HighEnd16 | LocalAiTier::UpperMid12 => {
                if (12.0..=16.0).contains(&b) {
                    95
                } else if (7.0..=11.0).contains(&b) {
                    70
                } else if b > 20.0 {
                    -60
                } else {
                    25
                }
            }
            LocalAiTier::UpperMid10To11 => {
                if (9.0..=13.0).contains(&b) {
                    95
                } else if (6.5..=8.5).contains(&b) {
                    80
                } else if b > 14.0 {
                    -70
                } else {
                    30
                }
            }
            LocalAiTier::MidRange8 | LocalAiTier::EntryGpu6 => {
                if (6.5..=8.5).contains(&b) {
                    95
                } else if (3.0..=5.0).contains(&b) {
                    75
                } else if b > 10.0 {
                    -80
                } else {
                    30
                }
            }
            LocalAiTier::LowGpuOrRam16 => {
                if (2.5..=4.5).contains(&b) {
                    95
                } else if b <= 2.0 {
                    70
                } else if b <= 8.5 {
                    40
                } else {
                    -100
                }
            }
            LocalAiTier::LowRamCpu => {
                if b <= 2.0 {
                    95
                } else if b <= 4.0 {
                    70
                } else {
                    -120
                }
            }
        },
        None => 0,
    };

    family + exact_primary + size_fit
}

/// Ranks OpenRouter `/api/v1/models` prioritizing free and ultra-cheap capable chat models.
pub fn rank_openrouter_models(val: &Value) -> Vec<String> {
    let Some(arr) = val.get("data").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut scored: Vec<(i32, String)> = Vec::new();
    let mut seen = HashSet::new();

    for m in arr {
        let Some(id) = m.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        let low = id.to_ascii_lowercase();
        if is_non_chat_model(&low) || !seen.insert(low.clone()) {
            continue;
        }

        let prompt_price = m
            .pointer("/pricing/prompt")
            .and_then(|v| {
                v.as_f64()
                    .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()))
            })
            .unwrap_or(1.0);

        let cost_score = if low.ends_with(":free") || prompt_price == 0.0 {
            160
        } else if prompt_price > 0.0 && prompt_price <= 0.000_000_6 {
            130
        } else if prompt_price > 0.0 && prompt_price <= 0.000_002 {
            70
        } else {
            0
        };

        let family_score = if low.contains("gemini") && low.contains("flash") {
            140
        } else if low.contains("deepseek") && low.contains("chat") {
            125
        } else if low.contains("llama-3.3-70b") {
            115
        } else if low.contains("gpt-4.1-mini") || low.contains("gpt-4o-mini") {
            110
        } else if low.contains("qwen") {
            95
        } else if low.contains("llama") || low.contains("gemma") {
            75
        } else {
            20
        };

        if cost_score + family_score >= 95 {
            scored.push((cost_score + family_score, id.to_string()));
        }
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().take(12).map(|(_, id)| id).collect()
}

/// Ranks OpenAI / Groq / DeepSeek / Custom `/v1/models` lists by capability & cost efficiency.
pub fn rank_openai_family_models(provider: AiProvider, val: &Value) -> Vec<String> {
    let Some(arr) = val.get("data").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut scored: Vec<(i32, String)> = Vec::new();
    let mut seen = HashSet::new();

    for (idx, m) in arr.iter().enumerate() {
        let Some(id) = m.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        let low = id.to_ascii_lowercase();
        if is_non_chat_model(&low) || !seen.insert(low.clone()) {
            continue;
        }
        let score = match provider {
            AiProvider::Groq => {
                if low.contains("llama-3.3-70b") {
                    150
                } else if low.contains("llama-4") {
                    140
                } else if low.contains("qwen") {
                    130
                } else if low.contains("llama-3.1-8b") {
                    115
                } else if low.contains("gemma") {
                    100
                } else {
                    50
                }
            }
            AiProvider::OpenAi => {
                if low.contains("gpt-5-nano") {
                    165
                } else if low.contains("gpt-5-mini") {
                    160
                } else if low.contains("gpt-4.1-mini") {
                    150
                } else if low.contains("gpt-4.1-nano") {
                    145
                } else if low.contains("gpt-4o-mini") {
                    140
                } else if low.starts_with("gpt-4") || low.starts_with("gpt-5") {
                    80
                } else if low.starts_with("o1") || low.starts_with("o3") || low.starts_with("o4") {
                    60
                } else {
                    10
                }
            }
            AiProvider::DeepSeek => {
                if low == "deepseek-chat" {
                    150
                } else if low.contains("chat") {
                    130
                } else if low.contains("reasoner") {
                    90
                } else {
                    50
                }
            }
            _ => 1_000_i32 - (idx as i32),
        };
        scored.push((score, id.to_string()));
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().take(12).map(|(_, id)| id).collect()
}

fn is_embedding_model(low: &str) -> bool {
    ["embed", "bge", "nomic-embed", "mxbai"]
        .iter()
        .any(|k| low.contains(k))
}

fn is_non_chat_model(low: &str) -> bool {
    [
        "whisper",
        "tts",
        "audio",
        "realtime",
        "transcribe",
        "embedding",
        "embed",
        "dall-e",
        "sora",
        "moderation",
        "guard",
        "safeguard",
        "playai",
        "babbage",
        "davinci",
        "search",
        "image",
        "veo",
        "imagen",
    ]
    .iter()
    .any(|bad| low.contains(bad))
}

/// Extracts a suggested replacement model ID (e.g. `gemini-3.5-flash-lite`) from Gemini deprecation/404 errors.
pub fn extract_recommended_gemini_model_from_error(
    raw_body: &str,
    failed_model: &str,
) -> Option<String> {
    let mut pos = 0_usize;
    let marker = "models/";
    while let Some(rel) = raw_body[pos..].find(marker) {
        let start = pos + rel + marker.len();
        let rest = &raw_body[start..];
        let token: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
            .collect();
        let cleaned = token.trim_end_matches(['.', ',', ')', '\'', '"']);
        if !cleaned.is_empty() {
            let low = cleaned.to_ascii_lowercase();
            if low.starts_with("gemini-") && !low.eq_ignore_ascii_case(failed_model.trim()) {
                return Some(low);
            }
        }
        pos = start;
    }
    None
}

fn is_model_not_found_or_deprecated(status: u16, raw_body: &str) -> bool {
    if status == 404 {
        return true;
    }
    if status == 400 {
        let low = raw_body.to_ascii_lowercase();
        return low.contains("no longer available")
            || low.contains("not found")
            || low.contains("is not supported")
            || low.contains("deprecated");
    }
    false
}

enum LlmAttemptResult {
    Ok(String),
    ModelUnavailable { status: u16, raw_body: String },
    Fatal(String),
}

/// Resolves best available model automatically (or self-heals deprecated explicit models on 404)
/// and returns `(reply_text, resolved_model, auto_healed_from_deprecated)`.
pub async fn call_llm_completion_resolved(
    ai: &AiSettings,
    system_prompt: &str,
    user_prompt: &str,
    expect_json: bool,
    cancel_rx: Option<&mut oneshot::Receiver<()>>,
) -> Result<(String, String, bool), String> {
    let base_url = validate_ai_settings(ai)?;
    let client = ai_http_client()?;
    let provider = ai.provider;
    let api_key = ai.api_key(provider).trim().to_string();
    let explicit_raw = ai.model(provider).trim().to_string();
    let explicit_mode = !is_auto_model(&explicit_raw);

    if provider == AiProvider::Ollama && is_local_ollama_url(&base_url) {
        ensure_ollama_running(&base_url).await?;
    }

    let fut = async move {
        let mut queue: VecDeque<String> = VecDeque::new();
        let mut queued_lower: HashSet<String> = HashSet::new();

        let push_unique = |q: &mut VecDeque<String>, seen: &mut HashSet<String>, id: &str| {
            let clean = id.trim();
            if !clean.is_empty() && seen.insert(clean.to_ascii_lowercase()) {
                q.push_back(clean.to_string());
            }
        };

        if explicit_mode {
            push_unique(&mut queue, &mut queued_lower, &explicit_raw);
        } else if provider == AiProvider::Ollama {
            let discovered = discover_provider_models(ai, false).await?;
            for m in discovered.into_iter().take(4) {
                push_unique(&mut queue, &mut queued_lower, &m);
            }
            if queue.is_empty() {
                return Err(
                    "Belum ada model AI lokal terpasang di Ollama. Klik \"Pasang Ollama & Unduh Model\" di Pengaturan -> AI Viral Finder."
                        .to_string(),
                );
            }
        } else {
            if let Ok(discovered) = discover_provider_models(ai, false).await {
                for m in discovered.into_iter().take(4) {
                    push_unique(&mut queue, &mut queued_lower, &m);
                }
            }
            for &fb in provider.fallback_models() {
                push_unique(&mut queue, &mut queued_lower, fb);
            }
        }

        if queue.is_empty() {
            return Err(format!(
                "Tidak ada model yang tersedia untuk {}. Isi nama model atau aktifkan server model terlebih dahulu.",
                provider.label()
            ));
        }

        let mut tried: HashSet<String> = HashSet::new();
        let mut attempts = 0_usize;
        let mut healed = false;
        let mut last_unavailable: Option<(u16, String)> = None;

        while let Some(candidate) = queue.pop_front() {
            let low_cand = candidate.to_ascii_lowercase();
            if !tried.insert(low_cand) {
                continue;
            }
            if attempts >= 4 {
                break;
            }
            attempts += 1;

            let attempt = match provider {
                AiProvider::Gemini => {
                    call_gemini_api(
                        client,
                        &base_url,
                        &api_key,
                        &candidate,
                        system_prompt,
                        user_prompt,
                        expect_json,
                    )
                    .await
                }
                AiProvider::Ollama => {
                    call_ollama_native_chat(
                        &base_url,
                        &candidate,
                        system_prompt,
                        user_prompt,
                        expect_json,
                    )
                    .await
                }
                _ => {
                    let endpoint = openai_compatible_endpoint(provider, &base_url);
                    call_openai_compatible_api(
                        client,
                        provider,
                        &endpoint,
                        &api_key,
                        &candidate,
                        system_prompt,
                        user_prompt,
                        expect_json,
                    )
                    .await
                }
            };

            match attempt {
                LlmAttemptResult::Ok(reply) => {
                    return Ok((reply, candidate, healed && explicit_mode));
                }
                LlmAttemptResult::Fatal(err) => {
                    return Err(err);
                }
                LlmAttemptResult::ModelUnavailable { status, raw_body } => {
                    last_unavailable = Some((status, raw_body.clone()));
                    healed = true;

                    if provider == AiProvider::Gemini {
                        if let Some(hint) =
                            extract_recommended_gemini_model_from_error(&raw_body, &candidate)
                        {
                            let hint_low = hint.to_ascii_lowercase();
                            if !tried.contains(&hint_low) && queued_lower.insert(hint_low) {
                                queue.push_front(hint);
                            }
                        }
                    }

                    if explicit_mode && attempts == 1 {
                        if let Ok(discovered) = discover_provider_models(ai, false).await {
                            for m in discovered.into_iter().take(4) {
                                push_unique(&mut queue, &mut queued_lower, &m);
                            }
                        }
                        for &fb in provider.fallback_models() {
                            push_unique(&mut queue, &mut queued_lower, fb);
                        }
                    }
                }
            }
        }

        if let Some((status, raw_body)) = last_unavailable {
            Err(map_llm_http_error(provider, status, &raw_body))
        } else {
            Err(format!(
                "Tidak ditemukan model aktif untuk {}.",
                provider.label()
            ))
        }
    };

    if let Some(rx) = cancel_rx {
        tokio::select! {
            _ = rx => Err("Analisis AI dibatalkan.".to_string()),
            res = fut => res,
        }
    } else {
        fut.await
    }
}

async fn call_gemini_api(
    client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    expect_json: bool,
) -> LlmAttemptResult {
    let url = format!(
        "{}/v1beta/models/{model}:generateContent",
        base_url.trim_end_matches('/')
    );
    let gen_cfg = if expect_json {
        json!({
            "temperature": 0.4,
            "responseMimeType": "application/json"
        })
    } else {
        json!({
            "temperature": 0.2,
            "maxOutputTokens": 24
        })
    };
    let body = json!({
        "systemInstruction": {
            "parts": [{ "text": system_prompt }]
        },
        "contents": [{
            "role": "user",
            "parts": [{ "text": user_prompt }]
        }],
        "generationConfig": gen_cfg
    });

    let resp = match client
        .post(&url)
        .header("x-goog-api-key", api_key)
        .json(&body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return LlmAttemptResult::Fatal(format!("Gagal menghubungi Gemini API: {e}")),
    };

    let status = resp.status();
    let text = match resp.text().await {
        Ok(t) => t,
        Err(e) => {
            return LlmAttemptResult::Fatal(format!("Gagal membaca respons Gemini API: {e}"))
        }
    };

    if !status.is_success() {
        let code = status.as_u16();
        if is_model_not_found_or_deprecated(code, &text) {
            return LlmAttemptResult::ModelUnavailable {
                status: code,
                raw_body: text,
            };
        }
        return LlmAttemptResult::Fatal(map_llm_http_error(AiProvider::Gemini, code, &text));
    }

    let val: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            return LlmAttemptResult::Fatal(format!("Respons JSON Gemini tidak valid: {e}"))
        }
    };
    let content = val
        .pointer("/candidates/0/content/parts")
        .and_then(|v| v.as_array())
        .map(|parts| {
            parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default();

    if content.trim().is_empty() {
        return LlmAttemptResult::Fatal(
            "Gemini mengembalikan respons kosong (mungkin terkena filter keamanan).".to_string(),
        );
    }
    LlmAttemptResult::Ok(content)
}

async fn call_ollama_native_chat(
    base_url: &str,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    expect_json: bool,
) -> LlmAttemptResult {
    let client = match ollama_inference_http_client() {
        Ok(c) => c,
        Err(e) => return LlmAttemptResult::Fatal(e),
    };
    let root = normalize_ollama_root(base_url);
    let url = format!("{root}/api/chat");
    let hw = cached_or_detect_hardware_profile();
    let num_ctx = if expect_json {
        hw.recommended_num_ctx()
    } else {
        2048
    };
    let mut options = json!({
        "temperature": if expect_json { 0.35 } else { 0.1 },
        "num_ctx": num_ctx
    });
    if !expect_json {
        options["num_predict"] = json!(24);
    }
    let mut body = json!({
        "model": model,
        "stream": false,
        "keep_alive": if expect_json { "2m" } else { "30s" },
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ],
        "options": options
    });
    if expect_json {
        body["format"] = json!("json");
    }

    let resp = match client.post(&url).json(&body).send().await {
        Ok(r) => r,
        Err(e) => {
            return LlmAttemptResult::Fatal(format!(
                "Gagal terhubung ke Ollama di {root}: {e}."
            ))
        }
    };

    let status = resp.status();
    let text = match resp.text().await {
        Ok(t) => t,
        Err(e) => return LlmAttemptResult::Fatal(format!("Gagal membaca respons Ollama: {e}")),
    };

    if !status.is_success() {
        let code = status.as_u16();
        if is_model_not_found_or_deprecated(code, &text) {
            return LlmAttemptResult::ModelUnavailable {
                status: code,
                raw_body: text,
            };
        }
        return LlmAttemptResult::Fatal(map_llm_http_error(AiProvider::Ollama, code, &text));
    }

    let val: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            return LlmAttemptResult::Fatal(format!("Respons JSON Ollama tidak valid: {e}"))
        }
    };
    let content = val
        .pointer("/message/content")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();

    if content.trim().is_empty() {
        return LlmAttemptResult::Fatal(
            "Ollama mengembalikan respons teks kosong.".to_string(),
        );
    }
    LlmAttemptResult::Ok(content)
}

#[allow(clippy::too_many_arguments)]
async fn call_openai_compatible_api(
    client: &reqwest::Client,
    provider: AiProvider,
    endpoint: &str,
    api_key: &str,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    expect_json: bool,
) -> LlmAttemptResult {
    let use_json_format = expect_json
        && matches!(
            provider,
            AiProvider::OpenAi | AiProvider::Groq | AiProvider::DeepSeek | AiProvider::OpenRouter
        );

    let first = send_openai_chat_request(
        client,
        provider,
        endpoint,
        api_key,
        model,
        system_prompt,
        user_prompt,
        use_json_format,
        !expect_json,
    )
    .await;

    match first {
        Ok(text) => LlmAttemptResult::Ok(text),
        Err((status_code, raw_err)) => {
            if use_json_format && status_code == 400 && raw_err.to_ascii_lowercase().contains("response_format") {
                return match send_openai_chat_request(
                    client,
                    provider,
                    endpoint,
                    api_key,
                    model,
                    system_prompt,
                    user_prompt,
                    false,
                    !expect_json,
                )
                .await
                {
                    Ok(t) => LlmAttemptResult::Ok(t),
                    Err((sc, msg)) => {
                        if is_model_not_found_or_deprecated(sc, &msg) {
                            LlmAttemptResult::ModelUnavailable {
                                status: sc,
                                raw_body: msg,
                            }
                        } else if sc == 0 {
                            LlmAttemptResult::Fatal(msg)
                        } else {
                            LlmAttemptResult::Fatal(map_llm_http_error(provider, sc, &msg))
                        }
                    }
                };
            }
            if is_model_not_found_or_deprecated(status_code, &raw_err) {
                LlmAttemptResult::ModelUnavailable {
                    status: status_code,
                    raw_body: raw_err,
                }
            } else if status_code == 0 {
                LlmAttemptResult::Fatal(raw_err)
            } else {
                LlmAttemptResult::Fatal(map_llm_http_error(provider, status_code, &raw_err))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn send_openai_chat_request(
    client: &reqwest::Client,
    provider: AiProvider,
    endpoint: &str,
    api_key: &str,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    with_json_format: bool,
    tiny_max_tokens: bool,
) -> Result<String, (u16, String)> {
    let mut payload = json!({
        "model": model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ],
        "temperature": if tiny_max_tokens { 0.1 } else { 0.4 }
    });

    if with_json_format {
        payload["response_format"] = json!({ "type": "json_object" });
    }
    if tiny_max_tokens {
        payload["max_tokens"] = json!(24);
    }

    let mut req = client.post(endpoint).json(&payload);
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }
    if provider == AiProvider::OpenRouter {
        req = req
            .header("HTTP-Referer", "https://github.com/clipper-app")
            .header("X-Title", "Clipper");
    }

    let resp = req.send().await.map_err(|e| {
        let hint = if provider.uses_custom_base_url() {
            format!(
                "Gagal terhubung ke {} di {endpoint}: {e}. Pastikan server lokal (mis. Ollama / LM Studio) sudah aktif.",
                provider.label()
            )
        } else {
            format!("Gagal menghubungi {}: {e}", provider.label())
        };
        (0, hint)
    })?;

    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| (0, format!("Gagal membaca respons {}: {e}", provider.label())))?;

    if !status.is_success() {
        return Err((status.as_u16(), text));
    }

    let val: Value = serde_json::from_str(&text)
        .map_err(|e| (0, format!("Respons JSON {} tidak valid: {e}", provider.label())))?;

    let content = extract_openai_message_text(&val);
    if content.trim().is_empty() {
        return Err((
            0,
            format!("{} mengembalikan respons teks kosong.", provider.label()),
        ));
    }
    Ok(content)
}

fn extract_openai_message_text(val: &Value) -> String {
    if let Some(s) = val.pointer("/choices/0/message/content").and_then(|v| v.as_str()) {
        return s.to_string();
    }
    if let Some(arr) = val
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_array())
    {
        return arr
            .iter()
            .filter_map(|item| item.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("");
    }
    val.pointer("/choices/0/text")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string()
}

fn extract_api_error_snippet(raw_body: &str) -> String {
    if let Ok(val) = serde_json::from_str::<Value>(raw_body) {
        if let Some(msg) = val
            .pointer("/error/message")
            .or_else(|| val.get("message"))
            .or_else(|| val.get("error"))
            .and_then(|v| v.as_str())
        {
            return msg.chars().take(180).collect();
        }
    }
    raw_body.trim().chars().take(180).collect()
}

fn map_llm_http_error(provider: AiProvider, status: u16, raw_body: &str) -> String {
    let snippet = extract_api_error_snippet(raw_body);
    let label = provider.label();
    match status {
        401 | 403 => format!("{label}: API Key ditolak/tidak valid (HTTP {status}). {snippet}"),
        404 => format!("{label}: Model atau endpoint tidak ditemukan (HTTP 404). Cek nama model. {snippet}"),
        429 => format!("{label}: Batas kuota / rate limit tercapai (HTTP 429). Coba lagi sebentar atau ganti model. {snippet}"),
        400 => format!("{label}: Permintaan ditolak (HTTP 400). {snippet}"),
        _ => format!("{label}: Error server HTTP {status}. {snippet}"),
    }
}

/// Quick connection & model discovery verification invoked from Pengaturan -> AI Viral Finder.
pub async fn test_ai_connection(ai: &AiSettings) -> Result<AiConnectionTestResult, String> {
    let _ = validate_ai_settings(ai)?;
    let started = Instant::now();
    let discovered: Vec<String> = discover_provider_models(ai, true)
        .await
        .unwrap_or_default()
        .into_iter()
        .take(8)
        .collect();

    let (_reply, resolved_model, healed) = call_llm_completion_resolved(
        ai,
        "Balas sangat singkat.",
        "Balas hanya dengan kata OK.",
        false,
        None,
    )
    .await?;

    let ms = started.elapsed().as_millis();
    let message = if healed {
        format!(
            "Terhubung ke {} · model lama dialihkan ke {resolved_model} · {ms} ms",
            ai.provider.label()
        )
    } else if ai.is_auto_model_selected(ai.provider) {
        format!(
            "Terhubung ke {} (Auto -> {resolved_model}) · {ms} ms",
            ai.provider.label()
        )
    } else {
        format!(
            "Terhubung ke {} ({resolved_model}) · {ms} ms",
            ai.provider.label()
        )
    };

    Ok(AiConnectionTestResult {
        message,
        resolved_model,
        auto_healed_to_auto: healed,
        discovered_models: discovered,
    })
}

/// End-to-end Stage 1 + Stage 2 pipeline for UI background execution.
#[allow(clippy::too_many_arguments)]
pub async fn run_ai_viral_finder(
    video: VideoInfo,
    preferred_lang: SubtitleLang,
    tools: ToolsState,
    enable_ejs_remote: bool,
    cookies: BrowserCookieSource,
    ai: AiSettings,
    progress_tx: mpsc::UnboundedSender<String>,
    mut cancel_rx: oneshot::Receiver<()>,
) -> Result<AiViralResult, String> {
    let _ = progress_tx.send("Tahap 1/2: Mengambil transkrip subtitle...".to_string());
    let transcript = fetch_transcript_fast(
        &video,
        preferred_lang,
        &tools,
        enable_ejs_remote,
        cookies,
        ai.use_heatmap_boost,
        &progress_tx,
        &mut cancel_rx,
    )
    .await?;

    let _ = progress_tx.send(format!(
        "Tahap 2/2: Mencari model terbaik {} & menganalisis {} segmen...",
        ai.provider.label(),
        transcript.cues.len(),
    ));

    let (clips, resolved_model) = analyze_viral_moments(
        &video,
        &transcript,
        &ai,
        &progress_tx,
        &mut cancel_rx,
    )
    .await?;

    Ok(AiViralResult {
        provider_label: ai.provider.label().to_string(),
        model_name: resolved_model,
        transcript_source: transcript.source_label,
        transcript_cue_count: transcript.cues.len(),
        transcript_text: transcript.formatted_text,
        clips,
    })
}

/// Stage 2: Prompts LLM (with smart chunking on long streams) and deduplicates trending clip candidates.
pub async fn analyze_viral_moments(
    video: &VideoInfo,
    transcript: &TranscriptResult,
    ai: &AiSettings,
    progress_tx: &mpsc::UnboundedSender<String>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<(Vec<AiViralClip>, String), String> {
    let llm_lines = format_blocks_text(&transcript.blocks, ai.use_heatmap_boost);
    if llm_lines.trim().is_empty() {
        return Err("Transkrip kosong, tidak ada teks untuk dianalisis.".to_string());
    }

    let max_chars = match ai.provider {
        AiProvider::Gemini => 320_000,
        AiProvider::Ollama => {
            cached_or_detect_hardware_profile().recommended_transcript_max_chars()
        }
        _ => 26_000,
    };
    let chunks = split_transcript_into_chunks(&llm_lines, max_chars, 6);
    if chunks.is_empty() {
        return Err("Transkrip gagal dipotong untuk analisis AI.".to_string());
    }

    let heatmap_summary = build_heatmap_summary(video, ai);
    let system_prompt = build_viral_system_prompt(ai);
    let target_dur = ai.viral_target_secs.clamp(15, 180);
    let want_clips = ai.viral_max_clips.clamp(1, 12);
    let per_chunk_want = if chunks.len() == 1 {
        want_clips
    } else {
        (want_clips / chunks.len()).max(2).min(4)
    };

    let mut all_clips: Vec<AiViralClip> = Vec::new();
    let total_chunks = chunks.len();
    let mut last_err: Option<String> = None;
    let mut locked_model: Option<String> = None;

    for (idx, chunk) in chunks.into_iter().enumerate() {
        let model_tag = locked_model
            .as_deref()
            .map(|m| format!(" ({m})"))
            .unwrap_or_default();
        if total_chunks > 1 {
            let _ = progress_tx.send(format!(
                "Tahap 2/2: Menganalisis bagian {}/{} dengan {}{}...",
                idx + 1,
                total_chunks,
                ai.provider.label(),
                model_tag
            ));
        }

        let user_prompt = build_viral_user_prompt(
            video,
            &heatmap_summary,
            &chunk,
            per_chunk_want,
            target_dur,
            idx + 1,
            total_chunks,
        );

        let mut call_ai = ai.clone();
        if let Some(m) = &locked_model {
            *call_ai.model_mut(call_ai.provider) = m.clone();
        }

        let raw_res = call_llm_completion_resolved(
            &call_ai,
            &system_prompt,
            &user_prompt,
            true,
            Some(&mut *cancel_rx),
        )
        .await;

        match raw_res {
            Ok((raw_text, used_model, _)) => {
                if locked_model.is_none() {
                    locked_model = Some(used_model);
                }
                match parse_ai_viral_clips_response(&raw_text, video.duration.max(1.0)) {
                    Ok(mut parsed) => all_clips.append(&mut parsed),
                    Err(e) => last_err = Some(e),
                }
            }
            Err(e) => {
                if e.contains("dibatalkan") {
                    if ai.provider == AiProvider::Ollama {
                        let m = locked_model
                            .as_deref()
                            .unwrap_or_else(|| ai.model(AiProvider::Ollama));
                        unload_ollama_model(&ai.effective_base_url(AiProvider::Ollama), m).await;
                    }
                    return Err(e);
                }
                if total_chunks == 1 {
                    if ai.provider == AiProvider::Ollama {
                        let m = locked_model
                            .as_deref()
                            .unwrap_or_else(|| ai.model(AiProvider::Ollama));
                        unload_ollama_model(&ai.effective_base_url(AiProvider::Ollama), m).await;
                    }
                    return Err(e);
                }
                last_err = Some(e);
            }
        }
    }

    if ai.provider == AiProvider::Ollama {
        let model_to_unload = locked_model
            .as_deref()
            .unwrap_or_else(|| ai.model(AiProvider::Ollama));
        unload_ollama_model(&ai.effective_base_url(AiProvider::Ollama), model_to_unload).await;
    }

    if all_clips.is_empty() {
        return Err(last_err.unwrap_or_else(|| {
            "AI tidak mengembalikan rekomendasi klip dengan rentang waktu yang valid.".to_string()
        }));
    }

    let final_clips = deduplicate_and_rank_clips(all_clips, want_clips);
    if final_clips.is_empty() {
        return Err("Semua kandidat klip dari AI di luar durasi atau terlalu pendek (<5 dtk).".to_string());
    }
    let resolved_name = locked_model.unwrap_or_else(|| ai.effective_model(ai.provider));
    Ok((final_clips, resolved_name))
}

fn build_heatmap_summary(video: &VideoInfo, ai: &AiSettings) -> String {
    if !ai.use_heatmap_boost || video.heatmap.is_empty() {
        return String::new();
    }
    let recs = extract_viral_recommendations(
        &video.heatmap,
        video.duration.max(1.0),
        8,
        f64::from(ai.viral_target_secs.clamp(20, 180)),
    );
    if recs.is_empty() {
        return String::new();
    }
    let mut s = String::from("Zona Puncak Most Replayed YouTube:\n");
    for r in recs {
        let pct = (r.intensity * 100.0).round() as u32;
        let _ = writeln!(
            s,
            "- #{} sekitar {} ({}–{}, intensitas replay {pct}%)",
            r.rank,
            format_timestamp(r.peak_sec),
            format_timestamp(r.start_sec),
            format_timestamp(r.end_sec),
        );
    }
    s
}

fn build_viral_system_prompt(ai: &AiSettings) -> String {
    format!(
        "Kamu adalah editor klip video pendek (TikTok, Instagram Reels, YouTube Shorts) ahli dalam memilih momen berpotensi trending dari transkrip.\n\
Gaya fokus: {}.\n\n\
Aturan wajib:\n\
1. Pilih momen utuh dengan kalimat pembuka (hook) yang kuat hingga punchline/penutup yang tuntas, bukan terpotong di tengah kalimat.\n\
2. Timestamp `start_sec` dan `end_sec` HARUS dalam satuan detik (angka desimal/bulat) sesuai timestamp transkrip `[MM:SS]` atau `[HH:MM:SS]`.\n\
3. Durasi tiap klip sebaiknya mendekati target user (±20 detik), minimal 10 detik dan tidak melebihi 180 detik.\n\
4. Bila ada penanda `[★ Replay XX%]` atau Zona Most Replayed, jadikan sinyal tambahan bahwa penonton sering memutar ulang bagian tersebut.\n\
5. Output WAJIB berupa JSON object valid SAJA (tanpa teks tambahan di luar JSON) dengan skema:\n\
{{\n\
  \"clips\": [\n\
    {{\n\
      \"title\": \"Judul klip menarik Bahasa Indonesia\",\n\
      \"hook\": \"Kalimat hook 1 baris untuk pembuka\",\n\
      \"reason\": \"Alasan singkat kenapa momen ini berpotensi trending\",\n\
      \"category\": \"Lucu/Insight/Emosional/Gaming/Debat\",\n\
      \"viral_score\": 92,\n\
      \"start_sec\": 125.0,\n\
      \"end_sec\": 182.0\n\
    }}\n\
  ]\n\
}}",
        ai.viral_style.prompt_instruction()
    )
}

fn build_viral_user_prompt(
    video: &VideoInfo,
    heatmap_summary: &str,
    transcript_chunk: &str,
    want_clips: usize,
    target_dur: u32,
    part_idx: usize,
    total_parts: usize,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Judul Video: {}", video.title);
    if !video.uploader.trim().is_empty() {
        let _ = writeln!(out, "Channel: {}", video.uploader);
    }
    if video.duration > 1.0 {
        let _ = writeln!(
            out,
            "Durasi Total: {} ({:.0} detik)",
            format_timestamp(video.duration),
            video.duration
        );
    }
    if total_parts > 1 {
        let _ = writeln!(out, "Bagian Transkrip: {part_idx}/{total_parts}");
    }
    let _ = writeln!(
        out,
        "Permintaan: Temukan {want_clips} momen terbaik berdurasi sekitar {target_dur} detik."
    );
    if !heatmap_summary.is_empty() {
        let _ = writeln!(out, "\n{heatmap_summary}");
    }
    let _ = writeln!(out, "\nTranskrip:\n{transcript_chunk}");
    out
}

/// Parses resiliently formatted LLM JSON (`clips[]`, `moments[]`, fenced markdown, numeric or `"MM:SS"` timestamps).
pub fn parse_ai_viral_clips_response(
    raw: &str,
    video_duration: f64,
) -> Result<Vec<AiViralClip>, String> {
    let extracted = extract_json_payload(raw)
        .ok_or_else(|| "Respons AI tidak mengandung blok JSON yang dapat dibaca.".to_string())?;

    let val: Value = serde_json::from_str(&extracted)
        .map_err(|e| format!("Format JSON dari AI rusak: {e}"))?;

    let arr = val
        .get("clips")
        .or_else(|| val.get("moments"))
        .or_else(|| val.get("recommendations"))
        .and_then(|v| v.as_array())
        .or_else(|| val.as_array())
        .ok_or_else(|| "JSON AI tidak memiliki array `clips`.".to_string())?;

    let max_dur = if video_duration.is_finite() && video_duration > 5.0 {
        video_duration
    } else {
        f64::MAX
    };

    let mut out = Vec::new();
    for item in arr {
        let Some(start_raw) = parse_flexible_time(
            item.get("start_sec")
                .or_else(|| item.get("start"))
                .or_else(|| item.get("start_time")),
        ) else {
            continue;
        };
        let Some(end_raw) = parse_flexible_time(
            item.get("end_sec")
                .or_else(|| item.get("end"))
                .or_else(|| item.get("end_time")),
        ) else {
            continue;
        };

        let start_sec = start_raw.clamp(0.0, max_dur);
        let end_sec = end_raw.clamp(0.0, max_dur);
        if end_sec - start_sec < 5.0 {
            continue;
        }

        let title = item
            .get("title")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Momen Trending")
            .to_string();
        let hook = item
            .get("hook")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        let reason = item
            .get("reason")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Dipilih oleh AI berdasarkan kekuatan dialog & momentum.")
            .to_string();
        let category = item
            .get("category")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Highlight")
            .to_string();
        let viral_score = item
            .get("viral_score")
            .or_else(|| item.get("score"))
            .and_then(|v| v.as_f64())
            .map(|n| n.round().clamp(1.0, 100.0) as u8)
            .unwrap_or(80);

        out.push(AiViralClip {
            rank: 0,
            title,
            hook,
            reason,
            category,
            viral_score,
            start_sec,
            end_sec,
        });
    }

    Ok(out)
}

fn extract_json_payload(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    // Strip ```json ... ``` fences if present
    let without_fence = if let Some(after_start) = trimmed.strip_prefix("```") {
        let after_lang = after_start
            .split_once('\n')
            .map(|(_, rest)| rest)
            .unwrap_or(after_start);
        after_lang
            .rsplit_once("```")
            .map(|(body, _)| body)
            .unwrap_or(after_lang)
            .trim()
    } else {
        trimmed
    };

    if serde_json::from_str::<Value>(without_fence).is_ok() {
        return Some(without_fence.to_string());
    }

    let obj_start = without_fence.find('{');
    let obj_end = without_fence.rfind('}');
    if let (Some(s), Some(e)) = (obj_start, obj_end) {
        if e > s {
            let slice = &without_fence[s..=e];
            if serde_json::from_str::<Value>(slice).is_ok() {
                return Some(slice.to_string());
            }
        }
    }

    let arr_start = without_fence.find('[');
    let arr_end = without_fence.rfind(']');
    if let (Some(s), Some(e)) = (arr_start, arr_end) {
        if e > s {
            let slice = &without_fence[s..=e];
            if serde_json::from_str::<Value>(slice).is_ok() {
                return Some(slice.to_string());
            }
        }
    }

    None
}

fn parse_flexible_time(v: Option<&Value>) -> Option<f64> {
    let v = v?;
    if let Some(num) = v.as_f64() {
        return (num.is_finite() && num >= 0.0).then_some(num);
    }
    if let Some(s) = v.as_str() {
        return parse_timestamp(s);
    }
    None
}

fn deduplicate_and_rank_clips(mut clips: Vec<AiViralClip>, max_clips: usize) -> Vec<AiViralClip> {
    clips.sort_by(|a, b| {
        b.viral_score
            .cmp(&a.viral_score)
            .then_with(|| a.start_sec.total_cmp(&b.start_sec))
    });

    let mut chosen: Vec<AiViralClip> = Vec::new();
    for clip in clips {
        let clip_dur = (clip.end_sec - clip.start_sec).max(0.01);
        let overlaps_existing = chosen.iter().any(|existing| {
            let ex_dur = (existing.end_sec - existing.start_sec).max(0.01);
            let inter = (clip.end_sec.min(existing.end_sec) - clip.start_sec.max(existing.start_sec)).max(0.0);
            let min_dur = clip_dur.min(ex_dur);
            (inter / min_dur) > 0.55
        });
        if !overlaps_existing {
            chosen.push(clip);
            if chosen.len() >= max_clips {
                break;
            }
        }
    }

    for (idx, c) in chosen.iter_mut().enumerate() {
        c.rank = idx + 1;
    }
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_srt_to_cues_and_compact_with_heatmap() {
        let srt = "\
1
00:00:02,000 --> 00:00:05,000
Halo semuanya selamat datang.

2
00:00:05,200 --> 00:00:09,000
Hari ini kita bahas hal gila.

3
00:00:18,000 --> 00:00:24,000
Plot twistnya ternyata dia sendiri pelakunya!
";
        let cues = parse_srt_to_cues(srt);
        assert_eq!(cues.len(), 3);
        let heatmap = vec![HeatmapPoint {
            start_time: 16.0,
            end_time: 26.0,
            value: 0.91,
        }];
        let blocks = compact_cues_into_blocks(&cues, &heatmap, true);
        assert_eq!(blocks.len(), 2);
        assert!(blocks[0].peak_heatmap < 0.1);
        assert!((blocks[1].peak_heatmap - 0.91).abs() < 1e-6);

        let tagged = format_blocks_text(&blocks, true);
        assert!(tagged.contains("[00:02] Halo semuanya"));
        assert!(tagged.contains("[00:18] [★ Replay 91%] Plot twistnya"));
    }

    #[test]
    fn test_parse_ai_viral_clips_handles_fenced_json_and_timestamp_strings() {
        let raw = r#"
Berikut rekomendasi terbaik:
```json
{
  "clips": [
    {
      "title": "Plot Twist Gila",
      "hook": "Nggak nyangka ujungnya begini!",
      "reason": "Reaksi kaget + replay tinggi",
      "category": "Lucu",
      "viral_score": 95,
      "start_sec": "01:15",
      "end_sec": "02:05"
    },
    {
      "title": "Terlalu Pendek",
      "start_sec": 10,
      "end_sec": 12
    }
  ]
}
```
"#;
        let clips = parse_ai_viral_clips_response(raw, 600.0).expect("should parse fenced json");
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].title, "Plot Twist Gila");
        assert_eq!(clips[0].viral_score, 95);
        assert!((clips[0].start_sec - 75.0).abs() < 0.01);
        assert!((clips[0].end_sec - 125.0).abs() < 0.01);
    }

    #[test]
    fn test_parse_ai_viral_clips_deduplicates_and_clamps_bounds() {
        let raw = r#"{
            "moments": [
                {"title": "Klip A", "viral_score": 88, "start_sec": 100, "end_sec": 160},
                {"title": "Duplikat A", "viral_score": 82, "start_sec": 105, "end_sec": 158},
                {"title": "Klip B", "viral_score": 94, "start_sec": 200, "end_sec": 290}
            ]
        }"#;
        let parsed = parse_ai_viral_clips_response(raw, 250.0).expect("should parse");
        assert_eq!(parsed.len(), 3);
        assert!((parsed[2].end_sec - 250.0).abs() < 0.01);

        let ranked = deduplicate_and_rank_clips(parsed, 5);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].rank, 1);
        assert_eq!(ranked[0].title, "Klip B");
        assert_eq!(ranked[1].rank, 2);
        assert_eq!(ranked[1].title, "Klip A");
    }

    #[test]
    fn test_split_transcript_into_chunks_respects_budget() {
        let mut lines = String::new();
        for i in 0..80 {
            let marker = if i == 10 || i == 70 { " [★ Replay 90%]" } else { "" };
            let _ = writeln!(lines, "[{:02}:00]{marker} Kalimat dialog panjang ke-{i} untuk uji pemotongan chunk.", i);
        }
        let chunks = split_transcript_into_chunks(&lines, 2_200, 2);
        assert_eq!(chunks.len(), 2);
        assert!(chunks.iter().all(|c| c.len() <= 2_200));
    }

    #[test]
    fn test_openai_compatible_endpoint_urls() {
        assert_eq!(
            openai_compatible_endpoint(AiProvider::Ollama, "http://localhost:11434"),
            "http://localhost:11434/v1/chat/completions"
        );
        assert_eq!(
            openai_compatible_endpoint(AiProvider::Ollama, "http://localhost:11434/v1/"),
            "http://localhost:11434/v1/chat/completions"
        );
        assert_eq!(
            openai_compatible_endpoint(AiProvider::CustomOpenAi, "http://127.0.0.1:1234/v1"),
            "http://127.0.0.1:1234/v1/chat/completions"
        );
        assert_eq!(
            openai_compatible_endpoint(
                AiProvider::CustomOpenAi,
                "https://proxy.example.com/v1/chat/completions"
            ),
            "https://proxy.example.com/v1/chat/completions"
        );
        assert_eq!(
            openai_compatible_endpoint(AiProvider::Groq, AiProvider::Groq.default_base_url()),
            "https://api.groq.com/openai/v1/chat/completions"
        );
    }

    #[test]
    fn test_rank_gemini_models_prefers_newest_cheap_flash_lite_and_skips_non_chat() {
        let json = json!({
            "models": [
                {
                    "name": "models/text-embedding-004",
                    "supportedGenerationMethods": ["embedContent"]
                },
                {
                    "name": "models/gemini-2.5-flash-preview-tts",
                    "supportedGenerationMethods": ["generateContent"]
                },
                {
                    "name": "models/gemini-2.5-pro",
                    "supportedGenerationMethods": ["generateContent"],
                    "inputTokenLimit": 1000000
                },
                {
                    "name": "models/gemini-2.5-flash",
                    "supportedGenerationMethods": ["generateContent"],
                    "inputTokenLimit": 1000000
                },
                {
                    "name": "models/gemini-3.5-flash",
                    "supportedGenerationMethods": ["generateContent"],
                    "inputTokenLimit": 1000000
                },
                {
                    "name": "models/gemini-3.5-flash-lite",
                    "supportedGenerationMethods": ["generateContent"],
                    "inputTokenLimit": 1000000
                },
                {
                    "name": "models/gemini-3.5-flash-lite-preview-09-2026",
                    "supportedGenerationMethods": ["generateContent"],
                    "inputTokenLimit": 1000000
                }
            ]
        });
        let ranked = rank_gemini_models(&json);
        assert!(!ranked.iter().any(|m| m.contains("embedding") || m.contains("tts")));
        assert_eq!(ranked[0], "gemini-3.5-flash-lite");
        assert_eq!(ranked[1], "gemini-3.5-flash");
        assert_eq!(ranked[2], "gemini-3.5-flash-lite-preview-09-2026");
        assert!(ranked.iter().position(|m| m == "gemini-2.5-flash").unwrap() < ranked.iter().position(|m| m == "gemini-2.5-pro").unwrap());
    }

    #[test]
    fn test_extract_recommended_gemini_model_from_404_error() {
        let err = r#"{"error":{"code":404,"message":"This model models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite for the latest features and improvements."}}"#;
        let rec = extract_recommended_gemini_model_from_error(err, "gemini-2.5-flash");
        assert_eq!(rec.as_deref(), Some("gemini-3.5-flash-lite"));
    }

    #[test]
    fn test_rank_openai_groq_openrouter_and_ollama_models() {
        let or_json = json!({
            "data": [
                {"id": "anthropic/claude-opus-4", "pricing": {"prompt": "0.000015"}},
                {"id": "meta-llama/llama-3.3-70b-instruct:free", "pricing": {"prompt": "0"}},
                {"id": "google/gemini-2.5-flash-lite", "pricing": {"prompt": "0.0000001"}}
            ]
        });
        let or_ranked = rank_openrouter_models(&or_json);
        assert_eq!(or_ranked[0], "meta-llama/llama-3.3-70b-instruct:free");
        assert_eq!(or_ranked[1], "google/gemini-2.5-flash-lite");
        assert!(!or_ranked.contains(&"anthropic/claude-opus-4".to_string()));

        let oa_json = json!({
            "data": [
                {"id": "gpt-4o"},
                {"id": "whisper-1"},
                {"id": "gpt-4o-mini"},
                {"id": "gpt-4.1-mini"}
            ]
        });
        let oa_ranked = rank_openai_family_models(AiProvider::OpenAi, &oa_json);
        assert!(!oa_ranked.contains(&"whisper-1".to_string()));
        assert_eq!(oa_ranked[0], "gpt-4.1-mini");
        assert_eq!(oa_ranked[1], "gpt-4o-mini");

        let ol_json = json!({
            "models": [
                {"name": "nomic-embed-text:latest"},
                {"name": "llama3.1:8b"},
                {"name": "qwen2.5:7b"}
            ]
        });
        let ol_ranked = rank_ollama_models(&ol_json);
        assert!(!ol_ranked.iter().any(|m| m.contains("embed")));
        assert_eq!(ol_ranked[0], "qwen2.5:7b");

        let hw_ultra = HardwareProfile {
            total_ram_mb: 65536,
            available_ram_mb: 48000,
            gpu: Some(crate::local_ai::GpuInfo {
                name: "NVIDIA GeForce RTX 5090".to_string(),
                vram_mb: 32607,
                vendor: crate::local_ai::GpuVendor::Nvidia,
            }),
            free_disk_gb: Some(200),
            tier: LocalAiTier::Ultra24Plus,
        };
        let ol_ultra = json!({
            "models": [
                {"name": "qwen2.5:7b"},
                {"name": "qwen2.5:32b"},
                {"name": "qwen2.5:14b"}
            ]
        });
        let ranked_ultra = rank_ollama_models_for_hardware(&ol_ultra, Some(&hw_ultra));
        assert_eq!(ranked_ultra[0], "qwen2.5:32b");
    }
}
