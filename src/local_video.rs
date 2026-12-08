use crate::captions::{
    cleanup_whisper_temp_files, generate_capcut_ass, timed_words_to_srt,
    transcribe_clip_with_whisper, TimedWord,
};
use crate::config::{AspectRatioMode, QualityPreset, SubtitleMode, WebcamCorner};
use crate::gaming::{
    analyze_gaming_webcam, format_gaming_sendcmd_script, GAMING_AUTO_WEBCAM_VF,
    GAMING_CAM_CMD_FILENAME,
};
use crate::podcast::{
    analyze_podcast_speakers, format_sendcmd_script, CAM_CMD_FILENAME, PODCAST_AUTO_SPEAKER_VF,
};
use crate::time_utils::{
    format_filename_time, format_ytdlp_timestamp, parse_progress_line, parse_timestamp,
    sanitize_filename,
};
use crate::tools::{
    find_ffprobe_path, resolve_job_output_dir, GpuEncoder, ToolsState, CREATE_NO_WINDOW,
};
use crate::ytdlp::{
    kill_process_tree, read_cr_lf_stream, Chapter, ClipPart, DownloadEvent, DownloadMode,
    DownloadRequest, VideoInfo, VideoSource,
};
use image::imageops::FilterType;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot};

pub enum FfmpegRunError {
    Cancelled,
    Failed(String),
}

/// Returns `true` when `path` has a supported local video or audio extension.
pub fn is_supported_local_media(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "mp4" | "mkv" | "mov" | "webm" | "avi" | "m4v" | "mp3" | "m4a" | "wav" | "flv"
    )
}

/// Probes duration, resolution, chapters, and a preview frame from a local media file.
pub async fn probe_local_video(
    path: PathBuf,
    tools: &ToolsState,
) -> Result<(VideoInfo, Option<(Vec<u8>, [usize; 2])>), String> {
    if !path.is_file() {
        return Err(format!("File lokal tidak ditemukan: {}", path.display()));
    }
    if !is_supported_local_media(&path) {
        return Err(
            "Format file tidak didukung. Gunakan file mp4, mkv, mov, webm, avi, m4v, mp3, m4a, wav, atau flv."
                .to_string(),
        );
    }

    let Some(ffmpeg_path) = tools.ffmpeg.path.clone() else {
        return Err(
            "ffmpeg tidak ditemukan. Pasang FFmpeg di Pengaturan Alat untuk membuka video lokal."
                .to_string(),
        );
    };

    let mut duration = 0.0_f64;
    let mut heights: Vec<u32> = Vec::new();
    let mut chapters: Vec<Chapter> = Vec::new();

    if let Some(ffprobe_path) = find_ffprobe_path(Some(&ffmpeg_path)) {
        let mut cmd = Command::new(&ffprobe_path);
        cmd.args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-show_chapters",
        ])
        .arg(&path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        if let Ok(output) = cmd.output().await {
            if output.status.success() {
                if let Ok(json) = serde_json::from_slice::<Value>(&output.stdout) {
                    duration = json
                        .get("format")
                        .and_then(|f| f.get("duration"))
                        .and_then(|d| {
                            d.as_str()
                                .and_then(|s| s.parse::<f64>().ok())
                                .or_else(|| d.as_f64())
                        })
                        .unwrap_or(0.0);

                    if let Some(streams) = json.get("streams").and_then(|s| s.as_array()) {
                        for st in streams {
                            if st.get("codec_type").and_then(|c| c.as_str()) == Some("video") {
                                if let Some(h) = st.get("height").and_then(|v| v.as_u64()) {
                                    let h32 = h as u32;
                                    if h32 > 0 && !heights.contains(&h32) {
                                        heights.push(h32);
                                    }
                                }
                            }
                        }
                    }

                    if let Some(ch_arr) = json.get("chapters").and_then(|c| c.as_array()) {
                        for (idx, ch) in ch_arr.iter().enumerate() {
                            let start = parse_json_secs(ch.get("start_time")).unwrap_or(0.0);
                            let end = parse_json_secs(ch.get("end_time")).unwrap_or(duration);
                            let title = ch
                                .get("tags")
                                .and_then(|t| t.get("title"))
                                .and_then(|v| v.as_str())
                                .map(str::to_string)
                                .unwrap_or_else(|| format!("Chapter {}", idx + 1));
                            if end > start {
                                chapters.push(Chapter {
                                    title,
                                    start_time: start,
                                    end_time: end,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    if duration <= 0.0 {
        let mut cmd = Command::new(&ffmpeg_path);
        cmd.arg("-hide_banner")
            .arg("-i")
            .arg(&path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        if let Ok(output) = cmd.output().await {
            let stderr = String::from_utf8_lossy(&output.stderr);
            for line in stderr.lines() {
                if let Some(pos) = line.find("Duration:") {
                    let rest = &line[pos + 9..];
                    let tok = rest.split(',').next().unwrap_or("").trim();
                    if let Some(d) = parse_timestamp(tok) {
                        duration = d;
                        break;
                    }
                }
            }
        }
    }

    heights.sort_unstable();
    heights.reverse();

    let thumb_rgba = if !heights.is_empty() {
        let seek_sec = if duration > 2.0 {
            (duration * 0.15).min(3.0)
        } else {
            0.0
        };
        extract_local_thumbnail_rgba(&ffmpeg_path, &path, seek_sec).await
    } else {
        None
    };

    let title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Video Lokal")
        .to_string();

    let info = VideoInfo {
        source: VideoSource::LocalFile(path.clone()),
        url: path.display().to_string(),
        title,
        uploader: "File Lokal".to_string(),
        duration,
        thumbnail_url: None,
        chapters,
        available_heights: heights,
        storyboard: None,
        preview_stream: None,
        heatmap: Vec::new(),
        subtitle_tracks: Vec::new(),
    };

    Ok((info, thumb_rgba))
}

fn parse_json_secs(val: Option<&Value>) -> Option<f64> {
    let v = val?;
    v.as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| v.as_f64())
}

async fn extract_local_thumbnail_rgba(
    ffmpeg_path: &Path,
    video_path: &Path,
    seek_sec: f64,
) -> Option<(Vec<u8>, [usize; 2])> {
    let mut cmd = Command::new(ffmpeg_path);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        &format!("{seek_sec:.2}"),
        "-i",
    ])
    .arg(video_path)
    .args([
        "-frames:v",
        "1",
        "-vf",
        "scale=480:-1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = cmd.output().await.ok()?;
    if !output.status.success() || output.stdout.is_empty() {
        return None;
    }

    let bytes = output.stdout;
    tokio::task::spawn_blocking(move || -> Option<(Vec<u8>, [usize; 2])> {
        let img = image::load_from_memory(&bytes).ok()?;
        let resized = if img.width() > 480 {
            let new_h = ((img.height() as f32) * (480.0 / img.width() as f32)).round() as u32;
            img.resize(480, new_h.max(1), FilterType::Triangle)
        } else {
            img
        };
        let rgba = resized.to_rgba8();
        let size = [rgba.width() as usize, rgba.height() as usize];
        Some((rgba.into_raw(), size))
    })
    .await
    .ok()
    .flatten()
}

/// Runs an FFmpeg command while streaming progress (`eta_secs`, `percent`, `speed`) and supporting cancellation.
#[allow(clippy::too_many_arguments)]
pub async fn run_ffmpeg_cmd_with_progress(
    ffmpeg_path: &Path,
    args: &[String],
    work_dir: Option<&Path>,
    expected_dur: Option<f64>,
    idx: usize,
    total: usize,
    label: &str,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<(), FfmpegRunError> {
    let _ = event_tx.send(DownloadEvent::Log(format!(
        "> \"{}\" {}",
        ffmpeg_path.display(),
        args.join(" ")
    )));

    let mut cmd = Command::new(ffmpeg_path);
    cmd.args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = work_dir {
        cmd.current_dir(dir);
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| FfmpegRunError::Failed(format!("Gagal menjalankan ffmpeg: {e}")))?;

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
    let mut cancelled = false;

    loop {
        tokio::select! {
            _ = &mut *cancel_rx => {
                cancelled = true;
                kill_process_tree(&mut child).await;
                break;
            }
            maybe_line = line_rx.recv() => {
                match maybe_line {
                    Some(line) => {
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
        return Err(FfmpegRunError::Cancelled);
    }

    let status = child
        .wait()
        .await
        .map_err(|e| FfmpegRunError::Failed(format!("Proses ffmpeg terganggu: {e}")))?;

    if status.success() {
        Ok(())
    } else {
        let tail = last_lines
            .into_iter()
            .rev()
            .take(5)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ");
        Err(FfmpegRunError::Failed(if tail.is_empty() {
            "FFmpeg gagal memproses video.".to_string()
        } else {
            tail
        }))
    }
}

#[derive(Debug, Clone, Copy)]
pub enum SubtitleBurnSpec<'a> {
    Srt(&'a str),
    Ass(&'a str),
}

/// Computes the final output file path for a given stem and aspect ratio.
pub fn ratio_output_path(
    base_dir: &Path,
    stem: &str,
    ratio: AspectRatioMode,
    multi_ratio: bool,
    ext: &str,
) -> PathBuf {
    if multi_ratio {
        base_dir.join(format!("{stem} [{}].{ext}", ratio.file_tag()))
    } else {
        base_dir.join(format!("{stem}.{ext}"))
    }
}

/// Applies framing, dynamic camera filters, and/or burned-in SRT/ASS subtitles to `input_path`,
/// writing atomically to `output_path` (which may equal `input_path`) using GPU with automatic CPU fallback.
#[allow(clippy::too_many_arguments)]
pub async fn run_ffmpeg_render_ratio(
    ffmpeg_path: &Path,
    input_path: &Path,
    output_path: &Path,
    work_dir: &Path,
    vf_base: Option<&str>,
    sub_spec: Option<SubtitleBurnSpec<'_>>,
    expected_dur: Option<f64>,
    idx: usize,
    total: usize,
    label: &str,
    active_encoder: &mut GpuEncoder,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<PathBuf, FfmpegRunError> {
    let filter = compose_video_filter(vf_base, sub_spec);
    let Some(vf_str) = filter else {
        if input_path != output_path {
            std::fs::copy(input_path, output_path).map_err(|e| {
                FfmpegRunError::Failed(format!("Gagal menyalin file hasil rasio: {e}"))
            })?;
        }
        return Ok(output_path.to_path_buf());
    };

    let tmp_name = format!(
        "{}._clipper_tmp.mp4",
        output_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video")
    );
    let tmp_path = work_dir.join(tmp_name);

    let build_args = |enc: GpuEncoder| -> Vec<String> {
        let mut args = vec![
            "-y".to_string(),
            "-hide_banner".to_string(),
            "-loglevel".to_string(),
            "info".to_string(),
            "-i".to_string(),
            input_path.display().to_string(),
            "-vf".to_string(),
            vf_str.clone(),
        ];
        args.extend(enc.ffmpeg_video_args().iter().map(|s| (*s).to_string()));
        args.push(tmp_path.display().to_string());
        args
    };

    let chosen_enc = *active_encoder;
    let first_args = build_args(chosen_enc);
    let res = run_ffmpeg_cmd_with_progress(
        ffmpeg_path,
        &first_args,
        Some(work_dir),
        expected_dur,
        idx,
        total,
        label,
        event_tx,
        cancel_rx,
    )
    .await;

    let final_res = match res {
        Ok(()) => Ok(()),
        Err(FfmpegRunError::Cancelled) => {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(FfmpegRunError::Cancelled);
        }
        Err(FfmpegRunError::Failed(err)) if chosen_enc.is_gpu() => {
            let _ = std::fs::remove_file(&tmp_path);
            *active_encoder = GpuEncoder::Cpu;
            let _ = event_tx.send(DownloadEvent::Log(format!(
                "Encoder {} gagal saat post-process ({err}), otomatis beralih ke CPU (libx264)...",
                chosen_enc.display_label()
            )));
            let _ = event_tx.send(DownloadEvent::EncoderFallback {
                from: chosen_enc,
                to: GpuEncoder::Cpu,
            });
            let retry_args = build_args(GpuEncoder::Cpu);
            run_ffmpeg_cmd_with_progress(
                ffmpeg_path,
                &retry_args,
                Some(work_dir),
                expected_dur,
                idx,
                total,
                label,
                event_tx,
                cancel_rx,
            )
            .await
        }
        Err(e) => Err(e),
    };

    if let Err(e) = final_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }

    if output_path.exists() {
        std::fs::remove_file(output_path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            FfmpegRunError::Failed(format!("Gagal mengganti file hasil: {e}"))
        })?;
    }
    std::fs::rename(&tmp_path, output_path).map_err(|e| {
        FfmpegRunError::Failed(format!("Gagal memindahkan file hasil render: {e}"))
    })?;

    Ok(output_path.to_path_buf())
}

fn compose_video_filter(
    vf_base: Option<&str>,
    sub_spec: Option<SubtitleBurnSpec<'_>>,
) -> Option<String> {
    let base = vf_base.map(str::trim).filter(|s| !s.is_empty());
    let sub = sub_spec.and_then(|spec| match spec {
        SubtitleBurnSpec::Srt(name) => {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(format!(
                    "subtitles={trimmed}:force_style='FontName=Arial,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,MarginV=36'"
                ))
            }
        }
        SubtitleBurnSpec::Ass(name) => {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(format!("ass={trimmed}"))
            }
        }
    });

    match (base, sub) {
        (Some(b), Some(s)) => Some(format!("{b},{s}")),
        (Some(b), None) => Some(b.to_string()),
        (None, Some(s)) => Some(s),
        (None, None) => None,
    }
}

/// Builds direct FFmpeg CLI arguments for cutting/converting a local media file.
#[allow(clippy::too_many_arguments)]
pub fn build_local_ffmpeg_args(
    source_path: &Path,
    output_path: &Path,
    clip: Option<&ClipPart>,
    quality: QualityPreset,
    precise_cut: bool,
    aspect_ratio: AspectRatioMode,
    webcam_corner: WebcamCorner,
    encoder: GpuEncoder,
) -> Vec<String> {
    let mut args = vec![
        "-y".to_string(),
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "info".to_string(),
    ];

    if let Some(part) = clip {
        let start = part.start_sec.max(0.0);
        let dur = (part.end_sec - start).max(0.1);
        args.push("-ss".to_string());
        args.push(format_ytdlp_timestamp(start));
        args.push("-t".to_string());
        args.push(format_ytdlp_timestamp(dur));
    }

    args.push("-i".to_string());
    args.push(source_path.display().to_string());

    if quality == QualityPreset::AudioMp3 {
        args.extend(
            ["-vn", "-c:a", "libmp3lame", "-q:a", "0"]
                .iter()
                .map(|s| (*s).to_string()),
        );
    } else if precise_cut || aspect_ratio.is_vertical() {
        if let Some(vf) = aspect_ratio.ffmpeg_vf_with_webcam(webcam_corner) {
            args.push("-vf".to_string());
            args.push(vf.to_string());
        }
        args.extend(encoder.ffmpeg_video_args().iter().map(|s| (*s).to_string()));
    } else {
        args.extend(
            ["-c", "copy", "-avoid_negative_ts", "make_zero"]
                .iter()
                .map(|s| (*s).to_string()),
        );
    }

    args.push(output_path.display().to_string());
    args
}

/// Executes a full or multi-part cut job on a local video/audio file using FFmpeg,
/// supporting multi-ratio export, Gaming Webcam framing, Podcast Auto-Kamera, and Whisper AI CapCut captions.
pub async fn run_local_download_job(
    req: DownloadRequest,
    event_tx: mpsc::UnboundedSender<DownloadEvent>,
    mut cancel_rx: oneshot::Receiver<()>,
) {
    let VideoSource::LocalFile(source_path) = &req.source else {
        let _ = event_tx.send(DownloadEvent::Error(
            "Sumber bukan file lokal.".to_string(),
        ));
        return;
    };

    if !source_path.is_file() {
        let _ = event_tx.send(DownloadEvent::Error(format!(
            "File lokal tidak ditemukan: {}",
            source_path.display()
        )));
        return;
    }

    let Some(ffmpeg_path) = req.tools.ffmpeg.path.clone() else {
        let _ = event_tx.send(DownloadEvent::Error(
            "ffmpeg tidak ditemukan. Buka Pengaturan Alat untuk memasang FFmpeg.".to_string(),
        ));
        return;
    };

    let effective_output_dir =
        resolve_job_output_dir(&req.output_dir, &req.video_title, req.subfolder_per_video);
    if let Err(e) = std::fs::create_dir_all(&effective_output_dir) {
        let _ = event_tx.send(DownloadEvent::Error(format!(
            "Gagal membuat folder tujuan {}: {e}",
            effective_output_dir.display()
        )));
        return;
    }

    let is_audio = req.quality == QualityPreset::AudioMp3;
    let ext = if is_audio { "mp3" } else { "mp4" };
    let safe_title = sanitize_filename(&req.video_title);

    let items: Vec<(String, Option<ClipPart>, Option<f64>, String)> = match &req.mode {
        DownloadMode::Clips(parts) => parts
            .iter()
            .map(|p| {
                let dur = (p.end_sec - p.start_sec).max(0.1);
                let safe_label = sanitize_filename(&p.label);
                let s_tag = format_filename_time(p.start_sec);
                let e_tag = format_filename_time(p.end_sec);
                let stem = format!("{safe_title} - {safe_label} ({s_tag}_{e_tag})");
                (p.label.clone(), Some(p.clone()), Some(dur), stem)
            })
            .collect(),
        DownloadMode::FullVideo => {
            let dur = if req.total_duration > 0.0 {
                Some(req.total_duration)
            } else {
                None
            };
            let suffix = if is_audio {
                ""
            } else if req.aspect_ratios.len() == 1 && req.aspect_ratios[0].is_vertical() {
                " (9x16)"
            } else {
                " (Edited)"
            };
            let stem = format!("{safe_title}{suffix}");
            vec![("Full Video".to_string(), None, dur, stem)]
        }
    };

    if items.is_empty() {
        let _ = event_tx.send(DownloadEvent::Error(
            "Tidak ada bagian video yang dipilih untuk diproses.".to_string(),
        ));
        return;
    }

    let ratios = req.resolved_ratios();
    let multi_ratio = !is_audio && ratios.len() > 1;
    let total_steps = items.len() * ratios.len();
    let mut active_encoder = req.encoder;

    for (idx, (label, clip_opt, expected_dur, stem)) in items.iter().enumerate() {
        // Audio MP3 path: single output regardless of ratios
        if is_audio {
            let out_path = effective_output_dir.join(format!("{stem}.{ext}"));
            let _ = event_tx.send(DownloadEvent::StartedPart {
                index: idx,
                total: total_steps,
                label: label.clone(),
                encoder: GpuEncoder::Cpu,
            });
            let args = build_local_ffmpeg_args(
                source_path,
                &out_path,
                clip_opt.as_ref(),
                req.quality,
                req.precise_cut,
                AspectRatioMode::Original,
                req.webcam_corner,
                GpuEncoder::Cpu,
            );
            match run_ffmpeg_cmd_with_progress(
                &ffmpeg_path,
                &args,
                Some(&effective_output_dir),
                *expected_dur,
                idx,
                total_steps,
                label,
                &event_tx,
                &mut cancel_rx,
            )
            .await
            {
                Ok(()) => {
                    let _ = event_tx.send(DownloadEvent::PartFinished {
                        index: idx,
                        output_path: Some(out_path),
                    });
                }
                Err(FfmpegRunError::Cancelled) => {
                    let _ = std::fs::remove_file(&out_path);
                    let _ = event_tx.send(DownloadEvent::Log(
                        "Pemrosesan dibatalkan oleh pengguna.".to_string(),
                    ));
                    let _ = event_tx.send(DownloadEvent::Cancelled);
                    return;
                }
                Err(FfmpegRunError::Failed(msg)) => {
                    let _ = event_tx.send(DownloadEvent::Error(format!(
                        "Gagal memproses \"{label}\": {msg}"
                    )));
                    return;
                }
            }
            continue;
        }

        let primary_ratio = ratios[0];
        let fast_single_pass = !multi_ratio
            && req.subtitle_mode == SubtitleMode::Off
            && !primary_ratio.uses_dynamic_filter(req.webcam_corner);

        if fast_single_pass {
            let out_path = ratio_output_path(&effective_output_dir, stem, primary_ratio, false, "mp4");
            let uses_reencode = req.precise_cut || primary_ratio.is_vertical();
            let eff_enc = if uses_reencode {
                active_encoder
            } else {
                GpuEncoder::Cpu
            };

            let _ = event_tx.send(DownloadEvent::StartedPart {
                index: idx,
                total: total_steps,
                label: label.clone(),
                encoder: eff_enc,
            });

            let args = build_local_ffmpeg_args(
                source_path,
                &out_path,
                clip_opt.as_ref(),
                req.quality,
                req.precise_cut,
                primary_ratio,
                req.webcam_corner,
                eff_enc,
            );
            let mut outcome = run_ffmpeg_cmd_with_progress(
                &ffmpeg_path,
                &args,
                Some(&effective_output_dir),
                *expected_dur,
                idx,
                total_steps,
                label,
                &event_tx,
                &mut cancel_rx,
            )
            .await;

            if let Err(FfmpegRunError::Failed(ref err_msg)) = outcome {
                if uses_reencode && eff_enc.is_gpu() {
                    active_encoder = GpuEncoder::Cpu;
                    let _ = event_tx.send(DownloadEvent::Log(format!(
                        "Encoder {} gagal memproses \"{label}\" ({err_msg}), otomatis beralih ke CPU (libx264)...",
                        eff_enc.display_label()
                    )));
                    let _ = event_tx.send(DownloadEvent::EncoderFallback {
                        from: eff_enc,
                        to: GpuEncoder::Cpu,
                    });
                    let _ = event_tx.send(DownloadEvent::StartedPart {
                        index: idx,
                        total: total_steps,
                        label: label.clone(),
                        encoder: GpuEncoder::Cpu,
                    });
                    let retry_args = build_local_ffmpeg_args(
                        source_path,
                        &out_path,
                        clip_opt.as_ref(),
                        req.quality,
                        req.precise_cut,
                        primary_ratio,
                        req.webcam_corner,
                        GpuEncoder::Cpu,
                    );
                    outcome = run_ffmpeg_cmd_with_progress(
                        &ffmpeg_path,
                        &retry_args,
                        Some(&effective_output_dir),
                        *expected_dur,
                        idx,
                        total_steps,
                        label,
                        &event_tx,
                        &mut cancel_rx,
                    )
                    .await;
                }
            }

            match outcome {
                Ok(()) => {
                    let _ = event_tx.send(DownloadEvent::PartFinished {
                        index: idx,
                        output_path: Some(out_path),
                    });
                }
                Err(FfmpegRunError::Cancelled) => {
                    let _ = std::fs::remove_file(&out_path);
                    let _ = event_tx.send(DownloadEvent::Cancelled);
                    return;
                }
                Err(FfmpegRunError::Failed(msg)) => {
                    let _ = event_tx.send(DownloadEvent::Error(format!(
                        "Gagal memproses \"{label}\": {msg}"
                    )));
                    return;
                }
            }
            continue;
        }

        // Multi-ratio / Subtitle / PodcastAutoSpeaker pipeline:
        // Step 1: Cut clean 16:9 intermediate clip (or use source_path directly for FullVideo)
        let temp_clip_path = effective_output_dir.join(format!("_clipper_src_{idx}.mp4"));
        let base_input_path: PathBuf = if let Some(part) = clip_opt {
            let first_step_idx = idx * ratios.len();
            let cut_enc = if req.precise_cut {
                active_encoder
            } else {
                GpuEncoder::Cpu
            };
            let _ = event_tx.send(DownloadEvent::StartedPart {
                index: first_step_idx,
                total: total_steps,
                label: format!("{label} (potong sumber)"),
                encoder: cut_enc,
            });
            let cut_args = build_local_ffmpeg_args(
                source_path,
                &temp_clip_path,
                Some(part),
                req.quality,
                req.precise_cut,
                AspectRatioMode::Original,
                req.webcam_corner,
                cut_enc,
            );
            let mut cut_res = run_ffmpeg_cmd_with_progress(
                &ffmpeg_path,
                &cut_args,
                Some(&effective_output_dir),
                *expected_dur,
                first_step_idx,
                total_steps,
                label,
                &event_tx,
                &mut cancel_rx,
            )
            .await;

            if let Err(FfmpegRunError::Failed(ref err_msg)) = cut_res {
                if req.precise_cut && cut_enc.is_gpu() {
                    active_encoder = GpuEncoder::Cpu;
                    let _ = event_tx.send(DownloadEvent::Log(format!(
                        "Encoder {} gagal memotong \"{label}\" ({err_msg}), otomatis beralih ke CPU (libx264)...",
                        cut_enc.display_label()
                    )));
                    let _ = event_tx.send(DownloadEvent::EncoderFallback {
                        from: cut_enc,
                        to: GpuEncoder::Cpu,
                    });
                    let retry_args = build_local_ffmpeg_args(
                        source_path,
                        &temp_clip_path,
                        Some(part),
                        req.quality,
                        req.precise_cut,
                        AspectRatioMode::Original,
                        req.webcam_corner,
                        GpuEncoder::Cpu,
                    );
                    cut_res = run_ffmpeg_cmd_with_progress(
                        &ffmpeg_path,
                        &retry_args,
                        Some(&effective_output_dir),
                        *expected_dur,
                        first_step_idx,
                        total_steps,
                        label,
                        &event_tx,
                        &mut cancel_rx,
                    )
                    .await;
                }
            }

            if let Err(e) = cut_res {
                let _ = std::fs::remove_file(&temp_clip_path);
                match e {
                    FfmpegRunError::Cancelled => {
                        let _ = event_tx.send(DownloadEvent::Cancelled);
                        return;
                    }
                    FfmpegRunError::Failed(msg) => {
                        let _ = event_tx.send(DownloadEvent::Error(format!(
                            "Gagal memotong \"{label}\": {msg}"
                        )));
                        return;
                    }
                }
            }
            temp_clip_path.clone()
        } else {
            source_path.to_path_buf()
        };

        // Step 2: Optional Whisper AI transcription (once per clip across all ratios)
        let mut timed_words: Vec<TimedWord> = Vec::new();
        if req.subtitle_mode != SubtitleMode::Off {
            if let (Some(w_bin), Some(w_model)) =
                (&req.tools.whisper.path, &req.tools.whisper_model.path)
            {
                match transcribe_clip_with_whisper(
                    &ffmpeg_path,
                    w_bin,
                    w_model,
                    &base_input_path,
                    &effective_output_dir,
                    req.subtitle_lang,
                    *expected_dur,
                    idx * ratios.len(),
                    total_steps,
                    label,
                    &event_tx,
                    &mut cancel_rx,
                )
                .await
                {
                    Ok(words) => {
                        timed_words = words;
                    }
                    Err(FfmpegRunError::Cancelled) => {
                        let _ = std::fs::remove_file(&temp_clip_path);
                        cleanup_whisper_temp_files(&effective_output_dir);
                        let _ = event_tx.send(DownloadEvent::Cancelled);
                        return;
                    }
                    Err(FfmpegRunError::Failed(err)) => {
                        let _ = event_tx.send(DownloadEvent::Log(format!(
                            "AI Caption gagal ({err}), melanjutkan tanpa caption."
                        )));
                    }
                }
            } else {
                let _ = event_tx.send(DownloadEvent::Log(
                    "AI Caption (Whisper) belum terpasang di Pengaturan Alat; melanjutkan tanpa subtitle untuk file lokal."
                        .to_string(),
                ));
            }
        }

        let srt_cache = (!timed_words.is_empty()).then(|| timed_words_to_srt(&timed_words));

        // Step 3: Render each selected ratio from the base clip
        for (r_idx, &ratio) in ratios.iter().enumerate() {
            let step_idx = idx * ratios.len() + r_idx;
            let step_label = if multi_ratio {
                format!("{label} [{}]", ratio.file_tag())
            } else {
                label.clone()
            };
            let out_path = ratio_output_path(&effective_output_dir, stem, ratio, multi_ratio, "mp4");

            let _ = event_tx.send(DownloadEvent::StartedPart {
                index: step_idx,
                total: total_steps,
                label: step_label.clone(),
                encoder: active_encoder,
            });

            if req.subtitle_mode == SubtitleMode::DownloadSrt {
                if let Some(ref srt_txt) = srt_cache {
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

            let cmd_file_path = effective_output_dir.join(CAM_CMD_FILENAME);
            let gaming_cmd_path = effective_output_dir.join(GAMING_CAM_CMD_FILENAME);
            let _ = std::fs::remove_file(&cmd_file_path);
            let _ = std::fs::remove_file(&gaming_cmd_path);

            let vf_base: Option<String> = if ratio.uses_dynamic_speaker_tracking() {
                let _ = event_tx.send(DownloadEvent::Log(
                    "Menganalisis pembicara aktif (Podcast Auto-Kamera)...".to_string(),
                ));
                match analyze_podcast_speakers(&ffmpeg_path, &base_input_path).await {
                    Ok(cuts)
                        if std::fs::write(&cmd_file_path, format_sendcmd_script(&cuts)).is_ok() =>
                    {
                        let _ = event_tx.send(DownloadEvent::Log(format!(
                            "Podcast Auto-Kamera: {} pergantian kamera terdeteksi.",
                            cuts.len()
                        )));
                        Some(PODCAST_AUTO_SPEAKER_VF.to_string())
                    }
                    _ => AspectRatioMode::VerticalCrop.ffmpeg_vf(),
                }
            } else if ratio == AspectRatioMode::GamingWebcam
                && req.webcam_corner == WebcamCorner::AutoFace
            {
                let _ = event_tx.send(DownloadEvent::Log(
                    "Mendeteksi posisi wajah/webcam otomatis di seluruh layar (Gaming AutoFace)..."
                        .to_string(),
                ));
                match analyze_gaming_webcam(&ffmpeg_path, &base_input_path).await {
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
                    if let Some(ref srt_txt) = srt_cache {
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

            let render_res = run_ffmpeg_render_ratio(
                &ffmpeg_path,
                &base_input_path,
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
            .await;

            let _ = std::fs::remove_file(&cmd_file_path);
            let _ = std::fs::remove_file(&gaming_cmd_path);
            let _ = std::fs::remove_file(&tmp_ass_path);
            let _ = std::fs::remove_file(&tmp_srt_path);

            match render_res {
                Ok(final_path) => {
                    let _ = event_tx.send(DownloadEvent::PartFinished {
                        index: step_idx,
                        output_path: Some(final_path),
                    });
                }
                Err(FfmpegRunError::Cancelled) => {
                    let _ = std::fs::remove_file(&out_path);
                    let _ = std::fs::remove_file(&temp_clip_path);
                    cleanup_whisper_temp_files(&effective_output_dir);
                    let _ = event_tx.send(DownloadEvent::Cancelled);
                    return;
                }
                Err(FfmpegRunError::Failed(msg)) => {
                    let _ = std::fs::remove_file(&temp_clip_path);
                    cleanup_whisper_temp_files(&effective_output_dir);
                    let _ = event_tx.send(DownloadEvent::Error(format!(
                        "Gagal memproses \"{step_label}\": {msg}"
                    )));
                    return;
                }
            }
        }

        let _ = std::fs::remove_file(&temp_clip_path);
        cleanup_whisper_temp_files(&effective_output_dir);
    }

    let _ = event_tx.send(DownloadEvent::AllFinished {
        saved_count: total_steps,
        output_dir: effective_output_dir,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_supported_local_media() {
        assert!(is_supported_local_media(Path::new("video.mp4")));
        assert!(is_supported_local_media(Path::new("Clip.MKV")));
        assert!(is_supported_local_media(Path::new("audio.mp3")));
        assert!(!is_supported_local_media(Path::new("readme.txt")));
        assert!(!is_supported_local_media(Path::new("no_ext")));
    }

    #[test]
    fn test_build_local_ffmpeg_args_fast_precise_vertical_audio() {
        let src = Path::new(r"D:\Videos\input.mp4");
        let out = Path::new(r"D:\Videos\out.mp4");
        let clip = ClipPart {
            label: "Part 1".to_string(),
            start_sec: 15.0,
            end_sec: 45.0,
        };

        let fast = build_local_ffmpeg_args(
            src,
            out,
            Some(&clip),
            QualityPreset::BestMp4,
            false,
            AspectRatioMode::Original,
            WebcamCorner::BottomLeft,
            GpuEncoder::Nvenc,
        );
        assert!(fast.windows(2).any(|w| w[0] == "-c" && w[1] == "copy"));
        assert!(!fast.contains(&"h264_nvenc".to_string()));

        let vertical_gpu = build_local_ffmpeg_args(
            src,
            out,
            Some(&clip),
            QualityPreset::BestMp4,
            false,
            AspectRatioMode::VerticalCrop,
            WebcamCorner::BottomLeft,
            GpuEncoder::Nvenc,
        );
        assert!(vertical_gpu.contains(&"-vf".to_string()));
        assert!(vertical_gpu.contains(&"h264_nvenc".to_string()));

        let gaming_gpu = build_local_ffmpeg_args(
            src,
            out,
            Some(&clip),
            QualityPreset::BestMp4,
            false,
            AspectRatioMode::GamingWebcam,
            WebcamCorner::TopRight,
            GpuEncoder::Nvenc,
        );
        assert!(gaming_gpu
            .windows(2)
            .any(|w| w[0] == "-vf" && w[1].contains("iw*0.72:0") && w[1].contains("vstack")));

        let mp3 = build_local_ffmpeg_args(
            src,
            Path::new(r"D:\Videos\out.mp3"),
            Some(&clip),
            QualityPreset::AudioMp3,
            true,
            AspectRatioMode::VerticalBlur,
            WebcamCorner::BottomLeft,
            GpuEncoder::Nvenc,
        );
        assert!(mp3.contains(&"libmp3lame".to_string()));
        assert!(!mp3.contains(&"-vf".to_string()));
    }

    #[test]
    fn test_ratio_output_path_and_compose_ass() {
        let dir = Path::new(r"D:\Out");
        assert_eq!(
            ratio_output_path(dir, "Clip 1", AspectRatioMode::GamingWebcam, false, "mp4"),
            dir.join("Clip 1.mp4")
        );
        assert_eq!(
            ratio_output_path(dir, "Clip 1", AspectRatioMode::GamingWebcam, true, "mp4"),
            dir.join("Clip 1 [9x16-Gaming].mp4")
        );
        assert_eq!(
            ratio_output_path(dir, "Clip 1", AspectRatioMode::Original, true, "mp4"),
            dir.join("Clip 1 [16x9].mp4")
        );

        let f = compose_video_filter(
            Some("scale=1080:1920"),
            Some(SubtitleBurnSpec::Ass("_clipper_sub_tmp.ass")),
        )
        .unwrap();
        assert_eq!(f, "scale=1080:1920,ass=_clipper_sub_tmp.ass");
    }
}
