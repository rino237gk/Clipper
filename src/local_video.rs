use crate::captions::{
    cleanup_whisper_temp_files, generate_styled_ass, timed_words_to_srt,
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
use crate::projects::{
    copy_to_custom_export_dir, generate_clip_id, project_media_dir, segments_from_timed_words,
    EditableClip,
};
use crate::time_utils::{
    format_filename_time, format_ytdlp_timestamp, parse_progress_line, parse_timestamp,
    sanitize_filename,
};
use crate::tools::{
    compute_adaptive_parallel_render_limit, detect_available_ram_mb, find_ffprobe_path,
    resolve_job_output_dir, GpuEncoder, ToolsState, CREATE_NO_WINDOW,
};
use crate::ytdlp::{
    kill_process_tree, read_cr_lf_stream, Chapter, ClipPart, DownloadEvent, DownloadMode,
    DownloadRequest, VideoInfo, VideoSource,
};
use image::imageops::FilterType;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot, watch, Semaphore};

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

/// Runs an FFmpeg command while streaming progress (`eta_secs`, `percent`, `speed`) and supporting cancellation via `oneshot`.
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
    let (cancel_tx, cancel_watch) = watch::channel(false);
    let fut = run_ffmpeg_cmd_with_cancel_watch(
        ffmpeg_path,
        args,
        work_dir,
        expected_dur,
        idx,
        total,
        label,
        event_tx,
        cancel_watch,
    );
    tokio::pin!(fut);

    tokio::select! {
        _ = &mut *cancel_rx => {
            let _ = cancel_tx.send(true);
            let _ = fut.await;
            Err(FfmpegRunError::Cancelled)
        }
        res = &mut fut => res,
    }
}

/// Runs an FFmpeg command while streaming progress and listening to a shared `watch` cancellation signal.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_ffmpeg_cmd_with_cancel_watch(
    ffmpeg_path: &Path,
    args: &[String],
    work_dir: Option<&Path>,
    expected_dur: Option<f64>,
    idx: usize,
    total: usize,
    label: &str,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    mut cancel_watch: watch::Receiver<bool>,
) -> Result<(), FfmpegRunError> {
    if *cancel_watch.borrow() {
        return Err(FfmpegRunError::Cancelled);
    }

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
            changed = cancel_watch.changed() => {
                if changed.is_ok() && *cancel_watch.borrow() {
                    cancelled = true;
                    kill_process_tree(&mut child).await;
                    break;
                }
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

#[derive(Debug, Clone)]
pub enum SubtitleBurnSpec {
    Srt(String),
    Ass(String),
}

/// Returns `true` when source audio is inside an MP4/M4A/M4V container and can be stream-copied cleanly.
pub(crate) fn can_copy_audio_to_mp4(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "mp4" | "m4v" | "m4a"))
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

/// Specification for a single ratio render task in sequential or parallel multi-ratio execution.
pub(crate) struct RatioRenderJob {
    pub step_idx: usize,
    pub step_label: String,
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub clip_range: Option<(f64, f64)>,
    pub precise_cut: bool,
    pub vf_base: Option<String>,
    pub sub_spec: Option<SubtitleBurnSpec>,
    pub temp_cleanup: Vec<PathBuf>,
}

/// Executes a batch of ratio/clip renders concurrently (1..=4 based on available RAM & GPU encoder).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_ratio_renders_batch(
    ffmpeg_path: &Path,
    work_dir: &Path,
    expected_dur: Option<f64>,
    total_steps: usize,
    jobs: Vec<RatioRenderJob>,
    max_parallel_renders: u8,
    active_encoder: &mut GpuEncoder,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<(), FfmpegRunError> {
    let (cancel_tx, cancel_watch) = watch::channel(false);
    let batch_fut = execute_ratio_renders_batch_watch(
        ffmpeg_path,
        work_dir,
        expected_dur,
        total_steps,
        jobs,
        max_parallel_renders,
        active_encoder,
        event_tx,
        cancel_watch,
    );
    tokio::pin!(batch_fut);
    tokio::select! {
        _ = &mut *cancel_rx => {
            let _ = cancel_tx.send(true);
            let _ = batch_fut.await;
            Err(FfmpegRunError::Cancelled)
        }
        res = &mut batch_fut => res,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_ratio_renders_batch_watch(
    ffmpeg_path: &Path,
    work_dir: &Path,
    expected_dur: Option<f64>,
    total_steps: usize,
    jobs: Vec<RatioRenderJob>,
    max_parallel_renders: u8,
    active_encoder: &mut GpuEncoder,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    mut cancel_watch: watch::Receiver<bool>,
) -> Result<(), FfmpegRunError> {
    if jobs.is_empty() {
        return Ok(());
    }

    let avail_ram_mb = detect_available_ram_mb();
    let max_concurrent =
        compute_adaptive_parallel_render_limit(max_parallel_renders, avail_ram_mb, *active_encoder)
            .min(jobs.len().max(1));

    if max_concurrent > 1 {
        let _ = event_tx.send(DownloadEvent::Log(format!(
            "Render paralel: {max_concurrent} klip/rasio bersamaan (RAM tersedia: {:.1} GB, {}).",
            avail_ram_mb as f64 / 1024.0,
            active_encoder.display_label()
        )));
    }

    let (local_cancel_tx, local_cancel_watch) = watch::channel(*cancel_watch.borrow());
    let sem = Arc::new(Semaphore::new(max_concurrent));
    let initial_enc = *active_encoder;

    let batch_fut = async {
        let mut handles = Vec::with_capacity(jobs.len());
        for job in jobs {
            let permit = Arc::clone(&sem);
            let ff_c = ffmpeg_path.to_path_buf();
            let dir_c = work_dir.to_path_buf();
            let ev_c = event_tx.clone();
            let cw_c = local_cancel_watch.clone();

            handles.push(tokio::spawn(async move {
                let _guard = permit
                    .acquire_owned()
                    .await
                    .map_err(|_| FfmpegRunError::Cancelled)?;
                if *cw_c.borrow() {
                    for p in &job.temp_cleanup {
                        let _ = std::fs::remove_file(p);
                    }
                    return Err(FfmpegRunError::Cancelled);
                }

                let _ = ev_c.send(DownloadEvent::StartedPart {
                    index: job.step_idx,
                    total: total_steps,
                    label: job.step_label.clone(),
                    encoder: initial_enc,
                });

                let mut task_enc = initial_enc;
                let res = run_ffmpeg_render_ratio_watch(
                    &ff_c,
                    &job.input_path,
                    &job.output_path,
                    &dir_c,
                    job.clip_range,
                    job.precise_cut,
                    job.vf_base.as_deref(),
                    job.sub_spec.as_ref(),
                    expected_dur,
                    job.step_idx,
                    total_steps,
                    &job.step_label,
                    &mut task_enc,
                    &ev_c,
                    cw_c,
                )
                .await;

                for p in &job.temp_cleanup {
                    let _ = std::fs::remove_file(p);
                }

                match res {
                    Ok(rendered_path) => {
                        let _ = ev_c.send(DownloadEvent::PartFinished {
                            index: job.step_idx,
                            output_path: Some(rendered_path),
                        });
                        Ok(task_enc)
                    }
                    Err(e) => Err(e),
                }
            }));
        }

        let mut final_enc = initial_enc;
        for h in handles {
            match h.await {
                Ok(Ok(enc)) => {
                    if !enc.is_gpu() {
                        final_enc = enc;
                    }
                }
                Ok(Err(e)) => {
                    let _ = local_cancel_tx.send(true);
                    return Err(e);
                }
                Err(e) => {
                    let _ = local_cancel_tx.send(true);
                    return Err(FfmpegRunError::Failed(format!("Task render paralel gagal: {e}")));
                }
            }
        }
        Ok(final_enc)
    };

    tokio::pin!(batch_fut);
    let outcome = tokio::select! {
        changed = cancel_watch.changed() => {
            if changed.is_ok() && *cancel_watch.borrow() {
                let _ = local_cancel_tx.send(true);
                let _ = batch_fut.await;
                Err(FfmpegRunError::Cancelled)
            } else {
                (&mut batch_fut).await
            }
        }
        res = &mut batch_fut => res,
    };

    match outcome {
        Ok(enc) => {
            *active_encoder = enc;
            Ok(())
        }
        Err(e) => Err(e),
    }
}

/// Copies a rendered video to `custom_export_dir` (if configured) and emits an `EditableClip`
/// payload when in clip mode so the user can reopen & tweak subtitles in the Editor immediately.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_rendered_clip_outputs(
    req: &DownloadRequest,
    clip_label: &str,
    rendered_output: &Path,
    clean_base_source: &Path,
    ratio: AspectRatioMode,
    vf_base: Option<&str>,
    sendcmd_files: &[(&Path, &str)],
    duration_sec: f64,
    timed_words: &[TimedWord],
    subtitle_burned: bool,
    is_clip_mode: bool,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
) {
    let mut exported_paths = Vec::new();
    if let Some(export_dir) = req.custom_export_dir.as_deref() {
        match copy_to_custom_export_dir(rendered_output, export_dir) {
            Ok(dest) => {
                let _ = event_tx.send(DownloadEvent::Log(format!(
                    "Disalin ke folder export: {}",
                    dest.display()
                )));
                exported_paths.push(dest);
            }
            Err(e) => {
                let _ = event_tx.send(DownloadEvent::Log(format!(
                    "Catatan salin ke folder export: {e}"
                )));
            }
        }
    }

    if !is_clip_mode || !rendered_output.is_file() {
        return;
    }

    let clip_id = generate_clip_id();
    let mut base_video_path = rendered_output.to_path_buf();
    let mut saved_vf_base = None;
    let mut sendcmd_work_dir = None;

    if (subtitle_burned || ratio.is_vertical())
        && clean_base_source.is_file()
        && clean_base_source != rendered_output
    {
        if let Some(pid) = req.project_id.as_deref() {
            if let Some(media_dir) = project_media_dir(pid) {
                if std::fs::create_dir_all(&media_dir).is_ok() {
                    let preserved = media_dir.join(format!("base_{clip_id}.mp4"));
                    if std::fs::copy(clean_base_source, &preserved).is_ok() {
                        base_video_path = preserved;
                        saved_vf_base = vf_base.map(str::to_string);
                        let mut copied_cmd = false;
                        for (src_cmd, filename) in sendcmd_files {
                            if src_cmd.is_file() {
                                if std::fs::copy(src_cmd, media_dir.join(filename)).is_ok() {
                                    copied_cmd = true;
                                }
                            }
                        }
                        if copied_cmd {
                            sendcmd_work_dir = Some(media_dir);
                        }
                    }
                }
            }
        }
    }

    let (w, h) = if ratio.is_vertical() {
        (1080, 1920)
    } else {
        (1920, 1080)
    };

    let editable = EditableClip {
        id: clip_id,
        label: clip_label.to_string(),
        base_video_path,
        rendered_video_path: Some(rendered_output.to_path_buf()),
        aspect_ratio: ratio,
        webcam_corner: req.webcam_corner,
        vf_base: saved_vf_base,
        sendcmd_work_dir,
        duration_sec: duration_sec.max(0.5),
        width: w,
        height: h,
        source_width: 0,
        source_height: 0,
        segments: segments_from_timed_words(timed_words),
        subtitle_style: req.subtitle_style.clone(),
        video_cuts: Vec::new(),
        photo_overlays: Vec::new(),
        exported_paths,
        is_rendered: true,
        updated_at_unix: crate::projects::now_unix_secs(),
    };

    let _ = event_tx.send(DownloadEvent::ClipEditableReady(Box::new(editable)));
}

/// Applies framing, dynamic camera filters, and/or burned-in SRT/ASS subtitles to `input_path`,
/// writing atomically to `output_path` (which may equal `input_path`) using GPU with automatic CPU fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_ffmpeg_render_ratio_watch(
    ffmpeg_path: &Path,
    input_path: &Path,
    output_path: &Path,
    work_dir: &Path,
    clip_range: Option<(f64, f64)>,
    precise_cut: bool,
    vf_base: Option<&str>,
    sub_spec: Option<&SubtitleBurnSpec>,
    expected_dur: Option<f64>,
    idx: usize,
    total: usize,
    label: &str,
    active_encoder: &mut GpuEncoder,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_watch: watch::Receiver<bool>,
) -> Result<PathBuf, FfmpegRunError> {
    let filter = compose_video_filter(vf_base, sub_spec);
    if filter.is_none() && clip_range.is_none() {
        if input_path != output_path {
            std::fs::copy(input_path, output_path).map_err(|e| {
                FfmpegRunError::Failed(format!("Gagal menyalin file hasil rasio: {e}"))
            })?;
        }
        return Ok(output_path.to_path_buf());
    }

    let tmp_name = format!(
        "{}._clipper_tmp_{idx}.mp4",
        output_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video")
    );
    let tmp_path = work_dir.join(tmp_name);

    let build_args = |enc: GpuEncoder, use_hwaccel: bool| -> Vec<String> {
        let mut args = vec![
            "-y".to_string(),
            "-hide_banner".to_string(),
            "-loglevel".to_string(),
            "info".to_string(),
        ];
        let needs_encode = filter.is_some() || precise_cut;
        if use_hwaccel && needs_encode {
            args.push("-hwaccel".to_string());
            args.push("d3d11va".to_string());
        }
        if let Some((start, dur)) = clip_range {
            args.push("-ss".to_string());
            args.push(format_ytdlp_timestamp(start.max(0.0)));
            args.push("-t".to_string());
            args.push(format_ytdlp_timestamp(dur.max(0.1)));
        }
        args.push("-i".to_string());
        args.push(input_path.display().to_string());

        if let Some(ref vf_str) = filter {
            args.push("-vf".to_string());
            args.push(vf_str.clone());
            args.extend(enc.ffmpeg_video_only_args().iter().map(|s| (*s).to_string()));
            if can_copy_audio_to_mp4(input_path) {
                args.extend(["-c:a".to_string(), "copy".to_string()]);
            } else {
                args.extend([
                    "-c:a".to_string(),
                    "aac".to_string(),
                    "-b:a".to_string(),
                    "192k".to_string(),
                ]);
            }
        } else if precise_cut {
            args.extend(enc.ffmpeg_video_only_args().iter().map(|s| (*s).to_string()));
            if can_copy_audio_to_mp4(input_path) {
                args.extend(["-c:a".to_string(), "copy".to_string()]);
            } else {
                args.extend([
                    "-c:a".to_string(),
                    "aac".to_string(),
                    "-b:a".to_string(),
                    "192k".to_string(),
                ]);
            }
        } else {
            args.extend([
                "-c".to_string(),
                "copy".to_string(),
                "-avoid_negative_ts".to_string(),
                "make_zero".to_string(),
            ]);
        }
        args.extend(["-movflags".to_string(), "+faststart".to_string()]);
        args.push(tmp_path.display().to_string());
        args
    };

    let chosen_enc = *active_encoder;
    let try_hwaccel = cfg!(windows) && chosen_enc.is_gpu() && (filter.is_some() || precise_cut);
    let first_args = build_args(chosen_enc, try_hwaccel);
    let mut res = run_ffmpeg_cmd_with_cancel_watch(
        ffmpeg_path,
        &first_args,
        Some(work_dir),
        expected_dur,
        idx,
        total,
        label,
        event_tx,
        cancel_watch.clone(),
    )
    .await;

    if let Err(FfmpegRunError::Failed(_)) = &res {
        if try_hwaccel {
            let _ = std::fs::remove_file(&tmp_path);
            let _ = event_tx.send(DownloadEvent::Log(format!(
                "Decode GPU d3d11va gagal untuk \"{label}\", mencoba ulang dengan decode CPU + encode {}...",
                chosen_enc.display_label()
            )));
            let no_hwaccel_args = build_args(chosen_enc, false);
            res = run_ffmpeg_cmd_with_cancel_watch(
                ffmpeg_path,
                &no_hwaccel_args,
                Some(work_dir),
                expected_dur,
                idx,
                total,
                label,
                event_tx,
                cancel_watch.clone(),
            )
            .await;
        }
    }

    let final_res = match res {
        Ok(()) => Ok(()),
        Err(FfmpegRunError::Cancelled) => {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(FfmpegRunError::Cancelled);
        }
        Err(FfmpegRunError::Failed(err))
            if chosen_enc.is_gpu() && (filter.is_some() || precise_cut) =>
        {
            let _ = std::fs::remove_file(&tmp_path);
            *active_encoder = GpuEncoder::Cpu;
            let _ = event_tx.send(DownloadEvent::Log(format!(
                "Encoder {} gagal memproses \"{label}\" ({err}), otomatis beralih ke CPU (libx264)...",
                chosen_enc.display_label()
            )));
            let _ = event_tx.send(DownloadEvent::EncoderFallback {
                from: chosen_enc,
                to: GpuEncoder::Cpu,
            });
            let retry_args = build_args(GpuEncoder::Cpu, false);
            run_ffmpeg_cmd_with_cancel_watch(
                ffmpeg_path,
                &retry_args,
                Some(work_dir),
                expected_dur,
                idx,
                total,
                label,
                event_tx,
                cancel_watch,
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
    sub_spec: Option<&SubtitleBurnSpec>,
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
    build_local_ffmpeg_args_inner(
        source_path,
        output_path,
        clip,
        quality,
        precise_cut,
        aspect_ratio,
        webcam_corner,
        encoder,
        cfg!(windows) && encoder.is_gpu(),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_local_ffmpeg_args_inner(
    source_path: &Path,
    output_path: &Path,
    clip: Option<&ClipPart>,
    quality: QualityPreset,
    precise_cut: bool,
    aspect_ratio: AspectRatioMode,
    webcam_corner: WebcamCorner,
    encoder: GpuEncoder,
    use_hwaccel: bool,
) -> Vec<String> {
    let mut args = vec![
        "-y".to_string(),
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "info".to_string(),
    ];

    let will_reencode_video =
        quality != QualityPreset::AudioMp3 && (precise_cut || aspect_ratio.is_vertical());
    if use_hwaccel && will_reencode_video {
        args.push("-hwaccel".to_string());
        args.push("d3d11va".to_string());
    }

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
    } else if will_reencode_video {
        if let Some(vf) = aspect_ratio.ffmpeg_vf_with_webcam(webcam_corner) {
            args.push("-vf".to_string());
            args.push(vf);
        }
        args.extend(encoder.ffmpeg_video_only_args().iter().map(|s| (*s).to_string()));
        if can_copy_audio_to_mp4(source_path) {
            args.extend(["-c:a".to_string(), "copy".to_string()]);
        } else {
            args.extend([
                "-c:a".to_string(),
                "aac".to_string(),
                "-b:a".to_string(),
                "192k".to_string(),
            ]);
        }
        args.extend(["-movflags".to_string(), "+faststart".to_string()]);
    } else {
        args.extend(
            [
                "-c",
                "copy",
                "-avoid_negative_ts",
                "make_zero",
                "-movflags",
                "+faststart",
            ]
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

    let is_clip_mode = matches!(req.mode, DownloadMode::Clips(_));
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
            "Tidak ada bagian video yang dipilih untuk diunduh.".to_string(),
        ));
        return;
    }

    let ratios = req.resolved_ratios();
    let multi_ratio = !is_audio && ratios.len() > 1;
    let total_steps = items.len() * ratios.len();
    let active_encoder = req.encoder;
    let avail_ram = detect_available_ram_mb();
    let max_concurrent_clips = if items.len() > 1 && !is_audio {
        compute_adaptive_parallel_render_limit(req.max_parallel_renders, avail_ram, active_encoder)
            .min(items.len())
    } else {
        1
    };

    if max_concurrent_clips > 1 {
        let _ = event_tx.send(DownloadEvent::Log(format!(
            "Render paralel: memproses {max_concurrent_clips} klip bersamaan (RAM tersedia: {:.1} GB, {}).",
            avail_ram as f64 / 1024.0,
            active_encoder.display_label()
        )));
    }

    let (cancel_tx, cancel_watch) = watch::channel(false);
    let sem = Arc::new(Semaphore::new(max_concurrent_clips));
    let req_arc = Arc::new(req.clone());
    let ratios_arc = Arc::new(ratios);

    let batch_fut = async {
        let mut handles = Vec::with_capacity(items.len());
        for (idx, (label, clip_opt, expected_dur, stem)) in items.into_iter().enumerate() {
            let permit = Arc::clone(&sem);
            let ff_c = ffmpeg_path.clone();
            let src_c = source_path.to_path_buf();
            let out_dir_c = effective_output_dir.clone();
            let req_c = Arc::clone(&req_arc);
            let ratios_c = Arc::clone(&ratios_arc);
            let ev_c = event_tx.clone();
            let cw_c = cancel_watch.clone();
            let per_item_parallel = if max_concurrent_clips > 1 {
                1_u8
            } else {
                req_arc.max_parallel_renders
            };

            handles.push(tokio::spawn(async move {
                let _guard = permit
                    .acquire_owned()
                    .await
                    .map_err(|_| FfmpegRunError::Cancelled)?;
                if *cw_c.borrow() {
                    return Err(FfmpegRunError::Cancelled);
                }

                process_single_local_item(
                    idx,
                    total_steps,
                    &ff_c,
                    &src_c,
                    &out_dir_c,
                    ext,
                    is_audio,
                    multi_ratio,
                    is_clip_mode,
                    &label,
                    clip_opt.as_ref(),
                    expected_dur,
                    &stem,
                    &req_c,
                    &ratios_c,
                    per_item_parallel,
                    active_encoder,
                    &ev_c,
                    cw_c,
                )
                .await
            }));
        }

        for h in handles {
            match h.await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    let _ = local_send_cancel(&cancel_tx);
                    return Err(e);
                }
                Err(e) => {
                    let _ = local_send_cancel(&cancel_tx);
                    return Err(FfmpegRunError::Failed(format!(
                        "Task render klip paralel gagal: {e}"
                    )));
                }
            }
        }
        Ok(())
    };

    tokio::pin!(batch_fut);
    let outcome = tokio::select! {
        _ = &mut cancel_rx => {
            let _ = cancel_tx.send(true);
            let _ = batch_fut.await;
            Err(FfmpegRunError::Cancelled)
        }
        res = &mut batch_fut => res,
    };

    match outcome {
        Ok(()) => {
            let _ = event_tx.send(DownloadEvent::AllFinished {
                saved_count: total_steps,
                output_dir: effective_output_dir.clone(),
            });
        }
        Err(FfmpegRunError::Cancelled) => {
            let _ = event_tx.send(DownloadEvent::Log(
                "Pemrosesan dibatalkan oleh pengguna.".to_string(),
            ));
            let _ = event_tx.send(DownloadEvent::Cancelled);
        }
        Err(FfmpegRunError::Failed(msg)) => {
            let _ = event_tx.send(DownloadEvent::Error(msg));
        }
    }
}

fn local_send_cancel(tx: &watch::Sender<bool>) -> Result<(), watch::error::SendError<bool>> {
    tx.send(true)
}

#[allow(clippy::too_many_arguments)]
async fn process_single_local_item(
    idx: usize,
    total_steps: usize,
    ffmpeg_path: &Path,
    source_path: &Path,
    effective_output_dir: &Path,
    ext: &str,
    is_audio: bool,
    multi_ratio: bool,
    is_clip_mode: bool,
    label: &str,
    clip_opt: Option<&ClipPart>,
    expected_dur: Option<f64>,
    stem: &str,
    req: &DownloadRequest,
    ratios: &[AspectRatioMode],
    ratio_parallel_limit: u8,
    mut active_encoder: GpuEncoder,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    mut cancel_watch: watch::Receiver<bool>,
) -> Result<(), FfmpegRunError> {
    if is_audio {
        let out_path = effective_output_dir.join(format!("{stem}.{ext}"));
        let _ = event_tx.send(DownloadEvent::StartedPart {
            index: idx,
            total: total_steps,
            label: label.to_string(),
            encoder: GpuEncoder::Cpu,
        });
        let args = build_local_ffmpeg_args(
            source_path,
            &out_path,
            clip_opt,
            req.quality,
            req.precise_cut,
            AspectRatioMode::Original,
            req.webcam_corner,
            GpuEncoder::Cpu,
        );
        match run_ffmpeg_cmd_with_cancel_watch(
            ffmpeg_path,
            &args,
            Some(effective_output_dir),
            expected_dur,
            idx,
            total_steps,
            label,
            event_tx,
            cancel_watch,
        )
        .await
        {
            Ok(()) => {
                if let Some(export_dir) = req.custom_export_dir.as_deref() {
                    let _ = copy_to_custom_export_dir(&out_path, export_dir);
                }
                let _ = event_tx.send(DownloadEvent::PartFinished {
                    index: idx,
                    output_path: Some(out_path),
                });
                return Ok(());
            }
            Err(FfmpegRunError::Cancelled) => {
                let _ = std::fs::remove_file(&out_path);
                return Err(FfmpegRunError::Cancelled);
            }
            Err(FfmpegRunError::Failed(msg)) => {
                return Err(FfmpegRunError::Failed(format!(
                    "Gagal memproses \"{label}\": {msg}"
                )));
            }
        }
    }

    let primary_ratio = ratios[0];
    let fast_single_pass = !multi_ratio
        && req.subtitle_mode == SubtitleMode::Off
        && !primary_ratio.uses_dynamic_filter(req.webcam_corner);

    if fast_single_pass {
        let out_path = ratio_output_path(effective_output_dir, stem, primary_ratio, false, "mp4");
        let uses_reencode = req.precise_cut || primary_ratio.is_vertical();
        let eff_enc = if uses_reencode {
            active_encoder
        } else {
            GpuEncoder::Cpu
        };

        let _ = event_tx.send(DownloadEvent::StartedPart {
            index: idx,
            total: total_steps,
            label: label.to_string(),
            encoder: eff_enc,
        });

        let args = build_local_ffmpeg_args(
            source_path,
            &out_path,
            clip_opt,
            req.quality,
            req.precise_cut,
            primary_ratio,
            req.webcam_corner,
            eff_enc,
        );
        let mut outcome = run_ffmpeg_cmd_with_cancel_watch(
            ffmpeg_path,
            &args,
            Some(effective_output_dir),
            expected_dur,
            idx,
            total_steps,
            label,
            event_tx,
            cancel_watch.clone(),
        )
        .await;

        if let Err(FfmpegRunError::Failed(ref err_msg)) = outcome {
            if uses_reencode && eff_enc.is_gpu() {
                let _ = std::fs::remove_file(&out_path);
                let no_hw_args = build_local_ffmpeg_args_inner(
                    source_path,
                    &out_path,
                    clip_opt,
                    req.quality,
                    req.precise_cut,
                    primary_ratio,
                    req.webcam_corner,
                    eff_enc,
                    false,
                );
                let retry_same_enc = run_ffmpeg_cmd_with_cancel_watch(
                    ffmpeg_path,
                    &no_hw_args,
                    Some(effective_output_dir),
                    expected_dur,
                    idx,
                    total_steps,
                    label,
                    event_tx,
                    cancel_watch.clone(),
                )
                .await;
                if retry_same_enc.is_ok()
                    || matches!(retry_same_enc, Err(FfmpegRunError::Cancelled))
                {
                    outcome = retry_same_enc;
                } else {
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
                        label: label.to_string(),
                        encoder: GpuEncoder::Cpu,
                    });
                    let retry_args = build_local_ffmpeg_args_inner(
                        source_path,
                        &out_path,
                        clip_opt,
                        req.quality,
                        req.precise_cut,
                        primary_ratio,
                        req.webcam_corner,
                        GpuEncoder::Cpu,
                        false,
                    );
                    outcome = run_ffmpeg_cmd_with_cancel_watch(
                        ffmpeg_path,
                        &retry_args,
                        Some(effective_output_dir),
                        expected_dur,
                        idx,
                        total_steps,
                        label,
                        event_tx,
                        cancel_watch,
                    )
                    .await;
                }
            }
        }

        match outcome {
            Ok(()) => {
                finalize_rendered_clip_outputs(
                    req,
                    label,
                    &out_path,
                    &out_path,
                    primary_ratio,
                    None,
                    &[],
                    expected_dur.unwrap_or(req.total_duration),
                    &[],
                    false,
                    is_clip_mode,
                    event_tx,
                );
                let _ = event_tx.send(DownloadEvent::PartFinished {
                    index: idx,
                    output_path: Some(out_path),
                });
                return Ok(());
            }
            Err(FfmpegRunError::Cancelled) => {
                let _ = std::fs::remove_file(&out_path);
                return Err(FfmpegRunError::Cancelled);
            }
            Err(FfmpegRunError::Failed(msg)) => {
                return Err(FfmpegRunError::Failed(format!(
                    "Gagal memproses \"{label}\": {msg}"
                )));
            }
        }
    }

    // Isolated temp directory for this clip (prevents temp file races across parallel clip workers)
    let job_work_dir = effective_output_dir.join(format!("_clipper_job_{idx}"));
    let _ = std::fs::create_dir_all(&job_work_dir);

    let clip_range = clip_opt.map(|part| {
        let start = part.start_sec.max(0.0);
        let dur = (part.end_sec - start).max(0.1);
        (start, dur)
    });

    let mut timed_words: Vec<TimedWord> = Vec::new();
    if req.subtitle_mode != SubtitleMode::Off {
        if let (Some(w_bin), Some(w_model)) =
            (&req.tools.whisper.path, &req.tools.whisper_model.path)
        {
            let (wh_cancel_tx, mut wh_cancel_rx) = oneshot::channel();
            let whisper_fut = transcribe_clip_with_whisper(
                ffmpeg_path,
                w_bin,
                w_model,
                source_path,
                clip_range,
                &job_work_dir,
                req.subtitle_lang,
                expected_dur,
                idx * ratios.len(),
                total_steps,
                label,
                event_tx,
                &mut wh_cancel_rx,
            );
            tokio::pin!(whisper_fut);
            let whisper_res = tokio::select! {
                changed = cancel_watch.changed() => {
                    if changed.is_ok() && *cancel_watch.borrow() {
                        let _ = wh_cancel_tx.send(());
                    }
                    whisper_fut.await
                }
                res = &mut whisper_fut => res,
            };
            match whisper_res {
                Ok(words) => {
                    timed_words = words;
                }
                Err(FfmpegRunError::Cancelled) => {
                    cleanup_whisper_temp_files(&job_work_dir);
                    let _ = std::fs::remove_dir_all(&job_work_dir);
                    return Err(FfmpegRunError::Cancelled);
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

    let cmd_file_path = job_work_dir.join(CAM_CMD_FILENAME);
    let gaming_cmd_path = job_work_dir.join(GAMING_CAM_CMD_FILENAME);
    let _ = std::fs::remove_file(&cmd_file_path);
    let _ = std::fs::remove_file(&gaming_cmd_path);

    let mut podcast_dynamic_vf: Option<String> = None;
    if ratios.iter().any(|r| r.uses_dynamic_speaker_tracking()) {
        let _ = event_tx.send(DownloadEvent::Log(
            "Menganalisis pembicara aktif (Podcast Auto-Kamera)...".to_string(),
        ));
        podcast_dynamic_vf =
            match analyze_podcast_speakers(ffmpeg_path, source_path, clip_range).await {
                Ok(cuts) if std::fs::write(&cmd_file_path, format_sendcmd_script(&cuts)).is_ok() => {
                    let _ = event_tx.send(DownloadEvent::Log(format!(
                        "Podcast Auto-Kamera: {} pergantian kamera terdeteksi.",
                        cuts.len()
                    )));
                    Some(PODCAST_AUTO_SPEAKER_VF.to_string())
                }
                _ => AspectRatioMode::VerticalCrop.ffmpeg_vf(),
            };
    }

    let mut gaming_auto_vf: Option<String> = None;
    if ratios.contains(&AspectRatioMode::GamingWebcam)
        && req.webcam_corner == WebcamCorner::AutoFace
    {
        let _ = event_tx.send(DownloadEvent::Log(
            "Mendeteksi posisi wajah/webcam otomatis di seluruh layar (Gaming AutoFace)..."
                .to_string(),
        ));
        gaming_auto_vf =
            match analyze_gaming_webcam(ffmpeg_path, source_path, clip_range).await {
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
                _ => AspectRatioMode::GamingWebcam.ffmpeg_vf_with_webcam(WebcamCorner::BottomLeft),
            };
    }

    // If burning subtitles on a local clip, cut a quick clean stream-copied base clip once so Editor starts unburned.
    let mut clean_clip_holder: Option<PathBuf> = None;
    let subtitle_burned = matches!(
        req.subtitle_mode,
        SubtitleMode::CapCutAutoCaption | SubtitleMode::BurnIn
    ) && (!timed_words.is_empty() || srt_cache.is_some());

    let has_vertical = ratios.iter().any(|r| r.is_vertical());
    if is_clip_mode && (subtitle_burned || has_vertical) && req.project_id.is_some() {
        if let Some((start, dur)) = clip_range {
            let tmp_base = job_work_dir.join("_clipper_clean_base.mp4");
            let copy_args = vec![
                "-y".to_string(),
                "-hide_banner".to_string(),
                "-loglevel".to_string(),
                "error".to_string(),
                "-ss".to_string(),
                format_ytdlp_timestamp(start),
                "-t".to_string(),
                format_ytdlp_timestamp(dur),
                "-i".to_string(),
                source_path.display().to_string(),
                "-c".to_string(),
                "copy".to_string(),
                "-avoid_negative_ts".to_string(),
                "make_zero".to_string(),
                tmp_base.display().to_string(),
            ];
            let mut copy_cmd = Command::new(ffmpeg_path);
            copy_cmd.args(&copy_args).stdout(Stdio::null()).stderr(Stdio::null());
            #[cfg(windows)]
            copy_cmd.creation_flags(CREATE_NO_WINDOW);
            if copy_cmd.status().await.is_ok_and(|s| s.success()) && tmp_base.is_file() {
                clean_clip_holder = Some(tmp_base);
            }
        }
    }

    let mut jobs: Vec<RatioRenderJob> = Vec::with_capacity(ratios.len());
    let mut ratio_meta: Vec<(PathBuf, AspectRatioMode, Option<String>)> =
        Vec::with_capacity(ratios.len());

    for (r_idx, &ratio) in ratios.iter().enumerate() {
        let step_idx = idx * ratios.len() + r_idx;
        let step_label = if multi_ratio {
            format!("{label} [{}]", ratio.file_tag())
        } else {
            label.to_string()
        };
        let out_path = ratio_output_path(effective_output_dir, stem, ratio, multi_ratio, "mp4");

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

        let vf_base: Option<String> = if ratio.uses_dynamic_speaker_tracking() {
            podcast_dynamic_vf.clone()
        } else if ratio == AspectRatioMode::GamingWebcam
            && req.webcam_corner == WebcamCorner::AutoFace
        {
            gaming_auto_vf.clone()
        } else {
            ratio.ffmpeg_vf_with_webcam(req.webcam_corner)
        };

        let ass_name = format!("_clipper_sub_tmp_{idx}_{r_idx}.ass");
        let srt_name = format!("_clipper_sub_tmp_{idx}_{r_idx}.srt");
        let tmp_ass_path = job_work_dir.join(&ass_name);
        let tmp_srt_path = job_work_dir.join(&srt_name);
        let _ = std::fs::remove_file(&tmp_ass_path);
        let _ = std::fs::remove_file(&tmp_srt_path);

        let mut temp_cleanup = Vec::new();
        let sub_spec = match req.subtitle_mode {
            SubtitleMode::CapCutAutoCaption if !timed_words.is_empty() => {
                let ass_txt =
                    generate_styled_ass(&timed_words, &req.subtitle_style, ratio.is_vertical());
                if std::fs::write(&tmp_ass_path, ass_txt).is_ok() {
                    temp_cleanup.push(tmp_ass_path);
                    Some(SubtitleBurnSpec::Ass(ass_name))
                } else {
                    None
                }
            }
            SubtitleMode::BurnIn => {
                if let Some(ref srt_txt) = srt_cache {
                    if !srt_txt.trim().is_empty() && std::fs::write(&tmp_srt_path, srt_txt).is_ok()
                    {
                        temp_cleanup.push(tmp_srt_path);
                        Some(SubtitleBurnSpec::Srt(srt_name))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };

        ratio_meta.push((out_path.clone(), ratio, vf_base.clone()));
        jobs.push(RatioRenderJob {
            step_idx,
            step_label,
            input_path: source_path.to_path_buf(),
            output_path: out_path,
            clip_range,
            precise_cut: req.precise_cut,
            vf_base,
            sub_spec,
            temp_cleanup,
        });
    }

    let batch_res = execute_ratio_renders_batch_watch(
        ffmpeg_path,
        &job_work_dir,
        expected_dur,
        total_steps,
        jobs,
        ratio_parallel_limit,
        &mut active_encoder,
        event_tx,
        cancel_watch,
    )
    .await;

    if let Err(err) = batch_res {
        let _ = std::fs::remove_file(&cmd_file_path);
        let _ = std::fs::remove_file(&gaming_cmd_path);
        cleanup_whisper_temp_files(&job_work_dir);
        let _ = std::fs::remove_dir_all(&job_work_dir);
        return match err {
            FfmpegRunError::Cancelled => Err(FfmpegRunError::Cancelled),
            FfmpegRunError::Failed(msg) => Err(FfmpegRunError::Failed(format!(
                "Gagal memproses \"{label}\": {msg}"
            ))),
        };
    }

    let clean_ref = clean_clip_holder.as_deref().unwrap_or(source_path);
    for (out_path, ratio, vf_base) in &ratio_meta {
        let clip_lbl = if multi_ratio {
            format!("{label} [{}]", ratio.file_tag())
        } else {
            label.to_string()
        };
        let preserve_clean = (subtitle_burned || ratio.is_vertical()) && clean_clip_holder.is_some();
        finalize_rendered_clip_outputs(
            req,
            &clip_lbl,
            out_path,
            if preserve_clean {
                clean_ref
            } else {
                out_path
            },
            *ratio,
            vf_base.as_deref(),
            &[
                (&cmd_file_path, CAM_CMD_FILENAME),
                (&gaming_cmd_path, GAMING_CAM_CMD_FILENAME),
            ],
            expected_dur.unwrap_or(req.total_duration),
            &timed_words,
            preserve_clean,
            is_clip_mode,
            event_tx,
        );
    }

    let _ = std::fs::remove_file(&cmd_file_path);
    let _ = std::fs::remove_file(&gaming_cmd_path);
    cleanup_whisper_temp_files(&job_work_dir);
    let _ = std::fs::remove_dir_all(&job_work_dir);
    Ok(())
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
            Some(&SubtitleBurnSpec::Ass("_clipper_sub_tmp.ass".to_string())),
        )
        .unwrap();
        assert_eq!(f, "scale=1080:1920,ass=_clipper_sub_tmp.ass");
        assert!(can_copy_audio_to_mp4(Path::new("video.mp4")));
        assert!(!can_copy_audio_to_mp4(Path::new("video.webm")));
    }
}
