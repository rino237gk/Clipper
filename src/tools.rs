use crate::config::{AppConfig, VideoEncoderPreference, WhisperModelPreset};
use directories::{BaseDirs, ProjectDirs};
use futures_util::StreamExt;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const DENO_WINDOWS_ZIP_URL: &str =
    "https://github.com/denoland/deno/releases/latest/download/deno-x86_64-pc-windows-msvc.zip";
const YTDLP_WINDOWS_EXE_URL: &str =
    "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe";
const FFMPEG_STABLE_ZIP_URL: &str =
    "https://github.com/GyanD/codexffmpeg/releases/download/8.0.1/ffmpeg-8.0.1-essentials_build.zip";
const FFMPEG_FALLBACK_ZIP_URL: &str =
    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip";
const WHISPER_RELEASES_API_URL: &str =
    "https://api.github.com/repos/ggml-org/whisper.cpp/releases?per_page=20";
const WHISPER_FALLBACK_ZIP_URLS: &[&str] = &[
    "https://github.com/ggml-org/whisper.cpp/releases/download/v1.8.3/whisper-bin-x64.zip",
    "https://github.com/ggml-org/whisper.cpp/releases/download/v1.8.2/whisper-bin-x64.zip",
    "https://github.com/ggml-org/whisper.cpp/releases/download/v1.8.0/whisper-bin-x64.zip",
    "https://github.com/ggml-org/whisper.cpp/releases/download/v1.7.6/whisper-bin-x64.zip",
    "https://github.com/ggml-org/whisper.cpp/releases/download/v1.7.4/whisper-bin-x64.zip",
];
const YTDLP_OUTDATED_DAYS: i64 = 45;

/// Detection state for a single external binary (`yt-dlp`, `ffmpeg`, `deno`).
#[derive(Debug, Clone, Default)]
pub struct ToolStatus {
    pub found: bool,
    pub path: Option<PathBuf>,
    pub version: Option<String>,
}

/// Concrete hardware/software H.264 encoder used by FFmpeg during precise re-encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuEncoder {
    Nvenc,
    Amf,
    Qsv,
    VideoToolbox,
    #[default]
    Cpu,
}

impl GpuEncoder {
    pub fn is_gpu(self) -> bool {
        !matches!(self, GpuEncoder::Cpu)
    }

    pub fn short_label(self) -> &'static str {
        match self {
            GpuEncoder::Nvenc => "GPU NVENC",
            GpuEncoder::Amf => "GPU AMF",
            GpuEncoder::Qsv => "GPU QSV",
            GpuEncoder::VideoToolbox => "GPU VT",
            GpuEncoder::Cpu => "CPU",
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            GpuEncoder::Nvenc => "NVIDIA NVENC",
            GpuEncoder::Amf => "AMD AMF",
            GpuEncoder::Qsv => "Intel QuickSync",
            GpuEncoder::VideoToolbox => "Apple VideoToolbox",
            GpuEncoder::Cpu => "CPU (libx264)",
        }
    }

    #[cfg(test)]
    pub fn ffmpeg_codec(self) -> &'static str {
        match self {
            GpuEncoder::Nvenc => "h264_nvenc",
            GpuEncoder::Amf => "h264_amf",
            GpuEncoder::Qsv => "h264_qsv",
            GpuEncoder::VideoToolbox => "h264_videotoolbox",
            GpuEncoder::Cpu => "libx264",
        }
    }

    pub fn ffmpeg_video_only_args(self) -> &'static [&'static str] {
        match self {
            GpuEncoder::Nvenc => &[
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p2",
                "-cq",
                "21",
                "-pix_fmt",
                "yuv420p",
            ],
            GpuEncoder::Amf => &[
                "-c:v",
                "h264_amf",
                "-quality",
                "speed",
                "-rc",
                "cqp",
                "-qp_i",
                "21",
                "-qp_p",
                "21",
                "-pix_fmt",
                "yuv420p",
            ],
            GpuEncoder::Qsv => &[
                "-c:v",
                "h264_qsv",
                "-preset",
                "veryfast",
                "-global_quality",
                "21",
                "-pix_fmt",
                "yuv420p",
            ],
            GpuEncoder::VideoToolbox => &[
                "-c:v",
                "h264_videotoolbox",
                "-b:v",
                "6000k",
                "-pix_fmt",
                "yuv420p",
            ],
            GpuEncoder::Cpu => &[
                "-c:v",
                "libx264",
                "-preset",
                "superfast",
                "-crf",
                "21",
                "-threads",
                "0",
                "-pix_fmt",
                "yuv420p",
            ],
        }
    }

    pub fn ffmpeg_video_args(self) -> &'static [&'static str] {
        match self {
            GpuEncoder::Nvenc => &[
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p2",
                "-cq",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ],
            GpuEncoder::Amf => &[
                "-c:v",
                "h264_amf",
                "-quality",
                "speed",
                "-rc",
                "cqp",
                "-qp_i",
                "21",
                "-qp_p",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ],
            GpuEncoder::Qsv => &[
                "-c:v",
                "h264_qsv",
                "-preset",
                "veryfast",
                "-global_quality",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ],
            GpuEncoder::VideoToolbox => &[
                "-c:v",
                "h264_videotoolbox",
                "-b:v",
                "6000k",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ],
            GpuEncoder::Cpu => &[
                "-c:v",
                "libx264",
                "-preset",
                "superfast",
                "-crf",
                "21",
                "-threads",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ],
        }
    }

    pub fn build_ytdlp_ffmpeg_o_arg(self, vf: Option<&str>) -> Option<String> {
        let filter = vf.map(str::trim).filter(|s| !s.is_empty());
        if filter.is_none() && self == GpuEncoder::Cpu {
            return None;
        }
        let mut parts = Vec::with_capacity(14);
        if let Some(f) = filter {
            parts.push("-vf".to_string());
            parts.push(f.to_string());
        }
        parts.extend(self.ffmpeg_video_args().iter().map(|s| (*s).to_string()));
        Some(format!("ffmpeg_o:{}", parts.join(" ")))
    }

    #[cfg(test)]
    pub fn ffmpeg_output_args(self) -> Option<String> {
        self.build_ytdlp_ffmpeg_o_arg(None)
    }
}

/// Probes working hardware H.264 encoders by encoding a tiny 1-frame synthetic stream via FFmpeg.
pub fn detect_gpu_encoders(ffmpeg_path: &Path) -> Vec<GpuEncoder> {
    #[cfg(target_os = "macos")]
    let candidates: &[GpuEncoder] = &[GpuEncoder::VideoToolbox];
    #[cfg(not(target_os = "macos"))]
    let candidates: &[GpuEncoder] = &[GpuEncoder::Nvenc, GpuEncoder::Amf, GpuEncoder::Qsv];

    let mut detected = Vec::new();

    for &enc in candidates {
        let mut cmd = Command::new(ffmpeg_path);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:d=0.1",
            "-frames:v",
            "1",
        ])
        .args(enc.ffmpeg_video_only_args())
        .args(["-f", "null", "-"]);
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        if let Ok(output) = cmd.output() {
            if output.status.success() {
                detected.push(enc);
            }
        }
    }

    detected
}

/// Resolves the active encoder given the user's preference and detected hardware encoders.
pub fn resolve_video_encoder(
    pref: VideoEncoderPreference,
    available_gpus: &[GpuEncoder],
) -> GpuEncoder {
    match pref {
        VideoEncoderPreference::Auto => {
            for candidate in [
                GpuEncoder::Nvenc,
                GpuEncoder::Amf,
                GpuEncoder::Qsv,
                GpuEncoder::VideoToolbox,
            ] {
                if available_gpus.contains(&candidate) {
                    return candidate;
                }
            }
            GpuEncoder::Cpu
        }
        VideoEncoderPreference::Nvenc => {
            if available_gpus.contains(&GpuEncoder::Nvenc) {
                GpuEncoder::Nvenc
            } else {
                GpuEncoder::Cpu
            }
        }
        VideoEncoderPreference::Amf => {
            if available_gpus.contains(&GpuEncoder::Amf) {
                GpuEncoder::Amf
            } else {
                GpuEncoder::Cpu
            }
        }
        VideoEncoderPreference::Qsv => {
            if available_gpus.contains(&GpuEncoder::Qsv) {
                GpuEncoder::Qsv
            } else {
                GpuEncoder::Cpu
            }
        }
        VideoEncoderPreference::VideoToolbox => {
            if available_gpus.contains(&GpuEncoder::VideoToolbox) {
                GpuEncoder::VideoToolbox
            } else {
                GpuEncoder::Cpu
            }
        }
        VideoEncoderPreference::Cpu => GpuEncoder::Cpu,
    }
}

/// Fast OS-native query returning currently available physical RAM in MiB.
pub fn detect_available_ram_mb() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_ext_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut mem = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_ext_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut mem) };
        if ok != 0 && mem.ull_avail_phys > 0 {
            return mem.ull_avail_phys / (1024 * 1024);
        }
    }
    8192
}

/// Computes how many clip/ratio renders can run simultaneously (1..=4) based on free RAM & encoder.
pub fn compute_adaptive_parallel_render_limit(
    configured_max: u8,
    available_ram_mb: u64,
    encoder: GpuEncoder,
) -> usize {
    let ram_cap: usize = if available_ram_mb < 4096 {
        1
    } else if available_ram_mb < 7680 {
        2
    } else if available_ram_mb < 11_776 {
        3
    } else {
        4
    };

    let cpu_cap = if encoder == GpuEncoder::Cpu {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        (cores / 3).clamp(1, 4)
    } else {
        4
    };

    let safe_auto = ram_cap.min(cpu_cap).clamp(1, 4);
    if configured_max == 0 {
        safe_auto
    } else {
        let manual = (configured_max as usize).clamp(1, 4);
        if available_ram_mb < 3072 {
            1
        } else {
            manual.min(ram_cap.max(1))
        }
    }
}

/// Combined state for all external tools used by Clipper.
#[derive(Debug, Clone, Default)]
pub struct ToolsState {
    pub ytdlp: ToolStatus,
    pub ytdlp_outdated: bool,
    pub ffmpeg: ToolStatus,
    pub ffmpeg_known_bug: bool,
    pub deno: ToolStatus,
    pub whisper: ToolStatus,
    pub whisper_model: ToolStatus,
    pub whisper_model_matches_preset: bool,
}

impl ToolsState {
    pub fn whisper_ready(&self) -> bool {
        self.whisper.found && self.whisper_model.found
    }

    pub fn required_tools_ready(&self) -> bool {
        self.ffmpeg.found && self.ytdlp.found && self.deno.found
    }

    pub fn missing_required_tools(&self) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if !self.ffmpeg.found {
            missing.push("ffmpeg");
        }
        if !self.ytdlp.found {
            missing.push("yt-dlp");
        }
        if !self.deno.found {
            missing.push("deno");
        }
        missing
    }
}

/// Returns `%LOCALAPPDATA%\Clipper\Clipper\data\bin` (or platform equivalent) where managed tools live.
pub fn local_bin_dir() -> PathBuf {
    if let Some(dirs) = ProjectDirs::from("com", "Clipper", "Clipper") {
        return dirs.data_local_dir().join("bin");
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("bin")
}

/// Returns `%LOCALAPPDATA%\Clipper\Clipper\data\models` where managed Whisper GGML models live.
pub fn local_models_dir() -> PathBuf {
    if let Some(dirs) = ProjectDirs::from("com", "Clipper", "Clipper") {
        return dirs.data_local_dir().join("models");
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("models")
}

impl ToolsState {
    /// Detects `yt-dlp`, `ffmpeg`, `deno`, `whisper-cli`, and Whisper GGML model from custom paths, bundled/local folders, and PATH.
    pub fn detect(config: &AppConfig) -> Self {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()));
        let app_bin = local_bin_dir();
        let models_dir = local_models_dir();

        let ytdlp = detect_single(
            "yt-dlp",
            exe_name("yt-dlp"),
            config.custom_ytdlp.as_deref(),
            exe_dir.as_deref(),
            &app_bin,
            None,
            "--version",
        );

        let ffmpeg = detect_single(
            "ffmpeg",
            exe_name("ffmpeg"),
            config.custom_ffmpeg.as_deref(),
            exe_dir.as_deref(),
            &app_bin,
            None,
            "-version",
        );

        let deno_home_candidate = BaseDirs::new()
            .map(|b| b.home_dir().join(".deno").join("bin").join(exe_name("deno")));

        let deno = detect_single(
            "deno",
            exe_name("deno"),
            config.custom_deno.as_deref(),
            exe_dir.as_deref(),
            &app_bin,
            deno_home_candidate.as_deref(),
            "--version",
        );

        let whisper = detect_whisper_cli(
            config.custom_whisper.as_deref(),
            exe_dir.as_deref(),
            &app_bin,
        );
        let (whisper_model, whisper_model_matches_preset) = detect_whisper_model(
            config.custom_whisper_model.as_deref(),
            exe_dir.as_deref(),
            &models_dir,
            config.whisper_model,
        );

        let ytdlp_outdated = is_ytdlp_outdated(&ytdlp);
        let ffmpeg_known_bug = is_ffmpeg_8_1_buggy(&ffmpeg);

        Self {
            ytdlp,
            ytdlp_outdated,
            ffmpeg,
            ffmpeg_known_bug,
            deno,
            whisper,
            whisper_model,
            whisper_model_matches_preset,
        }
    }
}

fn exe_name(base: &str) -> &'static str {
    match (cfg!(windows), base) {
        (true, "yt-dlp") => "yt-dlp.exe",
        (true, "ffmpeg") => "ffmpeg.exe",
        (true, "deno") => "deno.exe",
        (false, "yt-dlp") => "yt-dlp",
        (false, "ffmpeg") => "ffmpeg",
        (false, "deno") => "deno",
        _ => "tool",
    }
}

fn detect_single(
    bin_name: &str,
    exe_file: &str,
    custom_path: Option<&Path>,
    exe_dir: Option<&Path>,
    app_bin: &Path,
    extra_candidate: Option<&Path>,
    version_flag: &str,
) -> ToolStatus {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Some(custom) = custom_path {
        if !custom.as_os_str().is_empty() {
            candidates.push(custom.to_path_buf());
        }
    }
    if let Some(dir) = exe_dir {
        candidates.push(dir.join("bin").join(exe_file));
        candidates.push(dir.join(exe_file));
    }
    candidates.push(app_bin.join(exe_file));
    if let Some(extra) = extra_candidate {
        candidates.push(extra.to_path_buf());
    }
    if let Ok(found_in_path) = which::which(bin_name) {
        candidates.push(found_in_path);
    }

    for candidate in candidates {
        if candidate.is_file() {
            if let Some(version) = query_version(&candidate, version_flag) {
                return ToolStatus {
                    found: true,
                    path: Some(candidate),
                    version: Some(version),
                };
            }
        }
    }

    ToolStatus::default()
}

fn verify_whisper_cli(path: &Path) -> Option<String> {
    let mut cmd = Command::new(path);
    cmd.arg("-h");
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = cmd.output().ok()?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let lower = combined.to_lowercase();
    if output.status.success() || lower.contains("whisper") || lower.contains("usage") {
        Some("whisper.cpp CLI".to_string())
    } else {
        None
    }
}

fn detect_whisper_cli(
    custom_path: Option<&Path>,
    exe_dir: Option<&Path>,
    app_bin: &Path,
) -> ToolStatus {
    let exe_file = if cfg!(windows) {
        "whisper-cli.exe"
    } else {
        "whisper-cli"
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(custom) = custom_path {
        if !custom.as_os_str().is_empty() {
            candidates.push(custom.to_path_buf());
        }
    }
    if let Some(dir) = exe_dir {
        candidates.push(dir.join("bin").join("whisper").join(exe_file));
        candidates.push(dir.join("whisper").join(exe_file));
    }
    candidates.push(app_bin.join("whisper").join(exe_file));
    candidates.push(app_bin.join(exe_file));
    if let Ok(found_in_path) = which::which("whisper-cli") {
        candidates.push(found_in_path);
    }

    for candidate in candidates {
        if candidate.is_file() {
            if let Some(ver) = verify_whisper_cli(&candidate) {
                return ToolStatus {
                    found: true,
                    path: Some(candidate),
                    version: Some(ver),
                };
            }
        }
    }
    ToolStatus::default()
}

fn detect_whisper_model(
    custom_path: Option<&Path>,
    exe_dir: Option<&Path>,
    models_dir: &Path,
    preferred: WhisperModelPreset,
) -> (ToolStatus, bool) {
    if let Some(custom) = custom_path {
        if !custom.as_os_str().is_empty() {
            if let Ok(meta) = std::fs::metadata(custom) {
                if meta.is_file() && meta.len() > 10_000_000 {
                    let mb = (meta.len() as f64) / (1024.0 * 1024.0);
                    return (
                        ToolStatus {
                            found: true,
                            path: Some(custom.to_path_buf()),
                            version: Some(format!("Custom ({mb:.0} MB)")),
                        },
                        true,
                    );
                }
            }
        }
    }

    let check_preset = |preset: WhisperModelPreset| -> Option<ToolStatus> {
        let fname = preset.filename();
        let mut dirs = vec![models_dir.join(fname)];
        if let Some(dir) = exe_dir {
            dirs.push(dir.join("models").join(fname));
        }
        for candidate in dirs {
            if let Ok(meta) = std::fs::metadata(&candidate) {
                if meta.is_file() && meta.len() > preset.min_bytes() {
                    let mb = (meta.len() as f64) / (1024.0 * 1024.0);
                    return Some(ToolStatus {
                        found: true,
                        path: Some(candidate),
                        version: Some(format!("{} ({mb:.0} MB)", preset.short_label())),
                    });
                }
            }
        }
        None
    };

    if let Some(status) = check_preset(preferred) {
        return (status, true);
    }

    // Fallback to any other already-installed preset so user isn't blocked while offering an upgrade
    for &fallback in &WhisperModelPreset::ALL {
        if fallback != preferred {
            if let Some(status) = check_preset(fallback) {
                return (status, false);
            }
        }
    }

    (ToolStatus::default(), false)
}

/// Executes `<path> <flag>` hidden without flashing a console window and extracts the first version line.
pub fn query_version(path: &Path, flag: &str) -> Option<String> {
    let mut cmd = Command::new(path);
    cmd.arg(flag);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first_line = stdout.lines().next()?.trim();
    if first_line.is_empty() {
        None
    } else {
        Some(first_line.to_string())
    }
}

/// Parses a `yt-dlp` release date string (`YYYY.MM.DD` or `YYYY.MM.DD.N`) into days since Unix epoch.
pub fn parse_ytdlp_version_days(version: &str) -> Option<i64> {
    let mut parts = version.trim().split('.');
    let year: i64 = parts.next()?.parse().ok()?;
    let month: u32 = parts.next()?.parse().ok()?;
    let day: u32 = parts.next()?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || year < 1970 {
        return None;
    }
    Some(civil_to_days(year, month, day))
}

/// Converts a Gregorian `(year, month, day)` date to days since 1970-01-01 (Hinnant algorithm).
fn civil_to_days(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = i64::from(month);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Returns `true` when `yt-dlp` is installed and its version date is older than 45 days.
pub fn is_ytdlp_outdated(status: &ToolStatus) -> bool {
    let now_days = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.as_secs() / 86_400) as i64)
        .unwrap_or(0);
    is_ytdlp_outdated_at(status, now_days)
}

fn is_ytdlp_outdated_at(status: &ToolStatus, now_days: i64) -> bool {
    if !status.found {
        return false;
    }
    let Some(ver) = status.version.as_deref() else {
        return false;
    };
    let Some(ver_days) = parse_ytdlp_version_days(ver) else {
        return false;
    };
    now_days - ver_days > YTDLP_OUTDATED_DAYS
}

/// Returns `true` when `ffmpeg` is an 8.1.x build known to hang or emit 1KB corrupt clips on `--download-sections`.
pub fn is_ffmpeg_8_1_buggy(status: &ToolStatus) -> bool {
    if !status.found {
        return false;
    }
    let Some(ver) = status.version.as_deref() else {
        return false;
    };
    let trimmed = ver.trim();
    let token = trimmed
        .strip_prefix("ffmpeg version ")
        .unwrap_or(trimmed)
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_start_matches(['n', 'N']);
    token == "8.1" || token.starts_with("8.1.") || token.starts_with("8.1-")
}

/// Progress update emitted during 1-click tool installation or updates.
#[derive(Debug, Clone)]
pub enum ToolInstallProgress {
    Status(String),
    Percent(f32),
}

/// Shared HTTP client with connection pooling and TLS session reuse across thumbnails, storyboards, and installers.
pub fn shared_http_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
    let res = CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent("Clipper/0.1")
            .pool_max_idle_per_host(4)
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .build()
            .map_err(|e| format!("Gagal membuat koneksi HTTP: {e}"))
    });
    res.as_ref().map_err(|e| e.clone())
}

/// IPv4-only HTTP client for direct YouTube subtitle/timedtext requests (avoids Windows IPv6 curl/reqwest timeouts).
pub fn ipv4_http_client() -> Result<&'static reqwest::Client, String> {
    static IPV4_CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
    let res = IPV4_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
            .local_address(std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED))
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(15))
            .pool_max_idle_per_host(4)
            .build()
            .map_err(|e| format!("Gagal membuat koneksi HTTP IPv4: {e}"))
    });
    res.as_ref().map_err(|e| e.clone())
}

/// High-concurrency IPv4 HTTP/1.1 client for Prism-style segmented multi-connection video downloads.
/// Forces HTTP/1.1 so each worker uses its own dedicated TCP socket rather than multiplexing over one HTTP/2 socket.
pub fn fast_download_http_client() -> Result<&'static reqwest::Client, String> {
    static FAST_CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
    let res = FAST_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
            .local_address(std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED))
            .http1_only()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(45))
            .pool_max_idle_per_host(16)
            .tcp_nodelay(true)
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .build()
            .map_err(|e| format!("Gagal membuat koneksi HTTP cepat: {e}"))
    });
    res.as_ref().map_err(|e| e.clone())
}

/// Selects the best Windows x64 CPU zip asset URL from `ggml-org/whisper.cpp` releases JSON,
/// skipping source-only tags that have no prebuilt binaries.
pub fn pick_whisper_windows_asset_url(releases_json: &serde_json::Value) -> Option<String> {
    let releases = releases_json.as_array()?;
    for rel in releases {
        let Some(assets) = rel.get("assets").and_then(|v| v.as_array()) else {
            continue;
        };
        let mut best_tier1: Option<String> = None;
        let mut best_tier2: Option<String> = None;
        let mut best_tier3: Option<String> = None;

        for asset in assets {
            let Some(name) = asset.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(url) = asset.get("browser_download_url").and_then(|v| v.as_str()) else {
                continue;
            };
            if url.is_empty() {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            if !lower.ends_with(".zip") {
                continue;
            }
            if lower == "whisper-bin-x64.zip" {
                best_tier1 = Some(url.to_string());
                break;
            }
            let is_gpu_or_arm = lower.contains("cublas")
                || lower.contains("cuda")
                || lower.contains("hipblas")
                || lower.contains("opencl")
                || lower.contains("vulkan")
                || lower.contains("arm");
            if (lower.contains("bin") || lower.contains("win"))
                && lower.contains("x64")
                && !is_gpu_or_arm
                && best_tier2.is_none()
            {
                best_tier2 = Some(url.to_string());
            } else if lower.contains("whisper") && lower.contains("x64") && best_tier3.is_none() {
                best_tier3 = Some(url.to_string());
            }
        }

        if let Some(found) = best_tier1.or(best_tier2).or(best_tier3) {
            return Some(found);
        }
    }
    None
}

async fn resolve_whisper_windows_zip_candidates() -> Vec<String> {
    let mut urls: Vec<String> = Vec::new();
    if let Ok(client) = shared_http_client() {
        if let Ok(resp) = client
            .get(WHISPER_RELEASES_API_URL)
            .header("Accept", "application/vnd.github+json")
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(json) = resp.json::<serde_json::Value>().await {
                    if let Some(found) = pick_whisper_windows_asset_url(&json) {
                        urls.push(found);
                    }
                }
            }
        }
    }
    for &fb in WHISPER_FALLBACK_ZIP_URLS {
        if !urls.iter().any(|u| u == fb) {
            urls.push(fb.to_string());
        }
    }
    urls
}

async fn download_to_temp_file_with_progress(
    url: &str,
    tool_label: &str,
    dest_tmp_path: &Path,
    progress_tx: &mpsc::UnboundedSender<ToolInstallProgress>,
) -> Result<u64, String> {
    download_to_temp_file_with_range(url, tool_label, dest_tmp_path, progress_tx, 0.0, 100.0).await
}

async fn download_to_temp_file_with_range(
    url: &str,
    tool_label: &str,
    dest_tmp_path: &Path,
    progress_tx: &mpsc::UnboundedSender<ToolInstallProgress>,
    pct_start: f32,
    pct_end: f32,
) -> Result<u64, String> {
    let _ = progress_tx.send(ToolInstallProgress::Status(format!(
        "Menghubungi server resmi {tool_label}..."
    )));

    let client = shared_http_client()?;
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("Gagal mengunduh {tool_label}: {e}"))?;

    if !response.status().is_success() {
        return Err(format!(
            "Server {tool_label} mengembalikan status error: {}",
            response.status()
        ));
    }

    if let Some(parent) = dest_tmp_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Gagal membuat folder {}: {e}", parent.display()))?;
    }

    let file = std::fs::File::create(dest_tmp_path)
        .map_err(|e| format!("Gagal membuat file sementara {tool_label}: {e}"))?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);

    let total_size = response.content_length();
    let mut downloaded: u64 = 0;
    let mut stream = response.bytes_stream();

    let _ = progress_tx.send(ToolInstallProgress::Status(format!(
        "Mengunduh {tool_label} untuk Windows..."
    )));

    while let Some(chunk_res) = stream.next().await {
        let chunk = match chunk_res {
            Ok(c) => c,
            Err(e) => {
                drop(writer);
                let _ = std::fs::remove_file(dest_tmp_path);
                return Err(format!("Koneksi terputus saat mengunduh {tool_label}: {e}"));
            }
        };
        if let Err(e) = writer.write_all(&chunk) {
            drop(writer);
            let _ = std::fs::remove_file(dest_tmp_path);
            return Err(format!("Gagal menulis file {tool_label}: {e}"));
        }
        downloaded += chunk.len() as u64;
        if let Some(total) = total_size {
            if total > 0 {
                let frac = (downloaded as f64 / total as f64).clamp(0.0, 1.0) as f32;
                let pct = pct_start + (pct_end - pct_start) * frac;
                let _ = progress_tx.send(ToolInstallProgress::Percent(pct));
            }
        }
    }

    if let Err(e) = writer.flush().and_then(|_| writer.get_ref().sync_all()) {
        let _ = std::fs::remove_file(dest_tmp_path);
        return Err(format!("Gagal menyimpan file {tool_label} ke disk: {e}"));
    }

    Ok(downloaded)
}

/// Downloads the official Windows Deno release zip to disk, extracts `deno.exe` to
/// `%LOCALAPPDATA%\Clipper\Clipper\data\bin\deno.exe`, and verifies it by running `deno.exe --version`.
pub async fn install_deno(
    progress_tx: mpsc::UnboundedSender<ToolInstallProgress>,
) -> Result<PathBuf, String> {
    if !cfg!(windows) {
        return Err("Pemasangan Deno otomatis saat ini khusus untuk Windows.".to_string());
    }

    let bin_dir = local_bin_dir();
    let zip_tmp = bin_dir.join("deno.zip.tmp");
    let target_exe = bin_dir.join("deno.exe");

    download_to_temp_file_with_progress(DENO_WINDOWS_ZIP_URL, "Deno", &zip_tmp, &progress_tx)
        .await?;

    let _ = progress_tx.send(ToolInstallProgress::Status(
        "Mengekstrak deno.exe...".to_string(),
    ));

    let zip_clone = zip_tmp.clone();
    let target_clone = target_exe.clone();
    let extract_res = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let file = std::fs::File::open(&zip_clone)
            .map_err(|e| format!("Gagal membuka arsip Deno: {e}"))?;
        let mut archive =
            zip::ZipArchive::new(file).map_err(|e| format!("Arsip zip Deno rusak: {e}"))?;
        extract_zip_entry_to_bin(&mut archive, "deno.exe", &target_clone)
    })
    .await
    .map_err(|e| format!("Task ekstrak gagal: {e}"))?;
    let _ = std::fs::remove_file(&zip_tmp);
    extract_res?;

    let _ = progress_tx.send(ToolInstallProgress::Status(
        "Memverifikasi deno.exe...".to_string(),
    ));

    let verify = query_version(&target_exe, "--version");
    if verify.is_none() {
        return Err("deno.exe berhasil diekstrak tetapi gagal dijalankan.".to_string());
    }

    Ok(target_exe)
}

/// Downloads the latest official Windows `yt-dlp.exe` directly to disk at
/// `%LOCALAPPDATA%\Clipper\Clipper\data\bin\yt-dlp.exe`, replacing any older managed copy.
pub async fn install_or_update_ytdlp(
    progress_tx: mpsc::UnboundedSender<ToolInstallProgress>,
) -> Result<PathBuf, String> {
    if !cfg!(windows) {
        return Err("Update yt-dlp otomatis saat ini khusus untuk Windows.".to_string());
    }

    let bin_dir = local_bin_dir();
    let tmp_exe = bin_dir.join("yt-dlp.exe.tmp");
    let target_exe = bin_dir.join("yt-dlp.exe");

    let downloaded = download_to_temp_file_with_progress(
        YTDLP_WINDOWS_EXE_URL,
        "yt-dlp",
        &tmp_exe,
        &progress_tx,
    )
    .await?;

    if downloaded == 0 {
        let _ = std::fs::remove_file(&tmp_exe);
        return Err("File yt-dlp.exe yang diunduh kosong.".to_string());
    }

    let _ = progress_tx.send(ToolInstallProgress::Status(
        "Menyimpan yt-dlp.exe terbaru...".to_string(),
    ));

    let tmp_clone = tmp_exe.clone();
    let target_clone = target_exe.clone();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        if target_clone.exists() {
            std::fs::remove_file(&target_clone)
                .map_err(|e| format!("Gagal mengganti yt-dlp.exe lama: {e}"))?;
        }
        std::fs::rename(&tmp_clone, &target_clone)
            .map_err(|e| format!("Gagal memindahkan yt-dlp.exe: {e}"))?;
        Ok(())
    })
    .await
    .map_err(|e| format!("Task penyimpanan yt-dlp gagal: {e}"))??;

    let _ = progress_tx.send(ToolInstallProgress::Status(
        "Memverifikasi yt-dlp.exe...".to_string(),
    ));

    if query_version(&target_exe, "--version").is_none() {
        return Err("yt-dlp.exe berhasil diunduh tetapi gagal dijalankan.".to_string());
    }

    Ok(target_exe)
}

/// Finds a zip entry matching `target_file` (case-insensitive), whether at root or nested under subfolders.
pub fn find_zip_entry_name(names: &[String], target_file: &str) -> Option<String> {
    let target_lower = target_file.to_lowercase();
    let slash_suffix = format!("/{target_lower}");
    let backslash_suffix = format!("\\{target_lower}");
    names
        .iter()
        .find(|n| {
            let nl = n.to_lowercase();
            nl == target_lower || nl.ends_with(&slash_suffix) || nl.ends_with(&backslash_suffix)
        })
        .cloned()
}

fn extract_zip_entry_to_bin(
    archive: &mut zip::ZipArchive<std::fs::File>,
    entry_name: &str,
    dest_path: &Path,
) -> Result<(), String> {
    let tmp_path = dest_path.with_extension("exe.tmp");
    {
        let mut entry = archive
            .by_name(entry_name)
            .map_err(|e| format!("Gagal membaca {entry_name} di arsip: {e}"))?;
        let out_file = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("Gagal membuat file sementara {}: {e}", tmp_path.display()))?;
        let mut out = BufWriter::with_capacity(64 * 1024, out_file);
        std::io::copy(&mut entry, &mut out)
            .map_err(|e| format!("Gagal mengekstrak {entry_name}: {e}"))?;
        out.flush()
            .and_then(|_| out.get_ref().sync_all())
            .map_err(|e| format!("Gagal menyimpan {entry_name} ke disk: {e}"))?;
    }
    if dest_path.exists() {
        std::fs::remove_file(dest_path)
            .map_err(|e| format!("Gagal mengganti {}: {e}", dest_path.display()))?;
    }
    std::fs::rename(&tmp_path, dest_path)
        .map_err(|e| format!("Gagal memindahkan {}: {e}", dest_path.display()))?;
    Ok(())
}

/// Downloads the official Windows FFmpeg essentials zip directly to disk, extracts `ffmpeg.exe`
/// (and `ffprobe.exe` if present) into `%LOCALAPPDATA%\Clipper\Clipper\data\bin\`, and verifies it.
pub async fn install_ffmpeg(
    progress_tx: mpsc::UnboundedSender<ToolInstallProgress>,
) -> Result<PathBuf, String> {
    if !cfg!(windows) {
        return Err("Pemasangan FFmpeg otomatis saat ini khusus untuk Windows.".to_string());
    }

    let bin_dir = local_bin_dir();
    let zip_tmp = bin_dir.join("ffmpeg.zip.tmp");
    let target_ffmpeg = bin_dir.join("ffmpeg.exe");
    let target_ffprobe = bin_dir.join("ffprobe.exe");

    if let Err(primary_err) = download_to_temp_file_with_progress(
        FFMPEG_STABLE_ZIP_URL,
        "FFmpeg 8.0.1 Stabil",
        &zip_tmp,
        &progress_tx,
    )
    .await
    {
        let _ = std::fs::remove_file(&zip_tmp);
        let _ = progress_tx.send(ToolInstallProgress::Status(format!(
            "Mirror 8.0.1 gagal ({primary_err}), mencoba server cadangan..."
        )));
        download_to_temp_file_with_progress(
            FFMPEG_FALLBACK_ZIP_URL,
            "FFmpeg",
            &zip_tmp,
            &progress_tx,
        )
        .await?;
    }

    let _ = progress_tx.send(ToolInstallProgress::Status(
        "Mengekstrak ffmpeg.exe...".to_string(),
    ));

    let zip_clone = zip_tmp.clone();
    let ffmpeg_clone = target_ffmpeg.clone();
    let extract_res = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let file = std::fs::File::open(&zip_clone)
            .map_err(|e| format!("Gagal membuka arsip FFmpeg: {e}"))?;
        let mut archive =
            zip::ZipArchive::new(file).map_err(|e| format!("Arsip zip FFmpeg rusak: {e}"))?;

        let names: Vec<String> = archive.file_names().map(|s| s.to_string()).collect();
        let ffmpeg_entry = find_zip_entry_name(&names, "ffmpeg.exe")
            .ok_or_else(|| "File ffmpeg.exe tidak ditemukan di dalam arsip.".to_string())?;
        extract_zip_entry_to_bin(&mut archive, &ffmpeg_entry, &ffmpeg_clone)?;

        if let Some(ffprobe_entry) = find_zip_entry_name(&names, "ffprobe.exe") {
            let _ = extract_zip_entry_to_bin(&mut archive, &ffprobe_entry, &target_ffprobe);
        }
        Ok(())
    })
    .await
    .map_err(|e| format!("Task ekstrak FFmpeg gagal: {e}"))?;
    let _ = std::fs::remove_file(&zip_tmp);
    extract_res?;

    let _ = progress_tx.send(ToolInstallProgress::Status(
        "Memverifikasi ffmpeg.exe...".to_string(),
    ));

    if query_version(&target_ffmpeg, "-version").is_none() {
        return Err("ffmpeg.exe berhasil diekstrak tetapi gagal dijalankan.".to_string());
    }

    Ok(target_ffmpeg)
}

/// Downloads `whisper.cpp` Windows x64 binaries (`whisper-cli.exe` + required DLLs) if missing,
/// and downloads the chosen `WhisperModelPreset` GGML model for offline AI Auto Caption (CapCut style).
pub async fn install_whisper_ai(
    preset: WhisperModelPreset,
    progress_tx: mpsc::UnboundedSender<ToolInstallProgress>,
) -> Result<(PathBuf, PathBuf), String> {
    if !cfg!(windows) {
        return Err("Pemasangan AI Caption otomatis saat ini khusus untuk Windows.".to_string());
    }

    let whisper_dir = local_bin_dir().join("whisper");
    let models_dir = local_models_dir();
    std::fs::create_dir_all(&whisper_dir)
        .map_err(|e| format!("Gagal membuat folder Whisper: {e}"))?;
    std::fs::create_dir_all(&models_dir)
        .map_err(|e| format!("Gagal membuat folder model Whisper: {e}"))?;

    let target_exe = whisper_dir.join("whisper-cli.exe");
    let target_model = models_dir.join(preset.filename());
    let need_cli = !target_exe.is_file() || verify_whisper_cli(&target_exe).is_none();

    // Step 1 (0-25%): Binary & DLLs only if missing/invalid
    if need_cli {
        let zip_tmp = whisper_dir.join("whisper.zip.tmp");
        let _ = progress_tx.send(ToolInstallProgress::Status(
            "Mencari rilis terbaru whisper.cpp untuk Windows...".to_string(),
        ));
        let candidates = resolve_whisper_windows_zip_candidates().await;
        let mut last_err = String::from("Tidak ada URL rilis Whisper AI yang valid.");
        let mut downloaded_ok = false;

        for (idx, cand_url) in candidates.iter().enumerate() {
            let label = if idx == 0 {
                "Whisper AI CLI".to_string()
            } else {
                format!("Whisper AI CLI (cadangan {idx})")
            };
            match download_to_temp_file_with_range(
                cand_url,
                &label,
                &zip_tmp,
                &progress_tx,
                0.0,
                25.0,
            )
            .await
            {
                Ok(_) => {
                    downloaded_ok = true;
                    break;
                }
                Err(e) => {
                    last_err = e;
                    let _ = std::fs::remove_file(&zip_tmp);
                }
            }
        }

        if !downloaded_ok {
            return Err(last_err);
        }

        let _ = progress_tx.send(ToolInstallProgress::Status(
            "Mengekstrak whisper-cli.exe & DLL...".to_string(),
        ));

        let zip_clone = zip_tmp.clone();
        let dir_clone = whisper_dir.clone();
        let extract_res = tokio::task::spawn_blocking(move || -> Result<(), String> {
            let file = std::fs::File::open(&zip_clone)
                .map_err(|e| format!("Gagal membuka arsip Whisper: {e}"))?;
            let mut archive =
                zip::ZipArchive::new(file).map_err(|e| format!("Arsip zip Whisper rusak: {e}"))?;
            let names: Vec<String> = archive.file_names().map(|s| s.to_string()).collect();

            for entry_name in names {
                let lower = entry_name.to_ascii_lowercase();
                if lower.ends_with(".exe") || lower.ends_with(".dll") {
                    let fname = Path::new(&entry_name)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(str::to_string);
                    if let Some(base_name) = fname {
                        let dest = dir_clone.join(&base_name);
                        extract_zip_entry_to_bin(&mut archive, &entry_name, &dest)?;
                    }
                }
            }
            Ok(())
        })
        .await
        .map_err(|e| format!("Task ekstrak Whisper gagal: {e}"))?;
        let _ = std::fs::remove_file(&zip_tmp);
        extract_res?;

        if !target_exe.is_file() {
            let legacy_main = whisper_dir.join("main.exe");
            if legacy_main.is_file() {
                let _ = std::fs::copy(&legacy_main, &target_exe);
            }
        }
    }

    let model_pct_start = if need_cli { 25.0 } else { 0.0 };
    let _ = progress_tx.send(ToolInstallProgress::Percent(model_pct_start));

    // Step 2: Chosen GGML model (Large-v3-Turbo, Small, or Base)
    let model_ok = std::fs::metadata(&target_model)
        .map(|m| m.is_file() && m.len() > preset.min_bytes())
        .unwrap_or(false);
    if !model_ok {
        let model_tmp = models_dir.join(format!("{}.tmp", preset.filename()));
        let downloaded = download_to_temp_file_with_range(
            preset.url(),
            preset.label(),
            &model_tmp,
            &progress_tx,
            model_pct_start,
            98.0,
        )
        .await?;

        if downloaded <= preset.min_bytes() {
            let _ = std::fs::remove_file(&model_tmp);
            return Err("File model Whisper yang diunduh tidak lengkap.".to_string());
        }

        let _ = progress_tx.send(ToolInstallProgress::Status(
            "Menyimpan model AI ke disk...".to_string(),
        ));
        let tmp_clone = model_tmp.clone();
        let target_clone = target_model.clone();
        tokio::task::spawn_blocking(move || -> Result<(), String> {
            if target_clone.exists() {
                std::fs::remove_file(&target_clone)
                    .map_err(|e| format!("Gagal mengganti model lama: {e}"))?;
            }
            std::fs::rename(&tmp_clone, &target_clone)
                .map_err(|e| format!("Gagal memindahkan model Whisper: {e}"))?;
            Ok(())
        })
        .await
        .map_err(|e| format!("Task simpan model gagal: {e}"))??;
    }

    let _ = progress_tx.send(ToolInstallProgress::Status(
        "Memverifikasi whisper-cli.exe...".to_string(),
    ));
    if verify_whisper_cli(&target_exe).is_none() {
        return Err("whisper-cli.exe berhasil diekstrak tetapi gagal dijalankan.".to_string());
    }
    let _ = progress_tx.send(ToolInstallProgress::Percent(100.0));

    Ok((target_exe, target_model))
}

/// Opens a file with the OS default media player/viewer.
pub fn open_file_default(path: &Path) -> Result<(), String> {
    if !path.exists() {
        return Err("File tidak ditemukan lagi di disk.".to_string());
    }

    #[cfg(windows)]
    {
        Command::new("explorer.exe")
            .arg(path)
            .spawn()
            .map_err(|e| format!("Gagal membuka file: {e}"))?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(path)
            .spawn()
            .map_err(|e| format!("Gagal membuka file: {e}"))?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(path)
            .spawn()
            .map_err(|e| format!("Gagal membuka file: {e}"))?;
    }
    Ok(())
}

/// Opens the OS file explorer with the given file highlighted (`explorer.exe /select,"..."` on Windows).
pub fn reveal_file_in_explorer(path: &Path) {
    #[cfg(windows)]
    {
        if path.exists() {
            let _ = Command::new("explorer.exe")
                .raw_arg(format!("/select,\"{}\"", path.display()))
                .spawn();
            return;
        }
    }
    if let Some(parent) = path.parent() {
        open_folder_in_explorer(parent);
    }
}

/// Deletes a file from disk, returning a friendly Indonesian error if deletion fails.
pub fn delete_file(path: &Path) -> Result<(), String> {
    std::fs::remove_file(path).map_err(|e| {
        format!(
            "Gagal menghapus \"{}\": {e}. Pastikan file tidak sedang diputar.",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("file")
        )
    })
}

/// Opens a directory in the OS file explorer (`explorer.exe` on Windows).
pub fn open_folder_in_explorer(path: &Path) {
    let target = if path.exists() {
        path.to_path_buf()
    } else {
        let _ = std::fs::create_dir_all(path);
        path.to_path_buf()
    };

    #[cfg(windows)]
    {
        let _ = Command::new("explorer.exe").arg(&target).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(&target).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open").arg(&target).spawn();
    }
}

/// Resolves the output directory for a job, appending a sanitized video subfolder when enabled.
pub fn resolve_job_output_dir(
    base_dir: &Path,
    video_title: &str,
    subfolder_per_video: bool,
) -> PathBuf {
    if subfolder_per_video {
        base_dir.join(crate::time_utils::sanitize_filename(video_title))
    } else {
        base_dir.to_path_buf()
    }
}

/// Finds `ffprobe` beside `ffmpeg`, inside local bin dir, or on system PATH.
pub fn find_ffprobe_path(ffmpeg_path: Option<&Path>) -> Option<PathBuf> {
    let bin = if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" };
    if let Some(ff) = ffmpeg_path {
        if let Some(dir) = ff.parent() {
            let sibling = dir.join(bin);
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    let local = local_bin_dir().join(bin);
    if local.is_file() {
        return Some(local);
    }
    which::which("ffprobe").ok()
}

/// Plays a subtle system notification sound when a download or queue completes.
pub fn play_completion_sound() {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        extern "system" {
            fn MessageBeep(u_type: u32) -> i32;
        }
        unsafe {
            let _ = MessageBeep(0x0000_0040);
        }
    }
}

/// Detected status of Clipper's Windows Start Menu & Desktop shortcuts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WindowsShortcutStatus {
    pub start_menu_path: Option<PathBuf>,
    pub start_menu_installed: bool,
    pub desktop_path: Option<PathBuf>,
    pub desktop_installed: bool,
    pub current_exe: Option<PathBuf>,
    pub is_temporary_or_dev_exe: bool,
}

/// Action requested for managing Windows shortcuts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowsShortcutAction {
    InstallStartMenu,
    RemoveStartMenu,
    InstallDesktop,
    RemoveDesktop,
}

/// Returns `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Clipper.lnk` on Windows.
pub fn start_menu_shortcut_path() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("APPDATA").map(|appdata| {
            PathBuf::from(appdata)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs")
                .join("Clipper.lnk")
        })
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Returns the user's `Desktop\Clipper.lnk` path on Windows.
pub fn desktop_shortcut_path() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        directories::UserDirs::new()
            .and_then(|u| u.desktop_dir().map(|d| d.join("Clipper.lnk")))
            .or_else(|| {
                std::env::var_os("USERPROFILE")
                    .map(|p| PathBuf::from(p).join("Desktop").join("Clipper.lnk"))
            })
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Returns true when the executable resides inside a temporary, Downloads, or Cargo build folder.
pub fn is_temporary_or_dev_exe_path(path: &Path) -> bool {
    let norm = path.to_string_lossy().to_ascii_lowercase().replace('/', "\\");
    norm.contains("\\downloads\\")
        || norm.contains("\\temp\\")
        || norm.contains("\\tmp\\")
        || norm.contains("\\target\\debug\\")
        || norm.contains("\\target\\release\\")
}

/// Inspects Start Menu & Desktop shortcuts along with the running executable path.
pub fn detect_windows_shortcuts() -> WindowsShortcutStatus {
    let start_menu_path = start_menu_shortcut_path();
    let start_menu_installed = start_menu_path.as_ref().is_some_and(|p| p.is_file());
    let desktop_path = desktop_shortcut_path();
    let desktop_installed = desktop_path.as_ref().is_some_and(|p| p.is_file());
    let current_exe = std::env::current_exe().ok();
    let is_temporary_or_dev_exe = current_exe
        .as_deref()
        .is_some_and(is_temporary_or_dev_exe_path);

    WindowsShortcutStatus {
        start_menu_path,
        start_menu_installed,
        desktop_path,
        desktop_installed,
        current_exe,
        is_temporary_or_dev_exe,
    }
}

/// Creates or overwrites a Windows `.lnk` shortcut via `WScript.Shell` using env-var parameters.
pub fn create_windows_shortcut(lnk_path: &Path, target_exe: &Path) -> Result<PathBuf, String> {
    #[cfg(windows)]
    {
        if !target_exe.is_file() {
            return Err(format!(
                "File aplikasi tidak ditemukan di \"{}\".",
                target_exe.display()
            ));
        }
        if let Some(parent) = lnk_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Gagal menyiapkan folder shortcut \"{}\": {e}",
                    parent.display()
                )
            })?;
        }
        let work_dir = target_exe.parent().unwrap_or_else(|| Path::new("."));
        let script = "$ws = New-Object -ComObject WScript.Shell; \
                      $sc = $ws.CreateShortcut($env:CLIPPER_LNK_PATH); \
                      $sc.TargetPath = $env:CLIPPER_EXE_PATH; \
                      $sc.WorkingDirectory = $env:CLIPPER_WORK_DIR; \
                      $sc.IconLocation = ($env:CLIPPER_EXE_PATH + ',0'); \
                      $sc.Description = 'Clipper - Studio Potong Video YouTube & Lokal'; \
                      $sc.Save()";

        let mut cmd = Command::new("powershell.exe");
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-WindowStyle",
            "Hidden",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ]);
        cmd.env("CLIPPER_LNK_PATH", lnk_path.as_os_str());
        cmd.env("CLIPPER_EXE_PATH", target_exe.as_os_str());
        cmd.env("CLIPPER_WORK_DIR", work_dir.as_os_str());

        let output = cmd
            .output()
            .map_err(|e| format!("Gagal menjalankan PowerShell untuk membuat shortcut: {e}"))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let detail = if stderr.is_empty() {
                format!("kode keluar {}", output.status)
            } else {
                stderr.chars().take(220).collect()
            };
            return Err(format!("Gagal membuat shortcut Windows: {detail}"));
        }
        if !lnk_path.is_file() {
            return Err(format!(
                "Shortcut gagal tersimpan di \"{}\".",
                lnk_path.display()
            ));
        }
        Ok(lnk_path.to_path_buf())
    }
    #[cfg(not(windows))]
    {
        let _ = (lnk_path, target_exe);
        Err("Fitur shortcut Windows hanya tersedia di Windows.".to_string())
    }
}

/// Removes an existing `.lnk` shortcut if present.
pub fn remove_windows_shortcut(lnk_path: &Path) -> Result<(), String> {
    if lnk_path.exists() {
        std::fs::remove_file(lnk_path).map_err(|e| {
            format!(
                "Gagal menghapus shortcut \"{}\": {e}",
                lnk_path.display()
            )
        })?;
    }
    Ok(())
}

/// Executes a Start Menu or Desktop shortcut action and returns the refreshed status.
pub fn run_windows_shortcut_action(
    action: WindowsShortcutAction,
) -> (WindowsShortcutStatus, Result<String, String>) {
    let result = match action {
        WindowsShortcutAction::InstallStartMenu => match (
            start_menu_shortcut_path(),
            std::env::current_exe().map_err(|e| format!("Gagal mendeteksi lokasi exe: {e}")),
        ) {
            (Some(lnk), Ok(exe)) => create_windows_shortcut(&lnk, &exe).map(|_| {
                "✓ Clipper berhasil ditambahkan ke Start Menu! Tekan tombol Windows lalu ketik \"Clipper\"."
                    .to_string()
            }),
            (None, _) => Err("Folder Start Menu (%APPDATA%) tidak ditemukan.".to_string()),
            (_, Err(e)) => Err(e),
        },
        WindowsShortcutAction::RemoveStartMenu => match start_menu_shortcut_path() {
            Some(lnk) => remove_windows_shortcut(&lnk)
                .map(|_| "✓ Shortcut Clipper di Start Menu telah dihapus.".to_string()),
            None => Err("Folder Start Menu (%APPDATA%) tidak ditemukan.".to_string()),
        },
        WindowsShortcutAction::InstallDesktop => match (
            desktop_shortcut_path(),
            std::env::current_exe().map_err(|e| format!("Gagal mendeteksi lokasi exe: {e}")),
        ) {
            (Some(lnk), Ok(exe)) => create_windows_shortcut(&lnk, &exe)
                .map(|_| "✓ Shortcut Clipper berhasil dibuat di Desktop.".to_string()),
            (None, _) => Err("Folder Desktop pengguna tidak ditemukan.".to_string()),
            (_, Err(e)) => Err(e),
        },
        WindowsShortcutAction::RemoveDesktop => match desktop_shortcut_path() {
            Some(lnk) => remove_windows_shortcut(&lnk)
                .map(|_| "✓ Shortcut Clipper di Desktop telah dihapus.".to_string()),
            None => Err("Folder Desktop pengguna tidak ditemukan.".to_string()),
        },
    };
    (detect_windows_shortcuts(), result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tools_detect_runs_cleanly() {
        let cfg = AppConfig::default();
        let state = ToolsState::detect(&cfg);
        // Must work cleanly on machines with or without external tools installed (e.g. CI runners).
        for status in [
            &state.ytdlp,
            &state.ffmpeg,
            &state.deno,
            &state.whisper,
            &state.whisper_model,
        ] {
            if status.found {
                let path = status
                    .path
                    .as_ref()
                    .expect("detected tool should have a path");
                assert!(path.is_file(), "detected tool path should exist: {:?}", path);
                assert!(status.version.is_some(), "detected tool should report a version/label");
            } else {
                assert!(status.path.is_none());
                assert!(status.version.is_none());
            }
        }
        assert_eq!(
            state.whisper_ready(),
            state.whisper.found && state.whisper_model.found
        );
    }

    #[test]
    fn test_parse_ytdlp_version_days_and_outdated() {
        let march_days = parse_ytdlp_version_days("2026.03.17").unwrap();
        let dec_days = parse_ytdlp_version_days("2026.12.06").unwrap();
        assert!(dec_days - march_days > 250);
        assert_eq!(parse_ytdlp_version_days("2026.12.06.1"), Some(dec_days));
        assert_eq!(parse_ytdlp_version_days("invalid"), None);

        let old_status = ToolStatus {
            found: true,
            path: None,
            version: Some("2026.03.17".to_string()),
        };
        let fresh_status = ToolStatus {
            found: true,
            path: None,
            version: Some("2026.12.06".to_string()),
        };
        let dec_07_days = parse_ytdlp_version_days("2026.12.07").unwrap();
        assert!(is_ytdlp_outdated_at(&old_status, dec_07_days));
        assert!(!is_ytdlp_outdated_at(&fresh_status, dec_07_days));
    }

    #[test]
    fn test_find_zip_entry_name() {
        let names = vec![
            "ffmpeg-8.0.1-essentials_build/".to_string(),
            "ffmpeg-8.0.1-essentials_build/bin/ffmpeg.exe".to_string(),
            "ffmpeg-8.0.1-essentials_build/bin/ffprobe.exe".to_string(),
        ];
        assert_eq!(
            find_zip_entry_name(&names, "ffmpeg.exe").as_deref(),
            Some("ffmpeg-8.0.1-essentials_build/bin/ffmpeg.exe")
        );
        assert_eq!(
            find_zip_entry_name(&names, "FFPROBE.EXE").as_deref(),
            Some("ffmpeg-8.0.1-essentials_build/bin/ffprobe.exe")
        );
        assert_eq!(find_zip_entry_name(&names, "missing.exe"), None);
    }

    #[test]
    fn test_resolve_video_encoder() {
        assert_eq!(
            resolve_video_encoder(VideoEncoderPreference::Auto, &[]),
            GpuEncoder::Cpu
        );
        assert_eq!(
            resolve_video_encoder(VideoEncoderPreference::Auto, &[GpuEncoder::Nvenc]),
            GpuEncoder::Nvenc
        );
        assert_eq!(
            resolve_video_encoder(
                VideoEncoderPreference::Auto,
                &[GpuEncoder::Amf, GpuEncoder::Qsv]
            ),
            GpuEncoder::Amf
        );
        assert_eq!(
            resolve_video_encoder(VideoEncoderPreference::Nvenc, &[GpuEncoder::Nvenc]),
            GpuEncoder::Nvenc
        );
        assert_eq!(
            resolve_video_encoder(VideoEncoderPreference::Amf, &[GpuEncoder::Nvenc]),
            GpuEncoder::Cpu
        );
        assert_eq!(
            resolve_video_encoder(VideoEncoderPreference::Qsv, &[GpuEncoder::Qsv]),
            GpuEncoder::Qsv
        );
        assert_eq!(
            resolve_video_encoder(VideoEncoderPreference::Cpu, &[GpuEncoder::Nvenc]),
            GpuEncoder::Cpu
        );
    }

    #[test]
    fn test_gpu_encoder_ffmpeg_args() {
        assert!(GpuEncoder::Nvenc
            .ffmpeg_output_args()
            .is_some_and(|s| s.starts_with("ffmpeg_o:") && s.contains("h264_nvenc")));
        assert!(GpuEncoder::Amf
            .ffmpeg_output_args()
            .is_some_and(|s| s.starts_with("ffmpeg_o:") && s.contains("h264_amf")));
        assert!(GpuEncoder::Qsv
            .ffmpeg_output_args()
            .is_some_and(|s| s.starts_with("ffmpeg_o:") && s.contains("h264_qsv")));
        assert_eq!(GpuEncoder::Cpu.ffmpeg_output_args(), None);

        assert!(GpuEncoder::Nvenc
            .ffmpeg_video_only_args()
            .contains(&"p2"));
        assert!(GpuEncoder::Amf
            .ffmpeg_video_only_args()
            .contains(&"speed"));
        assert!(GpuEncoder::Qsv
            .ffmpeg_video_only_args()
            .contains(&"veryfast"));
        assert!(GpuEncoder::Cpu
            .ffmpeg_video_only_args()
            .contains(&"superfast"));

        for enc in [
            GpuEncoder::Nvenc,
            GpuEncoder::Amf,
            GpuEncoder::Qsv,
            GpuEncoder::Cpu,
        ] {
            let vo = enc.ffmpeg_video_only_args();
            assert!(vo.contains(&enc.ffmpeg_codec()));
            assert!(vo.contains(&"yuv420p"));
            assert!(!vo.contains(&"-c:a"));
        }
    }

    #[test]
    fn test_is_ffmpeg_8_1_buggy() {
        let ver = |v: &str| ToolStatus {
            found: true,
            path: None,
            version: Some(v.to_string()),
        };
        assert!(is_ffmpeg_8_1_buggy(&ver(
            "ffmpeg version 8.1-essentials_build-www.gyan.dev"
        )));
        assert!(is_ffmpeg_8_1_buggy(&ver("ffmpeg version 8.1.1-full_build")));
        assert!(is_ffmpeg_8_1_buggy(&ver("8.1")));
        assert!(is_ffmpeg_8_1_buggy(&ver("ffmpeg version n8.1-12-gabc123")));

        assert!(!is_ffmpeg_8_1_buggy(&ver(
            "ffmpeg version 8.0.1-essentials_build-www.gyan.dev"
        )));
        assert!(!is_ffmpeg_8_1_buggy(&ver("ffmpeg version 8.10.0")));
        assert!(!is_ffmpeg_8_1_buggy(&ver("ffmpeg version 7.1.1")));
        assert!(!is_ffmpeg_8_1_buggy(&ver("ffmpeg version 9.0")));
        assert!(!is_ffmpeg_8_1_buggy(&ToolStatus::default()));
    }

    #[test]
    fn test_pick_whisper_windows_asset_url() {
        let json = serde_json::json!([
            {
                "tag_name": "v1.9.9-source-only",
                "assets": []
            },
            {
                "tag_name": "v1.9.8",
                "assets": [
                    {
                        "name": "whisper-cublas-bin-x64.zip",
                        "browser_download_url": "https://example.com/whisper-cublas-bin-x64.zip"
                    },
                    {
                        "name": "whisper-bin-x64.zip",
                        "browser_download_url": "https://example.com/whisper-bin-x64.zip"
                    }
                ]
            }
        ]);
        assert_eq!(
            pick_whisper_windows_asset_url(&json).as_deref(),
            Some("https://example.com/whisper-bin-x64.zip")
        );
    }

    #[test]
    fn test_required_tools_ready_and_missing() {
        let found = || ToolStatus {
            found: true,
            path: Some(PathBuf::from("tool.exe")),
            version: Some("1.0".to_string()),
        };

        let none = ToolsState::default();
        assert!(!none.required_tools_ready());
        assert_eq!(
            none.missing_required_tools(),
            vec!["ffmpeg", "yt-dlp", "deno"]
        );

        let no_deno = ToolsState {
            ffmpeg: found(),
            ytdlp: found(),
            ..Default::default()
        };
        assert!(!no_deno.required_tools_ready());
        assert_eq!(no_deno.missing_required_tools(), vec!["deno"]);

        let no_ffmpeg = ToolsState {
            ytdlp: found(),
            deno: found(),
            ..Default::default()
        };
        assert!(!no_ffmpeg.required_tools_ready());
        assert_eq!(no_ffmpeg.missing_required_tools(), vec!["ffmpeg"]);

        let no_ytdlp = ToolsState {
            ffmpeg: found(),
            deno: found(),
            ..Default::default()
        };
        assert!(!no_ytdlp.required_tools_ready());
        assert_eq!(no_ytdlp.missing_required_tools(), vec!["yt-dlp"]);

        let all_ready_with_warnings = ToolsState {
            ffmpeg: found(),
            ytdlp: found(),
            deno: found(),
            ffmpeg_known_bug: true,
            ytdlp_outdated: true,
            ..Default::default()
        };
        assert!(all_ready_with_warnings.required_tools_ready());
        assert!(all_ready_with_warnings.missing_required_tools().is_empty());
    }

    #[test]
    fn test_videotoolbox_and_adaptive_parallel_render_limit() {
        assert_eq!(GpuEncoder::VideoToolbox.ffmpeg_codec(), "h264_videotoolbox");
        assert!(GpuEncoder::VideoToolbox
            .ffmpeg_video_args()
            .contains(&"h264_videotoolbox"));
        assert_eq!(
            resolve_video_encoder(
                VideoEncoderPreference::VideoToolbox,
                &[GpuEncoder::VideoToolbox]
            ),
            GpuEncoder::VideoToolbox
        );
        assert_eq!(
            resolve_video_encoder(VideoEncoderPreference::Auto, &[GpuEncoder::VideoToolbox]),
            GpuEncoder::VideoToolbox
        );

        // Low free RAM caps at 1 even if user asked for 4
        assert_eq!(
            compute_adaptive_parallel_render_limit(0, 2500, GpuEncoder::Nvenc),
            1
        );
        assert_eq!(
            compute_adaptive_parallel_render_limit(4, 2500, GpuEncoder::Nvenc),
            1
        );
        // Medium RAM -> 2..3
        assert_eq!(
            compute_adaptive_parallel_render_limit(0, 6000, GpuEncoder::Nvenc),
            2
        );
        assert_eq!(
            compute_adaptive_parallel_render_limit(0, 9500, GpuEncoder::Nvenc),
            3
        );
        // High RAM -> 4 concurrent GPU renders
        assert_eq!(
            compute_adaptive_parallel_render_limit(0, 16_000, GpuEncoder::Nvenc),
            4
        );
        assert_eq!(
            compute_adaptive_parallel_render_limit(2, 16_000, GpuEncoder::Nvenc),
            2
        );
        assert!(detect_available_ram_mb() > 0);
    }

    #[test]
    fn test_is_temporary_or_dev_exe_path() {
        assert!(is_temporary_or_dev_exe_path(Path::new(
            r"C:\Users\u\Downloads\clipper.exe"
        )));
        assert!(is_temporary_or_dev_exe_path(Path::new(
            r"D:\rust\Clipper\target\debug\clipper.exe"
        )));
        assert!(is_temporary_or_dev_exe_path(Path::new(
            r"D:\rust\Clipper\target\release\clipper.exe"
        )));
        assert!(!is_temporary_or_dev_exe_path(Path::new(
            r"C:\Apps\Clipper\clipper.exe"
        )));
        assert!(!is_temporary_or_dev_exe_path(Path::new(
            r"C:\Users\u\AppData\Local\Programs\Clipper\clipper.exe"
        )));
    }

    #[test]
    fn test_detect_windows_shortcuts_runs_cleanly() {
        let status = detect_windows_shortcuts();
        #[cfg(windows)]
        {
            if let Some(ref path) = status.start_menu_path {
                assert_eq!(path.file_name().and_then(|n| n.to_str()), Some("Clipper.lnk"));
            }
        }
        #[cfg(not(windows))]
        {
            let _ = status;
        }
    }

    #[cfg(windows)]
    #[test]
    fn test_create_and_remove_windows_shortcut_in_temp_dir() {
        let exe = std::env::current_exe().expect("current_exe should exist");
        let lnk = std::env::temp_dir()
            .join(format!("clipper_test_shortcut_{}.lnk", std::process::id()));
        let _ = remove_windows_shortcut(&lnk);

        let created = create_windows_shortcut(&lnk, &exe)
            .expect("PowerShell WScript.Shell should create .lnk shortcut");
        assert_eq!(created, lnk);
        assert!(lnk.is_file());
        let meta = std::fs::metadata(&lnk).expect("shortcut metadata");
        assert!(meta.len() > 0);

        remove_windows_shortcut(&lnk).expect("remove_windows_shortcut should succeed");
        assert!(!lnk.exists());
    }
}
