use crate::tools::{local_bin_dir, shared_http_client, CREATE_NO_WINDOW};
use directories::BaseDirs;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

const OLLAMA_RELEASES_LATEST_API: &str =
    "https://api.github.com/repos/ollama/ollama/releases/latest";
const OLLAMA_WINDOWS_ZIP_FALLBACK: &str =
    "https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip";

static CACHED_HARDWARE_PROFILE: OnceLock<Mutex<Option<HardwareProfile>>> = OnceLock::new();
static MANAGED_OLLAMA_PID: OnceLock<Mutex<Option<u32>>> = OnceLock::new();
static LOCAL_PROBE_HTTP: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
static LOCAL_STREAM_HTTP: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Unknown,
}

impl GpuVendor {
    pub fn from_gpu_name(name: &str) -> Self {
        let low = name.to_ascii_lowercase();
        if low.contains("nvidia") || low.contains("geforce") || low.contains("rtx") || low.contains("gtx") || low.contains("quadro") {
            GpuVendor::Nvidia
        } else if low.contains("amd") || low.contains("radeon") {
            GpuVendor::Amd
        } else if low.contains("intel") || low.contains("arc") || low.contains("uhd") || low.contains("iris") {
            GpuVendor::Intel
        } else {
            GpuVendor::Unknown
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: String,
    pub vram_mb: u64,
    pub vendor: GpuVendor,
}

impl GpuInfo {
    pub fn vram_gb(&self) -> f64 {
        (self.vram_mb as f64) / 1024.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalAiTier {
    Ultra24Plus,
    HighEnd16,
    UpperMid12,
    UpperMid10To11,
    MidRange8,
    EntryGpu6,
    LowGpuOrRam16,
    LowRamCpu,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareProfile {
    pub total_ram_mb: u64,
    pub available_ram_mb: u64,
    pub gpu: Option<GpuInfo>,
    pub free_disk_gb: Option<u64>,
    pub tier: LocalAiTier,
}

impl HardwareProfile {
    pub fn total_ram_gb(&self) -> f64 {
        (self.total_ram_mb as f64) / 1024.0
    }

    pub fn classify_tier(total_ram_mb: u64, gpu: Option<&GpuInfo>) -> LocalAiTier {
        if let Some(g) = gpu {
            let v = g.vram_mb;
            if v >= 23_000 {
                return LocalAiTier::Ultra24Plus;
            }
            if v >= 15_000 {
                return LocalAiTier::HighEnd16;
            }
            if v >= 11_500 {
                return LocalAiTier::UpperMid12;
            }
            if v >= 9_500 {
                return LocalAiTier::UpperMid10To11;
            }
            if v >= 7_400 {
                return LocalAiTier::MidRange8;
            }
            if v >= 5_400 {
                return LocalAiTier::EntryGpu6;
            }
            if v >= 3_500 {
                return LocalAiTier::LowGpuOrRam16;
            }
        }
        if total_ram_mb >= 12_000 {
            LocalAiTier::LowGpuOrRam16
        } else {
            LocalAiTier::LowRamCpu
        }
    }

    pub fn recommended_num_ctx(&self) -> u32 {
        match self.tier {
            LocalAiTier::Ultra24Plus => {
                if self.gpu.as_ref().is_some_and(|g| g.vram_mb >= 28_000) {
                    32_768
                } else {
                    24_576
                }
            }
            LocalAiTier::HighEnd16 => 24_576,
            LocalAiTier::UpperMid12 | LocalAiTier::UpperMid10To11 | LocalAiTier::MidRange8 => 16_384,
            LocalAiTier::EntryGpu6 | LocalAiTier::LowGpuOrRam16 => 8_192,
            LocalAiTier::LowRamCpu => 6_144,
        }
    }

    pub fn recommended_transcript_max_chars(&self) -> usize {
        match self.tier {
            LocalAiTier::Ultra24Plus => 96_000,
            LocalAiTier::HighEnd16 => 72_000,
            LocalAiTier::UpperMid12 | LocalAiTier::UpperMid10To11 => 48_000,
            LocalAiTier::MidRange8 => 44_000,
            LocalAiTier::EntryGpu6 => 24_000,
            LocalAiTier::LowGpuOrRam16 => 22_000,
            LocalAiTier::LowRamCpu => 16_000,
        }
    }

    pub fn primary_model_id(&self) -> &'static str {
        match self.tier {
            LocalAiTier::Ultra24Plus => "qwen2.5:32b",
            LocalAiTier::HighEnd16 | LocalAiTier::UpperMid12 => "qwen2.5:14b",
            LocalAiTier::UpperMid10To11 => "gemma3:12b",
            LocalAiTier::MidRange8 | LocalAiTier::EntryGpu6 => "qwen2.5:7b",
            LocalAiTier::LowGpuOrRam16 => "qwen2.5:3b",
            LocalAiTier::LowRamCpu => "qwen2.5:1.5b",
        }
    }

    pub fn tier_label(&self) -> &'static str {
        match self.tier {
            LocalAiTier::Ultra24Plus => "Ultra High-End (VRAM 24-32 GB)",
            LocalAiTier::HighEnd16 => "High-End (VRAM 16 GB)",
            LocalAiTier::UpperMid12 => "Upper-Mid (VRAM 12 GB)",
            LocalAiTier::UpperMid10To11 => "Upper-Mid (VRAM 10-11 GB)",
            LocalAiTier::MidRange8 => "Mid-Range (VRAM 8 GB)",
            LocalAiTier::EntryGpu6 => "Entry GPU (VRAM 6 GB)",
            LocalAiTier::LowGpuOrRam16 => "Ringan / iGPU (RAM 12+ GB)",
            LocalAiTier::LowRamCpu => "Low-End / CPU Only (RAM <= 8 GB)",
        }
    }

    pub fn is_cpu_fallback(&self) -> bool {
        matches!(self.tier, LocalAiTier::LowGpuOrRam16 | LocalAiTier::LowRamCpu)
            && self.gpu.as_ref().is_none_or(|g| g.vram_mb < 3_500)
    }

    pub fn hardware_summary_line(&self) -> String {
        let gpu_txt = if let Some(g) = &self.gpu {
            format!("{} ({:.1} GB VRAM)", g.name, g.vram_gb())
        } else {
            "Tidak ada GPU diskrit (CPU)".to_string()
        };
        let disk_txt = self
            .free_disk_gb
            .map(|gb| format!(" · Disk bebas {gb} GB"))
            .unwrap_or_default();
        format!(
            "{gpu_txt} · RAM {:.0} GB{disk_txt}",
            self.total_ram_gb()
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LocalModelOption {
    pub id: &'static str,
    pub title: &'static str,
    pub size_gb: f32,
    pub min_vram_gb: u8,
    pub role_badge: &'static str,
    pub summary: &'static str,
    pub is_primary: bool,
    pub fits_comfortably: bool,
}

struct ModelCatalogEntry {
    id: &'static str,
    title: &'static str,
    size_gb: f32,
    min_vram_gb: u8,
    min_vram_mb: u64,
    min_ram_only_mb: u64,
    summary: &'static str,
}

const LOCAL_MODEL_CATALOG: &[ModelCatalogEntry] = &[
    ModelCatalogEntry {
        id: "qwen2.5:32b",
        title: "Qwen 2.5 32B (Ultra)",
        size_gb: 19.9,
        min_vram_gb: 24,
        min_vram_mb: 23_000,
        min_ram_only_mb: 31_000,
        summary: "Ultra High-End (RTX 3090/4090/5090): analisis humor & storytelling paling tajam.",
    },
    ModelCatalogEntry {
        id: "gemma3:27b",
        title: "Gemma 3 27B (Ultra)",
        size_gb: 17.0,
        min_vram_gb: 20,
        min_vram_mb: 19_500,
        min_ram_only_mb: 28_000,
        summary: "Alternatif High-End 24 GB+: sangat kuat di dialog natural & konteks panjang.",
    },
    ModelCatalogEntry {
        id: "qwen2.5:14b",
        title: "Qwen 2.5 14B (High-End)",
        size_gb: 9.0,
        min_vram_gb: 12,
        min_vram_mb: 11_500,
        min_ram_only_mb: 18_000,
        summary: "High-End (RTX 4080/5080/4070/3060 12GB): akurat, cepat, lega untuk context 24K.",
    },
    ModelCatalogEntry {
        id: "gemma3:12b",
        title: "Gemma 3 12B (Upper-Mid)",
        size_gb: 8.1,
        min_vram_gb: 10,
        min_vram_mb: 9_500,
        min_ram_only_mb: 16_000,
        summary: "Pas full-GPU di RTX 3080 10 GB / 2080 Ti 11 GB tanpa meluber ke RAM.",
    },
    ModelCatalogEntry {
        id: "qwen2.5:7b",
        title: "Qwen 2.5 7B (Sweet Spot)",
        size_gb: 4.7,
        min_vram_gb: 6,
        min_vram_mb: 5_400,
        min_ram_only_mb: 12_000,
        summary: "Sweet spot RTX 5060/4060/3070/2080 (8GB) & RTX 2060 (6GB): cepat & JSON stabil.",
    },
    ModelCatalogEntry {
        id: "gemma3:4b",
        title: "Gemma 3 4B (Lega 6GB)",
        size_gb: 3.3,
        min_vram_gb: 5,
        min_vram_mb: 4_400,
        min_ram_only_mb: 10_000,
        summary: "Ringan dan adem untuk GPU 6 GB sambil tetap lancar render NVENC.",
    },
    ModelCatalogEntry {
        id: "qwen2.5:3b",
        title: "Qwen 2.5 3B (Hemat)",
        size_gb: 1.9,
        min_vram_gb: 4,
        min_vram_mb: 3_500,
        min_ram_only_mb: 10_000,
        summary: "Cocok untuk GPU 4 GB, iGPU, atau PC 12-16 GB RAM agar cepat & hemat kuota.",
    },
    ModelCatalogEntry {
        id: "qwen2.5:1.5b",
        title: "Qwen 2.5 1.5B (CPU Ringan)",
        size_gb: 1.0,
        min_vram_gb: 2,
        min_vram_mb: 1_500,
        min_ram_only_mb: 6_000,
        summary: "Ultra ringan untuk PC RAM 8 GB tanpa GPU khusus.",
    },
];

pub fn lookup_model_size_gb(model_id: &str) -> Option<f32> {
    let clean = model_id.trim().to_ascii_lowercase();
    LOCAL_MODEL_CATALOG
        .iter()
        .find(|m| m.id == clean || clean.starts_with(m.id))
        .map(|m| m.size_gb)
}

pub fn curated_models_for_hardware(hw: &HardwareProfile) -> Vec<LocalModelOption> {
    let primary_id = hw.primary_model_id();
    let vram_mb = hw.gpu.as_ref().map(|g| g.vram_mb).unwrap_or(0);
    let ram_mb = hw.total_ram_mb;

    let mut primary_size = 4.7_f32;
    if let Some(p) = LOCAL_MODEL_CATALOG.iter().find(|e| e.id == primary_id) {
        primary_size = p.size_gb;
    }

    let mut out: Vec<LocalModelOption> = LOCAL_MODEL_CATALOG
        .iter()
        .map(|entry| {
            let is_primary = entry.id == primary_id;
            let fits_comfortably = if vram_mb >= 3_500 {
                vram_mb >= entry.min_vram_mb
            } else {
                ram_mb >= entry.min_ram_only_mb && entry.size_gb <= 4.8
            };
            let role_badge = if is_primary {
                "★ Rekomendasi PC Anda"
            } else if fits_comfortably && entry.size_gb < primary_size {
                "Lebih Ringan & Cepat"
            } else if fits_comfortably {
                "Alternatif Cocok"
            } else if entry.size_gb > primary_size {
                "Butuh VRAM Lebih Besar"
            } else {
                "Opsi Ringan"
            };
            LocalModelOption {
                id: entry.id,
                title: entry.title,
                size_gb: entry.size_gb,
                min_vram_gb: entry.min_vram_gb,
                role_badge,
                summary: entry.summary,
                is_primary,
                fits_comfortably,
            }
        })
        .collect();

    out.sort_by(|a, b| {
        b.is_primary
            .cmp(&a.is_primary)
            .then_with(|| b.fits_comfortably.cmp(&a.fits_comfortably))
            .then_with(|| b.size_gb.total_cmp(&a.size_gb))
    });
    out
}

pub fn local_ollama_dir() -> PathBuf {
    local_bin_dir().join("ollama")
}

pub fn is_local_ollama_url(base_url: &str) -> bool {
    let low = base_url.trim().to_ascii_lowercase();
    low.is_empty()
        || low.contains("://localhost")
        || low.contains("://127.0.0.1")
        || low.contains("://[::1]")
        || low.starts_with("localhost")
        || low.starts_with("127.0.0.1")
}

/// Detects `ollama.exe` from Clipper's portable folder, official Windows installer path, or PATH.
/// Returns `(path, managed_by_clipper)`.
pub fn detect_ollama_binary() -> Option<(PathBuf, bool)> {
    let exe_name = if cfg!(windows) {
        "ollama.exe"
    } else {
        "ollama"
    };

    let managed_path = local_ollama_dir().join(exe_name);
    if managed_path.is_file() {
        return Some((managed_path, true));
    }

    if cfg!(windows) {
        if let Some(base) = BaseDirs::new() {
            let official = base
                .data_local_dir()
                .join("Programs")
                .join("Ollama")
                .join(exe_name);
            if official.is_file() {
                return Some((official, false));
            }
        }
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            let official = PathBuf::from(local_app)
                .join("Programs")
                .join("Ollama")
                .join(exe_name);
            if official.is_file() {
                return Some((official, false));
            }
        }
    }

    if let Ok(in_path) = which::which("ollama") {
        if in_path.is_file() {
            return Some((in_path, false));
        }
    }

    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledOllamaModel {
    pub name: String,
    pub size_bytes: u64,
}

impl InstalledOllamaModel {
    pub fn size_gb(&self) -> f64 {
        (self.size_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
    }
}

#[derive(Debug, Clone, Default)]
pub struct OllamaStatus {
    pub binary_path: Option<PathBuf>,
    pub binary_managed_by_clipper: bool,
    pub server_running: bool,
    pub installed_models: Vec<InstalledOllamaModel>,
}

impl OllamaStatus {
    pub fn has_model(&self, target: &str) -> bool {
        let want = target.trim().to_ascii_lowercase();
        if want.is_empty() {
            return false;
        }
        let want_no_latest = want.strip_suffix(":latest").unwrap_or(&want);
        self.installed_models.iter().any(|m| {
            let have = m.name.trim().to_ascii_lowercase();
            let have_no_latest = have.strip_suffix(":latest").unwrap_or(&have);
            have == want || have_no_latest == want_no_latest
        })
    }
}

#[derive(Debug, Clone)]
pub struct LocalAiSetupProgress {
    pub status: String,
    pub percent: Option<f32>,
}

fn local_probe_http() -> Result<&'static reqwest::Client, String> {
    let res = LOCAL_PROBE_HTTP.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent("Clipper/1.0")
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_millis(2500))
            .build()
            .map_err(|e| format!("Gagal membuat probe HTTP Ollama: {e}"))
    });
    res.as_ref().map_err(|e| e.clone())
}

fn local_stream_http() -> Result<&'static reqwest::Client, String> {
    let res = LOCAL_STREAM_HTTP.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent("Clipper/1.0")
            .connect_timeout(Duration::from_secs(20))
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .build()
            .map_err(|e| format!("Gagal membuat HTTP client unduhan AI lokal: {e}"))
    });
    res.as_ref().map_err(|e| e.clone())
}

pub fn normalize_ollama_root(base_url: &str) -> String {
    let clean = base_url.trim().trim_end_matches('/');
    let root = clean.strip_suffix("/v1").unwrap_or(clean);
    if root.is_empty() {
        "http://localhost:11434".to_string()
    } else {
        root.to_string()
    }
}

/// Parses `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` output.
/// Picks the GPU with the largest VRAM (important on hybrid laptops).
pub fn parse_nvidia_smi_output(raw: &str) -> Option<GpuInfo> {
    let mut best: Option<GpuInfo> = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((name_part, mem_part)) = trimmed.rsplit_once(',') else {
            continue;
        };
        let name = name_part.trim();
        let vram_mb = mem_part
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok())
            .unwrap_or(0);
        if name.is_empty() || vram_mb == 0 {
            continue;
        }
        let candidate = GpuInfo {
            name: name.to_string(),
            vram_mb,
            vendor: GpuVendor::Nvidia,
        };
        if best.as_ref().is_none_or(|b| candidate.vram_mb > b.vram_mb) {
            best = Some(candidate);
        }
    }
    best
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ParsedWindowsProbe {
    pub total_ram_mb: u64,
    pub available_ram_mb: u64,
    pub free_disk_gb: Option<u64>,
    pub fallback_gpu: Option<GpuInfo>,
}

/// Parses structured key=value lines emitted by Clipper's hidden PowerShell hardware probe.
pub fn parse_windows_probe_output(raw: &str) -> ParsedWindowsProbe {
    let mut out = ParsedWindowsProbe::default();
    let mut best_gpu: Option<GpuInfo> = None;

    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(val) = trimmed.strip_prefix("RAM_TOTAL_KB=") {
            if let Ok(kb) = val.trim().parse::<u64>() {
                out.total_ram_mb = kb / 1024;
            }
        } else if let Some(val) = trimmed.strip_prefix("RAM_FREE_KB=") {
            if let Ok(kb) = val.trim().parse::<u64>() {
                out.available_ram_mb = kb / 1024;
            }
        } else if let Some(val) = trimmed.strip_prefix("DISK_FREE_BYTES=") {
            if let Ok(bytes) = val.trim().parse::<u64>() {
                out.free_disk_gb = Some(bytes / (1024 * 1024 * 1024));
            }
        } else if let Some(val) = trimmed.strip_prefix("GPU=") {
            if let Some((name_raw, bytes_raw)) = val.rsplit_once('|') {
                let name = name_raw.trim();
                let vram_bytes = bytes_raw.trim().parse::<u64>().unwrap_or(0);
                if !name.is_empty()
                    && !name.to_ascii_lowercase().contains("microsoft basic display")
                {
                    let vram_mb = vram_bytes / (1024 * 1024);
                    let cand = GpuInfo {
                        name: name.to_string(),
                        vram_mb,
                        vendor: GpuVendor::from_gpu_name(name),
                    };
                    if best_gpu.as_ref().is_none_or(|b| cand.vram_mb > b.vram_mb) {
                        best_gpu = Some(cand);
                    }
                }
            }
        }
    }

    out.fallback_gpu = best_gpu;
    out
}

fn probe_nvidia_smi() -> Option<GpuInfo> {
    let mut cmd = StdCommand::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.total",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    parse_nvidia_smi_output(&text)
}

fn probe_windows_system(need_gpu: bool) -> ParsedWindowsProbe {
    if !cfg!(windows) {
        return ParsedWindowsProbe {
            total_ram_mb: 16_384,
            available_ram_mb: 8_192,
            free_disk_gb: None,
            fallback_gpu: None,
        };
    }

    let script = if need_gpu {
        r#"
$ErrorActionPreference = 'SilentlyContinue'
$os = Get-CimInstance Win32_OperatingSystem
if ($os) {
  Write-Output ("RAM_TOTAL_KB=" + $os.TotalVisibleMemorySize)
  Write-Output ("RAM_FREE_KB=" + $os.FreePhysicalMemory)
}
$drive = [System.IO.DriveInfo]::new((Split-Path -Qualifier $env:LOCALAPPDATA))
if ($drive) { Write-Output ("DISK_FREE_BYTES=" + $drive.AvailableFreeSpace) }
$regs = Get-ItemProperty 'HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -ErrorAction SilentlyContinue
foreach ($r in $regs) {
  $n = $r.DriverDesc
  $q = $r.'HardwareInformation.qwMemorySize'
  if ($n -and $q -gt 0) { Write-Output ("GPU=" + $n + "|" + $q) }
}
$gpus = Get-CimInstance Win32_VideoController
foreach ($g in $gpus) {
  if ($g.Name) { Write-Output ("GPU=" + $g.Name + "|" + ($g.AdapterRAM -as [uint64])) }
}
"#
    } else {
        r#"
$ErrorActionPreference = 'SilentlyContinue'
$os = Get-CimInstance Win32_OperatingSystem
if ($os) {
  Write-Output ("RAM_TOTAL_KB=" + $os.TotalVisibleMemorySize)
  Write-Output ("RAM_FREE_KB=" + $os.FreePhysicalMemory)
}
$drive = [System.IO.DriveInfo]::new((Split-Path -Qualifier $env:LOCALAPPDATA))
if ($drive) { Write-Output ("DISK_FREE_BYTES=" + $drive.AvailableFreeSpace) }
"#
    };

    let mut cmd = StdCommand::new("powershell.exe");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", script]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    if let Ok(output) = cmd.output() {
        let text = String::from_utf8_lossy(&output.stdout);
        return parse_windows_probe_output(&text);
    }

    ParsedWindowsProbe::default()
}

pub fn detect_hardware_profile(force_refresh: bool) -> HardwareProfile {
    let lock = CACHED_HARDWARE_PROFILE.get_or_init(|| Mutex::new(None));
    if !force_refresh {
        if let Ok(guard) = lock.lock() {
            if let Some(cached) = guard.as_ref() {
                return cached.clone();
            }
        }
    }

    let nvidia_gpu = probe_nvidia_smi();
    let win_probe = probe_windows_system(nvidia_gpu.is_none());
    let gpu = nvidia_gpu.or(win_probe.fallback_gpu);
    let total_ram_mb = if win_probe.total_ram_mb > 0 {
        win_probe.total_ram_mb
    } else {
        8_192
    };
    let tier = HardwareProfile::classify_tier(total_ram_mb, gpu.as_ref());
    let profile = HardwareProfile {
        total_ram_mb,
        available_ram_mb: win_probe.available_ram_mb,
        gpu,
        free_disk_gb: win_probe.free_disk_gb,
        tier,
    };

    if let Ok(mut guard) = lock.lock() {
        *guard = Some(profile.clone());
    }
    profile
}

pub fn cached_or_detect_hardware_profile() -> HardwareProfile {
    detect_hardware_profile(false)
}

pub fn parse_ollama_tags_json(val: &Value) -> Vec<InstalledOllamaModel> {
    let Some(arr) = val.get("models").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut models = Vec::new();
    for item in arr {
        let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let size_bytes = item.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
        models.push(InstalledOllamaModel {
            name: name.to_string(),
            size_bytes,
        });
    }
    models
}

pub async fn check_ollama_status(base_url: &str) -> OllamaStatus {
    let (binary_path, binary_managed_by_clipper) = match detect_ollama_binary() {
        Some((p, m)) => (Some(p), m),
        None => (None, false),
    };

    let root = normalize_ollama_root(base_url);
    let tags_url = format!("{root}/api/tags");
    let mut server_running = false;
    let mut installed_models = Vec::new();

    if let Ok(client) = local_probe_http() {
        if let Ok(resp) = client.get(&tags_url).send().await {
            if resp.status().is_success() {
                server_running = true;
                if let Ok(val) = resp.json::<Value>().await {
                    installed_models = parse_ollama_tags_json(&val);
                }
            }
        }
    }

    OllamaStatus {
        binary_path,
        binary_managed_by_clipper,
        server_running,
        installed_models,
    }
}

/// Ensures local Ollama server is running; spawns hidden `ollama serve` if installed locally and stopped.
/// Returns `Ok(true)` if Clipper spawned a new process, `Ok(false)` if it was already reachable or remote.
pub async fn ensure_ollama_running(base_url: &str) -> Result<bool, String> {
    let root = normalize_ollama_root(base_url);
    let tags_url = format!("{root}/api/tags");
    let probe = local_probe_http()?;

    if let Ok(resp) = probe.get(&tags_url).send().await {
        if resp.status().is_success() {
            return Ok(false);
        }
    }

    if !is_local_ollama_url(&root) {
        return Err(format!(
            "Tidak dapat terhubung ke server Ollama jarak jauh di {root}."
        ));
    }

    let Some((bin_path, _)) = detect_ollama_binary() else {
        return Err(
            "Ollama belum terpasang. Klik \"Pasang Ollama & Model Rekomendasi\" di Pengaturan -> AI Viral Finder."
                .to_string(),
        );
    };

    let mut cmd = StdCommand::new(&bin_path);
    cmd.arg("serve")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(parent) = bin_path.parent() {
        cmd.current_dir(parent);
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let child = cmd
        .spawn()
        .map_err(|e| format!("Gagal menjalankan server Ollama ({}): {e}", bin_path.display()))?;
    let pid = child.id();
    drop(child);

    let pid_lock = MANAGED_OLLAMA_PID.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = pid_lock.lock() {
        *guard = Some(pid);
    }

    for _ in 0..50 {
        tokio::time::sleep(Duration::from_millis(300)).await;
        if let Ok(resp) = probe.get(&tags_url).send().await {
            if resp.status().is_success() {
                return Ok(true);
            }
        }
    }

    Err(format!(
        "Server Ollama sudah dijalankan namun tidak merespons di {root}."
    ))
}

/// Kills the managed `ollama serve` spawned by Clipper during exit, leaving external Ollama daemons untouched.
pub fn shutdown_managed_ollama() {
    let Some(lock) = MANAGED_OLLAMA_PID.get() else {
        return;
    };
    let pid = {
        let Ok(mut guard) = lock.lock() else {
            return;
        };
        guard.take()
    };
    if let Some(pid) = pid {
        #[cfg(windows)]
        {
            let mut tk = StdCommand::new("taskkill");
            tk.args(["/F", "/T", "/PID", &pid.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW);
            let _ = tk.output();
        }
        #[cfg(not(windows))]
        {
            let _ = StdCommand::new("kill")
                .args(["-TERM", &pid.to_string()])
                .output();
        }
    }
}

/// Validates and sanitizes an archive entry path to protect against zip-slip while preserving subdirectories.
pub fn safe_zip_relative_path(entry_name: &str) -> Option<PathBuf> {
    let normalized = entry_name.replace('\\', "/");
    let mut clean = PathBuf::new();
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if clean.as_os_str().is_empty() {
        None
    } else {
        Some(clean)
    }
}

async fn resolve_ollama_windows_zip_url() -> String {
    if let Ok(client) = local_probe_http() {
        if let Ok(resp) = client.get(OLLAMA_RELEASES_LATEST_API).send().await {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<Value>().await {
                    if let Some(assets) = val.get("assets").and_then(|v| v.as_array()) {
                        for asset in assets {
                            let name = asset
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_ascii_lowercase();
                            let url = asset
                                .get("browser_download_url")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            if name == "ollama-windows-amd64.zip" && !url.is_empty() {
                                return url.to_string();
                            }
                        }
                    }
                }
            }
        }
    }
    OLLAMA_WINDOWS_ZIP_FALLBACK.to_string()
}

pub async fn install_ollama_portable(
    progress_tx: &mpsc::UnboundedSender<LocalAiSetupProgress>,
    cancel_rx: &mut oneshot::Receiver<()>,
    pct_start: f32,
    pct_end: f32,
) -> Result<PathBuf, String> {
    if !cfg!(windows) {
        return Err("Instalasi Ollama otomatis saat ini khusus untuk Windows.".to_string());
    }

    let ollama_dir = local_ollama_dir();
    std::fs::create_dir_all(&ollama_dir)
        .map_err(|e| format!("Gagal membuat folder Ollama ({}): {e}", ollama_dir.display()))?;

    let zip_tmp = ollama_dir.join("ollama-windows-amd64.zip.tmp");
    let _ = progress_tx.send(LocalAiSetupProgress {
        status: "Mencari rilis resmi Ollama Windows...".to_string(),
        percent: Some(pct_start),
    });

    let url = resolve_ollama_windows_zip_url().await;
    let client = local_stream_http()?;
    let resp = tokio::select! {
        _ = &mut *cancel_rx => {
            return Err("Pemasangan Ollama dibatalkan.".to_string());
        }
        r = client.get(&url).send() => {
            r.map_err(|e| format!("Gagal mengunduh Ollama: {e}"))?
        }
    };

    if !resp.status().is_success() {
        return Err(format!(
            "Server unduhan Ollama mengembalikan error HTTP {}.",
            resp.status()
        ));
    }

    let file = std::fs::File::create(&zip_tmp)
        .map_err(|e| format!("Gagal membuat file sementara Ollama: {e}"))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    let total_size = resp.content_length();
    let mut downloaded: u64 = 0;
    let mut stream = resp.bytes_stream();
    let dl_end = pct_start + (pct_end - pct_start) * 0.85;

    loop {
        tokio::select! {
            _ = &mut *cancel_rx => {
                drop(writer);
                let _ = std::fs::remove_file(&zip_tmp);
                return Err("Unduhan Ollama dibatalkan.".to_string());
            }
            item = stream.next() => {
                match item {
                    Some(Ok(chunk)) => {
                        if let Err(e) = writer.write_all(&chunk) {
                            drop(writer);
                            let _ = std::fs::remove_file(&zip_tmp);
                            return Err(format!("Gagal menulis arsip Ollama ke disk: {e}"));
                        }
                        downloaded += chunk.len() as u64;
                        if let Some(total) = total_size {
                            if total > 0 {
                                let frac = (downloaded as f64 / total as f64).clamp(0.0, 1.0) as f32;
                                let pct = pct_start + (dl_end - pct_start) * frac;
                                let dl_mb = (downloaded as f64) / (1024.0 * 1024.0);
                                let tot_mb = (total as f64) / (1024.0 * 1024.0);
                                let _ = progress_tx.send(LocalAiSetupProgress {
                                    status: format!(
                                        "Mengunduh engine Ollama... {dl_mb:.0}/{tot_mb:.0} MB ({:.0}%)",
                                        frac * 100.0
                                    ),
                                    percent: Some(pct),
                                });
                            }
                        }
                    }
                    Some(Err(e)) => {
                        drop(writer);
                        let _ = std::fs::remove_file(&zip_tmp);
                        return Err(format!("Koneksi terputus saat mengunduh Ollama: {e}"));
                    }
                    None => break,
                }
            }
        }
    }

    if let Err(e) = writer.flush().and_then(|_| writer.get_ref().sync_all()) {
        let _ = std::fs::remove_file(&zip_tmp);
        return Err(format!("Gagal menyimpan arsip Ollama ke disk: {e}"));
    }
    drop(writer);

    let _ = progress_tx.send(LocalAiSetupProgress {
        status: "Mengekstrak engine Ollama & library GPU (CUDA/ROCm/Vulkan)...".to_string(),
        percent: Some(dl_end),
    });

    let zip_clone = zip_tmp.clone();
    let dir_clone = ollama_dir.clone();
    let extract_res = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let file = std::fs::File::open(&zip_clone)
            .map_err(|e| format!("Gagal membuka arsip Ollama: {e}"))?;
        let mut archive = zip::ZipArchive::new(file)
            .map_err(|e| format!("Arsip zip Ollama rusak atau tidak lengkap: {e}"))?;
        for i in 0..archive.len() {
            let mut entry = archive
                .by_index(i)
                .map_err(|e| format!("Gagal membaca isi arsip Ollama: {e}"))?;
            let Some(rel_path) = safe_zip_relative_path(entry.name()) else {
                continue;
            };
            let dest_path = dir_clone.join(rel_path);
            if entry.is_dir() {
                std::fs::create_dir_all(&dest_path)
                    .map_err(|e| format!("Gagal membuat subfolder {}: {e}", dest_path.display()))?;
                continue;
            }
            if let Some(parent) = dest_path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Gagal membuat folder {}: {e}", parent.display()))?;
            }
            let out_file = std::fs::File::create(&dest_path)
                .map_err(|e| format!("Gagal menulis file {}: {e}", dest_path.display()))?;
            let mut out = BufWriter::with_capacity(64 * 1024, out_file);
            std::io::copy(&mut entry, &mut out)
                .map_err(|e| format!("Gagal mengekstrak {}: {e}", dest_path.display()))?;
            out.flush()
                .map_err(|e| format!("Gagal menyimpan {}: {e}", dest_path.display()))?;
        }
        Ok(())
    })
    .await
    .map_err(|e| format!("Task ekstrak Ollama gagal: {e}"))?;

    let _ = std::fs::remove_file(&zip_tmp);
    extract_res?;

    let exe_path = ollama_dir.join("ollama.exe");
    if !exe_path.is_file() {
        return Err("File ollama.exe tidak ditemukan setelah ekstraksi.".to_string());
    }

    let mut verify = StdCommand::new(&exe_path);
    verify.arg("--version");
    #[cfg(windows)]
    verify.creation_flags(CREATE_NO_WINDOW);
    let ok = verify.output().map(|o| o.status.success()).unwrap_or(false);
    if !ok {
        return Err("ollama.exe berhasil diekstrak tetapi gagal diverifikasi.".to_string());
    }

    let _ = progress_tx.send(LocalAiSetupProgress {
        status: "Engine Ollama siap!".to_string(),
        percent: Some(pct_end),
    });

    Ok(exe_path)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OllamaPullLine {
    Progress {
        status: String,
        completed: Option<u64>,
        total: Option<u64>,
    },
    Success,
    Error(String),
}

/// Parses a single NDJSON status line from Ollama `POST /api/pull`.
pub fn parse_ollama_pull_line(line: &str) -> Option<OllamaPullLine> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let val: Value = serde_json::from_str(trimmed).ok()?;
    if let Some(err) = val.get("error").and_then(|v| v.as_str()) {
        return Some(OllamaPullLine::Error(err.to_string()));
    }
    let status = val
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if status.eq_ignore_ascii_case("success") {
        return Some(OllamaPullLine::Success);
    }
    let completed = val.get("completed").and_then(|v| v.as_u64());
    let total = val.get("total").and_then(|v| v.as_u64());
    Some(OllamaPullLine::Progress {
        status,
        completed,
        total,
    })
}

pub async fn pull_ollama_model(
    base_url: &str,
    model: &str,
    progress_tx: &mpsc::UnboundedSender<LocalAiSetupProgress>,
    cancel_rx: &mut oneshot::Receiver<()>,
    pct_start: f32,
    pct_end: f32,
) -> Result<(), String> {
    let root = normalize_ollama_root(base_url);
    let pull_url = format!("{root}/api/pull");
    let client = local_stream_http()?;

    let _ = progress_tx.send(LocalAiSetupProgress {
        status: format!("Memulai unduhan model {model}..."),
        percent: Some(pct_start),
    });

    let resp = tokio::select! {
        _ = &mut *cancel_rx => {
            return Err("Unduhan model Ollama dibatalkan.".to_string());
        }
        r = client.post(&pull_url).json(&json!({ "model": model, "stream": true })).send() => {
            r.map_err(|e| format!("Gagal menghubungi Ollama untuk mengunduh {model}: {e}"))?
        }
    };

    if !resp.status().is_success() {
        let sc = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!(
            "Gagal mengunduh model {model} (HTTP {sc}): {}",
            body.trim()
        ));
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut saw_success = false;

    loop {
        tokio::select! {
            _ = &mut *cancel_rx => {
                return Err("Unduhan model Ollama dibatalkan.".to_string());
            }
            item = stream.next() => {
                match item {
                    Some(Ok(chunk)) => {
                        let text = String::from_utf8_lossy(&chunk);
                        buf.push_str(&text);
                        while let Some(nl) = buf.find('\n') {
                            let line = buf[..nl].to_string();
                            buf.drain(..=nl);
                            match parse_ollama_pull_line(&line) {
                                Some(OllamaPullLine::Error(err)) => {
                                    return Err(format!("Ollama gagal mengunduh {model}: {err}"));
                                }
                                Some(OllamaPullLine::Success) => {
                                    saw_success = true;
                                    let _ = progress_tx.send(LocalAiSetupProgress {
                                        status: format!("Model {model} siap digunakan!"),
                                        percent: Some(pct_end),
                                    });
                                }
                                Some(OllamaPullLine::Progress { status, completed, total }) => {
                                    let (msg, pct) = if let (Some(done), Some(tot)) = (completed, total) {
                                        if tot > 0 {
                                            let frac = (done as f64 / tot as f64).clamp(0.0, 1.0) as f32;
                                            let mapped = pct_start + (pct_end - pct_start) * frac;
                                            let done_gb = (done as f64) / (1024.0 * 1024.0 * 1024.0);
                                            let tot_gb = (tot as f64) / (1024.0 * 1024.0 * 1024.0);
                                            (
                                                format!("Mengunduh {model} · {done_gb:.2} / {tot_gb:.2} GB ({:.0}%)", frac * 100.0),
                                                Some(mapped),
                                            )
                                        } else {
                                            (format!("{model}: {status}"), None)
                                        }
                                    } else {
                                        let nice = match status.as_str() {
                                            "pulling manifest" => format!("Mengambil manifest {model}..."),
                                            "verifying sha256 digest" => format!("Memverifikasi integritas {model}..."),
                                            "writing manifest" => format!("Menyimpan manifest {model}..."),
                                            other => format!("{model}: {other}"),
                                        };
                                        (nice, None)
                                    };
                                    let _ = progress_tx.send(LocalAiSetupProgress { status: msg, percent: pct });
                                }
                                None => {}
                            }
                        }
                    }
                    Some(Err(e)) => {
                        return Err(format!("Koneksi terputus saat mengunduh {model}: {e}"));
                    }
                    None => break,
                }
            }
        }
    }

    if !buf.trim().is_empty() {
        if let Some(OllamaPullLine::Error(err)) = parse_ollama_pull_line(&buf) {
            return Err(format!("Ollama gagal mengunduh {model}: {err}"));
        }
        if let Some(OllamaPullLine::Success) = parse_ollama_pull_line(&buf) {
            saw_success = true;
        }
    }

    if !saw_success {
        let status = check_ollama_status(base_url).await;
        if !status.has_model(model) {
            return Err(format!(
                "Proses unduhan {model} berhenti sebelum konfirmasi selesai."
            ));
        }
    }

    Ok(())
}

pub async fn install_ollama_and_pull_model(
    base_url: String,
    model: String,
    progress_tx: mpsc::UnboundedSender<LocalAiSetupProgress>,
    mut cancel_rx: oneshot::Receiver<()>,
) -> Result<OllamaStatus, String> {
    let initial = check_ollama_status(&base_url).await;
    let need_binary = !initial.server_running && initial.binary_path.is_none();

    if need_binary {
        if !is_local_ollama_url(&base_url) {
            return Err("Base URL Ollama mengarah ke server jarak jauh yang tidak aktif.".to_string());
        }
        install_ollama_portable(&progress_tx, &mut cancel_rx, 0.0, 35.0).await?;
    }

    let pull_start = if need_binary { 38.0 } else { 5.0 };
    if !initial.server_running {
        let _ = progress_tx.send(LocalAiSetupProgress {
            status: "Menyalakan server lokal Ollama...".to_string(),
            percent: Some(if need_binary { 36.0 } else { 2.0 }),
        });
        ensure_ollama_running(&base_url).await?;
    }

    let after_start = check_ollama_status(&base_url).await;
    if !after_start.has_model(&model) {
        pull_ollama_model(
            &base_url,
            &model,
            &progress_tx,
            &mut cancel_rx,
            pull_start,
            100.0,
        )
        .await?;
    }

    let _ = progress_tx.send(LocalAiSetupProgress {
        status: format!("✓ {model} siap digunakan!"),
        percent: Some(100.0),
    });
    Ok(check_ollama_status(&base_url).await)
}

pub async fn delete_ollama_model(base_url: &str, model: &str) -> Result<OllamaStatus, String> {
    ensure_ollama_running(base_url).await?;
    let root = normalize_ollama_root(base_url);
    let url = format!("{root}/api/delete");
    let client = shared_http_client()?;
    let resp = client
        .delete(&url)
        .json(&json!({ "model": model }))
        .send()
        .await
        .map_err(|e| format!("Gagal menghapus model {model}: {e}"))?;

    if !resp.status().is_success() {
        let sc = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("Gagal menghapus {model} (HTTP {sc}): {body}"));
    }

    Ok(check_ollama_status(base_url).await)
}

/// Immediately unloads an active Ollama model from GPU VRAM (`keep_alive: 0`) so NVENC video encoding gets full VRAM.
pub async fn unload_ollama_model(base_url: &str, model: &str) {
    if model.trim().is_empty() {
        return;
    }
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(4))
        .build()
    else {
        return;
    };
    let root = normalize_ollama_root(base_url);
    let url = format!("{root}/api/chat");
    let _ = client
        .post(&url)
        .json(&json!({
            "model": model,
            "messages": [],
            "keep_alive": 0
        }))
        .send()
        .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_nvidia_smi_output_single_and_dual_gpu() {
        let single = "NVIDIA GeForce RTX 5060, 8151\n";
        let g = parse_nvidia_smi_output(single).expect("parses single nvidia gpu");
        assert_eq!(g.name, "NVIDIA GeForce RTX 5060");
        assert_eq!(g.vram_mb, 8151);
        assert_eq!(g.vendor, GpuVendor::Nvidia);

        let dual = "\
NVIDIA GeForce RTX 3050 Laptop GPU, 4096
NVIDIA GeForce RTX 5090, 32607
";
        let best = parse_nvidia_smi_output(dual).expect("picks largest VRAM gpu");
        assert_eq!(best.name, "NVIDIA GeForce RTX 5090");
        assert_eq!(best.vram_mb, 32607);
    }

    #[test]
    fn test_parse_windows_probe_output_above_4gb_and_filters_basic_adapter() {
        let raw = "\
RAM_TOTAL_KB=33456128
RAM_FREE_KB=20123456
DISK_FREE_BYTES=214748364800
GPU=Microsoft Basic Display Adapter|0
GPU=AMD Radeon RX 7900 XTX|25753026560
";
        let parsed = parse_windows_probe_output(raw);
        assert_eq!(parsed.total_ram_mb, 32672);
        assert_eq!(parsed.available_ram_mb, 19651);
        assert_eq!(parsed.free_disk_gb, Some(200));
        let gpu = parsed.fallback_gpu.expect("extracts 64-bit VRAM");
        assert_eq!(gpu.name, "AMD Radeon RX 7900 XTX");
        assert_eq!(gpu.vendor, GpuVendor::Amd);
        assert_eq!(gpu.vram_mb, 24560);
    }

    #[test]
    fn test_hardware_tiers_from_low_end_to_ultra_high_end() {
        let mk_hw = |ram_mb: u64, vram_mb: Option<u64>, gpu_name: &str| {
            let gpu = vram_mb.map(|v| GpuInfo {
                name: gpu_name.to_string(),
                vram_mb: v,
                vendor: GpuVendor::from_gpu_name(gpu_name),
            });
            let tier = HardwareProfile::classify_tier(ram_mb, gpu.as_ref());
            HardwareProfile {
                total_ram_mb: ram_mb,
                available_ram_mb: ram_mb / 2,
                gpu,
                free_disk_gb: Some(120),
                tier,
            }
        };

        // RTX 5090 32GB
        let rtx5090 = mk_hw(65536, Some(32607), "NVIDIA GeForce RTX 5090");
        assert_eq!(rtx5090.tier, LocalAiTier::Ultra24Plus);
        assert_eq!(rtx5090.primary_model_id(), "qwen2.5:32b");
        assert_eq!(rtx5090.recommended_num_ctx(), 32_768);

        // RTX 4090 24GB
        let rtx4090 = mk_hw(32768, Some(24564), "NVIDIA GeForce RTX 4090");
        assert_eq!(rtx4090.tier, LocalAiTier::Ultra24Plus);
        assert_eq!(rtx4090.primary_model_id(), "qwen2.5:32b");
        assert_eq!(rtx4090.recommended_num_ctx(), 24_576);

        // RTX 4080 16GB
        let rtx4080 = mk_hw(32768, Some(16376), "NVIDIA GeForce RTX 4080");
        assert_eq!(rtx4080.tier, LocalAiTier::HighEnd16);
        assert_eq!(rtx4080.primary_model_id(), "qwen2.5:14b");
        assert_eq!(rtx4080.recommended_num_ctx(), 24_576);

        // RTX 4070 12GB
        let rtx4070 = mk_hw(16384, Some(12282), "NVIDIA GeForce RTX 4070");
        assert_eq!(rtx4070.tier, LocalAiTier::UpperMid12);
        assert_eq!(rtx4070.primary_model_id(), "qwen2.5:14b");
        assert_eq!(rtx4070.recommended_num_ctx(), 16_384);

        // RTX 3080 10GB / RTX 2080 Ti 11GB
        let rtx3080 = mk_hw(16384, Some(10240), "NVIDIA GeForce RTX 3080");
        assert_eq!(rtx3080.tier, LocalAiTier::UpperMid10To11);
        assert_eq!(rtx3080.primary_model_id(), "gemma3:12b");

        // RTX 5060 8GB
        let rtx5060 = mk_hw(16384, Some(8151), "NVIDIA GeForce RTX 5060");
        assert_eq!(rtx5060.tier, LocalAiTier::MidRange8);
        assert_eq!(rtx5060.primary_model_id(), "qwen2.5:7b");
        assert_eq!(rtx5060.recommended_num_ctx(), 16_384);

        // RTX 2060 6GB
        let rtx2060 = mk_hw(16384, Some(6144), "NVIDIA GeForce RTX 2060");
        assert_eq!(rtx2060.tier, LocalAiTier::EntryGpu6);
        assert_eq!(rtx2060.primary_model_id(), "qwen2.5:7b");
        assert_eq!(rtx2060.recommended_num_ctx(), 8_192);

        // CPU 16GB RAM
        let cpu16 = mk_hw(16384, None, "");
        assert_eq!(cpu16.tier, LocalAiTier::LowGpuOrRam16);
        assert_eq!(cpu16.primary_model_id(), "qwen2.5:3b");
        assert!(cpu16.is_cpu_fallback());

        // CPU 8GB RAM
        let cpu8 = mk_hw(8192, None, "");
        assert_eq!(cpu8.tier, LocalAiTier::LowRamCpu);
        assert_eq!(cpu8.primary_model_id(), "qwen2.5:1.5b");
        assert!(cpu8.is_cpu_fallback());

        let catalog = curated_models_for_hardware(&rtx5090);
        assert_eq!(catalog[0].id, "qwen2.5:32b");
        assert!(catalog[0].is_primary);
        assert!(catalog.iter().any(|m| m.id == "qwen2.5:14b"));
        assert!(catalog.iter().any(|m| m.id == "qwen2.5:1.5b"));
    }

    #[test]
    fn test_safe_zip_relative_path_preserves_subdirs_and_blocks_traversal() {
        assert_eq!(
            safe_zip_relative_path("lib/ollama/cuda_v12/cublas64_12.dll"),
            Some(PathBuf::from("lib").join("ollama").join("cuda_v12").join("cublas64_12.dll"))
        );
        assert_eq!(
            safe_zip_relative_path("ollama.exe"),
            Some(PathBuf::from("ollama.exe"))
        );
        assert_eq!(safe_zip_relative_path("../evil.dll"), None);
        assert_eq!(safe_zip_relative_path("/etc/passwd"), None);
        assert_eq!(safe_zip_relative_path("C:\\Windows\\System32\\cmd.exe"), None);
    }

    #[test]
    fn test_parse_ollama_pull_line() {
        assert_eq!(
            parse_ollama_pull_line(
                r#"{"status":"downloading digest","total":4700000000,"completed":2350000000}"#
            ),
            Some(OllamaPullLine::Progress {
                status: "downloading digest".to_string(),
                completed: Some(2350000000),
                total: Some(4700000000),
            })
        );
        assert_eq!(
            parse_ollama_pull_line(r#"{"status":"success"}"#),
            Some(OllamaPullLine::Success)
        );
        assert_eq!(
            parse_ollama_pull_line(r#"{"error":"pull model manifest: file does not exist"}"#),
            Some(OllamaPullLine::Error(
                "pull model manifest: file does not exist".to_string()
            ))
        );
    }
}
