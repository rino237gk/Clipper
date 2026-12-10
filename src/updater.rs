use crate::storage::app_data_local_dir;
use futures_util::StreamExt;
use serde_json::Value;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use tokio::sync::mpsc;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
use crate::tools::CREATE_NO_WINDOW;

pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const GITHUB_LATEST_RELEASE_API: &str =
    "https://api.github.com/repos/rino237gk/Clipper/releases/latest";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateInfo {
    pub version: String,
    pub tag_name: String,
    pub release_notes: String,
    pub asset_name: String,
    pub download_url: String,
    pub asset_size: u64,
    pub is_zip: bool,
}

/// Parses `"v0.2.1"` or `"0.2.1-beta"` into `(major, minor, patch)`.
pub fn parse_semver(raw: &str) -> Option<(u64, u64, u64)> {
    let stripped = raw.trim().trim_start_matches(['v', 'V']);
    let core = stripped.split(['-', '+']).next()?.trim();
    if core.is_empty() {
        return None;
    }
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    Some((major, minor, patch))
}

pub fn is_newer_version(latest: &str, current: &str) -> bool {
    match (parse_semver(latest), parse_semver(current)) {
        (Some(l), Some(c)) => l > c,
        _ => false,
    }
}

/// Selects the Windows release asset (`clipper.exe` preferred, falling back to `*-windows-x64.zip`).
pub fn select_windows_release_asset(release_json: &Value) -> Option<UpdateInfo> {
    let tag_name = release_json.get("tag_name")?.as_str()?.trim().to_string();
    let version = tag_name.trim_start_matches(['v', 'V']).to_string();
    let release_notes = release_json
        .get("body")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let assets = release_json.get("assets")?.as_array()?;

    let mut exe_candidate: Option<(&Value, String)> = None;
    let mut zip_candidate: Option<(&Value, String)> = None;

    for asset in assets {
        let Some(name) = asset.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if lower == "clipper.exe" || (lower.ends_with(".exe") && !lower.contains("setup")) {
            exe_candidate = Some((asset, name.to_string()));
            break;
        }
        if lower.ends_with(".zip") && (lower.contains("windows") || lower.contains("win64")) {
            zip_candidate = Some((asset, name.to_string()));
        }
    }

    let (chosen, asset_name, is_zip) = if let Some((a, n)) = exe_candidate {
        (a, n, false)
    } else if let Some((a, n)) = zip_candidate {
        (a, n, true)
    } else {
        return None;
    };

    let download_url = chosen
        .get("browser_download_url")
        .and_then(|v| v.as_str())?
        .to_string();
    let asset_size = chosen.get("size").and_then(|v| v.as_u64()).unwrap_or(0);

    Some(UpdateInfo {
        version,
        tag_name,
        release_notes,
        asset_name,
        download_url,
        asset_size,
        is_zip,
    })
}

pub async fn check_for_app_update() -> Result<Option<UpdateInfo>, String> {
    let client = reqwest::Client::builder()
        .user_agent(format!("Clipper/{APP_VERSION}"))
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| format!("Gagal membuat HTTP client pembaruan: {e}"))?;

    let resp = client
        .get(GITHUB_LATEST_RELEASE_API)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| format!("Gagal menghubungi server GitHub Releases: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!(
            "GitHub Releases mengembalikan status HTTP {}.",
            resp.status().as_u16()
        ));
    }

    let json: Value = resp
        .json()
        .await
        .map_err(|e| format!("Respon GitHub Releases tidak valid: {e}"))?;

    let Some(info) = select_windows_release_asset(&json) else {
        return Ok(None);
    };

    if is_newer_version(&info.tag_name, APP_VERSION) {
        Ok(Some(info))
    } else {
        Ok(None)
    }
}

/// Downloads the selected update asset and prepares a verified executable in `AppData/updates/clipper_new.exe`.
pub async fn download_update_binary(
    info: &UpdateInfo,
    progress_tx: mpsc::UnboundedSender<(Option<f32>, String)>,
) -> Result<PathBuf, String> {
    let updates_dir = app_data_local_dir()
        .ok_or_else(|| "Folder AppData tidak tersedia.".to_string())?
        .join("updates");
    std::fs::create_dir_all(&updates_dir)
        .map_err(|e| format!("Gagal membuat folder updates: {e}"))?;

    let _ = progress_tx.send((Some(2.0), format!("Mengunduh {}...", info.asset_name)));

    let client = reqwest::Client::builder()
        .user_agent(format!("Clipper/{APP_VERSION}"))
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .map_err(|e| format!("Gagal membuat HTTP client unduhan: {e}"))?;

    let resp = client
        .get(&info.download_url)
        .send()
        .await
        .map_err(|e| format!("Gagal mengunduh file pembaruan: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!(
            "Server unduhan pembaruan gagal (HTTP {}).",
            resp.status().as_u16()
        ));
    }

    let total_bytes = resp.content_length().unwrap_or(info.asset_size);
    let download_tmp = updates_dir.join(if info.is_zip {
        "clipper_update.zip.tmp"
    } else {
        "clipper_new.exe.tmp"
    });
    let _ = std::fs::remove_file(&download_tmp);

    {
        let mut out = std::fs::File::create(&download_tmp)
            .map_err(|e| format!("Gagal membuat file sementara pembaruan: {e}"))?;
        let mut stream = resp.bytes_stream();
        let mut received = 0_u64;
        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res.map_err(|e| format!("Unduhan pembaruan terputus: {e}"))?;
            out.write_all(&chunk)
                .map_err(|e| format!("Gagal menulis file pembaruan: {e}"))?;
            received = received.saturating_add(chunk.len() as u64);
            if total_bytes > 0 {
                let pct = ((received as f64 / total_bytes as f64) * 90.0) as f32;
                let mb_done = received as f64 / (1024.0 * 1024.0);
                let mb_tot = total_bytes as f64 / (1024.0 * 1024.0);
                let _ = progress_tx.send((
                    Some(pct.clamp(2.0, 90.0)),
                    format!("Mengunduh {mb_done:.1} / {mb_tot:.1} MB..."),
                ));
            }
        }
        let _ = out.flush();
    }

    let staged_exe = updates_dir.join("clipper_new.exe");
    let _ = std::fs::remove_file(&staged_exe);

    if info.is_zip {
        let _ = progress_tx.send((Some(92.0), "Mengekstrak clipper.exe...".to_string()));
        let tmp_clone = download_tmp.clone();
        let staged_clone = staged_exe.clone();
        tokio::task::spawn_blocking(move || -> Result<(), String> {
            let file = std::fs::File::open(&tmp_clone)
                .map_err(|e| format!("Gagal membuka arsip update: {e}"))?;
            let mut archive = zip::ZipArchive::new(file)
                .map_err(|e| format!("Arsip ZIP pembaruan tidak valid: {e}"))?;
            for i in 0..archive.len() {
                let mut entry = archive
                    .by_index(i)
                    .map_err(|e| format!("Gagal membaca entri ZIP: {e}"))?;
                if entry.name().to_ascii_lowercase().ends_with("clipper.exe") {
                    let mut out = std::fs::File::create(&staged_clone)
                        .map_err(|e| format!("Gagal menulis clipper_new.exe: {e}"))?;
                    std::io::copy(&mut entry, &mut out)
                        .map_err(|e| format!("Gagal mengekstrak clipper.exe: {e}"))?;
                    return Ok(());
                }
            }
            Err("clipper.exe tidak ditemukan di dalam arsip update.".to_string())
        })
        .await
        .map_err(|e| format!("Task ekstrak pembaruan gagal: {e}"))??;
        let _ = std::fs::remove_file(&download_tmp);
    } else {
        std::fs::rename(&download_tmp, &staged_exe)
            .map_err(|e| format!("Gagal menyiapkan file pembaruan: {e}"))?;
    }

    // Verify PE signature ("MZ") and realistic binary size (> 512 KB)
    let meta = std::fs::metadata(&staged_exe)
        .map_err(|e| format!("Gagal memeriksa file pembaruan: {e}"))?;
    if meta.len() < 512 * 1024 {
        let _ = std::fs::remove_file(&staged_exe);
        return Err("File pembaruan terlalu kecil atau korup.".to_string());
    }
    let mut header = [0u8; 2];
    {
        let mut f = std::fs::File::open(&staged_exe)
            .map_err(|e| format!("Gagal memverifikasi header file pembaruan: {e}"))?;
        f.read_exact(&mut header)
            .map_err(|e| format!("Header executable pembaruan tidak valid: {e}"))?;
    }
    if &header != b"MZ" {
        let _ = std::fs::remove_file(&staged_exe);
        return Err("File pembaruan bukan executable Windows (.exe) yang valid.".to_string());
    }

    let _ = progress_tx.send((Some(100.0), "Siap dipasang — memulai ulang...".to_string()));
    Ok(staged_exe)
}

/// Spawns a detached Windows batch helper that waits for this process to exit, swaps the binary,
/// relaunches the updated Clipper executable, and cleans up after itself.
pub fn launch_update_installer_and_prepare_exit(staged_exe: &Path) -> Result<(), String> {
    if !staged_exe.is_file() {
        return Err("File executable pembaruan tidak ditemukan.".to_string());
    }
    let current_exe = std::env::current_exe()
        .map_err(|e| format!("Tidak dapat menentukan lokasi aplikasi saat ini: {e}"))?;

    #[cfg(windows)]
    {
        let updates_dir = staged_exe
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(std::env::temp_dir);
        let script_path = updates_dir.join("apply_update.cmd");
        let pid = std::process::id();
        let cur_str = current_exe.display().to_string();
        let new_str = staged_exe.display().to_string();
        let old_str = format!("{cur_str}.old");

        let bat = format!(
            "@echo off\r\n\
             setlocal\r\n\
             :waitloop\r\n\
             tasklist /FI \"PID eq {pid}\" 2>NUL | find \"{pid}\" >NUL\r\n\
             if not errorlevel 1 (\r\n\
                 timeout /t 1 /nobreak >NUL\r\n\
                 goto waitloop\r\n\
             )\r\n\
             if exist \"{old_str}\" del /F /Q \"{old_str}\" >NUL 2>&1\r\n\
             move /Y \"{cur_str}\" \"{old_str}\" >NUL 2>&1\r\n\
             move /Y \"{new_str}\" \"{cur_str}\" >NUL 2>&1\r\n\
             if errorlevel 1 (\r\n\
                 if exist \"{old_str}\" move /Y \"{old_str}\" \"{cur_str}\" >NUL 2>&1\r\n\
                 exit /b 1\r\n\
             )\r\n\
             if exist \"{old_str}\" del /F /Q \"{old_str}\" >NUL 2>&1\r\n\
             start \"\" \"{cur_str}\"\r\n\
             del \"%~f0\" >NUL 2>&1\r\n"
        );
        std::fs::write(&script_path, bat)
            .map_err(|e| format!("Gagal membuat skrip pembaruan: {e}"))?;

        Command::new("cmd.exe")
            .args(["/C", &script_path.display().to_string()])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("Gagal menjalankan skrip pembaruan: {e}"))?;
        return Ok(());
    }

    #[cfg(not(windows))]
    {
        let _ = current_exe;
        Err("Pembaruan otomatis dalam aplikasi saat ini hanya mendukung Windows.".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semver_comparison() {
        assert_eq!(parse_semver("v0.2.0"), Some((0, 2, 0)));
        assert_eq!(parse_semver("0.3.1-beta"), Some((0, 3, 1)));
        assert!(is_newer_version("v0.2.1", "0.2.0"));
        assert!(is_newer_version("v0.3.0", "0.2.0"));
        assert!(!is_newer_version("v0.2.0", "0.2.0"));
        assert!(!is_newer_version("v0.1.5", "0.2.0"));
    }

    #[test]
    fn test_select_windows_release_asset() {
        let json = serde_json::json!({
            "tag_name": "v0.3.0",
            "body": "Fitur Editor & Parallel Render",
            "assets": [
                {
                    "name": "Clipper-v0.3.0-windows-x64.zip",
                    "browser_download_url": "https://example.com/Clipper-v0.3.0-windows-x64.zip",
                    "size": 12000000
                },
                {
                    "name": "clipper.exe",
                    "browser_download_url": "https://example.com/clipper.exe",
                    "size": 11500000
                }
            ]
        });
        let info = select_windows_release_asset(&json).expect("asset selected");
        assert_eq!(info.version, "0.3.0");
        assert_eq!(info.asset_name, "clipper.exe");
        assert!(!info.is_zip);

        let zip_only = serde_json::json!({
            "tag_name": "v0.3.1",
            "assets": [
                {
                    "name": "Clipper-v0.3.1-windows-x64.zip",
                    "browser_download_url": "https://example.com/Clipper.zip",
                    "size": 12000000
                }
            ]
        });
        let info_zip = select_windows_release_asset(&zip_only).expect("zip fallback");
        assert!(info_zip.is_zip);
        assert_eq!(info_zip.asset_name, "Clipper-v0.3.1-windows-x64.zip");
    }
}
