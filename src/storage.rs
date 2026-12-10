use directories::ProjectDirs;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StorageCategory {
    pub bytes: u64,
    pub file_count: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StorageBreakdown {
    pub download_cache: StorageCategory,
    pub editor_media_cache: StorageCategory,
    pub tools_bin_and_models: StorageCategory,
    pub local_ai_ollama: StorageCategory,
    pub output_folder: StorageCategory,
    pub free_disk_bytes: u64,
    pub total_disk_bytes: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CleanResult {
    pub freed_bytes: u64,
    pub deleted_files: usize,
}

pub fn app_data_local_dir() -> Option<PathBuf> {
    ProjectDirs::from("com", "Clipper", "Clipper").map(|d| d.data_local_dir().to_path_buf())
}

pub fn format_bytes_human(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

/// Queries free and total bytes on the volume containing `path`.
pub fn detect_disk_space(path: &Path) -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        extern "system" {
            fn GetDiskFreeSpaceExW(
                lp_directory_name: *const u16,
                lp_free_bytes_available_to_caller: *mut u64,
                lp_total_number_of_bytes: *mut u64,
                lp_total_number_of_free_bytes: *mut u64,
            ) -> i32;
        }
        let mut probe = path;
        while !probe.exists() {
            match probe.parent() {
                Some(p) => probe = p,
                None => break,
            }
        }
        let wide: Vec<u16> = probe
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut avail = 0_u64;
        let mut total = 0_u64;
        let mut free = 0_u64;
        let ok = unsafe {
            GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free)
        };
        if ok != 0 {
            return Some((avail, total));
        }
    }
    let _ = path;
    None
}

fn dir_usage(path: &Path) -> StorageCategory {
    let mut cat = StorageCategory::default();
    if !path.is_dir() {
        return cat;
    }
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if let Ok(meta) = entry.metadata() {
                cat.bytes = cat.bytes.saturating_add(meta.len());
                cat.file_count += 1;
            }
        }
    }
    cat
}

fn merge_cat(a: StorageCategory, b: StorageCategory) -> StorageCategory {
    StorageCategory {
        bytes: a.bytes.saturating_add(b.bytes),
        file_count: a.file_count + b.file_count,
    }
}

/// Returns true only for known temporary / intermediate Clipper cache files.
pub fn is_temp_download_cache_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.starts_with("_clipper_")
        || lower.ends_with(".part")
        || lower.ends_with(".ytdl")
        || lower.ends_with("._direct_tmp.mp4")
        || lower.contains("._clipper_tmp_")
        || lower.ends_with(".tmp")
}

fn scan_temp_files_in_dir(dir: &Path) -> StorageCategory {
    let mut cat = StorageCategory::default();
    if !dir.is_dir() {
        return cat;
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(d) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if is_temp_download_cache_file(&p) {
                if let Ok(meta) = entry.metadata() {
                    cat.bytes = cat.bytes.saturating_add(meta.len());
                    cat.file_count += 1;
                }
            }
        }
    }
    cat
}

pub fn scan_storage_usage(download_dir: &Path) -> StorageBreakdown {
    let mut b = StorageBreakdown {
        output_folder: dir_usage(download_dir),
        download_cache: scan_temp_files_in_dir(download_dir),
        ..StorageBreakdown::default()
    };

    if let Some(local_dir) = app_data_local_dir() {
        b.download_cache = merge_cat(b.download_cache, dir_usage(&local_dir.join("cache")));
        b.download_cache = merge_cat(b.download_cache, dir_usage(&local_dir.join("updates")));
        b.editor_media_cache = dir_usage(&local_dir.join("projects").join("media"));
        let bin_cat = dir_usage(&local_dir.join("bin"));
        let models_cat = dir_usage(&local_dir.join("models"));
        b.tools_bin_and_models = merge_cat(bin_cat, models_cat);
        b.local_ai_ollama = dir_usage(&local_dir.join("ollama"));

        if let Some((free, total)) = detect_disk_space(&local_dir) {
            b.free_disk_bytes = free;
            b.total_disk_bytes = total;
        }
    }

    if b.total_disk_bytes == 0 {
        if let Some((free, total)) = detect_disk_space(download_dir) {
            b.free_disk_bytes = free;
            b.total_disk_bytes = total;
        }
    }

    b
}

/// Cleans temporary files inside `download_dir` plus `AppData/cache` and `AppData/updates`.
/// Never removes normal `.mp4` / `.mp3` / `.srt` outputs.
pub fn clean_download_cache(download_dir: &Path) -> CleanResult {
    let mut res = CleanResult::default();
    if let Some(local_dir) = app_data_local_dir() {
        for sub in ["cache", "updates"] {
            let p = local_dir.join(sub);
            if p.is_dir() {
                res = merge_clean(res, remove_dir_contents(&p));
            }
        }
    }
    res = merge_clean(res, clean_temp_files_in_output_dir(download_dir));
    res
}

pub fn clean_temp_files_in_output_dir(download_dir: &Path) -> CleanResult {
    let mut res = CleanResult::default();
    if !download_dir.is_dir() {
        return res;
    }
    let mut stack = vec![download_dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(d) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if is_temp_download_cache_file(&p) {
                let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                if std::fs::remove_file(&p).is_ok() {
                    res.freed_bytes = res.freed_bytes.saturating_add(sz);
                    res.deleted_files += 1;
                }
            }
        }
    }
    res
}

/// Cleans Editor base-media folders. If `clean_all` is false, cleans only orphaned project folders.
pub fn clean_editor_media_cache(
    active_project_ids: &HashSet<String>,
    clean_all: bool,
) -> CleanResult {
    let mut res = CleanResult::default();
    let Some(local_dir) = app_data_local_dir() else {
        return res;
    };
    let media_root = local_dir.join("projects").join("media");
    let Ok(entries) = std::fs::read_dir(&media_root) else {
        return res;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let dir_name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        if clean_all || !active_project_ids.contains(&dir_name) {
            let cat = dir_usage(&p);
            if std::fs::remove_dir_all(&p).is_ok() {
                res.freed_bytes = res.freed_bytes.saturating_add(cat.bytes);
                res.deleted_files += cat.file_count;
            }
        }
    }
    res
}

fn remove_dir_contents(dir: &Path) -> CleanResult {
    let mut res = CleanResult::default();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return res;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let cat = dir_usage(&p);
            if std::fs::remove_dir_all(&p).is_ok() {
                res.freed_bytes = res.freed_bytes.saturating_add(cat.bytes);
                res.deleted_files += cat.file_count;
            }
        } else {
            let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
            if std::fs::remove_file(&p).is_ok() {
                res.freed_bytes = res.freed_bytes.saturating_add(sz);
                res.deleted_files += 1;
            }
        }
    }
    res
}

fn merge_clean(a: CleanResult, b: CleanResult) -> CleanResult {
    CleanResult {
        freed_bytes: a.freed_bytes.saturating_add(b.freed_bytes),
        deleted_files: a.deleted_files + b.deleted_files,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_clean_temp_files_preserves_real_outputs() {
        let tmp = std::env::temp_dir().join(format!(
            "clipper_storage_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::create_dir_all(&tmp);

        let real_mp4 = tmp.join("Podcast Seru - Part 1.mp4");
        let real_srt = tmp.join("Podcast Seru - Part 1.srt");
        let temp_a = tmp.join("_clipper_sub_fetch.id.vtt");
        let temp_b = tmp.join("video.mp4._direct_tmp.mp4");
        let temp_c = tmp.join("part.mp4.part");
        let temp_d = tmp.join("render._clipper_tmp_0.mp4");

        std::fs::write(&real_mp4, vec![1u8; 64]).unwrap();
        std::fs::write(&real_srt, vec![2u8; 32]).unwrap();
        std::fs::write(&temp_a, vec![3u8; 100]).unwrap();
        std::fs::write(&temp_b, vec![4u8; 200]).unwrap();
        std::fs::write(&temp_c, vec![5u8; 300]).unwrap();
        std::fs::write(&temp_d, vec![6u8; 400]).unwrap();

        let cleaned = clean_temp_files_in_output_dir(&tmp);
        assert_eq!(cleaned.deleted_files, 4);
        assert_eq!(cleaned.freed_bytes, 1000);
        assert!(real_mp4.is_file());
        assert!(real_srt.is_file());
        assert!(!temp_a.exists());
        assert!(!temp_b.exists());
        assert!(!temp_c.exists());
        assert!(!temp_d.exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_format_bytes_human() {
        assert_eq!(format_bytes_human(512), "512 B");
        assert_eq!(format_bytes_human(2048), "2 KB");
        assert_eq!(format_bytes_human(5 * 1024 * 1024), "5.0 MB");
    }
}
