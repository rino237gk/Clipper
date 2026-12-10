use crate::captions::TimedWord;
use crate::config::{AspectRatioMode, SubtitleStyleConfig, WebcamCorner};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static ID_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ProjectStatus {
    #[default]
    Draft,
    Rendered,
}

impl ProjectStatus {
    pub fn label(self) -> &'static str {
        match self {
            ProjectStatus::Draft => "Draft",
            ProjectStatus::Rendered => "Selesai Dirender",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedClipPart {
    pub label: String,
    pub start_sec: f64,
    pub end_sec: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptionSegment {
    pub id: u64,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub words: Vec<TimedWord>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoCutSegment {
    pub id: u64,
    pub src_start: f64,
    pub src_end: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhotoOverlay {
    pub id: u64,
    pub path: PathBuf,
    pub label: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub pos_x_pct: f32,
    pub pos_y_pct: f32,
    pub scale_pct: f32,
    pub opacity: f32,
}

impl Default for PhotoOverlay {
    fn default() -> Self {
        Self {
            id: 1,
            path: PathBuf::new(),
            label: "Foto".to_string(),
            start_sec: 0.0,
            end_sec: 3.0,
            pos_x_pct: 50.0,
            pos_y_pct: 30.0,
            scale_pct: 32.0,
            opacity: 1.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EditableClip {
    pub id: String,
    pub label: String,
    pub base_video_path: PathBuf,
    pub rendered_video_path: Option<PathBuf>,
    pub aspect_ratio: AspectRatioMode,
    pub webcam_corner: WebcamCorner,
    pub vf_base: Option<String>,
    pub sendcmd_work_dir: Option<PathBuf>,
    pub duration_sec: f64,
    pub width: u32,
    pub height: u32,
    pub source_width: u32,
    pub source_height: u32,
    pub segments: Vec<CaptionSegment>,
    pub subtitle_style: SubtitleStyleConfig,
    pub video_cuts: Vec<VideoCutSegment>,
    pub photo_overlays: Vec<PhotoOverlay>,
    pub exported_paths: Vec<PathBuf>,
    pub is_rendered: bool,
    pub updated_at_unix: u64,
}

impl Default for EditableClip {
    fn default() -> Self {
        Self {
            id: String::new(),
            label: "Klip 1".to_string(),
            base_video_path: PathBuf::new(),
            rendered_video_path: None,
            aspect_ratio: AspectRatioMode::Original,
            webcam_corner: WebcamCorner::AutoFace,
            vf_base: None,
            sendcmd_work_dir: None,
            duration_sec: 0.0,
            width: 1920,
            height: 1080,
            source_width: 0,
            source_height: 0,
            segments: Vec::new(),
            subtitle_style: SubtitleStyleConfig::default(),
            video_cuts: Vec::new(),
            photo_overlays: Vec::new(),
            exported_paths: Vec::new(),
            is_rendered: false,
            updated_at_unix: now_unix_secs(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClipProject {
    pub id: String,
    pub title: String,
    pub status: ProjectStatus,
    pub created_at_unix: u64,
    pub updated_at_unix: u64,
    pub source_url: String,
    pub source_is_local: bool,
    pub source_duration_sec: f64,
    pub clip_parts: Vec<SavedClipPart>,
    pub clips: Vec<EditableClip>,
}

impl Default for ClipProject {
    fn default() -> Self {
        let now = now_unix_secs();
        Self {
            id: generate_project_id(),
            title: "Proyek Baru".to_string(),
            status: ProjectStatus::Draft,
            created_at_unix: now,
            updated_at_unix: now,
            source_url: String::new(),
            source_is_local: false,
            source_duration_sec: 0.0,
            clip_parts: Vec::new(),
            clips: Vec::new(),
        }
    }
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn generate_project_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("prj_{ms}_{seq}")
}

pub fn generate_clip_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("clp_{ms}_{seq}")
}

/// Groups word-level timestamps into readable 3-6 word / sentence segments while keeping original word timings.
pub fn segments_from_timed_words(words: &[TimedWord]) -> Vec<CaptionSegment> {
    if words.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut i = 0_usize;
    let mut seg_id = 1_u64;

    while i < words.len() {
        let start = words[i].start.max(0.0);
        let mut end = words[i].end.max(start + 0.06);
        let mut group = vec![words[i].clone()];
        let mut char_len = words[i].text.chars().count();
        let mut j = i + 1;

        while j < words.len() && group.len() < 6 {
            let pause = words[j].start - end;
            let next_len = char_len + 1 + words[j].text.chars().count();
            let prev_ends_sentence = group
                .last()
                .is_some_and(|w| w.text.ends_with('.') || w.text.ends_with('!') || w.text.ends_with('?'));
            if pause > 0.55 || next_len > 38 || prev_ends_sentence {
                break;
            }
            end = words[j].end.max(end + 0.05);
            char_len = next_len;
            group.push(words[j].clone());
            j += 1;
        }

        let text = group
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        out.push(CaptionSegment {
            id: seg_id,
            start,
            end: end.max(start + 0.1),
            text,
            words: group,
        });
        seg_id += 1;
        i = j;
    }

    out
}

/// Recomputes per-word timestamps proportionally across `seg.start..seg.end` after a user edits text or timing.
pub fn recompute_segment_words(seg: &mut CaptionSegment) {
    seg.start = seg.start.max(0.0);
    if seg.end <= seg.start + 0.05 {
        seg.end = seg.start + 0.20;
    }
    let tokens: Vec<&str> = seg.text.split_whitespace().collect();
    if tokens.is_empty() {
        seg.words.clear();
        return;
    }

    let total_dur = (seg.end - seg.start).max(0.05 * tokens.len() as f64);
    let weights: Vec<usize> = tokens
        .iter()
        .map(|t| t.chars().filter(|c| c.is_alphanumeric()).count().max(2))
        .collect();
    let weight_sum: f64 = weights.iter().sum::<usize>().max(1) as f64;

    let mut words = Vec::with_capacity(tokens.len());
    let mut cursor = seg.start;
    let count = tokens.len();
    for (idx, (tok, w)) in tokens.iter().zip(weights.iter()).enumerate() {
        let slice = if idx + 1 == count {
            (seg.end - cursor).max(0.05)
        } else {
            (total_dur * (*w as f64 / weight_sum)).max(0.05)
        };
        let end = (cursor + slice).max(cursor + 0.05);
        words.push(TimedWord {
            start: cursor,
            end,
            text: (*tok).to_string(),
        });
        cursor = end;
    }
    seg.end = words.last().map(|w| w.end).unwrap_or(seg.end);
    seg.words = words;
}

/// Flattens edited caption segments into a continuous `TimedWord` list for preview and ASS export.
pub fn segments_to_timed_words(segments: &[CaptionSegment]) -> Vec<TimedWord> {
    let mut sorted = segments.to_vec();
    sorted.sort_by(|a, b| a.start.total_cmp(&b.start));

    let mut out = Vec::new();
    for mut seg in sorted {
        let trimmed = seg.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let joined_words = seg
            .words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let need_recompute = seg.words.is_empty()
            || joined_words != trimmed
            || seg.words.first().is_some_and(|w| (w.start - seg.start).abs() > 0.08)
            || seg.words.last().is_some_and(|w| (w.end - seg.end).abs() > 0.08);
        if need_recompute {
            recompute_segment_words(&mut seg);
        }
        out.extend(seg.words);
    }
    crate::captions::sanitize_and_normalize_timed_words(out)
}

pub fn next_segment_id(segments: &[CaptionSegment]) -> u64 {
    segments.iter().map(|s| s.id).max().unwrap_or(0) + 1
}

/// Splits a multi-word segment into two consecutive segments at midpoint.
pub fn split_segment(segments: &mut Vec<CaptionSegment>, idx: usize) -> bool {
    if idx >= segments.len() {
        return false;
    }
    let tokens: Vec<String> = segments[idx]
        .text
        .split_whitespace()
        .map(str::to_string)
        .collect();
    if tokens.len() < 2 {
        return false;
    }

    let mid = tokens.len() / 2;
    let first_text = tokens[..mid].join(" ");
    let second_text = tokens[mid..].join(" ");
    let s = segments[idx].start;
    let e = segments[idx].end.max(s + 0.2);
    let ratio = (mid as f64) / (tokens.len() as f64);
    let split_t = s + (e - s) * ratio;

    let new_id = next_segment_id(segments);
    let mut left = CaptionSegment {
        id: segments[idx].id,
        start: s,
        end: split_t.max(s + 0.1),
        text: first_text,
        words: Vec::new(),
    };
    let mut right = CaptionSegment {
        id: new_id,
        start: split_t,
        end: e.max(split_t + 0.1),
        text: second_text,
        words: Vec::new(),
    };
    recompute_segment_words(&mut left);
    recompute_segment_words(&mut right);
    segments[idx] = left;
    segments.insert(idx + 1, right);
    true
}

/// Merges `segments[idx]` with `segments[idx + 1]`.
pub fn merge_segment_with_next(segments: &mut Vec<CaptionSegment>, idx: usize) -> bool {
    if idx + 1 >= segments.len() {
        return false;
    }
    let next = segments.remove(idx + 1);
    let cur = &mut segments[idx];
    cur.end = cur.end.max(next.end);
    let left_t = cur.text.trim();
    let right_t = next.text.trim();
    cur.text = match (left_t.is_empty(), right_t.is_empty()) {
        (true, _) => right_t.to_string(),
        (false, true) => left_t.to_string(),
        (false, false) => format!("{left_t} {right_t}"),
    };
    recompute_segment_words(cur);
    true
}

/// Returns normalized non-empty video cut segments spanning `0..clip.duration_sec` when unset.
pub fn normalized_video_cuts(clip: &EditableClip) -> Vec<VideoCutSegment> {
    let valid: Vec<VideoCutSegment> = clip
        .video_cuts
        .iter()
        .filter(|c| c.src_end > c.src_start + 0.04)
        .cloned()
        .collect();
    if valid.is_empty() {
        vec![VideoCutSegment {
            id: 1,
            src_start: 0.0,
            src_end: clip.duration_sec.max(0.1),
        }]
    } else {
        valid
    }
}

/// Ensures `clip.video_cuts` has at least one full-duration segment before performing cut edits.
pub fn ensure_video_cuts(clip: &mut EditableClip) {
    if clip.video_cuts.iter().all(|c| c.src_end <= c.src_start + 0.04) {
        clip.video_cuts = normalized_video_cuts(clip);
    }
}

/// Total playable/exportable duration of the clip after video cuts are applied.
pub fn effective_timeline_duration(clip: &EditableClip) -> f64 {
    normalized_video_cuts(clip)
        .iter()
        .map(|c| (c.src_end - c.src_start).max(0.0))
        .sum::<f64>()
        .max(0.1)
}

/// Returns `true` when the user split/deleted/trimmed segments away from the full untouched clip.
pub fn has_custom_video_cuts(clip: &EditableClip) -> bool {
    let cuts = normalized_video_cuts(clip);
    if cuts.len() != 1 {
        return true;
    }
    let dur = clip.duration_sec.max(0.1);
    cuts[0].src_start > 0.05 || (dur - cuts[0].src_end).abs() > 0.05
}

/// Maps an edited timeline timestamp onto `(cut_idx, src_time, cut_tl_start, cut_tl_end)`.
pub fn timeline_to_source_time(
    cuts: &[VideoCutSegment],
    timeline_sec: f64,
) -> Option<(usize, f64, f64, f64)> {
    if cuts.is_empty() {
        return None;
    }
    let t = timeline_sec.max(0.0);
    let mut cursor = 0.0_f64;
    for (idx, cut) in cuts.iter().enumerate() {
        let len = (cut.src_end - cut.src_start).max(0.0);
        let tl_end = cursor + len;
        if t <= tl_end + 1e-6 || idx + 1 == cuts.len() {
            let local_offset = (t - cursor).clamp(0.0, len);
            return Some((idx, cut.src_start + local_offset, cursor, tl_end));
        }
        cursor = tl_end;
    }
    None
}

/// Splits the video cut covering `timeline_sec` into two halves when both sides are >= 0.20s.
/// Returns the index of the newly created right-hand cut segment.
pub fn split_video_cut_at(clip: &mut EditableClip, timeline_sec: f64) -> Option<usize> {
    ensure_video_cuts(clip);
    let (idx, src_t, _, _) = timeline_to_source_time(&clip.video_cuts, timeline_sec)?;
    let cut = clip.video_cuts[idx].clone();
    if src_t - cut.src_start < 0.20 || cut.src_end - src_t < 0.20 {
        return None;
    }
    let next_id = clip.video_cuts.iter().map(|c| c.id).max().unwrap_or(0) + 1;
    clip.video_cuts[idx].src_end = src_t;
    clip.video_cuts.insert(
        idx + 1,
        VideoCutSegment {
            id: next_id,
            src_start: src_t,
            src_end: cut.src_end,
        },
    );
    Some(idx + 1)
}

fn ripple_range_after_delete(
    start: f64,
    end: f64,
    del_start: f64,
    del_end: f64,
) -> Option<(f64, f64)> {
    let del_len = (del_end - del_start).max(0.0);
    if del_len <= 0.0 {
        return Some((start, end));
    }
    if end <= del_start + 0.01 {
        return Some((start, end));
    }
    if start >= del_end - 0.01 {
        let ns = (start - del_len).max(0.0);
        let ne = (end - del_len).max(ns + 0.08);
        return Some((ns, ne));
    }
    if start >= del_start - 0.01 && end <= del_end + 0.01 {
        return None;
    }
    let ns = if start < del_start { start } else { del_start };
    let ne = if end > del_end { end - del_len } else { del_start };
    if ne - ns >= 0.08 {
        Some((ns.max(0.0), ne))
    } else {
        None
    }
}

/// Deletes `cut_idx` (refusing if it is the last remaining video segment) and ripple-shifts
/// caption segments and photo overlays to match the shortened timeline.
pub fn delete_video_cut(clip: &mut EditableClip, cut_idx: usize) -> bool {
    ensure_video_cuts(clip);
    if clip.video_cuts.len() <= 1 || cut_idx >= clip.video_cuts.len() {
        return false;
    }
    let del_tl_start: f64 = clip.video_cuts[..cut_idx]
        .iter()
        .map(|c| (c.src_end - c.src_start).max(0.0))
        .sum();
    let del_len = (clip.video_cuts[cut_idx].src_end - clip.video_cuts[cut_idx].src_start).max(0.0);
    let del_tl_end = del_tl_start + del_len;
    clip.video_cuts.remove(cut_idx);

    let mut new_segs = Vec::with_capacity(clip.segments.len());
    for mut seg in clip.segments.drain(..) {
        if let Some((ns, ne)) = ripple_range_after_delete(seg.start, seg.end, del_tl_start, del_tl_end) {
            let changed = (ns - seg.start).abs() > 1e-4 || (ne - seg.end).abs() > 1e-4;
            seg.start = ns;
            seg.end = ne;
            if changed {
                recompute_segment_words(&mut seg);
            }
            new_segs.push(seg);
        }
    }
    clip.segments = new_segs;

    let mut new_photos = Vec::with_capacity(clip.photo_overlays.len());
    for mut p in clip.photo_overlays.drain(..) {
        if let Some((ns, ne)) = ripple_range_after_delete(p.start_sec, p.end_sec, del_tl_start, del_tl_end) {
            p.start_sec = ns;
            p.end_sec = ne;
            new_photos.push(p);
        }
    }
    clip.photo_overlays = new_photos;
    true
}

/// Resets `clip.video_cuts` back to the full untrimmed source duration.
pub fn reset_video_cuts(clip: &mut EditableClip) {
    clip.video_cuts = vec![VideoCutSegment {
        id: 1,
        src_start: 0.0,
        src_end: clip.duration_sec.max(0.1),
    }];
}

pub fn next_photo_overlay_id(overlays: &[PhotoOverlay]) -> u64 {
    overlays.iter().map(|o| o.id).max().unwrap_or(0) + 1
}

/// Formats edited segments as a standard `.srt` file.
#[cfg(test)]
pub fn segments_to_srt(segments: &[CaptionSegment]) -> String {
    use crate::time_utils::format_srt_timestamp;
    use std::fmt::Write as _;
    let mut out = String::new();
    let mut cue_idx = 1_usize;
    for seg in segments {
        let txt = seg.text.trim();
        if txt.is_empty() {
            continue;
        }
        let _ = writeln!(
            out,
            "{cue_idx}\n{} --> {}\n{}\n",
            format_srt_timestamp(seg.start.max(0.0)),
            format_srt_timestamp(seg.end.max(seg.start + 0.1)),
            txt
        );
        cue_idx += 1;
    }
    out.trim_end().to_string()
}

/// Returns `%LOCALAPPDATA%\Clipper\Clipper\data\projects` (or platform equivalent).
pub fn projects_root_dir() -> Option<PathBuf> {
    ProjectDirs::from("com", "Clipper", "Clipper")
        .map(|dirs| dirs.data_local_dir().join("projects"))
}

/// Returns `%LOCALAPPDATA%\Clipper\Clipper\data\projects\media\<project_id>`.
pub fn project_media_dir(project_id: &str) -> Option<PathBuf> {
    let clean_id = crate::time_utils::sanitize_filename(project_id);
    if clean_id.is_empty() {
        return None;
    }
    projects_root_dir().map(|r| r.join("media").join(clean_id))
}

fn project_json_path(root: &Path, project_id: &str) -> PathBuf {
    let clean_id = crate::time_utils::sanitize_filename(project_id);
    root.join(format!("{clean_id}.json"))
}

pub fn list_projects() -> Vec<ClipProject> {
    let Some(root) = projects_root_dir() else {
        return Vec::new();
    };
    list_projects_in_dir(&root)
}

pub fn list_projects_in_dir(root: &Path) -> Vec<ClipProject> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut projects = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let is_json = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        if !is_json || !path.is_file() {
            continue;
        }
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(prj) = serde_json::from_str::<ClipProject>(&raw) {
                projects.push(prj);
            }
        }
    }
    projects.sort_by(|a, b| b.updated_at_unix.cmp(&a.updated_at_unix));
    projects
}

pub fn save_project_atomic(project: &ClipProject) -> Result<PathBuf, String> {
    let root = projects_root_dir()
        .ok_or_else(|| "Folder AppData tidak tersedia untuk menyimpan proyek.".to_string())?;
    save_project_atomic_in_dir(&root, project)
}

pub fn save_project_atomic_in_dir(root: &Path, project: &ClipProject) -> Result<PathBuf, String> {
    std::fs::create_dir_all(root).map_err(|e| format!("Gagal membuat folder proyek: {e}"))?;
    let target = project_json_path(root, &project.id);
    let tmp = target.with_extension("json.tmp");
    let json = serde_json::to_string_pretty(project)
        .map_err(|e| format!("Gagal serialisasi proyek: {e}"))?;
    std::fs::write(&tmp, json).map_err(|e| format!("Gagal menulis file proyek sementara: {e}"))?;
    if target.exists() {
        let _ = std::fs::remove_file(&target);
    }
    std::fs::rename(&tmp, &target).map_err(|e| format!("Gagal menyimpan proyek: {e}"))?;
    Ok(target)
}

pub fn delete_project(project_id: &str, delete_media: bool) -> Result<(), String> {
    let Some(root) = projects_root_dir() else {
        return Ok(());
    };
    let path = project_json_path(&root, project_id);
    if path.is_file() {
        std::fs::remove_file(&path).map_err(|e| format!("Gagal menghapus file proyek: {e}"))?;
    }
    if delete_media {
        if let Some(media) = project_media_dir(project_id) {
            if media.exists() {
                let _ = std::fs::remove_dir_all(media);
            }
        }
    }
    Ok(())
}

/// Copies a rendered video (plus sibling `.srt` if present) into `export_dir`, avoiding overwrite collisions.
pub fn copy_to_custom_export_dir(src_video: &Path, export_dir: &Path) -> Result<PathBuf, String> {
    if !src_video.is_file() {
        return Err(format!(
            "File video sumber tidak ditemukan: {}",
            src_video.display()
        ));
    }
    if src_video.parent() == Some(export_dir) {
        return Ok(src_video.to_path_buf());
    }
    std::fs::create_dir_all(export_dir)
        .map_err(|e| format!("Gagal membuat folder export tujuan: {e}"))?;

    let stem = src_video
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("clip");
    let ext = src_video
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("mp4");

    let mut dest = export_dir.join(format!("{stem}.{ext}"));
    let mut counter = 2_usize;
    while dest.exists() {
        dest = export_dir.join(format!("{stem} ({counter}).{ext}"));
        counter += 1;
    }

    std::fs::copy(src_video, &dest).map_err(|e| format!("Gagal menyalin hasil ke folder export: {e}"))?;

    let sibling_srt = src_video.with_extension("srt");
    if sibling_srt.is_file() {
        let dest_srt = dest.with_extension("srt");
        let _ = std::fs::copy(&sibling_srt, &dest_srt);
    }

    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_segments_grouping_edit_split_merge_and_srt() {
        let words = vec![
            TimedWord { start: 0.2, end: 0.6, text: "Halo".into() },
            TimedWord { start: 0.6, end: 1.1, text: "semua!".into() },
            TimedWord { start: 1.5, end: 2.0, text: "Ayo".into() },
            TimedWord { start: 2.0, end: 2.5, text: "kita".into() },
            TimedWord { start: 2.5, end: 3.1, text: "mulai".into() },
            TimedWord { start: 3.1, end: 3.6, text: "sekarang".into() },
        ];

        let mut segs = segments_from_timed_words(&words);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].text, "Halo semua!");
        assert_eq!(segs[1].text, "Ayo kita mulai sekarang");

        // Edit text and verify flattened words retime cleanly
        segs[0].text = "Selamat datang semuanya".to_string();
        let flattened = segments_to_timed_words(&segs);
        assert_eq!(flattened[0].text, "Selamat");
        assert_eq!(flattened[2].text, "semuanya");

        // Split segment 1 ("Ayo kita mulai sekarang")
        assert!(split_segment(&mut segs, 1));
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[1].text, "Ayo kita");
        assert_eq!(segs[2].text, "mulai sekarang");

        // Merge back
        assert!(merge_segment_with_next(&mut segs, 1));
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[1].text, "Ayo kita mulai sekarang");

        let srt = segments_to_srt(&segs);
        assert!(srt.contains("Selamat datang semuanya"));
        assert!(srt.contains("Ayo kita mulai sekarang"));
    }

    #[test]
    fn test_project_atomic_save_load_and_export_copy() {
        let tmp = std::env::temp_dir().join(format!(
            "clipper_prj_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let prj_dir = tmp.join("projects");
        let export_dir = tmp.join("exports");
        let _ = std::fs::create_dir_all(&tmp);

        let mut prj = ClipProject::default();
        prj.title = "Sesi Uji Coba".to_string();
        prj.status = ProjectStatus::Rendered;
        prj.clips.push(EditableClip {
            id: generate_clip_id(),
            label: "Part 1".to_string(),
            is_rendered: true,
            ..EditableClip::default()
        });

        save_project_atomic_in_dir(&prj_dir, &prj).expect("save succeeds");
        let loaded = list_projects_in_dir(&prj_dir);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].title, "Sesi Uji Coba");
        assert_eq!(loaded[0].status, ProjectStatus::Rendered);
        assert_eq!(loaded[0].clips.len(), 1);

        let fake_mp4 = tmp.join("demo.mp4");
        let fake_srt = tmp.join("demo.srt");
        std::fs::write(&fake_mp4, b"mp4bytes").unwrap();
        std::fs::write(&fake_srt, b"srtbytes").unwrap();

        let copied = copy_to_custom_export_dir(&fake_mp4, &export_dir).unwrap();
        assert!(copied.is_file());
        assert!(copied.with_extension("srt").is_file());

        // Second copy creates unique (2) filename
        let copied2 = copy_to_custom_export_dir(&fake_mp4, &export_dir).unwrap();
        assert!(copied2.to_string_lossy().contains("(2)"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_video_cut_split_delete_ripple_and_mapping() {
        let mut clip = EditableClip {
            id: "c1".into(),
            duration_sec: 12.0,
            segments: vec![
                CaptionSegment {
                    id: 1,
                    start: 0.5,
                    end: 2.0,
                    text: "Awal klip".into(),
                    words: Vec::new(),
                },
                CaptionSegment {
                    id: 2,
                    start: 4.0,
                    end: 6.0,
                    text: "Bagian dihapus".into(),
                    words: Vec::new(),
                },
                CaptionSegment {
                    id: 3,
                    start: 8.5,
                    end: 10.5,
                    text: "Akhir klip".into(),
                    words: Vec::new(),
                },
            ],
            photo_overlays: vec![PhotoOverlay {
                id: 1,
                path: PathBuf::from("stiker.png"),
                label: "stiker".into(),
                start_sec: 8.0,
                end_sec: 11.0,
                ..PhotoOverlay::default()
            }],
            ..EditableClip::default()
        };

        assert!(!has_custom_video_cuts(&clip));
        assert!((effective_timeline_duration(&clip) - 12.0).abs() < 1e-6);

        // Split at 3.0s and 7.0s -> [0..3], [3..7], [7..12]
        assert_eq!(split_video_cut_at(&mut clip, 3.0), Some(1));
        assert_eq!(split_video_cut_at(&mut clip, 7.0), Some(2));
        assert_eq!(clip.video_cuts.len(), 3);
        assert!(has_custom_video_cuts(&clip));

        // Delete middle cut [3..7] (4.0s long) -> remaining total 8.0s
        assert!(delete_video_cut(&mut clip, 1));
        assert_eq!(clip.video_cuts.len(), 2);
        assert!((effective_timeline_duration(&clip) - 8.0).abs() < 1e-6);

        // Timeline t=4.0s now maps onto source 8.0s (past the deleted 3..7s gap)
        let (cut_idx, src_t, _, _) = timeline_to_source_time(&clip.video_cuts, 4.0).unwrap();
        assert_eq!(cut_idx, 1);
        assert!((src_t - 8.0).abs() < 1e-6);

        // Caption inside deleted cut is gone; trailing caption & photo shifted back by 4.0s
        assert_eq!(clip.segments.len(), 2);
        assert_eq!(clip.segments[1].text, "Akhir klip");
        assert!((clip.segments[1].start - 4.5).abs() < 1e-6);
        assert!((clip.photo_overlays[0].start_sec - 4.0).abs() < 1e-6);
        assert!((clip.photo_overlays[0].end_sec - 7.0).abs() < 1e-6);

        // Cannot delete down to 0 segments
        assert!(delete_video_cut(&mut clip, 0));
        assert!(!delete_video_cut(&mut clip, 0));
    }
}
