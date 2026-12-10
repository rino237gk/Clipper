use crate::config::{
    builtin_subtitle_templates, AspectRatioMode, SubtitleDisplayMode, SubtitleLang,
    SubtitleStyleConfig, SubtitleStylePreset, WebcamCorner,
};
use crate::editor::active_caption_preview_state;
use crate::preview_player::{
    PlaybackState, PreviewMediaSource, PreviewPlayer, PreviewStartOptions, PORTRAIT_PREVIEW_H,
    PORTRAIT_PREVIEW_W, PREVIEW_H, PREVIEW_W,
};
use crate::projects::{
    delete_video_cut, effective_timeline_duration, has_custom_video_cuts, merge_segment_with_next,
    next_photo_overlay_id, next_segment_id, normalized_video_cuts, now_unix_secs,
    recompute_segment_words, reset_video_cuts, split_segment, split_video_cut_at,
    timeline_to_source_time, CaptionSegment, ClipProject, EditableClip, PhotoOverlay,
    VideoCutSegment,
};
use crate::time_utils::format_timestamp;
use crate::tools::GpuEncoder;
use crate::ui::{
    lime_button, secondary_button, toggle_switch, vector_icon_button, MediaIcon, Palette,
    STATUS_AMBER, STATUS_CYAN, STATUS_GREEN, STATUS_RED,
};
use egui::{
    Align, Align2, Color32, ColorImage, CornerRadius, FontFamily, FontId, Layout, Margin, Pos2,
    Rect, RichText, ScrollArea, Sense, Stroke, TextureHandle, TextureOptions, Vec2,
};
use image::imageops::FilterType;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EditorLibraryTab {
    #[default]
    Templates,
    Photos,
    Captions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EditorInspectorTab {
    #[default]
    Text,
    Style,
    ClipAndPhoto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimelineSelection {
    #[default]
    None,
    VideoCut(usize),
    Photo(usize),
    Caption(usize),
}

#[derive(Clone)]
pub struct EditorUndoSnapshot {
    aspect_ratio: AspectRatioMode,
    webcam_corner: WebcamCorner,
    vf_base: Option<String>,
    sendcmd_work_dir: Option<PathBuf>,
    width: u32,
    height: u32,
    video_cuts: Vec<VideoCutSegment>,
    segments: Vec<CaptionSegment>,
    photo_overlays: Vec<PhotoOverlay>,
    subtitle_style: SubtitleStyleConfig,
}

/// Actions emitted by `EditorViewState::render` for `ClipperApp` to run asynchronously.
pub enum EditorAction {
    None,
    ImportPhoto,
    ChangeAspectRatio {
        clip_id: String,
        ratio: AspectRatioMode,
        webcam_corner: WebcamCorner,
    },
    TranscribeWithWhisper {
        clip_id: String,
        video_path: PathBuf,
        lang: SubtitleLang,
    },
    RenderExport {
        clip: EditableClip,
        desired_stem: String,
    },
    CancelExport,
    RequestOpenProjects,
    RequestOpenResults,
    OpenFile(PathBuf),
    RevealFile(PathBuf),
}

pub struct EditorViewState {
    pub project: Option<ClipProject>,
    pub active_clip_idx: usize,

    pub player: PreviewPlayer,
    pub frame_tex: Option<TextureHandle>,
    pub frame_seq: u64,
    pub frame_dims: [usize; 2],
    pub loading_still_frame: bool,
    pub muted: bool,
    pub loop_play: bool,
    pub playhead_sec: f64,
    pub playback_cut_idx: Option<usize>,
    pub playback_cut_tl_start: f64,
    pub playback_cut_src_start: f64,

    pub filmstrip_clip_id: Option<String>,
    pub filmstrip_textures: Vec<TextureHandle>,
    pub loading_filmstrip: bool,

    pub waveform_clip_id: Option<String>,
    pub waveform_bins: Vec<f32>,
    pub loading_waveform: bool,

    pub photo_textures: HashMap<PathBuf, TextureHandle>,
    pub photo_import_notice: Option<(bool, String)>,

    pub library_tab: EditorLibraryTab,
    pub inspector_tab: EditorInspectorTab,
    pub timeline_selection: TimelineSelection,
    pub selected_cut_idx: Option<usize>,
    pub selected_photo_idx: Option<usize>,
    pub selected_seg_idx: Option<usize>,
    pub timeline_zoom: f32,
    pub search_query: String,
    pub whisper_lang: SubtitleLang,

    pub undo_stack: Vec<EditorUndoSnapshot>,
    pub redo_stack: Vec<EditorUndoSnapshot>,

    pub dirty_since: Option<Instant>,
    pub last_autosaved_at: Option<Instant>,
    pub autosave_error: Option<String>,

    pub export_stem: String,
    pub rendering_export: bool,
    pub export_progress_pct: Option<f32>,
    pub export_status_text: String,
    pub export_cancel_tx: Option<oneshot::Sender<()>>,
    pub last_exported_path: Option<PathBuf>,
    pub last_copied_export_path: Option<PathBuf>,
    pub export_error: Option<String>,

    pub transcribing_whisper: bool,
    pub whisper_status: String,
    pub whisper_progress_pct: Option<f32>,
    pub whisper_error: Option<String>,

    pub analyzing_ratio: bool,
    pub ratio_status: String,
}

impl Default for EditorViewState {
    fn default() -> Self {
        Self::new()
    }
}

impl EditorViewState {
    pub fn new() -> Self {
        Self {
            project: None,
            active_clip_idx: 0,
            player: PreviewPlayer::new(),
            frame_tex: None,
            frame_seq: 0,
            frame_dims: [PORTRAIT_PREVIEW_W, PORTRAIT_PREVIEW_H],
            loading_still_frame: false,
            muted: false,
            loop_play: false,
            playhead_sec: 0.0,
            playback_cut_idx: None,
            playback_cut_tl_start: 0.0,
            playback_cut_src_start: 0.0,
            filmstrip_clip_id: None,
            filmstrip_textures: Vec::new(),
            loading_filmstrip: false,
            waveform_clip_id: None,
            waveform_bins: Vec::new(),
            loading_waveform: false,
            photo_textures: HashMap::new(),
            photo_import_notice: None,
            library_tab: EditorLibraryTab::Templates,
            inspector_tab: EditorInspectorTab::Text,
            timeline_selection: TimelineSelection::None,
            selected_cut_idx: Some(0),
            selected_photo_idx: None,
            selected_seg_idx: None,
            timeline_zoom: 1.0,
            search_query: String::new(),
            whisper_lang: SubtitleLang::Id,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            dirty_since: None,
            last_autosaved_at: None,
            autosave_error: None,
            export_stem: String::new(),
            rendering_export: false,
            export_progress_pct: None,
            export_status_text: String::new(),
            export_cancel_tx: None,
            last_exported_path: None,
            last_copied_export_path: None,
            export_error: None,
            transcribing_whisper: false,
            whisper_status: String::new(),
            whisper_progress_pct: None,
            whisper_error: None,
            analyzing_ratio: false,
            ratio_status: String::new(),
        }
    }

    pub fn active_clip(&self) -> Option<&EditableClip> {
        self.project.as_ref()?.clips.get(self.active_clip_idx)
    }

    pub fn active_clip_mut(&mut self) -> Option<&mut EditableClip> {
        let idx = self.active_clip_idx;
        self.project.as_mut()?.clips.get_mut(idx)
    }

    pub fn mark_dirty(&mut self) {
        self.dirty_since = Some(Instant::now());
        if let Some(clip) = self.active_clip_mut() {
            clip.updated_at_unix = now_unix_secs();
        }
        if let Some(ref mut prj) = self.project {
            prj.updated_at_unix = now_unix_secs();
        }
    }

    fn snapshot_current(&self) -> Option<EditorUndoSnapshot> {
        let clip = self.active_clip()?;
        Some(EditorUndoSnapshot {
            aspect_ratio: clip.aspect_ratio,
            webcam_corner: clip.webcam_corner,
            vf_base: clip.vf_base.clone(),
            sendcmd_work_dir: clip.sendcmd_work_dir.clone(),
            width: clip.width,
            height: clip.height,
            video_cuts: clip.video_cuts.clone(),
            segments: clip.segments.clone(),
            photo_overlays: clip.photo_overlays.clone(),
            subtitle_style: clip.subtitle_style.clone(),
        })
    }

    pub fn push_undo_snapshot(&mut self) {
        let Some(snap) = self.snapshot_current() else {
            return;
        };
        if self.undo_stack.len() >= 40 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snap);
        self.redo_stack.clear();
    }

    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        if let Some(cur) = self.snapshot_current() {
            if self.redo_stack.len() >= 40 {
                self.redo_stack.remove(0);
            }
            self.redo_stack.push(cur);
        }
        let mut ratio_changed = false;
        let mut new_is_vert = false;
        if let Some(clip) = self.active_clip_mut() {
            ratio_changed = clip.aspect_ratio != prev.aspect_ratio
                || clip.vf_base != prev.vf_base
                || clip.webcam_corner != prev.webcam_corner;
            clip.aspect_ratio = prev.aspect_ratio;
            clip.webcam_corner = prev.webcam_corner;
            clip.vf_base = prev.vf_base;
            clip.sendcmd_work_dir = prev.sendcmd_work_dir;
            clip.width = prev.width;
            clip.height = prev.height;
            new_is_vert = clip.aspect_ratio.is_vertical();
            clip.video_cuts = prev.video_cuts;
            clip.segments = prev.segments;
            clip.photo_overlays = prev.photo_overlays;
            clip.subtitle_style = prev.subtitle_style;
            let eff = effective_timeline_duration(clip);
            self.playhead_sec = self.playhead_sec.clamp(0.0, eff);
        }
        if ratio_changed {
            self.stop_playback();
            self.frame_tex = None;
            self.filmstrip_clip_id = None;
            self.filmstrip_textures.clear();
            self.frame_dims = if new_is_vert {
                [PORTRAIT_PREVIEW_W, PORTRAIT_PREVIEW_H]
            } else {
                [PREVIEW_W, PREVIEW_H]
            };
        }
        self.selected_cut_idx = Some(0);
        self.selected_photo_idx = None;
        self.selected_seg_idx = None;
        self.timeline_selection = TimelineSelection::None;
        self.mark_dirty();
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        if let Some(cur) = self.snapshot_current() {
            if self.undo_stack.len() >= 40 {
                self.undo_stack.remove(0);
            }
            self.undo_stack.push(cur);
        }
        let mut ratio_changed = false;
        let mut new_is_vert = false;
        if let Some(clip) = self.active_clip_mut() {
            ratio_changed = clip.aspect_ratio != next.aspect_ratio
                || clip.vf_base != next.vf_base
                || clip.webcam_corner != next.webcam_corner;
            clip.aspect_ratio = next.aspect_ratio;
            clip.webcam_corner = next.webcam_corner;
            clip.vf_base = next.vf_base;
            clip.sendcmd_work_dir = next.sendcmd_work_dir;
            clip.width = next.width;
            clip.height = next.height;
            new_is_vert = clip.aspect_ratio.is_vertical();
            clip.video_cuts = next.video_cuts;
            clip.segments = next.segments;
            clip.photo_overlays = next.photo_overlays;
            clip.subtitle_style = next.subtitle_style;
            let eff = effective_timeline_duration(clip);
            self.playhead_sec = self.playhead_sec.clamp(0.0, eff);
        }
        if ratio_changed {
            self.stop_playback();
            self.frame_tex = None;
            self.filmstrip_clip_id = None;
            self.filmstrip_textures.clear();
            self.frame_dims = if new_is_vert {
                [PORTRAIT_PREVIEW_W, PORTRAIT_PREVIEW_H]
            } else {
                [PREVIEW_W, PREVIEW_H]
            };
        }
        self.selected_cut_idx = Some(0);
        self.selected_photo_idx = None;
        self.selected_seg_idx = None;
        self.timeline_selection = TimelineSelection::None;
        self.mark_dirty();
        true
    }

    pub fn load_project(&mut self, project: ClipProject, clip_idx: usize) {
        self.player.stop();
        self.frame_tex = None;
        self.frame_seq = 0;
        self.filmstrip_clip_id = None;
        self.filmstrip_textures.clear();
        self.waveform_clip_id = None;
        self.waveform_bins.clear();
        self.playback_cut_idx = None;
        self.playback_cut_tl_start = 0.0;
        self.playback_cut_src_start = 0.0;
        self.selected_seg_idx = None;
        self.selected_photo_idx = None;
        self.selected_cut_idx = Some(0);
        self.timeline_selection = TimelineSelection::VideoCut(0);
        self.playhead_sec = 0.0;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.photo_import_notice = None;
        self.last_exported_path = None;
        self.last_copied_export_path = None;
        self.export_error = None;
        self.whisper_error = None;
        self.analyzing_ratio = false;
        self.ratio_status.clear();

        let safe_idx = if project.clips.is_empty() {
            0
        } else {
            clip_idx.min(project.clips.len() - 1)
        };
        let default_stem = project
            .clips
            .get(safe_idx)
            .map(|c| {
                if let Some(ref r) = c.rendered_video_path {
                    r.file_stem()
                        .and_then(|s| s.to_str())
                        .map(|s| format!("{s} - Edited"))
                        .unwrap_or_else(|| format!("{} - Edited", project.title))
                } else {
                    format!("{} - {}", project.title, c.label)
                }
            })
            .unwrap_or_else(|| "Klip_Edited".to_string());

        self.active_clip_idx = safe_idx;
        self.export_stem = default_stem;
        if let Some(c) = project.clips.get(safe_idx) {
            let is_vert = c.aspect_ratio.is_vertical();
            self.frame_dims = if is_vert {
                [PORTRAIT_PREVIEW_W, PORTRAIT_PREVIEW_H]
            } else {
                [PREVIEW_W, PREVIEW_H]
            };
        }
        self.project = Some(project);
    }

    pub fn stop_playback(&mut self) {
        self.player.stop();
        self.playback_cut_idx = None;
    }

    pub fn is_supported_photo_path(path: &std::path::Path) -> bool {
        path.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "png" | "jpg" | "jpeg" | "webp"
                )
            })
    }

    fn decode_photo_texture(&mut self, ctx: &egui::Context, path: &std::path::Path) -> Result<(), String> {
        if self.photo_textures.contains_key(path) {
            return Ok(());
        }
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Gagal membaca file foto {}: {e}", path.display()))?;
        let img = image::load_from_memory(&bytes)
            .map_err(|e| format!("Format foto tidak valid (hanya PNG/JPG/WEBP): {e}"))?;
        let resized = if img.width() > 640 || img.height() > 640 {
            img.resize(640, 640, FilterType::Triangle)
        } else {
            img
        };
        let rgba = resized.to_rgba8();
        let size = [rgba.width() as usize, rgba.height() as usize];
        let color_img = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
        let tex = ctx.load_texture(
            format!("editor_photo_{}", path.display()),
            color_img,
            TextureOptions::LINEAR,
        );
        self.photo_textures.insert(path.to_path_buf(), tex);
        Ok(())
    }

    pub fn ensure_photo_textures_loaded(&mut self, ctx: &egui::Context) {
        let paths: Vec<PathBuf> = self
            .active_clip()
            .map(|c| c.photo_overlays.iter().map(|p| p.path.clone()).collect())
            .unwrap_or_default();
        for p in paths {
            if !self.photo_textures.contains_key(&p) && p.is_file() {
                let _ = self.decode_photo_texture(ctx, &p);
            }
        }
    }

    /// Adds a local photo/image overlay onto the timeline & player canvas (external video import blocked).
    pub fn add_photo_overlay(&mut self, ctx: &egui::Context, path: PathBuf) -> Result<(), String> {
        if !Self::is_supported_photo_path(&path) {
            return Err(
                "Hanya file foto (PNG, JPG, JPEG, WEBP) yang dapat diimpor di Editor. Impor video eksternal tidak diizinkan."
                    .to_string(),
            );
        }
        if !path.is_file() {
            return Err("File foto tidak ditemukan.".to_string());
        }
        if self.active_clip().is_none() {
            return Err("Buka klip terlebih dahulu sebelum menambahkan foto.".to_string());
        }

        self.decode_photo_texture(ctx, &path)?;
        let dur = self
            .active_clip()
            .map(effective_timeline_duration)
            .unwrap_or(5.0);
        let start = self.playhead_sec.clamp(0.0, (dur - 0.5).max(0.0));
        let end = (start + 4.5).min(dur).max(start + 0.5);
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("Foto")
            .to_string();

        self.push_undo_snapshot();
        let new_idx = if let Some(clip) = self.active_clip_mut() {
            let id = next_photo_overlay_id(&clip.photo_overlays);
            clip.photo_overlays.push(PhotoOverlay {
                id,
                path,
                label: label.clone(),
                start_sec: start,
                end_sec: end,
                pos_x_pct: 50.0,
                pos_y_pct: 32.0,
                scale_pct: 34.0,
                opacity: 1.0,
            });
            clip.photo_overlays.len() - 1
        } else {
            return Err("Klip aktif tidak tersedia.".to_string());
        };

        self.selected_photo_idx = Some(new_idx);
        self.timeline_selection = TimelineSelection::Photo(new_idx);
        self.library_tab = EditorLibraryTab::Photos;
        self.inspector_tab = EditorInspectorTab::ClipAndPhoto;
        self.photo_import_notice = Some((true, format!("Foto \"{label}\" ditambahkan.")));
        self.mark_dirty();
        Ok(())
    }

    fn start_playback_at_timeline(
        &mut self,
        ffmpeg_path: &PathBuf,
        timeline_sec: f64,
        ctx: &egui::Context,
    ) {
        let Some(clip) = self.active_clip().cloned() else {
            return;
        };
        if !clip.base_video_path.is_file() {
            return;
        }
        let cuts = normalized_video_cuts(&clip);
        let Some((cut_idx, src_pos, cut_tl_start, _)) =
            timeline_to_source_time(&cuts, timeline_sec)
        else {
            return;
        };
        let cut = &cuts[cut_idx];
        let is_vert = clip.aspect_ratio.is_vertical();
        let opts = PreviewStartOptions::for_aspect(
            is_vert,
            clip.vf_base.clone(),
            clip.sendcmd_work_dir.clone(),
        );
        self.playback_cut_idx = Some(cut_idx);
        self.playback_cut_tl_start = cut_tl_start;
        self.playback_cut_src_start = cut.src_start;
        self.player.start_with_options(
            ffmpeg_path.clone(),
            PreviewMediaSource::LocalFile(clip.base_video_path),
            cut.src_start,
            cut.src_end,
            src_pos,
            self.muted,
            opts,
            ctx.clone(),
        );
    }

    pub fn seek_to(
        &mut self,
        ffmpeg_path: Option<&PathBuf>,
        sec: f64,
        ctx: &egui::Context,
    ) -> Option<(PathBuf, f64, bool, Option<String>, Option<PathBuf>)> {
        let Some(clip) = self.active_clip().cloned() else {
            return None;
        };
        let dur = effective_timeline_duration(&clip);
        let clamped = sec.clamp(0.0, dur);
        self.playhead_sec = clamped;

        let cuts = normalized_video_cuts(&clip);
        let src_sec = timeline_to_source_time(&cuts, clamped)
            .map(|(_, s, _, _)| s)
            .unwrap_or(clamped);

        let was_playing = matches!(self.player.snapshot().state, PlaybackState::Playing);
        if was_playing {
            if let Some(ff) = ffmpeg_path {
                self.start_playback_at_timeline(ff, clamped, ctx);
            }
            return None;
        }

        if clip.base_video_path.is_file() {
            return Some((
                clip.base_video_path,
                src_sec,
                clip.aspect_ratio.is_vertical(),
                clip.vf_base,
                clip.sendcmd_work_dir,
            ));
        }
        None
    }

    pub fn toggle_play_pause(&mut self, ffmpeg_path: Option<&PathBuf>, ctx: &egui::Context) {
        let snap = self.player.snapshot();
        match snap.state {
            PlaybackState::Playing => {
                self.player.pause();
                let eff_dur = self
                    .active_clip()
                    .map(effective_timeline_duration)
                    .unwrap_or(1.0);
                self.playhead_sec = (self.playback_cut_tl_start
                    + (snap.position_sec - self.playback_cut_src_start).max(0.0))
                .clamp(0.0, eff_dur);
            }
            PlaybackState::Paused => {
                self.player.resume();
            }
            _ => {
                let Some(ff) = ffmpeg_path else {
                    return;
                };
                let eff_dur = self
                    .active_clip()
                    .map(effective_timeline_duration)
                    .unwrap_or(1.0);
                let start_from = if self.playhead_sec >= (eff_dur - 0.25).max(0.0) {
                    0.0
                } else {
                    self.playhead_sec
                };
                self.start_playback_at_timeline(ff, start_from, ctx);
            }
        }
    }

    pub fn poll_playback(&mut self, ffmpeg_path: Option<&PathBuf>, ctx: &egui::Context) {
        if let Some((seq, rgba, dims)) = self.player.take_frame_with_dims_if_newer(self.frame_seq) {
            self.frame_seq = seq;
            self.frame_dims = dims;
            let color_img = ColorImage::from_rgba_unmultiplied(dims, &rgba);
            if let Some(tex) = &mut self.frame_tex {
                tex.set(color_img, TextureOptions::LINEAR);
            } else {
                self.frame_tex =
                    Some(ctx.load_texture("editor_preview_frame", color_img, TextureOptions::LINEAR));
            }
        }

        let snap = self.player.snapshot();
        let eff_dur = self
            .active_clip()
            .map(effective_timeline_duration)
            .unwrap_or(1.0);
        match snap.state {
            PlaybackState::Playing | PlaybackState::Buffering => {
                let rel = (snap.position_sec - self.playback_cut_src_start).max(0.0);
                self.playhead_sec = (self.playback_cut_tl_start + rel).clamp(0.0, eff_dur);
                ctx.request_repaint_after(Duration::from_millis(33));
            }
            PlaybackState::Ended => {
                let next_cut_tl = self.active_clip().and_then(|clip| {
                    let cuts = normalized_video_cuts(clip);
                    let cur_i = self.playback_cut_idx.unwrap_or(0);
                    if cur_i + 1 < cuts.len() {
                        let next_tl: f64 = cuts[..=cur_i]
                            .iter()
                            .map(|c| (c.src_end - c.src_start).max(0.0))
                            .sum();
                        Some(next_tl)
                    } else {
                        None
                    }
                });

                if let (Some(next_tl), Some(ff)) = (next_cut_tl, ffmpeg_path) {
                    self.playhead_sec = next_tl;
                    self.start_playback_at_timeline(ff, next_tl, ctx);
                    ctx.request_repaint_after(Duration::from_millis(16));
                } else if self.loop_play {
                    self.playhead_sec = 0.0;
                    self.player.stop();
                    self.toggle_play_pause(ffmpeg_path, ctx);
                } else {
                    self.playhead_sec = eff_dur;
                    self.player.stop();
                    self.playback_cut_idx = None;
                }
            }
            _ => {}
        }
    }

    fn perform_split_at_playhead(&mut self) -> bool {
        self.push_undo_snapshot();
        let t = self.playhead_sec;
        let split_res = if let Some(clip) = self.active_clip_mut() {
            split_video_cut_at(clip, t)
        } else {
            None
        };
        if let Some(new_idx) = split_res {
            self.selected_cut_idx = Some(new_idx);
            self.timeline_selection = TimelineSelection::VideoCut(new_idx);
            self.mark_dirty();
            self.photo_import_notice = Some((
                true,
                format!("Klip dipotong pada {}.", format_timestamp(t)),
            ));
            true
        } else {
            self.undo_stack.pop();
            self.photo_import_notice = Some((
                false,
                "Geser playhead minimal 0.2 dtk dari tepi klip untuk memotong.".to_string(),
            ));
            false
        }
    }

    fn perform_delete_selected(
        &mut self,
        ffmpeg_path: Option<&PathBuf>,
        ctx: &egui::Context,
        pending_still_seek: &mut Option<(PathBuf, f64, bool, Option<String>, Option<PathBuf>)>,
    ) {
        match self.timeline_selection {
            TimelineSelection::VideoCut(idx) => {
                let can_del = self
                    .active_clip()
                    .is_some_and(|c| normalized_video_cuts(c).len() > 1);
                if !can_del {
                    self.photo_import_notice = Some((
                        false,
                        "Sisakan minimal 1 segmen video di timeline.".to_string(),
                    ));
                    return;
                }
                self.stop_playback();
                self.push_undo_snapshot();
                let deleted = self
                    .active_clip_mut()
                    .is_some_and(|clip| delete_video_cut(clip, idx));
                if deleted {
                    let eff = self
                        .active_clip()
                        .map(effective_timeline_duration)
                        .unwrap_or(1.0);
                    let new_len = self
                        .active_clip()
                        .map(|c| normalized_video_cuts(c).len())
                        .unwrap_or(1);
                    let next_cut = idx.min(new_len.saturating_sub(1));
                    self.selected_cut_idx = Some(next_cut);
                    self.timeline_selection = TimelineSelection::VideoCut(next_cut);
                    self.selected_photo_idx = None;
                    self.selected_seg_idx = None;
                    self.mark_dirty();
                    let clamped_t = self.playhead_sec.clamp(0.0, eff);
                    if let Some(req) = self.seek_to(ffmpeg_path, clamped_t, ctx) {
                        *pending_still_seek = Some(req);
                    }
                } else {
                    self.undo_stack.pop();
                }
            }
            TimelineSelection::Photo(idx) => {
                let has = self
                    .active_clip()
                    .is_some_and(|c| idx < c.photo_overlays.len());
                if !has {
                    return;
                }
                self.push_undo_snapshot();
                if let Some(clip) = self.active_clip_mut() {
                    clip.photo_overlays.remove(idx);
                }
                self.selected_photo_idx = None;
                self.timeline_selection = TimelineSelection::None;
                self.mark_dirty();
            }
            TimelineSelection::Caption(idx) => {
                let has = self
                    .active_clip()
                    .is_some_and(|c| idx < c.segments.len());
                if !has {
                    return;
                }
                self.push_undo_snapshot();
                if let Some(clip) = self.active_clip_mut() {
                    clip.segments.remove(idx);
                }
                self.selected_seg_idx = None;
                self.timeline_selection = TimelineSelection::None;
                self.mark_dirty();
            }
            TimelineSelection::None => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        ffmpeg_path: Option<&PathBuf>,
        whisper_ready: bool,
        active_encoder: GpuEncoder,
        pending_still_seek: &mut Option<(PathBuf, f64, bool, Option<String>, Option<PathBuf>)>,
    ) -> EditorAction {
        let mut action = EditorAction::None;

        if self.project.is_none() || self.active_clip().is_none() {
            return self.render_empty_state(ui, pal);
        }

        self.ensure_photo_textures_loaded(ctx);

        // Editor keyboard shortcuts (when no text box has keyboard focus)
        if !ctx.wants_keyboard_input() {
            let (space, ctrl_z, ctrl_y, split_key, del_key) = ctx.input(|i| {
                let mod_ctrl = i.modifiers.ctrl || i.modifiers.mac_cmd;
                (
                    i.key_pressed(egui::Key::Space),
                    mod_ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::Z),
                    mod_ctrl
                        && (i.key_pressed(egui::Key::Y)
                            || (i.modifiers.shift && i.key_pressed(egui::Key::Z))),
                    (mod_ctrl && i.key_pressed(egui::Key::B)) || i.key_pressed(egui::Key::S),
                    i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace),
                )
            });
            if space {
                self.toggle_play_pause(ffmpeg_path, ctx);
            } else if ctrl_z {
                self.undo();
            } else if ctrl_y {
                self.redo();
            } else if split_key {
                self.perform_split_at_playhead();
            } else if del_key {
                self.perform_delete_selected(ffmpeg_path, ctx, pending_still_seek);
            }
        }

        // 1. Compact CapCut Top Header Bar
        let bar_action = self.render_top_toolbar(
            ui,
            pal,
            active_encoder,
            pending_still_seek,
        );
        if !matches!(bar_action, EditorAction::None) {
            action = bar_action;
        }

        ui.add_space(6.0);

        // Compute exact CapCut desktop heights inside viewport without double scrolling
        let avail_w = ui.available_width().max(700.0);
        let rem_h = ui.available_height().max(480.0);
        let timeline_h = (rem_h * 0.35).clamp(206.0, 246.0);
        let upper_h = (rem_h - timeline_h - 8.0).max(250.0);

        // 2. CapCut 3-Column Upper Workspace (Left Library | Center Player | Right Inspector)
        if avail_w >= 860.0 {
            let left_w = (avail_w * 0.255).clamp(218.0, 286.0);
            let right_w = (avail_w * 0.285).clamp(245.0, 326.0);
            let center_w = (avail_w - left_w - right_w - 16.0).max(240.0);

            ui.allocate_ui_with_layout(
                Vec2::new(avail_w, upper_h),
                Layout::left_to_right(Align::Min),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;

                    // Column 1: Left Library (Template / Foto / Caption)
                    ui.allocate_ui_with_layout(
                        Vec2::new(left_w, upper_h),
                        Layout::top_down(Align::Min),
                        |ui| {
                            let lib_act = self.render_library_panel(
                                ui,
                                ctx,
                                pal,
                                upper_h,
                                ffmpeg_path,
                                whisper_ready,
                                pending_still_seek,
                            );
                            if matches!(action, EditorAction::None) {
                                action = lib_act;
                            }
                        },
                    );

                    // Column 2: Center Player (9:16 / 16:9 Canvas + Symbol Transport)
                    ui.allocate_ui_with_layout(
                        Vec2::new(center_w, upper_h),
                        Layout::top_down(Align::Min),
                        |ui| {
                            let player_act = self.render_live_preview_card(
                                ui,
                                ctx,
                                pal,
                                center_w,
                                upper_h,
                                ffmpeg_path,
                            );
                            if matches!(action, EditorAction::None) {
                                action = player_act;
                            }
                        },
                    );

                    // Column 3: Right Inspector (Teks / Gaya / Klip & Foto)
                    ui.allocate_ui_with_layout(
                        Vec2::new(right_w, upper_h),
                        Layout::top_down(Align::Min),
                        |ui| {
                            let insp_act = self.render_inspector_card(
                                ui,
                                ctx,
                                pal,
                                upper_h,
                                ffmpeg_path,
                                pending_still_seek,
                            );
                            if matches!(action, EditorAction::None) {
                                action = insp_act;
                            }
                        },
                    );
                },
            );
        } else {
            // Narrow fallback stacked cleanly
            let lib_act = self.render_library_panel(
                ui,
                ctx,
                pal,
                260.0,
                ffmpeg_path,
                whisper_ready,
                pending_still_seek,
            );
            if matches!(action, EditorAction::None) {
                action = lib_act;
            }
            ui.add_space(6.0);
            let player_act =
                self.render_live_preview_card(ui, ctx, pal, avail_w, 340.0, ffmpeg_path);
            if matches!(action, EditorAction::None) {
                action = player_act;
            }
            ui.add_space(6.0);
            let insp_act =
                self.render_inspector_card(ui, ctx, pal, 280.0, ffmpeg_path, pending_still_seek);
            if matches!(action, EditorAction::None) {
                action = insp_act;
            }
        }

        ui.add_space(6.0);

        // 3. Bottom CapCut Full-Width Multi-Track Timeline (Foto / Caption / Video / Audio)
        self.render_multitrack_timeline(ui, ctx, pal, timeline_h, ffmpeg_path, pending_still_seek);

        action
    }

    fn render_empty_state(&mut self, ui: &mut egui::Ui, pal: &Palette) -> EditorAction {
        let mut action = EditorAction::None;
        let avail_h = ui.available_height().max(340.0);
        egui::Frame::new()
            .fill(pal.card)
            .stroke(Stroke::new(1.0_f32, pal.card_border))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::same(24))
            .show(ui, |ui| {
                ui.set_min_height((avail_h - 20.0).max(260.0));
                ui.add_space(48.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("STUDIO EDITOR KLIP")
                            .size(11.0)
                            .strong()
                            .color(pal.accent),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("Belum ada klip dibuka di Editor")
                            .size(20.0)
                            .strong()
                            .color(pal.text),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(
                            "Pilih klip hasil render dari tab Proyek atau tab Hasil untuk memotong video, mengedit caption, menerapkan template subtitle, atau menambah foto overlay.",
                        )
                        .size(12.5)
                        .color(pal.muted),
                    );
                    ui.add_space(18.0);
                    ui.horizontal(|ui| {
                        let w = 310.0_f32;
                        let pad = ((ui.available_width() - w) * 0.5).max(0.0);
                        ui.add_space(pad);
                        if ui.add(lime_button("Lihat Daftar Proyek")).clicked() {
                            action = EditorAction::RequestOpenProjects;
                        }
                        ui.add_space(8.0);
                        if ui.add(secondary_button("Buka Tab Hasil", pal)).clicked() {
                            action = EditorAction::RequestOpenResults;
                        }
                    });
                });
            });
        action
    }

    fn render_top_toolbar(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        active_encoder: GpuEncoder,
        pending_still_seek: &mut Option<(PathBuf, f64, bool, Option<String>, Option<PathBuf>)>,
    ) -> EditorAction {
        let mut action = EditorAction::None;
        let prj_title = self
            .project
            .as_ref()
            .map(|p| p.title.clone())
            .unwrap_or_default();
        let clip_labels: Vec<(usize, String)> = self
            .project
            .as_ref()
            .map(|p| {
                p.clips
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (i, format!("{} ({})", c.label, c.aspect_ratio.label())))
                    .collect()
            })
            .unwrap_or_default();

        egui::Frame::new()
            .fill(pal.card)
            .stroke(Stroke::new(1.0_f32, pal.card_border))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(12, 7))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    // Reserve right-side controls FIRST so long clip titles never overlap buttons
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if self.rendering_export {
                            if ui.add(secondary_button("Batal", pal)).clicked() {
                                action = EditorAction::CancelExport;
                            }
                        } else if ui
                            .add(lime_button("Ekspor Klip").min_size(Vec2::new(104.0, 28.0)))
                            .clicked()
                        {
                            if let Some(clip) = self.active_clip().cloned() {
                                action = EditorAction::RenderExport {
                                    clip,
                                    desired_stem: self.export_stem.clone(),
                                };
                            }
                        }

                        ui.add(
                            egui::TextEdit::singleline(&mut self.export_stem)
                                .desired_width(155.0)
                                .hint_text("Nama file ekspor..."),
                        );

                        if let Some(ref exp_path) = self.last_exported_path {
                            if ui
                                .add(secondary_button("Lokasi", pal))
                                .on_hover_text(format!("Buka lokasi: {}", exp_path.display()))
                                .clicked()
                            {
                                action = EditorAction::RevealFile(exp_path.clone());
                            }
                            if ui
                                .add(secondary_button("Putar Hasil", pal))
                                .on_hover_text("Putar file hasil ekspor")
                                .clicked()
                            {
                                action = EditorAction::OpenFile(exp_path.clone());
                            }
                        }

                        // Fill remaining left width cleanly with autosave pill + encoder + truncated title
                        let rem_w = ui.available_width().max(80.0);
                        ui.allocate_ui_with_layout(
                            Vec2::new(rem_w, 28.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                let (save_txt, save_col) = if self.autosave_error.is_some() {
                                    ("! Gagal", STATUS_RED)
                                } else if self.dirty_since.is_some() {
                                    ("Menyimpan...", STATUS_AMBER)
                                } else if self.last_autosaved_at.is_some() {
                                    ("Tersimpan", STATUS_GREEN)
                                } else {
                                    ("Siap", pal.muted)
                                };
                                egui::Frame::new()
                                    .fill(Color32::from_rgba_unmultiplied(
                                        save_col.r(),
                                        save_col.g(),
                                        save_col.b(),
                                        24,
                                    ))
                                    .stroke(Stroke::new(1.0_f32, save_col))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::symmetric(7, 2))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(save_txt)
                                                .size(10.5)
                                                .strong()
                                                .color(save_col),
                                        );
                                    });

                                egui::Frame::new()
                                    .fill(pal.control)
                                    .stroke(Stroke::new(1.0_f32, pal.control_border))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::symmetric(7, 2))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(active_encoder.short_label())
                                                .size(10.5)
                                                .strong()
                                                .color(if active_encoder.is_gpu() {
                                                    STATUS_GREEN
                                                } else {
                                                    pal.muted
                                                }),
                                        );
                                    });

                                if clip_labels.len() > 1 {
                                    let cur_label = clip_labels
                                        .get(self.active_clip_idx)
                                        .map(|(_, l)| l.as_str())
                                        .unwrap_or("Pilih Klip");
                                    let mut chosen_idx = self.active_clip_idx;
                                    egui::ComboBox::from_id_salt("editor_clip_switch")
                                        .selected_text(RichText::new(cur_label).size(11.5).strong())
                                        .width(150.0)
                                        .show_ui(ui, |ui| {
                                            for (idx, lbl) in &clip_labels {
                                                ui.selectable_value(&mut chosen_idx, *idx, lbl);
                                            }
                                        });
                                    if chosen_idx != self.active_clip_idx {
                                        if let Some(prj) = self.project.clone() {
                                            self.load_project(prj, chosen_idx);
                                            if let Some(clip) = self.active_clip() {
                                                *pending_still_seek = Some((
                                                    clip.base_video_path.clone(),
                                                    0.0,
                                                    clip.aspect_ratio.is_vertical(),
                                                    clip.vf_base.clone(),
                                                    clip.sendcmd_work_dir.clone(),
                                                ));
                                            }
                                        }
                                    }
                                }

                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&prj_title)
                                            .size(13.5)
                                            .strong()
                                            .color(pal.text),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(&prj_title);
                            },
                        );
                    });
                });

                if self.rendering_export {
                    ui.add_space(5.0);
                    let frac = self.export_progress_pct.unwrap_or(0.0) / 100.0;
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .fill(pal.accent)
                            .text(self.export_status_text.clone()),
                    );
                } else if self.transcribing_whisper {
                    ui.add_space(5.0);
                    let frac = self.whisper_progress_pct.unwrap_or(0.0) / 100.0;
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .fill(STATUS_CYAN)
                            .text(self.whisper_status.clone()),
                    );
                } else if self.analyzing_ratio {
                    ui.add_space(5.0);
                    ui.add(
                        egui::ProgressBar::new(0.65)
                            .animate(true)
                            .fill(STATUS_CYAN)
                            .text(self.ratio_status.clone()),
                    );
                } else if let Some(ref err) = self.export_error {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).size(11.0).color(STATUS_RED));
                } else if let Some(ref err) = self.whisper_error {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).size(11.0).color(STATUS_RED));
                } else if let Some((ok, msg)) = self.photo_import_notice.clone() {
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(msg)
                                .size(11.0)
                                .color(if ok { STATUS_GREEN } else { STATUS_AMBER }),
                        );
                        if ui.small_button("×").clicked() {
                            self.photo_import_notice = None;
                        }
                    });
                } else if let Some(ref copied) = self.last_copied_export_path {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "Hasil ekspor disalin ke folder export: {}",
                            copied.display()
                        ))
                        .size(11.0)
                        .color(STATUS_GREEN),
                    );
                }
            });

        action
    }

    #[allow(clippy::too_many_arguments)]
    fn render_library_panel(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        panel_h: f32,
        ffmpeg_path: Option<&PathBuf>,
        whisper_ready: bool,
        pending_still_seek: &mut Option<(PathBuf, f64, bool, Option<String>, Option<PathBuf>)>,
    ) -> EditorAction {
        let mut action = EditorAction::None;

        egui::Frame::new()
            .fill(pal.card)
            .stroke(Stroke::new(1.0_f32, pal.card_border))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_min_height((panel_h - 22.0).max(200.0));
                // Left Panel Tab Bar: Template | Foto | Caption
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let tab_w = ((ui.available_width() - 8.0) / 3.0).max(58.0);
                    for (tab, label) in [
                        (EditorLibraryTab::Templates, "Template"),
                        (EditorLibraryTab::Photos, "Foto"),
                        (EditorLibraryTab::Captions, "Caption"),
                    ] {
                        let active = self.library_tab == tab;
                        let fill = if active { pal.accent } else { pal.control };
                        let fg = if active { pal.accent_text } else { pal.text };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(label).size(11.5).strong().color(fg),
                                )
                                .fill(fill)
                                .corner_radius(CornerRadius::same(7))
                                .min_size(Vec2::new(tab_w, 26.0)),
                            )
                            .clicked()
                        {
                            self.library_tab = tab;
                        }
                    }
                });

                ui.add_space(8.0);
                let scroll_h = (panel_h - 62.0).max(140.0);
                ScrollArea::vertical()
                    .id_salt("editor_library_scroll")
                    .max_height(scroll_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.library_tab {
                        EditorLibraryTab::Templates => {
                            self.render_subtitle_templates_library(ui, pal);
                        }
                        EditorLibraryTab::Photos => {
                            let photo_act = self.render_photo_library(ui, pal);
                            if matches!(action, EditorAction::None) {
                                action = photo_act;
                            }
                        }
                        EditorLibraryTab::Captions => {
                            let cap_act = self.render_caption_library(
                                ui,
                                ctx,
                                pal,
                                ffmpeg_path,
                                whisper_ready,
                                pending_still_seek,
                            );
                            if matches!(action, EditorAction::None) {
                                action = cap_act;
                            }
                        }
                    });
            });

        action
    }

    fn render_subtitle_templates_library(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.label(
            RichText::new("Template Subtitle Siap Pakai (klik untuk pasang)")
                .size(11.0)
                .color(pal.muted),
        );
        ui.add_space(6.0);

        let cur_style = self.active_clip().map(|c| c.subtitle_style.clone());
        let templates = builtin_subtitle_templates();
        let card_w = ((ui.available_width() - 8.0) * 0.5).max(86.0);
        let mut applied_style: Option<SubtitleStyleConfig> = None;

        for pair in templates.chunks(2) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for tpl in pair {
                    let is_active = cur_style.as_ref().is_some_and(|s| {
                        s.display_mode == tpl.style.display_mode
                            && s.highlight_color == tpl.style.highlight_color
                            && s.text_color == tpl.style.text_color
                            && s.font_name == tpl.style.font_name
                    });

                    let card_id = ui.make_persistent_id(tpl.id);
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(card_w, 72.0), Sense::click());
                    let resp = ui.interact(rect, card_id, Sense::click()).union(resp);
                    let painter = ui.painter();
                    let bg = if resp.hovered() {
                        pal.control_hover
                    } else {
                        pal.control
                    };
                    let border = if is_active {
                        Stroke::new(1.5_f32, pal.accent)
                    } else if resp.hovered() {
                        Stroke::new(1.0_f32, pal.muted)
                    } else {
                        Stroke::new(1.0_f32, pal.control_border)
                    };
                    painter.rect(rect, CornerRadius::same(8), bg, border, egui::StrokeKind::Inside);

                    // Visual mini-preview stage inside top half of template card
                    let stage = Rect::from_min_max(
                        Pos2::new(rect.left() + 5.0, rect.top() + 5.0),
                        Pos2::new(rect.right() - 5.0, rect.top() + 43.0),
                    );
                    painter.rect_filled(stage, CornerRadius::same(5), Color32::from_rgb(10, 12, 16));

                    let txt_col = Color32::from_rgb(
                        tpl.style.text_color[0],
                        tpl.style.text_color[1],
                        tpl.style.text_color[2],
                    );
                    let hi_col = Color32::from_rgb(
                        tpl.style.highlight_color[0],
                        tpl.style.highlight_color[1],
                        tpl.style.highlight_color[2],
                    );
                    let out_col = Color32::from_rgb(
                        tpl.style.outline_color[0],
                        tpl.style.outline_color[1],
                        tpl.style.outline_color[2],
                    );

                    let mut job = egui::text::LayoutJob::default();
                    let font_id = FontId::new(11.5, FontFamily::Proportional);
                    job.append(
                        tpl.sample_words[0],
                        0.0,
                        egui::TextFormat {
                            font_id: font_id.clone(),
                            color: txt_col,
                            ..Default::default()
                        },
                    );
                    job.append(
                        " ",
                        0.0,
                        egui::TextFormat {
                            font_id: font_id.clone(),
                            color: txt_col,
                            ..Default::default()
                        },
                    );
                    job.append(
                        tpl.sample_words[1],
                        0.0,
                        egui::TextFormat {
                            font_id: font_id.clone(),
                            color: hi_col,
                            ..Default::default()
                        },
                    );

                    let mut shadow_job = egui::text::LayoutJob::default();
                    for (j, w) in tpl.sample_words.iter().enumerate() {
                        if j > 0 {
                            shadow_job.append(
                                " ",
                                0.0,
                                egui::TextFormat {
                                    font_id: font_id.clone(),
                                    color: out_col,
                                    ..Default::default()
                                },
                            );
                        }
                        shadow_job.append(
                            w,
                            0.0,
                            egui::TextFormat {
                                font_id: font_id.clone(),
                                color: out_col,
                                ..Default::default()
                            },
                        );
                    }
                    let sg = painter.layout_job(shadow_job);
                    let g = painter.layout_job(job);
                    let g_pos = Pos2::new(
                        stage.center().x - g.size().x * 0.5,
                        stage.center().y - g.size().y * 0.5,
                    );
                    for (dx, dy) in [(-1.0_f32, 0.0_f32), (1.0_f32, 0.0_f32), (0.0_f32, 1.0_f32)] {
                        painter.galley(g_pos + Vec2::new(dx, dy), sg.clone(), out_col);
                    }
                    painter.galley(g_pos, g, txt_col);

                    painter.with_clip_rect(rect).text(
                        Pos2::new(rect.left() + 7.0, rect.bottom() - 18.0),
                        Align2::LEFT_CENTER,
                        tpl.name,
                        FontId::proportional(11.0),
                        if is_active { pal.accent } else { pal.text },
                    );
                    painter.with_clip_rect(rect).text(
                        Pos2::new(rect.right() - 7.0, rect.bottom() - 8.0),
                        Align2::RIGHT_CENTER,
                        tpl.category,
                        FontId::proportional(9.0),
                        pal.micro,
                    );

                    if resp
                        .on_hover_text(format!(
                            "{} ({}) — Mode: {}",
                            tpl.name,
                            tpl.category,
                            tpl.style.display_mode.label()
                        ))
                        .clicked()
                    {
                        applied_style = Some(tpl.style.clone());
                    }
                }
            });
            ui.add_space(4.0);
        }

        if let Some(new_style) = applied_style {
            self.push_undo_snapshot();
            if let Some(clip) = self.active_clip_mut() {
                let kept_offset = clip.subtitle_style.timing_offset_sec;
                clip.subtitle_style = new_style;
                clip.subtitle_style.timing_offset_sec = kept_offset;
            }
            self.mark_dirty();
        }
    }

    fn render_photo_library(&mut self, ui: &mut egui::Ui, pal: &Palette) -> EditorAction {
        let mut action = EditorAction::None;

        if ui
            .add(lime_button("+ Impor Foto Overlay").min_size(Vec2::new(ui.available_width(), 30.0)))
            .clicked()
        {
            action = EditorAction::ImportPhoto;
        }
        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "Tambahkan gambar/stiker (PNG, JPG, WEBP) atau seret foto ke Editor. Impor video eksternal tidak tersedia di Editor.",
            )
            .size(10.5)
            .color(pal.muted),
        );
        ui.add_space(8.0);

        let photos: Vec<PhotoOverlay> = self
            .active_clip()
            .map(|c| c.photo_overlays.clone())
            .unwrap_or_default();

        if photos.is_empty() {
            ui.add_space(16.0);
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new("Belum ada foto overlay.")
                        .size(12.0)
                        .color(pal.micro),
                );
            });
            return action;
        }

        let mut select_idx: Option<usize> = None;
        let mut delete_idx: Option<usize> = None;

        for (idx, photo) in photos.iter().enumerate() {
            let selected = self.selected_photo_idx == Some(idx);
            egui::Frame::new()
                .fill(pal.control)
                .stroke(Stroke::new(
                    if selected { 1.5_f32 } else { 1.0_f32 },
                    if selected { pal.accent } else { pal.control_border },
                ))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::same(6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if let Some(tex) = self.photo_textures.get(&photo.path) {
                            ui.add(
                                egui::Image::new(tex)
                                    .fit_to_exact_size(Vec2::new(34.0, 34.0))
                                    .corner_radius(CornerRadius::same(5)),
                            );
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if vector_icon_button(
                                ui,
                                MediaIcon::Trash,
                                Vec2::new(24.0, 24.0),
                                false,
                                false,
                                pal,
                            )
                            .on_hover_text("Hapus foto overlay")
                            .clicked()
                            {
                                delete_idx = Some(idx);
                            }

                            let rem_w = ui.available_width().max(60.0);
                            ui.allocate_ui_with_layout(
                                Vec2::new(rem_w, 34.0),
                                Layout::top_down(Align::Min),
                                |ui| {
                                    let lbl_resp = ui
                                        .add(
                                            egui::Label::new(
                                                RichText::new(&photo.label)
                                                    .size(11.5)
                                                    .strong()
                                                    .color(pal.text),
                                            )
                                            .truncate()
                                            .sense(Sense::click()),
                                        )
                                        .on_hover_text(&photo.label);
                                    ui.label(
                                        RichText::new(format!(
                                            "{} - {}",
                                            format_timestamp(photo.start_sec),
                                            format_timestamp(photo.end_sec)
                                        ))
                                        .monospace()
                                        .size(10.0)
                                        .color(pal.muted),
                                    );
                                    if lbl_resp.clicked() {
                                        select_idx = Some(idx);
                                    }
                                },
                            );
                        });
                    });
                });
            ui.add_space(4.0);
        }

        if let Some(idx) = select_idx {
            self.selected_photo_idx = Some(idx);
            self.timeline_selection = TimelineSelection::Photo(idx);
            self.inspector_tab = EditorInspectorTab::ClipAndPhoto;
        }
        if let Some(idx) = delete_idx {
            self.push_undo_snapshot();
            if let Some(clip) = self.active_clip_mut() {
                if idx < clip.photo_overlays.len() {
                    clip.photo_overlays.remove(idx);
                }
            }
            self.selected_photo_idx = None;
            self.timeline_selection = TimelineSelection::None;
            self.mark_dirty();
        }

        action
    }

    fn render_caption_library(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        ffmpeg_path: Option<&PathBuf>,
        whisper_ready: bool,
        pending_still_seek: &mut Option<(PathBuf, f64, bool, Option<String>, Option<PathBuf>)>,
    ) -> EditorAction {
        let mut action = EditorAction::None;

        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("editor_whisper_lang")
                .selected_text(RichText::new(self.whisper_lang.label()).size(11.0))
                .width(105.0)
                .show_ui(ui, |ui| {
                    for l in SubtitleLang::ALL {
                        ui.selectable_value(&mut self.whisper_lang, l, l.label());
                    }
                });
            let btn_txt = if self.active_clip().is_some_and(|c| c.segments.is_empty()) {
                "Auto Caption"
            } else {
                "Transkrip Ulang"
            };
            if ui
                .add_enabled(
                    whisper_ready && ffmpeg_path.is_some() && !self.transcribing_whisper,
                    lime_button(btn_txt),
                )
                .on_hover_text(if whisper_ready {
                    "Buat subtitle otomatis dari audio video dengan Whisper AI"
                } else {
                    "Pasang Whisper AI di Setelan terlebih dahulu"
                })
                .clicked()
            {
                if let Some(clip) = self.active_clip() {
                    action = EditorAction::TranscribeWithWhisper {
                        clip_id: clip.id.clone(),
                        video_path: clip.base_video_path.clone(),
                        lang: self.whisper_lang,
                    };
                }
            }
        });

        ui.add_space(6.0);
        let dur = self
            .active_clip()
            .map(effective_timeline_duration)
            .unwrap_or(10.0)
            .max(1.0);
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.search_query)
                    .desired_width((ui.available_width() - 88.0).max(80.0))
                    .hint_text("Cari kata..."),
            );
            if ui.add(secondary_button("+ Segmen", pal)).clicked() {
                self.push_undo_snapshot();
                let start = self.playhead_sec.clamp(0.0, (dur - 0.5).max(0.0));
                let end = (start + 2.0).min(dur.max(start + 0.5));
                if let Some(clip) = self.active_clip_mut() {
                    let id = next_segment_id(&clip.segments);
                    let mut seg = CaptionSegment {
                        id,
                        start,
                        end,
                        text: "Teks baru".to_string(),
                        words: Vec::new(),
                    };
                    recompute_segment_words(&mut seg);
                    clip.segments.push(seg);
                    clip.segments.sort_by(|a, b| a.start.total_cmp(&b.start));
                    let pos = clip.segments.iter().position(|s| s.id == id);
                    self.selected_seg_idx = pos;
                    if let Some(p) = pos {
                        self.timeline_selection = TimelineSelection::Caption(p);
                    }
                    self.inspector_tab = EditorInspectorTab::Text;
                }
                self.mark_dirty();
            }
        });

        ui.add_space(6.0);
        let filter_low = self.search_query.trim().to_lowercase();
        let segs: Vec<(usize, f64, f64, String)> = self
            .active_clip()
            .map(|c| {
                c.segments
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| {
                        filter_low.is_empty() || s.text.to_lowercase().contains(&filter_low)
                    })
                    .map(|(i, s)| (i, s.start, s.end, s.text.clone()))
                    .collect()
            })
            .unwrap_or_default();

        if segs.is_empty() {
            ui.label(
                RichText::new("Belum ada segmen caption.")
                    .size(11.5)
                    .color(pal.micro),
            );
            return action;
        }

        let mut click_jump: Option<(usize, f64)> = None;
        for (idx, s, e, txt) in segs {
            let selected = self.selected_seg_idx == Some(idx);
            let active_now = self.playhead_sec >= s && self.playhead_sec <= e;
            let border_col = if selected || active_now {
                pal.accent
            } else {
                pal.control_border
            };
            let bg = if selected {
                Color32::from_rgba_unmultiplied(pal.accent.r(), pal.accent.g(), pal.accent.b(), 22)
            } else {
                pal.control
            };
            let resp = egui::Frame::new()
                .fill(bg)
                .stroke(Stroke::new(1.0_f32, border_col))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new(format!("#{}  {}", idx + 1, format_timestamp(s)))
                            .monospace()
                            .size(10.0)
                            .color(if active_now { pal.accent } else { STATUS_CYAN }),
                    );
                    ui.add(
                        egui::Label::new(RichText::new(&txt).size(11.5).color(pal.text)).truncate(),
                    );
                })
                .response
                .interact(Sense::click());
            if resp.clicked() {
                click_jump = Some((idx, s));
            }
            ui.add_space(3.0);
        }

        if let Some((idx, t)) = click_jump {
            self.selected_seg_idx = Some(idx);
            self.timeline_selection = TimelineSelection::Caption(idx);
            self.inspector_tab = EditorInspectorTab::Text;
            if let Some(req) = self.seek_to(ffmpeg_path, t, ctx) {
                *pending_still_seek = Some(req);
            }
        }

        action
    }

    fn render_live_preview_card(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        panel_w: f32,
        panel_h: f32,
        ffmpeg_path: Option<&PathBuf>,
    ) -> EditorAction {
        let mut action = EditorAction::None;
        let Some(clip_snap) = self.active_clip().cloned() else {
            return action;
        };
        let is_vert = clip_snap.aspect_ratio.is_vertical();
        let dur = effective_timeline_duration(&clip_snap);

        egui::Frame::new()
            .fill(pal.card)
            .stroke(Stroke::new(1.0_f32, pal.card_border))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_min_height((panel_h - 22.0).max(200.0));
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new("Seret teks/foto di layar")
                                .size(10.0)
                                .color(pal.muted),
                        );

                        let rem_w = ui.available_width().max(100.0);
                        ui.allocate_ui_with_layout(
                            Vec2::new(rem_w, 24.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                ui.label(
                                    RichText::new(if is_vert { "PLAYER 9:16" } else { "PLAYER 16:9" })
                                        .size(10.5)
                                        .strong()
                                        .color(pal.micro),
                                );
                                let mut chosen_ratio = clip_snap.aspect_ratio;
                                egui::ComboBox::from_id_salt("editor_player_ratio_combo")
                                    .selected_text(
                                        RichText::new(clip_snap.aspect_ratio.label())
                                            .size(10.5)
                                            .strong(),
                                    )
                                    .width(140.0)
                                    .show_ui(ui, |ui| {
                                        for r in AspectRatioMode::ALL {
                                            ui.selectable_value(&mut chosen_ratio, r, r.label());
                                        }
                                    });
                                if chosen_ratio != clip_snap.aspect_ratio {
                                    action = EditorAction::ChangeAspectRatio {
                                        clip_id: clip_snap.id.clone(),
                                        ratio: chosen_ratio,
                                        webcam_corner: clip_snap.webcam_corner,
                                    };
                                }
                                if self.analyzing_ratio {
                                    ui.spinner();
                                }
                            },
                        );
                    });
                });
                ui.add_space(4.0);

                // Strictly fit player canvas inside available height & width
                let max_canvas_w = (panel_w - 24.0).max(160.0);
                let max_canvas_h = (panel_h - 84.0).max(150.0);
                let (canvas_w, canvas_h) = if is_vert {
                    let w_from_h = max_canvas_h * (9.0 / 16.0);
                    let w = w_from_h.min(max_canvas_w);
                    (w, w * (16.0 / 9.0))
                } else {
                    let h_from_w = max_canvas_w * (9.0 / 16.0);
                    if h_from_w <= max_canvas_h {
                        (max_canvas_w, h_from_w)
                    } else {
                        let w = max_canvas_h * (16.0 / 9.0);
                        (w, max_canvas_h)
                    }
                };

                ui.vertical_centered(|ui| {
                    let (canvas_rect, _) =
                        ui.allocate_exact_size(Vec2::new(canvas_w, canvas_h), Sense::hover());
                    let painter = ui.painter_at(canvas_rect);
                    painter.rect_filled(canvas_rect, CornerRadius::same(8), Color32::BLACK);

                    if let Some(tex) = &self.frame_tex {
                        painter.image(
                            tex.id(),
                            canvas_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    } else {
                        painter.text(
                            canvas_rect.center(),
                            Align2::CENTER_CENTER,
                            "Klik Putar untuk pratinjau",
                            FontId::proportional(11.0),
                            pal.muted,
                        );
                    }

                    // Draw active Photo Overlays (draggable to reposition)
                    let mut dragged_photo: Option<(usize, Vec2)> = None;
                    let mut clicked_photo: Option<usize> = None;
                    for (idx, photo) in clip_snap.photo_overlays.iter().enumerate() {
                        let visible = self.playhead_sec >= photo.start_sec - 0.01
                            && self.playhead_sec <= photo.end_sec + 0.01;
                        if !visible {
                            continue;
                        }
                        if let Some(tex) = self.photo_textures.get(&photo.path) {
                            let nat = tex.size_vec2();
                            let aspect = (nat.y / nat.x.max(1.0)).clamp(0.25, 4.0);
                            let draw_w = (canvas_w * (photo.scale_pct.clamp(8.0, 95.0) / 100.0))
                                .max(18.0);
                            let draw_h = (draw_w * aspect).min(canvas_h * 0.9);
                            let px = canvas_rect.left()
                                + (photo.pos_x_pct.clamp(5.0, 95.0) / 100.0) * canvas_w;
                            let py = canvas_rect.top()
                                + (photo.pos_y_pct.clamp(5.0, 95.0) / 100.0) * canvas_h;
                            let p_rect = Rect::from_center_size(
                                Pos2::new(px, py),
                                Vec2::new(draw_w, draw_h),
                            );
                            let alpha = (photo.opacity.clamp(0.1, 1.0) * 255.0).round() as u8;
                            painter.image(
                                tex.id(),
                                p_rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::from_rgba_unmultiplied(255, 255, 255, alpha),
                            );

                            let p_resp = ui.interact(
                                p_rect.intersect(canvas_rect),
                                egui::Id::new(("ed_photo_drag", clip_snap.id.as_str(), photo.id)),
                                Sense::click_and_drag(),
                            );
                            let is_sel = self.selected_photo_idx == Some(idx);
                            if is_sel || p_resp.hovered() || p_resp.dragged() {
                                painter.rect_stroke(
                                    p_rect.intersect(canvas_rect),
                                    CornerRadius::same(4),
                                    Stroke::new(1.4_f32, pal.accent),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            if p_resp.clicked() || p_resp.drag_started() {
                                clicked_photo = Some(idx);
                            }
                            if p_resp.dragged() {
                                dragged_photo = Some((idx, p_resp.drag_delta()));
                            }
                        }
                    }

                    if let Some(idx) = clicked_photo {
                        self.selected_photo_idx = Some(idx);
                        self.timeline_selection = TimelineSelection::Photo(idx);
                        self.inspector_tab = EditorInspectorTab::ClipAndPhoto;
                    }
                    if let Some((idx, delta)) = dragged_photo {
                        if let Some(clip) = self.active_clip_mut() {
                            if let Some(p) = clip.photo_overlays.get_mut(idx) {
                                p.pos_x_pct = (p.pos_x_pct + (delta.x / canvas_w.max(1.0)) * 100.0)
                                    .clamp(5.0, 95.0);
                                p.pos_y_pct = (p.pos_y_pct + (delta.y / canvas_h.max(1.0)) * 100.0)
                                    .clamp(5.0, 95.0);
                            }
                        }
                        self.mark_dirty();
                    }

                    // Live WYSIWYG subtitle overlay with free pointer drag positioning
                    let style = &clip_snap.subtitle_style;
                    let preview_caption = active_caption_preview_state(
                        &clip_snap.segments,
                        style,
                        self.playhead_sec,
                        is_vert,
                    )
                    .or_else(|| {
                        self.selected_seg_idx
                            .and_then(|idx| clip_snap.segments.get(idx))
                            .map(|seg| {
                                let sample_words = seg
                                    .text
                                    .split_whitespace()
                                    .enumerate()
                                    .map(|(j, w)| crate::editor::PreviewCaptionWord {
                                        text: if style.uppercase {
                                            w.to_uppercase()
                                        } else {
                                            w.to_string()
                                        },
                                        highlighted: j == 0,
                                    })
                                    .collect::<Vec<_>>();
                                crate::editor::PreviewCaptionRender {
                                    raw_line: seg.text.clone(),
                                    words: sample_words,
                                }
                            })
                    });

                    let cx = canvas_rect.left()
                        + (style.pos_x_pct.clamp(5.0, 95.0) / 100.0) * canvas_w;
                    let cy = canvas_rect.top()
                        + (style.pos_y_pct.clamp(8.0, 92.0) / 100.0) * canvas_h;
                    let box_w =
                        (canvas_w * (style.box_width_pct.clamp(40.0, 96.0) / 100.0)).max(68.0);
                    let ref_res_y = if is_vert { 1920.0 } else { 1080.0 };
                    let scale_factor = canvas_h / ref_res_y;
                    let eff_font = if is_vert {
                        style.font_size as f32
                    } else {
                        (style.font_size as f32 * 0.82).max(24.0)
                    };
                    let draw_px_font = (eff_font * scale_factor).clamp(10.0, 38.0);
                    let est_h = (draw_px_font * 2.6).max(30.0);
                    let drag_rect =
                        Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(box_w, est_h))
                            .intersect(canvas_rect);

                    let drag_resp = ui.interact(
                        drag_rect,
                        drag_resp_id(clip_snap.id.as_str()),
                        Sense::drag(),
                    );
                    if drag_resp.hovered() || drag_resp.dragged() {
                        painter.rect_stroke(
                            drag_rect,
                            CornerRadius::same(5),
                            Stroke::new(1.2_f32, pal.accent),
                            egui::StrokeKind::Inside,
                        );
                    }
                    if drag_resp.dragged() {
                        let delta = drag_resp.drag_delta();
                        if let Some(clip) = self.active_clip_mut() {
                            let mut nx = clip.subtitle_style.pos_x_pct
                                + (delta.x / canvas_w.max(1.0)) * 100.0;
                            let ny = clip.subtitle_style.pos_y_pct
                                + (delta.y / canvas_h.max(1.0)) * 100.0;
                            if (nx - 50.0).abs() < 2.0 {
                                nx = 50.0;
                                let center_x = canvas_rect.center().x;
                                painter.line_segment(
                                    [
                                        Pos2::new(center_x, canvas_rect.top()),
                                        Pos2::new(center_x, canvas_rect.bottom()),
                                    ],
                                    Stroke::new(
                                        1.0_f32,
                                        Color32::from_rgba_unmultiplied(218, 248, 56, 120),
                                    ),
                                );
                            }
                            clip.subtitle_style.pos_x_pct = nx.clamp(5.0, 95.0);
                            clip.subtitle_style.pos_y_pct = ny.clamp(8.0, 92.0);
                        }
                        self.mark_dirty();
                    }

                    if let Some(cap) = preview_caption {
                        let outline_col = Color32::from_rgb(
                            style.outline_color[0],
                            style.outline_color[1],
                            style.outline_color[2],
                        );
                        let text_col = Color32::from_rgb(
                            style.text_color[0],
                            style.text_color[1],
                            style.text_color[2],
                        );
                        let hi_col = Color32::from_rgb(
                            style.highlight_color[0],
                            style.highlight_color[1],
                            style.highlight_color[2],
                        );
                        let font_id = FontId::new(draw_px_font, FontFamily::Proportional);

                        let mut job = egui::text::LayoutJob::default();
                        job.halign = Align::Center;
                        job.wrap.max_width = box_w;
                        for (j, w) in cap.words.iter().enumerate() {
                            if j > 0 {
                                job.append(
                                    " ",
                                    0.0,
                                    egui::TextFormat {
                                        font_id: font_id.clone(),
                                        color: text_col,
                                        ..Default::default()
                                    },
                                );
                            }
                            job.append(
                                &w.text,
                                0.0,
                                egui::TextFormat {
                                    font_id: font_id.clone(),
                                    color: if w.highlighted { hi_col } else { text_col },
                                    ..Default::default()
                                },
                            );
                        }

                        if style.outline_width > 0.2 {
                            let outline_px =
                                (style.outline_width * scale_factor * 1.4).clamp(1.0, 3.0);
                            let mut outline_job = egui::text::LayoutJob::default();
                            outline_job.halign = Align::Center;
                            outline_job.wrap.max_width = box_w;
                            for (j, w) in cap.words.iter().enumerate() {
                                if j > 0 {
                                    outline_job.append(
                                        " ",
                                        0.0,
                                        egui::TextFormat {
                                            font_id: font_id.clone(),
                                            color: outline_col,
                                            ..Default::default()
                                        },
                                    );
                                }
                                outline_job.append(
                                    &w.text,
                                    0.0,
                                    egui::TextFormat {
                                        font_id: font_id.clone(),
                                        color: outline_col,
                                        ..Default::default()
                                    },
                                );
                            }
                            let og = painter.layout_job(outline_job);
                            let base_pos = Pos2::new(
                                cx - og.rect.center().x,
                                cy - og.rect.center().y,
                            );
                            for (dx, dy) in [
                                (-outline_px, 0.0_f32),
                                (outline_px, 0.0_f32),
                                (0.0_f32, -outline_px),
                                (0.0_f32, outline_px),
                                (-outline_px, -outline_px),
                                (outline_px, outline_px),
                            ] {
                                painter.galley(
                                    base_pos + Vec2::new(dx, dy),
                                    og.clone(),
                                    outline_col,
                                );
                            }
                        }

                        let galley = painter.layout_job(job);
                        let fg_pos = Pos2::new(
                            cx - galley.rect.center().x,
                            cy - galley.rect.center().y,
                        );
                        painter.galley(fg_pos, galley, text_col);
                    }

                    painter.rect_stroke(
                        canvas_rect,
                        CornerRadius::same(8),
                        Stroke::new(1.0_f32, pal.control_border),
                        egui::StrokeKind::Inside,
                    );
                });

                ui.add_space(6.0);

                // Professional symbol-only CapCut transport bar
                let snap = self.player.snapshot();
                let is_playing = matches!(snap.state, PlaybackState::Playing);
                let is_buf = matches!(snap.state, PlaybackState::Buffering);
                let is_paused = matches!(snap.state, PlaybackState::Paused);

                ui.horizontal(|ui| {
                    // Left: timecode
                    ui.label(
                        RichText::new(format_timestamp(self.playhead_sec))
                            .monospace()
                            .size(11.0)
                            .strong()
                            .color(pal.accent),
                    );
                    ui.label(
                        RichText::new(format!("/ {}", format_timestamp(dur)))
                            .monospace()
                            .size(11.0)
                            .color(pal.muted),
                    );

                    // Right: Mute + Loop icon buttons
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        if vector_icon_button(
                            ui,
                            MediaIcon::Loop,
                            Vec2::new(28.0, 26.0),
                            self.loop_play,
                            false,
                            pal,
                        )
                        .on_hover_text("Putar berulang (Loop)")
                        .clicked()
                        {
                            self.loop_play = !self.loop_play;
                        }

                        if vector_icon_button(
                            ui,
                            if self.muted {
                                MediaIcon::VolumeOff
                            } else {
                                MediaIcon::VolumeOn
                            },
                            Vec2::new(28.0, 26.0),
                            false,
                            false,
                            pal,
                        )
                        .on_hover_text(if self.muted { "Nyalakan audio" } else { "Bisukan audio" })
                        .clicked()
                        {
                            self.muted = !self.muted;
                            self.player.set_muted(self.muted);
                        }

                        // Center: Play/Pause & Stop symbol buttons
                        let rem_w = ui.available_width().max(64.0);
                        ui.allocate_ui_with_layout(
                            Vec2::new(rem_w, 26.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                let center_pad = ((rem_w - 66.0) * 0.5).max(0.0);
                                ui.add_space(center_pad);
                                if is_buf {
                                    ui.spinner();
                                } else if vector_icon_button(
                                    ui,
                                    if is_playing {
                                        MediaIcon::Pause
                                    } else {
                                        MediaIcon::Play
                                    },
                                    Vec2::new(32.0, 26.0),
                                    false,
                                    true,
                                    pal,
                                )
                                .on_hover_text(if is_playing {
                                    "Jeda (Spasi)"
                                } else {
                                    "Putar (Spasi)"
                                })
                                .clicked()
                                {
                                    self.toggle_play_pause(ffmpeg_path, ctx);
                                }

                                ui.add_enabled_ui(is_playing || is_paused || is_buf, |ui| {
                                    if vector_icon_button(
                                        ui,
                                        MediaIcon::Stop,
                                        Vec2::new(28.0, 26.0),
                                        false,
                                        false,
                                        pal,
                                    )
                                    .on_hover_text("Hentikan playback")
                                    .clicked()
                                    {
                                        self.stop_playback();
                                        self.playhead_sec = 0.0;
                                    }
                                });
                            },
                        );
                    });
                });
            });

        action
    }

    fn render_inspector_card(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        panel_h: f32,
        ffmpeg_path: Option<&PathBuf>,
        pending_still_seek: &mut Option<(PathBuf, f64, bool, Option<String>, Option<PathBuf>)>,
    ) -> EditorAction {
        let mut action = EditorAction::None;

        egui::Frame::new()
            .fill(pal.card)
            .stroke(Stroke::new(1.0_f32, pal.card_border))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_min_height((panel_h - 22.0).max(200.0));
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let tab_w = ((ui.available_width() - 8.0) / 3.0).max(66.0);
                    for (tab, label) in [
                        (EditorInspectorTab::Text, "Teks"),
                        (EditorInspectorTab::Style, "Gaya"),
                        (EditorInspectorTab::ClipAndPhoto, "Klip & Foto"),
                    ] {
                        let active = self.inspector_tab == tab;
                        let fill = if active { pal.accent } else { pal.control };
                        let fg = if active { pal.accent_text } else { pal.text };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(label).size(11.5).strong().color(fg),
                                )
                                .fill(fill)
                                .corner_radius(CornerRadius::same(7))
                                .min_size(Vec2::new(tab_w, 26.0)),
                            )
                            .clicked()
                        {
                            self.inspector_tab = tab;
                        }
                    }
                });

                ui.add_space(8.0);
                let scroll_h = (panel_h - 62.0).max(140.0);
                ScrollArea::vertical()
                    .id_salt("editor_inspector_scroll")
                    .max_height(scroll_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.inspector_tab {
                        EditorInspectorTab::Text => {
                            self.render_text_inspector(
                                ui,
                                ctx,
                                pal,
                                ffmpeg_path,
                                pending_still_seek,
                            );
                        }
                        EditorInspectorTab::Style => {
                            self.render_style_inspector(ui, pal);
                        }
                        EditorInspectorTab::ClipAndPhoto => {
                            let act = self.render_clip_and_photo_inspector(
                                ui,
                                ctx,
                                pal,
                                ffmpeg_path,
                                pending_still_seek,
                            );
                            if matches!(action, EditorAction::None) {
                                action = act;
                            }
                        }
                    });
            });

        action
    }

    fn render_text_inspector(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        ffmpeg_path: Option<&PathBuf>,
        pending_still_seek: &mut Option<(PathBuf, f64, bool, Option<String>, Option<PathBuf>)>,
    ) {
        let dur = self
            .active_clip()
            .map(effective_timeline_duration)
            .unwrap_or(10.0)
            .max(1.0);

        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.search_query)
                    .desired_width((ui.available_width() - 96.0).max(80.0))
                    .hint_text("Cari teks..."),
            );
            if ui.add(lime_button("+ Segmen")).clicked() {
                self.push_undo_snapshot();
                let start = self.playhead_sec.clamp(0.0, (dur - 0.5).max(0.0));
                let end = (start + 2.0).min(dur.max(start + 0.5));
                if let Some(clip) = self.active_clip_mut() {
                    let id = next_segment_id(&clip.segments);
                    let mut seg = CaptionSegment {
                        id,
                        start,
                        end,
                        text: "Teks baru".to_string(),
                        words: Vec::new(),
                    };
                    recompute_segment_words(&mut seg);
                    clip.segments.push(seg);
                    clip.segments.sort_by(|a, b| a.start.total_cmp(&b.start));
                    let new_pos = clip.segments.iter().position(|s| s.id == id);
                    self.selected_seg_idx = new_pos;
                    if let Some(p) = new_pos {
                        self.timeline_selection = TimelineSelection::Caption(p);
                    }
                }
                self.mark_dirty();
            }
        });

        ui.add_space(8.0);

        let filter_lower = self.search_query.trim().to_lowercase();
        let seg_count = self.active_clip().map(|c| c.segments.len()).unwrap_or(0);
        if seg_count == 0 {
            ui.add_space(18.0);
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new("Belum ada segmen caption.")
                        .size(12.5)
                        .strong()
                        .color(pal.text),
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new("Buka tab Caption di panel kiri untuk Auto Caption AI, atau klik + Segmen.")
                        .size(11.0)
                        .color(pal.muted),
                );
            });
            return;
        }

        let mut seek_target: Option<f64> = None;
        let mut split_target: Option<usize> = None;
        let mut merge_target: Option<usize> = None;
        let mut delete_target: Option<usize> = None;
        let mut new_selected: Option<usize> = None;
        let mut edited = false;

        let cur_selected = self.selected_seg_idx;
        let cur_playhead = self.playhead_sec;
        let Some(clip) = self.active_clip_mut() else {
            return;
        };

        for idx in 0..clip.segments.len() {
            let matches_filter = filter_lower.is_empty()
                || clip.segments[idx].text.to_lowercase().contains(&filter_lower);
            if !matches_filter {
                continue;
            }

            let is_selected = cur_selected == Some(idx);
            let is_playing_here = cur_playhead >= clip.segments[idx].start
                && cur_playhead <= clip.segments[idx].end;
            let border_col = if is_playing_here || is_selected {
                pal.accent
            } else {
                pal.control_border
            };

            egui::Frame::new()
                .fill(pal.control)
                .stroke(Stroke::new(
                    if is_selected { 1.5_f32 } else { 1.0_f32 },
                    border_col,
                ))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    let seg_start = clip.segments[idx].start;
                    let seg_end = clip.segments[idx].end;
                    ui.horizontal(|ui| {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            if ui.small_button("Hapus").clicked() {
                                delete_target = Some(idx);
                            }
                            if idx + 1 < seg_count && ui.small_button("Gabung").clicked() {
                                merge_target = Some(idx);
                            }
                            if clip.segments[idx].text.split_whitespace().count() >= 2
                                && ui.small_button("Pisah").clicked()
                            {
                                split_target = Some(idx);
                            }
                            let rem_w = ui.available_width().max(40.0);
                            ui.allocate_ui_with_layout(
                                Vec2::new(rem_w, 20.0),
                                Layout::left_to_right(Align::Center),
                                |ui| {
                                    let time_btn_lbl = format!(
                                        "#{} {}-{}",
                                        idx + 1,
                                        format_timestamp(seg_start),
                                        format_timestamp(seg_end)
                                    );
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(time_btn_lbl)
                                                    .monospace()
                                                    .size(10.5)
                                                    .color(if is_playing_here {
                                                        pal.accent
                                                    } else {
                                                        STATUS_CYAN
                                                    }),
                                            )
                                            .frame(false),
                                        )
                                        .on_hover_text("Klik untuk melompat ke detik ini")
                                        .clicked()
                                    {
                                        new_selected = Some(idx);
                                        seek_target = Some(seg_start);
                                    }
                                },
                            );
                        });
                    });

                    ui.add_space(4.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut clip.segments[idx].text)
                            .desired_width(f32::INFINITY)
                            .font(FontId::proportional(12.5)),
                    );
                    if resp.gained_focus() {
                        new_selected = Some(idx);
                        seek_target = Some(clip.segments[idx].start);
                    }
                    if resp.changed() {
                        recompute_segment_words(&mut clip.segments[idx]);
                        edited = true;
                    }

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        ui.label(RichText::new("M:").size(10.0).color(pal.micro));
                        if ui.small_button("-0.1").clicked() {
                            clip.segments[idx].start = (clip.segments[idx].start - 0.1).max(0.0);
                            recompute_segment_words(&mut clip.segments[idx]);
                            edited = true;
                        }
                        if ui.small_button("+0.1").clicked() {
                            clip.segments[idx].start = (clip.segments[idx].start + 0.1)
                                .min((clip.segments[idx].end - 0.15).max(0.0));
                            recompute_segment_words(&mut clip.segments[idx]);
                            edited = true;
                        }
                        ui.add_space(6.0);
                        ui.label(RichText::new("S:").size(10.0).color(pal.micro));
                        if ui.small_button("-0.1 ").clicked() {
                            clip.segments[idx].end = (clip.segments[idx].end - 0.1)
                                .max(clip.segments[idx].start + 0.15);
                            recompute_segment_words(&mut clip.segments[idx]);
                            edited = true;
                        }
                        if ui.small_button("+0.1 ").clicked() {
                            clip.segments[idx].end = (clip.segments[idx].end + 0.1).min(dur);
                            recompute_segment_words(&mut clip.segments[idx]);
                            edited = true;
                        }
                    });
                });
            ui.add_space(5.0);
        }

        if let Some(s) = new_selected {
            self.selected_seg_idx = Some(s);
            self.timeline_selection = TimelineSelection::Caption(s);
        }
        if let Some(i) = split_target {
            self.push_undo_snapshot();
            if let Some(clip) = self.active_clip_mut() {
                if split_segment(&mut clip.segments, i) {
                    edited = true;
                }
            }
        }
        if let Some(i) = merge_target {
            self.push_undo_snapshot();
            if let Some(clip) = self.active_clip_mut() {
                if merge_segment_with_next(&mut clip.segments, i) {
                    edited = true;
                }
            }
        }
        if let Some(i) = delete_target {
            self.push_undo_snapshot();
            if let Some(clip) = self.active_clip_mut() {
                if i < clip.segments.len() {
                    clip.segments.remove(i);
                    self.selected_seg_idx = None;
                    self.timeline_selection = TimelineSelection::None;
                    edited = true;
                }
            }
        }

        if edited {
            self.mark_dirty();
        }
        if let Some(t) = seek_target {
            if let Some(req) = self.seek_to(ffmpeg_path, t, ctx) {
                *pending_still_seek = Some(req);
            }
        }
    }

    fn render_style_inspector(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        let mut changed = false;
        let Some(clip) = self.active_clip_mut() else {
            return;
        };
        let style = &mut clip.subtitle_style;

        ui.label(RichText::new("4 PRESET CEPAT").size(10.0).strong().color(pal.micro));
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            for preset in SubtitleStylePreset::ALL {
                let active = style.preset == preset;
                let fill = if active {
                    Color32::from_rgba_unmultiplied(pal.accent.r(), pal.accent.g(), pal.accent.b(), 26)
                } else {
                    pal.control
                };
                let stroke = Stroke::new(
                    if active { 1.5_f32 } else { 1.0_f32 },
                    if active { pal.accent } else { pal.control_border },
                );
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(preset.label())
                                .size(11.0)
                                .strong()
                                .color(if active { pal.accent } else { pal.text }),
                        )
                        .fill(fill)
                        .stroke(stroke)
                        .corner_radius(CornerRadius::same(7))
                        .min_size(Vec2::new(104.0, 26.0)),
                    )
                    .on_hover_text(preset.short_desc())
                    .clicked()
                {
                    style.apply_preset(preset);
                    changed = true;
                }
            }
        });

        ui.add_space(8.0);
        ui.label(RichText::new("MODE KEMUNCULAN").size(10.0).strong().color(pal.micro));
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            for mode in SubtitleDisplayMode::ALL {
                let active = style.display_mode == mode;
                let fill = if active { pal.accent } else { pal.control };
                let fg = if active { pal.accent_text } else { pal.text };
                if ui
                    .add(
                        egui::Button::new(RichText::new(mode.label()).size(11.0).strong().color(fg))
                            .fill(fill)
                            .corner_radius(CornerRadius::same(6))
                            .min_size(Vec2::new(0.0, 24.0)),
                    )
                    .on_hover_text(mode.short_desc())
                    .clicked()
                {
                    style.display_mode = mode;
                    changed = true;
                }
            }
        });

        ui.add_space(10.0);
        ui.label(RichText::new("FONT, UKURAN & WARNA").size(10.0).strong().color(pal.micro));
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            ui.label(RichText::new("Font:").size(11.5).color(pal.muted));
            egui::ComboBox::from_id_salt("editor_font_combo")
                .selected_text(RichText::new(&style.font_name).size(11.5))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for &f in SubtitleStyleConfig::RECOMMENDED_FONTS {
                        if ui
                            .selectable_value(&mut style.font_name, f.to_string(), f)
                            .clicked()
                        {
                            changed = true;
                        }
                    }
                });
            if ui
                .add(
                    egui::TextEdit::singleline(&mut style.font_name)
                        .desired_width(84.0)
                        .hint_text("Font lain..."),
                )
                .changed()
            {
                changed = true;
            }
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Ukuran:").size(11.5).color(pal.muted));
            let mut sz = style.font_size as f32;
            if ui
                .add(egui::Slider::new(&mut sz, 28.0..=120.0).suffix(" px"))
                .changed()
            {
                style.font_size = sz.round() as u16;
                changed = true;
            }
        });

        ui.horizontal(|ui| {
            if toggle_switch(ui, &mut style.bold, pal).changed() {
                changed = true;
            }
            ui.label(RichText::new("Tebal").size(11.5).color(pal.text));
            ui.add_space(8.0);
            if toggle_switch(ui, &mut style.uppercase, pal).changed() {
                changed = true;
            }
            ui.label(RichText::new("KAPITAL").size(11.5).color(pal.text));
        });

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Teks:").size(11.0).color(pal.muted));
            if ui.color_edit_button_srgb(&mut style.text_color).changed() {
                changed = true;
            }
            ui.label(RichText::new("Sorot:").size(11.0).color(pal.muted));
            if ui
                .color_edit_button_srgb(&mut style.highlight_color)
                .changed()
            {
                changed = true;
            }
            ui.label(RichText::new("Garis:").size(11.0).color(pal.muted));
            if ui.color_edit_button_srgb(&mut style.outline_color).changed() {
                changed = true;
            }
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Outline:").size(11.5).color(pal.muted));
            if ui
                .add(egui::Slider::new(&mut style.outline_width, 0.0..=14.0).step_by(0.5))
                .changed()
            {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Lebar:").size(11.5).color(pal.muted));
            if ui
                .add(egui::Slider::new(&mut style.box_width_pct, 40.0..=96.0).suffix("%"))
                .changed()
            {
                changed = true;
            }
        });

        ui.add_space(8.0);
        ui.label(RichText::new("POSISI & TIMING").size(10.0).strong().color(pal.micro));
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("X:").size(11.5).color(pal.muted));
            if ui
                .add(egui::Slider::new(&mut style.pos_x_pct, 5.0..=95.0).suffix("%"))
                .changed()
            {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Y:").size(11.5).color(pal.muted));
            if ui
                .add(egui::Slider::new(&mut style.pos_y_pct, 8.0..=92.0).suffix("%"))
                .changed()
            {
                changed = true;
            }
            if ui.small_button("Reset").clicked() {
                style.pos_x_pct = 50.0;
                style.pos_y_pct = 78.0;
                changed = true;
            }
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Timing:").size(11.5).color(pal.muted));
            if ui
                .add(
                    egui::Slider::new(&mut style.timing_offset_sec, -3.0..=3.0)
                        .step_by(0.05)
                        .suffix("s"),
                )
                .changed()
            {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            for (lbl, delta) in [
                ("-0.2s", -0.2),
                ("-0.05s", -0.05),
                ("0.0s", 0.0),
                ("+0.05s", 0.05),
                ("+0.2s", 0.2),
            ] {
                if ui.small_button(lbl).clicked() {
                    if delta == 0.0 {
                        style.timing_offset_sec = 0.0;
                    } else {
                        style.timing_offset_sec =
                            (style.timing_offset_sec + delta).clamp(-3.0, 3.0);
                    }
                    changed = true;
                }
            }
        });

        if changed {
            style.clamp_fields();
            self.mark_dirty();
        }
    }

    fn render_clip_and_photo_inspector(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        ffmpeg_path: Option<&PathBuf>,
        pending_still_seek: &mut Option<(PathBuf, f64, bool, Option<String>, Option<PathBuf>)>,
    ) -> EditorAction {
        let mut action = EditorAction::None;
        let Some(clip_snap) = self.active_clip().cloned() else {
            return action;
        };
        let eff_dur = effective_timeline_duration(&clip_snap);
        let cuts = normalized_video_cuts(&clip_snap);
        let is_cut_modified = has_custom_video_cuts(&clip_snap);

        // Section 0: Clipper Aspect Ratio Switcher
        ui.label(
            RichText::new("RASIO VIDEO (CLIPPER)")
                .size(10.0)
                .strong()
                .color(pal.micro),
        );
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(pal.control)
            .stroke(Stroke::new(1.0_f32, pal.control_border))
            .corner_radius(CornerRadius::same(7))
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                let col_w = ((ui.available_width() - 6.0) * 0.5).max(88.0);
                for pair in AspectRatioMode::ALL.chunks(2) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        for &mode in pair {
                            let active = clip_snap.aspect_ratio == mode;
                            let fill = if active { pal.accent } else { pal.input_bg };
                            let fg = if active { pal.accent_text } else { pal.text };
                            if ui
                                .add_enabled(
                                    !self.analyzing_ratio,
                                    egui::Button::new(
                                        RichText::new(mode.label()).size(10.5).strong().color(fg),
                                    )
                                    .fill(fill)
                                    .stroke(Stroke::new(
                                        1.0_f32,
                                        if active { pal.accent } else { pal.control_border },
                                    ))
                                    .corner_radius(CornerRadius::same(6))
                                    .min_size(Vec2::new(col_w, 26.0)),
                                )
                                .on_hover_text(mode.short_desc())
                                .clicked()
                                && mode != clip_snap.aspect_ratio
                            {
                                action = EditorAction::ChangeAspectRatio {
                                    clip_id: clip_snap.id.clone(),
                                    ratio: mode,
                                    webcam_corner: clip_snap.webcam_corner,
                                };
                            }
                        }
                    });
                    ui.add_space(4.0);
                }

                if clip_snap.aspect_ratio == AspectRatioMode::GamingWebcam {
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new("Posisi Webcam:")
                            .size(10.5)
                            .color(pal.muted),
                    );
                    ui.add_space(3.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                        for corner in WebcamCorner::ALL {
                            let active = clip_snap.webcam_corner == corner;
                            let fill = if active { pal.accent } else { pal.input_bg };
                            let fg = if active { pal.accent_text } else { pal.text };
                            if ui
                                .add_enabled(
                                    !self.analyzing_ratio,
                                    egui::Button::new(
                                        RichText::new(corner.label()).size(10.0).strong().color(fg),
                                    )
                                    .fill(fill)
                                    .stroke(Stroke::new(
                                        1.0_f32,
                                        if active { pal.accent } else { pal.control_border },
                                    ))
                                    .corner_radius(CornerRadius::same(5))
                                    .min_size(Vec2::new(0.0, 22.0)),
                                )
                                .clicked()
                                && corner != clip_snap.webcam_corner
                            {
                                action = EditorAction::ChangeAspectRatio {
                                    clip_id: clip_snap.id.clone(),
                                    ratio: AspectRatioMode::GamingWebcam,
                                    webcam_corner: corner,
                                };
                            }
                        }
                    });
                }

                if clip_snap.source_height > clip_snap.source_width && clip_snap.source_height > 0 {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "Video sumber sudah 9:16. Mode 16:9 akan menambahkan latar blur; Split/Gaming optimal untuk sumber 16:9.",
                        )
                        .size(10.0)
                        .color(pal.muted),
                    );
                }
            });

        ui.add_space(10.0);

        // Section 1: Video Cut / Split / Trim controls
        ui.label(
            RichText::new("PEMOTONGAN VIDEO")
                .size(10.0)
                .strong()
                .color(pal.micro),
        );
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(pal.control)
            .stroke(Stroke::new(1.0_f32, pal.control_border))
            .corner_radius(CornerRadius::same(7))
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!(
                        "{} segmen  ·  Durasi: {} (Asli {})",
                        cuts.len(),
                        format_timestamp(eff_dur),
                        format_timestamp(clip_snap.duration_sec)
                    ))
                    .size(11.0)
                    .color(pal.text),
                );
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                    if ui.add(lime_button("Potong di Playhead")).clicked() {
                        self.perform_split_at_playhead();
                    }
                    let can_del_cut = cuts.len() > 1 && self.selected_cut_idx.is_some();
                    if ui
                        .add_enabled(can_del_cut, secondary_button("Hapus Segmen", pal))
                        .clicked()
                    {
                        if let Some(ci) = self.selected_cut_idx {
                            self.timeline_selection = TimelineSelection::VideoCut(ci);
                            self.perform_delete_selected(ffmpeg_path, ctx, pending_still_seek);
                        }
                    }
                    if ui
                        .add_enabled(is_cut_modified, secondary_button("Reset Cut", pal))
                        .clicked()
                    {
                        self.stop_playback();
                        self.push_undo_snapshot();
                        if let Some(clip) = self.active_clip_mut() {
                            reset_video_cuts(clip);
                        }
                        self.selected_cut_idx = Some(0);
                        self.timeline_selection = TimelineSelection::VideoCut(0);
                        self.playhead_sec = 0.0;
                        self.mark_dirty();
                        if let Some(req) = self.seek_to(ffmpeg_path, 0.0, ctx) {
                            *pending_still_seek = Some(req);
                        }
                    }
                });

                if let Some(ci) = self.selected_cut_idx.filter(|&i| i < cuts.len()) {
                    ui.add_space(6.0);
                    let src_max = clip_snap.duration_sec.max(0.5);
                    let mut s_val = cuts[ci].src_start;
                    let mut e_val = cuts[ci].src_end;
                    let mut trim_changed = false;
                    ui.label(
                        RichText::new(format!("Trim Segmen Video #{}", ci + 1))
                            .size(10.5)
                            .strong()
                            .color(pal.accent),
                    );
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Awal:").size(11.0).color(pal.muted));
                        if ui
                            .add(
                                egui::Slider::new(&mut s_val, 0.0..=(e_val - 0.25).max(0.0))
                                    .step_by(0.05)
                                    .suffix("s"),
                            )
                            .changed()
                        {
                            trim_changed = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Akhir:").size(11.0).color(pal.muted));
                        if ui
                            .add(
                                egui::Slider::new(&mut e_val, (s_val + 0.25).min(src_max)..=src_max)
                                    .step_by(0.05)
                                    .suffix("s"),
                            )
                            .changed()
                        {
                            trim_changed = true;
                        }
                    });
                    if trim_changed {
                        if let Some(clip) = self.active_clip_mut() {
                            crate::projects::ensure_video_cuts(clip);
                            if let Some(c) = clip.video_cuts.get_mut(ci) {
                                c.src_start = s_val;
                                c.src_end = e_val;
                            }
                        }
                        self.mark_dirty();
                    }
                }
            });

        ui.add_space(10.0);
        ui.label(
            RichText::new("OVERLAY FOTO / STIKER")
                .size(10.0)
                .strong()
                .color(pal.micro),
        );
        ui.add_space(4.0);

        let sel_photo = self
            .selected_photo_idx
            .filter(|&i| i < clip_snap.photo_overlays.len());
        if let Some(p_idx) = sel_photo {
            let mut changed = false;
            let mut delete_photo = false;
            let mut center_photo = false;
            egui::Frame::new()
                .fill(pal.control)
                .stroke(Stroke::new(1.0_f32, pal.accent))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    if let Some(clip) = self.active_clip_mut() {
                        if let Some(p) = clip.photo_overlays.get_mut(p_idx) {
                            ui.label(
                                RichText::new(&p.label)
                                    .size(12.0)
                                    .strong()
                                    .color(pal.text),
                            );
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Mulai:").size(11.0).color(pal.muted));
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut p.start_sec,
                                            0.0..=(eff_dur - 0.2).max(0.1),
                                        )
                                        .step_by(0.1)
                                        .suffix("s"),
                                    )
                                    .changed()
                                {
                                    p.end_sec = p.end_sec.max(p.start_sec + 0.2).min(eff_dur);
                                    changed = true;
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Selesai:").size(11.0).color(pal.muted));
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut p.end_sec,
                                            (p.start_sec + 0.2).min(eff_dur)..=eff_dur,
                                        )
                                        .step_by(0.1)
                                        .suffix("s"),
                                    )
                                    .changed()
                                {
                                    changed = true;
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Ukuran:").size(11.0).color(pal.muted));
                                if ui
                                    .add(egui::Slider::new(&mut p.scale_pct, 8.0..=95.0).suffix("%"))
                                    .changed()
                                {
                                    changed = true;
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Opasitas:").size(11.0).color(pal.muted));
                                let mut op_pct = p.opacity * 100.0;
                                if ui
                                    .add(egui::Slider::new(&mut op_pct, 10.0..=100.0).suffix("%"))
                                    .changed()
                                {
                                    p.opacity = (op_pct / 100.0).clamp(0.1, 1.0);
                                    changed = true;
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("X:").size(11.0).color(pal.muted));
                                if ui
                                    .add(egui::Slider::new(&mut p.pos_x_pct, 5.0..=95.0).suffix("%"))
                                    .changed()
                                {
                                    changed = true;
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Y:").size(11.0).color(pal.muted));
                                if ui
                                    .add(egui::Slider::new(&mut p.pos_y_pct, 5.0..=95.0).suffix("%"))
                                    .changed()
                                {
                                    changed = true;
                                }
                            });
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                if ui.add(secondary_button("Tengah", pal)).clicked() {
                                    center_photo = true;
                                }
                                if ui.add(secondary_button("Hapus Foto", pal)).clicked() {
                                    delete_photo = true;
                                }
                            });
                        }
                    }
                });
            if center_photo {
                self.push_undo_snapshot();
                if let Some(clip) = self.active_clip_mut() {
                    if let Some(p) = clip.photo_overlays.get_mut(p_idx) {
                        p.pos_x_pct = 50.0;
                        p.pos_y_pct = 35.0;
                        changed = true;
                    }
                }
            }
            if delete_photo {
                self.push_undo_snapshot();
                if let Some(clip) = self.active_clip_mut() {
                    if p_idx < clip.photo_overlays.len() {
                        clip.photo_overlays.remove(p_idx);
                    }
                }
                self.selected_photo_idx = None;
                self.timeline_selection = TimelineSelection::None;
                changed = true;
            }
            if changed {
                self.mark_dirty();
            }
        } else {
            egui::Frame::new()
                .fill(pal.control)
                .stroke(Stroke::new(1.0_f32, pal.control_border))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(
                            "Pilih blok Foto di timeline atau impor foto (PNG, JPG, WEBP) untuk mengatur ukuran, posisi & durasinya.",
                        )
                        .size(11.0)
                        .color(pal.muted),
                    );
                    ui.add_space(6.0);
                    if ui.add(secondary_button("+ Impor Foto Overlay", pal)).clicked() {
                        action = EditorAction::ImportPhoto;
                    }
                });
        }

        action
    }

    fn render_multitrack_timeline(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        timeline_h: f32,
        ffmpeg_path: Option<&PathBuf>,
        pending_still_seek: &mut Option<(PathBuf, f64, bool, Option<String>, Option<PathBuf>)>,
    ) {
        let Some(clip) = self.active_clip().cloned() else {
            return;
        };
        let cuts = normalized_video_cuts(&clip);
        let eff_dur = effective_timeline_duration(&clip);
        let src_dur = clip.duration_sec.max(eff_dur).max(0.5);

        let mut trigger_split = false;
        let mut trigger_delete = false;

        egui::Frame::new()
            .fill(pal.card)
            .stroke(Stroke::new(1.0_f32, pal.card_border))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_min_height((timeline_h - 16.0).max(188.0));

                // Timeline Toolbar Row (CapCut style with symbol buttons)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let can_undo = !self.undo_stack.is_empty();
                    let can_redo = !self.redo_stack.is_empty();

                    ui.add_enabled_ui(can_undo, |ui| {
                        if vector_icon_button(
                            ui,
                            MediaIcon::Undo,
                            Vec2::new(26.0, 24.0),
                            false,
                            false,
                            pal,
                        )
                        .on_hover_text("Urungkan (Ctrl+Z)")
                        .clicked()
                        {
                            self.undo();
                        }
                    });
                    ui.add_enabled_ui(can_redo, |ui| {
                        if vector_icon_button(
                            ui,
                            MediaIcon::Redo,
                            Vec2::new(26.0, 24.0),
                            false,
                            false,
                            pal,
                        )
                        .on_hover_text("Ulangi (Ctrl+Y)")
                        .clicked()
                        {
                            self.redo();
                        }
                    });

                    ui.add_space(4.0);
                    if vector_icon_button(
                        ui,
                        MediaIcon::SplitCut,
                        Vec2::new(28.0, 24.0),
                        false,
                        false,
                        pal,
                    )
                    .on_hover_text("Potong / Split Klip di Playhead (Ctrl+B / S)")
                    .clicked()
                    {
                        trigger_split = true;
                    }

                    let can_del = match self.timeline_selection {
                        TimelineSelection::VideoCut(_) => cuts.len() > 1,
                        TimelineSelection::Photo(_) | TimelineSelection::Caption(_) => true,
                        TimelineSelection::None => false,
                    };
                    ui.add_enabled_ui(can_del, |ui| {
                        if vector_icon_button(
                            ui,
                            MediaIcon::Trash,
                            Vec2::new(26.0, 24.0),
                            false,
                            false,
                            pal,
                        )
                        .on_hover_text("Hapus segmen/foto/caption terpilih (Del)")
                        .clicked()
                        {
                            trigger_delete = true;
                        }
                    });

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        if vector_icon_button(
                            ui,
                            MediaIcon::ZoomIn,
                            Vec2::new(24.0, 22.0),
                            false,
                            false,
                            pal,
                        )
                        .on_hover_text("Perbesar skala timeline")
                        .clicked()
                        {
                            self.timeline_zoom = (self.timeline_zoom + 0.5).clamp(1.0, 6.0);
                        }
                        ui.add(
                            egui::Slider::new(&mut self.timeline_zoom, 1.0..=6.0)
                                .suffix("x")
                                .step_by(0.25),
                        );
                        if vector_icon_button(
                            ui,
                            MediaIcon::ZoomOut,
                            Vec2::new(24.0, 22.0),
                            false,
                            false,
                            pal,
                        )
                        .on_hover_text("Perkecil skala timeline")
                        .clicked()
                        {
                            self.timeline_zoom = (self.timeline_zoom - 0.5).clamp(1.0, 6.0);
                        }

                        let rem_w = ui.available_width().max(80.0);
                        ui.allocate_ui_with_layout(
                            Vec2::new(rem_w, 22.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                let status_txt = match self.timeline_selection {
                                    TimelineSelection::VideoCut(i) => format!(
                                        "Segmen Video #{} dipilih · {} total",
                                        i + 1,
                                        format_timestamp(eff_dur)
                                    ),
                                    TimelineSelection::Photo(i) => {
                                        format!("Foto Overlay #{} dipilih", i + 1)
                                    }
                                    TimelineSelection::Caption(i) => {
                                        format!("Caption #{} dipilih", i + 1)
                                    }
                                    TimelineSelection::None => {
                                        format!("{} segmen video · {}", cuts.len(), format_timestamp(eff_dur))
                                    }
                                };
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(status_txt).size(11.0).color(pal.muted),
                                    )
                                    .truncate(),
                                );
                            },
                        );
                    });
                });

                ui.add_space(6.0);

                // 4-Track Multi-Track Area: Ruler + Foto + Caption + Video + Audio
                let label_col_w = 58.0_f32;
                let track_view_w = (ui.available_width() - label_col_w - 8.0).max(240.0);
                let track_content_w = track_view_w * self.timeline_zoom;

                let mut clicked_seek: Option<f64> = None;
                let mut clicked_photo: Option<usize> = None;
                let mut clicked_seg: Option<usize> = None;
                let mut clicked_cut: Option<usize> = None;

                let ruler_h = 18.0_f32;
                let photo_h = 26.0_f32;
                let caption_h = 28.0_f32;
                let video_h = 46.0_f32;
                let audio_h = 30.0_f32;
                let gap = 3.0_f32;

                ui.horizontal_top(|ui| {
                    ui.vertical(|ui| {
                        ui.set_width(label_col_w);
                        ui.spacing_mut().item_spacing.y = gap;
                        ui.add_space(ruler_h + gap - 1.0);
                        for (lbl, h) in [
                            ("Foto", photo_h),
                            ("Caption", caption_h),
                            ("Video", video_h),
                            ("Audio", audio_h),
                        ] {
                            ui.allocate_ui_with_layout(
                                Vec2::new(label_col_w, h),
                                Layout::left_to_right(Align::Center),
                                |ui| {
                                    ui.label(
                                        RichText::new(lbl).size(11.0).strong().color(pal.muted),
                                    );
                                },
                            );
                        }
                    });

                    ScrollArea::horizontal()
                        .id_salt("editor_timeline_hscroll")
                        .max_width(track_view_w + 4.0)
                        .show(ui, |ui| {
                            let total_h =
                                ruler_h + gap + photo_h + gap + caption_h + gap + video_h + gap + audio_h;
                            let (full_rect, resp) = ui.allocate_exact_size(
                                Vec2::new(track_content_w, total_h),
                                Sense::click_and_drag(),
                            );
                            let painter = ui.painter_at(full_rect);

                            let y0 = full_rect.top();
                            let ruler_rect = Rect::from_min_max(
                                Pos2::new(full_rect.left(), y0),
                                Pos2::new(full_rect.right(), y0 + ruler_h),
                            );
                            let y1 = ruler_rect.bottom() + gap;
                            let photo_rect = Rect::from_min_max(
                                Pos2::new(full_rect.left(), y1),
                                Pos2::new(full_rect.right(), y1 + photo_h),
                            );
                            let y2 = photo_rect.bottom() + gap;
                            let caption_rect = Rect::from_min_max(
                                Pos2::new(full_rect.left(), y2),
                                Pos2::new(full_rect.right(), y2 + caption_h),
                            );
                            let y3 = caption_rect.bottom() + gap;
                            let video_rect = Rect::from_min_max(
                                Pos2::new(full_rect.left(), y3),
                                Pos2::new(full_rect.right(), y3 + video_h),
                            );
                            let y4 = video_rect.bottom() + gap;
                            let audio_rect = Rect::from_min_max(
                                Pos2::new(full_rect.left(), y4),
                                Pos2::new(full_rect.right(), y4 + audio_h),
                            );

                            // Ruler ticks
                            let tick_count = (8.0 * self.timeline_zoom).round() as usize;
                            for t_idx in 0..=tick_count {
                                let frac = t_idx as f32 / tick_count.max(1) as f32;
                                let x = ruler_rect.left() + frac * track_content_w;
                                painter.line_segment(
                                    [
                                        Pos2::new(x, ruler_rect.bottom() - 4.0),
                                        Pos2::new(x, ruler_rect.bottom()),
                                    ],
                                    Stroke::new(1.0_f32, pal.micro),
                                );
                                if t_idx < tick_count {
                                    let sec = (frac as f64) * eff_dur;
                                    painter.text(
                                        Pos2::new(x + 3.0, ruler_rect.top() + 1.0),
                                        Align2::LEFT_TOP,
                                        format_timestamp(sec),
                                        FontId::monospace(9.0),
                                        pal.micro,
                                    );
                                }
                            }

                            // Track 1: Foto Overlays
                            painter.rect(
                                photo_rect,
                                CornerRadius::same(5),
                                pal.input_bg,
                                Stroke::new(1.0_f32, pal.control_border),
                                egui::StrokeKind::Inside,
                            );
                            for (idx, p) in clip.photo_overlays.iter().enumerate() {
                                let x0 = photo_rect.left()
                                    + ((p.start_sec / eff_dur).clamp(0.0, 1.0) as f32)
                                        * track_content_w;
                                let x1 = (photo_rect.left()
                                    + ((p.end_sec / eff_dur).clamp(0.0, 1.0) as f32)
                                        * track_content_w)
                                    .max(x0 + 22.0);
                                let blk = Rect::from_min_max(
                                    Pos2::new(x0, photo_rect.top() + 3.0),
                                    Pos2::new(x1.min(photo_rect.right()), photo_rect.bottom() - 3.0),
                                );
                                let selected = matches!(
                                    self.timeline_selection,
                                    TimelineSelection::Photo(si) if si == idx
                                );
                                painter.rect(
                                    blk,
                                    CornerRadius::same(4),
                                    Color32::from_rgba_unmultiplied(
                                        245,
                                        158,
                                        11,
                                        if selected { 80 } else { 42 },
                                    ),
                                    Stroke::new(
                                        1.0_f32,
                                        if selected { pal.accent } else { STATUS_AMBER },
                                    ),
                                    egui::StrokeKind::Inside,
                                );
                                if blk.width() > 30.0 {
                                    let short: String = p.label.chars().take(16).collect();
                                    painter.with_clip_rect(blk).text(
                                        Pos2::new(blk.left() + 5.0, blk.center().y),
                                        Align2::LEFT_CENTER,
                                        short,
                                        FontId::proportional(9.5),
                                        pal.text,
                                    );
                                }
                                if resp.clicked() {
                                    if let Some(ptr) = resp.interact_pointer_pos() {
                                        if blk.contains(ptr) {
                                            clicked_photo = Some(idx);
                                            clicked_seek = Some(p.start_sec);
                                        }
                                    }
                                }
                            }

                            // Track 2: Caption Segments
                            painter.rect(
                                caption_rect,
                                CornerRadius::same(5),
                                pal.input_bg,
                                Stroke::new(1.0_f32, pal.control_border),
                                egui::StrokeKind::Inside,
                            );
                            for (idx, seg) in clip.segments.iter().enumerate() {
                                let x0 = caption_rect.left()
                                    + ((seg.start / eff_dur).clamp(0.0, 1.0) as f32)
                                        * track_content_w;
                                let x1 = (caption_rect.left()
                                    + ((seg.end / eff_dur).clamp(0.0, 1.0) as f32)
                                        * track_content_w)
                                    .max(x0 + 18.0);
                                let blk = Rect::from_min_max(
                                    Pos2::new(x0, caption_rect.top() + 3.0),
                                    Pos2::new(
                                        x1.min(caption_rect.right()),
                                        caption_rect.bottom() - 3.0,
                                    ),
                                );
                                let selected = matches!(
                                    self.timeline_selection,
                                    TimelineSelection::Caption(si) if si == idx
                                );
                                painter.rect(
                                    blk,
                                    CornerRadius::same(4),
                                    if selected {
                                        Color32::from_rgba_unmultiplied(
                                            pal.accent.r(),
                                            pal.accent.g(),
                                            pal.accent.b(),
                                            65,
                                        )
                                    } else {
                                        Color32::from_rgba_unmultiplied(56, 189, 248, 38)
                                    },
                                    Stroke::new(
                                        1.0_f32,
                                        if selected { pal.accent } else { STATUS_CYAN },
                                    ),
                                    egui::StrokeKind::Inside,
                                );
                                if blk.width() > 26.0 {
                                    let preview_txt: String = seg.text.chars().take(16).collect();
                                    painter.with_clip_rect(blk).text(
                                        Pos2::new(blk.left() + 5.0, blk.center().y),
                                        Align2::LEFT_CENTER,
                                        preview_txt,
                                        FontId::proportional(10.0),
                                        pal.text,
                                    );
                                }
                                if resp.clicked() {
                                    if let Some(ptr) = resp.interact_pointer_pos() {
                                        if blk.contains(ptr) {
                                            clicked_seg = Some(idx);
                                            clicked_seek = Some(seg.start);
                                        }
                                    }
                                }
                            }

                            // Track 3: Cuttable Video Segments + Filmstrip
                            painter.rect(
                                video_rect,
                                CornerRadius::same(5),
                                pal.input_bg,
                                Stroke::new(1.0_f32, pal.control_border),
                                egui::StrokeKind::Inside,
                            );
                            let mut tl_cursor = 0.0_f64;
                            for (cut_idx, cut) in cuts.iter().enumerate() {
                                let cut_len = (cut.src_end - cut.src_start).max(0.05);
                                let x0 = video_rect.left()
                                    + ((tl_cursor / eff_dur).clamp(0.0, 1.0) as f32)
                                        * track_content_w
                                    + if cut_idx > 0 { 1.5 } else { 0.0 };
                                let x1 = (video_rect.left()
                                    + (((tl_cursor + cut_len) / eff_dur).clamp(0.0, 1.0) as f32)
                                        * track_content_w)
                                    - if cut_idx + 1 < cuts.len() { 1.5 } else { 0.0 };
                                let seg_rect = Rect::from_min_max(
                                    Pos2::new(x0, video_rect.top() + 2.0),
                                    Pos2::new(
                                        x1.max(x0 + 8.0).min(video_rect.right()),
                                        video_rect.bottom() - 2.0,
                                    ),
                                );

                                if !self.filmstrip_textures.is_empty() {
                                    let n_tiles = ((seg_rect.width() / 40.0).ceil() as usize).max(1);
                                    let tw = seg_rect.width() / n_tiles as f32;
                                    let tex_cnt = self.filmstrip_textures.len();
                                    for ti in 0..n_tiles {
                                        let seg_frac = (ti as f32 + 0.5) / n_tiles as f32;
                                        let sample_src =
                                            cut.src_start + (seg_frac as f64) * cut_len;
                                        let src_frac = (sample_src / src_dur).clamp(0.0, 0.999);
                                        let tex_idx = ((src_frac * tex_cnt as f64).floor()
                                            as usize)
                                            .min(tex_cnt - 1);
                                        let tr = Rect::from_min_max(
                                            Pos2::new(
                                                seg_rect.left() + ti as f32 * tw,
                                                seg_rect.top(),
                                            ),
                                            Pos2::new(
                                                seg_rect.left() + (ti + 1) as f32 * tw,
                                                seg_rect.bottom(),
                                            ),
                                        );
                                        painter.image(
                                            self.filmstrip_textures[tex_idx].id(),
                                            tr,
                                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                            Color32::WHITE,
                                        );
                                    }
                                }

                                let selected = matches!(
                                    self.timeline_selection,
                                    TimelineSelection::VideoCut(ci) if ci == cut_idx
                                );
                                painter.rect_stroke(
                                    seg_rect,
                                    CornerRadius::same(4),
                                    Stroke::new(
                                        if selected { 1.8_f32 } else { 1.0_f32 },
                                        if selected { pal.accent } else { pal.control_border },
                                    ),
                                    egui::StrokeKind::Inside,
                                );
                                if seg_rect.width() > 38.0 {
                                    let badge_pos =
                                        Pos2::new(seg_rect.left() + 5.0, seg_rect.top() + 9.0);
                                    painter.with_clip_rect(seg_rect).text(
                                        badge_pos,
                                        Align2::LEFT_CENTER,
                                        format!("#{} ({:.1}s)", cut_idx + 1, cut_len),
                                        FontId::monospace(9.5),
                                        Color32::WHITE,
                                    );
                                }

                                if resp.clicked() {
                                    if let Some(ptr) = resp.interact_pointer_pos() {
                                        if seg_rect.contains(ptr) {
                                            clicked_cut = Some(cut_idx);
                                        }
                                    }
                                }
                                tl_cursor += cut_len;
                            }

                            // Track 4: Audio Waveform synced to cut segments
                            painter.rect(
                                audio_rect,
                                CornerRadius::same(5),
                                pal.input_bg,
                                Stroke::new(1.0_f32, pal.control_border),
                                egui::StrokeKind::Inside,
                            );
                            if self.waveform_bins.is_empty() {
                                painter.text(
                                    audio_rect.center(),
                                    Align2::CENTER_CENTER,
                                    if self.loading_waveform {
                                        "Mengekstrak waveform audio..."
                                    } else {
                                        "Track Audio"
                                    },
                                    FontId::proportional(10.5),
                                    pal.micro,
                                );
                            } else {
                                let bin_cnt = self.waveform_bins.len();
                                let mid_y = audio_rect.center().y;
                                let max_amp = (audio_rect.height() * 0.42).max(3.0);
                                let total_bars =
                                    ((track_content_w / 3.5).floor() as usize).clamp(40, 420);
                                let bar_step = track_content_w / total_bars as f32;
                                for bi in 0..total_bars {
                                    let tl_frac = (bi as f64 + 0.5) / total_bars as f64;
                                    let tl_t = tl_frac * eff_dur;
                                    if let Some((_, src_t, _, _)) =
                                        timeline_to_source_time(&cuts, tl_t)
                                    {
                                        let s_frac = (src_t / src_dur).clamp(0.0, 0.999);
                                        let bin_idx = ((s_frac * bin_cnt as f64).floor() as usize)
                                            .min(bin_cnt - 1);
                                        let amp = self.waveform_bins[bin_idx];
                                        let x = audio_rect.left() + (bi as f32 + 0.5) * bar_step;
                                        let h = (amp * max_amp).max(1.5);
                                        painter.line_segment(
                                            [Pos2::new(x, mid_y - h), Pos2::new(x, mid_y + h)],
                                            Stroke::new(
                                                (bar_step * 0.65).clamp(1.0, 2.5),
                                                STATUS_GREEN,
                                            ),
                                        );
                                    }
                                }
                            }

                            // Scrubbing click/drag anywhere across tracks/ruler
                            if clicked_seek.is_none() && (resp.clicked() || resp.dragged()) {
                                if let Some(ptr) = resp.interact_pointer_pos() {
                                    let frac = ((ptr.x - full_rect.left()) / track_content_w.max(1.0))
                                        .clamp(0.0, 1.0) as f64;
                                    clicked_seek = Some(frac * eff_dur);
                                }
                            }

                            // Continuous CapCut Playhead across ruler and all 4 tracks
                            let ph_x = full_rect.left()
                                + ((self.playhead_sec / eff_dur).clamp(0.0, 1.0) as f32)
                                    * track_content_w;
                            painter.line_segment(
                                [
                                    Pos2::new(ph_x, ruler_rect.top()),
                                    Pos2::new(ph_x, audio_rect.bottom()),
                                ],
                                Stroke::new(2.0_f32, pal.accent),
                            );
                            painter.circle_filled(
                                Pos2::new(ph_x, ruler_rect.bottom() - 2.0),
                                4.5,
                                pal.accent,
                            );
                        });
                });

                if let Some(p_idx) = clicked_photo {
                    self.selected_photo_idx = Some(p_idx);
                    self.timeline_selection = TimelineSelection::Photo(p_idx);
                    self.inspector_tab = EditorInspectorTab::ClipAndPhoto;
                } else if let Some(seg_idx) = clicked_seg {
                    self.selected_seg_idx = Some(seg_idx);
                    self.timeline_selection = TimelineSelection::Caption(seg_idx);
                    self.inspector_tab = EditorInspectorTab::Text;
                } else if let Some(cut_idx) = clicked_cut {
                    self.selected_cut_idx = Some(cut_idx);
                    self.timeline_selection = TimelineSelection::VideoCut(cut_idx);
                }

                if let Some(t) = clicked_seek {
                    if let Some(req) = self.seek_to(ffmpeg_path, t, ctx) {
                        *pending_still_seek = Some(req);
                    }
                }
            });

        if trigger_split {
            self.perform_split_at_playhead();
        }
        if trigger_delete {
            self.perform_delete_selected(ffmpeg_path, ctx, pending_still_seek);
        }
    }
}

fn drag_resp_id(clip_id: &str) -> egui::Id {
    egui::Id::new(("editor_subtitle_drag", clip_id))
}
