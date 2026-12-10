use crate::ai_viral::{
    discover_provider_models, run_ai_viral_finder, test_ai_connection, AiConnectionTestResult,
    AiViralClip, AiViralResult,
};
use crate::captions::{
    sanitize_and_normalize_timed_words, srt_to_timed_words, transcribe_clip_with_whisper_cuts,
    TimedWord,
};
use crate::config::{
    AiProvider, AppConfig, AspectRatioMode, BrowserCookieSource, QualityPreset, SubtitleDisplayMode,
    SubtitleLang, SubtitleMode, SubtitleStylePreset, VideoEncoderPreference, ViralStylePreset,
    WebcamCorner, WhisperModelPreset,
};
use crate::editor::{
    build_static_editor_ratio_vf, extract_audio_waveform, extract_single_frame_rgba,
    extract_video_filmstrip, probe_video_dimensions, render_edited_clip,
};
use crate::gaming::{
    analyze_gaming_webcam, detect_webcam_uv_in_rgba, detect_webcam_uv_in_storyboard_sheet,
    format_gaming_sendcmd_script, GAMING_AUTO_WEBCAM_VF, GAMING_CAM_CMD_FILENAME,
};
use crate::local_ai::{
    check_ollama_status, curated_models_for_hardware, delete_ollama_model, detect_hardware_profile,
    install_ollama_and_pull_model, lookup_model_size_gb, shutdown_managed_ollama,
    HardwareProfile, LocalAiSetupProgress, OllamaStatus,
};
use crate::local_video::{probe_local_video, FfmpegRunError};
use crate::podcast::{
    analyze_podcast_speakers, classify_rgba_region_layout, format_sendcmd_script, CAM_CMD_FILENAME,
    PODCAST_AUTO_SPEAKER_VF, ShotLayout,
};
use crate::preview_player::{
    PlaybackState, PreviewMediaSource, PreviewPlayer, PORTRAIT_PREVIEW_H, PORTRAIT_PREVIEW_W,
    PREVIEW_H, PREVIEW_W,
};
use crate::projects::{
    delete_project, effective_timeline_duration, generate_clip_id, generate_project_id,
    has_custom_video_cuts, list_projects, normalized_video_cuts, now_unix_secs, project_media_dir,
    save_project_atomic, segments_from_timed_words, timeline_to_source_time, ClipProject,
    EditableClip, ProjectStatus, SavedClipPart,
};
use crate::storage::{
    clean_download_cache, clean_editor_media_cache, format_bytes_human, scan_storage_usage,
    StorageBreakdown,
};
use crate::time_utils::{
    estimate_multi_ratio_render_secs, estimate_render_duration_secs, format_duration_range_id,
    format_timestamp, parse_timestamp,
};
use crate::tools::{
    compute_adaptive_parallel_render_limit, delete_file, detect_available_ram_mb,
    detect_gpu_encoders, detect_windows_shortcuts, install_deno, install_ffmpeg,
    install_or_update_ytdlp, install_whisper_ai, open_file_default, open_folder_in_explorer,
    play_completion_sound, resolve_video_encoder, reveal_file_in_explorer,
    run_windows_shortcut_action, GpuEncoder, ToolInstallProgress, ToolStatus, ToolsState,
    WindowsShortcutAction, WindowsShortcutStatus,
};
use crate::ui::assets::{icon_image, UiAssets};
use crate::ui::editor_view::{
    EditorAction, EditorInspectorTab, EditorViewState, TimelineSelection,
};
use crate::ui::timeline::{range_timeline, ScrubHandle};
use crate::ui::{
    apply_theme, brand_logo, card_frame, lime_button, lime_icon_button, nav_rail_item, pill_frame,
    secondary_button, secondary_icon_button, step_circle, toggle_switch, vector_icon_button,
    MediaIcon, Palette, STATUS_AMBER, STATUS_CYAN, STATUS_GREEN, STATUS_RED,
};
use crate::updater::{
    check_for_app_update, download_update_binary, launch_update_installer_and_prepare_exit,
    UpdateInfo, APP_VERSION,
};
use crate::ytdlp::{
    expand_playlist_or_urls, extract_viral_moments, extract_viral_recommendations,
    fetch_storyboard_sheet_rgba, fetch_thumbnail_rgba, fetch_video_info, generate_auto_split_parts,
    run_download_job, ClipPart, DownloadEvent, DownloadMode, DownloadRequest, PlaylistEntry,
    SubtitleTrack, VideoInfo, VideoSource, ViralRecommendation,
};
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Layout, Margin, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, TextureHandle, Vec2,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tokio::runtime::Runtime;
use tokio::sync::{mpsc, oneshot};

const MAX_STORYBOARD_SHEETS: usize = 8;
const REPAINT_THROTTLE: Duration = Duration::from_millis(60);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Home,
    Queue,
    Results,
    Projects,
    Editor,
    Logs,
    Faq,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ProjectFilter {
    #[default]
    All,
    Draft,
    Rendered,
}

impl ProjectFilter {
    const ALL: [ProjectFilter; 3] = [
        ProjectFilter::All,
        ProjectFilter::Draft,
        ProjectFilter::Rendered,
    ];

    fn label(self) -> &'static str {
        match self {
            ProjectFilter::All => "Semua",
            ProjectFilter::Draft => "Draft",
            ProjectFilter::Rendered => "Selesai Dirender",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum FaqCategory {
    #[default]
    All,
    Specs,
    AiModels,
    RenderCaption,
    Troubleshooting,
}

impl FaqCategory {
    const ALL: [FaqCategory; 5] = [
        FaqCategory::All,
        FaqCategory::Specs,
        FaqCategory::AiModels,
        FaqCategory::RenderCaption,
        FaqCategory::Troubleshooting,
    ];

    fn label(self) -> &'static str {
        match self {
            FaqCategory::All => "Semua Panduan",
            FaqCategory::Specs => "Spesifikasi PC",
            FaqCategory::AiModels => "Rekomendasi AI",
            FaqCategory::RenderCaption => "Render & Caption",
            FaqCategory::Troubleshooting => "Kendala Umum",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum SettingsTab {
    #[default]
    Tools,
    AiViral,
    RenderCaption,
    Storage,
    General,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiMode {
    Clips,
    FullVideo,
}

impl UiMode {
    fn label(self) -> &'static str {
        match self {
            UiMode::Clips => "Potong Part",
            UiMode::FullVideo => "Full Video",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum DownloadStatus {
    Idle,
    Downloading {
        part_idx: usize,
        total_parts: usize,
        label: String,
        percent: Option<f32>,
        speed: Option<String>,
        eta: Option<String>,
        eta_secs: Option<f64>,
        eta_updated_at: Instant,
        started_at: Instant,
        part_started_at: Instant,
        part_durations: Vec<f64>,
        active_encoder: GpuEncoder,
        reencoding: bool,
        fallback_notice: Option<String>,
    },
    Finished {
        saved_count: usize,
        output_dir: PathBuf,
    },
    Cancelled,
    Error(String),
}

#[derive(Debug, Clone)]
struct ResultFileEntry {
    path: PathBuf,
    name: String,
    size_bytes: u64,
    ext: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum QueueJobStatus {
    Pending,
    Fetching,
    Running,
    Done,
    Failed(String),
}

#[derive(Debug, Clone)]
struct QueueJob {
    id: u64,
    source: VideoSource,
    url: String,
    title: String,
    total_duration: f64,
    mode: DownloadMode,
    quality: QualityPreset,
    precise_cut: bool,
    aspect_ratios: Vec<AspectRatioMode>,
    webcam_corner: WebcamCorner,
    subtitle_mode: SubtitleMode,
    subtitle_lang: SubtitleLang,
    subtitle_tracks: Vec<SubtitleTrack>,
    status: QueueJobStatus,
}

enum BgMsg {
    GpuProbed(Vec<GpuEncoder>),
    VideoFetched(Result<VideoInfo, String>),
    LocalVideoProbed(Result<(VideoInfo, Option<(Vec<u8>, [usize; 2])>), String>),
    PlaylistExpanded(Result<Vec<PlaylistEntry>, String>),
    QueueItemFetched {
        job_id: u64,
        result: Result<VideoInfo, String>,
    },
    ThumbnailLoaded(Result<(Vec<u8>, [usize; 2]), String>),
    StoryboardSheetLoaded {
        frag_idx: usize,
        result: Result<(Vec<u8>, [usize; 2]), String>,
    },
    Download(DownloadEvent),
    DenoProgress(ToolInstallProgress),
    DenoFinished(Result<PathBuf, String>),
    YtdlpProgress(ToolInstallProgress),
    YtdlpFinished(Result<PathBuf, String>),
    FfmpegProgress(ToolInstallProgress),
    FfmpegFinished(Result<PathBuf, String>),
    WhisperProgress(ToolInstallProgress),
    WhisperFinished(Result<(PathBuf, PathBuf), String>),
    AiViralProgress(String),
    AiViralFinished(Result<AiViralResult, String>),
    AiConnectionTested(Result<AiConnectionTestResult, String>),
    AiModelsDiscovered {
        provider: AiProvider,
        result: Result<Vec<String>, String>,
    },
    LocalAiProbed {
        hardware: HardwareProfile,
        ollama: OllamaStatus,
    },
    OllamaSetupProgress(LocalAiSetupProgress),
    OllamaSetupFinished {
        model: String,
        result: Result<OllamaStatus, String>,
    },
    OllamaModelDeleted {
        model: String,
        result: Result<OllamaStatus, String>,
    },
    EditorWaveformLoaded {
        clip_id: String,
        bins: Result<Vec<f32>, String>,
    },
    EditorFilmstripLoaded {
        clip_id: String,
        frames: Result<Vec<(Vec<u8>, [usize; 2])>, String>,
    },
    EditorStillFrameLoaded(Result<(Vec<u8>, [usize; 2]), String>),
    EditorWhisperProgress {
        percent: Option<f32>,
        status: String,
    },
    EditorWhisperLog(String),
    EditorWhisperFinished {
        clip_id: String,
        result: Result<Vec<TimedWord>, String>,
    },
    EditorRatioFilterReady {
        clip_id: String,
        ratio: AspectRatioMode,
        webcam_corner: WebcamCorner,
        vf_base: Option<String>,
        sendcmd_work_dir: Option<PathBuf>,
        notice: String,
    },
    EditorExportProgress {
        percent: Option<f32>,
        status: String,
    },
    EditorExportFinished(Result<(PathBuf, Option<PathBuf>), String>),
    StorageScanned(StorageBreakdown),
    UpdateChecked(Result<Option<UpdateInfo>, String>),
    UpdateDownloadProgress {
        percent: Option<f32>,
        status: String,
    },
    UpdateDownloadReady(Result<PathBuf, String>),
    WindowsShortcutDone {
        status: WindowsShortcutStatus,
        result: Result<String, String>,
    },
}

pub struct ClipperApp {
    rt: Runtime,
    config: AppConfig,
    tools: ToolsState,
    available_gpu_encoders: Vec<GpuEncoder>,
    probing_gpu: bool,
    assets: UiAssets,

    bg_tx: mpsc::UnboundedSender<BgMsg>,
    bg_rx: mpsc::UnboundedReceiver<BgMsg>,

    active_tab: ActiveTab,
    url_input: String,
    fetching_info: bool,
    fetch_error: Option<String>,
    video: Option<Arc<VideoInfo>>,
    thumbnail_tex: Option<TextureHandle>,
    thumbnail_layout: ShotLayout,
    thumbnail_webcam_uv: (f32, f32, f32, f32),
    storyboard_sheets: HashMap<usize, TextureHandle>,
    storyboard_layouts: HashMap<usize, Vec<ShotLayout>>,
    storyboard_sheet_webcam_uv: HashMap<usize, (f32, f32, f32, f32)>,
    storyboard_loading: HashSet<usize>,
    storyboard_lru: VecDeque<usize>,
    scrub_preview: Option<(ScrubHandle, f64)>,
    preview_player: PreviewPlayer,
    preview_video_tex: Option<TextureHandle>,
    preview_video_frame_seq: u64,
    preview_muted: bool,
    preview_loop: bool,
    show_expanded_preview_modal: bool,
    viral_clip_duration_secs: f64,

    ui_mode: UiMode,
    clips: Vec<ClipPart>,
    selected_clip_idx: usize,
    start_text: String,
    end_text: String,
    label_text: String,
    time_input_error: Option<String>,
    show_chapters: bool,

    download_status: DownloadStatus,
    cancel_tx: Option<oneshot::Sender<()>>,
    queue: Vec<QueueJob>,
    next_queue_id: u64,
    queue_input: String,
    expanding_queue: bool,
    queue_error: Option<String>,
    queue_running: bool,
    active_queue_job_id: Option<u64>,
    logs: VecDeque<String>,
    results_cache: Vec<ResultFileEntry>,
    pending_delete_file: Option<PathBuf>,
    results_feedback: Option<(bool, String)>,

    show_settings: bool,
    faq_category: FaqCategory,
    show_ratio_preview_modal: bool,
    podcast_preview_focus: u8,
    installing_deno: bool,
    deno_install_status: String,
    deno_install_percent: Option<f32>,
    deno_install_error: Option<String>,
    updating_ytdlp: bool,
    ytdlp_update_status: String,
    ytdlp_update_percent: Option<f32>,
    ytdlp_update_error: Option<String>,
    installing_ffmpeg: bool,
    ffmpeg_install_status: String,
    ffmpeg_install_percent: Option<f32>,
    ffmpeg_install_error: Option<String>,
    installing_whisper: bool,
    whisper_install_status: String,
    whisper_install_percent: Option<f32>,
    whisper_install_error: Option<String>,
    settings_tab: SettingsTab,
    show_ai_api_key: bool,
    testing_ai_conn: bool,
    discovering_ai_models: bool,
    ai_conn_feedback: Option<(bool, String)>,
    discovered_ai_models: HashMap<AiProvider, Vec<String>>,
    last_resolved_ai_model: HashMap<AiProvider, String>,
    analyzing_ai_viral: bool,
    ai_viral_status: String,
    ai_viral_error: Option<String>,
    ai_viral_result: Option<AiViralResult>,
    ai_viral_cancel_tx: Option<oneshot::Sender<()>>,
    show_transcript_modal: bool,
    local_hardware: Option<HardwareProfile>,
    ollama_status: OllamaStatus,
    probing_local_ai: bool,
    selected_ollama_install_model: String,
    installing_ollama: bool,
    ollama_setup_status: String,
    ollama_setup_percent: Option<f32>,
    ollama_setup_error: Option<String>,
    ollama_setup_cancel_tx: Option<oneshot::Sender<()>>,
    deleting_ollama_model: Option<String>,
    projects: Vec<ClipProject>,
    active_project_id: Option<String>,
    project_filter: ProjectFilter,
    project_search: String,
    pending_delete_project: Option<String>,
    project_feedback: Option<(bool, String)>,
    editor: EditorViewState,
    storage_breakdown: Option<StorageBreakdown>,
    scanning_storage: bool,
    storage_feedback: Option<String>,
    checking_update: bool,
    available_update: Option<UpdateInfo>,
    downloading_update: bool,
    update_progress_pct: Option<f32>,
    update_status_text: String,
    update_error: Option<String>,
    last_update_check_done: bool,
    shortcut_status: WindowsShortcutStatus,
    shortcut_busy: bool,
    shortcut_feedback: Option<(bool, String)>,
}

impl ClipperApp {
    pub fn new(cc: &eframe::CreationContext<'_>, rt: Runtime) -> Self {
        let config = AppConfig::load();
        apply_theme(&cc.egui_ctx);
        let tools = ToolsState::detect(&config);
        let assets = UiAssets::load(&cc.egui_ctx);
        let (bg_tx, bg_rx) = mpsc::unbounded_channel();
        let projects = list_projects();

        let mut app = Self {
            rt,
            config,
            tools,
            available_gpu_encoders: Vec::new(),
            probing_gpu: false,
            assets,
            bg_tx,
            bg_rx,
            active_tab: ActiveTab::Home,
            url_input: String::new(),
            fetching_info: false,
            fetch_error: None,
            video: None,
            thumbnail_tex: None,
            thumbnail_layout: ShotLayout::SoloCenter,
            thumbnail_webcam_uv: WebcamCorner::BottomLeft.uv_rect(),
            storyboard_sheets: HashMap::new(),
            storyboard_layouts: HashMap::new(),
            storyboard_sheet_webcam_uv: HashMap::new(),
            storyboard_loading: HashSet::new(),
            storyboard_lru: VecDeque::new(),
            scrub_preview: None,
            preview_player: PreviewPlayer::new(),
            preview_video_tex: None,
            preview_video_frame_seq: 0,
            preview_muted: false,
            preview_loop: false,
            show_expanded_preview_modal: false,
            viral_clip_duration_secs: 60.0,
            ui_mode: UiMode::Clips,
            clips: Vec::new(),
            selected_clip_idx: 0,
            start_text: "00:00".to_string(),
            end_text: "00:30".to_string(),
            label_text: "Part 1".to_string(),
            time_input_error: None,
            show_chapters: false,
            download_status: DownloadStatus::Idle,
            cancel_tx: None,
            queue: Vec::new(),
            next_queue_id: 1,
            queue_input: String::new(),
            expanding_queue: false,
            queue_error: None,
            queue_running: false,
            active_queue_job_id: None,
            logs: VecDeque::with_capacity(400),
            results_cache: Vec::new(),
            pending_delete_file: None,
            results_feedback: None,
            show_settings: false,
            faq_category: FaqCategory::All,
            show_ratio_preview_modal: false,
            podcast_preview_focus: 0,
            installing_deno: false,
            deno_install_status: String::new(),
            deno_install_percent: None,
            deno_install_error: None,
            updating_ytdlp: false,
            ytdlp_update_status: String::new(),
            ytdlp_update_percent: None,
            ytdlp_update_error: None,
            installing_ffmpeg: false,
            ffmpeg_install_status: String::new(),
            ffmpeg_install_percent: None,
            ffmpeg_install_error: None,
            installing_whisper: false,
            whisper_install_status: String::new(),
            whisper_install_percent: None,
            whisper_install_error: None,
            settings_tab: SettingsTab::Tools,
            show_ai_api_key: false,
            testing_ai_conn: false,
            discovering_ai_models: false,
            ai_conn_feedback: None,
            discovered_ai_models: HashMap::new(),
            last_resolved_ai_model: HashMap::new(),
            analyzing_ai_viral: false,
            ai_viral_status: String::new(),
            ai_viral_error: None,
            ai_viral_result: None,
            ai_viral_cancel_tx: None,
            show_transcript_modal: false,
            local_hardware: None,
            ollama_status: OllamaStatus::default(),
            probing_local_ai: false,
            selected_ollama_install_model: String::new(),
            installing_ollama: false,
            ollama_setup_status: String::new(),
            ollama_setup_percent: None,
            ollama_setup_error: None,
            ollama_setup_cancel_tx: None,
            deleting_ollama_model: None,
            projects,
            active_project_id: None,
            project_filter: ProjectFilter::All,
            project_search: String::new(),
            pending_delete_project: None,
            project_feedback: None,
            editor: EditorViewState::new(),
            storage_breakdown: None,
            scanning_storage: false,
            storage_feedback: None,
            checking_update: false,
            available_update: None,
            downloading_update: false,
            update_progress_pct: None,
            update_status_text: String::new(),
            update_error: None,
            last_update_check_done: false,
            shortcut_status: detect_windows_shortcuts(),
            shortcut_busy: false,
            shortcut_feedback: None,
        };
        app.refresh_results_cache();
        app.start_probe_gpu_encoders(&cc.egui_ctx);
        if app.config.auto_check_updates {
            app.start_check_for_update(&cc.egui_ctx);
        }
        app
    }

    fn active_encoder(&self) -> GpuEncoder {
        resolve_video_encoder(self.config.video_encoder, &self.available_gpu_encoders)
    }

    fn start_probe_gpu_encoders(&mut self, ctx: &egui::Context) {
        let Some(ffmpeg_path) = self.tools.ffmpeg.path.clone() else {
            self.available_gpu_encoders.clear();
            self.probing_gpu = false;
            return;
        };
        if self.probing_gpu {
            return;
        }
        self.probing_gpu = true;
        let bg_tx = self.bg_tx.clone();
        let ctx_done = ctx.clone();
        self.rt.spawn(async move {
            let gpus = tokio::task::spawn_blocking(move || detect_gpu_encoders(&ffmpeg_path))
                .await
                .unwrap_or_default();
            let _ = bg_tx.send(BgMsg::GpuProbed(gpus));
            ctx_done.request_repaint();
        });
    }

    fn apply_loaded_video(
        &mut self,
        ctx: &egui::Context,
        info: VideoInfo,
        local_thumb: Option<(Vec<u8>, [usize; 2])>,
    ) {
        self.stop_preview_playback();
        self.cancel_ai_viral_analysis();
        self.ai_viral_result = None;
        self.ai_viral_error = None;
        self.ai_viral_status.clear();
        self.show_transcript_modal = false;
        self.show_expanded_preview_modal = false;
        self.fetch_error = None;
        self.download_status = DownloadStatus::Idle;
        self.active_project_id = None;
        let default_end = if info.duration > 0.0 {
            info.duration.min(30.0)
        } else {
            30.0
        };
        let mut initial_clip = ClipPart {
            label: "Part 1".to_string(),
            start_sec: 0.0,
            end_sec: default_end,
        };
        let mut auto_preview_sec: Option<f64> = None;
        if self.config.auto_position_viral && !info.heatmap.is_empty() && info.duration > 5.0 {
            let recs = extract_viral_recommendations(
                &info.heatmap,
                info.duration,
                1,
                self.viral_clip_duration_secs,
            );
            if let Some(top) = recs.first() {
                initial_clip = ClipPart {
                    label: "Momen #1 (Most Replayed)".to_string(),
                    start_sec: top.start_sec,
                    end_sec: top.end_sec,
                };
                auto_preview_sec = Some(top.start_sec);
            }
        }
        self.clips = vec![initial_clip];
        self.selected_clip_idx = 0;
        self.sync_inputs_from_selected_clip();
        self.show_chapters = !info.chapters.is_empty();
        self.thumbnail_layout = ShotLayout::SoloCenter;
        self.thumbnail_webcam_uv = WebcamCorner::BottomLeft.uv_rect();
        self.storyboard_sheets.clear();
        self.storyboard_layouts.clear();
        self.storyboard_sheet_webcam_uv.clear();
        self.storyboard_loading.clear();
        self.storyboard_lru.clear();
        self.scrub_preview = None;

        if let Some((rgba, size)) = local_thumb {
            self.thumbnail_layout =
                classify_rgba_region_layout(&rgba, size[0], size[1], 0, 0, size[0], size[1]);
            self.thumbnail_webcam_uv =
                detect_webcam_uv_in_rgba(&rgba, size[0], size[1], 0, 0, size[0], size[1]);
            let color_img = egui::ColorImage::from_rgba_unmultiplied(size, &rgba);
            self.thumbnail_tex = Some(ctx.load_texture(
                "yt_thumbnail",
                color_img,
                egui::TextureOptions::LINEAR,
            ));
        } else if let Some(thumb_url) = info.thumbnail_url.clone() {
            self.start_fetch_thumbnail(ctx, thumb_url);
        } else {
            self.thumbnail_tex = None;
        }
        let has_sb = info.storyboard.is_some();
        self.video = Some(Arc::new(info));
        if let Some(sec) = auto_preview_sec {
            self.set_scrub_preview(ctx, ScrubHandle::Start, sec);
        } else if has_sb {
            self.ensure_storyboard_fragment(ctx, 0);
        }
    }

    fn process_bg_messages(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.bg_rx.try_recv() {
            match msg {
                BgMsg::GpuProbed(gpus) => {
                    self.probing_gpu = false;
                    self.available_gpu_encoders = gpus;
                }
                BgMsg::VideoFetched(res) => {
                    self.fetching_info = false;
                    match res {
                        Ok(info) => {
                            self.apply_loaded_video(ctx, info, None);
                        }
                        Err(err) => {
                            self.fetch_error = Some(err);
                        }
                    }
                }
                BgMsg::LocalVideoProbed(res) => {
                    self.fetching_info = false;
                    match res {
                        Ok((info, thumb)) => {
                            self.url_input = info.url.clone();
                            self.apply_loaded_video(ctx, info, thumb);
                        }
                        Err(err) => {
                            self.fetch_error = Some(err);
                        }
                    }
                }
                BgMsg::PlaylistExpanded(res) => {
                    self.expanding_queue = false;
                    match res {
                        Ok(entries) => {
                            self.queue_error = None;
                            self.queue_input.clear();
                            for entry in entries {
                                let id = self.next_queue_id;
                                self.next_queue_id += 1;
                                self.queue.push(QueueJob {
                                    id,
                                    source: VideoSource::YouTube(entry.url.clone()),
                                    url: entry.url,
                                    title: entry.title,
                                    total_duration: entry.duration.unwrap_or(0.0),
                                    mode: DownloadMode::FullVideo,
                                    quality: self.config.quality,
                                    precise_cut: self.config.precise_cut,
                                    aspect_ratios: self.config.effective_ratios(),
                                    webcam_corner: self.config.webcam_corner,
                                    subtitle_mode: self.config.subtitle_mode,
                                    subtitle_lang: self.config.subtitle_lang,
                                    subtitle_tracks: Vec::new(),
                                    status: QueueJobStatus::Pending,
                                });
                            }
                        }
                        Err(err) => {
                            self.queue_error = Some(err);
                        }
                    }
                }
                BgMsg::QueueItemFetched { job_id, result } => {
                    if !self.queue_running {
                        continue;
                    }
                    match result {
                        Ok(info) => {
                            if let Some(job) = self.queue.iter_mut().find(|j| j.id == job_id) {
                                job.title = info.title;
                                job.total_duration = info.duration;
                                job.subtitle_tracks = info.subtitle_tracks;
                                job.status = QueueJobStatus::Running;
                                let snapshot = job.clone();
                                self.launch_queue_job(ctx, &snapshot);
                            } else {
                                self.advance_queue(ctx);
                            }
                        }
                        Err(err) => {
                            if let Some(job) = self.queue.iter_mut().find(|j| j.id == job_id) {
                                job.status = QueueJobStatus::Failed(err.clone());
                            }
                            self.push_log(format!("Antrean gagal mengambil info video: {err}"));
                            self.active_queue_job_id = None;
                            self.advance_queue(ctx);
                        }
                    }
                }
                BgMsg::ThumbnailLoaded(res) => {
                    if let Ok((rgba, size)) = res {
                        self.thumbnail_layout = classify_rgba_region_layout(
                            &rgba, size[0], size[1], 0, 0, size[0], size[1],
                        );
                        self.thumbnail_webcam_uv = detect_webcam_uv_in_rgba(
                            &rgba, size[0], size[1], 0, 0, size[0], size[1],
                        );
                        let color_img = egui::ColorImage::from_rgba_unmultiplied(size, &rgba);
                        self.thumbnail_tex = Some(ctx.load_texture(
                            "yt_thumbnail",
                            color_img,
                            egui::TextureOptions::LINEAR,
                        ));
                    }
                }
                BgMsg::StoryboardSheetLoaded { frag_idx, result } => {
                    self.storyboard_loading.remove(&frag_idx);
                    if let Ok((rgba, size)) = result {
                        if let Some(sb) = self.video.as_ref().and_then(|v| v.storyboard.as_ref()) {
                            let tw = sb.tile_width as usize;
                            let th = sb.tile_height as usize;
                            let cols = sb.columns.max(1) as usize;
                            let actual_rows = if th > 0 { (size[1] / th).max(1) } else { 1 };
                            let mut layouts = Vec::with_capacity(actual_rows * cols);
                            for r in 0..actual_rows {
                                for c in 0..cols {
                                    let x0 = c * tw;
                                    let y0 = r * th;
                                    if x0 + tw <= size[0] && y0 + th <= size[1] {
                                        layouts.push(classify_rgba_region_layout(
                                            &rgba, size[0], size[1], x0, y0, tw, th,
                                        ));
                                    } else {
                                        layouts.push(ShotLayout::SoloCenter);
                                    }
                                }
                            }
                            self.storyboard_layouts.insert(frag_idx, layouts);

                            let sheet_uv = detect_webcam_uv_in_storyboard_sheet(
                                &rgba,
                                size[0],
                                size[1],
                                tw,
                                th,
                                cols,
                                actual_rows,
                            );
                            self.storyboard_sheet_webcam_uv.insert(frag_idx, sheet_uv);
                            if frag_idx == 0 {
                                self.thumbnail_webcam_uv = sheet_uv;
                            }
                        }

                        let color_img = egui::ColorImage::from_rgba_unmultiplied(size, &rgba);
                        let tex = ctx.load_texture(
                            format!("yt_sb_{frag_idx}"),
                            color_img,
                            egui::TextureOptions::LINEAR,
                        );
                        self.storyboard_sheets.insert(frag_idx, tex);
                        self.touch_storyboard_lru(frag_idx);
                    }
                }
                BgMsg::Download(ev) => match ev {
                    DownloadEvent::StartedPart {
                        index,
                        total,
                        label,
                        encoder,
                    } => {
                        let now = Instant::now();
                        let (started_at, part_durations, reencoding, fallback_notice) =
                            match &self.download_status {
                                DownloadStatus::Downloading {
                                    started_at,
                                    part_durations,
                                    reencoding,
                                    fallback_notice,
                                    ..
                                } => (
                                    *started_at,
                                    part_durations.clone(),
                                    *reencoding,
                                    fallback_notice.clone(),
                                ),
                                _ => (now, Vec::new(), false, None),
                            };
                        self.download_status = DownloadStatus::Downloading {
                            part_idx: index,
                            total_parts: total,
                            label,
                            percent: Some(0.0),
                            speed: None,
                            eta: None,
                            eta_secs: None,
                            eta_updated_at: now,
                            started_at,
                            part_started_at: now,
                            part_durations,
                            active_encoder: encoder,
                            reencoding,
                            fallback_notice,
                        };
                    }
                    DownloadEvent::EncoderFallback { from, to } => {
                        if let DownloadStatus::Downloading {
                            fallback_notice,
                            active_encoder,
                            ..
                        } = &mut self.download_status
                        {
                            *active_encoder = to;
                            *fallback_notice = Some(format!(
                                "{} gagal pada perangkat ini, otomatis beralih ke {}.",
                                from.display_label(),
                                to.display_label()
                            ));
                        }
                    }
                    DownloadEvent::Progress {
                        index,
                        total,
                        label,
                        percent,
                        speed,
                        eta,
                        eta_secs,
                    } => {
                        let now = Instant::now();
                        if let DownloadStatus::Downloading {
                            part_idx,
                            total_parts,
                            label: cur_label,
                            percent: cur_pct,
                            speed: cur_speed,
                            eta: cur_eta,
                            eta_secs: cur_eta_secs,
                            eta_updated_at,
                            ..
                        } = &mut self.download_status
                        {
                            if *part_idx == index {
                                *total_parts = total;
                                *cur_label = label;
                                if let Some(p) = percent {
                                    *cur_pct = Some(p);
                                }
                                if speed.is_some() {
                                    *cur_speed = speed;
                                }
                                if eta.is_some() {
                                    *cur_eta = eta;
                                }
                                if let Some(raw) = eta_secs {
                                    let smoothed = if let Some(prev) = *cur_eta_secs {
                                        let ticked =
                                            (prev - eta_updated_at.elapsed().as_secs_f64()).max(0.0);
                                        0.35 * raw + 0.65 * ticked
                                    } else {
                                        raw
                                    };
                                    *cur_eta_secs = Some(smoothed.max(0.0));
                                    *eta_updated_at = now;
                                }
                            }
                        }
                    }
                    DownloadEvent::Log(line) => {
                        self.push_log(line);
                    }
                    DownloadEvent::PartFinished { index, output_path } => {
                        let msg = if let Some(p) = output_path {
                            format!("Selesai part {}: {}", index + 1, p.display())
                        } else {
                            format!("Selesai part {}", index + 1)
                        };
                        self.push_log(msg);
                    }
                    DownloadEvent::ClipEditableReady(clip) => {
                        self.register_rendered_clip_into_project(*clip);
                    }
                    DownloadEvent::AllFinished {
                        saved_count,
                        output_dir,
                    } => {
                        self.cancel_tx = None;
                        self.download_status = DownloadStatus::Finished {
                            saved_count,
                            output_dir,
                        };
                        self.refresh_results_cache();
                        if let Some(active_id) = self.active_queue_job_id.take() {
                            if let Some(job) = self.queue.iter_mut().find(|j| j.id == active_id) {
                                job.status = QueueJobStatus::Done;
                            }
                            if self.queue_running {
                                self.advance_queue(ctx);
                            }
                        } else if self.config.notify_sound {
                            play_completion_sound();
                        }
                    }
                    DownloadEvent::Cancelled => {
                        self.cancel_tx = None;
                        self.download_status = DownloadStatus::Cancelled;
                        self.queue_running = false;
                        if let Some(active_id) = self.active_queue_job_id.take() {
                            if let Some(job) = self.queue.iter_mut().find(|j| j.id == active_id) {
                                job.status = QueueJobStatus::Pending;
                            }
                        }
                    }
                    DownloadEvent::Error(err) => {
                        self.cancel_tx = None;
                        self.download_status = DownloadStatus::Error(err.clone());
                        if let Some(active_id) = self.active_queue_job_id.take() {
                            if let Some(job) = self.queue.iter_mut().find(|j| j.id == active_id) {
                                job.status = QueueJobStatus::Failed(err);
                            }
                            if self.queue_running {
                                self.advance_queue(ctx);
                            }
                        }
                    }
                },
                BgMsg::DenoProgress(prog) => match prog {
                    ToolInstallProgress::Status(s) => self.deno_install_status = s,
                    ToolInstallProgress::Percent(p) => self.deno_install_percent = Some(p),
                },
                BgMsg::DenoFinished(res) => {
                    self.installing_deno = false;
                    match res {
                        Ok(_path) => {
                            self.deno_install_error = None;
                            self.deno_install_status = "Deno berhasil dipasang!".to_string();
                            self.deno_install_percent = Some(100.0);
                            self.config.custom_deno = None;
                            self.config.save();
                            self.tools = ToolsState::detect(&self.config);
                        }
                        Err(err) => {
                            self.deno_install_error = Some(err);
                        }
                    }
                }
                BgMsg::YtdlpProgress(prog) => match prog {
                    ToolInstallProgress::Status(s) => self.ytdlp_update_status = s,
                    ToolInstallProgress::Percent(p) => self.ytdlp_update_percent = Some(p),
                },
                BgMsg::YtdlpFinished(res) => {
                    self.updating_ytdlp = false;
                    match res {
                        Ok(_path) => {
                            self.ytdlp_update_error = None;
                            self.ytdlp_update_status = "yt-dlp berhasil diperbarui!".to_string();
                            self.ytdlp_update_percent = Some(100.0);
                            self.config.custom_ytdlp = None;
                            self.config.save();
                            self.tools = ToolsState::detect(&self.config);
                        }
                        Err(err) => {
                            self.ytdlp_update_error = Some(err);
                        }
                    }
                }
                BgMsg::FfmpegProgress(prog) => match prog {
                    ToolInstallProgress::Status(s) => self.ffmpeg_install_status = s,
                    ToolInstallProgress::Percent(p) => self.ffmpeg_install_percent = Some(p),
                },
                BgMsg::FfmpegFinished(res) => {
                    self.installing_ffmpeg = false;
                    match res {
                        Ok(_path) => {
                            self.ffmpeg_install_error = None;
                            self.ffmpeg_install_status = "FFmpeg berhasil dipasang!".to_string();
                            self.ffmpeg_install_percent = Some(100.0);
                            self.config.custom_ffmpeg = None;
                            self.config.save();
                            self.tools = ToolsState::detect(&self.config);
                            self.start_probe_gpu_encoders(ctx);
                        }
                        Err(err) => {
                            self.ffmpeg_install_error = Some(err);
                        }
                    }
                }
                BgMsg::WhisperProgress(prog) => match prog {
                    ToolInstallProgress::Status(s) => self.whisper_install_status = s,
                    ToolInstallProgress::Percent(p) => self.whisper_install_percent = Some(p),
                },
                BgMsg::WhisperFinished(res) => {
                    self.installing_whisper = false;
                    match res {
                        Ok((_exe, _model)) => {
                            self.whisper_install_error = None;
                            self.whisper_install_status =
                                "AI Auto Caption (Whisper) siap digunakan!".to_string();
                            self.whisper_install_percent = Some(100.0);
                            self.config.custom_whisper = None;
                            self.config.custom_whisper_model = None;
                            self.config.save();
                            self.tools = ToolsState::detect(&self.config);
                        }
                        Err(err) => {
                            self.whisper_install_error = Some(err);
                        }
                    }
                }
                BgMsg::AiViralProgress(status) => {
                    self.ai_viral_status = status;
                }
                BgMsg::AiViralFinished(res) => {
                    self.analyzing_ai_viral = false;
                    self.ai_viral_cancel_tx = None;
                    match res {
                        Ok(result) => {
                            self.ai_viral_error = None;
                            self.ai_viral_status.clear();
                            self.last_resolved_ai_model
                                .insert(self.config.ai.provider, result.model_name.clone());
                            self.ai_viral_result = Some(result);
                        }
                        Err(err) => {
                            self.ai_viral_status.clear();
                            if !err.contains("dibatalkan") {
                                self.ai_viral_error = Some(err);
                            }
                        }
                    }
                }
                BgMsg::AiConnectionTested(res) => {
                    self.testing_ai_conn = false;
                    match res {
                        Ok(info) => {
                            let p = self.config.ai.provider;
                            if !info.resolved_model.is_empty() {
                                self.last_resolved_ai_model
                                    .insert(p, info.resolved_model.clone());
                            }
                            if !info.discovered_models.is_empty() {
                                self.discovered_ai_models
                                    .insert(p, info.discovered_models.clone());
                            }
                            if info.auto_healed_to_auto {
                                *self.config.ai.model_mut(p) = "auto".to_string();
                                self.config.save();
                            }
                            self.ai_conn_feedback = Some((true, info.message));
                        }
                        Err(err) => {
                            self.ai_conn_feedback = Some((false, err));
                        }
                    }
                }
                BgMsg::AiModelsDiscovered { provider, result } => {
                    self.discovering_ai_models = false;
                    match result {
                        Ok(models) => {
                            if let Some(best) = models.first() {
                                self.last_resolved_ai_model.insert(provider, best.clone());
                                self.ai_conn_feedback = Some((
                                    true,
                                    format!(
                                        "Ditemukan {} model {} (rekomendasi terbaik & hemat: {best})",
                                        models.len(),
                                        provider.label()
                                    ),
                                ));
                            }
                            self.discovered_ai_models.insert(provider, models);
                        }
                        Err(err) => {
                            self.ai_conn_feedback = Some((false, err));
                        }
                    }
                }
                BgMsg::LocalAiProbed { hardware, ollama } => {
                    self.probing_local_ai = false;
                    if self.selected_ollama_install_model.trim().is_empty() {
                        self.selected_ollama_install_model =
                            hardware.primary_model_id().to_string();
                    }
                    if !ollama.installed_models.is_empty() {
                        let names: Vec<String> = ollama
                            .installed_models
                            .iter()
                            .map(|m| m.name.clone())
                            .collect();
                        if let Some(first) = names.first() {
                            self.last_resolved_ai_model
                                .entry(AiProvider::Ollama)
                                .or_insert_with(|| first.clone());
                        }
                        self.discovered_ai_models
                            .insert(AiProvider::Ollama, names);
                    }
                    self.local_hardware = Some(hardware);
                    self.ollama_status = ollama;
                }
                BgMsg::OllamaSetupProgress(prog) => {
                    self.ollama_setup_status = prog.status;
                    if prog.percent.is_some() {
                        self.ollama_setup_percent = prog.percent;
                    }
                }
                BgMsg::OllamaSetupFinished { model, result } => {
                    self.installing_ollama = false;
                    self.ollama_setup_cancel_tx = None;
                    match result {
                        Ok(status) => {
                            self.ollama_setup_error = None;
                            self.ollama_setup_percent = Some(100.0);
                            self.ollama_setup_status =
                                format!("✓ Ollama & model {model} siap digunakan!");
                            self.ollama_status = status.clone();
                            let names: Vec<String> = status
                                .installed_models
                                .iter()
                                .map(|m| m.name.clone())
                                .collect();
                            if !names.is_empty() {
                                self.discovered_ai_models
                                    .insert(AiProvider::Ollama, names);
                            }
                            *self.config.ai.model_mut(AiProvider::Ollama) = model.clone();
                            self.last_resolved_ai_model
                                .insert(AiProvider::Ollama, model.clone());
                            self.config.save();
                            self.ai_conn_feedback = Some((
                                true,
                                format!("Ollama siap dengan model {model} (100% offline)"),
                            ));
                        }
                        Err(err) => {
                            self.ollama_setup_percent = None;
                            if err.contains("dibatalkan") {
                                self.ollama_setup_status = "Proses instalasi dibatalkan.".to_string();
                                self.ollama_setup_error = None;
                            } else {
                                self.ollama_setup_error = Some(err);
                            }
                        }
                    }
                }
                BgMsg::OllamaModelDeleted { model, result } => {
                    self.deleting_ollama_model = None;
                    match result {
                        Ok(status) => {
                            self.ollama_setup_error = None;
                            self.ollama_status = status.clone();
                            let names: Vec<String> = status
                                .installed_models
                                .iter()
                                .map(|m| m.name.clone())
                                .collect();
                            self.discovered_ai_models
                                .insert(AiProvider::Ollama, names);
                            if self
                                .config
                                .ai
                                .model(AiProvider::Ollama)
                                .eq_ignore_ascii_case(&model)
                            {
                                *self.config.ai.model_mut(AiProvider::Ollama) = "auto".to_string();
                                self.config.save();
                            }
                            self.ai_conn_feedback =
                                Some((true, format!("Model lokal {model} berhasil dihapus.")));
                        }
                        Err(err) => {
                            self.ollama_setup_error = Some(err);
                        }
                    }
                }
                BgMsg::EditorWaveformLoaded { clip_id, bins } => {
                    self.editor.loading_waveform = false;
                    if self
                        .editor
                        .active_clip()
                        .is_some_and(|c| c.id == clip_id)
                    {
                        if let Ok(peaks) = bins {
                            self.editor.waveform_clip_id = Some(clip_id);
                            self.editor.waveform_bins = peaks;
                        }
                    }
                }
                BgMsg::EditorFilmstripLoaded { clip_id, frames } => {
                    self.editor.loading_filmstrip = false;
                    if self
                        .editor
                        .active_clip()
                        .is_some_and(|c| c.id == clip_id)
                    {
                        if let Ok(rgba_frames) = frames {
                            self.editor.filmstrip_clip_id = Some(clip_id.clone());
                            self.editor.filmstrip_textures = rgba_frames
                                .into_iter()
                                .enumerate()
                                .map(|(i, (bytes, size))| {
                                    let img = egui::ColorImage::from_rgba_unmultiplied(size, &bytes);
                                    ctx.load_texture(
                                        format!("ed_film_{clip_id}_{i}"),
                                        img,
                                        egui::TextureOptions::LINEAR,
                                    )
                                })
                                .collect();
                        }
                    }
                }
                BgMsg::EditorStillFrameLoaded(res) => {
                    self.editor.loading_still_frame = false;
                    if let Ok((bytes, size)) = res {
                        self.editor.frame_dims = size;
                        let img = egui::ColorImage::from_rgba_unmultiplied(size, &bytes);
                        if let Some(tex) = &mut self.editor.frame_tex {
                            tex.set(img, egui::TextureOptions::LINEAR);
                        } else {
                            self.editor.frame_tex = Some(ctx.load_texture(
                                "editor_preview_frame",
                                img,
                                egui::TextureOptions::LINEAR,
                            ));
                        }
                    }
                }
                BgMsg::EditorWhisperProgress { percent, status } => {
                    if let Some(p) = percent {
                        self.editor.whisper_progress_pct = Some(p);
                    }
                    self.editor.whisper_status = status;
                }
                BgMsg::EditorWhisperLog(line) => {
                    self.push_log(line);
                }
                BgMsg::EditorWhisperFinished { clip_id, result } => {
                    self.editor.transcribing_whisper = false;
                    match result {
                        Ok(words) => {
                            if words.is_empty() {
                                self.editor.whisper_progress_pct = None;
                                self.editor.whisper_status.clear();
                                self.editor.whisper_error = Some(
                                    "Tidak ada ucapan terdeteksi di audio klip ini. Coba ubah bahasa atau cek apakah audio aktif."
                                        .to_string(),
                                );
                            } else {
                                self.editor.whisper_error = None;
                                self.editor.whisper_progress_pct = Some(100.0);
                                let clip_matches = self
                                    .editor
                                    .active_clip()
                                    .is_some_and(|c| c.id == clip_id);
                                let mut created_count = 0_usize;
                                if clip_matches {
                                    self.editor.push_undo_snapshot();
                                    if let Some(clip) = self.editor.active_clip_mut() {
                                        let eff_dur = effective_timeline_duration(clip);
                                        let clamped: Vec<TimedWord> = words
                                            .into_iter()
                                            .filter(|w| w.start < eff_dur - 0.02)
                                            .map(|mut w| {
                                                w.start = w.start.max(0.0);
                                                w.end = w.end.min(eff_dur).max((w.start + 0.05).min(eff_dur));
                                                w
                                            })
                                            .collect();
                                        let normalized = sanitize_and_normalize_timed_words(clamped);
                                        let new_segs = segments_from_timed_words(&normalized);
                                        created_count = new_segs.len();
                                        clip.segments = new_segs;
                                    }
                                    self.editor.selected_seg_idx =
                                        (created_count > 0).then_some(0);
                                    if created_count > 0 {
                                        self.editor.timeline_selection =
                                            TimelineSelection::Caption(0);
                                        self.editor.inspector_tab = EditorInspectorTab::Text;
                                    } else {
                                        self.editor.timeline_selection = TimelineSelection::None;
                                    }
                                    self.editor.mark_dirty();
                                }
                                self.editor.whisper_status = format!(
                                    "✓ {created_count} segmen Auto Caption berhasil dibuat!"
                                );
                            }
                        }
                        Err(err) => {
                            self.editor.whisper_error = Some(err);
                            self.editor.whisper_status.clear();
                        }
                    }
                }
                BgMsg::EditorRatioFilterReady {
                    clip_id,
                    ratio,
                    webcam_corner,
                    vf_base,
                    sendcmd_work_dir,
                    notice,
                } => {
                    self.editor.analyzing_ratio = false;
                    self.editor.ratio_status.clear();
                    let playhead = self.editor.playhead_sec;
                    let refresh_target = if let Some(clip) = self.editor.active_clip_mut() {
                        if clip.id == clip_id
                            && clip.aspect_ratio == ratio
                            && clip.webcam_corner == webcam_corner
                        {
                            clip.vf_base = vf_base.clone();
                            clip.sendcmd_work_dir = sendcmd_work_dir.clone();
                            let cuts = normalized_video_cuts(clip);
                            let src_t = timeline_to_source_time(&cuts, playhead)
                                .map(|(_, s, _, _)| s)
                                .unwrap_or(playhead);
                            Some((
                                clip.base_video_path.clone(),
                                src_t,
                                ratio.is_vertical(),
                                vf_base,
                                sendcmd_work_dir,
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((path, src_t, is_vert, vf, wd)) = refresh_target {
                        self.editor.stop_playback();
                        self.editor.frame_tex = None;
                        self.editor.filmstrip_clip_id = None;
                        self.editor.filmstrip_textures.clear();
                        self.editor.photo_import_notice = Some((true, notice));
                        self.editor.mark_dirty();
                        let (pw, ph) = if is_vert {
                            (PORTRAIT_PREVIEW_W, PORTRAIT_PREVIEW_H)
                        } else {
                            (PREVIEW_W, PREVIEW_H)
                        };
                        self.start_editor_still_frame(ctx, path, src_t, pw, ph, vf, wd);
                        self.trigger_editor_media_load(ctx);
                    }
                }
                BgMsg::EditorExportProgress { percent, status } => {
                    if let Some(p) = percent {
                        self.editor.export_progress_pct = Some(p);
                    }
                    self.editor.export_status_text = status;
                }
                BgMsg::EditorExportFinished(res) => {
                    self.editor.rendering_export = false;
                    self.editor.export_cancel_tx = None;
                    match res {
                        Ok((out_path, copied_path)) => {
                            self.editor.export_error = None;
                            self.editor.export_progress_pct = Some(100.0);
                            self.editor.export_status_text = "✓ Render selesai!".to_string();
                            self.editor.last_exported_path = Some(out_path.clone());
                            self.editor.last_copied_export_path = copied_path.clone();
                            if let Some(clip) = self.editor.active_clip_mut() {
                                clip.rendered_video_path = Some(out_path.clone());
                                clip.is_rendered = true;
                                if let Some(cp) = copied_path {
                                    clip.exported_paths.push(cp);
                                }
                            }
                            if let Some(ref mut prj) = self.editor.project {
                                prj.status = ProjectStatus::Rendered;
                                prj.updated_at_unix = now_unix_secs();
                            }
                            self.editor.mark_dirty();
                            self.tick_editor_autosave(true);
                            self.refresh_results_cache();
                            if self.config.notify_sound {
                                play_completion_sound();
                            }
                        }
                        Err(err) => {
                            self.editor.export_progress_pct = None;
                            if err.contains("dibatalkan") {
                                self.editor.export_status_text = "Ekspor dibatalkan.".to_string();
                                self.editor.export_error = None;
                            } else {
                                self.editor.export_error = Some(err);
                            }
                        }
                    }
                }
                BgMsg::StorageScanned(breakdown) => {
                    self.scanning_storage = false;
                    self.storage_breakdown = Some(breakdown);
                }
                BgMsg::UpdateChecked(res) => {
                    self.checking_update = false;
                    self.last_update_check_done = true;
                    match res {
                        Ok(Some(info)) => {
                            self.update_error = None;
                            self.available_update = Some(info);
                        }
                        Ok(None) => {
                            self.update_error = None;
                            self.available_update = None;
                        }
                        Err(err) => {
                            self.update_error = Some(err);
                        }
                    }
                }
                BgMsg::UpdateDownloadProgress { percent, status } => {
                    if let Some(p) = percent {
                        self.update_progress_pct = Some(p);
                    }
                    self.update_status_text = status;
                }
                BgMsg::UpdateDownloadReady(res) => {
                    self.downloading_update = false;
                    match res {
                        Ok(staged_exe) => {
                            self.update_error = None;
                            match launch_update_installer_and_prepare_exit(&staged_exe) {
                                Ok(()) => {
                                    self.update_status_text =
                                        "Memulai ulang Clipper dengan versi terbaru...".to_string();
                                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                }
                                Err(err) => {
                                    self.update_error = Some(err);
                                }
                            }
                        }
                        Err(err) => {
                            self.update_progress_pct = None;
                            self.update_error = Some(err);
                        }
                    }
                }
                BgMsg::WindowsShortcutDone { status, result } => {
                    self.shortcut_busy = false;
                    self.shortcut_status = status;
                    self.shortcut_feedback = Some(match result {
                        Ok(msg) => (true, msg),
                        Err(err) => (false, err),
                    });
                }
            }
        }
    }

    fn reset_session(&mut self) {
        if self.is_downloading() || self.fetching_info {
            return;
        }
        self.stop_preview_playback();
        self.cancel_ai_viral_analysis();
        self.ai_viral_result = None;
        self.ai_viral_error = None;
        self.ai_viral_status.clear();
        self.show_transcript_modal = false;
        self.show_expanded_preview_modal = false;
        self.url_input.clear();
        self.fetch_error = None;
        self.video = None;
        self.thumbnail_tex = None;
        self.thumbnail_layout = ShotLayout::SoloCenter;
        self.thumbnail_webcam_uv = WebcamCorner::BottomLeft.uv_rect();
        self.storyboard_sheets.clear();
        self.storyboard_layouts.clear();
        self.storyboard_sheet_webcam_uv.clear();
        self.storyboard_loading.clear();
        self.storyboard_lru.clear();
        self.scrub_preview = None;
        self.clips.clear();
        self.selected_clip_idx = 0;
        self.active_project_id = None;
        self.time_input_error = None;
        self.download_status = DownloadStatus::Idle;
        self.active_tab = ActiveTab::Home;
    }

    fn reload_projects(&mut self) {
        self.projects = list_projects();
    }

    fn upsert_current_draft_project(&mut self, keep_rendered_status: bool) -> Option<String> {
        let video = self.video.as_ref()?;
        let pid = self
            .active_project_id
            .clone()
            .unwrap_or_else(generate_project_id);
        self.active_project_id = Some(pid.clone());

        let now = now_unix_secs();
        let parts: Vec<SavedClipPart> = self
            .clips
            .iter()
            .map(|c| SavedClipPart {
                label: c.label.clone(),
                start_sec: c.start_sec,
                end_sec: c.end_sec,
            })
            .collect();

        let existing = self.projects.iter().find(|p| p.id == pid).cloned();
        let mut prj = existing.unwrap_or_else(|| ClipProject {
            id: pid.clone(),
            title: video.title.clone(),
            status: ProjectStatus::Draft,
            created_at_unix: now,
            updated_at_unix: now,
            source_url: video.url.clone(),
            source_is_local: matches!(video.source, VideoSource::LocalFile(_)),
            source_duration_sec: video.duration,
            clip_parts: parts.clone(),
            clips: Vec::new(),
        });

        prj.title = video.title.clone();
        prj.updated_at_unix = now;
        prj.source_url = video.url.clone();
        prj.source_is_local = matches!(video.source, VideoSource::LocalFile(_));
        prj.source_duration_sec = video.duration;
        prj.clip_parts = parts;
        if !keep_rendered_status && prj.clips.is_empty() {
            prj.status = ProjectStatus::Draft;
        }

        if let Err(err) = save_project_atomic(&prj) {
            self.project_feedback = Some((false, err));
            return None;
        }

        if let Some(slot) = self.projects.iter_mut().find(|p| p.id == prj.id) {
            *slot = prj;
        } else {
            self.projects.insert(0, prj);
        }
        self.projects
            .sort_by(|a, b| b.updated_at_unix.cmp(&a.updated_at_unix));
        Some(pid)
    }

    fn register_rendered_clip_into_project(&mut self, clip: EditableClip) {
        let pid = self
            .active_project_id
            .clone()
            .unwrap_or_else(generate_project_id);
        self.active_project_id = Some(pid.clone());
        let now = now_unix_secs();

        if let Some(prj) = self.projects.iter_mut().find(|p| p.id == pid) {
            prj.status = ProjectStatus::Rendered;
            prj.updated_at_unix = now;
            if let Some(pos) = prj
                .clips
                .iter()
                .position(|c| c.label == clip.label && c.aspect_ratio == clip.aspect_ratio)
            {
                prj.clips[pos] = clip;
            } else {
                prj.clips.push(clip);
            }
            let _ = save_project_atomic(prj);
        } else {
            let title = self
                .video
                .as_ref()
                .map(|v| v.title.clone())
                .unwrap_or_else(|| clip.label.clone());
            let prj = ClipProject {
                id: pid,
                title,
                status: ProjectStatus::Rendered,
                created_at_unix: now,
                updated_at_unix: now,
                source_url: self
                    .video
                    .as_ref()
                    .map(|v| v.url.clone())
                    .unwrap_or_default(),
                source_is_local: self
                    .video
                    .as_ref()
                    .is_some_and(|v| matches!(v.source, VideoSource::LocalFile(_))),
                source_duration_sec: self.video.as_ref().map(|v| v.duration).unwrap_or(0.0),
                clip_parts: self
                    .clips
                    .iter()
                    .map(|c| SavedClipPart {
                        label: c.label.clone(),
                        start_sec: c.start_sec,
                        end_sec: c.end_sec,
                    })
                    .collect(),
                clips: vec![clip],
            };
            let _ = save_project_atomic(&prj);
            self.projects.insert(0, prj);
        }
        self.projects
            .sort_by(|a, b| b.updated_at_unix.cmp(&a.updated_at_unix));
    }

    fn open_project_in_editor(
        &mut self,
        ctx: &egui::Context,
        prj: ClipProject,
        clip_idx: usize,
    ) {
        self.stop_preview_playback();
        self.tick_editor_autosave(true);
        self.editor.load_project(prj, clip_idx);
        self.active_tab = ActiveTab::Editor;
        self.trigger_editor_media_load(ctx);
    }

    fn open_video_file_in_editor(&mut self, ctx: &egui::Context, path: PathBuf) {
        for prj in &self.projects {
            if let Some((idx, _)) = prj.clips.iter().enumerate().find(|(_, c)| {
                c.rendered_video_path.as_ref() == Some(&path) || c.base_video_path == path
            }) {
                self.open_project_in_editor(ctx, prj.clone(), idx);
                return;
            }
        }

        let ff_opt = self.tools.ffmpeg.path.clone();
        let tools_snap = self.tools.clone();
        let default_style = self.config.subtitle_style.clone();
        let path_clone = path.clone();

        let (dur, src_w, src_h) = match self.rt.block_on(probe_local_video(path.clone(), &tools_snap)) {
            Ok((info, _)) => {
                let d = info.duration.max(1.0);
                let _ = info;
                let (w, h) = ff_opt
                    .as_deref()
                    .and_then(|ff| probe_video_dimensions(ff, &path))
                    .unwrap_or((1920, 1080));
                (d, w, h)
            }
            Err(_) => (30.0, 1920, 1080),
        };
        let is_vert = src_h > src_w;

        // Load sibling .srt file automatically if present
        let sibling_srt = path_clone.with_extension("srt");
        let segments = if sibling_srt.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&sibling_srt) {
                segments_from_timed_words(&srt_to_timed_words(&raw))
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let title = path_clone
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Klip Lokal")
            .to_string();
        let now = now_unix_secs();
        let clip = EditableClip {
            id: generate_clip_id(),
            label: title.clone(),
            base_video_path: path_clone.clone(),
            rendered_video_path: Some(path_clone.clone()),
            aspect_ratio: if is_vert {
                AspectRatioMode::VerticalCrop
            } else {
                AspectRatioMode::Original
            },
            webcam_corner: self.config.webcam_corner,
            vf_base: None,
            sendcmd_work_dir: None,
            duration_sec: dur,
            width: src_w,
            height: src_h,
            source_width: src_w,
            source_height: src_h,
            segments,
            subtitle_style: default_style,
            video_cuts: Vec::new(),
            photo_overlays: Vec::new(),
            exported_paths: Vec::new(),
            is_rendered: true,
            updated_at_unix: now,
        };
        let prj = ClipProject {
            id: generate_project_id(),
            title,
            status: ProjectStatus::Rendered,
            created_at_unix: now,
            updated_at_unix: now,
            source_url: path_clone.display().to_string(),
            source_is_local: true,
            source_duration_sec: dur,
            clip_parts: Vec::new(),
            clips: vec![clip],
        };
        let _ = save_project_atomic(&prj);
        self.reload_projects();
        self.open_project_in_editor(ctx, prj, 0);
    }

    fn trigger_editor_media_load(&mut self, ctx: &egui::Context) {
        let Some(ff) = self.tools.ffmpeg.path.clone() else {
            return;
        };
        let Some(clip) = self.editor.active_clip().cloned() else {
            return;
        };
        if !clip.base_video_path.is_file() {
            return;
        }

        let clip_id = clip.id.clone();
        let is_vert = clip.aspect_ratio.is_vertical();
        let (pw, ph) = if is_vert {
            (PORTRAIT_PREVIEW_W, PORTRAIT_PREVIEW_H)
        } else {
            (PREVIEW_W, PREVIEW_H)
        };

        if self.editor.waveform_clip_id.as_deref() != Some(&clip_id) && !self.editor.loading_waveform {
            self.editor.loading_waveform = true;
            let ff_c = ff.clone();
            let path_c = clip.base_video_path.clone();
            let cid = clip_id.clone();
            let tx = self.bg_tx.clone();
            let ctx_c = ctx.clone();
            self.rt.spawn(async move {
                let bins = extract_audio_waveform(&ff_c, &path_c, 220).await;
                let _ = tx.send(BgMsg::EditorWaveformLoaded { clip_id: cid, bins });
                ctx_c.request_repaint();
            });
        }

        if self.editor.filmstrip_clip_id.as_deref() != Some(&clip_id)
            && !self.editor.loading_filmstrip
        {
            self.editor.loading_filmstrip = true;
            let ff_c = ff.clone();
            let path_c = clip.base_video_path.clone();
            let cid = clip_id.clone();
            let dur = clip.duration_sec;
            let vf = clip.vf_base.clone();
            let wd = clip.sendcmd_work_dir.clone();
            let tx = self.bg_tx.clone();
            let ctx_c = ctx.clone();
            self.rt.spawn(async move {
                let frames = extract_video_filmstrip(
                    &ff_c,
                    &path_c,
                    dur,
                    12,
                    is_vert,
                    vf.as_deref(),
                    wd.as_deref(),
                )
                .await;
                let _ = tx.send(BgMsg::EditorFilmstripLoaded { clip_id: cid, frames });
                ctx_c.request_repaint();
            });
        }

        if self.editor.frame_tex.is_none() && !self.editor.loading_still_frame {
            self.start_editor_still_frame(
                ctx,
                clip.base_video_path,
                self.editor.playhead_sec,
                pw,
                ph,
                clip.vf_base,
                clip.sendcmd_work_dir,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn start_editor_still_frame(
        &mut self,
        ctx: &egui::Context,
        video_path: PathBuf,
        time_sec: f64,
        w: usize,
        h: usize,
        vf_base: Option<String>,
        work_dir: Option<PathBuf>,
    ) {
        let Some(ff) = self.tools.ffmpeg.path.clone() else {
            return;
        };
        self.editor.loading_still_frame = true;
        let tx = self.bg_tx.clone();
        let ctx_c = ctx.clone();
        self.rt.spawn(async move {
            let res = extract_single_frame_rgba(
                &ff,
                &video_path,
                time_sec,
                w,
                h,
                vf_base.as_deref(),
                work_dir.as_deref(),
            )
            .await;
            let _ = tx.send(BgMsg::EditorStillFrameLoaded(res));
            ctx_c.request_repaint();
        });
    }

    fn tick_editor_autosave(&mut self, force: bool) {
        let Some(dirty_at) = self.editor.dirty_since else {
            return;
        };
        if !force && dirty_at.elapsed() < Duration::from_millis(1200) {
            return;
        }
        if let Some(ref prj) = self.editor.project {
            match save_project_atomic(prj) {
                Ok(_) => {
                    self.editor.dirty_since = None;
                    self.editor.last_autosaved_at = Some(Instant::now());
                    self.editor.autosave_error = None;
                    if let Some(slot) = self.projects.iter_mut().find(|p| p.id == prj.id) {
                        *slot = prj.clone();
                    } else {
                        self.projects.insert(0, prj.clone());
                    }
                    self.projects
                        .sort_by(|a, b| b.updated_at_unix.cmp(&a.updated_at_unix));
                }
                Err(err) => {
                    self.editor.autosave_error = Some(err);
                }
            }
        }
    }

    fn start_editor_whisper(
        &mut self,
        ctx: &egui::Context,
        clip_id: String,
        video_path: PathBuf,
        lang: SubtitleLang,
    ) {
        let (Some(ff), Some(w_bin), Some(w_model)) = (
            self.tools.ffmpeg.path.clone(),
            self.tools.whisper.path.clone(),
            self.tools.whisper_model.path.clone(),
        ) else {
            self.editor.whisper_error = Some("Whisper AI belum terpasang.".to_string());
            return;
        };
        self.editor.transcribing_whisper = true;
        self.editor.whisper_error = None;
        self.editor.whisper_progress_pct = Some(0.0);
        self.editor.whisper_status = "Mengekstrak audio klip...".to_string();

        let (dur, cut_ranges) = if let Some(clip) = self.editor.active_clip() {
            let cuts = if has_custom_video_cuts(clip) {
                Some(
                    normalized_video_cuts(clip)
                        .into_iter()
                        .map(|c| (c.src_start, c.src_end))
                        .collect::<Vec<(f64, f64)>>(),
                )
            } else {
                None
            };
            (Some(effective_timeline_duration(clip)), cuts)
        } else {
            (None, None)
        };

        let tx = self.bg_tx.clone();
        let ctx_c = ctx.clone();

        self.rt.spawn(async move {
            let ts_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0);
            let work_dir = std::env::temp_dir().join(format!(
                "clipper_ed_wh_{}_{}",
                std::process::id(),
                ts_ms
            ));
            let _ = std::fs::create_dir_all(&work_dir);
            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<DownloadEvent>();
            let tx_ev = tx.clone();
            let ctx_ev = ctx_c.clone();
            let fwd = tokio::spawn(async move {
                while let Some(ev) = ev_rx.recv().await {
                    match ev {
                        DownloadEvent::Progress { percent, label, .. } => {
                            let _ = tx_ev.send(BgMsg::EditorWhisperProgress {
                                percent,
                                status: label,
                            });
                            ctx_ev.request_repaint();
                        }
                        DownloadEvent::Log(line) => {
                            let _ = tx_ev.send(BgMsg::EditorWhisperLog(line));
                        }
                        _ => {}
                    }
                }
            });

            let (_c_tx, mut c_rx) = oneshot::channel();
            let res = transcribe_clip_with_whisper_cuts(
                &ff,
                &w_bin,
                &w_model,
                &video_path,
                None,
                cut_ranges.as_deref(),
                &work_dir,
                lang,
                dur,
                0,
                1,
                "Editor Caption",
                &ev_tx,
                &mut c_rx,
            )
            .await;
            drop(ev_tx);
            let _ = fwd.await;
            let _ = std::fs::remove_dir_all(&work_dir);

            let mapped = match res {
                Ok(words) => Ok(words),
                Err(FfmpegRunError::Cancelled) => Err("Transkrip dibatalkan.".to_string()),
                Err(FfmpegRunError::Failed(e)) => Err(e),
            };
            let _ = tx.send(BgMsg::EditorWhisperFinished {
                clip_id,
                result: mapped,
            });
            ctx_c.request_repaint();
        });
    }

    fn apply_editor_aspect_ratio(
        &mut self,
        ctx: &egui::Context,
        clip_id: String,
        ratio: AspectRatioMode,
        webcam_corner: WebcamCorner,
    ) {
        let Some(ff) = self.tools.ffmpeg.path.clone() else {
            self.editor.photo_import_notice = Some((false, "ffmpeg tidak ditemukan.".to_string()));
            return;
        };
        let Some(clip_snap) = self.editor.active_clip().cloned() else {
            return;
        };
        if clip_snap.id != clip_id || !clip_snap.base_video_path.is_file() {
            return;
        }

        self.editor.stop_playback();
        self.editor.push_undo_snapshot();

        let (src_w, src_h) = if clip_snap.source_width > 0 && clip_snap.source_height > 0 {
            (clip_snap.source_width, clip_snap.source_height)
        } else {
            probe_video_dimensions(&ff, &clip_snap.base_video_path)
                .unwrap_or((clip_snap.width.max(320), clip_snap.height.max(240)))
        };
        let src_is_vertical = src_h > src_w && src_h > 0;
        let is_dynamic = ratio.uses_dynamic_filter(webcam_corner);
        let static_vf = if is_dynamic {
            if ratio == AspectRatioMode::PodcastAutoSpeaker {
                AspectRatioMode::VerticalCrop.ffmpeg_vf()
            } else {
                AspectRatioMode::GamingWebcam.ffmpeg_vf_with_webcam(WebcamCorner::BottomLeft)
            }
        } else {
            build_static_editor_ratio_vf(ratio, webcam_corner, src_is_vertical)
        };

        let is_vert = ratio.is_vertical();
        let (pw, ph) = if is_vert {
            (PORTRAIT_PREVIEW_W, PORTRAIT_PREVIEW_H)
        } else {
            (PREVIEW_W, PREVIEW_H)
        };
        let mut src_t = self.editor.playhead_sec;
        if let Some(clip) = self.editor.active_clip_mut() {
            clip.aspect_ratio = ratio;
            clip.webcam_corner = webcam_corner;
            clip.source_width = src_w;
            clip.source_height = src_h;
            clip.width = if is_vert { 1080 } else { 1920 };
            clip.height = if is_vert { 1920 } else { 1080 };
            clip.vf_base = static_vf.clone();
            clip.sendcmd_work_dir = None;
            let cuts = normalized_video_cuts(clip);
            src_t = timeline_to_source_time(&cuts, self.editor.playhead_sec)
                .map(|(_, s, _, _)| s)
                .unwrap_or(self.editor.playhead_sec);
        }

        self.editor.frame_dims = [pw, ph];
        self.editor.frame_tex = None;
        self.editor.filmstrip_clip_id = None;
        self.editor.filmstrip_textures.clear();

        if !is_dynamic {
            self.editor.analyzing_ratio = false;
            self.editor.ratio_status.clear();
            self.editor.photo_import_notice =
                Some((true, format!("Rasio diubah ke {}.", ratio.label())));
            self.editor.mark_dirty();
            self.start_editor_still_frame(
                ctx,
                clip_snap.base_video_path,
                src_t,
                pw,
                ph,
                static_vf,
                None,
            );
            self.trigger_editor_media_load(ctx);
            return;
        }

        self.editor.analyzing_ratio = true;
        self.editor.ratio_status = format!("Menganalisis {}...", ratio.label());
        self.editor.mark_dirty();

        self.start_editor_still_frame(
            ctx,
            clip_snap.base_video_path.clone(),
            src_t,
            pw,
            ph,
            static_vf,
            None,
        );
        self.trigger_editor_media_load(ctx);

        let work_dir = self
            .editor
            .project
            .as_ref()
            .and_then(|p| project_media_dir(&p.id))
            .unwrap_or_else(|| std::env::temp_dir().join(format!("clipper_ed_cam_{clip_id}")));
        let base_path = clip_snap.base_video_path;
        let tx = self.bg_tx.clone();
        let ctx_c = ctx.clone();

        self.rt.spawn(async move {
            let _ = std::fs::create_dir_all(&work_dir);
            let (vf_base, sendcmd_work_dir, notice) =
                if ratio == AspectRatioMode::PodcastAutoSpeaker {
                    match analyze_podcast_speakers(&ff, &base_path, None).await {
                        Ok(cuts)
                            if std::fs::write(
                                work_dir.join(CAM_CMD_FILENAME),
                                format_sendcmd_script(&cuts),
                            )
                            .is_ok() =>
                        {
                            (
                                Some(PODCAST_AUTO_SPEAKER_VF.to_string()),
                                Some(work_dir.clone()),
                                format!(
                                    "Rasio diubah ke {} ({} perpindahan kamera).",
                                    ratio.label(),
                                    cuts.len()
                                ),
                            )
                        }
                        _ => (
                            AspectRatioMode::VerticalCrop.ffmpeg_vf(),
                            None,
                            format!("Auto-kamera fallback ke Crop Tengah ({}).", ratio.label()),
                        ),
                    }
                } else {
                    match analyze_gaming_webcam(&ff, &base_path, None).await {
                        Ok(keys)
                            if std::fs::write(
                                work_dir.join(GAMING_CAM_CMD_FILENAME),
                                format_gaming_sendcmd_script(&keys),
                            )
                            .is_ok() =>
                        {
                            (
                                Some(GAMING_AUTO_WEBCAM_VF.to_string()),
                                Some(work_dir.clone()),
                                format!(
                                    "Webcam Gaming AutoFace siap ({} keyframe).",
                                    keys.len()
                                ),
                            )
                        }
                        _ => (
                            AspectRatioMode::GamingWebcam
                                .ffmpeg_vf_with_webcam(WebcamCorner::BottomLeft),
                            None,
                            "AutoFace tidak menemukan wajah, memakai sudut Kiri Bawah."
                                .to_string(),
                        ),
                    }
                };

            let _ = tx.send(BgMsg::EditorRatioFilterReady {
                clip_id,
                ratio,
                webcam_corner,
                vf_base,
                sendcmd_work_dir,
                notice,
            });
            ctx_c.request_repaint();
        });
    }

    fn start_editor_export(
        &mut self,
        ctx: &egui::Context,
        clip: EditableClip,
        desired_stem: String,
    ) {
        let Some(ff) = self.tools.ffmpeg.path.clone() else {
            self.editor.export_error = Some("ffmpeg tidak ditemukan.".to_string());
            return;
        };
        if self.editor.rendering_export {
            return;
        }
        self.tick_editor_autosave(true);
        self.editor.stop_playback();
        self.editor.rendering_export = true;
        self.editor.export_error = None;
        self.editor.export_progress_pct = Some(0.0);
        self.editor.export_status_text = "Memulai render ekspor...".to_string();

        let (cancel_tx, mut cancel_rx) = oneshot::channel();
        self.editor.export_cancel_tx = Some(cancel_tx);

        let out_dir = self.config.download_dir.clone();
        let custom_export = if self.config.copy_to_export_dir {
            self.config.custom_export_dir.clone()
        } else {
            None
        };
        let encoder = self.active_encoder();
        let tx = self.bg_tx.clone();
        let ctx_c = ctx.clone();

        self.rt.spawn(async move {
            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<DownloadEvent>();
            let tx_ev = tx.clone();
            let ctx_ev = ctx_c.clone();
            let fwd = tokio::spawn(async move {
                while let Some(ev) = ev_rx.recv().await {
                    if let DownloadEvent::Progress {
                        percent,
                        speed,
                        eta,
                        ..
                    } = ev
                    {
                        let status = format!(
                            "Merender {}% {}{}",
                            percent.unwrap_or(0.0).round() as i32,
                            speed.unwrap_or_default(),
                            eta.map(|e| format!(" · ETA {e}")).unwrap_or_default()
                        );
                        let _ = tx_ev.send(BgMsg::EditorExportProgress { percent, status });
                        ctx_ev.request_repaint();
                    }
                }
            });

            let res = render_edited_clip(
                &ff,
                &clip,
                &out_dir,
                &desired_stem,
                custom_export.as_deref(),
                encoder,
                &ev_tx,
                &mut cancel_rx,
            )
            .await;

            drop(ev_tx);
            let _ = fwd.await;

            let mapped = match res {
                Ok(paths) => Ok(paths),
                Err(FfmpegRunError::Cancelled) => Err("Ekspor dibatalkan oleh pengguna.".to_string()),
                Err(FfmpegRunError::Failed(e)) => Err(e),
            };
            let _ = tx.send(BgMsg::EditorExportFinished(mapped));
            ctx_c.request_repaint();
        });
    }

    fn start_scan_storage(&mut self, ctx: &egui::Context) {
        if self.scanning_storage {
            return;
        }
        self.scanning_storage = true;
        let dir = self.config.download_dir.clone();
        let tx = self.bg_tx.clone();
        let ctx_c = ctx.clone();
        self.rt.spawn(async move {
            let breakdown = tokio::task::spawn_blocking(move || scan_storage_usage(&dir))
                .await
                .unwrap_or_default();
            let _ = tx.send(BgMsg::StorageScanned(breakdown));
            ctx_c.request_repaint();
        });
    }

    fn start_check_for_update(&mut self, ctx: &egui::Context) {
        if self.checking_update || self.downloading_update {
            return;
        }
        self.checking_update = true;
        self.update_error = None;
        let tx = self.bg_tx.clone();
        let ctx_c = ctx.clone();
        self.rt.spawn(async move {
            let res = check_for_app_update().await;
            let _ = tx.send(BgMsg::UpdateChecked(res));
            ctx_c.request_repaint();
        });
    }

    fn start_download_update(&mut self, ctx: &egui::Context) {
        let Some(info) = self.available_update.clone() else {
            return;
        };
        if self.downloading_update {
            return;
        }
        self.downloading_update = true;
        self.update_error = None;
        self.update_progress_pct = Some(0.0);
        self.update_status_text = format!("Menyiapkan unduhan v{}...", info.version);

        let tx = self.bg_tx.clone();
        let ctx_c = ctx.clone();
        self.rt.spawn(async move {
            let (prog_tx, mut prog_rx) = mpsc::unbounded_channel::<(Option<f32>, String)>();
            let tx_p = tx.clone();
            let ctx_p = ctx_c.clone();
            let fwd = tokio::spawn(async move {
                while let Some((percent, status)) = prog_rx.recv().await {
                    let _ = tx_p.send(BgMsg::UpdateDownloadProgress { percent, status });
                    ctx_p.request_repaint();
                }
            });

            let res = download_update_binary(&info, prog_tx).await;
            let _ = fwd.await;
            let _ = tx.send(BgMsg::UpdateDownloadReady(res));
            ctx_c.request_repaint();
        });
    }

    fn start_windows_shortcut_action(
        &mut self,
        ctx: &egui::Context,
        action: WindowsShortcutAction,
    ) {
        if self.shortcut_busy {
            return;
        }
        self.shortcut_busy = true;
        self.shortcut_feedback = None;
        let tx = self.bg_tx.clone();
        let ctx_c = ctx.clone();
        self.rt.spawn(async move {
            let (status, result) =
                tokio::task::spawn_blocking(move || run_windows_shortcut_action(action))
                    .await
                    .unwrap_or_else(|e| {
                        (
                            detect_windows_shortcuts(),
                            Err(format!("Proses shortcut dibatalkan: {e}")),
                        )
                    });
            let _ = tx.send(BgMsg::WindowsShortcutDone { status, result });
            ctx_c.request_repaint();
        });
    }

    fn refresh_results_cache(&mut self) {
        let mut items: Vec<(SystemTime, ResultFileEntry)> = Vec::new();
        let mut dirs_to_scan: Vec<(Option<String>, PathBuf)> =
            vec![(None, self.config.download_dir.clone())];

        if let Ok(entries) = std::fs::read_dir(&self.config.download_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let sub_name = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(str::to_string);
                    dirs_to_scan.push((sub_name, p));
                }
            }
        }

        for (sub_opt, dir_path) in dirs_to_scan {
            let Ok(entries) = std::fs::read_dir(&dir_path) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_lowercase();
                if !matches!(ext.as_str(), "mp4" | "mp3" | "mkv" | "webm" | "m4a" | "srt") {
                    continue;
                }
                let meta = entry.metadata().ok();
                let modified = meta
                    .as_ref()
                    .and_then(|m| m.modified().ok())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                let size_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
                let file_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("file")
                    .to_string();
                let display_name = match &sub_opt {
                    Some(sub) => format!("{sub} / {file_name}"),
                    None => file_name,
                };
                items.push((
                    modified,
                    ResultFileEntry {
                        path,
                        name: display_name,
                        size_bytes,
                        ext: ext.to_uppercase(),
                    },
                ));
            }
        }
        items.sort_by(|a, b| b.0.cmp(&a.0));
        items.truncate(50);
        self.results_cache = items.into_iter().map(|(_, e)| e).collect();
    }

    fn paste_and_fetch(&mut self, ctx: &egui::Context) {
        if self.fetching_info || self.is_downloading() {
            return;
        }
        if let Ok(mut cb) = arboard::Clipboard::new() {
            if let Ok(text) = cb.get_text() {
                let trimmed = text.trim().to_string();
                if !trimmed.is_empty() {
                    self.url_input = trimmed;
                    self.start_fetch_video(ctx);
                }
            }
        }
    }

    fn sync_inputs_from_selected_clip(&mut self) {
        if let Some(clip) = self.clips.get(self.selected_clip_idx) {
            self.start_text = format_timestamp(clip.start_sec);
            self.end_text = format_timestamp(clip.end_sec);
            self.label_text = clip.label.clone();
            self.time_input_error = None;
        }
    }

    fn apply_text_inputs_to_selected_clip(&mut self) {
        let Some(video_dur) = self.video.as_ref().map(|v| v.duration) else {
            return;
        };
        let total = if video_dur > 0.0 {
            video_dur
        } else {
            f64::MAX
        };

        let Some(start) = parse_timestamp(&self.start_text) else {
            self.time_input_error =
                Some("Format waktu Mulai tidak valid (contoh: 01:30).".to_string());
            return;
        };
        let Some(end) = parse_timestamp(&self.end_text) else {
            self.time_input_error =
                Some("Format waktu Selesai tidak valid (contoh: 02:45).".to_string());
            return;
        };
        if end <= start {
            self.time_input_error =
                Some("Waktu Selesai harus lebih besar dari waktu Mulai.".to_string());
            return;
        }
        if video_dur > 0.0 && end > total + 0.5 {
            self.time_input_error = Some(format!(
                "Waktu Selesai melebihi durasi video ({}).",
                format_timestamp(video_dur)
            ));
            return;
        }

        self.time_input_error = None;
        if let Some(clip) = self.clips.get_mut(self.selected_clip_idx) {
            clip.start_sec = start.clamp(0.0, total);
            clip.end_sec = end.clamp(clip.start_sec + 0.5, total);
            clip.label = if self.label_text.trim().is_empty() {
                format!("Part {}", self.selected_clip_idx + 1)
            } else {
                self.label_text.clone()
            };
        }
    }

    fn add_new_clip(&mut self, total_dur: f64, label_opt: Option<String>, range: Option<(f64, f64)>) {
        let (new_start, new_end) = if let Some((s, e)) = range {
            (s, e.max(s + 1.0))
        } else {
            let last_end = self.clips.last().map(|c| c.end_sec).unwrap_or(0.0);
            let s = if last_end + 1.0 < total_dur {
                last_end
            } else {
                0.0
            };
            let e = (s + 30.0).min(total_dur).max(s + 1.0);
            (s, e)
        };
        let label = label_opt.unwrap_or_else(|| format!("Part {}", self.clips.len() + 1));
        self.clips.push(ClipPart {
            label,
            start_sec: new_start,
            end_sec: new_end,
        });
        self.selected_clip_idx = self.clips.len() - 1;
        self.sync_inputs_from_selected_clip();
    }

    fn start_fetch_video(&mut self, ctx: &egui::Context) {
        if !self.tools.required_tools_ready() || self.fetching_info {
            return;
        }
        let raw = self.url_input.trim().to_string();
        if raw.is_empty() {
            return;
        }

        // If user dropped a playlist URL (without v=) or multiple URLs into Home, route to Antrean tab seamlessly
        let multi_urls = raw.split_whitespace().filter(|s| s.starts_with("http")).count() > 1;
        let lower = raw.to_lowercase();
        let pure_playlist = (lower.contains("/playlist") || lower.contains("list="))
            && !lower.contains("v=");
        if multi_urls || pure_playlist {
            self.queue_input = raw;
            self.active_tab = ActiveTab::Queue;
            self.start_expand_queue_urls(ctx);
            return;
        }

        let maybe_local = PathBuf::from(&raw);
        if maybe_local.is_file() {
            self.start_probe_local_video(ctx, maybe_local);
            return;
        }

        self.fetching_info = true;
        self.fetch_error = None;
        self.thumbnail_tex = None;
        let tools = self.tools.clone();
        let enable_ejs = self.config.enable_ejs_remote;
        let cookies = self.config.browser_cookies;
        let tx = self.bg_tx.clone();
        let ctx = ctx.clone();

        self.rt.spawn(async move {
            let res = fetch_video_info(&raw, &tools, enable_ejs, cookies).await;
            let _ = tx.send(BgMsg::VideoFetched(res));
            ctx.request_repaint();
        });
    }

    fn start_probe_local_video(&mut self, ctx: &egui::Context, path: PathBuf) {
        if !self.tools.required_tools_ready() || self.fetching_info || self.is_downloading() {
            return;
        }
        self.fetching_info = true;
        self.fetch_error = None;
        self.thumbnail_tex = None;
        let tools = self.tools.clone();
        let tx = self.bg_tx.clone();
        let ctx = ctx.clone();

        self.rt.spawn(async move {
            let res = probe_local_video(path, &tools).await;
            let _ = tx.send(BgMsg::LocalVideoProbed(res));
            ctx.request_repaint();
        });
    }

    fn start_expand_queue_urls(&mut self, ctx: &egui::Context) {
        if !self.tools.required_tools_ready() || self.expanding_queue {
            return;
        }
        let raw = self.queue_input.trim().to_string();
        if raw.is_empty() {
            self.queue_error = Some("Masukkan satu atau beberapa link YouTube / playlist.".to_string());
            return;
        }
        self.expanding_queue = true;
        self.queue_error = None;
        let tools = self.tools.clone();
        let enable_ejs = self.config.enable_ejs_remote;
        let cookies = self.config.browser_cookies;
        let tx = self.bg_tx.clone();
        let ctx = ctx.clone();

        self.rt.spawn(async move {
            let res = expand_playlist_or_urls(&raw, &tools, enable_ejs, cookies).await;
            let _ = tx.send(BgMsg::PlaylistExpanded(res));
            ctx.request_repaint();
        });
    }

    fn enqueue_current_video(&mut self) {
        let Some(video) = &self.video else {
            return;
        };
        let mode = match self.ui_mode {
            UiMode::Clips => DownloadMode::Clips(self.clips.clone()),
            UiMode::FullVideo => DownloadMode::FullVideo,
        };
        let id = self.next_queue_id;
        self.next_queue_id += 1;
        self.queue.push(QueueJob {
            id,
            source: video.source.clone(),
            url: video.url.clone(),
            title: video.title.clone(),
            total_duration: video.duration,
            mode,
            quality: self.config.quality,
            precise_cut: self.config.precise_cut,
            aspect_ratios: self.config.effective_ratios(),
            webcam_corner: self.config.webcam_corner,
            subtitle_mode: self.config.subtitle_mode,
            subtitle_lang: self.config.subtitle_lang,
            subtitle_tracks: video.subtitle_tracks.clone(),
            status: QueueJobStatus::Pending,
        });
    }

    fn advance_queue(&mut self, ctx: &egui::Context) {
        let next_idx = self
            .queue
            .iter()
            .position(|j| j.status == QueueJobStatus::Pending);
        let Some(idx) = next_idx else {
            self.queue_running = false;
            self.active_queue_job_id = None;
            if self.config.notify_sound {
                play_completion_sound();
            }
            return;
        };

        let job = self.queue[idx].clone();
        self.active_queue_job_id = Some(job.id);

        if job.total_duration <= 0.0 && matches!(job.source, VideoSource::YouTube(_)) {
            self.queue[idx].status = QueueJobStatus::Fetching;
            let url = job.url.clone();
            let job_id = job.id;
            let tools = self.tools.clone();
            let enable_ejs = self.config.enable_ejs_remote;
            let cookies = self.config.browser_cookies;
            let tx = self.bg_tx.clone();
            let ctx = ctx.clone();
            self.rt.spawn(async move {
                let result = fetch_video_info(&url, &tools, enable_ejs, cookies).await;
                let _ = tx.send(BgMsg::QueueItemFetched { job_id, result });
                ctx.request_repaint();
            });
        } else {
            self.queue[idx].status = QueueJobStatus::Running;
            self.launch_queue_job(ctx, &job);
        }
    }

    fn launch_queue_job(&mut self, ctx: &egui::Context, job: &QueueJob) {
        let ratio_count = if job.quality == QualityPreset::AudioMp3 {
            1
        } else {
            job.aspect_ratios.len().max(1)
        };
        let base_durations: Vec<f64> = match &job.mode {
            DownloadMode::Clips(parts) => parts
                .iter()
                .map(|c| (c.end_sec - c.start_sec).max(1.0))
                .collect(),
            DownloadMode::FullVideo => vec![job.total_duration.max(1.0)],
        };
        let part_durations: Vec<f64> = base_durations
            .into_iter()
            .flat_map(|d| std::iter::repeat_n(d, ratio_count))
            .collect();
        let is_clip = matches!(job.mode, DownloadMode::Clips(_));
        let any_vertical = job.aspect_ratios.iter().any(|r| r.is_vertical());
        let reencoding = job.quality != QualityPreset::AudioMp3
            && (any_vertical
                || ratio_count > 1
                || job.subtitle_mode != SubtitleMode::Off
                || (is_clip && job.precise_cut));
        let req = DownloadRequest {
            source: job.source.clone(),
            url: job.url.clone(),
            video_title: job.title.clone(),
            total_duration: job.total_duration,
            mode: job.mode.clone(),
            quality: job.quality,
            precise_cut: job.precise_cut,
            aspect_ratios: job.aspect_ratios.clone(),
            webcam_corner: job.webcam_corner,
            subtitle_mode: job.subtitle_mode,
            subtitle_lang: job.subtitle_lang,
            subtitle_style: self.config.subtitle_style.clone(),
            browser_cookies: self.config.browser_cookies,
            subfolder_per_video: self.config.subfolder_per_video,
            encoder: self.active_encoder(),
            output_dir: self.config.download_dir.clone(),
            max_parallel_renders: self.config.max_parallel_renders,
            custom_export_dir: if self.config.copy_to_export_dir {
                self.config.custom_export_dir.clone()
            } else {
                None
            },
            project_id: None,
            tools: self.tools.clone(),
            enable_ejs_remote: self.config.enable_ejs_remote,
            subtitle_tracks: job.subtitle_tracks.clone(),
        };
        self.dispatch_download_request(ctx, req, part_durations, reencoding);
    }

    fn start_fetch_thumbnail(&self, ctx: &egui::Context, url: String) {
        let tx = self.bg_tx.clone();
        let ctx = ctx.clone();
        self.rt.spawn(async move {
            let res = fetch_thumbnail_rgba(&url).await;
            let _ = tx.send(BgMsg::ThumbnailLoaded(res));
            ctx.request_repaint();
        });
    }

    fn push_log(&mut self, line: String) {
        if self.logs.len() >= 400 {
            self.logs.pop_front();
        }
        self.logs.push_back(line);
    }

    fn touch_storyboard_lru(&mut self, frag_idx: usize) {
        if let Some(pos) = self.storyboard_lru.iter().position(|&idx| idx == frag_idx) {
            self.storyboard_lru.remove(pos);
        }
        self.storyboard_lru.push_back(frag_idx);
        while self.storyboard_sheets.len() > MAX_STORYBOARD_SHEETS {
            if let Some(oldest) = self.storyboard_lru.pop_front() {
                if oldest != frag_idx {
                    self.storyboard_sheets.remove(&oldest);
                    self.storyboard_layouts.remove(&oldest);
                    self.storyboard_sheet_webcam_uv.remove(&oldest);
                }
            } else {
                break;
            }
        }
    }

    fn spawn_throttled_tool_progress<F>(
        &self,
        ctx: &egui::Context,
        mut prog_rx: mpsc::UnboundedReceiver<ToolInstallProgress>,
        wrap_msg: F,
    ) where
        F: Fn(ToolInstallProgress) -> BgMsg + Send + 'static,
    {
        let bg_tx_prog = self.bg_tx.clone();
        let ctx_prog = ctx.clone();
        self.rt.spawn(async move {
            let mut last_repaint = Instant::now() - REPAINT_THROTTLE;
            while let Some(p) = prog_rx.recv().await {
                let is_status = matches!(p, ToolInstallProgress::Status(_));
                let _ = bg_tx_prog.send(wrap_msg(p));
                if is_status || last_repaint.elapsed() >= REPAINT_THROTTLE {
                    ctx_prog.request_repaint();
                    last_repaint = Instant::now();
                }
            }
        });
    }

    fn start_install_deno(&mut self, ctx: &egui::Context) {
        if self.installing_deno {
            return;
        }
        self.installing_deno = true;
        self.deno_install_error = None;
        self.deno_install_percent = Some(0.0);
        self.deno_install_status = "Menyiapkan pemasangan Deno...".to_string();

        let bg_tx = self.bg_tx.clone();
        let ctx_done = ctx.clone();
        let (prog_tx, prog_rx) = mpsc::unbounded_channel();
        self.spawn_throttled_tool_progress(ctx, prog_rx, BgMsg::DenoProgress);

        self.rt.spawn(async move {
            let res = install_deno(prog_tx).await;
            let _ = bg_tx.send(BgMsg::DenoFinished(res));
            ctx_done.request_repaint();
        });
    }

    fn start_update_ytdlp(&mut self, ctx: &egui::Context) {
        if self.updating_ytdlp {
            return;
        }
        self.updating_ytdlp = true;
        self.ytdlp_update_error = None;
        self.ytdlp_update_percent = Some(0.0);
        self.ytdlp_update_status = "Menyiapkan update yt-dlp...".to_string();

        let bg_tx = self.bg_tx.clone();
        let ctx_done = ctx.clone();
        let (prog_tx, prog_rx) = mpsc::unbounded_channel();
        self.spawn_throttled_tool_progress(ctx, prog_rx, BgMsg::YtdlpProgress);

        self.rt.spawn(async move {
            let res = install_or_update_ytdlp(prog_tx).await;
            let _ = bg_tx.send(BgMsg::YtdlpFinished(res));
            ctx_done.request_repaint();
        });
    }

    fn ensure_storyboard_fragment(&mut self, ctx: &egui::Context, frag_idx: usize) {
        if self.storyboard_sheets.contains_key(&frag_idx) {
            self.touch_storyboard_lru(frag_idx);
            return;
        }
        if self.storyboard_loading.contains(&frag_idx) {
            return;
        }
        let Some(frag_url) = self
            .video
            .as_ref()
            .and_then(|v| v.storyboard.as_ref())
            .and_then(|sb| sb.fragments.get(frag_idx))
            .map(|f| f.url.clone())
        else {
            return;
        };

        self.storyboard_loading.insert(frag_idx);
        let tx = self.bg_tx.clone();
        let ctx = ctx.clone();
        self.rt.spawn(async move {
            let result = fetch_storyboard_sheet_rgba(&frag_url).await;
            let _ = tx.send(BgMsg::StoryboardSheetLoaded { frag_idx, result });
            ctx.request_repaint();
        });
    }

    fn set_scrub_preview(&mut self, ctx: &egui::Context, handle: ScrubHandle, sec: f64) {
        self.scrub_preview = Some((handle, sec));
        let frag_idx_opt = self
            .video
            .as_ref()
            .and_then(|v| v.storyboard.as_ref())
            .and_then(|sb| sb.lookup_frame(sec))
            .map(|f| f.fragment_index);
        if let Some(frag_idx) = frag_idx_opt {
            self.ensure_storyboard_fragment(ctx, frag_idx);
        }
    }

    fn stop_preview_playback(&mut self) {
        self.preview_player.stop();
        self.preview_video_tex = None;
        self.preview_video_frame_seq = 0;
    }

    fn active_preview_range(&self) -> Option<(f64, f64)> {
        let video = self.video.as_ref()?;
        match self.ui_mode {
            UiMode::Clips => self
                .clips
                .get(self.selected_clip_idx)
                .map(|c| (c.start_sec.max(0.0), c.end_sec.max(c.start_sec + 0.5))),
            UiMode::FullVideo => Some((0.0, video.duration.max(1.0))),
        }
    }

    fn start_preview_playback(&mut self, ctx: &egui::Context, seek_to_sec: Option<f64>) {
        let Some(video) = &self.video else {
            return;
        };
        let Some(ffmpeg_path) = self.tools.ffmpeg.path.clone() else {
            return;
        };
        let Some((start_sec, end_sec)) = self.active_preview_range() else {
            return;
        };
        let media = match &video.source {
            VideoSource::LocalFile(p) => PreviewMediaSource::LocalFile(p.clone()),
            VideoSource::YouTube(_) => {
                let Some(stream) = video.preview_stream.clone() else {
                    return;
                };
                PreviewMediaSource::Stream(stream)
            }
        };
        self.scrub_preview = None;
        self.preview_video_frame_seq = 0;
        let seek = seek_to_sec.unwrap_or(start_sec);
        self.preview_player.start(
            ffmpeg_path,
            media,
            start_sec,
            end_sec,
            seek,
            self.preview_muted,
            ctx.clone(),
        );
    }

    fn toggle_preview_playback(&mut self, ctx: &egui::Context) {
        let snap = self.preview_player.snapshot();
        match snap.state {
            PlaybackState::Playing => self.preview_player.pause(),
            PlaybackState::Paused => self.preview_player.resume(),
            PlaybackState::Buffering => self.stop_preview_playback(),
            PlaybackState::Idle | PlaybackState::Ended | PlaybackState::Error(_) => {
                self.start_preview_playback(ctx, None);
            }
        }
    }

    fn poll_preview_player(&mut self, ctx: &egui::Context) {
        if let Some((seq, rgba)) = self.preview_player.take_frame_if_newer(self.preview_video_frame_seq) {
            self.preview_video_frame_seq = seq;
            let color_img = egui::ColorImage::from_rgba_unmultiplied([PREVIEW_W, PREVIEW_H], &rgba);
            if let Some(tex) = &mut self.preview_video_tex {
                tex.set(color_img, egui::TextureOptions::LINEAR);
            } else {
                self.preview_video_tex = Some(ctx.load_texture(
                    "preview_video_live",
                    color_img,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
        let snap = self.preview_player.snapshot();
        if snap.state == PlaybackState::Ended && self.preview_loop && self.video.is_some() {
            if let Some((s, _)) = self.active_preview_range() {
                self.start_preview_playback(ctx, Some(s));
                return;
            }
        }
        if matches!(snap.state, PlaybackState::Playing | PlaybackState::Buffering) {
            ctx.request_repaint_after(Duration::from_millis(33));
        }
    }

    fn apply_viral_recommendation_to_active_clip(
        &mut self,
        ctx: &egui::Context,
        rec: &ViralRecommendation,
        auto_play: bool,
    ) {
        self.apply_viral_recommendation_to_active_clip_range(
            ctx,
            rec.start_sec,
            rec.end_sec,
            format!("Momen #{} (Most Replayed)", rec.rank),
            auto_play,
        );
    }

    fn apply_viral_recommendation_to_active_clip_range(
        &mut self,
        ctx: &egui::Context,
        start_sec: f64,
        end_sec: f64,
        auto_label: String,
        auto_play: bool,
    ) {
        if self.clips.is_empty() {
            return;
        }
        self.stop_preview_playback();
        let idx = self.selected_clip_idx.min(self.clips.len() - 1);
        self.clips[idx].start_sec = start_sec;
        self.clips[idx].end_sec = end_sec;
        if self.clips[idx].label.starts_with("Part ")
            || self.clips[idx].label.starts_with("Momen ")
            || self.clips[idx].label.starts_with("AI ")
        {
            self.clips[idx].label = auto_label;
        }
        self.sync_inputs_from_selected_clip();
        self.time_input_error = None;
        self.set_scrub_preview(ctx, ScrubHandle::Start, start_sec);
        if auto_play {
            self.start_preview_playback(ctx, Some(start_sec));
        }
    }

    fn open_settings_at(&mut self, tab: SettingsTab) {
        self.settings_tab = tab;
        self.shortcut_status = detect_windows_shortcuts();
        self.show_settings = true;
    }

    fn start_probe_local_ai(&mut self, ctx: &egui::Context, force_hw_refresh: bool) {
        if self.probing_local_ai {
            return;
        }
        self.probing_local_ai = true;
        let base_url = self.config.ai.effective_base_url(AiProvider::Ollama);
        let bg_tx = self.bg_tx.clone();
        let ctx_done = ctx.clone();

        self.rt.spawn(async move {
            let hardware = tokio::task::spawn_blocking(move || {
                detect_hardware_profile(force_hw_refresh)
            })
            .await
            .unwrap_or_else(|_| detect_hardware_profile(false));
            let ollama = check_ollama_status(&base_url).await;
            let _ = bg_tx.send(BgMsg::LocalAiProbed { hardware, ollama });
            ctx_done.request_repaint();
        });
    }

    fn start_ollama_setup_and_pull(&mut self, ctx: &egui::Context, model: String) {
        if self.installing_ollama || model.trim().is_empty() {
            return;
        }
        self.cancel_ollama_setup();
        self.installing_ollama = true;
        self.ollama_setup_error = None;
        self.ollama_setup_percent = Some(0.0);
        self.ollama_setup_status = format!("Menyiapkan Ollama & model {model}...");

        let (cancel_tx, cancel_rx) = oneshot::channel();
        self.ollama_setup_cancel_tx = Some(cancel_tx);

        let (prog_tx, mut prog_rx) = mpsc::unbounded_channel::<LocalAiSetupProgress>();
        let bg_tx_prog = self.bg_tx.clone();
        let ctx_prog = ctx.clone();
        self.rt.spawn(async move {
            let mut last_repaint = Instant::now() - REPAINT_THROTTLE;
            while let Some(prog) = prog_rx.recv().await {
                let no_pct = prog.percent.is_none();
                let _ = bg_tx_prog.send(BgMsg::OllamaSetupProgress(prog));
                if no_pct || last_repaint.elapsed() >= REPAINT_THROTTLE {
                    ctx_prog.request_repaint();
                    last_repaint = Instant::now();
                }
            }
        });

        let base_url = self.config.ai.effective_base_url(AiProvider::Ollama);
        let bg_tx = self.bg_tx.clone();
        let ctx_done = ctx.clone();
        let model_clone = model.clone();

        self.rt.spawn(async move {
            let res =
                install_ollama_and_pull_model(base_url, model_clone.clone(), prog_tx, cancel_rx)
                    .await;
            let _ = bg_tx.send(BgMsg::OllamaSetupFinished {
                model: model_clone,
                result: res,
            });
            ctx_done.request_repaint();
        });
    }

    fn cancel_ollama_setup(&mut self) {
        if let Some(tx) = self.ollama_setup_cancel_tx.take() {
            let _ = tx.send(());
        }
    }

    fn start_delete_ollama_model(&mut self, ctx: &egui::Context, model: String) {
        if self.deleting_ollama_model.is_some() || self.installing_ollama {
            return;
        }
        self.deleting_ollama_model = Some(model.clone());
        self.ollama_setup_error = None;
        let base_url = self.config.ai.effective_base_url(AiProvider::Ollama);
        let bg_tx = self.bg_tx.clone();
        let ctx_done = ctx.clone();

        self.rt.spawn(async move {
            let res = delete_ollama_model(&base_url, &model).await;
            let _ = bg_tx.send(BgMsg::OllamaModelDeleted { model, result: res });
            ctx_done.request_repaint();
        });
    }

    fn cancel_ai_viral_analysis(&mut self) {
        if let Some(tx) = self.ai_viral_cancel_tx.take() {
            let _ = tx.send(());
        }
        self.analyzing_ai_viral = false;
    }

    fn start_test_ai_connection(&mut self, ctx: &egui::Context) {
        if self.testing_ai_conn {
            return;
        }
        self.testing_ai_conn = true;
        self.ai_conn_feedback = None;
        let ai_cfg = self.config.ai.clone();
        let bg_tx = self.bg_tx.clone();
        let ctx_done = ctx.clone();
        self.rt.spawn(async move {
            let res = test_ai_connection(&ai_cfg).await;
            let _ = bg_tx.send(BgMsg::AiConnectionTested(res));
            ctx_done.request_repaint();
        });
    }

    fn start_discover_ai_models(&mut self, ctx: &egui::Context) {
        if self.discovering_ai_models {
            return;
        }
        self.discovering_ai_models = true;
        self.ai_conn_feedback = None;
        let ai_cfg = self.config.ai.clone();
        let provider = ai_cfg.provider;
        let bg_tx = self.bg_tx.clone();
        let ctx_done = ctx.clone();
        self.rt.spawn(async move {
            let res = discover_provider_models(&ai_cfg, true).await;
            let _ = bg_tx.send(BgMsg::AiModelsDiscovered {
                provider,
                result: res,
            });
            ctx_done.request_repaint();
        });
    }

    fn start_ai_viral_analysis(&mut self, ctx: &egui::Context) {
        let Some(video) = self.video.as_ref().map(|v| (**v).clone()) else {
            return;
        };
        if !self.config.ai.is_active_ready() {
            self.open_settings_at(SettingsTab::AiViral);
            return;
        }

        self.cancel_ai_viral_analysis();
        self.analyzing_ai_viral = true;
        self.ai_viral_error = None;
        self.ai_viral_status = "Menyiapkan transkrip video...".to_string();

        let (cancel_tx, cancel_rx) = oneshot::channel();
        self.ai_viral_cancel_tx = Some(cancel_tx);

        let (prog_tx, mut prog_rx) = mpsc::unbounded_channel::<String>();
        let bg_tx_prog = self.bg_tx.clone();
        let ctx_prog = ctx.clone();
        self.rt.spawn(async move {
            while let Some(msg) = prog_rx.recv().await {
                let _ = bg_tx_prog.send(BgMsg::AiViralProgress(msg));
                ctx_prog.request_repaint();
            }
        });

        let preferred_lang = self.config.subtitle_lang;
        let tools = self.tools.clone();
        let enable_ejs = self.config.enable_ejs_remote;
        let cookies = self.config.browser_cookies;
        let ai_cfg = self.config.ai.clone();
        let bg_tx = self.bg_tx.clone();
        let ctx_done = ctx.clone();

        self.rt.spawn(async move {
            let res = run_ai_viral_finder(
                video,
                preferred_lang,
                tools,
                enable_ejs,
                cookies,
                ai_cfg,
                prog_tx,
                cancel_rx,
            )
            .await;
            let _ = bg_tx.send(BgMsg::AiViralFinished(res));
            ctx_done.request_repaint();
        });
    }

    fn apply_ai_viral_clip_to_active(
        &mut self,
        ctx: &egui::Context,
        clip: &AiViralClip,
        auto_play: bool,
    ) {
        let short_title = sanitize_clip_label(&clip.title);
        self.apply_viral_recommendation_to_active_clip_range(
            ctx,
            clip.start_sec,
            clip.end_sec,
            short_title,
            auto_play,
        );
    }

    fn apply_all_ai_viral_clips(&mut self, ctx: &egui::Context) {
        let Some(clips_src) = self.ai_viral_result.as_ref().map(|r| r.clips.clone()) else {
            return;
        };
        if clips_src.is_empty() {
            return;
        }
        self.stop_preview_playback();
        self.clips = clips_src
            .iter()
            .map(|c| ClipPart {
                label: sanitize_clip_label(&c.title),
                start_sec: c.start_sec,
                end_sec: c.end_sec,
            })
            .collect();
        self.selected_clip_idx = 0;
        self.sync_inputs_from_selected_clip();
        self.time_input_error = None;
        let first_start = self.clips[0].start_sec;
        self.set_scrub_preview(ctx, ScrubHandle::Start, first_start);
    }

    fn apply_all_chapters_as_parts(&mut self) {
        let Some(chapters) = self.video.as_ref().map(|v| v.chapters.clone()) else {
            return;
        };
        if chapters.is_empty() {
            return;
        }
        self.clips = chapters
            .into_iter()
            .map(|ch| ClipPart {
                label: ch.title,
                start_sec: ch.start_time,
                end_sec: ch.end_time.max(ch.start_time + 1.0),
            })
            .collect();
        self.selected_clip_idx = 0;
        self.sync_inputs_from_selected_clip();
    }

    fn start_install_ffmpeg(&mut self, ctx: &egui::Context) {
        if self.installing_ffmpeg {
            return;
        }
        self.installing_ffmpeg = true;
        self.ffmpeg_install_error = None;
        self.ffmpeg_install_percent = Some(0.0);
        self.ffmpeg_install_status = "Menyiapkan pemasangan FFmpeg...".to_string();

        let bg_tx = self.bg_tx.clone();
        let ctx_done = ctx.clone();
        let (prog_tx, prog_rx) = mpsc::unbounded_channel();
        self.spawn_throttled_tool_progress(ctx, prog_rx, BgMsg::FfmpegProgress);

        self.rt.spawn(async move {
            let res = install_ffmpeg(prog_tx).await;
            let _ = bg_tx.send(BgMsg::FfmpegFinished(res));
            ctx_done.request_repaint();
        });
    }

    fn start_install_whisper(&mut self, ctx: &egui::Context) {
        if self.installing_whisper {
            return;
        }
        self.installing_whisper = true;
        self.whisper_install_error = None;
        self.whisper_install_percent = Some(0.0);
        self.whisper_install_status = format!(
            "Menyiapkan AI Auto Caption ({})...",
            self.config.whisper_model.short_label()
        );

        let preset = self.config.whisper_model;
        let bg_tx = self.bg_tx.clone();
        let ctx_done = ctx.clone();
        let (prog_tx, prog_rx) = mpsc::unbounded_channel();
        self.spawn_throttled_tool_progress(ctx, prog_rx, BgMsg::WhisperProgress);

        self.rt.spawn(async move {
            let res = install_whisper_ai(preset, prog_tx).await;
            let _ = bg_tx.send(BgMsg::WhisperFinished(res));
            ctx_done.request_repaint();
        });
    }

    fn start_download(&mut self, ctx: &egui::Context) {
        if !self.tools.required_tools_ready() || self.is_downloading() {
            return;
        }
        self.stop_preview_playback();
        let draft_project_id = self.upsert_current_draft_project(false);
        let Some(video) = &self.video else {
            return;
        };

        let ratios = self.config.effective_ratios();
        let ratio_count = if self.config.quality == QualityPreset::AudioMp3 {
            1
        } else {
            ratios.len().max(1)
        };

        let (mode, base_durations) = match self.ui_mode {
            UiMode::Clips => {
                let durs: Vec<f64> = self
                    .clips
                    .iter()
                    .map(|c| (c.end_sec - c.start_sec).max(1.0))
                    .collect();
                (DownloadMode::Clips(self.clips.clone()), durs)
            }
            UiMode::FullVideo => (DownloadMode::FullVideo, vec![video.duration.max(1.0)]),
        };

        let part_durations: Vec<f64> = base_durations
            .into_iter()
            .flat_map(|d| std::iter::repeat_n(d, ratio_count))
            .collect();

        let encoder = self.active_encoder();
        let any_vertical = ratios.iter().any(|r| r.is_vertical());
        let reencoding = self.config.quality != QualityPreset::AudioMp3
            && (any_vertical
                || ratio_count > 1
                || self.config.subtitle_mode != SubtitleMode::Off
                || (matches!(self.ui_mode, UiMode::Clips) && self.config.precise_cut));

        let req = DownloadRequest {
            source: video.source.clone(),
            url: video.url.clone(),
            video_title: video.title.clone(),
            total_duration: video.duration,
            mode,
            quality: self.config.quality,
            precise_cut: self.config.precise_cut,
            aspect_ratios: ratios,
            webcam_corner: self.config.webcam_corner,
            subtitle_mode: self.config.subtitle_mode,
            subtitle_lang: self.config.subtitle_lang,
            subtitle_style: self.config.subtitle_style.clone(),
            browser_cookies: self.config.browser_cookies,
            subfolder_per_video: self.config.subfolder_per_video,
            encoder,
            output_dir: self.config.download_dir.clone(),
            max_parallel_renders: self.config.max_parallel_renders,
            custom_export_dir: if self.config.copy_to_export_dir {
                self.config.custom_export_dir.clone()
            } else {
                None
            },
            project_id: draft_project_id,
            tools: self.tools.clone(),
            enable_ejs_remote: self.config.enable_ejs_remote,
            subtitle_tracks: video.subtitle_tracks.clone(),
        };

        self.logs.clear();
        self.dispatch_download_request(ctx, req, part_durations, reencoding);
    }

    fn dispatch_download_request(
        &mut self,
        ctx: &egui::Context,
        req: DownloadRequest,
        part_durations: Vec<f64>,
        reencoding: bool,
    ) {
        let now = Instant::now();
        let encoder = req.encoder;
        self.download_status = DownloadStatus::Downloading {
            part_idx: 0,
            total_parts: part_durations.len().max(1),
            label: "Menyiapkan...".to_string(),
            percent: Some(0.0),
            speed: None,
            eta: None,
            eta_secs: None,
            eta_updated_at: now,
            started_at: now,
            part_started_at: now,
            part_durations,
            active_encoder: if reencoding { encoder } else { GpuEncoder::Cpu },
            reencoding,
            fallback_notice: None,
        };

        let (cancel_tx, cancel_rx) = oneshot::channel();
        self.cancel_tx = Some(cancel_tx);

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        let bg_tx = self.bg_tx.clone();
        let ctx_ev = ctx.clone();

        self.rt.spawn(async move {
            let mut last_repaint = Instant::now() - REPAINT_THROTTLE;
            while let Some(ev) = ev_rx.recv().await {
                let immediate = !matches!(
                    ev,
                    DownloadEvent::Progress { .. } | DownloadEvent::Log(_)
                );
                let _ = bg_tx.send(BgMsg::Download(ev));
                if immediate || last_repaint.elapsed() >= REPAINT_THROTTLE {
                    ctx_ev.request_repaint();
                    last_repaint = Instant::now();
                }
            }
        });

        self.rt.spawn(async move {
            run_download_job(req, ev_tx, cancel_rx).await;
        });
    }

    fn is_downloading(&self) -> bool {
        matches!(self.download_status, DownloadStatus::Downloading { .. })
    }

    fn start_install_all_required_tools(&mut self, ctx: &egui::Context) {
        if !self.tools.ffmpeg.found && !self.installing_ffmpeg {
            self.start_install_ffmpeg(ctx);
        }
        if !self.tools.ytdlp.found && !self.updating_ytdlp {
            self.start_update_ytdlp(ctx);
        }
        if !self.tools.deno.found && !self.installing_deno {
            self.start_install_deno(ctx);
        }
    }

    fn render_sidebar(&mut self, ctx: &egui::Context, pal: &Palette) {
        let tools_locked = !self.tools.required_tools_ready();
        egui::SidePanel::left("nav_rail")
            .exact_width(72.0)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(pal.chrome)
                    .stroke(Stroke::new(1.0_f32, pal.hairline))
                    .inner_margin(Margin::symmetric(8, 12)),
            )
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    brand_logo(ui, &self.assets.logo);
                    ui.add_space(18.0);

                    ui.add_enabled_ui(!tools_locked, |ui| {
                        if nav_rail_item(
                            ui,
                            &self.assets.nav_home,
                            "Home",
                            self.active_tab == ActiveTab::Home,
                            false,
                            pal,
                        )
                        .clicked()
                        {
                            self.active_tab = ActiveTab::Home;
                        }

                        ui.add_space(4.0);
                        if nav_rail_item(
                            ui,
                            &self.assets.ic_chapters,
                            "Antrean",
                            self.active_tab == ActiveTab::Queue,
                            !self.queue.is_empty(),
                            pal,
                        )
                        .clicked()
                        {
                            self.stop_preview_playback();
                            self.active_tab = ActiveTab::Queue;
                        }

                        ui.add_space(4.0);
                        if nav_rail_item(
                            ui,
                            &self.assets.nav_results,
                            "Hasil",
                            self.active_tab == ActiveTab::Results,
                            false,
                            pal,
                        )
                        .clicked()
                        {
                            self.stop_preview_playback();
                            self.refresh_results_cache();
                            self.active_tab = ActiveTab::Results;
                        }

                        ui.add_space(4.0);
                        if nav_rail_item(
                            ui,
                            &self.assets.ic_folder,
                            "Proyek",
                            self.active_tab == ActiveTab::Projects,
                            !self.projects.is_empty(),
                            pal,
                        )
                        .on_hover_text("Daftar semua sesi Draft & Selesai Dirender")
                        .clicked()
                        {
                            self.stop_preview_playback();
                            self.reload_projects();
                            self.active_tab = ActiveTab::Projects;
                        }

                        ui.add_space(4.0);
                        if nav_rail_item(
                            ui,
                            &self.assets.ic_scissors,
                            "Editor",
                            self.active_tab == ActiveTab::Editor,
                            self.editor.project.is_some(),
                            pal,
                        )
                        .on_hover_text("Editor Klip Post-Render: Edit Caption, Gaya & Ekspor Ulang")
                        .clicked()
                        {
                            self.stop_preview_playback();
                            self.active_tab = ActiveTab::Editor;
                            self.trigger_editor_media_load(ctx);
                        }

                        ui.add_space(4.0);
                        if nav_rail_item(
                            ui,
                            &self.assets.nav_logs,
                            "Log",
                            self.active_tab == ActiveTab::Logs,
                            !self.logs.is_empty(),
                            pal,
                        )
                        .clicked()
                        {
                            self.stop_preview_playback();
                            self.active_tab = ActiveTab::Logs;
                        }
                    });

                    ui.add_space(4.0);
                    if nav_rail_item(
                        ui,
                        &self.assets.nav_help,
                        "FAQ",
                        self.active_tab == ActiveTab::Faq,
                        false,
                        pal,
                    )
                    .on_hover_text("Panduan Spesifikasi PC, Rekomendasi Model AI & Tips Performa Terbaik")
                    .clicked()
                    {
                        self.stop_preview_playback();
                        self.active_tab = ActiveTab::Faq;
                        if self.local_hardware.is_none() && !self.probing_local_ai {
                            self.start_probe_local_ai(ctx, false);
                        }
                    }
                });

                ui.with_layout(Layout::bottom_up(Align::Center), |ui| {
                    let has_warning = !self.tools.ytdlp.found
                        || self.tools.ytdlp_outdated
                        || !self.tools.ffmpeg.found
                        || self.tools.ffmpeg_known_bug
                        || !self.tools.deno.found;
                    if nav_rail_item(
                        ui,
                        &self.assets.nav_settings,
                        "Setelan",
                        self.show_settings,
                        has_warning,
                        pal,
                    )
                    .on_hover_text("Pengaturan Alat, AI & Preferensi")
                    .clicked()
                    {
                        self.shortcut_status = detect_windows_shortcuts();
                        self.show_settings = true;
                    }
                });
            });
    }

    fn render_topbar(&mut self, ctx: &egui::Context, pal: &Palette) {
        egui::TopBottomPanel::top("top_bar")
            .exact_height(48.0)
            .frame(
                egui::Frame::new()
                    .fill(pal.chrome)
                    .stroke(Stroke::new(1.0_f32, pal.hairline))
                    .inner_margin(Margin::symmetric(18, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new("Clipper").size(15.5).strong().color(pal.text));
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("POTONG & UNDUH VIDEO YOUTUBE")
                            .size(10.5)
                            .color(pal.micro),
                    );

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let tools_locked = !self.tools.required_tools_ready();
                        let can_reset = !tools_locked && !self.is_downloading() && !self.fetching_info;
                        if ui
                            .add_enabled(
                                can_reset,
                                lime_button("+ Sesi Baru").min_size(Vec2::new(104.0, 30.0)),
                            )
                            .clicked()
                        {
                            self.reset_session();
                        }

                        // Compact Loka-style tool status pill
                        let mut open_tools_settings = false;
                        pill_frame(pal).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 10.0;
                                tool_dot_label(
                                    ui,
                                    "yt-dlp",
                                    &self.tools.ytdlp,
                                    self.tools.ytdlp_outdated.then_some("versi lama"),
                                    &mut open_tools_settings,
                                    pal,
                                );
                                tool_dot_label(
                                    ui,
                                    "ffmpeg",
                                    &self.tools.ffmpeg,
                                    self.tools.ffmpeg_known_bug.then_some("bug 8.1"),
                                    &mut open_tools_settings,
                                    pal,
                                );
                                tool_dot_label(
                                    ui,
                                    "deno",
                                    &self.tools.deno,
                                    None,
                                    &mut open_tools_settings,
                                    pal,
                                );

                                let active_enc = self.active_encoder();
                                let gpu_dot_color = if active_enc.is_gpu() {
                                    STATUS_GREEN
                                } else {
                                    pal.micro
                                };
                                let gpu_label = if active_enc.is_gpu() {
                                    active_enc.short_label()
                                } else if self.probing_gpu {
                                    "GPU..."
                                } else {
                                    "CPU"
                                };
                                let gpu_tip = if active_enc.is_gpu() {
                                    format!(
                                        "Akselerasi GPU aktif: {} (klik untuk ubah di Pengaturan)",
                                        active_enc.display_label()
                                    )
                                } else if self.available_gpu_encoders.is_empty() {
                                    "Render memakai CPU (tidak ada encoder GPU terdeteksi / dipilih)".to_string()
                                } else {
                                    format!(
                                        "Mode CPU dipilih (GPU terdeteksi: {}). Klik untuk ubah.",
                                        self.available_gpu_encoders
                                            .iter()
                                            .map(|e| e.display_label())
                                            .collect::<Vec<_>>()
                                            .join(", ")
                                    )
                                };
                                let gpu_resp = ui
                                    .horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 5.0;
                                        let (dot_r, dot_resp) = ui.allocate_exact_size(
                                            Vec2::new(8.0, 14.0),
                                            Sense::click(),
                                        );
                                        ui.painter().circle_filled(
                                            dot_r.center(),
                                            3.2,
                                            gpu_dot_color,
                                        );
                                        let txt_resp = ui.add(
                                            egui::Button::new(
                                                RichText::new(gpu_label).size(11.5).color(
                                                    if active_enc.is_gpu() {
                                                        pal.text
                                                    } else {
                                                        pal.muted
                                                    },
                                                ),
                                            )
                                            .frame(false),
                                        );
                                        dot_resp.union(txt_resp)
                                    })
                                    .inner
                                    .on_hover_text(gpu_tip);
                                if gpu_resp.clicked() {
                                    self.open_settings_at(SettingsTab::RenderCaption);
                                }
                            });
                        });
                        if open_tools_settings {
                            self.open_settings_at(SettingsTab::Tools);
                        }
                        if let Some(ref upd) = self.available_update.clone() {
                            let lbl = format!("Update v{}", upd.version);
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(lbl)
                                            .size(11.5)
                                            .strong()
                                            .color(pal.accent_text),
                                    )
                                    .fill(STATUS_CYAN)
                                    .corner_radius(CornerRadius::same(7))
                                    .min_size(Vec2::new(0.0, 28.0)),
                                )
                                .on_hover_text("Versi baru Clipper tersedia! Klik untuk pasang dari Pengaturan.")
                                .clicked()
                            {
                                self.open_settings_at(SettingsTab::General);
                            }
                        }
                    });
                });
            });
    }

    fn render_tool_alert_strip(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &Palette) {
        let needs_ffmpeg = !self.tools.ffmpeg.found || self.tools.ffmpeg_known_bug;
        let needs_ytdlp = !self.tools.ytdlp.found || self.tools.ytdlp_outdated;
        let needs_deno = !self.tools.deno.found;

        if !needs_ffmpeg && !needs_ytdlp && !needs_deno {
            return;
        }

        let border_color = if !self.tools.ffmpeg.found || !self.tools.ytdlp.found {
            STATUS_RED
        } else {
            STATUS_AMBER
        };
        let fill = Color32::from_rgba_unmultiplied(
            border_color.r(),
            border_color.g(),
            border_color.b(),
            20,
        );

        egui::Frame::new()
            .fill(fill)
            .stroke(Stroke::new(1.0_f32, border_color))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        if !self.tools.ffmpeg.found {
                            ui.label(
                                RichText::new("ffmpeg belum terdeteksi — diperlukan untuk memotong & menggabungkan video.")
                                    .size(12.5)
                                    .strong()
                                    .color(pal.text),
                            );
                        } else if self.tools.ffmpeg_known_bug {
                            ui.label(
                                RichText::new("FFmpeg 8.1 terdeteksi — versi ini sering macet saat memotong bagian video YouTube. Pasang FFmpeg 8.0.1 stabil (1 klik).")
                                    .size(12.5)
                                    .strong()
                                    .color(pal.text),
                            );
                        } else if !self.tools.ytdlp.found {
                            ui.label(
                                RichText::new("yt-dlp belum terpasang — klik tombol di kanan untuk memasang otomatis.")
                                    .size(12.5)
                                    .strong()
                                    .color(pal.text),
                            );
                        } else if self.tools.ytdlp_outdated {
                            let ver = self.tools.ytdlp.version.as_deref().unwrap_or("lama");
                            ui.label(
                                RichText::new(format!(
                                    "yt-dlp versi lama ({ver}) terdeteksi — perbarui agar bebas Error 403 / kode 3436169992."
                                ))
                                .size(12.5)
                                .strong()
                                .color(pal.text),
                            );
                        } else if needs_deno {
                            ui.label(
                                RichText::new("Deno belum terpasang — pasang 1 klik agar ekstraksi YouTube lebih lancar.")
                                    .size(12.5)
                                    .strong()
                                    .color(pal.text),
                            );
                        }
                    });

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if needs_ffmpeg {
                            let ff_label = if self.tools.ffmpeg_known_bug {
                                "Pasang FFmpeg 8.0.1 Stabil"
                            } else {
                                "Pasang FFmpeg Otomatis"
                            };
                            if self.installing_ffmpeg {
                                ui.spinner();
                            } else if ui.add(lime_button(ff_label)).clicked() {
                                self.start_install_ffmpeg(ctx);
                            }
                        }
                        if needs_ytdlp {
                            let label = if !self.tools.ytdlp.found {
                                "Pasang yt-dlp"
                            } else {
                                "Update yt-dlp Otomatis"
                            };
                            if self.updating_ytdlp {
                                ui.spinner();
                            } else if ui.add(lime_button(label)).clicked() {
                                self.start_update_ytdlp(ctx);
                            }
                        }
                        if needs_deno {
                            if self.installing_deno {
                                ui.spinner();
                            } else if ui.add(lime_button("Pasang Deno Otomatis")).clicked() {
                                self.start_install_deno(ctx);
                            }
                        }
                    });
                });

                if self.installing_ffmpeg {
                    ui.add_space(6.0);
                    let frac = self.ffmpeg_install_percent.unwrap_or(0.0) / 100.0;
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .fill(pal.accent)
                            .text(self.ffmpeg_install_status.clone()),
                    );
                }
                if self.updating_ytdlp {
                    ui.add_space(6.0);
                    let frac = self.ytdlp_update_percent.unwrap_or(0.0) / 100.0;
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .fill(pal.accent)
                            .text(self.ytdlp_update_status.clone()),
                    );
                }
                if self.installing_deno {
                    ui.add_space(6.0);
                    let frac = self.deno_install_percent.unwrap_or(0.0) / 100.0;
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .fill(pal.accent)
                            .text(self.deno_install_status.clone()),
                    );
                }
                if let Some(err) = &self.ffmpeg_install_error {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).color(STATUS_RED).size(12.0));
                }
                if let Some(err) = &self.ytdlp_update_error {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).color(STATUS_RED).size(12.0));
                }
                if let Some(err) = &self.deno_install_error {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).color(STATUS_RED).size(12.0));
                }
            });
        ui.add_space(10.0);
    }

    fn render_required_tools_lock_screen(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
    ) {
        let missing_list = self.tools.missing_required_tools();
        let missing_count = missing_list.len();
        let ready_count = 3usize.saturating_sub(missing_count);

        let ffmpeg_found = self.tools.ffmpeg.found;
        let ytdlp_found = self.tools.ytdlp.found;
        let deno_found = self.tools.deno.found;

        let ffmpeg_ver = self.tools.ffmpeg.version.clone();
        let ytdlp_ver = self.tools.ytdlp.version.clone();
        let deno_ver = self.tools.deno.version.clone();

        let installing_ffmpeg = self.installing_ffmpeg;
        let updating_ytdlp = self.updating_ytdlp;
        let installing_deno = self.installing_deno;

        let any_missing_idle = (!ffmpeg_found && !installing_ffmpeg)
            || (!ytdlp_found && !updating_ytdlp)
            || (!deno_found && !installing_deno);

        let mut trigger_install_all = false;
        let mut trigger_ffmpeg = false;
        let mut trigger_ytdlp = false;
        let mut trigger_deno = false;
        let mut trigger_recheck = false;
        let mut trigger_open_settings = false;
        let mut picked_custom_ffmpeg: Option<PathBuf> = None;
        let mut picked_custom_ytdlp: Option<PathBuf> = None;
        let mut picked_custom_deno: Option<PathBuf> = None;

        let card_w = (ui.available_width() - 16.0).clamp(360.0, 660.0);

        ui.add_space(12.0);
        ui.vertical_centered(|ui| {
            ui.allocate_ui(Vec2::new(card_w, ui.available_height()), |ui| {
                card_frame(pal).show(ui, |ui| {
                    ui.with_layout(Layout::top_down(Align::Min), |ui| {
                        // Top status badges
                        ui.horizontal_wrapped(|ui| {
                            let red_fill = Color32::from_rgba_unmultiplied(
                                STATUS_RED.r(),
                                STATUS_RED.g(),
                                STATUS_RED.b(),
                                28,
                            );
                            egui::Frame::new()
                                .fill(red_fill)
                                .stroke(Stroke::new(1.0_f32, STATUS_RED))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::symmetric(8, 4))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new("AKSES DIKUNCI · ALAT WAJIB BELUM LENGKAP")
                                            .size(10.5)
                                            .strong()
                                            .color(STATUS_RED),
                                    );
                                });

                            pill_frame(pal).show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!("{ready_count} / 3 Terpasang"))
                                        .size(11.0)
                                        .strong()
                                        .color(pal.text),
                                );
                            });
                        });

                        ui.add_space(10.0);
                        ui.label(
                            RichText::new("Pasang FFmpeg, yt-dlp, & Deno Terlebih Dahulu")
                                .size(21.0)
                                .strong()
                                .color(pal.text),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(
                                "Ketiga alat ini wajib terpasang agar Clipper dapat mengunduh, memotong, dan merender video. Semua input dan fitur utama dikunci hingga ketiganya siap.",
                            )
                            .size(12.5)
                            .color(pal.muted),
                        );

                        ui.add_space(14.0);
                        if any_missing_idle {
                            if ui
                                .add(
                                    lime_button(&format!(
                                        "Pasang Semua Alat Wajib ({missing_count} tersisa)"
                                    ))
                                    .min_size(Vec2::new(ui.available_width(), 38.0)),
                                )
                                .clicked()
                            {
                                trigger_install_all = true;
                            }
                        } else {
                            egui::Frame::new()
                                .fill(pal.control)
                                .stroke(Stroke::new(1.0_f32, pal.accent))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(12, 9))
                                .show(ui, |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.spinner();
                                        ui.label(
                                            RichText::new(
                                                "Sedang memasang alat wajib secara otomatis...",
                                            )
                                            .size(13.0)
                                            .strong()
                                            .color(pal.text),
                                        );
                                    });
                                });
                        }

                        ui.add_space(12.0);

                        // 1. FFmpeg
                        render_mandatory_tool_card(
                            ui,
                            pal,
                            "FFmpeg",
                            "Mesin pemotong video, penggabung audio-video, rasio 9:16, & render GPU",
                            &self.assets.tool_ffmpeg,
                            ffmpeg_found,
                            ffmpeg_ver.as_deref(),
                            installing_ffmpeg,
                            &self.ffmpeg_install_status,
                            self.ffmpeg_install_percent,
                            self.ffmpeg_install_error.as_deref(),
                            &mut trigger_ffmpeg,
                            &mut picked_custom_ffmpeg,
                        );

                        ui.add_space(8.0);

                        // 2. yt-dlp
                        render_mandatory_tool_card(
                            ui,
                            pal,
                            "yt-dlp",
                            "Pengambil metadata, daftar format, subtitle, & stream YouTube",
                            &self.assets.tool_ytdlp,
                            ytdlp_found,
                            ytdlp_ver.as_deref(),
                            updating_ytdlp,
                            &self.ytdlp_update_status,
                            self.ytdlp_update_percent,
                            self.ytdlp_update_error.as_deref(),
                            &mut trigger_ytdlp,
                            &mut picked_custom_ytdlp,
                        );

                        ui.add_space(8.0);

                        // 3. Deno
                        render_mandatory_tool_card(
                            ui,
                            pal,
                            "Deno",
                            "Runtime JavaScript wajib untuk memproses halaman YouTube terbaru",
                            &self.assets.tool_deno,
                            deno_found,
                            deno_ver.as_deref(),
                            installing_deno,
                            &self.deno_install_status,
                            self.deno_install_percent,
                            self.deno_install_error.as_deref(),
                            &mut trigger_deno,
                            &mut picked_custom_deno,
                        );

                        ui.add_space(12.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add(secondary_button("Cek Ulang Alat", pal).min_size(Vec2::new(124.0, 32.0)))
                                .clicked()
                            {
                                trigger_recheck = true;
                            }
                            if ui
                                .add(secondary_button("Pengaturan Alat", pal).min_size(Vec2::new(132.0, 32.0)))
                                .clicked()
                            {
                                trigger_open_settings = true;
                            }
                        });

                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(
                                "Pemasangan otomatis menyimpan alat secara lokal di folder data Clipper tanpa mengubah sistem Windows. Aplikasi otomatis terbuka begitu ketiganya terpasang.",
                            )
                            .size(11.5)
                            .color(pal.micro),
                        );
                    });
                });
            });
        });

        if trigger_install_all {
            self.start_install_all_required_tools(ctx);
        }
        if trigger_ffmpeg {
            self.start_install_ffmpeg(ctx);
        }
        if trigger_ytdlp {
            self.start_update_ytdlp(ctx);
        }
        if trigger_deno {
            self.start_install_deno(ctx);
        }

        let mut redetect = trigger_recheck;
        if let Some(p) = picked_custom_ffmpeg {
            self.config.custom_ffmpeg = Some(p);
            self.config.save();
            redetect = true;
        }
        if let Some(p) = picked_custom_ytdlp {
            self.config.custom_ytdlp = Some(p);
            self.config.save();
            redetect = true;
        }
        if let Some(p) = picked_custom_deno {
            self.config.custom_deno = Some(p);
            self.config.save();
            redetect = true;
        }
        if redetect {
            self.tools = ToolsState::detect(&self.config);
            self.start_probe_gpu_encoders(ctx);
        }
        if trigger_open_settings {
            self.open_settings_at(SettingsTab::Tools);
        }
    }

    fn render_home_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &Palette) {
        self.render_hero_preview_card(ui, ctx, pal);
        ui.add_space(12.0);
        self.render_clips_board_card(ui, ctx, pal);
    }

    fn render_hero_preview_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &Palette) {
        card_frame(pal).show(ui, |ui| {
            let total_w = ui.available_width();
            let preview_w = 284.0_f32;
            let gap = 22.0_f32;
            let left_w = (total_w - preview_w - gap).max(400.0);
            let downloading = self.is_downloading();

            ui.horizontal_top(|ui| {
                // LEFT COLUMN: Hero Title + URL Bar + Filter Pill Row
                ui.allocate_ui_with_layout(
                    Vec2::new(left_w, 224.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.label(
                            RichText::new("Buat Potongan")
                                .size(12.0)
                                .color(pal.muted),
                        );
                        ui.add_space(2.0);

                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            ui.label(
                                RichText::new("Potong momen ")
                                    .size(26.0)
                                    .strong()
                                    .color(pal.text),
                            );
                            ui.label(
                                RichText::new("terbaik YouTube.")
                                    .size(26.0)
                                    .strong()
                                    .color(pal.accent),
                            );
                        });

                        ui.add_space(10.0);

                        // Unified URL input + Tempel + File Lokal + Lime CTA
                        let mut submit = false;
                        ui.horizontal(|ui| {
                            let cta_w = 116.0;
                            let local_w = 78.0;
                            let paste_w = 82.0;
                            let spacing = 8.0;
                            let input_w =
                                (left_w - cta_w - local_w - paste_w - spacing * 3.0).max(120.0);

                            egui::Frame::new()
                                .fill(pal.input_bg)
                                .stroke(Stroke::new(1.0_f32, pal.control_border))
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::symmetric(10, 8))
                                .show(ui, |ui| {
                                    ui.set_width(input_w - 20.0);
                                    ui.horizontal(|ui| {
                                        ui.add(icon_image(
                                            &self.assets.ic_link,
                                            15.0,
                                            Some(pal.micro),
                                        ));
                                        let resp = ui.add_enabled(
                                            !self.fetching_info && !downloading,
                                            egui::TextEdit::singleline(&mut self.url_input)
                                                .frame(false)
                                                .desired_width((input_w - 46.0).max(80.0))
                                                .hint_text("Link YouTube / Playlist / seret video lokal..."),
                                        );
                                        if resp.lost_focus()
                                            && ui.input(|i| i.key_pressed(egui::Key::Enter))
                                        {
                                            submit = true;
                                        }
                                    });
                                });

                            if ui
                                .add_enabled(
                                    !self.fetching_info && !downloading,
                                    secondary_icon_button(&self.assets.ic_paste, "Tempel", pal)
                                        .min_size(Vec2::new(paste_w, 38.0)),
                                )
                                .on_hover_text("Tempel link YouTube / playlist dari clipboard")
                                .clicked()
                            {
                                self.paste_and_fetch(ctx);
                            }

                            if ui
                                .add_enabled(
                                    !self.fetching_info && !downloading,
                                    secondary_icon_button(&self.assets.ic_folder, "Lokal", pal)
                                        .min_size(Vec2::new(local_w, 38.0)),
                                )
                                .on_hover_text("Buka file video/audio lokal dari PC (atau Drag & Drop file ke jendela)")
                                .clicked()
                            {
                                if let Some(file) = rfd::FileDialog::new()
                                    .add_filter(
                                        "Video & Audio",
                                        &[
                                            "mp4", "mkv", "mov", "webm", "avi", "m4v", "mp3", "m4a",
                                            "wav", "flv",
                                        ],
                                    )
                                    .pick_file()
                                {
                                    self.start_probe_local_video(ctx, file);
                                }
                            }

                            let btn_text = if self.fetching_info {
                                "Memuat..."
                            } else {
                                "Cek Video"
                            };
                            if ui
                                .add_enabled(
                                    !self.fetching_info
                                        && !downloading
                                        && !self.url_input.trim().is_empty(),
                                    lime_button(btn_text).min_size(Vec2::new(cta_w, 38.0)),
                                )
                                .clicked()
                            {
                                submit = true;
                            }
                        });

                        if submit && !self.url_input.trim().is_empty() {
                            self.start_fetch_video(ctx);
                        }

                        ui.add_space(4.0);
                        if let Some(err) = &self.fetch_error {
                            ui.label(RichText::new(err).size(11.5).color(STATUS_RED));
                        } else {
                            ui.label(
                                RichText::new(
                                    "Tempel link YouTube/playlist, klik Lokal, atau seret file video langsung ke aplikasi.",
                                )
                                .size(11.5)
                                .color(pal.micro),
                            );
                        }

                        ui.add_space(10.0);

                        // Clean 2-row studio pill controls bar
                        let mut config_changed = false;
                        ui.add_enabled_ui(!downloading, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                self.render_hero_pills_group_a(ui, pal, &mut config_changed);
                            });
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                self.render_hero_pills_group_b(ui, ctx, pal, &mut config_changed);
                            });
                        });

                        if config_changed {
                            self.config.save();
                        }
                    },
                );

                ui.add_space(gap - 8.0);

                // RIGHT COLUMN: YOUTUBE PREVIEW + LIVE CLIP PLAYER
                ui.vertical(|ui| {
                    ui.set_width(preview_w);
                    ui.set_max_width(preview_w);

                    let snap = self.preview_player.snapshot();
                    let player_active = self.preview_player.is_active();
                    let show_live_tex = self.preview_video_tex.is_some()
                        && (player_active || matches!(snap.state, PlaybackState::Ended));

                    ui.horizontal(|ui| {
                        let preview_title = match self.video.as_ref().map(|v| &v.source) {
                            Some(VideoSource::LocalFile(_)) => "PREVIEW FILE LOKAL",
                            _ => "YOUTUBE PREVIEW",
                        };
                        ui.label(
                            RichText::new(preview_title)
                                .size(10.5)
                                .color(pal.micro),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let (status_txt, status_col) = if self.fetching_info {
                                ("MEMUAT...".to_string(), STATUS_AMBER)
                            } else {
                                match &snap.state {
                                    PlaybackState::Buffering => {
                                        ("MEMUAT PREVIEW...".to_string(), STATUS_AMBER)
                                    }
                                    PlaybackState::Playing => (
                                        format!("▶ MEMUTAR · {}", format_timestamp(snap.position_sec)),
                                        pal.accent,
                                    ),
                                    PlaybackState::Paused => (
                                        format!("⏸ DIJEDA · {}", format_timestamp(snap.position_sec)),
                                        STATUS_AMBER,
                                    ),
                                    PlaybackState::Ended if show_live_tex => (
                                        format!("SELESAI · {}", format_timestamp(snap.end_sec)),
                                        pal.accent,
                                    ),
                                    PlaybackState::Error(_) => {
                                        ("ERROR PREVIEW".to_string(), STATUS_RED)
                                    }
                                    _ => {
                                        if let (Some((handle, sec)), Some(v)) =
                                            (self.scrub_preview, &self.video)
                                        {
                                            if v.storyboard.is_some() {
                                                let prefix = match handle {
                                                    ScrubHandle::Start => "PREVIEW MULAI",
                                                    ScrubHandle::End => "PREVIEW SELESAI",
                                                };
                                                (
                                                    format!("{prefix} · {}", format_timestamp(sec)),
                                                    pal.accent,
                                                )
                                            } else {
                                                ("SIAP DIPOTONG".to_string(), pal.accent)
                                            }
                                        } else if self.video.is_some() {
                                            ("SIAP DIPOTONG".to_string(), pal.accent)
                                        } else {
                                            ("MENUNGGU LINK".to_string(), pal.micro)
                                        }
                                    }
                                }
                            };
                            ui.label(RichText::new(status_txt).size(10.5).color(status_col));
                        });
                    });

                    ui.add_space(6.0);

                    let box_size = Vec2::new(preview_w, 158.0);
                    let (box_rect, box_resp) =
                        ui.allocate_exact_size(box_size, Sense::click());
                    ui.painter().rect(
                        box_rect,
                        CornerRadius::same(10),
                        pal.input_bg,
                        Stroke::new(1.0_f32, pal.control_border),
                        egui::StrokeKind::Inside,
                    );

                    if self.fetching_info {
                        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(box_rect), |ui| {
                            ui.centered_and_justified(|ui| {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.label(
                                        RichText::new("Mengambil info video...")
                                            .size(12.0)
                                            .color(pal.muted),
                                    );
                                });
                            });
                        });
                    } else if let Some(video) = self.video.clone() {
                        let ratios = self.config.effective_ratios();
                        let active_ratio = if self.config.quality == QualityPreset::AudioMp3 {
                            AspectRatioMode::Original
                        } else if ratios.contains(&self.config.aspect_ratio) {
                            self.config.aspect_ratio
                        } else {
                            ratios[0]
                        };

                        let inner_rect = box_rect.shrink(1.0);
                        let mut rendered_live = false;
                        if show_live_tex {
                            if let Some(live_tex) = &self.preview_video_tex {
                                let full_uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
                                render_ratio_framed_preview(
                                    ui.painter(),
                                    inner_rect,
                                    live_tex,
                                    full_uv,
                                    active_ratio,
                                    self.thumbnail_layout,
                                    self.podcast_preview_focus,
                                    self.config.webcam_corner,
                                    self.thumbnail_webcam_uv,
                                    pal,
                                );
                                let badge_label = match snap.state {
                                    PlaybackState::Playing => "LIVE",
                                    PlaybackState::Paused => "JEDA",
                                    _ => "CLIP",
                                };
                                draw_overlay_badge(
                                    ui.painter(),
                                    Pos2::new(box_rect.left() + 8.0, box_rect.top() + 8.0),
                                    Align2::LEFT_TOP,
                                    badge_label,
                                    pal.accent,
                                    pal.accent_text,
                                );
                                draw_overlay_badge(
                                    ui.painter(),
                                    Pos2::new(box_rect.right() - 8.0, box_rect.bottom() - 8.0),
                                    Align2::RIGHT_BOTTOM,
                                    &format_timestamp(snap.position_sec),
                                    Color32::from_rgba_unmultiplied(11, 12, 14, 220),
                                    Color32::WHITE,
                                );
                                rendered_live = true;
                            }
                        }

                        let scrub_frame = if rendered_live {
                            None
                        } else {
                            self.scrub_preview.and_then(|(handle, sec)| {
                                video
                                    .storyboard
                                    .as_ref()
                                    .and_then(|sb| sb.lookup_frame(sec).map(|f| (handle, sec, sb, f)))
                            })
                        };

                        let mut rendered_scrub = false;
                        if !rendered_live {
                            if let Some((handle, sec, sb, frame)) = scrub_frame {
                                if let Some(sheet_tex) =
                                    self.storyboard_sheets.get(&frame.fragment_index)
                                {
                                    let sheet_sz = sheet_tex.size_vec2();
                                    let tw = (sb.tile_width as f32).max(1.0);
                                    let th = (sb.tile_height as f32).max(1.0);
                                    let actual_rows = (sheet_sz.y / th).floor().max(1.0) as u32;
                                    let clamped_row = frame.row.min(actual_rows.saturating_sub(1));

                                    let u0 = ((frame.col as f32) * tw / sheet_sz.x).clamp(0.0, 1.0);
                                    let v0 = ((clamped_row as f32) * th / sheet_sz.y)
                                        .clamp(0.0, 1.0);
                                    let u1 = (((frame.col + 1) as f32) * tw / sheet_sz.x)
                                        .clamp(u0, 1.0);
                                    let v1 = (((clamped_row + 1) as f32) * th / sheet_sz.y)
                                        .clamp(v0, 1.0);
                                    let uv = Rect::from_min_max(
                                        Pos2::new(u0, v0),
                                        Pos2::new(u1, v1),
                                    );

                                    let tile_layout = self
                                        .storyboard_layouts
                                        .get(&frame.fragment_index)
                                        .and_then(|vec| {
                                            let idx =
                                                (clamped_row * sb.columns + frame.col) as usize;
                                            vec.get(idx).copied()
                                        })
                                        .unwrap_or(self.thumbnail_layout);

                                    let tile_cam_uv = self
                                        .storyboard_sheet_webcam_uv
                                        .get(&frame.fragment_index)
                                        .copied()
                                        .unwrap_or(self.thumbnail_webcam_uv);

                                    render_ratio_framed_preview(
                                        ui.painter(),
                                        inner_rect,
                                        sheet_tex,
                                        uv,
                                        active_ratio,
                                        tile_layout,
                                        self.podcast_preview_focus,
                                        self.config.webcam_corner,
                                        tile_cam_uv,
                                        pal,
                                    );

                                    let handle_tag = match handle {
                                        ScrubHandle::Start => "MULAI",
                                        ScrubHandle::End => "SELESAI",
                                    };
                                    draw_overlay_badge(
                                        ui.painter(),
                                        Pos2::new(box_rect.left() + 8.0, box_rect.top() + 8.0),
                                        Align2::LEFT_TOP,
                                        handle_tag,
                                        pal.accent,
                                        pal.accent_text,
                                    );
                                    draw_overlay_badge(
                                        ui.painter(),
                                        Pos2::new(box_rect.right() - 8.0, box_rect.bottom() - 8.0),
                                        Align2::RIGHT_BOTTOM,
                                        &format_timestamp(sec),
                                        Color32::from_rgba_unmultiplied(11, 12, 14, 220),
                                        Color32::WHITE,
                                    );
                                    rendered_scrub = true;
                                }
                            }

                            if !rendered_scrub {
                                if let Some(tex) = &self.thumbnail_tex {
                                    let full_uv = Rect::from_min_max(
                                        Pos2::ZERO,
                                        Pos2::new(1.0, 1.0),
                                    );
                                    render_ratio_framed_preview(
                                        ui.painter(),
                                        inner_rect,
                                        tex,
                                        full_uv,
                                        active_ratio,
                                        self.thumbnail_layout,
                                        self.podcast_preview_focus,
                                        self.config.webcam_corner,
                                        self.thumbnail_webcam_uv,
                                        pal,
                                    );
                                }

                                if let Some(max_h) = video.available_heights.first() {
                                    draw_overlay_badge(
                                        ui.painter(),
                                        Pos2::new(box_rect.left() + 8.0, box_rect.top() + 8.0),
                                        Align2::LEFT_TOP,
                                        &format!("{max_h}p"),
                                        pal.accent,
                                        pal.accent_text,
                                    );
                                }
                                if self.config.quality != QualityPreset::AudioMp3 && ratios.len() > 1
                                {
                                    let pos = ratios
                                        .iter()
                                        .position(|&r| r == active_ratio)
                                        .unwrap_or(0);
                                    draw_overlay_badge(
                                        ui.painter(),
                                        Pos2::new(box_rect.right() - 8.0, box_rect.top() + 8.0),
                                        Align2::RIGHT_TOP,
                                        &format!("{}/{}: {}", pos + 1, ratios.len(), active_ratio.file_tag()),
                                        Color32::from_rgba_unmultiplied(11, 12, 14, 225),
                                        pal.accent,
                                    );
                                }
                                if video.duration > 0.0 {
                                    draw_overlay_badge(
                                        ui.painter(),
                                        Pos2::new(box_rect.right() - 8.0, box_rect.bottom() - 8.0),
                                        Align2::RIGHT_BOTTOM,
                                        &format_timestamp(video.duration),
                                        Color32::from_rgba_unmultiplied(11, 12, 14, 215),
                                        Color32::WHITE,
                                    );
                                }
                                if scrub_frame.is_some() {
                                    draw_overlay_badge(
                                        ui.painter(),
                                        Pos2::new(box_rect.left() + 8.0, box_rect.bottom() - 8.0),
                                        Align2::LEFT_BOTTOM,
                                        "Memuat frame...",
                                        Color32::from_rgba_unmultiplied(11, 12, 14, 215),
                                        pal.accent,
                                    );
                                }
                            }
                        }

                        if snap.state == PlaybackState::Buffering {
                            let pill_rect = Rect::from_center_size(
                                box_rect.center(),
                                Vec2::new(166.0, 30.0),
                            );
                            ui.painter().rect_filled(
                                pill_rect,
                                CornerRadius::same(8),
                                Color32::from_rgba_unmultiplied(11, 12, 14, 220),
                            );
                            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(pill_rect), |ui| {
                                ui.centered_and_justified(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.spinner();
                                        ui.label(
                                            RichText::new("Menyiapkan preview...")
                                                .size(11.0)
                                                .color(pal.text),
                                        );
                                    });
                                });
                            });
                        }

                        if player_active {
                            if box_resp
                                .on_hover_text("Klik untuk jeda / lanjutkan preview (Spasi)")
                                .clicked()
                            {
                                self.toggle_preview_playback(ctx);
                            }
                        } else if self.scrub_preview.is_some() {
                            let reset_resp = box_resp
                                .on_hover_text("Klik untuk kembali ke thumbnail utama");
                            if reset_resp.clicked() {
                                self.scrub_preview = None;
                            }
                        } else if active_ratio == AspectRatioMode::GamingWebcam {
                            let game_resp = box_resp.on_hover_text(
                                "Klik untuk ganti mode webcam: Auto Wajah / Kiri Atas / Kanan Atas / Kiri Bawah / Kanan Bawah",
                            );
                            if game_resp.clicked() {
                                let cur = WebcamCorner::ALL
                                    .iter()
                                    .position(|&c| c == self.config.webcam_corner)
                                    .unwrap_or(0);
                                self.config.webcam_corner =
                                    WebcamCorner::ALL[(cur + 1) % WebcamCorner::ALL.len()];
                                self.config.save();
                            }
                        } else if active_ratio == AspectRatioMode::PodcastAutoSpeaker {
                            let pod_resp = box_resp.on_hover_text(
                                "Klik untuk ganti preview fokus: Auto / Tengah / Kiri / Kanan",
                            );
                            if pod_resp.clicked() {
                                self.podcast_preview_focus =
                                    (self.podcast_preview_focus + 1) % 4;
                            }
                        } else if ratios.len() > 1 {
                            let multi_resp = box_resp.on_hover_text(
                                "Klik untuk berganti preview antar rasio yang dipilih",
                            );
                            if multi_resp.clicked() {
                                let cur = ratios
                                    .iter()
                                    .position(|&r| r == active_ratio)
                                    .unwrap_or(0);
                                self.config.aspect_ratio = ratios[(cur + 1) % ratios.len()];
                                self.config.save();
                            }
                        }

                        // Compact 2-row clip player bar
                        let can_play = self.tools.ffmpeg.found
                            && self.time_input_error.is_none()
                            && match &video.source {
                                VideoSource::LocalFile(_) => true,
                                VideoSource::YouTube(_) => video.preview_stream.is_some(),
                            };
                        if let Some((range_s, range_e)) = self.active_preview_range() {
                            ui.add_space(5.0);
                            let cur_pos = if player_active || matches!(snap.state, PlaybackState::Ended)
                            {
                                snap.position_sec.clamp(range_s, range_e)
                            } else {
                                range_s
                            };
                            let span = (range_e - range_s).max(0.5);
                            let frac = ((cur_pos - range_s) / span).clamp(0.0, 1.0) as f32;

                            // Row 1: seek bar + range timestamps
                            ui.horizontal(|ui| {
                                let time_txt = format!(
                                    "{} / {}",
                                    format_timestamp(cur_pos),
                                    format_timestamp(range_e)
                                );
                                let seek_w = (preview_w - 86.0).max(90.0);
                                let (seek_rect, seek_resp) = ui.allocate_exact_size(
                                    Vec2::new(seek_w, 12.0),
                                    Sense::click(),
                                );
                                let track_r = Rect::from_min_max(
                                    Pos2::new(seek_rect.left(), seek_rect.center().y - 2.0),
                                    Pos2::new(seek_rect.right(), seek_rect.center().y + 2.0),
                                );
                                ui.painter().rect_filled(
                                    track_r,
                                    CornerRadius::same(2),
                                    pal.control,
                                );
                                let fill_r = Rect::from_min_max(
                                    track_r.min,
                                    Pos2::new(
                                        track_r.left() + track_r.width() * frac,
                                        track_r.max.y,
                                    ),
                                );
                                ui.painter()
                                    .rect_filled(fill_r, CornerRadius::same(2), pal.accent);
                                ui.painter().circle_filled(
                                    Pos2::new(fill_r.max.x, track_r.center().y),
                                    4.0,
                                    Color32::WHITE,
                                );
                                if can_play && seek_resp.clicked() {
                                    if let Some(pos) = seek_resp.interact_pointer_pos() {
                                        let click_frac = ((pos.x - track_r.left())
                                            / track_r.width().max(1.0))
                                        .clamp(0.0, 1.0)
                                            as f64;
                                        let seek_sec = range_s + click_frac * span;
                                        self.start_preview_playback(ctx, Some(seek_sec));
                                    }
                                }
                                seek_resp.on_hover_text("Klik untuk lompat ke posisi ini");

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(time_txt)
                                            .monospace()
                                            .size(10.0)
                                            .color(pal.muted),
                                    );
                                });
                            });

                            ui.add_space(3.0);
                            // Row 2: symbol-only transport buttons
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 5.0;
                                let is_playing = matches!(snap.state, PlaybackState::Playing);
                                let is_buf = matches!(snap.state, PlaybackState::Buffering);
                                ui.add_enabled_ui(can_play, |ui| {
                                    if is_buf {
                                        ui.spinner();
                                    } else if vector_icon_button(
                                        ui,
                                        if is_playing {
                                            MediaIcon::Pause
                                        } else {
                                            MediaIcon::Play
                                        },
                                        Vec2::new(30.0, 24.0),
                                        false,
                                        true,
                                        pal,
                                    )
                                    .on_hover_text(if is_playing {
                                        "Jeda preview (Spasi)"
                                    } else {
                                        "Putar / lanjut clip terpilih (Spasi)"
                                    })
                                    .clicked()
                                    {
                                        self.toggle_preview_playback(ctx);
                                    }
                                });

                                ui.add_enabled_ui(player_active, |ui| {
                                    if vector_icon_button(
                                        ui,
                                        MediaIcon::Stop,
                                        Vec2::new(26.0, 24.0),
                                        false,
                                        false,
                                        pal,
                                    )
                                    .on_hover_text("Hentikan preview")
                                    .clicked()
                                    {
                                        self.stop_preview_playback();
                                    }
                                });

                                if vector_icon_button(
                                    ui,
                                    if self.preview_muted {
                                        MediaIcon::VolumeOff
                                    } else {
                                        MediaIcon::VolumeOn
                                    },
                                    Vec2::new(26.0, 24.0),
                                    false,
                                    false,
                                    pal,
                                )
                                .on_hover_text(if self.preview_muted {
                                    "Nyalakan audio preview"
                                } else {
                                    "Bisukan audio preview"
                                })
                                .clicked()
                                {
                                    self.preview_muted = !self.preview_muted;
                                    self.preview_player.set_muted(self.preview_muted);
                                }

                                if vector_icon_button(
                                    ui,
                                    MediaIcon::Loop,
                                    Vec2::new(26.0, 24.0),
                                    self.preview_loop,
                                    false,
                                    pal,
                                )
                                .on_hover_text("Ulang otomatis (Loop) saat selesai")
                                .clicked()
                                {
                                    self.preview_loop = !self.preview_loop;
                                }

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if vector_icon_button(
                                        ui,
                                        MediaIcon::Expand,
                                        Vec2::new(26.0, 24.0),
                                        false,
                                        false,
                                        pal,
                                    )
                                    .on_hover_text("Perbesar layar preview player")
                                    .clicked()
                                    {
                                        self.show_expanded_preview_modal = true;
                                    }
                                });
                            });

                            if let PlaybackState::Error(err) = &snap.state {
                                ui.add_space(2.0);
                                ui.label(RichText::new(err).size(10.0).color(STATUS_RED));
                            } else if !self.tools.ffmpeg.found {
                                ui.add_space(2.0);
                                ui.label(
                                    RichText::new("Pasang FFmpeg untuk memutar preview.")
                                        .size(10.0)
                                        .color(pal.micro),
                                );
                            }
                        }
                    } else {
                        // Empty preview state with preview_bg.png backdrop + bottom "+ TEMPEL LINK" button
                        ui.allocate_new_ui(
                            egui::UiBuilder::new().max_rect(box_rect.shrink(1.0)),
                            |ui| {
                                ui.add(
                                    egui::Image::new(&self.assets.preview_bg)
                                        .fit_to_exact_size(box_size - Vec2::splat(2.0))
                                        .corner_radius(CornerRadius::same(9)),
                                );
                            },
                        );
                        let btn_rect = Rect::from_center_size(
                            Pos2::new(box_rect.center().x, box_rect.bottom() - 24.0),
                            Vec2::new(124.0, 26.0),
                        );
                        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(btn_rect), |ui| {
                            ui.centered_and_justified(|ui| {
                                let btn = egui::Button::new(
                                    RichText::new("+ TEMPEL LINK")
                                        .size(11.0)
                                        .strong()
                                        .color(pal.text),
                                )
                                .fill(Color32::from_rgba_unmultiplied(15, 17, 21, 225))
                                .stroke(Stroke::new(1.0_f32, pal.control_border))
                                .corner_radius(CornerRadius::same(6));
                                if ui.add(btn).clicked() {
                                    self.paste_and_fetch(ctx);
                                }
                            });
                        });
                    }

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if let Some(video) = &self.video {
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&video.title)
                                            .size(12.0)
                                            .strong()
                                            .color(pal.text),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(&video.title);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&video.uploader)
                                            .size(11.0)
                                            .color(pal.muted),
                                    )
                                    .truncate(),
                                );
                            });
                        } else {
                            ui.label(
                                RichText::new("Menunggu sumber video")
                                    .size(11.5)
                                    .color(pal.micro),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let colors = [
                                    if self.tools.deno.found {
                                        STATUS_GREEN
                                    } else {
                                        STATUS_AMBER
                                    },
                                    if self.tools.ffmpeg.found {
                                        STATUS_GREEN
                                    } else {
                                        STATUS_RED
                                    },
                                    if self.tools.ytdlp.found && !self.tools.ytdlp_outdated {
                                        STATUS_GREEN
                                    } else {
                                        STATUS_AMBER
                                    },
                                ];
                                for c in colors {
                                    let (r, _) = ui.allocate_exact_size(
                                        Vec2::new(8.0, 8.0),
                                        Sense::hover(),
                                    );
                                    ui.painter().circle_filled(r.center(), 3.2, c);
                                }
                            });
                        }
                    });
                });
            });
        });
    }

    fn render_clips_board_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &Palette) {
        card_frame(pal).show(ui, |ui| {
            let downloading = self.is_downloading();

            // Board header row (title left with reserved width, primary action right)
            let video_meta = self
                .video
                .as_ref()
                .map(|v| (v.duration, v.chapters.len(), !v.heatmap.is_empty()));

            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if let Some((raw_dur, _, _)) = video_meta {
                        let _ = raw_dur;
                        if downloading {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("× Batal").color(Color32::WHITE).strong(),
                                    )
                                    .fill(STATUS_RED)
                                    .corner_radius(CornerRadius::same(8))
                                    .min_size(Vec2::new(96.0, 34.0)),
                                )
                                .clicked()
                            {
                                if let Some(tx) = self.cancel_tx.take() {
                                    let _ = tx.send(());
                                }
                            }
                        } else {
                            let is_local = self
                                .video
                                .as_ref()
                                .is_some_and(|v| matches!(v.source, VideoSource::LocalFile(_)));
                            let ready = self.tools.ffmpeg.found
                                && (is_local || self.tools.ytdlp.found)
                                && self.time_input_error.is_none();
                            let ratio_count = if self.config.quality == QualityPreset::AudioMp3 {
                                1
                            } else {
                                self.config.effective_ratios().len()
                            };
                            let ratio_tag = if ratio_count > 1 {
                                format!(" ({ratio_count} Rasio)")
                            } else {
                                String::new()
                            };
                            let dl_label = match (self.ui_mode, is_local) {
                                (UiMode::Clips, true) => {
                                    format!("Potong {} Part{ratio_tag}", self.clips.len())
                                }
                                (UiMode::Clips, false) => {
                                    format!("Download {} Part{ratio_tag}", self.clips.len())
                                }
                                (UiMode::FullVideo, true) => {
                                    format!("Render Video Lokal{ratio_tag}")
                                }
                                (UiMode::FullVideo, false) => {
                                    format!("Download Full Video{ratio_tag}")
                                }
                            };
                            if ui
                                .add_enabled(
                                    ready,
                                    lime_icon_button(&self.assets.ic_download, &dl_label)
                                        .min_size(Vec2::new(146.0, 34.0)),
                                )
                                .clicked()
                            {
                                self.start_download(ctx);
                            }
                        }
                    } else if ui
                        .add_enabled(
                            !self.fetching_info,
                            secondary_button("Sesi Baru", pal).min_size(Vec2::new(92.0, 32.0)),
                        )
                        .clicked()
                    {
                        self.reset_session();
                    }

                    let rem_w = ui.available_width().max(120.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(rem_w, 38.0),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            let micro_text = if downloading {
                                "DAFTAR POTONGAN  ·  SEDANG MENGUNDUH".to_string()
                            } else if self.video.is_some() {
                                match self.ui_mode {
                                    UiMode::Clips => {
                                        format!("DAFTAR POTONGAN  ·  {} PART SIAP", self.clips.len())
                                    }
                                    UiMode::FullVideo => "MODE PENUH  ·  SIAP DIUNDUH".to_string(),
                                }
                            } else {
                                "DAFTAR POTONGAN  ·  MENUNGGU".to_string()
                            };
                            ui.add(
                                egui::Label::new(RichText::new(micro_text).size(10.5).color(pal.micro))
                                    .truncate(),
                            );
                            ui.label(
                                RichText::new("Daftar Potongan")
                                    .size(18.0)
                                    .strong()
                                    .color(pal.text),
                            );
                        },
                    );
                });
            });

            // Secondary board action toolbar (wrapped cleanly, never overlaps header title)
            if let Some((raw_dur, chapter_count, has_heatmap)) = video_meta {
                if !downloading {
                    let total_dur = if raw_dur > 1.0 { raw_dur } else { 60.0 };
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                        if self.ui_mode == UiMode::Clips {
                            if ui
                                .add(secondary_button("+ Part", pal).min_size(Vec2::new(72.0, 30.0)))
                                .clicked()
                            {
                                self.add_new_clip(total_dur, None, None);
                            }

                            if has_heatmap {
                                let mut viral_choice: Option<(usize, f64)> = None;
                                egui::Frame::new()
                                    .fill(pal.control)
                                    .stroke(Stroke::new(
                                        1.0_f32,
                                        Color32::from_rgba_unmultiplied(
                                            pal.accent.r(),
                                            pal.accent.g(),
                                            pal.accent.b(),
                                            120,
                                        ),
                                    ))
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(Margin::symmetric(8, 2))
                                    .show(ui, |ui| {
                                        ui.set_height(26.0);
                                        ui.menu_button(
                                            RichText::new("Momen Viral")
                                                .color(pal.accent)
                                                .strong(),
                                            |ui| {
                                                ui.set_min_width(210.0);
                                                for (n, secs, lbl) in [
                                                    (3_usize, 30.0_f64, "Top 3 Momen Viral (30 dtk)"),
                                                    (5, 30.0, "Top 5 Momen Viral (30 dtk)"),
                                                    (3, 60.0, "Top 3 Momen Viral (60 dtk)"),
                                                    (5, 60.0, "Top 5 Momen Viral (60 dtk)"),
                                                ] {
                                                    if ui.button(lbl).clicked() {
                                                        viral_choice = Some((n, secs));
                                                        ui.close_menu();
                                                    }
                                                }
                                            },
                                        );
                                    });
                                if let Some((n, secs)) = viral_choice {
                                    if let Some(v) = &self.video {
                                        let viral = extract_viral_moments(
                                            &v.heatmap, total_dur, n, secs,
                                        );
                                        if !viral.is_empty() {
                                            self.stop_preview_playback();
                                            self.clips = viral;
                                            self.selected_clip_idx = 0;
                                            self.sync_inputs_from_selected_clip();
                                        }
                                    }
                                }
                            }

                            let has_chapters = chapter_count > 0;
                            let mut picked_split: Option<f64> = None;
                            let mut convert_chapters = false;

                            egui::Frame::new()
                                .fill(pal.control)
                                .stroke(Stroke::new(1.0_f32, pal.control_border))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(8, 2))
                                .show(ui, |ui| {
                                    ui.set_height(26.0);
                                    ui.spacing_mut().item_spacing.x = 5.0;
                                    ui.add(icon_image(
                                        &self.assets.ic_split,
                                        14.0,
                                        Some(pal.text),
                                    ));
                                    ui.menu_button(
                                        RichText::new("Bagi Otomatis").color(pal.text),
                                        |ui| {
                                            ui.set_min_width(195.0);
                                            for (secs, label) in [
                                                (30.0_f64, "Tiap 30 detik"),
                                                (60.0_f64, "Tiap 1 menit"),
                                                (120.0_f64, "Tiap 2 menit"),
                                                (180.0_f64, "Tiap 3 menit"),
                                                (300.0_f64, "Tiap 5 menit"),
                                                (600.0_f64, "Tiap 10 menit"),
                                            ] {
                                                let est = ((total_dur / secs).ceil() as usize)
                                                    .clamp(1, 60);
                                                if ui
                                                    .button(format!("{label} ({est} part)"))
                                                    .clicked()
                                                {
                                                    picked_split = Some(secs);
                                                    ui.close_menu();
                                                }
                                            }
                                            if has_chapters {
                                                ui.separator();
                                                if ui
                                                    .button(format!(
                                                        "Jadikan Semua Chapter ({chapter_count} part)"
                                                    ))
                                                    .clicked()
                                                {
                                                    convert_chapters = true;
                                                    ui.close_menu();
                                                }
                                            }
                                        },
                                    );
                                });

                            if let Some(secs) = picked_split {
                                let generated = generate_auto_split_parts(total_dur, secs);
                                if !generated.is_empty() {
                                    self.stop_preview_playback();
                                    self.clips = generated;
                                    self.selected_clip_idx = 0;
                                    self.sync_inputs_from_selected_clip();
                                }
                            }
                            if convert_chapters {
                                self.stop_preview_playback();
                                self.apply_all_chapters_as_parts();
                            }
                        }

                        if ui
                            .add_enabled(
                                !self.clips.is_empty(),
                                secondary_button("Simpan Draft", pal).min_size(Vec2::new(96.0, 30.0)),
                            )
                            .on_hover_text("Simpan sesi pemotongan ini ke tab Proyek agar bisa dilanjutkan kapan saja")
                            .clicked()
                        {
                            if self.upsert_current_draft_project(true).is_some() {
                                self.project_feedback = Some((
                                    true,
                                    "Sesi disimpan sebagai Draft di tab Proyek.".to_string(),
                                ));
                            }
                        }

                        if ui
                            .add_enabled(
                                self.time_input_error.is_none(),
                                secondary_button("+ Antrean", pal).min_size(Vec2::new(86.0, 30.0)),
                            )
                            .on_hover_text("Tambahkan video & part ini ke daftar Antrean")
                            .clicked()
                        {
                            self.enqueue_current_video();
                            self.active_tab = ActiveTab::Queue;
                        }

                        if ui
                            .add(
                                secondary_icon_button(&self.assets.ic_folder, "Folder", pal)
                                    .min_size(Vec2::new(82.0, 30.0)),
                            )
                            .on_hover_text("Buka folder hasil")
                            .clicked()
                        {
                            open_folder_in_explorer(&self.config.download_dir);
                        }
                    });
                }
            }

            // Clean full-width render estimate strip directly underneath the header (never collides with buttons)
            if let Some(video) = &self.video {
                if !downloading {
                    let is_full = self.ui_mode == UiMode::FullVideo;
                    let is_audio = self.config.quality == QualityPreset::AudioMp3;
                    let (total_media_secs, part_count) = if is_full {
                        (video.duration.max(0.0), 1)
                    } else {
                        let sum: f64 = self
                            .clips
                            .iter()
                            .map(|c| (c.end_sec - c.start_sec).max(0.0))
                            .sum();
                        (sum, self.clips.len().max(1))
                    };
                    let ratios = if is_audio {
                        vec![AspectRatioMode::Original]
                    } else {
                        self.config.effective_ratios()
                    };
                    let enc = self.active_encoder();
                    let any_vert = !is_audio && ratios.iter().any(|r| r.is_vertical());
                    let uses_ai = !is_audio
                        && self.config.subtitle_mode == SubtitleMode::CapCutAutoCaption
                        && self.tools.whisper_ready();
                    let (min_s, max_s) = estimate_multi_ratio_render_secs(
                        total_media_secs,
                        part_count,
                        ratios.len(),
                        self.config.precise_cut,
                        enc.is_gpu(),
                        is_audio,
                        is_full,
                        any_vert,
                        uses_ai,
                    );
                    let range_txt = format_duration_range_id(min_s, max_s);
                    let ratio_desc = if ratios.len() > 1 {
                        format!(
                            "{} Rasio ({})",
                            ratios.len(),
                            ratios
                                .iter()
                                .map(|r| r.file_tag())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    } else {
                        ratios[0].label().to_string()
                    };
                    let ai_tag = if uses_ai { " · AI Caption" } else { "" };
                    let (prefix, mode_tag) = if is_audio {
                        ("Estimasi proses:", "Audio MP3".to_string())
                    } else if any_vert || ratios.len() > 1 {
                        if enc.is_gpu() {
                            (
                                "Estimasi render:",
                                format!("{ratio_desc}{ai_tag}  ·  {} (GPU)", enc.display_label()),
                            )
                        } else {
                            (
                                "Estimasi render:",
                                format!("{ratio_desc}{ai_tag}  ·  CPU (libx264)"),
                            )
                        }
                    } else if (is_full || !self.config.precise_cut) && !uses_ai {
                        ("Estimasi unduh:", "Mode Cepat (tanpa encode)".to_string())
                    } else if enc.is_gpu() {
                        (
                            "Estimasi render:",
                            format!("{}{ai_tag} (GPU)", enc.display_label()),
                        )
                    } else {
                        ("Estimasi render:", format!("CPU{ai_tag} (libx264)"))
                    };
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(RichText::new(prefix).size(11.5).color(pal.muted));
                        ui.label(
                            RichText::new(&range_txt)
                                .size(11.5)
                                .strong()
                                .color(pal.accent),
                        );
                        ui.label(
                            RichText::new(format!("·  {mode_tag}"))
                                .size(11.5)
                                .color(pal.micro),
                        );
                    });
                }
            }

            ui.add_space(12.0);

            if self.video.is_none() {
                self.render_empty_board(ui, pal);
                return;
            }

            // Active download progress / result banner
            self.render_download_banner(ui, ctx, pal);

            let Some(video) = self.video.clone() else {
                return;
            };

            if self.ui_mode == UiMode::FullVideo {
                egui::Frame::new()
                    .fill(pal.input_bg)
                    .stroke(Stroke::new(1.0_f32, pal.control_border))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(16.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                ui.label(
                                    RichText::new("Mode Full Video Aktif")
                                        .size(14.5)
                                        .strong()
                                        .color(pal.text),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "Seluruh video \"{}\" ({}) akan diunduh dengan kualitas {} ke folder tujuan.",
                                        video.title,
                                        if video.duration > 0.0 {
                                            format_timestamp(video.duration)
                                        } else {
                                            "durasi tidak diketahui".to_string()
                                        },
                                        self.config.quality.label()
                                    ))
                                    .size(12.5)
                                    .color(pal.muted),
                                );
                            });
                        });
                    });
                return;
            }

            if self.clips.is_empty() {
                return;
            }
            if self.selected_clip_idx >= self.clips.len() {
                self.selected_clip_idx = 0;
            }

            let total_dur = if video.duration > 1.0 {
                video.duration
            } else {
                self.clips
                    .iter()
                    .map(|c| c.end_sec)
                    .fold(60.0_f64, f64::max)
            };

            let selected_idx = self.selected_clip_idx;
            let mut start_val = self.clips[selected_idx].start_sec;
            let mut end_val = self.clips[selected_idx].end_sec;

            let viral_recs = if !video.heatmap.is_empty() {
                extract_viral_recommendations(
                    &video.heatmap,
                    total_dur,
                    5,
                    self.viral_clip_duration_secs,
                )
            } else {
                Vec::new()
            };
            let tl_snap = self.preview_player.snapshot();
            let playhead_sec = if self.preview_player.is_active() {
                Some(tl_snap.position_sec)
            } else {
                None
            };
            let can_play = self.tools.ffmpeg.found
                && self.time_input_error.is_none()
                && match &video.source {
                    VideoSource::LocalFile(_) => true,
                    VideoSource::YouTube(_) => video.preview_stream.is_some(),
                };

            // Timeline container
            egui::Frame::new()
                .fill(pal.input_bg)
                .stroke(Stroke::new(1.0_f32, pal.control_border))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    let tl_out = range_timeline(
                        ui,
                        total_dur,
                        &mut start_val,
                        &mut end_val,
                        &self.clips,
                        selected_idx,
                        &video.chapters,
                        &video.heatmap,
                        &viral_recs,
                        playhead_sec,
                        pal,
                    );
                    if let Some(peak_idx) = tl_out.clicked_peak_idx {
                        if let Some(rec) = viral_recs.get(peak_idx) {
                            self.apply_viral_recommendation_to_active_clip(ctx, rec, false);
                        }
                    } else {
                        if tl_out.changed {
                            self.stop_preview_playback();
                            self.clips[selected_idx].start_sec = start_val;
                            self.clips[selected_idx].end_sec = end_val;
                            self.start_text = format_timestamp(start_val);
                            self.end_text = format_timestamp(end_val);
                            self.time_input_error = None;
                        }
                        if let Some((handle, sec)) = tl_out.active_scrub {
                            self.set_scrub_preview(ctx, handle, sec);
                        }
                    }

                    ui.add_space(6.0);

                    // Active clip manual input bar
                    ui.add_enabled_ui(!downloading, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Mulai:").size(12.0).color(pal.muted));
                            if ui.small_button("-5d").clicked() {
                                self.stop_preview_playback();
                                let new_s = (self.clips[selected_idx].start_sec - 5.0).max(0.0);
                                self.clips[selected_idx].start_sec = new_s;
                                self.start_text = format_timestamp(new_s);
                                self.time_input_error = None;
                                self.set_scrub_preview(ctx, ScrubHandle::Start, new_s);
                            }
                            let start_edit = ui.add(
                                egui::TextEdit::singleline(&mut self.start_text)
                                    .desired_width(64.0),
                            );
                            if ui.small_button("+5d").clicked() {
                                self.stop_preview_playback();
                                let max_s = (self.clips[selected_idx].end_sec - 1.0).max(0.0);
                                let new_s =
                                    (self.clips[selected_idx].start_sec + 5.0).min(max_s);
                                self.clips[selected_idx].start_sec = new_s;
                                self.start_text = format_timestamp(new_s);
                                self.time_input_error = None;
                                self.set_scrub_preview(ctx, ScrubHandle::Start, new_s);
                            }

                            ui.add_space(6.0);
                            ui.label(RichText::new("Selesai:").size(12.0).color(pal.muted));
                            if ui.small_button("-5d").clicked() {
                                self.stop_preview_playback();
                                let min_e = self.clips[selected_idx].start_sec + 1.0;
                                let new_e = (self.clips[selected_idx].end_sec - 5.0).max(min_e);
                                self.clips[selected_idx].end_sec = new_e;
                                self.end_text = format_timestamp(new_e);
                                self.time_input_error = None;
                                self.set_scrub_preview(ctx, ScrubHandle::End, new_e);
                            }
                            let end_edit = ui.add(
                                egui::TextEdit::singleline(&mut self.end_text).desired_width(64.0),
                            );
                            if ui.small_button("+5d").clicked() {
                                self.stop_preview_playback();
                                let new_e =
                                    (self.clips[selected_idx].end_sec + 5.0).min(total_dur);
                                self.clips[selected_idx].end_sec = new_e;
                                self.end_text = format_timestamp(new_e);
                                self.time_input_error = None;
                                self.set_scrub_preview(ctx, ScrubHandle::End, new_e);
                            }

                            ui.add_space(6.0);
                            ui.label(RichText::new("Nama Part:").size(12.0).color(pal.muted));
                            let label_edit = ui.add(
                                egui::TextEdit::singleline(&mut self.label_text)
                                    .desired_width(140.0),
                            );

                            if start_edit.changed() || end_edit.changed() || label_edit.changed() {
                                if start_edit.changed() || end_edit.changed() {
                                    self.stop_preview_playback();
                                }
                                self.apply_text_inputs_to_selected_clip();
                                if self.time_input_error.is_none() {
                                    if start_edit.changed() {
                                        let s = self.clips[selected_idx].start_sec;
                                        self.set_scrub_preview(ctx, ScrubHandle::Start, s);
                                    } else if end_edit.changed() {
                                        let e = self.clips[selected_idx].end_sec;
                                        self.set_scrub_preview(ctx, ScrubHandle::End, e);
                                    }
                                }
                            }

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let clip_len = (self.clips[self.selected_clip_idx].end_sec
                                    - self.clips[self.selected_clip_idx].start_sec)
                                    .max(0.0);
                                let tint = Color32::from_rgba_unmultiplied(
                                    pal.accent.r(),
                                    pal.accent.g(),
                                    pal.accent.b(),
                                    28,
                                );
                                egui::Frame::new()
                                    .fill(tint)
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::symmetric(8, 3))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "Durasi: {}",
                                                format_timestamp(clip_len)
                                            ))
                                            .size(11.5)
                                            .strong()
                                            .color(pal.accent),
                                        );
                                    });

                                let play_btn_lbl = match tl_snap.state {
                                    PlaybackState::Playing => "⏸ Jeda",
                                    PlaybackState::Paused => "▶ Lanjut",
                                    PlaybackState::Buffering => "⏳ Muat",
                                    _ => "▶ Play",
                                };
                                let play_btn = egui::Button::new(
                                    RichText::new(play_btn_lbl)
                                        .size(11.5)
                                        .strong()
                                        .color(pal.accent_text),
                                )
                                .fill(pal.accent)
                                .corner_radius(CornerRadius::same(6));
                                if ui
                                    .add_enabled(can_play, play_btn)
                                    .on_hover_text("Putar / jeda preview rentang part aktif (Spasi)")
                                    .clicked()
                                {
                                    self.toggle_preview_playback(ctx);
                                }
                            });
                        });
                    });

                    if let Some(err) = &self.time_input_error {
                        ui.add_space(4.0);
                        ui.label(RichText::new(err).size(12.0).color(STATUS_RED));
                    }
                });

            if !viral_recs.is_empty() {
                ui.add_space(8.0);
                egui::Frame::new()
                    .fill(pal.input_bg)
                    .stroke(Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(
                            pal.accent.r(),
                            pal.accent.g(),
                            pal.accent.b(),
                            70,
                        ),
                    ))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("Rekomendasi Most Replayed")
                                    .size(12.0)
                                    .strong()
                                    .color(pal.accent),
                            );
                            if ui
                                .checkbox(
                                    &mut self.config.auto_position_viral,
                                    RichText::new("Auto-Posisi").size(11.5).color(pal.text),
                                )
                                .on_hover_text(
                                    "Otomatis posisikan Part 1 ke momen #1 paling sering diputar ulang saat link dimuat",
                                )
                                .changed()
                            {
                                self.config.save();
                            }

                            ui.label(RichText::new("Durasi:").size(11.0).color(pal.muted));
                            for secs in [30.0_f64, 60.0, 90.0] {
                                let chosen = (self.viral_clip_duration_secs - secs).abs() < 1.0;
                                if ui
                                    .selectable_label(chosen, format!("{}d", secs as u32))
                                    .clicked()
                                {
                                    self.viral_clip_duration_secs = secs;
                                }
                            }

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui
                                    .add_enabled(
                                        !downloading,
                                        egui::Button::new(
                                            RichText::new("Pakai Semua").size(11.0).color(pal.text),
                                        )
                                        .small(),
                                    )
                                    .on_hover_text(
                                        "Jadikan semua puncak Most Replayed sebagai daftar Part",
                                    )
                                    .clicked()
                                {
                                    let viral = extract_viral_moments(
                                        &video.heatmap,
                                        total_dur,
                                        viral_recs.len(),
                                        self.viral_clip_duration_secs,
                                    );
                                    if !viral.is_empty() {
                                        self.stop_preview_playback();
                                        self.clips = viral;
                                        self.selected_clip_idx = 0;
                                        self.sync_inputs_from_selected_clip();
                                        let first_start = self.clips[0].start_sec;
                                        self.set_scrub_preview(
                                            ctx,
                                            ScrubHandle::Start,
                                            first_start,
                                        );
                                    }
                                }
                            });
                        });

                        ui.add_space(6.0);
                        ui.add_enabled_ui(!downloading, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
                                let cur_clip_start = self.clips[selected_idx].start_sec;
                                let cur_clip_end = self.clips[selected_idx].end_sec;

                                for rec in &viral_recs {
                                    let is_active = (cur_clip_start - rec.start_sec).abs() <= 1.5
                                        && (cur_clip_end - rec.end_sec).abs() <= 1.5;
                                    let pct = (rec.intensity * 100.0).round() as u32;
                                    let chip_bg = if is_active {
                                        Color32::from_rgba_unmultiplied(
                                            pal.accent.r(),
                                            pal.accent.g(),
                                            pal.accent.b(),
                                            26,
                                        )
                                    } else {
                                        pal.control
                                    };
                                    let chip_border = if is_active {
                                        Stroke::new(1.5_f32, pal.accent)
                                    } else {
                                        Stroke::new(1.0_f32, pal.control_border)
                                    };

                                    egui::Frame::new()
                                        .fill(chip_bg)
                                        .stroke(chip_border)
                                        .corner_radius(CornerRadius::same(7))
                                        .inner_margin(Margin::symmetric(8, 4))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 5.0;
                                                let main_lbl = format!(
                                                    "#{} · {}–{} ({pct}%)",
                                                    rec.rank,
                                                    format_timestamp(rec.start_sec),
                                                    format_timestamp(rec.end_sec)
                                                );
                                                let main_btn = egui::Button::new(
                                                    RichText::new(main_lbl).size(11.0).color(
                                                        if is_active {
                                                            pal.accent
                                                        } else {
                                                            pal.text
                                                        },
                                                    ),
                                                )
                                                .frame(false);
                                                if ui
                                                    .add(main_btn)
                                                    .on_hover_text(format!(
                                                        "Puncak replay @ {} · Klik untuk auto-posisi part aktif",
                                                        format_timestamp(rec.peak_sec)
                                                    ))
                                                    .clicked()
                                                {
                                                    self.apply_viral_recommendation_to_active_clip(
                                                        ctx, rec, false,
                                                    );
                                                }

                                                if ui
                                                    .add_enabled(
                                                        can_play,
                                                        egui::Button::new(
                                                            RichText::new("▶")
                                                                .size(10.5)
                                                                .color(pal.accent),
                                                        )
                                                        .small(),
                                                    )
                                                    .on_hover_text(
                                                        "Auto-posisi dan langsung putar preview",
                                                    )
                                                    .clicked()
                                                {
                                                    self.apply_viral_recommendation_to_active_clip(
                                                        ctx, rec, true,
                                                    );
                                                }

                                                if ui
                                                    .small_button("+")
                                                    .on_hover_text(
                                                        "Tambahkan sebagai Part baru di daftar",
                                                    )
                                                    .clicked()
                                                {
                                                    self.stop_preview_playback();
                                                    self.add_new_clip(
                                                        total_dur,
                                                        Some(format!(
                                                            "Momen #{} (Most Replayed)",
                                                            rec.rank
                                                        )),
                                                        Some((rec.start_sec, rec.end_sec)),
                                                    );
                                                    self.set_scrub_preview(
                                                        ctx,
                                                        ScrubHandle::Start,
                                                        rec.start_sec,
                                                    );
                                                }
                                            });
                                        });
                                }
                            });
                        });
                    });
            }

            self.render_ai_viral_section(ui, ctx, pal, total_dur, downloading, can_play);

            ui.add_space(10.0);

            // Responsive multi-column clip cards grid
            let mut delete_idx: Option<usize> = None;
            let mut select_idx: Option<usize> = None;
            let clips_len = self.clips.len();

            let avail_w = ui.available_width().max(260.0);
            let card_gap = 10.0_f32;
            let min_card_w = 270.0_f32;
            let cols = ((avail_w + card_gap) / (min_card_w + card_gap))
                .floor()
                .max(1.0) as usize;
            let card_w =
                ((avail_w - card_gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(200.0);
            let inner_card_w = (card_w - 24.0).max(160.0);

            for (row_idx, row_slice) in self.clips.chunks(cols).enumerate() {
                if row_idx > 0 {
                    ui.add_space(card_gap);
                }
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = card_gap;
                    for (col_idx, clip) in row_slice.iter().enumerate() {
                        let i = row_idx * cols + col_idx;
                        let is_selected = i == self.selected_clip_idx;
                        let card_bg = if is_selected {
                            Color32::from_rgba_unmultiplied(
                                pal.accent.r(),
                                pal.accent.g(),
                                pal.accent.b(),
                                18,
                            )
                        } else {
                            pal.control
                        };
                        let card_border = if is_selected {
                            Stroke::new(1.5_f32, pal.accent)
                        } else {
                            Stroke::new(1.0_f32, pal.control_border)
                        };

                        let dur = (clip.end_sec - clip.start_sec).max(0.0);
                        egui::Frame::new()
                            .fill(card_bg)
                            .stroke(card_border)
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(12, 9))
                            .show(ui, |ui| {
                                ui.set_width(inner_card_w);
                                ui.set_max_width(inner_card_w);
                                ui.horizontal(|ui| {
                                    // Index badge "01"
                                    let idx_bg = if is_selected {
                                        pal.accent
                                    } else {
                                        pal.input_bg
                                    };
                                    let idx_fg = if is_selected {
                                        pal.accent_text
                                    } else {
                                        pal.muted
                                    };
                                    egui::Frame::new()
                                        .fill(idx_bg)
                                        .corner_radius(CornerRadius::same(5))
                                        .inner_margin(Margin::symmetric(6, 2))
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(format!("{:02}", i + 1))
                                                    .size(11.0)
                                                    .strong()
                                                    .color(idx_fg),
                                            );
                                        });

                                    let delete_reserve = if clips_len > 1 { 22.0 } else { 0.0 };
                                    let text_col_w = (inner_card_w - 42.0 - delete_reserve).max(80.0);

                                    ui.allocate_ui_with_layout(
                                        Vec2::new(text_col_w, 34.0),
                                        Layout::top_down(Align::Min),
                                        |ui| {
                                            ui.spacing_mut().item_spacing.y = 1.0;
                                            let lbl_resp = ui
                                                .add(
                                                    egui::Label::new(
                                                        RichText::new(&clip.label)
                                                            .size(13.0)
                                                            .strong()
                                                            .color(pal.text),
                                                    )
                                                    .truncate()
                                                    .sense(Sense::click()),
                                                )
                                                .on_hover_text(&clip.label);
                                            let time_resp = ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!(
                                                        "{} - {}  ({})",
                                                        format_timestamp(clip.start_sec),
                                                        format_timestamp(clip.end_sec),
                                                        format_timestamp(dur)
                                                    ))
                                                    .monospace()
                                                    .size(11.0)
                                                    .color(pal.muted),
                                                )
                                                .truncate()
                                                .sense(Sense::click()),
                                            );
                                            if lbl_resp.clicked() || time_resp.clicked() {
                                                select_idx = Some(i);
                                            }
                                        },
                                    );

                                    if clips_len > 1 {
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            if ui
                                                .add_enabled(
                                                    !downloading,
                                                    egui::Button::new(
                                                        RichText::new("×")
                                                            .size(14.0)
                                                            .color(pal.muted),
                                                    )
                                                    .frame(false),
                                                )
                                                .on_hover_text("Hapus part ini")
                                                .clicked()
                                            {
                                                delete_idx = Some(i);
                                            }
                                        });
                                    }
                                });
                            });
                    }
                });
            }

            if let Some(i) = select_idx {
                self.stop_preview_playback();
                self.selected_clip_idx = i;
                self.sync_inputs_from_selected_clip();
            }
            if let Some(i) = delete_idx {
                self.stop_preview_playback();
                self.clips.remove(i);
                if self.selected_clip_idx >= self.clips.len() {
                    self.selected_clip_idx = self.clips.len().saturating_sub(1);
                }
                self.sync_inputs_from_selected_clip();
            }

            // Chapters quick picker
            if !video.chapters.is_empty() {
                ui.add_space(10.0);
                egui::CollapsingHeader::new(format!(
                    "Pilih dari Chapter Video ({} chapter)",
                    video.chapters.len()
                ))
                .default_open(self.show_chapters)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(icon_image(
                            &self.assets.ic_chapters,
                            14.0,
                            Some(pal.accent),
                        ));
                        ui.label(
                            RichText::new(
                                "Klik chapter untuk mengisi part aktif, atau klik + untuk menambah sebagai part baru:",
                            )
                            .size(11.5)
                            .color(pal.muted),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add_enabled(
                                    !downloading,
                                    secondary_button(
                                        &format!("+ Jadikan Semua Chapter ({})", video.chapters.len()),
                                        pal,
                                    ),
                                )
                                .clicked()
                            {
                                self.apply_all_chapters_as_parts();
                            }
                        });
                    });
                    ui.add_space(6.0);
                    let ch_avail = ui.available_width().max(260.0);
                    let ch_gap = 8.0_f32;
                    let ch_min_w = 280.0_f32;
                    let ch_cols = ((ch_avail + ch_gap) / (ch_min_w + ch_gap))
                        .floor()
                        .max(1.0) as usize;
                    let ch_card_w = ((ch_avail - ch_gap * (ch_cols.saturating_sub(1) as f32))
                        / ch_cols as f32)
                        .max(200.0);
                    let ch_inner_w = (ch_card_w - 20.0).max(160.0);

                    for (row_idx, row_chapters) in video.chapters.chunks(ch_cols).enumerate() {
                        if row_idx > 0 {
                            ui.add_space(ch_gap);
                        }
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = ch_gap;
                            for ch in row_chapters {
                                pill_frame(pal).show(ui, |ui| {
                                    ui.set_width(ch_inner_w);
                                    ui.set_max_width(ch_inner_w);
                                    ui.horizontal(|ui| {
                                        let ch_label = format!(
                                            "{} ({}-{})",
                                            ch.title,
                                            format_timestamp(ch.start_time),
                                            format_timestamp(ch.end_time)
                                        );
                                        let label_w = (ch_inner_w - 24.0).max(100.0);
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(label_w, 18.0),
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                if ui
                                                    .add_enabled(
                                                        !downloading,
                                                        egui::Label::new(
                                                            RichText::new(&ch_label)
                                                                .size(11.5)
                                                                .color(pal.text),
                                                        )
                                                        .truncate()
                                                        .sense(Sense::click()),
                                                    )
                                                    .on_hover_text(&ch_label)
                                                    .clicked()
                                                {
                                                    if let Some(clip) =
                                                        self.clips.get_mut(self.selected_clip_idx)
                                                    {
                                                        clip.start_sec = ch.start_time;
                                                        clip.end_sec = ch.end_time;
                                                        clip.label = ch.title.clone();
                                                        self.sync_inputs_from_selected_clip();
                                                    }
                                                }
                                            },
                                        );

                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            if ui
                                                .add_enabled(
                                                    !downloading,
                                                    egui::Button::new(
                                                        RichText::new("+")
                                                            .size(12.5)
                                                            .strong()
                                                            .color(pal.accent),
                                                    )
                                                    .frame(false),
                                                )
                                                .on_hover_text("Tambahkan chapter sebagai part baru")
                                                .clicked()
                                            {
                                                self.add_new_clip(
                                                    total_dur,
                                                    Some(ch.title.clone()),
                                                    Some((ch.start_time, ch.end_time)),
                                                );
                                            }
                                        });
                                    });
                                });
                            }
                        });
                    }
                });
            }
        });
    }

    fn render_empty_board(&self, ui: &mut egui::Ui, pal: &Palette) {
        ui.add_space(16.0);
        ui.vertical_centered(|ui| {
            ui.add(
                egui::Image::new(&self.assets.empty_clips)
                    .max_size(Vec2::new(220.0, 112.0)),
            );
            ui.add_space(10.0);
            ui.label(
                RichText::new("Belum ada potongan video")
                    .size(17.0)
                    .strong()
                    .color(pal.text),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new(
                    "Tempel link YouTube di atas lalu klik \"Cek Video\".\nAnda bisa memilih satu atau beberapa bagian video dengan timeline interaktif.",
                )
                .size(12.5)
                .color(pal.muted),
            );
        });

        ui.add_space(16.0);
        ui.horizontal(|ui| {
            let line_w = (ui.available_width() * 0.56).max(320.0);
            let pad = (ui.available_width() - line_w) * 0.5;
            ui.add_space(pad.max(0.0));
            let (rect, _) = ui.allocate_exact_size(Vec2::new(line_w, 1.0), Sense::hover());
            ui.painter().line_segment(
                [rect.left_center(), rect.right_center()],
                Stroke::new(1.0_f32, pal.hairline),
            );
        });
        ui.add_space(16.0);

        // Centered 01 -> 02 -> 03 guide matching Loka Clip
        ui.horizontal(|ui| {
            let guide_w = 570.0_f32;
            let side_pad = ((ui.available_width() - guide_w) * 0.5).max(0.0);
            ui.add_space(side_pad);
            step_circle(ui, "01", "Tempel Link", "Masukkan URL YouTube", pal);
            ui.add_space(14.0);
            ui.label(RichText::new(">").size(15.0).color(pal.micro));
            ui.add_space(14.0);
            step_circle(ui, "02", "Pilih Bagian", "Geser timeline / chapter", pal);
            ui.add_space(14.0);
            ui.label(RichText::new(">").size(15.0).color(pal.micro));
            ui.add_space(14.0);
            step_circle(ui, "03", "Unduh Part", "Simpan MP4 atau MP3", pal);
        });
        ui.add_space(18.0);
    }

    fn render_download_banner(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &Palette) {
        let cfg_vertical = self.config.aspect_ratio.is_vertical();
        let mut pending_open_editor_prj: Option<ClipProject> = None;
        match &self.download_status {
            DownloadStatus::Idle => return,
            DownloadStatus::Downloading {
                part_idx,
                total_parts,
                label,
                percent,
                speed,
                eta,
                eta_secs,
                eta_updated_at,
                started_at,
                part_started_at,
                part_durations,
                active_encoder,
                reencoding,
                fallback_notice,
            } => {
                ctx.request_repaint_after(Duration::from_secs(1));

                let pct_val = percent.unwrap_or(0.0);
                let elapsed_secs = started_at.elapsed().as_secs_f64();
                let live_part_rem = eta_secs
                    .map(|s| (s - eta_updated_at.elapsed().as_secs_f64()).max(0.0));

                let live_total_rem = if *total_parts > 1 {
                    let rem_future_dur: f64 = part_durations.iter().skip(*part_idx + 1).sum();
                    if rem_future_dur > 0.0 {
                        live_part_rem.map(|part_rem| {
                            let cur_dur = part_durations
                                .get(*part_idx)
                                .copied()
                                .unwrap_or(30.0)
                                .max(1.0);
                            let part_elapsed = part_started_at.elapsed().as_secs_f64();
                            let future_secs = if part_elapsed >= 2.0 {
                                let ratio = ((part_elapsed + part_rem) / cur_dur).clamp(0.05, 4.0);
                                rem_future_dur * ratio
                            } else {
                                let (lo, hi) = estimate_render_duration_secs(
                                    rem_future_dur,
                                    total_parts.saturating_sub(*part_idx + 1).max(1),
                                    *reencoding,
                                    active_encoder.is_gpu(),
                                    false,
                                    false,
                                    cfg_vertical,
                                );
                                (lo + hi) * 0.5
                            };
                            part_rem + future_secs
                        })
                    } else {
                        live_part_rem
                    }
                } else {
                    live_part_rem
                };

                let mut info_parts =
                    vec![format!("Part {}/{}: {}", part_idx + 1, total_parts, label)];
                if let Some(p) = percent {
                    info_parts.push(format!("{p:.1}%"));
                }
                if let Some(s) = speed {
                    info_parts.push(s.clone());
                }

                let enc_badge = if *reencoding {
                    if active_encoder.is_gpu() {
                        format!("GPU: {}", active_encoder.display_label())
                    } else {
                        "CPU (libx264)".to_string()
                    }
                } else {
                    "Mode Cepat".to_string()
                };
                let is_gpu_active = *reencoding && active_encoder.is_gpu();

                let countdown_text = if let Some(rem) = live_part_rem {
                    Some(format!("Sisa ~{}", format_timestamp(rem)))
                } else if let Some(e) = eta.as_deref() {
                    Some(format!("Sisa ~{e}"))
                } else {
                    None
                };

                egui::Frame::new()
                    .fill(pal.input_bg)
                    .stroke(Stroke::new(1.0_f32, pal.accent))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(12.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(info_parts.join("  ·  "))
                                    .strong()
                                    .color(pal.text),
                            );
                            let badge_bg = if is_gpu_active {
                                Color32::from_rgba_unmultiplied(
                                    pal.accent.r(),
                                    pal.accent.g(),
                                    pal.accent.b(),
                                    36,
                                )
                            } else {
                                pal.control
                            };
                            egui::Frame::new()
                                .fill(badge_bg)
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(Margin::symmetric(6, 2))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(enc_badge)
                                            .size(10.5)
                                            .strong()
                                            .color(if is_gpu_active {
                                                pal.accent
                                            } else {
                                                pal.muted
                                            }),
                                    );
                                });

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                egui::Frame::new()
                                    .fill(pal.control)
                                    .stroke(Stroke::new(
                                        1.0_f32,
                                        if countdown_text.is_some() {
                                            pal.accent
                                        } else {
                                            pal.control_border
                                        },
                                    ))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::symmetric(8, 3))
                                    .show(ui, |ui| {
                                        if let Some(cd) = &countdown_text {
                                            ui.label(
                                                RichText::new(cd)
                                                    .monospace()
                                                    .size(12.0)
                                                    .strong()
                                                    .color(pal.accent),
                                            );
                                        } else {
                                            ui.label(
                                                RichText::new("Menghitung sisa...")
                                                    .size(11.5)
                                                    .color(pal.muted),
                                            );
                                        }
                                    });

                                if *total_parts > 1 {
                                    if let Some(tot_rem) = live_total_rem {
                                        ui.label(
                                            RichText::new(format!(
                                                "Total ~{}",
                                                format_timestamp(tot_rem)
                                            ))
                                            .monospace()
                                            .size(11.5)
                                            .color(pal.muted),
                                        );
                                    }
                                }

                                ui.label(
                                    RichText::new(format!(
                                        "Berjalan {}",
                                        format_timestamp(elapsed_secs)
                                    ))
                                    .monospace()
                                    .size(11.5)
                                    .color(pal.micro),
                                );
                            });
                        });
                        if let Some(notice) = fallback_notice {
                            ui.add_space(4.0);
                            ui.label(RichText::new(notice).size(11.5).color(STATUS_AMBER));
                        }
                        ui.add_space(6.0);
                        ui.add(
                            egui::ProgressBar::new((pct_val / 100.0).clamp(0.0, 1.0))
                                .fill(pal.accent)
                                .show_percentage(),
                        );
                    });
            }
            DownloadStatus::Finished {
                saved_count,
                output_dir,
            } => {
                let dir_clone = output_dir.clone();
                let open_prj = self.active_project_id.as_ref().and_then(|pid| {
                    self.projects
                        .iter()
                        .find(|p| &p.id == pid && !p.clips.is_empty())
                        .cloned()
                });
                let bg = Color32::from_rgba_unmultiplied(
                    STATUS_GREEN.r(),
                    STATUS_GREEN.g(),
                    STATUS_GREEN.b(),
                    22,
                );
                egui::Frame::new()
                    .fill(bg)
                    .stroke(Stroke::new(1.0_f32, STATUS_GREEN))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(12.0)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "✓ Selesai! {saved_count} file berhasil disimpan ke {}",
                                    dir_clone.display()
                                ))
                                .strong()
                                .color(STATUS_GREEN),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.add(lime_button("Buka Folder Hasil")).clicked() {
                                    open_folder_in_explorer(&dir_clone);
                                }
                                if let Some(prj) = open_prj {
                                    if ui.add(secondary_button("Buka di Editor", pal)).clicked() {
                                        pending_open_editor_prj = Some(prj);
                                    }
                                }
                            });
                        });
                    });
            }
            DownloadStatus::Cancelled => {
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(
                        STATUS_AMBER.r(),
                        STATUS_AMBER.g(),
                        STATUS_AMBER.b(),
                        22,
                    ))
                    .stroke(Stroke::new(1.0_f32, STATUS_AMBER))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(12.0)
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("Unduhan dibatalkan.")
                                .strong()
                                .color(STATUS_AMBER),
                        );
                    });
            }
            DownloadStatus::Error(err) => {
                let err_text = err.clone();
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(
                        STATUS_RED.r(),
                        STATUS_RED.g(),
                        STATUS_RED.b(),
                        22,
                    ))
                    .stroke(Stroke::new(1.0_f32, STATUS_RED))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(12.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new(&err_text).color(STATUS_RED));
                        if err_text.contains("3436169992") || err_text.contains("403") {
                            ui.add_space(6.0);
                            if self.updating_ytdlp {
                                let frac = self.ytdlp_update_percent.unwrap_or(0.0) / 100.0;
                                ui.add(
                                    egui::ProgressBar::new(frac)
                                        .fill(pal.accent)
                                        .text(self.ytdlp_update_status.clone()),
                                );
                            } else if ui.add(lime_button("Update yt-dlp Otomatis")).clicked() {
                                self.start_update_ytdlp(ctx);
                            }
                        } else if err_text.contains("Cookies Browser") {
                            ui.add_space(6.0);
                            if ui.add(lime_button("Buka Pengaturan Cookies")).clicked() {
                                self.open_settings_at(SettingsTab::General);
                            }
                        }
                    });
            }
        }
        if let Some(prj) = pending_open_editor_prj {
            self.open_project_in_editor(ctx, prj, 0);
        }
        ui.add_space(10.0);
    }

    fn render_queue_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &Palette) {
        if self.is_downloading() {
            self.render_download_banner(ui, ctx, pal);
        }

        card_frame(pal).show(ui, |ui| {
            let pending_count = self
                .queue
                .iter()
                .filter(|j| j.status == QueueJobStatus::Pending)
                .count();

            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(RichText::new("ANTREAN BATCH").size(10.5).color(pal.micro));
                    ui.label(
                        RichText::new("Antrean Multi-Link & Playlist")
                            .size(18.0)
                            .strong()
                            .color(pal.text),
                    );
                });

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if self.queue_running {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("× Hentikan Antrean")
                                        .color(Color32::WHITE)
                                        .strong(),
                                )
                                .fill(STATUS_RED)
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(140.0, 34.0)),
                            )
                            .clicked()
                        {
                            self.queue_running = false;
                            if let Some(tx) = self.cancel_tx.take() {
                                let _ = tx.send(());
                            }
                        }
                    } else {
                        if ui
                            .add_enabled(
                                pending_count > 0 && !self.is_downloading(),
                                lime_icon_button(
                                    &self.assets.ic_download,
                                    &format!("Mulai Antrean ({pending_count})"),
                                )
                                .min_size(Vec2::new(150.0, 34.0)),
                            )
                            .clicked()
                        {
                            self.queue_running = true;
                            self.logs.clear();
                            self.advance_queue(ctx);
                        }

                        if ui
                            .add_enabled(!self.queue.is_empty(), secondary_button("Hapus Selesai", pal))
                            .clicked()
                        {
                            self.queue.retain(|j| {
                                !matches!(j.status, QueueJobStatus::Done | QueueJobStatus::Failed(_))
                            });
                        }

                        if ui
                            .add_enabled(!self.queue.is_empty(), secondary_button("Kosongkan", pal))
                            .clicked()
                        {
                            self.queue.clear();
                        }
                    }
                });
            });

            ui.add_space(12.0);

            // Multi-link / Playlist input box
            egui::Frame::new()
                .fill(pal.input_bg)
                .stroke(Stroke::new(1.0_f32, pal.control_border))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(10.0)
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Tempel beberapa link YouTube (satu per baris) atau link Playlist YouTube:")
                            .size(12.0)
                            .color(pal.muted),
                    );
                    ui.add_space(6.0);
                    ui.add_enabled(
                        !self.expanding_queue && !self.queue_running,
                        egui::TextEdit::multiline(&mut self.queue_input)
                            .desired_rows(3)
                            .desired_width(f32::INFINITY)
                            .hint_text(
                                "https://www.youtube.com/watch?v=...\nhttps://www.youtube.com/playlist?list=...",
                            ),
                    );
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        let add_lbl = if self.expanding_queue {
                            "Membaca Link / Playlist..."
                        } else {
                            "+ Tambah Link / Playlist ke Antrean"
                        };
                        if ui
                            .add_enabled(
                                !self.expanding_queue && !self.queue_input.trim().is_empty(),
                                lime_button(add_lbl),
                            )
                            .clicked()
                        {
                            self.start_expand_queue_urls(ctx);
                        }
                        if self.expanding_queue {
                            ui.spinner();
                        }
                        let active_ratios_txt = self
                            .config
                            .effective_ratios()
                            .iter()
                            .map(|r| r.file_tag())
                            .collect::<Vec<_>>()
                            .join("+");
                        ui.label(
                            RichText::new(format!(
                                "Setting aktif dipakai otomatis ({}, {}, {})",
                                self.config.quality.label(),
                                active_ratios_txt,
                                self.config.subtitle_mode.label()
                            ))
                            .size(11.5)
                            .color(pal.micro),
                        );
                    });
                    if let Some(err) = &self.queue_error {
                        ui.add_space(4.0);
                        ui.label(RichText::new(err).size(11.5).color(STATUS_RED));
                    }
                });

            ui.add_space(12.0);

            if self.queue.is_empty() {
                ui.add_space(20.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("Antrean masih kosong")
                            .size(15.0)
                            .strong()
                            .color(pal.text),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "Tempel link di atas, atau klik \"+ Antrean\" di tab Home setelah mengatur potongan part.",
                        )
                        .size(12.5)
                        .color(pal.muted),
                    );
                });
                ui.add_space(20.0);
            } else {
                let mut remove_idx: Option<usize> = None;
                for (i, job) in self.queue.iter().enumerate() {
                    let (st_text, st_color) = match &job.status {
                        QueueJobStatus::Pending => ("Menunggu".to_string(), pal.muted),
                        QueueJobStatus::Fetching => ("Memuat info...".to_string(), STATUS_AMBER),
                        QueueJobStatus::Running => ("Memproses...".to_string(), pal.accent),
                        QueueJobStatus::Done => ("✓ Selesai".to_string(), STATUS_GREEN),
                        QueueJobStatus::Failed(e) => (format!("Gagal: {e}"), STATUS_RED),
                    };
                    let mode_txt = match &job.mode {
                        DownloadMode::Clips(p) => format!("{} part", p.len()),
                        DownloadMode::FullVideo => "Full Video".to_string(),
                    };

                    egui::Frame::new()
                        .fill(pal.control)
                        .stroke(Stroke::new(
                            1.0_f32,
                            if job.status == QueueJobStatus::Running {
                                pal.accent
                            } else {
                                pal.control_border
                            },
                        ))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let can_del = !matches!(
                                        job.status,
                                        QueueJobStatus::Running | QueueJobStatus::Fetching
                                    );
                                    if ui
                                        .add_enabled(
                                            can_del,
                                            egui::Button::new(
                                                RichText::new("×").size(14.0).color(pal.muted),
                                            )
                                            .frame(false),
                                        )
                                        .clicked()
                                    {
                                        remove_idx = Some(i);
                                    }
                                    ui.label(RichText::new(st_text).size(11.5).color(st_color));

                                    let rem_w = ui.available_width().max(80.0);
                                    ui.allocate_ui_with_layout(
                                        Vec2::new(rem_w, 38.0),
                                        Layout::left_to_right(Align::Center),
                                        |ui| {
                                            ui.label(
                                                RichText::new(format!("#{}", i + 1))
                                                    .strong()
                                                    .color(pal.accent),
                                            );
                                            ui.vertical(|ui| {
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&job.title)
                                                            .size(13.0)
                                                            .strong()
                                                            .color(pal.text),
                                                    )
                                                    .truncate(),
                                                )
                                                .on_hover_text(&job.title);
                                                let ratio_summary = job
                                                    .aspect_ratios
                                                    .iter()
                                                    .map(|r| r.file_tag())
                                                    .collect::<Vec<_>>()
                                                    .join(" + ");
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(format!(
                                                            "{}  ·  {}  ·  {}  ·  {}",
                                                            mode_txt,
                                                            job.quality.label(),
                                                            ratio_summary,
                                                            job.subtitle_mode.label()
                                                        ))
                                                        .size(11.0)
                                                        .color(pal.micro),
                                                    )
                                                    .truncate(),
                                                );
                                            });
                                        },
                                    );
                                });
                            });
                        });
                    ui.add_space(6.0);
                }
                if let Some(idx) = remove_idx {
                    self.queue.remove(idx);
                }
            }
        });
    }

    fn render_results_tab(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        card_frame(pal).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add(lime_icon_button(&self.assets.ic_folder, "Buka Folder"))
                        .clicked()
                    {
                        open_folder_in_explorer(&self.config.download_dir);
                    }
                    if ui.add(secondary_button("Ubah Folder", pal)).clicked() {
                        if let Some(folder) = rfd::FileDialog::new()
                            .set_directory(&self.config.download_dir)
                            .pick_folder()
                        {
                            self.config.download_dir = folder;
                            self.config.save();
                            self.refresh_results_cache();
                        }
                    }
                    if ui.add(secondary_button("Segarkan", pal)).clicked() {
                        self.pending_delete_file = None;
                        self.results_feedback = None;
                        self.refresh_results_cache();
                    }

                    let rem_w = ui.available_width().max(120.0);
                    let dir_str = self.config.download_dir.display().to_string();
                    ui.allocate_ui_with_layout(
                        Vec2::new(rem_w, 56.0),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.label(RichText::new("HASIL UNDUHAN").size(10.5).color(pal.micro));
                            ui.label(
                                RichText::new("File Tersimpan")
                                    .size(18.0)
                                    .strong()
                                    .color(pal.text),
                            );
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&dir_str)
                                        .monospace()
                                        .size(11.5)
                                        .color(pal.muted),
                                )
                                .truncate(),
                            )
                            .on_hover_text(&dir_str);
                        },
                    );
                });
            });

            if let Some((ok, msg)) = &self.results_feedback {
                ui.add_space(8.0);
                let color = if *ok { STATUS_GREEN } else { STATUS_RED };
                ui.label(RichText::new(msg).size(12.0).color(color));
            }

            ui.add_space(14.0);

            if self.results_cache.is_empty() {
                ui.add_space(28.0);
                ui.vertical_centered(|ui| {
                    ui.add(
                        egui::Image::new(&self.assets.empty_results)
                            .max_size(Vec2::new(190.0, 134.0)),
                    );
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("Belum ada file video atau audio di folder ini")
                            .size(15.0)
                            .strong()
                            .color(pal.text),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("Unduh potongan video dari tab Home untuk melihat hasilnya di sini.")
                            .size(12.5)
                            .color(pal.muted),
                    );
                });
                ui.add_space(28.0);
            } else {
                let mut play_target: Option<PathBuf> = None;
                let mut edit_target: Option<PathBuf> = None;
                let mut reveal_target: Option<PathBuf> = None;
                let mut confirm_delete_target: Option<PathBuf> = None;
                let mut cancel_delete = false;
                let mut request_delete: Option<PathBuf> = None;

                for entry in &self.results_cache {
                    let is_pending_delete = self
                        .pending_delete_file
                        .as_ref()
                        .is_some_and(|p| p == &entry.path);

                    egui::Frame::new()
                        .fill(pal.control)
                        .stroke(Stroke::new(
                            1.0_f32,
                            if is_pending_delete {
                                STATUS_RED
                            } else {
                                pal.control_border
                            },
                        ))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(12, 9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    if is_pending_delete {
                                        if ui
                                            .add(secondary_button("Batal", pal))
                                            .clicked()
                                        {
                                            cancel_delete = true;
                                        }
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("Ya, Hapus")
                                                        .color(Color32::WHITE)
                                                        .strong(),
                                                )
                                                .fill(STATUS_RED)
                                                .corner_radius(CornerRadius::same(6)),
                                            )
                                            .clicked()
                                        {
                                            confirm_delete_target = Some(entry.path.clone());
                                        }
                                        ui.label(
                                            RichText::new("Yakin?")
                                                .size(11.5)
                                                .color(STATUS_RED),
                                        );
                                    } else {
                                        if ui
                                            .add(secondary_icon_button(
                                                &self.assets.ic_trash,
                                                "Hapus",
                                                pal,
                                            ))
                                            .on_hover_text("Hapus file dari disk")
                                            .clicked()
                                        {
                                            request_delete = Some(entry.path.clone());
                                        }
                                        if ui
                                            .add(secondary_icon_button(
                                                &self.assets.ic_folder,
                                                "Lokasi",
                                                pal,
                                            ))
                                            .on_hover_text("Sorot file di Windows Explorer")
                                            .clicked()
                                        {
                                            reveal_target = Some(entry.path.clone());
                                        }
                                        if ui
                                            .add(lime_icon_button(&self.assets.ic_play, "Putar"))
                                            .on_hover_text("Putar dengan pemutar media default")
                                            .clicked()
                                        {
                                            play_target = Some(entry.path.clone());
                                        }
                                        let is_video_file = matches!(
                                            entry.ext.as_str(),
                                            "MP4" | "MKV" | "MOV" | "WEBM" | "M4V" | "AVI"
                                        );
                                        if is_video_file
                                            && ui
                                                .add(secondary_icon_button(
                                                    &self.assets.ic_scissors,
                                                    "Edit",
                                                    pal,
                                                ))
                                                .on_hover_text("Buka video di Studio Editor (potong klip, caption, foto overlay & ekspor ulang)")
                                                .clicked()
                                        {
                                            edit_target = Some(entry.path.clone());
                                        }
                                    }

                                    let mb = (entry.size_bytes as f64) / (1024.0 * 1024.0);
                                    ui.label(
                                        RichText::new(format!("{mb:.2} MB"))
                                            .monospace()
                                            .size(11.5)
                                            .color(pal.muted),
                                    );

                                    // Reserve left area strictly from remaining width so long filenames truncate cleanly
                                    let rem_w = ui.available_width().max(64.0);
                                    ui.allocate_ui_with_layout(
                                        Vec2::new(rem_w, 26.0),
                                        Layout::left_to_right(Align::Center),
                                        |ui| {
                                            let ext_bg = Color32::from_rgba_unmultiplied(
                                                pal.accent.r(),
                                                pal.accent.g(),
                                                pal.accent.b(),
                                                28,
                                            );
                                            egui::Frame::new()
                                                .fill(ext_bg)
                                                .corner_radius(CornerRadius::same(5))
                                                .inner_margin(Margin::symmetric(6, 2))
                                                .show(ui, |ui| {
                                                    ui.label(
                                                        RichText::new(&entry.ext)
                                                            .size(10.5)
                                                            .strong()
                                                            .color(pal.accent),
                                                    );
                                                });

                                            let name_resp = ui
                                                .add(
                                                    egui::Label::new(
                                                        RichText::new(&entry.name)
                                                            .size(13.0)
                                                            .color(pal.text),
                                                    )
                                                    .truncate()
                                                    .sense(Sense::click()),
                                                )
                                                .on_hover_text(format!(
                                                    "{}\n(Klik untuk memutar file)",
                                                    entry.name
                                                ));
                                            if name_resp.clicked() {
                                                play_target = Some(entry.path.clone());
                                            }
                                        },
                                    );
                                });
                            });
                        });
                    ui.add_space(6.0);
                }

                if cancel_delete {
                    self.pending_delete_file = None;
                }
                if let Some(p) = request_delete {
                    self.pending_delete_file = Some(p);
                }
                if let Some(p) = edit_target {
                    let ctx_clone = ui.ctx().clone();
                    self.open_video_file_in_editor(&ctx_clone, p);
                }
                if let Some(p) = play_target {
                    match open_file_default(&p) {
                        Ok(()) => self.results_feedback = None,
                        Err(e) => self.results_feedback = Some((false, e)),
                    }
                }
                if let Some(p) = reveal_target {
                    reveal_file_in_explorer(&p);
                }
                if let Some(p) = confirm_delete_target {
                    self.pending_delete_file = None;
                    match delete_file(&p) {
                        Ok(()) => {
                            let fname = p
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("file")
                                .to_string();
                            self.results_feedback =
                                Some((true, format!("File \"{fname}\" berhasil dihapus.")));
                            self.refresh_results_cache();
                        }
                        Err(e) => {
                            self.results_feedback = Some((false, e));
                        }
                    }
                }
            }
        });
    }

    fn render_projects_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &Palette) {
        card_frame(pal).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.add(secondary_button("Segarkan", pal)).clicked() {
                        self.pending_delete_project = None;
                        self.project_feedback = None;
                        self.reload_projects();
                    }
                    ui.add(
                        egui::TextEdit::singleline(&mut self.project_search)
                            .desired_width(180.0)
                            .hint_text("Cari judul proyek..."),
                    );

                    let rem_w = ui.available_width().max(120.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(rem_w, 40.0),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.label(RichText::new("SESI & PROYEK").size(10.5).color(pal.micro));
                            ui.add(
                                egui::Label::new(
                                    RichText::new("Proyek Tersimpan (Draft & Selesai Dirender)")
                                        .size(18.0)
                                        .strong()
                                        .color(pal.text),
                                )
                                .truncate(),
                            );
                        },
                    );
                });
            });

            ui.add_space(10.0);
            ui.horizontal(|ui| {
                for filter in ProjectFilter::ALL {
                    let count = match filter {
                        ProjectFilter::All => self.projects.len(),
                        ProjectFilter::Draft => self
                            .projects
                            .iter()
                            .filter(|p| p.status == ProjectStatus::Draft)
                            .count(),
                        ProjectFilter::Rendered => self
                            .projects
                            .iter()
                            .filter(|p| p.status == ProjectStatus::Rendered)
                            .count(),
                    };
                    let active = self.project_filter == filter;
                    let fill = if active { pal.accent } else { pal.control };
                    let fg = if active { pal.accent_text } else { pal.text };
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(format!("{} ({count})", filter.label()))
                                    .size(12.0)
                                    .strong()
                                    .color(fg),
                            )
                            .fill(fill)
                            .corner_radius(CornerRadius::same(8))
                            .min_size(Vec2::new(0.0, 28.0)),
                        )
                        .clicked()
                    {
                        self.project_filter = filter;
                    }
                }
            });

            if let Some((ok, msg)) = &self.project_feedback {
                ui.add_space(8.0);
                ui.label(
                    RichText::new(msg)
                        .size(12.0)
                        .color(if *ok { STATUS_GREEN } else { STATUS_RED }),
                );
            }

            ui.add_space(12.0);
            let search_low = self.project_search.trim().to_lowercase();
            let filtered: Vec<ClipProject> = self
                .projects
                .iter()
                .filter(|p| {
                    let status_ok = match self.project_filter {
                        ProjectFilter::All => true,
                        ProjectFilter::Draft => p.status == ProjectStatus::Draft,
                        ProjectFilter::Rendered => p.status == ProjectStatus::Rendered,
                    };
                    let search_ok =
                        search_low.is_empty() || p.title.to_lowercase().contains(&search_low);
                    status_ok && search_ok
                })
                .cloned()
                .collect();

            if filtered.is_empty() {
                ui.add_space(28.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("Belum ada proyek di kategori ini")
                            .size(15.0)
                            .strong()
                            .color(pal.text),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("Klik \"Simpan Draft\" di tab Home atau render klip untuk otomatis menyimpannya sebagai proyek yang dapat dibuka lagi kapan saja.")
                            .size(12.0)
                            .color(pal.muted),
                    );
                });
                ui.add_space(28.0);
                return;
            }

            let mut open_editor_prj: Option<ClipProject> = None;
            let mut open_home_prj: Option<ClipProject> = None;
            let mut req_delete_id: Option<String> = None;
            let mut confirm_delete_id: Option<String> = None;
            let mut cancel_delete = false;

            for prj in &filtered {
                let is_del = self
                    .pending_delete_project
                    .as_ref()
                    .is_some_and(|id| id == &prj.id);
                let (badge_col, badge_bg) = match prj.status {
                    ProjectStatus::Draft => (
                        STATUS_CYAN,
                        Color32::from_rgba_unmultiplied(56, 189, 248, 24),
                    ),
                    ProjectStatus::Rendered => (
                        STATUS_GREEN,
                        Color32::from_rgba_unmultiplied(34, 197, 94, 24),
                    ),
                };

                egui::Frame::new()
                    .fill(pal.control)
                    .stroke(Stroke::new(
                        1.0_f32,
                        if is_del { STATUS_RED } else { pal.control_border },
                    ))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                if is_del {
                                    if ui.add(secondary_button("Batal", pal)).clicked() {
                                        cancel_delete = true;
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Ya, Hapus")
                                                    .color(Color32::WHITE)
                                                    .strong(),
                                            )
                                            .fill(STATUS_RED)
                                            .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        confirm_delete_id = Some(prj.id.clone());
                                    }
                                } else {
                                    if ui.add(secondary_button("Hapus", pal)).clicked() {
                                        req_delete_id = Some(prj.id.clone());
                                    }
                                    if !prj.source_url.trim().is_empty()
                                        && ui.add(secondary_button("Muat di Home", pal)).clicked()
                                    {
                                        open_home_prj = Some(prj.clone());
                                    }
                                    if !prj.clips.is_empty()
                                        && ui.add(lime_button("Buka di Editor")).clicked()
                                    {
                                        open_editor_prj = Some(prj.clone());
                                    }
                                }

                                let rem_w = ui.available_width().max(80.0);
                                ui.allocate_ui_with_layout(
                                    Vec2::new(rem_w, 42.0),
                                    Layout::top_down(Align::Min),
                                    |ui| {
                                        ui.horizontal(|ui| {
                                            egui::Frame::new()
                                                .fill(badge_bg)
                                                .stroke(Stroke::new(1.0_f32, badge_col))
                                                .corner_radius(CornerRadius::same(6))
                                                .inner_margin(Margin::symmetric(7, 2))
                                                .show(ui, |ui| {
                                                    ui.label(
                                                        RichText::new(prj.status.label())
                                                            .size(10.5)
                                                            .strong()
                                                            .color(badge_col),
                                                    );
                                                });
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&prj.title)
                                                        .size(13.5)
                                                        .strong()
                                                        .color(pal.text),
                                                )
                                                .truncate(),
                                            )
                                            .on_hover_text(&prj.title);
                                        });
                                        ui.add_space(2.0);
                                        let src_kind = if prj.source_is_local {
                                            "Video Lokal"
                                        } else {
                                            "YouTube"
                                        };
                                        let meta = format!(
                                            "{src_kind} · {} part · {} klip siap edit · {}",
                                            prj.clip_parts.len(),
                                            prj.clips.len(),
                                            prj.source_url
                                        );
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&meta)
                                                    .size(11.0)
                                                    .color(pal.muted),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(&prj.source_url);
                                    },
                                );
                            });
                        });
                    });
                ui.add_space(6.0);
            }

            if cancel_delete {
                self.pending_delete_project = None;
            }
            if let Some(id) = req_delete_id {
                self.pending_delete_project = Some(id);
            }
            if let Some(id) = confirm_delete_id {
                self.pending_delete_project = None;
                match delete_project(&id, true) {
                    Ok(()) => {
                        if self.editor.project.as_ref().is_some_and(|p| p.id == id) {
                            self.editor.stop_playback();
                            self.editor.project = None;
                        }
                        self.reload_projects();
                        self.project_feedback =
                            Some((true, "Proyek berhasil dihapus.".to_string()));
                    }
                    Err(e) => {
                        self.project_feedback = Some((false, e));
                    }
                }
            }
            if let Some(prj) = open_editor_prj {
                self.open_project_in_editor(ctx, prj, 0);
            }
            if let Some(prj) = open_home_prj {
                self.active_project_id = Some(prj.id.clone());
                self.active_tab = ActiveTab::Home;
                if !prj.clip_parts.is_empty() {
                    self.clips = prj
                        .clip_parts
                        .iter()
                        .map(|cp| ClipPart {
                            label: cp.label.clone(),
                            start_sec: cp.start_sec,
                            end_sec: cp.end_sec,
                        })
                        .collect();
                    self.selected_clip_idx = 0;
                    self.sync_inputs_from_selected_clip();
                }
                if prj.source_is_local {
                    let p = PathBuf::from(&prj.source_url);
                    if p.is_file() {
                        self.start_probe_local_video(ctx, p);
                    }
                } else {
                    self.url_input = prj.source_url.clone();
                    self.start_fetch_video(ctx);
                }
            }
        });
    }

    fn render_editor_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &Palette) {
        self.trigger_editor_media_load(ctx);
        let mut pending_still_seek: Option<(PathBuf, f64, bool, Option<String>, Option<PathBuf>)> =
            None;
        let ff_opt = self.tools.ffmpeg.path.clone();
        let whisper_ready = self.tools.whisper_ready();
        let encoder = self.active_encoder();

        let action = self.editor.render(
            ui,
            ctx,
            pal,
            ff_opt.as_ref(),
            whisper_ready,
            encoder,
            &mut pending_still_seek,
        );

        if let Some((path, sec, is_vert, vf, wd)) = pending_still_seek {
            let (pw, ph) = if is_vert {
                (PORTRAIT_PREVIEW_W, PORTRAIT_PREVIEW_H)
            } else {
                (PREVIEW_W, PREVIEW_H)
            };
            self.start_editor_still_frame(ctx, path, sec, pw, ph, vf, wd);
        }

        match action {
            EditorAction::None => {}
            EditorAction::ImportPhoto => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Foto / Gambar", &["png", "jpg", "jpeg", "webp"])
                    .pick_file()
                {
                    if let Err(err) = self.editor.add_photo_overlay(ctx, path) {
                        self.editor.photo_import_notice = Some((false, err));
                    }
                }
            }
            EditorAction::ChangeAspectRatio {
                clip_id,
                ratio,
                webcam_corner,
            } => {
                self.apply_editor_aspect_ratio(ctx, clip_id, ratio, webcam_corner);
            }
            EditorAction::TranscribeWithWhisper {
                clip_id,
                video_path,
                lang,
            } => {
                self.start_editor_whisper(ctx, clip_id, video_path, lang);
            }
            EditorAction::RenderExport { clip, desired_stem } => {
                self.start_editor_export(ctx, clip, desired_stem);
            }
            EditorAction::CancelExport => {
                if let Some(tx) = self.editor.export_cancel_tx.take() {
                    let _ = tx.send(());
                }
            }
            EditorAction::RequestOpenProjects => {
                self.reload_projects();
                self.active_tab = ActiveTab::Projects;
            }
            EditorAction::RequestOpenResults => {
                self.refresh_results_cache();
                self.active_tab = ActiveTab::Results;
            }
            EditorAction::OpenFile(p) => {
                let _ = open_file_default(&p);
            }
            EditorAction::RevealFile(p) => {
                reveal_file_in_explorer(&p);
            }
        }
    }

    fn render_logs_tab(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        card_frame(pal).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(RichText::new("DIAGNOSTIK").size(10.5).color(pal.micro));
                    ui.label(
                        RichText::new("Log Teknis yt-dlp & ffmpeg")
                            .size(18.0)
                            .strong()
                            .color(pal.text),
                    );
                });

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.add(secondary_button("Bersihkan", pal)).clicked() {
                        self.logs.clear();
                    }
                    if ui.add(secondary_button("Salin Log", pal)).clicked() {
                        if let Ok(mut cb) = arboard::Clipboard::new() {
                            let joined: String =
                                self.logs.iter().cloned().collect::<Vec<_>>().join("\n");
                            let _ = cb.set_text(joined);
                        }
                    }
                });
            });

            ui.add_space(12.0);
            egui::Frame::new()
                .fill(pal.input_bg)
                .stroke(Stroke::new(1.0_f32, pal.control_border))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(12.0)
                .show(ui, |ui| {
                    ScrollArea::vertical()
                        .min_scrolled_height(420.0)
                        .max_height(480.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            if self.logs.is_empty() {
                                ui.label(
                                    RichText::new("Belum ada log. Mulai unduhan di tab Home untuk melihat output teknis.")
                                        .size(12.0)
                                        .color(pal.micro),
                                );
                            } else {
                                for line in &self.logs {
                                    ui.label(
                                        RichText::new(line)
                                            .monospace()
                                            .size(11.5)
                                            .color(pal.muted),
                                    );
                                }
                            }
                        });
                });
        });
    }

    fn render_settings_modal(&mut self, ctx: &egui::Context, pal: &Palette) {
        if !self.show_settings {
            return;
        }

        let mut open = self.show_settings;
        let mut close_clicked = false;
        let screen = ctx.screen_rect();
        let max_w = (screen.width() - 56.0).clamp(580.0, 820.0);
        let max_h = (screen.height() - 68.0).clamp(440.0, 620.0);

        egui::Window::new("Pengaturan Clipper")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(max_w)
            .max_width(max_w)
            .constrain(true)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                let mut config_changed = false;
                let mut tools_reprobe_needed = false;
                let wide_layout = max_w >= 660.0;
                let scroll_h = if wide_layout {
                    (max_h - 62.0).max(240.0)
                } else {
                    (max_h - 106.0).max(220.0)
                };

                if wide_layout {
                    ui.horizontal_top(|ui| {
                        ui.spacing_mut().item_spacing.x = 14.0;
                        ui.allocate_ui_with_layout(
                            Vec2::new(168.0, scroll_h),
                            Layout::top_down(Align::Min),
                            |ui| {
                                self.render_settings_nav_rail(ui, pal, false);
                            },
                        );

                        ui.vertical(|ui| {
                            ScrollArea::vertical()
                                .id_salt("settings_content_scroll")
                                .max_height(scroll_h)
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    self.render_active_settings_tab(
                                        ui,
                                        ctx,
                                        pal,
                                        &mut config_changed,
                                        &mut tools_reprobe_needed,
                                    );
                                });
                        });
                    });
                } else {
                    self.render_settings_nav_rail(ui, pal, true);
                    ui.add_space(8.0);
                    ScrollArea::vertical()
                        .id_salt("settings_content_scroll")
                        .max_height(scroll_h)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            self.render_active_settings_tab(
                                ui,
                                ctx,
                                pal,
                                &mut config_changed,
                                &mut tools_reprobe_needed,
                            );
                        });
                }

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Perubahan tersimpan otomatis")
                            .size(11.5)
                            .color(pal.micro),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(secondary_button("Tutup", pal).min_size(Vec2::new(82.0, 30.0)))
                            .clicked()
                        {
                            close_clicked = true;
                        }
                    });
                });

                if config_changed {
                    self.config.save();
                }
                if tools_reprobe_needed {
                    self.tools = ToolsState::detect(&self.config);
                    self.start_probe_gpu_encoders(ctx);
                }
            });

        self.show_settings = open && !close_clicked;
    }

    fn render_settings_nav_rail(&mut self, ui: &mut egui::Ui, pal: &Palette, horizontal: bool) {
        let tools_warn = !self.tools.required_tools_ready()
            || self.tools.ffmpeg_known_bug
            || self.tools.ytdlp_outdated;
        let ai_ready = self.config.ai.is_active_ready();
        let render_ready = self.tools.whisper_ready() || !self.available_gpu_encoders.is_empty();

        let tabs: [(SettingsTab, &str, Option<Color32>); 5] = [
            (
                SettingsTab::Tools,
                "Alat & Engine",
                Some(if tools_warn { STATUS_AMBER } else { STATUS_GREEN }),
            ),
            (
                SettingsTab::AiViral,
                "AI Viral Finder",
                Some(if ai_ready { STATUS_GREEN } else { pal.micro }),
            ),
            (
                SettingsTab::RenderCaption,
                "Render & Caption",
                Some(if render_ready { STATUS_GREEN } else { pal.micro }),
            ),
            (SettingsTab::Storage, "Penyimpanan", None),
            (SettingsTab::General, "Umum & Simpan", None),
        ];

        if horizontal {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                for (tab, label, dot) in tabs {
                    let active = self.settings_tab == tab;
                    if settings_nav_pill(ui, pal, label, active, dot, false).clicked() {
                        self.settings_tab = tab;
                    }
                }
            });
        } else {
            egui::Frame::new()
                .fill(pal.input_bg)
                .stroke(Stroke::new(1.0_f32, pal.control_border))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(152.0);
                    ui.spacing_mut().item_spacing.y = 4.0;
                    for (tab, label, dot) in tabs {
                        let active = self.settings_tab == tab;
                        if settings_nav_pill(ui, pal, label, active, dot, true).clicked() {
                            self.settings_tab = tab;
                        }
                    }
                });
        }
    }

    fn render_active_settings_tab(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        config_changed: &mut bool,
        tools_reprobe_needed: &mut bool,
    ) {
        match self.settings_tab {
            SettingsTab::Tools => {
                self.render_settings_tools_tab(ui, ctx, pal, config_changed, tools_reprobe_needed);
            }
            SettingsTab::AiViral => {
                self.render_settings_ai_tab(ui, ctx, pal, config_changed);
            }
            SettingsTab::RenderCaption => {
                self.render_settings_render_tab(
                    ui,
                    ctx,
                    pal,
                    config_changed,
                    tools_reprobe_needed,
                );
            }
            SettingsTab::Storage => {
                self.render_settings_storage_tab(ui, ctx, pal);
            }
            SettingsTab::General => {
                self.render_settings_general_tab(ui, ctx, pal, config_changed);
            }
        }
    }

    fn render_settings_tools_tab(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        config_changed: &mut bool,
        tools_reprobe_needed: &mut bool,
    ) {
        let all_ready = self.tools.required_tools_ready()
            && !self.tools.ffmpeg_known_bug
            && !self.tools.ytdlp_outdated;
        let missing_any = !self.tools.required_tools_ready();

        settings_card(pal).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    if all_ready {
                        ui.label(
                            RichText::new("✓ Semua Alat Wajib Siap")
                                .size(13.5)
                                .strong()
                                .color(STATUS_GREEN),
                        );
                    } else {
                        ui.label(
                            RichText::new("! Ada Alat Perlu Dipasang atau Diperbarui")
                                .size(13.5)
                                .strong()
                                .color(if missing_any { STATUS_RED } else { STATUS_AMBER }),
                        );
                    }
                    ui.label(
                        RichText::new("Clipper mendeteksi yt-dlp, ffmpeg, dan deno secara otomatis dari folder lokal maupun PATH.")
                            .size(11.5)
                            .color(pal.muted),
                    );
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.add(secondary_button("Cek Ulang Alat", pal)).clicked() {
                        *tools_reprobe_needed = true;
                    }
                    if missing_any {
                        let any_installing =
                            self.installing_ffmpeg || self.updating_ytdlp || self.installing_deno;
                        if any_installing {
                            ui.spinner();
                        } else if ui.add(lime_button("Pasang Semua")).clicked() {
                            self.start_install_all_required_tools(ctx);
                        }
                    }
                });
            });
        });

        ui.add_space(8.0);
        if render_tool_row(
            ui,
            "yt-dlp",
            &self.assets.tool_ytdlp,
            &self.tools.ytdlp,
            self.tools.ytdlp_outdated.then_some("versi lama"),
            &mut self.config.custom_ytdlp,
            pal,
        ) {
            *config_changed = true;
            *tools_reprobe_needed = true;
        }
        ui.add_space(6.0);
        if render_tool_row(
            ui,
            "ffmpeg",
            &self.assets.tool_ffmpeg,
            &self.tools.ffmpeg,
            self.tools.ffmpeg_known_bug.then_some("bug 8.1"),
            &mut self.config.custom_ffmpeg,
            pal,
        ) {
            *config_changed = true;
            *tools_reprobe_needed = true;
        }
        ui.add_space(6.0);
        if render_tool_row(
            ui,
            "deno",
            &self.assets.tool_deno,
            &self.tools.deno,
            None,
            &mut self.config.custom_deno,
            pal,
        ) {
            *config_changed = true;
            *tools_reprobe_needed = true;
        }

        let needs_ytdlp = !self.tools.ytdlp.found || self.tools.ytdlp_outdated;
        let needs_ffmpeg = !self.tools.ffmpeg.found || self.tools.ffmpeg_known_bug;
        let needs_deno = !self.tools.deno.found;

        if needs_ytdlp
            || needs_ffmpeg
            || needs_deno
            || self.updating_ytdlp
            || self.installing_ffmpeg
            || self.installing_deno
            || self.ffmpeg_install_error.is_some()
            || self.ytdlp_update_error.is_some()
            || self.deno_install_error.is_some()
        {
            ui.add_space(8.0);
            settings_card(pal).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if needs_ytdlp || self.updating_ytdlp {
                        if self.updating_ytdlp {
                            ui.spinner();
                            ui.label(RichText::new(&self.ytdlp_update_status).size(11.5));
                        } else if ui.add(lime_button("Update yt-dlp Otomatis")).clicked() {
                            self.start_update_ytdlp(ctx);
                        }
                    }
                    if needs_ffmpeg || self.installing_ffmpeg {
                        let ff_label = if self.tools.ffmpeg_known_bug {
                            "Pasang FFmpeg 8.0.1 Stabil"
                        } else {
                            "Pasang FFmpeg Otomatis"
                        };
                        if self.installing_ffmpeg {
                            ui.spinner();
                            ui.label(RichText::new(&self.ffmpeg_install_status).size(11.5));
                        } else if ui.add(lime_button(ff_label)).clicked() {
                            self.start_install_ffmpeg(ctx);
                        }
                    }
                    if needs_deno || self.installing_deno {
                        if self.installing_deno {
                            ui.spinner();
                            ui.label(RichText::new(&self.deno_install_status).size(11.5));
                        } else if ui.add(lime_button("Pasang Deno Otomatis")).clicked() {
                            self.start_install_deno(ctx);
                        }
                    }
                });

                if self.tools.ffmpeg_known_bug && !self.installing_ffmpeg {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("Catatan: FFmpeg 8.1 terdeteksi — versi ini sering macet atau menghasilkan file rusak saat memotong video YouTube. Klik \"Pasang FFmpeg 8.0.1 Stabil\" di atas.")
                            .color(STATUS_AMBER)
                            .size(11.5),
                    );
                }
                if self.tools.ytdlp_outdated && !self.updating_ytdlp {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "Catatan: yt-dlp versi {} sudah lama dan berisiko gagal Error 403 di YouTube.",
                            self.tools.ytdlp.version.as_deref().unwrap_or("-")
                        ))
                        .color(STATUS_AMBER)
                        .size(11.5),
                    );
                }
                if let Some(err) = &self.ffmpeg_install_error {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).color(STATUS_RED).size(11.5));
                }
                if let Some(err) = &self.ytdlp_update_error {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).color(STATUS_RED).size(11.5));
                }
                if let Some(err) = &self.deno_install_error {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).color(STATUS_RED).size(11.5));
                }
            });
        }
    }

    fn render_settings_ai_tab(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        config_changed: &mut bool,
    ) {
        let active_provider = self.config.ai.provider;
        let active_is_auto = self.config.ai.is_auto_model_selected(active_provider);
        let active_model_label = if active_is_auto {
            if let Some(resolved) = self.last_resolved_ai_model.get(&active_provider) {
                format!("Otomatis -> {resolved}")
            } else {
                self.config.ai.model_display_label(active_provider)
            }
        } else {
            self.config.ai.effective_model(active_provider)
        };
        let active_ready = self.config.ai.is_active_ready();

        settings_card(pal).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new("AI Pencari Momen Trending (BYOK)")
                            .size(13.5)
                            .strong()
                            .color(pal.text),
                    );
                    ui.label(
                        RichText::new("Ambil transkrip YouTube super cepat lalu analisis momen viral dengan API Key atau LLM lokal Anda sendiri.")
                            .size(11.5)
                            .color(pal.muted),
                    );
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let badge_col = if active_ready { STATUS_GREEN } else { STATUS_AMBER };
                    let badge_txt = if active_ready {
                        format!(
                            "✓ Siap · {} ({})",
                            active_provider.label(),
                            active_model_label
                        )
                    } else {
                        format!("○ Perlu Konfigurasi · {}", active_provider.label())
                    };
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(
                            badge_col.r(),
                            badge_col.g(),
                            badge_col.b(),
                            22,
                        ))
                        .stroke(Stroke::new(1.0_f32, badge_col))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(9, 4))
                        .show(ui, |ui| {
                            ui.label(RichText::new(badge_txt).size(11.5).strong().color(badge_col));
                        });
                });
            });

            ui.add_space(8.0);
            ui.label(RichText::new("Pilih Provider AI:").size(11.5).color(pal.muted));
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                for p in AiProvider::ALL {
                    let selected = self.config.ai.provider == p;
                    let configured = self.config.ai.is_provider_configured(p);
                    let lbl = if configured {
                        format!("✓ {}", p.label())
                    } else {
                        p.label().to_string()
                    };
                    let fill = if selected {
                        Color32::from_rgba_unmultiplied(pal.accent.r(), pal.accent.g(), pal.accent.b(), 28)
                    } else {
                        pal.control
                    };
                    let stroke = if selected {
                        Stroke::new(1.5_f32, pal.accent)
                    } else {
                        Stroke::new(1.0_f32, pal.control_border)
                    };
                    let txt_col = if selected {
                        pal.accent
                    } else if configured {
                        STATUS_GREEN
                    } else {
                        pal.text
                    };
                    if ui
                        .add(
                            egui::Button::new(RichText::new(lbl).size(12.0).color(txt_col))
                                .fill(fill)
                                .stroke(stroke)
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(0.0, 28.0)),
                        )
                        .clicked()
                    {
                        self.config.ai.provider = p;
                        self.ai_conn_feedback = None;
                        *config_changed = true;
                        if p == AiProvider::Ollama {
                            self.start_probe_local_ai(ctx, false);
                        }
                    }
                }
            });
        });

        let p = self.config.ai.provider;
        if p == AiProvider::Ollama {
            if self.local_hardware.is_none() && !self.probing_local_ai {
                self.start_probe_local_ai(ctx, false);
            }
            ui.add_space(8.0);
            self.render_ollama_local_setup_card(ui, ctx, pal, config_changed);
        }

        ui.add_space(8.0);
        settings_card(pal).show(ui, |ui| {
            ui.label(
                RichText::new(format!("Konfigurasi {}", p.label()))
                    .size(13.0)
                    .strong()
                    .color(pal.text),
            );
            ui.label(RichText::new(p.short_hint()).size(11.5).color(pal.muted));
            ui.add_space(8.0);

            if p.uses_custom_base_url() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Base URL:").size(12.0).color(pal.text));
                    if let Some(url_ref) = self.config.ai.base_url_mut(p) {
                        if ui
                            .add_sized(
                                [ui.available_width().clamp(160.0, 320.0), 26.0],
                                egui::TextEdit::singleline(url_ref).hint_text(p.default_base_url()),
                            )
                            .changed()
                        {
                            *config_changed = true;
                        }
                    }
                    if ui.add(secondary_button("Default", pal)).clicked() {
                        if let Some(url_ref) = self.config.ai.base_url_mut(p) {
                            *url_ref = p.default_base_url().to_string();
                            *config_changed = true;
                        }
                    }
                });
                ui.add_space(6.0);
            }

            if let Some(key_ref) = self.config.ai.api_key_mut(p) {
                let key_lbl = if p == AiProvider::CustomOpenAi {
                    "API Key (opsional):"
                } else {
                    "API Key:"
                };
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(key_lbl).size(12.0).color(pal.text));
                    let field_w = (ui.available_width() - 185.0).clamp(150.0, 290.0);
                    if ui
                        .add_sized(
                            [field_w, 26.0],
                            egui::TextEdit::singleline(key_ref)
                                .password(!self.show_ai_api_key)
                                .hint_text("Tempel API key di sini..."),
                        )
                        .changed()
                    {
                        *config_changed = true;
                    }
                    let eye_lbl = if self.show_ai_api_key { "Tutup" } else { "Lihat" };
                    if ui.add(secondary_button(eye_lbl, pal)).clicked() {
                        self.show_ai_api_key = !self.show_ai_api_key;
                    }
                    if ui.add(secondary_button("Tempel", pal)).clicked() {
                        if let Ok(mut cb) = arboard::Clipboard::new() {
                            if let Ok(txt) = cb.get_text() {
                                *key_ref = txt.trim().to_string();
                                *config_changed = true;
                            }
                        }
                    }
                    if !key_ref.is_empty() && ui.add(secondary_button("Hapus", pal)).clicked() {
                        key_ref.clear();
                        *config_changed = true;
                    }
                });
                ui.add_space(6.0);
            }

            ui.horizontal_wrapped(|ui| {
                let is_auto = self.config.ai.is_auto_model_selected(p);
                let auto_fill = if is_auto {
                    Color32::from_rgba_unmultiplied(pal.accent.r(), pal.accent.g(), pal.accent.b(), 30)
                } else {
                    pal.control
                };
                let auto_stroke = if is_auto {
                    Stroke::new(1.5_f32, pal.accent)
                } else {
                    Stroke::new(1.0_f32, pal.control_border)
                };
                let auto_col = if is_auto { pal.accent } else { pal.text };
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("★ Otomatis (Terbaik & Hemat)")
                                .size(12.0)
                                .strong()
                                .color(auto_col),
                        )
                        .fill(auto_fill)
                        .stroke(auto_stroke)
                        .corner_radius(CornerRadius::same(8)),
                    )
                    .on_hover_text("Deteksi model aktif terbaru yang paling cepat & murah secara otomatis, dan otomatis pindah jika ada model lama yang ditutup.")
                    .clicked()
                {
                    *self.config.ai.model_mut(p) = "auto".to_string();
                    *config_changed = true;
                }

                if self.discovering_ai_models {
                    ui.spinner();
                    ui.label(RichText::new("Mendeteksi model...").size(11.5).color(pal.muted));
                } else if ui.add(secondary_button("Deteksi Model", pal)).clicked() {
                    self.start_discover_ai_models(ctx);
                }
            });

            ui.add_space(5.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Manual (opsional):").size(11.5).color(pal.muted));
                let model_ref = self.config.ai.model_mut(p);
                if ui
                    .add_sized(
                        [240.0, 26.0],
                        egui::TextEdit::singleline(model_ref)
                            .hint_text("Otomatis (kosongkan atau ketik 'auto')"),
                    )
                    .changed()
                {
                    *config_changed = true;
                }
            });

            let discovered_opt = self.discovered_ai_models.get(&p).cloned();
            if let Some(live_list) = discovered_opt.filter(|l| !l.is_empty()) {
                ui.add_space(5.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Model aktif ditemukan:").size(11.0).color(pal.micro));
                    for (idx, m) in live_list.iter().take(6).enumerate() {
                        let chosen = self.config.ai.model(p).trim() == m;
                        let chip_lbl = if idx == 0 {
                            format!("★ {m}")
                        } else {
                            m.clone()
                        };
                        if ui.selectable_label(chosen, chip_lbl).clicked() {
                            *self.config.ai.model_mut(p) = m.clone();
                            *config_changed = true;
                        }
                    }
                });
            } else {
                let presets: Vec<&'static str> = p
                    .suggested_models()
                    .iter()
                    .copied()
                    .filter(|&m| m != "auto")
                    .collect();
                if !presets.is_empty() {
                    ui.add_space(5.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Contoh model:").size(11.0).color(pal.micro));
                        for preset in presets {
                            let chosen = self.config.ai.model(p).trim() == preset;
                            if ui.selectable_label(chosen, preset).clicked() {
                                *self.config.ai.model_mut(p) = preset.to_string();
                                *config_changed = true;
                            }
                        }
                    });
                }
            }

            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                if self.testing_ai_conn {
                    ui.spinner();
                    ui.label(RichText::new("Menguji koneksi AI...").size(12.0).color(pal.muted));
                } else if ui.add(secondary_button("Tes Koneksi AI", pal)).clicked() {
                    self.start_test_ai_connection(ctx);
                }
                if let Some((ok, msg)) = &self.ai_conn_feedback {
                    let col = if *ok { STATUS_GREEN } else { STATUS_RED };
                    ui.label(RichText::new(msg).size(11.5).color(col));
                }
            });
        });

        ui.add_space(8.0);
        settings_card(pal).show(ui, |ui| {
            ui.label(
                RichText::new("Preferensi Analisis Viral")
                    .size(13.0)
                    .strong()
                    .color(pal.text),
            );
            ui.add_space(6.0);

            ui.label(RichText::new("Fokus Gaya Konten:").size(11.5).color(pal.muted));
            ui.horizontal_wrapped(|ui| {
                for style in ViralStylePreset::ALL {
                    let chosen = self.config.ai.viral_style == style;
                    if ui.selectable_label(chosen, style.label()).clicked() {
                        self.config.ai.viral_style = style;
                        *config_changed = true;
                    }
                }
            });

            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Target Durasi Klip:").size(11.5).color(pal.muted));
                for secs in [30_u32, 60, 90, 120] {
                    let chosen = self.config.ai.viral_target_secs == secs;
                    if ui.selectable_label(chosen, format!("{secs} dtk")).clicked() {
                        self.config.ai.viral_target_secs = secs;
                        *config_changed = true;
                    }
                }

                ui.add_space(10.0);
                ui.label(RichText::new("Jumlah Klip:").size(11.5).color(pal.muted));
                for cnt in [3_usize, 5, 8] {
                    let chosen = self.config.ai.viral_max_clips == cnt;
                    if ui.selectable_label(chosen, format!("{cnt} klip")).clicked() {
                        self.config.ai.viral_max_clips = cnt;
                        *config_changed = true;
                    }
                }
            });

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if toggle_switch(ui, &mut self.config.ai.use_heatmap_boost, pal).changed() {
                    *config_changed = true;
                }
                ui.label(
                    RichText::new("Gabungkan sinyal grafik Most Replayed YouTube ke AI")
                        .size(12.0)
                        .color(pal.text),
                );
            });
        });
    }

    fn render_ollama_local_setup_card(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        config_changed: &mut bool,
    ) {
        let mut trigger_rescan = false;
        let mut trigger_install_model: Option<String> = None;
        let mut trigger_cancel = false;
        let mut trigger_use_model: Option<String> = None;
        let mut trigger_delete_model: Option<String> = None;

        settings_card(pal).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new("AI Lokal Otomatis (Deteksi RAM & VRAM)")
                            .size(13.0)
                            .strong()
                            .color(pal.text),
                    );
                    if self.probing_local_ai && self.local_hardware.is_none() {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(
                                RichText::new(
                                    "Memindai spesifikasi GPU/VRAM, RAM, dan status Ollama...",
                                )
                                .size(11.5)
                                .color(pal.muted),
                            );
                        });
                    } else if let Some(hw) = &self.local_hardware {
                        ui.label(
                            RichText::new(hw.hardware_summary_line())
                                .size(11.5)
                                .color(pal.text),
                        );
                    }
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if self.probing_local_ai {
                        ui.spinner();
                    } else if ui.add(secondary_button("Scan Ulang PC", pal)).clicked() {
                        trigger_rescan = true;
                    }
                    let (ollama_badge, ollama_col) = if self.ollama_status.server_running {
                        ("✓ Ollama Aktif", STATUS_GREEN)
                    } else if self.ollama_status.binary_path.is_some() {
                        let txt = if self.ollama_status.binary_managed_by_clipper {
                            "✓ Ollama Portable (Auto-Start)"
                        } else {
                            "✓ Ollama Sistem (Auto-Start)"
                        };
                        (txt, STATUS_CYAN)
                    } else {
                        ("○ Ollama Belum Terpasang", STATUS_AMBER)
                    };
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(
                            ollama_col.r(),
                            ollama_col.g(),
                            ollama_col.b(),
                            20,
                        ))
                        .stroke(Stroke::new(1.0_f32, ollama_col))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(ollama_badge)
                                    .size(11.0)
                                    .strong()
                                    .color(ollama_col),
                            );
                        });
                });
            });

            if let Some(hw) = self.local_hardware.clone() {
                let options = curated_models_for_hardware(&hw);
                if self.selected_ollama_install_model.trim().is_empty() {
                    self.selected_ollama_install_model = hw.primary_model_id().to_string();
                }
                let selected_id = self.selected_ollama_install_model.clone();
                let selected_opt = options
                    .iter()
                    .find(|o| o.id == selected_id)
                    .unwrap_or(&options[0]);
                let model_installed = self.ollama_status.has_model(selected_opt.id);

                ui.add_space(8.0);
                egui::Frame::new()
                    .fill(pal.input_bg)
                    .stroke(Stroke::new(1.0_f32, pal.control_border))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!("Tier PC: {}", hw.tier_label()))
                                    .size(11.5)
                                    .strong()
                                    .color(pal.accent),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "· Context otomatis {}K token",
                                    hw.recommended_num_ctx() / 1024
                                ))
                                .size(11.0)
                                .color(pal.muted),
                            );
                        });
                        ui.add_space(4.0);

                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Model Unduhan:").size(12.0).color(pal.text));
                            egui::ComboBox::from_id_salt("ollama_tier_model_combo")
                                .selected_text(
                                    RichText::new(format!(
                                        "{} (~{:.1} GB) — {}",
                                        selected_opt.id,
                                        selected_opt.size_gb,
                                        selected_opt.role_badge
                                    ))
                                    .size(11.5)
                                    .strong()
                                    .color(pal.text),
                                )
                                .width(ui.available_width().clamp(240.0, 440.0))
                                .show_ui(ui, |ui| {
                                    for opt in &options {
                                        let installed_tag =
                                            if self.ollama_status.has_model(opt.id) {
                                                " [Terpasang]"
                                            } else {
                                                ""
                                            };
                                        let label = format!(
                                            "{} (~{:.1} GB, min {} GB VRAM) · {}{}",
                                            opt.id,
                                            opt.size_gb,
                                            opt.min_vram_gb,
                                            opt.role_badge,
                                            installed_tag
                                        );
                                        ui.selectable_value(
                                            &mut self.selected_ollama_install_model,
                                            opt.id.to_string(),
                                            label,
                                        );
                                    }
                                });
                        });

                        ui.add_space(3.0);
                        ui.label(
                            RichText::new(selected_opt.summary)
                                .size(11.0)
                                .color(pal.muted),
                        );

                        if hw.is_cpu_fallback() {
                            ui.add_space(3.0);
                            ui.label(
                                RichText::new(
                                    "Catatan: PC tidak memiliki GPU diskrit VRAM besar sehingga inferensi berjalan di CPU (lebih lambat). Untuk hasil instan di PC ringan, Anda juga bisa memakai Gemini API gratis.",
                                )
                                .size(11.0)
                                .color(STATUS_AMBER),
                            );
                        }

                        if let Some(free_gb) = hw.free_disk_gb {
                            let need_gb = selected_opt.size_gb.ceil() as u64 + 2;
                            if !model_installed && free_gb < need_gb {
                                ui.add_space(3.0);
                                ui.label(
                                    RichText::new(format!(
                                        "Peringatan: Sisa ruang disk {free_gb} GB terdeteksi hampir penuh (disarankan minimal {need_gb} GB bebas)."
                                    ))
                                    .size(11.0)
                                    .color(STATUS_RED),
                                );
                            }
                        }

                        ui.add_space(8.0);
                        ui.horizontal_wrapped(|ui| {
                            if self.installing_ollama {
                                ui.spinner();
                                ui.label(
                                    RichText::new(&self.ollama_setup_status)
                                        .size(11.5)
                                        .color(pal.text),
                                );
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("× Batal")
                                                .size(11.5)
                                                .strong()
                                                .color(Color32::WHITE),
                                        )
                                        .fill(STATUS_RED)
                                        .corner_radius(CornerRadius::same(7)),
                                    )
                                    .clicked()
                                {
                                    trigger_cancel = true;
                                }
                            } else if model_installed && self.ollama_status.binary_path.is_some() {
                                if ui
                                    .add(lime_button(&format!(
                                        "✓ Pakai Model {}",
                                        selected_opt.id
                                    )))
                                    .clicked()
                                {
                                    trigger_use_model = Some(selected_opt.id.to_string());
                                }
                            } else {
                                let est_size = lookup_model_size_gb(selected_opt.id)
                                    .unwrap_or(selected_opt.size_gb);
                                let cta = if self.ollama_status.binary_path.is_none()
                                    && !self.ollama_status.server_running
                                {
                                    format!(
                                        "⬇ Pasang Ollama & Unduh {} (~{est_size:.1} GB + engine)",
                                        selected_opt.id
                                    )
                                } else {
                                    format!(
                                        "⬇ Unduh Model {} (~{est_size:.1} GB)",
                                        selected_opt.id
                                    )
                                };
                                if ui.add(lime_button(&cta)).clicked() {
                                    trigger_install_model = Some(selected_opt.id.to_string());
                                }
                            }
                        });

                        if self.installing_ollama {
                            if let Some(pct) = self.ollama_setup_percent {
                                ui.add_space(5.0);
                                ui.add(
                                    egui::ProgressBar::new((pct / 100.0).clamp(0.0, 1.0))
                                        .desired_width(ui.available_width())
                                        .text(format!("{pct:.0}%")),
                                );
                            }
                        } else if !self.ollama_setup_status.is_empty()
                            && self.ollama_setup_error.is_none()
                        {
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(&self.ollama_setup_status)
                                    .size(11.0)
                                    .color(STATUS_GREEN),
                            );
                        }
                        if let Some(err) = &self.ollama_setup_error {
                            ui.add_space(4.0);
                            ui.label(RichText::new(err).size(11.0).color(STATUS_RED));
                        }
                    });

                if !self.ollama_status.installed_models.is_empty() {
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(format!(
                            "Model Lokal Terpasang ({}):",
                            self.ollama_status.installed_models.len()
                        ))
                        .size(11.5)
                        .color(pal.muted),
                    );
                    ui.add_space(4.0);
                    for m in &self.ollama_status.installed_models {
                        let active = self
                            .config
                            .ai
                            .model(AiProvider::Ollama)
                            .trim()
                            .eq_ignore_ascii_case(&m.name);
                        let busy_del =
                            self.deleting_ollama_model.as_deref() == Some(m.name.as_str());
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!("• {} ({:.1} GB)", m.name, m.size_gb()))
                                    .size(11.5)
                                    .color(if active { pal.accent } else { pal.text }),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if busy_del {
                                    ui.spinner();
                                } else if ui
                                    .add_enabled(
                                        !self.installing_ollama,
                                        egui::Button::new(
                                            RichText::new("Hapus").size(10.5).color(STATUS_RED),
                                        )
                                        .fill(pal.control)
                                        .stroke(Stroke::new(1.0_f32, pal.control_border))
                                        .corner_radius(CornerRadius::same(6)),
                                    )
                                    .clicked()
                                {
                                    trigger_delete_model = Some(m.name.clone());
                                }
                                let use_lbl = if active { "Dipakai ✓" } else { "Pakai" };
                                if ui.selectable_label(active, use_lbl).clicked() {
                                    trigger_use_model = Some(m.name.clone());
                                }
                            });
                        });
                    }
                }
            }
        });

        if trigger_rescan {
            self.start_probe_local_ai(ctx, true);
        }
        if trigger_cancel {
            self.cancel_ollama_setup();
        }
        if let Some(m) = trigger_install_model {
            self.start_ollama_setup_and_pull(ctx, m);
        }
        if let Some(m) = trigger_use_model {
            *self.config.ai.model_mut(AiProvider::Ollama) = m.clone();
            self.last_resolved_ai_model.insert(AiProvider::Ollama, m);
            *config_changed = true;
        }
        if let Some(m) = trigger_delete_model {
            self.start_delete_ollama_model(ctx, m);
        }
    }

    fn render_settings_render_tab(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        config_changed: &mut bool,
        tools_reprobe_needed: &mut bool,
    ) {
        settings_card(pal).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("Akselerasi GPU (Render Video)")
                            .size(13.0)
                            .strong()
                            .color(pal.text),
                    );
                    if self.probing_gpu {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(
                                RichText::new("Mendeteksi encoder GPU...")
                                    .size(11.5)
                                    .color(pal.muted),
                            );
                        });
                    } else if !self.available_gpu_encoders.is_empty() {
                        let list = self
                            .available_gpu_encoders
                            .iter()
                            .map(|e| e.display_label())
                            .collect::<Vec<_>>()
                            .join(", ");
                        ui.label(
                            RichText::new(format!("✓ GPU Siap: {list}"))
                                .size(11.5)
                                .color(STATUS_GREEN),
                        );
                    } else {
                        ui.label(
                            RichText::new(
                                "○ Tidak ada encoder GPU terdeteksi — menggunakan CPU (libx264)",
                            )
                            .size(11.5)
                            .color(pal.muted),
                        );
                    }
                });

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    egui::ComboBox::from_id_salt("encoder_combo")
                        .selected_text(
                            RichText::new(self.config.video_encoder.label())
                                .size(12.0)
                                .strong(),
                        )
                        .width(190.0)
                        .show_ui(ui, |ui| {
                            for pref in VideoEncoderPreference::ALL {
                                let available = match pref {
                                    VideoEncoderPreference::Auto | VideoEncoderPreference::Cpu => {
                                        true
                                    }
                                    VideoEncoderPreference::Nvenc => {
                                        self.available_gpu_encoders.contains(&GpuEncoder::Nvenc)
                                    }
                                    VideoEncoderPreference::Amf => {
                                        self.available_gpu_encoders.contains(&GpuEncoder::Amf)
                                    }
                                    VideoEncoderPreference::Qsv => {
                                        self.available_gpu_encoders.contains(&GpuEncoder::Qsv)
                                    }
                                    VideoEncoderPreference::VideoToolbox => self
                                        .available_gpu_encoders
                                        .contains(&GpuEncoder::VideoToolbox),
                                };
                                let item_text = if available {
                                    pref.label().to_string()
                                } else {
                                    format!("{} — tidak terdeteksi", pref.label())
                                };
                                if ui
                                    .selectable_value(
                                        &mut self.config.video_encoder,
                                        pref,
                                        item_text,
                                    )
                                    .clicked()
                                {
                                    *config_changed = true;
                                }
                            }
                        });
                });
            });
            ui.add_space(4.0);
            ui.label(
                RichText::new(
                    "Saat Potong Presisi atau Rasio 9:16 aktif, GPU (NVENC, AMF, QuickSync, VideoToolbox) mengambil alih encode video agar CPU lebih ringan. Jika GPU gagal, Clipper otomatis beralih ke CPU.",
                )
                .size(11.5)
                .color(pal.micro),
            );
        });

        ui.add_space(8.0);
        settings_card(pal).show(ui, |ui| {
            let avail_mb = detect_available_ram_mb();
            let eff_limit = compute_adaptive_parallel_render_limit(
                self.config.max_parallel_renders,
                avail_mb,
                self.active_encoder(),
            );
            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("Render Paralel (Hingga 4 Klip Bersamaan)")
                            .size(13.0)
                            .strong()
                            .color(pal.text),
                    );
                    ui.label(
                        RichText::new(format!(
                            "Aktif saat ini: {eff_limit} proses paralel (RAM tersedia: {:.1} GB, encoder: {}).",
                            avail_mb as f64 / 1024.0,
                            self.active_encoder().short_label()
                        ))
                        .size(11.5)
                        .color(STATUS_GREEN),
                    );
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    for (val, lbl) in [
                        (4_u8, "4"),
                        (3_u8, "3"),
                        (2_u8, "2"),
                        (1_u8, "1"),
                        (0_u8, "Auto"),
                    ] {
                        let sel = self.config.max_parallel_renders == val;
                        if ui
                            .selectable_label(sel, RichText::new(lbl).strong())
                            .clicked()
                        {
                            self.config.max_parallel_renders = val;
                            *config_changed = true;
                        }
                    }
                });
            });
            ui.add_space(3.0);
            ui.label(
                RichText::new("Mode Auto secara cerdas memilih 1–4 klip paralel menyesuaikan sisa memori RAM PC agar tetap kencang tanpa macet.")
                    .size(11.0)
                    .color(pal.micro),
            );
        });

        ui.add_space(8.0);
        settings_card(pal).show(ui, |ui| {
            ui.label(
                RichText::new("Gaya Subtitle Bawaan (4 Preset × 4 Mode Kemunculan)")
                    .size(13.0)
                    .strong()
                    .color(pal.text),
            );
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                for preset in SubtitleStylePreset::ALL {
                    let sel = self.config.subtitle_style.preset == preset;
                    if ui
                        .selectable_label(sel, RichText::new(preset.label()).strong())
                        .on_hover_text(preset.short_desc())
                        .clicked()
                    {
                        self.config.subtitle_style.apply_preset(preset);
                        *config_changed = true;
                    }
                }
            });
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Mode Kemunculan:").size(11.5).color(pal.muted));
                for mode in SubtitleDisplayMode::ALL {
                    let sel = self.config.subtitle_style.display_mode == mode;
                    if ui
                        .selectable_label(sel, mode.label())
                        .on_hover_text(mode.short_desc())
                        .clicked()
                    {
                        self.config.subtitle_style.display_mode = mode;
                        *config_changed = true;
                    }
                }
            });
            ui.add_space(4.0);
            ui.label(
                RichText::new("Kustomisasi penuh (font, warna, tebal outline, lebar kotak, posisi seret & geser timing) juga bisa langsung diubah per klip di tab Editor.")
                    .size(11.0)
                    .color(pal.micro),
            );
        });

        ui.add_space(8.0);
        settings_card(pal).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("AI Auto Caption (Gaya CapCut / Whisper.cpp)")
                            .size(13.0)
                            .strong()
                            .color(pal.text),
                    );
                    if self.tools.whisper_ready() && self.tools.whisper_model_matches_preset {
                        let mver = self
                            .tools
                            .whisper_model
                            .version
                            .as_deref()
                            .unwrap_or("Siap");
                        ui.label(
                            RichText::new(format!("✓ AI Caption Siap (whisper-cli + {mver})"))
                                .size(11.5)
                                .color(STATUS_GREEN),
                        );
                    } else if self.tools.whisper_ready() {
                        let mver = self
                            .tools
                            .whisper_model
                            .version
                            .as_deref()
                            .unwrap_or("Base");
                        ui.label(
                            RichText::new(format!(
                                "! Aktif: {mver} — upgrade ke {} agar transkripsi jauh lebih akurat.",
                                self.config.whisper_model.short_label()
                            ))
                            .size(11.5)
                            .color(STATUS_AMBER),
                        );
                    } else {
                        ui.label(
                            RichText::new(
                                "○ Belum terpasang — pasang 1-klik untuk auto caption offline saat YouTube tanpa subtitle atau video lokal.",
                            )
                            .size(11.5)
                            .color(pal.muted),
                        );
                    }
                });

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let needs_install_or_upgrade =
                        !self.tools.whisper_ready() || !self.tools.whisper_model_matches_preset;
                    if self.installing_whisper {
                        ui.spinner();
                    } else if needs_install_or_upgrade {
                        let btn_lbl = if !self.tools.whisper_ready() {
                            format!("Pasang {}", self.config.whisper_model.short_label())
                        } else {
                            format!("Upgrade {}", self.config.whisper_model.short_label())
                        };
                        if ui.add(lime_button(&btn_lbl)).clicked() {
                            self.start_install_whisper(ctx);
                        }
                    }
                });
            });

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Model AI:").size(12.0).color(pal.muted));
                egui::ComboBox::from_id_salt("whisper_model_combo")
                    .selected_text(
                        RichText::new(self.config.whisper_model.label())
                            .size(12.0)
                            .strong(),
                    )
                    .width(270.0)
                    .show_ui(ui, |ui| {
                        for preset in WhisperModelPreset::ALL {
                            if ui
                                .selectable_value(
                                    &mut self.config.whisper_model,
                                    preset,
                                    preset.label(),
                                )
                                .clicked()
                            {
                                *config_changed = true;
                                *tools_reprobe_needed = true;
                            }
                        }
                    });
            });

            if self.installing_whisper {
                ui.add_space(6.0);
                let frac = self.whisper_install_percent.unwrap_or(0.0) / 100.0;
                ui.add(
                    egui::ProgressBar::new(frac)
                        .fill(pal.accent)
                        .text(self.whisper_install_status.clone()),
                );
            }
            if let Some(err) = &self.whisper_install_error {
                ui.add_space(4.0);
                ui.label(RichText::new(err).color(STATUS_RED).size(11.5));
            }

            ui.add_space(6.0);
            ui.label(
                RichText::new(
                    "Tip: Large-v3-Turbo (~547 MB) sangat disarankan untuk Bahasa Indonesia & istilah gaming agar kata tidak meleset. Pilih bahasa 'Indonesia' di Sub jika dialog utama Bahasa Indonesia.",
                )
                .size(11.0)
                .color(pal.micro),
            );

            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                let w_txt = if self.tools.whisper.found {
                    "✓ whisper-cli"
                } else {
                    "○ whisper-cli"
                };
                ui.label(
                    RichText::new(w_txt).size(11.5).color(if self.tools.whisper.found {
                        STATUS_GREEN
                    } else {
                        pal.muted
                    }),
                );
                if self.config.custom_whisper.is_some() && ui.small_button("Reset").clicked() {
                    self.config.custom_whisper = None;
                    *config_changed = true;
                    *tools_reprobe_needed = true;
                }
                if ui.small_button("Pilih whisper-cli...").clicked() {
                    if let Some(f) = rfd::FileDialog::new().pick_file() {
                        self.config.custom_whisper = Some(f);
                        *config_changed = true;
                        *tools_reprobe_needed = true;
                    }
                }

                ui.add_space(10.0);
                let m_txt = if self.tools.whisper_model.found {
                    "✓ model .bin"
                } else {
                    "○ model .bin"
                };
                ui.label(
                    RichText::new(m_txt)
                        .size(11.5)
                        .color(if self.tools.whisper_model.found {
                            STATUS_GREEN
                        } else {
                            pal.muted
                        }),
                );
                if self.config.custom_whisper_model.is_some()
                    && ui.small_button("Reset Model").clicked()
                {
                    self.config.custom_whisper_model = None;
                    *config_changed = true;
                    *tools_reprobe_needed = true;
                }
                if ui.small_button("Pilih model...").clicked() {
                    if let Some(f) = rfd::FileDialog::new()
                        .add_filter("GGML Model", &["bin"])
                        .pick_file()
                    {
                        self.config.custom_whisper_model = Some(f);
                        *config_changed = true;
                        *tools_reprobe_needed = true;
                    }
                }
            });
        });
    }

    fn render_settings_storage_tab(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
    ) {
        if self.storage_breakdown.is_none() && !self.scanning_storage {
            self.start_scan_storage(ctx);
        }

        settings_card(pal).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("Manajemen Penyimpanan & Cache")
                            .size(13.5)
                            .strong()
                            .color(pal.text),
                    );
                    ui.label(
                        RichText::new("Pantau pemakaian ruang disk Clipper dan bersihkan file cache unduhan atau media sementara kapan saja.")
                            .size(11.5)
                            .color(pal.muted),
                    );
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if self.scanning_storage {
                        ui.spinner();
                    } else if ui.add(secondary_button("Hitung Ulang", pal)).clicked() {
                        self.storage_feedback = None;
                        self.start_scan_storage(ctx);
                    }
                });
            });

            if let Some(ref msg) = self.storage_feedback {
                ui.add_space(6.0);
                ui.label(RichText::new(msg).size(11.5).strong().color(STATUS_GREEN));
            }
        });

        ui.add_space(8.0);
        if let Some(ref b) = self.storage_breakdown.clone() {
            settings_card(pal).show(ui, |ui| {
                let rows = [
                    (
                        "Cache Unduhan & File Sementara",
                        b.download_cache,
                        "File .part, .ytdl, subtitle mentah, & sisa pembaruan.",
                    ),
                    (
                        "Cache Media Editor (Video Dasar)",
                        b.editor_media_cache,
                        "Salinan klip dasar untuk edit ulang caption tanpa unduh ulang.",
                    ),
                    (
                        "Alat Inti & Model Whisper AI",
                        b.tools_bin_and_models,
                        "yt-dlp, ffmpeg, deno, whisper-cli & model transkripsi .bin.",
                    ),
                    (
                        "AI Lokal (Ollama & Model LLM)",
                        b.local_ai_ollama,
                        "Runtime Ollama portable & bobot model LLM lokal.",
                    ),
                    (
                        "Folder Output Video Hasil",
                        b.output_folder,
                        "Total ukuran seluruh klip & video jadi di folder tujuan utama.",
                    ),
                ];

                for (title, cat, desc) in rows {
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new(title).size(12.5).strong().color(pal.text));
                            ui.label(RichText::new(desc).size(11.0).color(pal.micro));
                        });
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{} ({} file)",
                                    format_bytes_human(cat.bytes),
                                    cat.file_count
                                ))
                                .monospace()
                                .size(12.0)
                                .strong()
                                .color(pal.accent),
                            );
                        });
                    });
                    ui.add_space(6.0);
                }

                if b.total_disk_bytes > 0 {
                    ui.separator();
                    ui.add_space(4.0);
                    let used = b.total_disk_bytes.saturating_sub(b.free_disk_bytes);
                    let frac = (used as f64 / b.total_disk_bytes as f64) as f32;
                    ui.label(
                        RichText::new(format!(
                            "Sisa ruang disk kosong: {} dari {}",
                            format_bytes_human(b.free_disk_bytes),
                            format_bytes_human(b.total_disk_bytes)
                        ))
                        .size(11.5)
                        .color(pal.muted),
                    );
                    ui.add_space(4.0);
                    ui.add(egui::ProgressBar::new(frac.clamp(0.0, 1.0)).fill(STATUS_CYAN));
                }
            });

            ui.add_space(8.0);
            settings_card(pal).show(ui, |ui| {
                ui.label(
                    RichText::new("Tindakan Pembersihan Aman")
                        .size(13.0)
                        .strong()
                        .color(pal.text),
                );
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    if ui.add(lime_button("Bersihkan Cache Unduhan")).clicked() {
                        let res = clean_download_cache(&self.config.download_dir);
                        self.storage_feedback = Some(format!(
                            "✓ Cache unduhan dibersihkan ({} file, membebaskan {}).",
                            res.deleted_files,
                            format_bytes_human(res.freed_bytes)
                        ));
                        self.start_scan_storage(ctx);
                    }
                    if ui
                        .add(secondary_button("Bersihkan Cache Media Tak Terpakai", pal))
                        .clicked()
                    {
                        let active_ids: HashSet<String> =
                            self.projects.iter().map(|p| p.id.clone()).collect();
                        let res = clean_editor_media_cache(&active_ids, false);
                        self.storage_feedback = Some(format!(
                            "✓ Cache media tak terpakai dibersihkan ({} file, membebaskan {}).",
                            res.deleted_files,
                            format_bytes_human(res.freed_bytes)
                        ));
                        self.start_scan_storage(ctx);
                    }
                    if ui
                        .add(secondary_button("Hapus Semua Cache Media Editor", pal))
                        .clicked()
                    {
                        let empty = HashSet::new();
                        let res = clean_editor_media_cache(&empty, true);
                        self.storage_feedback = Some(format!(
                            "✓ Seluruh cache media Editor dibersihkan ({} file, membebaskan {}).",
                            res.deleted_files,
                            format_bytes_human(res.freed_bytes)
                        ));
                        self.start_scan_storage(ctx);
                    }
                });
            });
        }
    }

    fn render_settings_general_tab(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        config_changed: &mut bool,
    ) {
        settings_card(pal).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new("Folder Output Default")
                            .size(13.0)
                            .strong()
                            .color(pal.text),
                    );
                    ui.label(
                        RichText::new(self.config.download_dir.display().to_string())
                            .monospace()
                            .size(11.5)
                            .color(pal.muted),
                    );
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.add(secondary_button("Buka Folder", pal)).clicked() {
                        open_folder_in_explorer(&self.config.download_dir);
                    }
                    if ui.add(secondary_button("Ubah Folder...", pal)).clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.config.download_dir = dir;
                            self.refresh_results_cache();
                            *config_changed = true;
                        }
                    }
                });
            });
        });

        ui.add_space(8.0);
        settings_card(pal).show(ui, |ui| {
            ui.horizontal(|ui| {
                if toggle_switch(ui, &mut self.config.copy_to_export_dir, pal).changed() {
                    *config_changed = true;
                }
                ui.label(
                    RichText::new("Folder Export Sendiri (Salin Otomatis Klip Jadi)")
                        .size(13.0)
                        .strong()
                        .color(pal.text),
                );
            });
            ui.add_space(4.0);
            let exp_txt = self
                .config
                .custom_export_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "Belum dipilih".to_string());
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(exp_txt).monospace().size(11.5).color(pal.muted));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if let Some(ref exp_dir) = self.config.custom_export_dir {
                        if ui.add(secondary_button("Buka Export", pal)).clicked() {
                            open_folder_in_explorer(exp_dir);
                        }
                    }
                    if ui.add(secondary_button("Pilih Folder Export...", pal)).clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.config.custom_export_dir = Some(dir);
                            self.config.copy_to_export_dir = true;
                            *config_changed = true;
                        }
                    }
                });
            });
            ui.label(
                RichText::new("Setiap klip yang selesai dirender atau diekspor ulang dari Editor langsung disalin ke folder ini (bersama file .srt jika ada).")
                    .size(11.0)
                    .color(pal.micro),
            );
        });

        ui.add_space(8.0);
        settings_card(pal).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("Cookies Browser")
                            .size(13.0)
                            .strong()
                            .color(pal.text),
                    );
                    ui.label(
                        RichText::new(
                            "Atasi error anti-bot / 18+ / member YouTube (tutup browser bila muncul error lock).",
                        )
                        .size(11.5)
                        .color(pal.micro),
                    );
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    egui::ComboBox::from_id_salt("cookies_combo")
                        .selected_text(
                            RichText::new(self.config.browser_cookies.label())
                                .size(12.0)
                                .strong(),
                        )
                        .width(155.0)
                        .show_ui(ui, |ui| {
                            for src in BrowserCookieSource::ALL {
                                if ui
                                    .selectable_value(
                                        &mut self.config.browser_cookies,
                                        src,
                                        src.label(),
                                    )
                                    .clicked()
                                {
                                    *config_changed = true;
                                }
                            }
                        });
                });
            });
        });

        ui.add_space(8.0);
        settings_card(pal).show(ui, |ui| {
            ui.label(
                RichText::new("Preferensi Aplikasi")
                    .size(13.0)
                    .strong()
                    .color(pal.text),
            );
            ui.add_space(6.0);

            ui.spacing_mut().item_spacing.y = 8.0;
            ui.horizontal(|ui| {
                if toggle_switch(ui, &mut self.config.subfolder_per_video, pal).changed() {
                    *config_changed = true;
                }
                ui.label(
                    RichText::new("Simpan hasil ke subfolder otomatis per judul video")
                        .size(12.0)
                        .color(pal.text),
                );
            });
            ui.horizontal(|ui| {
                if toggle_switch(ui, &mut self.config.notify_sound, pal).changed() {
                    *config_changed = true;
                }
                ui.label(
                    RichText::new("Putar suara notifikasi saat unduhan selesai")
                        .size(12.0)
                        .color(pal.text),
                );
            });
            ui.horizontal(|ui| {
                if toggle_switch(ui, &mut self.config.auto_position_viral, pal).changed() {
                    *config_changed = true;
                }
                ui.label(
                    RichText::new(
                        "Otomatis posisikan Part 1 ke Momen Most Replayed #1 saat link dimuat",
                    )
                    .size(12.0)
                    .color(pal.text),
                );
            });
            ui.horizontal(|ui| {
                if toggle_switch(ui, &mut self.config.enable_ejs_remote, pal).changed() {
                    *config_changed = true;
                }
                ui.label(
                    RichText::new(
                        "Aktifkan --remote-components ejs:github (disarankan untuk Deno)",
                    )
                    .size(12.0)
                    .color(pal.text),
                );
            });
        });

        ui.add_space(8.0);
        settings_card(pal).show(ui, |ui| {
            ui.label(
                RichText::new("Integrasi Windows (Start Menu & Desktop)")
                    .size(13.0)
                    .strong()
                    .color(pal.text),
            );
            ui.label(
                RichText::new(
                    "Tambahkan Clipper ke Start Menu agar bisa dicari lewat tombol Windows (Win) seperti aplikasi terinstal.",
                )
                .size(11.5)
                .color(pal.muted),
            );
            ui.add_space(8.0);

            ui.horizontal(|ui| {
                if self.shortcut_status.start_menu_installed {
                    ui.label(
                        RichText::new("✓ Terpasang di Start Menu (bisa dicari lewat tombol Windows)")
                            .size(11.5)
                            .strong()
                            .color(STATUS_GREEN),
                    );
                } else {
                    ui.label(
                        RichText::new("○ Belum terpasang di Start Menu")
                            .size(11.5)
                            .color(pal.muted),
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if self.shortcut_busy {
                        ui.spinner();
                    } else if self.shortcut_status.start_menu_installed {
                        if ui.add(secondary_button("Hapus", pal)).clicked() {
                            self.start_windows_shortcut_action(
                                ctx,
                                WindowsShortcutAction::RemoveStartMenu,
                            );
                        }
                        if ui.add(secondary_button("Perbarui Lokasi", pal)).clicked() {
                            self.start_windows_shortcut_action(
                                ctx,
                                WindowsShortcutAction::InstallStartMenu,
                            );
                        }
                    } else if ui.add(lime_button("Tambahkan ke Start Menu")).clicked() {
                        self.start_windows_shortcut_action(
                            ctx,
                            WindowsShortcutAction::InstallStartMenu,
                        );
                    }
                });
            });

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if self.shortcut_status.desktop_installed {
                    ui.label(
                        RichText::new("✓ Shortcut Desktop terpasang")
                            .size(11.5)
                            .strong()
                            .color(STATUS_GREEN),
                    );
                } else {
                    ui.label(
                        RichText::new("○ Belum ada shortcut di Desktop")
                            .size(11.5)
                            .color(pal.muted),
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if !self.shortcut_busy {
                        if self.shortcut_status.desktop_installed {
                            if ui.add(secondary_button("Hapus Desktop", pal)).clicked() {
                                self.start_windows_shortcut_action(
                                    ctx,
                                    WindowsShortcutAction::RemoveDesktop,
                                );
                            }
                            if ui.add(secondary_button("Perbarui", pal)).clicked() {
                                self.start_windows_shortcut_action(
                                    ctx,
                                    WindowsShortcutAction::InstallDesktop,
                                );
                            }
                        } else if ui.add(secondary_button("+ Shortcut Desktop", pal)).clicked() {
                            self.start_windows_shortcut_action(
                                ctx,
                                WindowsShortcutAction::InstallDesktop,
                            );
                        }
                    }
                });
            });

            if let Some((ok, ref msg)) = self.shortcut_feedback {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(msg)
                        .size(11.5)
                        .color(if ok { STATUS_GREEN } else { STATUS_RED }),
                );
            }

            if let Some(ref exe) = self.shortcut_status.current_exe {
                ui.add_space(6.0);
                if self.shortcut_status.is_temporary_or_dev_exe {
                    ui.label(
                        RichText::new(format!(
                            "Catatan: File aplikasi saat ini berjalan dari folder sementara/Downloads/dev ({}). Disarankan memindahkannya ke folder permanen (mis. C:\\Apps\\Clipper\\) lalu klik \"Perbarui Lokasi\" agar shortcut tidak putus.",
                            exe.display()
                        ))
                        .size(11.0)
                        .color(STATUS_AMBER),
                    );
                } else {
                    ui.label(
                        RichText::new(format!("Lokasi exe: {}", exe.display()))
                            .monospace()
                            .size(10.5)
                            .color(pal.micro),
                    );
                }
            }
        });

        ui.add_space(8.0);
        settings_card(pal).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new(format!("Pembaruan Aplikasi (Saat ini: v{APP_VERSION})"))
                            .size(13.0)
                            .strong()
                            .color(pal.text),
                    );
                    if self.checking_update {
                        ui.label(
                            RichText::new("Memeriksa rilis terbaru di GitHub...")
                                .size(11.5)
                                .color(pal.muted),
                        );
                    } else if let Some(ref upd) = self.available_update {
                        ui.label(
                            RichText::new(format!(
                                "✓ Tersedia versi baru: v{} ({})",
                                upd.version, upd.asset_name
                            ))
                            .size(11.5)
                            .strong()
                            .color(STATUS_GREEN),
                        );
                    } else if self.last_update_check_done && self.update_error.is_none() {
                        ui.label(
                            RichText::new("✓ Anda sudah menggunakan Clipper versi terbaru.")
                                .size(11.5)
                                .color(STATUS_GREEN),
                        );
                    } else {
                        ui.label(
                            RichText::new("Unduh & pasang versi baru langsung dari dalam aplikasi.")
                                .size(11.5)
                                .color(pal.muted),
                        );
                    }
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if self.checking_update || self.downloading_update {
                        ui.spinner();
                    } else if self.available_update.is_some() {
                        if ui.add(lime_button("Unduh & Pasang Sekarang")).clicked() {
                            self.start_download_update(ctx);
                        }
                        if ui.add(secondary_button("Cek Ulang", pal)).clicked() {
                            self.start_check_for_update(ctx);
                        }
                    } else if ui.add(secondary_button("Cek Pembaruan", pal)).clicked() {
                        self.start_check_for_update(ctx);
                    }
                });
            });

            if self.downloading_update {
                ui.add_space(6.0);
                let frac = self.update_progress_pct.unwrap_or(0.0) / 100.0;
                ui.add(
                    egui::ProgressBar::new(frac)
                        .fill(pal.accent)
                        .text(self.update_status_text.clone()),
                );
            }
            if let Some(ref upd) = self.available_update {
                if !upd.release_notes.is_empty() {
                    ui.add_space(6.0);
                    egui::Frame::new()
                        .fill(pal.input_bg)
                        .stroke(Stroke::new(1.0_f32, pal.control_border))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            let notes: String = upd.release_notes.chars().take(400).collect();
                            ui.label(RichText::new(notes).size(11.0).color(pal.muted));
                        });
                }
            }
            if let Some(ref err) = self.update_error {
                ui.add_space(4.0);
                ui.label(RichText::new(err).size(11.5).color(STATUS_RED));
            }
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if toggle_switch(ui, &mut self.config.auto_check_updates, pal).changed() {
                    *config_changed = true;
                }
                ui.label(
                    RichText::new("Otomatis cek pembaruan saat Clipper dibuka")
                        .size(11.5)
                        .color(pal.text),
                );
            });
        });
    }

    fn render_ai_viral_section(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        total_dur: f64,
        downloading: bool,
        can_play: bool,
    ) {
        ui.add_space(8.0);
        let mut trigger_analyze = false;
        let mut trigger_cancel = false;
        let mut trigger_open_ai_settings = false;
        let mut trigger_open_transcript = false;
        let mut trigger_use_all = false;
        let mut picked_clip: Option<(AiViralClip, bool)> = None;
        let mut add_clip: Option<AiViralClip> = None;
        let mut ai_cfg_changed = false;

        egui::Frame::new()
            .fill(pal.input_bg)
            .stroke(Stroke::new(
                1.0_f32,
                Color32::from_rgba_unmultiplied(pal.accent.r(), pal.accent.g(), pal.accent.b(), 70),
            ))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
                    ui.label(
                        RichText::new("AI Pencari Momen Trending")
                            .size(12.5)
                            .strong()
                            .color(pal.accent),
                    );

                    let p = self.config.ai.provider;
                    let ai_ready = self.config.ai.is_active_ready();
                    let pill_txt = if ai_ready {
                        if !self.config.ai.is_auto_model_selected(p) {
                            format!("{} · {}", p.label(), self.config.ai.effective_model(p))
                        } else if let Some(resolved) = self.last_resolved_ai_model.get(&p) {
                            format!("{} · {resolved} (Auto)", p.label())
                        } else {
                            format!("{} · Otomatis", p.label())
                        }
                    } else {
                        format!("Atur {}", p.label())
                    };
                    let pill_col = if ai_ready { pal.text } else { STATUS_AMBER };
                    if ui
                        .add(
                            egui::Button::new(RichText::new(pill_txt).size(11.0).color(pill_col))
                                .fill(pal.control)
                                .stroke(Stroke::new(1.0_f32, pal.control_border))
                                .corner_radius(CornerRadius::same(6)),
                        )
                        .on_hover_text("Klik untuk mengganti provider atau API Key AI")
                        .clicked()
                    {
                        trigger_open_ai_settings = true;
                    }

                    egui::ComboBox::from_id_salt("home_viral_style_combo")
                        .selected_text(
                            RichText::new(self.config.ai.viral_style.label())
                                .size(11.0)
                                .color(pal.text),
                        )
                        .width(126.0)
                        .show_ui(ui, |ui| {
                            for style in ViralStylePreset::ALL {
                                if ui
                                    .selectable_value(
                                        &mut self.config.ai.viral_style,
                                        style,
                                        style.label(),
                                    )
                                    .clicked()
                                {
                                    ai_cfg_changed = true;
                                }
                            }
                        });

                    for secs in [30_u32, 60, 90] {
                        let chosen = self.config.ai.viral_target_secs == secs;
                        if ui
                            .selectable_label(chosen, format!("{secs}d"))
                            .clicked()
                        {
                            self.config.ai.viral_target_secs = secs;
                            ai_cfg_changed = true;
                        }
                    }

                    for cnt in [3_usize, 5, 8] {
                        let chosen = self.config.ai.viral_max_clips == cnt;
                        if ui
                            .selectable_label(chosen, format!("{cnt}x"))
                            .on_hover_text(format!("Minta {cnt} rekomendasi klip dari AI"))
                            .clicked()
                        {
                            self.config.ai.viral_max_clips = cnt;
                            ai_cfg_changed = true;
                        }
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if self.analyzing_ai_viral {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("× Batal").size(11.5).color(Color32::WHITE).strong(),
                                    )
                                    .fill(STATUS_RED)
                                    .corner_radius(CornerRadius::same(7)),
                                )
                                .clicked()
                            {
                                trigger_cancel = true;
                            }
                            ui.spinner();
                        } else if !ai_ready {
                            if ui
                                .add(lime_button("Atur Key AI").min_size(Vec2::new(96.0, 28.0)))
                                .clicked()
                            {
                                trigger_open_ai_settings = true;
                            }
                        } else {
                            let cta = if self.ai_viral_result.is_some() {
                                "Analisis Ulang"
                            } else {
                                "Analisis Momen Trending"
                            };
                            if ui
                                .add_enabled(
                                    !downloading,
                                    lime_button(cta).min_size(Vec2::new(150.0, 28.0)),
                                )
                                .clicked()
                            {
                                trigger_analyze = true;
                            }
                        }
                    });
                });

                if self.analyzing_ai_viral && !self.ai_viral_status.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new(&self.ai_viral_status).size(11.5).color(pal.muted));
                }

                if let Some(err) = &self.ai_viral_error {
                    ui.add_space(6.0);
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(
                            STATUS_RED.r(),
                            STATUS_RED.g(),
                            STATUS_RED.b(),
                            20,
                        ))
                        .stroke(Stroke::new(1.0_f32, STATUS_RED))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new(err).size(11.5).color(STATUS_RED));
                                if ui.add(secondary_button("Pengaturan AI", pal)).clicked() {
                                    trigger_open_ai_settings = true;
                                }
                            });
                        });
                }

                if let Some(res) = &self.ai_viral_result {
                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "{} · {} segmen · {} ({})",
                                res.transcript_source,
                                res.transcript_cue_count,
                                res.provider_label,
                                res.model_name
                            ))
                            .size(11.0)
                            .color(pal.muted),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if !res.clips.is_empty()
                                && ui
                                    .add_enabled(
                                        !downloading,
                                        secondary_button("Pakai Semua Jadi Part", pal),
                                    )
                                    .clicked()
                            {
                                trigger_use_all = true;
                            }
                            if ui.add(secondary_button("Lihat Transkrip", pal)).clicked() {
                                trigger_open_transcript = true;
                            }
                        });
                    });

                    ui.add_space(6.0);
                    let cur_clip = &self.clips[self.selected_clip_idx];
                    for clip in &res.clips {
                        let is_active = (cur_clip.start_sec - clip.start_sec).abs() <= 1.5
                            && (cur_clip.end_sec - clip.end_sec).abs() <= 1.5;
                        let score_col = if clip.viral_score >= 85 {
                            STATUS_GREEN
                        } else if clip.viral_score >= 70 {
                            STATUS_CYAN
                        } else {
                            pal.muted
                        };
                        let border = if is_active {
                            Stroke::new(1.4_f32, pal.accent)
                        } else {
                            Stroke::new(1.0_f32, pal.control_border)
                        };

                        egui::Frame::new()
                            .fill(pal.control)
                            .stroke(border)
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(10, 8))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    egui::Frame::new()
                                        .fill(Color32::from_rgba_unmultiplied(
                                            score_col.r(),
                                            score_col.g(),
                                            score_col.b(),
                                            24,
                                        ))
                                        .stroke(Stroke::new(1.0_f32, score_col))
                                        .corner_radius(CornerRadius::same(5))
                                        .inner_margin(Margin::symmetric(6, 2))
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(format!("{}/100", clip.viral_score))
                                                    .size(10.5)
                                                    .strong()
                                                    .color(score_col),
                                            );
                                        });
                                    ui.label(
                                        RichText::new(format!("#{}", clip.rank))
                                            .size(11.5)
                                            .strong()
                                            .color(pal.accent),
                                    );
                                    ui.label(
                                        RichText::new(&clip.category)
                                            .size(10.5)
                                            .color(pal.muted),
                                    );
                                    let dur = (clip.end_sec - clip.start_sec).max(0.0).round() as u64;
                                    ui.label(
                                        RichText::new(format!(
                                            "{} – {} ({dur}d)",
                                            format_timestamp(clip.start_sec),
                                            format_timestamp(clip.end_sec)
                                        ))
                                        .monospace()
                                        .size(11.0)
                                        .color(pal.text),
                                    );

                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if ui
                                            .add_enabled(!downloading, egui::Button::new("+ Part").small())
                                            .on_hover_text("Tambahkan sebagai Part baru")
                                            .clicked()
                                        {
                                            add_clip = Some(clip.clone());
                                        }
                                        if ui
                                            .add_enabled(
                                                can_play && !downloading,
                                                egui::Button::new(
                                                    RichText::new("▶").size(10.5).color(pal.accent),
                                                )
                                                .small(),
                                            )
                                            .on_hover_text("Auto-posisi & langsung putar preview")
                                            .clicked()
                                        {
                                            picked_clip = Some((clip.clone(), true));
                                        }
                                        if ui
                                            .add_enabled(!downloading, egui::Button::new("Pilih").small())
                                            .on_hover_text("Terapkan waktu ke Part aktif")
                                            .clicked()
                                        {
                                            picked_clip = Some((clip.clone(), false));
                                        }
                                    });
                                });

                                ui.add_space(3.0);
                                ui.label(
                                    RichText::new(&clip.title)
                                        .size(12.5)
                                        .strong()
                                        .color(pal.text),
                                );
                                if !clip.hook.is_empty() {
                                    ui.label(
                                        RichText::new(format!("Hook: \"{}\"", clip.hook))
                                            .size(11.0)
                                            .color(pal.accent),
                                    );
                                }
                                ui.label(
                                    RichText::new(&clip.reason)
                                        .size(11.0)
                                        .color(pal.muted),
                                );
                            });
                        ui.add_space(5.0);
                    }
                }
            });

        if ai_cfg_changed {
            self.config.save();
        }
        if trigger_cancel {
            self.cancel_ai_viral_analysis();
        }
        if trigger_open_ai_settings {
            self.open_settings_at(SettingsTab::AiViral);
        }
        if trigger_analyze {
            self.start_ai_viral_analysis(ctx);
        }
        if trigger_open_transcript {
            self.show_transcript_modal = true;
        }
        if trigger_use_all {
            self.apply_all_ai_viral_clips(ctx);
        }
        if let Some((clip, auto_play)) = picked_clip {
            self.apply_ai_viral_clip_to_active(ctx, &clip, auto_play);
        }
        if let Some(clip) = add_clip {
            self.stop_preview_playback();
            self.add_new_clip(
                total_dur,
                Some(sanitize_clip_label(&clip.title)),
                Some((clip.start_sec, clip.end_sec)),
            );
            self.set_scrub_preview(ctx, ScrubHandle::Start, clip.start_sec);
        }
    }

    fn render_transcript_modal(&mut self, ctx: &egui::Context, pal: &Palette) {
        if !self.show_transcript_modal {
            return;
        }
        let Some(res) = self.ai_viral_result.as_ref() else {
            self.show_transcript_modal = false;
            return;
        };

        let mut open = self.show_transcript_modal;
        let mut close_clicked = false;
        let screen = ctx.screen_rect();
        let max_w = (screen.width() - 64.0).clamp(500.0, 760.0);
        let max_h = (screen.height() - 96.0).clamp(320.0, 560.0);
        let source = res.transcript_source.clone();
        let cue_count = res.transcript_cue_count;
        let mut text = res.transcript_text.clone();

        egui::Window::new("Transkrip Video")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(max_w)
            .max_width(max_w)
            .constrain(true)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!("{source} · {cue_count} segmen"))
                            .size(12.0)
                            .color(pal.muted),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.add(secondary_button("Tutup", pal)).clicked() {
                            close_clicked = true;
                        }
                        if ui.add(lime_button("Salin Transkrip")).clicked() {
                            if let Ok(mut cb) = arboard::Clipboard::new() {
                                let _ = cb.set_text(text.clone());
                            }
                        }
                    });
                });
                ui.add_space(6.0);
                ScrollArea::vertical()
                    .id_salt("transcript_modal_scroll")
                    .max_height((max_h - 80.0).max(200.0))
                    .show(ui, |ui| {
                        ui.add_sized(
                            [ui.available_width(), (max_h - 90.0).max(200.0)],
                            egui::TextEdit::multiline(&mut text).font(egui::TextStyle::Monospace),
                        );
                    });
            });

        self.show_transcript_modal = open && !close_clicked;
    }

    fn render_faq_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &Palette) {
        let show_specs = matches!(self.faq_category, FaqCategory::All | FaqCategory::Specs);
        let show_ai = matches!(self.faq_category, FaqCategory::All | FaqCategory::AiModels);
        let show_render = matches!(
            self.faq_category,
            FaqCategory::All | FaqCategory::RenderCaption
        );
        let show_trouble = matches!(
            self.faq_category,
            FaqCategory::All | FaqCategory::Troubleshooting
        );

        card_frame(pal).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 3.0;
                    ui.label(
                        RichText::new("FAQ & Panduan Performa Terbaik Clipper")
                            .size(18.0)
                            .strong()
                            .color(pal.text),
                    );
                    ui.label(
                        RichText::new(
                            "Panduan lengkap spesifikasi PC, pilihan model AI paling akurat, alur potong 9:16, dan solusi kendala umum.",
                        )
                        .size(12.5)
                        .color(pal.muted),
                    );
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.add(secondary_button("Setelan Render", pal)).clicked() {
                        self.open_settings_at(SettingsTab::RenderCaption);
                    }
                    if ui.add(lime_button("Atur AI Viral Finder")).clicked() {
                        self.open_settings_at(SettingsTab::AiViral);
                    }
                });
            });

            ui.add_space(10.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                for cat in FaqCategory::ALL {
                    let active = self.faq_category == cat;
                    let fill = if active {
                        Color32::from_rgba_unmultiplied(pal.accent.r(), pal.accent.g(), pal.accent.b(), 28)
                    } else {
                        pal.control
                    };
                    let stroke = if active {
                        Stroke::new(1.5_f32, pal.accent)
                    } else {
                        Stroke::new(1.0_f32, pal.control_border)
                    };
                    let txt_col = if active { pal.accent } else { pal.text };
                    if ui
                        .add(
                            egui::Button::new(RichText::new(cat.label()).size(12.0).color(txt_col))
                                .fill(fill)
                                .stroke(stroke)
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(0.0, 28.0)),
                        )
                        .clicked()
                    {
                        self.faq_category = cat;
                    }
                }
            });
        });

        if show_specs {
            ui.add_space(12.0);
            card_frame(pal).show(ui, |ui| {
                ui.label(
                    RichText::new("1. Spesifikasi PC untuk Menjalankan Clipper Terbaik")
                        .size(15.0)
                        .strong()
                        .color(pal.text),
                );
                ui.add_space(6.0);

                egui::Frame::new()
                    .fill(pal.input_bg)
                    .stroke(Stroke::new(1.0_f32, pal.control_border))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            if self.probing_local_ai && self.local_hardware.is_none() {
                                ui.spinner();
                                ui.label(
                                    RichText::new("Mendeteksi spesifikasi PC Anda...")
                                        .size(12.0)
                                        .color(pal.muted),
                                );
                            } else if let Some(hw) = &self.local_hardware {
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 2.0;
                                    ui.label(
                                        RichText::new(format!("PC Anda Terdeteksi: {}", hw.tier_label()))
                                            .size(12.5)
                                            .strong()
                                            .color(pal.accent),
                                    );
                                    ui.label(
                                        RichText::new(format!(
                                            "{} · Rekomendasi Ollama: {} (Context {}K)",
                                            hw.hardware_summary_line(),
                                            hw.primary_model_id(),
                                            hw.recommended_num_ctx() / 1024
                                        ))
                                        .size(11.5)
                                        .color(pal.text),
                                    );
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if self.probing_local_ai {
                                        ui.spinner();
                                    } else if ui.add(secondary_button("Scan Ulang PC", pal)).clicked() {
                                        self.start_probe_local_ai(ctx, true);
                                    }
                                });
                            } else {
                                ui.label(
                                    RichText::new("Cek otomatis RAM, VRAM GPU, & tier rekomendasi langsung di PC ini:")
                                        .size(12.0)
                                        .color(pal.muted),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui.add(secondary_button("Deteksi Spek PC Saya", pal)).clicked() {
                                        self.start_probe_local_ai(ctx, false);
                                    }
                                });
                            }
                        });
                    });

                ui.add_space(10.0);
                let tiers: [(&str, Color32, &str); 3] = [
                    (
                        "Minimal (Untuk Potong Video + AI Cloud API)",
                        STATUS_AMBER,
                        "• OS: Windows 10/11 64-bit · CPU: 4 Core (Intel i3/i5 Gen 8+ atau Ryzen 3/5)\n\
                         • RAM: 8 GB DDR4 · GPU: iGPU / VRAM < 4 GB (encode CPU libx264)\n\
                         • Penyimpanan: Minimal 5 GB SSD kosong · Rekomendasi AI: Gemini API / Groq (Cloud Gratis), Whisper Base/Small",
                    ),
                    (
                        "Direkomendasikan / Sweet Spot (Cepat & Stabil)",
                        STATUS_GREEN,
                        "• CPU: 6+ Core (Ryzen 5 5600 / Intel i5 Gen 12+) · RAM: 16 GB\n\
                         • GPU: RTX 2060 6 GB / RTX 3060 / RTX 4060 / RTX 5060 8 GB (NVENC super cepat)\n\
                         • Penyimpanan: SSD NVMe 15 GB+ kosong · Rekomendasi AI: Gemini Flash Lite (Cloud) atau qwen2.5:7b (Ollama) + Whisper Large-v3-Turbo",
                    ),
                    (
                        "High-End / Enthusiast Studio (Maksimal Tanpa Kompromi)",
                        pal.accent,
                        "• CPU: 8–16 Core (Ryzen 7/9, i7/i9) · RAM: 32–64 GB\n\
                         • GPU: RTX 3080/4070 12 GB · RTX 4080/5080 16 GB · RTX 3090/4090/5090 (24–32 GB VRAM)\n\
                         • Penyimpanan: SSD NVMe 30 GB+ kosong · AI Lokal: qwen2.5:14b / gemma3:12b / qwen2.5:32b (context 24K–32K token utuh)",
                    ),
                ];

                for (idx, (title, col, body)) in tiers.into_iter().enumerate() {
                    if idx > 0 {
                        ui.add_space(6.0);
                    }
                    settings_card(pal).show(ui, |ui| {
                        ui.label(RichText::new(title).size(12.5).strong().color(col));
                        ui.add_space(3.0);
                        ui.label(RichText::new(body).size(11.5).color(pal.muted));
                    });
                }
            });
        }

        if show_ai {
            ui.add_space(12.0);
            card_frame(pal).show(ui, |ui| {
                ui.label(
                    RichText::new("2. Model AI yang Sangat Disarankan Agar Hasilnya Bagus")
                        .size(15.0)
                        .strong()
                        .color(pal.text),
                );
                ui.add_space(6.0);

                settings_card(pal).show(ui, |ui| {
                    ui.label(
                        RichText::new("A. AI Cloud API (Paling Disarankan — Instan di Semua PC)")
                            .size(13.0)
                            .strong()
                            .color(STATUS_GREEN),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "• #1 Google Gemini (Sangat Disarankan) — Set model ke \"★ Otomatis (Terbaik & Hemat)\" (otomatis pilih gemini-3.5-flash-lite / flash terbaru).\n\
                               Alasan: Gratis via aistudio.google.com, paling paham bahasa gaul Indonesia & gaming, serta context 1 juta token (bisa baca livestream 3–5 jam sekaligus).\n\
                             • #2 Groq Cloud — Otomatis memilih llama-3.3-70b-versatile / qwen3-32b. Sangat ngebut (1–3 detik) untuk video 10–60 menit, ada kuota gratis harian.\n\
                             • #3 OpenRouter & DeepSeek — Mode Otomatis di OpenRouter memilih model `:free` / Flash Lite terlebih dulu; DeepSeek (deepseek-chat) tajam untuk podcast/debat.\n\
                             • #4 OpenAI — Otomatis memilih gpt-4.1-mini / gpt-4o-mini untuk hasil JSON konsisten (berbayar per token sangat murah).",
                        )
                        .size(11.5)
                        .color(pal.muted),
                    );
                });

                ui.add_space(8.0);
                settings_card(pal).show(ui, |ui| {
                    ui.label(
                        RichText::new("B. AI Lokal Offline via Ollama (100% Gratis, Tanpa API Key & Tanpa Kuota)")
                            .size(13.0)
                            .strong()
                            .color(STATUS_CYAN),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "• VRAM 24–32 GB (RTX 3090, RTX 4090, RTX 5090): WAJIB coba `qwen2.5:32b` (~19.9 GB) atau `gemma3:27b` (~17.0 GB). Pemahaman humor, sarkasme, dan alur cerita hampir setara AI cloud mahal (context 24K–32K token).\n\
                             • VRAM 12–16 GB (RTX 4080, 5070 Ti, 5080, 4070, 3060 12GB): Paling ideal `qwen2.5:14b` (~9.0 GB). Cepat, penuh di VRAM GPU, & akurasi Bahasa Indonesia jauh di atas model kecil.\n\
                             • VRAM 10–11 GB (RTX 3080 10GB, RTX 2080 Ti 11GB): Pilih `gemma3:12b` (~8.1 GB) agar pas 100% di VRAM tanpa meluber ke RAM sistem.\n\
                             • VRAM 8 GB (RTX 5060, 4060, 3070, 2080): Sweet spot `qwen2.5:7b` (~4.7 GB) — cepat, akurat, format timestamp JSON sangat stabil.\n\
                             • VRAM 6 GB (RTX 2060 6GB, GTX 1660): `qwen2.5:7b` (aman dengan context 8K) atau `gemma3:4b` (~3.3 GB) kalau ingin GPU lebih adem.\n\
                             • Tanpa GPU / RAM 8–16 GB (CPU Only): `qwen2.5:3b` (1.9 GB) / `qwen2.5:1.5b` (1.0 GB) tetap bisa offline, tetapi jauh lebih lambat — untuk hasil terbaik & instan di spek ini, sangat disarankan pakai Gemini API gratis.",
                        )
                        .size(11.5)
                        .color(pal.muted),
                    );
                });

                ui.add_space(8.0);
                settings_card(pal).show(ui, |ui| {
                    ui.label(
                        RichText::new("C. Whisper AI Auto Caption (Subtitle Otomatis Gaya CapCut)")
                            .size(13.0)
                            .strong()
                            .color(pal.accent),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "• Sangat Disarankan: `Large-v3-Turbo (~547 MB)` — jauh paling akurat menangkap kosakata bahasa Indonesia, istilah gaming, dan bahasa santai dibanding Small/Base.\n\
                             • Pastikan pilihan bahasa di Home diset ke `Indonesia` (atau `Indonesia + English`) sesuai bahasa utama video agar kata-katanya tidak melenceng.",
                        )
                        .size(11.5)
                        .color(pal.muted),
                    );
                });
            });
        }

        if show_render {
            ui.add_space(12.0);
            card_frame(pal).show(ui, |ui| {
                ui.label(
                    RichText::new("3. Setting & Alur Kerja Agar Render Cepat & Tajam")
                        .size(15.0)
                        .strong()
                        .color(pal.text),
                );
                ui.add_space(6.0);
                ui.label(
                    RichText::new(
                        "1. Aktifkan GPU Acceleration: di Setelan -> Render & Caption pastikan Encoder diset ke `Auto` sehingga NVIDIA NVENC / AMD AMF / Intel QSV aktif otomatis.\n\
                         2. Gabungkan Heatmap + AI: centang opsi \"Gabungkan sinyal grafik Most Replayed YouTube ke AI\" agar momen yang paling sering di-replay penonton langsung jadi prioritas.\n\
                         3. Mode 9:16 Podcast vs Gaming: pakai `9:16 Podcast Auto-Kamera` untuk video obrolan 2–3 orang, dan `9:16 Gaming Webcam` (pilih Auto Wajah atau sudut webcam manual bila streamer sering pindah posisi).\n\
                         4. Multi-Rasio Sekali Proses: centang 16:9 + 9:16 sekaligus di Preview Rasio agar Clipper mengunduh stream cukup 1× lalu merender semua varian rasio.\n\
                         5. Bebas Bentrok VRAM: saat memakai Ollama lokal, Clipper otomatis mengosongkan VRAM GPU segera setelah AI selesai mencari momen sehingga render FFmpeg NVENC tetap ngebut.",
                    )
                    .size(12.0)
                    .color(pal.muted),
                );
            });
        }

        if show_trouble {
            ui.add_space(12.0);
            card_frame(pal).show(ui, |ui| {
                ui.label(
                    RichText::new("4. Pertanyaan Umum & Solusi Cepat (Troubleshooting)")
                        .size(15.0)
                        .strong()
                        .color(pal.text),
                );
                ui.add_space(6.0);

                let faqs: [(&str, &str, bool); 5] = [
                    (
                        "Kenapa muncul Error 403 Forbidden atau download terasa lambat?",
                        "• Pastikan memakai yt-dlp versi terbaru + Deno + FFmpeg 8.0.1 Stabil lewat menu Setelan -> Alat & Engine (hindari FFmpeg 8.1).\n\
                         • Jika video berbatas usia/member/anti-bot YouTube, aktifkan Cookies Browser (Chrome/Edge/Firefox) di Setelan -> Umum & Simpan, lalu tutup browser sebentar jika muncul error file terkunci.",
                        true,
                    ),
                    (
                        "Bagaimana jika video tidak punya subtitle saat memakai AI Pencari Momen Trending?",
                        "• Untuk video YouTube tanpa subtitle, fitur AI Pencari Momen tahap cepat membaca teks caption YouTube atau file `.srt`/`.vtt` lokal di folder yang sama dengan video.\n\
                         • Jika video lokal belum punya subtitle, nyalakan dulu mode `AI Caption (CapCut)` atau pilih manual lewat puncak grafik `Most Replayed` pada timeline.",
                        true,
                    ),
                    (
                        "Kenapa kata-kata AI Auto Caption masih kurang tepat atau typo?",
                        "• Buka Setelan -> Render & Caption, ganti preset model Whisper dari `Base`/`Small` ke `Large-v3-Turbo (~547 MB)` lalu klik Pasang/Perbarui model.\n\
                         • Pastikan dropdown bahasa di sebelah AI Caption sesuai bahasa video (`Indonesia` untuk konten Indo, bukan `English`).",
                        false,
                    ),
                    (
                        "Apakah aman membagikan clipper.exe ke teman yang belum punya FFmpeg, yt-dlp, atau Ollama?",
                        "• Aman 100%! Saat teman pertama kali membuka aplikasi, Clipper mendeteksi alat wajib (`ffmpeg`, `yt-dlp`, `deno`) dan menyediakan tombol 1-klik pasang otomatis ke folder AppData.\n\
                         • Untuk AI lokal Ollama, teman juga tinggal klik 1× di Setelan -> AI Viral Finder agar GPU/RAM PC-nya dipindai dan dipilihkan model paling pas (atau pakai API Key Gemini gratis).",
                        false,
                    ),
                    (
                        "Bagaimana cara menghapus model Ollama lokal agar SSD tidak penuh?",
                        "• Buka Setelan -> AI Viral Finder, pilih provider `Ollama (Lokal)`, lalu pada daftar \"Model Lokal Terpasang\" klik tombol merah `Hapus` di samping model yang ingin dibersihkan.",
                        false,
                    ),
                ];

                for (idx, (q, a, default_open)) in faqs.into_iter().enumerate() {
                    if idx > 0 {
                        ui.add_space(4.0);
                    }
                    egui::CollapsingHeader::new(RichText::new(q).size(12.5).strong().color(pal.text))
                        .id_salt(format!("faq_item_{idx}"))
                        .default_open(default_open)
                        .show(ui, |ui| {
                            ui.label(RichText::new(a).size(11.5).color(pal.muted));
                        });
                }
            });
        }
    }

    fn render_ratio_preview_modal(&mut self, ctx: &egui::Context, pal: &Palette) {
        if !self.show_ratio_preview_modal {
            return;
        }
        let mut open = self.show_ratio_preview_modal;
        let mut close_clicked = false;
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            open = false;
        }
        let thumb_tex = self.thumbnail_tex.clone();
        let active_ratios = self.config.effective_ratios();
        let screen = ctx.screen_rect();
        let modal_w = (screen.width() - 48.0).clamp(500.0, 780.0);
        let modal_h = (screen.height() - 64.0).clamp(380.0, 580.0);

        egui::Window::new("Preview & Pilih Rasio Video (Multi-Rasio)")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .fixed_size(Vec2::new(modal_w, modal_h))
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .constrain(true)
            .show(ctx, |ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(
                            "Klik satu atau beberapa kartu rasio untuk diunduh sekaligus dalam 1x proses:",
                        )
                        .size(12.5)
                        .color(pal.muted),
                    )
                    .wrap(),
                );
                ui.add_space(8.0);

                let mut toggled_ratio: Option<AspectRatioMode> = None;
                let scroll_h = (modal_h - 148.0).max(190.0);
                ScrollArea::vertical()
                    .max_height(scroll_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let avail_w = ui.available_width().max(420.0);
                        let cols = if avail_w >= 620.0 { 3_usize } else { 2_usize };
                        let gap = 10.0_f32;
                        let card_w = ((avail_w - gap * (cols as f32 - 1.0)) / cols as f32).floor();
                        let inner_w = (card_w - 20.0).max(150.0);

                        for (row_idx, chunk) in AspectRatioMode::ALL.chunks(cols).enumerate() {
                            if row_idx > 0 {
                                ui.add_space(gap);
                            }
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                for &ratio in chunk {
                                    let is_selected = active_ratios.contains(&ratio);
                                    let border = if is_selected {
                                        pal.accent
                                    } else {
                                        pal.control_border
                                    };
                                    let resp = egui::Frame::new()
                                        .fill(pal.input_bg)
                                        .stroke(Stroke::new(
                                            if is_selected { 1.8_f32 } else { 1.0_f32 },
                                            border,
                                        ))
                                        .corner_radius(CornerRadius::same(10))
                                        .inner_margin(10.0)
                                        .show(ui, |ui| {
                                            ui.vertical(|ui| {
                                                ui.set_width(inner_w);
                                                ui.set_max_width(inner_w);
                                                let preview_sz = Vec2::new(inner_w, 98.0);
                                                let (p_rect, p_resp) =
                                                    ui.allocate_exact_size(preview_sz, Sense::click());
                                                if let Some(ref tex) = thumb_tex {
                                                    let full_uv = Rect::from_min_max(
                                                        Pos2::ZERO,
                                                        Pos2::new(1.0, 1.0),
                                                    );
                                                    let focus = if ratio
                                                        == AspectRatioMode::PodcastAutoSpeaker
                                                    {
                                                        0
                                                    } else {
                                                        self.podcast_preview_focus
                                                    };
                                                    render_ratio_framed_preview(
                                                        ui.painter(),
                                                        p_rect,
                                                        tex,
                                                        full_uv,
                                                        ratio,
                                                        self.thumbnail_layout,
                                                        focus,
                                                        self.config.webcam_corner,
                                                        self.thumbnail_webcam_uv,
                                                        pal,
                                                    );
                                                } else {
                                                    render_schematic_ratio_preview(
                                                        ui.painter(),
                                                        p_rect,
                                                        ratio,
                                                        self.config.webcam_corner,
                                                        pal,
                                                    );
                                                }

                                                ui.add_space(6.0);
                                                ui.horizontal(|ui| {
                                                    let title_w = if is_selected {
                                                        (inner_w - 64.0).max(80.0)
                                                    } else {
                                                        inner_w
                                                    };
                                                    ui.allocate_ui_with_layout(
                                                        Vec2::new(title_w, 16.0),
                                                        Layout::left_to_right(Align::Center),
                                                        |ui| {
                                                            ui.add(
                                                                egui::Label::new(
                                                                    RichText::new(ratio.label())
                                                                        .size(12.0)
                                                                        .strong()
                                                                        .color(if is_selected {
                                                                            pal.accent
                                                                        } else {
                                                                            pal.text
                                                                        }),
                                                                )
                                                                .truncate(),
                                                            );
                                                        },
                                                    );
                                                    if is_selected {
                                                        ui.with_layout(
                                                            Layout::right_to_left(Align::Center),
                                                            |ui| {
                                                                ui.label(
                                                                    RichText::new("✓ Dipilih")
                                                                        .size(10.5)
                                                                        .strong()
                                                                        .color(pal.accent),
                                                                );
                                                            },
                                                        );
                                                    }
                                                });
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(ratio.short_desc())
                                                            .size(11.0)
                                                            .color(pal.muted),
                                                    )
                                                    .wrap(),
                                                );
                                                p_resp
                                            })
                                            .inner
                                        });
                                    if resp.inner.clicked()
                                        || resp.response.interact(Sense::click()).clicked()
                                    {
                                        toggled_ratio = Some(ratio);
                                    }
                                }
                            });
                        }

                        if self.config.is_ratio_selected(AspectRatioMode::GamingWebcam) {
                            ui.add_space(10.0);
                            egui::CollapsingHeader::new(
                                "Atur Titik Webcam Manual (Klik / Geser di Layar Video)",
                            )
                            .default_open(matches!(
                                self.config.webcam_corner,
                                WebcamCorner::Custom { .. }
                            ))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let canvas_sz = Vec2::new(260.0, 146.0);
                                    let (c_rect, c_resp) = ui
                                        .allocate_exact_size(canvas_sz, Sense::click_and_drag());
                                    ui.painter().rect_filled(
                                        c_rect,
                                        CornerRadius::same(6),
                                        pal.input_bg,
                                    );
                                    if let Some(ref tex) = thumb_tex {
                                        ui.painter().image(
                                            tex.id(),
                                            c_rect,
                                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                            Color32::WHITE,
                                        );
                                    }
                                    let (u0, v0, u1, v1) =
                                        if self.config.webcam_corner == WebcamCorner::AutoFace {
                                            self.thumbnail_webcam_uv
                                        } else {
                                            self.config.webcam_corner.uv_rect()
                                        };
                                    let cam_rect = Rect::from_min_max(
                                        Pos2::new(
                                            c_rect.left() + c_rect.width() * u0,
                                            c_rect.top() + c_rect.height() * v0,
                                        ),
                                        Pos2::new(
                                            c_rect.left() + c_rect.width() * u1,
                                            c_rect.top() + c_rect.height() * v1,
                                        ),
                                    );
                                    ui.painter().rect_stroke(
                                        cam_rect,
                                        CornerRadius::same(4),
                                        Stroke::new(2.0_f32, STATUS_CYAN),
                                        egui::StrokeKind::Inside,
                                    );
                                    ui.painter().rect_stroke(
                                        c_rect,
                                        CornerRadius::same(6),
                                        Stroke::new(1.0_f32, pal.control_border),
                                        egui::StrokeKind::Inside,
                                    );

                                    if c_resp.clicked() || c_resp.dragged() {
                                        if let Some(ptr) = c_resp.interact_pointer_pos() {
                                            let rel_x = ((ptr.x - c_rect.left()) / c_rect.width())
                                                .clamp(0.0, 1.0);
                                            let rel_y = ((ptr.y - c_rect.top()) / c_rect.height())
                                                .clamp(0.0, 1.0);
                                            let xf = ((rel_x - 0.14) / 0.72).clamp(0.0, 1.0);
                                            let yf = ((rel_y - 0.16) / 0.68).clamp(0.0, 1.0);
                                            self.config.webcam_corner = WebcamCorner::Custom {
                                                x_pct: (xf * 100.0).round() as u8,
                                                y_pct: (yf * 100.0).round() as u8,
                                            };
                                            self.config.save();
                                        }
                                    }

                                    ui.vertical(|ui| {
                                        ui.label(
                                            RichText::new("Klik tepat di wajah YouTuber")
                                                .size(12.0)
                                                .strong()
                                                .color(pal.text),
                                        );
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(
                                                    "Jika streamer tidak memindah posisi webcam sepanjang klip, mode Posisi Manual 100% mengunci kotak CAM tepat di titik ini tanpa bergeser.",
                                                )
                                                .size(11.0)
                                                .color(pal.muted),
                                            )
                                            .wrap(),
                                        );
                                    });
                                });
                            });
                        }
                    });

                if let Some(r) = toggled_ratio {
                    self.config.toggle_ratio(r);
                    self.config.save();
                }

                ui.add_space(6.0);
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Posisi Webcam (Gaming):")
                            .size(12.0)
                            .strong()
                            .color(pal.text),
                    );
                    for corner in WebcamCorner::ALL {
                        let chosen = self.config.webcam_corner == corner;
                        if ui.selectable_label(chosen, corner.label()).clicked() {
                            self.config.webcam_corner = corner;
                            self.config.save();
                        }
                    }
                    if let WebcamCorner::Custom { x_pct, y_pct } = self.config.webcam_corner {
                        ui.label(
                            RichText::new(format!("✓ Manual ({x_pct}%, {y_pct}%)"))
                                .size(11.5)
                                .strong()
                                .color(STATUS_CYAN),
                        );
                    }
                });

                ui.add_space(4.0);
                let latest_ratios = self.config.effective_ratios();
                ui.horizontal(|ui| {
                    let names: Vec<&str> = latest_ratios.iter().map(|r| r.label()).collect();
                    let summary_w = (modal_w - 220.0).max(200.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(summary_w, 30.0),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!(
                                        "Dipilih ({}): {}",
                                        latest_ratios.len(),
                                        names.join(" + ")
                                    ))
                                    .size(11.5)
                                    .color(pal.accent),
                                )
                                .wrap(),
                            );
                        },
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(lime_button("Selesai").min_size(Vec2::new(82.0, 28.0)))
                            .clicked()
                        {
                            close_clicked = true;
                        }
                        if latest_ratios.len() > 1 && ui.small_button("Reset 1 Rasio").clicked() {
                            let focus = self.config.aspect_ratio;
                            self.config.set_single_ratio(focus);
                            self.config.save();
                        }
                    });
                });
            });
        self.show_ratio_preview_modal = open && !close_clicked;
    }

    fn render_expanded_preview_modal(&mut self, ctx: &egui::Context, pal: &Palette) {
        if !self.show_expanded_preview_modal {
            return;
        }
        let Some(video) = self.video.clone() else {
            self.show_expanded_preview_modal = false;
            return;
        };

        let screen = ctx.screen_rect();
        let max_w = (screen.width() - 48.0).clamp(420.0, 780.0);
        let max_h = (screen.height() - 48.0).clamp(320.0, 620.0);

        let mut open = self.show_expanded_preview_modal;
        let mut close_clicked = false;
        egui::Window::new("Preview Player Clip")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .default_width(max_w)
            .max_width(max_w)
            .max_height(max_h)
            .show(ctx, |ui| {
                let inner_w = ui.available_width().clamp(360.0, 740.0);
                let vid_w = inner_w;
                let vid_h = (vid_w * 9.0 / 16.0).min((max_h - 140.0).max(200.0));
                let vid_size = Vec2::new(vid_w, vid_h);

                let (box_rect, box_resp) = ui.allocate_exact_size(vid_size, Sense::click());
                ui.painter().rect(
                    box_rect,
                    CornerRadius::same(10),
                    pal.input_bg,
                    Stroke::new(1.0_f32, pal.control_border),
                    egui::StrokeKind::Inside,
                );

                let snap = self.preview_player.snapshot();
                let player_active = self.preview_player.is_active();
                let show_live_tex = self.preview_video_tex.is_some()
                    && (player_active || matches!(snap.state, PlaybackState::Ended));

                let ratios = self.config.effective_ratios();
                let active_ratio = if self.config.quality == QualityPreset::AudioMp3 {
                    AspectRatioMode::Original
                } else if ratios.contains(&self.config.aspect_ratio) {
                    self.config.aspect_ratio
                } else {
                    ratios[0]
                };

                let tex_opt = if show_live_tex {
                    self.preview_video_tex.as_ref()
                } else {
                    self.thumbnail_tex.as_ref()
                };
                if let Some(tex) = tex_opt {
                    let full_uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
                    render_ratio_framed_preview(
                        ui.painter(),
                        box_rect.shrink(1.0),
                        tex,
                        full_uv,
                        active_ratio,
                        self.thumbnail_layout,
                        self.podcast_preview_focus,
                        self.config.webcam_corner,
                        self.thumbnail_webcam_uv,
                        pal,
                    );
                }

                if snap.state == PlaybackState::Buffering {
                    let pill_rect =
                        Rect::from_center_size(box_rect.center(), Vec2::new(178.0, 32.0));
                    ui.painter().rect_filled(
                        pill_rect,
                        CornerRadius::same(8),
                        Color32::from_rgba_unmultiplied(11, 12, 14, 225),
                    );
                    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(pill_rect), |ui| {
                        ui.centered_and_justified(|ui| {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.label(
                                    RichText::new("Menyiapkan preview...")
                                        .size(11.5)
                                        .color(pal.text),
                                );
                            });
                        });
                    });
                }

                if box_resp
                    .on_hover_text("Klik untuk Play / Jeda (Spasi)")
                    .clicked()
                {
                    self.toggle_preview_playback(ctx);
                }

                ui.add_space(8.0);
                if let Some((range_s, range_e)) = self.active_preview_range() {
                    let span = (range_e - range_s).max(0.5);
                    let cur_pos = if player_active || matches!(snap.state, PlaybackState::Ended) {
                        snap.position_sec.clamp(range_s, range_e)
                    } else {
                        range_s
                    };
                    let frac = ((cur_pos - range_s) / span).clamp(0.0, 1.0) as f32;
                    let can_play = self.tools.ffmpeg.found
                        && self.time_input_error.is_none()
                        && match &video.source {
                            VideoSource::LocalFile(_) => true,
                            VideoSource::YouTube(_) => video.preview_stream.is_some(),
                        };

                    ui.horizontal(|ui| {
                        let seek_w = (inner_w - 118.0).max(140.0);
                        let (seek_rect, seek_resp) =
                            ui.allocate_exact_size(Vec2::new(seek_w, 16.0), Sense::click());
                        let track_r = Rect::from_min_max(
                            Pos2::new(seek_rect.left(), seek_rect.center().y - 3.0),
                            Pos2::new(seek_rect.right(), seek_rect.center().y + 3.0),
                        );
                        ui.painter()
                            .rect_filled(track_r, CornerRadius::same(3), pal.control);
                        let fill_r = Rect::from_min_max(
                            track_r.min,
                            Pos2::new(track_r.left() + track_r.width() * frac, track_r.max.y),
                        );
                        ui.painter()
                            .rect_filled(fill_r, CornerRadius::same(3), pal.accent);
                        ui.painter().circle_filled(
                            Pos2::new(fill_r.max.x, track_r.center().y),
                            5.5,
                            Color32::WHITE,
                        );
                        if can_play && seek_resp.clicked() {
                            if let Some(pos) = seek_resp.interact_pointer_pos() {
                                let click_frac = ((pos.x - track_r.left())
                                    / track_r.width().max(1.0))
                                .clamp(0.0, 1.0)
                                    as f64;
                                self.start_preview_playback(ctx, Some(range_s + click_frac * span));
                            }
                        }

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{} / {}",
                                    format_timestamp(cur_pos),
                                    format_timestamp(range_e)
                                ))
                                .monospace()
                                .size(11.5)
                                .color(pal.text),
                            );
                        });
                    });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let is_playing = matches!(snap.state, PlaybackState::Playing);
                        let is_buf = matches!(snap.state, PlaybackState::Buffering);
                        ui.add_enabled_ui(can_play, |ui| {
                            if is_buf {
                                ui.spinner();
                            } else if vector_icon_button(
                                ui,
                                if is_playing {
                                    MediaIcon::Pause
                                } else {
                                    MediaIcon::Play
                                },
                                Vec2::new(34.0, 28.0),
                                false,
                                true,
                                pal,
                            )
                            .on_hover_text(if is_playing {
                                "Jeda (Spasi)"
                            } else {
                                "Putar / Lanjut (Spasi)"
                            })
                            .clicked()
                            {
                                self.toggle_preview_playback(ctx);
                            }
                        });
                        if ui
                            .add_enabled(can_play, egui::Button::new("-5d"))
                            .on_hover_text("Mundur 5 detik")
                            .clicked()
                        {
                            self.start_preview_playback(ctx, Some((cur_pos - 5.0).max(range_s)));
                        }
                        if ui
                            .add_enabled(can_play, egui::Button::new("+5d"))
                            .on_hover_text("Maju 5 detik")
                            .clicked()
                        {
                            self.start_preview_playback(
                                ctx,
                                Some((cur_pos + 5.0).min((range_e - 0.5).max(range_s))),
                            );
                        }
                        ui.add_enabled_ui(player_active, |ui| {
                            if vector_icon_button(
                                ui,
                                MediaIcon::Stop,
                                Vec2::new(28.0, 28.0),
                                false,
                                false,
                                pal,
                            )
                            .on_hover_text("Hentikan preview")
                            .clicked()
                            {
                                self.stop_preview_playback();
                            }
                        });
                        if vector_icon_button(
                            ui,
                            if self.preview_muted {
                                MediaIcon::VolumeOff
                            } else {
                                MediaIcon::VolumeOn
                            },
                            Vec2::new(28.0, 28.0),
                            false,
                            false,
                            pal,
                        )
                        .on_hover_text(if self.preview_muted {
                            "Nyalakan audio"
                        } else {
                            "Bisukan audio"
                        })
                        .clicked()
                        {
                            self.preview_muted = !self.preview_muted;
                            self.preview_player.set_muted(self.preview_muted);
                        }
                        if vector_icon_button(
                            ui,
                            MediaIcon::Loop,
                            Vec2::new(28.0, 28.0),
                            self.preview_loop,
                            false,
                            pal,
                        )
                        .on_hover_text("Putar berulang (Loop)")
                        .clicked()
                        {
                            self.preview_loop = !self.preview_loop;
                        }

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.button("Tutup").clicked() {
                                close_clicked = true;
                            }
                            ui.label(
                                RichText::new(format!("Rasio: {}", active_ratio.label()))
                                    .size(11.0)
                                    .color(pal.muted),
                            );
                        });
                    });

                    if let PlaybackState::Error(err) = &snap.state {
                        ui.add_space(4.0);
                        ui.label(RichText::new(err).size(11.5).color(STATUS_RED));
                    }
                }
            });
        self.show_expanded_preview_modal = open && !close_clicked;
    }
}

impl Drop for ClipperApp {
    fn drop(&mut self) {
        self.tick_editor_autosave(true);
        self.editor.stop_playback();
        shutdown_managed_ollama();
    }
}

impl eframe::App for ClipperApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.process_bg_messages(ctx);
        self.poll_preview_player(ctx);
        let ff_opt = self.tools.ffmpeg.path.clone();
        self.editor.poll_playback(ff_opt.as_ref(), ctx);
        self.tick_editor_autosave(false);
        let pal = Palette::dark();
        let tools_locked = !self.tools.required_tools_ready();

        if !tools_locked
            && self.active_tab == ActiveTab::Home
            && self.video.is_some()
            && !self.show_settings
            && !self.show_transcript_modal
            && !self.show_ratio_preview_modal
            && !self.is_downloading()
            && !ctx.wants_keyboard_input()
            && ctx.input(|i| i.key_pressed(egui::Key::Space))
        {
            self.toggle_preview_playback(ctx);
        }

        let (hovering_files, dropped_files) = if tools_locked {
            (false, Vec::new())
        } else {
            ctx.input(|i| (!i.raw.hovered_files.is_empty(), i.raw.dropped_files.clone()))
        };
        if !tools_locked {
            if let Some(path) = dropped_files.into_iter().find_map(|f| f.path) {
                if self.active_tab == ActiveTab::Editor {
                    if EditorViewState::is_supported_photo_path(&path) {
                        if let Err(err) = self.editor.add_photo_overlay(ctx, path) {
                            self.editor.photo_import_notice = Some((false, err));
                        }
                    } else {
                        self.editor.photo_import_notice = Some((
                            false,
                            "Impor video eksternal dinonaktifkan di Editor. Hanya file foto (PNG, JPG, WEBP) yang dapat ditambahkan.".to_string(),
                        ));
                    }
                } else {
                    self.active_tab = ActiveTab::Home;
                    self.start_probe_local_video(ctx, path);
                }
            }
        }

        self.render_sidebar(ctx, &pal);
        self.render_topbar(ctx, &pal);

        let is_editor_full = !tools_locked && self.active_tab == ActiveTab::Editor;
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(pal.canvas)
                    .inner_margin(Margin::same(if is_editor_full { 10 } else { 16 })),
            )
            .show(ctx, |ui| {
                if is_editor_full {
                    self.render_tool_alert_strip(ui, ctx, &pal);
                    self.render_editor_tab(ui, ctx, &pal);
                } else {
                    ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if self.active_tab == ActiveTab::Faq {
                                self.render_faq_tab(ui, ctx, &pal);
                            } else if tools_locked {
                                self.render_required_tools_lock_screen(ui, ctx, &pal);
                            } else {
                                self.render_tool_alert_strip(ui, ctx, &pal);
                                match self.active_tab {
                                    ActiveTab::Home => self.render_home_tab(ui, ctx, &pal),
                                    ActiveTab::Queue => self.render_queue_tab(ui, ctx, &pal),
                                    ActiveTab::Results => self.render_results_tab(ui, &pal),
                                    ActiveTab::Projects => self.render_projects_tab(ui, ctx, &pal),
                                    ActiveTab::Editor => self.render_editor_tab(ui, ctx, &pal),
                                    ActiveTab::Logs => self.render_logs_tab(ui, &pal),
                                    ActiveTab::Faq => self.render_faq_tab(ui, ctx, &pal),
                                }
                            }
                        });
                }
            });

        if !tools_locked && hovering_files && !self.is_downloading() && !self.fetching_info {
            let (drop_title, drop_sub) = if self.active_tab == ActiveTab::Editor {
                (
                    "Lepaskan foto overlay di sini",
                    "Mendukung PNG, JPG, JPEG, WEBP (impor video dinonaktifkan di Editor)",
                )
            } else {
                (
                    "Lepaskan file video / audio di sini",
                    "Mendukung MP4, MKV, MOV, WEBM, AVI, MP3, M4A",
                )
            };
            egui::Area::new(egui::Id::new("drop_overlay"))
                .order(egui::Order::Foreground)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(15, 17, 21, 240))
                        .stroke(Stroke::new(2.0_f32, pal.accent))
                        .corner_radius(CornerRadius::same(14))
                        .inner_margin(Margin::symmetric(28, 20))
                        .show(ui, |ui| {
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new(drop_title)
                                        .size(16.0)
                                        .strong()
                                        .color(pal.accent),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(drop_sub)
                                        .size(12.0)
                                        .color(pal.muted),
                                );
                            });
                        });
                });
        }

        self.render_settings_modal(ctx, &pal);
        if !tools_locked {
            self.render_transcript_modal(ctx, &pal);
            self.render_ratio_preview_modal(ctx, &pal);
            self.render_expanded_preview_modal(ctx, &pal);
        }
    }
}

impl ClipperApp {
    fn render_hero_pills_group_a(
        &mut self,
        ui: &mut egui::Ui,
        pal: &Palette,
        config_changed: &mut bool,
    ) {
        // Pill 1: Mode selector
        pill_frame(pal).show(ui, |ui| {
            let mode_icon = match self.ui_mode {
                UiMode::Clips => &self.assets.ic_scissors,
                UiMode::FullVideo => &self.assets.ic_video,
            };
            ui.add(icon_image(mode_icon, 14.0, Some(pal.muted)));
            ui.label(RichText::new("Mode").size(11.5).color(pal.muted));
            egui::ComboBox::from_id_salt("mode_combo")
                .selected_text(RichText::new(self.ui_mode.label()).size(12.0).strong())
                .width(96.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.ui_mode, UiMode::Clips, "Potong Part");
                    ui.selectable_value(&mut self.ui_mode, UiMode::FullVideo, "Full Video");
                });
        });

        // Pill 2: Quality preset
        pill_frame(pal).show(ui, |ui| {
            ui.add(icon_image(&self.assets.ic_hd, 14.0, Some(pal.muted)));
            ui.label(RichText::new("Kualitas").size(11.5).color(pal.muted));
            egui::ComboBox::from_id_salt("quality_combo")
                .selected_text(
                    RichText::new(self.config.quality.label())
                        .size(12.0)
                        .strong(),
                )
                .width(108.0)
                .show_ui(ui, |ui| {
                    for preset in QualityPreset::ALL {
                        if ui
                            .selectable_value(&mut self.config.quality, preset, preset.label())
                            .clicked()
                        {
                            *config_changed = true;
                        }
                    }
                });
        });

        // Pill 3: Multi-Ratio selector (1 or more simultaneous ratios + Gaming Webcam corner) + Visual Preview button
        if self.config.quality != QualityPreset::AudioMp3 {
            pill_frame(pal).show(ui, |ui| {
                let selected_list = self.config.effective_ratios();
                let summary = if selected_list.len() > 1 {
                    format!("{} Rasio dipilih", selected_list.len())
                } else {
                    selected_list[0].label().to_string()
                };
                let summary_col = if selected_list.len() > 1 {
                    pal.accent
                } else {
                    pal.text
                };

                ui.label(RichText::new("Rasio").size(11.5).color(pal.muted));
                ui.menu_button(
                    RichText::new(&summary).size(12.0).strong().color(summary_col),
                    |ui| {
                        ui.set_min_width(245.0);
                        ui.label(
                            RichText::new("Centang 1 atau beberapa rasio sekaligus:")
                                .size(11.0)
                                .color(pal.muted),
                        );
                        ui.add_space(4.0);
                        for ratio in AspectRatioMode::ALL {
                            let mut checked = self.config.is_ratio_selected(ratio);
                            if ui.checkbox(&mut checked, ratio.label()).changed() {
                                self.config.toggle_ratio(ratio);
                                *config_changed = true;
                            }
                        }

                        if self.config.is_ratio_selected(AspectRatioMode::GamingWebcam) {
                            ui.separator();
                            ui.label(
                                RichText::new("Posisi Webcam (Gaming):")
                                    .size(11.0)
                                    .color(pal.muted),
                            );
                            ui.horizontal_wrapped(|ui| {
                                for corner in WebcamCorner::ALL {
                                    let chosen = self.config.webcam_corner == corner;
                                    if ui.selectable_label(chosen, corner.label()).clicked() {
                                        self.config.webcam_corner = corner;
                                        *config_changed = true;
                                    }
                                }
                            });
                        }

                        ui.separator();
                        if ui.button("Preview & Atur Rasio...").clicked() {
                            self.show_ratio_preview_modal = true;
                            ui.close_menu();
                        }
                    },
                );

                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Preview")
                                .size(11.0)
                                .strong()
                                .color(pal.accent),
                        )
                        .frame(false),
                    )
                    .on_hover_text("Buka preview visual & pilih multi-rasio (termasuk Gaming Webcam)")
                    .clicked()
                {
                    self.show_ratio_preview_modal = true;
                }
            });
        }
    }

    fn render_hero_pills_group_b(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        pal: &Palette,
        config_changed: &mut bool,
    ) {
        // Pill 4: Precise Cut toggle switch with mini badge
        if self.ui_mode == UiMode::Clips {
            let resp = pill_frame(pal)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(icon_image(&self.assets.ic_precision, 14.0, Some(pal.accent)));
                        ui.label(RichText::new("Presisi").size(12.0).color(pal.text));
                        let badge_bg = Color32::from_rgba_unmultiplied(
                            pal.accent.r(),
                            pal.accent.g(),
                            pal.accent.b(),
                            36,
                        );
                        egui::Frame::new()
                            .fill(badge_bg)
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::symmetric(5, 1))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("AKURAT")
                                        .size(9.5)
                                        .strong()
                                        .color(pal.accent),
                                );
                            });
                        if toggle_switch(ui, &mut self.config.precise_cut, pal).changed() {
                            *config_changed = true;
                        }
                    });
                })
                .response;
            resp.on_hover_text(
                "Aktif: potong akurat tepat di detik pilihan. Nonaktif: jauh lebih cepat tanpa encode ulang (mengikuti keyframe).",
            );
        }

        // Pill 5: Subtitles & CapCut AI Auto Caption (works for both YouTube and Local files!)
        if self.config.quality != QualityPreset::AudioMp3 {
            pill_frame(pal).show(ui, |ui| {
                ui.label(RichText::new("Sub").size(11.5).color(pal.muted));
                egui::ComboBox::from_id_salt("sub_mode_combo")
                    .selected_text(
                        RichText::new(self.config.subtitle_mode.label())
                            .size(12.0)
                            .strong(),
                    )
                    .width(126.0)
                    .show_ui(ui, |ui| {
                        for m in SubtitleMode::ALL {
                            if ui
                                .selectable_value(&mut self.config.subtitle_mode, m, m.label())
                                .clicked()
                            {
                                *config_changed = true;
                            }
                        }
                    });
                if self.config.subtitle_mode != SubtitleMode::Off {
                    egui::ComboBox::from_id_salt("sub_lang_combo")
                        .selected_text(
                            RichText::new(self.config.subtitle_lang.label())
                                .size(11.5)
                                .color(pal.accent),
                        )
                        .width(122.0)
                        .show_ui(ui, |ui| {
                            for l in SubtitleLang::ALL {
                                if ui
                                    .selectable_value(&mut self.config.subtitle_lang, l, l.label())
                                    .clicked()
                                {
                                    *config_changed = true;
                                }
                            }
                        });
                }
                if self.config.subtitle_mode == SubtitleMode::CapCutAutoCaption
                    && (!self.tools.whisper_ready() || !self.tools.whisper_model_matches_preset)
                {
                    if self.installing_whisper {
                        ui.spinner();
                    } else {
                        let ai_btn = if !self.tools.whisper_ready() {
                            "Pasang AI"
                        } else {
                            "Upgrade AI"
                        };
                        let ai_tip = if !self.tools.whisper_ready() {
                            format!(
                                "Pasang AI Auto Caption ({}) untuk membuat caption otomatis tanpa butuh subtitle YouTube",
                                self.config.whisper_model.label()
                            )
                        } else {
                            format!(
                                "Upgrade model AI Caption ke {} agar jauh lebih akurat untuk Bahasa Indonesia",
                                self.config.whisper_model.label()
                            )
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(ai_btn)
                                        .size(11.0)
                                        .strong()
                                        .color(pal.accent),
                                )
                                .frame(false),
                            )
                            .on_hover_text(ai_tip)
                            .clicked()
                        {
                            self.start_install_whisper(ctx);
                        }
                    }
                }
            });
        }

        // Pill 6: Output Folder picker
        pill_frame(pal).show(ui, |ui| {
            let folder_name = self
                .config
                .download_dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("Folder")
                .to_string();
            let folder_full = self.config.download_dir.display().to_string();
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                ui.add(icon_image(&self.assets.ic_folder, 14.0, Some(pal.muted)));
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(format!("Folder: {folder_name}"))
                                .size(12.0)
                                .color(pal.text),
                        )
                        .frame(false),
                    )
                    .on_hover_text(format!("Klik untuk ubah lokasi simpan:\n{folder_full}"))
                    .clicked()
                {
                    if let Some(folder) = rfd::FileDialog::new()
                        .set_directory(&self.config.download_dir)
                        .pick_folder()
                    {
                        self.config.download_dir = folder;
                        *config_changed = true;
                        self.refresh_results_cache();
                    }
                }
            });
        });
    }
}

fn sub_uv(base: Rect, u0: f32, v0: f32, u1: f32, v1: f32) -> Rect {
    let min_x = egui::lerp(base.min.x..=base.max.x, u0);
    let min_y = egui::lerp(base.min.y..=base.max.y, v0);
    let max_x = egui::lerp(base.min.x..=base.max.x, u1);
    let max_y = egui::lerp(base.min.y..=base.max.y, v1);
    Rect::from_min_max(Pos2::new(min_x, min_y), Pos2::new(max_x, max_y))
}

#[allow(clippy::too_many_arguments)]
fn render_ratio_framed_preview(
    painter: &egui::Painter,
    rect: Rect,
    tex: &TextureHandle,
    base_uv: Rect,
    ratio: AspectRatioMode,
    detected_layout: ShotLayout,
    podcast_focus: u8,
    webcam_corner: WebcamCorner,
    detected_webcam_uv: (f32, f32, f32, f32),
    pal: &Palette,
) {
    let bg_dim = Color32::from_rgba_unmultiplied(8, 10, 14, 185);
    painter.rect_filled(rect, CornerRadius::same(8), Color32::from_rgb(12, 14, 18));

    let phone_h = (rect.height() - 4.0).max(20.0);
    let phone_w = (phone_h * 9.0 / 16.0).min(rect.width() * 0.48);
    let phone_rect = Rect::from_center_size(rect.center(), Vec2::new(phone_w, phone_h));

    match ratio {
        AspectRatioMode::Original => {
            painter.image(tex.id(), rect, base_uv, Color32::WHITE);
        }
        AspectRatioMode::VerticalCrop => {
            painter.image(tex.id(), rect, base_uv, Color32::WHITE);
            let left_wing = Rect::from_min_max(rect.min, Pos2::new(phone_rect.left(), rect.max.y));
            let right_wing =
                Rect::from_min_max(Pos2::new(phone_rect.right(), rect.min.y), rect.max);
            painter.rect_filled(left_wing, CornerRadius::ZERO, bg_dim);
            painter.rect_filled(right_wing, CornerRadius::ZERO, bg_dim);
            painter.rect_stroke(
                phone_rect,
                CornerRadius::same(5),
                Stroke::new(1.8_f32, pal.accent),
                egui::StrokeKind::Inside,
            );
            draw_overlay_badge(
                painter,
                Pos2::new(rect.left() + 8.0, rect.bottom() - 8.0),
                Align2::LEFT_BOTTOM,
                "9:16 CROP",
                Color32::from_rgba_unmultiplied(11, 12, 14, 215),
                pal.accent,
            );
        }
        AspectRatioMode::VerticalBlur => {
            painter.image(tex.id(), rect, base_uv, Color32::from_gray(45));
            let blur_uv = sub_uv(base_uv, 0.34, 0.0, 0.66, 1.0);
            painter.image(tex.id(), phone_rect, blur_uv, Color32::from_gray(105));
            let vid_h = (phone_w * 9.0 / 16.0).min(phone_h * 0.45);
            let vid_rect = Rect::from_center_size(phone_rect.center(), Vec2::new(phone_w, vid_h));
            painter.image(tex.id(), vid_rect, base_uv, Color32::WHITE);
            painter.rect_stroke(
                phone_rect,
                CornerRadius::same(5),
                Stroke::new(1.8_f32, pal.accent),
                egui::StrokeKind::Inside,
            );
            draw_overlay_badge(
                painter,
                Pos2::new(rect.left() + 8.0, rect.bottom() - 8.0),
                Align2::LEFT_BOTTOM,
                "9:16 BLUR",
                Color32::from_rgba_unmultiplied(11, 12, 14, 215),
                pal.accent,
            );
        }
        AspectRatioMode::PodcastSplit => {
            painter.image(tex.id(), rect, base_uv, Color32::from_gray(45));
            let half_h = phone_rect.height() * 0.5;
            let top_rect = Rect::from_min_max(
                phone_rect.min,
                Pos2::new(phone_rect.max.x, phone_rect.min.y + half_h),
            );
            let bot_rect = Rect::from_min_max(
                Pos2::new(phone_rect.min.x, phone_rect.min.y + half_h),
                phone_rect.max,
            );
            painter.image(
                tex.id(),
                top_rect,
                sub_uv(base_uv, 0.0, 0.0, 0.50, 1.0),
                Color32::WHITE,
            );
            painter.image(
                tex.id(),
                bot_rect,
                sub_uv(base_uv, 0.50, 0.0, 1.0, 1.0),
                Color32::WHITE,
            );
            painter.line_segment(
                [top_rect.left_bottom(), top_rect.right_bottom()],
                Stroke::new(1.5_f32, pal.accent),
            );
            painter.rect_stroke(
                phone_rect,
                CornerRadius::same(5),
                Stroke::new(1.8_f32, pal.accent),
                egui::StrokeKind::Inside,
            );
            draw_overlay_badge(
                painter,
                Pos2::new(phone_rect.left() + 4.0, top_rect.top() + 4.0),
                Align2::LEFT_TOP,
                "KIRI",
                Color32::from_rgba_unmultiplied(11, 12, 14, 215),
                pal.accent,
            );
            draw_overlay_badge(
                painter,
                Pos2::new(phone_rect.left() + 4.0, bot_rect.bottom() - 4.0),
                Align2::LEFT_BOTTOM,
                "KANAN",
                Color32::from_rgba_unmultiplied(11, 12, 14, 215),
                STATUS_CYAN,
            );
        }
        AspectRatioMode::PodcastAutoSpeaker => {
            if podcast_focus == 1 {
                painter.image(tex.id(), rect, base_uv, Color32::from_gray(45));
                painter.image(
                    tex.id(),
                    phone_rect,
                    sub_uv(base_uv, 0.34, 0.0, 0.66, 1.0),
                    Color32::WHITE,
                );
                painter.rect_stroke(
                    phone_rect,
                    CornerRadius::same(5),
                    Stroke::new(1.8_f32, pal.accent),
                    egui::StrokeKind::Inside,
                );
                draw_overlay_badge(
                    painter,
                    Pos2::new(rect.left() + 8.0, rect.bottom() - 8.0),
                    Align2::LEFT_BOTTOM,
                    "FOKUS TENGAH",
                    Color32::from_rgba_unmultiplied(11, 12, 14, 220),
                    pal.accent,
                );
            } else if podcast_focus == 2 {
                painter.image(tex.id(), rect, base_uv, Color32::from_gray(45));
                painter.image(
                    tex.id(),
                    phone_rect,
                    sub_uv(base_uv, 0.09, 0.0, 0.41, 1.0),
                    Color32::WHITE,
                );
                painter.rect_stroke(
                    phone_rect,
                    CornerRadius::same(5),
                    Stroke::new(1.8_f32, pal.accent),
                    egui::StrokeKind::Inside,
                );
                draw_overlay_badge(
                    painter,
                    Pos2::new(rect.left() + 8.0, rect.bottom() - 8.0),
                    Align2::LEFT_BOTTOM,
                    "FOKUS KIRI",
                    Color32::from_rgba_unmultiplied(11, 12, 14, 220),
                    pal.accent,
                );
            } else if podcast_focus == 3 {
                painter.image(tex.id(), rect, base_uv, Color32::from_gray(45));
                painter.image(
                    tex.id(),
                    phone_rect,
                    sub_uv(base_uv, 0.59, 0.0, 0.91, 1.0),
                    Color32::WHITE,
                );
                painter.rect_stroke(
                    phone_rect,
                    CornerRadius::same(5),
                    Stroke::new(1.8_f32, STATUS_CYAN),
                    egui::StrokeKind::Inside,
                );
                draw_overlay_badge(
                    painter,
                    Pos2::new(rect.left() + 8.0, rect.bottom() - 8.0),
                    Align2::LEFT_BOTTOM,
                    "FOKUS KANAN",
                    Color32::from_rgba_unmultiplied(11, 12, 14, 220),
                    STATUS_CYAN,
                );
            } else {
                // Auto Adaptive Preview matching the frame's detected layout
                match detected_layout {
                    ShotLayout::WideTwoPerson => {
                        painter.image(tex.id(), rect, base_uv, Color32::from_gray(145));
                        let left_cam = Rect::from_center_size(
                            Pos2::new(rect.left() + rect.width() * 0.25, rect.center().y),
                            Vec2::new(phone_w, phone_h),
                        );
                        let right_cam = Rect::from_center_size(
                            Pos2::new(rect.left() + rect.width() * 0.75, rect.center().y),
                            Vec2::new(phone_w, phone_h),
                        );
                        painter.image(
                            tex.id(),
                            left_cam,
                            sub_uv(base_uv, 0.09, 0.0, 0.41, 1.0),
                            Color32::WHITE,
                        );
                        painter.image(
                            tex.id(),
                            right_cam,
                            sub_uv(base_uv, 0.59, 0.0, 0.91, 1.0),
                            Color32::WHITE,
                        );
                        painter.rect_stroke(
                            left_cam,
                            CornerRadius::same(4),
                            Stroke::new(1.8_f32, pal.accent),
                            egui::StrokeKind::Inside,
                        );
                        painter.rect_stroke(
                            right_cam,
                            CornerRadius::same(4),
                            Stroke::new(1.8_f32, STATUS_CYAN),
                            egui::StrokeKind::Inside,
                        );
                        draw_overlay_badge(
                            painter,
                            Pos2::new(rect.left() + 8.0, rect.bottom() - 8.0),
                            Align2::LEFT_BOTTOM,
                            "AUTO: KIRI / KANAN",
                            Color32::from_rgba_unmultiplied(11, 12, 14, 220),
                            pal.accent,
                        );
                    }
                    ShotLayout::SoloCenter => {
                        painter.image(tex.id(), rect, base_uv, Color32::WHITE);
                        let left_wing =
                            Rect::from_min_max(rect.min, Pos2::new(phone_rect.left(), rect.max.y));
                        let right_wing = Rect::from_min_max(
                            Pos2::new(phone_rect.right(), rect.min.y),
                            rect.max,
                        );
                        painter.rect_filled(left_wing, CornerRadius::ZERO, bg_dim);
                        painter.rect_filled(right_wing, CornerRadius::ZERO, bg_dim);
                        painter.rect_stroke(
                            phone_rect,
                            CornerRadius::same(5),
                            Stroke::new(1.8_f32, pal.accent),
                            egui::StrokeKind::Inside,
                        );
                        draw_overlay_badge(
                            painter,
                            Pos2::new(rect.left() + 8.0, rect.bottom() - 8.0),
                            Align2::LEFT_BOTTOM,
                            "AUTO: TENGAH (SOLO)",
                            Color32::from_rgba_unmultiplied(11, 12, 14, 220),
                            pal.accent,
                        );
                    }
                    ShotLayout::SoloLeft => {
                        painter.image(tex.id(), rect, base_uv, Color32::from_gray(120));
                        let left_cam = Rect::from_center_size(
                            Pos2::new(rect.left() + rect.width() * 0.25, rect.center().y),
                            Vec2::new(phone_w, phone_h),
                        );
                        painter.image(
                            tex.id(),
                            left_cam,
                            sub_uv(base_uv, 0.09, 0.0, 0.41, 1.0),
                            Color32::WHITE,
                        );
                        painter.rect_stroke(
                            left_cam,
                            CornerRadius::same(4),
                            Stroke::new(1.8_f32, pal.accent),
                            egui::StrokeKind::Inside,
                        );
                        draw_overlay_badge(
                            painter,
                            Pos2::new(rect.left() + 8.0, rect.bottom() - 8.0),
                            Align2::LEFT_BOTTOM,
                            "AUTO: KIRI (SOLO)",
                            Color32::from_rgba_unmultiplied(11, 12, 14, 220),
                            pal.accent,
                        );
                    }
                    ShotLayout::SoloRight => {
                        painter.image(tex.id(), rect, base_uv, Color32::from_gray(120));
                        let right_cam = Rect::from_center_size(
                            Pos2::new(rect.left() + rect.width() * 0.75, rect.center().y),
                            Vec2::new(phone_w, phone_h),
                        );
                        painter.image(
                            tex.id(),
                            right_cam,
                            sub_uv(base_uv, 0.59, 0.0, 0.91, 1.0),
                            Color32::WHITE,
                        );
                        painter.rect_stroke(
                            right_cam,
                            CornerRadius::same(4),
                            Stroke::new(1.8_f32, STATUS_CYAN),
                            egui::StrokeKind::Inside,
                        );
                        draw_overlay_badge(
                            painter,
                            Pos2::new(rect.left() + 8.0, rect.bottom() - 8.0),
                            Align2::LEFT_BOTTOM,
                            "AUTO: KANAN (SOLO)",
                            Color32::from_rgba_unmultiplied(11, 12, 14, 220),
                            STATUS_CYAN,
                        );
                    }
                }
            }
        }
        AspectRatioMode::GamingWebcam => {
            painter.image(tex.id(), rect, base_uv, Color32::from_gray(45));
            let top_h = phone_h * (1.0 / 3.0);
            let top_rect = Rect::from_min_max(
                phone_rect.min,
                Pos2::new(phone_rect.max.x, phone_rect.min.y + top_h),
            );
            let bot_rect = Rect::from_min_max(
                Pos2::new(phone_rect.min.x, phone_rect.min.y + top_h),
                phone_rect.max,
            );
            let (wu0, wv0, wu1, wv1) = if webcam_corner == WebcamCorner::AutoFace {
                detected_webcam_uv
            } else {
                webcam_corner.uv_rect()
            };
            let cam_badge = if webcam_corner == WebcamCorner::AutoFace {
                "AUTO CAM"
            } else {
                "CAM"
            };
            painter.image(
                tex.id(),
                top_rect,
                sub_uv(base_uv, wu0, wv0, wu1, wv1),
                Color32::WHITE,
            );
            // Center gameplay crop (aspect ~1080:1280 inside 16:9 source -> central ~0.26..0.74 horizontal band)
            painter.image(
                tex.id(),
                bot_rect,
                sub_uv(base_uv, 0.26, 0.0, 0.74, 1.0),
                Color32::WHITE,
            );
            painter.line_segment(
                [top_rect.left_bottom(), top_rect.right_bottom()],
                Stroke::new(1.5_f32, pal.accent),
            );
            painter.rect_stroke(
                top_rect,
                CornerRadius::same(4),
                Stroke::new(1.5_f32, STATUS_CYAN),
                egui::StrokeKind::Inside,
            );
            painter.rect_stroke(
                phone_rect,
                CornerRadius::same(5),
                Stroke::new(1.8_f32, pal.accent),
                egui::StrokeKind::Inside,
            );
            draw_overlay_badge(
                painter,
                Pos2::new(phone_rect.left() + 4.0, top_rect.top() + 4.0),
                Align2::LEFT_TOP,
                cam_badge,
                Color32::from_rgba_unmultiplied(11, 12, 14, 215),
                STATUS_CYAN,
            );
            draw_overlay_badge(
                painter,
                Pos2::new(phone_rect.left() + 4.0, bot_rect.bottom() - 4.0),
                Align2::LEFT_BOTTOM,
                "GAME",
                Color32::from_rgba_unmultiplied(11, 12, 14, 215),
                pal.accent,
            );
        }
    }
}

fn render_schematic_ratio_preview(
    painter: &egui::Painter,
    rect: Rect,
    ratio: AspectRatioMode,
    webcam_corner: WebcamCorner,
    pal: &Palette,
) {
    painter.rect_filled(rect, CornerRadius::same(8), pal.control);
    let phone_h = (rect.height() - 10.0).max(20.0);
    let phone_w = (phone_h * 9.0 / 16.0).min(rect.width() * 0.48);
    let phone_rect = Rect::from_center_size(rect.center(), Vec2::new(phone_w, phone_h));

    let draw_person = |cx: f32, cy: f32, scale: f32, col: Color32| {
        painter.circle_filled(Pos2::new(cx, cy - 8.0 * scale), 6.5 * scale, col);
        painter.rect_filled(
            Rect::from_center_size(
                Pos2::new(cx, cy + 7.0 * scale),
                Vec2::new(18.0 * scale, 14.0 * scale),
            ),
            CornerRadius::same(4),
            col,
        );
    };

    match ratio {
        AspectRatioMode::Original => {
            let r16 = rect.shrink(6.0);
            painter.rect_filled(r16, CornerRadius::same(6), pal.input_bg);
            painter.rect_stroke(
                r16,
                CornerRadius::same(6),
                Stroke::new(1.5_f32, pal.accent),
                egui::StrokeKind::Inside,
            );
            draw_person(r16.left() + r16.width() * 0.28, r16.center().y, 1.0, pal.muted);
            draw_person(r16.left() + r16.width() * 0.72, r16.center().y, 1.0, pal.muted);
        }
        AspectRatioMode::VerticalCrop => {
            let full = rect.shrink(6.0);
            painter.rect_filled(full, CornerRadius::same(6), Color32::from_rgb(18, 20, 26));
            draw_person(full.center().x, full.center().y, 1.1, pal.muted);
            painter.rect_stroke(
                phone_rect,
                CornerRadius::same(5),
                Stroke::new(1.8_f32, pal.accent),
                egui::StrokeKind::Inside,
            );
        }
        AspectRatioMode::VerticalBlur => {
            painter.rect_filled(
                phone_rect,
                CornerRadius::same(5),
                Color32::from_rgb(28, 32, 42),
            );
            let vid = Rect::from_center_size(
                phone_rect.center(),
                Vec2::new(phone_w - 4.0, (phone_w - 4.0) * 9.0 / 16.0),
            );
            painter.rect_filled(vid, CornerRadius::same(3), pal.card);
            draw_person(vid.center().x, vid.center().y + 2.0, 0.75, pal.accent);
            painter.rect_stroke(
                phone_rect,
                CornerRadius::same(5),
                Stroke::new(1.8_f32, pal.accent),
                egui::StrokeKind::Inside,
            );
        }
        AspectRatioMode::PodcastAutoSpeaker => {
            let full = rect.shrink(6.0);
            painter.rect_filled(full, CornerRadius::same(6), pal.input_bg);
            let l_cam = Rect::from_center_size(
                Pos2::new(full.left() + full.width() * 0.25, full.center().y),
                Vec2::new(phone_w * 0.85, phone_h * 0.90),
            );
            let r_cam = Rect::from_center_size(
                Pos2::new(full.left() + full.width() * 0.75, full.center().y),
                Vec2::new(phone_w * 0.85, phone_h * 0.90),
            );
            draw_person(l_cam.center().x, l_cam.center().y + 2.0, 0.85, pal.accent);
            draw_person(r_cam.center().x, r_cam.center().y + 2.0, 0.85, STATUS_CYAN);
            painter.rect_stroke(
                l_cam,
                CornerRadius::same(4),
                Stroke::new(1.5_f32, pal.accent),
                egui::StrokeKind::Inside,
            );
            painter.rect_stroke(
                r_cam,
                CornerRadius::same(4),
                Stroke::new(1.5_f32, STATUS_CYAN),
                egui::StrokeKind::Inside,
            );
        }
        AspectRatioMode::PodcastSplit => {
            painter.rect_filled(phone_rect, CornerRadius::same(5), pal.input_bg);
            let mid_y = phone_rect.center().y;
            draw_person(phone_rect.center().x, phone_rect.top() + phone_h * 0.26, 0.75, pal.accent);
            draw_person(phone_rect.center().x, phone_rect.top() + phone_h * 0.76, 0.75, STATUS_CYAN);
            painter.line_segment(
                [Pos2::new(phone_rect.left(), mid_y), Pos2::new(phone_rect.right(), mid_y)],
                Stroke::new(1.2_f32, pal.accent),
            );
            painter.rect_stroke(
                phone_rect,
                CornerRadius::same(5),
                Stroke::new(1.8_f32, pal.accent),
                egui::StrokeKind::Inside,
            );
        }
        AspectRatioMode::GamingWebcam => {
            painter.rect_filled(phone_rect, CornerRadius::same(5), pal.input_bg);
            let split_y = phone_rect.top() + phone_h * (1.0 / 3.0);
            let cam_rect = Rect::from_min_max(
                phone_rect.min,
                Pos2::new(phone_rect.max.x, split_y),
            );
            draw_person(cam_rect.center().x, cam_rect.center().y + 2.0, 0.65, STATUS_CYAN);
            let game_rect = Rect::from_min_max(
                Pos2::new(phone_rect.min.x + 6.0, split_y + 6.0),
                Pos2::new(phone_rect.max.x - 6.0, phone_rect.max.y - 6.0),
            );
            painter.rect_filled(game_rect, CornerRadius::same(4), pal.card);
            painter.text(
                game_rect.center(),
                Align2::CENTER_CENTER,
                webcam_corner.label(),
                FontId::proportional(9.5),
                pal.muted,
            );
            painter.line_segment(
                [Pos2::new(phone_rect.left(), split_y), Pos2::new(phone_rect.right(), split_y)],
                Stroke::new(1.2_f32, pal.accent),
            );
            painter.rect_stroke(
                phone_rect,
                CornerRadius::same(5),
                Stroke::new(1.8_f32, pal.accent),
                egui::StrokeKind::Inside,
            );
        }
    }
}

fn draw_overlay_badge(
    painter: &egui::Painter,
    anchor_pos: Pos2,
    align: Align2,
    text: &str,
    bg: Color32,
    fg: Color32,
) {
    let font = FontId::proportional(10.5);
    let galley = painter.layout_no_wrap(text.to_string(), font, fg);
    let pad = Vec2::new(6.0, 2.0);
    let size = galley.size() + pad * 2.0;
    let rect = align.anchor_size(anchor_pos, size);
    painter.rect_filled(rect, CornerRadius::same(5), bg);
    painter.galley(rect.min + pad, galley, fg);
}

fn tool_dot_label(
    ui: &mut egui::Ui,
    name: &str,
    status: &ToolStatus,
    warning: Option<&str>,
    open_settings: &mut bool,
    pal: &Palette,
) {
    let dot_color = if !status.found {
        STATUS_RED
    } else if warning.is_some() {
        STATUS_AMBER
    } else {
        STATUS_GREEN
    };

    let tip = if !status.found {
        format!("{name} belum terdeteksi — klik untuk mengatur")
    } else if let Some(warn) = warning {
        format!(
            "{name} ({}, {warn}) — klik untuk perbaiki/update otomatis",
            status.version.as_deref().unwrap_or("terdeteksi")
        )
    } else {
        format!(
            "{name} siap ({})",
            status.version.as_deref().unwrap_or("terdeteksi")
        )
    };

    let resp = ui
        .horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            let (dot_rect, dot_resp) = ui.allocate_exact_size(Vec2::new(8.0, 14.0), Sense::click());
            ui.painter().circle_filled(dot_rect.center(), 3.2, dot_color);
            let txt_resp = ui.add(
                egui::Button::new(
                    RichText::new(name)
                        .size(11.5)
                        .color(if status.found && warning.is_none() {
                            pal.muted
                        } else {
                            dot_color
                        }),
                )
                .frame(false),
            );
            dot_resp.union(txt_resp)
        })
        .inner
        .on_hover_text(tip);

    if resp.clicked() {
        *open_settings = true;
    }
}

fn render_tool_row(
    ui: &mut egui::Ui,
    name: &str,
    icon_tex: &TextureHandle,
    status: &ToolStatus,
    warning: Option<&str>,
    custom_path: &mut Option<PathBuf>,
    pal: &Palette,
) -> bool {
    let mut changed = false;
    egui::Frame::new()
        .fill(pal.input_bg)
        .stroke(Stroke::new(1.0_f32, pal.control_border))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(10.0)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(
                    egui::Image::new(icon_tex)
                        .fit_to_exact_size(Vec2::new(26.0, 26.0))
                        .corner_radius(CornerRadius::same(6)),
                );
                let badge = if !status.found {
                    RichText::new(format!("× {name} (tidak ditemukan)"))
                        .color(STATUS_RED)
                        .strong()
                } else if let Some(warn) = warning {
                    RichText::new(format!("! {name} ({warn})"))
                        .color(STATUS_AMBER)
                        .strong()
                } else {
                    RichText::new(format!("✓ {name}"))
                        .color(STATUS_GREEN)
                        .strong()
                };
                ui.label(badge);

                if let Some(ver) = &status.version {
                    ui.label(RichText::new(ver).size(11.5).color(pal.muted));
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if custom_path.is_some() && ui.small_button("Reset").clicked() {
                        *custom_path = None;
                        changed = true;
                    }
                    if ui.small_button("Pilih File...").clicked() {
                        if let Some(file) = rfd::FileDialog::new().pick_file() {
                            *custom_path = Some(file);
                            changed = true;
                        }
                    }
                });
            });

            if let Some(p) = &status.path {
                ui.label(
                    RichText::new(p.display().to_string())
                        .monospace()
                        .size(11.0)
                        .color(pal.micro),
                );
            }
        });
    changed
}

#[allow(clippy::too_many_arguments)]
fn render_mandatory_tool_card(
    ui: &mut egui::Ui,
    pal: &Palette,
    name: &str,
    description: &str,
    icon_tex: &TextureHandle,
    found: bool,
    version: Option<&str>,
    installing: bool,
    install_status: &str,
    install_percent: Option<f32>,
    install_error: Option<&str>,
    trigger_install: &mut bool,
    picked_custom_path: &mut Option<PathBuf>,
) {
    let border_col = if found {
        Color32::from_rgba_unmultiplied(STATUS_GREEN.r(), STATUS_GREEN.g(), STATUS_GREEN.b(), 90)
    } else if installing {
        pal.accent
    } else {
        pal.control_border
    };

    egui::Frame::new()
        .fill(pal.input_bg)
        .stroke(Stroke::new(1.0_f32, border_col))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(
                    egui::Image::new(icon_tex)
                        .fit_to_exact_size(Vec2::new(28.0, 28.0))
                        .corner_radius(CornerRadius::same(6)),
                );
                ui.add_space(4.0);

                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(name).size(13.5).strong().color(pal.text));
                        if found {
                            ui.label(
                                RichText::new("✓ Terpasang")
                                    .size(11.5)
                                    .strong()
                                    .color(STATUS_GREEN),
                            );
                            if let Some(ver) = version {
                                let short_ver: String = ver.chars().take(28).collect();
                                ui.label(RichText::new(short_ver).size(11.0).color(pal.micro));
                            }
                        } else if installing {
                            ui.spinner();
                            let pct = install_percent.unwrap_or(0.0);
                            ui.label(
                                RichText::new(format!("Memasang... {pct:.0}%"))
                                    .size(11.5)
                                    .strong()
                                    .color(pal.accent),
                            );
                        } else {
                            ui.label(
                                RichText::new("✕ Wajib dipasang")
                                    .size(11.5)
                                    .strong()
                                    .color(STATUS_RED),
                            );
                        }
                    });
                    ui.label(RichText::new(description).size(11.5).color(pal.muted));
                });

                if !found && !installing {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(secondary_button("Pilih .exe", pal).min_size(Vec2::new(82.0, 28.0)))
                            .clicked()
                        {
                            if let Some(file) = rfd::FileDialog::new()
                                .add_filter("Executable", &["exe"])
                                .pick_file()
                            {
                                *picked_custom_path = Some(file);
                            }
                        }
                        if ui
                            .add(lime_button("Pasang").min_size(Vec2::new(76.0, 28.0)))
                            .clicked()
                        {
                            *trigger_install = true;
                        }
                    });
                }
            });

            if installing {
                ui.add_space(6.0);
                let frac = (install_percent.unwrap_or(0.0) / 100.0).clamp(0.0, 1.0);
                ui.add(
                    egui::ProgressBar::new(frac)
                        .fill(pal.accent)
                        .text(install_status.to_string()),
                );
            }
            if let Some(err) = install_error {
                ui.add_space(4.0);
                ui.label(RichText::new(err).size(11.5).color(STATUS_RED));
            }
        });
}

fn settings_card(pal: &Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(pal.input_bg)
        .stroke(Stroke::new(1.0_f32, pal.control_border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 10))
}

fn settings_nav_pill(
    ui: &mut egui::Ui,
    pal: &Palette,
    label: &str,
    active: bool,
    dot: Option<Color32>,
    full_width: bool,
) -> egui::Response {
    let w = if full_width { 150.0 } else { 0.0 };
    let h = 32.0;
    let fill = if active {
        pal.control_hover
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if active {
        Stroke::new(1.0_f32, pal.accent)
    } else {
        Stroke::NONE
    };
    let mut btn = egui::Button::new(
        RichText::new(label)
            .size(12.5)
            .strong()
            .color(if active { pal.accent } else { pal.text }),
    )
    .fill(fill)
    .stroke(stroke)
    .corner_radius(CornerRadius::same(8));
    if full_width {
        btn = btn.min_size(Vec2::new(w, h));
    } else {
        btn = btn.min_size(Vec2::new(0.0, 28.0));
    }
    let resp = ui.add(btn);
    if active && full_width {
        let bar = Rect::from_min_max(
            Pos2::new(resp.rect.left() + 2.0, resp.rect.top() + 6.0),
            Pos2::new(resp.rect.left() + 5.0, resp.rect.bottom() - 6.0),
        );
        ui.painter()
            .rect_filled(bar, CornerRadius::same(2), pal.accent);
    }
    if let Some(dot_col) = dot {
        let center = Pos2::new(resp.rect.right() - 10.0, resp.rect.center().y);
        ui.painter().circle_filled(center, 3.2, dot_col);
    }
    resp
}

fn sanitize_clip_label(title: &str) -> String {
    let trimmed = title.trim();
    if trimmed.is_empty() {
        return "Momen Trending (AI)".to_string();
    }
    let clipped: String = trimmed.chars().take(42).collect();
    clipped.trim().to_string()
}
