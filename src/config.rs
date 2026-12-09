use directories::{ProjectDirs, UserDirs};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Video/audio quality presets tailored for beginner-friendly selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum QualityPreset {
    #[default]
    BestMp4,
    P1080,
    P720,
    P480,
    AudioMp3,
}

impl QualityPreset {
    pub const ALL: [QualityPreset; 5] = [
        QualityPreset::BestMp4,
        QualityPreset::P1080,
        QualityPreset::P720,
        QualityPreset::P480,
        QualityPreset::AudioMp3,
    ];

    pub fn label(self) -> &'static str {
        match self {
            QualityPreset::BestMp4 => "Terbaik (MP4)",
            QualityPreset::P1080 => "1080p Full HD",
            QualityPreset::P720 => "720p HD",
            QualityPreset::P480 => "480p Hemat",
            QualityPreset::AudioMp3 => "Audio (MP3)",
        }
    }
}

/// Preferred hardware/software video encoder when re-encoding precise clips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum VideoEncoderPreference {
    #[default]
    Auto,
    Nvenc,
    Amf,
    Qsv,
    Cpu,
}

impl VideoEncoderPreference {
    pub const ALL: [VideoEncoderPreference; 5] = [
        VideoEncoderPreference::Auto,
        VideoEncoderPreference::Nvenc,
        VideoEncoderPreference::Amf,
        VideoEncoderPreference::Qsv,
        VideoEncoderPreference::Cpu,
    ];

    pub fn label(self) -> &'static str {
        match self {
            VideoEncoderPreference::Auto => "Auto (GPU jika tersedia)",
            VideoEncoderPreference::Nvenc => "NVIDIA GPU (NVENC)",
            VideoEncoderPreference::Amf => "AMD GPU (AMF)",
            VideoEncoderPreference::Qsv => "Intel GPU (QuickSync)",
            VideoEncoderPreference::Cpu => "CPU (libx264)",
        }
    }
}

/// Accuracy/size presets for offline Whisper.cpp speech recognition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WhisperModelPreset {
    #[default]
    LargeV3Turbo,
    Small,
    Base,
}

impl WhisperModelPreset {
    pub const ALL: [WhisperModelPreset; 3] = [
        WhisperModelPreset::LargeV3Turbo,
        WhisperModelPreset::Small,
        WhisperModelPreset::Base,
    ];

    pub fn filename(self) -> &'static str {
        match self {
            WhisperModelPreset::LargeV3Turbo => "ggml-large-v3-turbo-q5_0.bin",
            WhisperModelPreset::Small => "ggml-small.bin",
            WhisperModelPreset::Base => "ggml-base.bin",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            WhisperModelPreset::LargeV3Turbo => "Akurat Pro (Large-v3-Turbo ~547 MB)",
            WhisperModelPreset::Small => "Seimbang (Small ~466 MB)",
            WhisperModelPreset::Base => "Ringan (Base ~142 MB)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            WhisperModelPreset::LargeV3Turbo => "Large-v3-Turbo",
            WhisperModelPreset::Small => "Small",
            WhisperModelPreset::Base => "Base",
        }
    }

    pub fn url(self) -> &'static str {
        match self {
            WhisperModelPreset::LargeV3Turbo => {
                "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin"
            }
            WhisperModelPreset::Small => {
                "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin"
            }
            WhisperModelPreset::Base => {
                "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin"
            }
        }
    }

    pub fn min_bytes(self) -> u64 {
        match self {
            WhisperModelPreset::LargeV3Turbo | WhisperModelPreset::Small => 100_000_000,
            WhisperModelPreset::Base => 10_000_000,
        }
    }
}

/// Position of the creator's webcam overlay in source 16:9 gameplay videos.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WebcamCorner {
    #[default]
    AutoFace,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
    Custom {
        x_pct: u8,
        y_pct: u8,
    },
}

impl WebcamCorner {
    pub const ALL: [WebcamCorner; 5] = [
        WebcamCorner::AutoFace,
        WebcamCorner::TopLeft,
        WebcamCorner::TopRight,
        WebcamCorner::BottomLeft,
        WebcamCorner::BottomRight,
    ];

    pub fn label(self) -> &'static str {
        match self {
            WebcamCorner::AutoFace => "Auto Wajah (AI)",
            WebcamCorner::TopLeft => "Kiri Atas",
            WebcamCorner::TopRight => "Kanan Atas",
            WebcamCorner::BottomLeft => "Kiri Bawah",
            WebcamCorner::BottomRight => "Kanan Bawah",
            WebcamCorner::Custom { .. } => "Posisi Manual",
        }
    }

    pub fn uv_rect(self) -> (f32, f32, f32, f32) {
        match self {
            WebcamCorner::AutoFace => (0.0, 0.68, 0.28, 1.0),
            WebcamCorner::TopLeft => (0.0, 0.0, 0.28, 0.32),
            WebcamCorner::TopRight => (0.72, 0.0, 1.0, 0.32),
            WebcamCorner::BottomLeft => (0.0, 0.68, 0.28, 1.0),
            WebcamCorner::BottomRight => (0.72, 0.68, 1.0, 1.0),
            WebcamCorner::Custom { x_pct, y_pct } => {
                let xf = (f32::from(x_pct.min(100)) / 100.0).clamp(0.0, 1.0);
                let yf = (f32::from(y_pct.min(100)) / 100.0).clamp(0.0, 1.0);
                let u0 = xf * (1.0 - 0.28);
                let v0 = yf * (1.0 - 0.32);
                (u0, v0, u0 + 0.28, v0 + 0.32)
            }
        }
    }
}

/// Output video aspect ratio framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AspectRatioMode {
    #[default]
    Original,
    VerticalCrop,
    VerticalBlur,
    PodcastAutoSpeaker,
    PodcastSplit,
    GamingWebcam,
}

impl AspectRatioMode {
    pub const ALL: [AspectRatioMode; 6] = [
        AspectRatioMode::Original,
        AspectRatioMode::VerticalCrop,
        AspectRatioMode::VerticalBlur,
        AspectRatioMode::PodcastAutoSpeaker,
        AspectRatioMode::PodcastSplit,
        AspectRatioMode::GamingWebcam,
    ];

    pub fn label(self) -> &'static str {
        match self {
            AspectRatioMode::Original => "16:9 Asli",
            AspectRatioMode::VerticalCrop => "9:16 Crop Tengah",
            AspectRatioMode::VerticalBlur => "9:16 Blur BG",
            AspectRatioMode::PodcastAutoSpeaker => "9:16 Podcast Auto-Kamera",
            AspectRatioMode::PodcastSplit => "9:16 Podcast Split",
            AspectRatioMode::GamingWebcam => "9:16 Gaming Webcam",
        }
    }

    pub fn short_desc(self) -> &'static str {
        match self {
            AspectRatioMode::Original => "Format asli 16:9 tanpa crop",
            AspectRatioMode::VerticalCrop => "Potong fokus tengah 1080×1920",
            AspectRatioMode::VerticalBlur => "Video utuh di tengah + latar blur",
            AspectRatioMode::PodcastAutoSpeaker => {
                "Otomatis ikuti solo tengah & pindah Kiri/Kanan"
            }
            AspectRatioMode::PodcastSplit => "2 pembicara sekaligus: Kiri di atas, Kanan di bawah",
            AspectRatioMode::GamingWebcam => "Webcam di atas + Gameplay fokus di bawah",
        }
    }

    pub fn file_tag(self) -> &'static str {
        match self {
            AspectRatioMode::Original => "16x9",
            AspectRatioMode::VerticalCrop => "9x16-Crop",
            AspectRatioMode::VerticalBlur => "9x16-Blur",
            AspectRatioMode::PodcastAutoSpeaker => "9x16-Podcast",
            AspectRatioMode::PodcastSplit => "9x16-Split",
            AspectRatioMode::GamingWebcam => "9x16-Gaming",
        }
    }

    pub fn is_vertical(self) -> bool {
        !matches!(self, AspectRatioMode::Original)
    }

    pub fn uses_dynamic_speaker_tracking(self) -> bool {
        matches!(self, AspectRatioMode::PodcastAutoSpeaker)
    }

    pub fn uses_dynamic_filter(self, corner: WebcamCorner) -> bool {
        matches!(self, AspectRatioMode::PodcastAutoSpeaker)
            || (matches!(self, AspectRatioMode::GamingWebcam) && corner == WebcamCorner::AutoFace)
    }

    pub fn ffmpeg_vf_with_webcam(self, corner: WebcamCorner) -> Option<String> {
        match self {
            AspectRatioMode::Original | AspectRatioMode::PodcastAutoSpeaker => None,
            AspectRatioMode::VerticalCrop => {
                Some("scale=1080:1920:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:1920".to_string())
            }
            AspectRatioMode::VerticalBlur => Some(
                "split[bg][fg];[bg]scale=270:480:force_original_aspect_ratio=increase:flags=fast_bilinear,crop=270:480,boxblur=6:2,scale=1080:1920:flags=fast_bilinear[bgb];[fg]scale=1080:-2:flags=bilinear[fg2];[bgb][fg2]overlay=(W-w)/2:(H-h)/2:shortest=1".to_string(),
            ),
            AspectRatioMode::PodcastSplit => Some(
                "split[l][r];[l]crop=iw/2:ih:0:0,scale=1080:960:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:960[top];[r]crop=iw/2:ih:iw/2:0,scale=1080:960:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:960[bot];[top][bot]vstack".to_string(),
            ),
            AspectRatioMode::GamingWebcam => match corner {
                WebcamCorner::AutoFace => None,
                WebcamCorner::TopLeft => Some("split[cam][game];[cam]crop=iw*0.28:ih*0.32:0:0,scale=1080:640:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:640[top];[game]scale=1080:1280:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:1280[bot];[top][bot]vstack".to_string()),
                WebcamCorner::TopRight => Some("split[cam][game];[cam]crop=iw*0.28:ih*0.32:iw*0.72:0,scale=1080:640:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:640[top];[game]scale=1080:1280:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:1280[bot];[top][bot]vstack".to_string()),
                WebcamCorner::BottomLeft => Some("split[cam][game];[cam]crop=iw*0.28:ih*0.32:0:ih*0.68,scale=1080:640:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:640[top];[game]scale=1080:1280:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:1280[bot];[top][bot]vstack".to_string()),
                WebcamCorner::BottomRight => Some("split[cam][game];[cam]crop=iw*0.28:ih*0.32:iw*0.72:ih*0.68,scale=1080:640:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:640[top];[game]scale=1080:1280:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:1280[bot];[top][bot]vstack".to_string()),
                WebcamCorner::Custom { x_pct, y_pct } => {
                    let xf = (f64::from(x_pct.min(100)) / 100.0).clamp(0.0, 1.0);
                    let yf = (f64::from(y_pct.min(100)) / 100.0).clamp(0.0, 1.0);
                    Some(format!(
                        "split[cam][game];[cam]crop=iw*0.28:ih*0.32:(iw-iw*0.28)*{xf:.3}:(ih-ih*0.32)*{yf:.3},scale=1080:640:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:640[top];[game]scale=1080:1280:force_original_aspect_ratio=increase:flags=bilinear,crop=1080:1280[bot];[top][bot]vstack"
                    ))
                }
            },
        }
    }

    pub fn ffmpeg_vf(self) -> Option<String> {
        self.ffmpeg_vf_with_webcam(WebcamCorner::BottomLeft)
    }
}

/// Subtitle / caption handling mode for YouTube and local downloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SubtitleMode {
    #[default]
    Off,
    CapCutAutoCaption,
    BurnIn,
    DownloadSrt,
}

impl SubtitleMode {
    pub const ALL: [SubtitleMode; 4] = [
        SubtitleMode::Off,
        SubtitleMode::CapCutAutoCaption,
        SubtitleMode::BurnIn,
        SubtitleMode::DownloadSrt,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SubtitleMode::Off => "Tanpa Sub",
            SubtitleMode::CapCutAutoCaption => "AI Caption (CapCut)",
            SubtitleMode::BurnIn => "Tempel Klasik",
            SubtitleMode::DownloadSrt => "Simpan .srt",
        }
    }
}

/// Preferred subtitle / speech language priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SubtitleLang {
    #[default]
    Id,
    IdEn,
    En,
}

impl SubtitleLang {
    pub const ALL: [SubtitleLang; 3] = [SubtitleLang::Id, SubtitleLang::IdEn, SubtitleLang::En];

    pub fn label(self) -> &'static str {
        match self {
            SubtitleLang::Id => "Indonesia",
            SubtitleLang::IdEn => "ID / EN",
            SubtitleLang::En => "Inggris",
        }
    }

    pub fn ytdlp_code(self) -> &'static str {
        match self {
            SubtitleLang::Id => "id",
            SubtitleLang::IdEn => "id,en",
            SubtitleLang::En => "en",
        }
    }

    pub fn whisper_code(self) -> &'static str {
        match self {
            SubtitleLang::Id => "id",
            SubtitleLang::IdEn => "auto",
            SubtitleLang::En => "en",
        }
    }

    pub fn whisper_prompt(self) -> &'static str {
        match self {
            SubtitleLang::Id => {
                "Transkripsi percakapan bahasa Indonesia yang jelas, natural, dengan ejaan yang benar."
            }
            SubtitleLang::IdEn => {
                "Transkripsi percakapan bahasa Indonesia dan Inggris yang jelas dan akurat."
            }
            SubtitleLang::En => "Clear and accurate English transcription with natural punctuation.",
        }
    }
}

/// Browser profile source for `yt-dlp --cookies-from-browser`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum BrowserCookieSource {
    #[default]
    None,
    Chrome,
    Edge,
    Firefox,
    Brave,
    Opera,
}

impl BrowserCookieSource {
    pub const ALL: [BrowserCookieSource; 6] = [
        BrowserCookieSource::None,
        BrowserCookieSource::Chrome,
        BrowserCookieSource::Edge,
        BrowserCookieSource::Firefox,
        BrowserCookieSource::Brave,
        BrowserCookieSource::Opera,
    ];

    pub fn label(self) -> &'static str {
        match self {
            BrowserCookieSource::None => "Nonaktif",
            BrowserCookieSource::Chrome => "Google Chrome",
            BrowserCookieSource::Edge => "Microsoft Edge",
            BrowserCookieSource::Firefox => "Mozilla Firefox",
            BrowserCookieSource::Brave => "Brave",
            BrowserCookieSource::Opera => "Opera",
        }
    }

    pub fn ytdlp_arg(self) -> Option<&'static str> {
        match self {
            BrowserCookieSource::None => None,
            BrowserCookieSource::Chrome => Some("chrome"),
            BrowserCookieSource::Edge => Some("edge"),
            BrowserCookieSource::Firefox => Some("firefox"),
            BrowserCookieSource::Brave => Some("brave"),
            BrowserCookieSource::Opera => Some("opera"),
        }
    }
}

/// Persistent user configuration saved as JSON in the local AppData config directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub download_dir: PathBuf,
    pub quality: QualityPreset,
    pub precise_cut: bool,
    pub video_encoder: VideoEncoderPreference,
    pub aspect_ratio: AspectRatioMode,
    pub selected_ratios: Vec<AspectRatioMode>,
    pub webcam_corner: WebcamCorner,
    pub subtitle_mode: SubtitleMode,
    pub subtitle_lang: SubtitleLang,
    pub browser_cookies: BrowserCookieSource,
    pub subfolder_per_video: bool,
    pub notify_sound: bool,
    pub enable_ejs_remote: bool,
    pub custom_ytdlp: Option<PathBuf>,
    pub custom_ffmpeg: Option<PathBuf>,
    pub custom_deno: Option<PathBuf>,
    pub custom_whisper: Option<PathBuf>,
    pub custom_whisper_model: Option<PathBuf>,
    pub whisper_model: WhisperModelPreset,
    pub auto_position_viral: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            download_dir: default_download_dir(),
            quality: QualityPreset::BestMp4,
            precise_cut: true,
            video_encoder: VideoEncoderPreference::Auto,
            aspect_ratio: AspectRatioMode::Original,
            selected_ratios: vec![AspectRatioMode::Original],
            webcam_corner: WebcamCorner::AutoFace,
            subtitle_mode: SubtitleMode::Off,
            subtitle_lang: SubtitleLang::Id,
            browser_cookies: BrowserCookieSource::None,
            subfolder_per_video: false,
            notify_sound: true,
            enable_ejs_remote: true,
            custom_ytdlp: None,
            custom_ffmpeg: None,
            custom_deno: None,
            custom_whisper: None,
            custom_whisper_model: None,
            whisper_model: WhisperModelPreset::LargeV3Turbo,
            auto_position_viral: true,
        }
    }
}

/// Returns the default download directory (`Videos\Clipper`, falling back to `Downloads\Clipper`).
pub fn default_download_dir() -> PathBuf {
    if let Some(user_dirs) = UserDirs::new() {
        if let Some(video_dir) = user_dirs.video_dir() {
            return video_dir.join("Clipper");
        }
        if let Some(dl_dir) = user_dirs.download_dir() {
            return dl_dir.join("Clipper");
        }
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("ClipperDownloads")
}

fn config_file_path() -> Option<PathBuf> {
    ProjectDirs::from("com", "Clipper", "Clipper")
        .map(|dirs| dirs.config_dir().join("config.json"))
}

impl AppConfig {
    /// Loads saved config from disk, or returns defaults if missing/unreadable.
    pub fn load() -> Self {
        let Some(path) = config_file_path() else {
            return Self::default();
        };
        let Ok(contents) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        let mut cfg: Self = serde_json::from_str(&contents).unwrap_or_default();
        if cfg.selected_ratios.is_empty() {
            cfg.selected_ratios = vec![cfg.aspect_ratio];
        }
        cfg
    }

    /// Saves config to disk, creating parent directories if needed.
    pub fn save(&self) {
        let Some(path) = config_file_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(&path, json);
        }
    }

    /// Returns deduplicated active ratios in `AspectRatioMode::ALL` order, always non-empty.
    pub fn effective_ratios(&self) -> Vec<AspectRatioMode> {
        let mut out = Vec::new();
        for &candidate in &AspectRatioMode::ALL {
            if self.selected_ratios.contains(&candidate) && !out.contains(&candidate) {
                out.push(candidate);
            }
        }
        if out.is_empty() {
            out.push(self.aspect_ratio);
        }
        out
    }

    pub fn is_ratio_selected(&self, ratio: AspectRatioMode) -> bool {
        self.effective_ratios().contains(&ratio)
    }

    /// Toggles `ratio` in multi-ratio selection while keeping at least one ratio active.
    pub fn toggle_ratio(&mut self, ratio: AspectRatioMode) {
        let mut current = self.effective_ratios();
        if let Some(pos) = current.iter().position(|&r| r == ratio) {
            if current.len() <= 1 {
                self.aspect_ratio = ratio;
                self.selected_ratios = current;
                return;
            }
            current.remove(pos);
            if self.aspect_ratio == ratio {
                self.aspect_ratio = current[0];
            }
        } else {
            current.push(ratio);
            self.aspect_ratio = ratio;
        }
        let ordered: Vec<AspectRatioMode> = AspectRatioMode::ALL
            .iter()
            .copied()
            .filter(|r| current.contains(r))
            .collect();
        self.selected_ratios = ordered;
    }

    /// Selects a single ratio as both active preview focus and sole export target.
    pub fn set_single_ratio(&mut self, ratio: AspectRatioMode) {
        self.aspect_ratio = ratio;
        self.selected_ratios = vec![ratio];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gaming_webcam_vf_and_uv() {
        assert!(AspectRatioMode::GamingWebcam.uses_dynamic_filter(WebcamCorner::AutoFace));
        assert!(AspectRatioMode::GamingWebcam
            .ffmpeg_vf_with_webcam(WebcamCorner::AutoFace)
            .is_none());
        assert!(!AspectRatioMode::GamingWebcam.uses_dynamic_filter(WebcamCorner::BottomLeft));

        for corner in [
            WebcamCorner::TopLeft,
            WebcamCorner::TopRight,
            WebcamCorner::BottomLeft,
            WebcamCorner::BottomRight,
            WebcamCorner::Custom {
                x_pct: 90,
                y_pct: 62,
            },
        ] {
            let vf = AspectRatioMode::GamingWebcam
                .ffmpeg_vf_with_webcam(corner)
                .expect("fixed/custom gaming webcam should produce static filter");
            assert!(!vf.contains(' '), "yt-dlp filter must contain zero spaces");
            assert!(vf.contains("vstack"));
            assert!(vf.contains("1080:640"));
            assert!(vf.contains("1080:1280"));
            let (u0, v0, u1, v1) = corner.uv_rect();
            assert!(u0 < u1 && v0 < v1);
        }
    }

    #[test]
    fn test_multi_ratio_config_helpers() {
        let mut cfg = AppConfig::default();
        assert!(cfg.auto_position_viral);
        assert_eq!(cfg.effective_ratios(), vec![AspectRatioMode::Original]);

        // Cannot uncheck the last active ratio
        cfg.toggle_ratio(AspectRatioMode::Original);
        assert_eq!(cfg.effective_ratios(), vec![AspectRatioMode::Original]);

        // Adding a second ratio selects both and moves preview focus to new one
        cfg.toggle_ratio(AspectRatioMode::GamingWebcam);
        assert_eq!(
            cfg.effective_ratios(),
            vec![AspectRatioMode::Original, AspectRatioMode::GamingWebcam]
        );
        assert_eq!(cfg.aspect_ratio, AspectRatioMode::GamingWebcam);
        assert!(cfg.is_ratio_selected(AspectRatioMode::Original));
        assert!(cfg.is_ratio_selected(AspectRatioMode::GamingWebcam));

        // Removing the focused ratio moves preview focus to remaining one
        cfg.toggle_ratio(AspectRatioMode::GamingWebcam);
        assert_eq!(cfg.effective_ratios(), vec![AspectRatioMode::Original]);
        assert_eq!(cfg.aspect_ratio, AspectRatioMode::Original);

        cfg.set_single_ratio(AspectRatioMode::VerticalCrop);
        assert_eq!(cfg.effective_ratios(), vec![AspectRatioMode::VerticalCrop]);
        assert_eq!(cfg.aspect_ratio, AspectRatioMode::VerticalCrop);
    }
}
