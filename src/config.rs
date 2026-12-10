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

/// Returns true when the configured model selector means "auto-pick best & cheapest".
pub fn is_auto_model(model: &str) -> bool {
    let t = model.trim();
    t.is_empty() || t.eq_ignore_ascii_case("auto")
}

/// Supported BYOK (Bring Your Own Key) cloud and local AI providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum AiProvider {
    #[default]
    Gemini,
    OpenRouter,
    Groq,
    OpenAi,
    DeepSeek,
    Ollama,
    CustomOpenAi,
}

impl AiProvider {
    pub const ALL: [AiProvider; 7] = [
        AiProvider::Gemini,
        AiProvider::OpenRouter,
        AiProvider::Groq,
        AiProvider::OpenAi,
        AiProvider::DeepSeek,
        AiProvider::Ollama,
        AiProvider::CustomOpenAi,
    ];

    pub fn label(self) -> &'static str {
        match self {
            AiProvider::Gemini => "Gemini",
            AiProvider::OpenRouter => "OpenRouter",
            AiProvider::Groq => "Groq",
            AiProvider::OpenAi => "OpenAI",
            AiProvider::DeepSeek => "DeepSeek",
            AiProvider::Ollama => "Ollama (Lokal)",
            AiProvider::CustomOpenAi => "Custom API",
        }
    }

    pub fn short_hint(self) -> &'static str {
        match self {
            AiProvider::Gemini => {
                "Google AI Studio (aistudio.google.com) — ada tier gratis & mendukung context 1 juta token untuk livestream panjang."
            }
            AiProvider::OpenRouter => {
                "OpenRouter (openrouter.ai) — satu API key untuk puluhan model gratis & berbayar (Gemini, DeepSeek, Llama, Claude)."
            }
            AiProvider::Groq => {
                "Groq Cloud (console.groq.com) — inferensi super cepat dengan tier gratis untuk Llama & Qwen."
            }
            AiProvider::OpenAi => {
                "OpenAI Platform (platform.openai.com) — mendukung GPT-4o mini / GPT-4.1 dengan output JSON terstruktur."
            }
            AiProvider::DeepSeek => {
                "DeepSeek API (platform.deepseek.com) — hemat biaya dan akurat memahami konteks panjang."
            }
            AiProvider::Ollama => {
                "Ollama lokal 100% gratis & offline tanpa API key. Clipper dapat mendeteksi RAM/VRAM PC Anda, memasang Ollama, dan mengunduh model terbaik secara otomatis dalam 1 klik."
            }
            AiProvider::CustomOpenAi => {
                "Endpoint OpenAI-compatible apa pun (LM Studio, vLLM, Together, Mistral, proxy internal)."
            }
        }
    }

    pub fn requires_api_key(self) -> bool {
        !matches!(self, AiProvider::Ollama | AiProvider::CustomOpenAi)
    }

    pub fn uses_custom_base_url(self) -> bool {
        matches!(self, AiProvider::Ollama | AiProvider::CustomOpenAi)
    }

    pub fn default_base_url(self) -> &'static str {
        match self {
            AiProvider::Gemini => "https://generativelanguage.googleapis.com",
            AiProvider::OpenRouter => "https://openrouter.ai/api/v1",
            AiProvider::Groq => "https://api.groq.com/openai/v1",
            AiProvider::OpenAi => "https://api.openai.com/v1",
            AiProvider::DeepSeek => "https://api.deepseek.com/v1",
            AiProvider::Ollama => "http://localhost:11434",
            AiProvider::CustomOpenAi => "http://localhost:1234/v1",
        }
    }

    pub fn default_model(self) -> &'static str {
        "auto"
    }

    pub fn fallback_models(self) -> &'static [&'static str] {
        match self {
            AiProvider::Gemini => &[
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash",
                "gemini-2.5-flash-lite",
                "gemini-2.5-flash",
                "gemini-2.0-flash",
            ],
            AiProvider::OpenRouter => &[
                "google/gemini-2.5-flash-lite",
                "meta-llama/llama-3.3-70b-instruct:free",
                "deepseek/deepseek-chat-v3-0324",
                "openai/gpt-4o-mini",
            ],
            AiProvider::Groq => &[
                "llama-3.3-70b-versatile",
                "qwen/qwen3-32b",
                "llama-3.1-8b-instant",
            ],
            AiProvider::OpenAi => &["gpt-4.1-mini", "gpt-4o-mini", "gpt-4.1-nano"],
            AiProvider::DeepSeek => &["deepseek-chat", "deepseek-reasoner"],
            AiProvider::Ollama => &[
                "qwen2.5:32b",
                "gemma3:27b",
                "qwen2.5:14b",
                "gemma3:12b",
                "qwen2.5:7b",
                "gemma3:4b",
                "qwen2.5:3b",
                "qwen2.5:1.5b",
            ],
            AiProvider::CustomOpenAi => &[],
        }
    }

    pub fn suggested_models(self) -> &'static [&'static str] {
        match self {
            AiProvider::Gemini => &[
                "auto",
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash",
                "gemini-2.5-flash-lite",
            ],
            AiProvider::OpenRouter => &[
                "auto",
                "google/gemini-2.5-flash-lite",
                "deepseek/deepseek-chat-v3-0324",
                "meta-llama/llama-3.3-70b-instruct:free",
            ],
            AiProvider::Groq => &[
                "auto",
                "llama-3.3-70b-versatile",
                "qwen/qwen3-32b",
                "llama-3.1-8b-instant",
            ],
            AiProvider::OpenAi => &["auto", "gpt-4.1-mini", "gpt-4o-mini", "gpt-4.1-nano"],
            AiProvider::DeepSeek => &["auto", "deepseek-chat", "deepseek-reasoner"],
            AiProvider::Ollama => &[
                "auto",
                "qwen2.5:32b",
                "qwen2.5:14b",
                "gemma3:12b",
                "qwen2.5:7b",
                "gemma3:4b",
                "qwen2.5:3b",
            ],
            AiProvider::CustomOpenAi => &["auto"],
        }
    }
}

/// Content focus style used by the AI viral moment finder prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ViralStylePreset {
    #[default]
    Auto,
    Funny,
    PodcastInsight,
    DebateHook,
    GamingHighlight,
}

impl ViralStylePreset {
    pub const ALL: [ViralStylePreset; 5] = [
        ViralStylePreset::Auto,
        ViralStylePreset::Funny,
        ViralStylePreset::PodcastInsight,
        ViralStylePreset::DebateHook,
        ViralStylePreset::GamingHighlight,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ViralStylePreset::Auto => "Otomatis",
            ViralStylePreset::Funny => "Lucu / Kocak",
            ViralStylePreset::PodcastInsight => "Podcast / Insight",
            ViralStylePreset::DebateHook => "Debat / Hook",
            ViralStylePreset::GamingHighlight => "Highlight Gaming",
        }
    }

    pub fn prompt_instruction(self) -> &'static str {
        match self {
            ViralStylePreset::Auto => {
                "Cari momen paling berpotensi viral secara umum: hook kuat di awal, emosi memuncak, plot twist, punchline, atau pernyataan paling menggugah untuk Reels/TikTok/Shorts."
            }
            ViralStylePreset::Funny => {
                "Fokus pada momen lucu, kocak, salah tingkah, celetukan spontan, tawa pecah, atau punchline komedi yang bikin penonton ulang dan share."
            }
            ViralStylePreset::PodcastInsight => {
                "Fokus pada insight daging, nasihat berharga, cerita inspiratif, pengakuan jujur, atau rangkuman padat bernilai tinggi."
            }
            ViralStylePreset::DebateHook => {
                "Fokus pada argumen panas, opini kontroversial, adu argumen tajam, pertanyaan menohok, atau hook pembuka yang memancing komentar."
            }
            ViralStylePreset::GamingHighlight => {
                "Fokus pada momen gaming intens: clutch, panik/jumpscare, rage lucu, comeback epik, fail tak terduga, atau reaksi streamer paling pecah."
            }
        }
    }
}

/// Persistent BYOK AI configuration & viral clip finder preferences.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AiSettings {
    pub provider: AiProvider,
    pub gemini_api_key: String,
    pub gemini_model: String,
    pub openrouter_api_key: String,
    pub openrouter_model: String,
    pub groq_api_key: String,
    pub groq_model: String,
    pub openai_api_key: String,
    pub openai_model: String,
    pub deepseek_api_key: String,
    pub deepseek_model: String,
    pub ollama_base_url: String,
    pub ollama_model: String,
    pub custom_base_url: String,
    pub custom_api_key: String,
    pub custom_model: String,
    pub viral_style: ViralStylePreset,
    pub viral_target_secs: u32,
    pub viral_max_clips: usize,
    pub use_heatmap_boost: bool,
}

impl Default for AiSettings {
    fn default() -> Self {
        Self {
            provider: AiProvider::Gemini,
            gemini_api_key: String::new(),
            gemini_model: AiProvider::Gemini.default_model().to_string(),
            openrouter_api_key: String::new(),
            openrouter_model: AiProvider::OpenRouter.default_model().to_string(),
            groq_api_key: String::new(),
            groq_model: AiProvider::Groq.default_model().to_string(),
            openai_api_key: String::new(),
            openai_model: AiProvider::OpenAi.default_model().to_string(),
            deepseek_api_key: String::new(),
            deepseek_model: AiProvider::DeepSeek.default_model().to_string(),
            ollama_base_url: AiProvider::Ollama.default_base_url().to_string(),
            ollama_model: AiProvider::Ollama.default_model().to_string(),
            custom_base_url: AiProvider::CustomOpenAi.default_base_url().to_string(),
            custom_api_key: String::new(),
            custom_model: AiProvider::CustomOpenAi.default_model().to_string(),
            viral_style: ViralStylePreset::Auto,
            viral_target_secs: 60,
            viral_max_clips: 5,
            use_heatmap_boost: true,
        }
    }
}

impl AiSettings {
    pub fn api_key(&self, p: AiProvider) -> &str {
        match p {
            AiProvider::Gemini => &self.gemini_api_key,
            AiProvider::OpenRouter => &self.openrouter_api_key,
            AiProvider::Groq => &self.groq_api_key,
            AiProvider::OpenAi => &self.openai_api_key,
            AiProvider::DeepSeek => &self.deepseek_api_key,
            AiProvider::Ollama => "",
            AiProvider::CustomOpenAi => &self.custom_api_key,
        }
    }

    pub fn api_key_mut(&mut self, p: AiProvider) -> Option<&mut String> {
        match p {
            AiProvider::Gemini => Some(&mut self.gemini_api_key),
            AiProvider::OpenRouter => Some(&mut self.openrouter_api_key),
            AiProvider::Groq => Some(&mut self.groq_api_key),
            AiProvider::OpenAi => Some(&mut self.openai_api_key),
            AiProvider::DeepSeek => Some(&mut self.deepseek_api_key),
            AiProvider::Ollama => None,
            AiProvider::CustomOpenAi => Some(&mut self.custom_api_key),
        }
    }

    pub fn model(&self, p: AiProvider) -> &str {
        match p {
            AiProvider::Gemini => &self.gemini_model,
            AiProvider::OpenRouter => &self.openrouter_model,
            AiProvider::Groq => &self.groq_model,
            AiProvider::OpenAi => &self.openai_model,
            AiProvider::DeepSeek => &self.deepseek_model,
            AiProvider::Ollama => &self.ollama_model,
            AiProvider::CustomOpenAi => &self.custom_model,
        }
    }

    pub fn model_mut(&mut self, p: AiProvider) -> &mut String {
        match p {
            AiProvider::Gemini => &mut self.gemini_model,
            AiProvider::OpenRouter => &mut self.openrouter_model,
            AiProvider::Groq => &mut self.groq_model,
            AiProvider::OpenAi => &mut self.openai_model,
            AiProvider::DeepSeek => &mut self.deepseek_model,
            AiProvider::Ollama => &mut self.ollama_model,
            AiProvider::CustomOpenAi => &mut self.custom_model,
        }
    }

    pub fn is_auto_model_selected(&self, p: AiProvider) -> bool {
        is_auto_model(self.model(p))
    }

    pub fn effective_model(&self, p: AiProvider) -> String {
        let trimmed = self.model(p).trim();
        if is_auto_model(trimmed) {
            "auto".to_string()
        } else {
            trimmed.to_string()
        }
    }

    pub fn model_display_label(&self, p: AiProvider) -> String {
        let trimmed = self.model(p).trim();
        if is_auto_model(trimmed) {
            "Otomatis (Terbaik & Hemat)".to_string()
        } else {
            trimmed.to_string()
        }
    }

    pub fn base_url_mut(&mut self, p: AiProvider) -> Option<&mut String> {
        match p {
            AiProvider::Ollama => Some(&mut self.ollama_base_url),
            AiProvider::CustomOpenAi => Some(&mut self.custom_base_url),
            _ => None,
        }
    }

    pub fn effective_base_url(&self, p: AiProvider) -> String {
        let raw = match p {
            AiProvider::Ollama => self.ollama_base_url.as_str(),
            AiProvider::CustomOpenAi => self.custom_base_url.as_str(),
            _ => p.default_base_url(),
        };
        let cleaned = raw.trim().trim_end_matches('/');
        if cleaned.is_empty() {
            p.default_base_url().to_string()
        } else {
            cleaned.to_string()
        }
    }

    pub fn is_provider_configured(&self, p: AiProvider) -> bool {
        match p {
            AiProvider::Ollama | AiProvider::CustomOpenAi => !self.effective_base_url(p).is_empty(),
            AiProvider::Gemini
            | AiProvider::OpenRouter
            | AiProvider::Groq
            | AiProvider::OpenAi
            | AiProvider::DeepSeek => !self.api_key(p).trim().is_empty(),
        }
    }

    pub fn is_active_ready(&self) -> bool {
        self.is_provider_configured(self.provider)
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
    pub ai: AiSettings,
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
            ai: AiSettings::default(),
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

    #[test]
    fn test_ai_settings_defaults_and_readiness() {
        let legacy_json = r#"{"precise_cut": false, "auto_position_viral": true}"#;
        let mut cfg: AppConfig = serde_json::from_str(legacy_json).expect("legacy config loads");
        assert!(!cfg.precise_cut);
        assert_eq!(cfg.ai.provider, AiProvider::Gemini);
        assert_eq!(cfg.ai.effective_model(AiProvider::Gemini), "auto");
        assert!(cfg.ai.is_auto_model_selected(AiProvider::Gemini));
        assert_eq!(
            cfg.ai.model_display_label(AiProvider::Gemini),
            "Otomatis (Terbaik & Hemat)"
        );
        assert_eq!(cfg.ai.viral_target_secs, 60);
        assert_eq!(cfg.ai.viral_max_clips, 5);
        assert!(cfg.ai.use_heatmap_boost);
        assert!(!cfg.ai.is_active_ready());

        cfg.ai.gemini_api_key = "AIza-test-key".to_string();
        assert!(cfg.ai.is_active_ready());

        cfg.ai.provider = AiProvider::Ollama;
        assert!(cfg.ai.is_active_ready());
        assert_eq!(cfg.ai.effective_model(AiProvider::Ollama), "auto");

        cfg.ai.provider = AiProvider::CustomOpenAi;
        assert!(cfg.ai.is_active_ready());
        cfg.ai.custom_model = "local-model".to_string();
        assert!(!cfg.ai.is_auto_model_selected(AiProvider::CustomOpenAi));
        assert_eq!(
            cfg.ai.model_display_label(AiProvider::CustomOpenAi),
            "local-model"
        );

        // Switching back preserves Gemini key
        cfg.ai.provider = AiProvider::Gemini;
        assert_eq!(cfg.ai.api_key(AiProvider::Gemini), "AIza-test-key");
    }
}
