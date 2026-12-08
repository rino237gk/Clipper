use egui::{Color32, ColorImage, Context, Image, TextureHandle, TextureOptions, Vec2};
use image::imageops::FilterType;

const PNG_LOGO: &[u8] = include_bytes!("../../assets/brand/logo.png");

const PNG_NAV_HOME: &[u8] = include_bytes!("../../assets/icons/nav/nav_home.png");
const PNG_NAV_RESULTS: &[u8] = include_bytes!("../../assets/icons/nav/nav_results.png");
const PNG_NAV_LOGS: &[u8] = include_bytes!("../../assets/icons/nav/nav_logs.png");
const PNG_NAV_HELP: &[u8] = include_bytes!("../../assets/icons/nav/nav_help.png");
const PNG_NAV_SETTINGS: &[u8] = include_bytes!("../../assets/icons/nav/nav_settings.png");

const PNG_IC_PASTE: &[u8] = include_bytes!("../../assets/icons/actions/ic_paste.png");
const PNG_IC_LINK: &[u8] = include_bytes!("../../assets/icons/actions/ic_link.png");
const PNG_IC_SCISSORS: &[u8] = include_bytes!("../../assets/icons/actions/ic_scissors.png");
const PNG_IC_VIDEO: &[u8] = include_bytes!("../../assets/icons/actions/ic_video.png");
const PNG_IC_HD: &[u8] = include_bytes!("../../assets/icons/actions/ic_hd.png");
const PNG_IC_PRECISION: &[u8] = include_bytes!("../../assets/icons/actions/ic_precision.png");
const PNG_IC_FOLDER: &[u8] = include_bytes!("../../assets/icons/actions/ic_folder.png");
const PNG_IC_SPLIT: &[u8] = include_bytes!("../../assets/icons/actions/ic_split.png");
const PNG_IC_CHAPTERS: &[u8] = include_bytes!("../../assets/icons/actions/ic_chapters.png");
const PNG_IC_DOWNLOAD: &[u8] = include_bytes!("../../assets/icons/actions/ic_download.png");
const PNG_IC_PLAY: &[u8] = include_bytes!("../../assets/icons/actions/ic_play.png");
const PNG_IC_TRASH: &[u8] = include_bytes!("../../assets/icons/actions/ic_trash.png");

const PNG_TOOL_YTDLP: &[u8] = include_bytes!("../../assets/icons/tools/tool_ytdlp.png");
const PNG_TOOL_FFMPEG: &[u8] = include_bytes!("../../assets/icons/tools/tool_ffmpeg.png");
const PNG_TOOL_DENO: &[u8] = include_bytes!("../../assets/icons/tools/tool_deno.png");

const PNG_EMPTY_CLIPS: &[u8] = include_bytes!("../../assets/illustrations/empty_clips.png");
const PNG_EMPTY_RESULTS: &[u8] = include_bytes!("../../assets/illustrations/empty_results.png");
const PNG_PREVIEW_BG: &[u8] = include_bytes!("../../assets/illustrations/preview_bg.png");

/// All embedded UI textures loaded once into GPU memory at startup.
pub struct UiAssets {
    pub logo: TextureHandle,
    pub nav_home: TextureHandle,
    pub nav_results: TextureHandle,
    pub nav_logs: TextureHandle,
    pub nav_help: TextureHandle,
    pub nav_settings: TextureHandle,
    pub ic_paste: TextureHandle,
    pub ic_link: TextureHandle,
    pub ic_scissors: TextureHandle,
    pub ic_video: TextureHandle,
    pub ic_hd: TextureHandle,
    pub ic_precision: TextureHandle,
    pub ic_folder: TextureHandle,
    pub ic_split: TextureHandle,
    pub ic_chapters: TextureHandle,
    pub ic_download: TextureHandle,
    pub ic_play: TextureHandle,
    pub ic_trash: TextureHandle,
    pub tool_ytdlp: TextureHandle,
    pub tool_ffmpeg: TextureHandle,
    pub tool_deno: TextureHandle,
    pub empty_clips: TextureHandle,
    pub empty_results: TextureHandle,
    pub preview_bg: TextureHandle,
}

impl UiAssets {
    pub fn load(ctx: &Context) -> Self {
        Self {
            logo: load_png_texture(ctx, "asset_logo", PNG_LOGO, 96),
            nav_home: load_png_texture(ctx, "asset_nav_home", PNG_NAV_HOME, 48),
            nav_results: load_png_texture(ctx, "asset_nav_results", PNG_NAV_RESULTS, 48),
            nav_logs: load_png_texture(ctx, "asset_nav_logs", PNG_NAV_LOGS, 48),
            nav_help: load_png_texture(ctx, "asset_nav_help", PNG_NAV_HELP, 48),
            nav_settings: load_png_texture(ctx, "asset_nav_settings", PNG_NAV_SETTINGS, 48),
            ic_paste: load_png_texture(ctx, "asset_ic_paste", PNG_IC_PASTE, 48),
            ic_link: load_png_texture(ctx, "asset_ic_link", PNG_IC_LINK, 48),
            ic_scissors: load_png_texture(ctx, "asset_ic_scissors", PNG_IC_SCISSORS, 48),
            ic_video: load_png_texture(ctx, "asset_ic_video", PNG_IC_VIDEO, 48),
            ic_hd: load_png_texture(ctx, "asset_ic_hd", PNG_IC_HD, 48),
            ic_precision: load_png_texture(ctx, "asset_ic_precision", PNG_IC_PRECISION, 48),
            ic_folder: load_png_texture(ctx, "asset_ic_folder", PNG_IC_FOLDER, 48),
            ic_split: load_png_texture(ctx, "asset_ic_split", PNG_IC_SPLIT, 48),
            ic_chapters: load_png_texture(ctx, "asset_ic_chapters", PNG_IC_CHAPTERS, 48),
            ic_download: load_png_texture(ctx, "asset_ic_download", PNG_IC_DOWNLOAD, 48),
            ic_play: load_png_texture(ctx, "asset_ic_play", PNG_IC_PLAY, 48),
            ic_trash: load_png_texture(ctx, "asset_ic_trash", PNG_IC_TRASH, 48),
            tool_ytdlp: load_png_texture(ctx, "asset_tool_ytdlp", PNG_TOOL_YTDLP, 80),
            tool_ffmpeg: load_png_texture(ctx, "asset_tool_ffmpeg", PNG_TOOL_FFMPEG, 80),
            tool_deno: load_png_texture(ctx, "asset_tool_deno", PNG_TOOL_DENO, 80),
            empty_clips: load_png_texture(ctx, "asset_empty_clips", PNG_EMPTY_CLIPS, 460),
            empty_results: load_png_texture(ctx, "asset_empty_results", PNG_EMPTY_RESULTS, 460),
            preview_bg: load_png_texture(ctx, "asset_preview_bg", PNG_PREVIEW_BG, 600),
        }
    }
}

fn load_png_texture(ctx: &Context, name: &str, bytes: &[u8], max_dim: u32) -> TextureHandle {
    let img = image::load_from_memory(bytes)
        .unwrap_or_else(|e| panic!("Gagal mendekode aset {name}: {e}"));
    let img = if img.width().max(img.height()) > max_dim {
        img.resize(max_dim, max_dim, FilterType::Lanczos3)
    } else {
        img
    };
    let rgba = img.to_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    let color_img = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
    ctx.load_texture(name, color_img, TextureOptions::LINEAR)
}

/// Builds an `egui::Image` preserving aspect ratio inside `max_px x max_px`, with optional tint.
pub fn icon_image<'a>(tex: &'a TextureHandle, max_px: f32, tint: Option<Color32>) -> Image<'a> {
    let mut img = Image::new(tex).max_size(Vec2::splat(max_px));
    if let Some(c) = tint {
        img = img.tint(c);
    }
    img
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_embedded_png_assets_decode() {
        let all: [(&str, &[u8]); 24] = [
            ("logo", PNG_LOGO),
            ("nav_home", PNG_NAV_HOME),
            ("nav_results", PNG_NAV_RESULTS),
            ("nav_logs", PNG_NAV_LOGS),
            ("nav_help", PNG_NAV_HELP),
            ("nav_settings", PNG_NAV_SETTINGS),
            ("ic_paste", PNG_IC_PASTE),
            ("ic_link", PNG_IC_LINK),
            ("ic_scissors", PNG_IC_SCISSORS),
            ("ic_video", PNG_IC_VIDEO),
            ("ic_hd", PNG_IC_HD),
            ("ic_precision", PNG_IC_PRECISION),
            ("ic_folder", PNG_IC_FOLDER),
            ("ic_split", PNG_IC_SPLIT),
            ("ic_chapters", PNG_IC_CHAPTERS),
            ("ic_download", PNG_IC_DOWNLOAD),
            ("ic_play", PNG_IC_PLAY),
            ("ic_trash", PNG_IC_TRASH),
            ("tool_ytdlp", PNG_TOOL_YTDLP),
            ("tool_ffmpeg", PNG_TOOL_FFMPEG),
            ("tool_deno", PNG_TOOL_DENO),
            ("empty_clips", PNG_EMPTY_CLIPS),
            ("empty_results", PNG_EMPTY_RESULTS),
            ("preview_bg", PNG_PREVIEW_BG),
        ];

        for (name, bytes) in all {
            let img = image::load_from_memory(bytes)
                .unwrap_or_else(|e| panic!("Asset {name} failed to decode: {e}"));
            assert!(img.width() > 0 && img.height() > 0, "Asset {name} has zero dimensions");
        }
    }
}
