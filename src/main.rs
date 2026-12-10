#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ai_viral;
mod captions;
mod config;
mod editor;
mod fast_dl;
mod gaming;
mod local_ai;
mod local_video;
mod podcast;
mod preview_player;
mod projects;
mod storage;
mod time_utils;
mod tools;
mod ui;
mod updater;
mod ytdlp;

use image::imageops::FilterType;
use std::sync::Arc;
use ui::app::ClipperApp;

fn main() -> eframe::Result<()> {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(cores.clamp(4, 8))
        .max_blocking_threads((cores * 2).clamp(8, 24))
        .enable_all()
        .build()
        .expect("Gagal membuat runtime Tokio");

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Clipper — YouTube Part Downloader")
            .with_inner_size([1270.0, 720.0])
            .with_min_inner_size([1024.0, 640.0])
            .with_drag_and_drop(true)
            .with_icon(Arc::new(build_app_icon())),
        ..Default::default()
    };

    eframe::run_native(
        "Clipper",
        native_options,
        Box::new(move |cc| Ok(Box::new(ClipperApp::new(cc, rt)))),
    )
}

/// Decodes the embedded brand `icon.png` resized to 64x64 for the Windows titlebar & taskbar icon.
fn build_app_icon() -> egui::IconData {
    let bytes = include_bytes!("../assets/brand/icon.png");
    let img = image::load_from_memory(bytes)
        .expect("Gagal mendekode assets/brand/icon.png")
        .resize_exact(64, 64, FilterType::Lanczos3);
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    egui::IconData {
        rgba: rgba.into_raw(),
        width,
        height,
    }
}
