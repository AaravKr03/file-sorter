#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ai;
mod app;
mod bench;
mod classifier;
mod eval;
mod media_meta;
mod sorter;
mod theme;

use eframe::egui;
use std::sync::Arc;

const LOGO_PNG: &[u8] = include_bytes!("../assets/logo.png");

fn load_window_icon() -> Option<Arc<egui::IconData>> {
    let img = image::load_from_memory(LOGO_PNG).ok()?.into_rgba8();
    let (width, height) = img.dimensions();
    Some(Arc::new(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    }))
}

fn main() -> eframe::Result<()> {
    if std::env::args().any(|a| a == "--bench") {
        bench::run_bench();
        return Ok(());
    }
    if std::env::args().any(|a| a == "--eval") {
        eval::run_eval();
        return Ok(());
    }

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("File Sorter — Sort. Simplify.")
        .with_inner_size([980.0, 690.0])
        .with_min_inner_size([800.0, 560.0]);
    if let Some(icon) = load_window_icon() {
        viewport = viewport.with_icon(icon);
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "File Sorter",
        options,
        Box::new(|cc| {
            let mut visuals = egui::Visuals::light();
            visuals.panel_fill = theme::CANVAS_BG;
            visuals.window_fill = theme::CARD_BG;
            visuals.extreme_bg_color = theme::CARD_BG;
            visuals.override_text_color = Some(theme::TEXT_PRIMARY);
            visuals.hyperlink_color = theme::ACCENT_DEEP;
            visuals.widgets.inactive.bg_fill = theme::CARD_BG;
            visuals.widgets.inactive.weak_bg_fill = theme::CARD_BG;
            visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, theme::BORDER);
            visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, theme::TEXT_PRIMARY);
            visuals.widgets.hovered.bg_fill = theme::CARD_HOVER;
            visuals.widgets.hovered.weak_bg_fill = theme::CARD_HOVER;
            visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, theme::BORDER_STRONG);
            visuals.widgets.active.bg_fill = theme::SIDEBAR_BG;
            visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, theme::SIDEBAR_TEXT);
            visuals.selection.bg_fill = theme::SIDEBAR_ACTIVE_BG;
            visuals.selection.stroke = egui::Stroke::new(1.0_f32, theme::ACCENT_DEEP);
            cc.egui_ctx.set_visuals(visuals);
            Ok(Box::new(app::FileSorterApp::new(cc, LOGO_PNG)))
        }),
    )
}
