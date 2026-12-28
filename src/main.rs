#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ai;
mod app;
mod bench;
mod sorter;
mod theme;

use eframe::egui;

fn main() -> eframe::Result<()> {
    if std::env::args().any(|a| a == "--bench") {
        bench::run_bench();
        return Ok(());
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("File Sorter")
            .with_inner_size([680.0, 540.0])
            .with_min_inner_size([540.0, 440.0]),
        ..Default::default()
    };

    eframe::run_native(
        "File Sorter",
        options,
        Box::new(|cc| {
            let mut visuals = egui::Visuals::dark();
            visuals.panel_fill = theme::BG_BASE;
            visuals.window_fill = theme::BG_BASE;
            visuals.extreme_bg_color = theme::BG_SURFACE;
            visuals.override_text_color = Some(theme::TEXT_PRIMARY);
            visuals.hyperlink_color = theme::ACCENT;
            visuals.widgets.noninteractive.bg_fill = theme::BG_SURFACE;
            visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, theme::BORDER);
            visuals.widgets.noninteractive.fg_stroke =
                egui::Stroke::new(1.0_f32, theme::TEXT_SECONDARY);
            visuals.widgets.inactive.bg_fill = theme::BG_ELEVATED;
            visuals.widgets.inactive.weak_bg_fill = theme::BG_ELEVATED;
            visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, theme::BORDER);
            visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, theme::TEXT_PRIMARY);
            visuals.widgets.hovered.bg_fill = theme::BG_HOVER;
            visuals.widgets.hovered.weak_bg_fill = theme::BG_HOVER;
            visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, theme::BORDER_STRONG);
            visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, theme::TEXT_PRIMARY);
            visuals.widgets.active.bg_fill = theme::ACCENT;
            visuals.widgets.active.weak_bg_fill = theme::ACCENT;
            visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0_f32, theme::ACCENT);
            visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, theme::TEXT_PRIMARY);
            visuals.selection.bg_fill = theme::ACCENT_TINT;
            visuals.selection.stroke = egui::Stroke::new(1.0_f32, theme::ACCENT);
            cc.egui_ctx.set_visuals(visuals);
            Ok(Box::new(app::FileSorterApp::default()))
        }),
    )
}
