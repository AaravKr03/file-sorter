use crate::ai::{self, DownloadProgress, LocalAiEngine, ModelSpec, MODELS};
use crate::sorter::{self, ExecutionReport, SortMode, SortOptions, SortPlan, UndoReport};
use crate::theme;
use eframe::egui::{self, CornerRadius, Margin, RichText, Stroke, Vec2};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;

const MAX_PREVIEW_LINES: usize = 240;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Sort,
    Models,
}

enum WorkerMessage {
    PreviewReady {
        root: PathBuf,
        plan: SortPlan,
    },
    Finished {
        report: ExecutionReport,
        has_undo: bool,
    },
    Failed(String),
    UndoFinished {
        result: Result<UndoReport, String>,
        has_undo: bool,
    },
    DownloadTick(DownloadProgress),
    DownloadDone {
        model_id: &'static str,
        result: Result<(), String>,
    },
    ModelLoaded {
        model_id: &'static str,
        result: Result<(), String>,
    },
}

pub struct FileSorterApp {
    tab: ActiveTab,
    target_path: String,
    drives: Vec<PathBuf>,
    options: SortOptions,
    status: String,
    metric_badge: String,
    lines: Vec<(bool, String)>, // (is_meta_header, line)
    has_undo: bool,
    confirm_warning: Option<String>,
    busy: bool,
    busy_label: String,
    rx: Option<Receiver<WorkerMessage>>,

    // Local AI state
    active_model_id: Option<&'static str>,
    loaded_ai: Arc<Mutex<Option<LocalAiEngine>>>,
    installed: [bool; 1],
    downloading_id: Option<&'static str>,
    download_progress: Option<DownloadProgress>,
    download_cancel: Option<Arc<AtomicBool>>,
}

impl Default for FileSorterApp {
    fn default() -> Self {
        let installed = [ai::is_model_installed(&MODELS[0])];
        Self {
            tab: ActiveTab::Sort,
            target_path: String::new(),
            drives: sorter::list_drives(),
            options: SortOptions::default(),
            status: "Ready".to_string(),
            metric_badge: String::new(),
            lines: Vec::new(),
            has_undo: false,
            confirm_warning: None,
            busy: false,
            busy_label: String::new(),
            rx: None,
            active_model_id: None,
            loaded_ai: Arc::new(Mutex::new(None)),
            installed,
            downloading_id: None,
            download_progress: None,
            download_cancel: None,
        }
    }
}

impl FileSorterApp {
    fn refresh_installed(&mut self) {
        for (i, m) in MODELS.iter().enumerate() {
            self.installed[i] = ai::is_model_installed(m);
        }
    }

    fn set_target(&mut self, path: PathBuf) {
        self.target_path = path.to_string_lossy().to_string();
        self.confirm_warning = None;
        self.lines.clear();
        self.metric_badge.clear();
        self.refresh_undo_state();
        self.status = "Folder selected".to_string();
    }

    fn current_path(&self) -> Option<PathBuf> {
        let trimmed = self.target_path.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(PathBuf::from(trimmed))
        }
    }

    fn refresh_undo_state(&mut self) {
        self.has_undo = self
            .current_path()
            .map(|p| sorter::has_undo_log(&p))
            .unwrap_or(false);
    }

    fn pick_folder(&mut self) {
        if let Some(folder) = rfd::FileDialog::new()
            .set_title("Select folder or drive to sort")
            .pick_folder()
        {
            self.set_target(folder);
        }
    }

    fn start_download(&mut self, spec: &'static ModelSpec) {
        if self.downloading_id.is_some() || self.busy {
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.downloading_id = Some(spec.id);
        self.download_cancel = Some(cancel);
        self.download_progress = Some(DownloadProgress {
            model_id: spec.id,
            downloaded: 0,
            total: spec.approx_bytes,
            speed_mbps: 0.0,
            stage: "Starting",
        });
        self.status = format!("Downloading {}", spec.display_name);

        thread::spawn(move || {
            let res = ai::download_model(spec, cancel_worker, |p| {
                let _ = tx.send(WorkerMessage::DownloadTick(p));
            });
            let _ = tx.send(WorkerMessage::DownloadDone {
                model_id: spec.id,
                result: res,
            });
        });
    }

    fn cancel_download(&mut self) {
        if let Some(cancel) = &self.download_cancel {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    fn activate_model(&mut self, spec: &'static ModelSpec) {
        if self.busy || self.downloading_id.is_some() {
            return;
        }
        let loaded_ai = Arc::clone(&self.loaded_ai);
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = true;
        self.busy_label = format!("Loading {}...", spec.display_name);
        self.status = format!("Loading {}", spec.display_name);

        thread::spawn(move || {
            let result = match LocalAiEngine::load(spec) {
                Ok(engine) => {
                    if let Ok(mut guard) = loaded_ai.lock() {
                        *guard = Some(engine);
                    }
                    Ok(())
                }
                Err(e) => Err(e),
            };
            let _ = tx.send(WorkerMessage::ModelLoaded {
                model_id: spec.id,
                result,
            });
        });
    }

    fn delete_model(&mut self, spec: &'static ModelSpec) {
        if self.active_model_id == Some(spec.id) {
            self.active_model_id = None;
            self.options.ai_enabled = false;
            if let Ok(mut guard) = self.loaded_ai.lock() {
                *guard = None;
            }
        }
        match ai::delete_model(spec) {
            Ok(()) => {
                self.refresh_installed();
                self.status = format!("Removed {}", spec.display_name);
            }
            Err(e) => self.status = e,
        }
    }

    fn run_preview(&mut self) {
        let Some(root) = self.current_path() else {
            self.status = "Select a folder or drive first".to_string();
            return;
        };

        self.confirm_warning = None;
        let options = self.options.clone();
        let loaded_ai = Arc::clone(&self.loaded_ai);
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = true;
        self.busy_label = if options.ai_enabled && self.active_model_id.is_some() {
            "Scanning + AI...".to_string()
        } else {
            "Scanning...".to_string()
        };
        self.status = "Scanning...".to_string();
        self.lines.clear();

        thread::spawn(move || {
            let plan_res = if options.ai_enabled {
                if let Ok(mut guard) = loaded_ai.lock() {
                    sorter::build_plan_with_ai(&root, &options, guard.as_mut())
                } else {
                    sorter::build_plan(&root, &options)
                }
            } else {
                sorter::build_plan(&root, &options)
            };

            match plan_res {
                Ok(plan) => {
                    let _ = tx.send(WorkerMessage::PreviewReady { root, plan });
                }
                Err(err) => {
                    let _ = tx.send(WorkerMessage::Failed(err));
                }
            }
        });
    }

    fn start_sort(&mut self, confirmed: bool) {
        let Some(root) = self.current_path() else {
            self.status = "Select a folder or drive first".to_string();
            return;
        };

        if !confirmed && sorter::is_system_drive_root(&root) {
            self.confirm_warning = Some(
                "Windows OS drive root selected. System and project folders will be skipped."
                    .to_string(),
            );
            return;
        }

        if !confirmed && self.options.include_subfolders {
            let msg = if self.options.skip_project_and_app_folders {
                "Sorting inside subfolders. Project, repo, and game folders will be skipped."
            } else {
                "Subfolders enabled with project skipping OFF. Proceed carefully."
            };
            self.confirm_warning = Some(msg.to_string());
            return;
        }

        self.confirm_warning = None;
        let options = self.options.clone();
        let loaded_ai = Arc::clone(&self.loaded_ai);
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = true;
        self.busy_label = "Sorting...".to_string();
        self.status = "Sorting...".to_string();
        self.lines.clear();

        thread::spawn(move || {
            let plan = match if options.ai_enabled {
                if let Ok(mut guard) = loaded_ai.lock() {
                    sorter::build_plan_with_ai(&root, &options, guard.as_mut())
                } else {
                    sorter::build_plan(&root, &options)
                }
            } else {
                sorter::build_plan(&root, &options)
            } {
                Ok(p) => p,
                Err(err) => {
                    let _ = tx.send(WorkerMessage::Failed(err));
                    return;
                }
            };

            if plan.moves.is_empty() {
                let has_undo = sorter::has_undo_log(&root);
                let _ = tx.send(WorkerMessage::Finished {
                    report: ExecutionReport::default(),
                    has_undo,
                });
                return;
            }

            let report = sorter::execute_plan(
                &root,
                &plan,
                options.remove_empty_folders,
                options.skip_project_and_app_folders,
                |_, _| {},
            );
            let has_undo = sorter::has_undo_log(&root);
            let _ = tx.send(WorkerMessage::Finished { report, has_undo });
        });
    }

    fn start_undo(&mut self) {
        let Some(root) = self.current_path() else {
            return;
        };
        if self.busy || self.downloading_id.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = true;
        self.busy_label = "Restoring...".to_string();
        self.status = "Restoring files...".to_string();
        self.lines.clear();

        thread::spawn(move || {
            let result = sorter::undo_last_sort(&root);
            let has_undo = sorter::has_undo_log(&root);
            let _ = tx.send(WorkerMessage::UndoFinished { result, has_undo });
        });
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        let mut finished = false;
        let mut download_finished = false;
        let mut pending = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                pending.push(msg);
            }
            ctx.request_repaint();
        }

        for msg in pending {
            match msg {
                WorkerMessage::PreviewReady { root, plan } => {
                    finished = true;
                    self.lines = format_plan_lines(&root, &plan);
                    let scan_fps = if plan.metrics.plan_ms > 0.0 {
                        (plan.moves.len() + plan.skipped_already_sorted) as f64
                            / (plan.metrics.plan_ms / 1000.0)
                    } else {
                        0.0
                    };
                    self.metric_badge = format!("{:.1} ms · {:.0}/s", plan.metrics.plan_ms, scan_fps);
                    if plan.moves.is_empty() {
                        self.status = format!(
                            "Already organized ({} skipped)",
                            plan.skipped_project_dirs
                        );
                    } else {
                        let mut s = format!("{} file(s) ready to sort", plan.moves.len());
                        if plan.skipped_project_dirs > 0 {
                            s.push_str(&format!(" · {} protected dir(s)", plan.skipped_project_dirs));
                        }
                        if plan.metrics.ai_classified > 0 || plan.metrics.ai_cache_hits > 0 {
                            s.push_str(&format!(
                                " · AI {} new / {} cached",
                                plan.metrics.ai_classified, plan.metrics.ai_cache_hits
                            ));
                        }
                        self.status = s;
                    }
                }
                WorkerMessage::Finished { report, has_undo } => {
                    finished = true;
                    self.has_undo = has_undo;
                    if report.moved == 0 && report.failed == 0 && report.removed_empty_dirs == 0 {
                        self.status = "Already organized".to_string();
                        self.metric_badge.clear();
                        self.lines.clear();
                        continue;
                    }
                    let total_ms = report.metrics.total_ms();
                    let fps = report.metrics.files_per_sec(report.moved);
                    self.metric_badge = format!("{total_ms:.1} ms · {fps:.0}/s");
                    let mut s = format!("Sorted {} file(s)", report.moved);
                    if report.removed_empty_dirs > 0 {
                        s.push_str(&format!(" · {} empty removed", report.removed_empty_dirs));
                    }
                    if report.failed > 0 {
                        s.push_str(&format!(" · {} failed", report.failed));
                    }
                    self.status = s;

                    let mut out = Vec::new();
                    out.push((
                        true,
                        format!("Summary ({} folders)", report.category_counts.len()),
                    ));
                    for (cat, count) in report.sorted_categories() {
                        out.push((false, format!("{cat:<18} {count} file(s)")));
                    }
                    for err in report.errors.iter().take(50) {
                        out.push((false, format!("Error: {err}")));
                    }
                    self.lines = out;
                }
                WorkerMessage::Failed(err) => {
                    finished = true;
                    self.status = err;
                    self.metric_badge.clear();
                }
                WorkerMessage::UndoFinished { result, has_undo } => {
                    finished = true;
                    self.has_undo = has_undo;
                    match result {
                        Ok(report) => {
                            let fps = if report.elapsed_ms > 0.0 {
                                report.restored as f64 / (report.elapsed_ms / 1000.0)
                            } else {
                                0.0
                            };
                            self.metric_badge = format!("{:.1} ms · {:.0}/s", report.elapsed_ms, fps);
                            self.status = format!("Restored {} file(s)", report.restored);
                            self.lines = report
                                .errors
                                .into_iter()
                                .take(50)
                                .map(|e| (false, format!("Error: {e}")))
                                .collect();
                        }
                        Err(err) => {
                            self.status = err;
                            self.metric_badge.clear();
                        }
                    }
                }
                WorkerMessage::DownloadTick(progress) => {
                    self.download_progress = Some(progress);
                }
                WorkerMessage::DownloadDone { model_id, result } => {
                    download_finished = true;
                    self.refresh_installed();
                    match result {
                        Ok(()) => {
                            self.status = format!("{} ready", model_name(model_id));
                        }
                        Err(e) => {
                            self.status = e;
                        }
                    }
                }
                WorkerMessage::ModelLoaded { model_id, result } => {
                    finished = true;
                    match result {
                        Ok(()) => {
                            self.active_model_id = Some(model_id);
                            self.options.ai_enabled = true;
                            self.status = format!("{} active", model_name(model_id));
                        }
                        Err(e) => {
                            self.status = e;
                        }
                    }
                }
            }
        }

        if finished {
            self.busy = false;
            self.busy_label.clear();
            if self.downloading_id.is_none() {
                self.rx = None;
            }
        }
        if download_finished {
            self.downloading_id = None;
            self.download_progress = None;
            self.download_cancel = None;
            if !self.busy {
                self.rx = None;
            }
        }
    }

    fn render_sort_tab(&mut self, ui: &mut egui::Ui) {
        // Path input bar + Browse button inside clean card
        egui::Frame::NONE
            .fill(theme::BG_SURFACE)
            .stroke(Stroke::new(1.0_f32, theme::BORDER))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                ui.horizontal(|ui| {
                    let edit = egui::TextEdit::singleline(&mut self.target_path)
                        .frame(false)
                        .hint_text(
                            RichText::new("Paste a folder or drive path...").color(theme::TEXT_MUTED),
                        )
                        .font(egui::FontId::monospace(12.5))
                        .text_color(theme::TEXT_PRIMARY)
                        .desired_width(ui.available_width() - 92.0);
                    if ui.add_enabled(!self.busy, edit).changed() {
                        self.confirm_warning = None;
                        self.refresh_undo_state();
                    }

                    let browse = egui::Button::new(
                        RichText::new("Browse")
                            .size(12.0)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .fill(theme::BG_ELEVATED)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                    .corner_radius(CornerRadius::same(6))
                    .min_size(Vec2::new(78.0, 26.0));
                    if ui.add_enabled(!self.busy, browse).clicked() {
                        self.pick_folder();
                    }
                });

                // Subtle hairline inside card
                let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
                ui.painter().rect_filled(rect, CornerRadius::ZERO, theme::BORDER);

                // Quick drive keycap pills
                let drives = self.drives.clone();
                let mut picked = None;
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("DRIVES")
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(2.0);
                    for drive in drives {
                        let label = drive.to_string_lossy().to_string();
                        let short = label.trim_end_matches('\\');
                        let selected = self.target_path.eq_ignore_ascii_case(&label);
                        let btn = egui::Button::new(
                            RichText::new(short)
                                .monospace()
                                .size(11.0)
                                .color(if selected {
                                    theme::TEXT_PRIMARY
                                } else {
                                    theme::TEXT_SECONDARY
                                }),
                        )
                        .fill(if selected {
                            theme::ACCENT_TINT
                        } else {
                            theme::BG_ELEVATED
                        })
                        .stroke(Stroke::new(
                            1.0_f32,
                            if selected {
                                theme::ACCENT
                            } else {
                                theme::BORDER
                            },
                        ))
                        .corner_radius(CornerRadius::same(5))
                        .min_size(Vec2::new(36.0, 22.0));
                        if ui.add_enabled(!self.busy, btn).clicked() {
                            picked = Some(drive);
                        }
                    }
                });
                if let Some(d) = picked {
                    self.set_target(d);
                }
            });

        ui.add_space(4.0);

        // Sort mode segmented strip + example preview
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Structure").size(12.0).color(theme::TEXT_SECONDARY));
            ui.add_space(4.0);
            for mode in SortMode::ALL {
                let selected = self.options.mode == mode;
                let btn = egui::Button::new(
                    RichText::new(mode.label())
                        .size(11.5)
                        .color(if selected {
                            theme::TEXT_PRIMARY
                        } else {
                            theme::TEXT_SECONDARY
                        }),
                )
                .fill(if selected {
                    theme::ACCENT_TINT
                } else {
                    theme::BG_SURFACE
                })
                .stroke(Stroke::new(
                    1.0_f32,
                    if selected {
                        theme::ACCENT
                    } else {
                        theme::BORDER
                    },
                ))
                .corner_radius(CornerRadius::same(6))
                .min_size(Vec2::new(66.0, 25.0));
                if ui.add_enabled(!self.busy, btn).clicked() {
                    self.options.mode = mode;
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("Example:  {}", self.options.mode.example()))
                    .monospace()
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
        });

        // Clean options row
        ui.horizontal_wrapped(|ui| {
            let toggle = |ui: &mut egui::Ui, val: &mut bool, label: &str, enabled: bool| {
                let color = if !enabled {
                    theme::TEXT_MUTED
                } else if *val {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_SECONDARY
                };
                ui.add_enabled(
                    enabled,
                    egui::Checkbox::new(val, RichText::new(label).size(11.5).color(color)),
                );
            };
            toggle(ui, &mut self.options.include_subfolders, "Subfolders", !self.busy);
            toggle(
                ui,
                &mut self.options.skip_project_and_app_folders,
                "Skip projects & games",
                !self.busy,
            );
            toggle(ui, &mut self.options.remove_empty_folders, "Clean empty", !self.busy);
            let ai_ready = self.active_model_id.is_some();
            toggle(ui, &mut self.options.ai_enabled, "AI sort", !self.busy && ai_ready);
            if !ai_ready && ui
                .add(
                    egui::Label::new(
                        RichText::new("Install model ->")
                            .size(11.0)
                            .color(theme::ACCENT),
                    )
                    .sense(egui::Sense::click()),
                )
                .clicked()
            {
                self.tab = ActiveTab::Models;
            }
        });

        // Safety confirmation banner
        if let Some(warning) = self.confirm_warning.clone() {
            egui::Frame::NONE
                .fill(theme::WARN_TINT)
                .stroke(Stroke::new(1.0_f32, theme::WARN))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(warning).size(11.5).color(theme::TEXT_PRIMARY));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Cancel")
                                            .size(11.5)
                                            .color(theme::TEXT_SECONDARY),
                                    )
                                    .fill(theme::BG_ELEVATED)
                                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                                    .corner_radius(CornerRadius::same(6)),
                                )
                                .clicked()
                            {
                                self.confirm_warning = None;
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Confirm Sort")
                                            .size(11.5)
                                            .strong()
                                            .color(theme::BG_BASE),
                                    )
                                    .fill(theme::WARN)
                                    .corner_radius(CornerRadius::same(6)),
                                )
                                .clicked()
                            {
                                self.start_sort(true);
                            }
                        });
                    });
                });
        }

        ui.add_space(2.0);

        // Primary action row
        let can_act = !self.busy && self.downloading_id.is_none() && self.current_path().is_some();
        ui.horizontal(|ui| {
            let sort_btn = egui::Button::new(
                RichText::new("Sort")
                    .size(12.5)
                    .strong()
                    .color(if can_act {
                        theme::TEXT_PRIMARY
                    } else {
                        theme::TEXT_MUTED
                    }),
            )
            .fill(if can_act {
                theme::ACCENT
            } else {
                theme::BG_ELEVATED
            })
            .stroke(Stroke::new(
                1.0_f32,
                if can_act {
                    theme::ACCENT_HOVER
                } else {
                    theme::BORDER
                },
            ))
            .corner_radius(CornerRadius::same(6))
            .min_size(Vec2::new(88.0, 30.0));
            if ui.add_enabled(can_act, sort_btn).clicked() {
                self.start_sort(false);
            }

            let preview_btn = egui::Button::new(
                RichText::new("Preview").size(12.5).color(if can_act {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_MUTED
                }),
            )
            .fill(theme::BG_ELEVATED)
            .stroke(Stroke::new(1.0_f32, theme::BORDER))
            .corner_radius(CornerRadius::same(6))
            .min_size(Vec2::new(88.0, 30.0));
            if ui.add_enabled(can_act, preview_btn).clicked() {
                self.run_preview();
            }

            let can_undo = can_act && self.has_undo;
            let undo_btn = egui::Button::new(
                RichText::new("Undo").size(12.5).color(if can_undo {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_MUTED
                }),
            )
            .fill(if can_undo {
                theme::BG_ELEVATED
            } else {
                theme::BG_SURFACE
            })
            .stroke(Stroke::new(
                1.0_f32,
                if can_undo {
                    theme::BORDER_STRONG
                } else {
                    theme::BORDER
                },
            ))
            .corner_radius(CornerRadius::same(6))
            .min_size(Vec2::new(76.0, 30.0));
            if ui.add_enabled(can_undo, undo_btn).clicked() {
                self.start_undo();
            }

            if self.busy {
                ui.add_space(4.0);
                ui.spinner();
                ui.label(RichText::new(&self.busy_label).size(11.5).color(theme::TEXT_SECONDARY));
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !self.metric_badge.is_empty() {
                    ui.label(
                        RichText::new(&self.metric_badge)
                            .monospace()
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                }
            });
        });

        // Clean elevated output surface
        egui::Frame::NONE
            .fill(theme::BG_SURFACE)
            .stroke(Stroke::new(1.0_f32, theme::BORDER))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(14, 12))
            .show(ui, |ui| {
                let available = ui.available_size();
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .max_height(available.y.max(120.0))
                    .show(ui, |ui| {
                        if self.lines.is_empty() {
                            ui.add_space((available.y * 0.28).max(20.0));
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new("Select a folder or drive")
                                        .size(13.0)
                                        .color(theme::TEXT_SECONDARY),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(
                                        "Preview inspects changes safely. Project repos, games, and apps are skipped automatically.",
                                    )
                                    .size(11.0)
                                    .color(theme::TEXT_MUTED),
                                );
                            });
                        } else {
                            for (is_meta, line) in &self.lines {
                                let color = if *is_meta {
                                    theme::TEXT_SECONDARY
                                } else {
                                    theme::TEXT_PRIMARY
                                };
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(line).monospace().size(11.2).color(color),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Truncate),
                                );
                            }
                        }
                    });
            });
    }

    fn render_models_tab(&mut self, ui: &mut egui::Ui) {
        ui.label(
            RichText::new("On-device AI models")
                .size(14.0)
                .strong()
                .color(theme::TEXT_PRIMARY),
        );
        ui.label(
            RichText::new(
                "Runs locally with pure-Rust Candle inference using SmolLM2 360M (Apache 2.0).",
            )
            .size(11.5)
            .color(theme::TEXT_SECONDARY),
        );
        ui.add_space(6.0);

        let mut dl_action: Option<&'static ModelSpec> = None;
        let mut cancel_action = false;
        let mut load_action: Option<&'static ModelSpec> = None;
        let mut delete_action: Option<&'static ModelSpec> = None;

        for (i, spec) in MODELS.iter().enumerate() {
            let installed = self.installed[i];
            let is_active = self.active_model_id == Some(spec.id);
            let is_downloading = self.downloading_id == Some(spec.id);

            let border_color = if is_active {
                theme::SUCCESS
            } else if is_downloading {
                theme::ACCENT
            } else {
                theme::BORDER
            };

            egui::Frame::NONE
                .fill(theme::BG_SURFACE)
                .stroke(Stroke::new(1.0_f32, border_color))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(16, 14))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(spec.display_name)
                                        .size(13.5)
                                        .strong()
                                        .color(theme::TEXT_PRIMARY),
                                );
                                egui::Frame::NONE
                                    .fill(if is_active {
                                        theme::BG_ELEVATED
                                    } else {
                                        theme::BG_ELEVATED
                                    })
                                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                                    .corner_radius(CornerRadius::same(4))
                                    .inner_margin(Margin::symmetric(6, 1))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(spec.tier_label)
                                                .size(10.0)
                                                .color(if is_active {
                                                    theme::SUCCESS
                                                } else {
                                                    theme::TEXT_SECONDARY
                                                }),
                                        );
                                    });
                            });
                            ui.label(
                                RichText::new(format!(
                                    "{}  ·  Llama GGUF · Q4_K_M · Apache 2.0",
                                    spec.size_label
                                ))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                            );
                        });

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if is_downloading {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Cancel")
                                                .size(11.5)
                                                .color(theme::TEXT_PRIMARY),
                                        )
                                        .fill(theme::BG_ELEVATED)
                                        .stroke(Stroke::new(1.0_f32, theme::WARN))
                                        .corner_radius(CornerRadius::same(6))
                                        .min_size(Vec2::new(68.0, 28.0)),
                                    )
                                    .clicked()
                                {
                                    cancel_action = true;
                                }
                            } else if is_active {
                                if ui
                                    .add_enabled(
                                        !self.busy,
                                        egui::Button::new(
                                            RichText::new("Remove")
                                                .size(11.0)
                                                .color(theme::TEXT_SECONDARY),
                                        )
                                        .fill(theme::BG_ELEVATED)
                                        .stroke(Stroke::new(1.0_f32, theme::BORDER))
                                        .corner_radius(CornerRadius::same(6))
                                        .min_size(Vec2::new(64.0, 28.0)),
                                    )
                                    .clicked()
                                {
                                    delete_action = Some(spec);
                                }
                                ui.label(
                                    RichText::new("● Active")
                                        .size(11.5)
                                        .strong()
                                        .color(theme::SUCCESS),
                                );
                            } else if installed {
                                if ui
                                    .add_enabled(
                                        !self.busy,
                                        egui::Button::new(
                                            RichText::new("Remove")
                                                .size(11.0)
                                                .color(theme::TEXT_SECONDARY),
                                        )
                                        .fill(theme::BG_ELEVATED)
                                        .stroke(Stroke::new(1.0_f32, theme::BORDER))
                                        .corner_radius(CornerRadius::same(6))
                                        .min_size(Vec2::new(64.0, 28.0)),
                                    )
                                    .clicked()
                                {
                                    delete_action = Some(spec);
                                }
                                if ui
                                    .add_enabled(
                                        !self.busy && self.downloading_id.is_none(),
                                        egui::Button::new(
                                            RichText::new("Load")
                                                .size(11.5)
                                                .strong()
                                                .color(theme::TEXT_PRIMARY),
                                        )
                                        .fill(theme::ACCENT)
                                        .corner_radius(CornerRadius::same(6))
                                        .min_size(Vec2::new(68.0, 28.0)),
                                    )
                                    .clicked()
                                {
                                    load_action = Some(spec);
                                }
                            } else if ui
                                .add_enabled(
                                    !self.busy && self.downloading_id.is_none(),
                                    egui::Button::new(
                                        RichText::new("Download")
                                            .size(11.5)
                                            .color(theme::TEXT_PRIMARY),
                                    )
                                    .fill(theme::BG_ELEVATED)
                                    .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                                    .corner_radius(CornerRadius::same(6))
                                    .min_size(Vec2::new(82.0, 28.0)),
                                )
                                .clicked()
                            {
                                dl_action = Some(spec);
                            }
                        });
                    });

                    if is_downloading {
                        if let Some(p) = &self.download_progress {
                            ui.add_space(10.0);
                            let frac = if p.total > 0 {
                                (p.downloaded as f32 / p.total as f32).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let (bar_rect, _) = ui.allocate_exact_size(
                                Vec2::new(ui.available_width(), 6.0),
                                egui::Sense::hover(),
                            );
                            ui.painter().rect_filled(bar_rect, CornerRadius::same(3), theme::BG_ELEVATED);
                            let fill_rect = egui::Rect::from_min_size(
                                bar_rect.min,
                                Vec2::new(bar_rect.width() * frac, bar_rect.height()),
                            );
                            ui.painter().rect_filled(fill_rect, CornerRadius::same(3), theme::ACCENT);
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(format!(
                                    "{}  ·  {:.0}%  ·  {:.1} MB/s  ({:.0} / {:.0} MB)",
                                    p.stage,
                                    frac * 100.0,
                                    p.speed_mbps,
                                    p.downloaded as f32 / (1024.0 * 1024.0),
                                    p.total as f32 / (1024.0 * 1024.0),
                                ))
                                .monospace()
                                .size(10.2)
                                .color(theme::TEXT_SECONDARY),
                            );
                        }
                    }
                });
            ui.add_space(4.0);
        }

        if let Some(s) = dl_action {
            self.start_download(s);
        }
        if cancel_action {
            self.cancel_download();
        }
        if let Some(s) = load_action {
            self.activate_model(s);
        }
        if let Some(s) = delete_action {
            self.delete_model(s);
        }

        ui.add_space(4.0);

        // AI classification scope card
        egui::Frame::NONE
            .fill(theme::BG_SURFACE)
            .stroke(Stroke::new(1.0_f32, theme::BORDER))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(14, 12))
            .show(ui, |ui| {
                let ai_ready = self.active_model_id.is_some();
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Classification mode")
                            .size(12.0)
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let all_btn = egui::Button::new(
                            RichText::new("Classify all")
                                .size(11.0)
                                .color(if self.options.ai_classify_all {
                                    theme::TEXT_PRIMARY
                                } else {
                                    theme::TEXT_SECONDARY
                                }),
                        )
                        .fill(if self.options.ai_classify_all {
                            theme::ACCENT_TINT
                        } else {
                            theme::BG_ELEVATED
                        })
                        .stroke(Stroke::new(
                            1.0_f32,
                            if self.options.ai_classify_all {
                                theme::ACCENT
                            } else {
                                theme::BORDER
                            },
                        ))
                        .corner_radius(CornerRadius::same(5));
                        if ui.add_enabled(ai_ready, all_btn).clicked() {
                            self.options.ai_classify_all = true;
                        }

                        let hybrid_btn = egui::Button::new(
                            RichText::new("Hybrid (fast)")
                                .size(11.0)
                                .color(if !self.options.ai_classify_all {
                                    theme::TEXT_PRIMARY
                                } else {
                                    theme::TEXT_SECONDARY
                                }),
                        )
                        .fill(if !self.options.ai_classify_all {
                            theme::ACCENT_TINT
                        } else {
                            theme::BG_ELEVATED
                        })
                        .stroke(Stroke::new(
                            1.0_f32,
                            if !self.options.ai_classify_all {
                                theme::ACCENT
                            } else {
                                theme::BORDER
                            },
                        ))
                        .corner_radius(CornerRadius::same(5));
                        if ui.add_enabled(ai_ready, hybrid_btn).clicked() {
                            self.options.ai_classify_all = false;
                        }
                    });
                });
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Hybrid uses zero-alloc rules for obvious extensions and invokes AI only on ambiguous documents and generic filenames.",
                    )
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
                );
            });
    }
}

fn model_name(id: &str) -> &'static str {
    ai::find_model(id).map(|m| m.display_name).unwrap_or("Model")
}

fn format_plan_lines(root: &Path, plan: &SortPlan) -> Vec<(bool, String)> {
    let mut lines = Vec::new();
    let mut header = format!(
        "{} move(s) -> {} folder(s)",
        plan.moves.len(),
        plan.category_counts.len()
    );
    if plan.skipped_project_dirs > 0 {
        header.push_str(&format!(
            "  ·  skipped {} project/game dir(s)",
            plan.skipped_project_dirs
        ));
    }
    lines.push((true, header));

    if !plan.skipped_project_names.is_empty() {
        let sample = plan.skipped_project_names.iter().take(6).cloned().collect::<Vec<_>>().join(", ");
        let more = if plan.skipped_project_dirs > 6 { ", ..." } else { "" };
        lines.push((true, format!("Protected: {sample}{more}")));
    }

    for mv in plan.moves.iter().take(MAX_PREVIEW_LINES) {
        let from = mv.source.strip_prefix(root).unwrap_or(&mv.source).display();
        let to = mv
            .destination
            .strip_prefix(root)
            .unwrap_or(&mv.destination)
            .display();
        let tag = if mv.ai_used { "[AI] " } else { "" };
        lines.push((false, format!("{tag}{from}  ->  {to}")));
    }

    if plan.moves.len() > MAX_PREVIEW_LINES {
        lines.push((
            true,
            format!("... {} more file(s)", plan.moves.len() - MAX_PREVIEW_LINES),
        ));
    }
    lines
}

impl eframe::App for FileSorterApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker(ctx);

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(theme::BG_BASE).inner_margin(20.0))
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 10.0);

                // Clean top header with subtle segmented view switcher
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("File Sorter")
                            .size(17.5)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.add_space(6.0);
                    let dot_color = if self.busy || self.downloading_id.is_some() {
                        theme::WARN
                    } else if self.active_model_id.is_some() {
                        theme::SUCCESS
                    } else {
                        theme::TEXT_MUTED
                    };
                    let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), egui::Sense::hover());
                    ui.painter().circle_filled(dot_rect.center(), 3.5, dot_color);
                    ui.label(
                        RichText::new(&self.status)
                            .size(11.5)
                            .color(theme::TEXT_SECONDARY),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let tab_wrap = egui::Frame::NONE
                            .fill(theme::BG_SURFACE)
                            .stroke(Stroke::new(1.0_f32, theme::BORDER))
                            .corner_radius(CornerRadius::same(7))
                            .inner_margin(Margin::same(3));
                        tab_wrap.show(ui, |ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            let models_label = if self.active_model_id.is_some() {
                                "Models ●"
                            } else {
                                "Models"
                            };
                            let m_sel = self.tab == ActiveTab::Models;
                            let m_btn = egui::Button::new(
                                RichText::new(models_label)
                                    .size(11.5)
                                    .color(if m_sel {
                                        theme::TEXT_PRIMARY
                                    } else {
                                        theme::TEXT_SECONDARY
                                    }),
                            )
                            .fill(if m_sel {
                                theme::BG_HOVER
                            } else {
                                egui::Color32::TRANSPARENT
                            })
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(5))
                            .min_size(Vec2::new(66.0, 22.0));
                            if ui.add(m_btn).clicked() {
                                self.tab = ActiveTab::Models;
                            }

                            let s_sel = self.tab == ActiveTab::Sort;
                            let s_btn = egui::Button::new(
                                RichText::new("Sort")
                                    .size(11.5)
                                    .color(if s_sel {
                                        theme::TEXT_PRIMARY
                                    } else {
                                        theme::TEXT_SECONDARY
                                    }),
                            )
                            .fill(if s_sel {
                                theme::BG_HOVER
                            } else {
                                egui::Color32::TRANSPARENT
                            })
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(5))
                            .min_size(Vec2::new(54.0, 22.0));
                            if ui.add(s_btn).clicked() {
                                self.tab = ActiveTab::Sort;
                            }
                        });
                    });
                });

                ui.add_space(2.0);

                match self.tab {
                    ActiveTab::Sort => self.render_sort_tab(ui),
                    ActiveTab::Models => self.render_models_tab(ui),
                }
            });
    }
}
