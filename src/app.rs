use crate::ai::{self, DownloadProgress, LocalAiEngine, ModelSpec, MODELS};
use crate::sorter::{
    self, DuplicateScanResult, ExecutionReport, FolderSnapshot, LargeFilesResult, SortMode,
    SortOptions, SortPlan, UndoReport,
};
use crate::theme;
use eframe::egui::{self, Align2, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Stroke, Vec2};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const MAX_PREVIEW_LINES: usize = 200;

#[derive(Debug, Clone, PartialEq, Eq)]
enum NavView {
    AllFiles,
    Unsorted,
    Category(&'static str),
    Duplicates,
    LargeFiles,
    AiModel,
}

const SIDEBAR_ITEMS: &[(NavView, &str)] = &[
    (NavView::AllFiles, "All Files"),
    (NavView::Unsorted, "Unsorted"),
    (NavView::Category("Images"), "Images"),
    (NavView::Category("Documents"), "Documents"),
    (NavView::Category("Spreadsheets"), "Spreadsheets"),
    (NavView::Category("Presentations"), "Presentations"),
    (NavView::Category("Archives"), "Archives"),
    (NavView::Category("Videos"), "Videos"),
    (NavView::Duplicates, "Duplicates"),
    (NavView::LargeFiles, "Large Files"),
    (NavView::AiModel, "AI Model"),
];

const DASHBOARD_CATEGORIES: &[&str] = &[
    "Images",
    "Documents",
    "Spreadsheets",
    "Presentations",
    "Archives",
    "Others",
];

enum WorkerMessage {
    SnapshotReady(FolderSnapshot),
    PreviewReady {
        root: PathBuf,
        plan: SortPlan,
    },
    Finished {
        report: ExecutionReport,
        has_undo: bool,
    },
    UndoFinished {
        result: Result<UndoReport, String>,
        has_undo: bool,
    },
    DuplicatesReady(DuplicateScanResult),
    LargeFilesReady(LargeFilesResult),
    Failed(String),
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
    logo_tex: Option<egui::TextureHandle>,
    nav: NavView,
    target_path: String,
    search_query: String,
    new_folder_name: String,
    show_new_folder: bool,
    drives: Vec<PathBuf>,
    options: SortOptions,
    status: String,
    total_organized: usize,
    snapshot: Option<FolderSnapshot>,
    preview_plan: Option<SortPlan>,
    preview_root: Option<PathBuf>,
    duplicates_result: Option<DuplicateScanResult>,
    large_files_result: Option<LargeFilesResult>,
    large_min_bytes: u64,
    pending_delete: Option<PathBuf>,
    has_undo: bool,
    confirm_warning: Option<(String, Option<SortMode>)>,
    busy: bool,
    busy_label: String,
    rx: Option<Receiver<WorkerMessage>>,

    // Local AI (SmolLM2 360M)
    active_model_id: Option<&'static str>,
    loaded_ai: Arc<Mutex<Option<LocalAiEngine>>>,
    installed: bool,
    downloading_id: Option<&'static str>,
    download_progress: Option<DownloadProgress>,
    download_cancel: Option<Arc<AtomicBool>>,
}

impl FileSorterApp {
    pub fn new(cc: &eframe::CreationContext<'_>, logo_png: &[u8]) -> Self {
        let logo_tex = image::load_from_memory(logo_png).ok().map(|img| {
            let rgba = img.into_rgba8();
            let size = [rgba.width() as usize, rgba.height() as usize];
            let color_image = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
            cc.egui_ctx
                .load_texture("app_logo", color_image, egui::TextureOptions::LINEAR)
        });

        Self {
            logo_tex,
            nav: NavView::AllFiles,
            target_path: String::new(),
            search_query: String::new(),
            new_folder_name: String::new(),
            show_new_folder: false,
            drives: sorter::list_drives(),
            options: SortOptions::default(),
            status: "Choose a folder or drive to organize.".to_string(),
            total_organized: 0,
            snapshot: None,
            preview_plan: None,
            preview_root: None,
            duplicates_result: None,
            large_files_result: None,
            large_min_bytes: 0,
            pending_delete: None,
            has_undo: false,
            confirm_warning: None,
            busy: false,
            busy_label: String::new(),
            rx: None,
            active_model_id: None,
            loaded_ai: Arc::new(Mutex::new(None)),
            installed: ai::is_model_installed(&MODELS[0]),
            downloading_id: None,
            download_progress: None,
            download_cancel: None,
        }
    }

    fn current_path(&self) -> Option<PathBuf> {
        let trimmed = self.target_path.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(PathBuf::from(trimmed))
        }
    }

    fn set_target(&mut self, path: PathBuf) {
        self.target_path = path.to_string_lossy().to_string();
        self.confirm_warning = None;
        self.preview_plan = None;
        self.duplicates_result = None;
        self.large_files_result = None;
        self.pending_delete = None;
        self.has_undo = sorter::has_undo_log(&path);
        self.refresh_snapshot();
    }

    fn pick_folder(&mut self) {
        if let Some(folder) = rfd::FileDialog::new()
            .set_title("Select folder or drive to sort")
            .pick_folder()
        {
            self.set_target(folder);
        }
    }

    fn refresh_snapshot(&mut self) {
        let Some(root) = self.current_path() else {
            return;
        };
        if self.busy {
            return;
        }
        let options = self.options.clone();
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = true;
        self.busy_label = "Scanning...".to_string();
        self.has_undo = sorter::has_undo_log(&root);

        thread::spawn(move || match sorter::scan_snapshot(&root, &options) {
            Ok(snap) => {
                let _ = tx.send(WorkerMessage::SnapshotReady(snap));
            }
            Err(err) => {
                let _ = tx.send(WorkerMessage::Failed(err));
            }
        });
    }

    fn run_preview(&mut self, override_mode: Option<SortMode>) {
        let Some(root) = self.current_path() else {
            self.status = "Select a folder or drive first.".to_string();
            return;
        };
        if self.busy {
            return;
        }
        if let Some(m) = override_mode {
            self.options.mode = m;
        }
        self.nav = NavView::Unsorted;
        self.confirm_warning = None;
        let options = self.options.clone();
        let loaded_ai = Arc::clone(&self.loaded_ai);
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = true;
        self.busy_label = if options.ai_category_only && self.active_model_id.is_some() {
            "AI Category Sort analyzing files...".to_string()
        } else if options.ai_auto_sort && self.active_model_id.is_some() {
            "AI Auto Sort analyzing files...".to_string()
        } else if options.group_media_by_device && options.mode != SortMode::YearMonth {
            "Building preview (+ device EXIF)...".to_string()
        } else if options.ai_enabled && self.active_model_id.is_some() {
            "Scanning with AI...".to_string()
        } else {
            "Building preview...".to_string()
        };

        thread::spawn(move || {
            let plan_res = if options.ai_enabled || options.ai_auto_sort || options.ai_category_only
            {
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

    fn run_ai_category_only_preview(&mut self) {
        if self.active_model_id.is_none() {
            self.nav = NavView::AiModel;
            self.status = if self.installed {
                "Click Load Model to enable AI Category Sort.".to_string()
            } else {
                "Download and load SmolLM2 360M first to use AI Category Sort.".to_string()
            };
            return;
        }
        self.options.ai_category_only = true;
        self.options.ai_auto_sort = false;
        self.run_preview(None);
    }

    fn run_ai_auto_sort_preview(&mut self) {
        if self.active_model_id.is_none() {
            self.nav = NavView::AiModel;
            self.status = if self.installed {
                "Click Load Model to enable AI Auto Sort.".to_string()
            } else {
                "Download and load SmolLM2 360M first to use AI Auto Sort.".to_string()
            };
            return;
        }
        self.options.ai_category_only = false;
        self.options.ai_auto_sort = true;
        self.run_preview(None);
    }

    fn apply_preview_plan(&mut self) {
        let (Some(root), Some(plan)) = (self.preview_root.clone(), self.preview_plan.clone()) else {
            return;
        };
        if self.busy || plan.moves.is_empty() {
            return;
        }
        let remove_empty = self.options.remove_empty_folders;
        let skip_projects = self.options.skip_project_and_app_folders;
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = true;
        self.busy_label = "Applying planned moves...".to_string();

        thread::spawn(move || {
            let report = sorter::execute_plan(&root, &plan, remove_empty, skip_projects, |_, _| {});
            let has_undo = sorter::has_undo_log(&root);
            let _ = tx.send(WorkerMessage::Finished { report, has_undo });
        });
    }

    fn start_sort(&mut self, confirmed: bool, override_mode: Option<SortMode>) {
        let Some(root) = self.current_path() else {
            self.status = "Select a folder or drive first.".to_string();
            return;
        };
        if self.busy {
            return;
        }
        let effective_mode = override_mode.unwrap_or(self.options.mode);

        if !confirmed && sorter::is_system_drive_root(&root) {
            self.confirm_warning = Some((
                "Windows drive root selected. System, project, and game folders will be skipped. Continue?"
                    .to_string(),
                override_mode,
            ));
            return;
        }

        if !confirmed && self.options.include_subfolders {
            let msg = if self.options.skip_project_and_app_folders {
                "Subfolders ON (project, repo, game & app folders skipped). Continue?"
            } else {
                "Warning: Subfolders ON with project skipping OFF! Continue?"
            };
            self.confirm_warning = Some((msg.to_string(), override_mode));
            return;
        }

        self.options.mode = effective_mode;
        self.confirm_warning = None;
        let options = self.options.clone();
        let loaded_ai = Arc::clone(&self.loaded_ai);
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = true;
        self.busy_label = "Organizing files...".to_string();

        thread::spawn(move || {
            let plan = match if options.ai_enabled || options.ai_auto_sort || options.ai_category_only
            {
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
        self.busy_label = "Restoring files...".to_string();

        thread::spawn(move || {
            let result = sorter::undo_last_sort(&root);
            let has_undo = sorter::has_undo_log(&root);
            let _ = tx.send(WorkerMessage::UndoFinished { result, has_undo });
        });
    }

    fn start_find_duplicates(&mut self) {
        let Some(root) = self.current_path() else {
            self.status = "Select a folder or drive first.".to_string();
            return;
        };
        if self.busy {
            return;
        }
        self.nav = NavView::Duplicates;
        let options = self.options.clone();
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = true;
        self.busy_label = "Scanning duplicates...".to_string();

        thread::spawn(move || match sorter::find_duplicates_detailed(&root, &options, 1) {
            Ok(res) => {
                let _ = tx.send(WorkerMessage::DuplicatesReady(res));
            }
            Err(e) => {
                let _ = tx.send(WorkerMessage::Failed(e));
            }
        });
    }

    fn start_find_large_files(&mut self) {
        let Some(root) = self.current_path() else {
            self.status = "Select a folder or drive first.".to_string();
            return;
        };
        if self.busy {
            return;
        }
        self.nav = NavView::LargeFiles;
        let options = self.options.clone();
        let min_bytes = self.large_min_bytes;
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = true;
        self.busy_label = "Ranking large files...".to_string();

        thread::spawn(
            move || match sorter::find_large_files_detailed(&root, &options, min_bytes, 100) {
                Ok(res) => {
                    let _ = tx.send(WorkerMessage::LargeFilesReady(res));
                }
                Err(e) => {
                    let _ = tx.send(WorkerMessage::Failed(e));
                }
            },
        );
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
                self.installed = ai::is_model_installed(&MODELS[0]);
                self.status = format!("Removed {}.", spec.display_name);
            }
            Err(e) => self.status = e,
        }
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        let mut finished = false;
        let mut download_finished = false;
        let mut need_refresh = false;
        let mut pending = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                pending.push(msg);
            }
            if pending.is_empty() {
                // Calm 20 Hz poll avoids burning CPU/GPU while background workers run at full speed.
                ctx.request_repaint_after(Duration::from_millis(45));
            } else {
                ctx.request_repaint();
            }
        }

        for msg in pending {
            match msg {
                WorkerMessage::SnapshotReady(snap) => {
                    finished = true;
                    self.status = format!(
                        "{} file(s) scanned in {:.1} ms ({} skipped project/app dir(s))",
                        snap.total_files, snap.scan_ms, snap.skipped_project_dirs
                    );
                    self.snapshot = Some(snap);
                }
                WorkerMessage::PreviewReady { root, plan } => {
                    finished = true;
                    self.status = format!(
                        "Preview: {} file(s) -> {} folder(s) ({:.1} ms)",
                        plan.moves.len(),
                        plan.category_counts.len(),
                        plan.metrics.plan_ms
                    );
                    self.preview_root = Some(root);
                    self.preview_plan = Some(plan);
                }
                WorkerMessage::Finished { report, has_undo } => {
                    finished = true;
                    self.has_undo = has_undo;
                    self.total_organized += report.moved;
                    self.preview_plan = None;
                    if report.moved == 0 && report.failed == 0 {
                        self.status = "Folder is already organized.".to_string();
                    } else {
                        self.status = format!(
                            "Sorted {} file(s) in {:.1} ms ({:.0} files/s).",
                            report.moved,
                            report.metrics.total_ms(),
                            report.metrics.files_per_sec(report.moved)
                        );
                        need_refresh = true;
                    }
                }
                WorkerMessage::UndoFinished { result, has_undo } => {
                    finished = true;
                    self.has_undo = has_undo;
                    self.preview_plan = None;
                    match result {
                        Ok(report) => {
                            self.total_organized = self.total_organized.saturating_sub(report.restored);
                            self.status = format!(
                                "Restored {} file(s) in {:.1} ms.",
                                report.restored, report.elapsed_ms
                            );
                            need_refresh = true;
                        }
                        Err(e) => self.status = e,
                    }
                }
                WorkerMessage::DuplicatesReady(res) => {
                    finished = true;
                    self.status = format!(
                        "{} duplicate group(s) · {} reclaimable ({:.1} ms)",
                        res.groups.len(),
                        sorter::format_bytes(res.total_reclaimable_bytes),
                        res.scan_ms
                    );
                    self.duplicates_result = Some(res);
                }
                WorkerMessage::LargeFilesReady(res) => {
                    finished = true;
                    self.status = format!(
                        "Top {} large file(s) · {} total ({:.1} ms)",
                        res.files.len(),
                        sorter::format_bytes(res.total_bytes),
                        res.scan_ms
                    );
                    self.large_files_result = Some(res);
                }
                WorkerMessage::Failed(err) => {
                    finished = true;
                    self.status = err;
                }
                WorkerMessage::DownloadTick(p) => {
                    self.download_progress = Some(p);
                }
                WorkerMessage::DownloadDone { model_id, result } => {
                    download_finished = true;
                    self.installed = ai::is_model_installed(&MODELS[0]);
                    match result {
                        Ok(()) => self.status = format!("{} downloaded and ready.", model_name(model_id)),
                        Err(e) => self.status = e,
                    }
                }
                WorkerMessage::ModelLoaded { model_id, result } => {
                    finished = true;
                    match result {
                        Ok(()) => {
                            self.active_model_id = Some(model_id);
                            self.options.ai_enabled = true;
                            self.status = format!("{} active (local CPU).", model_name(model_id));
                        }
                        Err(e) => self.status = e,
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
        if need_refresh && !self.busy {
            self.refresh_snapshot();
        }
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::ZERO, theme::SIDEBAR_BG);

        let inner = rect.shrink2(Vec2::new(14.0, 22.0));
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(inner), |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);

            for (view, label) in SIDEBAR_ITEMS {
                let active = &self.nav == view;
                let (item_rect, resp) =
                    ui.allocate_exact_size(Vec2::new(ui.available_width(), 34.0), egui::Sense::click());
                if active {
                    ui.painter()
                        .rect_filled(item_rect, CornerRadius::same(10), theme::SIDEBAR_ACTIVE_BG);
                } else if resp.hovered() {
                    ui.painter()
                        .rect_filled(item_rect, CornerRadius::same(10), theme::SIDEBAR_HOVER);
                }

                let fg = if active {
                    theme::SIDEBAR_ACTIVE_FG
                } else {
                    theme::SIDEBAR_TEXT
                };
                let dot = if matches!(view, NavView::AiModel) && self.active_model_id.is_some() {
                    "  ●"
                } else {
                    ""
                };
                ui.painter().text(
                    Pos2::new(item_rect.left() + 14.0, item_rect.center().y),
                    Align2::LEFT_CENTER,
                    format!("{label}{dot}"),
                    FontId::proportional(13.0),
                    fg,
                );
                if resp.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                if resp.clicked() {
                    match view {
                        NavView::Duplicates => self.start_find_duplicates(),
                        NavView::LargeFiles => self.start_find_large_files(),
                        _ => self.nav = view.clone(),
                    }
                }
            }

            // Push Sorted stat card to the bottom of the terracotta rail
            let remaining = ui.available_height();
            if remaining > 112.0 {
                ui.add_space(remaining - 108.0);
            }

            let stat_rect = Rect::from_min_size(
                ui.cursor().min,
                Vec2::new(ui.available_width(), 100.0),
            );
            ui.painter()
                .rect_filled(stat_rect, CornerRadius::same(14), theme::SIDEBAR_CARD);
            ui.painter().circle_stroke(
                Pos2::new(stat_rect.left() + 24.0, stat_rect.top() + 24.0),
                9.5,
                Stroke::new(1.5_f32, theme::SIDEBAR_TEXT),
            );
            ui.painter().text(
                Pos2::new(stat_rect.left() + 24.0, stat_rect.top() + 24.0),
                Align2::CENTER_CENTER,
                "✓",
                FontId::proportional(10.0),
                theme::SIDEBAR_TEXT,
            );
            ui.painter().text(
                Pos2::new(stat_rect.left() + 40.0, stat_rect.top() + 24.0),
                Align2::LEFT_CENTER,
                "Sorted",
                FontId::proportional(11.5),
                theme::SIDEBAR_TEXT,
            );
            ui.painter().text(
                Pos2::new(stat_rect.left() + 16.0, stat_rect.top() + 58.0),
                Align2::LEFT_CENTER,
                format!("{}", self.total_organized),
                FontId::proportional(29.0),
                theme::SIDEBAR_TEXT,
            );
            ui.painter().text(
                Pos2::new(stat_rect.left() + 16.0, stat_rect.top() + 82.0),
                Align2::LEFT_CENTER,
                "files organized",
                FontId::proportional(10.5),
                theme::SIDEBAR_TEXT_MUTED,
            );
        });
    }

    fn render_main(&mut self, ui: &mut egui::Ui, rect: Rect) {
        ui.painter().rect_filled(rect, CornerRadius::ZERO, theme::CANVAS_BG);
        let inner = rect.shrink2(Vec2::new(28.0, 22.0));

        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(inner), |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(10.0, 12.0);

                    // === HERO HEADER (matching "Sort. Simplify." + logo) ===
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;
                            ui.label(
                                RichText::new("Sort.")
                                    .size(34.0)
                                    .strong()
                                    .color(theme::HERO_TITLE),
                            );
                            ui.label(
                                RichText::new("Simplify.")
                                    .size(34.0)
                                    .strong()
                                    .color(theme::HERO_TITLE),
                            );
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new("Organize your files. Clear your mind.")
                                    .size(12.5)
                                    .color(theme::TEXT_SECONDARY),
                            );
                        });

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                            if let Some(tex) = &self.logo_tex {
                                let img_rect =
                                    ui.allocate_exact_size(Vec2::splat(72.0), egui::Sense::hover()).0;
                                ui.painter().rect_filled(
                                    img_rect,
                                    CornerRadius::same(18),
                                    theme::CARD_BG,
                                );
                                ui.painter().rect_stroke(
                                    img_rect,
                                    CornerRadius::same(18),
                                    Stroke::new(1.0_f32, theme::BORDER),
                                    egui::StrokeKind::Inside,
                                );
                                ui.painter().image(
                                    tex.id(),
                                    img_rect.shrink(4.0),
                                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                    egui::Color32::WHITE,
                                );
                            }
                        });
                    });

                    // === FOLDER / SEARCH PILL BAR + DRIVES ===
                    egui::Frame::NONE
                        .fill(theme::CARD_BG)
                        .stroke(Stroke::new(1.0_f32, theme::BORDER))
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let edit = egui::TextEdit::singleline(&mut self.target_path)
                                    .frame(false)
                                    .hint_text(
                                        RichText::new("Select or paste a folder or drive...")
                                            .color(theme::TEXT_MUTED),
                                    )
                                    .desired_width(ui.available_width() - 250.0);
                                if ui.add_enabled(!self.busy, edit).lost_focus()
                                    && ui.input(|i| i.key_pressed(egui::Key::Enter))
                                {
                                    self.refresh_snapshot();
                                }

                                let browse = egui::Button::new(
                                    RichText::new("Browse")
                                        .size(11.5)
                                        .strong()
                                        .color(theme::SIDEBAR_TEXT),
                                )
                                .fill(theme::SIDEBAR_BG)
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(68.0, 26.0));
                                if ui.add_enabled(!self.busy, browse).clicked() {
                                    self.pick_folder();
                                }

                                for d in self.drives.clone().into_iter().take(4) {
                                    let label = d.to_string_lossy().to_string();
                                    let short = label.trim_end_matches('\\').to_string();
                                    let active = self.target_path.eq_ignore_ascii_case(&label);
                                    let btn = egui::Button::new(
                                        RichText::new(&short).size(11.0).color(if active {
                                            theme::SIDEBAR_ACTIVE_FG
                                        } else {
                                            theme::TEXT_SECONDARY
                                        }),
                                    )
                                    .fill(if active {
                                        theme::SIDEBAR_ACTIVE_BG
                                    } else {
                                        theme::CANVAS_BG
                                    })
                                    .stroke(Stroke::new(1.0_f32, theme::BORDER))
                                    .corner_radius(CornerRadius::same(6))
                                    .min_size(Vec2::new(32.0, 24.0));
                                    if ui.add_enabled(!self.busy, btn).clicked() {
                                        self.set_target(d);
                                    }
                                }
                            });
                        });

                    // Search filter + compact sort controls strip
                    ui.horizontal_wrapped(|ui| {
                        egui::Frame::NONE
                            .fill(theme::CARD_BG)
                            .stroke(Stroke::new(1.0_f32, theme::BORDER))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(8, 3))
                            .show(ui, |ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.search_query)
                                        .frame(false)
                                        .hint_text("Filter files...")
                                        .desired_width(120.0),
                                );
                            });

                        egui::ComboBox::from_id_salt("sort_mode_combo")
                            .selected_text(self.options.mode.label())
                            .width(148.0)
                            .show_ui(ui, |ui| {
                                for mode in SortMode::ALL {
                                    ui.selectable_value(&mut self.options.mode, mode, mode.label());
                                }
                            });

                        ui.checkbox(&mut self.options.group_media_by_device, "By device");
                        ui.checkbox(&mut self.options.include_subfolders, "Subfolders");
                        ui.checkbox(&mut self.options.skip_project_and_app_folders, "Skip projects");
                        ui.checkbox(&mut self.options.remove_empty_folders, "Clean empty");

                        if ui
                            .add_enabled(
                                !self.busy && self.current_path().is_some(),
                                egui::Button::new("Preview"),
                            )
                            .clicked()
                        {
                            self.run_preview(None);
                        }
                        let ai_cat_btn = egui::Button::new(
                            RichText::new("AI Category")
                                .size(11.0)
                                .strong()
                                .color(if self.active_model_id.is_some() {
                                    theme::SIDEBAR_TEXT
                                } else {
                                    theme::SIDEBAR_ACTIVE_FG
                                }),
                        )
                        .fill(if self.active_model_id.is_some() {
                            theme::SIDEBAR_BG
                        } else {
                            theme::SIDEBAR_ACTIVE_BG
                        })
                        .stroke(Stroke::new(1.0_f32, theme::ACCENT))
                        .corner_radius(CornerRadius::same(6));
                        if ui
                            .add_enabled(!self.busy && self.current_path().is_some(), ai_cat_btn)
                            .clicked()
                        {
                            self.run_ai_category_only_preview();
                        }
                        let ai_btn = egui::Button::new(
                            RichText::new("AI Auto Sort")
                                .size(11.0)
                                .color(theme::SIDEBAR_ACTIVE_FG),
                        )
                        .fill(theme::SIDEBAR_ACTIVE_BG)
                        .stroke(Stroke::new(1.0_f32, theme::ACCENT))
                        .corner_radius(CornerRadius::same(6));
                        if ui
                            .add_enabled(!self.busy && self.current_path().is_some(), ai_btn)
                            .clicked()
                        {
                            self.run_ai_auto_sort_preview();
                        }
                        if ui
                            .add_enabled(
                                !self.busy && self.current_path().is_some(),
                                egui::Button::new("+ Folder"),
                            )
                            .clicked()
                        {
                            self.show_new_folder = !self.show_new_folder;
                        }
                        if ui
                            .add_enabled(
                                !self.busy && self.has_undo && self.current_path().is_some(),
                                egui::Button::new("Undo"),
                            )
                            .clicked()
                        {
                            self.start_undo();
                        }
                    });

                    // Optional inline New Folder input
                    if self.show_new_folder {
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.new_folder_name)
                                    .hint_text("New folder name...")
                                    .desired_width(200.0),
                            );
                            if ui.button("Create").clicked() {
                                if let Some(root) = self.current_path() {
                                    match sorter::create_subfolder(&root, &self.new_folder_name) {
                                        Ok(p) => {
                                            self.status = format!("Created folder: {}", p.display());
                                            self.new_folder_name.clear();
                                            self.show_new_folder = false;
                                            self.refresh_snapshot();
                                        }
                                        Err(e) => self.status = e,
                                    }
                                }
                            }
                        });
                    }

                    // Safety confirmation banner
                    if let Some((warning, mode_opt)) = self.confirm_warning.clone() {
                        egui::Frame::NONE
                            .fill(theme::WARN_BG)
                            .stroke(Stroke::new(1.0_f32, theme::WARN_BORDER))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(12, 8))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(warning)
                                            .size(11.5)
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Yes, Sort")
                                                    .color(theme::SIDEBAR_TEXT),
                                            )
                                            .fill(theme::SIDEBAR_BG),
                                        )
                                        .clicked()
                                    {
                                        self.start_sort(true, mode_opt);
                                    }
                                    if ui.button("Cancel").clicked() {
                                        self.confirm_warning = None;
                                    }
                                });
                            });
                    }

                    // Status strip
                    ui.horizontal(|ui| {
                        if self.busy {
                            ui.spinner();
                            ui.label(
                                RichText::new(&self.busy_label)
                                    .size(11.5)
                                    .color(theme::ACCENT_DEEP),
                            );
                        } else {
                            ui.label(
                                RichText::new(&self.status)
                                    .size(11.5)
                                    .color(theme::TEXT_SECONDARY),
                            );
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new(
                                    self.options
                                        .mode
                                        .example_with_device(self.options.group_media_by_device),
                                )
                                .monospace()
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                            );
                        });
                    });

                    // === QUICK ACTIONS (4 rounded cards) ===
                    ui.label(
                        RichText::new("Quick Actions")
                            .size(13.5)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    );
                    let actions: [(&str, &str, u8); 4] = [
                        ("Auto Sort", "Organize your files", 0),
                        ("Preview", "Inspect moves safely", 1),
                        ("Find Duplicates", "Detect identical files", 2),
                        ("Large Files", "Inspect biggest files", 3),
                    ];
                    let card_gap = 10.0;
                    let qw = (ui.available_width() - card_gap * 3.0) / 4.0;
                    let mut clicked_action = None;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = card_gap;
                        for (title, sub, kind) in actions {
                            let (r, resp) = ui.allocate_exact_size(
                                Vec2::new(qw.max(120.0), 102.0),
                                egui::Sense::click(),
                            );
                            let bg = if resp.hovered() {
                                theme::CARD_HOVER
                            } else {
                                theme::CARD_BG
                            };
                            ui.painter().rect_filled(r, CornerRadius::same(12), bg);
                            ui.painter().rect_stroke(
                                r,
                                CornerRadius::same(12),
                                Stroke::new(1.0_f32, theme::BORDER),
                                egui::StrokeKind::Inside,
                            );
                            theme::paint_quick_icon(
                                ui.painter(),
                                Pos2::new(r.center().x, r.top() + 30.0),
                                kind,
                                theme::ACCENT,
                            );
                            ui.painter().text(
                                Pos2::new(r.center().x, r.top() + 62.0),
                                Align2::CENTER_CENTER,
                                title,
                                FontId::proportional(12.0),
                                theme::TEXT_PRIMARY,
                            );
                            ui.painter().text(
                                Pos2::new(r.center().x, r.top() + 80.0),
                                Align2::CENTER_CENTER,
                                sub,
                                FontId::proportional(9.5),
                                theme::TEXT_SECONDARY,
                            );
                            if resp.hovered() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            if resp.clicked() {
                                clicked_action = Some(kind);
                            }
                        }
                    });
                    match clicked_action {
                        Some(0) => self.start_sort(false, None),
                        Some(1) => self.run_preview(None),
                        Some(2) => self.start_find_duplicates(),
                        Some(3) => self.start_find_large_files(),
                        _ => {}
                    }

                    // Switch lower area based on active sidebar item
                    match &self.nav {
                        NavView::AiModel => {
                            self.render_ai_section(ui);
                        }
                        NavView::Duplicates => {
                            self.render_duplicates_section(ui);
                        }
                        NavView::LargeFiles => {
                            self.render_large_files_section(ui);
                        }
                        _ => {
                            self.render_categories_grid(ui);
                            self.render_files_table(ui);
                        }
                    }
                });
        });
    }

    fn render_categories_grid(&mut self, ui: &mut egui::Ui) {
        ui.label(
            RichText::new("Categories")
                .size(13.5)
                .strong()
                .color(theme::TEXT_PRIMARY),
        );
        let counts = self
            .snapshot
            .as_ref()
            .map(|s| &s.category_counts);
        let max_count = counts
            .and_then(|m| m.values().copied().max())
            .unwrap_or(1)
            .max(1) as f32;

        let gap = 10.0;
        let cw = (ui.available_width() - gap * 2.0) / 3.0;
        let mut pick_cat = None;

        for row in DASHBOARD_CATEGORIES.chunks(3) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for &cat in row {
                    let count = counts.and_then(|m| m.get(cat).copied()).unwrap_or(0);
                    let frac = (count as f32 / max_count).clamp(0.0, 1.0);
                    let active = matches!(&self.nav, NavView::Category(c) if *c == cat);

                    let (r, resp) = ui.allocate_exact_size(
                        Vec2::new(cw.max(140.0), 96.0),
                        egui::Sense::click(),
                    );
                    let bg = if resp.hovered() {
                        theme::CARD_HOVER
                    } else {
                        theme::CARD_BG
                    };
                    ui.painter().rect_filled(r, CornerRadius::same(12), bg);
                    ui.painter().rect_stroke(
                        r,
                        CornerRadius::same(12),
                        Stroke::new(
                            if active { 1.5_f32 } else { 1.0_f32 },
                            if active {
                                theme::ACCENT_DEEP
                            } else {
                                theme::BORDER
                            },
                        ),
                        egui::StrokeKind::Inside,
                    );
                    theme::paint_folder_icon(
                        ui.painter(),
                        Pos2::new(r.left() + 14.0, r.top() + 14.0),
                        Vec2::new(36.0, 28.0),
                        if active {
                            theme::ACCENT_DEEP
                        } else {
                            theme::ACCENT
                        },
                    );
                    ui.painter().text(
                        Pos2::new(r.left() + 14.0, r.top() + 54.0),
                        Align2::LEFT_CENTER,
                        cat,
                        FontId::proportional(12.5),
                        theme::TEXT_PRIMARY,
                    );
                    ui.painter().text(
                        Pos2::new(r.left() + 14.0, r.top() + 70.0),
                        Align2::LEFT_CENTER,
                        format!("{count} files"),
                        FontId::proportional(10.0),
                        theme::TEXT_SECONDARY,
                    );
                    // Slim terracotta progress bar
                    let bar = Rect::from_min_max(
                        Pos2::new(r.left() + 14.0, r.bottom() - 12.0),
                        Pos2::new(r.right() - 14.0, r.bottom() - 8.0),
                    );
                    ui.painter()
                        .rect_filled(bar, CornerRadius::same(2), theme::BAR_TRACK);
                    if count > 0 {
                        let fill = Rect::from_min_size(
                            bar.min,
                            Vec2::new((bar.width() * frac).max(6.0), bar.height()),
                        );
                        ui.painter()
                            .rect_filled(fill, CornerRadius::same(2), theme::ACCENT_DEEP);
                    }
                    if resp.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    if resp.clicked() {
                        pick_cat = Some(cat);
                    }
                }
            });
        }
        if let Some(cat) = pick_cat {
            self.nav = NavView::Category(cat);
        }
    }

    fn render_files_table(&mut self, ui: &mut egui::Ui) {
        let is_preview = matches!(self.nav, NavView::Unsorted) && self.preview_plan.is_some();
        let heading = if is_preview {
            "Planned Moves (Preview)"
        } else {
            "Recent Files"
        };
        let mut do_apply_preview = false;
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(heading)
                    .size(13.5)
                    .strong()
                    .color(theme::TEXT_PRIMARY),
            );
            if is_preview {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(
                            !self.busy,
                            egui::Button::new(
                                RichText::new("Apply Moves").color(theme::SIDEBAR_TEXT),
                            )
                            .fill(theme::SIDEBAR_BG),
                        )
                        .clicked()
                    {
                        do_apply_preview = true;
                    }
                });
            }
        });

        let query = self.search_query.trim().to_ascii_lowercase();

        egui::Frame::NONE
            .fill(theme::CARD_BG)
            .stroke(Stroke::new(1.0_f32, theme::BORDER))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(14, 10))
            .show(ui, |ui| {
                if is_preview {
                    if let (Some(plan), Some(root)) = (&self.preview_plan, &self.preview_root) {
                        let mut shown = 0usize;
                        for mv in &plan.moves {
                            let from = mv
                                .source
                                .strip_prefix(root)
                                .unwrap_or(&mv.source)
                                .display()
                                .to_string();
                            let to = mv
                                .destination
                                .strip_prefix(root)
                                .unwrap_or(&mv.destination)
                                .display()
                                .to_string();
                            if !query.is_empty()
                                && !from.to_ascii_lowercase().contains(&query)
                                && !to.to_ascii_lowercase().contains(&query)
                            {
                                continue;
                            }
                            ui.horizontal(|ui| {
                                let dev = mv
                                    .device_label
                                    .as_deref()
                                    .map(|d| format!("[{d}] "))
                                    .unwrap_or_default();
                                let ai_tag = if mv.ai_used { "[AI] " } else { "" };
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(format!("{ai_tag}{dev}{from}"))
                                            .size(11.0)
                                            .color(theme::TEXT_PRIMARY),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Truncate),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(format!("-> {to}"))
                                                    .monospace()
                                                    .size(10.2)
                                                    .color(theme::ACCENT_DEEP),
                                            )
                                            .wrap_mode(egui::TextWrapMode::Truncate),
                                        );
                                    },
                                );
                            });
                            shown += 1;
                            if shown >= MAX_PREVIEW_LINES {
                                break;
                            }
                        }
                        if shown == 0 {
                            ui.label(
                                RichText::new("No matching moves to preview.")
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                    }
                    if do_apply_preview {
                        self.apply_preview_plan();
                    }
                    return;
                }

                // Normal Recent / Category Files table
                let cat_filter = match &self.nav {
                    NavView::Category(c) => Some(*c),
                    _ => None,
                };
                if let Some(snap) = &self.snapshot {
                    let source = if cat_filter.is_some() {
                        &snap.all_files
                    } else {
                        &snap.recent_files
                    };
                    let mut shown = 0usize;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Name").size(10.5).color(theme::TEXT_MUTED));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new("Modified").size(10.5).color(theme::TEXT_MUTED));
                            ui.add_space(40.0);
                            ui.label(RichText::new("Size").size(10.5).color(theme::TEXT_MUTED));
                            ui.add_space(28.0);
                            ui.label(RichText::new("Type").size(10.5).color(theme::TEXT_MUTED));
                        });
                    });
                    ui.separator();
                    for f in source {
                        if let Some(cf) = cat_filter {
                            if f.category != cf {
                                continue;
                            }
                        }
                        if !query.is_empty() && !f.name.to_ascii_lowercase().contains(&query) {
                            continue;
                        }
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&f.name)
                                        .size(11.2)
                                        .color(theme::TEXT_PRIMARY),
                                )
                                .wrap_mode(egui::TextWrapMode::Truncate),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(
                                    RichText::new(if f.modified_label.is_empty() {
                                        sorter::format_modified(f.modified)
                                    } else {
                                        f.modified_label.clone()
                                    })
                                    .monospace()
                                    .size(10.0)
                                    .color(theme::TEXT_SECONDARY),
                                );
                                ui.add_space(16.0);
                                ui.label(
                                    RichText::new(if f.size_label.is_empty() {
                                        sorter::format_bytes(f.size_bytes)
                                    } else {
                                        f.size_label.clone()
                                    })
                                    .monospace()
                                    .size(10.0)
                                    .color(theme::TEXT_SECONDARY),
                                );
                                ui.add_space(16.0);
                                ui.label(
                                    RichText::new(&f.ext_upper)
                                        .monospace()
                                        .size(10.0)
                                        .color(theme::ACCENT_DEEP),
                                );
                            });
                        });
                        shown += 1;
                        if shown >= 40 {
                            break;
                        }
                    }
                    if shown == 0 {
                        ui.label(
                            RichText::new("No files match the current view.")
                                .size(11.5)
                                .color(theme::TEXT_MUTED),
                        );
                    }
                } else {
                    ui.label(
                        RichText::new("Choose a folder or drive above to inspect your files.")
                            .size(11.5)
                            .color(theme::TEXT_MUTED),
                    );
                }
            });
    }

    fn render_duplicates_section(&mut self, ui: &mut egui::Ui) {
        let mut do_rescan = false;
        let mut do_quarantine = false;
        let mut reveal_path: Option<PathBuf> = None;
        let mut confirm_del: Option<PathBuf> = None;

        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Duplicate Files")
                    .size(13.5)
                    .strong()
                    .color(theme::TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add_enabled(!self.busy, egui::Button::new("Rescan")).clicked() {
                    do_rescan = true;
                }
                let has_dups = self
                    .duplicates_result
                    .as_ref()
                    .map(|r| !r.groups.is_empty())
                    .unwrap_or(false);
                if has_dups
                    && ui
                        .add_enabled(
                            !self.busy,
                            egui::Button::new(
                                RichText::new("Move Extras to Review").color(theme::SIDEBAR_TEXT),
                            )
                            .fill(theme::SIDEBAR_BG),
                        )
                        .clicked()
                {
                    do_quarantine = true;
                }
            });
        });

        if let Some(pending) = self.pending_delete.clone() {
            egui::Frame::NONE
                .fill(theme::WARN_BG)
                .stroke(Stroke::new(1.0_f32, theme::WARN_BORDER))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!("Permanently delete {}?", pending.display()))
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Delete").color(theme::SIDEBAR_TEXT),
                                )
                                .fill(theme::SIDEBAR_BG),
                            )
                            .clicked()
                        {
                            confirm_del = Some(pending);
                        }
                        if ui.button("Cancel").clicked() {
                            self.pending_delete = None;
                        }
                    });
                });
        }

        egui::Frame::NONE
            .fill(theme::CARD_BG)
            .stroke(Stroke::new(1.0_f32, theme::BORDER))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(14.0)
            .show(ui, |ui| {
                if let Some(res) = &self.duplicates_result {
                    if res.groups.is_empty() {
                        ui.label(
                            RichText::new(format!(
                                "No duplicate files found (scanned in {:.1} ms).",
                                res.scan_ms
                            ))
                            .color(theme::TEXT_SECONDARY),
                        );
                    } else {
                        ui.label(
                            RichText::new(format!(
                                "{} group(s) · {} duplicate files · {} reclaimable · scanned in {:.1} ms",
                                res.groups.len(),
                                res.total_duplicate_files,
                                sorter::format_bytes(res.total_reclaimable_bytes),
                                res.scan_ms
                            ))
                            .size(11.0)
                            .color(theme::TEXT_SECONDARY),
                        );
                        ui.separator();
                        for grp in res.groups.iter().take(50) {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "{} copies · {} each · {} wasted",
                                        grp.paths.len(),
                                        grp.size_label,
                                        sorter::format_bytes(grp.wasted_bytes)
                                    ))
                                    .strong()
                                    .size(11.2)
                                    .color(theme::ACCENT_DEEP),
                                );
                            });
                            for (idx, p) in grp.paths.iter().enumerate() {
                                ui.horizontal(|ui| {
                                    let tag = if idx == 0 { "[KEEP] " } else { "[DUP]  " };
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(format!("{tag}{}", p.display()))
                                                .monospace()
                                                .size(10.2)
                                                .color(if idx == 0 {
                                                    theme::SUCCESS
                                                } else {
                                                    theme::TEXT_PRIMARY
                                                }),
                                        )
                                        .wrap_mode(egui::TextWrapMode::Truncate),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if idx > 0 && ui.small_button("Delete").clicked() {
                                                self.pending_delete = Some(p.clone());
                                            }
                                            if ui.small_button("Show").clicked() {
                                                reveal_path = Some(p.clone());
                                            }
                                        },
                                    );
                                });
                            }
                            ui.add_space(6.0);
                        }
                    }
                } else {
                    ui.label(
                        RichText::new("Click Rescan to find exact duplicate files.")
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });

        if let Some(p) = reveal_path {
            sorter::reveal_in_explorer(&p);
        }
        if let Some(p) = confirm_del {
            match sorter::delete_single_file(&p) {
                Ok(()) => {
                    self.status = format!("Deleted {}", p.display());
                    self.pending_delete = None;
                    self.start_find_duplicates();
                }
                Err(e) => self.status = e,
            }
        }
        if do_quarantine {
            if let (Some(root), Some(res)) = (self.current_path(), &self.duplicates_result) {
                match sorter::quarantine_duplicates(&root, &res.groups) {
                    Ok((moved, reclaimed)) => {
                        self.has_undo = sorter::has_undo_log(&root);
                        self.total_organized += moved;
                        self.status = format!(
                            "Moved {moved} extra duplicate(s) ({}) to _Duplicates_Review (Undo supported).",
                            sorter::format_bytes(reclaimed)
                        );
                        self.start_find_duplicates();
                    }
                    Err(e) => self.status = e,
                }
            }
        }
        if do_rescan {
            self.start_find_duplicates();
        }
    }

    fn render_large_files_section(&mut self, ui: &mut egui::Ui) {
        let mut do_rescan = false;
        let mut reveal_path: Option<PathBuf> = None;
        let mut confirm_del: Option<PathBuf> = None;

        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("Large Files")
                    .size(13.5)
                    .strong()
                    .color(theme::TEXT_PRIMARY),
            );
            let presets: &[(&str, u64)] = &[
                ("All", 0),
                ("10 MB+", 10 * 1024 * 1024),
                ("100 MB+", 100 * 1024 * 1024),
                ("500 MB+", 500 * 1024 * 1024),
                ("1 GB+", 1024 * 1024 * 1024),
            ];
            for &(label, bytes) in presets {
                let active = self.large_min_bytes == bytes;
                let btn = egui::Button::new(RichText::new(label).size(10.8).color(if active {
                    theme::SIDEBAR_ACTIVE_FG
                } else {
                    theme::TEXT_SECONDARY
                }))
                .fill(if active {
                    theme::SIDEBAR_ACTIVE_BG
                } else {
                    theme::CARD_BG
                })
                .stroke(Stroke::new(
                    1.0_f32,
                    if active {
                        theme::ACCENT_DEEP
                    } else {
                        theme::BORDER
                    },
                ))
                .corner_radius(CornerRadius::same(6));
                if ui.add_enabled(!self.busy, btn).clicked() {
                    self.large_min_bytes = bytes;
                    do_rescan = true;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add_enabled(!self.busy, egui::Button::new("Rescan")).clicked() {
                    do_rescan = true;
                }
            });
        });

        if let Some(pending) = self.pending_delete.clone() {
            egui::Frame::NONE
                .fill(theme::WARN_BG)
                .stroke(Stroke::new(1.0_f32, theme::WARN_BORDER))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!("Permanently delete {}?", pending.display()))
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Delete").color(theme::SIDEBAR_TEXT),
                                )
                                .fill(theme::SIDEBAR_BG),
                            )
                            .clicked()
                        {
                            confirm_del = Some(pending);
                        }
                        if ui.button("Cancel").clicked() {
                            self.pending_delete = None;
                        }
                    });
                });
        }

        egui::Frame::NONE
            .fill(theme::CARD_BG)
            .stroke(Stroke::new(1.0_f32, theme::BORDER))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(14.0)
            .show(ui, |ui| {
                if let Some(res) = &self.large_files_result {
                    if res.files.is_empty() {
                        ui.label(
                            RichText::new(format!(
                                "No files match this size threshold (scanned in {:.1} ms).",
                                res.scan_ms
                            ))
                            .color(theme::TEXT_SECONDARY),
                        );
                    } else {
                        ui.label(
                            RichText::new(format!(
                                "Top {} file(s) · {} combined · scanned in {:.1} ms",
                                res.files.len(),
                                sorter::format_bytes(res.total_bytes),
                                res.scan_ms
                            ))
                            .size(11.0)
                            .color(theme::TEXT_SECONDARY),
                        );
                        ui.separator();
                        for (i, f) in res.files.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("{:>2}.", i + 1))
                                        .monospace()
                                        .size(10.2)
                                        .color(theme::TEXT_MUTED),
                                );
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&f.name)
                                            .size(11.2)
                                            .color(theme::TEXT_PRIMARY),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Truncate),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("Delete").clicked() {
                                            self.pending_delete = Some(f.path.clone());
                                        }
                                        if ui.small_button("Show").clicked() {
                                            reveal_path = Some(f.path.clone());
                                        }
                                        ui.add_space(6.0);
                                        ui.label(
                                            RichText::new(&f.size_label)
                                                .monospace()
                                                .strong()
                                                .size(10.8)
                                                .color(theme::ACCENT_DEEP),
                                        );
                                        ui.add_space(8.0);
                                        ui.label(
                                            RichText::new(&f.ext_upper)
                                                .monospace()
                                                .size(9.8)
                                                .color(theme::TEXT_MUTED),
                                        );
                                    },
                                );
                            });
                        }
                    }
                } else {
                    ui.label(
                        RichText::new("Click Rescan to scan for large files.")
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });

        if let Some(p) = reveal_path {
            sorter::reveal_in_explorer(&p);
        }
        if let Some(p) = confirm_del {
            match sorter::delete_single_file(&p) {
                Ok(()) => {
                    self.status = format!("Deleted {}", p.display());
                    self.pending_delete = None;
                    self.start_find_large_files();
                }
                Err(e) => self.status = e,
            }
        }
        if do_rescan {
            self.start_find_large_files();
        }
    }

    fn render_ai_section(&mut self, ui: &mut egui::Ui) {
        ui.label(
            RichText::new("Optional Local AI Model")
                .size(13.5)
                .strong()
                .color(theme::TEXT_PRIMARY),
        );
        let spec = &MODELS[0];
        let is_active = self.active_model_id == Some(spec.id);
        let is_downloading = self.downloading_id == Some(spec.id);
        let mut action = 0u8;

        egui::Frame::NONE
            .fill(theme::CARD_BG)
            .stroke(Stroke::new(
                1.0_f32,
                if is_active {
                    theme::SUCCESS
                } else {
                    theme::BORDER
                },
            ))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(16.0)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new(spec.display_name)
                                .size(14.5)
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new(format!(
                                "{} · {} · Llama GGUF Q4_K_M · Apache 2.0",
                                spec.tier_label, spec.size_label
                            ))
                            .monospace()
                            .size(10.2)
                            .color(theme::TEXT_SECONDARY),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if is_downloading {
                            if ui.button("Cancel").clicked() {
                                action = 2;
                            }
                        } else if is_active {
                            if ui.button("Remove").clicked() {
                                action = 4;
                            }
                            ui.label(
                                RichText::new("● Active")
                                    .strong()
                                    .color(theme::SUCCESS),
                            );
                        } else if self.installed {
                            if ui.button("Remove").clicked() {
                                action = 4;
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Load Model").color(theme::SIDEBAR_TEXT),
                                    )
                                    .fill(theme::SIDEBAR_BG),
                                )
                                .clicked()
                            {
                                action = 3;
                            }
                        } else if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Download").color(theme::SIDEBAR_TEXT),
                                )
                                .fill(theme::SIDEBAR_BG),
                            )
                            .clicked()
                        {
                            action = 1;
                        }
                    });
                });

                if is_downloading {
                    if let Some(p) = &self.download_progress {
                        let frac = if p.total > 0 {
                            (p.downloaded as f32 / p.total as f32).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        ui.add_space(8.0);
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .text(format!("{:.0}% · {:.1} MB/s", frac * 100.0, p.speed_mbps)),
                        );
                    }
                }
                ui.add_space(8.0);
                let ai_ready = self.active_model_id.is_some();
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(
                            ai_ready,
                            egui::Checkbox::new(
                                &mut self.options.ai_category_only,
                                "AI Category Only (no extension, flat <Category>\\file)",
                            ),
                        )
                        .changed()
                        && self.options.ai_category_only
                    {
                        self.options.ai_auto_sort = false;
                        self.options.ai_enabled = false;
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(
                            ai_ready,
                            egui::Checkbox::new(
                                &mut self.options.ai_auto_sort,
                                "AI Auto Sort (semantic <Category>\\<Subfolder>\\file)",
                            ),
                        )
                        .changed()
                        && self.options.ai_auto_sort
                    {
                        self.options.ai_category_only = false;
                        self.options.ai_enabled = false;
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(
                            ai_ready,
                            egui::Checkbox::new(
                                &mut self.options.ai_enabled,
                                "Hybrid whitelist subfolders",
                            ),
                        )
                        .changed()
                        && self.options.ai_enabled
                    {
                        self.options.ai_category_only = false;
                        self.options.ai_auto_sort = false;
                    }
                    ui.add_enabled(
                        ai_ready && self.options.ai_enabled,
                        egui::Checkbox::new(&mut self.options.ai_classify_all, "Classify all files"),
                    );
                });
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    let can_preview = ai_ready && !self.busy && self.current_path().is_some();
                    if ui
                        .add_enabled(
                            can_preview,
                            egui::Button::new(
                                RichText::new("Preview AI Category").color(theme::SIDEBAR_TEXT),
                            )
                            .fill(theme::SIDEBAR_BG),
                        )
                        .clicked()
                    {
                        self.run_ai_category_only_preview();
                    }
                    if ui
                        .add_enabled(
                            can_preview,
                            egui::Button::new(
                                RichText::new("Preview AI Auto Sort")
                                    .color(theme::SIDEBAR_ACTIVE_FG),
                            )
                            .fill(theme::SIDEBAR_ACTIVE_BG)
                            .stroke(Stroke::new(1.0_f32, theme::ACCENT)),
                        )
                        .clicked()
                    {
                        self.run_ai_auto_sort_preview();
                    }
                    if !ai_ready {
                        ui.label(
                            RichText::new("Download & load the model above to enable AI sorting.")
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                    }
                });
            });

        match action {
            1 => self.start_download(spec),
            2 => self.cancel_download(),
            3 => self.activate_model(spec),
            4 => self.delete_model(spec),
            _ => {}
        }
    }
}

fn model_name(id: &str) -> &'static str {
    ai::find_model(id).map(|m| m.display_name).unwrap_or("Model")
}

impl eframe::App for FileSorterApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker(ctx);
        let full = ctx.screen_rect();
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(theme::CANVAS_BG))
            .show(ctx, |ui| {
                let sidebar_w = 196.0;
                let sidebar_rect = Rect::from_min_max(
                    full.min,
                    Pos2::new(full.left() + sidebar_w, full.bottom()),
                );
                let main_rect = Rect::from_min_max(
                    Pos2::new(full.left() + sidebar_w, full.top()),
                    full.max,
                );
                self.render_sidebar(ui, sidebar_rect);
                self.render_main(ui, main_rect);
            });
    }
}
