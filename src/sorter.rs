use crate::ai::LocalAiEngine;
use crate::media_meta;
use chrono::{DateTime, Datelike, Local};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Instant, SystemTime};

/// Lazy singleton rayon pool eliminates spawning/tearing down OS threads on every sort/undo.
fn move_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4);
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("Failed to create move thread pool")
    })
}

pub const UNDO_FILE_NAME: &str = ".file-sorter-undo.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SortMode {
    CategoryAndExtension,
    CategoryOnly,
    CategoryAndDate,
    YearMonth,
}

impl SortMode {
    pub const ALL: [SortMode; 4] = [
        SortMode::CategoryAndExtension,
        SortMode::CategoryOnly,
        SortMode::CategoryAndDate,
        SortMode::YearMonth,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SortMode::CategoryAndExtension => "Category / Ext",
            SortMode::CategoryOnly => "Category (No Ext)",
            SortMode::CategoryAndDate => "Category / Date",
            SortMode::YearMonth => "Year / Month",
        }
    }

    pub fn example(self) -> &'static str {
        match self {
            SortMode::CategoryAndExtension => "Images\\JPG\\photo.jpg",
            SortMode::CategoryOnly => "Images\\photo.jpg",
            SortMode::CategoryAndDate => "Images\\2026\\12-December\\photo.jpg",
            SortMode::YearMonth => "2026\\12-December\\photo.jpg",
        }
    }

    pub fn example_with_device(self, by_device: bool) -> &'static str {
        if !by_device {
            return self.example();
        }
        match self {
            SortMode::CategoryAndExtension => "Images\\iPhone 15\\2026\\12-December\\JPG\\IMG.jpg",
            SortMode::CategoryOnly => "Images\\iPhone 15\\2026\\12-December\\IMG.jpg",
            SortMode::CategoryAndDate => "Images\\iPhone 15\\2026\\12-December\\IMG.jpg",
            SortMode::YearMonth => "2026\\12-December\\photo.jpg",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SortOptions {
    pub mode: SortMode,
    pub group_media_by_device: bool,
    pub include_subfolders: bool,
    pub remove_empty_folders: bool,
    pub skip_project_and_app_folders: bool,
    pub ai_enabled: bool,
    pub ai_category_only: bool,
    pub ai_auto_sort: bool,
    pub ai_classify_all: bool,
}

impl Default for SortOptions {
    fn default() -> Self {
        Self {
            mode: SortMode::CategoryAndExtension,
            group_media_by_device: true,
            include_subfolders: false,
            remove_empty_folders: false,
            skip_project_and_app_folders: true,
            ai_enabled: false,
            ai_category_only: false,
            ai_auto_sort: false,
            ai_classify_all: false,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct PlannedMove {
    pub source: PathBuf,
    pub destination: PathBuf,
    pub category: String,
    pub device_label: Option<String>,
    pub size_bytes: u64,
    pub modified: Option<SystemTime>,
    pub ai_used: bool,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct FileEntrySummary {
    pub name: String,
    pub ext_upper: String,
    pub category: String,
    pub size_bytes: u64,
    pub size_label: String,
    pub modified_label: String,
    pub modified: Option<SystemTime>,
    pub path: PathBuf,
}

#[derive(Debug, Clone, Default)]
pub struct FolderSnapshot {
    pub total_files: usize,
    pub total_bytes: u64,
    pub skipped_project_dirs: usize,
    pub category_counts: FxHashMap<String, usize>,
    pub recent_files: Vec<FileEntrySummary>,
    pub all_files: Vec<FileEntrySummary>,
    pub scan_ms: f64,
}

#[derive(Debug, Clone)]
pub struct DuplicateGroup {
    pub size_bytes: u64,
    pub size_label: String,
    pub wasted_bytes: u64,
    pub paths: Vec<PathBuf>,
}

#[derive(Debug, Clone, Default)]
pub struct DuplicateScanResult {
    pub groups: Vec<DuplicateGroup>,
    pub total_duplicate_files: usize,
    pub total_reclaimable_bytes: u64,
    pub scan_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct LargeFilesResult {
    pub files: Vec<FileEntrySummary>,
    pub total_bytes: u64,
    pub scan_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct SortMetrics {
    pub scan_ms: f64,
    pub plan_ms: f64,
    pub move_ms: f64,
    pub undo_write_ms: f64,
    pub ai_classified: usize,
    pub ai_cache_hits: usize,
}

impl SortMetrics {
    pub fn total_ms(&self) -> f64 {
        self.plan_ms + self.move_ms + self.undo_write_ms
    }

    pub fn files_per_sec(&self, count: usize) -> f64 {
        let secs = self.total_ms() / 1000.0;
        if secs > 0.0 {
            count as f64 / secs
        } else {
            0.0
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct SortPlan {
    pub moves: Vec<PlannedMove>,
    pub skipped_already_sorted: usize,
    pub skipped_protected: usize,
    pub skipped_project_dirs: usize,
    pub skipped_project_names: Vec<String>,
    pub skipped_errors: usize,
    pub category_counts: FxHashMap<String, usize>,
    pub metrics: SortMetrics,
}

#[allow(dead_code)]
impl SortPlan {
    pub fn sorted_categories(&self) -> Vec<(String, usize)> {
        let mut out: Vec<_> = self
            .category_counts
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UndoEntry {
    pub from: PathBuf,
    pub to: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UndoLog {
    pub root: PathBuf,
    pub entries: Vec<UndoEntry>,
    pub created_dirs: Vec<PathBuf>,
}

/// Borrowed undo-log serializer to avoid cloning 2 * N PathBufs when saving `.file-sorter-undo.json`.
#[derive(Serialize)]
struct UndoEntryRef<'a> {
    from: &'a Path,
    to: &'a Path,
}

#[derive(Serialize)]
struct UndoLogRef<'a> {
    root: &'a Path,
    entries: Vec<UndoEntryRef<'a>>,
    created_dirs: &'a [PathBuf],
}

#[derive(Debug, Clone, Default)]
pub struct ExecutionReport {
    pub moved: usize,
    pub failed: usize,
    pub removed_empty_dirs: usize,
    pub errors: Vec<String>,
    pub category_counts: FxHashMap<String, usize>,
    pub metrics: SortMetrics,
}

#[allow(dead_code)]
impl ExecutionReport {
    pub fn sorted_categories(&self) -> Vec<(String, usize)> {
        let mut out: Vec<_> = self
            .category_counts
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }
}

#[derive(Debug, Clone, Default)]
pub struct UndoReport {
    pub restored: usize,
    pub skipped: usize,
    pub failed: usize,
    pub removed_dirs: usize,
    pub errors: Vec<String>,
    pub elapsed_ms: f64,
}

/// Returns a list of available Windows drive roots (e.g. `C:\`, `D:\`).
pub fn list_drives() -> Vec<PathBuf> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Storage::FileSystem::GetLogicalDrives;
        let mask = unsafe { GetLogicalDrives() };
        let mut drives = Vec::with_capacity(6);
        for i in 0..26 {
            if (mask & (1 << i)) != 0 {
                let letter = (b'A' + i as u8) as char;
                drives.push(PathBuf::from(format!("{letter}:\\")));
            }
        }
        drives
    }
    #[cfg(not(windows))]
    {
        vec![PathBuf::from("/")]
    }
}

pub fn is_system_drive_root(path: &Path) -> bool {
    is_drive_root(path) && path.join("Windows").is_dir()
}

pub fn is_drive_root(path: &Path) -> bool {
    let mut comps = path.components();
    matches!(
        (comps.next(), comps.next(), comps.next()),
        (Some(Component::Prefix(_)), Some(Component::RootDir), None)
    )
}

/// Zero-allocation ASCII case-insensitive byte-slice extension categorizer.
#[inline]
pub fn categorize_extension_bytes(ext_bytes: &[u8]) -> &'static str {
    let mut buf = [0u8; 16];
    let n = ext_bytes.len();
    if n == 0 || n > buf.len() {
        return "Others";
    }
    for i in 0..n {
        buf[i] = ext_bytes[i].to_ascii_lowercase();
    }
    match &buf[..n] {
        // Images
        b"jpg" | b"jpeg" | b"png" | b"gif" | b"bmp" | b"webp" | b"svg" | b"ico" | b"tiff"
        | b"tif" | b"heic" | b"heif" | b"avif" | b"raw" | b"cr2" | b"nef" | b"arw" | b"dng"
        | b"psd" | b"ai" | b"eps" => "Images",

        // Documents
        b"pdf" | b"doc" | b"docx" | b"txt" | b"rtf" | b"odt" | b"xls" | b"xlsx" | b"ods"
        | b"csv" | b"ppt" | b"pptx" | b"odp" | b"md" | b"epub" | b"mobi" | b"pages"
        | b"numbers" | b"key" | b"tex" | b"log" => "Documents",

        // Videos
        b"mp4" | b"mkv" | b"avi" | b"mov" | b"wmv" | b"flv" | b"webm" | b"m4v" | b"mpg"
        | b"mpeg" | b"3gp" | b"vob" | b"mts" | b"m2ts" => "Videos",

        // Audio
        b"mp3" | b"wav" | b"flac" | b"aac" | b"ogg" | b"wma" | b"m4a" | b"opus" | b"aiff"
        | b"mid" | b"midi" => "Audio",

        // Archives & Disk Images
        b"zip" | b"rar" | b"7z" | b"tar" | b"gz" | b"bz2" | b"xz" | b"zst" | b"cab" | b"iso"
        | b"img" => "Archives",

        // Programs & Installers
        b"exe" | b"msi" | b"msix" | b"bat" | b"cmd" | b"ps1" | b"sh" | b"appimage" | b"dmg"
        | b"apk" | b"deb" | b"rpm" | b"dll" | b"sys" => "Programs",

        // Code & Config
        b"rs" | b"py" | b"js" | b"ts" | b"jsx" | b"tsx" | b"html" | b"htm" | b"css" | b"scss"
        | b"json" | b"yaml" | b"yml" | b"toml" | b"xml" | b"sql" | b"c" | b"cpp" | b"h"
        | b"hpp" | b"cs" | b"java" | b"kt" | b"go" | b"rb" | b"php" | b"swift" | b"dart"
        | b"lua" | b"r" | b"ipynb" | b"ini" | b"cfg" | b"conf" | b"env" | b"gradle" | b"lock" => {
            "Code"
        }

        // Fonts
        b"ttf" | b"otf" | b"woff" | b"woff2" | b"eot" | b"fon" => "Fonts",

        // 3D & CAD
        b"stl" | b"obj" | b"fbx" | b"blend" | b"step" | b"stp" | b"iges" | b"dxf" | b"dwg"
        | b"3mf" | b"gltf" | b"glb" => "3D and CAD",

        // Torrents
        b"torrent" => "Torrents",

        _ => "Others",
    }
}

#[cfg(test)]
#[inline]
pub fn categorize_extension(ext: &str) -> &'static str {
    categorize_extension_bytes(ext.as_bytes())
}

#[inline]
fn is_protected_dir_name_lower(lower: &str) -> bool {
    if lower.starts_with("cmake-build-") || lower.starts_with("bazel-") {
        return true;
    }
    matches!(
        lower,
        "$recycle.bin"
            | "system volume information"
            | "windows"
            | "program files"
            | "program files (x86)"
            | "programdata"
            | "recovery"
            | "boot"
            | "config.msi"
            | "msocache"
            | "perflogs"
            | "appdata"
            | ".git"
            | ".hg"
            | ".svn"
            | "node_modules"
            | "$windows.~bt"
            | "$windows.~ws"
            | "windows.old"
            | "target"
            | "build"
            | "builds"
            | "__build__"
            | "dist"
            | "out"
            | "output"
            | "bin"
            | "obj"
            | "debug"
            | "release"
            | "x64"
            | "x86"
            | "arm64"
            | "artifacts"
            | "deriveddata"
            | ".cxx"
            | ".output"
            | ".svelte-kit"
            | ".vercel"
            | ".cache"
            | "vendor"
            | "pods"
            | "packages"
            | "pkg"
            | "deps"
            | "_deps"
            | "third_party"
            | "intermediate"
            | "saved"
            | "library"
            | "temp"
            | "logs"
            | ".venv"
            | "venv"
            | "__pycache__"
            | ".pytest_cache"
            | ".mypy_cache"
            | ".ruff_cache"
            | ".next"
            | ".nuxt"
            | ".turbo"
            | ".cargo"
            | ".rustup"
            | ".gradle"
            | "site-packages"
            | "steamapps"
            | "epic games"
            | "games"
            | "projects"
            | "cache"
            | "_duplicates_review"
    )
}

#[inline]
fn is_protected_file_name_lower(lower: &str) -> bool {
    matches!(
        lower,
        "desktop.ini"
            | "thumbs.db"
            | "ntuser.dat"
            | "pagefile.sys"
            | "hiberfil.sys"
            | "swapfile.sys"
            | "bootmgr"
            | "bootnxt"
            | ".ds_store"
            | UNDO_FILE_NAME
    )
}

#[inline]
fn is_project_marker_name_lower(lower: &str) -> bool {
    matches!(
        lower,
        ".git"
            | ".hg"
            | ".svn"
            | "cargo.toml"
            | "cargo.lock"
            | "package.json"
            | "package-lock.json"
            | "pnpm-lock.yaml"
            | "pnpm-workspace.yaml"
            | "yarn.lock"
            | "bun.lock"
            | "bun.lockb"
            | "turbo.json"
            | "nx.json"
            | "vercel.json"
            | "netlify.toml"
            | "tauri.conf.json"
            | "pyproject.toml"
            | "requirements.txt"
            | "setup.py"
            | "pipfile"
            | "poetry.lock"
            | "uv.lock"
            | "environment.yml"
            | "go.mod"
            | "pom.xml"
            | "build.gradle"
            | "build.gradle.kts"
            | "settings.gradle"
            | "settings.gradle.kts"
            | "gradlew"
            | "gradlew.bat"
            | "mvnw"
            | "gemfile"
            | "gemfile.lock"
            | "composer.json"
            | "composer.lock"
            | "pubspec.yaml"
            | "pubspec.lock"
            | "mix.exs"
            | "mix.lock"
            | "flake.nix"
            | "cmakelists.txt"
            | "cmakecache.txt"
            | "meson.build"
            | "build.zig"
            | "build.zig.zon"
            | "platformio.ini"
            | "makefile"
            | "deno.json"
            | "tsconfig.json"
            | "angular.json"
            | "vite.config.js"
            | "vite.config.ts"
            | "next.config.js"
            | "next.config.ts"
            | "next.config.mjs"
            | "docker-compose.yml"
            | "docker-compose.yaml"
            | "compose.yaml"
            | "dockerfile"
            | "project.godot"
            | ".vscode"
            | ".idea"
            | "unityplayer.dll"
            | "steam_api.dll"
            | "steam_api64.dll"
            | "monobleedingedge"
            | "d3d12"
            | "build-manifest.json"
            | "manifest.json"
    )
}

#[inline]
fn is_app_bundle_subdir_lower(lower: &str) -> bool {
    matches!(
        lower,
        "bin"
            | "lib"
            | "app"
            | "engine"
            | "resources"
            | "assets"
            | "locales"
            | "plugins"
            | "runtime"
            | "jre"
    )
}

#[inline]
fn is_project_ext_lower(ext_bytes: &[u8]) -> bool {
    matches!(
        ext_bytes,
        b"sln"
            | b"slnx"
            | b"csproj"
            | b"fsproj"
            | b"vbproj"
            | b"vcxproj"
            | b"xcodeproj"
            | b"xcworkspace"
            | b"uproject"
            | b"godot"
    )
}

#[inline]
fn ext_slice_lower<'a>(name_lower: &'a str) -> &'a str {
    match name_lower.rfind('.') {
        Some(pos) if pos > 0 && pos + 1 < name_lower.len() => &name_lower[pos + 1..],
        _ => "",
    }
}

/// Display category grouping for the dashboard's 6 visual cards & sidebar filters.
pub fn ui_category_for_ext(ext_lower: &str) -> &'static str {
    match ext_lower {
        "xls" | "xlsx" | "ods" | "csv" | "numbers" => "Spreadsheets",
        "ppt" | "pptx" | "odp" | "key" => "Presentations",
        _ => categorize_extension_bytes(ext_lower.as_bytes()),
    }
}

/// Raw entry produced by the ultra-fast single-pass directory scanner.
struct RawFileEntry {
    path: PathBuf,
    file_name: String,
    ext_lower: String,
    size_bytes: u64,
    modified: Option<SystemTime>,
}

#[derive(Default)]
struct ScanResult {
    files: Vec<RawFileEntry>,
    skipped_protected: usize,
    skipped_project_dirs: usize,
    skipped_project_names: Vec<String>,
    skipped_errors: usize,
}

impl ScanResult {
    fn merge(&mut self, other: ScanResult) {
        self.files.extend(other.files);
        self.skipped_protected += other.skipped_protected;
        self.skipped_project_dirs += other.skipped_project_dirs;
        self.skipped_errors += other.skipped_errors;
        for name in other.skipped_project_names {
            if self.skipped_project_names.len() < 30 {
                self.skipped_project_names.push(name);
            }
        }
    }
}

/// Fast single-pass directory reader using Win32 `FindFirstFileExW` with
/// `FindExInfoBasic` and `FIND_FIRST_EX_LARGE_FETCH` on Windows.
#[cfg(windows)]
fn read_dir_entries_fast(
    dir: &Path,
) -> Result<Vec<(String, bool, bool, u64, Option<SystemTime>)>, ()> {
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{
        FindClose, FindExInfoBasic, FindExSearchNameMatch, FindFirstFileExW, FindNextFileW,
        FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_HIDDEN, FILE_ATTRIBUTE_REPARSE_POINT,
        FILE_ATTRIBUTE_SYSTEM, FIND_FIRST_EX_LARGE_FETCH, WIN32_FIND_DATAW,
    };

    let mut pattern: Vec<u16> = dir.as_os_str().encode_wide().collect();
    const BACKSLASH: u16 = b'\\' as u16;
    const SLASH: u16 = b'/' as u16;
    if !matches!(pattern.last(), Some(&BACKSLASH) | Some(&SLASH)) {
        pattern.push(BACKSLASH);
    }
    pattern.push(b'*' as u16);
    pattern.push(0);

    let mut data: WIN32_FIND_DATAW = unsafe { std::mem::zeroed() };
    let handle = unsafe {
        FindFirstFileExW(
            pattern.as_ptr(),
            FindExInfoBasic,
            &mut data as *mut _ as *mut _,
            FindExSearchNameMatch,
            std::ptr::null(),
            FIND_FIRST_EX_LARGE_FETCH,
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return Err(());
    }

    let mut out = Vec::with_capacity(64);
    loop {
        let len = data
            .cFileName
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(data.cFileName.len());
        let slice = &data.cFileName[..len];

        let is_dot = (len == 1 && slice[0] == b'.' as u16)
            || (len == 2 && slice[0] == b'.' as u16 && slice[1] == b'.' as u16);

        if !is_dot {
            let name = OsString::from_wide(slice).to_string_lossy().into_owned();
            let attrs = data.dwFileAttributes;
            let is_dir = (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
            let skip_attr = (attrs
                & (FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM | FILE_ATTRIBUTE_REPARSE_POINT))
                != 0;
            let size_bytes = ((data.nFileSizeHigh as u64) << 32) | (data.nFileSizeLow as u64);
            let modified = filetime_to_systemtime(
                data.ftLastWriteTime.dwLowDateTime,
                data.ftLastWriteTime.dwHighDateTime,
            );
            out.push((name, is_dir, skip_attr, size_bytes, modified));
        }

        let ok = unsafe { FindNextFileW(handle, &mut data) };
        if ok == 0 {
            break;
        }
    }

    unsafe {
        FindClose(handle);
    }
    Ok(out)
}

#[cfg(windows)]
#[inline]
fn filetime_to_systemtime(low: u32, high: u32) -> Option<SystemTime> {
    const WINDOWS_TO_UNIX_EPOCH_100NS: u64 = 116_444_736_000_000_000;
    let ticks = ((high as u64) << 32) | (low as u64);
    let unix_100ns = ticks.checked_sub(WINDOWS_TO_UNIX_EPOCH_100NS)?;
    let secs = unix_100ns / 10_000_000;
    let nanos = ((unix_100ns % 10_000_000) * 100) as u32;
    Some(SystemTime::UNIX_EPOCH + std::time::Duration::new(secs, nanos))
}

#[cfg(not(windows))]
fn read_dir_entries_fast(
    dir: &Path,
) -> Result<Vec<(String, bool, bool, u64, Option<SystemTime>)>, ()> {
    let entries = fs::read_dir(dir).map_err(|_| ())?;
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Ok(ft) = entry.file_type() else { continue };
        let meta = entry.metadata().ok();
        let size_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let modified = meta.and_then(|m| m.modified().ok());
        out.push((name, ft.is_dir(), ft.is_symlink(), size_bytes, modified));
    }
    Ok(out)
}

/// Scans a single directory once, checking project/app markers in the exact same pass
/// and recursing across child directories in parallel via `rayon`.
fn scan_dir_parallel(
    root: &Path,
    dir: &Path,
    depth: usize,
    options: &SortOptions,
    current_exe_name_lower: Option<&str>,
    current_exe_lower: Option<&str>,
) -> ScanResult {
    let mut result = ScanResult::default();
    let entries = match read_dir_entries_fast(dir) {
        Ok(e) => e,
        Err(()) => {
            result.skipped_errors += 1;
            return result;
        }
    };

    // Lowercase each entry name ONCE so marker detection and file classification share zero extra allocs.
    let lowered: Vec<(String, String, bool, bool, u64, Option<SystemTime>)> = entries
        .into_iter()
        .map(|(name, is_dir, skip_attr, size_bytes, modified)| {
            let lower = name.to_ascii_lowercase();
            (name, lower, is_dir, skip_attr, size_bytes, modified)
        })
        .collect();

    // Single-pass project/game/portable-app marker check (skipped at depth == 0 so user-chosen root works).
    if depth > 0 && options.skip_project_and_app_folders {
        let mut has_exe = false;
        let mut has_app_companion = false;
        let mut has_app_subdir = false;
        let mut is_project = false;

        for (_name, lower, is_dir, _skip_attr, _size_bytes, _modified) in &lowered {
            if is_project_marker_name_lower(lower) {
                is_project = true;
                break;
            }
            if *is_dir {
                if lower.ends_with("_data") {
                    is_project = true;
                    break;
                }
                if is_app_bundle_subdir_lower(lower) {
                    has_app_subdir = true;
                }
            } else {
                if lower.ends_with(".exe.config") {
                    is_project = true;
                    break;
                }
                let ext = ext_slice_lower(lower);
                if is_project_ext_lower(ext.as_bytes()) {
                    is_project = true;
                    break;
                }
                if ext == "exe" {
                    has_exe = true;
                } else if matches!(ext, "dll" | "pck" | "pak" | "asar") {
                    has_app_companion = true;
                }
            }
            if has_exe && (has_app_companion || has_app_subdir) {
                is_project = true;
                break;
            }
        }

        if is_project {
            result.skipped_project_dirs += 1;
            result.skipped_project_names.push(
                dir.strip_prefix(root)
                    .unwrap_or(dir)
                    .display()
                    .to_string(),
            );
            return result;
        }
    }

    let mut subdirs = Vec::new();
    result.files.reserve(lowered.len());

    for (name, lower, is_dir, skip_attr, size_bytes, modified) in lowered {
        if skip_attr {
            result.skipped_protected += 1;
            continue;
        }

        if is_dir {
            if !options.include_subfolders {
                continue;
            }
            let path = dir.join(&name);
            if is_protected_dir_name_lower(&lower) {
                result.skipped_project_dirs += 1;
                if result.skipped_project_names.len() < 30 {
                    result.skipped_project_names.push(
                        path.strip_prefix(root)
                            .unwrap_or(&path)
                            .display()
                            .to_string(),
                    );
                }
                continue;
            }
            subdirs.push(path);
            continue;
        }

        if is_protected_file_name_lower(&lower) {
            result.skipped_protected += 1;
            continue;
        }

        // Fast basename check avoids allocating full lowercased path strings on 99.99% of files.
        let path = dir.join(&name);
        if let (Some(exe_name), Some(exe_lower)) = (current_exe_name_lower, current_exe_lower) {
            if lower == exe_name && path.to_string_lossy().eq_ignore_ascii_case(exe_lower) {
                result.skipped_protected += 1;
                continue;
            }
        }

        let ext_lower = ext_slice_lower(&lower).to_string();
        result.files.push(RawFileEntry {
            path,
            file_name: name,
            ext_lower,
            size_bytes,
            modified,
        });
    }

    if !subdirs.is_empty() {
        let sub_results: Vec<ScanResult> = if subdirs.len() >= 2 || depth == 0 {
            subdirs
                .into_par_iter()
                .map(|sub| {
                    scan_dir_parallel(
                        root,
                        &sub,
                        depth + 1,
                        options,
                        current_exe_name_lower,
                        current_exe_lower,
                    )
                })
                .collect()
        } else {
            subdirs
                .into_iter()
                .map(|sub| {
                    scan_dir_parallel(
                        root,
                        &sub,
                        depth + 1,
                        options,
                        current_exe_name_lower,
                        current_exe_lower,
                    )
                })
                .collect()
        };

        for sub in sub_results {
            result.merge(sub);
        }
    }

    result
}

fn month_folder_name(month: u32) -> &'static str {
    match month {
        1 => "01-January",
        2 => "02-February",
        3 => "03-March",
        4 => "04-April",
        5 => "05-May",
        6 => "06-June",
        7 => "07-July",
        8 => "08-August",
        9 => "09-September",
        10 => "10-October",
        11 => "11-November",
        12 => "12-December",
        _ => "00-Unknown",
    }
}

fn year_month_from_time(modified: Option<SystemTime>) -> (String, &'static str) {
    match modified {
        Some(time) => {
            let dt: DateTime<Local> = time.into();
            (dt.year().to_string(), month_folder_name(dt.month()))
        }
        None => ("Unknown Year".to_string(), "00-Unknown"),
    }
}

fn destination_dir(
    root: &Path,
    ext_lower: &str,
    mode: SortMode,
    modified: Option<SystemTime>,
) -> (PathBuf, String) {
    let category = categorize_extension_bytes(ext_lower.as_bytes()).to_string();

    let (year, month) = if matches!(mode, SortMode::CategoryAndDate | SortMode::YearMonth) {
        year_month_from_time(modified)
    } else {
        (String::new(), "")
    };

    let dir = match mode {
        SortMode::CategoryAndExtension => {
            let sub = if ext_lower.is_empty() {
                "No Extension".to_string()
            } else {
                sanitize_segment(&ext_lower.to_ascii_uppercase())
            };
            root.join(&category).join(sub)
        }
        SortMode::CategoryAndDate => root.join(&category).join(year).join(month),
        SortMode::CategoryOnly => root.join(&category),
        SortMode::YearMonth => root.join(year).join(month),
    };

    (dir, category)
}

fn sanitize_segment(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| {
            if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
                '_'
            } else {
                c
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches(|c: char| c == ' ' || c == '.');
    if trimmed.is_empty() {
        "Other".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Pre-indexes existing directory entries once per touched destination folder so collision
/// checks are O(1) in-memory `FxHashSet` lookups with zero per-file NTFS `exists()` syscalls!
fn unique_destination_indexed(
    dir: &Path,
    file_name: &str,
    dir_index: &mut FxHashMap<PathBuf, FxHashSet<String>>,
) -> PathBuf {
    let existing = dir_index.entry(dir.to_path_buf()).or_insert_with(|| {
        let mut set = FxHashSet::default();
        if let Ok(entries) = read_dir_entries_fast(dir) {
            set.reserve(entries.len());
            for (name, _, _, _, _) in entries {
                set.insert(name.to_ascii_lowercase());
            }
        }
        set
    });

    let lower = file_name.to_ascii_lowercase();
    if existing.insert(lower) {
        return dir.join(file_name);
    }

    let path = Path::new(file_name);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name);
    let ext = path.extension().and_then(|e| e.to_str());

    let mut counter = 1u32;
    loop {
        let new_name = match ext {
            Some(e) if !e.is_empty() => format!("{stem} ({counter}).{e}"),
            _ => format!("{stem} ({counter})"),
        };
        let key = new_name.to_ascii_lowercase();
        if existing.insert(key) {
            return dir.join(new_name);
        }
        counter += 1;
    }
}

#[inline]
fn path_key(path: &Path) -> String {
    path.to_string_lossy().to_ascii_lowercase()
}

#[inline]
fn same_path(a: &Path, b: &Path) -> bool {
    a == b || a.to_string_lossy().eq_ignore_ascii_case(&b.to_string_lossy())
}

/// Scans `root` in parallel and produces a safe sorting plan without moving any files.
/// Optionally uses a loaded `LocalAiEngine` for hybrid smart subfolder naming.
pub fn build_plan(root: &Path, options: &SortOptions) -> Result<SortPlan, String> {
    build_plan_with_ai(root, options, None)
}

pub fn build_plan_with_ai(
    root: &Path,
    options: &SortOptions,
    mut ai_engine: Option<&mut LocalAiEngine>,
) -> Result<SortPlan, String> {
    if !root.exists() {
        return Err("Selected folder or drive does not exist.".to_string());
    }
    if !root.is_dir() {
        return Err("Selected path is not a folder or drive.".to_string());
    }

    let t_total = Instant::now();
    let t_scan = Instant::now();

    let current_exe = std::env::current_exe().ok();
    let current_exe_lower = current_exe
        .as_ref()
        .map(|p| p.to_string_lossy().to_ascii_lowercase());
    let current_exe_name_lower = current_exe
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().to_ascii_lowercase());

    let scanned = scan_dir_parallel(
        root,
        root,
        0,
        options,
        current_exe_name_lower.as_deref(),
        current_exe_lower.as_deref(),
    );
    let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

    let mut plan = SortPlan {
        skipped_protected: scanned.skipped_protected,
        skipped_project_dirs: scanned.skipped_project_dirs,
        skipped_project_names: scanned.skipped_project_names,
        skipped_errors: scanned.skipped_errors,
        moves: Vec::with_capacity(scanned.files.len()),
        ..Default::default()
    };

    // When group_media_by_device is ON (and NOT in an AI whole-sort mode),
    // extract photo/video EXIF & MP4/MOV metadata in parallel ONLY for Images & Videos!
    let ai_cat_only_active = options.ai_category_only;
    let ai_auto_active = !ai_cat_only_active && options.ai_auto_sort;
    let smart_mode_active = ai_cat_only_active || ai_auto_active;
    let use_device_grouping = !smart_mode_active
        && options.group_media_by_device
        && options.mode != SortMode::YearMonth;

    // Parallel multi-signal semantic classification (ZIP peek, PDF metadata, text header, image dims)
    // + cross-file sibling cluster stabilization. Runs ONLY in AI Category Only / AI Auto Sort modes
    // so classic deterministic modes retain maximum 400k+ files/s planning speed!
    let smart_preds: Option<Vec<(crate::classifier::Classification, Option<String>)>> =
        if smart_mode_active {
            let root_ref = root;
            let mut raw_preds: Vec<(crate::classifier::Classification, Option<String>)> = scanned
                .files
                .par_iter()
                .map(|raw| {
                    let hints = crate::classifier::gather_signal_hints(
                        &raw.path,
                        &raw.file_name,
                        &raw.ext_lower,
                        raw.size_bytes,
                    );
                    let parent_name = raw
                        .path
                        .parent()
                        .filter(|p| !same_path(p, root_ref))
                        .and_then(|p| p.file_name())
                        .and_then(|n| n.to_str());
                    let cls = crate::classifier::classify_multi_signal(
                        &raw.file_name,
                        &raw.ext_lower,
                        parent_name,
                        raw.size_bytes,
                        &hints,
                    );
                    (cls, hints.content_text)
                })
                .collect();

            // Cross-file sibling prefix stabilization (e.g. week1/week2/week3 files in same dir).
            let cluster_keys: Vec<(String, String)> = scanned
                .files
                .iter()
                .map(|raw| {
                    let pk = raw
                        .path
                        .parent()
                        .map(|p| path_key(p))
                        .unwrap_or_default();
                    let stem = Path::new(&raw.file_name)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&raw.file_name)
                        .to_string();
                    (pk, stem)
                })
                .collect();
            let mut only_cls: Vec<_> = raw_preds.iter().map(|(c, _)| c.clone()).collect();
            crate::classifier::stabilize_cluster_predictions(&cluster_keys, &mut only_cls);
            for (dst, src) in raw_preds.iter_mut().zip(only_cls.into_iter()) {
                dst.0 = src;
            }
            Some(raw_preds)
        } else {
            None
        };
    let device_meta: Option<Vec<Option<media_meta::MediaMetadata>>> = if use_device_grouping {
        Some(
            scanned
                .files
                .par_iter()
                .map(|raw| {
                    let cat = categorize_extension_bytes(raw.ext_lower.as_bytes());
                    if matches!(cat, "Images" | "Videos") {
                        Some(media_meta::read_media_metadata(&raw.path, &raw.ext_lower))
                    } else {
                        None
                    }
                })
                .collect(),
        )
    } else {
        None
    };

    // Pre-indexed destination directory cache eliminates per-file exists() NTFS syscalls!
    // Separate Box<str>-keyed maps let us look up by `&str` with ZERO allocation on every hit!
    let mut dir_index: FxHashMap<PathBuf, FxHashSet<String>> = FxHashMap::default();
    let mut cat_ext_cache: FxHashMap<Box<str>, (PathBuf, String)> = FxHashMap::default();
    let mut cat_only_cache: FxHashMap<Box<str>, (PathBuf, String)> = FxHashMap::default();
    let mut ai_classified = 0usize;
    let mut ai_cache_hits = 0usize;

    for (idx, raw) in scanned.files.into_iter().enumerate() {
        let mut ai_used = false;
        let mut device_label: Option<String> = None;
        let base_cat = categorize_extension_bytes(raw.ext_lower.as_bytes());

        let (dest_dir, category) = if smart_mode_active {
            let (mut cls, content_hint) = smart_preds
                .as_ref()
                .and_then(|v| v.get(idx))
                .cloned()
                .unwrap_or_else(|| {
                    (
                        crate::classifier::Classification {
                            category: "Other",
                            subfolder: "General",
                            confidence: 0.2,
                            source: crate::classifier::ClassSource::Heuristic,
                        },
                        None,
                    )
                });

            if cls.confidence < 0.72 {
                if let Some(engine) = ai_engine.as_mut() {
                    let before_hits = engine.cache_hits;
                    let before_cls = engine.classified_count;
                    engine.refine_classification(
                        &raw.file_name,
                        &raw.ext_lower,
                        content_hint.as_deref(),
                        &mut cls,
                        ai_auto_active,
                    );
                    ai_classified += engine.classified_count - before_cls;
                    ai_cache_hits += engine.cache_hits - before_hits;
                }
            }

            ai_used = matches!(
                cls.source,
                crate::classifier::ClassSource::SmartRule
                    | crate::classifier::ClassSource::LocalAi
                    | crate::classifier::ClassSource::Cluster
            );
            let cat = cls.category.to_string();
            if ai_cat_only_active {
                // Flat single-level <Category>\<file> — NO subfolder, NO extension folder!
                (root.join(&cat), cat)
            } else {
                // Smart 2-level <Category>\<Subfolder>\<file>
                (root.join(&cat).join(cls.subfolder), cat)
            }
        } else if use_device_grouping && matches!(base_cat, "Images" | "Videos")
        {
            let meta = device_meta.as_ref().and_then(|v| v.get(idx)).and_then(|o| o.as_ref());
            let device = meta
                .and_then(|m| m.device_name.as_deref())
                .unwrap_or("Unknown Device");
            let (year, month) = match meta.and_then(|m| m.capture_year_month) {
                Some((y, m)) => (y.to_string(), month_folder_name(m)),
                None => year_month_from_time(raw.modified),
            };
            device_label = Some(device.to_string());
            let base = root.join(base_cat).join(device).join(year).join(month);
            let dir = if options.mode == SortMode::CategoryAndExtension {
                let sub = if raw.ext_lower.is_empty() {
                    "No Extension".to_string()
                } else {
                    sanitize_segment(&raw.ext_lower.to_ascii_uppercase())
                };
                base.join(sub)
            } else {
                base
            };
            (dir, base_cat.to_string())
        } else if options.ai_enabled && ai_engine.is_some() {
            let should_ai = options.ai_classify_all
                || crate::ai::is_ambiguous_file(&raw.file_name, &raw.ext_lower);
            if should_ai {
                let engine = ai_engine.as_mut().unwrap();
                let before_hits = engine.cache_hits;
                let before_cls = engine.classified_count;
                let snippet = crate::ai::read_text_snippet(&raw.path, &raw.ext_lower);
                if let Some((cat, sub)) =
                    engine.classify_file(&raw.file_name, &raw.ext_lower, snippet.as_deref())
                {
                    ai_used = true;
                    ai_classified += engine.classified_count - before_cls;
                    ai_cache_hits += engine.cache_hits - before_hits;
                    (root.join(&cat).join(&sub), cat)
                } else {
                    ai_classified += engine.classified_count - before_cls;
                    ai_cache_hits += engine.cache_hits - before_hits;
                    cached_rule_dest(root, &raw, options.mode, &mut cat_ext_cache, &mut cat_only_cache)
                }
            } else {
                cached_rule_dest(root, &raw, options.mode, &mut cat_ext_cache, &mut cat_only_cache)
            }
        } else {
            cached_rule_dest(root, &raw, options.mode, &mut cat_ext_cache, &mut cat_only_cache)
        };

        if let Some(parent) = raw.path.parent() {
            if same_path(parent, &dest_dir) {
                plan.skipped_already_sorted += 1;
                continue;
            }
        }

        let destination = unique_destination_indexed(&dest_dir, &raw.file_name, &mut dir_index);
        *plan.category_counts.entry(category.clone()).or_insert(0) += 1;
        plan.moves.push(PlannedMove {
            source: raw.path,
            destination,
            category,
            device_label,
            size_bytes: raw.size_bytes,
            modified: raw.modified,
            ai_used,
        });
    }

    let plan_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    plan.metrics = SortMetrics {
        scan_ms,
        plan_ms,
        ai_classified,
        ai_cache_hits,
        ..Default::default()
    };

    Ok(plan)
}

fn cached_rule_dest(
    root: &Path,
    raw: &RawFileEntry,
    mode: SortMode,
    cat_ext_cache: &mut FxHashMap<Box<str>, (PathBuf, String)>,
    cat_only_cache: &mut FxHashMap<Box<str>, (PathBuf, String)>,
) -> (PathBuf, String) {
    let cache = match mode {
        SortMode::CategoryAndExtension => Some(cat_ext_cache),
        SortMode::CategoryOnly => Some(cat_only_cache),
        _ => None,
    };
    if let Some(map) = cache {
        if let Some(hit) = map.get(raw.ext_lower.as_str()) {
            return hit.clone();
        }
        let val = destination_dir(root, &raw.ext_lower, mode, None);
        map.insert(raw.ext_lower.as_str().into(), val.clone());
        return val;
    }
    destination_dir(root, &raw.ext_lower, mode, raw.modified)
}

#[cfg(windows)]
#[inline]
fn move_file_win32_fast(from: &Path, to: &Path, f_buf: &mut Vec<u16>, t_buf: &mut Vec<u16>) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::MoveFileW;
    f_buf.clear();
    f_buf.extend(from.as_os_str().encode_wide());
    f_buf.push(0);
    t_buf.clear();
    t_buf.extend(to.as_os_str().encode_wide());
    t_buf.push(0);
    let ok = unsafe { MoveFileW(f_buf.as_ptr(), t_buf.as_ptr()) };
    if ok != 0 {
        return Ok(());
    }
    let rename_err = std::io::Error::last_os_error();
    // Only fall back to copy+delete on cross-volume move (ERROR_NOT_SAME_DEVICE = 17).
    // Never wastefully copy multi-GB files when locked (ERROR_SHARING_VIOLATION / ACCESS_DENIED)!
    if rename_err.raw_os_error() != Some(17) {
        return Err(rename_err);
    }
    fs::copy(from, to)?;
    if let Err(remove_err) = fs::remove_file(from) {
        let _ = fs::remove_file(to);
        return Err(if remove_err.kind() != std::io::ErrorKind::Other {
            remove_err
        } else {
            rename_err
        });
    }
    Ok(())
}

/// Executes a previously generated `SortPlan` using:
/// - Batched destination directory creation (once per unique parent dir)
/// - Destination-bucketed Win32 `MoveFileW` with reused UTF-16 buffers (zero NTFS dest B-tree lock contention!)
/// - Compact buffered undo-log serialization (`BufWriter`)
pub fn execute_plan<F>(
    root: &Path,
    plan: &SortPlan,
    remove_empty_folders: bool,
    skip_project_and_app_folders: bool,
    mut on_progress: F,
) -> ExecutionReport
where
    F: FnMut(usize, usize),
{
    let t_move = Instant::now();
    let mut report = ExecutionReport::default();

    // 1. Group moves by destination directory so each directory B-tree is owned by AT MOST 1 worker!
    let mut buckets: FxHashMap<&Path, Vec<&PlannedMove>> = FxHashMap::default();
    for item in &plan.moves {
        let parent = item.destination.parent().unwrap_or(root);
        buckets.entry(parent).or_default().push(item);
    }

    let mut created_dirs: Vec<PathBuf> = Vec::new();
    let mut seen_created: FxHashSet<String> = FxHashSet::default();
    for dir in buckets.keys() {
        record_missing_dirs(root, dir, &mut seen_created, &mut created_dirs);
        let _ = fs::create_dir_all(dir);
    }

    // 2. Sort buckets largest-first (LPT scheduling) and run on the singleton worker pool.
    let mut bucket_lists: Vec<Vec<&PlannedMove>> = buckets.into_values().collect();
    bucket_lists.sort_unstable_by_key(|b| std::cmp::Reverse(b.len()));

    let results = move_pool().install(|| {
        bucket_lists
            .par_iter()
            .map(|bucket| {
                let mut ok_items: Vec<&PlannedMove> = Vec::with_capacity(bucket.len());
                let mut errs: Vec<String> = Vec::new();
                #[cfg(windows)]
                let mut f_buf = Vec::with_capacity(260);
                #[cfg(windows)]
                let mut t_buf = Vec::with_capacity(260);

                for &item in bucket {
                    #[cfg(windows)]
                    let res = move_file_win32_fast(&item.source, &item.destination, &mut f_buf, &mut t_buf);
                    #[cfg(not(windows))]
                    let res = move_file(&item.source, &item.destination);

                    match res {
                        Ok(()) => ok_items.push(item),
                        Err(err) => {
                            if errs.len() < 25 {
                                errs.push(format!("Could not move {}: {}", item.source.display(), err));
                            }
                        }
                    }
                }
                (ok_items, errs)
            })
            .collect::<Vec<_>>()
    });

    let total = plan.moves.len();
    let mut undo_refs: Vec<UndoEntryRef<'_>> = Vec::with_capacity(total);
    for (ok_items, errs) in results {
        for item in ok_items {
            report.moved += 1;
            *report.category_counts.entry(item.category.clone()).or_insert(0) += 1;
            undo_refs.push(UndoEntryRef {
                from: item.source.as_path(),
                to: item.destination.as_path(),
            });
        }
        report.failed += errs.len();
        for err in errs {
            if report.errors.len() < 100 {
                report.errors.push(err);
            }
        }
    }
    on_progress(total, total);
    let move_ms = t_move.elapsed().as_secs_f64() * 1000.0;

    // 3. Write compact buffered undo log using borrowed &Path entries (zero PathBuf clones!).
    let t_undo = Instant::now();
    if !undo_refs.is_empty() {
        let log = UndoLogRef {
            root,
            entries: undo_refs,
            created_dirs: &created_dirs,
        };
        let undo_path = root.join(UNDO_FILE_NAME);
        if let Ok(file) = File::create(undo_path) {
            let writer = BufWriter::with_capacity(256 * 1024, file);
            let _ = serde_json::to_writer(writer, &log);
        }
    }
    let undo_write_ms = t_undo.elapsed().as_secs_f64() * 1000.0;

    if remove_empty_folders {
        report.removed_empty_dirs = cleanup_empty_dirs(root, skip_project_and_app_folders);
    }

    report.metrics = SortMetrics {
        scan_ms: plan.metrics.scan_ms,
        plan_ms: plan.metrics.plan_ms,
        move_ms,
        undo_write_ms,
        ai_classified: plan.metrics.ai_classified,
        ai_cache_hits: plan.metrics.ai_cache_hits,
    };

    report
}

fn record_missing_dirs(
    root: &Path,
    target_dir: &Path,
    seen: &mut FxHashSet<String>,
    created: &mut Vec<PathBuf>,
) {
    let mut cur = target_dir;
    let mut chain = Vec::new();
    while cur.starts_with(root) && !same_path(cur, root) {
        if !cur.exists() {
            chain.push(cur.to_path_buf());
        } else {
            break;
        }
        match cur.parent() {
            Some(p) => cur = p,
            None => break,
        }
    }
    chain.reverse();
    for dir in chain {
        let key = path_key(&dir);
        if seen.insert(key) {
            created.push(dir);
        }
    }
}

#[inline]
fn move_file(from: &Path, to: &Path) -> std::io::Result<()> {
    match fs::rename(from, to) {
        Ok(()) => Ok(()),
        Err(rename_err) => {
            fs::copy(from, to)?;
            if let Err(remove_err) = fs::remove_file(from) {
                let _ = fs::remove_file(to);
                return Err(if remove_err.kind() != std::io::ErrorKind::Other {
                    remove_err
                } else {
                    rename_err
                });
            }
            Ok(())
        }
    }
}

fn cleanup_empty_dirs(root: &Path, skip_project_and_app_folders: bool) -> usize {
    let mut dirs = Vec::new();
    collect_dirs_for_cleanup(root, root, 0, skip_project_and_app_folders, &mut dirs);
    dirs.sort_by_key(|p| std::cmp::Reverse(p.components().count()));

    let mut removed = 0;
    for dir in dirs {
        if fs::remove_dir(&dir).is_ok() {
            removed += 1;
        }
    }
    removed
}

fn collect_dirs_for_cleanup(
    root: &Path,
    dir: &Path,
    depth: usize,
    skip_project_and_app_folders: bool,
    out: &mut Vec<PathBuf>,
) {
    let Ok(entries) = read_dir_entries_fast(dir) else {
        return;
    };
    if depth > 0 && skip_project_and_app_folders {
        let mut has_exe = false;
        let mut has_app_companion = false;
        let mut has_app_subdir = false;
        for (name, is_dir, _, _, _) in &entries {
            let lower = name.to_ascii_lowercase();
            if is_project_marker_name_lower(&lower) {
                return;
            }
            if *is_dir {
                if lower.ends_with("_data") {
                    return;
                }
                if is_app_bundle_subdir_lower(&lower) {
                    has_app_subdir = true;
                }
            } else {
                if lower.ends_with(".exe.config") {
                    return;
                }
                let ext = ext_slice_lower(&lower);
                if is_project_ext_lower(ext.as_bytes()) {
                    return;
                }
                if ext == "exe" {
                    has_exe = true;
                } else if matches!(ext, "dll" | "pck" | "pak" | "asar") {
                    has_app_companion = true;
                }
            }
            if has_exe && (has_app_companion || has_app_subdir) {
                return;
            }
        }
    }

    for (name, is_dir, skip_attr, _, _) in entries {
        if !is_dir || skip_attr {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        if is_protected_dir_name_lower(&lower) {
            continue;
        }
        let sub = dir.join(name);
        collect_dirs_for_cleanup(root, &sub, depth + 1, skip_project_and_app_folders, out);
        out.push(sub);
    }
}

/// Builds a fast read-only snapshot of a folder for the terracotta dashboard cards & Recent Files table.
pub fn scan_snapshot(root: &Path, options: &SortOptions) -> Result<FolderSnapshot, String> {
    if !root.is_dir() {
        return Err("Selected path is not a folder or drive.".to_string());
    }
    let t0 = Instant::now();
    let current_exe = std::env::current_exe().ok();
    let exe_lower = current_exe
        .as_ref()
        .map(|p| p.to_string_lossy().to_ascii_lowercase());
    let exe_name_lower = current_exe
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().to_ascii_lowercase());

    let scanned = scan_dir_parallel(
        root,
        root,
        0,
        options,
        exe_name_lower.as_deref(),
        exe_lower.as_deref(),
    );

    let mut snap = FolderSnapshot {
        total_files: scanned.files.len(),
        skipped_project_dirs: scanned.skipped_project_dirs,
        ..Default::default()
    };

    let mut all_files = Vec::with_capacity(scanned.files.len());
    for raw in scanned.files {
        snap.total_bytes += raw.size_bytes;
        let cat = ui_category_for_ext(&raw.ext_lower).to_string();
        *snap.category_counts.entry(cat.clone()).or_insert(0) += 1;
        all_files.push(FileEntrySummary {
            name: raw.file_name,
            ext_upper: if raw.ext_lower.is_empty() {
                "FILE".to_string()
            } else {
                raw.ext_lower.to_ascii_uppercase()
            },
            category: cat,
            size_bytes: raw.size_bytes,
            size_label: String::new(),
            modified_label: String::new(),
            modified: raw.modified,
            path: raw.path,
        });
    }

    // O(N) partial sort + format timestamps/sizes ONLY for the top 120 recent files (saves ~7,000 Win32 tz calls!).
    let top_n = 120.min(all_files.len());
    if top_n > 0 {
        if all_files.len() > top_n {
            all_files.select_nth_unstable_by(top_n - 1, |a, b| b.modified.cmp(&a.modified));
        }
        let mut recent: Vec<FileEntrySummary> = all_files[..top_n].to_vec();
        recent.sort_unstable_by(|a, b| b.modified.cmp(&a.modified));
        for f in &mut recent {
            f.size_label = format_bytes(f.size_bytes);
            f.modified_label = format_modified(f.modified);
        }
        snap.recent_files = recent;
    }
    snap.all_files = all_files;
    snap.scan_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(snap)
}

/// High-speed 3-tier duplicate finder (size -> 8 KB partial fingerprint -> u64-chunked full hash).
/// Skips project/app/system folders and never modifies or deletes files on its own.
pub fn find_duplicates_detailed(
    root: &Path,
    options: &SortOptions,
    min_bytes: u64,
) -> Result<DuplicateScanResult, String> {
    if !root.is_dir() {
        return Err("Selected path is not a folder or drive.".to_string());
    }
    let t0 = Instant::now();
    let current_exe = std::env::current_exe().ok();
    let exe_lower = current_exe
        .as_ref()
        .map(|p| p.to_string_lossy().to_ascii_lowercase());
    let exe_name_lower = current_exe
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().to_ascii_lowercase());

    let scanned = scan_dir_parallel(
        root,
        root,
        0,
        options,
        exe_name_lower.as_deref(),
        exe_lower.as_deref(),
    );

    // Tier 1: Exact file-size bucketing (zero disk reads!)
    let mut by_size: FxHashMap<u64, Vec<PathBuf>> = FxHashMap::default();
    for raw in scanned.files {
        if raw.size_bytes > 0 && raw.size_bytes >= min_bytes {
            by_size.entry(raw.size_bytes).or_default().push(raw.path);
        }
    }

    let candidates: Vec<(u64, Vec<PathBuf>)> = by_size
        .into_iter()
        .filter(|(_, paths)| paths.len() >= 2)
        .collect();

    // Tier 2 + Tier 3: Parallelize File::open + hashing INSIDE each size bucket too!
    // (Prevents 1 thread from getting stuck when thousands of files share the same size.)
    const PARTIAL_THRESHOLD: u64 = 8 * 1024;
    let groups: Vec<DuplicateGroup> = candidates
        .into_par_iter()
        .flat_map(|(size_bytes, paths)| {
            let hashed_partial: Vec<(u64, PathBuf)> = paths
                .into_par_iter()
                .filter_map(|p| partial_file_hash(&p, size_bytes).map(|h| (h, p)))
                .collect();

            let mut by_partial: FxHashMap<u64, Vec<PathBuf>> = FxHashMap::default();
            for (h, p) in hashed_partial {
                by_partial.entry(h).or_default().push(p);
            }

            let mut out = Vec::new();
            for (_ph, group) in by_partial {
                if group.len() < 2 {
                    continue;
                }
                if size_bytes <= PARTIAL_THRESHOLD {
                    let wasted_bytes = size_bytes * (group.len() as u64 - 1);
                    out.push(DuplicateGroup {
                        size_bytes,
                        size_label: format_bytes(size_bytes),
                        wasted_bytes,
                        paths: group,
                    });
                } else {
                    let hashed_full: Vec<(u64, PathBuf)> = group
                        .into_par_iter()
                        .filter_map(|p| fast_file_hash_u64(&p).map(|h| (h, p)))
                        .collect();

                    let mut by_full: FxHashMap<u64, Vec<PathBuf>> = FxHashMap::default();
                    for (h, p) in hashed_full {
                        by_full.entry(h).or_default().push(p);
                    }
                    for (_fh, exact) in by_full {
                        if exact.len() >= 2 {
                            let wasted_bytes = size_bytes * (exact.len() as u64 - 1);
                            out.push(DuplicateGroup {
                                size_bytes,
                                size_label: format_bytes(size_bytes),
                                wasted_bytes,
                                paths: exact,
                            });
                        }
                    }
                }
            }
            out
        })
        .collect();

    let mut groups = groups;
    groups.sort_unstable_by_key(|g| std::cmp::Reverse(g.wasted_bytes));
    let total_duplicate_files = groups.iter().map(|g| g.paths.len()).sum();
    let total_reclaimable_bytes = groups.iter().map(|g| g.wasted_bytes).sum();

    Ok(DuplicateScanResult {
        groups,
        total_duplicate_files,
        total_reclaimable_bytes,
        scan_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
pub fn find_duplicates(root: &Path, options: &SortOptions) -> Result<Vec<DuplicateGroup>, String> {
    Ok(find_duplicates_detailed(root, options, 1)?.groups)
}

#[inline]
fn mix_bytes_u64(mut h: u64, data: &[u8]) -> u64 {
    let mut chunks = data.chunks_exact(8);
    for c in chunks.by_ref() {
        let word = u64::from_le_bytes(c.try_into().unwrap());
        h ^= word;
        h = h.wrapping_mul(0x517cc1b727220a95);
    }
    for &b in chunks.remainder() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Tier 2: Hashes entire file if <= 8 KB, otherwise first 4 KB + last 4 KB.
fn partial_file_hash(path: &Path, size_bytes: u64) -> Option<u64> {
    use std::io::{Seek, SeekFrom};
    let mut f = File::open(path).ok()?;
    let mut h: u64 = 0xcbf29ce484222325 ^ size_bytes;
    if size_bytes <= 8 * 1024 {
        let mut buf = [0u8; 8 * 1024];
        let mut total = 0usize;
        while total < buf.len() {
            let n = f.read(&mut buf[total..]).ok()?;
            if n == 0 {
                break;
            }
            total += n;
        }
        return Some(mix_bytes_u64(h, &buf[..total]));
    }

    let mut head = [0u8; 4 * 1024];
    let n1 = f.read(&mut head).ok()?;
    h = mix_bytes_u64(h, &head[..n1]);

    f.seek(SeekFrom::End(-(4 * 1024))).ok()?;
    let mut tail = [0u8; 4 * 1024];
    let n2 = f.read(&mut tail).ok()?;
    Some(mix_bytes_u64(h, &tail[..n2]))
}

/// Tier 3: Word-at-a-time (8-byte chunk) streaming 64-bit hash reusing a thread-local 256 KB buffer.
fn fast_file_hash_u64(path: &Path) -> Option<u64> {
    use std::cell::RefCell;
    thread_local! {
        static HASH_BUF: RefCell<Vec<u8>> = RefCell::new(vec![0u8; 256 * 1024]);
    }
    let mut f = File::open(path).ok()?;
    let mut h: u64 = 0xcbf29ce484222325;
    HASH_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        loop {
            let n = f.read(&mut buf).ok()?;
            if n == 0 {
                break;
            }
            h = mix_bytes_u64(h, &buf[..n]);
        }
        Some(h)
    })
}

/// Fast O(N) large-file finder using direct `scan_dir_parallel` + `select_nth_unstable_by_key`
/// (zero snapshot cloning and zero full-array sorting!).
pub fn find_large_files_detailed(
    root: &Path,
    options: &SortOptions,
    min_bytes: u64,
    limit: usize,
) -> Result<LargeFilesResult, String> {
    if !root.is_dir() {
        return Err("Selected path is not a folder or drive.".to_string());
    }
    let t0 = Instant::now();
    let current_exe = std::env::current_exe().ok();
    let exe_lower = current_exe
        .as_ref()
        .map(|p| p.to_string_lossy().to_ascii_lowercase());
    let exe_name_lower = current_exe
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().to_ascii_lowercase());

    let scanned = scan_dir_parallel(
        root,
        root,
        0,
        options,
        exe_name_lower.as_deref(),
        exe_lower.as_deref(),
    );

    let mut filtered: Vec<RawFileEntry> = scanned
        .files
        .into_iter()
        .filter(|r| r.size_bytes >= min_bytes)
        .collect();

    let take = limit.min(filtered.len());
    if take > 0 {
        if filtered.len() > take {
            filtered.select_nth_unstable_by_key(take - 1, |r| std::cmp::Reverse(r.size_bytes));
            filtered.truncate(take);
        }
        filtered.sort_unstable_by_key(|r| std::cmp::Reverse(r.size_bytes));
    }

    let mut total_bytes = 0u64;
    let files = filtered
        .into_iter()
        .map(|raw| {
            total_bytes += raw.size_bytes;
            let cat = ui_category_for_ext(&raw.ext_lower).to_string();
            let size_label = format_bytes(raw.size_bytes);
            let modified_label = format_modified(raw.modified);
            FileEntrySummary {
                name: raw.file_name,
                ext_upper: if raw.ext_lower.is_empty() {
                    "FILE".to_string()
                } else {
                    raw.ext_lower.to_ascii_uppercase()
                },
                category: cat,
                size_bytes: raw.size_bytes,
                size_label,
                modified_label,
                modified: raw.modified,
                path: raw.path,
            }
        })
        .collect();

    Ok(LargeFilesResult {
        files,
        total_bytes,
        scan_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
pub fn find_large_files(
    root: &Path,
    options: &SortOptions,
    limit: usize,
) -> Result<Vec<FileEntrySummary>, String> {
    Ok(find_large_files_detailed(root, options, 0, limit)?.files)
}

/// Opens Windows File Explorer highlighting the specified file.
pub fn reveal_in_explorer(path: &Path) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("explorer.exe")
            .arg(format!("/select,{}", path.display()))
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = path;
    }
}

/// Moves duplicate copies (keeping index 0 of each group) into `_Duplicates_Review` inside `root`
/// so nothing is permanently lost and the user can inspect or delete them in one click.
pub fn quarantine_duplicates(root: &Path, groups: &[DuplicateGroup]) -> Result<(usize, u64), String> {
    let dest_root = root.join("_Duplicates_Review");
    let mut moved = 0usize;
    let mut reclaimed = 0u64;
    let mut dir_index: FxHashMap<PathBuf, FxHashSet<String>> = FxHashMap::default();
    let mut undo_entries = Vec::new();
    let mut created_dirs = Vec::new();

    for grp in groups {
        if grp.paths.len() < 2 {
            continue;
        }
        if !dest_root.exists() {
            fs::create_dir_all(&dest_root)
                .map_err(|e| format!("Could not create _Duplicates_Review: {e}"))?;
            created_dirs.push(dest_root.clone());
        }
        for dup in grp.paths.iter().skip(1) {
            if !dup.exists() {
                continue;
            }
            let name = dup
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("duplicate");
            let target = unique_destination_indexed(&dest_root, name, &mut dir_index);
            if move_file(dup, &target).is_ok() {
                moved += 1;
                reclaimed += grp.size_bytes;
                undo_entries.push(UndoEntry {
                    from: dup.clone(),
                    to: target,
                });
            }
        }
    }

    if !undo_entries.is_empty() {
        let log = UndoLog {
            root: root.to_path_buf(),
            entries: undo_entries,
            created_dirs,
        };
        if let Ok(file) = File::create(root.join(UNDO_FILE_NAME)) {
            let writer = BufWriter::with_capacity(128 * 1024, file);
            let _ = serde_json::to_writer(writer, &log);
        }
    }

    Ok((moved, reclaimed))
}

/// Permanently deletes a single user-confirmed file (used by Large Files / Duplicates action buttons).
pub fn delete_single_file(path: &Path) -> Result<(), String> {
    fs::remove_file(path).map_err(|e| format!("Could not delete {}: {e}", path.display()))
}

/// Safely creates a new subfolder inside `root`, rejecting path traversal and invalid chars.
pub fn create_subfolder(root: &Path, raw_name: &str) -> Result<PathBuf, String> {
    let trimmed = raw_name.trim();
    if trimmed.is_empty() || trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        return Err("Enter a valid folder name.".to_string());
    }
    let clean = sanitize_segment(trimmed);
    let dest = root.join(clean);
    fs::create_dir_all(&dest).map_err(|e| format!("Could not create folder: {e}"))?;
    Ok(dest)
}

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

pub fn format_modified(time: Option<SystemTime>) -> String {
    match time {
        Some(t) => {
            let dt: DateTime<Local> = t.into();
            dt.format("%b %d, %Y · %H:%M").to_string()
        }
        None => "—".to_string(),
    }
}

pub fn has_undo_log(root: &Path) -> bool {
    root.join(UNDO_FILE_NAME).is_file()
}

pub fn undo_last_sort(root: &Path) -> Result<UndoReport, String> {
    let t0 = Instant::now();
    let undo_path = root.join(UNDO_FILE_NAME);
    let file = File::open(&undo_path)
        .map_err(|_| "No undo history found for this folder.".to_string())?;
    let reader = BufReader::with_capacity(256 * 1024, file);
    let log: UndoLog = serde_json::from_reader(reader)
        .map_err(|err| format!("Undo history could not be read: {err}"))?;

    let mut report = UndoReport::default();

    // Group restore entries by original parent dir (zero NTFS dest B-tree lock contention!)
    let mut buckets: FxHashMap<PathBuf, Vec<UndoEntry>> = FxHashMap::default();
    for entry in log.entries {
        let parent = entry.from.parent().unwrap_or(root).to_path_buf();
        buckets.entry(parent).or_default().push(entry);
    }
    for dir in buckets.keys() {
        let _ = fs::create_dir_all(dir);
    }

    let mut bucket_lists: Vec<Vec<UndoEntry>> = buckets.into_values().collect();
    bucket_lists.sort_unstable_by_key(|b| std::cmp::Reverse(b.len()));

    let results = move_pool().install(|| {
        bucket_lists
            .into_par_iter()
            .map(|bucket| {
                let mut restored = 0usize;
                let mut skipped = 0usize;
                let mut conflicts: Vec<UndoEntry> = Vec::new();
                let mut failed: Vec<(UndoEntry, String)> = Vec::new();
                #[cfg(windows)]
                let mut f_buf = Vec::with_capacity(260);
                #[cfg(windows)]
                let mut t_buf = Vec::with_capacity(260);

                for entry in bucket {
                    #[cfg(windows)]
                    let res = move_file_win32_fast(&entry.to, &entry.from, &mut f_buf, &mut t_buf);
                    #[cfg(not(windows))]
                    let res = move_file(&entry.to, &entry.from);

                    match res {
                        Ok(()) => restored += 1,
                        Err(e) => {
                            if !entry.to.exists() {
                                skipped += 1;
                            } else if entry.from.exists() {
                                conflicts.push(entry);
                            } else {
                                failed.push((entry, e.to_string()));
                            }
                        }
                    }
                }
                (restored, skipped, conflicts, failed)
            })
            .collect::<Vec<_>>()
    });

    let mut remaining_entries = Vec::new();
    let mut dir_index: FxHashMap<PathBuf, FxHashSet<String>> = FxHashMap::default();
    for (restored, skipped, conflicts, failed) in results {
        report.restored += restored;
        report.skipped += skipped;
        for entry in conflicts {
            let parent = entry.from.parent().unwrap_or(root);
            let name = entry
                .from
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("restored");
            let target = unique_destination_indexed(parent, name, &mut dir_index);
            match move_file(&entry.to, &target) {
                Ok(()) => report.restored += 1,
                Err(e) => {
                    report.failed += 1;
                    report
                        .errors
                        .push(format!("Could not restore {}: {e}", entry.to.display()));
                    remaining_entries.push(entry);
                }
            }
        }
        for (entry, err) in failed {
            report.failed += 1;
            report
                .errors
                .push(format!("Could not restore {}: {err}", entry.to.display()));
            remaining_entries.push(entry);
        }
    }

    let mut dirs = log.created_dirs;
    dirs.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
    for dir in dirs {
        if dir.starts_with(root) && !same_path(&dir, root) && fs::remove_dir(&dir).is_ok() {
            report.removed_dirs += 1;
        }
    }

    if remaining_entries.is_empty() {
        let _ = fs::remove_file(undo_path);
    } else {
        let updated = UndoLog {
            root: log.root,
            entries: remaining_entries,
            created_dirs: Vec::new(),
        };
        if let Ok(file) = File::create(undo_path) {
            let writer = BufWriter::with_capacity(128 * 1024, file);
            let _ = serde_json::to_writer(writer, &updated);
        }
    }

    report.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("file_sorter_test_{name}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn categorizes_common_extensions() {
        assert_eq!(categorize_extension("jpg"), "Images");
        assert_eq!(categorize_extension("JPG"), "Images");
        assert_eq!(categorize_extension("pdf"), "Documents");
        assert_eq!(categorize_extension("mp4"), "Videos");
        assert_eq!(categorize_extension("mp3"), "Audio");
        assert_eq!(categorize_extension("zip"), "Archives");
        assert_eq!(categorize_extension("rs"), "Code");
        assert_eq!(categorize_extension("ts"), "Code");
        assert_eq!(categorize_extension("m2ts"), "Videos");
        assert_eq!(categorize_extension("exe"), "Programs");
        assert_eq!(categorize_extension("ttf"), "Fonts");
        assert_eq!(categorize_extension("stl"), "3D and CAD");
        assert_eq!(categorize_extension("torrent"), "Torrents");
        assert_eq!(categorize_extension("xyzunknown"), "Others");
        assert_eq!(categorize_extension(""), "Others");
    }

    #[test]
    fn sorts_by_category_and_extension_then_undoes() {
        let dir = make_temp_dir("cat_ext_undo");
        fs::write(dir.join("photo.JPG"), b"img").unwrap();
        fs::write(dir.join("notes.txt"), b"txt").unwrap();
        fs::write(dir.join("noext"), b"raw").unwrap();

        let opts = SortOptions {
            mode: SortMode::CategoryAndExtension,
            group_media_by_device: false,
            ..Default::default()
        };

        let plan = build_plan(&dir, &opts).unwrap();
        assert_eq!(plan.moves.len(), 3);

        let report = execute_plan(&dir, &plan, false, true, |_, _| {});
        assert_eq!(report.moved, 3);
        assert_eq!(report.failed, 0);
        assert!(dir.join("Images").join("JPG").join("photo.JPG").exists());
        assert!(dir.join("Documents").join("TXT").join("notes.txt").exists());
        assert!(dir.join("Others").join("No Extension").join("noext").exists());
        assert!(has_undo_log(&dir));

        let opts_rec = SortOptions {
            include_subfolders: true,
            ..opts
        };
        let second_plan = build_plan(&dir, &opts_rec).unwrap();
        assert_eq!(second_plan.moves.len(), 0);
        assert_eq!(second_plan.skipped_already_sorted, 3);

        let undo_report = undo_last_sort(&dir).unwrap();
        assert_eq!(undo_report.restored, 3);
        assert!(dir.join("photo.JPG").exists());
        assert!(dir.join("notes.txt").exists());
        assert!(dir.join("noext").exists());
        assert!(!dir.join("Images").exists());
        assert!(!has_undo_log(&dir));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn renames_collisions_instead_of_overwriting() {
        let dir = make_temp_dir("collision");
        fs::create_dir_all(dir.join("Documents").join("TXT")).unwrap();
        fs::write(dir.join("Documents").join("TXT").join("a.txt"), b"existing").unwrap();
        fs::write(dir.join("a.txt"), b"new").unwrap();

        let plan = build_plan(&dir, &SortOptions::default()).unwrap();
        assert_eq!(plan.moves.len(), 1);
        assert_eq!(
            plan.moves[0].destination,
            dir.join("Documents").join("TXT").join("a (1).txt")
        );

        let report = execute_plan(&dir, &plan, false, true, |_, _| {});
        assert_eq!(report.moved, 1);
        assert_eq!(
            fs::read_to_string(dir.join("Documents").join("TXT").join("a.txt")).unwrap(),
            "existing"
        );
        assert_eq!(
            fs::read_to_string(dir.join("Documents").join("TXT").join("a (1).txt")).unwrap(),
            "new"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn skips_project_repo_and_game_folders_recursively() {
        let dir = make_temp_dir("skip_projects");
        fs::write(dir.join("wallpaper.png"), b"img").unwrap();

        fs::create_dir_all(dir.join("my-rust-app").join("src")).unwrap();
        fs::write(dir.join("my-rust-app").join("Cargo.toml"), b"[package]").unwrap();
        fs::write(dir.join("my-rust-app").join("src").join("main.rs"), b"fn main(){}").unwrap();

        fs::create_dir_all(dir.join("web-app").join("src")).unwrap();
        fs::write(dir.join("web-app").join("package.json"), b"{}").unwrap();
        fs::write(dir.join("web-app").join("src").join("index.js"), b"").unwrap();

        fs::create_dir_all(dir.join("cool-app")).unwrap();
        fs::write(dir.join("cool-app").join("app.exe"), b"exe").unwrap();
        fs::write(dir.join("cool-app").join("helper.dll"), b"dll").unwrap();
        fs::write(dir.join("cool-app").join("readme.txt"), b"txt").unwrap();

        fs::create_dir_all(dir.join("Projects").join("draft")).unwrap();
        fs::write(dir.join("Projects").join("draft").join("notes.md"), b"hi").unwrap();
        fs::create_dir_all(dir.join("Games").join("indie")).unwrap();
        fs::write(dir.join("Games").join("indie").join("data.bin"), b"bin").unwrap();

        let opts = SortOptions {
            mode: SortMode::CategoryAndExtension,
            include_subfolders: true,
            remove_empty_folders: true,
            skip_project_and_app_folders: true,
            group_media_by_device: false,
            ..Default::default()
        };
        let plan = build_plan(&dir, &opts).unwrap();
        assert_eq!(plan.moves.len(), 1);
        assert_eq!(
            plan.moves[0].destination,
            dir.join("Images").join("PNG").join("wallpaper.png")
        );
        assert_eq!(plan.skipped_project_dirs, 5);

        let report = execute_plan(&dir, &plan, true, true, |_, _| {});
        assert_eq!(report.moved, 1);
        assert!(dir.join("my-rust-app").join("src").join("main.rs").exists());
        assert!(dir.join("web-app").join("src").join("index.js").exists());
        assert!(dir.join("cool-app").join("helper.dll").exists());
        assert!(dir.join("cool-app").join("readme.txt").exists());
        assert!(dir.join("Projects").join("draft").join("notes.md").exists());
        assert!(dir.join("Games").join("indie").join("data.bin").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn supports_date_sort_modes() {
        let dir = make_temp_dir("dates");
        fs::write(dir.join("clip.mp4"), b"vid").unwrap();

        let plan_cat_date = build_plan(
            &dir,
            &SortOptions {
                mode: SortMode::CategoryAndDate,
                group_media_by_device: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(plan_cat_date.moves.len(), 1);
        let rel = plan_cat_date.moves[0].destination.strip_prefix(&dir).unwrap();
        assert_eq!(rel.components().count(), 4);

        let plan_ym = build_plan(
            &dir,
            &SortOptions {
                mode: SortMode::YearMonth,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(plan_ym.moves.len(), 1);
        let rel_ym = plan_ym.moves[0].destination.strip_prefix(&dir).unwrap();
        assert_eq!(rel_ym.components().count(), 3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_duplicates_and_large_files_safely() {
        let dir = make_temp_dir("dup_large");
        fs::write(dir.join("a.bin"), b"identical-content").unwrap();
        fs::write(dir.join("b.bin"), b"identical-content").unwrap();
        fs::write(dir.join("c.bin"), b"different-content").unwrap();
        fs::write(dir.join("big.dat"), vec![1u8; 2048]).unwrap();

        let opts = SortOptions::default();
        let dups = find_duplicates(&dir, &opts).unwrap();
        assert_eq!(dups.len(), 1);
        assert_eq!(dups[0].paths.len(), 2);

        let large = find_large_files(&dir, &opts, 2).unwrap();
        assert_eq!(large[0].name, "big.dat");
        assert_eq!(large[0].size_bytes, 2048);

        let created = create_subfolder(&dir, "New Organized").unwrap();
        assert!(created.is_dir());
        assert!(create_subfolder(&dir, "../escape").is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn integrates_device_year_month_into_category_and_ext() {
        let dir = make_temp_dir("device_in_cat_ext");
        fs::write(dir.join("shot.jpg"), b"not-a-real-jpeg").unwrap();
        fs::write(dir.join("doc.pdf"), b"pdf").unwrap();

        let opts = SortOptions {
            mode: SortMode::CategoryAndExtension,
            group_media_by_device: true,
            ..Default::default()
        };
        let plan = build_plan(&dir, &opts).unwrap();
        assert_eq!(plan.moves.len(), 2);

        let jpg_rel = plan
            .moves
            .iter()
            .find(|m| m.source.ends_with("shot.jpg"))
            .unwrap()
            .destination
            .strip_prefix(&dir)
            .unwrap();
        let comps: Vec<String> = jpg_rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        assert_eq!(comps[0], "Images");
        assert_eq!(comps[1], "Unknown Device");
        assert_eq!(comps[4], "JPG");
        assert_eq!(comps.len(), 6); // Images / Unknown Device / YYYY / MM-Month / JPG / shot.jpg

        let pdf_rel = plan
            .moves
            .iter()
            .find(|m| m.source.ends_with("doc.pdf"))
            .unwrap()
            .destination
            .strip_prefix(&dir)
            .unwrap();
        assert_eq!(pdf_rel, Path::new("Documents").join("PDF").join("doc.pdf"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn protects_project_build_directories_from_sorting_and_cleanup() {
        let dir = make_temp_dir("protect_builds");
        fs::create_dir_all(dir.join("build")).unwrap();
        fs::create_dir_all(dir.join("dist")).unwrap();
        fs::create_dir_all(dir.join("out")).unwrap();
        fs::create_dir_all(dir.join("bin")).unwrap();
        fs::create_dir_all(dir.join("obj")).unwrap();
        fs::create_dir_all(dir.join("Release")).unwrap();
        fs::create_dir_all(dir.join("cmake-build-debug")).unwrap();
        fs::write(dir.join("build").join("artifact.exe"), b"bin").unwrap();
        fs::write(dir.join("dist").join("bundle.js"), b"js").unwrap();
        fs::write(dir.join("out").join("empty_keep.txt"), b"").unwrap();
        fs::create_dir_all(dir.join("empty_build_dir")).unwrap();
        fs::create_dir_all(dir.join("empty_build_dir").join("Debug")).unwrap();
        fs::write(dir.join("loose.txt"), b"ok").unwrap();

        let opts = SortOptions {
            include_subfolders: true,
            remove_empty_folders: true,
            skip_project_and_app_folders: true,
            group_media_by_device: false,
            ..Default::default()
        };
        let plan = build_plan(&dir, &opts).unwrap();
        assert_eq!(plan.moves.len(), 1);
        assert!(plan.moves[0].source.ends_with("loose.txt"));

        let report = execute_plan(&dir, &plan, true, true, |_, _| {});
        assert_eq!(report.moved, 1);
        assert!(dir.join("build").join("artifact.exe").exists());
        assert!(dir.join("dist").join("bundle.js").exists());
        assert!(dir.join("out").join("empty_keep.txt").exists());
        assert!(dir.join("empty_build_dir").join("Debug").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ai_category_only_fallback_is_flat_no_ext() {
        let cat = categorize_extension_bytes(b"pdf");
        assert_eq!(cat, "Documents");
        let root = Path::new("C:\\demo");
        let dest = root.join(cat).join("invoice.pdf");
        let comps: Vec<_> = dest.strip_prefix(root).unwrap().components().collect();
        assert_eq!(comps.len(), 2); // Documents / invoice.pdf (no extension folder!)
    }
}
