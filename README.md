# File Sorter

**Sort. Simplify.** — A fast Windows & Android folder organizer with a warm terracotta & cream UI, pure-Rust photo/video **Device / Year / Month** EXIF sorting, duplicate & large-file inspection, project/game/app safety protection, instant Undo, and optional offline **SmolLM2 360M** AI sorting.

## Features

### Windows Desktop (`file-sorter.exe`)
- **Warm Terracotta & Cream UI** — terracotta navigation rail with live `Sorted` counter, `Sort. Simplify.` hero with custom logo, search/path bar, drive shortcuts (`C:\`, `D:\`, `F:\`), 4 Quick Action cards (`Auto Sort`, `By Device`, `Find Duplicates`, `Large Files`), 3×2 `Categories` grid with progress bars, and `Recent Files` / `Preview` table.
- **Custom Logo** — embedded multi-size `assets/icon.ico` (Explorer, Taskbar, Title Bar) and header emblem (`assets/logo.png`).
- **5 Sort Structures:**
  - `Category / Ext` — `Images\JPG\photo.jpg`
  - `Category (No Ext)` — `Images\photo.jpg`
  - `Device / Year / Month` — `Images\Apple iPhone 15 Pro\2026\12-December\IMG_4821.heic` *(pure-Rust `nom-exif` for photos & videos; falls back to `Unknown Device` & file modified date)*
  - `Category / Date` — `Images\2026\12-December\photo.jpg`
  - `Year / Month` — `2026\12-December\photo.jpg`
- **Built-in Utilities:** Read-only **Duplicate Finder** (size bucket + content hash), **Large Files** top-50 inspector, **+ Folder** creator, live search filter.
- **Built-in Safety:**
  - Always skips Windows OS directories (`Windows`, `Program Files`, `ProgramData`, `$Recycle.Bin`, `System Volume Information`, `AppData`), hidden/system files, symlinks/junctions, and the running `.exe`.
  - **Skips project repos, games, and portable apps** (`.git`, `Cargo.toml`, `package.json`, `pyproject.toml`, `go.mod`, `pom.xml`, `build.gradle`, `*.sln`, `*.csproj`, `*.exe.config`, `BUILD-MANIFEST.json`, `.exe` + `.dll`/`bin`/`lib`/`engine`/`app`, `*_Data`, `node_modules`, `target`, `Projects`, `Games`, `cache`).
  - Never overwrites collisions (auto-renames `file (1).jpg`).
  - Compact `.file-sorter-undo.json` Undo log works even after app restarts.
- **Optional Local AI (`SmolLM2 360M` — Apache 2.0):** Pure-Rust **Candle** inference (`Q4_K_M`, ~260 MB) using Windows Schannel `native-tls`, deterministic keyword routing first, and a closed subfolder whitelist (no hallucinated folders).

### Android Companion (`android/`)
- Native **Kotlin + Jetpack Compose** app sharing the exact same **terracotta & cream design**, **logo**, **safety rules**, **`.file-sorter-undo.json` Undo format**, **`Device / Year / Month`** media sorting (`ExifInterface` + `MediaMetadataRetriever`), **Duplicates**, and **Large Files** views.
- Works with `Download`, `DCIM`, and `Documents` on Android 8+ (API 26–36).

## Performance (Windows Engine)

Measured via `file-sorter.exe --bench` on a synthetic **7,413-file tree** (`5,000` loose, `2,000` nested, `413` inside `10` protected Rust/Node/Game folders) on **AMD Ryzen 5 5600H (6C/12T), 15.4 GB RAM**:

| Stage | Baseline | Optimized Engine | Speedup |
| :--- | :---: | :---: | :---: |
| **Scan** | *(combined)* | **`6.52 ms`** (`1,137,714 files/s`) | — |
| **Plan** | `591.74 ms` (`12,522/s`) | **`13.36 ms`** (`554,670 files/s`) | **44.3×** |
| **Move (7,000 files)** | `3,902.0 ms` | **`1,071.9 ms`** (`6,530 files/s`) | **3.6×** |
| **Undo log write** | *(inside move)* | **`4.14 ms`** | — |
| **Undo restore** | `4,346.9 ms` | **`2,064.0 ms`** (`3,391 files/s`) | **2.1×** |
| **Total end-to-end** | `4,493.8 ms` (`1,558/s`) | **`1,089.5 ms`** (`6,425 files/s`) | **4.1×** |

## Build

### Windows (Rust)
```powershell
cargo test
cargo build --release
.\target\release\file-sorter.exe --bench
```

### Android (Kotlin + Jetpack Compose)
Open `android/` in Android Studio, or build from PowerShell with Android SDK & JDK installed:
```powershell
cd android
gradle testDebugUnitTest assembleDebug
```
Output APK: `android\app\build\outputs\apk\debug\app-debug.apk`.

## License

MIT — see [LICENSE](LICENSE).
