# File Sorter

**Sort. Simplify.** — A fast Windows & Android folder organizer with a warm terracotta & cream UI, pure-Rust photo/video **Device / Year / Month** EXIF sorting, duplicate & large-file inspection, project/game/app safety protection, instant Undo, and optional offline **SmolLM2 360M** AI sorting.

## Features

### Windows Desktop (`file-sorter.exe`)
- **Warm Terracotta & Cream UI** — terracotta navigation rail with live `Sorted` counter, `Sort. Simplify.` hero with custom logo, search/path bar, drive shortcuts (`C:\`, `D:\`, `F:\`), 4 Quick Action cards (`Auto Sort`, `By Device`, `Find Duplicates`, `Large Files`), 3×2 `Categories` grid with progress bars, and `Recent Files` / `Preview` table.
- **Custom Logo** — embedded multi-size `assets/icon.ico` (Explorer, Taskbar, Title Bar) and header emblem (`assets/logo.png`).
- **Sort Structures:**
  - `Category / Ext` — `Images\JPG\photo.jpg` *(or `Images\<Device>\YYYY\MM-Month\photo.jpg` with the integrated **By device** toggle)*
  - `Category (No Ext)` — `Images\photo.jpg` *(with optional **By device** media grouping)*
  - `Category / Date` — `Images\2026\12-December\photo.jpg` *(with optional **By device** media grouping)*
  - `Year / Month` — `2026\12-December\photo.jpg`
- **Built-in Utilities:** Read-only **Duplicate Finder** (3-tier: size bucket → 8 KB partial hash → word-at-a-time 256 KB full hash with thread-local buffer, `Show`, confirmed `Delete`, `Move Extras to Review`), **Large Files** O(N) top-50 inspector with size filter pills, **+ Folder** creator, live search filter.
- **Built-in Safety:**
  - Always skips Windows OS directories (`Windows`, `Program Files`, `ProgramData`, `$Recycle.Bin`, `System Volume Information`, `AppData`), hidden/system files, symlinks/junctions, and the running `.exe`.
  - **Skips project repos, games, and portable apps** (`.git`, `Cargo.toml`, `package.json`, `pyproject.toml`, `go.mod`, `pom.xml`, `build.gradle`, `*.sln`, `*.csproj`, `*.exe.config`, `BUILD-MANIFEST.json`, `.exe` + `.dll`/`bin`/`lib`/`engine`/`app`, `*_Data`, `node_modules`, `target`, `Projects`, `Games`, `cache`).
  - Never overwrites collisions (auto-renames `file (1).jpg`).
  - Compact `.file-sorter-undo.json` Undo log works even after app restarts.
- **Optional Local AI (`SmolLM2 360M` — Apache 2.0) + Multi-Signal Semantic Engine (`src/classifier.rs`):** Pure-Rust **Candle** inference (`Q4_K_M`, ~260 MB) paired with a zero-dependency multi-signal classifier (`75 µs/file`):
  - **20 canonical zero-overlap categories** (`Finance`, `Education`, `Career`, `Legal`, `Health`, `Travel`, `Personal`, `Documents`, `Images`, `Videos`, `Audio`, `Software`, `Hardware`, `Gaming`, `Code`, `Data`, `Design`, `Security`, `Archives`, `Other`) — prevents fragmented synonym folders and echoed filename junk folders.
  - **Deep pure-Rust signal peeks:** camelCase + digit-boundary tokenization, parent-folder context, **ZIP internal header peek** (photo backup vs code archive vs docs vs game mod vs fonts), **PDF `/Title`/`/Subject` metadata peek**, **PNG/JPEG/WebP/GIF resolution peek** (wallpapers vs phone screenshots vs icons), text content sniffing, and **sibling cluster stabilization**.
  - **Prior-calibrated constrained AI logit scoring:** Runs only on low-confidence files (1 forward pass, extension-compatible candidates, null-prompt baseline subtraction to eliminate small-LLM label bias).
  - **AI Category Only** — fast flat `<Category>\file` (no extension folder, no subfolder). Works instantly even without loading the model, and refines ambiguous files when `SmolLM2 360M` is loaded.
  - **AI Auto Sort** — smart `<Category>\<Subfolder>\file` with `Apply Moves` executing the previewed plan without re-running classification.
  - **Hybrid whitelist subfolders** — deterministic keyword routing first, then closed-whitelist AI refinement.

### Android Companion (`android/`)
- Native **Kotlin + Jetpack Compose** app sharing the exact same **terracotta & cream design**, **logo**, **safety rules**, **`.file-sorter-undo.json` Undo format**, **`Device / Year / Month`** media sorting (`ExifInterface` + `MediaMetadataRetriever`), **Duplicates**, and **Large Files** views.
- Works with `Download`, `DCIM`, and `Documents` on Android 8+ (API 26–36).

## Performance (Windows Engine)

Measured via `file-sorter.exe --bench` on a synthetic **7,413-file tree** (`5,000` loose, `2,000` nested, `413` inside `10` protected Rust/Node/Game folders) on **AMD Ryzen 5 5600H (6C/12T), 15.4 GB RAM**:

| Stage | Latest Run (`--bench`) | Throughput |
| :--- | :---: | :---: |
| **Snapshot (best/5)** | **`10.55 ms`** | `663,759 files/s` |
| **Scan (best/5)** | **`7.88 ms`** | `940,462 files/s` |
| **Plan (best/5)** | **`17.54 ms`** | `422,752 files/s` |
| **Large Files (best/5)** | **`8.58 ms`** | top 50 (O(N)) |
| **Duplicates (best/3)** | **`154.59 ms`** | 3-tier hash (3 groups) |
| **Move (7,000 files)** | **`1,295.80 ms`** | `5,402 files/s` |
| **Undo log write** | **`5.01 ms`** | borrowed zero-clone JSON |
| **Undo restore** | **`2,783.28 ms`** | `2,515 files/s` |

## Build

### Windows (Rust)
```powershell
cargo test
cargo build --release
.\target\release\file-sorter.exe --eval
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
