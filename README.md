# File Sorter

A fast, minimal Windows folder and drive organizer built in **Rust** as a standalone `.exe` — with built-in project/app safety protection, instant Undo, and an optional free, offline local AI model (**SmolLM2 360M**) powered by Hugging Face **Candle**.

## Features

- **Minimal Obsidian UI** — clean two-tab (`Sort` | `Models`) desktop interface inspired by Linear / Raycast. No console window, no WebView2, no Python, no Ollama required.
- **Folder & Drive Sorting** — pick any folder or jump directly to detected drives (`C:\`, `D:\`, etc.).
- **4 Sort Structures:**
  - `Category / Ext` — `Images\JPG\photo.jpg`
  - `Category (No Ext)` — `Images\photo.jpg`
  - `Category / Date` — `Images\2026\12-December\photo.jpg`
  - `Year / Month` — `2026\12-December\photo.jpg`
- **Built-in Safety:**
  - Always skips Windows OS directories (`Windows`, `Program Files`, `ProgramData`, `$Recycle.Bin`, `System Volume Information`, `AppData`), hidden/system files, symlinks/junctions, and the running executable itself.
  - **Skips project repos, games, and portable apps** (`.git`, `Cargo.toml`, `package.json`, `pyproject.toml`, `go.mod`, `pom.xml`, `build.gradle`, `*.sln`, `*.csproj`, `*.exe.config`, `BUILD-MANIFEST.json`, `.exe` + `.dll`/`bin`/`lib`/`engine`/`app`, `*_Data`, `node_modules`, `target`, `Projects`, `Games`, `cache`).
  - Never overwrites existing files (auto-renames collisions like `file (1).jpg`).
  - Saves a compact `.file-sorter-undo.json` log in the target folder so **Undo** restores moved files and removes empty created directories even across app restarts.
  - Inline confirmation warning before sorting inside subfolders or on the Windows OS drive root.
- **Optional Local AI (SmolLM2 360M — Apache 2.0):**
  - Download directly inside the **Models** tab (Windows Schannel `native-tls`, atomic `.part` download, live progress & cancel, stored in `%LOCALAPPDATA%\FileSorter\models\`).
  - Uses deterministic keyword routing first (`Aadhaar.pdf` → `Documents\IDs`, `10th Marksheet.pdf` → `Documents\Certificates`, `wallhaven-*.png` → `Images\Wallpapers`), then runs Candle GGUF inference constrained to a **closed subfolder whitelist** so small models never hallucinate junk folder names.

| Model | Architecture | Quantization | Approx. Size | License |
| :--- | :--- | :--- | :---: | :--- |
| **SmolLM2 360M** | Llama | `Q4_K_M` | 260 MB | Apache 2.0 |

Ungated direct download (no Hugging Face account or token required).

## Performance

Measured using the built-in benchmark (`file-sorter.exe --bench`) on a synthetic **7,413-file tree** (`5,000` loose, `2,000` nested, `413` inside `10` protected Rust/Node/Game folders) on **AMD Ryzen 5 5600H (6C/12T), 15.4 GB RAM**:

| Stage | Baseline | Optimized Engine | Speedup |
| :--- | :---: | :---: | :---: |
| **Scan** | *(combined)* | **`6.52 ms`** (`1,137,714 files/s`) | — |
| **Plan** | `591.74 ms` (`12,522/s`) | **`13.36 ms`** (`554,670 files/s`) | **44.3×** |
| **Move (7,000 files)** | `3,902.0 ms` | **`1,071.9 ms`** (`6,530 files/s`) | **3.6×** |
| **Undo log write** | *(inside move)* | **`4.14 ms`** | — |
| **Undo restore** | `4,346.9 ms` | **`2,064.0 ms`** (`3,391 files/s`) | **2.1×** |
| **Total end-to-end** | `4,493.8 ms` (`1,558/s`) | **`1,089.5 ms`** (`6,425 files/s`) | **4.1×** |

### Why It's Fast
1. **Direct Win32 `FindFirstFileExW`** with `FindExInfoBasic` and `FIND_FIRST_EX_LARGE_FETCH` (skips 8.3 short-name generation and uses large kernel buffers).
2. **Parallel `rayon` traversal** with **single-pass project/app detection** (reads each directory once, computes lowercase names once).
3. **`rustc-hash` (`FxHashMap` / `FxHashSet`)** + pre-indexed destination collision sets (zero per-file NTFS `exists()` syscalls).
4. **Zero-allocation byte-slice extension matching** + `opt-level = 3`, `lto = "fat"`, `target-cpu=native`.
5. **Destination-bucketed Win32 `MoveFileW`** with reused UTF-16 buffers and LPT scheduling — eliminates NTFS directory B-tree lock contention (naive 12-thread renames dropped to `835 files/s`, whereas bucketed moves hit **`6,530 files/s`**).
6. **Buffered compact undo JSON** (`BufWriter` + `serde_json::to_writer`, ~4 ms for 7,000 entries).

## Architecture

- `src/main.rs` — App entry point, dark obsidian theme visuals, `--bench` flag.
- `src/app.rs` — Minimal `Sort` | `Models` UI (`eframe` / `egui`) and background worker thread.
- `src/theme.rs` — Obsidian palette constants (`#0C0D10`, `#13151A`, `#5E6AD2`).
- `src/sorter.rs` — Win32 scanner, project/app safety guards, bucketed mover, compact undo log, unit tests.
- `src/ai.rs` — `SmolLM2 360M` registry, `ureq` + `native-tls` downloader, Candle Llama GGUF inference, keyword router, closed subfolder whitelist, semantic cache.
- `src/bench.rs` — Synthetic benchmark matrix (`--bench`).

## Build & Run

Requires Rust (`stable-x86_64-pc-windows-msvc`) and Visual Studio Build Tools.

```powershell
# Run unit tests
cargo test

# Build optimized standalone executable (target\release\file-sorter.exe)
cargo build --release

# Run the built-in synthetic benchmark
.\target\release\file-sorter.exe --bench
```

## License

MIT
