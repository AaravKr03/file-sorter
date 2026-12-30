use crate::sorter::{self, SortMode, SortOptions};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const LOOSE_FILES: usize = 5_000;
const NESTED_DIRS: usize = 50;
const FILES_PER_NESTED: usize = 40;
const PROJECT_DIRS: usize = 10;
const FILES_PER_PROJECT: usize = 40;

const SAMPLE_EXTS: &[&str] = &[
    "jpg", "png", "pdf", "docx", "txt", "mp4", "mp3", "zip", "rs", "js", "ts", "py", "json",
    "ttf", "stl", "csv", "md", "exe", "bin", "log",
];

fn create_synthetic_tree(root: &Path) -> usize {
    let _ = fs::remove_dir_all(root);
    fs::create_dir_all(root).unwrap();
    let mut created = 0usize;

    // Loose files including realistic duplicate pairs & large-ish payloads
    let payload_a = vec![b'A'; 64 * 1024];
    let payload_b = vec![b'B'; 64 * 1024];
    let payload_big = vec![b'Z'; 2 * 1024 * 1024];
    for i in 0..LOOSE_FILES {
        let ext = SAMPLE_EXTS[i % SAMPLE_EXTS.len()];
        let p = root.join(format!("item_{i:05}.{ext}"));
        if i < 40 {
            // 20 identical 64KB duplicate pairs
            fs::write(p, &payload_a).unwrap();
        } else if i < 80 {
            // 40 same-size (64KB) non-matching files (tests partial-hash fast rejection!)
            let mut buf = payload_b.clone();
            buf[0] = i as u8;
            fs::write(p, &buf).unwrap();
        } else if i < 85 {
            fs::write(p, &payload_big).unwrap();
        } else {
            fs::write(p, b"x").unwrap();
        }
        created += 1;
    }

    for d in 0..NESTED_DIRS {
        let sub = root.join(format!("folder_{d:02}"));
        fs::create_dir_all(&sub).unwrap();
        for f in 0..FILES_PER_NESTED {
            let ext = SAMPLE_EXTS[(d + f) % SAMPLE_EXTS.len()];
            fs::write(sub.join(format!("nested_{d:02}_{f:03}.{ext}")), b"x").unwrap();
            created += 1;
        }
    }

    for p in 0..PROJECT_DIRS {
        let proj = root.join(format!("project_{p:02}"));
        let src = proj.join("src");
        fs::create_dir_all(&src).unwrap();
        if p % 3 == 0 {
            fs::write(proj.join("Cargo.toml"), b"[package]\nname=\"demo\"").unwrap();
            created += 1;
        } else if p % 3 == 1 {
            fs::write(proj.join("package.json"), b"{}").unwrap();
            created += 1;
        } else {
            fs::write(proj.join("game.exe"), b"exe").unwrap();
            fs::write(proj.join("engine.dll"), b"dll").unwrap();
            created += 2;
        }
        for f in 0..FILES_PER_PROJECT {
            let ext = SAMPLE_EXTS[(p + f) % SAMPLE_EXTS.len()];
            fs::write(src.join(format!("src_{p:02}_{f:03}.{ext}")), b"x").unwrap();
            created += 1;
        }
    }

    created
}

fn temp_bench_root() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("file_sorter_bench_v2_{nanos}"))
}

pub fn run_bench() {
    let root = temp_bench_root();
    let total_files = create_synthetic_tree(&root);
    let opts = SortOptions {
        mode: SortMode::CategoryAndExtension,
        group_media_by_device: false,
        include_subfolders: true,
        remove_empty_folders: true,
        skip_project_and_app_folders: true,
        ai_enabled: false,
        ai_category_only: false,
        ai_auto_sort: false,
        ai_classify_all: false,
    };

    // 1. Folder Snapshot (best of 5)
    let mut best_snap = f64::MAX;
    let mut snap_files = 0usize;
    for _ in 0..5 {
        let t0 = Instant::now();
        let s = sorter::scan_snapshot(&root, &opts).unwrap();
        best_snap = best_snap.min(t0.elapsed().as_secs_f64() * 1000.0);
        snap_files = s.total_files;
    }

    // 2. Plan (best of 5)
    let mut best_plan = f64::MAX;
    let mut best_scan = f64::MAX;
    let mut plan = None;
    for _ in 0..5 {
        let p = sorter::build_plan(&root, &opts).unwrap();
        if p.metrics.plan_ms < best_plan {
            best_plan = p.metrics.plan_ms;
            best_scan = p.metrics.scan_ms;
        }
        plan = Some(p);
    }
    let plan = plan.unwrap();

    // 3. Large Files (best of 5)
    let mut best_large = f64::MAX;
    let mut large_count = 0usize;
    for _ in 0..5 {
        let t0 = Instant::now();
        let l = sorter::find_large_files_detailed(&root, &opts, 0, 50).unwrap();
        best_large = best_large.min(t0.elapsed().as_secs_f64() * 1000.0);
        large_count = l.files.len();
    }

    // 4. Duplicates (best of 3)
    let mut best_dup = f64::MAX;
    let mut dup_groups = 0usize;
    for _ in 0..3 {
        let t0 = Instant::now();
        let d = sorter::find_duplicates_detailed(&root, &opts, 1).unwrap();
        best_dup = best_dup.min(t0.elapsed().as_secs_f64() * 1000.0);
        dup_groups = d.groups.len();
    }

    // 5. Move + Undo
    let rep = sorter::execute_plan(&root, &plan, opts.remove_empty_folders, true, |_, _| {});
    let urep = sorter::undo_last_sort(&root).unwrap();

    let output = format!(
        "=== FILE SORTER v0.2.0 RESPONSE-TIME BENCHMARK ===\n\
         Total synthetic files : {total_files} ({snap_files} eligible, {} protected dirs skipped)\n\
         Snapshot (best/5)     : {best_snap:.2} ms ({:.0} files/s)\n\
         Scan (best/5)         : {best_scan:.2} ms ({:.0} files/s)\n\
         Plan (best/5)         : {best_plan:.2} ms ({:.0} files/s)\n\
         Large Files (best/5)  : {best_large:.2} ms (top {large_count})\n\
         Duplicates (best/3)   : {best_dup:.2} ms ({dup_groups} group(s))\n\
         Move (7,000 files)    : {:.2} ms ({:.0} files/s)\n\
         Undo log write        : {:.2} ms\n\
         Undo restore          : {:.2} ms ({:.0} files/s)\n",
        plan.skipped_project_dirs,
        snap_files as f64 / (best_snap / 1000.0),
        total_files as f64 / (best_scan / 1000.0),
        total_files as f64 / (best_plan / 1000.0),
        rep.metrics.move_ms,
        rep.moved as f64 / (rep.metrics.move_ms / 1000.0),
        rep.metrics.undo_write_ms,
        urep.elapsed_ms,
        urep.restored as f64 / (urep.elapsed_ms / 1000.0),
    );
    println!("{output}");
    let _ = fs::write(
        std::env::temp_dir().join("file_sorter_v2_bench.txt"),
        &output,
    );
    let _ = fs::remove_dir_all(&root);
}
