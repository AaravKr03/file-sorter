use crate::sorter::{self, SortMode, SortOptions, SortPlan};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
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

    for i in 0..LOOSE_FILES {
        let ext = SAMPLE_EXTS[i % SAMPLE_EXTS.len()];
        let p = root.join(format!("item_{i:05}.{ext}"));
        fs::write(p, b"x").unwrap();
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

fn temp_bench_root(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("file_sorter_bench_{tag}_{nanos}"))
}

#[cfg(windows)]
fn win32_move_file(from: &Path, to: &Path) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::MoveFileW;
    let mut f: Vec<u16> = from.as_os_str().encode_wide().collect();
    f.push(0);
    let mut t: Vec<u16> = to.as_os_str().encode_wide().collect();
    t.push(0);
    unsafe { MoveFileW(f.as_ptr(), t.as_ptr()) != 0 }
}

#[cfg(windows)]
fn win32_move_file_buf(from: &Path, to: &Path, f_buf: &mut Vec<u16>, t_buf: &mut Vec<u16>) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::MoveFileW;
    f_buf.clear();
    f_buf.extend(from.as_os_str().encode_wide());
    f_buf.push(0);
    t_buf.clear();
    t_buf.extend(to.as_os_str().encode_wide());
    t_buf.push(0);
    unsafe { MoveFileW(f_buf.as_ptr(), t_buf.as_ptr()) != 0 }
}

fn bench_strategy<F>(label: &str, plan: &SortPlan, run_move: F) -> (f64, f64)
where
    F: Fn(&[(PathBuf, PathBuf)]),
{
    let mut dest_dirs = rustc_hash::FxHashSet::default();
    let pairs: Vec<(PathBuf, PathBuf)> = plan
        .moves
        .iter()
        .map(|m| {
            if let Some(p) = m.destination.parent() {
                dest_dirs.insert(p.to_path_buf());
            }
            (m.source.clone(), m.destination.clone())
        })
        .collect();
    for d in &dest_dirs {
        let _ = fs::create_dir_all(d);
    }

    let t_fwd = Instant::now();
    run_move(&pairs);
    let fwd_ms = t_fwd.elapsed().as_secs_f64() * 1000.0;

    let rev: Vec<(PathBuf, PathBuf)> = pairs.iter().map(|(a, b)| (b.clone(), a.clone())).collect();
    let t_rev = Instant::now();
    run_move(&rev);
    let rev_ms = t_rev.elapsed().as_secs_f64() * 1000.0;

    let _ = label;
    (fwd_ms, rev_ms)
}

pub fn run_bench() {
    let root = temp_bench_root("matrix");
    let t_setup = Instant::now();
    let total_files = create_synthetic_tree(&root);
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1000.0;

    let opts = SortOptions {
        mode: SortMode::CategoryAndExtension,
        include_subfolders: true,
        remove_empty_folders: true,
        skip_project_and_app_folders: true,
        ai_enabled: false,
        ai_classify_all: false,
    };

    // Plan best of 5
    let mut best_plan_ms = f64::MAX;
    let mut best_scan_ms = f64::MAX;
    let mut plan = None;
    for _ in 0..5 {
        let p = sorter::build_plan(&root, &opts).unwrap();
        if p.metrics.plan_ms < best_plan_ms {
            best_plan_ms = p.metrics.plan_ms;
            best_scan_ms = p.metrics.scan_ms;
        }
        plan = Some(p);
    }
    let plan = plan.unwrap();
    let n = plan.moves.len();

    let mut report = format!(
        "=== FILE SORTER OPTIMIZATION MATRIX ===\n\
         Files: {total_files} total | {n} movable | {} project/app dirs skipped | setup {setup_ms:.0} ms\n\
         Current Scan (best/5): {best_scan_ms:.2} ms ({:.0} files/s)\n\
         Current Plan (best/5): {best_plan_ms:.2} ms ({:.0} files/s)\n\n\
         Strategy                                     | Move (ms) | Undo (ms) | Move files/s\n\
         ---------------------------------------------+-----------+-----------+-------------\n",
        plan.skipped_project_dirs,
        total_files as f64 / (best_scan_ms / 1000.0),
        total_files as f64 / (best_plan_ms / 1000.0),
    );

    // Strategy 1: 1-thread std::fs::rename
    let (m, u) = bench_strategy("1T fs::rename", &plan, |pairs| {
        for (a, b) in pairs {
            let _ = fs::rename(a, b);
        }
    });
    report.push_str(&format!(
        "{:<44} | {:>9.1} | {:>9.1} | {:>12.0}\n",
        "Pass 2: 1-thread fs::rename",
        m,
        u,
        n as f64 / (m / 1000.0)
    ));

    // Strategy 2: 1-thread MoveFileW (reused UTF-16 buffers)
    #[cfg(windows)]
    {
        let (m, u) = bench_strategy("1T MoveFileW reused buf", &plan, |pairs| {
            let mut fb = Vec::with_capacity(260);
            let mut tb = Vec::with_capacity(260);
            for (a, b) in pairs {
                win32_move_file_buf(a, b, &mut fb, &mut tb);
            }
        });
        report.push_str(&format!(
            "{:<44} | {:>9.1} | {:>9.1} | {:>12.0}\n",
            "Pass 3: 1-thread MoveFileW (reused UTF-16)",
            m,
            u,
            n as f64 / (m / 1000.0)
        ));
    }

    // Strategy 3: 2-thread rayon pool
    let pool2 = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let (m, u) = bench_strategy("2T fs::rename", &plan, |pairs| {
        pool2.install(|| {
            pairs.par_iter().for_each(|(a, b)| {
                let _ = fs::rename(a, b);
            });
        });
    });
    report.push_str(&format!(
        "{:<44} | {:>9.1} | {:>9.1} | {:>12.0}\n",
        "Pass 4: 2-thread fs::rename",
        m,
        u,
        n as f64 / (m / 1000.0)
    ));

    // Strategy 4: 4-thread rayon pool
    let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let (m, u) = bench_strategy("4T fs::rename", &plan, |pairs| {
        pool4.install(|| {
            pairs.par_iter().for_each(|(a, b)| {
                let _ = fs::rename(a, b);
            });
        });
    });
    report.push_str(&format!(
        "{:<44} | {:>9.1} | {:>9.1} | {:>12.0}\n",
        "Pass 5: 4-thread fs::rename",
        m,
        u,
        n as f64 / (m / 1000.0)
    ));

    // Beyond +1: Grouped by destination dir (1 worker per dest dir, 0 B-tree lock contention!)
    let (m, u) = bench_strategy("Grouped by dest dir (2T)", &plan, |pairs| {
        let mut buckets: FxHashMap<&Path, Vec<&(PathBuf, PathBuf)>> = FxHashMap::default();
        for p in pairs {
            let key = p.1.parent().unwrap_or(Path::new(""));
            buckets.entry(key).or_default().push(p);
        }
        let lists: Vec<Vec<&(PathBuf, PathBuf)>> = buckets.into_values().collect();
        pool2.install(|| {
            lists.par_iter().for_each(|bucket| {
                #[cfg(windows)]
                {
                    let mut fb = Vec::with_capacity(260);
                    let mut tb = Vec::with_capacity(260);
                    for (a, b) in bucket {
                        win32_move_file_buf(a, b, &mut fb, &mut tb);
                    }
                }
                #[cfg(not(windows))]
                for (a, b) in bucket {
                    let _ = fs::rename(a, b);
                }
            });
        });
    });
    report.push_str(&format!(
        "{:<44} | {:>9.1} | {:>9.1} | {:>12.0}\n",
        "Beyond +1: Grouped dest dir (2T MoveFileW)",
        m,
        u,
        n as f64 / (m / 1000.0)
    ));

    // Beyond +2: Grouped by dest dir (4T)
    let (m, u) = bench_strategy("Grouped by dest dir (4T)", &plan, |pairs| {
        let mut buckets: FxHashMap<&Path, Vec<&(PathBuf, PathBuf)>> = FxHashMap::default();
        for p in pairs {
            let key = p.1.parent().unwrap_or(Path::new(""));
            buckets.entry(key).or_default().push(p);
        }
        let lists: Vec<Vec<&(PathBuf, PathBuf)>> = buckets.into_values().collect();
        pool4.install(|| {
            lists.par_iter().for_each(|bucket| {
                #[cfg(windows)]
                {
                    let mut fb = Vec::with_capacity(260);
                    let mut tb = Vec::with_capacity(260);
                    for (a, b) in bucket {
                        win32_move_file_buf(a, b, &mut fb, &mut tb);
                    }
                }
                #[cfg(not(windows))]
                for (a, b) in bucket {
                    let _ = fs::rename(a, b);
                }
            });
        });
    });
    report.push_str(&format!(
        "{:<44} | {:>9.1} | {:>9.1} | {:>12.0}\n",
        "Beyond +2: Grouped dest dir (4T MoveFileW)",
        m,
        u,
        n as f64 / (m / 1000.0)
    ));

    // Beyond +3: Sorted by source path (NTFS MFT locality) + 1T MoveFileW
    #[cfg(windows)]
    {
        let (m, u) = bench_strategy("Sorted src + 1T MoveFileW", &plan, |pairs| {
            let mut order: Vec<usize> = (0..pairs.len()).collect();
            order.sort_unstable_by(|&i, &j| pairs[i].0.cmp(&pairs[j].0));
            let mut fb = Vec::with_capacity(260);
            let mut tb = Vec::with_capacity(260);
            for i in order {
                win32_move_file_buf(&pairs[i].0, &pairs[i].1, &mut fb, &mut tb);
            }
        });
        report.push_str(&format!(
            "{:<44} | {:>9.1} | {:>9.1} | {:>12.0}\n",
            "Beyond +3: Sorted src + 1T MoveFileW",
            m,
            u,
            n as f64 / (m / 1000.0)
        ));
    }

    // Beyond +4: Sorted by dest path (cluster dest B-tree writes) + 1T MoveFileW
    #[cfg(windows)]
    {
        let (m, u) = bench_strategy("Sorted dest + 1T MoveFileW", &plan, |pairs| {
            let mut order: Vec<usize> = (0..pairs.len()).collect();
            order.sort_unstable_by(|&i, &j| pairs[i].1.cmp(&pairs[j].1));
            let mut fb = Vec::with_capacity(260);
            let mut tb = Vec::with_capacity(260);
            for i in order {
                win32_move_file_buf(&pairs[i].0, &pairs[i].1, &mut fb, &mut tb);
            }
        });
        report.push_str(&format!(
            "{:<44} | {:>9.1} | {:>9.1} | {:>12.0}\n",
            "Beyond +4: Sorted dest + 1T MoveFileW",
            m,
            u,
            n as f64 / (m / 1000.0)
        ));
    }

    // Beyond +5: 12T MoveFileW (reference vs 12T fs::rename)
    #[cfg(windows)]
    {
        let (m, u) = bench_strategy("12T MoveFileW", &plan, |pairs| {
            pairs.par_iter().for_each(|(a, b)| {
                win32_move_file(a, b);
            });
        });
        report.push_str(&format!(
            "{:<44} | {:>9.1} | {:>9.1} | {:>12.0}\n",
            "Beyond +5: 12-thread MoveFileW",
            m,
            u,
            n as f64 / (m / 1000.0)
        ));
    }

    // Check current production destination-bucketed MoveFileW engine (up to 6T + LPT scheduling!)
    let rep = sorter::execute_plan(&root, &plan, false, true, |_, _| {});
    let urep = sorter::undo_last_sort(&root).unwrap();
    let total_prod_ms = best_plan_ms + rep.metrics.move_ms + rep.metrics.undo_write_ms;
    report.push_str(&format!(
        "\n=== PRODUCTION ENGINE (Bucketed MoveFileW + LPT + Reused UTF-16) ===\n\
         Scan (best/5)      : {best_scan_ms:.2} ms ({:.0} files/s)\n\
         Plan (best/5)      : {best_plan_ms:.2} ms ({:.0} files/s)\n\
         Move               : {:.1} ms ({:.0} files/s)\n\
         Undo log write     : {:.2} ms\n\
         Undo restore       : {:.1} ms ({:.0} files/s)\n\
         Total sort rate    : {:.0} files/s ({total_prod_ms:.1} ms)\n",
        total_files as f64 / (best_scan_ms / 1000.0),
        total_files as f64 / (best_plan_ms / 1000.0),
        rep.metrics.move_ms,
        n as f64 / (rep.metrics.move_ms / 1000.0),
        rep.metrics.undo_write_ms,
        urep.elapsed_ms,
        n as f64 / (urep.elapsed_ms / 1000.0),
        n as f64 / (total_prod_ms / 1000.0),
    ));

    println!("{report}");
    let _ = fs::write(
        std::env::temp_dir().join("file_sorter_last_bench.txt"),
        &report,
    );

    let _ = fs::remove_dir_all(&root);
}
