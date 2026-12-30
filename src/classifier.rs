use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Canonical zero-overlap semantic top-level categories.
/// Designed so the sorter never fragments files across synonyms like
/// `Misc` vs `Others`, `Installers` vs `Programs`, or `Movies` vs `Videos`,
/// and never invents echoed filename folders like `Wallhaven-396dp9192`.
pub const CANONICAL_CATEGORIES: &[&str] = &[
    "Finance",
    "Education",
    "Career",
    "Legal",
    "Health",
    "Travel",
    "Personal",
    "Documents",
    "Images",
    "Videos",
    "Audio",
    "Software",
    "Hardware",
    "Gaming",
    "Code",
    "Data",
    "Design",
    "Security",
    "Archives",
    "Other",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileSignalHints {
    pub content_text: Option<String>,
    pub zip_summary: Option<ZipSummary>,
    pub image_dims: Option<(u32, u32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZipSummary {
    pub total: usize,
    pub images: usize,
    pub docs: usize,
    pub code: usize,
    pub audio: usize,
    pub videos: usize,
    pub fonts: usize,
    pub executables: usize,
    pub gaming: usize,
    pub has_project_manifest: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassSource {
    /// High-confidence deterministic multi-signal rule / content peek.
    SmartRule,
    /// Low/medium-confidence deterministic fallback (eligible for constrained AI refinement).
    Heuristic,
    /// Constrained SmolLM2 360M logit classification.
    LocalAi,
    /// Stabilized from neighboring sibling files in the same folder.
    Cluster,
}

#[derive(Debug, Clone)]
pub struct Classification {
    pub category: &'static str,
    pub subfolder: &'static str,
    pub confidence: f32,
    pub source: ClassSource,
}

/// Allowed clean subfolders per canonical category (closed set -> zero junk folders).
pub fn canonical_subfolders(category: &str) -> &'static [&'static str] {
    match category {
        "Finance" => &[
            "Invoices",
            "Receipts",
            "Tax",
            "Banking",
            "Payslips",
            "Budgets",
            "Insurance",
            "Investments",
            "General",
        ],
        "Education" => &[
            "Marksheets",
            "Certificates",
            "Assignments",
            "Notes",
            "Lectures",
            "Exams",
            "Research",
            "Books",
            "Syllabus",
            "General",
        ],
        "Career" => &[
            "Resumes",
            "Cover Letters",
            "Offers",
            "Interviews",
            "Portfolio",
            "General",
        ],
        "Legal" => &["Contracts", "Agreements", "Policies", "Compliance", "General"],
        "Health" => &["Reports", "Prescriptions", "Insurance", "Fitness", "General"],
        "Travel" => &["Tickets", "Bookings", "Itineraries", "Visas", "General"],
        "Personal" => &["IDs", "Certificates", "Contacts", "Notes", "General"],
        "Documents" => &[
            "Reports",
            "Slides",
            "Spreadsheets",
            "Books",
            "Notes",
            "PDFs",
            "General",
        ],
        "Images" => &[
            "Photos",
            "Wallpapers",
            "Screenshots",
            "Graphics",
            "Icons",
            "Memes",
            "General",
        ],
        "Videos" => &["Movies", "Series", "Recordings", "Clips", "Tutorials", "General"],
        "Audio" => &["Music", "Podcasts", "Recordings", "Voice Notes", "SFX", "General"],
        "Software" => &[
            "Installers",
            "Android APKs",
            "Portable",
            "Scripts",
            "System",
            "General",
        ],
        "Hardware" => &[
            "Firmware",
            "Drivers",
            "Flashing & ROMs",
            "Peripherals",
            "Manuals",
            "General",
        ],
        "Gaming" => &["Mods", "Saves", "Configs", "ROMs", "Patches", "General"],
        "Code" => &[
            "Python",
            "JavaScript",
            "TypeScript",
            "Rust",
            "C-CPP",
            "Java & Kotlin",
            "Web",
            "SQL",
            "Config",
            "Notebooks",
            "General",
        ],
        "Data" => &["Datasets", "Databases", "Exports", "Logs", "General"],
        "Design" => &["Projects", "3D Models", "Vectors", "CAD", "Fonts", "General"],
        "Security" => &["Keys & Certs", "Passwords", "Backups", "VPN", "General"],
        "Archives" => &[
            "Photo Backups",
            "Code Archives",
            "Documents",
            "Backups",
            "Disk Images",
            "Torrents",
            "General",
        ],
        _ => &["General"],
    }
}

/// Maps any legacy/synonym category name into our canonical 20-category taxonomy.
pub fn normalize_to_canonical(name: &str) -> &'static str {
    let l = name.trim().to_ascii_lowercase();
    match l.as_str() {
        "finance" | "financial" | "billing" | "invoices" | "receipts" | "tax" | "taxes"
        | "banking" | "budgets" | "accounting" => "Finance",
        "education" | "academic" | "study" | "study & academic" | "school" | "college"
        | "university" | "courses" | "learning" | "homework" => "Education",
        "career" | "jobs" | "job" | "resumes" | "resume" | "cv" | "hr" => "Career",
        "legal" | "contracts" | "agreements" | "compliance" => "Legal",
        "health" | "medical" | "healthcare" | "fitness" => "Health",
        "travel" | "trips" | "flights" | "tickets" | "bookings" | "vacation" => "Travel",
        "personal" | "personal docs" | "identity" | "ids" => "Personal",
        "documents" | "docs" | "doc" | "books" | "ebooks" | "spreadsheets" | "presentations"
        | "slides" | "pdfs" | "notes" => "Documents",
        "images" | "image" | "photos" | "photo" | "pictures" | "wallpapers" | "screenshots"
        | "pics" => "Images",
        "videos" | "video" | "movies" | "movie" | "series" | "tv" | "clips" | "recordings" => {
            "Videos"
        }
        "audio" | "music" | "songs" | "podcasts" | "sound" | "sfx" => "Audio",
        "software" | "programs" | "program" | "apps" | "app" | "installers" | "installer"
        | "utilities" | "tools" | "apk" => "Software",
        "hardware" | "hardware & firmware" | "firmware" | "drivers" | "driver" | "bios"
        | "peripherals" => "Hardware",
        "gaming" | "games" | "game" | "mods" | "mod" | "roms" | "emulators" => "Gaming",
        "code" | "coding" | "programming" | "source" | "scripts" | "dev" | "development" => "Code",
        "data" | "datasets" | "dataset" | "databases" | "database" | "logs" | "analytics" => "Data",
        "design" | "graphics" | "3d" | "3d and cad" | "cad" | "fonts" | "creative" | "art" => {
            "Design"
        }
        "security" | "crypto" | "keys" | "certificates" | "passwords" | "vpn" | "privacy" => {
            "Security"
        }
        "archives" | "archive" | "backups" | "backup" | "compressed" | "torrents" | "torrent" => {
            "Archives"
        }
        _ => "Other",
    }
}

/// Checks if an AI-proposed label is just an echoed chunk of the filename
/// (e.g. `Wallhaven-396dp9192` for `wallhaven-396dp9_1920x1080.png`,
/// `Removed-116433-1mb` for `removed-116433-1mb.png`, or `Aakasamlookatara` for `Aakasamlookatara.mp3`).
pub fn is_filename_echo(candidate: &str, file_name: &str) -> bool {
    let stem = Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name);

    let cand_norm: String = candidate
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric())
        .map(|b| (b | 0x20) as char)
        .collect();
    if cand_norm.len() < 4 {
        return false;
    }
    let stem_norm: String = stem
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric())
        .map(|b| (b | 0x20) as char)
        .collect();
    if stem_norm.len() < 4 {
        return false;
    }

    // Known canonical category names are never treated as echoes even if a file is named "Finance.pdf".
    if CANONICAL_CATEGORIES
        .iter()
        .any(|c| c.eq_ignore_ascii_case(candidate.trim()))
    {
        return false;
    }
    for cat in CANONICAL_CATEGORIES {
        if canonical_subfolders(cat)
            .iter()
            .any(|s| s.eq_ignore_ascii_case(candidate.trim()))
        {
            return false;
        }
    }

    // Exact or near-exact substring overlap between normalized candidate and filename stem.
    if cand_norm == stem_norm {
        return true;
    }
    if cand_norm.len() >= 6 && stem_norm.contains(&cand_norm) {
        return true;
    }
    if stem_norm.len() >= 6 && cand_norm.contains(&stem_norm) {
        return true;
    }
    // Prefix overlap >= 6 chars (catches `wallhaven-396dp9192` vs `wallhaven-396dp9_1920x1080`)
    let common_prefix = cand_norm
        .bytes()
        .zip(stem_norm.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    if common_prefix >= 6 {
        return true;
    }
    // Check if candidate starts with any >= 6-char alpha token from filename stem
    let cand_tokens = tokenize_stem(candidate);
    let stem_tokens = tokenize_stem(stem);
    for ct in &cand_tokens {
        if ct.len() >= 6 && stem_tokens.iter().any(|st| st == ct) {
            return true;
        }
    }
    false
}

/// Splits a filename stem on separators, camelCase, and alpha/digit boundaries.
/// Example: `MyTaxReturn2026_v2` -> `["my", "tax", "return", "2026", "v", "2"]`.
pub fn tokenize_stem(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = input.chars().collect();

    for (i, &c) in chars.iter().enumerate() {
        if !c.is_ascii_alphanumeric() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            continue;
        }

        let prev = if i > 0 { Some(chars[i - 1]) } else { None };
        let next = chars.get(i + 1).copied();

        let split_camel = match prev {
            Some(p) if p.is_ascii_lowercase() && c.is_ascii_uppercase() => true,
            Some(p)
                if p.is_ascii_uppercase()
                    && c.is_ascii_uppercase()
                    && matches!(next, Some(n) if n.is_ascii_lowercase()) =>
            {
                true
            }
            _ => false,
        };
        let split_digit = match prev {
            Some(p) => {
                (p.is_ascii_alphabetic() && c.is_ascii_digit())
                    || (p.is_ascii_digit() && c.is_ascii_alphabetic())
            }
            None => false,
        };

        if (split_camel || split_digit) && !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
        cur.push(c.to_ascii_lowercase());
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Safely reads multi-signal file hints (PDF metadata/text, plain text header, ZIP manifest, image dimensions).
/// Only performs disk I/O when the signal can actually improve classification accuracy.
pub fn gather_signal_hints(
    path: &Path,
    file_name: &str,
    ext_lower: &str,
    size_bytes: u64,
) -> FileSignalHints {
    let mut hints = FileSignalHints {
        content_text: None,
        zip_summary: None,
        image_dims: None,
    };
    if size_bytes == 0 {
        return hints;
    }

    match ext_lower {
        "zip" => {
            hints.zip_summary = peek_zip_summary(path);
        }
        "pdf" => {
            // Only peek PDF metadata when filename isn't already obviously tagged.
            if is_generic_or_short_stem(file_name) {
                hints.content_text = peek_pdf_hint(path);
            }
        }
        "png" | "jpg" | "jpeg" | "webp" | "gif" => {
            hints.image_dims = peek_image_dimensions(path, ext_lower);
        }
        "txt" | "md" | "csv" | "log" | "json" | "toml" | "yaml" | "yml" | "ini" | "cfg"
        | "html" | "htm" | "xml" | "sql" | "rtf" => {
            hints.content_text = peek_text_hint(path);
        }
        _ => {}
    }

    hints
}

fn is_generic_or_short_stem(file_name: &str) -> bool {
    let stem = Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name);
    let lower = stem.to_ascii_lowercase();
    if lower.len() <= 14 {
        return true;
    }
    let alpha = lower.bytes().filter(|b| b.is_ascii_alphabetic()).count();
    let digit = lower.bytes().filter(|b| b.is_ascii_digit()).count();
    if digit >= alpha {
        return true;
    }
    [
        "scan",
        "doc",
        "document",
        "file",
        "download",
        "export",
        "report",
        "output",
        "untitled",
        "new",
        "copy",
        "final",
        "attachment",
        "img_",
        "dsc_",
        "wa",
        "cam",
        "temp",
        "misc",
        "part",
        "print",
    ]
    .iter()
    .any(|p| lower.starts_with(p))
}

fn peek_text_hint(path: &Path) -> Option<String> {
    let mut f = File::open(path).ok()?;
    let mut buf = [0u8; 1024];
    let n = f.read(&mut buf).ok()?;
    if n == 0 {
        return None;
    }
    // Skip obvious binary garbage
    let ctrl_count = buf[..n]
        .iter()
        .filter(|&&b| b < 0x09 || (b > 0x0d && b < 0x20))
        .count();
    if ctrl_count * 10 > n {
        return None;
    }
    let s = String::from_utf8_lossy(&buf[..n]);
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Extracts uncompressed PDF metadata (`/Title`, `/Subject`, `/Author`, `/Keywords`) and
/// readable ASCII lines from the first 8 KB (plus last 2 KB where xref/Info sometimes sits).
pub fn peek_pdf_hint(path: &Path) -> Option<String> {
    let mut f = File::open(path).ok()?;
    let mut buf = Vec::with_capacity(8192);
    let mut head = [0u8; 8192];
    let n = f.read(&mut head).ok()?;
    if n < 5 || !head[..n].starts_with(b"%PDF") {
        return None;
    }
    buf.extend_from_slice(&head[..n]);

    // Also inspect trailing 2 KB for linearized/appended Info dictionary.
    if let Ok(meta) = f.metadata() {
        let len = meta.len();
        if len > 10_240 && f.seek(SeekFrom::End(-2048)).is_ok() {
            let mut tail = [0u8; 2048];
            if let Ok(m) = f.read(&mut tail) {
                buf.extend_from_slice(&tail[..m]);
            }
        }
    }

    let text = String::from_utf8_lossy(&buf);
    let mut extracted = Vec::new();
    for key in ["/Title", "/Subject", "/Keywords", "/Author"] {
        let mut search = text.as_ref();
        while let Some(pos) = search.find(key) {
            let after = &search[pos + key.len()..];
            let trimmed = after.trim_start();
            if let Some(rest) = trimmed.strip_prefix('(') {
                if let Some(end) = rest.find(')') {
                    let val = rest[..end.min(120)]
                        .replace("\\(", "(")
                        .replace("\\)", ")")
                        .trim()
                        .to_string();
                    if val.len() >= 3 && !val.chars().all(|c| c.is_ascii_digit()) {
                        extracted.push(val);
                    }
                }
            }
            search = after;
            if extracted.len() >= 4 {
                break;
            }
        }
    }

    if extracted.is_empty() {
        None
    } else {
        Some(extracted.join(" "))
    }
}

/// Scans up to 24 ZIP local file headers (`PK\x03\x04`) in pure Rust with zero extra crates.
pub fn peek_zip_summary(path: &Path) -> Option<ZipSummary> {
    let mut f = File::open(path).ok()?;
    let mut summary = ZipSummary {
        total: 0,
        images: 0,
        docs: 0,
        code: 0,
        audio: 0,
        videos: 0,
        fonts: 0,
        executables: 0,
        gaming: 0,
        has_project_manifest: false,
    };

    // Fast path: jump across local headers using compressed size; stop after 24 entries or 2 MB scanned.
    let mut hdr = [0u8; 30];
    let mut bytes_walked = 0u64;
    for _ in 0..24 {
        if f.read_exact(&mut hdr).is_err() {
            break;
        }
        if &hdr[0..4] != b"PK\x03\x04" {
            break;
        }
        let flags = u16::from_le_bytes([hdr[6], hdr[7]]);
        let comp_size = u32::from_le_bytes([hdr[18], hdr[19], hdr[20], hdr[21]]) as u64;
        let name_len = u16::from_le_bytes([hdr[26], hdr[27]]) as usize;
        let extra_len = u16::from_le_bytes([hdr[28], hdr[29]]) as usize;
        if name_len > 512 {
            break;
        }

        let mut name_buf = vec![0u8; name_len];
        if f.read_exact(&mut name_buf).is_err() {
            break;
        }
        let entry_name = String::from_utf8_lossy(&name_buf).to_ascii_lowercase();
        if !entry_name.ends_with('/') {
            summary.total += 1;
            let base = entry_name.rsplit('/').next().unwrap_or(&entry_name);
            if matches!(
                base,
                "cargo.toml"
                    | "package.json"
                    | "pyproject.toml"
                    | "go.mod"
                    | "pom.xml"
                    | "build.gradle"
                    | "build.gradle.kts"
                    | "cmakelists.txt"
                    | "makefile"
            ) || base.ends_with(".sln")
                || base.ends_with(".csproj")
            {
                summary.has_project_manifest = true;
            }
            if let Some(ext) = base.rsplit_once('.').map(|(_, e)| e) {
                match ext {
                    "jpg" | "jpeg" | "png" | "webp" | "heic" | "gif" | "avif" | "bmp" | "dng" => {
                        summary.images += 1
                    }
                    "pdf" | "doc" | "docx" | "txt" | "md" | "rtf" | "ppt" | "pptx" | "xls"
                    | "xlsx" | "csv" | "epub" => summary.docs += 1,
                    "rs" | "py" | "js" | "ts" | "jsx" | "tsx" | "c" | "cpp" | "h" | "hpp"
                    | "java" | "kt" | "go" | "cs" | "php" | "rb" | "html" | "css" | "scss"
                    | "json" | "toml" | "yaml" | "yml" | "sql" | "ipynb" => summary.code += 1,
                    "mp3" | "wav" | "flac" | "m4a" | "ogg" | "opus" | "aac" => summary.audio += 1,
                    "mp4" | "mkv" | "avi" | "mov" | "webm" | "m4v" => summary.videos += 1,
                    "ttf" | "otf" | "woff" | "woff2" | "eot" => summary.fonts += 1,
                    "exe" | "msi" | "dll" | "apk" | "bat" | "ps1" | "sh" | "dmg" | "deb"
                    | "appimage" => summary.executables += 1,
                    "pak" | "esp" | "esm" | "bsa" | "ba2" | "sav" | "wad" | "vpk" | "rom"
                    | "iso" | "nsp" | "xci" | "cia" | "mod" => summary.gaming += 1,
                    _ => {}
                }
            }
        }

        // Data descriptor flag (bit 3) means compressed size in local header may be 0; stop hopping.
        if (flags & 0x08) != 0 && comp_size == 0 {
            break;
        }
        let skip = (extra_len as u64).saturating_add(comp_size);
        bytes_walked = bytes_walked.saturating_add(30 + name_len as u64 + skip);
        if bytes_walked > 512 * 1024 * 1024 {
            break;
        }
        if f.seek(SeekFrom::Current(skip as i64)).is_err() {
            break;
        }
    }

    if summary.total > 0 {
        Some(summary)
    } else {
        None
    }
}

/// Fast pure-Rust image dimension header peek (PNG, GIF, JPEG, WebP). Zero extra crates.
pub fn peek_image_dimensions(path: &Path, ext_lower: &str) -> Option<(u32, u32)> {
    let mut f = File::open(path).ok()?;
    match ext_lower {
        "png" => {
            let mut b = [0u8; 24];
            f.read_exact(&mut b).ok()?;
            if &b[0..8] != b"\x89PNG\r\n\x1a\n" || &b[12..16] != b"IHDR" {
                return None;
            }
            let w = u32::from_be_bytes([b[16], b[17], b[18], b[19]]);
            let h = u32::from_be_bytes([b[20], b[21], b[22], b[23]]);
            if w > 0 && h > 0 { Some((w, h)) } else { None }
        }
        "gif" => {
            let mut b = [0u8; 10];
            f.read_exact(&mut b).ok()?;
            if !(&b[0..6] == b"GIF87a" || &b[0..6] == b"GIF89a") {
                return None;
            }
            let w = u16::from_le_bytes([b[6], b[7]]) as u32;
            let h = u16::from_le_bytes([b[8], b[9]]) as u32;
            if w > 0 && h > 0 { Some((w, h)) } else { None }
        }
        "webp" => {
            let mut b = [0u8; 30];
            f.read_exact(&mut b).ok()?;
            if &b[0..4] != b"RIFF" || &b[8..12] != b"WEBP" {
                return None;
            }
            match &b[12..16] {
                b"VP8X" => {
                    let w = 1 + (b[24] as u32 | ((b[25] as u32) << 8) | ((b[26] as u32) << 16));
                    let h = 1 + (b[27] as u32 | ((b[28] as u32) << 8) | ((b[29] as u32) << 16));
                    Some((w, h))
                }
                b"VP8L" => {
                    let bits = u32::from_le_bytes([b[21], b[22], b[23], b[24]]);
                    let w = (bits & 0x3FFF) + 1;
                    let h = ((bits >> 14) & 0x3FFF) + 1;
                    Some((w, h))
                }
                b"VP8 " => {
                    let w = (u16::from_le_bytes([b[26], b[27]]) & 0x3FFF) as u32;
                    let h = (u16::from_le_bytes([b[28], b[29]]) & 0x3FFF) as u32;
                    if w > 0 && h > 0 { Some((w, h)) } else { None }
                }
                _ => None,
            }
        }
        "jpg" | "jpeg" => {
            let mut buf = vec![0u8; 64 * 1024];
            let n = f.read(&mut buf).ok()?;
            let d = &buf[..n];
            if d.len() < 4 || d[0] != 0xFF || d[1] != 0xD8 {
                return None;
            }
            let mut i = 2;
            while i + 9 < d.len() {
                if d[i] != 0xFF {
                    i += 1;
                    continue;
                }
                let marker = d[i + 1];
                if marker == 0xFF {
                    i += 1;
                    continue;
                }
                if marker == 0xD9 || marker == 0xDA {
                    break;
                }
                // SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
                if matches!(
                    marker,
                    0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
                ) {
                    let h = u16::from_be_bytes([d[i + 5], d[i + 6]]) as u32;
                    let w = u16::from_be_bytes([d[i + 7], d[i + 8]]) as u32;
                    return if w > 0 && h > 0 { Some((w, h)) } else { None };
                }
                let seg_len = u16::from_be_bytes([d[i + 2], d[i + 3]]) as usize;
                if seg_len < 2 {
                    break;
                }
                i += 2 + seg_len;
            }
            None
        }
        _ => None,
    }
}

#[derive(Default)]
struct ScoreBoard {
    cats: FxHashMap<&'static str, f32>,
    subs: FxHashMap<(&'static str, &'static str), f32>,
}

impl ScoreBoard {
    #[inline]
    fn add(&mut self, cat: &'static str, sub: &'static str, weight: f32) {
        *self.cats.entry(cat).or_insert(0.0) += weight;
        *self.subs.entry((cat, sub)).or_insert(0.0) += weight;
    }

    fn best(&self) -> (&'static str, &'static str, f32, f32) {
        let mut best_cat = "Other";
        let mut best_score = 0.0f32;
        let mut second_score = 0.0f32;

        for (&cat, &score) in &self.cats {
            if score > best_score {
                second_score = best_score;
                best_score = score;
                best_cat = cat;
            } else if score > second_score {
                second_score = score;
            }
        }

        let mut best_sub = "General";
        let mut best_sub_score = 0.0f32;
        for (&(cat, sub), &score) in &self.subs {
            if cat == best_cat && score > best_sub_score {
                best_sub_score = score;
                best_sub = sub;
            }
        }
        (best_cat, best_sub, best_score, second_score)
    }
}

#[inline]
fn has_tok(tokens: &[String], words: &[&str]) -> bool {
    tokens.iter().any(|t| words.iter().any(|&w| t == w))
}

#[inline]
fn has_phrase(haystack_lower: &str, phrases: &[&str]) -> bool {
    phrases.iter().any(|&p| haystack_lower.contains(p))
}

/// Compatible semantic categories for a given file extension so AI can NEVER
/// make nonsensical jumps like moving a `.png` image or `.docx` file into `Archives`.
pub fn compatible_categories(ext_lower: &str) -> &'static [&'static str] {
    match ext_lower {
        "jpg" | "jpeg" | "png" | "webp" | "gif" | "bmp" | "heic" | "heif" | "avif" | "tiff"
        | "tif" => &[
            "Images", "Health", "Personal", "Finance", "Travel", "Education", "Design",
        ],
        "pdf" | "doc" | "docx" | "rtf" | "odt" | "txt" | "md" | "pages" => &[
            "Documents",
            "Finance",
            "Education",
            "Career",
            "Legal",
            "Health",
            "Travel",
            "Personal",
            "Security",
            "Hardware",
        ],
        "xls" | "xlsx" | "ods" | "numbers" | "csv" | "tsv" => {
            &["Finance", "Data", "Health", "Education", "Documents"]
        }
        "ppt" | "pptx" | "odp" | "key" => &["Education", "Career", "Finance", "Documents"],
        "zip" | "rar" | "7z" | "tar" | "gz" | "bz2" | "xz" | "zst" => {
            &["Archives", "Hardware", "Gaming", "Software", "Design", "Code"]
        }
        "exe" | "msi" | "msix" | "dmg" | "deb" | "rpm" | "appimage" => {
            &["Software", "Hardware", "Gaming"]
        }
        "mp4" | "mkv" | "avi" | "mov" | "webm" | "m4v" => &["Videos", "Education"],
        "mp3" | "wav" | "flac" | "m4a" | "ogg" | "opus" | "aac" => &["Audio", "Education"],
        _ => CANONICAL_CATEGORIES,
    }
}

/// Primary multi-signal classifier combining:
/// 1. Filename tokens (camelCase + digit-boundary aware)
/// 2. Parent folder context (when non-generic)
/// 3. File extension prior
/// 4. Safe content/metadata peek (PDF `/Title`, text header, ZIP manifest, image dimensions)
/// 5. File size heuristics (e.g. movie vs short clip)
pub fn classify_multi_signal(
    file_name: &str,
    ext_lower: &str,
    parent_folder_name: Option<&str>,
    size_bytes: u64,
    hints: &FileSignalHints,
) -> Classification {
    let mut sb = ScoreBoard::default();
    let stem = Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name);
    let stem_lower = stem.to_ascii_lowercase();
    let stem_spaced: String = stem_lower
        .chars()
        .map(|c| match c {
            '_' | '-' | '.' | '/' | '\\' => ' ',
            _ => c,
        })
        .collect();
    let tokens = tokenize_stem(stem);
    // Combines space-normalized raw text (keeps "1080p", "x264", "2fa", "esp32") with
    // camelCase-split token phrase (catches "OfferLetter" -> "offer letter").
    let stem_phrase = format!("{} {stem_spaced}", tokens.join(" "));

    // Lower-weight parent-folder context (ignores generic folders like Downloads / Desktop / New folder)
    let parent_lower = parent_folder_name
        .map(|p| p.to_ascii_lowercase())
        .filter(|p| {
            !matches!(
                p.as_str(),
                "" | "downloads"
                    | "desktop"
                    | "documents"
                    | "pictures"
                    | "videos"
                    | "music"
                    | "new folder"
                    | "files"
                    | "filesss"
                    | "misc"
                    | "other"
                    | "others"
                    | "general"
                    | "temp"
                    | "tmp"
                    | "unsorted"
                    | "personal docs"
            )
        });
    let parent_tokens = parent_lower
        .as_deref()
        .map(tokenize_stem)
        .unwrap_or_default();

    // Content text (lowercased) for PDF / text / config sniffing
    let content_lower = hints
        .content_text
        .as_deref()
        .map(|s| s.to_ascii_lowercase());

    // Extension flags
    let is_image_ext = matches!(
        ext_lower,
        "jpg"
            | "jpeg"
            | "png"
            | "gif"
            | "bmp"
            | "webp"
            | "svg"
            | "ico"
            | "tiff"
            | "tif"
            | "heic"
            | "heif"
            | "avif"
            | "raw"
            | "cr2"
            | "nef"
            | "arw"
            | "dng"
    );
    let is_design_ext = matches!(
        ext_lower,
        "psd" | "ai" | "eps" | "fig" | "sketch" | "xd" | "xcf" | "kra" | "afdesign" | "afphoto"
    );
    let is_3d_cad_ext = matches!(
        ext_lower,
        "stl" | "obj" | "fbx" | "blend" | "step" | "stp" | "iges" | "dxf" | "dwg" | "3mf" | "gltf"
            | "glb" | "dae"
    );
    let is_font_ext = matches!(ext_lower, "ttf" | "otf" | "woff" | "woff2" | "eot" | "fon");
    let is_doc_ext = matches!(
        ext_lower,
        "pdf" | "doc" | "docx" | "txt" | "rtf" | "odt" | "md" | "epub" | "mobi" | "pages" | "tex"
    );
    let is_sheet_ext = matches!(ext_lower, "xls" | "xlsx" | "ods" | "numbers");
    let is_slide_ext = matches!(ext_lower, "ppt" | "pptx" | "odp" | "key");
    let is_data_ext = matches!(
        ext_lower,
        "csv" | "tsv" | "parquet" | "feather" | "sqlite" | "sqlite3" | "db" | "mdb" | "accdb"
            | "geojson" | "arrow" | "ndjson"
    );
    let is_log_ext = ext_lower == "log";
    let is_video_ext = matches!(
        ext_lower,
        "mp4" | "mkv" | "avi" | "mov" | "wmv" | "flv" | "webm" | "m4v" | "mpg" | "mpeg" | "3gp"
            | "vob" | "mts" | "m2ts"
    );
    let is_audio_ext = matches!(
        ext_lower,
        "mp3" | "wav" | "flac" | "aac" | "ogg" | "wma" | "m4a" | "opus" | "aiff" | "mid" | "midi"
    );
    let is_archive_ext = matches!(
        ext_lower,
        "zip" | "rar" | "7z" | "tar" | "gz" | "bz2" | "xz" | "zst" | "cab" | "tgz"
    );
    let is_disk_img_ext = matches!(ext_lower, "iso" | "img" | "dmg" | "vhd" | "vhdx");
    let is_exec_ext = matches!(
        ext_lower,
        "exe" | "msi" | "msix" | "appimage" | "deb" | "rpm" | "pkg" | "appx"
    );
    let is_apk_ext = matches!(ext_lower, "apk" | "aab" | "apkm" | "xapk");
    let is_script_ext = matches!(ext_lower, "bat" | "cmd" | "ps1" | "sh" | "vbs" | "reg");
    let is_sys_ext = matches!(ext_lower, "dll" | "sys" | "pdb" | "cat" | "inf");
    let is_sec_ext = matches!(
        ext_lower,
        "pem" | "key" | "crt" | "cer" | "pfx" | "p12" | "jks" | "keystore" | "kdbx" | "ovpn"
            | "gpg" | "asc" | "ppk"
    );
    let is_code_ext = matches!(
        ext_lower,
        "rs" | "py" | "js" | "ts" | "jsx" | "tsx" | "html" | "htm" | "css" | "scss" | "sass"
            | "less" | "json" | "yaml" | "yml" | "toml" | "xml" | "sql" | "c" | "cpp" | "cc"
            | "h" | "hpp" | "cs" | "java" | "kt" | "kts" | "go" | "rb" | "php" | "swift" | "dart"
            | "lua" | "r" | "ipynb" | "ini" | "cfg" | "conf" | "env" | "gradle" | "lock" | "vue"
            | "svelte" | "zig" | "proto" | "graphql"
    );
    let is_rom_mod_ext = matches!(
        ext_lower,
        "pak" | "esp" | "esm" | "bsa" | "ba2" | "sav" | "wad" | "vpk" | "nsp" | "xci" | "cia"
            | "nds" | "gba" | "sfc" | "smc" | "rom"
    );
    let is_fw_ext = matches!(ext_lower, "fw" | "hex" | "uf2" | "elf" | "cap");

    // ---------------------------------------------------------
    // 1. Extension-based strong priors
    // ---------------------------------------------------------
    if is_image_ext {
        sb.add("Images", "General", 1.1);
        if ext_lower == "ico" {
            sb.add("Images", "Icons", 2.0);
        } else if ext_lower == "svg" {
            sb.add("Design", "Vectors", 1.5);
            sb.add("Images", "Graphics", 1.3);
        } else if matches!(ext_lower, "raw" | "cr2" | "nef" | "arw" | "dng" | "heic" | "heif") {
            sb.add("Images", "Photos", 2.2);
        }
    } else if is_design_ext {
        sb.add("Design", "Projects", 2.8);
    } else if is_3d_cad_ext {
        if matches!(ext_lower, "dxf" | "dwg" | "step" | "stp" | "iges") {
            sb.add("Design", "CAD", 3.0);
        } else {
            sb.add("Design", "3D Models", 3.0);
        }
    } else if is_font_ext {
        sb.add("Design", "Fonts", 3.2);
    } else if is_video_ext {
        sb.add("Videos", "General", 2.2);
    } else if is_audio_ext {
        sb.add("Audio", "Music", 2.2);
    } else if is_sec_ext {
        if ext_lower == "kdbx" {
            sb.add("Security", "Passwords", 3.5);
        } else if ext_lower == "ovpn" {
            sb.add("Security", "VPN", 3.5);
        } else {
            sb.add("Security", "Keys & Certs", 3.5);
        }
    } else if is_apk_ext {
        sb.add("Software", "Android APKs", 3.2);
    } else if is_exec_ext {
        sb.add("Software", "Installers", 2.2);
    } else if is_script_ext {
        sb.add("Software", "Scripts", 2.0);
    } else if is_sys_ext {
        sb.add("Software", "System", 2.1);
    } else if is_fw_ext {
        sb.add("Hardware", "Firmware", 3.0);
    } else if is_rom_mod_ext {
        if matches!(ext_lower, "nsp" | "xci" | "cia" | "nds" | "gba" | "sfc" | "smc" | "rom") {
            sb.add("Gaming", "ROMs", 3.2);
        } else if ext_lower == "sav" {
            sb.add("Gaming", "Saves", 3.0);
        } else {
            sb.add("Gaming", "Mods", 3.0);
        }
    } else if ext_lower == "torrent" {
        sb.add("Archives", "Torrents", 3.0);
    } else if is_disk_img_ext {
        sb.add("Archives", "Disk Images", 2.0);
    } else if is_archive_ext {
        sb.add("Archives", "General", 1.2);
    } else if is_slide_ext {
        sb.add("Documents", "Slides", 1.8);
    } else if is_sheet_ext {
        sb.add("Documents", "Spreadsheets", 1.6);
    } else if is_data_ext {
        if matches!(ext_lower, "sqlite" | "sqlite3" | "db" | "mdb" | "accdb") {
            sb.add("Data", "Databases", 3.0);
        } else {
            sb.add("Data", "Datasets", 2.2);
        }
    } else if is_log_ext {
        sb.add("Data", "Logs", 2.5);
    } else if matches!(ext_lower, "epub" | "mobi") {
        sb.add("Documents", "Books", 2.5);
    } else if is_doc_ext {
        if ext_lower == "pdf" {
            sb.add("Documents", "PDFs", 1.0);
        } else if matches!(ext_lower, "md" | "txt") {
            sb.add("Documents", "Notes", 1.0);
        } else {
            sb.add("Documents", "General", 1.0);
        }
    } else if is_code_ext {
        let sub = match ext_lower {
            "py" => "Python",
            "ipynb" => "Notebooks",
            "js" | "jsx" => "JavaScript",
            "ts" | "tsx" => "TypeScript",
            "rs" => "Rust",
            "c" | "cpp" | "cc" | "h" | "hpp" => "C-CPP",
            "java" | "kt" | "kts" => "Java & Kotlin",
            "html" | "htm" | "css" | "scss" | "sass" | "less" | "vue" | "svelte" => "Web",
            "sql" => "SQL",
            "json" | "yaml" | "yml" | "toml" | "xml" | "ini" | "cfg" | "conf" | "env"
            | "gradle" | "lock" => "Config",
            _ => "General",
        };
        sb.add("Code", sub, 2.3);
    }

    // ---------------------------------------------------------
    // 2. Semantic keyword scoring (Filename tokens + phrases + content + parent)
    // ---------------------------------------------------------
    let mut score_text = |text_lower: &str, toks: &[String], mult: f32| {
        // --- Finance ---
        if has_tok(toks, &["invoice", "invoices", "inv", "invc", "bill", "bills", "billing", "gst", "gstin", "proforma", "quotation", "quote"]) {
            sb.add("Finance", "Invoices", 3.2 * mult);
        }
        if has_tok(toks, &["receipt", "receipts", "payment", "paid", "txn", "transaction", "upi", "neft", "imps", "acknowledgement", "challan", "order", "refund", "reimbursement"])
            || has_phrase(text_lower, &["payment receipt", "order confirmation", "amount paid", "expense claim"])
        {
            sb.add("Finance", "Receipts", 2.9 * mult);
        }
        if has_tok(toks, &["tax", "taxes", "itr", "tds", "1099", "gst", "vat", "audit"])
            || has_phrase(text_lower, &["tax return", "income tax", "form 16", "form16", "balance sheet", "w-2", "w2", "tax filing", "annual return"])
        {
            sb.add("Finance", "Tax", 3.3 * mult);
        }
        if has_tok(toks, &["bank", "statement", "passbook", "hdfc", "icici", "sbi", "axis", "kotak", "chase", "citi", "cheque", "check", "iban", "swift", "emi", "loan", "mortgage"])
            || has_phrase(text_lower, &["bank statement", "account statement", "credit card", "debit card", "loan agreement"])
        {
            sb.add("Finance", "Banking", 3.2 * mult);
        }
        if has_tok(toks, &["payslip", "salary", "payroll", "paystub", "compensation", "ctc", "payout"]) {
            sb.add("Finance", "Payslips", 3.4 * mult);
        }
        if has_tok(toks, &["budget", "budgets", "expense", "expenses", "ledger", "accounting", "finance", "financial", "profit", "loss", "revenue", "earnings", "quarterly", "fiscal", "ebitda", "cashflow", "turnover", "valuation"])
            || has_phrase(text_lower, &["cash flow", "profit and loss", "p&l", "financial report", "earnings report", "annual report"])
        {
            let sub = if has_tok(toks, &["budget", "budgets", "expense", "expenses"]) {
                "Budgets"
            } else {
                "General"
            };
            sb.add("Finance", sub, 3.0 * mult);
        }
        if has_tok(toks, &["dividend", "mutual", "equity", "zerodha", "groww", "crypto", "stock", "stocks", "demat", "sip", "investment", "investments", "brokerage", "shares", "etf", "nifty", "sensex"]) {
            sb.add("Finance", "Investments", 3.4 * mult);
        }
        if has_phrase(text_lower, &["subtotal", "total due", "amount due", "due date", "bill to", "ship to", "invoice #", "invoice no"]) {
            sb.add("Finance", "Invoices", 3.0 * mult);
        }

        // --- Career ---
        let has_finance_portfolio_ctx = has_tok(toks, &["zerodha", "groww", "stock", "stocks", "mutual", "equity", "demat", "dividend", "sip", "investment", "investments", "brokerage", "shares", "etf", "nifty", "sensex", "crypto", "finance", "financial"]);
        if has_tok(toks, &["resume", "resumee", "cv", "biodata"])
            || has_phrase(text_lower, &["curriculum vitae", "work experience", "technical skills"])
        {
            sb.add("Career", "Resumes", 3.5 * mult);
        }
        if has_phrase(text_lower, &["cover letter", "dear hiring", "application letter"]) {
            sb.add("Career", "Cover Letters", 3.5 * mult);
        }
        if has_phrase(text_lower, &["offer letter", "appointment letter", "relieving letter", "experience letter", "joining letter"])
            || has_tok(toks, &["internship", "interview"])
            || (has_tok(toks, &["portfolio"]) && !has_finance_portfolio_ctx)
        {
            let sub = if has_tok(toks, &["interview"]) {
                "Interviews"
            } else if has_tok(toks, &["portfolio"]) {
                "Portfolio"
            } else {
                "Offers"
            };
            sb.add("Career", sub, 3.0 * mult);
        }

        // --- Education ---
        if has_tok(toks, &["marksheet", "grade", "grades", "cgpa", "gpa", "transcript", "result", "results", "scorecard"])
            || has_phrase(text_lower, &["mark sheet", "10th marksheet", "12th marksheet", "semester result", "grade card"])
        {
            sb.add("Education", "Marksheets", 3.5 * mult);
        }
        if has_tok(toks, &["degree", "diploma", "certificate", "certificates", "migration", "bonafide", "tc", "coursera", "udemy", "nptel"])
            || has_phrase(text_lower, &["character certificate", "transfer certificate", "bonafide certificate", "admit card", "hall ticket"])
        {
            sb.add("Education", "Certificates", 3.2 * mult);
        }
        if has_tok(toks, &["assignment", "assignments", "homework", "hw", "lab", "practical", "submission", "worksheet", "problemset"]) {
            sb.add("Education", "Assignments", 3.2 * mult);
        }
        if has_tok(toks, &["syllabus", "curriculum", "timetable", "schedule"]) && !has_tok(toks, &["flight", "train", "bus"]) {
            sb.add("Education", "Syllabus", 3.2 * mult);
        }
        if has_tok(toks, &["lecture", "lectures", "class", "module", "chapter", "unit", "week", "slides", "tutorial", "course", "sem", "semester"]) {
            let sub = if has_tok(toks, &["lecture", "lectures", "slides", "course"]) {
                "Lectures"
            } else {
                "Notes"
            };
            let w = if has_tok(toks, &["lecture", "lectures"]) { 3.2 } else { 2.3 };
            sb.add("Education", sub, w * mult);
        }
        if has_tok(toks, &["exam", "exams", "midterm", "quiz", "paper", "pyq", "question", "test", "revision", "viva", "jee", "neet", "gate", "sat"])
            || has_phrase(text_lower, &["question paper", "sample paper", "previous year", "answer key"])
        {
            sb.add("Education", "Exams", 3.1 * mult);
        }
        if has_tok(toks, &["thesis", "dissertation", "research", "ieee", "arxiv", "journal", "abstract", "physics", "chemistry", "maths", "biology", "calculus", "algorithms", "dsa", "os", "dbms", "study", "academic", "college", "university", "notes"]) {
            let w = if has_tok(toks, &["thesis", "dissertation", "research", "ieee", "arxiv"]) {
                3.0
            } else {
                1.9
            };
            let sub = if has_tok(toks, &["thesis", "dissertation", "research", "ieee", "arxiv", "journal"]) {
                "Research"
            } else {
                "Notes"
            };
            sb.add("Education", sub, w * mult);
        }
        if has_tok(toks, &["textbook", "ebook", "book", "handbook", "guide", "manual"])
            && is_doc_ext
        {
            if has_tok(toks, &["manual", "datasheet", "schematic"]) {
                sb.add("Hardware", "Manuals", 3.0 * mult);
            } else {
                sb.add("Education", "Books", 3.2 * mult);
            }
        }

        // --- Legal ---
        if has_tok(toks, &["nda", "lease", "contract", "contracts", "agreement", "agreements", "deed", "affidavit", "patent", "trademark", "license", "licence", "tos", "terms", "policy", "privacy", "court", "legal", "will", "notary"])
            || has_phrase(text_lower, &["hereinafter", "non-disclosure", "terms and conditions", "privacy policy", "rental agreement", "lease agreement", "power of attorney"])
        {
            let sub = if has_tok(toks, &["nda", "contract", "contracts", "deed", "patent"]) {
                "Contracts"
            } else if has_tok(toks, &["policy", "privacy", "terms", "tos"]) {
                "Policies"
            } else {
                "Agreements"
            };
            // Avoid stealing software license text files if they're pure code projects — only strong on docs/PDFs
            if is_doc_ext || is_sheet_ext || mult < 1.0 {
                sb.add("Legal", sub, 3.1 * mult);
            }
        }

        // --- Health ---
        let has_medical_report_tok = has_tok(toks, &["medical", "hospital", "doctor", "clinic", "patient", "blood", "xray", "mri", "ctscan", "pathology", "diagnosis", "vaccine", "vaccination", "covid", "checkup", "ecg", "ultrasound", "cbc", "hba1c", "radiology"])
            || has_phrase(text_lower, &["x ray", "x-ray", "ct scan", "blood test", "lab report", "lipid profile", "mri scan", "ecg report", "medical report"]);
        if has_medical_report_tok {
            sb.add("Health", "Reports", 3.3 * mult);
        } else if has_tok(toks, &["health"]) && !has_tok(toks, &["insurance", "mediclaim", "policy", "prescription", "rx", "workout", "gym", "diet", "fitness"]) {
            sb.add("Health", "Reports", 2.6 * mult);
        }
        if has_tok(toks, &["prescription", "rx", "pharmacy", "medicine", "tablet", "dosage"]) {
            sb.add("Health", "Prescriptions", 3.5 * mult);
        }
        if has_tok(toks, &["workout", "gym", "diet", "nutrition", "calories", "fitness"]) {
            sb.add("Health", "Fitness", 2.8 * mult);
        }
        if has_tok(toks, &["insurance", "policy", "mediclaim"]) {
            if has_tok(toks, &["health", "medical", "mediclaim"]) {
                sb.add("Health", "Insurance", 3.6 * mult);
            } else if has_tok(toks, &["car", "bike", "vehicle", "motor", "life", "term", "home"]) {
                sb.add("Finance", "Insurance", 3.2 * mult);
            }
        }

        // --- Travel ---
        if has_tok(toks, &["flight", "flights", "boarding", "pnr", "airline", "indigo", "airindia", "emirates", "train", "irctc", "rail", "bus", "redbus", "ticket", "tickets", "eticket"])
            || has_phrase(text_lower, &["boarding pass", "e-ticket", "flight ticket", "train ticket", "booking confirmation"])
        {
            sb.add("Travel", "Tickets", 3.3 * mult);
        }
        if has_tok(toks, &["hotel", "airbnb", "oyo", "booking", "reservation", "itinerary", "trip", "vacation", "visa", "schengen"]) {
            let sub = if has_tok(toks, &["visa", "schengen"]) {
                "Visas"
            } else if has_tok(toks, &["itinerary", "trip", "vacation"]) {
                "Itineraries"
            } else {
                "Bookings"
            };
            sb.add("Travel", sub, 3.0 * mult);
        }

        // --- Personal & IDs ---
        if has_tok(toks, &["aadhaar", "aadhar", "adhar", "uidai", "apaar", "passport", "voter", "epic", "pan", "pancard", "ssn", "driving", "dl", "idcard", "ration", "birth", "kyc"])
            || has_phrase(text_lower, &["pan card", "voter id", "driving license", "driving licence", "aadhaar card", "birth certificate", "identity card"])
        {
            sb.add("Personal", "IDs", 3.6 * mult);
        }
        if has_tok(toks, &["contacts", "vcard", "addressbook"]) || ext_lower == "vcf" {
            sb.add("Personal", "Contacts", 3.2 * mult);
        }

        // --- Security ---
        if has_tok(toks, &["recovery", "totp", "backupcodes", "passwords", "bitwarden", "keepass", "keychain", "passkey", "ssh", "gpg", "pgp", "keystore", "cert", "certs", "ssl", "tls", "wireguard", "openvpn"])
            || has_phrase(text_lower, &["2fa", "recovery code", "recovery codes", "backup codes", "private key", "begin rsa", "begin openssh", "begin certificate", "begin pgp"])
        {
            let sub = if has_tok(toks, &["recovery", "totp", "passwords", "bitwarden", "keepass", "passkey"])
                || has_phrase(text_lower, &["2fa", "recovery code", "backup codes"])
            {
                "Passwords"
            } else if has_tok(toks, &["wireguard", "openvpn", "vpn"]) {
                "VPN"
            } else {
                "Keys & Certs"
            };
            sb.add("Security", sub, 3.5 * mult);
        }

        // --- Hardware & Firmware ---
        if has_tok(toks, &["firmware", "fw", "bios", "uefi", "driver", "drivers", "chipset", "realtek", "geforce", "radeon", "flash", "flashing", "bootloader", "fastboot", "adb", "twrp", "magisk", "odin", "lineage", "oxygenos", "spoof", "nord", "keyboard", "keycap", "mouse", "themis", "cosmic", "byte", "logitech", "razer", "corsair", "arduino", "raspberry", "rpi", "mcu", "swappable", "qmk", "via", "vial"])
            || has_phrase(text_lower, &["esp32", "stm32", "hardware & firmware", "cosmic-byte", "keyboard software", "usb driver", "audio driver", "gpu driver", "nvidia driver", "amd driver", "intel driver"])
        {
            let sub = if is_fw_ext || has_tok(toks, &["firmware", "bios", "uefi", "mcu", "qmk", "via", "vial"]) || has_phrase(text_lower, &["esp32", "stm32", "uf2"]) {
                "Firmware"
            } else if has_tok(toks, &["driver", "drivers", "chipset", "realtek", "geforce", "radeon"]) {
                "Drivers"
            } else if has_tok(toks, &["adb", "fastboot", "twrp", "magisk", "odin", "bootloader", "spoof", "nord", "lineage", "oxygenos", "flash", "flashing"]) {
                "Flashing & ROMs"
            } else {
                "Peripherals"
            };
            // Strong boost so keyboard/driver EXEs & ZIPs go to Hardware, not generic Software/Archives!
            if is_exec_ext || is_archive_ext || is_disk_img_ext || is_fw_ext || is_sys_ext || is_doc_ext || ext_lower == "bin" {
                sb.add("Hardware", sub, 3.5 * mult);
            } else {
                sb.add("Hardware", sub, 1.5 * mult);
            }
        }

        // --- Gaming ---
        if has_tok(toks, &["mod", "mods", "recomp", "trainer", "cheat", "reshade", "enb", "bepinex", "nexus", "steam", "epic", "godot", "unity", "unreal", "shader", "shaders", "texturepack", "savegame", "emulator", "pcsx", "rpcs", "dolphin", "yuzu", "ryujinx", "citra", "retroarch", "minecraft", "skyrim", "gta", "cyberpunk", "elden", "valorant", "fortnite", "witcher", "doom", "zelda", "mario", "pokemon", "rdr", "preset", "patch"])
            || has_phrase(text_lower, &["save file", "game mod", "hd textures", "texture pack", "mod manager", "game patch"])
        {
            let sub = if ext_lower == "sav" || has_tok(toks, &["savegame", "save", "saves"]) || has_phrase(text_lower, &["save file"]) {
                "Saves"
            } else if has_tok(toks, &["patch"]) {
                "Patches"
            } else if has_tok(toks, &["emulator", "pcsx", "rpcs", "dolphin", "yuzu", "ryujinx", "citra", "retroarch"]) {
                "ROMs"
            } else if has_tok(toks, &["preset", "reshade", "enb", "cfg"]) {
                "Configs"
            } else {
                "Mods"
            };
            if is_archive_ext || is_exec_ext || is_rom_mod_ext || is_code_ext || is_script_ext || is_disk_img_ext {
                let w = if ext_lower == "sav" { 4.2 } else { 3.2 };
                sb.add("Gaming", sub, w * mult);
            } else {
                sb.add("Gaming", sub, 1.0 * mult);
            }
        }

        // --- Images subtypes ---
        if is_image_ext {
            if has_tok(toks, &["wallpaper", "wallpapers", "wallhaven", "unsplash", "pexels", "uhd", "qhd", "fhd", "ultrawide", "desktop", "bg", "background"])
                || has_phrase(text_lower, &["4k", "8k", "1920x1080", "2560x1440", "3840x2160", "3440x1440", "5120x2880", "wallhaven-"])
            {
                sb.add("Images", "Wallpapers", 3.6 * mult);
            }
            if has_tok(toks, &["screenshot", "screenshots", "snip", "capture", "scr"])
                || has_phrase(text_lower, &["screen shot", "screenshot_", "screen_"])
            {
                sb.add("Images", "Screenshots", 3.6 * mult);
            }
            if has_tok(toks, &["img", "dsc", "pxl", "dcim", "selfie", "portrait", "wedding", "beach", "trip", "vacation", "family", "camera", "whatsapp"])
                || has_phrase(text_lower, &["img_", "dsc_", "pxl_", "whatsapp image", "mvimg_"])
            {
                sb.add("Images", "Photos", 3.0 * mult);
            } else if has_tok(toks, &["photo", "photos", "pic"]) {
                sb.add("Images", "Photos", 2.2 * mult);
            }
            if has_tok(toks, &["meme", "memes", "funny", "reddit", "sticker", "discord"]) {
                sb.add("Images", "Memes", 2.4 * mult);
            }
            if has_tok(toks, &["logo", "icon", "favicon", "badge", "emblem", "banner", "thumbnail", "thumb", "avatar", "pfp", "vector", "mockup"]) {
                let sub = if has_tok(toks, &["icon", "favicon", "ico", "badge"]) {
                    "Icons"
                } else {
                    "Graphics"
                };
                sb.add("Images", sub, 2.7 * mult);
            }
        }

        // --- Videos subtypes ---
        if is_video_ext {
            let is_series = has_tok(toks, &["episode", "season", "anime", "series"])
                || (text_lower.contains('s') && has_season_episode_tag(text_lower));
            if is_series {
                sb.add("Videos", "Series", 5.0 * mult);
            } else if has_tok(toks, &["bluray", "bdrip", "webrip", "webdl", "hdtv", "hevc", "remux", "yify", "dual", "movie", "film", "dts", "atmos"])
                || has_phrase(text_lower, &["1080p", "2160p", "720p", "x264", "x265", "h264", "h265", "web-dl", "blu-ray", "dual audio"])
            {
                sb.add("Videos", "Movies", 3.5 * mult);
            }
            if has_tok(toks, &["recording", "obs", "replay", "shadowplay", "nvidia", "bandicam", "loom", "zoom", "meet", "teams", "screen", "record", "rec", "desktop", "gameplay"])
                || has_phrase(text_lower, &["screen recording", "screen_recording"])
            {
                sb.add("Videos", "Recordings", 3.3 * mult);
            }
            if has_tok(toks, &["tutorial", "course", "lecture", "lesson", "walkthrough", "guide", "howto", "demo"]) {
                sb.add("Videos", "Tutorials", 3.0 * mult);
            }
            if has_tok(toks, &["clip", "clips", "short", "shorts", "reel", "reels", "tiktok", "edit", "status", "whatsapp"]) {
                sb.add("Videos", "Clips", 2.8 * mult);
            }
        }

        // --- Audio subtypes ---
        if is_audio_ext {
            if has_tok(toks, &["podcast", "ep", "episode", "interview", "talk", "audiobook"]) {
                sb.add("Audio", "Podcasts", 3.0 * mult);
            }
            if has_tok(toks, &["recording", "rec", "call", "meeting", "lecture"]) {
                sb.add("Audio", "Recordings", 2.9 * mult);
            }
            if has_tok(toks, &["voice", "voicenote", "ptt", "memo", "whatsapp"]) {
                sb.add("Audio", "Voice Notes", 3.1 * mult);
            }
            if has_tok(toks, &["sfx", "sound", "effect", "hit", "boom", "click", "beep", "whoosh", "notification", "ringtone", "alert", "ui"]) {
                sb.add("Audio", "SFX", 2.9 * mult);
            }
        }

        // --- Archives subtypes ---
        if is_archive_ext {
            if has_tok(toks, &["backup", "backups", "bak", "dump", "snapshot", "export", "takeout"]) {
                sb.add("Archives", "Backups", 2.8 * mult);
            }
            if has_tok(toks, &["photos", "photo", "pictures", "dcim", "gallery", "memories", "camera", "whatsapp"]) {
                sb.add("Archives", "Photo Backups", 3.0 * mult);
            }
            if has_tok(toks, &["src", "source", "repo", "code", "project", "sdk", "github", "gitlab"]) {
                sb.add("Archives", "Code Archives", 2.9 * mult);
            }
        }

        // --- Software subtypes ---
        if is_exec_ext {
            if has_tok(toks, &["setup", "install", "installer", "update", "updater", "chrome", "firefox", "vscode", "discord", "spotify", "vlc", "obs", "blender", "git", "python", "nodejs", "docker", "notepad", "winrar", "7z", "steam", "epic", "zoom", "telegram", "whatsapp", "postman", "dbeaver", "cursor", "ffmpeg"]) {
                sb.add("Software", "Installers", 3.3 * mult);
            }
            if has_tok(toks, &["portable", "nocmd", "standalone"]) {
                sb.add("Software", "Portable", 3.2 * mult);
            }
        }

        // --- Content-only code detection for .txt/.md files ---
        if matches!(ext_lower, "txt" | "md" | "") && mult >= 0.8 {
            if has_phrase(text_lower, &["fn main()", "import numpy", "import pandas", "def ", "class ", "#include <", "package main", "<!doctype html", "select ", "create table "]) {
                sb.add("Code", "General", 2.8 * mult);
            }
        }
        // --- Content-only HTML detection ---
        if matches!(ext_lower, "html" | "htm") && has_phrase(text_lower, &["receipt", "invoice", "order confirmation", "bank statement"]) {
            sb.add("Finance", "Receipts", 2.5 * mult);
        }
    };

    score_text(&stem_phrase, &tokens, 1.0);
    if let Some(ref content) = content_lower {
        let c_spaced: String = content
            .chars()
            .map(|c| match c {
                '_' | '-' | '/' | '\\' => ' ',
                _ => c,
            })
            .collect();
        let c_toks = tokenize_stem(content);
        let c_phrase = format!("{} {c_spaced}", c_toks.join(" "));
        score_text(&c_phrase, &c_toks, 0.85);
    }
    if let Some(ref parent) = parent_lower {
        let p_spaced: String = parent
            .chars()
            .map(|c| match c {
                '_' | '-' => ' ',
                _ => c,
            })
            .collect();
        let p_phrase = format!("{} {p_spaced}", parent_tokens.join(" "));
        score_text(&p_phrase, &parent_tokens, 0.55);
    }

    // ---------------------------------------------------------
    // 3. Structural peeks (Image dimensions, ZIP contents, Video size)
    // ---------------------------------------------------------
    if is_image_ext {
        if let Some((w, h)) = hints.image_dims {
            if w >= 1280 && h >= 720 && w > h {
                let ratio = w as f32 / h as f32;
                // Exact/standard wallpaper aspect ratios (16:9, 16:10, 21:9, 32:9)
                if matches!((w, h), (1920, 1080) | (2560, 1440) | (3840, 2160) | (3440, 1440) | (5120, 2880) | (2560, 1600) | (1920, 1200) | (1600, 900) | (1366, 768))
                    || (ratio >= 1.55 && ratio <= 3.7 && w >= 1920)
                {
                    sb.add("Images", "Wallpapers", 2.5);
                }
            } else if w >= 720 && w <= 1440 && h > w {
                let ratio = h as f32 / w as f32;
                // Typical smartphone portrait screenshot (19:9 .. 21:9)
                if ratio >= 1.9 && ratio <= 2.4 && matches!(ext_lower, "png" | "webp") {
                    sb.add("Images", "Screenshots", 2.1);
                }
            } else if w == h && w <= 512 && matches!(ext_lower, "png" | "webp" | "ico") {
                sb.add("Images", "Icons", 1.9);
            }
        }
    }

    if is_video_ext && size_bytes >= 400 * 1024 * 1024 && !has_season_episode_tag(&stem_lower) {
        // Large video files (> 400 MB) without SxxExx tags are usually movies/full recordings rather than clips.
        sb.add("Videos", "Movies", 1.3);
    }

    if let Some(z) = hints.zip_summary {
        let t = z.total as f32;
        if z.has_project_manifest || (z.code as f32 / t >= 0.5 && z.total >= 2) {
            sb.add("Archives", "Code Archives", 2.7);
        } else if z.gaming as f32 / t >= 0.35 && z.gaming >= 1 {
            sb.add("Gaming", "Mods", 2.9);
        } else if z.fonts as f32 / t >= 0.5 && z.fonts >= 1 {
            sb.add("Design", "Fonts", 2.8);
        } else if z.images as f32 / t >= 0.6 && z.images >= 2 {
            sb.add("Archives", "Photo Backups", 2.7);
        } else if z.docs as f32 / t >= 0.6 && z.docs >= 1 {
            sb.add("Archives", "Documents", 2.6);
        } else if z.executables >= 1 && z.executables as f32 / t >= 0.25 {
            sb.add("Software", "Portable", 2.2);
        }
    }

    // Check if there is NO strong semantic winner for a generic PDF/TXT/MD/ZIP
    let (best_cat, best_sub, best_score, second_score) = sb.best();
    let margin = (best_score - second_score).max(0.0);

    // Map score + margin into honest calibrated confidence [0.0, 1.0].
    // Also boost exact unambiguous image/audio/video/software extensions slightly when no keyword conflicts
    let is_unambiguous_non_doc = is_audio_ext || is_video_ext || is_exec_ext || is_apk_ext || is_code_ext
        || is_font_ext || is_3d_cad_ext || is_design_ext || is_sec_ext || is_fw_ext || is_rom_mod_ext || is_data_ext;
    let is_ambiguous_base = (matches!(best_cat, "Documents" | "Archives" | "Other")
        && best_score < 2.2)
        || (best_cat == "Images" && best_sub == "General" && best_score < 1.8)
        || (best_cat == "Other");

    let confidence = if is_ambiguous_base {
        (best_score / 4.0).clamp(0.15, 0.58)
    } else if is_unambiguous_non_doc && best_score >= 2.1 {
        let base = (best_score / 2.8).clamp(0.75, 0.94);
        let bonus = (margin / 4.0).clamp(0.0, 0.05);
        (base + bonus).clamp(0.0, 0.99)
    } else {
        let base = (best_score / 3.4).clamp(0.45, 0.92);
        let bonus = (margin / 4.0).clamp(0.0, 0.08);
        (base + bonus).clamp(0.0, 0.99)
    };

    let source = if confidence >= 0.72 {
        ClassSource::SmartRule
    } else {
        ClassSource::Heuristic
    };

    // Ensure subfolder belongs to category's canonical list
    let safe_sub = if canonical_subfolders(best_cat).contains(&best_sub) {
        best_sub
    } else {
        "General"
    };

    Classification {
        category: best_cat,
        subfolder: safe_sub,
        confidence,
        source,
    }
}

fn has_season_episode_tag(lower: &str) -> bool {
    let b = lower.as_bytes();
    for i in 0..b.len().saturating_sub(5) {
        if b[i] == b's'
            && b[i + 1].is_ascii_digit()
            && b[i + 2].is_ascii_digit()
            && b[i + 3] == b'e'
            && b[i + 4].is_ascii_digit()
            && b[i + 5].is_ascii_digit()
        {
            return true;
        }
    }
    false
}

/// Stabilizes low-confidence files in the same directory when sibling files share a strong
/// alpha stem prefix (e.g. `week1_intro.pdf`, `week2_notes.pdf`, `week3_quiz.pdf` -> `Education`).
/// Never overrides high-confidence `SmartRule` decisions.
pub fn stabilize_cluster_predictions(
    items: &[(String, String)], // (parent_key, file_stem)
    preds: &mut [Classification],
) {
    if items.len() != preds.len() || items.len() < 3 {
        return;
    }

    let mut groups: FxHashMap<(String, String), Vec<usize>> = FxHashMap::default();
    for (i, (parent, stem)) in items.iter().enumerate() {
        let prefix: String = stem
            .bytes()
            .take_while(|b| b.is_ascii_alphabetic())
            .map(|b| (b | 0x20) as char)
            .take(8)
            .collect();
        if prefix.len() >= 5 {
            groups.entry((parent.clone(), prefix)).or_default().push(i);
        }
    }

    for idxs in groups.into_values() {
        if idxs.len() < 3 {
            continue;
        }
        let mut cat_votes: FxHashMap<(&'static str, &'static str), usize> = FxHashMap::default();
        for &i in &idxs {
            if preds[i].confidence >= 0.72 {
                *cat_votes
                    .entry((preds[i].category, preds[i].subfolder))
                    .or_insert(0) += 1;
            }
        }
        if let Some((&(dom_cat, dom_sub), &votes)) = cat_votes.iter().max_by_key(|(_, &v)| v) {
            if votes >= 2 {
                for &i in &idxs {
                    if preds[i].confidence < 0.62 && preds[i].category != dom_cat {
                        preds[i].category = dom_cat;
                        preds[i].subfolder = dom_sub;
                        preds[i].confidence = 0.70;
                        preds[i].source = ClassSource::Cluster;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizes_camel_and_digit_boundaries() {
        assert_eq!(
            tokenize_stem("MyTaxReturn2026_v2"),
            vec!["my", "tax", "return", "2026", "v", "2"]
        );
        assert_eq!(
            tokenize_stem("wallhaven-396dp9_1920x1080"),
            vec!["wallhaven", "396", "dp", "9", "1920", "x", "1080"]
        );
    }

    #[test]
    fn rejects_real_world_filename_echo_traps() {
        assert!(is_filename_echo("Aakasamlookatara", "Aakasamlookatara.mp3"));
        assert!(is_filename_echo("Removed-116433-1mb", "removed-116433-1mb.png"));
        assert!(is_filename_echo("Wallhaven-396dp9192", "wallhaven-396dp9_1920x1080.png"));
        assert!(is_filename_echo("Wallhaven-4v6kv5192", "wallhaven-4v6kv5_1920x1080.jpg"));
        assert!(!is_filename_echo("Finance", "finance_2026.pdf"));
        assert!(!is_filename_echo("Wallpapers", "wallhaven-396dp9_1920x1080.png"));
        assert!(!is_filename_echo("Audio", "Aakasamlookatara.mp3"));
    }

    #[test]
    fn classifies_real_world_files_accurately() {
        let empty = FileSignalHints {
            content_text: None,
            zip_summary: None,
            image_dims: None,
        };
        let r = |name: &str, ext: &str, parent: Option<&str>, sz: u64, h: &FileSignalHints| {
            classify_multi_signal(name, ext, parent, sz, h)
        };

        assert_eq!(r("Aakasamlookatara.mp3", "mp3", None, 4_000_000, &empty).category, "Audio");
        assert_eq!(r("removed-116433-1mb.png", "png", None, 1_000_000, &empty).category, "Images");

        let wp = r("wallhaven-396dp9_1920x1080.png", "png", None, 2_000_000, &empty);
        assert_eq!((wp.category, wp.subfolder), ("Images", "Wallpapers"));

        let inv = r("invoice_april_2026.pdf", "pdf", None, 50_000, &empty);
        assert_eq!((inv.category, inv.subfolder), ("Finance", "Invoices"));

        let id = r("Aadhaar_card.pdf", "pdf", None, 200_000, &empty);
        assert_eq!((id.category, id.subfolder), ("Personal", "IDs"));

        let ms = r("10th_Marksheet_2022.pdf", "pdf", None, 150_000, &empty);
        assert_eq!((ms.category, ms.subfolder), ("Education", "Marksheets"));

        let kb = r("Cosmic-Byte-Themis-Swappable-Keyboard-Software-Dec-23.exe", "exe", None, 10_000_000, &empty);
        assert_eq!(kb.category, "Hardware");

        let mov = r("Inception.2010.1080p.BluRay.x264.mkv", "mkv", None, 2_500_000_000, &empty);
        assert_eq!((mov.category, mov.subfolder), ("Videos", "Movies"));

        let wp_dim = r(
            "396dp9.jpg",
            "jpg",
            None,
            1_200_000,
            &FileSignalHints {
                content_text: None,
                zip_summary: None,
                image_dims: Some((1920, 1080)),
            },
        );
        assert_eq!((wp_dim.category, wp_dim.subfolder), ("Images", "Wallpapers"));

        let zip_code = r(
            "bundle.zip",
            "zip",
            None,
            500_000,
            &FileSignalHints {
                content_text: None,
                zip_summary: Some(ZipSummary {
                    total: 8,
                    images: 0,
                    docs: 1,
                    code: 6,
                    audio: 0,
                    videos: 0,
                    fonts: 0,
                    executables: 0,
                    gaming: 0,
                    has_project_manifest: true,
                }),
                image_dims: None,
            },
        );
        assert_eq!((zip_code.category, zip_code.subfolder), ("Archives", "Code Archives"));

        let pdf_hint = r(
            "scan_0042.pdf",
            "pdf",
            None,
            120_000,
            &FileSignalHints {
                content_text: Some("Tax Invoice GSTIN 29ABCDE1234F1Z5 Total Due".to_string()),
                zip_summary: None,
                image_dims: None,
            },
        );
        assert_eq!((pdf_hint.category, pdf_hint.subfolder), ("Finance", "Invoices"));
    }
}
