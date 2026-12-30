use crate::ai;
use crate::classifier::{
    self, classify_multi_signal, gather_signal_hints, is_filename_echo, CANONICAL_CATEGORIES,
};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

struct EvalCase {
    name: &'static str,
    parent: Option<&'static str>,
    size_bytes: u64,
    expected_cat: &'static str,
    expected_sub: &'static str,
    kind: EvalFixture,
}

enum EvalFixture {
    Empty,
    Text(&'static str),
    PdfTitle(&'static str),
    PngDims(u32, u32),
    ZipEntries(&'static [&'static str]),
}

fn build_synthetic_png(path: &Path, w: u32, h: u32) {
    let mut b = Vec::with_capacity(32);
    b.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    b.extend_from_slice(&13u32.to_be_bytes());
    b.extend_from_slice(b"IHDR");
    b.extend_from_slice(&w.to_be_bytes());
    b.extend_from_slice(&h.to_be_bytes());
    b.extend_from_slice(&[8, 6, 0, 0, 0]);
    b.extend_from_slice(&[0, 0, 0, 0]);
    let _ = fs::write(path, b);
}

fn build_synthetic_pdf(path: &Path, title: &str) {
    let body = format!(
        "%PDF-1.4\n1 0 obj\n<< /Title ({title}) /Producer (Eval) >>\nendobj\n%%EOF\n"
    );
    let _ = fs::write(path, body);
}

fn build_synthetic_stored_zip(path: &Path, entries: &[&str]) {
    let mut f = match File::create(path) {
        Ok(f) => f,
        Err(_) => return,
    };
    for name in entries {
        let nb = name.as_bytes();
        let data = b"x";
        let mut hdr = Vec::with_capacity(30 + nb.len() + data.len());
        hdr.extend_from_slice(b"PK\x03\x04");
        hdr.extend_from_slice(&20u16.to_le_bytes()); // version
        hdr.extend_from_slice(&0u16.to_le_bytes()); // flags
        hdr.extend_from_slice(&0u16.to_le_bytes()); // method = store
        hdr.extend_from_slice(&0u16.to_le_bytes()); // mod time
        hdr.extend_from_slice(&0u16.to_le_bytes()); // mod date
        hdr.extend_from_slice(&0u32.to_le_bytes()); // crc
        hdr.extend_from_slice(&(data.len() as u32).to_le_bytes()); // comp size
        hdr.extend_from_slice(&(data.len() as u32).to_le_bytes()); // uncomp size
        hdr.extend_from_slice(&(nb.len() as u16).to_le_bytes()); // name len
        hdr.extend_from_slice(&0u16.to_le_bytes()); // extra len
        hdr.extend_from_slice(nb);
        hdr.extend_from_slice(data);
        let _ = f.write_all(&hdr);
    }
}

fn eval_cases() -> Vec<EvalCase> {
    use EvalFixture::{Empty, PdfTitle, PngDims, Text, ZipEntries};
    vec![
        // Real-world Downloads garbage-echo traps!
        EvalCase { name: "Aakasamlookatara.mp3", parent: None, size_bytes: 4_200_000, expected_cat: "Audio", expected_sub: "Music", kind: Empty },
        EvalCase { name: "removed-116433-1mb.png", parent: None, size_bytes: 1_048_576, expected_cat: "Images", expected_sub: "General", kind: Empty },
        EvalCase { name: "wallhaven-396dp9_1920x1080.png", parent: None, size_bytes: 2_300_000, expected_cat: "Images", expected_sub: "Wallpapers", kind: Empty },
        EvalCase { name: "wallhaven-4v6kv5_1920x1080.jpg", parent: None, size_bytes: 1_900_000, expected_cat: "Images", expected_sub: "Wallpapers", kind: Empty },
        EvalCase { name: "wallhaven-7jojoy1920x1080.png", parent: None, size_bytes: 2_500_000, expected_cat: "Images", expected_sub: "Wallpapers", kind: Empty },
        EvalCase { name: "Cosmic-Byte-Themis-Swappable-Keyboard-Software-Dec-23.exe", parent: None, size_bytes: 12_000_000, expected_cat: "Hardware", expected_sub: "Peripherals", kind: Empty },
        EvalCase { name: "Nord_5_OxygenOS_Flash.zip", parent: Some("Hardware & Firmware"), size_bytes: 4_000_000_000, expected_cat: "Hardware", expected_sub: "Flashing & ROMs", kind: Empty },
        // Finance
        EvalCase { name: "invoice_april_2026.pdf", parent: None, size_bytes: 45_000, expected_cat: "Finance", expected_sub: "Invoices", kind: Empty },
        EvalCase { name: "amazon_order_receipt.pdf", parent: None, size_bytes: 38_000, expected_cat: "Finance", expected_sub: "Receipts", kind: Empty },
        EvalCase { name: "ITR_AY_2026_Form16.pdf", parent: None, size_bytes: 90_000, expected_cat: "Finance", expected_sub: "Tax", kind: Empty },
        EvalCase { name: "HDFC_Bank_Statement_Oct.pdf", parent: None, size_bytes: 120_000, expected_cat: "Finance", expected_sub: "Banking", kind: Empty },
        EvalCase { name: "Payslip_March_2026.pdf", parent: None, size_bytes: 60_000, expected_cat: "Finance", expected_sub: "Payslips", kind: Empty },
        EvalCase { name: "Monthly_Budget_2026.xlsx", parent: None, size_bytes: 28_000, expected_cat: "Finance", expected_sub: "Budgets", kind: Empty },
        EvalCase { name: "Zerodha_Portfolio_Report.pdf", parent: None, size_bytes: 85_000, expected_cat: "Finance", expected_sub: "Investments", kind: Empty },
        EvalCase { name: "Car_Insurance_Renewal.pdf", parent: None, size_bytes: 110_000, expected_cat: "Finance", expected_sub: "Insurance", kind: Empty },
        // Education
        EvalCase { name: "10th_Marksheet.pdf", parent: None, size_bytes: 180_000, expected_cat: "Education", expected_sub: "Marksheets", kind: Empty },
        EvalCase { name: "Bonafide_Certificate.pdf", parent: None, size_bytes: 130_000, expected_cat: "Education", expected_sub: "Certificates", kind: Empty },
        EvalCase { name: "DSA_Assignment_03.pdf", parent: None, size_bytes: 210_000, expected_cat: "Education", expected_sub: "Assignments", kind: Empty },
        EvalCase { name: "CS101_Syllabus_Fall.pdf", parent: None, size_bytes: 95_000, expected_cat: "Education", expected_sub: "Syllabus", kind: Empty },
        EvalCase { name: "Physics_Lecture_04.pptx", parent: None, size_bytes: 3_400_000, expected_cat: "Education", expected_sub: "Lectures", kind: Empty },
        EvalCase { name: "GATE_2025_Question_Paper.pdf", parent: None, size_bytes: 450_000, expected_cat: "Education", expected_sub: "Exams", kind: Empty },
        EvalCase { name: "DBMS_Unit2_Notes.md", parent: None, size_bytes: 14_000, expected_cat: "Education", expected_sub: "Notes", kind: Empty },
        EvalCase { name: "Algorithms_Textbook.epub", parent: None, size_bytes: 8_200_000, expected_cat: "Education", expected_sub: "Books", kind: Empty },
        // Career
        EvalCase { name: "Aarav_Resume_2026.pdf", parent: None, size_bytes: 140_000, expected_cat: "Career", expected_sub: "Resumes", kind: Empty },
        EvalCase { name: "Cover_Letter_Google.docx", parent: None, size_bytes: 22_000, expected_cat: "Career", expected_sub: "Cover Letters", kind: Empty },
        EvalCase { name: "Internship_Offer_Letter.pdf", parent: None, size_bytes: 95_000, expected_cat: "Career", expected_sub: "Offers", kind: Empty },
        // Legal
        EvalCase { name: "Acme_NDA_Signed.pdf", parent: None, size_bytes: 190_000, expected_cat: "Legal", expected_sub: "Contracts", kind: Empty },
        EvalCase { name: "Apartment_Lease_Agreement.pdf", parent: None, size_bytes: 260_000, expected_cat: "Legal", expected_sub: "Agreements", kind: Empty },
        EvalCase { name: "Privacy_Policy_v2.pdf", parent: None, size_bytes: 75_000, expected_cat: "Legal", expected_sub: "Policies", kind: Empty },
        // Health
        EvalCase { name: "Blood_Test_Report_Dec.pdf", parent: None, size_bytes: 145_000, expected_cat: "Health", expected_sub: "Reports", kind: Empty },
        EvalCase { name: "Dr_Sharma_Prescription.pdf", parent: None, size_bytes: 88_000, expected_cat: "Health", expected_sub: "Prescriptions", kind: Empty },
        EvalCase { name: "Mediclaim_Health_Insurance.pdf", parent: None, size_bytes: 310_000, expected_cat: "Health", expected_sub: "Insurance", kind: Empty },
        EvalCase { name: "Gym_Workout_Plan.xlsx", parent: None, size_bytes: 19_000, expected_cat: "Health", expected_sub: "Fitness", kind: Empty },
        // Travel
        EvalCase { name: "IndiGo_Flight_Ticket_DEL_BLR.pdf", parent: None, size_bytes: 120_000, expected_cat: "Travel", expected_sub: "Tickets", kind: Empty },
        EvalCase { name: "IRCTC_Train_PNR_8421.pdf", parent: None, size_bytes: 80_000, expected_cat: "Travel", expected_sub: "Tickets", kind: Empty },
        EvalCase { name: "Airbnb_Goa_Booking.pdf", parent: None, size_bytes: 160_000, expected_cat: "Travel", expected_sub: "Bookings", kind: Empty },
        EvalCase { name: "Schengen_Visa_Appointment.pdf", parent: None, size_bytes: 105_000, expected_cat: "Travel", expected_sub: "Visas", kind: Empty },
        // Personal & IDs
        EvalCase { name: "Aadhaar_Card_Front.pdf", parent: None, size_bytes: 300_000, expected_cat: "Personal", expected_sub: "IDs", kind: Empty },
        EvalCase { name: "PAN_Card_Scan.pdf", parent: None, size_bytes: 210_000, expected_cat: "Personal", expected_sub: "IDs", kind: Empty },
        EvalCase { name: "Passport_Renewal_Copy.pdf", parent: None, size_bytes: 520_000, expected_cat: "Personal", expected_sub: "IDs", kind: Empty },
        EvalCase { name: "friends_backup.vcf", parent: None, size_bytes: 12_000, expected_cat: "Personal", expected_sub: "Contacts", kind: Empty },
        // Security
        EvalCase { name: "server_prod.pem", parent: None, size_bytes: 2_000, expected_cat: "Security", expected_sub: "Keys & Certs", kind: Empty },
        EvalCase { name: "vault_backup.kdbx", parent: None, size_bytes: 64_000, expected_cat: "Security", expected_sub: "Passwords", kind: Empty },
        EvalCase { name: "office_home.ovpn", parent: None, size_bytes: 4_500, expected_cat: "Security", expected_sub: "VPN", kind: Empty },
        EvalCase { name: "github-recovery-codes.txt", parent: None, size_bytes: 350, expected_cat: "Security", expected_sub: "Passwords", kind: Text("12ab-34cd 56ef-78gh") },
        // Images (including raw dimension peeks!)
        EvalCase { name: "IMG_4821.jpg", parent: None, size_bytes: 3_100_000, expected_cat: "Images", expected_sub: "Photos", kind: Empty },
        EvalCase { name: "Screenshot_20261228_1130.png", parent: None, size_bytes: 420_000, expected_cat: "Images", expected_sub: "Screenshots", kind: Empty },
        EvalCase { name: "abc99.png", parent: None, size_bytes: 1_800_000, expected_cat: "Images", expected_sub: "Wallpapers", kind: PngDims(1920, 1080) },
        EvalCase { name: "cap_88.png", parent: None, size_bytes: 520_000, expected_cat: "Images", expected_sub: "Screenshots", kind: PngDims(1080, 2400) },
        EvalCase { name: "btn_art.png", parent: None, size_bytes: 18_000, expected_cat: "Images", expected_sub: "Icons", kind: PngDims(256, 256) },
        EvalCase { name: "app_logo.png", parent: None, size_bytes: 42_000, expected_cat: "Images", expected_sub: "Graphics", kind: Empty },
        // Videos & Audio
        EvalCase { name: "Inception.2010.1080p.BluRay.x264.mkv", parent: None, size_bytes: 2_800_000_000, expected_cat: "Videos", expected_sub: "Movies", kind: Empty },
        EvalCase { name: "Dark.S02E05.1080p.WEB-DL.mkv", parent: None, size_bytes: 1_100_000_000, expected_cat: "Videos", expected_sub: "Series", kind: Empty },
        EvalCase { name: "OBS_Screen_Recording_2026.mp4", parent: None, size_bytes: 95_000_000, expected_cat: "Videos", expected_sub: "Recordings", kind: Empty },
        EvalCase { name: "Rust_Borrow_Checker_Tutorial.mp4", parent: None, size_bytes: 140_000_000, expected_cat: "Videos", expected_sub: "Tutorials", kind: Empty },
        EvalCase { name: "Lex_Fridman_Podcast_Ep412.mp3", parent: None, size_bytes: 98_000_000, expected_cat: "Audio", expected_sub: "Podcasts", kind: Empty },
        EvalCase { name: "PTT-20261201-WA0004.opus", parent: None, size_bytes: 120_000, expected_cat: "Audio", expected_sub: "Voice Notes", kind: Empty },
        EvalCase { name: "ui_click_sfx.wav", parent: None, size_bytes: 34_000, expected_cat: "Audio", expected_sub: "SFX", kind: Empty },
        // Software, Hardware, Gaming
        EvalCase { name: "ChromeSetup.exe", parent: None, size_bytes: 1_400_000, expected_cat: "Software", expected_sub: "Installers", kind: Empty },
        EvalCase { name: "file-sorter-android.apk", parent: None, size_bytes: 9_698_090, expected_cat: "Software", expected_sub: "Android APKs", kind: Empty },
        EvalCase { name: "nvidia_driver_566.exe", parent: None, size_bytes: 680_000_000, expected_cat: "Hardware", expected_sub: "Drivers", kind: Empty },
        EvalCase { name: "esp32_blink.uf2", parent: None, size_bytes: 240_000, expected_cat: "Hardware", expected_sub: "Firmware", kind: Empty },
        EvalCase { name: "skyrim_hd_textures_mod.zip", parent: None, size_bytes: 450_000_000, expected_cat: "Gaming", expected_sub: "Mods", kind: Empty },
        EvalCase { name: "zelda_slot1.sav", parent: None, size_bytes: 64_000, expected_cat: "Gaming", expected_sub: "Saves", kind: Empty },
        // Code, Data, Design
        EvalCase { name: "scraper.py", parent: None, size_bytes: 4_800, expected_cat: "Code", expected_sub: "Python", kind: Empty },
        EvalCase { name: "analysis.ipynb", parent: None, size_bytes: 22_000, expected_cat: "Code", expected_sub: "Notebooks", kind: Empty },
        EvalCase { name: "customers.sqlite3", parent: None, size_bytes: 1_500_000, expected_cat: "Data", expected_sub: "Databases", kind: Empty },
        EvalCase { name: "sales_2026.parquet", parent: None, size_bytes: 8_500_000, expected_cat: "Data", expected_sub: "Datasets", kind: Empty },
        EvalCase { name: "gear_mount.stl", parent: None, size_bytes: 640_000, expected_cat: "Design", expected_sub: "3D Models", kind: Empty },
        EvalCase { name: "Inter-Bold.woff2", parent: None, size_bytes: 108_000, expected_cat: "Design", expected_sub: "Fonts", kind: Empty },
        EvalCase { name: "poster_final.psd", parent: None, size_bytes: 25_000_000, expected_cat: "Design", expected_sub: "Projects", kind: Empty },
        // Content peeks on ambiguous generic filenames!
        EvalCase { name: "scan_0042.pdf", parent: None, size_bytes: 120_000, expected_cat: "Finance", expected_sub: "Invoices", kind: PdfTitle("Tax Invoice #4821 April 2026") },
        EvalCase { name: "doc_99.pdf", parent: None, size_bytes: 95_000, expected_cat: "Travel", expected_sub: "Tickets", kind: PdfTitle("IndiGo Boarding Pass PNR XY92K") },
        EvalCase { name: "note_77.txt", parent: None, size_bytes: 400, expected_cat: "Security", expected_sub: "Keys & Certs", kind: Text("-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjE=") },
        EvalCase { name: "stuff.txt", parent: None, size_bytes: 600, expected_cat: "Finance", expected_sub: "Invoices", kind: Text("INVOICE #2026-99\nBill To: Acme Corp\nGSTIN: 29ABCDE1234F1Z5\nSubtotal: 4000\nTotal Due: 4720") },
        EvalCase { name: "untitled_1.txt", parent: None, size_bytes: 500, expected_cat: "Code", expected_sub: "General", kind: Text("import pandas as pd\nimport numpy as np\ndf = pd.read_csv('x.csv')\n") },
        // Real ZIP internal header peeks on completely generic names!
        EvalCase { name: "download1.zip", parent: None, size_bytes: 1_200_000, expected_cat: "Archives", expected_sub: "Photo Backups", kind: ZipEntries(&["IMG_01.jpg", "IMG_02.jpg", "IMG_03.png", "IMG_04.heic"]) },
        EvalCase { name: "download2.zip", parent: None, size_bytes: 500_000, expected_cat: "Archives", expected_sub: "Code Archives", kind: ZipEntries(&["app/Cargo.toml", "app/src/main.rs", "app/src/lib.rs"]) },
        EvalCase { name: "download3.zip", parent: None, size_bytes: 800_000, expected_cat: "Archives", expected_sub: "Documents", kind: ZipEntries(&["report.pdf", "notes.docx", "summary.txt"]) },
        EvalCase { name: "download4.zip", parent: None, size_bytes: 900_000, expected_cat: "Gaming", expected_sub: "Mods", kind: ZipEntries(&["textures/sky.pak", "plugin.esp"]) },
        EvalCase { name: "download5.zip", parent: None, size_bytes: 400_000, expected_cat: "Design", expected_sub: "Fonts", kind: ZipEntries(&["Roboto-Regular.ttf", "Roboto-Bold.ttf", "Roboto-Italic.otf"]) },
        // Truly ambiguous file for testing SmolLM2 360M constrained logit scoring!
        EvalCase { name: "quarterly_earnings_q4.pdf", parent: None, size_bytes: 200_000, expected_cat: "Finance", expected_sub: "General", kind: Empty },
        EvalCase { name: "x_ray_chest_left.jpg", parent: None, size_bytes: 400_000, expected_cat: "Health", expected_sub: "Reports", kind: Empty },
        // Held-out real-world generalization suite (added after round 1!)
        EvalCase { name: "My_Tax_Filing_FY25_26.pdf", parent: None, size_bytes: 180_000, expected_cat: "Finance", expected_sub: "Tax", kind: Empty },
        EvalCase { name: "OfferLetter_Microsoft_SWE.pdf", parent: None, size_bytes: 95_000, expected_cat: "Career", expected_sub: "Offers", kind: Empty },
        EvalCase { name: "BloodTest_LipidProfile.pdf", parent: None, size_bytes: 130_000, expected_cat: "Health", expected_sub: "Reports", kind: Empty },
        EvalCase { name: "RentalAgreement_2026.docx", parent: None, size_bytes: 64_000, expected_cat: "Legal", expected_sub: "Agreements", kind: Empty },
        EvalCase { name: "BoardingPass_AI503.pdf", parent: None, size_bytes: 72_000, expected_cat: "Travel", expected_sub: "Tickets", kind: Empty },
        EvalCase { name: "Driving_License_Back.jpg", parent: None, size_bytes: 410_000, expected_cat: "Personal", expected_sub: "IDs", kind: Empty },
        EvalCase { name: "Realtek_Audio_Driver_Win11.zip", parent: None, size_bytes: 85_000_000, expected_cat: "Hardware", expected_sub: "Drivers", kind: Empty },
        EvalCase { name: "GTA5_NaturalVision_ReShade_Preset.zip", parent: None, size_bytes: 12_000_000, expected_cat: "Gaming", expected_sub: "Configs", kind: Empty },
        EvalCase { name: "StrangerThings.S04E09.2160p.WEB-DL.mkv", parent: None, size_bytes: 6_200_000_000, expected_cat: "Videos", expected_sub: "Series", kind: Empty },
        EvalCase { name: "house_floorplan_v3.dwg", parent: None, size_bytes: 1_900_000, expected_cat: "Design", expected_sub: "CAD", kind: Empty },
        EvalCase { name: "random_photo_9876.png", parent: None, size_bytes: 2_100_000, expected_cat: "Images", expected_sub: "Wallpapers", kind: PngDims(2560, 1440) },
        EvalCase { name: "misc_data.txt", parent: None, size_bytes: 320, expected_cat: "Travel", expected_sub: "Tickets", kind: Text("Boarding Pass\nFlight: 6E 204\nPNR: AB12CD\nDEL -> BOM") },
        EvalCase { name: "2fa_backup.txt", parent: None, size_bytes: 220, expected_cat: "Security", expected_sub: "Passwords", kind: Text("GitHub 2FA backup codes:\n1111-2222\n3333-4444") },
        EvalCase { name: "q3_reimbursement_claim.pdf", parent: None, size_bytes: 88_000, expected_cat: "Finance", expected_sub: "Receipts", kind: Empty },
    ]
}

pub fn run_eval() {
    let dir: PathBuf = std::env::temp_dir().join("file_sorter_eval_suite");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create eval dir");

    let cases = eval_cases();
    let mut paths = Vec::with_capacity(cases.len());

    for (i, c) in cases.iter().enumerate() {
        let p = dir.join(format!("{i}_{}", c.name));
        match c.kind {
            EvalFixture::Empty => {
                let _ = fs::write(&p, b"");
            }
            EvalFixture::Text(t) => {
                let _ = fs::write(&p, t.as_bytes());
            }
            EvalFixture::PdfTitle(title) => build_synthetic_pdf(&p, title),
            EvalFixture::PngDims(w, h) => build_synthetic_png(&p, w, h),
            EvalFixture::ZipEntries(entries) => build_synthetic_stored_zip(&p, entries),
        }
        paths.push(p);
    }

    let mut report = String::new();
    let mut cat_ok = 0usize;
    let mut sub_ok = 0usize;
    let mut garbage = 0usize;
    let mut misses = Vec::new();
    let mut uncertain = Vec::new();

    let t0 = Instant::now();
    for (c, p) in cases.iter().zip(paths.iter()) {
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let sz = if matches!(c.kind, EvalFixture::Empty) {
            c.size_bytes
        } else {
            fs::metadata(p).map(|m| m.len()).unwrap_or(c.size_bytes)
        };
        let hints = gather_signal_hints(p, c.name, &ext, sz);
        let pred = classify_multi_signal(c.name, &ext, c.parent, c.size_bytes, &hints);

        if !CANONICAL_CATEGORIES.contains(&pred.category)
            || is_filename_echo(pred.category, c.name)
            || is_filename_echo(pred.subfolder, c.name)
        {
            garbage += 1;
        }
        if pred.category == c.expected_cat {
            cat_ok += 1;
            if pred.subfolder == c.expected_sub {
                sub_ok += 1;
            } else {
                misses.push(format!(
                    "SUB  {}: got {}/{} (conf {:.2}), expected {}/{}",
                    c.name, pred.category, pred.subfolder, pred.confidence, c.expected_cat, c.expected_sub
                ));
            }
        } else {
            misses.push(format!(
                "CAT  {}: got {}/{} (conf {:.2}), expected {}/{}",
                c.name, pred.category, pred.subfolder, pred.confidence, c.expected_cat, c.expected_sub
            ));
        }
        if pred.confidence < 0.72 {
            uncertain.push((c, p.clone(), ext, pred, hints.content_text));
        }
    }
    let det_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total = cases.len();

    report.push_str("=== FILE SORTER SMART CLASSIFIER EVAL ===\n");
    report.push_str(&format!("Total test cases       : {total}\n"));
    report.push_str(&format!("Deterministic time     : {det_ms:.2} ms ({:.2} us/file)\n", (det_ms * 1000.0) / total as f64));
    report.push_str(&format!("Category accuracy      : {cat_ok}/{total} ({:.1}%)\n", cat_ok as f64 * 100.0 / total as f64));
    report.push_str(&format!("Cat+Subfolder accuracy : {sub_ok}/{total} ({:.1}%)\n", sub_ok as f64 * 100.0 / total as f64));
    report.push_str(&format!("Garbage/echo folders   : {garbage}/{total} ({:.1}%)\n", garbage as f64 * 100.0 / total as f64));
    report.push_str(&format!("Low-conf (sent to AI)  : {}/{total}\n", uncertain.len()));

    // Optional live SmolLM2 360M constrained logit test on uncertain cases!
    if ai::is_model_installed(&ai::MODELS[0]) && !uncertain.is_empty() {
        let t_load = Instant::now();
        match ai::LocalAiEngine::load(&ai::MODELS[0]) {
            Ok(mut engine) => {
                let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                let t_ai = Instant::now();
                let mut ai_cat_ok = cat_ok;
                let mut ai_details = Vec::new();
                for (c, _p, ext, mut pred, hint) in uncertain {
                    let prev_cat = pred.category;
                    engine.refine_classification(c.name, &ext, hint.as_deref(), &mut pred, true);
                    if prev_cat != c.expected_cat && pred.category == c.expected_cat {
                        ai_cat_ok += 1;
                    } else if prev_cat == c.expected_cat && pred.category != c.expected_cat {
                        ai_cat_ok -= 1;
                    }
                    ai_details.push(format!(
                        "  AI {}: {} -> {}/{} ({:?}, conf {:.2}) [expected {}/{}]",
                        c.name, prev_cat, pred.category, pred.subfolder, pred.source, pred.confidence, c.expected_cat, c.expected_sub
                    ));
                }
                let ai_ms = t_ai.elapsed().as_secs_f64() * 1000.0;
                report.push_str(&format!("Model load time        : {load_ms:.1} ms\n"));
                report.push_str(&format!("AI logit refine time   : {ai_ms:.1} ms\n"));
                report.push_str(&format!("Combined Cat accuracy  : {ai_cat_ok}/{total} ({:.1}%)\n", ai_cat_ok as f64 * 100.0 / total as f64));
                for d in ai_details {
                    report.push_str(&format!("{d}\n"));
                }
            }
            Err(e) => {
                report.push_str(&format!("AI load skipped: {e}\n"));
            }
        }
    }

    if !misses.is_empty() {
        report.push_str("--- MISSES ---\n");
        for m in misses {
            report.push_str(&format!("  {m}\n"));
        }
    }

    let out_path = std::env::temp_dir().join("file_sorter_eval.txt");
    let _ = fs::write(&out_path, &report);
    println!("{report}");
    let _ = fs::remove_dir_all(&dir);
}

#[allow(dead_code)]
fn _touch_reexport() {
    let _ = classifier::normalize_to_canonical("misc");
}
