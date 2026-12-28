use nom_exif::{Exif, ExifTag, MediaKind, MediaParser, MediaSource, TrackInfo, TrackInfoTag};
use std::cell::RefCell;
use std::path::Path;

#[derive(Debug, Clone, Default)]
pub struct MediaMetadata {
    pub device_name: Option<String>,
    pub capture_year_month: Option<(i32, u32)>,
}

thread_local! {
    static PARSER: RefCell<MediaParser> = RefCell::new(MediaParser::new());
}

#[inline]
pub fn is_media_extension(ext_lower: &str) -> bool {
    matches!(
        ext_lower,
        "jpg"
            | "jpeg"
            | "heic"
            | "heif"
            | "tif"
            | "tiff"
            | "png"
            | "webp"
            | "dng"
            | "cr2"
            | "nef"
            | "arw"
            | "mp4"
            | "mov"
            | "m4v"
            | "3gp"
            | "mkv"
    )
}

/// Extracts camera Make/Model and capture Year/Month from photos and videos using pure-Rust `nom-exif`.
/// Reuses a thread-local `MediaParser` buffer for maximum throughput across `rayon` workers.
pub fn read_media_metadata(path: &Path, ext_lower: &str) -> MediaMetadata {
    if !is_media_extension(ext_lower) {
        return MediaMetadata::default();
    }

    let source = match MediaSource::open(path) {
        Ok(s) => s,
        Err(_) => return MediaMetadata::default(),
    };

    PARSER.with(|cell| {
        let mut parser = cell.borrow_mut();
        match source.kind() {
            MediaKind::Image => {
                let iter = match parser.parse_exif(source) {
                    Ok(i) => i,
                    Err(_) => return MediaMetadata::default(),
                };
                let exif: Exif = iter.into();
                let make = exif
                    .get(ExifTag::Make)
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                let model = exif
                    .get(ExifTag::Model)
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                let date_str = exif
                    .get(ExifTag::DateTimeOriginal)
                    .or_else(|| exif.get(ExifTag::CreateDate))
                    .and_then(|v| v.as_str())
                    .map(str::to_string);

                MediaMetadata {
                    device_name: normalize_device_name(make.as_deref(), model.as_deref()),
                    capture_year_month: date_str.as_deref().and_then(parse_year_month),
                }
            }
            MediaKind::Track => {
                let info: TrackInfo = match parser.parse_track(source) {
                    Ok(t) => t,
                    Err(_) => return MediaMetadata::default(),
                };
                let make = info
                    .get(TrackInfoTag::Make)
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                let model = info
                    .get(TrackInfoTag::Model)
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                let date_val = info
                    .get(TrackInfoTag::CreateDate)
                    .map(|v| format!("{v}"));

                MediaMetadata {
                    device_name: normalize_device_name(make.as_deref(), model.as_deref()),
                    capture_year_month: date_val.as_deref().and_then(parse_year_month),
                }
            }
        }
    })
}

/// Normalizes Make + Model into a clean Windows-safe folder name.
/// Prevents duplicates like "Apple Apple iPhone 15 Pro" -> "Apple iPhone 15 Pro".
pub fn normalize_device_name(make: Option<&str>, model: Option<&str>) -> Option<String> {
    let clean_make = make.map(clean_field).filter(|s| !s.is_empty());
    let clean_model = model.map(clean_field).filter(|s| !s.is_empty());

    let combined = match (clean_make, clean_model) {
        (Some(mk), Some(md)) => {
            let mk_l = mk.to_ascii_lowercase();
            let md_l = md.to_ascii_lowercase();
            if md_l.starts_with(&mk_l) || md_l.contains(&mk_l) {
                md
            } else {
                let nice_make = if mk == mk_l { title_first(&mk) } else { mk };
                format!("{nice_make} {md}")
            }
        }
        (None, Some(md)) => md,
        (Some(mk), None) => mk,
        (None, None) => return None,
    };

    let sanitized: String = combined
        .chars()
        .take(48)
        .map(|c| {
            if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || c.is_control()
            {
                ' '
            } else {
                c
            }
        })
        .collect();
    let collapsed = sanitized.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        None
    } else {
        Some(collapsed)
    }
}

fn clean_field(s: &str) -> String {
    s.trim_matches(|c: char| c.is_whitespace() || c == '\0')
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn title_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) => c.to_ascii_uppercase().to_string() + chars.as_str(),
        None => String::new(),
    }
}

/// Parses EXIF (`2026:12:28 14:30:00`) or ISO-8601 (`2026-12-28T14:30:00Z`) timestamps into `(year, month)`.
pub fn parse_year_month(raw: &str) -> Option<(i32, u32)> {
    let bytes = raw.trim().as_bytes();
    if bytes.len() < 7 {
        return None;
    }
    let sep = bytes[4];
    if sep != b':' && sep != b'-' && sep != b'/' {
        return None;
    }
    let year_str = std::str::from_utf8(&bytes[0..4]).ok()?;
    let month_str = std::str::from_utf8(&bytes[5..7]).ok()?;
    let year: i32 = year_str.parse().ok()?;
    let month: u32 = month_str.parse().ok()?;
    if (1970..=2100).contains(&year) && (1..=12).contains(&month) {
        Some((year, month))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_device_names_cleanly() {
        assert_eq!(
            normalize_device_name(Some("Apple"), Some("iPhone 15 Pro")),
            Some("Apple iPhone 15 Pro".to_string())
        );
        assert_eq!(
            normalize_device_name(Some("Apple"), Some("Apple iPhone 15 Pro")),
            Some("Apple iPhone 15 Pro".to_string())
        );
        assert_eq!(
            normalize_device_name(Some("samsung"), Some("SM-S928B")),
            Some("Samsung SM-S928B".to_string())
        );
        assert_eq!(
            normalize_device_name(Some("Canon"), Some("EOS:R6/Mk2\0")),
            Some("Canon EOS R6 Mk2".to_string())
        );
        assert_eq!(normalize_device_name(None, None), None);
        assert_eq!(normalize_device_name(Some("   "), Some("\0")), None);
    }

    #[test]
    fn parses_exif_and_iso_year_month() {
        assert_eq!(parse_year_month("2026:12:28 14:30:00"), Some((2026, 12)));
        assert_eq!(parse_year_month("2025-03-09T08:15:00Z"), Some((2025, 3)));
        assert_eq!(parse_year_month("0000:00:00 00:00:00"), None);
        assert_eq!(parse_year_month("bad"), None);
    }
}
