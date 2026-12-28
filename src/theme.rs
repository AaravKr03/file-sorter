use eframe::egui::Color32;

/// Modern minimal obsidian palette inspired by Linear / Raycast desktop utilities.
pub const BG_BASE: Color32 = Color32::from_rgb(12, 13, 16);         // #0C0D10 deep obsidian canvas
pub const BG_SURFACE: Color32 = Color32::from_rgb(19, 21, 26);      // #13151A elevated card/panel
pub const BG_ELEVATED: Color32 = Color32::from_rgb(26, 29, 36);     // #1A1D24 inputs & neutral controls
pub const BG_HOVER: Color32 = Color32::from_rgb(34, 38, 47);        // #22262F hover fill
pub const BORDER: Color32 = Color32::from_rgb(35, 39, 48);          // #232730 hairline border
pub const BORDER_STRONG: Color32 = Color32::from_rgb(52, 58, 71);   // #343A47 focus/active hairline

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(236, 238, 242); // #ECEEF2 crisp silver-white
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(139, 146, 161);// #8B92A1 muted slate
pub const TEXT_MUTED: Color32 = Color32::from_rgb(90, 96, 110);     // #5A606E subtle hints

pub const ACCENT: Color32 = Color32::from_rgb(94, 106, 210);        // #5E6AD2 precision indigo
pub const ACCENT_HOVER: Color32 = Color32::from_rgb(112, 124, 224); // #707CE0
pub const ACCENT_TINT: Color32 = Color32::from_rgb(29, 33, 54);     // #1D2136 soft indigo surface

pub const SUCCESS: Color32 = Color32::from_rgb(52, 211, 153);       // #34D399 emerald status
pub const WARN: Color32 = Color32::from_rgb(245, 158, 11);          // #F59E0B amber warning
pub const WARN_TINT: Color32 = Color32::from_rgb(38, 30, 18);       // #261E12 soft amber surface
