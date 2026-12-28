use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Vec2};

/// Warm Terracotta & Cream palette matching the uploaded UI redesign reference.
pub const SIDEBAR_BG: Color32 = Color32::from_rgb(204, 100, 69);       // #CC6445 terracotta sidebar
pub const SIDEBAR_HOVER: Color32 = Color32::from_rgb(186, 86, 58);     // #BA563A subtle hover
pub const SIDEBAR_CARD: Color32 = Color32::from_rgb(191, 90, 60);      // #BF5A3C sorted stat card
pub const SIDEBAR_ACTIVE_BG: Color32 = Color32::from_rgb(248, 235, 227);// #F8EBE3 cream active pill
pub const SIDEBAR_ACTIVE_FG: Color32 = Color32::from_rgb(169, 71, 43); // #A9472B active ink
pub const SIDEBAR_TEXT: Color32 = Color32::from_rgb(255, 244, 238);    // #FFF4EE soft white text
pub const SIDEBAR_TEXT_MUTED: Color32 = Color32::from_rgb(246, 214, 198);

pub const CANVAS_BG: Color32 = Color32::from_rgb(253, 242, 234);       // #FDF2EA warm cream canvas
pub const CARD_BG: Color32 = Color32::from_rgb(255, 252, 249);         // #FFFCF9 crisp warm card
pub const CARD_HOVER: Color32 = Color32::from_rgb(252, 243, 236);      // #FCF3EC soft hover
pub const BORDER: Color32 = Color32::from_rgb(240, 223, 211);          // #F0DFD3 hairline border
pub const BORDER_STRONG: Color32 = Color32::from_rgb(224, 196, 178);   // #E0C4B2 active border

pub const HERO_TITLE: Color32 = Color32::from_rgb(184, 79, 50);        // #B84F32 bold headline
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(78, 47, 38);       // #4E2F26 warm dark ink
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(154, 110, 94);   // #9A6E5E warm muted ink
pub const TEXT_MUTED: Color32 = Color32::from_rgb(184, 146, 132);      // #B89284 subtle label ink

pub const ACCENT: Color32 = Color32::from_rgb(220, 114, 82);           // #DC7252 terracotta folder/bar
pub const ACCENT_DEEP: Color32 = Color32::from_rgb(186, 86, 58);       // #BA563A deep terracotta
pub const BAR_TRACK: Color32 = Color32::from_rgb(243, 223, 210);       // #F3DFD2 progress track
pub const SUCCESS: Color32 = Color32::from_rgb(56, 130, 88);           // muted sage green
pub const WARN_BG: Color32 = Color32::from_rgb(255, 241, 214);
pub const WARN_BORDER: Color32 = Color32::from_rgb(217, 130, 43);

/// Paints a minimal terracotta folder glyph for the Categories grid matching the reference cards.
pub fn paint_folder_icon(painter: &egui::Painter, top_left: Pos2, size: Vec2, color: Color32) {
    let tab_w = size.x * 0.42;
    let tab_h = size.y * 0.24;
    let tab = Rect::from_min_size(top_left, Vec2::new(tab_w, tab_h + 2.0));
    let body = Rect::from_min_size(
        Pos2::new(top_left.x, top_left.y + tab_h * 0.72),
        Vec2::new(size.x, size.y - tab_h * 0.72),
    );
    painter.rect_filled(tab, CornerRadius::same(4), color);
    painter.rect_filled(body, CornerRadius::same(5), color);
    // Subtle inner highlight lip
    let lip = Rect::from_min_size(
        Pos2::new(body.left() + 2.0, body.top() + 3.0),
        Vec2::new(body.width() - 4.0, 2.0),
    );
    painter.rect_filled(lip, CornerRadius::same(1), color.gamma_multiply(1.12));
}

/// Paints a tiny clean action icon inside the Quick Action cards.
pub fn paint_quick_icon(painter: &egui::Painter, center: Pos2, kind: u8, color: Color32) {
    let stroke = egui::Stroke::new(1.8_f32, color);
    match kind {
        0 => {
            // Auto Sort: document + right arrow
            let doc = Rect::from_center_size(Pos2::new(center.x - 3.0, center.y), Vec2::new(16.0, 20.0));
            painter.rect_stroke(doc, CornerRadius::same(3), stroke, egui::StrokeKind::Middle);
            painter.line_segment([Pos2::new(center.x + 2.0, center.y), Pos2::new(center.x + 11.0, center.y)], stroke);
            painter.line_segment([Pos2::new(center.x + 7.5, center.y - 3.5), Pos2::new(center.x + 11.0, center.y)], stroke);
            painter.line_segment([Pos2::new(center.x + 7.5, center.y + 3.5), Pos2::new(center.x + 11.0, center.y)], stroke);
        }
        1 => {
            // By Device: camera/phone outline + lens dot
            let body = Rect::from_center_size(center, Vec2::new(15.0, 22.0));
            painter.rect_stroke(body, CornerRadius::same(3), stroke, egui::StrokeKind::Middle);
            painter.circle_stroke(Pos2::new(center.x, center.y - 2.0), 3.6, stroke);
            painter.circle_filled(Pos2::new(center.x, center.y + 6.5), 1.3, color);
        }
        2 => {
            // Find Duplicates: two overlapping pages
            let back = Rect::from_center_size(Pos2::new(center.x - 3.5, center.y - 2.5), Vec2::new(13.0, 17.0));
            let front = Rect::from_center_size(Pos2::new(center.x + 3.5, center.y + 2.5), Vec2::new(13.0, 17.0));
            painter.rect_stroke(back, CornerRadius::same(2), stroke, egui::StrokeKind::Middle);
            painter.rect_filled(front, CornerRadius::same(2), CARD_BG);
            painter.rect_stroke(front, CornerRadius::same(2), stroke, egui::StrokeKind::Middle);
        }
        _ => {
            // Large Files: pie glyph
            let r = 10.5;
            painter.circle_filled(center, r, color);
            let wedge = vec![
                center,
                Pos2::new(center.x, center.y - r - 0.5),
                Pos2::new(center.x + r + 0.5, center.y - r * 0.25),
                Pos2::new(center.x + r + 0.5, center.y),
            ];
            painter.add(egui::Shape::convex_polygon(wedge, CANVAS_BG, egui::Stroke::NONE));
        }
    }
}
