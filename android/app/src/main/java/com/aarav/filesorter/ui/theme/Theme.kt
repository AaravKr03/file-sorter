package com.aarav.filesorter.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

object TerracottaPalette {
    val SidebarBg = Color(0xFFCC6445)
    val SidebarCard = Color(0xFFBF5A3C)
    val SidebarActiveBg = Color(0xFFF8EBE3)
    val SidebarActiveFg = Color(0xFFA9472B)
    val SidebarText = Color(0xFFFFF4EE)
    val SidebarTextMuted = Color(0xFFF6D6C6)

    val CanvasBg = Color(0xFFFDF2EA)
    val CardBg = Color(0xFFFFFCF9)
    val Border = Color(0xFFF0DFD3)

    val HeroTitle = Color(0xFFB84F32)
    val TextPrimary = Color(0xFF4E2F26)
    val TextSecondary = Color(0xFF9A6E5E)
    val TextMuted = Color(0xFFB89284)

    val Accent = Color(0xFFDC7252)
    val AccentDeep = Color(0xFFBA563A)
    val BarTrack = Color(0xFFF3DFD2)
    val WarnBg = Color(0xFFFFF1D6)
    val WarnBorder = Color(0xFFD9822B)
}

private val LightColors = lightColorScheme(
    primary = TerracottaPalette.SidebarBg,
    onPrimary = TerracottaPalette.SidebarText,
    secondary = TerracottaPalette.Accent,
    background = TerracottaPalette.CanvasBg,
    onBackground = TerracottaPalette.TextPrimary,
    surface = TerracottaPalette.CardBg,
    onSurface = TerracottaPalette.TextPrimary,
    outline = TerracottaPalette.Border,
)

@Composable
fun FileSorterTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = LightColors,
        content = content
    )
}
