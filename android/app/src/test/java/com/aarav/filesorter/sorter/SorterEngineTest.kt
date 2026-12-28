package com.aarav.filesorter.sorter

import org.junit.Assert.assertEquals
import org.junit.Test

class SorterEngineTest {
    @Test
    fun normalizesDeviceNames() {
        assertEquals("Apple iPhone 15 Pro", MediaMeta.normalizeDeviceName("Apple", "iPhone 15 Pro"))
        assertEquals("Apple iPhone 15 Pro", MediaMeta.normalizeDeviceName("Apple", "Apple iPhone 15 Pro"))
        assertEquals("Samsung SM-S928B", MediaMeta.normalizeDeviceName("samsung", "SM-S928B"))
        assertEquals(null, MediaMeta.normalizeDeviceName("  ", null))
    }

    @Test
    fun parsesExifAndAndroidVideoDates() {
        assertEquals(2026 to 12, MediaMeta.parseYearMonth("2026:12:28 14:30:00"))
        assertEquals(2025 to 3, MediaMeta.parseYearMonth("20250309T081500.000Z"))
        assertEquals(null, MediaMeta.parseYearMonth("0000:00:00 00:00:00"))
    }

    @Test
    fun categorizesExtensions() {
        assertEquals("Images", SorterEngine.categorizeExtension("heic"))
        assertEquals("Spreadsheets", SorterEngine.categorizeExtension("xlsx"))
        assertEquals("Presentations", SorterEngine.categorizeExtension("pptx"))
        assertEquals("Archives", SorterEngine.categorizeExtension("zip"))
    }
}
