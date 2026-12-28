package com.aarav.filesorter.sorter

import android.content.Context
import android.media.MediaMetadataRetriever
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import java.io.File
import java.util.Locale

data class MediaInfo(
    val deviceName: String? = null,
    val yearMonth: Pair<Int, Int>? = null
)

object MediaMeta {
    private val imageExts = setOf(
        "jpg", "jpeg", "heic", "heif", "tif", "tiff", "png", "webp", "dng", "cr2", "nef", "arw"
    )
    private val videoExts = setOf("mp4", "mov", "m4v", "3gp", "mkv")

    fun isMediaExtension(extLower: String): Boolean = extLower in imageExts || extLower in videoExts

    fun readFromFile(file: File, extLower: String): MediaInfo {
        if (!isMediaExtension(extLower)) return MediaInfo()
        return if (extLower in imageExts) {
            runCatching {
                val exif = ExifInterface(file.absolutePath)
                val make = exif.getAttribute(ExifInterface.TAG_MAKE)
                val model = exif.getAttribute(ExifInterface.TAG_MODEL)
                val date = exif.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL)
                    ?: exif.getAttribute(ExifInterface.TAG_DATETIME)
                MediaInfo(
                    deviceName = normalizeDeviceName(make, model),
                    yearMonth = date?.let(::parseYearMonth)
                )
            }.getOrDefault(MediaInfo())
        } else {
            runCatching {
                val retriever = MediaMetadataRetriever()
                try {
                    retriever.setDataSource(file.absolutePath)
                    val date = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DATE)
                    // Some OEMs populate vendor/title hints; safely fall back if unavailable.
                    MediaInfo(
                        deviceName = null,
                        yearMonth = date?.let(::parseYearMonth)
                    )
                } finally {
                    retriever.release()
                }
            }.getOrDefault(MediaInfo())
        }
    }

    fun readFromUri(context: Context, uri: Uri, extLower: String): MediaInfo {
        if (!isMediaExtension(extLower)) return MediaInfo()
        return if (extLower in imageExts) {
            runCatching {
                context.contentResolver.openInputStream(uri)?.use { stream ->
                    val exif = ExifInterface(stream)
                    val make = exif.getAttribute(ExifInterface.TAG_MAKE)
                    val model = exif.getAttribute(ExifInterface.TAG_MODEL)
                    val date = exif.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL)
                        ?: exif.getAttribute(ExifInterface.TAG_DATETIME)
                    MediaInfo(
                        deviceName = normalizeDeviceName(make, model),
                        yearMonth = date?.let(::parseYearMonth)
                    )
                } ?: MediaInfo()
            }.getOrDefault(MediaInfo())
        } else {
            runCatching {
                val retriever = MediaMetadataRetriever()
                try {
                    retriever.setDataSource(context, uri)
                    val date = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DATE)
                    MediaInfo(
                        deviceName = null,
                        yearMonth = date?.let(::parseYearMonth)
                    )
                } finally {
                    retriever.release()
                }
            }.getOrDefault(MediaInfo())
        }
    }

    fun normalizeDeviceName(make: String?, model: String?): String? {
        val cleanMake = make?.trim()?.replace(Regex("\\s+"), " ")?.takeIf { it.isNotEmpty() }
        val cleanModel = model?.trim()?.replace(Regex("\\s+"), " ")?.takeIf { it.isNotEmpty() }

        val combined = when {
            cleanMake != null && cleanModel != null -> {
                if (cleanModel.lowercase(Locale.ROOT).contains(cleanMake.lowercase(Locale.ROOT))) {
                    cleanModel
                } else {
                    val prettyMake = cleanMake.replaceFirstChar {
                        if (it.isLowerCase()) it.titlecase(Locale.ROOT) else it.toString()
                    }
                    "$prettyMake $cleanModel"
                }
            }
            cleanModel != null -> cleanModel
            cleanMake != null -> cleanMake
            else -> return null
        }

        val sanitized = combined
            .take(48)
            .replace(Regex("[<>:\"/\\\\|?*\\u0000-\\u001F]"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
        return sanitized.ifEmpty { null }
    }

    fun parseYearMonth(raw: String): Pair<Int, Int>? {
        val s = raw.trim()
        if (s.length < 7) return null
        val y: Int?
        val m: Int?
        if (s[4] == ':' || s[4] == '-' || s[4] == '/') {
            y = s.substring(0, 4).toIntOrNull()
            m = s.substring(5, 7).toIntOrNull()
        } else if (s.length >= 6 && s.substring(0, 6).all(Char::isDigit)) {
            // Android MediaMetadataRetriever format: yyyyMMddTHHmmss.000Z
            y = s.substring(0, 4).toIntOrNull()
            m = s.substring(4, 6).toIntOrNull()
        } else {
            return null
        }
        return if (y != null && m != null && y in 1970..2100 && m in 1..12) {
            y to m
        } else {
            null
        }
    }
}
