package com.aarav.filesorter.sorter

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale

const val UNDO_FILE_NAME = ".file-sorter-undo.json"

enum class SortMode(val label: String, val example: String) {
    CATEGORY_EXT("Category / Ext", "Images/JPG/photo.jpg"),
    CATEGORY_ONLY("Category (No Ext)", "Images/photo.jpg"),
    CATEGORY_DATE("Category / Date", "Images/2026/12-December/photo.jpg"),
    YEAR_MONTH("Year / Month", "2026/12-December/photo.jpg")
}

data class FileSummary(
    val name: String,
    val extUpper: String,
    val category: String,
    val sizeBytes: Long,
    val lastModified: Long,
    val file: File
)

data class PlannedMove(
    val source: File,
    val destination: File,
    val category: String,
    val deviceLabel: String? = null
)

data class DuplicateGroup(
    val sizeBytes: Long,
    val files: List<File>
)

data class Snapshot(
    val totalFiles: Int,
    val skippedProjectDirs: Int,
    val categoryCounts: Map<String, Int>,
    val files: List<FileSummary>
)

object SorterEngine {
    private val protectedDirNames = setOf(
        "android", "data", "obb", ".thumbnails", ".trashed", ".git", ".hg", ".svn",
        "node_modules", "target", "build", "builds", "dist", "out", "output", "bin", "obj",
        "debug", "release", "artifacts", "deriveddata", ".cxx", ".output", ".cache", "vendor",
        "pods", "packages", "intermediate", "saved", "library", "temp", "logs", ".gradle",
        ".venv", "venv", "__pycache__", "projects", "games", "cache", "_duplicates_review"
    )
    private val projectMarkers = setOf(
        ".git", "cargo.toml", "cargo.lock", "package.json", "package-lock.json",
        "pnpm-lock.yaml", "yarn.lock", "pyproject.toml", "build.gradle", "build.gradle.kts",
        "settings.gradle", "settings.gradle.kts", "gradlew", "gradlew.bat", "cmakelists.txt",
        "go.mod", "pom.xml", "manifest.json", "build-manifest.json", "pubspec.yaml"
    )

    private fun isProtectedDir(nameLower: String): Boolean =
        nameLower in protectedDirNames ||
            nameLower.startsWith("cmake-build-") ||
            nameLower.startsWith("bazel-")
    private val monthNames = arrayOf(
        "00-Unknown", "01-January", "02-February", "03-March", "04-April",
        "05-May", "06-June", "07-July", "08-August", "09-September",
        "10-October", "11-November", "12-December"
    )

    fun categorizeExtension(extLower: String): String = when (extLower) {
        "jpg", "jpeg", "png", "gif", "bmp", "webp", "svg", "ico", "tiff", "tif",
        "heic", "heif", "avif", "raw", "cr2", "nef", "arw", "dng", "psd" -> "Images"
        "xls", "xlsx", "ods", "csv", "numbers" -> "Spreadsheets"
        "ppt", "pptx", "odp", "key" -> "Presentations"
        "pdf", "doc", "docx", "txt", "rtf", "odt", "md", "epub", "mobi", "log" -> "Documents"
        "mp4", "mkv", "avi", "mov", "wmv", "flv", "webm", "m4v", "mpg", "mpeg", "3gp" -> "Videos"
        "mp3", "wav", "flac", "aac", "ogg", "wma", "m4a", "opus", "mid" -> "Audio"
        "zip", "rar", "7z", "tar", "gz", "bz2", "xz", "iso" -> "Archives"
        "apk", "xapk", "exe", "msi", "sh" -> "Programs"
        "rs", "py", "js", "ts", "kt", "java", "c", "cpp", "h", "html", "css", "json", "xml", "yaml", "yml", "toml" -> "Code"
        else -> "Others"
    }

    fun baseCategoryForSort(extLower: String): String = when (categorizeExtension(extLower)) {
        "Spreadsheets", "Presentations" -> "Documents"
        else -> categorizeExtension(extLower)
    }

    private fun isProjectDir(dir: File): Boolean {
        val children = dir.listFiles() ?: return false
        return children.any { it.name.lowercase(Locale.ROOT) in projectMarkers }
    }

    private fun collectFiles(
        root: File,
        includeSubfolders: Boolean,
        skipProjects: Boolean
    ): Pair<List<File>, Int> {
        val out = mutableListOf<File>()
        var skippedDirs = 0

        fun walk(dir: File, depth: Int) {
            val entries = dir.listFiles() ?: return
            if (depth > 0 && skipProjects && isProjectDir(dir)) {
                skippedDirs++
                return
            }
            for (entry in entries) {
                if (entry.name.startsWith(".") || entry.name.equals(UNDO_FILE_NAME, true)) continue
                if (entry.isDirectory) {
                    if (!includeSubfolders) continue
                    if (isProtectedDir(entry.name.lowercase(Locale.ROOT))) {
                        skippedDirs++
                        continue
                    }
                    walk(entry, depth + 1)
                } else if (entry.isFile) {
                    out.add(entry)
                }
            }
        }

        walk(root, 0)
        return out to skippedDirs
    }

    fun scanSnapshot(root: File, includeSubfolders: Boolean, skipProjects: Boolean): Snapshot {
        val (files, skipped) = collectFiles(root, includeSubfolders, skipProjects)
        val counts = mutableMapOf<String, Int>()
        val summaries = files.map { file ->
            val ext = file.extension.lowercase(Locale.ROOT)
            val cat = categorizeExtension(ext)
            counts[cat] = (counts[cat] ?: 0) + 1
            FileSummary(
                name = file.name,
                extUpper = if (ext.isEmpty()) "FILE" else ext.uppercase(Locale.ROOT),
                category = cat,
                sizeBytes = file.length(),
                lastModified = file.lastModified(),
                file = file
            )
        }.sortedByDescending { it.lastModified }

        return Snapshot(
            totalFiles = summaries.size,
            skippedProjectDirs = skipped,
            categoryCounts = counts,
            files = summaries
        )
    }

    fun buildPlan(
        root: File,
        mode: SortMode,
        includeSubfolders: Boolean,
        skipProjects: Boolean,
        groupMediaByDevice: Boolean = true
    ): Pair<List<PlannedMove>, Int> {
        val (files, skipped) = collectFiles(root, includeSubfolders, skipProjects)
        val reserved = mutableSetOf<String>()
        val moves = mutableListOf<PlannedMove>()

        for (file in files) {
            val ext = file.extension.lowercase(Locale.ROOT)
            val baseCat = baseCategoryForSort(ext)
            var deviceLabel: String? = null
            val useDevice = groupMediaByDevice &&
                mode != SortMode.YEAR_MONTH &&
                (baseCat == "Images" || baseCat == "Videos")

            val destDir: File = if (useDevice) {
                val meta = MediaMeta.readFromFile(file, ext)
                val (y, m) = meta.yearMonth ?: yearMonthFromMillis(file.lastModified())
                val dev = meta.deviceName ?: "Unknown Device"
                deviceLabel = dev
                val base = File(File(File(File(root, baseCat), dev), y.toString()), monthNames[m])
                if (mode == SortMode.CATEGORY_EXT) {
                    val sub = if (ext.isEmpty()) "No Extension" else ext.uppercase(Locale.ROOT)
                    File(base, sub)
                } else {
                    base
                }
            } else {
                when (mode) {
                    SortMode.CATEGORY_EXT -> {
                        val sub = if (ext.isEmpty()) "No Extension" else ext.uppercase(Locale.ROOT)
                        File(File(root, baseCat), sub)
                    }
                    SortMode.CATEGORY_ONLY -> File(root, baseCat)
                    SortMode.CATEGORY_DATE -> {
                        val (y, m) = yearMonthFromMillis(file.lastModified())
                        File(File(File(root, baseCat), y.toString()), monthNames[m])
                    }
                    SortMode.YEAR_MONTH -> {
                        val (y, m) = yearMonthFromMillis(file.lastModified())
                        File(File(root, y.toString()), monthNames[m])
                    }
                }
            }

            if (file.parentFile?.canonicalPath.equals(destDir.canonicalPath, ignoreCase = true)) {
                continue
            }
            val dest = uniqueDestination(destDir, file.name, reserved)
            moves.add(PlannedMove(file, dest, baseCat, deviceLabel))
        }
        return moves to skipped
    }

    fun executePlan(root: File, moves: List<PlannedMove>): Int {
        var moved = 0
        val entriesJson = JSONArray()
        val createdDirs = mutableSetOf<String>()

        for (mv in moves) {
            val parent = mv.destination.parentFile ?: continue
            if (!parent.exists()) {
                createdDirs.add(parent.absolutePath)
                parent.mkdirs()
            }
            val ok = mv.source.renameTo(mv.destination) || copyAndDelete(mv.source, mv.destination)
            if (ok) {
                moved++
                entriesJson.put(
                    JSONObject()
                        .put("from", mv.source.absolutePath)
                        .put("to", mv.destination.absolutePath)
                )
            }
        }

        if (moved > 0) {
            val log = JSONObject()
                .put("root", root.absolutePath)
                .put("entries", entriesJson)
                .put("created_dirs", JSONArray(createdDirs.toList()))
            runCatching { File(root, UNDO_FILE_NAME).writeText(log.toString()) }
        }
        return moved
    }

    fun hasUndoLog(root: File): Boolean = File(root, UNDO_FILE_NAME).isFile

    fun undoLastSort(root: File): Int {
        val undoFile = File(root, UNDO_FILE_NAME)
        if (!undoFile.isFile) return 0
        val json = runCatching { JSONObject(undoFile.readText()) }.getOrNull() ?: return 0
        val entries = json.optJSONArray("entries") ?: return 0
        var restored = 0

        for (i in entries.length() - 1 downTo 0) {
            val obj = entries.getJSONObject(i)
            val from = File(obj.getString("from"))
            val to = File(obj.getString("to"))
            if (!to.exists()) continue
            from.parentFile?.mkdirs()
            val target = if (from.exists()) {
                uniqueDestination(from.parentFile ?: root, from.name, mutableSetOf())
            } else from
            if (to.renameTo(target) || copyAndDelete(to, target)) {
                restored++
            }
        }

        val dirs = json.optJSONArray("created_dirs")
        if (dirs != null) {
            val list = (0 until dirs.length()).map { File(dirs.getString(it)) }
                .sortedByDescending { it.absolutePath.length }
            for (d in list) {
                if (d.isDirectory && d.listFiles().isNullOrEmpty()) {
                    d.delete()
                }
            }
        }
        undoFile.delete()
        return restored
    }

    fun findDuplicates(root: File, includeSubfolders: Boolean, skipProjects: Boolean): List<DuplicateGroup> {
        val (files, _) = collectFiles(root, includeSubfolders, skipProjects)
        return files
            .filter { it.length() > 0 }
            .groupBy { it.length() }
            .filterValues { it.size >= 2 }
            .flatMap { (size, group) ->
                group.groupBy { fastHash(it) }
                    .filterValues { it.size >= 2 }
                    .map { DuplicateGroup(size, it.value) }
            }
            .sortedByDescending { it.sizeBytes * (it.files.size - 1) }
    }

    fun findLargeFiles(root: File, includeSubfolders: Boolean, skipProjects: Boolean, limit: Int = 40): List<FileSummary> {
        return scanSnapshot(root, includeSubfolders, skipProjects)
            .files
            .sortedByDescending { it.sizeBytes }
            .take(limit)
    }

    private fun fastHash(file: File): Long {
        var h = -0x340d631b7bdddcdbL
        runCatching {
            file.inputStream().buffered(64 * 1024).use { stream ->
                val buf = ByteArray(64 * 1024)
                while (true) {
                    val n = stream.read(buf)
                    if (n <= 0) break
                    for (i in 0 until n) {
                        h = h xor (buf[i].toLong() and 0xFF)
                        h *= 0x100000001b3L
                    }
                }
            }
        }
        return h
    }

    private fun copyAndDelete(from: File, to: File): Boolean = runCatching {
        from.copyTo(to, overwrite = false)
        from.delete()
    }.getOrDefault(false)

    private fun uniqueDestination(dir: File, fileName: String, reserved: MutableSet<String>): File {
        var candidate = File(dir, fileName)
        if (!candidate.exists() && candidate.absolutePath.lowercase(Locale.ROOT) !in reserved) {
            reserved.add(candidate.absolutePath.lowercase(Locale.ROOT))
            return candidate
        }
        val dot = fileName.lastIndexOf('.')
        val stem = if (dot > 0) fileName.substring(0, dot) else fileName
        val ext = if (dot > 0) fileName.substring(dot) else ""
        var counter = 1
        while (true) {
            candidate = File(dir, "$stem ($counter)$ext")
            val key = candidate.absolutePath.lowercase(Locale.ROOT)
            if (!candidate.exists() && key !in reserved) {
                reserved.add(key)
                return candidate
            }
            counter++
        }
    }

    private fun yearMonthFromMillis(millis: Long): Pair<Int, Int> {
        val cal = Calendar.getInstance()
        cal.timeInMillis = millis
        return cal.get(Calendar.YEAR) to (cal.get(Calendar.MONTH) + 1)
    }

    fun formatBytes(bytes: Long): String {
        val b = bytes.toDouble()
        return when {
            b >= 1_073_741_824 -> String.format(Locale.US, "%.1f GB", b / 1_073_741_824)
            b >= 1_048_576 -> String.format(Locale.US, "%.1f MB", b / 1_048_576)
            b >= 1_024 -> String.format(Locale.US, "%.0f KB", b / 1_024)
            else -> "$bytes B"
        }
    }

    fun formatDate(millis: Long): String {
        return SimpleDateFormat("MMM d, yyyy", Locale.US).format(Date(millis))
    }
}
