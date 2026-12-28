package com.aarav.filesorter

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.ui.graphics.toArgb
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.aarav.filesorter.sorter.*
import com.aarav.filesorter.ui.theme.FileSorterTheme
import com.aarav.filesorter.ui.theme.TerracottaPalette
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private enum class MobileView { Home, Preview, Duplicates, LargeFiles }

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(TerracottaPalette.SidebarBg.toArgb()),
            navigationBarStyle = SystemBarStyle.light(
                TerracottaPalette.CanvasBg.toArgb(),
                TerracottaPalette.CanvasBg.toArgb()
            )
        )
        setContent {
            FileSorterTheme {
                FileSorterScreen()
            }
        }
    }
}

@Composable
private fun FileSorterScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val rootPresets = remember {
        listOf(
            "Download" to Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
            "DCIM" to Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DCIM),
            "Documents" to Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOCUMENTS)
        )
    }

    var selectedRoot by remember { mutableStateOf(rootPresets.first().second) }
    var activeView by remember { mutableStateOf(MobileView.Home) }
    var sortMode by remember { mutableStateOf(SortMode.CATEGORY_EXT) }
    var groupByDevice by remember { mutableStateOf(true) }
    var includeSubfolders by remember { mutableStateOf(false) }
    var skipProjects by remember { mutableStateOf(true) }
    var search by remember { mutableStateOf("") }

    var snapshot by remember { mutableStateOf<Snapshot?>(null) }
    var previewMoves by remember { mutableStateOf<List<PlannedMove>>(emptyList()) }
    var duplicates by remember { mutableStateOf<List<DuplicateGroup>>(emptyList()) }
    var largeFiles by remember { mutableStateOf<List<FileSummary>>(emptyList()) }
    var totalOrganized by remember { mutableIntStateOf(0) }
    var status by remember { mutableStateOf("Choose a folder to organize.") }
    var busy by remember { mutableStateOf(false) }
    var hasUndo by remember { mutableStateOf(false) }

    val hasAllFilesAccess = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
        Environment.isExternalStorageManager()
    } else true

    fun refresh() {
        scope.launch {
            busy = true
            val snap = withContext(Dispatchers.IO) {
                SorterEngine.scanSnapshot(selectedRoot, includeSubfolders, skipProjects)
            }
            snapshot = snap
            hasUndo = withContext(Dispatchers.IO) { SorterEngine.hasUndoLog(selectedRoot) }
            status = "${snap.totalFiles} files in ${selectedRoot.name}"
            busy = false
        }
    }

    LaunchedEffect(selectedRoot, hasAllFilesAccess) {
        if (hasAllFilesAccess) refresh()
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(TerracottaPalette.CanvasBg)
    ) {
        // Warm terracotta top banner (color extends behind status bar, content padded below cutout/status bar)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(TerracottaPalette.SidebarBg)
                .windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Top + WindowInsetsSides.Horizontal))
                .padding(horizontal = 18.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Column {
                Text(
                    "Sort. Simplify.",
                    color = TerracottaPalette.SidebarText,
                    fontSize = 24.sp,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    "$totalOrganized files organized",
                    color = TerracottaPalette.SidebarTextMuted,
                    fontSize = 12.sp
                )
            }
            Image(
                painter = painterResource(id = R.drawable.app_logo),
                contentDescription = "File Sorter Logo",
                modifier = Modifier
                    .size(48.dp)
                    .clip(RoundedCornerShape(12.dp))
            )
        }

        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .windowInsetsPadding(WindowInsets.navigationBars.only(WindowInsetsSides.Bottom + WindowInsetsSides.Horizontal))
                .padding(horizontal = 16.dp),
            contentPadding = PaddingValues(vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // Permission helper banner on Android 11+
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && !Environment.isExternalStorageManager()) {
                item {
                    Surface(
                        color = TerracottaPalette.WarnBg,
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .border(1.dp, TerracottaPalette.WarnBorder, RoundedCornerShape(12.dp))
                    ) {
                        Row(
                            modifier = Modifier.padding(12.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                "Allow file access to sort Download & DCIM.",
                                color = TerracottaPalette.TextPrimary,
                                fontSize = 12.sp,
                                modifier = Modifier.weight(1f)
                            )
                            Button(
                                onClick = {
                                    val intent = Intent(
                                        Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                                        Uri.parse("package:${context.packageName}")
                                    )
                                    context.startActivity(intent)
                                },
                                colors = ButtonDefaults.buttonColors(containerColor = TerracottaPalette.SidebarBg)
                            ) {
                                Text("Allow", fontSize = 12.sp)
                            }
                        }
                    }
                }
            }

            // Folder selector chips
            item {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    rootPresets.forEach { (label, dir) ->
                        val active = selectedRoot.absolutePath == dir.absolutePath
                        FilterChip(
                            selected = active,
                            onClick = {
                                selectedRoot = dir
                                activeView = MobileView.Home
                            },
                            label = { Text(label, fontSize = 12.sp) }
                        )
                    }
                }
            }

            // Search bar
            item {
                OutlinedTextField(
                    value = search,
                    onValueChange = { search = it },
                    placeholder = { Text("Search files or folders...", color = TerracottaPalette.TextMuted) },
                    singleLine = true,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(TerracottaPalette.CardBg, RoundedCornerShape(12.dp))
                )
            }

            // Quick Actions (2x2 grid)
            item {
                Text("Quick Actions", fontWeight = FontWeight.SemiBold, color = TerracottaPalette.TextPrimary)
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                    QuickActionCard("Auto Sort", "Organize now", Modifier.weight(1f)) {
                        scope.launch {
                            busy = true
                            val moved = withContext(Dispatchers.IO) {
                                val (moves, _) = SorterEngine.buildPlan(selectedRoot, sortMode, includeSubfolders, skipProjects, groupByDevice)
                                SorterEngine.executePlan(selectedRoot, moves)
                            }
                            totalOrganized += moved
                            status = "Sorted $moved file(s)."
                            activeView = MobileView.Home
                            refresh()
                        }
                    }
                    QuickActionCard("Preview", "Inspect moves", Modifier.weight(1f)) {
                        scope.launch {
                            busy = true
                            val (moves, _) = withContext(Dispatchers.IO) {
                                SorterEngine.buildPlan(selectedRoot, sortMode, includeSubfolders, skipProjects, groupByDevice)
                            }
                            previewMoves = moves
                            status = "Preview: ${moves.size} file(s)"
                            activeView = MobileView.Preview
                            busy = false
                        }
                    }
                }
                Spacer(Modifier.height(10.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                    QuickActionCard("Duplicates", "Find exact copies", Modifier.weight(1f)) {
                        scope.launch {
                            busy = true
                            duplicates = withContext(Dispatchers.IO) {
                                SorterEngine.findDuplicates(selectedRoot, includeSubfolders, skipProjects)
                            }
                            status = "Found ${duplicates.size} duplicate group(s)."
                            activeView = MobileView.Duplicates
                            busy = false
                        }
                    }
                    QuickActionCard("Large Files", "Biggest items", Modifier.weight(1f)) {
                        scope.launch {
                            busy = true
                            largeFiles = withContext(Dispatchers.IO) {
                                SorterEngine.findLargeFiles(selectedRoot, includeSubfolders, skipProjects)
                            }
                            status = "Showing top ${largeFiles.size} large files."
                            activeView = MobileView.LargeFiles
                            busy = false
                        }
                    }
                }
            }

            // Options & Undo bar
            item {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    FilterChip(
                        selected = groupByDevice,
                        onClick = { groupByDevice = !groupByDevice },
                        label = { Text("By device", fontSize = 11.sp) }
                    )
                    FilterChip(
                        selected = includeSubfolders,
                        onClick = { includeSubfolders = !includeSubfolders; refresh() },
                        label = { Text("Subfolders", fontSize = 11.sp) }
                    )
                    FilterChip(
                        selected = skipProjects,
                        onClick = { skipProjects = !skipProjects; refresh() },
                        label = { Text("Skip projects", fontSize = 11.sp) }
                    )
                    Spacer(Modifier.weight(1f))
                    TextButton(
                        enabled = hasUndo && !busy,
                        onClick = {
                            scope.launch {
                                busy = true
                                val restored = withContext(Dispatchers.IO) {
                                    SorterEngine.undoLastSort(selectedRoot)
                                }
                                status = "Restored $restored file(s)."
                                refresh()
                            }
                        }
                    ) {
                        Text("Undo", color = TerracottaPalette.HeroTitle)
                    }
                }
                Text(
                    if (busy) "Working..." else status,
                    fontSize = 12.sp,
                    color = TerracottaPalette.TextSecondary
                )
            }

            when (activeView) {
                MobileView.Home -> {
                    item {
                        Text("Categories", fontWeight = FontWeight.SemiBold, color = TerracottaPalette.TextPrimary)
                    }
                    val cats = listOf("Images", "Documents", "Spreadsheets", "Presentations", "Archives", "Others")
                    val counts = snapshot?.categoryCounts ?: emptyMap()
                    val maxC = (counts.values.maxOrNull() ?: 1).coerceAtLeast(1)
                    items(cats.chunked(2)) { pair ->
                        Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                            pair.forEach { cat ->
                                val c = counts[cat] ?: 0
                                CategoryCard(cat, c, c.toFloat() / maxC, Modifier.weight(1f))
                            }
                        }
                    }
                    item {
                        Spacer(Modifier.height(4.dp))
                        Text("Recent Files", fontWeight = FontWeight.SemiBold, color = TerracottaPalette.TextPrimary)
                    }
                    val filtered = (snapshot?.files ?: emptyList()).filter {
                        search.isBlank() || it.name.contains(search, ignoreCase = true)
                    }.take(30)
                    items(filtered) { f ->
                        FileRowCard(f.name, "${f.extUpper} · ${SorterEngine.formatBytes(f.sizeBytes)}", SorterEngine.formatDate(f.lastModified))
                    }
                }

                MobileView.Preview -> {
                    item {
                        Text("Planned Moves (${previewMoves.size})", fontWeight = FontWeight.SemiBold, color = TerracottaPalette.TextPrimary)
                    }
                    items(previewMoves.take(80)) { mv ->
                        val prefix = mv.deviceLabel?.let { "[$it] " } ?: ""
                        val relDest = mv.destination.relativeToOrSelf(selectedRoot).path
                        FileRowCard("$prefix${mv.source.name}", "-> $relDest", mv.category)
                    }
                }

                MobileView.Duplicates -> {
                    item {
                        Text("Duplicates (${duplicates.size} groups)", fontWeight = FontWeight.SemiBold, color = TerracottaPalette.TextPrimary)
                    }
                    items(duplicates.take(40)) { g ->
                        FileRowCard(
                            "${g.files.size} copies · ${SorterEngine.formatBytes(g.sizeBytes)}",
                            g.files.joinToString("\n") { it.relativeToOrSelf(selectedRoot).path },
                            "DUP"
                        )
                    }
                }

                MobileView.LargeFiles -> {
                    item {
                        Text("Largest Files", fontWeight = FontWeight.SemiBold, color = TerracottaPalette.TextPrimary)
                    }
                    items(largeFiles) { f ->
                        FileRowCard(f.name, f.category, SorterEngine.formatBytes(f.sizeBytes))
                    }
                }
            }
        }
    }
}

@Composable
private fun QuickActionCard(title: String, subtitle: String, modifier: Modifier, onClick: () -> Unit) {
    Surface(
        color = TerracottaPalette.CardBg,
        shape = RoundedCornerShape(14.dp),
        modifier = modifier
            .border(1.dp, TerracottaPalette.Border, RoundedCornerShape(14.dp))
            .clickable(onClick = onClick)
    ) {
        Column(modifier = Modifier.padding(14.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(title, fontWeight = FontWeight.SemiBold, fontSize = 13.sp, color = TerracottaPalette.TextPrimary)
            Spacer(Modifier.height(2.dp))
            Text(subtitle, fontSize = 10.sp, color = TerracottaPalette.TextSecondary)
        }
    }
}

@Composable
private fun CategoryCard(name: String, count: Int, frac: Float, modifier: Modifier) {
    Surface(
        color = TerracottaPalette.CardBg,
        shape = RoundedCornerShape(14.dp),
        modifier = modifier.border(1.dp, TerracottaPalette.Border, RoundedCornerShape(14.dp))
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Canvas(modifier = Modifier.size(34.dp, 26.dp)) {
                drawRoundRect(
                    color = TerracottaPalette.Accent,
                    topLeft = Offset.Zero,
                    size = Size(size.width * 0.44f, size.height * 0.34f),
                    cornerRadius = CornerRadius(6f, 6f)
                )
                drawRoundRect(
                    color = TerracottaPalette.Accent,
                    topLeft = Offset(0f, size.height * 0.22f),
                    size = Size(size.width, size.height * 0.78f),
                    cornerRadius = CornerRadius(8f, 8f)
                )
            }
            Spacer(Modifier.height(8.dp))
            Text(name, fontWeight = FontWeight.SemiBold, fontSize = 13.sp, color = TerracottaPalette.TextPrimary)
            Text("$count files", fontSize = 11.sp, color = TerracottaPalette.TextSecondary)
            Spacer(Modifier.height(8.dp))
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(4.dp)
                    .clip(RoundedCornerShape(2.dp))
                    .background(TerracottaPalette.BarTrack)
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth(frac.coerceIn(0f, 1f))
                        .fillMaxHeight()
                        .background(TerracottaPalette.AccentDeep)
                )
            }
        }
    }
}

@Composable
private fun FileRowCard(title: String, subtitle: String, trailing: String) {
    Surface(
        color = TerracottaPalette.CardBg,
        shape = RoundedCornerShape(10.dp),
        modifier = Modifier
            .fillMaxWidth()
            .border(1.dp, TerracottaPalette.Border, RoundedCornerShape(10.dp))
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    title,
                    fontSize = 12.5.sp,
                    fontWeight = FontWeight.Medium,
                    color = TerracottaPalette.TextPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    subtitle,
                    fontSize = 10.5.sp,
                    color = TerracottaPalette.TextSecondary,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Spacer(Modifier.width(8.dp))
            Text(trailing, fontSize = 10.5.sp, color = TerracottaPalette.AccentDeep)
        }
    }
}
