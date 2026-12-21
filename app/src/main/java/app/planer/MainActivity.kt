package app.planer

import android.Manifest
import android.content.ActivityNotFoundException
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import androidx.compose.ui.res.painterResource
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.util.Base64
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.ui.graphics.asImageBitmap
import org.json.JSONArray
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowLeft
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.DialogProperties
import org.json.JSONObject
import java.time.LocalDate
import java.time.LocalTime
import java.time.YearMonth
import java.time.format.DateTimeFormatter
import java.util.Locale

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        initApp(this)
        if (Build.VERSION.SDK_INT >= 33) requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 0)
        setContent {
            MaterialTheme(colorScheme = if (isSystemInDarkTheme()) darkColorScheme() else lightColorScheme()) { App() }
        }
    }
}

/** Liest eine Liste und abonniert Änderungen (UI oder Agent). */
@Composable
private fun watch(kind: String): List<JSONObject> {
    val v = Store.version.intValue
    return remember(kind, v) { Store.list(kind) }
}

/** Ein Tipp neben den Dialog darf getippten Text nicht verwerfen. */
private val KEEP_OPEN = DialogProperties(dismissOnClickOutside = false)

private fun textOrNull(s: String): (@Composable () -> Unit)? = if (s.isBlank()) null else { { Text(s) } }

@Composable
fun App() {
    var tab by rememberSaveable { mutableIntStateOf(0) }
    val tabs = listOf<Pair<String, ImageVector>>(
        "Chat" to Icons.Default.Face, "Einkauf" to Icons.Default.ShoppingCart, "Fitness" to Icons.Default.Favorite,
        "Kalender" to Icons.Default.DateRange, "Notizen" to Icons.Default.Edit,
    )
    Scaffold(bottomBar = {
        NavigationBar {
            tabs.forEachIndexed { i, (label, icon) ->
                NavigationBarItem(i == tab, { tab = i }, { Icon(icon, null) }, label = { Text(label) })
            }
        }
    }) { p ->
        Box(Modifier.padding(p).consumeWindowInsets(p).imePadding()) {
            when (tab) {
                0 -> ChatTab()
                1 -> ShoppingTab()
                2 -> FitnessTab()
                3 -> CalendarTab()
                else -> NotesTab()
            }
        }
    }
}

@Composable
private fun Header(title: String, actions: @Composable RowScope.() -> Unit = {}) {
    Row(Modifier.fillMaxWidth().padding(start = 16.dp, end = 4.dp, top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(title, style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
        actions()
    }
}

@Composable
private fun DeleteButton(kind: String, id: Int) =
    IconButton({ Store.remove(kind, id) }) { Icon(Icons.Default.Delete, "Löschen") }

// ---------- Chat ----------

@Composable
private fun ChatTab() {
    val ctx = LocalContext.current
    var input by rememberSaveable { mutableStateOf("") }
    var image by rememberSaveable { mutableStateOf<Uri?>(null) }
    val pick = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { if (it != null) image = it }
    val dictate = { Voice.toggle(ctx) { input = (input.trimEnd() + " " + it).trim() } }
    val micPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) dictate() else Toast.makeText(ctx, "Ohne Mikrofon-Berechtigung keine Spracheingabe", Toast.LENGTH_SHORT).show()
    }
    var settings by remember { mutableStateOf(Agent.prefs(ctx).getString("model", null) == null) }
    val list = rememberLazyListState()
    LaunchedEffect(Agent.history.size) { if (Agent.history.isNotEmpty()) list.animateScrollToItem(Agent.history.lastIndex) }

    Column(Modifier.fillMaxSize()) {
        Header("Assistent") {
            IconButton({ Agent.clear() }, enabled = !Agent.busy) { Icon(Icons.Default.Refresh, "Neuer Chat") }
            IconButton({ settings = true }) { Icon(Icons.Default.Settings, "Einstellungen") }
        }
        LazyColumn(Modifier.weight(1f), state = list, contentPadding = PaddingValues(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            items(Agent.history) { Bubble(it) }
        }
        if (Agent.busy) LinearProgressIndicator(Modifier.fillMaxWidth())
        Agent.error?.let { Text(it, color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(horizontal = 12.dp)) }
        image?.let {
            InputChip(true, { image = null }, { Text("Bild angehängt") }, Modifier.padding(start = 12.dp),
                trailingIcon = { Icon(Icons.Default.Close, "Bild entfernen") })
        }
        Voice.status?.let { Text(it, style = MaterialTheme.typography.labelMedium, modifier = Modifier.padding(horizontal = 12.dp)) }
        Row(Modifier.padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton({ pick.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }) {
                Icon(Icons.Default.AddCircle, "Bild anhängen")
            }
            IconButton({
                if (ctx.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) dictate()
                else micPermission.launch(Manifest.permission.RECORD_AUDIO)
            }) {
                Icon(
                    painterResource(android.R.drawable.ic_btn_speak_now),
                    if (Voice.recording) "Aufnahme beenden" else "Spracheingabe",
                    tint = if (Voice.recording) MaterialTheme.colorScheme.error else LocalContentColor.current,
                )
            }
            OutlinedTextField(input, { input = it }, Modifier.weight(1f), placeholder = { Text("Nachricht…") }, maxLines = 5)
            IconButton({ Agent.send(ctx, input.trim(), image); input = ""; image = null }, enabled = (input.isNotBlank() || image != null) && !Agent.busy) {
                Icon(Icons.AutoMirrored.Filled.Send, "Senden")
            }
        }
    }
    if (settings) SettingsDialog { settings = false }
}

@Composable
private fun Bubble(m: JSONObject) {
    val ctx = LocalContext.current
    val content = m.opt("content") as? String // org.json liefert bei null sonst "null"
    when (m.getString("role")) {
        "user" -> Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
            // Inhalt ist Text oder (mit Bild) ein Array aus {type:text} und {type:image_url}
            val parts = (m.opt("content") as? JSONArray)?.let { a -> (0 until a.length()).map { a.getJSONObject(it) } }.orEmpty()
            val text = content ?: parts.firstOrNull { it.optString("type") == "text" }?.optString("text")
            val img = parts.firstOrNull { it.optString("type") == "image_url" }?.getJSONObject("image_url")?.getString("url")
            Card(colors = CardDefaults.cardColors(MaterialTheme.colorScheme.primaryContainer)) {
                img?.let { url ->
                    val bmp = remember(url) {
                        runCatching { Base64.decode(url.substringAfter(','), Base64.DEFAULT).let { BitmapFactory.decodeByteArray(it, 0, it.size).asImageBitmap() } }.getOrNull()
                    }
                    bmp?.let { Image(it, "Gesendetes Bild", Modifier.padding(6.dp).heightIn(max = 220.dp).clip(MaterialTheme.shapes.medium)) }
                }
                if (!text.isNullOrBlank()) Text(text, Modifier.padding(10.dp))
            }
        }
        "assistant" -> Column {
            m.optJSONArray("tool_calls")?.let { calls ->
                for (i in 0 until calls.length()) Text(
                    "⚙ " + calls.getJSONObject(i).getJSONObject("function").getString("name"),
                    style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.outline,
                )
            }
            if (!content.isNullOrBlank()) Card { SelectionContainer { Text(remember(content) { markdown(content) }, Modifier.padding(10.dp)) } }
        }
        "tool" -> {
            val file = runCatching { JSONObject(content!!) }.getOrNull()?.takeIf { it.optString("uri").startsWith("content://") && it.has("saved") && it.has("mime") } ?: return // nur echte gespeicherte Dateien, keine Web-Links
            AssistChip({
                try {
                    ctx.startActivity(viewIntent(Uri.parse(file.getString("uri")), file.getString("mime")))
                } catch (_: ActivityNotFoundException) {
                    Toast.makeText(ctx, "Keine App zum Öffnen gefunden", Toast.LENGTH_SHORT).show()
                }
            }, label = { Text("Öffnen: " + file.getString("saved")) }, leadingIcon = { Icon(Icons.Default.Share, null) })
        }
    }
}

@Composable
private fun SettingsDialog(onDismiss: () -> Unit) {
    val p = Agent.prefs(LocalContext.current)
    var url by remember { mutableStateOf(p.getString("base_url", DEFAULT_URL)!!) }
    var key by remember { mutableStateOf(p.getString("api_key", "")!!) }
    var model by remember { mutableStateOf(p.getString("model", DEFAULT_MODEL)!!) }
    val urlOk = url.startsWith("http://") || url.startsWith("https://")
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("KI-Schnittstelle") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(url, { url = it.trim() }, label = { Text("Base-URL (OpenAI-kompatibel)") }, isError = !urlOk, singleLine = true)
                OutlinedTextField(key, { key = it.trim() }, label = { Text("API-Key") }, visualTransformation = PasswordVisualTransformation(), singleLine = true)
                OutlinedTextField(model, { model = it.trim() }, label = { Text("Modell") }, singleLine = true)
            }
        },
        confirmButton = {
            TextButton({
                p.edit().putString("base_url", url).putString("api_key", key).putString("model", model).apply()
                onDismiss()
            }, enabled = urlOk && model.isNotBlank()) { Text("Speichern") }
        },
        dismissButton = { TextButton(onDismiss) { Text("Abbrechen") } },
        properties = KEEP_OPEN,
    )
}

// ---------- Einkauf ----------

@Composable
private fun ShoppingTab() {
    var name by rememberSaveable { mutableStateOf("") }
    val all = watch("shopping")
    fun add() { Store.add("shopping", JSONObject().put("name", name.trim()).put("done", false)); name = "" }
    Column {
        Header("Einkaufsliste") {
            TextButton({ all.filter { it.optBoolean("done") }.forEach { Store.remove("shopping", it.getInt("id")) } }) { Text("Erledigte löschen") }
        }
        Row(Modifier.padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(name, { name = it }, Modifier.weight(1f), placeholder = { Text("Artikel") }, singleLine = true)
            IconButton(::add, enabled = name.isNotBlank()) { Icon(Icons.Default.Add, "Hinzufügen") }
        }
        LazyColumn {
            items(all, key = { it.getInt("id") }) { item ->
                val done = item.optBoolean("done")
                ListItem(
                    headlineContent = { Text(item.getString("name"), textDecoration = if (done) TextDecoration.LineThrough else null) },
                    supportingContent = textOrNull(item.optString("qty")),
                    leadingContent = { Checkbox(done, { Store.update("shopping", item.getInt("id"), JSONObject().put("done", it)) }) },
                    trailingContent = { DeleteButton("shopping", item.getInt("id")) },
                )
            }
        }
    }
}

// ---------- Fitness ----------

@Composable
private fun FitnessTab() {
    var editing by remember { mutableStateOf<JSONObject?>(null) }
    val all = watch("fitness")
    Column {
        Header("Fitnessplan") { IconButton({ editing = JSONObject() }) { Icon(Icons.Default.Add, "Übung hinzufügen") } }
        LazyColumn {
            Store.DAYS.forEach { day ->
                val ofDay = all.filter { it.getString("day") == day }
                if (ofDay.isNotEmpty()) item(key = day) {
                    Text(day, style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary, modifier = Modifier.padding(start = 16.dp, top = 12.dp))
                }
                items(ofDay, key = { it.getInt("id") }) { e ->
                    val sets = intText(e, "sets")
                    val reps = intText(e, "reps")
                    val amount = when {
                        sets.isNotEmpty() && reps.isNotEmpty() -> "$sets × $reps"
                        sets.isNotEmpty() -> "$sets Sätze"
                        reps.isNotEmpty() -> "$reps Wdh."
                        else -> ""
                    }
                    val detail = (amount + (e.optDouble("weight").takeIf { !it.isNaN() }?.let { " @ $it kg" } ?: "")).trim()
                    ListItem(
                        headlineContent = { Text(e.getString("exercise")) },
                        supportingContent = textOrNull(detail),
                        trailingContent = { DeleteButton("fitness", e.getInt("id")) },
                        modifier = Modifier.clickable(onClickLabel = "Bearbeiten") { editing = e },
                    )
                }
            }
        }
    }
    editing?.let { FitnessDialog(it) { editing = null } }
}

/** Ganzzahl-Feld als Text, leer wenn nicht gesetzt. */
private fun intText(e: JSONObject, key: String) = (e.opt(key) as? Number)?.toInt()?.toString() ?: e.optString(key)

/** Neues Element anlegen oder bestehendes (hat id) ändern; JSONObject.NULL entfernt ein Feld. */
private fun upsert(kind: String, item: JSONObject, fields: JSONObject) {
    // Hat der Agent den Eintrag inzwischen gelöscht, neu anlegen statt die Eingabe zu verwerfen
    if (!item.has("id") || Store.update(kind, item.getInt("id"), fields) == null) Store.add(kind, fields)
}

@Composable
private fun FitnessDialog(item: JSONObject, onDismiss: () -> Unit) {
    var exercise by remember { mutableStateOf(item.optString("exercise").ifBlank { Store.EXERCISES[0] }) }
    var menu by remember { mutableStateOf(false) }
    var day by remember { mutableStateOf(item.optString("day").ifBlank { Store.DAYS[0] }) }
    var sets by remember { mutableStateOf(if (item.has("id")) intText(item, "sets") else "3") }
    var reps by remember { mutableStateOf(if (item.has("id")) intText(item, "reps") else "10") }
    var weight by remember { mutableStateOf(item.optDouble("weight").takeIf { !it.isNaN() }?.toString().orEmpty()) }
    val kg = weight.replace(',', '.').toDoubleOrNull()?.takeIf { it.isFinite() }
    val setsOk = sets.isBlank() || sets.toIntOrNull() != null
    val repsOk = reps.isBlank() || reps.toIntOrNull() != null
    val weightOk = weight.isBlank() || kg != null
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(if (item.has("id")) "Übung bearbeiten" else "Übung hinzufügen") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Box {
                    OutlinedButton({ menu = true }) { Text(exercise); Icon(Icons.Default.ArrowDropDown, "Übung wählen") }
                    DropdownMenu(menu, { menu = false }) {
                        Store.EXERCISES.forEach { DropdownMenuItem({ Text(it) }, { exercise = it; menu = false }) }
                    }
                }
                Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    Store.DAYS.forEach { FilterChip(day == it, { day = it }, { Text(it) }) }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    val num = KeyboardOptions(keyboardType = KeyboardType.Number)
                    OutlinedTextField(sets, { sets = it }, Modifier.weight(1f), label = { Text("Sätze") }, isError = !setsOk, keyboardOptions = num, singleLine = true)
                    OutlinedTextField(reps, { reps = it }, Modifier.weight(1f), label = { Text("Wdh.") }, isError = !repsOk, keyboardOptions = num, singleLine = true)
                    OutlinedTextField(weight, { weight = it }, Modifier.weight(1f), label = { Text("kg") }, isError = !weightOk, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal), singleLine = true)
                }
            }
        },
        confirmButton = {
            TextButton({
                upsert("fitness", item, JSONObject().put("exercise", exercise).put("day", day)
                    .put("sets", sets.toIntOrNull() ?: JSONObject.NULL).put("reps", reps.toIntOrNull() ?: JSONObject.NULL)
                    .put("weight", kg ?: JSONObject.NULL))
                onDismiss()
            }, enabled = setsOk && repsOk && weightOk) { Text("Speichern") }
        },
        dismissButton = { TextButton(onDismiss) { Text("Abbrechen") } },
        properties = KEEP_OPEN,
    )
}

// ---------- Kalender ----------

@Composable
private fun CalendarTab() {
    var month by rememberSaveable { mutableStateOf(YearMonth.now()) }
    var day by rememberSaveable { mutableStateOf(LocalDate.now()) }
    var editing by remember { mutableStateOf<JSONObject?>(null) }
    val events = watch("calendar").sortedBy { it.getString("start") }
    val busyDays = events.map { it.getString("start").take(10) }.toSet()
    val offset = month.atDay(1).dayOfWeek.value - 1 // Montag = 0

    Column {
        Row(verticalAlignment = Alignment.CenterVertically) {
            IconButton({ month = month.minusMonths(1) }) { Icon(Icons.AutoMirrored.Filled.KeyboardArrowLeft, "Voriger Monat") }
            Text(month.format(DateTimeFormatter.ofPattern("LLLL yyyy", Locale.GERMAN)), Modifier.weight(1f), textAlign = TextAlign.Center, style = MaterialTheme.typography.titleMedium)
            IconButton({ month = month.plusMonths(1) }) { Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, "Nächster Monat") }
        }
        Row { Store.DAYS.forEach { Text(it, Modifier.weight(1f), textAlign = TextAlign.Center, style = MaterialTheme.typography.labelSmall) } }
        for (week in 0 until (offset + month.lengthOfMonth() + 6) / 7) Row {
            for (d in 0..6) {
                val n = week * 7 + d - offset + 1
                Box(Modifier.weight(1f).height(44.dp), contentAlignment = Alignment.Center) {
                    if (n in 1..month.lengthOfMonth()) {
                        val date = month.atDay(n)
                        val sel = date == day
                        Column(
                            Modifier.size(40.dp).clip(CircleShape)
                                .background(if (sel) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surface)
                                .clickable(role = Role.Button) { day = date },
                            horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center,
                        ) {
                            Text("$n", color = if (sel) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurface)
                            if (date.toString() in busyDays) Box(Modifier.size(5.dp).clip(CircleShape).background(if (sel) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.primary))
                        }
                    }
                }
            }
        }
        HorizontalDivider(Modifier.padding(top = 4.dp))
        Header(day.format(DateTimeFormatter.ofPattern("EEEE, d. MMMM", Locale.GERMAN))) {
            IconButton({ editing = JSONObject().put("start", "${day}T09:00").put("remind_min", 15) }) { Icon(Icons.Default.Add, "Termin hinzufügen") }
        }
        LazyColumn {
            items(events.filter { it.getString("start").startsWith(day.toString()) }, key = { it.getInt("id") }) { e ->
                ListItem(
                    headlineContent = { Text(e.getString("title")) },
                    overlineContent = { Text(e.getString("start").substringAfter('T') + if (e.has("remind_min")) "  🔔 ${e.getInt("remind_min")} min vorher" else "") },
                    supportingContent = textOrNull(e.optString("note")),
                    trailingContent = { DeleteButton("calendar", e.getInt("id")) },
                    modifier = Modifier.clickable(onClickLabel = "Bearbeiten") { editing = e },
                )
            }
        }
    }
    editing?.let { EventDialog(it) { editing = null } }
}

@Composable
private fun EventDialog(item: JSONObject, onDismiss: () -> Unit) {
    val start = item.getString("start")
    var title by remember { mutableStateOf(item.optString("title")) }
    var date by remember { mutableStateOf(start.take(10)) }
    var time by remember { mutableStateOf(start.substringAfter('T').take(5)) }
    var remind by remember { mutableStateOf(if (item.has("remind_min")) item.getInt("remind_min").toString() else "") }
    var note by remember { mutableStateOf(item.optString("note")) }
    val parsedDate = runCatching { LocalDate.parse(date.trim()) }.getOrNull()
    val parsed = runCatching { LocalTime.parse(time.trim(), DateTimeFormatter.ofPattern("H:mm")) }.getOrNull()
    val ok = title.isNotBlank() && parsedDate != null && parsed != null && (remind.isBlank() || remind.toIntOrNull() != null)
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(if (item.has("id")) "Termin bearbeiten" else "Neuer Termin") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(title, { title = it }, label = { Text("Titel") }, singleLine = true)
                OutlinedTextField(date, { date = it }, label = { Text("Datum (JJJJ-MM-TT)") }, isError = parsedDate == null, singleLine = true)
                OutlinedTextField(time, { time = it }, label = { Text("Uhrzeit (HH:mm)") }, isError = parsed == null, singleLine = true)
                OutlinedTextField(remind, { remind = it }, label = { Text("Erinnerung, Minuten vorher (leer = keine)") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), singleLine = true)
                OutlinedTextField(note, { note = it }, label = { Text("Notiz") })
            }
        },
        confirmButton = {
            TextButton({
                upsert("calendar", item, JSONObject().put("title", title.trim()).put("start", "${parsedDate}T$parsed")
                    .put("remind_min", remind.toIntOrNull() ?: JSONObject.NULL)
                    .put("note", note.trim().ifBlank { JSONObject.NULL }))
                onDismiss()
            }, enabled = ok) { Text("Speichern") }
        },
        dismissButton = { TextButton(onDismiss) { Text("Abbrechen") } },
        properties = KEEP_OPEN,
    )
}

// ---------- Notizen ----------

@Composable
private fun NotesTab() {
    var editing by remember { mutableStateOf<JSONObject?>(null) }
    val notes = watch("notes").reversed()
    Column {
        Header("Notizen") { IconButton({ editing = JSONObject() }) { Icon(Icons.Default.Add, "Notiz hinzufügen") } }
        LazyColumn {
            items(notes, key = { it.getInt("id") }) { n ->
                ListItem(
                    headlineContent = { Text(n.optString("title").ifBlank { n.getString("text").lineSequence().first() }, maxLines = 1) },
                    supportingContent = { Text(n.getString("text"), maxLines = 2) },
                    trailingContent = { DeleteButton("notes", n.getInt("id")) },
                    modifier = Modifier.clickable { editing = n },
                )
            }
        }
    }
    editing?.let { NoteDialog(it) { editing = null } }
}

@Composable
private fun NoteDialog(note: JSONObject, onDismiss: () -> Unit) {
    var title by remember { mutableStateOf(note.optString("title")) }
    var text by remember { mutableStateOf(note.optString("text")) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(if (note.has("id")) "Notiz bearbeiten" else "Neue Notiz") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(title, { title = it }, label = { Text("Titel") }, singleLine = true)
                OutlinedTextField(text, { text = it }, Modifier.heightIn(min = 160.dp), label = { Text("Text") })
            }
        },
        confirmButton = {
            TextButton({
                upsert("notes", note, JSONObject().put("title", title.trim()).put("text", text))
                onDismiss()
            }, enabled = text.isNotBlank()) { Text("Speichern") }
        },
        dismissButton = { TextButton(onDismiss) { Text("Abbrechen") } },
        properties = KEEP_OPEN,
    )
}
