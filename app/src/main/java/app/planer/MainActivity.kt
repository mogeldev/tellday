package app.planer

import android.Manifest
import android.app.NotificationManager
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import androidx.compose.ui.res.painterResource
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.util.Base64
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.ui.graphics.asImageBitmap
import org.json.JSONArray
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.staggeredgrid.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowLeft
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.DialogProperties
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.verticalScroll
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.time.DayOfWeek
import java.time.Instant
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.LocalTime
import java.time.YearMonth
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.format.TextStyle
import java.util.Locale

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge() // auch: dunkle Statusleisten-Symbole im hellen Modus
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

/** Heute die Uhrzeit, sonst das Datum. */
private fun dayLabel(t: LocalDateTime): String =
    t.format(DateTimeFormatter.ofPattern(if (t.toLocalDate() == LocalDate.now()) "HH:mm" else "d. MMM", Locale.GERMAN))

private fun textOrNull(s: String): (@Composable () -> Unit)? = if (s.isBlank()) null else { { Text(s) } }

@Composable
fun App() {
    var tab by rememberSaveable { mutableIntStateOf(0) }
    val drafts = rememberSaveableStateHolder() // halb Getipptes überlebt den Tabwechsel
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
                0 -> drafts.SaveableStateProvider(0) { ChatTab() }
                1 -> drafts.SaveableStateProvider(1) { ShoppingTab() }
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

@Composable
private fun ConfirmDelete(title: String, text: String, onDismiss: () -> Unit, onDelete: () -> Unit) = AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text(title) },
    text = { Text(text) },
    confirmButton = { TextButton({ onDismiss(); onDelete() }) { Text("Löschen") } },
    dismissButton = { TextButton(onDismiss) { Text("Abbrechen") } },
)

// ---------- Chat ----------

/** Der offene Chat, links zum Aufziehen die Liste aller Chats. */
@Composable
private fun ChatTab() {
    val chat = Agent.current ?: return
    val drawer = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    BackHandler(drawer.isOpen) { scope.launch { drawer.close() } }
    ModalNavigationDrawer({
        ModalDrawerSheet {
            ChatList(chat) { it(); scope.launch { drawer.close() } }
        }
    }, drawerState = drawer) { ChatView(chat) { scope.launch { drawer.open() } } }
}

/** [act] führt die Aktion aus und schließt die Liste. */
@Composable
private fun ChatList(current: Chat, act: (() -> Unit) -> Unit) {
    Text("Chats", Modifier.padding(start = 28.dp, top = 20.dp, bottom = 12.dp), style = MaterialTheme.typography.titleLarge)
    NavigationDrawerItem({ Text("Neuer Chat") }, false, { act(Agent::newChat) }, Modifier.padding(horizontal = 12.dp), icon = { Icon(Icons.Default.Add, null) })
    HorizontalDivider(Modifier.padding(horizontal = 28.dp, vertical = 8.dp))
    LazyColumn(contentPadding = PaddingValues(horizontal = 12.dp)) {
        items(Agent.chats.sortedByDescending { it.updated }) { c ->
            NavigationDrawerItem(
                { Text(c.title.ifBlank { "Ohne Titel" }, maxLines = 1, overflow = TextOverflow.Ellipsis) }, c == current, { act { Agent.open(c) } },
                badge = { if (c.busy) CircularProgressIndicator(Modifier.size(16.dp), strokeWidth = 2.dp) else Text(dayLabel(LocalDateTime.ofInstant(Instant.ofEpochMilli(c.updated), ZoneId.systemDefault()))) },
            )
        }
    }
}

@Composable
private fun ChatView(chat: Chat, onList: () -> Unit) {
    val ctx = LocalContext.current
    var input by rememberSaveable { mutableStateOf("") }
    var image by rememberSaveable { mutableStateOf<Uri?>(null) }
    val pick = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { if (it != null) image = it }
    val dictate = { Voice.toggle(ctx) }
    LaunchedEffect(Voice.text) {
        if (Voice.text.isNotEmpty()) { input = (input.trimEnd() + " " + Voice.text).trim(); Voice.text = "" }
    }
    val micPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) dictate() else Toast.makeText(ctx, "Ohne Mikrofon-Berechtigung keine Spracheingabe", Toast.LENGTH_SHORT).show()
    }
    var settings by remember { mutableStateOf(Agent.providers.isEmpty()) }
    var picking by remember { mutableStateOf(false) }
    val provider = Agent.provider(chat.model)
    val pickModel = { if (Agent.providers.isEmpty()) settings = true else picking = true }
    var menu by remember { mutableStateOf(false) }
    var renaming by remember { mutableStateOf(false) }
    var sizing by remember { mutableStateOf(false) }
    var speech by remember { mutableStateOf(false) }
    var deleting by remember { mutableStateOf(false) }
    val list = remember(chat) { LazyListState(chat.history.lastIndex.coerceAtLeast(0)) }
    LaunchedEffect(chat, chat.history.size) { if (chat.history.isNotEmpty()) list.animateScrollToItem(chat.history.lastIndex) }

    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(start = 4.dp, end = 4.dp, top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onList) { Icon(Icons.Default.Menu, "Alle Chats") }
            Text(chat.title.ifBlank { "Neuer Chat" }, Modifier.weight(1f), style = MaterialTheme.typography.titleLarge, maxLines = 1, overflow = TextOverflow.Ellipsis)
            IconButton(Agent::newChat, enabled = chat.history.isNotEmpty()) { Icon(Icons.Default.Add, "Neuer Chat") }
            Box {
                IconButton({ menu = true }) { Icon(Icons.Default.MoreVert, "Mehr") }
                DropdownMenu(menu, { menu = false }) {
                    // Nicht während der Agent arbeitet: Umbenennen würde einen halben Durchlauf speichern, nach dem Löschen legte er den Chat wieder an
                    val idle = chat.history.isNotEmpty() && !chat.busy
                    DropdownMenuItem({ Text("Umbenennen") }, { menu = false; renaming = true }, enabled = idle)
                    DropdownMenuItem({ Text("Chat löschen") }, { menu = false; deleting = true }, enabled = idle)
                    DropdownMenuItem({ Text("Kontextfenster") }, { menu = false; sizing = true }, enabled = !chat.busy)
                    DropdownMenuItem({ Text("Spracheingabe") }, { menu = false; speech = true })
                    DropdownMenuItem({ Text("KI-Schnittstellen") }, { menu = false; settings = true })
                }
            }
        }
        AssistChip(
            pickModel, enabled = !chat.busy, modifier = Modifier.padding(horizontal = 12.dp),
            label = { Text(if (provider == null) "Modell auswählen" else "${chat.model?.id} · ${provider.name}", maxLines = 1, overflow = TextOverflow.Ellipsis) },
            trailingIcon = { Icon(Icons.Default.ArrowDropDown, "Modell wechseln") },
        )
        LazyColumn(Modifier.weight(1f), state = list, contentPadding = PaddingValues(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            items(chat.history) { Bubble(it) }
        }
        if (chat.busy) LinearProgressIndicator(Modifier.fillMaxWidth())
        chat.error?.let { Text(it, color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(horizontal = 12.dp)) }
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
            IconButton({ if (provider == null) pickModel() else { chat.send(ctx, input.trim(), image); input = ""; image = null } }, enabled = (input.isNotBlank() || image != null) && !chat.busy) {
                Icon(Icons.AutoMirrored.Filled.Send, "Senden")
            }
        }
    }
    // Nach dem Einrichten gleich das Modell wählen lassen
    if (settings) ProvidersDialog { settings = false; if (provider == null && Agent.providers.isNotEmpty()) picking = true }
    if (picking) ModelDialog(chat) { picking = false }
    if (sizing) ContextDialog(chat) { sizing = false }
    if (speech) SpeechDialog { speech = false }
    if (renaming) NameDialog("Chat umbenennen", chat.title, { renaming = false }) { chat.title = it; chat.save(chat.updated) }
    if (deleting) ConfirmDelete("Chat löschen?", "„${chat.title.ifBlank { "Ohne Titel" }}“ wird gelöscht. Deine Listen, Termine und Notizen bleiben erhalten.", { deleting = false }) {
        if (!chat.busy) Agent.delete(chat)
    }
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

private fun tokens(n: Int) = "%,d Tokens".format(Locale.GERMAN, n)

/** Modelle aller Schnittstellen zur Auswahl für diesen Chat. */
@Composable
private fun ModelDialog(chat: Chat, onDismiss: () -> Unit) {
    val ctx = LocalContext.current
    val results = remember { mutableStateMapOf<String, Result<List<Model>>>() }
    var query by remember { mutableStateOf("") }
    val q = query.trim()
    val pick = { m: Model -> chat.choose(ctx, m); onDismiss() }
    Agent.providers.forEach { p ->
        LaunchedEffect(p) { results[p.id] = withContext(Dispatchers.IO) { runCatching { Agent.models(p) } } }
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Modell für diesen Chat") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(query, { query = it }, label = { Text("Suchen oder Name eingeben") }, singleLine = true)
                LazyColumn {
                    Agent.providers.forEach { p ->
                        val found = results[p.id]
                        val hits = found?.getOrNull().orEmpty().filter { it.id.contains(q, ignoreCase = true) }
                        item {
                            Text(p.name, Modifier.padding(top = 12.dp, bottom = 4.dp), style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary)
                            if (found == null) LinearProgressIndicator(Modifier.fillMaxWidth())
                            else if (found.isFailure) Text("Liste nicht geladen: ${found.exceptionOrNull()?.message}. Du kannst den Modellnamen oben eingeben.", color = MaterialTheme.colorScheme.error)
                            else if (hits.isEmpty()) Text("Kein Modell gefunden.")
                        }
                        items(hits) { ModelRow(it.id, if (it.context > 0) tokens(it.context) else "", it.provider == chat.model?.provider && it.id == chat.model?.id) { pick(it) } }
                        // Für Anbieter ohne (vollständige) Liste
                        if (q.isNotEmpty() && hits.none { it.id == q }) item { ModelRow("„$q“ verwenden", "Name von Hand", false) { pick(Model(p.id, q, 0)) } }
                    }
                }
            }
        },
        confirmButton = { TextButton(onDismiss) { Text("Abbrechen") } },
    )
}

@Composable
private fun ModelRow(name: String, detail: String, selected: Boolean, onClick: () -> Unit) = ListItem(
    headlineContent = { Text(name) },
    supportingContent = textOrNull(detail),
    trailingContent = if (selected) { { Icon(Icons.Default.Check, "Ausgewählt") } } else null,
    modifier = Modifier.clickable(onClick = onClick),
    colors = ListItemDefaults.colors(containerColor = Color.Transparent),
)

/** Wie viel Verlauf dieser Chat an das Modell schickt, höchstens so viel, wie das Modell kann. */
@Composable
private fun ContextDialog(chat: Chat, onDismiss: () -> Unit) {
    val max = chat.modelLimit
    val current = minOf(chat.context, max)
    val sizes = (listOf(8_000, 32_000, 128_000, 200_000, 500_000).filter { it < max } + max + current).distinct().sorted()
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Kontextfenster") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text("So viel Verlauf dieses Chats sieht die KI. Mehr Kontext kostet bei langen Chats mehr und dauert länger.")
                sizes.forEach { n ->
                    val pick = {
                        chat.context = n
                        if (chat.history.isNotEmpty()) chat.save(chat.updated)
                        onDismiss()
                    }
                    Row(Modifier.fillMaxWidth().selectable(n == current, role = Role.RadioButton, onClick = pick).padding(vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                        RadioButton(n == current, null)
                        Text(tokens(n), Modifier.padding(start = 12.dp))
                    }
                }
            }
        },
        confirmButton = { TextButton(onDismiss) { Text("Abbrechen") } },
    )
}

/** Sprachmodell wählen, mit Warnung, wenn das Handy dafür zu schwach ist. */
@Composable
private fun SpeechDialog(onDismiss: () -> Unit) {
    val ctx = LocalContext.current
    var selected by remember { mutableStateOf(Voice.model(ctx)) }
    var risky by remember { mutableStateOf<SpeechModel?>(null) }
    var phone by remember { mutableStateOf(Phone.read(ctx)) }
    val idle = Voice.status == null
    fun select(m: SpeechModel) { Voice.select(ctx, m); selected = m }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Spracheingabe") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text("Dein Handy: %.1f GB Arbeitsspeicher, %d Kerne, %.1f GB frei".format(Locale.GERMAN, phone.ramMb / 1024.0, phone.cores, phone.freeMb / 1000.0))
                SpeechModel.entries.forEach { m ->
                    val downloaded = remember(phone) { m.path(ctx).exists() }
                    val problem = m.problem(phone, downloaded)
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Row(
                            Modifier.weight(1f).selectable(m == selected, enabled = idle, role = Role.RadioButton) { if (problem != null && m != selected) risky = m else select(m) }.padding(vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            RadioButton(m == selected, null, enabled = idle)
                            Column(Modifier.padding(start = 12.dp)) {
                                Text(m.title, style = MaterialTheme.typography.bodyLarge)
                                Text("${m.note} · " + if (downloaded) "geladen" else "${m.sizeMb} MB Download", style = MaterialTheme.typography.bodySmall)
                                problem?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error) }
                            }
                        }
                        if (downloaded && m != selected) IconButton({ m.path(ctx).delete(); phone = Phone.read(ctx) }, enabled = idle) { Icon(Icons.Default.Delete, "${m.title} vom Handy löschen") }
                    }
                }
                Text("Ein neues Modell lädt beim nächsten Diktat, am besten im WLAN.", Modifier.padding(top = 8.dp), style = MaterialTheme.typography.bodySmall)
            }
        },
        confirmButton = { TextButton(onDismiss) { Text("Fertig") } },
    )
    risky?.let { m ->
        AlertDialog(
            onDismissRequest = { risky = null },
            title = { Text("${m.title} trotzdem verwenden?") },
            text = { Text(m.problem(phone, m.path(ctx).exists()).orEmpty()) },
            confirmButton = { TextButton({ select(m); risky = null }) { Text("Trotzdem verwenden") } },
            dismissButton = { TextButton({ risky = null }) { Text("Abbrechen") } },
        )
    }
}

/** Alle KI-Schnittstellen: anlegen, ändern, löschen. */
@Composable
private fun ProvidersDialog(onDismiss: () -> Unit) {
    val new = { Provider("${System.currentTimeMillis()}", "", DEFAULT_URL, "") }
    var editing by remember { mutableStateOf(if (Agent.providers.isEmpty()) new() else null) } // erster Start: gleich eintragen
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("KI-Schnittstellen") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                if (Agent.providers.isEmpty()) Text("Noch keine Schnittstelle eingetragen.")
                Agent.providers.forEach { p ->
                    ListItem(
                        headlineContent = { Text(p.name) },
                        supportingContent = { Text(p.url) },
                        modifier = Modifier.clickable(onClickLabel = "Bearbeiten") { editing = p },
                        colors = ListItemDefaults.colors(containerColor = Color.Transparent),
                    )
                }
                TextButton({ editing = new() }) { Icon(Icons.Default.Add, null); Text("Schnittstelle hinzufügen", Modifier.padding(start = 8.dp)) }
            }
        },
        confirmButton = { TextButton(onDismiss) { Text("Fertig") } },
    )
    editing?.let { ProviderDialog(it) { editing = null } }
}

@Composable
private fun ProviderDialog(p: Provider, onDismiss: () -> Unit) {
    val ctx = LocalContext.current
    var name by remember { mutableStateOf(p.name) }
    var url by remember { mutableStateOf(p.url) }
    var key by remember { mutableStateOf(p.key) }
    var deleting by remember { mutableStateOf(false) }
    val known = Agent.providers.any { it.id == p.id }
    val urlOk = url.startsWith("http://") || url.startsWith("https://")
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(if (known) "Schnittstelle bearbeiten" else "Neue KI-Schnittstelle") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(name, { name = it }, label = { Text("Name (optional)") }, singleLine = true)
                OutlinedTextField(url, { url = it.trim() }, label = { Text("Base-URL (OpenAI-kompatibel)") }, isError = !urlOk, singleLine = true)
                OutlinedTextField(key, { key = it.trim() }, label = { Text("API-Key") }, visualTransformation = PasswordVisualTransformation(), singleLine = true)
                if (known) TextButton({ deleting = true }) { Text("Schnittstelle löschen", color = MaterialTheme.colorScheme.error) }
            }
        },
        confirmButton = {
            TextButton({
                val saved = Provider(p.id, name.trim().ifEmpty { Agent.hostName(url) }, url, key)
                Agent.saveProviders(ctx, if (known) Agent.providers.map { if (it.id == p.id) saved else it } else Agent.providers + saved)
                onDismiss()
            }, enabled = urlOk) { Text("Speichern") }
        },
        dismissButton = { TextButton(onDismiss) { Text("Abbrechen") } },
        properties = KEEP_OPEN,
    )
    if (deleting) ConfirmDelete("Schnittstelle löschen?", "„${p.name}“ wird samt API-Key gelöscht. Chats bleiben erhalten, brauchen dann aber ein anderes Modell.", { deleting = false }) {
        Agent.saveProviders(ctx, Agent.providers.filter { it.id != p.id })
        onDismiss()
    }
}

// ---------- Mehrere Listen / Pläne ----------

/**
 * Rahmen für Tabs mit mehreren Listen: Auswahl oben, anlegen, umbenennen, löschen. Die Auswahl bleibt über Neustarts gemerkt.
 * [groups] sind z. B. "plans", [kind] die Einträge darin, die über [key] auf ihren Plan zeigen.
 * [content] bekommt die gewählte id (null: noch keine Liste, nur ohne [emptyText]) und ihre Einträge.
 */
@Composable
private fun GroupTab(
    title: String, noun: String, groups: String, kind: String, key: String, newTitle: String, emptyText: String?,
    count: (Int) -> String, content: @Composable (Int?, List<JSONObject>) -> Unit,
) {
    val prefs = Agent.prefs(LocalContext.current)
    var selected by remember { mutableIntStateOf(prefs.getInt(key, 0)) }
    var naming by remember { mutableStateOf<JSONObject?>(null) } // ohne id: neu
    var deleting by remember { mutableStateOf(false) }
    var menu by remember { mutableStateOf(false) }
    val all = watch(groups)
    val group = all.find { it.getInt("id") == selected } ?: all.firstOrNull()
    val id = group?.getInt("id")
    val entries = watch(kind).filter { it.optInt(key) == id }
    fun select(id: Int) { selected = id; prefs.edit().putInt(key, id).apply() }

    Column {
        Header(title) {
            IconButton({ naming = JSONObject() }) { Icon(Icons.Default.Add, newTitle) }
            if (group != null) Box {
                IconButton({ menu = true }) { Icon(Icons.Default.MoreVert, "$noun bearbeiten") }
                DropdownMenu(menu, { menu = false }) {
                    DropdownMenuItem({ Text("Umbenennen") }, { menu = false; naming = group })
                    DropdownMenuItem({ Text("$noun löschen") }, { menu = false; deleting = true })
                }
            }
        }
        if (group == null && emptyText != null) {
            Text(emptyText, Modifier.padding(16.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
            Button({ naming = JSONObject() }, Modifier.padding(horizontal = 16.dp)) { Text(newTitle) }
        } else {
            Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                all.forEach { g -> FilterChip(g == group, { select(g.getInt("id")) }, { Text(g.getString("name")) }) }
            }
            content(id, entries)
        }
    }
    naming?.let { item ->
        NameDialog(if (item.has("id")) "$noun umbenennen" else newTitle, item.optString("name"), { naming = null }) {
            select(upsert(groups, item, JSONObject().put("name", it)).getInt("id"))
        }
    }
    if (deleting && group != null) ConfirmDelete("$noun löschen?", "„${group.getString("name")}“ wird mit ${count(entries.size)} gelöscht.", { deleting = false }) {
        Store.remove(groups, group.getInt("id"))
    }
}

@Composable
private fun NameDialog(title: String, initial: String, onDismiss: () -> Unit, onSave: (String) -> Unit) {
    var name by remember { mutableStateOf(initial) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(title) },
        text = { OutlinedTextField(name, { name = it }, label = { Text("Name") }, singleLine = true) },
        confirmButton = { TextButton({ onSave(name.trim()); onDismiss() }, enabled = name.isNotBlank()) { Text("Speichern") } },
        dismissButton = { TextButton(onDismiss) { Text("Abbrechen") } },
        properties = KEEP_OPEN,
    )
}

// ---------- Einkauf ----------

@Composable
private fun ShoppingTab() {
    var name by rememberSaveable { mutableStateOf("") }
    // Ohne Liste gleich lostippen: der Store legt beim ersten Artikel eine an
    GroupTab("Einkaufslisten", "Liste", "lists", "shopping", "list", "Neue Einkaufsliste", null, { if (it == 1) "einem Artikel" else "$it Artikeln" }) { list, items ->
        fun add() { Store.add("shopping", JSONObject().put("list", list).put("name", name.trim()).put("done", false)); name = "" }
        val done = items.filter { it.optBoolean("done") }
        Row(Modifier.padding(horizontal = 12.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(name, { name = it }, Modifier.weight(1f), placeholder = { Text("Artikel") }, singleLine = true)
            IconButton(::add, enabled = name.isNotBlank()) { Icon(Icons.Default.Add, "Hinzufügen") }
        }
        if (done.isNotEmpty()) TextButton({ done.forEach { Store.remove("shopping", it.getInt("id")) } }, Modifier.padding(horizontal = 4.dp)) { Text("Erledigte löschen (${done.size})") }
        LazyColumn {
            items(items, key = { it.getInt("id") }) { item ->
                val checked = item.optBoolean("done")
                ListItem(
                    headlineContent = { Text(item.getString("name"), textDecoration = if (checked) TextDecoration.LineThrough else null) },
                    supportingContent = textOrNull(item.optString("qty")),
                    leadingContent = { Checkbox(checked, { Store.update("shopping", item.getInt("id"), JSONObject().put("done", it)) }) },
                    trailingContent = { DeleteButton("shopping", item.getInt("id")) },
                )
            }
        }
    }
}

// ---------- Fitness ----------

/** Mehrere Trainingspläne, jeder mit Montag bis Sonntag. */
@Composable
private fun FitnessTab() {
    var editing by remember { mutableStateOf<JSONObject?>(null) }
    GroupTab(
        "Trainingspläne", "Plan", "plans", "fitness", "plan", "Neuer Trainingsplan", "Noch kein Trainingsplan.", { if (it == 1) "einer Übung" else "$it Übungen" },
    ) { plan, exercises ->
        LazyColumn(contentPadding = PaddingValues(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            items(Store.DAYS, key = { it }) { day ->
                DayCard(day, exercises.filter { it.getString("day") == day }, { editing = JSONObject().put("plan", plan).put("day", day) }) { editing = it }
            }
        }
        // Löscht der Agent den Plan währenddessen, gehört die Übung nirgends mehr hin: Dialog schließen
        editing?.takeIf { it.optInt("plan") == plan }?.let { FitnessDialog(it) { editing = null } }
    }
}

@Composable
private fun DayCard(day: String, exercises: List<JSONObject>, onAdd: () -> Unit, onEdit: (JSONObject) -> Unit) {
    val name = DayOfWeek.of(Store.DAYS.indexOf(day) + 1).getDisplayName(TextStyle.FULL, Locale.GERMAN)
    Card(Modifier.fillMaxWidth(), shape = MaterialTheme.shapes.large) {
        Row(Modifier.padding(start = 16.dp, end = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(name, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
            if (exercises.isEmpty()) Text("Ruhetag", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            IconButton(onAdd) { Icon(Icons.Default.Add, "Übung am $name hinzufügen") }
        }
        exercises.forEach { e ->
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
                modifier = Modifier.clickable(onClickLabel = "Bearbeiten") { onEdit(e) },
                colors = ListItemDefaults.colors(containerColor = Color.Transparent),
            )
        }
    }
}

/** Ganzzahl-Feld als Text, leer wenn nicht gesetzt. */
private fun intText(e: JSONObject, key: String) = (e.opt(key) as? Number)?.toInt()?.toString() ?: e.optString(key)

/** Neues Element anlegen oder bestehendes (hat id) ändern; JSONObject.NULL entfernt ein Feld. */
private fun upsert(kind: String, item: JSONObject, fields: JSONObject): JSONObject {
    // Hat der Agent den Eintrag inzwischen gelöscht, neu anlegen statt die Eingabe zu verwerfen
    val updated = if (item.has("id")) Store.update(kind, item.getInt("id"), fields) else null
    return updated ?: Store.add(kind, fields)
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
                upsert("fitness", item, JSONObject().put("plan", item.getInt("plan")).put("exercise", exercise).put("day", day)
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
    val ctx = LocalContext.current
    var muted by remember { mutableStateOf(false) }
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) { muted = !ctx.getSystemService(NotificationManager::class.java).areNotificationsEnabled() }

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
        if (muted) TextButton({ ctx.startActivity(Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(Settings.EXTRA_APP_PACKAGE, ctx.packageName)) }) {
            Text("Benachrichtigungen sind aus, Erinnerungen kommen nicht an. Hier erlauben.", color = MaterialTheme.colorScheme.error)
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

/** Kartenfarben (hell, dunkel); die ID wählt, damit jede Notiz ihre Farbe behält. */
private val NOTE_COLORS = listOf(
    Color(0xFFFFF0B8) to Color(0xFF4A4320), Color(0xFFFFDBD1) to Color(0xFF53332C), Color(0xFFD2F0DB) to Color(0xFF23432F),
    Color(0xFFD5E7FC) to Color(0xFF22394F), Color(0xFFE8DDFB) to Color(0xFF3C3152),
)

@Composable
private fun noteColor(n: JSONObject): Color {
    val (light, dark) = NOTE_COLORS[n.optInt("id") % NOTE_COLORS.size]
    return if (isSystemInDarkTheme()) dark else light
}

private fun editedAt(n: JSONObject): LocalDateTime? = runCatching { LocalDateTime.parse(n.getString("edited")) }.getOrNull()

private fun noteGroup(n: JSONObject): String {
    val day = editedAt(n)?.toLocalDate() ?: return "Älter"
    val today = LocalDate.now()
    return when {
        day >= today -> "Heute"
        day >= today.minusDays(6) -> "Letzte 7 Tage"
        else -> "Älter"
    }
}

private fun editedLabel(n: JSONObject): String? = editedAt(n)?.let(::dayLabel)

/** Sanfter Verlauf mit Wellen am unteren Rand, in den Farben des Themes. */
@Composable
private fun Modifier.notesBackdrop(): Modifier {
    val c = MaterialTheme.colorScheme
    return drawBehind {
        drawRect(Brush.verticalGradient(listOf(c.surface, lerp(c.surface, c.primaryContainer, 0.6f))))
        fun wave(top: Float, swing: Float, color: Color) = drawPath(
            Path().apply {
                val (w, h) = size
                moveTo(0f, h * top)
                cubicTo(w * 0.3f, h * (top - swing), w * 0.6f, h * (top + swing), w, h * (top - swing / 2))
                lineTo(w, h)
                lineTo(0f, h)
                close()
            },
            color,
        )
        wave(0.62f, 0.12f, c.primary.copy(alpha = 0.10f))
        wave(0.74f, -0.10f, c.tertiary.copy(alpha = 0.14f))
        wave(0.86f, 0.07f, c.primary.copy(alpha = 0.18f))
    }
}

@Composable
private fun NotesTab() {
    var editing by remember { mutableStateOf<JSONObject?>(null) }
    val grid = rememberLazyStaggeredGridState() // hier, damit die Scrollposition den Editor überlebt
    Box(Modifier.fillMaxSize().notesBackdrop()) {
        editing?.let { NoteEditor(it) { editing = null } } ?: NoteGrid(grid) { editing = it }
    }
}

@Composable
private fun NoteGrid(state: LazyStaggeredGridState, onOpen: (JSONObject) -> Unit) {
    // Zuletzt bearbeitet zuerst; Notizen aus älteren Versionen haben kein "edited" und stehen unten
    val groups = watch("notes").sortedWith(compareBy({ it.optString("edited") }, { it.getInt("id") })).reversed().groupBy(::noteGroup)
    Column {
        Header("Notizen") { IconButton({ onOpen(JSONObject()) }) { Icon(Icons.Default.Add, "Notiz hinzufügen") } }
        if (groups.isEmpty()) Text("Noch keine Notizen. Tippe oben auf +.", Modifier.padding(16.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
        LazyVerticalStaggeredGrid(
            StaggeredGridCells.Adaptive(160.dp), Modifier.fillMaxSize(), state, contentPadding = PaddingValues(12.dp),
            verticalItemSpacing = 10.dp, horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            groups.forEach { (group, notes) ->
                item(key = group, span = StaggeredGridItemSpan.FullLine) {
                    Text(group, Modifier.padding(start = 4.dp, top = 6.dp), style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary)
                }
                items(notes, key = { it.getInt("id") }) { NoteCard(it) { onOpen(it) } }
            }
        }
    }
}

@Composable
private fun NoteCard(n: JSONObject, onClick: () -> Unit) {
    val title = n.optString("title").trim()
    val text = n.optString("text").trim()
    Card(onClick, Modifier.fillMaxWidth(), shape = MaterialTheme.shapes.large, colors = noteCardColors(n), elevation = CardDefaults.cardElevation(2.dp)) {
        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            if (title.isNotEmpty()) Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold, maxLines = 2, overflow = TextOverflow.Ellipsis)
            if (text.isNotEmpty()) Text(text, style = MaterialTheme.typography.bodyMedium, maxLines = 8, overflow = TextOverflow.Ellipsis)
            editedLabel(n)?.let { Text(it, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }
    }
}

@Composable
private fun noteCardColors(n: JSONObject) = CardDefaults.cardColors(noteColor(n), MaterialTheme.colorScheme.onSurface)

/** Notiz als Blatt über den ganzen Tab. Speichert von selbst beim Verlassen (Zurück, Tabwechsel, App in den Hintergrund). */
@Composable
private fun NoteEditor(note: JSONObject, onClose: () -> Unit) {
    var saved by remember { mutableStateOf(note) }
    var deleted by remember { mutableStateOf(false) }
    var deleting by remember { mutableStateOf(false) }
    var title by remember { mutableStateOf(note.optString("title")) }
    var text by remember { mutableStateOf(note.optString("text")) }
    fun save() {
        if (deleted || (title.isBlank() && text.isBlank())) return
        if (title.trim() == saved.optString("title").trim() && text == saved.optString("text")) return
        saved = upsert("notes", saved, JSONObject().put("title", title.trim()).put("text", text))
    }
    BackHandler(onBack = onClose)
    LifecycleEventEffect(Lifecycle.Event.ON_STOP) { save() }
    DisposableEffect(Unit) { onDispose { save() } }
    val focus = remember { FocusRequester() }
    LaunchedEffect(Unit) { if (!note.has("id")) focus.requestFocus() }

    if (deleting) ConfirmDelete("Notiz löschen?", "„${title.ifBlank { text }.trim().lineSequence().first().take(60)}“ wird endgültig gelöscht.", { deleting = false }) {
        deleted = true
        Store.remove("notes", saved.getInt("id"))
        onClose()
    }

    val clear = Color.Transparent
    val plain = TextFieldDefaults.colors(
        focusedContainerColor = clear, unfocusedContainerColor = clear, focusedIndicatorColor = clear, unfocusedIndicatorColor = clear,
    )
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(4.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClose) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Speichern und zurück") }
            Spacer(Modifier.weight(1f))
            if (saved.has("id")) IconButton({ deleting = true }) { Icon(Icons.Default.Delete, "Löschen") }
            TextButton(onClose) { Text("Fertig") }
        }
        Card(
            Modifier.fillMaxWidth().weight(1f).padding(start = 12.dp, end = 12.dp, bottom = 12.dp),
            shape = MaterialTheme.shapes.extraLarge, colors = noteCardColors(note), elevation = CardDefaults.cardElevation(4.dp),
        ) {
            TextField(
                title, { title = it }, Modifier.fillMaxWidth().padding(start = 4.dp, end = 4.dp, top = 8.dp), colors = plain,
                textStyle = MaterialTheme.typography.headlineSmall.copy(fontWeight = FontWeight.SemiBold),
                placeholder = { Text("Titel", style = MaterialTheme.typography.headlineSmall) },
            )
            HorizontalDivider(Modifier.padding(horizontal = 20.dp), color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.12f))
            TextField(
                text, { text = it }, Modifier.fillMaxWidth().weight(1f).padding(horizontal = 4.dp).focusRequester(focus), colors = plain,
                textStyle = MaterialTheme.typography.bodyLarge.copy(lineHeight = 26.sp), placeholder = { Text("Schreib etwas …") },
            )
            editedLabel(saved)?.let {
                Text("Bearbeitet: $it", Modifier.padding(start = 20.dp, bottom = 14.dp), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}
