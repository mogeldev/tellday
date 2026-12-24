package app.planer

import android.Manifest
import android.app.NotificationManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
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
import androidx.compose.animation.core.animateDpAsState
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
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.staggeredgrid.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.KeyboardActions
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
import androidx.compose.runtime.saveable.Saver
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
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
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.text.NumberFormat
import java.time.DayOfWeek
import java.time.Instant
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.LocalTime
import java.time.YearMonth
import java.time.ZoneId
import java.time.ZoneOffset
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

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        enableEdgeToEdge() // Hell/Dunkel wechselt ohne neue Activity: Die Symbole der Statusleiste behielten sonst ihre Farbe
    }

    override fun onStart() { super.onStart(); visible = true }
    override fun onStop() {
        super.onStop()
        visible = false
        // Im Hintergrund hörte das Mikrofon nur Stille. Ein Download läuft weiter
        if (Call.state != Call.State.LOADING) Call.hangUp()
    }

    companion object {
        /** Der Nutzer sieht die App gerade. */
        var visible = false
            private set
    }
}

/** Liest eine Liste und abonniert Änderungen (UI oder Agent). */
@Composable
private fun watch(kind: String): List<JSONObject> {
    val v = Store.version.intValue
    return remember(kind, v) { Store.list(kind) }
}

/** Offener Dialog samt Eintrag; so überlebt er, dass Android die App im Hintergrund beendet. */
private val ITEM = Saver<JSONObject?, String>({ it?.toString() }, { JSONObject(it) })

/** Eingabe-Dialog. Ein Tipp daneben darf getippten Text nicht verwerfen. */
@Composable
private fun EditDialog(title: String, valid: Boolean, onDismiss: () -> Unit, onSave: () -> Unit, fields: @Composable ColumnScope.() -> Unit) = AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text(title) },
    text = { Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp), content = fields) },
    confirmButton = { TextButton({ onSave(); onDismiss() }, enabled = valid) { Text("Speichern") } },
    dismissButton = { TextButton(onDismiss) { Text("Abbrechen") } },
    properties = DialogProperties(dismissOnClickOutside = false),
)

/** Eine von mehreren Möglichkeiten; ein Tipp wählt und schließt. */
@Composable
private fun <T> ChoiceDialog(title: String, text: String, options: List<T>, selected: T, name: (T) -> String, onDismiss: () -> Unit, note: ((T) -> String)? = null, onPick: (T) -> Unit) = AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text(title) },
    text = {
        Column(Modifier.verticalScroll(rememberScrollState())) {
            Text(text)
            options.forEach { o ->
                Row(Modifier.fillMaxWidth().selectable(o == selected, role = Role.RadioButton) { onPick(o); onDismiss() }.padding(vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                    RadioButton(o == selected, null)
                    Column(Modifier.padding(start = 12.dp)) {
                        Text(name(o))
                        note?.invoke(o)?.takeIf(String::isNotEmpty)?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
                    }
                }
            }
        }
    },
    confirmButton = { TextButton(onDismiss) { Text("Abbrechen") } },
)

/** Heute die Uhrzeit, sonst das Datum. */
private fun dayLabel(t: LocalDateTime): String {
    val today = LocalDate.now()
    val pattern = if (t.toLocalDate() == today) "HH:mm" else if (t.year == today.year) "d. MMM" else "d. MMM yyyy"
    return t.format(DateTimeFormatter.ofPattern(pattern, Locale.GERMAN))
}

private fun textOrNull(s: String): (@Composable () -> Unit)? = if (s.isBlank()) null else { { Text(s) } }

@Composable
fun App() {
    var tab by rememberSaveable { mutableIntStateOf(0) }
    val drafts = rememberSaveableStateHolder() // halb Getipptes überlebt den Tabwechsel
    val tabs = listOf<Pair<String, ImageVector>>(
        "Heute" to Icons.Default.Home, "Chat" to Icons.Default.Face, "Einkauf" to Icons.Default.ShoppingCart, "Fitness" to Icons.Default.Favorite,
        "Kalender" to Icons.Default.DateRange, "Notizen" to Icons.Default.Edit,
    )
    val snackbar = remember { SnackbarHostState() }
    val tabFont = with(LocalDensity.current) { 11.dp.toSp() } // wächst nicht mit der Schriftgröße: Sechs Namen passen sonst nicht nebeneinander
    val ctx = LocalContext.current
    // Beim Diktieren und Telefonieren bleibt der Bildschirm an: Sonst liefert Android der App nur noch Stille
    val view = LocalView.current
    val calling = Call.state != null
    if (Voice.recording || calling) DisposableEffect(view) {
        view.keepScreenOn = true
        onDispose { view.keepScreenOn = false }
    }
    LaunchedEffect(deleted) {
        val (text, changes) = deleted ?: return@LaunchedEffect
        val tapped = snackbar.showSnackbar(text, "Rückgängig", duration = SnackbarDuration.Long) == SnackbarResult.ActionPerformed
        deleted = null
        if (tapped) undone(ctx, Store.undo(changes))
    }
    // Im Chat über der Eingabezeile: „Rückgängig“ läge sonst genau auf „Senden“
    val snackbarSpace = if (tab == 1) 72.dp else 0.dp
    // displayCutout: Im Querformat verdeckte das Kameraloch sonst den Rand
    // Beim Telefonieren liegt der Anruf darüber: Vorleser (TalkBack) sollen dann nur ihn sehen
    Scaffold(if (calling) Modifier.clearAndSetSemantics {} else Modifier, contentWindowInsets = WindowInsets.systemBars.union(WindowInsets.displayCutout), snackbarHost = { SnackbarHost(snackbar, Modifier.imePadding().padding(bottom = snackbarSpace)) }, bottomBar = {
        NavigationBar {
            tabs.forEachIndexed { i, (label, icon) ->
                NavigationBarItem(i == tab, { tab = i }, { Icon(icon, null) }, label = { Text(label, maxLines = 1, softWrap = false, fontSize = tabFont, letterSpacing = 0.sp) },
                    // ohne Pille: Sechs Tabs sind schmaler als sie, sie wäre abgeschnitten
                    colors = NavigationBarItemDefaults.colors(MaterialTheme.colorScheme.primary, MaterialTheme.colorScheme.primary, Color.Transparent))
            }
        }
    }) { p ->
        Box(Modifier.padding(p).consumeWindowInsets(p).imePadding()) {
            when (tab) {
                0 -> TodayTab { tab = it }
                1 -> drafts.SaveableStateProvider(1) { ChatTab() }
                2 -> drafts.SaveableStateProvider(2) { ShoppingTab() }
                3 -> FitnessTab()
                4 -> CalendarTab()
                else -> NotesTab()
            }
        }
    }
    if (calling) CallScreen()
}

@Composable
private fun Header(title: String, actions: @Composable RowScope.() -> Unit = {}) {
    Row(Modifier.fillMaxWidth().padding(start = 16.dp, end = 4.dp, top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(title, style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
        actions()
    }
}

/** ⚙ oben rechts auf jedem Tab: was für die ganze App gilt. */
@Composable
private fun SettingsMenu(onProvidersClosed: () -> Unit = {}) {
    val ctx = LocalContext.current
    var open by remember { mutableStateOf(false) }
    var providers by remember { mutableStateOf(false) }
    var speech by remember { mutableStateOf(false) }
    var memory by remember { mutableStateOf(false) }
    var persona by remember { mutableStateOf(false) }
    var calls by remember { mutableStateOf(false) }
    var backup by rememberSaveable { mutableStateOf(false) } // die Dateiauswahl ist eine andere App, Android kann diese hier währenddessen beenden
    Box {
        IconButton({ open = true }) { Icon(Icons.Default.Settings, "Einstellungen") }
        DropdownMenu(open, { open = false }) {
            DropdownMenuItem({ Text("KI-Schnittstellen") }, { open = false; providers = true })
            DropdownMenuItem({ Text("Spracheingabe") }, { open = false; speech = true })
            DropdownMenuItem({ Text("Telefonieren") }, { open = false; calls = true })
            DropdownMenuItem({ Text("Gedächtnis") }, { open = false; memory = true })
            DropdownMenuItem({ Text("Persönlichkeit") }, { open = false; persona = true })
            DropdownMenuItem({ Text("Backup") }, { open = false; backup = true })
        }
    }
    if (providers) ProvidersDialog { providers = false; onProvidersClosed() }
    if (speech) SpeechDialog { speech = false }
    if (calls) CallDialog { calls = false }
    if (memory) MemoryDialog { memory = false }
    if (backup) BackupDialog { backup = false }
    if (persona) ChoiceDialog("Persönlichkeit", "So redet die KI in allen Chats. Was sie tut und darf, bleibt gleich.", Persona.entries, Agent.persona, Persona::title, { persona = false }, Persona::note) { Agent.choosePersona(ctx, it) }
}

@Composable
private fun DeleteButton(kind: String, id: Int) =
    IconButton({ delete("Gelöscht") { Store.remove(kind, id) } }) { Icon(Icons.Default.Delete, "Löschen") }

/** Zuletzt in der Oberfläche Gelöschtes oder Geändertes, das die Snackbar gerade zum Zurückholen anbietet. */
private var deleted by mutableStateOf<Pair<String, List<Change>>?>(null)

/** Löscht mit [block] und bietet danach „Rückgängig“ an. */
private fun delete(message: String, block: () -> Unit) {
    val changes = mutableListOf<Change>()
    Store.record(changes, block)
    if (changes.isNotEmpty()) deleted = message to changes
}

private fun undone(ctx: Context, all: Boolean) {
    if (!all) Toast.makeText(ctx, "Inzwischen erneut Geändertes blieb, wie es ist", Toast.LENGTH_LONG).show()
}

@Composable
private fun Confirm(title: String, text: String, onDismiss: () -> Unit, yes: String = "Löschen", onYes: () -> Unit) = AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text(title) },
    text = { Text(text) },
    confirmButton = { TextButton({ onDismiss(); onYes() }) { Text(yes) } },
    dismissButton = { TextButton(onDismiss) { Text("Abbrechen") } },
)

// ---------- Chat ----------

/** Der offene Chat, links zum Aufziehen die Liste aller Chats. */
@Composable
private fun ChatTab() {
    val chat = Agent.current ?: return
    val drawer = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    val perChat = rememberSaveableStateHolder() // halb Getipptes und angehängtes Bild bleiben bei ihrem Chat
    BackHandler(drawer.isOpen) { scope.launch { drawer.close() } }
    ModalNavigationDrawer({
        ModalDrawerSheet {
            ChatList(chat) { it(); scope.launch { drawer.close() } }
        }
    }, drawerState = drawer) { perChat.SaveableStateProvider(chat.id) { ChatView(chat) { scope.launch { drawer.open() } } } }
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
    var loading by remember { mutableStateOf<List<ModelFile>>(emptyList()) } // Rückfrage vor dem Download fürs Telefonieren
    val call = { Call.missing(ctx).let { if (it.isEmpty()) Call.start(ctx, chat) else loading = it } }
    var afterwards by remember { mutableStateOf(dictate) }
    val micPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) afterwards() else Toast.makeText(ctx, "Ohne Mikrofon-Berechtigung keine Spracheingabe", Toast.LENGTH_SHORT).show()
    }
    fun withMic(action: () -> Unit) {
        if (ctx.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) return action()
        afterwards = action
        micPermission.launch(Manifest.permission.RECORD_AUDIO)
    }
    var settings by remember { mutableStateOf(Agent.providers.isEmpty()) }
    var picking by remember { mutableStateOf(false) }
    val provider = Agent.provider(chat.model)
    val pickModel = { if (Agent.providers.isEmpty()) settings = true else picking = true }
    var menu by remember { mutableStateOf(false) }
    var renaming by remember { mutableStateOf(false) }
    var sizing by remember { mutableStateOf(false) }
    var thinking by remember { mutableStateOf(false) }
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
                    val idle = chat in Agent.chats && !chat.busy
                    DropdownMenuItem({ Text("Umbenennen") }, { menu = false; renaming = true }, enabled = idle)
                    DropdownMenuItem({ Text("Chat löschen") }, { menu = false; deleting = true }, enabled = idle)
                    DropdownMenuItem({ Text("Kontextfenster") }, { menu = false; sizing = true }, enabled = !chat.busy)
                    DropdownMenuItem({ Text("Denkaufwand") }, { menu = false; thinking = true }, enabled = !chat.busy)
                }
            }
            // Nach dem Einrichten gleich das Modell wählen lassen
            SettingsMenu { if (provider == null && Agent.providers.isNotEmpty()) picking = true }
        }
        AssistChip(
            pickModel, enabled = !chat.busy, modifier = Modifier.padding(horizontal = 12.dp),
            label = { Text(if (provider == null) "Modell auswählen" else "${chat.model?.id} · ${provider.name}", maxLines = 1, overflow = TextOverflow.Ellipsis) },
            trailingIcon = { Icon(Icons.Default.ArrowDropDown, "Modell wechseln") },
        )
        LazyColumn(Modifier.weight(1f), state = list, contentPadding = PaddingValues(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            itemsIndexed(chat.history) { i, m ->
                Column {
                    Bubble(m, chat::mayFetch)
                    Sources(remember(m, i) { chat.sources(i) })
                }
            }
        }
        if (chat.busy) LinearProgressIndicator(Modifier.fillMaxWidth())
        chat.error?.let { Text(it, color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(horizontal = 12.dp)) }
        if (!chat.busy) Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            if (chat.unanswered) AssistChip({ if (provider == null) pickModel() else chat.retry(ctx) }, { Text("Nochmal versuchen") }, leadingIcon = { Icon(Icons.Default.Refresh, null) })
            val n = chat.changes.map { it.id }.distinct().size
            if (n > 0) AssistChip({ undone(ctx, chat.undoChanges()) }, { Text(if (n == 1) "Eine Änderung rückgängig machen" else "$n Änderungen rückgängig machen") }, leadingIcon = { Icon(Icons.AutoMirrored.Filled.ArrowBack, null) })
        }
        image?.let {
            InputChip(true, { image = null }, { Text("Bild angehängt") }, Modifier.padding(start = 12.dp),
                trailingIcon = { Icon(Icons.Default.Close, "Bild entfernen") })
        }
        Voice.status?.let { Text(it, style = MaterialTheme.typography.labelMedium, modifier = Modifier.padding(horizontal = 12.dp)) }
        Row(Modifier.padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton({ pick.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }) {
                Icon(Icons.Default.AddCircle, "Bild anhängen")
            }
            IconButton({ withMic(dictate) }) {
                Icon(
                    painterResource(android.R.drawable.ic_btn_speak_now),
                    if (Voice.recording) "Aufnahme beenden" else "Spracheingabe",
                    tint = if (Voice.recording) MaterialTheme.colorScheme.error else LocalContentColor.current,
                )
            }
            OutlinedTextField(input, { input = it }, Modifier.weight(1f), placeholder = { Text("Nachricht…") }, maxLines = 5)
            if (chat.busy) IconButton(chat::stop) { Icon(Icons.Default.Close, "Stoppen") }
            // Solange nichts getippt ist, steht hier der Hörer statt eines ausgegrauten „Senden“
            else if (input.isBlank() && image == null) IconButton({ if (Agent.provider(Call.model(chat)) == null) pickModel() else withMic(call) }, enabled = Voice.status == null) { Icon(Icons.Default.Call, "Mit der KI telefonieren") }
            else IconButton({ if (provider == null) pickModel() else { chat.send(ctx, input.trim(), image); input = ""; image = null } }) {
                Icon(Icons.AutoMirrored.Filled.Send, "Senden")
            }
        }
    }
    // Nach dem Einrichten gleich das Modell wählen lassen
    if (settings) ProvidersDialog { settings = false; if (provider == null && Agent.providers.isNotEmpty()) picking = true }
    if (picking) ModelDialog("Modell für diesen Chat", chat.model, { picking = false }) { chat.choose(ctx, it) }
    if (loading.isNotEmpty()) Confirm("Zum Telefonieren laden?", "Einmalig ${loading.sumOf { it.sizeMb }} MB (${loading.joinToString(" und ") { it.title }}), am besten im WLAN. Danach laufen Erkennung und Stimme auf dem Handy, an den KI-Anbieter geht nur der Text.", { loading = emptyList() }, "Laden") { Call.start(ctx, chat) }
    if (sizing) {
        // Höchstens so viel, wie das Modell kann
        val max = chat.modelLimit
        val current = minOf(chat.context, max)
        val sizes = (listOf(8_000, 32_000, 128_000, 200_000, 500_000).filter { it < max } + max + current).distinct().sorted()
        ChoiceDialog("Kontextfenster", "So viel Verlauf dieses Chats sieht die KI. Mehr Kontext kostet bei langen Chats mehr und dauert länger.", sizes, current, ::tokens, { sizing = false }) {
            chat.context = it
            chat.save(chat.updated)
        }
    }
    if (thinking) ChoiceDialog(
        "Denkaufwand", "Wie lange die KI in diesem Chat nachdenkt. Mehr dauert länger und kostet mehr. Nicht jedes Modell kann das: Meldet der Anbieter einen Fehler, wähle Standard oder Aus.",
        Effort.entries, chat.effort, Effort::title, { thinking = false },
    ) { chat.chooseEffort(ctx, it) }
    if (renaming) NameDialog("Chat umbenennen", chat.title, { renaming = false }) { chat.title = it; chat.save(chat.updated) }
    if (deleting) Confirm("Chat löschen?", "„${chat.title.ifBlank { "Ohne Titel" }}“ wird gelöscht. Deine Listen, Termine und Notizen bleiben erhalten.", { deleting = false }) {
        if (!chat.busy) Agent.delete(chat)
    }
}

@Composable
private fun Bubble(m: JSONObject, trusted: (String) -> Boolean) {
    val ctx = LocalContext.current
    val linkColor = MaterialTheme.colorScheme.primary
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
                    "⚙ " + calls.optJSONObject(i)?.optJSONObject("function")?.optString("name").orEmpty(),
                    style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.outline,
                )
            }
            if (!content.isNullOrBlank()) Card { SelectionContainer { Text(remember(content, linkColor) { markdown(content, linkColor = linkColor, trusted = trusted) }, Modifier.padding(10.dp)) } }
        }
        "tool" -> {
            // Die Zeile darüber nennt nur das Werkzeug: Ohne diesen Hinweis sähe eine Absage aus wie erledigt
            if (content != null && (content == "Nicht gefunden" || listOf("Fehler: ", "Keine Treffer").any(content::startsWith))) {
                Text(content, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.error, maxLines = 2, overflow = TextOverflow.Ellipsis)
                return
            }
            // Einzeilig ist nur das Ergebnis von create_file: Der Titel eines Suchtreffers könnte sonst einen falschen Knopf einschleusen
            val file = runCatching { JSONObject(content!!.also { require('\n' !in it) }) }.getOrNull()?.takeIf { it.optString("uri").startsWith("content://") && it.has("saved") && it.has("mime") } ?: return // nur echte gespeicherte Dateien, keine Web-Links
            AssistChip({
                try {
                    ctx.startActivity(viewIntent(Uri.parse(file.getString("uri")), file.getString("mime")))
                } catch (_: Exception) { // auch SecurityException: Die Datei ist inzwischen gelöscht
                    Toast.makeText(ctx, "Datei gelöscht oder keine App zum Öffnen", Toast.LENGTH_SHORT).show()
                }
            }, label = { Text("Öffnen: " + file.getString("saved")) }, leadingIcon = { Icon(Icons.Default.Share, null) })
        }
    }
}

/** Webseiten hinter einer Antwort, Antippen öffnet den Browser. Von Suchtreffern erst nur die ersten drei. */
@Composable
private fun Sources(links: List<WebLink>) {
    if (links.isEmpty()) return
    val browser = LocalUriHandler.current
    val ctx = LocalContext.current
    var all by remember { mutableStateOf(false) }
    val shown = if (all) links else links.take(maxOf(3, links.count { it.read }))
    Column(Modifier.padding(horizontal = 10.dp, vertical = 4.dp)) {
        Text("Aus dem Web", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        shown.forEach { l ->
            Text(
                l.title, Modifier.fillMaxWidth().heightIn(min = 40.dp).clickable(onClickLabel = "Im Browser öffnen", role = Role.Button) {
                    // wirft, wenn keine App Webseiten öffnen kann
                    runCatching { browser.openUri(l.url) }.onFailure { Toast.makeText(ctx, "Kein Browser gefunden", Toast.LENGTH_SHORT).show() }
                }.wrapContentHeight(),
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.primary, textDecoration = TextDecoration.Underline, maxLines = 1, overflow = TextOverflow.Ellipsis,
            )
        }
        if (links.size > shown.size) TextButton({ all = true }) { Text("Alle ${links.size} zeigen") }
    }
}

private fun tokens(n: Int) = "%,d Tokens".format(Locale.GERMAN, n)

/** Modelle aller Schnittstellen zur Auswahl. */
@Composable
private fun ModelDialog(title: String, current: Model?, onDismiss: () -> Unit, onPick: (Model) -> Unit) {
    val results = remember { mutableStateMapOf<String, Result<List<Model>>>() }
    var query by remember { mutableStateOf("") }
    val q = query.trim()
    val pick = { m: Model -> onPick(m); onDismiss() }
    Agent.providers.forEach { p ->
        LaunchedEffect(p) { results[p.id] = withContext(Dispatchers.IO) { runCatching { Agent.models(p) } } }
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(title) },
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
                        items(hits) { ModelRow(it.id, if (it.context > 0) tokens(it.context) else "", it.provider == current?.provider && it.id == current?.id) { pick(it) } }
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
    risky?.let { m -> Confirm("${m.title} trotzdem verwenden?", m.problem(phone, m.path(ctx).exists()).orEmpty(), { risky = null }, "Trotzdem verwenden") { select(m) } }
}

/** Stimme und Modell fürs Telefonieren. */
@Composable
private fun CallDialog(onDismiss: () -> Unit) {
    val ctx = LocalContext.current
    var voice by remember { mutableStateOf(Tts.voice(ctx)) }
    var picking by remember { mutableStateOf(false) }
    var thinking by remember { mutableStateOf(false) }
    val own = Agent.callModel?.takeIf { Agent.provider(it) != null }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Telefonieren") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text("Der Hörer im Chat startet ein Gespräch. Wie die KI redet, stellst du unter Persönlichkeit ein.")
                Text("Stimme", Modifier.padding(top = 16.dp), style = MaterialTheme.typography.titleSmall)
                CallVoice.entries.forEach { v ->
                    Row(Modifier.fillMaxWidth().selectable(v == voice, role = Role.RadioButton) { Tts.choose(ctx, v); voice = v }.padding(vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                        RadioButton(v == voice, null)
                        Column(Modifier.padding(start = 12.dp)) {
                            Text(v.title)
                            Text(v.note, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                }
                Text("KI-Modell", Modifier.padding(top = 16.dp), style = MaterialTheme.typography.titleSmall)
                ModelRow("Wie im Chat", "", own == null) { Agent.chooseCallModel(ctx, null) }
                ModelRow(own?.id ?: "Eigenes Modell wählen", if (own == null) "Ein schnelles Modell ohne langes Nachdenken verkürzt die Pausen" else "${Agent.provider(own)?.name} · Antippen zum Ändern", own != null) { picking = true }
                Text("Denkaufwand", Modifier.padding(top = 16.dp), style = MaterialTheme.typography.titleSmall)
                ModelRow(effortTitle(Agent.callEffort), "Weniger Nachdenken heißt kürzere Pausen · Antippen zum Ändern", false) { thinking = true }
                if (Voice.model(ctx) != SpeechModel.PARAKEET) Text("Am schnellsten und genauesten versteht dich meist Parakeet v3 (⚙ → Spracheingabe).", Modifier.padding(top = 8.dp), style = MaterialTheme.typography.bodySmall)
            }
        },
        confirmButton = { TextButton(onDismiss) { Text("Fertig") } },
    )
    if (picking) ModelDialog("Modell fürs Telefonieren", own, { picking = false }) { Agent.chooseCallModel(ctx, it) }
    if (thinking) ChoiceDialog(
        "Denkaufwand am Telefon", "Wie lange die KI vor einer Antwort nachdenkt. Nicht jedes Modell kann das: Meldet der Anbieter einen Fehler, wähle Automatisch oder Standard.",
        listOf(null) + Effort.entries, Agent.callEffort, ::effortTitle, { thinking = false },
        { if (it == null) "Wie im Chat, bei eigenem Modell Standard" else if (it == Effort.OFF) "Am schnellsten, für schwere Aufgaben weniger gründlich" else "" },
    ) { Agent.chooseCallEffort(ctx, it) }
}

private fun effortTitle(e: Effort?) = e?.title ?: "Automatisch"

/** Das laufende Telefonat, bildschirmfüllend über der App. */
@Composable
private fun CallScreen() {
    val state = Call.state ?: return
    BackHandler { Call.hangUp() }
    var now by remember { mutableLongStateOf(System.currentTimeMillis()) }
    LaunchedEffect(Unit) { while (true) { now = System.currentTimeMillis(); delay(500) } }
    val size by animateDpAsState(if (state == Call.State.LISTENING) 120.dp + 60.dp * Call.level else 120.dp, label = "Pegel")
    val color = when {
        state == Call.State.LISTENING && Call.muted -> MaterialTheme.colorScheme.outline
        state == Call.State.SPEAKING -> MaterialTheme.colorScheme.tertiary
        else -> MaterialTheme.colorScheme.primary
    }
    val hint = when (state) {
        Call.State.LISTENING -> if (Call.muted) null else "Antippen, wenn du fertig bist"
        Call.State.THINKING -> "Antippen zum Abbrechen"
        Call.State.SPEAKING -> "Antippen zum Unterbrechen"
        Call.State.LOADING -> null
    }
    val circle = @Composable { m: Modifier ->
        Column(m.clickable(remember { MutableInteractionSource() }, null, enabled = hint != null, onClickLabel = hint) { Call.tap() }, Arrangement.Center, Alignment.CenterHorizontally) {
            val seconds = if (Call.since == 0L) 0 else ((now - Call.since) / 1000).coerceAtLeast(0)
            Text("%d:%02d".format(seconds / 60, seconds % 60), color = MaterialTheme.colorScheme.onSurfaceVariant)
            Box(Modifier.size(180.dp), contentAlignment = Alignment.Center) {
                Box(Modifier.size(size).background(color, CircleShape))
                if (state == Call.State.THINKING || state == Call.State.LOADING) CircularProgressIndicator(Modifier.size(140.dp))
            }
            Text(
                when (state) {
                    Call.State.LOADING -> Voice.status
                    Call.State.LISTENING -> if (Call.muted) "Stumm" else null
                    Call.State.THINKING -> Call.doing
                    Call.State.SPEAKING -> null
                } ?: state.title,
                style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center, maxLines = 3, overflow = TextOverflow.Ellipsis,
            )
            Text(hint.orEmpty(), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
    val scroll = rememberScrollState()
    LaunchedEffect(Call.said) { scroll.animateScrollTo(scroll.maxValue) }
    val words = @Composable { m: Modifier ->
        Column(m.verticalScroll(scroll), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (Call.heard.isNotEmpty()) Text("Du: ${Call.heard}", color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (Call.said.isNotBlank()) Text(remember(Call.said) { markdown("KI: ${Call.said.trim()}") })
        }
    }
    val buttons = @Composable {
        Row(Modifier.padding(top = 24.dp), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            if (state != Call.State.LOADING) OutlinedButton({ Call.muted = !Call.muted }) { Text(if (Call.muted) "Ton an" else "Stumm") }
            Button({ Call.hangUp() }, colors = ButtonDefaults.buttonColors(MaterialTheme.colorScheme.error, MaterialTheme.colorScheme.onError)) { Text(if (state == Call.State.LOADING) "Abbrechen" else "Auflegen") }
        }
    }
    Surface(Modifier.fillMaxSize()) {
        val inner = Modifier.windowInsetsPadding(WindowInsets.systemBars.union(WindowInsets.displayCutout)).padding(24.dp)
        if (LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE) Row(inner, Arrangement.spacedBy(24.dp)) {
            circle(Modifier.weight(1f).fillMaxHeight())
            Column(Modifier.weight(1f)) {
                words(Modifier.weight(1f).fillMaxWidth())
                buttons()
            }
        } else Column(inner, horizontalAlignment = Alignment.CenterHorizontally) {
            circle(Modifier.weight(1f).fillMaxWidth())
            words(Modifier.fillMaxWidth().heightIn(max = 200.dp))
            buttons()
        }
    }
}

/** Was die KI in jedem Chat über den Nutzer weiß; schreibt sie auch selbst (Liste "memory"). */
@Composable
private fun MemoryDialog(onDismiss: () -> Unit) {
    val entries = watch("memory")
    var editing by remember { mutableStateOf<JSONObject?>(null) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Gedächtnis") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text("Das weiß die KI in jedem Chat über dich, z. B. „Ich esse vegetarisch“. Es geht mit jeder Nachricht an den KI-Anbieter.")
                entries.forEach { e ->
                    ListItem(
                        headlineContent = { Text(e.getString("text")) },
                        trailingContent = { IconButton({ delete("Aus dem Gedächtnis gelöscht") { Store.remove("memory", e.getInt("id")) } }) { Icon(Icons.Default.Delete, "Vergessen") } },
                        modifier = Modifier.clickable(onClickLabel = "Bearbeiten") { editing = e },
                        colors = ListItemDefaults.colors(containerColor = Color.Transparent),
                    )
                }
                TextButton({ editing = JSONObject() }) { Icon(Icons.Default.Add, null); Text("Hinzufügen", Modifier.padding(start = 8.dp)) }
            }
        },
        confirmButton = { TextButton(onDismiss) { Text("Fertig") } },
    )
    editing?.let { e ->
        NameDialog("Das soll die KI wissen", e.optString("text"), { editing = null }, "Text", MAX_MEMORY) { upsert("memory", e, JSONObject().put("text", it)) }
    }
}

/** Alles in eine Datei speichern und daraus zurückholen. */
@Composable
private fun BackupDialog(onDismiss: () -> Unit) {
    val ctx = LocalContext.current.applicationContext
    var working by remember { mutableStateOf(false) }
    var found by remember { mutableStateOf<Backup.Content?>(null) }
    fun say(text: String) = Toast.makeText(ctx, text, Toast.LENGTH_LONG).show()
    // In Agent.scope: Speichern läuft auch zu Ende, wenn der Nutzer den Dialog schließt
    fun work(block: suspend () -> Unit) {
        working = true
        Agent.scope.launch {
            try { block() } catch (e: Exception) { say("Backup: ${e.message}") } finally { working = false }
        }
    }
    val save = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri ->
        if (uri != null) work {
            withContext(Dispatchers.IO) { Backup.save(ctx, uri) }
            say("Backup gespeichert")
            onDismiss()
        }
    }
    val load = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) work { found = withContext(Dispatchers.IO) { Backup.read(ctx, ctx.contentResolver.openInputStream(uri) ?: error("Datei lässt sich nicht öffnen")) } }
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Backup") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Speichert alle Einträge, Chats und Einstellungen in einer Datei, z. B. für ein neues Handy. API-Keys sind nicht dabei.")
                Text("Die Datei ist nicht verschlüsselt: Wer sie hat, kann deine Notizen und Chats lesen.")
                // Dateitypen vergibt jede Cloud anders, deshalb alle erlauben
                Button({ save.launch("Tellday-${LocalDate.now()}.zip") }, Modifier.fillMaxWidth(), enabled = !working) { Text("Backup speichern") }
                OutlinedButton({ load.launch(arrayOf("*/*")) }, Modifier.fillMaxWidth(), enabled = !working) { Text("Backup einlesen") }
                if (working) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        },
        confirmButton = { TextButton(onDismiss) { Text("Fertig") } },
    )
    found?.let { b ->
        val entries = b.items.length().let { if (it == 1) "einem Eintrag" else "$it Einträgen" }
        val chats = b.chats.size.let { if (it == 1) "einem Chat" else "$it Chats" }
        Confirm("Backup einlesen?", "Backup vom ${b.created.format(DAY)}, ${b.created.format(CLOCK)}, mit $entries und $chats. Es ersetzt alle Listen, Termine, Aufgaben, Pläne, Notizen und das Gedächtnis in der App. Chats kommen dazu.", { found = null }, "Ersetzen") {
            try {
                var skipped = 0
                delete("Backup eingelesen") { skipped = Backup.restore(ctx, b) }
                if (skipped > 0) say("$skipped Einträge waren unbrauchbar und fehlen")
                onDismiss()
            } catch (e: Exception) { say("Backup: ${e.message}") }
        }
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
    EditDialog(if (known) "Schnittstelle bearbeiten" else "Neue KI-Schnittstelle", urlOk, onDismiss, {
        val saved = Provider(p.id, name.trim().ifEmpty { Agent.hostName(url) }, url, key)
        Agent.saveProviders(ctx, if (known) Agent.providers.map { if (it.id == p.id) saved else it } else Agent.providers + saved)
    }) {
        if (!known) Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            PRESETS.forEach { (title, address) -> FilterChip(url == address, { name = title; url = address }, { Text(title) }) }
        }
        OutlinedTextField(name, { name = it }, label = { Text("Name (optional)") }, singleLine = true)
        OutlinedTextField(url, { url = it.trim() }, label = { Text("Base-URL (OpenAI-kompatibel)") }, isError = !urlOk, singleLine = true)
        // Als Passwort: Die Tastatur soll den Key nicht lernen. Ein eingefügter Zeilenumbruch darin ließe jede Anfrage scheitern
        OutlinedTextField(
            key, { key = it.filterNot(Char::isWhitespace) }, label = { Text("API-Key") },
            visualTransformation = PasswordVisualTransformation(), keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password), singleLine = true,
        )
        if (known) TextButton({ deleting = true }) { Text("Schnittstelle löschen", color = MaterialTheme.colorScheme.error) }
    }
    if (deleting) Confirm("Schnittstelle löschen?", "„${p.name}“ wird samt API-Key gelöscht. Chats bleiben erhalten, brauchen dann aber ein anderes Modell.", { deleting = false }) {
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
    var deleting by remember { mutableStateOf<Int?>(null) } // id: Löscht die KI die Liste inzwischen selbst, darf die Rückfrage nicht die nächste meinen
    var menu by remember { mutableStateOf(false) }
    val all = watch(groups)
    val group = all.find { it.getInt("id") == selected } ?: all.firstOrNull()
    val id = group?.getInt("id")
    val entries = watch(kind).filter { it.optInt(key) == id }
    val ctx = LocalContext.current
    fun select(id: Int) { selected = id; prefs.edit().putInt(key, id).apply(); TodayWidget.update(ctx) }

    Column {
        Header(title) {
            IconButton({ naming = JSONObject() }) { Icon(Icons.Default.Add, newTitle) }
            if (group != null) Box {
                IconButton({ menu = true }) { Icon(Icons.Default.MoreVert, "$noun bearbeiten") }
                DropdownMenu(menu, { menu = false }) {
                    DropdownMenuItem({ Text("Umbenennen") }, { menu = false; naming = group })
                    DropdownMenuItem({ Text("$noun löschen") }, { menu = false; deleting = id })
                }
            }
            SettingsMenu()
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
    if (group != null && deleting == id) Confirm("$noun löschen?", "„${group.getString("name")}“ wird mit ${count(entries.size)} gelöscht.", { deleting = null }) {
        delete("$noun gelöscht") { Store.remove(groups, group.getInt("id")) }
    }
}

@Composable
private fun NameDialog(title: String, initial: String, onDismiss: () -> Unit, label: String = "Name", max: Int = 200, onSave: (String) -> Unit) {
    var name by remember { mutableStateOf(initial) }
    EditDialog(title, name.isNotBlank(), onDismiss, { onSave(name.trim()) }) {
        OutlinedTextField(name, { name = it.take(max) }, label = { Text(label) }, singleLine = max <= 200)
    }
}

// ---------- Einkauf ----------

@Composable
private fun ShoppingTab() {
    var name by rememberSaveable { mutableStateOf("") }
    var qty by rememberSaveable { mutableStateOf("") }
    var editing by remember { mutableStateOf<JSONObject?>(null) }
    // Ohne Liste gleich lostippen: der Store legt beim ersten Artikel eine an
    GroupTab("Einkaufslisten", "Liste", "lists", "shopping", "list", "Neue Einkaufsliste", null, { if (it == 1) "einem Artikel" else "$it Artikeln" }) { list, items ->
        fun add() {
            if (name.isBlank()) return
            Store.add("shopping", JSONObject().put("list", list).put("name", name.trim()).put("qty", qty.trim().ifEmpty { null }).put("done", false))
            name = ""
            qty = ""
        }
        val focus = remember { FocusRequester() }
        val enter = KeyboardActions { add(); focus.requestFocus() } // gleich den nächsten Artikel tippen
        val done = items.filter { it.optBoolean("done") }
        Row(Modifier.padding(horizontal = 12.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(name, { name = it }, Modifier.weight(5f).focusRequester(focus), placeholder = { Text("Artikel") }, singleLine = true, keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done), keyboardActions = enter)
            OutlinedTextField(qty, { qty = it }, Modifier.weight(3f).padding(start = 8.dp), placeholder = { Text("Menge", maxLines = 1, softWrap = false) }, singleLine = true, keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done), keyboardActions = enter)
            IconButton({ add(); focus.requestFocus() }, enabled = name.isNotBlank()) { Icon(Icons.Default.Add, "Hinzufügen") }
        }
        if (done.isNotEmpty()) TextButton({ delete(if (done.size == 1) "Ein Artikel gelöscht" else "${done.size} Artikel gelöscht") { Store.removeAll("shopping", done.map { it.getInt("id") }) } }, Modifier.padding(horizontal = 4.dp)) { Text("Erledigte löschen (${done.size})") }
        LazyColumn {
            items(items, key = { it.getInt("id") }) { item ->
                val checked = item.optBoolean("done")
                ListItem(
                    headlineContent = { Text(item.getString("name"), textDecoration = if (checked) TextDecoration.LineThrough else null) },
                    supportingContent = textOrNull(item.optString("qty")),
                    leadingContent = { Checkbox(checked, { Store.update("shopping", item.getInt("id"), JSONObject().put("done", it)) }, Modifier.semantics { contentDescription = item.getString("name") }) },
                    trailingContent = { DeleteButton("shopping", item.getInt("id")) },
                    modifier = Modifier.clickable(onClickLabel = "Bearbeiten") { editing = item },
                )
            }
        }
    }
    editing?.let { ItemDialog(it) { editing = null } }
}

@Composable
private fun ItemDialog(item: JSONObject, onDismiss: () -> Unit) {
    var name by remember { mutableStateOf(item.getString("name")) }
    var qty by remember { mutableStateOf(item.optString("qty")) }
    EditDialog("Artikel bearbeiten", name.isNotBlank(), onDismiss, {
        // Nur ändern, nicht neu anlegen: Seine Liste kann inzwischen gelöscht sein
        Store.update("shopping", item.getInt("id"), JSONObject().put("name", name.trim()).put("qty", qty.trim().ifEmpty { JSONObject.NULL }))
    }) {
        OutlinedTextField(name, { name = it }, label = { Text("Artikel") }, singleLine = true)
        OutlinedTextField(qty, { qty = it }, label = { Text("Menge, z. B. 2 kg") }, singleLine = true)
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
        LazyColumn(contentPadding = PaddingValues(bottom = 16.dp)) {
            items(Store.DAYS, key = { it }) { day ->
                DaySection(day, exercises.filter { it.getString("day") == day }, { editing = JSONObject().put("plan", plan).put("day", day) }) { editing = it }
            }
        }
        // Löscht der Agent den Plan währenddessen, gehört die Übung nirgends mehr hin: Dialog schließen
        editing?.takeIf { it.optInt("plan") == plan }?.let { FitnessDialog(it) { editing = null } }
    }
}

@Composable
private fun DaySection(day: String, exercises: List<JSONObject>, onAdd: () -> Unit, onEdit: (JSONObject) -> Unit) {
    val name = DayOfWeek.of(Store.DAYS.indexOf(day) + 1).getDisplayName(TextStyle.FULL, Locale.GERMAN)
    Column {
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
            val detail = (amount + (e.optDouble("weight").takeIf { !it.isNaN() }?.let { " @ ${kgText(it)} kg" } ?: "")).trim()
            ListItem(
                headlineContent = { Text(e.getString("exercise")) },
                supportingContent = textOrNull(detail),
                trailingContent = { DeleteButton("fitness", e.getInt("id")) },
                modifier = Modifier.clickable(onClickLabel = "Bearbeiten") { onEdit(e) },
            )
        }
    }
}

/** Ganzzahl-Feld als Text, leer wenn nicht gesetzt. */
private fun intText(e: JSONObject, key: String) = (e.opt(key) as? Number)?.toInt()?.toString() ?: e.optString(key)

/** Gewicht auf Deutsch: 60, 62,5. Ohne Tausenderpunkt, den das Eingabefeld nicht lesen könnte. */
private fun kgText(kg: Double): String = NumberFormat.getInstance(Locale.GERMAN).apply { isGroupingUsed = false }.format(kg)

/** Neues Element anlegen oder bestehendes (hat id) ändern; JSONObject.NULL entfernt ein Feld. */
private fun upsert(kind: String, item: JSONObject, fields: JSONObject): JSONObject {
    val id = item.optInt("id")
    // Nur schreiben, was der Nutzer geändert hat: Der Agent kann den Eintrag bearbeitet haben, während der Dialog offen war
    val changed = JSONObject(fields.toString()).apply { fields.keys().forEach { if (fields.get(it).toString() == (item.opt(it) ?: JSONObject.NULL).toString()) remove(it) } }
    val updated = if (id == 0) null else try { Store.update(kind, id, changed) } catch (_: IllegalArgumentException) {
        Store.update(kind, id, fields) // passt nicht zu dem, was der Agent geändert hat (z. B. Serie endet vor dem Start): dann gilt der Dialog ganz
    }
    // Hat der Agent den Eintrag inzwischen gelöscht, neu anlegen statt die Eingabe zu verwerfen
    return updated ?: Store.add(kind, fields)
}

@Composable
private fun FitnessDialog(item: JSONObject, onDismiss: () -> Unit) {
    var exercise by remember { mutableStateOf(item.optString("exercise").ifBlank { Store.EXERCISES[0] }) }
    var menu by remember { mutableStateOf(false) }
    var day by remember { mutableStateOf(item.optString("day").ifBlank { Store.DAYS[0] }) }
    var sets by remember { mutableStateOf(if (item.has("id")) intText(item, "sets") else "3") }
    var reps by remember { mutableStateOf(if (item.has("id")) intText(item, "reps") else "10") }
    var weight by remember { mutableStateOf(item.optDouble("weight").takeIf { !it.isNaN() }?.let(::kgText).orEmpty()) }
    val kg = weight.replace(',', '.').toDoubleOrNull()?.takeIf { it.isFinite() }
    val setsOk = sets.isBlank() || sets.toIntOrNull() != null
    val repsOk = reps.isBlank() || reps.toIntOrNull() != null
    val weightOk = weight.isBlank() || kg != null
    EditDialog(if (item.has("id")) "Übung bearbeiten" else "Übung hinzufügen", setsOk && repsOk && weightOk, onDismiss, {
        upsert("fitness", item, JSONObject().put("plan", item.getInt("plan")).put("exercise", exercise).put("day", day)
            .put("sets", sets.toIntOrNull() ?: JSONObject.NULL).put("reps", reps.toIntOrNull() ?: JSONObject.NULL)
            .put("weight", kg ?: JSONObject.NULL))
    }) {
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
}

// ---------- Heute ----------

/** Der Tag auf einen Blick, dazu alle Aufgaben. [open] wechselt den Tab. */
@Composable
private fun TodayTab(open: (Int) -> Unit) {
    val ctx = LocalContext.current
    var today by remember { mutableStateOf(LocalDate.now()) }
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) { today = LocalDate.now() }
    LaunchedEffect(Unit) { while (true) { delay(60_000 - System.currentTimeMillis() % 60_000); today = LocalDate.now() } } // offen über Mitternacht
    var event by rememberSaveable(stateSaver = ITEM) { mutableStateOf<JSONObject?>(null) }
    var task by rememberSaveable(stateSaver = ITEM) { mutableStateOf<JSONObject?>(null) }
    var showDone by rememberSaveable { mutableStateOf(false) }
    val events = agenda(watch("calendar"), today, today)
    val (done, todo) = watch("tasks").partition { it.optBoolean("done") }
    val groups = todo.sortedBy { it.optString("due").ifEmpty { "~" } }.groupBy {
        val due = it.optString("due")
        when {
            due.isEmpty() -> "Ohne Datum"
            due < today.toString() -> "Überfällig"
            due == today.toString() -> "Heute fällig"
            else -> "Demnächst"
        }
    }
    val lists = watch("lists")
    val shopping = watch("shopping").filter { !it.optBoolean("done") }.groupingBy { it.optInt("list") }.eachCount()
    val exercises = watch("fitness").let { all ->
        val plan = selectedGroup(ctx, "plans", "plan")?.getInt("id")
        all.filter { it.optInt("plan") == plan && it.getString("day") == Store.DAYS[today.dayOfWeek.value - 1] }
    }

    Column {
        Header(today.format(DateTimeFormatter.ofPattern("EEEE, d. MMMM", Locale.GERMAN))) {
            IconButton({ task = JSONObject() }) { Icon(Icons.Default.Add, "Aufgabe hinzufügen") }
            SettingsMenu()
        }
        MutedHint()
        LazyColumn(contentPadding = PaddingValues(bottom = 16.dp)) {
            item { Section("Termine") }
            if (events.isEmpty()) item { Hint("Heute keine Termine.") }
            items(events, key = { "e${it.second.getInt("id")}" }) { (at, e) -> EventRow(at, e) { event = e } }
            item { Section("Aufgaben") }
            if (todo.isEmpty()) item { Hint("Keine offenen Aufgaben. Tippe oben auf +.") }
            groups.forEach { (name, tasks) ->
                item { Text(name, Modifier.padding(start = 16.dp, top = 6.dp), style = MaterialTheme.typography.labelLarge, color = if (name == "Überfällig") MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant) }
                items(tasks, key = { "t${it.getInt("id")}" }) { TaskRow(it) { task = it } }
            }
            if (done.isNotEmpty()) {
                item {
                    Row(Modifier.padding(horizontal = 4.dp)) {
                        TextButton({ showDone = !showDone }) { Text(if (showDone) "Erledigte ausblenden" else "Erledigte zeigen (${done.size})") }
                        if (showDone) TextButton({ delete("Erledigte gelöscht") { Store.removeAll("tasks", done.map { it.getInt("id") }) } }) { Text("Erledigte löschen") }
                    }
                }
                if (showDone) items(done, key = { "t${it.getInt("id")}" }) { TaskRow(it) { task = it } }
            }
            if (exercises.isNotEmpty()) {
                item { Section("Training") }
                item { LinkRow(if (exercises.size == 1) "Eine Übung" else "${exercises.size} Übungen", exercises.joinToString { it.getString("exercise") }) { open(3) } }
            }
            if (shopping.isNotEmpty()) {
                item { Section("Einkauf") }
                items(lists.filter { it.getInt("id") in shopping }, key = { "l${it.getInt("id")}" }) { l ->
                    LinkRow(l.getString("name"), "${shopping[l.getInt("id")]} offen") {
                        Agent.prefs(ctx).edit().putInt("list", l.getInt("id")).apply()
                        open(2)
                    }
                }
            }
        }
    }
    event?.let { EventDialog(it) { event = null } }
    task?.let { TaskDialog(it) { task = null } }
}

@Composable
private fun Section(title: String) =
    Text(title, Modifier.padding(start = 16.dp, top = 16.dp, bottom = 2.dp), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)

@Composable
private fun Hint(text: String) = Text(text, Modifier.padding(horizontal = 16.dp, vertical = 4.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)

@Composable
private fun LinkRow(title: String, detail: String, onClick: () -> Unit) = ListItem(
    headlineContent = { Text(title) },
    supportingContent = { Text(detail, maxLines = 2, overflow = TextOverflow.Ellipsis) },
    trailingContent = { Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, null) },
    modifier = Modifier.clickable(onClickLabel = "Öffnen", onClick = onClick),
)

@Composable
private fun TaskRow(t: JSONObject, onEdit: () -> Unit) {
    val id = t.getInt("id")
    val done = t.optBoolean("done")
    val times = listOfNotNull(
        if (t.has("due")) LocalDate.parse(t.getString("due")).format(DAY) + (Repeat.of(t)?.let { "  ↻ ${it.title}" } ?: "") else null,
        if (t.has("remind_at")) "🔔 " + LocalDateTime.parse(t.getString("remind_at")).let { "${it.format(DAY)}, ${it.format(CLOCK)}" } else null,
    )
    ListItem(
        headlineContent = { Text(t.getString("title"), textDecoration = if (done) TextDecoration.LineThrough else null) },
        supportingContent = textOrNull((times + t.optString("note")).filter { it.isNotBlank() }.joinToString("\n")),
        leadingContent = { Checkbox(done, { check(id, it) }, Modifier.semantics { contentDescription = t.getString("title") }) },
        trailingContent = { DeleteButton("tasks", id) },
        modifier = Modifier.clickable(onClickLabel = "Bearbeiten", onClick = onEdit),
    )
}

/** Eine wiederkehrende Aufgabe springt beim Abhaken nur weiter. Damit ein Fehltipp nicht unbemerkt bleibt, sagt die App das. */
private fun check(id: Int, done: Boolean) {
    val changes = mutableListOf<Change>()
    val t = Store.record(changes) { Store.update("tasks", id, JSONObject().put("done", done)) } ?: return
    if (done && !t.optBoolean("done")) deleted = "Erledigt, wieder am ${LocalDate.parse(t.getString("due")).format(DAY)}" to changes
}

/** Warnt, wenn eine Erinnerung um [at] nicht mehr kommt. */
@Composable
private fun PastHint(at: LocalDateTime?) {
    if (at?.isBefore(LocalDateTime.now()) == true) Text("Dieser Zeitpunkt ist schon vorbei, es kommt keine Erinnerung.", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
}

@Composable
private fun TaskDialog(item: JSONObject, onDismiss: () -> Unit) {
    var title by rememberSaveable { mutableStateOf(item.optString("title")) }
    var due by rememberSaveable { mutableStateOf(if (item.has("due")) LocalDate.parse(item.getString("due")) else null) }
    var remind by rememberSaveable { mutableStateOf(if (item.has("remind_at")) LocalDateTime.parse(item.getString("remind_at")) else null) }
    var repeat by rememberSaveable { mutableStateOf(Repeat.of(item)) }
    var note by rememberSaveable { mutableStateOf(item.optString("note")) }
    EditDialog(if (item.has("id")) "Aufgabe bearbeiten" else "Neue Aufgabe", title.isNotBlank(), onDismiss, {
        upsert("tasks", item, JSONObject().put("title", title.trim()).put("due", due?.toString() ?: JSONObject.NULL)
            .put("remind_at", remind?.toString() ?: JSONObject.NULL).put("repeat", repeat?.key ?: JSONObject.NULL).put("note", note.trim().ifBlank { JSONObject.NULL }))
    }) {
        OutlinedTextField(title, { title = it }, Modifier.fillMaxWidth(), label = { Text("Aufgabe") }, singleLine = true)
        DateField("Fällig am", due, Modifier.fillMaxWidth(), { due = null; repeat = null }) { due = it }
        RepeatField(repeat) { repeat = it; if (it != null && due == null) due = remind?.toLocalDate() ?: LocalDate.now() } // ohne Tag keine Wiederholung
        if (repeat != null) Text("Nach dem Abhaken kommt die Aufgabe zum nächsten Termin wieder.", style = MaterialTheme.typography.bodySmall)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            DateField("Erinnerung", remind?.toLocalDate(), Modifier.weight(3f), { remind = null }, due) { remind = it.atTime(remind?.toLocalTime() ?: LocalTime.of(9, 0)) }
            remind?.let { r -> TimeField("Uhrzeit", r.toLocalTime(), Modifier.weight(2f)) { remind = r.toLocalDate().atTime(it) } }
        }
        if (!item.optBoolean("done")) PastHint(remind)
        OutlinedTextField(note, { note = it }, Modifier.fillMaxWidth(), label = { Text("Notiz") })
    }
}

// ---------- Kalender ----------

@Composable
private fun CalendarTab() {
    var month by rememberSaveable { mutableStateOf(YearMonth.now()) }
    var day by rememberSaveable { mutableStateOf(LocalDate.now()) }
    var seen by rememberSaveable { mutableStateOf(LocalDate.now()) }
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) { // am nächsten Tag wieder mit heute anfangen, sonst landen neue Termine auf gestern
        val now = LocalDate.now()
        if (now != seen) { seen = now; day = now; month = YearMonth.from(now) }
    }
    var editing by rememberSaveable(stateSaver = ITEM) { mutableStateOf<JSONObject?>(null) }
    val events = watch("calendar")
    val inMonth = remember(events, month) { agenda(events, month.atDay(1), month.atEndOfMonth()) }
    val busyDays = inMonth.map { it.first.toLocalDate() }.toSet()
    val offset = month.atDay(1).dayOfWeek.value - 1 // Montag = 0

    // Alles scrollt zusammen: Im Querformat füllt das Raster die ganze Höhe
    Column(Modifier.verticalScroll(rememberScrollState())) {
        Header("Kalender") {
            IconButton({ editing = JSONObject().put("start", "${day}T09:00").put("remind_min", 15) }) { Icon(Icons.Default.Add, "Termin hinzufügen") }
            SettingsMenu()
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            IconButton({ month = month.minusMonths(1) }) { Icon(Icons.AutoMirrored.Filled.KeyboardArrowLeft, "Voriger Monat") }
            Text(month.format(DateTimeFormatter.ofPattern("LLLL yyyy", Locale.GERMAN)), Modifier.weight(1f), textAlign = TextAlign.Center, style = MaterialTheme.typography.titleMedium)
            TextButton({ day = LocalDate.now(); month = YearMonth.now() }) { Text("Heute") }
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
                        Box(
                            Modifier.size(40.dp).clip(CircleShape)
                                .background(if (sel) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surface)
                                .selectable(sel, role = Role.Button) { day = date }
                                .semantics { if (date in busyDays) stateDescription = "mit Terminen" },
                            contentAlignment = Alignment.Center,
                        ) {
                            Text("$n", color = if (sel) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurface)
                            if (date in busyDays) Box(Modifier.align(Alignment.BottomCenter).padding(bottom = 3.dp).size(5.dp).clip(CircleShape).background(if (sel) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.primary))
                        }
                    }
                }
            }
        }
        HorizontalDivider(Modifier.padding(top = 4.dp))
        Section(day.format(DateTimeFormatter.ofPattern("EEEE, d. MMMM", Locale.GERMAN)))
        MutedHint()
        val dayEvents = agenda(events, day, day)
        if (dayEvents.isEmpty()) Hint("Keine Termine.")
        dayEvents.forEach { (at, e) -> key(e.getInt("id")) { EventRow(at, e) { editing = e } } }
    }
    editing?.let { EventDialog(it) { editing = null } }
}

@Composable
private fun MutedHint() {
    val ctx = LocalContext.current
    var muted by remember { mutableStateOf(false) }
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) {
        // Auch einzeln abschaltbar: die Kategorie, über die alle Erinnerungen laufen
        muted = ctx.getSystemService(NotificationManager::class.java).run { !areNotificationsEnabled() || getNotificationChannel(Notify.CHANNEL)?.importance == NotificationManager.IMPORTANCE_NONE }
    }
    if (muted) TextButton({ ctx.startActivity(Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(Settings.EXTRA_APP_PACKAGE, ctx.packageName)) }) {
        Text("Benachrichtigungen sind aus, Erinnerungen kommen nicht an. Hier erlauben.", color = MaterialTheme.colorScheme.error)
    }
}

/** Ein Termin, bei Serien der einzelne um [at]. */
@Composable
private fun EventRow(at: LocalDateTime, e: JSONObject, onEdit: () -> Unit) {
    var deleting by remember { mutableStateOf(false) }
    val repeat = Repeat.of(e)
    val id = e.getInt("id")
    ListItem(
        headlineContent = { Text(e.getString("title")) },
        overlineContent = {
            Text(at.format(CLOCK) + (if (repeat != null) "  ↻ ${repeat.title}" else "") + if (e.has("remind_min")) "  🔔 ${e.getInt("remind_min")} min vorher" else "")
        },
        supportingContent = textOrNull(e.optString("note")),
        trailingContent = { if (repeat == null) DeleteButton("calendar", id) else IconButton({ deleting = true }) { Icon(Icons.Default.Delete, "Löschen") } },
        modifier = Modifier.clickable(onClickLabel = "Bearbeiten", onClick = onEdit),
    )
    if (deleting) AlertDialog(
        onDismissRequest = { deleting = false },
        title = { Text("Termin löschen?") },
        text = { Text("„${e.getString("title")}“ wiederholt sich. Nur den Termin am ${at.format(DAY)} löschen oder alle?") },
        confirmButton = { TextButton({ deleting = false; delete("Ein Termin gelöscht") { skipOccurrence(e, at.toLocalDate()) } }) { Text("Nur diesen") } },
        dismissButton = { TextButton({ deleting = false; delete("Alle Wiederholungen gelöscht") { Store.remove("calendar", id) } }) { Text("Alle") } },
    )
}

private val CLOCK = DateTimeFormatter.ofPattern("HH:mm")
private val DAY = DateTimeFormatter.ofPattern("EE, d. MMM yyyy", Locale.GERMAN)

/** Feld, das beim Antippen eine Auswahl öffnet. [onClear] null: Wert ist Pflicht. */
@Composable
private fun PickField(label: String, value: String?, onClear: (() -> Unit)?, modifier: Modifier = Modifier, onClick: () -> Unit) = OutlinedCard(onClick, modifier) {
    Row(Modifier.heightIn(min = 56.dp).padding(start = 16.dp), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f).padding(vertical = 8.dp)) {
            Text(label, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(value ?: "–")
        }
        if (value != null && onClear != null) IconButton(onClear) { Icon(Icons.Default.Close, "$label entfernen") }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun DateField(label: String, date: LocalDate?, modifier: Modifier = Modifier, onClear: (() -> Unit)? = null, suggested: LocalDate? = null, onPick: (LocalDate) -> Unit) {
    var open by remember { mutableStateOf(false) }
    PickField(label, date?.format(DAY), onClear, modifier) { open = true }
    if (!open) return
    // Der Kalender rechnet in UTC und kann nur 1900 bis 2100
    val shown = (date ?: suggested ?: LocalDate.now()).coerceIn(LocalDate.of(1900, 1, 1), LocalDate.of(2100, 12, 31))
    val state = rememberDatePickerState(shown.atStartOfDay(ZoneOffset.UTC).toInstant().toEpochMilli())
    DatePickerDialog(
        onDismissRequest = { open = false },
        confirmButton = { TextButton({ open = false; state.selectedDateMillis?.let { onPick(Instant.ofEpochMilli(it).atZone(ZoneOffset.UTC).toLocalDate()) } }) { Text("OK") } },
        dismissButton = { TextButton({ open = false }) { Text("Abbrechen") } },
    ) { DatePicker(state, Modifier.verticalScroll(rememberScrollState())) }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun TimeField(label: String, time: LocalTime, modifier: Modifier = Modifier, onPick: (LocalTime) -> Unit) {
    var open by remember { mutableStateOf(false) }
    PickField(label, time.format(CLOCK), null, modifier) { open = true }
    if (!open) return
    val state = rememberTimePickerState(time.hour, time.minute, is24Hour = true)
    AlertDialog(
        onDismissRequest = { open = false },
        text = { TimePicker(state, Modifier.verticalScroll(rememberScrollState())) },
        confirmButton = { TextButton({ open = false; onPick(LocalTime.of(state.hour, state.minute)) }) { Text("OK") } },
        dismissButton = { TextButton({ open = false }) { Text("Abbrechen") } },
    )
}

@Composable
private fun RepeatField(repeat: Repeat?, onPick: (Repeat?) -> Unit) = Box {
    var menu by remember { mutableStateOf(false) }
    PickField("Wiederholung", repeat?.title ?: "Nie", null, Modifier.fillMaxWidth()) { menu = true }
    DropdownMenu(menu, { menu = false }) {
        (listOf(null) + Repeat.entries).forEach { DropdownMenuItem({ Text(it?.title ?: "Nie") }, { onPick(it); menu = false }) }
    }
}

@Composable
private fun EventDialog(item: JSONObject, onDismiss: () -> Unit) {
    var title by rememberSaveable { mutableStateOf(item.optString("title")) }
    var date by rememberSaveable { mutableStateOf(startOf(item).toLocalDate()) }
    var time by rememberSaveable { mutableStateOf(startOf(item).toLocalTime()) }
    var repeat by rememberSaveable { mutableStateOf(Repeat.of(item)) }
    var until by rememberSaveable { mutableStateOf(if (item.has("until")) LocalDate.parse(item.getString("until")) else null) }
    var remind by rememberSaveable { mutableStateOf(if (item.has("remind_min")) item.getInt("remind_min").toString() else "") }
    var note by rememberSaveable { mutableStateOf(item.optString("note")) }
    val end = until.takeIf { repeat != null }
    val fields = JSONObject().put("start", "${date}T${time.format(CLOCK)}").put("repeat", repeat?.key ?: JSONObject.NULL).put("until", end?.toString() ?: JSONObject.NULL)
        .put("skip", item.opt("skip").takeIf { repeat != null } ?: JSONObject.NULL)
    val endOk = occurrences(fields, date).any()
    val remindOk = remind.isBlank() || remind.toIntOrNull() != null
    EditDialog(if (item.has("id")) "Termin bearbeiten" else "Neuer Termin", title.isNotBlank() && endOk && remindOk, onDismiss, {
        upsert("calendar", item, fields.put("title", title.trim())
            .put("remind_min", remind.toIntOrNull() ?: JSONObject.NULL)
            .put("note", note.trim().ifBlank { JSONObject.NULL }))
    }) {
        if (item.has("id") && Repeat.of(item) != null) Text("Änderungen gelten für alle Wiederholungen.")
        OutlinedTextField(title, { title = it }, Modifier.fillMaxWidth(), label = { Text("Titel") }, singleLine = true)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            DateField(if (repeat == null) "Datum" else "Erster Termin", date, Modifier.weight(3f)) { date = it }
            TimeField("Uhrzeit", time, Modifier.weight(2f)) { time = it }
        }
        RepeatField(repeat) { repeat = it }
        if (repeat != null) DateField("Letzter Tag", until, Modifier.fillMaxWidth(), { until = null }, date) { until = it }
        if (!endOk) Text("Bis zu diesem Tag findet kein Termin statt.", color = MaterialTheme.colorScheme.error)
        OutlinedTextField(remind, { remind = it }, label = { Text("Erinnerung, Minuten vorher (leer = keine)") }, isError = !remindOk, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), singleLine = true)
        if (repeat == null) PastHint(remind.toIntOrNull()?.let { date.atTime(time).minusMinutes(it.toLong()) })
        OutlinedTextField(note, { note = it }, label = { Text("Notiz") })
    }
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

@Composable
private fun NotesTab() {
    var editing by remember { mutableStateOf<JSONObject?>(null) }
    var query by rememberSaveable { mutableStateOf("") }
    val grid = rememberLazyStaggeredGridState() // hier, damit die Scrollposition den Editor überlebt
    Box(Modifier.fillMaxSize()) {
        editing?.let { NoteEditor(it) { editing = null } } ?: NoteGrid(grid, query, { query = it }) { editing = it }
    }
}

@Composable
private fun NoteGrid(state: LazyStaggeredGridState, query: String, onQuery: (String) -> Unit, onOpen: (JSONObject) -> Unit) {
    // Zuletzt bearbeitet zuerst; Notizen aus älteren Versionen haben kein "edited" und stehen unten
    val all = watch("notes")
    val words = query.lowercase().split(' ').filter { it.isNotEmpty() }
    val groups = all.filter { n -> "${n.optString("title")}\n${n.optString("text")}".lowercase().let { t -> words.all { it in t } } }.sortedWith(compareBy({ it.optString("edited") }, { it.getInt("id") })).reversed().groupBy(::noteGroup)
    Column {
        Header("Notizen") {
            IconButton({ onOpen(JSONObject()) }) { Icon(Icons.Default.Add, "Notiz hinzufügen") }
            SettingsMenu()
        }
        if (all.isNotEmpty() || query.isNotEmpty()) OutlinedTextField(
            query, onQuery, Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 4.dp), placeholder = { Text("Notizen durchsuchen") }, singleLine = true,
            leadingIcon = { Icon(Icons.Default.Search, null) },
            trailingIcon = if (query.isEmpty()) null else { { IconButton({ onQuery("") }) { Icon(Icons.Default.Close, "Suche leeren") } } },
        )
        if (groups.isEmpty()) Text(if (all.isEmpty()) "Noch keine Notizen. Tippe oben auf +." else "Keine Notiz gefunden.", Modifier.padding(16.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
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
    var gone by remember { mutableStateOf(false) }
    var deleting by remember { mutableStateOf(false) }
    var title by remember { mutableStateOf(note.optString("title")) }
    var text by remember { mutableStateOf(note.optString("text")) }
    val ctx = LocalContext.current
    /** false: nicht gespeichert, z. B. weil der Speicher voll ist. Dann bleibt der Editor mit dem Text offen. */
    fun save(): Boolean {
        if (gone || (title.isBlank() && text.isBlank())) return true
        if (title.trim() == saved.optString("title").trim() && text == saved.optString("text")) return true
        return try {
            // Als gespeichert gilt, was hier im Editor steht: Beim Schließen läuft save noch einmal und überschriebe sonst, was der Agent ergänzt hat
            saved = upsert("notes", saved, JSONObject().put("title", title.trim()).put("text", text)).put("title", title.trim()).put("text", text)
            true
        } catch (e: Exception) {
            Toast.makeText(ctx, "Notiz nicht gespeichert: ${e.message}", Toast.LENGTH_LONG).show()
            false
        }
    }
    val close = { if (save()) onClose() }
    BackHandler(onBack = close)
    LifecycleEventEffect(Lifecycle.Event.ON_STOP) { save() }
    DisposableEffect(Unit) { onDispose { save() } }
    val focus = remember { FocusRequester() }
    LaunchedEffect(Unit) { if (!note.has("id")) focus.requestFocus() }

    if (deleting) Confirm("Notiz löschen?", "„${title.ifBlank { text }.trim().lineSequence().first().take(60)}“ wird gelöscht.", { deleting = false }) {
        save() // „Rückgängig“ soll auch die letzten Änderungen zurückbringen
        gone = true
        delete("Notiz gelöscht") { Store.remove("notes", saved.getInt("id")) }
        onClose()
    }

    val clear = Color.Transparent
    val plain = TextFieldDefaults.colors(
        focusedContainerColor = clear, unfocusedContainerColor = clear, focusedIndicatorColor = clear, unfocusedIndicatorColor = clear,
    )
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(4.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(close) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Speichern und zurück") }
            Spacer(Modifier.weight(1f))
            if (saved.has("id")) IconButton({ deleting = true }) { Icon(Icons.Default.Delete, "Löschen") }
            TextButton(close) { Text("Fertig") }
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
                text, { if (it.length <= 250_000 || it.length < text.length) text = it }, Modifier.fillMaxWidth().weight(1f).padding(horizontal = 4.dp).focusRequester(focus), colors = plain,
                textStyle = MaterialTheme.typography.bodyLarge.copy(lineHeight = 26.sp), placeholder = { Text("Schreib etwas …") },
            )
            editedLabel(saved)?.let {
                Text("Bearbeitet: $it", Modifier.padding(start = 20.dp, bottom = 14.dp), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}
