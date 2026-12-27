package app.planer

import android.Manifest
import android.app.Activity
import android.app.NotificationManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.BitmapFactory
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.vectorResource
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
import androidx.compose.foundation.lazy.rememberLazyListState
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
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.verticalScroll
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.text.NumberFormat
import java.time.Instant
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.LocalTime
import java.time.YearMonth
import java.time.ZoneId
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter

class MainActivity : ComponentActivity() {
    /** Texte von Android selbst, z. B. die Datumsauswahl, kommen in der Sprache des Handys. Hier bekommen sie die der App. */
    override fun attachBaseContext(base: Context) {
        super.attachBaseContext(base)
        Language.load(base)
        val locale = Language.current.locale
        // Passt die Sprache schon, bleibt auch das Land (Schweiz, USA). fontScale 0: nicht überschreiben
        if (base.resources.configuration.locales[0].language != locale.language) applyOverrideConfiguration(Configuration().apply { fontScale = 0f; setLocale(locale) })
    }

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
        // Ein Telefonat läuft im Hintergrund weiter. Ohne den Dienst dafür hörte das Mikrofon dort nur Stille. Ein Download läuft immer weiter
        if (Call.state != Call.State.LOADING && !WorkService.listening) Call.hangUp()
    }

    companion object {
        /** Der Nutzer sieht die App gerade. */
        var visible = false
            private set
    }
}

/** Liest eine Liste und abonniert Änderungen (UI oder Agent). */
@Composable
internal fun watch(kind: String): List<JSONObject> {
    val v = Store.version.intValue
    return remember(kind, v) { Store.list(kind) }
}

/** Offener Dialog samt Eintrag; so überlebt er, dass Android die App im Hintergrund beendet. */
internal val ITEM = Saver<JSONObject?, String>({ it?.toString() }, { JSONObject(it) })

/** Eingabe-Dialog. Ein Tipp daneben darf getippten Text nicht verwerfen. */
@Composable
internal fun EditDialog(title: String, valid: Boolean, onDismiss: () -> Unit, onSave: () -> Unit, fields: @Composable ColumnScope.() -> Unit) = AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text(title) },
    text = { Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp), content = fields) },
    confirmButton = { TextButton({ onSave(); onDismiss() }, enabled = valid) { Text(tr("Speichern", "Save")) } },
    dismissButton = { TextButton(onDismiss) { Text(tr("Abbrechen", "Cancel")) } },
    properties = DialogProperties(dismissOnClickOutside = false),
)

/** Eine von mehreren Möglichkeiten; ein Tipp wählt und schließt. */
@Composable
private fun <T> ChoiceDialog(title: String, text: String, options: List<T>, selected: T, name: (T) -> String, onDismiss: () -> Unit, note: ((T) -> String)? = null, onPick: (T) -> Unit) = AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text(title) },
    text = {
        Column(Modifier.verticalScroll(rememberScrollState())) {
            if (text.isNotEmpty()) Text(text)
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
    confirmButton = { TextButton(onDismiss) { Text(tr("Abbrechen", "Cancel")) } },
)

/** Heute die Uhrzeit, sonst das Datum. */
private fun dayLabel(t: LocalDateTime): String {
    val today = LocalDate.now()
    val pattern = if (t.toLocalDate() == today) CLOCK else if (t.year == today.year) dateFormat("d. MMM", "d MMM") else dateFormat("d. MMM yyyy", "d MMM yyyy")
    return t.format(pattern)
}

private fun textOrNull(s: String): (@Composable () -> Unit)? = if (s.isBlank()) null else { { Text(s) } }

@Composable
fun App() {
    var tab by rememberSaveable { mutableIntStateOf(0) }
    val drafts = rememberSaveableStateHolder() // halb Getipptes überlebt den Tabwechsel
    val tabs = listOf<Pair<String, ImageVector>>(
        tr("Heute", "Today") to Icons.Default.Home, "Chat" to Icons.Default.Face, tr("Einkauf", "Shopping") to Icons.Default.ShoppingCart, tr("Rezepte", "Recipes") to ImageVector.vectorResource(R.drawable.ic_recipe), "Fitness" to Icons.Default.Favorite,
        tr("Kalender", "Calendar") to Icons.Default.DateRange, tr("Notizen", "Notes") to Icons.Default.Edit,
    )
    val snackbar = remember { SnackbarHostState() }
    val tabFont = with(LocalDensity.current) { 10.dp.toSp() } // wächst nicht mit der Schriftgröße: Sieben Namen passen sonst nicht nebeneinander
    val ctx = LocalContext.current
    // Beim Diktieren und Telefonieren bleibt der Bildschirm an: Ein Diktat hörte sonst nur noch Stille
    val view = LocalView.current
    val calling = Call.state != null
    if (Voice.recording || calling) DisposableEffect(view) {
        view.keepScreenOn = true
        onDispose { view.keepScreenOn = false }
    }
    LaunchedEffect(deleted) {
        val (text, changes) = deleted ?: return@LaunchedEffect
        val tapped = snackbar.showSnackbar(text, tr("Rückgängig", "Undo"), duration = SnackbarDuration.Long) == SnackbarResult.ActionPerformed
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
                NavigationBarItem(i == tab, { tab = i }, { Icon(icon, null) }, label = { Text(label, Modifier.wrapContentWidth(unbounded = true), maxLines = 1, softWrap = false, fontSize = tabFont, letterSpacing = 0.sp) },
                    // ohne Pille: Sieben Tabs sind schmaler als sie, sie wäre abgeschnitten
                    colors = NavigationBarItemDefaults.colors(MaterialTheme.colorScheme.primary, MaterialTheme.colorScheme.primary, Color.Transparent))
            }
        }
    }) { p ->
        Box(Modifier.padding(p).consumeWindowInsets(p).imePadding()) {
            when (tab) {
                0 -> TodayTab { tab = it }
                1 -> drafts.SaveableStateProvider(1) { ChatTab() }
                2 -> drafts.SaveableStateProvider(2) { ShoppingTab() }
                3 -> drafts.SaveableStateProvider(3) { RecipesTab() }
                4 -> FitnessTab()
                5 -> CalendarTab()
                else -> NotesTab()
            }
        }
    }
    if (calling) CallScreen()
}

@Composable
internal fun Header(title: String, actions: @Composable RowScope.() -> Unit = {}) {
    Row(Modifier.fillMaxWidth().padding(start = 16.dp, end = 4.dp, top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(title, style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
        actions()
    }
}

/** ⚙ oben rechts auf jedem Tab: was für die ganze App gilt. */
@Composable
internal fun SettingsMenu(onProvidersClosed: () -> Unit = {}) {
    val ctx = LocalContext.current
    var open by remember { mutableStateOf(false) }
    var providers by remember { mutableStateOf(false) }
    var speech by remember { mutableStateOf(false) }
    var memory by remember { mutableStateOf(false) }
    var persona by remember { mutableStateOf(false) }
    var calls by remember { mutableStateOf(false) }
    var language by remember { mutableStateOf(false) }
    var backup by rememberSaveable { mutableStateOf(false) } // die Dateiauswahl ist eine andere App, Android kann diese hier währenddessen beenden
    Box {
        IconButton({ open = true }) { Icon(Icons.Default.Settings, tr("Einstellungen", "Settings")) }
        DropdownMenu(open, { open = false }) {
            DropdownMenuItem({ Text(tr("KI-Schnittstellen", "AI providers")) }, { open = false; providers = true })
            DropdownMenuItem({ Text(tr("Spracheingabe", "Voice input")) }, { open = false; speech = true })
            DropdownMenuItem({ Text(tr("Telefonieren", "Calls")) }, { open = false; calls = true })
            DropdownMenuItem({ Text(tr("Gedächtnis", "Memory")) }, { open = false; memory = true })
            DropdownMenuItem({ Text(tr("Persönlichkeit", "Personality")) }, { open = false; persona = true })
            DropdownMenuItem({ Text(if (Language.current == Language.EN) "Language" else "Sprache / Language") }, { open = false; language = true })
            DropdownMenuItem({ Text("Backup") }, { open = false; backup = true })
        }
    }
    if (providers) ProvidersDialog { providers = false; onProvidersClosed() }
    if (speech) SpeechDialog { speech = false }
    if (calls) CallDialog { calls = false }
    if (memory) MemoryDialog { memory = false }
    if (backup) BackupDialog { backup = false }
    if (language) ChoiceDialog(
        tr("Sprache", "Language"), tr("Gilt für die App, die Antworten der KI, das Diktieren und das Telefonieren. Deine Einträge bleiben, wie sie sind.", "Applies to the app, the AI's answers, dictation and calls. Your entries stay as they are."),
        Language.entries, Language.current, Language::title, { language = false },
    ) {
        Language.choose(ctx, it)
        (ctx as? Activity)?.recreate() // zeichnet alles neu, auch die Datumsauswahl
    }
    if (persona) ChoiceDialog(tr("Persönlichkeit", "Personality"), tr("So redet die KI in allen Chats. Am Telefon spricht sie passend als Mann oder Frau. Was sie tut und darf, bleibt gleich.", "This is how the AI talks in all chats. In calls it speaks with a matching man's or woman's voice. What it does and may do stays the same."), Persona.entries, Agent.persona, Persona::title, { persona = false }, Persona::note) { Agent.choosePersona(ctx, it) }
}

@Composable
internal fun DeleteButton(kind: String, id: Int) =
    IconButton({ delete(tr("Gelöscht", "Deleted")) { Store.remove(kind, id) } }) { Icon(Icons.Default.Delete, tr("Löschen", "Delete")) }

/** Zuletzt in der Oberfläche Gelöschtes oder Geändertes, das die Snackbar gerade zum Zurückholen anbietet. */
private var deleted by mutableStateOf<Pair<String, List<Change>>?>(null)

/** Löscht mit [block] und bietet danach „Rückgängig“ an. */
private fun delete(message: String, block: () -> Unit) {
    val changes = mutableListOf<Change>()
    Store.record(changes, block)
    if (changes.isNotEmpty()) deleted = message to changes
}

private fun undone(ctx: Context, all: Boolean) {
    if (!all) Toast.makeText(ctx, tr("Inzwischen erneut Geändertes blieb, wie es ist", "Anything changed again since then was left as it is"), Toast.LENGTH_LONG).show()
}

@Composable
private fun Confirm(title: String, text: String, onDismiss: () -> Unit, yes: String = tr("Löschen", "Delete"), onYes: () -> Unit) = AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text(title) },
    text = { Text(text) },
    confirmButton = { TextButton({ onDismiss(); onYes() }) { Text(yes) } },
    dismissButton = { TextButton(onDismiss) { Text(tr("Abbrechen", "Cancel")) } },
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
    NavigationDrawerItem({ Text(tr("Neuer Chat", "New chat")) }, false, { act(Agent::newChat) }, Modifier.padding(horizontal = 12.dp), icon = { Icon(Icons.Default.Add, null) })
    HorizontalDivider(Modifier.padding(horizontal = 28.dp, vertical = 8.dp))
    LazyColumn(contentPadding = PaddingValues(horizontal = 12.dp)) {
        items(Agent.chats.sortedByDescending { it.updated }) { c ->
            NavigationDrawerItem(
                { Text(c.title.ifBlank { tr("Ohne Titel", "Untitled") }, maxLines = 1, overflow = TextOverflow.Ellipsis) }, c == current, { act { Agent.open(c) } },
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
        if (granted) afterwards() else Toast.makeText(ctx, tr("Ohne Mikrofon-Berechtigung keine Spracheingabe", "No voice input without microphone permission"), Toast.LENGTH_SHORT).show()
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
            IconButton(onList) { Icon(Icons.Default.Menu, tr("Alle Chats", "All chats")) }
            Text(chat.title.ifBlank { tr("Neuer Chat", "New chat") }, Modifier.weight(1f), style = MaterialTheme.typography.titleLarge, maxLines = 1, overflow = TextOverflow.Ellipsis)
            IconButton(Agent::newChat, enabled = chat.history.isNotEmpty()) { Icon(Icons.Default.Add, tr("Neuer Chat", "New chat")) }
            Box {
                IconButton({ menu = true }) { Icon(Icons.Default.MoreVert, tr("Mehr", "More")) }
                DropdownMenu(menu, { menu = false }) {
                    // Nicht während der Agent arbeitet: Umbenennen würde einen halben Durchlauf speichern, nach dem Löschen legte er den Chat wieder an
                    val idle = chat in Agent.chats && !chat.busy
                    DropdownMenuItem({ Text(tr("Umbenennen", "Rename")) }, { menu = false; renaming = true }, enabled = idle)
                    DropdownMenuItem({ Text(tr("Chat löschen", "Delete chat")) }, { menu = false; deleting = true }, enabled = idle)
                    DropdownMenuItem({ Text(tr("Kontextfenster", "Context window")) }, { menu = false; sizing = true }, enabled = !chat.busy)
                    DropdownMenuItem({ Text(tr("Denkaufwand", "Reasoning effort")) }, { menu = false; thinking = true }, enabled = !chat.busy)
                }
            }
            // Nach dem Einrichten gleich das Modell wählen lassen
            SettingsMenu { if (provider == null && Agent.providers.isNotEmpty()) picking = true }
        }
        AssistChip(
            pickModel, enabled = !chat.busy, modifier = Modifier.padding(horizontal = 12.dp),
            label = { Text(if (provider == null) tr("Modell auswählen", "Choose a model") else "${chat.model?.id} · ${provider.name}", maxLines = 1, overflow = TextOverflow.Ellipsis) },
            trailingIcon = { Icon(Icons.Default.ArrowDropDown, tr("Modell wechseln", "Change model")) },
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
            if (chat.unanswered) AssistChip({ if (provider == null) pickModel() else chat.retry(ctx) }, { Text(tr("Nochmal versuchen", "Try again")) }, leadingIcon = { Icon(Icons.Default.Refresh, null) })
            val n = chat.changes.map { it.id }.distinct().size
            if (n > 0) AssistChip({ undone(ctx, chat.undoChanges()) }, { Text(if (n == 1) tr("Eine Änderung rückgängig machen", "Undo one change") else tr("$n Änderungen rückgängig machen", "Undo $n changes")) }, leadingIcon = { Icon(Icons.AutoMirrored.Filled.ArrowBack, null) })
        }
        image?.let {
            InputChip(true, { image = null }, { Text(tr("Bild angehängt", "Image attached")) }, Modifier.padding(start = 12.dp),
                trailingIcon = { Icon(Icons.Default.Close, tr("Bild entfernen", "Remove image")) })
        }
        Voice.status?.let { Text(it, style = MaterialTheme.typography.labelMedium, modifier = Modifier.padding(horizontal = 12.dp)) }
        Row(Modifier.padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton({ pick.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }) {
                Icon(Icons.Default.AddCircle, tr("Bild anhängen", "Attach image"))
            }
            IconButton({ withMic(dictate) }) {
                Icon(
                    painterResource(android.R.drawable.ic_btn_speak_now),
                    if (Voice.recording) tr("Aufnahme beenden", "Stop recording") else tr("Spracheingabe", "Voice input"),
                    tint = if (Voice.recording) MaterialTheme.colorScheme.error else LocalContentColor.current,
                )
            }
            OutlinedTextField(input, { input = it }, Modifier.weight(1f), placeholder = { Text(tr("Nachricht…", "Message…")) }, maxLines = 5)
            if (chat.busy) IconButton(chat::stop) { Icon(Icons.Default.Close, tr("Stoppen", "Stop")) }
            // Solange nichts getippt ist, steht hier der Hörer statt eines ausgegrauten „Senden“
            else if (input.isBlank() && image == null) IconButton({ if (Agent.provider(Call.model(chat)) == null) pickModel() else withMic(call) }, enabled = Voice.status == null) { Icon(Icons.Default.Call, tr("Mit der KI telefonieren", "Call the AI")) }
            else IconButton({ if (provider == null) pickModel() else { chat.send(ctx, input.trim(), image); input = ""; image = null } }) {
                Icon(Icons.AutoMirrored.Filled.Send, tr("Senden", "Send"))
            }
        }
    }
    // Nach dem Einrichten gleich das Modell wählen lassen
    if (settings) ProvidersDialog { settings = false; if (provider == null && Agent.providers.isNotEmpty()) picking = true }
    if (picking) ModelDialog(tr("Modell für diesen Chat", "Model for this chat"), chat.model, { picking = false }) { chat.choose(ctx, it) }
    if (loading.isNotEmpty()) Confirm(tr("Zum Telefonieren laden?", "Download for calls?"), tr(
        "Einmalig ${loading.sumOf { it.sizeMb }} MB (${loading.joinToString(" und ") { it.title }}), am besten im WLAN. Danach laufen Erkennung und Stimme auf dem Handy, an den KI-Anbieter geht nur der Text.",
        "${loading.sumOf { it.sizeMb }} MB once (${loading.joinToString(" and ") { it.title }}), preferably over Wi-Fi. After that, speech recognition and the voice run on your phone; only the text goes to the AI provider.",
    ), { loading = emptyList() }, tr("Laden", "Download")) { Call.start(ctx, chat) }
    if (sizing) {
        // Höchstens so viel, wie das Modell kann
        val max = chat.modelLimit
        val current = minOf(chat.context, max)
        val sizes = (listOf(8_000, 32_000, 128_000, 200_000, 500_000).filter { it < max } + max + current).distinct().sorted()
        ChoiceDialog(tr("Kontextfenster", "Context window"), tr("So viel Verlauf dieses Chats sieht die KI. Mehr Kontext kostet bei langen Chats mehr und dauert länger.", "This is how much of this chat's history the AI sees. In long chats, more context costs more and takes longer."), sizes, current, ::tokens, { sizing = false }) {
            chat.context = it
            chat.save(chat.updated)
        }
    }
    if (thinking) ChoiceDialog(
        tr("Denkaufwand", "Reasoning effort"), tr("Wie lange die KI in diesem Chat nachdenkt. Mehr dauert länger und kostet mehr. Nicht jedes Modell kann das: Meldet der Anbieter einen Fehler, wähle Standard oder Aus.", "How long the AI thinks in this chat. More takes longer and costs more. Not every model supports this: if the provider reports an error, choose Standard or Off."),
        Effort.entries, chat.effort, Effort::title, { thinking = false },
    ) { chat.chooseEffort(ctx, it) }
    if (renaming) NameDialog(tr("Chat umbenennen", "Rename chat"), chat.title, { renaming = false }) { chat.title = it; chat.save(chat.updated) }
    if (deleting) Confirm(tr("Chat löschen?", "Delete chat?"), tr("„${chat.title.ifBlank { "Ohne Titel" }}“ wird gelöscht. Deine Listen, Termine und Notizen bleiben erhalten.", "“${chat.title.ifBlank { "Untitled" }}” will be deleted. Your lists, events and notes are kept."), { deleting = false }) {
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
                    bmp?.let { Image(it, tr("Gesendetes Bild", "Sent image"), Modifier.padding(6.dp).heightIn(max = 220.dp).clip(MaterialTheme.shapes.medium)) }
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
            if (content != null && failed(content)) {
                Text(content, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.error, maxLines = 2, overflow = TextOverflow.Ellipsis)
                return
            }
            // Einzeilig ist nur das Ergebnis von create_file: Der Titel eines Suchtreffers könnte sonst einen falschen Knopf einschleusen
            val file = runCatching { JSONObject(content!!.also { require('\n' !in it) }) }.getOrNull()?.takeIf { it.optString("uri").startsWith("content://") && it.has("saved") && it.has("mime") } ?: return // nur echte gespeicherte Dateien, keine Web-Links
            AssistChip({
                try {
                    ctx.startActivity(viewIntent(Uri.parse(file.getString("uri")), file.getString("mime")))
                } catch (_: Exception) { // auch SecurityException: Die Datei ist inzwischen gelöscht
                    Toast.makeText(ctx, tr("Datei gelöscht oder keine App zum Öffnen", "File deleted or no app to open it"), Toast.LENGTH_SHORT).show()
                }
            }, label = { Text(tr("Öffnen: ", "Open: ") + file.getString("saved")) }, leadingIcon = { Icon(Icons.Default.Share, null) })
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
        Text(tr("Aus dem Web", "From the web"), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        shown.forEach { l ->
            Text(
                l.title, Modifier.fillMaxWidth().heightIn(min = 40.dp).clickable(onClickLabel = tr("Im Browser öffnen", "Open in browser"), role = Role.Button) {
                    // wirft, wenn keine App Webseiten öffnen kann
                    runCatching { browser.openUri(l.url) }.onFailure { Toast.makeText(ctx, tr("Kein Browser gefunden", "No browser found"), Toast.LENGTH_SHORT).show() }
                }.wrapContentHeight(),
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.primary, textDecoration = TextDecoration.Underline, maxLines = 1, overflow = TextOverflow.Ellipsis,
            )
        }
        if (links.size > shown.size) TextButton({ all = true }) { Text(tr("Alle ${links.size} zeigen", "Show all ${links.size}")) }
    }
}

private fun tokens(n: Int) = tr("%,d Tokens", "%,d tokens").format(Language.current.locale, n)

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
                OutlinedTextField(query, { query = it }, label = { Text(tr("Suchen oder Name eingeben", "Search or enter a name")) }, singleLine = true)
                LazyColumn {
                    Agent.providers.forEach { p ->
                        val found = results[p.id]
                        val hits = found?.getOrNull().orEmpty().filter { it.id.contains(q, ignoreCase = true) }
                        item {
                            Text(p.name, Modifier.padding(top = 12.dp, bottom = 4.dp), style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary)
                            if (found == null) LinearProgressIndicator(Modifier.fillMaxWidth())
                            else if (found.isFailure) Text(tr("Liste nicht geladen: ${found.exceptionOrNull()?.message}. Du kannst den Modellnamen oben eingeben.", "List not loaded: ${found.exceptionOrNull()?.message}. You can type the model name above."), color = MaterialTheme.colorScheme.error)
                            else if (hits.isEmpty()) Text(tr("Kein Modell gefunden.", "No model found."))
                        }
                        items(hits) { ModelRow(it.id, if (it.context > 0) tokens(it.context) else "", it.provider == current?.provider && it.id == current?.id) { pick(it) } }
                        // Für Anbieter ohne (vollständige) Liste
                        if (q.isNotEmpty() && hits.none { it.id == q }) item { ModelRow(tr("„$q“ verwenden", "Use “$q”"), tr("Name von Hand", "Name entered by hand"), false) { pick(Model(p.id, q, 0)) } }
                    }
                }
            }
        },
        confirmButton = { TextButton(onDismiss) { Text(tr("Abbrechen", "Cancel")) } },
    )
}

@Composable
private fun ModelRow(name: String, detail: String, selected: Boolean, onClick: () -> Unit) = ListItem(
    headlineContent = { Text(name) },
    supportingContent = textOrNull(detail),
    trailingContent = if (selected) { { Icon(Icons.Default.Check, tr("Ausgewählt", "Selected")) } } else null,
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
        title = { Text(tr("Spracheingabe", "Voice input")) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text(tr("Dein Handy: %.1f GB Arbeitsspeicher, %d Kerne, %.1f GB frei", "Your phone: %.1f GB memory, %d cores, %.1f GB free").format(Language.current.locale, phone.ramMb / 1024.0, phone.cores, phone.freeMb / 1000.0))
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
                                Text("${m.note} · " + if (downloaded) tr("geladen", "downloaded") else "${m.sizeMb} MB Download", style = MaterialTheme.typography.bodySmall)
                                problem?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error) }
                            }
                        }
                        if (downloaded && m != selected) IconButton({ m.path(ctx).delete(); phone = Phone.read(ctx) }, enabled = idle) { Icon(Icons.Default.Delete, tr("${m.title} vom Handy löschen", "Delete ${m.title} from the phone")) }
                    }
                }
                Text(tr("Ein neues Modell lädt beim nächsten Diktat, am besten im WLAN.", "A new model is downloaded the next time you dictate, preferably over Wi-Fi."), Modifier.padding(top = 8.dp), style = MaterialTheme.typography.bodySmall)
            }
        },
        confirmButton = { TextButton(onDismiss) { Text(tr("Fertig", "Done")) } },
    )
    risky?.let { m -> Confirm(tr("${m.title} trotzdem verwenden?", "Use ${m.title} anyway?"), m.problem(phone, m.path(ctx).exists()).orEmpty(), { risky = null }, tr("Trotzdem verwenden", "Use anyway")) { select(m) } }
}

@Composable
private fun RadioRow(title: String, note: String, selected: Boolean, onClick: () -> Unit) =
    Row(Modifier.fillMaxWidth().selectable(selected, role = Role.RadioButton, onClick = onClick).padding(vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
        RadioButton(selected, null)
        Column(Modifier.padding(start = 12.dp)) {
            Text(title)
            if (note.isNotEmpty()) Text(note, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }

/** Stimme und Modell fürs Telefonieren. */
@Composable
private fun CallDialog(onDismiss: () -> Unit) {
    val ctx = LocalContext.current
    var voice by remember { mutableStateOf(Tts.voice(ctx)) }
    var engine by remember { mutableStateOf(Tts.engine(ctx)) }
    var picking by remember { mutableStateOf(false) }
    var thinking by remember { mutableStateOf(false) }
    val own = Agent.callModel?.takeIf { Agent.provider(it) != null }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(tr("Telefonieren", "Calls")) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text(tr("Der Hörer im Chat startet ein Gespräch. Wie die KI redet, stellst du unter Persönlichkeit ein.", "The phone icon in the chat starts a call. You can set how the AI talks under Personality."))
                Text(tr("Sprachausgabe", "Speech output"), Modifier.padding(top = 16.dp), style = MaterialTheme.typography.titleSmall)
                CallEngine.entries.forEach { e -> RadioRow(e.title, e.note, e == engine) { Tts.choose(ctx, e); engine = e } }
                if (engine == CallEngine.ANDROID) TextButton({
                    runCatching { ctx.startActivity(Intent("com.android.settings.TTS_SETTINGS")) }.onFailure { Toast.makeText(ctx, tr("Diese Einstellung gibt es auf deinem Handy nicht", "Your phone does not have this setting"), Toast.LENGTH_SHORT).show() }
                }) { Text(tr("Stimmen von Android verwalten", "Manage Android's voices")) }
                Text(tr("Stimme", "Voice"), Modifier.padding(top = 16.dp), style = MaterialTheme.typography.titleSmall)
                // Eine Persönlichkeit als Mann oder Frau hat ihre eigene Stimme
                val persona = Agent.persona
                if (persona.voice == null) CallVoice.entries.forEach { v -> RadioRow(v.title, if (engine == CallEngine.TELLDAY) v.note else "", v == voice) { Tts.choose(ctx, v); voice = v } }
                else Text(tr("${persona.voice.title}, passend zur Persönlichkeit „${persona.title}“. Mit der Persönlichkeit Standard kannst du die Stimme frei wählen.", "${persona.voice.title}, matching the personality “${persona.title}”. With the Standard personality you can choose the voice freely."), Modifier.padding(vertical = 8.dp))
                Text(tr("KI-Modell", "AI model"), Modifier.padding(top = 16.dp), style = MaterialTheme.typography.titleSmall)
                ModelRow(tr("Wie im Chat", "Same as in the chat"), "", own == null) { Agent.chooseCallModel(ctx, null) }
                ModelRow(own?.id ?: tr("Eigenes Modell wählen", "Choose a separate model"), if (own == null) tr("Ein schnelles Modell ohne langes Nachdenken verkürzt die Pausen", "A fast model that does not think for long shortens the pauses") else "${Agent.provider(own)?.name} · " + tr("Antippen zum Ändern", "Tap to change"), own != null) { picking = true }
                Text(tr("Denkaufwand", "Reasoning effort"), Modifier.padding(top = 16.dp), style = MaterialTheme.typography.titleSmall)
                ModelRow(effortTitle(Agent.callEffort), tr("Weniger Nachdenken heißt kürzere Pausen · Antippen zum Ändern", "Less thinking means shorter pauses · Tap to change"), false) { thinking = true }
                if (Voice.model(ctx) != SpeechModel.PARAKEET) Text(tr("Am schnellsten und genauesten versteht dich meist Parakeet v3 (⚙ → Spracheingabe).", "Parakeet v3 usually understands you fastest and most accurately (⚙ → Voice input)."), Modifier.padding(top = 8.dp), style = MaterialTheme.typography.bodySmall)
            }
        },
        confirmButton = { TextButton(onDismiss) { Text(tr("Fertig", "Done")) } },
    )
    if (picking) ModelDialog(tr("Modell fürs Telefonieren", "Model for calls"), own, { picking = false }) { Agent.chooseCallModel(ctx, it) }
    if (thinking) ChoiceDialog(
        tr("Denkaufwand am Telefon", "Reasoning effort in calls"), tr("Wie lange die KI vor einer Antwort nachdenkt. Nicht jedes Modell kann das: Meldet der Anbieter einen Fehler, wähle Automatisch oder Standard.", "How long the AI thinks before answering. Not every model supports this: if the provider reports an error, choose Automatic or Standard."),
        listOf(null) + Effort.entries, Agent.callEffort, ::effortTitle, { thinking = false },
        { if (it == null) tr("Wie im Chat, bei eigenem Modell Standard", "Same as in the chat, Standard for a separate model") else if (it == Effort.OFF) tr("Am schnellsten, für schwere Aufgaben weniger gründlich", "Fastest, less thorough for difficult tasks") else "" },
    ) { Agent.chooseCallEffort(ctx, it) }
}

private fun effortTitle(e: Effort?) = e?.title ?: tr("Automatisch", "Automatic")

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
        Call.State.LISTENING -> if (Call.muted) null else tr("Antippen, wenn du fertig bist", "Tap when you are done")
        Call.State.THINKING -> tr("Antippen zum Abbrechen", "Tap to cancel")
        Call.State.SPEAKING -> tr("Antippen zum Unterbrechen", "Tap to interrupt")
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
                    Call.State.LISTENING -> if (Call.muted) tr("Stumm", "Muted") else null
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
            if (Call.heard.isNotEmpty()) Text(tr("Du: ${Call.heard}", "You: ${Call.heard}"), color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (Call.said.isNotBlank()) Text(remember(Call.said) { markdown(tr("KI", "AI") + ": ${Call.said.trim()}") })
        }
    }
    val buttons = @Composable {
        Row(Modifier.padding(top = 24.dp), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            if (state != Call.State.LOADING) OutlinedButton({ Call.muted = !Call.muted }) { Text(if (Call.muted) tr("Ton an", "Unmute") else tr("Stumm", "Mute")) }
            Button({ Call.hangUp() }, colors = ButtonDefaults.buttonColors(MaterialTheme.colorScheme.error, MaterialTheme.colorScheme.onError)) { Text(if (state == Call.State.LOADING) tr("Abbrechen", "Cancel") else tr("Auflegen", "Hang up")) }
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
        title = { Text(tr("Gedächtnis", "Memory")) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text(tr("Das weiß die KI in jedem Chat über dich, z. B. „Ich esse vegetarisch“. Es geht mit jeder Nachricht an den KI-Anbieter.", "This is what the AI knows about you in every chat, e.g. “I'm vegetarian”. It is sent to the AI provider with every message."))
                entries.forEach { e ->
                    ListItem(
                        headlineContent = { Text(e.getString("text")) },
                        trailingContent = { IconButton({ delete(tr("Aus dem Gedächtnis gelöscht", "Deleted from memory")) { Store.remove("memory", e.getInt("id")) } }) { Icon(Icons.Default.Delete, tr("Vergessen", "Forget")) } },
                        modifier = Modifier.clickable(onClickLabel = tr("Bearbeiten", "Edit")) { editing = e },
                        colors = ListItemDefaults.colors(containerColor = Color.Transparent),
                    )
                }
                TextButton({ editing = JSONObject() }) { Icon(Icons.Default.Add, null); Text(tr("Hinzufügen", "Add"), Modifier.padding(start = 8.dp)) }
            }
        },
        confirmButton = { TextButton(onDismiss) { Text(tr("Fertig", "Done")) } },
    )
    editing?.let { e ->
        NameDialog(tr("Das soll die KI wissen", "The AI should know this"), e.optString("text"), { editing = null }, "Text", MAX_MEMORY) { upsert("memory", e, JSONObject().put("text", it)) }
    }
}

/** Alles in eine Datei speichern und daraus zurückholen. */
@Composable
private fun BackupDialog(onDismiss: () -> Unit) {
    val ctx = LocalContext.current.applicationContext
    var working by remember { mutableStateOf(false) }
    var found by remember { mutableStateOf<Backup.Content?>(null) }
    var wiping by remember { mutableStateOf(false) }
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
            say(tr("Backup gespeichert", "Backup saved"))
            onDismiss()
        }
    }
    val load = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) work { found = withContext(Dispatchers.IO) { Backup.read(ctx, ctx.contentResolver.openInputStream(uri) ?: error(tr("Datei lässt sich nicht öffnen", "The file cannot be opened"))) } }
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Backup") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(tr("Speichert alle Einträge, Chats und Einstellungen in einer Datei, z. B. für ein neues Handy. API-Keys sind nicht dabei.", "Saves all entries, chats and settings in one file, e.g. for a new phone. API keys are not included."))
                Text(tr("Die Datei ist nicht verschlüsselt: Wer sie hat, kann deine Notizen und Chats lesen.", "The file is not encrypted: anyone who has it can read your notes and chats."))
                // Dateitypen vergibt jede Cloud anders, deshalb alle erlauben
                Button({ save.launch("Tellday-${LocalDate.now()}.zip") }, Modifier.fillMaxWidth(), enabled = !working) { Text(tr("Backup speichern", "Save backup")) }
                OutlinedButton({ load.launch(arrayOf("*/*")) }, Modifier.fillMaxWidth(), enabled = !working) { Text(tr("Backup einlesen", "Restore backup")) }
                TextButton({ wiping = true }, Modifier.fillMaxWidth(), enabled = !working) { Text(tr("Alle Einträge löschen", "Delete all entries"), color = MaterialTheme.colorScheme.error) }
                if (working) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        },
        confirmButton = { TextButton(onDismiss) { Text(tr("Fertig", "Done")) } },
    )
    if (wiping) Confirm(tr("Alle Einträge löschen?", "Delete all entries?"), tr("Alle Listen, Termine, Aufgaben, Pläne, Rezepte, Notizen, Ernährung, Gewicht und das Gedächtnis werden gelöscht. Chats und Einstellungen bleiben erhalten. Nur direkt danach lässt sich das rückgängig machen.", "All lists, events, tasks, plans, recipes, notes, food, weight and the memory will be deleted. Chats and settings are kept. This can only be undone right afterwards."), { wiping = false }) {
        try {
            delete(tr("Alle Einträge gelöscht", "All entries deleted")) { Store.replaceAll(JSONArray()) }
            onDismiss()
        } catch (e: Exception) { say(tr("Löschen fehlgeschlagen: ${e.message}", "Deleting failed: ${e.message}")) }
    }
    found?.let { b ->
        val entries = b.items.length().let { if (it == 1) tr("einem Eintrag", "one entry") else tr("$it Einträgen", "$it entries") }
        val chats = b.chats.size.let { if (it == 1) tr("einem Chat", "one chat") else tr("$it Chats", "$it chats") }
        Confirm(tr("Backup einlesen?", "Restore backup?"), tr("Backup vom ${b.created.format(DAY)}, ${b.created.format(CLOCK)}, mit $entries und $chats. Es ersetzt alle Listen, Termine, Aufgaben, Pläne, Rezepte, Notizen, Ernährung, Gewicht und das Gedächtnis in der App. Chats kommen dazu.", "Backup from ${b.created.format(DAY)}, ${b.created.format(CLOCK)}, with $entries and $chats. It replaces all lists, events, tasks, plans, recipes, notes, food, weight and the memory in the app. Chats are added."), { found = null }, tr("Ersetzen", "Replace")) {
            try {
                var skipped = 0
                delete(tr("Backup eingelesen", "Backup restored")) { skipped = Backup.restore(ctx, b) }
                if (skipped > 0) say(tr("$skipped Einträge waren unbrauchbar und fehlen", "$skipped entries were unusable and are missing"))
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
        title = { Text(tr("KI-Schnittstellen", "AI providers")) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                if (Agent.providers.isEmpty()) Text(tr("Noch keine Schnittstelle eingetragen.", "No provider added yet."))
                Agent.providers.forEach { p ->
                    ListItem(
                        headlineContent = { Text(p.name) },
                        supportingContent = { Text(p.url) },
                        modifier = Modifier.clickable(onClickLabel = tr("Bearbeiten", "Edit")) { editing = p },
                        colors = ListItemDefaults.colors(containerColor = Color.Transparent),
                    )
                }
                TextButton({ editing = new() }) { Icon(Icons.Default.Add, null); Text(tr("Schnittstelle hinzufügen", "Add provider"), Modifier.padding(start = 8.dp)) }
            }
        },
        confirmButton = { TextButton(onDismiss) { Text(tr("Fertig", "Done")) } },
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
    EditDialog(if (known) tr("Schnittstelle bearbeiten", "Edit provider") else tr("Neue KI-Schnittstelle", "New AI provider"), urlOk, onDismiss, {
        val saved = Provider(p.id, name.trim().ifEmpty { Agent.hostName(url) }, url, key)
        Agent.saveProviders(ctx, if (known) Agent.providers.map { if (it.id == p.id) saved else it } else Agent.providers + saved)
    }) {
        if (!known) Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            PRESETS.forEach { (title, address) -> FilterChip(url == address, { name = title; url = address }, { Text(title) }) }
        }
        OutlinedTextField(name, { name = it }, label = { Text("Name (optional)") }, singleLine = true)
        OutlinedTextField(url, { url = it.trim() }, label = { Text(tr("Base-URL (OpenAI-kompatibel)", "Base URL (OpenAI-compatible)")) }, isError = !urlOk, singleLine = true)
        // Als Passwort: Die Tastatur soll den Key nicht lernen. Ein eingefügter Zeilenumbruch darin ließe jede Anfrage scheitern
        OutlinedTextField(
            key, { key = it.filterNot(Char::isWhitespace) }, label = { Text(tr("API-Key", "API key")) },
            visualTransformation = PasswordVisualTransformation(), keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password), singleLine = true,
        )
        if (known) TextButton({ deleting = true }) { Text(tr("Schnittstelle löschen", "Delete provider"), color = MaterialTheme.colorScheme.error) }
    }
    if (deleting) Confirm(tr("Schnittstelle löschen?", "Delete provider?"), tr("„${p.name}“ wird samt API-Key gelöscht. Chats bleiben erhalten, brauchen dann aber ein anderes Modell.", "“${p.name}” will be deleted together with its API key. Chats are kept but will need a different model."), { deleting = false }) {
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
                IconButton({ menu = true }) { Icon(Icons.Default.MoreVert, tr("$noun bearbeiten", "Edit $noun")) }
                DropdownMenu(menu, { menu = false }) {
                    DropdownMenuItem({ Text(tr("Umbenennen", "Rename")) }, { menu = false; naming = group })
                    DropdownMenuItem({ Text(tr("$noun löschen", "Delete $noun")) }, { menu = false; deleting = id })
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
        NameDialog(if (item.has("id")) tr("$noun umbenennen", "Rename $noun") else newTitle, item.optString("name"), { naming = null }) {
            select(upsert(groups, item, JSONObject().put("name", it)).getInt("id"))
        }
    }
    if (group != null && deleting == id) Confirm(tr("$noun löschen?", "Delete $noun?"), tr("„${group.getString("name")}“ wird mit ${count(entries.size)} gelöscht.", "“${group.getString("name")}” will be deleted with ${count(entries.size)}."), { deleting = null }) {
        delete(tr("$noun gelöscht", "The $noun was deleted")) { Store.remove(groups, group.getInt("id")) }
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
    GroupTab(tr("Einkaufslisten", "Shopping lists"), tr("Liste", "list"), "lists", "shopping", "list", tr("Neue Einkaufsliste", "New shopping list"), null, { if (it == 1) tr("einem Artikel", "one item") else tr("$it Artikeln", "$it items") }) { list, items ->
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
            OutlinedTextField(name, { name = it }, Modifier.weight(5f).focusRequester(focus), placeholder = { Text(tr("Artikel", "Item")) }, singleLine = true, keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done), keyboardActions = enter)
            OutlinedTextField(qty, { qty = it }, Modifier.weight(3f).padding(start = 8.dp), placeholder = { Text(tr("Menge", "Amount"), maxLines = 1, softWrap = false) }, singleLine = true, keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done), keyboardActions = enter)
            IconButton({ add(); focus.requestFocus() }, enabled = name.isNotBlank()) { Icon(Icons.Default.Add, tr("Hinzufügen", "Add")) }
        }
        if (done.isNotEmpty()) TextButton({ delete(if (done.size == 1) tr("Ein Artikel gelöscht", "One item deleted") else tr("${done.size} Artikel gelöscht", "${done.size} items deleted")) { Store.removeAll("shopping", done.map { it.getInt("id") }) } }, Modifier.padding(horizontal = 4.dp)) { Text(tr("Erledigte löschen (${done.size})", "Delete ticked items (${done.size})")) }
        LazyColumn {
            items(items, key = { it.getInt("id") }) { item ->
                val checked = item.optBoolean("done")
                ListItem(
                    headlineContent = { Text(item.getString("name"), textDecoration = if (checked) TextDecoration.LineThrough else null) },
                    supportingContent = textOrNull(item.optString("qty")),
                    leadingContent = { Checkbox(checked, { Store.update("shopping", item.getInt("id"), JSONObject().put("done", it)) }, Modifier.semantics { contentDescription = item.getString("name") }) },
                    trailingContent = { DeleteButton("shopping", item.getInt("id")) },
                    modifier = Modifier.clickable(onClickLabel = tr("Bearbeiten", "Edit")) { editing = item },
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
    EditDialog(tr("Artikel bearbeiten", "Edit item"), name.isNotBlank(), onDismiss, {
        // Nur ändern, nicht neu anlegen: Seine Liste kann inzwischen gelöscht sein
        Store.update("shopping", item.getInt("id"), JSONObject().put("name", name.trim()).put("qty", qty.trim().ifEmpty { JSONObject.NULL }))
    }) {
        OutlinedTextField(name, { name = it }, label = { Text(tr("Artikel", "Item")) }, singleLine = true)
        OutlinedTextField(qty, { qty = it }, label = { Text(tr("Menge, z. B. 2 kg", "Amount, e.g. 2 kg")) }, singleLine = true)
    }
}

// ---------- Rezepte ----------

/** Alle Rezepte, das geöffnete oder das, was gerade bearbeitet wird. */
@Composable
private fun RecipesTab() {
    var opened by rememberSaveable { mutableStateOf<Int?>(null) } // id: Die KI kann das Rezept inzwischen geändert oder gelöscht haben
    var editing by rememberSaveable(stateSaver = ITEM) { mutableStateOf<JSONObject?>(null) }
    var query by rememberSaveable { mutableStateOf("") }
    val list = rememberLazyListState() // hier, damit die Scrollposition das Rezept überlebt
    val all = watch("recipes")
    val recipe = all.find { it.getInt("id") == opened }
    val draft = editing
    when {
        draft != null -> key(draft.optInt("id")) { RecipeEditor(draft, { editing = null }) { opened = it; editing = null } }
        // Mit Portionen und Zutaten im Schlüssel: Ändert die KI sie, während ein anderer Tab offen ist, passten die gemerkte Portionszahl und die Haken nicht mehr
        recipe != null -> key(opened, recipe.optInt("servings"), ingredients(recipe).toString()) { RecipeView(recipe, { opened = null }) { editing = recipe } }
        else -> RecipeList(all, list, query, { query = it }, { editing = JSONObject() }) { opened = it }
    }
}

@Composable
private fun RecipeList(all: List<JSONObject>, state: LazyListState, query: String, onQuery: (String) -> Unit, onAdd: () -> Unit, onOpen: (Int) -> Unit) {
    val words = query.lowercase().split(' ').filter { it.isNotEmpty() }
    val shown = all.filter { r -> (r.getString("title") + "\n" + ingredients(r).joinToString("\n") { it.first }).lowercase().let { t -> words.all { it in t } } }.sortedBy { it.getString("title").lowercase() }
    Column {
        Header(tr("Rezepte", "Recipes")) {
            IconButton(onAdd) { Icon(Icons.Default.Add, tr("Rezept hinzufügen", "Add recipe")) }
            SettingsMenu()
        }
        if (all.isEmpty()) Text(
            tr("Noch keine Rezepte. Tippe oben auf + oder bitte die KI im Chat: „Such ein Rezept für Linsencurry und speichere es.“", "No recipes yet. Tap + at the top or ask the AI in the chat: “Find a recipe for lentil curry and save it.”"),
            Modifier.padding(16.dp), color = MaterialTheme.colorScheme.onSurfaceVariant,
        ) else OutlinedTextField(
            query, onQuery, Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 4.dp), placeholder = { Text(tr("Rezept oder Zutat suchen", "Search recipe or ingredient")) }, singleLine = true,
            leadingIcon = { Icon(Icons.Default.Search, null) },
            trailingIcon = if (query.isEmpty()) null else { { IconButton({ onQuery("") }) { Icon(Icons.Default.Close, tr("Suche leeren", "Clear search")) } } },
        )
        if (all.isNotEmpty() && shown.isEmpty()) Text(tr("Kein Rezept gefunden.", "No recipe found."), Modifier.padding(16.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
        LazyColumn(Modifier.fillMaxSize(), state, contentPadding = PaddingValues(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            items(shown, key = { it.getInt("id") }) { r ->
                Card({ onOpen(r.getInt("id")) }, Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text(r.getString("title"), style = MaterialTheme.typography.titleMedium, maxLines = 2, overflow = TextOverflow.Ellipsis)
                        val n = ingredients(r).size
                        val facts = listOfNotNull(
                            r.optInt("servings").takeIf { it > 0 }?.let(::servingsText), r.optInt("minutes").takeIf { it > 0 }?.let { "$it min" },
                            if (n == 0) null else if (n == 1) tr("1 Zutat", "1 ingredient") else tr("$n Zutaten", "$n ingredients"),
                        )
                        if (facts.isNotEmpty()) Text(facts.joinToString(" · "), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
            }
        }
    }
}

private fun servingsText(n: Int) = if (n == 1) tr("1 Portion", "1 serving") else tr("$n Portionen", "$n servings")

/** Ein Rezept zum Kochen: Portionen umrechnen, Zutaten auf die Einkaufsliste setzen. */
@Composable
private fun RecipeView(recipe: JSONObject, onClose: () -> Unit, onEdit: () -> Unit) {
    val ctx = LocalContext.current
    val browser = LocalUriHandler.current
    val base = recipe.optInt("servings")
    var servings by rememberSaveable(base) { mutableIntStateOf(base) }
    val factor = if (base > 0) servings.toDouble() / base else 1.0
    val all = ingredients(recipe)
    var have by rememberSaveable(all.toString()) { mutableStateOf(listOf<Int>()) } // Stellen der Zutaten, die schon da sind
    val wanted = all.filterIndexed { i, _ -> i !in have }.map { (name, qty) -> name to scaled(qty, factor) }
    var choosing by remember { mutableStateOf(false) }
    val lists = watch("lists")
    fun shopOn(list: JSONObject?) {
        val changes = mutableListOf<Change>()
        val id = Store.record(changes) { shop(wanted, list?.getInt("id")) }
        Agent.prefs(ctx).edit().putInt("list", id).apply() // der Einkauf-Tab zeigt gleich diese Liste
        if (changes.isEmpty()) Toast.makeText(ctx, tr("Steht schon alles auf der Liste", "Everything is already on the list"), Toast.LENGTH_SHORT).show()
        else deleted = (if (wanted.size == 1) tr("Eine Zutat auf der Einkaufsliste", "One ingredient on the shopping list") else tr("${wanted.size} Zutaten auf der Einkaufsliste", "${wanted.size} ingredients on the shopping list")) to changes
    }
    BackHandler(onBack = onClose)
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(4.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClose) { Icon(Icons.AutoMirrored.Filled.ArrowBack, tr("Alle Rezepte", "All recipes")) }
            Spacer(Modifier.weight(1f))
            IconButton(onEdit) { Icon(Icons.Default.Edit, tr("Bearbeiten", "Edit")) }
            IconButton({ delete(tr("Rezept gelöscht", "Recipe deleted")) { Store.remove("recipes", recipe.getInt("id")) }; onClose() }) { Icon(Icons.Default.Delete, tr("Löschen", "Delete")) }
        }
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(start = 16.dp, end = 16.dp, bottom = 24.dp)) {
            Text(recipe.getString("title"), style = MaterialTheme.typography.headlineSmall)
            recipe.optInt("minutes").takeIf { it > 0 }?.let { Text("$it min", Modifier.padding(top = 4.dp), color = MaterialTheme.colorScheme.onSurfaceVariant) }
            if (base > 0) Row(Modifier.padding(top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                FilledTonalButton({ servings-- }, enabled = servings > 1) { Text("−", style = MaterialTheme.typography.titleLarge, modifier = Modifier.semantics { contentDescription = tr("Eine Portion weniger", "One serving less") }) }
                Text(servingsText(servings), Modifier.padding(horizontal = 16.dp), style = MaterialTheme.typography.titleMedium)
                FilledTonalButton({ servings++ }, enabled = servings < 100) { Text("+", style = MaterialTheme.typography.titleLarge, modifier = Modifier.semantics { contentDescription = tr("Eine Portion mehr", "One serving more") }) }
            }
            if (all.isNotEmpty()) {
                Text(tr("Zutaten", "Ingredients"), Modifier.padding(top = 20.dp), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
                Text(tr("Nimm den Haken weg bei dem, was du schon hast.", "Untick what you already have."), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                all.forEachIndexed { i, (name, qty) ->
                    val on = i !in have
                    Row(Modifier.fillMaxWidth().toggleable(on, role = Role.Checkbox) { have = if (on) have + i else have - i }.padding(vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                        Checkbox(on, null)
                        Text(scaled(qty, factor), Modifier.padding(start = 12.dp).width(88.dp), fontWeight = FontWeight.SemiBold)
                        Text(name, Modifier.weight(1f).padding(start = 8.dp))
                    }
                }
                Button({ if (lists.size > 1) choosing = true else shopOn(lists.firstOrNull()) }, Modifier.fillMaxWidth().padding(top = 8.dp), enabled = wanted.isNotEmpty()) {
                    Icon(Icons.Default.ShoppingCart, null)
                    Text(tr("Auf die Einkaufsliste", "Add to shopping list"), Modifier.padding(start = 8.dp))
                }
            }
            recipe.optString("steps").takeIf { it.isNotBlank() }?.let { steps ->
                Text(tr("Zubereitung", "Method"), Modifier.padding(top = 20.dp, bottom = 4.dp), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
                SelectionContainer { Text(remember(steps) { markdown(steps) }, style = MaterialTheme.typography.bodyLarge.copy(lineHeight = 26.sp)) }
            }
            // Nur Webseiten: Was die KI hier einträgt, soll keine andere App starten
            recipe.optString("source").takeIf { it.startsWith("https://") || it.startsWith("http://") }?.let { url ->
                TextButton({ runCatching { browser.openUri(url) }.onFailure { Toast.makeText(ctx, tr("Kein Browser gefunden", "No browser found"), Toast.LENGTH_SHORT).show() } }, Modifier.padding(top = 12.dp)) {
                    Text(tr("Quelle: ", "Source: ") + url) // ganz: Nur der Seitenname verschwiege, was die Adresse mitschickt
                }
            }
        }
    }
    if (choosing && lists.isNotEmpty()) ChoiceDialog(
        // selectedGroup liest neu, JSONObject vergleicht aber nur die Identität: den Eintrag aus lists nehmen
        tr("Auf welche Liste?", "Which list?"), "", lists, selectedGroup(ctx, "lists", "list")?.getInt("id").let { id -> lists.find { it.getInt("id") == id } } ?: lists.first(), { it.getString("name") }, { choosing = false },
    ) { shopOn(it) }
}

/** Rezept anlegen oder ändern, über den ganzen Tab: Im Dialog wäre für die Zubereitung kein Platz. [onSaved] bekommt die id. */
@Composable
private fun RecipeEditor(recipe: JSONObject, onClose: () -> Unit, onSaved: (Int) -> Unit) {
    val ctx = LocalContext.current
    var title by rememberSaveable { mutableStateOf(recipe.optString("title")) }
    var servings by rememberSaveable { mutableStateOf(if (recipe.has("id")) intText(recipe, "servings") else "4") }
    var minutes by rememberSaveable { mutableStateOf(intText(recipe, "minutes")) }
    var rows by rememberSaveable { mutableStateOf(ingredients(recipe) + ("" to "")) } // unten immer eine leere Zeile
    var steps by rememberSaveable { mutableStateOf(recipe.optString("steps")) }
    var source by rememberSaveable { mutableStateOf(recipe.optString("source")) }
    var discarding by remember { mutableStateOf(false) }
    fun count(text: String) = text.trim().toIntOrNull()?.takeIf { it in 1..10_000 }
    val servingsOk = servings.isBlank() || count(servings) != null
    val minutesOk = minutes.isBlank() || count(minutes) != null
    val rowsOk = rows.none { (name, qty) -> name.isBlank() && qty.isNotBlank() } // eine Menge ohne Namen ginge beim Speichern verloren
    val fields = JSONObject().put("title", title.trim()).put("servings", count(servings) ?: JSONObject.NULL).put("minutes", count(minutes) ?: JSONObject.NULL)
        .put("ingredients", ingredientsJson(rows)).put("steps", steps.trim().ifEmpty { JSONObject.NULL }).put("source", source.trim().ifEmpty { JSONObject.NULL })
    val start = rememberSaveable { fields.toString() }
    val close = { if (fields.toString() == start) onClose() else discarding = true }
    fun row(i: Int, name: String, qty: String) { rows = rows.toMutableList().apply { set(i, name to qty); if (last() != "" to "") add("" to "") } }
    BackHandler(onBack = close)
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(4.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(close) { Icon(Icons.Default.Close, tr("Abbrechen", "Cancel")) }
            Text(if (recipe.has("id")) tr("Rezept bearbeiten", "Edit recipe") else tr("Neues Rezept", "New recipe"), Modifier.weight(1f), style = MaterialTheme.typography.titleLarge, maxLines = 1, overflow = TextOverflow.Ellipsis)
            TextButton({
                // Zutaten in derselben Form vergleichen: Fehlten sie im Rezept, gälte die leere Liste sonst als Änderung und löschte, was der Agent inzwischen eingetragen hat
                val before = JSONObject(recipe.toString()).put("ingredients", ingredientsJson(ingredients(recipe)))
                try { onSaved(upsert("recipes", before, fields).getInt("id")) }
                catch (e: Exception) { Toast.makeText(ctx, tr("Rezept nicht gespeichert: ${e.message}", "Recipe not saved: ${e.message}"), Toast.LENGTH_LONG).show() }
            }, enabled = title.isNotBlank() && servingsOk && minutesOk && rowsOk) { Text(tr("Speichern", "Save")) }
        }
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(start = 16.dp, end = 16.dp, bottom = 24.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            val num = KeyboardOptions(keyboardType = KeyboardType.Number)
            OutlinedTextField(title, { title = it }, Modifier.fillMaxWidth(), label = { Text("Name") }, singleLine = true)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(servings, { servings = it }, Modifier.weight(1f), label = { Text(tr("Portionen", "Servings")) }, isError = !servingsOk, keyboardOptions = num, singleLine = true)
                OutlinedTextField(minutes, { minutes = it }, Modifier.weight(1f), label = { Text(tr("Minuten", "Minutes")) }, isError = !minutesOk, keyboardOptions = num, singleLine = true)
            }
            Text(tr("Zutaten", "Ingredients"), Modifier.padding(top = 8.dp), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
            rows.forEachIndexed { i, (name, qty) ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    OutlinedTextField(qty, { row(i, name, it) }, Modifier.weight(3f), placeholder = { Text(tr("Menge", "Amount"), maxLines = 1, softWrap = false) }, singleLine = true)
                    OutlinedTextField(name, { row(i, it, qty) }, Modifier.weight(5f).padding(start = 8.dp), placeholder = { Text(tr("Zutat", "Ingredient")) }, isError = name.isBlank() && qty.isNotBlank(), singleLine = true)
                    IconButton({ rows = rows.filterIndexed { n, _ -> n != i } }, enabled = i < rows.lastIndex) { Icon(Icons.Default.Close, tr("Zutat entfernen", "Remove ingredient")) }
                }
            }
            OutlinedTextField(steps, { steps = it }, Modifier.fillMaxWidth().padding(top = 8.dp), label = { Text(tr("Zubereitung", "Method")) }, minLines = 5)
            OutlinedTextField(source, { source = it }, Modifier.fillMaxWidth(), label = { Text(tr("Webseite (optional)", "Web page (optional)")) }, singleLine = true, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri))
        }
    }
    if (discarding) Confirm(tr("Änderungen verwerfen?", "Discard changes?"), tr("Was du hier eingegeben hast, geht verloren.", "What you entered here will be lost."), { discarding = false }, tr("Verwerfen", "Discard"), onClose)
}

// ---------- Fitness ----------

/** Offene Seite im Fitness-Tab: Training, Ernährung oder Gewicht. Der Heute-Tab springt gleich zur richtigen. */
private var fitnessPage by mutableIntStateOf(0)

@Composable
private fun FitnessTab() = Column {
    TabRow(fitnessPage, containerColor = Color.Transparent) {
        listOf(tr("Training", "Workout"), tr("Ernährung", "Nutrition"), tr("Gewicht", "Weight")).forEachIndexed { i, title -> Tab(i == fitnessPage, { fitnessPage = i }, text = { Text(title, maxLines = 1) }) }
    }
    when (fitnessPage) { 0 -> WorkoutPage(); 1 -> NutritionPage(); else -> WeightPage() }
}

/** Mehrere Trainingspläne, jeder mit Montag bis Sonntag. */
@Composable
private fun WorkoutPage() {
    var editing by remember { mutableStateOf<JSONObject?>(null) }
    GroupTab(
        tr("Trainingspläne", "Workout plans"), tr("Plan", "plan"), "plans", "fitness", "plan", tr("Neuer Trainingsplan", "New workout plan"), tr("Noch kein Trainingsplan.", "No workout plan yet."),
        { if (it == 1) tr("einer Übung", "one exercise") else tr("$it Übungen", "$it exercises") },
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
    val name = dayName(day, full = true)
    Column {
        Row(Modifier.padding(start = 16.dp, end = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(name, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
            if (exercises.isEmpty()) Text(tr("Ruhetag", "Rest day"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            IconButton(onAdd) { Icon(Icons.Default.Add, tr("Übung am $name hinzufügen", "Add exercise on $name")) }
        }
        exercises.forEach { e ->
            ListItem(
                headlineContent = { Text(e.getString("exercise")) },
                supportingContent = textOrNull(amounts(e)),
                trailingContent = { DeleteButton("fitness", e.getInt("id")) },
                modifier = Modifier.clickable(onClickLabel = tr("Bearbeiten", "Edit")) { onEdit(e) },
            )
        }
    }
}

/** Ganzzahl-Feld als Text, leer wenn nicht gesetzt. */
private fun intText(e: JSONObject, key: String) = (e.opt(key) as? Number)?.toInt()?.toString() ?: e.optString(key)

/** Werte einer Übung in einer Zeile: „3 × 10 @ 60 kg“, „3 × 60 s“ oder „30 min, 5 km“. */
internal fun amounts(e: JSONObject): String {
    fun text(key: String) = intText(e, key).ifEmpty { null }
    fun decimal(key: String) = e.optDouble(key).takeIf { !it.isNaN() }?.let(::decimalText)
    val sets = text("sets")
    val each = listOfNotNull(text("reps")?.let { if (sets == null) tr("$it Wdh.", "$it reps") else it }, text("seconds")?.let { "$it s" }, text("minutes")?.let { "$it min" }, decimal("km")?.let { "$it km" }).joinToString()
    val amount = if (sets == null) each else if (each.isEmpty()) tr("$sets Sätze", "$sets sets") else "$sets × $each"
    return (amount + (decimal("weight")?.let { " @ $it kg" } ?: "")).trim()
}

/** Gewicht oder Strecke: 60, 62,5, auf Englisch 62.5. Ohne Tausenderpunkt, den das Eingabefeld nicht lesen könnte. */
private fun decimalText(v: Double): String = NumberFormat.getInstance(Language.current.locale).apply { isGroupingUsed = false }.format(v)

/** 100.0 aus dem Dialog ist dasselbe wie 100 aus der Datenbank. */
private fun same(a: Any, b: Any) = if (a is Number && b is Number) a.toDouble() == b.toDouble() else a.toString() == b.toString()

/** Neues Element anlegen oder bestehendes (hat id) ändern; JSONObject.NULL entfernt ein Feld. */
internal fun upsert(kind: String, item: JSONObject, fields: JSONObject): JSONObject {
    val id = item.optInt("id")
    // Nur schreiben, was der Nutzer geändert hat: Der Agent kann den Eintrag bearbeitet haben, während der Dialog offen war
    val changed = JSONObject(fields.toString()).apply { fields.keys().forEach { if (same(fields.get(it), item.opt(it) ?: JSONObject.NULL)) remove(it) } }
    val updated = if (id == 0) null else try { Store.update(kind, id, changed) } catch (_: IllegalArgumentException) {
        Store.update(kind, id, fields) // passt nicht zu dem, was der Agent geändert hat (z. B. Serie endet vor dem Start): dann gilt der Dialog ganz
    }
    // Hat der Agent den Eintrag inzwischen gelöscht, neu anlegen statt die Eingabe zu verwerfen
    return updated ?: Store.add(kind, fields)
}

private fun amountLabel(key: String) = when (key) {
    "sets" -> tr("Sätze", "Sets")
    "reps" -> tr("Wdh.", "Reps")
    "weight" -> "kg"
    "seconds" -> tr("Sekunden", "Seconds")
    "minutes" -> tr("Minuten", "Minutes")
    else -> key
}

@Composable
private fun FitnessDialog(item: JSONObject, onDismiss: () -> Unit) {
    watch("exercises") // eigene Übungen kann auch der Agent ändern
    val before = item.optString("exercise")
    var exercise by remember { mutableStateOf(before.ifBlank { Store.exercises().first { it.id == 0 }.name }) }
    var menu by remember { mutableStateOf(false) }
    var defining by remember { mutableStateOf<Exercise?>(null) }
    var day by remember { mutableStateOf(item.optString("day").ifBlank { Store.DAYS[0] }) }
    val values = remember {
        mutableStateMapOf<String, String>().apply {
            for (k in Store.AMOUNTS) put(k, if (k == "weight" || k == "km") item.optDouble(k).takeIf { !it.isNaN() }?.let(::decimalText).orEmpty() else intText(item, k))
            if (!item.has("id")) { put("sets", "3"); put("reps", "10") }
        }
    }
    val known = Store.exercise(exercise)
    val needs = known?.needs ?: FREE
    // Was schon eingetragen ist, bleibt sichtbar, auch wenn die Übung es nicht (mehr) braucht
    val shown = Store.AMOUNTS.filter { it in needs || exercise == before && item.has(it) }
    fun value(key: String): Number? = values.getValue(key).let { t ->
        when (key) {
            "weight" -> number(t, min = -100_000.0) // negativ: Übungen mit Unterstützung
            "km" -> number(t)
            else -> t.trim().toIntOrNull()?.takeIf { it >= 0 }
        }
    }
    fun ok(key: String) = values.getValue(key).isBlank() || value(key) != null
    EditDialog(if (item.has("id")) tr("Übung bearbeiten", "Edit exercise") else tr("Übung hinzufügen", "Add exercise"), shown.all(::ok), onDismiss, {
        val fields = JSONObject().put("plan", item.getInt("plan")).put("exercise", exercise).put("day", day)
        for (k in Store.AMOUNTS) fields.put(k, value(k).takeIf { _ -> k in shown } ?: JSONObject.NULL)
        upsert("fitness", item, fields)
    }) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.weight(1f, fill = false)) {
                OutlinedButton({ menu = true }) { Text(exercise, Modifier.weight(1f, fill = false)); Icon(Icons.Default.ArrowDropDown, tr("Übung wählen", "Choose exercise")) }
                DropdownMenu(menu, { menu = false }) {
                    DropdownMenuItem({ Text(tr("Neue Übung", "New exercise")) }, { menu = false; defining = Exercise("", FREE) }, leadingIcon = { Icon(Icons.Default.Add, null) })
                    HorizontalDivider()
                    Store.exercises().forEach { DropdownMenuItem({ Text(it.name) }, { exercise = it.name; menu = false }) }
                }
            }
            // Auch für freie Namen aus älteren Versionen: So wird eine eigene Übung daraus
            if (known?.id != 0) IconButton({ defining = known ?: Exercise(exercise, FREE) }) { Icon(Icons.Default.Edit, tr("Übung anpassen", "Customise exercise")) }
        }
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            Store.DAYS.forEach { FilterChip(day == it, { day = it }, { Text(dayName(it)) }) }
        }
        shown.chunked(3).forEach { row ->
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                row.forEach { k ->
                    OutlinedTextField(values.getValue(k), { values[k] = it }, Modifier.weight(1f), label = { Text(amountLabel(k), maxLines = 1) }, isError = !ok(k), singleLine = true,
                        keyboardOptions = KeyboardOptions(keyboardType = if (k == "weight" || k == "km") KeyboardType.Decimal else KeyboardType.Number))
                }
            }
        }
    }
    defining?.let { e -> ExerciseDialog(e, { defining = null }) { exercise = it } }
}

/** Was eine Übung braucht, solange niemand etwas anderes festgelegt hat. */
private val FREE = listOf("sets", "reps", "weight")

/** Eigene Übung anlegen oder ändern: Name und welche Felder sie im Plan hat. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ExerciseDialog(e: Exercise, onDismiss: () -> Unit, onSaved: (String) -> Unit) {
    var name by remember { mutableStateOf(e.name) }
    var needs by remember { mutableStateOf(e.needs) }
    val taken = Store.exercise(name).let { it != null && (it.id == 0 || it.id != e.id) }
    EditDialog(if (e.id == 0) tr("Neue Übung", "New exercise") else tr("Übung anpassen", "Customise exercise"), name.isNotBlank() && !taken, onDismiss, {
        val before = if (e.id == 0) JSONObject() else JSONObject().put("id", e.id).put("name", e.name).put("needs", JSONArray(e.needs))
        upsert("exercises", before, JSONObject().put("name", name.trim()).put("needs", JSONArray(Store.AMOUNTS.filter { it in needs })))
        onSaved(name.trim())
    }) {
        OutlinedTextField(name, { name = it.take(200) }, label = { Text("Name") }, singleLine = true, isError = taken, supportingText = if (taken) ({ Text(tr("Diese Übung gibt es schon", "This exercise already exists")) }) else null)
        Text(tr("Das trägst du bei ihr ein:", "What you enter for it:"))
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Store.AMOUNTS.forEach { k -> FilterChip(k in needs, { needs = if (k in needs) needs - k else needs + k }, { Text(amountLabel(k)) }) }
        }
        if (e.id != 0) TextButton({ onDismiss(); delete(tr("Übung gelöscht", "Exercise deleted")) { Store.remove("exercises", e.id) } }) { Text(tr("Übung löschen", "Delete exercise")) }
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
            due.isEmpty() -> tr("Ohne Datum", "No date")
            due < today.toString() -> tr("Überfällig", "Overdue")
            due == today.toString() -> tr("Heute fällig", "Due today")
            else -> tr("Demnächst", "Upcoming")
        }
    }
    val lists = watch("lists")
    val shopping = watch("shopping").filter { !it.optBoolean("done") }.groupingBy { it.optInt("list") }.eachCount()
    val exercises = watch("fitness").let { all ->
        val plan = selectedGroup(ctx, "plans", "plan")?.getInt("id")
        all.filter { it.optInt("plan") == plan && it.getString("day") == Store.DAYS[today.dayOfWeek.value - 1] }
    }
    val food = onDay(watch("food"), today)
    val aim = watch("goals").firstOrNull()?.optDouble("kcal")?.takeIf { it > 0 }

    Column {
        Header(today.format(dateFormat("EEEE, d. MMMM", "EEEE, d MMMM"))) {
            IconButton({ task = JSONObject() }) { Icon(Icons.Default.Add, tr("Aufgabe hinzufügen", "Add task")) }
            SettingsMenu()
        }
        MutedHint()
        LazyColumn(contentPadding = PaddingValues(bottom = 16.dp)) {
            item { Section(tr("Termine", "Events")) }
            if (events.isEmpty()) item { Hint(tr("Heute keine Termine.", "No events today.")) }
            items(events, key = { "e${it.second.getInt("id")}" }) { (at, e) -> EventRow(at, e) { event = e } }
            item { Section(tr("Aufgaben", "Tasks")) }
            if (todo.isEmpty()) item { Hint(tr("Keine offenen Aufgaben. Tippe oben auf +.", "No open tasks. Tap + at the top.")) }
            groups.forEach { (name, tasks) ->
                item { Text(name, Modifier.padding(start = 16.dp, top = 6.dp), style = MaterialTheme.typography.labelLarge, color = if (name == tr("Überfällig", "Overdue")) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant) }
                items(tasks, key = { "t${it.getInt("id")}" }) { TaskRow(it) { task = it } }
            }
            if (done.isNotEmpty()) {
                item {
                    Row(Modifier.padding(horizontal = 4.dp)) {
                        TextButton({ showDone = !showDone }) { Text(if (showDone) tr("Erledigte ausblenden", "Hide completed") else tr("Erledigte zeigen (${done.size})", "Show completed (${done.size})")) }
                        if (showDone) TextButton({ delete(tr("Erledigte gelöscht", "Completed tasks deleted")) { Store.removeAll("tasks", done.map { it.getInt("id") }) } }) { Text(tr("Erledigte löschen", "Delete completed")) }
                    }
                }
                if (showDone) items(done, key = { "t${it.getInt("id")}" }) { TaskRow(it) { task = it } }
            }
            if (exercises.isNotEmpty()) {
                item { Section(tr("Training", "Workout")) }
                item { LinkRow(if (exercises.size == 1) tr("Eine Übung", "One exercise") else tr("${exercises.size} Übungen", "${exercises.size} exercises"), exercises.joinToString { it.getString("exercise") }) { fitnessPage = 0; open(4) } }
            }
            if (food.isNotEmpty() || aim != null) {
                item { Section(tr("Ernährung", "Nutrition")) }
                item {
                    val sum = totals(food)
                    val kcal = sum.getValue("kcal")
                    LinkRow(num(kcal) + if (aim == null) " kcal" else tr(" von ${num(aim)} kcal, ", " of ${num(aim)} kcal, ") + left(aim - kcal, "kcal"), macros(JSONObject(sum))) { fitnessPage = 1; open(4) }
                }
            }
            if (shopping.isNotEmpty()) {
                item { Section(tr("Einkauf", "Shopping")) }
                items(lists.filter { it.getInt("id") in shopping }, key = { "l${it.getInt("id")}" }) { l ->
                    LinkRow(l.getString("name"), "${shopping[l.getInt("id")]} " + tr("offen", "open")) {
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
internal fun Section(title: String) =
    Text(title, Modifier.padding(start = 16.dp, top = 16.dp, bottom = 2.dp), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)

@Composable
internal fun Hint(text: String) = Text(text, Modifier.padding(horizontal = 16.dp, vertical = 4.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)

@Composable
private fun LinkRow(title: String, detail: String, onClick: () -> Unit) = ListItem(
    headlineContent = { Text(title) },
    supportingContent = { Text(detail, maxLines = 2, overflow = TextOverflow.Ellipsis) },
    trailingContent = { Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, null) },
    modifier = Modifier.clickable(onClickLabel = tr("Öffnen", "Open"), onClick = onClick),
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
        modifier = Modifier.clickable(onClickLabel = tr("Bearbeiten", "Edit"), onClick = onEdit),
    )
}

/** Eine wiederkehrende Aufgabe springt beim Abhaken nur weiter. Damit ein Fehltipp nicht unbemerkt bleibt, sagt die App das. */
private fun check(id: Int, done: Boolean) {
    val changes = mutableListOf<Change>()
    val t = Store.record(changes) { Store.update("tasks", id, JSONObject().put("done", done)) } ?: return
    if (done && !t.optBoolean("done")) deleted = LocalDate.parse(t.getString("due")).format(DAY).let { tr("Erledigt, wieder am $it", "Done, due again on $it") } to changes
}

/** Warnt, wenn eine Erinnerung um [at] nicht mehr kommt. */
@Composable
private fun PastHint(at: LocalDateTime?) {
    if (at?.isBefore(LocalDateTime.now()) == true) Text(tr("Dieser Zeitpunkt ist schon vorbei, es kommt keine Erinnerung.", "This time has already passed, there will be no reminder."), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
}

@Composable
private fun TaskDialog(item: JSONObject, onDismiss: () -> Unit) {
    var title by rememberSaveable { mutableStateOf(item.optString("title")) }
    var due by rememberSaveable { mutableStateOf(if (item.has("due")) LocalDate.parse(item.getString("due")) else null) }
    var remind by rememberSaveable { mutableStateOf(if (item.has("remind_at")) LocalDateTime.parse(item.getString("remind_at")) else null) }
    var repeat by rememberSaveable { mutableStateOf(Repeat.of(item)) }
    var note by rememberSaveable { mutableStateOf(item.optString("note")) }
    EditDialog(if (item.has("id")) tr("Aufgabe bearbeiten", "Edit task") else tr("Neue Aufgabe", "New task"), title.isNotBlank(), onDismiss, {
        upsert("tasks", item, JSONObject().put("title", title.trim()).put("due", due?.toString() ?: JSONObject.NULL)
            .put("remind_at", remind?.toString() ?: JSONObject.NULL).put("repeat", repeat?.key ?: JSONObject.NULL).put("note", note.trim().ifBlank { JSONObject.NULL }))
    }) {
        OutlinedTextField(title, { title = it }, Modifier.fillMaxWidth(), label = { Text(tr("Aufgabe", "Task")) }, singleLine = true)
        DateField(tr("Fällig am", "Due on"), due, Modifier.fillMaxWidth(), { due = null; repeat = null }) { due = it }
        RepeatField(repeat) { repeat = it; if (it != null && due == null) due = remind?.toLocalDate() ?: LocalDate.now() } // ohne Tag keine Wiederholung
        if (repeat != null) Text(tr("Nach dem Abhaken kommt die Aufgabe zum nächsten Termin wieder.", "Once ticked off, the task comes back on its next date."), style = MaterialTheme.typography.bodySmall)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            DateField(tr("Erinnerung", "Reminder"), remind?.toLocalDate(), Modifier.weight(3f), { remind = null }, due) { remind = it.atTime(remind?.toLocalTime() ?: LocalTime.of(9, 0)) }
            remind?.let { r -> TimeField(tr("Uhrzeit", "Time"), r.toLocalTime(), Modifier.weight(2f)) { remind = r.toLocalDate().atTime(it) } }
        }
        if (!item.optBoolean("done")) PastHint(remind)
        OutlinedTextField(note, { note = it }, Modifier.fillMaxWidth(), label = { Text(tr("Notiz", "Note")) })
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
        Header(tr("Kalender", "Calendar")) {
            IconButton({ editing = JSONObject().put("start", "${day}T09:00").put("remind_min", 15) }) { Icon(Icons.Default.Add, tr("Termin hinzufügen", "Add event")) }
            SettingsMenu()
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            IconButton({ month = month.minusMonths(1) }) { Icon(Icons.AutoMirrored.Filled.KeyboardArrowLeft, tr("Voriger Monat", "Previous month")) }
            Text(month.format(dateFormat("LLLL yyyy")), Modifier.weight(1f), textAlign = TextAlign.Center, style = MaterialTheme.typography.titleMedium)
            TextButton({ day = LocalDate.now(); month = YearMonth.now() }) { Text(tr("Heute", "Today")) }
            IconButton({ month = month.plusMonths(1) }) { Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, tr("Nächster Monat", "Next month")) }
        }
        Row { Store.DAYS.forEach { Text(dayName(it), Modifier.weight(1f), textAlign = TextAlign.Center, style = MaterialTheme.typography.labelSmall) } }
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
                                .semantics { if (date in busyDays) stateDescription = tr("mit Terminen", "has events") },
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
        Section(day.format(dateFormat("EEEE, d. MMMM", "EEEE, d MMMM")))
        MutedHint()
        val dayEvents = agenda(events, day, day)
        if (dayEvents.isEmpty()) Hint(tr("Keine Termine.", "No events."))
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
        Text(tr("Benachrichtigungen sind aus, Erinnerungen kommen nicht an. Hier erlauben.", "Notifications are off, reminders will not arrive. Allow them here."), color = MaterialTheme.colorScheme.error)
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
            Text(at.format(CLOCK) + (if (repeat != null) "  ↻ ${repeat.title}" else "") + if (e.has("remind_min")) "  🔔 ${e.getInt("remind_min")} min " + tr("vorher", "before") else "")
        },
        supportingContent = textOrNull(e.optString("note")),
        trailingContent = { if (repeat == null) DeleteButton("calendar", id) else IconButton({ deleting = true }) { Icon(Icons.Default.Delete, tr("Löschen", "Delete")) } },
        modifier = Modifier.clickable(onClickLabel = tr("Bearbeiten", "Edit"), onClick = onEdit),
    )
    if (deleting) AlertDialog(
        onDismissRequest = { deleting = false },
        title = { Text(tr("Termin löschen?", "Delete event?")) },
        text = { Text(tr("„${e.getString("title")}“ wiederholt sich. Nur den Termin am ${at.format(DAY)} löschen oder alle?", "“${e.getString("title")}” repeats. Delete only the event on ${at.format(DAY)} or all of them?")) },
        confirmButton = { TextButton({ deleting = false; delete(tr("Ein Termin gelöscht", "One event deleted")) { skipOccurrence(e, at.toLocalDate()) } }) { Text(tr("Nur diesen", "Only this one")) } },
        dismissButton = { TextButton({ deleting = false; delete(tr("Alle Wiederholungen gelöscht", "All repetitions deleted")) { Store.remove("calendar", id) } }) { Text(tr("Alle", "All")) } },
    )
}

private val CLOCK = DateTimeFormatter.ofPattern("HH:mm")
internal val DAY get() = dateFormat("EE, d. MMM yyyy", "EE, d MMM yyyy")

/** Feld, das beim Antippen eine Auswahl öffnet. [onClear] null: Wert ist Pflicht. */
@Composable
private fun PickField(label: String, value: String?, onClear: (() -> Unit)?, modifier: Modifier = Modifier, onClick: () -> Unit) = OutlinedCard(onClick, modifier) {
    Row(Modifier.heightIn(min = 56.dp).padding(start = 16.dp), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f).padding(vertical = 8.dp)) {
            Text(label, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(value ?: "–")
        }
        if (value != null && onClear != null) IconButton(onClear) { Icon(Icons.Default.Close, tr("$label entfernen", "Clear “$label”")) }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun DateField(label: String, date: LocalDate?, modifier: Modifier = Modifier, onClear: (() -> Unit)? = null, suggested: LocalDate? = null, onPick: (LocalDate) -> Unit) {
    var open by remember { mutableStateOf(false) }
    PickField(label, date?.format(DAY), onClear, modifier) { open = true }
    if (!open) return
    // Der Kalender rechnet in UTC und kann nur 1900 bis 2100
    val shown = (date ?: suggested ?: LocalDate.now()).coerceIn(LocalDate.of(1900, 1, 1), LocalDate.of(2100, 12, 31))
    val state = rememberDatePickerState(shown.atStartOfDay(ZoneOffset.UTC).toInstant().toEpochMilli())
    DatePickerDialog(
        onDismissRequest = { open = false },
        confirmButton = { TextButton({ open = false; state.selectedDateMillis?.let { onPick(Instant.ofEpochMilli(it).atZone(ZoneOffset.UTC).toLocalDate()) } }) { Text("OK") } },
        dismissButton = { TextButton({ open = false }) { Text(tr("Abbrechen", "Cancel")) } },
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
        dismissButton = { TextButton({ open = false }) { Text(tr("Abbrechen", "Cancel")) } },
    )
}

@Composable
private fun RepeatField(repeat: Repeat?, onPick: (Repeat?) -> Unit) = Box {
    var menu by remember { mutableStateOf(false) }
    PickField(tr("Wiederholung", "Repeat"), repeat?.title ?: tr("Nie", "Never"), null, Modifier.fillMaxWidth()) { menu = true }
    DropdownMenu(menu, { menu = false }) {
        (listOf(null) + Repeat.entries).forEach { DropdownMenuItem({ Text(it?.title ?: tr("Nie", "Never")) }, { onPick(it); menu = false }) }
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
    EditDialog(if (item.has("id")) tr("Termin bearbeiten", "Edit event") else tr("Neuer Termin", "New event"), title.isNotBlank() && endOk && remindOk, onDismiss, {
        upsert("calendar", item, fields.put("title", title.trim())
            .put("remind_min", remind.toIntOrNull() ?: JSONObject.NULL)
            .put("note", note.trim().ifBlank { JSONObject.NULL }))
    }) {
        if (item.has("id") && Repeat.of(item) != null) Text(tr("Änderungen gelten für alle Wiederholungen.", "Changes apply to all repetitions."))
        OutlinedTextField(title, { title = it }, Modifier.fillMaxWidth(), label = { Text(tr("Titel", "Title")) }, singleLine = true)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            DateField(if (repeat == null) tr("Datum", "Date") else tr("Erster Termin", "First event"), date, Modifier.weight(3f)) { date = it }
            TimeField(tr("Uhrzeit", "Time"), time, Modifier.weight(2f)) { time = it }
        }
        RepeatField(repeat) { repeat = it }
        if (repeat != null) DateField(tr("Letzter Tag", "Last day"), until, Modifier.fillMaxWidth(), { until = null }, date) { until = it }
        if (!endOk) Text(tr("Bis zu diesem Tag findet kein Termin statt.", "No event takes place up to this day."), color = MaterialTheme.colorScheme.error)
        OutlinedTextField(remind, { remind = it }, label = { Text(tr("Erinnerung, Minuten vorher (leer = keine)", "Reminder, minutes before (empty = none)")) }, isError = !remindOk, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), singleLine = true)
        if (repeat == null) PastHint(remind.toIntOrNull()?.let { date.atTime(time).minusMinutes(it.toLong()) })
        OutlinedTextField(note, { note = it }, label = { Text(tr("Notiz", "Note")) })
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
    val day = editedAt(n)?.toLocalDate() ?: return tr("Älter", "Older")
    val today = LocalDate.now()
    return when {
        day >= today -> tr("Heute", "Today")
        day >= today.minusDays(6) -> tr("Letzte 7 Tage", "Last 7 days")
        else -> tr("Älter", "Older")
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
        Header(tr("Notizen", "Notes")) {
            IconButton({ onOpen(JSONObject()) }) { Icon(Icons.Default.Add, tr("Notiz hinzufügen", "Add note")) }
            SettingsMenu()
        }
        if (all.isNotEmpty() || query.isNotEmpty()) OutlinedTextField(
            query, onQuery, Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 4.dp), placeholder = { Text(tr("Notizen durchsuchen", "Search notes")) }, singleLine = true,
            leadingIcon = { Icon(Icons.Default.Search, null) },
            trailingIcon = if (query.isEmpty()) null else { { IconButton({ onQuery("") }) { Icon(Icons.Default.Close, tr("Suche leeren", "Clear search")) } } },
        )
        if (groups.isEmpty()) Text(if (all.isEmpty()) tr("Noch keine Notizen. Tippe oben auf +.", "No notes yet. Tap + at the top.") else tr("Keine Notiz gefunden.", "No note found."), Modifier.padding(16.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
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
            Toast.makeText(ctx, tr("Notiz nicht gespeichert: ${e.message}", "Note not saved: ${e.message}"), Toast.LENGTH_LONG).show()
            false
        }
    }
    val close = { if (save()) onClose() }
    BackHandler(onBack = close)
    LifecycleEventEffect(Lifecycle.Event.ON_STOP) { save() }
    DisposableEffect(Unit) { onDispose { save() } }
    val focus = remember { FocusRequester() }
    LaunchedEffect(Unit) { if (!note.has("id")) focus.requestFocus() }

    if (deleting) Confirm(tr("Notiz löschen?", "Delete note?"), title.ifBlank { text }.trim().lineSequence().first().take(60).let { tr("„$it“ wird gelöscht.", "“$it” will be deleted.") }, { deleting = false }) {
        save() // „Rückgängig“ soll auch die letzten Änderungen zurückbringen
        gone = true
        delete(tr("Notiz gelöscht", "Note deleted")) { Store.remove("notes", saved.getInt("id")) }
        onClose()
    }

    val clear = Color.Transparent
    val plain = TextFieldDefaults.colors(
        focusedContainerColor = clear, unfocusedContainerColor = clear, focusedIndicatorColor = clear, unfocusedIndicatorColor = clear,
    )
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(4.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(close) { Icon(Icons.AutoMirrored.Filled.ArrowBack, tr("Speichern und zurück", "Save and go back")) }
            Spacer(Modifier.weight(1f))
            if (saved.has("id")) IconButton({ deleting = true }) { Icon(Icons.Default.Delete, tr("Löschen", "Delete")) }
            TextButton(close) { Text(tr("Fertig", "Done")) }
        }
        Card(
            Modifier.fillMaxWidth().weight(1f).padding(start = 12.dp, end = 12.dp, bottom = 12.dp),
            shape = MaterialTheme.shapes.extraLarge, colors = noteCardColors(note), elevation = CardDefaults.cardElevation(4.dp),
        ) {
            TextField(
                title, { title = it }, Modifier.fillMaxWidth().padding(start = 4.dp, end = 4.dp, top = 8.dp), colors = plain,
                textStyle = MaterialTheme.typography.headlineSmall.copy(fontWeight = FontWeight.SemiBold),
                placeholder = { Text(tr("Titel", "Title"), style = MaterialTheme.typography.headlineSmall) },
            )
            HorizontalDivider(Modifier.padding(horizontal = 20.dp), color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.12f))
            TextField(
                text, { if (it.length <= 250_000 || it.length < text.length) text = it }, Modifier.fillMaxWidth().weight(1f).padding(horizontal = 4.dp).focusRequester(focus), colors = plain,
                textStyle = MaterialTheme.typography.bodyLarge.copy(lineHeight = 26.sp), placeholder = { Text(tr("Schreib etwas …", "Write something …")) },
            )
            editedLabel(saved)?.let {
                Text(tr("Bearbeitet: $it", "Edited: $it"), Modifier.padding(start = 20.dp, bottom = 14.dp), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}
