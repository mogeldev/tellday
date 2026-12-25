package app.planer

import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowLeft
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.vectorResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import com.google.zxing.client.android.Intents
import com.journeyapps.barcodescanner.ScanContract
import com.journeyapps.barcodescanner.ScanOptions
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.text.NumberFormat
import java.time.LocalDate
import java.time.LocalTime
import java.time.temporal.ChronoUnit
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.log10
import kotlin.math.pow

/** Zahl in der Sprache der App, mit Tausenderpunkt und höchstens [digits] Nachkommastellen. */
internal fun num(v: Double, digits: Int = 0): String = NumberFormat.getInstance(Language.current.locale).apply { maximumFractionDigits = digits }.format(v)

/** Eingetippte Zahl, mit Komma oder Punkt; null: keine oder keine mögliche. „2.000“ sind auf Deutsch zweitausend, so zeigt die App es selbst an. */
internal fun number(text: String, max: Double = 100_000.0, min: Double = 0.0): Double? {
    val group = tr(".", ",")
    val t = text.trim().let { if (Regex("""-?[1-9]\d{0,2}(\$group\d{3})+([.,]\d+)?""").matches(it)) it.replace(Regex("""\$group(?=\d{3}(\D|$))"""), "") else it }
    return t.replace(',', '.').toDoubleOrNull()?.takeIf { it in min..max }
}

/** Zahl fürs Eingabefeld: ohne Tausenderpunkt, den [number] nicht lesen könnte. */
private fun input(v: Double?, digits: Int = 1): String = v?.let { NumberFormat.getInstance(Language.current.locale).apply { isGroupingUsed = false; maximumFractionDigits = digits }.format(it) }.orEmpty()

private fun JSONObject.double(key: String) = optDouble(key).takeUnless(Double::isNaN)

@Composable
private fun NumberField(value: String, label: String, modifier: Modifier = Modifier, ok: Boolean = value.isBlank() || number(value) != null, onChange: (String) -> Unit) =
    OutlinedTextField(value, onChange, modifier, label = { Text(label, maxLines = 1, overflow = TextOverflow.Ellipsis) }, isError = !ok, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal), singleLine = true)

// ---------- Ernährung ----------

/** Ernährungstagebuch: ein Tag mit seinen Mahlzeiten, dazu die Suche nach Lebensmitteln. */
@Composable
internal fun NutritionPage() {
    var day by rememberSaveable { mutableStateOf(LocalDate.now()) }
    var seen by rememberSaveable { mutableStateOf(LocalDate.now()) }
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) { // am nächsten Tag wieder mit heute anfangen, sonst landet das Frühstück auf gestern
        val now = LocalDate.now()
        if (now != seen) { seen = now; day = now }
    }
    LaunchedEffect(Unit) { // offen über Mitternacht: Wer heute ansah, sieht wieder heute
        while (true) {
            delay(60_000 - System.currentTimeMillis() % 60_000)
            val now = LocalDate.now()
            if (now != seen) { if (day == seen) day = now; seen = now }
        }
    }
    var adding by rememberSaveable { mutableStateOf<Meal?>(null) }
    var editing by rememberSaveable(stateSaver = ITEM) { mutableStateOf<JSONObject?>(null) }
    var portion by rememberSaveable { mutableStateOf<Double?>(null) }
    var goals by remember { mutableStateOf(false) }
    val all = watch("food")
    val goal = watch("goals").firstOrNull() ?: JSONObject()

    val meal = adding
    if (meal != null) FoodPicker(meal, all, { adding = null }) { item, size -> portion = size; editing = item.put("date", "$day").put("meal", meal.key) }
    else Column {
        Header(tr("Ernährung", "Nutrition")) {
            IconButton({ adding = Meal.at(LocalTime.now()) }) { Icon(Icons.Default.Add, tr("Essen hinzufügen", "Add food")) }
            SettingsMenu()
        }
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            IconButton({ day = day.minusDays(1) }) { Icon(Icons.AutoMirrored.Filled.KeyboardArrowLeft, tr("Voriger Tag", "Previous day")) }
            Text(if (day == LocalDate.now()) tr("Heute", "Today") else day.format(DAY), Modifier.weight(1f).clickable(onClickLabel = tr("Zu heute", "Go to today")) { day = LocalDate.now() }.padding(vertical = 8.dp), textAlign = TextAlign.Center, style = MaterialTheme.typography.titleMedium)
            IconButton({ day = day.plusDays(1) }) { Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, tr("Nächster Tag", "Next day")) }
        }
        val food = onDay(all, day)
        LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 16.dp)) {
            item { Summary(totals(food), goal) { goals = true } }
            Meal.entries.forEach { m ->
                val eaten = food.filter { (Meal.of(it) ?: Meal.SNACK) == m }
                item(key = m.key) {
                    Row(Modifier.padding(start = 16.dp, end = 4.dp, top = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text(m.title, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
                        if (eaten.isNotEmpty()) Text("${num(totals(eaten).getValue("kcal"))} kcal", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        IconButton({ adding = m }) { Icon(Icons.Default.Add, tr("${m.title}: Essen hinzufügen", "${m.title}: add food")) }
                    }
                }
                items(eaten, key = { it.getInt("id") }) { e ->
                    ListItem(
                        headlineContent = { Text(e.getString("name")) },
                        supportingContent = { Text(listOfNotNull(amountText(e), "${num(e.optDouble("kcal"))} kcal", macros(e).ifEmpty { null }).joinToString(" · ")) },
                        trailingContent = { DeleteButton("food", e.getInt("id")) },
                        modifier = Modifier.clickable(onClickLabel = tr("Bearbeiten", "Edit")) { portion = null; editing = e },
                    )
                }
            }
        }
    }
    editing?.let { key(it.toString()) { FoodDialog(it, portion, { editing = null }) { adding = null } } }
    if (goals) GoalsDialog(goal) { goals = false }
}

private fun amountText(e: JSONObject) = e.double("amount")?.let { "${num(it, 1)} ${e.optString("unit").ifEmpty { "g" }}" }

/** „E 12 g · K 30 g · F 5 g“, nur was bekannt ist. */
internal fun macros(e: JSONObject) = listOf(tr("E", "P") to "protein", tr("K", "C") to "carbs", "F" to "fat").mapNotNull { (short, k) -> e.double(k)?.let { "$short ${num(it)} g" } }.joinToString(" · ")

/** Was der Tag bisher gebracht hat, mit Balken, wo es ein Ziel gibt. */
@Composable
private fun Summary(sum: Map<String, Double>, goal: JSONObject, onGoals: () -> Unit) = OutlinedCard(onGoals, Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp)) {
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        val kcal = sum.getValue("kcal")
        val aim = goal.double("kcal")?.takeIf { it > 0 }
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(verticalAlignment = Alignment.Bottom) {
                Text(num(kcal), style = MaterialTheme.typography.headlineLarge)
                Text(if (aim == null) " kcal" else tr(" von ${num(aim)} kcal", " of ${num(aim)} kcal"), Modifier.padding(bottom = 4.dp), color = quiet)
            }
            if (aim != null) {
                Bar(kcal / aim)
                Text(left(aim - kcal, "kcal"), color = quiet)
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            NUTRIENTS.drop(1).forEach { k ->
                val max = goal.double(k)?.takeIf { it > 0 }
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(nutrientTitle(k), style = MaterialTheme.typography.labelMedium, color = quiet, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Text(num(sum.getValue(k)) + (if (max == null) "" else " / ${num(max)}") + " g", style = MaterialTheme.typography.bodyMedium)
                    if (max != null) Bar(sum.getValue(k) / max)
                }
            }
        }
        if (NUTRIENTS.none { (goal.double(it) ?: 0.0) > 0 }) Text(tr("Antippen, um Tagesziele festzulegen", "Tap to set daily goals"), style = MaterialTheme.typography.bodySmall, color = quiet)
    }
}

internal fun left(rest: Double, unit: String) = if (rest >= 0) tr("noch ${num(rest)} $unit", "${num(rest)} $unit left") else tr("${num(-rest)} $unit darüber", "${num(-rest)} $unit over")

@Composable
private fun Bar(part: Double) = LinearProgressIndicator({ part.toFloat().coerceIn(0f, 1f) }, Modifier.fillMaxWidth(), gapSize = 0.dp, drawStopIndicator = {})

/** Lebensmittel für [meal] suchen: zuletzt Gegessenes, Open Food Facts, Strichcode oder von Hand. [onPick] bekommt den Eintrag und die Portion laut Packung. */
@Composable
private fun FoodPicker(meal: Meal, eaten: List<JSONObject>, onClose: () -> Unit, onPick: (JSONObject, Double?) -> Unit) {
    val ctx = LocalContext.current
    var query by rememberSaveable { mutableStateOf("") }
    var count by remember { mutableIntStateOf(0) }
    var asked by remember { mutableStateOf<Pair<String, Int>?>(null) } // Suchtext und laufende Nummer: Dieselbe Suche noch einmal soll wieder fragen
    var hits by remember { mutableStateOf<List<Product>?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    var searching by remember { mutableStateOf(false) }
    /** Auch eine noch laufende Suche ist damit erledigt: Ihr Produkt darf den offenen Dialog nicht austauschen. */
    fun choose(item: JSONObject, portion: Double?) { asked = null; searching = false; onPick(item, portion) }
    fun pick(p: Product) = choose(p.entry(p.portion ?: 100.0).apply { if (p.code.isNotEmpty()) put("code", p.code) }, p.portion)
    fun search(text: String) { if (text.isNotBlank()) asked = text.trim() to ++count }
    LaunchedEffect(asked) {
        val mine = asked ?: return@LaunchedEffect
        val text = mine.first
        searching = true; hits = null; error = null
        try {
            val found = withContext(Dispatchers.IO) { FoodFacts.search(text) }
            hits = found
            if (FoodFacts.BARCODE.matches(text)) found.singleOrNull()?.let(::pick) // der Strichcode meint genau dieses
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            error = tr("Suche fehlgeschlagen: ${e.message ?: "keine Verbindung"}", "Search failed: ${e.message ?: "no connection"}")
        } finally { if (asked == mine) searching = false } // Abgebrochen kommt es erst hier an, wenn schon die nächste läuft
    }
    val scan = rememberLauncherForActivityResult(ScanContract()) { r ->
        if (r.contents != null) { query = r.contents; search(r.contents) }
        else if (r.originalIntent?.hasExtra(Intents.Scan.MISSING_CAMERA_PERMISSION) == true) Toast.makeText(ctx, tr("Ohne Kamera-Berechtigung lässt sich kein Strichcode scannen", "Barcodes cannot be scanned without camera permission"), Toast.LENGTH_LONG).show()
    }
    BackHandler(onBack = onClose)
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(4.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClose) { Icon(Icons.AutoMirrored.Filled.ArrowBack, tr("Zurück", "Back")) }
            Text(meal.title, style = MaterialTheme.typography.titleLarge)
        }
        Row(Modifier.padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(
                query, { query = it; hits = null; error = null; asked = null; searching = false }, Modifier.weight(1f), placeholder = { Text(tr("Lebensmittel oder Marke", "Food or brand"), maxLines = 1, overflow = TextOverflow.Ellipsis) }, singleLine = true,
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search), keyboardActions = KeyboardActions { search(query) },
                trailingIcon = { IconButton({ search(query) }, enabled = query.isNotBlank()) { Icon(Icons.Default.Search, tr("Suchen", "Search")) } },
            )
            IconButton({
                scan.launch(ScanOptions().setDesiredBarcodeFormats(ScanOptions.EAN_13, ScanOptions.EAN_8, ScanOptions.UPC_A).setBeepEnabled(false).setOrientationLocked(false).setPrompt(tr("Strichcode ins Bild halten", "Point the camera at the barcode")))
            }) { Icon(ImageVector.vectorResource(R.drawable.ic_barcode), tr("Strichcode scannen", "Scan barcode")) }
        }
        if (searching) LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 4.dp))
        LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 16.dp)) {
            error?.let { item { Text(it, Modifier.padding(16.dp), color = MaterialTheme.colorScheme.error) } }
            item {
                ListItem(
                    headlineContent = { Text(if (query.isBlank() || FoodFacts.BARCODE.matches(query.trim())) tr("Von Hand eintragen", "Enter by hand") else tr("„${query.trim()}“ von Hand eintragen", "Enter “${query.trim()}” by hand")) },
                    leadingContent = { Icon(Icons.Default.Edit, null) },
                    modifier = Modifier.clickable { choose(JSONObject().put("name", query.trim().takeUnless(FoodFacts.BARCODE::matches).orEmpty()), null) },
                )
            }
            val found = hits
            if (found != null) {
                if (found.isEmpty()) item { Hint(tr("Nichts gefunden. Trag es von Hand ein oder versuch es mit einem anderen Wort.", "Nothing found. Enter it by hand or try a different word.")) }
                items(found) { p -> FoodRow(p.title, NUTRIENTS.mapNotNull { k -> p.per100[k]?.let { k to it } }.toMap(), tr("je 100 ${p.unit}", "per 100 ${p.unit}")) { pick(p) } }
            }
            val recent = if (found == null) recentFood(eaten, query).take(30) else emptyList()
            if (recent.isNotEmpty()) {
                item { Section(tr("Zuletzt gegessen", "Eaten recently")) }
                items(recent) { e -> FoodRow(e.getString("name"), NUTRIENTS.mapNotNull { k -> e.double(k)?.let { k to it } }.toMap(), amountText(e)) { choose(JSONObject(e.toString()).apply { remove("id") }, null) } }
            }
            item { Text(tr("Produktdaten: Open Food Facts (ODbL), von Freiwilligen eingetragen. Vergleiche sie im Zweifel mit der Packung.", "Product data: Open Food Facts (ODbL), entered by volunteers. If in doubt, compare it with the packaging."), Modifier.padding(16.dp), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }
    }
}

@Composable
private fun FoodRow(name: String, values: Map<String, Double>, amount: String?, onClick: () -> Unit) = ListItem(
    headlineContent = { Text(name, maxLines = 2, overflow = TextOverflow.Ellipsis) },
    supportingContent = { Text(listOfNotNull(values["kcal"]?.let { "${num(it)} kcal" + if (amount == null) "" else " " + if (amount[0].isDigit()) "($amount)" else amount }, macros(JSONObject(values)).ifEmpty { null }).joinToString(" · ")) },
    modifier = Modifier.clickable(onClickLabel = tr("Auswählen", "Choose"), onClick = onClick),
)

/** Eintrag im Tagebuch anlegen (ohne id) oder ändern. Eine andere Menge rechnet die Nährwerte mit um. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun FoodDialog(item: JSONObject, portion: Double?, onDismiss: () -> Unit, onSaved: () -> Unit) {
    val unit = item.optString("unit").ifEmpty { "g" }
    val base = item.double("amount")?.takeIf { it > 0 }
    var name by rememberSaveable { mutableStateOf(item.optString("name")) }
    var meal by rememberSaveable { mutableStateOf(Meal.of(item) ?: Meal.SNACK) }
    var amount by rememberSaveable { mutableStateOf(input(item.double("amount"))) }
    var texts by rememberSaveable { mutableStateOf(HashMap(NUTRIENTS.associateWith { input(item.double(it), if (it == "kcal") 0 else 1) })) }
    /** Genaue Werte zu dem gerundeten Text im Feld, solange ihn niemand ändert. */
    fun exact(factor: Double) = NUTRIENTS.associateWith { k -> item.double(k)?.let { round(it * factor) } }
    var factor by rememberSaveable { mutableDoubleStateOf(1.0) }
    fun value(k: String) = exact(factor)[k].let { v -> if (texts[k] == input(v, if (k == "kcal") 0 else 1)) v else number(texts[k].orEmpty()) }
    fun resize(text: String) {
        amount = text
        val to = number(text)?.takeIf { it > 0 }
        if (base == null || to == null) return
        // Was der Nutzer selbst eingetippt hat, bleibt stehen
        val old = exact(factor)
        factor = to / base
        val new = exact(factor)
        texts = HashMap(NUTRIENTS.associateWith { k -> val d = if (k == "kcal") 0 else 1; if (texts[k] == input(old[k], d)) input(new[k], d) else texts[k].orEmpty() })
    }
    val ok = name.isNotBlank() && value("kcal") != null && (amount.isBlank() || number(amount) != null) && NUTRIENTS.all { texts[it].isNullOrBlank() || number(texts[it]!!) != null }
    EditDialog(if (item.has("id")) tr("Eintrag bearbeiten", "Edit entry") else tr("Essen eintragen", "Add food"), ok, onDismiss, {
        val fields = JSONObject().put("name", name.trim()).put("date", item.getString("date")).put("meal", meal.key).put("amount", number(amount) ?: JSONObject.NULL).put("unit", item.opt("unit") ?: JSONObject.NULL).put("code", item.opt("code") ?: JSONObject.NULL)
        NUTRIENTS.forEach { fields.put(it, value(it) ?: JSONObject.NULL) }
        upsert("food", item, fields)
        onSaved()
    }) {
        OutlinedTextField(name, { name = it.take(200) }, Modifier.fillMaxWidth(), label = { Text("Name") }, maxLines = 2)
        NumberField(amount, tr("Menge in $unit", "Amount in $unit"), Modifier.fillMaxWidth()) { resize(it) }
        if (base != null && !item.has("id")) Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            (listOfNotNull(portion?.let { tr("Portion: ", "Portion: ") + "${num(it, 1)} $unit" to it }) + listOf(50.0, 100.0, 200.0, 250.0).filter { it != portion }.map { "${num(it)} $unit" to it })
                .forEach { (label, size) -> FilterChip(number(amount) == size, { resize(input(size)) }, { Text(label) }) }
        }
        NumberField(texts["kcal"].orEmpty(), "kcal", Modifier.fillMaxWidth(), texts["kcal"].isNullOrBlank() || number(texts["kcal"]!!) != null) { texts = HashMap(texts).apply { put("kcal", it) } }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            NUTRIENTS.drop(1).forEach { k -> NumberField(texts[k].orEmpty(), shortTitle(k), Modifier.weight(1f)) { texts = HashMap(texts).apply { put(k, it) } } }
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) { // umbrechen statt scrollen: Die gewählte läge sonst außer Sicht
            Meal.entries.forEach { m -> FilterChip(m == meal, { meal = m }, { Text(m.title) }) }
        }
    }
}

/** Passt auch neben zwei andere Felder. */
private fun shortTitle(key: String) = if (key == "carbs") tr("Kohlenh.", "Carbs") + " g" else nutrientTitle(key) + " g"

@Composable
private fun GoalsDialog(goal: JSONObject, onDismiss: () -> Unit) {
    var texts by remember { mutableStateOf((NUTRIENTS + "weight").associateWith { input(goal.double(it)) }) }
    fun value(k: String) = number(texts.getValue(k))?.takeIf { it > 0 }
    val weightOk = texts.getValue("weight").isBlank() || (value("weight") ?: 0.0) in 1.0..1_000.0
    val ok = weightOk && NUTRIENTS.all { texts.getValue(it).isBlank() || number(texts.getValue(it)) != null }
    val ctx = LocalContext.current
    EditDialog(tr("Ziele", "Goals"), ok, onDismiss, {
        val fields = JSONObject().apply { texts.keys.forEach { put(it, value(it) ?: JSONObject.NULL) } }
        try {
            if (texts.keys.any { value(it) != null }) upsert("goals", goal, fields) else if (goal.has("id")) Store.remove("goals", goal.getInt("id"))
        } catch (e: IllegalArgumentException) { Toast.makeText(ctx, e.message, Toast.LENGTH_LONG).show() }
    }) {
        Text(tr("Was leer bleibt, hat kein Ziel.", "Anything left empty has no goal."), style = MaterialTheme.typography.bodySmall)
        NumberField(texts.getValue("kcal"), tr("kcal am Tag", "kcal per day"), Modifier.fillMaxWidth()) { texts = texts + ("kcal" to it) }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            NUTRIENTS.drop(1).forEach { k -> NumberField(texts.getValue(k), shortTitle(k), Modifier.weight(1f)) { texts = texts + (k to it) } }
        }
        if (NUTRIENTS.drop(1).all { value(it) != null }) Text(macroKcal(value("protein")!!, value("carbs")!!, value("fat")!!).let { tr("Diese Makros ergeben ${num(it)} kcal.", "These macros add up to ${num(it)} kcal.") }, style = MaterialTheme.typography.bodySmall)
        NumberField(texts.getValue("weight"), tr("Zielgewicht in kg", "Target weight in kg"), Modifier.fillMaxWidth(), weightOk) { texts = texts + ("weight" to it) }
    }
}

// ---------- Gewicht ----------

/** Gewichtsverlauf: aktueller Stand, Diagramm und alle Einträge. */
@Composable
internal fun WeightPage() {
    val entries = watch("weight").sortedByDescending { it.getString("date") }
    val points = weights(entries)
    val goal = watch("goals").firstOrNull() ?: JSONObject()
    val aim = goal.double("weight")
    var editing by rememberSaveable(stateSaver = ITEM) { mutableStateOf<JSONObject?>(null) }
    var goals by remember { mutableStateOf(false) }
    var days by rememberSaveable { mutableStateOf<Long?>(90) }
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    val add = { editing = JSONObject().put("date", "${LocalDate.now()}") }
    Column {
        Header(tr("Gewicht", "Weight")) {
            IconButton(add) { Icon(Icons.Default.Add, tr("Gewicht eintragen", "Add weight")) }
            SettingsMenu()
        }
        LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 16.dp)) {
            if (points.isEmpty()) item {
                Hint(tr("Noch kein Gewicht eingetragen.", "No weight added yet."))
                Button(add, Modifier.padding(horizontal = 16.dp, vertical = 8.dp)) { Text(tr("Gewicht eintragen", "Add weight")) }
            }
            else item {
                val (date, now) = points.last()
                Column(Modifier.padding(horizontal = 16.dp, vertical = 8.dp)) {
                    Row(verticalAlignment = Alignment.Bottom) {
                        Text(num(now, 1), style = MaterialTheme.typography.headlineLarge)
                        Text(" kg", Modifier.weight(1f).padding(bottom = 4.dp), color = quiet)
                        Text(date.format(DAY), Modifier.padding(bottom = 4.dp), color = quiet)
                    }
                    change(points)?.let { Text(it, color = quiet) }
                    TextButton({ goals = true }, contentPadding = PaddingValues(0.dp)) {
                        Text(if (aim == null) tr("Zielgewicht festlegen", "Set target weight") else tr("Ziel ${num(aim, 1)} kg", "Target ${num(aim, 1)} kg") + abs(now - aim).let { if (it < 0.05) tr(", erreicht", ", reached") else tr(", noch ${num(it, 1)} kg", ", ${num(it, 1)} kg to go") })
                    }
                    Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(30L to tr("Monat", "Month"), 90L to tr("3 Monate", "3 months"), 365L to tr("Jahr", "Year"), null to tr("Alles", "All")).forEach { (n, label) -> FilterChip(days == n, { days = n }, { Text(label, maxLines = 1) }) }
                    }
                }
            }
            val shown = days?.let { n -> points.filter { it.first >= LocalDate.now().minusDays(n) } } ?: points
            if (points.isNotEmpty()) item {
                if (shown.size < 2) Hint(tr("Ab zwei Einträgen in diesem Zeitraum siehst du hier den Verlauf.", "With two or more entries in this period you will see the trend here."))
                else WeightChart(shown, aim, Modifier.fillMaxWidth().padding(horizontal = 16.dp).height(220.dp))
            }
            items(entries, key = { it.getInt("id") }) { e ->
                ListItem(
                    headlineContent = { Text("${num(e.getDouble("weight"), 1)} kg") },
                    supportingContent = { Text(LocalDate.parse(e.getString("date")).format(DAY)) },
                    trailingContent = { DeleteButton("weight", e.getInt("id")) },
                    modifier = Modifier.clickable(onClickLabel = tr("Bearbeiten", "Edit")) { editing = e },
                )
            }
        }
    }
    editing?.let { item -> WeightDialog(item, entries) { editing = null } }
    if (goals) GoalsDialog(goal) { goals = false }
}

/** Veränderung gegenüber dem ersten Eintrag der letzten 30 Tage; null: Es gibt nur einen. */
internal fun change(points: List<Pair<LocalDate, Double>>): String? {
    val (last, now) = points.last()
    val (first, then) = points.first { it.first >= last.minusDays(30) }
    val n = ChronoUnit.DAYS.between(first, last)
    if (n == 0L) return null
    val diff = now - then
    val by = "${if (abs(diff) < 0.05) "±" else if (diff > 0) "+" else "−"}${num(abs(diff), 1)} kg"
    return if (n == 1L) tr("$by seit dem Vortag", "$by since the day before") else tr("$by in $n Tagen", "$by in $n days")
}

@Composable
private fun WeightDialog(item: JSONObject, entries: List<JSONObject>, onDismiss: () -> Unit) {
    var kg by rememberSaveable { mutableStateOf(input(item.double("weight"), 2)) }
    var date by rememberSaveable { mutableStateOf(LocalDate.parse(item.getString("date"))) }
    val value = number(kg, 1_000.0)?.takeIf { it >= 1 }
    val same = entries.find { it.getString("date") == "$date" && it.getInt("id") != item.optInt("id") }
    // Ein neuer Eintrag ersetzt den des Tages; einen vorhandenen auf einen belegten Tag zu legen wäre dagegen meist ein Versehen
    EditDialog(if (item.has("id")) tr("Gewicht bearbeiten", "Edit weight") else tr("Gewicht eintragen", "Add weight"), value != null && (same == null || !item.has("id")), onDismiss, {
        upsert("weight", item, JSONObject().put("date", "$date").put("weight", value))
    }) {
        NumberField(kg, "kg", Modifier.fillMaxWidth(), kg.isBlank() || value != null) { kg = it }
        DateField(tr("Datum", "Date"), date, Modifier.fillMaxWidth()) { date = it }
        if (same != null) Text(num(same.getDouble("weight"), 1).let { if (item.has("id")) tr("Für diesen Tag stehen schon $it kg.", "There are already $it kg for this day.") else tr("Ersetzt die $it kg von diesem Tag.", "Replaces the $it kg of this day.") }, style = MaterialTheme.typography.bodySmall)
    }
}

/** Runde Teilstriche, die [min] bis [max] einschließen, höchstens sechs. */
internal fun ticks(min: Double, max: Double): List<Double> {
    val rough = (max - min).coerceAtLeast(0.4) / 4
    val size = 10.0.pow(floor(log10(rough)))
    val step = listOf(1.0, 2.0, 5.0, 10.0).first { it * size >= rough * 0.999 } * size
    return (floor(min / step + 1e-6).toLong()..ceil(max / step - 1e-6).toLong()).map { it * step }.let { if (it.size > 1) it else it + (it[0] + step) }
}

/** Linie über die Zeit. Antippen oder waagrecht wischen zeigt den Wert des nächsten Tages. Die Achse beginnt nicht bei 0: Es geht um die Veränderung. */
@Composable
private fun WeightChart(points: List<Pair<LocalDate, Double>>, goal: Double?, modifier: Modifier) {
    val colors = MaterialTheme.colorScheme
    val small = MaterialTheme.typography.labelSmall
    val measurer = rememberTextMeasurer()
    var chosen by remember(points) { mutableStateOf<Int?>(null) }
    val low = points.minOf { it.second }
    val high = points.maxOf { it.second }
    // Ein fernes Ziel drückte die Linie flach, es steht dann nur über dem Diagramm
    val near = goal?.takeIf { it >= low - maxOf(3.0, high - low) && it <= high + maxOf(3.0, high - low) }
    val marks = ticks(minOf(low, near ?: low), maxOf(high, near ?: high))
    val first = points.first().first
    val span = ChronoUnit.DAYS.between(first, points.last().first).coerceAtLeast(1)
    val at = points[chosen ?: points.lastIndex]
    val about = tr("Verlauf von ${num(points.first().second, 1)} kg am ${first.format(DAY)} bis ${num(points.last().second, 1)} kg am ${points.last().first.format(DAY)}", "Trend from ${num(points.first().second, 1)} kg on ${first.format(DAY)} to ${num(points.last().second, 1)} kg on ${points.last().first.format(DAY)}")
    Column(modifier) {
        Text("${at.first.format(DAY)}: ${num(at.second, 1)} kg", Modifier.padding(vertical = 4.dp), style = MaterialTheme.typography.labelLarge)
        val labels = marks.map { measurer.measure(num(it, 1), small.copy(color = colors.onSurfaceVariant)) }
        val gutter = labels.maxOf { it.size.width }
        fun Float.toIndex(width: Float, pad: Float): Int { // der Tag, der dem Finger am nächsten ist
            val day = ((this - gutter - pad) / (width - gutter - 2 * pad)).coerceIn(0f, 1f) * span
            return points.indices.minBy { abs(ChronoUnit.DAYS.between(first, points[it].first) - day) }
        }
        Canvas(
            Modifier.fillMaxWidth().weight(1f).semantics { contentDescription = about }
                .pointerInput(points) { detectTapGestures { chosen = it.x.toIndex(size.width.toFloat(), 8.dp.toPx()) } }
                .pointerInput(points) { detectHorizontalDragGestures { c, _ -> chosen = c.position.x.toIndex(size.width.toFloat(), 8.dp.toPx()) } },
        ) {
            val pad = 8.dp.toPx()
            val left = gutter + pad
            val right = size.width - pad
            val top = labels[0].size.height / 2f
            val bottom = size.height - labels[0].size.height * 1.6f
            fun x(d: LocalDate) = left + (right - left) * ChronoUnit.DAYS.between(first, d) / span
            fun y(kg: Double) = bottom - ((kg - marks.first()) / (marks.last() - marks.first())).toFloat() * (bottom - top)
            marks.forEachIndexed { i, m ->
                drawLine(colors.outlineVariant, Offset(gutter + pad / 2, y(m)), Offset(size.width, y(m)), 1f)
                drawText(labels[i], topLeft = Offset(gutter - labels[i].size.width.toFloat(), y(m) - labels[i].size.height / 2f))
            }
            for (d in listOf(first, points.last().first)) {
                val t = measurer.measure(d.format(dateFormat(if (span > 300) "d. MMM yy" else "d. MMM", if (span > 300) "d MMM yy" else "d MMM")), small.copy(color = colors.onSurfaceVariant))
                drawText(t, topLeft = Offset(if (d == first) left else size.width - t.size.width, size.height - t.size.height))
            }
            if (near != null) {
                drawLine(colors.onSurfaceVariant, Offset(gutter + pad / 2, y(near)), Offset(size.width, y(near)), 1.5.dp.toPx(), pathEffect = PathEffect.dashPathEffect(floatArrayOf(6.dp.toPx(), 4.dp.toPx())))
                val t = measurer.measure(tr("Ziel ${num(near, 1)}", "Target ${num(near, 1)}"), small.copy(color = colors.onSurfaceVariant, background = colors.surface))
                // auf der Seite, von der die Linie wegläuft
                drawText(t, topLeft = Offset(if (abs(points.first().second - near) > abs(points.last().second - near)) left else size.width - t.size.width, (y(near) - t.size.height - 2.dp.toPx()).coerceAtLeast(0f)))
            }
            val line = Path().apply { points.forEachIndexed { i, (d, kg) -> if (i == 0) moveTo(x(d), y(kg)) else lineTo(x(d), y(kg)) } }
            drawPath(line, colors.primary, style = Stroke(2.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round))
            if (chosen != null) drawLine(colors.outline, Offset(x(at.first), top), Offset(x(at.first), bottom), 1.dp.toPx())
            drawCircle(colors.surface, 6.dp.toPx(), Offset(x(at.first), y(at.second)))
            drawCircle(colors.primary, 4.dp.toPx(), Offset(x(at.first), y(at.second)))
        }
    }
}
