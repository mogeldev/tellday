package app.planer

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import androidx.compose.runtime.mutableIntStateOf
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.time.DayOfWeek
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.ZoneId
import java.time.format.TextStyle
import java.time.temporal.ChronoUnit

/** Wiederholung eines Termins oder einer Aufgabe, im Feld "repeat" als [key]. */
enum class Repeat(private val de: String, private val en: String, val step: Long, val unit: ChronoUnit) {
    DAILY("Täglich", "Daily", 1, ChronoUnit.DAYS),
    WEEKLY("Wöchentlich", "Weekly", 1, ChronoUnit.WEEKS),
    BIWEEKLY("Alle 2 Wochen", "Every 2 weeks", 2, ChronoUnit.WEEKS),
    MONTHLY("Monatlich", "Monthly", 1, ChronoUnit.MONTHS),
    QUARTERLY("Alle 3 Monate", "Every 3 months", 3, ChronoUnit.MONTHS),
    YEARLY("Jährlich", "Yearly", 1, ChronoUnit.YEARS);

    val key = name.lowercase()
    val title get() = tr(de, en)

    companion object {
        fun of(e: JSONObject) = entries.find { it.key == e.optString("repeat") }
    }
}

/** Eine Änderung an einem Eintrag; [before] und [after] sind sein JSON in der Datenbank, null: gab es nicht. */
class Change(val kind: String, val id: Int, val before: String?, val after: String?)

/** Eine wählbare Übung. [needs]: was man bei ihr einträgt, aus [Store.AMOUNTS]. [id] ist 0 bei Übungen aus dem Katalog, die eigenen stehen in "exercises". */
class Exercise(val name: String, val needs: List<String>, val id: Int = 0)

/**
 * Alle Einträge in SQLite: Tabelle items(id, kind, data), data = Felder des Eintrags als JSON.
 * UI und KI-Agent arbeiten auf denselben Funktionen.
 */
object Store {
    val KINDS = listOf("lists", "shopping", "plans", "exercises", "fitness", "calendar", "tasks", "notes", "recipes", "food", "weight", "goals", "memory")
    /** So stehen die Tage in der Datenbank, in jeder Sprache. Zum Anzeigen: [dayName]. */
    val DAYS = listOf("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So")
    /** Was man bei einer Übung eintragen kann, in der Reihenfolge der Eingabefelder. */
    val AMOUNTS = listOf("sets", "reps", "weight", "seconds", "minutes", "km")

    private class Preset(val de: String, val en: String, vararg val needs: String)
    private val CATALOG = listOf(
        Preset("Kniebeuge", "Squats", "sets", "reps", "weight"),
        Preset("Kreuzheben", "Deadlift", "sets", "reps", "weight"),
        Preset("Bankdrücken", "Bench press", "sets", "reps", "weight"),
        Preset("Schulterdrücken", "Shoulder press", "sets", "reps", "weight"),
        Preset("Klimmzüge", "Pull-ups", "sets", "reps", "weight"), // Zusatzgewicht, negativ: Unterstützung
        Preset("Rudern (Langhantel)", "Barbell row", "sets", "reps", "weight"),
        Preset("Liegestütze", "Push-ups", "sets", "reps"),
        Preset("Dips", "Dips", "sets", "reps", "weight"),
        Preset("Ausfallschritte", "Lunges", "sets", "reps", "weight"),
        Preset("Beinpresse", "Leg press", "sets", "reps", "weight"),
        Preset("Bizepscurls", "Biceps curls", "sets", "reps", "weight"),
        Preset("Trizepsdrücken", "Triceps extensions", "sets", "reps", "weight"),
        Preset("Plank", "Plank", "sets", "seconds"),
        Preset("Crunches", "Crunches", "sets", "reps"),
        Preset("Burpees", "Burpees", "sets", "reps"),
        Preset("Seilspringen", "Skipping rope", "sets", "minutes"),
        Preset("Laufen", "Running", "minutes", "km"),
        Preset("Radfahren", "Cycling", "minutes", "km"),
        Preset("Rudergerät", "Rowing machine", "minutes", "km"),
        Preset("Dehnen", "Stretching", "minutes"),
    )

    private fun ownExercises() = list("exercises").map { e -> Exercise(e.getString("name"), e.getJSONArray("needs").let { a -> AMOUNTS.filter { n -> (0 until a.length()).any { a.opt(it) == n } } }, e.getInt("id")) }

    /** Alle wählbaren Übungen: zuerst die eigenen, dann der Katalog in der Sprache der App. */
    fun exercises(): List<Exercise> = ownExercises() + CATALOG.map { Exercise(tr(it.de, it.en), it.needs.toList()) }

    /** Die Übung zu einem Namen, groß/klein egal. Im Plan steht der Name selbst, nach einem Sprachwechsel auch der aus der anderen Sprache. */
    fun exercise(name: String): Exercise? {
        fun same(other: String) = other.trim().equals(name.trim(), ignoreCase = true)
        return ownExercises().find { same(it.name) } ?: CATALOG.firstNotNullOfOrNull { p -> listOf(p.de, p.en).find(::same)?.let { Exercise(it, p.needs.toList()) } }
    }

    private val REQUIRED = mapOf(
        "lists" to listOf("name"),
        "shopping" to listOf("name"),
        "plans" to listOf("name"),
        "exercises" to listOf("name", "needs"), // eigene Übungen zusätzlich zum Katalog
        "fitness" to listOf("exercise", "day"),
        "calendar" to listOf("title", "start"),
        "tasks" to listOf("title"),
        "notes" to emptyList(), // Titel oder Text, siehe validate
        "recipes" to listOf("title"),
        "food" to listOf("name", "date", "kcal"), // Ernährungstagebuch, Nährwerte für die gegessene Menge
        "weight" to listOf("date", "weight"), // Körpergewicht, eines je Tag
        "goals" to emptyList(), // Tagesziele und Zielgewicht, höchstens ein Eintrag
        "memory" to listOf("text"), // was die KI in jedem Chat wissen soll
    )

    /** Artikel gehören zu einer Einkaufsliste, Übungen zu einem Trainingsplan: [key] im Eintrag ist die id in [kind]. */
    private class Group(val kind: String, val key: String, private val de: String, private val en: String) {
        val defaultName get() = tr(de, en)
    }
    private val GROUPS = mapOf("shopping" to Group("lists", "list", "Einkaufsliste", "Shopping list"), "fitness" to Group("plans", "plan", "Mein Plan", "My plan"))

    private var db: SQLiteDatabase? = null

    /** Compose beobachtet diesen Zähler: jede Änderung zeichnet die UI neu. */
    val version = mutableIntStateOf(0)

    /** Läuft nach jeder Änderung mit der betroffenen Liste (Erinnerungen neu planen, Widget auffrischen). */
    var onChange: (String) -> Unit = {}

    /** Sammelt Änderungen, solange [record] läuft. */
    private var log: MutableList<Change>? = null

    @Synchronized
    fun load(f: File) {
        if (db?.path == f.path) return
        db?.close()
        f.parentFile?.mkdirs() // databases/ existiert beim ersten Start noch nicht
        // Android löscht eine beschädigte Datenbank sonst ohne Meldung: aufheben, vielleicht lässt sich noch etwas retten
        db = SQLiteDatabase.openOrCreateDatabase(f.path, null) { f.renameTo(File("${f.path}.kaputt")) }.apply {
            // AUTOINCREMENT: gelöschte IDs werden nie wiederverwendet (der Agent merkt sich IDs)
            execSQL("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, data TEXT NOT NULL)")
        }
    }

    private fun db() = db ?: error(tr("Store nicht geladen", "Store not loaded"))

    @Synchronized
    fun list(kind: String): List<JSONObject> {
        checkKind(kind)
        return db().rawQuery("SELECT id, data FROM items WHERE kind = ? ORDER BY id", arrayOf(kind)).use { c ->
            generateSequence { if (c.moveToNext()) JSONObject(c.getString(1)).put("id", c.getInt(0)) else null }.toList()
        }
    }

    @Synchronized
    fun add(kind: String, item: JSONObject): JSONObject {
        checkKind(kind)
        item.keys().asSequence().filter { item.isNull(it) || it == "id" }.toList().forEach { item.remove(it) }
        // Davon gibt es nur eines (am Tag): Ein zweites ersetzt das erste
        twin(kind, item, 0)?.let { return update(kind, it.getInt("id"), item)!! }
        if (kind == "recipes") normalizeRecipe(item)
        validate(kind, item)
        complete(kind, item)
        val id = insert(kind, item)
        changed(kind)
        return item.put("id", id)
    }

    @Synchronized
    fun update(kind: String, id: Int, fields: JSONObject): JSONObject? {
        checkKind(kind)
        val merged = db().rawQuery("SELECT data FROM items WHERE id = ? AND kind = ?", arrayOf("$id", kind)).use { if (it.moveToFirst()) JSONObject(it.getString(0)).put("id", id) else null } ?: return null
        val remind = merged.opt("remind_at")
        val name = merged.optString(if (kind == "exercises") "name" else "exercise")
        fields.keys().forEach { if (fields.isNull(it)) merged.remove(it) else merged.put(it, fields.get(it)) } // null entfernt das Feld; eine fremde id verwirft write
        // Die Erinnerung ist verlegt oder weg: Das „In 1 Stunde nochmal“ der alten gilt dann nicht mehr
        if (kind == "tasks" && !fields.has("snoozed") && merged.opt("remind_at") != remind) merged.remove("snoozed")
        // Aus Kniebeugen wird Laufen: Deren Gewicht gilt dann nicht mehr
        if (kind == "fitness" && merged.optString("exercise") != name)
            exercise(merged.optString("exercise"))?.let { e -> AMOUNTS.filter { it !in e.needs && fields.isNull(it) }.forEach(merged::remove) }
        if (kind == "recipes") normalizeRecipe(merged)
        validate(kind, merged, fields)
        require(!fields.has("date") || twin(kind, merged, id) == null) { tr("Für diesen Tag gibt es schon ein Gewicht", "There is already a weight for this day") }
        complete(kind, merged)
        val renamed = if (kind == "exercises" && merged.getString("name") != name) list("fitness").filter { it.optString("exercise").trim().equals(name.trim(), ignoreCase = true) } else emptyList()
        transaction {
            write(kind, id, merged)
            renamed.forEach { write("fitness", it.getInt("id"), it.put("exercise", merged.getString("name"))) } // die Pläne kennen nur den Namen
        }
        changed(kind)
        if (renamed.isNotEmpty()) changed("fitness")
        return merged.put("id", id)
    }

    /** Eine Einkaufsliste nimmt ihre Artikel mit, ein Trainingsplan seine Übungen. */
    @Synchronized
    fun remove(kind: String, id: Int): Boolean = removeAll(kind, listOf(id))

    /** Mehrere auf einmal: eine Transaktion und nur eine Änderungsmeldung (Wecker, Widget); false: keinen davon gab es. */
    @Synchronized
    fun removeAll(kind: String, ids: List<Int>): Boolean {
        checkKind(kind)
        val wanted = ids.toSet()
        val found = list(kind).map { it.getInt("id") }.filter { it in wanted }
        if (found.isEmpty()) return false
        transaction {
            for (id in found) {
                children(kind, id).forEach { (child, childId) -> delete(child, childId) }
                delete(kind, id) // zuletzt: undo läuft rückwärts und braucht die Liste vor ihren Artikeln
            }
        }
        changed(kind)
        return true
    }

    /** Führt [block] aus und hängt alles, was er ändert, an [into] an. */
    @Synchronized
    fun <T> record(into: MutableList<Change>, block: () -> T): T {
        log = into
        try { return block() } finally { log = null }
    }

    /** Macht [changes] rückgängig. Was seither erneut geändert wurde, bleibt, wie es ist; dann false. */
    @Synchronized
    fun undo(changes: List<Change>): Boolean {
        var all = true
        // Welcher Tag schon ein Gewicht hat: einmal gelesen und mitgeführt. [twin] je Änderung dauerte bei Jahren voller Einträge zu lange
        val days = HashMap<Int, String>()
        if (changes.any { it.kind == "weight" }) list("weight").forEach { days[it.getInt("id")] = it.optString("date") }
        val taken = HashSet(days.values)
        transaction {
            for (c in changes.asReversed()) {
                val group = GROUPS[c.kind]
                val before = c.before?.let(::JSONObject)
                val day = before?.takeIf { c.kind == "weight" }?.optString("date")
                val possible = raw(c.id) == c.after && when {
                    // der Nutzer hat inzwischen selbst etwas für den Tag eingetragen
                    day != null -> day !in taken || days[c.id] == day
                    before == null -> children(c.kind, c.id).isEmpty() // der Nutzer hat inzwischen etwas in die neue Liste getan
                    twin(c.kind, before, c.id) != null -> false // ebenso bei den Zielen
                    group != null -> raw(before.optInt(group.key)) != null // die Liste dazu ist inzwischen gelöscht
                    else -> true
                }
                if (!possible) { all = false; continue }
                if (before == null) delete(c.kind, c.id)
                else db().insertWithOnConflict("items", null, ContentValues().apply { put("id", c.id); put("kind", c.kind); put("data", c.before) }, SQLiteDatabase.CONFLICT_REPLACE)
                days.remove(c.id)?.let(taken::remove)
                if (day != null) { days[c.id] = day; taken.add(day) }
            }
        }
        changes.map { it.kind }.distinct().forEach(::changed)
        return all
    }

    /** Alle Einträge als [{id, kind, data}] für ein Backup. */
    @Synchronized
    fun export(): JSONArray = db().rawQuery("SELECT id, kind, data FROM items ORDER BY id", null).use { c ->
        JSONArray(generateSequence { if (c.moveToNext()) JSONObject().put("id", c.getInt(0)).put("kind", c.getString(1)).put("data", JSONObject(c.getString(2))) else null }.toList())
    }

    /**
     * Ersetzt alle Einträge durch die aus [export], ganz oder gar nicht. Die IDs bleiben, Chats und Listen verweisen darauf.
     * Liefert, wie viele fehlen, weil die Oberfläche mit ihnen abstürzte (Datei von Hand geändert).
     */
    @Synchronized
    fun replaceAll(items: JSONArray): Int {
        val rows = (0 until items.length()).map(items::getJSONObject)
        val single = HashSet<String>() // Tage mit Gewicht, dazu die Ziele: Eine Abfrage je Zeile dauerte bei Jahren voller Einträge zu lange
        var kept = 0
        transaction {
            // Artikel vor ihrer Liste löschen und nach ihr anlegen: [undo] läuft rückwärts
            for (kind in KINDS.reversed()) list(kind).forEach { delete(kind, it.getInt("id")) }
            for (kind in KINDS) for (row in rows.filter { it.optString("kind") == kind }) {
                val item = row.getJSONObject("data")
                try {
                    require(row.getInt("id") > 0)
                    GROUPS[kind]?.let { require(item.has(it.key)) }
                    validate(kind, item, JSONObject()) // nichts Neues: Was ältere Versionen erlaubten, bleibt erlaubt
                    if (kind == "weight" || kind == "goals") require(single.add(kind + item.optString("date")))
                } catch (_: Exception) { continue }
                insert(kind, item, row.getInt("id"))
                kept++
            }
        }
        KINDS.forEach(::changed)
        return rows.size - kept
    }

    private fun transaction(block: () -> Unit) {
        val db = db()
        db.beginTransaction()
        try {
            block()
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
    }

    /** (Liste, id) aller Einträge, die zu einer Einkaufsliste oder einem Trainingsplan gehören. */
    private fun children(kind: String, id: Int) =
        GROUPS.filterValues { it.kind == kind }.flatMap { (child, g) -> list(child).filter { it.optInt(g.key) == id }.map { child to it.getInt("id") } }

    /** Was es nur einmal gibt: das Gewicht eines Tages und die Ziele. Der andere Eintrag als [id], der denselben Platz belegt. */
    private fun twin(kind: String, item: JSONObject, id: Int): JSONObject? = when (kind) {
        "weight" -> list(kind).find { it.getInt("id") != id && it.getString("date") == item.optString("date") }
        "goals" -> list(kind).find { it.getInt("id") != id }
        else -> null
    }

    private fun raw(id: Int): String? =
        db().rawQuery("SELECT data FROM items WHERE id = ?", arrayOf("$id")).use { if (it.moveToFirst()) it.getString(0) else null }

    private fun delete(kind: String, id: Int) {
        log?.add(Change(kind, id, raw(id), null))
        db().delete("items", "id = ?", arrayOf("$id"))
    }

    /** [id] null: die nächste freie. */
    private fun insert(kind: String, item: JSONObject, id: Int? = null): Int {
        item.remove("id")
        val data = json(item)
        val new = db().insertOrThrow("items", null, ContentValues().apply { put("id", id); put("kind", kind); put("data", data) }).toInt()
        log?.add(Change(kind, new, null, data))
        return new
    }

    private fun write(kind: String, id: Int, item: JSONObject) {
        item.remove("id")
        val data = json(item)
        log?.add(Change(kind, id, raw(id), data))
        db().update("items", ContentValues().apply { put("data", data) }, "id = ? AND kind = ?", arrayOf("$id", kind))
    }

    /**
     * Der Umweg über UTF-8 ersetzt halbe Emojis: SQLite verschluckt sonst das Zeichen danach, und die ganze Liste ist unlesbar.
     * Zeilen über 2 MB kann Android nicht mehr lesen (600.000 Zeichen sind höchstens 1,8 MB).
     */
    private fun json(item: JSONObject): String =
        String(item.toString().toByteArray()).also { require(it.length <= 600_000) { tr("Eintrag ist zu lang", "Entry is too long") } }

    private fun newGroup(g: Group) = add(g.kind, JSONObject().put("name", g.defaultName))

    /** Felder, die der Store selbst setzt: letzte Änderung einer Notiz (danach sortiert die Übersicht), nächster Tag einer Aufgabe, Liste/Plan, wenn eindeutig. */
    private fun complete(kind: String, item: JSONObject) {
        if (kind == "notes") item.put("edited", LocalDateTime.now().withNano(0).toString())
        if (kind == "tasks") completeTask(item)
        if (kind == "food" && !item.has("meal")) item.put("meal", Meal.SNACK.key)
        val g = GROUPS[kind] ?: return
        if (item.has(g.key)) return
        val groups = list(g.kind)
        require(groups.size <= 1) { tr("Feld '${g.key}' fehlt, vorhanden: $groups", "Field '${g.key}' is missing, available: $groups") }
        item.put(g.key, (groups.firstOrNull() ?: newGroup(g)).getInt("id"))
    }

    /** Eine erledigte Aufgabe mit "repeat" rückt samt Erinnerung auf ihren nächsten Tag nach heute und ist wieder offen. */
    private fun completeTask(item: JSONObject) {
        if (item.optBoolean("done")) item.remove("snoozed")
        val repeat = Repeat.of(item)
        if (repeat != null && !item.has("due") && item.has("remind_at")) item.put("due", item.getString("remind_at").substringBefore('T'))
        if (repeat == null || !item.has("due")) {
            item.remove("repeat")
            item.remove("series_start")
            return
        }
        if (!item.optBoolean("done")) return
        val due = LocalDate.parse(item.getString("due"))
        fun series(start: String) = JSONObject().put("start", "${start}T00:00").put("repeat", repeat.key)
        // Vom ersten Tag aus rechnen, sonst bliebe der 31. nach dem Februar für immer der 28. Hat jemand den Tag verschoben, beginnt die Serie dort neu
        val first = item.optString("series_start").takeIf { it.isNotEmpty() && occurrences(series(it), due).first().toLocalDate() == due } ?: "$due"
        val next = occurrences(series(first), maxOf(due, LocalDate.now()).plusDays(1)).first().toLocalDate()
        item.put("done", false).put("due", "$next").put("series_start", first)
        if (item.has("remind_at")) item.put("remind_at", LocalDateTime.parse(item.getString("remind_at")).plusDays(ChronoUnit.DAYS.between(due, next)).toString())
    }

    private fun checkKind(kind: String) = require(kind in KINDS) { tr("Unbekannte Liste '$kind', erlaubt: $KINDS", "Unknown list '$kind', allowed: $KINDS") }

    /** [sent]: was davon gerade neu ist. Ältere Versionen erlaubten mehr, solche Einträge müssen sich weiter abhaken lassen. */
    private fun validate(kind: String, item: JSONObject, sent: JSONObject = item) {
        REQUIRED.getValue(kind).forEach { require(item.optString(it).isNotBlank()) { tr("Feld '$it' fehlt", "Field '$it' is missing") } }
        if (kind == "notes") require(item.optString("title").isNotBlank() || item.optString("text").isNotBlank()) { tr("Feld 'title' oder 'text' fehlt", "Field 'title' or 'text' is missing") }
        if (kind == "calendar") {
            require(isTime(item.opt("start"))) { tr("start muss das Format yyyy-MM-ddTHH:mm haben", "start must have the format yyyy-MM-ddTHH:mm") }
            if (item.has("repeat")) requireRepeat(item)
            if (item.has("until")) require(isDate(item.get("until"))) { tr("until muss das Format yyyy-MM-dd haben", "until must have the format yyyy-MM-dd") }
            if (item.has("skip")) require((item.get("skip") as? JSONArray)?.let { a -> (0 until a.length()).all { isDate(a.get(it)) } } == true) { tr("skip muss eine Liste von Daten yyyy-MM-dd sein", "skip must be a list of dates yyyy-MM-dd") }
            // sonst läge ein Termin in der Datenbank, den kein Tag anzeigt
            require(occurrences(item, startOf(item).toLocalDate()).any()) { tr("Mit diesem until/skip bleibt kein Termin übrig", "With this until/skip no event is left") }
        }
        if (kind == "tasks") {
            if (item.has("due")) require(isDate(item.get("due"))) { tr("due muss das Format yyyy-MM-dd haben", "due must have the format yyyy-MM-dd") }
            if (item.has("remind_at")) require(isTime(item.get("remind_at"))) { tr("remind_at muss das Format yyyy-MM-ddTHH:mm haben", "remind_at must have the format yyyy-MM-ddTHH:mm") }
            if (item.has("series_start")) require(isDate(item.get("series_start"))) { tr("series_start muss das Format yyyy-MM-dd haben", "series_start must have the format yyyy-MM-dd") }
            if (!sent.isNull("repeat")) {
                requireRepeat(item)
                require(item.has("due") || item.has("remind_at")) { tr("Eine Aufgabe mit repeat braucht due, den ersten Tag", "A task with repeat needs due, the first day") }
            }
        }
        if (item.has("snoozed")) require(isTime(item.get("snoozed"))) { tr("snoozed muss das Format yyyy-MM-ddTHH:mm haben", "snoozed must have the format yyyy-MM-ddTHH:mm") }
        if (kind == "memory") require(item.getString("text").length <= MAX_MEMORY) { tr("text darf höchstens $MAX_MEMORY Zeichen haben", "text may have at most $MAX_MEMORY characters") } // geht mit jeder Anfrage an die KI
        if (kind == "recipes" && item.has("ingredients")) require((item.get("ingredients") as? JSONArray)?.let { a -> (0 until a.length()).all { a.optJSONObject(it)?.optString("name")?.isNotBlank() == true } } == true) {
            tr("ingredients muss eine Liste aus {name, qty} sein", "ingredients must be a list of {name, qty}")
        }
        if ((kind == "food" || kind == "weight") && (sent.has("date") || sent.length() == 0 || sent === item)) {
            require(isDate(item.get("date"))) { tr("date muss das Format yyyy-MM-dd haben", "date must have the format yyyy-MM-dd") }
        }
        if (kind == "food") {
            if (item.has("meal")) requireNotNull(Meal.of(item)) { tr("meal muss einer von ${Meal.entries.map { it.key }} sein", "meal must be one of ${Meal.entries.map { it.key }}") }
            if (item.has("unit")) require(item.get("unit") in listOf("g", "ml")) { tr("unit muss g oder ml sein", "unit must be g or ml") }
        }
        if (kind == "goals") require((NUTRIENTS + "weight").any(item::has)) { tr("Mindestens eines der Felder ${NUTRIENTS + "weight"} fehlt", "At least one of the fields ${NUTRIENTS + "weight"} is missing") }
        // Text wie "8-12" zeigt die Oberfläche sonst als 0 an
        val numbers = listOf("remind_min") + when (kind) { "fitness" -> AMOUNTS; "recipes" -> listOf("servings", "minutes"); "food" -> NUTRIENTS + "amount"; "goals" -> NUTRIENTS + "weight"; "weight" -> listOf("weight"); else -> emptyList() }
        numbers.forEach { if (item.has(it) && (it == "remind_min" || sent.has(it))) require(item.opt(it) is Number && item.getLong(it) in Int.MIN_VALUE..Int.MAX_VALUE) { tr("$it muss eine Zahl sein", "$it must be a number") } }
        // Auch aus einem Backup: Mit einem Gewicht von 0 oder einer Billion kcal ließe sich nichts mehr zeichnen
        if (kind in listOf("food", "weight", "goals")) (NUTRIENTS + "amount" + "weight").filter(item::has).forEach {
            val v = item.optDouble(it)
            require(if (it == "weight") v in 1.0..1_000.0 else v in 0.0..100_000.0) { tr("$it hat keinen möglichen Wert", "$it does not have a possible value") }
        }
        if (kind == "exercises") {
            require((item.get("needs") as? JSONArray)?.let { a -> (0 until a.length()).all { a.opt(it) in AMOUNTS } } == true) { tr("needs muss eine Liste aus $AMOUNTS sein", "needs must be a list of $AMOUNTS") }
            if (sent.has("name")) exercise(item.getString("name"))?.let { require(it.id != 0 && it.id == item.optInt("id")) { tr("Die Übung '${it.name}' gibt es schon", "The exercise '${it.name}' already exists") } }
        }
        // Gewicht darf negativ sein: Klimmzüge mit Unterstützung
        if (kind == "fitness") (AMOUNTS - "weight").forEach { if (sent.has(it) && item.has(it)) require(item.getDouble(it) >= 0) { tr("$it darf nicht negativ sein", "$it must not be negative") } }
        if (kind == "fitness") require(item.getString("day") in DAYS) { tr("day muss einer von $DAYS sein", "day must be one of $DAYS") }
        val g = GROUPS[kind] ?: return
        if (item.has(g.key)) require(list(g.kind).any { it.get("id") == item.get(g.key) }) { tr("${g.key} muss die id eines Eintrags aus '${g.kind}' sein", "${g.key} must be the id of an entry from '${g.kind}'") }
    }

    private fun requireRepeat(item: JSONObject) = requireNotNull(Repeat.of(item)) { tr("repeat muss einer von ${Repeat.entries.map { it.key }} sein", "repeat must be one of ${Repeat.entries.map { it.key }}") }

    // Jahre wie +999999999 kann der Wecker nicht umrechnen, die App stürzte dann bei jedem Start ab
    private fun isDate(v: Any?) = runCatching { LocalDate.parse(v as String).year in 1..9999 }.getOrDefault(false)
    private fun isTime(v: Any?) = runCatching { LocalDateTime.parse(v as String).year in 1..9999 }.getOrDefault(false)

    private fun changed(kind: String) {
        version.intValue++
        onChange(kind)
    }
}

/** Längste Notiz im KI-Gedächtnis, in Zeichen. */
const val MAX_MEMORY = 500

fun millis(t: LocalDateTime): Long = t.atZone(ZoneId.systemDefault()).toInstant().toEpochMilli()

/** Startzeit eines Termins (bei Serien: des ersten). */
fun startOf(e: JSONObject): LocalDateTime = LocalDateTime.parse(e.getString("start"))

/** Alle Startzeiten eines Termins ab [from], bei Serien ohne Ende unendlich viele. */
fun occurrences(e: JSONObject, from: LocalDate): Sequence<LocalDateTime> {
    val start = startOf(e)
    val r = Repeat.of(e) ?: return sequenceOf(start).filter { it.toLocalDate() >= from }
    val until = if (!e.isNull("until")) LocalDate.parse(e.getString("until")) else LocalDate.MAX
    val skip = e.optJSONArray("skip")?.let { a -> (0 until a.length()).map(a::getString).toSet() }.orEmpty()
    // Immer vom ersten Termin aus rechnen: Der 31. wird im Februar zum 28., im März aber wieder zum 31.
    val first = maxOf(0, r.unit.between(start.toLocalDate(), from) / r.step - 1)
    return generateSequence(first) { it + 1 }.map { start.plus(it * r.step, r.unit) }
        .takeWhile { it.toLocalDate() <= until }
        .filter { it.toLocalDate() >= from && it.toLocalDate().toString() !in skip }
}

/** Termine aus [events] von [from] bis [to] (je einschließlich) mit ihrer Startzeit, Serien aufgelöst. */
fun agenda(events: List<JSONObject>, from: LocalDate, to: LocalDate): List<Pair<LocalDateTime, JSONObject>> =
    events.flatMap { e -> occurrences(e, from).takeWhile { it.toLocalDate() <= to }.map { it to e } }.sortedBy { it.first }

/** Einen einzelnen Termin einer Serie löschen. Bleibt keiner übrig, verschwindet die ganze Serie. */
fun skipOccurrence(e: JSONObject, day: LocalDate) {
    val skip = JSONArray((e.optJSONArray("skip") ?: JSONArray()).toString()).put(day.toString())
    val id = e.getInt("id")
    if (occurrences(JSONObject(e.toString()).put("skip", skip), startOf(e).toLocalDate()).any()) Store.update("calendar", id, JSONObject().put("skip", skip))
    else Store.remove("calendar", id)
}

/** Gewählter Eintrag aus "plans" bzw. "lists" ([key] "plan" bzw. "list"), sonst der erste; null: es gibt keinen. */
fun selectedGroup(ctx: Context, kind: String, key: String): JSONObject? {
    val selected = Agent.prefs(ctx).getInt(key, 0)
    return Store.list(kind).let { all -> all.find { it.getInt("id") == selected } ?: all.firstOrNull() }
}

/** Offene Aufgaben, die bis einschließlich [day] fällig sind, die ältesten zuerst. */
fun dueTasks(tasks: List<JSONObject>, day: LocalDate): List<JSONObject> =
    tasks.filter { !it.optBoolean("done") && it.has("due") && it.getString("due") <= day.toString() }.sortedBy { it.getString("due") }

/** Wochentag zu einem Eintrag aus [Store.DAYS], kurz (Mo) oder ausgeschrieben (Montag). */
fun dayName(day: String, full: Boolean = false): String {
    val d = DayOfWeek.of(Store.DAYS.indexOf(day) + 1)
    return if (full) d.getDisplayName(TextStyle.FULL, Language.current.locale) else tr(day, d.name.take(3).lowercase().replaceFirstChar(Char::uppercase))
}
