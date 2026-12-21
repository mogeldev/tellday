package app.planer

import android.content.ContentValues
import android.database.sqlite.SQLiteDatabase
import androidx.compose.runtime.mutableIntStateOf
import org.json.JSONObject
import java.io.File
import java.time.LocalDateTime
import java.time.ZoneId

/**
 * Alle Einträge in SQLite: Tabelle items(id, kind, data), data = Felder des Eintrags als JSON.
 * UI und KI-Agent arbeiten auf denselben Funktionen.
 */
object Store {
    val KINDS = listOf("lists", "shopping", "plans", "fitness", "calendar", "notes")
    val DAYS = listOf("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So")
    val EXERCISES = listOf(
        "Kniebeuge", "Kreuzheben", "Bankdrücken", "Schulterdrücken", "Klimmzüge", "Rudern (Langhantel)",
        "Liegestütze", "Dips", "Ausfallschritte", "Beinpresse", "Bizepscurls", "Trizepsdrücken",
        "Plank", "Crunches", "Burpees", "Seilspringen", "Laufen", "Radfahren", "Rudergerät", "Dehnen",
    )
    private val REQUIRED = mapOf(
        "lists" to listOf("name"),
        "shopping" to listOf("name"),
        "plans" to listOf("name"),
        "fitness" to listOf("exercise", "day"),
        "calendar" to listOf("title", "start"),
        "notes" to emptyList(), // Titel oder Text, siehe validate
    )

    /** Artikel gehören zu einer Einkaufsliste, Übungen zu einem Trainingsplan: [key] im Eintrag ist die id in [kind]. */
    private class Group(val kind: String, val key: String, val defaultName: String)
    private val GROUPS = mapOf("shopping" to Group("lists", "list", "Einkaufsliste"), "fitness" to Group("plans", "plan", "Mein Plan"))

    private var db: SQLiteDatabase? = null

    /** Compose beobachtet diesen Zähler: jede Änderung zeichnet die UI neu. */
    val version = mutableIntStateOf(0)

    /** Läuft nach jeder Kalender-Änderung (Erinnerungen neu planen). */
    var onChange: () -> Unit = {}

    @Synchronized
    fun load(f: File) {
        if (db?.path == f.path) return
        db?.close()
        f.parentFile?.mkdirs() // databases/ existiert beim ersten Start noch nicht
        db = SQLiteDatabase.openOrCreateDatabase(f, null).apply {
            // AUTOINCREMENT: gelöschte IDs werden nie wiederverwendet (der Agent merkt sich IDs)
            execSQL("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, data TEXT NOT NULL)")
        }
        // Einträge aus Versionen mit nur einer Liste und einem Plan übernehmen; ohne validate, damit alte Werte den Start nicht verhindern
        for ((kind, g) in GROUPS) {
            val old = list(kind).filter { !it.has(g.key) }
            if (old.isEmpty()) continue
            val group = list(g.kind).firstOrNull() ?: newGroup(g)
            old.forEach { write(kind, it.getInt("id"), it.put(g.key, group.getInt("id"))) }
        }
    }

    private fun db() = db ?: error("Store nicht geladen")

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
        validate(kind, item)
        complete(kind, item)
        val id = db().insertOrThrow("items", null, ContentValues().apply { put("kind", kind); put("data", item.toString()) })
        changed(kind)
        return item.put("id", id.toInt())
    }

    @Synchronized
    fun update(kind: String, id: Int, fields: JSONObject): JSONObject? {
        val merged = list(kind).find { it.getInt("id") == id } ?: return null
        merged.remove("id")
        fields.keys().forEach {
            when {
                it == "id" -> {}
                fields.isNull(it) -> merged.remove(it) // null entfernt das Feld
                else -> merged.put(it, fields.get(it))
            }
        }
        validate(kind, merged)
        complete(kind, merged)
        write(kind, id, merged)
        changed(kind)
        return merged.put("id", id)
    }

    /** Eine Einkaufsliste nimmt ihre Artikel mit, ein Trainingsplan seine Übungen. */
    @Synchronized
    fun remove(kind: String, id: Int): Boolean {
        checkKind(kind)
        val db = db()
        db.beginTransaction()
        try {
            if (db.delete("items", "id = ? AND kind = ?", arrayOf("$id", kind)) == 0) return false
            for ((child, g) in GROUPS) if (g.kind == kind) list(child).filter { it.optInt(g.key) == id }
                .forEach { db.delete("items", "id = ?", arrayOf(it.getString("id"))) }
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
        changed(kind)
        return true
    }

    private fun write(kind: String, id: Int, item: JSONObject) {
        item.remove("id")
        db().update("items", ContentValues().apply { put("data", item.toString()) }, "id = ? AND kind = ?", arrayOf("$id", kind))
    }

    private fun newGroup(g: Group) = add(g.kind, JSONObject().put("name", g.defaultName))

    /** Felder, die der Store selbst setzt: letzte Änderung einer Notiz (danach sortiert die Übersicht), Liste/Plan, wenn eindeutig. */
    private fun complete(kind: String, item: JSONObject) {
        if (kind == "notes") item.put("edited", LocalDateTime.now().withNano(0).toString())
        val g = GROUPS[kind] ?: return
        if (item.has(g.key)) return
        val groups = list(g.kind)
        require(groups.size <= 1) { "Feld '${g.key}' fehlt, vorhanden: $groups" }
        item.put(g.key, (groups.firstOrNull() ?: newGroup(g)).getInt("id"))
    }

    private fun checkKind(kind: String) = require(kind in KINDS) { "Unbekannte Liste '$kind', erlaubt: $KINDS" }

    private fun validate(kind: String, item: JSONObject) {
        REQUIRED.getValue(kind).forEach { require(item.optString(it).isNotBlank()) { "Feld '$it' fehlt" } }
        if (kind == "notes") require(item.optString("title").isNotBlank() || item.optString("text").isNotBlank()) { "Feld 'title' oder 'text' fehlt" }
        if (kind == "calendar") requireNotNull(eventMillis(item)) { "start muss das Format yyyy-MM-ddTHH:mm haben" }
        // Text wie "8-12" zeigt die Oberfläche sonst als 0 an
        val numbers = listOf("remind_min") + if (kind == "fitness") listOf("sets", "reps", "weight") else emptyList()
        numbers.forEach { if (item.has(it)) require(item.opt(it) is Number) { "$it muss eine Zahl sein" } }
        if (kind == "fitness") require(item.getString("day") in DAYS) { "day muss einer von $DAYS sein" }
        val g = GROUPS[kind] ?: return
        if (item.has(g.key)) require(list(g.kind).any { it.get("id") == item.get(g.key) }) { "${g.key} muss die id eines Eintrags aus '${g.kind}' sein" }
    }

    private fun changed(kind: String) {
        version.intValue++
        if (kind == "calendar") onChange()
    }
}

/** Startzeit eines Termins in Epoch-Millis, null bei ungültigem Format. */
fun eventMillis(e: JSONObject): Long? = runCatching {
    LocalDateTime.parse(e.getString("start")).atZone(ZoneId.systemDefault()).toInstant().toEpochMilli()
}.getOrNull()
