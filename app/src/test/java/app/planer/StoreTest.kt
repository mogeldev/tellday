package app.planer

import android.database.sqlite.SQLiteDatabase
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import java.io.File
import java.time.LocalDate

@RunWith(RobolectricTestRunner::class)
class StoreTest {
    @Test
    fun crudValidationAndPersistence() {
        val f = File.createTempFile("planer", ".db").apply { delete() }
        Store.load(f)
        val milk = Store.add("shopping", JSONObject().put("name", "Milch"))
        val note = Store.add("notes", JSONObject().put("text", "x"))
        assertNotEquals(milk.getInt("id"), note.getInt("id"))

        val upd = Store.update("shopping", milk.getInt("id"), JSONObject().put("done", true).put("id", 99))!!
        assertEquals(milk.getInt("id"), upd.getInt("id")) // id bleibt unveränderlich
        assertTrue(Store.list("shopping")[0].getBoolean("done"))

        assertTrue(Store.remove("notes", note.getInt("id")))
        assertFalse(Store.remove("notes", note.getInt("id")))

        // Ungültige Eingaben (z. B. vom LLM) werden abgelehnt und ändern nichts
        assertThrows(IllegalArgumentException::class.java) { Store.add("calendar", JSONObject().put("title", "x").put("start", "morgen")) }
        assertThrows(IllegalArgumentException::class.java) { Store.add("fitness", JSONObject().put("exercise", "Plank").put("day", "Montag")) }
        assertThrows(IllegalArgumentException::class.java) { Store.add("fitness", JSONObject().put("exercise", "Plank").put("day", "Mo").put("reps", "8-12")) }
        assertThrows(IllegalArgumentException::class.java) { Store.update("shopping", milk.getInt("id"), JSONObject().put("name", "")) }
        assertThrows(IllegalArgumentException::class.java) { Store.list("bogus") }
        assertEquals("Milch", Store.list("shopping")[0].getString("name"))

        val ev = Store.add("calendar", JSONObject().put("title", "Arzt").put("start", "2026-12-24T09:30").put("remind_min", 30).put("note", JSONObject.NULL))
        assertFalse(ev.has("note")) // null beim Anlegen wird verworfen
        assertFalse(Store.update("calendar", ev.getInt("id"), JSONObject().put("remind_min", JSONObject.NULL))!!.has("remind_min"))

        // Neu laden von Platte
        Store.load(File.createTempFile("andere", ".db").apply { delete() })
        Store.load(f)
        assertEquals(1, Store.list("shopping").size)
        assertEquals(1, Store.list("calendar").size)
        assertEquals(0, Store.list("notes").size)
        val next = Store.add("notes", JSONObject().put("text", "y")).getInt("id")
        assertTrue(next > note.getInt("id")) // IDs werden nach Neustart nicht wiederverwendet
    }

    @Test
    fun oneBadEntryNeverMakesAListUnreadable() {
        Store.load(File.createTempFile("emoji", ".db").apply { delete() })
        val change = mutableListOf<Change>()
        val task = Store.record(change) { Store.add("tasks", JSONObject().put("title", "Kino \uD83C")) }.getInt("id") // halbes Emoji
        Store.update("tasks", task, JSONObject().put("note", "\uD83C"))
        assertEquals("Kino ?", Store.list("tasks").single().getString("title"))
        assertThrows(IllegalArgumentException::class.java) { Store.add("notes", JSONObject().put("text", "x".repeat(600_000))) } // Zeilen über 2 MB liest Android nicht
        assertEquals(0, Store.list("notes").size)
        Store.remove("tasks", task)
        val undo = mutableListOf<Change>()
        Store.record(undo) { Store.add("tasks", JSONObject().put("title", "\uD83C")) }
        assertTrue(Store.undo(undo)) // auch rückgängig zu machen
    }

    @Test
    fun aRejectedChangeEndsTheRecording() {
        Store.load(File.createTempFile("record", ".db").apply { delete() })
        val agent = mutableListOf<Change>()
        assertThrows(IllegalArgumentException::class.java) { Store.record(agent) { Store.add("tasks", JSONObject()) } }
        Store.add("tasks", JSONObject().put("title", "vom Nutzer")) // gehört nicht zu „Änderungen rückgängig machen“ der KI
        assertEquals(0, agent.size)
    }

    private fun exercise(plan: Int? = null) = JSONObject().put("exercise", "Plank").put("day", "Mo").put("plan", plan)

    @Test
    fun exercisesBelongToAPlanAndGoWithIt() {
        Store.load(File.createTempFile("plans", ".db").apply { delete() })
        val first = Store.add("fitness", exercise()).getInt("plan") // ohne Plan: legt den ersten an
        assertEquals("Mein Plan", Store.list("plans").single().getString("name"))
        assertEquals(first, Store.add("fitness", exercise()).getInt("plan"))
        val second = Store.add("plans", JSONObject().put("name", "Beine")).getInt("id")
        assertThrows(IllegalArgumentException::class.java) { Store.add("fitness", exercise()) } // mehrdeutig
        assertThrows(IllegalArgumentException::class.java) { Store.add("fitness", exercise(999)) }
        val kept = Store.add("fitness", exercise(second)).getInt("id")
        assertTrue(Store.remove("plans", first))
        assertEquals(listOf(kept), Store.list("fitness").map { it.getInt("id") })
    }

    @Test
    fun shoppingItemsBelongToAListAndGoWithIt() {
        Store.load(File.createTempFile("lists", ".db").apply { delete() })
        fun item(list: Int?) = JSONObject().put("name", "Milch").put("list", list)
        val first = Store.add("shopping", item(null)).getInt("list")
        val second = Store.add("lists", JSONObject().put("name", "Baumarkt")).getInt("id")
        val plan = Store.add("plans", JSONObject().put("name", "Beine")).getInt("id")
        assertThrows(IllegalArgumentException::class.java) { Store.add("shopping", item(null)) } // mehrdeutig
        assertThrows(IllegalArgumentException::class.java) { Store.add("shopping", item(plan)) } // id eines Plans, keine Liste
        val moved = Store.add("shopping", item(first)).getInt("id")
        Store.update("shopping", moved, JSONObject().put("list", second))
        assertTrue(Store.remove("lists", first))
        assertEquals(listOf(moved), Store.list("shopping").map { it.getInt("id") })
        assertEquals(1, Store.list("plans").size)
    }

    @Test
    fun entriesFromOldVersionsMoveIntoAListAndAPlan() {
        val f = File.createTempFile("old", ".db").apply { delete() }
        SQLiteDatabase.openOrCreateDatabase(f, null).use {
            it.execSQL("CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, data TEXT NOT NULL)")
            it.execSQL("""INSERT INTO items (kind, data) VALUES ('fitness', '{"exercise":"Dips","day":"Di","reps":"8-12"}'), ('fitness', '{"exercise":"Plank","day":"Mo"}'), ('shopping', '{"name":"Milch","done":true}')""")
        }
        repeat(2) { // zweiter Start ändert nichts mehr
            Store.load(f)
            val plan = Store.list("plans").single().getInt("id")
            assertEquals(listOf("Dips" to plan, "Plank" to plan), Store.list("fitness").map { it.getString("exercise") to it.getInt("plan") })
            val milk = Store.list("shopping").single()
            assertTrue(milk.getBoolean("done"))
            assertEquals(Store.list("lists").single().getInt("id"), milk.getInt("list"))
            Store.load(File.createTempFile("andere", ".db").apply { delete() })
        }
    }

    @Test
    fun notesNeedTitleOrTextAndRememberLastEdit() {
        Store.load(File.createTempFile("notes", ".db").apply { delete() })
        assertThrows(IllegalArgumentException::class.java) { Store.add("notes", JSONObject().put("title", " ").put("text", "")) }
        val n = Store.add("notes", JSONObject().put("title", "Nur Titel").put("text", "").put("edited", "2020-01-01T00:00:00"))
        assertTrue(n.getString("edited") > "2026") // setzt immer die App, nie der Aufrufer
        val upd = Store.update("notes", n.getInt("id"), JSONObject().put("text", "x").put("edited", "2020-01-01T00:00:00"))!!
        assertTrue(upd.getString("edited") > "2026")
        assertFalse(Store.add("shopping", JSONObject().put("name", "Milch")).has("edited"))
    }

    private fun event(start: String, repeat: String? = null, until: String? = null) =
        JSONObject().put("title", "x").put("start", start).put("repeat", repeat).put("until", until)

    private fun days(e: JSONObject, from: String, to: String) = agenda(listOf(e), LocalDate.parse(from), LocalDate.parse(to)).map { it.first.toLocalDate().toString() }

    @Test
    fun repeatingEventsFallOnTheRightDays() {
        assertEquals(listOf("2026-01-05"), days(event("2026-01-05T09:00"), "2026-01-01", "2026-12-31"))
        assertEquals(listOf("2026-01-05", "2026-01-12"), days(event("2026-01-05T09:00", "weekly"), "2025-12-01", "2026-01-18")) // nichts vor dem ersten
        assertEquals(listOf("2027-03-08", "2027-03-22"), days(event("2026-01-12T09:00", "biweekly"), "2027-03-01", "2027-03-31"))
        assertEquals(listOf("2026-01-31", "2026-02-28", "2026-03-31", "2026-04-30"), days(event("2026-01-31T09:00", "monthly"), "2026-01-01", "2026-05-30"))
        assertEquals(listOf("2027-02-28", "2028-02-29"), days(event("2024-02-29T09:00", "yearly"), "2027-01-01", "2028-12-31"))
        assertEquals(listOf("2026-03-01", "2026-03-02"), days(event("2020-01-01T09:00", "daily", "2026-03-02"), "2026-03-01", "2026-03-31")) // bis einschließlich
        // So fragt der Termin-Dialog, bevor ein Ende gewählt ist
        assertEquals(listOf("2026-01-05"), days(event("2026-01-05T09:00", "monthly").put("until", JSONObject.NULL).put("skip", JSONObject.NULL), "2026-01-01", "2026-01-31"))
        // Jeder Tag einzeln gefragt ergibt dasselbe wie der ganze Zeitraum
        for (r in Repeat.entries) {
            val e = event("2024-01-31T23:30", r.key)
            val single = generateSequence(LocalDate.of(2024, 1, 1)) { it.plusDays(1) }.takeWhile { it.year < 2027 }.flatMap { days(e, "$it", "$it") }.toList()
            assertEquals(r.key, days(e, "2024-01-01", "2026-12-31"), single)
        }
    }

    @Test
    fun singleDaysOfASeriesCanBeDeleted() {
        Store.load(File.createTempFile("skip", ".db").apply { delete() })
        val id = Store.add("calendar", event("2026-01-05T09:00", "weekly", "2026-01-19")).getInt("id")
        fun e() = Store.list("calendar").single()
        skipOccurrence(e(), LocalDate.of(2026, 1, 12))
        assertEquals(listOf("2026-01-05", "2026-01-19"), days(e(), "2026-01-01", "2026-12-31"))
        skipOccurrence(e(), LocalDate.of(2026, 1, 5))
        assertThrows(IllegalArgumentException::class.java) { Store.update("calendar", id, JSONObject().put("until", "2026-01-12")) } // nichts mehr übrig
        skipOccurrence(e(), LocalDate.of(2026, 1, 19))
        assertEquals(0, Store.list("calendar").size)
    }

    @Test
    fun invalidSeriesTasksAndMemoriesAreRejected() {
        Store.load(File.createTempFile("valid", ".db").apply { delete() })
        fun rejected(kind: String, item: JSONObject) { assertThrows("$item", IllegalArgumentException::class.java) { Store.add(kind, item) } }
        rejected("calendar", JSONObject().put("start", "2026-01-05T09:00")) // ohne Titel stürzte der Kalender ab
        // Damit könnte der Wecker nicht rechnen, die App stürzte bei jedem Start ab oder hinge
        rejected("calendar", event("+999999999-12-31T23:59"))
        rejected("calendar", event("2026-01-05T09:00", "daily").put("remind_min", 153722867280912L))
        rejected("tasks", JSONObject().put("title", "x").put("remind_at", "+999999999-12-31T23:59"))
        rejected("calendar", event("2026-01-05T09:00", "manchmal"))
        rejected("calendar", event("2026-01-05T09:00", "weekly", "2026-01-04"))
        rejected("calendar", event("2026-01-05T09:00", "weekly", "bald"))
        rejected("calendar", event("2026-01-05T09:00", "weekly").put("skip", "2026-01-12"))
        rejected("tasks", JSONObject().put("due", "2026-01-05"))
        rejected("tasks", JSONObject().put("title", "x").put("due", "2026-01-05T10:00"))
        rejected("tasks", JSONObject().put("title", "x").put("remind_at", "2026-01-05"))
        rejected("memory", JSONObject().put("text", "x".repeat(MAX_MEMORY + 1)))
        assertTrue(Store.KINDS.all { Store.list(it).isEmpty() })
        Store.add("tasks", JSONObject().put("title", "x").put("due", "2026-01-05").put("remind_at", "2026-01-05T08:00"))
    }

    @Test
    fun repeatingTasksMoveToTheirNextDayWhenDone() {
        Store.load(File.createTempFile("repeat", ".db").apply { delete() })
        fun task(due: Any?, repeat: String?, remind: String? = null) = Store.add("tasks", JSONObject().put("title", "x").put("due", due?.toString()).put("repeat", repeat).put("remind_at", remind)).getInt("id")
        fun change(id: Int, key: String, value: Any) = Store.update("tasks", id, JSONObject().put(key, value))!!
        fun done(id: Int) = change(id, "done", true).also { assertFalse(it.optBoolean("done")) }.getString("due")

        // Der 31. wird im Februar zum 28., im März aber wieder zum 31. Die Erinnerung behält ihren Abstand
        val rent = task("2030-01-31", "monthly", "2030-01-30T18:00")
        assertEquals(listOf("2030-02-28", "2030-03-31", "2030-04-30"), List(3) { done(rent) })
        assertEquals("2030-04-29T18:00", Store.list("tasks").single().getString("remind_at"))
        change(rent, "due", "2030-05-10") // verschoben: Ab hier zählt der neue Tag
        assertEquals("2030-06-10", done(rent))
        assertEquals("2030-04-01", done(task("2030-01-01", "quarterly")))

        // Zu spät erledigt: nicht alle verpassten Tage nachholen, aber im Takt bleiben
        val today = LocalDate.now()
        assertEquals("${today.plusDays(4)}", done(task(today.minusDays(10), "weekly")))
        assertEquals("${today.plusDays(1)}", done(task(today, "daily")))

        assertTrue(change(task("2030-01-01", null), "done", true).getBoolean("done")) // ohne Wiederholung wie bisher
        val reminded = task(null, "weekly", "2030-01-05T18:00")
        assertEquals("2030-01-05", Store.list("tasks").first { it.getInt("id") == reminded }.getString("due"))
        assertThrows(IllegalArgumentException::class.java) { task(null, "weekly") }
        assertThrows(IllegalArgumentException::class.java) { task("2030-01-01", "manchmal") }
        assertFalse(change(rent, "due", JSONObject.NULL).run { remove("remind_at"); has("series_start") && !has("due") })
        val undated = task("2030-01-01", "weekly")
        assertFalse(change(undated, "due", JSONObject.NULL).has("repeat")) // ohne Tag endet die Wiederholung
        assertTrue(change(undated, "done", true).getBoolean("done"))
    }

    @Test
    fun aMovedReminderEndsThePostponedOne() {
        val id = Store.add("tasks", JSONObject().put("title", "x").put("remind_at", "2030-01-01T09:00")).getInt("id")
        fun after(key: String, value: Any) = Store.update("tasks", id, JSONObject().put("snoozed", "2030-01-01T10:00")).let { Store.update("tasks", id, JSONObject().put(key, value))!!.has("snoozed") }
        assertTrue(after("title", "y"))
        assertTrue(after("remind_at", "2030-01-01T09:00")) // nichts geändert
        assertFalse(after("remind_at", "2030-01-02T09:00"))
        assertFalse(after("remind_at", JSONObject.NULL))
    }

    @Test
    fun aBackupReplacesAllEntriesAndCanBeUndone() {
        val f = File.createTempFile("replace", ".db").apply { delete() }
        Store.load(f)
        fun all() = Store.export().toString()
        val list = Store.add("lists", JSONObject().put("name", "Markt")).getInt("id")
        Store.add("shopping", JSONObject().put("name", "Milch").put("list", list))
        // Von einer älteren Version: Wiederholungen als Text, eine Aufgabe mit wirkungslosem repeat
        SQLiteDatabase.openDatabase(f.path, null, 0).use { it.execSQL("""INSERT INTO items (kind, data) VALUES ('plans', '{"name":"A"}'), ('fitness', '{"exercise":"Dips","day":"Di","reps":"8-12","plan":3}'), ('tasks', '{"title":"alt","repeat":"manchmal"}')""") }
        val backup = all()

        Store.remove("lists", list)
        val other = Store.add("lists", JSONObject().put("name", "Neu")).getInt("id")
        Store.add("shopping", JSONObject().put("name", "Brot").put("list", other))
        val before = all()
        val changes = mutableListOf<Change>()
        assertEquals(0, Store.record(changes) { Store.replaceAll(JSONArray(backup)) })
        assertEquals(backup, all()) // mit denselben IDs
        assertTrue(Store.undo(changes))
        assertEquals(before, all())

        // Was die Oberfläche abstürzen ließe, bleibt draußen, der Rest kommt an
        val broken = """[{"id":1,"kind":"calendar","data":{"title":"x","start":"bald"}},{"id":2,"kind":"shopping","data":{"name":"ohne Liste"}},{"id":3,"kind":"neu","data":{}},{"id":4,"kind":"notes","data":{"text":"gut"}}]"""
        assertEquals(3, Store.replaceAll(JSONArray(broken)))
        assertEquals(listOf("gut"), Store.list("notes").map { it.getString("text") })
        assertThrows(Exception::class.java) { Store.replaceAll(JSONArray("""[{"id":9,"kind":"notes","data":{"text":"a"}},{"id":9,"kind":"notes","data":{"text":"b"}}]""")) }
        assertEquals(listOf("gut"), Store.list("notes").map { it.getString("text") }) // ganz oder gar nicht
        // Alte Einträge lassen sich weiter abhaken
        Store.replaceAll(JSONArray(backup))
        assertTrue(Store.update("tasks", Store.list("tasks").single().getInt("id"), JSONObject().put("done", true))!!.getBoolean("done"))
    }

    @Test
    fun undoRestoresEverythingButLaterChanges() {
        Store.load(File.createTempFile("undo", ".db").apply { delete() })
        fun all() = Store.KINDS.associateWith { k -> Store.list(k).map { it.toString() } }
        val list = Store.add("lists", JSONObject().put("name", "Markt")).getInt("id")
        val milk = Store.add("shopping", JSONObject().put("name", "Milch").put("list", list)).getInt("id")
        Store.add("shopping", JSONObject().put("name", "Brot").put("list", list))
        val before = all()

        // Liste samt Artikeln löschen und zurückholen, mit denselben IDs
        val deleted = mutableListOf<Change>()
        Store.record(deleted) { Store.remove("lists", list) }
        assertEquals(0, Store.list("shopping").size)
        assertTrue(Store.undo(deleted))
        assertEquals(before, all())

        // Mehrere Schritte am selben Eintrag, dazu neue Liste mit Inhalt
        val steps = mutableListOf<Change>()
        Store.record(steps) { Store.update("shopping", milk, JSONObject().put("qty", "1 l")) }
        Store.record(steps) { Store.update("shopping", milk, JSONObject().put("qty", "2 l").put("done", true)) }
        val new = Store.record(steps) { Store.add("lists", JSONObject().put("name", "Neu")) }.getInt("id")
        Store.record(steps) { Store.add("shopping", JSONObject().put("name", "Kerze").put("list", new)) }
        Store.record(steps) { Store.add("fitness", exercise()) } // legt nebenbei "Mein Plan" an
        assertTrue(Store.undo(steps))
        assertEquals(before, all())

        // Der Nutzer war inzwischen selbst dran: Seine Änderungen bleiben
        val agent = mutableListOf<Change>()
        Store.record(agent) { Store.update("shopping", milk, JSONObject().put("qty", "3 l")) }
        val gift = Store.record(agent) { Store.add("lists", JSONObject().put("name", "Geschenke")) }.getInt("id")
        Store.update("shopping", milk, JSONObject().put("done", true))
        Store.add("shopping", JSONObject().put("name", "Buch").put("list", gift))
        assertFalse(Store.undo(agent))
        assertEquals("3 l", Store.list("shopping").first().getString("qty"))
        assertEquals(2, Store.list("lists").size)

        // Artikel zurückholen, dessen Liste es nicht mehr gibt: bleibt weg statt unsichtbar in der Datenbank
        val orphan = mutableListOf<Change>()
        Store.record(orphan) { Store.remove("shopping", milk) }
        Store.remove("lists", list)
        assertFalse(Store.undo(orphan))
        assertEquals(listOf("Buch"), Store.list("shopping").map { it.getString("name") })
    }

    @Test
    fun manyAreDeletedWithOneChangeAndCanBeRestored() {
        Store.load(File.createTempFile("bulk", ".db").apply { delete() })
        val ids = (1..3).map { Store.add("tasks", JSONObject().put("title", "$it")).getInt("id") }
        val told = mutableListOf<String>()
        Store.onChange = { told += it }
        val deleted = mutableListOf<Change>()
        Store.record(deleted) { Store.removeAll("tasks", ids.take(2) + 999) }
        assertEquals(listOf("tasks"), told)
        assertEquals(listOf(ids[2]), Store.list("tasks").map { it.getInt("id") })
        assertTrue(Store.undo(deleted))
        assertEquals(ids, Store.list("tasks").map { it.getInt("id") })
        assertFalse(Store.removeAll("tasks", listOf(999)))
        Store.onChange = {}
    }

    @Test
    fun widgetShowsTheDay() {
        Store.load(File.createTempFile("widget", ".db").apply { delete() })
        val monday = LocalDate.of(2026, 12, 21)
        assertEquals(emptyList<String>(), TodayWidget.lines(monday, null))
        Store.add("calendar", event("2026-12-21T18:00").put("title", "Kino"))
        Store.add("calendar", event("2026-12-07T09:05", "biweekly").put("title", "Müll"))
        Store.add("calendar", event("2026-12-22T09:00"))
        Store.add("tasks", JSONObject().put("title", "Steuer").put("due", "2026-12-20"))
        Store.add("tasks", JSONObject().put("title", "Miete").put("due", "2026-12-21"))
        Store.add("tasks", JSONObject().put("title", "Fertig").put("due", "2026-12-20").put("done", true))
        Store.add("tasks", JSONObject().put("title", "Später").put("due", "2026-12-22"))
        Store.add("tasks", JSONObject().put("title", "Irgendwann"))
        val plan = Store.add("fitness", exercise()).getInt("plan")
        Store.add("shopping", JSONObject().put("name", "Milch"))
        assertEquals(listOf("09:05  Müll", "18:00  Kino", "☐  Steuer (überfällig)", "☐  Miete", "Training: eine Übung", "Einkauf: 1 offen"), TodayWidget.lines(monday, plan))
    }

    @Test
    fun toolDefinitionsAreValidJson() {
        assertEquals(10, TOOLS.length())
        for (i in 0 until TOOLS.length()) {
            val p = TOOLS.getJSONObject(i).getJSONObject("function").getJSONObject("parameters").getJSONObject("properties")
            // Ohne properties zeigt OpenAI dem Modell das Objekt nicht, bei leeren lassen andere Anbieter kein einziges Feld durch
            p.keys().forEach { k -> p.getJSONObject(k).let { if (it.getString("type") == "object") assertTrue(k, it.getJSONObject("properties").length() > 0) } }
        }
    }
}
