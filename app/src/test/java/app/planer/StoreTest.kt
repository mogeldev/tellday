package app.planer

import android.database.sqlite.SQLiteDatabase
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import java.io.File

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

    @Test
    fun toolDefinitionsAreValidJson() {
        assertEquals(9, TOOLS.length())
        for (i in 0 until TOOLS.length()) assertTrue(TOOLS.getJSONObject(i).getJSONObject("function").has("parameters"))
    }
}
