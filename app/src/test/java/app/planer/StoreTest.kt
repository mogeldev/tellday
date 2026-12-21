package app.planer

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

    @Test
    fun toolDefinitionsAreValidJson() {
        assertEquals(9, TOOLS.length())
        for (i in 0 until TOOLS.length()) assertTrue(TOOLS.getJSONObject(i).getJSONObject("function").has("parameters"))
    }
}
