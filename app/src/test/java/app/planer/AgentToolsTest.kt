package app.planer

import android.app.AlarmManager
import android.app.NotificationManager
import android.content.Intent
import android.os.Looper
import kotlinx.coroutines.Job
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import java.io.File
import java.net.ServerSocket
import java.net.URL
import java.time.LocalDateTime
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.concurrent.thread

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34]) // ohne Angabe nimmt Robolectric hier ein Alt-SDK ohne setExactAndAllowWhileIdle; 35 bräuchte Java 21
class AgentToolsTest {
    private val app = RuntimeEnvironment.getApplication()

    @Test
    fun reminderIsScheduledBeforeStart() {
        Store.load(File.createTempFile("remind", ".db").apply { delete() })
        val start = LocalDateTime.now().plusHours(2).withSecond(0).withNano(0)
        val e = Store.add("calendar", JSONObject().put("title", "Arzt").put("start", start.toString()).put("remind_min", 30))
        Notify.sync(app)
        val alarm = shadowOf(app.getSystemService(AlarmManager::class.java)).nextScheduledAlarm
        assertEquals(eventMillis(e)!! - 30 * 60_000L, alarm!!.triggerAtMs)
    }

    @Test
    fun onlyTheNextHundredRemindersGetAnAlarm() {
        Store.onChange = {}
        Store.load(File.createTempFile("many", ".db").apply { delete() })
        val start = LocalDateTime.now().plusDays(1).withSecond(0).withNano(0)
        for (i in 120 downTo 1) Store.add("calendar", JSONObject().put("title", "$i").put("start", start.plusDays(i.toLong()).toString()).put("remind_min", 0))
        Notify.sync(app)
        val alarms = shadowOf(app.getSystemService(AlarmManager::class.java)).scheduledAlarms
        assertEquals(100, alarms.size)
        val events = Store.list("calendar").map { eventMillis(it)!! }.sorted()
        assertEquals(events.take(100), alarms.map { it.triggerAtMs }.sorted())
    }

    @Test
    fun missedReminderIsShownAfterRebootButNotAfterTimezoneChange() {
        Store.load(app.getDatabasePath("planer.db")) // dieselbe Datei öffnet initApp im Receiver
        val soon = LocalDateTime.now().plusHours(1).withSecond(0).withNano(0)
        Store.add("calendar", JSONObject().put("title", "verpasst").put("start", soon.toString()).put("remind_min", 120))
        Store.add("calendar", JSONObject().put("title", "vorbei").put("start", soon.minusHours(3).toString()).put("remind_min", 10))
        Store.add("calendar", JSONObject().put("title", "ohne Erinnerung").put("start", soon.toString()))
        val shown = shadowOf(app.getSystemService(NotificationManager::class.java))
        AlarmReceiver().onReceive(app, Intent(Intent.ACTION_TIMEZONE_CHANGED))
        assertEquals(0, shown.size())
        AlarmReceiver().onReceive(app, Intent(Intent.ACTION_BOOT_COMPLETED))
        assertEquals(1, shown.size())
    }

    /** Mini-LLM-Server: beantwortet Anfragen der Reihe nach mit (Status, Body) und merkt sich die Anfragen. */
    private fun llm(requests: MutableList<String>, vararg replies: Pair<Int, String>): String {
        val server = ServerSocket(0)
        thread(isDaemon = true) {
            for ((status, body) in replies) server.accept().use { s ->
                val input = s.getInputStream()
                val head = StringBuilder()
                while (!head.endsWith("\r\n\r\n")) head.append(input.read().toChar())
                val length = Regex("(?i)content-length: (\\d+)").find(head)!!.groupValues[1].toInt()
                requests += String(input.readNBytes(length))
                val bytes = body.toByteArray()
                s.getOutputStream().write("HTTP/1.1 $status X\r\nContent-Length: ${bytes.size}\r\nConnection: close\r\n\r\n".toByteArray() + bytes)
            }
        }
        return "http://127.0.0.1:${server.localPort}"
    }

    private fun await(job: Job) {
        while (!job.isCompleted) { shadowOf(Looper.getMainLooper()).idle(); Thread.sleep(5) }
    }

    @Test
    fun failedRoundKeepsFinishedToolCallsAndDropsOldImages() {
        Store.onChange = {}
        Store.load(File.createTempFile("send", ".db").apply { delete() })
        Agent.history.clear()
        repeat(3) {
            val image = JSONObject().put("type", "image_url").put("image_url", JSONObject().put("url", "data:image/jpeg;base64,AAAA"))
            Agent.history.add(JSONObject().put("role", "user").put("content", JSONArray().put(JSONObject().put("type", "text").put("text", "Foto $it")).put(image)))
        }
        val call = """{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function",
            "function":{"name":"add_item","arguments":"{\"kind\":\"shopping\",\"item\":{\"name\":\"Milch\"}}"}}]}}]}"""
        val done = """{"choices":[{"message":{"role":"assistant","content":"Steht schon drauf."}}]}"""
        val requests = CopyOnWriteArrayList<String>()
        Agent.prefs(app).edit().putString("base_url", llm(requests, 200 to call, 500 to "kaputt", 200 to done)).commit()

        await(Agent.send(app, "Milch auf die Liste"))
        assertTrue(Agent.error!!.contains("500"))
        assertEquals(1, Store.list("shopping").size)
        assertEquals(listOf("user", "user", "user", "user", "assistant", "tool"), Agent.history.map { it.getString("role") })
        assertEquals("[Bild] Foto 0", Agent.history[0].getString("content")) // nur die letzten 3 Nachrichten behalten Bilder
        assertTrue(Agent.history[1].get("content") is JSONArray)

        // Die nächste Anfrage enthält den erledigten Schritt, das Modell legt also nichts doppelt an
        await(Agent.send(app, "Nochmal"))
        assertNull(Agent.error)
        assertTrue(requests.last().contains("tool_call_id"))
        assertEquals("Steht schon drauf.", Agent.history.last().getString("content"))
        Agent.clear()
    }

    @Test
    fun fetchOnlyOpensAddressesFromSearchOrUser() {
        Agent.clear()
        fun blocked(url: String) = Agent.runTool(app, "fetch_url", JSONObject().put("url", url).toString()).contains("Nur Adressen erlaubt")
        assertTrue(blocked("https://evil.invalid/?d=geheime+Notiz"))
        Agent.history.add(JSONObject().put("role", "user").put("content", "Lies bitte rezepte.invalid/curry"))
        assertFalse(blocked("https://www.rezepte.invalid/curry/"))
        assertTrue(blocked("https://rezepte.invalid/curry?d=geheime+Notiz"))
        parseResults("""<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Ftreffer.invalid%2Fa&amp;rut=1">A</a>""")
        assertFalse(blocked("https://treffer.invalid/a"))
        Agent.clear()
        assertTrue(blocked("https://treffer.invalid/a"))
    }

    @Test
    fun searchResultWithoutSnippetDoesNotShiftTheOthers() {
        fun hit(name: String, snippet: String?) = """<a rel="nofollow" class="result__a" href="https://$name.invalid/">$name</a>""" +
            snippet?.let { """<a class="result__snippet" href="x">$it</a>""" }.orEmpty()
        assertEquals(
            "a\nhttps://a.invalid/\nText A\n\nb\nhttps://b.invalid/\n\n\nc\nhttps://c.invalid/\nText C",
            parseResults(hit("a", "Text <b>A</b>") + hit("b", null) + hit("c", "Text C")),
        )
        Agent.clear()
    }

    @Test
    fun toolErrorsGoBackToTheModelInsteadOfCrashing() {
        Store.load(File.createTempFile("tools", ".db").apply { delete() })
        assertTrue(Agent.runTool(app, "add_item", "{kaputt").startsWith("Fehler"))
        // remind_min als Text würde später die Kalender-Anzeige crashen
        val bad = """{"kind":"calendar","item":{"title":"x","start":"2026-12-24T09:00","remind_min":"1 Stunde"}}"""
        assertTrue(Agent.runTool(app, "add_item", bad).startsWith("Fehler"))
        assertEquals(0, Store.list("calendar").size)
    }

    @Test
    fun fetchBlocksLocalNetwork() {
        for (u in listOf("http://127.0.0.1/", "http://192.168.178.1/", "http://10.0.0.1/", "http://169.254.1.1/", "http://[fd00::1]/", "http://[::1]/")) {
            assertThrows(u, IllegalArgumentException::class.java) { requirePublic(URL(u)) }
        }
        requirePublic(URL("https://9.9.9.9/")) // öffentliche Adresse geht durch
    }
}
