package app.planer

import android.app.AlarmManager
import android.app.Notification
import android.app.NotificationManager
import android.content.Intent
import android.os.Looper
import kotlinx.coroutines.Job
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import java.io.File
import java.net.ServerSocket
import java.net.URL
import java.time.LocalDate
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

    @Test
    fun reminderNamesTheDayUnlessItIsToday() {
        val nm = app.getSystemService(NotificationManager::class.java)
        fun text(day: LocalDate): String {
            Notify.remind(app, JSONObject().put("id", 7).put("title", "Arzt").put("start", "${day}T09:05"))
            return shadowOf(nm).getNotification(7).extras.getString(Notification.EXTRA_TEXT)!!
        }
        assertEquals("Termin um 09:05", text(LocalDate.now()))
        assertEquals("Termin am Dienstag, 24. Dezember um 09:05", text(LocalDate.of(2030, 12, 24)))
    }

    @Test
    fun workServiceRunsExactlyAsLongAsThereIsWork() {
        fun start() = Robolectric.buildService(WorkService::class.java).create().startCommand(0, 1).get()
        assertTrue(shadowOf(start()).isStoppedBySelf) // Arbeit war schon vorbei, bevor der Dienst lief
        WorkService.begin(app)
        assertEquals(WorkService::class.java.name, shadowOf(app).nextStartedService.component!!.className)
        val service = start()
        WorkService.begin(app) // zweiter Chat
        assertNull(shadowOf(app).nextStartedService)
        WorkService.end()
        assertFalse(shadowOf(service).isStoppedBySelf)
        WorkService.end()
        assertTrue(shadowOf(service).isStoppedBySelf)
    }

    @Test
    fun chatsFromOldVersionsLeaveTheBackup() {
        val old = File(app.filesDir, "chats/5.json").apply { parentFile!!.mkdirs(); writeText("{\"title\":\"Alt\",\"updated\":5}\n[]") }
        initApp(app)
        assertFalse(old.exists())
        assertTrue(File(app.noBackupFilesDir, "chats/5.json").exists())
        assertEquals("Alt", Agent.chats.single().title)
    }

    /** Mini-LLM-Server: beantwortet Anfragen der Reihe nach mit (Status, Body) und merkt sich die Anfragen. */
    private fun llm(requests: MutableList<String>, vararg replies: Pair<Int, String>): String {
        val server = ServerSocket(0)
        thread(isDaemon = true) {
            for ((status, body) in replies) server.accept().use { s ->
                val input = s.getInputStream()
                val head = StringBuilder()
                while (!head.endsWith("\r\n\r\n")) head.append(input.read().toChar())
                val length = Regex("(?i)content-length: (\\d+)").find(head)?.groupValues?.get(1)?.toInt()
                requests += if (length == null) head.toString() else String(input.readNBytes(length)) // GET: der Kopf
                val bytes = body.toByteArray()
                s.getOutputStream().write("HTTP/1.1 $status X\r\nContent-Length: ${bytes.size}\r\nConnection: close\r\n\r\n".toByteArray() + bytes)
            }
        }
        return "http://127.0.0.1:${server.localPort}"
    }

    private fun newChat() = Chat(File.createTempFile("chat", ".json").apply { delete() })

    private fun use(chat: Chat, url: String) {
        Agent.saveProviders(app, listOf(Provider("p", "Test", url, "")))
        chat.choose(app, Model("p", "m", 0))
    }

    private fun message(text: String) = JSONObject().put("role", "user").put("content", text)

    @Test
    fun chatsAreKeptApartAndSurviveARestart() {
        val files = File.createTempFile("files", "").apply { delete(); mkdirs() }
        val other = File.createTempFile("files", "").apply { delete(); mkdirs() }
        // Verlauf aus der Version mit nur einem Chat
        File(files, "chat.json").apply { writeText(JSONArray().put(message("Alter Chat\nmit zweiter Zeile")).toString()); setLastModified(1_000_000L) }
        Agent.load(files)
        assertFalse(File(files, "chat.json").exists())
        assertEquals("Alter Chat", Agent.current!!.title)

        Agent.newChat()
        assertEquals(1, Agent.chats.size) // leerer Chat zählt noch nicht
        Agent.current!!.run { history.add(message("Neu")); context = 32_000; save() }

        // Android 10: nach einem Abbruch beim Schreiben liegt nur noch die Sicherung .bak da
        File(files, "chats").listFiles()!!.forEach { it.renameTo(File("$it.bak")) }
        Agent.load(other) // "Neustart"
        assertEquals(0, Agent.chats.size)
        Agent.load(files)
        assertEquals(listOf("Neu", "Alter Chat"), Agent.chats.sortedByDescending { it.updated }.map { it.title })
        assertEquals(listOf(32_000, MAX_CONTEXT), Agent.chats.sortedByDescending { it.updated }.map { it.context })
        assertEquals("Neu", Agent.current!!.history.single().getString("content")) // der letzte ist offen

        Agent.delete(Agent.current!!)
        assertEquals("Alter Chat\nmit zweiter Zeile", Agent.current!!.history.single().getString("content"))
        Agent.load(other)
        Agent.load(files)
        assertEquals("Alter Chat", Agent.chats.single().title)
    }

    @Test
    fun unreadableChatIsNeverOverwritten() {
        val f = File.createTempFile("chat", ".json").apply { writeText("{\"title\":\"x\",\"updated\":1}\nkaputt") }
        val chat = Chat(f)
        assertTrue(chat.readHead())
        chat.open()
        chat.history.add(message("neu"))
        chat.save()
        assertTrue(f.readText().endsWith("kaputt"))
        assertNotNull(chat.error)
    }

    private fun await(job: Job) {
        while (!job.isCompleted) { shadowOf(Looper.getMainLooper()).idle(); Thread.sleep(5) }
    }

    @Test
    fun warnsWhenThePhoneIsTooWeakForASpeechModel() {
        val strong = Phone(ramMb = 7500, freeMb = 50_000, cores = 8, oldCpu = false)
        SpeechModel.entries.forEach { assertNull(it.problem(strong, false)) }
        val m = SpeechModel.PARAKEET
        assertTrue(m.problem(strong.copy(ramMb = m.ramMb - 1L), true)!!.contains("Arbeitsspeicher"))
        assertTrue(m.problem(strong.copy(freeMb = 400), false)!!.contains("Speicherplatz"))
        assertNull(m.problem(strong.copy(freeMb = 400), true)) // schon geladen
        assertTrue(m.problem(strong.copy(oldCpu = true), true)!!.contains("Prozessor"))
        assertNull(SpeechModel.BASE.problem(strong.copy(oldCpu = true), true))
        assertEquals(SpeechModel.BASE, Voice.model(app)) // Vorgabe
        Voice.select(app, m)
        assertEquals(m, Voice.model(app))
    }

    @Test
    fun oldSingleInterfaceIsKept() {
        Agent.prefs(app).edit().putString("base_url", "https://ki.invalid/v1").putString("api_key", "test").putString("model", "alt").putInt("model_context", 5000).commit()
        repeat(2) { // zweiter Start ändert nichts mehr
            Agent.loadProviders(app)
            assertEquals(listOf(Provider("1", "ki.invalid", "https://ki.invalid/v1", "test")), Agent.providers)
            assertEquals(Model("1", "alt", 5000), Agent.lastModel)
            assertFalse(Agent.prefs(app).contains("api_key"))
        }
    }

    @Test
    fun eachChatUsesItsOwnModelAndCanSwitchProvider() {
        Store.onChange = {}
        Store.load(File.createTempFile("switch", ".db").apply { delete() })
        val a = CopyOnWriteArrayList<String>()
        val b = CopyOnWriteArrayList<String>()
        // Anbieter A schickt Zusatzfelder mit, die B ablehnen würde
        val call = """{"choices":[{"message":{"role":"assistant","content":null,"refusal":null,"reasoning":"x","tool_calls":[{"index":0,"id":"call_abc_123","type":"function",
            "function":{"name":"list_items","arguments":"{\"kind\":\"notes\"}"}}]}}]}"""
        val ok = """{"choices":[{"message":{"role":"assistant","content":"ok","annotations":[]}}]}"""
        Agent.saveProviders(app, listOf(Provider("a", "A", llm(a, 200 to call, 200 to ok), ""), Provider("b", "B", llm(b, 200 to ok, 200 to ok), "")))
        val f = File.createTempFile("chat", ".json").apply { delete() }
        val one = Chat(f).apply { choose(app, Model("a", "modell-a", 0)) }
        val two = newChat().apply { choose(app, Model("b", "modell-b", 0)) }
        await(one.send(app, "eins"))
        await(two.send(app, "zwei"))
        assertEquals(listOf("modell-a", "modell-a"), a.map { JSONObject(it).getString("model") })
        assertEquals("modell-b", JSONObject(b.single()).getString("model"))
        assertEquals(Model("a", "modell-a", 0), Chat(f).apply { readHead() }.model) // steht in der Datei
        assertEquals("modell-b", newChat().model!!.id) // neue Chats nehmen das zuletzt gewählte

        one.choose(app, Model("b", "modell-b", 0))
        await(one.send(app, "weiter"))
        assertNull(one.error)
        val sent = JSONObject(b.last()).getJSONArray("messages")
        val assistant = sent.getJSONObject(2)
        assertEquals(setOf("role", "content", "tool_calls"), assistant.keys().asSequence().toSet())
        val c = assistant.getJSONArray("tool_calls").getJSONObject(0)
        assertEquals(setOf("id", "type", "function"), c.keys().asSequence().toSet())
        assertTrue(c.getString("id").matches(Regex("[a-zA-Z0-9]{9}")))
        assertEquals(c.getString("id"), sent.getJSONObject(3).getString("tool_call_id"))

        Agent.saveProviders(app, Agent.providers.filter { it.id != "b" })
        await(one.send(app, "ohne Schnittstelle"))
        assertTrue(one.error!!.contains("Kein Modell gewählt"))
        assertEquals("ohne Schnittstelle", one.history.last().getString("content"))
    }

    @Test
    fun oddRepliesNeitherCrashNorDisappear() {
        val chat = newChat()
        val requests = CopyOnWriteArrayList<String>()
        fun reply(message: String) = 200 to """{"choices":[{"message":$message}]}"""
        use(chat, llm(
            requests, reply("""{"content":"ohne Rolle"}"""),
            reply("""{"role":"assistant","content":[{"type":"thinking","thinking":[]},{"type":"text","text":"in "},{"type":"text","text":"Teilen"}]}"""),
            reply("""{"role":"assistant","content":null}"""),
        ))
        for (expected in listOf("ohne Rolle", "in Teilen")) {
            await(chat.send(app, "Hallo"))
            assertNull(chat.error)
            assertEquals("assistant", chat.history.last().getString("role")) // ohne Rolle stürzte die Anzeige ab
            assertEquals(expected, chat.history.last().getString("content"))
        }
        await(chat.send(app, "Hallo"))
        assertTrue(chat.error!!.contains("keinen Text"))
        assertEquals("user", chat.history.last().getString("role"))
        val day = LocalDate.now().dayOfWeek.getDisplayName(java.time.format.TextStyle.FULL, java.util.Locale.GERMAN)
        assertTrue(requests[0].contains("Jetzt ist $day, ${LocalDate.now()}T"))
    }

    @Test
    fun modelsComeFromTheProviderWithTheirContext() {
        val requests = CopyOnWriteArrayList<String>()
        val url = llm(requests, 200 to """{"data":[{"id":"gross","context_length":2000000},{"id":"Alt"},{"id":"klein","max_model_len":8192}]}""", 200 to """[{"id":"x"}]""")
        assertEquals(listOf(Model("p", "Alt", 0), Model("p", "gross", 2_000_000), Model("p", "klein", 8192)), Agent.models(Provider("p", "", "$url/", "test")))
        assertTrue(requests[0], requests[0].startsWith("GET /models ") && requests[0].contains("Authorization: Bearer test", ignoreCase = true))
        assertEquals(listOf(Model("p", "x", 0)), Agent.models(Provider("p", "", url, ""))) // manche Anbieter liefern nur die Liste
        assertEquals(MAX_CONTEXT, newChat().apply { choose(app, Model("p", "gross", 2_000_000)) }.modelLimit)
    }

    @Test
    fun contextWindowDropsOnlyTheOldestRounds() {
        val chat = newChat()
        repeat(30) {
            chat.history.add(message("Frage$it. " + "x".repeat(1500)))
            chat.history.add(JSONObject().put("role", "assistant").put("content", "y".repeat(1500)))
        }
        val requests = CopyOnWriteArrayList<String>()
        val ok = 200 to """{"choices":[{"message":{"role":"assistant","content":"ok"}}]}"""
        use(chat, llm(requests, ok, ok, ok, ok))
        fun sent(text: String): List<JSONObject> {
            await(chat.send(app, text))
            assertNull(chat.error)
            val a = JSONObject(requests.last()).getJSONArray("messages")
            return (1 until a.length()).map { a.getJSONObject(it) }
        }
        assertEquals(61, sent("alles").size) // Vorgabe: keine 20-Runden-Grenze mehr

        chat.context = 8_000
        val few = sent("wenig")
        assertTrue("${few.size}", few.size in 3..15)
        assertEquals("user", few.first().getString("role")) // nur ganze Runden
        assertEquals("wenig", few.last().getString("content"))

        chat.context = MAX_CONTEXT // das Modell kann weniger als eingestellt
        chat.choose(app, Model("p", "klein", 8_000))
        assertTrue(sent("Modellgrenze").size in 3..15)
        assertEquals("z".repeat(90_000), sent("z".repeat(90_000)).single().getString("content")) // die letzte Runde geht immer mit
    }

    @Test
    fun failedRoundKeepsFinishedToolCallsAndDropsOldImages() {
        Store.onChange = {}
        Store.load(File.createTempFile("send", ".db").apply { delete() })
        val chat = newChat()
        repeat(3) {
            val image = JSONObject().put("type", "image_url").put("image_url", JSONObject().put("url", "data:image/jpeg;base64,AAAA"))
            chat.history.add(JSONObject().put("role", "user").put("content", JSONArray().put(JSONObject().put("type", "text").put("text", "Foto $it")).put(image)))
        }
        val call = """{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function",
            "function":{"name":"add_item","arguments":"{\"kind\":\"shopping\",\"item\":{\"name\":\"Milch\"}}"}}]}}]}"""
        val done = """{"choices":[{"message":{"role":"assistant","content":"Steht schon drauf."}}]}"""
        val requests = CopyOnWriteArrayList<String>()
        use(chat, llm(requests, 200 to call, 500 to "kaputt", 200 to done))

        await(chat.send(app, "Milch auf die Liste"))
        assertTrue(chat.error!!.contains("500"))
        assertEquals(1, Store.list("shopping").size)
        assertEquals(listOf("user", "user", "user", "user", "assistant", "tool"), chat.history.map { it.getString("role") })
        assertEquals("[Bild] Foto 0", chat.history[0].getString("content")) // nur die letzten 3 Nachrichten behalten Bilder
        assertTrue(chat.history[1].get("content") is JSONArray)

        // Die nächste Anfrage enthält den erledigten Schritt, das Modell legt also nichts doppelt an
        await(chat.send(app, "Nochmal"))
        assertNull(chat.error)
        assertTrue(requests.last().contains("tool_call_id"))
        assertEquals("Steht schon drauf.", chat.history.last().getString("content"))
    }

    @Test
    fun fetchOnlyOpensAddressesFromSearchOrUser() {
        val chat = newChat()
        fun blocked(url: String) = Agent.runTool(app, "fetch_url", JSONObject().put("url", url).toString(), chat).contains("Nur Adressen erlaubt")
        assertTrue(blocked("https://evil.invalid/?d=geheime+Notiz"))
        chat.history.add(JSONObject().put("role", "user").put("content", "Lies bitte rezepte.invalid/curry"))
        assertFalse(blocked("https://www.rezepte.invalid/curry/"))
        assertTrue(blocked("https://rezepte.invalid/curry?d=geheime+Notiz"))
        parseResults("""<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Ftreffer.invalid%2Fa&amp;rut=1">A</a>""")
        assertFalse(blocked("https://treffer.invalid/a"))
        assertTrue(blocked("https://treffer.invalid/a?d=geheime+Notiz"))
    }

    @Test
    fun searchResultWithoutSnippetDoesNotShiftTheOthers() {
        fun hit(name: String, snippet: String?) = """<a rel="nofollow" class="result__a" href="https://$name.invalid/">$name</a>""" +
            snippet?.let { """<a class="result__snippet" href="x">$it</a>""" }.orEmpty()
        assertEquals(
            "a\nhttps://a.invalid/\nText A\n\nb\nhttps://b.invalid/\n\n\nc\nhttps://c.invalid/\nText C",
            parseResults(hit("a", "Text <b>A</b>") + hit("b", null) + hit("c", "Text C")),
        )
    }

    @Test
    fun toolErrorsGoBackToTheModelInsteadOfCrashing() {
        Store.load(File.createTempFile("tools", ".db").apply { delete() })
        assertTrue(Agent.runTool(app, "add_item", "{kaputt", newChat()).startsWith("Fehler"))
        // remind_min als Text würde später die Kalender-Anzeige crashen
        val bad = """{"kind":"calendar","item":{"title":"x","start":"2026-12-24T09:00","remind_min":"1 Stunde"}}"""
        assertTrue(Agent.runTool(app, "add_item", bad, newChat()).startsWith("Fehler"))
        assertEquals(0, Store.list("calendar").size)
    }

    @Test
    fun pageEncodingComesFromTheServer() {
        assertEquals(Charsets.ISO_8859_1, charsetOf("text/html; charset=ISO-8859-1"))
        assertEquals(Charsets.ISO_8859_1, charsetOf("text/html;Charset=\"iso-8859-1\""))
        for (t in listOf(null, "text/html", "text/html; charset=quatsch")) assertEquals(Charsets.UTF_8, charsetOf(t))
    }

    @Test
    fun fetchBlocksLocalNetwork() {
        for (u in listOf("http://127.0.0.1/", "http://192.168.178.1/", "http://10.0.0.1/", "http://169.254.1.1/", "http://[fd00::1]/", "http://[::1]/")) {
            assertThrows(u, IllegalArgumentException::class.java) { requirePublic(URL(u)) }
        }
        requirePublic(URL("https://9.9.9.9/")) // öffentliche Adresse geht durch
    }
}
