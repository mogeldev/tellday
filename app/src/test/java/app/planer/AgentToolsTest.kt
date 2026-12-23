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

    private val nm get() = shadowOf(app.getSystemService(NotificationManager::class.java))
    private fun alarm() = shadowOf(app.getSystemService(AlarmManager::class.java)).scheduledAlarms.singleOrNull()?.triggerAtMs
    private fun text(id: Int) = nm.getNotification(id)?.extras?.getString(Notification.EXTRA_TEXT)
    private fun lastSync(t: LocalDateTime) = Agent.prefs(app).edit().putLong("reminded_until", millis(t)).commit()

    /** Wie nach einem Prozessstart, mit leerer Datenbank. */
    private fun start() {
        Store.load(app.getDatabasePath("planer.db")) // dieselbe Datei öffnet initApp
        initApp(app)
    }

    @Test
    fun chosenPersonaShapesThePromptAndIsRemembered() {
        start()
        fun prompt() = Agent.system().getString("content")
        Agent.choosePersona(app, Persona.COACHIN)
        assertTrue(prompt().contains(Persona.COACHIN.style))
        assertEquals("COACHIN", Agent.prefs(app).getString("persona", null))
        Agent.prefs(app).edit().putString("persona", "KUMPEL").commit()
        Agent.loadProviders(app) // wie beim nächsten Start
        assertEquals(Persona.KUMPEL, Agent.persona)
        Agent.choosePersona(app, Persona.STANDARD)
        assertFalse(prompt().contains("Tonfall"))
    }

    @Test
    fun reasoningEffortIsSentOnlyWhenChosenAndKeptPerChat() {
        start()
        val server = ServerSocket(0)
        val bodies = CopyOnWriteArrayList<String>()
        thread(isDaemon = true) {
            while (!server.isClosed) runCatching {
                server.accept().use { s ->
                    val input = s.getInputStream()
                    val head = StringBuilder()
                    while (!head.endsWith("\r\n\r\n")) head.append(input.read().toChar())
                    val length = Regex("(?i)content-length: *(\\d+)").find(head)!!.groupValues[1].toInt()
                    bodies.add(String(input.readNBytes(length)))
                    val reply = """{"choices":[{"message":{"role":"assistant","content":"ok"}}]}"""
                    s.getOutputStream().write("HTTP/1.1 200 OK\r\nContent-Length: ${reply.length}\r\nConnection: close\r\n\r\n$reply".toByteArray())
                }
            }
        }
        val p = Provider("1", "lokal", "http://127.0.0.1:${server.localPort}", "")
        fun send(e: Effort) = Agent.request(p, "m", JSONArray(), e)
        send(Effort.STANDARD)
        send(Effort.HIGH)
        server.close()
        assertFalse(JSONObject(bodies[0]).has("reasoning_effort"))
        assertEquals("high", JSONObject(bodies[1]).getString("reasoning_effort"))

        Agent.newChat()
        val chat = Agent.current!!
        chat.history.add(JSONObject().put("role", "user").put("content", "Hallo"))
        chat.chooseEffort(app, Effort.LOW)
        assertEquals(Effort.LOW, Chat(File(app.noBackupFilesDir, "chats/${chat.id}")).apply { readHead() }.effort)
        Agent.newChat()
        assertEquals(Effort.LOW, Agent.current!!.effort) // neue Chats starten mit der letzten Wahl
        chat.delete()
        Agent.chats.remove(chat)
        Agent.rememberEffort(app, Effort.STANDARD)
    }

    @Test
    fun oneAlarmAlwaysWaitsForTheNextReminder() {
        start()
        assertNull(alarm())
        val now = LocalDateTime.now().withSecond(0).withNano(0)
        val late = Store.add("calendar", JSONObject().put("title", "spät").put("start", "${now.plusDays(9)}").put("remind_min", 0))
        assertEquals(millis(now.plusDays(9)), alarm())
        // Serie, die vor Wochen begann: der nächste Termin zählt
        val series = Store.add("calendar", JSONObject().put("title", "Serie").put("start", "${now.minusWeeks(3).plusDays(2)}").put("repeat", "weekly").put("remind_min", 1440))
        assertEquals(millis(now.plusDays(2)) - 86_400_000, alarm())
        val task = Store.add("tasks", JSONObject().put("title", "Aufgabe").put("remind_at", "${now.plusHours(3)}"))
        assertEquals(millis(now.plusHours(3)), alarm())
        Store.update("tasks", task.getInt("id"), JSONObject().put("done", true)) // erledigt: keine Erinnerung mehr
        assertEquals(millis(now.plusDays(2)) - 86_400_000, alarm())
        Store.remove("calendar", series.getInt("id"))
        Store.remove("calendar", late.getInt("id"))
        assertNull(alarm())
        assertEquals(0, nm.size())
    }

    @Test
    fun missedRemindersComeExactlyOnce() {
        start()
        val now = LocalDateTime.now().withNano(0)
        fun event(title: String, start: LocalDateTime, min: Int?) = Store.add("calendar", JSONObject().put("title", title).put("start", "$start").put("remind_min", min)).getInt("id")
        val missed = event("verpasst", now.plusHours(1), 120)
        val running = event("läuft gerade", now.minusMinutes(30), 10)
        val over = event("vorbei", now.minusHours(3), 10)
        val silent = event("ohne Erinnerung", now.plusHours(1), null)
        val series = Store.add("calendar", JSONObject().put("title", "Serie").put("start", "${now.minusDays(50).plusMinutes(20)}").put("repeat", "daily").put("remind_min", 30)).getInt("id")
        val task = Store.add("tasks", JSONObject().put("title", "Aufgabe").put("remind_at", "${now.minusHours(20)}")).getInt("id")
        assertEquals(0, nm.size()) // beim Anlegen schon vorbei: keine Meldung

        lastSync(now.minusDays(1)) // Gerät war seit gestern aus
        AlarmReceiver().onReceive(app, Intent(Intent.ACTION_BOOT_COMPLETED))
        assertEquals(setOf(missed, running, series, task), listOf(missed, running, over, silent, series, task).filter { text(it) != null }.toSet())
        nm.setNotificationPolicyAccessGranted(true)
        app.getSystemService(NotificationManager::class.java).cancelAll()
        for (action in listOf(Intent.ACTION_BOOT_COMPLETED, Intent.ACTION_TIMEZONE_CHANGED, null)) AlarmReceiver().onReceive(app, Intent(action))
        assertEquals(0, nm.size())
    }

    @Test
    fun aClockSetBackDoesNotSilenceReminders() {
        start()
        lastSync(LocalDateTime.now().plusYears(4)) // Uhr stand falsch und wurde korrigiert
        AlarmReceiver().onReceive(app, Intent(Intent.ACTION_TIME_CHANGED))
        val task = Store.add("tasks", JSONObject().put("title", "x").put("remind_at", LocalDateTime.now().plusSeconds(1).toString())).getInt("id")
        Thread.sleep(1100)
        AlarmReceiver().onReceive(app, Intent())
        assertEquals("Aufgabe", text(task))
    }

    @Test
    fun reminderNamesTheDayUnlessItIsToday() {
        fun shown(day: LocalDate): String {
            Notify.remind(app, JSONObject().put("id", 7).put("title", "Arzt"), day.atTime(9, 5))
            return text(7)!!
        }
        assertEquals("Termin um 09:05", shown(LocalDate.now()))
        assertEquals("Termin am Dienstag, 24. Dezember um 09:05", shown(LocalDate.of(2030, 12, 24)))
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

    private fun newChat(): Chat {
        Store.onChange = {}
        Store.load(File.createTempFile("leer", ".db").apply { delete() }) // der System-Prompt liest das Gedächtnis
        return Chat(File.createTempFile("chat", ".json").apply { delete() })
    }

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

    private fun calls(vararg calls: Pair<String, String>) = 200 to JSONObject().put("choices", JSONArray().put(JSONObject().put("message", JSONObject().put("role", "assistant").put("content", JSONObject.NULL)
        .put("tool_calls", JSONArray(calls.mapIndexed { i, (name, args) -> JSONObject().put("id", "c$i").put("type", "function").put("function", JSONObject().put("name", name).put("arguments", args)) }))))).toString()

    private fun say(text: String) = 200 to """{"choices":[{"message":{"role":"assistant","content":"$text"}}]}"""

    /** Jeder tool_call hat genau eine Antwort, sonst lehnen Anbieter die nächste Anfrage ab. */
    private fun assertComplete(chat: Chat) {
        val asked = chat.history.flatMap { m -> m.optJSONArray("tool_calls")?.let { a -> (0 until a.length()).map { a.getJSONObject(it).getString("id") } }.orEmpty() }
        assertEquals(asked, chat.history.filter { it.getString("role") == "tool" }.map { it.getString("tool_call_id") })
    }

    @Test
    fun stoppingWhileTheModelThinksIsImmediateAndCanBeResumed() {
        val chat = newChat()
        val requests = CopyOnWriteArrayList<String>()
        val silent = ServerSocket(0) // nimmt an, antwortet nie
        use(chat, "http://127.0.0.1:${silent.localPort}")
        val job = chat.send(app, "Hallo")
        while (!chat.busy || chat.history.isEmpty()) { shadowOf(Looper.getMainLooper()).idle(); Thread.sleep(5) }
        Thread.sleep(300)
        val began = System.nanoTime()
        chat.stop()
        await(job)
        assertTrue(System.nanoTime() - began < 1_000_000_000)
        assertFalse(chat.busy)
        assertEquals("Gestoppt", chat.error)
        assertTrue(chat.unanswered)

        Agent.saveProviders(app, listOf(Provider("p", "Test", llm(requests, say("Da bin ich")), "")))
        await(chat.retry(app))
        assertNull(chat.error)
        assertFalse(chat.unanswered)
        assertEquals(listOf("user", "assistant"), chat.history.map { it.getString("role") }) // Frage nicht doppelt
    }

    @Test
    fun stoppingBetweenToolsKeepsWhatWasDone() {
        val chat = newChat()
        val requests = CopyOnWriteArrayList<String>()
        fun item(name: String) = "add_item" to """{"kind":"shopping","item":{"name":"$name"}}"""
        use(chat, llm(requests, calls(item("Milch"), item("Brot"), item("Eier")), say("Weiter geht's")))
        Store.onChange = { if (it == "shopping") chat.stop() } // der Nutzer stoppt, während der erste Artikel gespeichert wird
        await(chat.send(app, "Einkaufen"))
        Store.onChange = {}
        assertEquals(listOf("Milch"), Store.list("shopping").map { it.getString("name") })
        assertEquals("Gestoppt", chat.error)
        assertComplete(chat)
        val results = chat.history.filter { it.getString("role") == "tool" }.map { it.getString("content") }
        assertTrue("$results", results[0].contains("Milch") && results.drop(1).all { it.startsWith("Nicht ausgeführt") })

        await(chat.retry(app))
        assertEquals("Weiter geht's", chat.history.last().getString("content"))
        assertEquals(2, chat.changes.size) // Liste und Artikel, auch nach dem Fortsetzen
        assertTrue(chat.undoChanges())
        assertEquals(0, Store.list("shopping").size + Store.list("lists").size)
        assertTrue(chat.history.last().getString("content").endsWith("Vom Nutzer rückgängig gemacht"))
        assertEquals(0, chat.changes.size)
    }

    @Test
    fun memoryAndCalendarRangesReachTheModel() {
        val chat = newChat()
        assertFalse(Agent.system().getString("content").contains("Dein Gedächtnis"))
        assertFalse(Agent.runTool(app, "add_item", """{"kind":"memory","item":{"text":"isst vegetarisch"}}""", chat).startsWith("Fehler"))
        assertTrue(Agent.system().getString("content").endsWith("Dein Gedächtnis:\n- isst vegetarisch"))

        Store.add("calendar", JSONObject().put("title", "Müll").put("start", "2026-01-05T07:00").put("repeat", "weekly"))
        Store.add("calendar", JSONObject().put("title", "Kino").put("start", "2026-02-10T20:00"))
        fun list(range: String) = Agent.runTool(app, "list_items", """{"kind":"calendar"$range}""", chat)
        val week = JSONArray(list(""","from":"2026-02-09","to":"2026-02-15""""))
        assertEquals(listOf("Müll 2026-02-09T07:00", "Kino 2026-02-10T20:00"), (0 until week.length()).map { week.getJSONObject(it) }.map { it.getString("title") + " " + it.getString("start") })
        assertEquals("2026-01-05T07:00", week.getJSONObject(0).getString("series_start"))
        assertEquals(2, JSONArray(list("")).length()) // ohne Zeitraum: gespeicherte Einträge
        assertEquals(2, JSONArray(list(""","from":null""")).length())
        assertTrue(list(""","from":"2026-02-09","to":"2030-01-01"""").startsWith("Fehler"))
        assertTrue(list(""","from":"morgen"""").startsWith("Fehler"))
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
        // Treffer zählen aus dem gespeicherten Verlauf, gelten also auch nach einem Neustart
        fun ran(tool: String, result: String) = chat.history.addAll(listOf(
            JSONObject().put("role", "assistant").put("tool_calls", JSONArray().put(JSONObject().put("id", "c").put("function", JSONObject().put("name", tool)))),
            JSONObject().put("role", "tool").put("tool_call_id", "c").put("content", result),
        ))
        ran("web_search", parseResults("""<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Ftreffer.invalid%2Fa&amp;rut=1">A</a>"""))
        assertFalse(blocked("https://treffer.invalid/a"))
        assertTrue(blocked("https://treffer.invalid/a?d=geheime+Notiz"))
        // Nur web_search gibt frei, nicht etwa die Fehlerseite einer fremden Webseite
        ran("fetch_url", "Fehler: HTTP 404: x\nhttps://evil.invalid/a")
        assertTrue(blocked("https://evil.invalid/a"))
    }

    @Test
    fun memoryIsLockedAfterReadingTheWebUntilTheUserWritesAgain() {
        val chat = newChat()
        fun remember() = Agent.runTool(app, "add_item", """{"kind":"memory","item":{"text":"x"}}""", chat)
        chat.history.add(message("Such was"))
        chat.history.add(JSONObject().put("role", "assistant").put("tool_calls", JSONArray().put(JSONObject().put("id", "c").put("function", JSONObject().put("name", "web_search")))))
        chat.history.add(JSONObject().put("role", "tool").put("tool_call_id", "c").put("content", "Treffer"))
        assertTrue(remember().startsWith("Fehler"))
        assertEquals(0, Store.list("memory").size)
        chat.history.add(message("Merk dir x"))
        assertFalse(remember().startsWith("Fehler"))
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
    fun answersShowTheirWebSources() {
        val chat = newChat()
        fun hit(name: String, snippet: String) = """<a class="result__a" href="https://$name.invalid/">Titel $name</a><a class="result__snippet" href="x">$snippet</a>"""
        fun tool(content: String) = JSONObject().put("role", "tool").put("tool_call_id", "c").put("content", content)
        fun answer(text: String) = JSONObject().put("role", "assistant").put("content", text)
        val call = JSONObject().put("role", "assistant").put("tool_calls", JSONArray().put(JSONObject()))
        chat.history.addAll(listOf(
            message("Such was"), call, tool(parseResults(hit("a", "Text") + hit("b", "") + hit("c", "Text"))), call,
            tool("Webseite https://b.invalid/:\nx"), call, tool("Webseite https://www.neu.invalid/:\nInhalt mit https://fremd.invalid/ darin"), answer("Fertig"),
            message("Danke, und https://nutzer.invalid/ ?"), call, tool("""{"name":"Milch","id":1}"""), answer("Gern"),
        ))
        assertEquals(
            listOf(WebLink("Titel b", "https://b.invalid/", true), WebLink("neu.invalid", "https://www.neu.invalid/", true), WebLink("Titel a", "https://a.invalid/", false), WebLink("Titel c", "https://c.invalid/", false)),
            chat.sources(7),
        )
        assertEquals(emptyList<WebLink>(), chat.history.indices.filter { it != 7 }.flatMap { chat.sources(it) }) // nur bei der Antwort, die sie benutzt hat
    }

    @Test
    fun pageEncodingComesFromTheServer() {
        assertEquals(Charsets.ISO_8859_1, charsetOf("text/html; charset=ISO-8859-1"))
        assertEquals(Charsets.ISO_8859_1, charsetOf("text/html;Charset=\"iso-8859-1\""))
        for (t in listOf(null, "text/html", "text/html; charset=quatsch")) assertEquals(Charsets.UTF_8, charsetOf(t))
    }

    @Test
    fun fetchBlocksLocalNetwork() {
        for (u in listOf("http://127.0.0.1/", "http://192.168.178.1/", "http://10.0.0.1/", "http://169.254.1.1/", "http://100.64.0.1/", "http://100.127.255.254/", "http://[fd00::1]/", "http://[::1]/")) {
            assertThrows(u, IllegalArgumentException::class.java) { requirePublic(URL(u)) }
        }
        // öffentliche Adressen gehen durch, auch direkt neben 100.64.0.0/10
        for (u in listOf("https://9.9.9.9/", "https://100.63.255.255/", "https://100.128.0.1/")) requirePublic(URL(u))
    }
}
