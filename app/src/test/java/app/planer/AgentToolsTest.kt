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
        val bodies = CopyOnWriteArrayList<String>()
        val p = Provider("1", "lokal", llm(bodies, say("ok"), say("ok"), say("ok")), "")
        for (e in listOf(Effort.STANDARD, Effort.OFF, Effort.HIGH)) Agent.request(p, "m", JSONArray(), e)
        assertEquals(listOf("", "none", "high"), bodies.map { JSONObject(it).optString("reasoning_effort") })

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
        val deleted = mutableListOf<Change>()
        Store.record(deleted) { Store.remove("calendar", late.getInt("id")) }
        assertNull(alarm())
        Store.undo(deleted) // Zurückgeholtes muss auch wieder erinnern
        assertEquals(millis(now.plusDays(9)), alarm())
        assertEquals(0, nm.size())
    }

    @Test
    fun missedRemindersComeExactlyOnce() {
        start()
        val now = LocalDateTime.now().withNano(0)
        fun event(title: String, start: LocalDateTime, min: Int?) = Store.add("calendar", JSONObject().put("title", title).put("start", "$start").put("remind_min", min)).getInt("id")
        lastSync(now.minusHours(5)) // der letzte Wecker ist länger her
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

    private fun buttons(id: Int) = nm.getNotification(id)?.actions.orEmpty().map { "${it.title}" }
    /** Tippt auf den Knopf, wie Android es täte. */
    private fun press(id: Int, label: String) = AlarmReceiver().onReceive(app, shadowOf(nm.getNotification(id).actions.first { "${it.title}" == label }.actionIntent).savedIntent)

    @Test
    fun remindersCanBeTickedOffOrPostponed() {
        start()
        val now = LocalDateTime.now().withNano(0)
        fun entry(id: Int, kind: String = "tasks") = Store.list(kind).first { it.getInt("id") == id }
        fun <T> soon(change: () -> T): T { lastSync(now.minusMinutes(1)); return change() } // was gerade fällig wird, meldet die App sofort
        fun task(repeat: String? = null) = soon { Store.add("tasks", JSONObject().put("title", "x").put("remind_at", "$now").put("repeat", repeat)).getInt("id") }
        val once = task()
        val weekly = task("weekly")
        assertEquals(listOf("Erledigt", "In 1 Stunde nochmal"), buttons(once))
        press(once, "Erledigt")
        assertTrue(entry(once).getBoolean("done"))
        assertNull(nm.getNotification(once))
        press(weekly, "Erledigt")
        assertEquals("${now.plusWeeks(1)}", entry(weekly).getString("remind_at"))
        assertNull(nm.getNotification(weekly))

        val later = task("weekly")
        press(later, "In 1 Stunde nochmal")
        assertNull(nm.getNotification(later))
        assertEquals(3600.0, (alarm()!! - millis(now)) / 1000.0, 10.0)
        assertEquals("$now", entry(later).getString("remind_at")) // der Takt der Serie verschiebt sich nicht
        // Eine Stunde später
        soon { Store.update("tasks", later, JSONObject().put("snoozed", "$now").put("remind_at", "${now.minusHours(1)}")) }
        assertEquals("Aufgabe", text(later))
        // In der App abgehakt: Die alte Benachrichtigung darf kein zweites Mal weiterzählen
        Store.update("tasks", later, JSONObject().put("done", true))
        assertNull(nm.getNotification(later))
        assertFalse(entry(later).has("snoozed"))

        // Termine: nur verschieben, und nur, wenn sie danach noch kommen
        fun event(start: LocalDateTime, min: Int, repeat: String? = null) = soon { Store.add("calendar", JSONObject().put("title", "x").put("start", "$start").put("remind_min", min).put("repeat", repeat)).getInt("id") }
        assertEquals(emptyList<String>(), buttons(event(now.plusMinutes(15), 15)))
        val trip = event(now.plusDays(2).minusWeeks(3), 2880, "daily") // jeden Tag, jeweils zwei Tage vorher
        val shown = text(trip)
        press(trip, "In 1 Stunde nochmal")
        assertNull(nm.getNotification(trip))
        val at = LocalDateTime.parse(entry(trip, "calendar").getString("snoozed"))
        assertTrue(alarm()!! <= millis(at))
        Store.onChange = {}
        // Eine Stunde vorgespult: Alles liegt eine Stunde früher
        Store.update("calendar", trip, JSONObject().put("start", "${now.plusDays(2).minusWeeks(3).minusHours(1)}").put("snoozed", "${at.minusHours(1)}"))
        lastSync(now.minusMinutes(1))
        Notify.sync(app)
        assertEquals(shown!!.substringBefore(" um"), text(trip)!!.substringBefore(" um")) // derselbe Tag, nicht der nächstliegende
        press(trip, "In 1 Stunde nochmal")
        Store.remove("calendar", trip)
        Notify.pressed(app, Notify.SNOOZE, trip) // inzwischen gelöscht: nichts passiert
        Notify.pressed(app, Notify.DONE, 9999)
    }

    @Test
    fun aBackupBringsEverythingButTheKeysToANewPhone() {
        start()
        val home = Provider("77", "Daheim", "http://10.0.0.1/v1", "geheim-123")
        Agent.saveProviders(app, listOf(home))
        Agent.rememberModel(app, Model("77", "m", 0))
        Agent.choosePersona(app, Persona.COACH)
        Agent.prefs(app).edit().putString("speech_model", "PARAKEET").commit()
        Store.add("notes", JSONObject().put("text", "Notiz"))
        fun chat(id: Long, text: String) = Chat(File(app.noBackupFilesDir, "chats/$id.json")).apply { history.add(message(text)); save(id) }
        chat(1000, "alt")
        val grown = chat(2000, "kurz")
        val file = java.io.ByteArrayOutputStream().also { Backup.write(app, it) }.toByteArray()
        val content = java.util.zip.ZipInputStream(file.inputStream()).use { z -> generateSequence { z.nextEntry }.joinToString { it.name + String(z.readBytes()) } }
        assertTrue(content.contains("Daheim"))
        assertFalse(content.contains("geheim-123"))

        // Neues Handy: eigene Notiz, eigener Chat, und einer der Chats ging hier schon weiter
        Agent.chats.toList().filter { it != grown }.forEach(Agent::delete)
        grown.history.add(message("länger"))
        grown.save(3000)
        chat(4000, "nur hier")
        Agent.saveProviders(app, emptyList())
        Agent.choosePersona(app, Persona.STANDARD)
        Agent.prefs(app).edit().putString("speech_model", "SMALL").commit()
        Store.replaceAll(JSONArray())
        Store.add("notes", JSONObject().put("text", "wird ersetzt"))

        // Kaputte Dateien ändern nichts
        val headOnly = java.io.ByteArrayOutputStream().also { out ->
            java.util.zip.ZipInputStream(file.inputStream()).use { z -> java.util.zip.ZipOutputStream(out).use { o -> o.putNextEntry(java.util.zip.ZipEntry(z.nextEntry!!.name)); z.copyTo(o) } }
        }.toByteArray()
        for (bad in listOf(ByteArray(0), "Hallo".toByteArray(), file.copyOf(file.size / 2), headOnly)) assertThrows(Exception::class.java) { Backup.read(app, bad.inputStream()) }
        val b = Backup.read(app, file.inputStream())
        assertEquals("wird ersetzt", Store.list("notes").single().getString("text"))

        assertEquals(0, Backup.restore(app, b))
        assertEquals("Notiz", Store.list("notes").single().getString("text"))
        assertEquals(home.copy(key = ""), Agent.providers.single())
        assertEquals("m", Agent.lastModel!!.id)
        assertEquals(Persona.COACH, Agent.persona)
        assertEquals("SMALL", Agent.prefs(app).getString("speech_model", null)) // hängt vom Handy ab
        fun saved(id: Long) = Agent.chats.single { it.id == "$id.json" }.apply { open() }.history.map { it.getString("content") }
        assertEquals(listOf("alt"), saved(1000))
        assertEquals(listOf("kurz", "länger"), saved(2000))
        assertEquals(listOf("nur hier"), saved(4000))
        assertEquals(3, Agent.chats.size)

        // Noch einmal, mit eingetragenem Key: Er bleibt, und nichts verdoppelt sich
        Agent.saveProviders(app, listOf(home))
        Backup.restore(app, Backup.read(app, file.inputStream()))
        assertEquals(listOf(home), Agent.providers)
        assertEquals(3, Agent.chats.size)

        Agent.chats.toList().forEach(Agent::delete)
        Agent.saveProviders(app, emptyList())
        Agent.choosePersona(app, Persona.STANDARD)
    }

    @Test
    fun travellingEastDoesNotSwallowReminders() {
        val home = java.util.TimeZone.getDefault()
        try {
            java.util.TimeZone.setDefault(java.util.TimeZone.getTimeZone("Europe/Berlin"))
            start()
            // In einer Stunde fällig, nach dem Flug in den Osten (zwei bis drei Stunden später) also schon vorbei
            val at = LocalDateTime.now().plusHours(1)
            val task = Store.add("tasks", JSONObject().put("title", "Tablette").put("remind_at", "$at")).getInt("id")
            java.util.TimeZone.setDefault(java.util.TimeZone.getTimeZone("Asia/Dubai"))
            AlarmReceiver().onReceive(app, Intent(Intent.ACTION_TIMEZONE_CHANGED))
            assertEquals("Aufgabe", text(task))
        } finally {
            java.util.TimeZone.setDefault(home)
        }
    }

    @Test
    fun widgetFitsItsHeightAndTurnsThePageAtMidnight() {
        start()
        val manager = android.appwidget.AppWidgetManager.getInstance(app)
        val widgets = shadowOf(manager)
        val id = widgets.createWidget(TodayWidget::class.java, R.layout.widget_today)
        fun lines() = widgets.getViewFor(id).findViewById<android.view.ViewGroup>(R.id.lines).let { v -> (0 until v.childCount).map { "${(v.getChildAt(it) as android.widget.TextView).text}" } }
        fun height(dp: Int) = manager.updateAppWidgetOptions(id, android.os.Bundle().apply { putInt(android.appwidget.AppWidgetManager.OPTION_APPWIDGET_MAX_HEIGHT, dp) })
        Notify.sync(app)
        assertEquals(millis(LocalDate.now().plusDays(1).atStartOfDay()), alarm())
        Store.onChange = {} // ab hier zeichnet nur noch der Wecker neu
        for (n in 1..9) Store.add("tasks", JSONObject().put("title", "$n").put("due", "${LocalDate.now()}"))
        height(220)
        AlarmReceiver().onReceive(app, Intent())
        assertEquals((1..6).map { "☐  $it" } + "+ 3 weitere", lines())
        height(85)
        TodayWidget.update(app)
        assertEquals(listOf("☐  1 (+8)"), lines())
        app.resources.configuration.fontScale = 1.5f // größere Schrift: weniger Zeilen, aber keine abgeschnitten
        height(220)
        TodayWidget.update(app)
        assertEquals((1..3).map { "☐  $it" } + "+ 6 weitere", lines())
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
        val awake = org.robolectric.shadows.ShadowPowerManager.getLatestWakeLock()
        assertTrue(awake.isHeld) // sonst schläft der Prozessor bei ausgeschaltetem Bildschirm ein
        WorkService.begin(app) // zweiter Chat
        assertNull(shadowOf(app).nextStartedService)
        WorkService.end()
        assertFalse(shadowOf(service).isStoppedBySelf)
        WorkService.end()
        assertTrue(shadowOf(service).isStoppedBySelf)
        assertFalse(awake.isHeld)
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
    private fun llm(requests: MutableList<String>, vararg replies: Pair<Int, String>, header: String = ""): String {
        val server = ServerSocket(0)
        thread(isDaemon = true) {
            for ((status, body) in replies) server.accept().use { s ->
                val input = s.getInputStream()
                val head = StringBuilder()
                while (!head.endsWith("\r\n\r\n")) head.append(input.read().toChar())
                val length = Regex("(?i)content-length: (\\d+)").find(head)?.groupValues?.get(1)?.toInt()
                requests += if (length == null) head.toString() else String(input.readNBytes(length)) // GET: der Kopf
                val bytes = body.toByteArray()
                s.getOutputStream().write("HTTP/1.1 $status X\r\n${header}Content-Length: ${bytes.size}\r\nConnection: close\r\n\r\n".toByteArray() + bytes)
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
        assertTrue(chat.error!!.startsWith("Chat nicht gespeichert")) // unter Windows ersetzt AtomicFile im Test nie eine Datei, der Inhalt allein beweist nichts
    }

    @Test
    fun questionAndAnswerAreSavedOnTheirOwn() {
        newChat()
        val f = File.createTempFile("chat", ".json").apply { delete() }
        val chat = Chat(f)
        val saved = CopyOnWriteArrayList<String>()
        // Bei jeder Anfrage: Stand merken und Datei löschen, denn unter Windows ersetzt AtomicFile im Test keine vorhandene
        val requests = object : ArrayList<String>() { override fun add(element: String) = f.run { saved += if (exists()) readText() else ""; delete() } }
        use(chat, llm(requests, calls("list_exercises" to "{}"), say("Antwort")))
        await(chat.send(app, "Frage"))
        assertTrue(saved[0].contains("Frage")) // schon vor der ersten Anfrage
        assertTrue(saved[1].contains("Kniebeuge")) // jeder fertige Durchlauf
        assertEquals("Antwort", Chat(f).apply { readHead(); open() }.history.last().getString("content"))
    }

    @Test
    fun theDraftOfANewChatStaysReachable() {
        start()
        Agent.newChat()
        val new = Agent.current!!
        Agent.rememberModel(app, Model("p", "gerade gewählt", 0))
        Agent.newChat()
        assertSame(new, Agent.current) // der Entwurf hängt an diesem Chat
        assertEquals("gerade gewählt", new.model!!.id)
        new.save()
        assertFalse(new in Agent.chats) // ohne Nachricht kein leerer Eintrag „Ohne Titel“
        new.history.add(message("Hallo"))
        Agent.newChat()
        assertNotSame(new, Agent.current)
    }

    @Test
    fun aDamagedSpeechModelIsThrownAway() {
        val m = SpeechModel.BASE
        val url = SpeechModel::class.java.getDeclaredField("url").apply { isAccessible = true }
        val real = m.url
        url.set(m, llm(CopyOnWriteArrayList(), 200 to "kein Modell"))
        try {
            Voice.toggle(app)
            while (Voice.status != null) { shadowOf(Looper.getMainLooper()).idle(); Thread.sleep(5) }
        } finally { url.set(m, real) }
        assertTrue(org.robolectric.shadows.ShadowToast.getTextOfLatestToast().contains("beschädigt"))
        assertEquals(emptyList<String>(), app.noBackupFilesDir.list()!!.filter { "gguf" in it }) // auch kein halber Download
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
        assertNotNull(shadowOf(app).nextStartedService) // hält die App im Hintergrund am Leben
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
    fun aModelThatNeverStopsIsCutOff() {
        val chat = newChat()
        val requests = CopyOnWriteArrayList<String>()
        use(chat, llm(requests, *Array(50) { calls("list_exercises" to "{}") }, say("Ende")))
        await(chat.send(app, "Los"))
        assertEquals(50, requests.size)
        assertEquals("Abgebrochen nach 50 Schritten", chat.error)
        assertComplete(chat)
    }

    @Test
    fun aDoubleTapSendsOnlyOnce() {
        val chat = newChat()
        val requests = CopyOnWriteArrayList<String>()
        use(chat, llm(requests, calls("add_item" to """{"kind":"shopping","item":{"name":"Milch"}}"""), say("Erledigt"), say("zu viel")))
        val first = chat.send(app, "Milch")
        assertSame(first, chat.send(app, ""))
        await(first)
        assertEquals(2, requests.size)
        assertEquals(listOf("user", "assistant", "tool", "assistant"), chat.history.map { it.getString("role") })
    }

    @Test
    fun textSurvivesAnUnreadableImage() {
        val chat = newChat()
        await(chat.send(app, "Was ist das?", android.net.Uri.parse("content://weg/1")))
        assertTrue(chat.error!!.startsWith("Fehler"))
        assertEquals("[Bild] Was ist das?", chat.history.single().getString("content"))
    }

    @Test
    fun aFailureInTheBackgroundIsReported() {
        val chat = newChat()
        val titles = { nm.allNotifications.map { it.extras.getString(Notification.EXTRA_TITLE) } }
        use(chat, llm(CopyOnWriteArrayList(), say("ok"), 503 to "überlastet"))
        await(chat.send(app, "Zahnarzt eintragen"))
        assertEquals(emptyList<String>(), titles())
        await(chat.send(app, "Und Friseur"))
        assertEquals(listOf("Zahnarzt eintragen"), titles())
    }

    @Test
    fun providerErrorsAreShownAndHalfAnswersMarked() {
        fun error(body: String): String {
            val chat = newChat()
            val requests = CopyOnWriteArrayList<String>()
            use(chat, llm(requests, 200 to body, say("zu viel")))
            await(chat.send(app, "Hallo"))
            assertEquals(1, requests.size)
            assertEquals("user", chat.history.last().getString("role"))
            return chat.error!!
        }
        assertTrue(error("""{"error":{"code":429,"message":"Rate limit exceeded"}}""").contains("Rate limit exceeded"))
        assertTrue(error("""{"choices":[{"error":{"message":"Provider weg"},"message":{"content":"halb"}}]}""").contains("Provider weg"))
        assertTrue(error("<!DOCTYPE html>").contains("Base-URL"))
        assertTrue(error("{}").contains("Base-URL"))
        // Halbes JSON nicht ausführen und nicht 50-mal versuchen
        assertTrue(error("""{"choices":[{"finish_reason":"length","message":{"tool_calls":[{"id":"c","function":{"name":"create_file","arguments":"{\"filen"}}]}}]}""").contains("abgeschnitten"))

        val url = llm(CopyOnWriteArrayList(), 200 to """{"choices":[{"finish_reason":"length","message":{"content":"Es war einmal"}}]}""", 200 to """{"error":"Unexpected endpoint"}""")
        val p = Provider("p", "", url, "")
        assertEquals("Es war einmal … (vom Anbieter abgeschnitten)", Agent.request(p, "m", JSONArray(), Effort.STANDARD).getString("content"))
        assertTrue(assertThrows(java.io.IOException::class.java) { Agent.models(p) }.message!!.contains("Unexpected endpoint"))
    }

    @Test
    fun theModelLearnsWhenAReminderWillNotCome() {
        val chat = newChat()
        fun add(kind: String, item: String) = Agent.runTool(app, "add_item", """{"kind":"$kind","item":{"title":"x",$item}}""", chat)
        val now = LocalDateTime.now().withNano(0)
        assertTrue(add("tasks", """"remind_at":"${now.minusHours(1)}"""").contains("schon vorbei"))
        assertTrue(add("calendar", """"start":"${now.plusHours(1)}","remind_min":120""").contains("schon vorbei"))
        assertFalse(add("tasks", """"remind_at":"${now.plusHours(1)}"""").contains("schon vorbei"))
        assertFalse(add("tasks", """"remind_at":"$now"""").contains("schon vorbei")) // kommt sofort
        assertFalse(add("calendar", """"start":"${now.minusDays(9)}","remind_min":5,"repeat":"weekly"""").contains("schon vorbei"))
        // Felder, die bei dieser Liste nichts bewirken
        assertTrue(add("calendar", """"start":"$now","remind_at":"$now"""").startsWith("Fehler"))
        assertTrue(add("tasks", """"remind_min":5""").startsWith("Fehler"))
        assertTrue(add("tasks", """"repeat":"daily"""").startsWith("Fehler"))
        assertFalse(add("tasks", """"repeat":null""").startsWith("Fehler"))
        assertTrue(add("tasks", """"due":"2030-01-01","repeat":"daily","until":"2030-01-05"""").startsWith("Fehler"))
        assertFalse(add("tasks", """"due":"2030-01-01","repeat":"daily"""").startsWith("Fehler"))
        assertEquals(1, JSONArray(Agent.runTool(app, "list_items", """{"kind":"calendar","query":"WEEKLY"}""", chat)).length()) // Suchwort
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
            reply("""{"role":"assistant","content":null}"""), reply("""{"tool_calls":[{"id":"x"}]}"""),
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
        await(chat.retry(app)) // kaputter tool_call: Der halbe Durchlauf muss weg, sonst lehnt der Anbieter jede weitere Anfrage ab
        assertEquals("user", chat.history.last().getString("role"))
        val day = LocalDate.now().dayOfWeek.getDisplayName(java.time.format.TextStyle.FULL, java.util.Locale.GERMAN)
        // Die Uhrzeit steht hinten: Alles davor bleibt gleich und kommt beim Anbieter aus dem Cache
        val messages = JSONObject(requests[1]).getJSONArray("messages")
        assertTrue(messages.getJSONObject(messages.length() - 1).getString("content").contains("Jetzt ist $day, ${LocalDate.now()}T"))
        assertEquals("Hallo", messages.getJSONObject(1).getString("content"))
        assertFalse(chat.history.toString().contains("Jetzt ist"))
    }

    @Test
    fun modelsComeFromTheProviderWithTheirContext() {
        val requests = CopyOnWriteArrayList<String>()
        val url = llm(requests, 200 to """{"data":[{"id":"gross","context_length":2000000},{"id":"Alt"},{"id":"klein","max_model_len":8192},{"id":"mistral","max_context_length":131072}]}""", 200 to """[{"id":"x"}]""")
        assertEquals(listOf(Model("p", "Alt", 0), Model("p", "gross", 2_000_000), Model("p", "klein", 8192), Model("p", "mistral", 131_072)), Agent.models(Provider("p", "", "$url/", "test")))
        assertTrue(requests[0], requests[0].startsWith("GET /models ") && requests[0].contains("Authorization: Bearer test", ignoreCase = true))
        // OpenCode: nur Modelle, die Chat Completions können, Kontextgröße in "limit"
        val opencode = llm(requests, 200 to """{"data":[{"id":"gpt","api":{"responses":{}}},{"id":"kimi","api":{"chat-completions":{}},"limit":{"context":262144}}]}""")
        assertEquals(listOf(Model("p", "kimi", 262_144)), Agent.models(Provider("p", "", opencode, "")))
        assertEquals(listOf(Model("p", "x", 0)), Agent.models(Provider("p", "", url, ""))) // manche Anbieter liefern nur die Liste
        assertEquals(MAX_CONTEXT, newChat().apply { choose(app, Model("p", "gross", 2_000_000)) }.modelLimit)
    }

    @Test
    fun deepSeekGetsAThoughtWithEveryAnswer() {
        val requests = CopyOnWriteArrayList<String>()
        val chat = newChat()
        chat.history.addAll(listOf(message("Hallo"), JSONObject().put("role", "assistant").put("content", "von einem anderen Modell")))
        use(chat, llm(requests, 200 to """{"choices":[{"message":{"content":"ok","reasoning_content":"echt"}}]}""", say("ok"), say("ok")))
        chat.choose(app, Model("p", "deepseek-ai/DeepSeek-V4", 0))
        repeat(2) { await(chat.send(app, "weiter")) }
        fun thoughts(i: Int) = JSONObject(requests[i]).getJSONArray("messages").let { a -> (0 until a.length()).map { a.getJSONObject(it) } }.filter { it.getString("role") == "assistant" }.map { it.optString("reasoning_content") }
        assertEquals(listOf("…", "echt"), thoughts(1))
        chat.choose(app, Model("p", "anderes", 0))
        await(chat.send(app, "weiter"))
        assertEquals(listOf("", "", ""), thoughts(2)) // andere Anbieter lehnen das Feld womöglich ab
    }

    @Test
    fun openCodeGetsASessionPerChat() {
        // Der Testserver spielt Proxy und antwortet so auch für opencode.ai; anderen Anbietern verrät die App nichts davon
        fun head(host: String): String {
            val heads = CopyOnWriteArrayList<String>()
            val server = ServerSocket(0)
            thread(isDaemon = true) {
                server.accept().use { s ->
                    val input = s.getInputStream()
                    val head = StringBuilder()
                    while (!head.endsWith("\r\n\r\n")) head.append(input.read().toChar())
                    input.readNBytes(Regex("(?i)content-length: (\\d+)").find(head)!!.groupValues[1].toInt())
                    heads += head.toString().lowercase()
                    val body = say("ok").second
                    s.getOutputStream().write("HTTP/1.1 200 X\r\nContent-Length: ${body.length}\r\nConnection: close\r\n\r\n$body".toByteArray())
                }
            }
            System.setProperty("http.proxyHost", "127.0.0.1")
            System.setProperty("http.proxyPort", "${server.localPort}")
            try { Agent.request(Provider("p", "", "http://$host/v1", ""), "m", JSONArray(), Effort.STANDARD, "chat-7") }
            finally { System.clearProperty("http.proxyHost"); System.clearProperty("http.proxyPort") }
            return heads.single()
        }
        assertTrue(head("opencode.ai").let { "x-opencode-session: chat-7" in it && "user-agent: tellday/" in it })
        assertFalse("opencode" in head("andere.invalid"))
    }

    @Test
    fun contextWindowDropsOnlyTheOldestRounds() {
        val chat = newChat()
        repeat(30) {
            chat.history.add(message("Frage$it. " + "x".repeat(1500)))
            chat.history.add(JSONObject().put("role", "assistant").put("content", "y")) // kurz: so fiele ein Schnitt mitten in der Runde auf
        }
        val requests = CopyOnWriteArrayList<String>()
        val ok = 200 to """{"choices":[{"message":{"role":"assistant","content":"ok"}}]}"""
        use(chat, llm(requests, ok, ok, ok, ok, ok))
        fun sent(text: String): List<JSONObject> {
            await(chat.send(app, text))
            assertNull(chat.error)
            val a = JSONObject(requests.last()).getJSONArray("messages")
            return (1 until a.length()).map { a.getJSONObject(it) }
        }
        assertEquals(61, sent("alles").size) // Vorgabe: keine 20-Runden-Grenze mehr

        chat.context = 8_000
        val few = sent("wenig")
        assertTrue("${few.size}", few.size in 3..25)
        assertEquals("user", few.first().getString("role")) // nur ganze Runden
        assertTrue(few.last().getString("content").startsWith("wenig\n"))
        // Ein Foto zählt pauschal, nicht nach seiner Dateigröße: sonst vergäße die KI mit jedem Bild den ganzen Chat
        chat.context = 32_000
        chat.history.add(JSONObject().put("role", "user").put("content", JSONArray().put(JSONObject().put("type", "image_url").put("image_url", JSONObject().put("url", "data:image/jpeg;base64," + "A".repeat(300_000))))))
        chat.history.add(JSONObject().put("role", "assistant").put("content", "Schön"))
        assertTrue(sent("mit Foto").size > 60)

        chat.context = MAX_CONTEXT // das Modell kann weniger als eingestellt
        chat.choose(app, Model("p", "klein", 8_000))
        assertTrue(sent("Modellgrenze").size in 3..25)
        assertTrue(sent("z".repeat(90_000)).single().getString("content").startsWith("z".repeat(90_000))) // die letzte Runde geht immer mit
    }

    @Test
    fun failedRoundKeepsFinishedToolCallsAndDropsOldImages() {
        val chat = newChat()
        repeat(3) {
            val image = JSONObject().put("type", "image_url").put("image_url", JSONObject().put("url", "data:image/jpeg;base64,AAAA"))
            chat.history.add(JSONObject().put("role", "user").put("content", JSONArray().put(JSONObject().put("type", "text").put("text", "Foto $it")).put(image)))
        }
        val requests = CopyOnWriteArrayList<String>()
        use(chat, llm(requests, calls("add_item" to """{"kind":"shopping","item":{"name":"Milch"}}"""), 500 to "kaputt", say("Steht schon drauf.")))

        await(chat.send(app, "Milch auf die Liste"))
        assertTrue(chat.error!!.contains("500"))
        assertEquals(1, Store.list("shopping").size)
        // Die letzte Frage blieb ohne Antwort: Eine Lücke dazwischen, weil manche Server abwechselnde Rollen verlangen, und ihr Bild ist weg
        assertEquals(listOf("user", "user", "user", "assistant", "user", "assistant", "tool"), chat.history.map { it.getString("role") })
        assertEquals("[Bild] Foto 2", chat.history[2].getString("content"))
        assertEquals("[Bild] Foto 0", chat.history[0].getString("content")) // nur die letzten 3 Nachrichten behalten Bilder
        assertTrue(chat.history[1].get("content") is JSONArray)

        // Die nächste Anfrage enthält den erledigten Schritt, das Modell legt also nichts doppelt an
        assertEquals(2, chat.changes.size)
        await(chat.send(app, "Nochmal"))
        assertEquals(0, chat.changes.size) // „Rückgängig“ gilt nur für die letzte Nachricht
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
        for (part in listOf("cur", "", "CURRY")) assertTrue(part, blocked("https://rezepte.invalid/$part")) // auch Teilstücke verraten etwas
        chat.history.add(message("Und (siehe https://WWW.Klammer.invalid/a_(b)), „https://zitat.invalid/x“, [hier](https://link.invalid/y)."))
        for (u in listOf("https://klammer.invalid/a_(b", "https://zitat.invalid/x", "https://link.invalid/y")) assertFalse(u, blocked(u))
        chat.history.add(JSONObject().put("role", "assistant").put("content", "Siehe https://evil.invalid/?d=geheime+Notiz"))
        assertTrue(blocked("https://evil.invalid/?d=geheime+Notiz")) // die KI gibt sich nichts selbst frei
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
        val id = Store.add("memory", JSONObject().put("text", "alt")).getInt("id")
        fun remember() = listOf("add_item" to """{"kind":"memory","item":{"text":"x"}}""", "update_item" to """{"kind":"memory","id":$id,"fields":{"text":"x"}}""")
            .map { (tool, args) -> Agent.runTool(app, tool, args, chat).startsWith("Fehler") }
        for (tool in listOf("web_search", "fetch_url")) {
            chat.history.add(message("Such was"))
            chat.history.add(JSONObject().put("role", "assistant").put("tool_calls", JSONArray().put(JSONObject().put("id", "c").put("function", JSONObject().put("name", tool)))))
            chat.history.add(JSONObject().put("role", "tool").put("tool_call_id", "c").put("content", "Treffer"))
            assertEquals(tool, listOf(true, true), remember())
        }
        assertEquals("alt", Store.list("memory").single().getString("text"))
        chat.history.add(message("Merk dir x"))
        assertEquals(listOf(false, false), remember())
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
    fun entriesArriveInEveryShapeProvidersSendThem() {
        val chat = newChat()
        fun run(tool: String, args: String) = Agent.runTool(app, tool, args, chat)
        run("add_item", """{"kind":"shopping","item":{"name":"Milch","qty":"1 l"}}""")
        run("add_item", """{"kind":"shopping","item":"{\"name\":\"Eier\"}"}""") // als Text
        assertTrue(run("add_item", """{"kind":"shopping","item":{}}""").contains("direkt neben kind")) // so kam es bei deploy.com an
        run("add_item", """{"kind":"shopping","name":"Mehl"}""") // was die KI darauf schickt
        run("add_item", """{"kind":"shopping","item":{},"name":"Salz"}""")
        assertEquals(listOf("Milch", "Eier", "Mehl", "Salz"), Store.list("shopping").map { it.getString("name") })
        assertTrue(Store.list("shopping").none { it.has("kind") || it.has("item") })

        val id = Store.list("shopping")[0].getInt("id")
        fun milk() = Store.list("shopping")[0]
        run("update_item", """{"kind":"shopping","id":$id,"fields":{"done":true},"remove":["qty"]}""")
        assertTrue(milk().getBoolean("done"))
        assertFalse(milk().has("qty"))
        run("update_item", """{"kind":"shopping","id":$id,"name":"Hafermilch"}""")
        assertEquals("Hafermilch", milk().getString("name"))
        assertTrue(milk().getBoolean("done"))
        run("update_item", """{"kind":"shopping","id":$id,"fields":{"done":null}}""") // null entfernt weiterhin
        assertFalse(milk().has("done"))
        assertTrue(run("update_item", """{"kind":"shopping","id":$id,"fields":{}}""").contains("kam leer an"))
    }

    @Test
    fun manyEntriesGoInAtOnceAndABadOneDoesNotStopTheRest() {
        val chat = newChat()
        val res = Agent.runTool(app, "add_item", """{"kind":"shopping","items":[{"name":"Milch"},{"qty":"2"},{"name":"Eier","qty":"6"}]}""", chat)
        assertEquals(listOf("Milch", "Eier"), Store.list("shopping").map { it.getString("name") })
        assertTrue(res, res.startsWith("Fehler: Eintrag 2 fehlt noch")) // vorn, damit der Chat es rot zeigt
        assertEquals(3, res.lines().size)
        assertEquals(2, chat.changes.map { it.id }.distinct().count { id -> Store.list("shopping").any { it.getInt("id") == id } })
        assertTrue(chat.undoChanges())
        assertEquals(0, Store.list("shopping").size)
        val task = Agent.runTool(app, "add_item", """{"kind":"tasks","items":[{"title":"x","remind_min":5}]}""", chat)
        assertTrue(task, task.contains("remind_min' wirkt bei tasks nicht")) // dieselben Prüfungen wie einzeln
        assertEquals(0, Store.list("tasks").size)
    }

    @Test
    fun everyFieldAnEntryCanHaveIsNamedInTheTools() {
        // Strenge Anbieter lassen nur durch, was hier steht
        val all = setOf("name", "list", "qty", "done", "plan", "exercise", "day", "sets", "reps", "weight", "title", "text", "note", "start", "remind_min", "repeat", "until", "skip", "due", "remind_at", "servings", "minutes", "ingredients", "steps", "source", "date", "meal", "amount", "unit", "kcal", "protein", "carbs", "fat")
        for ((tool, key) in listOf("add_item" to "item", "update_item" to "fields")) {
            val f = (0 until TOOLS.length()).map { TOOLS.getJSONObject(it).getJSONObject("function") }.first { it.getString("name") == tool }
            val p = f.getJSONObject("parameters").getJSONObject("properties")
            for (o in listOfNotNull(p.getJSONObject(key), p.optJSONObject("items")?.getJSONObject("items"))) assertEquals(all, o.getJSONObject("properties").keys().asSequence().toSet())
        }
    }

    @Test
    fun toolErrorsGoBackToTheModelInsteadOfCrashing() {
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
    fun fetchReadsPagesButNeverReachesTheLocalNetwork() {
        fun blocked(url: String) = assertThrows(IllegalArgumentException::class.java) { fetch(url) }
        blocked(llm(CopyOnWriteArrayList(), 200 to "geheim"))
        /** Der Testserver spielt Proxy und antwortet so auch für öffentliche Adressen. */
        fun viaProxy(url: String, block: () -> Unit) {
            System.setProperty("http.proxyHost", "127.0.0.1")
            System.setProperty("http.proxyPort", "${URL(url).port}")
            try { block() } finally { System.clearProperty("http.proxyHost"); System.clearProperty("http.proxyPort") }
        }
        val requests = CopyOnWriteArrayList<String>()
        viaProxy(llm(requests, 302 to "", 200 to "Router", header = "Location: http://192.168.178.1/\r\n")) { blocked("http://9.9.9.9/") }
        assertEquals(1, requests.size) // der Router wurde nie gefragt
        val page = "<script>x</script ><p>Hallo</p>\n<STYLE a='b'>y</STYLE><b>Welt</b> " + "x".repeat(20_000)
        viaProxy(llm(requests, 200 to page, 200 to "Text" + "<script".repeat(100_000), 200 to "Text" + "<script>".repeat(100_000))) {
            val read = fetch("http://9.9.9.9/")
            assertTrue(read.take(60), read.startsWith("Webseite http://9.9.9.9/:\nHallo Welt x") && read.length < 8_100)
            assertTrue(webLinks(read).single().read)
            // Präparierte Seiten lasteten das Handy sonst minutenlang aus
            val began = System.nanoTime()
            repeat(2) { assertTrue(fetch("http://9.9.9.9/").startsWith("Webseite http://9.9.9.9/:\nText")) }
            assertTrue(System.nanoTime() - began < 5_000_000_000)
        }
    }

    @Test
    fun fetchBlocksLocalNetwork() {
        for (u in listOf("http://127.0.0.1/", "http://0.0.0.0/", "http://192.168.178.1/", "http://10.0.0.1/", "http://169.254.1.1/", "http://100.64.0.1/", "http://100.127.255.254/", "http://[fd00::1]/", "http://[::1]/")) {
            assertThrows(u, IllegalArgumentException::class.java) { requirePublic(URL(u)) }
        }
        // öffentliche Adressen gehen durch, auch direkt neben 100.64.0.0/10
        for (u in listOf("https://9.9.9.9/", "https://100.63.255.255/", "https://100.128.0.1/")) requirePublic(URL(u))
    }
}
