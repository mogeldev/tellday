package app.planer

import android.content.pm.ServiceInfo
import android.media.AudioManager
import android.os.Looper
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
import java.io.IOException
import java.net.ServerSocket
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.concurrent.thread
import kotlin.math.sin

/** Telefonieren: alles außer Mikrofon, Spracherkennung und Stimme selbst. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class CallTest {
    private val app = RuntimeEnvironment.getApplication()

    @Test
    fun numbersDatesAndAbbreviationsAreSpelledOut() {
        for ((written, spoken) in listOf(
            "Um 14:35 Uhr." to "Um vierzehn Uhr fünfunddreißig.",
            "Um 9:00 oder 13.30 Uhr." to "Um neun Uhr oder dreizehn Uhr dreißig.",
            "Um 1 Uhr, 0:05 Uhr und 21 Uhr" to "Um ein Uhr, null Uhr fünf und einundzwanzig Uhr",
            "Am 24.12. um 8 Uhr" to "Am vierundzwanzigsten Dezember um acht Uhr",
            "Der 3.1.2027 ist frei." to "Der dritte Januar zweitausendsiebenundzwanzig ist frei.",
            "am 1. Mai und der 7. Juni" to "am ersten Mai und der siebte Juni",
            "bis 2026-12-31" to "bis einunddreißigsten Dezember zweitausendsechsundzwanzig",
            "2026-01-02T07:15" to "zweiten Januar zweitausendsechsundzwanzig um sieben Uhr fünfzehn",
            "das 2. Training" to "das zweite Training",
            "39,90 € oder 5 €, 1,00 Euro" to "neununddreißig Euro neunzig oder fünf Euro, ein Euro",
            "2,5 kg und 1.500 g" to "zwei Komma fünf Kilo und fünfzehnhundert Gramm",
            "3x10 mit 80%" to "drei mal zehn mit achtzig Prozent",
            "10-12 Stück, -5 °C" to "zehn bis zwölf Stück, minus fünf Grad",
            "1 Stunde, 1 Termin, Teil 1." to "eine Stunde, ein Termin, Teil eins.",
            "1984, 2000, 101, 1000, 21" to "neunzehnhundertvierundachtzig, zweitausend, einhunderteins, eintausend, einundzwanzig",
            "1000000 und 2.300.017" to "eine Million und zwei Millionen dreihunderttausendsiebzehn",
            "Tel. 0170 1234567890" to "Tel. null eins sieben null eins zwei drei vier fünf sechs sieben acht neun null",
            "z. B. ca. 3 Min. als PDF" to "zum Beispiel circa drei Minuten als peh deh eff",
            "**Fertig!** Siehe [Seite](https://x.example/1) oder https://y.example/2" to "Fertig! Siehe Seite oder",
            "- Milch\n- 2 Brote" to "Milch zwei Brote",
        )) assertEquals(spoken, speakable(written))
    }

    @Test
    fun anythingCanBeSpokenWithoutCrashing() {
        // Was die KI schickt, steht nicht in unserer Hand: Ein Absturz beendete das Gespräch
        val bits = listOf("0", "1", "99", "2026", "999999999", "1234567890123", ".", ",", ":", "-", " ", "\n", "€", "%", "x", "Uhr", "Mai", "der ", "kg", "T", "ÄÖ", "(", "*")
        val random = java.util.Random(1)
        repeat(20_000) {
            val text = (0..random.nextInt(9)).joinToString("") { bits[random.nextInt(bits.size)] }
            val spoken = try { speakable(text) } catch (e: Exception) { throw AssertionError("„$text“", e) }
            assertFalse("„$text“ -> „$spoken“", spoken.any(Char::isDigit))
        }
    }

    @Test
    fun sentencesComeOutAsSoonAsTheyAreComplete() {
        fun split(text: String, size: Int): List<String> {
            val s = Sentences()
            return text.chunked(size).flatMap(s::add) + s.add("\n")
        }
        val text = "Klar! Am 24. Dezember um 14.30 Uhr, z. B. bei Dr. Schäfer. Passt das? „Ja.“ Gut"
        val expected = listOf("Klar! Am 24. Dezember um 14.30 Uhr, z. B. bei Dr. Schäfer.", "Passt das? „Ja.“ Gut") // zu kurz für sich allein
        for (size in listOf(1, 3, 7, 200)) assertEquals("Stücke von $size", expected, split(text, size))
        val s = Sentences()
        assertEquals(emptyList<String>(), s.add("Morgen ist noch alles frei!")) // kommt noch „?“ oder ein Anführungszeichen?
        assertEquals(listOf("Morgen ist noch alles frei!"), s.add(" Ich"))
        assertEquals(listOf("Ich warte."), s.add(" warte.\n")) // ein Zeilenende beendet auch Kurzes
    }

    /** [seconds] Ton der Lautstärke [volume] in Stücken, wie das Mikrofon sie liefert. */
    private fun tone(seconds: Double, volume: Float) = List((seconds * 50).toInt()) { FloatArray(Endpointer.BLOCK) { i -> volume * sin(i * 0.1f) } }

    @Test
    fun aPauseEndsTheSentenceEvenInANoisyRoom() {
        for (noise in listOf(0.0005f, 0.01f)) {
            val ear = Endpointer()
            fun feed(blocks: List<FloatArray>) = blocks.indexOfFirst(ear::add)
            assertEquals(-1, feed(tone(6.0, noise)))
            assertFalse(ear.speaking)
            repeat(3) { // Klopfen
                assertEquals(-1, feed(tone(0.06, 0.3f)))
                assertEquals(-1, feed(tone(1.0, noise)))
            }
            assertFalse(ear.speaking)
            assertEquals(-1, feed(tone(1.5, 0.2f)))
            assertTrue(ear.speaking)
            assertEquals(-1, feed(tone(1.2, noise))) // kurz überlegt
            assertEquals(-1, feed(tone(1.5, 0.2f)))
            assertEquals(Endpointer.PAUSE - 1, feed(tone(4.0, noise)))
            val seconds = ear.pcm().size / Voice.RATE.toDouble()
            assertTrue("$seconds s", seconds in 6.1..6.4) // samt einer halben Sekunde davor
        }
    }

    @Test
    fun anUnfinishedSentenceGetsMoreTimeUntilTheNextWord() {
        val ear = Endpointer()
        fun feed(blocks: List<FloatArray>) = blocks.indexOfFirst(ear::add)
        feed(tone(2.0, 0.001f))
        feed(tone(1.0, 0.2f))
        assertEquals(-1, feed(tone(0.5, 0.001f)))
        ear.pause = Endpointer.THINKING
        assertEquals(-1, feed(tone(2.4, 0.001f))) // überlegt fast drei Sekunden
        assertEquals(-1, feed(tone(1.0, 0.2f)))
        assertEquals(Endpointer.PAUSE - 1, feed(tone(4.0, 0.001f))) // danach gilt wieder die normale Pause
    }

    @Test
    fun halfSentencesAreRecognized() {
        for (t in listOf("Setz Milch und", "Setz Milch und.", "Ich brauche noch Eier, ähm...", "Trag einen Termin ein für den", "Erinnere mich daran, dass", "Milch, Eier,", "Ich wollte morgen vielleicht noch"))
            assertTrue(t, unfinished(t))
        for (t in listOf("Setz Milch auf die Liste.", "Was steht morgen an?", "Trag das ein.", "Ja", "Ja.", "Nein danke", "Lösch das!", "Schalte es auf laut.", "", "."))
            assertFalse(t, unfinished(t))
    }

    @Test
    fun unmutingAfterALongPauseDoesNotHangUp() {
        var silence = Silence()
        fun wait(seconds: Int, muted: Boolean) = (1..seconds * 50).all { silence.add(false, muted) }
        assertTrue(wait(50, false))
        assertTrue(wait(70, true)) // länger stumm, als sonst gewartet wird
        assertTrue(wait(59, false))
        assertFalse(wait(2, false))
        silence = Silence()
        assertFalse(wait(301, true))
    }

    @Test
    fun watchingAVideoGivesMoreTime() {
        val silence = Silence()
        fun wait(seconds: Int, away: Boolean) = (1..seconds * 50).all { silence.add(false, false, away) }
        assertTrue(wait(50, false))
        assertTrue(wait(290, true)) // in einer anderen App
        assertTrue(wait(50, false)) // wieder da: von vorn
        assertFalse(wait(20, false))
        assertFalse(wait(310, true))
    }

    @Test
    fun onlyARealPhoneCallHangsUp() {
        assertFalse(phoning(AudioManager.MODE_NORMAL, AudioManager.MODE_NORMAL)) // ein Video ändert den Modus nicht
        assertTrue(phoning(AudioManager.MODE_RINGTONE, AudioManager.MODE_NORMAL))
        assertTrue(phoning(AudioManager.MODE_IN_CALL, AudioManager.MODE_NORMAL))
        assertTrue(phoning(AudioManager.MODE_IN_COMMUNICATION, AudioManager.MODE_NORMAL)) // z. B. WhatsApp
        assertFalse(phoning(AudioManager.MODE_IN_COMMUNICATION, AudioManager.MODE_IN_COMMUNICATION)) // stand schon vorher so
        assertFalse(phoning(AudioManager.MODE_NORMAL, AudioManager.MODE_IN_COMMUNICATION))
    }

    @Test
    fun aCallKeepsTheMicrophoneInTheBackground() {
        fun start() = Robolectric.buildService(WorkService::class.java).create().startCommand(0, 1).get()
        fun shown(s: WorkService) = shadowOf(s).lastForegroundNotification
        fun title(s: WorkService) = shown(s).extras.getString("android.title")
        WorkService.begin(app) // die KI arbeitet noch in einem anderen Chat
        val service = start()
        assertEquals("Tellday arbeitet …", title(service))
        assertFalse(WorkService.listening)
        WorkService.beginCall(app)
        assertTrue(WorkService.listening)
        assertEquals(ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE, service.foregroundServiceType)
        assertEquals("Telefonat mit Tellday", title(service))
        assertEquals(listOf("Auflegen"), shown(service).actions.map { it.title.toString() })
        WorkService.endCall()
        assertFalse(WorkService.listening)
        assertFalse(shadowOf(service).isStoppedBySelf) // der andere Chat arbeitet weiter, ohne Mikrofon
        assertEquals("Tellday arbeitet …", title(service))
        assertEquals(ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC, service.foregroundServiceType)
        WorkService.end()
        assertTrue(shadowOf(service).isStoppedBySelf)

        WorkService.beginCall(app) // nur das Telefonat
        val second = start()
        assertTrue(WorkService.listening)
        WorkService.endCall()
        assertTrue(shadowOf(second).isStoppedBySelf)
    }

    @Test
    fun aRoomThatGetsLouderDoesNotKeepTheSentenceOpen() {
        val ear = Endpointer()
        tone(2.0, 0.001f).forEach(ear::add)
        tone(1.0, 0.2f).forEach(ear::add)
        assertTrue(tone(20.0, 0.03f).any(ear::add)) // ab jetzt läuft die Lüftung
    }

    @Test
    fun voicesAreReadyToUse() {
        for (v in CallVoice.entries) {
            val wav = ByteBuffer.wrap(app.assets.open("voices/${v.sample}.wav").use { it.readBytes() }).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals("${v.sample}: 24 kHz, mono, 16 Bit, Daten ab Byte 44", listOf(Tts.RATE, 1, 16, wav.capacity() - 44), listOf(wav.getInt(24), wav.getShort(22).toInt(), wav.getShort(34).toInt(), wav.getInt(40)))
            assertTrue((wav.capacity() - 44) / 2 / Tts.RATE in 3..8) // so viel nutzt Articulino
        }
        Tts.choose(app, CallVoice.MANN)
        assertEquals(CallVoice.MANN, Tts.voice(app))
    }

    @Test
    fun longWaitsAreFilledButShortOnesAreNot() {
        /** Was in [seconds] Stille zu hören ist, jede Ansage dauert eine Sekunde; [step] nennt den Schritt zum Zeitpunkt. */
        fun wait(seconds: Int, step: (Double) -> String?): List<Pair<Int, String>> {
            val patience = Patience()
            var last = 0.0
            return (0..seconds * 5).mapNotNull { i ->
                val t = i / 5.0
                patience.next(((t - last) * 1000).toLong(), step(t))?.let { last = t + 1; t.toInt() to it }
            }
        }
        assertEquals(emptyList<Any>(), wait(2) { "Ich schaue in deinen Kalender." }) // schnelle Antworten bleiben ungestört
        assertEquals(listOf(2 to "A", 11 to Patience.SIGNS[0]), wait(12) { "A" }) // denselben Schritt nur einmal
        assertEquals(listOf(8 to Patience.SIGNS[0], 11 to "B"), wait(15) { if (it < 10) null else "B" })
        val signs = wait(120) { null }
        assertEquals(7, signs.size) // zwei Minuten: nicht stumm, aber auch keine Nervensäge
        assertEquals(signs.map { it.first }, signs.map { it.first }.sorted())
        assertTrue(signs.zipWithNext().all { (a, b) -> a.second != b.second })
    }

    @Test
    fun stepsAreNamedInPlainWords() {
        assertEquals("Ich schaue im Netz nach: Hotpot Rezept.", step("web_search", """{"query":"Hotpot Rezept"}"""))
        assertEquals("Ich schaue in deinen Kalender.", step("list_items", """{"kind":"calendar"}"""))
        assertEquals("Ich schaue im Netz nach.", step("web_search", "{kaputt"))
        assertNull(step("delete_item", """{"kind":"notes","id":1}""")) // gelöscht wird erst nach einem Ja
        for (i in 0 until TOOLS.length()) step(TOOLS.getJSONObject(i).getJSONObject("function").getString("name"), "")?.let { assertEquals(it, speakable(it)) }
    }

    @Test
    fun theCallHasItsOwnEffortAndReportsItsSteps() {
        Store.onChange = {}
        Store.load(File.createTempFile("leer", ".db").apply { delete() })
        val requests = CopyOnWriteArrayList<String>()
        Agent.saveProviders(app, listOf(Provider("p", "", llm(requests, calling("list_items", """{"kind":"notes"}"""), stream("Leer."), stream("Ja."), stream("Ja."), stream("Ja.")), "")))
        val chat = Chat(File.createTempFile("chat", ".json").apply { delete() })
        chat.choose(app, Model("p", "m", 0))
        chat.chooseEffort(app, Effort.HIGH)
        val steps = mutableListOf<String>()
        say(chat, "Was steht in den Notizen?", Live(null, Effort.OFF, { tool, args -> steps += "$tool $args" }) {})
        assertEquals(listOf("""list_items {"kind":"notes"}"""), steps)
        say(chat, "Und?", Live(null) {}) // automatisch: wie im Chat
        say(chat, "Und?", Live(Model("p", "schnell", 0)) {}) // bei anderem Modell nichts mitschicken
        say(chat, "Und?", Live(Model("p", "schnell", 0), Effort.LOW) {})
        assertEquals(listOf("none", "none", "high", "", "low"), requests.map { JSONObject(it).optString("reasoning_effort") })
        Agent.chooseCallEffort(app, Effort.OFF)
        Agent.loadProviders(app)
        assertEquals(Effort.OFF, Agent.callEffort)
        Agent.chooseCallEffort(app, null)
        Agent.loadProviders(app)
        assertNull(Agent.callEffort)
        Agent.rememberEffort(app, Effort.STANDARD)
    }

    /** KI-Server, der [replies] nacheinander schickt, und die Anfragen dazu. */
    private fun llm(requests: MutableList<String>, vararg replies: String): String {
        val server = ServerSocket(0)
        thread(isDaemon = true) {
            for (body in replies) server.accept().use { s ->
                val head = StringBuilder()
                while (!head.endsWith("\r\n\r\n")) head.append(s.getInputStream().read().toChar())
                requests += String(s.getInputStream().readNBytes(Regex("(?i)content-length: (\\d+)").find(head)!!.groupValues[1].toInt()))
                s.getOutputStream().write("HTTP/1.1 200 X\r\nConnection: close\r\n\r\n$body".toByteArray())
            }
        }
        return "http://127.0.0.1:${server.localPort}"
    }

    private fun delta(d: String, finish: String? = null) = """data: {"choices":[{"index":0,"delta":$d,"finish_reason":${finish?.let { "\"$it\"" }}}]}""" + "\n\n"
    private fun stream(vararg text: String) = text.joinToString("") { delta("""{"content":"$it"}""") } + delta("{}", "stop") + "data: [DONE]\n\n"
    private fun calling(name: String, args: String) = delta("""{"role":"assistant","content":null,"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"$name","arguments":""}}]}""") +
        args.chunked(5).joinToString("") { delta("""{"tool_calls":[{"index":0,"function":{"arguments":${JSONObject.quote(it)}}}]}""") } + delta("{}", "tool_calls") + "data: [DONE]\n\n"

    private fun ask(url: String, onText: (String) -> Unit) = Agent.request(Provider("p", "", url, ""), "m", JSONArray(), Effort.STANDARD, onText = onText)

    @Test
    fun aStreamGivesTheSameAnswerAsAPlainReply() {
        val heard = mutableListOf<String>()
        val requests = CopyOnWriteArrayList<String>()
        // Kommentarzeilen und ein leerer Schluss mit Verbrauch kommen bei echten Anbietern vor
        val m = ask(llm(requests, ": warte\n\n" + delta("""{"role":"assistant","content":""}""") + delta("""{"reasoning_content":"hm"}""") + stream("Hal", "lo ", "Ü!") + "data: {\"choices\":[],\"usage\":{}}\n\n"), heard::add)
        assertEquals("Hallo Ü!", m.getString("content"))
        assertEquals("hm", m.getString("reasoning_content"))
        assertEquals("assistant", m.getString("role"))
        assertEquals(listOf("Hal", "lo ", "Ü!"), heard)
        assertTrue(JSONObject(requests[0]).getBoolean("stream"))

        val c = ask(llm(requests, calling("add_item", """{"kind":"notes","item":{"text":"a \"b\""}}""")), heard::add).getJSONArray("tool_calls").getJSONObject(0)
        assertEquals("c1", c.getString("id"))
        assertEquals("add_item", c.getJSONObject("function").getString("name"))
        assertEquals("a \"b\"", JSONObject(c.getJSONObject("function").getString("arguments")).getJSONObject("item").getString("text"))

        heard.clear() // Server, der das Streamen nicht kennt
        assertEquals("Ganz", ask(llm(requests, """{"choices":[{"message":{"role":"assistant","content":"Ganz"}}]}"""), heard::add).getString("content"))
        assertEquals(listOf("Ganz"), heard)
    }

    @Test
    fun streamsOfPickyProvidersKeepEveryToolCall() {
        fun calls(body: String) = ask(llm(mutableListOf(), body)) {}.getJSONArray("tool_calls").let { a -> (0 until a.length()).map(a::getJSONObject) }
            .map { "${it.getString("id")} ${it.getJSONObject("function").getString("name")} ${it.getJSONObject("function").getString("arguments")}" }
        fun call(id: String, name: String?, args: String, index: String = "\"index\":0,") = delta("""{"tool_calls":[{$index"id":"$id","function":{"name":${name?.let { "\"$it\"" }},"arguments":${JSONObject.quote(args)}}}]}""")
        val end = delta("{}", "tool_calls") + "data: [DONE]\n\n"
        // die id leer in jedem weiteren Stück
        assertEquals(listOf("c1 add_item {\"a\":1}"), calls(call("c1", "add_item", "{\"a\"") + call("", "", ":1}") + end))
        // mehrere Aufrufe ohne oder alle mit derselben Nummer
        for (index in listOf("", "\"index\":0,")) assertEquals(listOf("c1 add_item {}", "c2 list_items {}"), calls(call("c1", "add_item", "{}", index) + call("c2", "list_items", "{}", index) + end))
        // eine neue id in jedem Stück, der Name aber nur im ersten
        assertEquals(listOf("c1 add_item {\"a\":1}"), calls(call("c1", "add_item", "{\"a\"") + call("c2", null, ":1}") + end))
        // ein leerer Schluss ist keiner: Die Verbindung riss danach ab
        assertThrows(IOException::class.java) { ask(llm(mutableListOf(), delta("""{"content":"Halb"}""", ""))) {} }
    }

    @Test
    fun aBrokenStreamIsAnErrorAndNotAnAnswer() {
        fun error(body: String) = assertThrows(IOException::class.java) { ask(llm(mutableListOf(), body)) {} }.message!!
        assertTrue(error(delta("""{"content":"Ich lösche"}""")).contains("brach mittendrin ab"))
        assertTrue(error("data: {\"error\":{\"message\":\"überlastet\"}}\n\n").contains("überlastet"))
        assertTrue(error(delta("""{"content":"x"}""") + "data: {\"choices\":[{\"delta\":{},\"error\":{\"message\":\"weg\"}}]}\n\n").contains("weg"))
        assertTrue(error(delta("""{"tool_calls":[{"index":0,"id":"a","function":{"name":"add_item","arguments":"{"}}]}""") + delta("{}", "length")).contains("zu lang"))
    }

    private fun say(chat: Chat, text: String, live: Live?) {
        val job = chat.send(app, text, live = live)
        while (!job.isCompleted) { shadowOf(Looper.getMainLooper()).idle(); Thread.sleep(5) }
        assertNull(chat.error)
    }

    @Test
    fun onThePhoneNothingIsDeletedWithoutAsking() {
        Store.onChange = {}
        Store.load(File.createTempFile("leer", ".db").apply { delete() })
        val id = Store.add("notes", JSONObject().put("text", "wichtig")).getInt("id")
        val delete = calling("delete_item", """{"kind":"notes","id":$id}""")
        val requests = CopyOnWriteArrayList<String>()
        Agent.saveProviders(app, listOf(Provider("p", "", llm(requests, delete, delete, stream("Wirklich?"), stream("Morgen ist frei."), delete, stream("Wirklich?"), delete, stream("Weg."), stream("Gern.")), "")))
        val chat = Chat(File.createTempFile("chat", ".json").apply { delete() })
        chat.choose(app, Model("p", "chat-modell", 0))
        // Zusatzfelder des Chat-Modells lehnte der Anbieter des Telefon-Modells womöglich ab
        chat.history.add(JSONObject().put("role", "user").put("content", "Hallo"))
        chat.history.add(JSONObject().put("role", "assistant").put("content", "Hi").put("reasoning_content", "grübel"))
        val heard = StringBuilder()
        val live = Live(Model("p", "telefon-modell", 0)) { heard.append(it) }
        fun left() = Store.list("notes").size

        say(chat, "Lösch die Notiz", live) // auch nicht, wenn die KI es in derselben Runde gleich noch einmal versucht
        assertEquals(1, left())
        say(chat, "Wie ist morgen?", live)
        say(chat, "Lösch die Notiz", live) // die erste Frage ist überholt
        assertEquals(1, left())
        say(chat, "Ja", live)
        assertEquals(0, left())
        say(chat, "Danke", live)

        assertTrue(heard.contains("Wirklich?\n")) // das Ende einer Nachricht beendet auch den Satz
        assertEquals(setOf("telefon-modell"), requests.map { JSONObject(it).getString("model") }.toSet())
        fun last(i: Int) = JSONObject(requests[i]).getJSONArray("messages").let { a -> (0 until a.length()).map { a.getJSONObject(it) } }.last { it.getString("role") == "user" }.getString("content")
        assertFalse(requests[0].contains("grübel"))
        assertTrue(last(0).contains("telefoniert"))
        assertFalse(chat.history.toString().contains("telefoniert")) // steht nur in der Anfrage
        assertEquals("chat-modell", chat.model?.id)
        assertEquals(1, chat.changes.size) // nach dem Auflegen rücknehmbar, auch wenn danach noch gesprochen wurde
        assertTrue(chat.undoChanges())
        assertEquals(1, left())
    }

    @Test
    fun typedMessagesStayAsTheyWere() {
        Store.onChange = {}
        Store.load(File.createTempFile("leer", ".db").apply { delete() })
        val id = Store.add("notes", JSONObject().put("text", "alt")).getInt("id")
        val requests = CopyOnWriteArrayList<String>()
        fun plain(message: String) = """{"choices":[{"message":$message}]}"""
        Agent.saveProviders(app, listOf(Provider("p", "", llm(requests,
            plain("""{"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"delete_item","arguments":"{\"kind\":\"notes\",\"id\":$id}"}}]}"""), plain("""{"content":"Gelöscht"}""")), "")))
        val chat = Chat(File.createTempFile("chat", ".json").apply { delete() })
        chat.choose(app, Model("p", "m", 0))
        say(chat, "Lösch die Notiz", null)
        assertEquals(0, Store.list("notes").size)
        assertFalse(requests[0].contains("telefoniert"))
        assertFalse(JSONObject(requests[0]).has("stream"))
    }

    @Test
    fun aDeletedProviderFallsBackToTheChatModel() {
        Agent.saveProviders(app, listOf(Provider("p", "", "http://x.invalid", ""), Provider("q", "", "http://y.invalid", "")))
        val chat = Chat(File.createTempFile("chat", ".json").apply { delete() })
        chat.choose(app, Model("p", "m", 0))
        Agent.chooseCallModel(app, Model("q", "schnell", 0))
        Agent.loadProviders(app) // wie beim nächsten Start
        assertEquals("schnell", Call.model(chat)?.id)
        Agent.saveProviders(app, Agent.providers.filter { it.id == "p" })
        assertEquals("m", Call.model(chat)?.id)
        Agent.chooseCallModel(app, null)
        Agent.loadProviders(app)
        assertNull(Agent.callModel)
    }
}
