package app.planer

import android.app.Notification
import android.app.NotificationManager
import android.os.Looper
import android.view.View
import android.view.ViewGroup
import androidx.compose.runtime.snapshots.Snapshot
import androidx.compose.ui.node.RootForTest
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getAllSemanticsNodes
import androidx.compose.ui.semantics.getOrNull
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowChoreographer
import java.io.File
import java.time.Duration
import java.time.LocalDate
import java.time.LocalDateTime

/** Auf Englisch umgestellt, darf nirgends mehr Deutsch stehen: nicht in der Oberfläche, nicht bei der KI, nicht in dem, was die Stimme sagt. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class LanguageTest {
    private val app = RuntimeEnvironment.getApplication()

    @Before fun english() = Language.choose(app, Language.EN)
    @After fun german() = Language.choose(app, Language.DE) // gilt sonst auch für die anderen Tests

    /** Umlaute, deutsche Anführungszeichen und häufige Wörter; „Mo“ bis „So“ nennt die Tool-Beschreibung absichtlich. */
    private val german = Regex(
        """[äöüÄÖÜß„]|\b(der|das|und|oder|nicht|kein|keine|ist|wird|ein|eine|einen|mit|für|auf|von|zum|zur|dem|den|dein|deine|du|ich|nur|noch|alle|schon|Uhr|Heute|Einkauf|Kalender|Notiz|Notizen|Aufgabe|Aufgaben|Termin|Termine|Liste|Fehler|""" +
            """Gestoppt|Fertig|Abbrechen|Speichern|Stimme|Mann|Frau|Datei|Bild|Sprache|Erledigt|Montag|Dienstag|Mittwoch|Donnerstag|Freitag|Samstag|Sonntag|Januar|Februar|Juni|Juli|Oktober|Dezember|Titel|Datum|Menge|Artikel|Aus|Hoch|Niedrig|Mittel|Stumm|geladen|offen)\b""",
    )
    private fun assertEnglish(text: String) = assertNull("Deutsch in „${text.take(300)}“", german.find(text)?.value)

    @Test
    fun thePhoneDecidesUntilTheUserChooses() {
        Agent.prefs(app).edit().remove("language").commit()
        for ((phone, expected) in listOf("de" to Language.DE, "de-rCH" to Language.DE, "en-rUS" to Language.EN, "fr" to Language.EN)) {
            RuntimeEnvironment.setQualifiers(phone)
            Language.load(app)
            assertEquals(phone, expected, Language.current)
        }
        Language.choose(app, Language.DE)
        Language.load(app) // wie beim nächsten Start, das Handy steht auf Französisch
        assertEquals(Language.DE, Language.current)
    }

    @Test
    fun englishIsSpelledOutForTheVoice() {
        for ((written, spoken) in listOf(
            "At 14:35." to "At two thirty-five pee em.",
            "At 9:00 or 9:05, 0:10 and 12:30" to "At nine o'clock or nine oh five, twelve ten ay em and twelve thirty",
            "At 9 am, 5:30 p.m. and 12 PM" to "At nine ay em, five thirty pee em and twelve pee em",
            "9:00-10:30" to "nine o'clock to ten thirty",
            "until 2026-12-31" to "until December thirty-first, twenty twenty-six",
            "2026-01-02T07:15" to "January second, twenty twenty-six at seven fifteen",
            "On December 24th at 8:00" to "On December twenty-fourth at eight o'clock",
            "Dec 3, 2027 or Sept. 12" to "December third, twenty twenty-seven or September twelfth",
            "on 24 December and the 1st of May 2027" to "on the twenty-fourth of December and the first of May, twenty twenty-seven",
            "May 2027, in 1984, since 2003" to "May twenty twenty-seven, in nineteen eighty-four, since two thousand and three",
            "You may 5 times" to "You may five times",
            "May 3-5, 10am-12pm" to "May third to fifth, ten ay em to twelve pee em",
            "December 24-26, 2026 or 24-26 Dec" to "December twenty-fourth to twenty-sixth, twenty twenty-six or the twenty-fourth to the twenty-sixth of December",
            "\$5 million, €1.5 million and €2.5" to "five million dollars, one point five million euros and two point five euros",
            "€39.90 or $5, £1.00, 2,50 €" to "thirty-nine euros and ninety cents or five dollars, one pound, two euros and fifty cents",
            "2.5 kg, 1 kg and 1,500 g" to "two point five kilograms, one kilogram and one thousand five hundred grams",
            "3x10 at 80%" to "three times ten at eighty percent",
            "10-12 pieces, -5 °C" to "ten to twelve pieces, minus five degrees",
            "the 2nd set, 21st, 30th" to "the second set, twenty-first, thirtieth",
            "101, 2000, 1,000,000 and 2,300,017" to "one hundred and one, two thousand, one million and two million three hundred thousand and seventeen",
            "Call 0170 1234567890" to "Call zero one seven zero one two three four five six seven eight nine zero",
            "e.g. approx. 3 min as a PDF" to "for example approximately three minutes as a pee dee eff",
            "**Done!** See [page](https://x.example/1) or https://y.example/2" to "Done! See page or",
            "- Milk\n- 2 loaves" to "Milk two loaves",
        )) assertEquals(spoken, speakable(written))
    }

    @Test
    fun anythingCanBeSpokenWithoutCrashing() {
        val bits = listOf("0", "1", "99", "2026", "999999999", "1234567890123", ".", ",", ":", "-", " ", "\n", "€", "$", "%", "x", "am", "pm", "May ", "Dec", "the ", "kg", "th", "T", "in ", "ÄÖ", "(", "*")
        val random = java.util.Random(1)
        repeat(20_000) {
            val text = (0..random.nextInt(9)).joinToString("") { bits[random.nextInt(bits.size)] }
            val spoken = try { speakable(text) } catch (e: Exception) { throw AssertionError("„$text“", e) }
            assertFalse("„$text“ -> „$spoken“", spoken.any(Char::isDigit))
        }
    }

    @Test
    fun englishSentencesEndWhereTheyShould() {
        val text = "You have an appointment with Dr. Smith on the 24. Bring cash, e.g. for parking. That is all there is."
        for (size in listOf(1, 3, 7, 200)) {
            val s = Sentences()
            assertEquals("Stücke von $size", listOf("You have an appointment with Dr. Smith on the 24.", "Bring cash, e.g. for parking.", "That is all there is."), text.chunked(size).flatMap(s::add) + s.add("\n"))
        }
        for (t in listOf("Add milk and", "Add milk and.", "I also need eggs, um...", "Put it into my", "Milk, eggs,", "I was maybe going to")) assertTrue(t, unfinished(t))
        for (t in listOf("Add milk to the list.", "What is that for?", "I think so.", "Yes", "Delete that!", "Turn it on.", "")) assertFalse(t, unfinished(t))
    }

    @Test
    fun theAssistantIsToldEverythingInEnglish() {
        Store.onChange = {}
        Store.load(File.createTempFile("leer", ".db").apply { delete() })
        for (p in Persona.entries) {
            Agent.choosePersona(app, p)
            assertEnglish(Agent.system().getString("content"))
            assertEnglish("${p.title} ${p.note}")
        }
        Agent.choosePersona(app, Persona.STANDARD)
        assertTrue(Agent.system().getString("content").contains("in English"))
        for (i in 0 until TOOLS.length()) {
            val f = TOOLS.getJSONObject(i).getJSONObject("function")
            assertEnglish(f.getString("description"))
            step(f.getString("name"), "")?.let { assertEnglish(it); assertEquals(it, speakable(it)) }
        }
        Patience.SIGNS.forEach { assertEnglish(it); assertEquals(it, speakable(it)) }

        (Repeat.entries.map { it.title } + Effort.entries.map { it.title } + CallVoice.entries.flatMap { listOf(it.title, it.note) } + CallEngine.entries.flatMap { listOf(it.title, it.note) } + SpeechModel.entries.map { it.note } +
            SpeechModel.entries.mapNotNull { it.problem(Phone(1, 1, 1, true), true) } + Call.State.entries.map { it.title } + Store.exercises().map { it.name }).forEach(::assertEnglish)

        // Fehlermeldungen gehen an die KI und stehen rot im Chat
        val chat = Chat(File.createTempFile("chat", ".json").apply { delete() })
        for ((tool, args) in listOf(
            "add_item" to """{"kind":"calendar","item":{"title":"x","start":"tomorrow"}}""", "add_item" to """{"kind":"calendar","item":{"title":"x"}}""", "add_item" to """{"kind":"tasks"}""",
            "add_item" to """{"kind":"tasks","items":[{"title":"x","repeat":"daily"},{"title":"y","due":"z"}]}""", "add_item" to """{"kind":"fitness","item":{"exercise":"Plank","day":"Monday"}}""", "add_item" to """{"kind":"fitness","item":{"exercise":"Plank","day":"Mo","reps":5}}""", "add_item" to """{"kind":"fitness","item":{"exercise":"Hip thrust","day":"Mo"}}""",
            "add_item" to """{"kind":"exercises","item":{"name":"Squats","needs":[]}}""", "add_item" to """{"kind":"exercises","item":{"name":"x","needs":5}}""", "add_item" to """{"kind":"fitness","item":{"exercise":"Plank","day":"Mo","sets":-1}}""",
            "add_item" to """{"kind":"tasks","item":{"title":"x","remind_min":5}}""", "add_item" to """{"kind":"recipes","item":{"title":"x","ingredients":5}}""", "update_item" to """{"kind":"notes","id":99,"fields":{"text":"x"}}""", "delete_item" to """{"kind":"notes","id":99}""",
            "list_items" to """{"kind":"bogus"}""", "fetch_url" to """{"url":"https://x.example"}""", "bogus" to "{}",
        )) Agent.runTool(app, tool, args, chat).let { assertEnglish(it); assertTrue(it, failed(it) || it.startsWith("Unknown")) }
        assertEnglish(Agent.runTool(app, "list_exercises", "", chat))
        assertEnglish(parseResults(""))

        Store.add("shopping", JSONObject().put("name", "Milk"))
        assertEquals("Shopping list", Store.list("lists").single().getString("name"))
        Store.add("tasks", JSONObject().put("title", "Tyres").put("due", "2020-01-01"))
        TodayWidget.lines(LocalDate.now(), null).forEach(::assertEnglish)
    }

    @Test
    fun oldChatsKeepTheirErrorsAndSourcesInBothLanguages() {
        for (r in listOf("Fehler: x", "Error: x", "Nicht gefunden", "Not found")) assertTrue(failed(r))
        assertFalse(failed("""{"id":1}"""))
        for (r in listOf("Webseite https://a.example/b:\nx", "Web page https://a.example/b:\nx")) assertEquals(listOf(WebLink("a.example/b", "https://a.example/b", true)), webLinks(r))
    }

    @Test
    fun remindersAreEnglish() {
        val nm = shadowOf(app.getSystemService(NotificationManager::class.java))
        for (start in listOf(LocalDateTime.now().plusMinutes(1), LocalDateTime.now().plusDays(3))) {
            Notify.remind(app, JSONObject().put("id", 7).put("title", "Dentist"), start)
            val n = nm.getNotification(7)
            assertEnglish(n.extras.getString(Notification.EXTRA_TEXT)!!)
            n.actions?.forEach { assertEnglish(it.title.toString()) }
        }
    }

    // ---------- Oberfläche ----------

    private fun nodes(v: View): List<SemanticsNode> = (v as? RootForTest)?.semanticsOwner?.getAllSemanticsNodes(true).orEmpty() +
        (v as? ViewGroup)?.let { g -> (0 until g.childCount).flatMap { nodes(g.getChildAt(it)) } }.orEmpty()

    @Test // nur EIN Testfall mit Oberfläche je Klasse: Compose behält Zustand je JVM
    @Config(qualifiers = "de-w411dp-h2500dp") // hoch, damit Listen alles zeigen
    fun everyScreenAndDialogIsEnglish() {
        Store.load(app.getDatabasePath("planer.db"))
        val today = LocalDate.now()
        val plan = Store.add("plans", JSONObject().put("name", "Legs")).getInt("id")
        for (d in Store.DAYS) Store.add("fitness", JSONObject().put("plan", plan).put("exercise", "Squats").put("day", d).put("sets", 3))
        val list = Store.add("lists", JSONObject().put("name", "Groceries")).getInt("id")
        for (done in listOf(true, false)) Store.add("shopping", JSONObject().put("list", list).put("name", "Milk").put("done", done))
        Store.add("calendar", JSONObject().put("title", "Dentist").put("start", "${today}T09:00").put("repeat", "weekly").put("remind_min", 15))
        for (due in listOf(null, today.minusDays(1), today, today.plusDays(1))) Store.add("tasks", JSONObject().put("title", "Task $due").put("due", due?.toString() ?: JSONObject.NULL).put("remind_at", "${today.plusDays(1)}T09:00"))
        Store.add("tasks", JSONObject().put("title", "Old").put("done", true))
        Store.add("recipes", JSONObject("""{"title":"Pancakes","servings":2,"minutes":20,"ingredients":[{"name":"flour","qty":"200 g"},{"name":"salt"}],"steps":"Mix and fry.","source":"https://www.food.example/x"}"""))
        Store.add("notes", JSONObject().put("title", "Car").put("text", "Tyres"))
        Store.add("memory", JSONObject().put("text", "I eat everything"))
        Store.add("food", JSONObject("""{"name":"Muesli","date":"$today","meal":"breakfast","amount":50,"kcal":180,"protein":6,"carbs":30,"fat":4}"""))
        for (d in listOf(0L, 9L)) Store.add("weight", JSONObject().put("date", "${today.minusDays(d)}").put("weight", 80 + d))
        Agent.saveProviders(app, listOf(Provider("p", "Mine", "http://127.0.0.1:1", "")))

        // Bilder nur, wenn die Uhr weiterläuft: Offene Menüs fragen in jedem Bild ihre Lage ab, idle käme sonst nie zum Ende
        ShadowChoreographer.setPaused(true)
        ShadowChoreographer.setFrameDelay(Duration.ofMillis(50))
        // Das Handy bleibt deutsch: Auch die Datumsauswahl von Android muss der App folgen
        val activity = Robolectric.buildActivity(MainActivity::class.java).setup()
        assertEquals("en", activity.get().resources.configuration.locales[0].language)
        fun idle() = repeat(4) { Snapshot.sendApplyNotifications(); shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(200)) }
        fun all() = windows().flatMap(::nodes)
        val seen = sortedSetOf<String>()
        fun labels(n: SemanticsNode) = n.config.getOrNull(SemanticsProperties.Text).orEmpty().map { it.text } + n.config.getOrNull(SemanticsProperties.ContentDescription).orEmpty() +
            listOfNotNull(n.config.getOrNull(SemanticsProperties.StateDescription), n.config.getOrNull(SemanticsActions.OnClick)?.label, n.config.getOrNull(SemanticsProperties.PaneTitle))
        fun look() { idle(); all().flatMap(::labels).forEach { seen += it; assertEnglish(it) } }
        fun tap(label: String, first: Boolean = false) {
            val hits = all().filter { n -> n.config.getOrNull(SemanticsActions.OnClick) != null && label in labels(n) }
            assertTrue("„$label“ fehlt in $seen", hits.isNotEmpty())
            (if (first) hits.first() else hits.last()).config[SemanticsActions.OnClick].action!!()
            look()
        }
        look()
        tap("Show completed (1)")
        tap("Add task"); tap("Due on"); tap("Cancel"); tap("Reminder"); tap("OK"); tap("Time"); tap("Cancel"); tap("Repeat"); tap("Weekly"); tap("Cancel")
        for ((item, close) in listOf("AI providers" to "Done", "Voice input" to "Done", "Memory" to "Done", "Personality" to "Cancel", "Language" to "Cancel", "Backup" to "Done")) { tap("Settings"); tap(item); tap(close) }
        tap("Settings"); tap("Backup"); tap("Delete all entries"); tap("Cancel"); tap("Done")
        tap("Settings"); tap("Calls"); tap("Automatic"); tap("Cancel"); tap("Done")
        tap("Settings"); tap("AI providers"); tap("Mine"); tap("Delete provider"); tap("Cancel"); tap("Cancel"); tap("Add provider"); tap("Cancel"); tap("Done")
        tap("Chat"); tap("More"); tap("Context window"); tap("Cancel"); tap("More"); tap("Reasoning effort"); tap("Cancel"); tap("Choose a model"); tap("Cancel"); tap("All chats"); tap("New chat")
        tap("Shopping"); tap("Edit list"); tap("Rename"); tap("Cancel"); tap("Edit list"); tap("Delete list"); tap("Cancel"); tap("Milk", first = true); tap("Cancel"); tap("Delete ticked items (1)")
        tap("Recipes"); tap("Pancakes"); tap("+"); tap("Add to shopping list"); tap("Edit"); tap("Cancel"); tap("All recipes"); tap("Add recipe"); tap("Cancel")
        assertEquals(listOf("flour" to "300 g", "salt" to ""), Store.list("shopping").filter { it.getString("name") != "Milk" }.map { it.getString("name") to it.optString("qty") })
        tap("Settings"); tap("Calls"); tap("Android"); tap("Done")
        tap("Fitness"); tap("Add exercise on Monday"); tap("Choose exercise"); tap("Deadlift"); tap("Choose exercise"); tap("Running"); tap("Choose exercise"); tap("New exercise"); tap("Cancel"); tap("Cancel")
        tap("Nutrition"); tap("Muesli"); tap("Dinner"); tap("Cancel"); tap("Tap to set daily goals"); tap("Cancel"); tap("Previous day"); tap("Next day")
        tap("Breakfast: add food"); tap("Muesli"); tap("100 g"); tap("Cancel"); tap("Enter by hand"); tap("Cancel"); tap("Back")
        tap("Weight"); tap("Year"); tap("Add weight"); tap("Date"); tap("Cancel"); tap("Cancel"); tap("Set target weight"); tap("Cancel")
        tap("Workout")
        tap("Calendar"); tap("Add event"); tap("Cancel"); tap("Delete"); tap("Only this one")
        tap("Notes"); tap("Tyres"); tap("Delete"); tap("Cancel"); tap("Done")
        assertTrue("$seen", seen.containsAll(listOf("Mon", "Overdue")) && seen.size > 150)

        // Die Wahl im Menü stellt sofort um
        tap("Settings"); tap("Language")
        all().last { "Deutsch" in labels(it) && it.config.getOrNull(SemanticsActions.OnClick) != null }.config[SemanticsActions.OnClick].action!!()
        assertEquals(Language.DE, Language.current)
        // recreate() aus der App heraus baut die Activity neu, stolpert in Robolectric 4.14 aber am Ende über das noch fehlende Fenster
        assertNotSame(activity.get(), activity.also { runCatching { idle() } }.get())
        assertEquals("de", activity.get().resources.configuration.locales[0].language)
        Robolectric.buildActivity(MainActivity::class.java).setup() // wie beim nächsten Start
        idle()
        assertTrue(all().flatMap(::labels).containsAll(listOf("Einkauf", "Kalender", "Notizen")))
    }

    /** Alle Fenster, auch Dialoge und Menüs. */
    private fun windows(): List<View> {
        val global = Class.forName("android.view.WindowManagerGlobal")
        @Suppress("UNCHECKED_CAST")
        return (global.getDeclaredField("mViews").apply { isAccessible = true }.get(global.getMethod("getInstance").invoke(null)) as List<View>).toList()
    }
}
