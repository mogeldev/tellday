package app.planer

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
import androidx.compose.ui.text.AnnotatedString
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowChoreographer
import java.time.Duration
import java.time.LocalDate

/** Essen suchen und eintragen, Ziele setzen, Gewicht verfolgen, so wie es der Nutzer antippt. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], qualifiers = "de-w360dp-h1400dp")
class NutritionScreenTest {
    private fun nodes(v: View): List<SemanticsNode> = (v as? RootForTest)?.semanticsOwner?.getAllSemanticsNodes(true).orEmpty() +
        (v as? ViewGroup)?.let { g -> (0 until g.childCount).flatMap { nodes(g.getChildAt(it)) } }.orEmpty()

    /** Alle Fenster, auch Dialoge. */
    private fun windows(): List<View> {
        val global = Class.forName("android.view.WindowManagerGlobal")
        @Suppress("UNCHECKED_CAST")
        return (global.getDeclaredField("mViews").apply { isAccessible = true }.get(global.getMethod("getInstance").invoke(null)) as List<View>).toList()
    }

    @Test // nur EIN Testfall: Compose behält Zustand je JVM
    fun foodAndWeightAreTracked() {
        Store.load(RuntimeEnvironment.getApplication().getDatabasePath("planer.db"))
        FoodFacts.host = foodServer { 200 to PRODUCTS }
        ShadowChoreographer.setPaused(true)
        ShadowChoreographer.setFrameDelay(Duration.ofMillis(50))
        val today = LocalDate.now()
        for ((d, kg) in listOf(80L to 84.2, 45L to 83.0, 28L to 82.1, 20L to 82.4, 12L to 81.3, 5L to 80.9)) Store.add("weight", JSONObject().put("date", "${today.minusDays(d)}").put("weight", kg))
        Robolectric.buildActivity(MainActivity::class.java).setup()

        fun idle() = repeat(4) { Snapshot.sendApplyNotifications(); shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(200)) }
        fun all() = windows().flatMap(::nodes)
        fun labels(n: SemanticsNode) = n.config.getOrNull(SemanticsProperties.Text).orEmpty().map { it.text } + n.config.getOrNull(SemanticsProperties.ContentDescription).orEmpty()
        fun texts() = all().flatMap(::labels)
        fun button(label: String) = all().lastOrNull { label in labels(it) && it.config.getOrNull(SemanticsActions.OnClick) != null } ?: error("„$label“ fehlt in ${texts()}")
        fun tap(label: String) { button(label).config[SemanticsActions.OnClick].action!!(); idle() }
        fun type(label: String, text: String) { all().last { it.config.getOrNull(SemanticsActions.SetText) != null && label in labels(it) }.config[SemanticsActions.SetText].action!!(AnnotatedString(text)); idle() }
        fun waitFor(text: String) { repeat(50) { if (text in texts()) return; Thread.sleep(50); idle() }; error("„$text“ fehlt in ${texts()}") }
        fun food() = Store.list("food").map { "${it.getString("meal")} ${it.getString("name")} ${it.opt("amount")} ${it.opt("unit")} ${it.get("kcal")} ${it.opt("protein")}" }
        idle()

        tap("Fitness"); tap("Ernährung"); tap("Frühstück: Essen hinzufügen")
        type("Lebensmittel oder Marke", "Hafer"); tap("Suchen"); waitFor("Haferflocken zart (Gute Mühle)")
        // SHOT suche
        tap("Haferflocken zart (Gute Mühle)") // schlägt die Portion von der Packung vor
        // SHOT eintragen
        type("Menge in g", "80"); tap("Speichern")
        assertEquals(listOf("breakfast Haferflocken zart (Gute Mühle) 80 g 297.6 10.8"), food())
        assertTrue("298 kcal" in texts())

        // Zuletzt Gegessenes geht ohne Netz, dieselbe Menge ist schon eingetragen
        FoodFacts.host = "http://127.0.0.1:1"
        tap("Snacks: Essen hinzufügen"); tap("Haferflocken zart (Gute Mühle)"); tap("50 g"); tap("Mittagessen"); tap("Speichern")
        assertEquals("lunch Haferflocken zart (Gute Mühle) 50 g 186 6.75", food()[1])

        // Von Hand; eine andere Menge rechnet um, Selbstgetipptes bleibt stehen
        tap("Abendessen: Essen hinzufügen"); type("Lebensmittel oder Marke", "Pizza"); tap("„Pizza“ von Hand eintragen")
        assertTrue(SemanticsProperties.Disabled in button("Speichern").config) // ohne kcal
        type("Menge in g", "300"); type("kcal", "800"); type("Eiweiß g", "30,5"); tap("Speichern")
        assertEquals("dinner Pizza 300 null 800 30.5", food()[2])
        tap("Pizza"); type("kcal", "750"); type("Menge in g", "150"); tap("Speichern")
        assertEquals("dinner Pizza 150 null 750 15.25", food()[2])

        // Die KI berichtigt den Eintrag, während er offen ist: Nur die Mahlzeit hat der Nutzer geändert
        val oats = Store.list("food")[1].getInt("id")
        tap("Haferflocken zart (Gute Mühle)")
        Store.update("food", oats, JSONObject().put("kcal", 190)); idle()
        tap("Snacks"); tap("Speichern")
        assertEquals("snack Haferflocken zart (Gute Mühle) 50 g 190 6.75", food()[1])
        Store.update("food", oats, JSONObject().put("kcal", 186).put("meal", "lunch")); idle()

        // Eine langsame Suche darf nichts mehr tauschen, wenn der Nutzer schon von Hand einträgt
        val release = java.util.concurrent.CountDownLatch(1)
        val answered = java.util.concurrent.CountDownLatch(1)
        FoodFacts.host = foodServer { release.await(); answered.countDown(); 200 to """{"product":{"code":"4000000000001","product_name":"Spät","quantity":"1 l","nutriments":{"energy-kcal_100g":1}}}""" }
        tap("Snacks: Essen hinzufügen"); type("Lebensmittel oder Marke", "4000000000001"); tap("Suchen"); tap("Von Hand eintragen")
        type("Name", "Keks"); type("kcal", "1")
        release.countDown(); answered.await(); repeat(5) { Thread.sleep(100); idle() }
        assertTrue("${texts()}", "Menge in g" in texts() && "Keks" in all().mapNotNull { it.config.getOrNull(SemanticsProperties.EditableText)?.text })
        tap("Abbrechen"); tap("Zurück")

        tap("Antippen, um Tagesziele festzulegen")
        type("kcal am Tag", "2.000"); type("Eiweiß g", "120"); type("Kohlenh. g", "200"); type("Fett g", "70"); type("Zielgewicht in kg", "78,5")
        assertTrue(texts().any { "1.910 kcal" in it })
        tap("Speichern")
        assertTrue("${texts()}", texts().containsAll(listOf("1.234", " von 2.000 kcal", "noch 766 kcal", "33 / 120 g")))
        // SHOT tag
        tap("Heute"); idle() // der Tab, nicht der Tag: Er steht weiter unten
        assertTrue("1.234 von 2.000 kcal, noch 766 kcal" in texts())
        tap("1.234 von 2.000 kcal, noch 766 kcal")

        tap("Gewicht"); tap("Gewicht eintragen"); type("kg", "80,2"); tap("Speichern")
        assertEquals(80.2, weights(Store.list("weight")).last().second, 0.0)
        assertTrue("${texts()}", texts().containsAll(listOf("80,2", "−1,9 kg in 28 Tagen", "Ziel 78,5 kg, noch 1,7 kg")))
        // SHOT gewicht
        tap("Gewicht eintragen"); type("kg", "80,4") // zweimal am Tag gewogen: ersetzt
        assertTrue("Ersetzt die 80,2 kg von diesem Tag." in texts())
        tap("Speichern")
        assertEquals(7, Store.list("weight").size)
    }
}
