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

/** Der Übungsdialog zeigt nur Felder, die zur Übung passen, und legt eigene Übungen an. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], qualifiers = "de-w411dp-h2500dp")
class ExerciseScreenTest {
    private fun nodes(v: View): List<SemanticsNode> = (v as? RootForTest)?.semanticsOwner?.getAllSemanticsNodes(true).orEmpty() +
        (v as? ViewGroup)?.let { g -> (0 until g.childCount).flatMap { nodes(g.getChildAt(it)) } }.orEmpty()

    /** Alle Fenster, auch Dialoge. */
    private fun all(): List<SemanticsNode> {
        val global = Class.forName("android.view.WindowManagerGlobal")
        @Suppress("UNCHECKED_CAST")
        return (global.getDeclaredField("mViews").apply { isAccessible = true }.get(global.getMethod("getInstance").invoke(null)) as List<View>).toList().flatMap(::nodes)
    }

    @Test // nur EIN Testfall: Compose behält Zustand je JVM
    fun theDialogAsksOnlyForWhatTheExerciseNeeds() {
        val app = RuntimeEnvironment.getApplication()
        Store.load(app.getDatabasePath("planer.db"))
        ShadowChoreographer.setPaused(true)
        ShadowChoreographer.setFrameDelay(Duration.ofMillis(50))
        Store.add("fitness", JSONObject("""{"exercise":"Hüftheben","day":"Di","sets":3,"reps":8,"weight":50}""")) // freier Name aus einer älteren Version
        Robolectric.buildActivity(MainActivity::class.java).setup()

        fun idle() = repeat(4) { Snapshot.sendApplyNotifications(); shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(200)) }
        fun labels(n: SemanticsNode) = n.config.getOrNull(SemanticsProperties.Text).orEmpty().map { it.text } + n.config.getOrNull(SemanticsProperties.ContentDescription).orEmpty()
        fun tap(label: String) { all().last { label in labels(it) && it.config.getOrNull(SemanticsActions.OnClick) != null }.config[SemanticsActions.OnClick].action!!(); idle() }
        fun inputs() = all().filter { it.config.getOrNull(SemanticsActions.SetText) != null }
        fun type(label: String, text: String) { inputs().last { label in labels(it) }.config[SemanticsActions.SetText].action!!(AnnotatedString(text)); idle() }
        fun asked() = inputs().map { labels(it).first() }
        fun entry(day: String) = Store.list("fitness").single { it.getString("day") == day }
        idle()

        tap("Fitness"); tap("Übung am Montag hinzufügen")
        assertEquals(listOf("Sätze", "Wdh.", "kg"), asked())
        type("kg", "60")
        tap("Übung wählen"); tap("Laufen")
        assertEquals(listOf("Minuten", "km"), asked())
        type("Minuten", "30"); type("km", "5,5"); tap("Speichern")
        assertEquals("30 5.5", "${entry("Mo").getInt("minutes")} ${entry("Mo").getDouble("km")}")
        assertEquals(listOf("minutes", "km"), Store.AMOUNTS.filter(entry("Mo")::has)) // nichts Unsichtbares gespeichert

        // Neue Übung mit eigenen Feldern, gleich im Plan
        tap("Übung am Mittwoch hinzufügen"); tap("Übung wählen"); tap("Neue Übung")
        type("Name", "Wandsitzen"); tap("Wdh."); tap("kg"); tap("Sekunden"); tap("Speichern")
        assertEquals(listOf("sets", "seconds"), Store.exercise("Wandsitzen")!!.needs)
        assertEquals(listOf("Sätze", "Sekunden"), asked())
        type("Sekunden", "45"); tap("Speichern")
        assertEquals("Wandsitzen 3 × 45 s", entry("Mi").getString("exercise") + " " + amounts(entry("Mi")))

        // Aus einem freien Namen wird eine eigene Übung, ihr Gewicht bleibt sichtbar
        tap("Hüftheben"); tap("Übung anpassen"); tap("kg"); tap("Speichern")
        assertEquals(listOf("Sätze", "Wdh.", "kg"), asked())
        tap("Speichern")
        assertEquals(50, entry("Di").getInt("weight"))
        tap("Hüftheben"); tap("Übung anpassen"); tap("Übung löschen"); tap("Abbrechen")
        assertEquals(listOf("Wandsitzen"), Store.list("exercises").map { it.getString("name") })
        assertTrue(entry("Di").getString("exercise") == "Hüftheben")
    }
}
