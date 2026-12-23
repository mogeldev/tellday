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
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import java.time.Duration

/** Notizen haben keinen Speichern-Knopf: Bricht das Speichern beim Verlassen, ist der Text ohne Meldung weg. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NoteEditorTest {
    private fun nodes(v: View): List<SemanticsNode> = (v as? RootForTest)?.semanticsOwner?.getAllSemanticsNodes(true).orEmpty() +
        (v as? ViewGroup)?.let { g -> (0 until g.childCount).flatMap { nodes(g.getChildAt(it)) } }.orEmpty()

    @Test // nur EIN Testfall: Compose behält Zustand je JVM
    fun notesAreSavedOnTabChangeAndWhenLeavingTheApp() {
        Store.load(RuntimeEnvironment.getApplication().getDatabasePath("planer.db"))
        val activity = Robolectric.buildActivity(MainActivity::class.java).setup()
        fun idle() = repeat(4) { Snapshot.sendApplyNotifications(); shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(200)) }
        fun all() = nodes(activity.get().window.decorView)
        fun tap(label: String) {
            all().last { n -> n.config.getOrNull(SemanticsActions.OnClick) != null && (n.config.getOrNull(SemanticsProperties.Text).orEmpty().map { it.text } + n.config.getOrNull(SemanticsProperties.ContentDescription).orEmpty()).contains(label) }
                .config[SemanticsActions.OnClick].action!!()
            idle()
        }
        fun field(last: Boolean) = all().filter { it.config.getOrNull(SemanticsActions.SetText) != null }.let { if (last) it.last() else it.first() }
        fun type(text: String, last: Boolean = true) { field(last).config[SemanticsActions.SetText].action!!(AnnotatedString(text)); idle() }
        fun saved() = Store.list("notes").map { it.optString("title") to it.getString("text") }
        idle()

        tap("Notizen"); tap("Notiz hinzufügen"); type("Reifen")
        tap("Heute")
        assertEquals(listOf("" to "Reifen"), saved())
        // Die KI ergänzt den Text, während der Nutzer nur den Titel ändert: Beides bleibt
        tap("Notizen"); tap("Reifen")
        val id = Store.list("notes").single().getInt("id")
        Store.update("notes", id, JSONObject().put("text", "Reifen, Öl"))
        type("Auto", last = false); tap("Fertig")
        assertEquals(listOf("Auto" to "Reifen, Öl"), saved())
        // Die KI löscht die Notiz, während sie offen ist
        tap("Reifen, Öl"); type("Reifen wechseln")
        Store.remove("notes", id)
        activity.pause().stop() // App verlassen
        assertEquals(listOf("Auto" to "Reifen wechseln"), saved())
    }
}
