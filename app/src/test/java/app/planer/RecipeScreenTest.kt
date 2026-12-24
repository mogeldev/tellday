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
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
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

/** Die KI ändert ein Rezept, das der Nutzer gerade offen hat: Falsche Mengen landeten sonst ohne Meldung auf der Einkaufsliste. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], qualifiers = "de-w411dp-h2500dp")
class RecipeScreenTest {
    private fun nodes(v: View): List<SemanticsNode> = (v as? RootForTest)?.semanticsOwner?.getAllSemanticsNodes(true).orEmpty() +
        (v as? ViewGroup)?.let { g -> (0 until g.childCount).flatMap { nodes(g.getChildAt(it)) } }.orEmpty()

    /** Alle Fenster, auch Dialoge. */
    private fun all(): List<SemanticsNode> {
        val global = Class.forName("android.view.WindowManagerGlobal")
        @Suppress("UNCHECKED_CAST")
        return (global.getDeclaredField("mViews").apply { isAccessible = true }.get(global.getMethod("getInstance").invoke(null)) as List<View>).toList().flatMap(::nodes)
    }

    @Test // nur EIN Testfall: Compose behält Zustand je JVM
    fun anOpenRecipeFollowsWhatTheAssistantChanges() {
        val app = RuntimeEnvironment.getApplication()
        Store.load(app.getDatabasePath("planer.db"))
        ShadowChoreographer.setPaused(true)
        ShadowChoreographer.setFrameDelay(Duration.ofMillis(50))
        val id = Store.add("recipes", JSONObject("""{"title":"Pizza","ingredients":[{"name":"Mehl","qty":"200 g"},{"name":"Salz","qty":"1 TL"}]}""")).getInt("id")
        Store.add("lists", JSONObject().put("name", "Supermarkt"))
        val second = Store.add("lists", JSONObject().put("name", "Baumarkt")).getInt("id")
        Agent.prefs(app).edit().putInt("list", second).commit()
        Robolectric.buildActivity(MainActivity::class.java).setup()

        fun idle() = repeat(4) { Snapshot.sendApplyNotifications(); shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(200)) }
        fun labels(n: SemanticsNode) = n.config.getOrNull(SemanticsProperties.Text).orEmpty().map { it.text } + n.config.getOrNull(SemanticsProperties.ContentDescription).orEmpty()
        fun button(label: String) = all().last { label in labels(it) && it.config.getOrNull(SemanticsActions.OnClick) != null }
        fun tap(label: String) { button(label).config[SemanticsActions.OnClick].action!!(); idle() }
        fun type(at: Int, text: String) { all().filter { it.config.getOrNull(SemanticsActions.SetText) != null }[at].config[SemanticsActions.SetText].action!!(AnnotatedString(text)); idle() }
        fun shopping() = Store.list("shopping").map { Triple(it.getInt("list"), it.getString("name"), it.optString("qty")) }
        fun recipe() = Store.list("recipes").single { it.getInt("id") == id }
        idle()

        tap("Chat"); tap("Rezepte"); tap("Pizza"); tap("Mehl") // Mehl ist da
        tap("Chat")
        Store.update("recipes", id, JSONObject().put("servings", 4).put("ingredients", JSONArray("""[{"name":"Hefe","qty":"1 Würfel"},{"name":"Mehl","qty":"400 g"}]""")))
        tap("Rezepte"); tap("Auf die Einkaufsliste")
        assertEquals(listOf(true), all().filter { "Baumarkt" in labels(it) }.mapNotNull { it.config.getOrNull(SemanticsProperties.Selected) }) // die zuletzt gewählte
        tap("Baumarkt")
        assertEquals(listOf(Triple(second, "Hefe", "1 Würfel"), Triple(second, "Mehl", "400 g")), shopping())

        // Im Editor zählt nur, was der Nutzer selbst geändert hat
        Store.update("recipes", id, JSONObject().put("ingredients", JSONObject.NULL)); idle()
        tap("Bearbeiten"); type(0, "Pizza Margherita")
        Store.update("recipes", id, JSONObject().put("ingredients", JSONArray("""[{"name":"Mehl"}]"""))); idle()
        type(3, "200 g") // Menge ohne Namen: ginge verloren
        assertTrue(SemanticsProperties.Disabled in button("Speichern").config)
        type(3, "")
        assertFalse(SemanticsProperties.Disabled in button("Speichern").config)
        tap("Speichern")
        assertEquals("Pizza Margherita", recipe().getString("title"))
        assertEquals(listOf("Mehl" to ""), ingredients(recipe()))
    }
}
