package app.planer

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class RecipeTest {
    private val app = RuntimeEnvironment.getApplication()

    @Before
    fun empty() {
        Store.onChange = {}
        Store.load(File.createTempFile("rezepte", ".db").apply { delete() })
    }

    private fun shopping() = Store.list("shopping").map { it.getString("name") to it.optString("qty") }

    @Test
    fun amountsGrowWithTheServings() {
        for ((qty, twice, third) in listOf(
            Triple("200 g", "400 g", "67 g"), Triple("2", "4", "0,67"), Triple("1/2 TL", "1 TL", "0,17 TL"), Triple("1 1/2 l", "3 l", "0,5 l"), Triple("½ Bund", "1 Bund", "0,17 Bund"),
            Triple("1½ EL", "3 EL", "0,5 EL"), Triple("2-3 Zehen", "4-6 Zehen", "0,67-1 Zehen"), Triple("ca. 300 ml", "ca. 600 ml", "ca. 100 ml"), Triple("0,5 l", "1 l", "0,17 l"), Triple("1.500 g", "3000 g", "500 g"),
            Triple("etwas", "etwas", "etwas"), Triple("", "", ""), Triple("1/0 g", "1/0 g", "1/0 g"),
            Triple("2 bis 3 Zehen", "4 bis 6 Zehen", "0,67 bis 1 Zehen"), Triple("0.125 l", "0,25 l", "0,04 l"), Triple("⅛ l", "0,25 l", "0,04 l"),
            Triple("approx. 300 g", "approx. 600 g", "approx. 100 g"), Triple("ungefähr 300 g", "ungefähr 600 g", "ungefähr 100 g"), Triple("1,500 g", "3000 g", "500 g"), Triple("1.200 kg", "2,4 kg", "0,4 kg"),
        )) {
            assertEquals(qty, scaled(qty, 1.0))
            assertEquals(twice, scaled(qty, 2.0))
            assertEquals(third, scaled(qty, 1.0 / 3))
        }
    }

    @Test
    fun ingredientsJoinWhatIsAlreadyOnTheList() {
        val list = shop(listOf("Mehl" to "200 g", "Salz" to "", "Eier" to "2"), null) // legt die erste Liste an
        assertEquals(1, Store.list("lists").size)
        Store.add("lists", JSONObject().put("name", "Baumarkt"))
        val milk = Store.add("shopping", JSONObject().put("list", list).put("name", "Milch").put("qty", "1 l").put("done", true)).getInt("id")
        val changes = mutableListOf<Change>()
        assertEquals(list, Store.record(changes) { shop(listOf("mehl" to "300 g", "Salz" to "", "Eier" to "1 Packung", "Milch" to "1 l"), list) })
        assertEquals("1,75 l", sum("1,25 l", "1/2 l"))
        assertEquals("2000 g", sum("1,500 g", "500 g"))
        // Mehl wächst, Salz steht schon da, Eier passen nicht zusammen, die Milch von neulich ist schon gekauft
        assertEquals(listOf("Mehl" to "500 g", "Salz" to "", "Eier" to "2", "Milch" to "1 l", "Eier" to "1 Packung", "Milch" to "1 l"), shopping())
        assertTrue(Store.list("shopping").single { it.getInt("id") == milk }.getBoolean("done"))
        // Die zweiten Eier passen zum zweiten Eintrag
        Store.record(changes) { shop(listOf("Eier" to "1 Packung"), list) }
        assertEquals(listOf("2", "2 Packung"), shopping().filter { it.first == "Eier" }.map { it.second })
        assertTrue(Store.undo(changes))
        assertEquals(listOf("Mehl" to "200 g", "Salz" to "", "Eier" to "2", "Milch" to "1 l"), shopping())
    }

    @Test
    fun theAssistantSavesRecipesInEveryShape() {
        val chat = Chat(File.createTempFile("chat", ".json").apply { delete() })
        fun add(ingredients: String) = Agent.runTool(app, "add_item", """{"kind":"recipes","item":{"title":"Curry","servings":4,"ingredients":$ingredients}}""", chat)
        for (sent in listOf("""[{"name":"Linsen","qty":"200 g"},{"name":"Salz","qty":null}]""", """"[{\"name\":\"Linsen\",\"qty\":\"200 g\"},{\"name\":\"Salz\"}]"""")) {
            add(sent)
            assertEquals(sent, listOf("Linsen" to "200 g", "Salz" to ""), ingredients(Store.list("recipes").last()))
        }
        add("""["200 g Linsen","Salz"]""")
        assertEquals(listOf("200 g Linsen" to "", "Salz" to ""), ingredients(Store.list("recipes").last()))
        add(""""- Linsen\n- Salz"""")
        assertEquals(listOf("Linsen" to "", "Salz" to ""), ingredients(Store.list("recipes").last()))
        add("""[{"name":"Eier","qty":2}]""")
        assertEquals(listOf("Eier" to "2"), ingredients(Store.list("recipes").last()))
        // Was die Oberfläche nicht zeigen könnte, kommt nicht hinein
        for (bad in listOf("5", """[{"qty":"2"}]""", "[5]")) assertTrue(bad, failed(add(bad)))
        assertEquals(5, Store.list("recipes").size)
        // Ein Backup bringt sie mit
        val all = Store.export()
        Store.replaceAll(org.json.JSONArray())
        assertEquals(0, Store.replaceAll(all))
        assertEquals(5, Store.list("recipes").size)
    }
}
