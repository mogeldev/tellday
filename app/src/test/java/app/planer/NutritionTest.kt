package app.planer

import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import java.io.File
import java.io.IOException
import java.net.ServerSocket
import java.time.LocalDate
import java.time.LocalTime
import kotlin.concurrent.thread

/** Antwortet auf jede Anfrage mit (Status, Text) aus [answer], dem die erste Zeile und die Kopfzeilen übergeben werden. */
internal fun foodServer(answer: (String) -> Pair<Int, String>): String {
    val server = ServerSocket(0)
    thread(isDaemon = true) {
        while (true) server.accept().use { s ->
            val head = StringBuilder()
            while (!head.endsWith("\r\n\r\n")) head.append(s.getInputStream().read().toChar())
            val (status, body) = answer(head.toString())
            s.getOutputStream().write("HTTP/1.1 $status X\r\nContent-Length: ${body.toByteArray().size}\r\nConnection: close\r\n\r\n".toByteArray() + body.toByteArray())
        }
    }
    return "http://127.0.0.1:${server.localPort}"
}

/** Zahlen als Text, nur Kilojoule, fehlende Werte: So unordentlich sind die Einträge der Freiwilligen wirklich. */
internal const val PRODUCTS = """{"count":6,"hits":[
 {"code":"4000000000006","product_name":"Hafer Riegel mit Milch","brands":null,"nutriments":{"energy-kcal_100g":410}},
 {"code":"4000000000001","product_name":"Rolled oats","product_name_de":"Haferflocken zart","brands":["xx:gute-mühle","xx:Andere"],"quantity":"500 g","serving_quantity":"40","nutriments":{"energy-kcal_100g":372,"proteins_100g":"13.5","carbohydrates_100g":58.7,"fat_100g":7}},
 {"code":"4000000000002","product_name":"Haferdrink","brands":["xx:HAFERDRINK AG"],"quantity":"1 l","nutriments":{"energy-kj_100g":192,"carbohydrates_100g":6.7,"fat_100g":1.5}},
 {"code":"4000000000003","product_name":"Ohne Energie","nutriments":{"fat_100g":1}},
 {"code":"4000000000004","product_name":"","nutriments":{"energy-kcal_100g":100}},
 {"code":"4000000000005","product_name":"Vertippt","nutriments":{"energy-kcal_100g":37200,"proteins_100g":130}}]}"""

@RunWith(RobolectricTestRunner::class)
class NutritionTest {
    private val app = RuntimeEnvironment.getApplication()

    @Before fun empty() { Store.onChange = {}; Store.load(File.createTempFile("leer", ".db").apply { delete() }) }
    @After fun reset() { FoodFacts.host = "" }

    private fun add(kind: String, json: String) = Store.add(kind, JSONObject(json))
    private fun rejected(kind: String, json: String) { assertThrows(json, IllegalArgumentException::class.java) { add(kind, json) } }

    @Test
    fun impossibleValuesAreRejected() {
        val ok = """"name":"Apfel","date":"2026-12-24","kcal":80"""
        assertEquals("snack", add("food", "{$ok}").getString("meal"))
        for (more in listOf(""""kcal":-1""", """"protein":"viel"""", """"meal":"brunch"""", """"unit":"Stück"""", """"date":"heute"""", """"fat":1e9""")) rejected("food", JSONObject("{$ok}").apply { JSONObject("{$more}").let { m -> m.keys().forEach { put(it, m.get(it)) } } }.toString())
        rejected("food", """{"name":"Apfel","date":"2026-12-24"}""") // ohne kcal zählt er nicht
        for (kg in listOf("0", "-5", "5000", "\"achtzig\"")) rejected("weight", """{"date":"2026-12-24","weight":$kg}""")
        rejected("goals", """{"note":"abnehmen"}""")
        assertEquals(1, Store.export().length())
    }

    @Test
    fun thereIsOneWeightPerDayAndOneSetOfGoals() {
        val first = add("weight", """{"date":"2026-12-24","weight":80}""").getInt("id")
        assertEquals(first, add("weight", """{"date":"2026-12-24","weight":79.5}""").getInt("id"))
        val second = add("weight", """{"date":"2026-12-25","weight":79}""").getInt("id")
        assertThrows(IllegalArgumentException::class.java) { Store.update("weight", second, JSONObject().put("date", "2026-12-24")) }
        Store.update("weight", second, JSONObject().put("weight", 78.8).put("date", "2026-12-25"))
        assertEquals(listOf(79.5, 78.8), weights(Store.list("weight")).map { it.second })

        val changes = mutableListOf<Change>()
        add("goals", """{"kcal":2000,"protein":120}""")
        Store.record(changes) { add("goals", """{"kcal":2200}""") }
        val goals = Store.list("goals").single()
        assertEquals(2200, goals.getInt("kcal"))
        assertEquals(120, goals.getInt("protein")) // die KI nennt nur, was sich ändert
        assertTrue(Store.undo(changes))
        assertEquals(2000, Store.list("goals").single().getInt("kcal"))

        // Alles übersteht ein Backup
        val all = Store.export()
        assertEquals(0, Store.replaceAll(JSONArray(all.toString())))
        assertEquals(all.toString(), Store.export().toString())
    }

    @Test
    fun aDayIsAddedUp() {
        val food = listOf(JSONObject("""{"id":1,"name":"Ei","date":"2026-12-24","kcal":90,"protein":7.5,"fat":6}"""), JSONObject("""{"id":2,"name":"Brot","date":"2026-12-24","kcal":210.5,"carbs":40}"""), JSONObject("""{"id":3,"name":"ei ","date":"2026-12-25","kcal":95}"""))
        assertEquals(mapOf("kcal" to 300.5, "protein" to 7.5, "carbs" to 40.0, "fat" to 6.0), totals(onDay(food, LocalDate.parse("2026-12-24"))))
        assertEquals(listOf(3, 2), recentFood(food).map { it.getInt("id") }) // dasselbe nur einmal, das neueste zuerst
        assertEquals(listOf(2), recentFood(food, "bro").map { it.getInt("id") })
        assertEquals(listOf(Meal.BREAKFAST, Meal.LUNCH, Meal.SNACK, Meal.DINNER, Meal.SNACK), listOf(8, 12, 15, 19, 23).map { Meal.at(LocalTime.of(it, 0)) })
        assertEquals("noch 1.200 kcal", left(1200.0, "kcal"))
        assertEquals("50 kcal darüber", left(-50.0, "kcal"))
    }

    @Test
    fun theWeightChangeNamesItsPeriod() {
        fun p(vararg v: Pair<String, Double>) = v.map { LocalDate.parse(it.first) to it.second }
        assertNull(change(p("2026-12-24" to 80.0)))
        assertEquals("−1,5 kg in 23 Tagen", change(p("2026-10-01" to 90.0, "2026-12-01" to 81.5, "2026-12-10" to 81.0, "2026-12-24" to 80.0)))
        assertEquals("+0,4 kg seit dem Vortag", change(p("2026-12-23" to 80.0, "2026-12-24" to 80.4)))
        for ((min, max) in listOf(79.0 to 81.0, 80.0 to 80.0, 60.0 to 120.0, 79.95 to 80.05, 1.0 to 1000.0)) ticks(min, max).let { t ->
            assertTrue("$t", t.first() <= min + 1e-6 && t.last() >= max - 1e-6 && t.size in 2..7)
            assertEquals(t.toString(), t.size, t.map { num(it, 1) }.distinct().size) // jede Zahl an der Achse nur einmal
        }
    }

    @Test
    fun productsAreReadFromOpenFoodFacts() {
        val asked = mutableListOf<String>()
        FoodFacts.host = foodServer { asked += it; 200 to PRODUCTS }
        val hits = FoodFacts.search(" Haferflocken, \"zart\" (3,5%) ")
        assertTrue(asked[0], "q=(\"Haferflocken\" OR brands:\"xx:haferflocken\" OR brands:\"xx:Haferflocken\" OR brands:\"xx:haferflocken-zart\"" in java.net.URLDecoder.decode(asked[0].lines()[0], "UTF-8") && asked[0].contains("User-Agent: Tellday/"))
        assertEquals(listOf("Haferflocken zart (Gute Mühle)", "Haferdrink (HAFERDRINK AG)", "Hafer Riegel mit Milch"), hits.map { it.title })
        assertEquals(mapOf("kcal" to 372.0, "protein" to 13.5, "carbs" to 58.7, "fat" to 7.0), hits[0].per100)
        assertEquals(40.0, hits[0].portion!!, 0.0)
        assertEquals("ml", hits[1].unit)
        assertEquals(45.89, hits[1].per100.getValue("kcal"), 0.0) // aus Kilojoule
        val bowl = hits[0].entry(40.0)
        assertEquals(148.8, bowl.getDouble("kcal"), 0.0)
        assertEquals(5.4, bowl.getDouble("protein"), 0.0)

        // Strichcode: genau dieses Produkt, unbekannt heißt leer, alles andere ist ein Fehler
        FoodFacts.host = foodServer { if ("/product/4000000000003.json" in it) 200 to """{"status":1,"product":{"code":"4000000000003","product_name":"Ohne Energie","nutriments":{"fat_100g":1}}}""" else 404 to """{"status":0}""" }
        assertEquals(mapOf("fat" to 1.0), FoodFacts.search("4000000000003").single().per100)
        assertEquals(emptyList<Product>(), FoodFacts.search("4000000000009"))
        assertEquals(emptyList<Product>(), FoodFacts.search("()"))
        // Marken aus mehreren Wörtern heißen dort „dr-oetker“
        FoodFacts.host = foodServer { asked += java.net.URLDecoder.decode(it.lines()[0], "UTF-8"); 200 to PRODUCTS }
        for ((q, brand) in listOf("Dr. Oetker Pizza" to "dr-oetker", "Gut & Günstig Milch" to "gut-gunstig", "Joghurt Müller" to "muller", "Müller Joghurt" to "Müller")) { FoodFacts.search(q); assertTrue(asked.last(), "brands:\"xx:$brand\"" in asked.last()) }
        assertEquals(100, FoodFacts.parse(JSONObject().put("product_name", "x".repeat(5000)))!!.name.length)
        val bar = JSONObject("""{"product_name":"Nuss-Nugat","brands":"Ferrero, Nutella","nutriments":{}}""")
        assertEquals("Nuss-Nugat (Ferrero)", FoodFacts.parse(bar)!!.title)
        FoodFacts.host = foodServer { 503 to "<html>zu viel" }
        assertTrue(assertThrows(IOException::class.java) { FoodFacts.search("4000000000009") }.message!!.contains("überlastet"))
        FoodFacts.host = foodServer { 200 to "<html>Bitte warten</html>" }
        assertTrue(assertThrows(IOException::class.java) { FoodFacts.search("Hafer") }.message!!.contains("überlastet"))
    }

    @Test
    fun theAssistantKeepsTheDiary() {
        val chat = Chat(File.createTempFile("chat", ".json").apply { delete() })
        fun run(tool: String, args: String) = Agent.runTool(app, tool, args, chat)
        FoodFacts.host = foodServer { 200 to PRODUCTS }
        val found = run("search_food", """{"query":"Hafer"}""")
        assertFalse(failed(found))
        assertEquals(372.0, JSONObject(found.lines().first { "flocken" in it }).getDouble("kcal"), 0.0)
        assertEquals(emptyList<WebLink>(), webLinks(found))
        FoodFacts.host = foodServer { 200 to """{"hits":[]}""" }
        assertTrue(failed(run("search_food", """{"query":"xyz"}""")))

        run("add_item", """{"kind":"food","items":[{"name":"Haferflocken","date":"2026-12-23","meal":"breakfast","amount":50,"unit":"g","kcal":186,"protein":6.75},{"name":"Apfel","date":"2026-12-24","kcal":80},{"name":"Birne","date":"2026-12-24","kcal":70.1}]}""")
        val week = JSONObject(run("list_items", """{"kind":"food","from":"2026-12-24","to":"2026-12-30"}"""))
        assertEquals(2, week.getJSONArray("entries").length())
        assertEquals(150.1, week.getJSONObject("totals").getJSONObject("2026-12-24").getDouble("kcal"), 0.0)
        assertEquals(3, JSONArray(run("list_items", """{"kind":"food"}""")).length())
        run("add_item", """{"kind":"weight","item":{"date":"2026-12-24","weight":80}}""")
        assertEquals(1, JSONArray(run("list_items", """{"kind":"weight","from":"2026-12-01","to":"2026-12-31"}""")).length())
        assertEquals("Ich schaue die Nährwerte nach.", step("search_food", "{}"))
    }

    @Test
    fun undoNeverMakesASecondWeightOrSecondGoals() {
        for ((kind, a, b) in listOf(Triple("weight", """{"date":"2026-12-24","weight":80}""", """{"date":"2026-12-24","weight":79.5}"""), Triple("goals", """{"kcal":2000}""", """{"kcal":1800}"""))) {
            val old = add(kind, a).getInt("id")
            val changes = mutableListOf<Change>()
            Store.record(changes) { Store.remove(kind, old) }
            val new = add(kind, b).toString()
            assertFalse(Store.undo(changes))
            assertEquals(new, Store.list(kind).single().toString())
        }
        // Auch ein Backup, das so etwas enthält, liefert nur einen
        val twice = JSONArray("""[{"id":1,"kind":"weight","data":{"date":"2026-12-24","weight":80}},{"id":2,"kind":"weight","data":{"date":"2026-12-24","weight":81}},{"id":3,"kind":"goals","data":{"kcal":1}},{"id":4,"kind":"goals","data":{"kcal":2}}]""")
        assertEquals(2, Store.replaceAll(twice))
        assertEquals(2, Store.export().length())
    }

    @Test
    fun yearsOfWeightsAreRestoredQuickly() {
        val first = LocalDate.parse("2018-01-01")
        val rows = JSONArray((0 until 3000).map { JSONObject().put("id", it + 1).put("kind", "weight").put("data", JSONObject().put("date", "${first.plusDays(it.toLong())}").put("weight", 80)) })
        val start = System.nanoTime()
        assertEquals(0, Store.replaceAll(rows))
        val seconds = (System.nanoTime() - start) / 1e9
        assertTrue("$seconds s", seconds < 5) // mit einer Abfrage je Zeile ein Vielfaches
    }

    @Test
    fun yearsOfWeightsComeBackQuicklyWithUndo() {
        val first = LocalDate.parse("2018-01-01")
        fun rows(from: Int, weight: Int) = JSONArray((0 until 6000).map { JSONObject().put("id", from + it).put("kind", "weight").put("data", JSONObject().put("date", "${first.plusDays(it.toLong())}").put("weight", weight)) })
        Store.replaceAll(rows(1, 80))
        val before = Store.export().toString()
        val changes = mutableListOf<Change>()
        Store.record(changes) { Store.replaceAll(rows(10_000, 90)) } // wie „Backup einspielen“: alte weg, neue an denselben Tagen
        val start = System.nanoTime()
        assertTrue(Store.undo(changes))
        val seconds = (System.nanoTime() - start) / 1e9
        assertTrue("$seconds s", seconds < 8) // je Änderung alle Gewichte neu gelesen: ein Vielfaches
        assertEquals(before, Store.export().toString())
    }

    @Test
    fun numbersAreReadTheWayTheAppShowsThem() {
        for ((text, v) in listOf("2.000" to 2000.0, "1.234,5" to 1234.5, "80,2" to 80.2, "80.2" to 80.2, "0.125" to 0.125, " 12 " to 12.0)) assertEquals(text, v, number(text)!!, 0.0)
        for (text in listOf("", "1.2.3", "-5", "999999", "abc")) assertNull(text, number(text))
        assertEquals(-20.5, number("-20,5", min = -100.0)!!, 0.0) // Gewicht einer Übung mit Unterstützung
        Language.choose(app, Language.EN)
        try {
            for ((text, v) in listOf("2,000" to 2000.0, "1,234.5" to 1234.5, "80,2" to 80.2, "80.2" to 80.2)) assertEquals(text, v, number(text)!!, 0.0)
        } finally { Language.choose(app, Language.DE) }
    }

    @Test
    fun theDiaryStaysSmallAndHonestForTheAssistant() {
        val chat = Chat(File.createTempFile("chat", ".json").apply { delete() })
        fun list(args: String) = Agent.runTool(app, "list_items", """{"kind":"food"$args}""", chat)
        Store.replaceAll(JSONArray((0 until 450).map { JSONObject().put("id", it + 1).put("kind", "food").put("data", JSONObject().put("name", if (it % 3 == 0) "Apfel" else "Brot").put("date", "${LocalDate.parse("2026-01-01").plusDays(it / 3L)}").put("kcal", 100)) }))
        val (json, note) = list("").split("\n")
        assertEquals(200, JSONArray(json).length())
        assertEquals(450, JSONArray(json).getJSONObject(199).getInt("id")) // die neuesten
        assertTrue(note, "200 von 450" in note)
        // Gesucht ist der Apfel, die Summe bleibt die des ganzen Tages
        val day = JSONObject(list(""","query":"apfel","from":"2026-01-05","to":"2026-01-05""""))
        assertEquals(1, day.getJSONArray("entries").length())
        assertEquals(300, day.getJSONObject("totals").getJSONObject("2026-01-05").getInt("kcal"))
    }

    @Test
    fun readingTheDiaryLocksTheMemory() {
        val chat = Chat(File.createTempFile("chat", ".json").apply { delete() })
        fun after(tool: String, args: String): Boolean {
            chat.history.clear()
            chat.history.add(JSONObject().put("role", "user").put("content", "x"))
            chat.history.add(JSONObject().put("role", "assistant").put("tool_calls", JSONArray().put(JSONObject().put("id", "c").put("function", JSONObject().put("name", tool).put("arguments", args)))))
            chat.history.add(JSONObject().put("role", "tool").put("tool_call_id", "c").put("content", "[]"))
            return failed(Agent.runTool(app, "add_item", """{"kind":"memory","item":{"text":"x"}}""", chat))
        }
        assertTrue(after("list_items", """{"kind":"food"}"""))
        assertTrue(after("search_food", """{"query":"x"}"""))
        assertFalse(after("list_items", """{"kind":"weight"}"""))
        assertFalse(after("add_item", """{"kind":"food","item":{}}"""))
    }
}
