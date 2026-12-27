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

/** Übungskatalog, eigene Übungen und was die KI damit darf. */
@RunWith(RobolectricTestRunner::class)
class ExerciseTest {
    private val app = RuntimeEnvironment.getApplication()

    @Before fun empty() { Store.onChange = {}; Store.load(File.createTempFile("leer", ".db").apply { delete() }) }
    @After fun german() = Language.choose(app, Language.DE)

    private fun add(kind: String, json: String) = Store.add(kind, JSONObject(json))
    private fun rejected(kind: String, json: String) { assertThrows(json, IllegalArgumentException::class.java) { add(kind, json) } }
    private fun plan() = Store.list("fitness").single()
    private val chat by lazy { Chat(File.createTempFile("chat", ".json").apply { delete() }) }
    private fun tool(name: String, args: String = "{}") = Agent.runTool(app, name, args, chat)

    @Test
    fun everyExerciseKnowsWhatItNeeds() {
        assertEquals(20, Store.exercises().size)
        assertEquals(listOf("sets", "seconds"), Store.exercise("Plank")!!.needs)
        assertEquals(listOf("minutes", "km"), Store.exercise(" laufen ")!!.needs)
        Language.choose(app, Language.EN)
        assertEquals("Laufen", Store.exercise("Laufen")!!.name) // Einträge von vor dem Sprachwechsel
        assertEquals("Running", Store.exercise("running")!!.name)
        assertNull(Store.exercise("Hip Thrust"))
    }

    @Test
    fun ownExercisesAreChecked() {
        val own = add("exercises", """{"name":"Farmer's Walk","needs":["km","weight"]}""").getInt("id")
        assertEquals(listOf("weight", "km"), Store.exercise("farmer's walk")!!.needs) // immer in der Reihenfolge der Felder
        assertEquals(own, Store.exercises().first().id)
        add("exercises", """{"name":"Sauna","needs":[]}""") // nur ein Name
        for (bad in listOf("""{"name":"X"}""", """{"needs":[]}""", """{"name":"X","needs":"sets"}""", """{"name":"X","needs":["Sätze"]}""", """{"name":"sauna","needs":[]}""", """{"name":"Squats","needs":[]}""")) rejected("exercises", bad)
        assertThrows(IllegalArgumentException::class.java) { Store.update("exercises", own, JSONObject().put("name", "Plank")) }
        Store.update("exercises", own, JSONObject().put("name", "Farmer's walk").put("needs", JSONArray(listOf("sets")))) // nur anders geschrieben
        for (v in listOf(""""reps":-1""", """"km":-2.5""", """"seconds":"lang"""")) rejected("fitness", """{"exercise":"Plank","day":"Mo",$v}""")
        assertEquals(-20, add("fitness", """{"exercise":"Klimmzüge","day":"Mo","weight":-20}""").getInt("weight")) // mit Unterstützung
    }

    @Test
    fun plansFollowARenamedExerciseAndSurviveItsDeletion() {
        val own = add("exercises", """{"name":"Hip Thrust","needs":["sets","reps"]}""").getInt("id")
        add("fitness", """{"exercise":"hip thrust","day":"Mo","sets":3}""")
        val changes = mutableListOf<Change>()
        Store.record(changes) { Store.update("exercises", own, JSONObject().put("name", "Beckenheben")) }
        assertEquals("Beckenheben", plan().getString("exercise"))
        assertTrue(Store.undo(changes))
        assertEquals("hip thrust", plan().getString("exercise"))
        assertEquals("Hip Thrust", Store.exercises().first().name)
        Store.remove("exercises", own)
        assertEquals(3, plan().getInt("sets"))
        val backup = Store.export()
        assertEquals(0, Store.replaceAll(backup))
    }

    @Test
    fun anotherExerciseDropsValuesItDoesNotNeed() {
        val id = add("fitness", """{"exercise":"Kniebeuge","day":"Mo","sets":3,"reps":10,"weight":60}""").getInt("id")
        Store.update("fitness", id, JSONObject().put("day", "Di"))
        assertEquals(60, plan().getInt("weight"))
        Store.update("fitness", id, JSONObject().put("exercise", "Laufen").put("minutes", 30))
        assertTrue(Store.AMOUNTS.filter(plan()::has) == listOf("minutes"))
    }

    @Test
    fun theAssistantUsesOnlyExercisesThatExistAndTheirValues() {
        assertTrue(tool("list_exercises"), tool("list_exercises").contains("""{"name":"Plank","needs":["sets","seconds"]}"""))
        fun fitness(fields: String) = tool("add_item", """{"kind":"fitness","item":{"day":"Mo",$fields}}""")
        assertTrue(fitness(""""exercise":"Hip Thrust","sets":3""").contains("gibt es nicht"))
        assertTrue(fitness(""""exercise":"Plank","sets":3,"reps":10""").contains("[reps] passt nicht zu 'Plank'"))
        assertEquals(0, Store.list("fitness").size)
        assertFalse(failed(fitness(""""exercise":"plank","sets":3,"seconds":60,"reps":0,"weight":0"""))) // Nullen als Füllwerte
        assertEquals("Plank", plan().getString("exercise"))
        assertFalse(plan().has("reps"))

        val own = JSONObject(tool("add_item", """{"kind":"exercises","item":{"name":"Hip Thrust","needs":["sets","reps","weight"]}}""")).getInt("id")
        assertTrue(tool("list_exercises").contains(""""id":$own"""))
        assertFalse(failed(fitness(""""exercise":"Hip Thrust","sets":3,"weight":80""")))
        assertFalse(failed(tool("update_item", """{"kind":"exercises","id":$own,"fields":{"needs":["sets"]}}""")))
        assertEquals("Gelöscht", tool("delete_item", """{"kind":"exercises","id":$own}"""))
        assertTrue(chat.undoChanges())
        assertEquals(0, Store.list("fitness").size + Store.list("exercises").size)
    }

    @Test
    fun theAssistantCanStillChangeOldEntriesWithAFreeName() {
        val id = add("fitness", """{"exercise":"Hüftheben","day":"Mo","sets":3}""").getInt("id")
        fun update(fields: String) = tool("update_item", """{"kind":"fitness","id":$id,"fields":{$fields}}""")
        assertFalse(failed(update(""""weight":80""")))
        assertFalse(failed(update(""""exercise":"Hüftheben","reps":8""")))
        assertTrue(failed(update(""""exercise":"Hüftdings"""")))
        assertFalse(failed(update(""""exercise":"Laufen","km":5""")))
        assertTrue(failed(update(""""sets":3""")))
        assertEquals("Nicht gefunden", tool("update_item", """{"kind":"fitness","id":999,"fields":{"sets":3}}"""))
    }

    @Test
    fun amountsReadNaturally() {
        for ((json, text) in listOf(
            """{"sets":3,"reps":10,"weight":62.5}""" to "3 × 10 @ 62,5 kg", """{"sets":3}""" to "3 Sätze", """{"reps":8}""" to "8 Wdh.", """{"weight":20}""" to "@ 20 kg", "{}" to "",
            """{"sets":3,"seconds":60}""" to "3 × 60 s", """{"minutes":30,"km":5.5}""" to "30 min, 5,5 km", """{"sets":4,"reps":"8-12"}""" to "4 × 8-12",
        )) assertEquals(json, text, amounts(JSONObject(json)))
    }
}
