package app.planer

import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.URLEncoder
import java.text.Normalizer
import java.time.LocalDate
import java.time.LocalTime

/** Mahlzeit eines Eintrags im Ernährungstagebuch, im Feld "meal" als [key]. */
enum class Meal(private val de: String, private val en: String) {
    BREAKFAST("Frühstück", "Breakfast"), LUNCH("Mittagessen", "Lunch"), DINNER("Abendessen", "Dinner"), SNACK("Snacks", "Snacks");

    val key = name.lowercase()
    val title get() = tr(de, en)

    companion object {
        fun of(e: JSONObject) = entries.find { it.key == e.optString("meal") }
        /** Was man um diese Zeit wohl gerade isst. */
        fun at(t: LocalTime) = when (t.hour) { in 4..10 -> BREAKFAST; in 11..14 -> LUNCH; in 17..21 -> DINNER; else -> SNACK }
    }
}

/** Energie und Makros in dieser Reihenfolge: kcal, dann Gramm. So heißen auch die Felder in "food" und "goals". */
val NUTRIENTS = listOf("kcal", "protein", "carbs", "fat")
fun nutrientTitle(key: String) = when (key) { "kcal" -> "kcal"; "protein" -> tr("Eiweiß", "Protein"); "carbs" -> tr("Kohlenhydrate", "Carbs"); else -> tr("Fett", "Fat") }

/** Summe je Nährstoff. Was ein Eintrag nicht nennt, zählt als 0. */
fun totals(food: List<JSONObject>): Map<String, Double> = NUTRIENTS.associateWith { k -> food.sumOf { e -> e.optDouble(k).takeUnless(Double::isNaN) ?: 0.0 } }

fun onDay(entries: List<JSONObject>, day: LocalDate) = entries.filter { it.optString("date") == day.toString() }

/** Die Makros in kcal: 4 je Gramm Eiweiß und Kohlenhydrate, 9 je Gramm Fett. */
fun macroKcal(protein: Double, carbs: Double, fat: Double) = 4 * protein + 4 * carbs + 9 * fat

/** Verschiedene schon eingetragene Lebensmittel, das neueste zuerst, für „Zuletzt gegessen“. */
fun recentFood(food: List<JSONObject>, query: String = ""): List<JSONObject> {
    val words = query.lowercase().split(' ').filter { it.isNotEmpty() }
    return food.sortedByDescending { it.getInt("id") }.distinctBy { it.getString("name").trim().lowercase() }.filter { e -> e.getString("name").lowercase().let { t -> words.all { it in t } } }
}

/** Gewichtseinträge nach Tag: Datum und kg. */
fun weights(entries: List<JSONObject>): List<Pair<LocalDate, Double>> = entries.map { LocalDate.parse(it.getString("date")) to it.getDouble("weight") }.sortedBy { it.first }

/** Ein Lebensmittel aus Open Food Facts. [per100]: Nährwerte je 100 g oder ml ([unit]), nur die bekannten. [portion]: eine Portion laut Packung. */
data class Product(val name: String, val brand: String, val unit: String, val per100: Map<String, Double>, val portion: Double?, val code: String) {
    val title get() = if (brand.isEmpty() || name.replace('-', ' ').contains(brand.replace('-', ' '), ignoreCase = true)) name else "$name ($brand)"

    /** Eintrag fürs Tagebuch über [amount] g oder ml. */
    fun entry(amount: Double): JSONObject = JSONObject().put("name", title).put("amount", amount).put("unit", unit).apply { per100.forEach { (k, v) -> put(k, round(v * amount / 100)) } }
}

/** Auf zwei Stellen: So bleibt beim Umrechnen kleiner Mengen genug übrig, ohne lange Zahlenreihen in der Datenbank. */
fun round(v: Double) = Math.round(v * 100) / 100.0

/**
 * Lebensmittel-Datenbank von Freiwilligen (Lizenz ODbL, Nennung nötig). An sie gehen nur Suchtext oder Strichcode.
 * Die ältere Suche auf openfoodfacts.org selbst geht nur noch mit Konto, deshalb die eigene Such-Adresse.
 */
object FoodFacts {
    /** Nur für Tests: anderer Server. */
    var host = ""
    private const val FIELDS = "code,product_name,product_name_de,product_name_en,brands,quantity,product_quantity_unit,serving_quantity,nutriments"
    private val AGENT = mapOf("User-Agent" to "$APP (https://github.com/mogeldev/tellday)") // so will es Open Food Facts
    val BARCODE = Regex("""\d{8}|\d{12,14}""")
    private val WORD = Regex("""[\p{L}\p{N}.,%&'’-]*[\p{L}\p{N}][\p{L}\p{N}.,%&'’-]*""") // ohne Zeichen, die in der Suchsprache etwas bedeuten

    private fun words(text: String) = WORD.findAll(text).map { it.value.trim('.', ',', '-') }.toList()

    /** Bekannte Marken heißen dort „gut-gunstig“ und „dr-oetker“, andere wie eingetragen, meist groß: „Kölln“. */
    private fun brandNames(words: List<String>): Set<String> {
        val plain = Normalizer.normalize(words.joinToString("-").lowercase().replace("ß", "ss"), Normalizer.Form.NFD).replace(Regex("""\p{M}+"""), "").replace(Regex("""[^\p{L}\p{N}]+"""), "-").trim('-')
        return setOf(plain, words.joinToString(" ") { it.replaceFirstChar(Char::uppercase) })
    }

    /** Treffer mit bekannter Energie, ohne die ein Eintrag nichts nützt. Ein Strichcode findet genau sein Produkt, auch ohne Nährwerte. Blockiert. */
    fun search(query: String): List<Product> {
        val q = query.trim()
        if (BARCODE.matches(q)) return listOfNotNull(product(q))
        val words = words(q).take(8).ifEmpty { return emptyList() }
        // Marken durchsucht der Dienst nicht mit, und er kennt sie nur im Ganzen: Jedes Wort darf auch Teil einer Marke aus bis zu drei Wörtern sein
        val brands = words.indices.flatMap { i -> (i..minOf(i + 2, words.lastIndex)).map { i..it } }.associateWith { brandNames(words.slice(it)) }
        val terms = words.withIndex().joinToString(" ") { (i, w) -> "(\"$w\"" + brands.filterKeys { i in it }.values.flatten().joinToString("") { " OR brands:\"xx:$it\"" } + ")" }
        val res = get(host.ifEmpty { "https://search.openfoodfacts.org" } + "/search?page_size=100&sort_by=-unique_scans_n&langs=${tr("de", "en")}&fields=$FIELDS&q=" + URLEncoder.encode(terms, "UTF-8"))
        val a = JSONObject(res).optJSONArray("hits") ?: JSONArray()
        val wanted = words.map { it.lowercase() }.toSet()
        return (0 until a.length()).mapNotNull { a.optJSONObject(it) }.mapNotNull(::parse).filter { "kcal" in it.per100 }.distinctBy { it.title.lowercase() to it.per100 }
            // Der Dienst sortiert nach Beliebtheit. „Banane“ soll trotzdem vor dem Joghurt mit Banane stehen
            .sortedBy { p -> words(p.name.lowercase().replace('-', ' ')).count { it !in wanted }.coerceAtMost(3) }
    }

    /** null: unbekannter Strichcode. */
    private fun product(code: String): Product? {
        val res = try { get(host.ifEmpty { "https://" + tr("de", "world") + ".openfoodfacts.org" } + "/api/v2/product/$code.json?fields=$FIELDS") } catch (e: IOException) { if (e.message.orEmpty().startsWith("HTTP 404")) return null else throw e }
        return JSONObject(res).optJSONObject("product")?.let(::parse)
    }

    private fun get(url: String): String {
        val busy = IOException(tr("Open Food Facts ist gerade überlastet, versuch es gleich noch einmal", "Open Food Facts is busy right now, try again in a moment"))
        val res = try { http(url, headers = AGENT) } catch (e: IOException) { throw if (Regex("HTTP (429|5..)").matchesAt(e.message.orEmpty(), 0)) busy else e } // die Fehlerseite dazu hilft niemandem
        return if (res.trimStart().startsWith("{")) res else throw busy
    }

    /** null: Eintrag ohne Namen. Namen kürzen: Jeder kann dort beliebig Langes eintragen, und es landet im Tagebuch und bei der KI. */
    fun parse(p: JSONObject): Product? {
        fun text(vararg keys: String) = keys.firstNotNullOfOrNull { k -> if (p.isNull(k)) null else p.optString(k).replace(Regex("""\s+"""), " ").trim().ifEmpty { null } }
        val name = text(tr("product_name_de", "product_name_en"), "product_name", tr("product_name_en", "product_name_de"))?.take(100) ?: return null
        val n = p.optJSONObject("nutriments") ?: JSONObject()
        // Zahlen kommen auch als Text; Unmögliches haben Nutzer vertippt
        fun number(key: String, max: Double) = n.optDouble(key).takeIf { it in 0.0..max }
        val kcal = number("energy-kcal_100g", 950.0) ?: (number("energy-kj_100g", 3_950.0) ?: number("energy_100g", 3_950.0))?.let { it / 4.184 }
        val per100 = listOf("kcal" to kcal, "protein" to number("proteins_100g", 100.0), "carbs" to number("carbohydrates_100g", 100.0), "fat" to number("fat_100g", 100.0))
            .mapNotNull { (k, v) -> v?.let { k to round(it) } }.toMap()
        val drink = p.optString("product_quantity_unit") == "ml" || Regex("""\d\s*(ml|cl|dl|l)\b""", RegexOption.IGNORE_CASE).containsMatchIn(p.optString("quantity"))
        return Product(name, brand(p).take(40), if (drink) "ml" else "g", per100, p.optDouble("serving_quantity").takeIf { it in 1.0..2_000.0 }, p.optString("code"))
    }

    /** Beim Strichcode steht „Ferrero, Nutella“, in der Suche ["xx:gut-gunstig"]. */
    private fun brand(p: JSONObject): String {
        val list = p.optJSONArray("brands") ?: return if (p.isNull("brands")) "" else p.optString("brands").substringBefore(',').trim()
        val b = list.optString(0).replace(Regex("^[a-z]{2}:"), "").trim()
        return if (b != b.lowercase()) b else b.split('-').joinToString(" ") { it.replaceFirstChar(Char::uppercase) }
    }

    /** Für die KI: die besten Treffer, je Zeile einer. Einzeilig je Produkt, damit ein Name keine Quelle vortäuscht. */
    fun forAgent(query: String): String {
        val hits = search(query).take(10)
        if (hits.isEmpty()) return tr("Keine Treffer bei Open Food Facts. Schätze die Nährwerte und sag das dazu.", "No results on Open Food Facts. Estimate the nutrition values and say so.")
        return tr("Open Food Facts, Nährwerte je 100 g oder ml:", "Open Food Facts, nutrition per 100 g or ml:") + hits.joinToString("") { p ->
            "\n" + JSONObject().put("name", p.title).put("unit", p.unit).put("portion", p.portion).apply { p.per100.forEach { (k, v) -> put(k, v) } }
        }
    }
}
