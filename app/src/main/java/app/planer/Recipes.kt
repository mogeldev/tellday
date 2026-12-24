package app.planer

import org.json.JSONArray
import org.json.JSONObject
import java.math.RoundingMode
import java.text.NumberFormat

/** Zutaten eines Rezepts als (Name, Menge); die Menge kann leer sein. */
fun ingredients(recipe: JSONObject): List<Pair<String, String>> =
    recipe.optJSONArray("ingredients")?.let { a -> (0 until a.length()).map(a::getJSONObject) }.orEmpty().map { it.getString("name") to it.optString("qty") }

fun ingredientsJson(list: List<Pair<String, String>>) =
    JSONArray(list.map { (name, qty) -> JSONObject().put("name", name.trim()).putOpt("qty", qty.trim().ifEmpty { null }) }.filter { it.getString("name").isNotEmpty() })

/** Die KI schickt Zutaten auch einmal als reine Namen oder die Liste als Text: in die Form [{name, qty}] bringen, die die App kennt. */
fun normalizeRecipe(item: JSONObject) {
    val sent = item.opt("ingredients") ?: return
    val list = when (sent) {
        is JSONArray -> sent
        is String -> runCatching { JSONArray(sent) }.getOrElse { JSONArray(sent.lines().map { it.trim().removePrefix("- ") }.filter { it.isNotEmpty() }) }
        else -> return // validate meldet es
    }
    item.put("ingredients", JSONArray((0 until list.length()).map { i ->
        when (val e = list.get(i)) {
            is JSONObject -> e.apply { if (has("qty")) if (isNull("qty")) remove("qty") else put("qty", get("qty").toString()) }
            is String -> JSONObject().put("name", e)
            else -> e
        }
    }))
}

private const val FRACTIONS = "½¼¾⅓⅔"
private val PARTS = listOf(1.0 / 2, 1.0 / 4, 3.0 / 4, 1.0 / 3, 2.0 / 3)
private val NUMBER = Regex("""(\d+)\s+(\d+)/(\d+)|(\d+)/(\d+)|(\d*)\s?([$FRACTIONS])|\d+(?:[.,]\d+)*""")
/** Zahl oder Bereich am Anfang einer Menge, dahinter die Einheit: „2-3 Zehen“, „1 1/2 TL“, „ca. 200 g“. */
private val AMOUNT = Regex("""^(\D{0,5}?)($NUMBER)(?:(\s*[-–]\s*)($NUMBER))?(.*)$""", RegexOption.DOT_MATCHES_ALL)

/** null: nicht zu lesen, z. B. „1/0“. */
private fun value(text: String): Double? {
    val g = NUMBER.matchEntire(text)?.groupValues ?: return null
    val v = when {
        g[1].isNotEmpty() -> g[1].toDouble() + g[2].toDouble() / g[3].toDouble()
        g[4].isNotEmpty() -> g[4].toDouble() / g[5].toDouble()
        g[7].isNotEmpty() -> (g[6].toDoubleOrNull() ?: 0.0) + PARTS[FRACTIONS.indexOf(g[7])]
        // „1.500 g“ sind auf Deutsch anderthalb Kilo, auf Englisch „1,500 g“
        Regex(tr("""\d{1,3}(\.\d{3})+""", """\d{1,3}(,\d{3})+""")).matches(text) -> text.filter(Char::isDigit).toDouble()
        else -> text.replace(',', '.').toDoubleOrNull() ?: return null
    }
    return v.takeIf { it.isFinite() }
}

private fun show(v: Double, digits: Int): String = NumberFormat.getInstance(Language.current.locale).apply {
    isGroupingUsed = false
    maximumFractionDigits = digits
    roundingMode = RoundingMode.HALF_UP
}.format(v)

/** So genau, wie man in der Küche misst: 333,33 g -> 333 g, 1,875 EL -> 1,9 EL, 0,3333 l -> 0,33 l. */
private fun kitchen(v: Double) = show(v, if (v >= 10) 0 else if (v >= 1) 1 else 2)

/** Menge für mehr oder weniger Portionen. Ohne Zahl darin („etwas“) bleibt sie, wie sie ist. */
fun scaled(qty: String, factor: Double): String {
    if (factor == 1.0) return qty
    val a = amount(qty) ?: return qty
    return a.before + kitchen(a.from * factor) + (a.to?.let { a.dash + kitchen(it * factor) } ?: "") + a.unit
}

private class Amount(val before: String, val from: Double, val dash: String, val to: Double?, val unit: String)

private fun amount(qty: String): Amount? {
    // Gruppen von NUMBER zählen mit: 1 davor, 2 Zahl, 10 Strich, 11 zweite Zahl, letzte Einheit
    val g = AMOUNT.find(qty.trim())?.groupValues ?: return null
    val from = value(g[2]) ?: return null
    return Amount(g[1], from, g[10], if (g[11].isEmpty()) null else value(g[11]) ?: return null, g.last())
}

/** 200 g + 100 g = 300 g; null, wenn sich die Mengen nicht zusammenzählen lassen. */
fun sum(a: String, b: String): String? {
    val x = amount(a) ?: return null
    val y = amount(b) ?: return null
    if (x.to != null || y.to != null || x.before.isNotBlank() || y.before.isNotBlank() || !x.unit.trim().equals(y.unit.trim(), ignoreCase = true)) return null
    return show(x.from + y.from, 2) + x.unit
}

/**
 * Setzt [wanted] auf die Einkaufsliste [list] (null: die einzige, oder eine neue). Steht etwas schon offen darauf und passt die Einheit, wächst nur die Menge.
 * Liefert die Liste.
 */
fun shop(wanted: List<Pair<String, String>>, list: Int?): Int {
    var target = list
    for ((name, qty) in wanted) {
        val old = Store.list("shopping").find { it.optInt("list") == target && !it.optBoolean("done") && it.getString("name").trim().equals(name, ignoreCase = true) }
        val both = old?.optString("qty").orEmpty().let { if (old == null) null else if (it.isEmpty() && qty.isEmpty()) "" else sum(it, qty) }
        if (old != null && both != null) { if (both.isNotEmpty()) Store.update("shopping", old.getInt("id"), JSONObject().put("qty", both)) }
        else target = Store.add("shopping", JSONObject().put("list", target).put("name", name).put("qty", qty.ifEmpty { null }).put("done", false)).getInt("list")
    }
    return target ?: 0
}
