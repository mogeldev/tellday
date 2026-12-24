package app.planer

/** Teilt den Text der KI, während er noch ankommt, in Sätze: Der erste wird schon vorgelesen, wenn der Rest noch entsteht. */
class Sentences {
    private val text = StringBuilder()

    /** Fertige Sätze nach diesem Stück. Ein Satz ist fertig, wenn nach dem Satzzeichen etwas folgt. Kurzes wie „Klar!“ wartet auf den nächsten: Allein klingt es unnatürlich. */
    @Synchronized
    fun add(piece: String): List<String> {
        text.append(piece)
        val done = mutableListOf<String>()
        var from = 0
        for (m in END.findAll(text)) {
            // „am 24. Dezember“, „z. B.“ und „ca. 5“ sind kein Satzende
            val sentence = text.substring(from, m.range.first)
            if ('\n' !in m.value && (sentence.count(Char::isLetter) < 20 || m.value.startsWith(".") && NO_END.containsMatchIn(sentence))) continue
            done += (sentence + m.value).trim()
            from = m.range.last + 1
        }
        text.delete(0, from)
        return done.filter { it.isNotEmpty() }
    }

    private companion object {
        val END = Regex("""[.!?…]+["“”»)*_]*\s+|\n+""")
        val NO_END = Regex("""(^|[^\p{L}])(\d+|\p{L}|ca|bzw|Nr|Dr|Prof|evtl|ggf|inkl|usw|Std|Min|max|min|St|Str)$""")
    }
}

private val MONTHS = listOf("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember")
private val WORDS = listOf(
    """z\.\s?B\.""" to "zum Beispiel", """d\.\s?h\.""" to "das heißt", """u\.\s?a\.""" to "unter anderem", """\busw\.""" to "und so weiter", """\bca\.""" to "circa",
    """\bbzw\.""" to "beziehungsweise", """\bNr\.""" to "Nummer", """\bDr\.""" to "Doktor", """\bevtl\.""" to "eventuell", """\bggf\.""" to "gegebenenfalls", """\binkl\.""" to "inklusive",
    "&" to " und ", """\bOK\b""" to "okay",
).map { (from, to) -> Regex(from) to to }
/** Einheiten hinter einer Zahl. */
private val UNITS = listOf(
    "km/h" to "Kilometer pro Stunde", "kg" to "Kilo", "km" to "Kilometer", "cm" to "Zentimeter", "mm" to "Millimeter", "ml" to "Milliliter", "g" to "Gramm", "m" to "Meter", "l" to "Liter",
    "h" to "Stunden", "Std\\.?" to "Stunden", "min\\.?" to "Minuten", "Min\\.?" to "Minuten", "°C" to "Grad", "°" to "Grad", "%" to "Prozent", "€" to "Euro",
).map { (from, to) -> Regex("""(?<=\d)\s?$from(?![\p{L}\d])""") to " $to" }
private const val NUMBER = """(?<![\d,.])"""
private val LETTERS = mapOf(
    'A' to "ah", 'B' to "beh", 'C' to "zeh", 'D' to "deh", 'E' to "eh", 'F' to "eff", 'G' to "geh", 'H' to "hah", 'I' to "ih", 'J' to "jott", 'K' to "kah", 'L' to "ell", 'M' to "emm",
    'N' to "enn", 'O' to "oh", 'P' to "peh", 'Q' to "kuh", 'R' to "err", 'S' to "ess", 'T' to "teh", 'U' to "uh", 'V' to "vau", 'W' to "weh", 'X' to "iks", 'Y' to "üpsilon", 'Z' to "zett",
)

/** Zahl als Wort: 21 -> einundzwanzig, 1984 -> neunzehnhundertvierundachtzig. Lange Nummern und solche mit führender Null Ziffer für Ziffer. */
private fun words(digits: String): String {
    if (digits.length > 9 || digits.length > 1 && digits[0] == '0') return digits.map { words("$it") }.joinToString(" ")
    return cardinal(digits.toInt())
}

private val SMALL = "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn".split(" ")
private val TENS = "zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig".split(" ")

private fun cardinal(n: Int): String {
    /** [n] / [size] mal [name], dahinter der Rest. */
    fun of(size: Int, name: String) = (if (n / size == 1) "ein" else cardinal(n / size)) + name + if (n % size == 0) "" else cardinal(n % size)
    return when {
        n < 20 -> SMALL[n]
        n < 100 -> (when (n % 10) { 0 -> ""; 1 -> "einund"; else -> SMALL[n % 10] + "und" }) + TENS[n / 10 - 2]
        n < 1000 || n in 1100..1999 -> of(100, "hundert")
        n < 1_000_000 -> of(1000, "tausend")
        else -> (if (n / 1_000_000 == 1) "eine Million" else "${cardinal(n / 1_000_000)} Millionen") + if (n % 1_000_000 == 0) "" else " " + cardinal(n % 1_000_000)
    }
}

/** „dritte“ nach der/die/das, sonst „dritten“ (am, zum, vom, den …). */
private fun ordinal(n: String, before: String): String {
    val stem = when (val i = n.toInt()) { 1 -> "ers"; 3 -> "drit"; 7 -> "sieb"; 8 -> "ach"; else -> words("$i") + if (i < 20) "" else "s" }
    return stem + if (Regex("""\b(der|die|das)\s+$""", RegexOption.IGNORE_CASE).containsMatchIn(before)) "te" else "ten"
}

/**
 * Text so, wie die Stimme ihn braucht: ohne Markdown und Adressen, mit ausgeschriebenen Zahlen, Uhrzeiten, Daten und Abkürzungen.
 * Articulino kennt nur Buchstaben, Ziffern ließe es weg. Die KI soll selbst schon so schreiben, verlassen kann man sich darauf nicht.
 * shortcut: kennt nur gängige Schreibweisen, keine Brüche, römischen Zahlen oder Fälle („einem“); bei Bedarf ergänzen
 */
fun speakable(text: String): String {
    var s = text.replace(Regex("""\[([^\]]+)]\([^)]*\)"""), "$1").replace(Regex("""https?://\S+"""), "").replace(Regex("""(?m)^\s*([-*+•]|#{1,6})\s+"""), "").replace(Regex("""[*_`#]"""), "")
    fun sub(pattern: String, by: (List<String>, String) -> String) { val src = s; s = Regex(pattern).replace(src) { by(it.groupValues, src.substring(0, it.range.first)) } }
    fun month(n: String) = MONTHS[n.toInt() - 1]
    WORDS.forEach { (from, to) -> s = s.replace(from, to) }
    // Reihenfolge zählt: erst das Längste, damit „24.12.2026“ nicht als Kommazahl endet
    sub("""\b(\d{4})-(0[1-9]|1[0-2])-([0-2]\d|3[01])(?:T(\d\d:\d\d))?""") { g, before -> "${ordinal(g[3], before)} ${month(g[2])} ${words(g[1])}" + if (g[4].isEmpty()) "" else " um ${g[4]}" }
    sub("""$NUMBER(0?[1-9]|[12]\d|3[01])\.\s?(0?[1-9]|1[0-2])\.(\d{4})?(?!\d)""") { g, before -> "${ordinal(g[1], before)} ${month(g[2])}" + if (g[3].isEmpty()) "" else " ${words(g[3])}" }
    sub("""$NUMBER(0?[1-9]|[12]\d|3[01])\.\s+(?=(?:${MONTHS.joinToString("|")})\b)""") { g, before -> ordinal(g[1], before) + " " }
    sub("""(?<=\b(?:der|die|das|den|dem|am|im|zum|zur|beim|vom)\s)(\d{1,2})\.\s+(?=\p{L})""") { g, before -> ordinal(g[1], before) + " " }
    sub("""$NUMBER([01]?\d|2[0-4])[:.]([0-5]\d)\s*Uhr\b|$NUMBER([01]?\d|2[0-4]):([0-5]\d)(?![\d:])""") { g, _ -> time(g[1] + g[3], g[2] + g[4]) }
    sub("""$NUMBER([01]?\d|2[0-4])\s*Uhr\b""") { g, _ -> time(g[1], "00") }
    sub("""$NUMBER(\d{1,3}(?:\.\d{3})+)(?![\d])""") { g, _ -> g[1].replace(".", "") }
    sub("""(\d+),(\d\d)\s*(?:€|Euro\b)""") { g, _ -> one(g[1], "Euro") + " Euro" + if (g[2] == "00") "" else " " + words(g[2].trimStart('0')) }
    UNITS.forEach { (from, to) -> s = s.replace(from, to) }
    sub("""(?<=\d)\s?[-–]\s?(?=\d)""") { _, _ -> " bis " }
    sub("""(?<=\d)\s?[x×]\s?(?=\d)""") { _, _ -> " mal " }
    sub("""(?<=\d)\s?[x×](?![\p{L}\d])""") { _, _ -> " mal" }
    sub("""(?<![\p{L}\d])[-−](?=\d)""") { _, _ -> "minus " }
    sub("""(\d+),(\d+)""") { g, _ -> "${words(g[1])} Komma ${g[2].map { words("$it") }.joinToString(" ")}" }
    sub("""(\d+)(?:(\s+)(\p{L}+))?""") { g, _ -> if (g[3].isEmpty()) words(g[1]) else one(g[1], g[3]) + g[2] + g[3] }
    sub("""\b[A-Z]{2,4}\b""") { g, _ -> g[0].map { LETTERS.getValue(it) }.joinToString(" ") }
    return s.replace(Regex("""\s+"""), " ").trim()
}

private fun time(hour: String, minute: String) = "${one("${hour.toInt()}", "Uhr")} Uhr" + if (minute == "00") "" else " ${words("${minute.toInt()}")}"

/** Vor einem Hauptwort heißt es „ein“ oder „eine“, nicht „eins“. Auf -e und -ung enden fast nur weibliche. */
private fun one(n: String, noun: String) = when {
    n != "1" -> words(n)
    noun == "Uhr" || !(noun.endsWith("e") || noun.endsWith("ung")) -> if (noun[0].isUpperCase() || noun == "mal") "ein" else "eins"
    else -> if (noun[0].isUpperCase()) "eine" else "eins"
}
