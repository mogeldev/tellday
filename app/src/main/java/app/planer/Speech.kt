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
            // „am 24. Dezember“, „z. B.“ und „ca. 5“ sind kein Satzende. Auf Englisch endet ein Satz dagegen oft mit einer Zahl
            val sentence = text.substring(from, m.range.first)
            if ('\n' !in m.value && (sentence.count(Char::isLetter) < 20 || m.value.startsWith(".") && (if (Language.current == Language.EN) NO_END_EN else NO_END).containsMatchIn(sentence))) continue
            done += (sentence + m.value).trim()
            from = m.range.last + 1
        }
        text.delete(0, from)
        return done.filter { it.isNotEmpty() }
    }

    private companion object {
        val END = Regex("""[.!?…]+["“”»)*_]*\s+|\n+""")
        val NO_END = Regex("""(^|[^\p{L}])(\d+|\p{L}|ca|bzw|Nr|Dr|Prof|evtl|ggf|inkl|usw|Std|Min|max|min|St|Str)$""")
        val NO_END_EN = Regex("""(^|[^\p{L}])(\p{L}|Mr|Mrs|Ms|Dr|Prof|St|No|vs|etc|approx)$""")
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
    val plain = unmarked(text)
    return (if (Language.current == Language.EN) english(plain) else german(plain)).replace(Regex("""\s+"""), " ").trim()
}

/** Ohne Markdown und Adressen. Der Sprachausgabe von Android reicht das, Zahlen und Abkürzungen liest sie selbst. */
fun unmarked(text: String): String = text.replace(Regex("""\[([^\]]+)]\([^)]*\)"""), "$1").replace(Regex("""https?://\S+"""), "").replace(Regex("""(?m)^\s*([-*+•]|#{1,6})\s+"""), "").replace(Regex("""[*_`#]"""), "")

private fun german(text: String): String {
    var s = text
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
    return s
}

private fun time(hour: String, minute: String) = "${one("${hour.toInt()}", "Uhr")} Uhr" + if (minute == "00") "" else " ${words("${minute.toInt()}")}"

/** Vor einem Hauptwort heißt es „ein“ oder „eine“, nicht „eins“. Auf -e und -ung enden fast nur weibliche. */
private fun one(n: String, noun: String) = when {
    n != "1" -> words(n)
    noun == "Uhr" || !(noun.endsWith("e") || noun.endsWith("ung")) -> if (noun[0].isUpperCase() || noun == "mal") "ein" else "eins"
    else -> if (noun[0].isUpperCase()) "eine" else "eins"
}

// ---------- Englisch ----------

private val MONTHS_EN = listOf("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
private val MONTH_EN = MONTHS_EN.joinToString("|") { if (it.length > 3) "${it.take(3)}(?:${it.drop(3)}|t?\\.?)" else it } // auch „Dec.“ und „Sept“
private val WORDS_EN = listOf(
    """\be\.\s?g\.""" to "for example", """\bi\.\s?e\.""" to "that is", """\betc\.""" to "et cetera", """\bapprox\.""" to "approximately", """\bvs\b\.?""" to "versus",
    """\bNo\.(?=\s?\d)""" to "number", """\bDr\.""" to "Doctor", """\bMr\.""" to "Mister", """\bMrs\.""" to "Missus", "&" to " and ", """\bOK\b""" to "okay",
).map { (from, to) -> Regex(from) to to }
/** Einheiten hinter einer Zahl: Schreibweise, Einzahl, Mehrzahl. */
private val UNITS_EN = listOf(
    Triple("km/h", "kilometre per hour", "kilometres per hour"), Triple("mph", "mile per hour", "miles per hour"), Triple("kg", "kilogram", "kilograms"), Triple("km", "kilometre", "kilometres"),
    Triple("cm", "centimetre", "centimetres"), Triple("mm", "millimetre", "millimetres"), Triple("ml", "millilitre", "millilitres"), Triple("g", "gram", "grams"), Triple("m", "metre", "metres"),
    Triple("[lL]", "litre", "litres"), Triple("lbs?", "pound", "pounds"), Triple("oz", "ounce", "ounces"), Triple("(?:h|hrs?)", "hour", "hours"), Triple("mins?", "minute", "minutes"),
    Triple("°C", "degree", "degrees"), Triple("°F", "degree Fahrenheit", "degrees Fahrenheit"), Triple("°", "degree", "degrees"), Triple("%", "percent", "percent"),
).map { (sign, one, many) -> Triple(Regex("""(?<![\d.,])1\s?$sign(?![\p{L}\d])"""), Regex("""(?<=\d)\s?$sign(?![\p{L}\d])"""), one to many) }
private val MONEY_EN = mapOf("€" to ("euro" to "cent"), "$" to ("dollar" to "cent"), "£" to ("pound" to "penny"))
private val LETTERS_EN = mapOf(
    'A' to "ay", 'B' to "bee", 'C' to "see", 'D' to "dee", 'E' to "ee", 'F' to "eff", 'G' to "jee", 'H' to "aitch", 'I' to "eye", 'J' to "jay", 'K' to "kay", 'L' to "ell", 'M' to "em",
    'N' to "en", 'O' to "oh", 'P' to "pee", 'Q' to "cue", 'R' to "ar", 'S' to "ess", 'T' to "tee", 'U' to "you", 'V' to "vee", 'W' to "double you", 'X' to "ex", 'Y' to "why", 'Z' to "zed",
)
private val SMALL_EN = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(" ")
private val TENS_EN = "twenty thirty forty fifty sixty seventy eighty ninety".split(" ")
private val ORDINALS_EN = mapOf("one" to "first", "two" to "second", "three" to "third", "five" to "fifth", "eight" to "eighth", "nine" to "ninth", "twelve" to "twelfth")

private fun cardinalEn(n: Int): String {
    fun of(size: Int, name: String): String {
        val rest = n % size
        return "${cardinalEn(n / size)} $name" + if (rest == 0) "" else (if (rest < 100) " and " else " ") + cardinalEn(rest)
    }
    return when {
        n < 20 -> SMALL_EN[n]
        n < 100 -> TENS_EN[n / 10 - 2] + if (n % 10 == 0) "" else "-" + SMALL_EN[n % 10]
        n < 1000 -> of(100, "hundred")
        n < 1_000_000 -> of(1000, "thousand")
        else -> of(1_000_000, "million")
    }
}

/** Lange Nummern und solche mit führender Null Ziffer für Ziffer. */
private fun wordsEn(digits: String) =
    if (digits.length > 9 || digits.length > 1 && digits[0] == '0') digits.map { cardinalEn(it.digitToInt()) }.joinToString(" ") else cardinalEn(digits.toInt())

private fun ordinalEn(n: String): String {
    val all = cardinalEn(n.toInt())
    val last = all.takeLastWhile(Char::isLetter)
    return all.removeSuffix(last) + (ORDINALS_EN[last] ?: if (last.endsWith("y")) last.dropLast(1) + "ieth" else last + "th")
}

/** 1984 -> nineteen eighty-four, 1905 -> nineteen oh five, 2003 -> two thousand and three. */
private fun yearEn(year: String): String {
    val n = year.toInt()
    val rest = n % 100
    return if (n !in 1100..1999 && n !in 2010..2099) wordsEn(year)
    else cardinalEn(n / 100) + if (rest == 0) " hundred" else if (rest < 10) " oh ${cardinalEn(rest)}" else " ${cardinalEn(rest)}"
}

/** Die App rechnet mit 24 Stunden, auf Englisch sagt man das nicht: 14:35 -> two thirty-five pee em. [half]: „a“ oder „p“, wenn es dabeisteht. */
private fun timeEn(hour: Int, minute: Int, half: String): String {
    val h = hour % 24
    val part = half.lowercase().ifEmpty { if (h > 12) "p" else if (h == 0) "a" else "" }
    val m = if (minute == 0) (if (part.isEmpty()) " o'clock" else "") else if (minute < 10) " oh ${cardinalEn(minute)}" else " ${cardinalEn(minute)}"
    return cardinalEn((h + 11) % 12 + 1) + m + when (part) { "a" -> " ay em"; "p" -> " pee em"; else -> "" }
}

private fun english(text: String): String {
    var s = text
    fun sub(pattern: String, by: (List<String>) -> String) { s = Regex(pattern).replace(s) { by(it.groupValues) } }
    fun month(name: String) = MONTHS_EN.first { it.startsWith(name.take(3)) }
    WORDS_EN.forEach { (from, to) -> s = s.replace(from, to) }
    // Reihenfolge zählt wie im Deutschen: erst das Längste
    sub("""(?<=\d\s?[aApP]\.?[mM]\.?)\s?[-–]\s?(?=\d)""") { " to " } // „10am-12pm“
    sub("""\b(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?:T(\d\d:\d\d))?""") { g -> "${MONTHS_EN[g[2].toInt() - 1]} ${ordinalEn(g[3])}, ${yearEn(g[1])}" + if (g[4].isEmpty()) "" else " at ${g[4]}" }
    // „May 3-5“ und „3-5 May“ vor den einzelnen Tagen: Der Strich stünde sonst nicht mehr zwischen zwei Ziffern
    sub("""\b($MONTH_EN)\s+(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?[-–](0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?(?![\d:]|\s?[aApP]\.?[mM]\b)""") { g -> "${month(g[1])} ${ordinalEn(g[2])} to ${ordinalEn(g[3])}" + if (g[4].isEmpty()) "" else ", ${yearEn(g[4])}" }
    sub("""(?:\b[Tt]he\s+)?(?<![\d,.:])(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?[-–](0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+(?:of\s+)?($MONTH_EN)(?![\p{L}])(?:,?\s+(\d{4})(?!\d))?""") { g -> "the ${ordinalEn(g[1])} to the ${ordinalEn(g[2])} of ${month(g[3])}" + if (g[4].isEmpty()) "" else ", ${yearEn(g[4])}" }
    sub("""\b($MONTH_EN)\s+(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?(?![\d:])""") { g -> "${month(g[1])} ${ordinalEn(g[2])}" + if (g[3].isEmpty()) "" else ", ${yearEn(g[3])}" }
    sub("""(?:\b[Tt]he\s+)?$NUMBER(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+(?:of\s+)?($MONTH_EN)(?![\p{L}])(?:,?\s+(\d{4})(?!\d))?""") { g -> "the ${ordinalEn(g[1])} of ${month(g[2])}" + if (g[3].isEmpty()) "" else ", ${yearEn(g[3])}" }
    sub("""\b(in|since|until|by|from|of|year|${MONTHS_EN.joinToString("|")})\s+(1[1-9]\d\d|20\d\d)(?![\d.,:]*\d|\s?[\p{L}%€°])""") { g -> "${g[1]} ${yearEn(g[2])}" }
    sub("""(?<=\d)\s?[-–]\s?(?=\d)""") { " to " }
    sub("""$NUMBER([01]?\d|2[0-4])(?::([0-5]\d))?\s?([aApP])(?:[mM]\b|\.\s?[mM]\.)""") { g -> timeEn(g[1].toInt(), g[2].ifEmpty { "0" }.toInt(), g[3]) }
    sub("""$NUMBER([01]?\d|2[0-4]):([0-5]\d)(?![\d:])(?:\s*o'clock)?""") { g -> timeEn(g[1].toInt(), g[2].toInt(), "") }
    sub("""$NUMBER(\d{1,3}(?:,\d{3})+)(?!\d)""") { g -> g[1].replace(",", "") }
    fun money(sign: String, whole: String, cents: String): String {
        val (unit, small) = MONEY_EN.getValue(sign)
        fun count(n: String, name: String) = "${wordsEn(n)} " + if (n == "1") name else if (name == "penny") "pence" else "${name}s"
        return count(whole, unit) + if (cents.isEmpty() || cents == "00") "" else " and " + count(cents.trimStart('0'), small)
    }
    // „$5 million“ und „€1.5“: Die Währung steht vorn, gesprochen wird sie hinter der ganzen Zahl
    sub("""([€$£])\s?(\d+(?:\.\d+)?)\s?(thousand|million|billion)\b""") { g -> "${g[2]} ${g[3]} ${MONEY_EN.getValue(g[1]).first}s" }
    sub("""([€$£])\s?(\d+\.(?:\d|\d{3,}))(?![\d]|\.\d)""") { g -> "${g[2]} ${MONEY_EN.getValue(g[1]).first}s" }
    sub("""([€$£])\s?(\d+)(?:\.(\d\d))?(?![\d]|\.\d)""") { g -> money(g[1], g[2], g[3]) }
    sub("""(?<![\d.])(\d+)(?:[.,](\d\d))?\s?([€$£])""") { g -> money(g[3], g[1], g[2]) }
    UNITS_EN.forEach { (single, any, name) -> s = s.replace(single, "one ${name.first}").replace(any, " ${name.second}") }
    sub("""(?<=\d)\s?[x×]\s?(?=\d)""") { " times " }
    sub("""(?<=\d)\s?[x×](?![\p{L}\d])""") { " times" }
    sub("""(?<![\p{L}\d])[-−](?=\d|one\b)""") { "minus " }
    sub("""$NUMBER(\d{1,9})(?:st|nd|rd|th)\b""") { g -> ordinalEn(g[1]) }
    sub("""(\d+)\.(\d+)""") { g -> "${wordsEn(g[1])} point ${g[2].map { wordsEn("$it") }.joinToString(" ")}" }
    sub("""\d+""") { g -> wordsEn(g[0]) }
    sub("""\b[A-Z]{2,4}\b""") { g -> g[0].map { LETTERS_EN.getValue(it) }.joinToString(" ") }
    return s
}
