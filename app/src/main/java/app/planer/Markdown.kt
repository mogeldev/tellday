package app.planer

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.LinkAnnotation
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLinkStyles
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withLink
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.sp

private val INLINE = Regex("""\*\*(.+?)\*\*|`([^`]+)`|(?<![\w*])\*([^*\s][^*]*?)\*(?!\w)|\[([^\]]+)]\((https?://(?:[^()\s]|\([^()\s]*\))+)\)|(https?://(?:[^\s<>()\[\]"`]|\([^\s()]*\))+(?<![.,;:!?*'_]))""")
private val HEADING = Regex("""^(#{1,6})\s+(.*)""")
private val ONE_LINE_BLOCK = Regex("""^\s*```(.+)```\s*$""")
private val BULLET = Regex("""^(\s*)[-*+]\s+(.*)""")

/**
 * Kleiner Markdown-Renderer für LLM-Antworten: Überschriften, Listen, **fett**, *kursiv*, `code`, Codeblöcke, [Links](url) und nackte Adressen.
 * Bei [Links](url), deren Adresse nicht [trusted] ist, steht die Adresse dahinter: Sie könnte Daten mitschicken.
 * Ebenso, wenn der Text selbst wie eine Adresse aussieht, aber woandershin führt.
 * shortcut: keine Tabellen, Zitate oder verschachtelte Formatierung; bei Bedarf auf eine Markdown-Bibliothek umstellen
 */
fun markdown(src: String, codeBg: Color = Color(0x22888888), linkColor: Color = Color.Unspecified, trusted: (String) -> Boolean = { false }): AnnotatedString = buildAnnotatedString {
    val link = TextLinkStyles(SpanStyle(linkColor, textDecoration = TextDecoration.Underline))
    val code = SpanStyle(fontFamily = FontFamily.Monospace, background = codeBg)
    var inFence = false
    var first = true
    for (line in src.lines()) {
        val block = ONE_LINE_BLOCK.find(line)
        if (block == null && line.trimStart().startsWith("```")) { inFence = !inFence; continue }
        if (!first) append('\n')
        first = false
        val h = HEADING.find(line)
        val b = BULLET.find(line)
        when {
            block != null -> withStyle(code) { append(block.groupValues[1]) }
            inFence -> withStyle(code) { append(line) }
            h != null -> withStyle(SpanStyle(fontWeight = FontWeight.Bold, fontSize = (22 - 2 * h.groupValues[1].length).sp)) { inline(h.groupValues[2], code, link, trusted) }
            b != null -> { append(b.groupValues[1] + "• "); inline(b.groupValues[2], code, link, trusted) }
            else -> inline(line, code, link, trusted)
        }
    }
}

private fun AnnotatedString.Builder.inline(s: String, code: SpanStyle, link: TextLinkStyles, trusted: (String) -> Boolean) {
    var last = 0
    for (m in INLINE.findAll(s)) {
        append(s.substring(last, m.range.first))
        val g = m.groupValues
        when {
            g[1].isNotEmpty() -> withStyle(SpanStyle(fontWeight = FontWeight.Bold)) { append(g[1]) }
            g[2].isNotEmpty() -> withStyle(code) { append(g[2]) }
            g[3].isNotEmpty() -> withStyle(SpanStyle(fontStyle = FontStyle.Italic)) { append(g[3]) }
            g[4].isNotEmpty() -> withLink(LinkAnnotation.Url(g[5], link)) {
                val label = g[4].replace("**", "")
                append(if (label == g[5] || trusted(g[5]) && "://" !in label && !label.startsWith("www.")) label else "$label (${g[5]})")
            }
            else -> withLink(LinkAnnotation.Url(g[6], link)) { append(g[6]) }
        }
        last = m.range.last + 1
    }
    append(s.substring(last))
}
