package app.planer

import androidx.compose.ui.text.LinkAnnotation
import androidx.compose.ui.text.font.FontWeight
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MarkdownTest {
    @Test
    fun rendersCommonLlmMarkdown() {
        val s = markdown("## Plan\n- **Milch** kaufen\n* `code` und *kursiv*\n```\nx = 1\n```\nQuelle: [Seite](https://example.org) 2*3*4")
        assertEquals("Plan\n• Milch kaufen\n• code und kursiv\nx = 1\nQuelle: Seite 2*3*4", s.text)
        assertTrue(s.spanStyles.any { it.item.fontWeight == FontWeight.Bold && s.text.substring(it.start, it.end) == "Milch" })
        val link = s.getLinkAnnotations(0, s.length).single()
        assertEquals("https://example.org", (link.item as LinkAnnotation.Url).url)
        assertEquals("Seite", s.text.substring(link.start, link.end))
    }
}
