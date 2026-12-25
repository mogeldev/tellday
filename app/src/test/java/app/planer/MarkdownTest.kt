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
        // Ohne Angabe gilt keine Adresse als vertraut: Sie steht dabei
        assertEquals("Plan\n• Milch kaufen\n• code und kursiv\nx = 1\nQuelle: Seite (https://example.org) 2*3*4", s.text)
        assertTrue(s.spanStyles.any { it.item.fontWeight == FontWeight.Bold && s.text.substring(it.start, it.end) == "Milch" })
        val link = s.getLinkAnnotations(0, s.length).single()
        assertEquals("https://example.org", (link.item as LinkAnnotation.Url).url)
        assertEquals("Seite (https://example.org)", s.text.substring(link.start, link.end))
    }

    @Test
    fun unknownLinksShowTheirAddress() {
        val s = markdown("[Rezept](https://evil.example/?d=x) [Gut](https://ok.example) [https://same.example](https://same.example)") { it == "https://ok.example" }
        assertEquals("Rezept (https://evil.example/?d=x) Gut https://same.example", s.text)
        // Auch ein Suchtreffer darf sich nicht als andere Seite ausgeben
        assertEquals("https://bank.example (https://ok.example) www.bank.example (https://ok.example)", markdown("[https://bank.example](https://ok.example) [www.bank.example](https://ok.example)") { true }.text)
    }

    @Test
    fun aCodeBlockOnOneLineKeepsItsText() {
        assertEquals("npm install\ndanach", markdown("```npm install```\ndanach").text)
    }

    @Test
    fun addressesAreClickableWithoutTrailingPunctuation() {
        val s = markdown(
            "Siehe https://a.example/x_y?q=1&r=2. (Auch https://b.example/z) oder https://de.example/Bank_(Möbel), " +
                "[**Fett** hier](https://c.example/Bank_(Geld)) `https://code.example` *https*",
        )
        assertEquals("Siehe https://a.example/x_y?q=1&r=2. (Auch https://b.example/z) oder https://de.example/Bank_(Möbel), Fett hier (https://c.example/Bank_(Geld)) https://code.example https", s.text)
        val links = s.getLinkAnnotations(0, s.length).map { s.text.substring(it.start, it.end) to (it.item as LinkAnnotation.Url).url }
        assertEquals(
            listOf(
                "https://a.example/x_y?q=1&r=2" to "https://a.example/x_y?q=1&r=2", "https://b.example/z" to "https://b.example/z",
                "https://de.example/Bank_(Möbel)" to "https://de.example/Bank_(Möbel)", "Fett hier (https://c.example/Bank_(Geld))" to "https://c.example/Bank_(Geld)",
            ),
            links,
        )
    }
}
