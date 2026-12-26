package app.planer

import android.speech.tts.TextToSpeech
import android.speech.tts.Voice
import org.junit.After
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.abs
import kotlin.math.sin

/** Welche Stimme am Telefon spricht, und der Ton der Sprachausgabe von Android. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AndroidTtsTest {
    private val app = RuntimeEnvironment.getApplication()

    @After
    fun reset() {
        Agent.choosePersona(app, Persona.STANDARD)
        Tts.choose(app, CallVoice.FRAU)
        Tts.choose(app, CallEngine.TELLDAY)
        Language.choose(app, Language.DE)
    }

    @Test
    fun aPersonalityBringsItsOwnVoice() {
        Tts.choose(app, CallVoice.MANN)
        for ((p, v) in listOf(Persona.KUMPELINE to CallVoice.FRAU, Persona.COACHIN to CallVoice.FRAU, Persona.MINIMALISTIN to CallVoice.FRAU, Persona.YANI to CallVoice.FRAU, Persona.KUMPEL to CallVoice.MANN, Persona.COACH to CallVoice.MANN, Persona.MINIMALIST to CallVoice.MANN)) {
            Agent.choosePersona(app, p)
            assertEquals(p.name, v, Tts.voice(app))
            // Text und Stimme dürfen sich nicht widersprechen
            assertEquals(p.name, v == CallVoice.MANN, p.style.contains("männlich"))
        }
        Agent.choosePersona(app, Persona.STANDARD)
        assertEquals(CallVoice.MANN, Tts.voice(app)) // die eigene Wahl gilt wieder
        Tts.choose(app, CallVoice.FRAU)
        assertEquals(CallVoice.FRAU, Tts.voice(app))
    }

    @Test
    fun androidsVoiceNeedsNoDownload() {
        assertTrue(Tts in Call.missing(app))
        Tts.choose(app, CallEngine.ANDROID)
        assertFalse(Tts in Call.missing(app))
    }

    private fun voice(name: String, locale: Locale, quality: Int = Voice.QUALITY_NORMAL, online: Boolean = false, vararg features: String) = Voice(name, locale, quality, Voice.LATENCY_NORMAL, online, features.toSet())

    @Test
    fun theVoiceFitsLanguageAndGenderAndStaysOnThePhone() {
        val all = listOf(
            voice("de-de-x-nfh-network", Locale.GERMANY, Voice.QUALITY_VERY_HIGH, online = true), voice("de-de-x-nfh-local", Locale.GERMANY), voice("de-de-x-deb-local", Locale.GERMANY),
            voice("de-DE-language", Locale.GERMANY), voice("de-de-x-deg-local", Locale.GERMANY, Voice.QUALITY_VERY_HIGH, false, TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED),
            voice("en-us-x-iom-local", Locale.US), voice("en-gb-x-gbb-local", Locale.UK), voice("en-gb-x-gba-local", Locale.UK), voice("fr-fr-x-frb-local", Locale.FRANCE),
        )
        fun pick(v: CallVoice, country: String = "DE", default: String? = null) = AndroidTts.pick(all, v, country, default)?.name
        assertEquals("de-de-x-nfh-local", pick(CallVoice.FRAU))
        assertEquals("de-de-x-deb-local", pick(CallVoice.MANN))
        Language.choose(app, Language.EN)
        assertEquals("en-gb-x-gba-local", pick(CallVoice.FRAU))
        assertEquals("en-us-x-iom-local", pick(CallVoice.MANN, "US"))
        assertEquals("en-gb-x-gbb-local", pick(CallVoice.MANN, "CH", default = "en-gb-x-gbb-local"))
        assertNull(AndroidTts.pick(all.filter { it.locale == Locale.FRANCE }, CallVoice.FRAU, "FR", null))
        // Unbekannte Namen: lieber die eingestellte Stimme als eine mit dem falschen Geschlecht
        assertEquals("abc", AndroidTts.pick(listOf(voice("abc", Locale.UK), voice("aaa", Locale.UK), voice("en-gb-x-gba-local", Locale.UK)), CallVoice.MANN, "GB", "abc")?.name)
        assertEquals(listOf(CallVoice.FRAU, CallVoice.MANN, CallVoice.FRAU, null), listOf("de-DE-SMTf00", "de-DE-SMTm00", "en-us-x-sfg#female_1-local", "German").map(AndroidTts::gender))
    }

    private fun wav(rate: Int, channels: Int, frames: Int, sizeInHead: Boolean = true, extra: Boolean = false): ByteArray {
        val data = frames * channels * 2
        val b = ByteBuffer.allocate(44 + (if (extra) 12 else 0) + data).order(ByteOrder.LITTLE_ENDIAN)
        b.put("RIFF".toByteArray()).putInt(0).put("WAVEfmt ".toByteArray()).putInt(16).putShort(1).putShort(channels.toShort()).putInt(rate).putInt(rate * channels * 2).putShort((channels * 2).toShort()).putShort(16)
        if (extra) b.put("LIST".toByteArray()).putInt(4).putInt(0)
        b.put("data".toByteArray()).putInt(if (sizeInHead) data else 0)
        for (i in 0 until frames) repeat(channels) { b.putShort((sin(2 * Math.PI * 440 * i / rate) * 16000).toInt().toShort()) }
        return b.array()
    }

    @Test
    fun soundOfAnyRateIsPlayedAtTheRightPitch() {
        for ((rate, channels) in listOf(24_000 to 1, 22_050 to 1, 16_000 to 1, 48_000 to 2)) for (head in listOf(true, false)) {
            val pcm = AndroidTts.wav(wav(rate, channels, rate, head, extra = channels == 2))
            assertEquals(Tts.RATE, pcm.size) // eine Sekunde bleibt eine Sekunde
            for (i in 0 until Tts.RATE - 10) assertTrue("$rate Hz, Wert $i", abs(pcm[i] - sin(2 * Math.PI * 440 * i / Tts.RATE) * 16000 / 32768) < 0.01)
        }
        assertEquals(0, AndroidTts.wav(ByteArray(0)).size)
        assertThrows(IOException::class.java) { AndroidTts.wav(ByteArray(100)) }
    }
}
