package app.planer

import android.content.Context
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CompletableFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import android.speech.tts.Voice as AndroidVoice

/**
 * Die Sprachausgabe, die im Handy steckt (meist von Google oder Samsung). Sie rechnet wie [Tts] in den Speicher statt gleich auf den Lautsprecher:
 * Pausen, Unterbrechen und Vorausrechnen in [Call] bleiben so dieselben. Alle Funktionen blockieren, nicht auf dem Main-Thread aufrufen.
 */
object AndroidTts {
    private var engine: TextToSpeech? = null
    private var file: File? = null
    @Volatile private var done = CompletableFuture<Boolean>()

    @Synchronized
    fun open(ctx: Context, wanted: CallVoice) {
        close()
        val ready = CompletableFuture<Int>()
        val e = TextToSpeech(ctx.applicationContext) { ready.complete(it) }
        engine = e
        val missing = tr("Android hat keine deutsche Stimme. Lade eine in den Android-Einstellungen für die Sprachausgabe oder wähle unter ⚙ → Telefonieren die Stimme von Tellday",
            "Android has no English voice. Download one in Android's text-to-speech settings or choose Tellday's voice under ⚙ → Calls")
        if (wait(ready) != TextToSpeech.SUCCESS) { close(); throw IOException(tr("Die Sprachausgabe von Android startet nicht", "Android's text-to-speech does not start")) }
        // Manche Engines nennen ihre Stimmen nicht oder werfen dabei
        val voices = runCatching { e.voices }.getOrNull().orEmpty().filterNotNull()
        val best = pick(voices, wanted, ctx.resources.configuration.locales[0].country, runCatching { e.defaultVoice }.getOrNull()?.name)
        if (best != null) e.voice = best
        // Nennt sie Stimmen, aber keine passende auf dem Handy, nähme setLanguage womöglich eine aus dem Internet
        else if (voices.isNotEmpty() || e.setLanguage(Language.current.locale) < TextToSpeech.LANG_AVAILABLE) { close(); throw IOException(missing) }
        // Kennt die App das Geschlecht der Stimme nicht, hilft die Tonhöhe
        e.setPitch(if (best != null && gender(best.name) == wanted) 1f else if (wanted == CallVoice.MANN) 0.75f else 1.1f)
        e.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(id: String?) {}
            override fun onDone(id: String?) { done.complete(true) }
            @Deprecated("Deprecated in Java") override fun onError(id: String?) { done.complete(false) }
            override fun onError(id: String?, code: Int) { done.complete(false) }
            override fun onStop(id: String?, interrupted: Boolean) { done.complete(false) }
        })
        file = File(ctx.cacheDir, "tts.wav")
    }

    /** Ton mit [Tts.RATE] Werten je Sekunde. */
    @Synchronized
    fun say(text: String): FloatArray {
        val e = engine ?: return FloatArray(0)
        val f = file!!
        done = CompletableFuture()
        if (e.synthesizeToFile(text.take(TextToSpeech.getMaxSpeechInputLength()), Bundle(), f, "satz") != TextToSpeech.SUCCESS || !wait(done)) throw IOException(tr("Die Sprachausgabe von Android hat einen Fehler gemeldet", "Android's text-to-speech reported an error"))
        return try { wav(f.readBytes()) } finally { f.delete() }
    }

    @Synchronized
    fun close() {
        engine?.shutdown()
        engine = null
    }

    private fun <T> wait(f: CompletableFuture<T>): T = try { f.get(20, TimeUnit.SECONDS) } catch (_: TimeoutException) { throw IOException(tr("Die Sprachausgabe von Android antwortet nicht", "Android's text-to-speech does not respond")) }

    /** Nur Stimmen auf dem Handy: Was die KI sagt, soll nicht an einen weiteren Dienst gehen. */
    private fun usable(v: AndroidVoice) = !v.isNetworkConnectionRequired && TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in v.features.orEmpty()

    /** Die passende Stimme in der Sprache der App: zuerst nach Geschlecht, dann nach dem Land des Handys, dann die, die in Android eingestellt ist. */
    fun pick(voices: Collection<AndroidVoice>, wanted: CallVoice, country: String, default: String?): AndroidVoice? =
        voices.filter { it.locale.language in listOf(Language.current.locale.language, Language.current.locale.isO3Language) && usable(it) }.sortedBy { it.name }
            .maxWithOrNull(compareBy({ when (gender(it.name)) { wanted -> 2; null -> 1; else -> 0 } }, { it.locale.country == country }, { it.name == default }, { it.quality }))

    // Android verrät das Geschlecht nicht, nur die Namen lassen darauf schließen. shortcut: kennt Google (Deutsch, Englisch) und Samsung; bei Bedarf ergänzen
    private val FEMALE = Regex("""female|smtf|-x-(nfh|dea|gba|gbc|gbg|fis|sfg|iob|iog|tpc|tpf)\b""")
    private val MALE = Regex("""\bmale|smtm|-x-(deb|deg|gbb|gbd|rjs|iol|iom|tpd)\b""")
    fun gender(name: String): CallVoice? = name.lowercase().let { if (FEMALE.containsMatchIn(it)) CallVoice.FRAU else if (MALE.containsMatchIn(it)) CallVoice.MANN else null }

    /** Liest eine WAV-Datei (PCM, 16 Bit) und rechnet sie auf [Tts.RATE] und einen Kanal um. */
    fun wav(bytes: ByteArray): FloatArray {
        val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val broken = { IOException(tr("Die Sprachausgabe von Android liefert ein unbekanntes Format", "Android's text-to-speech returns an unknown format")) }
        if (bytes.size < 44) return FloatArray(0) // nichts zu sagen
        var channels = 0
        var rate = 0
        var at = 12 // hinter „RIFF“, Größe, „WAVE“
        while (at + 8 <= bytes.size) {
            val name = String(bytes, at, 4, Charsets.US_ASCII)
            val size = b.getInt(at + 4)
            at += 8
            if (name == "fmt ") {
                channels = b.getShort(at + 2).toInt()
                rate = b.getInt(at + 4)
                if (b.getShort(at + 14).toInt() != 16 || channels < 1 || rate < 1) throw broken()
            }
            if (name == "data") {
                if (rate == 0) throw broken()
                // Manche Engines tragen die Größe nicht nach: dann gilt der Rest der Datei
                val frames = (if (size in 1..bytes.size - at) size else bytes.size - at) / 2 / channels
                fun frame(i: Int) = if (i < frames) b.getShort(at + 2 * channels * i) / 32768f else 0f
                return FloatArray((frames.toLong() * Tts.RATE / rate).toInt()) { i ->
                    val x = i.toDouble() * rate / Tts.RATE
                    val n = x.toInt()
                    val part = (x - n).toFloat()
                    if (part == 0f) frame(n) else frame(n) * (1 - part) + frame(n + 1) * part
                }
            }
            if (size < 0) break
            at += size + size % 2
        }
        throw broken()
    }
}
