package app.planer

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.widget.Toast
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * Offline-Spracheingabe (Deutsch/Englisch) mit transcribe.cpp und Whisper base.
 * Das Modell wird beim ersten Gebrauch geladen und per SHA-256 geprüft.
 */
object Voice {
    private const val MODEL_URL = "https://huggingface.co/handy-computer/whisper-base-gguf/resolve/main/whisper-base-Q8_0.gguf"
    private const val MODEL_SHA256 = "81c069428bc8a24551a8169cf31cf09bcfd9d4cf50389ae281323c9aa9648c81"
    const val MODEL_FILE = "whisper-base-Q8_0.gguf"
    private const val RATE = 16_000 // Whisper erwartet 16 kHz mono float
    // shortcut: erst aufnehmen, dann erkennen (kein Live-Text), max. 120 s; für Live-Anzeige transcribe_stream_begin nutzen
    private const val MAX_SECONDS = 120

    /** Statuszeile für die UI; null = bereit. */
    var status by mutableStateOf<String?>(null)
    var recording by mutableStateOf(false)
    private var session = 0L
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    private external fun nativeOpen(path: String): Long
    private external fun nativeRun(session: Long, pcm: FloatArray, language: String): ByteArray

    /** Erster Tipp: aufnehmen. Zweiter Tipp: stoppen und erkannten Text an [onText] geben. */
    fun toggle(ctx: Context, onText: (String) -> Unit) {
        if (recording) { recording = false; return }
        if (status != null) return // lädt oder erkennt gerade
        val app = ctx.applicationContext
        status = "Bitte warten…" // sofort setzen: sperrt zweiten Tipp während Verbindungsaufbau
        scope.launch {
            try {
                val model = withContext(Dispatchers.IO) { ensureModel(app) }
                recording = true
                status = "Aufnahme läuft – zum Beenden erneut tippen"
                val pcm = withContext(Dispatchers.IO) { record() }
                if (pcm.size < RATE / 2) return@launch // unter 0,5 s: versehentlich getippt
                status = "Erkenne Sprache…"
                val text = withContext(Dispatchers.Default) {
                    if (session == 0L) {
                        System.loadLibrary("planer_voice") // erst hier: wer nie diktiert, lädt sie nicht
                        session = nativeOpen(model.path)
                    }
                    String(nativeRun(session, pcm, "de,en"), Charsets.UTF_8).trim()
                }
                if (text.isNotEmpty()) onText(text)
            } catch (e: Exception) {
                Toast.makeText(app, "Spracheingabe: ${e.message}", Toast.LENGTH_LONG).show()
            } finally {
                recording = false
                status = null
            }
        }
    }

    private fun ensureModel(ctx: Context): File {
        val f = File(ctx.noBackupFilesDir, MODEL_FILE) // nicht im Backup: siehe initApp
        if (f.exists()) return f
        val tmp = File(f.path + ".part")
        val c = URL(MODEL_URL).openConnection() as HttpURLConnection
        c.connectTimeout = 20_000
        c.readTimeout = 60_000
        if (c.responseCode != 200) throw IOException("Modell-Download: HTTP ${c.responseCode}")
        val total = c.contentLengthLong.coerceAtLeast(1)
        val md = MessageDigest.getInstance("SHA-256")
        var done = 0L
        c.inputStream.use { input ->
            tmp.outputStream().use { out ->
                val buf = ByteArray(64 * 1024)
                while (true) {
                    val r = input.read(buf)
                    if (r < 0) break
                    out.write(buf, 0, r)
                    md.update(buf, 0, r)
                    done += r
                    status = "Lade Sprachmodell (${total / 1_000_000} MB) … ${done * 100 / total} %"
                }
            }
        }
        // Prüfsumme schützt den nativen Parser vor manipulierten oder abgeschnittenen Dateien
        if (hex(md.digest()) != MODEL_SHA256) {
            tmp.delete()
            throw IOException("Modell beschädigt (Prüfsumme), bitte erneut versuchen")
        }
        if (!tmp.renameTo(f)) throw IOException("Modell konnte nicht gespeichert werden")
        return f
    }

    @SuppressLint("MissingPermission") // Berechtigung fragt die UI vor toggle() ab
    private fun record(): FloatArray {
        val min = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT)
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_FLOAT, maxOf(min, RATE * 4),
        )
        if (rec.state != AudioRecord.STATE_INITIALIZED) { rec.release(); throw IOException("Mikrofon nicht verfügbar") }
        val out = FloatArray(RATE * MAX_SECONDS)
        var n = 0
        rec.startRecording()
        try {
            while (recording && n < out.size) {
                val r = rec.read(out, n, minOf(RATE / 10, out.size - n), AudioRecord.READ_BLOCKING)
                if (r < 0) throw IOException("Aufnahmefehler $r")
                n += r
            }
        } finally {
            rec.stop()
            rec.release()
        }
        return out.copyOf(n)
    }
}

fun hex(bytes: ByteArray) = bytes.joinToString("") { "%02x".format(it) }
