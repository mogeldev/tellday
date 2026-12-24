package app.planer

import android.annotation.SuppressLint
import android.app.ActivityManager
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

/** Modelldatei auf dem Handy, geladen beim ersten Gebrauch. */
interface ModelFile {
    val title: String
    val url: String
    val file: String
    val sizeMb: Int
    val sha256: String

    fun path(ctx: Context) = File(ctx.noBackupFilesDir, file) // nicht im Backup: siehe initApp
}

/** Sprachmodelle zur Auswahl. [ramMb]: so viel Arbeitsspeicher muss das Handy haben (wie Android ihn meldet, also etwas unter der Werbeangabe). */
enum class SpeechModel(override val title: String, private val de: String, private val en: String, repo: String, rev: String, override val file: String, override val sizeMb: Int, val ramMb: Int, override val sha256: String) : ModelFile {
    BASE("Whisper base", "schnell, macht mehr Fehler", "fast, makes more mistakes", "whisper-base", "42fcd2077de47c36d779309e0e91b76ec620f56d", "whisper-base-Q8_0.gguf", 85, 1500, "81c069428bc8a24551a8169cf31cf09bcfd9d4cf50389ae281323c9aa9648c81"),
    SMALL("Whisper small", "genauer, aber langsamer", "more accurate, but slower", "whisper-small", "4afdc7942ecf1997f359deae48a63506b062eac4", "whisper-small-Q8_0.gguf", 270, 2500, "9b9c8811bbcc82a7766f0fb0925614bdacb0923b2cc630daeac17108b655b860"),
    MEDIUM("Whisper medium", "noch genauer, aber sehr langsam", "even more accurate, but very slow", "whisper-medium", "60cfb00405a9a5bb85ee347ef93b68df7a311dc5", "whisper-medium-Q4_K_M.gguf", 504, 3500, "6c9cad9c41d1fa0fcc624898f7ee3485b66127627878081a5655c6f6f3ce20ab"),
    PARAKEET("Parakeet v3", "am genauesten, braucht viel Speicher", "most accurate, needs a lot of memory", "parakeet-tdt-0.6b-v3", "d8d8c32cb2017c57e5307767343e97870f8a7f53", "parakeet-tdt-0.6b-v3-Q4_K_M.gguf", 485, 5000, "b68557be1e3c40207fd7c4bd9d63f1d3316b963f15325bfb0cc16a8bb0ffd181");

    val note get() = tr(de, en)
    // Fester Commit statt "main": Eine neue Datei beim Anbieter bräche sonst die Prüfsumme
    override val url = "https://huggingface.co/handy-computer/$repo-gguf/resolve/$rev/$file"

    /** Warum das Modell auf diesem Handy nicht (gut) läuft; null: passt. */
    fun problem(p: Phone, downloaded: Boolean): String? = when {
        p.ramMb < ramMb -> tr("Zu wenig Arbeitsspeicher: Die App kann beim Erkennen abstürzen.", "Not enough memory: the app may crash while recognizing speech.")
        !downloaded && p.freeMb < sizeMb + 200 -> tr("Zu wenig freier Speicherplatz für den Download.", "Not enough free storage for the download.")
        p.oldCpu && this != BASE -> tr("Älterer Prozessor: Das Erkennen kann sehr lange dauern.", "Older processor: recognizing speech can take very long.")
        else -> null
    }
}

/** Was für Sprachmodelle zählt. [oldCpu]: ohne die Rechenbefehle (dotprod), die Handy-Prozessoren seit etwa 2018 haben. */
data class Phone(val ramMb: Long, val freeMb: Long, val cores: Int, val oldCpu: Boolean) {
    companion object {
        fun read(ctx: Context): Phone {
            val mem = ActivityManager.MemoryInfo().also { ctx.getSystemService(ActivityManager::class.java).getMemoryInfo(it) }
            val cpu = runCatching { File("/proc/cpuinfo").readText() }.getOrDefault("")
            return Phone(mem.totalMem shr 20, ctx.noBackupFilesDir.usableSpace / 1_000_000, Runtime.getRuntime().availableProcessors(), "Features" in cpu && "asimddp" !in cpu)
        }
    }
}

/**
 * Offline-Spracheingabe in der Sprache der App mit transcribe.cpp und einem wählbaren [SpeechModel].
 * Das Modell wird beim ersten Gebrauch geladen und per SHA-256 geprüft.
 */
object Voice {
    const val RATE = 16_000 // Whisper erwartet 16 kHz mono float
    // shortcut: erst aufnehmen, dann erkennen (kein Live-Text), max. 120 s; für Live-Anzeige transcribe_stream_begin nutzen
    private const val MAX_SECONDS = 120

    /** Statuszeile für die UI; null = bereit. */
    var status by mutableStateOf<String?>(null)
    var recording by mutableStateOf(false)
    /** Erkannter Text, bis der Chat ihn ins Eingabefeld übernimmt (auch nach einem Tabwechsel). */
    var text by mutableStateOf("")
    @Volatile private var cancel = false
    private var session = 0L
    private var loaded = false
    private var opened: SpeechModel? = null // Modell der offenen [session]
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    private external fun nativeInit(libDir: String)
    private external fun nativeOpen(path: String): Long
    private external fun nativeClose(session: Long)
    private external fun nativeRun(session: Long, pcm: FloatArray, language: String): ByteArray

    fun model(ctx: Context): SpeechModel =
        Agent.prefs(ctx).getString("speech_model", null).let { name -> SpeechModel.entries.find { it.name == name } } ?: SpeechModel.BASE

    fun select(ctx: Context, m: SpeechModel) = Agent.prefs(ctx).edit().putString("speech_model", m.name).apply()

    /** Erster Tipp: aufnehmen. Zweiter Tipp: stoppen, der erkannte Text landet in [text]. Während eines Modell-Downloads: abbrechen. */
    fun toggle(ctx: Context) {
        if (recording) { recording = false; return }
        if (status != null) { cancelDownload(); return } // lädt oder erkennt gerade
        val app = ctx.applicationContext
        status = tr("Bitte warten…", "Please wait…") // sofort setzen: sperrt zweiten Tipp während Verbindungsaufbau
        WorkService.begin(app)
        scope.launch {
            try {
                val model = model(app)
                if (withContext(Dispatchers.IO) { ensureModel(app, model, tr(" – zum Abbrechen erneut tippen", " – tap again to cancel")) }) {
                    // Der Download dauert Minuten: nicht ungefragt aufnehmen
                    Toast.makeText(app, tr("Sprachmodell geladen. Tippe zum Diktieren auf das Mikrofon.", "Speech model downloaded. Tap the microphone to dictate."), Toast.LENGTH_LONG).show()
                    return@launch
                }
                recording = true
                status = tr("Aufnahme läuft – zum Beenden erneut tippen", "Recording – tap again to finish")
                val pcm = withContext(Dispatchers.IO) { record() }
                if (pcm.size < RATE / 2) return@launch // unter 0,5 s: versehentlich getippt
                // Anruf oder Mikrofonsperre: Android liefert lauter Nullen statt eines Fehlers
                if (pcm.all { it == 0f }) throw IOException(tr("Mikrofon ist gesperrt oder wird von einer anderen App benutzt", "The microphone is blocked or in use by another app"))
                status = tr("Erkenne Sprache…", "Recognizing speech…")
                val heard = withContext(Dispatchers.Default) { recognize(app, model, pcm) }
                text = "$text $heard".trim()
            } catch (e: Exception) {
                Toast.makeText(app, tr("Spracheingabe: ${e.message}", "Voice input: ${e.message}"), Toast.LENGTH_LONG).show()
            } finally {
                recording = false
                status = null
                WorkService.end()
            }
        }
    }

    fun cancelDownload() { cancel = true }

    /** Vor jedem nativen Aufruf, auch für [Tts]. Erst dann: Wer nie spricht, lädt die Bibliothek nicht. */
    @Synchronized
    fun loadNative(ctx: Context) {
        if (loaded) return
        System.loadLibrary("planer_voice")
        nativeInit(ctx.applicationInfo.nativeLibraryDir)
        loaded = true
    }

    /** Lädt [model] in den Speicher, wenn es nicht schon dort ist. */
    private fun open(ctx: Context, model: SpeechModel) {
        loadNative(ctx)
        if (opened != model) {
            if (session != 0L) nativeClose(session) // vor dem Öffnen: nie zwei Modelle gleichzeitig im Speicher
            session = 0L
            opened = null
            session = nativeOpen(model.path(ctx).path)
            opened = model
        }
    }

    /** Ohne [pcm]: nur vorbereiten, damit der erste Satz nicht aufs Laden wartet. */
    @Synchronized
    fun recognize(ctx: Context, model: SpeechModel, pcm: FloatArray): String {
        open(ctx, model)
        if (pcm.isEmpty()) return ""
        // Deutsch: Whisper wählt zwischen beiden, englische Sätze kommen dort vor. Parakeet erkennt die Sprache immer selbst
        return String(nativeRun(session, pcm, tr("de,en", "en")), Charsets.UTF_8).trim()
    }

    /** true, wenn das Modell erst geladen werden musste. [hint] steht hinter dem Fortschritt in [status]. */
    fun ensureModel(ctx: Context, model: ModelFile, hint: String): Boolean {
        ctx.noBackupFilesDir.listFiles { f -> f.name.endsWith(".part") }?.forEach { it.delete() } // Reste abgebrochener Downloads
        val f = model.path(ctx)
        if (f.exists()) return false
        val tmp = File(f.path + ".part")
        try { download(model, tmp, hint) } catch (e: Exception) { tmp.delete(); throw e } // bis zu 500 MB nicht liegen lassen
        if (!tmp.renameTo(f)) throw IOException(tr("Modell konnte nicht gespeichert werden", "The model could not be saved"))
        return true
    }

    private fun download(model: ModelFile, tmp: File, hint: String) {
        val c = URL(model.url).openConnection() as HttpURLConnection
        c.connectTimeout = 20_000
        c.readTimeout = 60_000
        if (c.responseCode != 200) throw IOException(tr("Modell-Download: HTTP ${c.responseCode}", "Model download: HTTP ${c.responseCode}"))
        val total = c.contentLengthLong.coerceAtLeast(1)
        val md = MessageDigest.getInstance("SHA-256")
        var done = 0L
        cancel = false // ein Doppeltipp beim Start zählt nicht
        c.inputStream.use { input ->
            tmp.outputStream().use { out ->
                val buf = ByteArray(64 * 1024)
                while (true) {
                    // unterbrochen: aufgelegt, noch bevor der Download begann
                    if (cancel || Thread.interrupted()) { c.disconnect(); throw IOException(tr("Download abgebrochen", "Download cancelled")) }
                    val r = input.read(buf)
                    if (r < 0) break
                    out.write(buf, 0, r)
                    md.update(buf, 0, r)
                    done += r
                    status = tr("Lade ${model.title} (${total / 1_000_000} MB) … ${done * 100 / total} %$hint", "Downloading ${model.title} (${total / 1_000_000} MB) … ${done * 100 / total}%$hint")
                }
            }
        }
        // Prüfsumme schützt den nativen Parser vor manipulierten oder abgeschnittenen Dateien
        if (hex(md.digest()) != model.sha256) throw IOException(tr("Modell beschädigt (Prüfsumme), bitte erneut versuchen", "Model damaged (checksum), please try again"))
    }

    private fun record(): FloatArray {
        val out = FloatArray(RATE * MAX_SECONDS)
        var n = 0
        mic(RATE / 10) { block ->
            val fits = minOf(block.size, out.size - n)
            block.copyInto(out, n, 0, fits)
            n += fits
            recording && n < out.size
        }
        return out.copyOf(n)
    }

    /** Nimmt auf und gibt [onBlock] Stücke von [size] Werten, bis es false liefert. */
    @SuppressLint("MissingPermission") // Berechtigung fragt die UI vorher ab
    fun mic(size: Int, onBlock: (FloatArray) -> Boolean) {
        val min = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT)
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_FLOAT, maxOf(min, RATE * 4),
        )
        if (rec.state != AudioRecord.STATE_INITIALIZED) { rec.release(); throw IOException(tr("Mikrofon nicht verfügbar", "Microphone not available")) }
        rec.startRecording()
        try {
            do {
                val block = FloatArray(size)
                val r = rec.read(block, 0, size, AudioRecord.READ_BLOCKING)
                if (r < 0) throw IOException(tr("Aufnahmefehler $r", "Recording error $r"))
            } while (onBlock(block))
        } finally {
            rec.stop()
            rec.release()
        }
    }
}

fun hex(bytes: ByteArray) = bytes.joinToString("") { "%02x".format(it) }
