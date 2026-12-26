package app.planer

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.os.SystemClock
import android.widget.Toast
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/** Stimme der KI im Telefonat. [sample] ist eine kurze Aufnahme in assets/voices, deren Klang Articulino übernimmt. Die Konstanten stehen in den Einstellungen: nicht umbenennen. */
enum class CallVoice(private val de: String, private val en: String, private val noteDe: String, private val noteEn: String, val sample: String) {
    FRAU("Frau", "Woman", "Hell und freundlich", "Bright and friendly", "hell1"),
    MANN("Mann", "Man", "Tief und lebhaft", "Deep and lively", "butter");

    val title get() = tr(de, en)
    val note get() = tr(noteDe, noteEn)
}

/** Womit die KI spricht. Die Konstanten stehen in den Einstellungen: nicht umbenennen. */
enum class CallEngine(private val de: String, private val en: String, private val noteDe: String, private val noteEn: String) {
    TELLDAY("Tellday", "Tellday", "Klingt am natürlichsten, einmalig 137 MB", "Sounds most natural, 137 MB once"),
    ANDROID("Android", "Android", "Die Sprachausgabe deines Handys, ohne Download", "Your phone's text-to-speech, no download");

    val title get() = tr(de, en)
    val note get() = tr(noteDe, noteEn)
}

/** Sprachausgabe auf dem Handy mit articulino.cpp, auf Wunsch mit der von Android ([AndroidTts]). */
object Tts : ModelFile {
    const val RATE = 24_000
    override val title get() = tr("Stimme", "voice")
    override val file = "articulino-q8_0.gguf"
    override val url = "https://huggingface.co/eigenhand/Articulino-DE-EN-Realtime-Stream-TTS-GGUF/resolve/db0bf1bf0d61405c137a04f77b6ec813904ae722/$file"
    override val sizeMb = 137
    override val sha256 = "443dd67b08a6165e6e881432acae9e241e4662e8c00f464204b17260b9b2828b"
    private var handle = 0L

    private external fun nativeOpen(path: String, threads: Int): Long
    private external fun nativeClose(handle: Long)
    private external fun nativeVoice(handle: Long, pcm: FloatArray, rate: Int)
    private external fun nativeSay(handle: Long, utf8: ByteArray, english: Boolean): FloatArray

    /** Eine Persönlichkeit als Mann oder Frau bringt ihre Stimme mit, sonst zählt die Wahl des Nutzers. */
    fun voice(ctx: Context): CallVoice = Agent.persona.voice ?: Agent.prefs(ctx).getString("call_voice", null).let { name -> CallVoice.entries.find { it.name == name } } ?: CallVoice.FRAU
    fun choose(ctx: Context, v: CallVoice) = Agent.prefs(ctx).edit().putString("call_voice", v.name).apply()
    fun engine(ctx: Context): CallEngine = Agent.prefs(ctx).getString("call_engine", null).let { name -> CallEngine.entries.find { it.name == name } } ?: CallEngine.TELLDAY
    fun choose(ctx: Context, e: CallEngine) = Agent.prefs(ctx).edit().putString("call_engine", e.name).apply()
    @Volatile private var android = false // womit das laufende Telefonat spricht

    @Synchronized
    fun open(ctx: Context) {
        android = engine(ctx) == CallEngine.ANDROID
        if (android) return AndroidTts.open(ctx, voice(ctx))
        Voice.loadNative(ctx)
        // Nur die schnellen Kerne: Sobald ein Thread auf einem langsamen landet, warten alle auf ihn (gemessen: 6 statt 4 Threads auf 8 Kernen sind 50-mal langsamer)
        if (handle == 0L) handle = nativeOpen(path(ctx).path, (Runtime.getRuntime().availableProcessors() / 2).coerceIn(1, 4))
        val wav = ByteBuffer.wrap(ctx.assets.open("voices/${voice(ctx).sample}.wav").use { it.readBytes() }).order(ByteOrder.LITTLE_ENDIAN)
        nativeVoice(handle, FloatArray((wav.capacity() - 44) / 2) { wav.getShort(44 + 2 * it) / 32768f }, RATE) // 44 Bytes WAV-Kopf, mono, 16 Bit
    }

    @Synchronized
    fun say(text: String): FloatArray = if (android) AndroidTts.say(text) else if (handle == 0L) FloatArray(0) else nativeSay(handle, text.toByteArray(), Language.current == Language.EN)

    /** [text] so, wie die gewählte Stimme ihn braucht. */
    fun prepare(text: String) = if (android) unmarked(text).trim() else speakable(text)

    /** Gibt rund 200 MB Arbeitsspeicher frei. */
    @Synchronized
    fun close() {
        if (handle != 0L) nativeClose(handle)
        handle = 0L
        AndroidTts.close()
    }
}

/**
 * Erkennt an der Lautstärke, wann der Nutzer zu sprechen beginnt und wann er fertig ist. Bekommt Stücke von [BLOCK] Werten.
 * shortcut: unterscheidet nicht zwischen Stimme und anderem Lärm. Bei Musik oder Stimmen im Raum endet der Satz erst durch Antippen; dann Silero VAD einbauen
 */
class Endpointer {
    private val blocks = ArrayDeque<FloatArray>()
    private var noise = 0.01f // Grundrauschen: fällt sofort, steigt langsam (verdoppelt sich in rund 5 Sekunden)
    private var loud = 0
    /** So viele Stücke ist es seit dem letzten Wort still. */
    var quiet = 0
        private set
    var speaking = false
        private set
    /** Nach so vielen stillen Stücken ist der Satz zu Ende. Gilt bis zum nächsten Wort. */
    var pause = PAUSE

    /** true: Der Satz ist zu Ende, [pcm] liefert ihn. */
    fun add(block: FloatArray): Boolean {
        val rms = sqrt(block.fold(0f) { sum, x -> sum + x * x } / block.size)
        noise = if (rms < noise) (noise + rms) / 2 else noise * 1.003f
        val on = rms > maxOf(noise * if (speaking) 2.5f else 4f, 0.004f)
        blocks.add(block)
        if (speaking) {
            quiet = if (on) 0 else quiet + 1
            if (on) pause = PAUSE
        } else {
            loud = if (on) loud + 1 else maxOf(0, loud - 1) // ein einzelnes Klopfen zählt nicht
            if (loud >= START) speaking = true
            else while (blocks.size > BEFORE) blocks.removeFirst()
        }
        return speaking && (quiet >= pause || blocks.size >= LONGEST)
    }

    fun pcm(): FloatArray = FloatArray(blocks.size * BLOCK).also { all -> blocks.forEachIndexed { i, b -> b.copyInto(all, i * BLOCK) } }

    companion object {
        const val BLOCK = Voice.RATE / 50 // 20 ms
        private const val START = 6 // 120 ms laut
        private const val BEFORE = 25 // 0,5 s vor dem Beginn behalten: leise Anlaute
        const val PAUSE = 80 // 1,6 s Stille beenden den Satz
        const val THINKING = 150 // 3 s, wenn er noch unfertig klingt: Der Nutzer überlegt
        private const val LONGEST = 60 * 50 // 60 s
    }
}

/** Wie lange am Mikrofon schon nichts kam, gezählt in Stücken von [Endpointer.BLOCK]. Stummschalten und Aufheben beginnen von vorn, Weggehen und Zurückkommen auch. */
class Silence {
    var blocks = 0
        private set
    private var muted = false
    private var away = false

    /** [away]: Der Nutzer ist gerade in einer anderen App oder sieht ein Video. false: lange genug still, auflegen. */
    fun add(speaking: Boolean, muted: Boolean, away: Boolean = false): Boolean {
        blocks = if (speaking || muted != this.muted || away != this.away) 0 else blocks + 1
        this.muted = muted
        this.away = away
        return blocks < (if (muted || away) 5 * 60 else 60) * (Voice.RATE / Endpointer.BLOCK)
    }
}

private val OPEN_END = ("und oder aber weil dass ob wenn sowie also der den dem des einen einem einer eines meinen meinem meiner deinen für von vom zum zur beim im am ins bis ohne gegen " +
    "äh ähm öh öhm ehm hm hmm and or the for uh").split(" ").toSet()
private val OPEN_END_EN = "and or but because if when while the a an my your our their of into um umm uh uhm er erm hm hmm".split(" ").toSet()

/**
 * Klingt [text] so, als käme noch etwas? Die Satzzeichen setzt die Spracherkennung, oft auch hinter halbe Sätze: Deshalb zählt zuerst das letzte Wort.
 * Wörter wie „an“, „ein“ oder „auf“ fehlen in den Listen, sie beenden ganze Sätze („Was steht morgen an?“), auf Englisch „for“, „so“ oder „that“.
 */
fun unfinished(text: String): Boolean {
    val words = text.split(Regex("""[^\p{L}\d]+""")).filter { it.isNotEmpty() }
    val end = text.trimEnd().lastOrNull() ?: return false
    return words.lastOrNull()?.lowercase() in (if (Language.current == Language.EN) OPEN_END_EN else OPEN_END) || end in ",;:-–…" || end !in ".!?" && words.size >= 4
}

/** Was die KI mit einem Tool-Aufruf gerade tut, zum Ansagen und Anzeigen; null: nicht der Rede wert. Löschen fehlt, weil die KI dafür erst fragen muss. */
fun step(tool: String, args: String): String? {
    val a = runCatching { JSONObject(args) }.getOrNull() ?: JSONObject()
    return when (tool) {
        "web_search" -> tr("Ich schaue im Netz nach", "I'm searching the web") + a.optString("query").trim().take(80).let { if (it.isEmpty()) "." else ": $it." }
        "fetch_url" -> tr("Ich lese eine Seite dazu.", "I'm reading a page about it.")
        "search_food" -> tr("Ich schaue die Nährwerte nach.", "I'm looking up the nutrition values.")
        "create_file" -> tr("Ich schreibe die Datei.", "I'm writing the file.")
        "add_item", "update_item" -> tr("Ich trage das ein.", "I'm adding that now.")
        "list_items" -> if (a.optString("kind") == "calendar") tr("Ich schaue in deinen Kalender.", "I'm checking your calendar.") else tr("Ich schaue in deine Listen.", "I'm checking your lists.")
        else -> null
    }
}

/** Entscheidet, was die App von sich aus sagt, wenn es still bleibt: erst den aktuellen Schritt, sonst ein Lebenszeichen in langsam wachsenden Abständen. */
class Patience {
    private val told = mutableSetOf<String>()
    private var signs = 0

    /** [silent]: Millisekunden seit dem letzten Ton. null: noch abwarten. */
    fun next(silent: Long, step: String?): String? = when {
        silent >= 2_500 && step != null && told.add(step) -> step
        silent >= 8_000 + 2_000 * signs -> SIGNS[signs++ % SIGNS.size]
        else -> null
    }

    companion object {
        val SIGNS get() = listOf(
            tr("Einen Moment, ich überlege noch.", "One moment, I'm still thinking."), tr("Ich bin noch dran.", "I'm still here."), tr("Das dauert noch ein bisschen.", "This will take a little longer."),
            tr("Ich arbeite noch daran.", "I'm still working on it."), tr("Gleich weiß ich mehr.", "I'll know more in a moment."), tr("Danke für deine Geduld, ich mache weiter.", "Thanks for your patience, I'm carrying on."),
        )
    }
}

/** Klingelt oder läuft ein echter Anruf? [before] ist der Modus zu Beginn des Telefonats: Manche App lässt ihren stehen. */
fun phoning(mode: Int, before: Int) = mode != AudioManager.MODE_NORMAL && mode != before

/**
 * Telefonat mit der KI im offenen Chat: zuhören, erkennen, antworten lassen, vorlesen, wieder zuhören. Das Mikrofon ist aus, solange die KI spricht:
 * Sie hörte sich sonst selbst. Alle Funktionen auf dem Main-Thread.
 */
object Call {
    enum class State(private val de: String, private val en: String) {
        LOADING("Bereite vor …", "Getting ready …"), LISTENING("Hört zu", "Listening"), THINKING("Denkt nach …", "Thinking …"), SPEAKING("Spricht", "Speaking");

        val title get() = tr(de, en)
    }

    /** null: kein Telefonat. */
    var state by mutableStateOf<State?>(null)
        private set
    var muted by mutableStateOf(false)
    /** Zuletzt Gesagtes: vom Nutzer und von der KI. */
    var heard by mutableStateOf("")
        private set
    var said by mutableStateOf("")
        private set
    /** Was die KI gerade tut, siehe [app.planer.step]. */
    var doing by mutableStateOf<String?>(null)
        private set
    /** Lautstärke am Mikrofon, 0 bis 1. */
    var level by mutableFloatStateOf(0f)
        private set
    /** Beginn des Gesprächs, 0: noch nicht. */
    var since by mutableLongStateOf(0L)
        private set
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var job: Job? = null
    private var speech: Job? = null // laufende Antwort
    private var chat: Chat? = null
    @Volatile private var turn = 0 // was eine ältere Antwort noch schickt, zählt nicht mehr
    @Volatile private var soundUntil = 0L // bis dahin ist noch etwas zu hören
    @Volatile private var quick = true
    @Volatile private var finished = false // Antippen beim Sprechen: Satz zu Ende
    @Volatile private var shared = false // eine andere App spielt gerade Ton, z. B. ein Video

    private fun needed(ctx: Context): List<ModelFile> = listOfNotNull(Voice.model(ctx), Tts.takeIf { it.engine(ctx) == CallEngine.TELLDAY })

    /** Was vor dem ersten Telefonat noch zu laden ist. */
    fun missing(ctx: Context): List<ModelFile> = needed(ctx).filterNot { it.path(ctx).exists() }

    /** Modell fürs Telefonieren in [chat]; das eigene nur, solange es seine Schnittstelle noch gibt. */
    fun model(chat: Chat): Model? = Agent.callModel?.takeIf { Agent.provider(it) != null } ?: chat.model

    fun start(ctx: Context, chat: Chat) {
        if (job?.isCompleted == false || Voice.status != null || chat.busy) return
        val app = ctx.applicationContext
        this.chat = chat
        muted = false; heard = ""; said = ""; since = 0; shared = false
        state = State.LOADING
        Voice.status = State.LOADING.title // sperrt das Diktat
        if (missing(app).isEmpty()) WorkService.beginCall(app) else WorkService.begin(app) // jetzt, solange die App zu sehen ist: Später verbietet Android das Mikrofon im Hintergrund
        val audio = app.getSystemService(AudioManager::class.java)
        // Hält Musik an. Startet der Nutzer danach selbst ein Video, läuft beides nebeneinander
        val focus = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT).setAudioAttributes(SOUND)
            .setOnAudioFocusChangeListener { shared = it == AudioManager.AUDIOFOCUS_LOSS || it == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT }.build()
        var phone: Job? = null
        job = scope.launch {
            try {
                val model = Voice.model(app)
                val loaded = runInterruptible(Dispatchers.IO) { needed(app).count { Voice.ensureModel(app, it, "") } } // so endet auch ein Download, der beim Auflegen erst Verbindung aufnimmt
                if (loaded > 0) {
                    // Der Download dauert Minuten: nicht ungefragt zuhören
                    Toast.makeText(app, tr("Alles geladen. Tippe noch einmal auf den Hörer, um zu telefonieren.", "Everything is downloaded. Tap the phone icon again to start the call."), Toast.LENGTH_LONG).show()
                    return@launch
                }
                withContext(Dispatchers.Default) { Tts.open(app); Voice.recognize(app, model, FloatArray(0)) }
                if (audio.requestAudioFocus(focus) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) throw IOException(tr("Ein anderer Anruf läuft", "Another call is in progress"))
                // Den Ton nimmt uns auch ein Video weg, einen echten Anruf verrät nur der Modus: dann auflegen
                val before = audio.mode
                phone = launch { while (!phoning(audio.mode, before)) delay(300); hangUp() }
                chat.changes.clear()
                since = System.currentTimeMillis()
                while (true) {
                    val (pcm, guess) = listen(app, model) ?: break
                    state = State.THINKING
                    var failed: Exception? = null
                    val answering = launch {
                        try {
                            val text = guess?.await() ?: withContext(Dispatchers.Default) { recognize(app, model, pcm) }
                            if (text.any(Char::isLetterOrDigit)) answer(app, chat, text) // sonst war es nur ein Geräusch
                        } catch (e: CancellationException) {
                            throw e
                        } catch (e: Exception) {
                            failed = e // hier geworfen, landete es nicht im catch unten, sondern beendete die App
                        }
                    }
                    speech = answering // vor dem Warten merken, damit Antippen sie findet
                    answering.join()
                    failed?.let { throw it }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                if (isActive) Toast.makeText(app, tr("Telefonat beendet: ${e.message}", "Call ended: ${e.message}"), Toast.LENGTH_LONG).show()
            } finally {
                phone?.cancel()
                audio.abandonAudioFocusRequest(focus)
                state = null
                // Erst danach ist das Telefonat vorbei: Sonst schlösse es womöglich die Stimme des nächsten
                withContext(NonCancellable + Dispatchers.Default) { Tts.close() }
                Voice.status = null
                WorkService.endCall()
            }
        }
    }

    /** Was die KI gerade noch erledigt, macht sie im Chat fertig. */
    fun hangUp() {
        if (state == null) return
        state = null // gleich weg, auch wenn die Erkennung noch einen Moment rechnet
        turn++
        Voice.cancelDownload()
        job?.cancel()
    }

    /** Antippen: Beim Zuhören ist der Satz fertig, beim Nachdenken bricht die KI ab, beim Sprechen verstummt sie. */
    fun tap() {
        when (state) {
            State.LISTENING -> finished = true
            State.THINKING -> { chat?.stop(); speech?.cancel() }
            State.SPEAKING -> speech?.cancel()
            else -> {}
        }
    }

    /** Merkt sich, ob das schnell genug geht, um es schon in jeder Sprechpause zu tun. */
    private fun recognize(app: Context, model: SpeechModel, pcm: FloatArray): String {
        val start = now()
        return Voice.recognize(app, model, pcm).also { quick = now() - start < maxOf(2_500, pcm.size * 500L / Voice.RATE) } // oder halb so lange wie das Gesagte
    }

    /**
     * Der nächste Satz des Nutzers und, wenn er schon in der Pause erkannt wurde, sein Text; null, wenn der Nutzer lange nichts sagt.
     * In jeder Pause wird erkannt, was bisher gesagt ist: Klingt es unfertig, bekommt der Nutzer mehr Zeit zum Überlegen.
     */
    @OptIn(ExperimentalCoroutinesApi::class) // getCompleted
    private suspend fun listen(app: Context, model: SpeechModel): Pair<FloatArray, Deferred<String>?>? {
        state = State.LISTENING
        finished = false
        return withContext(Dispatchers.IO) {
            var ear = Endpointer()
            val silence = Silence()
            var sound = false
            var sentence: FloatArray? = null
            var guess: Deferred<String>? = null
            var last: Deferred<String>? = null // auch eine überholte: Es läuft nie mehr als eine
            Voice.mic(Endpointer.BLOCK) { block ->
                val peak = block.maxOf { kotlin.math.abs(it) }
                val off = muted // einmal je Stück gelesen: Der Knopf wird auf einem anderen Thread gedrückt
                level = if (off) 0f else maxOf(minOf(1f, peak * 3), level * 0.9f)
                sound = sound || peak > 0f
                if (off) ear = Endpointer()
                else if (ear.add(block) || finished && ear.speaking) sentence = ear.pcm()
                else if (ear.quiet == 0) guess = null
                else if (ear.quiet == GUESS && quick && last?.isCompleted != false) {
                    val soFar = ear.pcm()
                    guess = this@Call.scope.async(Dispatchers.Default) { recognize(app, model, soFar) }.also { last = it }
                    ear.pause = Endpointer.THINKING
                } else guess?.let { if (it.isCompleted && it.getCompletionExceptionOrNull() == null && !unfinished(it.getCompleted())) ear.pause = Endpointer.PAUSE }
                if (!ear.speaking) finished = false // vor dem ersten Wort angetippt: Der Satz endete sonst, sobald er beginnt
                val waiting = silence.add(ear.speaking, off, shared || !MainActivity.visible)
                // Mikrofonsperre: Android liefert lauter Nullen statt eines Fehlers
                if (!sound && !off && silence.blocks > 3 * SECOND) throw IOException(tr("Mikrofon ist gesperrt oder wird von einer anderen App benutzt", "The microphone is blocked or in use by another app"))
                isActive && sentence == null && waiting
            }
            level = 0f
            sentence?.let { it to guess }
        }
    }

    /** Schickt [text] an die KI und liest die Antwort satzweise vor, sobald der erste Satz da ist. */
    private suspend fun answer(app: Context, chat: Chat, text: String) {
        while (chat.busy) { chat.stop(); delay(20) } // eine abgewürgte Antwort schreibt noch
        val mine = ++turn
        heard = text
        said = ""
        val sentences = Sentences()
        val queue = Channel<String>(Channel.UNLIMITED)
        doing = null
        soundUntil = now()
        val reply = chat.send(app, text, live = Live(model(chat), Agent.callEffort, { tool, args -> if (turn == mine) step(tool, args)?.let { doing = it } }) { piece ->
            if (turn == mine) said += piece
            sentences.add(piece).forEach { queue.trySend(it) }
        })
        reply.invokeOnCompletion {
            // Der Grund steht im Bild und im Chat
            chat.error?.let { e -> if (turn == mine) said = (said.trim() + "\n" + e).trim(); queue.trySend(tr("Das hat leider nicht geklappt.", "Sorry, that didn't work.")) }
            queue.close()
        }
        coroutineScope {
            val company = launch {
                val patience = Patience()
                while (!reply.isCompleted) {
                    val silent = now() - soundUntil
                    state = if (silent < 0) State.SPEAKING else State.THINKING
                    patience.next(silent, doing)?.let { queue.trySend(it); soundUntil = now() }
                    delay(200)
                }
            }
            speak(app, queue)
            company.cancel()
        }
    }

    private fun now() = SystemClock.elapsedRealtime()

    /** Rechnet einen Satz voraus, während der vorige läuft. */
    private suspend fun speak(app: Context, sentences: Channel<String>) = withContext(Dispatchers.IO) {
        val sounds = Channel<FloatArray>(1)
        launch(Dispatchers.Default) {
            for (s in sentences) Tts.prepare(s).takeIf { it.any(Char::isLetterOrDigit) }?.let {
                sounds.send(Tts.say(it))
                ensureActive() // nach dem Unterbrechen nicht noch den Rest ausrechnen
            }
            sounds.close()
        }
        val size = maxOf(AudioTrack.getMinBufferSize(Tts.RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT), Tts.RATE * 4 / 5) // 0,2 s
        val track = AudioTrack.Builder().setAudioAttributes(SOUND).setBufferSizeInBytes(size)
            .setAudioFormat(AudioFormat.Builder().setSampleRate(Tts.RATE).setEncoding(AudioFormat.ENCODING_PCM_FLOAT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build()).build()
        val audio = app.getSystemService(AudioManager::class.java)
        val quieter = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK).setAudioAttributes(SOUND).build()
        var lowered = false
        try {
            var written = 0
            // In kleinen Stücken, damit Antippen sofort wirkt
            suspend fun play(pcm: FloatArray) {
                for (i in pcm.indices step STEP) {
                    if (!isActive) return
                    track.write(pcm, i, minOf(STEP, pcm.size - i), AudioTrack.WRITE_BLOCKING)
                }
            }
            for (pcm in sounds) {
                if (shared && !lowered) { lowered = true; audio.requestAudioFocus(quieter) } // das Video wird leiser, solange die KI spricht
                if (written == 0) track.play()
                soundUntil = maxOf(now(), soundUntil) + pcm.size * 1000L / Tts.RATE
                this@Call.state = State.SPEAKING
                play(pcm)
                written += pcm.size
            }
            if (written > 0) {
                play(FloatArray(size / 4 + STEP)) // Stille schiebt den Rest aus dem Puffer
                var left = 100 // höchstens 2 s, falls das Gerät seinen Stand nicht meldet
                while (track.playbackHeadPosition < written && left-- > 0) delay(20)
                delay(150) // bis der Lautsprecher still ist: Das Mikrofon hörte sonst noch das Ende
            }
        } finally {
            track.pause() // verstummt sofort, stop() spielte den Puffer noch zu Ende
            track.release()
            if (lowered) audio.abandonAudioFocusRequest(quieter)
        }
    }

    private const val GUESS = Endpointer.PAUSE * 4 / 10 // nach 0,64 s Stille erkennen, was bisher gesagt ist
    private const val SECOND = Voice.RATE / Endpointer.BLOCK
    private const val STEP = Tts.RATE / 20 // 50 ms
    private val SOUND = AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build()
}
