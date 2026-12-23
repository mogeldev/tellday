package app.planer

import android.app.AlarmManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.PowerManager
import org.json.JSONObject
import java.io.File
import java.time.Instant
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale

/** Einmal pro Prozess: Daten laden, Erinnerungen bei jeder Änderung neu planen. */
fun initApp(ctx: Context) {
    val app = ctx.applicationContext
    // Sprachmodell und Chats (Fotos) sprengen Androids Backup-Grenze (25 MB), dann wird gar nichts gesichert.
    // Ältere Versionen legten sie in filesDir ab
    File(app.noBackupFilesDir, "chats").mkdirs()
    val chats = File(app.filesDir, "chats").list().orEmpty().map { "chats/$it" }
    for (name in chats + listOf("chat.json", "chat.json.bak", SpeechModel.BASE.file)) {
        val old = File(app.filesDir, name)
        if (old.exists()) old.renameTo(File(app.noBackupFilesDir, name))
    }
    Store.load(app.getDatabasePath("planer.db"))
    Agent.loadProviders(app) // vor den Chats: ältere Chats übernehmen das zuletzt gewählte Modell
    Agent.load(app.noBackupFilesDir)
    Store.onChange = { kind ->
        if (kind == "calendar" || kind == "tasks") Notify.sync(app, edited = true)
        TodayWidget.update(app)
    }
    Notify.sync(app) // "Beenden erzwingen" löscht alle Alarme; beim nächsten Start neu planen
}

object Notify {
    const val CHANNEL = "planer"

    fun show(ctx: Context, title: String, text: String, tap: Intent? = null, id: Int = System.currentTimeMillis().toInt()) {
        val nm = ctx.getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CHANNEL, "Tellday", NotificationManager.IMPORTANCE_DEFAULT))
        val pi = PendingIntent.getActivity(
            ctx, id, tap ?: Intent(ctx, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        nm.notify(
            id,
            Notification.Builder(ctx, CHANNEL)
                .setSmallIcon(android.R.drawable.ic_popup_reminder)
                .setContentTitle(title)
                .setContentText(text)
                .setStyle(Notification.BigTextStyle().bigText(text))
                .setContentIntent(pi)
                .setAutoCancel(true)
                .build(),
        )
    }

    fun remind(ctx: Context, e: JSONObject, start: LocalDateTime) {
        val pattern = if (start.toLocalDate() == LocalDate.now()) "'Termin um' HH:mm" else "'Termin am' EEEE, d. MMMM 'um' HH:mm"
        show(ctx, e.getString("title"), start.format(DateTimeFormatter.ofPattern(pattern, Locale.GERMAN)), id = e.getInt("id"))
    }

    /** Erinnerungen eines Termins nach [since]: Zeitpunkt in Epoch-Millis und Start des Termins. */
    private fun reminders(e: JSONObject, since: Long): Sequence<Pair<Long, LocalDateTime>> {
        if (!e.has("remind_min")) return emptySequence()
        val lead = e.getLong("remind_min") * 60_000
        val from = LocalDateTime.ofInstant(Instant.ofEpochMilli(since + lead), ZoneId.systemDefault()).toLocalDate()
        return occurrences(e, from).map { millis(it) - lead to it }.filter { it.first > since }
    }

    /**
     * Zeigt alles, was seit dem letzten Aufruf fällig wurde, und stellt einen Wecker für das Nächste. Der ruft wieder hierher.
     * So kommt jede Erinnerung genau einmal, auch wenn das Gerät aus oder die App gestoppt war.
     * [edited]: nach einer Änderung an Einträgen; Erinnerungen, deren Zeitpunkt beim Anlegen schon vorbei war, kommen nicht.
     */
    fun sync(ctx: Context, edited: Boolean = false) = synchronized(Store) {
        val now = System.currentTimeMillis()
        val prefs = Agent.prefs(ctx)
        val zone = ZoneId.systemDefault()
        // Einträge gelten in Ortszeit: Nach einem Zeitzonenwechsel zählt, bis zu welcher Ortszeit schon gemeldet ist
        val old = prefs.getString("reminded_zone", null)?.let(ZoneId::of) ?: zone
        val last = prefs.getLong("reminded_until", now).let { if (old == zone) it else millis(LocalDateTime.ofInstant(Instant.ofEpochMilli(it), old)) }
        val since = if (edited) maxOf(last, now - 60_000) else last
        val events = Store.list("calendar")
        for (e in events) {
            // Termine, die schon über eine Stunde laufen, nicht mehr melden
            val recent = maxOf(since, now - 3_600_000 - e.optLong("remind_min") * 60_000)
            reminders(e, recent).takeWhile { it.first <= now }.forEach { remind(ctx, e, it.second) }
        }
        val tasks = Store.list("tasks").filter { it.has("remind_at") && !it.optBoolean("done") }
            .map { millis(LocalDateTime.parse(it.getString("remind_at"))) to it }
        tasks.filter { it.first in since + 1..now }.forEach { (_, t) -> show(ctx, t.getString("title"), "Aufgabe", id = t.getInt("id")) }
        prefs.edit().putLong("reminded_until", now).putString("reminded_zone", zone.id).apply()

        val next = events.mapNotNull { reminders(it, now).firstOrNull()?.first } + tasks.map { it.first }.filter { it > now } +
            if (TodayWidget.exists(ctx)) listOf(millis(LocalDate.now().plusDays(1).atStartOfDay())) else emptyList() // neuer Tag, neuer Inhalt
        val am = ctx.getSystemService(AlarmManager::class.java)
        val pi = PendingIntent.getBroadcast(ctx, 0, Intent(ctx, AlarmReceiver::class.java), PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val at = next.minOrNull() ?: return@synchronized am.cancel(pi)
        try {
            am.setExactAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, pi)
        } catch (_: SecurityException) {
            am.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, pi)
        }
    }
}

/**
 * Läuft, solange die KI arbeitet oder ein Diktat (samt Modell-Download) läuft. Ohne Vordergrunddienst friert Android
 * die App kurz nach dem Verlassen ein und trennt ihre Verbindungen. [begin] und [end] nur auf dem Main-Thread.
 */
class WorkService : Service() {
    // Bei ausgeschaltetem Bildschirm schliefe der Prozessor sonst mitten in der Arbeit ein. Höchstens so lange wie onTimeout
    private val awake by lazy { getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "tellday:arbeit").apply { setReferenceCounted(false) } }

    override fun onBind(intent: Intent?) = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        getSystemService(NotificationManager::class.java)
            .createNotificationChannel(NotificationChannel("arbeit", "Arbeitet im Hintergrund", NotificationManager.IMPORTANCE_LOW))
        startForeground(
            -1, // Termine haben positive IDs
            Notification.Builder(this, "arbeit")
                .setSmallIcon(android.R.drawable.stat_notify_sync)
                .setContentTitle("Tellday arbeitet …")
                .setContentIntent(PendingIntent.getActivity(this, -1, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE))
                .build(),
        )
        instance = this
        awake.acquire(6 * 3_600_000L)
        if (running == 0) finish() // war schon fertig, bevor der Dienst lief
        return START_NOT_STICKY
    }

    /** Android 15 erlaubt höchstens 6 Stunden am Tag im Hintergrund und beendet sonst die App. */
    override fun onTimeout(startId: Int, fgsType: Int) = finish()

    private fun finish() {
        instance = null
        awake.release()
        stopSelf()
    }

    companion object {
        private var running = 0
        private var instance: WorkService? = null // erst nach startForeground: vorher stoppen ließe die App abstürzen

        fun begin(ctx: Context) {
            // Aus dem Hintergrund verbietet Android den Start: dann wie ohne Dienst weiterarbeiten
            if (running++ == 0) runCatching { ctx.startForegroundService(Intent(ctx, WorkService::class.java)) }
        }

        fun end() {
            if (--running == 0) instance?.finish()
        }
    }
}

/** Wecker, Neustart, neue Uhrzeit (auch zurückgestellt, sonst schwiege sync bis zur alten Zeit) oder Zeitzone: [initApp] zeigt Fälliges und plant neu. */
class AlarmReceiver : BroadcastReceiver() {
    override fun onReceive(ctx: Context, intent: Intent) {
        initApp(ctx)
        TodayWidget.update(ctx)
    }
}
