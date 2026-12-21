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
import org.json.JSONObject
import java.io.File
import java.time.LocalDate
import java.time.LocalDateTime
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
    Store.onChange = { Notify.sync(app) }
    Notify.sync(app) // "Beenden erzwingen" löscht alle Alarme; beim nächsten Start neu planen
}

object Notify {
    private const val CHANNEL = "planer"
    private const val MAX_ALARMS = 100 // Android erlaubt 500 je App und wirft danach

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

    /** Zeitpunkt der Erinnerung in Epoch-Millis, null ohne Erinnerung. */
    private fun remindAt(e: JSONObject): Long? =
        if (e.has("remind_min")) eventMillis(e)?.minus(e.optInt("remind_min") * 60_000L) else null

    fun remind(ctx: Context, e: JSONObject) {
        val start = LocalDateTime.parse(e.getString("start"))
        val pattern = if (start.toLocalDate() == LocalDate.now()) "'Termin um' HH:mm" else "'Termin am' EEEE, d. MMMM 'um' HH:mm"
        show(ctx, e.optString("title"), start.format(DateTimeFormatter.ofPattern(pattern, Locale.GERMAN)), id = e.getInt("id"))
    }

    /**
     * Nach einem Neustart: Erinnerungen nachholen, die fällig wurden, während das Gerät aus war.
     * shortcut: zeigt auch schon gezeigte erneut, solange der Termin bevorsteht; stört das, gezeigte IDs merken
     */
    fun catchUp(ctx: Context) {
        val now = System.currentTimeMillis()
        Store.list("calendar").filter { (remindAt(it) ?: now) < now && eventMillis(it)!! > now }.forEach { remind(ctx, it) }
    }

    /**
     * Plant für die nächsten [MAX_ALARMS] Termine mit remind_min einen Alarm. Gleiche Termin-ID ersetzt den alten Alarm.
     * Jeder Alarm ruft über initApp wieder sync auf, spätere Termine rücken so nach.
     */
    fun sync(ctx: Context) {
        val am = ctx.getSystemService(AlarmManager::class.java)
        val now = System.currentTimeMillis()
        val next = Store.list("calendar").mapNotNull { e -> remindAt(e)?.let { it to e } }
            .filter { it.first >= now }.sortedBy { it.first }.take(MAX_ALARMS)
        for ((t, e) in next) {
            val pi = PendingIntent.getBroadcast(
                ctx, e.getInt("id"),
                Intent(ctx, AlarmReceiver::class.java).putExtra("id", e.getInt("id")),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
            )
            try {
                am.setExactAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, t, pi)
            } catch (_: SecurityException) {
                am.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, t, pi)
            }
        }
    }
}

/**
 * Läuft, solange die KI arbeitet oder ein Diktat (samt Modell-Download) läuft. Ohne Vordergrunddienst friert Android
 * die App kurz nach dem Verlassen ein und trennt ihre Verbindungen. [begin] und [end] nur auf dem Main-Thread.
 */
class WorkService : Service() {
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
        if (running == 0) finish() // war schon fertig, bevor der Dienst lief
        return START_NOT_STICKY
    }

    /** Android 15 erlaubt höchstens 6 Stunden am Tag im Hintergrund und beendet sonst die App. */
    override fun onTimeout(startId: Int, fgsType: Int) = finish()

    private fun finish() {
        instance = null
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

class AlarmReceiver : BroadcastReceiver() {
    override fun onReceive(ctx: Context, intent: Intent) {
        initApp(ctx)
        if (intent.action == Intent.ACTION_BOOT_COMPLETED) Notify.catchUp(ctx)
        if (intent.action != null) return // Neustart oder neue Zeitzone: initApp hat schon neu geplant
        val id = intent.getIntExtra("id", -1)
        // Gelöschte oder längst vergangene Termine: veralteter Alarm, ignorieren
        val e = Store.list("calendar").find { it.optInt("id") == id && it.has("remind_min") } ?: return
        if (System.currentTimeMillis() > (eventMillis(e) ?: return) + 3_600_000) return
        Notify.remind(ctx, e)
    }
}
