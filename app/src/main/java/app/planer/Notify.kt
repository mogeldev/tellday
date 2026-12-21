package app.planer

import android.app.AlarmManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import org.json.JSONObject
import java.io.File

/** Einmal pro Prozess: Daten laden, Erinnerungen bei jeder Änderung neu planen. */
fun initApp(ctx: Context) {
    val app = ctx.applicationContext
    // Alte Version legte das Sprachmodell in filesDir ab: 85 MB sprengen Androids Backup-Grenze (25 MB), dann wird nichts gesichert
    val oldModel = File(app.filesDir, SpeechModel.BASE.file)
    if (oldModel.exists()) oldModel.renameTo(File(app.noBackupFilesDir, SpeechModel.BASE.file))
    File(oldModel.path + ".part").delete()
    Store.load(app.getDatabasePath("planer.db"))
    Agent.loadProviders(app) // vor den Chats: ältere Chats übernehmen das zuletzt gewählte Modell
    Agent.load(app.filesDir)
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

    fun remind(ctx: Context, e: JSONObject) =
        show(ctx, e.optString("title"), "Termin um " + e.getString("start").substringAfter('T'), id = e.getInt("id"))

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
