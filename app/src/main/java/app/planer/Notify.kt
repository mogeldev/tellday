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
import android.content.pm.ServiceInfo
import android.graphics.drawable.Icon
import android.os.Build
import android.os.PowerManager
import org.json.JSONObject
import java.time.Instant
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.ZoneId

/** Einmal pro Prozess: Daten laden, Erinnerungen bei jeder Änderung neu planen. */
fun initApp(ctx: Context) {
    val app = ctx.applicationContext
    Language.load(app) // zuerst: Der Store benennt neue Listen, der Rest zeigt Texte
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
    /** Knöpfe in Erinnerungen, [AlarmReceiver] führt sie aus. */
    const val DONE = "app.planer.DONE"
    const val SNOOZE = "app.planer.SNOOZE"
    private val LATER get() = SNOOZE to tr("In 1 Stunde nochmal", "Again in 1 hour")

    /** [buttons]: Aktion und Beschriftung, sie gelten für den Eintrag [id]. */
    fun show(ctx: Context, title: String, text: String, tap: Intent? = null, id: Int = System.currentTimeMillis().toInt(), buttons: List<Pair<String, String>> = emptyList()) {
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
                .apply {
                    for ((action, label) in buttons) {
                        val press = PendingIntent.getBroadcast(ctx, id, Intent(ctx, AlarmReceiver::class.java).setAction(action).putExtra("id", id), PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
                        addAction(Notification.Action.Builder(null as Icon?, label, press).build())
                    }
                }
                .build(),
        )
    }

    fun remind(ctx: Context, e: JSONObject, start: LocalDateTime) {
        val format = if (start.toLocalDate() == LocalDate.now()) dateFormat("'Termin um' HH:mm", "'Event at' HH:mm") else dateFormat("'Termin am' EEEE, d. MMMM 'um' HH:mm", "'Event on' EEEE, d MMMM 'at' HH:mm")
        // Nur wenn der Termin dann noch bevorsteht
        val buttons = if (start > LocalDateTime.now().plusHours(1)) listOf(LATER) else emptyList()
        show(ctx, e.getString("title"), start.format(format), id = e.getInt("id"), buttons = buttons)
    }

    /** Ein Knopf in der Erinnerung an den Eintrag [id]. Gibt es ihn nicht mehr, verschwindet nur die Benachrichtigung. */
    fun pressed(ctx: Context, action: String, id: Int) {
        ctx.getSystemService(NotificationManager::class.java).cancel(id)
        if (action == DONE) Store.update("tasks", id, JSONObject().put("done", true))
        else {
            val kind = listOf("tasks", "calendar").find { k -> Store.list(k).any { it.getInt("id") == id } } ?: return
            Store.update(kind, id, JSONObject().put("snoozed", LocalDateTime.now().plusHours(1).withNano(0).toString()))
        }
    }

    /** Wann der Eintrag nach „In 1 Stunde nochmal“ wieder erinnert. */
    private fun snoozed(e: JSONObject): Long? = if (e.has("snoozed")) millis(LocalDateTime.parse(e.getString("snoozed"))) else null

    /** Der Termin, dessen Erinnerung verschoben wurde: der letzte, der eine Stunde vorher schon gemeldet war. null: inzwischen verlegt oder vorbei. */
    private fun snoozedStart(e: JSONObject): LocalDateTime? {
        val at = LocalDateTime.parse(e.getString("snoozed"))
        val reported = at.minusHours(1).plusMinutes(e.optLong("remind_min"))
        return occurrences(e, at.toLocalDate()).takeWhile { it <= reported }.lastOrNull { it > at && it > LocalDateTime.now().minusHours(1) }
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
            if (snoozed(e)?.let { it in since + 1..now } == true) snoozedStart(e)?.let { remind(ctx, e, it) }
        }
        val (done, open) = Store.list("tasks").partition { it.optBoolean("done") }
        val tasks = open.flatMap { t -> listOfNotNull(if (t.has("remind_at")) millis(LocalDateTime.parse(t.getString("remind_at"))) else null, snoozed(t)).map { it to t } }
        // In der App abgehakt oder verschoben: Die alte Erinnerung ginge sonst noch einmal auf „Erledigt“
        val nm = ctx.getSystemService(NotificationManager::class.java)
        val shown = nm.activeNotifications.map { it.id }.toSet()
        (done + tasks.filter { it.first > now }.map { it.second }).map { it.getInt("id") }.filter { it in shown }.forEach(nm::cancel)
        tasks.filter { it.first in since + 1..now }.forEach { (_, t) -> show(ctx, t.getString("title"), tr("Aufgabe", "Task"), id = t.getInt("id"), buttons = listOf(DONE to tr("Erledigt", "Done"), LATER)) }
        prefs.edit().putLong("reminded_until", now).putString("reminded_zone", zone.id).apply()

        val next = events.mapNotNull { reminders(it, now).firstOrNull()?.first } + (tasks.map { it.first } + events.mapNotNull(::snoozed)).filter { it > now } +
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
        if (intent?.action == HANG_UP) {
            Call.hangUp()
            if (instance == null) stopSelf()
            return START_NOT_STICKY
        }
        getSystemService(NotificationManager::class.java)
            .createNotificationChannel(NotificationChannel("arbeit", tr("Arbeitet im Hintergrund", "Working in the background"), NotificationManager.IMPORTANCE_LOW))
        show()
        instance = this
        awake.acquire(6 * 3_600_000L)
        if (running == 0) finish() // war schon fertig, bevor der Dienst lief
        return START_NOT_STICKY
    }

    /** Meldet den Dienst passend zur Arbeit an: Nur mit dem Typ Mikrofon hört ein Telefonat auch im Hintergrund noch etwas. */
    private fun show() {
        val note = Notification.Builder(this, "arbeit")
            .setContentIntent(PendingIntent.getActivity(this, -1, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE))
        if (calling) {
            note.setSmallIcon(android.R.drawable.ic_menu_call).setContentTitle(tr("Telefonat mit Tellday", "Call with Tellday")).setContentText(tr("Läuft weiter, antippen zum Zurückkehren", "Still running, tap to return"))
                .addAction(Notification.Action.Builder(null as Icon?, tr("Auflegen", "Hang up"), PendingIntent.getService(this, -1, Intent(this, WorkService::class.java).setAction(HANG_UP), PendingIntent.FLAG_IMMUTABLE)).build())
            if (Build.VERSION.SDK_INT >= 31) note.setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE)
            // Android 10 kennt den Typ noch nicht und braucht ihn auch nicht
            val type = if (Build.VERSION.SDK_INT >= 30) ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE else ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            listening = runCatching { startForeground(-1, note.build(), type) }.isSuccess // -1: Termine haben positive IDs
            if (listening) return
        }
        note.setSmallIcon(android.R.drawable.stat_notify_sync).setContentTitle(tr("Tellday arbeitet …", "Tellday is working …")).setContentText(null).setActions()
        startForeground(-1, note.build(), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
    }

    /** Aus der App-Übersicht gewischt: Das Telefonat liefe sonst unsichtbar weiter. */
    override fun onTaskRemoved(rootIntent: Intent?) = Call.hangUp()

    /** Android 15 erlaubt höchstens 6 Stunden am Tag im Hintergrund und beendet sonst die App. */
    override fun onTimeout(startId: Int, fgsType: Int) = finish()

    private fun finish() {
        instance = null
        listening = false
        awake.release()
        stopSelf()
    }

    companion object {
        private const val HANG_UP = "app.planer.HANG_UP"
        private var running = 0
        private var calling = false
        /** Das Mikrofon bleibt auch im Hintergrund an. */
        var listening = false
            private set
        private var instance: WorkService? = null // erst nach startForeground: vorher stoppen ließe die App abstürzen

        fun begin(ctx: Context) {
            // Aus dem Hintergrund verbietet Android den Start: dann wie ohne Dienst weiterarbeiten
            if (running++ == 0) runCatching { ctx.startForegroundService(Intent(ctx, WorkService::class.java)) }
        }

        fun end() {
            if (--running == 0) instance?.finish()
        }

        /** Wie [begin], für ein Telefonat. Der Dienst kann schon laufen und braucht dann den anderen Typ. */
        fun beginCall(ctx: Context) {
            running++
            calling = true
            instance?.show() ?: runCatching { ctx.startForegroundService(Intent(ctx, WorkService::class.java)) }
        }

        /** Endet das Telefonat, arbeitet die KI vielleicht noch weiter: dann ohne Mikrofon. */
        fun endCall() {
            val was = calling
            calling = false
            listening = false
            if (was && running > 1) instance?.let { runCatching { it.show() } }
            end()
        }
    }
}

/** Wecker, Neustart, neue Uhrzeit (auch zurückgestellt, sonst schwiege sync bis zur alten Zeit) oder Zeitzone: [initApp] zeigt Fälliges und plant neu. Dazu die Knöpfe in Erinnerungen. */
class AlarmReceiver : BroadcastReceiver() {
    override fun onReceive(ctx: Context, intent: Intent) {
        initApp(ctx)
        intent.action?.takeIf { it == Notify.DONE || it == Notify.SNOOZE }?.let { Notify.pressed(ctx, it, intent.getIntExtra("id", 0)) }
        TodayWidget.update(ctx)
    }
}
