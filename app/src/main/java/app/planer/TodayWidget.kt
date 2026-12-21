package app.planer

import android.app.PendingIntent
import android.appwidget.AppWidgetManager
import android.appwidget.AppWidgetProvider
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.res.Configuration
import android.os.Bundle
import android.widget.RemoteViews
import java.time.LocalDate
import java.time.format.DateTimeFormatter
import java.util.Locale

/** Widget für den Startbildschirm: Termine, fällige Aufgaben, Training und offene Einkäufe von heute. Antippen öffnet die App. */
class TodayWidget : AppWidgetProvider() {
    override fun onUpdate(ctx: Context, manager: AppWidgetManager, ids: IntArray) {
        initApp(ctx) // plant auch den Wecker um Mitternacht
        update(ctx)
    }

    override fun onAppWidgetOptionsChanged(ctx: Context, manager: AppWidgetManager, id: Int, options: Bundle) = onUpdate(ctx, manager, intArrayOf(id))

    companion object {
        private fun ids(ctx: Context): IntArray =
            AppWidgetManager.getInstance(ctx)?.getAppWidgetIds(ComponentName(ctx, TodayWidget::class.java)) ?: intArrayOf()

        fun exists(ctx: Context) = ids(ctx).isNotEmpty()

        fun update(ctx: Context) {
            val ids = ids(ctx)
            if (ids.isEmpty()) return
            val manager = AppWidgetManager.getInstance(ctx)
            // Android nennt zwei Höhen: die kleinere gilt im Querformat, die größere im Hochformat
            val portrait = ctx.resources.configuration.orientation != Configuration.ORIENTATION_LANDSCAPE
            val option = if (portrait) AppWidgetManager.OPTION_APPWIDGET_MAX_HEIGHT else AppWidgetManager.OPTION_APPWIDGET_MIN_HEIGHT
            val lines = lines(LocalDate.now(), selectedGroup(ctx, "plans", "plan")?.getInt("id"))
            for (id in ids) {
                val height = manager.getAppWidgetOptions(id).getInt(option, 110)
                manager.updateAppWidget(id, views(ctx, lines, ((height - 52) / 22).coerceAtLeast(1)))
            }
        }

        fun lines(day: LocalDate, plan: Int?): List<String> {
            val exercises = Store.list("fitness").count { it.optInt("plan") == plan && it.getString("day") == Store.DAYS[day.dayOfWeek.value - 1] }
            val shopping = Store.list("shopping").count { !it.optBoolean("done") }
            return agenda(Store.list("calendar"), day, day).map { (t, e) -> "${t.format(DateTimeFormatter.ofPattern("HH:mm"))}  ${e.getString("title")}" } +
                dueTasks(Store.list("tasks"), day).map { "☐  " + it.getString("title") + if (it.getString("due") < day.toString()) " (überfällig)" else "" } +
                listOfNotNull(if (exercises > 0) "Training: ${if (exercises == 1) "eine Übung" else "$exercises Übungen"}" else null, if (shopping > 0) "Einkauf: $shopping offen" else null)
        }

        private fun views(ctx: Context, lines: List<String>, max: Int): RemoteViews {
            val v = RemoteViews(ctx.packageName, R.layout.widget_today)
            v.setTextViewText(R.id.title, LocalDate.now().format(DateTimeFormatter.ofPattern("EEEE, d. MMMM", Locale.GERMAN)))
            v.setOnClickPendingIntent(R.id.root, PendingIntent.getActivity(ctx, -2, Intent(ctx, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE))
            v.removeAllViews(R.id.lines)
            val shown = if (lines.size <= max) lines.ifEmpty { listOf("Heute steht nichts an.") } else lines.take(max - 1) + "+ ${lines.size - max + 1} weitere"
            for (l in shown) v.addView(R.id.lines, RemoteViews(ctx.packageName, R.layout.widget_line).apply { setTextViewText(R.id.line, l) })
            return v
        }
    }
}
