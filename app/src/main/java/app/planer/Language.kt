package app.planer

import android.content.Context
import android.content.res.Resources
import java.time.format.DateTimeFormatter
import java.util.Locale

/** Sprache der ganzen App (⚙ → Sprache): Oberfläche, KI, Spracheingabe und Stimme. Die Konstanten stehen in den Einstellungen: nicht umbenennen. */
enum class Language(val title: String, val locale: Locale) {
    DE("Deutsch", Locale.GERMAN),
    EN("English", Locale.UK); // UK: Woche ab Montag und Tag vor Monat, wie im Kalender der App

    companion object {
        @Volatile var current = DE
            private set

        /** Ohne eigene Wahl zählt die Sprache des Handys: die erste, die die App kann, sonst Englisch. */
        fun load(ctx: Context) {
            val saved = Agent.prefs(ctx).getString("language", null)
            val phone = Resources.getSystem().configuration.locales
            current = entries.find { it.name == saved }
                ?: (0 until phone.size()).firstNotNullOfOrNull { i -> entries.find { it.locale.language == phone[i].language } } ?: EN
        }

        /** Was schon auf dem Bildschirm steht, muss danach neu gezeichnet werden. */
        fun choose(ctx: Context, l: Language) {
            Agent.prefs(ctx).edit().putString("language", l.name).apply()
            current = l
            TodayWidget.update(ctx)
        }
    }
}

/** Text in der Sprache der App. Nicht in Konstanten ablegen, sie behielten die Sprache vom Start. */
fun tr(de: String, en: String) = if (Language.current == Language.EN) en else de

/** Datumsformat in der Sprache der App. */
fun dateFormat(de: String, en: String = de): DateTimeFormatter = DateTimeFormatter.ofPattern(tr(de, en), Language.current.locale)
