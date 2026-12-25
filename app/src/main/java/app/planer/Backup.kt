package app.planer

import android.content.Context
import android.net.Uri
import android.provider.DocumentsContract
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.time.LocalDateTime
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream

/**
 * Backup in einer ZIP-Datei: zuerst [HEAD] mit Einträgen und Einstellungen, danach die Chats, so wie sie auf dem Gerät liegen.
 * Ohne API-Keys: Die Datei landet oft in einer Cloud.
 */
object Backup {
    private const val HEAD = "tellday.json"
    private const val VERSION = 1
    /** Einstellungen, die mitkommen (alles Texte). Nicht dabei: Sprache, Sprachmodell (beides hängt vom Handy ab) und der Stand der Erinnerungen. */
    private val SETTINGS = listOf("persona", "last_model", "last_effort", "call_model", "call_effort", "call_voice", "call_engine")
    private val CHAT = Regex("""\d+\.json""") // auch damit kein Name aus dem Ordner hinausführt

    /** Gelesenes, noch nicht übernommenes Backup; die Chats liegen schon in [chats] bereit. */
    class Content(val created: LocalDateTime, val items: JSONArray, val settings: JSONObject, val chats: List<File>)

    fun write(ctx: Context, out: OutputStream) {
        val prefs = Agent.prefs(ctx)
        val settings = JSONObject()
        for (k in SETTINGS) settings.putOpt(k, prefs.getString(k, null))
        settings.put("providers", JSONArray(Agent.providers.map { JSONObject().put("id", it.id).put("name", it.name).put("url", it.url) }))
        val chats = Agent.chats.filter { CHAT.matches(it.id) }
        ZipOutputStream(out).use { zip ->
            zip.putNextEntry(ZipEntry(HEAD))
            zip.write(JSONObject().put("version", VERSION).put("created", LocalDateTime.now().withNano(0).toString()).put("chats", chats.size)
                .put("settings", settings).put("items", Store.export()).toString().toByteArray())
            for (c in chats) {
                zip.putNextEntry(ZipEntry("chats/${c.id}"))
                zip.write(c.bytes())
            }
        }
    }

    /** Speichert nach [uri], das der Nutzer gerade angelegt hat. */
    fun save(ctx: Context, uri: Uri) {
        try {
            write(ctx, ctx.contentResolver.openOutputStream(uri, "wt") ?: throw IOException(tr("Datei lässt sich nicht öffnen", "The file cannot be opened")))
        } catch (e: Exception) {
            runCatching { DocumentsContract.deleteDocument(ctx.contentResolver, uri) } // ein halbes Backup sähe aus wie ein ganzes
            throw e
        }
    }

    /** Liest alles, ändert aber noch nichts. */
    fun read(ctx: Context, input: InputStream): Content = ZipInputStream(input).use { zip ->
        if (zip.nextEntry?.name != HEAD) throw IOException(tr("Das ist kein Backup von Tellday", "This is not a Tellday backup"))
        val head = JSONObject(String(zip.readBytes()))
        if (head.getInt("version") > VERSION) throw IOException(tr("Das Backup stammt aus einer neueren Version. Aktualisiere zuerst Tellday", "The backup comes from a newer version. Update Tellday first"))
        val dir = File(ctx.noBackupFilesDir, "restore") // neben den Chats: Von hier lassen sie sich ohne Kopieren verschieben
        dir.deleteRecursively()
        dir.mkdirs()
        val chats = generateSequence { zip.nextEntry }.map { it.name.removePrefix("chats/") }.filter(CHAT::matches)
            .map { name -> File(dir, name).also { f -> f.outputStream().use(zip::copyTo) } }.toList()
        if (chats.size != head.getInt("chats")) throw IOException(tr("Das Backup ist unvollständig", "The backup is incomplete"))
        Content(LocalDateTime.parse(head.getString("created")), head.getJSONArray("items"), head.getJSONObject("settings"), chats)
    }

    /**
     * Einträge und Einstellungen werden ersetzt, Chats kommen dazu; von einem Chat, den es schon gibt, bleibt der neuere Stand. API-Keys auf dem Gerät bleiben.
     * Liefert, wie viele Einträge unbrauchbar waren. Nur auf dem Main-Thread, dort arbeiten auch die Chats.
     */
    fun restore(ctx: Context, b: Content): Int {
        val known = b.settings.getJSONArray("providers").let { a -> (0 until a.length()).map(a::getJSONObject) }
            .filter { p -> Agent.providers.none { it.id == p.getString("id") } }.map { Provider(it.getString("id"), it.getString("name"), it.getString("url"), "") }
        val skipped = Store.replaceAll(b.items) // bis hierher: Scheitert etwas, ist noch nichts geändert
        Agent.saveProviders(ctx, Agent.providers + known)
        Agent.prefs(ctx).edit().apply { for (k in SETTINGS) if (b.settings.has(k)) putString(k, b.settings.getString(k)) }.apply()
        Agent.loadProviders(ctx)
        b.chats.forEach(Agent::adopt)
        return skipped
    }
}
