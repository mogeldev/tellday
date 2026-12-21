# Architektur

Technische Dokumentation für Entwickler: Aufbau des Codes, Datenfluss, Datenhaltung, Benachrichtigungen, Tests und bekannte Grenzen.

## Inhalt

- [Grundsätze](#grundsätze)
- [Bausteine](#bausteine)
- [Datenfluss](#datenfluss)
- [Datenhaltung](#datenhaltung)
- [KI-Agent](#ki-agent)
- [Bilder](#bilder)
- [Spracheingabe](#spracheingabe)
- [Benachrichtigungen und Erinnerungen](#benachrichtigungen-und-erinnerungen)
- [Dateiausgabe](#dateiausgabe)
- [Oberfläche](#oberfläche)
- [Berechtigungen](#berechtigungen)
- [Sicherheit](#sicherheit)
- [Tests](#tests)
- [Build und Abhängigkeiten](#build-und-abhängigkeiten)
- [Bekannte Grenzen (Shortcuts)](#bekannte-grenzen-shortcuts)
- [Erweitern](#erweitern)

---

## Grundsätze

- **Ein Weg für alle Änderungen.** UI und KI-Agent rufen dieselben Funktionen in `Store` auf. Was in der Oberfläche geht, geht auch per Chat und umgekehrt. Validierung und Erinnerungsplanung greifen so immer.
- **Plattform statt Bibliotheken.** Netzwerk (`HttpURLConnection`), JSON (`org.json`), Datenbank (`SQLiteDatabase`), PDF (`PdfDocument`), Alarme (`AlarmManager`), Downloads (`MediaStore`) und Audio (`AudioRecord`) sind Android-Bordmittel. Dazu kommen nur Compose/Material 3, `activity-compose` und für die Spracheingabe die native Engine transcribe.cpp.
- **Wenig Schichten.** Kein ViewModel, kein DI, kein Repository-Interface. Zustand liegt in zwei Singletons (`Store`, `Agent`), die Compose direkt beobachtet.

---

## Bausteine

| Datei | Verantwortung |
|-------|---------------|
| [`MainActivity.kt`](../app/src/main/java/app/planer/MainActivity.kt) | Activity, Theme, Navigation und alle Tabs/Dialoge (Compose) |
| [`Store.kt`](../app/src/main/java/app/planer/Store.kt) | SQLite-Zugriff, Validierung, Änderungszähler für die UI, Übungskatalog, `eventMillis()` |
| [`Agent.kt`](../app/src/main/java/app/planer/Agent.kt) | Chatverlauf, Agent-Schleife, Tool-Definitionen (`TOOLS`), Tool-Ausführung, HTTP, Websuche, Seitenabruf, Bilder, Dateien/PDF |
| [`Notify.kt`](../app/src/main/java/app/planer/Notify.kt) | `initApp()`, Benachrichtigungen, Planung der Erinnerungen, `AlarmReceiver` (Alarm und Geräteneustart) |
| [`Markdown.kt`](../app/src/main/java/app/planer/Markdown.kt) | Markdown → `AnnotatedString` für Chat-Antworten |
| [`Voice.kt`](../app/src/main/java/app/planer/Voice.kt) | Spracheingabe: Modell-Download mit SHA-256-Prüfung, Aufnahme (`AudioRecord`), Aufruf der nativen Erkennung |
| [`cpp/voice.cpp`](../app/src/main/cpp/voice.cpp) | JNI-Brücke: `nativeOpen` (Modell laden), `nativeRun` (PCM → UTF-8-Text) |
| [`cpp/CMakeLists.txt`](../app/src/main/cpp/CMakeLists.txt) | baut `libplaner_voice.so` aus voice.cpp + transcribe.cpp |
| `cpp/transcribe.cpp/` | übernommene Engine (MIT), Stand in `VENDORED_FROM` |
| [`AndroidManifest.xml`](../app/src/main/AndroidManifest.xml) | Berechtigungen, Activity, Receiver, Cleartext-Freigabe |

---

## Datenfluss

```
                  ┌──────────────┐
  Nutzer ────────►│ Compose-UI   │──── Store.add/update/remove ────┐
                  │ (MainActivity)│                                 │
                  └──────▲───────┘                                 ▼
                         │ liest Store.version              ┌────────────┐
                         │ (Recomposition)                  │   Store    │──► planer.db (SQLite)
                         │                                  └─────┬──────┘
  Nutzer ──Chat──► Agent.send ──► LLM-API                         │ onChange()
                         │   ◄── tool_calls                       ▼
                         └──► Agent.runTool ──► Store …     Notify.sync ──► AlarmManager
                                            ──► search/fetch (Internet)          │
                                            ──► saveFile (MediaStore Download)   ▼
                                            ──► Notify.show                AlarmReceiver
                                                                           ──► Notify.show
```

**App-Start:** `MainActivity.onCreate` und `AlarmReceiver.onReceive` rufen `initApp(ctx)` auf. Das öffnet die Datenbank, lädt den Chatverlauf und verbindet `Store.onChange` mit `Notify.sync`. Beide Ladefunktionen tun beim zweiten Aufruf nichts, darum ist `initApp` beliebig oft aufrufbar.

**Reaktivität:** `Store.version` ist ein `mutableIntStateOf`. Jede Änderung erhöht ihn. Die Composable-Hilfsfunktion `watch(kind)` liest ihn, abonniert damit Änderungen und gibt danach `Store.list(kind)` zurück. Ändert der Agent im Hintergrund etwas, aktualisiert sich der sichtbare Tab automatisch.

---

## Datenhaltung

### Einträge (SQLite)

Datei: `/data/data/app.planer/databases/planer.db`, geöffnet mit `SQLiteDatabase.openOrCreateDatabase`.

```sql
CREATE TABLE IF NOT EXISTS items (
  id   INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,   -- 'shopping' | 'fitness' | 'calendar' | 'notes'
  data TEXT NOT NULL    -- Felder des Eintrags als JSON-Objekt (ohne id)
);
```

**Warum eine Tabelle mit JSON-Spalte?** Die vier Listen haben verschiedene, teils freie Felder, und der Agent darf zusätzliche Felder speichern. Eine Tabelle mit JSON hält das Schema stabil und `Store` klein. Abfragen laufen nur nach `kind` und `id`, beide sind eigene Spalten.

**Warum `AUTOINCREMENT`?** Der Agent merkt sich IDs über mehrere Schritte. Ohne `AUTOINCREMENT` könnte SQLite die ID eines gelöschten Eintrags neu vergeben, und der Agent würde dann den falschen Eintrag ändern.

**API von `Store`** (alle Methoden `@Synchronized`):

| Methode | Verhalten |
|---------|-----------|
| `load(file)` | Öffnet/erzeugt die DB, legt die Tabelle an. Gleiche Datei → nichts tun. |
| `list(kind)` | Alle Einträge der Liste nach `id` sortiert. Jeder Eintrag ist ein neues `JSONObject` mit `id`. |
| `add(kind, item)` | Entfernt `null`-Felder und eine mitgegebene `id`, validiert, fügt ein, gibt den Eintrag mit neuer `id` zurück. |
| `update(kind, id, fields)` | Führt Felder zusammen (`null` = Feld entfernen, `id` wird ignoriert), validiert das **Ergebnis**, speichert. `null`, wenn nicht gefunden. |
| `remove(kind, id)` | Löscht. `true`, wenn etwas gelöscht wurde. |

Jede erfolgreiche Änderung erhöht `version`. Änderungen am Kalender rufen zusätzlich `onChange()` auf (Erinnerungen neu planen). Ungültige Eingaben lösen eine `IllegalArgumentException` aus und ändern nichts.

**Validierung** (`Store.validate`):

| Liste | Pflichtfelder | Zusatzregel |
|-------|---------------|-------------|
| shopping | `name` | – |
| fitness | `exercise`, `day` | `day` ∈ Mo…So; `sets`, `reps`, `weight` nur als Zahl |
| calendar | `title`, `start` | `start` per `LocalDateTime.parse` lesbar (`yyyy-MM-ddTHH:mm[:ss]`); `remind_min` nur als Zahl |
| notes | `text` | – |

### Chatverlauf

`/data/data/app.planer/files/chat.json`: JSON-Array der Nachrichten im OpenAI-Format (ohne System-Prompt). Geschrieben nach der Nutzer-Nachricht, nach jedem fertigen Durchlauf, am Ende und beim Leeren, über `android.util.AtomicFile`: Wird die App mitten im Schreiben beendet, bleibt die alte Datei gültig. Bilder stecken als Data-URL (Base64) in den Nachrichten, aber nur in den letzten 3 Nutzer-Nachrichten. Ältere ersetzt `send` durch den Text `[Bild]`, damit die Datei klein bleibt.

### Einstellungen

SharedPreferences `settings`, Schlüssel `base_url`, `api_key`, `model`.

---

## KI-Agent

Ablauf von `Agent.send(ctx, text, image)`, alles im App-weiten `CoroutineScope(SupervisorJob() + Dispatchers.Main)`:

1. Mit Bild: Bild auf einem IO-Thread laden, verkleinern und kodieren ([Bilder](#bilder)).
2. Nutzer-Nachricht an `history` hängen, Bilder außerhalb der letzten 3 Nutzer-Nachrichten durch `[Bild]` ersetzen, speichern.
3. Bis zu `MAX_STEPS` (12) Mal:
   - Nachrichten zusammenstellen: System-Prompt + `history` ab der 20.-letzten Nutzer-Nachricht. Der Schnitt liegt immer vor einer Nutzer-Nachricht, damit keine `tool`-Nachricht ohne ihren `tool_calls`-Aufruf verschickt wird.
   - `chat()` auf IO: `POST {base_url}/chat/completions` mit `model`, `messages`, `tools`.
   - Antwort (`choices[0].message`) unverändert an `history` hängen.
   - Ohne `tool_calls` fertig. Sonst jedes Tool per `runTool()` auf IO ausführen und das Ergebnis als `{"role":"tool","tool_call_id":…}` anhängen und speichern.
4. **Fehler:** `error` setzen und nur den angefangenen Durchlauf verwerfen. `tool_calls` ohne Antworten würden sonst jede weitere Anfrage mit HTTP 400 scheitern lassen. Fertige Durchläufe bleiben im Verlauf, damit das Modell beim nächsten Versuch weiß, was es schon geändert hat.
5. `finally`: `busy = false`, Verlauf speichern.

`runTool()` fängt **jede** Exception und gibt sie als `"Fehler: …"` an das Modell zurück. Das Modell kann sich so selbst korrigieren, und die App stürzt nicht ab.

Weil der Scope an keine Activity gebunden ist, läuft der Agent auch weiter, wenn der Tab gewechselt oder die Activity neu erzeugt wird. Beendet Android den Prozess, geht nur der angefangene Durchlauf verloren.

Die vollständige Tool-Referenz steht in [AGENT.md](AGENT.md#tools).

### HTTP

`http(url, body?, auth?, publicOnly?)` ist ein Helfer für LLM-API, Suche und Seitenabruf: 20 s Verbindungsaufbau, 180 s Lesen, bei Status außerhalb 2xx eine `IOException` mit den ersten 300 Zeichen der Fehlerantwort.

Mit `publicOnly` (Seitenabruf) prüft `requirePublic()` jede Adresse **vor** der Anfrage, auch jedes Weiterleitungsziel (höchstens 5), und es werden höchstens 2 Mio. Zeichen gelesen.

---

## Bilder

1. Im Chat öffnet **⊕** den Android-Foto-Picker (`ActivityResultContracts.PickVisualMedia`, nur Bilder). Unter Android 10/11 ohne Picker-Backport greift die Dokumentauswahl. Es ist keine Speicher-Berechtigung nötig.
2. Die gewählte `Uri` steht bis zum Senden als Chip „Bild angehängt“ über dem Eingabefeld.
3. `imageDataUrl()` dekodiert das Bild mit `ImageDecoder`, verkleinert es auf höchstens **1024 px** an der längsten Seite, kodiert es als JPEG (Qualität 85) und dann als `data:image/jpeg;base64,…`.
4. Die Nutzer-Nachricht wird im Vision-Format der OpenAI-API verschickt:

```json
{"role": "user", "content": [
  {"type": "text", "text": "Was steht auf dem Zettel?"},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ…"}}
]}
```

5. Der Chat zeigt das Bild aus der Data-URL in der Nutzer-Blase an (`BitmapFactory` → `ImageBitmap`).

Das Modell muss Bilder verstehen (z. B. `gpt-4o-mini`, `gpt-4.1`, Llama 3.2 Vision, Qwen2.5-VL, LLaVA). Sonst antwortet die API meist mit HTTP 400.

---

## Spracheingabe

Offline-Spracherkennung für Deutsch und Englisch, die das Ergebnis ins Chat-Eingabefeld schreibt.

### Komponenten

```
MainActivity (Mikrofon-Button)
   │  RECORD_AUDIO prüfen/anfragen
   ▼
Voice.toggle() ──► ensureModel()  ── HTTPS ──► huggingface.co (einmalig, 85 MB)
   │                 └─ SHA-256 prüfen → noBackupFilesDir/whisper-base-Q8_0.gguf
   ├─► record()      AudioRecord, 16 kHz, mono, PCM float, bis Stopp oder 120 s
   └─► nativeRun()   JNI → transcribe_run(session, pcm, language="de,en")
                      └─ transcribe.cpp + ggml (CPU) → UTF-8-Text
```

### Engine

- **transcribe.cpp** ist eine C/C++-Bibliothek für Spracherkennung auf Basis von ggml (MIT). Sie wurde aus `gitlab.futo.org/keyboard/transcribe.cpp` übernommen, ohne Änderungen am Code. Nur nie Gebautes ist entfernt: die GPU-Backends unter `ggml/src/` (CUDA, Vulkan, Metal usw., übrig bleibt `ggml-cpu`) und `ggml/{examples,tests,docs,ci,scripts}`. Den Commit nennt `app/src/main/cpp/transcribe.cpp/VENDORED_FROM`.
- Übernommen sind nur `CMakeLists.txt`, `cmake/`, `include/`, `src/`, `ggml/` und die Lizenzdateien. Beispiele, Tests, Docs und Audio-Samples fehlen.
- Aus der FUTO-Voice-Input-App selbst (FUTO Source First License, nur nicht-kommerziell) stammt **kein** Code. JNI-Brücke, Aufnahme und Download sind eigene Implementierungen.
- Genutzte C-API: `transcribe_open` → `transcribe_run_params_init` → `transcribe_run` → `transcribe_full_text`. Die Session (inkl. Modell) wird beim ersten Diktat geöffnet und bis zum Prozessende behalten. Spätere Diktate sparen sich so das Laden.

### Modell

| | |
|-|-|
| Modell | Whisper base, mehrsprachig, Q8_0 (`whisper-base-Q8_0.gguf`) |
| Quelle | `https://huggingface.co/handy-computer/whisper-base-gguf` |
| Größe | 84 962 880 Byte |
| SHA-256 | `81c069428bc8a24551a8169cf31cf09bcfd9d4cf50389ae281323c9aa9648c81` |
| Lizenz | Apache-2.0 (laut Modellkarte) |
| Ablage | `noBackupFilesDir/whisper-base-Q8_0.gguf` (Zwischenstand `.part`). Nicht in `filesDir`: Androids Cloud-Backup sichert höchstens 25 MB je App, mit dem Modell würde gar nichts mehr gesichert. `initApp` verschiebt ein Modell aus älteren Versionen. |

**Warum zur Laufzeit laden statt in die APK packen?** Die APK bleibt klein, und wer nie diktiert, lädt nichts. Die Prüfsumme sorgt dafür, dass der native Parser nur genau diese Datei zu sehen bekommt.

**Sprachen:** `language = "de,en"` gibt der Engine beide Sprach-Token als Hinweis. Sie wählt nur zwischen Deutsch und Englisch, statt aus 99 Sprachen zu raten.

### Build

- `app/build.gradle.kts`: `externalNativeBuild.cmake` (CMake 3.22.1), `ndkVersion = "30.0.16248370"` (dieselbe Version, mit der FUTO die Engine baut), `abiFilters = arm64-v8a, x86_64`.
- `-DCMAKE_BUILD_TYPE=Release` wird immer übergeben. Im Debug-Build wäre die Erkennung sonst um ein Vielfaches langsamer.
- In `cpp/CMakeLists.txt` werden Beispiele, Tests, Tools und System-BLAS der Engine abgeschaltet. Gelinkt werden `transcribe` (bringt ggml mit) und `log`.
- Ergebnis: `libplaner_voice.so` je ABI, geladen per `System.loadLibrary("planer_voice")` beim ersten Diktat.

### Threads und Zustand

- `Voice` hat einen eigenen App-weiten Scope (Main). Download und Aufnahme laufen auf `Dispatchers.IO`, die Erkennung auf `Dispatchers.Default`.
- `Voice.status` (Text für die UI, `null` = bereit) und `Voice.recording` sind Compose-State. Solange `status` gesetzt ist, ignoriert `toggle()` weitere Starts. So läuft nie mehr als eine Erkennung auf der Session.
- Fehler (Netz, Prüfsumme, Mikrofon, Engine) erscheinen als Toast. Der Zustand wird im `finally` zurückgesetzt.
- Texte kommen als UTF-8-Bytes aus JNI (nicht als `jstring`), weil `NewStringUTF` bei 4-Byte-Zeichen abstürzen kann.

---

## Benachrichtigungen und Erinnerungen

**Kanal:** ein Kanal `planer` mit Standard-Wichtigkeit, angelegt bei jeder Benachrichtigung (idempotent).

**`Notify.show(ctx, title, text, tap?, id?)`:** zeigt eine Benachrichtigung mit `BigTextStyle`. Antippen öffnet `tap` (z. B. eine Datei) oder die App.

**`Notify.sync(ctx)`** läuft nach jeder Kalender-Änderung und in `initApp`, also bei jedem App-Start, nach dem Geräteneustart, beim Wechsel der Zeitzone und bei jedem Alarm. Damit sind Erinnerungen auch nach „Beenden erzwingen“ (löscht alle Alarme) beim nächsten Öffnen wieder geplant:

- Für die nächsten 100 Termine mit `remind_min` und Erinnerungszeit in der Zukunft wird ein Alarm gesetzt. Android erlaubt 500 Alarme je App und wirft danach eine Exception. Spätere Termine rücken nach, weil jeder Alarm wieder `sync` auslöst.
- `PendingIntent.getBroadcast` mit `requestCode = Termin-ID`. Gleiche ID ergibt den gleichen PendingIntent, also **ersetzt** ein neuer Alarm den alten. Verschieben eines Termins braucht deshalb kein explizites Abbrechen.
- `setExactAndAllowWhileIdle`. Wirft das System `SecurityException` (keine Exact-Alarm-Erlaubnis), wird mit `setAndAllowWhileIdle` (ungenau) geplant.

**`AlarmReceiver`**

- `BOOT_COMPLETED`: `initApp` plant per `Notify.sync` neu, weil Android Alarme beim Neustart verwirft. `Notify.catchUp` zeigt danach Erinnerungen, die fällig wurden, während das Gerät aus war, sofern der Termin noch bevorsteht.
- `TIMEZONE_CHANGED`: nur `initApp`. Termine gelten in Ortszeit, die Alarme müssen also neu berechnet werden.
- Alarm: Termin laden. Kein Alarm wird gezeigt, wenn der Termin gelöscht ist, keine `remind_min` mehr hat oder sein Start mehr als eine Stunde zurückliegt. So werden veraltete Alarme (gelöscht, Erinnerung entfernt, in die Vergangenheit verschoben) ignoriert, ohne sie abzubrechen.

---

## Dateiausgabe

`saveFile(ctx, filename, content)`:

1. Dateiname bereinigen, Endung bestimmen (`.pdf`/`.txt`, sonst `.txt` anhängen).
2. `MediaStore.Downloads` einfügen (ab API 29 ohne Speicher-Berechtigung). Bei Namensgleichheit benennt Android automatisch um.
3. Inhalt schreiben: TXT als UTF-8, PDF über `writePdf()`. Bei einem Fehler wird der Eintrag wieder gelöscht.
4. Benachrichtigung mit `ACTION_VIEW`-Intent (`FLAG_GRANT_READ_URI_PERMISSION`).
5. JSON `{saved, uri, mime}` an das Modell. Daraus rendert der Chat den „Öffnen“-Chip.

`writePdf()` setzt den Text mit `StaticLayout` (11 pt, Breite A4 minus 2 × 40 pt Rand) und verteilt die Zeilen über `clipRect`/`translate` auf A4-Seiten (595 × 842 pt).

---

## Oberfläche

- `App()`: `Scaffold` mit `NavigationBar` (5 Tabs). Der Inhalt bekommt `padding` + `consumeWindowInsets` + `imePadding`, damit Edge-to-Edge (targetSdk 35) und Tastatur korrekt funktionieren.
- Jeder Tab ist eine Composable-Funktion. Dialoge (`FitnessDialog`, `EventDialog`, `NoteDialog`, `SettingsDialog`) nutzen `AlertDialog`.
- **Anlegen/Bearbeiten-Muster:** Der Dialog bekommt ein `JSONObject`. Ohne `id` legt er an, mit `id` bearbeitet er (Hilfsfunktion `upsert`). Geleerte optionale Felder werden als `JSONObject.NULL` übergeben und dadurch entfernt. Hat der Agent den Eintrag inzwischen gelöscht, legt `upsert` ihn neu an.
- **Kein Textverlust:** `configChanges` im Manifest verhindert, dass Drehen oder der Wechsel in den Dunkelmodus die Activity neu erzeugt. Ein Tipp neben einen Dialog schließt ihn nicht.
- Theme: `lightColorScheme`/`darkColorScheme` je nach Systemeinstellung.
- Barrierefreiheit: alle Icon-Buttons haben eine `contentDescription`, klickbare Listeneinträge ein `onClickLabel` („Bearbeiten“), Kalendertage die Rolle `Button`.

---

## Berechtigungen

| Berechtigung | Wofür |
|--------------|-------|
| `INTERNET` | LLM-API, Websuche, Seitenabruf, einmaliger Download des Sprachmodells |
| `RECORD_AUDIO` | Spracheingabe (Laufzeitabfrage beim ersten Tipp aufs Mikrofon) |
| `POST_NOTIFICATIONS` | Benachrichtigungen (Laufzeitabfrage ab Android 13) |
| `RECEIVE_BOOT_COMPLETED` | Erinnerungen nach Neustart neu planen |
| `USE_EXACT_ALARM` | pünktliche Erinnerungen ab Android 13 (für Kalender-Apps vorgesehen) |
| `SCHEDULE_EXACT_ALARM` (bis API 32) | pünktliche Erinnerungen auf Android 12/12L |

Keine Speicher- oder Foto-Berechtigung: `MediaStore.Downloads` und der Foto-Picker brauchen keine.

> Hinweis Play Store: `USE_EXACT_ALARM` ist dort nur für Apps mit Kalender-/Wecker-Kernfunktion erlaubt und muss bei der Einreichung begründet werden.

---

## Sicherheit

| Thema | Stand | Empfehlung bei Bedarf |
|-------|-------|-----------------------|
| API-Key | Klartext in privaten SharedPreferences | Android Keystore zum Verschlüsseln nutzen |
| Transport | `usesCleartextTraffic="true"`, damit `http://` für lokale LLM-Server funktioniert | Network-Security-Config mit Cleartext nur für private IP-Bereiche |
| Sprachmodell | Wird per HTTPS geladen und vor der Nutzung per SHA-256 geprüft | – |
| Sprachaufnahmen | Bleiben im Speicher, werden nicht gespeichert und nicht gesendet | – |
| Eingaben vom Modell | Werden validiert (`Store.validate`), URLs auf http(s) begrenzt, Dateinamen bereinigt | – |
| Prompt-Injection | Webinhalte und Bilder gehen ungefiltert ans Modell, das alle Listen ändern kann. Hinausschicken kann es sie per `fetch_url` nicht: erlaubt sind nur Adressen aus `web_search` oder aus Nutzer-Nachrichten (`Agent.mayFetch`) | Bestätigung vor Löschen, Tool-Freigaben pro Sitzung |
| Datenabfluss | An den Anbieter gehen Chatverlauf, Bilder und alles, was der Agent per Tool liest | vertrauenswürdigen/lokalen Anbieter wählen |
| Backup | Android-Auto-Backup ist nicht deaktiviert, die App-Daten können in die Cloud-Sicherung gelangen | `android:allowBackup="false"` oder Backup-Regeln |

---

## Tests

```powershell
.\gradlew.bat testDebugUnitTest
```

| Test | Prüft |
|------|-------|
| `StoreTest.crudValidationAndPersistence` | Anlegen, Ändern (id unveränderlich), Löschen, `null` entfernt Felder, Ablehnung ungültiger Termine/Wochentage/leerer Pflichtfelder/unbekannter Listen, Persistenz über Schließen/Öffnen, keine ID-Wiederverwendung |
| `StoreTest.toolDefinitionsAreValidJson` | `TOOLS` ist gültiges JSON mit 9 Funktionen und Parametern |
| `AgentToolsTest.reminderIsScheduledBeforeStart` | `Notify.sync` setzt den Alarm auf Start − `remind_min` |
| `AgentToolsTest.onlyTheNextHundredRemindersGetAnAlarm` | Höchstens 100 Alarme, und zwar die nächsten |
| `AgentToolsTest.missedReminderIsShownAfterRebootButNotAfterTimezoneChange` | Verpasste Erinnerung kommt nach dem Neustart, nicht beim Zeitzonenwechsel |
| `AgentToolsTest.failedRoundKeepsFinishedToolCallsAndDropsOldImages` | Agent-Schleife gegen einen lokalen Mini-Server: nach HTTP 500 bleibt der fertige Durchlauf erhalten, alte Bilder werden ersetzt |
| `AgentToolsTest.fetchOnlyOpensAddressesFromSearchOrUser` | `fetch_url` lehnt Adressen ab, die weder aus der Suche noch vom Nutzer stammen |
| `AgentToolsTest.searchResultWithoutSnippetDoesNotShiftTheOthers` | Suchtreffer ohne Snippet verschiebt die anderen nicht |
| `AgentToolsTest.toolErrorsGoBackToTheModelInsteadOfCrashing` | `runTool` liefert bei kaputtem JSON und `remind_min` als Text „Fehler…“, nichts wird gespeichert |
| `AgentToolsTest.fetchBlocksLocalNetwork` | `requirePublic` sperrt Loopback, private IPv4-Netze, Link-Local und IPv6-ULA |
| `MarkdownTest.rendersCommonLlmMarkdown` | Überschrift, Listen, fett, Code, Codeblock, Link-Annotation, `2*3*4` bleibt unformatiert |

`StoreTest` und `AgentToolsTest` laufen mit **Robolectric**, weil `SQLiteDatabase` ein Android-API ist. Beim ersten Lauf lädt Robolectric einmalig die Android-Laufzeit (`android-all`) aus Maven Central.

**Nicht automatisiert getestet** und nur manuell auf dem Gerät prüfbar: UI, echte LLM-Anbieter, die Live-Suche, Weiterleitungen beim Seitenabruf, PDF-Ausgabe, Bildverarbeitung, Alarme, Benachrichtigungen und die Spracheingabe (Aufnahme, Modell-Download, native Erkennung). Die native Bibliothek läuft nur auf Android, nicht in JVM-Tests.

---

## Build und Abhängigkeiten

| Komponente | Version |
|------------|---------|
| Gradle (Wrapper) | 8.11.1 |
| Android Gradle Plugin | 8.7.3 |
| Kotlin + Compose-Compiler-Plugin | 2.1.0 |
| JDK | 17 |
| NDK / CMake | 30.0.16248370 / 3.22.1 |
| transcribe.cpp | übernommen, Commit siehe `cpp/transcribe.cpp/VENDORED_FROM` |
| compileSdk / targetSdk / minSdk | 35 / 35 / 29 |
| Compose BOM | 2024.12.01 (Material 3, material-icons-core) |
| activity-compose | 1.9.3 |
| Test: JUnit / Robolectric / org.json | 4.13.2 / 4.14.1 / 20240303 |

`org.json` ist als Test-Abhängigkeit eingetragen, weil die `android.jar`-Stubs in reinen JVM-Tests sonst Ausnahmen werfen (relevant für `MarkdownTest` und den Tool-Test).

Release-Build: Signierung ist nicht konfiguriert. Für `assembleRelease` einen `signingConfig` in `app/build.gradle.kts` ergänzen.

---

## Bekannte Grenzen (Shortcuts)

Bewusste Vereinfachungen. Im Code sind sie mit `shortcut:` markiert.

| Stelle | Grenze | Umstellen, wenn … |
|--------|--------|-------------------|
| `search()` | Liest das HTML von DuckDuckGo aus und bricht bei Layoutänderung oder Drosselung | Suche unzuverlässig wird → SearXNG/Brave/Tavily-API |
| `Agent.send` | Nur die letzten 20 Runden gehen an das Modell | längerer Kontext nötig ist → ältere Runden zusammenfassen |
| `markdown()` | Keine Tabellen, Zitate, verschachtelte Formatierung | Modelle oft Tabellen liefern → Markdown-Bibliothek |
| `chat.json` | Nur die letzten 3 Nutzer-Nachrichten behalten ihr Bild, der Text wächst bis „Neuer Chat“ | alte Bilder sichtbar bleiben sollen → Bilder separat speichern |
| `Notify.catchUp()` | Nach einem Neustart kommen auch schon gezeigte Erinnerungen erneut, solange der Termin bevorsteht | das stört → gezeigte IDs merken |
| Spracheingabe | Erst aufnehmen, dann erkennen, kein Live-Text während des Sprechens; max. 120 s | Live-Anzeige gewünscht → Streaming-API von transcribe.cpp (`transcribe_stream_begin`) |
| Spracheingabe | Nur arm64-v8a und x86_64 gebaut | ältere 32-Bit-Geräte unterstützt werden sollen → `armeabi-v7a` in `abiFilters` |
| Spracheingabe | Diktierter Text geht verloren, wenn der Chat-Tab während der Erkennung verlassen wird | stört im Alltag → Text in `Voice` puffern |
| Datenbank | Kein Schema-Versioning (`CREATE TABLE IF NOT EXISTS`) | sich das Schema ändert → `SQLiteOpenHelper` mit `onUpgrade` |

---

## Erweitern

**Neue Liste (z. B. „todos“)**

1. `Store.KINDS` und `Store.REQUIRED` ergänzen (ggf. Zusatzregel in `validate`).
2. In `TOOLS` (Agent.kt) die Felder in der Beschreibung von `add_item` nennen. Die `enum`s kommen aus `Store.KINDS`.
3. Neuen Tab in `App()` (Liste `tabs` + `when`) und eine Composable nach dem Muster von `NotesTab` anlegen.
4. Test in `StoreTest` ergänzen.

**Neues Tool**

1. Definition in `TOOLS` ergänzen.
2. Fall in `Agent.runTool` ergänzen (Exceptions werden dort schon abgefangen).
3. Anzahl in `StoreTest.toolDefinitionsAreValidJson` anpassen.
4. In [AGENT.md](AGENT.md#tools) dokumentieren.

**System-Prompt ändern:** `Agent.system()`.

**Anderes Sprachmodell** (z. B. Whisper small für bessere Erkennung, 257 MB): In `Voice.kt` `MODEL_URL`, `MODEL_SHA256` und `MODEL_FILE` anpassen. Die SHA-256 steht in der Hugging-Face-API (`/api/models/<repo>/tree/main`, Feld `oid` der Datei). Verfügbare Modelle stehen in `docs/models/` des transcribe.cpp-Repositorys.

**transcribe.cpp aktualisieren:** Die Ordner `CMakeLists.txt`, `cmake/`, `include/`, `src/`, `ggml/` und die Lizenzdateien aus dem Upstream-Repo nach `app/src/main/cpp/transcribe.cpp/` kopieren und `VENDORED_FROM` aktualisieren. Die GPU-Backend-Ordner unter `ggml/src/` außer `ggml-cpu` und die Ordner `ggml/{examples,tests,docs,ci,scripts}` wieder weglassen. Danach prüfen, ob sich die C-API in `include/transcribe.h` geändert hat.
