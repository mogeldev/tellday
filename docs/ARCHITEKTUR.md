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
- [Telefonieren](#telefonieren)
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
- **Plattform statt Bibliotheken.** Netzwerk (`HttpURLConnection`), JSON (`org.json`), Datenbank (`SQLiteDatabase`), PDF (`PdfDocument`), Alarme (`AlarmManager`), Downloads (`MediaStore`) und Audio (`AudioRecord`) sind Android-Bordmittel. Dazu kommen nur Compose/Material 3, `activity-compose` und für Spracheingabe und Stimme die nativen Engines transcribe.cpp und articulino.cpp sowie ZXing zum Lesen von Strichcodes.
- **Wenig Schichten.** Kein ViewModel, kein DI, kein Repository-Interface. Zustand liegt in zwei Singletons (`Store`, `Agent`), die Compose direkt beobachtet.

---

## Bausteine

| Datei | Verantwortung |
|-------|---------------|
| [`MainActivity.kt`](../app/src/main/java/app/planer/MainActivity.kt) | Activity, Theme, Navigation und alle Tabs/Dialoge (Compose) |
| [`Store.kt`](../app/src/main/java/app/planer/Store.kt) | SQLite-Zugriff, Validierung, Änderungszähler für die UI, Übungskatalog, Rückgängig, Serien (`occurrences`, `agenda`) |
| [`Agent.kt`](../app/src/main/java/app/planer/Agent.kt) | Chatverlauf, Agent-Schleife, Tool-Definitionen (`TOOLS`), Tool-Ausführung, HTTP, Websuche, Seitenabruf, Bilder, Dateien/PDF |
| [`Language.kt`](../app/src/main/java/app/planer/Language.kt) | Sprache der App (`Language`), Texte in beiden Sprachen (`tr`), Datumsformate (`dateFormat`) |
| [`Notify.kt`](../app/src/main/java/app/planer/Notify.kt) | `initApp()`, Benachrichtigungen, Planung der Erinnerungen, `AlarmReceiver` (Alarm, Neustart, neue Uhrzeit), `WorkService` (Vordergrunddienst) |
| [`Backup.kt`](../app/src/main/java/app/planer/Backup.kt) | Backup als ZIP-Datei schreiben, prüfen und übernehmen |
| [`TodayWidget.kt`](../app/src/main/java/app/planer/TodayWidget.kt) | Widget für den Startbildschirm |
| [`Markdown.kt`](../app/src/main/java/app/planer/Markdown.kt) | Markdown → `AnnotatedString` für Chat-Antworten |
| [`Recipes.kt`](../app/src/main/java/app/planer/Recipes.kt) | Rezepte: Mengen umrechnen (`scaled`), auf die Einkaufsliste setzen (`shop`), Zutaten in Form bringen |
| [`Nutrition.kt`](../app/src/main/java/app/planer/Nutrition.kt) | Ernährungstagebuch: Mahlzeiten, Summen, Suche in Open Food Facts (`FoodFacts`) |
| [`NutritionScreen.kt`](../app/src/main/java/app/planer/NutritionScreen.kt) | Oberfläche für Ernährung und Gewicht samt Diagramm |
| [`AndroidTts.kt`](../app/src/main/java/app/planer/AndroidTts.kt) | Sprachausgabe von Android als Alternative: Stimme aussuchen, Ton umrechnen |
| [`Voice.kt`](../app/src/main/java/app/planer/Voice.kt) | Spracheingabe: Modell-Download mit SHA-256-Prüfung, Aufnahme (`AudioRecord`), Aufruf der nativen Erkennung |
| [`Call.kt`](../app/src/main/java/app/planer/Call.kt) | Telefonat: Ablauf (`Call`), Satzende am Mikrofon (`Endpointer`), Sprachausgabe (`Tts`), Stimmen (`CallVoice`) |
| [`Speech.kt`](../app/src/main/java/app/planer/Speech.kt) | Text fürs Vorlesen: Sätze aus dem Datenstrom (`Sentences`), Zahlen, Uhrzeiten, Daten und Abkürzungen ausschreiben (`speakable`) |
| [`cpp/voice.cpp`](../app/src/main/cpp/voice.cpp) | JNI-Brücke: `nativeInit` (CPU-Variante wählen), `nativeOpen`/`nativeClose` (Modell laden, freigeben), `nativeRun` (PCM → UTF-8-Text) |
| [`cpp/tts.cpp`](../app/src/main/cpp/tts.cpp) | JNI-Brücke zur Sprachausgabe: Modell laden, Stimme setzen, Text → PCM |
| [`cpp/CMakeLists.txt`](../app/src/main/cpp/CMakeLists.txt) | baut `libplaner_voice.so` aus voice.cpp, tts.cpp, transcribe.cpp und articulino.cpp |
| `cpp/transcribe.cpp/` | übernommene Engine (MIT), Stand in `VENDORED_FROM` |
| `cpp/articulino.cpp/` | übernommene Sprachausgabe (Apache 2.0), Stand und Änderungen in `VENDORED_FROM` |
| `assets/voices/` | Klangvorlagen der Stimmen, je rund 6 s, CC0 |
| `assets/THIRD-PARTY-NOTICES.md` | Lizenztexte der fremden Bestandteile, landen in der APK |
| [`AndroidManifest.xml`](../app/src/main/AndroidManifest.xml) | Berechtigungen, Activity, Receiver, Widget, Vordergrunddienst, Cleartext-Freigabe |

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
  Nutzer ──Chat──► Chat.send ───► LLM-API                         │ onChange()
                         │   ◄── tool_calls                       ▼
                         └──► Agent.runTool ──► Store …     Notify.sync ──► AlarmManager
                                            ──► search/fetch (Internet)          │
                                            ──► saveFile (MediaStore Download)   ▼
                                            ──► Notify.show                AlarmReceiver
                                                                           ──► initApp ──► Notify.sync
```

**App-Start:** `MainActivity.onCreate`, `AlarmReceiver.onReceive` und `TodayWidget.onUpdate` rufen `initApp(ctx)` auf. Das öffnet die Datenbank, lädt Schnittstellen und Chats, verbindet `Store.onChange` mit `Notify.sync` und dem Widget und ruft `Notify.sync` auf. Das ist beliebig oft aufrufbar.

**Reaktivität:** `Store.version` ist ein `mutableIntStateOf`. Jede Änderung erhöht ihn. Die Composable-Hilfsfunktion `watch(kind)` liest ihn, abonniert damit Änderungen und gibt danach `Store.list(kind)` zurück. Ändert der Agent im Hintergrund etwas, aktualisiert sich der sichtbare Tab automatisch.

---

## Datenhaltung

### Einträge (SQLite)

Datei: `/data/data/app.planer/databases/planer.db`, geöffnet mit `SQLiteDatabase.openOrCreateDatabase`. Eine beschädigte Datei bleibt als `planer.db.kaputt` liegen (Android würde sie löschen), die App startet dann leer.

```sql
CREATE TABLE IF NOT EXISTS items (
  id   INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,   -- einer aus Store.KINDS
  data TEXT NOT NULL    -- Felder des Eintrags als JSON-Objekt (ohne id)
);
```

**Warum eine Tabelle mit JSON-Spalte?** Die Listen haben verschiedene, teils freie Felder, und der Agent darf zusätzliche Felder speichern. Eine Tabelle mit JSON hält das Schema stabil und `Store` klein. Abfragen laufen nur nach `kind` und `id`, beide sind eigene Spalten.

**Warum `AUTOINCREMENT`?** Der Agent merkt sich IDs über mehrere Schritte. Ohne `AUTOINCREMENT` könnte SQLite die ID eines gelöschten Eintrags neu vergeben, und der Agent würde dann den falschen Eintrag ändern.

**API von `Store`** (alle Methoden `@Synchronized`):

| Methode | Verhalten |
|---------|-----------|
| `load(file)` | Öffnet/erzeugt die DB, legt die Tabelle an. Gleiche Datei → nichts tun. |
| `list(kind)` | Alle Einträge der Liste nach `id` sortiert. Jeder Eintrag ist ein neues `JSONObject` mit `id`. |
| `add(kind, item)` | Entfernt `null`-Felder und eine mitgegebene `id`, validiert, fügt ein, gibt den Eintrag mit neuer `id` zurück. |
| `update(kind, id, fields)` | Führt Felder zusammen (`null` = Feld entfernen, `id` wird ignoriert), validiert das **Ergebnis**, speichert. `null`, wenn nicht gefunden. |
| `remove(kind, id)` | Löscht. `true`, wenn etwas gelöscht wurde. Eine Einkaufsliste oder ein Trainingsplan wird in einer Transaktion samt Inhalt gelöscht. |
| `removeAll(kind, ids)` | Mehrere auf einmal: eine Transaktion und eine Änderungsmeldung. |
| `record(into) { … }` | Hängt jede Änderung im Block als `Change` (JSON vorher/nachher) an `into` an. |
| `export()` / `replaceAll(items)` | Alle Einträge für ein Backup lesen bzw. ersetzen, mit denselben IDs, in einer Transaktion. Unbrauchbare lässt `replaceAll` weg und zählt sie. „Alle Einträge löschen“ im Backup-Dialog ruft `replaceAll` mit einer leeren Liste auf. |
| `undo(changes)` | Nimmt sie rückwärts zurück, mit denselben IDs. Was seither erneut geändert wurde, bleibt; dann `false`. |

Jede erfolgreiche Änderung erhöht `version`. Danach läuft `onChange(kind)` (Erinnerungen neu planen, Widget auffrischen). Ungültige Eingaben lösen eine `IllegalArgumentException` aus und ändern nichts.

Gespeichert wird höchstens, was Android wieder lesen kann (600.000 Zeichen je Eintrag), und halbe Emojis werden zu `?`: Eine einzige unlesbare Zeile machte sonst die ganze Liste unbrauchbar.

**Validierung** (`Store.validate`), Jahre nur von 1 bis 9999:

| Liste | Pflichtfelder | Zusatzregel |
|-------|---------------|-------------|
| lists | `name` | – |
| shopping | `name` | `list` ist die `id` eines Eintrags aus `lists`. Fehlt sie, gilt die einzige Liste (bei keiner legt `Store` „Einkaufsliste“ an, bei mehreren kommt ein Fehler) |
| plans | `name` | – |
| exercises | `name`, `needs` | `needs` ist eine Liste aus `Store.AMOUNTS`, auch leer; der Name ist weder im Katalog noch bei den eigenen vergeben |
| fitness | `exercise`, `day` | `plan` ist die `id` eines Eintrags aus `plans`, sonst wie `list` (Standardname „Mein Plan“); `day` ∈ Mo…So; `sets`, `reps`, `weight`, `seconds`, `minutes`, `km` nur als Zahl, außer `weight` nicht negativ |
| calendar | `title`, `start` | `start` per `LocalDateTime.parse` lesbar (`yyyy-MM-ddTHH:mm[:ss]`); `remind_min` nur als Zahl; `repeat` aus `Repeat`, `until` und `skip` als Datum, mindestens ein Termin bleibt übrig |
| tasks | `title` | `due` als Datum, `remind_at` als Datum mit Uhrzeit; `repeat` aus `Repeat` und nur mit `due` oder `remind_at` |
| recipes | `title` | `ingredients` als Liste aus `{name, qty}` mit Namen (`normalizeRecipe` hilft vorher nach); `servings`, `minutes` nur als Zahl |
| food | `name`, `date`, `kcal` | `meal` aus `Meal` (Vorgabe `snack`), `unit` `g` oder `ml`, Zahlen von 0 bis 100.000 |
| weight | `date`, `weight` | 1 bis 1000 kg, eines je Tag: `add` ändert ein vorhandenes |
| goals | eines von `kcal`, `protein`, `carbs`, `fat`, `weight` | höchstens ein Eintrag: `add` ergänzt ihn |
| memory | `text` | höchstens 500 Zeichen |
| notes | `title` oder `text` | `edited` (letzte Änderung) setzt `Store` bei jedem Speichern selbst |

**Gruppen:** Jeder Artikel gehört zu einer Einkaufsliste, jede Übung zu einem Trainingsplan. Welche Einträge zu welcher Gruppe gehören, steht in `Store.GROUPS`.

**Übungen:** Der Katalog steht im Code (`Store.CATALOG`, deutsch und englisch), eigene Übungen in `exercises`. `Exercise.needs` sagt, welche Werte eine Übung hat; danach richten sich Dialog und KI. Im Plan steht nur der Name: `exercise(name)` findet die Übung dazu in beiden Sprachen, und wird eine eigene umbenannt, zieht `update` die Pläne nach. Wechselt ein Eintrag die Übung, entfernt `update` Werte, die sie nicht braucht. Namen ohne Übung (ältere Einträge) bleiben erlaubt, nur die KI darf keine neuen anlegen.

**Serien:** Ein wiederkehrender Termin ist ein einziger Eintrag. `occurrences(e, from)` berechnet seine Termine bei jedem Lesen, immer vom ersten aus, damit der 31. nach dem Februar wieder der 31. ist. `agenda(events, from, to)` löst einen Zeitraum auf; Kalender, Heute-Tab, Widget und `list_items` nutzen dieselbe Funktion. Einzeln gelöschte Tage stehen in `skip` (`skipOccurrence`).

**Wiederkehrende Aufgaben:** Anders als bei Terminen gibt es immer nur die nächste. `completeTask` verschiebt beim Abhaken `due` und `remind_at` auf den nächsten Termin nach heute und setzt `done` zurück, egal ob Oberfläche, Agent oder Benachrichtigung abhakt. `series_start` hält den ersten Tag fest, damit der 31. nach dem Februar wieder der 31. ist.

### Chatverlauf

`/data/data/app.planer/no_backup/chats/<Zeitstempel>.json`, eine Datei je Chat (nicht im Backup, weil Fotos die Grenze von 25 MB sprengen, siehe [Modelle](#modelle)): erste Zeile Kopfdaten `{title, updated, context, effort, model}` (`model`: `{provider, id, context}`), zweite Zeile das JSON-Array der Nachrichten im OpenAI-Format (ohne System-Prompt). Für die Chat-Liste liest die App nur die erste Zeile, den Verlauf erst beim Öffnen. Ein leerer Chat hat noch keine Datei; `Agent.newChat` nimmt ihn beim nächsten Mal wieder, damit halb Getipptes darin erreichbar bleibt. Geschrieben nach der Nutzer-Nachricht, nach jedem fertigen Durchlauf, am Ende und beim Umbenennen (während der Agent arbeitet abseits vom Main-Thread), über `android.util.AtomicFile`: Wird die App mitten im Schreiben beendet, bleibt die alte Datei gültig. Bilder stecken als Data-URL (Base64) in den Nachrichten, aber nur in den letzten 3 Nutzer-Nachrichten. Ältere ersetzt `send` durch den Text `[Bild]`, damit die Datei klein bleibt.

### Einstellungen

SharedPreferences `settings`, Schlüssel `language` (Name aus `Language`, fehlt ohne eigene Wahl), `providers` (JSON-Array der KI-Schnittstellen: `{id, name, url, key}`), `speech_model` (Name aus `SpeechModel`), `call_voice` (Name aus `CallVoice`, zählt nur bei Persönlichkeiten ohne eigene Stimme), `call_engine` (Name aus `CallEngine`), `call_model` (eigenes Modell fürs Telefonieren wie `last_model`, fehlt: wie im Chat), `call_effort` (Name aus `Effort`, fehlt: automatisch), `persona` (Name aus `Persona`, Tonfall des Assistenten), `last_effort` (Name aus `Effort`, Vorgabe für den Denkaufwand neuer Chats), `last_model` (Vorgabe für neue Chats: `{provider, id, context}`, `context` 0 = Größe unbekannt), `list` und `plan` (zuletzt gewählte Einkaufsliste und Trainingsplan), `reminded_until` (bis wann Erinnerungen gezeigt sind, Epoch-Millis) und `reminded_zone` (die Zeitzone dazu).

---

## KI-Agent

Jeder Chat ist ein `Chat`-Objekt mit eigenem Verlauf, `busy` und `error`; mehrere können gleichzeitig arbeiten. `Agent` hält die Liste (`chats`) und den offenen Chat (`current`).

`send` hängt eine Nachricht an und startet `work`, `retry` startet `work` mit dem vorhandenen Verlauf. Läuft in diesem Chat schon ein Auftrag (Doppeltipp), bleibt es bei dem. Ablauf, alles im App-weiten `CoroutineScope(SupervisorJob() + Dispatchers.Main)`:

1. Mit Bild: Bild auf einem IO-Thread laden, verkleinern und kodieren ([Bilder](#bilder)).
2. Blieb die vorige Nachricht ohne Antwort, `(keine Antwort)` dazwischensetzen. Nutzer-Nachricht an `history` hängen, Bilder außerhalb der letzten 3 Nutzer-Nachrichten durch `[Bild]` ersetzen, speichern.
3. Bis zu `MAX_STEPS` (50) Mal:
   - Nachrichten zusammenstellen: System-Prompt + die neuesten Runden aus `history`, die ins Kontextfenster passen (`Chat.fitting`; das kleinere aus `Chat.context` und `Chat.modelLimit`, abzüglich System-Prompt, Tools und Platz für die Antwort). Der Schnitt liegt immer vor einer Nutzer-Nachricht, damit keine `tool`-Nachricht ohne ihren `tool_calls`-Aufruf verschickt wird. `Chat.outgoing` hängt der letzten Nutzer-Nachricht die Uhrzeit an und ergänzt für DeepSeek fehlende Gedankengänge, beides nur für die Anfrage.
   - `Agent.request()` auf IO: `POST {url}/chat/completions` an die Schnittstelle des Chats mit `model`, `messages`, `tools`.
   - Antwort (`choices[0].message`) an `history` hängen. `request` ergänzt vorher eine fehlende `role`, fasst Textteile zusammen und meldet leere oder abgeschnittene Antworten und Fehler mit HTTP 200.
   - Ohne `tool_calls` fertig. Sonst jedes Tool per `runTool()` auf IO ausführen und das Ergebnis als `{"role":"tool","tool_call_id":…}` anhängen und speichern.
4. **Fehler:** `error` setzen und nur den angefangenen Durchlauf verwerfen. `tool_calls` ohne Antworten würden sonst jede weitere Anfrage mit HTTP 400 scheitern lassen. Fertige Durchläufe bleiben im Verlauf, damit das Modell beim nächsten Versuch weiß, was es schon geändert hat.
5. **Stopp** (`stop()`): bricht den Job ab und trennt die Verbindung. Netzaufrufe laufen über `abandonable`, damit es sofort weitergeht; Tools, die etwas ändern, laufen zu Ende (`NonCancellable`). Offene `tool_calls` bekommen die Antwort „Nicht ausgeführt“, der Verlauf bleibt also gültig und `retry` kann fortsetzen.
6. `finally`: `busy = false`, Verlauf speichern, `WorkService.end()`. Blieb die Nachricht ohne Antwort und ist die App nicht zu sehen (`MainActivity.visible`), kommt eine Benachrichtigung.

**Rückgängig:** `runTool` zeichnet Änderungen mit `Store.record` in `Chat.changes` auf (bis zur nächsten getippten Nachricht oder zum nächsten Telefonat, nur im Arbeitsspeicher). `undoChanges` nimmt sie zurück und vermerkt das im Verlauf, damit das Modell es weiß.

**Gedächtnis:** `Agent.system()` hängt alle Einträge aus `memory` an den System-Prompt. Nach `web_search`, `fetch_url`, `search_food` und dem Lesen von `food` (Produktnamen kann bei Open Food Facts jeder ändern) sperrt `runTool` das Schreiben dorthin bis zur nächsten Nutzer-Nachricht (`Chat.readWeb`).

`runTool()` fängt **jede** Exception und gibt sie als `"Fehler: …"` an das Modell zurück. Das Modell kann sich so selbst korrigieren, und die App stürzt nicht ab.

Weil der Scope an keine Activity gebunden ist, läuft der Agent auch weiter, wenn der Tab gewechselt oder die Activity neu erzeugt wird. Verlässt der Nutzer die App, hält [`WorkService`](#vordergrunddienst) sie am Laufen. Beendet Android den Prozess trotzdem, geht nur der angefangene Durchlauf verloren.

Die vollständige Tool-Referenz steht in [AGENT.md](AGENT.md#tools).

### HTTP

`http(url, body?, auth?, publicOnly?)` ist ein Helfer für LLM-API, Suche und Seitenabruf: 20 s Verbindungsaufbau, 180 s Lesen (30 s ohne `body`, also bei allem außer der KI), bei Status außerhalb 2xx eine `IOException` mit den ersten 300 Zeichen der Fehlerantwort.

Mit `onLine` (Telefonat) bekommt der Aufrufer jede Zeile, sobald sie da ist; `Agent.request` baut daraus mit `joined` die normale Antwort.

Mit `publicOnly` (Seitenabruf) prüft `requirePublic()` jede Adresse **vor** der Anfrage, auch jedes Weiterleitungsziel (höchstens 5), und es werden höchstens 2 Mio. Zeichen gelesen.

### Open Food Facts

`FoodFacts` nutzt zwei Adressen, beide ohne Konto: die Suche `search.openfoodfacts.org/search` und für Strichcodes `de.openfoodfacts.org/api/v2/product/<code>.json` (auf Englisch `world.`). Die ältere Suche unter `/cgi/search.pl` und `/api/v2/search` antwortet ohne Konto mit HTTP 503 (Stand Dezember 2026).

- Die Suche durchsucht Marken nicht mit. Jedes Wort darf deshalb auch zu einer Marke gehören, die bis zu drei Wörter der Suche umfasst: `("gut" OR brands:"xx:gut-gunstig" OR …)`. Bekannte Marken stehen dort klein, mit `-` und ohne Umlaute, andere wie eingetragen (`brandNames`).
- Sie sortiert nach Beliebtheit (`unique_scans_n`). Die App stellt Produkte nach vorn, deren Name kaum mehr als die Suchwörter enthält.
- Produkte ohne Energie fallen weg, außer beim Strichcode. Fehlen kcal, rechnet `parse` sie aus Kilojoule.
- Gesucht wird erst auf Knopfdruck, nicht bei jedem Buchstaben: So verlangt es der Dienst. Er bekommt auch eine Kennung der App.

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

Das Modell muss Bilder verstehen (z. B. `gpt-6-luna`, Llama 3.2 Vision, Qwen2.5-VL, LLaVA). Sonst antwortet die API meist mit HTTP 400.

---

## Spracheingabe

Offline-Spracherkennung für Deutsch und Englisch, die das Ergebnis ins Chat-Eingabefeld schreibt.

### Komponenten

```
MainActivity (Mikrofon-Button)
   │  RECORD_AUDIO prüfen/anfragen
   ▼
Voice.toggle() ──► ensureModel()  ── HTTPS ──► huggingface.co (einmalig je Modell)
   │                 └─ SHA-256 prüfen → noBackupFilesDir/<Datei des Modells>
   ├─► record()      AudioRecord, 16 kHz, mono, PCM float, bis Stopp oder 120 s
   └─► nativeRun()   JNI → transcribe_run(session, pcm, language="de,en")
                      └─ transcribe.cpp + ggml (CPU) → UTF-8-Text
```

### Engine

- **transcribe.cpp** ist eine C/C++-Bibliothek für Spracherkennung auf Basis von ggml (MIT). Sie wurde aus `gitlab.futo.org/keyboard/transcribe.cpp` übernommen, ohne Änderungen am Code. Nur nie Gebautes ist entfernt: die GPU-Backends unter `ggml/src/` (CUDA, Vulkan, Metal usw., übrig bleibt `ggml-cpu`) und `ggml/{examples,tests,docs,ci,scripts}`. Den Commit nennt `app/src/main/cpp/transcribe.cpp/VENDORED_FROM`.
- Übernommen sind nur `CMakeLists.txt`, `cmake/`, `include/`, `src/`, `ggml/` und die Lizenzdateien. Beispiele, Tests, Docs und Audio-Samples fehlen.
- Aus der FUTO-Voice-Input-App selbst (FUTO Source First License, nur nicht-kommerziell) stammt **kein** Code. JNI-Brücke, Aufnahme und Download sind eigene Implementierungen.
- Genutzte C-API: `transcribe_open` → `transcribe_run_params_init` → `transcribe_run` → `transcribe_full_text`. Die Session (inkl. Modell) wird beim ersten Diktat geöffnet und bis zum Prozessende oder Modellwechsel (`transcribe_close`) behalten. Spätere Diktate sparen sich so das Laden.

### Modelle

`SpeechModel` in `Voice.kt` nennt je Modell Commit bei Hugging Face, Datei, Größe, SHA-256 und nötigen Arbeitsspeicher. Die Wahl steht in den SharedPreferences unter `speech_model`.

| | |
|-|-|
| Whisper base (Vorgabe) | `whisper-base-Q8_0.gguf`, Apache-2.0 |
| Whisper small | `whisper-small-Q8_0.gguf`, Apache-2.0 |
| Whisper medium | `whisper-medium-Q4_K_M.gguf`, Apache-2.0 |
| Parakeet TDT 0.6b v3 | `parakeet-tdt-0.6b-v3-Q4_K_M.gguf`, CC BY 4.0 (NVIDIA) |
| Quelle | `https://huggingface.co/handy-computer/<Modell>-gguf`, fester Commit |
| Ablage | `noBackupFilesDir` (Zwischenstand `.part`). Nicht in `filesDir`: Androids Cloud-Backup sichert höchstens 25 MB je App, mit dem Modell würde gar nichts mehr gesichert. Bricht der Download ab, löscht `ensureModel` die `.part`-Datei, beim nächsten Mal auch Reste nach einem Absturz. |

**Handy-Prüfung:** `Phone.read` liest Arbeitsspeicher (`ActivityManager.MemoryInfo.totalMem`), freien Speicherplatz, Kerne und die Prozessor-Merkmale aus `/proc/cpuinfo` (ohne `asimddp` gilt er als alt). `SpeechModel.problem` macht daraus die Warnung im Dialog.

Gemessen im Emulator (x86_64, 4 Kerne eines Ryzen 7 5700X; auf Handys dauert es länger):

| Modell | 9 s Sprache | 120 s Sprache | Spitze Arbeitsspeicher der App |
|--------|-------------|---------------|--------------------------------|
| Whisper base | 1,3 s | 8,5 s | 360 MB |
| Whisper small | 4,7 s | 27,7 s | 600 MB |
| Whisper medium | 28 s | 142 s | 950 MB |
| Parakeet v3 | 2,7 s | 40,1 s | 1,1 GB bei 9 s, 1,9 GB bei 120 s |

**Warum zur Laufzeit laden statt in die APK packen?** Die APK bleibt klein, und wer nie diktiert, lädt nichts. Die Prüfsumme sorgt dafür, dass der native Parser nur genau diese Datei zu sehen bekommt.

**Sprachen:** `language = "de,en"` gibt der Engine beide Sprach-Token als Hinweis. Whisper wählt dann nur zwischen Deutsch und Englisch, statt aus 99 Sprachen zu raten. Steht die App auf Englisch, ist es nur `en`. Parakeet nutzt den Hinweis nicht, es erkennt 25 europäische Sprachen von selbst.

### Build

- `app/build.gradle.kts`: `externalNativeBuild.cmake` (CMake 3.22.1), `ndkVersion = "30.0.16248370"` (dieselbe Version, mit der FUTO die Engine baut), `abiFilters = arm64-v8a, x86_64`.
- `-DCMAKE_BUILD_TYPE=Release` wird immer übergeben. Im Debug-Build wäre die Erkennung sonst um ein Vielfaches langsamer.
- In `cpp/CMakeLists.txt` werden Beispiele, Tests, Tools und System-BLAS der Engine abgeschaltet. Gelinkt werden `transcribe` (bringt ggml mit) und `log`.
- **CPU-Varianten (nur arm64):** `ggml-cpu` wird siebenmal gebaut (`GGML_BACKEND_DL`, `GGML_CPU_ALL_VARIANTS`), von ARMv8.0 bis ARMv9.2 mit dotprod, fp16, i8mm, SVE. `nativeInit` übergibt den Bibliotheks-Ordner der App an `transcribe_init_backends`; die Engine fragt den Prozessor ab und lädt die beste passende `libggml-cpu-android_*.so`. Varianten, die der Prozessor nicht kann, lehnt sie ab.
- Dafür nötig: `ANDROID_STL=c++_shared` (mehrere Bibliotheken teilen sich eine C++-Laufzeit), `useLegacyPackaging = true` (Bibliotheken liegen entpackt in einem Ordner) und `asr4all_stubs.cpp` (die ungenutzte Modellfamilie asr4all ruft ggml-cpu direkt auf, das ließe sich sonst nicht linken).
- x86_64 (Emulator) enthält eine einzige, statisch gelinkte Variante mit AVX2. Der Emulator führt mit `adb install --abi arm64-v8a` auch die ARM-Fassung aus, meldet aber kein dotprod und nutzt deshalb immer die ARMv8.0-Variante. Die schnellen Varianten lassen sich nur auf einem echten Handy prüfen.
- Ergebnis: `libplaner_voice.so` je ABI, geladen per `System.loadLibrary("planer_voice")` beim ersten Diktat.

### Threads und Zustand

- `Voice` hat einen eigenen App-weiten Scope (Main). Download und Aufnahme laufen auf `Dispatchers.IO`, die Erkennung auf `Dispatchers.Default`.
- `Voice.status` (Text für die UI, `null` = bereit) und `Voice.recording` sind Compose-State. Solange `status` gesetzt ist, startet `toggle()` nichts Neues; während eines Downloads bricht es ihn ab. So läuft nie mehr als eine Erkennung auf der Session.
- Musste das Modell erst geladen werden, beginnt danach keine Aufnahme; ein Toast bittet um einen neuen Tipp.
- Auch ein Telefonat setzt `status` und sperrt so das Diktat.
- Der erkannte Text steht in `Voice.text`, bis der Chat ihn ins Eingabefeld übernimmt. So überlebt er einen Tabwechsel.
- Ist das Mikrofon gesperrt oder belegt, liefert Android lauter Nullen. Dann meldet die App das, statt die Stille zu erkennen.
- Fehler (Netz, Prüfsumme, Mikrofon, Engine) erscheinen als Toast. Der Zustand wird im `finally` zurückgesetzt.
- Texte kommen als UTF-8-Bytes aus JNI (nicht als `jstring`), weil `NewStringUTF` bei 4-Byte-Zeichen abstürzen kann.

---

## Telefonieren

```
Hörer im Chat ──► Call.start(): Modelle laden, Tonfokus holen
   │
   ▼
listen()   Voice.mic() ─► Endpointer (Satzende an der Lautstärke) ─► PCM
   │
   ▼
Voice.recognize() ─► Text ─► Chat.send(…, live) ─► Agent.request(stream)
                                                      │ Text stückweise
                                                      ▼
                        Sentences ─► speakable() ─► Tts.say() ─► AudioTrack
   ▲                                                                 │
   └──────────────────────── fertig vorgelesen ──────────────────────┘
```

- **Halbduplex:** Das Mikrofon ist aus, solange die KI spricht. Sonst hörte sie sich über den Lautsprecher selbst. Unterbrochen wird durch Antippen.
- **Kurze Pausen:** Der erste Satz wird vorgelesen, während die KI noch schreibt, und immer ein Satz im Voraus berechnet. Sehr kurze Sätze („Klar!“) warten auf den nächsten, allein klingen sie unnatürlich.
- **Satzende:** `Endpointer` vergleicht die Lautstärke mit dem Grundrauschen, das er laufend mitschätzt. 120 ms laut beginnen einen Satz, 1,6 s leise beenden ihn.
- **Denkpausen:** Nach 0,64 s Stille erkennt die App schon, was bisher gesagt ist. Klingt der Text unfertig (`unfinished`: letztes Wort wie „und“ oder „für“, Komma am Ende, kein Satzzeichen), verlängert sie die Pause auf 3 s. Spricht der Nutzer weiter, verfällt das Ergebnis, sonst ist es die Erkennung für die Antwort und kostet keine zusätzliche Zeit. Dauerte eine Erkennung länger als 2,5 s und länger als die Hälfte des Gesagten (große Whisper-Modelle, schwache Handys), entfällt das, bis es wieder schneller geht.
- **Kein stummes Warten:** Solange die KI arbeitet, prüft `Call.answer`, wie lange nichts zu hören war. `Patience` sagt nach 2,5 s den aktuellen Schritt an (`step` übersetzt den Tool-Aufruf, jeden Satz nur einmal je Antwort), sonst nach 8 s ein Lebenszeichen, dann in langsam wachsenden Abständen. Die Ansagen kommen von der App, stehen nicht im Verlauf und gehen nicht an die KI.
- **Auch im Hintergrund:** `WorkService.beginCall` meldet den Dienst mit dem Typ `microphone` an, solange die App noch zu sehen ist. Ohne ihn liefert Android im Hintergrund Stille. Klappt das nicht (`WorkService.listening`), legt `MainActivity.onStop` auf. Wischt der Nutzer die App aus der Übersicht, endet das Telefonat (`onTaskRemoved`).
- **Neben anderem Ton:** Verliert die App den Tonfokus, z. B. durch ein Video, läuft das Telefonat weiter (`shared`). Für jede Antwort holt `speak` ihn kurz mit `MAY_DUCK`, damit das Video leiser wird. Einen echten Anruf erkennt `phoning` am Modus des `AudioManager`, dann legt die App auf.
- **Verlauf:** Das Gespräch läuft über denselben `Chat` wie Getipptes. `Live` trägt Modell und Textempfänger einer Runde. Nutzt sie ein anderes Modell als der Chat, bringt `neutralize` den Verlauf davor und danach auf das reine OpenAI-Format.
- **Auflegen** während einer Antwort beendet nur Ton und Mikrofon; die KI erledigt ihren Auftrag im Chat zu Ende.

### Sprachausgabe

- **articulino.cpp** (Apache 2.0) liest deutschen und englischen Text mit dem Klang einer kurzen Vorlage. Es rechnet mit demselben ggml wie transcribe.cpp und steckt in derselben Bibliothek, die APK wächst dadurch kaum. Auf arm64 leitet `articulino_cpu.cpp` seine Aufrufe an die zur Laufzeit gewählte CPU-Variante weiter.
- **Geändert** ist eine Stelle: Die Funktion GELU war nur für PC-Prozessoren (AVX2) beschleunigt, jetzt kann der Compiler sie auch fürs Handy vektorisieren.
- **Modell:** `articulino-q8_0.gguf` (137 MB, Apache 2.0) von Hugging Face, fester Commit, SHA-256 geprüft, abgelegt wie die Sprachmodelle.
- **Android statt Articulino:** Mit `CallEngine.ANDROID` lässt `AndroidTts` die Sprachausgabe des Handys in eine WAV-Datei schreiben (`synthesizeToFile`) und rechnet sie auf 24 kHz um. So bleiben Vorausrechnen, Unterbrechen und Pausen dieselben. Der Text geht ohne Markdown, aber sonst unverändert hinaus (`unmarked`), Zahlen liest Android selbst. Stimmen, die Internet brauchen, nimmt `pick` nicht. Das Geschlecht verrät Android nicht, die App kennt die Namen der Stimmen von Google und Samsung und verstellt sonst die Tonhöhe.
- **Persönlichkeit:** `Persona.voice` legt Frau oder Mann fest, erst ohne sie zählt `call_voice` (`Tts.voice`).
- **Stimmen:** `CallVoice` nennt je Stimme die Vorlage in `assets/voices` (WAV, 24 kHz, mono, 16 Bit, 3 bis 8 s, 44 Bytes Kopf).
- **Threads:** halb so viele wie Kerne, höchstens 4. Landet ein Thread auf einem langsamen Kern, warten alle auf ihn.
- **Zahlen:** Das Modell kennt nur Buchstaben. Der Prompt bittet die KI, alles auszuschreiben, `speakable` fängt den Rest ab, mit eigenen Regeln je Sprache (`german`, `english`).
- **Sprache:** `nativeSay` gibt der Engine die Sprache der App mit (`options.language`). Die Klangvorlagen sind für beide dieselben.
- **Tempo:** fest 1,25-fach (`options.speed` in `tts.cpp`, möglich sind 0,7 bis 1,6). Die Engine spricht dabei selbst schneller, die Tonhöhe bleibt. Für die Stimme von Android gilt das nicht.

Gemessen auf einem Mittelklasse-Handy (Snapdragon 7s Gen 2, 8 Kerne), mit einer Test-App und Articulinos eigenem ggml:

| | Dauer |
|-|-|
| Kurzer Satz (1,5 s Ton), 4 Threads | 0,09 s |
| Langer Satz (6 s Ton), 4 Threads | 0,33 s |
| Langer Satz, 6 Threads | 17 s |
| 2 s Sprache erkennen: Parakeet v3 / Whisper base / Whisper small | 0,4 s / 1,4 s / 5,0 s |

Mit dem gemeinsamen ggml war die Stimme im Emulator rund anderthalbmal so langsam wie in der Test-App, auf Handys ist das noch nicht nachgemessen.

---

### Backup-Datei

`Backup` schreibt eine ZIP-Datei an den Ort, den der Nutzer in der Dateiauswahl von Android wählt (keine Berechtigung nötig):

- `tellday.json`: `{version, created, chats (Anzahl), settings, items: [{id, kind, data}]}`. In `settings` stehen nur die Schlüssel aus `Backup.SETTINGS` und die Schnittstellen **ohne** `key`.
- `chats/<Zeitstempel>.json`: die Chat-Dateien, wie sie auf dem Gerät liegen.

`read` prüft Kennung, Version und Anzahl der Chats und legt die Chats in `no_backup/restore/` ab, ohne etwas zu ändern. Erst nach der Rückfrage ersetzt `restore` die Einträge und übernimmt die Chats (`Agent.adopt`). Neue Einstellungen, die mitkommen sollen, in `Backup.SETTINGS` eintragen. Ändert sich das Format unverträglich, `VERSION` erhöhen.

## Benachrichtigungen und Erinnerungen

**Kanal:** ein Kanal `planer` mit Standard-Wichtigkeit, angelegt bei jeder Benachrichtigung (idempotent).

**`Notify.show(ctx, title, text, tap?, id?, buttons?)`:** zeigt eine Benachrichtigung mit `BigTextStyle`. Antippen öffnet `tap` (z. B. eine Datei) oder die App. `buttons` gehen an den `AlarmReceiver`.

**`Notify.sync(ctx, edited)`** ist der einzige Weg, auf dem Erinnerungen erscheinen. Er läuft in `initApp` (App-Start, Alarm, Neustart, neue Uhrzeit oder Zeitzone) und nach jeder Änderung an Terminen oder Aufgaben (`edited = true`):

1. Alles zeigen, was seit dem letzten Aufruf fällig wurde. Den Zeitpunkt merkt sich `reminded_until` in den SharedPreferences. So kommt jede Erinnerung genau einmal, auch wenn das Gerät aus oder die App per „Beenden erzwingen“ gestoppt war. Termine, die schon über eine Stunde laufen, und erledigte Aufgaben werden übersprungen. Nach einem Wechsel der Zeitzone zählt `reminded_until` als Ortszeit der alten Zone (`reminded_zone`), sonst fielen auf Reisen nach Osten Erinnerungen aus.
2. Einen einzigen Alarm auf die nächste Erinnerung stellen (`requestCode` 0, ersetzt den vorigen). Gibt es ein Widget, spätestens auf Mitternacht. Der Alarm ruft über `AlarmReceiver` wieder `sync` auf.

Mit `edited` gilt nur die letzte Minute als „seit dem letzten Aufruf“: Ein Termin, dessen Erinnerungszeit beim Anlegen schon vorbei war, meldet sich nicht sofort. Bei Serien liefert `occurrences` die einzelnen Termine.

`setExactAndAllowWhileIdle` stellt den Alarm. Wirft das System `SecurityException` (keine Exact-Alarm-Erlaubnis), nimmt `sync` `setAndAllowWhileIdle` (ungenau). `sync` sperrt auf `Store`, weil es aus `Store`-Funktionen heraus aufgerufen wird; ein eigenes Schloss könnte sich mit diesem verklemmen.

**Knöpfe:** „Erledigt“ setzt `done`, „In 1 Stunde nochmal“ setzt `snoozed` am Eintrag (`Notify.pressed`). `sync` behandelt `snoozed` wie eine weitere Erinnerung, so übersteht sie einen Neustart, und der Takt einer Serie bleibt. Für Termine berechnet `snoozedStart` daraus, welcher einer Serie gemeint war. Wird eine Aufgabe in der App abgehakt oder verschoben, nimmt `sync` ihre alte Benachrichtigung weg, sonst hakte „Erledigt“ gleich den nächsten Termin ab.

**`AlarmReceiver`** ruft `initApp`, führt gedrückte Knöpfe aus und frischt das Widget auf.

### Widget

`TodayWidget` baut seine Zeilen in `lines(day, plan)` (getestet) und zeigt so viele, wie bei der eingestellten Schriftgröße in die Höhe passen. Hoch- und Querformat bekommen je eine Ansicht, der Startbildschirm wählt. Es wird nach jeder `Store`-Änderung, beim Wechsel des gewählten Plans, nach jedem Alarm und um Mitternacht neu gezeichnet. Farben für hell und dunkel stehen in `res/values/colors.xml` und `res/values-night/colors.xml`.

### Vordergrunddienst

`WorkService` (in `Notify.kt`, Typ `dataSync`, beim Telefonieren `microphone`) läuft, solange ein Chat arbeitet, ein Telefonat oder ein Diktat samt Modell-Download läuft. Ohne ihn friert Android die App kurz nach dem Verlassen ein und trennt ihre Verbindungen. `begin`/`end` zählen die laufenden Arbeiten. Der Dienst stoppt sich selbst, und zwar erst nach `startForeground`, weil Android die App sonst beendet. Ein `WakeLock` hält den Prozessor bei ausgeschaltetem Bildschirm wach. Die Benachrichtigung „Tellday arbeitet …“ hat den eigenen, stillen Kanal `arbeit`; Android zeigt sie erst nach einigen Sekunden. Beim Telefonieren heißt sie „Telefonat mit Tellday“, erscheint sofort und hat den Knopf **Auflegen**. Ab Android 15 sind für `dataSync` im Hintergrund höchstens 6 Stunden am Tag erlaubt.

---

## Dateiausgabe

`saveFile(ctx, filename, content)`:

1. Dateiname bereinigen, Endung bestimmen (`.pdf`/`.txt`, sonst `.txt` anhängen).
2. `MediaStore.Downloads` einfügen (ab API 29 ohne Speicher-Berechtigung). Bei Namensgleichheit benennt Android automatisch um; gemeldet wird der tatsächliche Name.
3. Inhalt schreiben: TXT als UTF-8, PDF über `writePdf()`. Bei einem Fehler wird der Eintrag wieder gelöscht.
4. Benachrichtigung mit `ACTION_VIEW`-Intent (`FLAG_GRANT_READ_URI_PERMISSION`).
5. JSON `{saved, uri, mime}` an das Modell. Daraus rendert der Chat den „Öffnen“-Chip.

`writePdf()` setzt den Text mit `StaticLayout` (11 pt, Breite A4 minus 2 × 40 pt Rand) und verteilt die Zeilen über `clipRect`/`translate` auf A4-Seiten (595 × 842 pt).

---

## Oberfläche

- `App()`: `Scaffold` mit `NavigationBar` (7 Tabs, Beschriftung in fester Größe, weil sie sonst auf schmalen Handys nicht nebeneinander passt). Der Inhalt bekommt `padding` + `consumeWindowInsets` + `imePadding`, damit Edge-to-Edge (targetSdk 35) und Tastatur korrekt funktionieren.
- Jeder Tab ist eine Composable-Funktion. Dialoge (`FitnessDialog`, `EventDialog`, `ModelDialog` usw.) nutzen `AlertDialog`, Eingaben mit „Speichern“ über den gemeinsamen Rahmen `EditDialog`, eine Auswahl über `ChoiceDialog`, Rückfragen über `Confirm`.
- **Heute:** `TodayTab` fasst Termine, Aufgaben, Training und Einkauf zusammen. `EventRow` und `EventDialog` teilt er sich mit dem Kalender.
- **Rückgängig:** Löschen in der Oberfläche läuft über `delete(text) { … }`, Abhaken wiederkehrender Aufgaben über `check`; `App()` zeigt danach die Snackbar.
- **Datum und Uhrzeit:** `DateField` und `TimeField` öffnen die Auswahl von Material 3.
- **Mehrere Listen/Pläne:** `GroupTab` ist der gemeinsame Rahmen für Einkauf und Fitness (auswählen, anlegen, umbenennen, löschen).
- **Rezepte:** `RecipesTab` wechselt zwischen `RecipeList`, `RecipeView` und `RecipeEditor`. Der Editor füllt den ganzen Tab, speichert aber erst auf Knopfdruck und fragt vor dem Verwerfen.
- **Ernährung und Gewicht:** `FitnessTab` wechselt zwischen `WorkoutPage`, `NutritionPage` und `WeightPage`. `FoodDialog` hält die genauen Werte neben dem gerundeten Text im Feld, damit mehrmaliges Ändern der Menge nichts verfälscht. `WeightChart` zeichnet auf ein `Canvas`; die Liste darunter nennt dieselben Werte für Vorleser.
- **Notizen:** `NoteGrid` zeigt Karten im Staggered Grid, gruppiert nach `edited` (Heute, Letzte 7 Tage, Älter). `NoteEditor` füllt den ganzen Tab und speichert ohne Knopf: beim Verlassen (`onDispose`, also auch beim Tabwechsel) und bei `ON_STOP`. Lässt sich nicht speichern (Speicher voll), bleibt der Editor mit dem Text offen.
- **Anlegen/Bearbeiten-Muster:** Der Dialog bekommt ein `JSONObject`. Ohne `id` legt er an, mit `id` bearbeitet er (Hilfsfunktion `upsert`). Geleerte optionale Felder werden als `JSONObject.NULL` übergeben und dadurch entfernt. Hat der Agent den Eintrag inzwischen gelöscht, legt `upsert` ihn neu an. Geschrieben werden nur geänderte Felder, damit nicht verloren geht, was der Agent bei offenem Dialog geändert hat.
- **Kein Textverlust:** `configChanges` im Manifest verhindert, dass Drehen oder der Wechsel in den Dunkelmodus die Activity neu erzeugt. Ein Tipp neben einen Eingabe-Dialog schließt ihn nicht. Termin- und Aufgaben-Dialog überleben auch, dass Android die App im Hintergrund beendet (`rememberSaveable`). Ein `SaveableStateHolder` in `App()` behält halb Getipptes in Chat und Einkauf beim Tabwechsel. `singleTop` verhindert ein zweites Fenster beim Tipp auf eine Benachrichtigung.
- Theme: `lightColorScheme`/`darkColorScheme` je nach Systemeinstellung.
- App-Symbol: `res/drawable/ic_tellday.xml` (Sprechblase mit ausgeschnittener Sonne) dient in `res/mipmap-anydpi/ic_launcher.xml` als Vordergrund und als einfarbige Ebene für „Symbole mit Design“ ab Android 13. Die Sonne zeigt die Hintergrundfarbe.
- Barrierefreiheit: alle Icon-Buttons haben eine `contentDescription`, klickbare Listeneinträge ein `onClickLabel` („Bearbeiten“), Kästchen den Namen ihres Eintrags, Kalendertage die Rolle `Button`, „ausgewählt“ und „mit Terminen“.

---

## Berechtigungen

| Berechtigung | Wofür |
|--------------|-------|
| `INTERNET` | LLM-API, Websuche, Open Food Facts, Seitenabruf, einmaliger Download von Sprachmodell und Stimme |
| `RECORD_AUDIO` | Spracheingabe und Telefonieren (Laufzeitabfrage beim ersten Tipp auf Mikrofon oder Hörer) |
| `CAMERA` | Strichcodes scannen (Laufzeitabfrage beim ersten Scan). Bilder verlassen den Scanner nicht |
| `POST_NOTIFICATIONS` | Benachrichtigungen (Laufzeitabfrage ab Android 13) |
| `RECEIVE_BOOT_COMPLETED` | Erinnerungen nach Neustart neu planen |
| `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_DATA_SYNC` | KI-Antworten und Downloads laufen weiter, wenn die App im Hintergrund ist |
| `FOREGROUND_SERVICE_MICROPHONE` | ein Telefonat läuft weiter, wenn die App im Hintergrund ist |
| `WAKE_LOCK` | der Prozessor bleibt dabei auch bei ausgeschaltetem Bildschirm wach |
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
| Prompt-Injection | Webinhalte und Bilder gehen ungefiltert ans Modell, das alle Listen ändern kann (im Chat rückgängig zu machen). Das Gedächtnis ist nach einem Web-Tool bis zur nächsten Nutzer-Nachricht gesperrt. Hinausschicken kann es Daten per `fetch_url` nicht: erlaubt sind nur ganze Adressen aus `web_search` oder aus Nutzer-Nachrichten (`Chat.mayFetch`). Der zweite Weg nach außen ist die Suche: Der Suchtext geht an DuckDuckGo, aber ohne `!` und `\`, die an andere Seiten weiterleiten würden, beim Nachschlagen von Lebensmitteln an Open Food Facts. Andere Links (in Antworten, im Telefonat und in Rezepten, auch die Quelle eines Rezepts) zeigen ihre volle Adresse | Bestätigung vor Löschen, Tool-Freigaben pro Sitzung |
| Datenabfluss | An den Anbieter gehen Chatverlauf, Bilder und alles, was der Agent per Tool liest | vertrauenswürdigen/lokalen Anbieter wählen |
| Backup-Datei | Unverschlüsselt, mit Notizen und Chats, aber ohne API-Keys. Beim Einlesen werden Einträge validiert und nur Chat-Namen der Form `<Zahl>.json` angenommen | Verschlüsselung mit Passwort |
| Android-Sicherung | Einträge können in die Cloud-Sicherung gelangen. Einstellungen samt API-Key sind ausgeschlossen (`res/xml/backup_rules.xml`, `data_extraction_rules.xml`), Chats liegen außerhalb | `android:allowBackup="false"`, wenn auch Einträge nicht gesichert werden sollen |

---

## Tests

```powershell
.\gradlew.bat testDebugUnitTest
```

| Test | Prüft |
|------|-------|
| `StoreTest.crudValidationAndPersistence` | Anlegen, Ändern (id unveränderlich), Löschen, `null` entfernt Felder, Ablehnung ungültiger Termine/Wochentage/leerer Pflichtfelder/unbekannter Listen, Persistenz über Schließen/Öffnen, keine ID-Wiederverwendung |
| `StoreTest.oneBadEntryNeverMakesAListUnreadable` | Halbe Emojis und zu große Einträge machen keine Liste unlesbar |
| `StoreTest.aRejectedChangeEndsTheRecording` | Nach einer Ablehnung zählt nichts vom Nutzer als Änderung der KI |
| `StoreTest.exercisesBelongToAPlanAndGoWithIt` | Übung braucht einen gültigen Plan, Löschen eines Plans nimmt nur seine Übungen mit |
| `ExerciseTest.*` | Katalog und eigene Übungen, Umbenennen, Löschen, passende Werte, was die KI eintragen darf |
| `ExerciseScreenTest.theDialogAsksOnlyForWhatTheExerciseNeeds` | Oberfläche: Felder je Übung, neue Übung anlegen, anpassen und löschen |
| `StoreTest.shoppingItemsBelongToAListAndGoWithIt` | Dasselbe für Artikel und Einkaufslisten, inklusive Verschieben |
| `StoreTest.notesNeedTitleOrTextAndRememberLastEdit` | Leere Notiz wird abgelehnt, `edited` setzt immer die App |
| `StoreTest.repeatingEventsFallOnTheRightDays` | Alle Wiederholungen, Monatsende, Schaltjahr, letzter Tag; jeder Tag einzeln ergibt dasselbe wie der Zeitraum |
| `StoreTest.singleDaysOfASeriesCanBeDeleted` | `skip`, und die Serie verschwindet mit ihrem letzten Termin |
| `StoreTest.invalidSeriesTasksAndMemoriesAreRejected` | Validierung der neuen Felder |
| `StoreTest.repeatingTasksMoveToTheirNextDayWhenDone` | Nächster Termin nach dem Abhaken: Monatsende, zu spät erledigt, verschoben, Erinnerung wandert mit |
| `StoreTest.aBackupReplacesAllEntriesAndCanBeUndone` | `export`/`replaceAll`: gleiche IDs, Altdaten, Unbrauchbares, ganz oder gar nicht, alle Einträge löschen, Rückgängig |
| `StoreTest.undoRestoresEverythingButLaterChanges` | Rückgängig samt Listen mit Inhalt, spätere Änderungen des Nutzers bleiben |
| `StoreTest.manyAreDeletedWithOneChangeAndCanBeRestored` | `removeAll` meldet eine Änderung, Rückgängig holt alles zurück |
| `StoreTest.widgetShowsTheDay` | Zeilen des Widgets |
| `StoreTest.toolDefinitionsAreValidJson` | `TOOLS` ist gültiges JSON mit 9 Funktionen, Objekte haben `properties` |
| `AgentToolsTest.oneAlarmAlwaysWaitsForTheNextReminder` | Der eine Alarm steht auf der nächsten Erinnerung, auch bei Serien, Aufgaben, nach Erledigen, Löschen und Zurückholen |
| `AgentToolsTest.missedRemindersComeExactlyOnce` | Verpasstes kommt nach dem Neustart genau einmal, beim Anlegen schon Vergangenes nicht |
| `AgentToolsTest.remindersCanBeTickedOffOrPostponed` | Knöpfe in Erinnerungen, auch bei Serien, nach Abhaken in der App und nach dem Löschen |
| `AgentToolsTest.aBackupBringsEverythingButTheKeysToANewPhone` | Backup ohne API-Keys, neuere Chats bleiben, kaputte Dateien ändern nichts |
| `AgentToolsTest.aClockSetBackDoesNotSilenceReminders` | Nach Korrektur einer falschen Uhr kommen Erinnerungen wieder |
| `AgentToolsTest.travellingEastDoesNotSwallowReminders` | Nach einem Zeitzonenwechsel fällt keine Erinnerung aus |
| `AgentToolsTest.widgetFitsItsHeightAndTurnsThePageAtMidnight` | Zeilen je nach Höhe und Schriftgröße, neuer Inhalt um Mitternacht |
| `AgentToolsTest.questionAndAnswerAreSavedOnTheirOwn` | Frage, jeder Durchlauf und Antwort stehen gleich in der Datei |
| `AgentToolsTest.theDraftOfANewChatStaysReachable` | Leerer Chat wird wiederverwendet und steht nie in der Liste |
| `AgentToolsTest.aDamagedSpeechModelIsThrownAway` | Falsche Prüfsumme: Meldung, keine Datei bleibt liegen |
| `AgentToolsTest.aModelThatNeverStopsIsCutOff` | Grenze von 50 Schritten |
| `AgentToolsTest.aDoubleTapSendsOnlyOnce` | Zweiter Tipp auf „Senden“ startet nichts |
| `AgentToolsTest.textSurvivesAnUnreadableImage` | Unlesbares Bild: der getippte Text bleibt |
| `AgentToolsTest.aFailureInTheBackgroundIsReported` | Benachrichtigung, wenn ein Auftrag ohne sichtbare App scheitert |
| `AgentToolsTest.providerErrorsAreShownAndHalfAnswersMarked` | Fehler mit HTTP 200, abgeschnittene Antworten |
| `AgentToolsTest.theModelLearnsWhenAReminderWillNotCome` | Hinweis bei vergangener Erinnerung, wirkungslose Felder, Suchwort |
| `AgentToolsTest.stoppingWhileTheModelThinksIsImmediateAndCanBeResumed` | Stopp in unter 1 s, „Nochmal“ ohne doppelte Frage |
| `AgentToolsTest.stoppingBetweenToolsKeepsWhatWasDone` | Stopp mitten in mehreren Tools, Fortsetzen, Rückgängig |
| `AgentToolsTest.chosenPersonaShapesThePromptAndIsRemembered` | Gewähltes Profil steht im System-Prompt und gilt nach dem Neustart |
| `AgentToolsTest.reasoningEffortIsSentOnlyWhenChosenAndKeptPerChat` | `reasoning_effort` geht nur bei einer Wahl mit und bleibt je Chat gespeichert |
| `AgentToolsTest.memoryAndCalendarRangesReachTheModel` | Gedächtnis im System-Prompt, `list_items` mit Zeitraum |
| `AgentToolsTest.reminderNamesTheDayUnlessItIsToday` | Erinnerung nennt Wochentag und Datum, wenn der Termin nicht heute ist |
| `AgentToolsTest.workServiceRunsExactlyAsLongAsThereIsWork` | Vordergrunddienst startet einmal und stoppt nach der letzten Arbeit |
| `AgentToolsTest.oddRepliesNeitherCrashNorDisappear` | Antwort ohne `role`, in Teilen oder leer; Uhrzeit nur am Ende der Anfrage |
| `AgentToolsTest.answersShowTheirWebSources` | Quellen unter der richtigen Antwort, gelesene Seiten zuerst, keine doppelt |
| `AgentToolsTest.pageEncodingComesFromTheServer` | Zeichenkodierung aus dem `Content-Type` |
| `AgentToolsTest.chatsAreKeptApartAndSurviveARestart` | Mehrere Chats, Neustart, Löschen |
| `AgentToolsTest.unreadableChatIsNeverOverwritten` | Eine kaputte Chat-Datei wird nicht überschrieben |
| `AgentToolsTest.warnsWhenThePhoneIsTooWeakForASpeechModel` | Warnung bei zu wenig Arbeitsspeicher, Speicherplatz oder altem Prozessor; Modellwahl bleibt gespeichert |
| `AgentToolsTest.aDamagedModelSettingDoesNotStopTheStart` | Eine kaputte Modellwahl (etwa aus einem Backup) verhindert den Start nicht |
| `AgentToolsTest.eachChatUsesItsOwnModelAndCanSwitchProvider` | Modell je Chat, Wechsel des Anbieters mitten im Chat, gelöschte Schnittstelle |
| `AgentToolsTest.modelsComeFromTheProviderWithTheirContext` | Modell-Liste vom Anbieter, mit und ohne Kontextgröße |
| `AgentToolsTest.deepSeekGetsAThoughtWithEveryAnswer` | `reasoning_content` in jeder Antwort, aber nur für DeepSeek |
| `AgentToolsTest.openCodeGetsASessionPerChat` | Sitzung und Kennung gehen nur an opencode.ai |
| `AgentToolsTest.contextWindowDropsOnlyTheOldestRounds` | Kontextfenster von Chat und Modell, Schnitt nur zwischen Runden |
| `AgentToolsTest.failedRoundKeepsFinishedToolCallsAndDropsOldImages` | Agent-Schleife gegen einen lokalen Mini-Server: nach HTTP 500 bleibt der fertige Durchlauf erhalten, alte Bilder werden ersetzt |
| `AgentToolsTest.fetchOnlyOpensAddressesFromSearchOrUser` | `fetch_url` lehnt Adressen und Teilstücke ab, die weder aus der Suche noch vom Nutzer stammen |
| `AgentToolsTest.fetchReadsPagesButNeverReachesTheLocalNetwork` | Abruf samt Weiterleitung ins Heimnetz, präparierte Seiten |
| `AgentToolsTest.memoryIsLockedAfterReadingTheWebUntilTheUserWritesAgain` | Nach einem Web-Tool kein Schreiben ins Gedächtnis |
| `AgentToolsTest.searchResultWithoutSnippetDoesNotShiftTheOthers` | Suchtreffer ohne Snippet verschiebt die anderen nicht |
| `AgentToolsTest.entriesArriveInEveryShapeProvidersSendThem`, `everyFieldAnEntryCanHaveIsNamedInTheTools` | Einträge auch als Text oder neben `kind`, leere mit Hinweis; alle Felder in der Tool-Beschreibung |
| `AgentToolsTest.manyEntriesGoInAtOnceAndABadOneDoesNotStopTheRest` | Mehrere Einträge in einem Aufruf, Fehler zuerst, gemeinsam rücknehmbar |
| `AgentToolsTest.toolErrorsGoBackToTheModelInsteadOfCrashing` | `runTool` liefert bei kaputtem JSON und `remind_min` als Text „Fehler…“, nichts wird gespeichert |
| `AgentToolsTest.fetchBlocksLocalNetwork` | `requirePublic` sperrt Loopback, private IPv4-Netze, 100.64.0.0/10, Link-Local und IPv6-ULA |
| `CallTest.numbersDatesAndAbbreviationsAreSpelledOut` | Zahlen, Uhrzeiten, Daten, Beträge, Einheiten und Abkürzungen als Wörter |
| `CallTest.anythingCanBeSpokenWithoutCrashing` | 20.000 zufällige Texte: kein Absturz, keine Ziffer bleibt übrig |
| `CallTest.sentencesComeOutAsSoonAsTheyAreComplete` | Sätze aus dem Datenstrom, egal wie er zerteilt ist |
| `CallTest.aPauseEndsTheSentenceEvenInANoisyRoom`, `aRoomThatGetsLouderDoesNotKeepTheSentenceOpen` | Beginn und Ende eines Satzes am Mikrofon, auch bei Rauschen |
| `CallTest.anUnfinishedSentenceGetsMoreTimeUntilTheNextWord`, `halfSentencesAreRecognized` | Mehr Zeit zum Überlegen bei halben Sätzen |
| `CallTest.voicesAreReadyToUse` | Klangvorlagen haben das erwartete Format |
| `CallTest.unmutingAfterALongPauseDoesNotHangUp`, `watchingAVideoGivesMoreTime` | Stummschalten und Aufheben beginnen die Wartezeit von vorn, in einer anderen App ist sie länger |
| `CallTest.onlyARealPhoneCallHangsUp`, `aCallKeepsTheMicrophoneInTheBackground` | Auflegen nur bei einem echten Anruf, Dienst mit Mikrofon und Knopf **Auflegen** |
| `CallTest.aStreamGivesTheSameAnswerAsAPlainReply`, `aBrokenStreamIsAnErrorAndNotAnAnswer` | Datenstrom wird zur normalen Antwort, Abbrüche zum Fehler |
| `CallTest.onThePhoneNothingIsDeletedWithoutAsking` | Löschen erst nach Rückfrage, eigenes Modell, Rückgängig fürs ganze Gespräch |
| `CallTest.longWaitsAreFilledButShortOnesAreNot`, `stepsAreNamedInPlainWords` | Ansagen bei langem Warten, keine bei schnellen Antworten |
| `CallTest.theCallHasItsOwnEffortAndReportsItsSteps` | Eigener Denkaufwand, Tool-Aufrufe werden gemeldet |
| `CallTest.typedMessagesStayAsTheyWere`, `aDeletedProviderFallsBackToTheChatModel` | Tippen bleibt unverändert, Modellwahl fürs Telefonieren |
| `RecipeTest.amountsGrowWithTheServings`, `ingredientsJoinWhatIsAlreadyOnTheList` | Mengen umrechnen (Brüche, Bereiche, Tausenderpunkt), Zutaten auf der Einkaufsliste zusammenzählen, Rückgängig |
| `RecipeTest.theAssistantSavesRecipesInEveryShape` | Zutaten als Liste, Namen oder Text; Unbrauchbares wird abgelehnt; Backup |
| `AndroidTtsTest.aPersonalityBringsItsOwnVoice`, `theVoiceFitsLanguageAndGenderAndStaysOnThePhone` | Stimme passend zur Persönlichkeit, Auswahl unter den Stimmen von Android |
| `AndroidTtsTest.androidsVoiceNeedsNoDownload`, `soundOfAnyRateIsPlayedAtTheRightPitch` | Kein Download für Androids Stimme, Umrechnen des Tons |
| `LanguageTest.everyScreenAndDialogIsEnglish` | Oberfläche auf Englisch: alle Tabs, Menüs und die meisten Dialoge ohne ein deutsches Wort, Wechsel zurück auf Deutsch |
| `LanguageTest.theAssistantIsToldEverythingInEnglish`, `remindersAreEnglish` | Prompt, Tools, Fehlermeldungen, Ansagen, Widget und Erinnerungen auf Englisch |
| `LanguageTest.thePhoneDecidesUntilTheUserChooses`, `oldChatsKeepTheirErrorsAndSourcesInBothLanguages` | Vorgabe vom Handy, gespeicherte Wahl, Chats aus der anderen Sprache |
| `LanguageTest.englishIsSpelledOutForTheVoice`, `anythingCanBeSpokenWithoutCrashing`, `englishSentencesEndWhereTheyShould` | Vorlesen auf Englisch: Zahlen, Uhrzeiten, Daten, Satzenden, Denkpausen |
| `NutritionTest.*` | Validierung, ein Gewicht je Tag, Summen, Umrechnen, Antworten von Open Food Facts mit ihren Macken, Tools der KI |
| `NutritionScreenTest.foodAndWeightAreTracked` | Oberfläche: suchen, Menge ändern, zuletzt Gegessenes ohne Netz, Ziele, Gewicht |
| `NoteEditorTest.notesAreSavedOnTabChangeAndWhenLeavingTheApp` | Oberfläche: Notizen speichern von selbst, Änderungen der KI bleiben |
| `RecipeScreenTest.anOpenRecipeFollowsWhatTheAssistantChanges` | Oberfläche: Ein offenes Rezept und sein Editor vertragen Änderungen der KI, richtige Mengen auf der gewählten Einkaufsliste |
| `CallTest.streamsOfPickyProvidersKeepEveryToolCall`, `StoreTest.aMovedReminderEndsThePostponedOne` | Tool-Aufrufe ohne Nummer oder mit leerer id, verlegte Erinnerungen |
| `MarkdownTest.unknownLinksShowTheirAddress` | Links zu unbekannten oder vorgetäuschten Adressen zeigen die Adresse |
| `MarkdownTest.aCodeBlockOnOneLineKeepsItsText` | Codeblock in einer Zeile |
| `MarkdownTest.rendersCommonLlmMarkdown` | Überschrift, Listen, fett, Code, Codeblock, Link-Annotation, `2*3*4` bleibt unformatiert |
| `MarkdownTest.addressesAreClickableWithoutTrailingPunctuation` | Nackte Adressen und Links mit Klammern, ohne Satzzeichen am Ende |

Alle außer `MarkdownTest` laufen mit **Robolectric**, weil sie Android-Funktionen brauchen. Beim ersten Lauf lädt Robolectric einmalig die Android-Laufzeit (`android-all`) aus Maven Central.

**Nicht automatisiert getestet** und nur manuell auf dem Gerät prüfbar: der Rest der Oberfläche, echte LLM-Anbieter, die Live-Suche, PDF-Ausgabe, Bildverarbeitung, der Strichcode-Scanner, ob Android Alarme pünktlich auslöst, das Widget auf dem Startbildschirm sowie Spracheingabe und Telefonat (Mikrofon, Modell-Download, native Erkennung und Stimme, Lautsprecher). Die native Bibliothek läuft nur auf Android, nicht in JVM-Tests.

---

## Build und Abhängigkeiten

**Voraussetzungen:** JDK 17, Android SDK mit Platform 35 und Build-Tools 34, dazu NDK 30.0.16248370 und CMake 3.22.1 für die Spracheingabe (lädt Gradle beim ersten Build selbst nach, wenn die SDK-Lizenzen akzeptiert sind). Liegt das SDK nicht am Standardort, gehört der Pfad als `sdk.dir=…` in `local.properties`. Gebaut wird für arm64 (Handys) und x86_64 (Emulator).

```powershell
.\gradlew.bat assembleRelease
adb install -r app\build\outputs\apk\release\app-release.apk
```

`assembleDebug` baut eine Version zur Fehlersuche (deutlich größer und langsamer). Der erste Build dauert deutlich länger, weil er die Sprach-Engine für beide Architekturen kompiliert. Ihre Zwischendateien liegen in `~/.planer-cxx`, weil tiefe Projektpfade unter Windows sonst das 260-Zeichen-Limit sprengen.

**Schlüssel:** Beide Versionen brauchen den Signaturschlüssel von Tellday. Er liegt außerhalb des Repos, eine Zeile in `~/.gradle/gradle.properties` zeigt auf die Datei mit den Angaben dazu:

```properties
tellday.keystore=D:/Pfad/zu/tellday-keystore.properties
```

Darin stehen `storeFile` (relativ zu dieser Datei), `storePassword`, `keyAlias` und `keyPassword`. Fehlt die Zeile oder eine der Dateien, bricht der Build sofort mit „Signaturschlüssel fehlt“ ab, statt eine APK zu bauen, die kein Update sein kann. `testDebugUnitTest` läuft auch ohne.

> **Schlüssel sichern:** Android nimmt Updates nur mit demselben Schlüssel an. Geht die Datei verloren, muss die App deinstalliert werden, und ihre Daten sind weg. Deshalb eine Kopie außerhalb des PCs aufbewahren.

| Komponente | Version |
|------------|---------|
| Gradle (Wrapper) | 8.11.1 |
| Android Gradle Plugin | 8.7.3 |
| Kotlin + Compose-Compiler-Plugin | 2.1.0 |
| JDK | 17 |
| NDK / CMake | 30.0.16248370 / 3.22.1 |
| transcribe.cpp | übernommen, Commit siehe `cpp/transcribe.cpp/VENDORED_FROM` |
| articulino.cpp | übernommen, Commit siehe `cpp/articulino.cpp/VENDORED_FROM` |
| compileSdk / targetSdk / minSdk | 35 / 35 / 29 |
| Compose BOM | 2024.12.01 (Material 3, material-icons-core) |
| activity-compose | 1.9.3 |
| ZXing Android Embedded | 4.3.0 |
| Test: JUnit / Robolectric | 4.13.2 / 4.14.1 |

Release-Build: signiert mit demselben Schlüssel wie der Debug-Build (siehe oben), damit sich beide übereinander installieren lassen. R8 lässt ungenutzten Bibliothekscode weg; die Tests prüfen nur die unverkleinerte Debug-Version, nach größeren Änderungen deshalb die Release-APK kurz von Hand ausprobieren. Der Schlüssel hat das Standardpasswort von Android. Für einen Verkauf oder den Play Store sollte ein eigener her, und zwar vor der ersten Weitergabe: Danach lässt er sich für installierte Apps nicht mehr einfach wechseln.

**Lizenzen:** Eigene Teile stehen unter der PolyForm Strict License ([LICENSE.md](../LICENSE.md)), fremde unter ihrer eigenen ([NOTICE.md](../NOTICE.md)). Die Lizenztexte der fremden Teile liegen in `app/src/main/assets/THIRD-PARTY-NOTICES.md` und damit auch in jeder APK, denn MIT und Apache 2.0 verlangen sie bei der Weitergabe. Kommt eine Bibliothek oder ein Sprachmodell dazu, dort ergänzen.

---

## Bekannte Grenzen (Shortcuts)

Bewusste Vereinfachungen. Die meisten sind im Code mit `shortcut:` markiert.

| Stelle | Grenze | Umstellen, wenn … |
|--------|--------|-------------------|
| `search()` | Liest das HTML von DuckDuckGo aus und bricht bei Layoutänderung oder Drosselung | Suche unzuverlässig wird → SearXNG/Brave/Tavily-API |
| `Chat.fitting` | Tokens sind geschätzt (3 Zeichen je Token, 1.500 je Bild); was nicht ins Kontextfenster passt, fällt weg | Schätzung zu ungenau → Tokenizer des Modells; Älteres wichtig → zusammenfassen |
| `requirePublic()` | Prüft vor der Verbindung; ein Name, der danach auf eine lokale IP zeigt (DNS-Rebinding), käme durch | das stört → die geprüfte IP selbst verbinden |
| `markdown()` | Keine Tabellen, Zitate, verschachtelte Formatierung | Modelle oft Tabellen liefern → Markdown-Bibliothek |
| `chats/*.json` | Nur die letzten 3 Nutzer-Nachrichten eines Chats behalten ihr Bild | alte Bilder sichtbar bleiben sollen → Bilder separat speichern |
| Spracheingabe | Erst aufnehmen, dann erkennen, kein Live-Text während des Sprechens; max. 120 s | Live-Anzeige gewünscht → Streaming-API von transcribe.cpp (`transcribe_stream_begin`) |
| Spracheingabe | Nur arm64-v8a und x86_64 gebaut | ältere 32-Bit-Geräte unterstützt werden sollen → `armeabi-v7a` in `abiFilters` |
| `unfinished()` | Rät am letzten Wort und an den Satzzeichen der Spracherkennung, ob noch etwas kommt; eine Denkpause nach einem fertigen Satz erkennt es nicht | das öfter unterbricht → `Endpointer.PAUSE` verlängern oder einstellbar machen |
| `Endpointer` | Unterscheidet nicht zwischen Stimme und anderem Lärm; bei Musik endet der Satz erst durch Antippen | das im Alltag stört → Silero VAD |
| Telefonat | Kein Unterbrechen per Stimme, nur im Vordergrund, kein Bluetooth-Mikrofon | gewünscht → Echounterdrückung (`VOICE_COMMUNICATION`), Vordergrunddienst mit Typ `microphone` |
| `speakable()` | Kennt gängige Schreibweisen, keine Brüche, römischen Zahlen oder gebeugten Zahlwörter („einem“) | etwas falsch vorgelesen wird → Regel ergänzen |
| `charsetOf()` | Beachtet nur die Kodierung, die der Server nennt, nicht `<meta charset>` | Seiten mit kaputten Umlauten auffallen → auch das HTML auswerten |
| Datenbank | Kein Schema-Versioning (`CREATE TABLE IF NOT EXISTS`) | sich das Schema ändert → `SQLiteOpenHelper` mit `onUpgrade` |

---

## Erweitern

**Neue Liste (z. B. „todos“)**

1. `Store.KINDS` und `Store.REQUIRED` ergänzen (ggf. Zusatzregel in `validate`).
2. In `TOOLS` (Agent.kt) die Felder in der Beschreibung von `add_item` nennen. Die `enum`s kommen aus `Store.KINDS`.
3. Neuen Tab in `App()` (Liste `tabs` + `when`) und eine Composable nach dem Muster von `CalendarTab` anlegen (mit mehreren Listen: `GroupTab` nutzen und `Store.GROUPS` ergänzen).
4. Test in `StoreTest` ergänzen.

**Neues Tool**

1. Definition in `TOOLS` ergänzen.
2. Fall in `Agent.runTool` ergänzen (Exceptions werden dort schon abgefangen).
3. Anzahl in `StoreTest.toolDefinitionsAreValidJson` anpassen.
4. In [AGENT.md](AGENT.md#tools) dokumentieren.

**System-Prompt ändern:** `Agent.system()`, immer in beiden Sprachen.

**Neuer Text:** `tr("Deutsch", "English")` direkt an der Stelle, an der er gebraucht wird. Nicht in Konstanten ablegen, sie behielten die Sprache vom Start. In `res/values/strings.xml` und `res/values-de` steht nur, was Android selbst anzeigt.

**Weiteres Sprachmodell:** In `Voice.kt` einen Eintrag in `SpeechModel` ergänzen. Die SHA-256 steht in der Hugging-Face-API (`/api/models/<repo>/tree/main`, Feld `lfs.oid` der Datei; das äußere `oid` ist nur eine SHA-1). Verfügbare Modelle stehen in `docs/models/` des transcribe.cpp-Repositorys.

**Weitere Stimme:** Eine saubere Aufnahme von 5 bis 8 s mit Einverständnis der sprechenden Person nach `assets/voices` legen, in `CallVoice` eintragen und in `THIRD-PARTY-NOTICES.md` nennen. Umwandeln: `ffmpeg -i in.wav -ac 1 -ar 24000 -map_metadata -1 -fflags +bitexact -flags:a +bitexact -c:a pcm_s16le name.wav`.

**transcribe.cpp aktualisieren:** Die Ordner `CMakeLists.txt`, `cmake/`, `include/`, `src/`, `ggml/` und die Lizenzdateien aus dem Upstream-Repo nach `app/src/main/cpp/transcribe.cpp/` kopieren und `VENDORED_FROM` aktualisieren. Die GPU-Backend-Ordner unter `ggml/src/` außer `ggml-cpu` und die Ordner `ggml/{examples,tests,docs,ci,scripts}` wieder weglassen. Meldet der Linker für arm64 fehlende `ggml_…`-Funktionen, `asr4all_stubs.cpp` anpassen; braucht asr4all sie nicht mehr, die Datei löschen. Danach prüfen, ob sich die C-API in `include/transcribe.h` geändert hat.
