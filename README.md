# Tellday

Android-App zur persönlichen Planung mit eingebautem KI-Assistenten. Aufgaben, Einkaufsliste, Fitnessplan, Kalender und Notizen lassen sich von Hand pflegen **oder** komplett über den Chat mit dem KI-Agenten bedienen. Der Agent wird über eine beliebige **OpenAI-kompatible Schnittstelle** angebunden (OpenAI, Azure-/OpenRouter-Gateways, Ollama, LM Studio, vLLM …), kann im Web recherchieren und PDF- oder TXT-Dateien erzeugen.

## Funktionen

| Tab | Inhalt |
|-----|--------|
| **Heute** | Termine, Training und offene Einkäufe von heute, dazu alle Aufgaben mit Fälligkeit und Erinnerung. Auch als Widget für den Startbildschirm. |
| **Chat** | Unterhaltung mit dem KI-Agenten. Spracheingabe offline (Deutsch/Englisch), Bilder mitschicken (z. B. Foto eines Rezepts oder Zettels). Antworten mit Markdown, Links anklickbar, erzeugte Dateien direkt öffnen. |
| **Einkauf** | Mehrere Einkaufslisten mit Mengen, Abhaken und „Erledigte löschen“. |
| **Fitness** | Mehrere Trainingspläne, jeder als Woche (Mo–So) mit Übungen aus einem Katalog, Sätzen, Wiederholungen und Gewicht. |
| **Kalender** | Monatsansicht, Termine pro Tag, wiederkehrende Termine, Erinnerung „X Minuten vorher“ als Push-Benachrichtigung. |
| **Notizen** | Freie Notizen mit Titel und Text, durchsuchbar. |

Außerdem:

- „Rückgängig“ nach jedem Löschen und für alles, was die KI geändert hat.
- Gedächtnis: Was die KI dauerhaft über dich wissen soll, gilt in allen Chats.
- Lokale Push-Benachrichtigungen (Termin-Erinnerungen, Hinweise des Agenten, gespeicherte Dateien), ohne Server oder Firebase.
- Websuche (DuckDuckGo) und Abruf von Webseiten durch den Agenten.
- Dateiausgabe als PDF oder TXT in den öffentlichen Ordner **Download**.
- Daten lokal in SQLite, Chatverlauf bleibt über Neustarts erhalten.
- Spracheingabe komplett auf dem Gerät mit [transcribe.cpp](https://gitlab.futo.org/keyboard/transcribe.cpp) und wählbarem Modell: Whisper base (85 MB), Whisper small (270 MB), Whisper medium (504 MB) oder Parakeet v3 (485 MB). Es wird beim ersten Gebrauch geladen. Die App warnt, wenn das Handy für ein Modell zu schwach ist.

## Dokumentation

| Datei | Für wen | Inhalt |
|-------|---------|--------|
| [docs/BEDIENUNG.md](docs/BEDIENUNG.md) | Nutzer | Einrichtung der KI und Bedienung aller Tabs |
| [docs/AGENT.md](docs/AGENT.md) | Nutzer & Entwickler | KI-Schnittstelle, Anbieter-Beispiele, Tools des Agenten, Beispiel-Prompts |
| [docs/ARCHITEKTUR.md](docs/ARCHITEKTUR.md) | Entwickler | Aufbau des Codes, Datenhaltung, Benachrichtigungen, Tests, bekannte Grenzen |

## Voraussetzungen

- Android-Gerät oder Emulator mit **Android 10 (API 29)** oder neuer
- Zum Bauen: **JDK 17** und **Android SDK** mit Platform 35 und Build-Tools 35
  (am einfachsten über Android Studio; die Befehlszeile reicht aber auch).
  Für die Spracheingabe zusätzlich **NDK 30.0.16248370** und **CMake 3.22.1**. Gradle lädt beide beim ersten Build selbst nach, sofern die SDK-Lizenzen akzeptiert sind. Die nativen Zwischendateien landen in `~/.planer-cxx`, weil tiefe Projektpfade unter Windows sonst das 260-Zeichen-Limit sprengen.
- Gerät mit **arm64** (praktisch alle aktuellen Handys) oder ein **x86_64**-Emulator. Andere Architekturen werden nicht gebaut.
- Zugang zu einem OpenAI-kompatiblen Endpunkt mit einem Modell, das **Tool-Calling** (function calling) beherrscht. Zum Senden von Bildern muss das Modell außerdem Bilder verstehen (Vision).

## Bauen

Mit Android Studio: Projektordner öffnen, warten bis Gradle synchronisiert hat, dann **Run ▶**.

Auf der Kommandozeile (Windows PowerShell, im Projektordner):

```powershell
.\gradlew.bat assembleRelease
```

Die fertige APK liegt danach unter `app\build\outputs\apk\release\app-release.apk`. `assembleDebug` baut stattdessen eine Version zur Fehlersuche (größer und langsamer).

> **Schlüssel sichern:** Beide Versionen sind mit `~/.android/debug.keystore` signiert. Android nimmt Updates nur mit demselben Schlüssel an. Geht die Datei verloren, muss die App deinstalliert werden, und ihre Daten sind weg. Deshalb eine Kopie außerhalb des PCs aufbewahren.

Der erste Build dauert deutlich länger: Die Sprach-Engine (C/C++) wird für zwei Architekturen kompiliert, immer optimiert (`Release`), auch im Debug-Build.

Benötigt Gradle ein SDK, das nicht unter dem Standardpfad liegt, gehört der Pfad in `local.properties` (wird nicht eingecheckt):

```properties
sdk.dir=C\:/Pfad/zum/Android/Sdk
```

### Tests

```powershell
.\gradlew.bat testDebugUnitTest
```

Die Unit-Tests laufen auf der JVM (SQLite über Robolectric) und prüfen Datenhaltung, Validierung, Agent-Schleife, Erinnerungen, Tool-Definitionen und Markdown-Darstellung. Details in [docs/ARCHITEKTUR.md](docs/ARCHITEKTUR.md#tests).

## Installieren

Per USB-Debugging oder im Emulator:

```powershell
adb install -r app\build\outputs\apk\release\app-release.apk
```

Alternativ die APK aufs Gerät kopieren und dort öffnen („Installation aus unbekannten Quellen“ für den Dateimanager erlauben).

Beim ersten Start fragt die App nach der Erlaubnis für Benachrichtigungen und öffnet die Eingabe der KI-Schnittstelle. Siehe [docs/BEDIENUNG.md](docs/BEDIENUNG.md#erster-start).

## Projektstruktur

```
├── README.md                  ← diese Datei
├── docs/                      ← Dokumentation
├── build.gradle.kts           ← Plugin-Versionen (AGP 8.7, Kotlin 2.1)
├── settings.gradle.kts
├── gradle.properties
├── gradlew / gradlew.bat      ← Gradle-Wrapper (8.11.1)
└── app/
    ├── build.gradle.kts       ← App-Konfiguration und Abhängigkeiten
    └── src/
        ├── main/
        │   ├── AndroidManifest.xml
        │   ├── res/                 ← App-Symbol, Widget
        │   ├── cpp/
        │   │   ├── CMakeLists.txt    ← nativer Build
        │   │   ├── voice.cpp         ← JNI-Brücke zur Sprach-Engine
        │   │   ├── asr4all_stubs.cpp ← Platzhalter für einen ungenutzten Teil der Engine (arm64)
        │   │   └── transcribe.cpp/   ← Sprach-Engine (MIT, unverändert übernommen)
        │   └── java/app/planer/
        │       ├── MainActivity.kt   ← komplette Oberfläche (Compose)
        │       ├── Store.kt          ← Datenhaltung (SQLite), Serien, Rückgängig
        │       ├── TodayWidget.kt    ← Widget für den Startbildschirm
        │       ├── Agent.kt          ← KI-Agent, Tools, Websuche, Dateien
        │       ├── Voice.kt          ← Spracheingabe: Aufnahme, Modell-Download, Erkennung
        │       ├── Notify.kt         ← Benachrichtigungen, Erinnerungen, Vordergrunddienst, App-Start
        │       └── Markdown.kt       ← Markdown → formatierter Text
        └── test/java/app/planer/     ← Unit-Tests
```

## Technik auf einen Blick

- Kotlin, Jetpack Compose (Material 3), eine Activity
- Keine Bibliotheken für Netzwerk, JSON, Datenbank oder PDF: es kommen nur Android-Bordmittel zum Einsatz
  (`HttpURLConnection`, `org.json`, `SQLiteDatabase`, `PdfDocument`, `AlarmManager`, `MediaStore`, `AudioRecord`)
- Spracherkennung nativ: transcribe.cpp + ggml (C/C++, per CMake/NDK), angebunden über eine kleine JNI-Datei
- minSdk 29, targetSdk/compileSdk 35

## Lizenzen von Drittkomponenten

| Komponente | Lizenz | Wo |
|------------|--------|----|
| transcribe.cpp (inkl. ggml, miniz) | MIT | `app/src/main/cpp/transcribe.cpp/LICENSE`, `THIRD-PARTY-LICENSES.md` |
| Whisper base, small (GGUF, Q8_0) und medium (GGUF, Q4_K_M) | Apache-2.0 laut Modellkarte (Original von OpenAI) | wird zur Laufzeit von Hugging Face geladen |
| Parakeet TDT 0.6b v3 von NVIDIA (GGUF, Q4_K_M) | CC BY 4.0 laut Modellkarte | wird zur Laufzeit von Hugging Face geladen |

Aus der FUTO-Voice-Input-App (FUTO Source First License, nur nicht-kommerziell) wurde **kein** Code übernommen, nur die MIT-lizenzierte Engine, auf der sie aufbaut.

## Datenschutz und Sicherheit (Kurzfassung)

- Sprachaufnahmen verlassen das Gerät nicht. Die Erkennung läuft lokal, nur der erkannte Text landet im Eingabefeld.
- Alle Einträge bleiben auf dem Gerät. An den KI-Anbieter gehen nur der Chatverlauf (inkl. gesendeter Bilder) und die Daten, die der Agent über Tools liest.
- Der API-Key liegt im privaten App-Speicher (SharedPreferences), **nicht verschlüsselt**.
- Unverschlüsselte `http://`-Endpunkte sind erlaubt (für lokale LLM-Server im eigenen Netz). Dann geht auch der API-Key im Klartext übers Netz. Für Anbieter im Internet immer `https://` verwenden.

Mehr dazu in [docs/ARCHITEKTUR.md](docs/ARCHITEKTUR.md#sicherheit).
