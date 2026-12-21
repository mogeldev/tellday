# Bedienung

Diese Anleitung beschreibt die App aus Nutzersicht: Einrichtung, die fünf Tabs und die Benachrichtigungen.

## Inhalt

- [Erster Start](#erster-start)
- [Chat](#chat)
- [Einkauf](#einkauf)
- [Fitness](#fitness)
- [Kalender](#kalender)
- [Notizen](#notizen)
- [Benachrichtigungen](#benachrichtigungen)
- [Dateien (PDF/TXT)](#dateien-pdftxt)
- [Daten, Backup, Zurücksetzen](#daten-backup-zurücksetzen)
- [Fehlerbehebung](#fehlerbehebung)

---

## Erster Start

1. **Benachrichtigungen erlauben.** Ab Android 13 fragt die App beim Start danach. Ohne diese Erlaubnis gibt es keine Termin-Erinnerungen und keine Hinweise vom Agenten. Nachträglich: *Einstellungen → Apps → Tellday → Benachrichtigungen*.
2. **KI-Schnittstelle einrichten.** Der Dialog „KI-Schnittstelle“ öffnet sich beim ersten Start automatisch und ist später über das Zahnrad im Chat-Tab erreichbar.

| Feld | Bedeutung | Standard |
|------|-----------|----------|
| Base-URL | Basisadresse der OpenAI-kompatiblen API, **ohne** `/chat/completions` | `https://api.openai.com/v1` |
| API-Key | Schlüssel des Anbieters. Bei lokalen Servern ohne Anmeldung leer lassen. | leer |
| Modell | Modellname, wie ihn der Anbieter erwartet | `gpt-4o-mini` |

Die Base-URL muss mit `http://` oder `https://` beginnen, sonst bleibt „Speichern“ gesperrt. Konkrete Beispiele für OpenAI, Ollama, LM Studio und andere stehen in [AGENT.md](AGENT.md#anbieter-einrichten).

> Das Modell muss **Tool-Calling** (function calling) unterstützen. Sonst kann der Agent zwar antworten, aber keine Einträge anlegen, nicht suchen und keine Dateien erzeugen.

---

## Chat

Der Chat-Tab ist die Zentrale: Alles, was die anderen Tabs können, kann der Agent auch, und zusätzlich recherchieren und Dateien erzeugen.

**Bedienung**

- Nachricht unten eingeben und auf den Pfeil tippen. Während der Agent arbeitet, läuft ein Fortschrittsbalken und Senden ist gesperrt.
- **Diktieren:** Auf das Mikrofon neben ⊕ tippen, sprechen, erneut tippen. Der erkannte Text wird ans Eingabefeld angehängt und kann vor dem Senden korrigiert werden. Siehe [Spracheingabe](#spracheingabe).
- **Bild mitschicken:** Auf **⊕** links neben dem Eingabefeld tippen und ein Bild wählen. Über dem Eingabefeld erscheint „Bild angehängt“, mit ✕ lässt es sich wieder entfernen. Text dazu ist optional. Das Bild erscheint danach in deiner Nachricht. Siehe [Bilder](#bilder).
- Werkzeugaufrufe des Agenten erscheinen als kleine graue Zeilen (z. B. `⚙ add_item`, `⚙ web_search`). So ist nachvollziehbar, was er getan hat.
- Antworten werden mit Markdown formatiert: Überschriften, Listen, **fett**, *kursiv*, `Code`, Codeblöcke und Links. Links lassen sich antippen.
- Antworttext lässt sich durch langes Drücken markieren und kopieren.
- Erzeugt der Agent eine Datei, erscheint im Verlauf ein Chip **„Öffnen: Download/…“**.
- **↻ (Neuer Chat)** löscht den Verlauf. Die Einträge in den Listen bleiben erhalten.
- **⚙ (Zahnrad)** öffnet die KI-Einstellungen.

**Verlauf**

Der Chatverlauf wird gespeichert und ist nach einem Neustart wieder da. An die KI geschickt werden jeweils nur die **letzten 20 Runden** (eine Runde = eine Nachricht von dir plus alles, was der Agent darauf tut). Ältere Nachrichten bleiben sichtbar, der Agent „vergisst“ sie aber.

**Fehler**

Schlägt eine Anfrage fehl (kein Netz, falscher Key, Modell unbekannt), erscheint eine rote Fehlermeldung über dem Eingabefeld. Deine Nachricht bleibt im Verlauf. Änderungen, die der Agent bis zum Fehler schon gemacht hat (z. B. ein angelegter Termin), bleiben bestehen und stehen weiter im Verlauf. Schreib einfach „mach weiter“, der Agent weiß dann, was schon erledigt ist.

Ein einzelner Auftrag ist auf **12 Arbeitsschritte** begrenzt (ein Schritt = eine Anfrage an die KI). Wird die Grenze erreicht, erscheint „Abgebrochen nach 12 Schritten“.

**Beispiele**

- „Setz Milch, 6 Eier und Haferflocken auf die Einkaufsliste.“
- „Erstelle mir einen Ganzkörperplan für Mo, Mi und Fr mit je 4 Übungen.“
- „Trag nächsten Dienstag um 14:30 Zahnarzt ein und erinnere mich eine Stunde vorher.“
- „Such nach einem Rezept für Linsencurry, schreib die Zutaten auf die Einkaufsliste und speichere das Rezept als PDF.“
- „Fasse meine Notizen zum Projekt als TXT zusammen.“

Weitere Beispiele in [AGENT.md](AGENT.md#beispiel-prompts).

### Spracheingabe

Die Spracherkennung läuft **komplett auf dem Gerät**, ohne Internet und ohne Cloud. Sie versteht **Deutsch und Englisch** und erkennt die Sprache selbst.

**Erster Gebrauch**

1. Mikrofon antippen und die Mikrofon-Berechtigung erlauben.
2. Die App lädt einmalig das Sprachmodell (**85 MB**, Whisper base). Über dem Eingabefeld steht „Lade Sprachmodell … %“. Am besten im WLAN. Danach ist kein Internet mehr nötig.
3. Das Modell wird nach dem Download per Prüfsumme kontrolliert. Ist es beschädigt, wird es verworfen. Einfach erneut tippen.

**Diktieren**

1. Mikrofon antippen. Es färbt sich rot, über dem Eingabefeld steht „Aufnahme läuft – zum Beenden erneut tippen“.
2. Sprechen (höchstens **2 Minuten**, dann endet die Aufnahme automatisch).
3. Erneut antippen. „Erkenne Sprache…“ erscheint. Je nach Gerät und Länge dauert das einige Sekunden.
4. Der Text wird ans Eingabefeld angehängt. Prüfen, ggf. korrigieren, senden.

**Tipps**

- Kurze Antipper unter einer halben Sekunde werden ignoriert.
- Diktieren funktioniert auch mit angehängtem Bild.
- Eigennamen und Fachbegriffe erkennt das kleine Modell nicht immer richtig. Vor dem Senden kurz drüberlesen.
- Während der Aufnahme im Chat-Tab bleiben. Wer den Tab wechselt, verliert den erkannten Text.
- Mikrofon-Berechtigung später entziehen: *Einstellungen → Apps → Tellday → Berechtigungen*.

### Bilder

Der Agent kann Bilder lesen, z. B. Fotos von Einkaufszetteln, Rezepten, Trainingsplänen, Flyern mit Terminen oder Notizen auf Papier.

- Ein Bild pro Nachricht. Die Auswahl läuft über den Foto-Picker von Android, die App braucht keinen Zugriff auf die ganze Galerie.
- Das Bild wird vor dem Senden auf höchstens 1024 Pixel (längste Seite) verkleinert. Sehr kleine Schrift kann dadurch unleserlich werden: Dann nur den relevanten Ausschnitt fotografieren.
- Das eingestellte Modell muss Bilder verstehen (Vision), z. B. `gpt-4o-mini`. Kann es das nicht, kommt meist `Fehler: HTTP 400`.
- Nur die Bilder deiner letzten 3 Nachrichten bleiben im Chat. Ältere werden durch „[Bild]“ ersetzt. „Neuer Chat“ löscht alle.

Beispiele:

- *[Foto eines Rezepts]* „Setz die Zutaten für 4 Personen auf die Einkaufsliste.“
- *[Foto eines Flyers]* „Trag die Veranstaltung in den Kalender ein, Erinnerung einen Tag vorher.“
- *[Foto eines Trainingsplans]* „Übernimm den Plan in meinen Fitnessplan.“
- *[Foto einer handschriftlichen Notiz]* „Schreib das ab und speichere es als Notiz.“

---

## Einkauf

- **Hinzufügen:** Artikel ins Feld „Artikel“ tippen und auf **+**.
- **Abhaken:** Checkbox links. Erledigte Artikel werden durchgestrichen.
- **Löschen:** Mülleimer rechts, oder oben **„Erledigte löschen“** für alle abgehakten auf einmal.
- **Menge:** Der Agent kann zu einem Artikel eine Menge (`qty`, z. B. „2 kg“) speichern. Sie erscheint unter dem Namen. In der Oberfläche lässt sich die Menge nicht direkt eingeben, das geht nur über den Chat.

---

## Fitness

Der Plan ist nach Wochentagen gruppiert (Mo–So). Tage ohne Übungen werden ausgeblendet.

- **Hinzufügen:** **+** oben rechts. Im Dialog:
  - Übung aus dem Katalog wählen (Knopf mit ▾)
  - Wochentag antippen
  - Sätze, Wiederholungen und Gewicht in kg eintragen, alle optional. Gewicht geht mit Komma oder Punkt (`2,5`).
- **Bearbeiten:** Eintrag antippen. Derselbe Dialog öffnet sich mit den bisherigen Werten.
- **Gewicht entfernen:** Feld „kg“ leeren und speichern.
- **Löschen:** Mülleimer rechts.

**Übungskatalog:** Kniebeuge, Kreuzheben, Bankdrücken, Schulterdrücken, Klimmzüge, Rudern (Langhantel), Liegestütze, Dips, Ausfallschritte, Beinpresse, Bizepscurls, Trizepsdrücken, Plank, Crunches, Burpees, Seilspringen, Laufen, Radfahren, Rudergerät, Dehnen.

Der Agent kann auch Übungen außerhalb des Katalogs eintragen (z. B. „Hip Thrust“). Sie werden normal angezeigt. Beim Bearbeiten in der Oberfläche bleibt der Name erhalten, solange man keine andere Übung wählt.

---

## Kalender

**Monatsansicht**

- Mit ‹ und › zwischen den Monaten blättern.
- Tage mit Terminen tragen einen kleinen Punkt.
- Einen Tag antippen: Darunter erscheinen seine Termine, nach Uhrzeit sortiert.

**Termine**

- **Hinzufügen:** **+** neben der Tagesüberschrift. Vorbelegt sind der gewählte Tag, 09:00 Uhr und eine Erinnerung 15 Minuten vorher.
- **Felder:**
  - *Titel* (Pflicht)
  - *Datum* im Format `JJJJ-MM-TT`, z. B. `2026-12-24`
  - *Uhrzeit* im Format `HH:mm`, z. B. `9:30` oder `09:30`
  - *Erinnerung*: Minuten vorher. **Leer = keine Erinnerung**, `0` = zur Startzeit.
  - *Notiz* (optional)
- **Bearbeiten:** Termin antippen. Auch das Datum lässt sich ändern, der Termin wandert dann auf den neuen Tag.
- **Löschen:** Mülleimer rechts. Eine bereits geplante Erinnerung kommt danach nicht mehr.

In der Liste zeigt 🔔 an, wie viele Minuten vorher erinnert wird.

---

## Notizen

- **Neue Notiz:** **+** oben rechts. Der Text ist Pflicht, der Titel optional.
- **Bearbeiten:** Notiz antippen.
- **Löschen:** Mülleimer rechts.
- Die neueste Notiz steht oben. Ohne Titel dient die erste Textzeile als Überschrift.

---

## Benachrichtigungen

Die App verschickt Benachrichtigungen lokal auf dem Gerät, ohne Server:

| Anlass | Inhalt | Antippen öffnet |
|--------|--------|-----------------|
| Termin-Erinnerung | Titel und „Termin um HH:mm“ | die App |
| Agent ruft `notify` auf | Titel und Text vom Agenten | die App |
| Datei gespeichert | „Datei gespeichert – Download/name“ | die Datei in einer passenden App |

**Zuverlässigkeit der Erinnerungen**

- Erinnerungen werden als exakte Alarme geplant und kommen auch im Energiesparmodus pünktlich.
- Nach einem **Neustart des Geräts** und bei jedem Öffnen der App (z. B. nach „Beenden erzwingen“) plant die App alle künftigen Erinnerungen automatisch neu.
- War das Gerät zur Erinnerungszeit aus, kommt die Erinnerung nach dem Einschalten, sofern der Termin noch bevorsteht.
- Nach einem Wechsel der Zeitzone gelten Termine in der neuen Ortszeit, die Erinnerungen passen sich an.
- Erinnerungen, deren Zeitpunkt beim Anlegen schon vorbei ist, werden nicht geplant.
- Einige Hersteller (z. B. mit aggressivem Akku-Management) beenden Apps im Hintergrund. Falls Erinnerungen ausbleiben: *Einstellungen → Apps → Tellday → Akku → Nicht optimieren/Unbeschränkt*.

---

## Dateien (PDF/TXT)

Der Agent speichert Dateien über das Tool `create_file` im öffentlichen Ordner **Download** des Geräts:

- Die Dateiendung bestimmt das Format: `.pdf` oder `.txt`. Ohne passende Endung wird `.txt` angehängt.
- PDFs haben A4-Seiten mit Fließtext in 11 pt und werden automatisch umbrochen. Markdown wird im PDF **nicht** formatiert, sondern als reiner Text gesetzt.
- Gibt es den Dateinamen schon, vergibt Android automatisch einen neuen (z. B. `Rezept (1).pdf`).
- Öffnen über den Chip im Chat, über die Benachrichtigung oder über die Dateien-App.

---

## Daten, Backup, Zurücksetzen

- Einträge, Chatverlauf und Einstellungen liegen ausschließlich im privaten Speicher der App. Details in [ARCHITEKTUR.md](ARCHITEKTUR.md#datenhaltung).
- **Kein Sync** zwischen Geräten. Ist die Android-Datensicherung (Google One/Gerätesicherung) aktiv, werden die App-Daten dort üblicherweise mitgesichert (ohne das Sprachmodell, das lädt die App bei Bedarf neu).
- **Alles zurücksetzen:** *Einstellungen → Apps → Tellday → Speicher → Daten löschen*. Das entfernt Einträge, Chat, Einstellungen und das Sprachmodell (wird bei Bedarf neu geladen). Dateien im Download-Ordner bleiben.
- **Deinstallieren** löscht die App-Daten ebenfalls, die Dateien im Download-Ordner bleiben.

---

## Fehlerbehebung

| Meldung / Verhalten | Ursache | Lösung |
|---------------------|---------|--------|
| `Fehler: HTTP 401` | API-Key fehlt oder ist falsch | Key in den Einstellungen prüfen |
| `Fehler: HTTP 404` | Base-URL falsch (z. B. `/chat/completions` angehängt oder `/v1` vergessen) | Base-URL laut [AGENT.md](AGENT.md#anbieter-einrichten) eintragen |
| `Fehler: HTTP 400 …model…` | Modellname unbekannt | genauen Modellnamen des Anbieters verwenden |
| `Fehler: HTTP 400 …tools…` | Modell/Server kann kein Tool-Calling | anderes Modell wählen |
| `Fehler: HTTP 400` nur mit Bild | Modell versteht keine Bilder | Vision-fähiges Modell wählen |
| `Fehler: …` direkt nach dem Senden eines Bildes | Bild konnte nicht gelesen werden (Format, Cloud-Datei nicht heruntergeladen) | anderes Bild oder Datei erst lokal speichern |
| `Fehler: Unable to resolve host` / `failed to connect` | kein Netz, oder lokaler Server nicht erreichbar | WLAN prüfen; bei lokalem Server dessen IP statt `localhost` verwenden |
| `Fehler: … timeout` | Modell antwortet zu langsam (über 3 Minuten) | kleineres/schnelleres Modell |
| Agent antwortet, legt aber nichts an | Modell nutzt keine Tools | Modell mit Tool-Calling wählen, Auftrag konkreter formulieren |
| „Keine Treffer (oder DuckDuckGo hat die Anfrage blockiert)“ | Suche gedrosselt oder Seitenaufbau geändert | später erneut versuchen, siehe [AGENT.md](AGENT.md#web_search) |
| Keine Erinnerung | Benachrichtigungen verboten oder Akku-Optimierung | siehe [Benachrichtigungen](#benachrichtigungen) |
| „Spracheingabe: Modell-Download: HTTP …“ / Netzwerkfehler | Kein Internet beim ersten Gebrauch, oder Hugging Face nicht erreichbar | später im WLAN erneut tippen |
| „Spracheingabe: Modell beschädigt (Prüfsumme)“ | Download abgebrochen oder verändert | erneut tippen, der Download startet neu |
| „Spracheingabe: Mikrofon nicht verfügbar“ | Eine andere App nutzt das Mikrofon (z. B. ein Anruf) | andere App beenden, erneut versuchen |
| Diktat sehr langsam | älteres Gerät, lange Aufnahme | kürzere Abschnitte diktieren |
