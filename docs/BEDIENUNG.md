# Bedienung

Diese Anleitung beschreibt die App aus Nutzersicht: Einrichtung, die sieben Tabs und die Benachrichtigungen.

## Inhalt

- [Erster Start](#erster-start)
- [Sprache](#sprache)
- [Heute](#heute)
- [Chat](#chat)
- [Einkauf](#einkauf)
- [Rezepte](#rezepte)
- [Fitness](#fitness)
- [Kalender](#kalender)
- [Notizen](#notizen)
- [Rückgängig](#rückgängig)
- [Benachrichtigungen](#benachrichtigungen)
- [Dateien (PDF/TXT)](#dateien-pdftxt)
- [Daten, Backup, Zurücksetzen](#daten-backup-zurücksetzen)
- [Fehlerbehebung](#fehlerbehebung)

---

## Erster Start

**Installieren und aktualisieren:** APK auf dem Handy antippen und „Installation aus unbekannten Quellen“ erlauben. Neue Versionen einfach über die alte installieren, die Daten bleiben erhalten.

1. **Benachrichtigungen erlauben.** Ab Android 13 fragt die App beim Start danach. Ohne diese Erlaubnis gibt es keine Termin-Erinnerungen und keine Hinweise vom Agenten. Nachträglich: *Einstellungen → Apps → Tellday → Benachrichtigungen*.
2. **KI-Schnittstelle einrichten.** Der Dialog „Neue KI-Schnittstelle“ öffnet sich automatisch, sobald du das erste Mal den Chat-Tab antippst. Für OpenAI, deploy.com, OpenRouter, DeepSeek, OpenCode Go und OpenCode tippst du oben auf den Namen und trägst nur noch den API-Key ein. Nach „Speichern“ und „Fertig“ wählst du das Modell. Später findest du alles auf jedem Tab unter **⚙ → KI-Schnittstellen**.

| Feld | Bedeutung | Standard |
|------|-----------|----------|
| Name | Frei wählbar, damit du mehrere Schnittstellen unterscheiden kannst | Adresse des Anbieters |
| Base-URL | Basisadresse der OpenAI-kompatiblen API, **ohne** `/chat/completions` | `https://api.openai.com/v1` |
| API-Key | Schlüssel des Anbieters. Bei lokalen Servern ohne Anmeldung leer lassen. | leer |

Die Base-URL muss mit `http://` oder `https://` beginnen, sonst bleibt „Speichern“ gesperrt. Konkrete Beispiele für Ollama, LM Studio und andere sowie Hinweise zu einzelnen Anbietern stehen in [AGENT.md](AGENT.md#anbieter-einrichten).

> Das Modell muss **Tool-Calling** (function calling) unterstützen. Sonst kann der Agent zwar antworten, aber keine Einträge anlegen, nicht suchen und keine Dateien erzeugen.

---

## Sprache

Unter **⚙ → Sprache / Language** stellst du die App auf **Deutsch** oder **Englisch**. Ohne eigene Wahl richtet sie sich nach der Sprache des Handys: Kann sie die nicht, ist sie englisch.

Die Wahl gilt sofort für alles:

- **Oberfläche**, Erinnerungen, Hinweise und das Widget
- **KI:** Sie antwortet in dieser Sprache, auch in Chats, die vorher in der anderen liefen.
- **Diktieren und Telefonieren:** Auf Englisch erwartet Whisper Englisch, auf Deutsch versteht es beides. Parakeet erkennt die Sprache immer selbst.
- **Stimme:** Sie spricht Englisch, auch Zahlen, Uhrzeiten und Datumsangaben. Neu laden musst du dafür nichts.

Deine Einträge bleiben, wie sie sind, auch Übungen wie „Kniebeuge“ und schon geschriebene Chats. Den Namen des Widgets in der Widget-Auswahl zeigt Android in der Sprache des Handys. Diese Anleitung nennt die deutschen Bezeichnungen.

---

## Heute

Die Startseite zeigt deinen Tag: Termine, Aufgaben, das Training aus dem gewählten Plan, deine Kalorien und wie viel noch einzukaufen ist. Training, Ernährung und Einkaufslisten öffnen sich beim Antippen.

**Aufgaben**

- **Neue Aufgabe:** **+** oben rechts. Nur der Name ist Pflicht. Fälligkeit, Wiederholung, Erinnerung (Tag und Uhrzeit) und Notiz sind optional.
- **Wiederkehrende Aufgaben** (↻), z. B. jeden Sonntag Blumen gießen oder alle 3 Monate den Filter wechseln: Nach dem Abhaken kommt die Aufgabe samt Erinnerung zum nächsten Termin wieder. Unten steht kurz, wann das ist, mit **Rückgängig** für den Fehltipp. Hast du mehrere Termine verpasst, geht es nach dem Abhaken mit dem nächsten nach heute weiter.
- Offene Aufgaben sind sortiert nach *Überfällig*, *Heute fällig*, *Demnächst* und *Ohne Datum*.
- **Erledigen:** Kästchen antippen. Erledigte ohne Wiederholung verschwinden hinter „Erledigte zeigen“, dort kannst du sie auch alle löschen. Für Erledigtes kommt keine Erinnerung mehr.
- **Bearbeiten:** Aufgabe antippen. **Löschen:** Mülleimer.

**Widget**

Startbildschirm lange drücken → *Widgets* → *Tellday* → auf den Startbildschirm ziehen. Es zeigt Termine, fällige Aufgaben, Training und Einkäufe von heute, wechselt um Mitternacht den Tag und öffnet beim Antippen die App. Größer gezogen zeigt es mehr Zeilen.

---

## Chat

Der Chat-Tab ist die Zentrale: Alles, was die anderen Tabs können, kann der Agent auch, und zusätzlich recherchieren und Dateien erzeugen.

**Bedienung**

- Nachricht unten eingeben und auf den Pfeil tippen. Während der Agent arbeitet, läuft ein Fortschrittsbalken und Senden ist gesperrt. Du kannst die App dabei verlassen oder den Bildschirm ausschalten. Dauert es länger, zeigt Android so lange „Tellday arbeitet …“ an. Klappt es nicht, während du die App nicht offen hast, bekommst du eine Benachrichtigung.
- Ein angefangener Text bleibt stehen, wenn du den Tab wechselst.
- **Diktieren:** Auf das Mikrofon neben ⊕ tippen, sprechen, erneut tippen. Der erkannte Text wird ans Eingabefeld angehängt und kann vor dem Senden korrigiert werden. Siehe [Spracheingabe](#spracheingabe).
- **Telefonieren:** Solange nichts getippt ist, steht rechts neben dem Eingabefeld ein Hörer. Siehe [Telefonieren](#telefonieren).
- **Bild mitschicken:** Auf **⊕** links neben dem Eingabefeld tippen und ein Bild wählen. Über dem Eingabefeld erscheint „Bild angehängt“, mit ✕ lässt es sich wieder entfernen. Text dazu ist optional. Das Bild erscheint danach in deiner Nachricht. Siehe [Bilder](#bilder).
- Werkzeugaufrufe des Agenten erscheinen als kleine graue Zeilen (z. B. `⚙ add_item`, `⚙ web_search`). So ist nachvollziehbar, was er getan hat. Hat etwas nicht geklappt, steht der Grund rot darunter.
- Antworten werden mit Markdown formatiert: Überschriften, Listen, **fett**, *kursiv*, `Code`, Codeblöcke und Links. Links lassen sich antippen. Stammt die Adresse weder aus der Suche noch von dir, steht sie ausgeschrieben dahinter.
- Antworttext lässt sich durch langes Drücken markieren und kopieren.
- Hat der Agent im Web gesucht, stehen unter seiner Antwort die Seiten **„Aus dem Web“**: zuerst die, die er gelesen hat, dann weitere Treffer. Antippen öffnet sie im Browser deines Handys. Auch Adressen im Antworttext lassen sich antippen.
- Erzeugt der Agent eine Datei, erscheint im Verlauf ein Chip **„Öffnen: Download/…“**.
- Das Zahnrad **⚙** oben rechts auf jedem Tab öffnet die Einstellungen der ganzen App: KI-Schnittstellen, Spracheingabe, Telefonieren, Gedächtnis, Persönlichkeit, Sprache und Backup. Das Menü **⋮** daneben betrifft nur den offenen Chat.
- **⚙ → KI-Schnittstellen** zeigt alle eingetragenen Anbieter: antippen zum Ändern oder Löschen, unten einen weiteren hinzufügen.

**Stoppen, Nochmal, Rückgängig**

- **Stoppen:** Während der Agent arbeitet, wird der Pfeil zum **✕**. Was er bis dahin geändert hat, bleibt.
- **Nochmal versuchen** erscheint nach einem Fehler oder Stopp. Der Agent macht dort weiter, wo er aufgehört hat, deine Nachricht musst du nicht neu schreiben.
- **… Änderungen rückgängig machen** erscheint, wenn der Agent Einträge angelegt, geändert oder gelöscht hat. Das geht bis zu deiner nächsten Nachricht in diesem Chat oder bis die App neu startet. Hast du einen Eintrag inzwischen selbst geändert, bleibt er, wie er ist.

**Gedächtnis**

Unter **⚙ → Gedächtnis** steht, was die KI in jedem Chat über dich wissen soll, z. B. „Ich esse vegetarisch“ oder „Ich trainiere nur mit Kurzhanteln“. Du kannst Einträge anlegen, ändern und löschen (je höchstens 500 Zeichen). Der Agent merkt sich auch selbst etwas, wenn du es ihm im Chat sagst (nicht in einer Antwort, für die er gerade im Web war). Das Gedächtnis geht mit jeder Nachricht an den KI-Anbieter.

**Persönlichkeit**

Unter **⚙ → Persönlichkeit** wählst du, wie die KI mit dir redet. Die Wahl gilt für alle Chats ab der nächsten Nachricht. Was die KI tut und darf, ändert sich nicht.

| Profil | Tonfall |
|--------|---------|
| Standard | sachlich und neutral (Vorgabe) |
| Guter Freund / Gute Freundin | locker und herzlich, per Du, mit trockenem Humor und höchstens einem Emoji |
| Trainer / Trainerin | motivierend, lobt konkret, nennt den nächsten Schritt, weist passend auf Training und offene Aufgaben hin |
| Kurz und knapp (Mann / Frau) | so wenige Wörter wie möglich, kein Smalltalk; Links, Warnungen und Rückfragen bleiben |
| Yani | chaotische gute Freundin: faul, ruppig und anhänglich, meckert gern und hängt „nya“ an ihre Sätze, am Telefon nur ab und zu; Aufträge erledigt sie trotzdem sofort (nur weiblich) |

Männliche und weibliche Variante unterscheiden sich dort, wo die KI von sich selbst spricht, und in der Stimme am [Telefon](#telefonieren).

**Modell wählen**

Unter dem Titel des Chats steht das Modell, das er benutzt. Antippen zeigt die Modelle aller Schnittstellen mit Suche.

- Die Wahl gilt nur für diesen Chat. Neue Chats starten mit dem zuletzt gewählten Modell.
- Du kannst mitten im Chat wechseln, auch zu einem anderen Anbieter. Der bisherige Verlauf geht dann an den neuen Anbieter.
- Fehlt ein Modell in der Liste, gib seinen genauen Namen ins Suchfeld ein und tippe auf „… verwenden“.
- Löschst du eine Schnittstelle, bleiben ihre Chats erhalten, brauchen aber ein neues Modell.

**Mehrere Chats**

- **Neuer Chat:** **+** oben rechts. Der bisherige Chat bleibt gespeichert.
- **Chat wechseln:** **☰** oben links antippen (oder im Chat nach rechts wischen) und einen Chat wählen. Der zuletzt benutzte steht oben.
- **Umbenennen oder löschen:** Menü **⋮** im geöffneten Chat, sobald der Agent fertig ist. Ohne eigenen Namen heißt ein Chat wie der Anfang deiner ersten Nachricht. Löschen entfernt nur den Chat, nicht deine Listen, Termine oder Notizen.
- Jeder Chat hat seinen eigenen Verlauf und weiß nichts von den anderen. Auf deine Listen und das Gedächtnis greifen alle gemeinsam zu.
- Arbeitet der Agent in einem Chat noch, kannst du in einem anderen weiterschreiben. In der Liste dreht sich dort so lange ein Kreis.

**Verlauf**

Alle Chats werden gespeichert und sind nach einem Neustart wieder da.

**Kontextfenster**

Wie viel vom Verlauf die KI sieht, stellst du für jeden Chat einzeln ein: **⋮ → Kontextfenster**, bis 1.000.000 Tokens (ein Token ist etwa ein kurzes Wort oder Wortteil). Standard ist der Höchstwert, oder die Grenze des Modells, wenn der Anbieter eine kleinere nennt.

- Nennt der Anbieter die Grenze des Modells, bietet die App höchstens diese an. Sonst musst du sie selbst beachten.
- Passt nicht mehr alles hinein, fallen die ältesten Nachrichten weg. Sie bleiben sichtbar, der Agent „vergisst“ sie aber.
- Der ganze Verlauf geht bei jeder Nachricht erneut an die KI. Lange Chats mit großem Fenster kosten deshalb mehr und antworten langsamer.

**Denkaufwand (Reasoning Effort)**

Unter **⋮ → Denkaufwand** stellst du für jeden Chat ein, wie lange die KI vor der Antwort nachdenkt: *Standard*, *Aus*, *Niedrig*, *Mittel* oder *Hoch*. Neue Chats übernehmen die letzte Wahl.

- *Standard* schickt nichts mit, das Modell entscheidet selbst.
- Mehr Denkaufwand dauert länger und kostet mehr.
- Nicht jedes Modell unterstützt die Einstellung. Meldet der Anbieter dann `Fehler: HTTP 400`, stelle wieder *Standard* ein. Neuere OpenAI-Modelle (z. B. `gpt-6-luna`) brauchen dagegen *Aus*.

**Fehler**

Schlägt eine Anfrage fehl (kein Netz, falscher Key, Modell unbekannt), erscheint eine rote Fehlermeldung über dem Eingabefeld. Deine Nachricht bleibt im Verlauf. Änderungen, die der Agent bis zum Fehler schon gemacht hat (z. B. ein angelegter Termin), bleiben bestehen und stehen weiter im Verlauf. Tippe auf „Nochmal versuchen“, der Agent weiß dann, was schon erledigt ist.

Ein einzelner Auftrag ist auf **50 Arbeitsschritte** begrenzt (ein Schritt = eine Anfrage an die KI). Wird die Grenze erreicht, erscheint „Abgebrochen nach 50 Schritten“.

**Beispiele**

- „Setz Milch, 6 Eier und Haferflocken auf die Einkaufsliste.“
- „Erstelle mir einen Ganzkörperplan für Mo, Mi und Fr mit je 4 Übungen.“
- „Trag nächsten Dienstag um 14:30 Zahnarzt ein und erinnere mich eine Stunde vorher.“
- „Müll ist alle zwei Wochen am Montag, erinnere mich am Abend vorher.“
- „Erinnere mich morgen um 18 Uhr, Oma anzurufen.“
- „Such nach einem Rezept für Linsencurry, schreib die Zutaten auf die Einkaufsliste und speichere das Rezept als PDF.“
- „Fasse meine Notizen zum Projekt als TXT zusammen.“

Weitere Beispiele in [AGENT.md](AGENT.md#beispiel-prompts).

### Spracheingabe

Die Spracherkennung läuft **komplett auf dem Gerät**, ohne Internet und ohne Cloud. Sie versteht **Deutsch und Englisch**. Welche Sprache sie erwartet, hängt von der [Sprache](#sprache) der App ab.

**Erster Gebrauch**

1. Mikrofon antippen und die Mikrofon-Berechtigung erlauben.
2. Die App lädt einmalig das gewählte Sprachmodell (ohne Auswahl Whisper base, **85 MB**). Über dem Eingabefeld steht „Lade … %“. Am besten im WLAN. Du kannst die App dabei verlassen. Noch ein Tipp auf das Mikrofon bricht den Download ab. Danach ist kein Internet mehr nötig, und du tippst zum Diktieren noch einmal auf das Mikrofon.
3. Das Modell wird nach dem Download per Prüfsumme kontrolliert. Ist es beschädigt, wird es verworfen. Einfach erneut tippen.

**Sprachmodell wählen**

Unter **⚙ → Spracheingabe**:

| Modell | Download | Falsche Wörter auf Deutsch (laut Modellkarte) |
|--------|----------|-----------------------------------------------|
| Whisper base | 85 MB | rund 20 % |
| Whisper small | 270 MB | rund 10 %, dafür langsamer |
| Whisper medium | 504 MB | rund 6 %, dafür sehr langsam |
| Parakeet v3 | 485 MB | rund 5 %, braucht viel Arbeitsspeicher |

- Oben stehen Arbeitsspeicher, Kerne und freier Speicherplatz deines Handys. Reicht etwas nicht, steht beim Modell eine rote Warnung. Verwenden kannst du es nach einer Rückfrage trotzdem.
- Das neue Modell lädt beim nächsten Diktat. Bricht der Download ab, beginnt er von vorn.
- Geladene Modelle, die du nicht mehr brauchst, löschst du mit dem Mülleimer daneben.

**Diktieren**

1. Mikrofon antippen. Es färbt sich rot, über dem Eingabefeld steht „Aufnahme läuft – zum Beenden erneut tippen“.
2. Sprechen (höchstens **2 Minuten**, dann endet die Aufnahme automatisch).
3. Erneut antippen. „Erkenne Sprache…“ erscheint. Je nach Gerät und Länge dauert das einige Sekunden.
4. Der Text wird ans Eingabefeld angehängt. Prüfen, ggf. korrigieren, senden.

**Tipps**

- Kurze Antipper unter einer halben Sekunde werden ignoriert.
- Diktieren funktioniert auch mit angehängtem Bild.
- Eigennamen und Fachbegriffe erkennt ein kleines Modell nicht immer richtig. Vor dem Senden kurz drüberlesen oder ein größeres Modell wählen.
- Während der Aufnahme in der App bleiben, sonst schaltet Android das Mikrofon stumm. Den Tab wechseln kannst du: Der Text steht danach im Eingabefeld.
- Mikrofon-Berechtigung später entziehen: *Einstellungen → Apps → Tellday → Berechtigungen*.

### Telefonieren

Du sprichst, die KI antwortet mit einer Stimme, und danach hört sie wieder zu. Sie kann dabei alles, was sie im Chat auch kann.

**Erster Anruf:** Auf den Hörer im Chat tippen. Die App fragt einmal, ob sie die Stimme (**137 MB**) laden darf (entfällt mit der Sprachausgabe von Android), dazu das Sprachmodell, falls du noch nie diktiert hast. Danach tippst du noch einmal auf den Hörer.

**Im Gespräch**

| Anzeige | Bedeutung | Antippen der Mitte |
|---------|-----------|--------------------|
| Hört zu | Sprich einfach. Nach gut anderthalb Sekunden Pause gilt dein Satz als fertig. Klingt er unfertig („Setz Milch und …“), wartet die App drei Sekunden, damit du überlegen kannst. Der Kreis zeigt, wie laut du ankommst. | beendet deinen Satz sofort, praktisch bei Lärm |
| Denkt nach … oder der aktuelle Schritt, z. B. „Ich schaue im Netz nach: …“ | Die KI arbeitet. Bleibt es länger still, sagt die App, was gerade passiert, oder dass die KI noch dran ist. | bricht ab |
| Spricht | Das Mikrofon ist aus, damit sie sich nicht selbst hört. | sie verstummt, du bist dran |

- **Stumm** schaltet das Mikrofon ab, **Auflegen** oder die Zurück-Taste beendet das Gespräch. Sagst du eine Minute lang nichts, legt die App von selbst auf (nach fünf Minuten, wenn du stumm geschaltet hast, in einer anderen App bist oder ein Video läuft).
- **Löschen** macht die KI am Telefon erst, wenn du auf ihre Rückfrage Ja gesagt hast. Neues und Änderungen trägt sie sofort ein. Nach dem Auflegen kannst du alles aus dem Gespräch über dem Eingabefeld zurücknehmen.
- Das Gespräch steht als Text im Chat, du kannst dort tippend weitermachen.
- **Andere Apps:** Das Gespräch läuft weiter, wenn du Tellday verlässt oder den Bildschirm ausschaltest. In der Benachrichtigung „Telefonat mit Tellday“ kannst du auflegen oder zurückkehren. Wischst du Tellday aus der App-Übersicht oder kommt ein echter Anruf, endet es. Was die KI gerade erledigt, macht sie noch fertig.
- **Videos und Musik** laufen neben dem Gespräch weiter, wenn du sie nach dem Abheben startest. Solange die KI spricht, werden sie leiser. Nimm dafür am besten Kopfhörer: Über den Lautsprecher hört das Mikrofon das Video mit, und die App hält es für dich.

**Einstellen** unter **⚙ → Telefonieren**

- **Sprachausgabe:** *Tellday* klingt am natürlichsten und lädt einmalig 137 MB. *Android* nimmt die Sprachausgabe, die schon im Handy steckt, ohne Download. Welche Stimmen es dort gibt, bestimmen Handy und Android-Einstellungen (**Stimmen von Android verwalten**). Tellday nimmt nur Stimmen, die ohne Internet auskommen.
- **Stimme:** Sie gehört zur Persönlichkeit: Die gute Freundin, die Trainerin, die weibliche kurze Variante und Yani sprechen als Frau, die männlichen als Mann. Nur bei *Standard* wählst du selbst zwischen *Frau* (hell und freundlich) und *Mann* (tief und lebhaft). Bei der Sprachausgabe von Android erkennt die App das Geschlecht am Namen der Stimme. Kennt sie ihn nicht, verstellt sie die Tonhöhe.
- **KI-Modell:** *Wie im Chat* oder ein eigenes nur fürs Telefonieren. Ein schnelles Modell ohne langes Nachdenken verkürzt die Pausen am meisten. 
- **Denkaufwand:** Weniger Nachdenken heißt kürzere Pausen. *Automatisch* nimmt den Denkaufwand des Chats, bei einem eigenen Modell *Standard*. *Aus* ist am schnellsten, kann aber nicht jedes Modell: Meldet der Anbieter einen Fehler, stelle wieder *Automatisch* ein.

Am schnellsten versteht dich meist **Parakeet v3** (**⚙ → Spracheingabe**). Whisper small und medium brauchen auf vielen Handys mehrere Sekunden je Satz.

Erkennung und Stimme laufen auf dem Handy. An den KI-Anbieter geht nur der Text.

### Bilder

Der Agent kann Bilder lesen, z. B. Fotos von Einkaufszetteln, Rezepten, Trainingsplänen, Flyern mit Terminen oder Notizen auf Papier.

- Ein Bild pro Nachricht. Die Auswahl läuft über den Foto-Picker von Android, die App braucht keinen Zugriff auf die ganze Galerie.
- Das Bild wird vor dem Senden auf höchstens 1024 Pixel (längste Seite) verkleinert. Sehr kleine Schrift kann dadurch unleserlich werden: Dann nur den relevanten Ausschnitt fotografieren.
- Das eingestellte Modell muss Bilder verstehen (Vision), z. B. `gpt-6-luna`. Kann es das nicht, kommt meist `Fehler: HTTP 400`.
- Nur die Bilder deiner letzten 3 Nachrichten bleiben im Chat. Ältere werden durch „[Bild]“ ersetzt. Löschst du den Chat, sind auch seine Bilder weg.

Beispiele:

- *[Foto eines Rezepts]* „Setz die Zutaten für 4 Personen auf die Einkaufsliste.“
- *[Foto eines Flyers]* „Trag die Veranstaltung in den Kalender ein, Erinnerung einen Tag vorher.“
- *[Foto eines Trainingsplans]* „Übernimm den Plan in meinen Fitnessplan.“
- *[Foto einer handschriftlichen Notiz]* „Schreib das ab und speichere es als Notiz.“

---

## Einkauf

Du kannst mehrere Einkaufslisten anlegen, z. B. Supermarkt und Baumarkt.

- **Neue Liste:** **+** ganz oben rechts, Namen eingeben. Ohne eigene Liste legt die App beim ersten Artikel „Einkaufsliste“ an.
- **Liste wechseln:** Namen oben antippen. Die App merkt sich die gewählte Liste.
- **Liste umbenennen oder löschen:** Menü **⋮** oben rechts. Beim Löschen gehen auch die Artikel der Liste verloren, die App fragt vorher nach.
- Artikel aus älteren App-Versionen stehen in „Einkaufsliste“.
- **Artikel hinzufügen:** Artikel und wenn du willst eine Menge eintippen, dann **+** oder die Eingabetaste. Danach kannst du gleich den nächsten tippen.
- **Abhaken:** Checkbox links. Erledigte Artikel werden durchgestrichen.
- **Löschen:** Mülleimer rechts, oder **„Erledigte löschen“** für alle abgehakten der gewählten Liste. Der Knopf erscheint, sobald etwas abgehakt ist.
- **Bearbeiten:** Artikel antippen, um Name oder Menge zu ändern.

---

## Rezepte

- **Anlegen:** **+** oben rechts. Nur der Name ist Pflicht. Portionen, Minuten, Zutaten (Menge und Name), Zubereitung und Webseite sind optional. Unter den Zutaten steht immer eine leere Zeile für die nächste.
- **Von der KI:** „Such ein Rezept für Linsencurry und speichere es.“ Auch ein Foto aus dem Kochbuch oder ein Link im Chat geht. Die Webseite steht dann als Quelle unter dem Rezept.
- **Suchen:** nach Name oder Zutat, z. B. „Linsen“.
- **Portionen:** Mit **−** und **+** rechnet die App die Mengen um, gerundet wie in der Küche. Gespeichert bleibt das Rezept, wie es war. Mengen ohne Zahl („etwas“) ändern sich nicht. Hat ein Rezept keine Portionen, fehlen die Knöpfe.
- **Auf die Einkaufsliste:** Haken weg bei dem, was du schon hast, dann auf den Knopf tippen. Hast du mehrere Listen, fragt die App, auf welche. Steht etwas schon offen darauf, wächst nur die Menge (200 g und 300 g werden 500 g), wenn die Einheit dieselbe ist. **Rückgängig** nimmt alles zurück.
- **Bearbeiten und löschen:** Stift und Mülleimer im geöffneten Rezept.

---

## Fitness

Oben wechselst du zwischen **Training**, **Ernährung** und **Gewicht**.

### Training

Du kannst mehrere Trainingspläne anlegen. Jeder Plan hat eine Woche von Montag bis Sonntag. Tage ohne Übungen zeigen „Ruhetag“.

- **Neuer Plan:** **+** oben rechts, Namen eingeben.
- **Plan wechseln:** Namen oben antippen. Die App merkt sich den gewählten Plan.
- **Plan umbenennen oder löschen:** Menü **⋮** oben rechts. Beim Löschen gehen auch die Übungen des Plans verloren, die App fragt vorher nach.
- Übungen aus älteren App-Versionen stehen in „Mein Plan“.
- **Übung hinzufügen:** **+** beim gewünschten Wochentag. Im Dialog:
  - Übung aus dem Katalog wählen (Knopf mit ▾)
  - Wochentag antippen
  - Werte eintragen, alle optional. Der Dialog zeigt nur, was zur Übung passt: bei Kniebeugen Sätze, Wiederholungen und kg, beim Laufen Minuten und km. Gewicht und Strecke gehen mit Komma oder Punkt (`2,5`).
- **Bearbeiten:** Eintrag antippen. Derselbe Dialog öffnet sich mit den bisherigen Werten.
- **Gewicht entfernen:** Feld „kg“ leeren und speichern.
- **Löschen:** Mülleimer rechts.

**Übungskatalog**

| Übungen | Werte |
|---------|-------|
| Kniebeuge, Kreuzheben, Bankdrücken, Schulterdrücken, Klimmzüge, Rudern (Langhantel), Dips, Ausfallschritte, Beinpresse, Bizepscurls, Trizepsdrücken | Sätze, Wiederholungen, kg |
| Liegestütze, Crunches, Burpees | Sätze, Wiederholungen |
| Plank | Sätze, Sekunden |
| Seilspringen | Sätze, Minuten |
| Laufen, Radfahren, Rudergerät | Minuten, km |
| Dehnen | Minuten |

**Eigene Übungen**

- **Anlegen:** im Dialog auf die Übung tippen, dann **Neue Übung**. Namen eingeben und antippen, was du bei ihr einträgst. Ohne Auswahl hat sie nur einen Namen.
- **Ändern oder löschen:** Übung wählen und auf den Stift daneben tippen. Ein neuer Name gilt auch in deinen Plänen. Beim Löschen bleiben die Einträge in den Plänen erhalten.
- **Per Chat oder Telefon:** „Leg die Übung Wandsitzen mit Sätzen und Sekunden an.“ Die KI trägt nur Übungen ein, die es gibt, und legt fehlende vorher an.
- Übungen mit freiem Namen aus älteren Versionen bleiben, wie sie sind. Mit dem Stift machst du eine eigene Übung daraus.

### Ernährung

Ein Tagebuch mit Frühstück, Mittagessen, Abendessen und Snacks. Oben steht, was der Tag bisher gebracht hat: Kalorien, Eiweiß, Kohlenhydrate und Fett. Mit den Pfeilen wechselst du den Tag, ein Tipp auf das Datum führt zurück zu heute.

- **Essen eintragen:** **+** bei der Mahlzeit. Dann
  - **suchen:** Name oder Marke eintippen, z. B. „Skyr Milbona“, und auf die Lupe tippen. Die Produkte kommen aus [Open Food Facts](https://de.openfoodfacts.org/),
  - **Strichcode scannen:** Symbol rechts neben der Suche. Beim ersten Mal fragt Android nach der Kamera. Erkannt wird der Code auf dem Handy,
  - **zuletzt Gegessenes** aus der Liste nehmen, das geht auch ohne Internet, oder
  - **von Hand eintragen.** Pflicht sind nur Name und kcal.
- **Menge:** Sie steht anfangs auf der Portion von der Packung oder auf 100 g. Änderst du sie, rechnet die App Kalorien und Makros um. Was du selbst eingetippt hast, bleibt stehen.
- **Tagesziele:** Die Übersicht oben antippen. Alle Felder sind freiwillig. Sind alle drei Makros ausgefüllt, steht darunter, wie viele kcal sie ergeben.
- **Ändern:** Eintrag antippen. **Löschen:** Mülleimer.
- **Per Chat oder Telefon:** „Ich hatte zwei Eier und ein Brötchen mit Butter“ oder ein Foto vom Teller. Gekaufte Produkte schlägt die KI nach, alles andere schätzt sie.

Die Werte in Open Food Facts tragen Freiwillige ein. Vergleiche sie im Zweifel mit der Packung. An Open Food Facts gehen nur dein Suchtext oder der Strichcode, nicht dein Tagebuch.

### Gewicht

- **Eintragen:** **+** oben rechts, auch für einen früheren Tag. Je Tag gibt es ein Gewicht, ein zweites ersetzt das erste.
- **Verlauf:** Das Diagramm zeigt einen Monat, drei Monate, ein Jahr oder alles. Antippen oder waagrecht wischen zeigt den Wert eines Tages. Darüber steht, was sich in den letzten 30 Tagen geändert hat.
- **Zielgewicht:** Zeile unter dem aktuellen Gewicht antippen. Liegt das Ziel in der Nähe, steht es als gestrichelte Linie im Diagramm.

---

## Kalender

**Monatsansicht**

- Mit ‹ und › zwischen den Monaten blättern, **Heute** springt zurück.
- Tage mit Terminen tragen einen kleinen Punkt.
- Einen Tag antippen: Darunter erscheinen seine Termine, nach Uhrzeit sortiert.

**Termine**

- **Hinzufügen:** **+** oben rechts. Vorbelegt sind der gewählte Tag, 09:00 Uhr und eine Erinnerung 15 Minuten vorher.
- **Felder:**
  - *Titel* (Pflicht)
  - *Datum* und *Uhrzeit*: antippen und auswählen
  - *Wiederholung*: täglich, wöchentlich, alle 2 Wochen, monatlich, alle 3 Monate oder jährlich. *Letzter Tag* ist optional, ohne ihn läuft die Serie weiter.
  - *Erinnerung*: Minuten vorher. **Leer = keine Erinnerung**, `0` = zur Startzeit. Liegt der Zeitpunkt schon in der Vergangenheit, warnt der Dialog.
  - *Notiz* (optional)
- **Bearbeiten:** Termin antippen. Auch das Datum lässt sich ändern, der Termin wandert dann auf den neuen Tag.
- **Löschen:** Mülleimer rechts. Eine bereits geplante Erinnerung kommt danach nicht mehr.
- **Wiederkehrende Termine** erkennst du am ↻. Beim Löschen fragt die App: *Nur diesen* oder *Alle*. Änderungen gelten immer für die ganze Serie.
- Monatlich am 31.: In kürzeren Monaten ist der Termin am letzten Tag.

In der Liste zeigt 🔔 an, wie viele Minuten vorher erinnert wird. Sind Benachrichtigungen für Tellday oder nur ihre Kategorie „Tellday“ ausgeschaltet, steht darüber ein roter Hinweis. Antippen öffnet die passende Einstellung.

---

## Notizen

- **Übersicht:** farbige Karten, zuletzt bearbeitete zuerst, gruppiert in *Heute*, *Letzte 7 Tage* und *Älter*. Notizen aus älteren App-Versionen stehen unter *Älter*, bis du sie bearbeitest.
- **Suchen:** Feld über den Karten. Mehrere Wörter grenzen ein, die Reihenfolge ist egal.
- **Neue Notiz:** **+** oben rechts. Titel oder Text genügt, eine ganz leere Notiz wird nicht gespeichert.
- **Bearbeiten:** Karte antippen. Die Notiz öffnet sich groß.
- **Speichern:** passiert von selbst, wenn du mit **Fertig**, dem Pfeil oder der Zurück-Taste herausgehst, den Tab wechselst oder die App verlässt.
- **Löschen:** Notiz öffnen, Mülleimer oben rechts. Die App fragt vorher nach. Nur den Text zu leeren löscht die Notiz nicht.

---

## Rückgängig

Nach dem Löschen von Artikeln, Aufgaben, Terminen, Übungen, Notizen, Listen, Plänen oder Gedächtnis-Einträgen, nach dem Abhaken wiederkehrender Aufgaben, nach dem Einlesen eines Backups oder dem Löschen aller Einträge steht unten etwa 10 Sekunden lang **Rückgängig**. Gelöschte Chats und KI-Schnittstellen lassen sich nicht zurückholen.

---

## Benachrichtigungen

Die App verschickt Benachrichtigungen lokal auf dem Gerät, ohne Server:

| Anlass | Inhalt | Antippen öffnet |
|--------|--------|-----------------|
| Termin-Erinnerung | Titel und „Termin um HH:mm“, an anderen Tagen mit Wochentag und Datum | die App |
| Aufgaben-Erinnerung | Titel und „Aufgabe“ | die App |
| Agent ruft `notify` auf | Titel und Text vom Agenten | die App |
| Auftrag im Hintergrund gescheitert | Titel des Chats und der Fehler | die App |
| Datei gespeichert | „Datei gespeichert – Download/name“ | die Datei in einer passenden App |

**Knöpfe in Erinnerungen**

- **Erledigt** hakt die Aufgabe ab, ohne die App zu öffnen.
- **In 1 Stunde nochmal** erinnert später noch einmal. Bei Terminen gibt es den Knopf nur, wenn der Termin dann noch bevorsteht. Wiederholungen bleiben in ihrem Takt.
- Siehst du die Knöpfe nicht, ziehe die Benachrichtigung mit dem Finger auf.

**Zuverlässigkeit der Erinnerungen**

- Erinnerungen werden als exakte Alarme geplant und kommen auch im Energiesparmodus pünktlich.
- Nach einem **Neustart des Geräts** und bei jedem Öffnen der App (z. B. nach „Beenden erzwingen“) plant die App alle künftigen Erinnerungen automatisch neu.
- War das Gerät zur Erinnerungszeit aus oder die App gestoppt, kommt die Erinnerung nach dem Einschalten bzw. beim nächsten Öffnen. Termine, die schon über eine Stunde laufen, meldet die App nicht mehr.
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
- **Kein Sync** zwischen Geräten. Ist die Android-Datensicherung (Google One/Gerätesicherung) aktiv, werden Listen, Termine und Notizen dort üblicherweise mitgesichert. **Einstellungen nicht,** weil darin die API-Keys stehen: Auf einem neuen Handy trägst du die KI-Schnittstellen neu ein. **Chats und Sprachmodelle auch nicht:** Android sichert höchstens 25 MB je App, mit vielen Fotos in Chats würde sonst gar nichts mehr gesichert. Auf ein neues Handy nimmst du Chats mit einem Backup aus der App mit (siehe unten).
- **Backup speichern:** **⚙ → Backup → Backup speichern**, dann den Ort wählen, z. B. Download oder deine Cloud. Die ZIP-Datei enthält alle Einträge, Chats samt Bildern und Einstellungen. **Nicht dabei** sind API-Keys, die geladenen Sprachmodelle, die Wahl des Sprachmodells und die Sprache der App. Die Datei ist nicht verschlüsselt, heb sie also sicher auf.
- **Backup einlesen:** **⚙ → Backup → Backup einlesen**. Die App zeigt zuerst, von wann das Backup ist und was darin steckt.
  - Einträge und Einstellungen werden **ersetzt**. Direkt danach lassen sich die Einträge mit **Rückgängig** zurückholen, die Einstellungen nicht.
  - Chats kommen dazu. Gibt es einen Chat schon, bleibt der neuere Stand.
  - KI-Schnittstellen kommen ohne API-Key zurück: Trag ihn unter **⚙ → KI-Schnittstellen** wieder ein. Schnittstellen, die auf dem Handy schon eingerichtet sind, behalten ihren Key.
- **Alle Einträge löschen:** **⚙ → Backup → Alle Einträge löschen**. Chats, Einstellungen und API-Keys bleiben. Direkt danach holt **Rückgängig** die Einträge zurück, später nur noch ein Backup.
- **Alles zurücksetzen:** *Einstellungen → Apps → Tellday → Speicher → Daten löschen*. Das entfernt Einträge, Chat, Einstellungen und das Sprachmodell (wird bei Bedarf neu geladen). Dateien im Download-Ordner bleiben.
- **Deinstallieren** löscht die App-Daten ebenfalls, die Dateien im Download-Ordner bleiben.

---

## Fehlerbehebung

| Meldung / Verhalten | Ursache | Lösung |
|---------------------|---------|--------|
| `Fehler: HTTP 401` | API-Key fehlt oder ist falsch | Key unter **⚙ → KI-Schnittstellen** prüfen |
| `Fehler: HTTP 404` oder „Unerwartete Antwort, stimmt die Base-URL?“ | Base-URL falsch (z. B. `/chat/completions` angehängt oder `/v1` vergessen) | Base-URL laut [AGENT.md](AGENT.md#anbieter-einrichten) eintragen |
| `Fehler: HTTP 400` oder `404` mit `…model…` | Modellname unbekannt | genauen Modellnamen des Anbieters verwenden |
| `Fehler: HTTP 400 …context…` / `…maximum…tokens…` | Verlauf ist länger, als das Modell erlaubt | **⋮ → Kontextfenster** kleiner stellen oder neuen Chat beginnen |
| „Liste nicht geladen: …“ | Key oder Base-URL falsch, oder der Anbieter bietet keine Liste an | beides unter **⚙ → KI-Schnittstellen** prüfen, sonst Modellnamen ins Suchfeld eingeben |
| `Fehler: Kein Modell gewählt` | Schnittstelle des Chats wurde gelöscht | Modell unter dem Chat-Titel neu wählen |
| `Fehler: HTTP 400 …reasoning_effort…` | OpenAI erlaubt bei diesem Modell Tools nur ohne Nachdenken | **⋮ → Denkaufwand → Aus**, sonst anderes Modell |
| `Fehler: HTTP 400 …tools…` | Modell/Server kann kein Tool-Calling | anderes Modell wählen |
| „Antwort zu lang, der Anbieter hat sie abgeschnitten“ | Ausgabelimit des Modells erreicht | in kleineren Teilen verlangen oder anderes Modell |
| `Fehler: HTTP 400` nur mit Bild | Modell versteht keine Bilder | Vision-fähiges Modell wählen |
| `Fehler: …` direkt nach dem Senden eines Bildes | Bild konnte nicht gelesen werden (Format, Cloud-Datei nicht heruntergeladen) | anderes Bild oder Datei erst lokal speichern |
| `Fehler: Unable to resolve host` / `failed to connect` | kein Netz, oder lokaler Server nicht erreichbar | WLAN prüfen; bei lokalem Server dessen IP statt `localhost` verwenden |
| `Fehler: … timeout` | Modell antwortet zu langsam (über 3 Minuten) | kleineres/schnelleres Modell |
| Agent antwortet, legt aber nichts an | Modell nutzt keine Tools | Modell mit Tool-Calling wählen, Auftrag konkreter formulieren |
| „Keine Treffer (oder DuckDuckGo hat die Anfrage blockiert)“ | Suche gedrosselt oder Seitenaufbau geändert | später erneut versuchen, siehe [AGENT.md](AGENT.md#web_search) |
| Keine Erinnerung | Benachrichtigungen verboten oder Akku-Optimierung | siehe [Benachrichtigungen](#benachrichtigungen) |
| „Spracheingabe: Modell-Download: HTTP …“ / Netzwerkfehler | Kein Internet beim ersten Gebrauch, oder Hugging Face nicht erreichbar | später im WLAN erneut tippen |
| „Spracheingabe: Modell beschädigt (Prüfsumme)“ | Download abgebrochen oder verändert | erneut tippen, der Download startet neu |
| App schließt sich beim Erkennen | Zu wenig Arbeitsspeicher für das Sprachmodell | unter **⚙ → Spracheingabe** ein kleineres wählen |
| „Spracheingabe: Mikrofon ist gesperrt oder wird von einer anderen App benutzt“ | z. B. ein Anruf, oder das Mikrofon ist in den Schnelleinstellungen gesperrt | Anruf oder andere App beenden, Sperre aufheben |
| „Telefonat beendet: Android hat keine … Stimme“ | In Android ist für die Sprache der App keine Stimme installiert | **⚙ → Telefonieren → Stimmen von Android verwalten**, dort eine laden, oder *Tellday* wählen |
| „Telefonat beendet: Ein anderer Anruf läuft“ | Eine andere App hält den Ton fest | Anruf dort beenden |
| Im Telefonat endet dein Satz nicht | Musik, Fernseher, ein Video auf dem Handy oder Stimmen im Raum: Die App hört keine Pause | in die Mitte tippen, wenn du fertig bist, oder Kopfhörer nehmen |
| „Das hat leider nicht geklappt.“ | Die KI hat einen Fehler gemeldet, er steht darunter und danach im Chat | siehe `Fehler: …` oben |
| „Backup: Das ist kein Backup von Tellday“ oder „… unvollständig“ | falsche oder beim Kopieren abgeschnittene Datei | andere Datei wählen oder neu kopieren; in der App hat sich nichts geändert |
| Diktat sehr langsam | älteres Gerät, lange Aufnahme | kürzere Abschnitte diktieren |
