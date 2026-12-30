<div align="center">

<img src="docs/bilder/icon.svg" width="112" alt="App-Symbol von Tellday">

# Tellday

[![Build Status](https://github.com/mogeldev/tellday/actions/workflows/build.yml/badge.svg)](https://github.com/mogeldev/tellday/actions/workflows/build.yml)

**Sag deinem Tag, was ansteht.**

Planer für Android mit eingebautem KI-Assistenten.<br>
Du tippst, diktierst oder rufst einfach an, Tellday kümmert sich um Termine, Aufgaben, Einkauf, Rezepte und Notizen.

**[⬇️ Neueste Version herunterladen](https://github.com/mogeldev/tellday/releases/latest)** · Android 10 oder neuer

<img src="docs/bilder/heute.png" width="19%" alt="Heute: Termine und Aufgaben">
<img src="docs/bilder/chat.png" width="19%" alt="Chat mit dem KI-Assistenten">
<img src="docs/bilder/telefon.png" width="19%" alt="Telefonat mit dem KI-Assistenten">
<img src="docs/bilder/kalender.png" width="19%" alt="Kalender mit wiederkehrenden Terminen">
<img src="docs/bilder/einkauf.png" width="19%" alt="Einkaufslisten mit Mengen">

<sub>Bilder mit Beispieldaten</sub>

</div>

## Was Tellday kann

- 🌅 **Heute:** Termine, Aufgaben und Einkauf auf einen Blick, auch als Widget
- 💬 **KI-Chat:** bedient die ganze App, sucht im Web und nennt die Quellen, liest Fotos, erstellt PDFs
- 📞 **Telefonieren:** freihändig mit der KI sprechen. Sie antwortet mit einer Frauen- oder Männerstimme, auf Wunsch der von Android, sagt bei längeren Aufgaben, was sie gerade tut, und fragt vor dem Löschen nach
- 🎙️ **Diktieren:** Spracherkennung direkt auf dem Handy, ohne Cloud
- 🎭 **Persönlichkeit:** vom sachlichen Assistenten bis zum guten Freund oder zur Trainerin
- 📅 **Kalender und Aufgaben:** Wiederholungen und pünktliche Erinnerungen, direkt in der Benachrichtigung abhaken oder verschieben
- 🍲 **Rezepte:** Portionen umrechnen und die Zutaten mit einem Tipp auf die Einkaufsliste setzen, von Hand angelegt oder von der KI gesucht
- 🛒 **Einkaufslisten** und 📝 **Notizen:** so viele du willst
- ↩️ **Rückgängig:** nach dem Löschen und für alles, was die KI geändert hat
- 🌍 **Deutsch oder Englisch:** Oberfläche, KI, Diktat und Stimme wechseln zusammen
- 💾 **Backup:** alles in eine Datei speichern und auf einem anderen Handy einlesen, oder alle Einträge auf einmal löschen

Alles geht auch ohne KI von Hand. Training, Ernährung und Gewicht gibt es in der eigenen App [Tellfit](https://github.com/mogeldev/tellfit).

> „Müll ist alle zwei Wochen am Montag, erinnere mich am Abend vorher.“
>
> „Such ein Rezept für Linsencurry und setz die Zutaten auf die Einkaufsliste.“

## Loslegen

1. APK aus dem [neuesten Release](https://github.com/mogeldev/tellday/releases/latest) aufs Handy laden, antippen und installieren. Updates einfach darüber installieren, deine Daten bleiben erhalten.
2. Für den Chat einen KI-Anbieter eintragen: Adresse und API-Key. Es geht jede OpenAI-kompatible Schnittstelle, auch ein eigener Server im WLAN. Für OpenAI, deploy.com, OpenRouter, DeepSeek und OpenCode gibt es Vorlagen.
3. Zum Telefonieren im Chat auf den Hörer tippen. Beim ersten Mal lädt die App dafür Stimme und Spracherkennung, zusammen gut 220 MB.
4. Loslegen. Alles Weitere steht in der **[Anleitung](docs/BEDIENUNG.md)**.

## Deine Daten

Einträge und Chats liegen auf deinem Handy, Einträge auf Wunsch auch in deiner Android-Sicherung. Sprachaufnahmen verlassen das Gerät nie, auch beim Telefonieren nicht: Erkennung und Stimme laufen auf dem Handy, verschickt wird nur der erkannte Text. An den KI-Anbieter gehen die Chat-Nachrichten samt Fotos, das Gedächtnis und die Einträge, die die KI für ihre Antwort liest.

## Mehr

| | |
|---|---|
| 📖 [Anleitung](docs/BEDIENUNG.md) | Einrichten und bedienen |
| 🤖 [KI-Agent](docs/AGENT.md) | Anbieter, Beispiele und was die KI darf |
| 🔧 [Architektur](docs/ARCHITEKTUR.md) | Aufbau, Bauen und Testen |

## Lizenz

© 2026 [mogeldev](https://github.com/mogeldev). Der Code ist einsehbar, aber nicht Open Source: Es gilt die [PolyForm Strict License 1.0.0](LICENSE.md). Nicht-kommerziell nutzen ist erlaubt, verändern und weitergeben nicht. Für alles andere bitte anfragen.

Teile anderer Urheber behalten ihre eigene Lizenz, siehe [NOTICE.md](NOTICE.md).
