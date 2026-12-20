# Morgen-Push in die Claude-App: Prüfung 2026-12-19 (Claude Code, Relay-Worker)

**Ergebnis: nicht eingerichtet, nichts zugestellt.** In dieser Sitzung gibt es kein Werkzeug für native Push-Nachrichten und kein dauerhaftes Planungswerkzeug.

## Belege

| Prüfung | Ergebnis |
|---|---|
| `ToolSearch "select:PushNotification,CronList,CronCreate,RemoteTrigger"` | nur `CronList` gefunden; `PushNotification`, `CronCreate` und `RemoteTrigger` gibt es nicht |
| `ToolSearch "push notification mobile"` / `"notify schedule cron reminder"` | kein Push- oder Benachrichtigungswerkzeug |
| `CronList` | "No scheduled jobs." (gilt ohnehin nur für die laufende Sitzung) |
| Umgebung | `RELAY_WORKER=1`, `PEER_REVIEWER=1`, `CLAUDE_CODE_SESSION_ATTENDED=0`, `CLAUDE_CODE_ENTRYPOINT=sdk-cli` (Kind-Sitzung der VS-Code-Erweiterung, keine Remote-Control-Verbindung) |

## Was genau fehlt

1. **Ein Push-Werkzeug für die Claude-App** (`PushNotification`). Claude Code bietet es nur in Sitzungen an, die mit der Claude-App des Nutzers verbunden sind (Remote Control) und in denen Push-Nachrichten erlaubt sind. Dieser Relay-Worker läuft unbeaufsichtigt als lokale SDK-Kind-Sitzung. Laut Auftrag darf Remote-Zugriff nicht freigeschaltet werden.
2. **Ein dauerhafter Zeitplan für 08:00 Europe/Berlin.** `CronCreate` fehlt hier. Sitzungs-Cron würde mit dem Ende der Relay-Sitzung (etwa 30 min) ohnehin verfallen. Geplante Cloud-Aufgaben (Skill `schedule`) wären ein externer Dienst. Der Auftrag schließt sie aus.

## Nötige Schritte des Nutzers (nicht ausgeführt)

- In einer beaufsichtigten Claude-Code-Sitzung Remote Control mit der Claude-App verbinden und Push-Nachrichten erlauben. Danach prüfen, ob dort `PushNotification` verfügbar ist.
- Einen dauerhaften 08:00-Auslöser wählen, zum Beispiel eine geplante Cloud-Aufgabe über `/schedule`, die den Branch `research/autonomous-2026-12` liest. Voraussetzung: Der Branch ist gepusht, und der Nutzer gibt den externen Dienst frei.
- Erst nach einer echten Testnachricht, die auf dem Handy angekommen ist, gilt die Zustellung als bestätigt.

## Nachrichtenentwurf (Stand STATUS.md 2026-12-19 17:05)

> Stand 19.12., 17:05 (STATUS.md): Laut E1.0-Smoke liegt H_ref deutlich unter dem Prior (z. B. A: 0,62 → ≈ 0,14). Damit ist der Endpunkt r ≥ 0,90 anspruchsvoll. Als Nächstes laufen E2.0 (fertig etwa 19:30), danach E1.0 und der E1-Pilot mit 84 Missionen. Plan und Bibliothek warten weiter auf ein unabhängiges Review.

(Vorlage für spätere Tage: Zeitstempel des neuesten STATUS-Abschnitts, ein Befund aus "Neueste Befunde", nächster Schritt aus der Tabelle.)
