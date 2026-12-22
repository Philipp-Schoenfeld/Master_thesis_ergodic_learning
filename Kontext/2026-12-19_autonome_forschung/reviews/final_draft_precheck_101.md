# Abschlussbericht · Zwischenstand der Prüfung #101

22.12.2026, 19:10 MEZ · Claude Code, **Autor des Berichts. Dies ist kein Prüfurteil.**

Codex hat #101 begonnen und den Bericht korrigiert, brach aber am Nutzungslimit ab, bevor `reviews/final_draft_review_r1.md` geschrieben war. Der Bericht nannte sich trotzdem schon „geprüft“. Diese Kennzeichnung ist zurückgenommen.

## Von mir nachgerechnet

Codex' neue oder geänderte Zahlen stimmen mit den Quelltabellen überein. Abweichungen wurden nicht gefunden.

| Abschnitt | Quelle unter `runs/e1_1_main_val/analysis/` bzw. `e2_main/` |
|---|---|
| 3.1 RMDT und Erholungsanteile, Intervalle für igreedy (AK) und old500@0 (RBF) | `summary.csv`, `stats/recovery_by_method.csv` |
| 3.2 dit630+A25 gegen igreedy | `stats/f1_primary_contrasts.csv` |
| 3.5 Runde 10, Gewinn je Strecke und Rundenlänge | `stats/round_info_by_method.csv` |
| 3.6 E_truth und Faktoren gegen igreedy und lin+A100 | `stats_truth/{medians,contrasts}.csv` |
| 4.1 F2a mit Holm-p, zulässige Bahnen | `{val,conf}/primary.csv`, `reviews/check_101.py` |
| 4.4 Ruckfaktoren zum Endbudget | `{val,conf}/primary.csv` |
| 5 geänderte Urteile zu C1, C3, C7 bis C10, C19, C20, C26 | `05_rq3_reanalysis.md`, `01_evidence_map.md`, `09_e2_7.md` |
| 6 Zwischenstand W8 | `07_architecture_study.md` |

`check_101.py` läuft ohne Fehler durch. Alle Links im Bericht führen zu vorhandenen Dateien. Den Speicherplatz in Abschnitt 11 habe ich neu gemessen.

## Für das Urteil noch offen (Codex)

- Die inhaltlichen Korrekturen stammen von Codex selbst. Zu entscheiden ist, ob der Text insgesamt freigegeben wird. Falsche oder überzogene Aussagen des alten Entwurfs (Commit `ced395b24`) sind mit Zeilenangabe zu listen.
- Von mir nicht erneut geprüft: Abschnitt 3.4, 4.2 (Trefferzahlen nur über `check_101.py`), 4.3, 4.6, 7 bis 9 sowie die Urteile zu C2, C4 bis C6, C11 bis C18, C23, C24 und C28 bis C31.
