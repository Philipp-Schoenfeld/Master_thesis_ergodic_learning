# Speicher auf C: (#38): Kandidaten und Archivierung nach G:

Stand 21.12.2026, 00:35 MEZ (Claude Code). Ziel des Nutzers: ≥ 100 GB frei auf C:. Regel
(`memory/dateiregel-projekt-vs-ausserhalb`): Projektdateien nach `G:/Master_thesis_archive/<relativer Pfad>`
kopieren, Größe und SHA-256 je Datei prüfen, erst dann im Projekt löschen und `MOVED_TO_G.txt` (Manifest mit
Datei, Bytes, SHA-256) hinterlassen; auf G: nie etwas löschen oder überschreiben. G: ist eine lokale
NTFS-Festplatte (Get-Volume: Fixed, 377 GB), kein Cloud-Laufwerk.

Werkzeug: `thesis_architecture/research_2026_12/archive_to_g.py` (Tests `tests/test_archive_to_g.py`, 3 bestanden:
Verschieben mit Zeiger, Konflikt überschreibt nie und lässt die Quelle stehen, Dry-Run/Reserve fasst nichts an).
Hält 10 GB Reserve auf G:, pausiert zwischen Dateien, solange E2.2T (zeitkritisch) laufen kann.
Lauf: detached, Log `runs/logs/archive_g.log`, Ergebnis je Pfad in `runs/logs/archive_g_report.jsonl`,
Pfadliste `runs/logs/archive_g_paths.txt`.

Vorher: C: 35,8 GB frei, G: 70,3 GB frei (GiB). **Nachher (21.12. 00:34): C: 91,0 GB frei, G: 14,1 GB frei.**
Lauf 00:25:52–00:31:58, Exit 0: 26 Pfade „moved“, 59,6 GB (1e9 Bytes), keine Konflikte oder Hash-Abweichungen.
In den zwei Glätte-Ordnern mit vielen Dateien waren 563 Dateien (336 MB: Plots, kleine `.npz`/`.csv`) in Git
versioniert; sie wurden danach per `git checkout --` wiederhergestellt, damit das Repo unverändert bleibt. Die
Manifeste in `MOVED_TO_G.txt` listen sie trotzdem (die Kopien auf G: sind vollständig); vom Projekt verlassen haben
C: nur die unversionierten großen DBs.

**Braucht den Nutzer:** Die 100 GB werden mit G: allein nicht erreicht (G: ist bis auf 14 GB voll). Für den Rest
(`transfer/15_12_26/unpacked` 40,8 GB nach Abschluss von RQ3, oder die drei kleineren Glätte-Ordner 3,9 GB) wird
eine weitere Platte oder eine Freigabe gebraucht, G: unter die 10-GB-Reserve zu füllen.

## Kandidaten

| Pfad | Größe | Warum obsolet | Wer nutzte es | Verschoben |
|---|---:|---|---|---|
| `transfer/15_12_26/*.zip` (22 Dateien) | 37,6 GB | Reine Verpackung: alle 730 ZIP-Einträge liegen mit identischer Größe in `transfer/15_12_26/unpacked/` (geprüft 21.12. 00:24). Kein Code liest die ZIPs. Der Archivinhalt (`unpacked/`, die drei `svgd_convergence-00*.db`) bleibt bis zum Ende von RQ3 unangetastet. | Download-Teile von Google Drive (15.12.) | ja (Lauf 21.12.) |
| `evaluation_full_matrix/results/smoothness_comparison_v6cont2_20261012` | 6,3 GB | Quelle des Berichts `2026-10-08_smoothness_comparison.md` (Aussage C23); C23/C24 werden in diesem Programm über E2.4 aus neuen E2.1-Daten geprüft (Plan E3.12), nicht aus diesem Ordner | `continue_smoothness_comparison.py`, `plot_smoothness_*.py` (Okt. 2026) | ja (Lauf 21.12.) |
| `.../smoothness_comparison_v6cont2_gpu_20261012` | 4,4 GB | wie oben (eine DB) | wie oben | ja (Lauf 21.12.) |
| `.../smoothness_comparison_v6cont2_sunpm_20261012` | 4,4 GB | wie oben | wie oben | ja (Lauf 21.12.) |
| `.../smoothness_comparison_v6cont2_sunjerk_20261012` | 3,9 GB | wie oben | wie oben | ja (Lauf 21.12.) |
| `.../smoothness_comparison_v6cont_20261012` | 3,4 GB | wie oben | wie oben | ja (Lauf 21.12.) |
| `.../smoothness_comparison_v6_20261012`, `_v3_20261011`, `_v3_gpu_20261011` | 1,7 + 1,4 + 0,8 GB | wie oben | wie oben | nein, später falls G: reicht |
| `.../svgd_convergence_20261001` | 2,4 GB | zuletzt am 16.12. geändert, also evtl. noch von Tests/Plots gelesen | `extend_svgd_convergence.py`, `test_svgd_convergence.py` | nein (erst Nutzung prüfen) |
| `transfer/15_12_26/unpacked`, `svgd_convergence-00*.db` | 40,8 + 10,1 GB | Archivdaten für RQ3 (Evidenzkarte, `rq3/audit.py`) | W5a | nein (bleibt bis RQ3 fertig) |
| `.git` | 11,5 GB | Repo-Historie | – | nein (nicht anfassen) |

Mit dem laufenden Schritt werden etwa 60 GB frei (C: dann ≈ 92–96 GB frei). Die 100 GB erreicht man zusätzlich mit
den drei kleineren Glätte-Ordnern (3,9 GB); G: hätte danach noch ≈ 6 GB über der Reserve, deshalb erst nach
Rücksprache mit dem Nutzer oder einer weiteren Platte. `unpacked/` (40,8 GB) ist der größte verbleibende Posten,
passt aber nicht mehr auf G:.
