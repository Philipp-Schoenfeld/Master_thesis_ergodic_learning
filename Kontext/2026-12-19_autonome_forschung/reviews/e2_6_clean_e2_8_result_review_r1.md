# Ergebnisprüfung: E2.6-Zeitmessung (neu) und E2.8 (Partikelzahl)

**Prüfer:** Claude Code, 27.12.2026. Auswertung und Text stammen von Antigravity (Commit `c3cf82814`).

**Urteil: nach Textkorrekturen freigegeben.** Alle Zahlen in den Tabellen stimmen. Mehrere Sätze gingen aber über die Daten hinaus, sie sind korrigiert.

## Was nachgerechnet wurde

[verify_e26_e28_nonauthor.py](verify_e26_e28_nonauthor.py) liest die einzelnen Zelldateien (für die Qualität von E2.6 die gespeicherte `curves.csv`) und verwendet keinen Code der geprüften Auswertung.

| Prüfung | Ergebnis |
|---|---|
| E2.6: 60 Zeitmediane | identisch, je 30 Messungen, größtes Verhältnis 1,997 (N = 16, K = 0: 1,313) |
| E2.8: 200 Vergleiche mit 256 Partikeln | Faktoren und p_Holm identisch |
| E2.8: Intervalle | im Median identisch, größte Abweichung 0,086 auf der Log-Skala (anderer Zufallsstart, Median über 24 Werte) |
| E2.8: Varianzzerlegung | Mediane der Vielfalt, p-Werte und E_arclen-Faktoren stimmen |
| E2.8: 24 Zeitzellen | stimmen, nur `selfsup` mit 128 Partikeln über der Grenze (2,40) |

Beide Abbildungen sind angesehen und passen zu den Tabellen.

## Befunde

**M1 · `dit630` mit 16 Schritten „dominiert die gesamte Front“ (wesentlich, behoben).** Der Text legte nahe, dass 16 Schritte so gut sind wie 100, weil die Mediane fast gleich sind (0,244 und 0,246). Gepaart ist der Fehler mit 16 Schritten 8 % größer als mit 32 (1,08 [1,06; 1,12], p = 0,0001) und mit 100 Schritten (1,08 [1,02; 1,11], p = 0,0014). Der Vorsprung vor den U-Nets ist dagegen echt: 0,83 [0,73; 0,89] gegen `unet630`, bei halber Zeit. Der gepaarte Vergleich fehlte bisher und steht jetzt im Bericht.

**M2 · Vielfalt „klar überwiegend aus dem Flow-Rauschen“ (wesentlich, behoben).** Neu gezogene Partikel allein erzeugen schon 44 bis 68 % der Vielfalt des Normalbetriebs, bei `dit630` am meisten. Richtig ist nur, dass das Rauschen mehr beiträgt. Der p-Wert belegt den Unterschied, nicht den Anteil.

**M3 · Vorab festgelegte Erwartung nicht bewertet (wesentlich, behoben).** Erwartet war Sättigung ab 256 Partikeln, also unter 5 % Änderung. Das ganze Intervall liegt nur bei `selfsup` (E_arclen) in diesem Bereich. Bei `dit630` sind mit 1 024 Partikeln roh bis zu 26 % Gewinn mit den Daten vereinbar. „Kein gesicherter Gewinn“ stimmt, „Knie der Kurve“ klang nach einem Nachweis.

**m1 · „Eine einzelne Wiederholung“ als Ursache der auffälligen Zelle (gering, behoben).** Alle drei Messungen auf `rand_gmm_complex_10` sind langsam (49, 57, 79 ms), dazu eine auf `organic_0` (59 ms). Die Ursache ist nicht belegt.

**m2 · Zuwachs der Vielfalt (gering, behoben).** Werden Partikel und Rauschen zugleich variiert, ist der Zuwachs bei `selfsup` gesichert (rund 10 %, p = 0,0002). Der Text nannte ihn „höchstens minimal“.

**m3 · Laufzeitpreis der U-Nets (gering, behoben).** Die 2,6-fache Zeit gilt für 1 024 Partikel. Bei 512 ist es das 1,6-Fache.

## Grenzen

E2.8 hat nur einen Seed je Form und nur VAL. Die Zeiten beruhen auf zehn Formen und einem Rechner. RQ1 mit anderer Partikelzahl ist nicht untersucht. Die Vergleiche der Schrittzahlen untereinander sind explorativ und nicht für Mehrfachtests korrigiert.
