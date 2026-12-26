# E1.5 mit Hindernissen · Vorprüfung durch den Autor (Teil von #140)

**Kein Prüfurteil.** Claude Code hat Auswertung und Text von [08 §11](../08_rq1_e1_1.md) geschrieben und darf sie nicht freigeben. Das Urteil muss von Codex oder Antigravity kommen (`e1_5_result_review_r1.md`).

26.12.2026, nur CPU, nur lesend. [precheck_140_e15.py](precheck_140_e15.py) rechnet aus den Rohdateien der Missionen und nutzt keines der Auswertungsskripte. Nur die Zieldichten kommen aus der Projektbibliothek.

## Nachgerechnet

| Was | Umfang | Ergebnis |
|---|---|---|
| Belief und H(D) aus den Beobachtungen, RBF | alle 600 Missionen, D = 0 bis 60 | größte Abweichung 1,4·10⁻¹² |
| Belief und H(D), AK mit gespeichertem Kernelzustand | 32 Missionen (vier Formen, Seed 0, acht Verfahren) | größte Abweichung 2,1·10⁻¹³ |
| Anhaltende Erholung und Distanz bis r = 0,90 | alle 1 200 (AK sonst aus gespeicherten H-Werten) | 0 Abweichungen |
| Vorzeitige Enden | alle 1 200 | dieselben vier AK-Missionen auf `organic_30` |
| Gemeinsamer Start, unveränderte Starts gegen E1.1 | 75 Paare | überall gemeinsam, 58 unverändert |
| Abstand der Pfade zu den sechs Kreisen | alle Segmente aller Missionen | kleinster Abstand 0,0095, keine Berührung |
| F1, zehn Vergleiche | 24 Dichten, 75 Paare | Mediane gleich, 0/10 nach Holm |
| Rohe Netze gegen Baselines (§11.4), roh gegen 25 Schritte | alle Mediane und p-Werte | gleich |
| Hindernisstrafe (§11.5) | alle 32 Werte, dazu 58 unveränderte Starts | gleich bis auf eine Rundung |

- Bei RBF weichen die unkorrigierten F1-p-Werte leicht ab (zum Beispiel 0,085 statt 0,098). Vermutlich rechnet mein Aufruf bei vielen Nulldifferenzen mit der Näherung und der Bericht mit dem exakten Test. Kein Urteil ändert sich.
- **Korrigiert:** `igreedy`, AK, ΔH_mean bei unveränderten Starts ist +0,026, nicht +0,027.

## Ergänzende Rechnung: Verliert `igreedy` wirklich mehr als die anderen?

§11.5 zeigte nur die Rangfolge der Mediane. Hier wird die Strafe von `igreedy` gepaart gegen die Strafe jedes anderen Verfahrens getestet. Das ist explorativ und nach Sicht auf die Rangfolge entstanden (Holm über sieben Vergleiche je Kernel, Maß und Teilmenge).

- Alle 75 Paare: in 28 von 28 Vergleichen größer (p_Holm ≤ 0,0096). Mediane der Mehrstrafe: RBF +0,015 bis +0,050, AK +0,006 bis +0,025.
- Nur unveränderte Starts: 27 von 28. Ausnahme ist `old500@0` bei AK und ΔH_mean (+0,005, p_Holm = 0,11).

Die Rangfolge ist damit für diese Variante von `igreedy` gestützt. Die Ursache bleibt offen.

## Für den Nichtautor noch offen

- Nicht nachgerechnet: `H_ref` aus den Referenzläufen, die Konfidenzintervalle, E_truth je Mission (nur die Vergleiche daraus), K1 und K2, die Anteile unzulässiger Kandidaten, die verdeckte Zielmasse mit ihren 32 Korrelationen, die 15-Seed-Kontrolle und AK-Beliefs außerhalb der 32 Missionen.
- Zu beurteilen: Deutung von F1 bei starker Zensierung (RBF), Umgang mit den vier vorzeitigen Enden, Fairness der Hindernisbehandlung von `igreedy`, Formulierungen in 08 §11 und 99 §1, §3, §8 bis §10.

```powershell
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/precheck_140_e15.py   # etwa 7 Minuten
```
