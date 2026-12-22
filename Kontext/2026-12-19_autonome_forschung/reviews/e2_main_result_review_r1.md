# Unabhängige Prüfung der RQ2-Hauptauswertung und der gerichteten Tests

22.12.2026 · Codex als Nichtautor · #104 · Stand ced395b24. **Nach Korrekturen freigegeben** für die gespeicherten Panels ohne Hindernisse. Die Freigabe der Auswertung ist von der Bestätigung einer Hypothese zu unterscheiden.

## Reproduktion

Die [Vorprüfung](e2_main_precheck_75.md) dokumentiert die Reproduktion durch den Autor. Unabhängig davon liest `.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/check_101.py` die Rohdateien. Es prüft die Start- und Referenzpaarung, berechnet aus den Energien alle F2b-Ersttreffer, vergleicht mit `thresholds.csv` und rekonstruiert die 30 Haupttests und 15 Entscheidungen zur gerichteten Bestätigung. Mediane, Wilcoxon und Holm stimmen. Alle 192 Zeitmesszellen enthalten zehn Formen mit drei Messungen. Für die drei in der Zeitinterpretation benutzten Arme stimmen die gemessenen E_arclen-Werte mit den entsprechenden Kurven exakt überein.

| Aussage in Bericht 10 vor Korrektur | Urteil und Grenze |
|---|---|
| Z. 7–8, 19–42, F2a | Freigegeben für N = 1, S1. Der Vergleich benutzt reflektierte Strahlen und eine offene TSP-Tour. Gegen tsp_fill ist kein Netzvorteil gesichert. old500 ist klar schlechter, bei unet630 bleibt die Größe unsicher. Auf VAL sind dit630 und unet630 nicht auf Gleichwertigkeit geprüft. Die 16 TSP-Kandidaten basieren auf derselben Tour mit Kontrollpunktrauschen. |
| Z. 15, 39–41, Zulässigkeit | Wesentliche Ergänzung. Ohne Hindernisse minimiert `run_prior_quality.choose` E_arclen auch bei Grenzverletzung. Nur 69/75 S1-Einzelbahnen bei old500 sind zulässig, bei tsp_fill 74 bzw. 72. Die Startprojektion behebt bei selfsup den fehlenden Startbezug, die S0-Mediane des Startfehlers sind 0,482 bzw. 0,421. |
| Z. 44–50, F2b | Freigegeben für N = 16, erste beobachtete Unterschreitung, einschließlich S1, Zensierung bei 1 000 bzw. 600. Alle 18 Mediane null. Auf CONF25 trifft dit630 mit Adam 30/75-mal, davon 21-mal erst am letzten Messpunkt, ray 0/75. Sieben Dichten früher, keine später, zwei­seitig p = 0,015625, nach Holm 0,140625. Keine belastbare Schrittzahlersparnis. TSVEC β = 1 bleibt in der Familie, trägt wegen der Kopplung keine allgemeine Aussage. |
| Z. 64–77, feste Budgets | Freigegeben, explorativ. Der Einzelkandidat und der Sieger aus 16 haben verschiedene Effektgrößen. Für den Sieger bei Adam 25/100 ist der Unterschied auf CONF25 bei E_arclen unsicher. Die Tests in Bericht 09 sind unbereinigt. |
| Z. 79–93, Zeit | Freigegeben, deskriptiv. Nur zehn VAL-Formen und je ein Start. Die Nullschrittzeit enthält Zielaufbereitung, Projektion und Auswahl. Mediane 0,69 und 0,68 s belegen keine Zeitgleichheit je Paar. Für dit630 gegen ray bzw. tsp_fill enthalten beide Fehlerintervalle 1. |
| Z. 95–108, F2c | Freigegeben für dit630 N = 1 am Endbudget gemäß Festlegung 22.12. 13:41. Alle Dichten haben höheren Ruck nach Bogenlängen-Resampling. Die Zeitachse ist normiert, die Länge wächst. Für Parameterzeit ergeben sich bei Adam Faktoren 0,862 und 0,964 mit p = 0,16 und 0,458. Keine Gleichwertigkeit und keine mechanische Aussage über identische Fahrgeschwindigkeiten. p95 ist kein Maximum. |
| Z. 110–123, Sicherheit | Nach Präzisierung freigegeben. Ein allgemeines Zeitoptimum oder optimaler Verfeinerungsaufwand ist nicht belegt. |

## Eigener Prüfentscheid zu #90

**Freigegeben.** `analyze_directional.py` bestimmt die Richtung ausschließlich durch den VAL-Median, behandelt null als unprüfbar mit p = 1 und behält die vollständigen Familien 3/9/3 bei. Die gerichtete Festlegung für E2.5 wurde nach Datensicht konkretisiert. unet630 hat auf CONF25 einseitig p_Holm = 0,022, das VAL-Ergebnis war nicht signifikant. Dies ist keine Replikation zweier signifikanter Befunde. Alle neun F2b-Positionen sind richtungslos. Für F1 werden zehn Positionen mit konservativer Zensierung geprüft, die separate Familie F1-raw wird nicht geändert. Nur synthetischer Test des F1-Pfads, E1.6 steht aus.

Tests `test_e2.py`, `test_directional.py` und `test_e1_conf.py` bestanden. Die numerische Freigabe gilt für die geprüften Rohdateien. Die generische Prüfung auf gleiche Zellgröße in `Curves` würde einen überall fehlenden Start nicht erkennen. Das unabhängige Skript verlangt hier zusätzlich 75 Schlüssel und identische Startkoordinaten.
