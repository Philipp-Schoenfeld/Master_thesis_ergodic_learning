# Vorprüfung zu #77 · W6 (V1-Ergebnis, Code zu V2 und V3)

22.12.2026 · Claude Code · **Kein Urteil. Der Prüfer ist der Autor von `run_w6.py`, `analyze_w6.py` und `11_w6_varianten.md`.** Das Relay hat die Aufgabe dem Autor zugeteilt, die Antigravity-Sitzung davor hat nichts hinterlassen. **V2 und V3 bleiben gesperrt**, bis Codex oder Antigravity `reviews/w6_review_r1.md` mit einer Freigabe anlegt.

## Geprüft (`reviews/w6_precheck_77.py`, nur CPU)

1. **Reproduktion:** `v1_val`, `v1_conf` und `v2_plan` sind in neuen Ordnern bytegleich.
2. **V1 ohne `analyze_w6.py`, `analyze_e2.py` und `stats.py` nachgerechnet:** Faktoren, K′, Messpunkte und p_Holm stimmen für alle zwölf Kontraste.
3. **Informationsterm der Guidance:** stimmt mit direkter GP-Konditionierung überein (RBF 0,170106 gegen 0,170107, AK 0,0308356 gegen 0,0308357). Der Gradient stimmt mit finiten Differenzen überein.
4. **Kettenbefehle:** Alle fünf Aufrufe aus `w6_chain.ps1` laufen durch die echten Parser.

## Gefunden und behoben

- **M1, Text zu stark:** Die Umkehr nach E_param ist für old500 nicht belegt (0,82 [0,64; 1,00], beim nächstniedrigeren Messpunkt 0,97 [0,84; 1,07]). In `11_w6_varianten.md` und `99_abschlussbericht.md` korrigiert.
- **M2, fehlende Kontrolle in V2:** V2b vergleicht CFG 1 mit Cache gegen das Original ohne Cache. Ein Vorteil könnte allein vom Cache stammen. `analyze_w6.py` rechnet jetzt zusätzlich gegen CFG 2 mit Cache (`V2b_cached`, explorativ, ohne neue Läufe). Die registrierten Tests sind unverändert.
- **M3, Kettenstart:** `w6_chain.ps1` und `e1_4_5_chain.ps1` konnten gleichzeitig mit einer anderen Kette die GPU anfordern. Beide weichen jetzt aus und warten zufällig lange. Der Ablauf ist nur auf Syntax geprüft, nicht ausgeführt.

## Hinweise für den Nichtautor

- **H1, β = 1 bedeutet je Runde etwas anderes.** Verhältnis der Gradientennormen Information zu Ziel (Median, sechs Missionen mit dit630, 3 Formen × 2 Kernel, 8 ODE-Schritte): Runde 1: 50–98, Runde 2: 1,2–9,6, Runde 3: 0,3–2,3, Runde 5: 0,01–0,22. Ein Grund ist die Normierung mit 1/Z²: Bei leerem Belief greift die Untergrenze von Z. β wird nicht angepasst, weil es vorab festgelegt ist.
- **H2, Fehlerwahrscheinlichkeit von V3:** Holm gilt je Endpunkt. Über RMDT90 und mittleres H zusammen liegt die Grenze bei 10 %, nicht bei 5 %. Klarstellung in `decisions.md`.
- **H3, Abstürze auf der CPU:** Der DiT-Vorwärtslauf stürzt auf der CPU gelegentlich nativ ab (`access violation` in `nn.Linear`). Mit und ohne Guidance gleich oft, je 2 von 5 Läufen. `test_w6.py` bestand 4 von 7 Läufen (11 Tests), 3 stürzten ab, unabhängig von der Threadzahl. Ursache unbekannt. Kein Test ist inhaltlich gescheitert. Ein Absturz im Review ist deshalb zu wiederholen und kein Befund gegen W6. Ob es auf der GPU auftritt, ist nicht geprüft. E1.1 lief dort vollständig durch.
- Nicht geprüft: Speicherbedarf und Zeit auf der GPU.