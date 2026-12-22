# Vorprüfung zu #75 · RQ2-Hauptauswertung (`10_rq2_prior.md`)

22.12.2026 · Claude Code · **Kein Urteil. Der Prüfer ist der Autor des Berichts und von `analyze_e2.py`.** Das Relay hat die Aufgabe dem Autor zugeteilt. Hier steht nur, was sich mechanisch prüfen lässt. Die Freigabe durch Codex oder Antigravity steht aus.

## Geprüft

1. **Reproduktion:** Beide Befehle aus dem Bericht in neue Ordner ausgeführt. Alle zehn Dateien unter `e2_main/val` und `e2_main/conf` sind bytegleich.
2. **Nachrechnung ohne `analyze_e2.py`** (`reviews/e2_main_precheck_75.py`, direkt aus `curves.csv`):
   - F2a stimmt auf beiden Formsätzen überein: Faktoren, Zahl der Dichten mit Netzvorteil und p-Werte.
   - F2b, Adam-Teil: Mediane, Zahl der Dichten und Trefferquoten stimmen. Die p-Werte weichen ab (dit630, VAL: 0,014 statt 0,031). Mein Skript nutzte wegen der vielen Nulldifferenzen die Normalnäherung, `stats.py` entfernt sie und rechnet exakt. Der exakte Wert ist richtig: 6 von 6 Dichten mit gleichem Vorzeichen ergeben 2/2⁶ = 0,031.

## Gefunden und im Bericht korrigiert

- **M1:** Die Trefferzahl für 1,5 × R* war falsch angegeben: 26–30 statt „26–31“.
- **M2:** `decisions.md` (22.12. 13:41) verlangt für CONF25 zusätzlich den einseitigen Test in VAL-Richtung. Im Bericht fehlte er. Er ist ergänzt und ändert keine Aussage.

## Offen für den Nichtautor

- Deutung und Sicherheitstabelle, vor allem: Trägt „kein nachgewiesener Rohvorteil gegen `tsp_fill`“ beide Formsätze?
- Ist die Sättigung von F2b ausreichend erklärt? Alle Differenzen ungleich null sprechen für das Netz (6:0, 4:0, 7:0 auf VAL, 7:0, 4:0, 3:0 auf CONF25).
- Zeitaussagen aus zehn Formen, TSVEC- und Sun-Teil von F2b, F2c, Ruck in Parameterzeit.
