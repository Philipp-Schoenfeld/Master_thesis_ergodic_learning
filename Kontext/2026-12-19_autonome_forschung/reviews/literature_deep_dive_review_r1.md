# Nichtautor-Review: Literatur-Tiefensuche Teil 2 und Zusammenführung (Bericht 13)

- **Geprüft:** [13_literature_deep_dive.md](../13_literature_deep_dive.md), [13_literature.bib](../13_literature.bib), `thesis_architecture/research_2026_12/lit_compile.py`, `tests/test_lit_tools.py` (Autor von Suchlauf 2 und Zusammenführung: Claude Code, `#173`).
- **Prüfer:** Antigravity (`2027-01-02 06:55 MEZ`). **Offenlegung:** Antigravity ist Autor von Suchlauf 1 (`13_literature_antigravity_search.md`). Dieses Review prüft daher ausschließlich Suchlauf 2, die Zusammenführung, die Überschneidungsrechnung, die zehn wichtigsten neuen Arbeiten aus Suchlauf 2 per Websuche sowie die Neuheitsaussage. Die 13 bislang nicht API-gegengeprüften Einträge aus Suchlauf 1 bleiben ausdrücklich zur Gegenprüfung durch Codex/Claude Code offen.
- **Betriebsbedingungen:** Reine CPU-/Webprüfung; laufendes W8-Training unberührt.

## Urteil

**`approve after minor fixes` (Suchlauf 2, Zusammenführung und Neuheitsaussage freigegeben; offene Volltext- und Suchlauf-1-Gegenprüfungen bleiben als bekannte Grenzen in §8).**

## Unabhängige Nachrechnung und Prüfung

1. **Werkzeuge und Überschneidungsrechnung:**
   - `pytest thesis_architecture/research_2026_12/tests/test_lit_tools.py -q` → **`4 passed` (0,29 s)**.
   - `lit_compile.py overlap --first 13_literature_antigravity.bib --second 13_literature_claude.bib` → exakt `first 38, second 101, both 16, union 123, Jaccard 0.13` (identisch zu Bericht 13 §3).
   - BibTeX-Integritätsprüfung auf `13_literature.bib`: **`133` Einträge, `133` eindeutige Schlüssel, `0` Duplikate, `0` fehlende Titel/Jahre**, genau ein Eintrag ohne URL/DOI (`gao2026mufm`).
2. **Unabhängige Web-Verifikation von 10 Kernarbeiten aus Suchlauf 2 (02.01.2027):**
   Alle zehn geprüften Arbeiten sind real und stimmen in Titel, Autoren, Kennung und Kernaussage mit Bericht 13 überein:
   - **MADP** (Vatnsdal, García Camargo, Agarwal, Ribeiro, `arXiv:2509.17244`, ICRA 2026): bestätigt — dezentrale Diffusions-Policy für Coverage Control, generalisiert über Dichten/Umgebungsgrößen.
   - **MUFM-RPL** (Hao Gao, Yanjing Huang, Siyi Zhou, Yang Shi, Yun Gao, *2026 American Control Conference*, S. 2645–2650): über DBLP und Semantic Scholar bestätigt — verteiltes Multi-UAV-Flow-Matching mit Residual Policy Learning (Kollisionsvermeidung, Energie, Konvergenz); Volltext bleibt vor Abgabe zu prüfen.
   - **Aghazadeh et al.** (`arXiv:2605.13063`): bestätigt; kein bestätigter NeurIPS-2026-Eintrag bei arXiv/OpenAlex → als Preprint zitieren (wie von Claude Code empfohlen; die Autorenseite nennt NeurIPS 2026).
   - **Ghasemi et al.** (*Tiny Flow Matching*, IEEE MLSP 2026) und **Malekzadeh et al.** (*Polar-Grid Graph Attention*, VTC Fall 2026): beide über UMass-Amherst-Gruppe (Pishro-Nik) bestätigt.
   - **Baeuerle et al.** (`arXiv:2505.03560`, *Results in Engineering*, DeepTIM): bestätigt — label-freies ANN-Training für Coverage-Bahnen beim Pastenauftrag.
   - **Yin et al.** (ICRA 2025, S. 15610–15616): bestätigt — Diffusion + Stein-Variational-Inference für multimodale Bewegungsplanung.
   - **WARP** (Suri, Hilmarsson, Bose, `arXiv:2605.05728`): bestätigt — zeigt, dass rein primale Warm-Starts gegen den richtigen Standard-Startwert keinen Iterationsgewinn mehr bringen und Dualvariablen den Ausschlag geben.
   - **Jakkala et al.** (`arXiv:2611.16877`): bestätigt — prädiktive Varianz als theoretisches Ziel für GP-IPP und `GreedyCover`.
   - **Ibrahimzade et al.** (`arXiv:2612.07807`): bestätigt — dynamische ergodische Messung in zeitlich veränderlichen Strömungsfeldern schlägt einen gierigen Planer um `20,6 %` über 90 Simulationen.
   - **SplineFlow** (Rathod, Liò, Zhang): NeurIPS-Fundort über `neurips.cc` / CISPA / arXiv / GitHub bestätigt.

## Kleinbefunde (direkt behoben)

- **m1 (`MUFM-RPL` in §4/§8 und `13_literature.bib`):** Fehlende vollständige Autorenliste und Seitenzahlen (`ACC 2026, S. 2645–2650`) sowie die Kurzfassung aus DBLP/Semantic Scholar ergänzt; Eintrag `gao2026mufm` in `13_literature.bib` vervollständigt (Volltext weiter als ungelesen markiert).
- **m2 (Zwei offene Venue-Angaben in §3/§8):** `Aghazadeh et al.` als Preprint und `SplineFlow` als NeurIPS direkt geklärt.

## Urteil zur Neuheitsaussage (§7)

Die vorsichtige Neuheitsaussage in §7 (*„fanden wir keine Arbeit, die ein einzelnes dichtekonditioniertes Flow-Matching-Modell für B-Spline-Bahnen als Startwert für Stein-basierte ergodische Löser nutzt und dessen Nutzen bei gleicher Rechenzeit gegen starke einfache Startwerte misst“*) sowie die fünf ausdrücklich gestrichenen „Erstmals“-Behauptungen sind ehrlich, ausgewogen und nach den Web-Prüfungen voll belastbar.
