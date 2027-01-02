# Teilprüfung: Literatur-Nachtrag in Bericht 13 (#186)

- **Geprüft:** [13 §§2, 4a, 4b, 5–8](../13_literature_deep_dive.md), [core_papers_matrix.csv](../literature_second_pass/core_papers_matrix.csv), [Protokoll `r7`](../literature_second_pass/search_log_crossref_r7.csv), [13_thesis_master.bib](../13_thesis_master.bib). Autor: Antigravity.
- **Prüfer:** Claude Code, 02.01.2027. **Offenlegung:** §§1–7 von Bericht 13 und Bericht 14 stammen ursprünglich von Claude Code. Korrekturen in §§5–7 und in Bericht 14 sind deshalb keine unabhängige Prüfung dieser Teile.
- **Grenze:** WebFetch und WebSearch waren in dieser Sitzung nicht freigegeben. **Kein Volltext wurde gelesen.** Grundlage sind die in Suchlauf 2 gespeicherten Abstracts (`hits.jsonl`, nur lokal), das Suchprotokoll und unser eigener Code.

## Urteil

**Nicht freigegeben (`revise`).** Die Aussagen auf Abstract-Ebene stimmen überwiegend. Vier Deutungen gingen zu weit und die Sättigungsaussage für CrossRef ist nicht belegt. Diese Punkte sind korrigiert. Die Volltextzahlen bleiben ungeprüft.

## Befunde (korrigiert)

| Nr. | Schwere | Aussage vorher | Befund |
|---|---|---|---|
| L1 | wesentlich | CrossRef-Runden `r5` und `r6` ohne neue Konkurrenten, Sättigung über zwei Quellen erfüllt | Das Protokoll zählt in `new_relevant_count` 33 (`r5`), 29 (`r6`) und 29 (Nachholung) neue relevante Treffer, zusammen 91 in 27 von 65 Anfragen. Die Titel fehlen, also ist „0 direkte Konkurrenten“ nicht nachprüfbar. Jede Anfrage lieferte genau 10 Treffer bei mindestens 3 475 gemeldeten. Sättigung ist nur für arXiv belegt |
| L2 | wesentlich | MISO-Garantie als „direkte theoretische Grundlage“ für `mix1` | Die Garantie steht im Abstract, überträgt sich aber nicht. `run_part_b.py` ruft `rq.solve` ohne `independent` auf, die 16 Kandidaten sind also über den SVGD-Kern gekoppelt (`run_prior_quality.py:173-176`). Die Tour läuft im Pool anders als allein. Außerdem gälte die Garantie nur gegenüber dieser einen Tour |
| L3 | wesentlich | ProxPI „erklärt mechanistisch“ unsere Hohlring-Ausfälle | ProxPI behandelt das Zentrieren auf den Prior bei jedem Update. Unser Netz liefert einmalig den Start. Die Ursache der Ausfälle ist bei uns nicht untersucht |
| L4 | mittel | WARP erkläre Grenzen primaler Startwerte „auf beschränkten Lösern“ und den Bedarf an `λ₀` | Der Abstract führt das Versagen auf eine Eigenschaft von Innere-Punkte-Verfahren zurück. Für TSVEC oder SVGD folgt daraus nichts Belegtes |
| L5 | mittel | Faktor `~3·10⁴` gegenüber Aghazadeh et al. | Vergleicht fremdes Training mit unserer Inferenz. Unser eigenes Training, die andere Hardware und die Bahnqualität fehlen. Faktor gestrichen |
| L6 | gering | Takubo et al.: „weniger sehr schlechte Fälle“ ohne Bedingung | Gilt laut Abstract für den Abbruch nach Zulässigkeit. In 13 §5.1 und 14 A5 ergänzt |

## Die sechs Schlüsselarbeiten

„Bestätigt“ heißt: steht so im gespeicherten Abstract.

| Arbeit | Bestätigt | Nicht überprüfbar ohne Volltext |
|---|---|---|
| Aghazadeh et al. (2605.13063) | Training je Zieldichte und Nebenbedingungen; analytische Bahn auf einem Kreisring plus gelernte Abbildung; Rate `O(1/√K)`; asymptotische Ergodizität | 4–12 min CPU, rund 100 min GPU, Netzgrößen, Gegner und Korrelationswerte |
| MADP (2509.17244) | Diffusions-Policy, Imitation eines allwissenden Experten, räumlicher Transformer, wechselnde Zahl, Lage und Varianz der Dichten | 0,36 s je Schritt, 70k Schritte, 50 Städte, Liste der Gegner |
| WARP (2605.05728) | 30–46 % gegen schwachen Start, kein Gewinn rein primaler Starts gegen `(l+u)/2`, Divergenz bei exaktem `x*` ohne Dualwerte, 23 auf 3 Schritte, 76 % mit WARP | 22,6 / 5,4 / 3,3 / 23,7 Schritte (in sich stimmig: 76 % und 85 %), +7,8 %, NeurIPS-Fundort |
| Takubo et al. (2606.17317) | 300 Szenarien, bis 32 % weniger Schritte, 16 % weniger Zeit, gleiche Endkosten, Flow-Matching-Decoder braucht weniger Daten, iSpaRo 2026 | 3,54 gegen 4,20 s (ergibt 15,7 %, passt), Faktor 7,5 beim p99 (1,62 gegen 12,16, passt), ein Euler-Schritt |
| MISO (2411.02158) | zwei Modi, drei Aufgaben mit DDP, MPPI und iLQR, Garantie `≤` Standardstart, ICRA 2026 mit DOI | `K = 32` und **für welchen Modus die Garantie gilt**. Logisch folgt sie nur, wenn der Standardstart wirklich zu Ende gerechnet und nach Endkosten ausgewählt wird. Eine Auswahl nach Startkosten allein genügt nicht |
| ProxPI (2609.00941) | weicher Kostenterm, Nachteil des Zentrierens auf den Prior, Rückkehr auf das Niveau ohne Prior, größeres Rollout-Budget hilft nicht | Fortschrittswerte 0,000 und 0,895–0,989, fünf Plattformen |

## Übrige Prüfungen

- **§4b, Abstract-Ebene:** SplineFlow, SteinSQP, SVIP, DARE, Ekşi & Kumbasar (8,8 auf 5,9 Schritte, ein Abbruch weniger), LPAC und Lança et al. widersprechen dem Abstract nicht. Für GLENS, FEO und KDP liegt lokal kein Abstract vor. Hughes et al. und GreedyCover (RSS) habe ich nicht abgeglichen.
- **Ibrahimzade et al.:** 20,6 % bestätigt. Der Abstract nennt zusätzlich einen handgestimmten Gegner, der gleichauf liegt. Das gehört dazu, wenn die Arbeit als Gegenbeispiel zitiert wird.
- **Die 13 Einträge aus Suchlauf 1:** nicht geprüft. Zwölf arXiv-Kennungen kommen weder in den lokalen Suchtreffern noch in `related_work` vor, für die Dissertation von Miller fehlt ein Direktlink.
- **Gesamtbibliografie:** 333 Einträge, keine doppelten Schlüssel oder arXiv-Kennungen. Ein doppelter Titel (Diffusion Policy) ist berechtigt: RSS 2023 und IJRR 2024.
- **Bericht 14:** Die Zitate von WARP und Takubo tragen die Aussagen dort. Der Satz zu MISO und ProxPI war zu stark und ist korrigiert. Keine der Aussagen A1 bis A5 hängt davon ab.

## Offen für einen Agenten mit Webzugriff

1. Die rechte Spalte der Tabelle oben am Volltext prüfen, zuerst MISO (Modus der Garantie) und Aghazadeh (Trainingszeit).
2. Die 13 Einträge aus Suchlauf 1 nachschlagen.
3. Die 65 CrossRef-Anfragen mit gespeicherten Titeln wiederholen und die als relevant gezählten Treffer sichten.
