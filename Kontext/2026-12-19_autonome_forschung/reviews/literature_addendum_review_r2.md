# Teilprüfung 2: Aghazadeh et al. am Volltext (#186)

- **Geprüft:** alle Aussagen zu Aghazadeh et al. (arXiv 2605.13063) in [13 §§4, 4a, 6, 7](../13_literature_deep_dive.md) und [core_papers_matrix.csv](../literature_second_pass/core_papers_matrix.csv). Autor der Extraktion: Antigravity.
- **Prüfer:** Claude Code, 02.01.2027. §§4, 6 und 7 stammen teils von Claude Code, die Korrekturen dort sind keine unabhängige Prüfung.
- **Quelle:** `papers/Papers/2605.13063v1.pdf` (55 Seiten, Fassung v1 vom 13.05.2026), Text mit `pypdf` ausgelesen. [Runde 1](literature_addendum_review_r1.md) hatte diese lokale Kopie übersehen.
- **Grenze:** WebSearch und WebFetch waren erneut nicht freigegeben. Von den 21 als gelesen geführten Arbeiten liegt nur diese eine lokal vor.

## Urteil

**Aghazadeh et al.: nach Korrektur freigegeben.** Alle Zahlen der Extraktion stimmen. Drei Punkte fehlten, zwei davon schwächen unsere Abgrenzung. **Der übrige Nachtrag bleibt nicht freigegeben.**

## Einzelne Aussagen

| Aussage | Ergebnis | Fundstelle |
|---|---|---|
| Netz `(s, y) ∈ ℝ³ → ℝ²`, SiLU, 4 Lagen / 199K und 12 Lagen / 920K | bestätigt | Tab. 4, S. 30 |
| 30 bis 50 RK4-Schritte, radiale Bahn auf einem Kreisring | bestätigt | S. 30, 37 |
| nicht auf die Dichte konditioniert | bestätigt („unconditional spatial pushforward“) | §5, S. 9 |
| Training je Zieldichte und Nebenbedingungen | bestätigt | Abstract, S. 1 |
| 4 bis 12 min CPU, rund 100 min auf RTX 2080 Ti, 3 000 Epochen | bestätigt. Die Checkliste im Anhang nennt abweichend 12 bis 25 min je Versuch | S. 30, 32, 52 |
| sechs Gegner | bestätigt | Tab. 1, S. 7 |
| FMEC-Stein / -Sinkhorn `ρ = −0,12 / −0,08` | bestätigt für **eine** Sperrzone. Bei vier sind es −0,09 und −0,07 | Tab. 1, S. 7 |
| `K = 128` bis 300 Zyklen, Rate `O(1/√K)` | bestätigt | S. 30, 31 |
| keine Splines, kein Warm-Start, keine Tour als Gegner | bestätigt, im ausgelesenen Text kommt keiner der Begriffe vor | – |
| Preprint | bestätigt für v1, die Checkliste am Ende ist die von NeurIPS | S. 1, 49 |

## Ergänzt, weil es fehlte

1. **Wesentlich: Die Autoren schlagen die Dichtekonditionierung selbst vor.** Für zeitlich veränderliche Dichten nennen sie „conditioning v_θ on a target descriptor“ (Anhang P.4, S. 48). Umgesetzt ist das dort nicht. Die Thesis darf die Umsetzung und Messung beanspruchen, nicht die Idee. Ergänzt in 13 §§4 und 7 und in [99 §7](../99_abschlussbericht.md).
2. **Wesentlich: Schnell geht es auch ohne Training.** Ihr analytischer Gegner (Time-warping) braucht 0,08 bis 0,11 s je Bahn bei `ρ = 0,69` und `0,86`, ihr eigenes Modell 0,78 s (Tab. 10, S. 44). Der Satz in 13 §6, `B2` habe eine „direkt quantifizierte Lücke“, ging deshalb zu weit und ist ersetzt. Hardware und Güte sind mit unseren Messungen nicht vergleichbar.
3. **Gering, berichtigt am 02.01.2027 (#189):** Diese Runde meldete zuerst, die Quelle dieses Gegners fehle in unserer Literatur. Das war falsch. Sie steht als `malekzadeh2025robust` in `13_literature.bib` und `13_thesis_master.bib`, der DOI dort ist kleingeschrieben. Gefehlt hat sie nur im Vergleich in 13 §4. Dort ist sie jetzt nach ihrem gespeicherten Abstract ergänzt, der Volltext ist ungelesen.

**Für die Verteidigung merken:** FMEC stammt von Sun et al., also aus der Methodenfamilie unseres Sun-Lösers. In dieser Arbeit bewegt es sich auf Milano kaum und deckt die Dichte nicht ab (S. 44). Wie die Autoren es eingestellt haben, steht an keiner Stelle, die ich gefunden habe. Ein Widerspruch zu unseren Ergebnissen folgt daraus nicht, die Frage könnte aber kommen.

## Wirkung auf Bericht 14

Keine. Aghazadeh et al. werden dort nicht zitiert, und `T3` beansprucht ohnehin keinen Durchsatzvorteil.

## Weiter nicht überprüfbar ohne Web

- Volltextzahlen der übrigen 20 Arbeiten, zuerst **MISO** (für welchen Modus die Garantie gilt) und **MADP** (0,36 s je Schritt, Gegner).
- 12 der 13 Einträge aus Suchlauf 1, sie kommen in den lokalen PDFs nicht vor. **Teilweise bestätigt ist `yu2014correlated`:** Autoren, IROS und 2014 stimmen laut Literaturverzeichnis des AK-Papers ([9]). Der Titel lautet dort aber „… and its application to **informative path planning for** persistent monitoring tasks“. Vermutlich mischt unser Eintrag den Titel der arXiv-Fassung mit dem Fundort IROS. Vor Abgabe nachschlagen.
- Die 91 CrossRef-Treffer ohne Titel.
