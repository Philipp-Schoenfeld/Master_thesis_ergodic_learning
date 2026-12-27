# W6 · Neue Varianten V1–V3

Stand 27.12.2026 · V1 und Code: Claude Code (#71), [unabhängig geprüft durch Codex](reviews/w6_review_r1.md); V2-Auswertung und Bericht: Antigravity (#97, [Hauptmediane & Holm in #136 geprüft](reviews/w6_v2_result_review_r1.md); Zusatzanalyse korrigiert und geprüft); V3-Auswertung und Bericht: Antigravity (#139), nach Korrekturen [unabhängig geprüft](reviews/v3_e18_result_review_r1.md) (#140).

## Kurzantwort

| Variante | Frage | Stand |
|---|---|---|
| **V1** Bester von 16 Kandidaten | Lohnt sich die Auswahl? | **Roh ja. Der registrierte Zeitvergleich scheitert bei allen drei Netzen** (geprüft; auch mit dem schnellen V2-Sampler `v1_conf_c1`, [geprüft in #141](reviews/w6_v1_conf_c1_review_r1.md)). Ein einzelner Kandidat mit mehr Adam-Schritten hat am aufgerundeten Messpunkt das kleinere E_arclen. Der Vorteil bleibt für beide U-Nets beim Abrunden (Original) bzw. nahe Gleichstand (`_c1`) erhalten. Bei exakter Zeitgleichheit bleibt dit630 offen. |
| **V2** Billigere Inferenz (CFG 1, Konditionierung nur einmal berechnet) | Gleiche Qualität in weniger Zeit? | **Angenommen für alle drei Netze auf CONF25 und VAL (`accept_v2 = True`; [Hauptmediane & Holm in #136 geprüft](reviews/w6_v2_result_review_r1.md), Zusatzanalyse explorativ geprüft).** Rohzeit bei N = 16 auf 29,1 % (U-Nets) bzw. 56,2 % (dit630) gesenkt (≤ 60 %); bei den aus VAL-Zeiten abgeleiteten, abgerundeten Schrittbudgets (4,6–12,8 % kürzer als Original auf VAL; keine direkte Zeitmessung auf CONF25) sinkt E_arclen auf 25/25 CONF25-Dichten auf Faktor 0,187–0,582 (alle p_Holm = 8,9·10⁻⁸). V2a (±5 % Äquivalenz bei K = 25) ist nicht belegt: old500_c1 ist konsistent besser als CFG 2, während CFG 2 bei multimodalen GMMs hilft. Bei E_param verschlechtert sich unet630_c1 durch die 200 E_arclen-Adam-Schritte. |
| **V3** Belief-Guidance beim Sampling (`β = 1`) | Weniger Strecke bis zur Rekonstruktion? | **Abgelehnt (`0/8` primäre Zellen angenommen auf VAL).** Obwohl `H_mean` in 3/4 Zellen und `RBF +A25 RMDT90` nach Holm signifikant sinken (`p_Holm ≤ 0,031`), erreicht keine Zelle die registrierte 10-%-Mittelwertreduktion (`1,5–5,6 %` bei RMDT90, `0,1–3,0 %` bei `H_mean`), bei `1,30–2,01×` Planungszeit. Zerlegung (explorativ): Der Informationsterm allein hilft deutlich (`−9,0 %` RBF / `−11,2 %` AK bei RMDT90), doch der ergodische Zielterm (`β = 0`) schadet fast ebenso stark (`+8,2 %` / `+6,3 %`), sodass sich beide Effekte weitgehend aufheben. Keine CONF25-Bestätigung fällig. |
| **Reserve #4** Adaptive Abbruchregel (`< 1 % / 5 It.`) | Gleiche Qualität (±5 %) in ≤ 60 % Adam-Schritten? | **Für Adam-SVGD Kriterium verfehlt (`0/14` Zellen bei `K = 100/500`, `0/20` im `τ`-Sweep, [geprüft](reviews/early_stopping_review_r1.md), [10_rq2_prior.md](10_rq2_prior.md) & [e2_early_stopping/](e2_early_stopping/)).** Bei K = 100 laufen die Netze im Mittel `76–92 %` der Schritte (`93–98 %` der Zeit). Frühe Plateaus führen in der Kontrolle bei zwei `ray`-Läufen zu `3,3–3,9×` Fehler. **Positiver Kontrast:** Bei gekoppeltem `TSVEC β = 1` vermeidet das Behalten des besten Stands offline die Spätdrift (außer bei `ray` `0,18–0,38×` des Fehlers nach 1 000 Schritten). |

## V1 · Bester von N Kandidaten

Daten: E2.1 (VAL, 24 Dichten), E2.5 (CONF25, 25 Dichten), je drei Starts, Zeiten aus E2.2T (zehn VAL-Formen). Die Regeln standen vor der Rechnung in `decisions.md` (22.12., #71). Faktoren unter 1 sprechen für 16 Kandidaten.

**V1a, ohne Verfeinerung.** Geprüft wird, ob E_arclen nach Startprojektion (S1) um mehr als 20 % sinkt. Die Auswahl minimiert E_arclen ohne Ausschluss von Randverletzungen. Auf CONF25 sind bei N = 16 für old500, dit630 und unet630 jeweils 71, 74 und 74 der 75 Gewinner zulässig, bei N = 1 jeweils 69, 75 und 75. Die Tabelle zeigt Mediane der pro Dichte gemittelten Logverhältnisse nach Rücktransformation und 95-%-Bootstrap-Intervalle.

| Netz | VAL: Faktor [KI] | CONF25: Faktor [KI] | p_Holm (CONF25, gegen 0,8) |
|---|---|---|---:|
| old500 | 0,50 [0,42; 0,59] | 0,56 [0,45; 0,60] | 9·10⁻⁸ |
| dit630 | 0,60 [0,52; 0,67] | 0,56 [0,53; 0,63] | 8·10⁻⁷ |
| unet630 | 0,50 [0,47; 0,56] | 0,49 [0,44; 0,69] | 8·10⁻⁷ |

**V1b, Zeitbudget aus gemessenen Laufzeiten.** 16 Kandidaten mit 25 Adam-Schritten gegen einen Kandidaten, der die gesparte Zeit in Adam-Schritte steckt. Geprüft wird, ob V1 höchstens 5 % schlechter ist. Alle hier verglichenen Gewinner auf CONF25 sind zulässig.

| Netz | Zeit für N = 16 + 25 Schritte | Schritte bei N = 1 in dieser Zeit | E_arclen, CONF25 | E_param, CONF25 |
|---|---:|---:|---|---|
| dit630 | 0,43 s | 94 (Messpunkt 100) | **1,55 [1,41; 1,77]** | 0,86 [0,72; 0,99] |
| unet630 | 0,90 s | 356 (Messpunkt 500) | **3,48 [3,30; 4,07]** | 0,66 [0,59; 0,73] |
| old500 | 0,91 s | 350 (Messpunkt 500) | **5,43 [5,05; 6,58]** | 0,82 [0,64; 1,00] |

- Alle drei Tests auf Nichtunterlegenheit nach E_arclen scheitern (p_Holm = 1), auf VAL ebenso.
- **Das Aufrunden gibt N = 1 mehr Zeit.** Am gewählten Messpunkt braucht dit630 0,444 s (+3,5 %), unet630 1,193 s (+32 %) und old500 1,241 s (+36 %). Beim nächstniedrigeren Messpunkt bleibt N = 16 bei beiden U-Nets unterlegen (Faktor 2,18 [1,97; 2,62] bei 200 Schritten für unet630, 3,38 [3,12; 4,43] für old500). Bei dit630 umfasst das Intervall gegen 50 Schritte sowohl Gleichstand als auch Nachteile über 5 % (1,04 [0,95; 1,16]).
- **Das Ergebnis hängt vom Maß ab.** Adam minimiert hier E_arclen. Beim selben Gewinner spricht E_param explorativ für N = 16 bei dit630 und unet630, auch am niedrigeren Messpunkt. Bei old500 liegt die ungerundete obere KI-Grenze bei 0,998, der zweiseitige Wilcoxon-p-Wert bei 0,067. Gegen 200 statt 500 Schritte liegt der Faktor bei 0,97 [0,84; 1,07]. Diese Umkehr ist weniger robust. Die E_param-Vergleiche sind ohne Holm-Korrektur.
- **Bei gleicher Schrittzahl** bleibt der Vorteil für N = 16 erhalten. Nach 25 Schritten beträgt der Faktor 0,63–0,72, nach 1 000 Schritten 0,73–0,82 (E_arclen, CONF25). Nach E_param ist er bei 1 000 Schritten nicht mehr nachweisbar. Bei der Verfeinerung wirkt neben der Auswahl auch die Kopplung der 16 Kandidaten durch Adam-SVGD.
- **Kein Merkmal des gelernten Priors:** 16 Strahlen statt einem bringen roh sogar mehr (0,42 auf CONF25).
- **Grenze:** Die Zeiten stammen von zehn VAL-Formen, die Schrittzahl K′ ist zwischen gemessenen Budgets interpoliert. Bei den U-Nets dominiert die Inferenz für 16 Kandidaten (0,83 s gegen 0,13 s). Genau das verkleinert V2, deshalb wird V1b mit dem schnellen Sampler wiederholt.

## V2 · Billigere Inferenz

**Was die gespeicherten Daten zeigen** (Stage A, VAL, ein Start je Form, `w6/v2_plan/v2_plan.csv`): CFG 1 braucht beim Sampling das 0,55-Fache der Zeit. Nach 20 Adam-Schritten liegt der mittlere Faktor bei dit630 bei 1,07 (90-%-KI 0,95–1,20), bei unet630 bei 0,95 (0,84–1,07). Gleichheit innerhalb von ±5 % ist damit weder belegt noch widerlegt.

**Planung:** Die Streuung je Form ist groß (Standardabweichung 0,33–0,36 auf der Logskala). Selbst mit zehn Starts je Form erreicht der ±5-%-Test im günstigsten Fall nur 48 % Power. Er bleibt trotzdem registriert. Dazu kommt ein Endpunkt, der die praktische Frage direkt beantwortet: Ist CFG 1 besser, wenn die gesparte Zeit in Adam-Schritte fließt?

**Entscheidung je Netz auf CONF25.** V2 erfordert bei N = 16 ohne Verfeinerung höchstens 60 % der Originalzeit und nach Abrunden der bezahlbaren Adam-Schritte einen Vorteil in E_arclen gegenüber dem Original nach 25 Schritten (V2b, Holm über drei Netze). Das Feld `accept_v2` verbindet beide Bedingungen. Die Äquivalenz nach 25 Schritten (V2a) wird gesondert geprüft. Die symmetrischen Grenzen auf der Logskala entsprechen Faktoren von 1/1,05 bis 1,05, sekundär 1/1,10 bis 1,10.

**Kontrolle (explorativ, `V2b_cached`).** CFG 1 wird zusätzlich mit CFG 2 mit Cache verglichen. Die Originalimplementierung bündelt beide CFG-Zweige in einem Batch, der Cache-Pfad wertet sie nacheinander aus. Ein unterschiedliches Testergebnis allein kann den Zeitgewinn daher keiner einzelnen Ursache zuordnen.

### Ergebnisse V2 (24.12.2026, Hauptvergleiche geprüft)

[Prüfung #136](reviews/w6_v2_result_review_r1.md) bestätigt Mediane und Holm-Korrekturen. Die V2b-Budgets stammen aus interpolierten VAL-Zeiten. Es liegen keine Messungen gleicher End-to-End-Zeit auf CONF25 vor.

Alle vier Läufe von `w6_chain.ps1 -Stage v2` endeten planmäßig mit Exit 0 (`e6_2_time_val` 03:38–04:11 Uhr ohne CPU-Konkurrenz, 180/180 Zellen; `e6_2_cfg_val` 450/450 Zellen, 3 Starts × 25 Formen; `e6_2_cfg_conf` 1 500/1 500 Zellen, 10 Starts × 25 Formen; `e6_2_pool_conf` 450/450 Zellen, 3 Starts × 25 Formen). Sämtliche S3-Gewinner (K ≥ 10) in allen drei Kurvenläufen sind zu 100 % zulässig (0 Randverletzungen). In S1 (K = 0, CONF25, 250 Paare) ist `_c1` mindestens so zulässig wie CFG 2 (`dit630_c1` 250/250 vs. 249/250, `unet630_c1` 248/250 vs. 245/250, `old500_c1` 245/250 vs. 241/250).

**Gemessene Laufzeiten (`e6_2_time_val`, `w6/v2_conf/v2_time.csv`, zehn VAL-Formen, je 3 Wiederholungen):**

| Netz | N = 16, K = 0: Orig / `_c2` / `_c1` | Rohzeitfaktor `_c1` (≤ 0,60?) | N = 16, K = 25: Orig / `_c2` / `_c1` | N = 1, K = 0: Orig / `_c2` / `_c1` |
|---|---|---|---|---|
| old500 | 0,786 / 0,439 / **0,229 s** | **0,291** (ja) | 0,853 / 0,505 / 0,295 s (0,346×) | 0,121 / 0,164 / 0,086 s (0,713×) |
| dit630 | 0,337 / 0,343 / **0,189 s** | **0,562** (ja) | 0,404 / 0,419 / 0,255 s (0,632×) | 0,206 / 0,335 / 0,183 s (0,891×) |
| unet630 | 0,787 / 0,440 / **0,229 s** | **0,291** (ja) | 0,853 / 0,507 / 0,297 s (0,348×) | 0,120 / 0,169 / 0,088 s (0,731×) |

- **Ursachentrennung (`_c2` vs. `_c1`, explorativ):** Bei beiden U-Nets halbiert bereits das einmalige Berechnen der Konditionierung (`_c2`) die N = 16-Rohzeit (0,558–0,559×), und der Wegfall des unkonditionierten CFG-Zweigs (`_c1`) halbiert sie ein zweites Mal (0,291×). Bei `dit630` ist `_c2` bei N = 16 minimal langsamer (1,018×), weil der Cache-Pfad beide CFG-Zweige nacheinander statt in einem gemeinsamen Batch auswertet; bei N = 1 verlangsamt `_c2` alle drei Netze (1,36–1,63×), während `_c1` auch bei N = 1 schneller bleibt (0,71–0,89×).

**V2b · Registrierter Haupttest bei aus VAL-Zeiten abgeleiteten Schrittbudgets (N = 16, abgerundet gegen V2, E_arclen, `w6/v2_conf/v2_primary.csv` & `v2_val/v2_primary.csv`; keine direkte Zeitmessung auf CONF25):**

| Netz | Zielzeit Orig K = 25 | K′ (Messpunkt abger., Zeitdelta) | VAL: Faktor [95-%-KI] (n< / 24) | CONF25: Faktor [95-%-KI] (n< / 25) | p_Holm (CONF25) | `accept_v2` | CONF25 E_param (expl.) |
|---|---:|---|---|---|---|---|---|
| old500_c1 | 0,853 s | 242,3 (**K = 200**, −12,8 %) | 0,222 [0,175; 0,249] (24/24) | **0,187 [0,159; 0,215]** (25/25) | 8,9·10⁻⁸ | **ja** | 0,796 [0,642; 0,941] |
| dit630_c1 | 0,404 s | 82,2 (**K = 75**, −4,6 %) | 0,527 [0,499; 0,609] (24/24) | **0,582 [0,508; 0,627]** (25/25) | 8,9·10⁻⁸ | **ja** | 0,954 [0,931; 1,121] |
| unet630_c1 | 0,853 s | 238,8 (**K = 200**, −12,1 %) | 0,301 [0,285; 0,352] (24/24) | **0,325 [0,266; 0,335]** (25/25) | 8,9·10⁻⁸ | **ja** | **1,147 [1,053; 1,339]** |

- **Urteil V2:** Alle drei Netze erfüllen auf CONF25 (und VAL) sowohl das Zeitkriterium (≤ 0,60) als auch V2b (25/25 Dichten besser, obwohl der abgerundete Messpunkt 4,6–12,8 % weniger Zeit nutzt als das Original bei K = 25). **V2 ist damit nach der vorab festgelegten Regel für alle drei Netze angenommen (geprüft).**
- **Cache-Kontrolle (`V2b_cached`, explorativ):** Auch gegen gecachtes CFG 2 (`_c2`, K = 25) senkt `_c1` mit den gesparten Schritten (K = 100 bei K′ = 107,5 / 108,5 für die U-Nets; K = 75 bei K′ = 87,9 für `dit630`) E_arclen auf 25/25 CONF25-Dichten auf Faktor 0,297 [0,247; 0,354] (`old500_c1`), 0,582 [0,508; 0,627] (`dit630_c1`) und 0,459 [0,405; 0,506] (`unet630_c1`, je einseitiges p = 3,0·10⁻⁸; VAL: 0,318 / 0,527 / 0,426). Der Zeitvorteil stammt also nicht allein vom Cache (mit dem #77-Vorbehalt der sequentiellen `_c2`-Auswertung).
- **Metrikvorbehalt (E_param, explorativ, ohne Holm):** Adam optimiert E_arclen. Derselbe nach E_arclen gewählte Gewinner zeigt unter E_param bei `old500_c1` (200 vs. 25) auf CONF25 ebenfalls eine Verbesserung (0,796, p = 0,0088; VAL 1,006), bei `dit630_c1` (75 vs. 25) keinen klaren Unterschied (0,954; VAL 0,976), bei `unet630_c1` (200 vs. 25) aber eine **Verschlechterung** (CONF25 1,147 [1,053; 1,339], 18/25 höher, p = 0,055; VAL 1,261 [1,161; 1,465], 19/24 höher, p = 0,0020). Bei 100 Schritten (`V2b_cached`) bleibt `unet630_c1` unter E_param neutral (CONF25 0,975, VAL 1,003). Für eine Thesis mit primärem E_param gilt der V2b-Gewinn daher nicht unverändert.

**V2a · Äquivalenz bei gleicher Schrittzahl K = 25 (N = 16, E_arclen, `v2_primary.csv` & `v2_exploratory.csv`):**

| Netz | Panel | Median-Faktor [95-%-KI] | Mittel-Faktor [90-%-KI] | p_Holm (±5 %) | p_Holm (±10 %, sek.) |
|---|---|---|---:|---:|---:|
| old500_c1 | VAL (24 / 75) | **0,807 [0,730; 0,892]** (20/24 < 1) | 0,773 [0,685; 0,872] | 0,997 | 0,985 |
| dit630_c1 | VAL (24 / 75) | 0,921 [0,881; 1,031] (16/24 < 1) | 0,983 [0,928; 1,042] | 0,356 | **0,030** |
| unet630_c1 | VAL (24 / 75) | 1,002 [0,923; 1,082] (11/24 < 1) | 0,998 [0,939; 1,060] | 0,303 | **0,022** |
| old500_c1 | CONF25 (25 / 250) | **0,836 [0,693; 0,948]** (20/25 < 1) | 0,792 [0,699; 0,897] | 1,000 | 0,965 |
| dit630_c1 | CONF25 (25 / 250) | 0,979 [0,958; 1,101] (16/25 < 1) | 1,088 [0,995; 1,189] | 1,000 | 0,836 |
| unet630_c1 | CONF25 (25 / 250) | 0,974 [0,938; 1,027] (17/25 < 1) | 1,030 [0,954; 1,113] | 1,000 | 0,237 |

- **V2a ist auf CONF25 weder bei ±5 % noch bei ±10 % belegt** (auf VAL nur ±10 % für `dit630_c1` und `unet630_c1`). Gemäß der Regel darf bei fester Schrittzahl K = 25 daher **nicht** von „gleicher Qualität“ gesprochen werden.
- **Zwei entgegengesetzte Ursachen (explorativ nach Formfamilie, CONF25 K = 25):**
  1. Bei **`old500`** scheitert der Äquivalenztest, weil CFG 1 **konsistent besser** ist als CFG 2 — nicht nur nach 25 Schritten (0,836, p = 0,0031), sondern bereits roh (K = 0: 0,663 [0,493; 0,911], p = 0,00038) und bei K = 100 (0,892 [0,772; 0,937], p = 0,00049) sowie unter E_param (K = 25: 0,791).
  2. Bei **multimodalen GMMs (n = 6)** hilft CFG 2 allen drei Netzen bei K = 25: Der Median-Faktor `_c1 / Orig` beträgt auf CONF25-GMMs **1,700** (max. 2,102) für `dit630`, **1,397** (max. 1,846) für `unet630` und **1,239** (max. 1,714) für `old500` (auf VAL-GMMs ebenso: 1,218 / 1,158 / 0,957). Auf Polygonen (`ana_poly`, n = 7), Glyphen (n = 8) und organischen Formen (n = 4) liegt CFG 1 dagegen bei oder unter 1 (CONF25-Mediane: `dit630` 0,958 / 0,999 / 0,965; `unet630` 0,964 / 0,917 / 0,970; `old500` 0,742 / 0,761 / 0,509). Diese Familien-Heterogenität erklärt, warum `dit630_c1` auf CONF25 trotz Median 0,979 (16/25 < 1) einen Mittelwert-Faktor von 1,088 aufweist.
  3. **Unter V2b (aus VAL-Zeiten abgeleitete Budgets) überkompensieren die zusätzlichen Adam-Schritte diesen GMM-Nachteil vollständig:** Selbst auf den sechs CONF25-GMMs liegen alle Faktoren klar unter 1 (`old500_c1` Median 0,204, max. 0,302; `unet630_c1` 0,284, max. 0,380; `dit630_c1` 0,536, max. 0,738).

**Wiederholung von V1 mit dem schnellen Sampler (`w6/v1_conf_c1`, explorativ, CONF25, 3 Starts, 75 Paare):**
- **V1a (roh S1, N = 16 vs. N = 1, E_arclen)** bleibt klar erfüllt: `old500_c1` 0,535 [0,434; 0,595], `dit630_c1` 0,529 [0,411; 0,608], `unet630_c1` 0,512 [0,426; 0,643] (je 25/25 < 1, p_Holm ≤ 4,2·10⁻⁷; zulässige S1-Gewinner für N = 1 bzw. N = 16: `dit630_c1` 75/75 in beiden Pools, `unet630_c1` 75/75 bzw. 74/75, `old500_c1` 74/75 bzw. 73/75).
- **V1b (gleiche Zeit, N = 16 + 25 vs. N = 1 + K′)** scheitert trotz der stark verkürzten U-Net-Inferenz weiterhin bei allen drei Netzen (`p_Holm = 1`):

| Netz (`_c1`) | Zeit N = 16 + 25 | K′ (Messpunkt ≥ K′, Zeitdelta) | E_arclen (≥ K′) | E_arclen (≤ K′) | E_param (≥ K′, expl.) |
|---|---:|---|---|---|---|
| dit630_c1 | 0,255 s | 34,4 (K = 50, +12,5 %) | 1,117 [0,827; 1,312] | 0,680 [0,572; 0,756] (K = 25) | 0,805 [0,684; 1,050] |
| unet630_c1 | 0,297 s | 96,2 (K = 100, +2,6 %) | **1,476 [1,295; 1,903]** | 1,017 [0,830; 1,148] (K = 50) | 0,859 [0,667; 1,057] |
| old500_c1 | 0,295 s | 93,4 (K = 100, +4,8 %) | **1,683 [1,520; 2,075]** | 1,014 [0,974; 1,163] (K = 50) | 0,799 [0,672; 0,964] |

- Bei den U-Nets schrumpft K′ von 350–356 auf 93–96; der Aufrundungszuschlag bei K = 100 beträgt nur noch 2,6–4,8 %, dennoch liegt N = 1 bei E_arclen klar vorn (1,48–1,68×), und selbst beim starken Abrunden auf K = 50 bleibt N = 16 bei 1,01–1,02. Bei `dit630_c1` liegt K′ = 34,4 zwischen K = 25 (0,680) und K = 50 (1,117, +12,5 % Zeit); exakte Zeitgleichheit bleibt dort offen. Bei größerem Budget (N = 16 + 100 gegen N = 1 + 200; K′ = 128–186) nähern sich alle drei Netze dem Gleichstand (1,001–1,076). N = 1 braucht für 200 Schritte bei den U-Nets 6 %, bei `dit630_c1` aber 34 % mehr Zeit. Für `dit630_c1` ist der Vergleich deshalb zugunsten von N = 1 verzerrt. Am niedrigeren Messpunkt K = 100 liegt N = 16 vorn (0,70–0,75). Unter E_param spricht V1b explorativ wieder für N = 16 (0,80–0,86).

Die [geprüfte Übersicht](reviews/section7a_seed_rq2_figures_review_r1.md) nutzt Messungen aus E6.2T. Nur vier der zehn Formen kommen auch in E2.2T vor. Die Zeitbudgets im rechten Teil sind aus VAL abgeleitet. Die schattierte Äquivalenzzone gilt nur für V2a.

![W6 Übersicht: E6.2T Zeitgewinn durch CFG=1 + Caching (V2) und gepaarte CONF25-Urteile (V1/V2)](section7a_seed_rq2_figures/fig_w6_v1_v2_summary.png)

### Mechanismus-, Glattheits- und 10-Seed-Diagnose zu V2 (explorativ, in #136 reproduziert)

Zur Erklärung der V2a-Familienheterogenität, der Glattheitskosten von V2b und der statistischen Power von `e6_2_cfg_conf` (`10` Starts × `25` Formen) wurden sämtliche `1 950` gespeicherten Zell-JSONs (`e6_2_cfg_val`, `e6_2_cfg_conf`, inkl. aller `16` startprojizierten Kandidaten `candidates_cp` je Zelle) sowie `e6_2_time_val` read-only ausgewertet (`analyze_w6_v2_mechanism.py all`, `5/5` Unit-Tests bestanden, exakte Reproduktion aller `12/12` primären V2-Zellen aus `v2_primary.csv` mit `max |Δ| = 0,0`; Ausgaben unter `w6/v2_mechanism/`).

1. **Explorative Unterschiede zwischen Formfamilien**
   - **Pool-Diversität & Geometrie (CONF25, 25 Dichten × 10 Starts):** Der Verzicht auf CFG (`_c1`) erhöht bei allen drei Netzen die paarweise Kandidaten-Streuung im `N = 16`-Pool signifikant (`pool_pair_rms`: `old500` **`+23,1 %`**, `dit630` **`+19,0 %`**, `unet630` **`+10,0 %`**, alle `p = 5,96·10⁻⁸`) sowie den effektiven Pool-Rang (`+4,6–10,2 %`, `p ≤ 0,039`) und die Rohbahnlänge (`+6,0–11,5 %`, `p ≤ 1,2·10⁻⁷`). Bei `old500` (ohne Start-Inpainting) sinkt zudem der rohe Startfehler um **40 %** (`0,051` vs. `0,086`, `p = 5,96·10⁻⁸`), die zulässige Pool-Quote steigt (`97,5 %` vs. `93,1 %`, `p = 2,7·10⁻⁴`) und S1-Randkontakte halbieren sich (`0,136` vs. `0,300`, `p = 0,0039`).
   - **Auf Nicht-GMM-Strukturen (`n = 19` CONF25: Glyphen, Polygone, organische Formen)** sind die Unterschiede bereits bei S1 sichtbar. Schon roh (`K = 0`, S1) schlägt `_c1` CFG 2 bei allen drei Netzen deutlich (`old500` `0,558×`, `unet630` `0,825×`, `dit630` `0,850×`, alle `p ≤ 2,7·10⁻⁴`) und bleibt bei `K = 25` besser oder neutral (`0,706× / 0,956× / 0,966×`).
   - **Kein Netz verpasst auf den GMMs einen Modus (Neuberechnung 26.12.).** Auf den sechs GMMs von CONF25 kommt jede ausgewählte Bahn jeder Komponente auf höchstens zwei Mahalanobis-Einheiten nahe, mit CFG 1 wie mit CFG 2 und an den acht geprüften Stützstellen (je 60 Paare pro Netz und Stützstelle). Modusverlust erklärt den Nachteil von CFG 1 bei K = 25 also nicht. Bei K = 25 liegen mit CFG 1 im Mittel 74–75 % der gespeicherten Abtastpunkte im Zielbereich (Rasterdichte ≥ 10 % des Maximums), mit CFG 2 sind es 79–81 %. Die Anteile sind in Parameterzeit gemessen. Der Unterschied zeigt sich bei allen drei Netzen (gepaarter Median −4,6 bis −6,3 Prozentpunkte, je p = 0,031, dem kleinstmöglichen Wert bei sechs Dichten). Mit den längeren V2b-Budgets kehrt sich das um (+2,1 bis +6,6 Prozentpunkte). Das passt zum Energieunterschied, beweist die Ursache aber nicht. Die ursprüngliche Tabelle zählte irrtümlich auch Glyphen mit Gauß-Komponenten mit und ist ersetzt.
   - Die diskrete Zeit-Qualitäts-Kurve umfasst auch einen nicht dominierten Punkt des ursprünglichen `dit630` bei K = 200 (interpoliert 0,858 s, medianes E_arclen 0,103719).

2. **P12-Glattheits-Zielkonflikt (`v = 1`, `v2_smoothness_tradeoff.csv`, CONF25 25 Dichten × 10 Starts):**

| Netz | Vergleich (`_c1 / Orig`) | `jerk_phys` (`v = 1`) | `acc_phys` (`v = 1`) | `curvature_p95` | `jerk_constant` (`T = 1`) | Länge `L` |
|---|---|---:|---:|---:|---:|---:|
| old500 | `K = 0` (S1) | **0,606 [0,553; 0,699]** | **0,830 [0,790; 0,863]** | **0,750 [0,665; 0,793]** | 0,850 | 1,115 |
| dit630 | `K = 0` (S1) | **0,733 [0,696; 0,808]** | **0,864 [0,846; 0,915]** | **0,822 [0,808; 0,898]** | 0,935 | 1,071 |
| unet630 | `K = 0` (S1) | **0,697 [0,639; 0,745]** | **0,851 [0,838; 0,882]** | **0,819 [0,780; 0,845]** | 0,826 | 1,060 |
| old500 | `K = 25` (gleiche Schritte) | **0,731 [0,704; 0,752]** | **0,892 [0,865; 0,913]** | **0,816 [0,767; 0,856]** | 0,852 | 1,051 |
| dit630 | `K = 25` (gleiche Schritte) | **0,889 [0,820; 0,913]** | **0,941 [0,908; 0,963]** | **0,903 [0,847; 0,955]** | 0,929 | 1,028 |
| unet630 | `K = 25` (gleiche Schritte) | **0,817 [0,767; 0,849]** | **0,925 [0,897; 0,946]** | **0,891 [0,860; 0,964]** | 0,937 | 1,049 |
| old500 | `V2b` (`K = 200` vs. `25`) | **0,897 [0,808; 0,960]** | 0,980 [0,942; 1,002] | 1,202 [1,074; 1,327] | 1,368 | 1,138 |
| dit630 | `V2b` (`K = 75` vs. `25`) | **0,996 [0,950; 1,074]** | 1,008 [0,963; 1,039] | 1,124 [1,093; 1,186] | 1,181 | 1,066 |
| unet630 | `V2b` (`K = 200` vs. `25`) | **1,071 [0,924; 1,172]** | 1,046 [0,965; 1,073] | 1,372 [1,262; 1,430] | 1,591 | 1,139 |

- Bei gleicher Schrittzahl (`K = 0` und `K = 25`) ist CFG 1 über alle drei Netze hinweg im gepaarten Median bei Ruck und Beschleunigung für v = 1 sowie beim 95. Krümmungsperzentil günstiger (explorativ, alle p ≤ 0,00022 auf CONF25). Beim Ruck für T = 1 reicht p dagegen bis 0,0115. Bei den zusätzlichen Adam-Schritten in V2b (75–200 gegenüber 25) ergibt sich ein gemischtes Bild. Der physikalische Ruck `jerk_phys` bleibt bei `old500` sogar glatter (`0,897×`, `p = 0,00056`) und bei `dit630`/`unet630` ohne signifikanten Unterschied (`0,996× / 1,071×`, `p ≥ 0,81`; VAL `0,860 / 1,040 / 1,009×`). Einzig `curvature_p95` steigt moderat (`1,12–1,37×`), während der Anstieg von `jerk_constant` (`1,18–1,59×`) vorwiegend aus der Pfadverlängerung (`L³`) folgt.

3. **10-Seed-Varianzzerlegung (ICC), asymptotische TOST-Power und 3-Seed-Validierung (`v2_ten_seed_icc_tost.csv`, CONF25):**
   - Bei K = 25 beträgt die geschätzte Streuung zwischen Formen 0,202–0,348 (ICC 0,291–0,511). Die Simulation unter angenommener Gleichheit mit 20.000 Ziehungen ergibt selbst bei verschwindender Seed-Varianz für die ±5-%-Marge auf allen 25 Formen eine geschätzte Teststärke von 0 bis 0,00095. Für die nachträglich betrachteten 19 Nicht-GMM-Formen steigt sie bei `dit630` und `unet630` auf 0,9978 bzw. 0,99945, bei `old500` beträgt sie 0,00005. Dies beschreibt die Abhängigkeit von der Formauswahl unter Modellannahmen.
   - **Gegenprobe 3 Seeds vs. 10 Seeds:** Über alle 12 `(Netz, Kontrast)`-Zellen reproduzieren die ersten drei Seeds (`0..2`) die 10-Seed-Mediane auf **`−9,3 %` bis `+8,0 %`** genau (Median der absoluten Abweichung **`2,4 %`**, KI-Breitenverhältnis `1,03–1,93×`). Die ersten drei Seeds sind eine Teilmenge der zehn. Das ist eine interne Sensitivitätsprüfung.

![W6 V2: Zeit und Fehler, Formfamilien, Anteil der Abtastpunkte im Zielbereich der GMMs und Glattheit (CONF25)](w6/v2_mechanism/fig_w6_v2_mechanism_pareto.png)

![W6 V2 Fallbeispiele (CONF25): GMM-Beispiel (dit630) vs. old500-CFG1-Vorteil auf organic](w6/v2_mechanism/fig_w6_v2_gmm_vs_old500_cases.png)

## V3 · Belief-Guidance

Das Netz wird während der Integration auf das Planungsziel und auf die erwartete Verringerung der Unsicherheit gelenkt (`belief_guidance.py`). Zwei Fassungen, mit Informationsterm (β = 1) und ohne (β = 0), je roh und mit 25 Adam-Schritten. Starts, Rauschen und Planer-Seeds sind mit E1.1 gepaart. Codehashes, Checkpoints und Protokoll stimmen mit E1.1 überein.

- **Einschränkung:** Der beste Kandidat wird weiter nach der ergodischen Energie gewählt, nicht nach dem Informationsterm. Das kann den Effekt verkleinern.
- **Der Informationsterm wirkt fast nur in den ersten Runden.** In sechs kurzen Testmissionen war sein Gradient in Runde 1 im Median 50- bis 98-mal so groß wie der des Planungsziels, in Runde 2 noch 1- bis 10-mal, in Runde 5 höchstens 0,22-mal. β = 1 heißt also: erst fast nur Information, später fast nur Ziel. Ein möglicher Nutzen ist deshalb vor allem in der frühen Phase zu erwarten.
- Die Guidance bewertet 32 Messorte auf der ganzen Bahn. Gefahren werden höchstens 5 Längeneinheiten, gemessen wird in festen Streckenabständen. Der Informationsterm schätzt die Verringerung der Varianz spektraler Koeffizienten.
- Je Kernel und Verfeinerungsstufe müssen p_Holm < 0,05 und mindestens 10 % Rückgang des Mittelwerts gegenüber dem ungelenkten Arm zusammen vorliegen. Holm umfasst je vier Vergleiche für RMDT90 und für mittleres H bei D = 1–60. Über beide Familien beträgt die Fehlerschranke 10 %. Bei vorzeitigem Ende bleibt RMDT konservativ bei 60. Ein nur über beobachtete Strecken gebildetes H ist rein deskriptiv.

### Ergebnisse V3 (27.12.2026, VAL)

`w6_chain.ps1 -Stage v3` endete am 26.12.2026 um 22:27:13 MEZ mit Exit `0` (`e6_3_guided_val` 16:47:01–21:31:21, 600/600 Missionen in 284,0 min, `0` vorzeitige Enden, `0` konkurrierende Missionen; danach `analyze_e1.py` und `analyze_w6.py v3`). Alle 8 primären Kennzahlen wurden über `analyze_v3_e18_report.py v3` (`--refined_run e1_4_factorial_val`, Ausgaben unter `w6/v3_report/` und `w6/v3_val_e14/`) gegen `w6/v3_val/v3_primary.csv` mit `max |Δ| = 0,0` reproduziert.

**Registrierte Hauptfamilien (`V3-RMDT90` und `V3-H_mean`, 24 unabhängige VAL-Dichten, Holm je 4 Tests, `w6/v3_val/v3_primary.csv`):**

| Familie | Kernel | Vergleich (`β = 1` vs. ungelenkt) | Median Δ [95-%-KI] | Mittel A vs. B | Mittelwert-Rückgang | p_Holm | `accept` |
|---|---|---|---:|---|---:|---:|---|
| `V3-RMDT90` | RBF | `dit630g1@0 − dit630@0` | −0,17 [−2,00; +1,33] | 50,83 vs. 51,62 | 1,5 % | 0,501 | **nein** |
| `V3-RMDT90` | RBF | `dit630g1+A25 − dit630+A25` | 0,00 [−1,00; 0,00] | 57,33 vs. 58,39 | 1,8 % | **0,031** | **nein** |
| `V3-RMDT90` | AK | `dit630g1@0 − dit630@0` | −3,00 [−4,00; +1,33] | 35,28 vs. 37,36 | 5,6 % | 0,195 | **nein** |
| `V3-RMDT90` | AK | `dit630g1+A25 − dit630+A25` | −0,17 [−7,00; +1,50] | 43,26 vs. 45,31 | 4,5 % | 0,397 | **nein** |
| `V3-H_mean` | RBF | `dit630g1@0 − dit630@0` | −0,0067 [−0,0127; −0,0044] | 0,2487 vs. 0,2564 | 3,0 % | **0,00023** | **nein** |
| `V3-H_mean` | RBF | `dit630g1+A25 − dit630+A25` | −0,0058 [−0,0107; −0,0023] | 0,2680 vs. 0,2752 | 2,6 % | **0,00018** | **nein** |
| `V3-H_mean` | AK | `dit630g1@0 − dit630@0` | −0,0044 [−0,0073; +0,0003] | 0,1927 vs. 0,1969 | 2,1 % | **0,0078** | **nein** |
| `V3-H_mean` | AK | `dit630g1+A25 − dit630+A25` | −0,0028 [−0,0043; +0,0043] | 0,2050 vs. 0,2051 | 0,1 % | 0,684 | **nein** |

- **Urteil V3:** **In `0/8` primären Zellen angenommen (`accept = False`).** Drei `H_mean`-Zellen und `RBF +A25 RMDT90` (dort stark bei 60 zensiert, `n_nonzero = 9`) sind zwar nach Holm signifikant, aber sämtliche Mittelwertreduktionen liegen mit `1,5–5,6 %` (`RMDT90`) bzw. `0,1–3,0 %` (`H_mean`) weit unter der registrierten 10-%-Annahmeschwelle. Gemäß der vorab festgelegten Regel (`decisions.md` 22.12. 15:10) ist keine CONF25-Bestätigung fällig.

**Mechanismus-Zerlegung (`guided_vs_plain = info_term + target_term`, explorativ ohne Holm, `w6/v3_val_e14/v3_exploratory.csv`):**

| Kernel | Endpunkt | Komponente | Vergleich | Median Δ [95-%-KI] | Mittelwert-Rückgang | p (unber.) |
|---|---|---|---|---:|---:|---:|
| RBF | `RMDT90` | `info_term@0` | `dit630g1@0 − dit630g0@0` | **−2,33 [−6,33; −1,33]** | **+9,0 %** | 0,00021 |
| RBF | `RMDT90` | `target_term@0` | `dit630g0@0 − dit630@0` | **+2,33 [0,00; +5,17]** | **−8,2 %** | 0,0015 |
| AK | `RMDT90` | `info_term@0` | `dit630g1@0 − dit630g0@0` | **−4,50 [−6,67; −1,67]** | **+11,2 %** | 0,0011 |
| AK | `RMDT90` | `target_term@0` | `dit630g0@0 − dit630@0` | **+2,67 [−0,17; +4,33]** | **−6,3 %** | 0,0085 |
| RBF | `H_mean` | `info_term@0` | `dit630g1@0 − dit630g0@0` | **−0,0164 [−0,0186; −0,0121]** | **+5,8 %** | 1,2·10⁻⁷ |
| RBF | `H_mean` | `target_term@0` | `dit630g0@0 − dit630@0` | **+0,0079 [+0,0054; +0,0106]** | **−2,9 %** | 5,3·10⁻⁵ |
| AK | `H_mean` | `info_term@0` | `dit630g1@0 − dit630g0@0` | **−0,0069 [−0,0096; −0,0033]** | **+3,4 %** | 1,6·10⁻⁵ |
| AK | `H_mean` | `target_term@0` | `dit630g0@0 − dit630@0` | +0,0032 [−0,0004; +0,0047] | −1,3 % | 0,060 |
| RBF | `RMDT75` | `info_term@0` / `target_term@0` | `g1−g0` / `g0−plain` | **−5,33** / **+2,67** | **+23,8 %** / **−16,2 %** | 5,0·10⁻⁵ / 0,0014 |
| AK | `RMDT75` | `info_term@0` / `target_term@0` | `g1−g0` / `g0−plain` | **−2,00** / **+1,33** | **+14,3 %** / **−9,2 %** | 0,00039 / 0,012 |

- **Zwei gegenläufige Beiträge ohne Adam:** Der spektrale **Informationsterm (`β = 1` gegen `β = 0`) wirkt klar positiv** und senkt `RMDT90` ohne Adam im Mittel um `9,0 %` (RBF) bzw. `11,2 %` (AK) sowie `RMDT75` um `23,8 %` bzw. `14,3 %`. Im Gegenzug **schadet der ergodische Zielterm (`β = 0` gegen ungelenkt) fast ebenso stark** (`+8,2 %` RBF, `+6,3 %` AK bei `RMDT90`; `+16,2 %` / `+9,2 %` bei `RMDT75`). Das passt zu dem Befund, dass auch Adam-Schritte auf dasselbe Belief-Ziel die Rekonstruktion verschlechtern (vgl. [08 §16](08_rq1_e1_1.md)). Ob dieselbe Ursache dahintersteht, ist nicht geprüft. Beide Terme kompensieren sich im Netto-Vergleich weitgehend.
- **Frühphasen- und Verfeinerungsdynamik (`v3_round_dynamics.csv`, `v3_val_e14/v3_exploratory.csv`):** In der ersten Runde (Index 0) unterscheiden sich die Varianten beim Informationsgewinn kaum (RBF `33,3` gegen `33,4`, AK `22,7` gegen `22,8` Nats/m). In der zweiten und dritten Runde (Index 1 und 2, im Folgenden „Runde 1 und 2“) hebt `dit630g1@0` den gemeinsamen GP-Informationsgewinn je Meter in Runde 1 und 2 gegenüber `dit630@0` deutlich an (RBF: `26,9 / 18,8` gegen `24,2 / 16,6` Nats/m, `+11–14 %`; AK: `15,9 / 12,5` gegen `14,8 / 11,6` Nats/m, `+8 %`), was sich in kleinerem `RMDT75` (`−2,00` RBF `p = 0,0077`; `−0,92` AK `p = 0,022`) und `H_mid` (`D = 16..40`: `−0,0102` RBF `p = 5,3·10⁻⁵`; `−0,0057` AK `p = 0,00043`) niederschlägt, während `H_late` (`D = 41..60`) nicht signifikant bleibt (`p = 0,143 / 0,290`). Nach 25 Adam-Schritten (`+A25`) verschwindet der Runde-1-Informationsgewinn fast vollständig (`22,8` vs. `22,8` RBF; `14,4` vs. `14,3` AK), und `info_term+A25` ist bei AK weder bei `RMDT90` (`p = 0,153`) noch bei `H_mean` (`p = 0,360`) signifikant. Gegen `dit630+A100` (aus `e1_4_factorial_val`) bleibt `dit630g1+A25` zwar günstiger (AK `RMDT90 −2,33 [−4,33; −0,33]`, `p = 0,018`; RBF `H_mean −0,0121`, `p = 3,0·10⁻⁶`), liegt aber weiter klar hinter einfachem `dit630@0` (AK `RMDT90 43,26` vs. `37,36`, RBF `57,33` vs. `51,62`). Auch bei AK erreicht `dit630g1@0` (`rec90 = 0,931`, `RMDT90 = 35,28`) nicht `igreedy` (`1,00 / 30,53`).
- **Planungszeit und Familien (`v3_method_summary.csv`, `v3_family_breakdown.csv`):** Bei `0` konkurrierenden Missionen verdoppelt Belief-Guidance (`β = 1`) die mediane Planungszeit je Runde auf AK (`dit630g1@0`: **`1,036 s`** vs. `dit630@0` `0,516 s`, `2,01×`; `dit630g1+A25`: **`1,097 s`** vs. `0,588 s`, `1,86×`) und verlängert sie auf RBF um `+30–36 %` (`0,546 s` vs. `0,400 s`, `1,36×`; `0,617 s` vs. `0,476 s`, `1,30×`; `g0` liegt bei `0,397–0,479 s`). Pro Planungssekunde halbiert sich der Informationsgewinn auf AK (`27,1` gegen `56,9 Nats/s` bei `dit630@0`, `113,1` bei `igreedy`). Über die vier Formfamilien (`n = 4–7`, explorativ) wirkt `info_term@0` durchgängig positiv; der stärkste Netto-Gewinn liegt auf analytischen Polygonen (`AK RMDT90 −4,0`, `H_mean −0,0081`, `p = 0,031`; `RBF H_mean −0,0123`, `p = 0,016`), während `organic` (`n = 4`) keinen Netto-Vorteil zeigt.
- **Konsequenz:** In der getesteten Form lohnt sich V3 nicht (höhere Rechenzeit, keine angenommene Zelle). Als Hypothese bleibt eine reine Informations-Guidance *ohne* ergodischen Zielterm mit informationsbasierter Kandidatenauswahl. Diese Kombination ist nicht getestet. Der Informationsterm wurde nur zusammen mit dem Zielterm gemessen.

![W6 V3: Hellinger-Verläufe, gepaarte RMDT90-Zerlegung und Planungszeit-Effizienz auf VAL](w6/v3_report/fig_w6_v3_guidance.png)

Sterne in Teil C: Holm-korrigiert nur bei `guided_vs_plain`, sonst unkorrigiert.

## Reproduktion

```text
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py v1 --run e2_1_curves_val  --time_run e2_2t_time_val --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py v1 --run e2_5_curves_conf --time_run e2_2t_time_val --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py plan_v2 --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py v2 --run e6_2_cfg_val   --time_run e6_2_time_val --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py v2 --run e6_2_cfg_conf  --time_run e6_2_time_val --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py v1 --run e6_2_pool_conf --time_run e6_2_time_val --suffix _c1 --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6_v2_mechanism.py all --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py v3 --run e6_3_guided_val --base_run e1_1_main_val --refined_run e1_4_factorial_val --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_v3_e18_report.py v3 --base e1_1_main_val --ext e6_3_guided_val --refined_run e1_4_factorial_val --reference_out Kontext/2026-12-19_autonome_forschung/w6/v3_val --out <neu>
```

Tabellen: `w6/v1_val`, `w6/v1_conf`, `w6/v2_plan` (geprüft), `w6/v2_val` und `w6/v2_conf` und `w6/v2_mechanism/` ([in #136 geprüft](reviews/w6_v2_result_review_r1.md), Tabelle der GMM-Modi und Übersicht am 26.12. neu berechnet), `w6/v1_conf_c1` ([in #141 geprüft](reviews/w6_v1_conf_c1_review_r1.md)) sowie `w6/v3_val`, `w6/v3_val_e14` und `w6/v3_report/` (V3-Stufe über `runs/logs/w6_chain.ps1 -Stage v3`, Exit `0`, [in #140 geprüft](reviews/v3_e18_result_review_r1.md)).
