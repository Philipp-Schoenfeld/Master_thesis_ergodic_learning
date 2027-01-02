# Teil B · Vergleichspool und Testplan (#181)

**Codex, 02.01.2027, 10:29 MEZ.** Unabhängige Prüfung der Arbeit von Claude Code (`fc9d016fa`, Tourenvergleich) und der Ergänzungen von Antigravity (Regimeauswertung, HOLD60, 14a R2). Das [erste Review zu §1](tour_pool_review_r1.md) bleibt erhalten.

| Gegenstand | Urteil |
|---|---|
| `tour_pool.py`, `analyze_tour_pool.py`, `tour_pool_regimes.py` | Freigegeben für die vorliegenden vollständigen explorativen Daten |
| [14b §§1–2](../14b_test_plan.md), [14a R2](../14a_prior_evidence_map.md) und Hinweise in 10 und 99 | Nach Eingrenzung der Zeit- und Ursachenaussagen freigegeben |
| [14b §4](../14b_test_plan.md) | Präregistrierung mit den Ergänzungen vom 02.01., 10:20 freigegeben |
| Start von #175 | **Noch gesperrt.** Ich habe die Implementierung korrigiert. Ein anderer Agent muss die neue Fassung vor dem ersten GPU-Lauf prüfen. |

## Unabhängige Nachrechnung

Die Neuberechnung liest `prior_advantages/tour_pool/probe.csv` und die Adam-Zeilen aus `runs/{e2_1_curves_val,e6_2_cfg_val}/curves.csv` direkt. Schlüssel sind Form, Seed und Schritt. Alle 75 Starts der gespeicherten Arme stimmen bis auf 10⁻⁶ überein. Je Basisdichte die gepaarten Log-Verhältnisse mitteln, dabei A und greek_upper_0 zusammenlegen. Anschließend den Median der 24 Mittelwerte exponentieren. Die folgenden Werte für `E_arclen` ergeben sich ohne die Auswertungsfunktionen des Autors.

| Zähler / Nenner | Adam 25 | Adam 100 |
|---|---:|---:|
| dit630_c1 / tours16 | 0,88920 | 0,90607 |
| tours16 / tsp_fill | 0,81482 | 0,83666 |

`mix1 / dit630_c1` ergibt bei 100 Schritten 1,00023. Eine Gleichwertigkeit folgt daraus nicht. Die 16er-Pools haben dieselbe Größe. `tsp_path_fn` verwendet unverändert die Zieldichte, `fill=True` und Länge 6,1. Kandidat 0 hat Sperrradius 0,10. Die weiteren 15 basieren auf Zellrauschen mit Log-Standardabweichung 0,5 und Sperrradien von 0,07 bis 0,15. Die Werte sind fest, es gibt keine Auswahl anhand der Endenergie. Mehrere Vorschläge können zusammenfallen. Das lokale Patchen des TSP-Verfahrens ist auf den Aufruf begrenzt. Die Parameterwahl ist im Ausgangscode dokumentiert. Ein Ausschluss beliebiger Vorversuche lässt sich aus einem Commit allein nicht ableiten.

### Zeit und Tourqualität

Aus `clock.csv`, ohne Wiederholung 0, je 50 Werte. Die Mediane mit dem exakten Teilschritt, mit 2-opt und mit 16 Touren liegen bei 0,237994 s, 0,012329 s und 0,150963 s. **0,226 s** beträgt der Unterschied der ersten beiden Mediane. Die oft genannten 0,24 s enthalten die gesamte Tourerzeugung samt Projektion. Bei der alten Regel wird nur bis zwölf Punkte exakt gerechnet. Wenn die Bahn zu kurz ist, kann `fill_tour` ohnehin einen längeren Präfix mit 2-opt verwenden.

Zusätzliche CPU-Gegenprobe auf allen 75 VAL-Starts gegen die gespeicherte alte Tour. `tour_pool(..., exact_max=0, diverse=False)` mit den RQ2-Strömen, dem zweiten Resampling aus `generate`, identischem Kontrollpunktrauschen und Adam. Das mediane Verhältnis 2-opt / bisherige Tour lag roh bei 1, nach 25 Schritten bei 1,00000003 und nach 100 bei 1,00000001. Die 24 Dichteverhältnisse lagen nach Verfeinerung zwischen 0,99999908 und 1,00000042. Auch bei `E_param` waren die drei Mediane bis auf 10⁻⁶ gleich. Das stützt die Näherung auf VAL. Eine entsprechende direkte Prüfung auf CONF25 fehlt. Bereits das Weglassen des zweiten Resamplings verschiebt den Rohvergleich messbar (zweifach / einfach im Median 1,0056, Spannweite 0,929 bis 1,103). Deshalb in #175 nur für den Vergleichsarm `tsp_2opt` den bisherigen Ablauf vollständig nachbilden.

Die ursprüngliche Zeittabelle nutzt die Fehler der gespeicherten alten Tour, die geschätzte Ersparnis des 2-opt-Verfahrens und eine lineare Adam-Schrittzeit. Die Grenzen 0,33 und 0,60 s wurden an die verfügbaren Stützstellen angepasst. 0,45 s verfehlt die 100 Schritte des Netzes um rund 4 ms. Dieser nachträgliche Vergleich ist explorativ. Ein allgemeiner Geschwindigkeitsvorteil gegen Touren ist daraus nicht ableitbar.

### Entscheidung vom 02.01., 06:28

Die gespeicherten CPU-Zellen wurden direkt mit den ursprünglichen `e2_3_*`-Kurven gepaart. Sämtliche 100 Hindernis- und 126 Stressstarts stimmen überein. Die Kontrolle umfasst zehn alte Pools mit je drei Messpunkten. Die größte absolute Log-Abweichung der Energie beträgt 1,54·10⁻⁵. Die Hindernisreparatur entspricht dem bisherigen Weg über `rq.repair`.

- **Hindernisse entfallen.** +1 für alleinige Zulässigkeit des Netzes oder niedrigeren Fehler bei beidseitiger Zulässigkeit, −1 im umgekehrten Fall, sonst 0. Nach Mittelung über die vier Layouts pro Basisdichte sind die Mediane bei 25 und 100 Schritten jeweils 0, die Mittelwerte −0,0781 und −0,0677. Zulässig sind 84 gegenüber 92 sowie 90 gegenüber 96 von 100 Zellen. Algorithmus, Vielfalt und Resampling unterscheiden sich. Der isolierte Beitrag der Vielfalt ist offen.
- **Stressformen bleiben im Plan.** Je Familie und Instanz über Varianten gemittelt ergibt sich für dit630 / tours16 bei 25 Schritten 0,80383 (33/42 günstiger), bei 100 Schritten 0,82712 (31/42). Die Intervalle der 42 Einheiten sind [0,683, 0,879] und [0,748, 0,907]. Die Sensitivität mit nur sieben Familien und die Gegenbeispiele auf Ringen bleiben im Bericht. Die Bahnen sind zudem länger und ruckreicher. Diese Entscheidung betrifft gleiche Schrittzahlen.

Die fünf Punkte aus [14a R1](prior_evidence_map_review_r1.md) sind damit für die Auswahl geklärt. Der alte Adam-Zeitvorteil entfällt, die alten 16er-Touren bleiben als schwacher Vergleich gekennzeichnet, das frühere Mischen von 32 gegen 16 Vorschlägen bleibt ein Vorversuch. Der Durchsatz wird offen untersucht. `E_param` bleibt eine Nebenmetrik. Die eigene Auswertung von #179 ist davon unabhängig.

## Präregistrierung und Umsetzung

60 verschiedene Gitter-Hashes in `hold60/nearest.csv`. Die Mindestabstände zu Training, VAL, CONF25, Stress und untereinander betragen 0,1213, 0,1813, 0,2611, 0,3899 und 0,2015. Je 20 Formen für Standard, schwierige Touren und Ringe, davon vier je Schicht für die reine Zeitkalibrierung. Die Einteilung folgt den explorativen Befunden. Die Schichten schätzen keine natürliche Häufigkeit. Zwei Starts je Adam-Form und einer je Sun-Form begrenzen die Übertragbarkeit. Bei n = 20 sind besonders 90-%-Quantile unsicher.

- T1 prüft die beiden Tourenarme gegen das Netz in drei Schichten (Holm 6). Der Hybrid erhält zwei eigene sekundäre Vergleiche auf Ringen. T2 vergleicht bei zwei Sun-Budgets über 60 Dichten (Holm 2). Strahlen sind eine deskriptive Referenz. Die gepaarten Log-Verhältnisse gehen je Form einmal ein. Das Urteil verlangt adjustiertes p < 0,05 und ein Intervall vollständig auf derselben Seite von 1.
- Die Schrittzahlen entstehen vor der Qualitätsanalyse aus der Start- und Schrittzeit. Die neue Messung auf zwölf Formen kontrolliert die vollständige Zeit bis zur Auswahl. Die 5-%-Toleranz betrifft die Bezeichnung des Vergleichs. Sie ändert keine Schrittzahlen. Zeitüberschreitungen allein durch den Start werden abgewiesen. Fehlende gemeinsame Seeds, falsche Schichten, abweichende oder ungültige Starts dürfen keine vollständige Auswertung ergeben.
- T3 vergleicht bei N = 16 projizierte Startpools. Die GPU-Messung umfasst die Teilchenziehung und Projektion. Die CPU liefert ebenfalls projizierte Pools, mit einem oder zwei Prozessen und je einem BLAS-Thread. N = 1 ist Zusatzinformation. Bei Speicherknappheit aufgeteilte Chargen sind gesondert kenntlich zu machen. T3 belegt keine Lösungsqualität.
- Größenordnung ohne Zusatzkosten bei 2,65 ms je Adam- und 36 ms je Sun-Schritt. T1 ergibt 120 × 5 × 220 Schritte, rund 350 s. T2 benötigt bei 100 Schritten etwa 1 080 s. Die zusätzliche direkte Zeitkontrolle allein für Sun entspricht bei den Referenzbudgets etwa 810 s. Einschließlich Kalibrierung, T3 und Auswertung sind 4,5 GPU-h plausibel. Das ist eine Schätzung, keine Laufzeitgarantie. Bei Zeitmessungen keine konkurrierenden Jobs.

## Prüfungen auf CPU

14 Tests in 24,52 s und der separat mit Speicherprüfung gestartete CLI-Test in 29,30 s bestanden. Der Trockenlauf zeigt nun alle fünf Befehle. Der Smoke-Test der Zeitkontrolle mit einem Ziel, fünf Armen und je einem Schritt lieferte 30 gültige Zeiten und 15 Verhältnisse. T3 lief auf zwei Zielen mit B = 1 und 2 und einem Prozess. GPU, Mehrprozessdurchsatz und vollständige HOLD60-Qualitätsläufe stehen aus.

```powershell
$c = 'thesis_architecture/research_2026_12'
$d = 'Kontext/2026-12-19_autonome_forschung'
$env:PYTHONPATH = 'thesis_architecture'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:JAX_PLATFORMS = 'cpu'
.venv/Scripts/python.exe -m pytest "$c/tests/test_part_b.py" "$c/tests/test_tour_pool.py" -q --tb=short -p no:cacheprovider --basetemp="$d/runs/pytest_181_$([guid]::NewGuid().ToString('N'))" -k "not cli_help_and_chain_dry_run"
.venv/Scripts/python.exe -m pytest "$c/tests/test_part_b.py::test_cli_help_and_chain_dry_run" -q -p no:cacheprovider
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$d/runs/logs/part_b_chain.ps1" -DryRun
```

### CPU-Gegenprobe zur Tourqualität

Aus dem Projektstamm mit obigen Umgebungsvariablen. Die Ausgabe bleibt im Terminal.

```python
import csv, time, collections, numpy as np
from pathlib import Path
from research_2026_12 import tour_pool as tp
torch,rq=tp._runtime()
torch.set_num_threads(1)
root=Path('Kontext/2026-12-19_autonome_forschung/')
with (root/'runs/e2_1_curves_val/curves.csv').open() as f:
 rows={(r['shape'],int(r['seed']),int(r['iterations'])):r for r in csv.DictReader(f) if r['method']=='tsp_fill' and r['pool']=='16' and r['solver'] in ('adam','none') and r['stage'] in ('S1','S3') and int(r['iterations']) in (0,25,100)}
assert len(rows)==225,len(rows)
times=time.monotonic()
values=collections.defaultdict(lambda: collections.defaultdict(list))
for i,(shape,phi) in enumerate(rq.targets('VAL')):
    assert time.monotonic()-times<420
    for seed in range(3):
        streams=rq.rng_streams.RngStreams('RQ2',shape,seed)
        start=rq.blind.common_start(streams,None).astype(np.float32)
        assert np.allclose(start,[float(rows[shape,seed,0][c]) for c in ('start_x','start_y')],atol=1e-6,rtol=0)
        coeffs=rq.sa.compute_phi_k(phi)
        raw=tp.tour_pool(phi,start,16,streams.seed_of('planner')%(2**31-1),rq.LENGTH,diverse=False)
        def project(z):return rq.project(z,start,jitter=np.random.default_rng(streams.seed_of('solver')))
        cp=project(rq.sa.resample_constant_speed(raw))
        unit=shape if shape!='greek_upper_0' else 'A'
        single=rq.describe(rq.sa.render_control_points(project(raw),rq.B),coeffs,start,None,[])
        for k,x in [(0,rq.sa.render_control_points(cp,rq.B)),*rq.solve('adam',cp,phi,coeffs[0],start,[25,100],'cpu')]:
            r=rq.describe(x,coeffs,start,None,[])
            for m in ['E_arclen','E_param']:
                values[k,m][unit].append(np.log(float(r[m])/float(rows[shape,seed,k][m])))
            if not k:values['double/single','E_arclen'][unit].append(np.log(r['E_arclen']/single['E_arclen']))
    if i==0:print('first shape done',time.monotonic()-times,flush=True)
for k,v in values.items():
    u=np.array([np.mean(v[x]) for x in sorted(v)])
    print(k,len(u),np.exp(np.median(u)),np.exp(np.quantile(np.median(np.random.default_rng(42).choice(u,(10000,len(u))),axis=1),[.025,.975])),np.exp(u).min(),np.exp(u).max(),flush=True)
print('elapsed',time.monotonic()-times)
```
