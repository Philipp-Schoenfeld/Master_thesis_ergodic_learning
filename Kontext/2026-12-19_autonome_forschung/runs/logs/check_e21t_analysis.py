"""One-off CPU check: analyze_e21t reproduces the frozen E2.7 TSVEC ranks and residual tables (beta=1)
and the beta=100 smoke run shares its start pools with E2.1. Run from the repo root."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, 'thesis_architecture')
from research_2026_12 import analyze_e21t as t  # noqa: E402

K = Path('Kontext/2026-12-19_autonome_forschung')
R = K / 'runs'
val = t.load(R / 'e2_1_curves_val', 'b1')
conf = t.load(R / 'e2_5_curves_conf', 'b1')
stored = {(r['shape'], r['seed'], r['method']): float(r['E_arclen']) for r in val if r['stage'] == 'S1'}
for r in csv.DictReader(open(R / 'e2_1t_smoke_cpu/curves.csv')):
    if r['stage'] == 'S1':
        k = (r['shape'], r['seed'], r['method'])
        print('smoke S1', k, 'beta', r['tsvec_beta'], 'rel. deviation', float(r['E_arclen']) / stored[k] - 1)
refs = list(csv.DictReader(open(R / 'e2_0_ref3000_val/best_known.csv')))
ranks = t.rank_arms(val, refs, t.BASE + t.NET)
old = json.load(open(K / 'e2_7/val_freeze.json'))['choices']['tsvec']['ranks']
assert all(abs(ranks[m][i] - old[m][i]) < 1e-12 for m in old for i in (0, 1))
print('ranks reproduce val_freeze.json; selection', t.select(ranks, t.BASE_BOTH), t.select(ranks, t.NET))
for panel, rows, name in (('VAL', val, 'val'), ('CONF25', conf, 'conf')):
    table = t.residual_table({'b1': rows}, {'b1': {'frozen': ('tsp_fill', 'dit630')}}, panel)
    got = {(r['iterations'], r['metric']): r for r in table}
    n = 0
    for r in csv.DictReader(open(K / f'e2_7/{name}_residual.csv')):
        if r['solver'] == 'tsvec':
            g = got[int(r['iterations']), r['metric']]
            assert all(abs(g[c] - float(r[c])) < 1e-12 for c in ('factor_median', 'factor_lo', 'factor_hi'))
            n += 1
    print(panel, n, 'stored TSVEC contrasts reproduced')
