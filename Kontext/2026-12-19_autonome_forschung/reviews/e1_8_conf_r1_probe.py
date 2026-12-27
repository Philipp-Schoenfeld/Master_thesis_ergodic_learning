"""Non-author review probe for E1.8-CONF (analyze_e1_gpmi_conf.py), CPU only, writes to a temp dir only.

1. Identity: the current code of run_blind_gpmi.py must equal the hashes in the E1.6 manifest.
2. Stand-in: E1.6 `igreedy` is relabelled as `gpmi1` in a fake extension run. The full CLI must then give
   exactly zero differences against igreedy, and igreedy - X recomputed here independently from the CSVs.
"""
import csv
import json
import math
import pathlib
import shutil
import sys
import tempfile
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'thesis_architecture'))
from research_2026_12 import analyze_e1_gpmi_conf as gc  # noqa: E402
from research_2026_12 import run_blind_gpmi as rg  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402
from research_2026_12.fingerprint import file_sha256  # noqa: E402


def read(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def shape_means(rows, value):
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[r['kernel'], r['method'], r['shape']][r['seed']].append(value(r))
    return {k: np.mean([np.mean(v) for v in per.values()]) for k, per in acc.items()}


src = gc.base.RUNS_ROOT / 'e1_6_conf'
man = json.loads((src / 'manifest.json').read_text(encoding='utf-8'))
code = {k: file_sha256(v) for k, v in rg.code_files().items()}
print('code files changed since E1.6:', [k for k, v in man['identity']['code'].items() if code.get(k) != v])

tmp = pathlib.Path(tempfile.mkdtemp(prefix='rev_e18conf_'))
try:
    ext = tmp / 'ext'
    (ext / 'analysis').mkdir(parents=True)
    man['identity']['config']['extension'] = dict(version='gpmi_v1', methods=rg.METHODS, headings=rg.HEADINGS)
    man['fingerprint'] = 'standin'
    (ext / 'manifest.json').write_text(json.dumps(man), encoding='utf-8')
    cfg = json.loads((src / 'analysis/analysis_config.json').read_text(encoding='utf-8'))
    cfg['fingerprint'] = 'standin'
    (ext / 'analysis/analysis_config.json').write_text(json.dumps(cfg), encoding='utf-8')
    raw = {n: read(src / f'analysis/{n}.csv') for n in ('missions', 'horizons', 'rounds_info')}
    for name, rows in raw.items():
        gc.base.write_csv(ext / f'analysis/{name}.csv', [dict(r, method='gpmi1') for r in rows if r['method'] == 'igreedy'])
    for r in read(ext / 'analysis/missions.csv'):
        a, b = (rbm.mission_paths(d, r['kernel'], r['shape'], int(r['seed']), m)[0]
                for d, m in ((src, 'igreedy'), (ext, 'gpmi1')))
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a, b)
    gc.main(['--base', str(src), '--ext', str(ext), '--out', str(tmp / 'out'), '--n_boot', '2000'])

    vals = dict(RMDT90=shape_means(raw['missions'], lambda r: min(float(r['time90']), 60.0) if r['rec90'] == 'True' else 60.0),
                H_mean=shape_means([r for r in raw['horizons'] if 1 <= float(r['D']) <= 60], lambda r: float(r['hellinger'])))
    shapes = sorted({r['shape'] for r in raw['missions']})
    worst = 0.0
    for r in read(tmp / 'out/e18_conf_primary.csv'):
        v, b = vals[r['endpoint']], r['effect'].split('_vs_')[1]
        d = np.round([v[r['kernel'], 'igreedy', s] - v[r['kernel'], b, s] for s in shapes], 12)
        nz = d[d != 0]
        p = 1.0 if not nz.size else wilcoxon(nz, alternative='less' if float(r['val_median']) < 0 else 'greater').pvalue
        worst = max(worst, abs(np.median(d) - float(r['median_diff'])), abs(p - float(r['p_one_observed'])))
        assert r['n_units'] == '25' and r['n_pairs'] == '75'
    print('primary: max deviation of median and one-sided p:', worst)
    e = {(r['shape'], r['seed'], r['method']): math.log(float(r['Earc_60']))
         for r in read(src / 'analysis/stats_truth/e_truth.csv') if r['kernel'] == 'rbf'}
    want = math.exp(np.median([np.mean([e[s, i, 'igreedy'] - e[s, i, 'dit630@0'] for i in '012']) for s in shapes]))
    for r in read(tmp / 'out/e18_conf_e_truth.csv'):
        if r['effect'] in ('gpmi1_vs_igreedy', 'gpmi1_vs_dit630@0'):
            print('E_truth', r['kernel'], r['effect'], r['factor'], r['factor_lo'], r['factor_hi'])
    print('E_truth rbf igreedy/dit630@0 independent:', want)
    for r in read(tmp / 'out/e18_conf_exploratory.csv'):
        if r['short_window_missions'] != '0':
            print('short', r['kernel'], r['effect'], r['endpoint'], r['short_window_missions'], r['p_two_observed'], r['p_two'])
finally:
    shutil.rmtree(tmp)
