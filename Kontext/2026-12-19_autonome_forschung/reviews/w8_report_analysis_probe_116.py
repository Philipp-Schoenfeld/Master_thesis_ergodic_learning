"""Independent recomputation for review #116 (numpy/csv only, none of the reviewed modules are imported).

    .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/w8_report_analysis_probe_116.py

Reads runs/w8, runs/w8_rescue, w8/screen/*.csv and 07_architecture_study.md; writes nothing.
"""
import csv
import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = {**{b: ROOT / f'runs/w8/{b}-s42' for b in ('BB0', 'BB2', 'BB3', 'BB4', 'BB6', 'BB7', 'BB8')},
        'BB7 (3e-5)': ROOT / 'runs/w8_rescue/BB7-s42-lr3e-5'}
LATE = (9990, 11655, 13320)


def read(path):
    with open(path, encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def boot(x, seed=116, n=100_000):
    """Percentile bootstrap of the median with a different generator stream than the report."""
    x = np.asarray(x, float)
    reps = np.concatenate([np.median(x[np.random.default_rng([seed, i]).integers(0, len(x), (n // 10, len(x)))], axis=1)
                           for i in range(10)])
    return np.median(x), *np.quantile(reps, [.025, .975])


def matrix(rows, col):
    """shape names x late snapshots."""
    names = sorted({r['shape'] for r in rows})
    m = np.full((len(names), 3), np.nan)
    for r in rows:
        i, j = names.index(r['shape']), LATE.index(int(r['snapshot']))
        assert np.isnan(m[i, j]), 'duplicate'
        m[i, j] = float(r[col])
    assert len(names) == 25 and np.isfinite(m).all()
    return names, m


def merged(names, v, how):
    d = dict(zip(names, v))
    a, g = d.pop('A'), d.pop('greek_upper_0')
    d['A'] = np.sqrt(a * g) if how == 'geo' else (a + g) / 2
    return np.array([d[k] for k in sorted(d)])


def late(rows, col):
    n, m = matrix(rows, col)
    return merged(n, np.exp(np.log(m).mean(1)), 'geo')


def snap(rows, col, j, how):
    n, m = matrix(rows, col)
    return merged(n, m[:, j], how)


full = {k: read(p / 'eval/VAL_full_raw/rows.csv') for k, p in RUNS.items()}
red = {k: read(p / 'eval/VAL_reduced_raw/rows.csv') for k, p in RUNS.items()}
worst = dict(point=0., ci=0.)


def check(name, got, want):
    """want = (estimate, lo, hi) from the published CSV."""
    e = [abs(a / b - 1) if b else abs(a) for a, b in zip(got, want)]
    worst['point'] = max(worst['point'], e[0])
    worst['ci'] = max(worst['ci'], *e[1:])
    if e[0] > 1e-9 or max(e[1:]) > .05:
        print('  CHECK', name, np.round(got, 4), np.round(want, 4))


print('== 1 paired snapshots (geometric merge)')
for r in read(ROOT / 'w8/screen/paired_snapshots.csv'):
    j = LATE.index(int(r['snapshot']))
    lr = np.log(snap(full[r['candidate']], r['metric'], j, 'geo') / snap(full['BB0'], r['metric'], j, 'geo'))
    assert int((lr < 0).sum()) == int(r['wins'])
    check(tuple(r.values())[:4], np.exp(boot(lr)), [float(r[k]) for k in ('ratio', 'lo', 'hi')])
print('== 2 paired last (arithmetic merge), and what the merge rule changes')
shift = 0
for r in read(ROOT / 'w8/screen/paired_last.csv'):
    k = 'BB7 (3e-5)' if r['run'].endswith('lr3e-5') else r['run'][:3]
    lr = np.log(snap(full[k], r['metric'], 2, 'ari') / snap(full['BB0'], r['metric'], 2, 'ari'))
    geo = np.log(snap(full[k], r['metric'], 2, 'geo') / snap(full['BB0'], r['metric'], 2, 'geo'))
    shift = max(shift, abs(np.exp(np.median(lr) - np.median(geo)) - 1))
    assert int((lr < 0).sum()) == int(r['wins'])
    check(tuple(r.values())[:3], np.exp(boot(lr)), [float(r[c]) for c in ('ratio', 'lo', 'hi')])
print(f'  largest change of a paired ratio by arithmetic instead of geometric merge: {shift:.2%}')
print('== 3 interval table')
n_rows = 0
for r in read(ROOT / 'w8/screen/intervals.csv'):
    k = 'BB7 (3e-5)' if r['run'].endswith('lr3e-5') else r['candidate']
    phase = next(v for v in r.values() if v in ('late', '13320'))
    col = r['metric']
    if phase == 'late':
        x = late(full[k], col)
    elif col.startswith('delta_'):
        x = snap(full[k], 'q_' + col[6:], 2, 'ari') - snap(full[k], 'raw_' + col[6:], 2, 'ari')
    else:
        x = snap(full[k], col, 2, 'ari')
    est = r.get('estimate') or r.get('median')
    got = boot(x, n=20_000)
    scale = max(1e-9, abs(got[0]), np.std(x))
    assert abs(got[0] - float(est)) < 1e-9 * scale, (r, got)
    if max(abs(got[1] - float(r['lo'])), abs(got[2] - float(r['hi']))) > .25 * scale:
        print('  CI differs', k, phase, col, np.round(got, 4), r['lo'], r['hi'])
    n_rows += 1
print('  rows', n_rows)
print('  worst relative deviation of paired point / CI bound:', worst)

print('== 4 clocks')
for k, p in RUNS.items():
    log = [json.loads(x) for x in open(p / 'train_log.jsonl', encoding='utf-8')]
    segs = [json.loads(x) for x in open(p / 'summaries.jsonl', encoding='utf-8') if x.strip()]
    step = np.array([r['step'] for r in log])
    sec, el = np.array([r['seconds'] for r in log]), np.array([r['seconds_update'] for r in log])
    assert (step == np.arange(1, 13321)).all()
    resets = np.flatnonzero(np.diff(sec) < 0) + 1        # boundaries found from the log alone
    assert [int(step[i - 1]) for i in resets] == [s['step'] for s in segs[:-1]]
    off = np.zeros(len(sec))
    for i, s in zip(resets, segs):
        off[i:] += s['wall_seconds_invocation']
    wall = (sec + off) / 3600
    # gap between last logged update and the end of the invocation = final checkpoint write
    ends = [sec[i - 1] for i in resets] + [sec[-1]]
    tail = max(s['wall_seconds_invocation'] - e for s, e in zip(segs, ends))
    curve_file = 'rescue_curves.csv' if '3e-5' in k else 'learning_curves.csv'
    for r in read(ROOT / 'w8/screen' / curve_file):
        if r['candidate'] == k[:3]:
            i = int(r['snapshot']) - 1
            assert np.isclose(float(r['wall_hours']), wall[i], rtol=1e-12)
            assert np.isclose(float(r['train_hours']), el[:i + 1].sum() / 3600, rtol=1e-9)
    print(f"  {k:11s} segments {len(segs)} wall {wall[-1]:.3f} h, updates {el.sum() / 3600:.3f} h, "
          f"last segment only {sec[-1] / 3600:.3f} h, max tail {tail:.1f} s, "
          f"infer ms per invocation {[round(s['infer_ms_median']) for s in segs]}")

print('== 5 same evaluation code and training code across runs?')
for proto in ('full', 'reduced', 'train'):
    codes = {}
    for k, p in RUNS.items():
        m = json.loads((p / (f'eval/VAL_{proto}_raw/manifest.json' if proto != 'train' else 'manifest.json'))
                       .read_text('utf-8'))['identity']['code']
        for f, h in m.items():
            codes.setdefault(f, {}).setdefault(h[:8], []).append(k)
    for f, h in codes.items():
        if len(h) > 1 or sum(map(len, h.values())) != len(RUNS):
            print(' ', proto, f, h)

print('== 6 report tables against CSV-independent values')
text = (ROOT / '07_architecture_study.md').read_text('utf-8')


def num(s):
    return float(s.replace('\u00a0', '').replace(' ', '').replace(',', '.'))


def table(title):
    body = text.split(title, 1)[1]
    lines = body[body.index('\n|') + 1:].split('\n\n', 1)[0].split('\n')[2:]
    return [[c.strip() for c in ln.strip('|').split('|')] for ln in lines if ln.startswith('|')]


def compare(title, cols):
    bad = n = 0
    for row in table(title):
        key = row[0] if row[0] in RUNS else row[0].split()[0]
        for cell, fn in zip(row[1:], cols):
            if fn is None or cell == '1':
                continue
            nums = [num(z) for z in re.findall(r'-?\d[\d ]*(?:,\d+)?', cell.replace('*', '').replace('–', ' bis '))]
            dec = len(re.search(r',(\d+)', cell).group(1)) if ',' in cell else 0
            got = fn(key)
            n += 1
            if abs(got[0] - nums[0]) > .5001 * 10 ** -dec:
                bad += 1
                print('  MISMATCH', title[:20], row[0], cell, np.round(got, 4))
            elif len(nums) == 3 and max(abs(got[i] - nums[i]) for i in (1, 2)) > max(.06 * abs(nums[0]), 10 ** -dec, .15 * (nums[2] - nums[1])):
                print('  CI off   ', title[:20], row[0], cell, np.round(got, 4))
    print(f'  {title[:34]!r}: {n} cells, {bad} mismatches')


L = lambda col: lambda k: boot(late(full[k], col), n=20_000)
R = lambda col: lambda k: np.exp(boot(np.log(late(full[k], col) / late(full['BB0'], col)), n=20_000))
S = lambda col: lambda k: boot(snap(full[k], col, 2, 'ari'), n=20_000)
D = lambda col: lambda k: boot(snap(full[k], 'q_' + col, 2, 'ari') - snap(full[k], 'raw_' + col, 2, 'ari'), n=20_000)
compare('## Wie sich die Auswahl ergibt', [L('q_e_arc_it200'), R('q_e_arc_it200'), L('qp_e_par_it200'), R('qp_e_par_it200')])
compare('### Bogenlänge', [S(c) for c in ('raw_e_arc_first', 'raw_e_arc_sel', 'q_e_arc_it25', 'q_e_arc_it200')])
compare('### Parameterzeit', [S(c) for c in ('raw_e_par_first', 'raw_e_par_sel', 'qp_e_par_it25', 'qp_e_par_it200')])
compare('### Was passiert bei später', [S(c) for c in ('raw_e_arc_median', 'bom1_e_arc_it200', 'bom4_e_arc_it200', 'bom16_e_arc_it200')])
compare('### Länge, Vielfalt', [S('diversity'), S('raw_len_sel'), S('q_len_it200'), D('jerk_constant'), D('jerk_param')])

print('== 7 text claims')
print('  curvature delta:', {k: np.round(D('curvature_p95')(k), 1).tolist() for k in RUNS})
print('  max start error:', max(float(r['start_err_max']) for v in full.values() for r in v))
n0, m0 = matrix(full['BB0'], 'q_e_arc_it200')
n8, m8 = matrix(full['BB8'], 'q_e_arc_it200')
ratio = dict(zip(n0, np.exp(np.log(m8).mean(1) - np.log(m0).mean(1))))
print('  BB8/BB0 polygons:', {k: round(float(v), 2) for k, v in ratio.items() if 'ana_poly' in k})
for k in ('BB0', 'BB2'):
    n, m = matrix(full[k], 'q_e_arc_it200')
    print(f'  {k} P1-200 at 13320: median of 25 shapes {np.median(m[:, 2]):.4f}, '
          f'24 densities {np.median(merged(n, m[:, 2], "ari")):.4f}; ratio to pilot 0.104: {np.median(m[:, 2]) / .104:.3f}')
print('  rescue BB7: paired 3e-5 / 1e-4 on Q', np.round(np.exp(boot(np.log(late(full['BB7 (3e-5)'], 'q_e_arc_it200')
                                                                 / late(full['BB7'], 'q_e_arc_it200')))), 3))
at = {k: np.median(merged(*zip(*[(r['shape'], float(r['q_e_arc_it25'])) for r in v if r['snapshot'] == '3996']), 'geo'))
      for k, v in red.items()}
print('  rescue trigger at 3996 vs BB2:', {k: round(float(v / at['BB2']), 3) for k, v in at.items()})
for k in RUNS:   # full and reduced protocols must agree at iteration 25 of the same snapshots
    a = {(r['shape'], r['snapshot']): float(r['q_e_arc_it25']) for r in red[k]}
    d = [abs(float(r['q_e_arc_it25']) / a[r['shape'], r['snapshot']] - 1) for r in full[k]]
    print(f'  {k:11s} full vs reduced Adam-25: max rel. difference {max(d):.2e}')

print('== 8 plan 4.1 reproducibility check: W8 run vs. pilot P2, same shapes, starts, particles, noise and update count')
PILOT = (ROOT.parents[2] / 'unet2-worktree/thesis_architecture/evaluation_full_matrix/stageA_model_probes/results')
if PILOT.is_dir():      # lives outside the repository, read-only
    from scipy.stats import wilcoxon
    sel, raw = read(PILOT / 'control_selarc_dev.csv'), read(PILOT / 'e3b_p2_dev.csv')
    for w8, name in (('BB2', 'unet2'), ('BB3', 'dit6')):
        for label, rows, step, pcol, col in (
                ('Adam 200, E_arclen selection', sel, 13320, 'p1_e_arc_it200', 'q_e_arc_it200'),
                ('raw best of 16', sel, 13320, 'raw_e_arc_best', 'raw_e_arc_sel'),
                ('raw best of 16', raw, 9990, 'raw_e_arc_best', 'raw_e_arc_sel'),
                ('joint pool of 16, Adam 200', raw, 13320, 'p2m16_e_arc_it200', 'bom16_e_arc_it200')):
            old = {r['shape']: float(r[pcol]) for r in rows if r['model'] == f'{name}_s42_u{step}' and r[pcol]
                   and (rows is raw or r['config'].endswith('selarc'))}
            if len(old) != 25:
                continue
            n, m = matrix(full[w8], col)
            new = m[:, LATE.index(step)]
            prev = np.array([old[k] for k in n])
            lr = np.log(merged(n, new, 'geo') / merged(n, prev, 'geo'))
            print(f'  {w8} u{step:5d} {label:29s} median pilot {np.median(prev):.3f} W8 {np.median(new):.3f} '
                  f'(x{np.median(new) / np.median(prev):.2f}); paired {np.round(np.exp(boot(lr)), 2)} '
                  f'p={wilcoxon(lr).pvalue:.3f} W8 better on {(lr < 0).sum()}/24')
    first = {r['shape']: float(r['p1_e_arc_it200']) for r in raw if r['model'] == 'unet2_s42_u13320'}
    print('  pilot value used in the plan (E_param selection):', round(float(np.median(list(first.values()))), 4))
