"""E1.7 tables under the amended rule of decisions.md 31.12.2026 06:30 (stress shapes, noisy H_ref).

41 of 252 reference targets miss the registered seed-spread criterion (allowed: 12). Under the
amendment only H(60) carries inference, because it does not use H_ref. RMDT90 is descriptive and is
shown with and without the affected targets, separately per kernel.

Runs after `analyze_e1_sensitivities.py e17`, reuses its pairing and contrast lists, and changes
neither its tables nor h_ref.json. Outputs in --out:
    e17a_href_exceptions.csv   targets that miss the spread criterion
    e17a_h60_primary.csv       registered H(60) tests (copied), plus Wilcoxon/Holm on differences
                               rounded to 12 decimals as a check for artificial rank differences
    e17a_rmdt90_contrasts.csv  descriptive paired RMDT90 differences, no p-values
    e17a_rmdt90_levels.csv     recovery probability and RMDT90 per method
    e17a_meta.json             gate status and provenance

Run from the repository root:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e17_amended.py \
        --run e1_7_stress --e17 Kontext/2026-12-19_autonome_forschung/e1_sens/e17_stress \
        --out Kontext/2026-12-19_autonome_forschung/e1_sens/e17_stress/amended
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import sys
from collections import Counter, defaultdict

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import analyze_e1_sensitivities as aes  # noqa: E402
from research_2026_12 import run_blind_sensitivities as rbs  # noqa: E402
from research_2026_12 import stats  # noqa: E402

RUNS = _HERE.parents[1] / 'Kontext/2026-12-19_autonome_forschung/runs'
ALLOWED_FRACTION = 0.05
CONTRASTS = ([('F1_ood', *c) for c in aes.F1_OOD] + [('F1_raw_ood', *c) for c in aes.F1_RAW_OOD]
             + [('E1e_ood', *c) for c in aes.E1E_OOD])


def spread_exceptions(href: dict, fmap: dict[str, str]) -> list[dict]:
    """Targets whose three reference seeds spread by at least 10 % of H0 - H_ref."""
    out = []
    for kernel in sorted(href):
        for shape, v in sorted(href[kernel].items()):
            if not v['accept_spread']:
                spread = v['H_spread'][str(v['spacing_used'])]
                out.append(dict(kernel=kernel, family=fmap[shape], shape=shape, H0=v['H0'], H_ref=v['H_ref'],
                                relative_spread=spread / (v['H0'] - v['H_ref'])))
    return out


def h60_primary(rows: list[dict], registered: list[dict], d_max: float) -> list[dict]:
    """Registered H(60) rows plus the same tests on differences rounded to 12 decimals."""
    reg = {(r['family_group'], r['kernel'], r['method_a'], r['method_b']): r
           for r in registered if r['metric'] == 'H_60'}
    if set(reg) != set(CONTRASTS):
        raise ValueError('registered H(60) table does not contain exactly the registered contrasts')
    by_km = _group(rows)
    out = []
    for group in dict.fromkeys(c[0] for c in CONTRASTS):
        members, raw_ps, holm_in = [], [], []
        for key in (c for c in CONTRASTS if c[0] == group):
            _, k, a, b = key
            _, diffs, n_nan = aes._paired_unit_diffs(by_km[k, a], by_km[k, b], 'H_60', d_max, {})
            r = reg[key]
            if (diffs.size != int(r['n_units']) or n_nan != int(r['n_dropped_nan'])
                    or not math.isclose(float(np.median(diffs)), float(r['median_diff']),
                                        rel_tol=0, abs_tol=1e-12)):
                raise ValueError(f'registered table does not match the missions for {key}')
            raw_p = float(stats.wilcoxon_units(np.round(diffs, 12))['p'])
            raw_ps.append(raw_p)
            holm_in.append(1.0 if n_nan else raw_p)
            members.append(dict(r))
        for r, p, adj in zip(members, raw_ps, stats.holm(holm_in)['p_adj']):
            out.append(dict(r, wilcoxon_p_round12=float(p), wilcoxon_p_round12_holm=float(adj)))
    return out


def rmdt90_contrasts(rows, excluded, fmap, d_max, n_boot=10_000) -> list[dict]:
    """Descriptive paired RMDT90 differences; deliberately without p-values."""
    out = []
    for subset, sub in _subsets(rows, excluded):
        by_km = _group(sub)
        for group, k, a, b in CONTRASTS:
            units, diffs, _ = aes._paired_unit_diffs(by_km[k, a], by_km[k, b], 'rmdt90', d_max, {})
            row = dict(subset=subset, family_group=group, kernel=k, method_a=a, method_b=b,
                       n_units=int(diffs.size), n_families=0, min_units_per_family=0,
                       median_diff=math.nan, ci_fam_lo=math.nan, ci_fam_hi=math.nan, mean_fam_diff=math.nan)
            if diffs.size:
                fams = np.array([fmap[u] for u in units])
                sizes = Counter(fams.tolist())
                ci = stats.cluster_bootstrap_ci(diffs, clusters=fams, stat=np.median, n_boot=n_boot, seed=1)
                _, means = stats.aggregate_units(diffs, fams, how='mean')
                row.update(n_families=len(sizes), min_units_per_family=min(sizes.values()),
                           median_diff=ci['estimate'], ci_fam_lo=ci['lo'], ci_fam_hi=ci['hi'],
                           mean_fam_diff=float(np.mean(means)))
            out.append(row)
    return out


def rmdt90_levels(rows, excluded, d_max) -> list[dict]:
    out = []
    for subset, sub in _subsets(rows, excluded):
        for (k, m), ms in sorted(_group(sub).items()):
            s = aes._summarize_group(ms, d_max)
            out.append(dict(subset=subset, kernel=k, method=m,
                            **{c: s[c] for c in ('n_missions', 'n_shapes', 'p_rec90', 'p_rec90_lo',
                                                 'p_rec90_hi', 'rmdt90', 'median_H_60')}))
    return out


def _group(rows) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[r['kernel'], r['method']].append(r)
    return out


def _subsets(rows, excluded):
    yield 'all', rows
    yield 'without_exceptions', [r for r in rows if (r['kernel'], r['shape']) not in excluded]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--run', default='e1_7_stress', help='mission run id below runs/ or a directory')
    p.add_argument('--e17', type=pathlib.Path, required=True, help='output directory of the registered e17 analysis')
    p.add_argument('--out', type=pathlib.Path, required=True)
    p.add_argument('--d_max', type=float, default=60.0)
    p.add_argument('--n_boot', type=int, default=10_000)
    a = p.parse_args(argv)

    run_dir = aes.resolve_run_dir(a.run, RUNS)
    fmap = rbs.stress_family_map()
    rows = aes.load_missions_csv(run_dir)
    aes._check_grid(rows, 'E17', fmap)
    aes._check_replay(run_dir, 'E17', '', a.d_max)
    # _check_replay has verified that this is the reference used by the replay, by checksum.
    href_path = pathlib.Path(json.loads((run_dir / 'analysis/analysis_config.json').read_bytes())['href'])
    href = json.loads(href_path.read_bytes())
    targets = {(k, s) for k in href for s in href[k]}
    if targets != {(k, s) for k in ('rbf', 'ak') for s in fmap}:
        raise ValueError('reference does not cover exactly the 252 stress targets')
    exceptions = spread_exceptions(href, fmap)
    excluded = {(e['kernel'], e['shape']) for e in exceptions}
    with (a.e17 / 'e17_contrasts.csv').open(encoding='utf-8', newline='') as fh:
        registered = list(csv.DictReader(fh))

    tables = {
        'e17a_href_exceptions.csv': exceptions,
        'e17a_h60_primary.csv': h60_primary(rows, registered, a.d_max),
        'e17a_rmdt90_contrasts.csv': rmdt90_contrasts(rows, excluded, fmap, a.d_max, a.n_boot),
        'e17a_rmdt90_levels.csv': rmdt90_levels(rows, excluded, a.d_max),
    }
    for name, table in tables.items():
        aes.write_csv(a.out / name, table)
    allowed = math.floor(ALLOWED_FRACTION * len(targets))
    meta = dict(rule='decisions.md 31.12.2026 06:30', run=run_dir.name, href=href_path.as_posix(),
                href_sha256=hashlib.sha256(href_path.read_bytes()).hexdigest(),
                n_targets=len(targets), n_exceptions=len(exceptions),
                n_unique_exception_shapes=len({e['shape'] for e in exceptions}),
                n_allowed=allowed,
                registered_gate_passed=len(exceptions) <= allowed,
                exceptions_per_kernel=dict(Counter(e['kernel'] for e in exceptions)),
                inference='H(60) only; RMDT90 is descriptive', n_boot=a.n_boot, d_max=a.d_max)
    (a.out / 'e17a_meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
