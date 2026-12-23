"""Sensitivity of the W8 screening choice (exploratory, stored panels only, no GPU).

Companion of ``w8_screen_summary.py``. It never changes the registered selection; it reports

* ``by_metric``: the registered rules (plan 06_w8_plan.md sections 4.2/4.4) applied to Q (E_arclen) and to
  Q_param (E_param), as plan section 3 requires while the metric question is open;
* ``R_bootstrap``: how often each backbone becomes R when the 24 densities are resampled;
* ``rescue_check``: the registered rescue rule (section 8, decisions.md 20.12.2026 item 7): more than 50 % behind R
  after 3 996 updates. The rule names no metric; E_arclen after 25 Adam steps is the closest stored relative of Q;
* ``families.csv``: Q and the paired ratio to BB0 per shape family (descriptive, 2 to 7 densities each).
* ``paired_snapshots.csv``: the paired ratios at each late snapshot, using the same duplicate merge as Q.

Run from ``thesis_architecture/``:
    python -m research_2026_12.w8_screen_sensitivity --runs_dir <runs/w8> --out_dir <w8/screen>
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics

import numpy as np

from . import w8_screen_summary as screen
from .analyze_e27 import family as shape_family

QP_COL = 'qp_e_par_it200'
RESCUE_STEP = 3996
RESCUE_LIMIT = 1.5


def pick(units: dict, ms: dict) -> dict:
    """R and the three non-baseline full-budget candidates for one metric (no fourth-family rule: BB only)."""
    q = {c: statistics.median(u.values()) for c, u in units.items()}
    pool, picked = [c for c in q if c != screen.BASELINE], []
    while pool and len(picked) < 3:
        picked.append(screen._tie_break(pool, q, ms))
        pool.remove(picked[-1])
    return dict(R=screen._tie_break(list(q), q, ms), full_budget=[screen.BASELINE] + picked,
                q=dict(sorted(q.items(), key=lambda kv: kv[1])))


def r_bootstrap(units: dict, ms: dict, n_boot: int = 10_000, seed: int = 42) -> dict:
    """Share of density resamples in which each backbone wins the registered rule for R."""
    names = sorted(units)
    keys = sorted(units[names[0]])
    if any(sorted(units[c]) != keys for c in names):
        raise ValueError('unpaired units')
    x = np.array([[units[c][k] for k in keys] for c in names])
    idx = np.random.default_rng(seed).integers(0, len(keys), size=(n_boot, len(keys)))
    med = np.median(x[:, idx], axis=2)                                   # candidates x resamples
    speed = np.array([float(ms[c]) for c in names])[:, None]
    tied = med <= med.min(axis=0) * (1 + screen.TIE)
    win = np.where(tied, speed, np.inf).argmin(axis=0)
    return {c: float((win == i).mean()) for i, c in enumerate(names)}


def rescue_check(curve_rows: list, reference: str) -> dict:
    at = {r['candidate']: float(r['q_e_arc_it25']) for r in curve_rows if int(r['snapshot']) == RESCUE_STEP}
    return {c: dict(ratio_to_R=v / at[reference], triggered=v / at[reference] > RESCUE_LIMIT)
            for c, v in sorted(at.items()) if c != reference}


def family_rows(units: dict) -> list:
    out = []
    for c in sorted(units):
        groups = {}
        for k, v in units[c].items():
            groups.setdefault(shape_family(k), []).append((v, v / units[screen.BASELINE][k]))
        for g, vals in sorted(groups.items()):
            ratios = [r for _, r in vals]
            out.append(dict(candidate=c, family=g, n=len(vals), q=statistics.median(v for v, _ in vals),
                            ratio_bb0=math.exp(statistics.median(map(math.log, ratios))),
                            ratio_min=min(ratios), ratio_max=max(ratios)))
    return out


def paired_snapshots(runs: dict, n_boot: int = 10_000) -> list:
    """Keep the Q protocol fixed while varying only the training checkpoint."""
    out = []
    for metric in (screen.Q_COL, QP_COL):
        for step in screen.eval_w8.LATE_SNAPSHOTS:
            baseline = runs[screen.BASELINE]['full']
            ref = screen.unit_values(baseline, metric, (step,))
            for name, run in sorted(runs.items()):
                if name == screen.BASELINE or name not in screen.BACKBONES or not screen.complete(run['full']):
                    continue
                if {r['shape'] for r in run['full']} != {r['shape'] for r in baseline}:
                    raise ValueError(f'Unpaired snapshot panel for {name}')
                values = screen.unit_values(run['full'], metric, (step,))
                out.append(dict(candidate=name, baseline=screen.BASELINE, metric=metric, snapshot=step,
                                **screen.paired_ratio(values, ref, n_boot)))
    return out


def analyse(runs: dict, n_boot: int = 10_000) -> tuple[dict, list]:
    runs = {c: r for c, r in runs.items() if c in screen.BACKBONES and screen.complete(r['full'])}
    if screen.BASELINE not in runs:
        raise ValueError(f'{screen.BASELINE} needs a complete panel')
    ms = {c: r['train']['infer_ms_median'] for c, r in runs.items()}
    units = {m: {c: screen.unit_values(r['full'], m) for c, r in runs.items()} for m in (screen.Q_COL, QP_COL)}
    by_metric = {m: dict(pick(u, ms), R_bootstrap=r_bootstrap(u, ms, n_boot)) for m, u in units.items()}
    missing = [c for c in screen.BACKBONES if c not in runs]
    res = dict(status='provisional' if missing else 'complete', missing=missing, tie=screen.TIE,
               by_metric=by_metric, rescue_step=RESCUE_STEP, rescue_limit=RESCUE_LIMIT,
               rescue_check=rescue_check(screen.curves(runs), by_metric[screen.Q_COL]['R']))
    return res, family_rows(units[screen.Q_COL])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Sensitivity of the W8 screening choice (stored panels only).')
    ap.add_argument('--runs_dir', type=pathlib.Path, required=True)
    ap.add_argument('--out_dir', type=pathlib.Path, required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n_boot', type=int, default=10_000)
    args = ap.parse_args(argv)
    runs = screen.load_runs(args.runs_dir, args.seed)
    res, fam = analyse(runs, args.n_boot)
    paired = paired_snapshots(runs, args.n_boot)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'sensitivity.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    screen.write_csv(args.out_dir / 'families.csv', fam)
    screen.write_csv(args.out_dir / 'paired_snapshots.csv', paired)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
