"""W8.3a screening summary (#33): table, learning curves and the pre-registered selection rules.

Reads the screening runs written by ``w8/train_w8.py`` + ``w8/eval_w8.py`` (one seed, VAL) and produces

* ``screen_table.csv``: per run Q (= ``q_e_arc_it200``, plan 06_w8_plan.md section 3), Qp (E_param), the 25-iteration
  variants, raw quality and smoothness at the last snapshot, params, measured s/update, summed measured update time,
  warm inference ms, and the paired per-unit ratio to BB0 (median with bootstrap CI, Wilcoxon on log ratios;
  exploratory, no Holm: screening uses one seed).
* ``learning_curves.csv`` + ``learning_curves.png``: reduced protocol (raw + 25 refinement iterations) per snapshot,
  against updates and against measured training time (also store summed update time).
* ``selection.json``: reference backbone R (section 4.2: smallest Q among BB0-BB8, ties within 5 % decided by warm
  inference time) and the full-budget proposal (section 4.4). Both are marked ``provisional`` until every expected
  candidate has a complete panel; freezing happens by hand in decisions.md.

Q is recomputed with the exact definition of ``eval_w8.q_value`` (median over 24 units of the geometric mean over
the late snapshots 9990/11655/13320; A and greek_upper_0 merged) and cross-checked against it.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import statistics
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from research_2026_12 import stats  # noqa: E402
from research_2026_12.w8 import eval_w8  # noqa: E402

BACKBONES = tuple(f'BB{i}' for i in range(9))
BASELINE = 'BB0'
TIE = 0.05                      # plan section 4: ties below 5 % are decided by warm inference time
Q_COL = 'q_e_arc_it200'
Q_COLS = ('q_e_arc_it200', 'qp_e_par_it200', 'q_e_arc_it25', 'qp_e_par_it25')
RAW_COLS = ('raw_e_arc_sel', 'raw_e_par_sel', 'raw_e_arc_first', 'raw_len_sel', 'diversity', 'start_err_max',
            'raw_jerk_constant', 'q_jerk_constant', 'raw_curvature_p95', 'q_curvature_p95')
CURVE_COLS = ('q_e_arc_it25', 'qp_e_par_it25', 'raw_e_arc_sel', 'raw_e_par_sel')
VAL_UNITS = 24


def family(candidate: str) -> str:
    """Letters before the first digit: TR3b belongs to TR, not to a family of its own."""
    return re.match(r'[A-Za-z]+', candidate).group()


def read_rows(path: pathlib.Path) -> list:
    with open(path, encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def unit_values(rows, column=Q_COL, snapshots=eval_w8.LATE_SNAPSHOTS) -> dict:
    """unit -> geometric mean over snapshots (then over duplicate shapes), as in eval_w8.q_value."""
    per_shape = {}
    for r in rows:
        if r.get(column, '') in ('', None) or int(r['snapshot']) not in snapshots:
            continue
        per = per_shape.setdefault(r['shape'], {})
        step = int(r['snapshot'])
        if step in per:
            raise ValueError(f"duplicate observation {r['shape']} at {step}")
        per[step] = float(r[column])
    units = {}
    for shape, per in per_shape.items():
        if not all(s in per for s in snapshots):
            raise ValueError(f'incomplete snapshots for {shape}: {sorted(per)}')
        units.setdefault(eval_w8.unit_of(shape), []).append(eval_w8._gmean(per[s] for s in snapshots))
    return {u: eval_w8._gmean(v) for u, v in units.items()}


def training_clock(segments, elapsed):
    """Join local elapsed times across completed training invocations, excluding idle gaps.

    An unlogged restart or overlapping steps makes this clock ambiguous. Keep the
    separate update clock available, but never silently substitute it for wall time.
    """
    offset, previous, clock = 0.0, 0, {}
    for segment in segments:
        if 'wall_seconds_invocation' not in segment or 'step' not in segment:
            return {}
        end = int(segment['step'])
        duration = float(segment['wall_seconds_invocation'])
        if end <= previous or not 0 < duration < math.inf:
            return {}
        local = 0.0
        for step in range(previous + 1, end + 1):
            value = elapsed.get(step, 0.0)
            if not local < value <= duration:
                return {}
            clock[step] = offset + value
            local = value
        offset += duration
        previous = end
    return clock if len(clock) == len(elapsed) else {}


def train_info(run_dir: pathlib.Path) -> dict:
    """Last summary line plus the summed measured update time (last record per step wins after a resume)."""
    info, lines = {}, []
    summ = run_dir / 'summaries.jsonl'
    if summ.exists():
        lines = [json.loads(x) for x in summ.read_text(encoding='utf-8').splitlines() if x.strip()]
        done = [x for x in lines if x.get('reason') == 'done'] or lines
        if done:
            info = dict(done[-1])
    sec, elapsed, overlap = {}, {}, False
    log = run_dir / 'train_log.jsonl'
    if log.exists():
        with open(log, encoding='utf-8') as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    step = int(rec['step'])
                    overlap |= step in sec
                    sec[step] = float(rec['seconds_update'])
                    if 'seconds' in rec:
                        elapsed[step] = float(rec['seconds'])
    info['wall_seconds'] = {} if overlap else training_clock(lines, elapsed)
    steps = sorted(sec)
    cum = np.cumsum([sec[s] for s in steps]) if steps else np.zeros(0)
    info['cum_seconds'] = dict(zip(steps, cum.tolist()))
    info['train_seconds_measured'] = float(cum[-1]) if steps else float('nan')
    return info


def load_runs(runs_dir: pathlib.Path, seed: int) -> dict:
    runs = {}
    for d in sorted(runs_dir.glob(f'*-s{seed}')):
        full = d / 'eval' / 'VAL_full_raw' / 'rows.csv'
        if not full.exists():
            continue
        rows = read_rows(full)
        cands = {r['candidate'] for r in rows}
        if len(cands) != 1:
            raise ValueError(f'{d}: expected one candidate, got {sorted(cands)}')
        red = d / 'eval' / 'VAL_reduced_raw' / 'rows.csv'
        runs[cands.pop()] = dict(dir=d, full=rows, reduced=read_rows(red) if red.exists() else [],
                                 train=train_info(d))
    return runs


def complete(rows) -> bool:
    """Same completeness checks as ``eval_w8 summarize``."""
    try:
        res = _summ(rows)
    except ValueError:
        return False
    if len(res) != 1:
        return False
    cols = next(iter(res.values()))
    return (len(cols) == 4 and all(not c['incomplete'] and c['n_units'] == VAL_UNITS and c['n_shapes'] == 25
                                   for c in cols.values())
            and all((r.get('early_iters'), r.get('final_iters')) == ('25', '200') for r in rows))


def _summ(rows):
    out = {}
    for col in Q_COLS:
        for key, val in eval_w8.q_value(rows, col).items():
            out.setdefault(key, {})[col] = val
    return out


def paired_ratio(a: dict, b: dict, n_boot: int) -> dict:
    if set(a) != set(b):
        raise ValueError('unpaired units')
    keys = sorted(a)
    logr = np.log([a[k] / b[k] for k in keys])
    ci = stats.cluster_bootstrap_ci(logr, n_boot=n_boot)
    w = stats.wilcoxon_units(logr)
    return dict(ratio=math.exp(ci['estimate']), lo=math.exp(ci['lo']), hi=math.exp(ci['hi']),
                p=w['p'], wins=int((logr < 0).sum()), n=len(keys))


def table(runs: dict, n_boot: int = 10_000) -> list:
    base_units = None
    if BASELINE in runs and complete(runs[BASELINE]['full']):
        base_units = {c: unit_values(runs[BASELINE]['full'], c) for c in Q_COLS}
    out = []
    for cand, run in runs.items():
        rows, tr = run['full'], run['train']
        row = dict(candidate=cand, family=family(cand), run=run['dir'].name, complete=complete(rows),
                   params=tr.get('params', ''), s_update_median=tr.get('s_update_median', ''),
                   train_hours_measured=tr['train_seconds_measured'] / 3600, infer_ms=tr.get('infer_ms_median', ''),
                   peak_mem_mb=tr.get('peak_mem_mb', ''), last_step=tr.get('last_step', ''))
        if row['complete']:
            units = {c: unit_values(rows, c) for c in Q_COLS}
            for c in Q_COLS:
                row[c] = statistics.median(units[c].values())
            ref = eval_w8.q_value(rows, Q_COL)
            q_ref = next(iter(ref.values()))['q']
            if not math.isclose(q_ref, row[Q_COL], rel_tol=1e-12):
                raise AssertionError(f'{cand}: Q mismatch {q_ref} vs {row[Q_COL]}')
            last = [r for r in rows if int(r['snapshot']) == max(eval_w8.LATE_SNAPSHOTS)]
            for c in RAW_COLS:
                per_unit = {}
                for r in last:
                    if r.get(c, '') not in ('', None):
                        per_unit.setdefault(eval_w8.unit_of(r['shape']), []).append(float(r[c]))
                row[f'{c}_u13320'] = (statistics.median(statistics.fmean(v) for v in per_unit.values())
                                      if per_unit else '')
            if base_units is not None and cand != BASELINE:
                for c, tag in ((Q_COL, 'q'), ('qp_e_par_it200', 'qp')):
                    pr = paired_ratio(units[c], base_units[c], n_boot)
                    row.update({f'{tag}_ratio_bb0': pr['ratio'], f'{tag}_ratio_lo': pr['lo'],
                                f'{tag}_ratio_hi': pr['hi'], f'{tag}_p_wilcoxon': pr['p'],
                                f'{tag}_wins_vs_bb0': pr['wins']})
        out.append(row)
    return sorted(out, key=lambda r: (not r['complete'], r.get(Q_COL, math.inf)))


def _tie_break(cands, q, ms):
    """Smallest Q; all candidates within TIE of the best are decided by warm inference time."""
    best = min(q[c] for c in cands)
    tied = [c for c in cands if q[c] <= best * (1 + TIE)]
    return min(tied, key=lambda c: (float(ms[c]) if ms.get(c) not in ('', None) else math.inf, q[c]))


def select(tab: list, runs: dict, expected=BACKBONES, n_boot: int = 10_000) -> dict:
    ok = {r['candidate']: r for r in tab if r['complete']}
    q = {c: r[Q_COL] for c, r in ok.items()}
    ms = {c: r['infer_ms'] for c, r in ok.items()}
    bbs = [c for c in ok if c in BACKBONES]
    missing_bb = [c for c in expected if c not in ok]
    res = dict(rule='06_w8_plan.md section 4.2/4.4', tie=TIE, primary=Q_COL,
               backbones_complete=sorted(bbs), backbones_missing=missing_bb,
               R=_tie_break(bbs, q, ms) if bbs else None, R_status='provisional' if missing_bb else 'final')
    # Section 4.4: BB0 always; three smallest Q of all others (ties < 5 % at the boundary by inference time);
    # at most one fourth from a family missing among the three whose paired ratio CI to the third contains 1.
    # TR3a is a seed replication of R, even when summarizing a non-default seed.
    others = sorted((c for c in ok if c not in (BASELINE, 'TR3a')), key=lambda c: q[c])
    picked = []
    pool = list(others)
    while pool and len(picked) < 3:
        c = _tie_break(pool, q, ms)
        picked.append(c)
        pool.remove(c)
    fourth = None
    if len(picked) == 3:
        fams = {family(c) for c in picked}
        third_units = unit_values(runs[picked[2]]['full'])
        for c in pool:
            if family(c) in fams:
                continue
            pr = paired_ratio(unit_values(runs[c]['full']), third_units, n_boot)
            if pr['lo'] <= 1 <= pr['hi']:
                fourth = dict(candidate=c, ratio_to_third=pr)
                break
    res.update(full_budget=([BASELINE] if BASELINE in ok else []) + picked + ([fourth['candidate']] if fourth else []),
               fourth=fourth, full_budget_status='provisional')
    return res


def curves(runs: dict) -> list:
    out = []
    for cand, run in runs.items():
        cum = run['train']['cum_seconds']
        snaps = sorted({int(r['snapshot']) for r in run['reduced']})
        for s in snaps:
            sub = [r for r in run['reduced'] if int(r['snapshot']) == s]
            wall = run['train'].get('wall_seconds', {})
            row = dict(candidate=cand, snapshot=s, n_shapes=len(sub), train_hours=cum.get(s, float('nan')) / 3600,
                       wall_hours=wall[s] / 3600 if s in wall else '')
            for c in CURVE_COLS:
                per_unit = {}
                for r in sub:
                    if r.get(c, '') not in ('', None):
                        per_unit.setdefault(eval_w8.unit_of(r['shape']), []).append(float(r[c]))
                row[c] = statistics.median(eval_w8._gmean(v) for v in per_unit.values()) if per_unit else ''
            out.append(row)
    return out


def write_csv(path: pathlib.Path, rows: list) -> None:
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def plot(curve_rows: list, path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    cands = sorted({r['candidate'] for r in curve_rows})
    cmap = plt.get_cmap('tab10' if len(cands) <= 10 else 'tab20')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), facecolor='white')
    wall = all(r.get('wall_hours', '') != '' for r in curve_rows)
    clock = 'wall_hours' if wall else 'train_hours'
    label = 'training wall time [h]' if wall else 'measured update time [h]'
    panels = ((0, 'snapshot', 'q_e_arc_it25', 'updates', 'E_arclen after Adam 25 (median over units)'),
              (1, clock, 'q_e_arc_it25', label, 'E_arclen after Adam 25'),
              (2, 'snapshot', 'raw_e_arc_sel', 'updates', 'raw E_arclen, best-of-16 by E_arclen'))
    for i, x, y, xl, yl in panels:
        ax = axes[i]
        for k, c in enumerate(cands):
            pts = [(r[x], r[y]) for r in curve_rows if r['candidate'] == c and r[y] != '' and math.isfinite(r[x])]
            if pts:
                xs, ys = zip(*sorted(pts))
                ax.plot(xs, ys, marker='o', ms=3, lw=1.6 if c != BASELINE else 2.4,
                        color='#1A1A2E' if c == BASELINE else cmap(k % cmap.N), label=c)
        ax.set_yscale('log')
        if i == 1:
            times = [r[clock] for r in curve_rows if math.isfinite(r[clock])]
            if times and min(times) > 0 and max(times) > 10 * min(times):
                ax.set_xscale('log')
                ticks = [2.0**p for p in range(-8, 12) if min(times) <= 2.0**p <= max(times)]
                ax.xaxis.set_major_locator(FixedLocator(ticks))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
                ax.xaxis.set_minor_formatter(NullFormatter())
                xl += ' (log scale)'
        ax.set_xlabel(xl, color='#555')
        ax.set_ylabel(yl, color='#555')
        ax.grid(alpha=0.2)
        for s in ax.spines.values():
            s.set_color('#ccc')
        ax.tick_params(colors='#555')
    axes[0].legend(fontsize=7, ncol=2, frameon=False)
    fig.suptitle('W8 screening learning curves (VAL, seed 42, reduced protocol; exploratory)', color='#1A1A2E')
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Summarize the W8 screening runs and apply the selection rules.')
    ap.add_argument('--runs_dir', type=pathlib.Path, required=True, help='folder with <candidate>-s<seed> runs')
    ap.add_argument('--out_dir', type=pathlib.Path, required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--expected', default=','.join(BACKBONES), help='backbones that must be complete for a final R')
    ap.add_argument('--n_boot', type=int, default=10_000)
    ap.add_argument('--no_plot', action='store_true')
    args = ap.parse_args(argv)
    runs = load_runs(args.runs_dir, args.seed)
    if not runs:
        raise SystemExit(f'no evaluated runs in {args.runs_dir}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tab = table(runs, args.n_boot)
    sel = select(tab, runs, tuple(x for x in args.expected.split(',') if x), args.n_boot)
    cur = curves(runs)
    write_csv(args.out_dir / 'screen_table.csv', tab)
    write_csv(args.out_dir / 'learning_curves.csv', cur)
    (args.out_dir / 'selection.json').write_text(json.dumps(sel, indent=1), encoding='utf-8')
    if not args.no_plot:
        plot(cur, args.out_dir / 'learning_curves.png')
    for r in tab:
        print(f"{r['candidate']:>5} complete={r['complete']!s:5} Q={r.get(Q_COL, float('nan')):.4f} "
              f"Qp={r.get('qp_e_par_it200', float('nan')):.4f} ratio_bb0={r.get('q_ratio_bb0', '')}")
    print(json.dumps({k: sel[k] for k in ('R', 'R_status', 'backbones_missing', 'full_budget')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
