"""Descriptive RQ1 ranking over all blind VAL methods: E1.1, E1.4 (solvers), E1.8 (gpmi), E1.9 (smc, tsp_ucb).

The runs share shapes, starts, seeds, sensor and H_ref (checked from the manifests before anything is
merged). No hypothesis tests: the rule is in decisions.md, 27.12.2026 04:50 and 18:26 (E1.9 added).

Outputs in --out:
  best_per_horizon.csv     median Hellinger error per method at each path length, ranked
  learned_vs_other.csv     best method with a learned start vs best method without one, paired gap
  recovery_distance.csv    recovery share and RMDT per method (path length, limit 60)
  recovery_rounds.csv      recovery share and RMRT per method (observed round ends, limit 12)
  fig_rq1_combined.png     H(D) and recovery curves of the main methods

Example:
  .venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_rq1_combined.py --out <new dir>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from unittest import mock

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import analyze_e1_factorial as fac  # noqa: E402
from research_2026_12 import analyze_e1_gpmi as gpmi  # noqa: E402
from research_2026_12 import analyze_e1_info as info  # noqa: E402
from research_2026_12 import analyze_e1_smc_tsp as smc_tsp  # noqa: E402
from research_2026_12 import analyze_e1_stats as base  # noqa: E402
from research_2026_12 import recovery, stats  # noqa: E402

BASE = 'e1_1_main_val'
EXTENSIONS = (('e1_4_factorial_val', fac.check_compatible), ('e1_8_gpmi_val', gpmi.check_protocol),
              ('e1_9_smc_tsp_val', smc_tsp.check_protocol))
EXCLUDE = ('gpmi4',)                     # exploratory near-duplicate of gpmi1
LEARNED = ('old500', 'dit630', 'unet630', 'selfsup')
FIG_METHODS = {'gpmi1': ('#6A1B9A', '-'), 'igreedy': ('#1565C0', '-'), 'dit630@0': ('#00C853', '--'),
               'dit630+S60': ('#00C853', '-'), 'lin+S60': ('#EF6C00', '-'), 'lin+A100': ('#EF6C00', '--'),
               'smc': ('#C62828', '-'), 'tsp_ucb': ('#1A1A2E', '-'),
               'lawn': ('#555555', '-')}


def is_learned(method: str) -> bool:
    return method.split('@')[0].split('+')[0] in LEARNED


def load_tables(root: pathlib.Path):
    """Merged missions and horizons of the three runs; refuses incompatible protocols and clashes."""
    def read(run):
        a = root / run / 'analysis'
        return (json.loads((root / run / 'manifest.json').read_text(encoding='utf-8')),
                json.loads((a / 'analysis_config.json').read_text(encoding='utf-8')),
                base.read_csv(a / 'missions.csv'), base.read_csv(a / 'horizons.csv'))
    man, cfg, missions, horizons = read(BASE)
    for run, check in EXTENSIONS:
        m2, c2, ms2, hs2 = read(run)
        check(man, m2, cfg, c2)
        clash = {m['method'] for m in missions} & {m['method'] for m in ms2}
        if clash:
            raise ValueError(f'method appears in two runs: {sorted(clash)}')
        missions, horizons = missions + ms2, horizons + hs2
    missions = [m for m in missions if m['method'] not in EXCLUDE]
    horizons = [h for h in horizons if h['method'] not in EXCLUDE]
    methods = sorted({m['method'] for m in missions})
    fac.validate_panel(missions, horizons, methods, sorted({m['shape'] for m in missions}))
    return missions, horizons


def learned_vs_other(ranking, horizons, duplicates, n_boot):
    """Per horizon: best-ranked method of each group and the paired gap (learned - other)."""
    rows = []
    for kernel in base.KERNELS:
        for D in base.BEST_HORIZONS:
            cell = [r for r in ranking if r['kernel'] == kernel and r['cell'] == f'D={D}']
            if not cell:
                continue
            best = {g: min((r for r in cell if is_learned(r['method']) == g), key=lambda r: r['rank'])
                    for g in (True, False)}
            vals = [{(h['shape'], h['seed']): h['hellinger'] for h in horizons
                     if h['kernel'] == kernel and h['method'] == best[g]['method'] and h['D'] == D}
                    for g in (True, False)]
            common = [k for k in vals[0] if np.isfinite(vals[0][k]) and np.isfinite(vals[1].get(k, np.nan))]
            _, d, _ = base.two_step_unit_means({k: vals[0][k] - vals[1][k] for k in common}, duplicates)
            ci = stats.cluster_bootstrap_ci(d, n_boot=n_boot)
            rows.append(dict(kernel=kernel, D=D, learned=best[True]['method'], learned_H=best[True]['median_H'],
                             other=best[False]['method'], other_H=best[False]['median_H'], n_units=len(d),
                             n_pairs=len(common), gap=ci['estimate'], gap_lo=ci['lo'], gap_hi=ci['hi'],
                             n_learned_better=int(np.sum(d < 0))))
    return rows


def round_missions(root: pathlib.Path, run: str) -> list[dict]:
    """Per-mission round records of an extension run. check_panel only knows the E1.1 method set and
    this panel was validated in load_tables. It is patched here instead of adding an argument, because
    the reviewed E1.1f tables are bound to the checksum of analyze_e1_info.py."""
    with mock.patch.object(info, 'check_panel', lambda *_: None):
        return [m for m in info.load_missions(root / run) if m['method'] not in EXCLUDE]


def fig_combined(missions, horizons, duplicates, n_boot, out: pathlib.Path):
    plt = base._plt()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor='white', sharex=True)
    grid = np.arange(0, 61.0)
    for j, kernel in enumerate(base.KERNELS):
        for meth, (color, ls) in FIG_METHODS.items():
            _, mat = base.horizon_unit_matrix(horizons, kernel, meth, grid, duplicates)
            est, lo, hi = base.boot_median_rows(mat, n_boot)
            axes[0, j].plot(grid, est, color=color, ls=ls, lw=1.8, label=meth)
            axes[0, j].fill_between(grid, lo, hi, color=color, alpha=0.08, lw=0)
            ms = [m for m in missions if (m['kernel'], m['method']) == (kernel, meth)]
            axes[1, j].step(grid, recovery.recovered_fraction_curve(
                np.array([m['time90'] for m in ms]), np.array([m['rec90'] for m in ms]), grid),
                where='post', color=color, ls=ls, lw=1.8, label=meth)
        axes[0, j].set_title(f'{kernel.upper()}: median error over 24 densities, 95% CI')
        axes[1, j].set_title(f'{kernel.upper()}: sustained recovery r >= 0.90')
        axes[1, j].set_xlabel('cumulative path length D')
    axes[0, 0].set_ylabel('Hellinger(truth, belief)')
    axes[1, 0].set_ylabel('share of 75 runs recovered')
    axes[0, 1].legend(fontsize=8, ncol=2, frameon=False)
    for ax in axes.flat:
        base._style_ax(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor='white')
    plt.close(fig)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', required=True, help='new output directory')
    p.add_argument('--n_boot', type=int, default=10_000)
    p.add_argument('--no_rounds', action='store_true', help='skip the round-based recovery (reads all npz files)')
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    import torch
    torch.set_num_threads(1)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    dup, root = base.DEFAULT_DUPLICATES, base.RUNS_ROOT
    missions, horizons = load_tables(root)
    print(f'[combined] {len(missions)} missions, {len({m["method"] for m in missions})} methods', flush=True)
    ranking = base.best_per_horizon(missions, horizons, dup, a.n_boot)
    base.write_csv(out / 'best_per_horizon.csv', ranking)
    base.write_csv(out / 'learned_vs_other.csv', learned_vs_other(ranking, horizons, dup, a.n_boot))
    base.write_csv(out / 'recovery_distance.csv', base.recovery_table(missions, 60.0, dup, a.n_boot))
    fig_combined(missions, horizons, dup, a.n_boot, out / 'fig_rq1_combined.png')
    print('[combined] distance tables and figure written', flush=True)
    if not a.no_rounds:
        ms = [m for run, _ in EXTENSIONS for m in round_missions(root, run)]
        rows = info.recovery_rows(ms, dup, a.n_boot)
        half = {}
        for r in info.round_rows(ms, dup, 1):
            if r['share_recovered90'] >= 38 / 75 - 1e-9:
                half.setdefault((r['kernel'], r['method']), r['k'])
        for r in rows:
            r['half_recovered90_round'] = half.get((r['kernel'], r['method']), '')
        base.write_csv(out / 'recovery_rounds.csv', rows)
    (out / 'config.json').write_text(json.dumps(dict(
        git=base._git_commit(), script_sha=base._sha(pathlib.Path(__file__)), n_boot=a.n_boot, exclude=EXCLUDE,
        duplicates=dup, status='descriptive, pending review',
        inputs={f'{r}/{f}': base._sha(root / r / 'analysis' / f) for r in (BASE, *(e for e, _ in EXTENSIONS))
                for f in ('missions.csv', 'horizons.csv')}), indent=1), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
