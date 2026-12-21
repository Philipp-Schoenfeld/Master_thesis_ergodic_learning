"""E1.1c planning-frequency control: raw (X@0) vs refined (X+A25) at equal round counts.

Exploratory control for 08_rq1_e1_1.md section 4.1 (pre-registered in decisions.md, 21.12.2026 09:00).
Raw network paths undershoot the per-round budget in late rounds and therefore replan more often per
unit distance. The distance-horizon analysis equalizes distance, not the number of replans. Two controls:

- K1 equal round count: H(truth, belief) at the end of round k (k = 1..12). A mission with fewer than k
  rounds contributes its last value (counted in ``n_carried``). The distance driven up to round k is
  reported alongside (``dist_diff``).
- K2 equal replans at equal distance: H(D) at D in {10, 20, 30, 45, 60} (a) only for pairs with the same
  number of completed rounds by D (``matched``) and (b) for all pairs through the weighted regression
  dH(D) = a + b * dn(D), where dn is the difference in completed rounds; ``a`` estimates the raw-minus-
  refined difference at equal replanning count. Weights give every base shape equal total weight; CIs
  and a two-sided bootstrap p resample base shapes.

Pairing per (shape, seed); differences are averaged per base shape (``greek_upper_0`` = ``A``) before
the Wilcoxon test (plan P8). Holm is applied over the 6 (net x kernel) cells for the two lead endpoints
K1@12 and K2 a(45) only; everything is exploratory.

Inputs: <run>/analysis/{rounds_info,horizons}.csv. Outputs: <run>/analysis/stats_rounds/.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import stats  # noqa: E402
from research_2026_12.analyze_e1_stats import (  # noqa: E402
    RUNS_ROOT, _git_commit, _plt, _sha, _style_ax, method_style, paired_unit_diffs, read_csv,
    two_step_unit_means, unit_of, write_csv)

VERSION = 'analyze_e1_rounds_v1'
NETS = ('old500', 'dit630', 'unet630')
KERNELS = ('rbf', 'ak')
ROUNDS = tuple(range(1, 13))
HORIZONS = (10, 20, 30, 45, 60)
LEAD_ROUND = 12
LEAD_D = 45
EPS_D = 1e-6


def round_table(rounds_rows: list[dict]) -> dict:
    """(kernel, method, shape, seed) -> (round index array, cum_dist array, hellinger_end array)."""
    tmp: dict = {}
    for r in rounds_rows:
        key = (r['kernel'], r['method'], r['shape'], int(r['seed']))
        tmp.setdefault(key, []).append((int(r['round']), float(r['cum_dist']), float(r['hellinger_end'])))
    out = {}
    for key, lst in tmp.items():
        lst.sort()
        idx = [x[0] for x in lst]
        if idx != list(range(len(idx))):
            raise ValueError(f'non-contiguous rounds for {key}: {idx[:5]}...')
        out[key] = (np.array(idx), np.array([x[1] for x in lst]), np.array([x[2] for x in lst]))
    return out


def h_after_round(tab, k: int):
    """H and cumulative distance at the end of round k (1-based); carry the last value if short."""
    _, cd, h = tab
    if len(h) >= k:
        return float(h[k - 1]), float(cd[k - 1]), False
    return float(h[-1]), float(cd[-1]), True


def completed_rounds(tab, d: float) -> int:
    return int(np.sum(tab[1] <= d + EPS_D))


def horizon_values(horizon_rows: list[dict], horizons=HORIZONS) -> dict:
    """(kernel, method, shape, seed, D) -> hellinger."""
    want = {float(d) for d in horizons}
    out = {}
    for r in horizon_rows:
        d = float(r['D'])
        if d in want:
            out[(r['kernel'], r['method'], r['shape'], int(r['seed']), d)] = float(r['hellinger'])
    return out


def _contrast(va: dict, vb: dict, duplicates: dict, n_boot: int) -> dict:
    units, d = paired_unit_diffs(va, vb, duplicates)
    ci = stats.cluster_bootstrap_ci(d, n_boot=n_boot)
    w = stats.wilcoxon_units(d)
    fb = stats.fraction_better(d, lower_is_better=True, n_boot=n_boot)
    return dict(n_units=len(units), n_pairs=len(va), median_diff=ci['estimate'], ci_lo=ci['lo'],
                ci_hi=ci['hi'], mean_diff=float(np.mean(d)), frac_raw_better=fb['estimate'],
                p=w['p'], small_n=w['small_n'])


def weighted_ols(dn: np.ndarray, dh: np.ndarray, w: np.ndarray):
    """Weighted least squares dh = a + b dn. Without spread in dn the intercept is only identified
    when every dn is 0 (then a = weighted mean); otherwise a = nan."""
    sw = w.sum()
    mx, my = (w * dn).sum() / sw, (w * dh).sum() / sw
    sxx = (w * (dn - mx) ** 2).sum()
    if sxx <= 1e-12:
        return (float(my) if abs(mx) < 1e-12 else float('nan')), float('nan')
    b = (w * (dn - mx) * (dh - my)).sum() / sxx
    return float(my - b * mx), float(b)


def regression_control(pairs: list[tuple], duplicates: dict, n_boot: int, seed: int = 0) -> dict:
    """pairs: (shape, seed, dn, dh). Equal total weight per base shape; base-shape bootstrap."""
    by_unit: dict = {}
    for shape, sd, dn, dh in pairs:
        by_unit.setdefault(unit_of(shape, duplicates), []).append((dn, dh))
    units = sorted(by_unit)

    def fit(sel):
        dn, dh, w = [], [], []
        for u in sel:
            rows = by_unit[u]
            for x, y in rows:
                dn.append(x)
                dh.append(y)
                w.append(1.0 / len(rows))
        return weighted_ols(np.array(dn, float), np.array(dh, float), np.array(w, float))

    a, b = fit(units)
    rng = np.random.default_rng(seed)
    reps = np.array([fit([units[i] for i in rng.integers(0, len(units), len(units))])[0]
                     for _ in range(n_boot)])
    n_valid = int(np.isfinite(reps).sum())
    reps = reps[np.isfinite(reps)]
    if n_valid < 0.9 * n_boot:          # intercept not identified in too many resamples
        lo = hi = p = float('nan')
    else:
        lo, hi = np.quantile(reps, [0.025, 0.975])
        n = reps.size                    # add-one rule: p never reported as exactly 0
        p = float(min(1.0, 2 * min((np.sum(reps <= 0) + 1) / (n + 1), (np.sum(reps >= 0) + 1) / (n + 1))))
    dns = np.array([p_[2] for p_ in pairs], float)
    return dict(a=a, a_lo=float(lo), a_hi=float(hi), p_boot=p, b=b, n_boot_valid=n_valid,
                n_units=len(units),
                n_pairs=len(pairs), dn_mean=float(dns.mean()), frac_dn_pos=float(np.mean(dns > 0)),
                frac_dn_zero=float(np.mean(dns == 0)))


def analyze(rounds_rows, horizon_rows, duplicates, n_boot, nets=NETS, kernels=KERNELS):
    tabs = round_table(rounds_rows)
    hv = horizon_values(horizon_rows)
    k1_rows, k2m_rows, k2r_rows = [], [], []
    for kernel in kernels:
        for net in nets:
            raw, ref = f'{net}@0', f'{net}+A25'
            keys_raw = {(s, sd) for (k, m, s, sd) in tabs if k == kernel and m == raw}
            keys_ref = {(s, sd) for (k, m, s, sd) in tabs if k == kernel and m == ref}
            if not keys_raw or not keys_ref:
                continue
            if keys_raw != keys_ref:
                raise ValueError(f'unpaired missions for {kernel}/{net}')
            keys = sorted(keys_raw)
            # K1
            for k in ROUNDS:
                va, vb, dd, carried = {}, {}, {}, 0
                for s, sd in keys:
                    ha, da, ca = h_after_round(tabs[(kernel, raw, s, sd)], k)
                    hb, db, cb = h_after_round(tabs[(kernel, ref, s, sd)], k)
                    va[(s, sd)], vb[(s, sd)], dd[(s, sd)] = ha, hb, da - db
                    carried += int(ca) + int(cb)
                row = dict(kernel=kernel, net=net, round=k, **_contrast(va, vb, duplicates, n_boot))
                _, dist_u, _ = two_step_unit_means(dd, duplicates)
                row.update(dist_diff_median=float(np.median(dist_u)), n_carried=carried,
                           h_raw_median=float(np.median(two_step_unit_means(va, duplicates)[1])),
                           h_ref_median=float(np.median(two_step_unit_means(vb, duplicates)[1])))
                k1_rows.append(row)
            # K2
            for d in HORIZONS:
                va, vb, pairs = {}, {}, []
                for s, sd in keys:
                    ha = hv.get((kernel, raw, s, sd, float(d)))
                    hb = hv.get((kernel, ref, s, sd, float(d)))
                    if ha is None or hb is None:
                        raise ValueError(f'missing horizon D={d} for {kernel}/{net}/{s}/{sd}')
                    na = completed_rounds(tabs[(kernel, raw, s, sd)], d)
                    nb = completed_rounds(tabs[(kernel, ref, s, sd)], d)
                    pairs.append((s, sd, na - nb, ha - hb))
                    if na == nb:
                        va[(s, sd)], vb[(s, sd)] = ha, hb
                base = dict(kernel=kernel, net=net, D=d)
                if len(va) >= 2:
                    k2m_rows.append(dict(base, **_contrast(va, vb, duplicates, n_boot)))
                else:
                    k2m_rows.append(dict(base, n_units=0, n_pairs=len(va)))
                k2r_rows.append(dict(base, **regression_control(pairs, duplicates, n_boot)))
    _holm(k1_rows, lambda r: r['round'] == LEAD_ROUND, 'p')
    _holm(k2r_rows, lambda r: r['D'] == LEAD_D, 'p_boot')
    return k1_rows, k2m_rows, k2r_rows


def _holm(rows, is_lead, pcol):
    lead = [r for r in rows if is_lead(r)]
    for r in rows:
        r['lead'] = is_lead(r)
        r['p_holm'] = float('nan')
    if lead:
        h = stats.holm([r[pcol] for r in lead])
        for r, ph in zip(lead, h['p_adj']):
            r['p_holm'] = float(ph)


def fig_rounds(rounds_rows, duplicates, n_boot, out: pathlib.Path, nets=NETS, kernels=KERNELS):
    from research_2026_12.analyze_e1_stats import boot_median_rows
    plt = _plt()
    tabs = round_table(rounds_rows)
    fig, axes = plt.subplots(len(kernels), len(nets), figsize=(4.4 * len(nets), 3.8 * len(kernels)),
                             facecolor='white', sharex=True, squeeze=False)
    for i, kernel in enumerate(kernels):
        for j, net in enumerate(nets):
            ax = axes[i, j]
            for meth in (f'{net}@0', f'{net}+A25'):
                keys = sorted((s, sd) for (k, m, s, sd) in tabs if k == kernel and m == meth)
                if not keys:
                    continue
                per_k = []
                for k in ROUNDS:
                    vals = {key: h_after_round(tabs[(kernel, meth) + key], k)[0] for key in keys}
                    per_k.append(two_step_unit_means(vals, duplicates)[1])
                mat = np.array(per_k).T          # (units, rounds)
                est, lo, hi = boot_median_rows(mat, n_boot)
                st = method_style(meth)
                ax.plot(ROUNDS, est, marker='o', ms=3, label=meth, **st)
                ax.fill_between(ROUNDS, lo, hi, color=st['color'], alpha=0.12, lw=0)
            ax.set_title(f'{kernel.upper()}: {net}, H after round k')
            if i == len(kernels) - 1:
                ax.set_xlabel('round k (equal replanning count)')
            if j == 0:
                ax.set_ylabel('Hellinger(truth, belief), median, 95% CI')
            ax.legend(fontsize=7, frameon=False)
            _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor='white')
    plt.close(fig)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--run', help='run id under Kontext/.../runs (uses <run>/analysis)')
    g.add_argument('--analysis_dir', help='directory with rounds_info.csv and horizons.csv')
    p.add_argument('--out', help='output directory (default <analysis_dir>/stats_rounds)')
    p.add_argument('--n_boot', type=int, default=10_000)
    p.add_argument('--duplicates', default='greek_upper_0:A',
                   help="name:unit pairs merged into one unit (comma separated; '' for none)")
    p.add_argument('--no_figures', action='store_true')
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    adir = pathlib.Path(args.analysis_dir) if args.analysis_dir else RUNS_ROOT / args.run / 'analysis'
    out = pathlib.Path(args.out) if args.out else adir / 'stats_rounds'
    out.mkdir(parents=True, exist_ok=True)
    duplicates = dict(x.split(':') for x in args.duplicates.split(',') if x)
    rounds_rows = read_csv(adir / 'rounds_info.csv')
    horizon_rows = read_csv(adir / 'horizons.csv')
    k1, k2m, k2r = analyze(rounds_rows, horizon_rows, duplicates, args.n_boot)
    write_csv(out / 'k1_equal_rounds.csv', k1)
    write_csv(out / 'k2_matched_replans.csv', k2m)
    write_csv(out / 'k2_regression.csv', k2r)
    if not args.no_figures:
        fig_rounds(rounds_rows, duplicates, min(args.n_boot, 2000), out / 'h_vs_round_raw_vs_a25.png')
    cfg = dict(version=VERSION, git_commit=_git_commit(), n_boot=args.n_boot, duplicates=duplicates,
               lead=dict(K1_round=LEAD_ROUND, K2_D=LEAD_D),
               inputs={f: _sha(adir / f) for f in ('rounds_info.csv', 'horizons.csv')})
    (out / 'stats_rounds_config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    for r in k1:
        if r['lead']:
            print(f"K1@{LEAD_ROUND} {r['kernel']} {r['net']}: dH={r['median_diff']:+.4f} "
                  f"[{r['ci_lo']:+.4f}; {r['ci_hi']:+.4f}] dist_diff={r['dist_diff_median']:+.2f} "
                  f"p={r['p']:.2g} p_holm={r['p_holm']:.2g}")
    for r in k2r:
        if r['lead']:
            print(f"K2 a({LEAD_D}) {r['kernel']} {r['net']}: a={r['a']:+.4f} [{r['a_lo']:+.4f}; "
                  f"{r['a_hi']:+.4f}] b={r['b']:+.4f} dn_mean={r['dn_mean']:+.2f} "
                  f"p_boot={r['p_boot']:.2g} p_holm={r['p_holm']:.2g}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
