"""E1.1f: recovery counted in rounds and the information measures side by side (#108).

Rules fixed in decisions.md (22.12.2026, #108) before the computation. Secondary, exploratory.

Recovery at observed round ends k = 1..K (K = 12, reached by every mission, with no
loss before the common censoring horizon): sustained recovery in round k* if r_j >= threshold for all j = k*..K;
RMRT = mean of min(k*, K), unrecovered runs count with K. First hits, a stricter rule that also uses
round ends after K, and smaller round limits are reported separately. The distance and the number of
observations are always reported alongside, because equal rounds are not equal distance.

Information measures per round, kept apart: belief change KL(p_k || p_(k-1)); error to the truth
(KL(truth || p_k), Hellinger); summed marginal variance (relative to the prior); joint GP information
gain (hyperparameters of that round). Rates are ratios of sums within a mission. Time rates use only
missions outside the CPU contention windows.

Inputs: <run>/analysis/{missions,rounds_info}.csv and <run>/missions/**.npz (read only).
Outputs: <run>/analysis/stats_info/.

    python research_2026_12/analyze_e1_info.py --run e1_1_main_val
    python research_2026_12/analyze_e1_info.py --run e1_6_conf --duplicates=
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

from research_2026_12 import belief_metrics, horizons, recovery, stats  # noqa: E402
from research_2026_12.analyze_e1_stats import (  # noqa: E402
    KERNELS, PRIMARY_CONTRASTS, RUNS_ROOT, _git_commit, _plt, _sha, _style_ax,
    method_style, methods_of, paired_unit_diffs, read_csv, two_step_unit_means, write_csv)

VERSION = 'analyze_e1_info_v3'        # per-round rates, budget conformity and exact RMRT rank ties
K_MAX = 12
K_SENS = (6, 8, 10)
THRESHOLDS = (0.75, 0.90, 0.95)
RAW_CONTRASTS = tuple((n, b) for n in ('dit630@0', 'unet630@0', 'old500@0')
                      for b in ('igreedy', 'lawn', 'lin+A100'))
FAMILIES = (('R1', PRIMARY_CONTRASTS), ('R2', RAW_CONTRASTS))
PHASES = (('rounds_1-3', 1, 3), ('rounds_4-8', 4, 8), ('rounds_9-12', 9, 12), ('rounds_1-12', 1, 12))
SPANS = PHASES + tuple((f'round_{k}', k, k) for k in range(1, K_MAX + 1))     # rates: phases and single rounds
# measure -> label; each is a per-round amount that can be summed over rounds
AMOUNTS = {'info_gain': 'joint GP information gain [nats]',
           'belief_change': 'belief change KL(p_k || p_(k-1)) [nats]',
           'kl_drop': 'drop of KL(truth || belief) [nats]',
           'hellinger_drop': 'drop of Hellinger(truth, belief)',
           'var_drop': 'drop of summed marginal variance / prior'}
LEVELS = ('hellinger', 'kl_truth', 'var_rel')


# ---------------------------------------------------------------------------------------------
# Per-mission round table
# ---------------------------------------------------------------------------------------------

def mission_rounds(rec, truth64, info_rows) -> list[dict]:
    """Rows k = 0 (prior) .. n_rounds with levels, per-round amounts and cumulative effort."""
    if [int(r['round']) for r in info_rows] != list(range(len(rec['realized_len']))):
        raise ValueError('rounds_info does not match the stored rounds')
    mus, sds = np.asarray(rec['mu'], np.float64), np.asarray(rec['sd'], np.float64)
    t_belief = np.asarray(rec['t_belief'], np.float64)
    rows, n_obs = [], 0
    v0 = belief_metrics.uncertainty_proxy(sds[0])
    for k in range(mus.shape[0]):
        b = belief_metrics.belief_row(mus[k], sds[k], truth64)
        row = dict(k=k, hellinger=b['hellinger'], kl_truth=b['kl_truth_belief'],
                   var_rel=b['uncertainty_proxy'] / v0, cum_dist=0.0, n_obs=0, t_plan=0.0, t_comp=0.0, t_belief=0.0,
                   realized_len=0.0, **{a: 0.0 for a in AMOUNTS})
        if k:
            i, prev = info_rows[k - 1], rows[-1]
            if abs(i['hellinger_end'] - row['hellinger']) > 1e-9:
                raise ValueError('stored belief and rounds_info disagree')
            n_obs += int(i['n_new'])
            row.update(cum_dist=i['cum_dist'], realized_len=i['realized_len'], n_obs=n_obs,
                       t_plan=i['t_plan'], t_belief=float(t_belief[k - 1]), t_comp=i['t_plan'] + float(t_belief[k - 1]),
                       info_gain=i['info_gain'], belief_change=i['belief_change'],
                       kl_drop=prev['kl_truth'] - row['kl_truth'],
                       hellinger_drop=prev['hellinger'] - row['hellinger'],
                       var_drop=prev['var_rel'] - row['var_rel'])
        rows.append(row)
    return rows


def total_info_gain(rec, kernel: str, k: int, gp_noise: float, lengthscale: float) -> float:
    """I(y_1..y_k; f) of all observations up to round k under the kernel at the end of round k."""
    import torch
    from research_2026_12 import run_blind_missions as rbm
    state = rbm.ak_state_of_round(rec, k - 1) if kernel == 'ak' else None
    b = rbm.make_belief(kernel, gp_noise, lengthscale, 'cpu', state)
    x = np.asarray(rec['obs_xy'])[np.asarray(rec['obs_round']) < k]
    with torch.no_grad():
        return belief_metrics.joint_info_gain(lambda a, c: b._k(a, c).cpu(), x[:0], x, gp_noise)


def round_recovery(H, H0, H_ref, threshold: float, k_max: int, all_rounds: bool = False):
    """Sustained recovery at round ends 1..k_max. H has the prior at index 0.

    ``all_rounds`` also requires the threshold at every observed round end after k_max.
    Returns (event, k* or k_max, first hit within 1..k_max or nan)."""
    H = np.asarray(H, np.float64)
    if H.size < k_max + 1:
        raise ValueError(f'mission has {H.size - 1} rounds, fewer than the common horizon {k_max}')
    r = recovery.recovery_ratio(H, H0, H_ref)
    n = (H.size - 1) if all_rounds else k_max
    res = recovery.sustained_recovery(np.arange(n + 1), r[:n + 1], threshold, float(n))
    ok = res.recovered and res.time <= k_max
    first = res.first_hit if res.first_hit <= k_max else float('nan')
    return bool(ok), float(res.time if ok else k_max), first


def recovery_record(rows: list[dict], H0: float, H_ref: float, k_max: int = K_MAX) -> dict:
    """All round-based recovery endpoints of one mission."""
    H = [r['hellinger'] for r in rows]
    out = {}
    for thr in THRESHOLDS:
        t = f'{int(round(thr * 100))}'
        ev, ks, first = round_recovery(H, H0, H_ref, thr, k_max)
        ev_all, ks_all, _ = round_recovery(H, H0, H_ref, thr, k_max, all_rounds=True)
        out.update({f'rec{t}': ev, f'k{t}': ks, f'first{t}': first, f'last_round{t}': ev and ks == k_max,
                    f'hit{t}': np.isfinite(first), f'kfirst{t}': first if np.isfinite(first) else float(k_max),
                    f'rec{t}_all': ev_all, f'k{t}_all': ks_all,
                    f'dist{t}': rows[int(ks)]['cum_dist'], f'nobs{t}': rows[int(ks)]['n_obs']})
        for ksens in K_SENS:
            e, kk, _ = round_recovery(H, H0, H_ref, thr, ksens)
            out.update({f'rec{t}_K{ksens}': e, f'k{t}_K{ksens}': kk})
    return out


def sum_to(m: dict, col: str, k_max: int) -> float:
    return float(sum(m['rounds'][k][col] for k in range(1, k_max + 1)))


def budget_conforming(rec, method: str, seg_budget: float, k_max: int | None = K_MAX) -> float:
    """Share of the first k_max rounds (None: all) that used at least 95 % of the length budget, with the
    runner's rule: the approach path of the lawnmower is added to the budget of its first round."""
    lens = np.asarray(rec['realized_len'], np.float64)[:k_max]
    budgets = np.full(lens.size, float(seg_budget))
    if method == 'lawn':
        budgets[0] += float(np.linalg.norm(np.asarray(rec['start'], np.float64) - np.array([0.06, 0.06])))
    return horizons.budget_conformity(lens, budgets, tol=0.95)['fraction']


def phase_sums(rows: list[dict]) -> dict:
    out = {}
    for name, a, b in SPANS:
        sel = [r for r in rows if a <= r['k'] <= b]
        out[name] = {c: float(sum(r[c] for r in sel))
                     for c in (*AMOUNTS, 'realized_len', 't_plan', 't_comp')}
    return out


# ---------------------------------------------------------------------------------------------
# Tables over missions. `missions` rows: kernel, method, shape, seed, contended, rec (recovery_record),
# rounds (mission_rounds), ig_total, conforming_kmax
# ---------------------------------------------------------------------------------------------

def _values(ms, fn):
    out = {(m['shape'], m['seed']): float(fn(m)) for m in ms}
    if len(out) != len(ms):
        raise ValueError('duplicate mission rows')
    return out


def _boot_ci(u, stat, n_boot, seed=0, alpha=0.05) -> dict:
    """`stats.cluster_bootstrap_ci` for one value per unit, vectorized (same resamples, much faster)."""
    u = np.asarray(u, np.float64)
    idx = np.random.default_rng(seed).integers(0, u.size, size=(n_boot, u.size))
    lo, hi = np.quantile(stat(u[idx], axis=1), [alpha / 2, 1 - alpha / 2])
    return dict(estimate=float(stat(u)), lo=float(lo), hi=float(hi), n_units=int(u.size))


def _cell(ms, fn, duplicates, n_boot, stat=np.median):
    """Two-step unit values, then stat with a density-bootstrap CI. Empty selection -> nan."""
    if not ms:
        return dict(estimate=float('nan'), lo=float('nan'), hi=float('nan'), n_units=0)
    _, u, _ = two_step_unit_means(_values(ms, fn), duplicates)
    return _boot_ci(u, stat, n_boot)


def _put(row, name, c):
    row.update({name: c['estimate'], f'{name}_lo': c['lo'], f'{name}_hi': c['hi']})


def _groups(missions):
    for kernel in KERNELS:
        for meth in methods_of(missions, kernel):
            yield kernel, meth, [m for m in missions if (m['kernel'], m['method']) == (kernel, meth)]


def recovery_rows(missions, duplicates, n_boot, k_max=K_MAX):
    out = []
    for kernel, meth, ms in _groups(missions):
        for thr in THRESHOLDS:
            t = f'{int(round(thr * 100))}'
            row = dict(kernel=kernel, method=meth, threshold=thr, k_max=k_max, n_missions=len(ms))
            mean = lambda f: _cell(ms, f, duplicates, n_boot, np.mean)          # noqa: E731
            c = mean(lambda m: m['rec'][f'rec{t}'])
            row['n_units'] = c['n_units']
            _put(row, 'p_recovered', c)
            row['missions_recovered'] = int(sum(m['rec'][f'rec{t}'] for m in ms))
            row['missions_recovered_in_last_round'] = int(sum(m['rec'][f'last_round{t}'] for m in ms))
            _put(row, 'rmrt', mean(lambda m: m['rec'][f'k{t}']))
            _put(row, 'p_first_hit', mean(lambda m: m['rec'][f'hit{t}']))
            _put(row, 'rm_first_hit', mean(lambda m: m['rec'][f'kfirst{t}']))
            _put(row, 'p_recovered_all_rounds', mean(lambda m: m['rec'][f'rec{t}_all']))
            _put(row, 'rmrt_all_rounds', mean(lambda m: m['rec'][f'k{t}_all']))
            _put(row, 'dist_until', mean(lambda m: m['rec'][f'dist{t}']))
            _put(row, 'nobs_until', mean(lambda m: m['rec'][f'nobs{t}']))
            for ks in K_SENS:
                row[f'p_recovered_K{ks}'] = mean(lambda m: m['rec'][f'rec{t}_K{ks}'])['estimate']
                row[f'rmrt_K{ks}'] = mean(lambda m: m['rec'][f'k{t}_K{ks}'])['estimate']
            _put(row, 'budget_conforming_kmax', mean(lambda m: m['conforming_kmax']))
            row['dist_kmax_median'] = float(np.median([m['rounds'][k_max]['cum_dist'] for m in ms]))
            row['dist_kmax_min'] = float(min(m['rounds'][k_max]['cum_dist'] for m in ms))
            row['dist_kmax_max'] = float(max(m['rounds'][k_max]['cum_dist'] for m in ms))
            row['nobs_kmax_median'] = float(np.median([m['rounds'][k_max]['n_obs'] for m in ms]))
            out.append(row)
    return out


def contrast_rows(missions, duplicates, n_boot, tag='90', k_max=K_MAX):
    """RMRT differences A - B in rounds; Holm within R1 and R2 over the methods present."""
    out = []
    for fam, pairs in FAMILIES:
        rows = []
        for kernel in KERNELS:
            sel = {m: [x for x in missions if (x['kernel'], x['method']) == (kernel, m)]
                   for m in {q for p in pairs for q in p}}
            for a, b in pairs:
                if not sel[a] or not sel[b]:
                    continue
                va, vb = (_values(sel[m], lambda m_: m_['rec'][f'k{tag}']) for m in (a, b))
                units, d = paired_unit_diffs(va, vb, duplicates)
                # Integer rounds averaged over three seeds (six for the duplicate).
                # Averaging two name means can split a tie by one ulp in the signed ranks.
                ci, w = _boot_ci(d, np.median, n_boot), stats.wilcoxon_units(np.round(d, 12))
                mci = _boot_ci(d, np.mean, n_boot)
                da, db = (_values(sel[m], lambda m_: m_['rounds'][k_max]['cum_dist']) for m in (a, b))
                _, dd = paired_unit_diffs(da, db, duplicates)
                rows.append(dict(family=fam, kernel=kernel, method_a=a, method_b=b, endpoint=f'RMRT{tag}',
                                 n_units=len(units), n_pairs=len(va), median_diff=ci['estimate'],
                                 ci_lo=ci['lo'], ci_hi=ci['hi'], mean_diff=mci['estimate'],
                                 mean_lo=mci['lo'], mean_hi=mci['hi'], n_a_better=int(np.sum(d < 0)),
                                 n_tied=int(np.sum(d == 0)), n_b_better=int(np.sum(d > 0)), p=w['p'],
                                 dist_diff_kmax_median=float(np.median(dd))))
        if rows:
            h = stats.holm([r['p'] for r in rows])
            for r, pa, rej in zip(rows, h['p_adj'], h['reject']):
                r.update(family_size=len(rows), p_holm=float(pa), reject_holm=bool(rej))
        out += rows
    return out


def round_rows(missions, duplicates, n_boot, k_max=K_MAX):
    """Median levels, amounts and effort at every round end."""
    out = []
    for kernel, meth, ms in _groups(missions):
        free = [m for m in ms if not m['contended']]
        for k in range(k_max + 1):
            row = dict(kernel=kernel, method=meth, k=k, n_missions=len(ms), n_missions_timed=len(free))
            for c in (*LEVELS, 'cum_dist', 'n_obs') + ((*AMOUNTS, 'realized_len') if k else ()):
                _put(row, c, _cell(ms, lambda m: m['rounds'][k][c], duplicates, n_boot))
            row['share_recovered90'] = float(np.mean([m['rec']['rec90'] and m['rec']['k90'] <= k for m in ms]))
            if k:
                for c in ('t_plan', 't_belief', 't_comp'):
                    cell = _cell(free, lambda m: m['rounds'][k][c], duplicates, n_boot)
                    _put(row, c, cell)
                    row['n_units_timed'] = cell['n_units']
            out.append(row)
    return out


def rate_rows(missions, duplicates, n_boot):
    """Per phase and per single round: sum of each measure and its rate per unit length and per measured second."""
    out = []
    for kernel, meth, ms in _groups(missions):
        free = [m for m in ms if not m['contended']]
        for phase, _, _ in SPANS:
            for a in AMOUNTS:
                row = dict(kernel=kernel, method=meth, phase=phase, measure=a, n_missions=len(ms),
                           n_missions_timed=len(free))
                _put(row, 'total', _cell(ms, lambda m: m['phases'][phase][a], duplicates, n_boot))
                _put(row, 'per_length', _cell(ms, lambda m: m['phases'][phase][a]
                                              / m['phases'][phase]['realized_len'], duplicates, n_boot))
                for name, col in (('per_plan_s', 't_plan'), ('per_compute_s', 't_comp')):
                    c = _cell(free, lambda m: m['phases'][phase][a] / m['phases'][phase][col], duplicates, n_boot)
                    _put(row, name, c)
                    row['n_units_timed'] = c['n_units']
                out.append(row)
    return out


def agreement_rows(missions, duplicates, n_boot, k_max=K_MAX):
    """Per density: Spearman over methods between H after round K and the other measures at K.
    Signs are aligned so that +1 means 'a better value of the measure goes with a smaller H'.
    The subset without selfsup and rw is a post hoc check that these two outliers do not carry it."""
    from scipy.stats import spearmanr
    fns = {'ig_total': (lambda m: m['ig_total'], -1), 'var_rel': (lambda m: m['rounds'][k_max]['var_rel'], 1),
           'kl_truth': (lambda m: m['rounds'][k_max]['kl_truth'], 1),
           'belief_change_sum': (lambda m: sum_to(m, 'belief_change', k_max), -1),
           'cum_dist': (lambda m: m['rounds'][k_max]['cum_dist'], -1)}
    out = []
    for kernel, subset in [(k, s) for k in KERNELS for s in ('all', 'without_selfsup_rw')]:
        meths = [m for m in methods_of(missions, kernel)
                 if subset == 'all' or not (m.startswith('selfsup') or m == 'rw')]
        if len(meths) < 3:
            continue
        def matrix(fn):
            cols = []
            for meth in meths:
                ms = [m for m in missions if (m['kernel'], m['method']) == (kernel, meth)]
                cols.append(two_step_unit_means(_values(ms, fn), duplicates)[1])
            return np.stack(cols, axis=1)               # (units, methods)
        H = matrix(lambda m: m['rounds'][k_max]['hellinger'])
        for name, (fn, sign) in fns.items():
            X = matrix(fn)
            rho = np.array([sign * spearmanr(h, x).statistic if np.ptp(x) > 0 and np.ptp(h) > 0 else np.nan
                            for h, x in zip(H, X)])
            ok = rho[np.isfinite(rho)]
            if ok.size:
                ci = _boot_ci(ok, np.median, n_boot)
                out.append(dict(kernel=kernel, subset=subset, measure=name, n_methods=len(meths), n_units=int(ok.size),
                                rho_median=ci['estimate'], rho_lo=ci['lo'], rho_hi=ci['hi']))
    return out


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------

def fig_recovery(rr, out, k_max=K_MAX):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='white', sharey=True)
    for ax, kernel in zip(axes, KERNELS):
        for meth in dict.fromkeys(r['method'] for r in rr if r['kernel'] == kernel):
            x = [r for r in rr if (r['kernel'], r['method']) == (kernel, meth)]
            ax.step([r['k'] for r in x], [r['share_recovered90'] for r in x], where='post', label=meth,
                    **method_style(meth))
        ax.set_title(f'{kernel.upper()}: sustained recovery r >= 0.90 up to round {k_max}')
        ax.set_xlabel('completed rounds k')
        ax.set_xlim(0, k_max + 0.6)             # the step at k_max must be visible
        _style_ax(ax)
    axes[0].set_ylabel('share of runs recovered (all runs)')
    axes[0].legend(fontsize=7, ncol=2, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor='white')
    plt.close(fig)


FIG_METHODS = ('dit630@0', 'old500@0', 'dit630+A25', 'lin+A100', 'lawn', 'igreedy', 'rw')


def fig_measures(rr, out):
    """One row per measure, one column per kernel; a subset of methods keeps the lines readable."""
    plt = _plt()
    panels = (('hellinger', 'error: Hellinger(truth, belief)', False),
              ('kl_truth', 'error: KL(truth || belief) [nats]', True),
              ('var_rel', 'summed marginal variance / prior', True),
              ('info_gain', 'joint GP information gain [nats]', False),
              ('belief_change', 'belief change KL(p_k || p_(k-1)) [nats]', True))
    fig, axes = plt.subplots(len(panels), 2, figsize=(12, 3.1 * len(panels)), facecolor='white', sharex=True)
    for j, kernel in enumerate(KERNELS):
        for i, (col, label, log) in enumerate(panels):
            ax = axes[i, j]
            for meth in FIG_METHODS:
                x = [r for r in rr if (r['kernel'], r['method']) == (kernel, meth) and col in r]
                if not x:
                    continue
                s = method_style(meth)
                ks = [r['k'] for r in x]
                ax.plot(ks, [r[col] for r in x], label=meth, marker='o', ms=2.5, **s)
                ax.fill_between(ks, [r[f'{col}_lo'] for r in x], [r[f'{col}_hi'] for r in x],
                                color=s['color'], alpha=0.08, lw=0)
            if log:
                ax.set_yscale('log')
            if i == 0:
                ax.set_title(f'{kernel.upper()}: median over densities, 95% CI')
            if j == 0:
                ax.set_ylabel(label, fontsize=8)
            _style_ax(ax)
        axes[-1, j].set_xlabel('completed rounds k')
    axes[0, 1].legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------

def check_panel(ms, shapes, shape_set):
    """Do not shrink the test families if an entire method or seed is missing."""
    from research_2026_12 import analyze_e1_conf, run_blind_missions as rbm
    if shape_set == 'CONF25':
        analyze_e1_conf.check_missions(ms, shapes)
    elif shape_set == 'VAL':
        want = {(k, m, s, i) for k in KERNELS for m in rbm.M1 for s in shapes for i in range(3)}
        have = {(x['kernel'], x['method'], x['shape'], x['seed']) for x in ms}
        if len(shapes) != 25 or have != want or len(ms) != len(want):
            raise ValueError('expected 2100 distinct VAL missions')
    else:
        raise ValueError('expected VAL or CONF25')
    if any(not isinstance(x['contended'], bool) for x in ms):
        raise ValueError('missing or invalid contention flag')


def load_missions(run_dir: pathlib.Path, k_max: int = K_MAX) -> list[dict]:
    from research_2026_12 import run_blind_missions as rbm
    adir = run_dir / 'analysis'
    manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    pc = manifest['identity']['config']
    if json.loads((adir / 'analysis_config.json').read_text(encoding='utf-8'))['fingerprint'] != manifest['fingerprint']:
        raise SystemExit('the analysis tables belong to another run fingerprint')
    shapes = dict(rbm.load_shape_set(pc['shape_set'], None, pc['sensor']['truth_res']))
    truth = {s: rbm.truth_on_grid(t) for s, t in shapes.items()}
    ms_csv = read_csv(adir / 'missions.csv')
    check_panel(ms_csv, shapes, pc['shape_set'])
    info: dict = {}
    for r in read_csv(adir / 'rounds_info.csv'):
        info.setdefault((r['kernel'], r['shape'], r['seed'], r['method']), []).append(r)
    # The file name of a method is chosen by the runner, so index the missions by their JSON summary.
    files = {}
    for jp in (run_dir / 'missions').rglob('*.json'):
        if '.tmp' not in jp.name:
            s = json.loads(jp.read_text(encoding='utf-8'))
            files[s['kernel'], s['shape'], int(s['seed']), s['method']] = jp.with_suffix('.npz')
    out = []
    for m in ms_csv:
        key = (m['kernel'], m['shape'], m['seed'], m['method'])
        if any(r['contended'] is not m['contended'] for r in info[key]):
            raise ValueError(f'conflicting contention flags for {key}')
        with np.load(files[key]) as z:
            rec = {k: z[k] for k in z.files if k in ('mu', 'sd', 't_belief', 'realized_len', 'obs_xy', 'obs_round',
                                                    'start')
                   or k.startswith(f'ak_r{k_max - 1}__')}
        rows = mission_rounds(rec, truth[m['shape']], sorted(info[key], key=lambda r: r['round']))
        out.append(dict(kernel=m['kernel'], shape=m['shape'], seed=m['seed'], method=m['method'],
                        contended=bool(m['contended']), rounds=rows,
                        conforming_kmax=budget_conforming(rec, m['method'], pc['seg_budget'], k_max),
                        rec=recovery_record(rows, m['H0'], m['H_ref'], k_max), phases=phase_sums(rows),
                        ig_total=total_info_gain(rec, m['kernel'], k_max, pc['belief']['gp_noise'],
                                                 pc['belief']['lengthscale'])))
    return out


def chain_rule_error(missions, k_max: int = K_MAX) -> float:
    """Largest relative gap between the summed round gains and the total gain, fixed RBF kernel only."""
    e = np.array([abs(sum_to(m, 'info_gain', k_max) / m['ig_total'] - 1) for m in missions if m['kernel'] == 'rbf'])
    if not e.size or not np.isfinite(e).all():
        raise ValueError('the RBF chain rule cannot be checked: no RBF missions or undefined gains')
    return float(e.max())


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', required=True, help='run id under Kontext/.../runs')
    p.add_argument('--out', help='output directory (default <run>/analysis/stats_info)')
    p.add_argument('--n_boot', type=int, default=10_000)
    p.add_argument('--duplicates', default='greek_upper_0:A',
                   help="name:unit pairs merged into one unit (comma separated; '' for none)")
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--no_figures', action='store_true')
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    import torch
    torch.set_num_threads(max(1, a.threads))
    run_dir = RUNS_ROOT / a.run
    out = pathlib.Path(a.out) if a.out else run_dir / 'analysis' / 'stats_info'
    out.mkdir(parents=True, exist_ok=True)
    dup = dict(x.split(':') for x in a.duplicates.split(',') if x)
    ms = load_missions(run_dir)
    err = chain_rule_error(ms)
    if err > 1e-6:
        raise SystemExit(f'RBF chain rule violated: relative error {err:.2e}')
    keys = ('kernel', 'shape', 'seed', 'method')
    write_csv(out / 'mission_recovery.csv', [dict({k: m[k] for k in keys}, contended=m['contended'],
                                                  ig_total=m['ig_total'],
                                                  budget_conforming_kmax=m['conforming_kmax'], **m['rec']) for m in ms])
    write_csv(out / 'recovery_rounds.csv', recovery_rows(ms, dup, a.n_boot))
    con = contrast_rows(ms, dup, a.n_boot)
    write_csv(out / 'contrasts_rmrt90.csv', con)
    rr = round_rows(ms, dup, a.n_boot)
    write_csv(out / 'rounds.csv', rr)
    write_csv(out / 'rates.csv', rate_rows(ms, dup, a.n_boot))
    write_csv(out / 'agreement.csv', agreement_rows(ms, dup, a.n_boot))
    if not a.no_figures:
        fig_recovery(rr, out / 'recovery_by_round.png')
        fig_measures(rr, out / 'measures_by_round.png')
    adir = run_dir / 'analysis'
    (out / 'stats_info_config.json').write_text(json.dumps(dict(
        version=VERSION, git=_git_commit(), k_max=K_MAX, k_sens=K_SENS, thresholds=THRESHOLDS, phases=PHASES,
        n_boot=a.n_boot, n_boot_descriptive=a.n_boot, duplicates=dup, n_missions=len(ms),
        script_sha=_sha(pathlib.Path(__file__)),
        rbf_chain_rule_max_rel_error=err,
        inputs={f: _sha(adir / f) for f in ('missions.csv', 'rounds_info.csv')},
        status='pending review (non-author result review required)'), indent=1), encoding='utf-8')
    for r in con:
        print(f"[{r['family']}] {r['kernel']:3s} {r['method_a']:>11s} vs {r['method_b']:<9s} dRMRT90 median "
              f"{r['median_diff']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] mean {r['mean_diff']:+.2f} "
              f"p_holm={r['p_holm']:.2g}")
    print(f'[info] {len(ms)} missions, chain rule error {err:.1e}, wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
