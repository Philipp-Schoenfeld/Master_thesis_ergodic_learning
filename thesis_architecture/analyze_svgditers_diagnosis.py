#!/usr/bin/env python3
r"""
analyze_svgditers_diagnosis.py
==============================
Tables and figures for `diagnose_svgditers.py` (local, numpy + matplotlib, no GPU).

    python analyze_svgditers_diagnosis.py [--dir results/svgditers_diagnosis] [--logs cluster_logs_svgditers]

Writes `<dir>/summary.md` (every number the figures show, as tables) and `<dir>/figures/*.png`.

Convergence measures computed from the stored swarm-min traces e_t (t = 0..T):
  tau      first t with min_{s<=t} e_s <= level (the training reward; T if never reached)
  cost     training cost tau_kappa / T + log_+(ehat_T / level) (kappa 0.05, band 3)
  it_rel10 first t within 10 % of the trace's OWN plateau (round_convergence_stats)
  it90     first t at which 90 % of the trace's own total change is done
  e20 / e50 / e100 / e_end   swarm-min error after 20 / 50 / 100 / T iterations, divided by the level
  log_auc  mean_t log(e_t / level), area under the log error curve
  e0       swarm-min initial error / level
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(_here, 'evaluation_full_matrix'))
from round_convergence_stats import convergence_stats  # noqa: E402

# categorical slots in fixed order (dataviz reference palette, validated for light mode)
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#1A1A2E', '#555555', '#cccccc'
KAPPA, BAND = 0.05, 3.0
METRICS = ('tau', 'cost', 'it_rel10', 'it90', 'e20', 'e50', 'e100', 'e_end', 'log_auc', 'e0')
METRIC_LABEL = {'tau': 'tau (training reward)', 'cost': 'training cost', 'it_rel10': 'it_rel10 (own plateau)',
                'it90': 'it90 (own plateau)', 'e20': 'error after 20 it.', 'e50': 'error after 50 it.',
                'e100': 'error after 100 it.', 'e_end': 'error after 500 it.', 'log_auc': 'log-error area',
                'e0': 'initial error'}


def style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor('white')
    ax.grid(True, alpha=0.2)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc='left')
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def figure(ncols, w=4.6, h=3.4):
    fig, axes = plt.subplots(1, ncols, figsize=(w * ncols, h), facecolor='white')
    return fig, np.atleast_1d(axes)


def savefig(fig, d, name):
    os.makedirs(os.path.join(d, 'figures'), exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(d, 'figures', name), dpi=150, facecolor='white')
    plt.close(fig)


# =====================================================================================
# Convergence measures
# =====================================================================================

def survival(z, m=BAND):
    lo, hi = 1 / (1 + math.exp(m)), 1 / (1 + math.exp(-m))
    return np.clip((1 / (1 + np.exp(-z)) - lo) / (hi - lo), 0, 1)


def measures(trace, level):
    """trace (n, T+1) swarm-min errors, level (n,) -> dict of (n,) arrays (see module docstring)."""
    trace = np.asarray(trace, dtype=np.float64)
    level = np.asarray(level, dtype=np.float64)
    n, L = trace.shape
    T = L - 1
    best = np.minimum.accumulate(trace, axis=1)
    hit = best <= level[:, None]
    tau = np.where(hit.any(1), hit.argmax(1), T).astype(float)
    lr = np.log(np.maximum(best[:, :T], 1e-30)) - np.log(level)[:, None]
    cost = survival(lr / KAPPA).sum(1) / T + np.maximum(np.log(best[:, -1] / level), 0)
    own = [convergence_stats(t) for t in trace]
    rel = trace / level[:, None]
    out = dict(tau=tau, cost=cost, it_rel10=np.array([s['it_rel10'] for s in own], float),
               it90=np.array([s['it90'] for s in own], float),
               plateau=np.array([s['E_plat'] for s in own]) / level,
               jitter=np.array([s['jitter'] for s in own]),
               e20=rel[:, min(20, T)], e50=rel[:, min(50, T)], e100=rel[:, min(100, T)], e_end=rel[:, -1],
               log_auc=np.log(np.maximum(rel, 1e-30)).mean(1), e0=rel[:, 0], censored=(~hit.any(1)).astype(float))
    for f, name in ((2.0, 't_2x'), (1.5, 't_15x')):
        h = best <= f * level[:, None]
        out[name] = np.where(h.any(1), h.argmax(1), T).astype(float)
    return out


def decompose(values, target):
    """One-way variance decomposition over targets: within-target SD, between-target SD, ICC."""
    groups = [values[target == t] for t in np.unique(target)]
    groups = [g for g in groups if len(g) >= 2]
    if not groups:
        return dict(within=float('nan'), between=float('nan'), icc=float('nan'))
    R = np.mean([len(g) for g in groups])
    var_w = float(np.mean([g.var(ddof=1) for g in groups]))
    var_m = float(np.var([g.mean() for g in groups], ddof=1)) if len(groups) > 1 else 0.0
    var_b = max(var_m - var_w / R, 0.0)
    icc = var_b / (var_b + var_w) if var_b + var_w > 0 else float('nan')
    return dict(within=math.sqrt(var_w), between=math.sqrt(var_b), icc=icc)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if rx.std() == 0 or ry.std() == 0:
        return float('nan')
    return float(np.corrcoef(rx, ry)[0, 1])


def within_spearman(x, y, target):
    """Mean over targets of the Spearman correlation across repeats (removes the target effect)."""
    r = [spearman(x[target == t], y[target == t]) for t in np.unique(target) if (target == t).sum() >= 4]
    r = [v for v in r if np.isfinite(v)]
    return float(np.mean(r)) if r else float('nan')


def bootstrap_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def table(rows, header):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' for _ in header) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(f'{v:.3g}' if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r) + ' |')
    return '\n'.join(out)


# =====================================================================================
# Sections
# =====================================================================================

def load(d, part):
    p = os.path.join(d, f'{part}.npz')
    return np.load(p, allow_pickle=False) if os.path.isfile(p) else None


def sec_training(logs, d, md):
    runs = {'base': 'svgditers_base-*.out', 'kl1': 'svgditers_kl1-*.out', 'slow (kl1, lr 3e-6, B16)': 'svgditers_slow-*.out'}
    data = {}
    for name, pat in runs.items():
        f = sorted(glob.glob(os.path.join(logs, pat)))
        if not f:
            continue
        txt = open(f[-1]).read()
        tr = re.findall(r'ep +(\d+)/\d+ +cost ([\d.]+) +tau ([\d.]+) +censored ([\d.]+) +e0/level ([\d.]+)', txt)
        va = re.findall(r'val +tau mean ([\d.]+) / median ([\d.]+) +censored ([\d.]+) +e0/level ([\d.]+)', txt)
        ep = {}
        for e, c, t, cs, e0 in tr:
            ep[int(e)] = (float(c), float(t), float(cs), float(e0))
        data[name] = (np.array(sorted(ep.items()), dtype=object), np.array(va, dtype=float))
    if not data:
        return
    fig, ax = figure(3)
    for i, (name, (tr, va)) in enumerate(data.items()):
        x = np.arange(len(va))
        ax[0].plot(x, va[:, 0], color=C[i], lw=2, label=name)
        ax[1].plot(x, va[:, 3], color=C[i], lw=2, label=name)
        e = np.array([k for k, _ in tr], float)
        ax[2].plot(e, [v[0] for _, v in tr], color=C[i], lw=2, label=name)
    ax[0].axhline(data[next(iter(data))][1][0, 0], color=INK2, lw=1, ls='--')
    style(ax[0], 'Held-out iterations to converge (mean)', 'epoch', 'tau')
    style(ax[1], 'Held-out initial error / level', 'epoch', 'e0 / level (log)')
    ax[1].set_yscale('log')
    style(ax[2], 'Training cost (epoch mean)', 'epoch', 'cost')
    ax[0].legend(fontsize=8, frameon=False)
    savefig(fig, d, 'f1_training_curves.png')
    rows = []
    for name, (tr, va) in data.items():
        last = va[-5:]
        rows.append([name, va[0, 0], float(last[:, 0].mean()), float(last[:, 0].std()), va[0, 2],
                     float(last[:, 2].mean()), va[0, 3], float(last[:, 3].mean()),
                     float(np.mean([v[0] for _, v in tr[:5]])), float(np.mean([v[0] for _, v in tr[-5:]]))])
    md.append('## 1. Training runs (jobs 262025-262027)\n')
    md.append(table(rows, ['run', 'val tau ep0', 'val tau last5', 'SD last5', 'val cens ep0', 'val cens last5',
                           'val e0/l ep0', 'val e0/l last5', 'train cost first5', 'train cost last5']))
    md.append('\n![](figures/f1_training_curves.png)\n')


def sec_snr(d, meta, md):
    z = load(d, 'snr')
    if z is None:
        return None
    level = np.asarray(meta['level'])
    tgt, cond = z['target'], z['cond']
    names = [str(s) for s in z['cond_names']]
    m = measures(z['trace_min'], level[tgt])
    e0all = z['e0'] / level[tgt][:, None]
    md.append('## 2. Noise in the reward (H1) and the reference level (H2)\n')
    md.append('16 repeats per target and condition; SDs in the measure\'s own unit (iterations for tau / it_*, '
              'ratio to the level for errors). ICC = share of the variance that is between targets.\n')
    rows = []
    for ci, cn in enumerate(names):
        sel = cond == ci
        dec = decompose(m['tau'][sel], tgt[sel])
        rows.append([cn, float(m['tau'][sel].mean()), dec['within'], dec['between'], dec['icc'],
                     float(m['censored'][sel].mean()), float((m['plateau'][sel] > 1.0).mean()),
                     float(np.median(m['e0'][sel]))])
    md.append(table(rows, ['condition', 'tau mean', 'SD within target', 'SD between targets', 'ICC',
                           'never reached', 'own plateau above level', 'median e0/level']))
    # which measure carries target information under the training noise?
    tr = cond == names.index('train')
    rows2 = []
    icc = {}
    for k in METRICS:
        v = np.log(m[k][tr]) if k in ('e20', 'e50', 'e100', 'e_end', 'e0') else m[k][tr]
        dec = decompose(v, tgt[tr])
        icc[k] = dec['icc']
        eps = cond == names.index('eps')
        ve = np.log(m[k][eps]) if k in ('e20', 'e50', 'e100', 'e_end', 'e0') else m[k][eps]
        det = cond == names.index('det')
        vd = np.log(m[k][det]) if k in ('e20', 'e50', 'e100', 'e_end', 'e0') else m[k][det]
        rows2.append([METRIC_LABEL[k], dec['within'], dec['between'], dec['icc'],
                      decompose(ve, tgt[eps])['within'], decompose(vd, tgt[det])['within']])
    md.append('\nPer measure, condition `train` (log for the error ratios), plus the within-target SD that the '
              'exploration noise alone (`eps`) and solver nondeterminism alone (`det`) produce:\n')
    md.append(table(rows2, ['measure', 'SD within (train)', 'SD between', 'ICC (train)', 'SD within (eps)',
                            'SD within (det)']))

    fig, ax = figure(3, w=4.8)
    y = np.arange(len(names))
    ax[0].barh(y, [r[2] for r in rows], color=C[0], height=0.6, label='within target')
    off = 0.02 * max(max(r[2] for r in rows), rows[names.index('train')][3], 1e-9)
    for i, r in enumerate(rows):
        ax[0].text(r[2] + off, i, f'{r[2]:.0f}', va='center', fontsize=8, color=INK)
    ax[0].axvline(rows[names.index('train')][3], color=C[1], lw=2, label='between targets (train)')
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(names)
    style(ax[0], 'Spread of tau for the same target', 'SD of tau [iterations]')
    ax[0].legend(fontsize=7, frameon=False, loc='lower right')
    ks = list(METRICS)
    ax[1].barh(np.arange(len(ks)), [icc[k] for k in ks], color=C[0], height=0.6)
    for i, k in enumerate(ks):
        ax[1].text(icc[k] + 0.01, i, f'{icc[k]:.2f}', va='center', fontsize=8, color=INK)
    ax[1].set_yticks(np.arange(len(ks)))
    ax[1].set_yticklabels([METRIC_LABEL[k] for k in ks], fontsize=8)
    ax[1].set_xlim(0, 1.1)
    style(ax[1], 'Share of variance between targets (train)', 'ICC')
    pl = m['plateau'][tr]
    ax[2].hist(np.log10(pl), bins=40, color=C[0], alpha=0.85)
    ax[2].axvline(0, color=C[1], lw=2)
    ax[2].text(0.03, 0.92, f'{(pl > 1).mean():.0%} above the level', color=INK, fontsize=8,
               transform=ax[2].transAxes)
    style(ax[2], "Own plateau of each training swarm", 'log10(own plateau / level)', 'swarms')
    savefig(fig, d, 'f2_noise_and_level.png')
    md.append('\n![](figures/f2_noise_and_level.png)\n')

    # what predicts tau? within-target rank correlations (condition train and z)
    rows3 = []
    for cn in ('train', 'z'):
        sel = cond == names.index(cn)
        feats = dict(e0_min=e0all[sel].min(1), e0_mean=e0all[sel].mean(1), diversity=z['diversity'][sel],
                     smoothness=z['smooth'][sel], length=z['length'][sel], boundary=z['boundary'][sel],
                     own_plateau=m['plateau'][sel])
        for k, v in feats.items():
            rows3.append([cn, k, within_spearman(v, m['tau'][sel], tgt[sel]),
                          spearman(np.log(np.maximum(v, 1e-12)) if k != 'boundary' else v, m['tau'][sel])])
    md.append('\nWhat predicts tau? Spearman correlation of tau with properties of the initial swarm, within '
              'targets (mean over targets) and pooled:\n')
    md.append(table(rows3, ['condition', 'feature', 'rho within target', 'rho pooled']))
    return m


def sec_trace_shape(d, meta, md):
    z = load(d, 'reference')
    if z is None:
        return
    level = np.asarray(meta['level'])
    m = measures(z['trace_min'], level)
    rel = z['trace_min'] / level[:, None]
    T = rel.shape[1] - 1
    t = np.arange(T + 1)
    fig, ax = figure(2)
    q = np.percentile(rel, [25, 50, 75], axis=0)
    ax[0].fill_between(t, q[0], q[2], color=C[0], alpha=0.2, lw=0)
    ax[0].plot(t, q[1], color=C[0], lw=2, label='median swarm-min error')
    ax[0].axhline(1.0, color=C[1], lw=1.5, ls='--', label='level (1.1 x plateau)')
    ax[0].set_yscale('log')
    style(ax[0], 'Reference runs: error / level', 'SVGD iteration', 'error / level (log)')
    ax[0].legend(fontsize=8, frameon=False)
    for i, (k, lab) in enumerate((('t_2x', '2 x level'), ('t_15x', '1.5 x level'), ('tau', 'level'))):
        v = np.sort(m[k])
        ax[1].plot(v, np.arange(1, len(v) + 1) / len(v), color=C[i], lw=2, label=lab)
    style(ax[1], 'When is each threshold first reached?', 'SVGD iteration', 'share of targets')
    ax[1].legend(fontsize=8, frameon=False)
    savefig(fig, d, 'f3_trace_shape.png')
    md.append('## 3. Shape of the convergence curve (reference runs of the initial model)\n')
    md.append(table([[k, float(np.median(m[k])), float(np.mean(m[k]))] for k in ('t_2x', 't_15x', 'tau', 'it90', 'it_rel10')]
                    + [['jitter (own plateau)', float(np.median(m['jitter'])), float(np.mean(m['jitter']))],
                       ['e0 / level', float(np.median(m['e0'])), float(np.mean(m['e0']))]],
                    ['measure', 'median', 'mean']))
    md.append('\n![](figures/f3_trace_shape.png)\n')


def sec_sigma(d, meta, md):
    z = load(d, 'sigma')
    if z is None:
        return
    level = np.asarray(meta['level'])
    m = measures(z['trace_min'], level[z['target']])
    sig = np.unique(z['sigma'])
    rows = []
    for s in sig:
        sel = z['sigma'] == s
        dec = decompose(m['tau'][sel], z['target'][sel])
        rows.append([float(s), float(m['tau'][sel].mean()), dec['within'], float(m['censored'][sel].mean()),
                     float(np.median(m['e0'][sel])), float(np.median(m['plateau'][sel]))])
    md.append('## 4. Exploration noise sigma around the reference swarm (H3)\n')
    md.append(table(rows, ['sigma', 'tau mean', 'SD within target', 'never reached', 'median e0/level',
                           'median own plateau/level']))
    fig, ax = figure(2)
    x = np.arange(len(sig))
    ax[0].plot(x, [r[1] for r in rows], color=C[0], lw=2, marker='o', ms=6, label='mean tau')
    ax[0].plot(x, [r[2] for r in rows], color=C[1], lw=2, marker='o', ms=6, label='SD within target')
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f'{s:g}' for s in sig], fontsize=8)
    style(ax[0], 'Iterations vs exploration noise', 'sigma', 'iterations')
    ax[0].legend(fontsize=8, frameon=False)
    ax[1].plot(x, [r[3] for r in rows], color=C[0], lw=2, marker='o', ms=6)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([f'{s:g}' for s in sig], fontsize=8)
    style(ax[1], 'Share of swarms that never reach the level', 'sigma', 'share')
    savefig(fig, d, 'f4_sigma.png')
    md.append('\n![](figures/f4_sigma.png)\n')


def sec_chaos(d, meta, md):
    z = load(d, 'chaos')
    if z is None:
        return
    level = np.asarray(meta['level'])
    m = measures(z['trace_min'], level[z['target']])
    ts = z['ts']
    rows = []
    fig, ax = figure(2)
    for i, dl in enumerate(np.unique(z['delta'])):
        sel = z['delta'] == dl
        if dl == 0:
            sel = sel & (z['rep'] > 0)                  # repeat 0 is the reference itself
        med = np.median(z['dist'][sel], axis=0)
        ax[0].plot(ts, np.maximum(med, 1e-12), color=C[i], lw=2, marker='o', ms=5,
                   label=f'delta {dl:g}' + (' (repeat, same init)' if dl == 0 else ''))
        dec = decompose(m['tau'][z['delta'] == dl], z['target'][z['delta'] == dl])
        rows.append([float(dl), dec['within'], float(np.median(z['dist'][sel][:, 0])) if len(ts) else 0.0,
                     float(np.median(z['dist'][sel][:, -1]))])
    ax[0].set_yscale('log')
    style(ax[0], 'Distance to the unperturbed run', 'SVGD iteration', 'RMS control-point distance (log)')
    ax[0].legend(fontsize=7, frameon=False)
    ax[1].bar(np.arange(len(rows)), [r[1] for r in rows], color=C[0], width=0.6)
    for i, r in enumerate(rows):
        ax[1].text(i, r[1] + 1, f'{r[1]:.0f}', ha='center', fontsize=8, color=INK)
    ax[1].set_xticks(np.arange(len(rows)))
    ax[1].set_xticklabels([f'{r[0]:g}' for r in rows])
    style(ax[1], 'Spread of tau for the same init + delta', 'perturbation delta', 'SD of tau [iterations]')
    savefig(fig, d, 'f5_chaos.png')
    md.append('## 5. Sensitivity to tiny perturbations (H3, chaos)\n')
    md.append(table(rows, ['delta', 'SD of tau within target', 'median distance at t=0', 'median distance at T']))
    md.append('\n![](figures/f5_chaos.png)\n')


def sec_path(d, meta, md):
    z = load(d, 'path')
    if z is None:
        return
    level = np.asarray(meta['level'])
    m = measures(z['trace_min'], level[z['target']])
    al = np.unique(z['alpha'])
    rows = []
    for a in al:
        sel = z['alpha'] == a
        rows.append([float(a), float(np.median(m['e0'][sel])), float(np.median(m['tau'][sel])),
                     float(m['tau'][sel].mean()), float(m['censored'][sel].mean()),
                     float(np.median(m['plateau'][sel]))])
    md.append('## 6. Headroom: inits between the network swarm (alpha 0) and the converged swarm (alpha 1) (H4)\n')
    md.append(table(rows, ['alpha', 'median e0/level', 'median tau', 'mean tau', 'never reached',
                           'median own plateau/level']))
    fig, ax = figure(2)
    ax[0].plot(al, [r[2] for r in rows], color=C[0], lw=2, marker='o', ms=6, label='median tau')
    ax[0].plot(al, [r[3] for r in rows], color=C[1], lw=2, marker='o', ms=6, label='mean tau')
    style(ax[0], 'Iterations along the path to the solution', 'alpha (0 = network, 1 = converged)', 'tau')
    ax[0].legend(fontsize=8, frameon=False)
    for i, a in enumerate(al):
        sel = z['alpha'] == a
        ax[1].scatter(m['e0'][sel], m['tau'][sel], s=10, color=C[i % len(C)], alpha=0.5, label=f'{a:g}')
    ax[1].set_xscale('log')
    style(ax[1], 'tau vs initial error', 'e0 / level (log)', 'tau')
    ax[1].legend(fontsize=7, frameon=False, title='alpha', title_fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
    savefig(fig, d, 'f6_path.png')
    md.append('\n![](figures/f6_path.png)\n')


def sec_families(d, meta, md):
    z = load(d, 'families')
    if z is None:
        return
    level = np.asarray(meta['level'])
    m = measures(z['trace_min'], level[z['target']])
    fams = [str(s) for s in z['family_names']]
    m1 = measures(z['n1_trace_min'], level[z['n1_target']])
    rows = []
    groups = []
    for fi, f in enumerate(fams[:-1]):
        sel = z['family'] == fi
        rows.append([f, float(np.median(m['e0'][sel])), float(np.median(m['tau'][sel])), float(m['tau'][sel].mean()),
                     float(m['censored'][sel].mean()), float(np.median(m['plateau'][sel])),
                     float(np.median(m['it90'][sel])), float(np.median(z['diversity'][sel]))])
        groups.append((f, m['tau'][sel], z['trace_min'][sel] / level[z['target'][sel]][:, None]))
    rows.append(['net_N1 (best candidate alone)', float(np.median(m1['e0'])), float(np.median(m1['tau'])),
                 float(m1['tau'].mean()), float(m1['censored'].mean()), float(np.median(m1['plateau'])),
                 float(np.median(m1['it90'])), 0.0])
    groups.append(('net_N1', m1['tau'], z['n1_trace_min'] / level[z['n1_target']][:, None]))
    md.append('## 7. Init families on the same targets (H4, H5)\n')
    md.append(table(rows, ['init', 'median e0/level', 'median tau', 'mean tau', 'never reached',
                           'median own plateau/level', 'median it90', 'median diversity']))
    fig, ax = figure(2)
    for i, (f, tau, _) in enumerate(groups):
        q = np.percentile(tau, [25, 50, 75])
        ax[0].plot([q[0], q[2]], [i, i], color=C[i], lw=3, solid_capstyle='round')
        ax[0].plot(q[1], i, 'o', color=C[i], ms=8)
        ax[0].text(q[2] + 8, i, f'{q[1]:.0f}', va='center', fontsize=8, color=INK)
    ax[0].set_yticks(np.arange(len(groups)))
    ax[0].set_yticklabels([g[0] for g in groups])
    style(ax[0], 'tau per init family (median, IQR)', 'tau [iterations]')
    T = groups[0][2].shape[1] - 1
    for i, (f, _, rel) in enumerate(groups):
        ax[1].plot(np.arange(T + 1), np.median(rel, axis=0), color=C[i], lw=2, label=f)
    ax[1].axhline(1.0, color=INK2, lw=1, ls='--')
    ax[1].set_yscale('log')
    style(ax[1], 'Median error / level', 'SVGD iteration', 'error / level (log)')
    ax[1].legend(fontsize=8, frameon=False)
    savefig(fig, d, 'f7_families.png')
    md.append('\n![](figures/f7_families.png)\n')


def _es_grad(C_, eps, sigma):
    return ((C_ - C_.mean())[:, None] * eps).mean(0) / sigma


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def sec_grad(d, meta, md):
    z = load(d, 'grad')
    if z is None:
        return
    level = np.asarray(meta['level'])
    sigma = float(meta['sigma'])
    m = measures(z['trace_min'], level[z['target']])
    sub = z['sub']
    eps = z['eps']                                          # (S, n, dim)
    S, n, dim = eps.shape
    h = n // 2
    rng = np.random.default_rng(0)
    keys = ('tau', 'cost', 'it90', 'e20', 'e50', 'e100', 'e_end', 'log_auc', 'e0')
    res = {k: dict(cos=[], null=[], energy=[], conv=[]) for k in keys}
    for si in range(S):
        rows = slice(si * n, (si + 1) * n)
        for k in keys:
            v = m[k][rows]
            v = np.log(v) if k in ('e20', 'e50', 'e100', 'e_end', 'e0') else v
            gA, gB = _es_grad(v[:h], eps[si, :h], sigma), _es_grad(v[h:], eps[si, h:], sigma)
            res[k]['cos'].append(_cos(gA, gB))
            vp = rng.permutation(v)
            res[k]['null'].append(_cos(_es_grad(vp[:h], eps[si, :h], sigma), _es_grad(vp[h:], eps[si, h:], sigma)))
            g = _es_grad(v, eps[si], sigma)
            # descent direction of the cost = -g; compare with the energy descent and the way to the solution
            res[k]['energy'].append(_cos(-g, z['d_energy'][si]))
            res[k]['conv'].append(_cos(-g, z['d_conv'][si]))
    rows = [[METRIC_LABEL[k], float(np.median(res[k]['cos'])), float(np.mean(np.array(res[k]['cos']) > 0)),
             float(np.median(res[k]['null'])), float(np.median(res[k]['energy'])), float(np.median(res[k]['conv']))]
            for k in keys]
    md.append('## 8. Is there a usable gradient? (H6)\n')
    md.append(f'(a) Output space: {S} targets, two independent halves of {h} perturbations (sigma {sigma:g}) '
              f'around the reference swarm ({dim} dims). Cosine between the two half-estimates of the smoothed '
              f'gradient; null = same with shuffled rewards; last two columns: cosine of the full-sample descent '
              f'direction with the steepest descent of the initial error and with the direction to the converged swarm.\n')
    md.append(table(rows, ['reward', 'median cos(A,B)', 'share cos > 0', 'median cos null',
                           'cos with -grad e0', 'cos with way to solution']))
    fig, ax = figure(2, w=5.2)
    for i, k in enumerate(keys):
        c = np.array(res[k]['cos'])
        ax[0].scatter(c, np.full(len(c), i) + rng.uniform(-0.15, 0.15, len(c)), s=12, color=C[0], alpha=0.6)
        ax[0].plot(np.median(c), i, 'D', color=C[1], ms=7)
    nl = np.concatenate([res[k]['null'] for k in keys])
    ax[0].axvspan(np.percentile(nl, 5), np.percentile(nl, 95), color=GRID, alpha=0.5, lw=0)
    ax[0].set_yticks(np.arange(len(keys)))
    ax[0].set_yticklabels([METRIC_LABEL[k] for k in keys], fontsize=8)
    style(ax[0], 'Agreement of two independent gradient estimates', 'cosine (grey: 90 % of shuffled-reward null)')
    out = {}
    for k in ('pg', 'energy'):
        G = z[f'gram_{k}']
        M = G.shape[0]
        off = G[~np.eye(M, dtype=bool)]
        diag = np.diag(G)
        frac = float(off.mean() / diag.mean())
        cosm = off / np.sqrt(np.outer(diag, diag)[~np.eye(M, dtype=bool)])
        out[k] = (frac, float(np.median(cosm)), M)
    ax[1].bar([0, 1], [out['pg'][0], out['energy'][0]], color=[C[0], C[2]], width=0.55)
    for i, k in enumerate(('pg', 'energy')):
        ax[1].text(i, out[k][0] + 0.02, f'{out[k][0]:.2f}', ha='center', fontsize=9, color=INK)
    ax[1].set_xticks([0, 1])
    ax[1].set_xticklabels(['iterations reward\n(training gradient)', 'selfsup energy\n(pathwise)'])
    ax[1].set_ylim(min(0, out['pg'][0], out['energy'][0]) - 0.05, 1.05)
    style(ax[1], 'Share of the parameter gradient that is signal', None, 'mean <g_i,g_j> / mean |g_i|^2')
    savefig(fig, d, 'f8_gradients.png')
    md.append(f'\n(b) Parameter space ({out["pg"][2]} independent estimates each, same batch of 8 targets): '
              f'signal share of the training gradient {out["pg"][0]:.3f} (median pairwise cosine {out["pg"][1]:.3f}); '
              f'selfsup energy gradient {out["energy"][0]:.3f} (cosine {out["energy"][1]:.3f}). '
              f'Cosine between the two mean gradients: {float(z["cos_mean_pg_energy"]):.3f}. '
              f'Costs of the {len(z["pg_costs"])} training batches: {np.round(z["pg_costs"], 3).tolist()}.\n')
    md.append('\n![](figures/f8_gradients.png)\n')


def sec_ckpts(d, meta, md):
    z = load(d, 'ckpts')
    if z is None:
        return
    level = np.asarray(meta['level'])
    m = measures(z['trace_min'], level[z['target']])
    names = [str(s) for s in z['model_names']]
    short = ['initial selfsup'] + [('base' if not re.search(r'_kl', s) else ('kl1' if 'lr' not in s else 'slow'))
                                   for s in names[1:]]
    rows = []
    base_tau = None
    for mi, nm in enumerate(short):
        sel = z['model'] == mi
        per_t = np.array([m['tau'][sel & (z['target'] == t)].mean() for t in np.unique(z['target'])])
        if mi == 0:
            base_tau = per_t
        diff = per_t - base_tau
        lo, hi = bootstrap_ci(diff) if mi else (0.0, 0.0)
        rows.append([nm, float(m['tau'][sel].mean()), float(np.median(m['tau'][sel])), float(diff.mean()), lo, hi,
                     float(m['censored'][sel].mean()), float(np.median(m['e0'][sel])), float(np.median(z['disp'][sel])),
                     float(np.median(z['diversity'][sel]))])
    md.append('## 9. Trained checkpoints vs the initial model, same swarms (H7)\n')
    md.append(table(rows, ['model', 'tau mean', 'tau median', 'paired diff', 'CI low', 'CI high', 'never reached',
                           'median e0/level', 'median output shift', 'median diversity']))
    fig, ax = figure(2)
    for i, r in enumerate(rows):
        ax[0].plot([r[4], r[5]], [i, i], color=C[i], lw=3, solid_capstyle='round')
        ax[0].plot(r[3], i, 'o', color=C[i], ms=8)
        ax[0].text(max(r[5], r[3]) + 3, i, f'{r[3]:+.1f}', va='center', fontsize=8, color=INK)
    ax[0].axvline(0, color=INK2, lw=1)
    ax[0].set_yticks(np.arange(len(rows)))
    ax[0].set_yticklabels([r[0] for r in rows])
    style(ax[0], 'Change in tau vs initial model (95 % CI)', 'paired difference [iterations]')
    ax[1].bar(np.arange(len(rows)), [max(r[8], 1e-6) for r in rows], color=[C[i] for i in range(len(rows))], width=0.6)
    ax[1].set_yscale('log')
    ax[1].set_xticks(np.arange(len(rows)))
    ax[1].set_xticklabels([r[0] for r in rows], fontsize=8)
    style(ax[1], 'How far the output moved', None, 'RMS control-point shift (log)')
    savefig(fig, d, 'f9_checkpoints.png')
    md.append('\n![](figures/f9_checkpoints.png)\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default=os.path.join(_here, 'results', 'svgditers_diagnosis'))
    p.add_argument('--logs', default=os.path.join(_here, 'cluster_logs_svgditers'))
    a = p.parse_args()
    meta = json.load(open(os.path.join(a.dir, 'meta.json')))
    md = [f"# Diagnosis of the SVGD-iterations objective\n\n{len(meta['names'])} targets, budget {meta['n_iters']}, "
          f"swarm {meta['swarm']}, sigma {meta['sigma']}, level = (1 + {meta['delta']}) x plateau of the initial "
          f"model's reference swarm. Device: {meta.get('gpu', '?')}.\n"]
    sec_training(a.logs, a.dir, md)
    sec_snr(a.dir, meta, md)
    sec_trace_shape(a.dir, meta, md)
    sec_sigma(a.dir, meta, md)
    sec_chaos(a.dir, meta, md)
    sec_path(a.dir, meta, md)
    sec_families(a.dir, meta, md)
    sec_grad(a.dir, meta, md)
    sec_ckpts(a.dir, meta, md)
    with open(os.path.join(a.dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print(f"  -> {os.path.join(a.dir, 'summary.md')}")


if __name__ == '__main__':
    main()
