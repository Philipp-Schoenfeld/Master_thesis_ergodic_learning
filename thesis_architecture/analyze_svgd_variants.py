#!/usr/bin/env python3
r"""
analyze_svgd_variants.py
========================
Tables and figures for `compare_svgd_variants.py` (local, numpy + matplotlib).

    python analyze_svgd_variants.py [--dir results/svgd_variants]

Writes `<dir>/summary.md` and `<dir>/figures/*.png`. Every variant is judged against its OWN level
(1.1 x the plateau of its own reference run from the network swarm), with the convergence measures of
`analyze_svgditers_diagnosis.measures`. The criteria follow the five failure reasons of the TSVEC
diagnosis: (1) rebound of the swarm-min error, (2) a real plateau within the budget, (3) reward noise,
(4) amplification of tiny init differences, (5) agreement of independent gradient estimates; plus
whether a better init pays off (headroom) and what the variant converges to (quality, cost).
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
from analyze_svgditers_diagnosis import (C, INK, INK2, GRID, measures, decompose, style, savefig,  # noqa: E402
                                         table, _es_grad, _cos, within_spearman)

LOGS = ('e20', 'e50', 'e100', 'e_end', 'e0')
REWARDS = ('tau', 'cost', 'e20', 'e50', 'log_auc', 'e_end', 'e0')
RLABEL = {'tau': 'tau', 'cost': 'training cost', 'e20': 'error @20', 'e50': 'error @50',
          'log_auc': 'log-error area', 'e_end': 'error @T', 'e0': 'initial error'}


def _v(m, k):
    return np.log(m[k]) if k in LOGS else m[k]


def load_variant(d, name):
    z = np.load(os.path.join(d, f'{name}.npz'), allow_pickle=False)
    return {k: z[k] for k in z.files}


def analyse(z, T, d):
    """-> dict of scalar criteria for one variant (NaN where an experiment was skipped)."""
    level, plateau = z['level'], z['plateau']
    r = {}
    ref = z['ref_trace']
    mr = measures(ref[:, :T + 1], level)
    best = np.minimum.accumulate(ref[:, :T + 1], axis=1)
    r['plateau_abs'] = float(np.median(plateau))
    r['tau_ref'] = float(np.median(mr['tau']))
    r['tau_ref_mean'] = float(np.mean(mr['tau']))
    r['t_2x'] = float(np.median(mr['t_2x']))
    r['t_15x'] = float(np.median(mr['t_15x']))
    r['rebound'] = float(np.median((ref[:, :T + 1] / best).max(1)))
    r['drop_T_2T'] = float(np.median(1 - ref[:, -1] / ref[:, T]))
    r['ms_per_it'] = float(z['rate']) * 1e3
    r['tau_seconds'] = r['tau_ref'] * float(z['rate'])
    r['skipped'] = ','.join(str(s) for s in z['skipped'])
    if 'noise_trace' in z:
        lv = level[z['noise_target']]
        m = measures(z['noise_trace'], lv)
        tr = z['noise_cond'] == 2                                    # NOISE_CONDS = eps, z, train
        eps = z['noise_cond'] == 0
        for k in ('tau', 'e20', 'e50', 'log_auc'):
            dec = decompose(_v(m, k)[tr], z['noise_target'][tr])
            r[f'icc_{k}'] = dec['icc']
            r[f'sdw_{k}'] = dec['within']
        r['sdb_tau'] = decompose(m['tau'][tr], z['noise_target'][tr])['between']
        r['censored_train'] = float(m['censored'][tr].mean())
        r['above_level_train'] = float((m['plateau'][tr] > 1).mean())
        tau_det = mr['tau']
        r['tau_shift_eps'] = float(np.mean([m['tau'][eps & (z['noise_target'] == t)].mean() - tau_det[t]
                                            for t in np.unique(z['noise_target'][eps])]))
        r['rho_e0_tau'] = within_spearman(m['e0'][tr], m['tau'][tr], z['noise_target'][tr])
    if 'chaos_trace' in z:
        m = measures(z['chaos_trace'], level[z['chaos_target']])
        for dl in np.unique(z['chaos_delta']):
            sel = z['chaos_delta'] == dl
            r[f'sd_tau_d{dl:g}'] = decompose(m['tau'][sel], z['chaos_target'][sel])['within']
            r[f'amp_d{dl:g}'] = float(np.median(z['chaos_dist'][sel]) / dl)
    if 'path_trace' in z:
        m = measures(z['path_trace'], level[z['path_target']])
        for a in np.unique(z['path_alpha']):
            r[f'tau_path_{a:g}'] = float(np.median(m['tau'][z['path_alpha'] == a]))
        r['headroom'] = r['tau_path_0.5'] / max(r['tau_path_0'], 1.0)
    if 'families_trace' in z:
        m = measures(z['families_trace'], level[z['families_target']])
        for fi, f in enumerate(('net', 'rays', 'random')):
            sel = z['families_family'] == fi
            r[f'tau_{f}'] = float(np.median(m['tau'][sel]))
            r[f'end_{f}'] = float(np.median(z['families_trace'][sel][:, -1]))
            r[f'cens_{f}'] = float(m['censored'][sel].mean())
    if 'grad_trace' in z:
        eps = np.load(os.path.join(d, "common.npz"))["grad_eps"]
        m = measures(z['grad_trace'], level[z['grad_target']])
        S, n, _ = eps.shape
        h = n // 2
        rng = np.random.default_rng(0)
        for k in REWARDS:
            v = _v(m, k)
            cs, nl = [], []
            for si in range(S):
                vv = v[si * n:(si + 1) * n]
                cs.append(_cos(_es_grad(vv[:h], eps[si, :h], 1.0), _es_grad(vv[h:], eps[si, h:], 1.0)))
                vp = rng.permutation(vv)
                nl.append(_cos(_es_grad(vp[:h], eps[si, :h], 1.0), _es_grad(vp[h:], eps[si, h:], 1.0)))
            r[f'cos_{k}'] = float(np.median(cs))
            r[f'cospos_{k}'] = float(np.mean(np.array(cs) > 0))
            r[f'null_{k}'] = nl
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default=os.path.join(_here, 'results', 'svgd_variants'))
    a = p.parse_args()
    meta = json.load(open(os.path.join(a.dir, 'meta.json')))
    T = meta['n_iters']
    order = [v for v in meta['variants'] if os.path.isfile(os.path.join(a.dir, f'{v}.npz'))]
    color = {v: C[i % len(C)] for i, v in enumerate(meta['variants'])}      # fixed per variant
    label = {v: meta['variants'][v]['label'] for v in order}
    Z = {v: load_variant(a.dir, v) for v in order}
    R = {v: analyse(Z[v], T, a.dir) for v in order}
    dev = {v: (open(os.path.join(a.dir, f'{v}.device.txt')).read().strip()
               if os.path.isfile(os.path.join(a.dir, f'{v}.device.txt')) else '?') for v in order}
    null_all = np.concatenate([R[v]['null_tau'] for v in order if 'null_tau' in R[v]] or [np.zeros(1)])
    nb = (float(np.percentile(null_all, 5)), float(np.percentile(null_all, 95)))

    g = lambda v, k: R[v].get(k, float('nan'))
    md = [f"# SVGD variants as the solver of the iterations objective\n\n{len(meta['names'])} targets, budget {T}, "
          f"swarm {meta['swarm']}, sigma {meta['sigma']}; every variant against its own level (1.1 x own plateau). "
          f"Same inits for all variants.\n"]
    md.append('## Overview\n')
    md.append(table([[label[v], g(v, 'plateau_abs'), g(v, 'tau_ref'), g(v, 'rebound'), g(v, 'drop_T_2T'),
                      g(v, 'ms_per_it'), g(v, 'tau_seconds'), dev[v], R[v]['skipped'] or '-'] for v in order],
                    ['variant', 'median plateau (abs. error)', 'median tau', 'rebound (max e/best)',
                     'drop T->2T', 'ms / swarm-it', 'tau [s] per swarm', 'device', 'skipped']))
    md.append('\n## Is the reward usable? (noise, sensitivity, gradient)\n')
    md.append(f'Gradient agreement: median cosine of two independent smoothing-gradient estimates '
              f'({meta["n_es"]} perturbations each); 90 % of the shuffled-reward null: [{nb[0]:.3f}, {nb[1]:.3f}].\n')
    md.append(table([[label[v], g(v, 'cos_tau'), g(v, 'cospos_tau'), g(v, 'cos_e20'), g(v, 'cos_e50'),
                      g(v, 'cos_log_auc'), g(v, 'cos_e0'), g(v, 'icc_tau'), g(v, 'sdw_tau'), g(v, 'sdb_tau'),
                      g(v, 'icc_e50'), g(v, 'censored_train'), g(v, 'sd_tau_d0.0001'), g(v, 'amp_d0.0001')]
                     for v in order],
                    ['variant', 'cos tau', 'share > 0', 'cos e@20', 'cos e@50', 'cos log-area', 'cos e0',
                     'ICC tau', 'SD tau within', 'SD tau between', 'ICC e@50', 'never reached (train)',
                     'SD tau (delta 1e-4)', 'amplification (1e-4)']))
    md.append('\n## Does a better init pay off? (headroom, init families)\n')
    md.append(table([[label[v], g(v, 'tau_path_0'), g(v, 'tau_path_0.5'), g(v, 'tau_path_0.9'), g(v, 'headroom'),
                      g(v, 'tau_net'), g(v, 'tau_rays'), g(v, 'tau_random'), g(v, 'end_net'), g(v, 'end_rays'),
                      g(v, 'end_random'), g(v, 'rho_e0_tau'), g(v, 'tau_shift_eps')] for v in order],
                    ['variant', 'tau alpha 0', 'tau alpha 0.5', 'tau alpha 0.9', 'ratio 0.5/0', 'tau net', 'tau rays',
                     'tau random', 'end error net', 'end error rays', 'end error random',
                     'rho(e0, tau) within', 'tau shift by sigma']))

    # ---- figures -------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), facecolor='white')
    groups = ([v for v in order if v.startswith('tsvec') or v == 'gn'],
              [v for v in order if not (v.startswith('tsvec') or v == 'gn')] + (['tsvec'] if 'tsvec' in order else []))
    for gi, grp in enumerate(groups):
        for v in grp:
            rel = Z[v]['ref_trace'] / Z[v]['plateau'][:, None]
            t = np.arange(rel.shape[1])
            ax[gi].plot(t, np.median(rel, 0), color=color[v], lw=2, label=label[v],
                        ls='--' if (gi == 1 and v == 'tsvec') else '-')
        ax[gi].axvline(T, color=INK2, lw=1, ls=':')
        ax[gi].axhline(1.1, color=INK2, lw=1, ls='--')
        ax[gi].set_yscale('log')
        ax[gi].yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
        ax[gi].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
        ax[gi].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        style(ax[gi], ('TSVEC family' if gi == 0 else 'First-order and Sun (TSVEC dashed)'),
              'iteration (dotted: budget, beyond = 2nd half)', 'swarm-min error / own plateau (median)')
        ax[gi].legend(fontsize=7, frameon=False)
    savefig(fig, a.dir, 'v1_traces.png')
    md.append('\n![](figures/v1_traces.png)\n')

    crit = [('cos_tau', 'gradient agreement (tau)', False), ('icc_tau', 'ICC of tau (train noise)', False),
            ('sdw_tau', 'SD of tau within target', False), ('headroom', 'tau(alpha .5) / tau(alpha 0)', False),
            ('rebound', 'rebound of swarm-min error', False), ('plateau_abs', 'median plateau (abs. error)', True),
            ('ms_per_it', 'ms per swarm-iteration', True)]
    fig, axs = plt.subplots(1, len(crit), figsize=(2.6 * len(crit), 0.45 * len(order) + 1.4), facecolor='white',
                            sharey=True)
    y = np.arange(len(order))[::-1]
    for ci, (k, lab, logx) in enumerate(crit):
        axx = axs[ci]
        vals = [g(v, k) for v in order]
        for yi, v, val in zip(y, order, vals):
            if np.isfinite(val):
                axx.plot(val, yi, 'o', color=color[v], ms=8)
        if k == 'cos_tau':
            axx.axvspan(nb[0], nb[1], color=GRID, alpha=0.5, lw=0)
        if logx:
            axx.set_xscale('log')
            axx.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        style(axx, None, lab)
        axx.title.set_fontsize(8)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([label[v] for v in order], fontsize=8)
    savefig(fig, a.dir, 'v2_scorecard.png')
    md.append('\n![](figures/v2_scorecard.png)\n')

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 0.45 * len(order) + 1.4), facecolor='white')
    for ri, k in enumerate(REWARDS):
        for yi, v in zip(y, order):
            val = g(v, f'cos_{k}')
            if np.isfinite(val):
                ax.plot(ri + 0.0, yi, 's', color=color[v], ms=6 + 30 * max(val, 0), alpha=0.9)
                ax.text(ri + 0.22, yi, f'{val:.2f}', fontsize=7, color=INK, va='center')
    ax.set_xticks(np.arange(len(REWARDS)))
    ax.set_xticklabels([RLABEL[k] for k in REWARDS], fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([label[v] for v in order], fontsize=8)
    ax.set_xlim(-0.5, len(REWARDS) - 0.2)
    style(ax, 'Median agreement of two independent gradient estimates per reward (marker grows with cosine)')
    savefig(fig, a.dir, 'v3_gradient_agreement.png')
    md.append('\n![](figures/v3_gradient_agreement.png)\n')
    with open(os.path.join(a.dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print(f"  -> {os.path.join(a.dir, 'summary.md')}")


if __name__ == '__main__':
    main()
