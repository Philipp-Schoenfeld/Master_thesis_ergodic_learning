#!/usr/bin/env python3
r"""
analyze_round_target_study.py
=============================
Evaluation of `round_target_study.py`: per planning round (frozen situation of a lintsvec mission), how do
initialisation, solver setting, selection rule and iteration budget change the round -- split by the target
group of the round's belief target (G0 diffuse .. G4 large, `classify_round_targets.GroupClassifier`)?

Reference of every comparison: the benchmark's own configuration on the same round, rays + b1 (TSVEC beta 1)
after the last iteration, candidate chosen by the planned error ("rays/b1@N"). Paired per round:

  exec ratio    E_exec(ref) / E_exec(x)      executed error vs. the ROUND target (> 1: x is better) -- the
                per-round quality, not diluted by the mission's history
  truth diff    1 - E_truth(x) / E_truth(ref)  counterfactual mission error after this round (> 0: x better);
                small numbers by construction (the earlier rounds' path is shared)
  win           share of rounds with E_truth(x) < E_truth(ref)

Variants evaluated from the stored per-candidate arrays (no new runs):
  rule 'plan'   select the candidate by the planned error (benchmark rule)
  rule 'exec'   select by the executed (constant-speed) error vs. the round target -- computable online,
                no ground truth involved
  portfolio     'unet630+rays', 'tsp+rays', 'unet630+tsp': the better of two swarms run side by side
                (same refiner; costs both inits and both refinements)

Geometric means with 95 % bootstrap intervals over missions (clusters: source, kernel, shape, variant).

Output (results/round_target_study/analysis/): summary.csv (every init x refiner x rule x checkpoint x
group), summary_k.csv (selected checkpoints with CIs), report.md, fig_exec_ratio_by_group.png,
fig_truth_by_group.png, fig_anytime_wallclock.png, fig_diversity.png.

    python analyze_round_target_study.py
    python analyze_round_target_study.py --out_root /tmp/x --task_dir results/round_target_study   # smoke
"""
import argparse
import glob
import os
import sqlite3

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

from classify_round_targets import GROUP_COLOR, GROUP_LABEL, GROUPS, GroupClassifier   # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(_here, 'results', 'round_target_study')
TEXT, MUTED = '#1A1A2E', '#555'
PORTFOLIOS = (('unet630', 'rays'), ('tsp', 'rays'), ('unet630', 'tsp'))
INIT_COLOR = {'rays': '#1565C0', 'unet630': '#00C853', 'dit630': '#7b61ff', 'tsp': '#f47230', 'mix': '#00b894',
              'old500': '#b9bcc4', 'selfsup': '#f2a600', 'unet630+rays': '#1A1A2E', 'tsp+rays': '#8d6e63',
              'unet630+tsp': '#e91e63'}
KEY_K = (0, 25, 500)
N_BOOT = 1000


def style(ax):
    ax.set_facecolor('white')
    ax.grid(alpha=0.2)
    for s in ax.spines.values():
        s.set_color('#ccc')
    ax.tick_params(colors=MUTED, labelsize=8)


def blob(b, shape=None, dtype=np.float32):
    a = np.frombuffer(b, dtype=dtype)
    return a if shape is None else a.reshape(shape)


# ===========================================================================
# Loading
# ===========================================================================

def load(task_dir, out_root, clf):
    tasks, rows = [], []
    for tpath in sorted(glob.glob(os.path.join(task_dir, 'tasks_*__*.db'))):
        stem = os.path.basename(tpath)[len('tasks_'):-3]
        source, host = stem.split('__')
        outs = sorted(glob.glob(os.path.join(out_root, stem, 'out_*.db')))
        if not outs:
            continue
        tc = sqlite3.connect(f'file:{tpath}?mode=ro', uri=True)
        t = pd.read_sql('SELECT task_id, kernel, shape, variant, round, kappa, n_prev, E_truth_prev, E_truth_stored, '
                        'n_sig, m_out, extent, width, elong, wrap, dist, area, entropy FROM tasks', tc)
        tc.close()
        t['source'], t['host'] = source, host
        t['group'] = clf.predict(t)
        tasks.append(t)
        for op in outs:
            c = sqlite3.connect(f'file:{op}?mode=ro', uri=True)
            t_init = {(i, n): ti for i, n, ti in c.execute('SELECT task_id, init, t_init FROM inits')}
            for tid, init, ref, n_init, n_iters, t_ref, ck, ep, ex, et, sw, sl, kb in c.execute(
                    'SELECT task_id, init, refiner, n_init, n_iters, t_refine, ck, E_plan, E_exec, E_truth, '
                    'swept06, seg_len, kbar FROM study'):
                ck = blob(ck, dtype=np.int32)
                K = len(ck)
                rows.append(dict(source=source, task_id=tid, init=init, refiner=ref, n_iters=n_iters, ck=ck,
                                 t_init=t_init.get((tid, init), np.nan), t_refine=t_ref,
                                 E_plan=blob(ep, (K, n_init)), E_exec=blob(ex, (K, n_init)),
                                 E_truth=blob(et, (K, n_init)), swept06=blob(sw, (K, n_init)),
                                 seg_len=blob(sl, (K, n_init)), kbar=blob(kb)))
            c.close()
    if not rows:
        raise SystemExit(f'no study output under {out_root}')
    return pd.concat(tasks, ignore_index=True), rows


def add_portfolios(rows):
    """The better of two swarms of the same refiner: candidates concatenated, times added."""
    by = {(r['source'], r['task_id'], r['init'], r['refiner']): r for r in rows}
    out = []
    for (src, tid, init, ref), r in by.items():
        for a, b in PORTFOLIOS:
            if init != a or (src, tid, b, ref) not in by:
                continue
            q = by[(src, tid, b, ref)]
            if not np.array_equal(r['ck'], q['ck']):
                continue
            p = dict(r, init=f'{a}+{b}', t_init=r['t_init'] + q['t_init'], t_refine=r['t_refine'] + q['t_refine'],
                     kbar=np.full_like(r['kbar'], np.nan))
            for m in ('E_plan', 'E_exec', 'E_truth', 'swept06', 'seg_len'):
                p[m] = np.concatenate([r[m], q[m]], axis=1)
            out.append(p)
    return rows + out


def long_table(rows):
    """One row per (task, init, refiner, rule, checkpoint) with the selected candidate's metrics."""
    recs = []
    for r in rows:
        ck, n_it = r['ck'], max(int(r['n_iters']), 1)
        for rule, crit in (('plan', r['E_plan']), ('exec', r['E_exec'])):
            sel = np.argmin(crit, axis=1)
            j = np.arange(len(ck))
            for jj, k in enumerate(ck):
                recs.append((r['source'], r['task_id'], r['init'], r['refiner'], rule, int(k),
                             float(r['E_plan'][jj, sel[jj]]), float(r['E_exec'][jj, sel[jj]]),
                             float(r['E_truth'][jj, sel[jj]]), float(r['swept06'][jj, sel[jj]]),
                             float(r['seg_len'][jj, sel[jj]]), float(r['kbar'][jj]),
                             float(r['t_init'] + k * r['t_refine'] / n_it)))
            del j
    return pd.DataFrame(recs, columns=['source', 'task_id', 'init', 'refiner', 'rule', 'k', 'E_plan', 'E_exec',
                                       'E_truth', 'swept06', 'seg_len', 'kbar', 't_wall'])


# ===========================================================================
# Statistics
# ===========================================================================

def boot_gm(logr, clusters, n=N_BOOT, seed=0):
    """Geometric mean of exp(logr) with a cluster-bootstrap 95 % interval."""
    logr = np.asarray(logr, float)
    ok = np.isfinite(logr)
    logr, clusters = logr[ok], np.asarray(clusters)[ok]
    if len(logr) == 0:
        return np.nan, np.nan, np.nan
    u, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=logr, minlength=len(u))
    cnts = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), size=(n, len(u)))
    bs = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.exp(logr.mean())), float(np.exp(np.percentile(bs, 2.5))), float(np.exp(np.percentile(bs, 97.5)))


def compare(d, ref_key):
    """Paired comparison of every configuration with the reference (rays/b1/plan at its last checkpoint)."""
    init0, ref0, rule0 = ref_key
    last = d[(d.init == init0) & (d.refiner == ref0) & (d.rule == rule0)]
    last = last[last.k == last.k.max()][['source', 'task_id', 'E_exec', 'E_truth', 'swept06', 'seg_len']]
    last = last.rename(columns={c: f'{c}_ref' for c in ('E_exec', 'E_truth', 'swept06', 'seg_len')})
    m = d.merge(last, on=['source', 'task_id'])
    m['lr_exec'] = np.log(m.E_exec_ref.clip(lower=1e-9) / m.E_exec.clip(lower=1e-9))
    m['lr_truth'] = np.log(m.E_truth_ref.clip(lower=1e-9) / m.E_truth.clip(lower=1e-9))
    m['win'] = (m.E_truth < m.E_truth_ref).astype(float)
    return m


def summarise(m, by, with_ci=False):
    out = []
    for key, g in m.groupby(by, observed=True):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row.update(n=len(g), exec_ratio=float(np.exp(g.lr_exec.mean())),
                   truth_diff=float(1 - np.exp(-g.lr_truth.mean())), win=float(g.win.mean()),
                   seg_len=float(g.seg_len.mean()), t_wall=float(g.t_wall.median()), kbar=float(g.kbar.mean()))
        if with_ci:
            gm, lo, hi = boot_gm(g.lr_exec, g.mission)
            row.update(exec_lo=lo, exec_hi=hi)
            gm, lo, hi = boot_gm(g.lr_truth, g.mission)
            row.update(truth_lo=1 - 1 / lo if lo == lo else np.nan, truth_hi=1 - 1 / hi if hi == hi else np.nan)
        out.append(row)
    return pd.DataFrame(out)


# ===========================================================================
# Figures
# ===========================================================================

def fig_by_group(s, metric, ylabel, title, path, refiner='b1', rule='plan', inits=None, log=True):
    groups = [g for g in GROUPS if (s.group == g).any()]
    if not groups:
        return
    inits = inits or [i for i in INIT_COLOR if (s.init == i).any()]
    fig, axes = plt.subplots(1, len(groups), figsize=(3.3 * len(groups), 3.2), squeeze=False, sharey=True,
                             facecolor='white')
    for ax, g in zip(axes[0], groups):
        style(ax)
        for init in inits:
            d = s[(s.group == g) & (s.init == init) & (s.refiner == refiner) & (s.rule == rule)].sort_values('k')
            if d.empty:
                continue
            x = d.k.clip(lower=1)
            ax.plot(x, d[metric], '-o', ms=2.5, lw=1.6, color=INIT_COLOR.get(init, MUTED), label=init)
        ax.axhline(1.0 if metric == 'exec_ratio' else 0.0, color='#999', lw=0.8, ls='--')
        ax.set_xscale('log')
        if log and metric == 'exec_ratio':
            ax.set_yscale('log')
        n = int(s[(s.group == g) & (s.init == 'rays') & (s.refiner == refiner) & (s.rule == rule)].n.max()
                if len(s[(s.group == g)]) else 0)
        ax.set_title(f'{GROUP_LABEL[g]}\n(n = {n} rounds)', fontsize=8.5, color=TEXT)
        ax.set_xlabel('solver iterations (0 plotted at 1)', fontsize=8, color=MUTED)
    axes[0, 0].set_ylabel(ylabel, fontsize=8.5, color=MUTED)
    axes[0, -1].legend(fontsize=7, frameon=False, loc='best')
    fig.suptitle(title, fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def fig_anytime(m, path, refiner='b1', rule='plan'):
    """Executed-error ratio vs. wall-clock seconds (init + iterations), pooled over groups G0 and G3/G4."""
    panels = [('G0', ('G0',)), ('G1 / G2', ('G1', 'G2')), ('G3 / G4', ('G3', 'G4'))]
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 3.2), squeeze=False, sharey=True, facecolor='white')
    for ax, (name, gs) in zip(axes[0], panels):
        style(ax)
        for init in INIT_COLOR:
            d = m[(m.group.isin(gs)) & (m.init == init) & (m.refiner == refiner) & (m.rule == rule)]
            if d.empty:
                continue
            s = d.groupby('k').agg(t=('t_wall', 'median'), r=('lr_exec', 'mean')).reset_index()
            ax.plot(s.t.clip(lower=1e-3), np.exp(s.r), '-o', ms=2.5, lw=1.6, color=INIT_COLOR[init], label=init)
        ax.axhline(1.0, color='#999', lw=0.8, ls='--')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(name, fontsize=9, color=TEXT)
        ax.set_xlabel('median wall-clock per round [s] (init + refinement)', fontsize=8, color=MUTED)
    axes[0, 0].set_ylabel('E_exec(rays/b1, last it) / E_exec(x)', fontsize=8, color=MUTED)
    axes[0, -1].legend(fontsize=7, frameon=False)
    fig.suptitle(f'Anytime view: executed error vs. compute ({refiner}, selection by {rule})', fontsize=10.5,
                 color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def fig_diversity(m, path):
    d = m[(m.k == 0) & (m.rule == 'plan') & (m.refiner == 'b1') & m.kbar.notna()]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.4), facecolor='white')
    style(ax)
    for init in INIT_COLOR:
        q = d[d.init == init]
        if q.empty:
            continue
        ax.scatter(q.kbar, np.exp(q.lr_exec), s=5, alpha=0.3, color=INIT_COLOR[init], label=init)
    ax.set_yscale('log')
    ax.axhline(1.0, color='#999', lw=0.8, ls='--')
    ax.set_xlabel('mean TSVEC kernel value between the 8 initial candidates (1 = identical)', fontsize=8,
                  color=MUTED)
    ax.set_ylabel('E_exec(rays/b1, last it) / E_exec(init, it 0)', fontsize=8, color=MUTED)
    ax.legend(fontsize=7, frameon=False, markerscale=3)
    ax.set_title('Initial swarm diversity vs. raw executed quality', fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


# ===========================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task_dir', type=str, default=ROOT)
    p.add_argument('--out_root', type=str, default=ROOT, help='Folder holding <source>__<host>/out_*.db.')
    p.add_argument('--out_dir', type=str, default=None, help='Default: <out_root>/analysis.')
    p.add_argument('--ref', type=str, default='rays/b1/plan', help='Reference init/refiner/rule.')
    a = p.parse_args()
    out_dir = a.out_dir or os.path.join(a.out_root, 'analysis')
    os.makedirs(out_dir, exist_ok=True)
    clf = GroupClassifier()
    tasks, rows = load(a.task_dir, a.out_root, clf)
    rows = add_portfolios(rows)
    d = long_table(rows)
    d = d.merge(tasks[['source', 'task_id', 'kernel', 'shape', 'variant', 'round', 'group', 'E_truth_stored',
                       'area', 'entropy']], on=['source', 'task_id'])
    d['mission'] = d.source + '/' + d.kernel + '/' + d['shape'] + '/' + d.variant.astype(str)
    m = compare(d, tuple(a.ref.split('/')))
    print(f'{m.task_id.nunique()} rounds ({len(tasks)} extracted), configurations: '
          f'{sorted(m.init.unique())} x {sorted(m.refiner.unique())}')

    # reproduction of the benchmark (host lintsvec): rays/b1/plan at the last iteration vs. stored E_truth
    rep = m[(m.init == 'rays') & (m.refiner == 'b1') & (m.rule == 'plan') & (m.k == m.k.max())]
    rel = (rep.E_truth / rep.E_truth_stored - 1).abs()
    rep_txt = (f'reproduction (rays/b1 at the last iteration vs. stored benchmark E_truth): median |rel. diff| '
               f'{rel.median():.2e}, 95th pct {rel.quantile(0.95):.2e}, n = {len(rel)}')
    print(rep_txt)

    s_all = summarise(m, ['init', 'refiner', 'rule', 'k', 'group'])
    s_all.to_csv(os.path.join(out_dir, 'summary.csv'), index=False)
    ks = sorted({k for k in KEY_K if k in set(m.k)} | {int(m.k.max())})
    sk = summarise(m[m.k.isin(ks)], ['init', 'refiner', 'rule', 'k', 'group'], with_ci=True)
    sk_all = summarise(m[m.k.isin(ks)].assign(group='all'), ['init', 'refiner', 'rule', 'k', 'group'], with_ci=True)
    sk = pd.concat([sk, sk_all], ignore_index=True)
    sk.to_csv(os.path.join(out_dir, 'summary_k.csv'), index=False)
    sr = summarise(m[m.k == m.k.max()], ['init', 'refiner', 'rule', 'round'])
    sr.to_csv(os.path.join(out_dir, 'summary_by_round.csv'), index=False)

    for ref in sorted(m.refiner.unique()):
        fig_by_group(s_all, 'exec_ratio', 'E_exec(rays/b1, last it) / E_exec(x)  (> 1: x better)',
                     f'Executed error vs. the round target, per target group (refiner {ref}, selection by plan)',
                     os.path.join(out_dir, f'fig_exec_ratio_by_group_{ref}.png'), refiner=ref)
        fig_by_group(s_all, 'truth_diff', '1 - E_truth(x) / E_truth(rays/b1, last it)  (> 0: x better)',
                     f'Counterfactual mission error after the round, per target group (refiner {ref})',
                     os.path.join(out_dir, f'fig_truth_by_group_{ref}.png'), refiner=ref, log=False)
    fig_anytime(m, os.path.join(out_dir, 'fig_anytime_wallclock.png'))
    fig_diversity(m, os.path.join(out_dir, 'fig_diversity.png'))

    kmax = int(m.k.max())
    view = sk[(sk.k.isin([0, kmax])) & (sk.rule == 'plan')].sort_values(['group', 'k', 'refiner', 'init'])
    with open(os.path.join(out_dir, 'report.md'), 'w') as f:
        f.write('# Counterfactual round study\n\n')
        f.write(f'{m.task_id.nunique()} planning rounds, reference {a.ref} at iteration {kmax}.\n\n{rep_txt}\n\n')
        f.write('Rounds per target group: ' + ', '.join(f'{g} {int((tasks.group == g).sum())}' for g in GROUPS)
                + '\n\n')
        cols = ['group', 'k', 'refiner', 'init', 'n', 'exec_ratio', 'exec_lo', 'exec_hi', 'truth_diff', 'truth_lo',
                'truth_hi', 'win', 'seg_len', 't_wall']
        f.write('## Selection by the planned error, iteration 0 and last\n\n')
        f.write(view[cols].round(4).to_markdown(index=False) + '\n\n')
        ex = sk[(sk.k == kmax) & (sk.group == 'all')].sort_values(['refiner', 'init', 'rule'])
        f.write('## Selection rule plan vs. exec (all groups, last iteration)\n\n')
        f.write(ex[cols[2:] + ['rule']].round(4).to_markdown(index=False) + '\n')
    print(view[['group', 'k', 'refiner', 'init', 'n', 'exec_ratio', 'exec_lo', 'exec_hi', 'truth_diff', 'win']]
          .round(3).to_string(index=False))
    print(f'\nwritten to {os.path.relpath(out_dir, _here)}/')


if __name__ == '__main__':
    main()
