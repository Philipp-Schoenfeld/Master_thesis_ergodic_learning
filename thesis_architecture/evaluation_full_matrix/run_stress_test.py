#!/usr/bin/env python3
r"""
run_stress_test.py
==================
Stress test of the learned initialisation on the systematic target families of `stress_shapes.py`
(islands, far, imbalance, thin, strokes, rings, multiscale; three difficulty levels each). Known
target density throughout. Two levels of evidence:

  mission   the 5-round coverage mission (coverage debt, same path budget per round for every
            method) -- computed by `run_exploration_comparison.py` itself on the stress DB:
              python run_exploration_comparison.py --truth_db stress_shapes/stress_shapes.db \
                  --split stress --condition ground_truth --kernels rbf --tag stress_<tag> ...
            (see `run_job_stress_test.bash`); this script only analyses that DB.
  plan      SOLVER level: one plan from the start (0.5, 0.5) against the known target (= round 0
            of the mission, no debt yet). Every iterative method (network init + TSVEC-SVGD,
            straight rays + TSVEC-SVGD, straight rays + Adam-SVGD) runs `--trace_iters` iterations
            with `--n_init` candidates, the best candidate's ergodic error against the target is
            recorded at ~30 log-spaced iteration counts ("anytime" curve). The model-free
            baselines (smc, tsp_fill, cgreedy, linray) give one plan each. This is the literature's
            question: does a straight-line initialisation get stuck (local minima of the spectral
            objective, distant regions not attracted), and how far ahead does the prior start?
  analysis  tables and figures per family and difficulty level (from whatever is stored), incl.
            per-island coverage: islands reached (>= 50 % of an island's mass within the sensor
            radius 0.06), worst island coverage, and the total variation between the path's time
            share per island and the island's mass share (ergodic allocation across islands).

    python run_stress_test.py --parts plan --smoke                 # mechanics, 2 shapes
    python run_stress_test.py --parts plan --walk_len 4.0          # all stress shapes (GPU)
    python run_stress_test.py --parts plan --tag L40_solver \
        --methods lintsvec_b100,unet630_b100,dit630_b100,unet630_adam,dit630_adam   # solver variants (opt-in)
    python run_stress_test.py --parts plan --tag L40_solver_gn \
        --methods selfsup,selfsup_b10,selfsup_gn,unet630_b10,unet630_gn,dit630_gn,lintsvec_gn   # 2026-12-10
    python run_stress_test.py --parts plan --tag L40_unroll630 \
        --methods unroll630,unroll630_b10,unroll630_b100,unroll630_adam,unroll630_gn   # 2026-12-12
    python run_stress_test.py --parts plan --tag L40_selfsup_v2_fix --selfsup_ckpt <ckpt> \
        --methods selfsup,selfsup_b10,selfsup_b100,selfsup_adam,selfsup_gn             # 2026-12-12
    python run_stress_test.py --parts analysis --mission_db plots/exploration_comparison_stress_L40/exploration_comparison_stress_L40.db

Output: `results/stress_test_<tag>/` (plans.db, CSV tables, figures). Resumable.
"""
import argparse
import os
import sqlite3
import time
import types

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

import run_exploration_comparison as rec                                    # noqa: E402
import run_svgd_convergence as rsc                                          # noqa: E402
import stress_shapes as ss                                                  # noqa: E402
import svgd_inference as svi                                                # noqa: E402
from svgd_batched import BatchedTsvecSvgdTorch                              # noqa: E402
from common.acquisition import kappa_schedule                               # noqa: E402
from common.data import load_truth                                          # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
PLAN_ITER_METHODS = ('unet630', 'dit630', 'lintsvec', 'linadam')
#: opt-in iterative methods (2026-12-08, `svgd_inference.py`): not in the default `--methods`
PLAN_ITER_METHODS_OPT = ('unet630_isvgd', 'dit630_isvgd')
#: opt-in solver variants (2026-12-09): the same initialisation with another refiner, to tell the
#: initialisation's and the solver's share of the plateaus apart. method -> (initialisation method,
#: refiner): 'adam' = the reference Adam-SVGD of `linadam` (beta 100, whole-trajectory kernel),
#: 'tsvec_b100' = TSVEC-SVGD as usual but at temperature beta = TSVEC_BETA_COLD instead of 1
PLAN_SOLVER_VARIANTS = {'unet630_adam': ('unet630', 'adam'), 'dit630_adam': ('dit630', 'adam'),
                        'lintsvec_b100': ('lintsvec', 'tsvec_b100'), 'unet630_b100': ('unet630', 'tsvec_b100'),
                        'dit630_b100': ('dit630', 'tsvec_b100')}
#: opt-in (2026-12-10, results/svgd_variants): beta 10 and TSVEC without swarm coupling ('gn': every
#: candidate takes the damped Gauss-Newton step alone), plus the self-supervised generator with its
#: usual refiner ('selfsup', TSVEC beta 1) and `--selfsup_ckpt` for a newly trained one.
for _init in ('unet630', 'dit630', 'lintsvec', 'selfsup', 'unroll630'):
    PLAN_SOLVER_VARIANTS[f'{_init}_b10'] = (_init, 'tsvec_b10')
    PLAN_SOLVER_VARIANTS[f'{_init}_gn'] = (_init, 'tsvec_gn')
PLAN_SOLVER_VARIANTS.update({'selfsup': ('selfsup', None), 'selfsup_b100': ('selfsup', 'tsvec_b100'),
                             'selfsup_adam': ('selfsup', 'adam')})
#: opt-in (2026-12-12): the unroll-trained U-Net (`unroll630`, transfer/ checkpoint with
#: '_UNROLL-s' in its name) with every refiner, to pair it with unet630's rows in L40 / L40_solver /
#: L40_solver_gn (same seeds)
PLAN_SOLVER_VARIANTS.update({'unroll630': ('unroll630', None), 'unroll630_b100': ('unroll630', 'tsvec_b100'),
                             'unroll630_adam': ('unroll630', 'adam')})
TSVEC_BETA_COLD = 100.0
TSVEC_BETA_MILD = 10.0
#: refiner name -> (beta, kernel) of `BatchedTsvecSvgdTorch`
TSVEC_REFINERS = {'tsvec_b100': (TSVEC_BETA_COLD, 'fixed'), 'tsvec_b10': (TSVEC_BETA_MILD, 'fixed'),
                  'tsvec_gn': (1.0, 'none')}
PLAN_PATH_METHODS = ('smc', 'tsp_fill', 'cgreedy', 'linray')
NETS = set(rec.NETWORK_METHODS)
SENSOR_RADIUS = 0.06
TEXT, MUTED = '#1A1A2E', '#555'

PLAN_SCHEMA = """
CREATE TABLE IF NOT EXISTS plans (
    shape TEXT NOT NULL, method TEXT NOT NULL, variant INTEGER NOT NULL, seed INTEGER,
    n_init INTEGER, n_iters INTEGER, walk_len REAL, E_truth REAL, E_init_best REAL, E_ref_best REAL,
    path_len REAL, seconds REAL, iters BLOB, conv BLOB, conv_exec BLOB, segment BLOB,
    PRIMARY KEY (shape, method, variant));
"""


def trace_iters(n_iters, n_points=30):
    its = np.unique(np.round(np.geomspace(1, n_iters, n_points - 1)).astype(int))
    return np.concatenate([[0], its]).astype(int)


def plan_cfg(a, method):
    """Argument namespace of `rec.run_one` for one plan (round 0 of a known-target mission)."""
    iterative = method in PLAN_ITER_METHODS + PLAN_ITER_METHODS_OPT + tuple(PLAN_SOLVER_VARIANTS)
    return types.SimpleNamespace(
        isvgd_t_start=getattr(a, 'isvgd_t_start', None), isvgd_steps=getattr(a, 'isvgd_steps', None),
        isvgd_tau=getattr(a, 'isvgd_tau', None), isvgd_weight=getattr(a, 'isvgd_weight', None),
        isvgd_mode=getattr(a, 'isvgd_mode', None),
        n_rounds=1, n_init=a.n_init, n_iters=a.trace_iters if iterative else 0,
        conv_iters=trace_iters(a.trace_iters) if iterative else None, conv_executed=True,
        walk_len=a.walk_len, seg_budget=a.walk_len, condition='ground_truth', ak_fit_iters=200,
        tsp_points=12, tsp_min_dist=0.10, tsp_source='phi', gp_goal_source='phi', obst=None,
        selfsup_ckpt=getattr(a, 'selfsup_ckpt', None))


# ===========================================================================
# plan
# ===========================================================================

def part_plan(a, device):
    names, truths = load_truth(labels=a.shape_names, n=a.n_shapes or 10_000, split=ss.SPLIT,
                               resolution=rsc.TRUTH_RES, device=device, db_path=a.truth_db)
    names = list(names)
    os.makedirs(a.out_dir, exist_ok=True)
    db = sqlite3.connect(os.path.join(a.out_dir, 'plans.db'))
    db.executescript(PLAN_SCHEMA)
    if set(a.methods) & set(svi.ISVGD_METHODS):
        # opt-in (2026-12-08): settings of the SVGD during inference, kept with the plans
        db.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)')
        for k, v in svi.isvgd_params(a).items():
            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (f'isvgd_{k}', str(v)))
        db.commit()
    if set(a.methods) & set(PLAN_SOLVER_VARIANTS):
        # opt-in (2026-12-09): refiner settings of the solver variants, kept with the plans
        db.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)')
        for k, v in dict(tsvec_beta_cold=TSVEC_BETA_COLD, adam_beta=rec.ADAM_BETA, adam_lr=rec.ADAM_LR,
                         adam_k=rec.ADAM_K, tsvec_beta_mild=TSVEC_BETA_MILD, tsvec_gn_kernel='none',
                         selfsup_ckpt=getattr(a, 'selfsup_ckpt', None) or 'default').items():
            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (k, str(v)))
        if any(PLAN_SOLVER_VARIANTS.get(m, (None,))[0] == 'unroll630' for m in a.methods):
            # opt-in (2026-12-12): which transfer/ checkpoint the 'unroll630' pattern resolved to
            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',
                       ('unroll630_ckpt', os.path.basename(rec.ov.find_checkpoint('unroll630'))))
        db.commit()
    ctx = rec.make_context(device)
    tsvec_refiners = {}
    kappas = [kappa_schedule(0, 1, 1.0, 0.05)]
    t_start = time.time()
    for method in a.methods:
        done = {(r[0], r[1]) for r in db.execute('SELECT shape, variant FROM plans WHERE method=?', (method,))}
        todo = [(i, n, v) for v in range(a.n_variants) for i, n in enumerate(names) if (n, v) not in done]
        print(f'\n=== plan {method}: {len(todo)} plans to compute ===')
        if not todo:
            continue
        cfg = plan_cfg(a, method)
        run_m, solver = PLAN_SOLVER_VARIANTS.get(method, (method, None))
        planner = rec.build_planner(run_m, cfg, device)
        if solver == 'adam':
            bs = ctx.bs_adam
        elif solver in TSVEC_REFINERS:
            if solver not in tsvec_refiners:
                beta, kernel = TSVEC_REFINERS[solver]
                tsvec_refiners[solver] = BatchedTsvecSvgdTorch(ctx.B_np, device, beta=beta, kernel=kernel)
            bs = tsvec_refiners[solver]
        else:
            bs = ctx.refiner_for(method)
        for i, n, v in todo:
            if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
                print('  time budget reached, stopping cleanly (resume later)')
                return
            seed = i * 100 + v + a.seed_offset
            res = rec.run_one(run_m, 'rbf', n, truths[i].detach().cpu(), planner, bs, ctx.B32, ctx.ee,
                              ctx.base_args, cfg, kappas, device, seed)
            row = res['rows'][0]
            conv, conv_exec = res['convs'][0], res['convs_exec'][0]
            db.execute('INSERT OR REPLACE INTO plans VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                       (n, method, v, seed, cfg.n_init, cfg.n_iters, cfg.walk_len, row['E_truth'],
                        rec._f(row.get('E_init_best')), rec._f(row.get('E_ref_best')), row['path_len'],
                        res['seconds'],
                        None if cfg.conv_iters is None else rec.to_blob(cfg.conv_iters, np.int32),
                        None if conv is None else rec.to_blob(conv, np.float32),
                        None if conv_exec is None else rec.to_blob(conv_exec, np.float32),
                        rec.to_blob(res['segments'][0], np.float32)))
            db.commit()
            extra = ('' if conv is None else f'  E_best planned {conv[0].min():.2f} -> {conv[-1].min():.2f}, '
                     f'executed {conv_exec[0].min():.2f} -> {conv_exec[-1].min():.2f}')
            print(f'  [{method}] {n} v{v}: {res["seconds"]:.1f}s  E_truth={row["E_truth"]:.3f}{extra}')
        del planner
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
    db.close()


# ===========================================================================
# analysis
# ===========================================================================

class IslandScorer:
    """Per-island coverage of a path for the stress shapes (grids indexed [y, x])."""

    def __init__(self, meta, res=rsc.TRUTH_RES):
        self.meta, self.res = meta, res
        g = torch.linspace(0, 1, res, dtype=torch.float64)
        yy, xx = torch.meshgrid(g, g, indexing='ij')
        self.cells = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
        self._grids = {}

    def grids(self, shape):
        if shape not in self._grids:
            m = self.meta[shape]
            self._grids[shape] = torch.as_tensor(
                ss.island_grids(m['shape_def'], m['islands'], self.res)).reshape(len(m['islands']), -1)
        return self._grids[shape]

    def __call__(self, shape, path):
        g = self.grids(shape)                                         # (I, R*R)
        p = torch.as_tensor(np.array(path, dtype=np.float64))
        d = torch.cdist(self.cells, p).min(dim=1).values
        cov = ((d <= SENSOR_RADIUS).double() * g).sum(1) / g.sum(1)   # (I,)
        # time share: path points inside an island's support (>= 5 % of its own peak)
        idx = (p.clamp(0, 1) * (self.res - 1)).round().long()
        flat = idx[:, 1] * self.res + idx[:, 0]
        on = (g[:, flat] >= 0.05 * g.max(dim=1, keepdim=True).values)  # (I, T)
        t = on.double().mean(dim=1)
        mass = g.sum(1) / g.sum()
        tv = (0.5 * (t / t.sum() - mass).abs().sum()).item() if t.sum() > 0 and len(mass) > 1 else float('nan')
        return dict(islands_reached=float((cov >= 0.5).double().mean()), island_min_cov=float(cov.min()),
                    island_tv=tv, n_islands=int(len(mass)))


def load_mission(path, scorer, kernel=None):
    """Final-round metrics + per-island coverage of every mission of a comparison DB (opt-in
    `kernel`: only the missions with that belief kernel, for active-sensing DBs with RBF + AK)."""
    import pandas as pd
    c = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    q = 'SELECT id, shape, method, variant, n_iters, n_init FROM runs'
    runs = pd.read_sql_query(q + (' WHERE kernel=?' if kernel else ''), c, params=(kernel,) if kernel else None)
    rows = []
    for r in runs.itertuples():
        recs = c.execute('SELECT round, E_truth, swept06, cov, out_gt_frac, in_hi50_frac, path_len, t_round, '
                         'segment FROM rounds WHERE run_id=? ORDER BY round', (r.id,)).fetchall()
        if not recs or r.shape not in scorer.meta:
            continue
        path = np.concatenate([np.frombuffer(x[-1], dtype=np.float32).reshape(-1, 2) for x in recs])
        last = recs[-1]
        rows.append(dict(shape=r.shape, method=r.method, variant=r.variant, E_truth=last[1],
                         E_auc=float(np.mean([x[1] for x in recs])), swept06=last[2], cov=last[3],
                         out_gt_frac=last[4], in_hi50_frac=last[5], path_len=last[6],
                         t_mission=float(np.nansum([x[7] if x[7] is not None else np.nan for x in recs])),
                         **scorer(r.shape, path)))
    c.close()
    return add_meta(pd.DataFrame(rows), scorer.meta)


def load_plans(path, scorer):
    import pandas as pd
    c = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    rows = []
    for (shape, method, variant, E_truth, E_init, E_ref, plen, sec, its, conv, conv_ex, seg) in c.execute(
            'SELECT shape, method, variant, E_truth, E_init_best, E_ref_best, path_len, seconds, iters, conv, '
            'conv_exec, segment FROM plans'):
        if shape not in scorer.meta:
            continue
        d = dict(shape=shape, method=method, variant=variant, E_truth=E_truth, E_init_best=E_init,
                 E_ref_best=E_ref, path_len=plen, seconds=sec,
                 **scorer(shape, np.frombuffer(seg, dtype=np.float32).reshape(-1, 2)))
        if conv is not None:
            it = np.frombuffer(its, dtype=np.int32)
            cv = np.frombuffer(conv, dtype=np.float32).reshape(len(it), -1)
            ce = np.frombuffer(conv_ex, dtype=np.float32).reshape(len(it), -1)
            # planned objective of the best candidate; executed (constant speed) error of the candidate
            # the pipeline would select (lowest planned error); executed error of the best candidate
            d['iters'], d['curve'] = it, cv.min(axis=1)
            d['curve_exec'] = ce[np.arange(len(it)), cv.argmin(axis=1)]
            d['curve_exec_best'] = ce.min(axis=1)
        rows.append(d)
    c.close()
    return add_meta(pd.DataFrame(rows), scorer.meta)


def add_meta(df, meta):
    if df.empty:
        return df
    df['family'] = df['shape'].map(lambda s: meta[s]['family'])
    df['level'] = df['shape'].map(lambda s: meta[s]['value'])
    return df


def paired(df, a, b, metric, n_boot=2000, seed=0):
    pa = df[df.method == a].set_index(['shape', 'variant'])[metric]
    pb = df[df.method == b].set_index(['shape', 'variant'])[metric]
    diff = (pa - pb).dropna()
    if diff.empty:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, share=np.nan)
    per = diff.groupby(level='shape').mean().to_numpy()
    rng = np.random.default_rng(seed)
    boots = [rng.choice(per, len(per)).mean() for _ in range(n_boot)]
    return dict(n=len(per), mean=float(diff.mean()), lo=float(np.percentile(boots, 2.5)),
                hi=float(np.percentile(boots, 97.5)), share=float((diff < 0).mean()))


def compare_cells(df, tag, out_dir, refs=('smc', 'lintsvec_full', 'tsp_fill', 'lintsvec')):
    """Best network (fixed over the whole stress set) vs. the best non-network method per cell and
    vs. fixed references, per family x level and per family pooled."""
    import pandas as pd
    nets = [m for m in df.method.unique() if m in NETS]
    base = [m for m in df.method.unique() if m not in NETS]
    if not nets or not base:
        return pd.DataFrame()
    overall = df.groupby('method')['E_truth'].mean()
    best_net = overall[nets].idxmin()
    rows = []
    cells = [(f, lv, df[(df.family == f) & (df.level == lv)]) for f in ss.ALL_FAMILIES
             for lv in sorted(df[df.family == f].level.unique())]
    cells += [(f, 'all', df[df.family == f]) for f in ss.ALL_FAMILIES]
    for fam, lv, sub in cells:
        if sub.empty:
            continue
        means = sub.groupby('method')['E_truth'].mean()
        bb = means[[m for m in base if m in means]].idxmin()
        for ref in (bb,) + tuple(r for r in refs if r in means and r != bb):
            p = paired(sub, best_net, ref, 'E_truth')
            rows.append(dict(level_of=tag, family=fam, level=lv, net=best_net, net_E=means[best_net],
                             ref=ref, ref_is_best_base=ref == bb, ref_E=means[ref],
                             rel_improvement=(means[ref] - means[best_net]) / means[ref],
                             diff=p['mean'], ci_lo=p['lo'], ci_hi=p['hi'], net_wins=p['share'],
                             n_shapes=p['n']))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, f'{tag}_net_vs_baselines.csv'), index=False)
    return out


def style(ax):
    ax.grid(alpha=0.2)
    for sp in ax.spines.values():
        sp.set_color('#ccc')
    ax.tick_params(colors=MUTED, labelsize=8)


def fig_levels(df, metric, ylabel, out, title, log=True):
    """E (or another metric) vs. difficulty level, one panel per family, one line per method."""
    fams = [f for f in ss.ALL_FAMILIES if f in set(df.family)]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), facecolor='white')
    axes = axes.ravel()
    methods = sorted(df.method.unique(), key=lambda m: (m not in NETS, m))
    for ax, fam in zip(axes, fams):
        lvl, values, fmt = ss.ALL_FAMILIES[fam]
        sub = df[df.family == fam]
        x = np.arange(len(values))
        for m in methods:
            s = sub[sub.method == m].groupby('level')[metric].agg(['mean', 'sem'])
            s = s.reindex([float(v) for v in values])
            net = m in NETS
            ax.errorbar(x, s['mean'], yerr=s['sem'], color=rec.METHOD_COLOR.get(m, '#999'),
                        lw=2.4 if net else 1.3, ms=5 if net else 3.5, marker='o', capsize=2,
                        alpha=0.95 if net else 0.75, label=rec.METHOD_LABEL.get(m, m), zorder=3 if net else 2)
        ax.set_xticks(x)
        ax.set_xticklabels([fmt.format(int(v) if lvl in ('k', 'n', 'b') else v) for v in values], fontsize=8)
        ax.set_title(fam, fontsize=10, color=TEXT)
        if log:
            ax.set_yscale('log')
        ax.set_ylabel(ylabel, fontsize=8, color=TEXT)
        style(ax)
    for ax in axes[len(fams):]:
        ax.axis('off')
    h, lab = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, lab, loc='center', fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=120, facecolor='white')
    plt.close(fig)


def fig_traces(pl, out, title, col='curve', ylabel='ergodic error of the best candidate'):
    """Median best-candidate error vs. SVGD iterations per family (iterative methods), the
    model-free single plans as horizontal lines."""
    fams = [f for f in ss.ALL_FAMILIES if f in set(pl.family)]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), facecolor='white')
    axes = axes.ravel()
    for ax, fam in zip(axes, fams):
        sub = pl[pl.family == fam]
        for m in sorted(sub.method.unique(), key=lambda m: (m not in NETS, m)):
            sm = sub[sub.method == m]
            col = rec.METHOD_COLOR.get(m, '#999')
            if col in sm and sm[col].notna().any():
                cur = np.stack([c for c in sm[col] if isinstance(c, np.ndarray)])
                its = sm['iters'].dropna().iloc[0]
                x = np.maximum(its, 0.7)                    # iteration 0 drawn at 0.7 on the log axis
                ax.plot(x, np.median(cur, axis=0), color=col, lw=2.4 if m in NETS else 1.6,
                        label=rec.METHOD_LABEL.get(m, m))
                ax.fill_between(x, np.percentile(cur, 25, axis=0), np.percentile(cur, 75, axis=0),
                                color=col, alpha=0.12, lw=0)
            else:
                ax.axhline(sm['E_truth'].median(), color=col, lw=1.3, ls='--', label=rec.METHOD_LABEL.get(m, m))
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(fam, fontsize=10, color=TEXT)
        ax.set_xlabel('SVGD iterations (0 drawn at 0.7)', fontsize=8, color=TEXT)
        ax.set_ylabel(ylabel, fontsize=8, color=TEXT)
        style(ax)
    for ax in axes[len(fams):]:
        ax.axis('off')
    h, lab = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, lab, loc='center', fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=120, facecolor='white')
    plt.close(fig)


def plan_table(pl, out_dir, col='curve', fname='plan_anytime.csv', net='unet630', ref='lintsvec',
               at=(0, 10, 25, 100, 250, 1000)):
    """Per family x level: best-candidate error at fixed iteration counts, iterations the
    straight-ray search needs to reach the network's error WITHOUT refinement, share of shapes
    where it never gets there within the trace."""
    import pandas as pd
    it_pl = pl[pl.method.isin(PLAN_ITER_METHODS)]
    if it_pl.empty:
        return
    rows = []
    for (fam, lv), sub in it_pl.groupby(['family', 'level']):
        d = dict(family=fam, level=lv)
        for m, sm in sub.groupby('method'):
            its = sm['iters'].iloc[0]
            cur = np.stack(list(sm[col]))
            for k in at:
                j = int(np.searchsorted(its, k))
                if j < len(its):
                    d[f'{m}@{its[j]}'] = float(np.median(cur[:, j]))
        n_s, r_s = sub[sub.method == net].set_index(['shape', 'variant']), sub[sub.method == ref].set_index(['shape', 'variant'])
        reach = []
        for key in n_s.index.intersection(r_s.index):
            level = n_s.loc[key, col][0]
            rc, its = r_s.loc[key, col], r_s.loc[key, 'iters']
            idx = np.flatnonzero(rc <= level)
            reach.append(float(its[idx[0]]) if len(idx) else np.nan)
        if reach:
            arr = np.array(reach)
            d[f'{ref}_iters_to_{net}@0_median'] = float(np.nanmedian(arr)) if (~np.isnan(arr)).any() else np.nan
            d[f'{ref}_never_reaches_{net}@0'] = float(np.isnan(arr).mean())
        rows.append(d)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, fname), index=False)


def part_analysis(a):
    import pandas as pd
    pd.set_option('display.width', 220)
    pd.set_option('display.max_columns', 30)
    meta = ss.load_meta(a.truth_db)
    scorer = IslandScorer(meta)
    os.makedirs(a.out_dir, exist_ok=True)
    cols = ['E_truth', 'E_auc', 'swept06', 'islands_reached', 'island_min_cov', 'island_tv', 'out_gt_frac',
            'path_len', 't_mission']
    if a.mission_db and os.path.isfile(a.mission_db):
        ms = load_mission(a.mission_db, scorer, kernel=a.kernel)
        ms.to_csv(os.path.join(a.out_dir, 'mission_runs.csv'), index=False)
        cell = ms.groupby(['family', 'level', 'method'])[cols].mean()
        cell.to_csv(os.path.join(a.out_dir, 'mission_cells.csv'))
        cmp_ = compare_cells(ms, 'mission', a.out_dir)
        print(ms.groupby('method')[cols].mean().sort_values('E_truth').round(3).to_string())
        if not cmp_.empty:
            print(cmp_[cmp_.ref_is_best_base].round(3).to_string(index=False))
        title = a.mission_title or f'Stress test, mission level: known target, 5 rounds, path budget {a.walk_len:g} per round'
        fig_levels(ms, 'E_truth', 'final ergodic error vs. ground truth', os.path.join(a.out_dir, 'mission_E_levels.png'),
                   title)
        fig_levels(ms, 'islands_reached', 'share of islands reached (>= 50 % mass)',
                   os.path.join(a.out_dir, 'mission_islands_levels.png'), title, log=False)
    else:
        print(f'no mission DB ({a.mission_db})')
    plans = os.path.join(a.out_dir, 'plans.db')
    if os.path.isfile(plans):
        pl = load_plans(plans, scorer)
        pl.drop(columns=[c for c in ('iters', 'curve', 'curve_exec', 'curve_exec_best') if c in pl]).to_csv(
            os.path.join(a.out_dir, 'plan_runs.csv'), index=False)
        print(pl.groupby(['family', 'method'])['E_truth'].median().unstack().round(3).to_string())
        plan_table(pl, a.out_dir, 'curve', 'plan_anytime_planned.csv')
        plan_table(pl, a.out_dir, 'curve_exec', 'plan_anytime_executed.csv')
        compare_cells(pl, 'plan', a.out_dir, refs=('smc', 'lintsvec', 'linadam', 'tsp_fill'))
        fig_traces(pl, os.path.join(a.out_dir, 'plan_anytime_planned.png'),
                   f'Single plan, PLANNED objective (B-spline time parametrisation, dwell time counts): best '
                   f'candidate vs. iterations (median, IQR; {a.n_init} candidates, budget {a.walk_len:g})')
        fig_traces(pl, os.path.join(a.out_dir, 'plan_anytime_executed.png'),
                   f'Single plan, AS EXECUTED (constant speed, cut to the budget {a.walk_len:g}): selected '
                   f'candidate vs. iterations (median, IQR); dashed = model-free baselines',
                   col='curve_exec', ylabel='executed ergodic error of the selected candidate')
        fig_levels(pl, 'E_truth', 'ergodic error of the plan', os.path.join(a.out_dir, 'plan_E_levels.png'),
                   'Stress test, single plan: final ergodic error per difficulty level')
    print(f'-> {a.out_dir}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--parts', type=str, default='plan,analysis')
    p.add_argument('--tag', type=str, default=None, help='Output folder suffix (default: L<walk_len>).')
    p.add_argument('--out_dir', type=str, default=None)
    p.add_argument('--truth_db', type=str, default=os.path.join(_here, 'stress_shapes', 'stress_shapes.db'))
    p.add_argument('--mission_db', type=str, default=None, help='Comparison DB of the stress missions.')
    p.add_argument('--kernel', type=str, default=None,
                   help="Opt-in: only the missions with this belief kernel ('rbf' / 'ak'; default: all rows).")
    p.add_argument('--mission_title', type=str, default=None,
                   help='Opt-in: title of the mission figures (default: the known-target wording).')
    p.add_argument('--methods', type=str, default=','.join(PLAN_ITER_METHODS + PLAN_PATH_METHODS))
    p.add_argument('--walk_len', type=float, default=4.0, help='Path budget of the plan (= mission budget per round).')
    p.add_argument('--n_init', type=int, default=8)
    p.add_argument('--trace_iters', type=int, default=1000)
    p.add_argument('--n_variants', type=int, default=2)
    p.add_argument('--seed_offset', type=int, default=0)
    p.add_argument('--n_shapes', type=int, default=None)
    p.add_argument('--shape_names', type=str, default=None)
    p.add_argument('--max_minutes', type=float, default=None)
    p.add_argument('--smoke', action='store_true', help='2 shapes, 1 variant, 20 iterations, separate folder.')
    p.add_argument('--selfsup_ckpt', type=str, default=None,
                   help="Opt-in: checkpoint of the 'selfsup*' methods (default: selfsup_planner.DEFAULT_SELFSUP_CKPT). "
                        'Use a separate --tag per checkpoint: plans are keyed by method name.')
    svi.add_isvgd_args(p)
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    if a.smoke:
        a.n_variants, a.trace_iters, a.n_init = 1, 20, 2
        a.shape_names = a.shape_names or 'stress_islands_k4_s0,stress_thin_sigma0.012_s0'
    a.methods = a.methods.split(',')
    a.shape_names = a.shape_names.split(',') if a.shape_names else None
    tag = (a.tag or f'L{a.walk_len:.1f}'.replace('.', '')) + ('_smoke' if a.smoke else '')
    a.out_dir = a.out_dir or os.path.join(_here, 'results', f'stress_test_{tag}')
    parts = a.parts.split(',')
    if 'plan' in parts:
        part_plan(a, a.device)
    if 'analysis' in parts:
        part_analysis(a)


if __name__ == '__main__':
    main()
