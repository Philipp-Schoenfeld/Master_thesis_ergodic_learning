#!/usr/bin/env python3
r"""
run_exploration_comparison_3d_figures.py
========================================
The 3D exploration comparison (`run_exploration_comparison_3d.py`) on ARBITRARY 3D figures instead of
a plane: the five-round annealed replanning mission (zero prior knowledge, kappa 1 -> 0.05, full
execution per round, 7 variants, {RBF, Attentive-Kernel} belief, 8 candidates, 500 SVGD iterations,
same methods) on the surface of a triangle mesh. A figure is a held-out form projected like a slide
projector onto a mesh from a viewing direction (25 figures of the `val_beides` split: surfaces the
networks never saw, built once by `prepare_figures3d.py`); only the lit side carries density and can
be driven on. Everything is planned, measured and scored in 3D world coordinates with the 3D-trained
networks; see `mission_surface3d.py` for what each component does on a surface.

Two tests (the opt-in flag selects the second):
    python run_exploration_comparison_3d_figures.py                    # figures, no obstacles
    python run_exploration_comparison_3d_figures.py --obstacles fps6   # the same with six sphere obstacles

`--obstacles fps6`: six spheres (radius 0.08 + 0.01 clearance, plane units) centred on the lit surface,
placed per figure by farthest-point sampling over the interior lit surface (`figure_obstacles3d.py`),
identical for all methods / variants / kernels of a figure. Own DB / folder (suffix
obstacles_fps6_r0.08), obstacle avoidance in every method (networks: guidance during the flow
integration + snap with obstacle repulsion; SVGD solvers: hinge term; baselines: projection onto the
free surface and detours along the rim), extra collision columns as in the 2D / plane benchmark.
`check_obstacle_runs_3d_figures.py` re-checks every stored path against the spheres.

Metrics: the columns of the plane runner (same names, so `plot_exploration_summary.py --dir <out>`
works unchanged); lengths in plane units (world / 0.72), ergodic errors with the 3D cube metric on the
lit points (not comparable to 2D or to the plane); `plane_dev_max` is the largest distance of the
selected candidate from the lit surface before the final snap.

    python run_exploration_comparison_3d_figures.py --smoke        # 2 figures, 2 rounds, tiny budget
    python run_exploration_comparison_3d_figures.py --dry_run
    python run_exploration_comparison_3d_figures.py --plot_only
    python run_exploration_comparison_3d_figures.py --merge_from other.db
"""
import argparse
import json
import math
import os
import time
import types

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt         # noqa: E402

import run_exploration_comparison_3d as rc     # noqa: E402  (sets up the 3D import path)
import mission_plane3d as mp                   # noqa: E402
import mission_surface3d as ms                 # noqa: E402
import surface_solver3d as ss                  # noqa: E402
import figure_obstacles3d as fo                # noqa: E402
import figures_cache3d as fc                   # noqa: E402
import plane3d as p3                           # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
TEXT, MUTED, SPINE = rc.TEXT, rc.MUTED, rc.SPINE
LAYOUT = 'fps6'
S_UNIT = ss.S_UNIT


def obstacle_tag(radius):
    return f'obstacles_{LAYOUT}_r{radius:g}'


# ===========================================================================
# DB (flat belief-point fields instead of grids)
# ===========================================================================

class FigureDB(rc.ResultDB):
    """`run_exploration_comparison_3d.ResultDB` whose `shape` is the figure name and whose phi / mu / sd
    BLOBs are (M,) float16 fields on the figure's belief points."""

    def load_run(self, shape, kernel, method, variant=0):
        run = self.conn.execute('SELECT id FROM runs WHERE shape=? AND kernel=? AND method=? AND variant=?',
                                (shape, kernel, method, variant)).fetchone()
        if run is None:
            return None
        rows, segs, phis, kappas = [], [], [], []
        for rec in self.conn.execute(f'SELECT round,kappa,{",".join(rc.METRIC_COLS)},segment,phi FROM rounds '
                                     'WHERE run_id=? ORDER BY round', (run[0],)):
            d = dict(zip(['round', 'kappa'] + rc.METRIC_COLS, rec[:2 + len(rc.METRIC_COLS)]))
            d = {k: (float('nan') if v is None else v) for k, v in d.items()}
            d['swept'] = d['swept06']
            rows.append(d)
            kappas.append(d['kappa'])
            segs.append(torch.from_numpy(np.frombuffer(rec[-2], dtype=np.float32).reshape(-1, 3).copy()))
            phis.append(torch.from_numpy(np.frombuffer(rec[-1], dtype=np.float16).astype(np.float32)))
        return dict(rows=rows, segments=segs, phis=phis, kappas=kappas)

    def load_truth(self, shape):
        _, blob = self.conn.execute('SELECT res, truth FROM truths WHERE shape=?', (shape,)).fetchone()
        return torch.from_numpy(np.frombuffer(blob, dtype=np.float32).copy())

    def spheres(self, name):
        row = self.conn.execute('SELECT value FROM meta WHERE key=?', (f'spheres_{name}',)).fetchone()
        return None if row is None else fo.Spheres.from_meta(json.loads(row[0]))


# ===========================================================================
# One mission
# ===========================================================================

def path_source_fig(method, a, fw, ee, seed):
    if method == 'rw':
        return dict(path_fn=ms.random_walk_fn(fw, a.walk_len, seed))
    if method == 'lawn':
        return dict(path_fn=ms.lawnmower_fn(fw, a.walk_len, a.n_rounds))
    if method == 'gpgoal':
        return dict(path_fn=ms.gp_goal_fn(fw, a.walk_len, seed, source=a.gp_goal_source))
    if method == 'linray':
        return dict(path_fn=ms.best_ray_fn(fw, ee, a.n_init, a.walk_len))
    if method in ('tsp', 'tsp_fill'):
        return dict(path_fn=ms.tsp_fn(fw, a.walk_len, seed, a.tsp_points, a.tsp_min_dist, a.tsp_source,
                                      fill=method == 'tsp_fill'))
    if method in rc.RAY_METHODS:
        return dict(init_fn=ms.ray_init_fn(fw, a.n_init, a.walk_len))
    return {}


def make_context(a, device):
    B_np = mp.bspline_basis_matrix(mp.NXI, mp.N_POINTS, mp.DEGREE)
    return types.SimpleNamespace(
        device=device, ee=p3.Ergodic3D(a.K, device=device), B_np=B_np,
        B32=torch.as_tensor(B_np, dtype=torch.float32, device=device),
        settings=mp.default_settings(ak_fit_iters=a.ak_fit_iters))


def solvers_for(fw, ctx, a):
    sph = ({} if fw.spheres is None else
           dict(sphere_centers=fw.spheres.centers, sphere_r_eff=fw.spheres.r_eff))
    tsvec = p3.SolverBatch3D(ss.TsvecSurfaceSvgd(
        ctx.B_np, fw.surface_index, K=a.K, device=ctx.device, w_surface=a.w_attach,
        w_obstacle=a.w_obstacle if sph else 0.0, **sph))
    adam = p3.SolverBatch3D(ss.AdamSurfaceSvgd(
        ctx.B_np, fw.surface_index, K=a.K, device=ctx.device,
        w_obstacle=a.w_obstacle if sph else 0.0, **sph))
    return tsvec, adam


def run_one_figure(method, kernel, name, fw, planner, solvers, ctx, a, kappas, seed):
    ee, device = ctx.ee, ctx.device
    evl = ms.EvaluatorFigure(fw, ee, device, fw.spheres)
    rows, mus, sds = [], [], []

    def on_round(r, belief, segments, diag):
        driven = torch.cat(segments, dim=0)
        earlier = torch.cat(segments[:-1], dim=0) if r > 0 else None
        row, mu, sd = evl.round_metrics(driven, segments[-1], earlier, belief, diag)
        rows.append(row)
        mus.append(mu.numpy())
        sds.append(sd.numpy())

    srcs = path_source_fig(method, a, fw, ee, seed)
    start = (srcs['path_fn'].start if method == 'lawn' else fw.start).astype(np.float32)
    if planner is not None:
        ms.bind_planner(planner, fw, ctx.settings)
    t0 = time.time()
    segments, phis = ms.run_mission_surface(
        f'{kernel}/{method}/{name}', fw, kernel, planner, solvers[1] if method == 'linadam' else solvers[0],
        ee, ctx.B32, ctx.settings, device, a.n_rounds, a.n_init, a.n_iters, kappas, seed,
        cutoff=rc.CUTOFF if method in rc.NETWORK_METHODS else 0.0, on_round=on_round,
        obstacle_guidance=a.obstacle_guidance, start=start, **srcs)
    seconds = time.time() - t0
    for r, row in enumerate(rows):
        row['E_plan'] = ee.score(torch.cat(segments[:r + 1]).to(device),
                                 ms.target_coeffs_fig(ee, fw, phis[r]))['E_ergodic_total']
    full = torch.cat(segments, dim=0)
    lens = {}
    for thr in (0.90, 0.99):
        frac, reached = evl.steps_to_coverage(full, thr)
        lens[thr] = (int(reached), frac * mp.path_length(full) / S_UNIT if reached else float('nan'))
    starts = [start] + [s[-1].numpy() for s in segments[:-1]]
    return dict(rows=rows, segments=[s.numpy() for s in segments], phis=[p.numpy() for p in phis],
                mus=mus, sds=sds, kappas=kappas, starts=starts, seconds=seconds, seed=seed,
                reached90=lens[0.90][0], reached99=lens[0.99][0], len90=lens[0.90][1], len99=lens[0.99][1])


# ===========================================================================
# Figures (project style): the lit surface seen from the projector
# ===========================================================================

def camera_axes(view):
    """(right, up) unit vectors of the projector's image plane for the viewing direction `view`."""
    f = np.asarray(view, dtype=np.float64)
    f = f / max(np.linalg.norm(f), 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    right = np.cross(f, ref)
    right /= max(np.linalg.norm(right), 1e-12)
    return right, np.cross(right, f)


class FigurePlotter:
    """Image-plane drawing of one figure: lit points coloured by a density, paths, obstacles."""

    def __init__(self, fw):
        self.fw = fw
        self.right, self.up = camera_axes(fw.fig.view)
        lit = fw.lit_pts_np
        self.xy = np.stack([lit @ self.right, lit @ self.up], axis=1)
        pad = 0.05
        self.lim = (self.xy.min(0) - pad, self.xy.max(0) + pad)
        if fw.spheres is not None:
            dense = fw.lit.pts
            d = np.linalg.norm(dense[:, None] - fw.spheres.centers[None], axis=-1).min(1)
            self.sph_in = dense[d <= fw.spheres.radius]
            self.sph_ring = dense[(d > fw.spheres.radius) & (d <= fw.spheres.r_eff)]

    def to_xy(self, p):
        p = np.asarray(p, dtype=np.float64)
        return np.stack([p @ self.right, p @ self.up], axis=1)

    def style(self, ax):
        ax.set_facecolor('white')
        ax.set_xlim(self.lim[0][0], self.lim[1][0])
        ax.set_ylim(self.lim[0][1], self.lim[1][1])
        ax.set_aspect('equal')
        ax.grid(alpha=0.2)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(SPINE)

    def field(self, ax, vals, cmap, vmax=1.0, alpha=0.55):
        v = np.asarray(vals)[self.fw.lit_idx]
        ax.scatter(self.xy[:, 0], self.xy[:, 1], c=v, cmap=cmap, vmin=0, vmax=vmax, s=16, alpha=alpha,
                   linewidths=0, marker='s', zorder=1)

    def obstacles(self, ax):
        if self.fw.spheres is None:
            return
        for pts, col, z in ((self.sph_ring, '#CFCFCF', 2.4), (self.sph_in, '#757575', 2.5)):
            if len(pts):
                xy = self.to_xy(pts)
                ax.scatter(xy[:, 0], xy[:, 1], c=col, s=2.0, linewidths=0, zorder=z)

    def path(self, ax, seg, color, lw=2.2, alpha=0.95, start=True):
        xy = self.to_xy(np.asarray(seg))
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, alpha=alpha, zorder=3)
        if start:
            ax.plot(xy[0, 0], xy[0, 1], 'o', color=color, ms=5, zorder=4)


def _draw_summary(pl, ax, truth, segs, colors, kappas, cmap, legend=True):
    pl.field(ax, truth.numpy(), cmap, vmax=float(truth.max()) or 1.0)
    for r, (seg, col, kap) in enumerate(zip(segs, colors, kappas)):
        pl.path(ax, seg, col, lw=2.0, alpha=0.9, start=False)
        if legend:
            ax.plot([], [], color=col, lw=2, label=f'Round {r}: κ = {kap:.3g}')
    pl.obstacles(ax)
    pl.style(ax)
    if legend:
        ax.legend(loc='upper right', fontsize=7, frameon=True, facecolor='white', edgecolor='#ddd',
                  framealpha=0.85, handlelength=1.5)


def plot_figure(db, name, kernel, methods, out_dir, pl):
    """Round-by-round overview of variant 0, one row per method (layout of `plot_shape` of the plane runner)."""
    res = [(m, db.load_run(name, kernel, m, 0)) for m in methods]
    res = [(m, r) for m, r in res if r is not None]
    if not res:
        return
    truth = db.load_truth(name)
    n_rounds = len(res[0][1]['segments'])
    cmap, colors = rc.white_inferno(), rc.round_colors(n_rounds)
    fig, axes = plt.subplots(len(res), n_rounds + 2, squeeze=False, facecolor='white',
                             figsize=(3.4 * (n_rounds + 1) + 5.6, 3.7 * len(res)),
                             gridspec_kw=dict(width_ratios=[1] * (n_rounds + 1) + [1.65]))
    for i, (m, run) in enumerate(res):
        for r in range(n_rounds):
            ax = axes[i, r]
            pl.field(ax, run['phis'][r].numpy(), cmap)
            pl.path(ax, run['segments'][r], colors[r])
            pl.obstacles(ax)
            pl.style(ax)
            ax.text(0.03, 0.97, f'κ = {run["kappas"][r]:.3g}', transform=ax.transAxes, fontsize=9, color=TEXT,
                    ha='left', va='top', zorder=5, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#ccc', alpha=0.85))
            if i == 0:
                ax.set_title(f'Round {r}', fontsize=10, color=TEXT)
            if r == 0:
                ax.set_ylabel(rc.METHOD_LABEL[m], fontsize=10.5, color=TEXT)
        _draw_summary(pl, axes[i, n_rounds], truth, run['segments'], colors, run['kappas'], cmap)
        if i == 0:
            axes[i, n_rounds].set_title('All rounds (ground truth)', fontsize=10, color=TEXT)
        rc._metrics_table(axes[i, n_rounds + 1], run['rows'])
    kern = {'rbf': 'RBF', 'ak': 'Attentive-Kernel'}[kernel]
    fg = pl.fw.fig
    obs_txt = '' if pl.fw.spheres is None else f', {len(pl.fw.spheres)} spherical obstacles'
    fig.suptitle(f'3D exploration comparison on a figure: {kern} belief, cloud cutoff {rc.CUTOFF:g}{obs_txt}\n'
                 f'{fg.shape} projected onto {fg.label} ({fg.surface_key}); planned and scored in 3D world coordinates, '
                 "drawn in the projector's image plane; κ annealed, full execution, zero prior knowledge",
                 fontsize=12, color=TEXT)
    fig.tight_layout(rect=[0, 0, 1, 0.95 if len(res) > 1 else 0.90])
    out = os.path.join(out_dir, kernel, f'{name.replace("#", "_v")}.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def plot_variants(db, name, kernel, methods, out_dir, pl):
    n_var = db.conn.execute('SELECT MAX(variant)+1 FROM runs WHERE shape=? AND kernel=?', (name, kernel)).fetchone()[0]
    if not n_var:
        return
    truth, cmap = db.load_truth(name), rc.white_inferno()
    fig, axes = plt.subplots(len(methods), n_var, squeeze=False, facecolor='white',
                             figsize=(2.3 * n_var, 2.5 * len(methods)))
    for i, m in enumerate(methods):
        for v in range(n_var):
            ax = axes[i, v]
            run = db.load_run(name, kernel, m, v)
            if run is None:
                ax.axis('off')
                continue
            _draw_summary(pl, ax, truth, run['segments'], rc.round_colors(len(run['segments'])), run['kappas'],
                          cmap, legend=False)
            fin = run['rows'][-1]
            ax.set_title(f'E={fin["E_truth"]:.1f}  swept {fin["swept06"]:.0%}', fontsize=8, color=TEXT)
            if v == 0:
                ax.set_ylabel(rc.METHOD_LABEL[m], fontsize=9, color=TEXT)
    fig.suptitle(f'{name}, {kernel.upper()} belief: {n_var} variants per method (all rounds on the ground truth)',
                 fontsize=11, color=TEXT)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(out_dir, 'variants', kernel, f'{name.replace("#", "_v")}.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=90, facecolor='white')
    plt.close(fig)


def plot_world(db, name, kernel, methods, out_dir, fw):
    """The same missions (variant 0) in 3D world coordinates: the lit surface with the ground truth on
    it, the obstacle cut-outs and the driven paths, one 3D panel per method."""
    runs = [(m, db.load_run(name, kernel, m, 0)) for m in methods]
    runs = [(m, r) for m, r in runs if r is not None]
    if not runs:
        return
    truth = db.load_truth(name).numpy()
    pts, w = fw.pts_np[fw.lit_idx], truth[fw.lit_idx]
    cmap = rc.white_inferno()
    ncol = min(4, len(runs))
    nrow = int(math.ceil(len(runs) / ncol))
    fig = plt.figure(figsize=(4.2 * ncol, 4.0 * nrow), facecolor='white')
    for k, (m, run) in enumerate(runs):
        ax = fig.add_subplot(nrow, ncol, k + 1, projection='3d')
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=w, cmap=cmap, vmin=0, vmax=1, s=3, alpha=0.5, linewidths=0)
        if fw.spheres is not None:
            d = np.linalg.norm(fw.lit.pts[:, None] - fw.spheres.centers[None], axis=-1).min(1)
            cut = fw.lit.pts[d <= fw.spheres.radius][::3]
            ax.scatter(cut[:, 0], cut[:, 1], cut[:, 2], c='#757575', s=2, linewidths=0)
        for seg, col in zip(run['segments'], rc.round_colors(len(run['segments']))):
            s = seg.numpy()
            ax.plot(s[:, 0], s[:, 1], s[:, 2], color=col, lw=1.6, alpha=0.95)
        for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            lim(0, 1)
        ax.set_xlabel('x', fontsize=8, color=MUTED)
        ax.set_ylabel('y', fontsize=8, color=MUTED)
        ax.set_zlabel('z', fontsize=8, color=MUTED)
        ax.tick_params(labelsize=7, colors=MUTED)
        ax.set_title(rc.METHOD_LABEL[m], fontsize=9, color=TEXT)
    fig.suptitle(f'{name}, {kernel.upper()} belief: driven paths in 3D world coordinates', fontsize=11, color=TEXT)
    fig.tight_layout()
    out = os.path.join(out_dir, 'world3d', kernel, f'{name.replace("#", "_v")}.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=90, facecolor='white')
    plt.close(fig)


# ===========================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--methods', type=str, default=','.join(rc.DEFAULT_METHODS),
                   help='Comma-separated; known: ' + ', '.join(rc.METHODS) + '. Finished rows are skipped.')
    p.add_argument('--kernels', type=str, default=','.join(rc.KERNELS))
    p.add_argument('--n_figures', type=int, default=None, help='Only the first N figures of the manifest.')
    p.add_argument('--figures', type=str, default=None, help='Comma-separated figure names (e.g. "kapsel" matches by substring).')
    p.add_argument('--fig_dir', type=str, default=fc.FIG_DIR)
    p.add_argument('--n_variants', type=int, default=7)
    p.add_argument('--n_rounds', type=int, default=5)
    p.add_argument('--n_init', type=int, default=8)
    p.add_argument('--n_iters', type=int, default=500, help='SVGD iterations per round (TSVEC and Adam).')
    p.add_argument('--kappa0', type=float, default=1.0)
    p.add_argument('--kappa1', type=float, default=0.05)
    p.add_argument('--walk_len', type=float, default=5.2,
                   help='Path budget per round of the model-free baselines and length of the rays, plane units '
                        '(5.2 as in the plane comparison: what the 3D networks drive per round).')
    p.add_argument('--K', type=int, default=p3.K_DEFAULT, help='Fourier modes per axis of the 3D metric / SVGD.')
    p.add_argument('--w_attach', type=float, default=p3.W_PLANE, help='Weight of the surface attachment term in TSVEC.')
    p.add_argument('--ak_fit_iters', type=int, default=200)
    p.add_argument('--gp_goal_source', type=str, default='mean', choices=['mean', 'phi'])
    p.add_argument('--tsp_points', type=int, default=12)
    p.add_argument('--tsp_min_dist', type=float, default=0.10)
    p.add_argument('--tsp_source', type=str, default='mean', choices=['mean', 'phi'])
    p.add_argument('--obstacles', type=str, default='none', choices=['none', LAYOUT],
                   help="Opt-in obstacle test: 'fps6' = six spheres on the lit surface (figure_obstacles3d.py). Own DB / "
                        "folder (suffix obstacles_fps6_r<radius>), obstacle avoidance in every method, extra collision "
                        "metrics. Default 'none' = the test without obstacles.")
    p.add_argument('--obstacle_radius', type=float, default=fo.DEFAULT_RADIUS, help='Plane units.')
    p.add_argument('--obstacle_margin', type=float, default=fo.DEFAULT_MARGIN, help='Clearance, plane units.')
    p.add_argument('--n_obstacles', type=int, default=fo.N_SPHERES)
    p.add_argument('--w_obstacle', type=float, default=rc.W_OBSTACLE_SVGD, help='Hinge weight in the SVGD energy.')
    p.add_argument('--obstacle_guidance', type=float, default=20.0, help='Repulsion weight during the CFM flow integration.')
    p.add_argument('--ckpt', action='append', default=[], help='Checkpoint override "method=path" (repeatable).')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--max_minutes', type=float, default=None)
    p.add_argument('--db', type=str, default=None)
    p.add_argument('--out_dir', type=str, default=None)
    p.add_argument('--plot_only', action='store_true')
    p.add_argument('--no_plots', action='store_true')
    p.add_argument('--merge_from', type=str, default=None, help='Add-only merge of another figure DB into --db, then plots + tables.')
    p.add_argument('--smoke', action='store_true', help='2 figures, 2 rounds, tiny budget, separate DB/folder.')
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    if a.smoke:
        a.n_rounds, a.n_init, a.n_iters, a.n_variants = 2, 2, 20, 1
        a.n_figures = a.n_figures or 2
    obst_on = a.obstacles != 'none'
    if obst_on:
        rc.METRIC_COLS.extend(c for c in rc.OBST_COLS if c not in rc.METRIC_COLS)
    tag = ('exploration_comparison_3d_figures' + (f'_{obstacle_tag(a.obstacle_radius)}' if obst_on else '')
           + ('_smoke' if a.smoke else ''))
    out_dir = a.out_dir or os.path.join(_here, 'plots', tag)
    db_path = a.db or os.path.join(out_dir, 'exploration_comparison.db')
    methods, kernels = a.methods.split(','), a.kernels.split(',')
    for m in methods:
        if m not in rc.METHODS:
            raise SystemExit(f'unknown method {m}; known: {rc.METHODS}')
    overrides = dict(s.split('=', 1) for s in a.ckpt)
    db = FigureDB(db_path)
    if a.merge_from:
        print(f'merged {db.merge_from(a.merge_from)} new runs from {a.merge_from} into {db_path}')
        a.plot_only = True
    device = a.device
    names = fc.list_figures(a.fig_dir)
    if a.figures:
        names = [n for n in names if any(f in n for f in a.figures.split(','))]
    if a.n_figures:
        names = names[:a.n_figures]
    all_names = fc.list_figures(a.fig_dir)
    print(f'{len(names)} figures, methods={methods}, kernels={kernels}, obstacles={a.obstacles}, db={db_path}')

    worlds = {}

    def world(name):
        if name not in worlds:
            fig = fc.load_figure(name, a.fig_dir)
            fw = ms.FigureWorld(fig, device)
            if obst_on:
                row = db.spheres(name)
                sph = row if row is not None else fo.place_spheres(
                    fw.lit.pts, fig.start, a.n_obstacles, a.obstacle_radius, a.obstacle_margin)
                fw.set_spheres(sph)
            worlds[name] = fw
        return worlds[name]

    if not a.plot_only:
        kappas = [a.kappa0 if a.n_rounds <= 1 else a.kappa0 + (a.kappa1 - a.kappa0) * r / (a.n_rounds - 1)
                  for r in range(a.n_rounds)]
        todo = {m: [(k, all_names.index(n), n, v) for v in range(a.n_variants) for n in names
                    for k in kernels if not db.has_run(n, k, m, v)] for m in methods}
        if a.dry_run:
            for m in methods:
                print(f'  {m}: {len(todo[m])} missions to compute')
            return
        for m in methods:
            if todo[m] and m in rc.NETWORK_METHODS:
                print(f'  {m}: {mp.find_checkpoint3d(m, overrides.get(m))}')
        ctx = make_context(a, device)
        meta = dict(n_variants=a.n_variants, n_rounds=a.n_rounds, n_init=a.n_init, n_iters=a.n_iters,
                    kappa0=a.kappa0, kappa1=a.kappa1, walk_len=a.walk_len, cutoff=rc.CUTOFF, K=a.K,
                    w_attach=a.w_attach, tsp_points=a.tsp_points, tsp_min_dist=a.tsp_min_dist,
                    tsp_source=a.tsp_source, units='plane units (world / 0.72)', domain='figures (val_beides)')
        if obst_on:
            meta.update(obstacles=a.obstacles, obstacle_radius=a.obstacle_radius, obstacle_margin=a.obstacle_margin,
                        w_obstacle=a.w_obstacle, obstacle_guidance=a.obstacle_guidance, n_obstacles=a.n_obstacles)
        for k, v in meta.items():
            db.conn.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (k, str(v)))
        for n in names:
            fw = world(n)
            db.put_truth(n, torch.as_tensor(fw.fig.w))
            db.conn.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (f'entry_{n}', json.dumps(fw.fig.entry)))
            if obst_on:
                db.conn.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',
                                (f'spheres_{n}', json.dumps(fw.spheres.meta() if fw.spheres is not None else None)))
        db.conn.commit()
        t_start, stop = time.time(), False
        solver_cache = {}
        for method in methods:
            if not todo[method]:
                continue
            planner = mp.build_planner3d(method, None, device, ctx.settings, overrides.get(method))
            if planner is not None:
                print(f'  {method}: {planner.info}')
                db.conn.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (f'ckpt_{method}', planner.info['ckpt']))
                db.conn.commit()
            print(f'\n=== {method}: {len(todo[method])} missions ===', flush=True)
            for k, i, n, v in todo[method]:
                if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
                    print('  time budget reached, stopping cleanly (resume later)')
                    stop = True
                    break
                fw = world(n)
                if n not in solver_cache:
                    solver_cache = {n: solvers_for(fw, ctx, a)}
                res = run_one_figure(method, k, n, fw, planner, solver_cache[n], ctx, a, kappas, i * 100 + v)
                db.put_run(n, k, method, v, res, a)
                last = res['rows'][-1]
                extra = '' if not obst_on else f'  pen={max(r["obs_pen_max"] for r in res["rows"]):.4f}'
                print(f'  [{k}/{method}] {n} v{v}: {res["seconds"]:.0f}s  E_truth={last["E_truth"]:.2f}  '
                      f'swept={last["swept06"]:.0%}  path={last["path_len"]:.1f}{extra}', flush=True)
            del planner
            if str(device).startswith('cuda'):
                torch.cuda.empty_cache()
            if stop:
                break

    print('\n=== plots + tables ===')
    done = {r[0] for r in db.conn.execute('SELECT DISTINCT shape FROM runs')}
    have = {r[0] for r in db.conn.execute('SELECT DISTINCT method FROM runs')}
    shown = [m for m in rc.METHODS if m in have and m in methods] or [m for m in rc.METHODS if m in have]
    if not a.no_plots:
        for n in names:
            if n in done:
                fw = world(n)
                pl = FigurePlotter(fw)
                for k in kernels:
                    plot_figure(db, n, k, shown, out_dir, pl)
                    plot_variants(db, n, k, shown, out_dir, pl)
                    plot_world(db, n, k, shown, out_dir, fw)
    rc.aggregate(db, out_dir, shown)
    if obst_on:
        rc.obstacle_summary(db, out_dir, shown)


if __name__ == '__main__':
    main()
