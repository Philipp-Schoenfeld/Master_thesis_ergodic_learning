#!/usr/bin/env python3
r"""
replay_round_convergence.py
===========================
How many SVGD iterations does every planning round of the finished active-sensing benchmarks need until
the ergodic error against the round's target density has converged? An evaluation job on top of the
stored benchmark DBs: it runs no new missions (except `--mode mission`, see below) and changes nothing
in those DBs.

Replay (default). Every round of a benchmark DB stores the target density it was planned for
(`rounds.phi`, float16), where the plan had to start (`start_x/_y[/_z]`) and the mission seed
(`runs.seed`). The planning step of a round depends on nothing else: the mission reseeds the RNG with
`seed * 1000 + r` at the start of round r, and both SVGD solvers are deterministic given their
initialisation. This job re-runs exactly that step -- the candidates (network sample with the same cloud
cutoff, cfg weight and obstacle guidance, or the same straight / billiard rays) and the same SVGD with
the same budget -- with the solver states recorded (`record=True` only stores the states, the
iterations are unchanged), and stores the ergodic error of every candidate against the round's target
after every iteration. The candidate selection repeats the benchmark's (lowest error; with obstacles the
best collision-free one). The replayed E_init_best / E_ref_best are stored next to the stored ones, so
the analysis can show how exactly the replay reproduces the benchmark round (rays: up to the float16
rounding of the stored target; networks: additionally the particle draw, which only matches if the RNG
stream of the device matches).

Mission mode (`--mode mission`, 2D benchmark only). The DB holding the per-round targets of the first
2D benchmark's unet630 / dit630 / linadam runs no longer exists. For them the whole mission is re-run
with the benchmark's own runner (`run_exploration_comparison.run_one`, same shapes, seeds and settings)
and the trace is recorded inside the mission (`conv_iters`); the re-run's E_truth / seg_len are stored
for the comparison with the benchmark's `metrics_all.csv`.

Output: one DB per (pipeline, method), `results/round_convergence/<pipeline>/<method>.db`, table `conv`
(one row per shape, kernel, method, variant, round). Columns per row: replayed and stored
E_init_best / E_ref_best, the convergence statistics of `round_convergence_stats.py` for the SELECTED
candidate (`sel_*`, the plan that was driven) and for the swarm's best-so-far min_c e_c(t) (`best_*`),
and both traces (float32, iterations 0 .. n_iters). Resumable per mission (5 rounds in one commit);
SIGTERM / SIGUSR1 (time limit, scavenger preemption) stop cleanly after the current mission.

    python replay_round_convergence.py --list                                  # pipelines, methods, sources
    python replay_round_convergence.py --pipeline 2d_obst --method lintsvec --dry_run
    python replay_round_convergence.py --pipeline 3d_flat --method unet630     # the job (GPU)
    python replay_round_convergence.py --pipeline 2d --method unet630          # mission mode (automatic)
    python replay_round_convergence.py --pipeline 2d_obst --method lintsvec --limit 1 --out_root /tmp/x  # smoke
    python replay_round_convergence.py --pipeline 2d --method selfsup --refiner tsvec_gn     # opt-in refiner

Opt-in `--refiner` (2026-12-10, 2D pipelines): replay the same rounds and initialisations with another
TSVEC refiner -- 'tsvec_b10' / 'tsvec_b100' (temperature beta 10 / 100) or 'tsvec_gn' (no swarm
coupling: every candidate takes the damped Gauss-Newton step alone, see `TsvecSvgd(kernel='none')`).
The output DB is then `<method>__<refiner>.db`, so the benchmark-refiner DBs stay untouched.
"""
import argparse
import glob
import os
import signal
import sqlite3
import sys
import time
import types

import numpy as np

from round_convergence_stats import STAT_KEYS, convergence_stats

_here = os.path.dirname(os.path.abspath(__file__))

#: The five active-sensing benchmarks with the big ranking table. `sources`: DB globs (relative to this
#: folder) searched in order; the first DB that holds a (shape, kernel, method, variant) wins, so the
#: merged DB is used where it exists (locally) and the per-job DBs otherwise (cluster).
#: `table_dir`: folder of `metrics_all.csv` / `summary/ranking.csv` (read by plot_round_breakdown.py).
PIPELINES = {
    '2d': dict(
        dim=2, title='2D, no obstacles',
        table_dir='plots/exploration_comparison_combined',
        sources=('plots/exploration_comparison/exploration_comparison.db',
                 'plots/exploration_comparison_extra_[abc]/exploration_comparison_extra.db'),
        methods=('unet630', 'dit630', 'old500', 'selfsup', 'lintsvec', 'linadam'),
        mission=('unet630', 'dit630', 'linadam')),
    '2d_obst': dict(
        dim=2, title='2D, six obstacles (dice6)',
        table_dir='plots/exploration_comparison_obstacles_dice6_r0.08/extended',
        sources=('plots/exploration_comparison_obstacles_dice6_r0.08/exploration_comparison_obstacles_dice6_r0.08.db',
                 'plots/exploration_comparison_obstacles_dice6_r0.08_[a-f]/exploration_comparison.db'),
        methods=('unet630', 'dit630', 'old500', 'selfsup', 'unet0', 'unet1890', 'lm1300', 'lintsvec',
                 'linadam')),
    '3d_flat': dict(
        dim=3, title='3D plane, no obstacles',
        table_dir='plots/exploration_comparison_3d_flat',
        sources=('plots/exploration_comparison_3d_flat/exploration_comparison.db',
                 'plots/exploration_comparison_3d_flat_[abc]/exploration_comparison.db'),
        methods=('unet630', 'dit630', 'dits_old', 'nooffset200', 'selfsup', 'lintsvec', 'linadam')),
    '3d_flat_obst': dict(
        dim=3, title='3D plane, six obstacles (dice6)',
        table_dir='plots/exploration_comparison_3d_flat_obstacles_dice6_r0.08',
        sources=('plots/exploration_comparison_3d_flat_obstacles_dice6_r0.08/exploration_comparison.db',
                 'plots/exploration_comparison_3d_flat_obstacles_dice6_r0.08_[abc]/exploration_comparison.db'),
        methods=('unet630', 'dit630', 'dits_old', 'nooffset200', 'selfsup', 'lintsvec', 'linadam')),
    'stress_active': dict(
        dim=2, title='2D stress shapes, active sensing',
        table_dir='plots/exploration_comparison_stress_active/extended',
        sources=('plots/exploration_comparison_stress_active/exploration_comparison_stress_active.db',
                 'plots/exploration_comparison_stress_active_*/exploration_comparison_stress_active_*.db'),
        methods=('unet630', 'dit630', 'old500', 'selfsup', 'lintsvec', 'linadam')),
}
#: the (pipeline, method) tasks of the job array, in this order (run_job_round_convergence.bash)
TASKS = [(p, m) for p, cfg in PIPELINES.items() for m in cfg['methods']]
RAY_METHODS = ('lintsvec', 'linadam')
CUTOFF = 0.20                     # cloud cutoff of every network method (both runners)
OUT_ROOT = os.path.join(_here, 'results', 'round_convergence')
WHICH = ('sel', 'best')
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS conv (
    shape TEXT NOT NULL, kernel TEXT NOT NULL, method TEXT NOT NULL, variant INTEGER NOT NULL,
    round INTEGER NOT NULL, seed INTEGER, mode TEXT, source TEXT, n_init INTEGER, n_iters INTEGER,
    sel INTEGER,                      -- selected (driven) candidate of the replay
    E_init_best REAL, E_ref_best REAL,                -- replay: best candidate before / after SVGD
    E_init_best_stored REAL, E_ref_best_stored REAL,  -- the benchmark round (NULL in mission mode)
    E_truth_replay REAL, seg_len_replay REAL,         -- mission mode only: the re-run's metrics
    %s,
    seconds REAL, created_at REAL,
    trace_sel BLOB, trace_best BLOB,  -- float32 (n_iters + 1,): e(t) of the selected cand. / swarm min
    PRIMARY KEY (shape, kernel, method, variant, round));
""" % ',\n    '.join(f'{w}_{k} REAL' for w in WHICH for k in STAT_KEYS)
CONV_COLS = (['shape', 'kernel', 'method', 'variant', 'round', 'seed', 'mode', 'source', 'n_init',
              'n_iters', 'sel', 'E_init_best', 'E_ref_best', 'E_init_best_stored', 'E_ref_best_stored',
              'E_truth_replay', 'seg_len_replay'] + [f'{w}_{k}' for w in WHICH for k in STAT_KEYS]
             + ['seconds', 'created_at', 'trace_sel', 'trace_best'])

STOP = False


def _on_signal(signum, _frame):
    global STOP
    STOP = True
    print(f'[replay] signal {signum}: stopping after the current mission', flush=True)


# ===========================================================================
# Sources (read-only) and output
# ===========================================================================

def open_ro(path):
    return sqlite3.connect(f'file:{os.path.abspath(path)}?mode=ro', uri=True)


def collect_runs(cfg, method):
    """{(shape, kernel, variant): dict(path, run_id, seed, n_init, n_iters)} of `method` over the
    pipeline's sources (first source wins) + {path: meta}."""
    runs, metas = {}, {}
    for pattern in cfg['sources']:
        for path in sorted(glob.glob(os.path.join(_here, pattern))):
            try:
                con = open_ro(path)
                rows = con.execute('SELECT id, shape, kernel, variant, seed, n_init, n_iters FROM runs '
                                   'WHERE method=?', (method,)).fetchall()
                metas[path] = dict(con.execute('SELECT key, value FROM meta').fetchall())
                con.close()
            except sqlite3.DatabaseError as e:
                print(f'  WARNING: cannot read {path}: {e}')
                continue
            for rid, sh, k, v, seed, n_init, n_iters in rows:
                runs.setdefault((sh, k, v), dict(path=path, run_id=rid, seed=seed, n_init=n_init,
                                                 n_iters=n_iters))
    return runs, metas


def load_rounds(con, run_id, dim):
    cols = 'round, start_x, start_y' + (', start_z' if dim == 3 else '') + ', phi, E_init_best, E_ref_best'
    out = []
    for rec in con.execute(f'SELECT {cols} FROM rounds WHERE run_id=? ORDER BY round', (run_id,)):
        phi = None if rec[dim + 1] is None else np.frombuffer(rec[dim + 1], dtype=np.float16).astype(np.float32)
        if phi is not None:
            phi = phi.reshape(int(np.sqrt(phi.size)), -1)
        out.append(dict(round=rec[0], start=np.array(rec[1:dim + 1], dtype=np.float64), phi=phi,
                        E_init_best=rec[dim + 2], E_ref_best=rec[dim + 3]))
    return out


#: opt-in replacement refiners (`--refiner`): name -> (beta, kernel) of `BatchedTsvecSvgdTorch`
REFINERS = {'tsvec_b10': (10.0, 'fixed'), 'tsvec_b100': (100.0, 'fixed'), 'tsvec_gn': (1.0, 'none')}


def db_name(method, refiner=None):
    """File stem of the output DB: the method, plus `__<refiner>` for an opt-in refiner."""
    return method if not refiner else f'{method}__{refiner}'


def override_refiner(bs, name, device):
    """A `BatchedTsvecSvgdTorch` with the opt-in refiner `name`, keeping the obstacle term of the
    benchmark's own TSVEC refiner `bs` (same obstacles and weight)."""
    from svgd_batched import BatchedTsvecSvgdTorch
    beta, kernel = REFINERS[name]
    return BatchedTsvecSvgdTorch(bs.B_np, device, obstacles=getattr(bs, 'obstacles', None),
                                 w_obstacle=getattr(bs, 'w_obstacle', 0.0), beta=beta, kernel=kernel)


def out_db(out_root, pipeline, method):
    path = os.path.join(out_root, pipeline, f'{method}.db')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con, path


def done_missions(con):
    """(shape, kernel, variant) with all their rounds stored (a mission is committed as a whole)."""
    return {tuple(r) for r in con.execute('SELECT DISTINCT shape, kernel, variant FROM conv')}


def _num(x):
    if x is None:
        return None
    x = float(x)
    return None if x != x else x


def put_mission(con, rows):
    q = f'INSERT OR REPLACE INTO conv ({",".join(CONV_COLS)}) VALUES ({",".join("?" * len(CONV_COLS))})'
    for row in rows:
        con.execute(q, [row.get(c) for c in CONV_COLS])
    con.commit()


def trace_row(trace, sel):
    """Statistics + blobs of one round's (T + 1, C) trace for the selected candidate and the swarm min."""
    trace = np.asarray(trace, dtype=np.float64)
    row = {}
    for w, t in (('sel', trace[:, sel]), ('best', trace.min(axis=1))):
        for k, v in convergence_stats(t).items():
            row[f'{w}_{k}'] = v
        row[f'trace_{w}'] = np.ascontiguousarray(t, dtype=np.float32).tobytes()
    return row


def meta_float(meta, key, default):
    """Leading number of a meta value ('5.2 (model-free baselines ...)' -> 5.2)."""
    v = meta.get(key)
    if v is None:
        return default
    try:
        return float(str(v).split()[0])
    except ValueError:
        return default


# ===========================================================================
# 2D: the planning block of sample_annealed_mission.run_mission
# ===========================================================================

class Replay2D:
    def __init__(self, meta, device):
        import torch
        import run_exploration_comparison as rec
        import sample_annealed_mission as sam
        import workspace_obstacles as wo
        import run_svgd_convergence as rsc
        from init_baselines import linear_ray_path
        from ergodic_energy_torch import coeffs_from_points
        self.torch, self.rec, self.sam, self.wo, self.rsc = torch, rec, sam, wo, rsc
        self.linear_ray_path, self.coeffs = linear_ray_path, coeffs_from_points
        self.device = device
        layout = meta.get('obstacles', 'none')
        self.obst = (wo.make_obstacles(layout, meta_float(meta, 'obstacle_radius', wo.DEFAULT_RADIUS),
                                       meta_float(meta, 'obstacle_margin', wo.DEFAULT_MARGIN))
                     if layout not in (None, 'none') else None)
        w_obst = meta_float(meta, 'w_obstacle', rec.W_OBSTACLE_SVGD) if self.obst is not None else 0.0
        self.guidance = meta_float(meta, 'obstacle_guidance', 20.0)
        self.walk_len = meta_float(meta, 'walk_len', 6.1)
        self.cutoff = meta_float(meta, 'cutoff', CUTOFF)
        self.ctx = rec.make_context(device, self.obst, w_obst)
        self.planner = self.bs = None

    def set_method(self, method, selfsup_ckpt=None):
        a = types.SimpleNamespace(selfsup_ckpt=selfsup_ckpt)
        self.method = method
        self.planner = self.rec.build_planner(method, a, self.device)
        self.bs = self.ctx.refiner_for(method)
        if method == 'selfsup':
            return selfsup_ckpt or self.rec.DEFAULT_SELFSUP_CKPT
        if method in self.rec.NETWORK_METHODS:
            return self.rec.ov.find_checkpoint(self.rec.NET_OF[method])
        return None

    def energy(self, curves, phi_k10):
        ee = self.ctx.ee
        return (ee.w * 0.5 * ee.Lambda * (self.coeffs(curves, ee.k_idx) - phi_k10.unsqueeze(0)) ** 2).sum(-1)

    def plan_round(self, rnd, seed, n_init, n_iters):
        torch, device, ctx = self.torch, self.device, self.ctx
        r = rnd['round']
        start = torch.as_tensor(rnd['start'], dtype=torch.float32, device=device)
        phi = torch.as_tensor(rnd['phi'], dtype=torch.float32, device=device)
        torch.manual_seed(seed * 1000 + r)
        if self.method in RAY_METHODS:
            if self.obst is not None:
                curves = self.wo.ray_init_fn(n_init, self.walk_len, self.rsc.N_POINTS, self.obst)(r, start, phi)
            else:
                curves = torch.stack([self.linear_ray_path(start.detach().cpu().numpy(), 360.0 * i / n_init,
                                                           self.walk_len, self.rsc.N_POINTS)
                                      for i in range(n_init)])
            curves = curves.to(device).float()
        else:
            args = ctx.base_args
            phi_cloud = (torch.where(phi >= self.cutoff * phi.max(), phi, torch.zeros_like(phi))
                         if self.cutoff > 0.0 else phi)
            parts = self.sam.acb.phi_particles(phi_cloud, args.n_particles, mode=args.phi_mode,
                                               quantile=args.phi_quantile, device=device)
            self.planner.cfg_weight = 2.0
            obs_kw = {} if self.obst is None else dict(obstacle=self.obst, obstacle_weight=self.guidance)
            with torch.no_grad():
                cps = self.planner.plan(parts, n_candidates=n_init, start=start, **obs_kw)
                curves = self.planner.render(cps).detach()
        phi_k10 = ctx.ee.target_coeffs(phi)
        E_init = self.energy(curves, phi_k10)
        target_np = phi_k10.detach().cpu().numpy().astype(np.float64)
        curves_np = curves.cpu().numpy().astype(np.float64)
        starts_np = np.tile(start.detach().cpu().numpy(), (n_init, 1))
        seeds = [seed * 100000 + r * 1000 + i for i in range(n_init)]
        out = self.bs.run(curves_np, target_np, starts_np, seeds, n_iters, record=True)
        log = torch.as_tensor(out['cps'], device=device, dtype=torch.float32)       # (C, T+1, nxi, 2)
        with torch.no_grad():
            dense = torch.einsum('pi,ckid->ckpd', ctx.B32, log)
            trace = self.energy(dense.reshape(-1, *dense.shape[2:]), phi_k10).reshape(log.shape[0], log.shape[1])
            final_cps = torch.as_tensor(out['final_cps'], device=device, dtype=torch.float32)
            final_curves = torch.einsum('pi,cid->cpd', ctx.B32, final_cps)
            E = self.energy(final_curves, phi_k10)
        if self.obst is None:
            sel = int(torch.argmin(E))
        else:
            sel = int(self.wo.select_feasible(E, self.wo.curve_violation(final_curves, self.obst)))
        return dict(trace=trace.T.cpu().numpy(), sel=sel, E_init_best=float(E_init.min()),
                    E_ref_best=float(E.min()))


# ===========================================================================
# 3D (plane): the planning block of mission_plane3d.run_mission
# ===========================================================================

class Replay3D:
    def __init__(self, meta, device):
        import torch
        import mission_plane3d as mp                 # sets up the 3D import path first
        import plane3d as p3
        import plane_obstacles as po
        import run_exploration_comparison_3d as rec3
        self.torch, self.mp, self.p3, self.po, self.rec3 = torch, mp, p3, po, rec3
        self.device, self.meta = device, meta
        layout = meta.get('obstacles', 'none')
        obst = (po.make_obstacles(layout, meta_float(meta, 'obstacle_radius', po.DEFAULT_RADIUS),
                                  meta_float(meta, 'obstacle_margin', po.DEFAULT_MARGIN))
                if layout not in (None, 'none') else None)
        a = types.SimpleNamespace(
            plane=meta.get('plane', 'flat'), K=int(meta_float(meta, 'K', p3.K_DEFAULT)),
            w_plane=meta_float(meta, 'w_plane', p3.W_PLANE), ak_fit_iters=200, obst=obst,
            w_obstacle=meta_float(meta, 'w_obstacle', rec3.W_OBSTACLE_SVGD))
        self.a = a
        self.guidance = meta_float(meta, 'obstacle_guidance', 20.0)
        self.walk_len = meta_float(meta, 'walk_len', 5.2)
        self.cutoff = meta_float(meta, 'cutoff', CUTOFF)
        self.ctx = rec3.make_context(a, device)
        self.plane = self.ctx.plane
        self.obs3d = mp.world_obstacles(self.plane, obst)
        self.planner = self.bs = None

    def _checkpoint(self, method):
        """The checkpoint the benchmark used (meta `ckpt_<method>`, a file name), else the default lookup."""
        want = self.meta.get(f'ckpt_{method}')
        if want:
            hits = [f for f in self.mp.net_zoo3d._candidate_files() if os.path.basename(f) == want]
            if hits:
                return hits[0]
            print(f'  WARNING: checkpoint {want} of the benchmark not found, using the default lookup')
        return None

    def set_method(self, method, selfsup_ckpt=None):
        self.method = method
        self.planner = self.mp.build_planner3d(method, self.plane, self.device, self.ctx.settings,
                                               self._checkpoint(method))
        self.bs = self.ctx.refiner_for(method)
        return None if self.planner is None else self.planner.info.get('ckpt')

    def plan_round(self, rnd, seed, n_init, n_iters):
        torch, device, ctx, mp = self.torch, self.device, self.ctx, self.mp
        r = rnd['round']
        start = torch.as_tensor(rnd['start'], dtype=torch.float32, device=device)
        phi = torch.as_tensor(rnd['phi'], dtype=torch.float32, device=device)
        torch.manual_seed(seed * 1000 + r)
        if self.method in RAY_METHODS:
            curves = mp.ray_init_fn(self.plane, n_init, self.walk_len, obst=self.a.obst)(r, start, phi)
            curves = curves.to(device).float()
        else:
            parts = mp.particle_cloud(phi, self.plane, self.planner.n_particles, self.cutoff, device)
            cps = self.planner.plan(parts, n_init, start, **(
                {} if self.obs3d is None else dict(obstacle=self.obs3d, obstacle_guidance=self.guidance)))
            curves = torch.einsum('pi,cid->cpd', ctx.B32, cps.to(device))
        phi_k = ctx.ee.target_coeffs(phi, self.plane)
        E_init = ctx.ee.energy(curves, phi_k)
        out = self.bs.run(curves.detach().cpu().numpy(), phi_k.cpu().numpy(), start.cpu().numpy(),
                          [seed * 100000 + r * 1000 + i for i in range(n_init)], n_iters, record=True)
        log = torch.as_tensor(out['cps'], device=device, dtype=torch.float32)       # (C, T+1, nxi, 3)
        with torch.no_grad():
            dense = torch.einsum('pi,ckid->ckpd', ctx.B32, log)
            trace = ctx.ee.energy(dense.reshape(-1, *dense.shape[2:]), phi_k).reshape(log.shape[0], log.shape[1])
            final_cps = torch.as_tensor(out['final_cps'], device=device, dtype=torch.float32)
            final_curves = torch.einsum('pi,cid->cpd', ctx.B32, final_cps)
            E = ctx.ee.energy(final_curves, phi_k)
        if self.a.obst is None:
            sel = int(torch.argmin(E))
        else:
            viol = self.po.curve_violation(self.plane.to_uv(final_curves.detach().cpu().float()), self.a.obst)
            sel = int(self.po.select_feasible(E.cpu(), viol))
        return dict(trace=trace.T.detach().cpu().numpy(), sel=sel, E_init_best=float(E_init.min()),
                    E_ref_best=float(E.min()))


# ===========================================================================
# Jobs
# ===========================================================================

def run_replay(pipeline, method, a):
    cfg = PIPELINES[pipeline]
    runs, metas = collect_runs(cfg, method)
    keys = [k for k in sorted(runs, key=lambda k: (k[2], k[0], k[1])) if a.kernels is None or k[1] in a.kernels]
    if a.variants is not None:
        keys = [k for k in keys if k[2] in a.variants]
    src_count = {}
    for k in keys:
        src_count[runs[k]['path']] = src_count.get(runs[k]['path'], 0) + 1
    print(f'[replay] {pipeline}/{method}: {len(keys)} stored missions in '
          + ', '.join(f'{os.path.relpath(p, _here)} ({n})' for p, n in src_count.items()))
    con, out_path = out_db(a.out_root, pipeline, db_name(method, a.refiner))
    done = done_missions(con)
    todo = [k for k in keys if k not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f'[replay] {len(done)} missions already in {os.path.relpath(out_path, _here)}, {len(todo)} to do')
    if a.dry_run or not todo:
        return
    meta = metas[runs[todo[0]]['path']]
    engine = (Replay3D if cfg['dim'] == 3 else Replay2D)(meta, a.device)
    ckpt = engine.set_method(method, a.selfsup_ckpt)
    if a.refiner:
        engine.bs = override_refiner(engine.ctx.bs_tsvec, a.refiner, a.device)
    for key, val in dict(pipeline=pipeline, method=method, mode='replay', ckpt=ckpt,
                         device=str(a.device), started=time.ctime(),
                         refiner=a.refiner or 'benchmark').items():
        con.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (key, str(val)))
    con.commit()
    print(f'[replay] checkpoint: {ckpt}', flush=True)
    src_cons, t0, n_done = {}, time.time(), 0
    for shape, kernel, variant in todo:
        if STOP or (a.max_minutes and (time.time() - t0) / 60 > a.max_minutes):
            print('[replay] stopping cleanly (resume with the same command)')
            break
        info = runs[(shape, kernel, variant)]
        sc = src_cons.setdefault(info['path'], open_ro(info['path']))
        rows = []
        for rnd in load_rounds(sc, info['run_id'], cfg['dim']):
            if rnd['phi'] is None:
                raise SystemExit(f'{shape}/{kernel}/{method}/v{variant}: round {rnd["round"]} has no stored target')
            t1 = time.time()
            res = engine.plan_round(rnd, info['seed'], info['n_init'], info['n_iters'])
            row = dict(shape=shape, kernel=kernel, method=method, variant=variant, round=rnd['round'],
                       seed=info['seed'], mode='replay', source=os.path.relpath(info['path'], _here),
                       n_init=info['n_init'], n_iters=info['n_iters'], sel=res['sel'],
                       E_init_best=res['E_init_best'], E_ref_best=res['E_ref_best'],
                       E_init_best_stored=_num(rnd['E_init_best']), E_ref_best_stored=_num(rnd['E_ref_best']),
                       seconds=time.time() - t1, created_at=time.time())
            row.update(trace_row(res['trace'], res['sel']))
            rows.append(row)
        put_mission(con, rows)
        n_done += 1
        rel = [abs(rw['E_ref_best'] - rw['E_ref_best_stored']) / max(abs(rw['E_ref_best_stored']), 1e-12)
               for rw in rows if rw['E_ref_best_stored'] is not None]
        print(f'  [{kernel}/{method}] {shape} v{variant}: it_rel10(sel) per round = '
              f'{[rw["sel_it_rel10"] for rw in rows]}  max rel. dE_ref vs. stored = '
              f'{max(rel) if rel else float("nan"):.1e}  ({sum(rw["seconds"] for rw in rows):.1f}s)', flush=True)
    print(f'[replay] {n_done} missions written in {(time.time() - t0) / 60:.1f} min')


def run_missions_2d(pipeline, method, a):
    """Mission mode: re-run whole 2D missions with the benchmark's runner and the trace recorded."""
    import torch
    import run_exploration_comparison as rec
    import run_svgd_convergence as rsc
    from common.acquisition import kappa_schedule
    from common.data import load_truth
    cfg = PIPELINES[pipeline]
    n_rounds, n_init, n_iters, n_var = 5, 8, 500, 7          # the first 2D benchmark (2026-10-29)
    kernels = a.kernels or ['rbf', 'ak']
    names, truths = load_truth(labels=None, n=10_000, split='val', resolution=rsc.TRUTH_RES, device=a.device)
    names = list(names)
    # the seeds must be those of the benchmark: shape index * 100 + variant (checked against the
    # runs of the other methods of this pipeline, which are stored)
    ref, _ = collect_runs(cfg, 'lintsvec')
    bad = [(n, ref[(n, 'rbf', 0)]['seed'], i * 100) for i, n in enumerate(names)
           if (n, 'rbf', 0) in ref and ref[(n, 'rbf', 0)]['seed'] != i * 100]
    if bad:
        raise SystemExit(f'shape order differs from the benchmark (shape, stored seed, seed here): {bad[:5]}')
    con, out_path = out_db(a.out_root, pipeline, db_name(method, a.refiner))
    done = done_missions(con)
    variants = a.variants if a.variants is not None else list(range(n_var))
    todo = [(n, k, v, i) for v in variants for i, n in enumerate(names) for k in kernels if (n, k, v) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f'[mission] {pipeline}/{method}: {len(done)} missions stored in {os.path.relpath(out_path, _here)}, '
          f'{len(todo)} to do')
    if a.dry_run or not todo:
        return
    ctx = rec.make_context(a.device)
    planner = rec.build_planner(method, types.SimpleNamespace(selfsup_ckpt=a.selfsup_ckpt), a.device)
    bs = ctx.refiner_for(method)
    if a.refiner:
        bs = override_refiner(ctx.bs_tsvec, a.refiner, a.device)
    ma = types.SimpleNamespace(n_rounds=n_rounds, n_init=n_init, n_iters=n_iters, walk_len=6.1,
                               ak_fit_iters=200, conv_iters=list(range(n_iters + 1)), obst=None,
                               condition=None, seg_budget=None, gp_goal_source='mean')
    kappas = [kappa_schedule(r, n_rounds, 1.0, 0.05) for r in range(n_rounds)]
    ckpt = rec.ov.find_checkpoint(rec.NET_OF[method]) if method in rec.NETWORK_METHODS else None
    for key, val in dict(pipeline=pipeline, method=method, mode='mission', ckpt=ckpt, device=str(a.device),
                         started=time.ctime(), refiner=a.refiner or 'benchmark').items():
        con.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (key, str(val)))
    con.commit()
    t0 = time.time()
    for shape, kernel, variant, i in todo:
        if STOP or (a.max_minutes and (time.time() - t0) / 60 > a.max_minutes):
            print('[mission] stopping cleanly (resume with the same command)')
            break
        t1 = time.time()
        res = rec.run_one(method, kernel, shape, truths[i].detach().cpu(), planner, bs, ctx.B32, ctx.ee,
                          ctx.base_args, ma, kappas, a.device, i * 100 + variant)
        rows = []
        for r, (mrow, conv) in enumerate(zip(res['rows'], res['convs'])):
            trace = np.asarray(conv, dtype=np.float64)                        # (T+1, C)
            sel = int(np.argmin(trace[-1]))
            row = dict(shape=shape, kernel=kernel, method=method, variant=variant, round=r,
                       seed=i * 100 + variant, mode='mission', source='rerun', n_init=n_init, n_iters=n_iters,
                       sel=sel, E_init_best=_num(mrow.get('E_init_best')), E_ref_best=_num(mrow.get('E_ref_best')),
                       E_truth_replay=_num(mrow.get('E_truth')), seg_len_replay=_num(mrow.get('seg_len')),
                       seconds=(time.time() - t1) / n_rounds, created_at=time.time())
            row.update(trace_row(trace, sel))
            rows.append(row)
        put_mission(con, rows)
        print(f'  [{kernel}/{method}] {shape} v{variant}: it_rel10(sel) per round = '
              f'{[rw["sel_it_rel10"] for rw in rows]}  E_truth = {rows[-1]["E_truth_replay"]:.3f}  '
              f'({time.time() - t1:.0f}s)', flush=True)
        if str(a.device).startswith('cuda'):
            torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pipeline', choices=sorted(PIPELINES))
    p.add_argument('--method', type=str, default=None)
    p.add_argument('--task', type=int, default=None,
                   help='Index into TASKS (the job array: SLURM_ARRAY_TASK_ID), instead of --pipeline/--method.')
    p.add_argument('--mode', choices=['auto', 'replay', 'mission'], default='auto',
                   help="'auto': mission mode for the pipeline's `mission` methods, replay otherwise.")
    p.add_argument('--kernels', type=str, default=None, help='Comma-separated subset (default: all stored).')
    p.add_argument('--variants', type=str, default=None, help='Comma-separated subset (default: all stored).')
    p.add_argument('--limit', type=int, default=None, help='At most this many missions (smoke tests).')
    p.add_argument('--max_minutes', type=float, default=None)
    p.add_argument('--out_root', type=str, default=OUT_ROOT)
    p.add_argument('--selfsup_ckpt', type=str, default=None)
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--list', action='store_true', help='List pipelines, tasks and the stored missions per task.')
    p.add_argument('--refiner', choices=sorted(REFINERS), default=None,
                   help='Opt-in: replay with this TSVEC refiner instead of the benchmark one (2D only); '
                        'output DB <method>__<refiner>.db.')
    p.add_argument('--device', type=str, default=None)
    a = p.parse_args()
    if a.list:
        for i, (pl, m) in enumerate(TASKS):
            runs, _ = collect_runs(PIPELINES[pl], m)
            mode = 'mission' if m in PIPELINES[pl].get('mission', ()) else 'replay'
            print(f'  task {i:2d}: {pl:14s} {m:12s} {mode:8s} stored missions: {len(runs)}')
        return
    if a.task is not None:
        a.pipeline, a.method = TASKS[a.task]
    if not a.pipeline or not a.method:
        p.error('give --pipeline and --method, or --task')
    if a.method not in PIPELINES[a.pipeline]['methods']:
        p.error(f'{a.method} is not an SVGD method of {a.pipeline}: {PIPELINES[a.pipeline]["methods"]}')
    if a.refiner and PIPELINES[a.pipeline]['dim'] != 2:
        p.error('--refiner is only implemented for the 2D pipelines')
    a.kernels = a.kernels.split(',') if a.kernels else None
    a.variants = [int(v) for v in a.variants.split(',')] if a.variants else None
    if a.device is None:
        import torch
        a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGUSR1, _on_signal)
    mode = a.mode
    if mode == 'auto':
        mode = 'mission' if a.method in PIPELINES[a.pipeline].get('mission', ()) else 'replay'
    print(f'[job] {time.ctime()} pipeline={a.pipeline} method={a.method} mode={mode} device={a.device}', flush=True)
    if mode == 'mission':
        if PIPELINES[a.pipeline]['dim'] != 2:
            raise SystemExit('mission mode is only implemented for the 2D benchmark')
        run_missions_2d(a.pipeline, a.method, a)
    else:
        run_replay(a.pipeline, a.method, a)


if __name__ == '__main__':
    sys.exit(main())
