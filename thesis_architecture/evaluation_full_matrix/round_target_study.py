#!/usr/bin/env python3
r"""
round_target_study.py
=====================
Counterfactual round study: on the SAME planning situation of an active-sensing mission, which
initialisation (learned network, straight rays, informed TSP tour, a network/ray mix) and which solver
setting gives the better round -- planned, as executed, and for the mission's ground-truth coverage?

Why. The benchmark compares whole missions; every method plans its own history, so its round targets
differ and a per-round comparison of methods is confounded. Here the planning situation is frozen: the
belief target of round r (`rounds.phi`), the start, and the segments driven in rounds < r all come from
ONE host method's stored mission (default: lintsvec, the benchmark's best method). Every init x refiner
combination plans that same round; nothing is fed back into a belief. Per checkpoint iteration k and per
candidate c the job stores

  E_plan    ergodic error of the planned curve (B-spline time parametrisation) vs. the round's target --
            the quantity the solver minimises and the benchmark selects by
  E_exec    the same for the curve AS EXECUTED: start snapped, clamped, (opt. cut to `--seg_budget`),
            resampled to constant speed with the benchmark's point density
  E_truth   counterfactual mission metric: ergodic error of (segments of rounds < r + this executed
            segment) vs. the ground truth -- what the benchmark's E_truth would be after this round
  swept06   counterfactual share of the ground-truth mass within 0.06 of that path
  seg_len   arc length of the executed segment

plus the mean TSVEC kernel value between the candidates (swarm diversity, `kbar`) and wall-clock seconds
of the init and of the refinement. The selection rule (benchmark: argmin E_plan at the last iteration), an
oracle rule (argmin E_exec) and portfolios (best of two swarms) are evaluated afterwards from the stored
per-candidate arrays (`analyze_round_target_study.py`).

Built-in reproduction check: with host = lintsvec, init = rays and refiner = b1 the argmin-E_plan
candidate after `n_iters` iterations IS the stored benchmark round, so its counterfactual E_truth must
match the stored E_truth (up to the float16 rounding of the stored target). The job prints both.

Two steps (the second is the GPU job):

  1. extract (local, CPU): read the host's rounds from the local benchmark DBs and write a compact task DB
     (target, start, seed, earlier driven segments, ground truth, stored metrics, target-shape features)
       python round_target_study.py extract --source stress_active
       python round_target_study.py extract --source groups_active
       python round_target_study.py extract --source val2d --variants 0,1,2
  2. run (cluster, GPU; array job run_job_round_target_study.bash): one shard of the tasks
       python round_target_study.py run --source stress_active --shard 0 --n_shards 8
       python round_target_study.py run --source stress_active --limit 2 --device cpu --n_iters 50 \
           --out_dir /tmp/x                                              # smoke test
     Resumable per task (all combinations of a task in one commit); SIGTERM / SIGUSR1 stop cleanly after the
     current task. The network samples are stored (`inits`), so a later run with other `--refiners`
     (e.g. the opt-in 'gn_arc') plans from the identical initialisations.

Inits: rays (the benchmark's 8 straight rays), unet630 / dit630 / old500 / selfsup (network sample with the
benchmark's seeds, cloud cutoff and cfg weight), tsp (the benchmark's tsp_fill tour on the round target, once
per suppression radius 0.06 .. 0.24 -- informed, not learned), mix (4 unet630 + 4 rays).
Refiners: b1 (benchmark TSVEC, beta 1), gn (no swarm coupling), b10 / b100 (temperature), adam (linadam's
Adam-SVGD), gn_arc / b1_arc (opt-in constant-speed objective, `TsvecSvgd(time_param='arclength')`, without /
with swarm coupling; a smoke test on three stress rounds: the uncoupled variant lowers the executed error
steadily, the coupled beta-1 dynamics stalls at a ~3x higher level).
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

_here = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(_here, 'results', 'round_target_study')
#: host-run DBs per source (first DB holding a (shape, kernel, variant) of the host wins)
SOURCES = {
    'stress_active': ('plots/exploration_comparison_stress_active/exploration_comparison_stress_active.db',),
    'groups_active': ('plots/exploration_comparison_groups_active_ak_all/exploration_comparison_groups_active_ak_all.db',
                      'plots/exploration_comparison_groups_active_rbf_all/exploration_comparison_groups_active_rbf_all.db'),
    'val2d': ('plots/exploration_comparison_extra_b/exploration_comparison_extra.db',
              'plots/exploration_comparison_extra_a/exploration_comparison_extra.db'),
}
INITS = ('rays', 'tsp', 'unet630', 'dit630', 'mix')
NET_INITS = ('unet630', 'dit630', 'old500', 'selfsup')
ALL_INITS = ('rays', 'tsp', 'mix') + NET_INITS
REFINERS = ('b1', 'gn')
ALL_REFINERS = ('b1', 'gn', 'b10', 'b100', 'adam', 'gn_arc', 'b1_arc')
CHECKPOINTS = (0, 5, 10, 25, 50, 100, 250, 500)
#: non-maximum-suppression radius of the 8 TSP candidates (tsp_fill with one radius each: the same radius
#: gives the same tour, so the radius is what makes the informed swarm diverse)
TSP_MIN_DISTS = (0.06, 0.08, 0.10, 0.12, 0.14, 0.17, 0.20, 0.24)
SWEPT_RADIUS = 0.06
STOP = False

TASK_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS truths (shape TEXT PRIMARY KEY, res INTEGER, truth BLOB);
CREATE TABLE IF NOT EXISTS tasks (
    task_id INTEGER PRIMARY KEY, kernel TEXT, shape TEXT, variant INTEGER, round INTEGER, seed INTEGER,
    kappa REAL, start_x REAL, start_y REAL, phi BLOB, prev BLOB, n_prev INTEGER,
    E_truth_prev REAL, E_truth_stored REAL, seg_len_stored REAL, E_ref_best_stored REAL, swept06_stored REAL,
    n_sig INTEGER, m_out REAL, extent REAL, width REAL, elong REAL, wrap REAL, dist REAL, area REAL,
    entropy REAL);
"""
OUT_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS inits (task_id INTEGER, init TEXT, cps BLOB, t_init REAL,
    PRIMARY KEY (task_id, init));
CREATE TABLE IF NOT EXISTS study (
    task_id INTEGER, init TEXT, refiner TEXT, n_init INTEGER, n_iters INTEGER, t_refine REAL,
    ck BLOB,            -- int32 (K,) checkpoint iterations
    E_plan BLOB, E_exec BLOB, E_truth BLOB, swept06 BLOB, seg_len BLOB,   -- float32 (K, C)
    kbar BLOB,          -- float32 (K,) mean off-diagonal TSVEC kernel value between the candidates
    created_at REAL,
    PRIMARY KEY (task_id, init, refiner));
"""


def _on_signal(signum, _frame):
    global STOP
    STOP = True
    print(f'[study] signal {signum}: stopping after the current task', flush=True)


def open_ro(path):
    return sqlite3.connect(f'file:{os.path.abspath(path)}?mode=ro', uri=True)


def task_db_path(out_dir, source, host):
    return os.path.join(out_dir, f'tasks_{source}__{host}.db')


def f16(blob):
    a = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
    return a.reshape(int(np.sqrt(a.size)), -1)


# ===========================================================================
# 1. extract (local)
# ===========================================================================

def extract(a):
    import analyze_target_groups as atg
    from classify_round_targets import entropy
    path = task_db_path(a.out_dir, a.source, a.host)
    os.makedirs(a.out_dir, exist_ok=True)
    if os.path.exists(path):
        raise SystemExit(f'{path} exists -- delete it to re-extract (the task ids would change)')
    runs, metas = {}, {}
    for pattern in SOURCES[a.source]:
        for p in sorted(glob.glob(os.path.join(_here, pattern))):
            con = open_ro(p)
            metas[p] = dict(con.execute('SELECT key, value FROM meta').fetchall())
            for rid, sh, k, v, seed, n_init, n_iters in con.execute(
                    'SELECT id, shape, kernel, variant, seed, n_init, n_iters FROM runs WHERE method=?', (a.host,)):
                runs.setdefault((sh, k, v), (p, rid, seed, n_init, n_iters))
            con.close()
    keys = sorted(k for k in runs if a.variants is None or k[2] in a.variants)
    if not keys:
        raise SystemExit(f'no {a.host} runs in {SOURCES[a.source]}')
    meta0 = metas[runs[keys[0]][0]]
    if meta0.get('obstacles', 'none') not in ('none', None):
        raise SystemExit('obstacle benchmarks are not supported by this study')
    out = sqlite3.connect(path)
    out.executescript(TASK_SCHEMA)
    for key, val in dict(source=a.source, host=a.host, walk_len=meta0.get('walk_len', '6.1'),
                         cutoff=meta0.get('cutoff', '0.2'), n_init=runs[keys[0]][3],
                         n_iters_benchmark=runs[keys[0]][4], created=time.ctime(),
                         sources=';'.join(sorted({os.path.relpath(runs[k][0], _here) for k in keys}))).items():
        out.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (key, str(val)))
    rng = np.random.default_rng(0)
    r0_keep = set()
    for kern in sorted({k[1] for k in keys}):
        ks = [k for k in keys if k[1] == kern]
        for i in rng.permutation(len(ks))[:a.round0_max]:
            r0_keep.add(ks[i])
    cons, n_tasks, tid = {}, 0, 0
    for key in keys:
        p, rid, seed, n_init, n_iters = runs[key]
        con = cons.setdefault(p, open_ro(p))
        shape, kernel, variant = key
        if out.execute('SELECT 1 FROM truths WHERE shape=?', (shape,)).fetchone() is None:
            res, blob = con.execute('SELECT res, truth FROM truths WHERE shape=?', (shape,)).fetchone()
            out.execute('INSERT INTO truths VALUES (?,?,?)', (shape, res, blob))
        rows = con.execute('SELECT round, kappa, start_x, start_y, phi, segment, E_truth, seg_len, E_ref_best, '
                           'swept06 FROM rounds WHERE run_id=? ORDER BY round', (rid,)).fetchall()
        prev, e_prev = [], None
        for rnd, kap, sx, sy, phi, seg, e_truth, seg_len, e_ref, swept in rows:
            keep = rnd in a.rounds and (rnd > 0 or key in r0_keep)
            if keep and phi is not None:
                f = atg.features(f16(phi), (sx, sy))
                pv = np.concatenate(prev, axis=0) if prev else None
                out.execute(
                    'INSERT INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (tid, kernel, shape, variant, rnd, seed, kap, sx, sy, phi,
                     None if pv is None else np.ascontiguousarray(pv, np.float32).tobytes(),
                     0 if pv is None else len(pv), e_prev, e_truth, seg_len, e_ref, swept,
                     f['n_sig'], f['m_out'], f['extent'], f['width'], f['elong'], f['wrap'], f['dist'], f['area'],
                     entropy(f16(phi))))
                tid += 1
                n_tasks += 1
            prev.append(np.frombuffer(seg, dtype=np.float32).reshape(-1, 2))
            e_prev = e_truth
    out.commit()
    out.close()
    print(f'[extract] {a.source} / host {a.host}: {n_tasks} tasks from {len(keys)} missions -> '
          f'{os.path.relpath(path, _here)} ({os.path.getsize(path) / 1e6:.1f} MB)')


# ===========================================================================
# 2. run (GPU)
# ===========================================================================

class Study:
    def __init__(self, meta, a):
        import torch
        import replay_round_convergence as rrc
        self.torch, self.a, self.device = torch, a, a.device
        self.eng = rrc.Replay2D(dict(meta, obstacles='none'), a.device)  # context, imports, walk_len, cutoff
        self.rec, self.sam, self.ctx = self.eng.rec, self.eng.sam, self.eng.ctx
        from exploration_optimierung.mission import LENGTH_UNIT, PTS_PER_UNIT, resample_arclength
        from common.metrics import path_length, trim_to_length
        from common.tsvec_svgd import _kernel_and_grad
        import run_svgd_convergence as rsc
        import mission_baselines as mb
        self.rsc, self.mb = rsc, mb
        self.LENGTH_UNIT, self.PTS_PER_UNIT = LENGTH_UNIT, PTS_PER_UNIT
        self.resample, self.path_length, self.trim, self.kernel_fn = (resample_arclength, path_length,
                                                                       trim_to_length, _kernel_and_grad)
        self.B64 = np.asarray(self.ctx.B_np, dtype=np.float64)
        self.planners = {}
        self.refiners = {}

    # -- inits -------------------------------------------------------------
    def planner(self, name):
        if name not in self.planners:
            ns = types.SimpleNamespace(selfsup_ckpt=self.a.selfsup_ckpt)
            self.planners[name] = self.rec.build_planner(name, ns, self.device)
        return self.planners[name]

    def lsq(self, curves):
        """(C, T, 2) dense curves -> (C, nxi, 2) least-squares control points (the refiner's state 0)."""
        c = np.asarray(curves, dtype=np.float64)
        rhs = c.transpose(1, 0, 2).reshape(c.shape[1], -1)
        P = np.linalg.lstsq(self.B64, rhs, rcond=None)[0]
        return P.reshape(self.B64.shape[1], c.shape[0], 2).transpose(1, 0, 2).astype(np.float32)

    def make_init(self, name, task, phi, start, n_init, cache):
        torch = self.torch
        r, seed = task['round'], task['seed']
        if name == 'rays':
            curves = torch.stack([self.eng.linear_ray_path(start.cpu().numpy(), 360.0 * i / n_init,
                                                           self.eng.walk_len, self.rsc.N_POINTS)
                                  for i in range(n_init)]).cpu().numpy()
        elif name == 'tsp':
            curves = []
            for i in range(n_init):
                fn = self.mb.tsp_path_fn(self.eng.walk_len, seed, n_points_tsp=12,
                                         min_dist=TSP_MIN_DISTS[i % len(TSP_MIN_DISTS)], source='phi',
                                         n_points=self.rsc.N_POINTS, fill=True)
                curves.append(fn(r, start, phi).cpu().numpy())
            curves = np.stack(curves)
        elif name == 'mix':
            for need in ('unet630', 'rays'):
                if need not in cache:
                    cache[need] = self.make_init(need, task, phi, start, n_init, cache)[0]
            h = n_init // 2
            return np.concatenate([cache['unet630'][:h], cache['rays'][::2][:n_init - h]]), 0.0
        elif name in NET_INITS:
            planner = self.planner(name)
            torch.manual_seed(seed * 1000 + r)
            args = self.ctx.base_args
            cut = self.eng.cutoff
            phi_cloud = torch.where(phi >= cut * phi.max(), phi, torch.zeros_like(phi)) if cut > 0 else phi
            parts = self.sam.acb.phi_particles(phi_cloud, args.n_particles, mode=args.phi_mode,
                                               quantile=args.phi_quantile, device=self.device)
            planner.cfg_weight = 2.0
            with torch.no_grad():
                cps = planner.plan(parts, n_candidates=n_init, start=start)
                curves = planner.render(cps).detach().cpu().numpy()
        else:
            raise ValueError(f'unknown init {name!r}')
        return self.lsq(curves), None

    # -- refiners ----------------------------------------------------------
    def refiner(self, name):
        if name not in self.refiners:
            from svgd_batched import BatchedTsvecSvgdTorch
            B_np, dev = self.ctx.B_np, self.device
            self.refiners[name] = {
                'b1': lambda: self.ctx.bs_tsvec,
                'adam': lambda: self.ctx.bs_adam,
                'gn': lambda: BatchedTsvecSvgdTorch(B_np, dev, beta=1.0, kernel='none'),
                'b10': lambda: BatchedTsvecSvgdTorch(B_np, dev, beta=10.0),
                'b100': lambda: BatchedTsvecSvgdTorch(B_np, dev, beta=100.0),
                'gn_arc': lambda: BatchedTsvecSvgdTorch(B_np, dev, kernel='none', time_param='arclength'),
                'b1_arc': lambda: BatchedTsvecSvgdTorch(B_np, dev, time_param='arclength'),
            }[name]()
        return self.refiners[name]

    def sync(self):
        if str(self.device).startswith('cuda'):
            self.torch.cuda.synchronize()

    # -- evaluation ----------------------------------------------------------
    def task_context(self, task, truth):
        """Everything of the task that does not depend on the candidate."""
        torch, ee, dev = self.torch, self.ctx.ee, self.device
        from ergodic_energy_torch import coeffs_from_points
        phi = torch.as_tensor(f16(task['phi']), dtype=torch.float32, device=dev)
        start = torch.as_tensor([task['start_x'], task['start_y']], dtype=torch.float32, device=dev)
        R = truth.shape[0]
        tr = torch.as_tensor(truth, dtype=torch.float32, device=dev)
        ys, xs = torch.meshgrid(torch.linspace(0, 1, R, device=dev), torch.linspace(0, 1, R, device=dev),
                                indexing='ij')
        cells = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)
        w = tr.reshape(-1).clamp(min=0.0)
        prev = None
        if task['prev'] is not None:
            prev = torch.as_tensor(np.frombuffer(task['prev'], dtype=np.float32).reshape(-1, 2).copy(), device=dev)
        ctx = types.SimpleNamespace(
            phi=phi, start=start, phi_k10=ee.target_coeffs(phi), phi_k_truth=ee.target_coeffs(tr),
            cells=cells, w=w, w_sum=float(w.sum().clamp(min=1e-12)), prev=prev,
            n_prev=0 if prev is None else prev.shape[0],
            c_prev=None if prev is None else coeffs_from_points(prev.unsqueeze(0), ee.k_idx)[0],
            d_prev=None if prev is None else torch.cdist(cells, prev).min(dim=1).values)
        ctx.coeffs = coeffs_from_points
        return ctx

    def weighted(self, c, target):
        ee = self.ctx.ee
        return (ee.w * 0.5 * ee.Lambda * (c - target) ** 2).sum(-1)

    def evaluate(self, log, ck, tc):
        """log: (C, n_iters + 1, nxi, 2) -> dict of (K, C) arrays + kbar (K,)."""
        torch, ee = self.torch, self.ctx.ee
        C = log.shape[0]
        P = log[:, ck].to(device=self.device, dtype=torch.float32)                 # (C, K, nxi, 2)
        dense = torch.einsum('pi,ckid->ckpd', self.ctx.B32, P)                      # (C, K, T, 2)
        K = dense.shape[1]
        c_plan = tc.coeffs(dense, ee.k_idx)                                          # (C, K, M)
        E_plan = self.weighted(c_plan, tc.phi_k10).T                                 # (K, C)
        out = {k: np.full((K, C), np.nan, np.float32) for k in ('E_exec', 'E_truth', 'swept06', 'seg_len')}
        kbar = np.empty(K, np.float32)
        for j in range(K):
            kmat, _ = self.kernel_fn(dense[:, j])
            kbar[j] = float((kmat.sum() - kmat.diagonal().sum()) / max(C * (C - 1), 1))
            for c in range(C):
                win = dense[c, j].clone()
                win[0] = tc.start
                win = win.clamp(0.0, 1.0)
                if self.a.seg_budget:
                    win = self.trim(win, float(self.a.seg_budget))
                n_pts = max(8, int(round(self.PTS_PER_UNIT * self.path_length(win) / self.LENGTH_UNIT)))
                seg = self.resample(win, n_pts)
                c_seg = tc.coeffs(seg.unsqueeze(0), ee.k_idx)[0]
                out['E_exec'][j, c] = float(self.weighted(c_seg, tc.phi_k10))
                n = seg.shape[0]
                c_cum = c_seg if tc.c_prev is None else (tc.n_prev * tc.c_prev + n * c_seg) / (tc.n_prev + n)
                out['E_truth'][j, c] = float(self.weighted(c_cum, tc.phi_k_truth))
                d = torch.cdist(tc.cells, seg).min(dim=1).values
                if tc.d_prev is not None:
                    d = torch.minimum(d, tc.d_prev)
                out['swept06'][j, c] = float(((d <= SWEPT_RADIUS).float() * tc.w).sum() / tc.w_sum)
                out['seg_len'][j, c] = self.path_length(seg)
        out['E_plan'] = E_plan.detach().cpu().numpy().astype(np.float32)
        out['kbar'] = kbar
        return out

    def check_truth_metric(self, tc):
        """The incremental E_truth equals ee.score on the concatenated path (run once per job)."""
        if tc.prev is None:
            return
        seg = self.resample(tc.prev[-40:].clone(), 50)
        c_seg = tc.coeffs(seg.unsqueeze(0), self.ctx.ee.k_idx)[0]
        n = seg.shape[0]
        inc = float(self.weighted((tc.n_prev * tc.c_prev + n * c_seg) / (tc.n_prev + n), tc.phi_k_truth))
        ref = self.ctx.ee.score(self.torch.cat([tc.prev, seg]), tc.phi_k_truth)['E_ergodic_total']
        assert abs(inc - ref) <= 1e-4 * max(abs(ref), 1e-6), (inc, ref)


def run(a):
    import torch
    tpath = task_db_path(a.task_dir, a.source, a.host)
    if not os.path.isfile(tpath):
        raise SystemExit(f'task DB {tpath} missing -- run `extract` first (locally) and sync it')
    tcon = open_ro(tpath)
    meta = dict(tcon.execute('SELECT key, value FROM meta').fetchall())
    cols = [c[1] for c in tcon.execute('PRAGMA table_info(tasks)')]
    ids = [r[0] for r in tcon.execute('SELECT task_id FROM tasks ORDER BY task_id')]
    ids = [i for i in ids if i % a.n_shards == a.shard]
    out_dir = os.path.join(a.out_dir, f'{a.source}__{a.host}')
    os.makedirs(out_dir, exist_ok=True)
    opath = os.path.join(out_dir, f'out_s{a.shard:02d}of{a.n_shards:02d}.db')
    out = sqlite3.connect(opath)
    out.executescript(OUT_SCHEMA)
    combos = [(i, r) for i in a.inits for r in a.refiners]
    done = {}
    for tid, init, ref in out.execute('SELECT task_id, init, refiner FROM study'):
        done.setdefault(tid, set()).add((init, ref))
    todo = [i for i in ids if not set(combos) <= done.get(i, set())]
    if a.limit:
        todo = todo[:a.limit]
    print(f'[study] {a.source}/{a.host} shard {a.shard}/{a.n_shards}: {len(ids)} tasks, {len(todo)} to do, '
          f'inits {a.inits}, refiners {a.refiners}, n_iters {a.n_iters} -> {os.path.relpath(opath, _here)}',
          flush=True)
    if a.dry_run or not todo:
        return
    n_init = int(meta.get('n_init', 8))
    ck = np.array(sorted({min(int(k), a.n_iters) for k in a.checkpoints}), dtype=np.int64)
    study = Study(meta, a)
    for key, val in dict(source=a.source, host=a.host, device=str(a.device), started=time.ctime(),
                         seg_budget=a.seg_budget or 'none', checkpoints=','.join(map(str, ck)),
                         walk_len=study.eng.walk_len).items():
        out.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (key, str(val)))
    out.commit()
    truths, t0, checked = {}, time.time(), False
    for n_done, tid in enumerate(todo):
        if STOP or (a.max_minutes and (time.time() - t0) / 60 > a.max_minutes):
            print('[study] stopping cleanly (resume with the same command)', flush=True)
            break
        task = dict(zip(cols, tcon.execute('SELECT * FROM tasks WHERE task_id=?', (tid,)).fetchone()))
        if task['shape'] not in truths:
            res, blob = tcon.execute('SELECT res, truth FROM truths WHERE shape=?', (task['shape'],)).fetchone()
            truths[task['shape']] = np.frombuffer(blob, dtype=np.float32).reshape(res, res).copy()
        tc = study.task_context(task, truths[task['shape']])
        if not checked:
            study.check_truth_metric(tc)
            checked = True
        t1 = time.time()
        stored = {i: (np.frombuffer(b, np.float32).reshape(n_init, -1, 2), t) for i, b, t in out.execute(
            'SELECT init, cps, t_init FROM inits WHERE task_id=?', (tid,))}
        cache, rows, msg = {}, [], []
        for init in a.inits:
            if init in stored:
                cps, t_init = stored[init]
            else:
                study.sync()
                ti = time.time()
                cps, _ = study.make_init(init, task, tc.phi, tc.start, n_init, cache)
                study.sync()
                t_init = time.time() - ti
                out.execute('INSERT OR REPLACE INTO inits VALUES (?,?,?,?)',
                            (tid, init, np.ascontiguousarray(cps, np.float32).tobytes(), t_init))
            cache[init] = cps
            curves = np.einsum('ti,cid->ctd', study.B64, cps.astype(np.float64))
            for ref in a.refiners:
                if (init, ref) in done.get(tid, set()):
                    continue
                bs = study.refiner(ref)
                study.sync()
                tr = time.time()
                res = bs.run(curves, tc.phi_k10.detach().cpu().numpy().astype(np.float64),
                             np.tile(tc.start.cpu().numpy(), (n_init, 1)),
                             [task['seed'] * 100000 + task['round'] * 1000 + i for i in range(n_init)],
                             a.n_iters, record=True)
                study.sync()
                t_ref = time.time() - tr
                ev = study.evaluate(torch.as_tensor(res['cps']), torch.as_tensor(ck), tc)
                rows.append((tid, init, ref, n_init, a.n_iters, t_ref, ck.astype(np.int32).tobytes(),
                             *(np.ascontiguousarray(ev[k], np.float32).tobytes()
                               for k in ('E_plan', 'E_exec', 'E_truth', 'swept06', 'seg_len', 'kbar')),
                             time.time()))
                sel = int(np.argmin(ev['E_plan'][-1]))
                msg.append(f'{init}/{ref} {ev["E_truth"][-1, sel]:.3f}')
                if init == 'rays' and ref == 'b1' and a.host == 'lintsvec' and a.n_iters == int(
                        meta.get('n_iters_benchmark', 500)) and not a.seg_budget:
                    msg.append(f'(stored {task["E_truth_stored"]:.3f})')
        out.executemany(f'INSERT OR REPLACE INTO study VALUES ({",".join("?" * 14)})', rows)
        out.commit()
        print(f'  task {tid} {task["kernel"]}/{task["shape"]} v{task["variant"]} r{task["round"]}: E_truth(sel) '
              + ' '.join(msg) + f'  ({time.time() - t1:.1f}s, {n_done + 1}/{len(todo)})', flush=True)
        if str(a.device).startswith('cuda'):
            torch.cuda.empty_cache()
    print(f'[study] done in {(time.time() - t0) / 60:.1f} min', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['extract', 'run'])
    p.add_argument('--source', choices=sorted(SOURCES), required=True)
    p.add_argument('--host', type=str, default='lintsvec',
                   help='Method whose stored missions provide the planning situations.')
    p.add_argument('--out_dir', type=str, default=OUT_ROOT)
    p.add_argument('--task_dir', type=str, default=None, help='Folder of the task DBs (default: --out_dir).')
    # extract
    p.add_argument('--variants', type=str, default=None, help='extract: comma-separated subset of variants.')
    p.add_argument('--rounds', type=str, default='0,1,2,3,4', help='extract: rounds to keep.')
    p.add_argument('--round0_max', type=int, default=8,
                   help='extract: round 0 (uniform target, identical for every mission) only for this many '
                        'missions per kernel.')
    # run
    p.add_argument('--inits', type=str, default=','.join(INITS), help=f'Comma-separated subset of {ALL_INITS}.')
    p.add_argument('--refiners', type=str, default=','.join(REFINERS),
                   help=f'Comma-separated subset of {ALL_REFINERS}.')
    p.add_argument('--n_iters', type=int, default=500)
    p.add_argument('--checkpoints', type=str, default=','.join(map(str, CHECKPOINTS)))
    p.add_argument('--seg_budget', type=float, default=None,
                   help='Opt-in: cut every executed segment to this arc length (default: the benchmark, no cut).')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shards', type=int, default=1)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--max_minutes', type=float, default=None)
    p.add_argument('--selfsup_ckpt', type=str, default=None)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--dry_run', action='store_true')
    a = p.parse_args()
    a.task_dir = a.task_dir or a.out_dir
    a.variants = [int(v) for v in a.variants.split(',')] if a.variants else None
    a.rounds = [int(r) for r in a.rounds.split(',')]
    a.inits = a.inits.split(',')
    a.refiners = a.refiners.split(',')
    a.checkpoints = [int(k) for k in a.checkpoints.split(',')]
    bad = [i for i in a.inits if i not in ALL_INITS] + [r for r in a.refiners if r not in ALL_REFINERS]
    if bad:
        p.error(f'unknown inits / refiners: {bad}')
    if a.step == 'extract':
        return extract(a)
    if a.device is None:
        import torch
        a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGUSR1, _on_signal)
    print(f'[job] {time.ctime()} {a.step} source={a.source} host={a.host} device={a.device}', flush=True)
    run(a)


if __name__ == '__main__':
    sys.exit(main())
