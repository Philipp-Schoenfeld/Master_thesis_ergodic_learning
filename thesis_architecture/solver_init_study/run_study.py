#!/usr/bin/env python3
r"""
run_study.py -- runner of the solver initialisation study (W1..W8, see README.md)
==================================================================================
    cd thesis_architecture
    python -m solver_init_study.run_study --smoke                       # every code path, ~1-2 min CPU
    python -m solver_init_study.run_study --list --exp W1               # count tasks, run nothing
    python -m solver_init_study.run_study --tag main --exp W1,W2,W3,W4,W5,W6,W8 \
        --solvers tsvec,svgd --worker swarm                             # one cluster worker

Output (`results/<tag>/`), one set of files per worker so that parallel jobs never write the
same file; everything is resumable (finished task ids in done_<worker>.txt, all workers' done
files are honoured, an interrupted task is simply recomputed):
  rows_<worker>.csv    one row per result trajectory (role single | best | median), all metrics
  trace_<worker>.csv   convergence traces: erg / hellinger / wall time at log-spaced iterations
  finals/<task>.npz    initial and final curves (swarms: all particles, float16)
  config.json          arguments, solver defaults, git revision
"""
import argparse
import csv
import dataclasses
import json
import os
import re
import signal
import subprocess
import sys
import time

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_arch = os.path.dirname(_here)
if _arch not in sys.path:
    sys.path.insert(0, _arch)

from solver_init_study import experiments as E                     # noqa: E402
from solver_init_study import inits as I                           # noqa: E402
from solver_init_study import metrics as M                         # noqa: E402
from solver_init_study import solvers as S                         # noqa: E402
from solver_init_study import targets as T                         # noqa: E402
from solver_init_study.common import (DEGREE, NXI, N_POINTS, RESULTS_DIR,  # noqa: E402
                                      checkpoints_for, default_device, project_bspline, render)

METRIC_COLS = ['hellinger', 'erg_k10', 'tv_4', 'tv_8', 'low_excess', 'coverage', 'spec_rel_20', 'path_len',
               'vel_rms', 'acc_rms', 'jerk_rms', 'acc_max', 'jerk_max', 'curv_p95', 'outside', 'start_err',
               'mode_min_ratio', 'mode_missed', 'mode_missed_frac', 'far_ratio', 'new_ratio']
ROW_COLS = (['exp', 'task_id', 'kind', 'target', 'family', 'init', 'init_group', 'solver', 'hp_tag', 'seed',
             'role', 'n_iters', 'time_s', 'batch', 'init_erg', 'init_hel', 'diversity', 'budget', 'delta',
             'stall_frac', 'axis_dev', 'diag_dev', 'start_dist_max', 'phase'] + METRIC_COLS)
TRACE_COLS = ['exp', 'task_id', 'target', 'init', 'solver', 'hp_tag', 'seed', 'role', 'phase', 'it', 'time_s',
              'erg', 'hel']

_STOP = {'flag': False}


def _on_term(signum, frame):
    print(f'[run_study] signal {signum}: stopping after the current task', flush=True)
    _STOP['flag'] = True


class Out:
    def __init__(self, root, worker):
        self.root = root
        os.makedirs(os.path.join(root, 'finals'), exist_ok=True)
        self.rows_path = os.path.join(root, f'rows_{worker}.csv')
        self.trace_path = os.path.join(root, f'trace_{worker}.csv')
        self.done_path = os.path.join(root, f'done_{worker}.txt')

    def done(self):
        ids = set()
        for f in os.listdir(self.root):
            if f.startswith('done_') and f.endswith('.txt'):
                with open(os.path.join(self.root, f)) as fh:
                    ids.update(l.rstrip('\n') for l in fh if l.strip())
        return ids

    @staticmethod
    def _append(path, cols, rows):
        new = not os.path.exists(path)
        with open(path, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore', restval='')
            if new:
                w.writeheader()
            for r in rows:
                w.writerow({k: (f'{v:.6g}' if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    def commit(self, task, rows, traces, finals):
        """Rows and traces of one task are written together, then the task is marked done."""
        self._append(self.rows_path, ROW_COLS, rows)
        self._append(self.trace_path, TRACE_COLS, traces)
        if finals:
            np.savez_compressed(os.path.join(self.root, 'finals', safe_name(task.id) + '.npz'), **finals)
        with open(self.done_path, 'a') as fh:
            fh.write(task.id + '\n')


def safe_name(s):
    return re.sub(r'[^A-Za-z0-9_.=-]+', '_', s)


_CTX = {}


def ctx_of(target):
    key = (target.name, tuple(np.round(target.x0, 9)))
    if key not in _CTX:
        _CTX[key] = M.TargetCtx(target)
    return _CTX[key]


def _base_row(task, target, **kw):
    r = dict(exp=task.exp, task_id=task.id, kind=task.kind, target=target.name, family=target.family,
             init=task.init, init_group=I.GROUPS.get(task.init, ''), solver=task.solver, hp_tag=task.hp_tag,
             n_iters=task.n_iters)
    r.update(kw)
    return r


def _metric_rows(task, target, X, seeds, role, extra):
    """X (C, T, 2) -> one row per curve with full metrics."""
    m = ctx_of(target).full(X, target.x0)
    rows = []
    for c, seed in enumerate(seeds):
        r = _base_row(task, target, seed=seed, role=role, **extra[c])
        r.update({k: float(v[c]) for k, v in m.items()})
        rows.append(r)
    return rows, m


def _initial_P(task, target, seed, nxi):
    X, P = I.make_init(task.init, target, seed)
    if nxi != NXI:
        P = project_bspline(X[None], nxi, DEGREE, x0=target.x0)[0]
    return X, P


def _solve_and_record(task, target, P0_list, device, hp, phase='', init_name=None):
    """Run the optimiser on the given initial control points (list over seeds: (nxi, 2) for
    independent solvers, (P, nxi, 2) swarms) -> rows, traces, finals dict, per-seed final curves."""
    ctx = ctx_of(target)
    seeds = task.seeds
    cks = checkpoints_for(task.n_iters)
    rows, traces, finals = [], [], {}
    init_name = init_name or task.init
    init_curves = np.stack([render(np.asarray(P0)[None] if np.ndim(P0) == 2 else np.asarray(P0)[:1], N_POINTS)[0]
                            for P0 in P0_list])
    il = ctx.light(init_curves)
    tag = dict(phase=phase)
    best_curves = []

    def trow(seed, role, it, t, e, h):
        return dict(exp=task.exp, task_id=task.id, target=target.name, init=init_name, solver=task.solver,
                    hp_tag=task.hp_tag, seed=seed, role=role, phase=phase, it=it, time_s=float(t), erg=float(e),
                    hel=float(h))

    if task.solver in S.SWARM:
        all_final = []
        for c, seed in enumerate(seeds):
            res = S.solve(task.solver, P0_list[c], target, task.n_iters, device, hp=hp, checkpoints=cks)
            m = ctx.full(res.final, target.x0)
            b = int(np.argmin(m['erg_k10']))
            base = dict(init=init_name, init_group=I.GROUPS.get(init_name, ''), seed=seed, n_iters=task.n_iters,
                        time_s=res.total_time, batch=len(res.final), init_erg=float(il['erg'][c]),
                        init_hel=float(il['hel'][c]), diversity=M.swarm_diversity(res.final), **tag)
            rb = _base_row(task, target, role='best', **base)
            rb.update({k: float(v[b]) for k, v in m.items()})
            rm = _base_row(task, target, role='median', **base)
            rm.update({k: float(np.nanmedian(v)) for k, v in m.items()})
            rows += [rb, rm]
            for it, t, Xc in zip(res.trace_its, res.trace_time, res.trace):
                l = ctx.light(Xc)
                j = int(np.argmin(l['erg']))
                traces.append(trow(seed, 'best', it, t, l['erg'][j], l['hel'][j]))
                traces.append(trow(seed, 'median', it, t, np.median(l['erg']), np.median(l['hel'])))
            best_curves.append(res.final[b])
            all_final.append(res.final.astype(np.float16))
        finals['final_all'] = np.stack(all_final)
    else:
        P0 = np.stack(P0_list)
        res = S.solve(task.solver, P0, target, task.n_iters, device, hp=hp, checkpoints=cks)
        extra = [dict(init=init_name, init_group=I.GROUPS.get(init_name, ''), n_iters=task.n_iters,
                      time_s=res.total_time, batch=len(seeds), init_erg=float(il['erg'][c]),
                      init_hel=float(il['hel'][c]), **tag) for c in range(len(seeds))]
        r, _ = _metric_rows(task, target, res.final, seeds, 'single', extra)
        rows += r
        for it, t, Xc in zip(res.trace_its, res.trace_time, res.trace):
            l = ctx.light(Xc)
            for c, seed in enumerate(seeds):
                traces.append(trow(seed, 'single', it, t, l['erg'][c], l['hel'][c]))
        best_curves = list(res.final)
    finals['init'] = init_curves.astype(np.float32)
    finals['final'] = np.stack(best_curves).astype(np.float32)
    return rows, traces, finals, np.stack(best_curves)


def _swarm_or_single(task, P, seed, hp):
    if task.solver in S.SWARM:
        return I.particle_jitter(P, int(hp.get('particles', S.DEFAULTS[task.solver]['particles'])), seed)
    return P


def run_opt(task, device):
    target = T.get(task.target)
    hp = task.hp_dict
    nxi = int(hp.pop('nxi', NXI))
    P0_list = []
    for seed in task.seeds:
        _, P = _initial_P(task, target, seed, nxi)
        P0_list.append(_swarm_or_single(task, P, seed, hp))
    rows, traces, finals, _ = _solve_and_record(task, target, P0_list, device, hp)
    return rows, traces, finals


def run_replan(task, device):
    """W4: phase 1 on the base target from line_sun (1000 its, or n_iters in the smoke test),
    then phase 2 on the updated target from 'warm' (the phase-1 plan; swarms: the whole final
    swarm), 'line_sun' (cold) and 'tsp' (informed), each with a full convergence trace."""
    tc = T.get(task.target)
    tb = T.get(tc.meta['base'])
    hp = task.hp_dict
    rows, traces, finals = [], [], {}
    P1 = [_swarm_or_single(task, I.make_init('line_sun', tb, s)[1], s, hp) for s in task.seeds]
    r, tr, f1, _ = _solve_and_record(task, tb, P1, device, hp, phase='1', init_name='line_sun')
    rows += r
    traces += tr
    finals['phase1_final'] = f1['final']
    warm = []
    if task.solver in S.SWARM:
        for X in f1['final_all']:                                 # (P, 128, 2) per seed
            warm.append(project_bspline(X.astype(np.float64), NXI, DEGREE, x0=tc.x0))
    else:
        for X in f1['final']:
            warm.append(project_bspline(X[None].astype(np.float64), NXI, DEGREE, x0=tc.x0)[0])
    for init_name in ('warm', 'line_sun', 'tsp'):
        if init_name == 'warm':
            P2 = warm
        else:
            P2 = [_swarm_or_single(task, I.make_init(init_name, tc, s)[1], s, hp) for s in task.seeds]
        r, tr, f2, _ = _solve_and_record(task, tc, P2, device, hp, phase='2', init_name=init_name)
        rows += r
        traces += tr
        finals[f'phase2_{init_name}_final'] = f2['final']
        finals[f'phase2_{init_name}_init'] = f2['init']
    return rows, traces, finals


def run_feedback_task(task):
    target = T.get(task.target)
    start = np.asarray(T.SYMMETRY_STARTS.get(task.init, target.x0), dtype=np.float64)
    evals = E.W8_EVAL if task.exp == 'W8' else (1.0, 2.0, 4.0, 8.0)
    evals = tuple(b for b in evals if b <= task.budget + 1e-9)
    rows, finals = [], {}
    polys = []
    for seed in task.seeds:
        x0 = start.copy()
        if task.delta > 0:
            a = np.random.default_rng(seed).uniform(0, 2 * np.pi)
            x0 = np.clip(x0 + task.delta * np.array([np.cos(a), np.sin(a)]), 0.0, 1.0)
        tx = T.get(task.target, x0=x0)
        out = S.run_feedback(task.solver, tx, x0, task.budget)
        polys.append(out['poly'].astype(np.float32))
        for b in evals:
            n = int(round(b / out['step'])) + 1
            pre = out['poly'][:n]
            X = S.feedback_prefix(out['poly'], out['step'], b)
            m = ctx_of(tx).full(X[None], x0)
            r = _base_row(task, tx, seed=seed, role='single', time_s=out['time'] * (n - 1) / max(len(out['poly']) - 1, 1),
                          batch=1, budget=b, delta=task.delta, stall_frac=M.stall_fraction(pre, out['step']),
                          axis_dev=float(np.abs(pre[:, 0] - 0.5).max()),
                          diag_dev=float(np.abs(pre[:, 0] - pre[:, 1]).max() / np.sqrt(2)),
                          start_dist_max=float(np.linalg.norm(pre - x0[None], axis=1).max()))
            r.update({k: float(v[0]) for k, v in m.items()})
            rows.append(r)
    finals['poly'] = np.stack(polys)
    return rows, [], finals


def git_rev():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=_here, text=True).strip()
    except Exception:
        return 'unknown'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', default='W1,W2,W3,W4,W5,W6,W7,W8')
    ap.add_argument('--solvers', default=','.join(E.ALL_SOLVERS))
    ap.add_argument('--tag', default='main')
    ap.add_argument('--worker', default=None, help='output file suffix (default: derived from --solvers)')
    ap.add_argument('--device', default=None)
    ap.add_argument('--smoke', action='store_true', help='tiny tasks covering every code path (tag smoke)')
    ap.add_argument('--list', action='store_true', help='count the tasks per experiment / solver, run nothing')
    ap.add_argument('--max_minutes', type=float, default=0.0, help='stop starting new tasks after this time')
    ap.add_argument('--targets', default='', help='only these targets (comma list; W4 matches the base name)')
    ap.add_argument('--inits', default='', help='only these inits / start names (comma list)')
    ap.add_argument('--n_iters', type=int, default=0, help='override the iteration count (mini tests only)')
    ap.add_argument('--n_seeds', type=int, default=0, help='override the number of seeds (mini tests only)')
    args = ap.parse_args()
    if (args.n_iters or args.n_seeds) and args.tag == 'main':
        ap.error('--n_iters / --n_seeds change the results: use a separate --tag')

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGUSR1, _on_term)
    exps = [e.strip() for e in args.exp.split(',') if e.strip()]
    solvers = [s.strip() for s in args.solvers.split(',') if s.strip()]
    tag = 'smoke' if args.smoke else args.tag
    tasks = E.smoke_tasks() if args.smoke else E.tasks(exps, solvers)
    if args.targets:
        keep = set(args.targets.split(','))
        tasks = [t for t in tasks if t.target in keep or t.target.split('+')[0] in keep]
    if args.inits:
        keep = set(args.inits.split(','))
        tasks = [t for t in tasks if t.init in keep or t.kind != 'opt']
    if args.n_iters or args.n_seeds:
        tasks = [dataclasses.replace(t, n_iters=(args.n_iters if args.n_iters and t.kind != 'feedback' else t.n_iters),
                                     seeds=(t.seeds[:args.n_seeds] if args.n_seeds else t.seeds)) for t in tasks]
    if args.list:
        from collections import Counter
        cnt = Counter((t.exp, t.solver) for t in tasks)
        for (e, s), n in sorted(cnt.items()):
            print(f'{e:3s} {s:13s} {n:5d} tasks')
        print('total', len(tasks), 'tasks,', sum(len(t.seeds) for t in tasks), 'seed runs')
        return
    worker = args.worker or ('all' if len(solvers) == len(E.ALL_SOLVERS) else '-'.join(solvers))
    device = args.device or default_device()
    root = os.path.join(RESULTS_DIR, tag)
    out = Out(root, worker)
    import torch
    gpu = torch.cuda.get_device_name(0) if str(device).startswith('cuda') else 'cpu'
    with open(os.path.join(root, f'config_{worker}.json'), 'w') as fh:
        json.dump(dict(args=vars(args), device=device, gpu=gpu, host=os.uname().nodename, git=git_rev(), defaults=S.DEFAULTS,
                       n_tasks=len(tasks), started=time.strftime('%Y-%m-%d %H:%M:%S')), fh, indent=1, default=str)
    done = out.done()
    todo = [t for t in tasks if t.id not in done]
    print(f'[run_study] tag={tag} worker={worker} device={device}: {len(todo)}/{len(tasks)} tasks to do', flush=True)
    t_start = time.time()
    for k, task in enumerate(todo):
        if _STOP['flag'] or (args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes):
            print('[run_study] stopping (signal or time budget)', flush=True)
            break
        t0 = time.time()
        if task.kind == 'opt':
            rows, traces, finals = run_opt(task, device)
        elif task.kind == 'replan':
            rows, traces, finals = run_replan(task, device)
        else:
            rows, traces, finals = run_feedback_task(task)
        out.commit(task, rows, traces, finals)
        print(f'[{k + 1}/{len(todo)}] {task.id}  {time.time() - t0:.1f}s', flush=True)
    print(f'[run_study] finished after {(time.time() - t_start) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
