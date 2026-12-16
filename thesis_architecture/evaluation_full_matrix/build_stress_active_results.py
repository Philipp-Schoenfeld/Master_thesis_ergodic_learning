"""Merge the parallel job DBs of the active-sensing stress run and build its result figures.

The jobs of run_job_stress_active.bash each write their own DB
(plots/exploration_comparison_stress_active_<kernel>_<group>/...). This script
  1. merges them add-only into a fresh plots/exploration_comparison_stress_active/ DB
     (run_exploration_comparison.py --merge_from; the merged DB is rebuilt on every call),
  2. finds the (method, kernel) pairs that are COMPLETE (all shapes x variants) -- a preliminary
     call while jobs still run only shows complete methods, never partial means,
  3. writes the rank scorecard + summary figures (plot_exploration_summary.py, both kernels,
     belief metrics included) for the methods complete under every kernel,
  4. writes the per-family analysis per kernel (run_stress_test.py --parts analysis --kernel ...).

Usage (locally, after pulling the job DBs):
  python build_stress_active_results.py [--title_suffix "(preliminary)"]
"""
import argparse
import glob
import os
import shutil
import sqlite3
import subprocess
import sys

_here = os.path.dirname(os.path.abspath(__file__))
ALL_METHODS = ('unet630,dit630,old500,selfsup,lintsvec,linadam,smc,cgreedy,igreedy,'
               'tsp,tsp_fill,gpgoal,linray,rw,lawn')
TRUTH = os.path.join(_here, 'stress_shapes', 'stress_shapes.db')


def run(cmd):
    print('$', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=_here)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n_expected', type=int, default=252, help='Missions per (method, kernel) = shapes x variants.')
    p.add_argument('--title_suffix', type=str, default='')
    a = p.parse_args()
    out = os.path.join(_here, 'plots', 'exploration_comparison_stress_active')
    db = os.path.join(out, 'exploration_comparison_stress_active.db')
    if os.path.isdir(out):
        shutil.rmtree(out)                     # derived data only, rebuilt from the job DBs
    srcs = sorted(glob.glob(os.path.join(_here, 'plots', 'exploration_comparison_stress_active_*',
                                         'exploration_comparison_stress_active_*.db')))
    # a DB pulled while its job was writing can be malformed -> skip it (re-pull, then rerun)
    good = []
    for s in srcs:
        try:
            cs = sqlite3.connect(f'file:{s}?mode=ro', uri=True)
            ok = cs.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
            cs.close()
        except sqlite3.DatabaseError:
            ok = False
        if ok:
            good.append(s)
        else:
            print(f'WARNING: {os.path.relpath(s, _here)} is malformed (copied mid-write) -- skipped, re-pull it')
    srcs = good
    print('job DBs:', *[os.path.relpath(s, _here) for s in srcs], sep='\n  ')
    run([sys.executable, 'run_exploration_comparison.py', '--tag', 'stress_active', '--truth_db', TRUTH,
         '--split', 'stress', '--methods', ALL_METHODS, '--kernels', 'rbf,ak', '--n_variants', '2',
         '--no_plots', '--merge_from', ','.join(srcs)])
    c = sqlite3.connect(db)
    cnt = {(m, k): n for m, k, n in c.execute('SELECT method, kernel, count(*) FROM runs GROUP BY method, kernel')}
    complete = {k: [m for m in ALL_METHODS.split(',') if cnt.get((m, k), 0) >= a.n_expected] for k in ('rbf', 'ak')}
    partial = {k: [f'{m} ({cnt.get((m, k), 0)})' for m in ALL_METHODS.split(',')
                   if 0 < cnt.get((m, k), 0) < a.n_expected] for k in ('rbf', 'ak')}
    c.close()
    for k in ('rbf', 'ak'):
        print(f'{k}: complete {complete[k]}; partial {partial[k]}')
    both = [m for m in complete['rbf'] if m in complete['ak']]
    ext = os.path.join(out, 'extended')
    suffix = f' {a.title_suffix}' if a.title_suffix else ''
    if len(both) >= 2:
        run([sys.executable, 'plot_exploration_summary.py', '--dir', ext, '--db', db, '--methods', ','.join(both),
             '--auto_ticks', '--title',
             f'2D ACTIVE SENSING (target unknown): 126 stress shapes × 2 variants{suffix}'])
    elif len(complete['rbf']) >= 2:
        run([sys.executable, 'plot_exploration_summary.py', '--dir', ext, '--db', db, '--kernels', 'rbf',
             '--methods', ','.join(complete['rbf']), '--auto_ticks', '--title',
             f'2D ACTIVE SENSING (target unknown): 126 stress shapes × 2 variants, RBF only{suffix}'])
    for k in ('rbf', 'ak'):
        if len(complete[k]) < 2:
            continue
        # family analysis on a copy restricted to the complete methods of this kernel
        sub = os.path.join(out, f'complete_{k}.db')
        shutil.copy(db, sub)
        cs = sqlite3.connect(sub)
        keep = ','.join(f"'{m}'" for m in complete[k])
        cs.execute(f"DELETE FROM rounds WHERE run_id IN (SELECT id FROM runs WHERE kernel!='{k}' OR method NOT IN ({keep}))")
        cs.execute(f"DELETE FROM runs WHERE kernel!='{k}' OR method NOT IN ({keep})")
        cs.commit()
        cs.close()
        name = {'rbf': 'RBF', 'ak': 'Attentive-Kernel'}[k]
        run([sys.executable, 'run_stress_test.py', '--parts', 'analysis', '--mission_db', sub, '--kernel', k,
             '--out_dir', os.path.join(_here, 'results', f'stress_active_{k}'), '--mission_title',
             f'Stress test, ACTIVE SENSING (target unknown, {name} belief), 5 rounds, default budget{suffix}'])
        os.remove(sub)


if __name__ == '__main__':
    main()
