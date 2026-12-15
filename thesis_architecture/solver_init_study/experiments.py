r"""
experiments.py -- the experiment catalogue W1..W8 as lists of tasks
=====================================================================
  W1  initialisation dependence: 8 targets x 11 inits x 9 optimisers x 10 seeds, 1000 iterations,
      default hyper-parameters. Convergence traces (erg, hellinger, wall time) at log-spaced
      checkpoints are recorded for every run -> W3 is read from the same runs.
  W2  missed modes: farmode_<d> (third mode at distance d = 0.15 .. 0.7 from the "near line"),
      inits near_line / line_sun / tsp, all optimisers, 10 seeds; far-mode time / mass ratio.
  W3  convergence cost: traces of W1, plus scaling sweeps (Fourier modes K, control points nxi)
      on sun_gmm3 / A, inits line_sun / tsp, 3 seeds.
  W4  replanning: base target -> belief update (abrupt 'newmode' / gradual 'shift'); phase 2
      starts from the previous plan ('warm'), from line_sun (cold) or from tsp (informed);
      quality vs. iteration / time budget; 10 seeds.
  W5  smoothness vs. ergodicity: acceleration (order 2) and jerk (order 3) weight sweeps for
      fourier_gn / tsvec / kernel_erg / svgd; does the init dependence grow with the weight?
  W6  hyper-parameters, one at a time around the defaults: step size, kernel bandwidth, particle
      count, temperature, damping, CE sigma0 / population; inits line_sun / point / tsp.
  W7  symmetry and start position (SMC, HEDAC): symmetric targets, start at the symmetry centre,
      on a mirror axis, on a diagonal, generic; perturbations delta of the start.
  W8  finite horizon: E(T) of SMC / HEDAC along the horizon vs. optimised trajectories of matched
      path length (velocity-penalty sweep of the optimisers).
"""
from dataclasses import dataclass
from typing import Optional, Tuple

from . import inits as I
from . import solvers as S
from . import targets as T

SEEDS = tuple(range(10))
N_ITERS = 1000


@dataclass(frozen=True)
class Task:
    exp: str
    kind: str                      # 'opt' | 'replan' | 'feedback'
    target: str
    init: str                      # init name; feedback: start name
    solver: str
    hp: Tuple = ()                 # sorted ((key, value), ...) overrides of the solver defaults
    seeds: Tuple = SEEDS
    n_iters: int = N_ITERS
    budget: float = 0.0            # feedback: path budget
    delta: float = 0.0             # feedback: start perturbation

    @property
    def hp_dict(self):
        return dict(self.hp)

    @property
    def hp_tag(self):
        return ';'.join(f'{k}={v:g}' if isinstance(v, float) else f'{k}={v}' for k, v in self.hp)

    @property
    def id(self):
        s = f'{self.exp}|{self.kind}|{self.target}|{self.init}|{self.solver}|{self.hp_tag}|n{self.n_iters}'
        if self.kind == 'feedback':
            s += f'|b{self.budget:g}|d{self.delta:g}'
        return s + f'|s{min(self.seeds)}-{max(self.seeds)}x{len(self.seeds)}'


def _hp(**kw):
    return tuple(sorted(kw.items()))


def _opt(solvers):
    """Only the trajectory optimisers have an initialisation (SMC / HEDAC: W7, W8)."""
    return [s for s in solvers if s in S.OPTIMISERS]


def w1(solvers):
    return [Task('W1', 'opt', t, i, s) for t in T.W1_TARGETS for i in I.INITS for s in _opt(solvers)]


def w2(solvers):
    return [Task('W2', 'opt', t, i, s) for t in T.W2_TARGETS for i in ('near_line', 'line_sun', 'tsp')
            for s in _opt(solvers)]


W3_SWEEPS = {
    'K': ((5, 16, 24), ('fourier_gd', 'fourier_gn', 'svgd', 'tsvec', 'ce')),
    'nxi': ((12, 50), ('fourier_gn', 'tsvec', 'kernel_erg')),
}


def w3(solvers):
    out = []
    for key, (values, sols) in W3_SWEEPS.items():
        for s in sols:
            if s not in solvers:
                continue
            for v in values:
                for t in ('sun_gmm3', 'A'):
                    for i in ('line_sun', 'tsp'):
                        out.append(Task('W3', 'opt', t, i, s, _hp(**{key: v}), seeds=(0, 1, 2)))
    return out


W4_SOLVERS = S.OPTIMISERS


def w4(solvers):
    return [Task('W4', 'replan', f'{b}+{c}', 'phase2', s) for b in T.W4_BASES for c in ('newmode', 'shift')
            for s in solvers if s in W4_SOLVERS]


W5_SOLVERS = ('fourier_gn', 'tsvec', 'kernel_erg', 'svgd')
W5_ACC = (0.0, 1.5, 5.0, 50.0, 150.0, 500.0)          # 15 = the default, taken from W1
W5_JERK = (0.003, 0.01, 0.03, 0.1, 0.3)


def w5(solvers):
    out = []
    for s in W5_SOLVERS:
        if s not in solvers:
            continue
        for t in ('sun_gmm3', 'A', 'korean_5'):
            for i in ('line_sun', 'tsp', 'random_smooth'):
                for w in W5_ACC:
                    out.append(Task('W5', 'opt', t, i, s, _hp(w_smooth=w, smooth_order=2), seeds=tuple(range(5))))
                for w in W5_JERK:
                    out.append(Task('W5', 'opt', t, i, s, _hp(w_smooth=w, smooth_order=3), seeds=tuple(range(5))))
    return out


W6_SWEEPS = {
    'tsvec': {'tau': (0.03, 0.3), 'kernel_len': (0.02, 0.1, 0.2), 'beta': (1.0, 10.0),
              'damping': (0.01, 1.0), 'particles': (4, 64)},
    'svgd': {'lr': (5e-4, 8e-3), 'beta': (1.0, 10.0), 'particles': (4, 64)},
    'kernel_erg': {'bandwidth': (0.01, 0.03, 0.05, 0.1), 'lr': (5e-4, 8e-3)},
    'mmd': {'bandwidth': (0.02, 0.1), 'n_samples': (256,)},
    'ce': {'sigma0': (0.01, 0.15, 0.3), 'pop': (16, 256)},
    'fourier_gd': {'lr': (5e-4, 8e-3)},
    'sun_sinkhorn': {'step': (0.0025, 0.01)},
}


def w6(solvers):
    out = []
    for s, sweeps in W6_SWEEPS.items():
        if s not in solvers:
            continue
        for key, values in sweeps.items():
            for v in values:
                for t in ('sun_gmm3', 'A', 'ring'):
                    for i in ('line_sun', 'point', 'tsp'):
                        out.append(Task('W6', 'opt', t, i, s, _hp(**{key: v}), seeds=tuple(range(5))))
    return out


W7_DELTAS = (0.0, 1e-6, 1e-3, 1e-2)
W7_BUDGET = 8.0


def w7(solvers):
    out = []
    for s in S.FEEDBACK:
        if s not in solvers:
            continue
        for t in T.W7_TARGETS:
            for start in T.SYMMETRY_STARTS:
                for d in W7_DELTAS:
                    seeds = (0,) if d == 0.0 else tuple(range(5))
                    out.append(Task('W7', 'feedback', t, start, s, seeds=seeds, n_iters=0, budget=W7_BUDGET, delta=d))
    return out


W8_TARGETS = ('sun_gmm3', 'blobs_75_25', 'quad4', 'A')
W8_BUDGET = 16.0
W8_EVAL = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0)
W8_VEL = (1e2, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7)
W8_OPT = ('fourier_gn', 'tsvec', 'kernel_erg')


def w8(solvers):
    out = []
    for t in W8_TARGETS:
        for s in S.FEEDBACK:
            if s in solvers:
                out.append(Task('W8', 'feedback', t, 'x0', s, seeds=tuple(range(5)), n_iters=0,
                                budget=W8_BUDGET, delta=1e-3))
        for s in W8_OPT:
            if s not in solvers:
                continue
            for i in ('line_sun', 'tsp'):
                for w in W8_VEL:
                    out.append(Task('W8', 'opt', t, i, s, _hp(w_smooth=w, smooth_order=1), seeds=tuple(range(5))))
    return out


def stress(solvers):
    """S: systematic stress tests (targets.STRESS_FAMILIES, 7 families x 3 levels): every optimiser from
    every init (10 seeds, 1000 iterations, defaults) like W1, plus SMC / HEDAC from the family's start
    (5 seeds, start perturbed by 1e-3 so that the ring centre is not an exact symmetry point)."""
    out = [Task('S', 'opt', t, i, s) for t in T.STRESS_TARGETS for i in I.INITS for s in _opt(solvers)]
    out += [Task('S', 'feedback', t, 'x0', s, seeds=tuple(range(5)), n_iters=0, budget=8.0, delta=1e-3)
            for t in T.STRESS_TARGETS for s in S.FEEDBACK if s in solvers]
    return out


EXPERIMENTS = {'W1': w1, 'W2': w2, 'W3': w3, 'W4': w4, 'W5': w5, 'W6': w6, 'W7': w7, 'W8': w8, 'S': stress}
ALL_SOLVERS = S.OPTIMISERS + S.FEEDBACK


def tasks(exps, solvers=ALL_SOLVERS):
    out = []
    for e in exps:
        out += EXPERIMENTS[e](tuple(solvers))
    return out


def smoke_tasks():
    """A handful of tiny tasks covering every code path (kinds, swarm / independent, Sun, W4)."""
    small = (0, 1)
    out = [Task('W1', 'opt', 'sun_gmm3', 'line_sun', s, seeds=small, n_iters=20) for s in S.OPTIMISERS]
    out += [Task('W1', 'opt', 'A', 'point', 'tsvec', _hp(particles=4), seeds=small, n_iters=20),
            Task('W2', 'opt', 'farmode_0.6', 'near_line', 'fourier_gn', seeds=small, n_iters=20),
            Task('W4', 'replan', 'sun_gmm3+newmode', 'phase2', 'fourier_gn', seeds=small, n_iters=20),
            Task('W4', 'replan', 'blobs_75_25+shift', 'phase2', 'svgd', _hp(particles=4), seeds=small, n_iters=20),
            Task('W7', 'feedback', 'quad4', 'axis', 'smc', seeds=(0,), n_iters=0, budget=2.0, delta=0.0),
            Task('W7', 'feedback', 'ring', 'centre', 'hedac', seeds=small, n_iters=0, budget=2.0, delta=1e-3),
            Task('W8', 'feedback', 'sun_gmm3', 'x0', 'smc', seeds=small, n_iters=0, budget=4.0, delta=1e-3),
            Task('W8', 'opt', 'sun_gmm3', 'tsp', 'fourier_gn', _hp(w_smooth=1e5, smooth_order=1), seeds=small, n_iters=20)]
    return out
