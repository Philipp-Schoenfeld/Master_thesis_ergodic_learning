"""Blind active-sensing missions under the equal-distance protocol (plan 02 P3-P6, P11, method set M1).

One mission = (kernel, shape, seed, method). Each mission reuses the existing replanning loop
`sample_annealed_mission.run_mission` (belief -> UCB target -> network / rays / baseline path ->
optional Adam-SVGD -> drive -> measure) and changes only what the protocol requires:

- P3  common truth-independent start per (shape, seed), uniform on [0.1, 0.9]^2, identical for all
      methods; the lawnmower starts there too and its approach to the first lane corner is driven
      and counted in round 1 (the sweep itself is not shortened).
- P4  separate random streams (`rng_streams`): start, measurement noise (indexed by observation
      number, so identical observation layouts get identical noise across methods), planner
      (network sampling, random walk, AK init), solver.
- P5  point sensor at fixed arc-length spacing ds along the driven path, continuing across round
      boundaries (replaces `measure` at every point + `thin(max_points=64)`); every observation is
      stored with its cumulative distance.
- P6  `seg_budget` L caps every round (lawnmower: one sweep ~L, not cut); missions run until the
      cumulative distance reaches D_max, at most `max_rounds` rounds (else administratively
      censored); kappa follows `kappa_schedule` over the nominal 12 rounds, then stays at kappa1.
- P10 measured planning time per round (GPU-synchronised stage timers of `run_mission`).
- P11 own run directory with `manifest.json` (config fingerprint, checkpoint and code hashes);
      resume only on an identical fingerprint; nothing outside the run directory is written.

Per mission the runner stores `<kernel>/<shape>/s<seed>__<method>.npz` (observations, per-round
mu/sd, realized lengths, timings, AK hyperparameters per round, driven path) and a small `.json`
summary; `rounds.csv` is compiled from all summaries at the end. `replay_belief(...)` rebuilds the
belief at any cumulative-distance horizon D from exactly the observations with cum_dist <= D (RBF
exact; AK causally with the hyperparameters of the last completed round, or the stored initial
state before the first round end: exact at round ends, no look-ahead in between).

    python research_2026_12/run_blind_missions.py --exp_id e1_smoke --shapes A \
        --methods old500@0,lawn --kernels rbf,ak --seeds 0 --max_rounds 2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_ARCH = _HERE.parent
_REPO = _ARCH.parent
_EVAL = _ARCH / 'evaluation_full_matrix'
for _p in (_EVAL / 'phase01_multisolver', _EVAL, _ARCH / 'exploration', _ARCH,
           _ARCH / 'ergodic_dataset_generator', _HERE):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from research_2026_12 import belief_metrics, fingerprint, horizons, rng_streams  # noqa: E402

DEFAULT_OUT_ROOT = _REPO / 'Kontext' / '2026-12-19_autonome_forschung' / 'runs'
NETS = ('old500', 'dit630', 'unet630', 'selfsup')
#: method set M1 (plan 02 section 1), in report order
M1 = tuple([f'{n}@0' for n in NETS] + [f'{n}+A25' for n in NETS]
           + ['lin+A100', 'lin+A500', 'lawn', 'rw', 'igreedy', 'cgreedy'])
#: reduced confirmation set M1c
M1C = ('dit630+A25', 'old500+A25', 'unet630+A25', 'lin+A100', 'lawn', 'igreedy')
PATH_BASELINES = ('lawn', 'rw', 'igreedy', 'cgreedy')
GRID = 64
W_OBSTACLE_SVGD = 1000.0      # same weight as run_exploration_comparison.W_OBSTACLE_SVGD


# ---------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------

def parse_method(name: str, refine_iters: int = 25) -> dict:
    """'old500@0' -> net raw (S1), 'old500+A25' -> net + Adam K=25, 'lin+A100' -> rays + Adam K=100,
    'lawn' / 'rw' / 'igreedy' / 'cgreedy' -> model-free path baselines."""
    if name in PATH_BASELINES:
        return dict(kind=name, model=None, iters=0)
    if '@' in name:
        model, it = name.split('@')
        if model not in NETS or it != '0':
            raise ValueError(f'unknown method {name!r}')
        return dict(kind='net', model=model, iters=0)
    if '+A' in name:
        src, it = name.split('+A')
        iters = int(it)
        if src == 'lin':
            return dict(kind='rays', model=None, iters=iters)
        if src in NETS:
            return dict(kind='net', model=src, iters=iters)
    raise ValueError(f'unknown method {name!r}')


def protocol_config(a) -> dict:
    """Everything that changes what a single mission computes (the fingerprint identity).
    The cell lists (methods, kernels, shapes, seeds) are not part of it: each mission is keyed
    by its own file name, so later invocations may add cells under the same protocol."""
    return dict(
        protocol='blind_missions_v1', family=a.family, shape_set=a.shape_set,
        start_box=[0.1, 0.9], seg_budget=a.seg_budget, d_max=a.d_max, max_rounds=a.max_rounds,
        nominal_rounds=a.nominal_rounds, kappa0=a.kappa0, kappa1=a.kappa1, ds=a.ds,
        sensor=dict(kind='point', noise_std=a.noise, truth_res=a.truth_res),
        belief=dict(grid=GRID, gp_noise=a.gp_noise, lengthscale=a.lengthscale, variance=1.0,
                    dtype='float64', ak_fit_iters=a.ak_fit_iters, prior_mean=0.0),
        planner=dict(n_init=a.n_init, cfm_steps=a.cfm_steps, cfg_weight=2.0, cutoff=0.2,
                     ray_walk_len=a.ray_walk_len, select_arclen=True, select_prefix=True,
                     greedy_sensor_radius=0.06),
        solver=dict(kind='AdamSvgd', beta=100.0, lr=2e-3, K=10, arclen_weights=True,
                    nxi=25, n_points=128, degree=5),
        obstacles=a.obstacles, w_obstacle=(W_OBSTACLE_SVGD if a.obstacles != 'none' else 0.0),
        device_type=('cuda' if str(a.device).startswith('cuda') else 'cpu'))


def kappas_for(a) -> list[float]:
    from common.acquisition import kappa_schedule
    return [float(kappa_schedule(min(r, a.nominal_rounds - 1), a.nominal_rounds, a.kappa0, a.kappa1))
            for r in range(a.max_rounds)]


def code_files() -> dict:
    files = {
        'run_blind_missions.py': _HERE / 'run_blind_missions.py',
        'rng_streams.py': _HERE / 'rng_streams.py', 'horizons.py': _HERE / 'horizons.py',
        'fingerprint.py': _HERE / 'fingerprint.py', 'belief_metrics.py': _HERE / 'belief_metrics.py',
        'sample_annealed_mission.py': _EVAL / 'sample_annealed_mission.py',
        'sample_annealed_mission_overview.py': _EVAL / 'sample_annealed_mission_overview.py',
        'mission_baselines.py': _EVAL / 'mission_baselines.py',
        'init_baselines.py': _EVAL / 'init_baselines.py',
        'variant_runner.py': _EVAL / 'variant_runner.py',
        'workspace_obstacles.py': _EVAL / 'workspace_obstacles.py',
        'apply_cfm_belief.py': _EVAL / 'apply_cfm_belief.py',
        'model_registry.py': _EVAL / 'phase01_multisolver' / 'model_registry.py',
        'run_phase2_pilot.py': _EVAL / 'phase01_multisolver' / 'run_phase2_pilot.py',
        'belief.py': _ARCH / 'exploration' / 'common' / 'belief.py',
        'ak_belief.py': _ARCH / 'exploration' / 'common' / 'ak_belief.py',
        'observation.py': _ARCH / 'exploration' / 'common' / 'observation.py',
        'adam_svgd.py': _ARCH / 'exploration' / 'common' / 'adam_svgd.py',
        'acquisition.py': _ARCH / 'exploration' / 'common' / 'acquisition.py',
        # W3-1r: further modules that change what a mission computes or how it is scored
        'common_metrics.py': _ARCH / 'exploration' / 'common' / 'metrics.py',
        'exploration_optimierung_mission.py': _ARCH / 'exploration_optimierung' / 'mission.py',
        'ergodic_energy_torch.py': _ARCH / 'ergodic_energy_torch.py',
        'metrics_explore_exploit.py': _EVAL / 'metrics_explore_exploit.py',
        'run_svgd_convergence.py': _EVAL / 'run_svgd_convergence.py',
        'selfsup_planner.py': _EVAL / 'selfsup_planner.py',
        'replay_belief_metrics.py': _HERE / 'replay_belief_metrics.py',
    }
    return {k: v for k, v in files.items() if v.is_file()}


def checkpoint_files() -> dict:
    from model_registry import CHECKPOINTS_2D
    return {n: CHECKPOINTS_2D[n] for n in NETS}


# ---------------------------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------------------------

def load_shape_set(shape_set: str, names: list[str] | None, truth_res: int):
    """-> list of (name, truth (R, R) float32 numpy, max-normalised)."""
    if shape_set == 'VAL':
        from model_registry import load_holdout_shapes
        shapes = load_holdout_shapes(25, resolution=truth_res)
    elif shape_set == 'CONF25':
        from research_2026_12 import confirm_shapes
        shapes = confirm_shapes.load_conf25(resolution=truth_res)
    else:
        raise NotImplementedError(f'shape set {shape_set!r}: stress set not wired yet (E1.7); '
                                  'stress_shapes.db is not present locally')
    if names:
        have = {n for n, _ in shapes}
        missing = [n for n in names if n not in have]
        if missing:
            raise KeyError(f'shapes not in {shape_set}: {missing}')
        shapes = [s for s in shapes if s[0] in names]
    return shapes


def truth_on_grid(truth: np.ndarray) -> np.ndarray:
    from replay_belief_metrics import resample_bilinear
    return resample_bilinear(np.asarray(truth, dtype=np.float64), GRID)


def common_start(rs: rng_streams.RngStreams, obst=None, max_tries: int = 1000) -> np.ndarray:
    """P3 start; with obstacles, deterministic redraws from 'aux:start_retry' (truth-independent)."""
    s = rs.start()
    if obst is None:
        return s
    import workspace_obstacles as wo
    rng = rs.numpy('aux:start_retry')
    for _ in range(max_tries):
        if float(wo.penetration(s[None], obst, inflated=True)[0]) <= 0.0:
            return s
        s = rng.uniform(0.1, 0.9, size=2)
    raise RuntimeError('no free start found')


# ---------------------------------------------------------------------------------------------
# Sensor (P5) and probes
# ---------------------------------------------------------------------------------------------

class SpacedSensor:
    """Point sensor at fixed arc-length spacing ds, continuing across rounds, noise indexed by
    observation number. `__call__(r, seg)` is the `observe_fn` of `run_mission`."""

    def __init__(self, truth: torch.Tensor, ds: float, noise: rng_streams.IndexedNoise):
        self.truth = truth.detach().float().cpu()
        self.ds, self.noise = float(ds), noise
        self.d_total, self.next_d = 0.0, float(ds)     # the start point itself is not measured
        self.xy, self.clean, self.val, self.cum, self.rnd = [], [], [], [], []
        self.round_len: list[float] = []

    @property
    def n_obs(self) -> int:
        return int(sum(len(c) for c in self.cum))

    def __call__(self, r, seg):
        from common.observation import sample_field
        path = seg.detach().cpu().double().numpy()
        length = horizons.polyline_length(path)
        pts, cum, self.next_d = horizons.spaced_points(path, self.ds, self.d_total, self.next_d)
        clean = (sample_field(self.truth.double(), torch.as_tensor(pts, dtype=torch.float64)).numpy()
                 if len(pts) else np.zeros(0))
        vals = self.noise.measure(clean, self.n_obs)
        self.xy.append(pts); self.clean.append(clean); self.val.append(vals); self.cum.append(cum)
        self.rnd.append(np.full(len(pts), r, dtype=np.int32))
        self.d_total += length
        self.round_len.append(length)
        return (torch.as_tensor(pts, dtype=torch.float64).reshape(-1, 2),
                torch.as_tensor(vals, dtype=torch.float64))

    def arrays(self) -> dict:
        cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)  # noqa: E731
        return dict(obs_xy=cat(self.xy, (0, 2)), obs_clean=cat(self.clean, (0,)),
                    obs_val=cat(self.val, (0,)), obs_cum_dist=cat(self.cum, (0,)),
                    obs_round=cat(self.rnd, (0,)).astype(np.int32))


class StartErrorProbe:
    """Transparent planner proxy that records the distance of every raw candidate's first point
    to the requested start (P8: stage S0 start error; `selfsup` ignores the start)."""

    def __init__(self, inner):
        object.__setattr__(self, '_inner', inner)
        object.__setattr__(self, '_start', None)
        object.__setattr__(self, 'errors', [])

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_inner'), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, '_inner'), name, value)

    def plan(self, parts, n_candidates, start=None, **kw):
        object.__setattr__(self, '_start', start)
        return self._inner.plan(parts, n_candidates=n_candidates, start=start, **kw)

    def render(self, cps):
        curves = self._inner.render(cps)
        if self._start is not None:
            err = (curves[:, 0].float() - self._start.to(curves.device).float()).norm(dim=-1)
            self.errors.append(err.detach().cpu().numpy())
        return curves


# ---------------------------------------------------------------------------------------------
# Method sources
# ---------------------------------------------------------------------------------------------

def lawn_fn(sweep_len: float, n_rounds: int, obst=None):
    """Lawnmower of plan M3 starting at the common start: round 0 = approach start -> first lane
    corner + the full first sweep (not shortened); later rounds as in the original."""
    from sample_annealed_mission_overview import lawnmower_round_fn
    base = lawnmower_round_fn(sweep_len, n_rounds)

    def fn(r, start, phi):
        pts = base(r, start, phi)
        if r == 0:
            pts = torch.cat([start.detach().cpu().float()[None], pts])
        if obst is not None:
            import workspace_obstacles as wo
            pts = torch.as_tensor(wo.detour_polyline(pts.double().numpy(), obst), dtype=torch.float32)
        return pts
    return fn


def rw_fn(walk_len: float, seed: int, obst=None):
    from common.metrics import trim_to_length

    def fn(r, start, phi):
        if obst is None:
            from init_baselines import random_walk_path
            walk = random_walk_path(n_points=2048, seed=seed * 1000 + r, start=start.detach().cpu())
        else:
            import workspace_obstacles as wo
            walk = wo.random_walk_path(obst, n_points=2048, seed=seed * 1000 + r,
                                       start=start.detach().cpu())
        return trim_to_length(walk, walk_len)
    return fn


class AdamBatch:
    """`bs.run` adapter: `run_phase2_pilot._AdamBatchWrapper` (AdamSvgd beta=100, arc-length
    weights), optionally with the obstacle hinge term."""

    def __init__(self, B_np, device, obst=None):
        from run_phase2_pilot import _AdamBatchWrapper
        self._w = _AdamBatchWrapper(B_np, device=device, arclen_weights=True)
        if obst is not None:
            from common.adam_svgd import AdamSvgd
            from ergodic_energy_torch import W_SMOOTH
            self._w.solver = AdamSvgd(B=self._w.B, K=10, device=device, w_smooth=W_SMOOTH, beta=100.0,
                                      lr=2e-3, arclen_weights=True, obstacles=obst,
                                      w_obstacle=W_OBSTACLE_SVGD)

    def run(self, *args, **kw):
        return self._w.run(*args, **kw)


class Context:
    """Objects shared by all missions of one invocation (lazy network loading)."""

    def __init__(self, a):
        import run_svgd_convergence as rsc
        from metrics_explore_exploit import ExploreExploitErgodic
        self.a, self.device = a, a.device
        self.ee = ExploreExploitErgodic(K=10, device=a.device)
        self.B_np = rsc.basis_matrix(rsc.NXI, rsc.N_POINTS, rsc.DEGREE)
        self.B32 = torch.as_tensor(self.B_np, dtype=torch.float32, device=a.device)
        self.n_points = rsc.N_POINTS
        self.kappas = kappas_for(a)
        self.obst = None
        if a.obstacles != 'none':
            import workspace_obstacles as wo
            self.obst = wo.make_obstacles(a.obstacles)
        self._planners: dict = {}
        self._adam = None

    def planner(self, model):
        if model not in self._planners:
            from model_registry import load_2d_planner
            kw = {} if model == 'selfsup' else dict(steps=self.a.cfm_steps)
            self._planners[model] = load_2d_planner(model, device=self.device, **kw)
        return self._planners[model]

    def adam(self):
        if self._adam is None:
            self._adam = AdamBatch(self.B_np, self.device, self.obst)
        return self._adam

    def mission_args(self, kernel):
        import sample_annealed_mission as sam
        import variant_runner as vr
        base, _, _ = vr.build_strategy_args(sam.STRATEGY_NAME, self.device)
        args = SimpleNamespace(**vars(base))
        args.belief_kernel, args.ak_fit_iters, args.np_ckpt = kernel, self.a.ak_fit_iters, None
        args.gp_noise = self.a.gp_noise
        return args


def method_sources(method: str, ctx: Context, pseed: int) -> dict:
    """run_mission keyword arguments of one method (planner / bs / init_fn / path_fn / budget)."""
    a, spec = ctx.a, parse_method(method)
    L, obst = float(a.seg_budget), ctx.obst
    kw = dict(planner=None, bs=None, n_iters=spec['iters'], seg_budget=L)
    if spec['kind'] == 'lawn':
        kw.update(path_fn=lawn_fn(L, a.max_rounds, obst), seg_budget=None)   # one full sweep per round
    elif spec['kind'] == 'rw':
        kw['path_fn'] = rw_fn(L, pseed, obst)
    elif spec['kind'] in ('igreedy', 'cgreedy'):
        if obst is not None:
            raise NotImplementedError(f'{method} has no obstacle avoidance (mission_baselines)')
        import mission_baselines as mb
        kw['path_fn'] = mb.greedy_gain_path_fn(L, pseed, source='var' if method == 'igreedy' else 'phi',
                                               sensor_radius=0.06)
    elif spec['kind'] == 'rays':
        if obst is None:
            from model_registry import make_linear_rays
            kw['init_fn'] = lambda r, st, ph: torch.from_numpy(make_linear_rays(
                st.detach().cpu().numpy(), a.n_init, ctx.n_points, walk_len=a.ray_walk_len))
        else:
            import workspace_obstacles as wo
            kw['init_fn'] = wo.ray_init_fn(a.n_init, a.ray_walk_len, ctx.n_points, obst)
        kw['bs'] = ctx.adam()
    else:
        kw['planner'] = StartErrorProbe(ctx.planner(spec['model']))
        if spec['iters'] > 0:
            kw['bs'] = ctx.adam()
    return kw


# ---------------------------------------------------------------------------------------------
# One mission
# ---------------------------------------------------------------------------------------------

def _sync(device):
    if str(device).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()


def run_one_mission(ctx: Context, kernel: str, shape: str, truth: np.ndarray, seed: int,
                    method: str, sources: dict | None = None) -> tuple[dict, dict]:
    """-> (arrays for the npz, summary dict). `sources` overrides `method_sources` (tests)."""
    import sample_annealed_mission as sam
    a, device = ctx.a, ctx.device
    rs = rng_streams.RngStreams(a.family, shape, seed)
    start = common_start(rs, ctx.obst)
    pseed = int(rs.seed_of('planner') % (2 ** 31 - 1))
    src = dict(sources) if sources is not None else method_sources(method, ctx, pseed)
    truth_t = torch.as_tensor(truth, dtype=torch.float32)
    truth64 = truth_on_grid(truth)
    sensor = SpacedSensor(truth_t, a.ds, rs.noise(a.noise))
    mus = [np.zeros((GRID, GRID), np.float32)]
    sds = [np.ones((GRID, GRID), np.float32)]
    rounds, ak_states = [], {}
    if kernel == 'ak':
        # initial (unfitted) AK state of the live belief, built by the same builder with the same
        # seed/device as in `run_mission`: the causal horizon replay uses it before the first
        # round end (fit_iters does not change the initialisation)
        import variant_runner as vr
        b0 = vr.build_belief(sam.CONDITION, truth_t.to(device), seed=pseed, device=device,
                             gp_noise=a.gp_noise, gp_lengthscale=0.08, dtype=torch.float64,
                             kernel='ak', ak_fit_iters=0)
        for k, v in b0.ak.state_dict().items():
            ak_states[f'ak_rinit__{k}'] = v.detach().cpu().numpy().copy()
        del b0
    stopped = dict(reason='max_rounds')

    def on_round(r, belief, segments, diag):
        mu, sd = belief.posterior_grid()
        mu = mu.detach().cpu().double().numpy()
        sd = sd.detach().cpu().double().numpy()
        row = belief_metrics.belief_row(mu, sd, truth64, mu_prev=mus[-1].astype(np.float64))
        mus.append(mu.astype(np.float32)); sds.append(sd.astype(np.float32))
        if kernel == 'ak':
            for k, v in belief.ak.state_dict().items():
                # .copy(): on CPU, .numpy() shares memory with the parameter, and the next
                # round's in-place Adam steps would overwrite this round's stored state
                ak_states[f'ak_r{r}__{k}'] = v.detach().cpu().numpy().copy()
        cum = sensor.d_total
        rounds.append(dict(
            round=r, kappa=ctx.kappas[r], realized_len=sensor.round_len[-1], cum_dist=cum,
            n_obs=sensor.n_obs, t_target=diag['t_target'], t_init=diag['t_init'],
            t_refine=diag['t_refine'], t_plan=diag['t_target'] + diag['t_init'] + diag['t_refine'],
            t_belief=diag['t_belief'], t_round=diag['t_round'],
            E_init_best=diag['E_init_best'], E_ref_best=diag['E_ref_best'],
            obs_viol_ref=diag.get('obs_viol_ref', float('nan')),
            obs_fallback=diag.get('obs_fallback', float('nan')), **row))
        if cum >= a.d_max - 1e-9:
            stopped['reason'] = 'd_max'
            return True
        return None

    _sync(device)
    t0 = time.perf_counter()
    planner = src.pop('planner', None)
    bs = src.pop('bs', None)
    n_iters = src.pop('n_iters', 0)
    seg_budget = src.pop('seg_budget', a.seg_budget)
    segs, _, _ = sam.run_mission(
        f'{kernel}/{shape}/s{seed}/{method}', truth_t.to(device), planner, bs, ctx.ee, ctx.B32,
        ctx.mission_args(kernel), device, n_rounds=a.max_rounds, n_init=a.n_init, n_iters=n_iters,
        kappas=ctx.kappas, start_pos=tuple(float(v) for v in start), seed=pseed, cutoff=0.2,
        on_round=on_round, seg_budget=seg_budget, select_arclen=True, select_prefix=True,
        obstacles=ctx.obst, observe_fn=sensor, **src)
    _sync(device)
    wall = time.perf_counter() - t0

    path = torch.cat([s.detach().cpu().float() for s in segs]).numpy()
    path_round = np.concatenate([np.full(len(s), i, np.int32) for i, s in enumerate(segs)])
    lens = np.array([r['realized_len'] for r in rounds])
    budgets = np.full(len(rounds), float(a.seg_budget))
    if method == 'lawn' and len(rounds):
        budgets[0] += float(np.linalg.norm(start - np.array([0.06, 0.06])))   # approach (P3)
    conf = horizons.budget_conformity(lens, budgets, tol=0.95)
    probe = planner if isinstance(planner, StartErrorProbe) else None
    start_err = (np.stack([np.asarray(e) for e in probe.errors]) if probe and probe.errors
                 else np.zeros((0, a.n_init)))
    arrays = dict(sensor.arrays(), mu=np.stack(mus), sd=np.stack(sds), start=start.astype(np.float64),
                  path_xy=path, path_round=path_round, start_err_raw=start_err.astype(np.float32),
                  **{k: np.asarray([r[k] for r in rounds], dtype=np.float64) for k in
                     ('realized_len', 'cum_dist', 'kappa', 't_plan', 't_belief', 't_round',
                      'E_init_best', 'E_ref_best')},
                  **ak_states)
    summary = dict(kernel=kernel, shape=shape, seed=seed, method=method, start=start.tolist(),
                   planner_seed=pseed,
                   n_rounds=len(rounds), final_cum_dist=float(sensor.d_total), n_obs=sensor.n_obs,
                   stop_reason=stopped['reason'], admin_censored=stopped['reason'] != 'd_max',
                   budget_conforming_frac=conf['fraction'], wall_s=wall,
                   start_err_raw_median=(float(np.median(start_err)) if start_err.size else None),
                   rounds=rounds)
    return arrays, summary


# ---------------------------------------------------------------------------------------------
# Horizon replay (P6)
# ---------------------------------------------------------------------------------------------

def make_belief(kernel: str, gp_noise: float, lengthscale: float, device='cpu', ak_state=None):
    from common.belief import GPBelief
    kw = dict(grid_res=GRID, lengthscale=lengthscale, variance=1.0, noise=gp_noise,
              device=device, dtype=torch.float64)
    if kernel == 'rbf':
        return GPBelief(**kw)
    from common.ak_belief import AKBelief
    b = AKBelief(fit_iters=0, seed=0, **kw)
    if ak_state is not None:
        b.ak.load_state_dict({k: torch.as_tensor(v) for k, v in ak_state.items()})
    return b


def ak_state_of_round(rec, r) -> dict:
    """Stored AK state at the end of round r (int), or the initial state (r='init')."""
    pre = f'ak_r{r}__'
    state = {k[len(pre):]: rec[k] for k in rec.keys() if k.startswith(pre)}
    if not state:
        raise KeyError(f'no stored AK state {pre!r} (missions written before W3-1r lack ak_rinit)')
    return state


def ak_state_round_for(cum_end, D: float, rule: str = 'causal'):
    """Which stored AK state the horizon replay at distance D uses.

    'causal' (default, W3-1r): the state of the last completed round with cum_end <= D, i.e.
    hyperparameters fitted only on observations at or before D ('init' before the first round
    end). Exact at round ends, no look-ahead in between.
    'next_end' (sensitivity only): the state at the end of the round containing D, fitted on up to
    one round of observations beyond D (the W3-1 behaviour)."""
    cum_end = np.asarray(cum_end, dtype=np.float64)
    if rule == 'causal':
        n_done = int(np.searchsorted(cum_end, D + 1e-9, side='right'))
        return 'init' if n_done == 0 else n_done - 1
    if rule == 'next_end':
        return min(int(np.searchsorted(cum_end, D - 1e-9, side='left')), cum_end.size - 1)
    raise ValueError(f'unknown AK state rule {rule!r}')


def replay_belief(rec, D: float, kernel: str, gp_noise: float, lengthscale: float, device='cpu',
                  ak_rule: str = 'causal'):
    """Belief (mu, sd) on the 64x64 grid at cumulative distance D from the observations with
    cum_dist <= D. Returns None beyond the realized distance (censored). AK: hyperparameters per
    `ak_state_round_for(..., ak_rule)`."""
    from common.belief import GPBelief
    cum_end = np.asarray(rec['cum_dist'])
    if cum_end.size == 0 or D > cum_end[-1] + 1e-9:
        return None
    m = horizons.observation_mask(rec['obs_cum_dist'], D + 1e-9)   # spaced_points' 1e-9 slack
    ak_state = None
    if kernel == 'ak' and m.any():
        ak_state = ak_state_of_round(rec, ak_state_round_for(cum_end, D, ak_rule))
    b = make_belief(kernel, gp_noise, lengthscale, device, ak_state)
    if m.any():
        GPBelief.observe(b, torch.as_tensor(rec['obs_xy'][m]), torch.as_tensor(rec['obs_val'][m]))
    mu, sd = b.posterior_grid()
    return mu.cpu().numpy(), sd.cpu().numpy()


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------

def mission_paths(run_dir: pathlib.Path, kernel, shape, seed, method):
    safe = lambda s: ''.join(c if (c.isalnum() or c in '-_') else '_' for c in str(s))  # noqa: E731
    d = run_dir / 'missions' / kernel / safe(shape)
    stem = f's{seed}__{safe(method)}'
    return d / f'{stem}.npz', d / f'{stem}.json'


def save_mission(npz_path: pathlib.Path, json_path: pathlib.Path, arrays: dict, summary: dict):
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = npz_path.with_name(npz_path.stem + f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, npz_path)
    tmpj = json_path.with_suffix(f'.{os.getpid()}.tmp')
    tmpj.write_text(json.dumps(summary, indent=1), encoding='utf-8')
    os.replace(tmpj, json_path)        # written last: its presence marks a complete mission


def compile_rounds_csv(run_dir: pathlib.Path) -> pathlib.Path | None:
    rows = []
    for jp in sorted((run_dir / 'missions').rglob('*.json')):
        s = json.loads(jp.read_text(encoding='utf-8'))
        for r in s['rounds']:
            rows.append(dict(kernel=s['kernel'], shape=s['shape'], seed=s['seed'], method=s['method'],
                             admin_censored=int(s['admin_censored']), **r))
    if not rows:
        return None
    out = run_dir / 'rounds.csv'
    with out.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return out


def build_parser():
    p = argparse.ArgumentParser(description='Blind active-sensing missions (equal-distance protocol, '
                                            'plan 02 P3-P6, P11).')
    p.add_argument('--exp_id', required=True, help='Run directory name under --out_root.')
    p.add_argument('--out_root', default=str(DEFAULT_OUT_ROOT))
    p.add_argument('--family', default='E1', help='Pairing key of the random streams (P4).')
    p.add_argument('--methods', default=','.join(M1),
                   help="Comma list; 'M1' / 'M1c' expand to the plan's sets.")
    p.add_argument('--kernels', default='rbf,ak')
    p.add_argument('--shape_set', default='VAL', choices=['VAL', 'CONF25', 'stress'])
    p.add_argument('--shapes', default='', help='Comma list of shape names (default: whole set).')
    p.add_argument('--seeds', default='0,1,2')
    p.add_argument('--seg_budget', type=float, default=5.0)
    p.add_argument('--d_max', type=float, default=60.0)
    p.add_argument('--max_rounds', type=int, default=20)
    p.add_argument('--nominal_rounds', type=int, default=12)
    p.add_argument('--kappa0', type=float, default=3.0)
    p.add_argument('--kappa1', type=float, default=0.3)
    p.add_argument('--ds', type=float, default=5.0 / 64)
    p.add_argument('--noise', type=float, default=0.05, help='Measurement noise std.')
    p.add_argument('--gp_noise', type=float, default=0.05)
    p.add_argument('--lengthscale', type=float, default=0.08)
    p.add_argument('--ak_fit_iters', type=int, default=200)
    p.add_argument('--truth_res', type=int, default=96)
    p.add_argument('--n_init', type=int, default=16)
    p.add_argument('--cfm_steps', type=int, default=16)
    p.add_argument('--ray_walk_len', type=float, default=6.1)
    p.add_argument('--obstacles', default='none', choices=['none', 'dice6'])
    p.add_argument('--max_minutes', type=float, default=None,
                   help='Stop starting new missions after this wall time (resume later).')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry_run', action='store_true', help='Print the cell list and exit.')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


def expand_methods(s: str) -> list[str]:
    out = []
    for m in [x.strip() for x in s.split(',') if x.strip()]:
        out.extend(M1 if m == 'M1' else M1C if m == 'M1c' else [m])
    for m in out:
        parse_method(m)
    return out


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    methods = expand_methods(a.methods)
    kernels = [k.strip() for k in a.kernels.split(',') if k.strip()]
    if any(k not in ('rbf', 'ak') for k in kernels):
        raise ValueError(f'kernels must be rbf/ak, got {kernels}')
    if abs(a.lengthscale - 0.08) > 1e-12:
        # run_mission builds the live belief with gp_lengthscale=0.08 (hard-coded); another value
        # would only reach the manifest and the replay, not the missions (W3-1r finding)
        raise ValueError('--lengthscale must stay 0.08: run_mission hard-codes the live RBF lengthscale')
    seeds = [int(s) for s in a.seeds.split(',') if s.strip()]
    names = [s.strip() for s in a.shapes.split(',') if s.strip()] or None
    shapes = load_shape_set(a.shape_set, names, a.truth_res)
    cells = [(k, sh, sd, m) for k in kernels for sh, _ in shapes for sd in seeds for m in methods]
    run_dir = pathlib.Path(a.out_root) / a.exp_id
    print(f'[blind] {len(cells)} missions -> {run_dir}', flush=True)
    if a.dry_run:
        for c in cells[:20]:
            print('   ', c)
        return 0
    if run_dir.resolve().is_relative_to((_REPO / 'transfer').resolve()):
        raise ValueError('refusing to write into the transfer/ archive')
    config = protocol_config(a)
    if a.shape_set == 'CONF25':
        from research_2026_12 import confirm_shapes
        full = load_shape_set('CONF25', None, a.truth_res) if names else shapes
        config['truth_sha256'] = confirm_shapes.hashes(full)
    fingerprint.prepare_run_dir(run_dir, config, checkpoints=checkpoint_files(),
                                code_files=code_files(), resume=a.resume,
                                extra=dict(note='cell lists per invocation in invocations.jsonl'))
    with (run_dir / 'invocations.jsonl').open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), methods=methods,
                                 kernels=kernels, seeds=seeds, shapes=[s for s, _ in shapes],
                                 max_minutes=a.max_minutes, argv=sys.argv[1:])) + '\n')
    ctx = Context(a)
    truths = dict(shapes)
    t_start, done, skipped, n_new = time.perf_counter(), 0, 0, 0
    budget_hit = False
    for (kernel, shape, seed, method) in cells:
        npz_p, json_p = mission_paths(run_dir, kernel, shape, seed, method)
        if json_p.is_file():
            skipped += 1
            continue
        if a.max_minutes is not None and (time.perf_counter() - t_start) / 60.0 > a.max_minutes:
            budget_hit = True
            break
        arrays, summary = run_one_mission(ctx, kernel, shape, truths[shape], seed, method)
        summary['process_mission_index'] = n_new        # 0 = includes warm-up (P10)
        save_mission(npz_p, json_p, arrays, summary)
        n_new += 1
        done += 1
        print(f'[blind] done {kernel}/{shape}/s{seed}/{method}: rounds={summary["n_rounds"]} '
              f'D={summary["final_cum_dist"]:.1f} n_obs={summary["n_obs"]} '
              f'H={summary["rounds"][-1]["hellinger"]:.3f} wall={summary["wall_s"]:.1f}s', flush=True)
    csv_path = compile_rounds_csv(run_dir)
    status = dict(total=len(cells), new=done, skipped_existing=skipped, budget_hit=budget_hit,
                  complete=(done + skipped == len(cells)), rounds_csv=str(csv_path) if csv_path else None,
                  minutes=(time.perf_counter() - t_start) / 60.0)
    (run_dir / 'status.json').write_text(json.dumps(status, indent=1), encoding='utf-8')
    print(f'[blind] status: {status}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
