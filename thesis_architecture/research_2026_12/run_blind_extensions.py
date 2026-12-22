"""E1.4 / E1.5 extensions of the blind mission runner and of the H_ref survey (plan section 1).

`run_blind_missions.py` and `as_reference.py` are frozen while queued runs depend on their hashes, so
the additional cells live here. Protocol, random streams (family E1), outputs and CLI are those of the
wrapped scripts; starts, noise and planner seeds are therefore paired with E1.1.

Additional methods (E1.4, prior x refinement factorial):
    lin@0        solver state 0 of 16 rays (B-spline fit, rounded corners), best by the planning
                 objective, no solver steps; E_init_best is that of the unfitted rays
    <src>+T<k>   TSVEC, beta = 100, coupled 16-candidate swarm, arc-length weights
    <src>+U<k>   TSVEC, beta = 1, uncoupled candidates (damped Gauss-Newton), arc-length weights
    <src>+S<k>   Sun FM-Stein (native point-mass LQR objective, target = density grid)
with <src> = lin or a network. `<src>+A<k>` (Adam-SVGD) is already supported by the base runner.

Additional behaviour with obstacles (E1.5): igreedy / cgreedy plan on fields that are 0 inside the
inflated obstacles, and their polyline is routed around the obstacles like the lawnmower's.

    python research_2026_12/run_blind_extensions.py missions --exp_id e1_4_factorial_val --methods lin@0,lin+A25
    python research_2026_12/run_blind_extensions.py href --obstacles dice6 --exp_id e1_0_href_val_dice6

`href --obstacles` drives the dense survey around the obstacles, from the obstacle-aware mission start:
H_ref is then the belief error attainable without entering the obstacles.
"""
from __future__ import annotations

import argparse
import contextlib
import pathlib
import re
import sys
from types import SimpleNamespace

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import run_blind_missions as rbm  # noqa: E402  (also sets sys.path)
from research_2026_12 import as_reference as asr  # noqa: E402
import model_registry  # noqa: E402,F401  (puts bsplinax-main on sys.path)

# The two TSVEC settings of E2.1-T ('b100' and 'free'); both run, so neither is picked after the fact.
TSVEC = dict(tsvec=dict(beta=100.0, kernel='fixed'), tsvec_free=dict(beta=1.0, kernel='none'))
EXTENSION = dict(version='blind_extensions_v1',
                 tsvec=dict(settings=TSVEC, K=10, arclen_weights=True),
                 sun=dict(objective='native_LQR', target='density_grid'),
                 greedy_obstacles='masked_fields+detour_polyline')
_SOLVER_RE = re.compile(r'(?P<src>\w+)\+(?P<solver>[TUS])(?P<k>[1-9]\d*)')
_base_parse, _base_sources = rbm.parse_method, rbm.method_sources
_base_code, _base_config, _base_start = rbm.code_files, rbm.protocol_config, rbm.common_start


def parse_method(name: str, refine_iters: int = 25) -> dict:
    if name == 'lin@0':
        return dict(kind='rays', model=None, iters=0)
    m = _SOLVER_RE.fullmatch(name)
    if m is None:
        return _base_parse(name, refine_iters)
    if m['src'] != 'lin' and m['src'] not in rbm.NETS:
        raise ValueError(f'unknown method {name!r}')
    return dict(kind='rays' if m['src'] == 'lin' else 'net', model=None if m['src'] == 'lin' else m['src'],
                iters=int(m['k']), solver={'T': 'tsvec', 'U': 'tsvec_free', 'S': 'sun'}[m['solver']])


def obstacle_greedy_fn(base, obst):
    """Greedy path source that neither values nor crosses the inflated obstacles."""
    import workspace_obstacles as wo

    def fn(r, start, phi, mu=None, sd=None):
        pts = base(r, start, wo.mask_density(phi, obst), mu=mu, sd=wo.mask_density(sd, obst))
        return torch.as_tensor(wo.detour_polyline(pts.double().numpy(), obst), dtype=torch.float32)
    fn.wants_belief = True
    return fn


def _density_grid(phi):
    return phi.detach().cpu().numpy().astype(np.float32)


def method_sources(method: str, ctx, pseed: int) -> dict:
    spec = parse_method(method)
    if spec['kind'] in ('igreedy', 'cgreedy') and ctx.obst is not None:
        import mission_baselines as mb
        L = float(ctx.a.seg_budget)
        base = mb.greedy_gain_path_fn(L, pseed, source='var' if spec['kind'] == 'igreedy' else 'phi',
                                      sensor_radius=0.06)
        return dict(planner=None, bs=None, n_iters=0, seg_budget=L, path_fn=obstacle_greedy_fn(base, ctx.obst))
    if 'solver' not in spec and method != 'lin@0':
        return _base_sources(method, ctx, pseed)
    # Same candidate source as the matching Adam cell; only the solver differs.
    src = 'lin' if spec['kind'] == 'rays' else spec['model']
    kw = _base_sources(f'{src}+A{max(1, spec["iters"])}', ctx, pseed)
    kw.update(n_iters=spec['iters'], bs=None)
    if 'solver' in spec:
        if ctx.obst is not None:
            raise NotImplementedError('TSVEC / Sun cells are defined without obstacles only (E1.4)')
        if spec['solver'] in TSVEC:
            from svgd_batched import BatchedTsvecSvgdTorch
            kw['bs'] = BatchedTsvecSvgdTorch(ctx.B_np, device=ctx.device, K=10, arclen_weights=True,
                                             **TSVEC[spec['solver']])
        else:
            from run_phase2_pilot import _SunBatchWrapper
            kw.update(bs=_SunBatchWrapper(ctx.B_np, device=ctx.device), target_fn=_density_grid)
    return kw


def code_files() -> dict:
    files = dict(_base_code(), **{
        'run_blind_extensions.py': pathlib.Path(__file__).resolve(),
        'svgd_batched.py': rbm._EVAL / 'svgd_batched.py',
        'tsvec_svgd.py': rbm._ARCH / 'exploration' / 'common' / 'tsvec_svgd.py',
        'sun_refine.py': rbm._ARCH / 'exploration' / 'common' / 'sun_refine.py'})
    missing = [k for k, v in files.items() if not v.is_file()]
    if missing:
        raise FileNotFoundError(f'cannot fingerprint {missing}')
    return files


def protocol_config(a) -> dict:
    return dict(_base_config(a), extension=EXTENSION)


@contextlib.contextmanager
def _patched(module, **attrs):
    old = {k: getattr(module, k) for k in attrs}
    try:
        for k, v in attrs.items():
            setattr(module, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


def run_missions(argv) -> int:
    with _patched(rbm, parse_method=parse_method, method_sources=method_sources,
                  code_files=code_files, protocol_config=protocol_config):
        return rbm.main(argv)


def detour_boustrophedon(obst):
    import workspace_obstacles as wo
    base = asr.boustrophedon

    def path(spacing, start):
        return wo.detour_polyline(base(spacing, start), obst)
    return path


def run_href(argv) -> int:
    p = argparse.ArgumentParser(prog='run_blind_extensions.py href', description='Obstacle-aware H_ref survey; '
                                'all further options are those of as_reference.py.')
    p.add_argument('--obstacles', required=True, choices=['dice6'])
    a, rest = p.parse_known_args(argv)
    import workspace_obstacles as wo
    obst = wo.make_obstacles(a.obstacles)

    def prepare(run_dir, config, **kw):
        return prepare_run_dir(run_dir, dict(config, obstacles=a.obstacles), **kw)
    prepare_run_dir = asr.fingerprint.prepare_run_dir
    with _patched(rbm, code_files=code_files, common_start=lambda rs, _obst=None: _base_start(rs, obst)), \
            _patched(asr, boustrophedon=detour_boustrophedon(obst),
                     fingerprint=SimpleNamespace(prepare_run_dir=prepare)):
        return asr.main(rest)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                epilog='Options after the command are passed to the wrapped script.')
    p.add_argument('command', choices=['missions', 'href'])
    a = p.parse_args(argv[:1] or ['--help'])
    return (run_missions if a.command == 'missions' else run_href)(argv[1:])


if __name__ == '__main__':
    raise SystemExit(main())
