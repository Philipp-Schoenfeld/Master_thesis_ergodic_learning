"""W6 variants V2 (cheaper inference) and V3 (belief guidance), wrapped around the locked runners.

`run_prior_quality.py`, `time_end_to_end.py` and `run_blind_missions.py` stay unchanged; targets, starts,
particles, latent noise and planner seeds are theirs, so every variant is paired with the stored runs.

V2, commands `curves` and `timing` (additional --methods, network = old500, dit630 or unet630):
    <net>_c2   Euler, CFG 2, conditioning cached once per planning call (same curves, only faster)
    <net>_c1   Euler, CFG 1 (one conditional forward pass per step), cached conditioning

V3, command `missions` (additional --methods, network as above):
    <net>g1@0, <net>g1+A25   sampling guided by the planning target and the GP information term (beta = 1)
    <net>g0@0, <net>g0+A25   the same guidance without the information term (beta = 0)
Guidance strength and schedule are the defaults of run_mission_eval.py, fixed before any run.

    python research_2026_12/run_w6.py curves --exp_id e6_2_c1_conf --shape_set CONF25 --methods dit630,dit630_c1 ...
    python research_2026_12/run_w6.py missions --exp_id e6_3_guided_val --methods dit630g1@0,dit630g0@0 ...
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import run_blind_missions as rbm  # noqa: E402  (also sets sys.path)
from research_2026_12 import run_prior_quality as rq  # noqa: E402

_STAGE_A = rbm._EVAL / 'stageA_model_probes'
NETS = ('old500', 'dit630', 'unet630')                 # selfsup has neither CFG nor an ODE to guide
SAMPLERS = dict(c1=1.0, c2=2.0)                        # suffix -> CFG weight
SAMPLER_METHODS = tuple(f'{n}_{s}' for n in NETS for s in SAMPLERS)
GUIDE = dict(guide_weight=0.5, guide_t_start=0.3, n_meas=32, grid=32)
_GUIDED = re.compile(rf'(?P<net>{"|".join(NETS)})g(?P<beta>[01])(?P<rest>@0|\+A[1-9]\d*)')
_base_generate, _base_parse, _base_sources = rq.generate, rbm.parse_method, rbm.method_sources
_base_code, _base_ckpt, _base_config = rbm.code_files, rbm.checkpoint_files, rbm.protocol_config


# ------------------------------------------------------------------ V2: cached sampler, CFG 1 or 2

def _sampler_variants():
    if str(_STAGE_A) not in sys.path:
        sys.path.append(str(_STAGE_A))
    import sampler_variants
    return sampler_variants


@torch.no_grad()
def euler_cached(model, parts, start, x, steps, cfg_weight):
    """Euler integration of `sampler_variants.sample` from given noise. Unlike there, control point 0 of
    checkpoints without start inpainting is not overwritten at the end (stage S0 of run_prior_quality)."""
    sv = _sampler_variants()
    n, dt = len(x), 1.0 / steps
    start = start.to(x.device).reshape(1, 2).expand(n, 2)
    cond = sv.build_cache(model, parts)
    null = sv.build_cache(model, None) if cfg_weight != 1.0 else None
    inpaint = bool(getattr(model, 'start_inpaint', False))

    def pin(z):
        if inpaint:
            z[:, 0] = start
        return z
    x = pin(x.clone())
    for i in range(steps):
        t = torch.full((n,), i * dt, device=x.device)
        v = sv.cached_velocity(model, x, t, start, cond)
        if null is not None:
            v0 = sv.cached_velocity(model, x, t, start, null)
            v = v0 + cfg_weight * (v - v0)
        x = pin(x + v * dt)
    return x


@torch.no_grad()
def generate(method, n, steps, phi, start, streams, device):
    if method not in SAMPLER_METHODS:
        return _base_generate(method, n, steps, phi, start, streams, device)
    net, suffix = method.rsplit('_', 1)
    planner = rq.planner(net, steps, device)
    planner.model.eval()
    # Same particles and latent noise as the unchanged method of run_prior_quality.
    seed = streams.seed_of('planner') % (2**31 - 1)
    parts = rq.registry.sample_particles_from_grid(phi, 256, seed=seed, device=device)
    torch.manual_seed(seed)
    x = torch.randn(n, planner.nxi, 2, device=device)
    cps = euler_cached(planner.model, parts, torch.tensor(start, dtype=torch.float32), x, steps, SAMPLERS[suffix])
    return planner.render(cps).cpu().numpy()


# ------------------------------------------------------------------ V3: belief guidance in the missions

class BeliefCapture:
    """`variant_runner.build_belief` that keeps the belief built last, i.e. the live mission belief."""

    def __init__(self, build):
        self.build, self.belief = build, None

    def __call__(self, *args, **kw):
        self.belief = self.build(*args, **kw)
        return self.belief


class GuidedPlanner:
    """`CfmPlanner` whose flow integration descends the objective of `belief_guidance.SpectralInfoGuide`."""
    wants_target = True             # run_mission then passes the target coefficients of the round
    cfg_weight = 2.0

    def __init__(self, base, ee, B, beta, capture, weight=GUIDE['guide_weight']):
        self.base, self.ee, self.B, self.beta, self.capture = base, ee, B, float(beta), capture
        self.args = SimpleNamespace(guide_weight=weight, guide_t_start=GUIDE['guide_t_start'])

    def plan(self, parts, n_candidates, start=None, target_k=None, **kw):
        if kw:
            raise NotImplementedError(f'guided planning without obstacles only, got {sorted(kw)}')
        from belief_guidance import SpectralInfoGuide
        from run_mission_eval import plan_guided
        ee = SimpleNamespace(k_idx=self.ee.k_idx, Lambda=self.ee.Lambda, target_coeffs=lambda _: target_k)
        guide = SpectralInfoGuide(self.capture.belief, None, ee, self.B, beta=self.beta,
                                  n_meas=GUIDE['n_meas'], grid=GUIDE['grid'])
        self.base.cfg_weight = self.cfg_weight
        return plan_guided(self.base, parts, n_candidates, start, guide.grad, self.args)

    def render(self, cps):
        return self.base.render(cps)


def parse_method(name, refine_iters=25):
    m = _GUIDED.fullmatch(name)
    if m is None:
        return _base_parse(name, refine_iters)
    return dict(_base_parse(m['net'] + m['rest']), guide_beta=float(m['beta']))


def guided_sources(capture):
    def method_sources(method, ctx, pseed):
        m = _GUIDED.fullmatch(method)
        if m is None:
            return _base_sources(method, ctx, pseed)
        if ctx.obst is not None:
            raise NotImplementedError('V3 is defined without obstacles')
        kw = _base_sources(m['net'] + m['rest'], ctx, pseed)
        kw['planner'] = rbm.StartErrorProbe(GuidedPlanner(ctx.planner(m['net']), ctx.ee, ctx.B32, m['beta'], capture))
        return kw
    return method_sources


def mission_patches():
    """Context managers that add the guided methods to `run_blind_missions`."""
    import variant_runner
    capture = BeliefCapture(variant_runner.build_belief)
    return [patch.object(variant_runner, 'build_belief', capture),
            patch.multiple(rbm, parse_method=parse_method, method_sources=guided_sources(capture),
                           code_files=code_files, protocol_config=protocol_config)]


# ------------------------------------------------------------------ fingerprints and commands

def code_files():
    files = dict(_base_code(), **{
        'run_w6.py': pathlib.Path(__file__).resolve(), 'sampler_variants.py': _STAGE_A / 'sampler_variants.py',
        'belief_guidance.py': rbm._EVAL / 'belief_guidance.py', 'run_mission_eval.py': rbm._EVAL / 'run_mission_eval.py',
        'flow_matching_cond_particles_start.py': rbm._ARCH / 'flow_matching_cond_particles_start.py',
        'flow_matching_cond_particles_dit.py': rbm._ARCH / 'flow_matching_cond_particles_dit.py'})
    missing = [k for k, v in files.items() if not v.is_file()]
    if missing:
        raise FileNotFoundError(f'cannot fingerprint {missing}')
    return files


def checkpoint_files():
    ck = _base_ckpt()
    return dict(ck, **{m: ck[m.rsplit('_', 1)[0]] for m in SAMPLER_METHODS})


def protocol_config(a):
    return dict(_base_config(a), extension=dict(version='w6_v1', guide=GUIDE))


def run_quality(command, argv):
    sys.modules.setdefault('run_prior_quality', rq)     # time_end_to_end imports it as a top-level module
    from research_2026_12 import time_end_to_end
    if time_end_to_end.rq is not rq:
        raise RuntimeError('time_end_to_end uses another copy of run_prior_quality')
    mode = (command, rq.curves if command == 'curves' else time_end_to_end.timing)
    with patch.multiple(rq, generate=generate, METHODS=rq.METHODS + SAMPLER_METHODS), \
            patch.multiple(rbm, code_files=code_files, checkpoint_files=checkpoint_files), \
            patch.object(sys, 'argv', ['run_w6.py ' + command, *argv]):
        rq.run(*mode)
    return 0


def run_missions(argv):
    a, b = mission_patches()
    with a, b:
        return rbm.main(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                epilog='Options after the command are passed to the wrapped script.')
    p.add_argument('command', choices=['curves', 'timing', 'missions'])
    a = p.parse_args(argv[:1] or ['--help'])
    return run_missions(argv[1:]) if a.command == 'missions' else run_quality(a.command, argv[1:])


if __name__ == '__main__':
    raise SystemExit(main())
