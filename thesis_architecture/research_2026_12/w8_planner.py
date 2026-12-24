"""W8 harness checkpoint as a mission/prior-quality planner (downstream check, 06_w8_plan.md 4.7).

The RQ1 runner (``run_blind_missions.py`` via ``sample_annealed_mission.run_mission``) and the RQ2
runner (``run_prior_quality.py``) drive learned planners through the registry interface of
``apply_cfm_belief.CfmPlanner``: ``plan(particles, n_candidates, start, **kw) -> cps`` and
``render(cps) -> curves``, plus the attributes ``cfg_weight``, ``steps``, ``start_cond``,
``start_inpaint`` and ``last_wallclock``. ``W8Planner`` exposes a trained W8 candidate through that
interface without copying any model or sampler code: weights come from ``eval_w8.load_weights`` and
sampling from ``formulations.sample`` (the same call ``eval_w8.evaluate_shape`` makes), so a
downstream cell uses exactly the sampler that produced the screening/confirmation numbers.

Stage semantics (plan P8/P10): ``plan`` returns the untouched sampler output (stage S0). It never
overwrites the first control point; with ``start_inpaint`` models the start is already held fixed
by the sampler, for the others the mission loop's start projection (S1) does it, as for every arm.
Obstacle guidance is not part of the W8 harness, so a call with ``obstacle`` raises instead of
silently ignoring the obstacle.

This module lives outside the ``w8`` package on purpose (``train_w8.code_files()`` hashes the
package, and a running W8 chain stops when that hash changes).

Usage (Python)::

    from research_2026_12.w8_planner import W8Planner
    planner = W8Planner(run_dir / 'snapshots' / 'u119880.pt', weights='ema0.9999', device='cuda')
    cps = planner.plan(particles, n_candidates=16, start=start)
    curves = planner.render(cps)            # (16, 128, 2)

Command line (prints identity and a timing smoke on one CONF25 shape)::

    python -m research_2026_12.w8_planner --snapshot <run>/snapshots/u119880.pt --weights ema0.9999
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time

import torch

from .w8 import eval_w8 as ev
from .w8 import formulations, variants

#: Registry method-name prefix for W8 arms in the downstream runners (e.g. ``w8:BB4-s42``).
ARM_PREFIX = 'w8:'
DIRECT_FORMULATIONS = ('regression', 'wta', 'selfsup')


def snapshot_identity(snapshot: pathlib.Path, weights: str) -> dict:
    """Fingerprint fields of one W8 planner (for the downstream runners' manifests)."""
    snapshot = pathlib.Path(snapshot).resolve()
    run_dir = snapshot.parent.parent
    man = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    h = hashlib.sha256()
    with snapshot.open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return dict(snapshot=str(snapshot), snapshot_sha256=h.hexdigest(), weights=weights,
                run=run_dir.name, run_fingerprint=man.get('fingerprint'),
                candidate=man['identity']['config']['candidate'])


class W8Planner:
    """Registry-compatible planner around one W8 snapshot (see module docstring)."""

    def __init__(self, snapshot, *, weights: str = 'raw', steps: int = ev.STEPS,
                 cfg_weight: float = ev.CFG, pts: int = 128, deg: int = 5, device='cpu'):
        from obstacles import bspline_basis_matrix

        if weights not in ev.WEIGHTS:
            raise ValueError(f'weights must be one of {ev.WEIGHTS}, got {weights!r}')
        self.snapshot = pathlib.Path(snapshot)
        self.device = torch.device(device)
        candidate, recipe = ev.run_candidate(self.snapshot.parent.parent)
        self.model, self.step = ev.load_weights(candidate, recipe, self.snapshot, weights,
                                                self.device)
        self.candidate, self.weights = candidate, weights
        self.formulation = getattr(self.model, 'formulation', 'cfm')
        self.encoder = getattr(self.model, 'w8_encoder', 'particle_tokens')
        self.wants_density = self.encoder in variants.DENSE
        self.nxi = int(recipe['nxi'])
        self.steps = 1 if self.formulation in DIRECT_FORMULATIONS else int(steps)
        self.cfg_weight = float(cfg_weight)
        # Every W8 candidate is start-conditioned (06_w8_plan.md 2); inpainting is per candidate.
        self.start_cond = True
        self.start_inpaint = bool(getattr(self.model, 'start_inpaint', False))
        self.B = torch.from_numpy(bspline_basis_matrix(self.nxi, pts, deg)).float().to(self.device)
        self.last_wallclock = 0.0

    def render(self, cps):
        return torch.einsum('pi,kid->kpd', self.B, cps.float().to(self.device))

    @torch.no_grad()
    def plan(self, particles, n_candidates=1, start=None, obstacle=None, generator=None, x0=None,
             phi=None, **unused):
        """Untouched sampler output (n_candidates, nxi, 2). Source noise from ``x0`` if given,
        else from ``generator``, else from the global torch RNG (like ``CfmPlanner``).

        Dense condition encoders (``CE2``/``CE3``/``CE4``) require the 64x64 density grid passed
        via ``phi`` (unless ``particles`` was already packed with ``variants.pack``)."""
        if obstacle is not None:
            raise NotImplementedError('W8 candidates have no obstacle guidance; run the '
                                      'downstream cells without obstacles')
        if start is None:
            raise ValueError('W8 candidates are start-conditioned; pass start')
        unknown = {k for k, v in unused.items() if v not in (None, 0, 0.0, False)}
        if unknown - {'obstacle_weight', 'obstacle_t_start', 'length_cfg_weight'}:
            raise TypeError(f'unsupported planner options: {sorted(unknown)}')
        parts = particles.to(self.device)
        if self.wants_density:
            if phi is not None:
                parts = variants.pack(parts, phi)
            elif parts.shape[-2] <= 4096:
                raise ValueError(
                    f'W8 candidate {self.candidate!r} (encoder={self.encoder!r}) requires a '
                    f'64x64 density grid via phi=...'
                )
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        cps = formulations.sample(self.formulation, self.model, parts,
                                  n=int(n_candidates), nxi=self.nxi, steps=self.steps,
                                  cfg=self.cfg_weight, start=torch.as_tensor(start).float(),
                                  generator=generator, x0=x0)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        self.last_wallclock = time.perf_counter() - t0
        return cps.detach()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Load a W8 snapshot as a registry-style planner and '
                                             'time one CONF25 sample (downstream smoke).')
    ap.add_argument('--snapshot', required=True, help='<run>/snapshots/uXXXXXX.pt')
    ap.add_argument('--weights', choices=ev.WEIGHTS, default='raw')
    ap.add_argument('--device', default=None, help='default: cuda if available, else cpu')
    ap.add_argument('--n', type=int, default=16, help='candidates per call')
    args = ap.parse_args(argv)
    from research_2026_12 import confirm_shapes  # noqa: F401  (import before any CUDA query)
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # Session 93: a torch.cuda.is_available() call before the first confirm_shapes import crashed
    # natively in a JAX thread on Windows (0xC0000005); hence the early import above.
    target = ev.prepare_targets(ev.load_shapes('CONF25', 1), args.device)[0]
    planner = W8Planner(args.snapshot, weights=args.weights, device=args.device)
    name, phi, parts, start = target[0], target[1], target[5], torch.as_tensor(target[6])
    phi_kw = dict(phi=phi) if planner.wants_density else {}
    planner.plan(parts, n_candidates=args.n, start=start, **phi_kw)  # warm-up
    curves = planner.render(planner.plan(parts, n_candidates=args.n, start=start, **phi_kw))
    ident = snapshot_identity(args.snapshot, args.weights)
    print(json.dumps(dict(ident, step=planner.step, formulation=planner.formulation,
                          start_inpaint=planner.start_inpaint, shape=name,
                          curves_shape=list(curves.shape),
                          start_err_max=float((curves[:, 0].cpu() - start).abs().max()),
                          sample_ms=round(planner.last_wallclock * 1e3, 2)), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
