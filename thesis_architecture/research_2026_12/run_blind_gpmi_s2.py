"""S2 length-scale sensitivity wrapper for GP-consistent greedy planning (gpmi1 / gpmi4).

Combines `run_blind_gpmi.py` (GP-consistent greedy information planning) with the RBF GP
length-scale override of `run_blind_sensitivities.py` WITHOUT modifying either module or
`run_blind_missions.py`.

Supports two modes (pre-registered in decisions.md, 27.12.2026, #151):
  1. Coupled S2 (`--lengthscale 0.04` or `0.16`, `--plan_lengthscale` omitted):
     Overrides `gp_lengthscale` inside `variant_runner.build_belief` BEFORE wrapping it with
     `BeliefCapture`, so both the live mission belief and `gpmi_path_fn` (and subsequent
     `analyze_e1.py` replay via `manifest.json`) use the exact same overridden length scale.
     Pairs 1-to-1 with `e1_s2_ls004_val` / `e1_s2_ls016_val` and `e1_0_href_val_ls004` / `ls016`.
  2. Misspecified planner (`--lengthscale 0.08 --plan_lengthscale 0.04` or `0.16`):
     Keeps the live belief and scoring replay at `--lengthscale` (0.08), while `gpmi_path_fn`
     evaluates posterior covariance and step information gain through a read-only RBF kernel view
     at `--plan_lengthscale`. Pairs 1-to-1 with `e1_1_main_val`, `e1_0_href_val`, and `e1_8_gpmi_val`.

Usage (from repository root):
    python thesis_architecture/research_2026_12/run_blind_gpmi_s2.py missions \
        --exp_id e1_s2_gpmi_ls004_val --shape_set VAL --kernels rbf --seeds 0,1,2 \
        --methods gpmi1 --lengthscale 0.04 --max_minutes 120 --device cuda
"""
from __future__ import annotations

import argparse
import contextlib
import pathlib
import sys
from unittest.mock import patch

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import run_blind_gpmi as rbg  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402
from research_2026_12 import run_blind_sensitivities as rbs  # noqa: E402
from research_2026_12.run_w6 import BeliefCapture  # noqa: E402

EXTENSION_VERSION = 'gpmi_s2_v1'


class _PlanBeliefView:
    """Read-only proxy over a live RBF GPBelief that evaluates covariance at `plan_lengthscale`.

    Never mutates the underlying scoring belief (`b.ls`, `b.X`, `b.y`, `b._cache` stay untouched).
    """

    def __init__(self, belief, plan_lengthscale: float):
        self._belief = belief
        self.ls = float(plan_lengthscale)

    @property
    def X(self):
        return self._belief.X

    @property
    def noise(self):
        return self._belief.noise

    @property
    def device(self):
        return self._belief.device

    @property
    def dtype(self):
        return self._belief.dtype

    @property
    def var(self):
        return self._belief.var

    def _k(self, a, b):
        from common.belief import rbf_kernel
        return rbf_kernel(a, b, self.ls, self._belief.var)


def gpmi_s2_sources(capture: BeliefCapture, plan_lengthscale: float | None):
    """Build `method_sources` delegating gpmi methods to `capture.belief` (or misspec view)."""
    def method_sources(method, ctx, pseed):
        if method not in rbg.METHODS:
            return rbg._base_sources(method, ctx, pseed)
        if ctx.obst is not None:
            raise NotImplementedError(f'{method} has no obstacle avoidance')
        L = float(ctx.a.seg_budget)

        def get_belief():
            b = capture.belief
            if plan_lengthscale is None:
                return b
            return _PlanBeliefView(b, plan_lengthscale)

        return dict(
            planner=None,
            bs=None,
            n_iters=0,
            seg_budget=L,
            path_fn=rbg.gpmi_path_fn(L, pseed, get_belief, float(ctx.a.ds), rbg.METHODS[method]),
        )

    return method_sources


def code_files_combined() -> dict[str, pathlib.Path]:
    """Union of base, gpmi, sensitivity, and wrapper code files for strict fingerprinting."""
    files = dict(rbg.code_files())
    files.update(rbs._code_files_ext(include_stress=False))
    files['run_blind_gpmi_s2.py'] = pathlib.Path(__file__).resolve()
    return files


def make_protocol_config(lengthscale: float, plan_lengthscale: float):
    """Build `protocol_config` carrying both `gpmi_v1` and S2 length-scale extension metadata."""
    is_misspec = abs(plan_lengthscale - lengthscale) > 1e-12

    def protocol_config(args):
        cfg = rbg.protocol_config(args)
        cfg['belief'] = dict(cfg['belief'], lengthscale=lengthscale)
        if abs(lengthscale - rbs.DEFAULT_LENGTHSCALE) > 1e-12:
            cfg['sensitivity_extension'] = dict(
                version=rbs.EXTENSION_VERSION,
                start_mode='uniform',
                lengthscale=lengthscale,
            )
        cfg['gpmi_s2_extension'] = dict(
            version=EXTENSION_VERSION,
            mode='misspec' if is_misspec else 'coupled',
            lengthscale=lengthscale,
            plan_lengthscale=plan_lengthscale,
        )
        return cfg

    return protocol_config


def mission_patches(lengthscale: float, plan_lengthscale: float | None = None):
    """Return `(capture, stack_context_manager)` composing S2 lengthscale + gpmi patches cleanly.

    Order of wrapping on `variant_runner.build_belief`:
        outer: BeliefCapture  ->  inner: _wrap_build_belief(orig, lengthscale)  ->  orig
    so that `capture.belief` IS the exact live GPBelief constructed with `gp_lengthscale=lengthscale`.
    """
    import variant_runner as vr

    ls = rbs._validate_lengthscale(lengthscale)
    plan_ls = ls if plan_lengthscale is None else rbs._validate_lengthscale(plan_lengthscale)
    is_misspec = abs(plan_ls - ls) > 1e-12

    wrapped_build = rbs._wrap_build_belief(vr.build_belief, ls)
    capture = BeliefCapture(wrapped_build)
    sources_fn = gpmi_s2_sources(capture, plan_ls if is_misspec else None)
    proto_fn = make_protocol_config(ls, plan_ls)

    @contextlib.contextmanager
    def _cm():
        with patch.object(vr, 'build_belief', capture), patch.multiple(
            rbm,
            parse_method=rbg.parse_method,
            method_sources=sources_fn,
            code_files=code_files_combined,
            protocol_config=proto_fn,
        ):
            yield capture

    return capture, _cm()


def run_missions(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog='run_blind_gpmi_s2.py missions',
        description='S2 RBF length-scale sensitivity wrapper for gpmi1/gpmi4 (coupled or misspecified). '
                    'All remaining flags are forwarded to run_blind_missions.py.',
    )
    p.add_argument('--lengthscale', type=float, default=rbs.DEFAULT_LENGTHSCALE,
                   help='Live RBF GP lengthscale used for mission belief and scoring replay (default 0.08).')
    p.add_argument('--plan_lengthscale', type=float, default=None,
                   help='Optional RBF lengthscale used ONLY by gpmi planning (default: same as --lengthscale).')
    a, rest = p.parse_known_args(argv)
    ls = rbs._validate_lengthscale(a.lengthscale)
    plan_ls = ls if a.plan_lengthscale is None else rbs._validate_lengthscale(a.plan_lengthscale)
    is_misspec = abs(plan_ls - ls) > 1e-12

    peek_p = argparse.ArgumentParser(add_help=False)
    peek_p.add_argument('--kernels', default='rbf,ak')
    peek_p.add_argument('--methods', default='gpmi1')
    peek, _ = peek_p.parse_known_args(rest)
    kernels = [k.strip() for k in peek.kernels.split(',') if k.strip()]
    if any(k != 'rbf' for k in kernels):
        raise ValueError(f'run_blind_gpmi_s2.py supports RBF only (--kernels rbf); got {kernels}')

    clean_rest = rbs._strip_opt(rbs._strip_opt(rest, '--lengthscale'), '--plan_lengthscale')
    _, cm = mission_patches(ls, plan_ls)
    with cm:
        methods = rbm.expand_methods(peek.methods)
        if is_misspec and any(m not in rbg.METHODS for m in methods):
            raise ValueError(
                f'--plan_lengthscale != --lengthscale only applies to {sorted(rbg.METHODS)}; got {methods}')
        return rbm.main(clean_rest)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        epilog='Further flags after `missions` are forwarded to run_blind_missions.py.',
    )
    p.add_argument('command', choices=['missions'])
    p.parse_args(argv[:1] or ['--help'])
    return run_missions(argv[1:])


if __name__ == '__main__':
    raise SystemExit(main())
