"""Classical ergodic feedback (SMC) and informed non-ergodic TSP baselines for blind missions (E1.9).

Closes the remaining cheap reviewer-expected Active Sensing baselines from `03_related_work.md` section 3.8
and `99_abschlussbericht.md` section 7 without modifying any locked or fingerprinted runner files:

    smc       Discrete spectral multiscale coverage feedback controller (Mathew & Mezic 2011;
              `mission_baselines.greedy_ergodic_path_fn`, K=10, step=0.025, 32 headings)
    tsp_ucb   Informed non-ergodic open TSP tour through top-k maxima of the round's UCB target
              density phi, budget-filled to L (`mission_baselines.tsp_path_fn(source='phi', fill=True)`)

Protocol, streams, sensor spacing, and CLI match `run_blind_missions.py` (unchanged), so all missions
pair directly with E1.1 on (shape, seed).

    python research_2026_12/run_blind_smc_tsp.py --exp_id e1_9_smc_tsp_val --methods smc,tsp_ucb
"""
from __future__ import annotations

import pathlib
import sys
from unittest.mock import patch

_HERE = pathlib.Path(__file__).resolve().parent
_ARCH = _HERE.parent
_EVAL = _ARCH / 'evaluation_full_matrix'
if str(_ARCH) not in sys.path:
    sys.path.insert(0, str(_ARCH))
from research_2026_12 import run_blind_missions as rbm  # noqa: E402

METHODS = ('smc', 'tsp_ucb')
SMC_STEP = 0.025
SMC_HEADINGS = 32
TSP_N_POINTS = 12
TSP_MIN_DIST = 0.10
TSP_SOURCE = 'phi'
TSP_FILL = True

_base_parse, _base_sources = rbm.parse_method, rbm.method_sources
_base_code, _base_config = rbm.code_files, rbm.protocol_config


def parse_method(name: str, refine_iters: int = 25) -> dict:
    if name in METHODS:
        return dict(kind=name, model=None, iters=0)
    return _base_parse(name, refine_iters)


def smc_tsp_sources(method: str, ctx, pseed: int) -> dict:
    if method not in METHODS:
        return _base_sources(method, ctx, pseed)
    if ctx.obst is not None:
        raise NotImplementedError(f'{method} has no obstacle avoidance (mission_baselines)')
    import mission_baselines as mb
    L = float(ctx.a.seg_budget)
    if method == 'smc':
        fn = mb.greedy_ergodic_path_fn(ctx.ee, L, step=SMC_STEP, n_headings=SMC_HEADINGS,
                                       n_points=ctx.n_points)
    else:
        fn = mb.tsp_path_fn(L, pseed, n_points_tsp=TSP_N_POINTS, min_dist=TSP_MIN_DIST,
                            source=TSP_SOURCE, n_points=ctx.n_points, fill=TSP_FILL)
    return dict(planner=None, bs=None, n_iters=0, seg_budget=L, path_fn=fn)


def code_files() -> dict:
    extra = {
        'run_blind_smc_tsp.py': pathlib.Path(__file__).resolve(),
        'mission_baselines.py': _EVAL / 'mission_baselines.py',
        'tsp_tour.py': _EVAL / 'tsp_tour.py',
    }
    return dict(_base_code(), **{k: v for k, v in extra.items() if v.is_file()})


def protocol_config(a) -> dict:
    return dict(
        _base_config(a),
        extension=dict(
            version='smc_tsp_v1',
            methods=list(METHODS),
            smc_step=SMC_STEP,
            smc_headings=SMC_HEADINGS,
            tsp_n_points=TSP_N_POINTS,
            tsp_min_dist=TSP_MIN_DIST,
            tsp_source=TSP_SOURCE,
            tsp_fill=TSP_FILL,
        ),
    )


def mission_patches():
    return patch.multiple(
        rbm,
        parse_method=parse_method,
        method_sources=smc_tsp_sources,
        code_files=code_files,
        protocol_config=protocol_config,
    )


def main(argv=None) -> int:
    with mission_patches():
        return rbm.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
