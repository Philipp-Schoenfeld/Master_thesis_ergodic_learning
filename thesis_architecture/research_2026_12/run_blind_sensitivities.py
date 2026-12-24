"""E1.7 (126 stress shapes) and S1-S4, S6-S8 sensitivity wrapper for blind active sensing.

`run_blind_missions.py`, `as_reference.py` and `analyze_e1.py` are locked while queued chains
depend on their file hashes, so the extensions live here without modifying any locked module.

Added capabilities (preserving all P3-P6, P10, P11 guarantees and random-stream pairing):
- `--shape_set stress`: deterministic 126-shape OOD suite from `stress_shapes.build(6)` across
  7 families x 18 shapes at `truth_res`, max-normalized float32 and fingerprinted via `truth_sha256`.
- `--lengthscale <float>` (S2): overrides `gp_lengthscale` inside `variant_runner.build_belief`
  for BOTH live missions (`run_mission`) and dense `H_ref` surveys (`as_reference.survey`), and
  records the actual value in `manifest.json` so `analyze_e1.py` replays with the exact same
  lengthscale.
- `--start_mode {uniform,truth}` (S6): `'uniform'` keeps P3 blind starts; `'truth'` samples a
  shared per-(shape, seed) start from the hidden target density support (separately labelled
  sensitivity analysis, spec section 3a.4), using `rs.numpy('start')` so noise, planner and
  solver streams remain identically paired across methods.
- `analyze`: runs `analyze_e1.main` with `--shape_set stress` wired in.

Usage (from repository root):
    python thesis_architecture/research_2026_12/run_blind_sensitivities.py missions --exp_id ...
    python thesis_architecture/research_2026_12/run_blind_sensitivities.py href --exp_id ...
    python thesis_architecture/research_2026_12/run_blind_sensitivities.py analyze --run ...
"""
from __future__ import annotations

import argparse
import contextlib
import math
import pathlib
import sys
from types import SimpleNamespace

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import as_reference as asr  # noqa: E402
from research_2026_12 import analyze_e1 as ae1  # noqa: E402
from research_2026_12 import confirm_shapes  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402

EXTENSION_VERSION = 'blind_sensitivities_v1'
DEFAULT_LENGTHSCALE = 0.08
START_MODES = ('uniform', 'truth')

_base_load_shape_set = rbm.load_shape_set
_base_code_files = rbm.code_files
_base_protocol_config = rbm.protocol_config
_base_common_start = rbm.common_start
_base_run_one_mission = rbm.run_one_mission
_base_asr_parser = asr.build_parser
_base_asr_survey = asr.survey


def load_stress_shapes(names: list[str] | None, truth_res: int) -> list[tuple[str, np.ndarray]]:
    """Load the deterministic 126-shape stress benchmark at `truth_res`, max-normalized float32."""
    import stress_shapes

    items = stress_shapes.build(6)
    out: list[tuple[str, np.ndarray]] = []
    for s in items:
        grid = stress_shapes.island_grids(s['shape_def'], s['islands'], int(truth_res)).sum(0)
        mx = float(np.max(grid))
        if not (math.isfinite(mx) and mx > 0.0):
            raise ValueError(f'non-positive stress density for {s["name"]!r}')
        out.append((str(s['name']), (grid / mx).astype(np.float32)))
    if names:
        have = {n for n, _ in out}
        missing = [n for n in names if n not in have]
        if missing:
            raise KeyError(f'shapes not in stress: {missing}')
        out = [pair for pair in out if pair[0] in names]
    return out


def stress_family_map() -> dict[str, str]:
    """Map every stress shape name -> its stress family (7 families x 18 shapes = 126)."""
    import stress_shapes
    return {str(s['name']): str(s['family']) for s in stress_shapes.build(6)}


def load_shape_set_ext(shape_set: str, names: list[str] | None, truth_res: int):
    if shape_set == 'stress':
        return load_stress_shapes(names, truth_res)
    return _base_load_shape_set(shape_set, names, truth_res)


def truth_conditioned_start(rs, truth: np.ndarray, obst=None) -> np.ndarray:
    """Deterministic per-(shape, seed) start sampled from target density support (S6 sensitivity).

    Uses `rs.numpy('start')` so all methods share the exact same start for a given (shape, seed)
    while keeping measurement noise, planner and solver streams completely independent.
    """
    arr = np.asarray(truth, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f'expected square 2D truth grid, got {arr.shape}')
    res = arr.shape[0]
    weights = np.clip(arr.copy(), 0.0, None)
    if obst is not None:
        import workspace_obstacles as wo
        weights = np.asarray(wo.mask_density(weights, obst), dtype=np.float64)
        weights = np.clip(weights, 0.0, None)
    flat = weights.reshape(-1)
    total = float(flat.sum())
    probs = flat / total if total > 0.0 else np.full(flat.size, 1.0 / flat.size, dtype=np.float64)
    rng = rs.numpy('start')
    idx = int(rng.choice(flat.size, p=probs))
    iy, ix = divmod(idx, res)
    x = float(np.clip((ix + 0.5) / res, 0.05, 0.95))
    y = float(np.clip((iy + 0.5) / res, 0.05, 0.95))
    return np.array([x, y], dtype=np.float64)


def _validate_lengthscale(lengthscale: float) -> float:
    val = float(lengthscale)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f'--lengthscale must be finite and positive, got {lengthscale!r}')
    return val


def _wrap_build_belief(orig_fn, lengthscale: float):
    ls = _validate_lengthscale(lengthscale)

    def wrapped(*args, **kwargs):
        if len(args) >= 6:
            args = tuple(ls if i == 5 else v for i, v in enumerate(args))
            kwargs.pop('gp_lengthscale', None)
        else:
            kwargs['gp_lengthscale'] = ls
        return orig_fn(*args, **kwargs)

    return wrapped


def _code_files_ext(include_stress: bool) -> dict:
    files = dict(_base_code_files())
    files['run_blind_sensitivities.py'] = pathlib.Path(__file__).resolve()
    if include_stress:
        sp = rbm._EVAL / 'stress_shapes.py'
        if not sp.is_file():
            raise FileNotFoundError(f'cannot fingerprint missing {sp}')
        files['stress_shapes.py'] = sp
    return files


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


def _strip_opt(argv: list[str], flag: str) -> list[str]:
    """Remove all occurrences of `--flag VALUE` or `--flag=VALUE` from argv."""
    out = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == flag:
            i += 2
            continue
        if tok.startswith(flag + '='):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def run_missions(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog='run_blind_sensitivities.py missions',
        description='Sensitivity / E1.7 wrapper around run_blind_missions.py. All further flags '
                    'are forwarded to run_blind_missions.py.',
    )
    p.add_argument('--lengthscale', type=float, default=DEFAULT_LENGTHSCALE,
                   help='Live RBF GP lengthscale (overrides hardcoded 0.08 in run_mission).')
    p.add_argument('--start_mode', default='uniform', choices=START_MODES,
                   help='uniform = P3 blind start (default); truth = S6 truth-conditioned start.')
    a, rest = p.parse_known_args(argv)
    ls = _validate_lengthscale(a.lengthscale)
    start_mode = a.start_mode

    # Check if --shape_set stress is requested so we fingerprint stress_shapes.py and truth_sha256.
    ps = argparse.ArgumentParser(add_help=False)
    ps.add_argument('--shape_set', default='VAL')
    ps.add_argument('--truth_res', type=int, default=96)
    ps.add_argument('--kernels', default='rbf,ak')
    peek, _ = ps.parse_known_args(rest)
    kernels = [k.strip() for k in peek.kernels.split(',') if k.strip()]
    if abs(ls - DEFAULT_LENGTHSCALE) > 1e-12 and 'ak' in kernels:
        raise ValueError('--lengthscale != 0.08 only affects RBF; pass --kernels rbf')
    is_stress = peek.shape_set == 'stress'
    need_ext = is_stress or (abs(ls - DEFAULT_LENGTHSCALE) > 1e-12) or (start_mode != 'uniform')

    import variant_runner as vr

    active_truth = {'grid': None}

    def run_one_wrapped(ctx, kernel, shape, truth, seed, method, sources=None):
        active_truth['grid'] = truth
        try:
            return _base_run_one_mission(ctx, kernel, shape, truth, seed, method, sources=sources)
        finally:
            active_truth['grid'] = None

    def start_fn(rs, obst=None, max_tries: int = 1000):
        if start_mode == 'truth':
            if active_truth['grid'] is None:
                raise RuntimeError('truth_conditioned_start called outside active mission')
            return truth_conditioned_start(rs, active_truth['grid'], obst=obst)
        return _base_common_start(rs, obst=obst, max_tries=max_tries)

    def proto_cfg(args):
        cfg = _base_protocol_config(args)
        cfg['belief'] = dict(cfg['belief'], lengthscale=ls)
        if need_ext:
            cfg['sensitivity_extension'] = dict(version=EXTENSION_VERSION, start_mode=start_mode,
                                                lengthscale=ls)
        if is_stress:
            full = load_stress_shapes(None, int(args.truth_res))
            cfg['truth_sha256'] = confirm_shapes.hashes(full)
        return cfg

    clean_rest = _strip_opt(rest, '--lengthscale')
    with _patched(rbm,
                  load_shape_set=load_shape_set_ext,
                  code_files=lambda: _code_files_ext(is_stress),
                  protocol_config=proto_cfg,
                  common_start=start_fn,
                  run_one_mission=run_one_wrapped), \
            _patched(vr, build_belief=_wrap_build_belief(vr.build_belief, ls)):
        return rbm.main(clean_rest)


def run_href(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog='run_blind_sensitivities.py href',
        description='H_ref survey wrapper supporting --shape_set stress, --lengthscale (S2), '
                    'and --start_mode (S6). All further flags are forwarded to as_reference.py.',
    )
    p.add_argument('--lengthscale', type=float, default=DEFAULT_LENGTHSCALE,
                   help='Live RBF GP lengthscale for the dense survey (default 0.08).')
    p.add_argument('--start_mode', default='uniform', choices=START_MODES,
                   help='uniform = P3 blind start (default); truth = S6 truth-conditioned start.')
    a, rest = p.parse_known_args(argv)
    ls = _validate_lengthscale(a.lengthscale)
    start_mode = a.start_mode

    ps = argparse.ArgumentParser(add_help=False)
    ps.add_argument('--shape_set', default='VAL')
    ps.add_argument('--truth_res', type=int, default=96)
    ps.add_argument('--kernels', default='rbf,ak')
    peek, _ = ps.parse_known_args(rest)
    kernels = [k.strip() for k in peek.kernels.split(',') if k.strip()]
    if abs(ls - DEFAULT_LENGTHSCALE) > 1e-12 and 'ak' in kernels:
        raise ValueError('--lengthscale != 0.08 only affects RBF; pass --kernels rbf')
    is_stress = peek.shape_set == 'stress'

    import variant_runner as vr

    active_truth = {'grid': None}

    def patched_parser():
        bp = _base_asr_parser()
        for act in bp._actions:
            if act.dest == 'shape_set':
                act.choices = ['VAL', 'CONF25', 'stress']
        return bp

    def survey_wrapped(kernel, shape, truth, seed, spacing, args, device):
        active_truth['grid'] = truth
        try:
            return _base_asr_survey(kernel, shape, truth, seed, spacing, args, device)
        finally:
            active_truth['grid'] = None

    def start_fn(rs, obst=None, max_tries: int = 1000):
        if start_mode == 'truth':
            if active_truth['grid'] is None:
                raise RuntimeError('truth_conditioned_start called outside active survey')
            return truth_conditioned_start(rs, active_truth['grid'], obst=obst)
        return _base_common_start(rs, obst=obst, max_tries=max_tries)

    base_prepare = asr.fingerprint.prepare_run_dir

    def prepare_wrapped(run_dir, config, **kw):
        cfg = dict(config, lengthscale=ls, start_mode=start_mode,
                   sensitivity_extension=EXTENSION_VERSION)
        if is_stress:
            full = load_stress_shapes(None, int(config['truth_res']))
            cfg['truth_sha256'] = confirm_shapes.hashes(full)
        return base_prepare(run_dir, cfg, **kw)

    clean_rest = _strip_opt(rest, '--lengthscale')
    with _patched(rbm,
                  load_shape_set=load_shape_set_ext,
                  code_files=lambda: _code_files_ext(is_stress),
                  common_start=start_fn), \
            _patched(asr,
                     build_parser=patched_parser,
                     survey=survey_wrapped,
                     fingerprint=SimpleNamespace(prepare_run_dir=prepare_wrapped)), \
            _patched(vr, build_belief=_wrap_build_belief(vr.build_belief, ls)):
        return asr.main(clean_rest)


def run_analyze(argv: list[str]) -> int:
    with _patched(rbm, load_shape_set=load_shape_set_ext):
        return ae1.main(argv)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(
        description='Sensitivity / E1.7 wrapper around run_blind_missions, as_reference and analyze_e1.',
        epilog='Further options after the subcommand are forwarded to the wrapped script.',
    )
    p.add_argument('command', choices=['missions', 'href', 'analyze'])
    a = p.parse_args(argv[:1] or ['--help'])
    fn = {'missions': run_missions, 'href': run_href, 'analyze': run_analyze}[a.command]
    return fn(argv[1:])


if __name__ == '__main__':
    raise SystemExit(main())
