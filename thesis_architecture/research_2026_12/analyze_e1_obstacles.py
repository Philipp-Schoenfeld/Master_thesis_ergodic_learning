"""E1.5 feasibility check: driven paths of an obstacle run against the physical obstacles.

Recovery endpoints come from analyze_e1.py / analyze_e1_stats.py with the obstacle-aware H_ref. This
script adds what those do not measure: penetration of the driven path (analytic check on its segments),
use of the geometric detour fallback, violation before the clearance step, realized length and how much
truth mass lies inside the obstacles (it cannot be measured directly by any method).

    python research_2026_12/analyze_e1_obstacles.py --run e1_5_dice6_val --href e1_0_href_val_dice6
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import run_blind_missions as rbm  # noqa: E402  (also sets sys.path)
from research_2026_12 import stats  # noqa: E402
from research_2026_12 import analyze_e1_factorial as fac  # noqa: E402
from research_2026_12 import report_e16  # noqa: E402
from research_2026_12 import as_reference  # noqa: E402
from research_2026_12.run_blind_extensions import EXTENSION  # noqa: E402
from research_2026_12.analyze_e1_stats import write_csv  # noqa: E402

PEN_TOL = 1e-6


def path_stats(path, obst):
    """Closest segment approach and clipped chord lengths for disjoint physical circles."""
    import workspace_obstacles as wo
    centers, radii, _ = wo.arrays(obst)
    p = np.asarray(path, dtype=np.float64)
    if not len(p) or not np.isfinite(p).all():
        raise ValueError('invalid driven path')
    if len(p) == 1:
        return wo.path_stats(p, obst)
    v = np.diff(p, axis=0)
    lengths = np.linalg.norm(v, axis=1)[:, None]
    u = v / np.where(lengths > 0, lengths, 1)
    offsets = centers - p[:-1, None]
    projected = np.einsum('nmd,nd->nm', offsets, u)
    nearest = np.clip(projected, 0, lengths)
    distance = np.linalg.norm(offsets - nearest[..., None] * u[:, None], axis=-1)
    perp = offsets - projected[..., None] * u[:, None]
    half_chord = np.sqrt(np.maximum(0, radii ** 2 - np.sum(perp ** 2, axis=-1)))
    inside = np.clip(projected + half_chord, 0, lengths) - np.clip(projected - half_chord, 0, lengths)
    return dict(pen_max=max(0., float(np.max(radii - distance))),
                len_in_frac=float(inside.sum() / max(lengths.sum(), 1e-12)))


def feasibility(path, rounds, obst):
    s = path_stats(path, obst)
    fb = np.array([r['obs_fallback'] for r in rounds], float)
    viol = np.array([r['obs_viol_ref'] for r in rounds], float)
    known = np.isfinite(fb)
    return dict(pen_max=s['pen_max'], len_in_frac=s['len_in_frac'], collision=bool(s['pen_max'] > PEN_TOL),
                n_rounds=len(rounds), fallback_frac=float(fb[known].mean()) if known.any() else float('nan'),
                infeasible_winner_frac=(float((viol[np.isfinite(viol)] > 1e-4).mean())
                                        if np.isfinite(viol).any() else float('nan')),
                mean_round_len=float(np.mean([r['realized_len'] for r in rounds])))


def summarize(rows):
    out = []
    for key in sorted({(r['kernel'], r['method']) for r in rows}):
        g = [r for r in rows if (r['kernel'], r['method']) == key]
        bad = sum(r['collision'] for r in g)
        rates = {(r['shape'], r['seed']): float(r['collision']) for r in g}
        _, units, _ = fac.base.two_step_unit_means(rates, fac.base.DEFAULT_DUPLICATES)
        ci = stats.cluster_bootstrap_ci(units, stat=np.mean)
        col = lambda k: np.array([r[k] for r in g], float)      # noqa: E731
        mean = lambda v: float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else float('nan')  # noqa: E731
        out.append(dict(kernel=key[0], method=key[1], n=len(g), n_collision=bad, n_units=len(units),
                        collision_rate=ci['estimate'], collision_lo=ci['lo'], collision_hi=ci['hi'],
                        pen_max=float(col('pen_max').max()), fallback_frac=mean(col('fallback_frac')),
                        infeasible_winner_frac=mean(col('infeasible_winner_frac')),
                        mean_round_len=mean(col('mean_round_len'))))
    return out


def parse_spread_exceptions(raw: str) -> set[tuple[str, str]]:
    """Parse comma-separated 'kernel:shape' pairs for pre-logged H_ref spread exceptions."""
    out: set[tuple[str, str]] = set()
    for item in (raw or '').split(','):
        tok = item.strip()
        if not tok:
            continue
        if ':' not in tok:
            raise ValueError(f'spread exception must have form kernel:shape, got {tok!r}')
        kernel, shape = (p.strip() for p in tok.split(':', 1))
        if kernel not in fac.base.KERNELS or not shape:
            raise ValueError(f'invalid spread exception {tok!r}')
        out.add((kernel, shape))
    return out


def check_survey(rows, href, shapes, allow_spread_exceptions=()):
    """Three distinct registered seeds at BOTH spacings, using the same starts."""
    expected = {(k, s, j, h) for k in fac.base.KERNELS for s in shapes
                for j in range(3) for h in as_reference.SPACINGS}
    report_e16.index(rows, ('kernel', 'shape', 'seed', 'spacing'), expected)
    starts = {}
    for row in rows:
        key = row['shape'], row['seed']
        xy = row['start_x'], row['start_y']
        if starts.setdefault(key, xy) != xy:
            raise ValueError(f'unpaired survey starts for {key}')
    if as_reference.freeze(rows) != href:
        raise ValueError('stale obstacle reference')
    allow = set(allow_spread_exceptions)
    unknown = [(k, s) for k, s in allow if k not in href or s not in href[k]]
    if unknown:
        raise ValueError(f'unknown spread exception target(s): {sorted(unknown)}')
    for kernel, targets in href.items():
        for shape, v in targets.items():
            if not v['accept_below_prior']:
                raise ValueError('obstacle survey fails the registered reference criteria')
            if not v['accept_spread'] and (kernel, shape) not in allow:
                raise ValueError('obstacle survey fails the registered reference criteria')
    return starts


def validate_run(run, ref, man, shapes, allow_spread_exceptions=()):
    """Fail before F1 if the panel, obstacle reference or replay is incomplete or stale."""
    load = report_e16.load
    cfg = man['identity']['config']
    reference = load(ref / 'manifest.json')['identity']
    rc = reference['config']
    val = load(fac.base.RUNS_ROOT / 'e1_1_main_val/manifest.json')['identity']
    registered = dict(val['config'], obstacles='dice6', w_obstacle=rbm.W_OBSTACLE_SVGD, extension=EXTENSION)
    if (cfg != registered or man['identity']['checkpoints'] != val['checkpoints']
            or any(man['identity']['code'].get(k) != h for k, h in val['code'].items())
            or any(reference['code'].get(k) != h for k, h in man['identity']['code'].items())):
        raise ValueError('different mission protocol, checkpoints or shared survey code')
    replay = load(run / 'analysis/analysis_config.json')
    if (cfg['shape_set'] != 'VAL' or cfg['obstacles'] != 'dice6' or cfg['d_max'] != 60
            or any(rc[k] != cfg[k] for k in ('family', 'shape_set', 'obstacles', 'seg_budget', 'device_type'))
            or any(rc[k] != cfg['belief'][k] for k in ('ak_fit_iters', 'lengthscale', 'gp_noise'))
            or rc['ds_survey'] != cfg['ds'] / 2 or rc['noise'] != cfg['sensor']['noise_std']
            or rc['truth_res'] != cfg['sensor']['truth_res'] or not load(ref / 'status.json')['complete']
            or replay['href_sha'] != fac.base._sha(ref / 'h_ref.json') or replay['fingerprint'] != man['fingerprint']
            or replay['ak_rule'] != 'causal' or replay['d_max'] != 60 or replay['step'] != 1):
        raise ValueError('incompatible dice6 reference or replay')
    methods = rbm.M1C + ('dit630@0', 'old500@0')
    missions = fac.base.read_csv(run / 'analysis/missions.csv')
    if {r['method'] for r in missions} != set(methods) or {r['kernel'] for r in missions} != set(fac.base.KERNELS):
        raise ValueError('unexpected dice6 methods or kernels')
    fac.validate_panel(missions, fac.base.read_csv(run / 'analysis/horizons.csv'), methods, shapes)
    href = load(ref / 'h_ref.json')
    starts = check_survey(fac.base.read_csv(ref / 'surveys.csv'), href, shapes,
                          allow_spread_exceptions=allow_spread_exceptions)
    report_e16.check_distances(missions, fac.base.read_csv(run / 'rounds.csv'), href)
    return {(r['kernel'], r['method'], r['shape'], r['seed']): starts[r['shape'], r['seed']] for r in missions}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', required=True)
    p.add_argument('--href', required=True, help='Registered dice6 reference run ID')
    p.add_argument('--out_root', default=str(rbm.DEFAULT_OUT_ROOT))
    p.add_argument('--allow_spread_exceptions', default='',
                   help='Optional comma-separated kernel:shape allowlist for pre-logged H_ref spread exceptions')
    a = p.parse_args(argv)
    allow = parse_spread_exceptions(a.allow_spread_exceptions)
    run = pathlib.Path(a.out_root) / a.run
    ref = pathlib.Path(a.out_root) / a.href
    man = report_e16.load(run / 'manifest.json')
    cfg = man['identity']['config']
    shapes = dict(rbm.load_shape_set('VAL', None, cfg['sensor']['truth_res']))
    expected = validate_run(run, ref, man, shapes, allow_spread_exceptions=allow)
    import workspace_obstacles as wo
    obst = wo.make_obstacles(cfg['obstacles'])
    rows = []
    for jp in sorted((run / 'missions').rglob('*.json')):
        s = json.loads(jp.read_text(encoding='utf-8'))
        key = s['kernel'], s['method'], s['shape'], s['seed']
        if key not in expected:
            raise ValueError(f'duplicate or unexpected mission {key}')
        if tuple(s['start']) != expected.pop(key):
            raise ValueError(f'mission and survey starts differ for {key}')
        with np.load(jp.with_suffix('.npz')) as z:
            f = feasibility(z['path_xy'], s['rounds'], obst)
        original = rbm.rng_streams.RngStreams(cfg['family'], s['shape'], s['seed']).start()
        rows.append(dict(kernel=s['kernel'], shape=s['shape'], seed=s['seed'], method=s['method'],
                         start_redrawn=not np.array_equal(s['start'], original), **f))
    if expected:
        raise ValueError('missing raw missions')
    free = wo.free_mask(obst, rbm.GRID, inflated=False).numpy()
    mass = []
    for name, truth in shapes.items():
        t = np.clip(rbm.truth_on_grid(truth), 0, None)
        mass.append(dict(shape=name, truth_mass_in_obstacles=float(t[~free].sum() / t.sum())))
    out = run / 'analysis' / 'obstacles'
    out.mkdir(parents=True, exist_ok=True)
    table = summarize(rows)
    write_csv(out / 'missions.csv', rows)
    write_csv(out / 'by_method.csv', table)
    write_csv(out / 'truth_mass.csv', mass)
    if allow:
        href = report_e16.load(ref / 'h_ref.json')
        exc_rows = []
        for kernel, shape in sorted(allow):
            v = href[kernel][shape]
            sp = str(v['spacing_used'])
            gap = v['H0'] - v['H_ref']
            exc_rows.append(dict(
                kernel=kernel, shape=shape, spacing_used=v['spacing_used'],
                H0=v['H0'], H_ref=v['H_ref'], H_spread=v['H_spread'][sp],
                spread_ratio=(v['H_spread'][sp] / gap) if gap > 0 else float('nan'),
                accept_spread=bool(v['accept_spread']), accept_below_prior=bool(v['accept_below_prior']),
            ))
        (out / 'href_spread_exceptions.json').write_text(
            json.dumps(exc_rows, indent=2) + '\n', encoding='utf-8')
    for r in table:
        print(f"[E1.5] {r['kernel']} {r['method']}: {r['n_collision']}/{r['n']} collisions, "
              f"max penetration {r['pen_max']:.2g}, fallback {r['fallback_frac']:.3f}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
