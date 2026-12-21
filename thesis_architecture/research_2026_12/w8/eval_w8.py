"""W8 evaluation path: one CSV row per (snapshot, weights, shape), Q metric per 06_w8_plan.md section 3.

Stage A pairing (``evaluation_full_matrix/stageA_model_probes/run_stageA_probes.py``) is reused so
that every candidate sees the same targets, starts, conditioning particles and source noise:
VAL = read-only equivalent of ``model_registry.load_holdout_shapes(25)``, CONF25 = ``confirm_shapes.load_conf25(64)``;
starts ``default_holdout_starts(seed=42)`` (density-sampled, i.e. truth-conditioned: this is a model
comparison, not the blind sensing protocol); particles ``sample_particles_from_grid(seed=100+i)``;
16 noise tensors from a CPU generator seeded ``1000+i``; Euler 16 steps, CFG 2.0.

Per shape (protocol ``full``):
* raw: E_arclen / E_param of all 16 candidates (median, best, the E_arclen-selected and the
  E_param-selected one), Hellinger, length, diversity, start error, smoothness (P12) of the
  E_arclen-selected candidate; warm synchronized sampling time.
* ``q``: E_arclen-selected candidate -> Adam (beta = 100, arc-length weights) 200 it; E_arclen at
  25 and 200 iterations (Adam has no schedule, so iteration 25 of the 200-run equals a 25-run).
  **Q** = median over independent units of the geometric mean over snapshots 9990/11655/13320 of
  ``q_e_arc_it200`` (VAL: A and greek_upper_0 are one density and one unit).
* ``qp``: E_param-selected candidate -> Adam in parameter time 200 it; E_param at 25/200 (Q_param).
* ``bom{M}``: joint Adam refinement (arc length) of the first M in {1, 4, 16} candidates, min
  E_arclen after 200 it (AdamSvgd couples candidates through its kernel, so each M is its own run).
Protocol ``reduced`` (learning curves): raw + ``q``/``qp`` at 25 iterations only.

Run from ``thesis_architecture/``:
    python -m research_2026_12.w8.eval_w8 --run_dir <runs/w8/BB0-s42> --snapshots late
    python -m research_2026_12.w8.eval_w8 summarize <csv> [<csv> ...]
The output directory (default ``<run_dir>/eval/<set>_<protocol>_<weights>``) is fingerprinted;
rows of snapshots already evaluated are skipped, so the command can be repeated as snapshots appear.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import statistics
import sys
import time

import numpy as np
import torch

from . import candidates as cands
from . import data as w8data
from . import formulations

_PHASE01 = w8data._THESIS / 'evaluation_full_matrix' / 'phase01_multisolver'
if str(_PHASE01) not in sys.path:
    sys.path.insert(0, str(_PHASE01))
import solver_adapters as sa  # noqa: E402  (also inserts the repository paths)

N_CAND = 16
STEPS = 16
CFG = 2.0
REFINE_ITERS = 200
EARLY_ITERS = 25
BOM_SIZES = (1, 4, 16)
LATE_SNAPSHOTS = (9990, 11655, 13320)
DUPLICATES = {'greek_upper_0': 'A'}      # identical densities in VAL (plan P1)
WEIGHTS = ('raw', 'ema0.999', 'ema0.9999')
SMOOTH_KEYS = ('acc_param', 'jerk_param', 'acc_constant', 'jerk_constant', 'curvature_p95')

KEY_FIELDS = ['candidate', 'run', 'snapshot', 'weights', 'shape_set', 'shape']
RAW_FIELDS = ['unit', 'snapshot_sha16', 'sample_ms', 'raw_e_arc_median', 'raw_e_arc_best',
              'raw_e_arc_sel', 'raw_e_par_median', 'raw_e_par_best', 'raw_e_par_sel',
              'raw_hel_sel', 'raw_len_sel', 'raw_len_median', 'diversity', 'start_err_max',
              'boundary_frac_sel'] + [f'raw_{k}' for k in SMOOTH_KEYS]
REF_FIELDS = (['q_e_arc_it25', 'q_e_arc_it200', 'q_len_it200', 'q_ms']
              + [f'q_{k}' for k in SMOOTH_KEYS]
              + ['qp_e_par_it25', 'qp_e_par_it200', 'qp_e_arc_it200', 'qp_ms']
              + [f'bom{m}_e_arc_it200' for m in BOM_SIZES])
PAIRED_FIELDS = ['sample_steps', 'reference', 'early_iters', 'final_iters', 'raw_e_arc_first', 'raw_e_par_first',
                 'raw_len_first', 'raw_e_par_at_arc', 'raw_e_arc_at_par', 'raw_len_at_par',
                 'q_e_par_it25', 'qp_e_arc_it25', 'q_len_it25', 'qp_len_it25',
                 'q_e_par_it200', 'qp_len_it200', 'bom1_e_par_it200', 'bom1_len_it200']
FIELDS = KEY_FIELDS + RAW_FIELDS + REF_FIELDS + PAIRED_FIELDS


def unit_of(name: str) -> str:
    return DUPLICATES.get(name, name)


def smoothness(curve: np.ndarray) -> dict:
    """P12 smoothness of one dense curve (T, 2); same definitions as run_prior_quality.smoothness."""
    result = {}
    for kind, y in (('param', curve), ('constant', sa.resample_constant_speed(curve[None])[0])):
        y = np.asarray(y, dtype=float)
        for order, label in ((2, 'acc'), (3, 'jerk')):
            v = np.diff(y, n=order, axis=0) * (len(y) - 1) ** order
            result[f'{label}_{kind}'] = float(np.sqrt(np.mean(np.sum(v * v, axis=1))))
    a = np.diff(np.asarray(curve, dtype=float), axis=0)
    u, v = a[:-1], a[1:]
    denom = np.prod([np.linalg.norm(w, axis=1) for w in (u, v, u + v)], axis=0)
    cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    result['curvature_p95'] = float(np.percentile(np.divide(
        2 * cross, denom, out=np.zeros_like(cross), where=denom > 1e-14), 95))
    return result


def diversity(curves: np.ndarray) -> float:
    """Mean pairwise RMS distance between rendered curves (N, T, 2) (stage A definition)."""
    x = curves.reshape(curves.shape[0], -1)
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).mean(-1))
    iu = np.triu_indices(len(x), 1)
    return float(d[iu].mean())


def load_shapes(shape_set: str, n: int):
    from research_2026_12 import confirm_shapes
    if shape_set == 'VAL':
        from research_2026_12.ro_db import ro_connect
        params = {}
        with ro_connect(confirm_shapes.DB) as db:
            for name, value in db.execute("SELECT shape_name, density_params FROM ergodic_pairs "
                                          "WHERE split='val' ORDER BY id"):
                params.setdefault(name, value)
                if len(params) == n:
                    break
        return [(name, confirm_shapes.grid(json.loads(value), 64)) for name, value in params.items()]
    if shape_set == 'CONF25':
        return confirm_shapes.load_conf25(64)[:n]
    raise ValueError(shape_set)


def prepare_targets(shapes, device):
    """Stage A pairing: (name, phi, phi_k, k_idx, Lam, particles, start, x0) per shape."""
    from model_registry import default_holdout_starts, sample_particles_from_grid
    starts = default_holdout_starts(shapes, seed=42)
    out = []
    for i, (name, phi) in enumerate(shapes):
        phi_k, k_idx, lam = sa.compute_phi_k(phi, K=10)
        parts = sample_particles_from_grid(phi, 256, seed=100 + i, device=str(device))
        x0 = torch.randn(N_CAND, 25, 2, generator=torch.Generator(device='cpu').manual_seed(1000 + i))
        out.append((name, phi, phi_k, k_idx, lam, parts, starts[name], x0))
    return out


def run_candidate(run_dir: pathlib.Path) -> tuple[str, dict]:
    man = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    cfg = man['identity']['config']
    return cfg['candidate'], cfg['recipe']


def list_snapshots(run_dir: pathlib.Path, which: str) -> list[pathlib.Path]:
    snaps = sorted((run_dir / 'snapshots').glob('u*.pt'))
    if which == 'all':
        return snaps
    steps = LATE_SNAPSHOTS if which == 'late' else tuple(int(s) for s in which.split(','))
    chosen = [p for p in snaps if int(p.stem[1:]) in steps]
    return chosen


def load_weights(candidate: str, recipe: dict, snapshot: pathlib.Path, weights: str, device):
    ck = torch.load(snapshot, map_location='cpu', weights_only=False)
    if weights == 'raw':
        sd = ck['model_state_dict']
    elif weights[3:] in ck['ema_state_dicts']:
        sd = ck['ema_state_dicts'][weights[3:]]
    else:
        raise SystemExit(f'{snapshot.name} stores no {weights} weights (EMAs are kept only at '
                         f'Recipe.ema_snapshot_steps); evaluate raw weights or another snapshot')
    model = cands.build_model(candidate, 'cpu', seed=int(recipe['seed']), nxi=int(recipe['nxi']),
                              reference=recipe.get('extra', {}).get('reference'))
    model.load_state_dict(sd)
    return model.to(device).eval(), int(ck['cursor']['step'])


def _sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize()


def evaluate_shape(model, target, basis, basis_t, device, protocol: str, iters: dict) -> dict:
    name, phi, phi_k, k_idx, lam, parts, start_np, x0 = target
    start_t = torch.as_tensor(start_np, dtype=torch.float32)
    _sync(device)
    t0 = time.perf_counter()
    cps = formulations.sample(model.formulation, model, parts, n=N_CAND, steps=iters.get("steps", STEPS), cfg=CFG, start=start_t,
                              x0=x0)
    _sync(device)
    sample_ms = (time.perf_counter() - t0) * 1e3
    curves = torch.einsum('ti,kid->ktd', basis_t, cps.float().cpu()).numpy()
    if not np.isfinite(curves).all():
        raise FloatingPointError(f'{name}: non-finite raw curves')
    e_arc = sa.ergodic_arclen_batch(curves, phi_k, k_idx, lam)
    e_par = sa.ergodic_param_batch(curves, phi_k, k_idx, lam)
    lens = sa.path_length_batch(curves)
    sel_a, sel_p = int(np.argmin(e_arc)), int(np.argmin(e_par))
    row = dict(unit=unit_of(name), sample_ms=round(sample_ms, 2),
               raw_e_arc_median=float(np.median(e_arc)), raw_e_arc_best=float(e_arc.min()),
               raw_e_arc_sel=float(e_arc[sel_a]), raw_e_par_median=float(np.median(e_par)),
               raw_e_par_best=float(e_par.min()), raw_e_par_sel=float(e_par[sel_p]),
               raw_hel_sel=float(sa.hellinger_kde_batch(curves[sel_a:sel_a + 1], phi)[0]),
               raw_len_sel=float(lens[sel_a]), raw_len_median=float(np.median(lens)),
               diversity=diversity(curves),
               start_err_max=float(np.abs(curves[:, 0, :] - start_np[None]).max()),
               boundary_frac_sel=float(((curves[sel_a] <= 0.0) | (curves[sel_a] >= 1.0)).any(-1).mean()))
    row.update({f'raw_{k}': v for k, v in smoothness(curves[sel_a]).items()})

    n_ref = iters['refine'] if protocol == 'full' else iters['early']
    early = min(iters['early'], n_ref)

    def adam(init, arclen):
        return sa.run_unified_solver('adam', init, phi=phi, phi_k=phi_k, start=start_np, B=basis,
                                     n_iters=n_ref, checkpoints=sorted({early, n_ref}),
                                     device=str(device), arclen_weights=arclen)

    def at(trace, it):
        return trace.curves[list(int(i) for i in trace.iters).index(it)]

    tr = adam(curves[sel_a:sel_a + 1], True)
    row['q_e_arc_it25'] = float(sa.ergodic_arclen_batch(at(tr, early), phi_k, k_idx, lam)[0])
    row['q_ms'] = round(tr.total_ms, 1)
    trp = adam(curves[sel_p:sel_p + 1], False)
    row['qp_e_par_it25'] = float(sa.ergodic_param_batch(at(trp, early), phi_k, k_idx, lam)[0])
    row['qp_ms'] = round(trp.total_ms, 1)
    row.update(early_iters=early, final_iters=n_ref,
               raw_e_arc_first=float(e_arc[0]), raw_e_par_first=float(e_par[0]),
               raw_len_first=float(lens[0]), raw_e_par_at_arc=float(e_par[sel_a]),
               raw_e_arc_at_par=float(e_arc[sel_p]), raw_len_at_par=float(lens[sel_p]),
               q_e_par_it25=float(sa.ergodic_param_batch(at(tr, early), phi_k, k_idx, lam)[0]),
               qp_e_arc_it25=float(sa.ergodic_arclen_batch(at(trp, early), phi_k, k_idx, lam)[0]),
               q_len_it25=float(sa.path_length_batch(at(tr, early))[0]),
               qp_len_it25=float(sa.path_length_batch(at(trp, early))[0]))
    if protocol == 'full':
        fin = at(tr, n_ref)
        row['q_e_arc_it200'] = float(sa.ergodic_arclen_batch(fin, phi_k, k_idx, lam)[0])
        row['q_len_it200'] = float(sa.path_length_batch(fin)[0])
        row.update({f'q_{k}': v for k, v in smoothness(fin[0]).items()})
        finp = at(trp, n_ref)
        row['qp_e_par_it200'] = float(sa.ergodic_param_batch(finp, phi_k, k_idx, lam)[0])
        row['qp_e_arc_it200'] = float(sa.ergodic_arclen_batch(finp, phi_k, k_idx, lam)[0])
        row['q_e_par_it200'] = float(sa.ergodic_param_batch(fin, phi_k, k_idx, lam)[0])
        row['qp_len_it200'] = float(sa.path_length_batch(finp)[0])
        for m in BOM_SIZES:
            trm = adam(curves[:m], True)
            if m == 1:
                one = at(trm, n_ref)
                row['bom1_e_par_it200'] = float(sa.ergodic_param_batch(one, phi_k, k_idx, lam)[0])
                row['bom1_len_it200'] = float(sa.path_length_batch(one)[0])
            row[f'bom{m}_e_arc_it200'] = float(
                sa.ergodic_arclen_batch(at(trm, n_ref), phi_k, k_idx, lam).min())
    return row


def _done_keys(csv_path: pathlib.Path) -> dict:
    if not csv_path.exists():
        return {}
    with csv_path.open(encoding='utf-8', newline='') as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != FIELDS:
            raise SystemExit(f'{csv_path} has a different column layout; use a new --out_dir')
        done = {}
        for r in reader:
            key = tuple(r[k] for k in KEY_FIELDS)
            if key in done or not r.get('final_iters'):
                raise ValueError(f'Duplicate or truncated row in {csv_path}: {key}')
            done[key] = r['snapshot_sha16']
        return done


def code_files() -> dict:
    here = pathlib.Path(__file__).resolve().parent
    files = {n: here / n for n in ('eval_w8.py', 'formulations.py', 'candidates.py',
                                   'unet2_model.py', 'backbones_extra.py', 'variants.py')}
    files['solver_adapters.py'] = _PHASE01 / 'solver_adapters.py'
    files['model_registry.py'] = _PHASE01 / 'model_registry.py'
    files['adam_svgd.py'] = w8data._THESIS / 'exploration' / 'common' / 'adam_svgd.py'
    for name in ('flow_matching_cond_particles_dit.py', 'flow_matching_cond_particles_start.py'):
        files[name] = w8data._THESIS / name
    files['spectral'] = w8data._THESIS / 'flow_matching_cond_spectral_crossattn.py'
    return files


def evaluate(args) -> pathlib.Path:
    from fingerprint import file_sha256, prepare_run_dir
    from research_2026_12.confirm_shapes import hashes
    run_dir = args.run_dir.resolve()
    candidate, recipe = run_candidate(run_dir)
    tag = f'{args.shape_set}_{args.protocol}_{args.weights}' + ('_smoke' if args.smoke else '')
    if args.steps != STEPS:
        if candidate != 'GF2':
            raise ValueError('Only GF2 uses alternate step budgets')
        tag += f'_steps{args.steps}'
    out_dir = args.out_dir or (run_dir / 'eval' / tag)
    iters = dict(steps=args.steps, refine=args.refine_iters, early=EARLY_ITERS if not args.smoke else min(EARLY_ITERS, 5))
    shapes = load_shapes(args.shape_set, args.n_shapes)
    direct = candidate in ('GF3', 'GF4', 'GF5')
    if direct:
        iters['steps'] = 1
    config = dict(kind='w8_eval', grids=hashes(shapes), device=args.device, run=run_dir.name, candidate=candidate,
                  train_fingerprint=json.loads((run_dir / 'manifest.json').read_text('utf-8'))['fingerprint'],
                  shape_set=args.shape_set, n_shapes=args.n_shapes, protocol=args.protocol,
                  weights=args.weights, n_cand=N_CAND, steps=iters.get("steps", STEPS), cfg=None if direct else CFG, iters=iters,
                  bom_sizes=list(BOM_SIZES), pairing='stageA: starts seed 42, particles 100+i, x0 1000+i')
    prepare_run_dir(out_dir, config, code_files=code_files(), resume=True,
                    extra=dict(device=args.device))
    csv_path = out_dir / 'rows.csv'
    done = _done_keys(csv_path)
    snaps = list_snapshots(run_dir, args.snapshots)
    if not snaps:
        raise SystemExit(f'no snapshots matching {args.snapshots!r} in {run_dir / "snapshots"}')
    device = torch.device(args.device)
    targets = prepare_targets(shapes, device)
    from .variants import DENSE, pack
    if recipe.get('extra', {}).get('encoder') in DENSE:
        targets = [(*t[:5], pack(t[5], t[1]), *t[6:]) for t in targets]
    basis = sa.bspline_basis(25, 128, 5)
    basis_t = torch.as_tensor(basis)
    new = not csv_path.exists()
    with csv_path.open('a', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, restval='')
        if new:
            writer.writeheader()
        for snap in snaps:
            sha16 = file_sha256(snap)[:16]
            if any(k[2] == str(int(snap.stem[1:])) and sha != sha16 for k, sha in done.items()):
                raise ValueError(f'Snapshot changed since previous evaluation: {snap}')
            pending = [t for t in targets if (candidate, run_dir.name, str(int(snap.stem[1:])),
                                              args.weights, args.shape_set, t[0]) not in done]
            if not pending:
                continue
            model, step = load_weights(candidate, recipe, snap, args.weights, device)
            # warm-up: first-call overhead must not enter sample_ms
            formulations.sample(model.formulation, model, pending[0][5], n=N_CAND, steps=iters.get("steps", STEPS), cfg=CFG,
                                start=torch.as_tensor(pending[0][6]))
            t_snap = time.perf_counter()
            for target in pending:
                row = evaluate_shape(model, target, basis, basis_t, device, args.protocol, iters)
                row.update(sample_steps=iters['steps'], reference=recipe.get('extra', {}).get('reference'),
                           candidate=candidate, run=run_dir.name, snapshot=step, weights=args.weights,
                           shape_set=args.shape_set, shape=target[0], snapshot_sha16=sha16)
                writer.writerow(row)
                fh.flush()
            print(f'[eval_w8] {run_dir.name} u{step:06d} {args.weights}: {len(pending)} shapes '
                  f'in {time.perf_counter() - t_snap:.0f}s', flush=True)
            del model
    return csv_path


def _gmean(values):
    vals = [float(v) for v in values]
    if not vals or any(not (v > 0) for v in vals):
        return float('nan')
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def q_value(rows, column='q_e_arc_it200', snapshots=LATE_SNAPSHOTS) -> dict:
    """Q per (candidate, run, weights): median over units of the snapshot geometric mean.

    A unit needs every requested snapshot; incomplete units are reported, never silently used."""
    groups = {}
    for r in rows:
        if r.get(column, '') in ('', None):
            continue
        key = (r['candidate'], r['run'], r['weights'], r['shape_set'])
        values = groups.setdefault(key, {}).setdefault(r['shape'], {})
        step = int(r['snapshot'])
        if step in values:
            raise ValueError(f"Duplicate observation: {key}, {r['shape']}, {step}")
        value = float(r[column])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'Invalid geometric mean input: {value}')
        values[step] = value
    out = {}
    for key, shapes in groups.items():
        units, incomplete = {}, []
        for shape, per_snap in shapes.items():
            if not all(s in per_snap for s in snapshots):
                incomplete.append(shape)
                continue
            units.setdefault(unit_of(shape), []).append(_gmean(per_snap[s] for s in snapshots))
        unit_vals = [_gmean(v) for v in units.values()]
        out[key] = dict(q=statistics.median(unit_vals) if unit_vals else float('nan'),
                        n_units=len(unit_vals), n_shapes=len(shapes), incomplete=sorted(incomplete), column=column)
    return out


def summarize(paths, snapshots=LATE_SNAPSHOTS):
    rows = []
    for p in paths:
        with open(p, encoding='utf-8', newline='') as fh:
            rows.extend(csv.DictReader(fh))
    result = {}
    for col in ('q_e_arc_it200', 'qp_e_par_it200', 'q_e_arc_it25', 'qp_e_par_it25'):
        for key, val in q_value(rows, col, snapshots).items():
            result.setdefault(key, {})[col] = val
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Evaluate W8 snapshots (stage A pairing, Q metric).')
    ap.add_argument('--run_dir', type=pathlib.Path, required=True)
    ap.add_argument('--snapshots', default='late',
                    help="'late' (9990,11655,13320), 'all', or comma-separated update counts")
    ap.add_argument('--weights', choices=WEIGHTS, default='raw')
    ap.add_argument('--shape_set', choices=['VAL', 'CONF25'], default='VAL')
    ap.add_argument('--n_shapes', type=int, default=25)
    ap.add_argument('--protocol', choices=['full', 'reduced'], default='full')
    ap.add_argument('--refine_iters', type=int, default=REFINE_ITERS)
    ap.add_argument('--out_dir', type=pathlib.Path, default=None)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--steps', type=int, choices=(1, 2, 4, 16), default=16)
    ap.add_argument('--smoke', action='store_true', help='tiny settings for tests (own output tag)')
    return ap.parse_args(argv)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'summarize':
        snaps = LATE_SNAPSHOTS
        paths = argv[1:]
        if paths and paths[0].startswith('--snapshots='):
            snaps = tuple(int(s) for s in paths[0].split('=', 1)[1].split(','))
            paths = paths[1:]
        results = summarize(paths, snaps)
        if not results:
            raise ValueError('No evaluation rows')
        for path in paths:
            with open(path, encoding='utf-8', newline='') as fh:
                for row in csv.DictReader(fh):
                    if row['candidate'] == 'GF2' and row.get('sample_steps') != '16':
                        raise ValueError('Shortcut screening requires 16 steps')
                    if (row.get('early_iters'), row.get('final_iters')) != ('25', '200'):
                        raise ValueError('Screening requires real 25/200 iteration budgets')
        for key, cols in results.items():
            expected = 24 if key[-1] == 'VAL' else 25
            if len(cols) != 4 or any(c['incomplete'] or c['n_units'] != expected for c in cols.values()):
                raise ValueError(f'Incomplete screening panel: {key}')
            if any(c['n_shapes'] != 25 for c in cols.values()):
                raise ValueError(f'Missing shape in screening panel: {key}')
            print(json.dumps(dict(zip(('candidate', 'run', 'weights', 'shape_set'), key)) | cols))
        return 0
    args = parse_args(argv)
    if args.smoke:
        args.refine_iters = min(args.refine_iters, 10)
    print(evaluate(args))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
