"""E1.0: dense boustrophedon reference survey -> frozen H_ref per (shape, kernel) (plan P6, [R1-M4]).

For every shape, kernel and noise seed, a boustrophedon over [0, 1]^2 is driven from the common E1
start (approach to the first lane corner included). Point measurements are taken at half the
mission spacing (ds/2) with the same sensor, noise model and belief builder as the blind missions
(`run_blind_missions.SpacedSensor`, `variant_runner.build_belief`). The observations are fed to the
belief in chunks of the mission round length L, so the Attentive Kernel gets as many refits
(observe calls) per unit distance as in a mission.

Two lane spacings are surveyed: 0.05 (length about 21, the primary reference) and 0.025 (about
41, saturation check). Saturation rule ([R1-M4], fixed before any method run): if the median H
over noise seeds drops by more than 5 % of (H_0 - H_ref_0.05) with the denser survey, the dense
survey becomes the reference for that (shape, kernel). The decision is written to h_ref.json.

Run from the repository root:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/as_reference.py --exp_id e1_0_href_val
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import statistics
import sys
import time

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import run_blind_missions as rbm  # noqa: E402  (also sets sys.path)
from research_2026_12 import belief_metrics, fingerprint, horizons, rng_streams  # noqa: E402

SPACINGS = (0.05, 0.025)
SATURATION_FRAC = 0.05
SPREAD_FRAC = 0.10


def boustrophedon(spacing: float, start) -> np.ndarray:
    """Polyline: start -> (m, m) -> horizontal lanes at y = m, m + spacing, ... (m = spacing/2)."""
    m = spacing / 2.0
    ys = np.arange(m, 1.0 - m + 1e-9, spacing)
    pts = [np.asarray(start, dtype=np.float64)]
    for i, y in enumerate(ys):
        xa, xb = (m, 1.0 - m) if i % 2 == 0 else (1.0 - m, m)
        pts += [np.array([xa, y]), np.array([xb, y])]
    return np.stack(pts)


def split_by_length(path: np.ndarray, chunk: float) -> list[np.ndarray]:
    """Cut a polyline into consecutive pieces of arc length `chunk` (last piece shorter)."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    cuts = np.arange(chunk, total - 1e-9, chunk)
    bounds = np.concatenate([[0.0], cuts, [total]])

    def point_at(d):
        i = int(np.clip(np.searchsorted(cum, d, side='right') - 1, 0, len(seg) - 1))
        t = 0.0 if seg[i] == 0 else (d - cum[i]) / seg[i]
        return path[i] + t * (path[i + 1] - path[i])

    pieces = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        inner = path[(cum > a + 1e-12) & (cum < b - 1e-12)]
        pieces.append(np.vstack([point_at(a), *inner, point_at(b)]) if len(inner)
                      else np.vstack([point_at(a), point_at(b)]))
    return pieces


def survey(kernel: str, shape: str, truth: np.ndarray, seed: int, spacing: float, a, device) -> dict:
    """One dense survey -> metrics row (H, H_0, n_obs, length)."""
    import sample_annealed_mission as sam
    import variant_runner as vr
    rs = rng_streams.RngStreams(a.family, shape, seed)          # same start/planner seed as E1
    start = rbm.common_start(rs)
    pseed = int(rs.seed_of('planner') % (2 ** 31 - 1))
    noise = rng_streams.RngStreams(a.family + 'ref', shape, seed).noise(a.noise)   # own noise stream
    truth_t = torch.as_tensor(truth, dtype=torch.float32)
    truth64 = rbm.truth_on_grid(truth)
    belief = vr.build_belief(sam.CONDITION, truth_t.to(device), seed=pseed, device=device,
                             gp_noise=a.gp_noise, gp_lengthscale=0.08, dtype=torch.float64,
                             kernel=kernel, ak_fit_iters=a.ak_fit_iters)
    sensor = rbm.SpacedSensor(truth_t, a.ds / 2.0, noise)
    path = boustrophedon(spacing, start)
    t0 = time.perf_counter()
    for r, piece in enumerate(split_by_length(path, a.seg_budget)):
        pts, vals = sensor(r, torch.as_tensor(piece))
        if len(vals):
            belief.observe(pts.to(device), vals.to(device))
    mu, sd = belief.posterior_grid()
    mu = mu.detach().cpu().double().numpy()
    sd = sd.detach().cpu().double().numpy()
    row = belief_metrics.belief_row(mu, sd, truth64)
    h0 = belief_metrics.belief_row(np.zeros_like(mu), np.ones_like(sd), truth64)['hellinger']
    return dict(kernel=kernel, shape=shape, seed=seed, spacing=spacing,
                length=float(horizons.polyline_length(path)), n_obs=sensor.n_obs,
                n_chunks=len(sensor.round_len), H=row['hellinger'], H0=h0,
                belief_rmse=row.get('belief_rmse'), seconds=time.perf_counter() - t0,
                start_x=float(start[0]), start_y=float(start[1]))


def freeze(rows: list[dict]) -> dict:
    """Per (kernel, shape): medians per spacing, saturation decision, acceptance checks."""
    out: dict = {}
    keys = sorted({(r['kernel'], r['shape']) for r in rows})
    for kernel, shape in keys:
        sel = [r for r in rows if r['kernel'] == kernel and r['shape'] == shape]
        h0 = sel[0]['H0']
        med = {s: statistics.median(r['H'] for r in sel if r['spacing'] == s)
               for s in SPACINGS if any(r['spacing'] == s for r in sel)}
        spread = {s: (max(r['H'] for r in sel if r['spacing'] == s)
                      - min(r['H'] for r in sel if r['spacing'] == s)) for s in med}
        primary = med[SPACINGS[0]]
        gap = h0 - primary
        saturated = True
        if SPACINGS[1] in med:
            saturated = (primary - med[SPACINGS[1]]) <= SATURATION_FRAC * gap
        used = SPACINGS[0] if saturated else SPACINGS[1]
        h_ref = med[used]
        out.setdefault(kernel, {})[shape] = dict(
            H0=h0, H_ref=h_ref, spacing_used=used, saturated=bool(saturated),
            H_median={str(s): v for s, v in med.items()},
            H_spread={str(s): v for s, v in spread.items()},
            accept_below_prior=bool(h_ref < h0),
            accept_spread=bool(spread[used] < SPREAD_FRAC * (h0 - h_ref)) if h0 > h_ref else False,
            n_seeds=len({r['seed'] for r in sel}))
    return out


def build_parser():
    p = argparse.ArgumentParser(description='E1.0 dense boustrophedon reference survey (H_ref).')
    p.add_argument('--exp_id', required=True)
    p.add_argument('--out_root', default=str(rbm.DEFAULT_OUT_ROOT))
    p.add_argument('--family', default='E1', help='Random-stream family of the missions (start, AK seed).')
    p.add_argument('--shape_set', default='VAL', choices=['VAL', 'CONF25'])
    p.add_argument('--shapes', default='')
    p.add_argument('--kernels', default='rbf,ak')
    p.add_argument('--seeds', default='0,1,2')
    p.add_argument('--spacings', default=','.join(map(str, SPACINGS)))
    p.add_argument('--seg_budget', type=float, default=5.0, help='Chunk length = mission round length.')
    p.add_argument('--ds', type=float, default=5.0 / 64, help='Mission spacing; the survey uses ds/2.')
    p.add_argument('--noise', type=float, default=0.05)
    p.add_argument('--gp_noise', type=float, default=0.05)
    p.add_argument('--ak_fit_iters', type=int, default=200)
    p.add_argument('--truth_res', type=int, default=96)
    p.add_argument('--max_minutes', type=float, default=120.0)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    kernels = [k for k in a.kernels.split(',') if k]
    seeds = [int(s) for s in a.seeds.split(',') if s]
    spacings = [float(s) for s in a.spacings.split(',') if s]
    if set(kernels) - {'rbf', 'ak'} or set(spacings) - set(SPACINGS):
        raise ValueError('kernels must be rbf/ak and spacings a subset of 0.05,0.025')
    names = [s for s in a.shapes.split(',') if s] or None
    shapes = rbm.load_shape_set(a.shape_set, names, a.truth_res)
    run_dir = pathlib.Path(a.out_root) / a.exp_id
    config = dict(protocol='as_reference_v1', family=a.family, shape_set=a.shape_set,
                  seg_budget=a.seg_budget, ds_survey=a.ds / 2.0, noise=a.noise, gp_noise=a.gp_noise,
                  ak_fit_iters=a.ak_fit_iters, truth_res=a.truth_res, lengthscale=0.08,
                  saturation_frac=SATURATION_FRAC, spread_frac=SPREAD_FRAC,
                  device_type='cuda' if str(a.device).startswith('cuda') else 'cpu')
    if a.shape_set == 'CONF25':
        # Glyph targets depend on font rendering: fingerprint the full target set like
        # run_blind_missions does (VAL configs stay unchanged for resume compatibility).
        from research_2026_12 import confirm_shapes
        full = rbm.load_shape_set('CONF25', None, a.truth_res) if names else shapes
        config['truth_sha256'] = confirm_shapes.hashes(full)
    files = rbm.code_files()
    files['as_reference.py'] = _HERE / 'as_reference.py'
    fingerprint.prepare_run_dir(run_dir, config, code_files=files, resume=a.resume)
    cells_dir = run_dir / 'cells'
    cells_dir.mkdir(exist_ok=True)
    ignore = run_dir / '.gitignore'
    if not ignore.exists():
        ignore.write_text('cells/\n', encoding='ascii')
    t_start = time.perf_counter()
    rows, todo = [], [(k, sh, tr, sd, sp) for k in kernels for sh, tr in shapes
                      for sd in seeds for sp in spacings]
    for i, (kernel, shape, truth, seed, spacing) in enumerate(todo):
        f = cells_dir / f'{kernel}__{shape}__s{seed}__{spacing}.json'
        if not f.is_file():
            if (time.perf_counter() - t_start) / 60.0 > a.max_minutes:
                print('[href] time budget reached, continue with --resume', flush=True)
                break
            row = survey(kernel, shape, truth, seed, spacing, a, a.device)
            f.write_text(json.dumps(row), encoding='utf-8')
            print(f'[href] [{i + 1}/{len(todo)}] {kernel}/{shape}/s{seed}/{spacing}: '
                  f'H={row["H"]:.4f} H0={row["H0"]:.4f} n_obs={row["n_obs"]} {row["seconds"]:.1f}s',
                  flush=True)
        rows.append(json.loads(f.read_text(encoding='utf-8')))
    if rows:
        with (run_dir / 'surveys.csv').open('w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    complete = len(rows) == len(todo)
    status = dict(total=len(todo), complete_cells=len(rows), complete=complete,
                  minutes=(time.perf_counter() - t_start) / 60.0)
    if complete:
        frozen = freeze(rows)
        (run_dir / 'h_ref.json').write_text(json.dumps(frozen, indent=1), encoding='utf-8')
        flat = [v for k in frozen.values() for v in k.values()]
        status.update(n_targets=len(flat), all_below_prior=all(v['accept_below_prior'] for v in flat),
                      n_spread_ok=sum(v['accept_spread'] for v in flat),
                      n_unsaturated=sum(not v['saturated'] for v in flat))
    (run_dir / 'status.json').write_text(json.dumps(status, indent=1), encoding='utf-8')
    print(f'[href] status: {status}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
