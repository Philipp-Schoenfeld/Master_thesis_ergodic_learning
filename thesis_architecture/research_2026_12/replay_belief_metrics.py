"""Read-only replay of per-round belief metrics from an archived exploration-comparison DB.

Sanity check for ``belief_metrics`` (W3-0r): for one shape (or all), every (kernel, method,
variant, seed) run and every round, decode the stored 64x64 float16 ``mu``/``sd`` blobs and the
stored truth (bilinear-resampled to the belief grid exactly like ``run_mission_eval._truth_like``),
then compute ``belief_metrics.belief_row``. Round 0 is the zero-mean GP prior (mu = 0 -> uniform
density, sd = sqrt(prior variance)). The stored ``belief_rmse`` column is reported next to the
recomputed one as a cross-check of decoding and orientation.

Archived DBs are only opened through ``ro_db`` (read-only, no side files).

Usage:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/replay_belief_metrics.py \
        --db <archive.db> --shape A --out_csv <file.csv> [--out_png <file.png>]
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import belief_metrics as bm  # noqa: E402
from research_2026_12.ro_db import ro_connect  # noqa: E402
from research_2026_12.horizons import polyline_length  # noqa: E402


def resample_bilinear(grid: np.ndarray, size: int) -> np.ndarray:
    """Bilinear resampling with align_corners=True (as torch.nn.functional.interpolate)."""
    import torch
    t = torch.as_tensor(grid, dtype=torch.float64)[None, None]
    return torch.nn.functional.interpolate(t, size=(size, size), mode='bilinear',
                                           align_corners=True)[0, 0].numpy()


def decode_grid(blob: bytes, dtype=np.float16) -> np.ndarray:
    a = np.frombuffer(blob, dtype=dtype).astype(np.float64)
    r = int(round(np.sqrt(a.size)))
    if r * r != a.size:
        raise ValueError(f'blob of {a.size} values is not square')
    return a.reshape(r, r)


def replay(db: str, shape: str | None, prior_var: float = 1.0) -> list[dict]:
    rows: list[dict] = []
    with ro_connect(db) as con:
        truths = {s: (res, blob) for s, res, blob in con.execute('SELECT shape, res, truth FROM truths')}
        q = 'SELECT id, shape, kernel, method, variant, seed FROM runs'
        runs = con.execute(q + (' WHERE shape=?' if shape else '') + ' ORDER BY id',
                           (shape,) if shape else ()).fetchall()
        for rid, shp, kern, meth, var, seed in runs:
            res, tblob = truths[shp]
            truth_raw = np.frombuffer(tblob, dtype=np.float32).astype(np.float64).reshape(res, res)
            rr = con.execute('SELECT round, mu, sd, segment, belief_rmse, path_len FROM rounds '
                             'WHERE run_id=? ORDER BY round', (rid,)).fetchall()
            if not rr:
                continue
            g = decode_grid(rr[0][1]).shape[0]
            truth = resample_bilinear(truth_raw, g)
            mu_prev = np.zeros((g, g))
            base = dict(run_id=rid, shape=shp, kernel=kern, method=meth, variant=var, seed=seed)
            prior = bm.belief_row(mu_prev, np.full((g, g), np.sqrt(prior_var)), truth)
            rows.append(dict(base, round=0, cum_len=0.0, stored_belief_rmse=float('nan'), **prior))
            cum = 0.0
            for rnd, mub, sdb, segb, st_rmse, plen in rr:
                mu, sd = decode_grid(mub), decode_grid(sdb)
                seg = np.frombuffer(segb, dtype=np.float32).reshape(-1, 2) if segb else np.zeros((0, 2))
                cum += polyline_length(seg)
                row = bm.belief_row(mu, sd, truth, mu_prev)
                rows.append(dict(base, round=int(rnd) + 1, cum_len=cum, stored_path_len=plen,
                                 stored_belief_rmse=st_rmse, **row))
                mu_prev = mu
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--db', required=True, help='archived exploration_comparison*.db (opened read-only)')
    ap.add_argument('--shape', default=None, help='restrict to one shape (default: all)')
    ap.add_argument('--prior_var', type=float, default=1.0, help='GP prior variance for the round-0 row')
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--out_png', default=None)
    a = ap.parse_args(argv)
    rows = replay(a.db, a.shape, a.prior_var)
    out = pathlib.Path(a.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    d = np.array([r['belief_rmse'] - r['stored_belief_rmse'] for r in rows if r['round'] > 0])
    print(f'{len(rows)} rows -> {out}; |recomputed - stored belief_rmse| max {np.nanmax(np.abs(d)):.2e}')
    if a.out_png:
        plot(rows, a.out_png)
    return 0


def plot(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics = [('hellinger', 'Hellinger(truth, belief)'), ('kl_truth_belief', 'KL(truth || belief) [nats]'),
               ('belief_change', 'belief change KL(b_t || b_t-1) [nats]'),
               ('uncertainty_proxy', 'uncertainty proxy: sum of marginal variances')]
    kernels = sorted({r['kernel'] for r in rows})
    methods = sorted({r['method'] for r in rows})
    cmap = plt.get_cmap('tab10')
    fig, axes = plt.subplots(len(kernels), len(metrics), figsize=(4.2 * len(metrics), 3.4 * len(kernels)),
                             squeeze=False, facecolor='white')
    for i, k in enumerate(kernels):
        for j, (m, lab) in enumerate(metrics):
            ax = axes[i, j]
            for c, meth in enumerate(methods):
                sub = [r for r in rows if r['kernel'] == k and r['method'] == meth]
                for key in sorted({(r['variant'], r['seed']) for r in sub}):
                    rs = sorted((r for r in sub if (r['variant'], r['seed']) == key), key=lambda r: r['round'])
                    ax.plot([r['round'] for r in rs], [r[m] for r in rs], color=cmap(c % 10), lw=1.4,
                            alpha=0.8, label=meth if key == min({(r['variant'], r['seed']) for r in sub}) else None)
            ax.set_title(f'{k}: {lab}', fontsize=9, color='#1A1A2E')
            ax.set_xlabel('round (0 = prior)', color='#555')
            ax.grid(alpha=0.2)
            for s in ax.spines.values():
                s.set_color('#ccc')
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f'Read-only replay, shape {rows[0]["shape"]}', color='#1A1A2E')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    raise SystemExit(main())
