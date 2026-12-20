"""LM training data, particle sampling and augmentation with explicit random streams.

Origin: ``sample_particles`` and ``augment_batch`` are ports of the generator-aware versions in
the unet2 worktree (``thesis_architecture/flow_matching_runner_start.py``, uncommitted diff on
top of 38fa187a, reviewed in E3b/E3c). The shared runner on this branch has the same numerics
but draws from the global RNG; it is not patched while RQ1/RQ2 runs can still resume
(decisions.md, W8 pre-registration point 10). Only the source of randomness differs.

The LM database is opened strictly read-only (``ro_db.open_ro``).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from dataclasses import dataclass

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_RESEARCH = _HERE.parent
_THESIS = _RESEARCH.parent
REPO_ROOT = _THESIS.parent
DEFAULT_DB = REPO_ROOT / 'transfer' / 'ergodic_dataset_lm_nxi25.db'

for _p in (str(_RESEARCH), str(_THESIS), str(_THESIS / 'ergodic_dataset_generator'),
           str(REPO_ROOT / 'bsplinax-main')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

STREAM_NAMES = ('epoch', 'particles', 'geometry', 'noise', 'source', 'time', 'dropout', 'viz')


def make_streams(seed: int, device) -> dict:
    """One torch.Generator per random purpose (same seed offsets as the worktree trainer)."""
    return {name: torch.Generator(device=device).manual_seed(seed + i)
            for i, name in enumerate(STREAM_NAMES, 2)}


@dataclass
class LMSplit:
    targets: np.ndarray          # (M, nxi, 2) float32 control points
    density_index: np.ndarray    # (M,) int64 index into grids
    grids: np.ndarray            # (K, H, W) float32, each normalized to max 1
    density_params: list         # K JSON strings (identity of each density)
    shape_names: list            # M shape names


def load_split(db=DEFAULT_DB, split: str = 'train', nxi: int = 25, grid_res: int = 128,
               limit: int | None = None) -> LMSplit:
    """Rows of one split with their exact B-spline control points (``target_cps`` path)."""
    from ro_db import open_ro
    from shape_library import pdf_on_grid
    con = open_ro(db)
    try:
        sql = ("SELECT control_points, shape_name, density_params, nxi FROM ergodic_pairs "
               "WHERE split = ? ORDER BY id ASC")
        rows = con.execute(sql + (f" LIMIT {int(limit)}" if limit else ""), (split,)).fetchall()
    finally:
        con.close()
    if not rows:
        raise ValueError(f'split {split!r} is empty in {db}')
    targets, index, names, params, grids, seen = [], [], [], [], [], {}
    for blob, name, dparams, row_nxi in rows:
        if row_nxi != nxi:
            raise ValueError(f'row nxi={row_nxi} differs from requested nxi={nxi}')
        cp = np.frombuffer(blob, dtype=np.float32).reshape(-1, 2)
        if cp.shape[0] != nxi:
            raise ValueError(f'control_points has {cp.shape[0]} points, expected {nxi}')
        if dparams not in seen:
            # Normalize in float64, then cast (same order as the worktree's _load_shapes).
            grid, _, _ = pdf_on_grid(json.loads(dparams), resolution=grid_res)
            grid = np.array(grid, dtype=np.float64)
            if grid.max() > 0:
                grid /= grid.max()
            grid = grid.astype(np.float32)
            seen[dparams] = len(grids)
            grids.append(grid)
            params.append(dparams)
        targets.append(cp.copy())
        index.append(seen[dparams])
        names.append(name)
    return LMSplit(np.stack(targets), np.asarray(index, dtype=np.int64), np.stack(grids),
                   params, names)


def tile_copies(split: LMSplit, copies: int, device) -> tuple:
    """Epoch tensors: every trajectory ``copies`` times (25 copies -> 666 updates/epoch at 256)."""
    x = torch.as_tensor(np.repeat(split.targets, copies, axis=0), device=device)
    idx = torch.as_tensor(np.repeat(split.density_index, copies), device=device)
    grids = torch.as_tensor(split.grids, device=device)
    return x, idx, grids


def sample_particles(density_grids, shape_indices, n, device, threshold=1e-5, mode='uniform', *,
                     generator=None):
    """n particles [x, y, mu] per batch item from the density grids (worktree port)."""
    b = shape_indices.shape[0]
    h, w = density_grids.shape[1], density_grids.shape[2]
    flat = density_grids[shape_indices].to(device).view(b, -1)
    weights = (flat > threshold).float() if mode == 'uniform' else flat + 1e-7
    idx = torch.multinomial(weights, num_samples=n, replacement=True, generator=generator)
    sy, sx = idx // w, idx % w
    nx = (torch.rand(b, n, device=device, generator=generator) - 0.5) / (w - 1)
    ny = (torch.rand(b, n, device=device, generator=generator) - 0.5) / (h - 1)
    px = torch.clamp(sx.float() / (w - 1) + nx, 0.0, 1.0)
    py = torch.clamp(sy.float() / (h - 1) + ny, 0.0, 1.0)
    return torch.stack([px, py, torch.gather(flat, 1, idx)], dim=-1)


def augment_batch(x, particles, p_flip=0.2, rot_range=20.0, scale_range=(0.75, 1.25),
                  trans_range=0.08, noise_std=0.01, *, geometry=None, noise=None):
    """Synchronized rotation/scale/translation/flip of trajectory and particles (worktree port).

    The clamp to [0, 1] is kept on purpose (current recipe); TR1 replaces it as a candidate."""
    b, device = x.shape[0], x.device
    centroids = x.mean(dim=1, keepdim=True)
    angles = (torch.rand(b, device=device, generator=geometry) * 2 - 1) * rot_range * (math.pi / 180.0)
    c, s = torch.cos(angles), torch.sin(angles)
    rot = torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=1)
    scales = torch.empty(b, 1, 1, device=device).uniform_(*scale_range, generator=geometry)
    trans = torch.empty(b, 1, 2, device=device).uniform_(-trans_range, trans_range, generator=geometry)
    flip = torch.rand(b, device=device, generator=geometry) < p_flip

    def transform(pts):
        out = torch.bmm(pts - centroids, rot.transpose(1, 2)) + centroids
        out = (out - centroids) * scales + centroids + trans
        out[flip, :, 0] = 1.0 - out[flip, :, 0]
        return out

    def jitter(z):
        if noise is None:
            return torch.randn_like(z)
        return torch.randn(z.shape, device=device, dtype=z.dtype, generator=noise)

    x_out = transform(x)
    x_out = torch.clamp(x_out + jitter(x_out) * noise_std, 0.0, 1.0)
    coords = transform(particles[:, :, :2])
    coords = torch.clamp(coords + jitter(coords) * noise_std, 0.0, 1.0)
    return x_out, torch.cat([coords, particles[:, :, 2:3]], dim=-1)


def make_batch(data: tuple, idx, streams: dict, recipe) -> tuple:
    """Clean targets -> (augmented trajectories, augmented particles) for one logical batch."""
    clean, dens_idx, grids = data
    parts = sample_particles(grids, dens_idx[idx], recipe.n_particles, clean.device,
                             mode=recipe.sample_mode, generator=streams['particles'])
    if not recipe.augment:
        return clean[idx], parts
    return augment_batch(clean[idx], parts, p_flip=recipe.p_flip, rot_range=recipe.rot_range,
                         scale_range=tuple(recipe.scale_range), trans_range=recipe.trans_range,
                         noise_std=recipe.noise_std, geometry=streams['geometry'],
                         noise=streams['noise'])
