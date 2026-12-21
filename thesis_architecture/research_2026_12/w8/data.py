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
                  trans_range=0.08, noise_std=0.01, *, geometry=None, noise=None, grids=None, clamp=True):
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
    x_out = x_out + jitter(x_out) * noise_std
    coords = transform(particles[:, :, :2])
    coords = coords + jitter(coords) * noise_std
    if clamp:
        x_out, coords = x_out.clamp(0, 1), coords.clamp(0, 1)
    parts = torch.cat([coords, particles[:, :, 2:3]], dim=-1)
    if grids is not None:
        from .variants import pack
        line = torch.linspace(0, 1, 64, device=device)
        dest = torch.cartesian_prod(line, line).flip(-1).expand(b, -1, -1).clone()
        dest[flip, :, 0] = 1 - dest[flip, :, 0]
        src = torch.bmm((dest-centroids-trans)/scales, rot) + centroids
        image = torch.nn.functional.grid_sample(grids[:, None], (2*src-1).view(b, 64, 64, 2),
                                                align_corners=True)
        parts = pack(parts, image)
    return x_out, parts


# TR1: particles below this fraction of their density's maximum do not take part in the rejection
# check (review #48 G5). The cutoff applies to each sampled density value individually.
TR1_MASS_FLOOR = 1e-3


def _bounded_shift(prop, checked, limit, generator):
    """Draw one common translation from the feasible box after jitter, or leave infeasible rows."""
    ignore = ~checked[..., None]
    low = (-prop.masked_fill(ignore, torch.inf).amin(1)).clamp_min(-limit)
    high = (1 - prop.masked_fill(ignore, -torch.inf).amax(1)).clamp_max(limit)
    u = torch.rand(low.shape, device=prop.device, generator=generator)
    shift = torch.where((low <= high).all(1, keepdim=True), low + u * (high - low), 0.)
    return prop + shift[:, None]


def make_batch(data: tuple, idx, streams: dict, recipe, diagnostics=None) -> tuple:
    """Clean targets -> (augmented trajectories, augmented particles) for one logical batch."""
    clean, dens_idx, grids = data
    parts = sample_particles(grids, dens_idx[idx], recipe.n_particles, clean.device,
                             mode=recipe.sample_mode, generator=streams['particles'])
    from .variants import DENSE, pack
    dense = recipe.extra.get('encoder') in DENSE
    images = grids[dens_idx[idx]] if dense else None
    if not recipe.augment:
        if dense:
            parts = pack(parts, torch.nn.functional.interpolate(
                images[:, None], size=64, mode='bilinear', align_corners=True))
        return clean[idx], parts
    kwargs = dict(p_flip=recipe.p_flip, rot_range=recipe.rot_range,
                         scale_range=tuple(recipe.scale_range), trans_range=recipe.trans_range,
                         noise_std=recipe.noise_std, geometry=streams['geometry'],
                         noise=streams['noise'])
    if recipe.extra.get('training') != 'reject':
        return augment_batch(clean[idx], parts, grids=images, **kwargs)
    # TR1 rejects a complete synchronized proposal if a trajectory control point or a particle with
    # non-negligible mass leaves the domain (review #48 G5: checking every particle let near-zero-mass
    # boundary particles veto about a third of all proposals). Negligible-mass particles that leave
    # the domain are clamped afterwards; their count is logged.
    if recipe.p_flip != 0:
        raise ValueError('TR1 requires p_flip == 0: the fallback (1-r)I + rF is a similarity only '
                         'without flips')
    if dense:
        raise ValueError('TR1 is not combined with dense encoders (review #48 G3)')
    nxi = recipe.nxi
    orig = torch.cat((clean[idx], parts[..., :2]), 1)
    if ((orig < 0) | (orig > 1)).any():
        raise ValueError('TR1 needs feasible unaugmented inputs')
    mu_max = grids[dens_idx[idx]].flatten(1).amax(1).clamp_min(1e-12)
    heavy = parts[..., 2] >= TR1_MASS_FLOOR * mu_max[:, None]
    checked = torch.cat((torch.ones_like(heavy[:, :1]).expand(-1, nxi), heavy), 1)
    pending = torch.arange(len(idx), device=clean.device)
    accepted = orig.clone()
    tries = torch.zeros_like(pending)
    for attempt in range(8):
        if not len(pending):
            break
        # Reserve two proposals for wide supports. Stay within the configured ranges.
        proposal = kwargs
        if attempt >= 6:
            lo, hi = recipe.scale_range
            proposal = dict(kwargs, scale_range=(lo, lo + 0.1 * (hi - lo)),
                            rot_range=recipe.rot_range / 4, trans_range=0.)
        traj, cloud = augment_batch(clean[idx[pending]], parts[pending], clamp=False, **proposal)
        prop = torch.cat((traj, cloud[..., :2]), 1)
        if attempt >= 6:
            prop = _bounded_shift(prop, checked[pending], recipe.trans_range, streams['geometry'])
        inside = ((prop >= 0) & (prop <= 1)).all(-1)
        valid = (inside | ~checked[pending]).all(1)
        accepted[pending] = prop
        tries[pending] += 1
        pending = pending[~valid]
    if len(pending):
        delta = accepted[pending] - orig[pending]
        margin = torch.where(delta > 0, 1-orig[pending], orig[pending])
        ratio = margin / delta.abs().clamp_min(1e-12)
        ratio = ratio.masked_fill(~checked[pending][..., None] | (delta == 0), float('inf'))
        ratio = ratio.amin((1, 2)).clamp(max=1)
        accepted[pending] = orig[pending] + (0.99999*ratio[:, None, None])*delta
    outside = ((accepted < 0) | (accepted > 1)).any(-1)
    accepted = accepted.clamp(0, 1)
    if diagnostics is not None:
        failed = torch.zeros_like(tries)
        failed[pending] = 1
        diagnostics['augmentation'] = torch.stack((dens_idx[idx], tries, failed), -1).tolist()
        diagnostics['augmentation_light_clamped'] = int((outside & ~checked).sum())
    parts[..., :2] = accepted[:, nxi:]
    return accepted[:, :nxi], parts
