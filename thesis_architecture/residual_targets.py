r"""
residual_targets.py
===================
Synthetic active-sensing residual densities for label-free training (opt-in, 2026-12-10).

The generators are trained on the 750 full target shapes, but in the active-sensing benchmark
every round after the first plans against what is left of the target after the agent's
previous path, and the plan has to start where that path ended. This module fakes such rounds
on the fly: a random smooth partial path is drawn over the target, the part of the density
inside its sensor footprint is removed (most of it), and the path's end point becomes the start
of the plan.

    density_r(x) = density(x) * (1 - strength * coverage(x)),
    coverage(x)  = max_t exp(-|x - p_t|^2 / (2 r^2)),  r = sensor radius 0.06,

then normalised to max 1 like the full targets. A round whose residual keeps less than
`min_mass` of the original mass (the path covered almost everything) falls back to the full
target. This is an approximation of the benchmark's coverage debt, not a copy of it -- good
enough to put partially covered, multimodal targets and arbitrary start points into the
training distribution.
"""
import math

import torch

SENSOR_RADIUS = 0.06


def random_partial_paths(n, n_pts=64, n_ctrl=6, length=(0.4, 2.0), margin=0.05, device='cpu',
                         generator=None):
    """(n, n_pts, 2) smooth random paths inside [margin, 1 - margin]^2.

    A random walk of `n_ctrl` control points with heading changes of at most 90 degrees and a
    random total length, densified by linear interpolation and smoothed with a short moving
    average. Only their footprint and end point matter here, not their exact shape."""
    g = generator
    L = torch.empty(n, 1, device=device).uniform_(*length, generator=g)
    step = L / (n_ctrl - 1)
    p0 = torch.empty(n, 2, device=device).uniform_(margin, 1 - margin, generator=g)
    head = torch.empty(n, device=device).uniform_(0, 2 * math.pi, generator=g)
    pts = [p0]
    for _ in range(n_ctrl - 1):
        head = head + torch.empty(n, device=device).uniform_(-math.pi / 2, math.pi / 2, generator=g)
        nxt = pts[-1] + step * torch.stack([head.cos(), head.sin()], dim=-1)
        # reflect at the walls instead of clipping, so the path does not stick to them
        nxt = torch.where(nxt < margin, 2 * margin - nxt, nxt)
        nxt = torch.where(nxt > 1 - margin, 2 * (1 - margin) - nxt, nxt)
        pts.append(nxt.clamp(margin, 1 - margin))
    ctrl = torch.stack(pts, dim=1)                                          # (n, n_ctrl, 2)
    s = torch.linspace(0, n_ctrl - 1, n_pts, device=device)
    i0 = s.floor().long().clamp(max=n_ctrl - 2)
    w = (s - i0.float()).view(1, -1, 1)
    path = ctrl[:, i0] * (1 - w) + ctrl[:, i0 + 1] * w                      # (n, n_pts, 2)
    k = 5
    pad = torch.cat([path[:, :1].expand(-1, k // 2, -1), path, path[:, -1:].expand(-1, k // 2, -1)], 1)
    path = pad.unfold(1, k, 1).mean(-1)                                     # moving average
    path[:, -1] = ctrl[:, -1]                                               # keep the true end point
    return path


def coverage_map(paths, res, radius=SENSOR_RADIUS, chunk=16):
    """(n, n_pts, 2) paths -> (n, res, res) footprint max_t exp(-d^2 / 2r^2), grid indexed [y, x]
    like the target densities (`target_coeffs_from_grid` / `sample_particles`)."""
    n, T, _ = paths.shape
    ax = torch.linspace(0, 1, res, device=paths.device, dtype=paths.dtype)
    gy, gx = torch.meshgrid(ax, ax, indexing='ij')
    grid = torch.stack([gx, gy], dim=-1).view(1, 1, res * res, 2)
    cov = paths.new_zeros(n, res * res)
    for i in range(0, T, chunk):
        d2 = ((paths[:, i:i + chunk].unsqueeze(2) - grid) ** 2).sum(-1)    # (n, c, R*R)
        cov = torch.maximum(cov, torch.exp(-d2 / (2 * radius ** 2)).amax(dim=1))
    return cov.view(n, res, res)


def residual_batch(densities, frac, strength=0.9, min_mass=0.1, device=None, generator=None):
    """Replace a random `frac` of the (B, R, R) targets by residuals of a random partial path.

    Returns (densities', mask (B,) bool, ends (B, 2)): `ends` is the end point of the partial
    path for the replaced rows (the start of the next plan) and NaN elsewhere; rows whose
    residual kept less than `min_mass` of the mass are left unchanged and unmasked."""
    dev = device or densities.device
    B, R, _ = densities.shape
    ends = torch.full((B, 2), float('nan'), device=dev)
    mask = torch.rand(B, device=dev, generator=generator) < frac
    if not bool(mask.any()):
        return densities, mask, ends
    idx = mask.nonzero(as_tuple=True)[0]
    paths = random_partial_paths(len(idx), device=dev, generator=generator)
    cov = coverage_map(paths, R).to(densities.dtype)
    d = densities[idx]
    res = d * (1.0 - strength * cov)
    keep = res.sum((1, 2)) >= min_mass * d.sum((1, 2)).clamp(min=1e-12)
    res = res / res.amax(dim=(1, 2), keepdim=True).clamp(min=1e-12)
    out = densities.clone()
    out[idx[keep]] = res[keep]
    mask = mask.clone()
    mask[idx[~keep]] = False
    ends[idx[keep]] = paths[keep, -1]
    return out, mask, ends
