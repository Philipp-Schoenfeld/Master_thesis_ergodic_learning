r"""
mission_baselines.py
=====================
Model-free path sources for the exploration comparison (`run_exploration_comparison.py`), in
the `path_fn(r, start, phi) -> (T, 2)` contract of `sample_annealed_mission.run_mission`
(random walk and lawnmower live in `init_baselines.py` / `sample_annealed_mission_overview.py`):

  gp_goal_path_fn   "straight line to a point sampled from the current GP estimate". Every round
                    draws a goal from the belief (probability proportional to the clipped
                    posterior mean, or to the round's target density with ``source='phi'``) and
                    drives a straight line to it. If the goal is reached before the round's path
                    budget is used up, the next goal is drawn from the same (not yet updated)
                    belief and the walk continues, so every round has the same budget as the other
                    methods. No network, no SVGD, the planner ignores the ergodic metric.
  best_ray_path_fn  "straight line initialisation": the `n_init` straight rays (billiard
                    reflection at the workspace walls) the ergodic searches start from, but
                    WITHOUT any search -- the ray with the lowest ergodic error against the
                    round's target density is driven as it is. Isolates what the SVGD refinement
                    adds on top of its own initialisation.

Both are budget matched: `walk_len` path length per round (default 6.1 requested = the networks'
mean path length per round in the exploration comparison).

Added 2026-11-30 / 2026-12-01: `tsp_path_fn` (2D port of the 3D TSP baselines) and the myopic
(greedy) baselines `greedy_gain_path_fn` ('cgreedy' on the round's target density, 'igreedy' on the
GP posterior variance) and `greedy_ergodic_path_fn` ('smc', step-wise ergodic control), all budget
matched in the same way.
"""
import numpy as np
import torch

from ergodic_energy_torch import coeffs_from_points
from exploration_optimierung.mission import resample_arclength
from init_baselines import linear_ray_path


def sample_goal(density, generator, floor=1e-3):
    """Draw one point (x, y) in [0, 1]^2 from a (R, R) density grid, indexed [y, x]. A density
    that is (almost) zero everywhere -- e.g. the zero-mean GP before the first measurement --
    falls back to the uniform distribution."""
    d = density.detach().float().cpu().clamp(min=0.0)
    res = d.shape[-1]
    flat = d.reshape(-1)
    if float(flat.max()) < floor:
        flat = torch.ones_like(flat)
    idx = int(torch.multinomial(flat / flat.sum(), 1, generator=generator))
    row, col = divmod(idx, res)
    return np.array([col / (res - 1), row / (res - 1)], dtype=np.float64)


def gp_goal_polyline(start, density, walk_len, generator, min_goal_dist=0.02, max_goals=500):
    """Vertices of the polyline start -> goal_1 -> goal_2 -> ... cut to `walk_len` in total length."""
    cur = np.asarray(start, dtype=np.float64).reshape(2)
    pts, remaining = [cur.copy()], float(walk_len)
    for _ in range(max_goals):
        if remaining <= 1e-9:
            break
        goal = sample_goal(density, generator)
        vec = goal - cur
        dist = float(np.linalg.norm(vec))
        if dist < min_goal_dist:                      # goal on top of the agent: draw again
            continue
        take = min(dist, remaining)
        cur = cur + vec / dist * take
        pts.append(cur.copy())
        remaining -= take
    if len(pts) < 2:
        pts.append(pts[0] + 1e-6)
    return np.stack(pts)


def gp_goal_path_fn(walk_len, seed, source='mean', n_points=512):
    """path_fn of the 'line to a GP-sampled point' baseline; `source` 'mean' = the GP posterior
    mean (the current GP estimate, default), 'phi' = the round's target density (UCB mixture of
    mean and uncertainty). It asks `run_mission` for the belief fields (`wants_belief`)."""
    if source not in ('mean', 'phi'):
        raise ValueError(f"source must be 'mean' or 'phi', got {source!r}")

    def fn(r, start, phi, mu=None, sd=None):
        gen = torch.Generator().manual_seed(int(seed) * 1000 + int(r))
        density = mu if (source == 'mean' and mu is not None) else phi
        poly = gp_goal_polyline(start.detach().cpu().numpy(), density, walk_len, gen)
        return resample_arclength(torch.as_tensor(poly, dtype=torch.float32), n_points)

    fn.wants_belief = True
    return fn


#: most belief maxima `tsp_fill` may use per round (as in the 3D pipeline)
TSP_FILL_MAX = 200


def top_points_2d(field, n, min_dist, seed, min_rel=0.05):
    """The `n` highest cells of a (R, R) field (indexed [y, x] on [0, 1]^2) with non-maximum
    suppression (a disc of radius `min_dist` around every pick is excluded). A flat field (round
    0 of a mission without prior knowledge: zero-mean GP) gets a seeded random tie-break, i.e. a
    random spread of points. Otherwise only cells above `min_rel` * max count as maxima (2D
    addition: with a known target the field is exactly 0 off the shape, and a budget-filled tour
    would otherwise be padded with 'maxima' in empty space). -> (m, 2) float64, m <= n."""
    f = field.detach().double().cpu().clone()
    res = f.shape[-1]
    f = f.reshape(-1)
    if float(f.max() - f.min()) < 1e-3:
        f = f + 1e-6 * torch.rand(f.shape, generator=torch.Generator().manual_seed(int(seed)),
                                  dtype=f.dtype)
    else:
        f[f < min_rel * float(f.max())] = -float('inf')
    g = torch.linspace(0.0, 1.0, res, dtype=torch.float64)
    yy, xx = torch.meshgrid(g, g, indexing='ij')
    xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    picks = []
    for _ in range(n):
        i = int(torch.argmax(f))
        if not torch.isfinite(f[i]):
            break
        picks.append(xy[i])
        f[((xy - xy[i]) ** 2).sum(-1) < min_dist ** 2] = -float('inf')
    return torch.stack(picks).numpy()


def tsp_path_fn(walk_len, seed, n_points_tsp=12, min_dist=0.10, source='mean', n_points=512,
                fill=False):
    """2D port of the 3D baselines 'tsp' / 'tsp_fill' (`mission_plane3d.tsp_fn`): the
    `n_points_tsp` highest points of the current GP belief (posterior mean; `source='phi'`: the
    round's target density, i.e. with the coverage debt of the visited area) with non-maximum
    suppression, connected by the shortest open travelling-salesman path from the agent (exact for
    <= 12 points), straight segments, cut to the round's budget `walk_len`. `fill=True` adds the
    next-highest maxima until the tour reaches the budget (see `tsp_tour.fill_tour`). No network,
    no SVGD."""
    from common.metrics import trim_to_length
    from tsp_tour import fill_tour, tsp_open_path
    if source not in ('mean', 'phi'):
        raise ValueError(f"source must be 'mean' or 'phi', got {source!r}")

    def fn(r, start, phi, mu=None, sd=None):
        field = mu if (source == 'mean' and mu is not None) else phi
        s = start.detach().cpu().double().numpy().reshape(2)
        if fill:
            cand = top_points_2d(field, TSP_FILL_MAX, min_dist, seed * 1000 + r)
            pts, order = fill_tour(s, cand, walk_len, n_points_tsp)
        else:
            pts = top_points_2d(field, n_points_tsp, min_dist, seed * 1000 + r)
            order = tsp_open_path(s, pts)
        poly = torch.as_tensor(np.concatenate([s[None], pts[order]]), dtype=torch.float32)
        return resample_arclength(trim_to_length(poly, walk_len), n_points)

    fn.wants_belief = True
    return fn


#: step length / number of headings of the myopic (greedy) baselines (2026-12-01)
GREEDY_STEP = 0.025
GREEDY_HEADINGS = 32


def _headings(n, step):
    ang = torch.arange(n, dtype=torch.float64) * (2.0 * np.pi / n)
    return torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1) * step


def _grid_cells(res):
    g = torch.linspace(0.0, 1.0, res, dtype=torch.float64)
    yy, xx = torch.meshgrid(g, g, indexing='ij')
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)


def greedy_gain_path_fn(walk_len, seed, source='phi', sensor_radius=0.06, step=GREEDY_STEP,
                        n_headings=GREEDY_HEADINGS, n_points=512, min_rel=1e-3):
    """Myopic gain-greedy path (no lookahead, no network, no SVGD): every step of length `step`
    goes in the one of `n_headings` directions whose sensor disc (`sensor_radius`, the measurement
    model's radius) around the next point collects the most not-yet-sensed mass of a field; mass
    inside the disc counts as sensed afterwards (within this round). Repeated until the round's
    budget `walk_len` is used up.

      source='phi'  'cgreedy': the round's target density, i.e. the UCB of the belief with the
                    coverage debt of the earlier rounds (for a known target: the not yet covered
                    target mass, the detection probability of search theory)
      source='var'  'igreedy': the GP posterior variance sd^2 (myopic uncertainty reduction; a
                    measurement is assumed to remove the variance inside the sensor disc). Without
                    uncertainty (known target) it has nothing to gain -- not meaningful there.

    If no direction gains anything (the neighbourhood is exhausted), the agent heads straight for
    the nearest cell that still holds mass (>= `min_rel` * initial max); if none is left, the path
    ends early. Ties are broken by a seeded jitter, so variants differ. Steps leaving [0, 1]^2 are
    excluded."""
    if source not in ('phi', 'var'):
        raise ValueError(f"source must be 'phi' or 'var', got {source!r}")
    rad2 = sensor_radius ** 2

    def fn(r, start, phi, mu=None, sd=None):
        field = phi if source == 'phi' else sd.double() ** 2
        rem = field.detach().double().cpu().reshape(-1).clamp(min=0.0).clone()
        cells = _grid_cells(field.shape[-1])
        floor = min_rel * float(rem.max()) if float(rem.max()) > 0 else 1.0
        rem[rem < floor] = 0.0
        gen = torch.Generator().manual_seed(int(seed) * 1000 + int(r))
        dirs = _headings(n_headings, step)
        cur = start.detach().cpu().double().reshape(2)
        rem[((cells - cur) ** 2).sum(-1) <= rad2] = 0.0
        pts, travelled = [cur], 0.0
        while travelled < walk_len - 1e-9:
            cand = cur[None] + dirs
            ok = ((cand >= 0.0) & (cand <= 1.0)).all(-1)
            inside = torch.cdist(cand, cells) ** 2 <= rad2                  # (H, R*R)
            gain = (inside.double() * rem[None]).sum(-1)
            gain = gain * (1.0 + 1e-6 * torch.rand(gain.shape, generator=gen, dtype=gain.dtype))
            gain[~ok] = -1.0
            if float(gain.max()) > 0.0:
                cur = cand[int(torch.argmax(gain))]
            else:
                left = torch.nonzero(rem > 0.0).reshape(-1)
                if left.numel() == 0:
                    break
                d = ((cells[left] - cur) ** 2).sum(-1)
                goal = cells[left[int(torch.argmin(d))]]
                vec = goal - cur
                cur = cur + vec / vec.norm().clamp(min=1e-12) * min(step, float(vec.norm()))
            rem[((cells - cur) ** 2).sum(-1) <= rad2] = 0.0
            travelled += float((cur - pts[-1]).norm())
            pts.append(cur)
        if len(pts) < 2:
            pts.append(pts[0] + 1e-6)
        poly = torch.stack(pts).float()
        return resample_arclength(poly, n_points)

    fn.wants_belief = True
    return fn


def greedy_ergodic_path_fn(ee, walk_len, step=GREEDY_STEP, n_headings=GREEDY_HEADINGS, n_points=512):
    """'smc': myopic ergodic control -- every step of length `step` goes in the one of `n_headings`
    directions that minimises the ergodic error (K=10, the solvers' weighting) of the segment
    driven so far plus the new point against the round's target density. This is the discrete
    counterpart of the spectral-multiscale-coverage feedback law (Mathew & Mezic 2011): the
    planners' own objective, optimised one step at a time without any lookahead. No network, no
    SVGD. Steps leaving [0, 1]^2 are excluded."""
    from ergodic_energy_torch import fourier_basis
    k_idx = ee.k_idx.detach().cpu().double()
    wl = (ee.w * 0.5 * ee.Lambda).detach().cpu().double()

    def fn(r, start, phi):
        phi_k = ee.target_coeffs(phi).detach().cpu().double()
        dirs = _headings(n_headings, step)
        cur = start.detach().cpu().double().reshape(2)
        S = fourier_basis(cur[None], k_idx)[0]          # sum of the basis over the points so far
        n, pts = 1, [cur]
        for _ in range(int(np.ceil(walk_len / step - 1e-9))):
            cand = cur[None] + dirs
            ok = ((cand >= 0.0) & (cand <= 1.0)).all(-1)
            F = fourier_basis(cand, k_idx)                                # (H, M)
            E = (wl * ((S[None] + F) / (n + 1) - phi_k[None]) ** 2).sum(-1)
            E[~ok] = float('inf')
            j = int(torch.argmin(E))
            cur, S, n = cand[j], S + F[j], n + 1
            pts.append(cur)
        from common.metrics import trim_to_length
        poly = trim_to_length(torch.stack(pts).float(), walk_len)
        return resample_arclength(poly, n_points)
    return fn


def best_ray_path_fn(ee, n_init, walk_len, n_points):
    """path_fn of the 'straight line initialisation' baseline (no refinement, see module doc)."""
    def fn(r, start, phi):
        s = start.detach().cpu().numpy()
        rays = torch.stack([linear_ray_path(s, 360.0 * i / n_init, walk_len, n_points)
                            for i in range(n_init)]).to(ee.device).float()
        phi_k = ee.target_coeffs(phi.to(ee.device))
        c = coeffs_from_points(rays, ee.k_idx)
        E = (ee.w * 0.5 * ee.Lambda * (c - phi_k.unsqueeze(0)) ** 2).sum(-1)
        return rays[int(torch.argmin(E))].cpu()
    return fn
