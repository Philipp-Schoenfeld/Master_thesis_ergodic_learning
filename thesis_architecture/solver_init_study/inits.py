r"""
inits.py -- initial trajectories of the solver initialisation study
=====================================================================
Every initialisation is a curve that starts at the problem's start point x0 (the start is part of
the problem, not of the initialisation). Construction, identical for all inits:

    polyline (shape-specific)  ->  prepend x0  ->  arclength-resample (constant speed)
    ->  least-squares B-spline projection (NXI = 25, degree 5, CP 0 = x0 pinned)
    ->  per-seed jitter on CPs 1..24 (deterministic shapes only)  ->  clip  ->  render T = 128

so every solver receives exactly the same rendered curve (B-spline solvers its control points,
the Sun solvers the rendered curve, which they PID-track into a control sequence).

Catalogue (`INITS`), grouped as in the analysis:
  literature  line_sun     x0 -> 1 - x0 through the centre: Sun et al.'s tutorial (initial velocity
                           towards the centre, zero control) traces exactly this line
              line_li      x0 -> the two mutually furthest high-density points: Li et al. (TSVEC)
                           "straight line connecting the furthest two colored point clouds"
  generic     circle       circle of radius 0.3 around the centre (lead-in from x0)
              spiral       Archimedean spiral, centre -> r = 0.4 in 3 turns (lead-in to the centre)
              lawnmower    4-lane boustrophedon over [0.1, 0.9]^2 (lead-in to the nearest corner)
              random_smooth  24 i.i.d. uniform control points (seeded)
              random_walk  reflected Brownian path from x0 (seeded), smoothed by the projection
  informed    tsp          target-aware, but NOT learned: up to 12 density peaks (non-maximum
                           suppression, radius 0.1) joined by a nearest-neighbour + 2-opt tour
                           from x0 -- the best an engineer can do without a learned prior
  extreme     point        all control points at x0 (+ jitter): a collapsed, stationary curve
              corner       one small loop (r = 0.06) around x0
              far_line     straight line of length 0.8 from x0 in the heading that collects the
                           LEAST target mass (billiard-reflected): adversarial
"""
import zlib

import numpy as np

from .common import DEGREE, N_POINTS, NXI, arclength_resample, project_bspline, render

INITS = ('line_sun', 'line_li', 'circle', 'spiral', 'lawnmower', 'random_smooth', 'random_walk',
         'tsp', 'point', 'corner', 'far_line')
GROUPS = {'line_sun': 'literature', 'line_li': 'literature', 'circle': 'generic', 'spiral': 'generic',
          'lawnmower': 'generic', 'random_smooth': 'generic', 'random_walk': 'generic',
          'tsp': 'informed', 'point': 'extreme', 'corner': 'extreme', 'far_line': 'extreme',
          'near_line': 'W2', 'warm': 'W4'}
RANDOM_INITS = ('random_smooth', 'random_walk')
JITTER = 0.02          # per-seed std of the control-point jitter of the deterministic shapes
CLIP = (0.03, 0.97)


# ---------------------------------------------------------------------------------------------
# shape polylines
# ---------------------------------------------------------------------------------------------

def _billiard(start, heading, length, lo=0.05, hi=0.95, n=200):
    p = np.clip(np.asarray(start, dtype=np.float64), lo, hi)
    d = np.array([np.cos(heading), np.sin(heading)])
    pts, step = [p.copy()], length / n
    for _ in range(n):
        q = p + step * d
        for i in range(2):
            if q[i] < lo or q[i] > hi:
                d[i] = -d[i]
                q[i] = 2 * lo - q[i] if q[i] < lo else 2 * hi - q[i]
        p = q
        pts.append(p.copy())
    return np.asarray(pts)


def _density_at(density, pts):
    R = density.shape[0]
    idx = np.clip(np.rint(np.asarray(pts) * (R - 1)).astype(int), 0, R - 1)
    return density[idx[:, 1], idx[:, 0]]


def peak_points(density, n_max=12, min_dist=0.1, min_rel=0.05):
    """Greedy non-maximum suppression on the density grid -> (m, 2) points (x, y)."""
    R = density.shape[0]
    xs = np.linspace(0.0, 1.0, R)
    gx, gy = np.meshgrid(xs, xs)
    d = density.copy().astype(np.float64)
    out = []
    for _ in range(n_max):
        j = int(np.argmax(d))
        if d.flat[j] < min_rel * density.max():
            break
        p = np.array([gx.flat[j], gy.flat[j]])
        out.append(p)
        d[(gx - p[0]) ** 2 + (gy - p[1]) ** 2 < min_dist ** 2] = -np.inf
    return np.asarray(out)


def tsp_open_tour(start, pts):
    """Open tour start -> all pts: nearest neighbour, then 2-opt (first point fixed)."""
    nodes = np.vstack([start[None], pts])
    n = len(nodes)
    order, left = [0], set(range(1, n))
    while left:
        cur = nodes[order[-1]]
        j = min(left, key=lambda k: np.linalg.norm(nodes[k] - cur))
        order.append(j)
        left.remove(j)
    D = np.linalg.norm(nodes[:, None] - nodes[None], axis=-1)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                a, b = order[i - 1], order[i]
                c = order[k]
                e = order[k + 1] if k + 1 < n else None
                old = D[a, b] + (D[c, e] if e is not None else 0.0)
                new = D[a, c] + (D[b, e] if e is not None else 0.0)
                if new < old - 1e-12:
                    order[i:k + 1] = order[i:k + 1][::-1]
                    improved = True
    return nodes[order]


def furthest_pair(density, rel=0.5, n_sub=600, seed=0):
    R = density.shape[0]
    xs = np.linspace(0.0, 1.0, R)
    gx, gy = np.meshgrid(xs, xs)
    m = density >= rel * density.max()
    pts = np.stack([gx[m], gy[m]], 1)
    if len(pts) > n_sub:
        pts = pts[np.random.default_rng(seed).choice(len(pts), n_sub, replace=False)]
    D = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    i, j = np.unravel_index(int(np.argmax(D)), D.shape)
    return pts[i], pts[j]


def shape_polyline(name, density, x0, rng):
    x0 = np.asarray(x0, dtype=np.float64)
    if name == 'line_sun':
        return np.stack([x0, 1.0 - x0])
    if name == 'line_li':
        a, b = furthest_pair(density)
        if np.linalg.norm(b - x0) < np.linalg.norm(a - x0):
            a, b = b, a
        return np.stack([x0, a, b])
    if name == 'near_line':                    # W2: through the two near modes at x = 0.2
        return np.stack([x0, (0.2, 0.9)])
    if name == 'circle':
        th0 = np.arctan2(x0[1] - 0.5, x0[0] - 0.5)
        th = th0 + np.linspace(0, 2 * np.pi, 200)
        ring = 0.5 + 0.3 * np.stack([np.cos(th), np.sin(th)], 1)
        return np.vstack([x0[None], ring])
    if name == 'spiral':
        th = np.linspace(0, 3 * 2 * np.pi, 400)
        r = 0.4 * th / th[-1]
        sp = 0.5 + np.stack([r * np.cos(th), r * np.sin(th)], 1)
        return np.vstack([x0[None], sp])
    if name == 'lawnmower':
        ys = np.linspace(0.1, 0.9, 4)
        pts = []
        for i, y in enumerate(ys):
            xs = (0.1, 0.9) if i % 2 == 0 else (0.9, 0.1)
            pts += [(xs[0], y), (xs[1], y)]
        pts = np.asarray(pts)
        corners = [pts, pts[::-1], pts * [-1, 1] + [1, 0], (pts * [-1, 1] + [1, 0])[::-1]]
        best = min(corners, key=lambda p: np.linalg.norm(p[0] - x0))
        return np.vstack([x0[None], best])
    if name == 'random_walk':
        p, pts = x0.copy(), [x0.copy()]
        for _ in range(400):
            p = p + 0.03 * rng.standard_normal(2)
            p = np.where(p < 0.05, 0.1 - p, p)
            p = np.where(p > 0.95, 1.9 - p, p)
            pts.append(p.copy())
        return np.asarray(pts)
    if name == 'tsp':
        pk = peak_points(density)
        return tsp_open_tour(x0, pk) if len(pk) else np.stack([x0, 1.0 - x0])
    if name == 'point':
        return np.stack([x0, x0])
    if name == 'corner':
        c = np.clip(x0, 0.08, 0.92)
        th0 = np.arctan2(x0[1] - c[1], x0[0] - c[0]) if np.linalg.norm(x0 - c) > 1e-9 else 0.0
        th = th0 + np.linspace(0, 2 * np.pi, 100)
        loop = c + 0.06 * np.stack([np.cos(th), np.sin(th)], 1)
        return np.vstack([x0[None], loop])
    if name == 'far_line':
        best, best_m = None, np.inf
        for h in np.linspace(0, 2 * np.pi, 32, endpoint=False):
            line = _billiard(x0, h, 0.8)
            m = _density_at(density, line).mean()
            if m < best_m:
                best, best_m = line, m
        return np.vstack([x0[None], best])
    raise ValueError(f'unknown init {name!r}')


# ---------------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------------

def make_init(name, target, seed, jitter=JITTER, n_points=N_POINTS):
    """-> (curve (n_points, 2), control points (NXI, 2)), both float64; curve[0] == x0."""
    x0 = np.asarray(target.x0, dtype=np.float64)
    rng = np.random.default_rng(10_000 * (zlib.crc32(name.encode()) % 997) + int(seed))   # stable across runs
    if name == 'random_smooth':
        P = rng.uniform(0.08, 0.92, size=(NXI, 2))
        P[0] = x0
    else:
        poly = shape_polyline(name, target.density, x0, rng)
        dense = arclength_resample(poly, 400)
        dense[0] = x0
        P = project_bspline(dense[None], NXI, DEGREE, x0=x0)[0]
        if name not in RANDOM_INITS and jitter > 0:
            P[1:] += jitter * rng.standard_normal((NXI - 1, 2))
    P = np.clip(P, *CLIP)
    P[0] = x0
    X = render(P[None], n_points)[0]
    X[0] = x0
    return X, P


def particle_jitter(P, n_particles, seed, sigma=0.01):
    """Swarm of `n_particles` copies of control points P (NXI, 2) with white noise on CPs 1..
    (Li et al. add white noise to every via point so that no two SVGD particles coincide)."""
    rng = np.random.default_rng(777 + int(seed))
    Ps = np.repeat(np.asarray(P)[None], n_particles, axis=0)
    Ps[:, 1:] += sigma * rng.standard_normal((n_particles, Ps.shape[1] - 1, 2))
    Ps = np.clip(Ps, *CLIP)
    Ps[:, 0] = P[0]
    return Ps
