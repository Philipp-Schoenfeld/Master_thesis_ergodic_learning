r"""
tsp_tour.py
===========
Dimension-free travelling-salesman helpers for the 'tsp' / 'tsp_fill' baselines: the shortest
OPEN path from a fixed start through a set of points (any order). Pure numpy, no project
imports, so the 2D (`mission_baselines.py`) and the 3D pipeline can share it without the
`common.*` name collision between the two code bases.

Same algorithm as `mission_plane3d.tsp_open_path` (which keeps its own copy, unchanged): exact
Held-Karp dynamic programme up to `exact_max` points, beyond that nearest neighbour + 2-opt
with the start held at position 0.
"""
import numpy as np


def tsp_open_path(start, pts, exact_max=12):
    """Order of `pts` (m, d) for the shortest open path start -> all points, Euclidean."""
    m = len(pts)
    if m <= 1:
        return list(range(m))
    D = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    d0 = np.linalg.norm(pts - start[None], axis=-1)
    if m <= exact_max:
        full = 1 << m
        dp = np.full((full, m), np.inf)
        parent = np.full((full, m), -1, dtype=np.int64)
        for j in range(m):
            dp[1 << j, j] = d0[j]
        for mask in range(1, full):
            row = dp[mask]
            if not np.isfinite(row).any():
                continue
            ends = [j for j in range(m) if mask >> j & 1 and np.isfinite(row[j])]
            for k in range(m):
                if mask >> k & 1:
                    continue
                cand = row[ends] + D[ends, k]
                b = int(np.argmin(cand))
                nm = mask | (1 << k)
                if cand[b] < dp[nm, k]:
                    dp[nm, k], parent[nm, k] = cand[b], ends[b]
        j, mask = int(np.argmin(dp[full - 1])), full - 1
        order = []
        while j >= 0:
            order.append(j)
            pj = parent[mask, j]
            mask ^= 1 << j
            j = int(pj)
        return order[::-1]
    order, left = [], set(range(m))
    cur = None
    while left:
        cur = min(left, key=lambda k: d0[k] if cur is None else D[cur, k])
        order.append(cur)
        left.discard(cur)
    Df = np.zeros((m + 1, m + 1))
    Df[:m, :m], Df[m, :m], Df[:m, m] = D, d0, d0
    seq = [m] + order
    improved = True
    while improved:
        improved = False
        for i in range(1, m):                    # reverse seq[i..k]; seq[0] = start stays
            a = seq[i - 1]
            for k in range(i + 1, m + 1):
                b, c = seq[i], seq[k]
                nxt = seq[k + 1] if k + 1 <= m else None
                delta = Df[a, c] - Df[a, b] + ((Df[b, nxt] - Df[c, nxt]) if nxt is not None else 0.0)
                if delta < -1e-12:
                    seq[i:k + 1] = seq[i:k + 1][::-1]
                    improved = True
                    a = seq[i - 1]
    return seq[1:]


def tour_length(start, pts, order):
    p = np.concatenate([start[None], pts[order]])
    return float(np.linalg.norm(p[1:] - p[:-1], axis=-1).sum())


def fill_tour(start, cand, budget, n_min=12):
    """`tsp_fill` rule: the first `n_min` candidates (sorted by height); if their shortest tour is
    shorter than `budget`, the smallest prefix of `cand` whose tour reaches the budget (bisection;
    all candidates if even they stay below). -> (points, order)."""
    lo = min(n_min, len(cand))
    pts = cand[:lo]
    order = tsp_open_path(start, pts)
    if tour_length(start, pts, order) >= budget or len(cand) <= lo:
        return pts, order
    hi = len(cand)
    o_hi = tsp_open_path(start, cand)
    if tour_length(start, cand, o_hi) < budget:
        return cand, o_hi
    best = (cand, o_hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        o = tsp_open_path(start, cand[:mid])
        if tour_length(start, cand[:mid], o) >= budget:
            hi, best = mid, (cand[:mid], o)
        else:
            lo = mid
    return best
