r"""
plane_obstacles.py
==================
Obstacles on the planar patch of the 3D exploration comparison
(`run_exploration_comparison_3d.py --obstacles dice6`): the 3D counterpart of
`workspace_obstacles.py` with the same layout, radius, margin and avoidance strategy per method.

Geometry. An obstacle is a SPHERE in the unit cube whose centre lies in the plane; its cut with the
plane is a circle, so on the patch the layout is exactly the 2D 'dice6' one (six circles of radius
0.08 + 0.01 clearance in plane units, centres at the chart coordinates (u, v) of the 2D layout).
Everything that is purely planar (detours around circles, billiard rays, free-space masks, the
clearance step, collision statistics) is done in the patch chart (u, v), where lengths are in plane
units (world / scale) like everywhere else in the 3D comparison; the network guidance and the SVGD
hinge term use the 3D spheres / the same circles. A path that lies on the plane has the same
distance to a sphere centre as to the circle centre, so collision checks in the chart and in 3D
world coordinates agree (`check_obstacle_runs_3d.py` re-checks in world coordinates).

This module imports nothing from the 2D or 3D project (the module names collide, see
`mission_plane3d.py`): the dense B-spline basis it needs is passed in by the caller.
"""
import math

import numpy as np
import torch

DICE6_CENTERS = ((0.27, 0.2), (0.27, 0.5), (0.27, 0.8), (0.73, 0.2), (0.73, 0.5), (0.73, 0.8))
DEFAULT_RADIUS = 0.08
DEFAULT_MARGIN = 0.01
LAYOUTS = {'dice6': DICE6_CENTERS}
#: arcs are laid this far outside the inflated radius, so rounding never puts a point inside
ARC_EPS = 1e-3
#: spacing of the points on a detour arc
ARC_STEP = 0.005
#: points of the dense rendering used for the clearance check and for driving the winner
DENSE_PTS = 4096
#: weight of the points inside an obstacle in the least-squares step of `clear_obstacles`
WEIGHT_INSIDE = 50.0


class Circles:
    """Equal circles in the patch chart (plane units): centres (M, 2), physical `radius`, clearance
    `margin` (planners keep out of `radius + margin`, violations are measured against `radius`)."""

    def __init__(self, centers, radius=DEFAULT_RADIUS, margin=DEFAULT_MARGIN):
        self.centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
        self.radius, self.margin = float(radius), float(margin)

    @property
    def r_eff(self):
        return self.radius + self.margin

    def __len__(self):
        return len(self.centers)

    def mask(self, u, v, inflated=False):
        """True where the chart points (u, v) (any shape, numpy) lie inside an obstacle."""
        r = self.r_eff if inflated else self.radius
        out = np.zeros(np.shape(u), dtype=bool)
        for c in self.centers:
            out |= (u - c[0]) ** 2 + (v - c[1]) ** 2 <= r * r
        return out

    def draw(self, ax, zorder=2.5):
        """Grey disc + dotted clearance margin in the chart (project style)."""
        from matplotlib.patches import Circle
        for c in self.centers:
            ax.add_patch(Circle(c, self.radius, fc='#9E9E9E', ec='#616161', lw=1.0, alpha=0.85, zorder=zorder))
            ax.add_patch(Circle(c, self.r_eff, fc='none', ec='#616161', lw=0.8, ls=':', zorder=zorder))


def make_obstacles(layout='dice6', radius=DEFAULT_RADIUS, margin=DEFAULT_MARGIN):
    if layout in (None, '', 'none'):
        return None
    if layout not in LAYOUTS:
        raise ValueError(f'unknown obstacle layout {layout!r}; known: {sorted(LAYOUTS)}')
    return Circles(LAYOUTS[layout], radius, margin)


def tag(layout, radius):
    """Name suffix of the output folder / DB, e.g. 'obstacles_dice6_r0.08'."""
    return f'obstacles_{layout}_r{radius:g}'


# ===========================================================================
# Free-space masks and violation statistics (chart)
# ===========================================================================

def free_mask(obst, res, inflated=True):
    """(res, res) bool tensor indexed [y, x] on linspace(0, 1, res) (the density-grid convention):
    True where the cell centre lies outside every obstacle."""
    ys, xs = torch.meshgrid(torch.linspace(0, 1, res), torch.linspace(0, 1, res), indexing='ij')
    return torch.as_tensor(~obst.mask(xs.numpy(), ys.numpy(), inflated=inflated))


def mask_density(density, obst, inflated=True):
    """Density grid with the obstacle cells set to 0 (same dtype / device)."""
    m = free_mask(obst, density.shape[-1], inflated=inflated).to(density.device)
    return density * m.to(density.dtype)


def penetration(pts, obst, inflated=False):
    """(n, 2) chart points -> (n,) depth inside the deepest obstacle (0 outside)."""
    p = pts.detach().cpu().double().numpy() if torch.is_tensor(pts) else np.asarray(pts, np.float64)
    d = np.linalg.norm(p[:, None, :] - obst.centers[None], axis=-1)
    return np.clip((obst.r_eff if inflated else obst.radius) - d, 0.0, None).max(axis=1)


def densify(p, step):
    """Polyline (n, 2) with extra points so no segment is longer than `step`."""
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        k = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + np.linspace(0.0, 1.0, k + 1)[1:, None] * (b - a))
    return np.concatenate(out, axis=0)


def path_stats(pts, obst):
    """Violation statistics of a driven chart path against the PHYSICAL obstacles: deepest
    penetration, share of the points inside, share of the path LENGTH inside (dense check)."""
    p = pts.detach().cpu().double().numpy() if torch.is_tensor(pts) else np.asarray(pts, np.float64)
    if len(p) < 2:
        pen = penetration(p, obst)
        return dict(pen_max=float(pen.max()), in_frac=float((pen > 0).mean()), len_in_frac=0.0)
    dense = densify(p, 0.002)
    pen = penetration(dense, obst)
    seg = np.linalg.norm(np.diff(dense, axis=0), axis=-1)
    inside = (pen[1:] > 0) | (pen[:-1] > 0)
    return dict(pen_max=float(pen.max()), in_frac=float((penetration(p, obst) > 0).mean()),
                len_in_frac=float(seg[inside].sum() / max(seg.sum(), 1e-12)))


def segment_hits_any(a, b, c, r):
    """True if the closed segment a-b comes closer than r to any centre in c (M, 2)."""
    ab = b - a
    L2 = float(ab @ ab)
    t = np.zeros(len(c)) if L2 < 1e-18 else np.clip((c - a) @ ab / L2, 0.0, 1.0)
    d = a[None] + t[:, None] * ab[None] - c
    return bool(((d * d).sum(-1) < r * r).any())


def push_out(p, obst):
    """Point (2,) radially out of any inflated obstacle it lies in (onto radius + ARC_EPS)."""
    p = np.asarray(p, dtype=np.float64).copy()
    for cm in obst.centers:
        d = p - cm
        n = float(np.linalg.norm(d))
        if n < obst.r_eff:
            d = d / n if n > 1e-12 else np.array([1.0, 0.0])
            p = cm + (obst.r_eff + ARC_EPS) * d
    return p


# ===========================================================================
# Detours: straight segments around the obstacles along the circle
# ===========================================================================

def _arc(c, r, a, b, side_hint):
    """Points on the circle (c, r) from a to b along the shorter arc (a tie: the `side_hint` side)."""
    th0 = math.atan2(a[1] - c[1], a[0] - c[0])
    th1 = math.atan2(b[1] - c[1], b[0] - c[0])
    ccw = (th1 - th0) % (2 * math.pi)
    cw = ccw - 2 * math.pi
    if abs(abs(ccw) - abs(cw)) < 1e-9:
        sweep = ccw if side_hint >= 0 else cw
    else:
        sweep = ccw if abs(ccw) < abs(cw) else cw
    n = max(2, int(math.ceil(abs(sweep) * r / ARC_STEP)) + 1)
    th = th0 + np.linspace(0.0, sweep, n)
    return np.stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th)], axis=-1)


def detour_segment(a, b, obst):
    """Straight segment a -> b as a polyline (k, 2) going around every inflated obstacle it
    crosses, along the circle. Endpoints inside an obstacle are pushed out first."""
    a, b = push_out(a, obst), push_out(b, obst)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-12:
        return np.stack([a, b])
    u = d / L
    hits = []
    for cm in obst.centers:
        R = obst.r_eff + ARC_EPS
        f = a - cm
        bq = float(f @ u)
        disc = bq * bq - (float(f @ f) - R * R)
        if disc <= 0.0:
            continue
        s = math.sqrt(disc)
        t0, t1 = -bq - s, -bq + s
        if t1 <= 0.0 or t0 >= L:
            continue
        hits.append((max(t0, 0.0), min(t1, L), cm, R))
    if not hits:
        return np.stack([a, b])
    hits.sort(key=lambda h: h[0])
    pts = [a]
    for t0, t1, cm, R in hits:
        pts.extend(_arc(cm, R, a + t0 * u, a + t1 * u, 1.0))
    pts.append(b)
    return np.asarray(pts)


def detour_polyline(vertices, obst):
    """Polyline (n, 2) -> polyline with every segment routed around the obstacles."""
    v = np.asarray(vertices, dtype=np.float64)
    out = [detour_segment(v[0], v[1], obst)]
    for a, b in zip(v[1:-1], v[2:]):
        out.append(detour_segment(a, b, obst)[1:])
    return np.concatenate(out, axis=0)


def polyline_length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=-1).sum())


def truncate_polyline(p, max_len):
    """First `max_len` of path length of the polyline (n, 2), last point interpolated."""
    seg = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= max_len:
        return p
    k = int(np.searchsorted(cum, max_len))
    t = (max_len - cum[k - 1]) / max(seg[k - 1], 1e-12)
    return np.concatenate([p[:k], (p[k - 1] + t * (p[k] - p[k - 1]))[None]], axis=0)


# ===========================================================================
# Obstacle-aware path sources (chart polylines; the caller embeds them in the plane)
# ===========================================================================

def reflect_ray_uv(start, angle_deg, length, obst, margin=0.04):
    """Straight ray from `start` at `angle_deg`, reflected specularly at the walls of
    [margin, 1-margin]^2 AND at the inflated obstacle circles (billiard path), `length` long in
    total -> polyline (n, 2)."""
    lo, hi = margin, 1.0 - margin
    re = obst.r_eff
    start = np.asarray(start, dtype=np.float64).reshape(2)
    p = push_out(np.clip(start, lo, hi), obst)
    th = np.deg2rad(angle_deg)
    d = np.array([np.cos(th), np.sin(th)])
    pts = [start.copy()]
    if np.abs(p - start).max() > 1e-12:
        pts.append(p.copy())
    remaining = float(length)
    for _ in range(4000):
        if remaining <= 1e-9:
            break
        for k in range(2):
            if (p[k] <= lo + 1e-9 and d[k] < 0) or (p[k] >= hi - 1e-9 and d[k] > 0):
                d[k] = -d[k]
        t_wall = [np.inf, np.inf]
        for k in range(2):
            if d[k] > 1e-12:
                t_wall[k] = (hi - p[k]) / d[k]
            elif d[k] < -1e-12:
                t_wall[k] = (lo - p[k]) / d[k]
        t_obs, m_hit = np.inf, -1
        for m, cm in enumerate(obst.centers):
            f = p - cm
            if float(f @ d) >= 0.0:
                continue
            bq = float(f @ d)
            disc = bq * bq - (float(f @ f) - re * re)
            if disc <= 0.0:
                continue
            t0 = -bq - math.sqrt(disc)
            if 1e-10 < t0 < t_obs:
                t_obs, m_hit = t0, m
        t = min(t_wall[0], t_wall[1], t_obs, remaining)
        p = p + t * d
        pts.append(p.copy())
        remaining -= t
        if m_hit >= 0 and t_obs <= t + 1e-12:
            n = (p - obst.centers[m_hit]) / max(np.linalg.norm(p - obst.centers[m_hit]), 1e-12)
            d = d - 2.0 * float(d @ n) * n
            p = obst.centers[m_hit] + (re + 1e-9) * n
        else:
            for k in range(2):
                if t_wall[k] <= t + 1e-12:
                    d[k] = -d[k]
    pts = np.stack(pts)
    return pts if len(pts) > 1 else np.concatenate([pts, pts])


def random_walk_uv(obst, seed, r, start_uv, step_std=0.035, n_raw=2048, max_redraw=50):
    """Gaussian random walk reflected at the patch edges; a step whose segment would come within
    the inflated radius of an obstacle is redrawn (up to `max_redraw` times, then the walker stays
    put) -> polyline (n_raw + 1, 2). The caller resamples by arc length; the long chords that
    produces are then routed around the obstacles by `detour_polyline`."""
    g = torch.Generator(device='cpu').manual_seed(int(seed) * 1000 + int(r))
    pos = push_out(np.asarray(start_uv, dtype=np.float64).clip(0, 1), obst)
    pts = [pos.copy()]
    for _ in range(max(n_raw * 4, 512)):
        for _try in range(max_redraw):
            nxt = pos + (torch.randn(2, generator=g) * step_std).double().numpy()
            nxt = np.where(nxt < 0, -nxt, np.where(nxt > 1, 2 - nxt, nxt)).clip(0, 1)
            if not segment_hits_any(pos, nxt, obst.centers, obst.r_eff):
                break
        else:
            nxt = pos
        pts.append(nxt.copy())
        pos = nxt
    return np.stack(pts)


def sample_free_goal_uv(density, obst, generator, floor=1e-3, max_tries=100):
    """Goal (2,) in the chart drawn from the density restricted to the free space."""
    d = mask_density(density.detach().float().cpu().clamp(min=0.0), obst)
    res = d.shape[-1]
    flat = d.reshape(-1)
    if float(flat.max()) < floor:
        flat = torch.ones_like(flat)
    goal = None
    for _ in range(max_tries):
        row, col = divmod(int(torch.multinomial(flat / flat.sum(), 1, generator=generator)), res)
        goal = np.array([col / (res - 1), row / (res - 1)])
        if penetration(goal[None], obst, inflated=True)[0] <= 0.0:
            return goal
    return push_out(goal, obst)


# ===========================================================================
# Candidate selection and the final clearance step of the SVGD-refined methods
# ===========================================================================

def curve_violation(curves, obst):
    """(C, T, 2) chart curves -> (C,) deepest penetration into the INFLATED obstacles."""
    ct = torch.as_tensor(obst.centers, dtype=curves.dtype, device=curves.device)
    d = (curves.unsqueeze(2) - ct.view(1, 1, -1, 2)).norm(dim=-1)
    return torch.clamp(obst.r_eff - d, min=0.0).amax(dim=(1, 2))


def select_feasible(E, viol, tol=1e-4):
    """Index of the candidate with the lowest ergodic error among those with violation <= tol; if
    none is feasible, the least violating one."""
    ok = viol <= tol
    if bool(ok.any()):
        return int(torch.argmin(torch.where(ok, E, torch.full_like(E, float('inf')))))
    return int(torch.argmin(viol))


def _project_out_points(curve, obst, push=2e-3):
    """(C, T, 2) -> target points: points inside an inflated obstacle moved radially onto
    radius + `push`, all others unchanged."""
    tgt = curve.clone()
    for cm in obst.centers:
        ct = torch.as_tensor(cm, dtype=curve.dtype, device=curve.device)
        d = tgt - ct
        n = d.norm(dim=-1, keepdim=True)
        inside = (n < obst.r_eff).squeeze(-1)
        if bool(inside.any()):
            tgt = torch.where(inside.unsqueeze(-1), ct + (obst.r_eff + push) * d / n.clamp(min=1e-12), tgt)
    return tgt


def _sideways(curve, resid, scale=0.05):
    """Symmetry break for a curve through an obstacle centre: the radial target lies along the
    curve, so the displacement of the points inside gets a sideways (normal-to-curve) component."""
    t = torch.gradient(curve, dim=0)[0]
    t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    perp = torch.stack([-t[:, 1], t[:, 0]], dim=-1)
    inside = (resid.abs().sum(-1) > 0).to(curve.dtype).unsqueeze(-1)
    return resid + scale * perp * inside


def clear_obstacles(cps, obst, Bd, start=None, max_iters=100, tol=1e-4, damping=1e-4,
                    w_inside=WEIGHT_INSIDE, nudge_depth=0.01):
    """Final clearance step of a B-spline candidate in the chart, control point 0 held at `start`
    so the round still begins where the agent is. cps (C, nxi, 2); `Bd` the dense basis
    (DENSE_PTS, nxi). Gauss-Newton on the hinge penalty: every rendered point inside an obstacle
    gets the target "radially onto the rim (+2e-3)", every other point "stay"; the free control
    points move by the damped, weighted least-squares fit of that displacement field (inside points
    weighted `w_inside`). `tol` is the remaining depth inside the INFLATED radius, so the physical
    obstacle stays at least `margin - tol` away."""
    Bd = torch.as_tensor(Bd, dtype=torch.float64)
    x = torch.as_tensor(cps).to(dtype=torch.float64).clone()
    if start is not None:
        st = torch.as_tensor(start, dtype=x.dtype).reshape(1, 2)
        x[:, 0] = st
    free = slice(1, None) if start is not None else slice(0, None)
    Bf = Bd[:, free]
    eye = torch.eye(Bf.shape[1], dtype=Bf.dtype)
    last = None
    for _ in range(max_iters):
        curve = torch.einsum('pi,bid->bpd', Bd, x)
        v = curve_violation(curve[:, 1:] if start is not None else curve, obst)
        if float(v.max()) <= tol:
            break
        resid = _project_out_points(curve, obst) - curve
        if last is not None:
            stuck = (v > nudge_depth) & (v > 0.95 * last)
            for b in torch.nonzero(stuck).flatten().tolist():
                resid[b] = _sideways(curve[b], resid[b])
        w = 1.0 + (w_inside - 1.0) * (resid.abs().sum(-1) > 0).to(Bf.dtype)
        for b in range(x.shape[0]):
            if float(v[b]) <= tol:
                continue
            A = Bf.T @ (w[b, :, None] * Bf)
            A = A + damping * torch.trace(A) / A.shape[0] * eye
            x[b, free] = x[b, free] + torch.linalg.solve(A, Bf.T @ (w[b, :, None] * resid[b]))
        last = v
    return x.to(torch.float32)


def guarantee_clear(curve, obst, tol=1e-4):
    """Last line of defence for a driven dense chart curve (T, 2) (point 0 = the agent, outside):
    if any later point or chord is still inside an inflated obstacle, every chord that crosses one
    is replaced by the circle arc, so the result is collision-free by construction.
    -> (curve, 1.0 if the detour was needed else 0.0)."""
    p = curve.detach().cpu().double().numpy()
    if penetration(densify(p, 0.002)[1:], obst, inflated=True).max() <= tol:
        return curve, 0.0
    return torch.as_tensor(detour_polyline(p, obst), dtype=curve.dtype, device=curve.device), 1.0
