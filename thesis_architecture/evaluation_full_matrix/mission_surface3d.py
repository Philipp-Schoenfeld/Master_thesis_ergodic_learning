r"""
mission_surface3d.py
====================
The five-round annealed replanning mission of `mission_plane3d.run_mission` on an ARBITRARY 3D
figure (a held-out form projected onto a triangle mesh, `figures_cache3d.FigureData`) instead of a
plane. Same settings, same belief / target / metric definitions (lengths in plane units = world /
`S_UNIT`), same 3D networks and solvers; what changes is the domain:

  * the belief (GP, RBF or Attentive Kernel of `exploration_3d/belief3d.py`) lives on the figure's
    8000 surface points (position + surface normal kernel), measurements are the path points plus a
    ring of `n_ring` points at the sensor radius in the tangent plane, mapped to the nearest lit
    belief point; only the lit side of a figure carries density and can be driven on;
  * the target Phi of a round is the debt-UCB density on the lit points (zero on the unlit side and,
    with obstacles, inside the inflated spheres); the particle cloud is drawn on the surface
    (`surfaces.particles_from_projection`, the convention the 3D networks were trained on);
  * the networks get the surface as an inference-time force (the SDF / tangent-alignment energy of
    `mesh_alignment.SurfaceTangentAlignment` with the nearest lit surface sample as reference,
    w_surface 50, w_align 1), the SVGD solvers (`surface_solver3d.py`) an attachment residual to the
    nearest lit sample; the winner (lowest 3D cube Fourier ergodic error among the collision-free
    candidates) is snapped onto the lit surface (`surface3d.snap_plan`, with obstacle repulsion and
    the free-space projection when obstacles are given) and driven;
  * model-free baselines are the plane ones re-stated on the surface: random walk (tangent steps,
    projected), lawnmower (lanes in the principal frame of the lit region, projected), straight
    lines to goals drawn from the belief, best straight ray (geodesic-like rays that reflect at the
    border of the lit region and at obstacles), TSP through belief maxima; all are projected
    onto the (free) lit surface. See the comments of the single functions.

`diag['plane_dev_max']` (the column keeps its name) is the largest distance of the selected SVGD
candidate from the lit surface before the final snap, in plane units.

Obstacles are opt-in (`obstacles=None` is the obstacle-free benchmark): `figure_obstacles3d.Spheres`.
"""
import math
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

import mission_plane3d as mp          # noqa: E402  (3D import path first)
import figure_obstacles3d as fo       # noqa: E402
import surface_solver3d as ss         # noqa: E402

from mission_plane3d import (path_length, resample_arclength, trim_to_length,   # noqa: E402
                             NXI, N_POINTS, DEGREE, LENGTH_UNIT, PTS_PER_UNIT, _now)
from belief3d import make_belief                                               # noqa: E402
import surfaces                                                                # noqa: E402  (3D)
from surface3d import LitSurface, snap_plan                                    # noqa: E402

S_UNIT = ss.S_UNIT
#: samples of the dense rendering of a snapped winner that is driven (cf. DENSE_PTS of the plane version)
DRIVE_PTS = 2048
#: spacing of the points inserted into straight legs before they are projected onto the surface (world)
LEG_STEP = 0.008


# ===========================================================================
# The figure as a world (lit surface, belief points, obstacles)
# ===========================================================================

class CachedLit(LitSurface):
    """`surface3d.LitSurface` from the dense samples stored in the figure cache (no trimesh at run time)."""

    def __init__(self, figure):
        self.pts, self.nrm = figure.lit_pts, figure.lit_nrm
        self.tree = cKDTree(self.pts)
        self._obs_key = None
        self._free_idx, self._free_tree = None, None


class FigureWorld:
    """Everything a mission needs of a figure, on the compute device: belief points, lit mask,
    the dense lit surface (`LitSurface`, KD-tree, optionally cut by the obstacles), the nearest-point
    index of the solvers and the obstacle spheres."""

    def __init__(self, fig, device, spheres=None):
        self.fig, self.device = fig, torch.device(device)
        self.s = S_UNIT
        self.pts_np = np.asarray(fig.pts, dtype=np.float64)
        self.pts_t = torch.as_tensor(fig.pts, dtype=torch.float32, device=self.device)
        self.lit_idx = np.flatnonzero(fig.lit)
        self.lit_mask = torch.as_tensor(fig.lit.astype(np.float32), device=self.device)
        self.lit_pts_np = self.pts_np[self.lit_idx]
        self.lit_pts_t = self.pts_t[torch.as_tensor(self.lit_idx, device=self.device)]
        self.tree_lit = cKDTree(self.lit_pts_np)
        self.lit = CachedLit(fig) if hasattr(fig, 'lit_pts') else LitSurface(fig)
        self.surface_index = ss.SurfaceIndex(self.lit.pts, self.lit.nrm, self.device)
        self.start = np.asarray(fig.start, dtype=np.float64)
        self.set_spheres(spheres)

    def set_spheres(self, spheres):
        """(Re)define the obstacles: the dense lit surface then offers free points only."""
        self.spheres = spheres if (spheres is not None and len(spheres) > 0) else None
        self.obs3d = None
        self.free = torch.ones(len(self.fig.pts), device=self.device)
        if self.spheres is not None:
            self.obs3d = mp.CompositeObstacle([mp.SphereObstacle(tuple(c), self.spheres.radius, self.spheres.margin)
                                               for c in self.spheres.centers])
            self.lit.set_obstacle(self.obs3d)         # projections offer free surface points only
            self.free = torch.as_tensor(self.spheres.free_mask(self.pts_np).astype(np.float32), device=self.device)
        else:
            self.lit.set_obstacle(None)

    # -- geometry helpers ---------------------------------------------------
    def project(self, curve):
        """(T, 3) -> nearest (free) lit surface points and their outward normals (numpy)."""
        return self.lit.project(np.asarray(curve, dtype=np.float64))

    def tangent_basis(self, normal):
        n = np.asarray(normal, dtype=np.float64)
        n = n / max(np.linalg.norm(n), 1e-12)
        h = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(n, h)
        e1 /= max(np.linalg.norm(e1), 1e-12)
        return e1, np.cross(n, e1)

    def project_curve(self, poly, step=LEG_STEP):
        """Polyline (n, 3) -> densified (`step`), projected onto the (free) lit surface, chords that
        still cross an obstacle routed around it (`route_around`), consecutive duplicates removed
        -> torch (m, 3). The way a straight leg is turned into a path on the figure."""
        p, _ = self.project(fo.densify(poly, step))
        keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])
        p = self.connect_jumps(self.route_around(p[keep]))
        if len(p) < 2:
            p = np.concatenate([p, p + 1e-6])
        return torch.as_tensor(p, dtype=torch.float32)

    # -- jumps over gaps of the lit surface ---------------------------------
    JUMP = 0.03          # world units: a longer step between consecutive path points is a jump
    GRAPH_RADIUS = 0.03  # edges of the surface graph connect lit belief points closer than this

    def _surface_graph(self):
        """Neighbourhood graph of the lit belief points (free ones only with obstacles; edges whose
        straight segment would cut an inflated sphere are dropped) for shortest paths along the surface."""
        if getattr(self, '_graph', None) is not None:
            return self._graph
        from scipy.sparse import csr_matrix
        pts = self.lit_pts_np
        ok = np.ones(len(pts), dtype=bool) if self.spheres is None else self.spheres.free_mask(pts, inflated=True)
        idx = np.flatnonzero(ok)
        P = pts[idx]
        pairs = np.array(sorted(cKDTree(P).query_pairs(self.GRAPH_RADIUS)))
        if self.spheres is not None and len(pairs):
            a, b = P[pairs[:, 0]], P[pairs[:, 1]]
            keep = np.ones(len(pairs), dtype=bool)
            for c in self.spheres.centers:
                ab = b - a
                t = np.clip(((c - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-18), 0.0, 1.0)
                keep &= np.linalg.norm(a + t[:, None] * ab - c, axis=1) >= self.spheres.r_eff
            pairs = pairs[keep]
        w = np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1) if len(pairs) else np.zeros(0)
        G = csr_matrix((np.r_[w, w], (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
                       shape=(len(P), len(P)))
        self._graph = (G, P, cKDTree(P))
        return self._graph

    def connect_jumps(self, p):
        """Polyline (n, 3) on the surface -> the same with every step longer than `JUMP` (the path
        crossed a gap of the lit surface, e.g. between the two arms of an arch, where the projection
        flips from one side to the other) replaced by the shortest path along the surface graph; if the two
        points are not connected (separate pieces) the step is kept."""
        if len(p) < 2:
            return p
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        jumps = np.flatnonzero(seg > self.JUMP)
        if len(jumps) == 0:
            return p
        from scipy.sparse.csgraph import dijkstra
        G, P, tree = self._surface_graph()
        out, last = [], 0
        for i in jumps:
            ia, ib = int(tree.query(p[i])[1]), int(tree.query(p[i + 1])[1])
            dist, pred = dijkstra(G, indices=ia, return_predecessors=True)
            out.append(p[last:i + 1])
            if np.isfinite(dist[ib]) and ia != ib:
                chain, k = [], ib
                while k != ia and k >= 0:
                    chain.append(k)
                    k = pred[k]
                out.append(P[chain[::-1]])
            last = i + 1
        out.append(p[last:])
        return np.concatenate(out, axis=0)

    def route_around(self, p, eps=1e-3, arc_step=0.004):
        """Polyline (n, 3) on the surface -> the same polyline where every straight chord that
        comes closer than the inflated radius to an obstacle centre goes around the sphere instead:
        entry and exit point of the chord with the (slightly enlarged) sphere are projected onto the free
        surface and joined by the shorter arc of the rim circle in the tangent plane at the sphere
        centre (ties: counter-clockwise), the circle points projected onto the free surface."""
        sph = self.spheres
        if sph is None or len(p) < 2:
            return p
        R = sph.r_eff + eps * S_UNIT
        a, b = p[:-1], p[1:]
        ab = b - a
        L = np.linalg.norm(ab, axis=1)
        u = ab / np.maximum(L, 1e-12)[:, None]
        hit = {}
        for ci, c in enumerate(sph.centers):
            f = a - c
            bq = (f * u).sum(1)
            disc = bq * bq - ((f * f).sum(1) - R * R)
            s_ = np.sqrt(np.maximum(disc, 0.0))
            t0, t1 = -bq - s_, -bq + s_
            for i in np.flatnonzero((disc > 0) & (t1 > 0) & (t0 < L) & (L > 1e-12)):
                hit.setdefault(int(i), []).append((max(float(t0[i]), 0.0), min(float(t1[i]), float(L[i])), ci))
        out = [p[0]]
        for i in range(len(p) - 1):
            for t0, t1, ci in sorted(hit.get(i, [])):
                out.extend(self._rim_arc(sph.centers[ci], a[i] + t0 * u[i], a[i] + t1 * u[i], R, arc_step))
            out.append(p[i + 1])
        return np.asarray(out)

    def _rim_arc(self, c, e0, e1, R, arc_step):
        """Points of the great-circle arc on the sphere shell (radius R around `c`) from `e0` to `e1`,
        projected onto the free surface: the shorter arc, or the other one if the surface does not exist
        under the shorter one (an edge of the lit region cuts the rim). If neither exists (a sphere on a
        very narrow part of a figure) the unprojected arc, a few mm off the surface, is returned: the
        path stays collision free, `guarantee_clear_surface` reports it as a fallback. The great circle
        (instead of a circle in the tangent plane) is independent of the local surface shape."""
        v0, v1 = (e0 - c) / max(np.linalg.norm(e0 - c), 1e-12), (e1 - c) / max(np.linalg.norm(e1 - c), 1e-12)
        omega = math.acos(float(np.clip(v0 @ v1, -1.0, 1.0)))
        axis = np.cross(v0, v1)
        if np.linalg.norm(axis) < 1e-9:                         # same or antipodal direction
            if omega < 1.0:
                return self.project(e0[None])[0]
            _, nrm = self.lit.project_all(c[None])          # rotate in the tangent plane: axis = surface normal
            axis = nrm[0] - float(nrm[0] @ v0) * v0
        axis = axis / max(np.linalg.norm(axis), 1e-12)
        perp = np.cross(axis, v0)
        best = None
        for sweep in (omega, omega - 2 * math.pi):
            k = max(2, int(math.ceil(abs(sweep) * R / arc_step)) + 1)
            th = np.linspace(0.0, sweep, k)
            ring = c + R * (np.cos(th)[:, None] * v0 + np.sin(th)[:, None] * perp)
            arc = self.project(ring)[0]
            # valid if the projected arc is continuous (a collapse onto the edge of the lit region shows
            # up as a long step): every point is a free surface sample, i.e. outside the inflated sphere
            ok = np.linalg.norm(np.diff(arc, axis=0), axis=1).max() < 4.0 * max(arc_step, 0.0075)
            if best is None:
                best = ring
            if ok:
                return arc
        return best

    def snap_point(self, p):
        return self.project(np.asarray(p, dtype=np.float64)[None])[0][0]

    def camera_xy(self, P):
        """(n, 3) world points -> (n, 2) coordinates in the projector's image plane."""
        if getattr(self, '_cam', None) is None:
            f = np.asarray(self.fig.view, dtype=np.float64)
            f = f / max(np.linalg.norm(f), 1e-12)
            ref = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
            right = np.cross(f, ref)
            right /= max(np.linalg.norm(right), 1e-12)
            self._cam = np.stack([right, np.cross(right, f)], axis=1)           # (3, 2)
            self._cam_tree = cKDTree(self.lit.pts @ self._cam)
        return np.asarray(P, dtype=np.float64) @ self._cam

    def lift(self, xy):
        """(n, 2) image-plane points -> the lit-surface samples seen under them (nearest in the image
        plane; the lit side of a figure is a graph over the image plane up to folds)."""
        self.camera_xy(self.pts_np[:1])
        return self.lit.pts[self._cam_tree.query(np.asarray(xy, dtype=np.float64))[1]]


def surface_force_fn(fw, B, a):
    """`force(cps) -> dE/dcps` for the flow integration: the surface constraint of
    `mesh_alignment.SurfaceTangentAlignment` (w_surface / w_align) with the nearest lit surface sample
    (and its outward normal) as the frozen reference, per sample sum, gradient normalised by the
    basis column sums like `mesh_alignment.curve_energy_grad` -- the figure counterpart of
    `mission_plane3d.plane_force_fn`."""
    def force(cps):
        Bd = B.to(cps.device)
        with torch.enable_grad():
            c = cps.detach().float().requires_grad_(True)
            curve = torch.einsum('pi,bid->bpd', Bd, c)
            near_p, near_n = fw.surface_index.nearest(curve)
            sdf = ((curve - near_p) * near_n).sum(-1)
            t = curve[:, 1:] - curve[:, :-1]
            t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            cos = (t * near_n[:, :-1]).sum(-1)
            e = (a.w_surface * 0.5 * (sdf ** 2).mean(-1) + a.w_align * 0.5 * (cos ** 2).mean(-1)).sum()
            (g,) = torch.autograd.grad(e, c)
        return g / Bd.sum(0).clamp(min=1e-8)[None, :, None]
    return force


def bind_planner(planner, fw, a):
    """Point a `mission_plane3d` network planner at this figure: surface force instead of the plane's."""
    if hasattr(planner, 'force'):
        planner.force = surface_force_fn(fw, planner.B, a)


# ===========================================================================
# Belief, sensor, target
# ===========================================================================

class FigureBelief:
    """GP belief on the figure's points (`belief3d.make_belief`); measurements at arbitrary world
    points are mapped to the nearest lit belief point."""

    def __init__(self, kernel, fw, seed, a, device):
        if kernel not in ('rbf', 'ak'):
            raise KeyError(f'belief kernel {kernel!r} has no 3D version (rbf, ak)')
        kw = dict(noise=a.gp_noise, lengthscale=a.gp_lengthscale * S_UNIT, device=device)
        if kernel == 'ak':
            kw['fit_iters'] = a.ak_fit_iters
        self.fw = fw
        self.b = make_belief(kernel, fw.fig.pts, fw.fig.nrm, seed=seed, **kw)

    @property
    def n_obs(self):
        return self.b.n_obs

    def observe(self, idx, vals):
        self.b.observe_indices(idx, vals)

    def posterior_grid(self):
        return self.b.posterior()


def measure_fig(seg, fw, a, rng_seed_torch=None):
    """Measurements along a driven segment (T, 3): every path point plus `n_ring` points at the sensor
    radius in the tangent plane of the surface, each mapped to the nearest LIT belief point; values =
    ground truth there + Gaussian noise (global torch RNG, seeded per round like 2D). Duplicated
    belief points are measured once. -> (belief point indices (K,) numpy, values (K,) torch)."""
    p = seg.detach().cpu().double().numpy()
    pts = [p]
    if a.sensor_radius > 0 and a.n_ring > 0:
        _, nrm = fw.project(p)
        ang = np.arange(a.n_ring) * (2 * math.pi / a.n_ring)
        helper = np.where(np.abs(nrm[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
        e1 = np.cross(nrm, helper)
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
        e2 = np.cross(nrm, e1)
        r = a.sensor_radius * S_UNIT
        for t in ang:
            pts.append(p + r * (math.cos(t) * e1 + math.sin(t) * e2))
    q = np.concatenate(pts, axis=0)
    idx = fw.lit_idx[fw.tree_lit.query(q)[1]]
    idx = np.unique(idx)
    vals = torch.as_tensor(fw.fig.w[idx], dtype=torch.float32)
    if a.noise > 0:
        vals = vals + a.noise * torch.randn(vals.shape)
    return idx, vals


def thin_idx(idx, vals, max_points):
    n = len(idx)
    if n <= max_points:
        return idx, vals
    sel = torch.linspace(0, n - 1, max_points).long().numpy()
    return idx[sel], vals[sel]


def visitation_pts(driven, fw, a):
    """`mission_plane3d.visitation` on the figure's belief points (M,)."""
    seg = (driven[1:] - driven[:-1]).norm(dim=-1) / S_UNIT
    cum = torch.cat([seg.new_zeros(1), seg.cumsum(0)])
    w = torch.pow(torch.tensor(0.5, device=driven.device), (cum[-1] - cum) / (a.visit_halflife * LENGTH_UNIT))
    d2 = (torch.cdist(fw.pts_t, driven) / S_UNIT) ** 2
    return (torch.exp(-d2 / (2.0 * a.visit_bandwidth ** 2)) * w.unsqueeze(0)).sum(dim=1)


def target_density(mu, sd, visit, kappa, a, fw):
    """Debt-UCB density on the belief points, zero on the unlit side and inside obstacles."""
    phi, _ = mp.debt_density(mu.float(), sd.float(), visit, kappa, a)
    phi = phi.float() * fw.lit_mask * fw.free
    if float(phi.max()) < 1e-6:
        phi = fw.lit_mask * fw.free
    return phi


def target_coeffs_fig(ee, fw, phi):
    """Fourier coefficients of the target: density-weighted average of the basis over the lit points."""
    return ee.coeffs(fw.lit_pts_t.to(ee.device), phi[torch.as_tensor(fw.lit_idx, device=phi.device)].to(ee.device))


def particle_cloud_fig(fw, phi, n, cutoff, seed):
    """(n, 4) = (x, y, z, weight) on the surface, `Mission3D.cloud` of the 3D simulation."""
    w = phi.detach().cpu().numpy().astype(np.float64)
    w = w / max(float(w.max()), 1e-12)
    if cutoff > 0:
        w = np.where(w >= cutoff, w, 0.0)
    return torch.as_tensor(surfaces.particles_from_projection(fw.fig.pts, w, n, seed=int(seed)), dtype=torch.float32)


# ===========================================================================
# Model-free path sources on the surface (all budget matched: `walk_len` plane units per round)
# ===========================================================================

def random_walk_fn(fw, walk_len, seed, step_std=0.035, n_points=2048):
    """Gaussian steps in the tangent plane (`step_std` plane units), every step projected onto the
    (free) lit surface -- the surface keeps the walker inside the lit region, an obstacle turns it
    away; resampled by arc length, chords re-projected, cut to the budget."""
    def fn(r, start, phi):
        g = torch.Generator().manual_seed(int(seed) * 1000 + int(r))
        steps = (torch.randn(max(n_points * 4, 512), 2, generator=g) * step_std * S_UNIT).numpy()
        pos, nrm = fw.project(start.detach().cpu().double().numpy()[None])
        pos, nrm = pos[0], nrm[0]
        pts = [pos.copy()]
        for st in steps:
            e1, e2 = fw.tangent_basis(nrm)
            p, nn = fw.project((pos + st[0] * e1 + st[1] * e2)[None])
            pos, nrm = p[0], nn[0]
            pts.append(pos.copy())
        walk = resample_arclength(torch.as_tensor(np.stack(pts), dtype=torch.float32), n_points)
        walk = fw.project_curve(walk.double().numpy())
        return trim_to_length(walk, walk_len * S_UNIT)
    return fn


SWEEP_OFFSETS = mp.SWEEP_OFFSETS


def lawnmower_fn(fw, sweep_len, n_rounds, margin=0.06):
    """Lanes in the principal frame of the lit region IN THE PROJECTOR'S IMAGE PLANE (axes e1 >= e2 of
    the 2D point cloud): one coarse sweep per round along e1, alternating direction, lane grid shifted
    to fill the gaps of earlier sweeps (the plane lawnmower with the bounding rectangle of the figure's
    silhouette as the square). Every lane point is lifted onto the lit surface (the surface point seen
    under it) and the lane is projected onto the (free) lit surface. `fn.start` is the first lane's corner."""
    xy = fw.camera_xy(fw.lit_pts_np)
    C = xy.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((xy - C).T))
    e1, e2 = evecs[:, -1], evecs[:, -2]
    u, v = (xy - C) @ e1, (xy - C) @ e2
    u0, u1, v0, v1 = u.min(), u.max(), v.min(), v.max()
    mu_, mv_ = margin * (u1 - u0), margin * (v1 - v0)
    w_lane = (u1 - u0 - 2 * mu_) / S_UNIT
    n_lanes = max(2, int(round((sweep_len - w_lane) / max(w_lane, 1e-9))))
    spacing = (v1 - v0 - 2 * mv_) / n_lanes
    sweeps, x_end = [], 0
    for k in range(n_rounds):
        vs = [v0 + mv_ + (i + SWEEP_OFFSETS[k % len(SWEEP_OFFSETS)]) * spacing for i in range(n_lanes)]
        if k % 2:
            vs = vs[::-1]
        pts, side = [], x_end
        for vv in vs:
            ua, ub = (u0 + mu_, u1 - mu_) if side == 0 else (u1 - mu_, u0 + mu_)
            pts += [C + ua * e1 + vv * e2, C + ub * e1 + vv * e2]
            side = 1 - side
        x_end = 0 if (pts[-1] - C) @ e1 < 0.5 * (u0 + u1) else 1
        lane = np.array([a + t * (b - a) for a, b in zip(pts[:-1], pts[1:])
                         for t in np.linspace(0.0, 1.0, max(2, int(np.linalg.norm(b - a) / LEG_STEP)))[:-1]]
                        + [pts[-1]])
        sweeps.append(fw.project_curve(fw.lift(lane)))

    def fn(r, start, phi):
        return sweeps[r] if r == 0 else torch.cat([start.detach().cpu().float()[None], sweeps[r]])
    fn.start = sweeps[0][0].numpy()
    return fn


def surface_ray(fw, start, heading_deg, length, step=0.01):
    """Geodesic-like straight ray on the surface from `start` at `heading_deg` (angle in the tangent
    plane), `length` long in world units: steps of `step` along the heading, every step projected onto
    the (free) lit surface, the heading carried along (re-projected onto the new tangent plane). A
    step that makes little progress (the border of the lit region, or the rim of an obstacle) is
    reflected specularly at that border (billiard path). -> polyline (n, 3)."""
    pos, nrm = fw.project(np.asarray(start, dtype=np.float64)[None])
    pos, nrm = pos[0], nrm[0]
    e1, e2 = fw.tangent_basis(nrm)
    th = math.radians(heading_deg)
    d = math.cos(th) * e1 + math.sin(th) * e2
    pts, done = [pos.copy()], 0.0
    for _ in range(int(4 * length / step) + 10):
        if done >= length:
            break
        attempt = pos + step * d
        p, nn = fw.project(attempt[None])
        p, nn = p[0], nn[0]
        moved = float(np.linalg.norm(p - pos))
        if moved < 0.5 * step:                              # border / obstacle: reflect
            nb = attempt - p
            nb = nb / max(np.linalg.norm(nb), 1e-12)
            d = d - 2.0 * float(d @ nb) * nb
        else:
            pts.append(p.copy())
            done += moved
            pos, nrm = p, nn
        d = d - float(d @ nrm) * nrm
        d = d / max(np.linalg.norm(d), 1e-12)
    pts = np.stack(pts)
    return pts if len(pts) > 1 else np.concatenate([pts, pts + 1e-6])


def ray_curves(fw, start, n_init, walk_len, n_points=N_POINTS):
    """(n_init, n_points, 3): surface rays from the agent, headings 360 i / n_init."""
    s = start.detach().cpu().double().numpy()
    return torch.stack([resample_arclength(
        torch.as_tensor(surface_ray(fw, s, 360.0 * i / n_init, walk_len * S_UNIT), dtype=torch.float32),
        n_points) for i in range(n_init)])


def ray_init_fn(fw, n_init, walk_len):
    return lambda r, start, phi: ray_curves(fw, start, n_init, walk_len)


def best_ray_fn(fw, ee, n_init, walk_len):
    """The ray with the lowest 3D ergodic error against the round's target, driven as it is."""
    def fn(r, start, phi):
        rays = ray_curves(fw, start, n_init, walk_len).to(ee.device)
        E = ee.energy(rays, target_coeffs_fig(ee, fw, phi.to(ee.device)))
        return rays[int(torch.argmin(E))].cpu()
    return fn


def gp_goal_fn(fw, walk_len, seed, source='mean', n_points=512, min_goal_dist=0.02, max_goals=500):
    """Straight legs to goals drawn from the GP posterior mean (or the target, `source='phi'`) over
    the lit (free) points until the round's budget is used up; every leg is projected onto the surface."""
    def fn(r, start, phi, mu=None, sd=None):
        gen = torch.Generator().manual_seed(int(seed) * 1000 + int(r))
        dens = (mu if source == 'mean' and mu is not None else phi).detach().float().cpu().clamp(min=0.0)
        dens = dens * fw.lit_mask.cpu() * fw.free.cpu()
        if float(dens.max()) < 1e-3:
            dens = (fw.lit_mask * fw.free).cpu()
        cur = fw.snap_point(start.detach().cpu().double().numpy())
        pts, remaining = [cur.copy()], float(walk_len) * S_UNIT
        for _ in range(max_goals):
            if remaining <= 1e-9:
                break
            goal = fw.pts_np[int(torch.multinomial(dens / dens.sum(), 1, generator=gen))]
            if float(np.linalg.norm(goal - cur)) < min_goal_dist * S_UNIT:
                continue
            leg = fw.project_curve(np.stack([cur, goal])).double().numpy()
            L = float(np.linalg.norm(np.diff(leg, axis=0), axis=1).sum())
            if L <= remaining:
                pts.extend(leg[1:])
                remaining -= L
            else:
                cut = trim_to_length(torch.as_tensor(leg), remaining).numpy()
                pts.extend(cut[1:])
                remaining = 0.0
            cur = pts[-1].copy()
        if len(pts) < 2:
            pts.append(pts[0] + 1e-6)
        return resample_arclength(torch.as_tensor(np.stack(pts), dtype=torch.float32), n_points)
    fn.wants_belief = True
    return fn


def top_points_fig(field, fw, n, min_dist, seed):
    """The `n` highest lit (free) belief points of `field` (M,) with non-maximum suppression (3D
    distance `min_dist` plane units between the picks) -> (n, 3) world points. A flat field gets a
    seeded random tie-break."""
    f = field.detach().double().cpu().clone()
    if float(f.max() - f.min()) < 1e-3:
        f = f + 1e-6 * torch.rand(f.shape, generator=torch.Generator().manual_seed(int(seed)), dtype=f.dtype)
    f[(fw.lit_mask * fw.free).cpu() <= 0] = -float('inf')
    pts = torch.as_tensor(fw.pts_np)
    picks = []
    for _ in range(n):
        i = int(torch.argmax(f))
        if not torch.isfinite(f[i]):
            break
        picks.append(pts[i])
        f[((pts - pts[i]) ** 2).sum(-1) < (min_dist * S_UNIT) ** 2] = -float('inf')
    return torch.stack(picks).numpy()


TSP_FILL_MAX = 200


def tsp_fn(fw, walk_len, seed, n_points_tsp=12, min_dist=0.10, source='mean', n_points=512, fill=False):
    """TSP through belief maxima on the surface (see `mission_plane3d.tsp_fn`): the `n_points_tsp`
    highest lit (free) points of the GP mean with non-maximum suppression, shortest open tour from the
    agent (3D distances, exact up to 12 points), legs projected onto the surface, cut to the budget.
    `fill=True`: more maxima are added until the straight-line tour reaches the budget."""
    budget = walk_len * S_UNIT

    def fn(r, start, phi, mu=None, sd=None):
        field = mu if source == 'mean' and mu is not None else phi
        s = fw.snap_point(start.detach().cpu().double().numpy())
        if not fill:
            pts = top_points_fig(field, fw, n_points_tsp, min_dist, seed * 1000 + r)
            order = mp.tsp_open_path(s, pts)
        else:
            cand = top_points_fig(field, fw, TSP_FILL_MAX, min_dist, seed * 1000 + r)
            lo = min(n_points_tsp, len(cand))
            order = mp.tsp_open_path(s, cand[:lo])
            pts = cand[:lo]
            if mp._tour_length(s, pts, order) < budget and len(cand) > lo:
                hi = len(cand)
                o_hi = mp.tsp_open_path(s, cand)
                if mp._tour_length(s, cand, o_hi) < budget:
                    pts, order = cand, o_hi
                else:
                    best = (cand, o_hi)
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        o = mp.tsp_open_path(s, cand[:mid])
                        if mp._tour_length(s, cand[:mid], o) >= budget:
                            hi, best = mid, (cand[:mid], o)
                        else:
                            lo = mid
                    pts, order = best
        poly = fw.project_curve(np.concatenate([s[None], pts[order]]))
        return resample_arclength(trim_to_length(poly, budget), n_points)
    fn.wants_belief = True
    return fn


# ===========================================================================
# Clearance of a driven curve (obstacles)
# ===========================================================================

def guarantee_clear_surface(fw, curve, tol=1e-4):
    """Last line of defence for a driven curve (T, 3) on the surface (point 0 = the agent, outside): if
    any point or chord of it lies inside an inflated sphere, the points inside are projected onto the free
    surface and every chord that crosses a sphere is routed around it along the rim
    (`FigureWorld.route_around`; one pass, the curve is not re-projected so a ring fallback survives).
    -> (curve, 1.0 if anything had to be changed else 0.0)."""
    sph = fw.spheres
    if sph is None:
        return curve, 0.0
    p = curve.detach().cpu().double().numpy()
    if sph.depth(fo.densify(p, 0.002 * S_UNIT)[1:], inflated=True).max() <= tol * S_UNIT:
        return curve, 0.0
    inside = sph.depth(p, inflated=True) > 0
    inside[0] = False
    if inside.any():
        p[inside] = fw.project(p[inside])[0]
    p = fw.route_around(p)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])
    return torch.as_tensor(p[keep], dtype=curve.dtype), 1.0


def sphere_violation(curves, sph):
    """(C, T, 3) -> (C,) deepest penetration into the INFLATED spheres (world units)."""
    c = torch.as_tensor(sph.centers, dtype=curves.dtype, device=curves.device)
    d = (curves.unsqueeze(2) - c.view(1, 1, -1, 3)).norm(dim=-1)
    return torch.clamp(sph.r_eff - d, min=0.0).amax(dim=(1, 2))


def select_feasible(E, viol, tol=1e-4):
    ok = viol <= tol
    if bool(ok.any()):
        return int(torch.argmin(torch.where(ok, E, torch.full_like(E, float('inf')))))
    return int(torch.argmin(viol))


# ===========================================================================
# One mission
# ===========================================================================

def run_mission_surface(name, fw, kernel, planner, bs, ee, B32, a, device, n_rounds, n_init, n_iters,
                        kappas, seed, cutoff=0.0, on_round=None, path_fn=None, init_fn=None,
                        obstacle_guidance=20.0, start=None):
    """Surface port of `mission_plane3d.run_mission` (see the module docstring); the obstacles are
    `fw.spheres` (None = obstacle-free). `diag['obs_viol_ref']` (obstacle runs) is the selected
    candidate's violation (inflated, plane units) before the snap (NaN for `path_fn` baselines),
    `diag['obs_fallback']` 1 if `guarantee_clear_surface` had to change the driven curve."""
    belief = FigureBelief(kernel, fw, seed, a, device)
    obs = fw.obs3d
    start = torch.as_tensor(fw.start if start is None else start, dtype=torch.float32, device=device)
    B_cpu = B32.detach().cpu()
    segments, phis = [], []
    for r in range(n_rounds):
        t_0 = _now(device)
        torch.manual_seed(seed * 1000 + r)
        mu, sd = belief.posterior_grid()
        visit = visitation_pts(torch.cat(segments).to(device), fw, a) if segments else None
        kap = kappas[r]
        phi = target_density(mu, sd, visit, kap, a, fw)
        t_1 = _now(device)
        obs_viol_ref = obs_fallback = float('nan')
        dev_pre = None
        if path_fn is not None:
            raw = (path_fn(r, start.cpu(), phi.cpu(), mu=mu.cpu(), sd=sd.cpu())
                   if getattr(path_fn, 'wants_belief', False) else path_fn(r, start.cpu(), phi.cpu()))
            winner = raw.to(device).float().clone()
            winner[0] = start
            E_init = E = torch.full((1,), float('nan'))
            t_2 = t_3 = _now(device)
        else:
            if init_fn is not None:
                curves = init_fn(r, start.cpu(), phi.cpu()).to(device).float()
            else:
                parts = particle_cloud_fig(fw, phi, planner.n_particles, cutoff, seed * 1000 + r)
                cps = planner.plan(parts, n_init, start, **(
                    {} if obs is None else dict(obstacle=obs, obstacle_guidance=obstacle_guidance)))
                curves = torch.einsum('pi,cid->cpd', B32, cps.to(device))
            phi_k = target_coeffs_fig(ee, fw, phi)
            E_init = ee.energy(curves, phi_k)
            t_2 = _now(device)
            if n_iters <= 0:
                rhs = curves.permute(1, 0, 2).reshape(curves.shape[1], -1)
                P0 = torch.linalg.lstsq(B32, rhs).solution.reshape(B32.shape[1], n_init, 3).permute(1, 0, 2)
                P0 = P0.contiguous()
                P0[:, 0] = start
                final_cps = P0
            else:
                out = bs.run(curves.cpu().numpy(), phi_k.cpu().numpy(), start.cpu().numpy(),
                             [seed * 100000 + r * 1000 + i for i in range(n_init)], n_iters)
                final_cps = torch.as_tensor(out['final_cps'], device=device, dtype=torch.float32)
            final_curves = torch.einsum('pi,cid->cpd', B32, final_cps)
            E = ee.energy(final_curves, phi_k)
            if fw.spheres is None:
                sel = int(torch.argmin(E))
            else:
                viol = sphere_violation(final_curves.detach().cpu(), fw.spheres)
                sel = select_feasible(E.cpu(), viol / S_UNIT)
                obs_viol_ref = float(viol[sel]) / S_UNIT
            near = fw.surface_index.nearest(final_curves[sel])[0]
            dev_pre = float((final_curves[sel] - near).norm(dim=-1).max()) / S_UNIT
            cps_new, _, _ = snap_plan(final_cps[sel].detach().cpu(), B_cpu, fw.lit, start=start.cpu().numpy(),
                                      obstacle=obs)
            dense = torch.einsum('pi,id->pd', torch.as_tensor(mp.bspline_basis_matrix(NXI, DRIVE_PTS, DEGREE),
                                                              dtype=torch.float32), cps_new.float())
            winner = fw.project_curve(dense.double().numpy(), step=1e9).to(device).float()
            winner[0] = start
            t_3 = _now(device)
        dev = dev_pre if dev_pre is not None else 0.0
        if fw.spheres is not None:
            winner, fb = guarantee_clear_surface(fw, winner.cpu())
            winner = winner.to(device).float()
            winner[0] = start
            obs_fallback = fb if path_fn is None else float('nan')
        n_pts = max(8, int(round(PTS_PER_UNIT * path_length(winner) / S_UNIT / LENGTH_UNIT)))
        seg = resample_arclength(winner, n_pts)
        idx, vals = measure_fig(seg, fw, a)
        idx, vals = thin_idx(idx, vals, a.max_obs)
        belief.observe(idx, vals)
        t_4 = _now(device)
        segments.append(seg.detach().cpu())
        phis.append(phi.detach().cpu())
        if on_round is not None:
            on_round(r, belief, segments, dict(
                E_init_best=float(E_init.min()), E_init_med=float(E_init.median()),
                E_ref_best=float(E.min()), E_ref_med=float(E.median()), plane_dev_max=dev,
                t_target=t_1 - t_0, t_init=t_2 - t_1, t_refine=t_3 - t_2, t_belief=t_4 - t_3,
                t_round=t_4 - t_0,
                **({} if fw.spheres is None else dict(obs_viol_ref=obs_viol_ref, obs_fallback=obs_fallback))))
        start = seg[-1].detach().to(device)
        print(f'    [{name}] round {r}: kappa={kap:.3f}  path_len={path_length(seg) / S_UNIT:.2f}  '
              f'n_obs={belief.n_obs}  surf_dev={dev:.1e}', flush=True)
    return segments, phis


# ===========================================================================
# Metrics against the ground truth (lit points)
# ===========================================================================

class EvaluatorFigure(mp.Evaluator3D):
    """Per-figure metrics: the columns of `mission_plane3d.Evaluator3D` on the lit points of the
    figure (distances 3D world -> plane units, ergodic errors with the 3D cube metric)."""

    def __init__(self, fw, ee, device, spheres=None):
        self.fw, self.ee, self.s, self.plane, self.obst = fw, ee, S_UNIT, None, spheres
        self.truth = torch.as_tensor(fw.fig.w[fw.lit_idx], dtype=torch.float32)
        self.cells = torch.as_tensor(fw.lit_pts_np, dtype=torch.float32)
        self.R = None
        self.w = self.truth.clamp(min=0.0)
        self.w_sum = float(self.w.sum().clamp(min=1e-12))
        self.hi = {lv: self.truth >= lv for lv in mp.HI_LEVELS}
        self._cd = ee.device
        self.cells_d = self.cells.to(self._cd)
        self.phi_k_truth = ee.coeffs(self.cells_d, self.w.to(self._cd))
        if spheres is not None:
            free = torch.as_tensor(spheres.free_mask(fw.lit_pts_np, inflated=False).astype(np.float32))
            self.w_free = self.w * free
            self.phi_k_free = ee.coeffs(self.cells_d, self.w_free.to(self._cd))

    def truth_at(self, pts):
        idx = self.fw.tree_lit.query(pts.detach().cpu().double().numpy())[1]
        return self.truth[torch.as_tensor(idx)]

    def belief(self, belief):
        mu, sd = belief.posterior_grid()
        mu, sd = mu.float().cpu(), sd.float().cpu()
        li = torch.as_tensor(self.fw.lit_idx)
        bq = mp.belief_quality(mu[li], sd[li], self.truth)
        mu_n = mu[li].clamp(min=0.0)
        mu_n = mu_n / mu_n.max().clamp(min=1e-6)
        t = self.truth
        pa, pb = mu_n / mu_n.sum().clamp(min=1e-12), t / t.sum().clamp(min=1e-12)
        ma, mb = mu_n >= mp.HI_LEVELS[0], t >= mp.HI_LEVELS[0]
        iou = float((ma & mb).sum() / (ma | mb).sum().clamp(min=1))
        return mu, sd, mu_n, dict(belief_rmse=bq['rmse'], belief_corr=bq['corr'], belief_nll=bq['nll'],
                                  belief_cov95=bq['cov95'], belief_sd_mean=bq['sd_mean'],
                                  belief_tv=float(0.5 * (pa - pb).abs().sum()), belief_iou_hi=iou)

    def round_metrics(self, driven, seg, earlier, belief, diag):
        ee = self.ee
        sc = ee.score(driven.to(ee.device), self.phi_k_truth)
        mu, sd, mu_n, bm = self.belief(belief)
        row = dict(E_truth=sc['E_ergodic_total'], E_truth_explore=sc['E_ergodic_explore'],
                   E_truth_exploit=sc['E_ergodic_exploit'],
                   E_belief=ee.score(driven.to(ee.device), ee.coeffs(self.cells_d, mu_n.to(self._cd)))['E_ergodic_total'],
                   path_len=path_length(driven) / self.s, seg_len=path_length(seg) / self.s,
                   n_obs=int(belief.n_obs), **bm, **self.coverage(driven),
                   **self.path_stats(driven), **self.path_stats(seg, 'seg_'),
                   seg_smooth=self.smoothness(seg), seg_curv=self.turning_per_length(seg),
                   revisit_frac=(float((torch.cdist(seg, earlier).min(dim=1).values / self.s
                                        <= mp.REVISIT_RADIUS).float().mean()) if earlier is not None else 0.0))
        if self.obst is not None:
            whole, part = fo.path_stats(driven.cpu(), self.obst), fo.path_stats(seg.cpu(), self.obst)
            d = self.dist_to(driven)
            row.update(obs_pen_max=whole['pen_max'], obs_in_frac=whole['in_frac'],
                       seg_obs_pen_max=part['pen_max'], seg_obs_len_in_frac=part['len_in_frac'],
                       E_truth_free=ee.score(driven.to(ee.device), self.phi_k_free)['E_ergodic_total'],
                       swept06_free=float(((d <= 0.06).float() * self.w_free).sum()
                                          / self.w_free.sum().clamp(min=1e-12)))
        row.update(diag)
        return row, mu, sd
