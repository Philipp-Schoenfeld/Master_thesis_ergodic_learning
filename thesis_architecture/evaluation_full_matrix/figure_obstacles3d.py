r"""
figure_obstacles3d.py
=====================
Obstacles on an arbitrary 3D figure for the surface comparison with obstacles
(`run_exploration_comparison_3d_figures.py --obstacles fps6`): six SPHERES whose centres lie on the
lit surface, radius 0.08 plus a 0.01 clearance margin in plane units (x `S_UNIT` in world units, the
same sizes as the 2D benchmark and the plane benchmark). The cut of a sphere with the surface is the
no-go region.

Placement (`place_spheres`, deterministic, from the geometry only -- the same obstacles for every
method, variant and kernel of a figure): farthest-point sampling over the INTERIOR lit surface points
(those whose neighbourhood is entirely lit, so a sphere is not cut off by the edge of the lit region)
with the agent's start point as the first reference point; spheres closer than `MIN_SEP` x R_eff to
each other or to the start are never chosen (fewer than six spheres on a tiny lit region).

Nothing here imports the 2D or the 3D project modules; the 3D `CompositeObstacle` of the network
guidance is built in `mission_surface3d.py`.
"""
import numpy as np
from scipy.spatial import cKDTree

S_UNIT = 0.72
DEFAULT_RADIUS = 0.08          # plane units
DEFAULT_MARGIN = 0.01          # plane units
N_SPHERES = 6
#: minimum centre distance between spheres and from the start, in units of the inflated radius
MIN_SEP = 3.0
#: interior test of a candidate centre: at least `share` of the median number of lit samples must lie
#: within `neighbourhood` x R_eff (a centre closer than ~ that radius to the edge of the lit region
#: has a rim that runs off the lit surface or leaves no passage between the sphere and the edge: the
#: levels keep the centre ~1.45-1.8 R_eff from the edge). Stricter levels first; on a narrow figure
#: fewer than six spheres fit (never weaker levels: a sphere must not block the figure).
INTERIOR_LEVELS = ((2.0, 0.97), (1.75, 0.95), (1.5, 0.95))


class Spheres:
    """Equal spheres: centres (M, 3) world, physical `radius`, clearance `margin` (world units)."""

    def __init__(self, centers, radius, margin):
        self.centers = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
        self.radius, self.margin = float(radius), float(margin)

    @property
    def r_eff(self):
        return self.radius + self.margin

    def __len__(self):
        return len(self.centers)

    def meta(self):
        return dict(centers=[list(map(float, c)) for c in self.centers], radius=self.radius,
                    margin=self.margin)

    @classmethod
    def from_meta(cls, m):
        return cls(m['centers'], m['radius'], m['margin'])

    def depth(self, P, inflated=False):
        """(n, 3) world points -> (n,) depth inside the deepest sphere (world units, 0 outside)."""
        P = np.asarray(P, dtype=np.float64)
        d = np.linalg.norm(P[:, None, :] - self.centers[None], axis=-1)
        return np.clip((self.r_eff if inflated else self.radius) - d, 0.0, None).max(axis=1)

    def contains(self, P, inflated=True):
        return self.depth(P, inflated) > 0.0

    def free_mask(self, P, inflated=True):
        return ~self.contains(P, inflated)


def make_spheres(radius=DEFAULT_RADIUS, margin=DEFAULT_MARGIN, centers=None):
    """Spheres with sizes given in plane units (stored in world units)."""
    return Spheres(centers if centers is not None else np.zeros((0, 3)), radius * S_UNIT, margin * S_UNIT)


def place_spheres(lit_pts, start, n=N_SPHERES, radius=DEFAULT_RADIUS, margin=DEFAULT_MARGIN):
    """-> `Spheres` of up to `n` spheres on the lit surface samples `lit_pts` (L, 3) (see module doc)."""
    sph = make_spheres(radius, margin)
    r_eff = sph.r_eff
    pts = np.asarray(lit_pts, dtype=np.float64)
    tree = cKDTree(pts)
    start = np.asarray(start, dtype=np.float64)
    best = []
    for neighbourhood, share in INTERIOR_LEVELS:
        counts = np.array(tree.query_ball_point(pts, neighbourhood * r_eff, return_length=True))
        cand = pts[counts >= share * np.median(counts)]
        if len(cand) == 0:
            continue
        chosen = []
        d = np.linalg.norm(cand - start, axis=1)
        for _ in range(n):
            ok = d >= MIN_SEP * r_eff
            if not ok.any():
                break
            i = int(np.argmax(np.where(ok, d, -1.0)))
            chosen.append(cand[i])
            d = np.minimum(d, np.linalg.norm(cand - cand[i], axis=1))
        if len(chosen) > len(best):
            best = chosen
        if len(best) >= n:
            break
    sph.centers = np.array(best).reshape(-1, 3)
    return sph


def path_stats(pts, sph, step=0.002):
    """Violation statistics of a driven path (n, 3) against the PHYSICAL spheres, lengths in plane
    units: deepest penetration, share of the points inside, share of the path LENGTH inside
    (dense check on the segments)."""
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 2:
        pen = sph.depth(p)
        return dict(pen_max=float(pen.max()) / S_UNIT, in_frac=float((pen > 0).mean()), len_in_frac=0.0)
    dense = densify(p, step * S_UNIT)
    pen = sph.depth(dense)
    seg = np.linalg.norm(np.diff(dense, axis=0), axis=-1)
    inside = (pen[1:] > 0) | (pen[:-1] > 0)
    return dict(pen_max=float(pen.max()) / S_UNIT, in_frac=float((sph.depth(p) > 0).mean()),
                len_in_frac=float(seg[inside].sum() / max(seg.sum(), 1e-12)))


def densify(p, step):
    """Polyline (n, 3) with extra points so no segment is longer than `step`."""
    p = np.asarray(p, dtype=np.float64)
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + np.linspace(0.0, 1.0, k + 1)[1:, None] * (b - a))
    return np.concatenate(out, axis=0)
