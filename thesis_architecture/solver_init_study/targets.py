r"""
targets.py -- target densities of the solver initialisation study
===================================================================
Every target is a `Target`: max-normalised density grid (R, R) [iy, ix] on [0, 1]^2, the start
point x0 of the agent, and -- where the target is a Gaussian mixture or otherwise has natural
regions -- a label grid `regions` (R, R) (-1 = no region) used for the per-mode analysis (W2):
time share spent in region j divided by the target mass share of region j.

Families
  canonical   sun_gmm3, blobs_75_25, ring (from `ergodic_validation.targets`, same definitions)
  new         quad4 (four equal, separated modes), gmm6 (six random modes, fixed seed)
  holdout     A, korean_5, organic_30 (density and start point x0 from ergodic_dataset_775.db)
  W2          farmode_<d>: two modes ON the "near line" x = 0.2 and a third mode at distance d to
              the right of it (all masses 1/3); x0 = (0.2, 0.1)
  W7          ring, quad4, center_gauss, cross (point / mirror symmetric, see `SYMMETRY_STARTS`)
  W4          <base>+newmode (abrupt belief update: 30 % of the mass moves into a new, far mode,
              e.g. a newly discovered crack), <base>+shift (gradual drift: every mode moves 0.08)

Synthetic targets start at Sun et al.'s tutorial start x0 = (0.1, 0.2) unless stated otherwise.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np

from .common import SUN_X0, TRUTH_RES

R_DEFAULT = TRUTH_RES          # 96
SUPPORT_REL = 0.02             # region cells must carry >= 2 % of the max density


@dataclass
class Target:
    name: str
    density: np.ndarray                    # (R, R), max 1
    x0: np.ndarray                         # (2,)
    modes: Optional[list] = None           # [(weight, mean (2,), cov (2,2)), ...] for GMMs
    regions: Optional[np.ndarray] = None   # (R, R) int labels, -1 = none
    far_region: Optional[int] = None       # W2: label of the far mode
    new_region: Optional[int] = None       # W4: label of the newly appeared mode
    family: str = ''
    meta: dict = field(default_factory=dict)

    @property
    def R(self):
        return self.density.shape[0]

    def n_regions(self):
        return 0 if self.regions is None else int(self.regions.max()) + 1


# ---------------------------------------------------------------------------------------------
# GMM helpers
# ---------------------------------------------------------------------------------------------

def _grid(R):
    xs = np.linspace(0.0, 1.0, R)
    gx, gy = np.meshgrid(xs, xs)
    return gx, gy


def gauss_grid(mean, cov, R):
    gx, gy = _grid(R)
    cov = np.asarray(cov, dtype=np.float64)
    inv = np.linalg.inv(cov)
    dx, dy = gx - mean[0], gy - mean[1]
    q = inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy
    return np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(np.linalg.det(cov)))


def gmm_components(modes, R):
    return np.stack([w * gauss_grid(m, c, R) for (w, m, c) in modes])


def gmm_target(name, modes, x0=SUN_X0, R=R_DEFAULT, family='', **kw):
    comps = gmm_components(modes, R)
    d = comps.sum(0)
    d = d / d.max()
    lab = comps.argmax(0)
    lab[d < SUPPORT_REL] = -1
    return Target(name, d, np.asarray(x0, dtype=np.float64), modes=list(modes), regions=lab,
                  family=family, **kw)


def angular_regions(density, n_sectors=8, centre=(0.5, 0.5)):
    """Label grid of `n_sectors` equal angular sectors inside the support (ring-type targets)."""
    R = density.shape[0]
    gx, gy = _grid(R)
    ang = np.mod(np.arctan2(gy - centre[1], gx - centre[0]), 2 * np.pi)
    lab = np.floor(ang / (2 * np.pi / n_sectors)).astype(int)
    lab[density < SUPPORT_REL * density.max()] = -1
    return lab


# ---------------------------------------------------------------------------------------------
# target definitions
# ---------------------------------------------------------------------------------------------

def _sun_gmm3(R):
    modes = [(0.34, (0.3, 0.5), [[0.002, 0.0], [0.0, 0.04]]),
             (0.34, (0.5, 0.5), [[0.02, -0.018], [-0.018, 0.02]]),
             (0.33, (0.7, 0.5), [[0.002, 0.0], [0.0, 0.04]])]
    return gmm_target('sun_gmm3', modes, R=R, family='canonical')


def _blobs(R):
    modes = [(0.75, (0.3, 0.5), np.eye(2) * 0.006), (0.25, (0.74, 0.5), np.eye(2) * 0.006)]
    return gmm_target('blobs_75_25', modes, R=R, family='canonical')


def _ring(R, x0=SUN_X0, name='ring'):
    gx, gy = _grid(R)
    r = np.sqrt((gx - 0.5) ** 2 + (gy - 0.5) ** 2)
    d = np.exp(-0.5 * ((r - 0.3) / 0.045) ** 2)
    d = d / d.max()
    return Target(name, d, np.asarray(x0, dtype=np.float64), regions=angular_regions(d),
                  family='canonical')


QUAD4_MEANS = ((0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7))


def _quad4(R, x0=SUN_X0, name='quad4'):
    modes = [(0.25, m, np.eye(2) * 0.004) for m in QUAD4_MEANS]
    return gmm_target(name, modes, x0=x0, R=R, family='new')


def _gmm6(R, seed=7):
    rng = np.random.default_rng(seed)
    means = []
    while len(means) < 6:
        m = rng.uniform(0.15, 0.85, 2)
        if all(np.linalg.norm(m - q) > 0.22 for q in means):
            means.append(m)
    w = rng.uniform(0.5, 1.5, 6)
    w = w / w.sum()
    modes = [(float(w[i]), tuple(means[i]), np.eye(2) * float(rng.uniform(0.002, 0.005)))
             for i in range(6)]
    return gmm_target('gmm6', modes, R=R, family='new')


def _center_gauss(R, x0=SUN_X0, name='center_gauss'):
    return gmm_target(name, [(1.0, (0.5, 0.5), np.eye(2) * 0.01)], x0=x0, R=R, family='W7')


def _cross(R, x0=SUN_X0, name='cross'):
    modes = [(0.5, (0.5, 0.5), [[0.04, 0.0], [0.0, 0.0015]]),
             (0.5, (0.5, 0.5), [[0.0015, 0.0], [0.0, 0.04]])]
    t = gmm_target(name, modes, x0=x0, R=R, family='W7')
    # the two bars overlap at the centre; use four arm regions instead of the two components
    gx, gy = _grid(R)
    lab = np.full(t.density.shape, -1)
    sup = t.density >= SUPPORT_REL
    lab[sup & (gx >= gy) & (gx >= 1 - gy)] = 0      # right arm
    lab[sup & (gx < gy) & (gx < 1 - gy)] = 1        # left arm
    lab[sup & (gy > gx) & (gy >= 1 - gx)] = 2       # top arm
    lab[sup & (gy <= gx) & (gy < 1 - gx)] = 3       # bottom arm
    t.regions = lab
    return t


FARMODE_X0 = (0.2, 0.1)
FARMODE_DISTANCES = (0.15, 0.3, 0.45, 0.6, 0.7)


def _farmode(d, R):
    modes = [(1 / 3, (0.2, 0.3), np.eye(2) * 0.0025), (1 / 3, (0.2, 0.7), np.eye(2) * 0.0025),
             (1 / 3, (0.2 + d, 0.5), np.eye(2) * 0.0025)]
    return gmm_target(f'farmode_{d:g}', modes, x0=FARMODE_X0, R=R, family='W2', far_region=2,
                      meta=dict(distance=d))


def _holdout(name, R):
    from .common import tp
    sds = tp.load_shapes([name], resolution=R)
    if not sds:
        raise KeyError(f'holdout shape {name!r} not in the DB')
    sd = sds[0]
    return Target(name, sd.density.astype(np.float64), sd.x0.astype(np.float64), family='holdout')


# ---------------------------------------------------------------------------------------------
# W4: belief updates
# ---------------------------------------------------------------------------------------------

def far_point(t: Target):
    """A point far from the existing mass, used for the abrupt 'new mode' update: the cell
    centre (on a 0.15 .. 0.85 grid) with the largest distance to any support cell."""
    R = t.R
    xs = np.linspace(0.0, 1.0, R)
    gx, gy = np.meshgrid(xs, xs)
    sup = np.stack([gx[t.density > 0.1], gy[t.density > 0.1]], 1)
    cand = np.stack(np.meshgrid(np.linspace(0.15, 0.85, 15), np.linspace(0.15, 0.85, 15)), -1).reshape(-1, 2)
    dist = np.min(np.linalg.norm(cand[:, None] - sup[None], axis=-1), axis=1)
    return cand[int(np.argmax(dist))]


def with_new_mode(t: Target, mass=0.3, sigma=0.05, name=None):
    p_old = t.density / t.density.sum()
    m = far_point(t)
    g = gauss_grid(m, np.eye(2) * sigma ** 2, t.R)
    g = g / g.sum()
    d = (1 - mass) * p_old + mass * g
    d = d / d.max()
    lab = np.full(d.shape, -1) if t.regions is None else t.regions.copy()
    new_lab = (lab.max() + 1) if lab.max() >= 0 else 0
    lab[(mass * g) > (1 - mass) * p_old] = new_lab
    lab[d < SUPPORT_REL] = -1
    return Target(name or f'{t.name}+newmode', d, t.x0.copy(), regions=lab, new_region=int(new_lab),
                  family='W4', meta=dict(base=t.name, new_mean=m.tolist(), mass=mass))


def shifted(t: Target, delta=(0.08, 0.0), name=None):
    """Gradual drift: shift the whole density by `delta` (periodic-free: cells shifted in are 0)."""
    R = t.R
    sx, sy = int(round(delta[0] * (R - 1))), int(round(delta[1] * (R - 1)))
    d = np.zeros_like(t.density)
    src = t.density[max(0, -sy):R - max(0, sy), max(0, -sx):R - max(0, sx)]
    d[max(0, sy):max(0, sy) + src.shape[0], max(0, sx):max(0, sx) + src.shape[1]] = src
    d = d / d.max()
    lab = None
    if t.regions is not None:
        lab = np.full_like(t.regions, -1)
        srcl = t.regions[max(0, -sy):R - max(0, sy), max(0, -sx):R - max(0, sx)]
        lab[max(0, sy):max(0, sy) + srcl.shape[0], max(0, sx):max(0, sx) + srcl.shape[1]] = srcl
    return Target(name or f'{t.name}+shift', d, t.x0.copy(), regions=lab, family='W4',
                  meta=dict(base=t.name, delta=list(delta)))


# ---------------------------------------------------------------------------------------------
# stress-test families (Philipp, 2026-12-02): 7 families x 3 difficulty levels (easy -> hard)
# ---------------------------------------------------------------------------------------------
# All built on a finer grid (STRESS_R = 192, cell 0.005) so that the thinnest structures (sigma
# 0.012) span several cells. Geometry is random but FIXED (own seed per family) and NESTED across
# levels where the level is a count (islands, strokes: the k-th level uses the first k objects),
# so the levels differ only in the varied quantity. Every family has region labels for the
# per-region analysis (island / stroke / band segment / ring sector / blob vs. loop / ...).

STRESS_R = 192
STRESS_FAMILIES = {
    'islands': (2, 4, 8),             # k equal compact blobs (sigma 0.035), >= 0.20 apart, >= 0.15 from x0
    'far': (0.15, 0.30, 0.45),        # one compact patch (3 small Gaussians) at distance d from x0
    'imbalance': (0.3, 0.1, 0.03),    # main blob (sigma 0.08) + 3 far satellites of equal peak height, mass rho each
    'bands': (0.04, 0.02, 0.012),     # one open polyline with 5 kinks (length 1.4-2.2), tube width sigma
    'strokes': (3, 6, 10),            # n short separated strokes (length 0.12-0.22, sigma 0.015)
    'rings': (0.15, 0.28, 0.40),      # slightly elliptic ring of radius r around x0 (agent starts in the hole)
    'multiscale': (0.5, 0.25, 0.1),   # broad blob (sigma 0.10) + thin closed loop (sigma 0.015) with mass f
}
STRESS_TARGETS = tuple(f'S_{fam}_{lvl:g}' for fam, levels in STRESS_FAMILIES.items() for lvl in levels)
STRESS_X0 = (0.1, 0.1)               # start of every family except imbalance (in the main blob) and rings (centre)
RING_SIGMA = 0.03                    # tube width of the ring (not fixed by the spec)


def _seg_dist(gx, gy, a, b):
    """Distance of every grid node to the segment a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((gx - a[0]) * ab[0] + (gy - a[1]) * ab[1]) / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.hypot(gx - (a[0] + t * ab[0]), gy - (a[1] + t * ab[1]))


def _tube(polyline, sigma, R):
    """Gaussian tube around a polyline: exp(-dist^2 / (2 sigma^2)) and the index of the nearest
    segment for every node."""
    gx, gy = _grid(R)
    P = np.asarray(polyline, float)
    D = np.stack([_seg_dist(gx, gy, P[i], P[i + 1]) for i in range(len(P) - 1)])
    return np.exp(-0.5 * (D.min(0) / sigma) ** 2), D.argmin(0)


def _seg_seg_dist(p, q, r, s):
    """Minimum distance between segments p-q and r-s (sampled, accurate enough for rejection)."""
    t = np.linspace(0, 1, 25)[:, None]
    A = p + t * (q - p)
    B = r + t * (s - r)
    return np.linalg.norm(A[:, None] - B[None], axis=-1).min()


def _islands_centres(seed=11, n=8, x0=STRESS_X0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        c = rng.uniform(0.12, 0.88, 2)
        if np.linalg.norm(c - x0) >= 0.15 and all(np.linalg.norm(c - q) >= 0.20 for q in out):
            out.append(c)
    return out


def _band_polyline(seed=21, x0=STRESS_X0):
    """Open polyline, 6 segments (5 kinks), total length in [1.4, 2.2], inside [0.1, 0.9]^2, non-adjacent
    segments >= 0.12 apart, start point >= 0.15 from x0."""
    rng = np.random.default_rng(seed)
    for _ in range(100000):
        L = rng.uniform(1.4, 2.2)
        seg = L / 6
        p = rng.uniform(0.2, 0.8, 2)
        h = rng.uniform(0, 2 * np.pi)
        pts = [p]
        ok = True
        for i in range(6):
            if i:
                h += rng.choice([-1, 1]) * rng.uniform(np.deg2rad(40), np.deg2rad(120))
            q = pts[-1] + seg * np.array([np.cos(h), np.sin(h)])
            if (q < 0.1).any() or (q > 0.9).any():
                ok = False
                break
            pts.append(q)
        if not ok or np.linalg.norm(pts[0] - x0) < 0.15:
            continue
        P = np.asarray(pts)
        if all(_seg_seg_dist(P[i], P[i + 1], P[j], P[j + 1]) >= 0.12 for i in range(6) for j in range(i + 2, 6)):
            return P
    raise RuntimeError('no band polyline found')


def _strokes(seed=31, n=10, x0=STRESS_X0):
    """n short strokes (length 0.12-0.22), pairwise >= 0.08 apart, >= 0.10 from x0, inside [0.08, 0.92]^2."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        c = rng.uniform(0.15, 0.85, 2)
        L = rng.uniform(0.12, 0.22)
        h = rng.uniform(0, np.pi)
        d = 0.5 * L * np.array([np.cos(h), np.sin(h)])
        a, b = c - d, c + d
        if (np.minimum(a, b) < 0.08).any() or (np.maximum(a, b) > 0.92).any():
            continue
        if min(np.linalg.norm(a - x0), np.linalg.norm(b - x0), np.linalg.norm(c - x0)) < 0.10:
            continue
        if all(_seg_seg_dist(a, b, p, q) >= 0.08 for p, q in out):
            out.append((a, b))
    return out


def _stress(family, level, R=STRESS_R):
    name = f'S_{family}_{level:g}'
    meta = dict(family=family, level=level, level_index=STRESS_FAMILIES[family].index(level))
    gx, gy = _grid(R)
    if family == 'islands':
        cs = _islands_centres()[:int(level)]
        modes = [(1.0 / len(cs), tuple(c), np.eye(2) * 0.035 ** 2) for c in cs]
        return gmm_target(name, modes, x0=STRESS_X0, R=R, family='stress', meta=meta)
    if family == 'far':
        c = np.asarray(STRESS_X0) + level * np.array([1.0, 1.0]) / np.sqrt(2.0)
        ang = np.deg2rad([90.0, 210.0, 330.0])
        modes = [(1 / 3, tuple(c + 0.03 * np.array([np.cos(a), np.sin(a)])), np.eye(2) * 0.02 ** 2) for a in ang]
        t = gmm_target(name, modes, x0=STRESS_X0, R=R, family='stress', meta=dict(meta, centre=c.tolist()))
        lab = np.where(t.regions >= 0, 0, -1)               # the patch is ONE target region
        t.regions = lab
        return t
    if family == 'imbalance':
        # satellites: mass rho (relative to the main blob) at EQUAL peak height -> sigma_s = 0.08 sqrt(rho)
        main, sig = (0.32, 0.32), 0.08
        sats = ((0.85, 0.20), (0.20, 0.85), (0.82, 0.82))
        ss = sig * np.sqrt(level)
        tot = 1.0 + 3 * level
        modes = [(1.0 / tot, main, np.eye(2) * sig ** 2)] + [(level / tot, s, np.eye(2) * ss ** 2) for s in sats]
        return gmm_target(name, modes, x0=(0.25, 0.25), R=R, family='stress', meta=dict(meta, sat_sigma=ss))
    if family in ('bands', 'strokes', 'rings', 'multiscale'):
        if family == 'bands':
            P = _band_polyline()
            d, seg = _tube(P, level, R)
            x0 = STRESS_X0
            lab = seg
            meta = dict(meta, polyline=P.tolist(), length=float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()))
        elif family == 'strokes':
            st = _strokes()[:int(level)]
            tubes = [_tube(np.stack([a, b]), 0.015, R)[0] for a, b in st]
            d = np.max(tubes, axis=0)
            lab = np.argmax(tubes, axis=0)
            x0 = STRESS_X0
        elif family == 'rings':
            th = np.linspace(0, 2 * np.pi, 241)
            P = 0.5 + np.stack([1.1 * level * np.cos(th), 0.9 * level * np.sin(th)], 1)
            d, _ = _tube(P, RING_SIGMA, R)
            lab = angular_regions(d)
            x0 = (0.5, 0.5)
        else:
            blob = gauss_grid((0.30, 0.33), np.eye(2) * 0.10 ** 2, R)
            th = np.linspace(0, 2 * np.pi, 241)
            r = 0.13 * (1 + 0.15 * np.sin(3 * th))
            P = np.stack([0.70 + r * np.cos(th), 0.70 + r * np.sin(th)], 1)
            loop, _ = _tube(P, 0.015, R)
            b_, l_ = (1 - level) * blob / blob.sum(), level * loop / loop.sum()
            d = b_ + l_
            lab = (l_ > b_).astype(int)
            x0 = STRESS_X0
        d = d / d.max()
        lab = np.asarray(lab, int).copy()
        lab[d < SUPPORT_REL] = -1
        return Target(name, d, np.asarray(x0, float), regions=lab, family='stress', meta=meta)
    raise KeyError(family)


def stress_name(family, level):
    return f'S_{family}_{level:g}'


# ---------------------------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------------------------

W1_TARGETS = ('sun_gmm3', 'blobs_75_25', 'quad4', 'gmm6', 'ring', 'A', 'korean_5', 'organic_30')
W2_TARGETS = tuple(f'farmode_{d:g}' for d in FARMODE_DISTANCES)
W7_TARGETS = ('ring', 'quad4', 'center_gauss', 'cross')
W4_BASES = ('sun_gmm3', 'blobs_75_25', 'A')
HOLDOUT = ('A', 'korean_5', 'organic_30')

#: start points for the symmetry experiment (W7): exact symmetry centre, on a mirror axis, on a
#: diagonal, and a generic point; every one also with small perturbations (see experiments.py)
SYMMETRY_STARTS = {'centre': (0.5, 0.5), 'axis': (0.5, 0.15), 'diagonal': (0.2, 0.2),
                   'generic': (0.13, 0.31)}


@lru_cache(maxsize=None)
def _get(name, R):
    if '+' in name:
        base, change = name.split('+', 1)
        t = _get(base, R)
        if change == 'newmode':
            return with_new_mode(t)
        if change == 'shift':
            return shifted(t)
        raise KeyError(name)
    if name == 'sun_gmm3':
        return _sun_gmm3(R)
    if name == 'blobs_75_25':
        return _blobs(R)
    if name == 'ring':
        return _ring(R)
    if name == 'quad4':
        return _quad4(R)
    if name == 'gmm6':
        return _gmm6(R)
    if name == 'center_gauss':
        return _center_gauss(R)
    if name == 'cross':
        return _cross(R)
    if name.startswith('farmode_'):
        return _farmode(float(name.split('_', 1)[1]), R)
    if name in HOLDOUT:
        return _holdout(name, R)
    if name.startswith('S_'):
        _, fam, lvl = name.split('_', 2)
        return _stress(fam, float(lvl))                   # always on the fine STRESS_R grid
    raise KeyError(f'unknown target {name!r}')


def get(name, R=R_DEFAULT, x0=None) -> Target:
    """Target by name (cached); `x0` overrides the start point (returns a copy)."""
    t = _get(name, R)
    if x0 is None:
        return t
    return Target(t.name, t.density, np.asarray(x0, dtype=np.float64), modes=t.modes, regions=t.regions,
                  far_region=t.far_region, new_region=t.new_region, family=t.family, meta=dict(t.meta))
