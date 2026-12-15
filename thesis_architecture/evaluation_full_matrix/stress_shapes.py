#!/usr/bin/env python3
r"""
stress_shapes.py
================
Systematic stress-test target densities for the 2D comparison (`run_exploration_comparison.py
--truth_db stress_shapes/stress_shapes.db --split stress`). Every family isolates one failure mode
that the literature reports for continuous ergodic trajectory optimisation (initialisation
sensitivity, local minima of the spectral objective): distant target regions that a badly
initialised trajectory is not attracted to (Ayvali et al., IROS 2017), imbalanced objectives whose
basins the optimiser does not leave (Hughes et al., ICRA 2025), plus the geometric extremes
(very thin, disconnected, multi-scale targets) that stress a K=10 spectral representation.

Each family has one difficulty axis with three levels and `--n_seeds` random instances per level;
all instances are unseen by the networks and by the screening (fresh random generators).

  islands     k equal compact blobs (sigma 0.035), pairwise >= 0.20 apart, >= 0.15 from the
              start                                                    level: k = 2 / 4 / 8
  far         one compact patch (3 small blobs) at distance d from the start (0.5, 0.5)
                                                                      level: d = 0.15 / 0.30 / 0.45
  imbalance   one main blob (sigma 0.08) + 3 far satellites of the SAME peak height but mass
              ratio rho each (sigma_sat = 0.08 sqrt(rho)) -- small but equally dense spots
                                                                      level: rho = 0.3 / 0.1 / 0.03
  thin        one open polyline (5 vertices, length 1.4-2.2), the same skeleton per seed at
              three widths                                            level: sigma = 0.04 / 0.02 / 0.012
  strokes     n short disconnected strokes (length 0.12-0.22, sigma 0.015), centres >= 0.18 apart
                                                                      level: n = 3 / 6 / 10
  rings       a (slightly elliptic) ring around the start, i.e. the agent starts in an empty
              hole, sigma 0.02                                         level: r = 0.15 / 0.28 / 0.40
  multiscale  one broad blob (sigma 0.10) + one thin closed loop (sigma 0.015) far from it; the
              loop holds the mass fraction f                           level: f = 0.5 / 0.25 / 0.1

All densities are isotropic Gaussian mixtures in the `shape_library` format (means / covs /
weights); lines are chains of small Gaussians (spacing 0.6 sigma). The DB also stores, per shape,
the "islands" (groups of mixture components that form one connected target region) for the
per-island coverage metrics of the analysis.

    python stress_shapes.py                     # 7 families x 3 levels x 6 seeds = 126 shapes
    python stress_shapes.py --n_seeds 4 --preview_only

Opt-in second set `--set groups` (2026-12-07, target-group study, see `analyze_target_groups.py`): two
families for the target types the first set does not cover, written to their own DB
(`stress_shapes/stress_groups.db`); the default set and its DB are unchanged.

  letters     one large-area bold glyph (A, B, R, S, G, M, W, K, 8, 4; one per seed), centred near the
              start, the SAME glyph at three sizes (longer side of the glyph), stroke blur scaled with the
              size so only the extent changes                         level: s = 0.30 / 0.55 / 0.80
  cracks      a sharp-edged crack (open polyline, 3 kinks of 40-110 deg, length 1.0-1.4, sigma 0.015)
              with b side branches (2 segments each, 0.15-0.30 long, branching off at 35-75 deg);
              nested across levels (level b uses the first b branches of the seed)
                                                                      level: b = 0 / 2 / 5

    python stress_shapes.py --set groups        # 2 families x 3 levels x 6 seeds = 36 shapes
"""
import argparse
import json
import math
import os
import sqlite3

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
START = np.array([0.5, 0.5])
MARGIN = 0.08
SPLIT = 'stress'

#: family -> (level name, level values, level label format)
FAMILIES = {
    'islands': ('k', (2, 4, 8), '{:d} islands'),
    'far': ('d', (0.15, 0.30, 0.45), 'distance {:.2f}'),
    'imbalance': ('rho', (0.3, 0.1, 0.03), 'mass ratio {:g}'),
    'thin': ('sigma', (0.04, 0.02, 0.012), 'width sigma {:g}'),
    'strokes': ('n', (3, 6, 10), '{:d} strokes'),
    'rings': ('r', (0.15, 0.28, 0.40), 'radius {:.2f}'),
    'multiscale': ('f', (0.5, 0.25, 0.1), 'line mass {:g}'),
}

#: opt-in second set (`--set groups`): target types missing above (large-area glyphs, branched cracks)
GROUP_FAMILIES = {
    'letters': ('s', (0.30, 0.55, 0.80), 'glyph size {:.2f}'),
    'cracks': ('b', (0, 2, 5), '{:d} branches'),
}
#: every family known to the analysis scripts (default set first, order = plot order)
ALL_FAMILIES = {**FAMILIES, **GROUP_FAMILIES}
SETS = {'stress': (FAMILIES, 50_000, 'stress_shapes.db'), 'groups': (GROUP_FAMILIES, 60_000, 'stress_groups.db')}
GLYPHS = ('A', 'B', 'R', 'S', 'G', 'M', 'W', 'K', '8', '4')


class Mixture:
    """Collects isotropic Gaussian components grouped into islands."""

    def __init__(self):
        self.means, self.sigmas, self.weights, self.islands = [], [], [], []

    def island(self, comps):
        """comps: list of (mean (2,), sigma, mass) forming one connected target region."""
        idx = []
        for m, s, w in comps:
            idx.append(len(self.means))
            self.means.append([float(m[0]), float(m[1])])
            self.sigmas.append(float(s))
            self.weights.append(float(w))
        self.islands.append(idx)

    def shape_def(self):
        return {'means': self.means, 'covs': [[[s * s, 0.0], [0.0, s * s]] for s in self.sigmas],
                'weights': self.weights}


def chain(pts, sigma, mass, spacing=0.6):
    """Gaussians along a polyline `pts` (m, 2), uniform mass per length -> list of components."""
    pts = np.asarray(pts, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    n = max(2, int(math.ceil(total / (spacing * sigma))) + 1)
    s = np.linspace(0.0, total, n)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out = []
    for si in s:
        j = min(int(np.searchsorted(cum, si, side='right')) - 1, len(seg) - 1)
        t = (si - cum[j]) / max(seg[j], 1e-12)
        out.append((pts[j] + t * (pts[j + 1] - pts[j]), sigma, mass / n))
    return out


def inside(p, m=MARGIN):
    p = np.asarray(p)
    return bool(np.all(p >= m) and np.all(p <= 1.0 - m))


def spread_points(rng, k, min_dist, min_start=0.0, lo=MARGIN, hi=1.0 - MARGIN, tries=20000):
    pts = []
    for _ in range(tries):
        p = rng.uniform(lo, hi, size=2)
        if np.linalg.norm(p - START) < min_start:
            continue
        if all(np.linalg.norm(p - q) >= min_dist for q in pts):
            pts.append(p)
            if len(pts) == k:
                return np.array(pts)
    raise RuntimeError(f'could not place {k} points with min distance {min_dist}')


def make_islands(rng, k):
    mix = Mixture()
    for c in spread_points(rng, k, 0.20, min_start=0.15):
        mix.island([(c, 0.035, 1.0)])
    return mix


def make_far(rng, d):
    for _ in range(10000):
        ang = rng.uniform(0, 2 * np.pi)
        c = START + d * np.array([np.cos(ang), np.sin(ang)])
        if inside(c, 0.12):
            break
    else:
        raise RuntimeError(f'no direction for distance {d}')
    offs = rng.normal(0.0, 0.03, size=(3, 2))
    mix = Mixture()
    mix.island([(c + o, 0.03, 1.0) for o in offs])
    return mix


def make_imbalance(rng, rho, sigma_main=0.08):
    mix = Mixture()
    main = rng.uniform(0.3, 0.7, size=2)
    mix.island([(main, sigma_main, 1.0)])
    sats = []
    for _ in range(20000):
        p = rng.uniform(MARGIN, 1 - MARGIN, size=2)
        if np.linalg.norm(p - main) >= 0.30 and all(np.linalg.norm(p - q) >= 0.20 for q in sats):
            sats.append(p)
            if len(sats) == 3:
                break
    if len(sats) < 3:
        raise RuntimeError('could not place the satellites')
    for p in sats:
        mix.island([(p, sigma_main * math.sqrt(rho), rho)])    # same peak, mass ratio rho
    return mix


def polyline_skeleton(rng, n_vert=5, len_lo=1.4, len_hi=2.2, lo=0.12, hi=0.88):
    for _ in range(20000):
        pts = rng.uniform(lo, hi, size=(n_vert, 2))
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        if len_lo <= seg.sum() <= len_hi and seg.min() > 0.15:
            return pts
    raise RuntimeError('no polyline skeleton')


def make_thin(rng, sigma, skeleton):
    mix = Mixture()
    mix.island(chain(skeleton, sigma, 1.0))
    return mix


def make_strokes(rng, n, sigma=0.015):
    mix = Mixture()
    for c in spread_points(rng, n, 0.18):
        ang = rng.uniform(0, np.pi)
        half = 0.5 * rng.uniform(0.12, 0.22) * np.array([np.cos(ang), np.sin(ang)])
        p0, p1 = np.clip(c - half, MARGIN, 1 - MARGIN), np.clip(c + half, MARGIN, 1 - MARGIN)
        mix.island(chain(np.stack([p0, p1]), sigma, 1.0))
    return mix


def ellipse(c, rx, ry, rot, n=72):
    t = np.linspace(0, 2 * np.pi, n + 1)
    p = np.stack([rx * np.cos(t), ry * np.sin(t)], axis=1)
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    return c + p @ R.T


def make_rings(rng, r, sigma=0.02):
    c = START + rng.uniform(-0.03, 0.03, size=2)
    ecc = rng.uniform(0.85, 1.0)
    pts = ellipse(c, r, r * ecc, rng.uniform(0, np.pi))
    pts = np.clip(pts, MARGIN, 1 - MARGIN)
    mix = Mixture()
    mix.island(chain(pts, sigma, 1.0))
    return mix


def make_multiscale(rng, f, sigma_blob=0.10, sigma_line=0.015):
    mix = Mixture()
    for _ in range(20000):
        b = rng.uniform(0.25, 0.75, size=2)
        lc = rng.uniform(0.2, 0.8, size=2)
        if np.linalg.norm(b - lc) >= 0.40:
            break
    rx, ry = rng.uniform(0.08, 0.14), rng.uniform(0.06, 0.12)
    loop = np.clip(ellipse(lc, rx, ry, rng.uniform(0, np.pi), n=48), MARGIN, 1 - MARGIN)
    mix.island([(b, sigma_blob, 1.0 - f)])
    mix.island(chain(loop, sigma_line, f))
    return mix


def glyph_points(char, n_points=400):
    """Interior points of a bold glyph, normalised so that its longer side spans [0, 1] (centred)."""
    import sys
    sys.path.insert(0, os.path.join(_here, '..', 'ergodic_dataset_generator'))
    from shape_rasterizer import render_text
    pts = np.asarray(render_text(char, n_points=n_points, dpi=200), dtype=np.float64)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return (pts - 0.5 * (lo + hi)) / float((hi - lo).max())


def make_letters(rng, size, glyph_pts, sigma_full=0.02):
    """One large-area glyph centred near the start; blur scaled with the size (sigma_full at size 0.8)."""
    c = START + rng.uniform(-0.04, 0.04, size=2)
    pts = np.clip(c + size * glyph_pts, MARGIN, 1 - MARGIN)
    sigma = sigma_full * size / 0.80
    mix = Mixture()
    mix.island([(p, sigma, 1.0 / len(pts)) for p in pts])          # one connected glyph = one region
    return mix


def _seg_gap(p, q, r, s, n=25):
    t = np.linspace(0, 1, n)[:, None]
    return float(np.linalg.norm((p + t * (q - p))[:, None] - (r + t * (s - r))[None], axis=-1).min())


def crack_skeleton(rng, n_branches=5, lo=0.10, hi=0.90):
    """-> (main polyline (5, 2), list of n_branches branch polylines (3, 2)). Main: 4 segments with sharp
    turns of 40-110 deg, total length 1.0-1.4, start >= 0.12 from START. Branches attach to the main crack or
    an earlier branch (20-80 % of its length), leave at 35-75 deg, one kink of 20-60 deg, length 0.15-0.30,
    and keep >= 0.06 from every segment they do not attach to."""
    def ok(q):
        return bool(np.all(q >= lo) and np.all(q <= hi))
    for _ in range(20000):
        L = rng.uniform(1.0, 1.4)
        p = rng.uniform(0.2, 0.8, size=2)
        h = rng.uniform(0, 2 * np.pi)
        pts = [p]
        for i in range(4):
            if i:
                h += rng.choice([-1, 1]) * np.deg2rad(rng.uniform(40, 110))
            pts.append(pts[-1] + L / 4 * np.array([np.cos(h), np.sin(h)]))
        P = np.asarray(pts)
        if not all(ok(q) for q in P) or np.linalg.norm(P[0] - START) < 0.12:
            continue
        if any(_seg_gap(P[i], P[i + 1], P[j], P[j + 1]) < 0.10 for i in range(4) for j in range(i + 2, 4)):
            continue
        segs = [(P[i], P[i + 1]) for i in range(4)]
        polys, branches = [P], []
        for _ in range(4000):
            if len(branches) == n_branches:
                break
            par = polys[rng.integers(len(polys))]
            sl = np.linalg.norm(np.diff(par, axis=0), axis=1)
            u = rng.uniform(0.2, 0.8) * sl.sum()
            j = min(int(np.searchsorted(np.cumsum(sl), u)), len(sl) - 1)
            d = (par[j + 1] - par[j]) / sl[j]
            a = par[j] + (u - (np.cumsum(sl)[j] - sl[j])) * d
            hb = np.arctan2(d[1], d[0]) + rng.choice([-1, 1]) * np.deg2rad(rng.uniform(35, 75))
            lb = rng.uniform(0.15, 0.30)
            b1 = a + 0.5 * lb * np.array([np.cos(hb), np.sin(hb)])
            hb += rng.choice([-1, 1]) * np.deg2rad(rng.uniform(20, 60))
            b2 = b1 + 0.5 * lb * np.array([np.cos(hb), np.sin(hb)])
            if not (ok(b1) and ok(b2)):
                continue
            # clearance to every existing segment except the one it starts on
            far_enough = all(_seg_gap(b1, b2, s0, s1) >= 0.06 for s0, s1 in segs) and all(
                _seg_gap(a + 0.3 * (b1 - a), b1, s0, s1) >= 0.06 for s0, s1 in segs
                if not (np.allclose(s0, par[j]) and np.allclose(s1, par[j + 1])))
            if not far_enough:
                continue
            B = np.stack([a, b1, b2])
            branches.append(B)
            polys.append(B)
            segs += [(a, b1), (b1, b2)]
        if len(branches) == n_branches:
            return P, branches
    raise RuntimeError('no crack skeleton')


def make_cracks(rng, b, skeleton, sigma=0.015):
    """Main crack + the first b branches, uniform mass per length, one connected region."""
    main, branches = skeleton
    comps = []
    for poly in [main] + list(branches[:b]):
        comps += chain(poly, sigma, float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()))
    mix = Mixture()
    mix.island(comps)
    return mix


def build(n_seeds, families=FAMILIES, seed_base=50_000):
    """-> list of dicts (name, family, level, value, seed, shape_def, islands)."""
    out = []
    for fi, (fam, (lvl, values, _)) in enumerate(families.items()):
        for s in range(n_seeds):
            # the skeleton / placement is drawn per seed, independent of the level, so the levels of
            # one seed differ only in the difficulty parameter where that is possible (thin, letters, cracks)
            srng = np.random.default_rng(seed_base + 1000 * fi + s)
            skel = {'thin': lambda: polyline_skeleton(srng), 'cracks': lambda: crack_skeleton(srng),
                    'letters': lambda: glyph_points(GLYPHS[s % len(GLYPHS)])}.get(fam, lambda: None)()
            for v in values:
                rng = np.random.default_rng(seed_base + 1000 * fi + 100 * values.index(v) + s)
                mix = {'islands': lambda: make_islands(rng, int(v)),
                       'far': lambda: make_far(rng, float(v)),
                       'imbalance': lambda: make_imbalance(rng, float(v)),
                       'thin': lambda: make_thin(rng, float(v), skel),
                       'strokes': lambda: make_strokes(rng, int(v)),
                       'rings': lambda: make_rings(rng, float(v)),
                       'multiscale': lambda: make_multiscale(rng, float(v)),
                       'letters': lambda: make_letters(rng, float(v), skel),
                       'cracks': lambda: make_cracks(rng, int(v), skel)}[fam]()
                tag = f'{v:d}' if isinstance(v, int) else f'{v:g}'
                out.append(dict(name=f'stress_{fam}_{lvl}{tag}_s{s}', family=fam, level=lvl, value=float(v),
                                seed=s, shape_def=mix.shape_def(), islands=mix.islands))
    return out


def write_db(shapes, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    c = sqlite3.connect(path)
    c.execute('CREATE TABLE ergodic_pairs (id INTEGER PRIMARY KEY AUTOINCREMENT, shape_name TEXT, '
              'density_params TEXT, split TEXT, family TEXT, level TEXT, level_value REAL, seed INTEGER, '
              'islands TEXT)')
    for s in shapes:
        c.execute('INSERT INTO ergodic_pairs (shape_name, density_params, split, family, level, level_value, '
                  'seed, islands) VALUES (?,?,?,?,?,?,?,?)',
                  (s['name'], json.dumps(s['shape_def']), SPLIT, s['family'], s['level'], s['value'],
                   s['seed'], json.dumps(s['islands'])))
    c.commit()
    c.close()


def load_meta(path):
    """-> {shape_name: dict(family, level, value, seed, shape_def, islands)} of a stress DB."""
    c = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    out = {}
    for name, params, fam, lvl, val, seed, isl in c.execute(
            'SELECT shape_name, density_params, family, level, level_value, seed, islands FROM ergodic_pairs'):
        out[name] = dict(family=fam, level=lvl, value=val, seed=seed, shape_def=json.loads(params),
                         islands=json.loads(isl))
    c.close()
    return out


def island_grids(shape_def, islands, res):
    """Per-island density on the [0, 1]^2 grid (indexed [y, x]), same normalisation as the full
    mixture (weights / total weight) -> (n_islands, res, res)."""
    g = np.linspace(0.0, 1.0, res)
    yy, xx = np.meshgrid(g, g, indexing='ij')
    means = np.asarray(shape_def['means'])
    var = np.asarray(shape_def['covs'])[:, 0, 0]
    w = np.asarray(shape_def['weights'], dtype=np.float64)
    w = w / w.sum()
    out = np.zeros((len(islands), res, res))
    for i, idx in enumerate(islands):
        for j in idx:
            d2 = (xx - means[j, 0]) ** 2 + (yy - means[j, 1]) ** 2
            out[i] += w[j] * np.exp(-d2 / (2 * var[j])) / (2 * np.pi * var[j])
    return out


def preview(shapes, path, res=96, families=FAMILIES):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sample_annealed_mission import white_inferno
    cmap = white_inferno()
    fams = list(families)
    n_lv = 3
    fig, axes = plt.subplots(len(fams), n_lv * 2, figsize=(2.0 * n_lv * 2, 2.1 * len(fams)), facecolor='white',
                             squeeze=False)
    for r, fam in enumerate(fams):
        lvl, values, fmt = families[fam]
        for li, v in enumerate(values):
            for si in range(2):
                ax = axes[r, 2 * li + si]
                s = next((x for x in shapes if x['family'] == fam and x['value'] == float(v) and x['seed'] == si), None)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color('#ccc')
                if s is None:
                    continue
                d = island_grids(s['shape_def'], s['islands'], res).sum(0)
                ax.imshow(d / d.max(), origin='lower', extent=(0, 1, 0, 1), cmap=cmap, alpha=0.9)
                ax.plot(*START, marker='o', color='#1565C0', ms=4)
                if si == 0:
                    ax.set_title(fmt.format(int(v) if lvl in ('k', 'n', 'b') else v), fontsize=8, color='#1A1A2E')
            if li == 0:
                axes[r, 0].set_ylabel(fam, fontsize=10, color='#1A1A2E')
    fig.suptitle('Stress-test target families (two of the random instances per level; blue dot = start)',
                 fontsize=11, color='#1A1A2E')
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(path, dpi=110, facecolor='white')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n_seeds', type=int, default=6, help='Random instances per family and level.')
    p.add_argument('--set', type=str, default='stress', choices=sorted(SETS),
                   help="Family set: 'stress' (default, the 7 original families) or 'groups' (opt-in: letters, "
                        "cracks -> stress_groups.db).")
    p.add_argument('--out', type=str, default=None, help='DB path (default: stress_shapes/<set DB>).')
    p.add_argument('--preview_only', action='store_true')
    a = p.parse_args()
    families, seed_base, db_name = SETS[a.set]
    a.out = a.out or os.path.join(_here, 'stress_shapes', db_name)
    shapes = build(a.n_seeds, families, seed_base)
    if not a.preview_only:
        write_db(shapes, a.out)
        print(f'{len(shapes)} shapes -> {a.out}')
    png = os.path.join(os.path.dirname(a.out), 'stress_shapes_preview.png' if a.set == 'stress'
                       else os.path.splitext(os.path.basename(a.out))[0] + '_preview.png')
    preview(shapes, png, families=families)
    print(f'-> {png}')


if __name__ == '__main__':
    main()
