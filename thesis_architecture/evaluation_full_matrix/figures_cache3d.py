r"""
figures_cache3d.py
==================
The 3D figures of the surface comparison (`run_exploration_comparison_3d_figures.py`): a held-out
dataset entry = a 2D form (`shape`) projected like a slide projector onto a triangle mesh
(`surface`) from a viewing direction (`view_id`), see `exploration_3d/figures3d.py`.

Building a figure needs the 1.4 GB projected dataset (`ergodic_dataset_3d_no_offset_200.db`, only the
2D density definition of the form is read from it), so the figures of the benchmark are built ONCE
(`python prepare_figures3d.py`, locally) and stored as small `.npz` files in `figures_cache/`
(points, normals, ground-truth density, lit mask, start, view, mesh); the runner and the cluster only
load these.

Selection (`select_entries`): the held-out split `val_beides` (new surfaces AND new forms: 12 surfaces
the networks never saw), two entries with different forms per surface, a third on the first surface,
25 figures in total (like the 25 held-out forms of the 2D benchmark). Deterministic (seeded).
"""
import json
import os
import types

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(_here, 'figures_cache')
SPLIT = 'val_beides'
MIN_HIT = 0.5          # prefer views in which at least half of the density mass hits the surface
N_POINTS = 8000


def entry_name(entry):
    """Stable, file-name safe id of a dataset entry, e.g. 'rand_gmm_10@kapsel#3'."""
    return f"{entry['shape']}@{entry['surface']}#{int(entry['view_id'])}"


def _entries_cache():
    p = os.path.join(os.path.dirname(_here), 'exploration_3d', 'cache', f'entries_{SPLIT}.json')
    with open(p) as f:
        return json.load(f)


def select_entries(n=25, seed=0, entries=None):
    """Deterministic spread over the held-out surfaces: round-robin over the surfaces (sorted), at
    each visit one more entry with a form not yet used on that surface, views with a good hit
    fraction first (random within the pool). -> list of entry dicts, length `n`."""
    entries = entries or _entries_cache()
    rng = np.random.default_rng(seed)
    pools = {}
    for e in entries:
        pools.setdefault(e['surface'], []).append(e)
    for s in pools:
        good = [e for e in pools[s] if e['hit_frac'] >= MIN_HIT] or pools[s]
        order = rng.permutation(len(good))
        pools[s] = [good[i] for i in order]
    chosen, used = [], {s: set() for s in pools}
    while len(chosen) < n and any(pools.values()):
        for s in sorted(pools):
            if len(chosen) >= n:
                break
            for k, e in enumerate(pools[s]):
                if e['shape'] not in used[s] and e['shape'] not in {c['shape'] for c in chosen}:
                    chosen.append(pools[s].pop(k))
                    used[s].add(e['shape'])
                    break
            else:
                if pools[s]:
                    chosen.append(pools[s].pop(0))
    return chosen[:n]


class FigureData:
    """What the mission code needs of a `figures3d.Figure`, loaded from the cache (no dataset DB)."""

    def __init__(self, d, entry):
        self.entry = dict(entry)
        self.name = entry_name(entry)
        self.shape, self.surface_key = entry['shape'], entry['surface']
        self.label = str(d['label'])
        self.pts = d['pts'].astype(np.float32)
        self.nrm = d['nrm'].astype(np.float32)
        self.w = d['w'].astype(np.float32)
        self.lit = d['lit'].astype(bool)
        self.start = d['start'].astype(np.float32)
        self.view = d['view'].astype(np.float64)
        self.hit_frac = float(d['hit_frac'])
        self._verts, self._faces = d['verts'], d['faces']
        # dense samples stored at build time, so nothing at run time needs trimesh: the lit side of the
        # figure (`surface3d.LitSurface`: points + outward normals) and samples of the whole mesh (checks)
        self.lit_pts = d['lit_pts'].astype(np.float64)
        self.lit_nrm = d['lit_nrm'].astype(np.float64)
        self.surf_pts = d['surf_pts'].astype(np.float64)

    @property
    def mesh(self):
        """The triangle mesh (needs trimesh; only for plotting / debugging, not for the missions)."""
        import trimesh
        return trimesh.Trimesh(vertices=self._verts, faces=self._faces, process=False)


def save_figure(fig, entry, path, lit, surf_pts):
    """`lit`: `surface3d.LitSurface(fig)` (dense lit samples, seed 123), `surf_pts`: samples of the whole mesh."""
    np.savez_compressed(
        path, lit_pts=np.asarray(lit.pts, np.float32), lit_nrm=np.asarray(lit.nrm, np.float32),
        surf_pts=np.asarray(surf_pts, np.float32), pts=fig.pts, nrm=fig.nrm, w=fig.w, lit=fig.lit, start=fig.start, view=fig.view,
        label=np.array(fig.label), hit_frac=np.array(float(entry.get('hit_frac', 0.0))),
        verts=np.asarray(fig.mesh.vertices, dtype=np.float32), faces=np.asarray(fig.mesh.faces, dtype=np.int32),
        entry=np.array(json.dumps(entry)))


def load_figure(name_or_entry, fig_dir=FIG_DIR):
    name = name_or_entry if isinstance(name_or_entry, str) else entry_name(name_or_entry)
    with np.load(os.path.join(fig_dir, name.replace('#', '_v') + '.npz')) as d:
        entry = json.loads(str(d['entry']))
        return FigureData({k: d[k] for k in d.files}, entry)


def list_figures(fig_dir=FIG_DIR):
    """Names of all cached figures, in the order of `manifest.json` (the selection order)."""
    with open(os.path.join(fig_dir, 'manifest.json')) as f:
        return json.load(f)['figures']


def make_figure_stub(pts, nrm, w, lit, start, view, mesh, name='stub', label='stub'):
    """In-memory figure for tests."""
    return types.SimpleNamespace(
        name=name, shape=name, surface_key=name, label=label, pts=np.asarray(pts, np.float32),
        nrm=np.asarray(nrm, np.float32), w=np.asarray(w, np.float32), lit=np.asarray(lit, bool),
        start=np.asarray(start, np.float32), view=np.asarray(view, np.float64), mesh=mesh, hit_frac=1.0,
        entry=dict(shape=name, surface=name, view_id=0))
