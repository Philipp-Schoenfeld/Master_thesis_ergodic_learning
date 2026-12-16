#!/usr/bin/env python3
r"""
prepare_figures3d.py
====================
Builds the figures of the 3D surface comparison once and stores them in `figures_cache/` (see
`figures_cache3d.py`). Needs the projected dataset DB (`3D_ergodic_learning/ergodic_dataset_3d_no_offset_200.db`,
only the density definition of each form is read), so run it where that file lives (locally); the
resulting `.npz` files (a few hundred kB each) are all the cluster needs.

    python prepare_figures3d.py                 # the 25 selected val_beides figures
    python prepare_figures3d.py --n 3 --out /tmp/figs   # a small test selection
"""
import argparse
import json
import os
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_here), 'exploration_3d'))
import paths3d                                                   # noqa: E402

paths3d.setup()
import figures3d                                                 # noqa: E402
import figures_cache3d as fc                                     # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n', type=int, default=25)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=str, default=fc.FIG_DIR)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    chosen = fc.select_entries(a.n, a.seed)
    names = []
    for e in chosen:
        name = fc.entry_name(e)
        fig = figures3d.build_figure(e, n_points=fc.N_POINTS, seed=0)
        import trimesh
        from surface3d import LitSurface
        lit = LitSurface(fig)
        surf_pts, _ = trimesh.sample.sample_surface(fig.mesh, 40000, seed=1)
        fc.save_figure(fig, e, os.path.join(a.out, name.replace('#', '_v') + '.npz'), lit, surf_pts)
        names.append(name)
        print(f'{name:48s} {fig.label:28s} lit {int(fig.lit.sum()):5d}/{len(fig.pts)}  '
              f'density mass on lit {float(fig.w[fig.lit].sum() / max(fig.w.sum(), 1e-9)):.2f}  hit_frac {e["hit_frac"]:.2f}',
              flush=True)
    with open(os.path.join(a.out, 'manifest.json'), 'w') as f:
        json.dump(dict(split=fc.SPLIT, seed=a.seed, n_points=fc.N_POINTS, figures=names,
                       entries=chosen), f, indent=1)
    print(f'{len(names)} figures in {a.out}')


if __name__ == '__main__':
    main()
