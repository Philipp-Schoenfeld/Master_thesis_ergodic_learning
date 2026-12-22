"""Paired E2.3 paths from stored cells. Run separately for the stress and obstacle panels."""
import argparse
import hashlib
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from research_2026_12 import analyze_e2_ext as ext
from research_2026_12.fingerprint import canonical_json

METHODS = ('dit630', ext.BASE)


def pairs(rows):
    """Keep the same two arms, checkpoint and pool for every display."""
    arms = [ext.select(rows, method=m, pool=16, steps=16, **ext.state('adam', 100)) for m in METHODS]
    if arms[0].keys() != arms[1].keys():
        raise ValueError('incomplete case pairs')
    return [(arms[0][k], arms[1][k]) for k in sorted(arms[0])]


def extremes(data, mode):
    """One pair at each end of the contrast range per group, with alphabetical ties."""
    groups = {}
    for a, b in data:
        group = a['layout'] if mode == 'obs' else ext.STRESS.fullmatch(a['shape'])['family']
        ratio = math.log(float(a['E_arclen']) / float(b['E_arclen']))
        # Within a tied win score show a feasibility difference before an energy difference.
        score = (ratio,)
        if mode == 'obs':
            both = ext.feasible(a) and ext.feasible(b)
            score = (-ext.win_score(a, b), int(ext.feasible(b)) - int(ext.feasible(a)), ratio if both else 0.)
        groups.setdefault(group, []).append((score, (a, b)))
    for group, part in sorted(groups.items()):
        part.sort(key=lambda item: item[1][0]['shape'])
        yield group, max(part, key=lambda x: x[0])[1], min(part, key=lambda x: x[0])[1]


def winner(folder, row):
    """Verify the CSV against the stored path before drawing it."""
    meta = {k: row[k] for k in ('shape', 'layout', 'method', 'tsvec_coupling')}
    meta.update({k: int(row[k]) for k in ('seed', 'pool', 'steps')})
    meta.update({k: float(row[k]) for k in ('start_x', 'start_y', 'tsvec_beta')})
    stem = hashlib.sha256(canonical_json(meta).encode()).hexdigest()[:24]
    cell = json.loads((folder / 'cells' / (stem + '.json')).read_bytes())
    item, = (r for r in cell if (r['stage'], r['solver'], r['iterations']) == ('S3', 'adam', 100))
    path = np.asarray(item['winner_xy'])
    if (any(item[k] != v for k, v in meta.items()) or item['winner'] != int(row['winner'])
            or any(item[k] != float(row[k]) for k in (*ext.METRICS, 'length'))
            or item['feasible'] != ext.feasible(row) or not np.isfinite(path).all()
            or path.ndim != 2 or path.shape[1] != 2):
        raise ValueError(f'path mismatch in {folder.name}/{stem}')
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['obs', 'ood'])
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--out', required=True, type=pathlib.Path)
    p.add_argument('--smoke', action='store_true', help='Only for the reduced CPU fixtures')
    args = p.parse_args(argv)
    rows = ext.load(args.runs)
    if not args.smoke:
        ext.validate_panel(args.mode, rows)
        ext.check_manifests(args.mode, args.runs, None)
    from research_2026_12 import run_prior_quality as rq
    from evaluation_full_matrix import viz
    import matplotlib.pyplot as plt
    data = pairs(rows)
    targets = dict(rq.targets('stress' if args.mode == 'ood' else 'VAL'))
    sources = {}
    for run in args.runs:
        folder = ext.RUNS / run
        cfg = json.loads((folder / 'manifest.json').read_bytes())['identity']['config']
        if cfg['smoke'] != args.smoke or cfg['obstacles'] in sources:
            raise ValueError(f'wrong mode or duplicate layout in {run}')
        for name, digest in cfg['targets'].items():
            if hashlib.sha256(targets[name].tobytes()).hexdigest() != digest:
                raise ValueError(f'density mismatch for {name}')
        sources[cfg['obstacles']] = folder, rq.layout(cfg['obstacles'])[0]
    args.out.mkdir(parents=True)
    chosen = []

    def render(ax, r):
        folder, obstacle = sources[r['layout']]
        path = winner(folder, r)
        viz.style_axes(ax)
        viz.draw_density(ax, targets[r['shape']])
        if obstacle is not None:
            obstacle.draw(ax, zorder=1.5, show_margin=False)
        viz.draw_curve(ax, path)
        ax.scatter(*path[0], s=21, c='#1A1A2E', edgecolors='white', linewidths=.7, zorder=4)
        valid = ext.feasible(r)
        label = 'valid' if valid else 'collision' if r['collision'] == 'True' else 'infeasible'
        ax.set_title(f"{r['shape']}\n{r['method']}  ·  {label}", fontsize=8,
                     color='#1A1A2E' if valid else '#A42B25')
        ax.set_xlabel(f"Arc {float(r['E_arclen']):.3g}    Param {float(r['E_param']):.3g}    L {float(r['length']):.2f}",
                      fontsize=8, color='#555')

    def save(fig, name, title):
        fig.suptitle(('CPU SMOKE  /  ' if args.smoke else '') + title + '   ·   Adam 100, N = 16',
                     fontsize=13, color='#1A1A2E')
        fig.savefig(args.out / f'{name}.png', dpi=155, facecolor='white')
        plt.close(fig)

    groups = list(extremes(data, args.mode))
    fig, axes = plt.subplots(len(groups), 4, figsize=(12, 3.25*len(groups)+.6), squeeze=False, layout='constrained')
    for line, (group, high, low) in zip(axes, groups):
        for i, (ax, r) in enumerate(zip(line, high + low)):
            render(ax, r)
            if i % 2 == 0:
                ax.set_ylabel(group.replace('_', ' '), fontsize=9, color='#555')
            chosen.append(dict(group=group, end='worst' if i < 2 else 'best', **r))
    save(fig, 'extremes', 'dit630 relative to tsp_fill   /   Worst case (left pair) and best case (right pair)')
    ext.write(args.out / 'extremes.csv', chosen)
    if args.mode == 'obs' and not args.smoke:
        for layout in ext.LAYOUTS:
            panel = [ab for ab in data if ab[0]['layout'] == layout]
            for i, method in enumerate(METHODS):
                fig, axes = plt.subplots(5, 5, figsize=(14, 16), layout='constrained')
                for ax, ab in zip(axes.flat, panel):
                    render(ax, ab[i])
                save(fig, f'{layout}_{method}', f"VAL   /   {layout.replace('_', ' ')}   /   {method}")


if __name__ == '__main__':
    main()
