"""Pick the stress shapes on which the learned initialisation wins most clearly (showcase set).

Reads the final-round metrics of a stress-test mission run (run_exploration_comparison.py on
stress_shapes/stress_shapes.db, `extended/metrics_all.csv`), scores every shape by

    advantage = (lowest final ergodic error vs. GT of any non-network method) / (error of --net)

(both averaged over the variants of that run) and writes the `--n` shapes with the largest advantage
into a new truth DB with the same schema as stress_shapes.db (split 'stress'), together with a CSV
of the selection and a preview figure.

This is a DELIBERATE selection on observed results (winner's curse): the showcase run on this DB
uses new seeds (the seed depends on the shape index in the DB), but the shapes themselves are
chosen because the network did well on them. Label every figure made from it accordingly.

Usage:
  python select_showcase_shapes.py                       # 25 shapes, unet630, stress run L = 4.0
  python select_showcase_shapes.py --n 25 --net unet630 \
      --metrics_csv plots/exploration_comparison_stress_L40/extended/metrics_all.csv \
      --out stress_shapes/showcase_25.db
"""
import argparse
import csv
import os
import sqlite3

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
NETS = ('unet630', 'dit630', 'old500', 'unet0', 'unet1890', 'lm1300', 'selfsup')


def advantage_table(metrics_csv, net, kernel='rbf'):
    """-> list of dicts (shape, net_E, best_E, best_method, advantage), largest advantage first."""
    rows = list(csv.DictReader(open(metrics_csv, newline='', encoding='utf-8')))
    last = max(int(r['round']) for r in rows)
    acc = {}
    for r in rows:
        if int(r['round']) != last or r['kernel'] != kernel:
            continue
        acc.setdefault((r['shape'], r['method']), []).append(float(r['E_truth']))
    shapes = sorted({s for s, _ in acc})
    out = []
    for s in shapes:
        if (s, net) not in acc:
            continue
        net_e = float(np.mean(acc[(s, net)]))
        comp = {m: float(np.mean(v)) for (sh, m), v in acc.items() if sh == s and m not in NETS}
        best = min(comp, key=comp.get)
        out.append(dict(shape=s, net_E=net_e, best_E=comp[best], best_method=best,
                        advantage=comp[best] / net_e))
    return sorted(out, key=lambda d: -d['advantage'])


def copy_shapes(src_db, names, out_db):
    """Copy the rows of `names` from a stress truth DB into a new DB with the same schema."""
    os.makedirs(os.path.dirname(os.path.abspath(out_db)), exist_ok=True)
    if os.path.exists(out_db):
        os.remove(out_db)
    src = sqlite3.connect(f'file:{src_db}?mode=ro', uri=True)
    schema = src.execute("SELECT sql FROM sqlite_master WHERE name='ergodic_pairs'").fetchone()[0]
    cols = [c[1] for c in src.execute('PRAGMA table_info(ergodic_pairs)') if c[1] != 'id']
    rows = {r[0]: r for r in src.execute(f"SELECT {', '.join(cols)} FROM ergodic_pairs")}
    src.close()
    dst = sqlite3.connect(out_db)
    dst.execute(schema)
    for n in names:
        dst.execute(f"INSERT INTO ergodic_pairs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                    rows[n])
    dst.commit()
    dst.close()


def preview(sel, truth_db, path, res=96):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sample_annealed_mission import white_inferno
    from stress_shapes import START, island_grids, load_meta
    meta = load_meta(truth_db)
    cmap = white_inferno()
    n = len(sel)
    ncol = 5
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.45 * nrow), facecolor='white')
    for ax in np.atleast_1d(axes).flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color('#ccc')
    for ax, s in zip(np.atleast_1d(axes).flat, sel):
        m = meta[s['shape']]
        dens = island_grids(m['shape_def'], m['islands'], res).sum(0)
        ax.imshow(dens / dens.max(), origin='lower', extent=(0, 1, 0, 1), cmap=cmap, alpha=0.9)
        ax.plot(*START, marker='o', color='#1565C0', ms=4)
        ax.set_title(f"{s['shape'].replace('stress_', '')}\n×{s['advantage']:.2f} vs. {s['best_method']}",
                     fontsize=7.5, color='#1A1A2E')
    for ax in np.atleast_1d(axes).flat[n:]:
        ax.axis('off')
    fig.suptitle('Showcase shapes: largest advantage of the learned initialisation in the stress test\n'
                 '(×: best non-network final ergodic error / network error; blue dot = start)',
                 fontsize=10, color='#1A1A2E')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120, facecolor='white')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--metrics_csv', default=os.path.join(
        _here, 'plots', 'exploration_comparison_stress_L40', 'extended', 'metrics_all.csv'))
    p.add_argument('--truth_db', default=os.path.join(_here, 'stress_shapes', 'stress_shapes.db'))
    p.add_argument('--net', default='unet630', help='Network whose advantage is maximised.')
    p.add_argument('--n', type=int, default=25)
    p.add_argument('--out', default=None, help='Default: stress_shapes/showcase_<n>.db')
    a = p.parse_args()
    out = a.out or os.path.join(_here, 'stress_shapes', f'showcase_{a.n}.db')
    tab = advantage_table(a.metrics_csv, a.net)
    sel = tab[:a.n]
    # DB order: family, then name (readable plots; the seed of a run depends on this index)
    names = sorted((s['shape'] for s in sel), key=lambda x: (x.split('_')[1], x))
    copy_shapes(a.truth_db, names, out)
    stem = os.path.splitext(out)[0]
    with open(stem + '_selection.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['rank', 'shape', 'family', 'net', 'net_E', 'best_other_method', 'best_other_E', 'advantage'])
        for i, s in enumerate(sel):
            w.writerow([i + 1, s['shape'], s['shape'].split('_')[1], a.net, f"{s['net_E']:.5f}",
                        s['best_method'], f"{s['best_E']:.5f}", f"{s['advantage']:.4f}"])
    preview(sel, a.truth_db, stem + '_preview.png')
    fams = {}
    for s in sel:
        fams[s['shape'].split('_')[1]] = fams.get(s['shape'].split('_')[1], 0) + 1
    print(f'{len(sel)} of {len(tab)} shapes -> {out}')
    print(f'advantage range x{sel[-1]["advantage"]:.2f} .. x{sel[0]["advantage"]:.2f}, families {fams}')
    print(f'-> {stem}_selection.csv, {stem}_preview.png')


if __name__ == '__main__':
    main()
