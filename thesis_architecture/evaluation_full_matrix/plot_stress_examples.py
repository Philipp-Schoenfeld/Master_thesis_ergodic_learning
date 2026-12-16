"""Example missions on the stress shapes: known target vs. active sensing, side by side.

One row per example shape (one per stress family), columns = methods under the known target
density (run_exploration_comparison --condition ground_truth, path budget 4 per round) and under
active sensing (target unknown, Attentive-Kernel belief, default benchmark). Each panel: all five
rounds of variant 0 on the ground-truth density (rounds coloured early -> late), final ergodic
error vs. GT in the title. Reads the job DBs read-only.

  python plot_stress_examples.py   -> results/stress_examples/stress_examples_known_vs_active.png
"""
import os
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import sample_annealed_mission as sam

_here = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(_here, 'plots')
KNOWN_DB = os.path.join(P, 'exploration_comparison_stress_L40', 'exploration_comparison_stress_L40.db')
ACTIVE_DBS = [os.path.join(P, f'exploration_comparison_stress_active_ak_{g}', f'exploration_comparison_stress_active_ak_{g}.db')
              for g in ('nets', 'solv')]
SHAPES = ['stress_islands_k2_s2', 'stress_imbalance_rho0.3_s5', 'stress_thin_sigma0.02_s5', 'stress_strokes_n3_s2',
          'stress_multiscale_f0.25_s3', 'stress_far_d0.3_s0', 'stress_rings_r0.28_s0']
# (setting, db list, kernel, method, column title)
COLS = [('known', [KNOWN_DB], 'rbf', 'unet630', 'U-Net λ=630'),
        ('known', [KNOWN_DB], 'rbf', 'lintsvec_full', 'Linear init + TSVEC\n(full budget)'),
        ('known', [KNOWN_DB], 'rbf', 'smc', 'Greedy ergodic step\n(SMC-like)'),
        ('active', ACTIVE_DBS, 'ak', 'unet630', 'U-Net λ=630'),
        ('active', ACTIVE_DBS, 'ak', 'lintsvec', 'Linear init + TSVEC\n(full budget)'),
        ('active', ACTIVE_DBS, 'ak', 'smc', 'Greedy ergodic step\n(SMC-like)')]
TEXT = '#1A1A2E'


def load(dbs, shape, kernel, method, variant=0):
    for path in dbs:
        c = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
        run = c.execute('SELECT id FROM runs WHERE shape=? AND kernel=? AND method=? AND variant=?',
                        (shape, kernel, method, variant)).fetchone()
        if run is None:
            c.close()
            continue
        rec = c.execute('SELECT kappa, E_truth, swept06, segment FROM rounds WHERE run_id=? ORDER BY round',
                        (run[0],)).fetchall()
        res, blob = c.execute('SELECT res, truth FROM truths WHERE shape=?', (shape,)).fetchone()
        c.close()
        truth = torch.from_numpy(np.frombuffer(blob, dtype=np.float32).reshape(res, res).copy())
        segs = [torch.from_numpy(np.frombuffer(r[3], dtype=np.float32).reshape(-1, 2).copy()) for r in rec]
        return truth, segs, [r[0] for r in rec], rec[-1][1]
    return None


def main():
    cmap = sam.white_inferno()
    fig, axes = plt.subplots(len(SHAPES), len(COLS), figsize=(2.35 * len(COLS) + 0.6, 2.45 * len(SHAPES)),
                             facecolor='white', squeeze=False)
    for i, shape in enumerate(SHAPES):
        for j, (setting, dbs, k, m, title) in enumerate(COLS):
            ax = axes[i, j]
            got = load(dbs, shape, k, m)
            if got is None:
                ax.axis('off')
                continue
            truth, segs, kappas, e = got
            sam.plot_summary(ax, truth, segs, sam.round_colors(len(segs)), kappas, cmap=cmap)
            if ax.get_legend() is not None:
                ax.get_legend().remove()
            ax.set_title(f'E = {e:.1f}', fontsize=9, color=TEXT)
            if i == 0:
                ax.set_title(f'{title}\nE = {e:.1f}', fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel(shape.replace('stress_', ''), fontsize=9, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for x, txt in ((0.27, 'KNOWN target density (coverage planning, budget 4 per round)'),
                   (0.76, 'ACTIVE SENSING (target unknown, Attentive-Kernel belief)')):
        fig.text(x, 0.955, txt, ha='center', fontsize=11.5, fontweight='bold', color=TEXT)
    fig.text(0.515, 0.94, '', ha='center')
    line = plt.Line2D([0.515, 0.515], [0.01, 0.95], transform=fig.transFigure, color='#999999', lw=1.2)
    fig.add_artist(line)
    fig.suptitle('Stress shapes: five rounds of variant 0 on the ground truth (rounds early -> late), '
                 'E = final ergodic error vs. GT', fontsize=11, color=TEXT, y=0.995)
    out = os.path.join(_here, 'results', 'stress_examples', 'stress_examples_known_vs_active.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110, facecolor='white')
    plt.close(fig)
    print('->', out)


if __name__ == '__main__':
    main()
