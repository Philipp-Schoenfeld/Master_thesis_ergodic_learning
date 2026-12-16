#!/usr/bin/env python3
r"""
classify_round_targets.py
=========================
Which target groups does an active-sensing mission actually plan for? The target-group study
(`analyze_target_groups.py`) groups the GROUND-TRUTH shapes (G1 compact, G2 lines, G3 separated, G4 large).
In the active-sensing benchmark, however, the solver never plans for the ground truth: every round plans for
the debt-weighted UCB density of the current GP belief (`rounds.phi`). This script measures the same
geometric features on every stored round target and assigns it to a group, so that "when does a learned
initialisation help" can be asked of the targets the planner really sees.

Group assignment (fixed before any result of the round study is looked at):
  G0 diffuse    support (density >= 10 % of its maximum) covers >= AREA_DIFFUSE of the workspace. No stress
                shape comes close (largest: 0.45); the uniform round-0 target of a zero-knowledge belief has 1.0.
  G1 .. G4      a depth-3 decision tree fitted on the 162 labelled stress shapes (features of their ground
                truth, labels = the design mapping of analyze_target_groups.STRESS_GROUP). Its training and
                leave-one-family-out accuracy are written next to the rules (classifier.txt), and it is applied
                to the ground truths themselves as a check (truth_features.csv: group vs. group_pred).

Sources (local DBs, read-only; missing ones are skipped):
  stress_active      126 stress shapes x 2 variants x {rbf, ak}       (truths: stress_shapes.db)
  groups_active_*    36 group-design shapes x 2 variants, one kernel  (truths: stress_groups.db)
  val2d_*            25 validation shapes x 7 variants x {rbf, ak}    (first 2D benchmark, extra_[abc] DBs)

Output (results/round_targets/):
  round_target_features.csv   one row per (source, kernel, method, shape, variant, round): features, group,
                              entropy (normalised Shannon entropy of the target, 1 = flat), plus the
                              round's stored metrics (E_truth, E_plan, E_ref_best, seg_len, swept06)
  truth_features.csv          features + design group + predicted group of every ground truth
  classifier.txt              tree rules, accuracies, confusion matrix
  group_distribution.csv      share of each group per (source, kernel, method, round)
  fig_round_target_groups.png share of the groups per round for the host methods vs. the ground truths

    python classify_round_targets.py                                   # all local sources, SVGD methods
    python classify_round_targets.py --methods all                     # every method incl. baselines
    python classify_round_targets.py --sources stress_active --limit 200   # smoke test
"""
import argparse
import os
import sqlite3
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

import analyze_target_groups as atg   # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(_here, 'results', 'round_targets')
SHAPE_FEATURES = os.path.join(_here, 'results', 'target_groups', 'shape_features.csv')
AREA_DIFFUSE = 0.5
CLS_FEATURES = ('n_sig', 'm_out', 'extent', 'elong', 'wrap', 'area')
GROUPS = ('G0',) + atg.GROUPS
GROUP_LABEL = dict(atg.GROUP_LABEL, G0='G0 diffuse (support >= 50 %)')
GROUP_COLOR = dict(atg.GROUP_COLOR, G0='#b9bcc4')
SVGD_METHODS = ('lintsvec', 'linadam', 'unet630', 'dit630', 'old500', 'selfsup')
SOURCES = {
    'stress_active': 'plots/exploration_comparison_stress_active/exploration_comparison_stress_active.db',
    'groups_active_ak': 'plots/exploration_comparison_groups_active_ak_all/exploration_comparison_groups_active_ak_all.db',
    'groups_active_rbf': 'plots/exploration_comparison_groups_active_rbf_all/exploration_comparison_groups_active_rbf_all.db',
    'val2d_a': 'plots/exploration_comparison_extra_a/exploration_comparison_extra.db',
    'val2d_b': 'plots/exploration_comparison_extra_b/exploration_comparison_extra.db',
    'val2d_c': 'plots/exploration_comparison_extra_c/exploration_comparison_extra.db',
}
ROUND_METRICS = ('kappa', 'E_truth', 'E_plan', 'E_init_best', 'E_ref_best', 'seg_len', 'swept06')


# ===========================================================================
# Classifier
# ===========================================================================

def entropy(dens):
    """Normalised Shannon entropy of a density grid: 1 = uniform, 0 = a single cell."""
    d = np.clip(np.asarray(dens, np.float64), 0, None).ravel()
    s = d.sum()
    if s <= 0:
        return float('nan')
    p = d[d > 0] / s
    return float(-(p * np.log(p)).sum() / np.log(d.size))


class GroupClassifier:
    """G0 by the area rule, G1-G4 by a small decision tree fitted on the labelled stress shapes."""

    def __init__(self, shape_features_csv=SHAPE_FEATURES, truth_dbs=None):
        from sklearn.tree import DecisionTreeClassifier, export_text
        if os.path.isfile(shape_features_csv):
            d = pd.read_csv(shape_features_csv)
        else:
            d = atg.stress_features(truth_dbs or [os.path.join(_here, 'stress_shapes', 'stress_shapes.db'),
                                                  os.path.join(_here, 'stress_shapes', 'stress_groups.db')])
        d = d[d.group.isin(atg.GROUPS)].reset_index(drop=True)
        self.train = d
        X, y = d[list(CLS_FEATURES)].to_numpy(float), d.group.to_numpy()
        make = lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0)  # noqa: E731
        self.tree = make().fit(X, y)
        self.train_acc = float((self.tree.predict(X) == y).mean())
        # leave-one-family-out: is the rule more than a memory of the families?
        hits = []
        for fam in sorted(d.family.unique()):
            m = (d.family == fam).to_numpy()
            if m.all():
                continue
            t = make().fit(X[~m], y[~m])
            hits.append((t.predict(X[m]) == y[m]))
        self.lofo_acc = float(np.concatenate(hits).mean()) if hits else float('nan')
        self.rules = export_text(self.tree, feature_names=list(CLS_FEATURES), decimals=3)
        pred = self.tree.predict(X)
        self.confusion = pd.crosstab(pd.Series(y, name='design'), pd.Series(pred, name='predicted'))

    def predict(self, feats):
        """feats: DataFrame with the CLS_FEATURES columns -> array of group names (G0 .. G4)."""
        X = feats[list(CLS_FEATURES)].to_numpy(float)
        out = self.tree.predict(X).astype(object)
        out[feats['area'].to_numpy(float) >= AREA_DIFFUSE] = 'G0'
        return out

    def report(self):
        return (f'G0 rule: area >= {AREA_DIFFUSE}\n'
                f'tree on {len(self.train)} labelled stress shapes, features {CLS_FEATURES}\n'
                f'training accuracy {self.train_acc:.3f}, leave-one-family-out accuracy {self.lofo_acc:.3f}\n\n'
                f'{self.rules}\nconfusion (training shapes):\n{self.confusion.to_string()}\n')


# ===========================================================================
# Reading the DBs
# ===========================================================================

def open_ro(path):
    return sqlite3.connect(f'file:{os.path.abspath(path)}?mode=ro', uri=True)


def truth_rows(con, source):
    rows = []
    for shape, res, blob in con.execute('SELECT shape, res, truth FROM truths'):
        t = np.frombuffer(blob, dtype=np.float32)
        t = t.reshape(int(res), -1)
        rows.append(dict(source=source, shape=shape, **atg.features(t, atg.START), entropy=entropy(t)))
    return rows


def round_rows(con, source, methods, limit=None):
    cols = [c[1] for c in con.execute('PRAGMA table_info(rounds)')]
    metrics = [m for m in ROUND_METRICS if m in cols]
    q = ('SELECT r.kernel, r.method, r.shape, r.variant, d.round, d.start_x, d.start_y, d.phi, '
         + ', '.join(f'd.{m}' for m in metrics)
         + ' FROM rounds d JOIN runs r ON r.id = d.run_id')
    args = []
    if methods is not None:
        q += f' WHERE r.method IN ({",".join("?" * len(methods))})'
        args = list(methods)
    q += ' ORDER BY r.method, r.kernel, r.shape, r.variant, d.round'
    if limit:
        q += f' LIMIT {int(limit)}'
    rows = []
    for rec in con.execute(q, args):
        kernel, method, shape, variant, rnd, sx, sy, blob = rec[:8]
        if blob is None:
            continue
        phi = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
        phi = phi.reshape(int(np.sqrt(phi.size)), -1)
        f = atg.features(phi, (sx, sy))
        rows.append(dict(source=source, kernel=kernel, method=method, shape=shape, variant=variant, round=rnd,
                         start_x=sx, start_y=sy, **f, entropy=entropy(phi),
                         **{m: v for m, v in zip(metrics, rec[8:])}))
    return rows


def design_groups():
    """shape -> design group of the stress shapes (empty if the shape DBs are missing)."""
    out = {}
    for db in ('stress_shapes/stress_shapes.db', 'stress_shapes/stress_groups.db'):
        p = os.path.join(_here, db)
        if os.path.isfile(p):
            import stress_shapes as ss
            for name, m in ss.load_meta(p).items():
                out[name] = atg.stress_group(m['family'], m['value'])
    return out


# ===========================================================================
# Figure
# ===========================================================================

def figure(dist, truth, path, methods=('lintsvec', 'unet630')):
    """Stacked shares of the groups per round (columns: host methods; rows: source families)."""
    fams = [f for f in ('stress_active', 'groups_active', 'val2d') if (dist.family == f).any()]
    if not fams:
        return
    fig, axes = plt.subplots(len(fams), len(methods), figsize=(4.6 * len(methods), 2.9 * len(fams)),
                             squeeze=False, facecolor='white')
    for i, fam in enumerate(fams):
        tr = truth[truth.family == fam].group_pred.value_counts(normalize=True)
        for j, m in enumerate(methods):
            ax = axes[i, j]
            ax.set_facecolor('white')
            d = dist[(dist.family == fam) & (dist.method == m)]
            if d.empty:
                ax.set_axis_off()
                continue
            share = (d.groupby(['round', 'group'])['n'].sum().unstack(fill_value=0))
            share = share.div(share.sum(axis=1), axis=0)
            labels = ['truth'] + [f'round {r}' for r in share.index]
            bottom = np.zeros(len(labels))
            for g in GROUPS:
                vals = np.array([tr.get(g, 0.0)] + [share[g].get(r, 0.0) if g in share else 0.0
                                                    for r in share.index])
                ax.bar(range(len(labels)), vals, bottom=bottom, color=GROUP_COLOR[g], width=0.75,
                       edgecolor='white', linewidth=0.6)
                bottom += vals
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, fontsize=8, color=atg.MUTED)
            ax.set_ylim(0, 1)
            ax.set_title(f'{fam} - planned by {m}', fontsize=9, color=atg.TEXT)
            ax.grid(axis='y', alpha=0.2)
            for s in ax.spines.values():
                s.set_color('#ccc')
            ax.tick_params(colors=atg.MUTED, labelsize=8)
            if j == 0:
                ax.set_ylabel('share of targets', fontsize=9, color=atg.MUTED)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=GROUP_COLOR[g], label=GROUP_LABEL[g]) for g in GROUPS],
               loc='lower center', ncol=5, fontsize=8, frameon=False)
    fig.suptitle('Target groups of the planning rounds (belief targets) vs. the ground truths',
                 fontsize=11, color=atg.TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def family(source):
    """Source family: the two groups_active kernels and the three val2d DBs are one shape set each."""
    for fam in ('groups_active', 'val2d'):
        if source.startswith(fam):
            return fam
    return source


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sources', type=str, default=','.join(SOURCES),
                   help=f'Comma-separated subset of {list(SOURCES)}.')
    p.add_argument('--methods', type=str, default=','.join(SVGD_METHODS),
                   help="Comma-separated host methods whose round targets are classified, or 'all'.")
    p.add_argument('--limit', type=int, default=None, help='At most this many rounds per source (smoke test).')
    p.add_argument('--out_dir', type=str, default=OUT_DIR)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    methods = None if a.methods == 'all' else a.methods.split(',')

    clf = GroupClassifier()
    with open(os.path.join(a.out_dir, 'classifier.txt'), 'w') as f:
        f.write(clf.report())
    print(clf.report())

    rows, truths = [], []
    for src in a.sources.split(','):
        path = os.path.join(_here, SOURCES[src])
        if not os.path.isfile(path):
            print(f'  skip {src}: {SOURCES[src]} not found')
            continue
        t0 = time.time()
        con = open_ro(path)
        rr = round_rows(con, src, methods, a.limit)
        if not any(t['source'] == family(src) for t in truths):
            truths += [dict(t, source=family(src)) for t in truth_rows(con, src)]
        con.close()
        rows += rr
        print(f'  {src}: {len(rr)} round targets in {time.time() - t0:.0f}s', flush=True)
    if not rows:
        raise SystemExit('no round targets found')

    d = pd.DataFrame(rows)
    d['family'] = d.source.map(family)
    d['group'] = clf.predict(d)
    tr = pd.DataFrame(truths).drop_duplicates(['source', 'shape'])
    tr['family'] = tr.source
    tr['group_pred'] = clf.predict(tr)
    dg = design_groups()
    tr['group'] = tr['shape'].map(dg)
    d['truth_group'] = d['shape'].map(dg)
    d['truth_group_pred'] = d.set_index(['family', 'shape']).index.map(
        tr.set_index(['family', 'shape'])['group_pred'].to_dict())
    d.to_csv(os.path.join(a.out_dir, 'round_target_features.csv'), index=False)
    tr.to_csv(os.path.join(a.out_dir, 'truth_features.csv'), index=False)

    dist = (d.groupby(['family', 'kernel', 'method', 'round', 'group']).size().rename('n').reset_index())
    dist['share'] = dist.n / dist.groupby(['family', 'kernel', 'method', 'round']).n.transform('sum')
    dist.to_csv(os.path.join(a.out_dir, 'group_distribution.csv'), index=False)
    figure(dist, tr, os.path.join(a.out_dir, 'fig_round_target_groups.png'))

    with_design = tr.dropna(subset=['group'])
    if len(with_design):
        print(f'ground truths with a design group: predicted = design for '
              f'{(with_design.group == with_design.group_pred).mean():.1%} of {len(with_design)}')
    print('\nshare of the round-target groups (all kernels), per family / method / round:')
    piv = (d.groupby(['family', 'method', 'round']).group.value_counts(normalize=True)
           .unstack(fill_value=0).reindex(columns=list(GROUPS), fill_value=0))
    print(piv.round(2).to_string())
    print(f'\nwritten to {os.path.relpath(a.out_dir, _here)}/')


if __name__ == '__main__':
    main()
