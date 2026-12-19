"""Statistics without pseudoreplication (plan section 5; spec 3a.8).

- The unit is the base shape. Seeds/starts are averaged *within* a shape first
  (``aggregate_units``), then tests run over shapes.
- ``paired_unit_differences``: per-unit mean of paired differences A - B (pairs matched on
  (unit, seed/start) keys; unmatched pairs raise instead of being dropped silently).
- ``cluster_bootstrap_ci``: percentile bootstrap that resamples whole clusters (shapes, or
  stress families containing several shapes), 10 000 replicates by default.
- ``wilcoxon_units``: two-sided Wilcoxon signed-rank on per-unit differences; flags n <= 10.
- ``sign_flip_test``: cluster-aware permutation alternative (random sign flips of per-cluster values).
- ``holm``: Holm step-down adjusted p-values within a family.
- ``wilson_ci``: Wilson score interval for proportions (e.g. recovered shapes).
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

__all__ = ['aggregate_units', 'paired_unit_differences', 'cluster_bootstrap_ci', 'wilcoxon_units',
           'sign_flip_test', 'holm', 'wilson_ci', 'fraction_better']


def aggregate_units(values, units, how: str = 'mean'):
    """Aggregate per unit. Returns (unit_labels in first-seen order, aggregated values)."""
    v = np.asarray(values, dtype=np.float64)
    groups: 'OrderedDict[object, list]' = OrderedDict()
    for u, x in zip(units, v):
        groups.setdefault(u, []).append(x)
    fn = {'mean': np.mean, 'median': np.median}[how]
    labels = list(groups)
    return labels, np.array([fn(groups[u]) for u in labels])


def paired_unit_differences(a: dict, b: dict, unit_of=lambda key: key[0], how: str = 'mean'):
    """a, b: dict (unit, replicate...) -> value for methods A and B.

    Returns (units, per-unit aggregated A - B). Keys must match exactly.
    """
    if set(a) != set(b):
        missing = sorted(set(a) ^ set(b), key=str)[:5]
        raise ValueError(f'unpaired keys between methods, e.g. {missing}')
    keys = sorted(a, key=str)
    diffs = [a[k] - b[k] for k in keys]
    return aggregate_units(diffs, [unit_of(k) for k in keys], how)


def cluster_bootstrap_ci(values, clusters=None, stat=np.median, n_boot: int = 10_000,
                         alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile CI of ``stat`` over unit values, resampling whole clusters.

    values: one value per unit (already aggregated over replicates).
    clusters: cluster label per unit (default: each unit is its own cluster).
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError('no values')
    cl = np.arange(v.size) if clusters is None else np.asarray(clusters)
    labels = list(OrderedDict.fromkeys(cl.tolist()))
    members = [v[cl == c] for c in labels]
    rng = np.random.default_rng(seed)
    k = len(labels)
    reps = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, k, size=k)
        reps[i] = stat(np.concatenate([members[j] for j in pick]))
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return dict(estimate=float(stat(v)), lo=float(lo), hi=float(hi), n_units=int(v.size),
                n_clusters=k, n_boot=n_boot)


def wilcoxon_units(diffs) -> dict:
    """Two-sided Wilcoxon signed-rank on per-unit differences (zeros dropped, 'wilcox')."""
    from scipy.stats import wilcoxon
    d = np.asarray(diffs, dtype=np.float64)
    nz = d[d != 0]
    out = dict(n=int(d.size), n_nonzero=int(nz.size), small_n=bool(d.size <= 10))
    if nz.size == 0:
        out.update(statistic=float('nan'), p=1.0)
        return out
    res = wilcoxon(nz, zero_method='wilcox', alternative='two-sided')
    out.update(statistic=float(res.statistic), p=float(res.pvalue))
    return out


def sign_flip_test(cluster_values, n_perm: int = 100_000, seed: int = 0) -> dict:
    """Two-sided sign-flip permutation test of mean(cluster_values) = 0.

    ``cluster_values``: one value per independent cluster (e.g. the per-base-shape mean of the
    paired differences, as returned by ``paired_unit_differences``). Passing cluster means
    weights clusters equally; pass cluster sums to weight them by size.
    Exact enumeration for <= 16 clusters, Monte Carlo (with the +1 correction) otherwise.
    """
    v = np.asarray(cluster_values, dtype=np.float64)
    obs = abs(v.mean())
    k = v.size
    if k <= 16:
        signs = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1) * 2 - 1
        stats = np.abs((signs * v).mean(axis=1))
        p = float(np.mean(stats >= obs - 1e-12))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, k))
        stats = np.abs((signs * v).mean(axis=1))
        p = float((np.sum(stats >= obs - 1e-12) + 1) / (n_perm + 1))
    return dict(mean=float(v.mean()), p=p, n_clusters=int(k))


def holm(pvalues, alpha: float = 0.05) -> dict:
    """Holm step-down adjusted p-values (monotone, capped at 1) and rejections."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    order = np.argsort(p, kind='stable')
    adj_sorted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return dict(p_adj=adj, reject=adj <= alpha)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return float('nan'), float('nan')
    ph = k / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def fraction_better(diffs, clusters=None, lower_is_better: bool = True, **kw) -> dict:
    """Share of units where A beats B (diff < 0 if lower is better), with cluster-bootstrap CI.
    Ties count as 1/2."""
    d = np.asarray(diffs, dtype=np.float64)
    score = np.where(d == 0, 0.5, (d < 0) if lower_is_better else (d > 0)).astype(np.float64)
    return cluster_bootstrap_ci(score, clusters, stat=np.mean, **kw)
