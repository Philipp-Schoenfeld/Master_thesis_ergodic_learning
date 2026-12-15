r"""
metrics.py -- trajectory metrics of the solver initialisation study
=====================================================================
Two metric families, deliberately reported side by side:

  erg_k10     the project's Fourier ergodic error (K = 10, w = 600). Several solvers optimise
              exactly this quantity (Fourier TO, SVGD, TSVEC, CE), so it is biased towards them.
  hellinger   solver-INDEPENDENT ergodicity measure of `ergodic_validation.ergodicity_metrics`:
              Hellinger distance between the blurred time-average histogram and the blurred
              target (finite-sample floor with i.i.d. target samples ~0.14-0.33).

`full` adds the rest of `ergodicity_metrics.evaluate` (tv_c, low_excess, coverage, spec_rel_20),
time-domain derivative statistics (velocity / acceleration / jerk RMS, total time = 1; from
`teacher_study.pipeline.derivative_stats`), path length, and the per-region analysis (W2):

  ratio_j     (time share in region j) / (target mass share of region j); 1 = ergodic,
              < 0.5 counts as a MISSED mode (catalogue criterion "Anteil der Moden unter 50 %")
  mode_min_ratio, mode_missed (count), mode_missed_frac, far_ratio (W2), new_ratio (W4)
"""
import numpy as np

from ergodic_validation import ergodicity_metrics as em

from .common import derivative_stats, erg_k10_np

MISSED_THRESHOLD = 0.5


class TargetCtx:
    """Per-target precomputation shared by all metric calls."""

    def __init__(self, target):
        self.target = target
        self.density = np.asarray(target.density, dtype=np.float64)
        self.tgt64 = em.resample_density(self.density, em.GRID)
        self.tgt64_blur = em._blur(self.tgt64, em.GRID)
        self.regions = target.regions
        if self.regions is not None:
            p = self.density / self.density.sum()
            n = int(self.regions.max()) + 1
            self.region_mass = np.array([p[self.regions == j].sum() for j in range(n)])
        else:
            self.region_mass = None

    def hellinger(self, X):
        X = np.asarray(X, dtype=np.float64).reshape(-1, X.shape[-2], 2)
        return np.array([em.hellinger(em._blur(em.visitation(x, em.GRID), em.GRID), self.tgt64_blur)
                         for x in X])

    def erg(self, X):
        return erg_k10_np(np.asarray(X).reshape(-1, X.shape[-2], 2), self.density)

    def light(self, X):
        """(N, T, 2) -> dict(erg (N,), hel (N,)) -- the convergence-trace metrics."""
        return dict(erg=self.erg(X), hel=self.hellinger(X))

    def region_ratios(self, X):
        """(N, T, 2) -> (N, n_regions) time share / mass share, or None."""
        if self.regions is None:
            return None
        R = self.density.shape[0]
        X = np.asarray(X, dtype=np.float64)
        idx = np.clip(np.rint(X * (R - 1)).astype(int), 0, R - 1)
        lab = self.regions[idx[..., 1], idx[..., 0]]                      # (N, T)
        n = len(self.region_mass)
        share = np.stack([(lab == j).mean(-1) for j in range(n)], -1)     # (N, n)
        return share / np.maximum(self.region_mass[None], 1e-12)

    def full(self, X, x0=None):
        """(N, T, 2) time-uniform curves -> dict of (N,) float arrays."""
        X = np.asarray(X, dtype=np.float64)
        m = em.evaluate(X, self.density)
        out = {'hellinger': m['hellinger'], 'erg_k10': np.asarray(m['ergodic_k10'], dtype=np.float64),
               'tv_4': m['tv_4'], 'tv_8': m['tv_8'], 'low_excess': m['low_excess'],
               'coverage': m['coverage'], 'spec_rel_20': m['spec_rel_20'], 'path_len': m['path_len']}
        ds = derivative_stats(X)
        for k in ('vel_rms', 'acc_rms', 'jerk_rms', 'acc_max', 'jerk_max', 'curv_p95'):
            out[k] = ds[k]
        out['outside'] = ((X < 0.03) | (X > 0.97)).any(-1).mean(-1)
        if x0 is not None:
            out['start_err'] = np.linalg.norm(X[:, 0] - np.asarray(x0)[None], axis=-1)
        rr = self.region_ratios(X)
        if rr is not None:
            out['mode_min_ratio'] = rr.min(-1)
            out['mode_missed'] = (rr < MISSED_THRESHOLD).sum(-1).astype(np.float64)
            out['mode_missed_frac'] = out['mode_missed'] / rr.shape[-1]
            if self.target.far_region is not None:
                out['far_ratio'] = rr[:, self.target.far_region]
            if self.target.new_region is not None:
                out['new_ratio'] = rr[:, self.target.new_region]
        return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}

    def floor(self, T=128, n=64, seed=0):
        """Finite-sample floor: metrics of i.i.d. target samples shaped like trajectories."""
        S = em.oracle_samples(self.density, n, T, seed=seed)
        return dict(hel=float(np.median(self.hellinger(S))), erg=float(np.median(self.erg(S))))


def swarm_diversity(X):
    """Mean pairwise L2 distance between the (N, T, 2) curves of one swarm (per time step,
    averaged): the diversity side of the diversity / quality trade-off of particle solvers."""
    X = np.asarray(X, dtype=np.float64)
    if len(X) < 2:
        return 0.0
    d = np.linalg.norm(X[:, None] - X[None], axis=-1).mean(-1)
    iu = np.triu_indices(len(X), 1)
    return float(d[iu].mean())


def stall_fraction(poly, step, rel=0.1):
    """Share of the steps of a feedback-controller polyline that moved less than rel * step."""
    seg = np.linalg.norm(np.diff(np.asarray(poly), axis=0), axis=1)
    return float((seg < rel * step).mean()) if len(seg) else 1.0
