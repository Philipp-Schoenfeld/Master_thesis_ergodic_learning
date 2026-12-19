"""Belief metrics with explicit definitions (plan P7; spec 3a.5).

Conventions (fixed in the plan, do not change silently):

- Grid: the 64x64 evaluation grid on [0,1]^2 of the stored belief blobs. All functions only
  require that belief, truth and sd arrays have the same shape.
- Normalization: q = max(mu, 0) / sum(max(mu, 0)); if that mass is 0 (zero-mean GP prior
  before any observation) q = uniform. Then p = (1 - alpha) q + alpha u, alpha = 1e-3, so
  every cell is strictly positive and KL is finite. The truth is normalized the same way.
  Negative posterior means are clipped; ``negative_mass_fraction`` reports how much.
- ``belief_change`` = KL(p_t || p_{t-1}) between successive beliefs. This is a *belief
  change*, not a Bayesian information gain.
- Error to truth: Hellinger H(p_truth, p_t) = sqrt(1/2 sum (sqrt p - sqrt q)^2) in [0, 1]
  (primary), KL(p_truth || p_t), ``belief_rmse`` on the raw mu (continuity with older
  reports), and the truth mass captured by the top 30 % belief cells.
- ``uncertainty_proxy`` = sum of marginal *variances* over the grid (not the sum of standard
  deviations used by ``GPBelief.total_uncertainty``).
- ``joint_info_gain`` = 1/2 log det(I + sigma_n^-2 K_{new|old}): mutual information between
  the new observations and the field, conditional on the old observations and on the
  kernel hyperparameters passed in. For the Attentive Kernel pass the kernel of round t
  for both old and new sets (plan R1-m2), so a hyperparameter change is not counted as
  information.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ['ALPHA', 'TOP_FRAC', 'normalize_density', 'negative_mass_fraction', 'kl', 'hellinger',
           'belief_change', 'belief_rmse', 'captured_truth_mass', 'uncertainty_proxy',
           'joint_info_gain', 'gp_log_det', 'belief_row']

ALPHA = 1e-3
TOP_FRAC = 0.30


def _arr(x) -> np.ndarray:
    try:
        import torch
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().double().numpy()
    except ImportError:  # pragma: no cover
        pass
    return np.asarray(x, dtype=np.float64)


def normalize_density(mu, alpha: float = ALPHA) -> np.ndarray:
    """Clip at 0, normalize to sum 1 (uniform if no mass), mix with alpha * uniform."""
    m = np.clip(_arr(mu), 0.0, None)
    if not np.all(np.isfinite(m)):
        raise ValueError('non-finite values in density')
    u = np.full(m.shape, 1.0 / m.size)
    mass = m.sum()
    q = m / mass if mass > 0 else u
    return (1.0 - alpha) * q + alpha * u


def negative_mass_fraction(mu) -> float:
    """sum(max(-mu, 0)) / sum(|mu|): share of the belief's absolute mass that is clipped."""
    m = _arr(mu)
    tot = np.abs(m).sum()
    return float(np.clip(-m, 0.0, None).sum() / tot) if tot > 0 else 0.0


def kl(p, q) -> float:
    """KL(p || q) in nats for strictly positive, normalized arrays of equal shape."""
    p, q = _arr(p), _arr(q)
    if p.shape != q.shape:
        raise ValueError(f'shape mismatch {p.shape} vs {q.shape}')
    if np.any(p <= 0) or np.any(q <= 0):
        raise ValueError('kl expects strictly positive arrays (use normalize_density)')
    return float(np.sum(p * (np.log(p) - np.log(q))))


def hellinger(p, q) -> float:
    """Hellinger distance in [0, 1] between normalized arrays."""
    p, q = _arr(p), _arr(q)
    if p.shape != q.shape:
        raise ValueError(f'shape mismatch {p.shape} vs {q.shape}')
    return float(math.sqrt(max(0.0, 0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2))))


def belief_change(mu_t, mu_prev, alpha: float = ALPHA) -> float:
    """KL(p_t || p_{t-1}) of successive normalized beliefs (belief change, not info gain)."""
    return kl(normalize_density(mu_t, alpha), normalize_density(mu_prev, alpha))


def belief_rmse(mu, truth) -> float:
    """RMSE of the raw posterior mean against the raw truth grid (as metrics.belief_rmse)."""
    m, t = _arr(mu), _arr(truth)
    if m.shape != t.shape:
        raise ValueError(f'shape mismatch {m.shape} vs {t.shape}')
    return float(np.sqrt(np.mean((m - t) ** 2)))


def captured_truth_mass(mu, truth, top_frac: float = TOP_FRAC) -> float:
    """Normalized truth mass inside the top ``top_frac`` share of cells ranked by belief mean.

    Ties at the cut are broken by a stable sort on the flattened index (deterministic).
    """
    m, t = _arr(mu).ravel(), _arr(truth).ravel()
    if m.shape != t.shape:
        raise ValueError('shape mismatch')
    t = np.clip(t, 0.0, None)
    k = int(round(top_frac * m.size))
    order = np.argsort(-m, kind='stable')[:k]
    tot = t.sum()
    return float(t[order].sum() / tot) if tot > 0 else float('nan')


def uncertainty_proxy(sd) -> float:
    """Sum of marginal variances over the grid."""
    return float(np.sum(_arr(sd) ** 2))


def gp_log_det(kernel, X, noise: float, input_dtype=None):
    """log det(K(X, X) + noise^2 I) via Cholesky in float64. ``kernel(a, b)`` takes torch tensors
    of ``input_dtype`` (default float64; pass torch.float32 for float32 models such as the AK net)."""
    import torch
    X = torch.as_tensor(_arr(X), dtype=input_dtype or torch.float64)
    n = X.shape[0]
    if n == 0:
        return 0.0
    K = torch.as_tensor(kernel(X, X)).to(torch.float64)
    K = K + (noise ** 2) * torch.eye(n, dtype=torch.float64)
    L = torch.linalg.cholesky(K)
    return float(2.0 * torch.log(torch.diagonal(L)).sum())


def joint_info_gain(kernel, X_old, X_new, noise: float, input_dtype=None) -> float:
    """I(y_new; f | y_old) = 1/2 log det(I + noise^-2 K_{new|old}) in nats.

    Computed via the chain rule 1/2 [logdet(K_all + s^2 I) - logdet(K_old + s^2 I)]
    - n_new log s, which equals the conditional form exactly. ``kernel(a, b)`` must accept
    float64 torch tensors (e.g. ``belief._k`` after casting, or a closure over
    ``belief_module.rbf_kernel``); for AK pass the round-t kernel for both sets.
    """
    Xo, Xn = _arr(X_old).reshape(-1, 2), _arr(X_new).reshape(-1, 2)
    if Xn.shape[0] == 0:
        return 0.0
    X_all = np.concatenate([Xo, Xn], axis=0)
    return 0.5 * (gp_log_det(kernel, X_all, noise, input_dtype)
                  - gp_log_det(kernel, Xo, noise, input_dtype)) \
        - Xn.shape[0] * math.log(noise)


def belief_row(mu, sd, truth, mu_prev=None, alpha: float = ALPHA) -> dict:
    """All per-horizon/per-round belief metrics of P7 (a)-(c) as one dict."""
    p, pt = normalize_density(mu, alpha), normalize_density(truth, alpha)
    row = dict(hellinger=hellinger(pt, p), kl_truth_belief=kl(pt, p),
               belief_rmse=belief_rmse(mu, truth), captured_mass=captured_truth_mass(mu, truth),
               uncertainty_proxy=uncertainty_proxy(sd), neg_mass_frac=negative_mass_fraction(mu))
    row['belief_change'] = belief_change(mu, mu_prev, alpha) if mu_prev is not None else float('nan')
    return row
