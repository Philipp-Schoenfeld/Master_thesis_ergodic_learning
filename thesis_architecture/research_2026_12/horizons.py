"""Cumulative-distance horizons and realized length per round (plan P5, P6; spec 3a.3).

``seg_budget`` is only an upper bound, so rounds of different methods have different
realized lengths. The primary axis is therefore the cumulative distance D (including any
approach path). This module provides:

- ``polyline_length`` / ``cumulative_from_rounds``: realized length and round-end distances;
- ``budget_conformity``: per-round flag "realized length >= tol * seg_budget" (P6, tol 0.95);
- ``interp_to_horizons``: a per-round metric (known at round ends) evaluated at common
  horizons, either linearly interpolated or as "last completed round <= D" (step). Horizons
  beyond the realized distance are NaN (censored), never extrapolated;
- ``observation_mask``: which observations belong to the belief at horizon D (P6 replay:
  exactly the observations with cumulative distance <= D);
- ``spaced_points``: measurement points at fixed arc-length spacing ds, continuing across
  rounds (P5), with their cumulative distance.
"""
from __future__ import annotations

import numpy as np

__all__ = ['TABLE_HORIZONS', 'horizon_grid', 'polyline_length', 'cumulative_from_rounds',
           'budget_conformity', 'interp_to_horizons', 'observation_mask', 'spaced_points']

TABLE_HORIZONS = (10.0, 20.0, 30.0, 45.0, 60.0)


def horizon_grid(d_max: float = 60.0, step: float = 1.0) -> np.ndarray:
    """0, step, 2 step, ..., d_max (inclusive, float64)."""
    n = int(round(d_max / step))
    return np.linspace(0.0, n * step, n + 1)


def polyline_length(xy) -> float:
    xy = np.asarray(xy, dtype=np.float64)
    if xy.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def cumulative_from_rounds(round_lengths, d0: float = 0.0) -> np.ndarray:
    """Cumulative distance at the start (index 0) and at the end of every round."""
    lens = np.asarray(round_lengths, dtype=np.float64)
    if np.any(lens < 0):
        raise ValueError('negative round length')
    return d0 + np.concatenate([[0.0], np.cumsum(lens)])


def budget_conformity(round_lengths, seg_budget, tol: float = 0.95) -> dict:
    """Per-round conformity flags and the conforming fraction.

    ``seg_budget`` may be a scalar or one value per round (e.g. round 1 of lawnmower with the
    approach path added to its budget).
    """
    lens = np.asarray(round_lengths, dtype=np.float64)
    bud = np.broadcast_to(np.asarray(seg_budget, dtype=np.float64), lens.shape)
    flags = lens >= tol * bud
    return dict(conforming=flags, fraction=float(flags.mean()) if flags.size else float('nan'),
                ratio=lens / bud, n_rounds=int(lens.size))


def interp_to_horizons(cum_dist, values, horizons, mode: str = 'linear') -> np.ndarray:
    """Evaluate a metric known at cumulative distances ``cum_dist`` at ``horizons``.

    cum_dist: non-decreasing, typically ``cumulative_from_rounds`` (value at D=0 included).
    mode: 'linear' (piecewise linear between known points) or 'step' (value of the last
          known point with cum_dist <= D, i.e. the last completed round).
    Horizons outside [cum_dist[0], cum_dist[-1]] give NaN: the mission did not drive that far
    (right-censored), and nothing is extrapolated.
    """
    d = np.asarray(cum_dist, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    h = np.asarray(horizons, dtype=np.float64)
    if d.shape != v.shape or d.ndim != 1:
        raise ValueError('cum_dist and values must be 1-D arrays of equal length')
    if np.any(np.diff(d) < 0):
        raise ValueError('cum_dist must be non-decreasing')
    out = np.full(h.shape, np.nan)
    inside = (h >= d[0]) & (h <= d[-1] + 1e-12)
    if mode == 'linear':
        # np.interp needs strictly increasing x for well-defined results at ties: keep the
        # last value at duplicated distances (a zero-length round changes nothing).
        keep = np.append(np.diff(d) > 0, True)
        out[inside] = np.interp(h[inside], d[keep], v[keep])
    elif mode == 'step':
        idx = np.searchsorted(d, h[inside], side='right') - 1
        out[inside] = v[idx]
    else:
        raise ValueError(f'unknown mode {mode!r}')
    return out


def observation_mask(obs_cum_dist, horizon: float) -> np.ndarray:
    """Boolean mask of observations taken at cumulative distance <= horizon."""
    return np.asarray(obs_cum_dist, dtype=np.float64) <= horizon + 1e-12


def spaced_points(path_xy, ds: float, d_start: float, next_d: float):
    """Measurement points at fixed arc-length spacing along one round's path.

    path_xy: (T, 2) driven polyline of this round, starting at cumulative distance d_start.
    next_d:  absolute cumulative distance of the next pending measurement (carried over from
             the previous round; use ds for the very first one if the start is not measured).
    Returns (points (n, 2), cum_dist (n,), next_d_after): every point at absolute distance
    next_d + k ds that lies on this round's path.
    """
    xy = np.asarray(path_xy, dtype=np.float64)
    if ds <= 0:
        raise ValueError('ds must be positive')
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1) if xy.shape[0] > 1 else np.zeros(0)
    s = d_start + np.concatenate([[0.0], np.cumsum(seg)])
    d_end = s[-1]
    if next_d > d_end + 1e-12:
        return np.zeros((0, 2)), np.zeros(0), float(next_d)
    n = int(np.floor((d_end - next_d) / ds + 1e-9)) + 1
    targets = next_d + ds * np.arange(n)
    keep = np.append(np.diff(s) > 0, True)
    pts = np.stack([np.interp(targets, s[keep], xy[keep, 0]),
                    np.interp(targets, s[keep], xy[keep, 1])], axis=1)
    return pts, targets, float(targets[-1] + ds)
