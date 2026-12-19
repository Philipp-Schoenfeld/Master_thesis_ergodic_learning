"""Sustained-recovery survival endpoint with right-censoring (RQ1 primary endpoint, spec 3a.6).

Pre-registered in 02_research_plan.md section 1:

- recovery ratio r(D) = (H_0 - H(D)) / (H_0 - H_ref), H = Hellinger(truth, belief);
- recovered at D* if r(D) >= 0.90 at D* **and at every later horizon up to D_max**
  (sustained); the first hit is a secondary endpoint;
- right-censoring at D_max = 60. A mission that never drove to D_max (administrative
  censoring after 20 rounds) has missing horizons (NaN) at the end.

Decision for missing horizons (logged in decisions.md): sustained recovery requires that the
condition is *observed* up to D_max. A mission that stops early cannot prove sustainedness,
so with ``require_full_followup=True`` (primary) it counts as not recovered and is flagged
``admin_censored``; ``require_full_followup=False`` (sensitivity) accepts recovery sustained
up to the last observed horizon.

Summary statistics never average over successful runs only:

- ``rmdt_conservative`` = mean of min(D*, D_max) with every unrecovered run counted at D_max
  (the plan's formula; exact restricted mean when all censoring happens at D_max, and an
  upper bound penalizing early stops otherwise);
- ``km_curve`` / ``rmst_km``: Kaplan-Meier "not yet recovered" curve and its restricted mean
  (area up to tau), a sensitivity analysis that treats admin censoring as non-informative.
The same functions work with round indices instead of distances.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ['RecoveryResult', 'recovery_ratio', 'sustained_recovery', 'recovery_table',
           'rmdt_conservative', 'km_curve', 'rmst_km', 'recovered_fraction_curve']


def recovery_ratio(H, H0, Href):
    """r = (H0 - H) / (H0 - Href); vectorized. Raises if H0 <= Href (invalid reference)."""
    H = np.asarray(H, dtype=np.float64)
    denom = np.asarray(H0, dtype=np.float64) - np.asarray(Href, dtype=np.float64)
    if np.any(denom <= 0):
        raise ValueError('H0 must exceed Href (reference must beat the prior)')
    return (np.asarray(H0, dtype=np.float64) - H) / denom


@dataclass
class RecoveryResult:
    recovered: bool          # sustained recovery (event)
    time: float              # D* if recovered, else censoring time (d_max or last horizon)
    first_hit: float         # first horizon with r >= threshold (NaN if never)
    admin_censored: bool     # follow-up ended before d_max
    last_observed: float     # last horizon with a finite r


def sustained_recovery(horizons, r, threshold: float = 0.90, d_max: float = 60.0,
                       require_full_followup: bool = True) -> RecoveryResult:
    """Event time of sustained recovery for one mission.

    horizons: increasing grid (e.g. 0..60 step 1); r: recovery ratio at each horizon, NaN where
    the mission had not driven that far. Only horizons <= d_max are used. NaNs may only appear
    as a trailing block (a mission cannot skip a horizon); an interior NaN raises.
    """
    h = np.asarray(horizons, dtype=np.float64)
    v = np.asarray(r, dtype=np.float64)
    if h.shape != v.shape:
        raise ValueError('horizons and r must have equal shape')
    if np.any(np.diff(h) <= 0):
        raise ValueError('horizons must be strictly increasing')
    sel = h <= d_max + 1e-9
    h, v = h[sel], v[sel]
    finite = np.isfinite(v)
    if not finite.any():
        return RecoveryResult(False, float(h[0]) if h.size else 0.0, float('nan'), True, float('nan'))
    n_obs = int(np.argmin(finite)) if not finite.all() else finite.size
    if finite[n_obs:].any():
        raise ValueError('interior NaN in r: horizons must be observed contiguously from the start')
    h_obs, v_obs = h[:n_obs], v[:n_obs]
    last = float(h_obs[-1])
    admin = last < d_max - 1e-9
    above = v_obs >= threshold
    first_hit = float(h_obs[np.argmax(above)]) if above.any() else float('nan')
    # Earliest index from which all later observed horizons are above the threshold.
    if above[-1]:
        below_idx = np.flatnonzero(~above)
        start = int(below_idx[-1]) + 1 if below_idx.size else 0
        d_star = float(h_obs[start])
    else:
        d_star = float('nan')
    if np.isfinite(d_star) and (not admin or not require_full_followup):
        return RecoveryResult(True, d_star, first_hit, admin, last)
    return RecoveryResult(False, last if admin else float(d_max), first_hit, admin, last)


def recovery_table(results) -> dict:
    """Arrays (time, event, admin_censored, first_hit) from a list of RecoveryResult."""
    return dict(time=np.array([x.time for x in results], dtype=np.float64),
                event=np.array([x.recovered for x in results], dtype=bool),
                admin_censored=np.array([x.admin_censored for x in results], dtype=bool),
                first_hit=np.array([x.first_hit for x in results], dtype=np.float64))


def rmdt_conservative(times, events, tau: float = 60.0) -> float:
    """Mean of min(D*, tau) over **all** runs; unrecovered runs count with tau."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=bool)
    if t.size == 0:
        return float('nan')
    return float(np.where(e, np.minimum(t, tau), tau).mean())


def km_curve(times, events, grid=None):
    """Kaplan-Meier estimate of S(t) = P(not yet recovered at t).

    Returns (event_times, S) as step-function knots, or S evaluated on ``grid`` (right-
    continuous: S(g) includes events at time g).
    """
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=bool)
    uniq = np.unique(t[e])
    s, S = 1.0, []
    for u in uniq:
        at_risk = np.sum(t >= u)
        d = np.sum((t == u) & e)
        s *= 1.0 - d / at_risk
        S.append(s)
    S = np.asarray(S)
    if grid is None:
        return uniq, S
    g = np.asarray(grid, dtype=np.float64)
    idx = np.searchsorted(uniq, g, side='right') - 1
    return np.where(idx >= 0, S[np.clip(idx, 0, None)] if S.size else 1.0, 1.0)


def rmst_km(times, events, tau: float = 60.0) -> float:
    """Restricted mean time to recovery = integral_0^tau S(t) dt (KM, sensitivity)."""
    uniq, S = km_curve(times, events)
    knots = np.concatenate([[0.0], uniq[uniq < tau], [tau]])
    vals = np.concatenate([[1.0], S[uniq < tau]])
    return float(np.sum(np.diff(knots) * vals))


def recovered_fraction_curve(times, events, grid) -> np.ndarray:
    """Share of **all** runs with sustained recovery at or before each grid point (no KM)."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=bool)
    g = np.asarray(grid, dtype=np.float64)
    return np.array([np.mean(e & (t <= x)) for x in g])
