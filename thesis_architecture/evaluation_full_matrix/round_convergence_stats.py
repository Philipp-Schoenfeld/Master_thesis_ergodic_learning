"""Convergence statistics of one solver trace (numpy only).

Shared by `replay_round_convergence.py` (computes them on the cluster) and `plot_round_breakdown.py`
(reads them, or recomputes them from the stored traces).

A trace is e(t), t = 0 .. T: the ergodic error of one SVGD candidate against the round's target density
after t iterations (e(0) = the least-squares B-spline fit of the raw candidate, T = the benchmark's
iteration budget, 500). The solver minimises ergodic error + smoothness + boundary (+ obstacle) terms with
interacting particles, so e(t) does not settle on one value: after a fast descent it keeps fluctuating
around a plateau (in the smoke test by +-10-30 %). "Converged" therefore means "has reached the plateau":

  E_plat      plateau level = median of e(t) over the last 10 % of the budget
  it_rel10    first t with |e(t) - E_plat| <= 10 % of E_plat     <- the headline number:
  it_rel5     first t with |e(t) - E_plat| <=  5 % of E_plat        "iterations until converged"
  it90 / it95 first t with |e(t) - E_plat| <= 10 % / 5 % of |e(0) - E_plat|
              (90 % / 95 % of the solver's total effect is done)
  settle10    first t after which e stays within 10 % of E_plat for good (strict; = T if it never does)
  jitter      std / median of e over the last 10 % (how much the converged solver still moves)
  drop2nd     (median of e over 45-55 % of the budget - E_plat) / E_plat: share still gained in the second
              half of the budget (> 0.1 = not converged at half the budget)
plus E_0 = e(0), E_end = e(T), E_min = min_t e(t).
"""
import numpy as np

PLATEAU_FRAC = 0.10
#: every statistic `convergence_stats` returns, in table order
STAT_KEYS = ('E_0', 'E_end', 'E_min', 'E_plat', 'it_rel10', 'it_rel5', 'it90', 'it95', 'settle10',
             'jitter', 'drop2nd')
#: the iteration counts among them
ITER_KEYS = ('it_rel10', 'it_rel5', 'it90', 'it95', 'settle10')


def first_within(e, level, tol):
    """First t with |e(t) - level| <= tol (len(e) - 1 if never)."""
    idx = np.flatnonzero(np.abs(e - level) <= tol)
    return int(idx[0]) if idx.size else len(e) - 1


def settle_iteration(e, level, tol):
    """First t such that |e(t') - level| <= tol for every t' >= t (len(e) - 1 if not even at the end)."""
    dev = np.abs(e - level)
    worst_from_t = np.maximum.accumulate(dev[::-1])[::-1]       # max_{t' >= t} dev[t']
    idx = np.flatnonzero(worst_from_t > tol)
    return 0 if idx.size == 0 else min(int(idx[-1] + 1), len(e) - 1)


def convergence_stats(trace):
    """dict of STAT_KEYS for one trace e(0..T)."""
    e = np.asarray(trace, dtype=np.float64)
    T = len(e) - 1
    tail = e[max(1, int(round((1.0 - PLATEAU_FRAC) * T))):]
    plat = float(np.median(tail))
    mid = e[int(round(0.45 * T)):int(round(0.55 * T)) + 1]
    change = abs(e[0] - plat)
    scale = max(abs(plat), 1e-12)
    return dict(
        E_0=float(e[0]), E_end=float(e[-1]), E_min=float(e.min()), E_plat=plat,
        it_rel10=first_within(e, plat, 0.10 * scale), it_rel5=first_within(e, plat, 0.05 * scale),
        it90=first_within(e, plat, 0.10 * change), it95=first_within(e, plat, 0.05 * change),
        settle10=settle_iteration(e, plat, 0.10 * scale),
        jitter=float(np.std(tail) / scale), drop2nd=float((np.median(mid) - plat) / scale))


def _selftest():
    t = np.arange(501)
    e = 1.0 + 9.0 * np.exp(-t / 20.0)                  # within 10 % of 1.0 once 9 exp(-t/20) <= 0.1
    s = convergence_stats(e)
    assert abs(s['it_rel10'] - int(np.ceil(20 * np.log(90)))) <= 1, s
    assert s['settle10'] == s['it_rel10'] and s['drop2nd'] < 1e-3, s
    noisy = e + 0.2 * np.sin(t / 3.0) * (t > 200)       # plateau with +-20 % jitter after t = 200
    sn = convergence_stats(noisy)
    assert abs(sn['it_rel10'] - s['it_rel10']) <= 10 and sn['settle10'] > 400 and sn['jitter'] > 0.1, sn
    assert convergence_stats(np.full(11, 3.0))['it_rel10'] == 0              # constant trace
    lin = np.linspace(10.0, 1.0, 501)                   # still descending at the end
    assert convergence_stats(lin)['drop2nd'] > 1.0
    up = 1.0 + 0.5 * (1 - np.exp(-t / 10.0))            # error rises (smoothing trades ergodicity)
    su = convergence_stats(up)
    assert 0 < su['it90'] < su['it95'] < 100, su
    print('round_convergence_stats: self-test ok')


if __name__ == '__main__':
    _selftest()
