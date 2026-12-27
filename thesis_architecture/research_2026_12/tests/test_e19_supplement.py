"""Tests for e19_supplement on synthetic tables."""
import pytest

from research_2026_12 import e19_supplement as sup
from research_2026_12.analyze_e1_stats import KERNELS

SHAPES = ['A', 'greek_upper_0'] + [f's{i}' for i in range(23)]


def test_family():
    assert [sup.family(s) for s in ('rand_gmm_complex_10', 'rand_gmm_20', 'rand_ana_poly_complex_30', 'rand_ana_poly_10',
                                    'organic_0', 'cjk_10', 'A', 'digit_5', 'a_lc', 'greek_upper_0')] == \
        ['gmm', 'gmm', 'analytic', 'analytic', 'organic', 'glyph', 'glyph', 'glyph', 'glyph', 'glyph']


def test_recheck_signs_censors_and_merges():
    ms, hs = [], []
    for k in KERNELS:
        for i, s in enumerate(SHAPES):
            for seed in range(3):
                for m in ('smc',) + sup.REFS:
                    ok = m == 'smc'
                    ms.append(dict(kernel=k, method=m, shape=s, seed=seed, rec90=ok,
                                   time90=20.0 + i if ok else float('nan')))
                    hs += [dict(kernel=k, method=m, shape=s, seed=seed, D=float(D),
                                hellinger=.5 if D == 0 else (.1 if ok else .2)) for D in range(61)]
    rows = sup.recheck(ms, hs)
    assert len(rows) == 12 and all(r['n_units'] == 24 and r['n_smc_better'] == 24 for r in rows)
    assert all(r['median_diff'] == pytest.approx(-.1) for r in rows if r['endpoint'] == 'mean_H')   # D = 0 excluded
    assert all(r['p_holm'] == pytest.approx(6 * r['p']) for r in rows)                             # equal p-values


def test_rates_exclude_contended_missions_from_time_only():
    info = [dict(kernel='rbf', shape=s, seed=0, method='smc', info_gain=10., realized_len=5., info_gain_per_m=2.,
                 t_plan=t) for s, t in (('s0', 1.0), ('s1', 99.0))]
    ms = [dict(kernel='rbf', shape=s, seed=0, method='smc', contended=c) for s, c in (('s0', False), ('s1', True))]
    sup_kernels, sup.base.KERNELS = sup.base.KERNELS, ('rbf',)
    try:
        r, = sup.rates(info, ms, ('smc',), 50)
    finally:
        sup.base.KERNELS = sup_kernels
    assert (r['n_missions'], r['n_clean'], r['t_plan_median']) == (2, 1, 1.0)
    assert r['gain_per_m_mission'] == pytest.approx(2.0)
