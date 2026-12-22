"""Tests of the RQ2 analysis (F2a-F2c) on a synthetic panel with known effects."""
import math

import numpy as np
import pytest

from research_2026_12 import analyze_e2 as e2
from research_2026_12.stats import cluster_bootstrap_ci

SHAPES = ['A', 'greek_upper_0'] + [f's{i}' for i in range(10)]
LOG_S1 = dict(old500=1.0, dit630=0.5, unet630=1.5, tsp_fill=1.2, ray=3.0)
HIT = dict(old500=100, dit630=50, unet630=1000, tsp_fill=200, ray=500)


def _rows():
    curves, thr = [], []
    for si, shape in enumerate(SHAPES):
        for seed in range(3):
            shift = 0.1 * si + 0.03 * seed                       # shared by all arms: cancels in the pairing
            for m in LOG_S1:
                for pool in (1, 16):
                    def row(stage, solver, it, lr, jerk):
                        return dict(shape=shape, seed=str(seed), layout='none', method=m, pool=str(pool), stage=stage,
                                    solver=solver, iterations=str(it), log_ratio_E_arclen=lr + shift,
                                    log_ratio_E_param=lr + shift, jerk_constant=jerk, jerk_param=jerk,
                                    acc_constant=1.0, curvature_p95=1.0, length=3.0, start_error=0.0, boundary=0,
                                    feasible='True')
                    curves.append(row('S1', 'none', 0, LOG_S1[m], 10.0 + si))
                    for s, h in e2.HORIZON.items():
                        curves += [row('S3', s, it, 0.0, (10.0 + si) * 2) for it in (25, 100, h)]
                        for q in e2.METRICS:
                            for f in (2.0, 1.5, 1.1):
                                it = min(HIT[m], h)
                                thr.append(dict(shape=shape, seed=str(seed), layout='none', method=m, pool=str(pool),
                                                solver=s, metric=q, factor=str(f), horizon=str(h), iterations=str(it),
                                                event=str(it < h)))
    return curves, thr


def test_registered_families_recover_known_effects():
    curves, thr = _rows()
    raw, conv, smooth = e2.primary(e2.Curves(curves), thr)
    assert [len(f) for f in (raw, conv, smooth)] == [3, 9, 3]
    by = {r['a']: r for r in raw}
    assert by['dit630']['median_diff'] == pytest.approx(-0.7) and by['unet630']['median_diff'] == pytest.approx(0.3)
    assert all(r['n_units'] == 11 and r['n_pairs'] == 36 for r in raw)      # A and greek_upper_0 merged
    c = {(r['solver'], r['a']): r for r in conv}
    assert c['adam', 'dit630']['median_diff'] == -450
    assert c['adam', 'unet630']['median_diff'] == 500 and c['adam', 'unet630']['reached_a'] == 0
    assert c['sun', 'unet630']['median_diff'] == 100                        # censored at 600, not 1000
    assert all(r['factor'] == pytest.approx(2) and r['reject_holm'] for r in smooth)
    assert raw[0]['p_holm'] == pytest.approx(min(1, 3 * raw[0]['p']))


def test_exploratory_and_arm_tables():
    curves, thr = _rows()
    cur = e2.Curves(curves)
    rows = e2.exploratory(cur, thr)
    r = next(r for r in rows if r['kind'] == 'fixed_budget' and r['a'] == 'dit630' and r['b'] == 'ray')
    assert r['factor'] == pytest.approx(1) and r['share_equal'] == 1 and r['share_base_not_worse'] == 1
    arms = {(a['pool'], a['solver'], a['iterations'], a['method']): a for a in e2.arm_table(cur, thr)}
    assert arms[1, 'none', 0, 'ray']['ratio_E_arclen'] == pytest.approx(math.exp(3.0 + 0.7 + 0.03), rel=0.1)
    assert arms[16, 'sun', 600, 'dit630']['share_within_2.0_E_arclen'] < 1


def test_incomplete_or_duplicate_rows_are_rejected():
    curves, thr = _rows()
    with pytest.raises(ValueError, match='incomplete'):
        e2.Curves(curves[:-1])
    with pytest.raises(ValueError, match='duplicate'):
        e2.Curves(curves + curves[-1:])
    thr[0]['horizon'] = '500'
    with pytest.raises(ValueError, match='horizon'):
        e2.hits(thr, 1, 'E_arclen', 2.0)


def test_time_to_threshold_is_paired():
    rows, thr = [], []
    for i in range(6):
        for m, t in (('ray', 2.0), ('tsp_fill', 1.0), ('dit630', 1.5)):
            for rep in range(3):
                base = dict(shape=f's{i}', seed='0', method=m, pool='16', solver='adam', repeat=str(rep),
                            measured_seconds=str(t + i + 0.01 * rep))
                rows.append(dict(base, iterations='100'))
                thr.append(dict(base, metric='E_arclen', factor='1.5', event='True'))
    t = {(r['kind'], r['method']): r for r in e2.timing_table(rows, thr)}
    r = t['time_to_threshold', 'dit630']
    assert r['diff_vs_ray_s'] == pytest.approx(-0.5) and r['diff_vs_tsp_fill_s'] == pytest.approx(0.5)
    assert r['faster_than_ray'] == 6 and r['reached'] == 1


def test_equal_time_table_uses_the_timing_panel_and_budgets():
    class Cur:
        def values(self, method, pool, solver, it, column):
            level = {('dit630', 100): 0.0, ('ray', 500): 1.0, ('tsp_fill', 100): 2.0}[method, it]
            return {k: level for k in keys} | {('off', 'off', 0): 99.0}

    timing = [dict(shape=f's{i}', seed='0', pool='16') for i in range(6)]
    keys = [e2.unit_key(r) for r in timing]
    rows = {(r['b'], r['metric']): r for r in e2.equal_time_table(Cur(), timing)}
    assert rows['ray', 'E_arclen']['factor'] == pytest.approx(math.exp(-1))
    assert rows['tsp_fill', 'E_param']['factor'] == pytest.approx(math.exp(-2))
    assert all(r['n_pairs'] == 6 for r in rows.values())


def test_fast_bootstrap_equals_the_shared_implementation():
    d = np.random.default_rng(3).normal(size=24)
    want, got = cluster_bootstrap_ci(d), e2.median_ci(d)
    assert (got['estimate'], got['lo'], got['hi']) == (want['estimate'], want['lo'], want['hi'])
