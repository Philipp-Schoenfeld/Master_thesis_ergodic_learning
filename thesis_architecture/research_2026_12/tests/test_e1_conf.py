"""Synthetic checks of the E1.6 confirmation analysis (writes only to tmp_path)."""
import numpy as np
import pytest
from scipy.stats import wilcoxon

from research_2026_12 import analyze_e1_conf as c

LEVEL = {'dit630@0': 30, 'dit630+A25': 36, 'old500@0': 41, 'old500+A25': 38, 'unet630+A25': 37,
         'lin+A100': 37, 'lawn': 40, 'igreedy': 25}


def missions():
    rng = np.random.default_rng(0)
    return [dict(kernel=k, method=m, shape=f'conf_{s}', seed=i, rec90=True,
                 time90=v + float(rng.normal(0, 1)))
            for k in c.base.KERNELS for m, v in LEVEL.items() for s in range(25) for i in range(3)]


def test_raw_family_is_one_sided_and_holm_corrected():
    rows = c.raw_family(missions(), n_boot=200)
    assert len(rows) == 4 and {r['family_size'] for r in rows} == {4}
    by = {(r['kernel'], r['method_a']): r for r in rows}
    assert by['rbf', 'dit630@0']['reject_holm'] and by['rbf', 'dit630@0']['median_diff'] < -4
    # A significant effect in the wrong direction must not confirm the hypothesis.
    wrong = by['ak', 'old500@0']
    assert wrong['p_two_sided'] < 1e-4 and wrong['p_one_sided'] > 0.99 and not wrong['reject_holm']
    p = sorted(r['p_one_sided'] for r in rows)
    assert min(r['p_holm'] for r in rows) == pytest.approx(4 * p[0])


def test_one_sided_p_matches_scipy_and_all_ties():
    d = np.array([-3., -1., 0., 2., -5., -4., -2.5])
    assert c.one_sided_p(d) == pytest.approx(wilcoxon(d[d != 0], alternative='less').pvalue)
    assert c.one_sided_p(np.zeros(5)) == 1.0


def test_unrecovered_missions_count_with_the_horizon():
    rows = missions()
    for m in rows:
        if m['method'] == 'dit630@0':
            m.update(rec90=False, time90=1.0)   # would look best if the censoring were ignored
    r = next(r for r in c.raw_family(rows, n_boot=100) if r['method_a'] == 'dit630@0')
    assert r['median_diff'] > 20 and not r['reject_holm']


def test_completeness_guard():
    rows = missions()
    c.check_missions(rows)
    for bad in (rows[:-1], rows + rows[:1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError):
            c.check_missions(bad)


def test_replication_table():
    def row(i, med, lo, hi, reject):
        return dict(kernel='rbf', method_a=f'a{i}', method_b='b', median_diff=med, ci_lo=lo, ci_hi=hi,
                    mean_diff=med, p_holm=0.01 if reject else 1.0, reject_holm=reject)
    val = [row(0, 6, 2, 9, True), row(1, 0, 0, 0, False), row(2, -3, -6, 0, False)]
    conf = [row(0, 5, 1, 8, True), row(1, 0, -1, 0, False), row(2, 1, -1, 2, False)]
    pad = [row(i, 1, 0, 2, False) for i in range(3, 10)]
    out = c.replication(conf + pad, val + pad)
    assert [r['direction'] for r in out[:3]] == ['same', 'none', 'opposite']
    assert [r['conf_median_in_val_ci'] for r in out[:3]] == [True, True, False]
    assert [r['significant_in_both'] for r in out[:3]] == [True, False, False]
    with pytest.raises(ValueError):
        c.replication(conf, val)
