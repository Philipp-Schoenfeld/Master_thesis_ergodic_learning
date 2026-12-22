"""Tests for the directional CONF25 confirmation (#90)."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import analyze_directional as ad  # noqa: E402
from research_2026_12 import analyze_e1_stats as e1  # noqa: E402
from research_2026_12.stats import wilcoxon_units  # noqa: E402


def _family(medians, diffs):
    keys = [('s', f'n{i}', 'ref') for i in range(3)]
    val = {k: dict(median_diff=m, p_holm=0.5) for k, m in zip(keys, medians)}
    conf = {k: dict(median_diff=np.median(d), p=wilcoxon_units(d)['p'], ci_lo=0, ci_hi=0)
            for k, d in zip(keys, diffs)}
    return val, conf, dict(zip(keys, map(np.asarray, diffs)))


def test_direction_comes_from_val_and_holm_covers_the_full_family():
    pos = np.arange(1., 11.)
    # same direction, opposite direction, no VAL direction despite a clear CONF25 effect
    rows = ad.directional_family('F2a', *_family([0.3, -0.3, 0.0], [pos, pos, pos]), 'post hoc')
    exact = 1 / 2 ** 10                                    # all ten signs agree
    assert [r['p_one_sided'] for r in rows] == pytest.approx([exact, 1.0, 1.0])
    assert rows[0]['p_holm'] == pytest.approx(3 * exact)   # factor 3, although one position is testable less
    assert [r['confirmed'] for r in rows] == [True, False, False]
    assert [r['testable'] for r in rows] == [True, True, False]


def test_incomplete_family_and_mismatching_table_are_rejected():
    pos = np.arange(1., 11.)
    val, conf, diffs = _family([1, 1, 1], [pos, pos, pos])
    key = next(iter(val))
    with pytest.raises(ValueError, match='needs all 3'):
        ad.directional_family('F2a', val, conf, {k: d for k, d in diffs.items() if k != key}, 'x')
    conf[key]['median_diff'] += 0.1
    with pytest.raises(ValueError, match='do not match'):
        ad.directional_family('F2a', val, conf, diffs, 'x')


def test_f1_on_synthetic_missions():
    level = {'lin+A100': 30., 'dit630+A25': 25., 'old500+A25': 35., 'lawn': 40., 'igreedy': 15.}
    ms = [dict(kernel=k, method=m, shape=f'conf_{i}', seed=s, rec90=m != 'lawn', time90=t + 0.01 * i)
          for k in e1.KERNELS for m, t in level.items() for i in range(25) for s in range(3)]
    diffs = ad.f1_diffs(ms)
    assert len(diffs) == 10
    assert diffs['rbf', 'dit630+A25', 'lin+A100'] == pytest.approx(np.full(25, -5.))
    assert np.median(diffs['ak', 'lin+A100', 'lawn']) < -29          # unrecovered missions count as D_max = 60
    conf = ad.index(e1.primary_family(ms, 60., {}, 50), ('kernel', 'method_a', 'method_b'))
    val = {k: dict(r, median_diff=0.0 if k[0] == 'rbf' else r['median_diff']) for k, r in conf.items()}
    rows = ad.directional_family('F1', val, conf, diffs, 'preregistered')
    assert [r['confirmed'] for r in rows] == [False] * 5 + [True] * 5
    assert all(r['p_holm'] == 1 for r in rows[:5])
