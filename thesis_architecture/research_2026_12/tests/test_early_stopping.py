"""Unit tests for analyze_early_stopping.py (W6 Reserve #4)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
_RES_DIR = _THIS_DIR.parent
if str(_RES_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_RES_DIR.parent))

from research_2026_12 import analyze_early_stopping as aes  # noqa: E402


def test_per5_drop_rate_exact_and_geometric():
    # Exact 5-iter interval
    assert math.isclose(aes.per5_drop_rate(1.0, 0.99, 5), 0.01, rel_tol=1e-12)
    # 15-iter interval with constant 1% drop per 5 iters -> 0.99**3
    assert math.isclose(aes.per5_drop_rate(2.0, 2.0 * (0.99 ** 3), 15), 0.01, rel_tol=1e-12)
    # Energy increase yields negative drop rate
    assert aes.per5_drop_rate(1.0, 1.05, 25) < 0.0


def test_apply_stopping_rule_rate5_and_monotone():
    steps = [0, 5, 10, 25, 50, 100]
    # Fast drop then flat after K=25
    e_mon = [1.0, 0.70, 0.50, 0.30, 0.295, 0.290]
    k_stop, k_eval, trig = aes.apply_stopping_rule(steps, e_mon, cap=100, rule='rate5', tau=0.01)
    assert (k_stop, k_eval, trig) == (50, 50, True)

    # Non-monotone TSVEC-like divergence after K=25 -> monotone stops at 50 and returns best-so-far 25
    e_div = [1.0, 0.70, 0.50, 0.30, 0.45, 0.80]
    k_stop_m, k_eval_m, trig_m = aes.apply_stopping_rule(steps, e_div, cap=100, rule='monotone')
    assert (k_stop_m, k_eval_m, trig_m) == (50, 25, True)

    # rate5_best also returns best-so-far 25 when energy rises at 50
    k_stop_rb, k_eval_rb, trig_rb = aes.apply_stopping_rule(steps, e_div, cap=100, rule='rate5_best', tau=0.01)
    assert (k_stop_rb, k_eval_rb, trig_rb) == (50, 25, True)


def test_tost_and_estimate_wall_seconds():
    # Tightly inside +-5% -> TOST rejects non-equivalence
    d_eq = np.full(25, math.log(1.01))
    res_eq = aes.tost_wilcoxon(d_eq, margin=math.log(1.05))
    assert res_eq['p_tost'] < 1e-4

    # Outside +5% -> TOST fails to reject
    d_bad = np.full(25, math.log(1.12))
    res_bad = aes.tost_wilcoxon(d_bad, margin=math.log(1.05))
    assert res_bad['p_tost'] > 0.9

    # Piecewise-linear interpolation and extrapolation
    tmap = {0: 0.2, 25: 0.3, 100: 0.6, 500: 2.2}
    assert math.isclose(aes.estimate_wall_seconds(tmap, 25), 0.3)
    assert math.isclose(aes.estimate_wall_seconds(tmap, 50), 0.4)
    assert math.isclose(aes.estimate_wall_seconds(tmap, 1000), 4.2)


def test_duplicate_density_merge_in_aggregate_by_unit():
    vals = {
        ('A+greek_upper_0', 'A', 0): 1.0,
        ('A+greek_upper_0', 'A', 1): 3.0,          # mean A = 2.0
        ('A+greek_upper_0', 'greek_upper_0', 0): 4.0,  # mean greek = 4.0 -> unit mean = 3.0
        ('digit_5', 'digit_5', 0): 10.0,
    }
    units, arr = aes.aggregate_by_unit(vals)
    assert units == ['A+greek_upper_0', 'digit_5']
    assert np.allclose(arr, [3.0, 10.0])
