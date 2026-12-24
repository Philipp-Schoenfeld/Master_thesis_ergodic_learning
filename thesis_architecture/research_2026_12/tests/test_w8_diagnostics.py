"""Unit tests for analyze_w8_diagnostics.py (pure CPU, no GPU)."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

_HERE = pathlib.Path(__file__).resolve().parent
_RES = _HERE.parent
if str(_RES.parent) not in sys.path:
    sys.path.insert(0, str(_RES.parent))

from research_2026_12 import analyze_w8_diagnostics as awd  # noqa: E402


def test_two_way_variance_components_exact_additive():
    # Pure unit + snapshot additive effects (zero residual)
    u = np.array([-0.4, -0.1, 0.2, 0.3], dtype=float)
    s = np.array([-0.2, 0.0, 0.2], dtype=float)
    mat = u[:, None] + s[None, :]
    vc = awd.two_way_variance_components(mat)
    assert vc['var_resid'] == pytest.approx(0.0, abs=1e-12)
    assert vc['var_unit'] == pytest.approx(float(np.var(u, ddof=1)), abs=1e-12)
    assert vc['var_snap'] == pytest.approx(float(np.var(s, ddof=1)), abs=1e-12)
    assert vc['within_se_reduction'] == pytest.approx(1.0 - 1.0 / math.sqrt(3.0), abs=1e-12)
    assert vc['within_sd_1snap'] == pytest.approx(math.sqrt(vc['var_snap']), abs=1e-12)
    assert vc['mean_se_reduction'] > 0.0


def test_kendalls_w_perfect_and_opposite():
    perfect = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0], [0.1, 0.2, 0.3, 0.4]])
    assert awd.kendalls_w(perfect) == pytest.approx(1.0, abs=1e-12)

    opposite = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
    assert awd.kendalls_w(opposite) == pytest.approx(0.0, abs=1e-12)


def test_unit_snapshot_matrix_merges_duplicate_density_geometrically():
    rows = [
        {'shape': 'A', 'snapshot': '9990', 'q_e_arc_it200': '2.0'},
        {'shape': 'greek_upper_0', 'snapshot': '9990', 'q_e_arc_it200': '8.0'},
        {'shape': 'A', 'snapshot': '11655', 'q_e_arc_it200': '1.0'},
        {'shape': 'greek_upper_0', 'snapshot': '11655', 'q_e_arc_it200': '4.0'},
        {'shape': 'digit_5', 'snapshot': '9990', 'q_e_arc_it200': '3.0'},
        {'shape': 'digit_5', 'snapshot': '11655', 'q_e_arc_it200': '3.0'},
    ]
    units, mat = awd.unit_snapshot_matrix(rows, 'q_e_arc_it200', (9990, 11655), transform='log')
    assert units == ['A', 'digit_5']
    # Geometric mean of (2, 8) = 4; (1, 4) = 2
    assert math.exp(mat[0, 0]) == pytest.approx(4.0, rel=1e-12)
    assert math.exp(mat[0, 1]) == pytest.approx(2.0, rel=1e-12)
    assert math.exp(mat[1, 0]) == pytest.approx(3.0, rel=1e-12)


def test_load_train_log_deduplicates_last_record_wins(tmp_path: pathlib.Path):
    log = tmp_path / 'train_log.jsonl'
    recs = [
        {'step': 1, 'cfm': 1.0, 'erg': 0.01, 'loss': 2.0, 'grad_norm': 5.0, 'clipped': False, 'lr': 1e-4, 'seconds_update': 0.5},
        {'step': 2, 'cfm': 0.9, 'erg': 0.01, 'loss': 1.9, 'grad_norm': 4.0, 'clipped': False, 'lr': 1e-4, 'seconds_update': 0.5},
        {'step': 2, 'cfm': 0.8, 'erg': 0.005, 'loss': 1.5, 'grad_norm': 3.0, 'clipped': True, 'lr': 1e-4, 'seconds_update': 0.4},
    ]
    log.write_text('\n'.join(json.dumps(r) for r in recs) + '\n', encoding='utf-8')
    out = awd.load_train_log(tmp_path)
    assert len(out) == 2
    assert out[1]['cfm'] == pytest.approx(0.8)
    assert out[1]['clipped'] is True


def test_linear_slope_per_1k():
    steps = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    vals = 1.0 - 0.05 * (steps / 1000.0)
    assert awd.linear_slope_per_1k(steps, vals) == pytest.approx(-0.05, abs=1e-12)


def test_boot_median_ci_matches_stats_cluster_bootstrap():
    from research_2026_12 import stats as rstats
    v = np.array([0.1, 0.25, 0.3, 0.45, 0.8, 1.1, 1.4, 2.0], dtype=float)
    med, lo, hi = awd._boot_median_ci(v, seed=42, n_boot=5000)
    ref = rstats.cluster_bootstrap_ci(v, None, stat=np.median, n_boot=5000, seed=42)
    assert med == pytest.approx(ref['estimate'], abs=1e-12)
    assert lo == pytest.approx(ref['lo'], abs=1e-12)
    assert hi == pytest.approx(ref['hi'], abs=1e-12)


def test_real_w8_reproduces_eval_w8_q_exact(tmp_path: pathlib.Path):
    if not (awd.RUNS_W8 / 'BB0-s42' / 'eval' / 'VAL_full_raw' / 'rows.csv').is_file():
        pytest.skip('W8 screening runs not present')
    diag = awd.run_all(tmp_path, make_plot=True)
    assert diag['n_runs'] == 10
    assert diag['max_abs_q_diff_vs_eval_w8'] < 1e-12
    for fname in (
        'w8_train_dynamics.csv',
        'w8_train_epochs.csv',
        'w8_snapshot_volatility.csv',
        'w8_rank_stability.csv',
        'w8_loss_val_correlation.csv',
        'w8_inductive_bias.csv',
        'w8_family_profiles.csv',
        'fig_w8_backbone_diagnostics.png',
        'diagnostics.json',
    ):
        assert (tmp_path / fname).is_file()
