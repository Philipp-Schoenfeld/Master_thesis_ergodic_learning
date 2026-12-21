"""Tests for analyze_e1_rounds (E1.1c planning-frequency control) on synthetic data."""
import csv

import numpy as np
import pytest

from research_2026_12 import analyze_e1_rounds as ar

SHAPES = ['A', 'greek_upper_0', 'B', 'C', 'D', 'E', 'F']


def _rounds_rows(method, shape, seed, lens, h_end, kernel='ak'):
    rows, cd = [], 0.0
    for i, (ln, h) in enumerate(zip(lens, h_end)):
        cd += ln
        rows.append(dict(kernel=kernel, shape=shape, seed=seed, method=method, round=float(i),
                         cum_dist=cd, hellinger_end=h))
    return rows


def _synthetic(a_true=-0.02, b_true=-0.01):
    """Raw: 6 rounds of length 2 (or 3 for odd seeds); refined: 5 rounds of length 3.
    H at horizons follows dH = a_true + b_true * dn exactly."""
    rr, hr = [], []
    for s in SHAPES:
        for seed in (0, 1):
            raw_len = 2.0 if seed == 0 else 3.0
            raw_lens, ref_lens = [raw_len] * 6, [3.0] * 5
            rr += _rounds_rows('net@0', s, seed, raw_lens, list(np.linspace(0.5, 0.2, 6)))
            rr += _rounds_rows('net+A25', s, seed, ref_lens, list(np.linspace(0.5, 0.25, 5)))
            tab_raw = ar.round_table(_rounds_rows('net@0', s, seed, raw_lens, [0] * 6))[('ak', 'net@0', s, seed)]
            tab_ref = ar.round_table(_rounds_rows('net+A25', s, seed, ref_lens, [0] * 5))[('ak', 'net+A25', s, seed)]
            for d in ar.HORIZONS:
                dn = ar.completed_rounds(tab_raw, d) - ar.completed_rounds(tab_ref, d)
                h_ref = 0.3
                hr.append(dict(kernel='ak', shape=s, seed=seed, method='net+A25', D=float(d), hellinger=h_ref))
                hr.append(dict(kernel='ak', shape=s, seed=seed, method='net@0', D=float(d),
                               hellinger=h_ref + a_true + b_true * dn))
    return rr, hr


def test_h_after_round_carries_last_value():
    tab = ar.round_table(_rounds_rows('m', 'A', 0, [5, 5, 5], [0.5, 0.4, 0.3]))[('ak', 'm', 'A', 0)]
    assert ar.h_after_round(tab, 2) == (0.4, 10.0, False)
    assert ar.h_after_round(tab, 5) == (0.3, 15.0, True)


def test_completed_rounds_counts_boundary():
    tab = ar.round_table(_rounds_rows('m', 'A', 0, [5, 5, 5], [0.5, 0.4, 0.3]))[('ak', 'm', 'A', 0)]
    assert ar.completed_rounds(tab, 9.9) == 1
    assert ar.completed_rounds(tab, 10.0) == 2
    assert ar.completed_rounds(tab, 60.0) == 3


def test_round_table_rejects_gaps():
    rows = _rounds_rows('m', 'A', 0, [5, 5], [0.5, 0.4])
    rows[1]['round'] = 3.0
    with pytest.raises(ValueError):
        ar.round_table(rows)


def test_weighted_ols_exact_and_fallback():
    dn = np.array([0, 1, 2, 3], float)
    a, b = ar.weighted_ols(dn, 0.1 - 0.05 * dn, np.ones(4))
    assert a == pytest.approx(0.1) and b == pytest.approx(-0.05)
    a, b = ar.weighted_ols(np.zeros(3), np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 2.0]))
    assert a == pytest.approx(2.25) and np.isnan(b)


def test_analyze_recovers_intercept_and_matches_only_equal_counts():
    rr, hr = _synthetic(a_true=-0.02, b_true=-0.01)
    k1, k2m, k2r = ar.analyze(rr, hr, {'greek_upper_0': 'A'}, n_boot=200, nets=('net',), kernels=('ak',))
    # D = 60: every pair has dn = 1 (raw 6 rounds, refined 5), so the intercept is not identified
    r60 = next(r for r in k2r if r['D'] == 60)
    assert np.isnan(r60['a']) and np.isnan(r60['a_lo'])
    # D = 10: dn in {2, 0} has spread, so the intercept is identified and exact
    r10 = next(r for r in k2r if r['D'] == 10)
    assert r10['a'] == pytest.approx(-0.02, abs=1e-9) and r10['b'] == pytest.approx(-0.01, abs=1e-9)
    for r in k2r:
        assert np.isnan(r['a']) or r['a'] == pytest.approx(-0.02, abs=1e-9)
    assert r10['a_lo'] == pytest.approx(-0.02, abs=1e-9) and r10['a_hi'] == pytest.approx(-0.02, abs=1e-9)
    for r in k2r:
        assert r['n_units'] == 6          # A and greek_upper_0 merged
    # matched pairs have dn = 0 so their difference is exactly a_true
    for r in k2m:
        if r['n_units']:
            assert r['median_diff'] == pytest.approx(-0.02, abs=1e-9)
    # K1: raw H after round k is lower (0.5 -> 0.2 over 6 vs 0.5 -> 0.25 over 5) once k >= 2
    r6 = next(r for r in k1 if r['round'] == 6)
    assert r6['median_diff'] < 0
    r12 = next(r for r in k1 if r['round'] == 12)
    assert r12['n_carried'] == 2 * len(SHAPES) * 2   # both arms carried for every mission
    assert r12['lead'] and np.isfinite(r12['p_holm'])


def test_unpaired_missions_raise():
    rr, hr = _synthetic()
    rr = [r for r in rr if not (r['method'] == 'net@0' and r['shape'] == 'B' and r['seed'] == 1)]
    with pytest.raises(ValueError):
        ar.analyze(rr, hr, {}, n_boot=50, nets=('net',), kernels=('ak',))


def test_main_writes_outputs(tmp_path, monkeypatch):
    rr, hr = _synthetic()
    for name, rows in (('rounds_info.csv', rr), ('horizons.csv', hr)):
        with (tmp_path / name).open('w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    monkeypatch.setattr(ar, 'NETS', ('net',))
    monkeypatch.setattr(ar, 'KERNELS', ('ak',))
    # analyze() reads the defaults at definition time, so patch through a wrapper
    orig = ar.analyze
    monkeypatch.setattr(ar, 'analyze', lambda *a, **k: orig(*a, nets=('net',), kernels=('ak',), **k))
    assert ar.main(['--analysis_dir', str(tmp_path), '--n_boot', '50', '--no_figures']) == 0
    out = tmp_path / 'stats_rounds'
    for f in ('k1_equal_rounds.csv', 'k2_matched_replans.csv', 'k2_regression.csv', 'stats_rounds_config.json'):
        assert (out / f).exists()
