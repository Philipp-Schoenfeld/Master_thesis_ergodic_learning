"""Unit tests for E1.2 read-only archive belief replay (`replay_archive_beliefs.py`)."""
from __future__ import annotations

import csv
import pathlib
import sqlite3
import sys

import numpy as np
import pytest

_TESTS = pathlib.Path(__file__).resolve().parent
_R26 = _TESTS.parent
_ARCH = _R26.parent
if str(_ARCH) not in sys.path:
    sys.path.insert(0, str(_ARCH))

from research_2026_12 import belief_metrics as bm  # noqa: E402
from research_2026_12 import replay_archive_beliefs as rab  # noqa: E402


def test_vectorized_belief_metrics_matches_scalar_reference():
    rng = np.random.default_rng(123)
    B, G = 7, 16
    N = G * G
    truth = np.abs(rng.normal(0.5, 0.3, size=(G, G))) + 0.01
    mu = rng.normal(0.1, 0.4, size=(B, G, G))
    # Include an all-zero (prior) row and an all-negative row to test edge cases
    mu[0] = 0.0
    mu[1] = -np.abs(mu[1]) - 0.05
    # Include ties in mu[2] to verify stable tie-breaking in captured_truth_mass
    mu[2] = np.round(mu[2], 1)
    sd = np.abs(rng.normal(0.6, 0.2, size=(B, G, G))) + 0.01
    mu_prev = np.concatenate([np.zeros((1, G, G)), mu[:-1]], axis=0)

    t_flat = truth.ravel()
    pt = bm.normalize_density(t_flat)
    t_pos = np.clip(t_flat, 0.0, None)
    t_pos_norm = t_pos / t_pos.sum()
    p_prev = rab.normalize_density_batch(mu_prev.reshape(B, N))

    got, p_out = rab.belief_metrics_batch(
        mu.reshape(B, N), sd.reshape(B, N),
        np.broadcast_to(t_flat[None, :], (B, N)),
        np.broadcast_to(pt[None, :], (B, N)),
        np.broadcast_to(np.sqrt(pt)[None, :], (B, N)),
        np.broadcast_to(np.log(pt)[None, :], (B, N)),
        np.broadcast_to(t_pos_norm[None, :], (B, N)),
        p_prev=p_prev,
    )

    for i in range(B):
        ref = bm.belief_row(mu[i], sd[i], truth, mu_prev=mu_prev[i])
        np.testing.assert_allclose(p_out[i], bm.normalize_density(mu[i]).ravel(), atol=1e-13, rtol=1e-12)
        for k in ('hellinger', 'kl_truth_belief', 'belief_rmse', 'captured_mass',
                  'uncertainty_proxy', 'neg_mass_frac', 'belief_change'):
            assert got[k][i] == pytest.approx(ref[k], rel=1e-12, abs=1e-12), f'mismatch on {k} row {i}'


def _make_synthetic_db(path: pathlib.Path, *, duplicate_a_greek: bool = True) -> None:
    con = sqlite3.connect(str(path))
    con.execute('CREATE TABLE meta (key TEXT, value TEXT)')
    con.execute('CREATE TABLE truths (shape TEXT, res INTEGER, truth BLOB)')
    con.execute(
        'CREATE TABLE runs (id INTEGER PRIMARY KEY, shape TEXT, kernel TEXT, '
        'method TEXT, variant INTEGER, seed INTEGER)'
    )
    con.execute(
        'CREATE TABLE rounds (run_id INTEGER, round INTEGER, path_len REAL, seg_len REAL, '
        'n_obs REAL, E_truth REAL, belief_rmse REAL, mu BLOB, sd BLOB)'
    )
    rng = np.random.default_rng(7)
    G = 8
    t_a = (np.abs(rng.normal(0.5, 0.2, size=(G, G))) + 0.05).astype(np.float32)
    t_b = (np.abs(rng.normal(0.3, 0.2, size=(G, G))) + 0.05).astype(np.float32)
    t_c = (np.abs(rng.normal(0.7, 0.2, size=(G, G))) + 0.05).astype(np.float32)
    shapes = [('A', t_a), ('greek_upper_0', t_a if duplicate_a_greek else t_b), ('B', t_b), ('C', t_c)]
    for shp, arr in shapes:
        con.execute('INSERT INTO truths VALUES (?, ?, ?)', (shp, G, arr.tobytes()))

    rid = 1
    for shp, truth in shapes:
        for meth, scale_err, step_len, e_base in [
            ('good_explorer', 0.10, 4.0, 12.0),
            ('ergodic_mid', 0.25, 5.0, 3.0),
            ('gpgoal', 0.60, 6.0, 1.0),
        ]:
            con.execute('INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)', (rid, shp, 'rbf', meth, 0, 0))
            cum = 0.0
            for r in range(5):
                cum += step_len
                # Progressively approach truth with genuinely different spatial error per method
                frac = min(1.0, (r + 1) / 5.0)
                mix = scale_err * (1.0 - 0.4 * frac)
                mu = ((1.0 - mix) * truth + mix * float(truth.mean())).astype(np.float16)
                sd = np.full((G, G), max(0.05, 0.8 - 0.12 * (r + 1) + 0.2 * scale_err), dtype=np.float16)
                rmse = float(np.sqrt(np.mean((mu.astype(np.float64) - truth.astype(np.float64)) ** 2)))
                con.execute(
                    'INSERT INTO rounds VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (rid, r, cum, step_len, 64.0 * (r + 1), e_base / (r + 1), rmse, mu.tobytes(), sd.tobytes()),
                )
            rid += 1
    con.commit()
    con.close()


def test_synthetic_replay_horizons_duplicate_merge_and_readonly(tmp_path: pathlib.Path):
    db_p = tmp_path / 'synth.db'
    _make_synthetic_db(db_p, duplicate_a_greek=True)
    mtime_before = db_p.stat().st_mtime_ns
    size_before = db_p.stat().st_size

    spec = dict(label='Synthetic', shape_kind='val', budget_L=5.0, protocol_note='unit test')
    # Monkeypatch _REPO relative path safely by calling replay_single_db with tmp_path
    old_repo = rab._REPO
    rab._REPO = tmp_path
    try:
        res = rab.replay_single_db('synth', db_p, spec, horizons=(3.0, 5.0, 10.0, 20.0), n_boot=200, seed=0)
    finally:
        rab._REPO = old_repo

    # Read-only guarantee: DB untouched and no -wal/-shm files created
    assert db_p.stat().st_mtime_ns == mtime_before
    assert db_p.stat().st_size == size_before
    assert not (tmp_path / 'synth.db-wal').exists()
    assert not (tmp_path / 'synth.db-shm').exists()

    aud = res['audit']
    assert aud['n_runs'] == 12
    assert aud['n_rounds'] == 60
    assert aud['merged_a_greek'] is True
    assert aud['n_unique_densities'] == 3
    assert aud['max_abs_rmse_diff'] < 1e-12

    # Horizon rule (last completed round <= D):
    # At D=3.0, every method's first round >= 4.0 -> must stay at prior (frac_at_prior == 1.0, realized_len == 0.0)
    h_idx = {(r['method'], r['D']): r for r in res['horizon_rows']}
    for m in ('good_explorer', 'ergodic_mid', 'gpgoal'):
        assert h_idx[(m, 3.0)]['frac_at_prior'] == pytest.approx(1.0)
        assert h_idx[(m, 3.0)]['realized_len_med'] == pytest.approx(0.0)
        assert h_idx[(m, 3.0)]['lag_D_med'] == pytest.approx(3.0)

    # At D=5.0: good_explorer (4.0) & ergodic_mid (5.0) finished round 1; gpgoal (6.0) is still at prior!
    assert h_idx[('good_explorer', 5.0)]['realized_len_med'] == pytest.approx(4.0)
    assert h_idx[('ergodic_mid', 5.0)]['realized_len_med'] == pytest.approx(5.0)
    assert h_idx[('gpgoal', 5.0)]['frac_at_prior'] == pytest.approx(1.0)

    # At D=20.0: good_explorer completed 5 rounds (20.0), ergodic_mid 4 rounds (20.0), gpgoal 3 rounds (18.0, lag=2.0)
    assert h_idx[('good_explorer', 20.0)]['realized_len_med'] == pytest.approx(20.0)
    assert h_idx[('ergodic_mid', 20.0)]['realized_len_med'] == pytest.approx(20.0)
    assert h_idx[('gpgoal', 20.0)]['realized_len_med'] == pytest.approx(18.0)
    assert h_idx[('gpgoal', 20.0)]['lag_D_med'] == pytest.approx(2.0)

    # Rank diagnostics at round_final:
    # good_explorer has lowest H & lowest variance & highest E_truth; gpgoal has highest H & lowest E_truth
    rk = {(r['horizon'], r['pair']): r for r in res['rank_rows']}
    assert rk[('round_final', 'uncertainty_proxy_vs_H')]['rho_med'] == pytest.approx(1.0)
    assert rk[('round_final', 'E_truth_vs_H')]['rho_med'] == pytest.approx(-1.0)


def test_stress_family_clustering_and_unit_key():
    assert rab.stress_family('stress_far_d0.15_s0') == 'far'
    assert rab.stress_family('stress_narrow_s0.03_s5') == 'narrow'
    assert rab.unit_key('A', True) == 'A__greek_upper_0'
    assert rab.unit_key('greek_upper_0', True) == 'A__greek_upper_0'
    assert rab.unit_key('A', False) == 'A'
    # Cluster bootstrap on known values
    vals = {f'c{i}': [float(i)] for i in range(10)}
    med, lo, hi, n_cl = rab.cluster_median_ci(vals, n_boot=500, seed=0)
    assert n_cl == 10
    assert med == pytest.approx(4.5)
    assert lo <= med <= hi


def test_real_archive_smoke_readonly(tmp_path: pathlib.Path):
    """Tiny read-only smoke test on val2d_budget5 (5 runs) verifying exact CLI & RMSE match."""
    p = rab.ARCHIVE_SPECS['val2d_budget5']['path']
    if not p.is_file():
        pytest.skip('val2d_budget5 archive DB not present')
    rc = rab.main([
        '--dbs', 'val2d_budget5',
        '--out', str(tmp_path),
        '--max_runs', '5',
        '--n_boot', '100',
        '--no_plots',
    ])
    assert rc == 0
    with (tmp_path / 'e1_2_db_audit.csv').open(encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert int(rows[0]['n_runs']) == 5
    assert int(rows[0]['n_rounds']) == 25
    assert float(rows[0]['max_abs_rmse_diff']) < 1e-3
