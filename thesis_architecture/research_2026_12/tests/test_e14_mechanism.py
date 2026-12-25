"""Unit tests for thesis_architecture/research_2026_12/analyze_e14_mechanism.py."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

_TESTS = pathlib.Path(__file__).resolve().parent
_R26 = _TESTS.parent
_ARCH = _R26.parent
for _p in (_R26, _ARCH, _ARCH / 'evaluation_full_matrix', _ARCH / 'exploration', _ARCH / 'exploration' / 'common'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from research_2026_12 import analyze_e14_mechanism as mod  # noqa: E402
from research_2026_12 import analyze_e1_spatial_mechanism as e1sm  # noqa: E402
from research_2026_12 import analyze_e1_stats as e1s  # noqa: E402


def _make_synthetic_mission(path: pathlib.Path, mode: str, n_rounds: int = 12) -> tuple[dict, list[dict], list[dict]]:
    """Create a synthetic mission .npz + matching missions/rounds_info/horizons rows."""
    res = 64
    rng = np.random.default_rng(0 if mode == 'sun' else 1)
    obs_xy_all, obs_round_all, obs_cd_all = [], [], []
    path_xy_all, path_round_all = [], []
    mu = np.zeros((n_rounds + 1, res, res), dtype=np.float32)
    sd = np.ones((n_rounds + 1, res, res), dtype=np.float32) * 0.5
    realized_len = np.full(n_rounds, 5.0, dtype=np.float64)
    cum_dist = np.cumsum(realized_len)
    e_init = np.full(n_rounds, 10.0, dtype=np.float64)
    e_ref = np.full(n_rounds, 8.0 if mode == 'sun' else 4.0, dtype=np.float64)

    # Prior sd has high uncertainty on right half (x > 0.5), low on left half
    g = np.linspace(0.0, 1.0, res)
    yy, xx = np.meshgrid(g, g, indexing='ij')
    for r in range(n_rounds + 1):
        sd[r] = np.where(xx > 0.5, 0.9, 0.2) * (0.95 ** r)
        # Sun recovers truth faster than adam
        err_scale = (0.85 ** r) if mode == 'sun' else (0.94 ** r)
        mu[r] = np.exp(-((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.04) * (1.0 - 0.5 * err_scale) + 0.05 * err_scale

    rounds_info = []
    cd_cur = 0.0
    for r in range(n_rounds):
        n_pts = 64
        t = np.linspace(0.0, 1.0, n_pts)
        if mode == 'sun':
            # Sweeps across non-overlapping high-sd regions (spacing > 0.04) -> high sd_rel, zero revisits
            col = r % 6
            half = r // 6
            x_base = 0.54 + 0.08 * col
            y_lo, y_hi = (0.04, 0.44) if half == 0 else (0.56, 0.96)
            pts = np.stack([np.clip(np.full(n_pts, x_base) + 0.005 * np.sin(6 * t), 0.02, 0.98),
                            np.linspace(y_lo, y_hi, n_pts)], axis=-1)
        else:
            # Revisits the same low-sd left strip repeatedly -> low sd_rel, high revisits
            pts = np.stack([np.clip(0.25 + 0.015 * np.sin(10 * t) + 0.002 * rng.standard_normal(n_pts), 0.02, 0.98),
                            np.linspace(0.10, 0.90, n_pts)], axis=-1)
        seg = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        obs_xy_all.append(pts)
        obs_round_all.append(np.full(n_pts, r, dtype=np.int32))
        obs_cd_all.append(cd_cur + seg * (5.0 / max(seg[-1], 1e-9)))
        path_xy_all.append(pts)
        path_round_all.append(np.full(n_pts, r, dtype=np.int32))
        cd_cur += 5.0
        h_end = 0.50 * (0.85 ** (r + 1)) if mode == 'sun' else 0.50 * (0.95 ** (r + 1))
        rounds_info.append(dict(
            kernel='rbf', method='dit630+S60' if mode == 'sun' else 'dit630+A100',
            shape='A', seed='0', round=str(r), cum_dist=f'{cd_cur:.6f}',
            realized_len='5.0', hellinger_end=f'{h_end:.6f}',
            info_gain_per_m='5.0' if mode == 'sun' else '3.5',
            hellinger_drop_per_m='0.01', belief_change_per_m='0.1',
            t_plan='2.4' if mode == 'sun' else '0.6',
        ))

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        obs_xy=np.vstack(obs_xy_all),
        obs_round=np.concatenate(obs_round_all),
        obs_cum_dist=np.concatenate(obs_cd_all),
        path_xy=np.vstack(path_xy_all),
        path_round=np.concatenate(path_round_all),
        mu=mu,
        sd=sd,
        realized_len=realized_len,
        cum_dist=cum_dist,
        E_init_best=e_init,
        E_ref_best=e_ref,
    )
    m_row = dict(
        kernel='rbf', method='dit630+S60' if mode == 'sun' else 'dit630+A100',
        shape='A', seed='0', RMDT90='35.0' if mode == 'sun' else '55.0',
        H_mean='0.22' if mode == 'sun' else '0.31',
        H_60='0.15' if mode == 'sun' else '0.26',
        contended='False',
    )
    hz_rows = [dict(
        kernel='rbf', method=m_row['method'], shape='A', seed='0',
        D='45', hellinger='0.18' if mode == 'sun' else '0.28',
    )]
    return m_row, rounds_info, hz_rows


def test_compute_mission_mechanism_separates_goodhart_vs_sun(tmp_path: pathlib.Path):
    """Verify synthetic Sun-like exploration yields higher sd_rel, lower revisits, and lower RMRT90."""
    spec = e1sm.make_spectral_basis(64)
    g = np.linspace(0.0, 1.0, 64)
    yy, xx = np.meshgrid(g, g, indexing='ij')
    truth = np.exp(-((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.04)
    prob = truth / truth.sum()
    truth_info = dict(truth=truth, prob=prob, fg=e1sm.foreground_mask(truth))
    coeffs = (prob.ravel() @ spec['F'], spec['k_idx'], spec['lam'])

    p_sun = tmp_path / 's0__dit630_S60.npz'
    p_adam = tmp_path / 's0__dit630_A100.npz'
    m_sun, r_sun, _ = _make_synthetic_mission(p_sun, 'sun')
    m_adam, r_adam, _ = _make_synthetic_mission(p_adam, 'adam')

    rec_sun, rows_sun = mod.compute_mission_mechanism(
        p_sun, m_sun, {int(r['round']): r for r in r_sun}, truth_info, coeffs, spec, (0.50, 0.10), d_max=3.0
    )
    rec_adam, rows_adam = mod.compute_mission_mechanism(
        p_adam, m_adam, {int(r['round']): r for r in r_adam}, truth_info, coeffs, spec, (0.50, 0.10), d_max=3.0
    )

    assert len(rows_sun) == 12 and len(rows_adam) == 12
    assert rec_sun['sd_rel'] > 1.2 and rec_adam['sd_rel'] < 0.6
    assert rec_sun['cross_revisit_r04'] < rec_adam['cross_revisit_r04'] - 0.3
    assert rec_sun['RMRT90'] < rec_adam['RMRT90']
    assert rec_sun['E_ratio'] == pytest.approx(0.8) and rec_adam['E_ratio'] == pytest.approx(0.4)
    assert math.isfinite(rec_sun['Earc_60']) and rec_sun['Earc_60'] > 0.0
    assert math.isfinite(rec_sun['h_fill_60']) and rec_sun['h_fill_60'] > 0.0
    assert rec_sun['H2_fg_end'] + rec_sun['H2_bg_end'] > 0.0


def test_round_controls_k1_and_k2_equal_rounds():
    """Verify K1@12 and K2 a(45) equal-round controls on synthetic paired round tables."""
    rounds_rows, horizon_rows = [], []
    for sh in ('A', 'B', 'C', 'D', 'E'):
        for sd in (0, 1):
            for r in range(12):
                cd_a = (r + 1) * 5.0
                cd_b = (r + 1) * 5.0
                rounds_rows.append(dict(
                    kernel='rbf', method='dit630+S60', shape=sh, seed=str(sd),
                    round=str(r), cum_dist=f'{cd_a}', hellinger_end=f'{0.20 - 0.01 * r:.4f}',
                ))
                rounds_rows.append(dict(
                    kernel='rbf', method='dit630+A100', shape=sh, seed=str(sd),
                    round=str(r), cum_dist=f'{cd_b}', hellinger_end=f'{0.25 - 0.01 * r:.4f}',
                ))
            horizon_rows.append(dict(kernel='rbf', method='dit630+S60', shape=sh, seed=str(sd), D='45', hellinger='0.12'))
            horizon_rows.append(dict(kernel='rbf', method='dit630+A100', shape=sh, seed=str(sd), D='45', hellinger='0.17'))

    ctrl = mod.compute_round_controls(rounds_rows, horizon_rows, [('dit630+S60', 'dit630+A100')], {}, n_boot=500)
    assert len(ctrl) == 1
    row = ctrl[0]
    assert row['k1_dH_med'] == pytest.approx(-0.05, abs=1e-6)
    assert row['k1_dDist_med'] == pytest.approx(0.0, abs=1e-6)
    assert row['k2_a45'] == pytest.approx(-0.05, abs=1e-6)
    assert row['k2_frac_matched'] == pytest.approx(1.0)


def test_real_e14_single_shape_integration(tmp_path: pathlib.Path):
    """Read-only integration check on real E1.1/E1.4 missions for dit630+S60 vs dit630@0."""
    base_dir = e1s.RUNS_ROOT / mod.DEFAULT_BASE_RUN
    ext_dir = e1s.RUNS_ROOT / mod.DEFAULT_EXT_RUN
    if not (base_dir / 'missions' / 'rbf' / 'A' / 's0__dit630_0.npz').is_file():
        pytest.skip('Real E1.1/E1.4 runs not present')
    if not (ext_dir / 'missions' / 'rbf' / 'A' / 's0__dit630_S60.npz').is_file():
        pytest.skip('Real E1.4 runs not present')

    diag = mod.run_analysis(
        out_dir=tmp_path,
        methods_base=('dit630@0', 'igreedy'),
        methods_ext=('dit630+S60', 'lin+S60'),
        shapes_filter=('A', 'digit_5', 'rand_gmm_10'),
        n_boot=200,
        make_plot=False,
    )
    assert diag['n_missions_total'] == 4 * 2 * 3 * 3
    assert (tmp_path / 'e14_mech_summary.csv').is_file()
    assert (tmp_path / 'e14_mech_contrasts.csv').is_file()
    assert (tmp_path / 'e14_round_controls.csv').is_file()
    assert (tmp_path / 'e14_round_trajectories.csv').is_file()
    # Verify exact Earc_60 agreement with stored e1_1_main_val/analysis/stats_truth/e_truth.csv on A/s0
    e11_truth = base_dir / 'analysis' / 'stats_truth' / 'e_truth.csv'
    if e11_truth.is_file():
        import csv
        with e11_truth.open('r', encoding='utf-8') as fh:
            ref = {(r['kernel'], r['method'], r['shape'], int(r['seed'])): float(r['Earc_60'])
                   for r in csv.DictReader(fh)}
        spec = e1sm.make_spectral_basis(64)
        truths = e1sm.load_panel_truths('VAL')
        from research_2026_12 import run_blind_missions as rbm
        import solver_adapters as sa
        cfg_m = json.loads((base_dir / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
        coeffs_A = sa.compute_phi_k(dict(rbm.load_shape_set('VAL', None, int(cfg_m['sensor']['truth_res'])))['A'])
        rounds_idx = mod._index_rounds_info(e1s.read_csv(base_dir / 'analysis' / 'rounds_info.csv'))
        m_row = [r for r in e1s.read_csv(base_dir / 'analysis' / 'missions.csv')
                 if r['kernel'] == 'rbf' and r['method'] == 'dit630@0' and r['shape'] == 'A' and int(r['seed']) == 0][0]
        rec, _ = mod.compute_mission_mechanism(
            base_dir / 'missions' / 'rbf' / 'A' / 's0__dit630_0.npz',
            m_row, rounds_idx[('rbf', 'dit630@0', 'A', 0)], truths['A'], coeffs_A, spec, (0.62, 0.12)
        )
        assert rec['Earc_60'] == pytest.approx(ref[('rbf', 'dit630@0', 'A', 0)], abs=1e-12)
