"""Tests for E1.8-CONF (CONF25 directional confirmation of gpmi1)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research_2026_12 import analyze_e1_gpmi_conf as gc  # noqa: E402

SHAPES = [f'conf_s{i:02d}' for i in range(25)]


def _synthetic_panel(gpmi_shift_rbf=-15.0, gpmi_shift_ak=-5.0, short_ak_old500=False):
    ms, hz = [], []
    for k in ('rbf', 'ak'):
        for m in gc.EXT_METHODS + gc.CONF_BASE_METHODS:
            for idx, s in enumerate(SHAPES):
                for seed in range(3):
                    base_t = 40.0 + 0.5 * idx + 0.1 * seed
                    if m == 'gpmi1':
                        t90 = base_t + (gpmi_shift_rbf if k == 'rbf' else gpmi_shift_ak)
                        h_val = 0.18 if k == 'rbf' else 0.14
                    elif m == 'igreedy':
                        t90 = base_t
                        h_val = 0.21 if k == 'rbf' else 0.14
                    else:
                        t90 = base_t + 5.0
                        h_val = 0.23 if k == 'rbf' else 0.17
                    last_obs = 58.0 if (short_ak_old500 and k == 'ak' and m == 'old500@0' and idx == 0) else 60.0
                    ms.append(dict(
                        kernel=k, shape=s, seed=seed, method=m, last_observed=last_obs,
                        admin_censored=False, rec75=True, time75=t90 * 0.5,
                        rec90=True, time90=t90, rec95=False, time95=float('nan'),
                    ))
                    for d in range(1, 61):
                        if d <= last_obs:
                            hz.append(dict(kernel=k, shape=s, seed=seed, method=m, D=float(d),
                                           hellinger=h_val + 0.001 * idx))
    return ms, hz


def test_load_val_directions_matches_frozen_file():
    val_dirs = gc.load_val_directions(gc.DEFAULT_VAL_PRIMARY)
    assert len(val_dirs) == 12
    assert val_dirs[('rbf', 'gpmi1_vs_igreedy', 'RMDT90')]['val_reject'] is True
    assert val_dirs[('rbf', 'gpmi1_vs_igreedy', 'RMDT90')]['val_median'] < 0
    assert val_dirs[('ak', 'gpmi1_vs_igreedy', 'RMDT90')]['val_reject'] is False
    assert val_dirs[('ak', 'gpmi1_vs_igreedy', 'RMDT90')]['val_median'] > 0


def test_directional_confirmation_and_short_window_guard():
    val_dirs = gc.load_val_directions(gc.DEFAULT_VAL_PRIMARY)
    ms, hz = _synthetic_panel(gpmi_shift_rbf=-15.0, gpmi_shift_ak=-5.0, short_ak_old500=True)
    res = gc.analyse_conf(ms, hz, val_dirs, n_boot=100)
    assert res['summary']['rbf_all_6_confirmed'] is True
    prim = {(r['kernel'], r['effect'], r['endpoint']): r for r in res['e18_conf_primary']}
    assert prim[('rbf', 'gpmi1_vs_igreedy', 'RMDT90')]['status'] == 'confirmed'
    assert prim[('ak', 'gpmi1_vs_igreedy', 'RMDT90')]['status'] == 'contradicted'
    # Short window on ak old500@0 forces conservative p_two == 1.0 on H_mean and H_60
    expl = {(r['kernel'], r['effect'], r['endpoint']): r for r in res['e18_conf_exploratory']}
    assert expl[('ak', 'gpmi1_vs_old500@0', 'H_mean')]['short_window_missions'] == 3
    assert expl[('ak', 'gpmi1_vs_old500@0', 'H_mean')]['p_two'] == 1.0
    assert expl[('ak', 'gpmi1_vs_old500@0', 'H_60')]['p_two'] == 1.0
    # The guard follows the window: H_late (41-60) is cut, H_early and H_mid are complete
    assert expl[('ak', 'gpmi1_vs_old500@0', 'H_late')]['p_two'] == 1.0
    for e in ('H_early', 'H_mid'):
        row = expl[('ak', 'gpmi1_vs_old500@0', e)]
        assert row['short_window_missions'] == 0 and row['p_two'] < 0.05


def test_protocol_check_rejects_wrong_shape_set():
    man_a = {'identity': {'config': {'shape_set': 'VAL', 'obstacles': 'none'}, 'code': {}, 'checkpoints': {}}}
    man_b = {'identity': {'config': {'shape_set': 'CONF25', 'obstacles': 'none',
                                     'extension': {'version': 'gpmi_v1', 'methods': {'gpmi1': 1, 'gpmi4': 4}, 'headings': 32}},
                          'code': {}, 'checkpoints': {}}}
    cfg = {'d_max': 60, 'step': 1, 'ak_rule': 'causal', 'href_sha256': 'abc'}
    with pytest.raises(ValueError):
        gc.check_protocol_conf(man_a, man_b, cfg, cfg)


def test_classify_status_rules():
    assert gc.classify_status(-5.0, True, -4.0, True, 0.001) == 'confirmed'
    assert gc.classify_status(-5.0, False, -4.0, True, 0.001) == 'conf_only'
    assert gc.classify_status(-5.0, True, +3.0, False, 0.01) == 'contradicted'
    assert gc.classify_status(-5.0, True, +3.0, False, 0.20) == 'not_confirmed'


def test_mission_e_arclen_60_matches_stored_e16_truth():
    e16 = gc.base.RUNS_ROOT / 'e1_6_conf'
    et_csv = e16 / 'analysis' / 'stats_truth' / 'e_truth.csv'
    if not et_csv.exists():
        pytest.skip('e1_6_conf e_truth.csv not present')
    import json
    from research_2026_12 import run_blind_missions as rbm
    import solver_adapters as sa
    cfg = json.loads((e16 / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
    row = next(r for r in gc.base.read_csv(et_csv) if r['kernel'] == 'rbf' and r['method'] == 'igreedy')
    phi = dict(rbm.load_shape_set('CONF25', [row['shape']], cfg['sensor']['truth_res']))[row['shape']]
    got = gc.mission_e_arclen_60(e16, [row], {row['shape']: sa.compute_phi_k(phi)})
    expected = float(np.log(float(row['Earc_60'])))
    assert got[('rbf', 'igreedy')][(row['shape'], int(row['seed']))] == pytest.approx(expected, abs=1e-12)
