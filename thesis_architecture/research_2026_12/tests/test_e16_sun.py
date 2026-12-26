"""CPU unit tests for analyze_e16_sun.py (E1.6-Sun CONF25 confirmation & S20 budget ablation)."""
from __future__ import annotations

import csv
import json
import pathlib
import sys

import numpy as np
import pytest

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent.parent))
from research_2026_12 import analyze_e16_sun as mod  # noqa: E402


CONF25_SHAPES = (
    [f'conf_U041{i}' for i in range(8)]
    + [f'conf_gmm_90000{i}' for i in range(2)]
    + [f'conf_gmm_complex_90000{i}' for i in range(2, 6)]
    + [f'conf_ana_poly_90000{i}' for i in range(6, 9)]
    + [f'conf_ana_poly_complex_9000{i}' for i in range(9, 13)]
    + [f'conf_organic_9000{i}' for i in range(13, 17)]
)


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _make_run(
    run_dir: pathlib.Path,
    methods: tuple[str, ...],
    rmdt_map: dict[tuple[str, str], float],
    et_map: dict[tuple[str, str], float],
    tplan_map: dict[tuple[str, str], float],
    is_ext: bool = False,
    short_key: tuple[str, str, str, int] | None = None,
    href_sha: str = 'href123',
) -> None:
    fp = 'fp_ext' if is_ext else 'fp_base'
    cfg = dict(shape_set='CONF25', d_max=60.0, seg_budget=5.0)
    if is_ext:
        cfg['extension'] = dict(version='blind_extensions_v1')
    manifest = dict(
        fingerprint=fp,
        identity=dict(config=cfg, checkpoints=dict(dit630='abc'), code=dict(a='111')),
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    adir = run_dir / 'analysis'
    adir.mkdir(parents=True, exist_ok=True)
    acfg = dict(version='1', d_max=60, step=1, ak_rule='causal', gp_noise=0.05,
                lengthscale=0.08, href_sha=href_sha, fingerprint=fp)
    (adir / 'analysis_config.json').write_text(json.dumps(acfg), encoding='utf-8')

    m_rows, h_rows, r_rows, et_rows = [], [], [], []
    rng = np.random.default_rng(123 if is_ext else 456)
    for k in ('rbf', 'ak'):
        for m in methods:
            for sh_idx, sh in enumerate(CONF25_SHAPES):
                for s in range(3):
                    is_short = (short_key == (k, m, sh, s))
                    last_obs = 55 if is_short else 60
                    t90 = min(60.0, max(5.0, rmdt_map[k, m] + 0.1 * sh_idx + float(rng.normal(0, 0.2))))
                    rec90 = (not is_short) and (t90 < 60.0)
                    m_rows.append(dict(
                        kernel=k, shape=sh, seed=s, method=m,
                        H0=0.6, H_ref=0.1, H_at_0=0.6, r_dmax=0.92 if rec90 else 0.80, r_max=0.95, r_gt1=False,
                        rec75=(not is_short), time75=min(20.0, t90) if not is_short else 60.0,
                        first75=min(20.0, t90), rec75_sens=(not is_short),
                        rec90=rec90, time90=t90 if rec90 else 60.0, first90=t90 if rec90 else 60.0, rec90_sens=rec90,
                        rec95=False, time95=60.0, first95=60.0, rec95_sens=False,
                        admin_censored=is_short, last_observed=last_obs,
                        H_10=0.4, rmse_10=0.2, H_20=0.3, rmse_20=0.15, H_30=0.25, rmse_30=0.12,
                        H_45=0.2, rmse_45=0.1, H_60=0.15 if not is_short else float('nan'),
                        rmse_60=0.08 if not is_short else float('nan'),
                        n_rounds=13, final_cum_dist=58.0 if is_short else 62.0, n_obs=780,
                        budget_conforming_frac=1.0, wall_s=30.0, stop_reason='d_max', contended=False,
                    ))
                    for d in range(61):
                        h_val = (0.6 - 0.007 * d) if d <= last_obs else float('nan')
                        h_rows.append(dict(kernel=k, shape=sh, seed=s, method=m, D=d, hellinger=h_val))
                    r_rows.append(dict(kernel=k, shape=sh, seed=s, method=m, round=0, t_plan=tplan_map[k, m]))
                    et_val = float('nan') if is_short else max(0.5, et_map[k, m] + 0.02 * sh_idx)
                    et_rows.append(dict(kernel=k, method=m, shape=sh, seed=s, Earc_60=et_val))
    _write_csv(adir / 'missions.csv', m_rows)
    _write_csv(adir / 'horizons.csv', h_rows)
    _write_csv(adir / 'rounds_info.csv', r_rows)
    _write_csv(adir / 'stats_truth' / 'e_truth.csv', et_rows)


def _default_maps():
    rmdt = {
        ('rbf', 'dit630+S60'): 36.0, ('ak', 'dit630+S60'): 28.0,
        ('rbf', 'dit630+S20'): 40.0, ('ak', 'dit630+S20'): 31.0,
        ('rbf', 'lin+S60'):    44.0, ('ak', 'lin+S60'):    33.0,
        ('rbf', 'dit630@0'):   47.0, ('ak', 'dit630@0'):   34.0,
        ('rbf', 'dit630+A25'): 54.0, ('ak', 'dit630+A25'): 44.0,
        ('rbf', 'igreedy'):    46.0, ('ak', 'igreedy'):    29.0,
        ('rbf', 'lawn'):       58.0, ('ak', 'lawn'):       46.0,
        ('rbf', 'lin+A100'):   56.0, ('ak', 'lin+A100'):   45.0,
    }
    et = {
        ('rbf', 'dit630+S60'): 7.5,  ('ak', 'dit630+S60'): 3.8,
        ('rbf', 'dit630+S20'): 8.5,  ('ak', 'dit630+S20'): 4.4,
        ('rbf', 'lin+S60'):    11.0, ('ak', 'lin+S60'):    6.5,
        ('rbf', 'dit630@0'):   10.0, ('ak', 'dit630@0'):   5.0,
        ('rbf', 'dit630+A25'): 10.5, ('ak', 'dit630+A25'): 6.0,
        ('rbf', 'igreedy'):    24.0, ('ak', 'igreedy'):    15.0,
        ('rbf', 'lawn'):       26.0, ('ak', 'lawn'):       17.0,
        ('rbf', 'lin+A100'):   13.0, ('ak', 'lin+A100'):   7.5,
    }
    tp = {
        ('rbf', 'dit630+S60'): 2.40, ('ak', 'dit630+S60'): 2.50,
        ('rbf', 'dit630+S20'): 1.00, ('ak', 'dit630+S20'): 1.05,
        ('rbf', 'lin+S60'):    2.00, ('ak', 'lin+S60'):    2.10,
        ('rbf', 'dit630@0'):   0.45, ('ak', 'dit630@0'):   0.50,
        ('rbf', 'dit630+A25'): 0.70, ('ak', 'dit630+A25'): 0.75,
        ('rbf', 'igreedy'):    0.25, ('ak', 'igreedy'):    0.25,
        ('rbf', 'lawn'):       0.01, ('ak', 'lawn'):       0.01,
        ('rbf', 'lin+A100'):   0.60, ('ak', 'lin+A100'):   0.65,
    }
    return rmdt, et, tp


def test_end_to_end_confirmation_and_outputs(tmp_path):
    rmdt, et, tp = _default_maps()
    base_dir = tmp_path / 'e1_6_conf'
    ext_dir = tmp_path / 'e1_6_sun_conf'
    out_dir = tmp_path / 'out'
    _make_run(base_dir, mod.BASE_METHODS, rmdt, et, tp, is_ext=False)
    _make_run(ext_dir, mod.SUN_METHODS, rmdt, et, tp, is_ext=True)

    diag = mod.analyse(base_dir, ext_dir, out_dir, n_boot=400)
    assert diag['n_shapes'] == 25
    assert sum(diag['family_counts'].values()) == 25
    assert diag['verdict']['confirm_sun_breakthrough'] is True
    assert diag['verdict']['confirm_s20_fast_preset'] is True
    assert diag['verdict']['s60_beats_igreedy_rbf'] is True

    for fname in ('f_sun_rmdt.csv', 'f_sun_etruth.csv', 'f_sun_s20.csv',
                  'secondary_contrasts.csv', 'method_summary.csv', 'by_family.csv',
                  'e16_sun_diagnostics.json', 'fig_e1_6_sun_conf.png'):
        assert (out_dir / fname).is_file()

    with (out_dir / 'f_sun_rmdt.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 7
    assert all(int(r['family_size']) == 7 and int(r['n_units']) == 25 for r in rows)
    assert all(r['reject_holm'] == 'True' for r in rows)

    # every shape family must appear, with 2 kernels x 4 contrasts each
    with (out_dir / 'by_family.csv').open(encoding='utf-8') as f:
        fam_rows = list(csv.DictReader(f))
    assert {r['family'] for r in fam_rows} == set(diag['family_counts']) == set(mod.FAMILIES_ORDER)
    assert len(fam_rows) == 32


def test_short_window_conservative_p1_guard(tmp_path):
    rmdt, et, tp = _default_maps()
    base_dir = tmp_path / 'e1_6_conf'
    ext_dir = tmp_path / 'e1_6_sun_conf'
    out_dir = tmp_path / 'out'
    _make_run(base_dir, mod.BASE_METHODS, rmdt, et, tp, is_ext=False)
    _make_run(ext_dir, mod.SUN_METHODS, rmdt, et, tp, is_ext=True,
              short_key=('ak', 'dit630+S60', 'conf_organic_900013', 0))

    diag = mod.analyse(base_dir, ext_dir, out_dir, n_boot=200)
    with (out_dir / 'f_sun_etruth.csv').open(encoding='utf-8') as f:
        rows = {(r['kernel'], r['method_a'], r['method_b']): r for r in csv.DictReader(f)}
    ak_row = rows['ak', 'dit630+S60', 'dit630@0']
    assert int(ak_row['incomplete_units']) == 1
    assert float(ak_row['p_observed']) < 0.01
    assert float(ak_row['p_conservative']) == 1.0
    assert ak_row['reject_holm'] == 'False'
    assert diag['verdict']['etruth_4of4_confirmed'] is False
    assert diag['verdict']['confirm_sun_breakthrough'] is False


def test_incompatible_href_refused(tmp_path):
    rmdt, et, tp = _default_maps()
    base_dir = tmp_path / 'e1_6_conf'
    ext_dir = tmp_path / 'e1_6_sun_conf'
    _make_run(base_dir, mod.BASE_METHODS, rmdt, et, tp, is_ext=False, href_sha='aaa')
    _make_run(ext_dir, mod.SUN_METHODS, rmdt, et, tp, is_ext=True, href_sha='bbb')
    with pytest.raises(ValueError, match='different settings or H_ref'):
        mod.analyse(base_dir, ext_dir, tmp_path / 'out', n_boot=100)


def test_s20_speedup_criterion_fails_when_too_slow(tmp_path):
    rmdt, et, tp = _default_maps()
    tp['ak', 'dit630+S20'] = 2.10  # only 16% faster than 2.50 (< 40% requirement)
    base_dir = tmp_path / 'e1_6_conf'
    ext_dir = tmp_path / 'e1_6_sun_conf'
    _make_run(base_dir, mod.BASE_METHODS, rmdt, et, tp, is_ext=False)
    _make_run(ext_dir, mod.SUN_METHODS, rmdt, et, tp, is_ext=True)
    diag = mod.analyse(base_dir, ext_dir, tmp_path / 'out', n_boot=200)
    assert diag['verdict']['s20_fast_enough_ge40pct'] is False
    assert diag['verdict']['confirm_s20_fast_preset'] is False


def test_real_schema_compatibility():
    """Read-only check that real e1_6_conf rounds_info, cached e_truth and npz E_truth match bit-for-bit."""
    from research_2026_12 import analyze_e1_stats as base
    conf_dir = pathlib.Path(base.RUNS_ROOT) / 'e1_6_conf'
    if not (conf_dir / 'analysis' / 'rounds_info.csv').is_file():
        pytest.skip('e1_6_conf analysis not present')
    missions = [m for m in base.read_csv(conf_dir / 'analysis' / 'missions.csv') if m['method'] in mod.BASE_METHODS]
    rounds = [r for r in base.read_csv(conf_dir / 'analysis' / 'rounds_info.csv') if r['method'] in mod.BASE_METHODS]
    pt = mod.compute_plan_times(rounds, missions)
    assert ('ak', 'dit630@0') in pt and pt['ak', 'dit630@0']['t_plan_med_clean'] > 0
    sample = missions[:2]
    et_cached = mod.load_or_compute_e_truth(conf_dir, sample, use_cache=True)
    et_direct = mod.load_or_compute_e_truth(conf_dir, sample, use_cache=False)
    for m in sample:
        key = (m['kernel'], m['method'], m['shape'], int(m['seed']))
        assert np.isfinite(et_cached[key]) and np.isfinite(et_direct[key])
        assert abs(et_cached[key] - et_direct[key]) == 0.0
