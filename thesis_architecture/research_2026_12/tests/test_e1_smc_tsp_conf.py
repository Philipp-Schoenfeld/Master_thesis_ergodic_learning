"""Tests for E1.9-CONF. The CONF25 run is replaced by relabelled E1.6 missions (igreedy -> tsp_ucb, lawn -> smc)."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research_2026_12 import analyze_e1_smc_tsp_conf as cf  # noqa: E402

RELABEL = {'igreedy': 'tsp_ucb', 'lawn': 'smc'}
RUN = 'e1_9_smc_tsp_conf'
needs_runs = pytest.mark.skipif(
    not (cf.base.RUNS_ROOT / 'e1_6_conf' / 'analysis' / 'horizons.csv').is_file(), reason='run data not present')


def relabel(rows):
    return [dict(r, method=RELABEL[r['method']]) for r in rows if r['method'] in RELABEL]


@pytest.fixture
def surrogate(monkeypatch):
    read_run, read_csv, arclen = cf.fac.read_run, cf.base.read_csv, cf.gc.mission_e_arclen_60

    def fake_run(run):
        if run != RUN:
            return read_run(run)
        man, cfg, ms, hz = copy.deepcopy(read_run('e1_6_conf'))
        man['identity']['config']['extension'] = cf.runner_extension()
        return man, cfg, relabel(ms), relabel(hz)

    def fake_csv(path):
        if RUN in str(path):
            return relabel(read_csv(Path(str(path).replace(RUN, 'e1_6_conf'))))
        return read_csv(path)

    def fake_arclen(run_dir, missions, coeffs):
        if run_dir.name != RUN:
            return arclen(run_dir, [m for m in missions if m['shape'] == missions[0]['shape']], coeffs)
        back = {v: k for k, v in RELABEL.items()}
        ms = [dict(m, method=back[m['method']]) for m in missions if m['shape'] == missions[0]['shape']]
        return {(k, RELABEL[m]): d for (k, m), d in arclen(run_dir.with_name('e1_6_conf'), ms, coeffs).items()}

    monkeypatch.setattr(cf.fac, 'read_run', fake_run)
    monkeypatch.setattr(cf.base, 'read_csv', fake_csv)
    monkeypatch.setattr(cf.gc, 'mission_e_arclen_60', fake_arclen)
    monkeypatch.setattr(cf, 'sun_ready', lambda: False)


@needs_runs
def test_whole_analysis_on_relabelled_missions(surrogate, tmp_path):
    assert cf.main(['analyse', '--out', str(tmp_path), '--n_boot', '200']) == 0
    read = cf.base.read_csv
    rows = {(r['kernel'], r['method'], r['reference'], r['endpoint']): r
            for r in read(tmp_path / 'e19_conf_families.csv')}
    assert len(rows) == 24 and {r['family_size'] for r in rows.values()} == {6}
    known = {(r['kernel'], r['endpoint']): r['median_diff']
             for r in read(cf.base.RUNS_ROOT / 'e1_8_gpmi_conf/analysis/gpmi_conf/e18_conf_primary.csv')
             if r['effect'] == 'gpmi1_vs_igreedy'}
    for k in cf.base.KERNELS:
        for e in cf.fac.PRIMARY:
            same = rows[k, 'tsp_ucb', 'igreedy', e]
            assert same['median_diff'] == 0 and same['p'] == 1 and same['status'] == 'not_confirmed'
            assert rows[k, 'tsp_ucb', 'gpmi1', e]['median_diff'] == pytest.approx(-known[k, e], abs=1e-9)
    # The VAL median of smc vs dit630@0 is zero for RBF/RMDT90, so the position stays in the family with p = 1.
    blocked = rows['rbf', 'smc', 'dit630@0', 'RMDT90']
    assert blocked['direction'] == 'none' and blocked['p'] == 1
    truth = {(r['kernel'], r['reference']): r for r in read(tmp_path / 'e19_conf_exploratory.csv')
             if (r['method'], r['endpoint']) == ('tsp_ucb', 'log_E_truth_60')}
    # Stored E_truth of igreedy and the value recomputed from its path agree.
    assert abs(truth['rbf', 'igreedy']['factor_median'] - 1) < 1e-9
    assert {r['method'] for r in read(tmp_path / 'e19_conf_rates.csv')} >= {'smc', 'tsp_ucb', 'gpmi1', 'igreedy'}


@needs_runs
def test_other_tour_parameters_are_refused(surrogate, monkeypatch):
    monkeypatch.setattr(cf, 'runner_extension', lambda: {})
    good = cf.fac.read_run

    def wrong(run):
        out = good(run)
        if run == RUN:
            out[0]['identity']['config']['extension'] = dict(tsp_n_points=20)
        return out

    monkeypatch.setattr(cf.fac, 'read_run', wrong)
    with pytest.raises(ValueError, match='parameters'):
        cf.load_runs(cf.CONF_RUNS, 'CONF25')


def test_registered_extension_matches_runner():
    from types import SimpleNamespace
    from unittest.mock import patch
    with patch.object(cf.runner, '_base_config', lambda a: {}):
        assert cf.runner.protocol_config(SimpleNamespace())['extension'] == cf.runner_extension()


@needs_runs
def test_frozen_directions_match_the_reported_val_tables():
    d = cf.load_directions(cf.DIRECTIONS)
    reg = cf.base.read_csv(cf.base.RUNS_ROOT / 'e1_9_smc_tsp_val/analysis/smc_tsp/e19_primary.csv')
    for r in reg:
        got = d['smc', r['kernel'], r['effect'].split('_vs_')[1], r['endpoint']]
        assert got['median_diff'] == pytest.approx(r['median_diff'], abs=1e-10)
        assert got['reject_holm'] == r['reject_holm']
    best = cf.base.read_csv(cf.base.RUNS_ROOT.parent / 'e1_9_smc_tsp/supplement/vs_best.csv')
    for r in best:
        for f in ('tsp', 'sun'):
            key = f, r['kernel'], r['reference'], r['endpoint']
            if r['method'] == 'tsp_ucb' and key in d:
                assert d[key]['median_diff'] == pytest.approx(r['median'], abs=1e-10)


def synthetic(shift, last=60):
    values = {}
    for k in cf.base.KERNELS:
        for m in ('tsp_ucb', 'dit630@0', 'igreedy', 'gpmi1'):
            keys = [(f's{i}', j) for i in range(25) for j in range(3)]
            v = {key: 30.0 + (shift * (1 + 0.01 * n) if m == 'tsp_ucb' else 0) for n, key in enumerate(keys)}
            values[k, m] = dict(RMDT90=v, H_mean=v, last={key: 60 for key in keys})
        values[k, 'tsp_ucb']['last']['s0', 0] = last
    return values


def directions(sign):
    return {('tsp', k, b, e): dict(median_diff=sign, reject_holm=True) for k in cf.base.KERNELS
            for b in cf.FAMILIES['tsp'][1] for e in cf.fac.PRIMARY}


@pytest.mark.parametrize('shift,sign,status', [(-5, -1.0, 'confirmed'), (5, -1.0, 'contradicted'),
                                               (5, 1.0, 'confirmed'), (-5, 0.0, 'not_confirmed')])
def test_direction_comes_from_val(shift, sign, status):
    rows = cf.family_rows(synthetic(shift), {}, 50, ['tsp'], directions(sign))
    assert {r['status'] for r in rows} == {status}


def test_short_mission_blocks_only_the_h_window():
    rows = cf.family_rows(synthetic(-5, last=58), {}, 50, ['tsp'], directions(-1.0))
    for r in rows:
        assert r['short_window_missions'] == (1 if r['endpoint'] == 'H_mean' else 0)
        assert r['status'] == ('not_confirmed' if r['endpoint'] == 'H_mean' else 'confirmed')
        assert r['p_observed'] < 0.001


def test_unpaired_missions_are_refused():
    v = synthetic(-5)
    del v['rbf', 'igreedy']['last']['s3', 1]
    with pytest.raises(ValueError, match='unpaired'):
        cf.contrast(v, 'rbf', 'tsp_ucb', 'igreedy', 'RMDT90', {}, 50)


@needs_runs
def test_with_sun_branch_evaluates_all_three_families(monkeypatch, tmp_path):
    read_run, read_csv, arclen = cf.fac.read_run, cf.base.read_csv, cf.gc.mission_e_arclen_60
    sun_map = {'dit630@0': 'dit630+S60'}

    def fake_run(run):
        if run == RUN:
            man, cfg, ms, hz = copy.deepcopy(read_run('e1_6_conf'))
            man['identity']['config']['extension'] = cf.runner_extension()
            return man, cfg, relabel(ms), relabel(hz)
        if run == 'e1_6_sun_conf':
            man, cfg, ms, hz = copy.deepcopy(read_run('e1_6_conf'))
            man['identity']['config']['extension'] = dict(version='blind_extensions_v1')
            return (man, cfg,
                    [dict(r, method=sun_map[r['method']]) for r in ms if r['method'] in sun_map],
                    [dict(r, method=sun_map[r['method']]) for r in hz if r['method'] in sun_map])
        return read_run(run)

    def fake_csv(path):
        s = str(path)
        if RUN in s:
            return relabel(read_csv(Path(s.replace(RUN, 'e1_6_conf'))))
        if 'e1_6_sun_conf' in s:
            return [dict(r, method=sun_map[r['method']])
                    for r in read_csv(Path(s.replace('e1_6_sun_conf', 'e1_6_conf'))) if r['method'] in sun_map]
        return read_csv(path)

    def fake_arclen(run_dir, missions, coeffs):
        if run_dir.name == RUN:
            back = {v: k for k, v in RELABEL.items()}
            ms = [dict(m, method=back[m['method']]) for m in missions if m['shape'] == missions[0]['shape']]
            return {(k, RELABEL[m]): d for (k, m), d in arclen(run_dir.with_name('e1_6_conf'), ms, coeffs).items()}
        if run_dir.name == 'e1_6_sun_conf':
            ms = [dict(m, method='dit630@0') for m in missions if m['shape'] == missions[0]['shape']]
            return {(k, 'dit630+S60'): d for (k, m), d in arclen(run_dir.with_name('e1_6_conf'), ms, coeffs).items()}
        return arclen(run_dir, [m for m in missions if m['shape'] == missions[0]['shape']], coeffs)

    monkeypatch.setattr(cf.fac, 'read_run', fake_run)
    monkeypatch.setattr(cf.base, 'read_csv', fake_csv)
    monkeypatch.setattr(cf.gc, 'mission_e_arclen_60', fake_arclen)
    monkeypatch.setattr(cf, 'sun_ready', lambda: True)
    assert cf.main(['analyse', '--out', str(tmp_path), '--n_boot', '200']) == 0
    fam = read_csv(tmp_path / 'e19_conf_families.csv')
    sun_rows = [r for r in fam if r['family'] == 'sun']
    assert len(fam) == 28 and len(sun_rows) == 4 and {r['family_size'] for r in sun_rows} == {2}
    assert any(r['method'] == 'dit630+S60' for r in read_csv(tmp_path / 'e19_conf_rates.csv'))
