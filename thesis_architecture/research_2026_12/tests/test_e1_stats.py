"""Synthetic checks of analyze_e1_stats (E1.3a), no archive or GPU access."""
import csv
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import analyze_e1_stats as s  # noqa: E402

SHAPES = ('A', 'greek_upper_0', 'B', 'C', 'D', 'E', 'F')
METHODS = {'dit630+A25': 20., 'old500+A25': 25., 'lin+A100': 30., 'lawn': 40., 'igreedy': 35.}


def _mission(kernel, shape, seed, method, t90):
    rec = t90 < 60
    row = dict(kernel=kernel, shape=shape, seed=seed, method=method, r_dmax=0.95 if rec else 0.5,
               r_gt1=False, admin_censored=False, final_cum_dist=61.0, budget_conforming_frac=1.0)
    for tag, t in (('75', t90 / 2), ('90', t90), ('95', min(t90 * 1.5, 60.))):
        row[f'rec{tag}'] = bool(t < 60)
        row[f'time{tag}'] = float(min(t, 60.))
    for D in s.TABLE_HORIZONS:
        row[f'H_{D}'] = 0.5 / (1 + D / t90)
    return row


def _missions():
    rows = []
    for kernel in s.KERNELS:
        for i, shape in enumerate(SHAPES):
            for seed in range(3):
                for method, t in METHODS.items():
                    jitter = 0.1 * i + 0.05 * seed
                    rows.append(_mission(kernel, shape, seed, method, t + jitter))
    return rows


def test_two_step_merges_duplicate_density_with_equal_weight():
    values = {('A', 0): 1., ('A', 1): 3., ('greek_upper_0', 0): 6., ('B', 0): 5.}
    units, v, n = s.two_step_unit_means(values, {'greek_upper_0': 'A'})
    assert units == ['A', 'B'] and n == [2, 1]
    assert v[0] == pytest.approx((2. + 6.) / 2) and v[1] == 5.


def test_unpaired_keys_raise():
    with pytest.raises(ValueError, match='unpaired'):
        s.paired_unit_diffs({('A', 0): 1.}, {('A', 1): 1.}, {})


def test_rmdt_counts_unrecovered_runs_with_dmax():
    fn = s.rmdt_value('90', 60.)
    assert fn(dict(rec90=True, time90=12.)) == 12.
    # Unrecovered runs enter with D_max; they are never dropped from the average.
    assert fn(dict(rec90=False, time90=60.)) == 60.
    times = [fn(dict(rec90=r, time90=t)) for r, t in ((True, 10.), (False, 60.))]
    assert np.mean(times) == 35.


def test_primary_family_has_ten_holm_tests_and_correct_sign():
    rows = s.primary_family(_missions(), 60., {'greek_upper_0': 'A'}, n_boot=500)
    assert len(rows) == 10 and {r['family_size'] for r in rows} == {10}
    by = {(r['kernel'], r['method_a'], r['method_b']): r for r in rows}
    r = by['rbf', 'dit630+A25', 'lin+A100']
    # 6 units (A and greek_upper_0 merged), every unit 10 m better for dit630+A25.
    assert r['n_units'] == 6 and r['median_diff'] == pytest.approx(-10.)
    assert r['frac_a_better'] == 1.0 and r['p_holm'] >= r['p']
    assert by['ak', 'lin+A100', 'lawn']['median_diff'] == pytest.approx(-10.)


def _write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_main_end_to_end(tmp_path):
    missions = _missions()
    horizons, rounds = [], []
    for m in missions:
        for D in range(0, 61):
            horizons.append(dict(kernel=m['kernel'], shape=m['shape'], seed=m['seed'],
                                 method=m['method'], D=float(D),
                                 hellinger=0.5 / (1 + D / m['time90']),
                                 belief_change=0.1 / (1 + D)))
        for rnd in range(3):
            rounds.append(dict(kernel=m['kernel'], shape=m['shape'], seed=m['seed'],
                               method=m['method'], round=rnd, realized_len=5., info_gain=2.,
                               info_gain_per_m=0.4, belief_change_per_m=0.01,
                               hellinger_drop_per_m=0.02, info_gain_per_s=1.,
                               hellinger_drop_per_s=0.1, t_plan=1., contended=(rnd == 0)))
    for name, rows in (('missions', missions), ('horizons', horizons), ('rounds_info', rounds)):
        _write(tmp_path / f'{name}.csv', rows)
    out = tmp_path / 'stats'
    assert s.main(['--analysis_dir', str(tmp_path), '--out', str(out), '--n_boot', '200']) == 0
    f1 = list(csv.DictReader((out / 'f1_primary_contrasts.csv').open(encoding='utf-8')))
    assert len(f1) == 10
    best = list(csv.DictReader((out / 'best_per_horizon.csv').open(encoding='utf-8')))
    assert {r['method'] for r in best if r['rank'] == '1'} == {'dit630+A25'}
    rr = list(csv.DictReader((out / 'round_info_by_method.csv').open(encoding='utf-8')))
    # Round 0 is contended everywhere: per-second values must be NaN there, per-metre not.
    r0 = next(r for r in rr if r['round'] == '0')
    assert r0['info_gain_per_s_median'] == 'nan' and float(r0['info_gain_per_m_median']) == pytest.approx(0.4)
    cfg = json.loads((out / 'stats_config.json').read_text(encoding='utf-8'))
    assert cfg['status'].startswith('pending review')
    for fig in ('survival_r90.png', 'hellinger_median_ci.png', 'info_gain.png'):
        assert (out / fig).stat().st_size > 0


def test_incomplete_factorial_is_refused(tmp_path):
    missions = [m for m in _missions() if not (m['method'] == 'lawn' and m['shape'] == 'B')]
    _write(tmp_path / 'missions.csv', missions)
    for name in ('horizons', 'rounds_info'):
        (tmp_path / f'{name}.csv').write_text('kernel\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='incomplete'):
        s.main(['--analysis_dir', str(tmp_path), '--out', str(tmp_path / 'o')])
