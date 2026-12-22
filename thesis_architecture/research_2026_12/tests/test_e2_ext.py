"""Tests of the E2.3/E2.6 analysis on synthetic panels with known effects."""
import json
import math

import pytest

from research_2026_12 import analyze_e2_ext as ext

SHAPES = ['A', 'greek_upper_0'] + [f's{i}' for i in range(10)]
NETS = ext.NETS


def _row(shape, method, energy, seed=0, layout='none', pool=16, steps=16, stage='S3', solver='adam', it=25, ok=True):
    return dict(shape=shape, seed=str(seed), layout=layout, method=method, pool=str(pool), steps=str(steps),
                stage=stage, solver=solver, iterations=str(it), E_arclen=str(energy), E_param=str(energy),
                feasible=str(ok), collision=str(not ok), length='3', jerk_constant='1', jerk_param='1',
                correction='0', polish_seconds='0', polish_grad_calls='0', raw_start_error='0',
                log_ratio_E_arclen='0.5', log_ratio_E_param='')


def _states(shape, method, energy, raw='S1', **kw):
    return [_row(shape, method, energy, stage=raw, solver='none', it=0, **kw)] + [
        _row(shape, method, energy, it=i, **kw) for i in (25, 100, 1000)]


def _steps(factor16):
    rows = []
    for i, shape in enumerate(SHAPES):
        for m in NETS:
            for seed in range(3):
                e = 1 + .1*i + .01*seed
                for s in (16, 100):
                    f = factor16*(1 + .001*i) if s == 16 else 1
                    rows += [_row(shape, m, e*f, seed=seed, steps=s), _row(shape, m, e*f, seed=seed, steps=s,
                                                                          stage='S1', solver='none', it=0)]
            for n, f in ((1, 2.), (4, 1.05), (64, 1.)):       # one start only, N = 16 comes from the step grid
                rows += [_row(shape, m, (1+.1*i)*f, pool=n), _row(shape, m, (1+.1*i)*f, pool=n, stage='S1',
                                                                 solver='none', it=0)]
    return rows


def test_step_noninferiority_uses_the_margin_not_zero():
    good = ext.steps_primary(_steps(1.02))
    assert len(good) == 3 and all(r['reject_holm'] and r['n_units'] == 11 for r in good)
    assert good[0]['factor'] == pytest.approx(1.02, rel=.01)
    assert not any(r['reject_holm'] for r in ext.steps_primary(_steps(1.2)))


def test_pool_rule_picks_smallest_saturated_pool():
    table = ext.grid_table(_steps(1.0))
    assert {r['pool'] for r in ext.pool_rule(table)} == {4}
    one = next(r for r in table if r['kind'] == 'vs_pool_64' and r['pool'] == 1)
    assert one['factor'] == pytest.approx(2) and one['n_pairs'] == len(SHAPES)
    worse = [dict(r, factor_hi=2.) if r['method'] == 'dit630' else r for r in table]
    assert ext.pool_rule(worse)[0]['pool'] == 'no saturation below 64'
    no64 = [r for r in table if r['kind'] != 'vs_pool_64']
    assert ext.pool_rule(no64)[0]['pool'] == 'N = 64 not run'


def _stress():
    effect = dict(old500=1.5, dit630=.5, unet630=1., tsp_fill=1., ray=3.)
    rows = []
    for fam in ('far', 'rings'):
        for inst in range(6):
            for k, level in enumerate(('d0.45', 'd0.6', 'd0.8')):
                for m, f in effect.items():
                    for pool in (1, 16):
                        rows += _states(f'stress_{fam}_{level}_s{inst}', m, f*(1+k+.1*inst), pool=pool)
    return rows


def test_ood_unit_is_family_and_instance():
    prim = ext.ood_primary(_stress())
    assert len(prim) == 6 and all(r['n_units'] == 12 and r['n_pairs'] == 36 for r in prim)
    by = {(r['a'], r['pool']): r for r in prim}
    assert by['dit630', 1]['factor'] == pytest.approx(.5) and by['dit630', 1]['reject_holm']
    assert by['old500', 16]['factor'] == pytest.approx(1.5) and by['unet630', 16]['p'] == 1
    assert by['dit630', 1]['family_ci_hi'] == pytest.approx(.5)
    groups = {r['group'] for r in ext.ood_table(_stress())}
    assert {'all', 'far', 'rings', 'far/d0.6'} <= groups
    with pytest.raises(ValueError, match='not a stress shape'):
        ext.stress_unit('A')


@pytest.mark.parametrize('ok_a,ok_b,e_a,e_b,score', [
    (True, False, 9, 1, 1), (False, True, 1, 9, -1), (False, False, 1, 9, 0), (True, True, 1, 9, 1),
    (True, True, 9, 1, -1), (True, True, 2, 2, 0)])
def test_win_score(ok_a, ok_b, e_a, e_b, score):
    assert ext.win_score(_row('A', 'x', e_a, ok=ok_a), _row('A', 'y', e_b, ok=ok_b)) == score


def _obstacles(layouts=ext.LAYOUTS):
    rows = []
    for i, shape in enumerate(SHAPES):
        for lay in layouts:
            for m, f, ok in (('dit630', .5, True), ('old500', .1, False), ('unet630', 1., True), ('tsp_fill', 1., True),
                             ('ray', 5., False)):
                for pool in (1, 16):
                    rows += _states(shape, m, f*(1+.1*i), 'S2', layout=lay, pool=pool, ok=ok)
    return rows


def test_infeasible_low_energy_never_wins():
    by = {(r['a'], r['pool']): r for r in ext.obs_primary(_obstacles())}
    assert len(by) == 6
    assert by['dit630', 1]['median_diff'] == 1 and by['dit630', 1]['better_units'] == 11
    assert by['dit630', 16]['factor'] == pytest.approx(.5)
    assert by['old500', 1]['median_diff'] == -1 and by['old500', 1]['feasible_a'] == 0
    assert 'factor' not in by['old500', 1] and by['unet630', 1]['p'] == 1
    with pytest.raises(ValueError, match='needs all layouts'):
        ext.obs_primary(_obstacles(ext.LAYOUTS[:3]))


@pytest.mark.parametrize('mode,rows', [('steps', _steps(1.02)), ('ood', _stress()), ('obs', _obstacles())])
def test_cli_writes_new_directory_and_refuses_incomplete_runs(tmp_path, monkeypatch, mode, rows):
    run = tmp_path / 'r'
    run.mkdir()
    monkeypatch.setattr(ext, 'RUNS', tmp_path)
    ext.write(run / 'curves.csv', rows)
    (run / 'status.json').write_text(json.dumps(dict(total_cells=2, complete_cells=1)))
    args = [mode, '--runs', 'r', '--out', str(tmp_path / 'out')]
    with pytest.raises(SystemExit, match='incomplete'):
        ext.main(args)
    (run / 'status.json').write_text(json.dumps(dict(total_cells=2, complete_cells=2)))
    assert ext.main(args) == 0
    arms = ext.read(tmp_path / 'out/arms.csv')
    assert float(arms[0]['ratio_E_arclen']) == pytest.approx(math.exp(.5)) and arms[0]['n_reference_E_param'] == '0'
    with pytest.raises(FileExistsError):
        ext.main(args)
    with pytest.raises(ValueError, match='duplicate'):
        ext.load(['r', 'r'])
