"""Tests of the E2.3/E2.6 analysis on synthetic panels with known effects."""
import itertools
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
    x = {(s, 0): math.log(.01*1.1) for s in SHAPES}
    assert ext.noninferior(x, dict.fromkeys(x, math.log(.01)))['p'] == 1.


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
    # Reduced synthetic panels test the writers only. Exercise the full input checks separately below.
    monkeypatch.setattr(ext, 'validate_panel', lambda *_: {})
    monkeypatch.setattr(ext, 'check_manifests', lambda *_: None)
    assert ext.main(args) == 0
    arms = ext.read(tmp_path / 'out/arms.csv')
    assert float(arms[0]['ratio_E_arclen']) == pytest.approx(math.exp(.5)) and arms[0]['n_reference_E_param'] == '0'
    with pytest.raises(FileExistsError):
        ext.main(args)
    with pytest.raises(ValueError, match='duplicate'):
        ext.load(['r', 'r'])


@pytest.mark.parametrize('mode,count', [('steps', 6750), ('ood', 27216), ('obs', 22800)])
def test_registered_grid_rejects_symmetric_losses(mode, count):
    shapes = ext.target_names(mode)
    if mode == 'ood':
        assert len({ext.stress_unit(s) for s in shapes}) == 42
    layouts = ext.LAYOUTS if mode == 'obs' else ['none']
    grid = [(p, s, j) for p in (1, 4, 16, 64) for s in (4, 8, 16, 32, 100)
            for j in range(3 if p == 16 else 1)] if mode == 'steps' else [(1, 16, 0), (16, 16, 0)]
    states = [(q, 'none', 0) for q in (['S0', 'S1', 'S2'] if mode == 'obs' else ['S0', 'S1'])]
    states += [('S3', 'adam', 25)] if mode == 'steps' else [
        ('S3', s, i) for s in ('adam', 'tsvec') for i in (5, 10, 25, 50, 100, 200, 500, 1000)]
    rows = [dict(_row(shape, m, 1., j, l, p, s, stage, solver, k),
                 start_x='0.5', start_y='0.2', tsvec_beta='100', tsvec_coupling='fixed')
            for shape, m, l, (p, s, j), (stage, solver, k) in itertools.product(
                shapes, NETS if mode == 'steps' else ext.ARMS, layouts, grid, states)]
    assert len(rows) == count
    ext.validate_panel(mode, rows)
    with pytest.raises(ValueError, match='incomplete'):
        ext.validate_panel(mode, [r for r in rows if r['shape'] != rows[0]['shape']])
    with pytest.raises(ValueError, match='unpaired'):
        ext.validate_panel(mode, [dict(rows[0], start_y='0.3'), *rows[1:]])
    if mode != 'steps':
        with pytest.raises(ValueError, match='TSVEC'):
            ext.validate_panel(mode, [dict(rows[0], tsvec_coupling='none'), *rows[1:]])


def test_timing_separates_steps_and_rejects_missing_repeat(tmp_path, monkeypatch):
    names = [f's{i}' for i in range(10)]
    monkeypatch.setattr(ext, 'target_names', lambda _: set(names))
    monkeypatch.setattr(ext, 'RUNS', tmp_path)
    starts = {(n, 0, 'none'): (.3, .5) for n in names}
    rows = [dict(shape=n, seed=0, start_x=.3, start_y=.5, layout='none', method=m, solver='adam',
                 iterations=k, pool=p, steps=s, repeat=j, measured_seconds=s+j)
            for n, m, k, p, s, j in itertools.product(names, NETS, (0, 25), (1, 16), ext.STEPS, range(3))]
    for run, data in [('all', rows), ('missing', rows[1:])]:
        (tmp_path / run).mkdir()
        (tmp_path / run / 'status.json').write_text(json.dumps(dict(total_cells=300, complete_cells=300)))
        ext.write(tmp_path / run / 'timing.csv', data)
    table = ext.step_times('all', starts)
    assert len(table) == 60 and all(r['median_s'] == r['steps'] + 1 and r['n'] == 10 for r in table)
    with pytest.raises(ValueError, match='incomplete timing'):
        ext.step_times('missing', starts)
    spec = {'identity': {'config': {'timing_wrapper_sha256': ext.file_sha256(
        ext._HERE / 'time_e26_steps_clean.py'), 'max_ratio': 2.0}}}
    (tmp_path / 'all' / 'manifest.json').write_text(json.dumps(spec))
    audit = dict(cells={str(i): {} for i in range(60)}, max_ratio_limit=2.0, flagged_cells=['slow'])
    (tmp_path / 'all' / 'vram_audit.json').write_text(json.dumps(audit))
    with pytest.raises(ValueError, match='timing audit'):
        ext.step_times('all', starts)
    audit['flagged_cells'] = []
    (tmp_path / 'all' / 'vram_audit.json').write_text(json.dumps(audit))
    assert ext.step_times('all', starts) == table


def test_stale_reference_or_changed_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(ext, 'RUNS', tmp_path)
    ref = tmp_path / 'ref'
    ref.mkdir()
    (ref / 'best_known.csv').write_text('reference')
    rc = dict(obstacles='none', stability=True, budgets=[3000], targets={'A': 'hash'})
    (ref / 'manifest.json').write_text(json.dumps(dict(identity=dict(config=rc), fingerprint='fp')))
    cfg = dict(reference_id='ref', reference_csv=ext.file_sha256(ref / 'best_known.csv'),
               reference_fingerprint='fp', mode='curves', smoke=False, shape_set='VAL', beta={'adam': 100},
               device='cuda', cfg=2, particles=256, obstacles='none', targets=rc['targets'])
    for name in ('a', 'b'):
        (tmp_path / name).mkdir()
        ident = dict(config=cfg, code={}, checkpoints={'dit630': name})
        (tmp_path / name / 'manifest.json').write_text(json.dumps(dict(identity=ident)))
    ext.check_manifests('steps', ['a'], None)
    with pytest.raises(ValueError, match='incompatible'):
        ext.check_manifests('steps', ['a', 'b'], None)
    (ref / 'best_known.csv').write_text('changed reference')
    with pytest.raises(ValueError, match='incompatible'):
        ext.check_manifests('steps', ['a'], None)
