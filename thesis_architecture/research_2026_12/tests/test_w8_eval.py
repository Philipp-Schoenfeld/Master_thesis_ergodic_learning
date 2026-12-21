"""Tests for the W8 evaluation path (eval_w8.py) on the CPU."""
import csv
import json
import math
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from research_2026_12.w8 import candidates as cands  # noqa: E402
from research_2026_12.w8 import eval_w8, formulations  # noqa: E402
from research_2026_12.w8.trainer import Recipe  # noqa: E402


def test_cfm_sample_fixed_noise_is_paired():
    torch.manual_seed(0)
    model = cands.build_model('BB2', 'cpu', seed=1).eval()
    parts = torch.rand(64, 3)
    start = torch.tensor([0.3, 0.4])
    x0 = torch.randn(3, 25, 2)
    a = formulations.sample('cfm', model, parts, n=3, steps=2, start=start, x0=x0)
    b = formulations.sample('cfm', model, parts, n=3, steps=2, start=start, x0=x0.clone())
    assert torch.equal(a, b)
    assert torch.allclose(a[:, 0], start.expand(3, 2))
    with pytest.raises(ValueError):
        formulations.sample('cfm', model, parts, n=2, steps=2, start=start, x0=x0)


def _rows(values):
    return [dict(candidate='BB0', run='r', weights='raw', shape_set='VAL', shape=s, snapshot=str(k),
                 q_e_arc_it200=str(v)) for (s, k), v in values.items()]


def test_q_value_units_geomean_and_incomplete():
    snaps = (1, 2)
    vals = {('A', 1): 1.0, ('A', 2): 4.0,                 # gmean 2
            ('greek_upper_0', 1): 8.0, ('greek_upper_0', 2): 8.0,   # same unit as A -> gmean(2, 8) = 4
            ('B', 1): 1.0, ('B', 2): 1.0,                 # 1
            ('C', 1): 9.0, ('C', 2): 9.0,                 # 9
            ('D', 1): 5.0}                                # incomplete -> excluded and reported
    q = eval_w8.q_value(_rows(vals), snapshots=snaps)[('BB0', 'r', 'raw', 'VAL')]
    assert q['n_units'] == 3
    assert q['q'] == pytest.approx(4.0)                    # median of {4, 1, 9}
    assert q['incomplete'] == ['D']


def test_smoothness_matches_prior_quality_definition():
    t = torch.linspace(0, 1, 128, dtype=torch.float64).numpy()
    line = torch.stack([torch.tensor(t), torch.tensor(t)], -1).numpy()
    m = eval_w8.smoothness(line)
    assert m['curvature_p95'] == pytest.approx(0.0, abs=1e-12)
    assert m['acc_param'] == pytest.approx(0.0, abs=1e-6)


def _fake_run(tmp_path: pathlib.Path) -> pathlib.Path:
    run = tmp_path / 'BB2-fake'
    (run / 'snapshots').mkdir(parents=True)
    recipe = Recipe(seed=3).to_json()
    (run / 'manifest.json').write_text(json.dumps(dict(
        fingerprint='f' * 64, identity=dict(config=dict(candidate='BB2', recipe=recipe)))), 'utf-8')
    model = cands.build_model('BB2', 'cpu', seed=3)
    sd = model.state_dict()
    torch.save(dict(kind='snapshot', recipe=recipe, cursor=dict(step=6), model_state_dict=sd,
                    ema_state_dicts={'0.999': sd, '0.9999': sd}), run / 'snapshots' / 'u000006.pt')
    return run


def test_eval_end_to_end_smoke_and_resume(tmp_path, capsys):
    run = _fake_run(tmp_path)
    argv = ['--run_dir', str(run), '--snapshots', '6', '--n_shapes', '2', '--device', 'cpu',
            '--smoke']
    assert eval_w8.main(argv) == 0
    out = run / 'eval' / 'VAL_full_raw_smoke' / 'rows.csv'
    rows = list(csv.DictReader(out.open(encoding='utf-8')))
    assert len(rows) == 2 and {r['snapshot'] for r in rows} == {'6'}
    for r in rows:
        for col in ('raw_e_arc_sel', 'q_e_arc_it25', 'q_e_arc_it200', 'qp_e_par_it200',
                    'bom1_e_arc_it200', 'bom16_e_arc_it200', 'raw_jerk_constant', 'sample_ms'):
            assert math.isfinite(float(r[col])), col
        assert float(r['start_err_max']) < 1e-4
        assert float(r['raw_e_arc_sel']) == pytest.approx(float(r['raw_e_arc_best']))
        assert float(r['raw_e_arc_sel']) <= float(r['raw_e_arc_median'])
    # Repeating the command adds nothing (rows are keyed by snapshot/weights/shape).
    assert eval_w8.main(argv) == 0
    assert len(list(csv.DictReader(out.open(encoding='utf-8')))) == 2
    # The same model through the EMA slot gives identical raw metrics (paired inputs).
    assert eval_w8.main(argv + ['--weights', 'ema0.999']) == 0
    ema = list(csv.DictReader((run / 'eval' / 'VAL_full_ema0.999_smoke' / 'rows.csv').open(encoding='utf-8')))
    assert [r['raw_e_arc_sel'] for r in ema] == [r['raw_e_arc_sel'] for r in rows]
    # The first two VAL shapes are A and greek_upper_0: one density, hence one unit.
    assert [r['unit'] for r in rows] == ['A', 'A']
    res = eval_w8.summarize([str(out)], snapshots=(6,))
    assert res[('BB2', 'BB2-fake', 'raw', 'VAL')]['q_e_arc_it200']['n_units'] == 1

    assert all(r['early_iters'] == '5' and r['final_iters'] == '10' for r in rows)
    assert all(float(r['raw_e_arc_first']) >= float(r['raw_e_arc_best']) for r in rows)
    with pytest.raises(ValueError, match='budgets'):
        eval_w8.main(['summarize', '--snapshots=6', str(out)])
    with pytest.raises(ValueError, match='Duplicate'):
        eval_w8.summarize([str(out), str(out)], snapshots=(6,))
    with (run / 'snapshots' / 'u000006.pt').open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError, match='Snapshot changed'):
        eval_w8.main(argv)

def test_screening_requires_both_duplicate_labels(tmp_path, capsys):
    path = tmp_path / 'panel.csv'
    shapes = ['A'] + [f'target{i}' for i in range(23)]
    rows = _rows({(name, step): 1.0 for name in shapes + ['greek_upper_0']
                  for step in eval_w8.LATE_SNAPSHOTS})
    for row in rows:
        row.update(early_iters=25, final_iters=200, qp_e_par_it200=1,
                   q_e_arc_it25=1, qp_e_par_it25=1)
    with path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[:-3])
    with pytest.raises(ValueError, match='Missing shape'):
        eval_w8.main(['summarize', str(path)])
    with path.open('a', encoding='utf-8', newline='') as fh:
        csv.DictWriter(fh, fieldnames=list(rows[0])).writerows(rows[-3:])
    assert eval_w8.main(['summarize', str(path)]) == 0
    assert json.loads(capsys.readouterr().out)['q_e_arc_it200']['n_units'] == 24
