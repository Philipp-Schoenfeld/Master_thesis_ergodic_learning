import csv
import json

import pytest

from research_2026_12 import w8_screen_summary as s
from research_2026_12.w8 import eval_w8

SHAPES = ['A', 'greek_upper_0'] + [f'shape{i}' for i in range(23)]   # 25 shapes, 24 units
SNAPS = (1998, 3996, 6660, 9990, 11655, 13320)


def _rows(cand, scale, protocol):
    out = []
    for snap in SNAPS:
        if protocol == 'full' and snap not in eval_w8.LATE_SNAPSHOTS:
            continue
        for i, shape in enumerate(SHAPES):
            v = scale * (1 + i) * (1 + 1000 / snap)
            row = dict(candidate=cand, run=f'{cand}-s42', snapshot=snap, weights='raw', shape_set='VAL',
                       shape=shape, early_iters='25', final_iters='200' if protocol == 'full' else '25')
            for c in s.Q_COLS + s.RAW_COLS:
                row[c] = v if (protocol == 'full' or not c.endswith('it200')) else ''
            out.append(row)
    return out


def _make_run(root, cand, scale, ms, drop_shape=False):
    d = root / f'{cand}-s42'
    for protocol in ('full', 'reduced'):
        p = d / 'eval' / f'VAL_{protocol}_raw'
        p.mkdir(parents=True)
        rows = _rows(cand, scale, protocol)
        if drop_shape and protocol == 'full':
            rows = [r for r in rows if r['shape'] != 'shape5']
        with open(p / 'rows.csv', 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (d / 'summaries.jsonl').write_text(json.dumps(dict(reason='done', params=10, infer_ms_median=ms,
                                                       s_update_median=0.1, last_step=13320)) + '\n')
    with open(d / 'train_log.jsonl', 'w') as fh:
        for step in range(1, 13321):
            fh.write(json.dumps(dict(step=step, seconds_update=0.1)) + '\n')
        fh.write(json.dumps(dict(step=13320, seconds_update=0.1)) + '\n')   # duplicate after a resume


def test_summary_and_selection(tmp_path):
    runs_dir = tmp_path / 'w8'
    # BB3 is 3 % worse than BB2 but faster -> tie rule picks BB3 as R; BB4 has an incomplete panel.
    for cand, scale, ms in (('BB0', 1.0, 100), ('BB2', 0.8, 200), ('BB3', 0.824, 50), ('BB4', 0.5, 10),
                            ('CE1', 0.9, 60), ('GF2', 0.95, 60)):
        _make_run(runs_dir, cand, scale, ms, drop_shape=(cand == 'BB4'))
    runs = s.load_runs(runs_dir, 42)
    tab = s.table(runs, n_boot=200)
    by = {r['candidate']: r for r in tab}
    assert not by['BB4']['complete'] and by['BB2']['complete']
    q_ref = next(iter(eval_w8.q_value(runs['BB2']['full'], s.Q_COL).values()))['q']
    assert by['BB2'][s.Q_COL] == pytest.approx(q_ref)
    assert by['BB2']['q_ratio_bb0'] == pytest.approx(0.8) and by['BB2']['q_wins_vs_bb0'] == 24
    assert by['BB2']['train_hours_measured'] == pytest.approx(1332.0 / 3600)   # duplicate step counted once
    sel = s.select(tab, runs, expected=('BB0', 'BB2', 'BB3', 'BB4'), n_boot=200)
    assert sel['R'] == 'BB3' and sel['R_status'] == 'provisional' and sel['backbones_missing'] == ['BB4']
    # Full budget: BB0 + three best others; BB2 and BB3 tie (< 5 %) -> faster BB3 first; then CE1 (0.9);
    # GF2 is a missing family but 0.95/0.9 is a constant ratio, CI excludes 1 -> no fourth.
    assert sel['full_budget'] == ['BB0', 'BB3', 'BB2', 'CE1'] and sel['fourth'] is None
    cur = s.curves(runs)
    bb2 = [r for r in cur if r['candidate'] == 'BB2']
    assert [r['snapshot'] for r in bb2] == list(SNAPS) and bb2[-1]['train_hours'] == pytest.approx(1332.0 / 3600)
    out = tmp_path / 'out'
    assert s.main(['--runs_dir', str(runs_dir), '--out_dir', str(out), '--n_boot', '100',
                   '--expected', 'BB0,BB2,BB3']) == 0
    sel2 = json.loads((out / 'selection.json').read_text())
    assert sel2['R_status'] == 'final' and (out / 'learning_curves.png').exists()


def test_family_ignores_variant_suffix():
    assert [s.family(c) for c in ('BB0', 'CE1', 'TR2', 'TR3b')] == ['BB', 'CE', 'TR', 'TR']


def test_training_clock_keeps_checkpoint_overhead_but_excludes_idle_gaps(tmp_path):
    segments = [dict(step=2, wall_seconds_invocation=5), dict(step=4, wall_seconds_invocation=7)]
    elapsed = {1: 1., 2: 3., 3: 2., 4: 6.}
    assert s.training_clock(segments, elapsed) == {1: 1., 2: 3., 3: 7., 4: 11.}
    assert not s.training_clock(segments, {**elapsed, 4: 1.})
    assert not s.training_clock(segments, {**elapsed, 4: 8.})
    assert not s.training_clock(segments[:1], elapsed)
    assert not s.training_clock(segments, {1: 1., 3: 2., 4: 6.})
    (tmp_path / 'summaries.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in segments))
    log = tmp_path / 'train_log.jsonl'
    log.write_text(''.join(json.dumps(dict(step=k, seconds=v, seconds_update=1.)) + '\n'
                           for k, v in elapsed.items()))
    assert s.train_info(tmp_path)['wall_seconds'][4] == 11.
    log.write_text(log.read_text() + log.read_text().splitlines()[-1])
    assert not s.train_info(tmp_path)['wall_seconds']
