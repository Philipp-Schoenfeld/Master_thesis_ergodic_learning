import json

import pytest

from research_2026_12 import w8_intervals as report
from research_2026_12.tests.test_w8_axis import _write
from research_2026_12.tests.test_w8_screen_summary import SHAPES


def test_density_intervals():
    rows = []
    for step in (9990, 11655, 13320):
        for shape in ['A', 'greek_upper_0'] + [str(i) for i in range(23)]:
            row = dict(candidate='BB2', run='BB2-s42', shape=shape, snapshot=step, weights='raw',
                       shape_set='VAL', early_iters='25', final_iters='200')
            for col in report.screen.Q_COLS + report.screen.RAW_COLS + report.EXTRA:
                row[col] = 9 if shape == 'A' else 1
            row['q_jerk_constant'] += 2
            rows.append(row)
    result = report.intervals(rows, 100)
    assert result[0]['maximum'] == pytest.approx(3)
    assert result[0]['n_units'] == 24
    assert next(r for r in result if r['metric'] == 'raw_e_arc_sel')['maximum'] == 5
    assert next(r for r in result if r['metric'] == 'delta_jerk_constant')['lo'] == 2
    assert next(r for r in result if r['metric'] == 'delta_acc_constant')['hi'] == 0
    assert report.last_values(rows[::-1], 'bom4_e_arc_it200')['A'] == 5
    with pytest.raises(ValueError):
        report.intervals(rows[:-1])


def test_paired_screen_and_rescue(tmp_path, monkeypatch):
    root = tmp_path / 'runs'
    out = tmp_path / 'tables'
    for candidate, scale, retry in [('BB0', 1, False), ('BB7', 2, False), ('BB7', 3, True)]:
        folder = root / ('w8_rescue' if retry else 'w8') / (candidate + '-s42' + ('-lr3e-5' if retry else ''))
        _write(folder, candidate, scale, 10)
        path = folder / 'manifest.json'
        train = json.loads(path.read_text())
        train['fingerprint'] = folder.name
        path.write_text(json.dumps(train))
        for protocol in ('full', 'reduced'):
            directory = folder / 'eval' / f'VAL_{protocol}_raw'
            cfg = dict(run=folder.name, candidate=candidate, train_fingerprint=folder.name,
                       shape_set='VAL', grids=dict.fromkeys(SHAPES, 'sha'), n_shapes=25,
                       n_cand=16, weights='raw', protocol=protocol, cfg=2., steps=16,
                       pairing='stageA: starts seed 42, particles 100+i, x0 1000+i',
                       iters=dict(steps=16, early=25, refine=200))
            manifest = directory / 'manifest.json'
            manifest.write_text(json.dumps(dict(identity=dict(config=cfg))))
            if protocol == 'full':
                panel = directory / 'rows.csv'
                rows = report.screen.read_rows(panel)
                for row in rows:
                    for col in report.EXTRA:
                        row.setdefault(col, row['raw_e_arc_sel'])
                report.screen.write_csv(panel, rows)

    def times(folder):
        return dict(cum_seconds=dict.fromkeys(range(1, 13321), 60), train_seconds_measured=60)

    monkeypatch.setattr(report.screen, 'train_info', times)
    report.report(tmp_path, out, 50)
    pairs = report.screen.read_rows(out / 'paired_last.csv')
    assert len(pairs) == 2 * len(report.PAIRED)
    for row in pairs:
        assert row['n'] == '24'
        assert float(row['ratio']) == pytest.approx(3 if row['run'].endswith('lr3e-5') else 2)
    cfg['grids']['A'] = 'other'
    manifest.write_text(json.dumps(dict(identity=dict(config=cfg))))
    with pytest.raises(ValueError, match='Incompatible evaluation'):
        report.report(tmp_path, out, 10)
    cfg['grids']['A'] = 'sha'
    manifest.write_text(json.dumps(dict(identity=dict(config=cfg))))
    reduced = directory / 'rows.csv'
    rows = report.screen.read_rows(reduced)
    rows[-1]['snapshot_sha16'] = 'different'
    report.screen.write_csv(reduced, rows)
    with pytest.raises(ValueError, match='Inconsistent snapshot'):
        report.report(tmp_path, out, 10)
