import pytest

from research_2026_12 import w8_intervals as report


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
    with pytest.raises(ValueError):
        report.intervals(rows[:-1])
