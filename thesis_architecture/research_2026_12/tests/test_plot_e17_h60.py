"""CPU tests for the E1.7 H(60) family figure (synthetic table)."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

_RES = pathlib.Path(__file__).resolve().parents[1]
if str(_RES.parent) not in sys.path:
    sys.path.insert(0, str(_RES.parent))

from research_2026_12 import analyze_e1_sensitivities as aes  # noqa: E402
from research_2026_12 import plot_e17_h60 as pf  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402


def _rows():
    rng = np.random.default_rng(0)
    return [dict(kernel=k, family=f, method=m, n_missions=18, median_H_60=0.2 + 0.3 * rng.random(),
                 n_H_60_finite=17 if (k, f, m) == ('ak', 'islands', 'old500@0') else 18)
            for k in pf.KERNELS for f in aes.STRESS_FAMILIES for m in pf.MARKERS]


def test_methods_are_the_registered_e17_set():
    assert set(pf.MARKERS) == {*rbm.M1C, 'dit630@0', 'old500@0'}


def test_figure_and_incomplete_group(tmp_path):
    rows = _rows()
    aes.write_csv(tmp_path / 'e17_by_family.csv', rows)
    med = pf.load_medians(tmp_path / 'e17_by_family.csv')
    assert [k for k, (_, complete) in med.items() if not complete] == [('ak', 'islands', 'old500@0')]
    assert med['rbf', 'islands', 'igreedy'][0] == pytest.approx(
        next(r['median_H_60'] for r in rows
             if (r['kernel'], r['family'], r['method']) == ('rbf', 'islands', 'igreedy')))
    out = tmp_path / 'sub/fig.png'
    assert pf.main(['--e17', str(tmp_path), '--out', str(out)]) == 0
    assert out.stat().st_size > 10_000


@pytest.mark.parametrize('change, match', [(lambda r: r[1:], 'panel does not match'), (lambda r: r + r[:1], 'duplicate')])
def test_incomplete_or_duplicate_panel_is_refused(tmp_path, change, match):
    aes.write_csv(tmp_path / 'e17_by_family.csv', change(_rows()))
    with pytest.raises(ValueError, match=match):
        pf.load_medians(tmp_path / 'e17_by_family.csv')


def test_invalid_counts_and_all_nan_group(tmp_path):
    rows = _rows()
    rows[0]['n_H_60_finite'] = 19
    aes.write_csv(tmp_path / 'e17_by_family.csv', rows)
    with pytest.raises(ValueError, match='invalid mission counts'):
        pf.load_medians(tmp_path / 'e17_by_family.csv')

    rows = _rows()
    rows[0]['n_H_60_finite'] = 0
    rows[0]['median_H_60'] = float('nan')
    aes.write_csv(tmp_path / 'e17_by_family.csv', rows)
    med = pf.load_medians(tmp_path / 'e17_by_family.csv')
    key0 = (rows[0]['kernel'], rows[0]['family'], rows[0]['method'])
    assert np.isnan(med[key0][0]) and med[key0][1] is False
    out = tmp_path / 'all_nan.png'
    assert pf.main(['--e17', str(tmp_path), '--out', str(out)]) == 0
    assert out.stat().st_size > 10_000
