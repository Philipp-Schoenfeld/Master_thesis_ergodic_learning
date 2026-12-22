"""Case selection uses the registered score and the original winner."""
import hashlib
import json

import pytest

from research_2026_12 import plot_e23_cases as cases


def pair(shape, x, y, valid=(True, True)):
    return tuple(dict(shape=shape, method=m, E_arclen=str(e), feasible=str(ok), layout='dice6',
                      pool='16', steps='16', seed='0', solver='adam', iterations='100', stage='S3')
                 for m, e, ok in zip(cases.METHODS, (x, y), valid))


def test_extremes_prioritize_feasibility_and_resolve_ties_by_name():
    a = pair('A', .01, 1, (False, True))
    b = pair('B', 1, .01, (True, False))
    c = pair('C', .02, 1, (False, True))
    d = pair('D', .1, 1)
    assert list(cases.extremes([c, b, d, a], 'obs')) == [('dice6', a, b)]
    with pytest.raises(ValueError, match='incomplete'):
        cases.pairs([*a, b[0]])


def test_stress_extremes_are_within_family_and_use_energy():
    a = pair('stress_far_d0.45_s1', .25, 1, (False, True))
    b = pair('stress_far_d0.15_s0', 2, 1)
    c = pair('stress_thin_sigma0.02_s0', 1, 1)
    assert list(cases.extremes([c, a, b], 'ood')) == [('far', b, a), ('thin', c, c)]


def test_cell_and_csv_must_match(tmp_path):
    meta = dict(shape='A', layout='dice6', method='dit630', tsvec_coupling='fixed',
                tsvec_beta=100., seed=0, pool=16, steps=16, start_x=.2, start_y=.1)
    stem = hashlib.sha256(cases.canonical_json(meta).encode()).hexdigest()[:24]
    row = dict(meta, winner=5, winner_xy=[[.2, .1], [.2, .4]], stage='S3', solver='adam',
               iterations=100, E_arclen=.4, E_param=.7, length=.3, feasible=True)
    (tmp_path / 'cells').mkdir()
    (tmp_path / 'cells' / (stem + '.json')).write_text(json.dumps([row]))
    csv = {k: str(v) for k, v in row.items()}
    assert cases.winner(tmp_path, csv).tolist() == row['winner_xy']
    with pytest.raises(ValueError, match='mismatch'):
        cases.winner(tmp_path, dict(csv, winner='4'))
