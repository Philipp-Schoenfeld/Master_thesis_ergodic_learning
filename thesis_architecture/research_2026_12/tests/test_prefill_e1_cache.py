"""The cache helper meets the main analysis, writes the same tag and never overwrites its entries."""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import analyze_e1 as e1                # noqa: E402
from research_2026_12 import prefill_e1_cache as pf          # noqa: E402


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    (run / 'analysis').mkdir(parents=True)
    href = tmp_path / 'h_ref.json'
    href.write_text(json.dumps({'ak': {'s': {}}}))
    cfg = dict(version='v', d_max=2.0)
    (run / 'analysis' / 'analysis_config.json').write_text(
        json.dumps(dict(cfg, settings_key=e1.settings_key(cfg), href=str(href))))
    (run / 'manifest.json').write_text(json.dumps(
        {'identity': {'config': {'shape_set': 'X', 'sensor': {'truth_res': 4}}}}))
    d = run / 'missions' / 'ak' / 's'
    d.mkdir(parents=True)
    for i in range(5):
        (d / f'm{i}.json').write_text(json.dumps({'kernel': 'ak', 'shape': 's'}))
        np.savez(d / f'm{i}.npz', x=np.zeros(i + 1))
    monkeypatch.setattr(pf.rbm, 'load_shape_set', lambda *a: [('s', None)])
    monkeypatch.setattr(pf.rbm, 'truth_on_grid', lambda s: None)
    monkeypatch.setattr(pf.e1, 'analyze_mission', lambda npz, *a: {'name': npz.stem})
    return run


def cached(run):
    return {p.stem: json.loads(p.read_text()) for p in (run / 'analysis' / 'cache').rglob('*.json')}


def test_reverse_order_resume_and_meeting_point(run_dir):
    assert pf.prefill(run_dir, limit=1) == 1
    assert set(cached(run_dir)) == {'m4'}
    main_entry = run_dir / 'analysis' / 'cache' / 'ak' / 's' / 'm1.json'
    main_entry.write_text('{"by": "main"}')
    assert pf.prefill(run_dir) == 2                       # skips m4, computes m3 and m2, stops at m1
    out = cached(run_dir)
    assert set(out) == {'m1', 'm2', 'm3', 'm4'} and out['m1'] == {'by': 'main'}
    st = (run_dir / 'missions' / 'ak' / 's' / 'm3.npz').stat()
    key = json.loads((run_dir / 'analysis' / 'analysis_config.json').read_text())['settings_key']
    assert out['m3']['tag'] == f'{key}:{st.st_size}:{int(st.st_mtime)}'
    assert not list((run_dir / 'analysis').rglob('*.prefill'))


def test_changed_configuration_is_refused(run_dir):
    p = run_dir / 'analysis' / 'analysis_config.json'
    p.write_text(json.dumps(dict(json.loads(p.read_text()), d_max=3.0)))
    with pytest.raises(SystemExit):
        pf.prefill(run_dir)
