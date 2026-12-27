import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research_2026_12 import prune_smoke_checkpoints as ps  # noqa: E402


def touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b'x')
    return p


def test_only_smoke_checkpoints_are_listed(tmp_path):
    want = {touch(tmp_path / 'w8_smoke/a/checkpoint_last.pt'),
            touch(tmp_path / 'w8_gpusmoke/b/snapshots/u000050.pt'),
            touch(tmp_path / 'pytest_tmp_x/t/u013320.pt')}
    for keep in ('w8/BB2-s42/checkpoint_last.pt', 'w8_rescue/r/checkpoint_last.pt',
                 'w8_smoke/a/manifest.json', 'w8_smoke_other/a.pt'):
        touch(tmp_path / keep)
    got = ps.collect(tmp_path, min_age_h=0, now=4e9)
    assert {f for f, _, _ in got} == {f.resolve() for f in want}
    assert ps.collect(tmp_path, min_age_h=1) == []   # fresh files are left alone


def test_long_run_in_smoke_folder_is_refused(tmp_path):
    touch(tmp_path / 'w8_gpusmoke/b/snapshots/u000666.pt')
    with pytest.raises(ValueError):
        ps.collect(tmp_path, min_age_h=0, now=4e9)


def test_chain_gate(tmp_path):
    assert not ps.chain_finished(tmp_path)
    code = touch(tmp_path / 'logs/w8_axis_chain.log.exitcode')
    code.write_text('4')
    assert not ps.chain_finished(tmp_path)
    code.write_text('0\n')
    assert ps.chain_finished(tmp_path)


def test_apply_refuses_before_the_chain_ends(tmp_path, monkeypatch):
    f = touch(tmp_path / 'w8_smoke/a/checkpoint_last.pt')
    monkeypatch.setattr(ps, 'RUNS', tmp_path)
    monkeypatch.setattr(ps, 'collect', lambda runs: [(f, 1, 'w8_smoke')])
    monkeypatch.setattr(ps, 'tracked', lambda runs: set())
    with pytest.raises(SystemExit, match='axis chain'):
        ps.main(['--apply', '--report', str(tmp_path / 'r.csv')])
    assert f.exists()


def test_apply_refuses_while_timing_runs_and_guards_e28(tmp_path, monkeypatch):
    assert 'run_particle_sensitivity' in ps.TIMING
    f = touch(tmp_path / 'w8_smoke/a/checkpoint_last.pt')
    monkeypatch.setattr(ps, 'RUNS', tmp_path)
    monkeypatch.setattr(ps, 'collect', lambda runs: [(f, 1, 'w8_smoke')])
    monkeypatch.setattr(ps, 'tracked', lambda runs: set())
    monkeypatch.setattr(ps, 'chain_finished', lambda runs: True)
    monkeypatch.setattr(ps, 'timing_running', lambda: True)
    with pytest.raises(SystemExit, match='timing'):
        ps.main(['--apply', '--report', str(tmp_path / 'r.csv')])
    assert f.exists()
