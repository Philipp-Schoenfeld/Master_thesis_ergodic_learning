"""gpu_memory_cap.py: arguments, exit code and limit reach the target script. No GPU needed."""
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research_2026_12 import gpu_memory_cap as cap


def test_script_gets_its_own_arguments_and_exit_code(tmp_path, monkeypatch):
    out = tmp_path / 'seen.json'
    script = tmp_path / 'target.py'
    script.write_text(
        'import json, pathlib, sys\n'
        'if __name__ == "__main__":\n'
        f'    pathlib.Path({str(out)!r}).write_text(json.dumps([sys.argv, sys.path[0], __file__]))\n'
        '    raise SystemExit(75)\n', encoding='utf-8')
    limits = []
    monkeypatch.setattr(cap, 'apply_cap', limits.append)
    monkeypatch.setattr(sys, 'argv', ['gpu_memory_cap.py'])
    monkeypatch.setattr(sys, 'path', list(sys.path))
    with pytest.raises(SystemExit) as e:
        cap.main(['--gib', '2.5', str(script), 'missions', '--methods', 'dit630@0,lawn', '--gib', '9', '--resume'])
    assert e.value.code == 75
    assert limits == [2.5]
    argv, path0, file = json.loads(out.read_text())
    assert argv == [str(script), 'missions', '--methods', 'dit630@0,lawn', '--gib', '9', '--resume']
    assert pathlib.Path(path0) == tmp_path and pathlib.Path(file) == script


@pytest.mark.parametrize('gib', ['0', '-1', 'nan'])
def test_rejects_useless_limits(gib):
    with pytest.raises(SystemExit):
        cap.parse(['--gib', gib, 'x.py'])


def test_missing_script_fails_before_touching_the_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(cap, 'apply_cap', lambda gib: pytest.fail('GPU touched'))
    with pytest.raises(FileNotFoundError):
        cap.main(['--gib', '1', str(tmp_path / 'missing.py')])
