"""CPU tests for the E2.0b R* drift wrapper (reference_drift.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reference_drift as rd
import run_prior_quality as rq


def _argv(*extra):
    return ["reference_drift.py", "--exp_id", "drift_test", "--shapes", "fake", "--seeds", "0",
            "--device", "cpu", "--smoke", *extra]


def test_parse_sets_budget_and_restarts(monkeypatch):
    monkeypatch.setattr(sys, "argv", _argv("--iterations", "7", "--restarts", "8"))
    a = rd.parse("reference")
    assert a.budgets == [7] and a.iterations == 7 and a.restarts == 8 and a.stability is False
    monkeypatch.setattr(sys, "argv", _argv("--iterations", "7", "--restarts", "16"))
    assert rd.parse("reference").stability is True


@pytest.mark.parametrize("extra", [("--restarts", "8"), ("--iterations", "5", "--restarts", "4"),
                                   ("--iterations", "5", "--stability"),
                                   ("--iterations", "5", "--compare_to", "../x")])
def test_parse_rejects_invalid(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", _argv(*extra))
    with pytest.raises(SystemExit):
        rd.parse("reference")


def _row(shape="A", seed=0, objective="E_param", r=.01, x=.5, restarts=8, iterations=6000):
    return dict(shape=shape, seed=seed, objective=objective, R_frozen=r, start_x=x, start_y=.5,
                restarts=restarts, iterations=iterations, init="ray")


def test_drift_pairing_and_summary():
    new = [_row(r=.009), _row(objective="E_arclen", r=.02), _row(seed=1, r=.011)]
    old = [_row(r=.01, restarts=16, iterations=3000), _row(objective="E_arclen", r=.02),
           _row(seed=1, r=.01)]
    rows = list(rd.drift(new, old, {"A": "h"}, {"A": "h"}))
    gains = {(r["seed"], r["objective"]): r["gain"] for r in rows}
    assert gains[0, "E_param"] == pytest.approx(.1) and gains[1, "E_param"] == pytest.approx(-.1)
    assert gains[0, "E_arclen"] == pytest.approx(0)
    summ = {s["metric"]: s for s in rd.summary(rows)}
    assert summ["E_param"]["pairs"] == 2 and summ["E_param"]["median_gain"] == pytest.approx(0)
    assert summ["E_param"]["escalate"] is False and summ["E_param"]["new_better"] == 1
    big = list(rd.summary(list(rd.drift([_row(r=.009)], [_row(r=.01)], {"A": "h"}, {"A": "h"}))))
    assert big[0]["escalate"] is True


@pytest.mark.parametrize("new,targets", [(_row(x=.4), {"A": "h"}), (_row(seed=2), {"A": "h"}),
                                         (_row(), {"A": "other"})])
def test_drift_refuses_unpaired(new, targets):
    with pytest.raises(ValueError):
        list(rd.drift([new], [_row()], targets, {"A": "h"}))


def test_smoke_run_fingerprints_options(monkeypatch, tmp_path):
    phi = np.ones((64, 64), np.float32)
    monkeypatch.setattr(rq.blind, "DEFAULT_OUT_ROOT", tmp_path)
    monkeypatch.setattr(rq, "targets", lambda _: [("fake", phi)])
    monkeypatch.setattr(sys, "argv", _argv("--iterations", "3", "--restarts", "8"))
    folder = rd.main()
    assert rq.parse is rd._ORIGINAL_PARSE and rq.blind.code_files is rd._ORIGINAL_CODE_FILES
    identity = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))["identity"]
    assert identity["config"]["iterations"] == 3 and identity["config"]["budgets"] == [3]
    assert identity["config"]["restarts"] == 8
    assert "reference_drift.py" in json.dumps(identity)
    best = rd._read(folder/"best_known.csv")
    assert len(best) == 2 and {int(r["restarts"]) for r in best} == {8}
    assert {int(r["iterations"]) for r in best} == {3}
    # A changed iteration count must be refused on resume before anything is written.
    manifest = (folder/"manifest.json").read_bytes()
    monkeypatch.setattr(sys, "argv", _argv("--iterations", "4", "--restarts", "8", "--resume"))
    with pytest.raises(rq.fingerprint.IncompatibleResumeError):
        rd.main()
    assert (folder/"manifest.json").read_bytes() == manifest
