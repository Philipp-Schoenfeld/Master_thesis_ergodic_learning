"""Reproduction gate for E2.7."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_e27_val as gate


def test_costs_include_warmups_and_both_arms():
    times = {m: {"0": 1, "25": 2, "100": 3, "500": 4} for m in ("ray", "old500")}
    choice = dict(baseline="ray", network="old500", median_seconds=times)
    estimates = gate.costs(dict.fromkeys(gate.protocol.SOLVERS, choice))
    assert estimates["sun"] == dict(confirm_timing_seconds=6000, peak_100_seconds=648)


def test_gate(tmp_path):
    pair = [tmp_path/"original", tmp_path/"repeat"]
    for i, folder in enumerate(pair):
        (folder/"cells").mkdir(parents=True)
        cfg = dict(targets={"A": "hash"}, methods=["ray"], solvers=["sun"], budgets=[0, 1000],
                   fixed_start_seed=0 if i else None)
        identity = dict(config=cfg, code={}, checkpoints={})
        (folder/"manifest.json").write_text(json.dumps(dict(identity=identity, fingerprint="f")))
        (folder/"status.json").write_text('{"complete_cells":1,"total_cells":1}')
        data = dict(shape="A", method="ray", seed=0, layout="none", pool=16, steps=16,
                    start_x=0, start_y=0, winner=0, feasible=True, collision=False,
                    E_param=1, E_arclen=1, length=1, start_error=0, winner_xy=[[0, 0]])
        if i:
            data.update(start_seed=0)
        rows = [dict(data, stage="S0", solver="none", iterations=0),
                dict(data, stage="S1", solver="none", iterations=0, candidates_cp=[[1]]),
                dict(data, stage="S3", solver="sun", iterations=600)]
        file = folder/"cells/c.json"
        file.write_text(json.dumps(rows))
    assert not gate.audit(*pair, {"ray"})["differences"]
    rows[1]["candidates_cp"] = [[2]]
    rows[2]["winner"] = 1
    file.write_text(json.dumps(rows))
    assert [d["fields"] for d in gate.audit(*pair, {"ray"})["differences"]] == [
        ["candidates_cp"], ["winner"]]
    file.write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError, match="Incomplete"):
        gate.audit(*pair, {"ray"})
