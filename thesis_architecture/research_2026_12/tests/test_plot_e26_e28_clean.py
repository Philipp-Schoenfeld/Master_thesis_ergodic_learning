"""Unit tests for plot_e26_e28_clean.py (synthetic data, CPU-only, temp dir)."""
from __future__ import annotations

import csv
import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_RES = _HERE.parent
if str(_RES.parent) not in sys.path:
    sys.path.insert(0, str(_RES.parent))

from research_2026_12 import plot_e26_e28_clean as mod  # noqa: E402


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def test_plot_e26_and_e28_smoke(tmp_path: pathlib.Path) -> None:
    e26 = tmp_path / "e26"
    t_rows = []
    a_rows = []
    for m in ("dit630", "unet630", "old500"):
        for s in (4, 8, 16, 32, 100):
            for p in (1, 16):
                for it in (0, 25):
                    t_rows.append({"kind": "budget", "method": m, "pool": p, "iterations": it, "steps": s, "median_s": 0.05 * s / 4 + 0.02 * it / 25})
            a_rows.append({"group": "seed0", "stage": "S3", "method": m, "pool": 16, "iterations": 25, "steps": s, "E_arclen": 0.2 + 1.0 / s})
    _write_csv(e26 / "timing.csv", t_rows)
    _write_csv(e26 / "arms.csv", a_rows)
    e26_audit = tmp_path / "e26_audit.json"
    e26_audit.write_text(json.dumps({"flagged_cells": [], "cells": {"a": {}}}), encoding="utf-8")

    e28 = tmp_path / "e28"
    c_rows = []
    v_rows = []
    cells = {}
    for m in ("dit630", "unet630", "old500", "selfsup"):
        for p in (32, 64, 128, 256, 512, 1024):
            cells[f"{m}_M{p}"] = {"median_s": 0.05 * (p / 32) ** 0.5}
            if p != 256:
                for st, it in (("S1", 0), ("S3", 25)):
                    c_rows.append({
                        "method": m, "pool": 16, "stage": st, "iterations": it, "metric": "E_arclen",
                        "n_particles": p, "factor": 256.0 / p if p < 256 else 0.95, "factor_lo": 0.9, "factor_hi": 1.1,
                    })
        for mode, val in (("fixed_particles_var_noise", 0.22), ("var_particles_fixed_noise", 0.14), ("var_both", 0.24)):
            v_rows.append({"method": m, "variance_mode": mode, "column": "pool_diversity", "median": val})
    _write_csv(e28 / "particle_contrasts_vs_256.csv", c_rows)
    _write_csv(e28 / "particle_variance_summary.csv", v_rows)
    e28_audit = tmp_path / "e28_audit.json"
    e28_audit.write_text(json.dumps({"flagged_cells": ["selfsup_M128"], "cells": cells}), encoding="utf-8")

    rc = mod.main([
        "--e26_dir", str(e26), "--e26_audit", str(e26_audit),
        "--e28_dir", str(e28), "--e28_audit", str(e28_audit),
    ])
    assert rc == 0
    assert (e26 / "fig_e2_6_steps_clean_timing.png").stat().st_size > 10_000
    assert (e28 / "fig_e2_8_complete.png").stat().st_size > 10_000
