"""Run CPU controls against the local Phase 2 code specified by PILOT."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.environ.get("PILOT", str(Path(__file__).resolve().parents[1] / "phase01_multisolver")))
import run_phase2_pilot as pilot
import sample_annealed_mission as sam
from sample_annealed_mission_overview import lawnmower_round_fn
from common.acquisition import kappa_schedule
from metrics_explore_exploit import ExploreExploitErgodic
from run_exploration_comparison import Evaluator
from svgd_batched import BatchedTsvecSvgdTorch


def synthetic():
    y, x = np.mgrid[0:1:96j, 0:1:96j]
    for i, angle in enumerate(np.arange(8) * np.pi / 8):
        u = (x - .5) * np.cos(angle) + (y - .5) * np.sin(angle)
        v = (y - .5) * np.cos(angle) - (x - .5) * np.sin(angle)
        width = .025 if i % 2 else .055
        line = np.exp(-.5 * ((v / width)**2 + (np.maximum(abs(u) - .34, 0) / width)**2))
        yield f"line_{i}", line / line.max()
        count = 3 + i % 4
        a = angle + np.arange(count) * 2 * np.pi / count
        islands = sum(np.exp(-((x - .5 - .32*np.cos(t))**2 +
                               (y - .5 - .32*np.sin(t))**2) / (2*.05**2)) for t in a)
        yield f"islands_{i}", islands / islands.max()


def run():
    torch.set_num_threads(1)
    shapes = pilot.load_holdout_shapes(25, 96)
    basis = pilot.bspline_basis(25, 128, 5)
    ee = ExploreExploitErgodic(K=10, device="cpu")
    planner = None
    rows = []
    for i, (name, grid) in enumerate(shapes + list(synthetic())):
        truth = torch.from_numpy(grid).float()
        evaluator = Evaluator(truth, ee, "cpu")
        methods = ["lawn4", "raw4", "raw6"]
        if name in ("A", "a_lc", "line_0", "line_1", "islands_0", "islands_1"):
            methods += ["linear10", "dit1", "dit10"]
        for method in methods:
            def observe(r, belief, segments, diag):
                earlier = torch.cat(segments[:-1]) if r else None
                scores, _, _ = evaluator.round_metrics(torch.cat(segments), segments[-1], earlier, belief, diag)
                rows.append(dict(shape=name, method=method, round=r, **{
                    k: float(scores[k]) for k in ("path_len", "seg_len", "E_truth", "belief_rmse", "swept06", "t_round")
                }))

            count = 1 if method == "dit1" else 10
            solver = init = path = None
            if method in ("lawn4", "raw4", "raw6"):
                path = lawnmower_round_fn(6.1 if method == "raw6" else 4., 5)
            else:
                solver = BatchedTsvecSvgdTorch(basis, device="cpu", K=10, arclen_weights=True)
                if method == "linear10":
                    def init(r, start, phi):
                        return torch.from_numpy(pilot.make_linear_rays(start.numpy(), 10, 128, walk_len=6.1))
                elif planner is None:
                    planner = pilot.load_2d_planner("dit630", steps=16, device="cpu")
            sam.run_mission(name, truth, planner if method.startswith("dit") else None,
                            solver, ee, torch.from_numpy(basis).float(), pilot._mission_args("rbf", "cpu"), "cpu",
                            n_rounds=5, n_init=count, n_iters=40 if solver else 0,
                            kappas=[float(kappa_schedule(r, 5, 1., .05)) for r in range(5)],
                            start_pos=(.06, .06), seed=2000 + i*31, cutoff=.2, on_round=observe,
                            path_fn=path, init_fn=init, seg_budget=None if method.startswith("raw") else 4.,
                            select_arclen=True, select_prefix=True)
        pd.DataFrame(rows).to_csv("controls.csv", index=False)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    run()
