"""Stage A0: how often does the production augmentation clip to the unit square?

Measured per shape family on the LM training DB with the production augmentation
ranges (rot +-20 deg, scale 0.75-1.25, trans +-0.08, noise 0.015, no flip).
Values exactly 0.0 or 1.0 after `augment_batch_torch` can only come from the clamp.
Particles are drawn with the training sampler (`sample_particles`, uniform over the
support) from 128x128 density grids, so the particle numbers are the real ones.
"""

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import _paths  # noqa: F401
import numpy as np
import torch

from flow_matching_runner_start import augment_batch_torch, sample_particles
from shape_library import pdf_on_grid

REPO = _paths.THIS_DIR.parents[2]
DB = REPO / "transfer" / "ergodic_dataset_lm_nxi25.db"


def family(name: str) -> str:
    base = re.split(r"[#@]", name)[0]
    fam = re.sub(r"_?\d+$", "", base)
    return fam if fam in {
        "rand_gmm", "rand_ana_poly", "rand_gmm_complex", "rand_ana_poly_complex", "flat_ped",
        "flat_broad", "flat_blur", "flat_ring", "cjk", "organic", "korean", "greek_lower",
        "greek_upper", "digit"} else "letters_other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_family", type=int, default=60)
    ap.add_argument("--reps", type=int, default=20, help="augmentation draws per row")
    ap.add_argument("--out", default=str(_paths.THIS_DIR / "results" / "a0_clipping.json"))
    args = ap.parse_args()

    con = sqlite3.connect(DB)
    rows = con.execute("SELECT shape_name, control_points, density_params FROM ergodic_pairs "
                       "WHERE split='train' ORDER BY id").fetchall()
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[family(r[0])].append(r)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    res = {}
    for fam, lst in sorted(by_fam.items()):
        pick = [lst[i] for i in rng.choice(len(lst), size=min(args.per_family, len(lst)), replace=False)]
        X = torch.tensor(np.stack([np.frombuffer(r[1], dtype=np.float32).reshape(25, 2) for r in pick]))
        grids = torch.tensor(np.stack([np.asarray(pdf_on_grid(json.loads(r[2]), resolution=128)[0],
                                                  dtype=np.float32) for r in pick]))
        grids = grids / grids.amax(dim=(1, 2), keepdim=True).clamp(min=1e-12)
        n_tr, n_cp, n_p, w_p, w_tot = 0, 0, 0, 0.0, 0.0
        tr_any = 0
        for _ in range(args.reps):
            parts = sample_particles(grids, torch.arange(len(pick)), 256, "cpu", mode="uniform")
            xa, pa = augment_batch_torch(X.clone(), parts, p_flip=0.0, rot_range=20.0,
                                         scale_range=(0.75, 1.25), trans_range=0.08, noise_std=0.015)
            cl = ((xa <= 0.0) | (xa >= 1.0)).any(-1)
            tr_any += int(cl.any(1).sum())
            n_tr += cl.shape[0]
            n_cp += int(cl.sum())
            pc = ((pa[..., :2] <= 0.0) | (pa[..., :2] >= 1.0)).any(-1)
            n_p += int(pc.sum())
            w_p += float((pa[..., 2] * pc).sum())
            w_tot += float(pa[..., 2].sum())
        res[fam] = {
            "n_rows_train": len(lst),
            "traj_with_clipped_cp_pct": round(100 * tr_any / n_tr, 1),
            "cps_clipped_pct": round(100 * n_cp / (n_tr * 25), 2),
            "particles_clipped_pct": round(100 * n_p / (n_tr * 256), 2),
            "particle_weight_clipped_pct": round(100 * w_p / max(w_tot, 1e-12), 2),
        }
        print(f"{fam:24s} {res[fam]}")
    tot_rows = sum(v["n_rows_train"] for v in res.values())
    res["_weighted_by_train_rows"] = {
        k: round(sum(v[k] * v["n_rows_train"] for v in res.values() if isinstance(v, dict) and "n_rows_train" in v) / tot_rows, 2)
        for k in ("traj_with_clipped_cp_pct", "cps_clipped_pct", "particles_clipped_pct", "particle_weight_clipped_pct")}
    print("weighted:", res["_weighted_by_train_rows"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
