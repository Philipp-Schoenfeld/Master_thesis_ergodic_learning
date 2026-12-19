"""Training-DB quality probe: how good are the stored teacher trajectories under the evaluation objective?

For a seeded sample of DB rows (train) plus all `val` rows, the stored teacher (25 control points, degree 5,
rendered at 128 points like Stage A) is scored with the Stage A metrics (E_arclen, E_param, Hellinger, path
length, start error) and then refined with the deployment refiner (Adam, beta = 100, arc-length weights) for
200 and 1000 iterations, starting from the teacher itself. The refined/teacher E_arclen ratio measures how far
the labels are from a local optimum of the evaluation objective, i.e. how much better a relabelled DB could be.

Controls (Codex review 2026-12-18): the same refinement without arc-length weights (parameter time), both scored
under both metrics; an equal-distance score (teacher and refined curve both cut to the shorter of the two lengths
and resampled identically, both E_arclen values exported as `*_eq_teacher_e_arc` / `*_eq_e_arc`);
smoothness also under constant-speed execution (arc-length resampling, total time 1).

A whole-DB pass (no solver) reports the stored selection statistics (hellinger, smooth, selection fallback,
eligible candidates, control points outside [0, 1], start point vs first control point, global duplicates).

    python db_quality_probe.py --n_train 200 --device cuda --out results/db_quality_lm_nxi25.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import time
from pathlib import Path

import _paths  # noqa: F401
import numpy as np

from solver_adapters import (bspline_basis, compute_phi_k, ergodic_arclen_batch, ergodic_param_batch,
                             hellinger_kde_batch, path_length_batch, run_unified_solver)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_DB = REPO / "transfer" / "ergodic_dataset_lm_nxi25.db"
ITERS = (20, 200, 1000)
SMOOTH_KEYS = ("acc_rms", "jerk_rms", "curv_p95")


def smoothness(curve: np.ndarray) -> dict:
    """Teacher-study derivative statistics (total time 1) in spline parameter time and under constant-speed
    execution (`cs_` keys: the curve resampled uniformly in arc length), plus the share of points within 0.03
    of the border."""
    from teacher_study.pipeline import _arclength_resample, derivative_stats
    c = curve.astype(np.float64)
    st = derivative_stats(c)
    cs = derivative_stats(_arclength_resample(c[0], c.shape[1])[None])
    out = {k: float(st[k][0]) for k in SMOOTH_KEYS}
    out.update({f"cs_{k}": float(cs[k][0]) for k in ("acc_rms", "jerk_rms")})
    out["outside"] = float(((c < 0.03) | (c > 0.97)).any(-1).mean())
    return out


def prefix_by_length(curve: np.ndarray, length: float, n: int = 128) -> np.ndarray:
    """The first `length` of a (1, T, 2) curve, resampled to n points uniformly in arc length.
    Raises if the curve is shorter than `length` (callers must pass a common length both curves reach)."""
    x = curve[0].astype(np.float64)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
    if length > s[-1] * (1 + 1e-9):
        raise ValueError(f"curve length {s[-1]:.6f} < requested prefix {length:.6f}")
    u = np.linspace(0.0, min(length, s[-1]), n)
    return np.stack([np.interp(u, s, x[:, 0]), np.interp(u, s, x[:, 1])], axis=1)[None].astype(np.float32)


def matched_distance(a: np.ndarray, b: np.ndarray, score, n: int = 128) -> tuple[float, float, float]:
    """Score two (1, T, 2) curves at equal travelled distance: both are cut to the shorter of the two lengths
    and resampled identically (n points, uniform in arc length). Returns (common length, score(a), score(b))."""
    la, lb = (float(path_length_batch(c)[0]) for c in (a, b))
    common = min(la, lb)
    return common, float(score(prefix_by_length(a, common, n))), float(score(prefix_by_length(b, common, n)))


def whole_db_stats(con) -> dict:
    rows = con.execute("SELECT split, hellinger, smooth, selection_fallback, n_eligible, control_points, "
                       "length, ergodic_error, x0, trajectory FROM ergodic_pairs").fetchall()
    all_keys = [r[5] for r in rows]
    out = {}
    for split in sorted({r[0] for r in rows}):
        sel = [r for r in rows if r[0] == split]
        cps = np.stack([np.frombuffer(r[5], dtype=np.float32).reshape(25, 2) for r in sel])
        keys = {c.tobytes() for c in cps}
        x0 = np.array([json.loads(r[8]) for r in sel], dtype=np.float32)
        num = lambda i: np.array([np.nan if r[i] is None else r[i] for r in sel], dtype=float)  # noqa: E731
        out[split] = dict(
            n=len(sel), hellinger_median=np.nanmedian(num(1)), hellinger_p90=np.nanpercentile(num(1), 90),
            smooth_median=np.nanmedian(num(2)), fallback_rows=int(np.nansum(num(3))),
            eligible_median=np.nanmedian(num(4)), eligible_min=np.nanmin(num(4)),
            cps_outside_rows=int(((cps < 0) | (cps > 1)).any(axis=(1, 2)).sum()),
            nonfinite_cps_rows=int((~np.isfinite(cps)).any(axis=(1, 2)).sum()),
            nonfinite_traj_rows=int(sum(not np.isfinite(np.frombuffer(r[9], dtype=np.float32)).all() for r in sel)),
            start_vs_cp0_max=float(np.abs(cps[:, 0] - x0).max()),
            duplicate_rows_in_split=len(sel) - len(keys),
            duplicate_rows_global=len(all_keys) - len(set(all_keys)), length_median=np.nanmedian(num(6)),
            stored_erg_error_median=np.nanmedian(num(7)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--n_train", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resolution", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(HERE / "results" / "db_quality_lm_nxi25.csv"))
    a = ap.parse_args(argv)
    from shape_library import pdf_on_grid

    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    stats = whole_db_stats(con)
    for split, s in stats.items():
        print(split, json.dumps({k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in s.items()}))
    ids = [r[0] for r in con.execute("SELECT id FROM ergodic_pairs WHERE split='train' ORDER BY id")]
    rng = np.random.default_rng(a.seed)
    pick = sorted(rng.choice(ids, size=min(a.n_train, len(ids)), replace=False).tolist())
    pick += [r[0] for r in con.execute("SELECT id FROM ergodic_pairs WHERE split='val' ORDER BY id")]
    B = bspline_basis(25, 128, 5)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "split", "shape", "stored_hellinger", "teacher_e_arc", "teacher_e_par", "teacher_hel",
              "teacher_len", "start_err"] + [f"ref_e_arc_it{i}" for i in ITERS] + ["ref_len_it1000", "ref_ms"]
    fields += ["ref_e_par_it1000", "par_e_arc", "par_e_par", "par_len"]
    fields += [f"{who}_eq_{k}" for who in ("ref", "par") for k in ("len", "teacher_e_arc", "e_arc")]
    fields += [f"{who}_{k}" for who in ("teacher", "ref", "par")
               for k in (*SMOOTH_KEYS, "cs_acc_rms", "cs_jerk_rms", "outside")]
    t_all = time.perf_counter()
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for n, rid in enumerate(pick):
            split, name, params, x0, cps_blob, stored_h = con.execute(
                "SELECT split, shape_name, density_params, x0, control_points, hellinger FROM ergodic_pairs "
                "WHERE id=?", (rid,)).fetchone()
            d, _, _ = pdf_on_grid(json.loads(params), resolution=a.resolution)
            phi = np.asarray(d, dtype=np.float32)
            phi = phi / max(float(phi.max()), 1e-12)
            phi_k, k_idx, Lam = compute_phi_k(phi, K=10)
            start = np.asarray(json.loads(x0), dtype=np.float32)
            cps = np.frombuffer(cps_blob, dtype=np.float32).reshape(25, 2)
            curve = (B @ cps)[None].astype(np.float32)
            tr = run_unified_solver("adam", curve, phi=phi, phi_k=phi_k, start=start, B=B, n_iters=max(ITERS),
                                    checkpoints=list(ITERS), device=a.device, arclen_weights=True)
            row = dict(id=rid, split=split, shape=name, stored_hellinger=stored_h,
                       teacher_e_arc=float(ergodic_arclen_batch(curve, phi_k, k_idx, Lam)[0]),
                       teacher_e_par=float(ergodic_param_batch(curve, phi_k, k_idx, Lam)[0]),
                       teacher_hel=float(hellinger_kde_batch(curve, phi)[0]),
                       teacher_len=float(path_length_batch(curve)[0]),
                       start_err=float(np.abs(curve[0, 0] - start).max()), ref_ms=round(tr.total_ms, 1))
            row.update({f"teacher_{k}": v for k, v in smoothness(curve).items()})
            # control: identical budget and settings, parameter-time objective
            tp = run_unified_solver("adam", curve, phi=phi, phi_k=phi_k, start=start, B=B, n_iters=max(ITERS),
                                    checkpoints=[max(ITERS)], device=a.device, arclen_weights=False)
            cp = np.asarray(tp.curves[-1])[:1]
            row.update(par_e_arc=float(ergodic_arclen_batch(cp, phi_k, k_idx, Lam)[0]),
                       par_e_par=float(ergodic_param_batch(cp, phi_k, k_idx, Lam)[0]),
                       par_len=float(path_length_batch(cp)[0]))
            e_arc = lambda c: ergodic_arclen_batch(c, phi_k, k_idx, Lam)[0]  # noqa: E731
            row.update(zip(("par_eq_len", "par_eq_teacher_e_arc", "par_eq_e_arc"),
                           matched_distance(curve, cp, e_arc)))
            row.update({f"par_{k}": v for k, v in smoothness(cp).items()})
            for it, cv in zip(tr.iters, tr.curves):
                if int(it) in ITERS:
                    row[f"ref_e_arc_it{int(it)}"] = float(ergodic_arclen_batch(cv, phi_k, k_idx, Lam)[0])
                if int(it) == max(ITERS):
                    cv1 = np.asarray(cv)[:1]
                    row["ref_len_it1000"] = float(path_length_batch(cv1)[0])
                    row["ref_e_par_it1000"] = float(ergodic_param_batch(cv1, phi_k, k_idx, Lam)[0])
                    row.update(zip(("ref_eq_len", "ref_eq_teacher_e_arc", "ref_eq_e_arc"),
                                   matched_distance(curve, cv1, e_arc)))
                    row.update({f"ref_{k}": v for k, v in smoothness(cv1).items()})
            w.writerow(row)
            fh.flush()
            if n % 25 == 0:
                print(f"[{time.perf_counter() - t_all:6.0f}s] {n + 1}/{len(pick)} {name}", flush=True)
    with out.with_suffix(".stats.json").open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, default=float)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
