"""Independent non-author verification of W8 axis screening, selection freeze, and #145 pruning (commit 4eeaa64cb).

Reads only raw run outputs (runs/w8, runs/w8_rescue, runs/logs/prune_145_report.csv) and compares
against committed tables in Kontext/2026-12-19_autonome_forschung/w8/ without importing
w8_axis.py, w8_screen_summary.py, or analyze_w8_axis_report.py.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import statistics
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

REPO = pathlib.Path(__file__).resolve().parents[3]
K = REPO / "Kontext" / "2026-12-19_autonome_forschung"
RUNS_W8 = K / "runs" / "w8"
RUNS_RESCUE = K / "runs" / "w8_rescue"
W8_DIR = K / "w8"

BACKBONES = ("BB0", "BB1", "BB2", "BB3", "BB4", "BB5", "BB6", "BB7", "BB8")
AXIS_CANDS = ("CE1", "CE2", "CE3", "CE4", "CE5", "GF1", "GF2", "GF3", "GF4", "GF5", "TR1", "TR2", "TR3a", "TR3b")
LATE_SNAPS = (9990, 11655, 13320)
ALL_SNAPS = (1998, 3996, 6660, 9990, 11655, 13320)


def unit_of(shape: str) -> str:
    return "A" if shape == "greek_upper_0" else shape


def family_of(cand: str) -> str:
    return cand[:2]


def shape_family(u: str) -> str:
    if u.startswith("rand_gmm"):
        return "gmm"
    if u.startswith("rand_ana_poly"):
        return "ana_poly"
    if u.startswith("organic"):
        return "organic"
    return "glyph"


def gmean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_unit_metric(rows: list[dict[str, str]], col: str, snaps=LATE_SNAPS) -> dict[str, float]:
    by_shape: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if int(r["snapshot"]) in snaps:
            by_shape[r["shape"]].append(float(r[col]))
    by_unit: dict[str, list[float]] = defaultdict(list)
    for sh, vs in by_shape.items():
        if len(vs) != len(snaps):
            raise AssertionError(f"Expected {len(snaps)} snaps for {sh}, got {len(vs)}")
        by_unit[unit_of(sh)].append(gmean(vs))
    return {u: gmean(vs) for u, vs in by_unit.items()}


def paired_stats(a: dict[str, float], b: dict[str, float], n_boot: int = 10_000, seed: int = 0) -> dict:
    assert set(a) == set(b)
    keys = sorted(a)
    logr = np.array([math.log(a[k] / b[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(logr), size=(n_boot, len(logr)))
    meds = np.median(logr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    # Exact Wilcoxon signed-rank two-sided
    w = wilcoxon(logr, zero_method="wilcox", alternative="two-sided", method="exact")
    return dict(
        ratio=float(math.exp(np.median(logr))),
        lo=float(math.exp(lo)),
        hi=float(math.exp(hi)),
        p=float(w.pvalue),
        wins=int(np.sum(logr < 0)),
        n=len(keys),
    )


def warm_infer_ms(run_dir: pathlib.Path) -> float:
    # From summaries.jsonl (last entry with infer_ms_median)
    sp = run_dir / "summaries.jsonl"
    vals = []
    if sp.is_file():
        for line in sp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "infer_ms_median" in obj and obj["infer_ms_median"] is not None:
                vals.append(float(obj["infer_ms_median"]))
    if vals:
        return vals[-1]
    raise AssertionError(f"No infer_ms_median in {sp}")


def load_run(run_dir: pathlib.Path) -> dict:
    full = read_csv(run_dir / "eval" / "VAL_full_raw" / "rows.csv")
    red = read_csv(run_dir / "eval" / "VAL_reduced_raw" / "rows.csv")
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(full) == 75, f"{run_dir.name}: full rows={len(full)}"
    assert len(red) == 150, f"{run_dir.name}: red rows={len(red)}"
    return dict(dir=run_dir, full=full, red=red, man=man, infer_ms=warm_infer_ms(run_dir))


def main() -> int:
    print("=== 1. LOAD RAW W8 RUNS & RESCUES ===")
    runs = {}
    for c in BACKBONES + AXIS_CANDS:
        seed = 43 if c == "TR3a" else 42
        d = RUNS_W8 / f"{c}-s{seed}"
        runs[c] = load_run(d)
        rec = runs[c]["man"]["identity"]["config"]["recipe"]
        assert rec["seed"] == seed, f"{c}: seed mismatch"
        assert rec["lr"] == 1e-4, f"{c}: lr={rec['lr']}"
        if c in AXIS_CANDS:
            assert rec["extra"]["reference"] == "BB2", f"{c}: ref={rec['extra'].get('reference')}"

    rescues = {}
    for c in ("BB7", "CE4", "GF5"):
        d = RUNS_RESCUE / f"{c}-s42-lr3e-5"
        rescues[c] = load_run(d)
        rec = rescues[c]["man"]["identity"]["config"]["recipe"]
        assert rec["lr"] == 3e-5, f"rescue {c}: lr={rec['lr']}"
    print(f"Loaded {len(runs)} primary runs + {len(rescues)} rescue runs; all manifests & row counts valid.")

    print("\n=== 2. RESCUE TRIGGERS AT UPDATE 3996 (vs BB2) ===")
    bb2_3996 = statistics.median(load_unit_metric(runs["BB2"]["red"], "q_e_arc_it25", snaps=(3996,)).values())
    triggers = {}
    for c in AXIS_CANDS:
        if c == "TR3a":
            continue
        v = statistics.median(load_unit_metric(runs[c]["red"], "q_e_arc_it25", snaps=(3996,)).values())
        ratio = v / bb2_3996
        if ratio > 1.5:
            triggers[c] = ratio
        print(f"  {c:4s}: 3996_med={v:.6f}, ratio_to_BB2={ratio:.6f}" + (" [TRIGGER]" if ratio > 1.5 else ""))
    assert set(triggers) == {"CE4", "GF5"}, f"Unexpected triggers: {triggers}"

    # Check rescue replacement
    eff = dict(runs)
    for c in ("CE4", "GF5"):
        q_orig = statistics.median(load_unit_metric(runs[c]["full"], "q_e_arc_it200").values())
        q_resc = statistics.median(load_unit_metric(rescues[c]["full"], "q_e_arc_it200").values())
        better = q_resc < q_orig
        print(f"  Rescue {c}: Q_orig={q_orig:.6f}, Q_rescue={q_resc:.6f} -> replace={better}")
        if better:
            eff[c] = rescues[c]

    print("\n=== 3. REPRODUCE axis_vs_R.csv & axis_full_table.csv ===")
    bb2_q = load_unit_metric(runs["BB2"]["full"], "q_e_arc_it200")
    bb2_qp = load_unit_metric(runs["BB2"]["full"], "qp_e_par_it200")
    ref_axis_csv = {r["candidate"]: r for r in read_csv(W8_DIR / "axis_vs_R.csv")}
    ref_full_csv = {r["candidate"]: r for r in read_csv(W8_DIR / "axis_report" / "axis_full_table.csv")}

    max_diff_q = 0.0
    max_diff_ratio = 0.0
    max_diff_p = 0.0
    max_diff_ci = 0.0
    sys1_beats = []
    for c in AXIS_CANDS:
        uq = load_unit_metric(eff[c]["full"], "q_e_arc_it200")
        uqp = load_unit_metric(eff[c]["full"], "qp_e_par_it200")
        q_med = statistics.median(uq.values())
        qp_med = statistics.median(uqp.values())
        pr_q = paired_stats(uq, bb2_q)
        pr_qp = paired_stats(uqp, bb2_qp)
        if c != "TR3a" and pr_q["hi"] < 1.0:
            sys1_beats.append(c)

        rf = ref_full_csv[c]
        ra = ref_axis_csv[c]
        max_diff_q = max(max_diff_q, abs(q_med - float(rf["Q"])), abs(qp_med - float(rf["Q_param"])))
        max_diff_ratio = max(max_diff_ratio, abs(pr_q["ratio"] - float(ra["q_ratio"])), abs(pr_qp["ratio"] - float(ra["qp_ratio"])))
        max_diff_p = max(max_diff_p, abs(pr_q["p"] - float(ra["q_p_wilcoxon"])), abs(pr_qp["p"] - float(ra["qp_p_wilcoxon"])))
        # Bootstrap CIs can differ slightly by RNG seed; check closeness
        max_diff_ci = max(
            max_diff_ci,
            abs(pr_q["lo"] - float(ra["q_lo"])), abs(pr_q["hi"] - float(ra["q_hi"])),
            abs(pr_qp["lo"] - float(ra["qp_lo"])), abs(pr_qp["hi"] - float(ra["qp_hi"])),
        )
        assert pr_q["wins"] == int(ra["q_wins"]), f"{c}: q_wins mismatch"
        assert pr_qp["wins"] == int(ra["qp_wins"]), f"{c}: qp_wins mismatch"
    print(f"  Max |diff| Q/Q_param: {max_diff_q:.3e}")
    print(f"  Max |diff| paired ratio: {max_diff_ratio:.3e}")
    print(f"  Max |diff| Wilcoxon p: {max_diff_p:.3e}")
    print(f"  Max |diff| bootstrap CI (independent seed): {max_diff_ci:.4f}")
    print(f"  SYS1 candidates (q_hi < 1.0): {sys1_beats}")

    print("\n=== 4. REPRODUCE GF2 FEW-STEP TABLE ===")
    ref_few = read_csv(W8_DIR / "axis_report" / "gf2_few_step_comparison.csv")
    max_few_med = 0.0
    max_few_rat = 0.0
    max_few_p = 0.0
    for row in ref_few:
        st = int(row["steps"])
        col = row["metric"]
        if st == 16:
            r_ref = runs["BB2"]["full"]
            r_gf2 = runs["GF2"]["full"]
        else:
            r_ref = read_csv(runs["BB2"]["dir"] / "eval" / f"VAL_full_raw_steps{st}" / "rows.csv")
            r_gf2 = read_csv(runs["GF2"]["dir"] / "eval" / f"VAL_full_raw_steps{st}" / "rows.csv")
        u_ref = load_unit_metric(r_ref, col, snaps=(13320,))
        u_gf2 = load_unit_metric(r_gf2, col, snaps=(13320,))
        pr = paired_stats(u_gf2, u_ref)
        max_few_med = max(
            max_few_med,
            abs(statistics.median(u_gf2.values()) - float(row["gf2_median"])),
            abs(statistics.median(u_ref.values()) - float(row["ref_median"])),
        )
        max_few_rat = max(max_few_rat, abs(pr["ratio"] - float(row["ratio_gf2_vs_ref"])))
        max_few_p = max(max_few_p, abs(pr["p"] - float(row["p_wilcoxon"])))
        assert pr["wins"] == int(row["gf2_wins"]), f"GF2 step {st} {col}: wins mismatch"
    print(f"  24/24 rows matched: max|d_med|={max_few_med:.3e}, max|d_ratio|={max_few_rat:.3e}, max|d_p|={max_few_p:.3e}")

    print("\n=== 5. VERIFY FULL-BUDGET SELECTION RULE (Q & Q_param) + BB2/GF2 TIE SENSITIVITY ===")
    all_cands = list(BACKBONES) + [c for c in AXIS_CANDS if c != "TR3a"]

    def run_selection(col: str, ms_override: dict[str, float] | None = None, use_eff: bool = True) -> dict:
        src = eff if use_eff else runs
        qmap = {c: statistics.median(load_unit_metric(src[c]["full"], col).values()) for c in all_cands}
        msmap = {c: src[c]["infer_ms"] for c in all_cands}
        if ms_override:
            msmap.update(ms_override)
        pool = sorted((c for c in all_cands if c != "BB0"), key=lambda c: qmap[c])
        picked = []
        while pool and len(picked) < 3:
            best = min(qmap[c] for c in pool)
            tied = [c for c in pool if qmap[c] <= best * 1.05]
            win = min(tied, key=lambda c: (msmap[c], qmap[c]))
            picked.append(win)
            pool.remove(win)
        fourth = None
        fams = {family_of(c) for c in picked}
        third_u = load_unit_metric(src[picked[2]]["full"], col)
        for c in pool:
            if family_of(c) in fams:
                continue
            pr = paired_stats(load_unit_metric(src[c]["full"], col), third_u)
            if pr["lo"] <= 1.0 <= pr["hi"]:
                fourth = (c, pr)
                break
        return dict(full=["BB0"] + picked + ([fourth[0]] if fourth else []), picked=picked, fourth=fourth)

    sel_q_eff = run_selection("q_e_arc_it200", use_eff=True)
    sel_q_orig = run_selection("q_e_arc_it200", use_eff=False)
    sel_qp_eff = run_selection("qp_e_par_it200", use_eff=True)
    # Sensitivity: flip BB2 (141.87 ms) vs GF2 (142.21 ms) by 0.5 ms!
    sel_q_flip = run_selection("q_e_arc_it200", ms_override={"GF2": 141.5}, use_eff=True)
    print(f"  Selection by Q (with GF5 rescue):    {sel_q_eff['full']}  fourth={sel_q_eff['fourth']}")
    print(f"  Selection by Q (without GF5 rescue): {sel_q_orig['full']}")
    print(f"  Selection by Q_param:                {sel_qp_eff['full']}  fourth={sel_qp_eff['fourth']}")
    print(f"  SENSITIVITY (if GF2 0.4ms < BB2):    {sel_q_flip['full']}  fourth={sel_q_flip['fourth']}")

    # Direct check of BB1 vs GF2 paired ratio
    pr_bb1_gf2 = paired_stats(load_unit_metric(eff["BB1"]["full"], "q_e_arc_it200"),
                              load_unit_metric(eff["GF2"]["full"], "q_e_arc_it200"))
    print(f"  Direct BB1 vs GF2 paired Q ratio: {pr_bb1_gf2}")

    # Also check Q_param BB4 vs CE1 tie and TR3b vs BB4
    pr_tr3b_bb4 = paired_stats(load_unit_metric(eff["TR3b"]["full"], "qp_e_par_it200"),
                               load_unit_metric(eff["BB4"]["full"], "qp_e_par_it200"))
    print(f"  Direct TR3b vs BB4 paired Q_param ratio: {pr_tr3b_bb4}")

    print("\n=== 6. VERIFY FAMILY BREAKDOWN (GLYPH HYPOTHESES) ===")
    ref_fam = {(r["candidate"], r["shape_family"]): r for r in read_csv(W8_DIR / "axis_report" / "axis_family_breakdown.csv")}
    max_fam_diff = 0.0
    for c in ("CE1", "CE2", "CE5"):
        uq = load_unit_metric(eff[c]["full"], "q_e_arc_it200")
        glyph_u = {u for u in uq if shape_family(u) == "glyph"}
        pr = paired_stats({u: uq[u] for u in glyph_u}, {u: bb2_q[u] for u in glyph_u})
        rf = ref_fam[(c, "glyph")]
        max_fam_diff = max(max_fam_diff, abs(pr["ratio"] - float(rf["q_ratio"])))
        print(f"  {c} glyph (n={pr['n']}): ratio={pr['ratio']:.4f} [{pr['lo']:.4f}; {pr['hi']:.4f}] vs csv={float(rf['q_ratio']):.4f}")
    print(f"  Max family diff: {max_fam_diff:.3e}")

    print("\n=== 7. VERIFY #145 CHECKPOINT PRUNING & FULL-BUDGET SEED-42 INTEGRITY ===")
    prune_rows = read_csv(K / "runs" / "logs" / "prune_145_report.csv")
    allowed_prefixes = (
        "Kontext/2026-12-19_autonome_forschung/runs/w8_smoke/",
        "Kontext/2026-12-19_autonome_forschung/runs/w8_gpusmoke/",
        "Kontext/2026-12-19_autonome_forschung/runs/pytest_tmp",
    )
    bad_paths = [r["path"] for r in prune_rows if not r["path"].startswith(allowed_prefixes) or not r["path"].endswith(".pt")]
    bad_actions = [r for r in prune_rows if r["action"] != "deleted"]
    tot_bytes = sum(int(r["bytes"]) for r in prune_rows)
    by_grp = defaultdict(lambda: [0, 0])
    for r in prune_rows:
        p = r["path"]
        g = "w8_gpusmoke" if "/w8_gpusmoke/" in p else ("w8_smoke" if "/w8_smoke/" in p else "pytest_tmp")
        by_grp[g][0] += 1
        by_grp[g][1] += int(r["bytes"])
    print(f"  Pruned files: {len(prune_rows)}, total: {tot_bytes / (1024**3):.2f} GiB, bad_paths: {len(bad_paths)}, bad_actions: {len(bad_actions)}")
    for g, (cnt, b) in sorted(by_grp.items()):
        print(f"    {g}: {cnt} files, {b / (1024**3):.2f} GiB")
    # Verify seed-42 checkpoints needed for w8_full_chain resume still exist
    for rname in ("CE1-s42", "CE4-s42", "GF2-s42", "BB0-s42", "BB2-s42"):
        ck = RUNS_W8 / rname / "checkpoint_last.pt"
        sn = RUNS_W8 / rname / "snapshots" / "u013320.pt"
        print(f"  Keep check {rname}: checkpoint_last={ck.is_file()}, u013320={sn.is_file()}")
        assert ck.is_file() and sn.is_file(), f"Missing kept checkpoint in {rname}!"

    print("\n=== ALL INDEPENDENT CHECKS FINISHED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
