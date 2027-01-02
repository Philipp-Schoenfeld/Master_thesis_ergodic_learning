"""Generate and audit the frozen HOLD60 stratified confirmation set for Part B (#175).

HOLD60 consists of 60 unseen 2D target densities (seeds >= 950000) stratified into three equal strata:
  - standard  (20): VAL family mix (6 unseen Cyrillic glyphs, 2 gmm, 3 gmm_complex,
                    3 ana_poly, 3 ana_poly_complex, 3 organic)
  - tour_weak (20): 5 far, 5 imbalance, 5 thin (from stress_shapes generators) + 5 flat plateaus
  - rings     (20): 20 hollow elliptic rings (negative control and mix1 tail-protection test)

Disjointness audit (64x64 grid, Hellinger distance):
  - H > 0.10 against all 750 training shapes (raw alpha=0 and smoothed alpha=1e-3),
  - H > 0.10 against all 25 VAL shapes, all 25 CONF25 shapes, and all 126 stress shapes,
  - pairwise H > 0.10 within HOLD60 itself, and 60 unique SHA-256 hashes.

Run from the repository root:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/hold60_shapes.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ARCH = Path(__file__).resolve().parents[1]
if str(ARCH) not in sys.path:
    sys.path.insert(0, str(ARCH))
EVAL_DIR = ARCH / "evaluation_full_matrix"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from ergodic_dataset_generator import shape_library as lib  # noqa: E402
from evaluation_full_matrix import stress_shapes  # noqa: E402
from research_2026_12 import confirm_shapes, ro_db  # noqa: E402
from research_2026_12.belief_metrics import normalize_density  # noqa: E402

OUT = ARCH.parent / "Kontext/2026-12-19_autonome_forschung/hold60"
# Six visually distinct Cyrillic glyphs not present in the 775-shape dataset or CONF25.
GLYPHS = "ЧЪЫЭЮЉ"
STANDARD_FAMILIES = (
    ("gmm", 2),
    ("gmm_complex", 3),
    ("ana_poly", 3),
    ("ana_poly_complex", 3),
    ("organic", 3),
)
FAR_DISTANCES = (0.25, 0.30, 0.35, 0.40, 0.45)
IMBALANCE_RHOS = (0.20, 0.12, 0.08, 0.05, 0.03)
THIN_SIGMAS = (0.028, 0.022, 0.018, 0.015, 0.012)
RING_RADII = tuple(np.linspace(0.16, 0.36, 20).round(4).tolist())
STRATA = ("standard", "tour_weak", "rings")
# Stratified 12-shape subset (4 per stratum: indices 0, 5, 10, 15 within each stratum) for wall-clock timing.
CLOCK_INDICES_PER_STRATUM = (0, 5, 10, 15)


def _make_plateau(rng: np.random.Generator) -> dict:
    """Flat broad plateau target (rotated rectangle, broad annulus-free disk, or L-slab)
    built from densely overlapping Gaussians so the interior has no sharp isolated peaks."""
    kind = int(rng.integers(0, 3))
    sigma = float(rng.uniform(0.045, 0.060))
    spacing = 0.040
    xs = np.arange(0.12, 0.881, spacing)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    center = rng.uniform(0.38, 0.62, size=2)
    rot = float(rng.uniform(0.0, np.pi))
    c, s = np.cos(rot), np.sin(rot)
    R = np.array([[c, s], [-s, c]])
    rel = (pts - center) @ R.T
    if kind == 0:
        hx = float(rng.uniform(0.22, 0.30))
        hy = float(rng.uniform(0.12, 0.20))
        mask = (np.abs(rel[:, 0]) <= hx) & (np.abs(rel[:, 1]) <= hy)
    elif kind == 1:
        rx = float(rng.uniform(0.22, 0.30))
        ry = float(rng.uniform(0.14, 0.24))
        mask = ((rel[:, 0] / rx) ** 2 + (rel[:, 1] / ry) ** 2) <= 1.0
    else:
        hx = float(rng.uniform(0.24, 0.30))
        hy = float(rng.uniform(0.24, 0.30))
        arm = float(rng.uniform(0.10, 0.14))
        in_box = (np.abs(rel[:, 0]) <= hx) & (np.abs(rel[:, 1]) <= hy)
        cut = (rel[:, 0] > -hx + 2 * arm) & (rel[:, 1] > -hy + 2 * arm)
        mask = in_box & (~cut)
    chosen = pts[mask]
    if len(chosen) < 12:
        raise RuntimeError(f"Plateau generator yielded too few points ({len(chosen)})")
    mix = stress_shapes.Mixture()
    mix.island([(p, sigma, 1.0 / len(chosen)) for p in chosen])
    return mix.shape_def()


def _make_hold_ring(rng: np.random.Generator, r: float) -> dict:
    """Hollow elliptic ring with varied center, eccentricity, orientation, and stroke width."""
    max_shift = max(0.03, min(0.18, 0.40 - r))
    center = np.array([0.5, 0.5]) + rng.uniform(-max_shift, max_shift, size=2)
    ecc = float(rng.uniform(0.75, 1.0))
    rot = float(rng.uniform(0.0, np.pi))
    sigma = float(rng.uniform(0.016, 0.028))
    pts = stress_shapes.ellipse(center, r, r * ecc, rot, n=72)
    pts = np.clip(pts, stress_shapes.MARGIN, 1.0 - stress_shapes.MARGIN)
    mix = stress_shapes.Mixture()
    mix.island(stress_shapes.chain(pts, sigma, 1.0))
    return mix.shape_def()


def definitions():
    """Yield (name, stratum, subtype, seed_or_none, shape_params) for all 60 HOLD60 shapes."""
    # Stratum 1: standard (20)
    for char in GLYPHS:
        yield f"h60_std_U{ord(char):04X}", "standard", "glyph", None, lib._letter(char)
    seed = 950000
    for family, count in STANDARD_FAMILIES:
        for _ in range(count):
            yield f"h60_std_{family}_{seed}", "standard", family, seed, getattr(lib, "_rand_" + family)(seed)
            seed += 1

    # Stratum 2: tour_weak (20)
    seed = 950100
    for d in FAR_DISTANCES:
        rng = np.random.default_rng(seed)
        yield f"h60_tw_far_{seed}", "tour_weak", "far", seed, stress_shapes.make_far(rng, d).shape_def()
        seed += 1
    for rho in IMBALANCE_RHOS:
        rng = np.random.default_rng(seed)
        yield f"h60_tw_imbalance_{seed}", "tour_weak", "imbalance", seed, stress_shapes.make_imbalance(rng, rho).shape_def()
        seed += 1
    for sigma in THIN_SIGMAS:
        rng = np.random.default_rng(seed)
        skel = stress_shapes.polyline_skeleton(rng)
        yield f"h60_tw_thin_{seed}", "tour_weak", "thin", seed, stress_shapes.make_thin(rng, sigma, skel).shape_def()
        seed += 1
    for _ in range(5):
        rng = np.random.default_rng(seed)
        yield f"h60_tw_plateau_{seed}", "tour_weak", "plateau", seed, _make_plateau(rng)
        seed += 1

    # Stratum 3: rings (20)
    seed = 950200
    for r in RING_RADII:
        rng = np.random.default_rng(seed)
        yield f"h60_ring_{seed}", "rings", "ring", seed, _make_hold_ring(rng, r)
        seed += 1


def render_grid(params: dict, resolution: int = 64) -> np.ndarray:
    """Render any shape_library or stress_shapes shape_def dict to a [0, 1]-max-normalized grid."""
    if "means" in params and "covs" in params and "weights" in params and "type" not in params:
        # stress_shapes Mixture.shape_def() format
        a = stress_shapes.island_grids(params, [list(range(len(params["means"])))], resolution).sum(0)
        a = np.asarray(a, dtype=np.float32)
        if not np.isfinite(a).all() or a.min() < 0 or a.max() <= 0:
            raise ValueError("Invalid mixture density")
        return a / a.max()
    return confirm_shapes.grid(params, resolution)


def load_hold60(resolution: int = 64):
    """Return [(name, grid), ...] for all 60 HOLD60 targets."""
    return [(name, render_grid(params, resolution)) for name, _, _, _, params in definitions()]


def metadata():
    """Return {name: {'stratum': ..., 'subtype': ..., 'seed': ...}} for all 60 HOLD60 targets."""
    return {
        name: {"stratum": stratum, "subtype": subtype, "seed": seed}
        for name, stratum, subtype, seed, _ in definitions()
    }


def clock_subset_names() -> list[str]:
    """Deterministic stratified 12-shape subset (4 per stratum) for wall-clock timing."""
    by_stratum = {s: [] for s in STRATA}
    for name, stratum, _, _, _ in definitions():
        by_stratum[stratum].append(name)
    out = []
    for s in STRATA:
        for idx in CLOCK_INDICES_PER_STRATUM:
            out.append(by_stratum[s][idx])
    return out


def _nearest_self(items):
    roots = np.stack([np.sqrt(normalize_density(a, alpha=0.0)).ravel() for _, a in items])
    aff = roots @ roots.T
    np.fill_diagonal(aff, -1.0)
    idx = aff.argmax(axis=1)
    return [(items[i][0], float(np.sqrt(max(0.0, 1.0 - float(row[i]))))) for row, i in zip(aff, idx)]


def audit(min_h: float = 0.10):
    """Verify seed disjointness, hash uniqueness, and H > min_h against train, VAL, CONF25, stress, and self."""
    with ro_db.ro_connect(confirm_shapes.DB) as db:
        rows = db.execute(
            "SELECT DISTINCT split,shape_name,density_params FROM ergodic_pairs ORDER BY split,shape_name"
        ).fetchall()
    meta = list(definitions())
    if len(meta) != 60:
        raise ValueError(f"Expected 60 HOLD60 shapes, got {len(meta)}")
    counts = {s: sum(1 for _, st, _, _, _ in meta if st == s) for s in STRATA}
    if counts != {"standard": 20, "tour_weak": 20, "rings": 20}:
        raise ValueError(f"Unexpected stratum counts: {counts}")
    seeds = [seed for _, _, _, seed, _ in meta if seed is not None]
    if len(seeds) != 54 or len(set(seeds)) != 54 or min(seeds) < 950000:
        raise ValueError("Seed collision or seed < 950000")

    def split(key):
        return [(n, confirm_shapes.grid(json.loads(p), 64)) for s, n, p in rows if s == key]

    train = split("train")
    val = split("val")
    conf25 = confirm_shapes.load_conf25(64)
    stress = [
        (s["name"], (stress_shapes.island_grids(s["shape_def"], s["islands"], 64).sum(0)).astype(np.float32))
        for s in stress_shapes.build(6)
    ]
    stress = [(n, g / g.max()) for n, g in stress]

    hold = [(n, render_grid(p, 64)) for n, _, _, _, p in meta]
    digests = confirm_shapes.hashes(hold)
    if len(set(digests.values())) != 60:
        raise ValueError("Duplicate HOLD60 density hash")

    h_train = confirm_shapes.nearest(hold, train, alpha=0.0)
    h_train_smooth = confirm_shapes.nearest(hold, train, alpha=1e-3)
    h_val = confirm_shapes.nearest(hold, val, alpha=0.0)
    h_conf = confirm_shapes.nearest(hold, conf25, alpha=0.0)
    h_stress = confirm_shapes.nearest(hold, stress, alpha=0.0)
    h_self = _nearest_self(hold)

    checks = {
        "train": min(h for _, h in h_train),
        "train_alpha001": min(h for _, h in h_train_smooth),
        "val": min(h for _, h in h_val),
        "conf25": min(h for _, h in h_conf),
        "stress": min(h for _, h in h_stress),
        "self": min(h for _, h in h_self),
    }
    failed = {k: v for k, v in checks.items() if v <= min_h}
    if failed:
        raise ValueError(f"Insufficient separation (min_h={min_h}): {failed}")
    return hold, meta, digests, dict(
        train=h_train,
        train_smooth=h_train_smooth,
        val=h_val,
        conf25=h_conf,
        stress=h_stress,
        self=h_self,
        min_summary=checks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--overwrite", action="store_true")
    a = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from evaluation_full_matrix.viz import CMAP

    hold, meta, digests, dists = audit()
    a.out.mkdir(parents=True, exist_ok=a.overwrite)
    csv_path = a.out / "nearest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([
            "name", "stratum", "subtype", "seed", "in_clock_subset",
            "nearest_train", "H_train", "H_train_alpha001",
            "nearest_val", "H_val",
            "nearest_conf25", "H_conf25",
            "nearest_stress", "H_stress",
            "nearest_self", "H_self",
            "sha256_grid64",
        ])
        clock_set = set(clock_subset_names())
        for i, (name, stratum, subtype, seed, _) in enumerate(meta):
            w.writerow([
                name, stratum, subtype, "" if seed is None else seed, int(name in clock_set),
                dists["train"][i][0], f"{dists['train'][i][1]:.6f}", f"{dists['train_smooth'][i][1]:.6f}",
                dists["val"][i][0], f"{dists['val'][i][1]:.6f}",
                dists["conf25"][i][0], f"{dists['conf25'][i][1]:.6f}",
                dists["stress"][i][0], f"{dists['stress'][i][1]:.6f}",
                dists["self"][i][0], f"{dists['self'][i][1]:.6f}",
                digests[name],
            ])

    fig, axes = plt.subplots(6, 10, figsize=(18, 12), layout="constrained")
    fig.suptitle(
        "HOLD60 Stratified Confirmation Set (Rows 1-2: Standard, Rows 3-4: Tour-Weak, Rows 5-6: Rings)",
        color="#1A1A2E",
        fontsize=13,
    )
    for ax, (name, grid), (_, stratum, subtype, _, _), (_, ht) in zip(axes.flat, hold, meta, dists["train"]):
        ax.imshow(grid, origin="lower", cmap=CMAP, alpha=0.55, extent=(0, 1, 0, 1))
        short = name.replace("h60_std_", "").replace("h60_tw_", "").replace("h60_ring_", "r_")
        ax.set_title(f"{short}\nH_tr={ht:.2f}", fontsize=7, color="#1A1A2E")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(alpha=0.2)
        for spine in ax.spines.values():
            spine.set_color("#ccc")
    fig.savefig(a.out / "panel.png", dpi=160, facecolor="white")
    plt.close(fig)

    print("HOLD60 audit PASSED. Minimum Hellinger distances:")
    for k, v in dists["min_summary"].items():
        print(f"  {k:<16}: min H = {v:.4f}")
    for s in STRATA:
        vals = [dists["train"][i][1] for i, m in enumerate(meta) if m[1] == s]
        q = np.quantile(vals, [0.0, 0.25, 0.5, 0.75, 1.0])
        print(f"  stratum {s:<10} H_train quantiles: {[round(float(x), 3) for x in q]}")


if __name__ == "__main__":
    main()
