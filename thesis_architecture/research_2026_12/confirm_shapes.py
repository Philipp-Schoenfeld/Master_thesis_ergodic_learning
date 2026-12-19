"""Generate and audit the frozen P1 confirmation set. Run from the repository root."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARCH))
from ergodic_dataset_generator import shape_library as lib
from research_2026_12 import ro_db
from research_2026_12.belief_metrics import normalize_density

OUT = ARCH.parent / "Kontext/2026-12-19_autonome_forschung/conf25"
DB = ARCH / "ergodic_dataset_generator/ergodic_dataset_775.db"
GLYPHS = "БДЖИФЦШЯ"
FAMILIES = (("gmm", 2, 0), ("gmm_complex", 4, 5000),
            ("ana_poly", 3, 1000), ("ana_poly_complex", 4, 6000),
            ("organic", 4, 7000))


def definitions():
    for char in GLYPHS:
        yield f"conf_U{ord(char):04X}", "glyph", None, lib._letter(char)
    seed = 900000
    for family, count, _ in FAMILIES:
        for _ in range(count):
            yield f"conf_{family}_{seed}", family, seed, getattr(lib, "_rand_" + family)(seed)
            seed += 1


def grid(params, resolution):
    a = np.asarray(lib.pdf_on_grid(params, resolution)[0], dtype=np.float32)
    if not np.isfinite(a).all() or a.min() < 0 or a.max() <= 0:
        raise ValueError("Invalid density")
    return a / a.max()


def load_conf25(resolution=96):
    return [(name, grid(params, resolution)) for name, _, _, params in definitions()]


def hashes(shapes):
    return {name: hashlib.sha256(a.astype("<f4").tobytes()).hexdigest() for name, a in shapes}


def nearest(targets, train, alpha=0):
    def roots(items):
        return np.stack([np.sqrt(normalize_density(a, alpha=alpha)).ravel() for _, a in items])
    affinity = roots(targets) @ roots(train).T
    return [(train[i][0], float(np.sqrt(max(0, 1 - row[i]))))
            for row, i in zip(affinity, affinity.argmax(axis=1))]


def audit():
    with ro_db.ro_connect(DB) as db:
        rows = db.execute("SELECT DISTINCT split,shape_name,density_params FROM ergodic_pairs "
                          "ORDER BY split,shape_name").fetchall()
    meta = list(definitions())
    seeds = {seed for _, _, seed, _ in meta if seed is not None}
    old = set()
    for _, name, _ in rows:
        family, _, idx = name.removeprefix("rand_").rpartition("_")
        for key, _, offset in FAMILIES:
            if key == family:
                old.add(offset + int(idx))
    if len(seeds) != 17 or min(seeds) < 900000 or seeds & old:
        raise ValueError("Seed collision")
    def split(key):
        return [(n, grid(json.loads(p), 64)) for s, n, p in rows if s == key]
    val, train = split("val"), split("train")
    if (len(train) != 750 or len(dict(train)) != 750 or len(val) != 25
            or set(dict(val)) != set(lib.VALIDATION_SHAPES) or dict(train).keys() & dict(val).keys()):
        raise ValueError("Unexpected dataset split")
    conf = [(n, grid(p, 64)) for n, _, _, p in meta]
    if len(set(hashes(conf).values())) != 25:
        raise ValueError("Duplicate target")
    targets = conf + val
    raw = nearest(targets, train)
    smooth = nearest(targets, train, 1e-3)
    if min(h for _, h in raw[:25] + smooth[:25] + nearest(conf, val)) <= .1:
        raise ValueError("Insufficient separation")
    return conf, meta, targets, raw, smooth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    import matplotlib
    matplotlib.use("Agg")
    from evaluation_full_matrix.viz import CMAP
    import matplotlib.pyplot as plt

    conf, meta, targets, raw, smooth = audit()
    out.mkdir(parents=True, exist_ok=False)
    digest = hashes(targets)
    with (out / "nearest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["split", "name", "family", "seed", "nearest_train", "H",
                         "nearest_train_alpha001", "H_alpha001", "sha256_grid64"])
        for i, (name, _) in enumerate(targets):
            group = meta[i][1:3] if i < 25 else ("", "")
            writer.writerow(["CONF25" if i < 25 else "VAL", name, *group, *raw[i],
                             *smooth[i], digest[name]])
    fig, axes = plt.subplots(5, 5, figsize=(11, 12), layout="constrained")
    fig.suptitle("CONF25   /   Hellinger distance to nearest training density", color="#1A1A2E")
    for ax, (name, a), (_, h) in zip(axes.flat, conf, raw):
        ax.imshow(a, origin="lower", cmap=CMAP, alpha=.55, extent=(0, 1, 0, 1))
        ax.set_title(name[5:].replace("_", " ") + f"\nH = {h:.3f}", fontsize=9, color="#1A1A2E")
        ax.tick_params(labelsize=7, colors="#555")
        ax.grid(alpha=.2)
        for spine in ax.spines.values():
            spine.set_color("#ccc")
    fig.savefig(out / "panel.png", dpi=160, facecolor="white")
    plt.close(fig)
    for label, subset in [("CONF25", raw[:25]), ("VAL", raw[25:])]:
        print(label, np.quantile([h for _, h in subset], [0, .25, .5, .75, 1]))


if __name__ == "__main__":
    main()

