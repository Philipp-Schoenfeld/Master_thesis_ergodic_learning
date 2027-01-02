"""Compare tab_part_b_confirmation.tex cell by cell with its source CSVs.

Standalone (does not import export_thesis_tables.py). Also recomputes the Holm
correction from the raw p-values. Exit code 0 only if everything matches.

Run from the repository root:
  .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/check_part_b_table.py
"""
import csv
import pathlib
import re
import sys

BASE = pathlib.Path(__file__).resolve().parents[1]
FILES = ("t1_f_b1_primary", "t1_f_b1_mix_rings", "t2_f_b2_primary")
STRATA = {"standard": "Standard", "tour_weak": "Difficult",
          "rings": "Hollow rings", "all": "All shapes"}
VERDICTS = {"inconclusive": "Open", "prior_helps": "A better", "prior_loses": "B better"}


def parse_p(cell: str) -> tuple[float, float]:
    """Return the printed p-value and half a unit of its last printed digit."""
    m = re.search(r"(\d+\.\d+)\\times 10\^\{(-?\d+)\}", cell)
    mantissa, scale = (m[1], 10.0 ** int(m[2])) if m else (cell, 1.0)
    digits = len(mantissa.split(".")[1])
    return float(mantissa) * scale, 0.5 * 10.0 ** -digits * scale


def main() -> int:
    tex = (BASE / "thesis_assets/latex_tables/tab_part_b_confirmation.tex").read_text("utf-8")
    lines = [x for x in tex.splitlines() if re.match(r"(Adam|Sun), \d", x)]
    rows = []
    for name in FILES:
        with open(BASE / f"prior_advantages/part_b_conf/{name}.csv", encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    bad = int(len(lines) != 10 or len(rows) != 10)
    for line, r in zip(lines, rows):
        c = [x.strip() for x in line.rstrip("\\ ").split("&")]
        values = [float(x) for x in re.findall(r"\d+\.\d+", c[3])]
        wanted = [float(r[x]) for x in ("effect", "ci_lo", "ci_hi")]
        p, tol = parse_p(c[5])
        checks = {
            "solver": c[0].startswith("Sun" if r["family"] == "F-B2" else "Adam"),
            "steps": re.findall(r"\d+", c[0]) == [r["k_a"], r["k_b"]],
            "arms": [a.replace("\\_", "_") for a in re.findall(r"texttt\{([^}]*)\}", c[1])]
            == [r["a"], r["b"]],
            "stratum": c[2] == STRATA[r["stratum"]],
            "effect": len(values) == 3
            and all(abs(a - b) <= 0.005 + 1e-9 for a, b in zip(values, wanted)),
            "count": c[4] == f"{r['units_a_better']}/{r['n_units']}",
            "p": abs(p - float(r["p_holm"])) <= tol * (1 + 1e-9),
            "verdict": c[6] == VERDICTS[r["verdict"]],
            "bold": ("textbf" in c[3]) == (r["verdict"] != "inconclusive"),
        }
        failed = [k for k, ok in checks.items() if not ok]
        bad += len(failed)
        ci_off_one = wanted[2] < 1 or wanted[1] > 1
        print("ok " if not failed else f"BAD {failed}", " | ".join(c[:3]),
              "| CI excludes 1:", ci_off_one, "|", c[6])
    for family in dict.fromkeys(r["family"] for r in rows):
        g = sorted((r for r in rows if r["family"] == family), key=lambda r: float(r["p_raw"]))
        running = 0.0
        for j, r in enumerate(g):
            running = max(running, min(1.0, (len(g) - j) * float(r["p_raw"])))
            bad += abs(running - float(r["p_holm"])) > 1e-9
        print("Holm recomputed:", family, "m =", len(g))
    print("mismatches:", bad)
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
