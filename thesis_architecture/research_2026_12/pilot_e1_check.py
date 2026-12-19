"""E1 pilot calibration check (plan section 6, rules 1 and 2).

Approximation for the go/no-go decision only: recovery is evaluated on round-end
beliefs (rounds.csv) with linear interpolation of H to D_max, not on the full
horizon replay of analyze_e1.py. Pilot data never enters the main analysis.

Usage:
    python pilot_e1_check.py --run e1_pilot --href e1_0_href_val
"""
import argparse
import csv
import json
import pathlib
import statistics as st
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2] / "Kontext/2026-12-19_autonome_forschung/runs"


def truncate(D, H, d_max):
    """Round-end points up to d_max, with H linearly interpolated at d_max."""
    pts = []
    for i, (d, h) in enumerate(zip(D, H)):
        if d <= d_max:
            pts.append((d, h))
        else:
            t = (d_max - D[i-1]) / (d - D[i-1])
            pts.append((d_max, H[i-1] + t * (h - H[i-1])))
            break
    return pts


def sustained(points, thr):
    """First distance from which r stays >= thr up to the last point (None if never)."""
    for i, (d, _) in enumerate(points):
        if all(v >= thr for _, v in points[i:]):
            return d
    return None


def summarize(rounds, href, d_max=60.0, thr=0.9):
    missions = defaultdict(list)
    for x in rounds:
        missions[(x["kernel"], x["shape"], x["method"])].append(x)
    out = []
    for (k, s, meth), rows in sorted(missions.items()):
        rows.sort(key=lambda x: int(x["round"]))
        h0, hr = href[k][s]["H0"], href[k][s]["H_ref"]
        D = [0.0] + [float(x["cum_dist"]) for x in rows]
        H = [h0] + [float(x["hellinger"]) for x in rows]
        pts = truncate(D, H, d_max)
        rr = [(d, (h0 - h) / (h0 - hr)) for d, h in pts]
        out.append(dict(kernel=k, shape=s, method=meth, rounds=len(rows), D_end=D[-1],
                        reached_dmax=D[-1] >= d_max, r_dmax=rr[-1][1],
                        D_star_sustained=sustained(rr, thr),
                        D_first=next((d for d, v in rr if v >= thr), None),
                        wall_s=sum(float(x["t_round"]) for x in rows),
                        H_end=H[-1], H_ref=hr, H0=h0))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="e1_pilot")
    p.add_argument("--href", default="e1_0_href_val")
    p.add_argument("--d_max", type=float, default=60.0)
    p.add_argument("--threshold", type=float, default=0.9)
    a = p.parse_args()
    href = json.loads((ROOT / a.href / "h_ref.json").read_text(encoding="utf-8"))
    with (ROOT / a.run / "rounds.csv").open(encoding="utf-8") as f:
        rounds = list(csv.DictReader(f))
    out = summarize(rounds, href, a.d_max, a.threshold)
    n, nrec = len(out), sum(o["D_star_sustained"] is not None for o in out)
    print(f"missions {n}; sustained recovery by D={a.d_max:g}: {nrec} ({100*nrec/n:.0f} %); "
          f"first hit: {sum(o['D_first'] is not None for o in out)}; "
          f"all reached D_max: {all(o['reached_dmax'] for o in out)}")
    for k in ("rbf", "ak"):
        sub = [o for o in out if o["kernel"] == k]
        print(f"  {k}: recovered {sum(o['D_star_sustained'] is not None for o in sub)}/{len(sub)}, "
              f"median r(D_max) {st.median(o['r_dmax'] for o in sub):.2f}, "
              f"wall mean {st.mean(o['wall_s'] for o in sub):.1f} s, max {max(o['wall_s'] for o in sub):.1f} s")
    print(f"{'method':14s} rec  r_med  r_min  wall_rbf wall_ak rounds  D_end")
    for meth in sorted({o["method"] for o in out}, key=lambda m: [o["method"] for o in out].index(m)):
        sub = [o for o in out if o["method"] == meth]
        w = {k: st.mean(o["wall_s"] for o in sub if o["kernel"] == k) for k in ("rbf", "ak")}
        print(f"{meth:14s} {sum(o['D_star_sustained'] is not None for o in sub)}/{len(sub)}  "
              f"{st.median(o['r_dmax'] for o in sub):.2f}   {min(o['r_dmax'] for o in sub):.2f}   "
              f"{w['rbf']:6.1f}  {w['ak']:6.1f}  {sorted({o['rounds'] for o in sub})}  "
              f"{min(o['D_end'] for o in sub):.1f}-{max(o['D_end'] for o in sub):.1f}")
    target = ROOT / a.run / "pilot_summary.csv"
    with target.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("wrote", target)


if __name__ == "__main__":
    main()
