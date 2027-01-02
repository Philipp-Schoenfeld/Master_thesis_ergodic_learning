"""Paired strict dominance counts for existing E2.5 runs."""
import csv
import math
from pathlib import Path
from collections import defaultdict

root = Path(__file__).resolve().parent
pairs = defaultdict(dict)
with (root.parent / "runs/e2_5_curves_conf/curves.csv").open() as source:
    for r in csv.DictReader(source):
        if (r["pool"], r["stage"], r["solver"]) != ("1", "S3", "adam") or r["iterations"] not in ("25", "1000"):
            continue
        key = r["shape"], r["seed"]
        group = pairs[r["iterations"], r["method"]]
        assert key not in group and r["feasible"] == "True"
        group[key] = tuple(float(r[k]) for k in ("start_x","start_y","E_arclen","jerk_constant","length"))
        assert all(map(math.isfinite, group[key]))

with (root / "joint.csv").open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["iterations","baseline","network","wins2","losses2","mixed2","wins3","losses3","mixed3"])
    for steps in ("25","1000"):
        for base in ("ray","tsp_fill"):
            for net in ("dit630","unet630","old500","selfsup"):
                a, b = pairs[steps,net], pairs[steps,base]
                assert a.keys() == b.keys() and len(a) == 75
                assert len({k[0] for k in a}) == 25 and all(a[k][:2] == b[k][:2] for k in a)
                counts = []
                for n in (2,3):
                    def wins(x,y):
                        return sum(all(x[k][i] < y[k][i] for i in range(2,2+n)) for k in x)
                    w,l = wins(a,b), wins(b,a)
                    counts.extend([w,l,len(a)-w-l])
                writer.writerow([steps,base,net,*counts])
