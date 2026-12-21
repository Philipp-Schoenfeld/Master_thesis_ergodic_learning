"""Review helper (#56): print the F2d primary and secondary contrasts from conf_confirm.json."""
import json
import sys

j = json.load(open(sys.argv[1]))
for fam in ("primary", "secondary"):
    print(f"== {fam}")
    for r in j[fam]:
        print(f"{r['solver']:5s} {r['endpoint']:18s} risk {100*r['risk_base']:5.1f}/{100*r['risk_net']:5.1f} "
              f"res {r['rescue']} reg {r['regression']} bf {r['both_fail']} bp {r['both_pass']} "
              f"est {100*r['estimate']:+.1f} [{100*r['lo']:+.1f}, {100*r['hi']:+.1f}] "
              f"p {r.get('p')} holm {r.get('holm', '-')} miss {r['missing']}")
