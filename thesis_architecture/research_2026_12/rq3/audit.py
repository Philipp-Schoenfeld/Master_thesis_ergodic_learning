"""Read-only paired audit of historical claims. Run as a module from repository root."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .. import stats
from ..ro_db import ro_connect
from ...exploration.common.metrics import path_length, trim_to_length

E = Path("thesis_architecture/evaluation_full_matrix")
P = E / "phase01_multisolver/results"
D = Path("Kontext/2026-12-19_autonome_forschung")
NETS = ("unet630", "dit630")
PRIMARY = {"showcase:unet630:prefix", "s7:unet630:tsp_fill", "s14:unet630:lintsvec:D20",
           "pilot:p1_e_arc_it200", "screen_s7_gt_bud_it0:rbf", "steps:dit630:16",
           "local_gpu_arclen:rho:dit630"}
summary, units = [], []


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with open(path, "x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(label, a, b, family="", merge=True, infer=True):
    # Match the entire key before averaging replicates within each name.
    keys = sorted(a.keys() & b.keys())
    if not keys:
        raise ValueError(label)
    by_name = defaultdict(list)
    for k in keys:
        by_name[k[0]].append((float(a[k]), float(b[k])))
    groups = defaultdict(list)
    for name, pairs in by_name.items():
        base = "A" if merge and name == "greek_upper_0" else name
        x, y = np.mean(pairs, axis=0)
        groups[base].append((x, y))
        units.append(dict(test=label, name=name, base=base, n=len(pairs), a=x, b=y, delta=x-y))
    x, y = np.array([np.mean(v, axis=0) for v in groups.values()]).T
    diff = x-y
    assert np.isfinite(diff).all()
    cluster = [s.split("_")[1] if s.startswith("stress_") else s for s in groups]
    ci = stats.cluster_bootstrap_ci(diff, cluster) if infer else {}
    summary.append(dict(test=label, family=family, pairs=len(keys), bases=len(diff),
                        clusters=len(set(cluster)), mean_a=np.mean([a[k] for k in keys]),
                        mean_b=np.mean([b[k] for k in keys]), median_a=np.median(x),
                        median_b=np.median(y), delta=np.median(diff), lo=ci.get("lo", ""),
                        hi=ci.get("hi", ""), p=stats.wilcoxon_units(diff)["p"] if infer and len(diff)>10 else "",
                        holm="", f3=""))


def prefix(c, data):
    sys.path.insert(0, str(E.parent.resolve()))
    from ...evaluation_full_matrix.metrics_explore_exploit import ExploreExploitErgodic
    ee = ExploreExploitErgodic(device="cpu")
    targets = {s: ee.target_coeffs(torch.from_numpy(np.frombuffer(t, "f").copy().reshape(n, n)))
               for s, n, t in c.execute("select shape,res,truth from truths")}
    curves = defaultdict(list)
    for s, v, seed, m, blob in c.execute(
            "select shape,variant,seed,method,segment from runs join rounds on id=run_id "
            "where method in ('unet630','dit630','lintsvec_full') order by round"):
        curves[m, (s,v,seed)].append(torch.from_numpy(np.frombuffer(blob, "f").copy().reshape(-1,2)))
    for net in NETS:
        left, right = {}, {}
        for k in data[net]:
            paths = [torch.cat(curves[m,k]) for m in (net, "lintsvec_full")]
            length = min(float(path_length(t)) for t in paths)
            for m, t, out in zip((net, "lintsvec_full"), paths, (left,right)):
                def score(z):
                    return ee.score(z, targets[k[0]])["E_ergodic_total"]
                np.testing.assert_allclose(score(t), data[m][k], atol=2e-4, rtol=2e-4)
                cut = trim_to_length(t, length)
                assert abs(float(path_length(cut))-length)<1e-4
                out[k] = score(cut)
        compare("showcase:"+net+":prefix", left, right)


def archives():
    screens = {}
    for row in read(D/"data/db_inventory.csv"):
        if "rounds.E_truth " not in row["all_cols"] or "runs.variant " not in row["all_cols"]:
            continue
        path = Path(row["db"])
        tag = path.stem.removeprefix("exploration_comparison_")
        if tag == "exploration_comparison":
            tag = path.as_posix()
        short = tag.split("_")[1] if tag.startswith("screen_") else tag
        with ro_connect(path) as c:
            methods = {r[0] for r in c.execute("select distinct method from runs")}
            special = short in {"s0","s1","s5","s7","s13","s14","s15","budget5","showcase25_L40_with_isvgd"}
            if not special and not {"unet630","old500"} <= methods:
                continue
            truth = dict(c.execute("select shape,truth from truths where shape in ('A','greek_upper_0')"))
            merge = len(truth)==2 and truth["A"]==truth["greek_upper_0"]
            tables = defaultdict(lambda: defaultdict(dict))
            for s,k,m,v,seed,r,n,err,length,rmse,swept in c.execute(
                    "select shape,kernel,method,variant,seed,round,n_rounds,E_truth,path_len,belief_rmse,swept06 "
                    "from runs join rounds on id=run_id order by round"):
                key = (s,v,seed)
                for h in (10,15,20,25):
                    if length <= h:
                        tables[k,"D"+str(h)][m][key] = err
                        tables[k,"L"+str(h)][m][key] = length
                if r == n-1:
                    for metric,value in zip(("final","length","rmse","swept"),(err,length,rmse,swept)):
                        assert key not in tables[k,metric][m]
                        tables[k,metric][m][key] = value
            for (kernel,metric), t in tables.items():
                if metric=="final" and "old500" in t and "unet630" in t:
                    compare(tag+":"+kernel,t["unet630"],t["old500"],"DB",merge)
            if not special:
                continue
            t = tables["rbf","final"]
            screens[short] = t
            if short.startswith("showcase"):
                prefix(c,t)
                for net in NETS:
                    for method in ("lintsvec_full","linadam_full","smc"):
                        compare(f"showcase:{net}:{method}", t[net], t[method])
                    l = tables["rbf","length"]
                    compare(f"showcase:{net}:length",l[net],l["lintsvec_full"],infer=False)
            elif short in {"s0","s1","s13","s14","s15","budget5"}:
                for (_,metric), u in tables.items():
                    for net in NETS:
                        for m in ("lintsvec","linadam","smc","tsp_fill","gpgoal"):
                            if m in u and net in u and (metric in ("final","length","rmse","swept") or m=="lintsvec"):
                                compare(f"{short}:{net}:{m}:{metric}",u[net],u[m],merge=merge,
                                        infer=m=="lintsvec" and metric in ("final","D20"))
    for net in NETS:
        for m in ("lintsvec","tsp_fill","optimized"):
            compare(f"s7:{net}:{m}",screens["s7"][net],
                    screens["s5"]["lintsvec"] if m=="optimized" else screens["s7"][m])

def table(rows, field, **filters):
    result = {}
    for r in rows:
        if all(r[k]==v for k,v in filters.items()):
            key = (r["shape"],)
            assert key not in result
            result[key] = float(r[field])
    return result


def phases():
    pilot = read(Path("../unet2-worktree", E, "stageA_model_probes/results/control_selarc_dev.csv"))
    for field in ("raw_e_arc_sel","p1_e_arc_it20","p1_e_arc_it200"):
        compare("pilot:"+field, *(table(pilot, field, model=m, config="euler16_cfg2__p1__selarc")
                                  for m in ("unet2_s42_u13320","dit630")))
    sweep = read(P/"phase0_fewstep_local_gpu/fewstep_sweep.csv")
    for model in (*NETS,"old500"):
        for n in ("16","25"):
            for field,tag in (("e_arclen_mean","steps"),("wall_ms","time")):
                compare(f"{tag}:{model}:{n}", *(table(sweep,field,model=model,steps=j)
                                                for j in (n,"100")),infer=tag=="steps")
    for run in ("v2","local_gpu_arclen","local_gpu_legacy"):
        root = P/("phase1_init_sensitivity_"+run)
        rho = read(root/"metric_integrity_within_shape.csv")
        for model in ("dit630","old500","selfsup"):
            a = table(rho,"spearman_rho",source="raw:"+model)
            compare(f"{run}:rho:{model}",a,dict.fromkeys(a,0.0))
        if run=="v2":
            continue
        scores = read(root/"static_final.csv")
        for solver in ("adam","tsvec"):
            for model in ("dit630","old500","selfsup"):
                for base in ("random_walk","linear","linear_L35"):
                    compare(f"{run}:{solver}:{model}:{base}", *(table(scores,"e_arclen_mean",
                            solver=solver,method=m) for m in (model,base)),
                            infer=model=="dit630" and base==("random_walk" if solver=="adam" else "linear"))


def rounds(details):
    features = read(E/"results/round_targets/round_target_features.csv")
    groups, prevalence = {}, defaultdict(dict)
    for r in features:
        key = (r["shape"],r["kernel"],int(r["variant"]),int(r["round"]))
        if r["method"]=="lintsvec":
            groups[r["family"],key] = r["group"]
        prevalence[r["family"]][key+(r["method"],)] = int(r["group"]=="G0")
    for name,a in prevalence.items():
        compare(name+":G0",a,dict.fromkeys(a,0))
    for family in prevalence:
        for j in range(5):
            vals = [int(g=="G0") for (f,key),g in groups.items() if f==family and key[-1]==j]
            details.append(dict(metric="G0_fraction",group=family,step=j,n=len(vals),value=np.mean(vals)))
    source = next(Path("transfer/15_12_26").rglob("tasks_val2d__lintsvec.db")).parent
    scores = defaultdict(dict)
    for f in sorted(source.glob("tasks_*lintsvec.db")):
        stem = f.stem[6:]
        family = stem.split("__")[0]
        with ro_connect(f) as c:
            tasks = {i:(s,k,v,r) for i,s,k,v,r in c.execute("select task_id,shape,kernel,variant,round from tasks")}
        for shard in sorted((source/stem).glob("out_*.db")):
            with ro_connect(shard) as c:
                for i,m,ref,n,ck,ep,et in c.execute(
                        "select task_id,init,refiner,n_init,ck,E_plan,E_truth from study "
                        "where init in ('rays','unet630','dit630')"):
                    key = tasks[i]
                    group = groups[family,key]
                    plan, truth = (np.frombuffer(b,"f").reshape(-1,n) for b in (ep,et))
                    for j,k in enumerate(np.frombuffer(ck,"i")):
                        if k in (25,500):
                            dest = scores[ref,m,k,"G0" if group=="G0" else "G1-4"]
                            assert key+(family,) not in dest
                            dest[key+(family,)] = float(truth[j,plan[j].argmin()])
    for (ref,m,k,g),a in scores.items():
        if m!="rays":
            b = scores[ref,"rays",k,g]
            assert a.keys()==b.keys()
            for group in ("G0","G1","G2","G3","G4"):
                ratios = [a[t]/b[t] for t in a if groups[t[-1],t[:-1]]==group]
                if ratios:
                    details.append(dict(metric=f"gain_{ref}_{m}",group=group,step=k,n=len(ratios),
                                        value=1-np.exp(np.mean(np.log(ratios)))))
            compare(f"{ref}:{m}:{k}:{g}",{key:1-a[key]/b[key] for key in a},dict.fromkeys(a,0),
                    infer=k==25)



def original_pilot(out):
    root = Path("../unet2-worktree", E, "stageA_model_probes/results")
    rows = read(root/"e3b_p2_dev.csv")+read(root/"control_selarc_dev.csv")
    start, offset = len(summary), len(units)
    for field in ("raw_e_arc_sel","p1_e_arc_it20","p1_e_arc_it200"):
        compare("original:"+field, *(table(rows, field, model=m, config="euler16_cfg2__p1")
                                     for m in ("unet2_s42_u13320","dit630")))
    write(out/"original.csv", summary[start:])
    write(out/"original_shapes.csv", units[offset:])

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=D/"rq3")
    out = parser.parse_args().out
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    phases()
    details = []
    rounds(details)
    archives()
    assert PRIMARY <= {r["test"] for r in summary}, PRIMARY-{r["test"] for r in summary}
    for field,subset in (("f3",[r for r in summary if r["test"] in PRIMARY]),
                         ("holm",[r for r in summary if r["family"]=="DB" and r["p"]!=""])):
        for row,p in zip(subset,stats.holm([r["p"] for r in subset])["p_adj"]):
            row[field] = p
    out.mkdir()
    write(out/"rounds.csv",details)
    write(out/"contrasts.csv",summary)
    write(out/"shapes.csv",units)
    original_pilot(out)


if __name__=="__main__":
    main()

