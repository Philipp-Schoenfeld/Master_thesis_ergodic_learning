"""Temporary, synthetic confirmation tables only. No GPU or result directory access."""
import json

import pytest

from research_2026_12 import report_e16 as report

base = report.base


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_full_report_and_stale_exports(tmp_path, monkeypatch):
    # The fixture tests CSV joins and validation. Keep the resampling cost small.
    bootstrap = base.stats.cluster_bootstrap_ci

    def quick_bootstrap(*args, **kwargs):
        kwargs["n_boot"] = 20
        return bootstrap(*args, **kwargs)

    monkeypatch.setattr(base.stats, "cluster_bootstrap_ci", quick_bootstrap)
    run, val, ref = (tmp_path / d for d in ("e1_6_conf", "e1_1_main_val", "e1_0_href_conf"))
    hashes = {f"conf_{s}": str(s) for s in range(25)}
    settings = dict(ak_fit_iters=200, gp_noise=.05, lengthscale=.08)
    dump(ref / "status.json", dict(complete=True))
    shared = dict(family="E1", seg_budget=5.0, device_type="cuda")
    ref_config = dict(shape_set="CONF25", truth_sha256=hashes, ds_survey=.04, noise=.05, truth_res=96,
                      **shared, **settings)
    dump(ref / "manifest.json", dict(identity=dict(config=ref_config, code=dict(belief="a", as_reference="r"))))
    h = dict(n_seeds=3, H0=.5, H_ref=.1, saturated=True, accept_spread=True)
    dump(ref / "h_ref.json", {k: dict.fromkeys(hashes, h) for k in base.KERNELS})
    for folder, panel in ((val, "VAL"), (run, "CONF25")):
        cfg = dict(shape_set=panel, ds=.08, belief=settings, sensor=dict(noise_std=.05, truth_res=96), d_max=60, **shared)
        if folder == run:
            cfg["truth_sha256"] = hashes
        dump(folder / "manifest.json", dict(fingerprint=panel, identity=dict(config=cfg, code=dict(belief="a"), checkpoints={})))
        dump(folder / "status.json", dict(complete=True))
        ad = folder / "analysis"
        dump(ad / "analysis_config.json", dict(fingerprint=panel, step=1, d_max=60, ak_rule="causal",
                                               href_sha=base._sha(ref / "h_ref.json")))
        stats = ad / "stats"
        stats.mkdir()
        names = hashes if folder == run else ["A", "greek_upper_0"] + [str(i) for i in range(23)]
        keys = [dict(kernel=k, method=m, shape=s, seed=i) for k in base.KERNELS
                for m in sorted(report.conf.METHODS) for s in names for i in range(3)]
        # All tied for most comparisons. An early stop must count as 60, even with time90=3.
        ms = [dict(key, H0=.5, H_at_0=.5, H_ref=.1, admin_censored=False, n_rounds=12, final_cum_dist=60,
                   r_dmax=.9, r_gt1=False, budget_conforming_frac=1, rec75=True, time75=15,
                   rec90=True, time90=36 if key["method"] == "dit630@0" else 42, rec95=False, time95=60)
              for key in keys]
        ms[0].update(rec90=False, time90=3, admin_censored=True, n_rounds=1, final_cum_dist=5)
        base.write_csv(ad / "missions.csv", ms)
        base.write_csv(ad / "rounds_info.csv", [dict(key, round=j, realized_len=5)
                                                for key, m in zip(keys, ms) for j in range(m["n_rounds"])])
        hz = [dict(key, D=d, hellinger=.2) for key in keys for d in base.BEST_HORIZONS]
        base.write_csv(ad / "horizons.csv", hz)
        inputs = {n: base._sha(ad / f"{n}.csv") for n in ("missions", "rounds_info", "horizons")}
        dump(stats / "stats_config.json", dict(inputs=inputs, d_max=60, n_boot=10_000))
        base.write_csv(stats / "f1_primary_contrasts.csv", base.primary_family(ms, 60, base.DEFAULT_DUPLICATES, 10_000))

    controls = ad / "stats_rounds"
    dump(controls / "stats_rounds_config.json", dict(n_boot=10_000, inputs={f"{k}.csv": v for k, v in inputs.items()}))
    pairs = [dict(kernel=k, net=n, n_pairs=75, n_units=25, p_holm=1) for k in base.KERNELS for n in report.conf.RAW_NETS]
    base.write_csv(controls / "k1_equal_rounds.csv", [dict(p, round=12, median_diff=0, ci_lo=0, ci_hi=0,
                                                         dist_diff_median=0, n_carried=0) for p in pairs])
    base.write_csv(controls / "k2_regression.csv", [dict(p, D=45, a=0, a_lo=0, a_hi=0, frac_dn_zero=1) for p in pairs])
    base.write_csv(stats / "best_per_horizon.csv", base.best_per_horizon(ms, hz, {}, 20))
    base.write_csv(stats / "recovery_by_method.csv", base.recovery_table(ms, 60, {}, 10_000))
    report.conf.main(["--run", str(run), "--val_run", str(val)])
    result = report.build(tmp_path)
    assert len(result.split("\n\n")) == 6 and "dit630@0 | -6.00" in result
    raw = stats / "f1_raw.csv"
    contents = raw.read_text(encoding="utf-8")
    raw.write_text(contents.replace("dit630", "other"), encoding="utf-8")
    with pytest.raises(ValueError, match="Stale"):
        report.build(tmp_path)
    raw.write_text(contents, encoding="utf-8")
    for config, code in ((dict(ref_config, device_type="cpu"), dict(belief="a")), (ref_config, dict(belief="b"))):
        dump(ref / "manifest.json", dict(identity=dict(config=config, code=code)))
        with pytest.raises(ValueError, match="Incompatible CONF25 reference"):
            report.build(tmp_path)
    dump(ref / "manifest.json", dict(identity=dict(config=ref_config, code=dict(belief="a"))))
    stored = report.load(controls / "stats_rounds_config.json")
    dump(controls / "stats_rounds_config.json", dict(stored, n_boot=200))
    with pytest.raises(ValueError, match="bootstrap draws"):
        report.build(tmp_path)
    dump(controls / "stats_rounds_config.json", stored)
    dump(ref / "h_ref.json", {})
    with pytest.raises(ValueError, match="Reference changed"):
        report.build(tmp_path)


def test_distance_guard_checks_each_round():
    key = dict(kernel="ak", method="lawn", shape="conf_0", seed=0)
    h = dict(H0=.6, H_ref=.2, n_seeds=3)
    m = dict(key, **h, H_at_0=.6, n_rounds=2, final_cum_dist=10.4)
    rows = [dict(key, round=0, realized_len=5.4), dict(key, round=1, realized_len=5.)]
    href = {"ak": {"conf_0": h}}
    assert report.check_distances([m], rows, href)["ak", "lawn"] == [5.4, 5.]
    for bad in (rows[:1], rows[:1] * 2, [rows[0], dict(rows[1], realized_len=4.)]):
        with pytest.raises(ValueError, match="round lengths"):
            report.check_distances([m], bad, href)
