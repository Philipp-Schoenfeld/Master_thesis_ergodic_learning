"""CPU unit tests and tiny smokes for E1.7 (stress OOD) and S1-S8 RQ1 sensitivity extensions."""
from __future__ import annotations

import csv
import json
import pathlib
import sys

import numpy as np
import pytest

_HERE = pathlib.Path(__file__).resolve().parent
_RES = _HERE.parent
if str(_RES.parent) not in sys.path:
    sys.path.insert(0, str(_RES.parent))

from research_2026_12 import analyze_e1_sensitivities as aes  # noqa: E402
from research_2026_12 import rng_streams  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402
from research_2026_12 import run_blind_sensitivities as rbs  # noqa: E402


@pytest.mark.parametrize("group,count", [("S1", 1200), ("S2", 600), ("S3", 900), ("S4", 750),
                                         ("S6", 1200), ("S7", 1200), ("S8", 900), ("E17", 2016)])
def test_full_grid_and_symmetric_losses(group, count):
    shapes = range(126 if group == "E17" else 25)
    rows = [dict(kernel=k, method=m, shape=s, seed=i) for s in shapes
            for m in (*rbm.M1C, "dit630@0", "old500@0") if m not in aes.INVARIANT_ARMS.get(group, ())
            for k in (("rbf",) if group == "S2" else ("rbf", "ak"))
            for i in range(1 if group == "E17" else 3)]
    assert len(rows) == count
    aes._check_grid(rows, group, shapes)
    for bad in (rows[1:], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError, match="panel"):
            aes._check_grid(bad, group, shapes)


def test_sensitivity_rejects_an_extra_factor():
    base = dict(seg_budget=5, nominal_rounds=12, max_rounds=20, planner=dict(n_init=16))
    shorter = dict(base, seg_budget=3, nominal_rounds=20, max_rounds=34)
    aes._check_factor(base, shorter, 'S1')
    with pytest.raises(ValueError, match='protocol change'):
        aes._check_factor(base, dict(shorter, max_rounds=20), 'S1')
    with pytest.raises(ValueError, match='protocol change'):
        aes._check_factor(base, dict(shorter, planner=dict(n_init=4)), 'S1')


def test_stress_shapes_and_family_map():
    shapes = rbs.load_stress_shapes(None, 96)
    fmap = rbs.stress_family_map()
    assert len(shapes) == 126
    assert len(fmap) == 126
    counts = {}
    for name, grid in shapes:
        assert grid.shape == (96, 96)
        assert grid.dtype == np.float32
        assert np.isclose(float(grid.max()), 1.0, atol=1e-6)
        assert float(grid.min()) >= 0.0
        fam = fmap[name]
        counts[fam] = counts.get(fam, 0) + 1
    assert set(counts) == set(aes.STRESS_FAMILIES)
    assert all(v == 18 for v in counts.values())

    sub = rbs.load_stress_shapes([shapes[0][0], shapes[-1][0]], 64)
    assert [n for n, _ in sub] == [shapes[0][0], shapes[-1][0]]
    assert sub[0][1].shape == (64, 64)


def test_s2_lengthscale_live_and_replay_consistency(tmp_path):
    """Verify --lengthscale actually changes the live RBF GP and matches analyze_e1 replay."""
    # AK must be rejected when lengthscale != 0.08
    with pytest.raises(ValueError, match='only affects RBF'):
        rbs.main(['missions', '--exp_id', 'bad_ak', '--out_root', str(tmp_path),
                  '--lengthscale', '0.04', '--kernels', 'ak', '--shapes', 'A',
                  '--methods', 'lawn', '--seeds', '0', '--dry_run'])

    mus = {}
    for tag, ls in (('ls004', '0.04'), ('ls016', '0.16')):
        # H_ref survey with matching lengthscale
        rc_h = rbs.main(['href', '--exp_id', f'href_{tag}', '--out_root', str(tmp_path),
                         '--lengthscale', ls, '--kernels', 'rbf', '--shapes', 'A',
                         '--seeds', '0', '--spacings', '0.05', '--device', 'cpu'])
        assert rc_h == 0
        h_man = json.loads((tmp_path / f'href_{tag}' / 'manifest.json').read_text(encoding='utf-8'))
        assert np.isclose(h_man['identity']['config']['lengthscale'], float(ls))

        # Incompatible resume with different lengthscale must raise
        with pytest.raises(Exception):
            rbs.main(['href', '--exp_id', f'href_{tag}', '--out_root', str(tmp_path),
                      '--lengthscale', '0.09', '--kernels', 'rbf', '--shapes', 'A',
                      '--seeds', '0', '--spacings', '0.05', '--device', 'cpu', '--resume'])

        # Mission run with matching lengthscale
        rc_m = rbs.main(['missions', '--exp_id', f'run_{tag}', '--out_root', str(tmp_path),
                         '--lengthscale', ls, '--kernels', 'rbf', '--shapes', 'A',
                         '--methods', 'lawn', '--seeds', '0', '--max_rounds', '2',
                         '--d_max', '10.0', '--device', 'cpu'])
        assert rc_m == 0
        man = json.loads((tmp_path / f'run_{tag}' / 'manifest.json').read_text(encoding='utf-8'))
        assert np.isclose(man['identity']['config']['belief']['lengthscale'], float(ls))

        npz_p = tmp_path / f'run_{tag}' / 'missions' / 'rbf' / 'A' / 's0__lawn.npz'
        with np.load(npz_p) as z:
            rec = {k: z[k] for k in z.files}
        mus[tag] = rec['mu'][-1].copy()

        # Round-end replay with the manifest lengthscale must match the live stored mu exactly
        cum_end = float(rec['cum_dist'][-1])
        mu_rep, _ = rbm.replay_belief(rec, cum_end, 'rbf', 0.05, float(ls), device='cpu')
        max_diff = float(np.max(np.abs(mu_rep - rec['mu'][-1])))
        assert max_diff < 1e-6, f'replay mismatch for ls={ls}: {max_diff}'

        # analyze subcommand runs cleanly and reads the manifest lengthscale
        rc_a = rbs.main(['analyze', '--run', str(tmp_path / f'run_{tag}'),
                         '--href', str(tmp_path / f'href_{tag}'),
                         '--out_root', str(tmp_path), '--kernels', 'rbf', '--threads', '1'])
        assert rc_a == 0
        acfg = json.loads((tmp_path / f'run_{tag}' / 'analysis' / 'analysis_config.json').read_text(encoding='utf-8'))
        assert np.isclose(acfg['lengthscale'], float(ls))

    # Different live lengthscales must produce clearly different posterior means
    assert float(np.max(np.abs(mus['ls004'] - mus['ls016']))) > 0.05
    # And different H_ref values
    h04 = json.loads((tmp_path / 'href_ls004' / 'h_ref.json').read_text(encoding='utf-8'))['rbf']['A']['H_ref']
    h16 = json.loads((tmp_path / 'href_ls016' / 'h_ref.json').read_text(encoding='utf-8'))['rbf']['A']['H_ref']
    assert abs(h04 - h16) > 1e-3


def test_s6_truth_conditioned_start_pairing_and_fingerprint(tmp_path):
    """S6 samples inside high-density support, pairs identically across methods, and fingerprints."""
    # Construct a concentrated peak around (0.8, 0.2)
    yy, xx = np.mgrid[0:64, 0:64]
    x = (xx + 0.5) / 64.0
    y = (yy + 0.5) / 64.0
    peak = np.exp(-((x - 0.8) ** 2 + (y - 0.2) ** 2) / (2 * 0.03 ** 2)).astype(np.float32)
    rs1 = rng_streams.RngStreams('E1', 'peak_test', 0)
    rs2 = rng_streams.RngStreams('E1', 'peak_test', 0)
    s1 = rbs.truth_conditioned_start(rs1, peak)
    s2 = rbs.truth_conditioned_start(rs2, peak)
    assert np.allclose(s1, s2)
    assert np.linalg.norm(s1 - np.array([0.8, 0.2])) < 0.15

    # Run two methods under S6: must share identical start AND manifest start_mode == 'truth'
    rc = rbs.main(['missions', '--exp_id', 's6_smoke', '--out_root', str(tmp_path),
                   '--start_mode', 'truth', '--kernels', 'rbf', '--shapes', 'A',
                   '--methods', 'lawn,igreedy', '--seeds', '0', '--max_rounds', '2',
                   '--d_max', '10.0', '--device', 'cpu'])
    assert rc == 0
    man = json.loads((tmp_path / 's6_smoke' / 'manifest.json').read_text(encoding='utf-8'))
    assert man['identity']['config']['sensitivity_extension']['start_mode'] == 'truth'

    j_lawn = json.loads((tmp_path / 's6_smoke' / 'missions' / 'rbf' / 'A' / 's0__lawn.json').read_text(encoding='utf-8'))
    j_ig = json.loads((tmp_path / 's6_smoke' / 'missions' / 'rbf' / 'A' / 's0__igreedy.json').read_text(encoding='utf-8'))
    assert np.allclose(j_lawn['start'], j_ig['start'])

    # Resume with uniform start_mode must be refused
    with pytest.raises(Exception):
        rbs.main(['missions', '--exp_id', 's6_smoke', '--out_root', str(tmp_path),
                  '--start_mode', 'uniform', '--kernels', 'rbf', '--shapes', 'A',
                  '--methods', 'lawn', '--seeds', '0', '--max_rounds', '2',
                  '--d_max', '10.0', '--device', 'cpu', '--resume'])


def test_s6_identical_layout_gives_identical_noise():
    """Under S6 truth-conditioned starts, two planners driving the exact same path get identical noise."""
    import torch

    yy, xx = np.mgrid[0:64, 0:64]
    truth = np.exp(-(((xx + 0.5) / 64.0 - 0.3) ** 2 + ((yy + 0.5) / 64.0 - 0.7) ** 2) / (2 * 0.08 ** 2)).astype(np.float32)
    truth /= truth.max()

    def run_fixed_path(planner_tag: str):
        rs = rng_streams.RngStreams('E1', 'synth_s6', 0)
        start = rbs.truth_conditioned_start(rs, truth)
        # Touch the planner stream differently between the two planners
        _ = rs.numpy('planner').normal(size=(10 if planner_tag == 'a' else 97,))
        sensor = rbm.SpacedSensor(torch.as_tensor(truth), 5.0 / 64.0, rs.noise(0.05))
        seg = torch.tensor([start, [0.5, 0.5], [0.8, 0.8]], dtype=torch.float32)
        _, vals = sensor(0, seg)
        return start, vals.numpy()

    s_a, v_a = run_fixed_path('a')
    s_b, v_b = run_fixed_path('b')
    assert np.allclose(s_a, s_b)
    assert v_a.size > 0
    assert np.array_equal(v_a, v_b)


def test_s1_kappa_schedule_scales_with_nominal_rounds():
    """S1 scaling (--nominal_rounds 20 --max_rounds 34 for L=3.0) anneals kappa over D=0..60."""
    from types import SimpleNamespace
    a = SimpleNamespace(nominal_rounds=20, max_rounds=34, kappa0=3.0, kappa1=0.3)
    ks = rbm.kappas_for(a)
    assert len(ks) == 34
    assert np.isclose(ks[0], 3.0)
    assert np.isclose(ks[19], 0.3)
    assert all(np.isclose(k, 0.3) for k in ks[19:])
    assert all(ks[i] > ks[i + 1] for i in range(19))


def test_e17_stress_smoke_end_to_end(tmp_path):
    """End-to-end CPU smoke: stress H_ref -> stress missions -> analyze_e1 -> analyze_e1_sensitivities e17."""
    shapes = rbs.load_stress_shapes(None, 96)
    fmap = rbs.stress_family_map()
    # Pick 2 shapes from 2 different stress families
    s_isl = next(n for n, _ in shapes if fmap[n] == 'islands')
    s_rng = next(n for n, _ in shapes if fmap[n] == 'rings')
    sh_arg = f'{s_isl},{s_rng}'

    rc_h = rbs.main(['href', '--exp_id', 'href_stress', '--out_root', str(tmp_path),
                     '--shape_set', 'stress', '--shapes', sh_arg, '--kernels', 'rbf',
                     '--seeds', '0', '--spacings', '0.05', '--device', 'cpu'])
    assert rc_h == 0
    assert (tmp_path / 'href_stress' / 'h_ref.json').is_file()

    rc_m = rbs.main(['missions', '--exp_id', 'e17_smoke', '--out_root', str(tmp_path),
                     '--shape_set', 'stress', '--shapes', sh_arg, '--kernels', 'rbf',
                     '--methods', 'lawn,igreedy', '--seeds', '0', '--max_rounds', '2',
                     '--d_max', '10.0', '--device', 'cpu'])
    assert rc_m == 0
    man = json.loads((tmp_path / 'e17_smoke' / 'manifest.json').read_text(encoding='utf-8'))
    assert man['identity']['config']['shape_set'] == 'stress'
    assert 'truth_sha256' in man['identity']['config']

    rc_a = rbs.main(['analyze', '--run', str(tmp_path / 'e17_smoke'),
                     '--href', str(tmp_path / 'href_stress'),
                     '--out_root', str(tmp_path), '--kernels', 'rbf', '--threads', '1'])
    assert rc_a == 0

    out_dir = tmp_path / 'e17_out'
    # Without --allow_partial, 2 shapes (< 126) must raise
    with pytest.raises(ValueError, match='126 stress shapes'):
        aes.analyze_e17(tmp_path / 'e17_smoke', out_dir, d_max=10.0, n_boot=200, allow_partial=False)

    meta = aes.analyze_e17(tmp_path / 'e17_smoke', out_dir, d_max=10.0, n_boot=200, allow_partial=True)
    assert meta['n_shapes'] == 2
    assert meta['n_families'] == 2
    for fname in ('e17_summary.csv', 'e17_by_family.csv', 'e17_contrasts.csv', 'e17_failures.csv',
                  'fig_e17_stress_ood.png', 'e17_meta.json'):
        assert (out_dir / fname).is_file()


def _write_fake_missions(run_dir: pathlib.Path, rows: list[dict], cfg: dict):
    (run_dir / 'analysis').mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(json.dumps(dict(identity=dict(config=cfg))), encoding='utf-8')
    with (run_dir / 'analysis' / 'missions.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def test_sens_analysis_duplicate_merge_pairing_and_holm(tmp_path):
    """Verify A/greek_upper_0 duplicate merging, within-method deltas, invariant pairing, and Holm."""
    shapes = ['A', 'greek_upper_0', 'B', 'C', 'D', 'E']
    base_rows, s3_rows = [], []
    for sh_idx, sh in enumerate(shapes):
        for seed in (0, 1):
            for method, base_t in (('dit630@0', 30.0), ('dit630+A25', 40.0), ('igreedy', 25.0), ('lawn', 48.0)):
                t0 = base_t + sh_idx * 0.5 + seed * 0.2
                base_rows.append(dict(
                    kernel='ak', shape=sh, seed=seed, method=method,
                    rec75=True, time75=t0 - 5.0, rec90=True, time90=t0,
                    rec95=False, time95=60.0, H_60=0.10 + 0.002 * sh_idx, H_30=0.20,
                    r_dmax=0.95, n_rounds=12, final_cum_dist=60.0, n_obs=768,
                    admin_censored=False, wall_s=40.0,
                ))
                if method in ('dit630@0', 'dit630+A25'):
                    # Shift dit630@0 by -2.0 and dit630+A25 by +3.0 under S3
                    shift = -2.0 if method == 'dit630@0' else 3.0
                    s3_rows.append(dict(
                        kernel='ak', shape=sh, seed=seed, method=method,
                        rec75=True, time75=t0 + shift - 5.0, rec90=True, time90=t0 + shift,
                        rec95=False, time95=60.0, H_60=0.10 + 0.002 * sh_idx + 0.01 * shift, H_30=0.20,
                        r_dmax=0.95, n_rounds=12, final_cum_dist=60.0, n_obs=768,
                        admin_censored=False, wall_s=42.0,
                    ))

    cfg = dict(family='E1', shape_set='VAL', d_max=60.0)
    _write_fake_missions(tmp_path / 'base', base_rows, cfg)
    _write_fake_missions(tmp_path / 's3_n64', s3_rows, cfg)

    out_dir = tmp_path / 'sens_out'
    meta = aes.analyze_sensitivities(
        tmp_path / 'base',
        [('S3', 'N=64', tmp_path / 's3_n64')],
        out_dir,
        duplicates='A=greek_upper_0',
        d_max=60.0,
        n_boot=200,
        allow_partial=True,
        pair_invariant_from_base=True,
    )
    assert meta['pair_invariant_from_base'] is True
    with (out_dir / 'sens_within_method.csv').open(encoding='utf-8') as fh:
        wrows = list(csv.DictReader(fh))
    # 6 shapes with A=greek_upper_0 merged -> 5 independent density units
    rmdt_dit0 = next(r for r in wrows if r['metric'] == 'rmdt90' and r['method'] == 'dit630@0')
    assert int(rmdt_dit0['n_units']) == 5
    assert np.isclose(float(rmdt_dit0['median_delta']), -2.0, atol=1e-9)
    rmdt_dita = next(r for r in wrows if r['metric'] == 'rmdt90' and r['method'] == 'dit630+A25')
    assert np.isclose(float(rmdt_dita['median_delta']), 3.0, atol=1e-9)

    with (out_dir / 'sens_contrast_stability.csv').open(encoding='utf-8') as fh:
        srows = list(csv.DictReader(fh))
    # dit630@0 vs dit630+A25 is same_run (-10 - 5 = -15); dit630+A25 vs igreedy uses base_invariant
    c_raw = next(r for r in srows if r['metric'] == 'rmdt90' and r['method_a'] == 'dit630@0' and r['method_b'] == 'dit630+A25')
    assert c_raw['b_source'] == 'same_run'
    assert np.isclose(float(c_raw['median_diff']), -15.0, atol=1e-9)
    assert c_raw['same_sign_as_base'] == 'True'
    c_ig = next(r for r in srows if r['metric'] == 'rmdt90' and r['method_a'] == 'dit630+A25' and r['method_b'] == 'igreedy')
    assert c_ig['b_source'] == 'base_invariant'
    assert np.isclose(float(c_ig['median_diff']), 18.0, atol=1e-9)
    assert (out_dir / 'fig_e1_sensitivities.png').is_file()
