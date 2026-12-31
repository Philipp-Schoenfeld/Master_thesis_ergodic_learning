"""CPU tests for the amended E1.7 evaluation (synthetic missions, stored H_ref read-only)."""
from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import sys

import numpy as np
import pytest

_RES = pathlib.Path(__file__).resolve().parents[1]
if str(_RES.parent) not in sys.path:
    sys.path.insert(0, str(_RES.parent))

from research_2026_12 import analyze_e17_amended as am  # noqa: E402
from research_2026_12 import analyze_e1_sensitivities as aes  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402
from research_2026_12 import run_blind_sensitivities as rbs  # noqa: E402

BAD = {('ak', 'stress_far_d0.15_s0'), ('ak', 'stress_far_d0.15_s1'), ('rbf', 'stress_far_d0.15_s0')}


@pytest.fixture(scope='module')
def fmap():
    return rbs.stress_family_map()


def _panel(tmp_path, fmap):
    """Complete 2016-mission panel. dit630@0 is 10 faster everywhere, but 40 slower on the BAD targets."""
    rng = np.random.default_rng(0)
    rows = []
    for k in ('rbf', 'ak'):
        for s in fmap:
            for m in (*rbm.M1C, 'dit630@0', 'old500@0'):
                t = 50.0 if m != 'dit630@0' else (90.0 if (k, s) in BAD else 40.0)
                rows.append(dict(
                    kernel=k, shape=s, seed=0, method=m, rec75=True, time75=20.0, rec90=t < 60, time90=min(t, 60.0),
                    rec95=False, time95=60.0, H_60=0.3 + 0.05 * rng.random() - 0.1 * (m == 'dit630@0'), H_30=0.4,
                    r_dmax=0.95, n_rounds=13, final_cum_dist=61.0, n_obs=780, admin_censored=False, wall_s=1.0))
    href_dir, run = tmp_path / 'href', tmp_path / 'run'
    (run / 'analysis').mkdir(parents=True)
    href_dir.mkdir()
    href = {k: {s: dict(H0=0.9, H_ref=0.4, spacing_used=0.025, H_spread={'0.05': 0.4, '0.025': 0.1 if (k, s) in BAD else 0.01},
                        accept_spread=(k, s) not in BAD, accept_below_prior=True) for s in fmap} for k in ('rbf', 'ak')}
    hp = href_dir / 'h_ref.json'
    hp.write_text(json.dumps(href), encoding='utf-8')
    sha = {s: '0' for s in fmap}
    (href_dir / 'manifest.json').write_text(json.dumps(dict(identity=dict(config=dict(
        shape_set='stress', lengthscale=0.08, truth_sha256=sha)))), encoding='utf-8')
    (run / 'manifest.json').write_text(json.dumps(dict(fingerprint='f', identity=dict(config=dict(
        shape_set='stress', truth_sha256=sha, belief=dict(lengthscale=0.08, gp_noise=0.05))))), encoding='utf-8')
    (run / 'analysis/analysis_config.json').write_text(json.dumps(dict(
        fingerprint='f', ak_rule='causal', step=1, d_max=60.0, lengthscale=0.08, gp_noise=0.05, href=str(hp),
        href_sha=hashlib.sha256(hp.read_bytes()).hexdigest()[:16])), encoding='utf-8')
    aes.write_csv(run / 'analysis/missions.csv', rows)
    return run


def _read(path):
    with path.open(encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def test_end_to_end_leave_out_and_no_rmdt_pvalues(tmp_path, fmap):
    run = _panel(tmp_path, fmap)
    e17, out = tmp_path / 'e17', tmp_path / 'amended'
    aes.analyze_e17(run, e17, n_boot=200)
    before = {p.name: p.read_bytes() for p in e17.iterdir()}
    assert am.main(['--run', str(run), '--e17', str(e17), '--out', str(out), '--n_boot', '200']) == 0
    assert before == {p.name: p.read_bytes() for p in e17.iterdir()}   # registered tables stay untouched

    exc = _read(out / 'e17a_href_exceptions.csv')
    assert {(r['kernel'], r['shape']) for r in exc} == BAD
    assert all(float(r['relative_spread']) == pytest.approx(0.2) for r in exc)   # spacing actually used, not 0.05

    con = _read(out / 'e17a_rmdt90_contrasts.csv')
    assert len(con) == 2 * 26 and not any('p' in c.split('_') or 'holm' in c for c in con[0])
    pick = {(r['subset'], r['kernel']): r for r in con if (r['method_a'], r['method_b']) == ('dit630@0', 'lawn')}
    # Exceptions are removed per kernel: 2 AK and 1 RBF shape.
    assert [int(pick[k]['n_units']) for k in (('all', 'ak'), ('without_exceptions', 'ak'),
                                             ('without_exceptions', 'rbf'))] == [126, 124, 125]
    assert int(pick['without_exceptions', 'ak']['min_units_per_family']) == 16
    # All: far family mean is (16 * -10 + 2 * 10) / 18, the other six are -10. Unrecovered runs count with 60.
    assert float(pick['all', 'ak']['mean_fam_diff']) == pytest.approx((6 * -10 + (16 * -10 + 2 * 10) / 18) / 7)
    assert float(pick['without_exceptions', 'ak']['mean_fam_diff']) == pytest.approx(-10)

    lev = {(r['subset'], r['kernel'], r['method']): r for r in _read(out / 'e17a_rmdt90_levels.csv')}
    assert float(lev['all', 'ak', 'dit630@0']['p_rec90']) == pytest.approx(124 / 126)
    assert float(lev['without_exceptions', 'ak', 'dit630@0']['p_rec90']) == 1.0

    h60 = _read(out / 'e17a_h60_primary.csv')
    reg = [r for r in _read(e17 / 'e17_contrasts.csv') if r['metric'] == 'H_60']
    assert [{c: r[c] for c in reg[0]} for r in h60] == reg   # all 126 shapes, original Holm families
    assert {int(r['n_units']) for r in h60} == {126}
    assert all(float(r['wilcoxon_p_round12_holm']) == pytest.approx(float(r['wilcoxon_p_holm'])) for r in h60)


def test_mismatched_registered_table_is_refused(tmp_path, fmap):
    run = _panel(tmp_path, fmap)
    e17 = tmp_path / 'e17'
    aes.analyze_e17(run, e17, n_boot=50)
    rows = _read(e17 / 'e17_contrasts.csv')
    args = ['--run', str(run), '--e17', str(e17), '--out', str(tmp_path / 'o'), '--n_boot', '50']
    next(r for r in rows if r['metric'] == 'H_60')['median_diff'] = '0.5'
    aes.write_csv(e17 / 'e17_contrasts.csv', rows)
    with pytest.raises(ValueError, match='does not match the missions'):
        am.main(args)
    aes.write_csv(e17 / 'e17_contrasts.csv', [r for r in rows if r['metric'] != 'H_60'])
    with pytest.raises(ValueError, match='exactly the registered contrasts'):
        am.main(args)
    assert not (tmp_path / 'o').exists()


def test_stored_stress_reference_matches_the_amendment(fmap):
    path = am.RUNS / 'e1_0_href_stress/h_ref.json'
    if not path.is_file():
        pytest.skip('stress reference is not available')
    exc = am.spread_exceptions(json.loads(path.read_bytes()), fmap)
    count = lambda k, f=None: sum(e['kernel'] == k and f in (None, e['family']) for e in exc)
    assert (len(exc), count('ak'), count('rbf')) == (41, 32, 9)
    assert len({e['shape'] for e in exc}) == 33
    assert (count('ak', 'far'), count('rbf', 'far'), count('ak', 'rings')) == (12, 5, 9)
    assert all(e['relative_spread'] >= 0.10 for e in exc)
    worst = max(exc, key=lambda e: e['relative_spread'])
    assert (worst['kernel'], worst['shape'], round(worst['relative_spread'], 2)) == ('ak', 'stress_far_d0.3_s1', 0.22)


def test_h60_primary_nan_and_round12_tie_semantics(tmp_path, fmap):
    """Incomplete H(60) keeps finite-pair raw round12 p while forcing Holm=1; 1e-15 noise rounds to tie."""
    run = _panel(tmp_path, fmap)
    rows = _read(run / 'analysis/missions.csv')
    # 1) Inject one NaN H_60 on ak old500@0 (simulating administrative censoring before D = 60).
    for r in rows:
        if r['kernel'] == 'ak' and r['method'] == 'old500@0' and r['shape'] == 'stress_far_d0.15_s0':
            r['H_60'] = ''
            r['admin_censored'] = 'True'
            break
    # 2) Make rbf old500+A25 equal to rbf lin+A100 up to +1e-15 floating-point noise on all 126 shapes.
    lin_h60 = {r['shape']: float(r['H_60']) for r in rows if r['kernel'] == 'rbf' and r['method'] == 'lin+A100'}
    for r in rows:
        if r['kernel'] == 'rbf' and r['method'] == 'old500+A25':
            r['H_60'] = repr(lin_h60[r['shape']] + 1e-15)
    aes.write_csv(run / 'analysis/missions.csv', rows)

    e17, out = tmp_path / 'e17', tmp_path / 'amended'
    aes.analyze_e17(run, e17, n_boot=50)
    assert am.main(['--run', str(run), '--e17', str(e17), '--out', str(out), '--n_boot', '50']) == 0
    h60 = {(r['family_group'], r['kernel'], r['method_a'], r['method_b']): r
           for r in _read(out / 'e17a_h60_primary.csv')}

    # NaN case: raw p matches wilcoxon_p (< 1), Holm-adjusted p is forced conservatively to 1.0.
    nan_row = h60['F1_raw_ood', 'ak', 'old500@0', 'old500+A25']
    assert int(nan_row['n_dropped_nan']) == 1 and int(nan_row['n_units']) == 125
    assert float(nan_row['wilcoxon_p_round12']) == pytest.approx(float(nan_row['wilcoxon_p']))
    assert float(nan_row['wilcoxon_p_round12_holm']) == 1.0
    assert float(nan_row['wilcoxon_p_holm']) == 1.0

    # Floating-noise tie case: unrounded wilcoxon_p is tiny (< 1e-10), rounded p becomes 1.0.
    tie_row = h60['F1_ood', 'rbf', 'old500+A25', 'lin+A100']
    assert float(tie_row['wilcoxon_p']) < 1e-10
    assert float(tie_row['wilcoxon_p_round12']) == 1.0
    assert float(tie_row['wilcoxon_p_round12_holm']) == 1.0

    meta = json.loads((out / 'e17a_meta.json').read_bytes())
    assert meta['n_unique_exception_shapes'] == 2
    assert meta['registered_gate_passed'] is True

