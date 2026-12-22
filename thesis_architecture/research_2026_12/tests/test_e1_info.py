"""Tests for analyze_e1_info (recovery in rounds, information measures) on synthetic data."""
import math

import numpy as np
import pytest

from research_2026_12 import analyze_e1_info as ai

K = ai.K_MAX


def _h(r, H0=1.0, Href=0.0):
    """Hellinger values from recovery ratios, prior (r = 0) prepended."""
    return [H0] + [H0 - x * (H0 - Href) for x in r]


def test_sustained_recovery_counts_from_the_last_relapse():
    r = [.2, .95, .5, .6, .92, .95, .95, .95, .95, .95, .95, .95]
    assert ai.round_recovery(_h(r), 1.0, 0.0, .9, K) == (True, 5.0, 2.0)


def test_unrecovered_and_last_round():
    r = [.95] + [.95] * 10 + [.5]
    ev, k, first = ai.round_recovery(_h(r), 1.0, 0.0, .9, K)
    assert (ev, k, first) == (False, 12.0, 1.0)
    ev, k, first = ai.round_recovery(_h([.1] * 12), 1.0, 0.0, .9, K)
    assert (ev, k) == (False, 12.0) and math.isnan(first)
    assert ai.round_recovery(_h([.1] * 11 + [.95]), 1.0, 0.0, .9, K) == (True, 12.0, 12.0)


def test_rounds_after_the_common_horizon_only_matter_for_the_sensitivity():
    H = _h([.1] * 3 + [.95] * 9 + [.95, .2])
    assert ai.round_recovery(H, 1.0, 0.0, .9, K)[:2] == (True, 4.0)
    assert ai.round_recovery(H, 1.0, 0.0, .9, K, all_rounds=True)[:2] == (False, 12.0)
    late = _h([.1] * 12 + [.95, .95])       # recovers only after the common horizon
    ev, k, first = ai.round_recovery(late, 1.0, 0.0, .9, K, all_rounds=True)
    assert (ev, k) == (False, 12.0) and math.isnan(first)


def test_short_mission_is_refused():
    with pytest.raises(ValueError, match='fewer'):
        ai.round_recovery(_h([.95] * 11), 1.0, 0.0, .9, K)


def _mission(kernel, method, shape, seed, k_rec, step=5.0, contended=False, ig=100.0):
    rows = [dict(k=0, hellinger=1.0, kl_truth=2.0, var_rel=1.0, cum_dist=0.0, n_obs=0, t_plan=0.0, t_comp=0.0,
                 realized_len=0.0, **{a: 0.0 for a in ai.AMOUNTS})]
    for k in range(1, K + 1):
        h = .05 if k >= k_rec else .5
        rows.append(dict(k=k, hellinger=h, kl_truth=2 * h, var_rel=1 / (k + 1), cum_dist=k * step, n_obs=64 * k,
                         t_plan=.5 * k, t_belief=.5 * k, t_comp=1.0 * k, realized_len=step, info_gain=float(k),
                         belief_change=1 / k, kl_drop=.1, hellinger_drop=.05, var_drop=.02))
    return dict(kernel=kernel, method=method, shape=shape, seed=seed, contended=contended, rounds=rows,
                rec=ai.recovery_record(rows, 1.0, 0.0), phases=ai.phase_sums(rows), ig_total=ig,
                conforming_kmax=1.0 if method == 'lawn' else .75)


def _panel(k_of):
    return [_mission(kn, m, s, sd, k_of[m], contended=(sd == 1 and m == 'lawn'), ig=200 - 5 * k_of[m])
            for kn in ('rbf', 'ak') for m in k_of for s in ('A', 'greek_upper_0', 'B', 'C', 'D', 'E', 'F', 'G')
            for sd in (0, 1)]


DUP = {'greek_upper_0': 'A'}


@pytest.mark.parametrize("panel", ["VAL", "CONF25"])
def test_fixed_panels_reject_a_missing_arm_or_seed(panel):
    from research_2026_12 import analyze_e1_conf, run_blind_missions as rbm
    methods = rbm.M1 if panel == "VAL" else analyze_e1_conf.METHODS
    shapes = [f"conf_{s}" for s in range(25)]
    ms = [dict(kernel=k, shape=s, seed=i, method=m, rec90=False, contended=False)
          for k in ai.KERNELS for m in methods for s in shapes for i in range(3)]
    ai.check_panel(ms, shapes, panel)
    for bad in ([x for x in ms if x['method'] != 'lawn'], [x for x in ms if x['seed'] != 2],
                ms[:-1] + [ms[0]], ms[:-1] + [dict(ms[-1], contended='False')]):
        with pytest.raises(ValueError):
            ai.check_panel(bad, shapes, panel)
    if panel == "CONF25":
        rows = ai.contrast_rows(_panel({m: 5 for m in methods}), {}, 50)
        assert {(r['family'], r['family_size']) for r in rows} == {('R1', 10), ('R2', 12)}


def test_recovery_table_includes_unrecovered_runs_and_effort():
    ms = _panel({'igreedy': 4, 'lawn': 99})
    for m in ms:                                    # half of the igreedy runs on B never recover
        if (m['method'], m['shape'], m['seed']) == ('igreedy', 'B', 1):
            m.update(_mission(m['kernel'], 'igreedy', 'B', 1, 99))
    rows = {(r['kernel'], r['method'], r['threshold']): r for r in ai.recovery_rows(ms, DUP, 200)}
    r = rows['rbf', 'igreedy', .9]
    assert r['n_units'] == 7 and r['n_missions'] == 16 and r['missions_recovered'] == 15
    assert r['p_recovered'] == pytest.approx(1 - .5 / 7)
    assert r['rmrt'] == pytest.approx((6 * 4 + 8) / 7)          # B: mean(4, 12) = 8
    assert r['dist_until'] == pytest.approx(5 * r['rmrt'])
    lawn = rows['ak', 'lawn', .9]
    assert lawn['p_recovered'] == 0 and lawn['rmrt'] == 12 and lawn['rm_first_hit'] == 12
    assert r['rmrt_K6'] == pytest.approx((6 * 4 + 5) / 7)
    assert r['budget_conforming_kmax'] == .75 and lawn['budget_conforming_kmax'] == 1


def test_contrasts_direction_family_size_and_duplicate_weight():
    ms = _panel({'dit630+A25': 8, 'lin+A100': 8, 'old500+A25': 9, 'lawn': 99, 'igreedy': 4})
    rows = ai.contrast_rows(ms, DUP, 200)
    assert {r['family'] for r in rows} == {'R1'} and all(r['family_size'] == 10 for r in rows)
    by = {(r['kernel'], r['method_a'], r['method_b']): r for r in rows}
    assert by['rbf', 'dit630+A25', 'igreedy']['median_diff'] == 4
    assert by['ak', 'dit630+A25', 'lawn']['median_diff'] == -4 and by['ak', 'dit630+A25', 'lawn']['n_units'] == 7
    assert by['rbf', 'dit630+A25', 'lin+A100']['p_holm'] == 1 and by['rbf', 'dit630+A25', 'lin+A100']['n_tied'] == 7


def test_rounding_preserves_fractional_rank_ties():
    # (-1/3 + 1)/2 for A and its duplicate must tie in magnitude with -1/3.
    ms = []
    for name, delta in zip(['A', 'greek_upper_0', 'B', 'C', 'D', 'E', 'F'], [-1, 3, -1, -1, 2, 2, 2]):
        for seed in range(3):
            ms.append(_mission('ak', 'dit630+A25', name, seed, 8 + (delta if seed == 0 else 0)))
            ms.append(_mission('ak', 'igreedy', name, seed, 8))
    got = ai.contrast_rows(ms, DUP, 50)
    assert len(got) == 1
    assert got[0]['p'] == ai.stats.wilcoxon_units([1, -1, -1, 2, 2, 2])['p']


def test_rates_are_ratios_of_sums_and_skip_contended_missions():
    ms = _panel({'igreedy': 4, 'lawn': 5})
    r = next(x for x in ai.rate_rows(ms, DUP, 100)
             if (x['kernel'], x['method'], x['phase'], x['measure']) == ('ak', 'lawn', 'rounds_1-3', 'info_gain'))
    assert r['total'] == 6 and r['per_length'] == pytest.approx(6 / 15)
    assert r['per_plan_s'] == pytest.approx(2) and r['per_compute_s'] == pytest.approx(1)
    assert (r['n_missions'], r['n_missions_timed'], r['n_units_timed']) == (16, 8, 7)


def test_single_round_rates_and_timed_units():
    ms = _panel({'igreedy': 4, 'lawn': 5})
    rows = {(x['method'], x['phase'], x['measure']): x for x in ai.rate_rows(ms, DUP, 50) if x['kernel'] == 'ak'}
    assert {p for _, p, _ in rows} >= {f'round_{k}' for k in range(1, K + 1)}
    r = rows['lawn', 'round_4', 'belief_change']
    assert r['total'] == pytest.approx(1 / 4) and r['per_length'] == pytest.approx(1 / 20)
    assert r['per_plan_s'] == pytest.approx(1 / 8) and r['per_compute_s'] == pytest.approx(1 / 16)
    assert r['n_units_timed'] == 7
    rr = [x for x in ai.round_rows(ms, DUP, 50) if (x['kernel'], x['method']) == ('ak', 'lawn')]
    assert all(x['n_units_timed'] == 7 and x['n_missions_timed'] == 8 for x in rr if x['k'])


def test_budget_conformity_stops_at_the_horizon_and_allows_the_approach():
    rec = dict(realized_len=[5.0] * 9 + [4.0] * 3 + [1.0] * 4, start=[0.06, 0.56])
    assert ai.budget_conforming(rec, 'dit630@0', 5.0) == pytest.approx(9 / 12)
    assert ai.budget_conforming(rec, 'dit630@0', 5.0, None) == pytest.approx(9 / 16)
    assert ai.budget_conforming(rec, 'lawn', 5.0) == pytest.approx(8 / 12)      # round 1 needs 0.95 * 5.5


def test_chain_rule_check_fails_closed():
    ms = _panel({'igreedy': 4})
    with pytest.raises(ValueError, match='cannot be checked'):
        ai.chain_rule_error([m for m in ms if m['kernel'] == 'ak'])
    ms[1]['rounds'][3]['info_gain'] = float('nan')
    with pytest.raises(ValueError, match='cannot be checked'):
        ai.chain_rule_error(ms)


def test_agreement_sign():
    ms = _panel({'igreedy': 4, 'lawn': 5, 'rw': 6})
    for m in ms:                                    # make H at round 12 increase with the recovery round
        m['rounds'][K]['hellinger'] = {'igreedy': .1, 'lawn': .2, 'rw': .3}[m['method']]
    got = {(r['kernel'], r['measure']): r['rho_median'] for r in ai.agreement_rows(ms, DUP, 100)
           if r['subset'] == 'all'}
    assert got['rbf', 'ig_total'] == pytest.approx(1)           # larger gain, smaller error
    assert ('rbf', 'cum_dist') not in got                       # identical distances: undefined


def test_mission_rounds_amounts_and_consistency_guard():
    from research_2026_12 import belief_metrics as bm
    rng = np.random.default_rng(0)
    truth = rng.random((8, 8))
    mu = np.stack([np.zeros((8, 8)), .5 * truth + .1, truth])
    sd = np.stack([np.ones((8, 8)), np.full((8, 8), .5), np.full((8, 8), .1)])
    rec = dict(mu=mu, sd=sd, t_belief=[.1, .2], realized_len=[5., 4.])
    info = [dict(round=float(i), hellinger_end=bm.belief_row(mu[i + 1], sd[i + 1], truth)['hellinger'],
                 n_new=n, cum_dist=c, realized_len=ln, t_plan=1.0, info_gain=3.0,
                 belief_change=bm.belief_change(mu[i + 1], mu[i]))
            for i, (n, c, ln) in enumerate(((64, 5., 5.), (51, 9., 4.)))]
    rows = ai.mission_rounds(rec, truth, info)
    assert [r['n_obs'] for r in rows] == [0, 64, 115] and rows[2]['t_comp'] == pytest.approx(1.2)
    assert rows[2]['var_rel'] == pytest.approx(.01) and rows[1]['var_drop'] == pytest.approx(.75)
    assert sum(r['kl_drop'] for r in rows) == pytest.approx(rows[0]['kl_truth'])      # ends at the truth
    info[1]['hellinger_end'] += .01
    with pytest.raises(ValueError, match='disagree'):
        ai.mission_rounds(rec, truth, info)


def test_total_gain_matches_the_chain_rule_for_rbf():
    from research_2026_12 import belief_metrics as bm, run_blind_missions as rbm
    xy = np.random.default_rng(1).random((30, 2))
    rec = dict(obs_xy=xy, obs_round=np.repeat([0, 1, 2], 10))
    b = rbm.make_belief('rbf', .05, .08)
    parts = [bm.joint_info_gain(b._k, xy[:10 * t], xy[10 * t:10 * (t + 1)], .05) for t in range(2)]
    assert ai.total_info_gain(rec, 'rbf', 2, .05, .08) == pytest.approx(sum(parts), rel=1e-9)


@pytest.mark.parametrize('stat', [np.mean, np.median])
def test_vectorized_bootstrap_equals_the_library(stat):
    from research_2026_12 import stats
    u = np.random.default_rng(2).normal(size=24)
    a, b = ai._boot_ci(u, stat, 500), stats.cluster_bootstrap_ci(u, stat=stat, n_boot=500)
    assert all(a[k] == pytest.approx(b[k], abs=1e-12) for k in ('estimate', 'lo', 'hi', 'n_units'))
