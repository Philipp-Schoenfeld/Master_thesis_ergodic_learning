"""Print the table values behind the report claims checked in review #136 (CPU, read-only)."""
import csv, pathlib, sys, collections
import numpy as np
from scipy.stats import wilcoxon

K = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(K.parents[1] / 'thesis_architecture'))


def rd(rel):
    with open(K / rel, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return f'{float(v):.4g}'
    except ValueError:
        return v


def show(rel, cols, **flt):
    rows = [r for r in rd(rel) if all((r[c] in v) if isinstance(v, (tuple, set, list)) else r[c] == v
                                      for c, v in flt.items())]
    print(f'\n# {rel} {flt} n={len(rows)}\n' + ' | '.join(cols))
    for r in rows:
        print(' | '.join(num(r[c]) for c in cols))
    return rows


def family_check():
    """RMDT90 per family and paired contrasts straight from missions.csv."""
    from research_2026_12 import analyze_e1_stats as e1s
    fam = {r['shape']: r['family'] for r in rd('section7a_families_failures/rq1_shape_difficulty.csv')}
    ref = {(r['panel'], r['kernel'], r['family'], r['a'], r['b']): float(r['median_diff'])
           for r in rd('section7a_families_failures/rq1_family_contrasts.csv') if r['endpoint'] == 'RMDT90'}
    err = 0.0
    n = 0
    for panel, run in (('VAL', 'e1_1_main_val'), ('CONF25', 'e1_6_conf')):
        val = {}
        for r in rd(f'runs/{run}/analysis/missions.csv'):
            t = float(r['time90']) if r['rec90'] in ('True', '1', 'true') else 60.0
            val[r['kernel'], r['method'], r['shape'], r['seed']] = t
        for (p, k, f, a, b), med in ref.items():
            if p != panel:
                continue
            d = collections.defaultdict(list)
            for (kk, m, s, sd), t in val.items():
                if kk == k and m == a and fam[s] == f:
                    d['A' if s == 'greek_upper_0' else s].append(t - val[k, b, s, sd])
            err = max(err, abs(np.median([np.mean(v) for v in d.values()]) - med))
            n += 1
    print(f'\n# independent family RMDT90 contrasts: {n}, max |diff| = {err:.3g}')


SECTIONS = {}


def sec(f):
    SECTIONS[f.__name__] = f
    return f


@sec
def fam():
    family_check()
    show('section7a_families_failures/rq1_family_contrasts.csv',
         ['panel', 'kernel', 'family', 'a', 'b', 'n_better', 'n_worse', 'median_diff', 'ci_lo', 'ci_hi', 'p_raw'],
         endpoint='RMDT90', kernel='ak', a='dit630@0', b=('igreedy', 'dit630+A25'))
    show('section7a_families_failures/rq2_family_contrasts.csv',
         ['panel', 'pool', 'iterations', 'metric', 'n_better', 'n_worse', 'factor', 'factor_lo', 'factor_hi', 'p_raw'],
         family='organic', a='dit630', b='tsp_fill', solver=('none', 'adam'))
    rows = rd('section7a_families_failures/rq1_failure_mechanisms.csv')
    for p in ('VAL', 'CONF25'):
        s = [r for r in rows if r['panel'] == p]
        print(p, {c: sum(int(r[c]) for r in s) for c in ('n_missions', 'n_censored', 'n_premature', 'n_relapse',
                                                         'n_spatial_or_domain_gap', 'n_kernel_gap')})


@sec
def alt():
    show('section7a_alt_explanations/rq1_replanning_mediation.csv',
         ['panel', 'kernel', 'pair', 'dRMDT90_med', 'drevisit_r04_med', 'drevisit_r04_p_raw', 'dmean_round_len_med',
          'ols_intercept_at_dlen0', 'ols_r2_dlen', 'dRMDT90_len_matched_half', 'abs_dlen_matched_half'])
    r = [x for x in rd('section7a_alt_explanations/rq1_start_sensitivity.csv') if x['metric'] == 'RMDT90']
    print('start tests', len(r), 'min p', min(float(x['near_vs_far_p_raw']) for x in r),
          'max |rho|', max(abs(float(x['spearman_dist_diff'])) for x in r))
    for x in r:
        if 'igreedy' in x['contrast']:
            print(x['panel'], x['kernel'], x['contrast'], num(x['near_med']), num(x['far_med']))
    show('section7a_alt_explanations/rq2_length_confound.csv',
         ['panel', 'subset', 'regime', 'net_len_med', 'base_len_med', 'len_ratio', 'E_arclen_factor', 'spearman_dlen_dEarclen'],
         net='dit630', baseline=('tsp_fill', 'ray'), panel='CONF25')


@sec
def seed():
    v = rd('section7a_seed_rq2_figures/variance_decomposition.csv')
    for dom in ('RQ1', 'RQ2'):
        for p in ('VAL', 'CONF25'):
            for m in sorted({r['metric'] for r in v if r['domain'] == dom}):
                s = [r for r in v if r['domain'] == dom and r['panel'] == p and r['metric'] == m]
                print(dom, p, m, len(s), 'ICC', num(np.median([float(r['icc']) for r in s])),
                      'gain', num(np.median([float(r['se_gain_m_to_inf_pct']) for r in s])))
    show('section7a_seed_rq2_figures/s5_three_seed_subsets.csv',
         ['subset', 'median_diff', 'p_two_sided', 'sig_005'])
    show('section7a_seed_rq2_figures/seed_contrast_stability.csv',
         ['panel', 'kernel_or_solver', 'contrast', 'med_all', 'med_s0', 'med_s1', 'med_s2', 'sign_agree_loso',
          'sig_agree_loso', 'sig_agree_single', 'icc'], domain='RQ1', family=('F1-raw', 'E1.1e'), metric='RMDT90')
    show('section7a_seed_rq2_figures/seed_rank_stability.csv',
         ['domain', 'panel', 'kernel_or_solver', 'metric', 'mean_pair_rho', 'min_vs_full_rho'])


@sec
def gaps():
    r = rd('plan_gaps_audit/p10_interpolation_validation.csv')
    for d in sorted({x['dataset'] for x in r}):
        for m in sorted({x['interp_model'] for x in r}):
            for it in ('0', '25', '100', '500'):
                s = [x for x in r if x['dataset'] == d and x['interp_model'] == m and x['iterations'] == it]
                if s:
                    print(d, m, it, sum(x['pass_median_15pct'] == 'True' for x in s), '/', len(s), 'median err',
                          num(np.median([float(x['abs_rel_err_median']) for x in s])))
    show('plan_gaps_audit/p10_multisolver_time_error.csv',
         ['baseline', 'k_net', 'k_base', 'net_sec_median', 'base_sec_median', 'time_ratio_median', 'e_arclen_ratio',
          'e_arclen_ci_lo', 'e_arclen_ci_hi', 'e_arclen_wins', 'e_param_ratio', 'e_param_wins'],
         solver='sun', pool='16', network='dit630')
    show('plan_gaps_audit/rq2_naive_equivalence.csv',
         ['panel', 'solver', 'pool', 'iterations', 'baseline', 'median_ratio', 'n_learned_better', 'n_equiv_10pct',
          'n_naive_better'], network='dit630', baseline=('ray', 'tsp_fill'), metric='E_arclen', pool='16')
    show('plan_gaps_audit/rq2_smoothness_ratios.csv',
         ['panel', 'solver', 'iterations', 'metric', 'estimate', 'ci_lo', 'ci_hi', 'p_raw'],
         method='dit630', pool='1', metric=('jerk_phys', 'jerk_constant', 'acc_phys', 'length', 'jerk_param'),
         iterations=('25', '100', '1000', '600'))


@sec
def e311():
    show('plan_gaps_audit/e311_regime_contrasts.csv',
         ['panel', 'kernel', 'regime', 'method_a', 'method_b', 'n_units', 'delta_median', 'ci_lo', 'ci_hi', 'p_raw'],
         metric='h_drop_per_m')
    show('plan_gaps_audit/e311_regime_performance.csv',
         ['panel', 'kernel', 'method', 'regime', 'share_of_r0_11'], regime='G0_diffuse_r0_11')
    print(sorted({r['regime'] for r in rd('plan_gaps_audit/e311_regime_performance.csv')}))


@sec
def teach():
    show('teachers_c18_c30/organic_rootcause_table.csv',
         ['family', 'lm_train_truth_n', 'lm_train_truth_share_pct', 'nearest_train_H_val_median',
          'nearest_train_H_conf_median', 'dit630_vs_tsp_S1_N1_val', 'dit630_vs_tsp_S1_N1_conf',
          'dit630_vs_tsp_S1_N16_val', 'dit630_vs_tsp_S1_N16_conf', 'dit630_vs_tsp_A100_N16_val',
          'dit630_vs_tsp_A100_N16_conf'])
    show('teachers_c18_c30/teacher_vs_rq2_val.csv',
         ['arm', 'n_matched_starts', 'median_E_arclen', 'median_E_param', 'median_ratio_to_Rstar_arclen',
          'median_ratio_to_Rstar_param', 'median_length', 'median_jerk_phys', 'median_jerk_param',
          'median_curvature_p95', 'feasible_pct'])
    r = rd('teachers_c18_c30/c18_paired_contrasts.csv')
    print('\nC18')
    for x in r:
        print(x['contrast'], num(x['delta_median']), num(x['ci_lo']), num(x['ci_hi']), x['units_a_better'],
              num(x['p_wilcoxon']), num(x['p_holm_wilcoxon']))


@sec
def c30():
    for x in rd('teachers_c18_c30/c30_3d_paired_contrasts.csv'):
        if float(x['p_holm_wilcoxon']) < 0.05 and x['metric'] in ('E_truth', 'hellinger', 'belief_rmse'):
            print(x['contrast'], num(x['delta_median']), x['units_a_better'], num(x['p_holm_wilcoxon']))


@sec
def c2127():
    show('rq3_c21_c27/c21_eta2_summary.csv', ['solver', 'eta2_hel_median', 'eta2_hel_ci_lo', 'eta2_hel_ci_hi',
                                              'eta2_logerg_median', 'fail_rate_mean'])
    show('rq3_c21_c27/c22_time_to_eps.csv', ['solver', 'init_group', 'reached_rate', 'it_median_success_only',
                                             'it_median_censored_1000', 'success_only_bias_iters', 'rmit1000'])
    show('rq3_c21_c27/c22_rmit_contrasts.csv', ['contrast', 'delta_median', 'units_a_better', 'p_wilcoxon',
                                                'p_holm_wilcoxon'])
    show('rq3_c21_c27/c23_smoothness_contrasts.csv', ['contrast', 'ratio_median', 'units_a_better', 'p_holm_wilcoxon'])
    show('rq3_c21_c27/c27_hard_obstacles.csv', ['scenario', 'solver', 'beta', 'method', 'n_iters', 'feasible_rate',
                                                'wall_cross_rate', 'ratio_vs_linear_L35_feas'],
         method=('dit630', 'old500'))
    for x in rd('rq3_c21_c27/c27_dice6_contrasts.csv'):
        if x['kernel'] == 'ak' and x['metric'] in ('hellinger', 'belief_rmse', 'E_truth', 'path_len'):
            print(x['contrast'], num(x['delta_median']), x['units_a_better'], num(x['p_holm_wilcoxon']))


if __name__ == '__main__':
    for s in sys.argv[1:] or SECTIONS:
        print(f'\n===== {s}')
        SECTIONS[s]()
