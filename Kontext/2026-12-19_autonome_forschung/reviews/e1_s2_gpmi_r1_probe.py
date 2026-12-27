"""Independent checks for the implementation review of #151/#152 (CPU, writes nothing outside a temp dir)."""
import csv, json, pathlib, sys
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'thesis_architecture'))
from research_2026_12 import analyze_e1_gpmi_s2 as an, analyze_e1_stats as base, fingerprint  # noqa: E402
from research_2026_12 import run_blind_gpmi_s2 as s2, run_blind_gpmi as rbg, run_blind_missions as rbm  # noqa: E402
from research_2026_12 import run_blind_sensitivities as rbs  # noqa: E402
torch.set_num_threads(2)
RUNS = ROOT / 'Kontext/2026-12-19_autonome_forschung/runs'


class Stop(Exception):
    pass


def intercept(fn, argv):
    """Protocol config, checkpoints and code files that the real CLI would fingerprint."""
    got, old = {}, fingerprint.prepare_run_dir

    def fake(run_dir, config, checkpoints=None, code_files=None, **kw):
        got.update(config=json.loads(json.dumps(config)), checkpoints=checkpoints, code=code_files)
        raise Stop
    fingerprint.prepare_run_dir = fake
    try:
        fn(argv)
    except Stop:
        pass
    finally:
        fingerprint.prepare_run_dir = old
    return got


# 1. identity of the runs exactly as the two chains start them, and against the stored E1.1 manifest
common = ['--shape_set', 'VAL', '--kernels', 'rbf', '--seeds', '0,1,2', '--device', 'cuda', '--max_minutes', '120']
e11 = json.loads((RUNS / 'e1_1_main_val/manifest.json').read_text(encoding='utf-8'))['identity']
drop = ('extension', 'gpmi_s2_extension')
for ls in ('0.04', '0.16'):
    b = intercept(rbs.run_missions, ['--exp_id', 'x', '--methods', 'M1c,dit630@0,old500@0', '--lengthscale', ls] + common)
    c = intercept(s2.run_missions, ['--exp_id', 'y', '--methods', 'gpmi1', '--lengthscale', ls] + common)
    m = intercept(s2.run_missions, ['--exp_id', 'z', '--methods', 'gpmi1', '--lengthscale', '0.08', '--plan_lengthscale', ls] + common)
    strip = lambda cfg: {k: v for k, v in cfg.items() if k not in drop}
    print(ls, 'coupled==S2 base:', b['config'] == strip(c['config']), 'code superset:', set(b['code']) <= set(c['code']),
          '| misspec==E1.1:', e11['config'] == strip(m['config']), 'E1.1 code superset:', set(e11['code']) <= set(m['code']))
print('S2 methods', an.S2_BASE_METHODS)

# 2. greedy choice against a dense posterior variance under the planning kernel, live scoring kernel 0.08 / coupled
def dense_var(P, C, ls, s2n):
    k = lambda a, b: np.exp(-0.5 * ((a[:, None] - b[None]) ** 2).sum(-1) / ls ** 2)
    if not len(P):
        return np.ones(len(C))
    Ks = k(C, P)
    return 1 - np.einsum('ij,ji->i', Ks, np.linalg.solve(k(P, P) + s2n * np.eye(len(P)), Ks.T))

ds, ang = 5 / 64, np.arange(32) * 2 * np.pi / 32
paths = {}
for tag, score, plan in (('c004', .04, .04), ('c016', .16, .16), ('m004', .08, .04), ('m016', .08, .16)):
    bel = rbm.make_belief('rbf', 0.05, score)
    view = bel if score == plan else s2._PlanBeliefView(bel, plan)
    fn = rbg.gpmi_path_fn(5.0, 7, lambda: view, ds, 1)
    rng, cur, P, worst = np.random.default_rng(0), torch.tensor([.31, .62]), np.zeros((0, 2)), 0.0
    full = []
    for r in range(12):
        path = fn(r, cur).double().numpy()
        for i in range(0, 64, 8):
            hist = np.vstack([P, path[1:i + 1]])
            C = path[i] + ds * np.stack([np.cos(ang), np.sin(ang)], 1)
            ok = ((C >= -1e-6) & (C <= 1 + 1e-6)).all(1)
            gain = 0.5 * np.log1p(np.maximum(dense_var(hist, C, plan, .0025), 0) / .0025)
            got = 0.5 * np.log1p(max(dense_var(hist, path[i + 1][None], plan, .0025)[0], 0) / .0025)
            worst = max(worst, gain[ok].max() / got - 1)
        obs = path[1:]
        P = np.vstack([P, obs])
        bel.observe(torch.as_tensor(obs), torch.as_tensor(rng.random(64)))
        cur = torch.as_tensor(path[-1]).float()
        full.append(path)
    paths[tag] = np.vstack(full)
    assert bel.ls == score
    print(tag, 'largest relative loss of the greedy step', f'{worst:.2e}', 'dtype', bel.dtype)
for l in ('004', '016'):
    print('misspec route == coupled route', l, np.abs(paths['m' + l] - paths['c' + l]).max())
print('0.04 vs 0.16 max distance', np.abs(paths['c004'] - paths['c016']).max())

# 3. the statistics on the finished E1.8 data must reproduce the reviewed E1.8 table (RBF part)
def rows(run, methods):
    d = RUNS / run / 'analysis'
    f = lambda n: [r for r in base.read_csv(d / n) if r['kernel'] == 'rbf' and r['method'] in methods]
    return f('missions.csv'), f('horizons.csv'), f('rounds_info.csv')
refs = an.PRIMARY_REF
a, b = rows('e1_1_main_val', refs), rows('e1_8_gpmi_val', ('gpmi1',))
an._check_panel_rbf(a[0] + b[0], ('gpmi1',) + refs, 75)
res = an.analyse_levels([dict(label='t', score_ls=.08, plan_ls=.08, missions=a[0] + b[0], horizons=a[1] + b[1],
                              rounds_info=a[2] + b[2], base_methods=refs, e_truth=None)], 'coupled', dict(base.DEFAULT_DUPLICATES))
for r in res['primary']:
    print(r['effect'], r['endpoint'], r['n_units'], r['n_pairs'], r['short_window_missions'],
          *(f'{r[k]:.10g}' for k in ('median_diff', 'ci_lo', 'ci_hi', 'p_two_observed', 'p_two')))
