"""Author pre-check for #77 (no verdict). CPU only, prints numbers. Usage: PYTHONPATH=thesis_architecture python <this>"""
import csv, math, re, sys, pathlib, collections
from unittest.mock import patch
import numpy as np
import torch
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'
torch.set_num_threads(3)

# 1. V1a / V1b recomputed from the raw CSVs, without analyze_w6 / analyze_e2 / stats
def read(p):
    with open(p, encoding='utf-8') as f:
        yield from csv.DictReader(f)

def holm(p):
    o, out, run = np.argsort(p), np.zeros(len(p)), 0.
    for i, j in enumerate(o):
        run = max(run, min(1., (len(p) - i) * p[j])); out[j] = run
    return out

times = collections.defaultdict(lambda: collections.defaultdict(list))
for r in read(RUNS / 'e2_2t_time_val/timing.csv'):
    if r['solver'] == 'adam':
        times[r['method'], int(r['pool']), int(r['iterations'])][r['shape']].append(float(r['measured_seconds']))
T = {k: np.median([np.median(x) for x in v.values()]) for k, v in times.items()}
NETS = ('old500', 'dit630', 'unet630')
for run in ('e2_1_curves_val', 'e2_5_curves_conf'):
    E, its = {}, set()
    for r in read(RUNS / run / 'curves.csv'):
        if r['method'] in NETS and (r['stage'] == 'S1' or (r['stage'] == 'S3' and r['solver'] == 'adam')):
            it = int(r['iterations']); its.add(it)
            shape = 'A' if r['shape'] == 'greek_upper_0' else r['shape']       # identical density
            E.setdefault((r['method'], int(r['pool']), it), collections.defaultdict(list))[shape].append(
                math.log(float(r['E_arclen'])))
    def diff(a, b):
        return np.array([np.mean(E[a][s]) - np.mean(E[b][s]) for s in sorted(E[a])])
    for name in ('V1a', 'V1b'):
        ds, info = [], []
        for n in NETS:
            if name == 'V1a':
                d, bound, ks = diff((n, 16, 0), (n, 1, 0)), math.log(.8), (0, 0, 0)
            else:
                bud = [0, 25, 100, 500]
                k = np.interp(T[n, 16, 25], [T[n, 1, b] for b in bud], bud)
                up = min(i for i in its if i >= k)
                d, bound, ks = diff((n, 16, 25), (n, 1, up)), math.log(1.05), (25, round(k), up)
            ds.append(wilcoxon(d - bound, alternative='less').pvalue)
            info.append((n, len(d), ks, math.exp(np.median(d))))
        for i, p in zip(info, holm(np.array(ds))):
            print(run, name, *i[:3], f'median factor {i[3]:.3f} p_holm {p:.3g}')

# 2. Information term against brute-force GP conditioning
from research_2026_12 import run_w6 as run, run_blind_missions as rbm, run_prior_quality as rq
from belief_guidance import SpectralInfoGuide
from ergodic_energy_torch import fourier_basis
ctx = rbm.Context(rbm.build_parser().parse_args(['--exp_id', 'x', '--device', 'cpu', '--max_rounds', '5',
                                                 '--ak_fit_iters', '20', '--cfm_steps', '8', '--n_init', '4']))
gen = torch.Generator().manual_seed(1)
for kernel in ('rbf', 'ak'):
    b = rbm.make_belief(kernel, 0.05, 0.08)
    b.observe(torch.rand(20, 2, dtype=torch.float64, generator=gen), torch.rand(20, dtype=torch.float64, generator=gen))
    g = SpectralInfoGuide(b, torch.ones(64, 64), ctx.ee, ctx.B32, beta=1., n_meas=32, grid=16)
    curve = torch.rand(1, ctx.B32.shape[0], 2, generator=gen)
    P = curve[0, g.meas_idx].double()
    k = lambda a, c: b._k(a, c).double()
    def cov(X):
        K = k(X, X) + b.noise ** 2 * torch.eye(len(X), dtype=torch.float64)
        return k(g.G, g.G) - k(g.G, X) @ torch.linalg.solve(K, k(X, g.G))
    A = fourier_basis(g.G, g.k_idx.double()).T
    X = b.X.double()
    red = torch.diag(A @ (cov(X) - cov(torch.cat([X, P]))) @ A.T) / g.Z ** 2
    brute = float(.5 * (ctx.ee.Lambda.double().cpu() * red).sum())
    c0 = torch.randn(2, 25, 2, generator=gen) * .2 + .5
    G = g.grad(c0); e = torch.zeros_like(c0); e[1, 7, 0] = 1e-2
    fd = float((g.objective(c0 + e) - g.objective(c0 - e))[1]) / 2e-2
    print(f'{kernel}: info reduction {float(g.info_reduction(curve)[0]):.6g} brute force {brute:.6g}; '
          f'grad {float(G[1, 7, 0]):.4g} finite difference {fd:.4g}')

# 3. Weight of the information term in the guide direction, live missions (no outcome metric is read)
orig = SpectralInfoGuide.grad
log = []
def grad(self, x):
    if self.beta > 0:
        full = orig(self, x); beta, self.beta = self.beta, 0.; erg = orig(self, x); self.beta = beta
        info = full - erg
        n = lambda v: v.flatten(1).norm(dim=1)
        log.append((len(self.belief.X), float((n(info) / n(erg)).median()),
                    float(((full * erg).flatten(1).sum(1) / (n(full) * n(erg))).median())))
        return full
    return orig(self, x)
truths = dict(rbm.load_shape_set('VAL', ['A', 'digit_5', 'rand_gmm_complex_30'], 96))
for kernel in ('rbf', 'ak'):
    for shape, truth in truths.items():
        log.clear()
        a, b = run.mission_patches()
        with a, b, patch.object(SpectralInfoGuide, 'grad', grad):
            pseed = int(rbm.rng_streams.RngStreams('E1', shape, 0).seed_of('planner') % (2 ** 31 - 1))
            rbm.run_one_mission(ctx, kernel, shape, truth, 0, 'dit630g1@0',
                                sources=rbm.method_sources('dit630g1@0', ctx, pseed))
        per = collections.OrderedDict()
        for n, r, c in log:
            per.setdefault(n, []).append((r, c))
        print(kernel, shape, 'n_obs: |info|/|target|, cos(g1, g0):',
              '; '.join(f'{n}: {np.median([x[0] for x in v]):.3f}, {np.median([x[1] for x in v]):.3f}' for n, v in per.items()))

# 4. Chain commands through the real parsers
txt = (RUNS / 'logs/w6_chain.ps1').read_text(encoding='utf-8-sig')
for var in ('cfg', 'steps'):
    txt = txt.replace(f"${var},", f"'{re.search(rf'[$]{var} = .([^{chr(39)}]+)', txt)[1]}',")
for m in re.finditer(r"@\('(e6_\w+)', @\(([^)]*)\)\)", txt):
    argv = re.findall(r"'([^']*)'", m[2])
    if argv[0] == 'missions':
        a = rbm.build_parser().parse_args(['--exp_id', m[1], *argv[1:]])
        [run.parse_method(x) for x in a.methods.split(',')]
    else:
        with patch.object(rq, 'METHODS', rq.METHODS + run.SAMPLER_METHODS), patch.object(sys, 'argv', ['x', '--exp_id', m[1], *argv[1:]]):
            a = rq.parse(argv[0])
    print('parsed', m[1], argv[0], a.methods, a.seeds, getattr(a, 'pools', ''), getattr(a, 'budgets', ''))
