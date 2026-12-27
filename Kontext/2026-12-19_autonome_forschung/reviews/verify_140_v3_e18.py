"""Recompute W6 V3 (belief guidance) and E1.8 (gpmi) from the raw mission files (CPU, read-only).

Own GP posterior, Hellinger, recovery rule, information gain and paired statistics (shared with precheck_140_e15.py);
none of the analysis scripts is used. Only the target densities, and E_truth for the added gpmi check, come from
project code. Reference arms of E1.1 are taken from their reviewed horizon table (#44).
Usage: .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/verify_140_v3_e18.py --out <new json>
"""
import argparse
import collections
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import precheck_140_e15 as q  # noqa: E402

K = q.K
E11, GPMI, GUID, E14 = (K / 'runs' / n for n in ('e1_1_main_val', 'e1_8_gpmi_val', 'e6_3_guided_val', 'e1_4_factorial_val'))
AK_SHAPES = ('A', 'digit_5', 'organic_30', 'rand_gmm_complex_0')
PHASES = dict(H_mean=(1, 60), H_early=(1, 15), H_mid=(16, 40), H_late=(41, 60))
S = 0.05


def boot(u, n=10_000, seed=1):
    x = np.random.default_rng(seed).choice(u, (n, len(u)))
    return np.percentile(np.median(x, 1), [2.5, 97.5])


def info_rounds(z, kernel):
    """Joint information gain per round (nats); AK uses the kernel fitted at the end of that round."""
    X, rnd = z['obs_xy'], z['obs_round']
    n_r = len(z['realized_len'])

    def logdets(kern, st, n):
        L = np.linalg.cholesky(kern(X[:n], X[:n], st) + S ** 2 * np.eye(n))
        return np.concatenate([[0.0], np.cumsum(np.log(np.diag(L)) - math.log(S))])
    ends = [int((rnd <= r).sum()) for r in range(n_r)]
    if kernel == 'rbf':
        c = logdets(q.k_rbf, None, ends[-1])
        return np.diff(np.concatenate([[0.0], c[ends]]))
    out = []
    for r, n in enumerate(ends):
        st = {k[len(f'ak_r{r}__'):]: z[k] for k in z.files if k.startswith(f'ak_r{r}__')}
        c = logdets(q.k_ak, st, n)
        out.append(c[n] - c[ends[r - 1] if r else 0])
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    ap.add_argument('--skip_raw', action='store_true', help='skip the GP recomputation (about 5 min)')
    a = ap.parse_args()
    from research_2026_12 import run_blind_missions as rbm
    from research_2026_12 import analyze_e1_truth as tr
    targets = dict(rbm.load_shape_set('VAL', None, 96))
    truth = {n: q.density(rbm.truth_on_grid(t)) for n, t in targets.items()}
    href = json.loads((K / 'runs/e1_0_href_val/h_ref.json').read_text(encoding='utf-8'))
    import solver_adapters as sa
    coeffs = {n: sa.compute_phi_k(t) for n, t in targets.items()}
    res = {}

    # curves of all arms from the horizon tables, then raw recomputation of the new arms
    hz = collections.defaultdict(lambda: np.full(61, np.nan))
    want = {'igreedy', 'dit630@0', 'dit630+A25', 'dit630+A100', 'old500@0', 'lawn', 'dit630g0@0', 'dit630g1@0',
            'dit630g0+A25', 'dit630g1+A25', 'gpmi1', 'gpmi4'}
    csvm, info = {}, collections.defaultdict(dict)
    for run in (E11, E14, GPMI, GUID):
        for r in q.rd(run / 'analysis/horizons.csv'):
            if r['method'] in want:
                hz[r['kernel'], r['shape'], int(r['seed']), r['method']][int(float(r['D']))] = float(r['hellinger'])
        for r in q.rd(run / 'analysis/missions.csv'):
            if r['method'] in want:
                csvm[r['kernel'], r['shape'], int(r['seed']), r['method']] = r
        for r in q.rd(run / 'analysis/rounds_info.csv'):
            if r['method'] in want:
                info[r['kernel'], r['shape'], int(r['seed']), r['method']][int(r['round'])] = r
    count = collections.Counter((k[0], k[3]) for k in hz)
    print('missions per cell', dict(count))

    base_start, base_noise = {}, {}
    for jp in (E11 / 'missions').rglob('*dit630_0.json'):
        s = json.loads(jp.read_text(encoding='utf-8'))
        with np.load(jp.with_suffix('.npz')) as z:
            base_start[s['kernel'], s['shape'], s['seed']] = tuple(s['start'])
            base_noise[s['kernel'], s['shape'], s['seed']] = z['obs_val'] - z['obs_clean']
    dh, di, n_own, short, pair_bad, noise = {'rbf': 0., 'ak': 0.}, {'rbf': 0., 'ak': 0.}, collections.Counter(), 0, 0, 0.
    first = collections.defaultdict(list)
    for run in (GPMI, GUID):
        for jp in sorted((run / 'missions').rglob('*.json')):
            s = json.loads(jp.read_text(encoding='utf-8'))
            key = (s['kernel'], s['shape'], s['seed'], s['method'])
            short += s['final_cum_dist'] < 60
            pair_bad += tuple(s['start']) != base_start[key[:3]]
            with np.load(jp.with_suffix('.npz')) as z:
                e = z['obs_val'] - z['obs_clean']
                m = min(len(e), len(base_noise[key[:3]]))
                noise = max(noise, float(np.abs(e[:m] - base_noise[key[:3]][:m]).max()))
                if not a.skip_raw and (key[0] == 'rbf' or (key[2] == 0 and key[1] in AK_SHAPES)):
                    H = q.hell_curve(z, key[0], truth[key[1]])
                    dh[key[0]] = max(dh[key[0]], float(np.nanmax(np.abs(H - hz[key]))))
                    g = info_rounds(z, key[0])
                    c = np.array([float(info[key][r]['info_gain']) for r in range(len(g))])
                    di[key[0]] = max(di[key[0]], float(np.abs(g / c - 1).max()))
                    n_own[key[0]] += 1
    print('own curves', dict(n_own), 'max |H - csv|', dh, 'max rel info error', di)
    print('missions ending before D = 60:', short, '| unpaired starts:', pair_bad, '| max noise difference:', noise)
    res['raw'] = dict(own=dict(n_own), dH=dh, dinfo=di, short=short, unpaired=pair_bad, noise=noise)

    # endpoints with the own recovery rule
    val, bad = {}, 0
    for key, H in hz.items():
        h = href[key[0]][key[1]]
        h0 = math.sqrt(0.5 * np.sum((np.sqrt(np.full(4096, 1 / 4096)) - np.sqrt(truth[key[1]])) ** 2))
        v = {'H_60': H[60]}
        for lab, thr in (('75', .75), ('90', .9), ('95', .95)):
            rec, t = q.rmdt(H, h0, h['H_ref'], thr)
            v['rec' + lab], v['RMDT' + lab] = rec, t
            bad += rec != (csvm[key]['rec' + lab] == 'True') or (rec and t != float(csvm[key]['time' + lab]))
        for lab, (lo, hi) in PHASES.items():
            v[lab] = float(np.mean(H[lo:hi + 1]))
        val[key] = v
    print('recovery mismatches (3 thresholds, all arms):', bad, 'of', len(val))
    res['recovery_mismatches'] = bad

    def con(k, x, y, e, keep=None):
        return q.units({z[1:3]: v[e] - val[k, z[1], z[2], y][e] for z, v in val.items()
                        if z[0] == k and z[3] == x and (keep is None or z[1] in keep)})

    def mean(k, x, e):
        return float(np.mean(q.units({z[1:3]: float(v[e]) for z, v in val.items() if z[0] == k and z[3] == x})))

    print('\n# primary families')
    for path, fams in ((GPMI / 'analysis/gpmi/e18_primary.csv', ('F-E18-RMDT90', 'F-E18-H_mean')),
                       (K / 'w6/v3_val/v3_primary.csv', ('V3-RMDT90', 'V3-H_mean'))):
        rows = q.rd(path)
        for fam in fams:
            rs = [r for r in rows if r['family'] == fam]
            us, names = [], []
            for r in rs:
                x, y = [t.split(']')[0] for t in r['terms'].split('[')[1:]]
                names.append((x, y))
                us.append(con(r['kernel'], x, y, r['endpoint']))
            ps = [q.pval(u) for u in us]
            for r, (x, y), u, p, h in zip(rs, names, us, ps, q.holm(ps)):
                lo, hi = boot(u)
                red = 1 - mean(r['kernel'], x, r['endpoint']) / mean(r['kernel'], y, r['endpoint'])
                ok = (abs(np.median(u) - float(r['median_diff'])) < 1e-9 and abs(h - float(r['p_holm'])) < 1e-6
                      and max(abs(lo - float(r['ci_lo'])), abs(hi - float(r['ci_hi']))))
                print(fam, r['kernel'], x, '-', y, f'{np.median(u):+.4f} [{lo:+.4f}; {hi:+.4f}] holm={h:.4g} '
                      f'(csv {float(r["p_holm"]):.4g}) mean red={red:.3%} n0={int(np.sum(u != 0))} CI diff={ok}')

    print('\n# every exploratory row of both tables')
    for path in (GPMI / 'analysis/gpmi/e18_exploratory.csv', K / 'w6/v3_val_e14/v3_exploratory.csv'):
        worst, n = np.zeros(3), 0
        for r in q.rd(path):
            x, y = [t.split(']')[0] for t in r['terms'].split('[')[1:]]
            if x in want and y in want and r.get('short_window_missions', '') in ('', '0'):   # else p = 1 by rule
                u = con(r['kernel'], x, y, r['endpoint'])
                worst = np.maximum(worst, [abs(np.median(u) - float(r['median_diff'])),
                                           abs(np.mean(u) - float(r['mean_diff'])), abs(q.pval(u) - float(r['p']))])
                n += 1
        print(path.name, 'rows', n, 'max diff median/mean/p', worst)

    print('\n# cells: unit share, mission share, means; planning time, information rates (clean rounds)')
    for k in ('rbf', 'ak'):
        for m in sorted(want):
            ks = [z for z in val if z[0] == k and z[3] == m]
            rr = [r for z in ks for r in info[z].values()]
            clean = [r for r in rr if r['contended'] != 'True']
            print(k, f'{m:13s}', f'u90={mean(k, m, "rec90"):.3f} m90={np.mean([val[z]["rec90"] for z in ks]):.3f} '
                  f'm95={sum(val[z]["rec95"] for z in ks)}/{len(ks)}',
                  *[f'{e}={mean(k, m, e):.4f}' for e in ('RMDT90', 'RMDT75', 'H_mean', 'H_early', 'H_late')],
                  f't={np.median([float(r["t_plan"]) for r in clean]):.3f} ({len(clean)}/{len(rr)})',
                  f'nats/m={np.median([float(r["info_gain_per_m"]) for r in rr]):.2f}',
                  f'nats/s={np.median([float(r["info_gain_per_s"]) for r in clean]):.1f}')

    print('\n# AK information per metre is measured with each mission own fitted kernel: amplitude and scale')
    for m in ('gpmi1', 'igreedy', 'dit630@0', 'lawn'):
        amp = []
        for run in (E11, GPMI):
            for jp in (run / 'missions/ak').rglob('*.json'):
                s = json.loads(jp.read_text(encoding='utf-8'))
                if s['method'] == m:
                    with np.load(jp.with_suffix('.npz')) as z:
                        r = s['n_rounds'] - 1
                        st = {x[len(f'ak_r{r}__'):]: z[x] for x in z.files if x.startswith(f'ak_r{r}__')}
                        P = np.random.default_rng(0).random((400, 2))
                        C = q.k_ak(P, P, st)
                        amp.append((C[0, 0], np.abs(C).mean() / C[0, 0]))
        print(m, 'median variance', np.median([x[0] for x in amp]), 'median mean correlation', np.median([x[1] for x in amp]))

    print('\n# first round: how much of the square is visited (share of grid within 0.1 of the path), extent, H')
    sq = {}
    for run, ms in ((E11, ('dit630@0', 'igreedy', 'lawn', 'dit630+A25')), (GPMI, ('gpmi1', 'gpmi4')),
                    (GUID, ('dit630g0@0', 'dit630g1@0'))):
        for jp in (run / 'missions').rglob('*.json'):
            s = json.loads(jp.read_text(encoding='utf-8'))
            if s['method'] not in ms:
                continue
            with np.load(jp.with_suffix('.npz')) as z:
                p, o, r = z['path_xy'].astype(float), z['obs_xy'], z['obs_round']
                for D, sel in ((5, r <= 0), (15, r <= 2)):
                    x = o[sel]
                    d = np.sqrt(q.sqd(q.GRID, x).min(1))
                    sq.setdefault((s['kernel'], s['method'], D), []).append(
                        ((d < 0.1).mean(), np.ptp(x, axis=0).prod(), truth[s['shape']][d < 0.1].sum()))
                if run is GPMI:
                    first[s['kernel'], s['shape'], s['seed'], s['method']] = tr.path_errors(
                        p, coeffs[s['shape']])
    for key, v in sorted(sq.items()):
        print(key, 'area<0.1 {:.3f} bbox {:.3f} truth mass<0.1 {:.3f}'.format(*np.median(v, 0)))

    print('\n# E_truth of the gpmi paths (added; project definition) against the reviewed E1.1e table')
    et = q.rd(next((E11 / 'analysis/stats_truth').glob('e_truth.csv')))
    ref = {(r['kernel'], r['shape'], int(r['seed']), r['method']): r for r in et}
    chk = {r['method'] for r in et}
    out = []
    for k in ('rbf', 'ak'):
        for D in (30, 60):
            for m in ('gpmi1', 'gpmi4'):
                for y in ('igreedy', 'dit630@0', 'lawn'):
                    assert y in chk
                    d = {z[1:3]: math.log(v[f'Earc_{D}'] / float(ref[k, z[1], z[2], y][f'Earc_{D}']))
                         for z, v in first.items() if z[0] == k and z[3] == m}
                    u = q.units(d)
                    lo, hi = np.exp(boot(u))
                    out.append(dict(kernel=k, D=D, a=m, b=y, factor=math.exp(np.median(u)), lo=lo, hi=hi, p=q.pval(u)))
                    print(k, D, m, 'vs', y, 'x{factor:.2f} [{lo:.2f}; {hi:.2f}] p={p:.2g}'.format(**out[-1]))
    res['e_truth'] = out
    s0 = next(iter(targets))
    with np.load(E11 / 'missions/rbf' / s0 / 's0__dit630_0.npz') as z:
        own = tr.path_errors(z['path_xy'].astype(float), coeffs[s0])['Earc_60']
    print('control E_truth dit630@0', own, ref['rbf', s0, 0, 'dit630@0']['Earc_60'])
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
