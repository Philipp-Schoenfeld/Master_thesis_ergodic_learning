"""Pre-check for the E1.4 / E1.5 implementation review (#91). CPU only, writes to a temp folder only.

Builds full-size MOCK runs from the measured E1.1 missions (cells renamed, no new physics), so that the
queued analyses run end to end at the real panel size before any GPU time is spent:
  A  shared code and checkpoints of E1.1 still match the files the extension runner would hash
  B  mock E1.4: analyze_e1_factorial.main, primary rows recomputed here with scipy only
  C  mock E1.5: analyze_e1_obstacles.main on obstacle-free E1.1 paths (many real collisions),
     penetration and length share recomputed with shapely
  D  defects must be refused before anything is written
  E  E1.1d: round-1 table recomputed from rounds.csv

The mock numbers have no scientific meaning.

    python Kontext/2026-12-19_autonome_forschung/reviews/e1_4_5_precheck_91.py
"""
import csv
import json
import pathlib
import shutil
import sys
import tempfile

import numpy as np
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'thesis_architecture'))
from research_2026_12 import analyze_e1_factorial as fac  # noqa: E402
from research_2026_12 import analyze_e1_obstacles as obs  # noqa: E402
from research_2026_12 import run_blind_extensions as ext  # noqa: E402
from research_2026_12 import run_blind_missions as rbm  # noqa: E402

RUNS = ROOT / 'Kontext/2026-12-19_autonome_forschung/runs'
E11, HREF = RUNS / 'e1_1_main_val', RUNS / 'e1_0_href_val'
# mock cell <- measured E1.1 cell
MOCK = {'lin@0': 'selfsup@0', 'lin+A25': 'selfsup+A25', 'dit630+A100': 'unet630+A25', 'unet630+A100': 'dit630+A25',
        'old500+A100': 'lin+A500', 'lin+T40': 'lawn', 'dit630+T40': 'igreedy', 'lin+U40': 'cgreedy',
        'dit630+U40': 'rw', 'lin+S60': 'lin+A100', 'dit630+S60': 'old500+A25'}
E15 = rbm.M1C + ('dit630@0', 'old500@0')


def rows_of(path):
    with path.open(newline='', encoding='utf-8') as fh:
        yield from csv.DictReader(fh)


def copy_rows(src, dst, rename):
    """Stream a CSV, keeping only the source cells and writing them under each mock name."""
    back = {}
    for new, old in rename.items():
        back.setdefault(old, []).append(new)
    with src.open(newline='', encoding='utf-8') as fh, dst.open('w', newline='', encoding='utf-8') as out:
        r = csv.DictReader(fh)
        w = csv.DictWriter(out, fieldnames=r.fieldnames)
        w.writeheader()
        for row in r:
            for new in back.get(row['method'], ()):
                w.writerow(dict(row, method=new))


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding='utf-8')


def unit_means(per_mission):
    """Seed mean per shape, then A and greek_upper_0 (identical densities) averaged into one unit."""
    shapes = {}
    for (s, _), v in per_mission.items():
        shapes.setdefault(s, []).append(v)
    assert len(shapes) == 25 and all(len(v) == 3 for v in shapes.values())
    m = {s: sum(v) / 3 for s, v in shapes.items()}
    m['A'] = (m['A'] + m.pop('greek_upper_0')) / 2
    return np.array(list(m.values()))


def holm(p):
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = run
    return out


def signed_rank_p(u):
    nz = u[u != 0]
    return float(wilcoxon(nz).pvalue) if len(nz) else 1.0


def check_b(tmp, man):
    run = tmp / 'e1_4_mock'
    (run / 'analysis').mkdir(parents=True)
    ident = json.loads(json.dumps(man['identity']))
    ident['config']['extension'] = ext.EXTENSION
    ident['code'] = rbm.fingerprint.build_identity({}, None, ext.code_files())['code']
    dump(run / 'manifest.json', dict(fingerprint='mock14', identity=ident))
    cfg = json.loads((E11 / 'analysis/analysis_config.json').read_text(encoding='utf-8'))
    dump(run / 'analysis/analysis_config.json', dict(cfg, fingerprint='mock14'))
    for f in ('missions.csv', 'horizons.csv'):
        copy_rows(E11 / 'analysis' / f, run / 'analysis' / f, MOCK)
    old_root = fac.base.RUNS_ROOT
    fac.base.RUNS_ROOT = RUNS
    try:
        assert fac.main(['--base', 'e1_1_main_val', '--ext', str(run), '--n_boot', '200']) == 0
    finally:
        fac.base.RUNS_ROOT = old_root
    got = list(rows_of(run / 'analysis/factorial/e14_primary.csv'))
    assert len(got) == 12

    # Independent recomputation from the raw E1.1 tables.
    val, last = {}, {}
    for r in rows_of(E11 / 'analysis/missions.csv'):
        k = r['kernel'], r['method'], r['shape'], int(r['seed'])
        val['RMDT90', k] = min(float(r['time90']), 60.0) if r['rec90'] == 'True' else 60.0
        last[k] = float(r['last_observed'])
    acc = {}
    for r in rows_of(E11 / 'analysis/horizons.csv'):
        if 1 <= float(r['D']) <= 60 and r['hellinger'] not in ('', 'nan'):
            acc.setdefault((r['kernel'], r['method'], r['shape'], int(r['seed'])), []).append(float(r['hellinger']))
    val.update({('H_mean', k): sum(v) / len(v) for k, v in acc.items()})
    src = lambda m: MOCK.get(m, m)  # noqa: E731
    dev = 0.0
    for endpoint in ('RMDT90', 'H_mean'):
        fam, ps, ps_obs = [r for r in got if r['endpoint'] == endpoint], [], []
        assert [(r['kernel'], r['net']) for r in fam] == [(k, n) for k in ('rbf', 'ak') for n in fac.NETS]
        for r in fam:
            k, n = r['kernel'], r['net']
            cells = [(1, f'{n}+A100'), (-1, 'lin+A100'), (-1, f'{n}@0'), (1, 'lin@0')]
            keys = [(s, i) for (e, (kk, m, s, i)) in val if e == endpoint and kk == k and m == src(cells[0][1])]
            d = {key: sum(sg * val[endpoint, (k, src(m), *key)] for sg, m in cells) for key in keys}
            u = unit_means(d)
            short = sum(last[(k, src(m), *key)] < 60 for _, m in cells for key in keys)
            ps_obs.append(signed_rank_p(u))
            ps.append(1.0 if endpoint == 'H_mean' and short else ps_obs[-1])
            dev = max(dev, abs(np.median(u) - float(r['median_diff'])))
            print(f'  B {endpoint:7s} {k:3s} {n:8s} short windows {short}  p from observed values {ps_obs[-1]:.3g}'
                  f'  registered p {ps[-1]:.3g}')
        dev = max(dev, np.max(np.abs(holm(np.array(ps)) - [float(r['p_holm']) for r in fam])),
                  np.max(np.abs(np.array(ps) - [float(r['p']) for r in fam])))
    print(f'B ok: 12 primary rows, max deviation {dev:.2g}')
    assert dev < 1e-9
    return run


def check_c(tmp, man):
    from shapely.geometry import LineString, Point
    import workspace_obstacles as wo
    run, ref = tmp / 'e1_5_mock', tmp / 'href_mock'
    (run / 'analysis').mkdir(parents=True)
    ident = json.loads(json.dumps(man['identity']))
    ident['config'].update(obstacles='dice6', w_obstacle=1000.0, extension=ext.EXTENSION)
    dump(run / 'manifest.json', dict(fingerprint='mock15', identity=ident))
    rman = json.loads((HREF / 'manifest.json').read_text(encoding='utf-8'))
    rman['identity']['config']['obstacles'] = 'dice6'
    dump(ref / 'manifest.json', rman)
    dump(ref / 'status.json', dict(complete=True))
    shutil.copy(HREF / 'h_ref.json', ref / 'h_ref.json')
    shutil.copy(HREF / 'surveys.csv', ref / 'surveys.csv')
    cfg = json.loads((E11 / 'analysis/analysis_config.json').read_text(encoding='utf-8'))
    dump(run / 'analysis/analysis_config.json', dict(cfg, fingerprint='mock15'))
    same = {m: m for m in E15}
    for f in ('missions.csv', 'horizons.csv'):
        copy_rows(E11 / 'analysis' / f, run / 'analysis' / f, same)
    copy_rows(E11 / 'rounds.csv', run / 'rounds.csv', same)
    n = 0
    for jp in (E11 / 'missions').rglob('*.json'):
        if json.loads(jp.read_text(encoding='utf-8'))['method'] in E15:
            dst = run / 'missions' / jp.relative_to(E11 / 'missions')
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(jp, dst)
            shutil.copy(jp.with_suffix('.npz'), dst.with_suffix('.npz'))
            n += 1
    assert n == 1200
    args = ['--run', 'e1_5_mock', '--href', 'href_mock', '--out_root', str(tmp)]
    assert obs.main(args) == 0
    obst = wo.make_obstacles('dice6')
    centers, radii, _ = wo.arrays(obst)
    dp = dl = 0.0
    rows = list(rows_of(run / 'analysis/obstacles/missions.csv'))
    hits = {}
    for i, r in enumerate(rows):
        hits.setdefault((r['kernel'], r['method']), {})[r['shape'], int(r['seed'])] = float(r['collision'] == 'True')
        if i % 6:
            continue
        name = f"s{r['seed']}__" + r['method'].replace('@', '_').replace('+', '_') + '.npz'
        with np.load(run / 'missions' / r['kernel'] / r['shape'] / name) as z:
            p = z['path_xy'].astype(float)
        line = LineString(p)
        pen = max(0.0, max(rad - line.distance(Point(c)) for c, rad in zip(centers, radii)))
        # Segment by segment: a self-crossing LineString would be noded by the overlay.
        inside = 0.0
        for c, rad in zip(centers, radii):
            disc = Point(c).buffer(rad, quad_segs=2048)
            near = np.linalg.norm((p[1:] + p[:-1]) / 2 - c, axis=1) < rad + np.linalg.norm(np.diff(p, axis=0), axis=1)
            inside += sum(LineString(p[j:j + 2]).intersection(disc).length for j in np.flatnonzero(near)
                          if (p[j] != p[j + 1]).any())
        dp = max(dp, abs(pen - float(r['pen_max'])))
        dl = max(dl, abs(inside / line.length - float(r['len_in_frac'])))
    table = {(r['kernel'], r['method']): r for r in rows_of(run / 'analysis/obstacles/by_method.csv')}
    dr = max(abs(unit_means(h).mean() - float(table[k]['collision_rate'])) for k, h in hits.items())
    print(f'C ok: {len(rows)} missions, {sum(sum(h.values()) for h in hits.values()):.0f} collide; 200 against '
          f'shapely: penetration {dp:.2g}, length share {dl:.2g}; collision rates {dr:.2g}')
    assert dp < 1e-9 and dl < 1e-5 and dr < 1e-12
    return run, args


def check_d(run14, run15, args15):
    def refused(call, out, label):
        shutil.rmtree(out)                     # temp copy only
        try:
            call()
        except ValueError as e:
            assert not out.exists(), f'{label}: output written'
            print(f'D ok: {label} -> {e}')
            return
        raise AssertionError(f'{label} was accepted')
    f = run14 / 'analysis/missions.csv'
    text = f.read_text(encoding='utf-8')
    f.write_text(text[:text.rstrip().rfind('\n') + 1], encoding='utf-8')
    fac.base.RUNS_ROOT = RUNS
    refused(lambda: fac.main(['--ext', str(run14), '--n_boot', '50']), run14 / 'analysis/factorial', 'E1.4 missing mission')
    f.write_text(text, encoding='utf-8')
    victim = next((run15 / 'missions').rglob('*.json'))
    victim.unlink()
    refused(lambda: obs.main(args15), run15 / 'analysis/obstacles', 'E1.5 missing raw mission')


def check_e():
    e, info = {}, {}
    for r in rows_of(E11 / 'analysis/rounds_info.csv'):
        if r['round'] in ('0', '0.0'):
            info[r['kernel'], r['method'], r['shape'], int(r['seed'])] = (float(r['info_gain']), float(r['info_gain_per_m']))
    for r in rows_of(E11 / 'rounds.csv'):
        if r['round'] == '0' and r['method'].split('@')[0].split('+')[0] in rbm.NETS:
            k = r['kernel'], r['method'], r['shape'], int(r['seed'])
            e[k] = dict(zip(('log_E_plan', 'hellinger', 'realized_len', 'info_gain', 'info_gain_per_m'),
                            (np.log(float(r['E_ref_best'])), float(r['hellinger']), float(r['realized_len']), *info[k])))
    dev = n = 0
    for r in rows_of(E11 / 'analysis/stats/round1_refinement.csv'):
        d = {(s, i): v[r['outcome']] - e[k, f"{r['net']}@0", s, i][r['outcome']]
             for (k, m, s, i), v in e.items() if k == r['kernel'] and m == f"{r['net']}+A25"}
        u = unit_means(d)
        dev = max(dev, abs(np.median(u) - float(r['median_diff'])), abs(signed_rank_p(u) - float(r['p'])))
        assert int((u < 0).sum()) == int(r['n_refined_lower'])
        n += 1
    print(f'E ok: {n} round-1 rows, max deviation {dev:.2g}')
    assert n == 40 and dev < 1e-9


def main():
    man = json.loads((E11 / 'manifest.json').read_text(encoding='utf-8'))
    now = rbm.fingerprint.build_identity({}, rbm.checkpoint_files(), ext.code_files())
    changed = [k for k, v in man['identity']['code'].items() if now['code'].get(k) != v]
    assert not changed and now['checkpoints'] == man['identity']['checkpoints'], changed
    print(f"A ok: {len(man['identity']['code'])} shared files and 4 checkpoints unchanged since E1.1; "
          f"additional: {sorted(set(now['code']) - set(man['identity']['code']))}")
    check_e()
    with tempfile.TemporaryDirectory(prefix='precheck91_') as t:
        tmp = pathlib.Path(t)
        run14 = check_b(tmp, man)
        run15, args15 = check_c(tmp, man)
        check_d(run14, run15, args15)


if __name__ == '__main__':
    main()
