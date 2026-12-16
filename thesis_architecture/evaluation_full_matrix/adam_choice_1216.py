"""Paired selection experiment on frozen active-sensing rounds, with cached U-Net starts."""
import csv
from pathlib import Path
import sqlite3
import sys
import time
from types import SimpleNamespace
import numpy as np

INPUT = Path('adam_choice_1216.db')


def read(path):
    return sqlite3.connect(f'file:{path}?immutable=1', uri=True)


def prepare(root):
    """Copy only the required rounds and cached initial control points into a portable input."""
    if INPUT.exists():
        raise FileExistsError(INPUT)
    out = sqlite3.connect(INPUT)
    out.execute('CREATE TABLE inputs (shape,variant,round,seed,start_x,start_y,phi,prev,truth,cps,t_init,PRIMARY KEY(shape,variant,round))')
    for src in ('groups_active__lintsvec', 'stress_active__lintsvec'):
        db = read(root / f'tasks_{src}.db')
        if src.startswith('groups'):
            out.execute('CREATE TABLE meta (key,value)')
            out.executemany('INSERT INTO meta VALUES (?,?)', db.execute('SELECT key,value FROM meta'))
        cache = {}
        for shard in sorted((root / src).glob('out*.db')):
            for tid, cps, seconds in read(shard).execute("SELECT task_id,cps,t_init FROM inits WHERE init='unet630'"):
                assert tid not in cache
                cache[tid] = (cps, seconds)
        for tid, *row in db.execute("""SELECT task_id, shape, variant, round, seed, start_x, start_y,
                phi, prev, truth FROM tasks JOIN truths USING(shape)
                WHERE kernel='ak' AND round IN (1,4) AND variant IN (0,1)"""):
            if row[0].split('_')[1] in ('letters', 'islands', 'cracks'):
                out.execute('INSERT INTO inputs VALUES (?,?,?,?,?,?,?,?,?,?,?)', (*row, *cache[tid]))
    assert out.execute('SELECT count(*) FROM inputs').fetchone()[0] == 216
    out.commit()
    out.close()


def run(smoke):
    begin = time.monotonic()
    import torch
    from round_target_study import Study
    db = read(INPUT)
    device = 'cpu' if smoke else 'cuda'
    study = Study(dict(db.execute('SELECT * FROM meta')), SimpleNamespace(device=device, seg_budget=None))
    db.row_factory = sqlite3.Row
    tasks = list(db.execute('SELECT * FROM inputs ORDER BY shape,variant,round'))
    rng = np.random.default_rng(1216)
    rng.shuffle(tasks)
    solver = study.ctx.bs_adam.solver
    print('Device:', device, 'Adam beta:', study.rec.ADAM_BETA, 'lr:', solver.lr, flush=True)

    def now():
        study.sync()
        return time.perf_counter()

    def compare(row, steps, seed):
        truth = np.frombuffer(row['truth'], np.float32).reshape(96, 96).copy()
        tc = study.task_context(row, truth)
        raw = torch.tensor(np.frombuffer(row['cps'], np.float32).reshape(8, -1, 2).copy(), device=device)
        assert raw.shape[1] == study.ctx.B32.shape[1]
        raw[:, 0] = tc.start
        start_xy = tc.start.detach().cpu().numpy()
        def score(cp):
            dense = torch.einsum('pi,cid->cpd', study.ctx.B32, cp)
            return study.weighted(tc.coeffs(dense, study.ctx.ee.k_idx), tc.phi_k10)

        local = np.random.default_rng(seed)
        random_id = int(local.integers(8))
        records = []
        for arm in local.permutation(['A', 'B', 'C']):
            t = now()
            if arm == 'C':
                initial = raw
            else:
                index = random_id if arm == 'A' else int(score(raw).argmin())
                initial = raw[index:index+1]
            final = solver.run(initial, tc.phi_k10, steps, record=False, start=start_xy)['final']
            if arm == 'C':
                index = int(score(final).argmin())
                final = final[index:index+1]
            elapsed = now() - t
            # Ground truth and execution metrics enter only after selection and timing.
            ev = study.evaluate(final[:, None], torch.tensor([0]), tc)
            metrics = {k:float(ev[k][0, 0]) for k in ('E_plan','E_exec','E_truth','seg_len')}
            assert all(np.isfinite(list(metrics.values())))
            records.append(dict(shape=row['shape'], variant=row['variant'], cycle=row['round']+1,
                                seed=row['seed'], arm=arm, steps=steps, candidate=index,
                                E_initial=float(score(raw)[index]), seconds=elapsed,
                                cached_init_s=row['t_init'], **metrics))
        a,b,c = sorted(records, key=lambda x:x['arm'])
        assert b['E_initial'] <= a['E_initial'] + 1e-6
        if a['candidate'] == b['candidate']:
            assert np.isclose(a['E_plan'], b['E_plan'], rtol=1e-4)
        return a,b,c

    with torch.no_grad():
        compare(tasks[0], 3, 0)
        output = Path(sys.argv[1])
        with output.open('x', newline='') as stream:
            for j,row in enumerate(tasks[:3] if smoke else tasks):
                if time.monotonic()-begin > 27*60:
                    break
                records = compare(row, 2 if smoke else 500, j+121600)
                if not j:
                    writer = csv.DictWriter(stream, fieldnames=records[0])
                    writer.writeheader()
                writer.writerows(records)
                stream.flush()
                print(f'Completed {j+1}/{len(tasks)} after {time.monotonic()-begin:.1f}s', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--prepare':
        prepare(Path(sys.argv[2]))
    else:
        run('--smoke' in sys.argv)
