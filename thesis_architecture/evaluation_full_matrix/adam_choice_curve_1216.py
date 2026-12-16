"""Paired selection curves over Adam-SVGD iterations on frozen active-sensing rounds."""
import csv
from pathlib import Path
import sqlite3
import sys
import time
from types import SimpleNamespace
import numpy as np

INPUT = Path('adam_choice_1216.db')
CHECKPOINTS = [0, 5, 10, 25, 50, 100, 150, 250, 350, 500]


def read(path):
    return sqlite3.connect(f'file:{path}?immutable=1', uri=True)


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
    ck_list = [0, 1, 2] if smoke else CHECKPOINTS
    steps = ck_list[-1]
    ck_t = torch.tensor(ck_list, dtype=torch.long)
    print('Device:', device, 'Checkpoints:', ck_list, flush=True)

    def compare(row, seed):
        truth = np.frombuffer(row['truth'], np.float32).reshape(96, 96).copy()
        tc = study.task_context(row, truth)
        raw = torch.tensor(np.frombuffer(row['cps'], np.float32).reshape(8, -1, 2).copy(), device=device)
        raw[:, 0] = tc.start
        start_xy = tc.start.detach().cpu().numpy()

        def score(cp):
            dense = torch.einsum('pi,cid->cpd', study.ctx.B32, cp)
            return study.weighted(tc.coeffs(dense, study.ctx.ee.k_idx), tc.phi_k10)

        local = np.random.default_rng(seed)
        random_id = int(local.integers(8))
        best_init_id = int(score(raw).argmin())
        records = []
        for arm in ('A', 'B', 'C'):
            if arm == 'C':
                initial = raw
            else:
                index = random_id if arm == 'A' else best_init_id
                initial = raw[index:index + 1]
            out = solver.run(initial, tc.phi_k10, steps, record=True, start=start_xy)
            log = out['log'].permute(1, 0, 2, 3)  # (C, steps+1, nxi, 2)
            ev = study.evaluate(log, ck_t, tc)
            for j, it in enumerate(ck_list):
                sel = int(np.argmin(ev['E_plan'][j])) if arm == 'C' else 0
                records.append(dict(
                    shape=row['shape'], variant=row['variant'], cycle=row['round'] + 1,
                    seed=row['seed'], arm=arm, iter=it,
                    E_plan=float(ev['E_plan'][j, sel]),
                    E_exec=float(ev['E_exec'][j, sel]),
                    E_truth=float(ev['E_truth'][j, sel]),
                    seg_len=float(ev['seg_len'][j, sel]),
                ))
        return records

    with torch.no_grad():
        output = Path(sys.argv[1])
        with output.open('x', newline='') as stream:
            writer = None
            for j, row in enumerate(tasks[:2] if smoke else tasks):
                if time.monotonic() - begin > 27 * 60:
                    break
                records = compare(row, j + 121600)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
                    writer.writeheader()
                writer.writerows(records)
                stream.flush()
                if (j + 1) % 10 == 0 or smoke or j == len(tasks) - 1:
                    print(f'Completed {j + 1}/{len(tasks)} after {time.monotonic() - begin:.1f}s', flush=True)


if __name__ == '__main__':
    run('--smoke' in sys.argv)
