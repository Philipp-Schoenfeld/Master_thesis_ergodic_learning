"""Fill the per-mission cache of a running `analyze_e1.py` call from the other end.

`analyze_e1.py` walks the missions in sorted order and reuses valid cache entries. This helper walks
them in reverse order with the same `analyze_mission` and the same settings key, writes only cache
files (atomically, never tables), and stops at the first mission that is already cached, i.e. where
it meets the main process. Both processes share the work, and only the main process writes results.

    python research_2026_12/prefill_e1_cache.py --run e1_6_conf --threads 2
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import torch

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import analyze_e1 as e1                # noqa: E402
from research_2026_12 import run_blind_missions as rbm       # noqa: E402

# Keys of the configuration that define the settings key (analyze_e1.main adds the other two after it).
_EXTRA_KEYS = ('settings_key', 'href')


def prefill(run_dir: pathlib.Path, limit: int = 0) -> int:
    run_dir = pathlib.Path(run_dir)
    stored = json.loads((run_dir / 'analysis' / 'analysis_config.json').read_text(encoding='utf-8'))
    cfg = {k: v for k, v in stored.items() if k not in _EXTRA_KEYS}
    skey = e1.settings_key(cfg)
    if skey != stored['settings_key']:
        raise SystemExit('analysis_config.json does not reproduce its own settings key')
    href = json.loads(pathlib.Path(stored['href']).read_text(encoding='utf-8'))
    pc = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))['identity']['config']
    shapes = dict(rbm.load_shape_set(pc['shape_set'], None, pc['sensor']['truth_res']))
    truth, n, t0 = {}, 0, time.perf_counter()
    missions = run_dir / 'missions'
    for jp in sorted(missions.rglob('*.json'), reverse=True):
        if '.tmp' in jp.name:
            continue
        cp = run_dir / 'analysis' / 'cache' / jp.relative_to(missions)
        if cp.is_file() and n == 0:            # entries of an earlier helper call
            continue
        if cp.is_file() or (limit and n >= limit):
            break
        s = json.loads(jp.read_text(encoding='utf-8'))
        if s['shape'] not in truth:
            truth = {s['shape']: rbm.truth_on_grid(shapes[s['shape']])}
        npz = jp.with_suffix('.npz')
        st = npz.stat()
        res = e1.analyze_mission(npz, jp, truth[s['shape']], href[s['kernel']][s['shape']], cfg, 'cpu')
        res['tag'] = f'{skey}:{st.st_size}:{int(st.st_mtime)}'
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_name(cp.name + '.prefill')
        tmp.write_text(json.dumps(res), encoding='utf-8')
        if cp.is_file():                       # the main process was faster; keep its entry
            tmp.unlink()
            break
        os.replace(tmp, cp)
        n += 1
        if n % 20 == 0:
            print(f'[prefill] {n} missions in {time.perf_counter() - t0:.0f} s, last {cp.name}', flush=True)
    print(f'[prefill] done: {n} missions in {time.perf_counter() - t0:.0f} s', flush=True)
    return n


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Fill the analyze_e1 mission cache in reverse order.')
    p.add_argument('--run', required=True)
    p.add_argument('--out_root', default=str(rbm.DEFAULT_OUT_ROOT))
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--limit', type=int, default=0, help='Stop after N missions (smoke test).')
    a = p.parse_args(argv)
    torch.set_num_threads(max(1, a.threads))
    prefill(pathlib.Path(a.out_root) / a.run, a.limit)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
