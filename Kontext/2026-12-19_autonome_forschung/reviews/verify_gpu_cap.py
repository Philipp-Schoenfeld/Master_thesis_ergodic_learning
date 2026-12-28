"""Compare missions of two run directories array by array (NumPy only, read-only).

    .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/verify_gpu_cap.py REFERENCE_RUN CAPPED_RUN

Every mission in CAPPED_RUN/missions must exist in REFERENCE_RUN/missions. Arrays that hold measured times are
listed and skipped. Exit code 0 only if all other arrays are bit-identical.
"""
import pathlib
import sys

import numpy as np

ref, new = (pathlib.Path(p) / 'missions' for p in sys.argv[1:3])
files = sorted(new.rglob('*.npz'))
bad, skipped, compared = 0, set(), 0
for f in files:
    with np.load(ref / f.relative_to(new), allow_pickle=False) as a, np.load(f, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            print('different keys', f.name, set(a.files) ^ set(b.files)); bad += 1
            continue
        for k in a.files:
            if k in ('t_plan', 't_belief', 't_round'):
                skipped.add(k)
                continue
            compared += 1
            if a[k].shape != b[k].shape or a[k].tobytes() != b[k].tobytes():
                d = np.nanmax(np.abs(a[k] - b[k])) if a[k].shape == b[k].shape and a[k].dtype.kind == 'f' else 'n/a'
                print('DIFFERENT', f.relative_to(new), k, a[k].shape, b[k].shape, 'max', d); bad += 1
print(f'{len(files)} missions, {compared} arrays compared, {bad} different, skipped {sorted(skipped)}')
raise SystemExit(0 if files and not bad else 1)
