"""Run a script with an upper limit on the memory that PyTorch reserves on the GPU.

    python gpu_memory_cap.py --gib 2.5 thesis_architecture/research_2026_12/run_blind_sensitivities.py missions ...

Why: with the Attentive Kernel every number of observations gives new matrix sizes, so PyTorch's caching
allocator keeps reserving blocks until the 8 GiB card is full. Windows charges this cache to the commit limit
(RAM + page file): the S3 run of 28.12.2026 held 10.5 GiB and left 0.2 GiB for the rest of the system. When the
limit is reached, PyTorch releases unused cached blocks and retries, so results do not change. A computation
that really needs more than the limit still fails with torch.cuda.OutOfMemoryError.

The target script and its arguments stay as they are. It keeps its own fingerprint, because this wrapper is not
part of the scientific code.
"""
from __future__ import annotations

import argparse
import atexit
import pathlib
import runpy
import sys


def parse(argv):
    p = argparse.ArgumentParser(description='Run a script with a limit on PyTorch GPU memory.')
    p.add_argument('--gib', type=float, required=True, help='Limit for memory reserved by PyTorch, in GiB.')
    p.add_argument('script', help='Python script to run as __main__.')
    p.add_argument('args', nargs=argparse.REMAINDER, help='Arguments of the script, passed on unchanged.')
    a = p.parse_args(argv)
    if not a.gib > 0:
        p.error('--gib must be positive')
    return a


def apply_cap(gib: float) -> float:
    """Set the limit on GPU 0 and return the fraction used."""
    import torch
    fraction = min(1.0, gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    atexit.register(lambda: print(
        f'[gpu cap] limit {gib:.2f} GiB, peak reserved {torch.cuda.max_memory_reserved(0) / 2 ** 30:.2f} GiB, '
        f'peak allocated {torch.cuda.max_memory_allocated(0) / 2 ** 30:.2f} GiB', flush=True))
    return fraction


def main(argv=None) -> None:
    a = parse(argv)
    script = pathlib.Path(a.script).resolve(strict=True)
    apply_cap(a.gib)
    sys.argv = [a.script, *a.args]
    sys.path[0] = str(script.parent)   # as in a direct start of the script
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
