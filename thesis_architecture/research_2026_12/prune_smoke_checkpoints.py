"""Delete the *.pt files of our own W8 smoke runs (<= 50 updates) and of old pytest temp folders (#145).

Manifests, logs, summaries and CSVs stay. Without --apply only the report is written.

    python research_2026_12/prune_smoke_checkpoints.py            # dry run
    python research_2026_12/prune_smoke_checkpoints.py --apply    # only after the W8 axis chain finished
"""
import argparse
import csv
import re
import shutil
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / 'Kontext/2026-12-19_autonome_forschung/runs'
MAX_STEP = 50
TIMING = r'time_e26_steps_clean|time_end_to_end|run_particle_sensitivity'


def allowed_root(name):
    return name in ('w8_smoke', 'w8_gpusmoke') or name.startswith('pytest_tmp')


def collect(runs, min_age_h=1.0, now=None):
    """[(path, bytes, root name)] of deletable files; raises if a smoke folder holds a longer run."""
    now = time.time() if now is None else now
    runs = Path(runs).resolve()
    found = []
    for root in sorted(p for p in runs.iterdir() if p.is_dir() and allowed_root(p.name)):
        if root.is_symlink() or root.resolve().parent != runs:
            continue
        for f in sorted(root.rglob('*.pt')):   # unreadable folders are skipped by rglob
            if f.is_symlink() or not f.resolve().is_relative_to(root):
                continue
            step = re.fullmatch(r'u(\d+)', f.stem)
            if root.name.startswith('w8_') and step and int(step[1]) > MAX_STEP:
                raise ValueError(f'{f} is not a smoke snapshot')
            st = f.stat()
            if now - st.st_mtime >= min_age_h * 3600:
                found.append((f, st.st_size, root.name))
    return found


def chain_finished(runs):
    """The axis chain skips a finished smoke only while its snapshot exists, so it must have ended with 0."""
    p = Path(runs) / 'logs/w8_axis_chain.log.exitcode'
    return p.exists() and p.read_text(encoding='utf-8-sig').strip() == '0'


def timing_running():
    cmd = ("@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" -ErrorAction Stop | "
           f"Where-Object {{ $_.CommandLine -match '{TIMING}' }}).Count")
    r = subprocess.run(['powershell', '-NoProfile', '-Command', cmd], capture_output=True, text=True)
    return r.returncode != 0 or r.stdout.strip() != '0'   # a failed query counts as running


def tracked(runs):
    r = subprocess.run(['git', 'ls-files', '-z', '--', str(runs)], cwd=REPO, capture_output=True,
                       text=True, encoding='utf-8', check=True)
    return {(REPO / p).resolve() for p in r.stdout.split('\0') if p}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--apply', action='store_true', help='delete the listed files')
    ap.add_argument('--report', type=Path, default=RUNS / 'logs/prune_145_report.csv')
    args = ap.parse_args(argv)
    files = collect(RUNS)
    if tracked(RUNS) & {f.resolve() for f, _, _ in files}:
        raise SystemExit('refusing: a listed file is tracked by git')
    if args.apply and not chain_finished(RUNS):
        raise SystemExit('refusing: the W8 axis chain has not finished with exit code 0')
    if args.apply and timing_running():
        raise SystemExit('refusing: a timing run is active')
    before = shutil.disk_usage(REPO).free
    with open(args.report, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['path', 'bytes', 'action'])
        for f, size, _ in files:
            action = 'listed'
            if args.apply:
                try:
                    f.unlink()
                    action = 'deleted'
                except OSError as e:
                    action = f'failed: {e.strerror}'
            w.writerow([f.relative_to(REPO).as_posix(), size, action])
    for name in sorted({r for _, _, r in files}):
        sizes = [s for _, s, r in files if r == name]
        print(f'{name}: {len(sizes)} files, {sum(sizes) / 2**30:.2f} GiB')
    print(f'total {len(files)} files, {sum(s for _, s, _ in files) / 2**30:.2f} GiB, apply={args.apply}')
    print(f'free on C: {before / 2**30:.2f} -> {shutil.disk_usage(REPO).free / 2**30:.2f} GiB')


if __name__ == '__main__':
    main()
