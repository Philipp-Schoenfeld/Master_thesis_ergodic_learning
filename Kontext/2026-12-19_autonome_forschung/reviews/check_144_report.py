"""Author self-check of the condensed final report (#144): links, scripts, output paths and numbers.

A number counts as traced if the previous reviewed long version (git) or the rounded values of
rq1_combined/*.csv contain it. Everything else is printed for manual checking. This is no review.

  .venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/check_144_report.py
"""
import csv
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
REPORT = ROOT / '99_abschlussbericht.md'
OLD = '385829e86:Kontext/2026-12-19_autonome_forschung/99_abschlussbericht.md'
NUM = re.compile(r'(?<![\w.])\d+(?:,\d+)?')


def numbers(text):
    return set(NUM.findall(re.sub(r'(?<=\d)[ \u00a0](?=\d{3}\b)', '', text)))


def main():
    new = REPORT.read_text(encoding='utf-8')
    old = subprocess.run(['git', 'show', OLD], cwd=REPO, capture_output=True, check=True).stdout.decode('utf-8')
    links = re.findall(r'\]\((?!https?:)([^)#]+)\)', new)
    print('broken links:', [x for x in links if not (ROOT / x).exists()], 'of', len(links))
    src = REPO / 'thesis_architecture' / 'research_2026_12'
    scripts = set(re.findall(r'`((?:rq3/)?\w+\.py)', new))
    print('missing scripts:', [s for s in sorted(scripts) if not (src / s).exists()], 'of', len(scripts))
    table = new.split('## 12 ')[1]
    outs = {o for o in re.findall(r'`([\w/{},*]+/)`', table) if o != 'thesis_architecture/research_2026_12/'}
    flat = {f'{o[:o.index("{")]}{part}/' for o in outs if '{' in o for part in o[o.index('{') + 1:o.index('}')].split(',')}
    flat |= {o for o in outs if '{' not in o}
    print('missing outputs:', [o for o in sorted(flat) if not list(ROOT.glob(o.rstrip('/')))], 'of', len(flat))
    known = numbers(old)
    for p in (ROOT / 'rq1_combined').glob('*.csv'):
        for row in csv.DictReader(p.open(encoding='utf-8')):
            for v in row.values():
                try:
                    x = abs(float(v))
                except (TypeError, ValueError):
                    continue
                known |= {f'{x:.{d}f}'.replace('.', ',') for d in range(4)}
    for line in new.splitlines():
        miss = sorted(numbers(re.sub(r'\]\([^)]*\)|https?:\S+', '', line)) - known)
        if miss:
            print(miss, '|', line[:150])


if __name__ == '__main__':
    main()
