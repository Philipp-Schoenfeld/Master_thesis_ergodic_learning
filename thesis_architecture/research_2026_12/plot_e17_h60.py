"""E1.7 figure: median H(60) per stress family, kernel and method (reviews/e1_7_amendment_review_r1.md, item 4.4).

The registered figure fig_e17_stress_ood.png shows RMDT90, which is only descriptive under the amended
rule of decisions.md 31.12.2026 06:30. This one shows H(60), the endpoint that carries the inference.
It reads e17_by_family.csv and changes no table. Hollow markers: at least one mission of that group
ended before D = 60 and is missing from the median.

Run from the repository root:
    .venv/Scripts/python.exe thesis_architecture/research_2026_12/plot_e17_h60.py \
        --e17 Kontext/2026-12-19_autonome_forschung/e1_sens/e17_stress \
        --out Kontext/2026-12-19_autonome_forschung/e1_sens/e17_stress/amended/fig_e17a_h60_by_family.png
"""
from __future__ import annotations

import argparse
import csv
import math
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from research_2026_12 import analyze_e1_sensitivities as aes  # noqa: E402

plt = aes.plt
KERNELS = ('rbf', 'ak')
MARKERS = {'igreedy': 'D', 'lawn': 's', 'lin+A100': '^', 'dit630@0': 'o', 'old500@0': 'v',
           'dit630+A25': 'o', 'old500+A25': 'v', 'unet630+A25': 'P'}


def load_medians(path: pathlib.Path) -> dict[tuple[str, str, str], tuple[float, bool]]:
    """(kernel, family, method) -> (median H(60), all missions finite); refuses an incomplete panel."""
    out = {}
    with path.open(encoding='utf-8', newline='') as fh:
        for r in csv.DictReader(fh):
            key = r['kernel'], r['family'], r['method']
            if key in out:
                raise ValueError(f'duplicate row {key}')
            val = float(r['median_H_60'])
            n_fin, n_mis = int(r['n_H_60_finite']), int(r['n_missions'])
            if n_mis <= 0 or not (0 <= n_fin <= n_mis):
                raise ValueError(f'invalid mission counts for {key}: n_H_60_finite={n_fin}, n_missions={n_mis}')
            if (n_fin > 0 and not math.isfinite(val)) or (n_fin == 0 and not math.isnan(val)):
                raise ValueError(f'inconsistent median_H_60={val!r} for n_H_60_finite={n_fin} in {key}')
            out[key] = val, n_fin == n_mis
    expected = {(k, f, m) for k in KERNELS for f in aes.STRESS_FAMILIES for m in MARKERS}
    if set(out) != expected:
        raise ValueError(f'panel does not match: {sorted(set(out) ^ expected)[:5]}')
    return out


def plot(medians: dict, out_path: pathlib.Path) -> None:
    fams = aes.STRESS_FAMILIES
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), facecolor='white', sharey=True)
    for ax, k in zip(axes, KERNELS):
        aes._style_axis(ax)
        for j in range(1, len(fams)):
            ax.axvline(j - 0.5, color='#cccccc', lw=0.6)
        for i, (m, marker) in enumerate(MARKERS.items()):
            color = aes.PLOT_COLORS[m]
            for j, f in enumerate(fams):
                value, complete = medians[k, f, m]
                if not math.isfinite(value):
                    continue
                ax.plot(j + 0.09 * (i - (len(MARKERS) - 1) / 2), value, marker, ms=6.5, color=color, mew=1.3,
                        mfc=color if complete else 'white')
        ax.set_xticks(range(len(fams)), fams, rotation=20, ha='right')
        ax.set_xlim(-0.5, len(fams) - 0.5)
        ax.set_ylim(bottom=0)
        ax.set_title(f'{k.upper()} kernel', color='#1A1A2E', fontsize=11)
    axes[0].set_ylabel('Median Hellinger distance to truth at D = 60', color='#1A1A2E', fontsize=9.5)
    # Proxy handles stay filled even if the first family has hollow markers.
    handles = [plt.Line2D([], [], ls='', marker=mk, ms=6.5, color=aes.PLOT_COLORS[m], label=m)
               for m, mk in MARKERS.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.045),
               ncol=len(MARKERS), frameon=False, fontsize=9)
    fig.text(0.5, 0.01, 'Hollow marker: at least one mission ended before D = 60 (excluded from median).',
             ha='center', va='bottom', fontsize=8, color='#555555')
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor='white')
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--e17', type=pathlib.Path, required=True, help='output directory of the registered e17 analysis')
    p.add_argument('--out', type=pathlib.Path, required=True, help='PNG path')
    a = p.parse_args(argv)
    plot(load_medians(a.e17 / 'e17_by_family.csv'), a.out)
    print(f'wrote {a.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
