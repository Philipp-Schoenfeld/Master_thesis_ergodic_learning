"""One-off cross-check: eval_w8.evaluate_shape with the frozen dit630 model vs stored stage A rows.

Run from thesis_architecture/ on the CPU:
    python ../Kontext/2026-12-19_autonome_forschung/w8/check_eval_vs_stageA.py
"""
import csv
import pathlib
import sys

THESIS = pathlib.Path(__file__).resolve().parents[3] / 'thesis_architecture'
sys.path.insert(0, str(THESIS))

import torch  # noqa: E402

from research_2026_12.w8 import eval_w8  # noqa: E402
from model_registry import load_2d_planner  # noqa: E402

N = 3
stage = {r['shape']: r for r in csv.DictReader(open(
    THESIS / 'evaluation_full_matrix/stageA_model_probes/results/stageA_dev.csv', encoding='utf-8'))
    if r['model'] == 'dit630' and r['config'] == 'euler16_cfg2' and r['set'] == 'dev'}
model = load_2d_planner('dit630', steps=16, device='cpu').model.eval()
targets = eval_w8.prepare_targets(eval_w8.load_shapes('VAL', N), 'cpu')
basis = eval_w8.sa.bspline_basis(25, 128, 5)
for t in targets:
    row = eval_w8.evaluate_shape(model, t, basis, torch.as_tensor(basis), 'cpu', 'full',
                                 dict(refine=200, early=25))
    s = stage[t[0]]
    print(f"{t[0]:16s} raw_best {row['raw_e_arc_best']:.4f} (stageA {float(s['raw_e_arc_best']):.4f})  "
          f"raw_median {row['raw_e_arc_median']:.4f} (stageA mean {float(s['raw_e_arc_mean']):.4f})  "
          f"q200 {row['q_e_arc_it200']:.4f}  bom16 {row['bom16_e_arc_it200']:.4f} "
          f"(stageA p2m16 {float(s['p2m16_e_arc_it200']):.4f})  p1(E_param sel) stageA {float(s['p1_e_arc_it200']):.4f}")
