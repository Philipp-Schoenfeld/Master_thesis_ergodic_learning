#!/bin/bash
# Local post-processing of run_job_svgd_inference.bash (CPU, no cluster command), after pulling
#   plots/exploration_comparison_{showcase25,stress}_L40_isvgd/  results/stress_test_L40_isvgd/
#   results/svgd_inference_timing/  results/svgd_inference_calibration/
#
# 1. copies of the original known-target mission DBs (the originals stay untouched) get the
#    *_isvgd runs merged in (add-only), then tables + the summary figures for all 15 methods:
#      plots/exploration_comparison_<NAME>_L40_with_isvgd/extended/{metrics_all.csv,...,summary/}
# 2. convergence / timing analysis: results/svgd_inference_eval/
#
#   PYTHON=python bash finalize_svgd_inference.bash
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
ALL=rw,lawn,gpgoal,linray,tsp,tsp_fill,cgreedy,smc,linadam_full,lintsvec,lintsvec_full,unet630,unet630_isvgd,dit630,dit630_isvgd

for CFG in "showcase25 7 stress_shapes/showcase_25.db" "stress 2 stress_shapes/stress_shapes.db"; do
  set -- ${CFG}
  NAME=$1; NVAR=$2; TRUTH=$3
  SRC=plots/exploration_comparison_${NAME}_L40/exploration_comparison_${NAME}_L40.db
  NEW=plots/exploration_comparison_${NAME}_L40_isvgd/exploration_comparison_${NAME}_L40_isvgd.db
  OUT=plots/exploration_comparison_${NAME}_L40_with_isvgd
  DB=${OUT}/exploration_comparison_${NAME}_L40_with_isvgd.db
  [ -f "${NEW}" ] || { echo "missing ${NEW}"; exit 1; }
  mkdir -p ${OUT}
  if [ ! -f "${DB}" ]; then     # consistent copy of a WAL database (read-only source)
    ${PY} -c "import sqlite3,sys; s=sqlite3.connect(f'file:{sys.argv[1]}?mode=ro', uri=True); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" ${SRC} ${DB}
  fi
  ${PY} run_exploration_comparison.py --db ${DB} --merge_from ${NEW} --out_dir ${OUT} \
      --truth_db ${TRUTH} --split stress --methods ${ALL} --kernels rbf --n_variants ${NVAR} --no_plots \
      --condition ground_truth --seg_budget 4.0 --walk_len 4.0 --tsp_source phi --gp_goal_source phi \
      --n_iters 25 --n_init 2 --device cpu
done

${PY} plot_exploration_summary.py --known_target --dir plots/exploration_comparison_showcase25_L40_with_isvgd/extended \
    --db plots/exploration_comparison_showcase25_L40_with_isvgd/exploration_comparison_showcase25_L40_with_isvgd.db \
    --title '2D, known target: 25 stress shapes selected for the largest network advantage (× 7 variants), incl. SVGD during inference'
${PY} plot_exploration_summary.py --known_target --dir plots/exploration_comparison_stress_L40_with_isvgd/extended \
    --db plots/exploration_comparison_stress_L40_with_isvgd/exploration_comparison_stress_L40_with_isvgd.db \
    --title '2D, known target: all 126 stress shapes (× 2 variants), incl. SVGD during inference'
${PY} plot_svgd_inference.py
