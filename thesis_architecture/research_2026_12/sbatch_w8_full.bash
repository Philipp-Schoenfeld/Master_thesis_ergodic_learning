#!/bin/bash
# W8.3b full-budget runs as a SLURM array (cluster OPTION for the user; agents never submit it).
# One array task = one (candidate, seed) line of the task table written by
#   python -m research_2026_12.w8_full_budget table --verify_screen --out research_2026_12/w8_full_table.tsv
# Each task trains 119 880 updates (resumable; seed 42 continues a synced, fingerprint-compatible
# screening run) and then evaluates the final snapshot on VAL (ema0.9999, raw, ema0.999; full
# protocol) plus the reduced learning curve over all raw snapshots.
#
# Submit (from ~/Master_thesis/thesis_architecture, N = number of table lines minus header - 1):
#   sbatch --array=0-N%3 research_2026_12/sbatch_w8_full.bash research_2026_12/w8_full_table.tsv
# %3 keeps at most 3 GPUs busy (student limit, no scavenger QOS without agreement).
# A task stopped by the 3-day limit exits after saving (SIGTERM handler in the trainer);
# resubmitting the same array index resumes it.
#
# Local dry run (prints the commands, runs nothing):
#   DRY_RUN=1 SLURM_ARRAY_TASK_ID=0 bash research_2026_12/sbatch_w8_full.bash <table>
#SBATCH -J w8_full
#SBATCH -t 3-00:00:00
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH -C "vram11gb|vram12gb|vram24gb|vram32gb|vram48gb"
#SBATCH --signal=SIGTERM@120
#SBATCH -o w8_full-%A_%a.out
#SBATCH -e w8_full-%A_%a.err

set -u
TABLE="${1:?usage: sbatch --array=0-N%3 sbatch_w8_full.bash <task table tsv>}"
TASK="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID not set (run via sbatch --array or set it for a dry run)}"
DRY="${DRY_RUN:-0}"
# Training wall-clock budget per invocation in minutes: below the 3-day limit so the final
# checkpoint and the evaluation still fit (override with MAX_MINUTES for tests).
MAX_MINUTES="${MAX_MINUTES:-4080}"

if [ "$DRY" != "1" ]; then
  cd ~/Master_thesis/thesis_architecture || exit 1
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate thesis || exit 1
fi
[ -f "$TABLE" ] || { echo "task table $TABLE not found"; exit 2; }

LINE=$(awk -F'\t' -v t="$TASK" 'NR > 1 && $1 == t' "$TABLE")
[ -n "$LINE" ] || { echo "no task $TASK in $TABLE"; exit 2; }
IFS=$'\t' read -r IDX CAND REF SEED RUN <<< "$LINE"

KONTEXT=../Kontext/2026-12-19_autonome_forschung
# The planner encodes a winning rescue in the run name for every seed, including fresh restarts.
case "$RUN" in
  "$CAND-s$SEED-lr3e-5"|"$CAND-s$SEED-lr3e-5-full") MODULE=w8_rescue; ROOT=w8_rescue ;;
  "$CAND-s$SEED"|"$CAND-s$SEED-full") MODULE=w8.train_w8; ROOT=w8 ;;
  *) echo "unexpected run name $RUN"; exit 2 ;;
esac
RUN_DIR="$KONTEXT/runs/$ROOT/$RUN"
DB=../transfer/ergodic_dataset_lm_nxi25.db
if [ "$DRY" != "1" ] && [ ! -f "$DB" ]; then
  echo "training DB $DB missing: rsync transfer/ergodic_dataset_lm_nxi25.db to the cluster first"; exit 2
fi

if [ "$DRY" != "1" ] && [ ! -f ergodic_dataset_generator/ergodic_dataset_775.db ]; then
  echo "VAL database missing"; exit 2
fi

TRAIN=(-m "research_2026_12.$MODULE" --candidate "$CAND")
[ "$REF" != "-" ] && TRAIN+=(--reference "$REF")
TRAIN+=(--seed "$SEED" --max_updates 119880 --run_name "$RUN" --max_minutes "$MAX_MINUTES" --device cuda)
[ -f "$RUN_DIR/checkpoint_last.pt" ] && TRAIN+=(--resume)

run() {
  echo "[w8_full] task $IDX $CAND ref=$REF seed=$SEED: python $*"
  if [ "$DRY" = "1" ]; then return 0; fi
  srun --unbuffered python "$@"
}

run "${TRAIN[@]}"
CODE=$?
echo "[w8_full] train exit $CODE at $(date -Is)"
if [ "$CODE" -ne 0 ]; then
  echo "[w8_full] not finished (75 = time budget, 130 = signal): resubmit index $IDX to resume"
  exit "$CODE"
fi

for W in ema0.9999 raw ema0.999; do
  run -m research_2026_12.w8.eval_w8 --run_dir "$RUN_DIR" --shape_set VAL --snapshots 119880 \
      --weights "$W" --protocol full --out_dir "$RUN_DIR/eval/VAL_full_${W}_final" --device cuda \
      || { echo "[w8_full] eval $W failed"; exit 1; }
done
run -m research_2026_12.w8.eval_w8 --run_dir "$RUN_DIR" --shape_set VAL --snapshots all \
    --weights raw --protocol reduced --device cuda || { echo "[w8_full] reduced eval failed"; exit 1; }
echo "[w8_full] task $IDX done at $(date -Is)"
