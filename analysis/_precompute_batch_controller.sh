#!/bin/bash
set -euo pipefail

# ============================================================================
# Self-chaining batch controller for submit_precompute_array.sh.
#
# Not run by hand — the pipeline seeds it with BATCH_INDEX=0 and the config
# exported into the environment. Mirrors _hit_batch_controller.sh.
#
# Units are numbered GLOBALLY 0..TOTAL-1: half_year units first (0..HY_N-1),
# then month units (HY_N..TOTAL-1). Each invocation:
#   1. submits the array for its batch (a contiguous global range, <= BATCH_MAX
#      tasks). Each task runs ONE unit via --global-unit-index + --hy-count, so
#      a batch may straddle the half_year/month boundary.
#   2. if batches remain, submits the NEXT controller as a tiny job that waits
#      (afterany) for this batch to leave the queue, then submits the next;
#   3. otherwise submits the merge (afterany on this final batch).
#
# Because the next batch is not submitted until the current one leaves the
# queue, the queue holds at most one batch (<= BATCH_MAX) plus one
# controller/merge job -> always under the submit cap. No login-node waiting.
# ============================================================================

: "${BATCH_INDEX:?BATCH_INDEX must be set}"
: "${SCRIPT_DIR:?}"
: "${CONTROLLER:?}"
: "${HY_N:?}"
: "${TOTAL:?}"
: "${BATCH_MAX:?}"
: "${NUM_BATCHES:?}"
SAMPLE="${SAMPLE:-0}"

cd "$SCRIPT_DIR"
mkdir -p logs

SAMPLE_WRAP=""
[ "$SAMPLE" = "1" ] && SAMPLE_WRAP="--sample"
OVERWRITE="${OVERWRITE:-0}"
OVERWRITE_WRAP=""
[ "$OVERWRITE" = "1" ] && OVERWRITE_WRAP="--overwrite"

# This batch's contiguous global index range.
START=$(( BATCH_INDEX * BATCH_MAX ))
END=$(( START + BATCH_MAX - 1 ))
(( END > TOTAL - 1 )) && END=$(( TOTAL - 1 ))
SIZE=$(( END - START + 1 ))
ARRAY_SPEC="${START}-${END}%${SIZE}"

MAP_JOB=$(sbatch --parsable \
    --job-name="precmp_b${BATCH_INDEX}" \
    --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=16G --time=04:00:00 \
    --array="$ARRAY_SPEC" \
    --output="logs/precmp_%A_%a.out" \
    --wrap="
        set -euo pipefail
        module load anaconda3
        source \"\$(conda info --base)/etc/profile.d/conda.sh\"
        conda activate medieval_env
        python -u '$SCRIPT_DIR/precompute_methods.py' \
            --global-unit-index \"\$SLURM_ARRAY_TASK_ID\" \
            --hy-count $HY_N \
            $SAMPLE_WRAP $OVERWRITE_WRAP
    ")
echo "Batch $((BATCH_INDEX + 1))/$NUM_BATCHES: array $MAP_JOB (global indices $ARRAY_SPEC)"

NEXT_INDEX=$(( BATCH_INDEX + 1 ))
if (( NEXT_INDEX < NUM_BATCHES )); then
    NEXT_JOB=$(sbatch --parsable \
        --dependency="afterany:${MAP_JOB}" \
        --job-name="precmp_ctl_b${NEXT_INDEX}" \
        --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=2G --time=00:10:00 \
        --output="logs/precmp_ctl_%j.out" \
        --export="ALL,BATCH_INDEX=${NEXT_INDEX}" \
        --wrap="set -euo pipefail; '$CONTROLLER'")
    echo "  chained next controller: $NEXT_JOB (BATCH_INDEX=$NEXT_INDEX, after $MAP_JOB)"
else
    MERGE_JOB=$(sbatch --parsable \
        --dependency="afterany:${MAP_JOB}" \
        --job-name=precmp_merge \
        --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=32G --time=01:00:00 \
        --output="logs/precmp_merge_%j.out" \
        --wrap="
            set -euo pipefail
            module load anaconda3
            source \"\$(conda info --base)/etc/profile.d/conda.sh\"
            conda activate medieval_env
            python -u '$SCRIPT_DIR/precompute_methods.py' --merge
        ")
    echo "  final batch — submitted merge: $MERGE_JOB (after $MAP_JOB)"
fi
