#!/bin/bash
set -euo pipefail

# ============================================================================
# Self-chaining, PHASED batch controller for submit_precompute_array.sh.
#
# Not run by hand — the pipeline seeds it with PHASE=sample, BATCH_INDEX=0 and
# the config exported into the environment. Mirrors _hit_batch_controller.sh.
#
# PHASED: the pipeline runs as two independent chains, sample first:
#   PHASE=sample -> restricted vocab (--sample), writes to SAMPLE_OUT_DIR
#   PHASE=full   -> full vocab (--no-sample),   writes to FULL_OUT_DIR
# The sample chain, after submitting its own merge, submits a tiny launcher job
# (dependency: afterany on the sample merge) that starts the FULL chain. So the
# sample output lands FIRST and completely before the full run begins.
#
# Each phase has its OWN out_dir (and thus its own parts/ + _done.json), so the
# full run never skips a unit just because the sample run marked it done: the
# _done.json key is "granularity|signal|method" with NO vocabulary in it, so a
# shared dir would make the full pass skip those units and leave the full output
# contaminated with sample-only vocab. The sample vocab is a subset of the full
# vocab, so the full pass recomputes it; that duplicate cost is small.
#
# Units are numbered GLOBALLY 0..TOTAL-1 WITHIN A PHASE: half_year units first
# (0..HY_N-1), then month units (HY_N..TOTAL-1). Each invocation:
#   1. submits the array for its batch (a contiguous global range, <= BATCH_MAX
#      tasks). Each task runs ONE unit via --global-unit-index + --hy-count.
#   2. if batches remain, submits the NEXT controller (afterany on this batch);
#   3. otherwise submits the merge (afterany on this final batch), and — for the
#      sample phase — a launcher that starts the full phase after that merge.
#
# The queue holds at most one batch (<= BATCH_MAX) plus one controller/merge/
# launcher job -> always under the submit cap. No login-node waiting.
# ============================================================================

: "${PHASE:?PHASE must be set (sample|full)}"
: "${BATCH_INDEX:?BATCH_INDEX must be set}"
: "${SCRIPT_DIR:?}"
: "${CONTROLLER:?}"
: "${BATCH_MAX:?}"
# Per-phase counts, out_dir and vocab flag, selected below from the exported
# sample_*/full_* variables so one controller script drives both chains.
: "${SAMPLE_OUT_DIR:?}"
: "${FULL_OUT_DIR:?}"
: "${SAMPLE_HY_N:?}"; : "${SAMPLE_TOTAL:?}"; : "${SAMPLE_NUM_BATCHES:?}"
: "${FULL_HY_N:?}";   : "${FULL_TOTAL:?}";   : "${FULL_NUM_BATCHES:?}"

cd "$SCRIPT_DIR"
mkdir -p logs

case "$PHASE" in
    sample)
        HY_N="$SAMPLE_HY_N"; TOTAL="$SAMPLE_TOTAL"; NUM_BATCHES="$SAMPLE_NUM_BATCHES"
        OUT_DIR="$SAMPLE_OUT_DIR"; VOCAB_WRAP="--sample" ;;
    full)
        HY_N="$FULL_HY_N"; TOTAL="$FULL_TOTAL"; NUM_BATCHES="$FULL_NUM_BATCHES"
        OUT_DIR="$FULL_OUT_DIR"; VOCAB_WRAP="--no-sample" ;;
    *) echo "Unknown PHASE: $PHASE (want sample|full)" >&2; exit 1 ;;
esac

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
    --job-name="precmp_${PHASE}_b${BATCH_INDEX}" \
    --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=16G --time=04:00:00 \
    --array="$ARRAY_SPEC" \
    --output="logs/precmp_${PHASE}_%A_%a.out" \
    --wrap="
        set -euo pipefail
        module load anaconda3
        source \"\$(conda info --base)/etc/profile.d/conda.sh\"
        conda activate medieval_env
        python -u '$SCRIPT_DIR/precompute_methods.py' \
            --global-unit-index \"\$SLURM_ARRAY_TASK_ID\" \
            --hy-count $HY_N \
            --out-dir '$OUT_DIR' \
            $VOCAB_WRAP $OVERWRITE_WRAP
    ")
echo "[$PHASE] Batch $((BATCH_INDEX + 1))/$NUM_BATCHES: array $MAP_JOB (global indices $ARRAY_SPEC)"

NEXT_INDEX=$(( BATCH_INDEX + 1 ))
if (( NEXT_INDEX < NUM_BATCHES )); then
    NEXT_JOB=$(sbatch --parsable \
        --dependency="afterany:${MAP_JOB}" \
        --job-name="precmp_${PHASE}_ctl_b${NEXT_INDEX}" \
        --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=2G --time=00:10:00 \
        --output="logs/precmp_${PHASE}_ctl_%j.out" \
        --export="ALL,BATCH_INDEX=${NEXT_INDEX}" \
        --wrap="set -euo pipefail; '$CONTROLLER'")
    echo "  [$PHASE] chained next controller: $NEXT_JOB (BATCH_INDEX=$NEXT_INDEX, after $MAP_JOB)"
else
    MERGE_JOB=$(sbatch --parsable \
        --dependency="afterany:${MAP_JOB}" \
        --job-name="precmp_${PHASE}_merge" \
        --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=32G --time=01:00:00 \
        --output="logs/precmp_${PHASE}_merge_%j.out" \
        --wrap="
            set -euo pipefail
            module load anaconda3
            source \"\$(conda info --base)/etc/profile.d/conda.sh\"
            conda activate medieval_env
            python -u '$SCRIPT_DIR/precompute_methods.py' --merge --out-dir '$OUT_DIR'
        ")
    echo "  [$PHASE] final batch — submitted merge: $MERGE_JOB (after $MAP_JOB)"

    # SAMPLE phase only: once the sample merge finishes, launch the FULL chain.
    # A tiny launcher job (not the login node) re-invokes this controller with
    # PHASE=full, BATCH_INDEX=0, so the full chain starts clean after the sample
    # output is complete. afterany (not afterok) so a merge quirk never strands
    # the full run.
    if [ "$PHASE" = "full" ]; then
        if [ "$FULL_TOTAL" -le 0 ]; then
            echo "  [full] no full units; done."
        fi
    elif [ "$PHASE" = "sample" ]; then
        if [ "$FULL_TOTAL" -le 0 ]; then
            echo "  [sample] FULL_TOTAL=0, not launching a full chain."
        else
            LAUNCH_JOB=$(sbatch --parsable \
                --dependency="afterany:${MERGE_JOB}" \
                --job-name="precmp_full_launch" \
                --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=2G --time=00:10:00 \
                --output="logs/precmp_full_launch_%j.out" \
                --export="ALL,PHASE=full,BATCH_INDEX=0" \
                --wrap="set -euo pipefail; '$CONTROLLER'")
            echo "  [sample] chained FULL phase launcher: $LAUNCH_JOB (after sample merge $MERGE_JOB)"
        fi
    fi
fi
