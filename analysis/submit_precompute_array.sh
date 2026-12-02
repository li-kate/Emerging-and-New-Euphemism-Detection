#!/bin/bash
set -euo pipefail

# ============================================================================
# Parallel precompute under a per-user submit cap (QOSMaxSubmitJobPerUserLimit).
#
# Mirrors the hit-matrix pipeline's proven batching pattern
# (submit_hit_matrix_pipeline.sh + _hit_batch_controller.sh): the full list of
# UNITS (granularity x signal x method x word-shard) is split into consecutive
# BATCHES of at most MAX_SUBMIT-1 array tasks. This script submits only batch 0;
# a tiny self-chaining controller (_precompute_batch_controller.sh) submits each
# later batch once its predecessor has left the queue, then the merge after the
# last batch. At any instant the queue holds at most one batch + one
# controller/merge job, so the submit cap is never exceeded and the login node
# is NOT tied up waiting.
#
# Units are ordered half-year first (priority), then month, so half-year
# results land first and the notebook always has them.
#
# Run from inside the analysis folder:
#   cd /ABSOLUTE/PATH/TO/analysis
#   SAMPLE=1 ./submit_precompute_array.sh
#
# Knobs (env):
#   SAMPLE=1       restrict every signal to sample_words_files (quick test)
#   MAX_SUBMIT     most jobs you may have queued at once (default 50; your cap)
# ============================================================================

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$SCRIPT_DIR"
mkdir -p logs

module load anaconda3
conda activate medieval_env

# Sample toggle (exported so the controller's tasks enumerate the same vocab).
# Plain string, not a bash array, so the script also runs under POSIX sh/dash.
SAMPLE="${SAMPLE:-0}"
SAMPLE_ARG=""
if [ "$SAMPLE" = "1" ]; then
    SAMPLE_ARG="--sample"
    echo "SAMPLE RUN: restricting every signal to sample_words_files."
fi

# Total units, in the submission order the controller will walk: half-year
# first, then month. We record the per-granularity counts so the controller can
# map a global unit index back to (granularity, local index).
# shellcheck disable=SC2086  # $SAMPLE_ARG is intentionally word-split (empty or --sample)
HY_N=$(python "$SCRIPT_DIR/precompute_methods.py" --count-units --granularity half_year $SAMPLE_ARG)
MO_N=$(python "$SCRIPT_DIR/precompute_methods.py" --count-units --granularity month $SAMPLE_ARG)
is_number () { test -n "$1" && printf '%s' "$1" | grep -q '^[0-9][0-9]*$'; }
for v in "$HY_N" "$MO_N"; do
    if ! is_number "$v"; then
        echo "Could not count units (got: $v)." >&2
        exit 1
    fi
done
TOTAL=$((HY_N + MO_N))
echo "Units: half_year=$HY_N, month=$MO_N, total=$TOTAL."
if [ "$TOTAL" -le 0 ]; then echo "No units to submit." >&2; exit 1; fi

# QOS submit cap. A batch array uses at most MAX_SUBMIT-1 tasks, leaving one
# slot for the chained controller/merge job.
MAX_SUBMIT="${MAX_SUBMIT:-25}"
if [ "$MAX_SUBMIT" -lt 2 ]; then echo "MAX_SUBMIT must be >= 2." >&2; exit 1; fi
BATCH_MAX=$((MAX_SUBMIT - 1))
NUM_BATCHES=$(( (TOTAL + BATCH_MAX - 1) / BATCH_MAX ))
echo "Splitting $TOTAL unit(s) into $NUM_BATCHES batch(es) of <= $BATCH_MAX" \
     "(one slot reserved for the controller)."

CONTROLLER="$SCRIPT_DIR/_precompute_batch_controller.sh"
if [ ! -x "$CONTROLLER" ]; then
    echo "Making controller executable: $CONTROLLER"
    chmod +x "$CONTROLLER" 2>/dev/null || true
fi

# OVERWRITE=1 recomputes every unit even if a part file exists (use after code
# or config changes made old parts stale). Default resumes (skips done parts).
OVERWRITE="${OVERWRITE:-0}"
[ "$OVERWRITE" = "1" ] && echo "OVERWRITE: recomputing all units (ignoring existing parts)."

# Everything the controller (and its tasks) needs, so each chained invocation
# on a compute node is self-contained.
export SCRIPT_DIR CONTROLLER SAMPLE OVERWRITE
export HY_N MO_N TOTAL BATCH_MAX NUM_BATCHES

# Kick off batch 0; the controller chains the rest + the merge.
BATCH_INDEX=0 "$CONTROLLER"

echo ""
echo "Launched: controller walks $NUM_BATCHES batch(es) -> merge."
echo "At most one batch (<= $BATCH_MAX tasks) + one controller/merge job queued at a time."
echo "Monitor: squeue -u $USER"
