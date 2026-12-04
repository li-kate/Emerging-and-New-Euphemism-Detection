#!/bin/bash
set -euo pipefail

# ============================================================================
# Parallel precompute under a per-user submit cap (QOSMaxSubmitJobPerUserLimit).
#
# Mirrors the hit-matrix pipeline's proven batching pattern
# (submit_hit_matrix_pipeline.sh + _hit_batch_controller.sh): the full list of
# UNITS (granularity x signal x method x word-shard) is split into consecutive
# BATCHES of at most MAX_SUBMIT-1 array tasks. This script submits only batch 0
# of the SAMPLE phase; a tiny self-chaining controller
# (_precompute_batch_controller.sh) submits each later batch once its
# predecessor has left the queue, then the phase's merge, then the FULL phase.
# At any instant the queue holds at most one batch + one controller/merge/
# launcher job, so the submit cap is never exceeded and the login node is NOT
# tied up waiting.
#
# TWO PHASES, sample first (the point of this script):
#   1) SAMPLE phase (--sample)    -> SAMPLE_OUT_DIR (default: ./runs_sample)
#   2) FULL phase   (--no-sample) -> config out_dir (what the notebook reads)
# The full chain starts only after the sample chain's merge finishes, so the
# targeted sample results are complete first. The two phases use SEPARATE
# out_dirs on purpose: the _done.json key has no vocabulary in it, so a shared
# dir would make the full pass skip the sample units and the full output would
# be contaminated with sample-only vocab. The sample vocab is a subset of the
# full vocab, so the full pass recomputes it (small, intended duplicate cost).
#
# Within each phase, units are ordered half-year first (priority), then month,
# so half-year results land first.
#
# Run from inside the analysis folder:
#   cd /ABSOLUTE/PATH/TO/analysis
#   ./submit_precompute_array.sh
#
# Knobs (env):
#   SAMPLE_OUT_DIR  where the sample phase writes (default: $SCRIPT_DIR/runs_sample)
#   SKIP_SAMPLE=1   skip the sample phase, run only the full phase
#   SKIP_FULL=1     skip the full phase, run only the sample phase
#   MAX_SUBMIT      most jobs you may have queued at once (default 25; your cap)
#   OVERWRITE=1     recompute every unit even if its part file exists
# ============================================================================

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$SCRIPT_DIR"
mkdir -p logs

module load anaconda3
conda activate medieval_env

SKIP_SAMPLE="${SKIP_SAMPLE:-0}"
SKIP_FULL="${SKIP_FULL:-0}"
if [ "$SKIP_SAMPLE" = "1" ] && [ "$SKIP_FULL" = "1" ]; then
    echo "SKIP_SAMPLE=1 and SKIP_FULL=1: nothing to do." >&2
    exit 1
fi

# The sample phase writes to its own out_dir; the full phase writes to the
# config's out_dir (what the notebook reads). Resolve the config out_dir here so
# both values are explicit and the controller can pass each phase its own
# --out-dir. Read it directly from the same config the script uses
# (precompute_config.json, else the example) — no dependency on a script flag,
# so this works even against an older precompute_methods.py on the cluster. The
# default mirrors Config.out_dir: a "runs" folder next to the script.
FULL_OUT_DIR=$(python - "$SCRIPT_DIR" <<'PY'
import json, os, sys
here = sys.argv[1]
cfg_path = os.path.join(here, "precompute_config.json")
if not os.path.exists(cfg_path):
    cfg_path = os.path.join(here, "precompute_config.example.json")
out_dir = os.path.join(here, "runs")
try:
    with open(cfg_path, encoding="utf-8") as f:
        out_dir = json.load(f).get("out_dir", out_dir) or out_dir
except FileNotFoundError:
    pass
print(out_dir)
PY
)
SAMPLE_OUT_DIR="${SAMPLE_OUT_DIR:-$SCRIPT_DIR/runs_sample}"
if [ "$SAMPLE_OUT_DIR" = "$FULL_OUT_DIR" ]; then
    echo "SAMPLE_OUT_DIR must differ from the full out_dir ($FULL_OUT_DIR)." >&2
    echo "Set SAMPLE_OUT_DIR to a separate directory." >&2
    exit 1
fi
echo "Sample out_dir: $SAMPLE_OUT_DIR"
echo "Full   out_dir: $FULL_OUT_DIR"

is_number () { test -n "$1" && printf '%s' "$1" | grep -q '^[0-9][0-9]*$'; }

# ---- Unit counts, per phase and per granularity, in submission order. --------
# half_year first (priority), then month. --count-units matches exactly what
# each per-task run will enumerate (same vocab restriction and out_dir-agnostic).
count_units () {  # $1=granularity  $2=vocab flag (--sample|--no-sample)
    python "$SCRIPT_DIR/precompute_methods.py" --count-units --granularity "$1" "$2"
}

SAMPLE_HY_N=$(count_units half_year --sample)
SAMPLE_MO_N=$(count_units month     --sample)
FULL_HY_N=$(count_units half_year --no-sample)
FULL_MO_N=$(count_units month     --no-sample)
for v in "$SAMPLE_HY_N" "$SAMPLE_MO_N" "$FULL_HY_N" "$FULL_MO_N"; do
    if ! is_number "$v"; then echo "Could not count units (got: $v)." >&2; exit 1; fi
done
SAMPLE_TOTAL=$((SAMPLE_HY_N + SAMPLE_MO_N))
FULL_TOTAL=$((FULL_HY_N + FULL_MO_N))
echo "Sample units: half_year=$SAMPLE_HY_N, month=$SAMPLE_MO_N, total=$SAMPLE_TOTAL."
echo "Full   units: half_year=$FULL_HY_N, month=$FULL_MO_N, total=$FULL_TOTAL."

# Honor the skip toggles by zeroing a phase's totals (the controller then does
# not launch that phase / its launcher).
[ "$SKIP_SAMPLE" = "1" ] && { SAMPLE_TOTAL=0; echo "SKIP_SAMPLE=1: sample phase disabled."; }
[ "$SKIP_FULL" = "1" ]   && { FULL_TOTAL=0;   echo "SKIP_FULL=1: full phase disabled."; }

if [ "$SAMPLE_TOTAL" -le 0 ] && [ "$FULL_TOTAL" -le 0 ]; then
    echo "No units to submit in either phase." >&2; exit 1
fi

# QOS submit cap. A batch array uses at most MAX_SUBMIT-1 tasks, leaving one
# slot for the chained controller/merge/launcher job.
MAX_SUBMIT="${MAX_SUBMIT:-25}"
if [ "$MAX_SUBMIT" -lt 2 ]; then echo "MAX_SUBMIT must be >= 2." >&2; exit 1; fi
BATCH_MAX=$((MAX_SUBMIT - 1))

batches_for () { local total="$1"; echo $(( (total + BATCH_MAX - 1) / BATCH_MAX )); }
SAMPLE_NUM_BATCHES=$(batches_for "$SAMPLE_TOTAL")
FULL_NUM_BATCHES=$(batches_for "$FULL_TOTAL")
echo "Sample: $SAMPLE_NUM_BATCHES batch(es); Full: $FULL_NUM_BATCHES batch(es)" \
     "(<= $BATCH_MAX tasks each, one slot reserved for the controller)."

CONTROLLER="$SCRIPT_DIR/_precompute_batch_controller.sh"
if [ ! -x "$CONTROLLER" ]; then
    echo "Making controller executable: $CONTROLLER"
    chmod +x "$CONTROLLER" 2>/dev/null || true
fi

OVERWRITE="${OVERWRITE:-0}"
[ "$OVERWRITE" = "1" ] && echo "OVERWRITE: recomputing all units (ignoring existing parts)."

# Everything the controller (and its chained invocations) needs, so each one on
# a compute node is self-contained and can drive either phase.
export SCRIPT_DIR CONTROLLER BATCH_MAX OVERWRITE
export SAMPLE_OUT_DIR FULL_OUT_DIR
export SAMPLE_HY_N SAMPLE_TOTAL SAMPLE_NUM_BATCHES
export FULL_HY_N FULL_TOTAL FULL_NUM_BATCHES

# Seed the first phase. Prefer sample; if sample is skipped, start the full
# chain directly (no launcher needed because there is no sample merge to wait
# on).
if [ "$SAMPLE_TOTAL" -gt 0 ]; then
    echo ""
    echo "Seeding SAMPLE phase (batch 0). Controller chains the rest -> sample merge -> FULL phase."
    PHASE=sample BATCH_INDEX=0 "$CONTROLLER"
else
    echo ""
    echo "Sample phase skipped; seeding FULL phase (batch 0) directly."
    PHASE=full BATCH_INDEX=0 "$CONTROLLER"
fi

echo ""
echo "Launched. At most one batch (<= $BATCH_MAX tasks) + one controller/merge/launcher job queued at a time."
echo "Monitor: squeue -u $USER"
