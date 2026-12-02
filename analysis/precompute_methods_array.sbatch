#!/bin/bash
#SBATCH --job-name=precompute_unit
#SBATCH --output=precompute_unit_%A_%a.out
#SBATCH --error=precompute_unit_%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G

# One SLURM ARRAY TASK = one unit (granularity, signal, method, word-shard).
# Do NOT submit this directly; use submit_precompute_array.sh, which computes
# the number of units and submits this with the right --array range plus a
# dependent merge job. If you do submit directly, set the array yourself:
#   sbatch --array=0-<N-1> precompute_methods_array.sbatch
# where N comes from:  python precompute_methods.py --list-units | tail -1

set -euo pipefail

ANALYSIS_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$ANALYSIS_DIR"

module load anaconda3
conda activate medieval_env

echo "Analysis dir: $ANALYSIS_DIR | task: ${SLURM_ARRAY_TASK_ID:-NA} | host: $(hostname)"

# If this is a SAMPLE run, forward --sample so each task's unit enumeration
# matches the submit script's (same restricted vocabulary).
SAMPLE_ARG=()
if [ "${SAMPLE:-0}" = "1" ]; then
    SAMPLE_ARG=(--sample)
fi

# Forward the granularity this array was submitted for, so the task's unit
# enumeration lines up with the array it belongs to (half-year vs month are
# submitted as separate arrays).
GRAN_ARG=()
if [ -n "${RUN_GRANULARITY:-}" ]; then
    GRAN_ARG=(--granularity "$RUN_GRANULARITY")
fi

# --unit-index falls back to SLURM_ARRAY_TASK_ID inside the script, but pass it
# explicitly so a plain run works too.
python "$ANALYSIS_DIR/precompute_methods.py" \
    --unit-index "${SLURM_ARRAY_TASK_ID:-0}" \
    "${SAMPLE_ARG[@]}" \
    "${GRAN_ARG[@]}" \
    "$@"
