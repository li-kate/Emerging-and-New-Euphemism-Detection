#!/bin/bash
#SBATCH --job-name=precompute_merge
#SBATCH --output=precompute_merge_%j.out
#SBATCH --error=precompute_merge_%j.out
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G

# Concatenate out_dir/parts/* into method_scores.* and build
# signal_coverage.json. Normally submitted automatically (with a dependency on
# the array job) by submit_precompute_array.sh; can also be run on its own once
# the array parts exist.

set -euo pipefail
ANALYSIS_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$ANALYSIS_DIR"
module load anaconda3
conda activate medieval_env
python "$ANALYSIS_DIR/precompute_methods.py" --merge
