#!/bin/bash
#SBATCH --job-name=precompute_methods
#SBATCH --output=precompute_%j.out
#SBATCH --error=precompute_%j.out
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Precompute change-point / flagging method scores for emerging_analysis.ipynb.
#
# Self-contained: only the analysis/ folder needs to be on the cluster. Submit
# from inside the analysis/ folder:
#   cd /ABSOLUTE/PATH/TO/analysis
#   sbatch precompute_methods.sbatch
#
# The SLURM log (precompute_<jobid>.out) is written into the submit directory,
# which always exists, so nothing needs to be created beforehand.
#
# The script is incremental and priority-ordered: the half-year pass is written
# and checkpointed before the month pass starts, so if the job hits the --time
# limit during the month pass, the half-year results are already on disk and
# the notebook still runs. Re-submitting resumes from _done.json.
#
# Config: the script uses precompute_config.json if present, otherwise
# precompute_config.example.json (whose paths are already the cluster paths).
#
# Usage:
#   sbatch precompute_methods.sbatch
#   sbatch precompute_methods.sbatch --skip-month
#   sbatch precompute_methods.sbatch --max-words 500   # quick test

set -euo pipefail

# Resolve this script's own directory so every path is absolute and independent
# of the current working directory. $SLURM_SUBMIT_DIR is where sbatch was run
# (the analysis folder); fall back to the script location for a plain bash run.
ANALYSIS_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$ANALYSIS_DIR"

# Environment: anaconda3 module, the medieval_env conda env, then make sure the
# analysis dependencies are present. pip install is a no-op when they already
# match, so it is safe to run every time.
module load anaconda3
conda activate medieval_env

echo "Analysis dir: $ANALYSIS_DIR"
echo "Host: $(hostname)"
echo "Python: $(which python)"
python --version

# No --config / --out-dir: the script picks precompute_config.json (else the
# example), and writes method_scores where that config's out_dir points.
python "$ANALYSIS_DIR/precompute_methods.py" "$@"

echo "precompute_methods finished with exit code $?"
