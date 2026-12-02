#!/bin/bash
# Analysis of the benchmark results: classification metrics and the summary
# heatmaps (differences from the standard k-mer). Runs after the array job
# (submit.sh chains it with afterany, so it also runs if some tasks failed;
# missing settings are listed in analysis/metrics/missing_settings.txt).
#
#SBATCH --job-name=e2b_analysis
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail

BENCH_DIR=${BENCH_DIR:-$SLURM_SUBMIT_DIR}
SETTINGS=${SETTINGS:-$BENCH_DIR/settings.tsv}
RESULTS_DIR=${RESULTS_DIR:-$BENCH_DIR/results}
ANALYSIS_DIR=${ANALYSIS_DIR:-$BENCH_DIR/analysis}
CONDA_ENV=${CONDA_ENV:-hashing}
OUTGROUP=${OUTGROUP:-aeruginosa}

# module load anaconda3
set +u  # conda activation scripts may read unset variables
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
set -u
export MPLBACKEND=Agg

cd "$BENCH_DIR"
python classification_metrics.py --results "$RESULTS_DIR" --settings "$SETTINGS" \
    --out "$ANALYSIS_DIR/metrics" --outgroup "$OUTGROUP"
python summary_heatmap.py --results "$RESULTS_DIR" --settings "$SETTINGS" \
    --out "$ANALYSIS_DIR/heatmaps" --outgroup "$OUTGROUP"
python summary_heatmap.py --results "$RESULTS_DIR" --settings "$SETTINGS" \
    --out "$ANALYSIS_DIR/heatmaps_same_weight" --outgroup "$OUTGROUP" --baseline weight
echo "Analysis written to $ANALYSIS_DIR"
