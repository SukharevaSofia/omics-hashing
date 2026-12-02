#!/bin/bash
# encode2bit benchmark: one array task runs every NUM_TASKS-th row of the
# settings table and writes results/jaccard/<setting>.csv + results/stats/<setting>.tsv.
# Submit with ./submit.sh (creates logs/, sizes the array, chains the analysis).
#
# Measured on the 8 test genomes (~5-6.5 Mbp each), <1.5 GB RAM per setting:
# ~12 s for up to 32 used bases, ~15-25 s with a minimizer, ~45 s for 33-40
# used bases; ~350 CPU hours for the 75,764 default settings. A task runs one
# setting per core at a time (--workers defaults to SLURM_CPUS_PER_TASK);
# submit.sh sets the cores and gives each task ~100 settings per core
# (~30 min); the time limit leaves room for slow nodes.
#
#SBATCH --job-name=e2b_bench
#SBATCH --array=0-99
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
## Adapt to your cluster if needed:
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail

# --- configuration (submit.sh passes these; defaults are relative to the benchmark folder) ---
BENCH_DIR=${BENCH_DIR:-$SLURM_SUBMIT_DIR}
SETTINGS=${SETTINGS:-$BENCH_DIR/settings.tsv}
GENOME_DIR=${GENOME_DIR:-$BENCH_DIR/../data/test}
RESULTS_DIR=${RESULTS_DIR:-$BENCH_DIR/results}
CONDA_ENV=${CONDA_ENV:-hashing}
VERIFY_BP=${VERIFY_BP:-20000}

# --- environment ---
# module load anaconda3          # uncomment / adapt if conda is provided as a module
set +u  # conda activation scripts may read unset variables
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# the package of this checkout, also when the conda env has another checkout installed
export PYTHONPATH="$BENCH_DIR/../src${PYTHONPATH:+:$PYTHONPATH}"

shopt -s nullglob
REFS=("$GENOME_DIR"/Ref_*.fna.gz)
TESTS=("$GENOME_DIR"/Test_*.fna.gz)
if [ ${#REFS[@]} -eq 0 ] || [ ${#TESTS[@]} -eq 0 ]; then
    echo "Error: no Ref_*.fna.gz / Test_*.fna.gz in $GENOME_DIR" >&2
    exit 1
fi

TASK_ID=$((SLURM_ARRAY_TASK_ID - SLURM_ARRAY_TASK_MIN))
echo "Task $TASK_ID of $SLURM_ARRAY_TASK_COUNT on $(hostname), $(date)"
echo "settings: $SETTINGS  genomes: $GENOME_DIR (${#REFS[@]} refs, ${#TESTS[@]} tests)  results: $RESULTS_DIR"

python "$BENCH_DIR/encode2bit_benchmark.py" \
    --settings "$SETTINGS" \
    --refs "${REFS[@]}" \
    --tests "${TESTS[@]}" \
    --out "$RESULTS_DIR" \
    --task-id "$TASK_ID" \
    --num-tasks "$SLURM_ARRAY_TASK_COUNT" \
    --verify-bp "$VERIFY_BP"

echo "Finished $(date)"
