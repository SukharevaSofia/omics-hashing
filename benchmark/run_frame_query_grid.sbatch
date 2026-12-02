#!/bin/bash
# Frame-query grid: one array task per gap pattern gX_Y runs
# frame_query_benchmark.py (all frames in the database),
# frame_query_all_benchmark.py (all frames in the query) and
# frame_jaccard_benchmark.py (all frames on both sides, Jaccard) for that
# pattern and writes RESULTS_DIR/query1/gX_Y/, RESULTS_DIR/query_all/gX_Y/ and
# RESULTS_DIR/jaccard_all/gX_Y/.
# Submit with ./submit_frame_query_grid.sh (sizes the array, chains frame_query_grid.py).
#
# Task i runs X = X_VALUES[i / |Y_VALUES|], Y = Y_VALUES[i % |Y_VALUES|]. A
# pattern whose metrics.csv exists is skipped, so a resubmission only computes
# what is missing.
#
# Measured on the 8 test genomes, encode2bit, on a desktop: g1_1 about 8 min
# for both scripts; g10_5 (15 frames, 10 distinct) 25 min and 4.7 GB for the
# all-frames query alone.
#
#SBATCH --job-name=fq_grid
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
## Adapt to your cluster if needed:
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail

# --- configuration (submit_frame_query_grid.sh passes these) ---
BENCH_DIR=${BENCH_DIR:-$SLURM_SUBMIT_DIR}
GENOME_DIR=${GENOME_DIR:-$BENCH_DIR/../data/test}
RESULTS_DIR=${RESULTS_DIR:-$BENCH_DIR/results/frame_query_grid}
CONDA_ENV=${CONDA_ENV:-hashing}
X_VALUES=${X_VALUES:-"1 2 3 5 6 10"}
Y_VALUES=${Y_VALUES:-"1 2 3 4 5"}
WEIGHT=${WEIGHT:-30}
HASHES=${HASHES:-encode2bit}

# --- environment ---
# module load anaconda3          # uncomment / adapt if conda is provided as a module
set +u  # conda activation scripts may read unset variables
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# the package of this checkout, not an older one the conda env may have installed
export PYTHONPATH="$BENCH_DIR/../src${PYTHONPATH:+:$PYTHONPATH}"

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "Error: not an array task; submit with ./submit_frame_query_grid.sh" >&2
    exit 1
fi

shopt -s nullglob
REFS=("$GENOME_DIR"/Ref_*.fna.gz)
TESTS=("$GENOME_DIR"/Test_*.fna.gz)
if [ ${#REFS[@]} -eq 0 ] || [ ${#TESTS[@]} -eq 0 ]; then
    echo "Error: no Ref_*.fna.gz / Test_*.fna.gz in $GENOME_DIR" >&2
    exit 1
fi

read -ra XS <<< "$X_VALUES"
read -ra YS <<< "$Y_VALUES"
TASK_ID=$((SLURM_ARRAY_TASK_ID - SLURM_ARRAY_TASK_MIN))
GAP="${XS[TASK_ID / ${#YS[@]}]}_${YS[TASK_ID % ${#YS[@]}]}"
echo "Task $TASK_ID: g$GAP, weight $WEIGHT, on $(hostname), $(date)"
echo "genomes: $GENOME_DIR (${#REFS[@]} refs, ${#TESTS[@]} tests)  results: $RESULTS_DIR"

# run_step <script> <results folder> [options]: one script for this pattern,
# skipped when its metrics.csv exists
run_step() {
    local script=$1 folder=$2
    shift 2
    local out="$RESULTS_DIR/$folder/g$GAP"
    if [ -f "$out/metrics.csv" ]; then
        echo "$folder g$GAP: already done"
        return
    fi
    local start
    start=$(date +%s)
    # GNU time, where installed, adds the peak memory (max RSS) to the log. No
    # empty array here: bash < 4.4 treats "${empty[@]}" as unbound under set -u
    local timer=""
    if [ -x /usr/bin/time ]; then timer="/usr/bin/time -f %MKB_max_RSS"; fi
    $timer python "$BENCH_DIR/$script" --refs "${REFS[@]}" --tests "${TESTS[@]}" \
        --weight "$WEIGHT" --gaps "$GAP" --out "$out" "$@"
    echo "$folder g$GAP: done in $(( $(date +%s) - start )) s"
}

run_step frame_query_benchmark.py query1 --hashes $HASHES
run_step frame_query_all_benchmark.py query_all --hashes $HASHES
run_step frame_jaccard_benchmark.py jaccard_all

echo "Finished $(date)"
