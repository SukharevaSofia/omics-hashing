#!/bin/bash
# Submit the frame-query grid (one array task per gap pattern gX_Y) and the
# job that collects it with frame_query_grid.py after the array.
#
#   GENOME_DIR=/scratch/me/genomes RESULTS_DIR=/scratch/me/frame_query_grid ./submit_frame_query_grid.sh
#   X_VALUES="1 2 3" Y_VALUES="1 2" ./submit_frame_query_grid.sh     # a smaller grid
#   MAX_RUNNING=4 ./submit_frame_query_grid.sh                       # fewer tasks at a time
#
# At most MAX_RUNNING (default 8) array tasks run at once; the collecting job
# starts only after the array (afterany: also when some tasks failed, it then
# collects the patterns that finished). Patterns that already have results
# are skipped, so running this script again only computes what is missing.
# The weight must be a multiple of every X (whole repeats of the pattern).
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export BENCH_DIR
export GENOME_DIR=${GENOME_DIR:-$BENCH_DIR/../data/test}
export RESULTS_DIR=${RESULTS_DIR:-$BENCH_DIR/results/frame_query_grid}
export CONDA_ENV=${CONDA_ENV:-hashing}
export X_VALUES=${X_VALUES:-"1 2 3 5 6 10"}
export Y_VALUES=${Y_VALUES:-"1 2 3 4 5"}
export WEIGHT=${WEIGHT:-30}
export HASHES=${HASHES:-encode2bit}
# the package of this checkout, not an older one the conda env may have installed
export PYTHONPATH="$BENCH_DIR/../src${PYTHONPATH:+:$PYTHONPATH}"
MAX_RUNNING=${MAX_RUNNING:-8}

read -ra XS <<< "$X_VALUES"
read -ra YS <<< "$Y_VALUES"
for x in "${XS[@]}"; do
    if [ $((WEIGHT % x)) -ne 0 ]; then
        echo "Error: weight $WEIGHT is not a multiple of X = $x" >&2
        exit 1
    fi
done
if ! ls "$GENOME_DIR"/Ref_*.fna.gz "$GENOME_DIR"/Test_*.fna.gz > /dev/null 2>&1; then
    echo "Error: no Ref_*.fna.gz / Test_*.fna.gz in $GENOME_DIR" >&2
    exit 1
fi
NUM_TASKS=$(( ${#XS[@]} * ${#YS[@]} ))

mkdir -p "$BENCH_DIR/logs" "$RESULTS_DIR"   # Slurm does not create the log folder
cd "$BENCH_DIR"

ARRAY_JOB=$(sbatch --parsable --array=0-$((NUM_TASKS - 1))%"$MAX_RUNNING" --export=ALL run_frame_query_grid.sbatch)
COLLECT_JOB=$(sbatch --parsable --dependency=afterany:"$ARRAY_JOB" --export=ALL \
    --job-name=fq_grid_collect --cpus-per-task=1 --mem=2G --time=00:30:00 \
    --output=logs/%x_%j.out --error=logs/%x_%j.err \
    --wrap='set +u; eval "$(conda shell.bash hook)"; conda activate "$CONDA_ENV"; set -u; export MPLBACKEND=Agg;
            python frame_query_grid.py --query1 "$RESULTS_DIR/query1" --query-all "$RESULTS_DIR/query_all" \
                --out "$RESULTS_DIR" --hash "${HASHES%% *}"')

echo "Grid:      X = $X_VALUES, Y = $Y_VALUES, weight $WEIGHT, hashes $HASHES ($NUM_TASKS patterns)"
echo "Genomes:   $GENOME_DIR"
echo "Results:   $RESULTS_DIR"
echo "Submitted array $ARRAY_JOB ($NUM_TASKS tasks, at most $MAX_RUNNING at a time) and collecting job $COLLECT_JOB."
echo "Watch with: squeue -u $USER   logs in $BENCH_DIR/logs/"
