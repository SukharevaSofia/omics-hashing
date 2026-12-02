#!/bin/bash
# Submit the encode2bit benchmark array and the analysis job that runs after it.
#
#   ./submit.sh                                   # defaults, see below
#   GENOME_DIR=/scratch/me/genomes RESULTS_DIR=/scratch/me/results ./submit.sh
#   SETTINGS_PER_TASK=1200 ./submit.sh            # fewer, longer array tasks
#   MAX_RUNNING=8 ./submit.sh                     # allow 8 array tasks at the same time
#   CPUS_PER_TASK=2 MAX_RUNNING=16 ./submit.sh    # 16 two-core tasks instead of 4 eight-core ones
#
# Every array task runs CPUS_PER_TASK settings at the same time (default 8,
# 4 GB of memory per core). The array has one task per SETTINGS_PER_TASK
# settings (default 100 per core, about 30 minutes per task); NUM_TASKS sets
# the number of tasks directly.
#
# At most MAX_RUNNING (default 4) array tasks run at once, so the defaults use
# 32 cores and 128 GB; the analysis job starts only after the array, so the
# total never exceeds MAX_RUNNING jobs.
#
# Settings that already have a result are skipped, so running ./submit.sh
# again after failed or timed-out tasks only computes what is missing.
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export BENCH_DIR
export SETTINGS=${SETTINGS:-$BENCH_DIR/settings.tsv}
export GENOME_DIR=${GENOME_DIR:-$BENCH_DIR/../data/test}
export RESULTS_DIR=${RESULTS_DIR:-$BENCH_DIR/results}
export ANALYSIS_DIR=${ANALYSIS_DIR:-$BENCH_DIR/analysis}
export CONDA_ENV=${CONDA_ENV:-hashing}
CPUS_PER_TASK=${CPUS_PER_TASK:-8}
SETTINGS_PER_TASK=${SETTINGS_PER_TASK:-$((100 * CPUS_PER_TASK))}
MAX_RUNNING=${MAX_RUNNING:-4}

N_SETTINGS=$(grep -v -e '^#' -e '^setting_id' "$SETTINGS" | grep -c .)
NUM_TASKS=${NUM_TASKS:-$(( (N_SETTINGS + SETTINGS_PER_TASK - 1) / SETTINGS_PER_TASK ))}
if [ "$NUM_TASKS" -gt "$N_SETTINGS" ]; then NUM_TASKS=$N_SETTINGS; fi
# array indices must stay below MaxArraySize (often 1001)
MAX_ARRAY_SIZE=$(scontrol show config 2>/dev/null | awk '$1 == "MaxArraySize" {print $3}' || true)
if [ -n "$MAX_ARRAY_SIZE" ] && [ "$NUM_TASKS" -ge "$MAX_ARRAY_SIZE" ]; then
    echo "Error: $NUM_TASKS array tasks, but MaxArraySize is $MAX_ARRAY_SIZE: raise SETTINGS_PER_TASK" >&2
    exit 1
fi
if ! ls "$GENOME_DIR"/Ref_*.fna.gz "$GENOME_DIR"/Test_*.fna.gz > /dev/null 2>&1; then
    echo "Error: no Ref_*.fna.gz / Test_*.fna.gz in $GENOME_DIR" >&2
    exit 1
fi

mkdir -p "$BENCH_DIR/logs" "$RESULTS_DIR"   # Slurm does not create the log folder
cd "$BENCH_DIR"

ARRAY_JOB=$(sbatch --parsable --array=0-$((NUM_TASKS - 1))%"$MAX_RUNNING" --cpus-per-task="$CPUS_PER_TASK" \
    --export=ALL run_benchmark.sbatch)
ANALYSIS_JOB=$(sbatch --parsable --dependency=afterany:"$ARRAY_JOB" --export=ALL run_analysis.sbatch)

echo "Settings:  $N_SETTINGS in $SETTINGS"
echo "Genomes:   $GENOME_DIR"
echo "Results:   $RESULTS_DIR"
echo "Submitted benchmark array $ARRAY_JOB ($NUM_TASKS tasks of $CPUS_PER_TASK cores, at most $MAX_RUNNING at a time)" \
     "and analysis job $ANALYSIS_JOB."
echo "Watch with: squeue -u $USER   logs in $BENCH_DIR/logs/"
