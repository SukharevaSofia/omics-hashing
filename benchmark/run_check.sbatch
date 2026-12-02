#!/bin/bash
# Check before a full run: ten settings of the main kinds, the slowest ones
# included (minimizers, 40 used bases), on a compute node with 6 cores.
# Submit from the benchmark folder:
#
#   sbatch run_check.sbatch
#
# The log e2b_check_<job id>.out lists the seconds of every setting: ~15-60 s
# on a free node; several times more would make the 4-hour limit of
# run_benchmark.sbatch tight. The results go to RESULTS_DIR (default results/,
# the same as submit.sh), so they count toward a full run into the same folder.
#
#SBATCH --job-name=e2b_check
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
## Adapt to your cluster if needed:
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail

BENCH_DIR=${BENCH_DIR:-$SLURM_SUBMIT_DIR}
SETTINGS=${SETTINGS:-$BENCH_DIR/settings.tsv}
GENOME_DIR=${GENOME_DIR:-$BENCH_DIR/../data/test}
RESULTS_DIR=${RESULTS_DIR:-$BENCH_DIR/results}
CONDA_ENV=${CONDA_ENV:-hashing}

# module load anaconda3          # uncomment / adapt if conda is provided as a module
set +u  # conda activation scripts may read unset variables
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# the package of this checkout, also when the conda env has another checkout installed
export PYTHONPATH="$BENCH_DIR/../src${PYTHONPATH:+:$PYTHONPATH}"

echo "Check on $(hostname), $(date)"
echo "settings: $SETTINGS  genomes: $GENOME_DIR  results: $RESULTS_DIR"

python "$BENCH_DIR/encode2bit_benchmark.py" \
    --settings "$SETTINGS" \
    --refs "$GENOME_DIR"/Ref_*.fna.gz \
    --tests "$GENOME_DIR"/Test_*.fna.gz \
    --out "$RESULTS_DIR" \
    --only k25_standard k25_prefix_3 k25_random_3_0 k35_minimizer_31 k35_mask_then_minimizer_31_kraken2_7 \
           k35_minimizer_then_mask_31_kraken2_7 k25_gap_2_1 k25_gap_mask_2_1_prefix_3 k40_standard k40_gap_1_5

echo "Finished $(date)"
