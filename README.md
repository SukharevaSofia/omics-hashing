# kraken_alt_hash

k-mer settings for Kraken 2-style classification of bacterial genomes.

Projects 2. Metagenomics, Microbial Omics course projects, 2026.
Sofya Sukhareva and Pavel Ugreninov.

Kraken 2 assigns a sequence to a taxon by looking up short pieces of it in a
database built from reference genomes. Which pieces are stored decides how
large the database is and how well closely related genomes are told apart.
This repository turns genomes into sets of k-mer values in many different
ways and measures how well each way separates four bacterial species, three
of them close relatives. The study compares 75,764 settings: contiguous
k-mers, masked k-mers, Kraken 2 minimizers, spaced k-mers and their
combinations, with k from 10 to 40. A second experiment tests whether a spaced
pattern should be stored and looked up at every offset (frame) of a window.

The repository has two parts. `src/kraken_alt_hash/` is a command-line
pipeline that works with any of its hash functions. `benchmark/` is the study
itself: a fast numpy engine for the `encode2bit` values of every setting, the
Slurm scripts used to run it, and the analysis. The results of the study are in
`study_results/`.

## Contents

| Path | Contents |
|---|---|
| `src/kraken_alt_hash/` | the package: k-mer extraction, hash functions, masks, minimizers, Jaccard matrices, and the numpy engine of the benchmark |
| `src/test_hashing.py`, `src/test_benchmark.py` | 269 tests (`pytest src`) |
| `benchmark/` | the benchmark and the frame experiments, their Slurm scripts, and `benchmark/README.md` with every detail of the settings and outputs |
| `benchmark/settings.tsv` | the 75,764 settings of the study, one row each |
| `data/test/` | the 8 genomes of the study (gzipped FASTA, about 1.5 MB each) |
| `results/mt_mf/` | comparison of the four hash functions in the pipeline (tables) |
| `study_results/tables/` | metrics of every setting, scored by Jaccard and by containment, and of the frame experiments |
| `study_results/figures/` | figures of the study |
| `study_results/frame_query_grid/` | matrices and metrics of the frame experiments, one folder per pattern |
| `study_results/scripts/` | the scripts that draw the figures from the tables |

The 75,764 Jaccard matrices themselves (about 600 MB) are not included. They
can be recomputed with the benchmark (see [Reproducing the study](#reproducing-the-study)).

## Installation

```bash
conda env create -f environment.yml      # creates the environment "hashing" (Python 3.12)
conda activate hashing
pip install --no-deps --no-build-isolation -e .
pytest src                                # 269 tests
```

The package needs `numpy`, `pandas` and `mmh3`. The tests also use `pytest`
and `scikit-learn`, the plots `matplotlib` and `seaborn`. All of them are in
`environment.yml`.

Two genome files have a colon in their names (`Ref_E.coli_O157:H.fna.gz` and
`Test_E.coli_O157:H.fna.gz`). Windows does not allow colons in file names, so
unpack the archive on Linux or macOS, or with a tool that renames the files,
and keep the `Ref_` / `Test_` prefixes and species names matching.

## The pipeline

Three scripts, run one after another. Each can be called as
`python -m kraken_alt_hash.<name>` or as `python <name>.py` from
`src/kraken_alt_hash/`.

```bash
python -m kraken_alt_hash.kmer_split -k 30 -f data/test/*.fna.gz -o out/kmers/
python -m kraken_alt_hash.kmer2hash  -H murmur3 -f out/kmers/*_kmers.txt -o out/tables/
python -m kraken_alt_hash.kmer_infer -r out/tables/Ref_*.csv -t out/tables/Test_*.csv -o out/jaccard.csv
```

All three read their input line by line and stop with an error when an input
file is missing, so a matrix is never written from incomplete genomes.

### Step 1: kmer_split.py, genomes to k-mers

| Option | Meaning |
|---|---|
| `-f FILES` | input genomes, gzipped FASTA (`.fna.gz`) |
| `-o DIR` | output folder; one `<name>_kmers.txt` per genome |
| `-k N` | k-mer size: the number of bases a k-mer uses |
| `-g BASES GAP` | spaced k-mer: BASES used positions, then GAP skipped ones, repeated until `-k` bases are used (`-k 4 -g 2 1` reads `11011`, 5 positions) |
| `--all-frames` | with `-g`: write every frame of the pattern for every window (see below) |

Every k-mer is canonical: the k-mer and its reverse complement are both read
and the smaller one is kept, so a genome and its reverse complement give the
same k-mers. Lowercase bases count as uppercase. A window that contains any
base other than A, C, G or T gives no k-mer, also when that base sits at a
skipped position. k-mers never span two FASTA records.

Frames. A spaced pattern with BASES = X and GAP = Y can be laid over a window
at X + Y offsets. With `--all-frames` the window is L = k · (X + Y) / X
positions long (k must be a multiple of X), and frame f uses the positions p
with (p + f) mod (X + Y) < X. Every frame uses exactly k bases:

| `-k 4 -g 2 1`, window of 6 | positions | k-mer of `ACGTAC` |
|---|---|---|
| frame 0 | `110110` | `ACTA` |
| frame 1 | `101101` | `AGTC` |
| frame 2 | `011011` | `CGAC` |

Frame 2 is frame 0 moved one base along the genome, so over a whole genome only
X of the X + Y frames give new k-mers. Each frame is made canonical on its own.

Output. A header line `K-mer size: N`, with `-g` a line `Spaced pattern: ...`,
then one k-mer per line. With `--all-frames` the header also has
`Window length: L` and `Columns: kmer phase record position`, and each line has
four tab-separated columns: the k-mer, its frame, the 0-based record number and
the 0-based start of the window.

### Step 2: kmer2hash.py, k-mers to hash tables

| Option | Meaning |
|---|---|
| `-f FILES` | `_kmers.txt` files of step 1 |
| `-o DIR` | output folder; one `<name>.csv` hash table per input |
| `-H NAME` | hash function: `murmur3`, `encode2bit`, `polynomial_hash` or `hash_family` |
| `-s POS ...` | mask: 0-based positions of the k-mer left out before hashing |
| `-m L N` | minimizer mode: N minimizers of length L per k-mer |
| `-O ORDER` | how l-mers are ranked to pick the minimizer: `lex` (default), `hash` or `kraken2` |
| `--mask-first` | with `-O kraken2` and `-s`: mask the l-mers before ranking them, as Kraken 2 applies its spaced seed (default: rank the unmasked l-mers and mask only the chosen one) |
| `-p N` | number of functions of `hash_family` (required for it, ignored otherwise) |
| `-S SEED` | seed of `hash_family`, default 0; tables are comparable only when hashed with the same seed |
| `-n N` | hash N times and report the time per file (speed test) |

The hash functions:

| `-H` | Value of a k-mer |
|---|---|
| `encode2bit` | 2 bits per base (A = 0, C = 1, G = 2, T = 3) read as one integer. Different k-mers of the same length always get different values. |
| `murmur3` | 128-bit MurmurHash3 (x64 variant, seed 0) of the k-mer text, as an unsigned integer |
| `polynomial_hash` | polynomial hash with base 5 modulo the Mersenne prime 2^61 - 1 (A, C, G, T = 1 to 4) |
| `hash_family` | a tuple of `-p` functions ((a·x + b) mod (2^61 - 1)) mod 2^32 of the `encode2bit` value, with a and b drawn at random from the seed `-S` |

A masked k-mer removes its skipped positions from both strands before choosing
the smaller one, so the same pattern is applied whichever strand the read came
from. With `-O kraken2` every l-mer is made canonical and ranked by its
`encode2bit` value XOR the Kraken 2 toggle mask `0xe37e28c4271b5a2d`, as in
Kraken 2; this order needs `-m L 1`. The `lex` order prefers A-rich l-mers;
`hash` ranks by the 32-bit murmur3 of the l-mer.

Output. One or more `#` comment lines that record the hash function (and the
seed of `hash_family`), the header `Hash,OrganismID`, then one row per distinct
value.

### Step 3: kmer_infer.py, hash tables to a Jaccard matrix

| Option | Meaning |
|---|---|
| `-r FILES` | reference hash tables |
| `-t FILES` | test hash tables |
| `-o FILE` | output CSV: rows are the tests, columns the references |

A hash table counts as a set of values. The Jaccard similarity of two tables
is the number of shared values over the number of values in either.

### Scoring a matrix

`benchmark/matrix_metrics.py --matrices out/jaccard.csv --out metrics/` scores
a matrix of `kmer_infer.py` as a classifier, with the metrics described under
[Scores](#scores). Genome files must be named `Ref_<species>` and
`Test_<species>`, with exactly one reference per test species.

## The benchmark

The pipeline writes every k-mer to disk and is too slow for tens of thousands
of settings. `benchmark/encode2bit_benchmark.py` computes the same
`encode2bit` values in numpy: each genome is held in memory as one array and
hashed in chunks, and only the Jaccard matrices and per-genome statistics are
written. For every setting it equals `kmer_split.py` + `kmer2hash.py -H
encode2bit` with the options stored in `settings.tsv`; the tests check this,
and `--verify-bp` checks it again at run time on part of every genome. A
pattern can use up to 64 bases.

### Settings

`make_settings.py` writes `settings.tsv`. A setting reads a window of `span`
bases and keeps `weight` of them (`pattern` is a 0/1 string over the window).

| Approach | Families | Settings | What is read |
|---|---|---|---|
| contiguous | `standard` | 31 | every base of a k-mer, k = 10 to 40 |
| masked | `prefix`, `suffix`, `kraken2`, `random` | 2,280 | a k-mer with m = 1 to k/2 positions left out: the first m, the last m, Kraken 2's seed template `1^(k-2m)(01)^m`, or 3 random sets of m |
| minimizer | `minimizer` | 309 | the Kraken 2 minimizer of length l = k - 1 down to k - 10 in each k-mer |
| masked minimizer | `mask_then_minimizer`, `minimizer_then_mask` | 35,334 | every mask on the l-mer, applied before the l-mers are ranked (as Kraken 2 does) or only to the chosen one |
| spaced | `gap` | 2,770 | `kmer_split.py -g A B` with A = 1 to 20 used and B = 1 to 5 skipped bases, k = 10 to 40 |
| spaced and masked | `gap_mask` | 35,040 | every mask on the k used bases of a spaced pattern, for k = 15, 20, 25, 30 and 35 |

For masks and minimizers the span is k; for spaced patterns k is the number of
used bases before masking, and the span is longer. Random masks come from a
seeded generator (`--random-seed`, default 0), so the same table is produced
every time. `make_settings.py` options: `--k`, `--minimizer-drop`,
`--random-draws`, `--random-seed`, `--gap-bases`, `--gap-sizes`,
`--gap-mask-k`, `-o`.

### Running it

```bash
cd benchmark
python make_settings.py -o settings.tsv
python encode2bit_benchmark.py --settings settings.tsv --refs ../data/test/Ref_*.fna.gz \
    --tests ../data/test/Test_*.fna.gz --out results_check --only k25_standard k25_gap_2_1
```

`encode2bit_benchmark.py` options: `--settings`, `--refs`, `--tests`, `--out`,
`--only ID ...` (run only these settings), `--workers N` (settings computed at
the same time, one process each), `--task-id` and `--num-tasks` (split the
table between array tasks), `--verify-bp N` and `--overwrite`. A finished
setting is skipped, so an interrupted run continues where it stopped. A setting
that fails is reported and the others still run.

On a Slurm cluster:

```bash
GENOME_DIR=<genomes> RESULTS_DIR=<results> ./submit.sh
```

`submit.sh` sends an array of tasks and an analysis job that starts after
them. The defaults give each task 8 cores with 4 GB each
(`CPUS_PER_TASK`), about 100 settings per core (`SETTINGS_PER_TASK`) and at
most 4 tasks at a time (`MAX_RUNNING`). Submitting again computes only the
missing settings. On one cluster node a setting took 20 s (up to 32 used bases)
to 37 s (40 bases); all 75,764 settings need about 445 CPU hours.
`run_check.sbatch` runs a few settings of every family first.

Outputs: `results/jaccard/<setting_id>.csv` (the matrix, written last and
atomically) and `results/stats/<setting_id>.tsv` (valid windows, distinct
values and time per genome).

### Analysis

| Script | Output |
|---|---|
| `classification_metrics.py --results R --settings S --out A/metrics` | `metrics.csv` (one row per setting), `per_test.csv`, distributions per family, the best settings, `missing_settings.txt` |
| `summary_heatmap.py --results R --settings S --out A/heatmaps` | change of each setting against the contiguous k-mer of the same k (`--baseline k`) or the same number of used bases (`--baseline weight`); `summary_<metric>.png` for masks and minimizers, `gap_grid_<metric>.png` for spaced patterns |
| `matrix_metrics.py` | the same metrics for matrices of `kmer_infer.py` |
| `mt_mf_run.py`, `mt_mf_metrics.py` | the four hash functions and the modes of the pipeline (standard, mask, minimizer, both, spaced) run through the three pipeline steps, with the table size and the time of every configuration |

### Frame experiments

| Script | What it measures |
|---|---|
| `frame_query_benchmark.py` | the database of each reference holds all X + Y frames of a spaced pattern, the test genome is queried with frame 0; scored by containment |
| `frame_query_all_benchmark.py` | the same database; the test genome is queried with all frames, window by window. `hit`: a window counts when any frame is found. `soft`: the share of its frames found |
| `frame_jaccard_benchmark.py` | every genome, reference and test, holds all frames; scored by Jaccard like the benchmark settings |
| `frame_query_grid.py` | collects the per-pattern folders into `grid.csv` and X × Y heatmaps |
| `frame_query_plot.py` | MT against 1 - MF of the frame variants, optionally over all benchmark settings |

Options shared by the three experiments: `--refs`, `--tests`, `--out`,
`--weight` (used bases, default 30) and `--gaps X_Y ...`; the first two also
take `--hashes encode2bit murmur3`. On Slurm, `submit_frame_query_grid.sh` runs
all three for every pattern of the grid (`X_VALUES`, `Y_VALUES`, `WEIGHT`, at
most 8 tasks at a time) and then `frame_query_grid.py`.

`benchmark/README.md` documents every column of every output.

## Methods of the study

### Genomes

Four reference genomes and four test genomes of the same species, in
`data/test/`: *Escherichia coli* K-12, *E. coli* O157:H7, *Shigella sonnei*
and *Pseudomonas aeruginosa*. *P. aeruginosa* is the outgroup. *S. sonnei*
belongs to the *E. coli* species complex, which makes it the hardest test.

### Values

Each genome becomes the set of canonical `encode2bit` values of one setting.
For a pattern over a window, the value is the smaller of the encoded used bases
of the window and of its reverse complement. Windows with ambiguous bases are
skipped, as in the pipeline.

### Scores

For every setting, every test genome is compared with every reference by the
Jaccard similarity, which gives a 4 × 4 matrix. From the matrix:

| Score | Definition |
|---|---|
| MT | mean similarity of a test genome to its own reference (higher is better) |
| MF | mean similarity of a test genome to the other references (lower is better) |
| separation | MT - MF |
| margin of a test | similarity to its own reference minus the highest similarity to another reference; positive when the test is assigned correctly |
| close min margin | the smallest margin of the three *E. coli* / *Shigella* tests, leaving out the outgroup. The main score of the study. |
| top-1 accuracy | share of tests whose own reference has the highest similarity |

The `close_*` columns leave out the outgroup, which every setting separates
easily. As a check, every matrix was also converted to containment,
C = |test ∩ reference| / |test|, from the Jaccard value and the number of
distinct values of each genome: |T ∩ R| = J (|T| + |R|) / (1 + J). This
conversion was checked against an independent containment count of the frame
experiment and agrees to 7 decimals.

### Frame experiments

30 spaced patterns X_Y with X = 1, 2, 3, 5, 6 and 10 used bases (the weight 30
must be a multiple of X) and Y = 1 to 5 skipped bases. For each pattern the
frames were stored in the reference database, looked up in the query, or both.
When only one side holds all frames, its set is larger than the other, which
lowers the Jaccard similarity whatever the genomes; those two experiments are
therefore scored by containment, and the experiment with all frames on both
sides by Jaccard.

### Computation

The benchmark ran as a Slurm array, at most 4 tasks at a time, each task
computing several settings in parallel; the frame experiments ran as one task
per pattern. Every setting was checked against the package code at run time on
the first 20,000 bases of a test genome (`--verify-bp`). The 269 tests compare
the numpy engine with the command-line pipeline on small genomes, including
strand symmetry, ambiguous bases, lowercase input and multi-record FASTA
files.

## Results

All 75,764 settings finished. Figures are in `study_results/figures/`, and
every number below can be found in `study_results/tables/metrics_jaccard.csv`
unless stated otherwise.

### All approaches share one trade-off curve

![MT against 1 - MF of all settings](study_results/figures/mt_vs_1mf_by_approach.png)

Each point is one setting: MT on the x axis, 1 - MF on the y axis, so better
settings lie higher and further left. The contiguous k-mers (black) form a
curve from k = 10 at the lower right to k = 40 at the top. The other approaches
lie on the same curve: among the settings whose MT is within the range of the
contiguous k-mers, the median distance from the curve at equal MT is between
-0.0008 and +0.0001 for each approach. Masks and minimizers move a setting
along the curve and do not lift it above. `mt_vs_1mf_facets.png` shows one
approach per panel.

### Longer contiguous k-mers separate better

| k | 10 | 12 | 15 | 20 | 25 | 30 | 35 | 40 |
|---|---|---|---|---|---|---|---|---|
| close min margin | 0.033 | 0.232 | 0.358 | 0.402 | 0.436 | 0.464 | 0.489 | 0.511 |
| distinct values per genome (millions) | 0.48 | 2.79 | 4.94 | 5.20 | 5.21 | 5.22 | 5.23 | 5.23 |

MT falls slowly with k (0.97 to 0.87) and close MF falls fast (0.96 to 0.35).
Below about 13 bases the possible values run out: a genome of 5 Mbp has only
0.48 million distinct 10-mers, so unrelated genomes share many of them by
chance. Between k = 30 and 40 each extra base adds about 0.005 to the margin,
and the margin had not levelled off at k = 40, the longest contiguous k-mer
tested.

### Spaced k-mers act like longer k-mers

The best of all 75,764 settings is the spaced k-mer `k40_gap_1_4`: 40 used
bases, one used and four skipped, over a window of 196 bases. Its close min
margin is 0.538, against 0.511 for the contiguous 40-mer. At equal weight the
median spaced pattern is 0.002 to 0.003 above the contiguous k-mer and the best
0.02 to 0.027 above. A spaced k-mer of weight 35 (0.515) already matches the
contiguous 40-mer, and so does a spaced and masked one of weight 34 (0.513).
The best spaced k-mers have lower MT and MF than any contiguous k-mer tested,
so they continue the curve beyond k = 40. These best patterns were chosen on
the same genomes they are scored on.

### Skipping a codon position costs separation

Four patterns, 1_2, 2_1, 1_5 and 2_4, use fewer than three bases per period of
3 or 6, so they read the same one or two codon positions along the whole
window. Over weights 20 to 40 they average -0.016 against the contiguous k-mer
of the same weight, while all other spaced patterns average +0.004. Patterns
with the same period that read all three positions, such as 3_3, 4_2 and 5_1,
behave like the rest. Most of a bacterial genome codes for protein, which
probably explains the effect, but this was not tested directly. They form the
branches below the curve in the figure.

### Minimizers shrink the table at a small cost

Means over k = 20 to 40, against the contiguous k-mer of the same k:

| k - l | 1 | 2 | 3 | 4 | 5 | 10 |
|---|---|---|---|---|---|---|
| table size, % of the contiguous k-mer | 68 | 51 | 41 | 34 | 29 | 15 |
| change of close min margin | -0.004 | -0.009 | -0.014 | -0.020 | -0.026 | -0.080 |

The loss is about what the shorter l-mer itself would cost; at equal weight
minimizers equal or slightly beat the contiguous l-mer (+0.001 to +0.007).
Kraken 2's default, k = 35 with l = 31, keeps 1.70 million values per genome,
a third of the 5.23 million 35-mers, with a margin of 0.473: below 35-mers
(0.489) and slightly above 31-mers (0.470).

### Masks

At the same k each masked position costs about 0.005 of margin, about one base
of k. At the same number of used bases, prefix masks are equal to contiguous
k-mers, and suffix, Kraken 2-pattern and random masks are 0.003 to 0.004
better, because their used bases cover a longer window. Kraken 2's default
with its seed mask (`k35_mask_then_minimizer_31_kraken2_7`, 7 of 31 positions
masked, weight 24) has a margin of 0.436 and 1.75 million values; a contiguous
24-mer has 0.429. The mask raises MT (0.879 to 0.890) but MF rises more.
Kraken 2 masks to tolerate sequencing errors and mutations in reads, which a
comparison of whole genomes cannot show. The order hardly matters: masking
before choosing the minimizer minus masking after has a mean of -0.0014, and
masking first wins in 35% of 6,990 matched pairs.

### Classification is easy; one genome pair sets the margin

Every setting with 10 or more used bases assigns all four test genomes to
their own reference. The 1,306 settings that misassign a genome all use 9
bases or fewer. The pair *S. sonnei* test against the *E. coli* K-12 reference
sets the smallest margin in 74,080 of the 75,764 settings. Jaccard matrix of
the contiguous 35-mer:

| test \ reference | *E. coli* K-12 | *E. coli* O157:H7 | *P. aeruginosa* | *S. sonnei* |
|---|---|---|---|---|
| *E. coli* K-12 | 0.986 | 0.361 | <0.001 | 0.432 |
| *E. coli* O157:H7 | 0.354 | 0.913 | <0.001 | 0.328 |
| *P. aeruginosa* | <0.001 | <0.001 | 0.686 | <0.001 |
| *S. sonnei* | 0.426 | 0.329 | <0.001 | 0.915 |

### The ranking holds under containment

`study_results/tables/metrics_containment.csv` scores every setting by
containment. The close min margin ranks the settings almost exactly as with
Jaccard (Spearman 0.9998). 9 of the top 10 settings are the same, 86 of the top
100 and 955 of the top 1,000, and `k40_gap_1_4` is the best under both. Values
are smaller: 0.378 for the contiguous 40-mer and 0.417 for the best setting.
All approaches again lie on one curve
(`containment_mt_vs_1mf_by_approach.png`), and the codon-skipping patterns
again fall below it (-0.010 against +0.005).

| close min margin | Jaccard | containment |
|---|---|---|
| contiguous 40-mer | 0.511 | 0.378 |
| best: spaced 1_4, weight 40 | 0.538 | 0.417 |
| Kraken 2 default (k = 35, l = 31) | 0.473 | 0.338 |
| contiguous 35-mer / 31-mer | 0.489 / 0.470 | 0.355 / 0.335 |
| Kraken 2 default with seed mask | 0.436 | 0.302 |
| contiguous 24-mer | 0.429 | 0.296 |
| minimizer, k - l = 1 / 5 / 10 | -0.004 / -0.026 / -0.080 | -0.004 / -0.024 / -0.070 |
| settings with a misassigned test | 1,306 (weight up to 9) | 5,114 (weight up to 10) |

Containment misassigns more short settings because it divides only by the size
of the test: when short k-mers run out of values, a larger reference collects
more chance matches. From 11 used bases on, every setting assigns all tests
correctly under both scores.

### Frames: frame 0 is enough

Results of the 30 patterns at weight 30 are in `study_results/frame_query_grid/`
and `study_results/tables/frame_jaccard_metrics.csv`.

| Experiment | Size or cost | Change against frame 0 | Score |
|---|---|---|---|
| all frames in the database, frame 0 in the query | database X times larger (41 MB to 406 MB per genome at X = 10); built a median 7.5 times slower | min margin at most 0.0006, MT at most +0.0002 | containment |
| all frames in the query, `hit` | X + Y lookups per window; a median 6.9 times slower | MT +0.025 to +0.032, MF +0.062 to +0.113, min margin -0.105 to -0.214 | containment per window |
| all frames in the query, `soft` | X + Y lookups per window | within 0.001 of frame 0 | containment per window |
| all frames on both sides | each genome's set X times larger | MT -0.0004 to +0.0001, MF -0.0006 to +0.0001, close min margin -0.00004 to +0.0008 | Jaccard |

![All-frames patterns on the Jaccard curve](study_results/figures/mt_vs_1mf_all_frames.png)

A frame that starts in a gap is frame 0 one base later, and the other frames
match only by chance, so storing them adds memory and no matches. Querying all
frames with the `hit` rule raises false matches about three times as much as
true ones. With all frames on both sides, every pattern stays on its frame-0
point (rings in the figure); with frame 0 on both sides the matrices equal the
benchmark settings `k30_gap_X_Y` exactly. All four tests are assigned
correctly in every variant. The times come from tasks that shared cluster
nodes, so only their order of magnitude is reliable.

### Hash functions

`results/mt_mf/metrics.csv` runs the four hash functions of the pipeline with
k = 30 and the same modes. `encode2bit`, `murmur3`, `polynomial_hash` and
`hash_family` give the same scores in every mode, so collisions play no part
on these genomes. They differ in hashing time and in the size of the table
files.

## Limitations

- Four species with one test genome each; the ranking rests mostly on the
  *S. sonnei* / *E. coli* K-12 pair.
- The best spaced patterns were chosen on the same genomes they are scored on,
  so their advantage is probably smaller on new genomes.
- Contiguous k-mers stop at k = 40, before the end of the spaced curve.
- Whole assembled genomes were compared, not reads with sequencing errors,
  which is where Kraken 2 expects masks to help.

## Reproducing the study

```bash
cd benchmark
GENOME_DIR=../data/test RESULTS_DIR=<results> ANALYSIS_DIR=<analysis> ./submit.sh
GENOME_DIR=../data/test RESULTS_DIR=<frames> ./submit_frame_query_grid.sh
```

Without Slurm, run `encode2bit_benchmark.py` with `--task-id` and
`--num-tasks` on any number of machines, then `classification_metrics.py` and
`summary_heatmap.py` on the results folder. The same inputs give
byte-identical matrices and metrics; only the timing columns change between
runs.

The figures of `study_results/figures/` are drawn from the tables:

```bash
cd study_results/scripts
python plot_approaches.py ../tables/metrics_jaccard.csv ../figures --frames ../frame_query_grid/jaccard_all
python plot_approaches.py ../tables/metrics_containment.csv ../figures --score containment
python project_figures.py ../tables/metrics_jaccard.csv ../frame_query_grid/jaccard_all ../figures
PYTHONPATH=../../benchmark python containment_metrics.py <results> ../tables/metrics_containment.csv
```

The last line needs the Jaccard matrices of the benchmark (`<results>`, with
its `settings.tsv`).

## Files in study_results

| File | Contents |
|---|---|
| `tables/metrics_jaccard.csv` | one row per setting: its columns of `settings.tsv`, MT, MF, separation, margins, accuracy, ROC AUC, `close_*` scores, distinct values and time |
| `tables/metrics_containment.csv` | the same scores from containment |
| `tables/frame_jaccard_metrics.csv` | the 30 patterns with frame 0 and with all frames on both sides (Jaccard) |
| `frame_query_grid/grid.csv`, `grid.png` | the frame experiments per pattern: changes of MT, MF and min margin, and of database and query size |
| `frame_query_grid/query1/`, `query_all/`, `jaccard_all/` | matrices and metrics of each experiment, one folder per pattern |
| `figures/mt_vs_1mf_by_approach.png`, `mt_vs_1mf_facets.png` | all settings by approach, Jaccard |
| `figures/containment_mt_vs_1mf_*.png` | the same, containment |
| `figures/mt_vs_1mf_all_frames.png` | all settings with the all-frames patterns |
| `figures/methods_settings_frames.png`, `trade_off_all_frames.png`, `key_settings.png` | figures of the course slides |
| `figures/benchmark_analysis/` | distributions per family, MT against MF, the best settings |
| `figures/heatmaps_same_k/`, `heatmaps_same_weight/` | change of every setting against the contiguous k-mer of the same k or the same number of used bases |

## References

- Wood DE, Lu J, Langmead B. Improved metagenomic analysis with Kraken 2.
  Genome Biology 20, 257 (2019).
- Brejová B, Brown DG, Vinař T. Optimal spaced seeds for homologous coding
  regions. Journal of Bioinformatics and Computational Biology (2004).

## License

MIT, see [LICENSE](LICENSE).
