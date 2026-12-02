# encode2bit masking / spaced k-mer benchmark

Compares contiguous k-mers (k = 10–40) with masked k-mers, Kraken 2
minimizers (alone and with masks) and spaced k-mers (alone and with masks)
under `encode2bit` hashing. For every setting, a Test × Ref Jaccard matrix is
computed and then scored as a classifier. The summary heatmaps show how each
setting differs from the standard k-mer.

Only the Jaccard matrices and small per-genome statistics are stored. K-mers
and hash tables never touch the disk.

| File | Purpose |
|---|---|
| `make_settings.py` | writes `settings.tsv`, the list of settings to test |
| `settings.tsv` | 75,764 default settings (regenerate with `make_settings.py`) |
| `encode2bit_benchmark.py` | settings → `results/jaccard/<id>.csv` + `results/stats/<id>.tsv` |
| `classification_metrics.py` | adapted `multiclass_f1.py`: metrics table + plots |
| `summary_heatmap.py` | adapted `gap_heatmap.py`: differences from the standard k-mer |
| `bench_analysis.py` | shared loading / metric code of the two analysis scripts |
| `run_benchmark.sbatch`, `run_analysis.sbatch`, `submit.sh`, `run_check.sbatch` | Slurm |
| `frame_query_benchmark.py` | spaced k-mers with all frames in the database and one frame in the query, scored by containment |
| `frame_query_plot.py` | MT vs (1 − MF) of those variants |
| `frame_query_grid.py` | both frame-query experiments over a grid of gap patterns: one table and X × Y heatmaps |
| `frame_jaccard_benchmark.py` | spaced k-mers with all frames on both sides, scored by Jaccard like the settings |
| `matrix_metrics.py` | metrics of Jaccard matrices of a manual `kmer_infer.py` run |

## Settings

A setting reads a window of `span` bases and stores the canonical
`encode2bit` value of some of them. `pattern` is a 0/1 string: `1` = base
used, `0` = base skipped (0-based positions, as in `kmer2hash.py -s`).
Without a minimizer the pattern lies over the window, and the value is
`min(encode2bit(sample(window)), encode2bit(sample(rc(window))))`. Every row
stores the equivalent `kmer_split.py` + `kmer2hash.py -H encode2bit` options
in `split_args` / `hash_args`, and the benchmark computes exactly their values.

Every mask is defined on n bases and masks m = 1..n/2 of them. n is the
k-mer (mask families), the minimizer length l (minimizer families) or the k
used bases of a spaced k-mer (`gap_mask`):

| Mask | Masked positions | Per n |
|---|---|---|
| `prefix_m` | the first m (5′ end) | n/2 |
| `suffix_m` | the last m (3′ end) | n/2 |
| `kraken2_m` | `1^(n−2m)(01)^m`, the Kraken 2 seed template (`kraken2-build`: l = 31, m = 7) | n/2 |
| `random_m_d` | 3 different random sets of m positions, d = 0, 1, 2 (`--random-draws`) | 3 · n/2 |

A random mask comes from `random.Random` seeded with `--random-seed` (default
0), n and m, so it does not change when other k values are generated. The
pattern column records it.

| Family | Setting | Per k | Default k |
|---|---|---|---|
| `standard` | contiguous k-mer, the baseline | 1 | 10–40 |
| `prefix`, `suffix`, `kraken2`, `random` | a mask on the k-mer (n = k) | 6 · k/2 | 10–40 |
| `minimizer` | Kraken 2 minimizer of length l = k−1 .. k−10 (`--minimizer-drop`, l ≥ 1) | 10 | 10–40 |
| `mask_then_minimizer` | every mask on the l-mers before they are ranked (Kraken 2's spaced seed, `--mask-first`) | Σ over l of 6 · l/2 | 10–40 |
| `minimizer_then_mask` | every mask on the chosen l-mer | as above | 10–40 |
| `gap` | spaced k-mer `kmer_split.py -g A B`, A = 1..20 with A < k, B = 1..5 | ≤ 100 | 10–40 |
| `gap_mask` | every mask on the k used bases of a `gap` pattern | ≤ 100 · 6 · k/2 | 15, 20, 25, 30, 35 (`--gap-mask-k`) |

Default counts: standard 31, prefix / suffix / kraken2 380 each, random 1,140,
minimizer 309, mask_then_minimizer and minimizer_then_mask 17,667 each, gap
2,770, gap_mask 35,040.

**Minimizers.** Of the k − l + 1 l-mers of a k-mer, each is made canonical
(the smaller of its two strands, masked on both strands first if the mask
comes first), and the one with the smallest value XOR the Kraken 2 toggle
mask `0xe37e28c4271b5a2d` is kept (`kmer2hash.py -m <l> 1 -O kraken2`). The
XOR keeps the choice from favouring A-rich l-mers. A minimizer row has
`span` = k, the pattern over the l-mer, `minimizer` = l and `mask_order`
`mask_first` or `minimizer_first` (empty without a mask).

**More than 32 used bases.** k = 33–40 (and l = 33–39) do not fit one 64-bit
word. The engine stores two words as a 16-byte big-endian string, equal to
the Python integer that `encode2bit` returns. These settings take about three
times as long.

For the mask and minimizer families span = k. For `gap` and `gap_mask`, k is
the weight before masking and the span is longer. A ≥ k is left out: it has
no gap inside the k-mer and equals `standard`. Other ranges:
`python make_settings.py --help`.

The first run used 5,321 settings for k = 20–30, with the families `single`
(one masked position), `ends`, `periodic` and published spaced seeds (`seed`,
Břinda et al. 2015, seed-Kraken). These are no longer generated. The
`settings.tsv` kept with those results describes them, and the analysis still
reads them.

## Running

On the cluster, once:

```bash
conda env create -f environment.yml      # from the repository root
conda activate hashing
pip install --no-deps --no-build-isolation -e .
```

Submit the benchmark and the analysis that follows it:

```bash
cd benchmark
GENOME_DIR=/path/to/genomes RESULTS_DIR=/scratch/$USER/e2b_results ./submit.sh
```

`GENOME_DIR` must contain `Ref_<species>.fna.gz` and `Test_<species>.fna.gz`.
Tests are matched to references by the `<species>` part. Other variables:
`SETTINGS`, `ANALYSIS_DIR`, `CONDA_ENV`, `CPUS_PER_TASK` (settings an array
task runs at the same time, one process each, default 8, with 4 GB of memory
per core), `SETTINGS_PER_TASK` (default 100 per core, which gives 95 array
tasks of about 30 minutes for the default table), `NUM_TASKS` (sets the
number of tasks directly), `MAX_RUNNING` (array tasks running at the same
time, default 4, so the defaults use 32 cores and 128 GB), and `OUTGROUP` for
the analysis job. Edit the `#SBATCH` partition/account lines if your cluster
needs them. Where the limit is on cores rather than on jobs,
`CPUS_PER_TASK=2 MAX_RUNNING=16` gives the same speed.

Finished settings are skipped, so after failed or timed-out tasks, run
`./submit.sh` again. Failed settings are listed at the end of the task's `.err`
log.

To check that everything works before a full run (a few minutes; add
`--workers 4` to run four settings at a time):

```bash
python encode2bit_benchmark.py --settings settings.tsv \
    --refs ../data/test/Ref_*.fna.gz --tests ../data/test/Test_*.fna.gz --out results_check \
    --only k25_standard k25_prefix_3 k25_random_3_0 k35_minimizer_31 k35_mask_then_minimizer_31_kraken2_7 \
           k35_minimizer_then_mask_31_kraken2_7 k25_gap_2_1 k25_gap_mask_2_1_prefix_3 k40_standard
```

On the cluster, `sbatch run_check.sbatch` (from `benchmark/`) runs the same
settings and `k40_gap_1_5` on a compute node with 6 cores, with the defaults
of `submit.sh` and the same variables. Its log `e2b_check_<job id>.out` lists
the seconds of every setting, and its results count toward a full run into
the same `RESULTS_DIR`.

Cost measured on the 8 test genomes (5–6.5 Mbp each):

- Per setting, < 1.5 GB RAM and about 12 s with up to 32 used bases, 15 s
  (`minimizer`, `mask_then_minimizer`) to 25 s (`minimizer_then_mask`) with
  a minimizer, and ~45 s with 33–40 used bases.
- ~350 CPU hours for the 75,764 default settings, one at a time. A cluster
  node running 6 at a time took ~20 s for a setting of up to 32 bases and
  ~37 s for 40 bases, ~445 CPU hours in all: ~14 hours on 32 cores (the
  defaults).
- The results take ~150 MB in ~150,000 small files.

## Outputs

`results/`

- `jaccard/<id>.csv`: Jaccard matrix, rows = tests, columns = refs (same layout as `kmer_infer.py`)
- `stats/<id>.tsv`: per genome: valid windows, distinct values (hash-table size), seconds

`analysis/metrics/` (`classification_metrics.py`)

- `metrics.csv`: one row per setting, ranked by `close_min_margin` (`--sort-by`)
- `per_test.csv`: per setting and test genome: true ref, best other ref, margin, correct
- `top_facet_heatmap.png`, `top_margins.png`, `top_roc.png`: the top 20 settings plus the standard k-mers
- `mt_vs_mf.png`, `families_<metric>.png`: all settings; metric vs parameter, one line per k

`analysis/heatmaps/` (`summary_heatmap.py`, baseline = standard k-mer with the same k)
and `analysis/heatmaps_same_weight/` (baseline = standard k-mer with as many
used bases; for weights below 20 no baseline is available)

- `delta_summary.csv`: per setting: value, baseline value and change of each metric
- `delta_cells.csv`: per setting and cell: Jaccard, baseline Jaccard, change
- `summary_<metric>.png`: masks and seeds, rows = settings, columns = k
- `gap_grid_<metric>.png`: spaced k-mers, one A × B panel per k

### Metrics

- **MT / MF**: mean same-species / different-species Jaccard.
- **separation**: MT − MF.
- **margin** (per test): J(true ref) − max J(other ref). `min_margin` > 0 means every test is classified correctly.
- **top1_accuracy, macro_precision/recall/f1**: each test is assigned to its most similar reference.
- **roc_auc, average_precision, best_f1**: all cells treated as a binary "same species?" problem.
- **`close_*`**: the same metrics without the outgroup (`--outgroup`, default `aeruginosa`). The distant species makes MF and the AUC look good for every setting.
- **mean_abs_diff** (heatmaps): mean |J(setting) − J(baseline)| over all cells.

## All frames in the database, one frame in the query

`frame_query_benchmark.py` is a separate, small experiment (it does not use
`settings.tsv`). A gap pattern gX_Y (`kmer_split.py -g X Y`) repeats X used
bases and Y skipped bases. A window of L = weight · (X + Y) / X positions holds
a whole number of repeats (L = 60, 45, 40 and 90 for g1_1, g2_1, g3_1 and g1_2
with weight 30). Frame f takes the positions p of the window with
(p + f) mod (X + Y) < X, so every frame has the same number of used bases (the weight):

| g2_1, weight 6, L = 9 | Positions | Canonical on |
|---|---|---|
| frame 0 | `110110110` | `11011011`, the pattern of `kmer_split.py -k 6 -g 2 1` |
| frame 1 | `101101101` | `101101101` |
| frame 2 | `011011011` | `11011011`, one position further on |

A frame is made canonical on the positions between its first and last used
base, as in `kmer_split.py --all-frames` (see the main README).

- **Database** (reference genome): the hash values of all X + Y frames of every
  window of L positions, as `kmer_split.py --all-frames` writes them.
- **Query** (test genome): frame 0 only, one hash per position, as `kmer_split.py -g X Y` works.
- **Baseline**: the database of `kmer_split.py -g X Y` (frame 0 at every position).
- **Control**: contiguous k-mers with k = the weight (default 30).

A database with several frames is larger than the query, which lowers the
Jaccard similarity whatever the genomes are. The variants are therefore scored
by containment, `C[i, j] = |H(test_i) ∩ DB(ref_j)| / |H(test_i)|`, and MT, MF,
separation, margins and top-1 accuracy are computed from the C matrix with the
definitions of the [Metrics](#metrics) section.

```bash
python frame_query_benchmark.py --refs ../data/test/Ref_*.fna.gz --tests ../data/test/Test_*.fna.gz \
    --out ../results/gapped/query1                    # --weight 30 --gaps 1_1 2_1 3_1 1_2 --hashes encode2bit murmur3
python frame_query_plot.py --metrics ../results/gapped/query1/metrics.csv \
    --benchmark-metrics <ANALYSIS_DIR>/metrics/metrics.csv --out ../results/gapped/query1/mt_vs_mf.png
```

Outputs in `--out`:

- `containment/<pattern>_<database>_<hash>.csv`: C matrix, rows = tests, columns = refs.
- `metrics.csv`: one row per pattern, database (`one_frame` or `all_frames`) and hash function:

| Column | Meaning |
|---|---|
| `weight`, `span` | used bases and length of the query pattern (frame 0 without the skipped end positions) |
| `window_length` | length of the database window: L for `all_frames`, the span for `one_frame` |
| `frames`, `distinct_frames` | X + Y, and how many of these patterns differ once the skipped end positions are removed |
| `db_size`, `db_megabytes` | distinct hash values of a reference database and their size in memory (8 bytes per `encode2bit` value, 16 per `murmur3` value), mean over the references |
| `query_size` | distinct hash values of a test genome, mean over the tests |
| `db_build_seconds` | k-mer extraction and hashing of all frames of one reference, mean over the references |
| `query_seconds` | extraction and hashing of one test genome plus its lookups in every database, mean over the tests |
| `MT`, `MF`, `separation`, `mean_margin`, `min_margin`, `top1_accuracy` | as in [Metrics](#metrics), with C in place of the Jaccard similarity |

The two time columns are the only values that change between runs. They are
wall-clock times: compare them only within one run on an otherwise idle
machine. The default run takes about 30 minutes and 1.6 GB of memory for the
8 test genomes on a desktop, most of it in the per-k-mer `murmur3` calls.

`frame_query_plot.py` draws MT against 1 − MF. `--benchmark-metrics` (the
`metrics.csv` of `classification_metrics.py`) adds a panel with all benchmark
settings behind the variants. These are scored by the Jaccard similarity, which
is never higher than C, so the two groups of points must not be ranked against
each other. `--benchmark-results` with `--settings` (the results folder of
`encode2bit_benchmark.py` and its `settings.tsv`) draws that panel with the
settings scored by containment instead, all on one scale. C is derived from
each Jaccard matrix and the `distinct_values` of `stats/<setting_id>.tsv`:
`|T ∩ R| = J (|T| + |R|) / (1 + J)` and `C = |T ∩ R| / |T|`. A `one_frame`
variant then lies on the benchmark setting of its pattern (`g3_1` at weight 30
on `k30_gap_3_1`). Every setting of `--settings` must have results.

```bash
python frame_query_plot.py --metrics ../results/gapped/query1/metrics.csv \
    --benchmark-results <RESULTS_DIR> --settings <RESULTS_DIR>/settings.tsv \
    --out ../results/gapped/query1/mt_vs_mf_containment.png
```

Reading the results:

- **Frames that start in the gap add nothing.** Such a frame is frame 0 moved
  along the genome, and the database is built from every position. Only X of
  the X + Y frames are different patterns: g1_1 and g1_2 have one, so their
  two databases are identical. g2_1 has two and g3_1 three.
- **The other frames match a frame-0 query only by chance.** A value of
  another frame equals a query value only when two different sets of positions
  spell the same bases. On `data/test` the extra frames of g2_1 and g3_1 change
  C in the 7th decimal place, while the database is 2 and 3 times larger.
- **Mirror-image frames.** Frames 1 and 2 of g3_1 are each other's mirror
  image: on every window both choose between the same two sets of positions,
  one frame reading a set on the forward strand and the other on the reverse
  strand. Their values differ, so both are stored, but they sample the same bases.
- **The hash function does not change C** unless two k-mers collide. The
  `murmur3` values are the 128-bit hashes of the k-mers behind the `encode2bit`
  values, so both give the same matrices. They differ in size and time only.
- **Containment is not comparable with Jaccard.** C is never lower than the
  Jaccard similarity of the same two genomes. The benchmark settings (Jaccard)
  and these variants (containment) must not be ranked against each other. The
  control is scored both ways for this reason.
- **Whole genomes as queries.** The queries are the test genomes. Reads are
  hashed the same way (one frame-0 hash per position), but per-read
  classification is not measured here.

## All frames in the database and in the query

`frame_query_all_benchmark.py` uses the same databases (all X + Y frames of
every window of L positions) and changes the query. The test genome is scored
window by window, the window moving one position at a time:

| Query | Looked up per window | Score of the window |
|---|---|---|
| `one_frame` | frame 0: 1 hash, the query of the section above | 1 if it is in the database |
| `all_frames`, score `hit` | all X + Y frames | 1 if at least one frame is in the database |
| `all_frames`, score `soft` | all X + Y frames | share of the frames in the database (0 to 1) |

`C[i, j]` is the mean score of the windows of test i in the database of
reference j. It counts positions of the query. The section above counts
distinct hash values, so its numbers differ slightly from the `one_frame` rows
here; the two query modes are compared within this table only. MT is the share
of positions matched in the true reference (sensitivity) and MF the share
matched in another reference (false matches).

```bash
python frame_query_all_benchmark.py --refs ../data/test/Ref_*.fna.gz --tests ../data/test/Test_*.fna.gz \
    --out ../results/gapped/query_all                 # --weight 30 --gaps 1_1 2_1 3_1 1_2 --hashes encode2bit murmur3
```

Outputs in `--out`:

- `containment/<pattern>_<query>_<score>_<hash>.csv`: C matrix, rows = tests, columns = refs.
- `metrics.csv`: one row per pattern, query, score and hash function:

| Column | Meaning |
|---|---|
| `weight`, `window_length`, `frames` | used bases, L, and the frames looked up per window (1 or X + Y) |
| `db_size` | distinct hash values of a reference database, mean over the references |
| `query_windows` | windows (positions) of a test genome, mean over the tests |
| `query_hashes` | hash values looked up for a test genome: `query_windows` · `frames` |
| `query_distinct` | distinct k-mers among them, mean over the tests |
| `query_seconds` | extraction, hashing and lookup of one test genome in every database, mean over the tests |
| `MT`, `MF`, `separation`, `mean_margin`, `min_margin`, `top1_accuracy` | as in [Metrics](#metrics), with C in place of the Jaccard similarity |

`query_seconds` is the only value that changes between runs. Every distinct
k-mer of a query is hashed once, however often it occurs, and a query is
hashed once for all databases.

### Reading the results

The 8 genomes of `data/test`, weight 30, `encode2bit` (`murmur3` gives the same
matrices). "Frame 0" is the query of the section above, "all frames" the `hit`
score. Sensitivity is MT and the false matches are MF.

| Pattern | Query | Hashes per window | Distinct k-mers of a query | MT | MF | MT − MF | min margin | Top-1 | Query, s |
|---|---|---|---|---|---|---|---|---|---|
| k30 | contiguous | 1 | 5,286,549 | 0.9230 | 0.2785 | 0.6445 | 0.338 | 1.0 | 3.6 |
| g1_1 | frame 0 | 1 | 5,297,242 | 0.9209 | 0.2717 | 0.6492 | 0.350 | 1.0 | 3.4 |
| g1_1 | all frames | 2 | 5,297,246 (× 1.0) | 0.9455 | 0.3341 | 0.6115 | 0.245 | 1.0 | 18.4 |
| g2_1 | frame 0 | 1 | 5,287,916 | 0.9228 | 0.2847 | 0.6382 | 0.329 | 1.0 | 13.1 |
| g2_1 | all frames | 3 | 10,576,030 (× 2.0) | 0.9505 | 0.3745 | 0.5760 | 0.166 | 1.0 | 11.5 |
| g3_1 | frame 0 | 1 | 5,290,828 | 0.9223 | 0.2760 | 0.6463 | 0.342 | 1.0 | 3.7 |
| g3_1 | all frames | 4 | 15,872,872 (× 3.0) | 0.9473 | 0.3465 | 0.6008 | 0.224 | 1.0 | 36.5 |
| g1_2 | frame 0 | 1 | 5,295,378 | 0.9221 | 0.2945 | 0.6276 | 0.314 | 1.0 | 3.2 |
| g1_2 | all frames | 3 | 5,295,386 (× 1.0) | 0.9514 | 0.3862 | 0.5650 | 0.136 | 1.0 | 8.8 |

- The `hit` rule raises the sensitivity by 0.025 to 0.029 and the false
  matches by 0.062 to 0.092, so MT − MF and the smallest margin fall for every
  pattern. Every test genome is still assigned to its own reference.
- For X = 1 the frames of a window are the k-mers of neighbouring positions,
  so the query has no new k-mers. The scores still change, because a window
  now counts as matched when any of its X + Y positions matches.
- The `soft` score equals the frame-0 query to four decimals (g3_1: MT 0.9222,
  MF 0.2759): every frame alone matches as often as frame 0, so averaging the
  frames changes nothing and costs X + Y lookups per window.
- The number of looked-up hashes grows X + Y times, the number of distinct
  k-mers to hash X times. The times were measured once on a desktop that was
  swapping (the g2_1 pair shows the size of the noise); with `murmur3` the
  all-frames query took 1.2 to 3.4 times as long as the frame-0 query.

The frame-0 query stays the default: the all-frames query buys about 3
points of sensitivity with 6 to 9 points of false matches and a smaller margin.

## All frames against frame 0 over a grid of gap patterns

The two experiments above, run for every gap pattern gX_Y of a grid. Each
pattern is one run of each script with its own output folder, so an
interrupted grid is continued pattern by pattern, and `frame_query_grid.py`
collects the folders. The window needs a whole number of repeats, so the
weight must be a multiple of X: with weight 30, X = 1, 2, 3, 5, 6 and 10.

```bash
for x in 1 2 3 5 6 10; do for y in 1 2 3 4 5; do
    python frame_query_benchmark.py --refs ../data/test/Ref_*.fna.gz --tests ../data/test/Test_*.fna.gz \
        --hashes encode2bit --gaps ${x}_${y} --out ../results/gapped/grid/query1/g${x}_${y}
    python frame_query_all_benchmark.py --refs ../data/test/Ref_*.fna.gz --tests ../data/test/Test_*.fna.gz \
        --hashes encode2bit --gaps ${x}_${y} --out ../results/gapped/grid/query_all/g${x}_${y}
done; done
python frame_query_grid.py --query1 ../results/gapped/grid/query1 \
    --query-all ../results/gapped/grid/query_all --out ../results/gapped/grid      # --hash encode2bit
```

A folder whose `metrics.csv` exists can be skipped when the loop is run
again. The largest pattern, g10_5 (15 frames, 10 distinct), takes about 25
minutes and 4.7 GB for the all-frames query on a desktop.

On a Slurm cluster, one array task runs both scripts for one pattern, and
`frame_jaccard_benchmark.py` of the next section, and a job after the array
runs `frame_query_grid.py`:

```bash
GENOME_DIR=<genomes> RESULTS_DIR=<results>/frame_query_grid ./submit_frame_query_grid.sh
# X_VALUES="1 2 3 5 6 10" Y_VALUES="1 2 3 4 5" WEIGHT=30 HASHES=encode2bit MAX_RUNNING=8
```

At most `MAX_RUNNING` (default 8, 64 GB in all) tasks run at a time. Patterns with results
are skipped, so submitting again computes only the missing ones. The script
refuses a weight that is not a multiple of every X. Each task asks for 8 GB
and 3 hours (`run_frame_query_grid.sbatch`).

Outputs in `--out`:

- `query1_metrics.csv`, `query_all_metrics.csv`: the `metrics.csv` of every
  folder in one table, the control once (from the first folder in name order).
  `query1_metrics.csv` can be drawn with `frame_query_plot.py`.
- `grid.csv`: one row per gap pattern.

| Column | Meaning |
|---|---|
| `pattern`, `X`, `Y`, `frames`, `distinct_frames` | the pattern, X + Y, and the frames that differ |
| `db_size_one`, `db_size_all` | distinct values of a reference database with frame 0 / with all frames |
| `query_distinct_one`, `query_distinct_all` | distinct k-mers of a query with frame 0 / with all frames |
| `<variant>_MT`, `<variant>_MF`, `<variant>_min_margin` | for `db_one`, `db_all` (database with frame 0 / all frames, query frame 0, distinct values) and `query_one`, `query_hit`, `query_soft` (all-frames database, query per window) |

- `grid.png`, `grid.svg`: rows X, columns Y. First row: database with all
  frames against frame 0; second row: all-frames query (`hit`) against frame 0.
  Columns: change of MT, MF and min margin, and how many times larger the
  database or the set of query k-mers gets.

## All frames on both sides, scored by Jaccard

The experiments above give only the reference all frames, so they are scored
by containment and cannot be ranked against the benchmark settings.
`frame_jaccard_benchmark.py` builds every genome, reference and test alike,
from the values of all X + Y frames of every window (as
`kmer_split.py --all-frames` + `kmer2hash.py -H encode2bit`) and scores the
Test × Ref Jaccard matrix, the score of `encode2bit_benchmark.py`. Each
pattern is also run with frame 0 only on both sides, whose matrix is that of
the benchmark setting `k<weight>_gap_X_Y`. Only `encode2bit` is used: the
hash function does not change the matrix unless two k-mers collide.

```bash
python frame_jaccard_benchmark.py --refs ../data/test/Ref_*.fna.gz --tests ../data/test/Test_*.fna.gz \
    --gaps 2_1 --out ../results/gapped/grid/jaccard_all/g2_1          # --weight 30
```

The grid on Slurm (`submit_frame_query_grid.sh`) runs it as the third step of
every array task and writes `RESULTS_DIR/jaccard_all/gX_Y/`; patterns with a
`metrics.csv` are skipped.

Outputs in `--out`:

- `jaccard/<pattern>_<variant>.csv`: Jaccard matrix, rows = tests, columns = refs.
- `stats/<pattern>_<variant>.tsv`: `genome`, `distinct_values`.
- `metrics.csv`: one row per pattern and variant (`one_frame`, `all_frames`):

| Column | Meaning |
|---|---|
| `weight`, `span` | used bases and length of frame 0 without the skipped end positions |
| `window_length`, `frames`, `distinct_frames` | the window (L for `all_frames`), its X + Y frames (1 for `one_frame`) and those that differ |
| `distinct_values` | distinct values of a genome, mean over all genomes |
| `MT`, `MF`, `separation`, ..., `close_*` | `bench_analysis.matrix_metrics` of the Jaccard matrix, outgroup `aeruginosa`, as in `metrics.csv` of `classification_metrics.py` |

### Reading the results

The 30 patterns of the grid at weight 30, on the 8 genomes of `data/test`:

- Frame 0 on both sides reproduces the matrices of the benchmark settings
  `k30_gap_X_Y` exactly.
- With all frames a genome has X times as many values (only X frames differ),
  but MT changes by −0.0004 to +0.0001, MF by −0.0006 to +0.0001 and the close
  min margin by −0.00004 to +0.0008 (median +0.0003), while one more base of k
  adds about +0.005. For X = 1 the two sets are identical. Every test genome
  is still assigned to its own reference.
- The patterns that never read one codon position (g1_2, g2_1, g1_5, g2_4)
  stay below the curve of the contiguous k-mers. The second frame of g2_1
  reads the position the first one skips, but every value still comes from
  one frame.

On the cluster a task took 2 to 16 minutes (the longest for X = 10) and at
most 4.5 GB.

## MT vs (1 − MF) of the pipeline configurations

The settings above use `encode2bit` and the numpy engine. `mt_mf_run.py` and
`mt_mf_metrics.py` compare the hash functions and modes of the package itself:
every configuration is one run of `kmer_split.py`, `kmer2hash.py` and
`kmer_infer.py` on the reference and test genomes.

| Mode | `kmer_split.py` | `kmer2hash.py` |
|---|---|---|
| `standard` | `-k 30` | `-H <hash>` |
| `s_7_14_21` | `-k 30` | `-H <hash> -s 7 14 21` |
| `m_25_1` | `-k 30` | `-H <hash> -m 25 1` |
| `both_m_25_1_s_7_14_21` | `-k 30` | `-H <hash> -m 25 1 -s 7 14 21` |
| `standard_g_X_Y` (one per `--gaps X_Y`) | `-k 30 -g X Y` | `-H <hash>` |

A configuration is named `<hash>_<mode>`. The hash functions are `murmur3`,
`encode2bit`, `polynomial_hash` and `hash_family` (with `-p 2`, see
`--family-size`, and the default seed 0).

```bash
python mt_mf_run.py --refs ../data/test/Ref_*.fna.gz --tests ../data/test/Test_*.fna.gz \
    --out ../results/mt_mf --gaps 1_1 2_1 3_1 1_2     # -k 30 --hashes ... --family-size 2 --work <folder>
python mt_mf_metrics.py --results ../results/mt_mf
```

`mt_mf_run.py` writes `configurations.tsv` (the record of the run: hash, mode
and the arguments of the steps) and `jaccard/<configuration>.csv`. It is a
plain Python text pipeline: a configuration of the 8 genomes of `data/test`
takes 10 to 20 minutes and up to 2.5 GB of memory, and the k-mer files and
hash tables take about 3 GB in `--work` (a temporary folder in `--out` by
default) until the matrix is written. A configuration whose matrix exists is
skipped, so an interrupted run is continued by the same command.

Before the matrix, `mt_mf_run.py` measures the tables and writes
`stats/<configuration>.tsv`, one row per genome (references, then tests):

| Column | Meaning |
|---|---|
| `configuration`, `genome` | the configuration and the genome file name without `.fna.gz` |
| `distinct_hashes` | rows of the hash table of `kmer2hash.py` (distinct hash values) |
| `table_bytes` | size of the hash-table file |
| `split_seconds`, `hash_seconds` | wall-clock seconds of `kmer_split.py` and `kmer2hash.py` for this genome |

The seconds include the start of the Python interpreter and the file I/O of
the step: the time a user waits for it. They are the only values that differ
between two runs with the same inputs.

`mt_mf_metrics.py` writes into the same folder:

- `metrics.csv`: one row per configuration.

| Column | Meaning |
|---|---|
| `configuration`, `hash`, `mode`, `parameters` | name and the arguments that define it |
| `MT`, `MF` | mean Jaccard similarity to the own reference / to the other references |
| `R` | macro recall when every test is assigned to its most similar reference |
| `mean_margin`, `min_margin`, `top1_accuracy` | as in [Metrics](#metrics) |
| `MT_<species>`, `MF_<species>` | the same two means for one test genome |
| `db_size`, `db_megabytes` | mean `distinct_hashes` and mean `table_bytes` / 10^6 of the reference tables (only with `stats/`) |
| `split_seconds`, `hash_seconds` | mean seconds of the two steps for a reference (only with `stats/`) |

- `mt_vs_1-mf.png` and `mt_vs_1-mf.svg`: on the left the mean over the species,
  one labelled point per group of configurations with the same MT and MF; on
  the right the same configurations for every species.
- `db_size_and_speed.png` and `db_size_and_speed.svg` (only with `stats/`):
  bars per mode and hash function, on the left the database size in millions
  of distinct hashes per reference, on the right the `kmer2hash.py` seconds
  per reference.

A results folder without `stats/` (made before the stats files existed) gets
the same `metrics.csv` as before and no second plot.

### Reading the results

The 8 genomes of `data/test`, k = 30. The four hash functions give the same
matrix in every mode (no difference in MT or MF), so a mode is one point.
"Report" is fig. 3.11 of the report of 04.10.2026.

| Mode | MT | 1 − MF | min margin | Top-1, R | Report MT | Report 1 − MF |
|---|---|---|---|---|---|---|
| `standard` | 0.8822 | 0.8000 | 0.464 | 1.0 | 0.882 | 0.800 |
| `s_7_14_21` | 0.8865 | 0.7915 | 0.449 | 1.0 | 0.886 | 0.792 |
| `m_25_1` | 0.8882 | 0.7863 | 0.440 | 1.0 | 0.888 | 0.786 |
| `both_m_25_1_s_7_14_21` | 0.8926 | 0.7764 | 0.422 | 1.0 | 0.893 | 0.777 |
| `standard_g_1_1` | 0.8790 | 0.8066 | 0.475 | 1.0 | 0.879 | 0.807 |
| `standard_g_2_1` | 0.8818 | 0.7941 | 0.454 | 1.0 | – | – |
| `standard_g_3_1` | 0.8811 | 0.8024 | 0.468 | 1.0 | 0.881 | 0.802 |
| `standard_g_1_2` | 0.8802 | 0.7837 | 0.432 | 1.0 | 0.880 | 0.784 |

- Mask and minimizer raise MT and MF together; only g1_1 and g3_1 lower the
  false similarity, at the price of a little MT.
- The report has `murmur3` 0.001 below the other hash functions in 1 − MF. It
  used a shorter murmur3; `-H murmur3` is now the 128-bit hash and has no
  collisions on these genomes.
- The species differ far more than the configurations: MT runs from 0.70
  (P. aeruginosa) to 0.99 (E. coli K-12), while the mean over the species
  moves by 0.014 between the configurations.

## Metrics of a matrix of `kmer_infer.py`

`matrix_metrics.py` scores Jaccard matrices of a manual pipeline run
(`kmer_split.py` → `kmer2hash.py` → `kmer_infer.py`) with the
[Metrics](#metrics) of the benchmark:

```bash
python matrix_metrics.py --matrices ../.out/jaccard.csv [...] --out ../.out/matrix_metrics [--outgroup aeruginosa]
```

A matrix is named after its file without `.csv`; two matrices with the same
name are an error, and so is a test genome without exactly one reference of
its species. Outputs in `--out`:

- `metrics.csv`: one row per matrix, in name order: `matrix` and the metrics
- `per_test.csv`: per matrix and test genome: true ref, best other ref, margin, correct
- `heatmap.png`: per species, the true Jaccard and 1 − the mean false Jaccard
- `margins.png`: the margins of every matrix

## Changes to the original scripts

`multiclass_f1.py` → `classification_metrics.py`

- **Ranking bug:** `score = MT / (1 − MF)` grows when MF grows, so worse separation ranked higher. It is replaced by `separation = MT − MF`.
- **Species matching:** the diagonal was `np.diag`, which assumes test i and ref i are the same species. It is now matched by name.
- **Real F1:** despite the name, no precision/recall/F1 was computed. Classification metrics, average precision and best-threshold F1 are added.
- **Outgroup:** `close_*` metrics are added.
- **Scale:** one table for all settings. The per-setting plots are kept only for the top settings, because there are thousands of settings.

`gap_heatmap.py` → `summary_heatmap.py`

- **Baseline:** each setting is compared with the standard k-mer of its own k, instead of one `base_hash` folder.
- **Layout:** each k's 400 gap settings are drawn as a 20 × 20 grid instead of 400 columns.
- **Names:** the old `margin` (close diagonal mean − close off-diagonal mean) is called `close_separation`, to avoid confusion with the per-test margin.

The example shell pipeline was not reused. Running `kmer_split.py` →
`kmer2hash.py` → `kmer_infer.py` writes ~150 MB of k-mers per genome and
spends minutes per genome in Python. For 75,764 settings × 8 genomes that is
tens of thousands of CPU hours. `encode2bit_benchmark.py` computes the same hash tables
with numpy (`kraken_alt_hash/pattern_kmers.py`). They are tested to be
identical to the package scripts (`src/test_benchmark.py`), and every setting
is re-checked against the package code on the first 20 kb of a genome while
the benchmark runs.

## Caveats when reading the results

- **Weight vs. genome size.** Masking lowers the number of used bases. With
  weight w there are only 4^w possible values. Below w ≈ 12 (4^12 ≈ 17 M) the
  tables saturate, and unrelated genomes share values by chance (e.g.
  `k20_prefix_10`, `periodic_2_*`). Compare with the same-weight heatmaps.
- **Non-palindromic patterns.** The canonical value compares the forward and
  reverse-complement samples of a window. For non-palindromic patterns these
  come from different positions. The value is strand-independent, but
  `single_i` and `single_(k-1-i)` are not exactly the same.
- **Near-duplicate settings.** `ends_a_a` gives the canonical (k−2a)-mer of
  the window centre. It differs from the standard (k−2a)-mer only in which
  windows are valid near N and record ends.
- **Exact duplicate settings.** In the first run, `k20_gap_20_20` =
  `k20_standard`, `single_0` = `prefix_1` and `single_(k-1)` = `suffix_1`.
  The current table leaves out gap patterns with A ≥ k. A random mask can
  still equal a prefix, suffix or Kraken 2 mask of the same n.
- **Short minimizers.** For k = 10–19 the minimizers go down to l = 1–9.
  Their tables saturate (see the weight caveat). They are in the table because
  the grid runs to k − 10.
- **Kraken 2 itself.** Kraken 2 masks the canonical l-mer and hashes the
  minimizer with MurmurHash3. Here both strands are masked before the smaller
  one is taken, as everywhere in this package, so the masked positions do not
  flip between the two ends of the l-mer. The `encode2bit` values are compared
  directly: the Jaccard similarity is the same for any hash without collisions.
- **Few test genomes.** With one test genome per species, accuracy and macro F1
  are mostly 1.0. Margins and separation are the informative metrics.
- **Seeds left out.** The CLARK-S seeds are published only as a figure, so they
  were not included in the first run. The PatternHunter seed (weight 11) was
  outside its k = 20–30.

## References

- Břinda K, Sykulski M, Kucherov G (2015). Spaced seeds improve k-mer-based metagenomic classification. *Bioinformatics* 31(22):3584–3592.
- Brejová B, Brown DG, Vinař T (2004). Optimal spaced seeds for homologous coding regions. *J Bioinform Comput Biol* 1(4):595–610.
- Wood DE, Lu J, Langmead B (2019). Improved metagenomic analysis with Kraken 2. *Genome Biology* 20:257. Seed template from `kraken2-build` (`construct_seed_template`).
- Ounit R, Lonardi S (2016). Higher classification sensitivity of short metagenomic reads with CLARK-S. *Bioinformatics* 32(24):3823–3825.
