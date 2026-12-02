#!/usr/bin/env python3
"""
Compute a Test x Ref Jaccard matrix of encode2bit hash tables for every
setting of a settings table (see make_settings.py).

K-mers and hash tables are kept in memory only; for every setting two small
files are written (atomically, so a killed job never leaves half a file):

    <out>/jaccard/<setting_id>.csv   Jaccard similarity, rows = tests, columns = refs
    <out>/stats/<setting_id>.tsv     per genome: valid windows, distinct values
                                     (hash table size), seconds

Settings whose Jaccard file exists are skipped, so a failed or timed-out job
can simply be resubmitted.

Hash tables are computed with kraken_alt_hash.pattern_kmers, which gives the
same values as kmer_split.py + kmer2hash.py -H encode2bit, with
-m <l> 1 -O kraken2 for settings with a minimizer (tested in
src/test_benchmark.py). By default each setting is additionally checked
against the package code on the first --verify-bp bases of the first test
genome; a mismatch is reported and the setting is not written.

    python encode2bit_benchmark.py --settings settings.tsv \\
        --refs genomes/Ref_*.fna.gz --tests genomes/Test_*.fna.gz --out results

Slurm array: task i runs the settings with row_number % num_tasks == i.
--task-id / --num-tasks default to SLURM_ARRAY_TASK_ID - SLURM_ARRAY_TASK_MIN
and SLURM_ARRAY_TASK_COUNT (0 and 1 outside Slurm). A task runs its settings
in --workers processes (default SLURM_CPUS_PER_TASK, 1 outside Slurm).
"""
import argparse
import csv
import gzip
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import pandas as pd

try:
    from kraken_alt_hash import hashing, kmer_split, pattern_kmers
except ImportError:  # run without installing the package
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from kraken_alt_hash import hashing, kmer_split, pattern_kmers

FASTA_EXT = re.compile(r"\.(fna|fa|fasta|fas|ffn)(\.gz)?$|\.gz$")


def genome_label(path):
    """ 'genomes/Ref_E.coli_K-12.fna.gz' -> 'Ref_E.coli_K-12' """
    return FASTA_EXT.sub("", os.path.basename(path))


def read_settings(path):
    """ Rows of a settings table (tab separated, '#' lines are comments) """
    with open(path) as f:
        rows = list(csv.DictReader((line for line in f if not line.startswith("#")), delimiter="\t"))
    if not rows:
        raise SystemExit(f"No settings in {path}")
    missing = {"setting_id", "pattern"} - set(rows[0])
    if missing:
        raise SystemExit(f"{path} lacks columns {sorted(missing)}")
    ids = [r["setting_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path} has duplicate setting ids")
    return rows


def write_atomic(path, write):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        write(f)
    os.replace(tmp, path)


def setting_values(row, codes):
    """
    Sorted distinct values of a genome (output of pattern_kmers.read_fasta)
    under one setting: the 0/1 pattern over the window, or, if the row has a
    minimizer length, over the l-mer of the Kraken 2 minimizer of every k-mer
    (span = k; mask_order 'mask_first' masks the l-mers before ranking them).
    """
    if row.get("minimizer"):
        return pattern_kmers.canonical_minimizers(codes, int(row["span"]), row["pattern"],
                                                  row["mask_order"] == "mask_first")
    return pattern_kmers.canonical_values(codes, row["pattern"])


def window_size(row):
    """ Bases a setting reads per value: the k-mer of a minimizer, else the pattern """
    return int(row["span"]) if row.get("minimizer") else len(row["pattern"])


def package_values(row, fasta):
    """
    Values of the package's own k-mer splitting and encode2bit hashing for a
    setting, as a list of (option string, set of values): every equivalent
    pipeline the setting has (a gap pattern also as kmer_split.py -g).
    """
    pattern = row["pattern"]
    zeros = [i for i, c in enumerate(pattern) if c == "0"]
    if row.get("minimizer"):
        mask_first = row["mask_order"] == "mask_first"
        values = {hashing.encode2bit(hashing.kraken2_minimizer(kmer, len(pattern), zeros, mask_first))
                  for kmer in kmer_split.split_kmers(fasta, int(row["span"]))}
        return [(f"kmer_split -k {row['span']} + {row['hash_args']}", values)]
    # kmer_split.py -k <span> + kmer2hash.py -H encode2bit -s <zeros>
    out = [(f"kmer_split -k {len(pattern)} + encode2bit -s",
            {hashing.encode2bit_masked(kmer, zeros) for kmer in kmer_split.split_kmers(fasta, len(pattern))})]
    if row.get("family") == "gap":
        a, b = (int(x) for x in row["param"].split("_"))
        out.append((f"kmer_split -g {a} {b} + encode2bit",
                    {hashing.encode2bit(kmer) for kmer in kmer_split.split_kmers(fasta, int(row["k"]), (a, b))}))
    return out


def verify(row, codes, n_bases):
    """
    Compare the fast hash table with the package's own k-mer splitting and
    encode2bit hashing on the first n_bases of a genome. Returns an error
    message or None.
    """
    seq = codes[:n_bases]
    got = set(pattern_kmers.as_ints(setting_values(row, seq)))
    with tempfile.TemporaryDirectory() as tmp:
        fasta = os.path.join(tmp, "prefix.fna.gz")
        with gzip.open(fasta, "wt") as f:
            f.write(">prefix\n" + pattern_kmers.decode(seq) + "\n")
        for options, expected in package_values(row, fasta):
            if got != expected:
                return f"differs from {options} ({len(got)} vs {len(expected)} values)"
    if not got:
        return f"no valid windows in the first {n_bases} bases, nothing verified"
    return None


def run_setting(row, genomes, refs, tests, out_dir, verify_bp):
    """ Hash all genomes for one setting and write its Jaccard matrix + stats """
    sid = row["setting_id"]
    if verify_bp > 0:
        error = verify(row, genomes[tests[0]], verify_bp)
        if error:
            raise RuntimeError(f"verification failed: {error}")

    tables, stats = {}, []
    for label, codes in genomes.items():
        start = time.perf_counter()
        tables[label] = setting_values(row, codes)
        stats.append({"setting_id": sid, "genome": label,
                      "valid_windows": pattern_kmers.count_valid_windows(codes, window_size(row)),
                      "distinct_values": len(tables[label]),
                      "seconds": round(time.perf_counter() - start, 3)})

    start = time.perf_counter()
    matrix = pd.DataFrame(index=tests, columns=refs, dtype=float)
    for t in tests:
        for r in refs:
            matrix.loc[t, r] = pattern_kmers.jaccard(tables[t], tables[r])
    jaccard_seconds = time.perf_counter() - start
    for s in stats:
        s["jaccard_seconds_total"] = round(jaccard_seconds, 3)

    write_atomic(os.path.join(out_dir, "stats", f"{sid}.tsv"),
                 lambda f: pd.DataFrame(stats).to_csv(f, sep="\t", index=False))
    # written last: its presence marks the setting as done
    write_atomic(os.path.join(out_dir, "jaccard", f"{sid}.csv"), lambda f: matrix.to_csv(f))


# the genomes of a process, set once by _set_genomes instead of being sent with every setting
_genomes = {}


def _set_genomes(genomes: dict) -> None:
    global _genomes
    _genomes = genomes


def _run_one(row: dict, refs: list, tests: list, out_dir: str, verify_bp: int) -> tuple:
    """ run_setting on the genomes of this process: (setting_id, seconds, error message or None) """
    start = time.perf_counter()
    try:
        run_setting(row, _genomes, refs, tests, out_dir, verify_bp)
        error = None
    except Exception as e:  # keep going, report at the end
        error = str(e)
    return row["setting_id"], time.perf_counter() - start, error


def run_settings(rows: list, genomes: dict, refs: list, tests: list, out_dir: str, verify_bp: int,
                 workers: int):
    """
    Run every setting of rows in `workers` processes. Yields (setting_id,
    seconds, error message or None) in the order of rows. Each setting reads
    only the genomes and writes only its own files, so the results do not
    depend on the number of workers.
    """
    args = (rows, repeat(refs), repeat(tests), repeat(out_dir), repeat(verify_bp))
    if workers == 1:
        _set_genomes(genomes)
        yield from map(_run_one, *args)
        return
    with ProcessPoolExecutor(workers, initializer=_set_genomes, initargs=(genomes,)) as pool:
        yield from pool.map(_run_one, *args)


def env_int(name, default):
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--settings", required=True, help="settings table from make_settings.py")
    p.add_argument("--refs", nargs="+", required=True, help="reference genomes (columns of the matrices)")
    p.add_argument("--tests", nargs="+", required=True, help="test genomes (rows of the matrices)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--task-id", type=int,
                   default=env_int("SLURM_ARRAY_TASK_ID", 0) - env_int("SLURM_ARRAY_TASK_MIN", 0))
    p.add_argument("--num-tasks", type=int, default=env_int("SLURM_ARRAY_TASK_COUNT", 1))
    p.add_argument("--only", nargs="+", help="run only these setting ids")
    p.add_argument("--workers", type=int, default=env_int("SLURM_CPUS_PER_TASK", 1),
                   help="settings run at the same time, one process each (default: SLURM_CPUS_PER_TASK or 1)")
    p.add_argument("--verify-bp", type=int, default=20000,
                   help="check each setting against the package code on this many bases (0 = off)")
    p.add_argument("--overwrite", action="store_true", help="recompute settings that already have results")
    args = p.parse_args()

    if not 0 <= args.task_id < args.num_tasks:
        p.error(f"--task-id {args.task_id} is not in 0..{args.num_tasks - 1}")
    if args.workers < 1:
        p.error(f"--workers must be at least 1, not {args.workers}")

    rows = read_settings(args.settings)
    if args.only:
        unknown = set(args.only) - {r["setting_id"] for r in rows}
        if unknown:
            p.error(f"unknown setting ids: {sorted(unknown)}")
        rows = [r for r in rows if r["setting_id"] in set(args.only)]
    rows = [r for i, r in enumerate(rows) if i % args.num_tasks == args.task_id]

    os.makedirs(os.path.join(args.out, "jaccard"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "stats"), exist_ok=True)
    todo = [r for r in rows if args.overwrite
            or not os.path.exists(os.path.join(args.out, "jaccard", f"{r['setting_id']}.csv"))]
    print(f"Task {args.task_id}/{args.num_tasks}: {len(rows)} settings, {len(rows) - len(todo)} already done, "
          f"{args.workers} workers", flush=True)
    if not todo:
        return

    refs = [genome_label(f) for f in args.refs]
    tests = [genome_label(f) for f in args.tests]
    paths = dict(zip(refs + tests, args.refs + args.tests))
    for labels, what in ((refs, "--refs"), (tests, "--tests")):
        if len(set(labels)) != len(labels):
            p.error(f"{what} contains two genomes with the same name")
    genomes = {}
    for label, path in paths.items():
        if not os.path.exists(path):
            p.error(f"genome not found: {path}")
        genomes[label] = pattern_kmers.read_fasta(path)
        print(f"  loaded {label}: {len(genomes[label]):,} bases", flush=True)

    failed = []
    results = run_settings(todo, genomes, refs, tests, args.out, args.verify_bp, args.workers)
    for n, (sid, seconds, error) in enumerate(results, 1):
        if error:
            failed.append(sid)
            print(f"[{n}/{len(todo)}] {sid}: FAILED: {error}", file=sys.stderr, flush=True)
        else:
            print(f"[{n}/{len(todo)}] {sid}: {seconds:.1f}s", flush=True)

    if failed:
        print(f"{len(failed)} settings failed: {' '.join(failed)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
