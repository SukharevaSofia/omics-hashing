#!/usr/bin/env python3
"""
Jaccard matrices of the pipeline configurations of the MT vs (1 - MF) plot.

Every configuration is one run of the three pipeline steps on the reference
and test genomes, as a user would start them:

    kmer_split.py -k K [-g X Y]  ->  kmer2hash.py -H <hash> [-s ...] [-m ...]  ->  kmer_infer.py

    python mt_mf_run.py --refs ../data/test/Ref_*.fna.gz --tests ../data/test/Test_*.fna.gz \\
        --out ../results/mt_mf

Output in --out:
    configurations.tsv         one row per configuration: hash, mode, parameters, arguments of the steps
    stats/<configuration>.tsv  one row per genome: distinct_hashes (rows of its hash table), table_bytes
                               (size of the table file), split_seconds and hash_seconds
    jaccard/<configuration>.csv    matrix of kmer_infer.py (rows = tests, columns = references)

The seconds are the wall-clock time of one kmer_split.py or kmer2hash.py run
for one genome. They include the start of the Python interpreter and the file
I/O of the step: the time a user waits for it.

The modes are those of the report: standard, s_7_14_21 (mask), m_25_1
(minimizer), both, and standard with a gap pattern (--gaps). K-mer files and
hash tables are written below --work and deleted as soon as the matrix of
their configuration exists. A configuration whose matrix exists is skipped.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List

import pandas as pd

from encode2bit_benchmark import write_atomic

PACKAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "kraken_alt_hash")
HASHES = ["murmur3", "encode2bit", "polynomial_hash", "hash_family"]
MASK = ["7", "14", "21"]
MINIMIZER = ["25", "1"]
# mode -> arguments of kmer2hash.py, named as in the report
MODES = {
    "standard": [],
    "s_7_14_21": ["-s", *MASK],
    "m_25_1": ["-m", *MINIMIZER],
    "both_m_25_1_s_7_14_21": ["-m", *MINIMIZER, "-s", *MASK],
}
COLUMNS = ["configuration", "hash", "mode", "parameters", "split_args", "hash_args"]
STATS_COLUMNS = ["configuration", "genome", "distinct_hashes", "table_bytes", "split_seconds", "hash_seconds"]
SECONDS_DECIMALS = 3


def configurations(hashes: List[str], gaps: List[str], kmer_size: int, family_size: int) -> pd.DataFrame:
    """
    Table of the configurations: every hash in every mode of MODES and, for
    every gap 'X_Y', in the standard mode on spaced k-mers. kmer_size is -k of
    kmer_split.py, family_size is -p of kmer2hash.py for hash_family.
    """
    rows = []
    for hash_name in hashes:
        family = ["-p", str(family_size)] if hash_name == "hash_family" else []
        variants = [(mode, [], args) for mode, args in MODES.items()]
        variants += [(f"standard_g_{gap}", ["-g", *gap.split("_")], []) for gap in gaps]
        for mode, split_args, mode_args in variants:
            split = ["-k", str(kmer_size), *split_args]
            hash_args = ["-H", hash_name, *family, *mode_args]
            rows.append({"configuration": f"{hash_name}_{mode}", "hash": hash_name, "mode": mode,
                         "parameters": " ".join(split + family + mode_args),
                         "split_args": " ".join(split), "hash_args": " ".join(hash_args)})
    return pd.DataFrame(rows, columns=COLUMNS)


def run_step(script: str, *args: str) -> float:
    """ Run one pipeline script and return its wall-clock seconds; a failed step raises CalledProcessError """
    start = time.perf_counter()
    subprocess.run([sys.executable, os.path.join(PACKAGE, script), *args], check=True,
                   stdout=subprocess.DEVNULL)
    return time.perf_counter() - start


def genome_name(path: str) -> str:
    """ 'dir/Ref_E.coli_K-12.fna.gz' -> 'Ref_E.coli_K-12', the name kmer_split.py gives its output """
    return os.path.basename(path).split(".fna.gz")[0]


def table_rows(path: str) -> int:
    """ Number of rows of a hash-table CSV of kmer2hash.py: the lines without '#' minus the header Hash,OrganismID """
    with open(path) as f:
        lines = sum(1 for line in f if not line.startswith("#"))
    return lines - 1


def hash_genomes(row: Dict[str, str], kmer_dir: str, genomes: List[str], table_dir: str,
                 split_seconds: Dict[str, float]) -> pd.DataFrame:
    """
    Run kmer2hash.py of one configuration for every genome, one at a time so
    that each gets its own time, and return the stats table (STATS_COLUMNS),
    one row per genome. split_seconds: seconds of kmer_split.py per genome path.
    """
    stats = []
    for path in genomes:
        name = genome_name(path)
        seconds = run_step("kmer2hash.py", *row["hash_args"].split(),
                           "-f", os.path.join(kmer_dir, f"{name}_kmers.txt"), "-o", table_dir)
        table_file = os.path.join(table_dir, f"{name}.csv")
        stats.append({"configuration": row["configuration"], "genome": name,
                      "distinct_hashes": table_rows(table_file), "table_bytes": os.path.getsize(table_file),
                      "split_seconds": round(split_seconds[path], SECONDS_DECIMALS),
                      "hash_seconds": round(seconds, SECONDS_DECIMALS)})
    return pd.DataFrame(stats, columns=STATS_COLUMNS)


def run_configuration(row: Dict[str, str], kmer_dir: str, refs: List[str], tests: List[str], table_dir: str,
                      split_seconds: Dict[str, float], stats_file: str, matrix_file: str) -> None:
    """
    Hash the k-mer files of kmer_dir and write the stats table and then the
    Jaccard matrix of one configuration. split_seconds: seconds of
    kmer_split.py per genome path.
    """
    stats = hash_genomes(row, kmer_dir, refs + tests, table_dir, split_seconds)
    table = {path: os.path.join(table_dir, f"{genome_name(path)}.csv") for path in refs + tests}
    # kmer_infer.py keeps every table it is given in memory (about 0.6 GB for a
    # bacterial genome), so it is run for one test and one reference at a time
    cell_file = os.path.join(table_dir, "cell.csv")
    rows = []
    for test in tests:
        cells = []
        for ref in refs:
            run_step("kmer_infer.py", "-r", table[ref], "-t", table[test], "-o", cell_file)
            cells.append(pd.read_csv(cell_file, index_col=0))
            # the next pair writes its cell to the same file
            os.remove(cell_file)
        rows.append(pd.concat(cells, axis=1))
    # the matrix is written last: its presence marks the configuration as done
    write_atomic(stats_file, lambda f: stats.to_csv(f, sep="\t", index=False))
    write_atomic(matrix_file, lambda f: pd.concat(rows).to_csv(f))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refs", nargs="+", required=True, help="reference genomes (columns of the matrices)")
    p.add_argument("--tests", nargs="+", required=True, help="test genomes (rows of the matrices)")
    p.add_argument("--out", required=True, help="results folder")
    p.add_argument("--work", help="folder for k-mer files and hash tables (default: a temporary folder in --out)")
    p.add_argument("-k", "--kmer-size", type=int, default=30)
    p.add_argument("--hashes", nargs="+", default=HASHES, choices=HASHES)
    p.add_argument("--gaps", nargs="*", default=[], help="gap patterns X_Y for the standard mode, e.g. 1_1 3_1")
    p.add_argument("--family-size", type=int, default=2, help="-p of kmer2hash.py for hash_family")
    args = p.parse_args()

    refs, tests = sorted(args.refs), sorted(args.tests)
    os.makedirs(os.path.join(args.out, "jaccard"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "stats"), exist_ok=True)
    table = configurations(args.hashes, args.gaps, args.kmer_size, args.family_size)
    table.to_csv(os.path.join(args.out, "configurations.tsv"), sep="\t", index=False)

    work = args.work or tempfile.mkdtemp(prefix="work_", dir=args.out)
    os.makedirs(work, exist_ok=True)
    # one set of k-mer files serves all configurations with the same kmer_split.py arguments
    for split_args, rows in table.groupby("split_args", sort=False):
        todo = [row for row in rows.to_dict("records")
                if not os.path.exists(os.path.join(args.out, "jaccard", f"{row['configuration']}.csv"))]
        if not todo:
            continue
        kmer_dir = os.path.join(work, "kmers")
        split_seconds = {path: run_step("kmer_split.py", *split_args.split(), "-f", path, "-o", kmer_dir)
                         for path in refs + tests}
        for row in todo:
            table_dir = os.path.join(work, "tables")
            run_configuration(row, kmer_dir, refs, tests, table_dir, split_seconds,
                              stats_file=os.path.join(args.out, "stats", f"{row['configuration']}.tsv"),
                              matrix_file=os.path.join(args.out, "jaccard", f"{row['configuration']}.csv"))
            shutil.rmtree(table_dir)
            print(f"{row['configuration']}: done", flush=True)
        shutil.rmtree(kmer_dir)
    if not args.work:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
