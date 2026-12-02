#!/usr/bin/env python3
"""
Spaced k-mers with all frames in the database and all frames in the query.

The database of a reference genome is the one of frame_query_benchmark.py:
the hash values of all X + Y frames of the gap pattern gX_Y in every window of
L = weight * (X + Y) / X bases (kmer_split.py --all-frames). Here the query
(test genome) is scored window by window, the window moving one base at a time:

    query one_frame     frame 0 of the window is looked up (one hash per
                        position, the query of frame_query_benchmark.py)
    query all_frames    all X + Y frames of the window are looked up
        score hit       1 if at least one frame is in the database
        score soft      share of the frames found in the database (0 to 1)

    C[i, j] = mean score of the windows of test_i in DB(ref_j)

For one frame per window the two scores are the same number. C counts
positions, not distinct hash values as frame_query_benchmark.py does, so the
two query modes are compared here on the same windows and with the same rule.
MT, MF, separation, margins and top-1 accuracy (bench_analysis.py) are computed
from the C matrix: MT is the share of positions matched in the true reference
(sensitivity), MF the share matched in another reference (false matches).
Contiguous k-mers of the same weight are the control.

    python frame_query_all_benchmark.py --refs ../data/test/Ref_*.fna.gz \\
        --tests ../data/test/Test_*.fna.gz --out ../results/gapped/query_all

Outputs in --out:
    metrics.csv                                       one row per pattern, query, score and hash
    containment/<pattern>_<query>_<score>_<hash>.csv  C matrix, rows = tests, columns = refs
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import bench_analysis as ba
import frame_query_benchmark as fq
from encode2bit_benchmark import genome_label, write_atomic
from frame_query_benchmark import pattern_kmers

SCORES = ["hit", "soft"]


def frame_values(codes: np.ndarray, patterns: list[str]) -> np.ndarray:
    """
    Canonical encode2bit values of a genome (output of pattern_kmers.read_fasta)
    as an array of len(patterns) rows and one column per valid window: row f
    holds the values of patterns[f]. The patterns are frames of one gap pattern
    (output of frame_query_benchmark.frame_patterns) or one contiguous k-mer,
    all as long as the window.
    """
    return np.stack([pattern_kmers.window_values(codes, p.strip("0"), window_length=len(p), lead=p.index("1"))
                     for p in patterns])


def query_hashes(values: np.ndarray, weight: int, hash_name: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Hashes of the distinct k-mers of values (output of frame_values for
    patterns of this weight) and, in the shape of values, the index of the
    hash of every k-mer. A k-mer that occurs at several positions or in
    several frames is hashed once, and a query is hashed once for all databases.
    """
    distinct = pattern_kmers.sorted_unique(values.ravel())
    index = np.searchsorted(distinct, values)
    if hash_name == "encode2bit":
        return distinct, index
    if hash_name == "murmur3":
        return fq.murmur3_digests(distinct, weight), index
    raise ValueError(f"unknown hash function {hash_name!r}")


def lookup(hashes: np.ndarray, index: np.ndarray, database: np.ndarray) -> np.ndarray:
    """
    Boolean array of the shape of index: is the hash of this k-mer in the
    database? hashes and index are the output of query_hashes, database that
    of frame_query_benchmark.build_database for the same weight and hash function.
    """
    return pattern_kmers.found_in(hashes, database)[index]


def window_scores(found: np.ndarray) -> dict:
    """
    Mean scores of the windows of a query from found (output of lookup: one
    row per frame, one column per window):
      hit    share of the windows with at least one frame in the database
      soft   mean share of the frames of a window found in the database
    Both are 0 for a query without windows.
    """
    if found.shape[1] == 0:
        return {"hit": 0.0, "soft": 0.0}
    return {"hit": float(found.any(axis=0).mean()), "soft": float(found.mean())}


def run_query(genomes: dict, databases: dict, tests: list[str], patterns: list[str],
              hash_name: str) -> tuple[dict, dict]:
    """
    Look up the frames (patterns) of every window of every test genome in the
    database of every reference.

    Returns the C matrix of each score (rows = tests, columns = refs) and the
    number of windows, of looked-up hashes and of distinct k-mers of a query
    and its time, as means over the test genomes.
    """
    weight = patterns[0].count("1")
    matrices = {score: pd.DataFrame(index=tests, columns=list(databases), dtype=float) for score in SCORES}
    windows, distinct, seconds = [], [], []
    for test in tests:
        start = time.perf_counter()
        values = frame_values(genomes[test], patterns)
        hashes, index = query_hashes(values, weight, hash_name)
        for ref, database in databases.items():
            for score, value in window_scores(lookup(hashes, index, database)).items():
                matrices[score].loc[test, ref] = value
        seconds.append(time.perf_counter() - start)
        windows.append(values.shape[1])
        distinct.append(len(hashes))
    return matrices, {"query_windows": round(np.mean(windows)),
                      "query_hashes": round(np.mean(windows)) * len(patterns),
                      "query_distinct": round(np.mean(distinct)),
                      "query_seconds": round(np.mean(seconds), 3)}


def variants(weight: int, gaps: list[str]) -> list[dict]:
    """ The control (contiguous k-mers of this weight) and every gap pattern
    'X_Y' with the patterns of its database and of its query modes """
    rows = [{"pattern": f"k{weight}", "db_patterns": ["1" * weight], "queries": {"one_frame": ["1" * weight]}}]
    for gap in gaps:
        n_bases, gap_size = (int(x) for x in gap.split("_"))
        frames = fq.frame_patterns(n_bases, gap_size, weight)
        rows.append({"pattern": f"g{gap}", "db_patterns": frames,
                     "queries": {"one_frame": frames[:1], "all_frames": frames}})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refs", nargs="+", required=True, help="reference genomes (Ref_<species>.fna.gz)")
    p.add_argument("--tests", nargs="+", required=True, help="query genomes (Test_<species>.fna.gz)")
    p.add_argument("--out", required=True)
    p.add_argument("--weight", type=int, default=30,
                   help="used bases of every pattern = k of the control k-mers (default: 30)")
    p.add_argument("--gaps", nargs="+", default=["1_1", "2_1", "3_1", "1_2"],
                   help="gap patterns X_Y, as in kmer_split.py -g X Y (default: 1_1 2_1 3_1 1_2)")
    p.add_argument("--hashes", nargs="+", default=["encode2bit", "murmur3"], choices=["encode2bit", "murmur3"])
    args = p.parse_args()
    os.makedirs(os.path.join(args.out, "containment"), exist_ok=True)

    genomes = {genome_label(path): pattern_kmers.read_fasta(path) for path in args.refs + args.tests}
    refs = sorted(genome_label(path) for path in args.refs)
    tests = sorted(genome_label(path) for path in args.tests)

    rows = []
    for variant in variants(args.weight, args.gaps):
        for hash_name in args.hashes:
            databases = {ref: fq.build_database(genomes[ref], variant["db_patterns"], hash_name) for ref in refs}
            db_size = round(np.mean([len(db) for db in databases.values()]))
            for query, patterns in variant["queries"].items():
                matrices, stats = run_query(genomes, databases, tests, patterns, hash_name)
                # one frame per window: hit and soft are the same matrix
                for score in SCORES if len(patterns) > 1 else SCORES[:1]:
                    name = f"{variant['pattern']}_{query}_{score}_{hash_name}"
                    matrix = matrices[score]
                    write_atomic(os.path.join(args.out, "containment", f"{name}.csv"), lambda f: matrix.to_csv(f))
                    metrics = ba.matrix_metrics(matrix)
                    rows.append({"pattern": variant["pattern"], "query": query, "score": score, "hash": hash_name,
                                 "weight": args.weight, "window_length": len(patterns[0]),
                                 "frames": len(patterns), "db_size": db_size, **stats,
                                 **{m: metrics[m] for m in fq.METRICS}})
                    print(f"{name}: MT = {metrics['MT']:.4f}, MF = {metrics['MF']:.4f}, "
                          f"query in {stats['query_seconds']} s", flush=True)

    write_atomic(os.path.join(args.out, "metrics.csv"), lambda f: pd.DataFrame(rows).to_csv(f, index=False))
    print(f"Done. {len(rows)} rows saved to: {args.out}")


if __name__ == "__main__":
    main()
