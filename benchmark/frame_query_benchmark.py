#!/usr/bin/env python3
"""
Spaced k-mers with all frames in the database and one frame in the query.

A gap pattern gX_Y (kmer_split.py -g X Y) repeats X used bases and Y skipped
bases. A window of L = weight * (X + Y) / X bases holds X + Y frames of the
pattern, each with the same number of used bases (the weight). Frame f takes
the positions p of the window with (p + f) mod (X + Y) < X:

    g2_1, weight 6, L = 9    frame 0   110110110
                             frame 1   101101101
                             frame 2   011011011

The database of a reference genome holds the hash values of all X + Y frames
of every window, as kmer_split.py --all-frames writes them. A query (test
genome) is hashed as the pipeline does it without that flag: frame 0 only,
one hash per position. A frame that starts in the gap is frame 0 moved along
the genome, so over all positions only X of the X + Y frames give different
values.

A database with several frames is larger than the query, which lowers the
Jaccard similarity whatever the genomes are. The test genomes are therefore
scored by containment,

    C[i, j] = |H(test_i) & DB(ref_j)| / |H(test_i)|

and MT, MF, separation, margins and top-1 accuracy (bench_analysis.py) are
computed from the C matrix. Every pattern is also run with frame 0 only in
the database, and contiguous k-mers of the same weight are the control.

    python frame_query_benchmark.py --refs ../data/test/Ref_*.fna.gz \\
        --tests ../data/test/Test_*.fna.gz --out ../results/gapped/query1

Outputs in --out:
    metrics.csv                             one row per pattern, database and hash
    containment/<pattern>_<database>_<hash>.csv   C matrix, rows = tests, columns = refs
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

import bench_analysis as ba
from encode2bit_benchmark import genome_label, write_atomic

try:
    from kraken_alt_hash import hashing, kmer_split, pattern_kmers
except ImportError:  # run without installing the package
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from kraken_alt_hash import hashing, kmer_split, pattern_kmers

MURMUR3_BYTES = 16  # hashing.murmur3 is the 128-bit MurmurHash3
DECODE_CHUNK = 1 << 18  # k-mers turned back into text at a time (~60 MB at weight 30)
BASES = np.frombuffer(b"ACGT", dtype=np.uint8)
METRICS = ["MT", "MF", "separation", "mean_margin", "min_margin", "top1_accuracy"]


def frame_patterns(n_bases: int, gap_size: int, weight: int) -> list[str]:
    """
    0/1 patterns of the n_bases + gap_size frames of the gap pattern
    (n_bases, gap_size) in the window of kmer_split.py -k weight --all-frames.
    Every pattern is as long as the window and has weight used bases. Frame 0
    without its trailing zeros is the pattern of kmer_split.py -k weight -g.
    """
    gap = (n_bases, gap_size)
    length = kmer_split.window_length(weight, gap)
    return ["".join("1" if pos in set(offsets) else "0" for pos in range(length))
            for offsets in kmer_split.frame_offsets(weight, gap)]


def murmur3_digests(values: np.ndarray, weight: int) -> np.ndarray:
    """
    murmur3 hashes of the k-mers behind canonical encode2bit values (values of
    pattern_kmers for a pattern of this weight), as 16-byte big-endian
    strings in the order of values.

    The smaller encode2bit value of the two strands is the lexicographically
    smaller k-mer, so decoding it gives the k-mer that kmer_split.py writes
    and the hash that kmer2hash.py -H murmur3 computes for it.
    """
    shifts = np.arange(2 * (weight - 1), -1, -2, dtype=np.uint64)  # first base = most significant
    digests = []
    for start in range(0, len(values), DECODE_CHUNK):
        chunk = values[start:start + DECODE_CHUNK]
        kmers = BASES[(chunk[:, None] >> shifts) & np.uint64(3)].tobytes().decode("ascii")
        digests.append(b"".join(hashing.murmur3(kmers[i:i + weight]).to_bytes(MURMUR3_BYTES, "big")
                                for i in range(0, len(kmers), weight)))
    return np.frombuffer(b"".join(digests), dtype=f"S{MURMUR3_BYTES}")


def murmur3_values(values: np.ndarray, weight: int) -> np.ndarray:
    """ Sorted distinct hashes of murmur3_digests (same arguments) """
    return pattern_kmers.sorted_unique(murmur3_digests(values, weight))


def hash_canonical(values: np.ndarray, weight: int, hash_name: str) -> np.ndarray:
    """ Sorted distinct hash values (encode2bit or murmur3) of the k-mers behind
    canonical encode2bit values (output of pattern_kmers.canonical_values for
    patterns of this weight) """
    if hash_name == "encode2bit":
        return values
    if hash_name == "murmur3":
        return murmur3_values(values, weight)
    raise ValueError(f"unknown hash function {hash_name!r}")


def hashed_values(codes: np.ndarray, pattern: str, hash_name: str) -> np.ndarray:
    """ Sorted distinct hash values (encode2bit or murmur3) of a genome (output
    of pattern_kmers.read_fasta) under a 0/1 pattern """
    return hash_canonical(pattern_kmers.canonical_values(codes, pattern), pattern.count("1"), hash_name)


def build_database(codes: np.ndarray, patterns: list[str], hash_name: str) -> np.ndarray:
    """
    Sorted distinct hash values of a genome under every pattern of patterns:
    the frames of a gap pattern (output of frame_patterns), or one pattern
    without zeros at its ends.

    All patterns are as long as the window. The zeros at the two ends of a
    frame only widen the window that has to be valid: the frame is applied
    without them to both strands of the bases it covers, as
    kmer_split.split_frames does. The k-mers of all frames are pooled before
    they are hashed, so a k-mer found by several frames is hashed once.
    """
    values = [pattern_kmers.canonical_values(codes, p.strip("0"), window_length=len(p), lead=p.index("1"))
              for p in patterns]
    return hash_canonical(pattern_kmers.sorted_unique(np.concatenate(values)), patterns[0].count("1"), hash_name)


def run_variant(genomes: dict, refs: list[str], tests: list[str], query_pattern: str,
                db_patterns: list[str], hash_name: str) -> tuple[pd.DataFrame, dict]:
    """
    Build one database per reference from db_patterns and look up every test
    genome hashed with query_pattern.

    Returns the containment matrix (rows = tests, columns = refs) and the
    database and query sizes and times, as means over the genomes.
    """
    databases, build_seconds = {}, []
    for ref in refs:
        start = time.perf_counter()
        databases[ref] = build_database(genomes[ref], db_patterns, hash_name)
        build_seconds.append(time.perf_counter() - start)

    matrix = pd.DataFrame(index=tests, columns=refs, dtype=float)
    query_sizes, query_seconds = [], []
    for test in tests:
        start = time.perf_counter()
        query = hashed_values(genomes[test], query_pattern, hash_name)
        for ref in refs:
            matrix.loc[test, ref] = pattern_kmers.containment(query, databases[ref])
        query_seconds.append(time.perf_counter() - start)
        query_sizes.append(len(query))

    db_sizes = [len(db) for db in databases.values()]
    megabytes = [db.nbytes / 1e6 for db in databases.values()]
    return matrix, {"db_size": round(np.mean(db_sizes)), "db_megabytes": round(np.mean(megabytes), 1),
                    "query_size": round(np.mean(query_sizes)),
                    "db_build_seconds": round(np.mean(build_seconds), 3),
                    "query_seconds": round(np.mean(query_seconds), 3)}


def variants(weight: int, gaps: list[str]) -> list[dict]:
    """ The control (contiguous k-mers of this weight) and, for every gap
    pattern 'X_Y', the database with frame 0 only and with all frames """
    rows = [{"pattern": f"k{weight}", "database": "one_frame", "query_pattern": "1" * weight,
             "db_patterns": ["1" * weight]}]
    for gap in gaps:
        n_bases, gap_size = (int(x) for x in gap.split("_"))
        frames = frame_patterns(n_bases, gap_size, weight)
        query_pattern = frames[0].rstrip("0")  # the pattern of kmer_split.py -g
        rows.append({"pattern": f"g{gap}", "database": "one_frame", "query_pattern": query_pattern,
                     "db_patterns": [query_pattern]})
        rows.append({"pattern": f"g{gap}", "database": "all_frames", "query_pattern": query_pattern,
                     "db_patterns": frames})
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
            name = f"{variant['pattern']}_{variant['database']}_{hash_name}"
            matrix, stats = run_variant(genomes, refs, tests, variant["query_pattern"],
                                        variant["db_patterns"], hash_name)
            write_atomic(os.path.join(args.out, "containment", f"{name}.csv"), lambda f: matrix.to_csv(f))
            metrics = ba.matrix_metrics(matrix)
            rows.append({"pattern": variant["pattern"], "database": variant["database"], "hash": hash_name,
                         "weight": args.weight, "span": len(variant["query_pattern"]),
                         "window_length": len(variant["db_patterns"][0]),
                         "frames": len(variant["db_patterns"]),
                         "distinct_frames": len({p.strip("0") for p in variant["db_patterns"]}),
                         **stats, **{m: metrics[m] for m in METRICS}})
            print(f"{name}: MT = {metrics['MT']:.4f}, MF = {metrics['MF']:.4f}, "
                  f"database of {stats['db_size']} values built in {stats['db_build_seconds']} s", flush=True)

    write_atomic(os.path.join(args.out, "metrics.csv"), lambda f: pd.DataFrame(rows).to_csv(f, index=False))
    print(f"Done. {len(rows)} variants saved to: {args.out}")


if __name__ == "__main__":
    main()
