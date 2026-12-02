#!/usr/bin/env python3
"""
Spaced k-mers with all frames on both sides, scored by the Jaccard similarity.

frame_query_benchmark.py puts the X + Y frames of a gap pattern gX_Y in the
database of a reference and queries frame 0 only. The database is then larger
than the query, so that run is scored by containment. Here every genome,
reference and test alike, is the set of the values of all frames of every
window, as kmer_split.py --all-frames + kmer2hash.py -H encode2bit give them.
Both sides are built the same way, so their Jaccard similarity is ranked on
the same scale as the settings of encode2bit_benchmark.py. Every pattern is
also run with frame 0 only on both sides, which is the benchmark setting
k<weight>_gap_X_Y.

    python frame_jaccard_benchmark.py --refs ../data/test/Ref_*.fna.gz \\
        --tests ../data/test/Test_*.fna.gz --out ../results/gapped/jaccard_all

Outputs in --out:
    metrics.csv                       one row per pattern and variant (one_frame, all_frames)
    jaccard/<pattern>_<variant>.csv   Jaccard matrix, rows = tests, columns = refs
    stats/<pattern>_<variant>.tsv     distinct values of every genome
"""
import argparse
import os
import sys

import pandas as pd

import bench_analysis as ba
import frame_query_benchmark as fq
from encode2bit_benchmark import genome_label, write_atomic

try:
    from kraken_alt_hash import pattern_kmers
except ImportError:  # run without installing the package
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from kraken_alt_hash import pattern_kmers

OUTGROUP = "aeruginosa"  # left out of the close_* metrics, as in classification_metrics.py


def frame_sets(weight: int, gap: str) -> dict:
    """
    The patterns of each variant of gap pattern 'X_Y' with weight used bases:
    'one_frame' is frame 0 as kmer_split.py -g X Y reads it, 'all_frames' all
    X + Y frames of the window (frame_query_benchmark.frame_patterns).
    """
    n_bases, gap_size = (int(x) for x in gap.split("_"))
    frames = fq.frame_patterns(n_bases, gap_size, weight)
    return {"one_frame": [frames[0].rstrip("0")], "all_frames": frames}


def jaccard_matrix(genomes: dict, refs: list[str], tests: list[str],
                   patterns: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """
    Jaccard matrix (rows = tests, columns = refs) of the encode2bit values of
    all patterns of every window (frame_query_benchmark.build_database), and
    the distinct values of every genome. The tests are built one at a time,
    so only the reference sets stay in memory.
    """
    databases = {ref: fq.build_database(genomes[ref], patterns, "encode2bit") for ref in refs}
    sizes = {ref: len(values) for ref, values in databases.items()}
    matrix = pd.DataFrame(index=tests, columns=refs, dtype=float)
    for test in tests:
        values = fq.build_database(genomes[test], patterns, "encode2bit")
        sizes[test] = len(values)
        for ref in refs:
            matrix.loc[test, ref] = pattern_kmers.jaccard(values, databases[ref])
    return matrix, pd.Series(sizes, name="distinct_values").rename_axis("genome")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refs", nargs="+", required=True, help="reference genomes (Ref_<species>.fna.gz)")
    p.add_argument("--tests", nargs="+", required=True, help="test genomes (Test_<species>.fna.gz)")
    p.add_argument("--out", required=True)
    p.add_argument("--weight", type=int, default=30, help="used bases of every pattern (default: 30)")
    p.add_argument("--gaps", nargs="+", default=["1_1", "2_1", "3_1", "1_2"],
                   help="gap patterns X_Y, as in kmer_split.py -g X Y (default: 1_1 2_1 3_1 1_2)")
    args = p.parse_args()
    for folder in ("jaccard", "stats"):
        os.makedirs(os.path.join(args.out, folder), exist_ok=True)

    genomes = {genome_label(path): pattern_kmers.read_fasta(path) for path in args.refs + args.tests}
    refs = sorted(genome_label(path) for path in args.refs)
    tests = sorted(genome_label(path) for path in args.tests)

    rows = []
    for gap in args.gaps:
        for variant, patterns in frame_sets(args.weight, gap).items():
            name = f"g{gap}_{variant}"
            matrix, sizes = jaccard_matrix(genomes, refs, tests, patterns)
            write_atomic(os.path.join(args.out, "jaccard", f"{name}.csv"), lambda f: matrix.to_csv(f))
            write_atomic(os.path.join(args.out, "stats", f"{name}.tsv"), lambda f: sizes.to_csv(f, sep="\t"))
            metrics = ba.matrix_metrics(matrix, OUTGROUP)
            rows.append({"pattern": f"g{gap}", "variant": variant, "weight": args.weight,
                         "span": len(patterns[0].strip("0")), "window_length": len(patterns[0]),
                         "frames": len(patterns), "distinct_frames": len({p.strip("0") for p in patterns}),
                         "distinct_values": round(sizes.mean()), **metrics})
            print(f"{name}: MT = {metrics['MT']:.4f}, MF = {metrics['MF']:.4f}, "
                  f"{round(sizes.mean())} distinct values per genome", flush=True)

    write_atomic(os.path.join(args.out, "metrics.csv"), lambda f: pd.DataFrame(rows).to_csv(f, index=False))
    print(f"Done. {len(rows)} variants saved to: {args.out}")


if __name__ == "__main__":
    main()
