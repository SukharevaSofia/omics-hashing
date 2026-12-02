#!/usr/bin/env python3
"""
Classification metrics of Jaccard matrices of a manual pipeline run.

A matrix is the output of kmer_infer.py: rows Test_<species>.csv, columns
Ref_<species>.csv. It is scored as a classifier with the metrics of
bench_analysis.matrix_metrics, like a setting of the encode2bit benchmark.
Its name is its file name without .csv; two matrices with the same name are
an error.

    python matrix_metrics.py --matrices ../.out/jaccard.csv [...] --out ../.out/matrix_metrics

Outputs in --out:
    metrics.csv     one row per matrix (in name order): matrix + the metrics
    per_test.csv    one row per matrix and test genome (margin, prediction)
    heatmap.png     per species: true Jaccard and 1 - mean false Jaccard
    margins.png     margin distribution of every matrix
"""
import argparse
import os
from typing import Dict, Tuple

import pandas as pd

import bench_analysis as ba
from classification_metrics import facet_heatmap, plot_margins


def score_matrices(matrices: Dict[str, pd.DataFrame], outgroup: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Metrics of Test x Ref Jaccard matrices, by name. outgroup: species name
    substring left out of the close_* metrics ('' = none). Returns the metrics
    table (column matrix, then the metrics of bench_analysis.matrix_metrics)
    and the per-test table (bench_analysis.per_test_table, id column matrix),
    both in name order.
    """
    rows, per_test = [], []
    for name in sorted(matrices):
        rows.append({"matrix": name, **ba.matrix_metrics(matrices[name], outgroup)})
        per_test.extend(ba.per_test_table(name, matrices[name]))
    per_test = pd.DataFrame(per_test).rename(columns={"setting_id": "matrix"})
    return pd.DataFrame(rows), per_test


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrices", nargs="+", required=True, help="Jaccard matrices of kmer_infer.py")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--outgroup", default="aeruginosa",
                   help="species name substring left out of the close_* metrics ('' = none)")
    args = p.parse_args()

    paths = {}
    for path in args.matrices:
        name = os.path.basename(path).removesuffix(".csv")
        if name in paths:
            p.error(f"two matrices named {name}: {paths[name]} and {path}")
        paths[name] = path
    matrices = {name: pd.read_csv(path, index_col=0).astype(float) for name, path in paths.items()}

    metrics, per_test = score_matrices(matrices, args.outgroup)
    os.makedirs(args.out, exist_ok=True)
    metrics.to_csv(os.path.join(args.out, "metrics.csv"), index=False)
    per_test.to_csv(os.path.join(args.out, "per_test.csv"), index=False)
    names = metrics["matrix"].tolist()
    facet_heatmap(names, matrices, os.path.join(args.out, "heatmap.png"))
    # plot_margins selects the matrices by the id column of classification_metrics.py
    plot_margins(per_test.rename(columns={"matrix": "setting_id"}), names, os.path.join(args.out, "margins.png"))
    print(f"{len(names)} matrices scored. Tables and plots saved to: {args.out}")


if __name__ == "__main__":
    main()
