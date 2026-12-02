"""
metrics.csv of the encode2bit benchmark with containment in place of Jaccard.

    PYTHONPATH=../../benchmark python containment_metrics.py <results folder> ../tables/metrics_containment.csv

Every Jaccard matrix becomes C[test, ref] = |T ∩ R| / |T| with the distinct
values of stats/<setting_id>.tsv (bench_analysis.containment_matrix), the
score of frame_query_benchmark.py. The metrics are those of
classification_metrics.py (outgroup aeruginosa for the close_* columns).
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import bench_analysis as ba

OUTGROUP = "aeruginosa"
WORKERS = 4


def setting_metrics(args: tuple) -> dict:
    """ Containment metrics of one setting: (results_dir, setting_id) -> one row """
    results_dir, sid = args
    jaccard = pd.read_csv(os.path.join(results_dir, "jaccard", f"{sid}.csv"), index_col=0).astype(float)
    contained = ba.containment_matrix(jaccard, ba.load_genome_sizes(results_dir, sid))
    return {"setting_id": sid, **ba.matrix_metrics(contained, OUTGROUP)}


def main() -> None:
    results_dir, out = sys.argv[1], sys.argv[2]
    settings = ba.load_settings(os.path.join(results_dir, "settings.tsv"))
    missing = [sid for sid in settings.index if not os.path.exists(os.path.join(results_dir, "jaccard", f"{sid}.csv"))]
    if missing:
        raise ValueError(f"{len(missing)} settings have no Jaccard matrix, e.g. {missing[0]}")
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(setting_metrics, [(results_dir, sid) for sid in settings.index], chunksize=500))
    metrics = settings.join(pd.DataFrame(rows).set_index("setting_id"))
    metrics.sort_values("separation", ascending=False).to_csv(out, index=False)


if __name__ == "__main__":
    main()
