#!/usr/bin/env python3
"""
Metrics and the MT vs (1 - MF) plot of the configurations of mt_mf_run.py.

    python mt_mf_metrics.py --results ../results/mt_mf

reads <results>/configurations.tsv and <results>/jaccard/<configuration>.csv
(matrices of kmer_infer.py) and writes into <results>:

    metrics.csv        one row per configuration: hash, mode, parameters, MT, MF,
                       R, mean and min margin, Top-1, and MT and MF of every species
    mt_vs_1-mf.png, mt_vs_1-mf.svg

If <results>/stats exists (stats/<configuration>.tsv of mt_mf_run.py),
metrics.csv also gets the columns db_size (mean distinct hashes of a reference
table), db_megabytes (mean size of a reference table file), split_seconds and
hash_seconds (mean seconds of kmer_split.py and kmer2hash.py per reference),
and two more files are written:

    db_size_and_speed.png, db_size_and_speed.svg

MT is the mean Jaccard similarity of a test genome to the reference of its
own species, MF to the references of the other species. R is the macro recall
when every test is assigned to its most similar reference. The margin of a
test is J(own reference) minus the highest J(other reference).
"""
import argparse
import os
from typing import List

import matplotlib
import numpy as np
import pandas as pd

import bench_analysis as ba
from frame_query_plot import BLUE, INK, MUTED, ORANGE, SECONDARY_INK, SURFACE, style_axes

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

matplotlib.rcParams["svg.hashsalt"] = "mt_vs_1-mf"

AQUA, YELLOW = "#1baf7a", "#eda100"
SPECIES_COLORS = [BLUE, ORANGE, AQUA, YELLOW]
# configurations closer than this in MT and MF are drawn as one point with one label
SAME_POINT_DECIMALS = 4
MEGABYTE = 1e6
MEGABYTE_DECIMALS, SECONDS_DECIMALS = 1, 3
# db_size is drawn in millions of distinct hashes
MILLION = 1e6
# share of the space of one mode taken by its group of bars
BAR_GROUP_HEIGHT = 0.8


def per_species(matrix: pd.DataFrame) -> pd.DataFrame:
    """
    MT and MF of every test genome of a Test x Ref matrix: its similarity to
    the reference of its own species and its mean similarity to the other
    references. Index: species name.
    """
    similarity = matrix.to_numpy(dtype=float)
    own = ba.truth_mask(matrix)
    others = np.where(own, 0.0, similarity).sum(axis=1) / (~own).sum(axis=1)
    return pd.DataFrame({"MT": similarity[own], "MF": others},
                        index=[ba.species(label) for label in matrix.index])


def metrics_table(configurations: pd.DataFrame, jaccard_dir: str) -> pd.DataFrame:
    """
    One row of metrics per row of configurations (table of mt_mf_run.py), from
    the matrix <jaccard_dir>/<configuration>.csv. A missing matrix is an error.
    """
    rows = []
    for config in configurations.to_dict("records"):
        matrix = pd.read_csv(os.path.join(jaccard_dir, f"{config['configuration']}.csv"), index_col=0).astype(float)
        m = ba.matrix_metrics(matrix)
        row = {**{c: config[c] for c in ("configuration", "hash", "mode", "parameters")},
               "MT": m["MT"], "MF": m["MF"], "R": m["macro_recall"], "mean_margin": m["mean_margin"],
               "min_margin": m["min_margin"], "top1_accuracy": m["top1_accuracy"]}
        species_table = per_species(matrix).sort_index()
        for metric in ("MT", "MF"):
            row.update({f"{metric}_{name}": value for name, value in species_table[metric].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def size_and_speed(configurations: pd.DataFrame, stats_dir: str) -> pd.DataFrame:
    """
    Database size and build time of every configuration, from the stats file
    <stats_dir>/<configuration>.tsv of mt_mf_run.py. Only the rows of the
    reference genomes (Ref_) are used, as the database is built from them.
    Columns: configuration, db_size (mean distinct hashes), db_megabytes (mean
    table size), split_seconds and hash_seconds (means). A missing stats file
    is an error.
    """
    rows = []
    for name in configurations["configuration"]:
        stats = pd.read_csv(os.path.join(stats_dir, f"{name}.tsv"), sep="\t")
        refs = stats[stats["genome"].str.startswith("Ref_")]
        rows.append({"configuration": name, "db_size": refs["distinct_hashes"].mean(),
                     "db_megabytes": round(refs["table_bytes"].mean() / MEGABYTE, MEGABYTE_DECIMALS),
                     "split_seconds": round(refs["split_seconds"].mean(), SECONDS_DECIMALS),
                     "hash_seconds": round(refs["hash_seconds"].mean(), SECONDS_DECIMALS)})
    return pd.DataFrame(rows)


def point_labels(table: pd.DataFrame) -> pd.DataFrame:
    """
    Configurations with the same MT and MF (hash functions without collisions
    give the same matrix) as one point: columns MT, MF, spaced and label. The
    label names every mode of the point and its hash functions, or their number
    when these are all hash functions of the table.
    """
    all_hashes = table["hash"].nunique()
    key = [table["MT"].round(SAME_POINT_DECIMALS), table["MF"].round(SAME_POINT_DECIMALS)]
    points = []
    for _, rows in table.groupby(key, sort=False):
        lines = []
        for mode, group in rows.groupby("mode", sort=False):
            hashes = f"all {all_hashes} hashes" if len(group) == all_hashes > 1 else ", ".join(group["hash"])
            lines.append(f"{mode}: {hashes}")
        points.append({"MT": rows["MT"].mean(), "MF": rows["MF"].mean(),
                       "spaced": rows["mode"].str.contains("_g_").any(), "label": "\n".join(lines)})
    return pd.DataFrame(points)


def species_names(table: pd.DataFrame) -> List[str]:
    """ Species of a metrics table, from its MT_<species> columns """
    return [c[len("MT_"):] for c in table.columns if c.startswith("MT_")]


def plot_mt_vs_mf(table: pd.DataFrame, outpaths: List[str]) -> None:
    """
    Save the MT vs (1 - MF) plot of a metrics table to every path of outpaths:
    the mean over the species with a label for every configuration, and the
    same configurations for each species, which shows the spread.
    """
    fig, (mean_ax, species_ax) = plt.subplots(1, 2, figsize=(17, 8), facecolor=SURFACE)

    points = point_labels(table).sort_values("MF", ascending=False)
    for spaced, color, name in ((False, BLUE, "contiguous k-mers"), (True, ORANGE, "spaced k-mers gX_Y")):
        rows = points[points["spaced"] == spaced]
        mean_ax.scatter(rows["MT"], 1 - rows["MF"], s=70, color=color, edgecolors=SURFACE, linewidths=1.5,
                        zorder=3, label=name)
    for point in points.to_dict("records"):
        mean_ax.annotate(point["label"], (point["MT"], 1 - point["MF"]), xytext=(10, 0),
                         textcoords="offset points", va="center", color=INK, fontsize=9)
    mean_ax.margins(x=0.45, y=0.12)
    mean_ax.legend(loc="lower left", frameon=False, labelcolor=INK)
    style_axes(mean_ax, "Mean over the species", "MT (mean similarity to the own reference)")

    for name, color in zip(species_names(table), SPECIES_COLORS):
        species_ax.scatter(table[f"MT_{name}"], 1 - table[f"MF_{name}"], s=40, color=color, edgecolors=SURFACE,
                           linewidths=1, zorder=3, label=name)
    species_ax.scatter(table["MT"], 1 - table["MF"], marker="D", s=40, color=INK, edgecolors=SURFACE,
                       linewidths=1, zorder=3, label="mean over the species")
    species_ax.legend(loc="lower left", frameon=False, labelcolor=INK)
    style_axes(species_ax, f"Every species, {len(table)} configurations each",
               "MT (similarity to the own reference)")

    fig.text(0.01, 0.01, "Jaccard similarity of the hash tables, tests x references. "
             f"Hash functions: {', '.join(table['hash'].unique())}", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save_figure(fig, outpaths)


def save_figure(fig, outpaths: List[str]) -> None:
    """ Save fig to every path of outpaths and close it """
    for path in outpaths:
        # an SVG carries its creation date and random element ids unless told otherwise:
        # the same table must give the same file
        fig.savefig(path, dpi=200, metadata={"Date": None} if path.endswith(".svg") else None)
    plt.close(fig)


def plot_size_and_speed(table: pd.DataFrame, outpaths: List[str]) -> None:
    """
    Save the database size and the hashing time of a metrics table with the
    columns of size_and_speed to every path of outpaths: horizontal grouped
    bars, the modes on the y axis in the order of the table, one bar per hash
    function.
    """
    modes, hashes = list(table["mode"].unique()), list(table["hash"].unique())
    bar_height = BAR_GROUP_HEIGHT / len(hashes)
    positions = np.arange(len(modes))
    fig, axes = plt.subplots(1, 2, figsize=(15, 2 + 0.6 * len(modes)), sharey=True, facecolor=SURFACE)
    panels = ((axes[0], "db_size", MILLION, "Database size", "million distinct hashes per reference"),
              (axes[1], "hash_seconds", 1, "Build time of the hash table", "kmer2hash.py seconds per reference"))
    for ax, column, unit, title, xlabel in panels:
        for index, (hash_name, color) in enumerate(zip(hashes, SPECIES_COLORS)):
            rows = table[table["hash"] == hash_name].set_index("mode").reindex(modes)
            ax.barh(positions + index * bar_height, rows[column] / unit, height=bar_height, color=color,
                    label=hash_name)
        style_axes(ax, title, xlabel)
        ax.set_ylabel("")
    axes[0].set_yticks(positions + bar_height * (len(hashes) - 1) / 2, modes)
    # the first mode of the table at the top
    axes[0].invert_yaxis()
    fig.legend(handles=axes[0].get_legend_handles_labels()[0], loc="lower center", ncol=len(hashes),
               frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(fig, outpaths)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="folder of mt_mf_run.py; the outputs are written into it")
    args = p.parse_args()

    configurations = pd.read_csv(os.path.join(args.results, "configurations.tsv"), sep="\t", dtype=str)
    table = metrics_table(configurations, os.path.join(args.results, "jaccard"))
    # a results folder made before the stats files existed keeps its metrics.csv as it was
    stats_dir = os.path.join(args.results, "stats")
    has_stats = os.path.isdir(stats_dir)
    if has_stats:
        table = table.merge(size_and_speed(configurations, stats_dir), on="configuration")
    table.to_csv(os.path.join(args.results, "metrics.csv"), index=False)
    plots = [os.path.join(args.results, f"mt_vs_1-mf.{ext}") for ext in ("png", "svg")]
    plot_mt_vs_mf(table, plots)
    if has_stats:
        size_plots = [os.path.join(args.results, f"db_size_and_speed.{ext}") for ext in ("png", "svg")]
        plot_size_and_speed(table, size_plots)
        plots += size_plots
    print(f"{len(table)} configurations: {os.path.join(args.results, 'metrics.csv')}, {', '.join(plots)}")


if __name__ == "__main__":
    main()
