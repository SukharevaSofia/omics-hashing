#!/usr/bin/env python3
"""
MT vs (1 - MF) of the frame-query variants (metrics.csv of frame_query_benchmark.py).

    python frame_query_plot.py --metrics ../results/gapped/query1/metrics.csv \\
        --benchmark-metrics <ANALYSIS_DIR>/metrics/metrics.csv --out ../results/gapped/query1/mt_vs_mf.png

--benchmark-metrics (metrics.csv of classification_metrics.py) adds a first
panel with all settings of the encode2bit benchmark behind the variants.
Those settings are scored by the Jaccard similarity and the variants by
containment, which is never lower than the Jaccard similarity of the same two
genomes: the two groups of points must not be ranked against each other. The
contiguous k-mer is in both groups and shows the size of the shift.

--benchmark-results with --settings (results folder and settings.tsv of
encode2bit_benchmark.py) draws the same panel with the settings scored by
containment, computed from their Jaccard matrices and stats/ files. Then the
two groups are on one scale, and a frame-0 variant lies on the benchmark
setting of its pattern:

    python frame_query_plot.py --metrics ../results/gapped/query1/metrics.csv \\
        --benchmark-results <RESULTS_DIR> --settings <RESULTS_DIR>/settings.tsv \\
        --out ../results/gapped/query1/mt_vs_mf_containment.png
"""
import argparse
from typing import Optional

import matplotlib
import pandas as pd

import bench_analysis as ba

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, SECONDARY_INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE = "#2a78d6", "#eb6834"
# a ring for the database with all frames: a pattern whose frames are all equal
# has the same point as its frame-0 database and would hide it otherwise
MARKS = {
    "control": {"label": "contiguous k-mers (control)", "marker": "D", "s": 60, "color": INK,
                "edgecolors": SURFACE, "linewidths": 1.5},
    "one_frame": {"label": "spaced, database = frame 0", "marker": "o", "s": 60, "color": BLUE,
                  "edgecolors": SURFACE, "linewidths": 1.5},
    "all_frames": {"label": "spaced, database = all frames", "marker": "o", "s": 240, "facecolors": "none",
                   "edgecolors": ORANGE, "linewidths": 2},
}
# mark area next to the benchmark settings, where the variants are one spot
OVERVIEW_SCALE = 0.25
# the five legend entries of two panels do not fit in one row of the figure width
LEGEND_COLUMNS = 3


def variant_kind(table: pd.DataFrame) -> pd.Series:
    """ 'control' for contiguous k-mers (span = weight), else the database column """
    return table["database"].where(table["span"] != table["weight"], "control")


def draw_variants(ax, table: pd.DataFrame, closeup: bool) -> None:
    """
    One mark per row of the frame-query metrics table (rows with equal MT and
    MF, such as the two hash functions, fall on one point). The close-up gets
    the legend entries and the name of every pattern, the overview small marks.
    """
    kind = variant_kind(table)
    for name, style in MARKS.items():
        rows = table[kind == name]
        if not closeup:
            style = {**style, "label": None, "s": style["s"] * OVERVIEW_SCALE,
                     "linewidths": style["linewidths"] * OVERVIEW_SCALE ** 0.5}
        ax.scatter(rows["MT"], 1 - rows["MF"], zorder=3, **style)
    if closeup:
        for pattern, rows in table.groupby("pattern", sort=False):
            ax.annotate(pattern, (rows["MT"].max(), (1 - rows["MF"]).mean()), xytext=(13, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=11)


def style_axes(ax, title: str, xlabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel(xlabel, color=SECONDARY_INK)
    ax.set_ylabel("1 − MF (MF: mean similarity to the other references)", color=SECONDARY_INK)
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SECONDARY_INK, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(GRID)


def plot_mt_vs_mf(table: pd.DataFrame, benchmark: Optional[pd.DataFrame], outpath: str,
                  benchmark_score: str = "Jaccard") -> None:
    """
    Save the MT vs (1 - MF) plot of a frame-query metrics table. With a
    benchmark metrics table, a first panel shows its settings and the variants
    together, and the second panel is the close-up of the variants.
    benchmark_score ('Jaccard' or 'containment') names the score of the benchmark table.
    """
    fig, axes = plt.subplots(1, 1 if benchmark is None else 2, squeeze=False,
                             figsize=(9 if benchmark is None else 15, 6.5), facecolor=SURFACE)
    closeup = axes[0, -1]
    draw_variants(closeup, table, closeup=True)
    closeup.margins(0.25)
    style_axes(closeup, "Frame-query variants, scored by containment", "MT (mean containment in the own reference)")

    if benchmark is not None:
        overview = axes[0, 0]
        overview.scatter(benchmark["MT"], 1 - benchmark["MF"], s=7, color=MUTED, alpha=0.35, linewidths=0,
                         label=f"{len(benchmark)} benchmark settings, scored by {benchmark_score}")
        standard = benchmark[(benchmark["family"] == "standard") & benchmark["k"].isin(table["weight"])]
        overview.scatter(standard["MT"], 1 - standard["MF"], marker="D", s=60, facecolors="none", edgecolors=INK,
                         linewidths=1.5, label=f"the same control, scored by {benchmark_score}")
        draw_variants(overview, table, closeup=False)
        (left, right), (bottom, top) = closeup.get_xlim(), closeup.get_ylim()
        # the area of the second panel, without the connecting lines of indicate_inset_zoom
        overview.indicate_inset([left, bottom, right - left, top - bottom], edgecolor=SECONDARY_INK, alpha=1)
        if benchmark_score == "containment":
            style_axes(overview, "Benchmark settings and frame-query variants, all scored by containment",
                       "MT (mean containment in the own reference)")
        else:
            style_axes(overview, f"Benchmark settings ({benchmark_score}) and frame-query variants (containment)",
                       "MT (mean similarity to the own reference)")

    handles = [handle for ax in axes[0] for handle in ax.get_legend_handles_labels()[0]]
    fig.legend(handles=handles, loc="lower center", ncol=LEGEND_COLUMNS, columnspacing=1.5, frameon=False,
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metrics", required=True, help="metrics.csv of frame_query_benchmark.py")
    behind = p.add_mutually_exclusive_group()
    behind.add_argument("--benchmark-metrics",
                        help="metrics.csv of classification_metrics.py, drawn behind the variants (Jaccard)")
    behind.add_argument("--benchmark-results",
                        help="results folder of encode2bit_benchmark.py, drawn behind the variants (containment)")
    p.add_argument("--settings", help="settings.tsv of --benchmark-results")
    p.add_argument("--out", required=True, help="image file to write, e.g. mt_vs_mf.png")
    args = p.parse_args()
    if bool(args.benchmark_results) != bool(args.settings):
        p.error("--benchmark-results and --settings go together")

    benchmark, score = None, "Jaccard"
    if args.benchmark_metrics:
        benchmark = pd.read_csv(args.benchmark_metrics)
    elif args.benchmark_results:
        benchmark = ba.containment_metrics(args.benchmark_results, ba.load_settings(args.settings))
        score = "containment"
    plot_mt_vs_mf(pd.read_csv(args.metrics), benchmark, args.out, score)
    print(f"Plot saved to: {args.out}")


if __name__ == "__main__":
    main()
