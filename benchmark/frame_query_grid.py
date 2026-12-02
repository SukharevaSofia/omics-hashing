#!/usr/bin/env python3
"""
All frames against frame 0 over a grid of gap patterns gX_Y.

frame_query_benchmark.py (all frames in the database) and
frame_query_all_benchmark.py (all frames in the query) are run with one gap
pattern per output folder, so that an interrupted grid is continued pattern
by pattern. This script collects the folders into one table per experiment
and draws the change caused by the extra frames as X x Y heatmaps.

    for x in 1 2 3 5 6 10; do for y in 1 2 3 4 5; do
        python frame_query_benchmark.py --refs ... --tests ... --hashes encode2bit \\
            --gaps ${x}_${y} --out ../results/gapped/grid/query1/g${x}_${y}
        python frame_query_all_benchmark.py --refs ... --tests ... --hashes encode2bit \\
            --gaps ${x}_${y} --out ../results/gapped/grid/query_all/g${x}_${y}
    done; done
    python frame_query_grid.py --query1 ../results/gapped/grid/query1 \\
        --query-all ../results/gapped/grid/query_all --out ../results/gapped/grid

Outputs in --out:
    query1_metrics.csv      metrics.csv of every folder of --query1, the control once
    query_all_metrics.csv   the same for --query-all
    grid.csv                one row per gap pattern: sizes and MT, MF, min margin of every variant
    grid.png, grid.svg      change of MT, MF and the min margin (all frames - frame 0) and growth
                            of the database and of the query, rows X, columns Y

query1_metrics.csv can be drawn with frame_query_plot.py.
"""
import argparse
import glob
import os
import re
from typing import List, Tuple

import matplotlib
import numpy as np
import pandas as pd

from encode2bit_benchmark import write_atomic
from frame_query_plot import BLUE, GRID, INK, ORANGE, SECONDARY_INK, SURFACE

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

matplotlib.rcParams["svg.hashsalt"] = "frame_query_grid"

# rows of one pattern that the folders of a grid repeat (the control is in every folder)
QUERY1_KEYS = ["pattern", "database", "hash"]
QUERY_ALL_KEYS = ["pattern", "query", "score", "hash"]
# variant name: experiment and the column values of the row that gives its MT, MF and min margin
VARIANTS = {
    "db_one": ("query1", {"database": "one_frame"}),
    "db_all": ("query1", {"database": "all_frames"}),
    "query_one": ("query_all", {"query": "one_frame"}),
    "query_hit": ("query_all", {"query": "all_frames", "score": "hit"}),
    "query_soft": ("query_all", {"query": "all_frames", "score": "soft"}),
}
SCORED = ["MT", "MF", "min_margin"]
# diverging scale: blue below zero, neutral gray at zero, orange above
DELTA_CMAP = LinearSegmentedColormap.from_list("delta", [BLUE, "#e9e8e4", ORANGE])
RATIO_CMAP = LinearSegmentedColormap.from_list("ratio", ["#eef3fb", BLUE])


def gap_numbers(pattern: str) -> Tuple[int, int]:
    """ 'g10_5' -> (10, 5); a pattern that is not a gap pattern raises ValueError """
    match = re.fullmatch(r"g(\d+)_(\d+)", pattern)
    if not match:
        raise ValueError(f"not a gap pattern: {pattern!r}")
    return int(match.group(1)), int(match.group(2))


def pattern_order(pattern: str) -> Tuple[int, int, int]:
    """ Sort key: the control (k<weight>) first, then the gap patterns by X and Y """
    if pattern.startswith("g"):
        return (1, *gap_numbers(pattern))
    return (0, 0, 0)


def collect(folder: str, keys: List[str]) -> pd.DataFrame:
    """
    metrics.csv of every subfolder of folder in one table: rows with the same
    keys (the control, which every run repeats) are kept once, from the first
    folder in name order. Rows are sorted by pattern_order, the order of the
    rows of one pattern is kept. No metrics.csv at all is an error.
    """
    paths = sorted(glob.glob(os.path.join(folder, "*", "metrics.csv")))
    if not paths:
        raise FileNotFoundError(f"no */metrics.csv in {folder}")
    table = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    table = table.drop_duplicates(subset=keys, ignore_index=True)
    order = table["pattern"].map(pattern_order)
    return table.loc[sorted(table.index, key=lambda i: order[i])].reset_index(drop=True)


def grid_table(query1: pd.DataFrame, query_all: pd.DataFrame, hash_name: str) -> pd.DataFrame:
    """
    One row per gap pattern found in both tables (outputs of collect), for one
    hash function: X, Y, frames, distinct frames, database sizes with frame 0
    and with all frames, distinct k-mers of a query with frame 0 and with all
    frames, and MT, MF and min margin of every variant of VARIANTS, named
    <variant>_<metric>.
    """
    tables = {"query1": query1[query1["hash"] == hash_name], "query_all": query_all[query_all["hash"] == hash_name]}
    patterns = [p for p in tables["query1"]["pattern"].unique()
                if p.startswith("g") and p in set(tables["query_all"]["pattern"])]
    rows = []
    for pattern in patterns:
        x, y = gap_numbers(pattern)
        picked = {}
        for variant, (experiment, values) in VARIANTS.items():
            table = tables[experiment]
            rows_of_pattern = table[table["pattern"] == pattern]
            picked[variant] = rows_of_pattern.loc[(rows_of_pattern[list(values)] == pd.Series(values)).all(axis=1)].iloc[0]
        row = {"pattern": pattern, "X": x, "Y": y, "frames": x + y,
               "distinct_frames": picked["db_all"]["distinct_frames"],
               "db_size_one": picked["db_one"]["db_size"], "db_size_all": picked["db_all"]["db_size"],
               "query_distinct_one": picked["query_one"]["query_distinct"],
               "query_distinct_all": picked["query_hit"]["query_distinct"]}
        for variant, values in picked.items():
            row.update({f"{variant}_{metric}": values[metric] for metric in SCORED})
        rows.append(row)
    return pd.DataFrame(rows)


def grid_array(grid: pd.DataFrame, values: pd.Series) -> Tuple[np.ndarray, List[int], List[int]]:
    """ values (one per row of grid) as an array with one row per X and one column per Y; NaN where no pattern """
    xs, ys = sorted(grid["X"].unique()), sorted(grid["Y"].unique())
    array = np.full((len(xs), len(ys)), np.nan)
    for x, y, value in zip(grid["X"], grid["Y"], values):
        array[xs.index(x), ys.index(y)] = value
    return array, xs, ys


def draw_heatmap(ax, array: np.ndarray, xs: List[int], ys: List[int], title: str, cmap, norm, fmt: str) -> None:
    """ One heatmap panel with the value written into every cell """
    image = ax.imshow(array, cmap=cmap, norm=norm, aspect="auto")
    for (i, j), value in np.ndenumerate(array):
        if not np.isnan(value):
            ax.text(j, i, format(value, fmt), ha="center", va="center", color=INK, fontsize=8)
    ax.set_xticks(range(len(ys)), ys)
    ax.set_yticks(range(len(xs)), xs)
    ax.set_xlabel("Y (skipped bases)", color=SECONDARY_INK)
    ax.set_ylabel("X (used bases)", color=SECONDARY_INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.tick_params(colors=SECONDARY_INK, length=0)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    plt.colorbar(image, ax=ax, shrink=0.8).outline.set_visible(False)


def plot_grid(grid: pd.DataFrame, outpaths: List[str]) -> None:
    """
    Save the heatmaps of a grid table (output of grid_table) to every path of
    outpaths. Row 1: all frames in the database against frame 0; row 2: all
    frames in the query (hit) against frame 0. Columns: change of MT, MF and
    min margin, and how many times larger the database / the query k-mers get.
    """
    rows = [("db_all", "db_one", "database = all frames", grid["db_size_all"] / grid["db_size_one"],
             "database size, × frame 0"),
            ("query_hit", "query_one", "query = all frames (hit)",
             grid["query_distinct_all"] / grid["query_distinct_one"], "distinct query k-mers, × frame 0")]
    fig, axes = plt.subplots(len(rows), len(SCORED) + 1, figsize=(20, 9), facecolor=SURFACE)
    for row_axes, (variant, baseline, label, ratio, ratio_title) in zip(axes, rows):
        for ax, metric in zip(row_axes, SCORED):
            delta = grid[f"{variant}_{metric}"] - grid[f"{baseline}_{metric}"]
            array, xs, ys = grid_array(grid, delta)
            limit = max(np.nanmax(np.abs(array)), np.finfo(float).eps)
            draw_heatmap(ax, array, xs, ys, f"{label}: Δ {metric}", DELTA_CMAP,
                         TwoSlopeNorm(0, -limit, limit), "+.3f")
        array, xs, ys = grid_array(grid, ratio)
        draw_heatmap(row_axes[-1], array, xs, ys, ratio_title, RATIO_CMAP, None, ".1f")
    fig.text(0.01, 0.01, "Δ = all frames − frame 0, containment of the test genomes in the reference databases. "
             "MT: own reference, MF: other references.", color=SECONDARY_INK, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for path in outpaths:
        # the same table must give the same file: no creation date in the SVG
        fig.savefig(path, dpi=150, metadata={"Date": None} if path.endswith(".svg") else None)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--query1", required=True, help="folder with one frame_query_benchmark.py output per pattern")
    p.add_argument("--query-all", required=True,
                   help="folder with one frame_query_all_benchmark.py output per pattern")
    p.add_argument("--out", required=True)
    p.add_argument("--hash", default="encode2bit", choices=["encode2bit", "murmur3"])
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    query1 = collect(args.query1, QUERY1_KEYS)
    query_all = collect(args.query_all, QUERY_ALL_KEYS)
    grid = grid_table(query1, query_all, args.hash)
    if grid.empty:
        raise SystemExit(f"no gap pattern with {args.hash} results in both {args.query1} and {args.query_all}")
    for name, table in (("query1_metrics", query1), ("query_all_metrics", query_all), ("grid", grid)):
        write_atomic(os.path.join(args.out, f"{name}.csv"), lambda f, t=table: t.to_csv(f, index=False))
    plots = [os.path.join(args.out, f"grid.{ext}") for ext in ("png", "svg")]
    plot_grid(grid, plots)
    print(f"{len(grid)} gap patterns: {os.path.join(args.out, 'grid.csv')}, {', '.join(plots)}")


if __name__ == "__main__":
    main()
