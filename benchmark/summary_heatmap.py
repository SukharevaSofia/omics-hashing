#!/usr/bin/env python3
"""
How much the Jaccard similarities of every setting differ from the standard
k-mer (adapted from gap_heatmap.py).

For every setting the Jaccard matrix is compared cell by cell with the
matrix of its baseline (see --baseline) and reduced to single numbers:

    mean_abs_diff        mean |J(setting) - J(baseline)| over all cells
    diag_mean            change of the mean same-species Jaccard (sensitivity)
    offdiag_mean         change of the mean different-species Jaccard
    close_offdiag_mean   the same without the outgroup (specificity among close species)
    close_separation     change of (close diag mean - close off-diag mean)
    min_margin           change of the worst J(true ref) - max J(other ref)

Changes compared to gap_heatmap.py:
  * settings, k and family come from settings.tsv instead of folder names
  * the baseline is the standard k-mer with the same k (or the same weight),
    not one fixed folder
  * the 400 gap settings of every k are drawn as an A x B grid instead of
    400 columns; all other families as rows x k
  * a per-cell difference table in addition to the reduced numbers

    python summary_heatmap.py --results results --settings settings.tsv --out analysis/heatmaps

Outputs in --out:
    delta_summary.csv          per setting: value, baseline value and change of each metric
    delta_cells.csv            per setting and cell: Jaccard, baseline Jaccard, change
    summary_<metric>.png       masks and seeds: rows = settings, columns = k
    gap_grid_<metric>.png      spaced k-mers: one A x B panel per k
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize, SymLogNorm  # noqa: E402

import bench_analysis as ba  # noqa: E402

METRICS = ["mean_abs_diff", "diag_mean", "offdiag_mean", "close_offdiag_mean", "close_separation", "min_margin"]
ROW_FAMILIES = ["single", "prefix", "suffix", "ends", "periodic", "kraken2", "random", "seed"]


def reduce(df, outgroup):
    """ Single numbers of one matrix (the 'value' of every metric except mean_abs_diff) """
    m = ba.matrix_metrics(df, outgroup)
    S = df.to_numpy(dtype=float)
    truth = ba.truth_mask(df)
    close = ba.subset(df, outgroup)
    close_off = (close.to_numpy(dtype=float)[~ba.truth_mask(close)].mean()
                 if close.shape != df.shape and min(close.shape) > 1 else np.nan)
    return {"diag_mean": S[truth].mean(), "offdiag_mean": S[~truth].mean(),
            "close_offdiag_mean": close_off, "close_separation": m["close_separation"],
            "min_margin": m["min_margin"]}


def compute_deltas(settings, matrices, baseline_mode, outgroup):
    base_of = ba.baseline_ids(settings, baseline_mode)
    values = {sid: reduce(df, outgroup) for sid, df in matrices.items()}
    summary, cells = [], []
    for sid, df in matrices.items():
        base = base_of[sid]
        row = {"setting_id": sid, "baseline": base}
        for metric in METRICS[1:]:
            row[metric] = values[sid][metric]
        if base is not None and base in matrices:
            b = matrices[base]
            if set(b.index) != set(df.index) or set(b.columns) != set(df.columns):
                raise ValueError(f"{sid} and its baseline {base} have different genomes")
            diff = df - b.loc[df.index, df.columns]
            row["mean_abs_diff"] = np.abs(diff.to_numpy()).mean()
            row["max_abs_diff"] = np.abs(diff.to_numpy()).max()
            for metric in METRICS[1:]:
                row[f"baseline_{metric}"] = values[base][metric]
                row[f"delta_{metric}"] = values[sid][metric] - values[base][metric]
            stacked = diff.stack()
            for (test, ref), d in stacked.items():
                cells.append({"setting_id": sid, "test": test, "ref": ref, "jaccard": df.loc[test, ref],
                              "baseline_jaccard": b.loc[test, ref], "delta": d})
        summary.append(row)
    summary = pd.DataFrame(summary).set_index("setting_id")
    return settings.loc[summary.index].join(summary), pd.DataFrame(cells)


def make_norm(values, metric, scale, linthresh):
    finite = values[np.isfinite(values)]
    if metric == "mean_abs_diff":  # never negative
        vmax = finite.max() if finite.size and finite.max() > 0 else 1.0
        norm = (SymLogNorm(linthresh, vmin=0, vmax=vmax) if scale == "symlog" else Normalize(0, vmax))
        return norm, "viridis"
    lim = np.abs(finite).max() if finite.size and np.abs(finite).max() > 0 else 1.0
    norm = SymLogNorm(linthresh, vmin=-lim, vmax=lim) if scale == "symlog" else Normalize(-lim, lim)
    return norm, "RdBu_r"


def colorbar_label(metric, scale):
    what = "mean |ΔJ|" if metric == "mean_abs_diff" else f"Δ {metric} (setting − baseline)"
    return what + (" [symlog]" if scale == "symlog" else "")


def plot_summary(table, metric, out_png, scale, linthresh, annotate):
    """ Rows = non-gap settings grouped by family, columns = k; top: baseline absolute values """
    col = metric if metric == "mean_abs_diff" else f"delta_{metric}"
    sub = table[table["family"].isin(ROW_FAMILIES)].copy()
    if sub.empty or col not in sub or sub[col].isna().all():
        print(f"  summary {metric}: no data, skipped")
        return
    ks = sorted(table["k"].unique())
    sub["row"] = sub["family"] + " " + sub["param"]
    order = []
    for fam in ROW_FAMILIES:
        params = sorted(sub.loc[sub["family"] == fam, "param"].unique(), key=ba.param_sort_key)
        order.extend((fam, p) for p in params)
    grid = sub.pivot_table(index="row", columns="k", values=col, aggfunc="first")
    grid = grid.reindex(index=[f"{f} {p}" for f, p in order], columns=ks)
    std = table[table["family"] == "standard"].set_index("k")
    base_metric = "diag_mean" if metric == "mean_abs_diff" else metric
    base_row = std[base_metric].reindex(ks).to_numpy(dtype=float)[None, :]

    n = len(grid)
    fig = plt.figure(figsize=(0.75 * len(ks) + 4.5, 0.17 * n + 3.2), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.2, max(n, 1) * 0.17 / 0.4])
    ax_b, ax_d = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    im_b = ax_b.imshow(base_row, cmap="viridis", aspect="auto")
    for j, v in enumerate(base_row[0]):
        if np.isfinite(v):
            r, g, b, _ = im_b.cmap(im_b.norm(v))
            ax_b.text(j, 0, f"{v:.3f}", ha="center", va="center", fontsize=7,
                      color="white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black")
    ax_b.set_xticks(range(len(ks)), [str(k) for k in ks], fontsize=8)
    ax_b.set_yticks([0], [f"standard\n{base_metric}"], fontsize=8)
    ax_b.set_title(f"baseline: standard k-mer ({base_metric}, absolute)", fontsize=10)

    values = grid.to_numpy(dtype=float)
    norm, cmap_name = make_norm(values, metric, scale, linthresh)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("lightgrey")
    im = ax_d.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="auto", interpolation="none")
    if annotate:
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                if np.isfinite(values[i, j]):
                    ax_d.text(j, i, f"{values[i, j]:+.3f}", ha="center", va="center", fontsize=4)
    ax_d.set_xticks(range(len(ks)), [str(k) for k in ks], fontsize=8)
    ax_d.set_xlabel("k")
    ax_d.set_yticks(range(n), [p for _, p in order], fontsize=5)
    # family separators and labels
    start = 0
    for fam in ROW_FAMILIES:
        size = sum(1 for f, _ in order if f == fam)
        if size == 0:
            continue
        if start:
            ax_d.axhline(start - 0.5, color="black", lw=0.8)
        ax_d.text(len(ks) - 0.4, start + size / 2 - 0.5, fam, rotation=270, va="center", ha="left", fontsize=8)
        start += size
    fig.colorbar(im, ax=ax_d, location="bottom", shrink=0.8, label=colorbar_label(metric, scale))
    fig.suptitle(f"Change vs standard k-mer: {metric}", fontsize=12)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"  wrote {out_png}")


def plot_gap_grid(table, metric, out_png, scale, linthresh):
    """ One panel per k: rows = A (bases), columns = B (gap size) """
    col = metric if metric == "mean_abs_diff" else f"delta_{metric}"
    gaps = table[table["family"] == "gap"].copy()
    if gaps.empty or col not in gaps or gaps[col].isna().all():
        print(f"  gap grid {metric}: no data, skipped")
        return
    ab = gaps["param"].str.split("_", expand=True).astype(int)
    gaps["A"], gaps["B"] = ab[0], ab[1]
    A = sorted(gaps["A"].unique())
    B = sorted(gaps["B"].unique())
    ks = sorted(gaps["k"].unique())
    norm, cmap_name = make_norm(gaps[col].to_numpy(dtype=float), metric, scale, linthresh)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("lightgrey")
    std = table[table["family"] == "standard"].set_index("k")
    base_metric = "diag_mean" if metric == "mean_abs_diff" else metric

    ncols = min(4, len(ks))
    nrows = -(-len(ks) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.0 * nrows + 1), squeeze=False,
                             layout="constrained")
    for ax, k in zip(axes.flat, ks):
        grid = gaps[gaps["k"] == k].pivot_table(index="A", columns="B", values=col).reindex(index=A, columns=B)
        im = ax.imshow(np.ma.masked_invalid(grid.to_numpy(dtype=float)), cmap=cmap, norm=norm,
                       aspect="equal", interpolation="none")
        step_a, step_b = max(1, len(A) // 5), max(1, len(B) // 5)
        ax.set_xticks(range(0, len(B), step_b), [B[i] for i in range(0, len(B), step_b)], fontsize=8)
        ax.set_yticks(range(0, len(A), step_a), [A[i] for i in range(0, len(A), step_a)], fontsize=8)
        base = std[base_metric].get(k, np.nan)
        ax.set_title(f"k = {k}  (standard {base_metric} {base:.3f})", fontsize=9)
        ax.set_xlabel("B: gap size", fontsize=8)
        ax.set_ylabel("A: bases before gap", fontsize=8)
    for ax in list(axes.flat)[len(ks):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, location="bottom", shrink=0.6, label=colorbar_label(metric, scale))
    fig.suptitle(f"Spaced k-mers (-g A B) vs standard k-mer: {metric}", fontsize=12)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"  wrote {out_png}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="output folder of encode2bit_benchmark.py")
    p.add_argument("--settings", required=True)
    p.add_argument("--out", default="analysis/heatmaps")
    p.add_argument("--baseline", choices=["k", "weight"], default="k",
                   help="k: standard k-mer with the same k (default); weight: standard k-mer "
                        "with as many bases as the setting uses")
    p.add_argument("--metrics", nargs="+", choices=METRICS, default=METRICS)
    p.add_argument("--outgroup", default="aeruginosa",
                   help="species name substring left out of the close_* metrics ('' = none)")
    p.add_argument("--scale", choices=["symlog", "linear"], default="symlog",
                   help="colour scale; symlog keeps small and large changes visible (default)")
    p.add_argument("--linthresh", type=float, default=1e-3, help="linear range of the symlog scale")
    p.add_argument("--annotate", action="store_true", help="write the values into the summary cells")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    settings = ba.load_settings(args.settings)
    matrices, missing = ba.load_matrices(args.results, settings)
    if missing:
        print(f"Warning: {len(missing)} of {len(settings)} settings have no Jaccard matrix")
    if not matrices:
        raise SystemExit(f"No Jaccard matrices found in {args.results}/jaccard")

    table, cells = compute_deltas(settings, matrices, args.baseline, args.outgroup)
    no_base = table["baseline"].isna() | ~table["baseline"].isin(list(matrices))
    if no_base.any():
        print(f"Note: {no_base.sum()} settings have no baseline matrix (baseline mode '{args.baseline}')")
    table.to_csv(os.path.join(args.out, "delta_summary.csv"), index=False)
    cells.to_csv(os.path.join(args.out, "delta_cells.csv"), index=False)

    for metric in args.metrics:
        plot_summary(table, metric, os.path.join(args.out, f"summary_{metric}.png"),
                     args.scale, args.linthresh, args.annotate)
        plot_gap_grid(table, metric, os.path.join(args.out, f"gap_grid_{metric}.png"), args.scale, args.linthresh)
    print(f"Done. Tables and plots saved to: {args.out}")


if __name__ == "__main__":
    main()
