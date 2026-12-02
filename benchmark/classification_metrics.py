#!/usr/bin/env python3
"""
Classification metrics of every benchmark setting (adapted from multiclass_f1.py).

Each Jaccard matrix (tests x refs) is scored as a classifier: a test genome
is assigned to the reference with the highest Jaccard similarity. See
bench_analysis.matrix_metrics for the definitions.

Changes compared to multiclass_f1.py:
  * score = MT / (1 - MF) is replaced by separation = MT - MF: the old score
    increased when the off-diagonal (false) similarity increased
  * the true cell of a test is found by species name, not by assuming that
    row i and column i are the same species
  * real classification metrics (top-1 accuracy, macro precision/recall/F1),
    average precision and best-threshold F1 in addition to ROC AUC
  * "close" metrics without the outgroup (default: aeruginosa), which
    otherwise dominates the false similarities
  * thousands of settings: one metrics table, per-family plots, and the
    per-setting plots of multiclass_f1.py only for the top settings

    python classification_metrics.py --results results --settings settings.tsv --out analysis/metrics

Outputs in --out:
    metrics.csv            one row per setting, settings columns + metrics, ranked
    per_test.csv           one row per setting and test genome (margin, prediction)
    missing_settings.txt   settings without a Jaccard matrix (if any)
    top_facet_heatmap.png  per species: true Jaccard and 1 - mean false Jaccard
    top_margins.png        margin distribution of the top settings
    top_roc.png            ROC curves of the top settings
    mt_vs_mf.png           MT vs 1 - MF of all settings, by family
    families_<metric>.png  metric vs parameter of the 1-D families, one line per k
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import bench_analysis as ba  # noqa: E402

sns.set_theme(style="whitegrid", context="talk")

LINE_FAMILIES = ["single", "prefix", "suffix", "periodic", "kraken2", "minimizer"]


def shorten(name):
    return ba.species(name).replace("_", " ")


# =======================
# PLOTS
# =======================
def facet_heatmap(names, matrices, outpath):
    """ Per species: true Jaccard (left) and 1 - mean false Jaccard of that test (right) """
    true_rows, false_rows = [], []
    for name in names:
        df = matrices[name]
        S = df.to_numpy(dtype=float)
        truth = ba.truth_mask(df)
        diag = S[truth]
        false_mean = np.array([S[i][~truth[i]].mean() for i in range(len(S))])
        sp = [shorten(i) for i in df.index]
        true_rows.append(pd.Series(list(diag) + [diag.mean()], index=sp + ["mean"], name=name))
        false_rows.append(pd.Series(list(1 - false_mean) + [1 - false_mean.mean()], index=sp + ["mean"], name=name))
    df_true, df_false = pd.DataFrame(true_rows), pd.DataFrame(false_rows)

    species_order = df_true.drop(columns="mean").mean().sort_values(ascending=False).index.tolist() + ["mean"]
    df_true, df_false = df_true[species_order], df_false[species_order]

    fig, axes = plt.subplots(1, 2, figsize=(2.2 * len(species_order) + 8, 0.6 * len(names) + 4), sharey=True)
    for ax, data, cmap, title in ((axes[0], df_true, "viridis", "True (same species)"),
                                  (axes[1], df_false, "magma", "1 - False (mean over other refs)")):
        sns.heatmap(data, ax=ax, cmap=cmap, annot=True, fmt=".3f", annot_kws={"size": 9},
                    cbar=True, cbar_kws={"orientation": "horizontal", "pad": 0.1})
        ax.set_title(title)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_margins(per_test, names, outpath):
    data = per_test[per_test["setting_id"].isin(names)]
    plt.figure(figsize=(12, 0.6 * len(names) + 4))
    sns.boxplot(data=data, y="setting_id", x="margin", order=names)
    plt.axvline(0, linestyle="--", color="red")
    plt.title("Margin: J(true ref) - max J(other ref)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_roc(names, matrices, outpath):
    plt.figure(figsize=(9, 9))
    for name in names:
        df = matrices[name]
        fpr, tpr = ba.roc_points(ba.truth_mask(df).ravel(), df.to_numpy(dtype=float).ravel())
        plt.plot(fpr, tpr, label=name, lw=1.5)
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC: same-species vs other cells")
    plt.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_mt_vs_mf(table, outpath):
    data = table.assign(one_minus_MF=1 - table["MF"])
    plt.figure(figsize=(12, 8))
    order = [f for f in ba.FAMILY_ORDER if f in set(data["family"])]
    sns.scatterplot(data=data, x="MT", y="one_minus_MF", hue="family", hue_order=order,
                    s=18, alpha=0.6, linewidth=0)
    std = data[data["family"] == "standard"]
    plt.scatter(std["MT"], std["one_minus_MF"], s=90, facecolors="none", edgecolors="black", label="standard k")
    plt.ylabel("1 - MF")
    plt.title("MT vs (1 - MF)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=10)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_families(table, metric, outpath):
    """ metric vs parameter for the families with one parameter, one line per k """
    families = [f for f in LINE_FAMILIES if f in set(table["family"])]
    if not families or table[metric].isna().all():
        return False
    std = table[table["family"] == "standard"].set_index("k")[metric]
    fig, axes = plt.subplots(1, len(families), figsize=(6 * len(families), 6), squeeze=False)
    ks = sorted(table["k"].unique())
    colors = dict(zip(ks, sns.color_palette("viridis", len(ks))))
    for ax, fam in zip(axes[0], families):
        sub = table[table["family"] == fam]
        params = sorted(sub["param"].unique(), key=ba.param_sort_key)
        pos = {p: i for i, p in enumerate(params)}
        for k, grp in sub.groupby("k"):
            grp = grp.sort_values("param", key=lambda s: s.map(pos))
            ax.plot(grp["param"].map(pos), grp[metric], color=colors[k], lw=1.2, marker=".", label=f"k={k}")
            if k in std.index:
                ax.axhline(std[k], color=colors[k], lw=0.6, ls=":")
        step = max(1, len(params) // 12)
        ax.set_xticks(range(0, len(params), step), [params[i] for i in range(0, len(params), step)],
                      rotation=45, fontsize=10)
        ax.set_title(fam)
        ax.set_xlabel("masked position" if fam == "single" else "parameter", fontsize=12)
    axes[0][0].set_ylabel(metric)
    axes[0][-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9, title="dotted: standard")
    fig.suptitle(f"{metric} per family", fontsize=14)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return True


# =======================
# MAIN
# =======================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="output folder of encode2bit_benchmark.py")
    p.add_argument("--settings", required=True)
    p.add_argument("--out", default="analysis/metrics")
    p.add_argument("--outgroup", default="aeruginosa",
                   help="species name substring left out of the close_* metrics ('' = none)")
    p.add_argument("--sort-by", default="close_min_margin", help="metric used for ranking (descending)")
    p.add_argument("--top", type=int, default=20, help="number of top settings in the detailed plots")
    p.add_argument("--plot-metrics", nargs="+",
                   default=["close_min_margin", "close_separation", "MT", "close_MF", "macro_f1"])
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    settings = ba.load_settings(args.settings)
    matrices, missing = ba.load_matrices(args.results, settings)
    if missing:
        with open(os.path.join(args.out, "missing_settings.txt"), "w") as f:
            f.write("\n".join(missing) + "\n")
        print(f"Warning: {len(missing)} of {len(settings)} settings have no Jaccard matrix "
              f"(listed in missing_settings.txt)")
    if not matrices:
        raise SystemExit(f"No Jaccard matrices found in {args.results}/jaccard")

    rows, per_test = [], []
    for sid, df in matrices.items():
        rows.append({"setting_id": sid, **ba.matrix_metrics(df, args.outgroup)})
        per_test.extend(ba.per_test_table(sid, df))
    metrics = pd.DataFrame(rows).set_index("setting_id")
    if args.outgroup and metrics["close_MF"].isna().all():
        print(f"Warning: outgroup {args.outgroup!r} matches no genome, close_* metrics are empty")
    if args.sort_by not in metrics.columns:
        p.error(f"--sort-by {args.sort_by} is not a metric: {list(metrics.columns)}")

    table = settings.loc[metrics.index].join(metrics).join(ba.load_stats(args.results, metrics.index))
    table = table.sort_values([args.sort_by, "roc_auc"], ascending=False)
    table.to_csv(os.path.join(args.out, "metrics.csv"), index=False)
    per_test = pd.DataFrame(per_test)
    per_test.to_csv(os.path.join(args.out, "per_test.csv"), index=False)

    # top settings plus the standard k-mers they are compared with
    top = table.index[:args.top].tolist()
    std = table[table["family"] == "standard"].sort_values("k").index.tolist()
    shown = top + [s for s in std if s not in top]
    facet_heatmap(shown, matrices, os.path.join(args.out, "top_facet_heatmap.png"))
    plot_margins(per_test, shown, os.path.join(args.out, "top_margins.png"))
    plot_roc(top, matrices, os.path.join(args.out, "top_roc.png"))
    plot_mt_vs_mf(table, os.path.join(args.out, "mt_vs_mf.png"))
    for metric in args.plot_metrics:
        if metric in table.columns:
            plot_families(table, metric, os.path.join(args.out, f"families_{metric}.png"))

    print(f"{len(table)} settings scored. Top 5 by {args.sort_by}:")
    print(table[["family", "k", "param", "weight", args.sort_by, "separation", "macro_f1"]].head().to_string())
    print(f"Done. Tables and plots saved to: {args.out}")


if __name__ == "__main__":
    main()
