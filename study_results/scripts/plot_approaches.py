"""
MT vs (1 - MF) of every benchmark setting, coloured by approach.

    python plot_approaches.py ../tables/metrics_jaccard.csv ../figures --frames ../frame_query_grid/jaccard_all
    python plot_approaches.py ../tables/metrics_containment.csv ../figures --score containment

Writes <prefix>_by_approach.png/.svg (all settings + a zoom on the
high-weight end) and <prefix>_facets.png (one panel per approach). --score
names the score of the metrics table: jaccard (default, metrics.csv of
classification_metrics.py) or containment (output of containment_metrics.py).
--frames (the folder of frame_jaccard_benchmark.py runs, one subfolder per
pattern) adds mt_vs_1mf_all_frames.png/.svg: the spaced patterns with all
frames on both sides over all settings, scored by Jaccard like them.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

APPROACH = {"standard": "base", "minimizer": "minimizer",
            "mask_then_minimizer": "masked + minimizer", "minimizer_then_mask": "masked + minimizer",
            "prefix": "masked", "suffix": "masked", "kraken2": "masked", "random": "masked",
            "gap": "spaced", "gap_mask": "spaced + masked"}
# drawn bottom to top: the two large clouds first, the base k-mers last.
# Five hues checked pair by pair for colour-vision
# deficiency; each also has its own marker, because one pair is only 6.9 apart for deutans.
STYLE = {
    "spaced + masked": dict(color="#008300", marker="P"),
    "masked + minimizer": dict(color="#1baf7a", marker="v"),
    "masked": dict(color="#eda100", marker="s"),
    "spaced": dict(color="#e34948", marker="o"),
    "minimizer": dict(color="#2a78d6", marker="^"),
}
BASE_COLOR = "#0b0b0b"
FRAMES_COLOR = "#12343b"  # rings of the all-frames variants, a shape no approach uses
# the all-frames patterns named in the close-up (those away from the group on the
# curve) and the offset of each name from its ring, in points
FRAMES_LABELS = {"g1_2": (8, -12), "g1_3": (8, -12), "g1_4": (8, -12), "g1_5": (8, -12), "g2_1": (8, -12),
                 "g2_4": (8, -12), "g2_5": (2, -24)}
SURFACE, GRID, AXIS, MUTED, INK = "#fcfcfb", "#e1e0d9", "#c3c2b7", "#898781", "#0b0b0b"
# per score: file prefix, axis wording, zoom box, the lines of equal separation
# drawn in the zoom, and the labelled settings as setting_id: (text, x, y of the
# text) in data units of the zoom panel
SCORES = {
    "jaccard": dict(
        prefix="mt_vs_1mf",
        x_label="MT (mean Jaccard to the own reference)",
        y_label="1 − MF (MF: mean Jaccard to the other references)",
        zoom=dict(x=(0.850, 0.903), y=(0.745, 0.855)),
        separations=(0.64, 0.66, 0.68, 0.70),
        labels={
            "k20_standard": ("k = 20", 0.9005, 0.7715),
            "k30_standard": ("k = 30", 0.8848, 0.8065),
            "k40_standard": ("k = 40", 0.8705, 0.8330),
            "k40_gap_1_4": ("best: spaced, weight 40, span 196", 0.8565, 0.8515),
            "k35_minimizer_31": ("Kraken 2 default: k = 35, l = 31", 0.8825, 0.8320),
            "k35_mask_then_minimizer_31_kraken2_7": ("Kraken 2 default + seed mask (weight 24)", 0.8862, 0.8180),
            "k40_gap_1_2": ("spaced, never reading one codon position (here 1 used, 2 skipped)", 0.8510, 0.7760),
        }),
    "containment": dict(
        prefix="containment_mt_vs_1mf",
        x_label="MT (mean containment of a test in its own reference)",
        y_label="1 − MF (MF: mean containment in the other references)",
        zoom=dict(x=(0.900, 0.946), y=(0.665, 0.775)),
        separations=(0.62, 0.64, 0.66, 0.68),
        labels={
            "k20_standard": ("k = 20", 0.9365, 0.6905),
            "k30_standard": ("k = 30", 0.9262, 0.7240),
            "k40_standard": ("k = 40", 0.9170, 0.7520),
            "k40_gap_1_4": ("best: spaced, weight 40, span 196", 0.9035, 0.7720),
            "k35_minimizer_31": ("Kraken 2 default: k = 35, l = 31", 0.9255, 0.7400),
            "k35_mask_then_minimizer_31_kraken2_7": ("Kraken 2 default\n+ seed mask (weight 24)", 0.9312, 0.7075),
            "k40_gap_1_2": ("spaced, never reading one codon\nposition (here 1 used, 2 skipped)", 0.9010, 0.6830),
        }),
}


def load(path: str) -> pd.DataFrame:
    """ metrics.csv with an approach column and 1 - MF """
    m = pd.read_csv(path, keep_default_na=False, na_values=[""])
    m["approach"] = m.family.map(APPROACH)
    m["one_minus_MF"] = 1 - m.MF
    return m


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor="#52514e", labelsize=8)


def draw_points(ax, m: pd.DataFrame, size: float, alpha: float, only=None, base_scale: float = 6) -> None:
    """ every approach in its colour (or grey when another approach is highlighted), base k-mers on top """
    for name, style in STYLE.items():
        part = m[m.approach == name]
        if only is not None and name != only:
            ax.scatter(part.MT, part.one_minus_MF, s=size * 0.6, c="#d6d5cf", marker="o", linewidths=0, rasterized=True)
        else:
            ax.scatter(part.MT, part.one_minus_MF, s=size, c=style["color"], marker=style["marker"],
                       alpha=alpha, linewidths=0, rasterized=True)
    base = m[m.approach == "base"]
    ax.scatter(base.MT, base.one_minus_MF, s=size * base_scale, c=BASE_COLOR, marker="D", edgecolors=SURFACE, linewidths=0.6, zorder=5)


def overview(m: pd.DataFrame, out: Path, score: dict) -> None:
    zoom = score["zoom"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.6), facecolor=SURFACE)
    for ax in (left, right):
        style_axes(ax)
        ax.set_xlabel(score["x_label"], color=INK, fontsize=9)
        ax.set_ylabel(score["y_label"], color=INK, fontsize=9)
    draw_points(left, m, size=4, alpha=0.45)
    left.add_patch(plt.Rectangle((zoom["x"][0], zoom["y"][0]), zoom["x"][1] - zoom["x"][0], zoom["y"][1] - zoom["y"][0],
                                 fill=False, edgecolor=INK, linewidth=0.8, zorder=6))
    left.set_title(f"All {len(m):,} benchmark settings", loc="left", color=INK, fontsize=10)

    draw_points(right, m, size=9, alpha=0.5, base_scale=4)
    for separation in score["separations"]:  # MT - MF = const is a line of slope -1 here
        xs = pd.Series(zoom["x"])
        right.plot(xs, separation + 1 - xs, color=MUTED, linewidth=0.6, linestyle=(0, (2, 3)), zorder=1)
    right.text(zoom["x"][0] + 0.0005, zoom["y"][0] + 0.002,
               "Dotted: equal separation MT − MF = " + ", ".join(f"{s:.2f}" for s in score["separations"])
               + "\n(higher toward the upper left)", color="#52514e", fontsize=7, va="bottom")
    ids = m.set_index("setting_id")
    for sid, (text, text_x, text_y) in score["labels"].items():
        x, y = ids.loc[sid, "MT"], ids.loc[sid, "one_minus_MF"]
        right.annotate(text, (x, y), (text_x, text_y), fontsize=7.5, color=INK, zorder=7,
                       arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6, shrinkA=0, shrinkB=3))
    right.set_xlim(*zoom["x"])
    right.set_ylim(*zoom["y"])
    right.set_title("Zoom on the high-weight end (box on the left)", loc="left", color=INK, fontsize=10)

    counts = m.approach.value_counts()
    handles = [plt.Line2D([], [], linestyle="", marker="D", markersize=6, color=BASE_COLOR,
                          label=f"base: contiguous k-mer, k = 10–40 ({counts['base']})")]
    for name in ["minimizer", "masked + minimizer", "masked", "spaced", "spaced + masked"]:
        handles.append(plt.Line2D([], [], linestyle="", markersize=6, label=f"{name} ({counts[name]:,})", **STYLE[name]))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for suffix in ("png", "svg"):
        fig.savefig(out / f"{score['prefix']}_by_approach.{suffix}", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def facets(m: pd.DataFrame, out: Path, score: dict) -> None:
    names = ["minimizer", "masked + minimizer", "masked", "spaced", "spaced + masked"]
    fig, axes = plt.subplots(1, len(names), figsize=(15, 3.6), sharex=True, sharey=True, facecolor=SURFACE)
    for ax, name in zip(axes, names):
        style_axes(ax)
        draw_points(ax, m, size=3, alpha=0.6, only=name)
        ax.set_title(f"{name} ({(m.approach == name).sum():,})", loc="left", color=INK, fontsize=9)
        ax.set_xlabel("MT", color=INK, fontsize=8)
    axes[0].set_ylabel("1 − MF", color=INK, fontsize=8)
    fig.text(0.5, 0.01, "Black diamonds: base contiguous k-mers, k = 10–40. Grey: all other settings.",
             ha="center", color="#52514e", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / f"{score['prefix']}_facets.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def load_frames(folder: str, m: pd.DataFrame) -> pd.DataFrame:
    """
    The all_frames rows of every <folder>/<pattern>/metrics.csv of
    frame_jaccard_benchmark.py, in name order, with MT and 1 - MF of the
    benchmark setting of the same pattern (frame 0 on both sides) as MT_0 and
    one_minus_MF_0.
    """
    tables = [pd.read_csv(path) for path in sorted(Path(folder).glob("*/metrics.csv"))]
    frames = pd.concat(tables, ignore_index=True)
    frames = frames[frames.variant == "all_frames"].copy()
    frames["one_minus_MF"] = 1 - frames.MF
    ids = m.set_index("setting_id")
    frame_zero = ids.loc[[f"k{w}_gap_{p[1:]}" for w, p in zip(frames.weight, frames.pattern)]]
    frames["MT_0"] = frame_zero.MT.to_numpy()
    frames["one_minus_MF_0"] = frame_zero.one_minus_MF.to_numpy()
    return frames


def draw_rings(ax, frames: pd.DataFrame, size: float) -> None:
    ax.scatter(frames.MT, frames.one_minus_MF, s=size, facecolors="none", edgecolors=FRAMES_COLOR,
               linewidths=1.2, zorder=8)


def frames_overview(m: pd.DataFrame, frames: pd.DataFrame, out: Path) -> None:
    """ all settings with the all-frames variants as rings, and a close-up of
    the variants next to their frame-0 settings """
    score = SCORES["jaccard"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.6), facecolor=SURFACE)
    for ax in (left, right):
        style_axes(ax)
        ax.set_xlabel(score["x_label"], color=INK, fontsize=9)
        ax.set_ylabel(score["y_label"], color=INK, fontsize=9)
    draw_points(left, m, size=4, alpha=0.45)
    draw_rings(left, frames, size=30)
    xs = pd.concat([frames.MT, frames.MT_0])
    ys = pd.concat([frames.one_minus_MF, frames.one_minus_MF_0])
    pad_x, pad_y = (xs.max() - xs.min()) * 0.25, (ys.max() - ys.min()) * 0.25
    box_x, box_y = (xs.min() - pad_x, xs.max() + pad_x), (ys.min() - pad_y, ys.max() + pad_y)
    left.add_patch(plt.Rectangle((box_x[0], box_y[0]), box_x[1] - box_x[0], box_y[1] - box_y[0],
                                 fill=False, edgecolor=INK, linewidth=0.8, zorder=9))
    left.set_title(f"All {len(m):,} benchmark settings and {len(frames)} all-frames variants", loc="left",
                   color=INK, fontsize=10)

    draw_points(right, m, size=14, alpha=0.5, only="base", base_scale=4)
    right.scatter(frames.MT_0, frames.one_minus_MF_0, s=28, c=STYLE["spaced"]["color"], linewidths=0, zorder=7)
    draw_rings(right, frames, size=110)
    labelled = frames[frames.pattern.isin(FRAMES_LABELS)]
    for row in labelled.itertuples():
        right.annotate(row.pattern, (row.MT, row.one_minus_MF), xytext=FRAMES_LABELS[row.pattern], textcoords="offset points",
                       fontsize=7.5, color=INK, zorder=9)
    others = frames[~frames.pattern.isin(FRAMES_LABELS)]
    names = sorted(others.pattern, key=lambda p: tuple(int(n) for n in p[1:].split("_")))
    lines = [", ".join(names[i:i + 6]) for i in range(0, len(names), 6)]
    right.annotate("\n".join([f"the other {len(names)} patterns, on the curve:"] + lines),
                   (others.MT.min(), others.one_minus_MF.max()),
                   (box_x[0] + 0.52 * (box_x[1] - box_x[0]), box_y[1] - 0.03 * (box_y[1] - box_y[0])),
                   fontsize=7, color="#52514e", va="top",
                   arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6, shrinkA=2, shrinkB=6))
    right.set_xlim(*box_x)
    right.set_ylim(*box_y)
    weight = frames.weight.iloc[0]
    right.set_title(f"Close-up: weight {weight}, frame 0 (red) and all frames (ring); other settings grey",
                    loc="left", color=INK, fontsize=10)

    counts = m.approach.value_counts()
    handles = [plt.Line2D([], [], linestyle="", marker="D", markersize=6, color=BASE_COLOR,
                          label=f"base: contiguous k-mer, k = 10–40 ({counts['base']})")]
    for name in ["minimizer", "masked + minimizer", "masked", "spaced", "spaced + masked"]:
        handles.append(plt.Line2D([], [], linestyle="", markersize=6, label=f"{name} ({counts[name]:,})", **STYLE[name]))
    handles.append(plt.Line2D([], [], linestyle="", marker="o", markersize=8, markerfacecolor="none",
                              markeredgecolor=FRAMES_COLOR, markeredgewidth=1.2,
                              label=f"spaced, all frames on both sides ({len(frames)})"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for suffix in ("png", "svg"):
        fig.savefig(out / f"mt_vs_1mf_all_frames.{suffix}", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metrics", help="metrics table of all settings")
    p.add_argument("out", help="folder for the figures")
    p.add_argument("--score", choices=sorted(SCORES), default="jaccard")
    p.add_argument("--frames", help="folder of frame_jaccard_benchmark.py runs (Jaccard only)")
    args = p.parse_args()
    if args.frames and args.score != "jaccard":
        p.error("--frames goes with --score jaccard")
    m = load(args.metrics)
    out = Path(args.out)
    overview(m, out, SCORES[args.score])
    facets(m, out, SCORES[args.score])
    if args.frames:
        frames_overview(m, load_frames(args.frames, m), out)


if __name__ == "__main__":
    main()
