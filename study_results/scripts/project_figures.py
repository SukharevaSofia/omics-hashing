"""
Figures of the course slides (Project 2. Metagenomics).

    python project_figures.py ../tables/metrics_jaccard.csv ../frame_query_grid/jaccard_all ../figures

Writes into the output folder:
    methods_settings_frames.png   the six ways to read a window and the frames of a spaced pattern
    trade_off_all_frames.png      MT vs (1 - MF) of all settings with the all-frames patterns (rings)
    key_settings.png              close min margin of the contiguous k-mers, Kraken 2 defaults and the best setting
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_approaches import (BASE_COLOR, GRID, INK, MUTED, STYLE, SURFACE, SCORES, draw_points, draw_rings,
                             load, load_frames, style_axes)

SECONDARY = "#52514e"
VALUES_X = 0.615  # right edge of the column of table sizes in key_settings.png
SKIPPED = "#b9b8b0"  # outline of a skipped base
# (approach, label, pattern, number of settings): one window of 14 bases each
SETTINGS = [
    ("base", "contiguous k-mer", "11111111111111", 31),
    ("masked", "masked (Kraken 2 seed)", "11111111010101", 2280),
    ("minimizer", "minimizer: l-mer in k", "00111111111100", 309),
    ("masked + minimizer", "masked minimizer", "00111111010100", 35334),
    ("spaced", "spaced 2_1", "11011011011011", 2770),
    ("spaced + masked", "spaced and masked", "11011001011011", 35040),
]
FRAMES = [("frame 0", "110110110110", "the pattern of kmer_split.py -g 2 1"),
          ("frame 1", "101101101101", "a second pattern"),
          ("frame 2", "011011011011", "frame 0 one base later")]
# setting_id: (label, approach), drawn top to bottom
KEY_SETTINGS = {
    "k40_gap_1_4": ("best: spaced 1_4 (span 196)", "spaced"),
    "k40_standard": ("contiguous 40-mer", "base"),
    "k35_standard": ("contiguous 35-mer", "base"),
    "k35_minimizer_31": ("Kraken 2 default: k = 35, l = 31", "minimizer"),
    "k31_standard": ("contiguous 31-mer", "base"),
    "k40_gap_1_2": ("spaced 1_2: skips a codon position", "spaced"),
    "k35_mask_then_minimizer_31_kraken2_7": ("Kraken 2 default + seed mask", "masked + minimizer"),
    "k24_standard": ("contiguous 24-mer", "base"),
}


def color_of(approach: str) -> str:
    return BASE_COLOR if approach == "base" else STYLE[approach]["color"]


def draw_strip(ax, bits: str, x: float, y: float, color: str, cell: float = 0.32) -> None:
    """ one cell per base of the window: filled = used, outlined = skipped """
    for i, bit in enumerate(bits):
        ax.add_patch(plt.Rectangle((x + i * cell, y), cell * 0.8, 0.5, linewidth=0.8,
                                   facecolor=color if bit == "1" else "none",
                                   edgecolor=color if bit == "1" else SKIPPED))


def methods_figure(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.55), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(1.1, 10.6)
    ax.text(0, 10.2, "A   Six ways to read a window (filled: base used)", fontsize=9, weight="bold", color=INK)
    ax.text(10, 9.55, "settings", fontsize=7, color=SECONDARY, ha="right")
    for row, (approach, label, bits, count) in enumerate(SETTINGS):
        y = 8.9 - row * 0.8
        draw_strip(ax, bits, 0, y, color_of(approach), cell=0.3)
        ax.text(4.4, y + 0.25, label, fontsize=8, color=INK, va="center")
        ax.text(10, y + 0.25, f"{count:,}", fontsize=8, color=SECONDARY, va="center", ha="right")
    ax.text(0, 3.75, "B   Frames of the spaced pattern 2_1", fontsize=9, weight="bold", color=INK)
    for row, (label, bits, note) in enumerate(FRAMES):
        y = 2.85 - row * 0.8
        ax.text(0, y + 0.25, label, fontsize=8, color=INK, va="center")
        draw_strip(ax, bits, 1.15, y, STYLE["spaced"]["color"] if row < 2 else SKIPPED, cell=0.3)
        ax.text(5.0, y + 0.25, note, fontsize=8, color=SECONDARY, va="center")
    fig.tight_layout(pad=0.2)
    fig.savefig(out / "methods_settings_frames.png", dpi=300, facecolor=SURFACE)
    plt.close(fig)


def trade_off_figure(m: pd.DataFrame, frames: pd.DataFrame, out: Path) -> None:
    """ all settings and the zoom of plot_approaches.overview, with the all-frames patterns as rings """
    score = SCORES["jaccard"]
    zoom = score["zoom"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=SURFACE)
    for ax in (left, right):
        style_axes(ax)
        ax.tick_params(labelsize=10)
        ax.set_xlabel("MT (mean Jaccard to the own reference)", color=INK, fontsize=11)
        ax.set_ylabel("1 − MF (MF: mean Jaccard to the other references)", color=INK, fontsize=11)
    draw_points(left, m, size=4, alpha=0.45)
    draw_rings(left, frames, size=24)
    left.add_patch(plt.Rectangle((zoom["x"][0], zoom["y"][0]), zoom["x"][1] - zoom["x"][0], zoom["y"][1] - zoom["y"][0],
                                 fill=False, edgecolor=INK, linewidth=0.8, zorder=9))
    left.set_title(f"All {len(m):,} settings", loc="left", color=INK, fontsize=12)
    draw_points(right, m, size=9, alpha=0.5, base_scale=4)
    draw_rings(right, frames, size=60)
    ids = m.set_index("setting_id")
    # the larger font of the slide needs the codon label on two lines, below the rings
    labels = {**score["labels"], "k40_gap_1_2": ("spaced, never reading one codon\nposition (here 1 used, 2 skipped)",
                                                0.851, 0.756)}
    for sid, (text, text_x, text_y) in labels.items():
        right.annotate(text, (ids.loc[sid, "MT"], ids.loc[sid, "one_minus_MF"]), (text_x, text_y), fontsize=9,
                       color=INK, zorder=10,
                       arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6, shrinkA=0, shrinkB=3))
    right.set_xlim(*zoom["x"])
    right.set_ylim(*zoom["y"])
    right.set_title("Zoom on the long k-mers (box on the left)", loc="left", color=INK, fontsize=12)

    counts = m.approach.value_counts()
    handles = [plt.Line2D([], [], linestyle="", marker="D", markersize=7, color=BASE_COLOR,
                          label=f"contiguous k-mer, k = 10–40 ({counts['base']})")]
    for name in ["minimizer", "masked + minimizer", "masked", "spaced", "spaced + masked"]:
        handles.append(plt.Line2D([], [], linestyle="", markersize=7, label=f"{name} ({counts[name]:,})", **STYLE[name]))
    handles.append(plt.Line2D([], [], linestyle="", marker="o", markersize=9, markerfacecolor="none",
                              markeredgecolor="#12343b", markeredgewidth=1.2,
                              label=f"spaced, all frames on both sides ({len(frames)})"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(out / "trade_off_all_frames.png", dpi=250, facecolor=SURFACE)
    plt.close(fig)


def key_settings_figure(m: pd.DataFrame, out: Path) -> None:
    """ dot plot: the margins differ by tenths, so the axis does not start at 0 """
    ids = m.set_index("setting_id")
    rows = list(KEY_SETTINGS.items())
    fig, ax = plt.subplots(figsize=(5.0, 3.5), facecolor=SURFACE)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    for i, (sid, (label, approach)) in enumerate(rows):
        y = len(rows) - 1 - i
        value = ids.loc[sid, "close_min_margin"]
        ax.hlines(y, 0.40, value, color=GRID, linewidth=1, zorder=1)
        ax.scatter(value, y, s=55, color=color_of(approach), zorder=3, edgecolors=SURFACE, linewidths=1)
        ax.text(value + 0.004, y, f"{value:.3f}", fontsize=7.5, color=INK, va="center")
        ax.text(VALUES_X, y, f"{ids.loc[sid, 'distinct_values_mean'] / 1e6:.1f} M", fontsize=7.5, color=SECONDARY,
                va="center", ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _ in reversed([v for _, v in rows])], fontsize=7.5, color=INK)
    ax.set_xlim(0.40, VALUES_X + 0.002)
    ax.set_xticks([0.40, 0.45, 0.50, 0.55])
    ax.set_xlabel("close min margin (higher separates better)", color=INK, fontsize=8)
    ax.text(VALUES_X, len(rows) - 0.35, "values per genome", fontsize=7, color=SECONDARY, ha="right")
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "key_settings.png", dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)



def main() -> None:
    m = load(sys.argv[1])
    out = Path(sys.argv[3])
    out.mkdir(exist_ok=True)
    methods_figure(out)
    trade_off_figure(m, load_frames(sys.argv[2], m), out)
    key_settings_figure(m, out)


if __name__ == "__main__":
    main()
