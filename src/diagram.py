"""Draw the architecture diagram for the slides and the report.

    python src/diagram.py            # writes figures/architecture.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
INK, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8984"
FILL = {"data": "#f0efec", "model": "#e7f1fb", "arm_a": "#e7f1fb", "arm_b": "#f9ece7",
        "train": "#e5f4e4", "v3": "#efedff"}
EDGE = {"data": "#b5b4ae", "model": "#2a78d6", "arm_a": "#2a78d6", "arm_b": "#eb6834",
        "train": "#008300", "v3": "#6250d6"}


def box(ax, x, y, w, h, title, body="", kind="model", title_size=12.5, body_size=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=FILL[kind], edgecolor=EDGE[kind], linewidth=1.6))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold", color=INK)
    if body:
        ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=body_size,
                color=MUTED, linespacing=1.45)


def arrow(ax, a, b, style="-|>", color=LINE, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=16, color=color,
                                 linewidth=1.6, linestyle=ls, shrinkA=2, shrinkB=2))


def main() -> None:
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(0.2, 8.75, "One transformer, two inputs: does seeing neighboring sensors help?",
            fontsize=17, fontweight="bold", color=INK, va="top")

    # Data pipeline (left column)
    box(ax, 0.2, 6.0, 3.1, 2.1, "METR-LA",
        "207 LA highway sensors\nspeed every 5 min\nMar 1 to Jun 27, 2012\ndirected road graph", "data")
    box(ax, 0.2, 2.9, 3.1, 2.7, "Preparation",
        "chronological split\n70% train / 15% val / 15% test\nscale on train only\n"
        "0 mph outages masked\n12 steps in, 12 steps out", "data")
    arrow(ax, (1.75, 6.0), (1.75, 5.6))

    # The two arms
    box(ax, 4.0, 5.55, 3.2, 2.15, "Arm A: target only",
        "1 sensor x 12 steps\n[speed, real-or-missing flag]\ninput 12 x 2\n167,116 parameters", "arm_a")
    box(ax, 4.0, 2.95, 3.2, 2.35, "Arm B: + 5 neighbors",
        "6 sensors x 12 steps\n(top 5 by road-graph weight)\ninput 12 x 12\n167,756 parameters", "arm_b")
    arrow(ax, (3.3, 4.6), (4.0, 6.4))
    arrow(ax, (3.3, 4.2), (4.0, 4.1))
    ax.text(5.6, 2.75, "same seeds, same windows,\nonly 640 parameters apart (0.4%)",
            ha="center", va="top", fontsize=10.5, color=INK, style="italic")

    # The shared model (centre)
    ax.add_patch(FancyBboxPatch((7.75, 2.2), 5.0, 5.85, boxstyle="round,pad=0,rounding_size=0.15",
                                facecolor="white", edgecolor=EDGE["model"], linewidth=1.4,
                                linestyle=(0, (5, 3))))
    ax.text(10.25, 7.95, "Shared encoder-only transformer", ha="center", va="top",
            fontsize=13, fontweight="bold", color=EDGE["model"])
    box(ax, 8.1, 6.45, 4.3, 1.0, "Input projection", "each time step -> 64 numbers",
        title_size=11.5, body_size=10)
    box(ax, 8.1, 5.15, 4.3, 1.0, "+ positional encoding", "sine / cosine: order of the 12 steps",
        title_size=11.5, body_size=10)
    box(ax, 8.1, 3.55, 4.3, 1.3, "Transformer encoder x 2",
        "4-head self-attention over 12 steps\nfeed-forward 128, pre-norm, dropout 0.1",
        title_size=11.5, body_size=10)
    box(ax, 8.1, 2.45, 4.3, 0.85, "Head", "flatten 768 -> 128 -> 12", title_size=11.5, body_size=10)
    for y0, y1 in [(6.45, 6.15), (5.15, 4.85), (3.55, 3.3)]:
        arrow(ax, (10.25, y0), (10.25, y1))
    arrow(ax, (7.2, 6.6), (8.1, 6.95), color=EDGE["arm_a"])
    arrow(ax, (7.2, 4.1), (8.1, 6.75), color=EDGE["arm_b"])

    # Output
    box(ax, 13.3, 5.0, 2.5, 2.1, "Forecast", "next 60 minutes\n12 speeds, one\nevery 5 min", "data")
    arrow(ax, (12.4, 2.9), (13.3, 5.5))
    arrow(ax, (14.55, 5.0), (14.55, 4.6))

    # Training and evaluation strip
    box(ax, 13.3, 1.6, 2.5, 3.0, "Evaluation",
        "masked MAE in mph\n15 / 30 / 60 min\ncongested (<45 mph)\nvs free flow\npaired t-test\nacross seeds",
        "train", body_size=10)
    box(ax, 0.2, 0.05, 12.55, 1.9, "Training (both arms identical)",
        "loss: mean absolute error on real readings only   |   Adam, lr 0.001, batch 256, grad clip 5\n"
        "validation half 1 stops training, half 2 picks the model   |   test set read once\n"
        "neighbor dropout variant (Section 5.10): each neighbor switched off for a whole window with p = 0.1",
        "train", body_size=10.5)

    fig.savefig(ROOT / "figures" / "architecture.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    print("wrote figures/architecture.png")

    # Improved model (v3) as its own figure
    fig, ax = plt.subplots(figsize=(16, 5.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    ax.text(0.2, 5.45, "Improved model (v3): ideas adapted from TrafFormer",
            fontsize=17, fontweight="bold", color=INK, va="top")
    box(ax, 0.2, 2.3, 3.4, 2.5, "One token per\n(sensor, time step)",
        "\n6 sensors x 12 steps = 72 tokens\neach token: [speed, flag]\n-> 64 numbers", "v3")
    box(ax, 4.2, 2.3, 3.6, 2.5, "Added to every token",
        "+ position in the hour\n+ sensor embedding\n   (which sensor is this?)\n"
        "+ time of day (288 slots)\n+ day of week (7)", "v3")
    box(ax, 8.4, 2.3, 3.4, 2.5, "Spatio-temporal\nattention x 2",
        "\nattends across sensors\nand time together:\ncan follow one neighbor\nand ignore another", "v3")
    box(ax, 12.4, 2.3, 3.4, 2.5, "Head + shortcut",
        "reads the 12 target tokens\noutput = last real speed\n+ predicted change", "v3")
    for x0, x1 in [(3.6, 4.2), (7.8, 8.4), (11.8, 12.4)]:
        arrow(ax, (x0, 3.55), (x1, 3.55), color=EDGE["v3"])
    ax.text(8.0, 1.95, "Error, mean of 6 sensors (mph):  target only 4.07 -> 3.81    "
            "+ neighbors 4.45 -> 3.97.    Arms now 320 parameters apart.",
            ha="center", va="top", fontsize=12, color=INK)
    ax.text(8.0, 1.35, "Time of day gives the biggest gain; with it, free-flow neighbors add about 0.\n"
            "Attention across sensors does not reliably help (significant at 1 of 6 sensors).",
            ha="center", va="top", fontsize=12, color=MUTED, linespacing=1.5)
    fig.savefig(ROOT / "figures" / "architecture_v3.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    print("wrote figures/architecture_v3.png")


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    main()
