"""Figure 2 of the report: gain from neighbors against congestion rate.

One point per sensor from the 20-sensor sweep (results/multi_sensor.csv,
two seeds each). The six sensors used for the rest of the study are labelled.

    python src/fig_gain_congestion.py      # writes figures/gain_vs_congestion.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parent.parent
CORE = ["716955", "773012", "717498", "772140", "717465", "717608"]
FREE_FLOW_BELOW = 0.12

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FREE, CONG = "#2a78d6", "#eb6834"


def main() -> None:
    d = pd.read_csv(ROOT / "results" / "multi_sensor.csv", dtype={"sensor": str})
    d["cong_pct"] = d.congestion_rate * 100
    r, p = pearsonr(d.congestion_rate, d.gain_pct)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    ax.axhline(0, color=MUTED, linewidth=1)
    ax.axvline(FREE_FLOW_BELOW * 100, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(FREE_FLOW_BELOW * 100 + 0.8, -24.3, "12%: free-flow threshold",
            color=MUTED, fontsize=8, va="bottom")

    free = d.congestion_rate < FREE_FLOW_BELOW
    ax.scatter(d.cong_pct[free], d.gain_pct[free], s=36, marker="o", color=FREE,
               edgecolor="white", linewidth=1.2, zorder=3,
               label=f"Free-flowing (below 12%), {free.sum()} sensors")
    ax.scatter(d.cong_pct[~free], d.gain_pct[~free], s=36, marker="s", color=CONG,
               edgecolor="white", linewidth=1.2, zorder=3,
               label=f"Congested (12% or more), {(~free).sum()} sensors")

    offsets = {"716955": (-6, 7, "right"), "773012": (6, 0, "left"),
               "717498": (6, 0, "left"), "772140": (6, -2, "left"),
               "717465": (3, 8, "left"), "717608": (-6, 4, "right")}
    for _, row in d[d.sensor.isin(CORE)].iterrows():
        dx, dy, ha = offsets[row.sensor]
        ax.annotate(row.sensor, (row.cong_pct, row.gain_pct), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=8,
                    color=INK)

    ax.text(0.99, 0.70, f"Pearson r = {r:.2f}, p = {p:.3f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.5, color=INK)
    ax.set_xlim(0, 76)
    ax.set_ylim(-25, 15)
    ax.set_xlabel("Share of the sensor's readings below 45 mph (%)", color=INK)
    ax.set_ylabel("Gain from neighbors (%)", color=INK)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, handletextpad=0.3)

    out = ROOT / "figures" / "gain_vs_congestion.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {out.relative_to(ROOT)}  (r = {r:.3f}, p = {p:.4f}, n = {len(d)})")


if __name__ == "__main__":
    main()
