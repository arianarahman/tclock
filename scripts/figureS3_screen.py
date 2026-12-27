"""Supplementary Figure S3: a pooled single-cell screen needs size-matched control groups.

(a) Position of a pooled profile against the number of cells pooled, for groups
    of non-targeting cells and for each lane's whole non-targeting pool.
(b) The shift of each knockout against its lane's control pool, and the same
    knockouts scored against control groups of their own size.
(c) Position score against residual score for every knockout, with the
    knockouts the screen's own authors could recognise at 24 hours marked.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figstyle import (setup, save, panel, RESULTS, TWO_COLUMN, MM, INK, MUTED,
                      RULE, BLUE, ORANGE, GREY, SURFACE)

LABELS = {"Ifnar1": (-6, 3), "Irf9": (6, 3), "Jak1": (6, -3), "Stat2": (-6, 2),
          "Tyk2": (-6, 5), "Myd88": (6, -2), "Sfpq": (6, 0), "Myc": (5, 5),
          "Prmt1": (5, -6)}


def load():
    pos = pd.read_csv(os.path.join(RESULTS, "screen_positions.csv"),
                      keep_default_na=False)
    sc = pd.read_csv(os.path.join(RESULTS, "screen_scores.csv"),
                     keep_default_na=False)
    sets = pd.read_csv(os.path.join(RESULTS, "screen_published_sets.csv"),
                       keep_default_na=False)
    sc = sc.merge(sets[["target", "recognised_24h"]], on="target")
    sc["recognised_24h"] = sc.recognised_24h.astype(str) == "True"
    return pos, sc


def panel_a(ax, pos):
    g = pos[pos.kind == "control group"]
    s = g.groupby("cells").position.agg(["mean", "sem"])
    ax.errorbar(s.index, s["mean"], yerr=1.96 * s["sem"], fmt="o-", ms=3.6,
                lw=1.2, color=GREY, mec=SURFACE, mew=0.5, elinewidth=0.9,
                zorder=3)
    pool = pos[pos.kind == "control pool"]
    ax.plot(pool.cells, pool.position, "D", ms=3.8, color=SURFACE, mec=GREY,
            mew=1.0, zorder=3)
    k = pos[pos.kind == "knockout"]
    med = float(k.cells.median())
    ax.axvline(med, color=BLUE, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.text(med * 1.12, 23.6, f"median knockout\nprofile, {med:.0f} cells",
            fontsize=6.3, color=INK, ha="left", va="top")
    ax.text(125, 9.4, "control groups\n(mean, 95% interval)", fontsize=6.3,
            color=MUTED, ha="left", va="top")
    ax.text(600, 12.6, "whole control\npool of a lane", fontsize=6.3,
            color=MUTED, ha="center", va="top")
    ax.set_xscale("log")
    ax.set_xlim(8, 1150)
    ax.set_xticks([10, 30, 100, 300, 1000])
    ax.set_xticklabels(["10", "30", "100", "300", "1000"])
    ax.minorticks_off()
    ax.set_ylim(0, 25)
    ax.set_yticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Cells pooled into the profile")
    ax.set_ylabel("Position on the path (h)")


def hist(ax, values, color, bins, xlabel, note):
    ax.hist(values, bins=bins, color=color, edgecolor=SURFACE, linewidth=0.6)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Knockouts")
    ax.text(0.03, 0.95, note, transform=ax.transAxes, fontsize=6.3, color=INK,
            ha="left", va="top")


def panel_c(ax, sc):
    ax.axvline(0, color=RULE, lw=0.7, zorder=1)
    ax.axhline(0, color=RULE, lw=0.7, zorder=1)
    rest, rec = sc[~sc.recognised_24h], sc[sc.recognised_24h]
    ax.plot(rest.Z_position, rest.Z_residual, "o", ms=3.2, color=GREY,
            mec=SURFACE, mew=0.4, alpha=0.9, zorder=2,
            label=f"Other knockouts ({len(rest)})")
    ax.plot(rec.Z_position, rec.Z_residual, "o", ms=4.2, color=BLUE,
            mec=SURFACE, mew=0.5, zorder=3,
            label=f"Recognised at 24 h by the\nscreen's authors ({len(rec)})")
    for name, (dx, dy) in LABELS.items():
        r = sc[sc.target == name].iloc[0]
        ax.annotate(name, (r.Z_position, r.Z_residual), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.3, color=INK,
                    fontstyle="italic",
                    ha="right" if dx < 0 else ("left" if dx > 0 else "center"),
                    va="center")
    ax.set_xlim(-6.0, 5.0)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_ylim(-25.5, 4)
    ax.set_xlabel("Position score (Z; negative is behind)")
    ax.set_ylabel("Residual score (Z)")
    leg = ax.legend(loc="center right", bbox_to_anchor=(1.03, 0.585),
                    handletextpad=0.2, borderaxespad=0.2, labelspacing=0.5,
                    frameon=True, borderpad=0.5)
    leg.get_frame().set(edgecolor=RULE, linewidth=0.6, facecolor=SURFACE)


if __name__ == "__main__":
    setup()
    pos, sc = load()
    fig = plt.figure(figsize=(TWO_COLUMN, 62 * MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 0.95, 1.15], wspace=0.42,
                          hspace=0.95, left=0.058, right=0.992, top=0.90,
                          bottom=0.145)
    a = fig.add_subplot(gs[:, 0])
    b1 = fig.add_subplot(gs[0, 1])
    b2 = fig.add_subplot(gs[1, 1])
    c = fig.add_subplot(gs[:, 2])
    panel_a(a, pos)
    neg = float((sc.raw_shift < 0).mean())
    hist(b1, sc.raw_shift, ORANGE, np.arange(-19, 4, 1.0),
         "Shift against the lane's control pool (h)",
         f"{100 * neg:.0f}% behind")
    negz = float((sc.Z_position < 0).mean())
    hist(b2, sc.Z_position, BLUE, np.arange(-4, 4.5, 0.5),
         "Score against size-matched controls (Z)",
         f"{100 * negz:.0f}% behind")
    b2.set_xlim(-4.2, 4.2)
    panel_c(c, sc)
    panel(a, "a", "Position depends on cells pooled", x=-0.13, y=1.045)
    panel(b1, "b", "Unmatched and matched controls", x=-0.16, y=1.11)
    panel(c, "c", "Scores of 134 knockouts", x=-0.13, y=1.045)
    save(fig, "figureS3")
