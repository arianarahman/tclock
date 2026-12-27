"""Supplementary Figure S2: cellAlign offsets against the offsets it gives between control donors.

cellAlign aligns one pooled trajectory to another, so its offset is a single
number per comparison with no interval. For each study the figure sets the
offset of the perturbed arm against the control arm beside the offsets obtained
when one control donor is aligned against the remaining control donors, where
no offset should be found.

Author: Ariana Rahman
"""
import os

import pandas as pd
import matplotlib.pyplot as plt

from figstyle import (setup, save, RESULTS, ONE_COLUMN, MM, INK, MUTED, RULE,
                      BLUE, GREY, SURFACE)

STUDIES = [
    ("GSE266618", "RHOG knockout,\nCAR T cells"),
    ("GSE272885", "NR4A1, SOCS3 and\ndouble knockout,\nCAR T cells"),
    ("GSE165998", "DMOG,\nmonocytes"),
]


def load():
    real = pd.read_csv(os.path.join(RESULTS, "cellalign_comparison.csv"))
    null = pd.read_csv(os.path.join(RESULTS, "cellalign_nulls.csv"))
    for d in (real, null):
        d["accession"] = d.dataset.str.split().str[0]
    return real, null


def levels(values, gap=1.0):
    """Stacking level for each value, so that near-equal offsets stay countable."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed, out = [], [0] * len(values)
    for i in order:
        level = 0
        while any(lv == level and abs(values[i] - v) < gap for v, lv in placed):
            level += 1
        placed.append((values[i], level))
        out[i] = level
    return out


def draw(real, null):
    fig, ax = plt.subplots(figsize=(ONE_COLUMN, 62 * MM))
    ax.axvline(0, color=RULE, lw=0.8, zorder=1)
    pitch, step = 1.25, 0.17
    ticks = []
    for i, (acc, label) in enumerate(STUDIES):
        y = -i * pitch
        n = null.loc[null.accession == acc, "implied_offset"].values
        r = real.loc[real.accession == acc, "implied_offset"].values
        ax.plot(n, [y + 0.13 + step * lv for lv in levels(n)], "o", ms=4.4,
                color=SURFACE, mec=GREY, mew=1.1, zorder=3, clip_on=False,
                label="One control donor against the other controls" if not i else None)
        ax.plot(r, [y - 0.13 - step * lv for lv in levels(r)], "o", ms=4.4,
                color=BLUE, mec=SURFACE, mew=0.5, zorder=4, clip_on=False,
                label="Perturbed arm against control arm" if not i else None)
        ticks.append(y)
        if i:
            ax.axhline(y + pitch / 2, color=RULE, lw=0.5, zorder=0)
    ax.set_yticks(ticks)
    ax.set_yticklabels([s[1] for s in STUDIES], color=INK, fontsize=6.5)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-2 * pitch - 0.62, 0.62)
    ax.set_xlim(-22, 16)
    ax.set_xticks([-20, -10, 0, 10])
    ax.set_xticklabels(["\u221220", "\u221210", "0", "10"])
    ax.set_xlabel("cellAlign offset, hours (negative is behind)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.38, 1.0), ncol=1,
              handletextpad=0.3, borderaxespad=0.2, labelspacing=0.3)
    fig.subplots_adjust(left=0.27, right=0.975, top=0.86, bottom=0.155)
    save(fig, "figureS2")


if __name__ == "__main__":
    setup()
    real, null = load()
    print(real[["dataset", "implied_offset"]].to_string(index=False))
    print(null[["dataset", "implied_offset"]].to_string(index=False))
    draw(real, null)
