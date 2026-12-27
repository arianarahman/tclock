"""Supplementary Figure S1: the difference in position at every timepoint.

One panel for each comparison. Each point is one donor or replicate: the
position of its perturbed sample minus the position of its control sample at
that timepoint, on the pooled held-out reference. The bar is the mean across
donors or replicates.

Author: Ariana Rahman
"""
import os

import pandas as pd
import matplotlib.pyplot as plt

from figstyle import (setup, save, RESULTS, TWO_COLUMN, MM, INK, RULE, BLUE,
                      SURFACE)

PANELS = [
    ("RHOG knockout, CD8", "GSE266618 CD8 RHOG knockout"),
    ("RHOG knockout, CD4", "GSE266618 CD4 RHOG knockout"),
    ("NR4A1 knockout", "GSE272885 NR4A1 knockout"),
    ("SOCS3 knockout", "GSE272885 SOCS3 knockout"),
    ("NR4A1 + SOCS3 knockout", "GSE272885 NR4A1+SOCS3 knockout"),
    ("GSK-J4", "GSE305767 motor neurons, GSK-J4"),
    ("Rab35 vs scrambled", "GSE209876 hepatocytes, Rab35 vs scrambled"),
    ("Scrambled vs lipid only", "GSE209876 hepatocytes, scrambled vs mock"),
    ("Rab35 vs lipid only", "GSE209876 hepatocytes, Rab35 vs mock"),
    ("DMOG", "GSE165998 monocytes, DMOG"),
    ("Oleic acid", "GSE231458 CD4 T cells, oleic acid"),
    ("NICD3", "GSE168126 airway epithelium, NICD3"),
]


def tick(t, unit):
    if unit == "days":
        return f"{t:g}"
    return f"{t:g}"


def draw(ax, d, title):
    unit = d.time_unit.iloc[0]
    w = d.pivot_table(index=["donor", "time"], columns="arm", values="position")
    w = (w.perturbed - w.control).dropna().rename("diff").reset_index()
    times = sorted(w.time.unique())
    x = {t: i for i, t in enumerate(times)}
    ax.axhline(0, color=RULE, lw=0.8, zorder=1)
    donors = sorted(w.donor.unique())
    for t, g in w.groupby("time"):
        g = g.sort_values("donor")
        n = len(g)
        for j, v in enumerate(g["diff"]):
            dx = (j - (n - 1) / 2) * min(0.11, 0.5 / max(n, 1))
            ax.plot(x[t] + dx, v, "o", ms=2.8, color=BLUE, alpha=0.45,
                    mec="none", zorder=3)
        ax.plot([x[t] - 0.32, x[t] + 0.32], [g["diff"].mean()] * 2, color=BLUE,
                lw=1.6, zorder=4)
    ax.set_xticks(range(len(times)))
    ax.set_xticklabels([tick(t, unit) for t in times])
    ax.set_xlim(-0.6, len(times) - 0.4)
    lo, hi = w["diff"].min(), w["diff"].max()
    pad = 0.12 * max(hi - lo, 1e-9)
    ax.set_ylim(min(lo, 0) - pad, max(hi, 0) + pad)
    ax.set_title(f"{title} ({len(donors)})", loc="left", pad=3, fontsize=7,
                 color=INK)
    ax.set_xlabel("Hours" if unit == "hours" else "Days", labelpad=1.5)
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
    ax.locator_params(axis="y", nbins=5)
    return unit


if __name__ == "__main__":
    setup()
    p = pd.read_csv(os.path.join(RESULTS, "placements.csv"))
    fig, axes = plt.subplots(4, 3, figsize=(TWO_COLUMN, 150 * MM))
    for ax, (title, name) in zip(axes.ravel(), PANELS):
        unit = draw(ax, p[p.dataset == name], title)
        ax.set_ylabel("Perturbed \u2212 control (h)" if unit == "hours"
                      else "Perturbed \u2212 control (days)", labelpad=2)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.97, bottom=0.05,
                        wspace=0.36, hspace=0.62)
    save(fig, "figureS1")
