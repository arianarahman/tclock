"""Figure 1: what is measured, on real data.

a  One reference path drawn on its own first two principal axes, with the
   samples of the donor it was built without. The 72 hour pair is joined to
   the points of the path each sample is placed at.
b  Position against time in culture for every CD8 sample of GSE266618.
c  The 21 paired differences of GSE165998, by donor, with each donor's mean.

Needs results/placements.csv and results/path_projection.csv, which
scripts/placements.py writes.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figstyle import (setup, panel, save, RESULTS, TWO_COLUMN, MM, INK, MUTED,
                      RULE, BLUE, GREY, SURFACE)


def path_panel(ax):
    d = pd.read_csv(os.path.join(RESULTS, "path_projection.csv"))
    p = d[d.kind == "path"]
    s = d[d.kind == "sample"]
    ax.plot(p.x, p.y, color=INK, lw=1.1, zorder=2)
    nodes = [0.0, 24.0, 72.0, 168.0, 240.0]
    centre = np.array([p.x.mean(), p.y.mean()])
    for t in nodes:
        r = p.iloc[(p.time - t).abs().argmin()]
        ax.plot(r.x, r.y, "o", ms=3.2, color=INK, zorder=3)
        out = np.array([r.x, r.y]) - centre
        out = out / np.linalg.norm(out) * 11           # points, away from the loop
        ax.annotate(f"{int(t)} h", (r.x, r.y), xytext=tuple(out),
                    textcoords="offset points", fontsize=6.5, color=MUTED,
                    ha="center", va="center")

    for arm, colour in (("control", GREY), ("perturbed", BLUE)):
        for _, r in s[s.arm == arm].iterrows():
            hi = r.time == 72.0
            ax.plot(r.x, r.y, "o", ms=5.2 if hi else 3.6, color=colour,
                    alpha=1.0 if hi else 0.45, mec=SURFACE, mew=0.7, zorder=5)
            if hi:
                q = p.iloc[(p.time - r.position).abs().argmin()]
                ax.plot([r.x, q.x], [r.y, q.y], color=colour, lw=0.9,
                        ls=(0, (2, 1.5)), zorder=4)
                ax.plot(q.x, q.y, "o", ms=3.0, mfc=SURFACE, mec=colour, mew=1.0,
                        zorder=6)

    c = s[(s.arm == "control") & (s.time == 72.0)].iloc[0]
    k = s[(s.arm == "perturbed") & (s.time == 72.0)].iloc[0]
    # both labels sit inside the loop, where nothing else is drawn
    ax.annotate(f"control, 72 h\nplaced at {c.position:.0f} h", (c.x, c.y),
                xytext=(centre[0] - 0.12, centre[1] + 0.22), textcoords="data",
                fontsize=6.5, color=MUTED, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=RULE, lw=0.6,
                                shrinkA=2, shrinkB=3))
    ax.annotate(f"RHOG knockout, 72 h\nplaced at {k.position:.0f} h",
                (k.x, k.y), xytext=(centre[0] + 0.10, centre[1] - 0.22),
                textcoords="data", fontsize=6.5, color=INK, ha="center",
                va="center",
                arrowprops=dict(arrowstyle="-", color=RULE, lw=0.6,
                                shrinkA=2, shrinkB=3))
    ax.set_xlabel("First axis of the path")
    ax.set_ylabel("Second axis of the path")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.16)


def age_panel(ax):
    d = pd.read_csv(os.path.join(RESULTS, "placements.csv"))
    d = d[d.dataset == "GSE266618 CD8 RHOG knockout"]
    times = sorted(d.time.unique())
    x = {t: i for i, t in enumerate(times)}
    ax.plot(range(len(times)), times, color=RULE, lw=0.8, zorder=1)
    for arm, colour, dx in (("control", GREY, -0.09), ("perturbed", BLUE, 0.09)):
        for donor, g in d[d.arm == arm].groupby("donor"):
            g = g.sort_values("time")
            ax.plot([x[t] + dx for t in g.time], g.position, "-", color=colour,
                    lw=0.7, alpha=0.55, zorder=2)
            ax.plot([x[t] + dx for t in g.time], g.position, "o", ms=3.4,
                    color=colour, mec=SURFACE, mew=0.5, zorder=3)
    ax.set_xticks(range(len(times)))
    ax.set_xticklabels([f"{int(t)}" for t in times])
    ax.set_yticks(times)
    ax.set_xlabel("Time in culture with tumour cells (h)")
    ax.set_ylabel("Position on the reference path (h)")
    handles = [plt.Line2D([], [], marker="o", ls="-", lw=0.7, ms=3.4, color=c,
                          mec=SURFACE, mew=0.5, label=name)
               for name, c in (("Control", GREY), ("RHOG knockout", BLUE))]
    ax.legend(handles=handles, loc="upper left", handlelength=1.6,
              handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3)
    ax.set_xlim(-0.45, len(times) - 0.55)
    ax.set_ylim(-12, 252)


def donor_panel(ax):
    d = pd.read_csv(os.path.join(RESULTS, "placements.csv"))
    d = d[d.dataset == "GSE165998 monocytes, DMOG"]
    w = d.pivot_table(index=["donor", "time"], columns="arm", values="position")
    w["diff"] = w.perturbed - w.control
    w = w.dropna().reset_index()
    donors = sorted(w.donor.unique())
    marks = {2.0: "o", 10.0: "s", 24.0: "^"}
    ax.axhline(0, color=RULE, lw=0.8, zorder=1)
    for i, donor in enumerate(donors):
        g = w[w.donor == donor]
        for j, (_, r) in enumerate(g.sort_values("time").iterrows()):
            ax.plot(i + (j - 1) * 0.17, r["diff"], marks[r.time], ms=3.2,
                    color=BLUE, alpha=0.45, mec="none", zorder=3)
        ax.plot([i - 0.3, i + 0.3], [g["diff"].mean()] * 2, color=BLUE, lw=1.8,
                zorder=4)
    overall = w.groupby("donor")["diff"].mean().mean()
    ax.axhline(overall, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.text(len(donors) - 0.45, overall + 0.22,
            f"mean \u2212{abs(overall):.2f} h",
            fontsize=6.5, color=INK, ha="right", va="bottom")
    ax.set_xticks(range(len(donors)))
    ax.set_xticklabels(donors)
    ax.set_xlabel("Donor")
    ax.set_ylabel("Perturbed minus control position (h)")
    ax.set_ylim(-8.6, 0.9)
    ax.set_xlim(-0.6, len(donors) - 0.4)
    handles = [plt.Line2D([], [], marker=m, ls="", ms=3.2, color=BLUE, alpha=0.45,
                          mec="none", label=f"{int(t)} h") for t, m in marks.items()]
    handles.append(plt.Line2D([], [], color=BLUE, lw=1.8, label="donor mean"))
    ax.legend(handles=handles, loc="lower left", ncol=4, handlelength=1.2,
              columnspacing=0.9, handletextpad=0.4, borderaxespad=0.2)


if __name__ == "__main__":
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COLUMN, 62 * MM),
                             gridspec_kw=dict(width_ratios=[1.05, 1, 1]))
    path_panel(axes[0])
    age_panel(axes[1])
    donor_panel(axes[2])
    panel(axes[0], "a", "Placement on a held-out path", x=0.0)
    panel(axes[1], "b", "A knockout that is behind", x=-0.12)
    panel(axes[2], "c", "The donor is the unit", x=-0.14)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.90, bottom=0.165,
                        wspace=0.30)
    save(fig, "figure1")
