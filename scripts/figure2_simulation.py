"""Figure 2: what simulated experiments say about units, recovery and design.

(a) Coverage of nominal 95% intervals on the shift against the correlation of
    paired differences within a donor, with the pair and with the donor as the
    unit, for three and six donors.
(b) How often the exact sign-flip test returns p <= 0.05 when the perturbation
    has no effect on average, for the same units.
(c) The share of a twelve hour delay that is recovered at each timepoint, on a
    path built from both arms and on one built from the control arm alone.
(d) How often the interval on donor means excludes zero for a twelve hour
    delay, by the timepoints of the design and the number of donors.

Author: Ariana Rahman
"""
import os

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figstyle import (setup, save, RESULTS, TWO_COLUMN, MM, INK, MUTED, RULE,
                      BLUE, ORANGE, GREY, SURFACE)

# intraclass correlations estimated in the three real experiments with six or
# more donors (results/donor_correlation.csv)
W, H = 178.0, 64.0
DESIGNS = ["0, 72, 240", "0, 72, 168", "24, 72, 168", "0, 24, 72",
           "0, 24, 72, 168", "0, 24, 72, 168, 240"]


def lines(ax, d, pair_col, donor_col):
    for n, filled in ((3, True), (6, False)):
        g = d[d.n_donors == n].sort_values("intraclass_correlation")
        for col, colour in ((pair_col, ORANGE), (donor_col, BLUE)):
            ax.plot(g.intraclass_correlation, g[col], "-", color=colour, lw=1.0,
                    zorder=2, clip_on=False)
            ax.plot(g.intraclass_correlation, g[col], "o", ms=3.8,
                    color=colour if filled else SURFACE, mec=colour, mew=0.9,
                    zorder=3, clip_on=False)


def real_correlations(ax, label=True):
    """Ticks at the correlations estimated in the three real experiments."""
    real = pd.read_csv(os.path.join(RESULTS, "donor_correlation.csv"))
    lo, hi = ax.get_ylim()
    for v in real.intraclass_correlation:
        ax.plot([v, v], [lo, lo + 0.05 * (hi - lo)], color=INK, lw=0.9,
                zorder=4, clip_on=False, solid_capstyle="butt")
    if label:
        ax.text(real.intraclass_correlation.max() + 0.04,
                lo + 0.025 * (hi - lo), "three real experiments",
                fontsize=6.0, color=MUTED, ha="left", va="center")


def panel_a(ax, sweep):
    d = sweep[sweep.true_shift == -12.0]
    ax.axhline(0.95, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    lines(ax, d, "coverage_pairs_as_units", "coverage_donor_as_unit")
    ax.set_ylim(0.5, 1.02)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Share of 95% intervals\ncontaining their target")
    ax.text(0.86, 0.957, "nominal", fontsize=6.0, color=INK, ha="right",
            va="bottom")
    real_correlations(ax)


def panel_b(ax, sweep):
    d = sweep[sweep.true_shift == 0.0]
    ax.axhline(0.05, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    lines(ax, d, "signflip_rejects_pairs_as_units",
          "signflip_rejects_donor_as_unit")
    ax.set_ylim(-0.075, 0.62)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_ylabel("Share of experiments with $P \\leq 0.05$\nwhen there is no shift on average")
    ax.text(0.86, 0.058, "nominal", fontsize=6.0, color=INK, ha="right",
            va="bottom")
    real_correlations(ax)


def panel_c(ax):
    d = pd.read_csv(os.path.join(RESULTS, "recovery.csv"))
    d = d[d.true_shift == -12.0].set_index("pairs_at")
    labels = ["24 h", "72 h", "168 h", "240 h"]
    ax.axhline(100, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for ref, colour, name in (("control", GREY, "Control-only path"),
                              ("pooled", BLUE, "Pooled path")):
        g = d[d.reference == ref]
        y = [100 * g.loc[k].recovered for k in labels]
        ax.plot(range(4), y, "-", color=colour, lw=1.0, zorder=2)
        ax.plot(range(4), y, "o", ms=4.2, color=colour, mec=SURFACE, mew=0.5,
                zorder=3, label=name, clip_on=False)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["24", "72", "168", "240"])
    ax.set_xlim(-0.35, 3.35)
    ax.set_xlabel("Timepoint of the pair (h)")
    ax.set_ylabel("Estimate as a share of\nthe simulated delay (%)")
    ax.set_ylim(50, 165)
    ax.set_yticks([60, 80, 100, 120, 140, 160])
    handles, names = ax.get_legend_handles_labels()
    return handles[::-1], names[::-1]


def panel_d(ax):
    d = pd.read_csv(os.path.join(RESULTS, "timepoint_spacing.csv"))
    for i, name in enumerate(DESIGNS):
        g = d[d.reference_times == name].set_index("n_donors")
        x3, x6 = g.loc[3].interval_excludes_zero, g.loc[6].interval_excludes_zero
        ax.plot([x3, x6], [-i, -i], color=RULE, lw=1.0, zorder=1)
        ax.plot(x6, -i, "o", ms=4.4, color=SURFACE, mec=BLUE, mew=0.9, zorder=3,
                clip_on=False)
        ax.plot(x3, -i, "o", ms=4.4, color=BLUE, mec=BLUE, mew=0.9, zorder=4,
                clip_on=False)
    ax.set_yticks(range(0, -len(DESIGNS), -1))
    ax.set_yticklabels(DESIGNS, color=INK)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-len(DESIGNS) + 0.45, 0.55)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Share of experiments\ndetecting the delay", loc="right")


if __name__ == "__main__":
    setup()
    sweep = pd.read_csv(os.path.join(RESULTS, "coverage_sweep.csv"))
    fig = plt.figure(figsize=(TWO_COLUMN, H * MM))
    bottom, top = 0.215, 0.80
    axa = fig.add_axes([14.5 / W, bottom, 27 / W, top - bottom])
    axb = fig.add_axes([59.5 / W, bottom, 27 / W, top - bottom])
    axc = fig.add_axes([104 / W, bottom, 25 / W, top - bottom])
    axd = fig.add_axes([158 / W, bottom, 17 / W, top - bottom])
    for ax in (axa, axb):
        ax.set_xlim(-0.04, 0.9)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8"])
        ax.set_xlabel("Correlation of paired\ndifferences within a donor")
    panel_a(axa, sweep)
    panel_b(axb, sweep)
    path_handles, path_names = panel_c(axc)
    fig.legend(path_handles, path_names, loc="center left",
               bbox_to_anchor=(95 / W, 0.875), ncol=2, handletextpad=0.1,
               columnspacing=0.8, borderaxespad=0.0)
    panel_d(axd)
    handles = [Line2D([], [], marker="o", ls="-", lw=1.0, ms=3.8, color=ORANGE,
                      mec=ORANGE, label="Pairs as units"),
               Line2D([], [], marker="o", ls="-", lw=1.0, ms=3.8, color=BLUE,
                      mec=BLUE, label="Donor as unit"),
               Line2D([], [], marker="o", ls="", ms=3.8, color=MUTED,
                      mec=MUTED, label="3 donors"),
               Line2D([], [], marker="o", ls="", ms=3.8, color=SURFACE,
                      mec=MUTED, mew=0.9, label="6 donors")]
    fig.legend(handles=handles, loc="center left",
               bbox_to_anchor=(14.5 / W, 0.875), ncol=4, handletextpad=0.3,
               columnspacing=1.2, borderaxespad=0.0)
    blue = [Line2D([], [], marker="o", ls="", ms=4.4, color=BLUE, mec=BLUE,
                   mew=0.9, label="3 donors"),
            Line2D([], [], marker="o", ls="", ms=4.4, color=SURFACE, mec=BLUE,
                   mew=0.9, label="6 donors")]
    fig.legend(handles=blue, loc="center left",
               bbox_to_anchor=(146 / W, 0.875), ncol=2, handletextpad=0.1,
               columnspacing=0.8, borderaxespad=0.0)
    for x, letter, title in ((1.5 / W, "a", "Coverage of intervals"),
                             (46.5 / W, "b", "False positives"),
                             (91.5 / W, "c", "Recovery by timepoint"),
                             (134 / W, "d", "Detection by design")):
        fig.text(x, 0.955, letter, fontsize=9, fontweight="bold", color=INK,
                 ha="left", va="center")
        fig.text(x + 3.6 / W, 0.953, title, fontsize=7.5, color=INK, ha="left",
                 va="center")
    fig.text(156.5 / W, top + 0.012, "Timepoints (h)", fontsize=6.3,
             color=MUTED, ha="right", va="bottom")
    save(fig, "figure2")
