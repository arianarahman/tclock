"""Figure 4: how well hours are read, checked against time itself.

The control arm of a densely sampled series, synovial fibroblasts of seven
donors given TNF (GSE129486), is used three ways.

(a) The error in the position of a sample whose own timepoint is not in the
    reference, against the gap between the reference timepoints on either
    side of it, over every way of thinning the reference. The grey line is
    what assigning the sample to the nearer of those two timepoints would give.
(b) The same error for five designs, for tclock and for RAPToR given its
    recommended input, on the same donors and timepoints.
(c) Shifts known by design: a donor's own sample taken some hours earlier or
    later stands in for a perturbed sample, and the shift is estimated as for
    a real comparison, with its 95% interval on donor means.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figstyle import (setup, save, panel, RESULTS, TWO_COLUMN, MM, INK, MUTED,
                      RULE, BLUE, ORANGE, GREY, SURFACE)

DESIGNS = [
    ("one timepoint left out", "All other\ntimepoints"),
    ("every other timepoint", "0, 4, 8, 12, 24 h"),
    ("0, 6, 12, 24 h", "0, 6, 12, 24 h"),
    ("0, 2, 10, 24 h", "0, 2, 10, 24 h"),
    ("0, 12, 24 h", "0, 12, 24 h"),
]


def panel_a(ax, s):
    g = s[s.grouping == "gap between neighbouring reference timepoints"].copy()
    g["gap"] = g.group.str.replace(" h", "").astype(float)
    ax.plot(g.gap, g.mean_abs_error_nearest_timepoint, color=GREY, lw=1.0,
            ls=(0, (3, 2)), zorder=2)
    ax.plot(g.gap, g.tclock_mean_abs_error, "o-", ms=3.8, lw=1.3, color=BLUE,
            mec=SURFACE, mew=0.5, zorder=3, clip_on=False)
    ax.text(22.3, 6.25, "nearer\ntimepoint", fontsize=6.3, color=MUTED, ha="right",
            va="bottom", linespacing=0.95)
    ax.text(15.3, 2.15, "tclock", fontsize=6.5, color=INK, ha="left", va="top")
    ax.set_xlim(3, 23)
    ax.set_xticks([4, 8, 12, 16, 20])
    ax.set_ylim(0, 7)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel("Gap between the reference timepoints\non either side of the sample (h)")
    ax.set_ylabel("Mean absolute error (h)")


def panel_b(ax, s):
    g = s[s.grouping == "design"].set_index("group")
    for i, (name, label) in enumerate(DESIGNS):
        r = g.loc[name]
        y = -i
        xs = [r.tclock_mean_abs_error, r.raptor_mean_abs_error,
              r.mean_abs_error_nearest_timepoint]
        ax.plot([min(xs), max(xs)], [y, y], color=RULE, lw=1.0, zorder=1)
        ax.plot(r.mean_abs_error_nearest_timepoint, y, "D", ms=3.6, color=SURFACE,
                mec=GREY, mew=1.0, zorder=2,
                label="Nearer timepoint" if not i else None)
        ax.plot(r.raptor_mean_abs_error, y, "o", ms=4.6, color=ORANGE,
                mec=SURFACE, mew=0.5, zorder=3, label="RAPToR" if not i else None)
        ax.plot(r.tclock_mean_abs_error, y, "o", ms=4.6, color=BLUE, mec=SURFACE,
                mew=0.5, zorder=4, label="tclock" if not i else None)
    ax.set_yticks(range(0, -len(DESIGNS), -1))
    ax.set_yticklabels([d[1] for d in DESIGNS], color=INK, linespacing=0.95)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-len(DESIGNS) + 0.45, 0.55)
    ax.set_xlim(0, 5.2)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("Mean absolute error (h)")
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(k) for k in ("tclock", "RAPToR", "Nearer timepoint")]
    ax.legend([handles[k] for k in order], [labels[k] for k in order],
              loc="lower left", bbox_to_anchor=(-0.62, 1.0), ncol=3,
              handletextpad=0.1, columnspacing=0.9, borderaxespad=0.0)


def panel_c(ax, k):
    ax.plot([-7.5, 7.5], [-7.5, 7.5], color=GREY, lw=0.9, ls=(0, (3, 2)), zorder=1,
            label="estimate = shift")
    ax.axhline(0, color=RULE, lw=0.7, zorder=0)
    ax.axvline(0, color=RULE, lw=0.7, zorder=0)
    series = [("pooled", "shift", "ci_low", "ci_high", BLUE, BLUE, -0.38,
               "tclock, pooled"),
              ("control", "shift", "ci_low", "ci_high", SURFACE, BLUE, 0.0,
               "tclock, control-only")]
    if "raptor_shift" in k:
        series.append(("pooled", "raptor_shift", "raptor_ci_low", "raptor_ci_high",
                       ORANGE, ORANGE, 0.38, "RAPToR, pooled"))
    for ref, est, lo, hi, face, edge, dx, label in series:
        g = k[k.reference == ref]
        x = g.true_shift + dx
        ax.vlines(x, g[lo], g[hi], color=edge, lw=1.0, zorder=2)
        ax.plot(x, g[est], "o", ms=4.2, color=face, mec=edge if face == SURFACE
                else SURFACE, mew=1.0 if face == SURFACE else 0.5, zorder=3,
                label=label)
    ax.set_xlim(-7.5, 7.5)
    ax.set_ylim(-7.5, 7.5)
    ticks = [-6, -4, -2, 0, 2, 4, 6]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(t).replace("-", "\u2212") for t in ticks])
    ax.set_yticklabels([str(t).replace("-", "\u2212") for t in ticks])
    ax.set_xlabel("Shift built into the pairs (h)")
    ax.set_ylabel("Estimated shift (h)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[1:] + handles[:1], labels[1:] + labels[:1],
              loc="lower right", bbox_to_anchor=(1.03, 0.0), ncol=1,
              handletextpad=0.4, borderaxespad=0.0, labelspacing=0.2,
              handlelength=1.4, fontsize=6.3)


if __name__ == "__main__":
    setup()
    s = pd.read_csv(os.path.join(RESULTS, "calibration_summary.csv"))
    k = pd.read_csv(os.path.join(RESULTS, "known_shift.csv"))
    fig = plt.figure(figsize=(TWO_COLUMN, 54 * MM))
    W = 178.0
    top, bottom = 0.84, 0.245
    a = fig.add_axes([13 / W, bottom, 44 / W, top - bottom])
    b = fig.add_axes([88 / W, bottom, 33 / W, top - bottom])
    c = fig.add_axes([137 / W, bottom, 38 / W, top - bottom])
    panel_a(a, s)
    panel_b(b, s)
    panel_c(c, k)
    for x, letter, title in ((1.5 / W, "a", "Error as the reference is thinned"),
                             (64 / W, "b", "Five designs"),
                             (126 / W, "c", "Shifts known by design")):
        fig.text(x, 0.95, letter, fontsize=9, fontweight="bold", color=INK,
                 ha="left", va="center")
        fig.text(x + 3.6 / W, 0.953, title, fontsize=7.5, color=INK, ha="left",
                 va="center")
    save(fig, "figure4")
