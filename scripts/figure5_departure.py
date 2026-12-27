"""Figure 5: distance from the path against agreement in direction.

(a) How often a paired test on distance from the path, and the test on
    agreement in direction, reject at 0.05 in simulated experiments with seven
    donors and a pooled reference.
(b) The difference in distance between the arms of each real comparison, with
    its 95% interval, against a control-only and against a pooled reference.
(c) The agreement in direction between the donors of each real comparison on
    the pooled reference, with its exact p value printed beside each row. The
    band is the range of the agreement for the shifts in time built into the
    fibroblast series (results/known_shift.csv). It belongs to that series
    and is not a threshold for the others.

Author: Ariana Rahman
"""
import os

import pandas as pd
import matplotlib.pyplot as plt

from figstyle import (setup, save, RESULTS, TWO_COLUMN, MM, INK, MUTED, RULE,
                      FAINT, BLUE, ORANGE, SURFACE)

CASES = [
    ("identical arms", "Identical arms"),
    ("timing differs by donor", "Donors differ in timing,\nno shift on average"),
    ("delay", "Delay of 12 h"),
    ("delay, unsampled bend", "Delay of 12 h along\nan unsampled bend"),
    ("departure 0.1", "Departure of 0.1"),
    ("departure 0.2", "Departure of 0.2"),
    ("delay and departure", "Delay of 12 h and\ndeparture of 0.2"),
]
THREE, MORE = "Three donors or replicates", "Six or more donors"
ROWS = [
    (THREE, "RHOG knockout, CD8", "GSE266618 CD8 RHOG knockout"),
    (THREE, "RHOG knockout, CD4", "GSE266618 CD4 RHOG knockout"),
    (THREE, "NR4A1 knockout", "GSE272885 NR4A1 knockout"),
    (THREE, "SOCS3 knockout", "GSE272885 SOCS3 knockout"),
    (THREE, "NR4A1 + SOCS3 knockout", "GSE272885 NR4A1+SOCS3 knockout"),
    (THREE, "GSK-J4", "GSE305767 motor neurons, GSK-J4"),
    (THREE, "Rab35 vs scrambled", "GSE209876 hepatocytes, Rab35 vs scrambled"),
    (THREE, "Scrambled vs lipid only",
     "GSE209876 hepatocytes, scrambled vs mock"),
    (THREE, "Rab35 vs lipid only", "GSE209876 hepatocytes, Rab35 vs mock"),
    (MORE, "DMOG", "GSE165998 monocytes, DMOG"),
    (MORE, "Oleic acid", "GSE231458 CD4 T cells, oleic acid"),
    (MORE, "NICD3", "GSE168126 airway epithelium, NICD3"),
]


def minus(text):
    return text.replace("-", "\u2212")


def fmt_p(p):
    return f"{p:.2f}" if p >= 0.095 else (f"{p:.3f}" if p >= 0.01 else f"{p:.4f}")


def panel_a(ax):
    d = pd.read_csv(os.path.join(RESULTS, "departure_benchmark.csv"))
    d = d[d.reference == "pooled"].set_index("case")
    ax.axvline(0.05, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for i, (case, _) in enumerate(CASES):
        r = d.loc[case]
        ax.plot([r.residual_test_rate, r.alignment_test_rate], [-i, -i],
                color=RULE, lw=1.0, zorder=1)
        ax.plot(r.residual_test_rate, -i, "o", ms=4.8, color=ORANGE,
                mec=SURFACE, mew=0.5, zorder=3, clip_on=False,
                label="Test on distance from the path" if not i else None)
        ax.plot(r.alignment_test_rate, -i, "o", ms=4.8, color=BLUE,
                mec=SURFACE, mew=0.5, zorder=4, clip_on=False,
                label="Test on agreement in direction" if not i else None)
    ax.set_yticks(range(0, -len(CASES), -1))
    ax.set_yticklabels([c[1] for c in CASES], color=INK, linespacing=0.95)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-len(CASES) + 0.45, 0.55)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Share of experiments\nrejected at 0.05")
    ax.legend(loc="lower left", bbox_to_anchor=(-1.05, 1.0), ncol=1,
              handletextpad=0.2, borderaxespad=0.0, labelspacing=0.3)


def rows_y():
    y, ys, heads, last = 0.0, [], [], None
    for section, _, _ in ROWS:
        if section != last:
            y -= 1.15
            heads.append((y, section))
            last = section
        y -= 1.0
        ys.append(y)
    return ys, heads


def panels_bc(fig, axb, axc):
    d = pd.read_csv(os.path.join(RESULTS, "departure.csv"))
    ys, heads = rows_y()

    def put(x, yy, text, ax=axb, **kw):
        ax.annotate(text, xy=(x, yy), xycoords=("figure fraction", "data"),
                    va="center", annotation_clip=False, **kw)

    for ax in (axb, axc):
        ax.axvline(0, color=RULE, lw=0.8, zorder=1)
    known = pd.read_csv(os.path.join(RESULTS, "known_shift.csv"))
    known = known[known.reference == "pooled"].alignment
    axc.axvspan(known.min(), known.max(), color=FAINT, lw=0, zorder=0)
    axc.annotate("built-in shifts,\nfibroblast series", xy=(known.max(), heads[0][0]),
                 xytext=(0.17, heads[0][0]), fontsize=6.3, color=MUTED,
                 va="center", ha="left", linespacing=0.95,
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6,
                                 shrinkA=1, shrinkB=1))
    for y, (_, label, name) in zip(ys, ROWS):
        pooled = d[(d.dataset == name) & (d.reference == "pooled")].iloc[0]
        ctrl = d[(d.dataset == name) & (d.reference == "control")].iloc[0]
        for r, colour, dy, lab in ((ctrl, ORANGE, 0.17, "Control-only reference"),
                                   (pooled, BLUE, -0.17, "Pooled reference")):
            axb.plot([r.residual_ci_low, r.residual_ci_high], [y + dy] * 2,
                     color=colour, lw=1.0, zorder=2)
            axb.plot(r.residual_difference, y + dy, "o", ms=3.6, color=colour,
                     mec=SURFACE, mew=0.4, zorder=3,
                     label=lab if y == ys[0] else None)
        rejected = pooled.alignment_p <= 0.05
        axc.plot(pooled.alignment, y, "o", ms=4.4,
                 color=BLUE if rejected else SURFACE, mec=BLUE, mew=1.0,
                 zorder=4)
        put(X_LABEL + 0.010, y, label, fontsize=6.6, color=INK, ha="left")
        put(X_P, y, fmt_p(pooled.alignment_p), fontsize=6.6, color=INK,
            ha="center")
    for yy, name in heads:
        put(X_LABEL, yy, name, fontsize=6.8, fontweight="bold", color=INK,
            ha="left")
    put(X_P, 0.15, "Exact P,\npooled", fontsize=6.3, color=MUTED, ha="center",
        linespacing=0.95)
    for ax in (axb, axc):
        ax.set_ylim(min(ys) - 0.8, 0.6)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axb.set_xlim(-0.24, 0.50)
    axb.set_xticks([-0.2, 0, 0.2, 0.4])
    axb.set_xticklabels(["\u22120.2", "0", "0.2", "0.4"])
    axb.set_xlabel("Distance from the path,\nperturbed \u2212 control")
    axc.set_xlim(-0.04, 1.0)
    axc.set_xticks([0, 0.5, 1.0])
    axc.set_xticklabels(["0", "0.5", "1"])
    axc.set_xlabel("Agreement in direction\nbetween donors, A")
    axb.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=1,
               handletextpad=0.2, borderaxespad=0.0, labelspacing=0.3)


W = 178.0
X_LABEL = 63 / W
X_P = 169.5 / W

if __name__ == "__main__":
    setup()
    fig = plt.figure(figsize=(TWO_COLUMN, 72 * MM))
    top, bottom = 0.79, 0.18
    axa = fig.add_axes([30 / W, 0.26, 24 / W, top - 0.26])
    axb = fig.add_axes([97 / W, bottom, 27 / W, top - bottom])
    axc = fig.add_axes([131 / W, bottom, 28 / W, top - bottom])
    panel_a(axa)
    panels_bc(fig, axb, axc)
    for x, letter, title in ((1.5 / W, "a", "Simulated experiments"),
                             (63 / W, "b", "Distance, by reference"),
                             (128.5 / W, "c", "Direction, pooled reference")):
        fig.text(x, 0.955, letter, fontsize=9, fontweight="bold", color=INK,
                 ha="left", va="center")
        fig.text(x + 3.6 / W, 0.953, title, fontsize=7.5, color=INK, ha="left",
                 va="center")
    save(fig, "figure5")
