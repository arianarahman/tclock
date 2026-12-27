"""Figure 3: every comparison on one axis, with the donor as the unit.

One row per comparison, from results/estimates.csv: the pooled reference, every
timepoint at which both arms were sampled, and the donor or replicate as the
unit. The point is the shift as a percentage of the study's own trajectory, so
that hours and days can share an axis; the line is the 95% t interval. The
shift in its own units, the number of units, the pairs that agree in direction
with the mean and the exact sign-flip p value are printed beside each row. A
filled point has an interval that excludes zero.

Author: Ariana Rahman
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figstyle import (setup, save, RESULTS, TWO_COLUMN, MM, INK, MUTED, RULE,
                      BLUE, SURFACE)

THREE, MORE = "Three donors or replicates", "Six or more donors"
ROWS = [
    (THREE, "RHOG knockout, CD8 CAR T", "GSE266618 CD8 RHOG knockout"),
    (THREE, "RHOG knockout, CD4 CAR T", "GSE266618 CD4 RHOG knockout"),
    (THREE, "NR4A1 knockout, CAR T", "GSE272885 NR4A1 knockout"),
    (THREE, "SOCS3 knockout, CAR T", "GSE272885 SOCS3 knockout"),
    (THREE, "NR4A1 + SOCS3 knockout, CAR T", "GSE272885 NR4A1+SOCS3 knockout"),
    (THREE, "GSK-J4, motor neuron differentiation",
     "GSE305767 motor neurons, GSK-J4"),
    (THREE, "Rab35 siRNA vs scrambled, hepatocytes",
     "GSE209876 hepatocytes, Rab35 vs scrambled"),
    (THREE, "Scrambled siRNA vs lipid only",
     "GSE209876 hepatocytes, scrambled vs mock"),
    (THREE, "Rab35 siRNA vs lipid only",
     "GSE209876 hepatocytes, Rab35 vs mock"),
    (MORE, "DMOG, monocytes", "GSE165998 monocytes, DMOG"),
    (MORE, "Oleic acid, resting CD4 T cells",
     "GSE231458 CD4 T cells, oleic acid"),
    (MORE, "NICD3, airway epithelium", "GSE168126 airway epithelium, NICD3"),
]


def build():
    e = pd.read_csv(os.path.join(RESULTS, "estimates.csv"))
    e = e[(e.reference == "pooled") & (e.timepoints == "all paired timepoints")
          & (e.statistic == "position") & (e.units == "donor")
          & (e.n_genes == 2000)].set_index("dataset")
    out = []
    for section, label, name in ROWS:
        r = e.loc[name]
        unit = "d" if r.time_unit == "days" else "h"
        digits = 2 if unit == "d" else 1
        out.append(dict(
            section=section, label=label, accession=r.accession,
            pct=100 * r["shift"] / r.span, lo=100 * r.ci_low / r.span,
            hi=100 * r.ci_high / r.span,
            native=(f"{r['shift']:+.{digits}f} [{r.ci_low:+.{digits}f}, "
                    f"{r.ci_high:+.{digits}f}] {unit}").replace("-", "\u2212"),
            n=int(r.n_units), pairs=f"{int(r.same_direction)}/{int(r.n_pairs)}",
            p=float(r.p_value), floor=float(r.p_floor),
            excludes=bool(r.ci_high < 0 or r.ci_low > 0)))
    return pd.DataFrame(out)


def fmt_p(p):
    return f"{p:.2f}" if p >= 0.1 else (f"{p:.3f}" if p >= 0.01 else f"{p:.4f}")


def draw(df):
    y, ys, heads, last = 0.0, [], [], None
    for _, r in df.iterrows():
        if r.section != last:
            y -= 1.15
            heads.append((y, r.section))
            last = r.section
        y -= 1.0
        ys.append(y)
    df = df.assign(y=ys)

    fig, ax = plt.subplots(figsize=(TWO_COLUMN, 78 * MM))
    ax.axvline(0, color=RULE, lw=0.8, zorder=1)
    for _, r in df.iterrows():
        ax.plot([r.lo, r.hi], [r.y, r.y], color=BLUE, lw=1.3, zorder=3)
        ax.plot(r.pct, r.y, "o", ms=4.6, color=BLUE if r.excludes else SURFACE,
                mec=BLUE, mew=1.1, zorder=4)

    def put(x, yy, text, **kw):
        """Text at a figure-fraction x and a data y."""
        ax.annotate(text, xy=(x, yy), xycoords=("figure fraction", "data"),
                    va="center", annotation_clip=False, **kw)

    X_LABEL, X_ACC, X_SHIFT, X_UNITS, X_PAIRS, X_P = 0.012, 0.300, 0.652, 0.868, 0.918, 0.968
    for yy, name in heads:
        put(X_LABEL, yy, name, fontsize=7, fontweight="bold", color=INK, ha="left")
    for _, r in df.iterrows():
        put(X_LABEL + 0.012, r.y, r.label, fontsize=6.8, color=INK, ha="left")
        put(X_ACC, r.y, r.accession, fontsize=6.3, color=MUTED, ha="left")
        put(X_SHIFT, r.y, r.native, fontsize=6.8, color=INK, ha="left")
        put(X_UNITS, r.y, f"{r.n}", fontsize=6.8, color=INK, ha="center")
        put(X_PAIRS, r.y, r.pairs, fontsize=6.8, color=INK, ha="center")
        put(X_P, r.y, fmt_p(r.p), fontsize=6.8, color=INK, ha="center")
    top = 0.15
    for x, text, ha in ((X_ACC, "Accession", "left"),
                        (X_SHIFT, "Shift [95% interval]", "left"),
                        (X_UNITS, "Units", "center"), (X_PAIRS, "Pairs", "center"),
                        (X_P, "Exact P", "center")):
        put(x, top, text, fontsize=6.5, color=MUTED, ha=ha)

    ax.set_ylim(min(ys) - 0.8, 0.6)
    ax.set_xlim(-16, 8)
    ax.set_xticks([-15, -10, -5, 0, 5])
    ax.set_xticklabels(["\u221215", "\u221210", "\u22125", "0", "5"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Shift, % of the time course\n(negative is behind)")
    fig.subplots_adjust(left=0.395, right=0.640, top=0.99, bottom=0.165)
    save(fig, "figure3")


if __name__ == "__main__":
    setup()
    df = build()
    print(df[["label", "pct", "lo", "hi", "native", "n", "pairs", "p"]]
          .round(2).to_string(index=False))
    draw(df)
