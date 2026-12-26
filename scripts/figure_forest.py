"""Figure: every perturbation on one axis, with its interval.

One row per comparison, the estimate as a dot and its 95% interval as a line,
with the donor or replicate as the unit of replication throughout. Shifts are
shown as a percentage of each study's own trajectory span, because the studies
are measured in hours and days over windows of different length; the native
value is printed beside each row so nothing is hidden by the standardisation.

Static figure for print: no hover layer, one colour, recessive axes.
Writes figures/forest.png and figures/forest.pdf.

Author: Ariana Rahman
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figures")

INK = "#1A1A1A"        # text and marks
MUTED = "#6B6B6B"      # secondary text
RULE = "#D4D4D4"       # axes and the zero line
SURFACE = "#FFFFFF"

# study: (trajectory span, unit name)
SPAN = {
    "GSE266618": (240.0, "h"),
    "GSE272885": (72.0, "h"),
    "GSE305767": (48.0, "h"),
    "GSE209876": (4.0, "d"),
    "GSE165998": (24.0, "h"),
}

ROWS = [
    # (section, label, accession, source file key, dataset string)
    ("CAR T knockouts", "RHOG, CD8", "GSE266618", "paired",
     "GSE266618 CD8 RHOG knockout"),
    ("CAR T knockouts", "RHOG, CD4", "GSE266618", "paired",
     "GSE266618 CD4 RHOG knockout"),
    ("CAR T knockouts", "NR4A1", "GSE272885", "paired",
     "GSE272885 NR4A1 knockout"),
    ("CAR T knockouts", "SOCS3", "GSE272885", "paired",
     "GSE272885 SOCS3 knockout"),
    ("CAR T knockouts", "NR4A1 + SOCS3", "GSE272885", "paired",
     "GSE272885 NR4A1+SOCS3 knockout"),
    ("Other systems", "GSK-J4, motor neurons", "GSE305767", "paired",
     "GSE305767 motor neurons, GSK-J4"),
    ("Other systems", "Rab35, hepatocytes", "GSE209876", "paired",
     "GSE209876 hepatocytes, Rab35 vs scrambled"),
    ("Other systems", "Transfection alone", "GSE209876", "paired",
     "GSE209876 hepatocytes, scrambled vs mock"),
    ("Seven donors", "DMOG, monocytes", "GSE165998", "mono",
     "GSE165998 monocytes, DMOG"),
]

POOLED = ("Pooled", "Five comparisons, six donors", -7.7, -10.9, -4.5, 6)


def load():
    p = pd.read_csv(os.path.join(RESULTS, "paired_estimates.csv"))
    p = p[(p.reference == "pooled") & (p.statistic == "position")
          & (p.units == "replicate as unit")].set_index("dataset")
    m = pd.read_csv(os.path.join(RESULTS, "monocytes.csv"))
    m = m[(m.reference == "pooled") & (m.statistic == "position")
          & (m.units == "donor as unit")
          & (m.dataset == "GSE165998 monocytes, DMOG")].set_index("dataset")
    return p, m


def build():
    paired, mono = load()
    out = []
    for section, label, acc, src, key in ROWS:
        row = (paired if src == "paired" else mono).loc[key]
        span, unit = SPAN[acc]
        out.append(dict(section=section, label=label, accession=acc,
                        pct=100 * row["shift"] / span,
                        lo=100 * row["ci_low"] / span,
                        hi=100 * row["ci_high"] / span,
                        native=f"{row['shift']:+.2f} {unit}",
                        n_units=int(row["n_units"])))
    out.append(dict(section=POOLED[0], label=POOLED[1], accession="",
                    pct=POOLED[2], lo=POOLED[3], hi=POOLED[4],
                    native="-7.7 % of span", n_units=POOLED[5]))
    return pd.DataFrame(out)


def draw(df):
    os.makedirs(FIGS, exist_ok=True)
    # one slot per row plus a slot for each section heading
    slots, ticks, labels, heads = [], [], [], []
    y = 0.0
    last = None
    for _, r in df.iterrows():
        if r.section != last:
            y -= 1.0
            heads.append((y, r.section))
            last = r.section
        y -= 1.0
        slots.append(y)
        ticks.append(y)
        labels.append(r.label)
    df = df.assign(y=slots)

    height = 0.40 * (len(df) + len(heads)) + 1.8
    fig, ax = plt.subplots(figsize=(9.0, height), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    ax.axvline(0, color=RULE, lw=1.2, zorder=1)

    for _, r in df.iterrows():
        pooled = r.section == "Pooled"
        ax.plot([r.lo, r.hi], [r.y, r.y], color=INK, lw=2.0,
                solid_capstyle="round", zorder=3)
        ax.plot([r.pct], [r.y], marker="D" if pooled else "o",
                ms=9 if pooled else 7.5, color=INK, zorder=4,
                markeredgecolor=SURFACE, markeredgewidth=1.5)

    xmin = min(df.lo.min(), -16.0) - 1.0
    xmax = max(df.hi.max(), 5.0) + 1.0
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(min(slots) - 1.0, 0.2)

    for yy, name in heads:
        ax.text(-0.005, yy, name.upper(), ha="left", va="center",
                transform=ax.get_yaxis_transform(),
                fontsize=8.5, color=MUTED, fontweight="bold",
                fontfamily="DejaVu Sans")

    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=9.5, color=INK)
    ax.tick_params(axis="y", length=0, pad=6)

    tr = ax.get_yaxis_transform()
    for _, r in df.iterrows():
        ax.text(1.04, r.y, r.native, ha="left", va="center", transform=tr,
                fontsize=9, color=INK, fontfamily="DejaVu Sans")
        ax.text(1.30, r.y, f"n={r.n_units}", ha="left", va="center",
                transform=tr, fontsize=8.5, color=MUTED)

    ax.text(1.04, 0.2, "Shift", ha="left", va="center", transform=tr,
            fontsize=8.5, color=MUTED, fontweight="bold")
    ax.text(1.30, 0.2, "Units", ha="left", va="center", transform=tr,
            fontsize=8.5, color=MUTED, fontweight="bold")

    ax.set_xlabel("Shift in transcriptional time, per cent of the study's own "
                  "trajectory\n(negative is delayed)", fontsize=9.5, color=INK,
                  labelpad=8)
    ticks_x = [t for t in range(-16, 6, 4)]
    ax.set_xticks(ticks_x)
    ax.set_xticklabels([f"{t}" for t in ticks_x], fontsize=9, color=MUTED)
    ax.tick_params(axis="x", length=3, color=RULE, labelcolor=MUTED)

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["bottom"].set_bounds(ticks_x[0], ticks_x[-1])
    ax.xaxis.grid(True, color=RULE, lw=0.6, alpha=0.6, zorder=0)
    ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.255, right=0.775, top=0.95, bottom=0.17)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGS, f"forest.{ext}"), dpi=200,
                    facecolor=SURFACE)
    plt.close(fig)
    print(df[["section", "label", "pct", "lo", "hi", "native", "n_units"]]
          .to_string(index=False))
    print(f"\nwrote {os.path.join(FIGS, 'forest.png')} and forest.pdf")


if __name__ == "__main__":
    draw(build())
