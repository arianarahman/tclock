"""Shared style for the figures: sizes, type, and the three colours used.

Figures are drawn at their printed size, 86 mm for one column and 178 mm for
two, so type sizes are true. Blue marks the perturbed arm and the method of the
paper, orange marks the method it is compared with, and grey marks controls and
nulls; the same meaning holds in every figure.

Author: Ariana Rahman
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figures")

MM = 1 / 25.4
ONE_COLUMN = 86 * MM
TWO_COLUMN = 178 * MM

INK = "#1A1A1A"
MUTED = "#6B6B6B"
RULE = "#D0D0D0"
FAINT = "#EDEDED"
BLUE = "#257DE0"
ORANGE = "#F47230"
GREY = "#8C8C8C"
SURFACE = "#FFFFFF"


def setup():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((n for n in ("Nimbus Sans", "Helvetica", "Arial",
                               "Liberation Sans", "DejaVu Sans") if n in names),
                  "DejaVu Sans")
    plt.rcParams.update({
        "font.family": family,
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
    })


def panel(ax, letter, title=None, x=-0.02, y=1.06):
    """Panel letter, and an optional title, above the top-left of an axis."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom", color=INK)
    if title:
        ax.text(x + 0.02, y, title, transform=ax.transAxes, fontsize=7.5,
                ha="left", va="bottom", color=INK)


def save(fig, name):
    """Write a figure as PDF, as PNG and as an RGB TIFF, both at 350 dpi."""
    from PIL import Image
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, name + ".pdf"))
    png = os.path.join(FIGS, name + ".png")
    fig.savefig(png, dpi=350)
    Image.open(png).convert("RGB").save(os.path.join(FIGS, name + ".tif"),
                                        dpi=(350, 350), compression="tiff_lzw")
    plt.close(fig)
    print("wrote", name)
