"""Shared style of the figures (90 mm for one column, 190 mm for the full page width)."""

from paths import BASE, ROOT
import os, sys, json, pickle
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, BASE + "/analysis")
FIG = BASE + "/tex/figures"
OUT = BASE + "/results"
os.makedirs(FIG, exist_ok=True)
MM = 1 / 25.4
W1, W2 = 90 * MM, 190 * MM
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.edgecolor": "#8a8a8a",
        "axes.linewidth": 0.6,
        "xtick.color": "#4a4a4a",
        "ytick.color": "#4a4a4a",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.labelcolor": "#191919",
        "text.color": "#191919",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.dpi": 600,
    }
)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C = {
    "sf": "#e07b00",
    "ce": "#8c2d7e",
    "rw": "#5aa469",
    "real": "#7a7a7a",
    "sim": "#0b5fb5",
    "const": "#191919",
}  # validated for all pairs (colour-blind safe)
MK = {"sf": "o", "ce": "s", "rw": "^", "real": "D", "sim": "v"}
NAME = {"sf": "Smart Fusion", "ce": "CorrEncoder", "rw": "RRWaveNet", "real": "Real + scaling", "sim": "SimResp"}


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)


def panel(ax, s, dx=-0.02, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=170)
    plt.close(fig)
    print("saved", name)
