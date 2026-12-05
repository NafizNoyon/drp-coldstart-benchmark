"""Shared figure style (reconstructed 2026-12-03 from the published figure PDFs: Liberation Sans, same palette and sizes)."""
from pathlib import Path
import matplotlib as mpl, matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "out"  # data/ is filled by reproduce.sh
INK, INK2, MUTED, GRAY, GRID = "#0b0b0b", "#52514e", "#8a8984", "#9c9b96", "#e4e3df"
C = ["#2a78d6", "#eb6834", "#1baf7a"]
PPG = C[0]
def setup():
    mpl.rcParams.update({"font.family": "Liberation Sans", "font.size": 6.5, "axes.labelsize": 7, "axes.titlesize": 7,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 6, "pdf.fonttype": 42, "savefig.dpi": 600, "text.color": INK})
def panel(ax, letter, x=-0.18, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)
def assert_inside(ax):
    """Every plotted marker/line point must lie inside the axis limits (no clipped data)."""
    import numpy as np
    x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
    for ln in ax.get_lines():
        xd, yd = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if xd.size and ln.get_marker() not in (None, "None", "", " "):
            ok = (xd >= x0) & (xd <= x1) & (yd >= y0) & (yd <= y1)
            assert ok.all(), f"clipped point(s) in {ax.get_title()!r}: {list(zip(xd[~ok], yd[~ok]))[:3]}"
def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for a in fig.axes: assert_inside(a)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=600)
