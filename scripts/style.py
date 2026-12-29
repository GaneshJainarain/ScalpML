"""One look for every figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, GREY = "#191919", "#666666", "#e9e9e9", "#c9c8c2"
ZONE, ORANGE, UP, DOWN = "#257de0", "#f47230", "#00a383", "#e5484d"
HALO = {"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": .85}

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11.5, "text.color": INK,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.labelcolor": MUTED, "axes.labelsize": 11, "axes.labelpad": 8, "axes.edgecolor": "#c2c2c2", "axes.linewidth": .9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": INK, "xtick.labelcolor": MUTED, "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 7,
    "grid.color": GRID, "grid.linewidth": .8, "lines.solid_capstyle": "round", "axes.unicode_minus": True,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, name):
    fig.tight_layout(w_pad=2.5, h_pad=2.5)
    fig.savefig(f"docs/figures/{name}.png", dpi=150, bbox_inches="tight", pad_inches=.3)
    plt.close(fig)
