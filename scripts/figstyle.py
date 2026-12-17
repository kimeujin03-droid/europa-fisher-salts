"""Shared figure style for the Icarus two-column layout (full width 7.1 in): Inter, boxed axes, ticks inward,
leading blue / trailing red (validated pair), recessive grays."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LC, TC, INK, MUTED, GRID = "#2a6bb5", "#c0392b", "#262626", "#6b6b6b", "#d4d4d4"
FULL = 7.1
plt.rcParams.update({
    "font.family": "Inter", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.linewidth": 0.7, "lines.linewidth": 1.2, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "legend.frameon": False, "axes.titleweight": "medium", "mathtext.fontset": "custom", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic",
})


def save(fig, path):
    fig.savefig(str(path) + ".png"); fig.savefig(str(path) + ".pdf"); plt.close(fig)
