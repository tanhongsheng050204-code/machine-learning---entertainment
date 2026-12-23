"""One consistent look for every figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as C

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CLASS_COLOR = {False: BLUE, True: ORANGE}
CLASS_NAME = {False: "No spoiler", True: "Spoiler"}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("figure:", name)
