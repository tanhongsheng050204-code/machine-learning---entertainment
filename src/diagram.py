"""Draws the system architecture figure.  Run:  python -m src.diagram"""
from matplotlib.patches import FancyBboxPatch

from src.plotting import INK, MUTED, plt, save

TRAIN = ["Kaggle data\n573,913 reviews", "Clean and\nfilter", "Split by film\n70 / 15 / 15", "Features\n(fit on train)",
         "Train 5 models\n(validation)", "Final test\n(unseen films)"]
APP = ["User input\ntext, CSV or TXT", "Input\nchecks", "Same cleaning\nas training", "DistilBERT\nand threshold",
       "Result and\nkey sentences"]


def main():
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off"); ax.set(xlim=(-.1, 12), ylim=(0, 4.4))

    def row(labels, y, color, title):
        ax.text(0, y + 1.2, title, weight="bold", color=INK)
        for i, t in enumerate(labels):
            ax.add_patch(FancyBboxPatch((2 * i + .05, y), 1.6, .95, boxstyle="round,pad=0.02,rounding_size=0.1",
                                        fc=color, ec=MUTED, lw=.8))
            ax.text(2 * i + .85, y + .475, t, ha="center", va="center", fontsize=8.5)
            if i:
                ax.annotate("", (2 * i + .02, y + .475), (2 * i - .32, y + .475),
                            arrowprops={"arrowstyle": "->", "color": MUTED})

    row(TRAIN, 2.7, "#cce3fd", "Model development (src/)")
    row(APP, .3, "#fde0cf", "Application (app.py)")
    ax.annotate("", (6.85, 1.3), (8.85, 2.66), arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.4})
    ax.text(8.1, 1.85, "saved in models/distilbert", fontsize=8.5, color=INK)
    save(fig, "12_system_architecture")


if __name__ == "__main__":
    main()
