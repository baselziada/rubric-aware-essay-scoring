"""Draws results/figure1.png from results/analysis.json and results/errors.json."""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CONFIG, CRITERIA, ROOT

STYLE = {"names": ("Names", "o", "white", "-"), "full": ("Full", "s", "black", "--"),
         "shuffled": ("Shuffled", "^", "0.6", ":")}


def draw(analysis, errors):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.35, 1]})
    x = np.arange(len(CRITERIA))
    human = [errors["human_reference"]["rater1_vs_rater2"][c] for c in CRITERIA]
    left.hlines(human, x - 0.36, x + 0.36, color="black", lw=1.4, label="Rater 1 vs rater 2")
    for k, c in enumerate(CONFIG["conditions"]):
        name, marker, fill, _ = STYLE[c]
        rows = [analysis["conditions"][c]["criteria"][q] for q in CRITERIA]
        value = np.array([r["qwk"] for r in rows])
        low, high = np.array([r["qwk_ci95"] for r in rows]).T
        left.errorbar(x + (k - 1) * 0.22, value, [value - low, high - value], fmt=marker, ms=5, mfc=fill, mec="black",
                      ecolor="black", elinewidth=0.8, capsize=2, label=name)
    left.axhline(0, color="0.5", lw=0.6)
    left.set_xticks(x, [c.capitalize() for c in CRITERIA], rotation=25, ha="right")
    left.set_ylabel("Agreement with human score (QWK)")
    left.margins(y=0.06)
    left.legend(fontsize=7, ncol=4, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.4, columnspacing=1.0)

    levels = [r["human"] for r in errors["by_level"]["names"]]
    right.plot([1, 5], [1, 5], color="0.6", lw=0.8)
    right.text(4.75, 4.98, "exact match", fontsize=7, ha="right", va="bottom", color="0.35")
    for c in CONFIG["conditions"]:
        name, marker, fill, line = STYLE[c]
        right.plot(levels, [r["model_mean"] for r in errors["by_level"][c]], marker=marker, ms=5, mfc=fill, mec="black",
                   color="black", ls=line, lw=0.9, label=name)
    right.set_xlabel("Human score")
    right.set_ylabel("Mean model score")
    right.set_xlim(0.85, 5.15)
    right.set_ylim(0.85, 5.35)
    right.set_xticks(range(1, 6))
    right.set_yticks(range(1, 6))
    for ax, letter in ((left, "a"), (right, "b")):
        ax.text(-0.13, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default="results")
    folder = ROOT / p.parse_args().folder
    draw(json.loads((folder / "analysis.json").read_text()), json.loads((folder / "errors.json").read_text())).savefig(
        folder / "figure1.png")
