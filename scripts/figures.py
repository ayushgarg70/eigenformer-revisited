"""Redraw the two data figures from the recorded results. Needs the `analysis` extra (scipy, matplotlib).

    python scripts/figures.py            # writes figures/filter_input_effect.pdf and figures/filter_curves.pdf
    python scripts/figures.py --table    # also prints the numbers behind the first figure

**Filter-input effect.** For each comparison of Chebyshev against raw eigenvalue input, the reduction in mean
validation error as a share of the raw model's mean error. Error is MAE, 100 minus accuracy in percent, or
1 minus average precision. The bar is the 95% Welch interval of the difference in means divided by the same raw
mean; it leaves out the uncertainty of that denominator. Computed here from results/configurations.json.

**Filter curves.** Every filter of seed 0 of the static models with post-residual BatchNorm, from
results/filters/curves.json. Each curve is centred and scaled to unit standard deviation, so the panels compare
shapes and not magnitudes. `python -m eigenformer.filters curves` recomputes the curves from a trained run.
"""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tables import RESULTS, scores, welch  # noqa: E402

OUT = RESULTS.parent / "figures"
EFFECTS = [("ZINC 127K, BatchNorm", "zinc/static-{}-bn-127k"), ("ZINC 500K, BatchNorm", "zinc/static-{}-bn-500k"),
           ("ZINC 127K, LayerNorm", "zinc/static-{}-ln-127k"), ("ZINC 500K, LayerNorm", "zinc/static-{}-ln-500k"),
           ("PATTERN", "pattern/static-{}-bn"), ("CLUSTER", "cluster/static-{}-bn"), ("MNIST", "mnist/static-{}-bn"),
           ("CIFAR10", "cifar10/static-{}-bn"), ("Peptides-func", "peptides-func/static-{}-bn"),
           ("Peptides-struct", "peptides-struct/static-{}-bn")]
TITLES = {"zinc": "ZINC", "pattern": "PATTERN", "cluster": "CLUSTER", "mnist": "MNIST", "cifar10": "CIFAR10",
          "peptides-func": "Peptides-func", "peptides-struct": "Peptides-struct"}
CHEBYSHEV, RAW, INK, MUTED, GRID = "#076E88", "#AB4B17", "#142C43", "#52514e", "#e4e3df"


def errors(entry) -> list[float]:
    """Validation scores as errors, so that lower is better for every task."""
    values = scores(entry, "validation")
    if not entry["higher_is_better"]:
        return values
    top = 100.0 if max(values) > 1 else 1.0  # accuracy and recall are recorded in percent, average precision in [0, 1]
    return [top - v for v in values]


def effects(configurations) -> list[dict]:
    rows = []
    for label, pattern in EFFECTS:
        raw, cheb = (errors(configurations[pattern.format(key)]) for key in ("raw", "cheb"))
        test = welch(raw, cheb)  # raw minus Chebyshev: positive favours Chebyshev
        rows.append({"label": label, "n": len(cheb), "reduction": test["difference"] / mean(raw),
                     "ci95": [bound / mean(raw) for bound in test["ci95"]], "p": test["p"]})
    return rows


def draw_effects(rows, plt):
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    for y, row in zip(range(len(rows) - 1, -1, -1), rows):
        color = RAW if "LayerNorm" in row["label"] else CHEBYSHEV
        value, (low, high) = 100 * row["reduction"], [100 * bound for bound in row["ci95"]]
        ax.plot([low, high], [y, y], color=color, lw=1.5, solid_capstyle="round")
        ax.plot(value, y, "o", color=color, ms=5, mec="white", mew=0.8)
        ax.text(62, y, f"{value:+.1f}%  [{low:+.1f}, {high:+.1f}]", va="center", fontsize=7, color=INK)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.axhline(len(rows) - 4.5, color=GRID, lw=0.8)
    ax.set_yticks(range(len(rows) - 1, -1, -1), [row["label"] for row in rows], fontsize=7.5)
    ax.set_xlim(-25, 60)
    ax.set_xlabel("Reduction in validation error with Chebyshev inputs (% of the raw model's error)", fontsize=7.5)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "filter_input_effect.pdf", bbox_inches="tight")


def standardize(curve, np):
    values = np.asarray(curve)
    spread = values.std()
    return (values - values.mean()) / spread if spread > 1e-12 else values - values.mean()


def draw_curves(plt, np):
    data = json.loads((RESULTS / "filters" / "curves.json").read_text())
    grid, panels = np.asarray(data["grid"]), data["panels"]
    fig, axes = plt.subplots(2, len(panels), figsize=(6.6, 2.5), sharex=True)
    for column, panel in enumerate(panels):
        for row, (key, color) in enumerate((("chebyshev", CHEBYSHEV), ("raw", RAW))):
            ax = axes[row, column]
            curves = [standardize(head, np) for layer in panel[key]["curves"] for head in layer]
            for curve in curves:
                ax.plot(grid, curve, color=color, lw=0.5, alpha=0.4)
            top = 1.05 * max(np.abs(curve).max() for curve in curves)  # every curve in full
            ax.set_ylim(-top, top)
            ax.text(0.02, 0.98, f"±{top / 1.05:.1f}", transform=ax.transAxes, ha="left", va="top", fontsize=5.5, color=MUTED)
            ax.set_xticks([0, 1, 2])
            ax.set_yticks([])
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            if row == 0:
                ax.set_title(TITLES[panel["dataset"]], fontsize=7.5, color=INK)
            else:
                ax.set_xlabel("λ", fontsize=8)
    axes[0, 0].set_ylabel("Chebyshev\ninput", fontsize=7.5)
    axes[1, 0].set_ylabel("raw eigenvalue\ninput", fontsize=7.5)
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.6)
    fig.savefig(OUT / "filter_curves.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", action="store_true", help="Print the filter-input effects as a table")
    args = parser.parse_args()
    rows = effects(json.loads((RESULTS / "configurations.json").read_text()))
    if args.table:
        print("| Comparison | Seeds | Reduction | 95% interval | p |\n|---|---:|---:|---|---:|")
        for row in rows:
            low, high = (100 * bound for bound in row["ci95"])
            print(f"| {row['label']} | {row['n']} | {100 * row['reduction']:+.1f}% | [{low:+.1f}, {high:+.1f}] | {row['p']:.4g} |")
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
    OUT.mkdir(exist_ok=True)
    draw_effects(rows, plt)
    draw_curves(plt, np)
    print(f"Wrote filter_input_effect.pdf and filter_curves.pdf to {OUT}")


if __name__ == "__main__":
    main()
