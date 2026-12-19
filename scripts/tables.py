"""Rebuild the result tables and the validation comparisons from the recorded per-seed scores.

    python scripts/tables.py              # headline table and every comparison
    python scripts/tables.py --json out.json

Reads results/configurations.json and results/comparisons.json. Trains nothing and loads no model or dataset.
Needs SciPy for the t distribution.

- Test scores are means ± sample SD over seeds of the single test evaluation of each validation-selected
  checkpoint. No significance test is applied to them.
- Each comparison is variant minus baseline on the validation selection score, with a two-sided Welch t-test and
  its unadjusted 95% interval. Adjusted p-values use the correction recorded for the comparison's group.
"""
import argparse
from decimal import ROUND_HALF_UP, Decimal
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t as student

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATASETS = ["zinc", "pattern", "cluster", "mnist", "cifar10", "peptides-func", "peptides-struct"]
HEADLINE = [("Static, raw eigenvalue input", "static-raw-bn"), ("Eigenformer", "static-cheb-bn"),
            ("Eigenformer with FM", "fm-cheb-bn")]


def scores(entry, field):
    return [run[field] for run in entry["seeds"].values() if run["ran"] and run.get(field) is not None]


def rounded(value, digits):
    """Round the shortest decimal form of the value half up, as one would by hand (67.5075 becomes 67.508)."""
    return str(Decimal(repr(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def summary(values, digits):
    if not values:
        return "–"
    return rounded(mean(values), digits) + (f" ± {rounded(stdev(values), digits)}" if len(values) > 1 else "")


def welch(a, b):
    """Mean of a minus mean of b, the Welch 95% interval and the two-sided p-value."""
    va, vb = stdev(a) ** 2 / len(a), stdev(b) ** 2 / len(b)
    difference, error = mean(a) - mean(b), sqrt(va + vb)
    freedom = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = student.ppf(0.975, freedom) * error
    return {"difference": difference, "ci95": [difference - half, difference + half],
            "p": float(2 * student.sf(abs(difference / error), freedom)), "df": freedom}


def adjust(group):
    """Holm step-down or Bonferroni adjusted p-values for one group, in place."""
    rule, count = group[0]["correction"], len(group)
    if rule == "holm":
        running = 0.0
        for rank, row in enumerate(sorted(group, key=lambda r: r["p"])):
            running = max(running, min(1.0, (count - rank) * row["p"]))
            row["p_adjusted"] = running
    else:
        for row in group:
            row["p_adjusted"] = min(1.0, count * row["p"]) if rule == "bonferroni" else row["p"]


def comparisons(configurations):
    rows, groups = [], {}
    for item in json.loads((RESULTS / "comparisons.json").read_text())["comparisons"]:
        variant, baseline = configurations[item["variant"]], configurations[item["baseline"]]
        row = {**item, "n": [len(scores(variant, "validation")), len(scores(baseline, "validation"))],
               "higher_is_better": variant["higher_is_better"], "metric": variant["metric"],
               **welch(scores(variant, "validation"), scores(baseline, "validation"))}
        rows.append(row)
        groups.setdefault(item["group"], []).append(row)
    for group in groups.values():
        adjust(group)
    return rows


def headline(configurations):
    lines = ["| Model | " + " | ".join(DATASETS) + " |", "|---|" + "---:|" * len(DATASETS)]
    for label, suffix in HEADLINE:
        cells = []
        for dataset in DATASETS:
            name = f"{dataset}/{suffix}" + ("-500k" if dataset == "zinc" else "")
            cells.append(summary(scores(configurations[name], "test"), 4 if "MAE" in configurations[name]["metric"]
                                 or "precision" in configurations[name]["metric"] else 3))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path, help="Also write the comparisons to this file")
    args = parser.parse_args()
    configurations = json.loads((RESULTS / "configurations.json").read_text())
    print("Test scores, mean ± sample SD over seeds\n")
    print(headline(configurations))
    rows = comparisons(configurations)
    print("\nValidation comparisons, variant minus baseline\n")
    print("| Group | Variant | Baseline | Seeds | Difference | 95% interval | p | Adjusted p |")
    print("|---|---|---|---|---:|---|---:|---:|")
    for r in rows:
        print(f"| {r['group']} | `{r['variant']}` | `{r['baseline']}` | {r['n'][0]} vs {r['n'][1]} | {r['difference']:+.6f} | "
              f"[{r['ci95'][0]:+.6f}, {r['ci95'][1]:+.6f}] | {r['p']:.4g} | {r['p_adjusted']:.4g} |")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
