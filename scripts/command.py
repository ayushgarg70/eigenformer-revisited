"""Print the training command recorded for a configuration, or list the configurations.

    python scripts/command.py                              # list every configuration
    python scripts/command.py zinc/static-cheb-bn-500k     # the command for each seed that was run
    python scripts/command.py zinc/static-cheb-bn-500k --seed 0
    python scripts/command.py zinc/static-cheb-bn-500k --seed 7 --new-seed   # a run that has no record
"""
import argparse
import json
from pathlib import Path
import sys

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configuration", nargs="?")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--new-seed", action="store_true", help="Allow a seed for which no run is recorded")
    args = parser.parse_args()
    configurations = json.loads((RESULTS / "configurations.json").read_text())
    if args.configuration is None:
        for name, entry in configurations.items():
            ran = [seed for seed, run in entry["seeds"].items() if run["ran"]]
            print(f"{name:45s} {entry['parameters']:>8,} parameters  seeds {','.join(ran)}  {entry['description']}")
        return
    if args.configuration not in configurations:
        parser.error(f"Unknown configuration. Run without arguments to list the {len(configurations)} names.")
    entry = configurations[args.configuration]
    recorded = [seed for seed, run in entry["seeds"].items() if run["ran"]]
    seeds = recorded if args.seed is None else [str(args.seed)]
    if args.seed is not None and str(args.seed) not in recorded:
        if not args.new_seed:
            sys.exit(f"No run of {args.configuration} with seed {args.seed} is recorded (recorded seeds: "
                     f"{', '.join(recorded)}). Add --new-seed to print the command for a new run.")
        print(f"# Seed {args.seed} has no recorded run: this command starts a new one.", file=sys.stderr)
    for seed in seeds:
        print(entry["command"].format(seed=seed))


if __name__ == "__main__":
    main()
