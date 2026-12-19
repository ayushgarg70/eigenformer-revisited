"""Score the validation-selected checkpoint of a finished run on its validation or test split.

    python -m eigenformer.evaluate runs/zinc/static-cheb-bn-500k/seed0 --raw-dir data/zinc/raw --split val
    python -m eigenformer.evaluate runs/zinc/static-cheb-bn-500k/seed0 --raw-dir data/zinc/raw --split test

The run folder is the --output of a trainer: metadata.json, result.json and best.pt. The model and the task are
rebuilt from metadata.json, so no training option is repeated here. --raw-dir is the folder the run was trained
from (see docs/DATA.md).

- **val** recomputes the selection score of RUN/best.pt and compares it with the one the trainer recorded. If
  they agree it writes validation_check.json, which names the checkpoint by its SHA-256.
- **test** scores the checkpoint once and writes test_result.json in the run folder. It runs only if
  validation_check.json names the very file that is now RUN/best.pt, so the test score belongs to the weights
  that reproduced the recorded validation score. It stops if the run already has a test score, from this
  script or from the ZINC trainer's --evaluate-test: one test evaluation per checkpoint. test_result.json is
  opened before the test split is read, so an interrupted evaluation also counts.

Both splits go through the same loading, batching and scoring code as the trainer's validation pass, on the CPU.

The test scores in results/ were produced during the project by evaluation scripts that made the same
computation with the same rule. This module is that procedure for new runs; it did not produce those scores.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

from . import train, train_graphs, train_nodes, train_peptides
from .data import Graph, collate_graphs, prepare_spectrum
from .model import Eigenformer, ModelConfig
from .pair_stream import PairStreamConfig, PairStreamEigenformer

TOLERANCE = 5e-4  # largest accepted gap between this CPU score and the recorded validation score
TEST_SIZES = {"zinc": 1000, "pattern": 2000, "cluster": 1000, "mnist": 10000, "cifar10": 10000,
              "func": 2331, "struct": 2331}


def family(metadata: dict) -> tuple[str, str]:
    """(trainer family, dataset key) of a run, from what its trainer recorded."""
    task = metadata.get("task", "")
    if not task:
        return "zinc", "zinc"
    dataset = metadata["args"]["dataset"]
    if "node classification" in task:
        return "sbm", dataset
    if "superpixel" in task:
        return "superpixels", dataset
    if "LRGB" in task:
        return "peptides", dataset
    raise ValueError(f"Unknown task: {task}")


def build_model(metadata: dict):
    kind, _ = family(metadata)
    settings = dict(metadata["model"])
    if kind == "zinc":
        if settings.pop("pair_stream", False):
            return PairStreamEigenformer(PairStreamConfig(**settings))
        return Eigenformer(ModelConfig(**settings))
    cls = {"sbm": Eigenformer, "superpixels": train_graphs.SuperpixelEigenformer,
           "peptides": train_peptides.PeptideEigenformer}[kind]
    return cls(ModelConfig(**settings))


def records(path: Path, expected: int) -> list:
    items = torch.load(path, weights_only=True)
    if len(items) != expected:
        raise ValueError(f"{path}: expected {expected} official graphs, found {len(items)}")
    return items


def sbm_graph(item: dict) -> Graph:
    n = len(item["x"])
    adjacency = torch.zeros(n, n, dtype=torch.uint8)
    adjacency[item["edge_index"][0].long(), item["edge_index"][1].long()] = 1
    return prepare_spectrum(Graph(item["x"].long(), adjacency, adjacency.clone(), item["y"].long()))


def load_split(metadata: dict, raw_dir: Path, split: str) -> list:
    """The official graphs of one split, prepared as the trainer prepares them. No subset, no cache."""
    kind, dataset = family(metadata)
    if kind == "zinc":
        return train.load_zinc(raw_dir, split)
    if kind == "sbm":
        name, _, _, sizes = train_nodes.DATASETS[dataset]
        expected = sizes[1] if split == "val" else TEST_SIZES[dataset]
        return [sbm_graph(item) for item in records(raw_dir / name / f"{split}.pt", expected)]
    if kind == "superpixels":
        name, _, sizes = train_graphs.DATASETS[dataset]
        expected = sizes[1] if split == "val" else TEST_SIZES[dataset]
        return [train_graphs.to_graph(item) for item in records(raw_dir / name / f"{split}.pt", expected)]
    folder, targets, _ = train_peptides.DATASETS[dataset]
    expected = train_peptides.SIZES[1] if split == "val" else TEST_SIZES[dataset]
    items = records(raw_dir / folder / f"{split}.pt", expected)
    if any(item["y"].shape != (targets,) for item in items):
        raise ValueError(f"Expected {targets} targets per graph")
    return [train_peptides.to_graph(item) for item in items]


def score(model, metadata: dict, graphs: list) -> float:
    kind, dataset = family(metadata)
    batch = metadata["args"]["batch_size"]
    device = torch.device("cpu")
    if kind == "zinc":
        return train.evaluate(model, DataLoader(graphs, batch_size=batch, shuffle=False, collate_fn=collate_graphs), device)
    if kind == "sbm":
        loader = DataLoader(graphs, batch_size=batch, shuffle=False, collate_fn=train_nodes.collate_nodes)
        return train_nodes.evaluate(model, loader, device, train_nodes.DATASETS[dataset][2])
    if kind == "superpixels":
        loader = DataLoader(graphs, batch_size=batch, shuffle=False, collate_fn=train_graphs.collate_superpixels)
        return train_graphs.evaluate(model, loader, device)
    loader = DataLoader(graphs, batch_size=batch, shuffle=False, collate_fn=train_peptides.collate_peptides)
    return train_peptides.evaluate(model, loader, device, train_peptides.DATASETS[dataset][2])


def recorded_validation(result: dict) -> tuple[str, float]:
    key = next(k for k in result if k.startswith("best_validation_"))
    return key.removeprefix("best_validation_"), result[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="Run folder with metadata.json, result.json and best.pt")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    metadata = json.loads((args.run / "metadata.json").read_text())
    result = json.loads((args.run / "result.json").read_text())
    metric, validation = recorded_validation(result)
    model = build_model(metadata)
    if sum(p.numel() for p in model.parameters()) != metadata["parameters"]:
        sys.exit("The rebuilt model does not have the recorded number of parameters")
    weights = (args.run / "best.pt").read_bytes()
    digest = hashlib.sha256(weights).hexdigest()
    model.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
    model.eval()
    check, target = args.run / "validation_check.json", args.run / "test_result.json"
    stream = None
    if args.split == "test":
        if result.get("test_evaluations") or any(k.startswith("test_") and isinstance(v, float) for k, v in result.items()):
            sys.exit("result.json already holds a test score for this run. No second test evaluation.")
        if target.exists():
            sys.exit(f"{target} exists. No second test evaluation.")
        passed = json.loads(check.read_text()) if check.exists() else {}
        if passed.get("checkpoint_sha256") != digest or abs(passed.get("difference", math.inf)) > TOLERANCE:
            sys.exit("Run --split val first: no passed validation check names this best.pt.")
        stream = target.open("x")  # from here on the run counts as tested
    with torch.no_grad():
        value = score(model, metadata, load_split(metadata, args.raw_dir, args.split))
    if not math.isfinite(value):
        sys.exit(f"The {args.split} {metric} is not finite")
    if args.split == "val":
        gap = value - validation
        print(f"validation {metric} {value:.6f}; recorded {validation:.6f}; difference {gap:+.1e}")
        if abs(gap) > TOLERANCE:
            check.unlink(missing_ok=True)
            sys.exit(f"The difference exceeds {TOLERANCE}. Do not evaluate test with this checkpoint and setup.")
        check.write_text(json.dumps({"checkpoint_sha256": digest, "metric": metric, f"validation_{metric}": value,
                                     "recorded": validation, "difference": gap, "selected_epoch": result["best_epoch"],
                                     "torch": torch.__version__, "threads": args.threads}, indent=1) + "\n")
        return
    with stream:
        json.dump({"metric": metric, f"test_{metric}": value, "checkpoint_sha256": digest,
                   "selected_epoch": result["best_epoch"],
                   f"validation_{metric}": validation, "torch": torch.__version__, "threads": args.threads,
                   "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, stream, indent=1)
        stream.write("\n")
    print(f"test {metric} {value:.6f} (written to {target})")


if __name__ == "__main__":
    main()
