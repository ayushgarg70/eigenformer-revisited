"""Validation-selected graph classification on MNIST and CIFAR10 superpixels (Benchmarking GNNs).

Run from the repository root with `python -m eigenformer.train_graphs --help`. The ZINC and SBM trainers (train.py,
train_nodes.py) and the shared model and data modules are unchanged; this module reuses their run-identity, resume
and determinism conventions.

- **Data:** `data/superpixels/<NAME>/{train,val}.pt`, written by scripts/data/split_superpixels.py
  from the PyG benchmarking-gnns mirror. There is no test option: test is evaluated separately, once per selected checkpoint (docs/EVALUATION.md).
- **Graphs:** the source graph is the directed 8-nearest-neighbour graph of the superpixels. It is made undirected
  by taking the union of both directions, as the earlier released code does. The spectrum is that of
  the normalized Laplacian of the unweighted undirected graph (data.prepare_spectrum). The edge weight edge_attr
  is a continuous edge feature on the undirected edges: where both directions exist in the source their weights
  must be equal (checked), and an edge present in one direction keeps its weight in both.
- **Inputs:** node features are the pixel intensity (MNIST) or RGB (CIFAR10) concatenated with the superpixel
  position, as in Benchmarking GNNs. The model is Eigenformer with a linear encoder of the edge weight in
  place of the edge-type embedding, mean pooling and 10 classes.
- **Loss and metric:** cross-entropy, the mean over a batch's graphs. Accuracy is the percentage of graphs
  classified correctly over the whole split. The checkpoint with the highest validation accuracy is kept; ties go
  to the earliest epoch.
- **Micro-batches:** --accumulate K splits each batch into K slices whose gradients are summed (weighted by slice
  size) before one optimizer step, so the loss is the mean over the full batch. Batch-norm statistics are then
  those of each slice; K is part of the run identity.
"""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import Tensor, nn  # noqa: E402
from torch.utils.data import DataLoader, RandomSampler  # noqa: E402

from .data import Graph, move_batch, prepare_spectrum  # noqa: E402
from .model import Eigenformer, ModelConfig  # noqa: E402
from .train import RESUME_MAY_CHANGE, file_hash  # noqa: E402

DATASETS = {"mnist": ("MNIST", 1, (55000, 5000)), "cifar10": ("CIFAR10", 3, (45000, 5000))}
CLASSES = 10


@dataclass
class SuperpixelGraph:
    x: Tensor  # (n, channels + 2) float32: intensity or RGB, then position
    edge_index: Tensor  # (2, E) int16, undirected: both directions listed
    edge_attr: Tensor  # (E,) float32, the weight of each listed direction
    y: Tensor  # () long class
    eigenvalues: Tensor
    eigenvectors: Tensor


def undirected(n: int, edge_index: Tensor, edge_attr: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The union of both directions with their (equal) weights, and the 0/1 adjacency for the spectrum."""
    if not bool((edge_attr > 0).all()):
        raise ValueError("Edge weights must be positive (zero marks an absent edge)")
    weight = torch.zeros(n, n, dtype=torch.float32)
    weight[edge_index[0].long(), edge_index[1].long()] = edge_attr
    both = (weight > 0) & (weight.T > 0)
    if not torch.equal(weight[both], weight.T[both]):
        raise ValueError("An edge has different weights in its two directions")
    weight = torch.maximum(weight, weight.T)
    index = weight.nonzero().T
    return index.to(torch.int16), weight[index[0], index[1]], (weight > 0).to(torch.uint8)


def to_graph(item: dict) -> SuperpixelGraph:
    n = len(item["x"])
    index, attr, adjacency = undirected(n, item["edge_index"], item["edge_attr"])
    spectrum = prepare_spectrum(Graph(item["x"], adjacency, adjacency, item["y"]))
    return SuperpixelGraph(torch.cat([item["x"], item["pos"]], -1), index, attr, item["y"].long(),
                           spectrum.eigenvalues, spectrum.eigenvectors)


def load_superpixels(root: Path, dataset: str, split: str, limit: int = 0, seed: int = 0) -> list[SuperpixelGraph]:
    if split not in {"train", "val"}:
        raise ValueError("This trainer reads only train and val")
    name, _, sizes = DATASETS[dataset]
    path = root / name / f"{split}.pt"
    records = torch.load(path, weights_only=True)
    expected = sizes[0] if split == "train" else sizes[1]
    if len(records) != expected:
        raise ValueError(f"Expected {expected} official {split} graphs, found {len(records)}")
    indices = list(range(expected))
    if limit:
        if not 0 < limit <= expected:
            raise ValueError(f"Invalid {split} limit")
        random.Random(seed).shuffle(indices)
        indices = indices[:limit]
    fingerprint = json.dumps({"preprocessing": "superpixel_union_unweighted_eigh_float64_v1", "raw": file_hash(path),
                              "indices": indices}, sort_keys=True)
    cache_file = root / "spectral_cache" / f"{name}-{split}-{hashlib.sha256(fingerprint.encode()).hexdigest()}.pt"
    if cache_file.exists():
        return [SuperpixelGraph(**r) for r in torch.load(cache_file, map_location="cpu", weights_only=True)]
    graphs = [to_graph(records[index]) for index in indices]
    cache_file.parent.mkdir(exist_ok=True)
    temporary = cache_file.with_name(f"{cache_file.name}.{os.getpid()}.{time.time_ns()}.tmp")  # one per writer
    torch.save([vars(g) for g in graphs], temporary)
    temporary.replace(cache_file)
    return graphs


def collate_superpixels(graphs: list[SuperpixelGraph]) -> dict[str, Tensor]:
    """Dense padded batch; edge_types holds the edge weight as a (B, N, N, 1) float feature."""
    if not graphs:
        raise ValueError("Cannot collate an empty list")
    b, n, c = len(graphs), max(len(g.x) for g in graphs), graphs[0].x.shape[1]
    batch = {
        "x": torch.zeros(b, n, c), "adjacency": torch.zeros(b, n, n), "edge_types": torch.zeros(b, n, n, 1),
        "mask": torch.zeros(b, n, dtype=torch.bool), "eigenvalues": torch.zeros(b, n),
        "eigenvectors": torch.zeros(b, n, n), "y": torch.stack([g.y for g in graphs]),
    }
    for i, g in enumerate(graphs):
        size, (row, col) = len(g.x), g.edge_index.long()
        batch["x"][i, :size] = g.x
        batch["adjacency"][i, row, col] = 1
        batch["edge_types"][i, row, col, 0] = g.edge_attr
        batch["mask"][i, :size] = True
        batch["eigenvalues"][i, :size] = g.eigenvalues
        batch["eigenvectors"][i, :size, :size] = g.eigenvectors
    return batch


class SuperpixelEigenformer(Eigenformer):
    """Eigenformer whose edge encoder is linear in the one continuous edge feature (the edge weight)."""
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.edge_encoder = nn.Linear(1, config.hidden_dim)


def slices(batch: dict[str, Tensor], parts: int) -> list[dict[str, Tensor]]:
    """Split a batch along the graph dimension into at most `parts` slices."""
    pieces = {key: torch.tensor_split(value, parts) for key, value in batch.items()}
    return [{key: pieces[key][i] for key in batch} for i in range(parts) if len(pieces["y"][i])]


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """Accuracy in percent over the whole split."""
    model.eval()
    correct, total = 0, 0
    for batch in loader:
        batch = move_batch(batch, device)
        logits = model(batch)
        if not torch.isfinite(logits).all():  # argmax would turn NaN/inf into a class
            raise FloatingPointError("Nonfinite logits during evaluation")
        correct += int((logits.argmax(-1) == batch["y"]).sum())
        total += len(batch["y"])
    return 100.0 * correct / total


def train_epoch(model, loader, optimizer, device, accumulate: int, clip=1.0) -> float:
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        graphs = len(batch["y"])
        batch_loss = 0.0
        for piece in slices(batch, accumulate):
            piece = move_batch(piece, device)
            loss = F.cross_entropy(model(piece), piece["y"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            (loss * len(piece["y"]) / graphs).backward()
            batch_loss += loss.item() * len(piece["y"])
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        optimizer.step()
        total += batch_loss
        count += graphs
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--raw-dir", type=Path, required=True, help="data/superpixels")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditioning", choices=["static", "static-multi", "query"], default="static")
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--filter-basis", choices=["raw", "chebyshev"], default="chebyshev")
    parser.add_argument("--filter-order", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--filter-hidden", type=int, default=28)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--no-edge-values", action="store_true")
    parser.add_argument("--no-degree-scaling", action="store_true")
    parser.add_argument("--norm", choices=["layer-pre", "batch-post"], default="batch-post")
    parser.add_argument("--ffn-ratio", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--attention-dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=731)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--parameter-budget", type=int, default=100000)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--time-limit-minutes", type=float, default=0)
    parser.add_argument("--stop-after-epoch", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.warmup < 0 or args.workers < 0:
        parser.error("epochs/batch-size must be positive, warmup and workers nonnegative")
    if not 1 <= args.accumulate <= args.batch_size:
        parser.error("accumulate must be between 1 and the batch size")
    resuming = args.resume and (args.output / "last.pt").exists()
    if args.output.exists() and not resuming:
        parser.error("Output directory already exists; choose a new run name or pass --resume")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    name, channels, _ = DATASETS[args.dataset]
    config = ModelConfig(hidden_dim=args.hidden_dim, heads=args.heads, layers=args.layers,
                         filter_hidden=args.filter_hidden, filter_rank=args.rank, filter_basis=args.filter_basis,
                         filter_order=args.filter_order, conditioning=args.conditioning,
                         degree_scaling=not args.no_degree_scaling, edge_values=not args.no_edge_values,
                         dropout=args.dropout, attention_dropout=args.attention_dropout, norm=args.norm,
                         ffn_ratio=args.ffn_ratio, input_dim=channels + 2, edge_vocab=2, output_dim=CLASSES,
                         pooling="mean")
    model = SuperpixelEigenformer(config).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > args.parameter_budget:
        parser.error(f"Model has {parameters} parameters, above budget {args.parameter_budget}")
    started = time.perf_counter()
    train = load_superpixels(args.raw_dir, args.dataset, "train", args.train_limit, args.data_seed)
    val = load_superpixels(args.raw_dir, args.dataset, "val", args.val_limit, args.data_seed)
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {"collate_fn": collate_superpixels, "num_workers": args.workers,
                      "persistent_workers": args.workers > 0, "pin_memory": device.type == "cuda",
                      "generator": torch.Generator().manual_seed(args.seed + 1)}
    train_loader = DataLoader(train, batch_size=args.batch_size, sampler=RandomSampler(train, generator=generator),
                              **loader_options)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, **loader_options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.99))
    warmup = min(args.warmup, args.epochs - 1)

    def lr_multiplier(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(warmup, 1)
        return 0.5 * (1 + np.cos(np.pi * (epoch - warmup) / max(args.epochs - warmup, 1)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    start_epoch, best, best_epoch = 0, -1.0, -1
    source_sha256 = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    dataset_sha256 = {f"{s}.pt": file_hash(args.raw_dir / name / f"{s}.pt") for s in ("train", "val")}
    identity = {"recipe": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                           if k not in RESUME_MAY_CHANGE},
                "model": asdict(config), "source_sha256": source_sha256, "dataset_sha256": dataset_sha256}
    identity_sha256 = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if resuming:
        state = torch.load(args.output / "last.pt", map_location="cpu", weights_only=False)
        if state.get("identity") != identity:
            parser.error("last.pt was written with different settings or inputs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["generator"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        start_epoch, best, best_epoch = state["epoch"], state["best"], state["best_epoch"]
        log = args.output / "epochs.jsonl"
        if log.exists():
            kept = [line for line in log.read_text().splitlines() if json.loads(line)["epoch"] <= start_epoch]
            log.write_text("".join(line + "\n" for line in kept))
        with (args.output / "resumes.jsonl").open("a") as stream:
            stream.write(json.dumps({"from_epoch": start_epoch, "time": time.time(), "device": str(device),
                                     "identity_sha256": identity_sha256}) + "\n")
    args.output.mkdir(parents=True, exist_ok=resuming)
    metadata = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "task": f"{name} superpixel graph classification", "model": asdict(config),
        "model_class": "SuperpixelEigenformer (linear edge-weight encoder)", "parameters": parameters,
        "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "deterministic": True, "train_graphs": len(train), "validation_graphs": len(val),
        "pilot_subset": bool(args.train_limit or args.val_limit),
        "graph": "union of both directions of the 8-NN graph; spectrum of the unweighted normalized Laplacian",
        "loss": "cross-entropy, mean over the batch's graphs",
        "metric": "accuracy: percent of graphs classified correctly over the whole split",
        "checkpoint_selection": "maximum validation accuracy; earliest epoch wins ties",
        "test_access": "this trainer cannot load test",
        "source_sha256": source_sha256, "dataset_sha256": dataset_sha256, "run_identity_sha256": identity_sha256,
    }
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    metadata["base_commit"] = commit.stdout.strip() if commit.returncode == 0 else None
    if not resuming:
        (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"parameters": parameters, "train": len(train), "val": len(val),
                      "load_seconds": time.perf_counter() - started}), flush=True)
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, device, args.accumulate)
        val_acc = evaluate(model, val_loader, device)
        if val_acc > best:
            best, best_epoch = val_acc, epoch + 1
            torch.save(model.state_dict(), args.output / "best.pt")
        record = {"epoch": epoch + 1, "train_loss": train_loss, "val_acc": val_acc,
                  "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - epoch_start}
        if device.type == "cuda":
            record["max_memory_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
        with (args.output / "epochs.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        scheduler.step()
        checkpoint = {
            "config": asdict(config), "seed": args.seed, "identity": identity, "epoch": epoch + 1,
            "best": best, "best_epoch": best_epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "generator": generator.get_state(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
        }
        torch.save(checkpoint, args.output / "last.tmp")
        (args.output / "last.tmp").replace(args.output / "last.pt")
        out_of_time = args.time_limit_minutes and time.perf_counter() - started > 60 * args.time_limit_minutes
        if epoch + 1 < args.epochs and (out_of_time or epoch + 1 == args.stop_after_epoch):
            print(json.dumps({"stopped_after_epoch": epoch + 1}), flush=True)
            raise SystemExit(3)
    result = {"best_epoch": best_epoch, "best_validation_accuracy": best, "test_accuracy": None,
              "test_evaluations": 0, "elapsed_seconds": time.perf_counter() - started}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
