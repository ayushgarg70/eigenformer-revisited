"""Validation-selected node classification on PATTERN and CLUSTER (Benchmarking GNNs, SBM graphs).

Run from the repository root with `python -m eigenformer.train_nodes --help`. The ZINC trainer (train.py) is unchanged; this
module reuses its run-identity, resume and determinism conventions.

- **Data:** `data/sbm/<NAME>/{train,val}.pt`, written by scripts/data/split_sbm.py from the PyG
  benchmarking-gnns mirror. There is no test option: test is evaluated separately, once per selected checkpoint (docs/EVALUATION.md).
- **Loss:** class-weighted cross-entropy per batch, as in Benchmarking GNNs and GraphGPS: weight_c = (V − n_c)/V
  over the batch's V labelled nodes, for classes present. It is implemented with one-hot sums, because
  torch.bincount is not deterministic on CUDA.
- **Metric:** the SBM accuracy of GraphGPS. That is the mean over classes of per-class recall, computed on the
  whole split, in percent. The checkpoint with the highest validation accuracy is kept; ties go to the earliest
  epoch.
"""
import argparse
from dataclasses import asdict, replace
from functools import partial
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
from torch.utils.data import DataLoader, RandomSampler  # noqa: E402

from .data import Graph, collate_graphs, move_batch, prepare_spectrum  # noqa: E402
from .model import Eigenformer, ModelConfig  # noqa: E402
from .train import RESUME_MAY_CHANGE, file_hash  # noqa: E402

DATASETS = {"pattern": ("PATTERN", 3, 2, (10000, 2000)), "cluster": ("CLUSTER", 7, 6, (10000, 1000))}


def load_sbm(root: Path, dataset: str, split: str, limit: int = 0, seed: int = 0) -> list[Graph]:
    """Graphs with integer node features, one edge type on actual edges and per-node labels in y."""
    if split not in {"train", "val"}:
        raise ValueError("This trainer reads only train and val")
    name, _, _, sizes = DATASETS[dataset]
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
    fingerprint = json.dumps({"preprocessing": "sbm_symmetric_eigh_float64_uint8_v1", "raw": file_hash(path),
                              "indices": indices}, sort_keys=True)
    cache_file = root / "spectral_cache" / f"{name}-{split}-{hashlib.sha256(fingerprint.encode()).hexdigest()}.pt"
    if cache_file.exists():
        return [Graph(**record) for record in torch.load(cache_file, map_location="cpu", weights_only=True)]
    graphs = []
    for index in indices:
        item = records[index]
        n = len(item["x"])
        adjacency = torch.zeros(n, n, dtype=torch.uint8)
        adjacency[item["edge_index"][0].long(), item["edge_index"][1].long()] = 1
        # uint8 storage keeps 12,000 dense graphs in memory; collate_graphs casts into float/long batches.
        graph = Graph(item["x"].long(), adjacency, adjacency.clone(), item["y"].long())
        graphs.append(prepare_spectrum(graph))
    cache_file.parent.mkdir(exist_ok=True)
    temporary = cache_file.with_name(f"{cache_file.name}.{os.getpid()}.{time.time_ns()}.tmp")  # one per writer
    torch.save([vars(g) for g in graphs], temporary)
    temporary.replace(cache_file)
    return graphs


def collate_nodes(graphs: list[Graph], pad_to: int = 0) -> dict[str, torch.Tensor]:
    """collate_graphs, with per-node labels padded by -1 (padding is masked out of loss and metric)."""
    batch = collate_graphs([replace(g, y=torch.zeros(1)) for g in graphs], pad_to=pad_to)
    labels = torch.full(batch["mask"].shape, -1, dtype=torch.long)
    for i, g in enumerate(graphs):
        labels[i, :len(g.y)] = g.y
    batch["y"] = labels
    return batch


def weighted_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, classes: int) -> torch.Tensor:
    """GraphGPS weighted_cross_entropy over valid nodes, with deterministic counting."""
    valid = labels >= 0
    logits, labels = logits[valid], labels[valid]
    counts = F.one_hot(labels, classes).sum(0)
    weight = (labels.numel() - counts).float() / labels.numel() * (counts > 0).float()
    w = weight[labels]
    return -(w * logits.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)).sum() / w.sum()


@torch.no_grad()
def evaluate(model, loader, device, classes: int) -> float:
    """SBM accuracy in percent: mean over classes of correct / labelled, on the whole split."""
    model.eval()
    correct, total = torch.zeros(classes, dtype=torch.long), torch.zeros(classes, dtype=torch.long)
    for batch in loader:
        batch = move_batch(batch, device)
        labels = batch["y"]
        valid = labels >= 0
        logits = model(batch)
        if not torch.isfinite(logits[valid]).all():  # argmax would turn NaN/inf into a class
            raise FloatingPointError("Nonfinite logits on labelled nodes during evaluation")
        predicted = logits.argmax(-1)[valid].cpu()
        labels = labels[valid].cpu()
        total += F.one_hot(labels, classes).sum(0)
        correct += F.one_hot(labels[predicted == labels], classes).sum(0)
    recall = correct.double() / total.clamp_min(1).double()
    return 100.0 * recall.mean().item()


def train_epoch(model, loader, optimizer, device, classes: int, clip=1.0) -> float:
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss = weighted_cross_entropy(model(batch), batch["y"], classes)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        optimizer.step()
        nodes = int((batch["y"] >= 0).sum())
        total += loss.item() * nodes
        count += nodes
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--raw-dir", type=Path, required=True, help="data/sbm")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditioning", choices=["static", "static-multi", "query"], default="static")
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--filter-basis", choices=["raw", "chebyshev"], default="chebyshev")
    parser.add_argument("--filter-order", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--filter-hidden", type=int, default=36)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--no-edge-values", action="store_true")
    parser.add_argument("--no-degree-scaling", action="store_true")
    parser.add_argument("--norm", choices=["layer-pre", "batch-post"], default="batch-post")
    parser.add_argument("--ffn-ratio", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--attention-dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=731)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--parameter-budget", type=int, default=500000)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--time-limit-minutes", type=float, default=0)
    parser.add_argument("--stop-after-epoch", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.warmup < 0 or args.workers < 0:
        parser.error("epochs/batch-size must be positive, warmup and workers nonnegative")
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
    name, node_vocab, classes, _ = DATASETS[args.dataset]
    config = ModelConfig(hidden_dim=args.hidden_dim, heads=args.heads, layers=args.layers,
                         filter_hidden=args.filter_hidden, filter_rank=args.rank, filter_basis=args.filter_basis,
                         filter_order=args.filter_order, conditioning=args.conditioning,
                         degree_scaling=not args.no_degree_scaling, edge_values=not args.no_edge_values,
                         dropout=args.dropout, attention_dropout=args.attention_dropout, norm=args.norm,
                         ffn_ratio=args.ffn_ratio, node_vocab=node_vocab, edge_vocab=2, output_dim=classes,
                         pooling="node")
    model = Eigenformer(config).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > args.parameter_budget:
        parser.error(f"Model has {parameters} parameters, above budget {args.parameter_budget}")
    started = time.perf_counter()
    train = load_sbm(args.raw_dir, args.dataset, "train", args.train_limit, args.data_seed)
    val = load_sbm(args.raw_dir, args.dataset, "val", args.val_limit, args.data_seed)
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {"collate_fn": partial(collate_nodes, pad_to=0), "num_workers": args.workers,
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
        "task": f"{name} node classification", "model": asdict(config), "parameters": parameters,
        "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "deterministic": True, "train_graphs": len(train), "validation_graphs": len(val),
        "pilot_subset": bool(args.train_limit or args.val_limit),
        "loss": "class-weighted cross-entropy per batch (GraphGPS weighted_cross_entropy)",
        "metric": "SBM accuracy: mean per-class recall over the whole split, percent",
        "checkpoint_selection": "maximum validation accuracy; earliest epoch wins ties",
        "test_access": "this trainer cannot load test",
        "source_sha256": source_sha256, "dataset_sha256": dataset_sha256, "run_identity_sha256": identity_sha256,
    }
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    metadata["base_commit"] = commit.stdout.strip() if commit.returncode == 0 else None
    if not resuming:
        (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"parameters": parameters, "train": len(train), "val": len(val)}), flush=True)
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, device, classes)
        val_acc = evaluate(model, val_loader, device, classes)
        if val_acc > best:
            best, best_epoch = val_acc, epoch + 1
            torch.save(model.state_dict(), args.output / "best.pt")
        record = {"epoch": epoch + 1, "train_loss": train_loss, "val_acc": val_acc,
                  "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - epoch_start}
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
