"""Validation-selected training on LRGB Peptides-func (multi-label AP) and Peptides-struct (regression MAE).

Run from the repository root with `python -m eigenformer.train_peptides --help`. The ZINC, SBM and superpixel trainers and the
shared model and data modules are unchanged; this module reuses their run-identity, resume and determinism
conventions.

- **Data:** `data/peptides/peptides{func,struct}/{train,val}.pt`, written by scripts/data/split_peptides.py
  from the LRGB files PyG downloads. There is no test option: test is evaluated separately, once per selected checkpoint (docs/EVALUATION.md).
  Both datasets hold the same 15,535 molecules (10,873/2,331/2,331); only y differs.
  Peptides-struct targets are standardized over the whole dataset, as in LRGB, GraphGPS and GRIT.
- **Graphs:** the molecular graph (both directions of every edge are listed in the source and are checked to agree). The
  spectrum is that of the normalized Laplacian of the unweighted graph (data.prepare_spectrum).
- **Inputs:** the 9 OGB atom features and 3 OGB edge features, each embedded and summed (OGB's AtomEncoder and
  BondEncoder, as in GraphGPS and GRIT). No positional or structural encodings are added.
- **Loss and metric:**
  - func: binary cross-entropy with logits over the 10 labels; average precision per label over the whole split,
    averaged over labels that have both classes (OGB's eval_ap, used by GraphGPS and GRIT). Higher is better.
  - struct: L1 loss; mean absolute error over all 11 targets and the whole split. Lower is better.
  The checkpoint with the best validation metric is kept; ties go to the earliest epoch.
- **Micro-batches:** --accumulate K as in train_graphs (gradients summed, BatchNorm statistics per slice).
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

# name: (folder, targets, task); both share the official split sizes
DATASETS = {"func": ("peptidesfunc", 10, "multilabel"), "struct": ("peptidesstruct", 11, "regression")}
SIZES = (10873, 2331)
ATOM_VOCAB = (119, 5, 12, 12, 10, 6, 6, 2, 2)  # ogb.utils.features.get_atom_feature_dims()
EDGE_VOCAB = (5, 6, 2)  # ogb.utils.features.get_bond_feature_dims()


@dataclass
class PeptideGraph:
    x: Tensor  # (n, 9) uint8 atom features
    edge_index: Tensor  # (2, E) int16, both directions listed
    edge_attr: Tensor  # (E, 3) uint8 edge features
    y: Tensor  # (targets,) float32
    eigenvalues: Tensor
    eigenvectors: Tensor


def to_graph(item: dict) -> PeptideGraph:
    n = len(item["x"])
    row, col = item["edge_index"].long()
    if bool((row == col).any()):
        raise ValueError("Self-loop in a molecular graph")
    if bool((item["x"].long() >= torch.tensor(ATOM_VOCAB)).any()) or \
            bool((item["edge_attr"].long() >= torch.tensor(EDGE_VOCAB)).any()):
        raise ValueError("Feature outside the OGB vocabulary")
    features = torch.full((n, n, 3), -1, dtype=torch.long)
    features[row, col] = item["edge_attr"].long()
    present = features[..., 0] >= 0
    if not torch.equal(present, present.T) or not torch.equal(features, features.transpose(0, 1)):
        raise ValueError("An edge is missing or differs in one direction")
    adjacency = present.to(torch.uint8)
    spectrum = prepare_spectrum(Graph(item["x"], adjacency, adjacency, item["y"]))
    return PeptideGraph(item["x"], item["edge_index"], item["edge_attr"], item["y"],
                        spectrum.eigenvalues, spectrum.eigenvectors)


def load_peptides(root: Path, dataset: str, split: str, limit: int = 0, seed: int = 0) -> list[PeptideGraph]:
    if split not in {"train", "val"}:
        raise ValueError("This trainer reads only train and val")
    folder, targets, _ = DATASETS[dataset]
    path = root / folder / f"{split}.pt"
    records = torch.load(path, weights_only=True)
    expected = SIZES[0] if split == "train" else SIZES[1]
    if len(records) != expected:
        raise ValueError(f"Expected {expected} official {split} graphs, found {len(records)}")
    if any(r["y"].shape != (targets,) for r in records):
        raise ValueError(f"Expected {targets} targets per graph")
    indices = list(range(expected))
    if limit:
        if not 0 < limit <= expected:
            raise ValueError(f"Invalid {split} limit")
        random.Random(seed).shuffle(indices)
        indices = indices[:limit]
    fingerprint = json.dumps({"preprocessing": "peptides_unweighted_eigh_float64_v1", "raw": file_hash(path),
                              "indices": indices}, sort_keys=True)
    cache_file = root / "spectral_cache" / f"{folder}-{split}-{hashlib.sha256(fingerprint.encode()).hexdigest()}.pt"
    if cache_file.exists():
        return [PeptideGraph(**r) for r in torch.load(cache_file, map_location="cpu", weights_only=True)]
    graphs = [to_graph(records[index]) for index in indices]
    cache_file.parent.mkdir(exist_ok=True)
    temporary = cache_file.with_name(f"{cache_file.name}.{os.getpid()}.{time.time_ns()}.tmp")  # one per writer
    torch.save([vars(g) for g in graphs], temporary)
    temporary.replace(cache_file)
    return graphs


def collate_peptides(graphs: list[PeptideGraph]) -> dict[str, Tensor]:
    """Dense padded batch; x holds the atom features and edge_types the edge features as long indices."""
    if not graphs:
        raise ValueError("Cannot collate an empty list")
    b, n = len(graphs), max(len(g.x) for g in graphs)
    batch = {
        "x": torch.zeros(b, n, len(ATOM_VOCAB), dtype=torch.long), "adjacency": torch.zeros(b, n, n),
        "edge_types": torch.zeros(b, n, n, len(EDGE_VOCAB), dtype=torch.long),
        "mask": torch.zeros(b, n, dtype=torch.bool), "eigenvalues": torch.zeros(b, n),
        "eigenvectors": torch.zeros(b, n, n), "y": torch.stack([g.y for g in graphs]),
    }
    for i, g in enumerate(graphs):
        size, (row, col) = len(g.x), g.edge_index.long()
        batch["x"][i, :size] = g.x.long()
        batch["adjacency"][i, row, col] = 1
        batch["edge_types"][i, row, col] = g.edge_attr.long()
        batch["mask"][i, :size] = True
        batch["eigenvalues"][i, :size] = g.eigenvalues
        batch["eigenvectors"][i, :size, :size] = g.eigenvectors
    return batch


class FeatureSum(nn.Module):
    """Sum of one embedding per categorical feature (OGB AtomEncoder / BondEncoder)."""
    def __init__(self, vocab: tuple[int, ...], dim: int):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(size, dim) for size in vocab])

    def forward(self, features: Tensor) -> Tensor:
        return sum(embedding(features[..., i]) for i, embedding in enumerate(self.embeddings))


class PeptideEigenformer(Eigenformer):
    """Eigenformer with OGB-style atom and edge encoders. Absent edges are zeroed by the model's edge mask."""
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.node_encoder = FeatureSum(ATOM_VOCAB, config.hidden_dim)
        self.edge_encoder = FeatureSum(EDGE_VOCAB, config.hidden_dim)


def slices(batch: dict[str, Tensor], parts: int) -> list[dict[str, Tensor]]:
    """Split a batch along the graph dimension into at most `parts` slices."""
    pieces = {key: torch.tensor_split(value, parts) for key, value in batch.items()}
    return [{key: pieces[key][i] for key in batch} for i in range(parts) if len(pieces["y"][i])]


def average_precision(labels: Tensor, scores: Tensor) -> float:
    """sklearn.metrics.average_precision_score for one binary task: sum over thresholds of (R_k - R_{k-1}) P_k."""
    order = torch.argsort(scores, descending=True, stable=True)
    scores, labels = scores[order].double(), labels[order].double()
    last = torch.ones_like(scores, dtype=torch.bool)
    last[:-1] = scores[1:] != scores[:-1]  # the last position of each distinct score
    tp = torch.cumsum(labels, 0)[last]
    fp = torch.cumsum(1 - labels, 0)[last]
    precision = tp / (tp + fp)
    recall = tp / labels.sum()
    previous = torch.cat([recall.new_zeros(1), recall[:-1]])
    return float(((recall - previous) * precision).sum())


def metric(task: str, y: Tensor, out: Tensor) -> float:
    if task == "regression":
        return float((out.double() - y.double()).abs().mean())
    values = [average_precision(y[:, t], out[:, t]) for t in range(y.shape[1])
              if 0 < y[:, t].sum() < len(y)]  # OGB eval_ap: tasks with both classes only
    if not values:
        raise ValueError("No label has both classes")
    return sum(values) / len(values)


def better(task: str, value: float, best: float | None) -> bool:
    return best is None or (value < best if task == "regression" else value > best)


def loss_fn(task: str, out: Tensor, y: Tensor) -> Tensor:
    return F.l1_loss(out, y) if task == "regression" else F.binary_cross_entropy_with_logits(out, y)


@torch.no_grad()
def predict(model, loader, device) -> tuple[Tensor, Tensor]:
    model.eval()
    ys, outs = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch)
        if not torch.isfinite(out).all():
            raise FloatingPointError("Nonfinite outputs during evaluation")
        ys.append(batch["y"].cpu())
        outs.append(out.cpu())
    return torch.cat(ys), torch.cat(outs)


def evaluate(model, loader, device, task: str) -> float:
    """AP (func) or MAE (struct) over the whole split."""
    return metric(task, *predict(model, loader, device))


def train_epoch(model, loader, optimizer, device, task: str, accumulate: int, clip=1.0) -> float:
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        graphs = len(batch["y"])
        batch_loss = 0.0
        for piece in slices(batch, accumulate):
            piece = move_batch(piece, device)
            loss = loss_fn(task, model(piece), piece["y"])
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
    parser.add_argument("--raw-dir", type=Path, required=True, help="data/peptides")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditioning", choices=["static", "static-multi", "query"], default="static")
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--filter-basis", choices=["raw", "chebyshev"], default="chebyshev")
    parser.add_argument("--filter-order", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--filter-hidden", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--no-edge-values", action="store_true")
    parser.add_argument("--no-degree-scaling", action="store_true")
    parser.add_argument("--norm", choices=["layer-pre", "batch-post"], default="batch-post")
    parser.add_argument("--ffn-ratio", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup", type=int, default=10)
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
    folder, targets, task = DATASETS[args.dataset]
    config = ModelConfig(hidden_dim=args.hidden_dim, heads=args.heads, layers=args.layers,
                         filter_hidden=args.filter_hidden, filter_rank=args.rank, filter_basis=args.filter_basis,
                         filter_order=args.filter_order, conditioning=args.conditioning,
                         degree_scaling=not args.no_degree_scaling, edge_values=not args.no_edge_values,
                         dropout=args.dropout, attention_dropout=args.attention_dropout, norm=args.norm,
                         ffn_ratio=args.ffn_ratio, input_dim=1, edge_vocab=2, output_dim=targets, pooling="mean")
    model = PeptideEigenformer(config).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > args.parameter_budget:
        parser.error(f"Model has {parameters} parameters, above budget {args.parameter_budget}")
    started = time.perf_counter()
    train = load_peptides(args.raw_dir, args.dataset, "train", args.train_limit, args.data_seed)
    val = load_peptides(args.raw_dir, args.dataset, "val", args.val_limit, args.data_seed)
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {"collate_fn": collate_peptides, "num_workers": args.workers,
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
    start_epoch, best, best_epoch = 0, None, -1
    source_sha256 = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    dataset_sha256 = {f"{s}.pt": file_hash(args.raw_dir / folder / f"{s}.pt") for s in ("train", "val")}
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
    name = "ap" if task == "multilabel" else "mae"
    metadata = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "task": f"LRGB {folder} ({task})", "model": asdict(config),
        "model_class": "PeptideEigenformer (OGB atom and bond encoders)", "parameters": parameters,
        "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "deterministic": True, "train_graphs": len(train), "validation_graphs": len(val),
        "pilot_subset": bool(args.train_limit or args.val_limit),
        "graph": "molecular graph; spectrum of the unweighted normalized Laplacian",
        "loss": "binary cross-entropy with logits" if task == "multilabel" else "L1",
        "metric": ("average precision per label over the whole split, mean over labels with both classes (OGB)"
                   if task == "multilabel" else "mean absolute error over all targets and the whole split"),
        "checkpoint_selection": f"{'maximum' if task == 'multilabel' else 'minimum'} validation {name}; "
                                "earliest epoch wins ties",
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
        train_loss = train_epoch(model, train_loader, optimizer, device, task, args.accumulate)
        value = evaluate(model, val_loader, device, task)
        if better(task, value, best):
            best, best_epoch = value, epoch + 1
            torch.save(model.state_dict(), args.output / "best.pt")
        record = {"epoch": epoch + 1, "train_loss": train_loss, f"val_{name}": value,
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
    result = {"best_epoch": best_epoch, f"best_validation_{name}": best, f"test_{name}": None,
              "test_evaluations": 0, "elapsed_seconds": time.perf_counter() - started}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
