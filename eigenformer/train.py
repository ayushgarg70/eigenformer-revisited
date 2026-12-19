"""Validation-selected ZINC experiments. Test data is opt-in and evaluated once.

Run from the repository root with `python -m eigenformer.train --help`.
Download instructions are in docs/DATA.md.
"""
import argparse
from dataclasses import asdict
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import random
import subprocess
import time

import numpy as np

# Required by cuBLAS for deterministic CUDA matmuls; must be set before CUDA initializes.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402
from torch.utils.data import DataLoader, RandomSampler

from .data import Graph, collate_graphs, move_batch, prepare_spectrum
from .model import Eigenformer, ModelConfig


# Operational options a resume may change; every other argument, the model, the source and the data are frozen.
RESUME_MAY_CHANGE = {"output", "resume", "raw_dir", "device", "threads", "workers",
                     "time_limit_minutes", "stop_after_epoch"}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_zinc(raw_dir: Path, split: str, limit: int = 0, seed: int = 0) -> list[Graph]:
    """Read the official Benchmarking GNNs raw files and official subset indices.

    Only use raw pickles downloaded from the dataset URL in the README: pickle
    is not a safe interchange format for arbitrary untrusted inputs.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError("Unknown split")
    index_file = raw_dir / f"{split}.index"
    indices = [int(i) for i in index_file.read_text().strip().strip(",").split(",") if i]
    expected = 10000 if split == "train" else 1000
    if len(indices) != expected or len(set(indices)) != expected:
        raise ValueError(f"Expected {expected} unique official {split} indices")
    if limit:
        if not 0 < limit <= expected:
            raise ValueError(f"Invalid {split} limit")
        # Pilot subset depends on a fixed data seed, independent of model seed.
        random.Random(seed).shuffle(indices)
        indices = indices[:limit]
    fingerprint = json.dumps({"preprocessing": "symmetric_eigh_float64_isolates_zero_v1",
                              "raw": file_hash(raw_dir / f"{split}.pickle"),
                              "indices": indices}, sort_keys=True)
    cache_key = hashlib.sha256(fingerprint.encode()).hexdigest()
    cache_dir = raw_dir.parent / "spectral_cache"
    cache_file = cache_dir / f"{split}-{cache_key}.pt"
    if cache_file.exists():
        records = torch.load(cache_file, map_location="cpu", weights_only=True)
        return [Graph(**record) for record in records]
    with (raw_dir / f"{split}.pickle").open("rb") as stream:
        molecules = pickle.load(stream)
    graphs = []
    for index in indices:
        item = molecules[index]
        edge_type = torch.as_tensor(item["bond_type"], dtype=torch.long)
        x = torch.as_tensor(item["atom_type"], dtype=torch.long).reshape(-1)
        y = torch.as_tensor(item["logP_SA_cycle_normalized"], dtype=torch.float32).reshape(1)
        graphs.append(prepare_spectrum(Graph(x, (edge_type > 0).float(), edge_type, y)))
    cache_dir.mkdir(exist_ok=True)
    temporary = cache_file.with_name(f"{cache_file.name}.{os.getpid()}.{time.time_ns()}.tmp")  # one per writer
    torch.save([vars(g) for g in graphs], temporary)
    temporary.replace(cache_file)
    return graphs


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    absolute_error, count = 0.0, 0
    for batch in loader:
        batch = move_batch(batch, device)
        error = (model(batch) - batch["y"]).abs()
        absolute_error += error.sum().item()
        count += error.numel()
    if count == 0:
        raise ValueError("Cannot evaluate an empty loader")
    return absolute_error / count


def train_epoch(model, loader, optimizer, device, clip=1.0):
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        output = model(batch)
        loss = (output - batch["y"]).abs().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        optimizer.step()
        total += loss.item() * batch["y"].numel()
        count += batch["y"].numel()
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditioning", choices=["static", "static-multi", "query"], default="query")
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--filter-basis", choices=["raw", "chebyshev"], default="raw")
    parser.add_argument("--filter-order", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--filter-hidden", type=int, default=24)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--content-attention", action="store_true")
    parser.add_argument("--edge-updates", action="store_true")
    parser.add_argument("--kernel-values", action="store_true")
    parser.add_argument("--no-edge-values", action="store_true")
    parser.add_argument("--no-degree-scaling", action="store_true")
    parser.add_argument("--attention", choices=["spectral", "fm"], default="spectral")
    parser.add_argument("--filter-family", choices=["mlp", "affine"], default="mlp")
    parser.add_argument("--fm-pair-dim", type=int, default=16)
    parser.add_argument("--fm-activation", choices=["soft-sqrt", "silu", "legacy-signed-sqrt"],
                        default="soft-sqrt")
    parser.add_argument("--no-fm-modulate", action="store_true")
    parser.add_argument("--no-fm-endpoint-degrees", action="store_true")
    parser.add_argument("--no-fm-pair-values", action="store_true")
    parser.add_argument("--norm", choices=["layer-pre", "batch-post"], default="layer-pre",
                        help="batch-post: masked BatchNorm after each residual and no final norm")
    parser.add_argument("--filter-per-head", action="store_true",
                        help="One filter MLP per head instead of one shared MLP (the earlier allocation)")
    parser.add_argument("--filter-layers", type=int, default=1, help="Hidden layers per filter MLP")
    parser.add_argument("--pair-layers", type=int, default=1, help="Hidden layers per pair map")
    parser.add_argument("--pair-hidden", type=int, default=0, help="Pair-map width (0: --filter-hidden)")
    parser.add_argument("--ffn-ratio", type=int, default=2, help="FFN width as a multiple of --hidden-dim")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--attention-dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=731)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--parameter-budget", type=int, default=500000)
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--nondeterministic", action="store_true",
                        help="Allow nondeterministic kernels (recorded in metadata)")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run from OUTPUT/last.pt")
    parser.add_argument("--time-limit-minutes", type=float, default=0,
                        help="Checkpoint and exit with status 3 once this much time has passed")
    parser.add_argument("--compile", choices=["none", "default"], default="none",
                        help="torch.compile mode. CUDA graphs (reduce-overhead) re-recorded every step and hung "
                             "in training, so that mode is not offered")
    parser.add_argument("--pad-to", type=int, default=0,
                        help="Pad every batch to this many nodes (0: batch maximum, or the dataset "
                             "maximum when compiling, so shapes stay fixed; -1: batch maximum and "
                             "compile with dynamic shapes)")
    parser.add_argument("--stop-after-epoch", type=int, default=0,
                        help="Checkpoint and exit with status 3 after this epoch (for resume tests)")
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
    torch.use_deterministic_algorithms(not args.nondeterministic)
    device = torch.device(args.device)
    if device.type == "cuda":
        # Full float32 matmuls: TF32 rounding would perturb the spectral kernels.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    config = ModelConfig(hidden_dim=args.hidden_dim, heads=args.heads, layers=args.layers,
                         filter_hidden=args.filter_hidden, filter_rank=args.rank,
                         filter_basis=args.filter_basis, filter_order=args.filter_order,
                         conditioning=args.conditioning, content_attention=args.content_attention,
                         kernel_values=args.kernel_values,
                         degree_scaling=not args.no_degree_scaling,
                         edge_updates=args.edge_updates, edge_values=not args.no_edge_values,
                         dropout=args.dropout, attention_dropout=args.attention_dropout,
                         attention=args.attention, filter_family=args.filter_family,
                         fm_pair_dim=args.fm_pair_dim, fm_activation=args.fm_activation,
                         fm_modulate=not args.no_fm_modulate,
                         fm_endpoint_degrees=not args.no_fm_endpoint_degrees,
                         fm_pair_values=not args.no_fm_pair_values,
                         norm=args.norm, filter_per_head=args.filter_per_head,
                         filter_layers=args.filter_layers, pair_layers=args.pair_layers,
                         pair_hidden=args.pair_hidden, ffn_ratio=args.ffn_ratio)
    model = Eigenformer(config).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > args.parameter_budget:
        parser.error(f"Model has {parameters} parameters, above budget {args.parameter_budget}")
    started = time.perf_counter()
    train = load_zinc(args.raw_dir, "train", args.train_limit, args.data_seed)
    val = load_zinc(args.raw_dir, "val", args.val_limit, args.data_seed)
    # The shuffle stream has its own generator, so the batch order is the same for any
    # worker count and survives --resume. Worker seeds come from a separate generator.
    generator = torch.Generator().manual_seed(args.seed)
    dynamic = args.compile != "none" and args.pad_to < 0
    pad_to = (args.pad_to if args.pad_to > 0 else
              max(len(g.x) for g in train + val) if args.compile != "none" and args.pad_to == 0 else 0)
    loader_options = {"collate_fn": partial(collate_graphs, pad_to=pad_to), "num_workers": args.workers,
                      "persistent_workers": args.workers > 0, "pin_memory": device.type == "cuda",
                      "generator": torch.Generator().manual_seed(args.seed + 1)}
    train_loader = DataLoader(train, batch_size=args.batch_size,
                              sampler=RandomSampler(train, generator=generator), **loader_options)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, **loader_options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay, betas=(0.9, 0.99))
    warmup = min(args.warmup, args.epochs - 1)
    def lr_multiplier(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(warmup, 1)
        fraction = (epoch - warmup) / max(args.epochs - warmup, 1)
        return 0.5 * (1 + np.cos(np.pi * fraction))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    start_epoch, best, best_epoch = 0, float("inf"), -1
    source = Path(__file__).parent
    source_sha256 = {p.name: file_hash(p) for p in sorted(source.glob("*.py"))}
    dataset_sha256 = {f"{s}.{ext}": file_hash(args.raw_dir / f"{s}.{ext}")
                      for s in ("train", "val") for ext in ("pickle", "index")}
    # What defines the run. A resume may change only the operational options in RESUME_MAY_CHANGE.
    identity = {"recipe": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                           if k not in RESUME_MAY_CHANGE},
                "model": asdict(config), "source_sha256": source_sha256, "dataset_sha256": dataset_sha256}
    identity_sha256 = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if resuming:
        state = torch.load(args.output / "last.pt", map_location="cpu", weights_only=False)
        recorded = state.get("identity")
        if recorded is None:
            parser.error("last.pt has no run identity (written before resume checks), so the recipe "
                         "cannot be verified; start a new run")
        if recorded != identity:
            changed = sorted(f"{part}.{key}" for part in identity
                             for key in set(identity[part]) | set(recorded.get(part, {}))
                             if identity[part].get(key) != recorded.get(part, {}).get(key))
            parser.error("last.pt was written with different settings or inputs: " + ", ".join(changed))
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
        # Drop epoch records written after the checkpoint, so the log has no duplicates.
        log = args.output / "epochs.jsonl"
        if log.exists():
            kept = [line for line in log.read_text().splitlines()
                    if json.loads(line)["epoch"] <= start_epoch]
            log.write_text("".join(line + "\n" for line in kept))
        with (args.output / "resumes.jsonl").open("a") as stream:
            stream.write(json.dumps({"from_epoch": start_epoch, "time": time.time(),
                                     "device": str(device), "threads": args.threads, "workers": args.workers,
                                     "identity_sha256": identity_sha256}) + "\n")
        print(json.dumps({"resumed_from_epoch": start_epoch}), flush=True)
    args.output.mkdir(parents=True, exist_ok=resuming)
    metadata = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model": asdict(config), "parameters": parameters, "torch": torch.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
        "device": str(device), "threads": args.threads,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "deterministic": not args.nondeterministic, "compile": args.compile, "pad_to": pad_to,
        "dynamic_shapes": dynamic,
        "train_graphs": len(train), "validation_graphs": len(val),
        "pilot_subset": bool(args.train_limit or args.val_limit),
        "checkpoint_selection": "minimum validation MAE; earliest epoch wins ties",
        "shuffle": "RandomSampler with its own seeded generator (order independent of workers)",
        "test_access": "not loaded unless --evaluate-test; evaluated once after selection",
        "source_sha256": source_sha256, "dataset_sha256": dataset_sha256,
        "run_identity_sha256": identity_sha256,
    }
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    metadata["base_commit"] = commit.stdout.strip() if commit.returncode == 0 else None
    if not resuming:
        (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"parameters": parameters, "train": len(train), "val": len(val)}), flush=True)
    # Checkpoints come from `model`; the compiled wrapper shares its parameters.
    step_model = model if args.compile == "none" else torch.compile(model, mode=args.compile, dynamic=dynamic)
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.perf_counter()
        train_mae = train_epoch(step_model, train_loader, optimizer, device)
        val_mae = evaluate(step_model, val_loader, device)
        if val_mae < best:
            best, best_epoch = val_mae, epoch + 1
            torch.save(model.state_dict(), args.output / "best.pt")
        record = {"epoch": epoch + 1, "train_mae": train_mae, "val_mae": val_mae,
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
        out_of_time = (args.time_limit_minutes and
                       time.perf_counter() - started > 60 * args.time_limit_minutes)
        if epoch + 1 < args.epochs and (out_of_time or epoch + 1 == args.stop_after_epoch):
            print(json.dumps({"stopped_after_epoch": epoch + 1}), flush=True)
            raise SystemExit(3)
    result = {"best_epoch": best_epoch, "best_validation_mae": best,
              "test_mae": None, "test_evaluations": 0,
              "elapsed_seconds": time.perf_counter() - started}
    if args.evaluate_test:
        model.load_state_dict(torch.load(args.output / "best.pt", map_location=device, weights_only=True))
        test = load_zinc(args.raw_dir, "test")
        test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, collate_fn=collate_graphs)
        result["test_mae"] = evaluate(model, test_loader, device)
        result["test_evaluations"] = 1
        result["test_dataset_sha256"] = {ext: file_hash(args.raw_dir / f"test.{ext}")
                                          for ext in ("pickle", "index")}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
