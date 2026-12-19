"""Training-step throughput on synthetic graphs of a fixed size, for cost estimates.

Attention cost depends on the number of nodes, not on edges, so random connected
graphs of the target size stand in for each benchmark. Run from the repository root
with `python -m eigenformer.bench --help`.
"""
import argparse
import itertools
from dataclasses import asdict
import json
import os
from pathlib import Path
import statistics
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

from .data import Graph, collate_graphs, move_batch, prepare_spectrum  # noqa: E402
from .model import Eigenformer, ModelConfig  # noqa: E402

_SHARED = dict(heads=4, filter_hidden=24, filter_basis="chebyshev", filter_order=8)
PRESETS = {
    "static-127k": dict(_SHARED, hidden_dim=64, layers=4, conditioning="static", filter_rank=1),
    "fm-127k": dict(_SHARED, hidden_dim=64, layers=4, attention="fm", filter_rank=4, fm_pair_dim=16),
    "static-500k": dict(_SHARED, hidden_dim=80, layers=10, conditioning="static", filter_rank=1),
    "fm-500k": dict(_SHARED, hidden_dim=80, layers=10, attention="fm", filter_rank=4, fm_pair_dim=20),
    # Configurations of the 500-epoch ZINC screen
    "static-500k-bn": dict(_SHARED, hidden_dim=80, layers=10, conditioning="static", filter_rank=1,
                           norm="batch-post"),
    "earlier-allocation-500k": dict(_SHARED, hidden_dim=72, heads=8, layers=11, filter_hidden=28, conditioning="static",
                         filter_rank=1, filter_per_head=True, filter_layers=2, pair_layers=2, ffn_ratio=1),
}


def random_graphs(n: int, count: int, seed: int) -> list[Graph]:
    generator = torch.Generator().manual_seed(seed)
    graphs = []
    for _ in range(count):
        a = torch.zeros(n, n)
        order = torch.randperm(n, generator=generator)
        for i in range(n):  # a random cycle keeps the graph connected
            u, v = order[i], order[(i + 1) % n]
            a[u, v] = a[v, u] = 1
        chords = torch.randint(0, n, (2, n), generator=generator)
        for u, v in chords.T.tolist():
            if u != v:
                a[u, v] = a[v, u] = 1
        x = torch.randint(0, 28, (n,), generator=generator)
        graphs.append(prepare_spectrum(Graph(x, a, a.long(), torch.zeros(1))))
    return graphs


def synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def measure(preset: str, n: int, batch_size: int, graphs: list[Graph], device: torch.device,
            steps: int, warmup: int, compile_mode: str = "none") -> dict:
    torch.manual_seed(0)
    config = ModelConfig(**PRESETS[preset])
    model = Eigenformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    step_model = model if compile_mode == "none" else torch.compile(model, mode=compile_mode, dynamic=False)
    started = time.perf_counter()
    cpu_batch = collate_graphs(graphs[:batch_size])
    collate_ms = 1000 * (time.perf_counter() - started)
    batch = move_batch(cpu_batch, device)
    record = {"preset": preset, "nodes": n, "batch_size": batch_size, "device": str(device), "compile": compile_mode,
              "parameters": sum(p.numel() for p in model.parameters()),
              "collate_ms": collate_ms, "config": asdict(config)}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times, warmup_s, warmup_start = [], 0.0, time.perf_counter()
    try:
        for step in range(warmup + steps):
            if step == warmup:
                warmup_s = time.perf_counter() - warmup_start  # includes compilation
            synchronize(device)
            begin = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = (step_model(batch) - batch["y"]).abs().mean()
            loss.backward()
            optimizer.step()
            synchronize(device)
            if step >= warmup:
                times.append(1000 * (time.perf_counter() - begin))
    except torch.OutOfMemoryError:
        record["status"] = "out_of_memory"
    except Exception as error:  # e.g. a compiler failure: record it, keep benchmarking
        record["status"] = f"error: {type(error).__name__}: {error}"[:500]
    else:
        record.update(status="ok", warmup_s=warmup_s, step_ms_median=statistics.median(times),
                      step_ms_min=min(times), step_ms_max=max(times))
    if device.type == "cuda":
        record["peak_memory_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
    del model, step_model, optimizer, batch
    torch._dynamo.reset()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="JSON-lines file to append to")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cuda")
    parser.add_argument("--presets", nargs="+", choices=sorted(PRESETS), default=sorted(PRESETS))
    parser.add_argument("--nodes", nargs="+", type=int, default=[38, 75, 120, 190])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--compile", nargs="+", default=["none"],
                        choices=["none", "default", "reduce-overhead", "max-autotune-no-cudagraphs"])
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(args.deterministic)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for n in args.nodes:
        graphs = random_graphs(n, max(args.batch_sizes), seed=n)
        for preset in args.presets:
            for batch_size, mode in itertools.product(args.batch_sizes, args.compile):
                record = measure(preset, n, batch_size, graphs, device, args.steps, args.warmup, mode)
                with args.output.open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                print(json.dumps({k: v for k, v in record.items() if k != "config"}), flush=True)


if __name__ == "__main__":
    main()
