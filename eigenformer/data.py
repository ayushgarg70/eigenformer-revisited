"""Small, explicit graph batches with orthonormal full-spectrum preprocessing."""
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Graph:
    x: Tensor
    adjacency: Tensor
    edge_types: Tensor
    y: Tensor
    eigenvalues: Tensor | None = None
    eigenvectors: Tensor | None = None


def prepare_spectrum(graph: Graph) -> Graph:
    """Compute on CPU in float64; never drop a repeated eigenspace or zero mode.

    Uses L=D^(-1/2)(D-A)D^(-1/2), with inverse degree zero for
    isolated vertices. Thus isolated vertices have a zero diagonal in L.
    Only undirected, nonnegative, loop-free adjacency is supported here.
    """
    a = graph.adjacency.detach().to(device="cpu", dtype=torch.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError("Each graph needs a nonempty square adjacency matrix")
    if len(graph.x) != len(a) or graph.edge_types.shape != a.shape:
        raise ValueError("Node features and edge types must match adjacency dimensions")
    if not torch.isfinite(a).all() or (a < 0).any():
        raise ValueError("Adjacency must be finite and nonnegative")
    if not torch.allclose(a, a.T, atol=1e-12, rtol=1e-12):
        raise ValueError("This implementation requires undirected adjacency")
    if torch.count_nonzero(a.diag()):
        raise ValueError("Self-loops in input adjacency are not supported")
    degree = a.sum(-1)
    inv = torch.where(degree > 0, degree.clamp_min(1e-30).rsqrt(), 0.0)
    laplacian = torch.diag((degree > 0).double()) - inv[:, None] * a * inv[None, :]
    values, vectors = torch.linalg.eigh(laplacian)
    graph.eigenvalues = values.float()
    graph.eigenvectors = vectors.float()
    return graph


def collate_graphs(graphs: list[Graph], pad_to: int = 0) -> dict[str, Tensor]:
    """Pad to the largest graph in the batch, or to pad_to nodes (fixed shapes for torch.compile)."""
    if not graphs:
        raise ValueError("Cannot collate an empty list")
    sizes = [len(g.x) for g in graphs]
    if min(sizes) == 0:
        raise ValueError("Empty graphs are not supported")
    if pad_to and max(sizes) > pad_to:
        raise ValueError(f"Graph with {max(sizes)} nodes exceeds pad_to={pad_to}")
    b, n = len(graphs), max(max(sizes), pad_to)
    x_shape = (b, n) + tuple(graphs[0].x.shape[1:])
    result = {
        "x": torch.zeros(x_shape, dtype=graphs[0].x.dtype),
        "adjacency": torch.zeros(b, n, n),
        "edge_types": torch.zeros(b, n, n, dtype=torch.long),
        "mask": torch.zeros(b, n, dtype=torch.bool),
        "eigenvalues": torch.zeros(b, n),
        "eigenvectors": torch.zeros(b, n, n),
        "y": torch.stack([g.y for g in graphs]),
    }
    for i, (g, size) in enumerate(zip(graphs, sizes)):
        if g.eigenvalues is None or g.eigenvectors is None:
            prepare_spectrum(g)
        result["x"][i, :size] = g.x
        result["adjacency"][i, :size, :size] = g.adjacency
        result["edge_types"][i, :size, :size] = g.edge_types
        result["mask"][i, :size] = True
        result["eigenvalues"][i, :size] = g.eigenvalues
        result["eigenvectors"][i, :size, :size] = g.eigenvectors
    return result


def move_batch(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {name: value.to(device) for name, value in batch.items()}
