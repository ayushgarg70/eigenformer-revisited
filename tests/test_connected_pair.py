"""The triangular prism and K_{3,3}: two connected 3-regular graphs that colour refinement cannot tell apart.

With identical node attributes and one edge type, every node of both graphs has the same colour at every round.
The tests follow the paper's argument with the model itself: an exactly affine filter cannot separate the pair,
a generic filter can, and only because edges carry a value.
"""
import math

import pytest
import torch

from eigenformer.data import Graph, collate_graphs, prepare_spectrum
from eigenformer.model import Eigenformer, ModelConfig

PRISM = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4), (2, 5)]
BIPARTITE = [(i, j) for i in range(3) for j in range(3, 6)]


def adjacency(edges) -> torch.Tensor:
    a = torch.zeros(6, 6, dtype=torch.float64)
    for i, j in edges:
        a[i, j] = a[j, i] = 1
    return a


def predictions(config: ModelConfig, seed: int) -> list[float]:
    torch.manual_seed(seed)
    model = Eigenformer(config).double().eval()
    out = []
    for edges in (PRISM, BIPARTITE):
        a = adjacency(edges)
        graph = prepare_spectrum(Graph(torch.zeros(6, dtype=torch.long), a.float(), a.long(), torch.zeros(1)))
        batch = collate_graphs([graph])
        batch = {k: v.double() if v.is_floating_point() else v for k, v in batch.items()}
        with torch.no_grad():
            out.append(float(model(batch).reshape(-1)[0]))
    return out


def test_neighbour_attention_mass_of_the_quadratic_filter():
    masses = []
    for edges in (BIPARTITE, PRISM):
        a = adjacency(edges)
        assert (a.sum(1) == 3).all()
        laplacian = torch.eye(6, dtype=torch.float64) - a / 3
        values, vectors = torch.linalg.eigh(laplacian)
        kernel = vectors @ torch.diag((1 - values) ** 2) @ vectors.T  # f(lambda) = (1 - lambda)^2, so K = (A / 3)^2
        assert torch.allclose(kernel, (a / 3) @ (a / 3), atol=1e-12)
        weights = kernel.softmax(-1)  # identity scalar map, unit gain, no edge bias
        mass = (weights * a).sum(1)
        assert torch.allclose(mass, mass[0].expand(6), atol=1e-12)  # the same at every node
        masses.append(float(mass[0]))
    e = math.exp
    assert masses[0] == pytest.approx(3 / (3 + 3 * e(1 / 3)), abs=1e-12)
    assert masses[1] == pytest.approx((1 + 2 * e(1 / 9)) / (1 + 2 * e(1 / 9) + e(1 / 3) + 2 * e(2 / 9)), abs=1e-12)
    assert round(masses[0], 5) == 0.41743 and round(masses[1], 5) == 0.45383


def config(**overrides) -> ModelConfig:
    base = dict(hidden_dim=16, heads=2, layers=2, filter_hidden=8, conditioning="static", filter_rank=1,
                filter_basis="chebyshev")
    return ModelConfig(**{**base, **overrides})


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_model_separates_the_pair_only_with_a_non_affine_filter_and_edge_values(seed):
    prism, bipartite = predictions(config(), seed)
    assert abs(prism - bipartite) > 1e-5  # a generic filter with edge values separates them
    prism, bipartite = predictions(config(filter_family="affine"), seed)
    # An exactly affine filter stays within colour refinement. The eigenpairs are stored in single precision,
    # which bounds the agreement.
    assert abs(prism - bipartite) < 1e-7
    prism, bipartite = predictions(config(edge_values=False), seed)
    assert abs(prism - bipartite) < 1e-12  # identical node values: the weights alone change nothing
