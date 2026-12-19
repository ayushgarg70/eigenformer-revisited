"""Concrete graph counterexamples for the paper's restricted claims."""
import pytest
import torch

from eigenformer import Eigenformer, Graph, ModelConfig, collate_graphs, prepare_spectrum


def uniform_graph(adjacency):
    n = len(adjacency)
    return prepare_spectrum(Graph(torch.zeros(n, dtype=torch.long), adjacency,
                                  adjacency.long(), torch.tensor([0.])))


def regular_pair():
    cycle = torch.zeros(6, 6)
    triangles = torch.zeros(6, 6)
    for i in range(6):
        cycle[i, (i + 1) % 6] = cycle[(i + 1) % 6, i] = 1
    for start in (0, 3):
        for i in range(start, start + 3):
            for j in range(start, start + 3):
                triangles[i, j] = float(i != j)
    return uniform_graph(cycle), uniform_graph(triangles)


@pytest.mark.parametrize("conditioning", ["static", "static-multi", "query"])
@pytest.mark.parametrize("basis", ["raw", "chebyshev"])
def test_spectral_scores_and_content_attention_cannot_rescue_constant_values(conditioning, basis):
    cycle, triangles = regular_pair()
    # Structurally distinct, equal-size/equal-degree graphs with different spectra.
    assert not torch.allclose(cycle.eigenvalues, triangles.eigenvalues)
    torch.manual_seed(31)
    model = Eigenformer(ModelConfig(hidden_dim=16, heads=2, layers=3,
        conditioning=conditioning, filter_basis=basis, filter_rank=3,
        edge_values=False, kernel_values=False, content_attention=True,
        edge_updates=True, degree_scaling=True, node_vocab=1, edge_vocab=2)).eval()
    with torch.no_grad():
        predictions = model(collate_graphs([cycle, triangles]))
    torch.testing.assert_close(predictions[0], predictions[1], atol=2e-6, rtol=2e-5)


def strongly_regular_pair():
    rook, shrikhande = torch.zeros(16, 16), torch.zeros(16, 16)
    shifts = {(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)}
    for i in range(16):
        a, b = divmod(i, 4)
        for j in range(16):
            c, d = divmod(j, 4)
            rook[i, j] = float(i != j and (a == c or b == d))
            shrikhande[i, j] = float(((c - a) % 4, (d - b) % 4) in shifts)
    return uniform_graph(rook), uniform_graph(shrikhande)


@pytest.mark.parametrize("conditioning", ["static", "static-multi", "query"])
def test_kernel_values_do_not_distinguish_same_parameter_strongly_regular_graphs(conditioning):
    rook, shrikhande = strongly_regular_pair()
    torch.testing.assert_close(rook.adjacency.sum(-1), torch.full((16,), 6.))
    torch.testing.assert_close(shrikhande.adjacency.sum(-1), torch.full((16,), 6.))
    torch.testing.assert_close(rook.eigenvalues, shrikhande.eigenvalues, atol=1e-6, rtol=1e-5)
    # Different neighborhood triangle counts certify the fixtures are nonisomorphic.
    counts = []
    for graph in (rook, shrikhande):
        neighbors = graph.adjacency[0].nonzero().flatten()
        induced = graph.adjacency[neighbors][:, neighbors]
        counts.append((torch.linalg.matrix_power(induced, 3).trace() / 6).item())
    assert counts == [2.0, 0.0]
    torch.manual_seed(37)
    model = Eigenformer(ModelConfig(hidden_dim=16, heads=2, layers=3,
        conditioning=conditioning, filter_basis="chebyshev", filter_rank=3,
        edge_values=True, kernel_values=True, content_attention=True,
        edge_updates=True, degree_scaling=True, node_vocab=1, edge_vocab=2)).eval()
    with torch.no_grad():
        predictions = model(collate_graphs([rook, shrikhande]))
    torch.testing.assert_close(predictions[0], predictions[1], atol=2e-6, rtol=2e-5)
