from dataclasses import replace

import pytest
import torch

from eigenformer import Eigenformer, Graph, ModelConfig, collate_graphs, prepare_spectrum
from eigenformer.model import spectral_logits, eigenvalue_features


def graph(n=6, cycle=True):
    a = torch.zeros(n, n)
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = 1
    if cycle and n > 2:
        a[0, -1] = a[-1, 0] = 1
    return prepare_spectrum(Graph(torch.arange(n) % 3, a, a.long(), torch.tensor([0.])))


def config(**kwargs):
    return replace(ModelConfig(hidden_dim=16, heads=2, layers=2, filter_hidden=8,
                               filter_rank=3, edge_updates=True), **kwargs)


@pytest.mark.parametrize("conditioning", ["static", "query"])
def test_explicit_spectral_sum_matches_factorization(conditioning):
    torch.manual_seed(4)
    u = torch.linalg.qr(torch.randn(2, 5, 5, dtype=torch.float64)).Q
    weights = torch.randn(2, 3, 1 if conditioning == "static" else 5, 5,
                          dtype=torch.float64)
    expected = torch.einsum("bik,bhik,bjk->bhij", u, weights.expand(-1, -1, 5, -1), u)
    torch.testing.assert_close(spectral_logits(u, weights), expected)


@pytest.mark.parametrize("conditioning", ["static", "static-multi", "query"])
@pytest.mark.parametrize("content", [False, True])
@pytest.mark.parametrize("basis", ["raw", "chebyshev"])
def test_permutation_equivariance_with_recomputed_spectrum(conditioning, content, basis):
    torch.manual_seed(5)
    model = Eigenformer(config(conditioning=conditioning, content_attention=content,
                               pooling="node", kernel_values=True, filter_basis=basis)).eval()
    g = graph()
    p = torch.randperm(len(g.x))
    gp = prepare_spectrum(Graph(g.x[p], g.adjacency[p][:, p],
                                g.edge_types[p][:, p], g.y))
    with torch.no_grad():
        first = model(collate_graphs([g]))
        second = model(collate_graphs([gp]))
    torch.testing.assert_close(first[:, p], second, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("conditioning", ["static", "static-multi", "query"])
@pytest.mark.parametrize("basis", ["raw", "chebyshev"])
def test_eigenvector_sign_and_degenerate_basis_invariance(conditioning, basis):
    torch.manual_seed(7)
    model = Eigenformer(config(conditioning=conditioning, kernel_values=True, filter_basis=basis)).eval()
    batch = collate_graphs([graph()])
    changed = {k: v.clone() for k, v in batch.items()}
    values = batch["eigenvalues"][0]
    # C6 has repeated eigenvalues at .5 and 1.5, with dimension two each.
    groups = [torch.where(torch.isclose(values, v, atol=1e-6))[0]
              for v in torch.unique(values)]
    assert any(len(indices) > 1 for indices in groups)
    for indices in groups:
        rotation = torch.linalg.qr(torch.randn(len(indices), len(indices))).Q
        changed["eigenvectors"][0, :, indices] = batch["eigenvectors"][0, :, indices] @ rotation
    changed["eigenvectors"] *= torch.tensor([-1., 1., -1., 1., -1., 1.])[None, None]
    with torch.no_grad():
        torch.testing.assert_close(model(batch), model(changed), atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("pooling", ["sum", "mean", "node"])
def test_prediction_independent_of_padding_and_other_graphs(pooling):
    torch.manual_seed(1)
    model = Eigenformer(config(pooling=pooling)).eval()
    g = graph(4, cycle=False)
    with torch.no_grad():
        alone = model(collate_graphs([g]))[0]
        batched = model(collate_graphs([g, graph(11)]))[0]
    if pooling == "node":
        torch.testing.assert_close(batched[4:], torch.zeros_like(batched[4:]))
        batched = batched[:4]
    torch.testing.assert_close(alone, batched, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("attention", ["spectral", "fm"])
def test_fixed_padding_keeps_predictions_and_shapes(attention):
    torch.manual_seed(2)
    model = Eigenformer(config(attention=attention, filter_basis="chebyshev")).eval()
    graphs = [graph(4, cycle=False), graph(7)]
    padded = collate_graphs(graphs, pad_to=12)
    assert padded["eigenvectors"].shape == (2, 12, 12) and padded["mask"].sum() == 11
    with torch.no_grad():
        torch.testing.assert_close(model(collate_graphs(graphs)), model(padded), atol=2e-6, rtol=2e-5)
    with pytest.raises(ValueError, match="exceeds pad_to"):
        collate_graphs(graphs, pad_to=6)


def test_isolated_nodes_disconnected_graphs_and_singleton_are_finite():
    torch.manual_seed(3)
    g = graph()
    g.adjacency[:2, 2:] = g.adjacency[2:, :2] = 0
    g.adjacency[0] = g.adjacency[:, 0] = 0
    g.edge_types = g.adjacency.long()
    prepare_spectrum(g)
    assert (g.eigenvalues.abs() < 1e-6).sum() == 3
    single = graph(1, cycle=False)
    assert single.eigenvalues.item() == 0
    model = Eigenformer(config())
    out = model(collate_graphs([g, single]))
    assert out.shape == (2, 1) and torch.isfinite(out).all()


@pytest.mark.parametrize("conditioning", ["static", "static-multi", "query"])
def test_finite_gradients_reach_spectral_filters_and_routing(conditioning):
    torch.manual_seed(19)
    model = Eigenformer(config(conditioning=conditioning, content_attention=True, kernel_values=True))
    batch = collate_graphs([graph(), graph(8, cycle=False)])
    model(batch).square().mean().backward()
    grads = {name: p.grad for name, p in model.named_parameters()}
    assert all(grad is not None and torch.isfinite(grad).all() for grad in grads.values())
    assert grads["layers.0.attention.filter.2.weight"].abs().sum() > 0
    if conditioning != "static-multi":
        gate = "mixture.weight" if conditioning == "query" else "mixture_logits"
        assert grads[f"layers.0.attention.{gate}"].abs().sum() > 0


def test_masked_attention_normalizes_only_real_nodes():
    model = Eigenformer(config()).eval()
    batch = collate_graphs([graph(3), graph(7)])
    x = model.node_encoder(batch["x"])
    edges = model.edge_encoder(batch["edge_types"])
    _, attention = model.layers[0].attention(x, edges, batch["adjacency"] > 0, batch["mask"],
                                            batch["eigenvalues"], batch["eigenvectors"], True)
    assert attention[0, :, :, 3:].abs().sum() == 0
    assert attention[0, :, 3:, :].abs().sum() == 0
    torch.testing.assert_close(attention[0, :, :3].sum(-1), torch.ones(2, 3))


def test_static_reversibility_and_query_conditioned_counterexample():
    g = graph(5, cycle=False)
    u = g.eigenvectors.double()[None]
    lam = g.eigenvalues.double()
    static = spectral_logits(u, lam.square()[None, None, None])[0, 0]
    query = spectral_logits(u, (torch.arange(1., 6.)[:, None] * lam.square())[None, None])[0, 0]
    def cycle_log_ratio(logits):
        a = logits.log_softmax(-1)
        return a[0, 1] + a[1, 2] + a[2, 0] - a[0, 2] - a[2, 1] - a[1, 0]
    assert abs(cycle_log_ratio(static)) < 1e-10
    assert abs(cycle_log_ratio(query)) > 1e-3


def test_input_validation():
    g = graph()
    g.adjacency[0, 1] = 0
    with pytest.raises(ValueError, match="undirected"):
        prepare_spectrum(g)
    with pytest.raises(ValueError, match="divisible"):
        Eigenformer(config(hidden_dim=15))
    with pytest.raises(ValueError, match="empty"):
        collate_graphs([])


def test_chebyshev_frequency_features():
    expected = torch.tensor([[1., -1., 1.], [1., 0., -1.], [1., 1., 1.]])
    torch.testing.assert_close(eigenvalue_features(torch.tensor([0., 1., 2.]), "chebyshev", 2), expected)
