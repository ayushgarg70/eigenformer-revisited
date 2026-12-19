from dataclasses import replace

import pytest
import torch

from eigenformer import Eigenformer, Graph, ModelConfig, collate_graphs, prepare_spectrum
from eigenformer.model import FMSpectralAttention, fm_activation


def graph(n=6, cycle=True):
    a = torch.zeros(n, n)
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = 1
    if cycle and n > 2:
        a[0, -1] = a[-1, 0] = 1
    return prepare_spectrum(Graph(torch.arange(n) % 3, a, a.long(), torch.tensor([0.])))


def fm_config(**kwargs):
    return replace(ModelConfig(hidden_dim=16, heads=2, layers=2, filter_hidden=8, filter_rank=3,
                               filter_basis="chebyshev", attention="fm", fm_pair_dim=8), **kwargs)


VARIANTS = [
    {},
    {"fm_activation": "silu"},
    {"fm_activation": "legacy-signed-sqrt"},
    {"fm_modulate": False},
    {"fm_endpoint_degrees": False},
    {"fm_pair_values": False},
    {"degree_scaling": False},
    {"filter_family": "affine"},
]


@pytest.mark.parametrize("variant", VARIANTS)
def test_fm_permutation_equivariance(variant):
    torch.manual_seed(5)
    model = Eigenformer(fm_config(pooling="node", **variant)).eval()
    g = graph()
    p = torch.randperm(len(g.x))
    gp = prepare_spectrum(Graph(g.x[p], g.adjacency[p][:, p], g.edge_types[p][:, p], g.y))
    with torch.no_grad():
        first = model(collate_graphs([g]))
        second = model(collate_graphs([gp]))
    torch.testing.assert_close(first[:, p], second, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fm_eigenvector_sign_and_degenerate_basis_invariance(variant):
    torch.manual_seed(7)
    model = Eigenformer(fm_config(**variant)).eval()
    batch = collate_graphs([graph()])
    changed = {k: v.clone() for k, v in batch.items()}
    values = batch["eigenvalues"][0]
    groups = [torch.where(torch.isclose(values, v, atol=1e-6))[0] for v in torch.unique(values)]
    assert any(len(indices) > 1 for indices in groups)
    for indices in groups:
        rotation = torch.linalg.qr(torch.randn(len(indices), len(indices))).Q
        changed["eigenvectors"][0, :, indices] = batch["eigenvectors"][0, :, indices] @ rotation
    changed["eigenvectors"] *= torch.tensor([-1., 1., -1., 1., -1., 1.])[None, None]
    with torch.no_grad():
        torch.testing.assert_close(model(batch), model(changed), atol=2e-6, rtol=2e-5)


def test_fm_prediction_independent_of_padding_and_other_graphs():
    torch.manual_seed(1)
    model = Eigenformer(fm_config()).eval()
    g = graph(4, cycle=False)
    with torch.no_grad():
        alone = model(collate_graphs([g]))[0]
        batched = model(collate_graphs([g, graph(11)]))[0]
    torch.testing.assert_close(alone, batched, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("kind", ["soft-sqrt", "silu"])
def test_fm_activation_is_continuous_with_bounded_slope(kind):
    t = torch.linspace(-3, 3, 600001, dtype=torch.float64)
    y = fm_activation(t, kind)
    slope = (y[1:] - y[:-1]).abs() / (t[1:] - t[:-1])
    assert slope.max() <= 1.1 + 1e-9


def test_legacy_activation_jumps_at_zero():
    eps = torch.tensor([-1e-12, 1e-12], dtype=torch.float64)
    jump = (fm_activation(eps, "legacy-signed-sqrt")[1] - fm_activation(eps, "legacy-signed-sqrt")[0]).item()
    assert jump > 1e-4


def test_affine_filter_family_gives_identity_plus_laplacian_kernels():
    torch.manual_seed(3)
    attention = FMSpectralAttention(fm_config(filter_family="affine")).double()
    g = graph(7, cycle=False)
    batch = collate_graphs([g])
    u = batch["eigenvectors"].double()
    lam = batch["eigenvalues"].double()
    laplacian = u[0] @ torch.diag(lam[0]) @ u[0].T
    kernels = attention.kernels(lam, u)[0]
    weight, bias = attention.filter.weight[:, 0], attention.filter.bias
    for r in range(kernels.shape[-1]):
        expected = bias[r] * torch.eye(7, dtype=torch.float64) + weight[r] * laplacian
        torch.testing.assert_close(kernels[..., r], expected)


def test_matched_budget_parameter_counts():
    base = ModelConfig(hidden_dim=64, heads=4, layers=4, filter_hidden=24, filter_basis="chebyshev",
                       filter_order=8)
    static = Eigenformer(replace(base, conditioning="static", filter_rank=1))
    fm = Eigenformer(replace(base, attention="fm", filter_rank=4, fm_pair_dim=16))
    assert sum(p.numel() for p in static.parameters()) == 127489
    assert sum(p.numel() for p in fm.parameters()) == 127057
