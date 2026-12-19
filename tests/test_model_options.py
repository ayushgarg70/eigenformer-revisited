"""Model options: post-residual masked BatchNorm, per-head and deeper filters/pair maps, FFN ratio."""
from dataclasses import replace

import pytest
import torch

from eigenformer import Eigenformer, Graph, ModelConfig, collate_graphs, prepare_spectrum
from eigenformer.model import MaskedBatchNorm, PerHeadFilter


def graph(n=6, cycle=True):
    a = torch.zeros(n, n)
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = 1
    if cycle and n > 2:
        a[0, -1] = a[-1, 0] = 1
    return prepare_spectrum(Graph(torch.arange(n) % 3, a, a.long(), torch.tensor([0.])))


def config(**kwargs):
    return replace(ModelConfig(hidden_dim=16, heads=2, layers=2, filter_hidden=8, filter_rank=3,
                               filter_basis="chebyshev", conditioning="static"), **kwargs)


EARLIER_ALLOCATION = dict(filter_per_head=True, filter_layers=2, pair_layers=2, pair_hidden=6, ffn_ratio=1)
VARIANTS = [
    {"norm": "batch-post"},
    EARLIER_ALLOCATION,
    {**EARLIER_ALLOCATION, "norm": "batch-post"},
    {**EARLIER_ALLOCATION, "conditioning": "static-multi"},
    {**EARLIER_ALLOCATION, "conditioning": "query", "filter_basis": "raw"},
    {"filter_per_head": True, "filter_family": "affine"},
]


def trained_running_stats(model):
    """Give BatchNorm layers non-trivial running statistics, so eval mode is a real test."""
    model.train()
    with torch.no_grad():
        for _ in range(3):
            model(collate_graphs([graph(), graph(9, cycle=False), graph(5)]))
    return model.eval()


@pytest.mark.parametrize("variant", VARIANTS)
def test_permutation_equivariance(variant):
    torch.manual_seed(5)
    model = trained_running_stats(Eigenformer(config(pooling="node", **variant)))
    g = graph()
    p = torch.randperm(len(g.x))
    gp = prepare_spectrum(Graph(g.x[p], g.adjacency[p][:, p], g.edge_types[p][:, p], g.y))
    with torch.no_grad():
        torch.testing.assert_close(model(collate_graphs([g]))[:, p], model(collate_graphs([gp])),
                                   atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_eigenvector_sign_and_degenerate_basis_invariance(variant):
    torch.manual_seed(7)
    model = trained_running_stats(Eigenformer(config(**variant)))
    batch = collate_graphs([graph()])
    changed = {k: v.clone() for k, v in batch.items()}
    values = batch["eigenvalues"][0]
    for indices in [torch.where(torch.isclose(values, v, atol=1e-6))[0] for v in torch.unique(values)]:
        rotation = torch.linalg.qr(torch.randn(len(indices), len(indices))).Q
        changed["eigenvectors"][0, :, indices] = batch["eigenvectors"][0, :, indices] @ rotation
    changed["eigenvectors"] *= torch.tensor([-1., 1., -1., 1., -1., 1.])[None, None]
    with torch.no_grad():
        torch.testing.assert_close(model(batch), model(changed), atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_eval_prediction_independent_of_padding_and_other_graphs(variant):
    torch.manual_seed(1)
    model = trained_running_stats(Eigenformer(config(**variant)))
    g = graph(4, cycle=False)
    with torch.no_grad():
        alone = model(collate_graphs([g]))
        batched = model(collate_graphs([g, graph(11)]))[:1]
        padded = model(collate_graphs([g], pad_to=12))
    torch.testing.assert_close(alone, batched, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(alone, padded, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_finite_gradients_reach_every_parameter(variant):
    torch.manual_seed(19)
    model = Eigenformer(config(**variant))
    model(collate_graphs([graph(), graph(8, cycle=False)])).square().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    head_filters = [n for n, p in model.named_parameters() if ".attention.filter.heads." in n]
    if variant.get("filter_per_head"):
        assert head_filters and all(model.get_parameter(n).grad.abs().sum() > 0 for n in head_filters)


def test_masked_batchnorm_ignores_padding_in_training_statistics():
    torch.manual_seed(3)
    norm = MaskedBatchNorm(4).train()
    x = torch.randn(2, 5, 4)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool)
    garbage = x.clone()
    garbage[~mask] = 1e3  # padding values must not leak into the statistics
    out = norm(x, mask)
    torch.testing.assert_close(norm(garbage, mask)[mask], out[mask])
    assert out[~mask].abs().sum() == 0
    valid = x[mask]
    expected = (valid - valid.mean(0)) / torch.sqrt(valid.var(0, unbiased=False) + 1e-5)
    torch.testing.assert_close(out[mask], expected, atol=1e-5, rtol=1e-5)


def test_masked_batchnorm_running_statistics():
    norm = MaskedBatchNorm(3, momentum=0.5).train()
    x = torch.arange(12.).reshape(1, 4, 3)
    mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
    norm(x, mask)
    valid = x[mask]
    torch.testing.assert_close(norm.running_mean, 0.5 * valid.mean(0))
    torch.testing.assert_close(norm.running_var, 0.5 + 0.5 * valid.var(0, unbiased=True))
    norm.eval()
    before = norm.running_mean.clone()
    out = norm(x, mask)
    torch.testing.assert_close(norm.running_mean, before)  # eval never updates
    torch.testing.assert_close(out[mask], (valid - norm.running_mean) / torch.sqrt(norm.running_var + 1e-5))


def test_per_head_filters_are_independent_and_ordered_by_head():
    torch.manual_seed(11)
    model = Eigenformer(config(filter_per_head=True, filter_rank=2))
    attention = model.layers[0].attention
    assert isinstance(attention.filter, PerHeadFilter) and len(attention.filter.heads) == 2
    features = torch.randn(5, 9)
    out = attention.filter(features)
    torch.testing.assert_close(out[:, :2], attention.filter.heads[0](features))
    torch.testing.assert_close(out[:, 2:], attention.filter.heads[1](features))
    with torch.no_grad():
        attention.filter.heads[1][-1].weight.add_(1.0)
    torch.testing.assert_close(attention.filter(features)[:, :2], out[:, :2])


def test_shapes_and_parameter_counts():
    model = Eigenformer(config(**EARLIER_ALLOCATION))
    layer = model.layers[0]
    assert len(layer.attention.pair_maps[0]) == 5  # Linear, SiLU, Linear, SiLU, Linear
    assert layer.attention.pair_maps[0][0].out_features == 6
    assert len(layer.attention.filter.heads[0]) == 5
    assert layer.ffn[0].out_features == 16
    bn = Eigenformer(config(norm="batch-post"))
    assert isinstance(bn.layers[0].norm1, MaskedBatchNorm) and isinstance(bn.final_norm, torch.nn.Identity)


def test_defaults_reproduce_recorded_parameter_counts():
    shared = dict(hidden_dim=80, heads=4, layers=10, filter_hidden=24, filter_basis="chebyshev", filter_order=8)
    counts = {
        "static": dict(conditioning="static", filter_rank=1),
        "fm": dict(attention="fm", filter_rank=4, fm_pair_dim=20),
        "static-raw": dict(conditioning="static", filter_rank=1, filter_basis="raw"),
    }
    expected = {"static": 475681, "fm": 475881, "static-raw": 473761}  # from the recorded run metadata
    for name, options in counts.items():
        model = Eigenformer(ModelConfig(**{**shared, **options}))
        assert sum(p.numel() for p in model.parameters()) == expected[name]


def test_invalid_options():
    with pytest.raises(ValueError, match="norm"):
        Eigenformer(config(norm="group"))
    with pytest.raises(ValueError, match="filter_per_head"):
        Eigenformer(config(filter_per_head=True, attention="fm"))
    with pytest.raises(ValueError, match="positive"):
        Eigenformer(config(pair_layers=0))
