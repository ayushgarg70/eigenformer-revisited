"""The filter analysis: polynomial fits and the per-head filters of static and feature-modulated models."""
import torch

from eigenformer.filters import DEGREES, chebyshev_design, filter_values, project, unexplained
from eigenformer.model import Eigenformer, ModelConfig


def config(**overrides) -> ModelConfig:
    base = dict(hidden_dim=16, heads=4, layers=2, filter_hidden=8, conditioning="static", filter_rank=1)
    return ModelConfig(**{**base, **overrides})


def test_design_is_a_polynomial_basis():
    values = torch.linspace(0, 2, 50, dtype=torch.float64)
    design = chebyshev_design(values, 3)
    assert design.shape == (50, 4)
    assert torch.linalg.matrix_rank(design) == 4
    assert torch.allclose(design[:, 2], 2 * (values - 1) ** 2 - 1)


def test_unexplained_share_recovers_the_degree():
    values = torch.linspace(0, 2, 400, dtype=torch.float64)
    line = 0.3 - 2 * values
    parabola = (1 - values) ** 2
    shares = unexplained(torch.stack([line, 3 * line], 1), values)
    assert all(shares[d] < 1e-20 for d in DEGREES)
    shares = unexplained(parabola[:, None], values)
    assert shares[1] > 0.99  # a parabola centred on the interval has no linear part
    assert shares[2] < 1e-20
    mixed = unexplained(torch.stack([line, parabola], 1), values)
    assert 0 < mixed[1] < shares[1]  # pooled over filters, weighted by their variance


def test_affine_filters_are_straight_lines():
    torch.manual_seed(0)
    settings = config(filter_family="affine")
    model = Eigenformer(settings).eval()
    values = torch.rand(300, dtype=torch.float64) * 2
    filters = torch.cat(filter_values(model, settings, values.float()), 1)
    assert filters.shape == (300, settings.layers * settings.heads)
    assert unexplained(filters, values)[1] < 1e-9


def test_filter_shapes_by_attention_type():
    values = torch.linspace(0, 2, 20)
    cases = ((dict(filter_basis="chebyshev"), 4),  # static: one filter per head
             (dict(filter_basis="raw", filter_rank=3), 4),  # static mixture of three, still one per head
             (dict(conditioning="query", filter_rank=3), 12),  # every component of every head
             (dict(attention="fm", filter_rank=4), 4), (dict(attention="fm", filter_rank=6), 6))  # the shared bank
    for overrides, channels in cases:
        settings = config(**overrides)
        layers = filter_values(Eigenformer(settings).eval(), settings, values)
        assert len(layers) == settings.layers
        assert all(layer.shape == (20, channels) for layer in layers)


def test_projection_makes_every_filter_a_line_and_keeps_affine_models():
    values = torch.rand(500, dtype=torch.float64) * 2
    for overrides in (dict(filter_basis="chebyshev"), dict(filter_basis="raw"), dict(attention="fm", filter_basis="chebyshev")):
        torch.manual_seed(1)
        settings = config(**overrides)
        model = Eigenformer(settings).eval()
        before = torch.cat(filter_values(model, settings, values.float()), 1)
        assert unexplained(before, values)[1] > 1e-6
        project(model, settings, values)
        after = torch.cat(filter_values(model, settings, values.float()), 1)
        assert after.shape == before.shape
        assert unexplained(after, values)[1] < 1e-9
        # The line is the least-squares fit: the residual has no constant or linear part left.
        design = chebyshev_design(values, 1)
        assert (design.T @ (before - after)).abs().max() < 1e-3 * len(values)
    torch.manual_seed(2)
    settings = config(filter_family="affine")
    model = Eigenformer(settings).eval()
    before = torch.cat(filter_values(model, settings, values.float()), 1)
    project(model, settings, values)
    assert torch.allclose(torch.cat(filter_values(model, settings, values.float()), 1), before, atol=1e-5)
