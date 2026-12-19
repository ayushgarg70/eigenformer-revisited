"""Residual pair stream for FM: exact reduction to plain FM, invariances, and the trainer wrapper."""
from dataclasses import replace
import json
import sys

import pytest
import torch

from eigenformer import Eigenformer, Graph, ModelConfig, collate_graphs, prepare_spectrum
from eigenformer import train, train_pair_stream
from eigenformer.pair_stream import PairStreamConfig, PairStreamEigenformer


def graph(n=6, cycle=True, target=0.):
    a = torch.zeros(n, n)
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = 1
    if cycle and n > 2:
        a[0, -1] = a[-1, 0] = 1
    return prepare_spectrum(Graph(torch.arange(n) % 3, a, a.long(), torch.tensor([target])))


def config(**kwargs):
    return replace(ModelConfig(hidden_dim=16, heads=2, layers=3, filter_hidden=8, filter_rank=3,
                               filter_basis="chebyshev", attention="fm", fm_pair_dim=8,
                               norm="batch-post", attention_dropout=0.2), **kwargs)


def zinc_fm_config(**kwargs):
    """The 500K ZINC FM configuration with post-residual BatchNorm."""
    return replace(ModelConfig(hidden_dim=80, heads=4, layers=10, filter_hidden=24, filter_rank=4,
                               filter_basis="chebyshev", filter_order=8, conditioning="static",
                               attention="fm", fm_pair_dim=20, norm="batch-post",
                               attention_dropout=0.2, dropout=0.0), **kwargs)


def active(model, seed=0):
    """Give the stream nonzero BatchNorm scales and statistics, as after training."""
    generator = torch.Generator().manual_seed(seed)
    for norm in model.stream_norm:
        with torch.no_grad():
            norm.weight.copy_(torch.randn(norm.weight.shape, generator=generator))
            norm.bias.copy_(torch.randn(norm.bias.shape, generator=generator))
            norm.running_mean.copy_(torch.randn(norm.running_mean.shape, generator=generator))
            norm.running_var.copy_(torch.rand(norm.running_var.shape, generator=generator) + 0.5)
    return model


def test_parameter_counts_for_both_stage_arms():
    plain = sum(p.numel() for p in Eigenformer(zinc_fm_config()).parameters())
    stream = sum(p.numel() for p in PairStreamEigenformer(zinc_fm_config()).parameters())
    edges = sum(p.numel() for p in Eigenformer(zinc_fm_config(hidden_dim=64, edge_updates=True)).parameters())
    assert (plain, stream, edges) == (475721, 479861, 469833)
    assert stream - plain == 9 * (20 * 20 + 20 + 2 * 20)


def test_base_weights_and_later_random_draws_match_plain_fm_at_the_same_seed():
    torch.manual_seed(3)
    plain = Eigenformer(config())
    after_plain = torch.rand(4)
    torch.manual_seed(3)
    stream = PairStreamEigenformer(config())
    after_stream = torch.rand(4)
    torch.testing.assert_close(after_plain, after_stream, atol=0, rtol=0)
    state = stream.state_dict()
    for name, value in plain.state_dict().items():
        torch.testing.assert_close(state[name], value, atol=0, rtol=0)
    extra = sorted(set(state) - set(plain.state_dict()))
    assert extra and all(name.startswith(("stream_proj.", "stream_norm.")) for name in extra)


@pytest.mark.parametrize("training", [False, True])
def test_initial_function_is_exactly_plain_fm(training):
    torch.manual_seed(11)
    plain = Eigenformer(config(attention_dropout=0.0)).train(training)
    torch.manual_seed(11)
    stream = PairStreamEigenformer(config(attention_dropout=0.0)).train(training)
    batch = collate_graphs([graph(4, cycle=False), graph(7), graph(5)])
    first, second = plain(batch), stream(batch)
    torch.testing.assert_close(first, second, atol=0, rtol=0)


def test_active_stream_changes_the_output_and_every_stream_weight_gets_a_gradient():
    torch.manual_seed(2)
    model = active(PairStreamEigenformer(config())).eval()
    torch.manual_seed(2)
    plain = Eigenformer(config()).eval()
    batch = collate_graphs([graph(5), graph(7)])
    output = model(batch)
    assert (output - plain(batch)).abs().max() > 1e-4
    output.sum().backward()
    for name, parameter in model.named_parameters():
        if name.startswith("stream_"):
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name


def test_zero_scale_stream_still_receives_a_gradient_at_initialization():
    torch.manual_seed(4)
    model = PairStreamEigenformer(config()).train()
    model(collate_graphs([graph(5), graph(7)])).sum().backward()
    assert all(norm.weight.grad.abs().sum() > 0 for norm in model.stream_norm)


def test_stream_permutation_equivariance():
    torch.manual_seed(5)
    model = active(PairStreamEigenformer(config(pooling="node"))).eval()
    g = graph()
    p = torch.randperm(len(g.x))
    gp = prepare_spectrum(Graph(g.x[p], g.adjacency[p][:, p], g.edge_types[p][:, p], g.y))
    with torch.no_grad():
        first = model(collate_graphs([g]))
        second = model(collate_graphs([gp]))
    torch.testing.assert_close(first[:, p], second, atol=2e-6, rtol=2e-5)


def test_stream_eigenvector_sign_and_degenerate_basis_invariance():
    torch.manual_seed(7)
    model = active(PairStreamEigenformer(config())).eval()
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


def test_stream_prediction_independent_of_padding_and_other_graphs_in_evaluation():
    torch.manual_seed(1)
    model = active(PairStreamEigenformer(config())).eval()
    g = graph(4, cycle=False)
    with torch.no_grad():
        alone = model(collate_graphs([g]))[0]
        batched = model(collate_graphs([g, graph(11)]))[0]
        padded = model(collate_graphs([g], pad_to=9))[0]
    torch.testing.assert_close(alone, batched, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(alone, padded, atol=2e-6, rtol=2e-5)


def test_stream_statistics_ignore_padding_in_training():
    torch.manual_seed(6)
    model = active(PairStreamEigenformer(config(attention_dropout=0.0))).train()
    graphs = [graph(4, cycle=False), graph(6)]
    first = model(collate_graphs(graphs))
    means = [norm.running_mean.clone() for norm in model.stream_norm]
    torch.manual_seed(6)
    other = active(PairStreamEigenformer(config(attention_dropout=0.0))).train()
    second = other(collate_graphs(graphs, pad_to=10))
    torch.testing.assert_close(first, second, atol=2e-6, rtol=2e-5)
    for norm, mean in zip(other.stream_norm, means):
        torch.testing.assert_close(norm.running_mean, mean, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("bad", [{"attention": "spectral"}, {"norm": "layer-pre"}, {"edge_updates": True},
                                 {"layers": 1}])
def test_unsupported_configurations_are_refused(bad):
    with pytest.raises(ValueError):
        PairStreamEigenformer(config(**bad))


def test_existing_edge_updates_run_with_fm_and_batch_norm():
    torch.manual_seed(8)
    model = Eigenformer(config(edge_updates=True))
    batch = collate_graphs([graph(5), graph(7)])
    output = model(batch)
    assert torch.isfinite(output).all()
    output.sum().backward()
    assert model.layers[0].edge_mlp[0].weight.grad.abs().sum() > 0
    assert model.layers[-1].edge_mlp is None


def test_trainer_wrapper_records_the_stream_and_restores_the_trainer(tmp_path, monkeypatch):
    graphs = {"train": [graph(4, False, 1.), graph(5, True, 2.), graph(6, True, 0.5)],
              "val": [graph(5, False, 3.), graph(4, True, 1.5)]}
    for split in ("train", "val"):
        for extension in ("pickle", "index"):
            (tmp_path / f"{split}.{extension}").write_text("fixture")
    monkeypatch.setattr(train, "load_zinc", lambda raw_dir, split, *args: graphs[split])
    monkeypatch.setattr(sys, "argv", [
        "train", "--raw-dir", str(tmp_path), "--output", str(tmp_path / "run"), "--epochs", "3",
        "--layers", "3", "--hidden-dim", "16", "--heads", "2", "--filter-hidden", "8", "--rank", "3",
        "--filter-basis", "chebyshev", "--conditioning", "static", "--attention", "fm",
        "--fm-pair-dim", "8", "--norm", "batch-post", "--batch-size", "2", "--threads", "1"])
    train_pair_stream.main()
    assert (train.ModelConfig, train.Eigenformer) == (ModelConfig, Eigenformer)
    metadata = json.loads((tmp_path / "run/metadata.json").read_text())
    assert metadata["model"]["pair_stream"] is True
    plain = sum(p.numel() for p in Eigenformer(ModelConfig(**{
        k: v for k, v in metadata["model"].items() if k != "pair_stream"})).parameters())
    assert metadata["parameters"] == plain + 2 * (8 * 8 + 8 + 2 * 8)
    result = json.loads((tmp_path / "run/result.json").read_text())
    assert result["test_evaluations"] == 0 and result["test_mae"] is None
    state = torch.load(tmp_path / "run/best.pt", map_location="cpu", weights_only=True)
    model = PairStreamEigenformer(PairStreamConfig(**metadata["model"]))
    model.load_state_dict(state)
    assert any(norm.weight.abs().sum() > 0 for norm in model.stream_norm)  # training moved the scales
