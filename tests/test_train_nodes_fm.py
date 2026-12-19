"""FM wrapper for the PATTERN/CLUSTER trainer: option split and node-level invariance."""
import torch

from eigenformer import Eigenformer, Graph, ModelConfig, prepare_spectrum
from eigenformer.train_nodes import collate_nodes
from eigenformer.train_nodes_fm import fm_options


def random_graph(n, generator, classes=2):
    a = (torch.rand(n, n, generator=generator) < 0.3).float().triu(1)
    a = (a + a.T).to(torch.uint8)
    x = torch.randint(0, 3, (n,), generator=generator)
    y = torch.randint(0, classes, (n,), generator=generator)
    return prepare_spectrum(Graph(x, a, a.clone(), y))


def test_fm_options_are_split_from_train_nodes_options():
    overrides, rest = fm_options(["--dataset", "cluster", "--fm-pair-dim", "12", "--rank", "4", "--seed", "1"])
    assert rest == ["--dataset", "cluster", "--rank", "4", "--seed", "1"]
    assert overrides == {"attention": "fm", "fm_pair_dim": 12, "fm_activation": "soft-sqrt", "fm_modulate": True,
                         "fm_endpoint_degrees": True, "fm_pair_values": True}


def test_fm_defaults_match_the_zinc_fm_model_except_pair_dim():
    overrides, _ = fm_options([])
    defaults = ModelConfig()
    for key in ("fm_activation", "fm_modulate", "fm_endpoint_degrees", "fm_pair_values", "fm_pair_dim"):
        assert overrides[key] == getattr(defaults, key)


def test_fm_node_outputs_are_permutation_equivariant_and_padding_independent():
    torch.manual_seed(0)
    config = ModelConfig(hidden_dim=16, heads=2, layers=2, filter_hidden=8, filter_rank=2, filter_basis="chebyshev",
                         norm="batch-post", node_vocab=3, edge_vocab=2, output_dim=2, pooling="node",
                         attention="fm", fm_pair_dim=4)
    model = Eigenformer(config).eval()
    g = torch.Generator().manual_seed(2)
    graph, other = random_graph(7, g), random_graph(11, g)
    perm = torch.randperm(7, generator=g)
    a = graph.adjacency[perm][:, perm]
    permuted = prepare_spectrum(Graph(graph.x[perm], a, a.clone(), graph.y[perm]))
    with torch.no_grad():
        out = model(collate_nodes([graph]))[0, :7]
        out_perm = model(collate_nodes([permuted]))[0, :7]
        out_padded = model(collate_nodes([graph, other]))[0, :7]
    assert torch.isfinite(out).all()
    assert torch.allclose(out[perm], out_perm, atol=1e-5)
    assert torch.allclose(out, out_padded, atol=1e-5)
