"""Node-classification trainer for PATTERN/CLUSTER: loss, metric, padding and invariance."""
import torch
import torch.nn.functional as F

from eigenformer import Eigenformer, Graph, ModelConfig, prepare_spectrum
from eigenformer.train_nodes import collate_nodes, evaluate, weighted_cross_entropy


def random_graph(n, generator, classes=2):
    a = (torch.rand(n, n, generator=generator) < 0.3).float().triu(1)
    a = (a + a.T).to(torch.uint8)
    x = torch.randint(0, 3, (n,), generator=generator)
    y = torch.randint(0, classes, (n,), generator=generator)
    return prepare_spectrum(Graph(x, a, a.clone(), y))


def test_weighted_cross_entropy_matches_torch_with_gps_weights():
    g = torch.Generator().manual_seed(0)
    logits, labels = torch.randn(50, 3, generator=g), torch.randint(0, 3, (50,), generator=g)
    labels[labels == 2] = 1  # one class absent, as in small batches
    counts = torch.bincount(labels, minlength=3)
    weight = (labels.numel() - counts).float() / labels.numel() * (counts > 0).float()
    expected = F.cross_entropy(logits, labels, weight=weight)
    padded = torch.cat([labels, torch.full((7,), -1)])
    got = weighted_cross_entropy(torch.cat([logits, torch.randn(7, 3, generator=g)]), padded, 3)
    assert torch.allclose(got, expected, atol=1e-6)


def test_collate_pads_labels_with_minus_one_and_keeps_order():
    g = torch.Generator().manual_seed(1)
    graphs = [random_graph(5, g), random_graph(8, g)]
    batch = collate_nodes(graphs)
    assert batch["y"].shape == (2, 8)
    assert torch.equal(batch["y"][0, :5], graphs[0].y) and (batch["y"][0, 5:] == -1).all()
    assert torch.equal(batch["y"][1], graphs[1].y)
    assert batch["adjacency"].dtype == torch.float32 and batch["edge_types"].dtype == torch.long


class Oracle(torch.nn.Module):
    """Predicts a fixed per-node class from the node feature: lets the metric be checked by hand."""
    def forward(self, batch):
        return F.one_hot(batch["x"].clamp_max(1), 2).float()


def test_sbm_accuracy_is_mean_per_class_recall_over_the_split():
    x = torch.tensor([0, 0, 0, 1, 1, 0])  # predictions: 0,0,0,1,1,0
    y = torch.tensor([0, 0, 1, 1, 1, 1])  # class 0 recall 2/2, class 1 recall 2/4
    a = torch.zeros(6, 6, dtype=torch.uint8)
    a[0, 1] = a[1, 0] = 1
    graph = prepare_spectrum(Graph(x, a, a.clone(), y))
    loader = [collate_nodes([graph])]
    assert abs(evaluate(Oracle(), loader, torch.device("cpu"), 2) - 75.0) < 1e-9


def test_node_outputs_are_permutation_equivariant_and_padding_independent():
    torch.manual_seed(0)
    config = ModelConfig(hidden_dim=16, heads=2, layers=2, filter_hidden=8, filter_rank=1, filter_basis="chebyshev",
                         conditioning="static", norm="batch-post", node_vocab=3, edge_vocab=2, output_dim=2,
                         pooling="node")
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
    assert torch.allclose(out[perm], out_perm, atol=1e-5)
    assert torch.allclose(out, out_padded, atol=1e-5)


class Constant(torch.nn.Module):
    """Returns fixed logits per node: lets nonfinite values be placed on labelled or padded nodes."""
    def __init__(self, logits):
        super().__init__()
        self.logits = logits

    def forward(self, batch):
        return self.logits


def _labelled_batch():
    a = torch.zeros(4, 4, dtype=torch.uint8)
    a[0, 1] = a[1, 0] = 1
    graph = prepare_spectrum(Graph(torch.zeros(4, dtype=torch.long), a, a.clone(), torch.tensor([0, 0, 1, 1])))
    other = prepare_spectrum(Graph(torch.zeros(6, dtype=torch.long), torch.zeros(6, 6, dtype=torch.uint8),
                                   torch.zeros(6, 6, dtype=torch.uint8), torch.tensor([0, 1, 0, 1, 0, 1])))
    return collate_nodes([graph, other])  # graph 0 is padded from 4 to 6 nodes


def test_evaluate_rejects_nonfinite_logits_on_labelled_nodes():
    import pytest
    batch = _labelled_batch()
    for bad in (float("nan"), float("inf"), float("-inf")):
        logits = torch.zeros(2, 6, 2)
        logits[0, 2, 1] = bad
        with pytest.raises(FloatingPointError):
            evaluate(Constant(logits), [batch], torch.device("cpu"), 2)


def test_evaluate_ignores_nonfinite_logits_on_padding():
    batch = _labelled_batch()
    logits = torch.zeros(2, 6, 2)
    logits[..., 0] = 1.0  # predict class 0 everywhere: recall 1 for class 0, 0 for class 1
    logits[0, 4:] = float("nan")  # padding of graph 0
    assert abs(evaluate(Constant(logits), [batch], torch.device("cpu"), 2) - 50.0) < 1e-9
