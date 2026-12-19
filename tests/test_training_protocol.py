import json
import sys

import pytest
import torch
from torch.utils.data import DataLoader

from eigenformer import Graph, collate_graphs, prepare_spectrum
from eigenformer import train


def tiny_graph(target):
    a = torch.tensor([[0., 1.], [1., 0.]])
    return prepare_spectrum(Graph(torch.tensor([0, 1]), a, a.long(), torch.tensor([target])))


def test_evaluation_is_sample_weighted_with_short_final_batch():
    class ZeroModel(torch.nn.Module):
        def forward(self, batch):
            return torch.zeros_like(batch["y"])
    loader = DataLoader([tiny_graph(x) for x in (1., 1., 10.)], batch_size=2,
                        collate_fn=collate_graphs)
    assert train.evaluate(ZeroModel(), loader, torch.device("cpu")) == 4.


@pytest.mark.parametrize("allow_test", [False, True])
def test_runner_selects_validation_checkpoint_and_opens_test_only_once(tmp_path, monkeypatch, allow_test):
    loads, evaluations, fit_splits, snapshots = [], [], [], []
    train_graphs = [tiny_graph(1.), tiny_graph(2.)]
    val_graphs = [tiny_graph(3.)]
    test_graphs = [tiny_graph(4.)]
    for split in ("train", "val", "test"):
        for extension in ("pickle", "index"):
            (tmp_path / f"{split}.{extension}").write_text("fixture")
    def load(raw_dir, split, *args):
        loads.append(split)
        return {"train": train_graphs, "val": val_graphs, "test": test_graphs}[split]
    def fit(model, loader, optimizer, device):
        fit_splits.append(loader.dataset)
        # A real optimizer update avoids scheduler-order warnings; exact weights
        # at validation and final testing establish checkpoint-selection behavior.
        optimizer.zero_grad()
        sum(p.sum() for p in model.parameters()).backward()
        optimizer.step()
        return 1.
    def evaluate(model, loader, device):
        evaluations.append(loader.dataset)
        weights = {k: v.clone() for k, v in model.state_dict().items()}
        if loader.dataset is test_graphs:
            for key in weights:
                torch.testing.assert_close(weights[key], snapshots[0][key])
            return .4
        snapshots.append(weights)
        return .1 if len(snapshots) == 1 else .9
    monkeypatch.setattr(train, "load_zinc", load)
    monkeypatch.setattr(train, "train_epoch", fit)
    monkeypatch.setattr(train, "evaluate", evaluate)
    argv = ["train", "--raw-dir", str(tmp_path), "--output", str(tmp_path / "run"),
            "--epochs", "2", "--layers", "1", "--hidden-dim", "8", "--heads", "2",
            "--filter-hidden", "4", "--rank", "2", "--threads", "1"]
    if allow_test:
        argv.append("--evaluate-test")
    monkeypatch.setattr(sys, "argv", argv)
    train.main()
    assert all(dataset is train_graphs for dataset in fit_splits)
    assert loads == (["train", "val", "test"] if allow_test else ["train", "val"])
    assert evaluations[:2] == [val_graphs, val_graphs]
    result = json.loads((tmp_path / "run/result.json").read_text())
    assert result["best_epoch"] == 1
    assert result["test_evaluations"] == int(allow_test)


def test_resume_refuses_changed_recipe_and_allows_operational_changes(tmp_path, monkeypatch):
    graphs = {"train": [tiny_graph(1.), tiny_graph(2.)], "val": [tiny_graph(3.)]}
    for split in ("train", "val"):
        for extension in ("pickle", "index"):
            (tmp_path / f"{split}.{extension}").write_text("fixture")
    monkeypatch.setattr(train, "load_zinc", lambda raw_dir, split, *args: graphs[split])
    base = ["train", "--raw-dir", str(tmp_path), "--output", str(tmp_path / "run"), "--epochs", "3",
            "--layers", "1", "--hidden-dim", "8", "--heads", "2", "--filter-hidden", "4", "--rank", "2",
            "--threads", "1"]
    def run(*extra):
        monkeypatch.setattr(sys, "argv", base + list(extra))
        train.main()
    with pytest.raises(SystemExit) as stopped:
        run("--stop-after-epoch", "1")
    assert stopped.value.code == 3
    first_metadata = (tmp_path / "run/metadata.json").read_text()
    for changed in (["--learning-rate", "0.01"], ["--epochs", "4"], ["--dropout", "0.1"], ["--norm", "batch-post"],
                    ["--evaluate-test"]):
        with pytest.raises(SystemExit) as refused:
            run("--resume", *changed)
        assert refused.value.code == 2  # argparse error: nothing was resumed
    (tmp_path / "val.index").write_text("changed data")
    with pytest.raises(SystemExit):
        run("--resume")
    (tmp_path / "val.index").write_text("fixture")
    run("--resume", "--threads", "2", "--workers", "0")  # operational changes are allowed
    assert json.loads((tmp_path / "run/result.json").read_text())["test_evaluations"] == 0
    assert (tmp_path / "run/metadata.json").read_text() == first_metadata  # original metadata is kept
    resumes = [json.loads(line) for line in (tmp_path / "run/resumes.jsonl").read_text().splitlines()]
    assert [r["from_epoch"] for r in resumes] == [1] and resumes[0]["threads"] == 2
    assert len((tmp_path / "run/epochs.jsonl").read_text().splitlines()) == 3
