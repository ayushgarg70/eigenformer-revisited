"""The evaluation script: a test score needs a passed validation check of the same weights, and is given once."""
from dataclasses import asdict
import json
import sys

import pytest
import torch

from eigenformer import evaluate
from eigenformer.data import Graph, prepare_spectrum
from eigenformer.model import Eigenformer, ModelConfig


def graphs(seed: int) -> list[Graph]:
    generator = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(6):
        n = int(torch.randint(4, 8, (1,), generator=generator))
        upper = torch.triu((torch.rand(n, n, generator=generator) < 0.5).float(), 1)
        adjacency = upper + upper.T
        out.append(prepare_spectrum(Graph(torch.randint(0, 5, (n,), generator=generator), adjacency,
                                          adjacency.long(), torch.randn(1, generator=generator))))
    return out


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A finished ZINC-style run folder whose recorded validation score is the true one."""
    torch.manual_seed(0)
    config = ModelConfig(hidden_dim=16, heads=2, layers=1, filter_hidden=8, conditioning="static", filter_rank=1)
    model = Eigenformer(config).eval()
    splits = {"val": graphs(1), "test": graphs(2)}
    opened = []
    monkeypatch.setattr(evaluate, "load_split", lambda metadata, raw_dir, split: (opened.append(split), splits[split])[1])
    metadata = {"model": asdict(config), "parameters": sum(p.numel() for p in model.parameters()), "args": {"batch_size": 4}}
    with torch.no_grad():
        validation = evaluate.score(model, metadata, splits["val"])
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    (tmp_path / "result.json").write_text(json.dumps({"best_epoch": 3, "best_validation_mae": validation,
                                                      "test_mae": None, "test_evaluations": 0}))
    torch.save(model.state_dict(), tmp_path / "best.pt")

    def call(split):
        monkeypatch.setattr(sys, "argv", ["evaluate", str(tmp_path), "--raw-dir", str(tmp_path), "--split", split, "--threads", "1"])
        evaluate.main()

    return tmp_path, call, opened


def test_test_needs_a_passed_validation_check(run):
    folder, call, opened = run
    with pytest.raises(SystemExit, match="Run --split val first"):
        call("test")
    assert opened == [] and not (folder / "test_result.json").exists()


def test_one_test_evaluation_of_the_checked_weights(run):
    folder, call, opened = run
    call("val")
    check = json.loads((folder / "validation_check.json").read_text())
    assert abs(check["difference"]) < 1e-6 and check["selected_epoch"] == 3
    call("test")
    written = json.loads((folder / "test_result.json").read_text())
    assert written["checkpoint_sha256"] == check["checkpoint_sha256"] and written["selected_epoch"] == 3
    with pytest.raises(SystemExit, match="No second test evaluation"):
        call("test")
    assert opened == ["val", "test"]


def test_changed_weights_void_the_validation_check(run):
    folder, call, opened = run
    call("val")
    state = torch.load(folder / "best.pt", weights_only=True)
    torch.save({k: v + 0.5 if v.is_floating_point() else v for k, v in state.items()}, folder / "best.pt")
    with pytest.raises(SystemExit, match="Run --split val first"):
        call("test")
    with pytest.raises(SystemExit, match="exceeds"):  # and the changed weights do not pass the check either
        call("val")
    assert not (folder / "validation_check.json").exists() and "test" not in opened


def test_a_run_the_trainer_already_tested_is_refused(run):
    folder, call, opened = run
    call("val")
    result = json.loads((folder / "result.json").read_text())
    (folder / "result.json").write_text(json.dumps({**result, "test_mae": 0.1, "test_evaluations": 1}))
    with pytest.raises(SystemExit, match="already holds a test score"):
        call("test")
    assert "test" not in opened
