"""The spectral cache: runs that start together on an empty cache all finish and leave one complete file."""
import multiprocessing
import pickle

import numpy as np
import torch

from eigenformer import train


def load(raw_dir, barrier, queue):
    torch.set_num_threads(1)
    barrier.wait()
    try:
        queue.put(len(train.load_zinc(raw_dir, "val")))
    except Exception as error:  # reported to the parent, which fails the test
        queue.put(repr(error))


def test_concurrent_first_runs_share_one_cache(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rng = np.random.default_rng(0)
    molecules = []
    for _ in range(1000):
        n = int(rng.integers(3, 7))
        upper = np.triu(rng.integers(0, 3, (n, n)), 1)
        molecules.append({"bond_type": upper + upper.T, "atom_type": rng.integers(0, 5, n),
                          "logP_SA_cycle_normalized": float(rng.normal())})
    with (raw / "val.pickle").open("wb") as stream:
        pickle.dump(molecules, stream)
    (raw / "val.index").write_text(",".join(str(i) for i in range(1000)))
    context = multiprocessing.get_context("spawn")
    writers = 4
    barrier, queue = context.Barrier(writers), context.Queue()
    processes = [context.Process(target=load, args=(raw, barrier, queue)) for _ in range(writers)]
    for process in processes:
        process.start()
    answers = [queue.get(timeout=120) for _ in processes]
    for process in processes:
        process.join(timeout=30)
    assert answers == [1000] * writers
    files = sorted(path.name for path in (tmp_path / "spectral_cache").iterdir())
    assert len(files) == 1 and files[0].startswith("val-") and files[0].endswith(".pt")
    cached = train.load_zinc(raw, "val")
    assert len(cached) == 1000
