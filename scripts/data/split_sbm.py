"""Split the PyG benchmarking-gnns PATTERN/CLUSTER files into one file per split.

Source: https://data.pyg.org/datasets/benchmarking-gnns/{PATTERN,CLUSTER}_v2.zip (hashes in docs/DATA.md).
Each `<NAME>_v2.pt` holds the official (train, val, test) tuple of lists of dicts {x one-hot, y node labels,
edge_index}.

This script writes `<NAME>/{train,val,test}.pt` and SHA256SUMS with the same dicts in the same order. Node
features become integer indices (argmax of the one-hot), and nothing else changes.
- **Test:** like train and val, test is loaded, format-checked (split size, one-hot features) and
  re-serialized. No model scores it, and its contents are not summarized.
- **Training machines:** only train and val need to be copied to them.
- **Checks:** the script refuses to overwrite and asserts the official split sizes.

    python scripts/data/split_sbm.py
"""
import hashlib
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[2] / "data" / "sbm"
SIZES = {"PATTERN": (10000, 2000, 2000), "CLUSTER": (10000, 1000, 1000)}


def main():
    for name, sizes in SIZES.items():
        out = HERE / name
        if any((out / f"{s}.pt").exists() for s in ("train", "val", "test")):
            raise SystemExit(f"{name}: split files exist; refusing to overwrite")
        splits = torch.load(out / f"{name}_v2.pt", weights_only=True)
        if tuple(len(s) for s in splits) != sizes:
            raise SystemExit(f"{name}: split sizes {[len(s) for s in splits]} differ from the official {sizes}")
        for split, items in zip(("train", "val", "test"), splits):
            if not all(bool((item["x"].sum(-1) == 1).all()) and bool(((item["x"] == 0) | (item["x"] == 1)).all())
                       for item in items):  # format check only: features must be exactly one-hot
                raise SystemExit(f"{name}/{split}: node features are not one-hot")
            records = [{"x": item["x"].argmax(-1).to(torch.uint8), "y": item["y"].to(torch.uint8),
                        "edge_index": item["edge_index"].to(torch.int16)} for item in items]
            torch.save(records, out / f"{split}.pt")
        sums = "".join(f"{hashlib.sha256((out / f'{s}.pt').read_bytes()).hexdigest()}  {s}.pt\n"
                       for s in ("train", "val", "test"))
        (out / "SHA256SUMS").write_text(sums)
        print(name, sizes, "\n" + sums, end="")


if __name__ == "__main__":
    main()
