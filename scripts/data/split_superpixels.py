"""Split the PyG benchmarking-gnns MNIST/CIFAR10 superpixel files into one file per split.

Source: https://data.pyg.org/datasets/benchmarking-gnns/{MNIST,CIFAR10}_v2.zip (hashes in docs/DATA.md), read
straight from the zip. Each `<NAME>_v2.pt` holds the official (train, val, test) tuple of lists of dicts {x pixel
intensity (MNIST, 1 channel) or RGB (CIFAR10, 3 channels), pos superpixel centre, y class, edge_index of the
directed 8-nearest-neighbour graph, edge_attr}.

This script writes `<NAME>/{train,val,test}.pt` and SHA256SUMS with the same dicts in the same order. Values are
unchanged; y becomes a uint8 scalar tensor and edge_index int16.
- **Test:** like train and val, test is loaded, format-checked (split size, shapes, index range, finite values,
  class range) and re-serialized. No model scores it, and its contents are not summarized.
- **Training machines:** only train and val need to be copied to them.
- **Checks:** the script refuses to overwrite and asserts the official split sizes.

    python scripts/data/split_superpixels.py
"""
import hashlib
import io
from pathlib import Path
import zipfile

import torch

HERE = Path(__file__).resolve().parents[2] / "data" / "superpixels"
SIZES = {"MNIST": (55000, 5000, 10000), "CIFAR10": (45000, 5000, 10000)}
CHANNELS = {"MNIST": 1, "CIFAR10": 3}


def well_formed(item: dict, channels: int) -> bool:
    x, pos, edges, attr = item["x"], item["pos"], item["edge_index"], item["edge_attr"]
    n = len(x)
    return (n > 0 and x.shape == (n, channels) and pos.shape == (n, 2) and edges.ndim == 2 and edges.shape[0] == 2
            and attr.shape == (edges.shape[1],) and bool((edges >= 0).all()) and bool((edges < n).all())
            and not bool((edges[0] == edges[1]).any()) and all(bool(torch.isfinite(t).all()) for t in (x, pos, attr))
            and isinstance(item["y"], int) and 0 <= item["y"] < 10)


def main():
    for name, sizes in SIZES.items():
        out = HERE / name
        if any((out / f"{s}.pt").exists() for s in ("train", "val", "test")):
            raise SystemExit(f"{name}: split files exist; refusing to overwrite")
        with zipfile.ZipFile(HERE / f"{name}_v2.zip") as archive:
            splits = torch.load(io.BytesIO(archive.read(f"{name}_v2.pt")), weights_only=True)
        if tuple(len(s) for s in splits) != sizes:
            raise SystemExit(f"{name}: split sizes {[len(s) for s in splits]} differ from the official {sizes}")
        out.mkdir(exist_ok=True)
        for split, items in zip(("train", "val", "test"), splits):
            if not all(well_formed(item, CHANNELS[name]) for item in items):  # format check only
                raise SystemExit(f"{name}/{split}: a record is not in the expected format")
            records = [{"x": item["x"], "pos": item["pos"], "y": torch.tensor(item["y"], dtype=torch.uint8),
                        "edge_index": item["edge_index"].to(torch.int16), "edge_attr": item["edge_attr"]}
                       for item in items]
            torch.save(records, out / f"{split}.pt")
        sums = "".join(f"{hashlib.sha256((out / f'{s}.pt').read_bytes()).hexdigest()}  {s}.pt\n"
                       for s in ("train", "val", "test"))
        (out / "SHA256SUMS").write_text(sums)
        print(name, sizes, "\n" + sums, end="")


if __name__ == "__main__":
    main()
