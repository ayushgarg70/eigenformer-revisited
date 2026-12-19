"""Split the LRGB Peptides-func and Peptides-struct files into one file per split.

Source: the zips PyG's LRGBDataset downloads (https://www.dropbox.com/s/ycsq37q8sxs1ou8/peptidesfunc.zip and
https://www.dropbox.com/s/zgv4z8fcpmknhs8/peptidesstruct.zip; hashes in docs/DATA.md), kept in download/ and read
straight from the zip. Each `<name>/{train,val,test}.pt` holds the official LRGB split as a list of tuples (x, edge_attr,
edge_index, y):
- x: (n, 9) int64 OGB atom features; edge_attr: (e, 3) int64 OGB edge features; edge_index: (2, e) int64, both
  directions listed;
- y: (1, 10) float 0/1 labels (func) or (1, 11) float targets standardized to zero mean and unit variance over the
  whole dataset (struct), as in LRGB, GraphGPS and GRIT.
The two datasets share the same 15,535 molecules in the same split and order; only y differs.

This script writes `<name>/{train,val,test}.pt` and SHA256SUMS: a list of dicts {x uint8 (n, 9), edge_index int16
(2, e), edge_attr uint8 (e, 3), y float32 (10,) or (11,)} in the same order. Values are unchanged.
- **Test:** like train and val, test is loaded, format-checked (split size, shapes, index range, feature range,
  finite values) and re-serialized. No model scores it, and its contents are not summarized.
- **Training machines:** only train and val need to be copied to them.
- **Checks:** the script refuses to overwrite and asserts the official split sizes (10,873/2,331/2,331).

    python scripts/data/split_peptides.py
"""
import hashlib
import io
from pathlib import Path
import zipfile

import torch

HERE = Path(__file__).resolve().parents[2] / "data" / "peptides"
SIZES = (10873, 2331, 2331)
TARGETS = {"peptidesfunc": 10, "peptidesstruct": 11}
ATOM_LIMIT, EDGE_LIMIT = 256, 256  # stored as uint8; the OGB vocabularies are far smaller


def well_formed(item, targets: int) -> bool:
    if not (isinstance(item, tuple) and len(item) == 4):
        return False
    x, attr, edges, y = item
    n = len(x)
    return (n > 0 and x.dtype == torch.int64 and x.shape == (n, 9) and bool((x >= 0).all())
            and bool((x < ATOM_LIMIT).all()) and edges.ndim == 2 and edges.shape[0] == 2
            and attr.shape == (edges.shape[1], 3) and bool((attr >= 0).all()) and bool((attr < EDGE_LIMIT).all())
            and bool((edges >= 0).all()) and bool((edges < n).all()) and n < 32768
            and y.shape == (1, targets) and bool(torch.isfinite(y).all()))


def main():
    for name, targets in TARGETS.items():
        out = HERE / name
        if any((out / f"{s}.pt").exists() for s in ("train", "val", "test")):
            raise SystemExit(f"{name}: split files exist; refusing to overwrite")
        splits = []
        with zipfile.ZipFile(HERE / "download" / f"{name}.zip") as archive:
            for split in ("train", "val", "test"):
                splits.append(torch.load(io.BytesIO(archive.read(f"{name}/{split}.pt")), weights_only=True))
        if tuple(len(s) for s in splits) != SIZES:
            raise SystemExit(f"{name}: split sizes {[len(s) for s in splits]} differ from the official {SIZES}")
        out.mkdir(exist_ok=True)
        for split, items in zip(("train", "val", "test"), splits):
            if not all(well_formed(item, targets) for item in items):  # format check only
                raise SystemExit(f"{name}/{split}: a record is not in the expected format")
            records = [{"x": x.to(torch.uint8), "edge_index": edges.to(torch.int16), "edge_attr": attr.to(torch.uint8),
                        "y": y.reshape(-1).to(torch.float32).clone()} for x, attr, edges, y in items]
            torch.save(records, out / f"{split}.pt")
        sums = "".join(f"{hashlib.sha256((out / f'{s}.pt').read_bytes()).hexdigest()}  {s}.pt\n"
                       for s in ("train", "val", "test"))
        (out / "SHA256SUMS").write_text(sums)
        print(name, SIZES, "\n" + sums, end="")


if __name__ == "__main__":
    main()
