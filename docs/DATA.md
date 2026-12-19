# Data

Every experiment uses the official splits of public benchmarks. Nothing is redistributed here. Each section gives
the source, where to put the files and the script that prepares them. All paths are relative to the repository
root, and `data/` is ignored by git.

The preparation scripts below write all three splits. During training only `train` and `val` are read: the
trainers for PATTERN, CLUSTER, MNIST, CIFAR10 and the Peptides tasks have no way to read a test file, and the
ZINC trainer reads one only with `--evaluate-test`, which no recorded run used. Otherwise test files are read by `eigenformer.evaluate`, once per checkpoint
(see [EVALUATION.md](EVALUATION.md)).

Runs that start together on an empty cache each compute it and the first to finish writes it; the others
replace it with an identical file.

For each graph the trainers compute the full eigendecomposition of the symmetric normalized Laplacian once and
cache it in `data/<benchmark>/spectral_cache/`. The cache key includes a hash of the source file, so a changed
file is never read from a stale cache.

## ZINC (12k subset)

The subset of Dwivedi et al., *Benchmarking Graph Neural Networks*: 10,000 training, 1,000 validation and
1,000 test molecules. These are the files the PyTorch Geometric `ZINC(subset=True)` loader downloads.

1. Download `molecules.zip` from `https://www.dropbox.com/s/feo9qle74kg48gy/molecules.zip?dl=1`
   (SHA-256 `e20fea87d969d9897ced69f28948accb3a22528afd449ca778031a17ef5ed9b6`).
2. Extract `molecules/{train,val,test}.pickle` into `data/zinc/raw/`.
3. Download the three index files into the same folder from
   `https://raw.githubusercontent.com/graphdeeplearning/benchmarking-gnns/master/data/molecules/{train,val,test}.index`.

| File | SHA-256 |
|---|---|
| `train.index` | `575d6acd72ac207a95947e2bdd16411ef6fc3faa88c2f55a2c496ea43022a6d8` |
| `val.index` | `fe48c38157f0d38e7fc441903a143392eda080511a79e8fb8f60f5c1b0a9c164` |
| `test.index` | `6aa50d98976044fb36089afef5b4c991b429ca1c8e009d33a0319e42a2d9b525` |

No preparation script is needed. Node features are atom types, edge types are the three ZINC edge categories and
the target is the constrained solubility.

## PATTERN and CLUSTER

1. Download `PATTERN_v2.zip` and `CLUSTER_v2.zip` from `https://data.pyg.org/datasets/benchmarking-gnns/`.
2. Extract `PATTERN_v2.pt` into `data/sbm/PATTERN/` and `CLUSTER_v2.pt` into `data/sbm/CLUSTER/`.
3. Run `python scripts/data/split_sbm.py`. It writes `train.pt`, `val.pt`, `test.pt` and `SHA256SUMS` in each folder
   and refuses to overwrite existing files.

| File | SHA-256 |
|---|---|
| `PATTERN_v2.zip` | `68333cb01e4f4d569bed55b1a34c685cba4524d4f87a434139754613451fb953` |
| `CLUSTER_v2.zip` | `40889e567867d9af4f767d62a208dc047bfc77b3e046f24d6b9e067f7692e09d` |

## MNIST and CIFAR10 superpixels

1. Download `MNIST_v2.zip` and `CIFAR10_v2.zip` from `https://data.pyg.org/datasets/benchmarking-gnns/` into
   `data/superpixels/`. Leave them zipped.
2. Run `python scripts/data/split_superpixels.py`.

| File | SHA-256 |
|---|---|
| `MNIST_v2.zip` | `fb8285ddade5578cd8676b6c537803cc9afa6fae68582970f0e3e507211cd482` |
| `CIFAR10_v2.zip` | `00e4892cc799a383b91bdbe08fe4c10eec88113db9a7e754ff38df3f9fb7d273` |

The source graphs are directed 8-nearest-neighbour graphs. The trainer makes them undirected by taking the union
of both directions.

## Peptides-func and Peptides-struct

1. Download `peptidesfunc.zip` and `peptidesstruct.zip`, the files the PyTorch Geometric `LRGBDataset` loader
   downloads (`https://www.dropbox.com/s/ycsq37q8sxs1ou8/peptidesfunc.zip` and
   `https://www.dropbox.com/s/zgv4z8fcpmknhs8/peptidesstruct.zip`), into `data/peptides/download/`. Leave them zipped.
2. Run `python scripts/data/split_peptides.py`.

| File | SHA-256 |
|---|---|
| `peptidesfunc.zip` | `be12f754516746e77f16d62c4e3aca7f0c96aed90d2a81e7d87cba68951ad21a` |
| `peptidesstruct.zip` | `dce839b27b2e85e42dc26d5be2ad16987edc40138a8a5caecee49273e3f00338` |

Both datasets hold the same 15,535 molecules in the same split (10,873 / 2,331 / 2,331). Peptides-struct targets
are standardized over the whole dataset, as in the Long Range Graph Benchmark.
