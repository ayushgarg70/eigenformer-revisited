# Eigenformer Revisited

Code and recorded results for **Graph Transformers without Explicit Positional Encodings: Eigenformer Revisited**
(version 4 of [arXiv:2401.17791](https://arxiv.org/abs/2401.17791)). Until version 4 is posted, that page shows
an earlier version, which describes a different model and evaluation.

Eigenformer is a graph Transformer whose attention weights are learned functions of the graph Laplacian's
spectrum. It adds no precomputed positional or structural vectors to the node features. This repository holds
the model, the training and evaluation code, the exact command and per-seed results of the 46 benchmark
configurations in the paper, and summaries of its other analyses. [What is covered](#what-is-covered) lists the
boundary.

## Results

Test scores of validation-selected checkpoints, mean ± sample standard deviation over seeds (four seeds, two on
the Peptides tasks). ZINC is the 12k subset at about 500K parameters.

| Model | ZINC MAE ↓ | PATTERN ↑ | CLUSTER ↑ | MNIST ↑ | CIFAR10 ↑ | Peptides-func AP ↑ | Peptides-struct MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static attention, raw eigenvalue input | 0.1043 ± 0.0056 | 86.953 ± 0.026 | 78.477 ± 0.090 | 97.435 ± 0.152 | 67.508 ± 0.590 | 0.6271 ± 0.0057 | 0.2532 ± 0.0025 |
| Eigenformer (static attention, Chebyshev input) | 0.0736 ± 0.0035 | 86.963 ± 0.080 | 78.757 ± 0.060 | 97.570 ± 0.176 | 67.410 ± 0.390 | 0.6290 ± 0.0011 | 0.2545 ± 0.0040 |
| Eigenformer with feature modulation (FM) | 0.0646 ± 0.0023 | 87.189 ± 0.044 | 79.202 ± 0.101 | 98.298 ± 0.145 | 71.808 ± 0.610 | 0.6368 ± 0.0147 | 0.2497 ± 0.0021 |

PATTERN and CLUSTER report mean per-class recall in percent, MNIST and CIFAR10 accuracy in percent.

How to read the table:

- Differences between rows were tested on **validation** scores, not on these test scores. `scripts/tables.py`
  prints every comparison with its interval and p-value. Chebyshev input lowered validation error on ZINC and
  showed no detectable effect on the other six datasets. Feature modulation improved validation scores on
  PATTERN, CLUSTER, MNIST, CIFAR10 and Peptides-struct. On ZINC and Peptides-func the comparison was
  inconclusive.
- These models remain behind tuned recent graph Transformers on these benchmarks. The paper gives the published
  numbers and the differences in protocol.
- Scores in earlier versions of the paper came from a different model and evaluation procedure and are not
  comparable with these.

## Layout

| Path | Contents |
|---|---|
| `eigenformer/` | Model (`model.py`, `pair_stream.py`), data handling, one trainer per benchmark family, `evaluate.py`, filter analysis (`filters.py`). |
| `tests/` | Unit tests: invariances, expressivity examples including the paper's two-graph example, model options, training and evaluation protocol, filter analysis. |
| `results/` | The recorded results; [its README](results/README.md) describes every file and field. |
| `results/configurations.json` | Every configuration: command, model settings, parameter count and per-seed scores. |
| `results/histories/` | The per-epoch log of every recorded run. |
| `results/comparisons.json` | The validation comparisons and how they were grouped for multiplicity correction. |
| `results/diagnostics/` | Summaries of the circulant skip-link diagnostic and of the decision about additional seeds. |
| `results/filters/` | Quantities read from trained models: filter curves, polynomial-fit shares, affine projections. |
| `scripts/tables.py` | Rebuilds the result table and all comparisons from the records. |
| `scripts/figures.py` | Redraws the filter-input effect and filter-curve figures from the records. |
| `scripts/command.py` | Prints the training command of a configuration. |
| `scripts/data/` | Data preparation. |
| `docs/` | [Data](docs/DATA.md) and [evaluation](docs/EVALUATION.md). |

Configurations are named `dataset/model-input-normalization[-size][-schedule]`, for example
`zinc/static-cheb-bn-500k`: static attention, Chebyshev filter input, post-residual BatchNorm, about 500K
parameters. `fm` is feature-modulated attention, `raw` the raw eigenvalue input, `ln` pre-LayerNorm.

## Install

Python 3.11 or later.

```bash
git clone https://github.com/ayushgarg70/eigenformer-revisited.git
cd eigenformer-revisited
pip install -e .                 # model and trainers: PyTorch and NumPy
pip install -e ".[analysis,test]"  # adds SciPy, Matplotlib and pytest
pytest                           # 137 tests, under a minute on a laptop
```

## Three ways to reproduce

**1. Rebuild the tables and figures from the records.** No data, no GPU, no model.

```bash
python scripts/tables.py
python scripts/figures.py --table   # writes figures/*.pdf
```

**2. Rerun training.** Prepare the data as in [docs/DATA.md](docs/DATA.md), then:

```bash
python scripts/command.py                               # list the 46 configurations
python scripts/command.py zinc/static-cheb-bn-500k --seed 0
```

Run the printed command from the repository root. It writes `metadata.json`, `epochs.jsonl`, `result.json` and
`best.pt` to `runs/<configuration>/seed<k>`. The recorded runs used NVIDIA L4 GPUs. Training time per run is
in `results/configurations.json`: about 10 hours for static ZINC at 500K parameters, about 4.6 hours with FM,
25 minutes for the 127K ZINC model, and 22 to 39 hours for the Peptides tasks. Several static ZINC configurations
ran two or three jobs on one GPU, so their recorded times are longer than a dedicated GPU needs.

**3. Evaluate a trained checkpoint.** See [docs/EVALUATION.md](docs/EVALUATION.md). Trained checkpoints are not
distributed, so quantities that depend on trained weights need a retrained model.

```bash
python -m eigenformer.evaluate runs/zinc/static-cheb-bn-500k/seed0 --raw-dir data/zinc/raw --split val
python -m eigenformer.filters curves runs/zinc/static-cheb-bn-500k/seed0 curves.json
python -m eigenformer.filters fit runs/zinc/static-cheb-bn-500k/seed0 --raw-dir data/zinc/raw
```

The values we obtained from our own checkpoints are in `results/filters/`.

## Using the model

```python
import torch
from eigenformer import Eigenformer, ModelConfig, Graph, collate_graphs, prepare_spectrum

config = ModelConfig(hidden_dim=80, heads=4, layers=10, filter_hidden=24, filter_basis="chebyshev",
                     filter_order=8, conditioning="static", norm="batch-post")
model = Eigenformer(config)

# A 4-cycle: node types, 0/1 adjacency, edge types (0 where there is no edge) and a target.
adjacency = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=torch.float32)
graph = prepare_spectrum(Graph(torch.zeros(4, dtype=torch.long), adjacency, adjacency.long(), torch.zeros(1)))
prediction = model(collate_graphs([graph]))
```

`prepare_spectrum` computes the eigendecomposition of the normalized Laplacian once per graph, which is cubic in
the number of nodes. The model uses all eigenvectors. Every layer forms its kernels by dense products that are
also cubic per kernel (one per head in the static model, four shared ones with FM), and it stores matrices that
are quadratic in the number of nodes. The implementation is meant for graphs of up to a few hundred nodes.

## What is covered

| In the paper | In this repository |
|---|---|
| The 46 benchmark configurations (168 runs) | Code, exact commands, per-epoch histories, validation and test scores, and training scores where measured. |
| Validation comparisons and their corrections | Recomputed by `scripts/tables.py` from the per-seed scores. |
| Filter curves, polynomial fits, affine projections | Recorded values in `results/filters/`, and `eigenformer/filters.py` to recompute them from a retrained run. |
| The constant-value identity, the affine bound on an example, the two-graph example | Unit tests in `tests/`. |
| Circulant skip-link diagnostic | Recorded summary and per-run accuracies in `results/diagnostics/`. Its runner is not included. |
| Decision about additional seeds for the pair-state variants | Recorded in `results/diagnostics/`. |
| Published results of other methods | Not reproduced here; see the paper's references. |

Not included: trained checkpoints, the benchmark data (see [docs/DATA.md](docs/DATA.md)), the scripts that
launched and collected the runs on cloud machines, and the scripts that made the recorded test evaluations.
`eigenformer/evaluate.py` implements the same evaluation for new runs.

## Citation

```bibtex
@article{garg2024eigenformer,
  title   = {Graph Transformers without Explicit Positional Encodings: Eigenformer Revisited},
  author  = {Garg, Ayush},
  journal = {arXiv preprint arXiv:2401.17791},
  year    = {2026},
  note    = {Version 4. Code: \url{https://github.com/ayushgarg70/eigenformer-revisited}}
}
```

## Licence

MIT. See [LICENSE](LICENSE).
