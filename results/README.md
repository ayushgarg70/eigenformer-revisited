# Recorded results

Everything here was written by the training and evaluation runs behind the paper. Nothing is edited by hand.
`scripts/tables.py` and `scripts/figures.py` read these files and nothing else.

## `configurations.json`

One entry per configuration, keyed by its name (`dataset/model-input-normalization[-size][-schedule]`).

| Field | Meaning |
|---|---|
| `description` | What the configuration is, in words. |
| `dataset`, `metric`, `higher_is_better` | The task and its score. PATTERN and CLUSTER use mean per-class recall over the whole split, in percent. |
| `filter_input` | What the filter network receives: the raw eigenvalue or order-eight Chebyshev features. An affine filter always receives the raw eigenvalue. |
| `command` | The training command, with `{seed}` to fill in. `scripts/command.py` prints it. |
| `parameters`, `model` | Trainable parameter count and the full model settings the trainer recorded. |
| `software` | PyTorch version and GPU of the recorded runs. |
| `seeds` | One record per planned seed (below). |

Each seed record:

| Field | Meaning |
|---|---|
| `ran` | `false` for a planned run that was not carried out. The other fields are then absent. |
| `validation` | Best validation score: the selection score. |
| `selected_epoch` | The first epoch that reached it. Its weights are the checkpoint. |
| `test` | Test score of that checkpoint, from its single test evaluation. `null` where no test evaluation was made. |
| `training` | Score of that checkpoint on the training split in evaluation mode (dropout off, stored normalization statistics). `null` where it was not measured. |
| `epochs`, `training_seconds` | Length of the run. Some runs shared a GPU with one or two others, so times are not a benchmark. |

## `histories/<configuration>/seed<k>.csv`

The per-epoch log of each run: training loss (or training MAE for ZINC, measured during training with dropout
on), validation score, learning rate, elapsed seconds and, for later runs, peak GPU memory. No test score
appears in any history.

## `comparisons.json`

The validation comparisons, each as a variant and a baseline, with the group in which it was corrected for
multiplicity and the rule used. `scripts/tables.py` computes the Welch tests from the seed records.

## `diagnostics/`

| File | Contents |
|---|---|
| `circulant_skip_links.json` | The circulant skip-link diagnostic: four variants, ten runs each, with validation and held-out accuracy per run. The folds are diagnostic folds, not the dataset's published splits. |
| `additional_seed_decision.json` | The rule and the outcome of the decision about adding seeds to the two pair-state variants on ZINC. The rule used test scores as well as validation scores, as the paper states. |

## `filters/`

Quantities read from trained models. Checkpoints are not distributed, so these are the values we obtained;
`python -m eigenformer.filters` recomputes each from a retrained run.

| File | Contents |
|---|---|
| `curves.json` | Every filter of seed 0 of the fourteen static BatchNorm models, on 201 eigenvalues in [0, 2], as layer x head x grid. |
| `polynomial_fits.json` | Share of filter variance that a least-squares polynomial of degree 1 to 4 leaves unexplained over the validation eigenvalues, pooled over layers and channels. Mean and sample SD over seeds. |
| `affine_projections.json` | Validation MAE before and after every filter is replaced by its least-squares straight line over the training eigenvalues, with no retraining. ZINC with pre-LayerNorm only. |
