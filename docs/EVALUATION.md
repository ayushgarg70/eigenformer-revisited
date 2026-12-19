# Evaluation

## Selection and test

- Models are trained on the training split only.
- After every epoch the trainer scores the validation split. It keeps the checkpoint with the best validation
  score as `best.pt`. Ties go to the earliest epoch.
- The trainers for PATTERN, CLUSTER, MNIST, CIFAR10 and the Peptides tasks cannot read a test file. The ZINC
  trainer reads it only when asked with `--evaluate-test`, which the recorded runs did not use.
- For a new run, `eigenformer.evaluate` gives the test score, once per selected checkpoint:

```bash
python -m eigenformer.evaluate runs/zinc/static-cheb-bn-500k/seed0 --raw-dir data/zinc/raw --split val
python -m eigenformer.evaluate runs/zinc/static-cheb-bn-500k/seed0 --raw-dir data/zinc/raw --split test
```

  The first command recomputes the validation score of `best.pt` on the CPU. If it is within 5e-4 of the score
  the trainer recorded, it writes `validation_check.json` with the SHA-256 of the checkpoint. The second command
  runs only if that check names the file that is now `best.pt`, writes `test_result.json`, and refuses to run
  if the run already has a test score, whether in that file or from the ZINC trainer's `--evaluate-test`.

The test scores in `results/` were made during the project with the same rule and the same computation, by
scripts that are not part of this repository: each checkpoint's validation score was first recomputed on a CPU
and compared with the recorded one, and its test split was then scored once. `eigenformer.evaluate` did not
produce those scores. We checked it on validation data against one saved checkpoint of each of the
46 configurations: it reproduced every recorded validation score, with a largest difference of 6.4e-5.

## Metrics

| Dataset | Metric | Definition |
|---|---|---|
| ZINC | MAE ↓ | Mean absolute error over the split's graphs. |
| PATTERN, CLUSTER | Mean per-class recall (%) ↑ | Recall of each class over all nodes of the split, averaged over classes. This is the "weighted accuracy" of the benchmark. The records call it `accuracy`. |
| MNIST, CIFAR10 | Accuracy (%) ↑ | Share of graphs classified correctly. |
| Peptides-func | Average precision ↑ | Average precision per label over the split, averaged over the labels that have both classes. |
| Peptides-struct | MAE ↓ | Mean absolute error over all eleven standardized targets and the split's graphs. |

## What the recorded numbers are

`results/configurations.json` holds, for every run, the best validation score, the epoch it was reached and,
where a test evaluation was made, its single test score.

- A configuration's validation score is the quantity that was compared between configurations. The comparisons
  in `results/comparisons.json` are two-sided Welch t-tests on these scores across seeds.
- Test scores are reported as mean ± sample standard deviation over seeds. No significance test is applied to
  them.
- Some configurations have no test score. They were compared on validation only and their checkpoints were
  never scored on test.

## Determinism

Training used deterministic CUDA algorithms on NVIDIA L4 GPUs with PyTorch 2.7.0. Recomputing a validation score
on a CPU with PyTorch 2.6.0 agreed with the GPU score to within 5e-4 for every checkpoint that was scored on test. Retraining
on other hardware or library versions will not reproduce the scores bit for bit, and seed-to-seed spread is the
right yardstick for a difference.
