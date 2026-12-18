# LibAUC agent guide

LibAUC is a PyTorch library for training on AUROC, average precision, partial AUROC, ranking and global contrastive objectives. These are training losses, not just evaluation metrics. For the data contract, hyperparameters and tutorial links, read [the experiment guide](docs/experiment-guide.md) for the relevant task only.

## Choose a recipe before changing code

| Goal | Start with |
| --- | --- |
| Binary AUROC | `AUCMLoss` + `PESG`; use `DualSampler` for minibatches. For alternating CE/AUROC, `CompositionalAUCLoss` + `PDSCA`. |
| Binary AP/AUPRC | `APLoss` + `SOAP` + `DualSampler`; preserve stable training IDs and include both classes. |
| One-way partial AUROC | CVaR: `pAUC_CVaR_Loss` + `SOPA`. KL/DRO: `pAUCLoss(mode="SOPAs")` + `SOPAs`. Use `DualSampler`. |
| Two-way partial AUROC | KL: `pAUCLoss(mode="2w")` + `SOTAs`. CVaR: `tpAUC_CVaR_loss` + `STACO` (check version and follow the recipe). |
| Multi-label and bag-level classification | Follow the matched loss and task-aware sampler; do not flatten labels or replace bag IDs with instance IDs. |
| Ranking | `NDCGLoss` / K-SONG or `ListwiseCELoss` + `SONG`; `TriSampler(mode="ranking")`. Preserve query groups and relevant-pair IDs. |
| Global contrastive | `GCLoss` + `SogCLR`; use `iSogCLR` for individual temperatures, and follow the full FastCLIP recipe for distributed CLIP. |
| Extreme classification | Follow the SCENT/SOX compositional entropic risk recipe; pass stable example IDs and construct relative class scores as prescribed. |

Before running, state the objective, evaluation metric, data unit, sampler and ID scheme. For partial AUROC, state the FPR cap and, when applicable, the TPR floor. Never quietly replace a loss, collapse a multilabel task to binary, or compare differently normalized metrics.

## CPU smoke tests

Use the [tested setup](examples/cpu_quickstarts/README.md). In that environment, from the repository root:

```sh
(cd examples/cpu_quickstarts && python cpu_quickstart.py && python pauc_quickstart.py)
```

Both are synthetic and need no GPU or dataset download. On the checked Mac setup, the published LibAUC 2.0.1 wheel gives `AUROC=0.730` and this checkout gives `AUROC=0.743`. Both report version 2.0.1, but the checkout includes the `AUCMLoss` masked-mean fix (commit 42d687d) that the wheel lacks. Standardized one-way `pAUC=0.587` at `max_fpr=0.3` is the same for both. These numbers are examples, not CI pass thresholds or claims of superiority. The CI workflow in `.github/workflows/cpu-quickstarts.yml` installs the published package; it does not by itself exercise source changes.

`cpu_quickstart.py` takes full-batch steps on the whole training set, so every step contains both classes and no sampler is needed. `pauc_quickstart.py` uses 64-example minibatches with `DualSampler`, as the recipes above require for minibatch training.

Regression tests for this checkout: `PYTHONPATH="$PWD" python -m unittest discover -s tests -v` (stdlib `unittest`; device tests run only when CUDA or MPS is available).

## Verify the version and what ran

- Record Python, LibAUC, PyTorch, device, seed, effective batch composition, command, and `libauc.__file__`. The docs banner is not package metadata. Do not treat notebook defaults as universally recommended hyperparameters.
- For source changes, verify that Python imports this checkout (e.g., `PYTHONPATH="$PWD" python -c 'import libauc; print(libauc.__file__)'`), then run relevant quickstarts using the same prefix and focused tests of the change. From the repository root, `python -c 'import libauc'` picks up the checkout even without `PYTHONPATH`, because the current directory is on `sys.path`. To test the installed wheel, run outside the repository or use `python -I`, and print `libauc.__file__`.
- Check scores and targets have the expected shape, score transforms are applied once, the samplers support the loss, and training IDs survive shuffling, subsetting, and distributed partitioning. Keep evaluation data out of loss-state updates.
- Compare against a matched baseline using the same split and clearly stated tuning budget. Distinguish successful execution from performance evidence. Report failures and checks not run.

## Repository map

`libauc/losses/`, `optimizers/`, `sampler/`, `metrics/`, `trainer/`, `models/`, `datasets/`, and `utils/` contain implementation and supporting APIs. `examples/` contains the recipes, and `setup.py` declares package metadata and dependencies. Check exports, signatures and matching examples before changing APIs or documenting support. Prefer a minimal synthetic test with a finite loss and a verified parameter update.
