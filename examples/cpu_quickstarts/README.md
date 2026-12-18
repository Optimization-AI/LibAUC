# CPU quickstart: AUROC optimization on imbalanced data

This quickstart demonstrates LibAUC's `AUCMLoss` and `PESG` on CPU. The [example](cpu_quickstart.py) trains on synthetic imbalanced binary data and reports held-out AUROC; no dataset download or GPU is needed. Each step uses the full training set, so both classes are always present and no sampler is used. For minibatch training, use `DualSampler`, as the partial-AUC example below does.

This is a smoke test, not a benchmark or a claim of general performance.

## Run from `examples/cpu_quickstarts`

Tested on macOS arm64 with Python 3.9, LibAUC 2.0.1, PyTorch 2.8.0, NumPy 2.0.2, and scikit-learn 1.6.1:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install libauc==2.0.1 torch==2.8.0 numpy==2.0.2 scikit-learn==1.6.1
python cpu_quickstart.py
```

Example output from that environment (scores can vary across environments):

```
LibAUC: held-out AUROC=0.730
```

Running the same script against a source checkout of this repository (`PYTHONPATH=<repo>`) prints `AUROC=0.743` instead. The source tree reports the same version, 2.0.1, but includes a later `AUCMLoss` fix (masked means over positives and negatives) that the published wheel does not. Check `libauc.__file__` to see which one ran.

See the [LibAUC documentation](https://docs.libauc.org/), [PyPI package](https://pypi.org/project/libauc/), and [GitHub repository](https://github.com/Optimization-AI/LibAUC).

## Partial-AUC surrogate with SOPAs

[pauc_quickstart.py](pauc_quickstart.py) trains a partial-AUC surrogate with `pAUCLoss(mode="SOPAs")` and `SOPAs` on CPU. It uses synthetic data, train-fitted scaling, 64-example minibatches, and stable training indices for the loss state. `DualSampler` supplies both classes to each batch.

In the same environment above, run:

```sh
python pauc_quickstart.py
```

Example output (scores can vary across environments):

```
LibAUC SOPAs: held-out standardized pAUC (max_fpr=0.3)=0.587
```

The output is standardized partial AUROC over FPR up to 0.3, as computed by scikit-learn. The cutoff is used for evaluation only; it is not a loss argument. The training objective is a surrogate; this example is a smoke test, not a benchmark. See the [partial-AUC tutorial](https://docs.libauc.org/examples/pauc.html) for more detail.
