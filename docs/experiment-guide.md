# LibAUC experiment guide for coding agents

Draft for the LibAUC repository, 18 December 2026. Companion to the root AGENTS.md. This guide summarizes the public tutorial index and API references; it does not replace the notebooks or claim they were all executed. Unless explicitly marked **verified run**, settings below are documentary starting points from a particular recipe. Verify actual signatures and defaults in the installed version.

## 1. Start with the experiment, not the optimizer

LibAUC's central idea is to compare an example against other examples: positive against negative, relevant against other items for the same query, or a paired view against competing views. The library combines a **loss**, a **sampling policy**, and an **optimizer**. Several losses keep estimates of quantities they cannot recompute over the entire reference set at each step. Correct sampling and IDs are therefore part of the optimization method, not optional loader details. See [Introduction and original pairing table](https://docs.libauc.org/intro/introduction.html) and [the LibAUC paper](https://arxiv.org/abs/2306.03065).

Before selecting a recipe, write down:

1. **Training unit:** individual example, graph, bag, query-item pair, or image–text pair. State labels and what constitutes a positive.
2. **Metric:** full AUROC, average precision, the exact partial-AUROC region and normalization, NDCG@K and candidate pool, or the contrastive evaluation protocol.
3. **Score contract:** model output shape and raw logits vs sigmoid probabilities, softmax probabilities or normalized embeddings. The score transform for training is loss-specific. Do not add a second sigmoid or average metrics over batches in place of scoring the full held-out split.
4. **Batch and state:** how examples are sampled, what each stable ID indexes, and the size of every index space. Preserve IDs through shuffling and, if remapping a filtered train subset, use the same mapping for subsequent epochs. Never use the within-batch position as a stable ID.
5. **Comparison:** fix data splits before fitting any transform. Match architecture, initialization when meaningful, stopping rule, reporting metric and tuning budget. Report held-out results separately; do not tune on the test set.

### Choose by user goal

| Goal | First recipe | Important branch |
| --- | --- | --- |
| Rank positives above negatives | Binary AUROC | Start with AUCMLoss + PESG. If the recipe alternates CE and AUC, use the compositional path, not an arbitrary weighted sum. |
| Find rare positives near the top | AP | Use APLoss + SOAP; evaluate with average precision, not trapezoidal PR area. |
| Focus on low false positives | One-way pAUC | Choose CVaR/SOPA or KL/SOPAs. A reported FPR cap does not automatically configure the training loss. |
| Focus on low false positives and high true positives | Two-way pAUC | Choose KL/SOTAs or CVaR/STACO; don't substitute the one-way sampler/loss recipe by renaming it. |
| Score labeled bags or learn across multiple labels | MIDAM or multi-label | Preserve bag boundaries or label/task identity, respectively. |
| Improve within-query ranking | NDCG, K-SONG, or listwise CE | Group candidates by query; training cutoff can differ from evaluation K and must be recorded. |
| Train representations | SogCLR, iSogCLR, FastCLIP | Choose unimodal vs paired image–text; choose fixed, individual, or recipe-specific learned temperatures. |
| Train with a very large class vocabulary | SCENT/SOX | Use the sampled compositional entropic risk recipe, not a full softmax disguised as a sampler. |

## 2. Set up and verify before a full run

**Use PYPI to reproduce a release; use the checkout to test source.** The docs branding says 1.0.0, the [install page](https://docs.libauc.org/intro/installation.html) gives a 1.3.0 version example, and some tutorials label themselves 1.4.0 while documenting newer additions elsewhere. For reproducible smoke tests use the Mac-checked [2.0.1 release](https://pypi.org/project/libauc/2.0.1/) recipe, not a blanket `pip install -U`. For new APIs, first check whether the symbol is exported by the release you're running. The published package and a source checkout can report the same version but contain different code.

```sh
python -c "import libauc, torch; from importlib.metadata import version; print(version('libauc'), libauc.__file__, torch.__version__)"
python -m pip check
```

**Verified run:** both scripts in `examples/cpu_quickstarts/` ran successfully on Mac arm64, existing environment: Python 3.9.6, LibAUC 2.0.1 installed in site-packages, PyTorch 2.8.0, NumPy 2.0.2, scikit-learn 1.6.1. `cpu_quickstart.py` reported held-out AUROC 0.730; `pauc_quickstart.py` reported standardized pAUC 0.587 at FPR cap 0.3. Run against this source checkout (same environment, `PYTHONPATH` set to the repository), the AUROC script prints 0.743 and the pAUC script still prints 0.587. The checkout and the wheel both say 2.0.1, but only the checkout contains the `AUCMLoss` masked-mean fix. `cpu_quickstart.py` takes full-batch steps (both classes in every step), so it uses no sampler; `pauc_quickstart.py` uses `DualSampler` minibatches. This verifies neither a fresh install nor the GitHub Actions run nor other tutorials. The checkout includes a release-package CI smoke workflow. Do not set score thresholds from one synthetic seed; prefer finite values and evidence that optimizer steps change model parameters. A CPU-only script does not make the dependency stack small; Torch, TorchVision, PyG, Transformers and other requirements can still be substantial.

**Verified run, five binary recipes:** `examples/cpu_quickstarts/recipes_smoke.py` was run in the same environment with LibAUC 2.0.1. It was run once against the installed wheel, `(cd examples/cpu_quickstarts && python recipes_smoke.py)`, and once against this checkout, `PYTHONPATH="$PWD" python examples/cpu_quickstarts/recipes_smoke.py` (repository root); both exited 0. The data is synthetic: 2,000 examples, 20 features, 5.6% positives, a stratified 70/30 split, and scaling fit on train. Training used a linear scorer, `DualSampler` (batch 64, `sampling_rate=0.25`, seed 2023), and 5 epochs (135 steps). Every step had 16 positives, losses were finite, and parameters changed. The two runs printed identical held-out results; pAUC is scikit-learn's standardized one-way value at FPR ≤ 0.3:

| Recipe | AUROC | AP | pAUC (FPR ≤ 0.3) |
| --- | --- | --- | --- |
| `AUCMLoss` + `PESG` | 0.876 | 0.560 | 0.861 |
| `APLoss` + `SOAP` | 0.881 | 0.666 | 0.876 |
| `pAUCLoss("SOPAs")` + `SOPAs` | 0.874 | 0.622 | 0.868 |
| `pAUC_CVaR_Loss` + `SOPA` | 0.883 | 0.682 | 0.880 |
| `pAUCLoss("2w")` + `SOTAs` | 0.870 | 0.579 | 0.861 |

The Claude draft guide reported AUROC 0.87–0.89 for these five recipes, finite losses, changed weights and 16/64 positives. Re-running its original script gave the same values as this table. With sampler seed 0 instead of 2023, held-out AP changed by 0.001 (AUCM), 0.005 (AP), 0 (pAUC-DRO), 0.007 (pAUC-CVaR) and 0.014 (two-way KL). A single-seed smoke run is not a ranking of methods. The CVaR row uses `pAUC_CVaR_Loss` directly; `pAUCLoss(mode="SOPA")` gave identical results. These synthetic linear runs do not exercise the tutorials' deep-network settings.

**Evaluation checklist.** Use a train/validation/test split appropriate to the unit (patient, entity, query, graph scaffold when applicable, or pair). Fit data preprocessing on training only. Aggregate predictions and labels before AUROC or AP; do not average minibatch ROC AUCs. Record dataset prevalence, metric aggregation (macro/micro/per-task), treatment of missing labels or classes, and whether the score is standardized. Report the baseline and LibAUC results with the same metric code. A single synthetic run establishes execution, not superiority.

**Choose what to tune.** First set semantics (target metric, partial region or ranking cutoff, score convention, sampling contract). Then tune model learning rate and batch composition, followed by the algorithm-specific knobs: moving-average rate, loss margin/temperature, threshold or dual learning rate, and optimizer/regularizer. Use validation, log actual positive/negative counts and the effective global batch size, and change one family at a time. Learning rates for the model, estimator, and auxiliary variables are not interchangeable. In particular, `gamma` is an estimate-update coefficient in many LibAUC losses, not necessarily LR decay; `gamma1` and `gamma2` can control different state estimates.

## 3. Classification recipes

### Release 2.0.1 defaults versus tutorial overrides

Source-checked against the released wheel (not an execution test of these APIs). The table lists selected defaults, not full signatures:

| Loss | Required sizing | Selected defaults |
| --- | --- | --- |
| `AUCMLoss` | None | margin 1, version v1, imratio unspecified |
| `APLoss` | `data_len` | gamma 0.9, margin 1, squared-hinge surrogate |
| `pAUC_CVaR_Loss` | `data_len` (state size; `pos_len` is required but unused in `forward`) | beta 0.2, eta 0.1, margin 1 |
| `pAUC_DRO_Loss` | `data_len` | gamma 0.9, Lambda 1, margin 1 |
| `tpAUC_KL_Loss` | `data_len` | tau 1, Lambda 1, gammas (0.9, 0.9), margin 1 |
| `tpAUC_CVaR_loss` | `data_length` (state size) | threshold 0.5, alpha/beta_0/beta_1 0.1, theta_0/theta_1 0.5 |

PESG, PDSCA and MIDAM explicitly receive the loss object. The released SOPA/SOPAs/SOTAs/STACO optimizers do not require a named `loss_fn` argument; they silently accept and ignore it, as snippets that pass it show. In the 2.0.1 wheel, `PDSCA` defaults to `device='cuda'` and fails on a machine without CUDA, so set the device explicitly for CPU work. This source checkout changes the default to `None` (CUDA if available, else CPU). Re-check both names and defaults for a different release.

**`AUCMLoss` / `CompositionalAUCLoss` `imratio`:** `forward(..., auto=True)` is the default and recomputes the prior from every minibatch, so a constructor `imratio` is overwritten. It takes effect only when you call the loss with `auto=False`.

### Full AUROC and compositional AUROC

- **[Binary AUROC](https://docs.libauc.org/examples/auroc.html):** `AUCMLoss` + `PESG(model.parameters(), loss_fn=loss, ...)`; use `DualSampler` with both classes per minibatch. The tutorial feeds sigmoid scores; check if the model already ends in a sigmoid. `version="v1"` uses a class prior; check `imratio` and whether the implementation estimates it from the minibatch via `auto`. `version="v2"` removes that prior. The ResNet20 recipe uses batch 128, 20% positives in the batch, model LR 0.1, margin 1, momentum 0.9, weight decay 1e-4, and epoch decay 0.003. `epoch_decay` is a proximal regularizer, not the LR decay factor. The example calls `update_regularizer(decay_factor=10)` at epochs 50 and 75 of 100. A BCE warm-up is a separate choice, not a requirement of the linear model in the synthetic smoke test.
- **[Compositional AUROC](https://docs.libauc.org/examples/compauc.html):** use `CompositionalAUCLoss(k=1)` + `PDSCA` and the matched sampler. This combines alternating CE/AUC updates, rather than adding the two scalar losses. Let the criterion/optimizer coordinate the phase; avoid extra forward calls just for logging. The visible [source](https://docs.libauc.org/_modules/libauc/losses/auc.html) tests the step modulo twice K, so confirm the installed implementation before generalizing the K=1 recipe. Tutorial values: 128 samples, rate 0.2, model LR 0.1, inner `lr0` defaults to model LR in the API, momentum estimates `beta1=beta2=0.9`, epoch decay 0.002 and weight decay 1e-4; use the recipe's phase-aware decay.
- **Watch for:** empty positive or negative batches, stale/mismatched loss object passed into PESG or PDSCA, calling the stateful training criterion on validation, and mistaking an arbitrary classification threshold for an AUROC setting. Thresholds for deployment belong to validation or calibration.

### Average precision (AP), including graphs

- **[AP on imbalanced CIFAR10](https://docs.libauc.org/examples/auprc.html):** `APLoss(data_len=len(train_set), margin=0.6, gamma=0.1)` + `SOAP` in Adam mode, with a matched `DualSampler`. Example batch 64, rate 0.5, LR 0.001, weight decay 2e-4, 60 epochs and 10× decay at 30 and 45. Margin sets the pairwise surrogate gap; gamma controls how quickly the per-positive estimates adapt. The documented call passes sigmoid scores, binary labels and a full vector of aligned stable training IDs; the implementation takes the positive entries for loss-state updates. Size the state to cover IDs. The dataset's actual prevalence and the positive proportion in a training batch are different numbers.
- **[Graph AP](https://docs.libauc.org/examples/gnn.html):** use the official OGB MolPCBA graph split and the selected binary task (task 0 in the tutorial). Drop missing labels for that task and map `batch.idx` consistently for the filtered training graphs. Use the PyG loader and model-specific edge attributes (GINE uses them). Example: hidden size 300, five layers, dropout 0.5, batch 64, positive batch fraction 0.5, margin 0.6, gamma 0.1, SOAP Adam LR 0.001, weight decay 1e-5. The tutorial uses warm-up and the same 60-epoch decay pattern. Keep validation for model selection; do not copy a notebook that picks the best test epoch.
- **Watch for:** using AP only as a logged metric while training BCE, passing a batch-position ID, dropping task identity after filtering, applying sigmoid twice, and computing AP over resampled validation rather than the true held-out distribution.

### One-way and two-way partial AUROC

One-way compares against the high-scoring negative tail; two-way also emphasizes the low-scoring positive tail. Start from the [wrapper tutorial](https://docs.libauc.org/examples/pauc.html) and choose deliberately:

| Region / formulation | Exact entry point | Tutorial knobs and state |
| --- | --- | --- |
| One-way, CVaR | [`pAUC_CVaR_Loss` + `SOPA`](https://docs.libauc.org/examples/pauc_sopa.html) | `beta` sets negative tail fraction; `eta` (a loss argument, not an optimizer one) updates the per-positive threshold. Online example beta 0.1, eta 1. State has `data_len` rows indexed by positive IDs: either raw training IDs with `data_len=len(train_set)`, or compact positive IDs `0..pos_len-1` with `data_len=pos_len` (the tutorial maps negatives to -1, which is ignored). Pass one ID per sample or one per positive (in batch order). In this checkout, a positive ID outside `[0, data_len)` raises `ValueError`; in the 2.0.1 wheel a -1 positive ID silently updates the last row. |
| One-way, KL/DRO | [`pAUC_DRO_Loss` or `pAUCLoss(mode="SOPAs")` + `SOPAs`](https://docs.libauc.org/examples/pauc_sopas.html) | `Lambda` is KL temperature, `gamma` updates the estimate, and margin is a pairwise gap. Tutorial margin 0.6, gamma 0.1, default Lambda 1. |
| Two-way, KL | [`tpAUC_KL_Loss` or `pAUCLoss(mode="2w")` + `SOTAs`](https://docs.libauc.org/examples/pauc_sotas.html) | `tau` smooths the outer positive tail and `Lambda` the inner negative tail. Tutorial tau 1, Lambda 0.5 and moving averages (0.5, 0.5). Preserve the positive ID scheme. |
| Two-way, CVaR | [`tpAUC_CVaR_loss` or `pAUCLoss(mode="STACO")` + `STACO`](https://docs.libauc.org/examples/tpauc_staco.html) | The Python symbol has a lowercase `loss` (there is no `tpAUC_CVaR_Loss`). In the 2.0.1 wheel it is missing from `libauc.losses.__all__`, so `from libauc.losses import tpAUC_CVaR_loss` fails. Use `from libauc.losses.auc import tpAUC_CVaR_loss` or `pAUCLoss(mode="STACO")`; this checkout exports it. The tutorial passes positive-only IDs (`index[:num_pos]`), which raise `UnboundLocalError` in the 2.0.1 wheel. This checkout accepts one ID per sample or one per positive. Use compact positive IDs with `data_length=pos_len`, and pass the index as an integer tensor or NumPy array. `theta_0` is the positive tail fraction (1 − TPR floor), `theta_1` the negative tail fraction (FPR cap); `threshold` in the loss is a surrogate margin, not a deployment threshold. |

The first three online branch examples use batch 64, sampling rate 0.5, model LR 0.001, Adam mode, weight decay 2e-4 and 60 epochs with decays at 30 and 45. The local notebooks in `examples/` differ: all three decay at 20 and 40; weight decay is 5e-4 (SOPA), 1e-5 (SOPAs) and 1e-4 (SOTAs); and the SOPA notebook uses `eta=5.0`. Say which source you followed. The STACO example uses batch 64, LR 0.001, weight decay 1e-4, both training tail fractions 0.5, and auxiliary rates `alpha`, `beta0`, `beta1` initially 0.001 with a 10× decay alongside model LR at epochs 20 and 40. Follow the exact optimizer/loss arguments in the recipe; verify the installed implementation.

**Do not equate training and evaluation:** SOPA's example trains with beta 0.1 and reports at FPR 0.3. STACO's example reports at FPR 0.3 and minimum TPR 0.7 despite its 0.5 training fractions. KL temperatures are not hard rank cutoffs. Scikit-learn's one-way result is standardized; LibAUC's two-way metric computes AUROC on the selected tails. Print the metric convention and operating region. Hand-check small counts and boundary values (including full-tail selections) before using them in a benchmark. In the 2.0.1 wheel, two-way `pauc_roc_score` raises `ValueError: kth out of bounds` whenever a rounded tail covers a whole class (e.g., `max_fpr=0.99` with 5 negatives, or a small `min_tpr` with few positives). This checkout keeps the whole class instead. A very small KL temperature can overflow exponential weights; inspect loss/gradient finiteness and tune on validation.

### Multilabel, MIL, and extreme classification

- **Multilabel:** the [pairing table](https://docs.libauc.org/intro/introduction.html) maps `MultiLabelAUCMLoss` to PESG, `mAPLoss` to SOTAs and `MultiLabelpAUCLoss` to SOPAs for one-way; use version-matched `TriSampler` classification recipes with task-aware indexing. Inspect [loss code](https://docs.libauc.org/_modules/libauc/losses/auc.html) if switching modes or expecting separate state per task. Do not advertise multilabel STACO: the documented source's multilabel factory does not implement that branch even though the mode assertion mentions it. Keep the label mask through evaluation and report macro/micro or per-task values explicitly. Verify unsupported or undefined labels rather than assigning a silent zero.
- **MIDAM:** [attention/tabular](https://docs.libauc.org/examples/MIDAM-att-tabular.html), [attention/histopathology](https://docs.libauc.org/examples/MIDAM-att-image.html), and [smoothed-max/tabular](https://docs.libauc.org/examples/MIDAM-smx-tabular.html) use `MIDAMLoss(mode="attention"|"softmax")` with `MIDAM(model.parameters(), loss_fn=...)` and bag-level `DualSampler`. Sample instances inside training bags; stable IDs, class labels and running loss state belong to the bag. Aggregate the full bag in evaluation. Attention uses a pooled numerator and denominator; with smoothed-max, use the same temperature in the sampler, loss, and evaluation. The older softmax tutorial has legacy imports; check the installed symbols before copying it. Tabular recipes use 16 bags, 4 instances, 50% positive bags, LR 0.01, margin 1, momentum 0.1, gamma 0.9, weight decay 1e-4; the softmax pooling recipe adds tau 0.1 and contains a machine-specific data path to replace. Histopathology example uses 8 bags, up to 128 instances per bag, LR 0.05, margin 0.1 and weight decay 5e-4. Don't transfer image settings to tabular bags.
- **[SCENT and SOX](https://docs.libauc.org/examples/scent_extreme_classification.html):** the TreeOfLife notebook trains a linear classifier on cached features, computes class-score differences against each true class, and feeds them with stable example IDs to `EntLossClassification`. It uses the `SCENT` model optimizer for both branches and changes the loss with `is_scent=True/False`; do not assume a separate SOX optimizer import. Example batch 128, 20 epochs, cosine schedule, momentum 0.9; SCENT model LR 0.002, log dual step `alpha=0.0`, `alpha_multiplier=0.03`; SOX model LR 0.001, gamma 0.6. Confirm class sampling with the actual model-forward path and exclude the true-class term as prescribed by the chosen implementation. Save per-example criterion state (the notebook explicitly saves `nu` when present); use full-class held-out loss/accuracy matching the recipe, not minibatch-selected training candidates. GPU/data setup is separate from the synthetic CPU smoke path.

## 4. Ranking: NDCG, K-SONG and Listwise CE

Start with [MovieLens20M](https://docs.libauc.org/examples/ndcg.html); see also [ranking loss source](https://docs.libauc.org/_modules/libauc/losses/ranking.html) and [SONG source](https://docs.libauc.org/_modules/libauc/optimizers/song.html).

- **Data contract:** sample queries and positive/negative items within queries with `TriSampler(mode="ranking")` and the dataset's matching collator. The loss expects a query × candidate score matrix with positives first, aligned ratings and stable relevant user–item IDs. NDCG also needs query IDs, relevant-item counts and positive ideal DCG. Size `N` for relevant-pair state, not the count of users or all candidate rows. Keep the candidate pool identical for all methods being compared.
- **Recipe:** warm up with `ListwiseCELoss` + `SONG`; then branch from the same warm-up checkpoint to `NDCGLoss(topk=-1)` for full NDCG or `NDCGLoss(topk=K)` for K-SONG, both with `SONG`. Pass `model.parameters()` to the optimizer, not the module itself. K-SONG is a loss configuration, not a separate optimizer import. The tutorial uses 256 users per batch, 10 positives and 300 negatives per query, model LR 0.001, Adam mode, weight decay 1e-7, 120 epochs and a 0.25× decay at epoch 80. Treat these as MovieLens settings. The tutorial's top-K training example uses 300 while validation selects by NDCG@5; report both choices rather than assuming they coincide.
- **Knobs:** `gamma0` updates relevant-pair estimates; `eta0` updates the top-K threshold; `gamma1` updates the threshold-curvature estimate in the theoretical method. `tau_1` smooths the threshold loss, `tau_2` stabilizes it, and `sigmoid_alpha` controls gate sharpness. The `theo` variant includes the implicit/Hessian correction; the `prac` variant omits it. Set top-K arguments explicitly rather than relying on inconsistent doc prose and source defaults. Evaluate on full held-out query groups with the chosen cutoff(s), not the training-state criterion.

## 5. Global contrastive learning: SogCLR, iSogCLR and FastCLIP

The [GCLoss source](https://docs.libauc.org/_modules/libauc/losses/contrastive.html) routes unimodal and bimodal input to different implementations. A global reference set is an objective choice; the tutorials estimate its statistics from batches, not by computing every pair on every step.

| Recipe | Loss and optimizer | Tutorial starting points, not universal defaults |
| --- | --- | --- |
| [SogCLR, image–image](https://docs.libauc.org/examples/sogclr.html) | `GCLoss("unimodal")` + `SogCLR` in LARS mode | CIFAR100; batch 256; fixed temperature 0.5, gamma 0.9; model LR 0.075 × sqrt(batch size), momentum 0.9, weight decay 1e-6, 10 warm-up epochs within 200 total, then cosine schedule. Evaluate with a frozen encoder and a linear probe. |
| [SogCLR, image–text](https://docs.libauc.org/examples/sogclr_gamma.html) | `GCLoss_v2`, global-constant temperature + `SogCLR` in AdamW mode | Temperature 0.01; cosine gamma floor 0.2 over roughly half the run in the tutorial. Call the recipe's `adjust_gamma(epoch)`; a configured schedule alone does not advance it. |
| [iSogCLR, image–image](https://docs.libauc.org/examples/isogclr_unimodal.html) | Enable individual temperatures in the unimodal loss; tutorial uses `SogCLR` in LARS mode | CIFAR10; initial temperature 0.5, temperature step `eta=0.03`, penalty `rho=0.4`, temperature momentum coefficient `beta=0.5`; 50 epochs, 2 warm-up. |
| [iSogCLR, image–text](https://docs.libauc.org/examples/isogclr.html) | Use individual-learnable temperature in current `GCLoss_v2` or the recipe's iSogCLR flag, with the bimodal `iSogCLR` optimizer path | CC3M subset; tutorial gamma 0.8, initial temperature 0.01, `rho=8`, `eta=1e-4`, bounds 0.005–0.07. Verify spellings against the implementation; pass `tau` and `beta` to the actual supported constructor rather than assuming aliases from a wrapper propagate. |
| [FastCLIP notebook](https://docs.libauc.org/examples/fastclip.html) | Bimodal global-learnable temperature, `SogCLR` for model parameters, separate optimizer for temperature | Notebook uses separate AdamW with temperature LR one quarter of model LR, no temperature weight decay, and clamps the temperature to 0.01–0.07 after starting at 0.07. The shown LibAUC code uses one scalar even though notebook prose describes two; follow the [full FastCLIP implementation](https://github.com/Optimization-AI/FastCLIP) when reproducing a specific variant. Do not import a putative FastCLIP optimizer class. |

**Data/shape:** for image–image, generate two different augmentations from the same image; for image–text, keep normalized image and text embeddings aligned to the same pair. Supply stable training IDs in the documented index space `[0,N)`; don't index by caption length, position in batch, or class ID. In current bimodal source, the criterion returns a loss and diagnostics; unpack before backpropagation. Use the correct distributed gather and validate rank alignment, especially when batch sizes or views differ. Measure image-to-text and text-to-image Recall@1/5/10 on the designated retrieval split for the bimodal recipes; don't substitute training loss.

**Temperature vs moving averages:** `tau` is the fixed or starting temperature; `eta` is the individual-temperature step; `rho` is its penalty and `beta` its gradient estimate coefficient. `gamma` updates per-example contrastive statistics; it is not the model LR schedule. Check temperature bounds, gradients and actual movement for learnable-temperature variants, including the mixed precision path. Verify checkpoint restoration of loss statistics and temperatures rather than assuming that every tensor is a registered buffer. Do not call a state-mutating training loss to score held-out examples.

## 6. Trainer, distributed runs, and supporting APIs

### Trainer: start from a checked-in YAML

See [Trainer tutorial and recipe library](https://docs.libauc.org/examples/libauc_trainer.html) and [Trainer API](https://docs.libauc.org/api/libauc.trainer.html). Use the installed release's entry point with the matched YAML, for example:

```sh
python -m libauc.trainer.run_image_trainer --config_file examples/trainer_recipes/image_trainer/config_auc_Cifar10.yaml
```

The graph entry point is `libauc.trainer.run_graph_trainer`; choose a graph recipe, not an image configuration. Check the actual device path before promising CPU support: the image training source uses CUDA explicitly. The lightweight synthetic smoke scripts are the CPU path.

- Separate `dataset.kwargs.imratio` (dataset construction) from `training.sampling_rate` (training batch composition) and `metrics/metric_kwargs` (reporting). Keep `loss_kwargs` and `optimizer_kwargs` separate. Don't make an evaluation cutoff a loss penalty, or set a loss's moving average through the model optimizer.
- Example CIFAR10 two-stage Trainer recipe: BCE + Adam (LR 0.001, weight decay 1e-4, sample rate 0.5), then initialize from its checkpoint and use AUCMLoss + PESG (margin 1, LR 0.1, epoch decay 0.002, weight decay 1e-5, momentum 0.9, sampling rate 0.2). Example batches 128 train / 256 evaluation; 100 epochs per stage; decay at 50% and 75%. Check what is reset explicitly, including classifier head for the tutorial's `pretrained_path` workflow.
- Use a unique run name and explicitly disable resume for a clean comparison. Checkpoint compatibility requires model, optimizer, auxiliary loss state and ID mapping; verify RNG/sampler restoration before claiming exact resume. Confirm output, transforms and what the Trainer does internally (e.g., sigmoid or image processing) before inserting another conversion. Keep private logs local unless sharing is authorized.
- The generic classifier evaluator is not the NDCG pipeline. Confirm flattening vs per-label aggregation on multilabel jobs, and compute a reference metric independently on a small split.

### Distributed: verify one process before scaling

Follow the [distributed tutorial](https://docs.libauc.org/examples/dist_train.html) and the matching script under `examples/`. It links AUROC/PESG, AP/SOAP, both one-way partial-AUC approaches, two-way KL and NDCG. Use `torchrun`, initialize the backend from the recipe, map rank to device, and pass that device to the model, loss and optimizer where required. Follow each loss's distributed state handling; `DistributedDualSampler` is not a universal replacement for query-group or paired-view sampling. Set epoch on the sampler where supported. Distinguish per-GPU from global batch and ensure required class/pair counts on each rank. Gather full held-out predictions and de-duplicate any sampler padding before computing nonlinear metrics; averaging rank-level AUCs is not global AUC. Don't substitute the no-gradient `concat_all_gather` utility for a differentiable contrastive gather.

Example distributed AUROC tutorial: ResNet20 on imbalanced CIFAR10, batch 64 per GPU, training prevalence 0.1, sampling rate 0.2, margin 1, PESG model LR 0.1, momentum 0.9, epoch decay 0.003, weight decay 1e-4; `update_regularizer(10)` at epochs 50 and 75 in a 100-epoch run. An optimizer-specific update can also refresh regularizer state, so do not blindly add an external scheduler that duplicates decay.

### Supporting APIs

- [Samplers](https://docs.libauc.org/api/libauc.sampler.html): `DualSampler` sets class counts within each batch; when setting `num_pos` explicitly, check the source contract and set `sampling_rate=None` to avoid conflicting arguments. Labels must align with the final training subset. Do not set independent DataLoader shuffling on top of a sampler. `TriSampler` classification returns sample/task pairs and needs a compatible dataset wrapper; batch size is per-task size times the sampled task count. Check version constraints before using it for very few labels. Ranking mode returns grouped candidates, not independent rows.
- [Metrics](https://docs.libauc.org/api/libauc.metrics.html): `auc_prc_score` is average precision. The published one-way pAUC convention with a nonzero FPR cap and `min_tpr=0` follows scikit-learn standardized partial ROC AUC; the library's two-way helper selects low-scoring positives and high-scoring negatives then computes AUROC on that retained subset. These are different normalizations. Test ties, empty classes and boundary cutoffs with a known example before relying on a local fork. For ranking, confirm positive-first column and relevance conventions; do not assume every precision@K helper divides by K.
- [Datasets](https://docs.libauc.org/api/libauc.datasets.html): wrappers include CIFAR, STL10, Cat vs Dog, medical sets, MovieLens and image/streaming datasets. Use `return_index` or the recipe's indexed dataset wrapper when the loss needs IDs. Preserve dataset-specific splits. `ImbalancedDataGenerator` constructs a benchmark by recoding/resampling classes; do not use it to silently alter the target of a real experiment.
- [Models](https://docs.libauc.org/api/libauc.models.html): ResNet/DenseNet/MLP image or tabular backbones, NeuMF for recommendation, GNNs and other task-specific helpers. Check `num_classes`, pretrained weights, feature or edge contracts and the last activation. These helpers are not required to use a LibAUC loss with a custom model.
- [Utilities](https://docs.libauc.org/api/libauc.utils.html): include imbalance generation, pooling/sampling and evaluation for bags, distributed helpers and schedules. Prefer instance subsampling for memory-bounded MIL training, then pool the full held-out bag for evaluation. Check whether scheduling code steps per epoch or per batch.

## 7. Documentation coverage and reporting

Coverage (15 top-level tutorials and six linked variant pages; two Getting Started pages and eight API modules): [docs index](https://docs.libauc.org/), its Getting Started pages, all eight API areas, and the indexed examples: binary AUROC, compositional AUROC, AP, partial AUROC (including linked SOPA/SOPAs/SOTAs/STACO variants), GNN AP, MIDAM (attention/softmax), NDCG, fixed/individual-temperature contrastive learning (image–image and image–text), FastCLIP, extreme classification, distributed training and Trainer. Additional older application notebooks linked from [the GitHub README](https://github.com/Optimization-AI/LibAUC#tutorials) are background, not equivalent to current runnable recipes. Some older top-level links could not be verified. In particular the federated CODASCA example is a legacy research script, not a current drop-in CPU optimizer path.

At the end of each run, record: package version and import path; environment; command and config; dataset, split and seeds; sampler, batch composition and ID mapping; loss, optimizer and schedules; eval metric implementation, normalization and operating point; exit code, finite loss and evidence of model update; expected versus observed results and any untested claim. Link the exact recipe rather than copying a stale standalone snippet into an unrelated experiment.
