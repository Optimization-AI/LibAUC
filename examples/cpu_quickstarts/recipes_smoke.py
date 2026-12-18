"""CPU smoke test for the five binary LibAUC recipes on synthetic imbalanced data.

Usage (from this directory; omit names to run all five):

    python recipes_smoke.py [auroc] [ap] [pauc_dro] [pauc_cvar] [tpauc_kl]

Binary-only contract used here: a linear scorer, sigmoid applied once to the logits before
the loss, DualSampler minibatches with both classes, and raw training-set IDs with
data_len = number of training examples. This checks execution (finite loss, weights change,
both classes per batch), not performance. Do not copy the sigmoid/ID choices to ranking,
contrastive, multi-label, MIL or extreme-classification recipes.
"""
import platform
import sys

import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

import libauc
from libauc.losses import AUCMLoss, APLoss, pAUCLoss, pAUC_CVaR_Loss
from libauc.metrics import auc_prc_score, auc_roc_score, pauc_roc_score
from libauc.optimizers import PESG, SOAP, SOPA, SOPAs, SOTAs
from libauc.sampler import DualSampler

RECIPES = ["auroc", "ap", "pauc_dro", "pauc_cvar", "tpauc_kl"]
SEED, BATCH, RATE, EPOCHS = 0, 64, 0.25, 5
SAMPLER_SEED = 2023  # DualSampler's default seed, stated explicitly
DEVICE = torch.device("cpu")


class Indexed(Dataset):
    """Returns (features, label, training-set ID)."""

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i], i


def build(name, model, n, npos):
    params = model.parameters()
    if name == "auroc":
        loss = AUCMLoss(device=DEVICE)
        return loss, PESG(params, loss_fn=loss, lr=0.05, device=DEVICE, verbose=False), False
    if name == "ap":
        return APLoss(data_len=n, device=DEVICE), SOAP(params, lr=1e-2, device=DEVICE, verbose=False), True
    if name == "pauc_dro":
        return pAUCLoss(mode="SOPAs", data_len=n, device=DEVICE), SOPAs(params, lr=1e-2, device=DEVICE, verbose=False), True
    if name == "pauc_cvar":
        return pAUC_CVaR_Loss(data_len=n, pos_len=npos, device=DEVICE), SOPA(params, lr=1e-2, device=DEVICE), True
    if name == "tpauc_kl":
        return pAUCLoss(mode="2w", data_len=n, device=DEVICE), SOTAs(params, lr=1e-2, device=DEVICE), True
    raise AssertionError(name)


def main(names):
    unknown = [n for n in names if n not in RECIPES]
    if unknown:  # validate before any training; SystemExit with a message exits with status 1
        raise SystemExit(f"unknown recipe(s) {unknown}; choose from {RECIPES}")
    torch.set_num_threads(1)
    print(f"python {platform.python_version()} | torch {torch.__version__} | numpy {np.__version__} | "
          f"libauc {libauc.__version__} from {libauc.__file__}")
    X, y = make_classification(n_samples=2000, n_features=20, n_informative=8, weights=[0.95, 0.05], random_state=SEED)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    mu, sd = Xtr.mean(0), Xtr.std(0)  # scaling fit on training data only
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ds = Indexed(Xtr, ytr)
    n, npos = len(ds), int(ytr.sum())
    x_test = torch.tensor(Xte, dtype=torch.float32)
    print(f"train n={n} pos={npos} | test n={len(yte)} pos={int(yte.sum())} | batch={BATCH} sampling_rate={RATE} "
          f"epochs={EPOCHS} seeds: data/model={SEED} sampler={SAMPLER_SEED} | IDs: raw training-set index, data_len={n}")
    for name in names:
        torch.manual_seed(SEED)
        model = torch.nn.Linear(Xtr.shape[1], 1)
        w0 = [p.detach().clone() for p in model.parameters()]
        loss_fn, opt, needs_index = build(name, model, n, npos)
        sampler = DualSampler(ds, batch_size=BATCH, labels=ytr, sampling_rate=RATE, random_seed=SAMPLER_SEED)
        loader = DataLoader(ds, batch_size=BATCH, sampler=sampler, shuffle=False)
        pos_counts, neg_counts, last = [], [], None
        for _ in range(EPOCHS):
            for xb, yb, idx in loader:
                score = torch.sigmoid(model(xb))  # binary recipes: sigmoid once, scores in [0, 1]
                loss = loss_fn(score, yb, idx) if needs_index else loss_fn(score, yb)
                if not torch.isfinite(loss):
                    raise SystemExit(f"{name}: non-finite loss {loss.item()}")
                opt.zero_grad()
                loss.backward()
                opt.step()
                pos_counts.append(int(yb.sum()))
                neg_counts.append(len(yb) - int(yb.sum()))
                last = loss.item()
        moved = sum(float((p.detach() - q).abs().sum()) for p, q in zip(model.parameters(), w0))
        with torch.no_grad():  # evaluate the whole held-out split at once, outside the training loss
            s = torch.sigmoid(model(x_test)).numpy().ravel()
        if not np.isfinite(s).all() or moved == 0 or min(pos_counts) == 0 or min(neg_counts) == 0:
            raise SystemExit(f"{name}: smoke check failed (moved={moved}, min pos={min(pos_counts)}, min neg={min(neg_counts)})")
        print(f"{name:10s} steps={len(pos_counts)} last_loss={last:.4f} param_L1_change={moved:.3f} "
              f"pos/batch={min(pos_counts)}-{max(pos_counts)} | test AUROC={auc_roc_score(yte, s):.3f} "
              f"AP={auc_prc_score(yte, s):.3f} pAUC(FPR<=0.3, sklearn-standardized)={pauc_roc_score(yte, s, max_fpr=0.3):.3f}")


if __name__ == "__main__":
    main(sys.argv[1:] or RECIPES)
