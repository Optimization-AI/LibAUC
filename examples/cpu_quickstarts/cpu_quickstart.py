"""CPU-only LibAUC smoke test on synthetic imbalanced binary data."""
import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from libauc.losses import AUCMLoss
from libauc.optimizers import PESG

torch.manual_seed(42)
torch.set_num_threads(1)
X, y = make_classification(n_samples=1000, n_features=20, n_informative=8,
                           weights=[0.9, 0.1], random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
x_train = torch.tensor(X_train, dtype=torch.float32)
target = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
x_test = torch.tensor(X_test, dtype=torch.float32)

auc_model = torch.nn.Linear(X.shape[1], 1)
auc_loss = AUCMLoss(version="v2", device=torch.device("cpu"))
auc_opt = PESG(auc_model.parameters(), auc_loss, lr=0.05, device=torch.device("cpu"))

for _ in range(100):
    auc_opt.zero_grad()
    auc_loss(torch.sigmoid(auc_model(x_train)), target).backward()
    auc_opt.step()

with torch.no_grad():
    scores = auc_model(x_test).reshape(-1).numpy()
assert np.isfinite(scores).all()
auroc = roc_auc_score(y_test, scores)
print(f"LibAUC: held-out AUROC={auroc:.3f}")
