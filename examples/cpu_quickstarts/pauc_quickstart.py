"""CPU SOPAs example: train a pAUC surrogate and report held-out pAUC."""
import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from libauc.losses import pAUCLoss
from libauc.optimizers import SOPAs
from libauc.sampler import DualSampler

torch.manual_seed(42)
torch.set_num_threads(1)
device = torch.device("cpu")
X, y = make_classification(n_samples=1000, n_features=20, n_informative=8,
                           weights=[0.9, 0.1], random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
scaler = StandardScaler().fit(X_train)
x_train = torch.tensor(scaler.transform(X_train), dtype=torch.float32, device=device)
x_test = torch.tensor(scaler.transform(X_test), dtype=torch.float32, device=device)
target = torch.tensor(y_train, dtype=torch.float32, device=device).reshape(-1, 1)
indices = torch.arange(len(target), device=device)
dataset = torch.utils.data.TensorDataset(x_train, target, indices)
sampler = DualSampler(dataset, batch_size=64, labels=y_train,
                      sampling_rate=0.1, random_seed=42)
loader = torch.utils.data.DataLoader(dataset, batch_size=64, sampler=sampler)

model = torch.nn.Linear(X.shape[1], 1).to(device)
loss_fn = pAUCLoss(mode="SOPAs", data_len=len(target), device=device)
optimizer = SOPAs(model.parameters(), lr=0.03, mode="adam", device=device)

# DualSampler gives both classes; indices remain tied to training examples.
def batches():
    while True:
        yield from loader

stream = batches()
for _ in range(200):
    xb, yb, idx = next(stream)
    optimizer.zero_grad()
    loss = loss_fn(torch.sigmoid(model(xb)), yb, idx)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    scores = model(x_test).reshape(-1).numpy()
assert np.isfinite(scores).all()
print(f"LibAUC SOPAs: held-out standardized pAUC (max_fpr=0.3)={roc_auc_score(y_test, scores, max_fpr=0.3):.3f}")
