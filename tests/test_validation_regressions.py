"""Regression tests for issues found while validating the LibAUC experiment guide.

Run from the repository root against this checkout (stdlib unittest):

    PYTHONPATH="$PWD" python -m unittest discover -s tests -v

Device tests run on CUDA and/or MPS when available and are skipped otherwise.
"""
import os
import unittest

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import libauc
from libauc.losses import AUCMLoss, pAUC_CVaR_Loss, pAUCLoss, tpAUC_CVaR_loss
from libauc.metrics import pauc_roc_score
from libauc.optimizers import PDSCA, STACO
from libauc.losses import CompositionalAUCLoss
from libauc.sampler import DualSampler

CPU = torch.device("cpu")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _accelerators():
    devs = []
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        devs.append(torch.device("mps"))
    return devs


def _batch():
    # positives first, as DualSampler yields them; IDs are raw training-set IDs.
    y = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0], dtype=torch.float32)
    p = torch.tensor([0.9, 0.4, 0.2, 0.8, 0.3, 0.1, 0.05, 0.5]).reshape(-1, 1)
    ids = torch.tensor([5, 2, 7, 0, 1, 3, 4, 6])
    return p, y, ids


class TestImportsThisCheckout(unittest.TestCase):
    def test_libauc_is_imported_from_this_checkout(self):
        self.assertTrue(os.path.abspath(libauc.__file__).startswith(REPO_ROOT + os.sep), libauc.__file__)


class TestPositiveStateIdsHelper(unittest.TestCase):
    """Direct checks of the shared ID helper, with and without a target device."""

    def setUp(self):
        from libauc.losses.auc import _positive_state_ids
        self.f = _positive_state_ids
        _, y, self.ids = _batch()
        self.mask = y == 1
        self.devices = [None, CPU] + _accelerators()

    def test_malformed_lengths_rejected_for_every_device(self):
        for dev in self.devices:
            for n in (0, 1, 2, 4, 7, 9):
                with self.subTest(device=str(dev), len=n):
                    with self.assertRaises(ValueError):
                        self.f(torch.arange(n), self.mask, 8, 8, "test", dev)

    def test_valid_full_and_positive_only_ids_for_every_device(self):
        expected = [5, 2, 7]
        for dev in self.devices:
            for kind, x in (("full", self.ids), ("positive-only", self.ids[self.mask])):
                with self.subTest(device=str(dev), ids=kind):
                    out = self.f(x, self.mask, 8, 8, "test", dev)
                    self.assertEqual(out.dtype, torch.int64)
                    self.assertEqual(out.tolist(), expected)
                    if dev is not None:
                        self.assertEqual(out.device.type, torch.device(dev).type)

    def test_out_of_range_rejected_for_every_device(self):
        for dev in self.devices:
            for x in (torch.tensor([5, -1, 7]), torch.tensor([5, 2, 8])):
                with self.subTest(device=str(dev), ids=x.tolist()):
                    with self.assertRaises(ValueError):
                        self.f(x, self.mask, 8, 8, "test", dev)


class TestTwoWayPaucBoundaries(unittest.TestCase):
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.4, 0.2, 0.8, 0.3, 0.1, 0.05, 0.5])

    def test_one_way_matches_sklearn_standardized(self):
        self.assertAlmostEqual(pauc_roc_score(self.y, self.s, max_fpr=0.3),
                               roc_auc_score(self.y, self.s, max_fpr=0.3))

    def test_full_negative_tail(self):
        # max_fpr=1 keeps all 5 negatives; min_tpr=0.5 keeps round(3*0.5)=2 lowest positives (0.2, 0.4).
        expected = roc_auc_score([1, 1, 0, 0, 0, 0, 0], [0.4, 0.2, 0.8, 0.3, 0.1, 0.05, 0.5])
        self.assertAlmostEqual(pauc_roc_score(self.y, self.s, max_fpr=1.0, min_tpr=0.5), expected)

    def test_rounding_up_to_full_negative_tail(self):
        # round(5*0.99)=5 negatives -> previously ValueError: kth(=5) out of bounds
        self.assertAlmostEqual(pauc_roc_score(self.y, self.s, max_fpr=0.99, min_tpr=0.5),
                               pauc_roc_score(self.y, self.s, max_fpr=1.0, min_tpr=0.5))

    def test_full_positive_tail(self):
        # round(3*(1-0.01))=3 positives; round(5*0.4)=2 top negatives (0.8, 0.5)
        expected = roc_auc_score([1, 1, 1, 0, 0], [0.9, 0.4, 0.2, 0.8, 0.5])
        self.assertAlmostEqual(pauc_roc_score(self.y, self.s, max_fpr=0.4, min_tpr=0.01), expected)

    def test_both_full_tails_equal_full_auroc(self):
        self.assertAlmostEqual(pauc_roc_score(self.y, self.s, max_fpr=1.0, min_tpr=1e-6),
                               roc_auc_score(self.y, self.s))

    def test_interior_region_unchanged(self):
        # 2 lowest positives (0.2, 0.4) vs 2 highest negatives (0.8, 0.5): every pair misordered.
        self.assertEqual(pauc_roc_score(self.y, self.s, max_fpr=0.4, min_tpr=0.5), 0.0)


class _IndexContractMixin:
    """Shared index-contract checks; subclasses define make_loss() and state()."""

    def _call(self, loss, ids, p=None, y=None):
        p0, y0, _ = _batch()
        p = (p0 if p is None else p).clone().requires_grad_(True)
        y = y0 if y is None else y
        out = loss(p, y, ids)
        out.backward()
        return out.detach(), p.grad.detach()

    def test_full_batch_and_positive_only_ids_match(self):
        _, y, ids = _batch()
        full, pos_only = self.make_loss(), self.make_loss()
        for _ in range(3):  # several steps so that state feeds back into the loss
            l1, g1 = self._call(full, ids)
            l2, g2 = self._call(pos_only, ids[y == 1])
            self.assertTrue(torch.isfinite(l1))
            torch.testing.assert_close(l1, l2)
            torch.testing.assert_close(g1, g2)
            for a, b in zip(self.state(full), self.state(pos_only)):
                torch.testing.assert_close(a, b)

    def test_interleaved_labels_full_and_positive_only_ids_match(self):
        # Labels not positives-first: positive-only IDs must follow the positives' batch order.
        y = torch.tensor([0, 1, 0, 1, 0, 0, 1, 0], dtype=torch.float32)
        p = torch.tensor([0.8, 0.4, 0.3, 0.9, 0.1, 0.5, 0.2, 0.05]).reshape(-1, 1)
        ids = torch.tensor([3, 6, 0, 1, 4, 5, 2, 7])
        pos_only = ids[y == 1]
        self.assertEqual(pos_only.tolist(), [6, 1, 2])
        full_loss, pos_loss = self.make_loss(), self.make_loss()
        for _ in range(3):
            l1, g1 = self._call(full_loss, ids, p=p, y=y)
            l2, g2 = self._call(pos_loss, pos_only, p=p, y=y)
            self.assertTrue(torch.isfinite(l1))
            torch.testing.assert_close(l1, l2)
            torch.testing.assert_close(g1, g2)
            for a, b in zip(self.state(full_loss), self.state(pos_loss)):
                torch.testing.assert_close(a, b)
        # only the positives' rows (IDs 6, 1, 2) carry per-positive state changes
        fresh = self.make_loss()
        changed = set((self.state(full_loss)[0] != self.state(fresh)[0]).any(dim=1).nonzero().reshape(-1).tolist())
        self.assertTrue(changed and changed <= {6, 1, 2}, changed)

    def test_only_positive_rows_updated(self):
        _, y, ids = _batch()
        loss = self.make_loss()
        before = [t.clone() for t in self.state(loss)]
        self._call(loss, ids)
        per_row_before, per_row_after = before[0], self.state(loss)[0]
        changed = set((per_row_after != per_row_before).any(dim=1).nonzero().reshape(-1).tolist())
        self.assertTrue(changed and changed <= set(ids[y == 1].tolist()), changed)

    def test_negative_ids_of_negatives_are_ignored(self):
        # tutorial scheme: compact positive IDs, -1 for negatives
        _, y, _ = _batch()
        compact = torch.tensor([0, 1, 2, -1, -1, -1, -1, -1])
        a, b = self.make_loss(), self.make_loss()
        torch.testing.assert_close(self._call(a, compact)[0], self._call(b, torch.tensor([0, 1, 2]))[0])

    def _assert_rejected(self, ids, exc=ValueError):
        loss = self.make_loss()
        before = [t.clone() for t in self.state(loss)]
        p, y, _ = _batch()
        with self.assertRaises(exc):
            loss(p.clone().requires_grad_(True), y, ids)
        for a, b in zip(before, self.state(loss)):
            torch.testing.assert_close(a, b)  # state untouched by a rejected call

    def test_malformed_length_rejected(self):
        for n in (0, 2, 4, 7, 9):
            with self.subTest(len=n):
                self._assert_rejected(torch.arange(n))

    def test_negative_positive_id_rejected(self):
        _, y, ids = _batch()
        bad = ids.clone(); bad[1] = -1  # sample 1 is positive
        self._assert_rejected(bad)
        self._assert_rejected(torch.tensor([0, -1, 2]))

    def test_out_of_range_positive_id_rejected(self):
        _, y, ids = _batch()
        bad = ids.clone(); bad[0] = self.state_len
        self._assert_rejected(bad)
        self._assert_rejected(torch.tensor([0, 1, self.state_len]))

    def test_out_of_range_negative_id_ignored(self):
        _, y, ids = _batch()
        ok = ids.clone(); ok[3] = 10 ** 6  # sample 3 is negative; its ID is not used
        self._call(self.make_loss(), ok)

    def test_bool_and_float_ids_rejected(self):
        _, y, ids = _batch()
        for bad in (ids.float(), ids.double(), ids % 2 == 1, (ids % 2 == 1)[y == 1]):
            with self.subTest(dtype=bad.dtype, len=len(bad)):
                self._assert_rejected(bad, exc=TypeError)

    def test_integer_dtypes_are_ids(self):
        # int64/int32 worked before; int16/int8 raised and uint8 was read as a mask. All now mean IDs.
        _, y, ids = _batch()
        ref = self.make_loss()
        ref_out = self._call(ref, ids)
        for dt in (torch.int32, torch.int16, torch.int8, torch.uint8):
            for kind, x in (("full", ids), ("positive-only", ids[y == 1])):
                with self.subTest(dtype=dt, ids=kind):
                    loss = self.make_loss()
                    out = self._call(loss, x.to(dt))
                    torch.testing.assert_close(out[0], ref_out[0])
                    torch.testing.assert_close(out[1], ref_out[1])
                    for a, b in zip(self.state(loss), self.state(ref)):
                        torch.testing.assert_close(a, b)

    def _run_on(self, state_dev, data_dev, idx_dev, ids):
        p, y, _ = _batch()
        loss = self.make_loss(state_dev)
        out = loss(p.to(data_dev), y.to(data_dev), ids.to(idx_dev))
        return out.detach().cpu(), [t.detach().cpu() for t in self.state(loss)]

    def test_index_device_differs_from_labels_and_state(self):
        # Before this change a full-batch index on another device than the labels raised RuntimeError.
        devices = _accelerators()
        if not devices:
            self.skipTest("no CUDA or MPS device available")
        _, y, ids = _batch()
        ref_out, ref_state = self._run_on(CPU, CPU, CPU, ids)
        for acc in devices:
            for state_dev, idx_dev in ((acc, CPU), (CPU, acc)):
                for kind, x in (("full", ids), ("positive-only", ids[y == 1])):
                    with self.subTest(device=str(acc), state=str(state_dev), index=str(idx_dev), ids=kind):
                        out, state = self._run_on(state_dev, state_dev, idx_dev, x)
                        torch.testing.assert_close(out, ref_out)
                        for a, b in zip(state, ref_state):
                            torch.testing.assert_close(a, b)


class TestPaucCVaRIndexContract(_IndexContractMixin, unittest.TestCase):
    state_len = 8

    def make_loss(self, device=CPU):
        return pAUC_CVaR_Loss(data_len=self.state_len, pos_len=3, beta=0.5, eta=1.0, device=device)

    def state(self, loss):
        return [loss.u_pos]

    def test_non_tensor_ids_rejected_as_at_head(self):
        # HEAD also rejected these (check_tensor_shape requires a torch tensor); contract: integer tensors only.
        _, y, ids = _batch()
        for x in (ids.numpy(), ids.numpy().astype(np.int32), ids.tolist(), tuple(ids.tolist()),
                  ids[y == 1].numpy(), ids[y == 1].tolist()):
            with self.subTest(type=type(x).__name__, len=len(x)):
                self._assert_rejected(x)


class TestTpaucCVaRIndexContract(_IndexContractMixin, unittest.TestCase):
    state_len = 8

    def make_loss(self, device=CPU):
        return tpAUC_CVaR_loss(data_length=self.state_len, alpha=0.1, beta_0=0.1, beta_1=0.1, device=device)

    def state(self, loss):
        return [loss.s1, loss.u, loss.dual_var, loss.s2]

    def test_numpy_ids_match_tensor_ids(self):
        # Full-batch np.int64/np.int32 worked at HEAD and must keep working; positive-only and
        # np.uint8 IDs (UnboundLocalError / mask semantics at HEAD) now follow the same contract.
        _, y, ids = _batch()
        ref = self.make_loss()
        ref_out = self._call(ref, ids)
        for dt in (np.int64, np.int32, np.uint8):
            for kind, x in (("full", ids.numpy()), ("positive-only", ids[y == 1].numpy())):
                with self.subTest(dtype=np.dtype(dt).name, ids=kind):
                    loss = self.make_loss()
                    out = self._call(loss, x.astype(dt))
                    torch.testing.assert_close(out[0], ref_out[0])
                    torch.testing.assert_close(out[1], ref_out[1])
                    for a, b in zip(self.state(loss), self.state(ref)):
                        torch.testing.assert_close(a, b)

    def test_numpy_negative_stride_ids_match_tensor_ids(self):
        # HEAD accepted full-batch NumPy views with negative strides (e.g. ids[::-1]); keep that working.
        _, y, ids = _batch()
        ref = self.make_loss()
        ref_out = self._call(ref, ids)
        reversed_base = ids.numpy()[::-1].copy()
        for dt in (np.int64, np.int32):
            for kind, x in (("full", reversed_base.astype(dt)[::-1]),
                            ("positive-only", ids[y == 1].numpy()[::-1].copy().astype(dt)[::-1])):
                with self.subTest(dtype=np.dtype(dt).name, ids=kind):
                    self.assertLess(x.strides[0], 0)
                    loss = self.make_loss()
                    out = self._call(loss, x)
                    torch.testing.assert_close(out[0], ref_out[0])
                    torch.testing.assert_close(out[1], ref_out[1])
                    for a, b in zip(self.state(loss), self.state(ref)):
                        torch.testing.assert_close(a, b)

    def test_numpy_bool_and_float_ids_rejected(self):
        _, y, ids = _batch()
        for x in (ids.numpy().astype(np.float64), ids.numpy() % 2 == 1):
            with self.subTest(dtype=x.dtype.name):
                self._assert_rejected(x, exc=TypeError)

    def test_list_and_tuple_ids_rejected(self):
        # HEAD raised AttributeError ('list' has no 'reshape'); now a clear TypeError, state untouched.
        _, y, ids = _batch()
        for x in (ids.tolist(), tuple(ids.tolist()), ids[y == 1].tolist()):
            with self.subTest(type=type(x).__name__, len=len(x)):
                self._assert_rejected(x, exc=TypeError)

    def test_exported_and_wrapped(self):
        import libauc.losses as L
        self.assertIn("tpAUC_CVaR_loss", L.__all__ if hasattr(L, "__all__") else dir(L))
        self.assertIsInstance(pAUCLoss(mode="STACO", data_length=4, device=CPU).loss_fn, tpAUC_CVaR_loss)


class TestStacoTutorialLoop(unittest.TestCase):
    """The STACO tutorial passes index[:num_pos] from DualSampler (positive-only IDs)."""

    def test_dualsampler_positive_only_ids_train(self):
        torch.manual_seed(0)
        n, d = 200, 5
        X = torch.randn(n, d)
        y = (torch.rand(n) < 0.2).float()
        pos = torch.nonzero(y).reshape(-1)
        compact = torch.full((n,), -1, dtype=torch.long)
        compact[pos] = torch.arange(len(pos))
        ds = torch.utils.data.TensorDataset(X, y, compact)
        bs, rate = 16, 0.5
        num_pos = round(bs * rate)
        sampler = DualSampler(ds, batch_size=bs, labels=y.numpy(), sampling_rate=rate, random_seed=0)
        loader = torch.utils.data.DataLoader(ds, batch_size=bs, sampler=sampler, shuffle=False)
        model = torch.nn.Linear(d, 1)
        w0 = [q.detach().clone() for q in model.parameters()]
        loss_fn = tpAUC_CVaR_loss(data_length=sampler.pos_len, alpha=1e-3, beta_0=1e-3, beta_1=1e-3, device=CPU)
        opt = STACO(model.parameters(), mode="adam", lr=1e-2, device=CPU)
        for xb, yb, idx in loader:
            self.assertTrue(torch.equal(idx[:num_pos], idx[yb == 1]))  # positives come first
            opt.zero_grad()
            loss = loss_fn(torch.sigmoid(model(xb)), yb, idx[:num_pos])
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()
        moved = sum(float((a.detach() - b).abs().sum()) for a, b in zip(model.parameters(), w0))
        self.assertGreater(moved, 0.0)


class TestPDSCADevice(unittest.TestCase):
    def test_default_device_is_auto(self):
        model = torch.nn.Linear(3, 1)
        loss = CompositionalAUCLoss(device=CPU)
        opt = PDSCA(model.parameters(), loss_fn=loss, verbose=False)
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        self.assertEqual(torch.device(opt.device).type, expected)


class TestAUCMLoss(unittest.TestCase):
    def test_v2_masked_mean_counts_zero_scores(self):
        # Regression for commit 42d687d: the old count_nonzero mean skipped exact-zero scores.
        loss = AUCMLoss(margin=1.0, version="v2", device=CPU)
        p = torch.tensor([0.0, 1.0, 0.0, 0.5]).reshape(-1, 1)
        y = torch.tensor([1, 1, 0, 0.]).reshape(-1, 1)
        a, b, alpha = float(loss.a), float(loss.b), float(loss.alpha)
        pos, neg = p[y == 1], p[y == 0]
        expected = ((pos - a) ** 2).mean() + ((neg - b) ** 2).mean() \
            + 2 * alpha * (1.0 + neg.mean() - pos.mean()) - alpha ** 2
        torch.testing.assert_close(loss(p, y).reshape(-1), expected.reshape(-1))

    def test_imratio_overwritten_unless_auto_false(self):
        p = torch.rand(4, 1)
        y = torch.tensor([1, 0, 0, 0.]).reshape(-1, 1)
        loss = AUCMLoss(imratio=0.01, device=CPU)
        loss(p, y)
        self.assertAlmostEqual(float(loss.p), 0.25)
        loss = AUCMLoss(imratio=0.01, device=CPU)
        loss(p, y, auto=False)
        self.assertAlmostEqual(float(loss.p), 0.01)


if __name__ == "__main__":
    unittest.main()
