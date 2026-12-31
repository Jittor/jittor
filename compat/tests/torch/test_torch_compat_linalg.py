"""Torch-grade linalg parity tests for ``import torch``.

Part of the torch-grade test-suite rewrite. Compares jittor-as-torch linalg ops against
numpy references. Uses gauge-invariant checks (reconstructions / singular values / |det|)
where the decomposition is sign/rotation-ambiguous (svd, qr, eig).

Run:  python -m pytest compat/tests/torch/test_torch_compat_linalg.py
"""

from _helpers import capability as _test_capability
from _helpers.cupy_bridge import cuda_numpy_code_available
import unittest
import numpy as np
import torch
import jittor as jt

# These reach jt.numpy_code, whose CUDA half goes through the CuPy bridge
# (py_converter hands the callback `cupy` when use_cuda is on). Without
# CuPy the operator raises from inside execution and leaves the CUDA work
# pending for an unrelated later test to trip over.
_DEVICES = [("cpu", 0)] + ([("cuda", 1)]
                           if _test_capability.any_accelerator_enabled(backend=jt)
                           and cuda_numpy_code_available() else [])


def both_devices(fn):
    for name, use_cuda in _DEVICES:
        with jt.flag_scope(use_cuda=use_cuda):
            fn(name)


class Base(unittest.TestCase):
    def ac(self, got, ref, atol=1e-4, rtol=1e-4, msg=""):
        g = np.asarray(got); r = np.asarray(ref)
        np.testing.assert_allclose(g, r, atol=atol, rtol=rtol, err_msg=msg)

    def spd(self, n, seed):
        # a symmetric positive-definite matrix (well-conditioned)
        a = np.random.RandomState(seed).randn(n, n).astype("float64")
        return (a @ a.T + n * np.eye(n)).astype("float32")


class TestLinalg(Base):
    def test_mv(self):
        A = np.random.RandomState(11).randn(3, 4).astype("float32")
        v = np.random.RandomState(12).randn(4).astype("float32")
        ref = A @ v
        def body(dev):
            matrix, vector = torch.tensor(A), torch.tensor(v)
            self.ac(torch.mv(matrix, vector).numpy(), ref, msg=f"torch.mv {dev}")
            self.ac(matrix.mv(vector).numpy(), ref, msg=f"Tensor.mv {dev}")
            out = torch.empty((3,), dtype=torch.float32)
            self.assertIs(torch.mv(matrix, vector, out=out), out, f"torch.mv out identity {dev}")
            self.ac(out.numpy(), ref, msg=f"torch.mv out value {dev}")
            with self.assertRaisesRegex(RuntimeError, "2-D matrix"):
                torch.mv(matrix.reshape(1, 3, 4), vector)
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                matrix.mv(torch.ones((3,)))
        both_devices(body)

    def test_det_slogdet(self):
        A = self.spd(4, 0)
        def body(dev):
            self.ac(float(torch.linalg.det(jt.array(A)).item()), np.linalg.det(A),
                    rtol=1e-3, msg=f"det {dev}")
            s, ld = torch.linalg.slogdet(jt.array(A))
            rs, rld = np.linalg.slogdet(A)
            self.ac(float(s.item()), rs, msg=f"slogdet sign {dev}")
            self.ac(float(ld.item()), rld, rtol=1e-3, msg=f"slogdet logabs {dev}")
        both_devices(body)

    def test_inv(self):
        A = self.spd(5, 1)
        def body(dev):
            inv = torch.linalg.inv(jt.array(A)).numpy(force=True)
            self.ac(inv @ A, np.eye(5), atol=1e-3, msg=f"inv@A==I {dev}")
        both_devices(body)

    def test_solve(self):
        A = self.spd(4, 2); b = np.random.RandomState(3).randn(4, 2).astype("float32")
        def body(dev):
            x = torch.linalg.solve(jt.array(A), jt.array(b)).numpy()
            self.ac(A @ x, b, atol=1e-3, msg=f"A@x==b {dev}")
        both_devices(body)

    def test_solve_left_right_batch_and_out(self):
        A = np.stack([self.spd(3, 20), self.spd(3, 21)])
        B = np.random.RandomState(22).randn(2, 3, 3).astype("float32")
        def body(dev):
            matrix, rhs = jt.array(A), jt.array(B)
            left = torch.linalg.solve(matrix, rhs, left=True)
            right = torch.linalg.solve(matrix, rhs, left=False)
            self.ac(A @ left.numpy(), B, atol=1e-3, msg=f"batched A@X==B {dev}")
            self.ac(right.numpy() @ A, B, atol=1e-3, msg=f"batched X@A==B {dev}")
            out = torch.empty_like(right)
            self.assertIs(torch.linalg.solve(matrix, rhs, left=False, out=out), out)
            self.assertEqual(out.device.type, dev)
            self.ac(out.cpu().numpy(), right.numpy(), atol=1e-5, msg=f"right solve out {dev}")
            # The right solve differentiates through the transposed left solve.
            grad = jt.grad(torch.linalg.solve(matrix, rhs, left=False).sum(), rhs)
            ref = np.ones((2, 3, 3), "float32") @ np.linalg.inv(A).transpose(0, 2, 1)
            self.ac(grad.numpy(), ref, atol=1e-3, msg=f"right solve grad {dev}")
        both_devices(body)

    def test_solve_triangular(self):
        rng = np.random.RandomState(31)
        devices = [("cpu", 0)] + (
            [("cuda", 1)] if _test_capability.any_accelerator_enabled(backend=jt) else []
        )
        for dev, use_cuda in devices:
            with jt.flag_scope(use_cuda=use_cuda):
                # PEFT HRA compact-WY pattern: T @ X = Y^T with lower triangular T
                # plus gradients through Y.
                y_np = rng.randn(16, 4).astype("float32")
                t_np = np.tril(rng.randn(4, 4).astype("float32")) + 3.0 * np.eye(4, dtype="float32")
                t_noisy = t_np.copy()
                t_noisy[np.triu_indices(4, 1)] = np.nan
                y_t = torch.tensor(y_np, requires_grad=True)
                t_t = torch.tensor(t_noisy, requires_grad=True)
                x = torch.linalg.solve_triangular(t_t, y_t.t(), upper=False)
                ref = np.linalg.solve(t_np, y_np.T)
                self.ac(x.detach().numpy(), ref, atol=1e-4, msg=f"hra solve_triangular {dev}")
                out = torch.empty_like(x)
                self.assertIs(
                    torch.linalg.solve_triangular(t_t.detach(), y_t.detach().t(), upper=False, out=out),
                    out,
                )
                self.ac(out.numpy(), ref, atol=1e-4, msg=f"solve_triangular out {dev}")
                (x * x).sum().backward()
                self.assertTrue(np.all(np.isfinite(y_t.grad.numpy())))
                self.assertTrue(np.all(np.isfinite(t_t.grad.numpy())))
                self.assertTrue(np.all(t_t.grad.numpy()[np.triu_indices(4, 1)] == 0))

                # Right solve + unitriangular + broadcast batch.
                a_np = np.triu(rng.randn(2, 1, 4, 4).astype("float32"), 1) + np.eye(4, dtype="float32")
                a_bad_diag = a_np.copy()
                a_bad_diag[..., np.arange(4), np.arange(4)] = np.nan
                b_np = rng.randn(1, 3, 2, 4).astype("float32")
                got = torch.linalg.solve_triangular(
                    torch.tensor(a_bad_diag), torch.tensor(b_np),
                    upper=True, left=False, unitriangular=True,
                )
                ref_r = np.linalg.solve(
                    np.broadcast_to(a_np, (2, 3, 4, 4)).transpose(0, 1, 3, 2),
                    np.broadcast_to(b_np, (2, 3, 2, 4)).transpose(0, 1, 3, 2),
                ).transpose(0, 1, 3, 2)
                self.ac(got.numpy(), ref_r, atol=1e-4, msg=f"solve_triangular right unit {dev}")

                # Input validation errors.
                with self.assertRaises(RuntimeError):
                    torch.linalg.solve_triangular(torch.ones((4,)), torch.ones((4, 2)), upper=True)
                with self.assertRaises(RuntimeError):
                    torch.linalg.solve_triangular(torch.ones((4, 3)), torch.ones((4, 2)), upper=True)
                with self.assertRaises(RuntimeError):
                    torch.linalg.solve_triangular(torch.ones((4, 4)), torch.ones((3, 2)), upper=True)
                with self.assertRaises(RuntimeError):
                    torch.linalg.solve_triangular(
                        torch.ones((3, 3), dtype=torch.int32),
                        torch.ones((3, 2), dtype=torch.int32),
                        upper=True,
                    )

    def test_cholesky(self):
        A = self.spd(4, 4)
        def body(dev):
            L = torch.linalg.cholesky(jt.array(A)).numpy()
            self.ac(L @ L.T, A, atol=1e-3, msg=f"L@L.T==A {dev}")
            self.assertTrue(np.allclose(np.triu(L, 1), 0, atol=1e-4), f"L lower {dev}")
        both_devices(body)

    def test_svd_values_and_recon(self):
        A = np.random.RandomState(5).randn(5, 3).astype("float32")
        def body(dev):
            # torch.linalg.svd defaults to full_matrices=True, so U is (5, 5)
            # for this 5x3 input and only its first k columns take part in the
            # reconstruction. Ask for the reduced form, which is what this
            # check is about.
            U, S, Vh = torch.linalg.svd(jt.array(A), full_matrices=False)
            self.ac(np.sort(S.numpy(force=True))[::-1], np.linalg.svd(A, compute_uv=False),
                    rtol=1e-3, msg=f"singular values {dev}")
            recon = U.numpy(force=True) @ np.diag(S.numpy(force=True)) @ Vh.numpy(force=True)
            self.ac(recon, A, atol=1e-3, msg=f"U@S@Vh==A {dev}")
        both_devices(body)

    def test_singular_values_via_svd(self):
        # Exercise the singular values through the shared canonical SVD path.
        A = np.random.RandomState(6).randn(4, 6).astype("float32")
        def body(dev):
            S = torch.linalg.svd(jt.array(A))[1]
            self.ac(np.sort(S.numpy(force=True))[::-1], np.linalg.svd(A, compute_uv=False),
                    rtol=1e-3, msg=f"singular values via svd {dev}")
        both_devices(body)

    def test_eigh_values(self):
        # eigh returns eigenvalues and eigenvectors; this test consumes the values.
        A = self.spd(4, 7)
        def body(dev):
            w = torch.linalg.eigh(jt.array(A))[0].numpy()
            self.ac(np.sort(w), np.sort(np.linalg.eigvalsh(A)), rtol=1e-3,
                    msg=f"eigh values {dev}")
        both_devices(body)

    def test_qr_recon(self):
        A = np.random.RandomState(8).randn(5, 4).astype("float32")
        def body(dev):
            Q, R = torch.linalg.qr(jt.array(A))
            self.ac(Q.numpy() @ R.numpy(), A, atol=1e-3, msg=f"Q@R==A {dev}")
            self.ac(Q.numpy().T @ Q.numpy(), np.eye(4), atol=1e-3, msg=f"Q orthonormal {dev}")
        both_devices(body)

    def test_matrix_rank(self):
        A = np.random.RandomState(9).randn(5, 3).astype("float32")
        A = np.concatenate([A, A[:, :1]], axis=1)  # rank 3, 4 cols
        def body(dev):
            self.assertEqual(int(torch.linalg.matrix_rank(jt.array(A)).item()), 3,
                             f"matrix_rank {dev}")
        both_devices(body)

    def test_norm(self):
        x = np.random.RandomState(10).randn(3, 4).astype("float32")
        def body(dev):
            self.ac(float(torch.linalg.norm(jt.array(x)).item()),
                    np.linalg.norm(x), rtol=1e-4, msg=f"fro norm {dev}")
            self.ac(float(torch.linalg.norm(jt.array(x[0]), ord=1).item()),
                    np.linalg.norm(x[0], ord=1), rtol=1e-4, msg=f"1-norm {dev}")
        both_devices(body)

    def test_dist(self):
        rng = np.random.RandomState(41)
        x = rng.randn(3, 4).astype("float32")
        y = rng.randn(1, 4).astype("float32")
        diff = x - y
        devices = [("cpu", 0)] + (
            [("cuda", 1)] if _test_capability.any_accelerator_enabled(backend=jt) else []
        )
        for dev, use_cuda in devices:
            with jt.flag_scope(use_cuda=use_cuda):
                tx = torch.tensor(x, requires_grad=True)
                ty = torch.tensor(y, requires_grad=True)
                d2 = torch.dist(tx, ty)
                self.assertEqual(tuple(d2.shape), ())
                self.ac(float(d2.item()), np.linalg.norm(diff.ravel(), 2), rtol=1e-4, msg=f"dist p=2 {dev}")
                self.ac(float(tx.dist(ty, p=1).item()), np.linalg.norm(diff.ravel(), 1), rtol=1e-4, msg=f"Tensor.dist p=1 {dev}")
                self.ac(float(torch.dist(tx, ty, p=0).item()), float(np.count_nonzero(diff)), rtol=1e-4, msg=f"dist p=0 {dev}")
                self.ac(float(torch.dist(tx, ty, p=float("inf")).item()), float(np.max(np.abs(diff))), rtol=1e-4, msg=f"dist p=inf {dev}")
                self.ac(float(torch.dist(tx, ty, p=float("-inf")).item()), float(np.min(np.abs(diff))), rtol=1e-4, msg=f"dist p=-inf {dev}")
                self.ac(float(torch.dist(tx, ty, p=3).item()), np.linalg.norm(diff.ravel(), 3), rtol=1e-4, msg=f"dist p=3 {dev}")
                d2.backward()
                ref_gx = diff / np.linalg.norm(diff.ravel(), 2)
                self.ac(tx.grad.numpy(), ref_gx, atol=1e-4, rtol=1e-4, msg=f"dist grad {dev}")

                # Coincident tensors keep a finite zero gradient for p=2.
                same = torch.tensor(x, requires_grad=True)
                d_zero = torch.dist(same, same.detach())
                self.assertEqual(float(d_zero.item()), 0.0)
                d_zero.backward()
                self.assertTrue(np.all(same.grad.numpy() == 0))

                # Empty tensors return scalar 0.0 for p=2.
                empty = torch.zeros((0, 4), dtype=torch.float32)
                d_empty = torch.dist(empty, empty)
                self.assertEqual(tuple(d_empty.shape), ())
                self.assertEqual(float(d_empty.item()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
