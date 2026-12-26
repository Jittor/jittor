"""Torch-grade tests for *torch-compatible* triton on jittor.

These lock the second half of "triton support": code written against ``torch``
(jittor's torch shim, i.e. ``import jittor as torch`` / a deployed ``torch``
redirect) that launches real ``@triton.jit`` kernels must run on jittor. Under
the shim a "torch tensor" *is* a jittor ``Var``; the bridge
(:mod:`jittor.compat.triton.backend`) also duck-types any tensor with
``data_ptr``/``dtype``/``shape`` so a genuine ``torch.Tensor`` works too.

Each kernel is created with the ``torch`` API and checked against an independent
numpy reference. Skipped unless real upstream triton + CUDA + an importable
``torch`` are all present.

Run:  python -m pytest compat/tests/triton/test_triton_torch_compat.py
"""

from _helpers import capability as _test_capability
import importlib.util
import unittest
import numpy as np

import jittor as jt


_HAVE = bool(
    _test_capability.check_accelerator('cuda', backend=jt).enabled
    and importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("triton") is not None
)
_shim = None
torch = None
triton = None
tl = None


def _define_kernels():

    @triton.jit
    def add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        tl.store(o_ptr + i, tl.load(x_ptr + i, mask=m) + tl.load(y_ptr + i, mask=m), mask=m)

    @triton.jit
    def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                      sam, sak, sbk, sbn, scm, scn,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak
        b_ptrs = b_ptr + offs_k[:, None] * sbk + offs_n[None, :] * sbn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k, other=0.0)
            acc += tl.dot(a, b, allow_tf32=False)
            a_ptrs += BLOCK_K * sak
            b_ptrs += BLOCK_K * sbk
        c_ptrs = c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn
        tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    @triton.jit
    def softmax_kernel(out_ptr, in_ptr, in_stride, out_stride, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(in_ptr + row * in_stride + cols, mask=mask, other=-float("inf"))
        x = x - tl.max(x, axis=0)
        num = tl.exp(x)
        tl.store(out_ptr + row * out_stride + cols, num / tl.sum(num, axis=0), mask=mask)

    @triton.jit
    def increment_alias(out_ptr, x_ptr, n: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        value = tl.load(x_ptr + offsets, offsets < n, other=0)
        tl.store(out_ptr + offsets, value + .25, offsets < n)

    @triton.jit
    def increment_unnamed(c_ptr, x_ptr, n: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        value = tl.load(x_ptr + offsets, offsets < n, other=0)
        tl.store(c_ptr + offsets, value + .25, offsets < n)

    return add_kernel, matmul_kernel, softmax_kernel, increment_alias, increment_unnamed


def setUpModule():
    global _shim, torch, triton, tl
    global add_kernel, matmul_kernel, softmax_kernel, increment_alias, increment_unnamed
    if not _HAVE:
        return
    try:
        import jittor.compat.triton as shim_module
        import torch as torch_module
        import triton as triton_module
        import triton.language as language_module

        if not shim_module.backend.is_available():
            raise RuntimeError("real Triton backend is unavailable")
    except Exception as error:
        raise unittest.SkipTest("real Triton backend is unavailable: {}".format(error))
    _shim = shim_module
    torch = torch_module
    triton = triton_module
    tl = language_module
    (add_kernel, matmul_kernel, softmax_kernel,
     increment_alias, increment_unnamed) = _define_kernels()


def _cuda(t):
    """Best-effort: ensure a torch-shim tensor is on CUDA (it is, under use_cuda)."""
    return t.cuda() if hasattr(t, "cuda") and not bool(getattr(t, "is_cuda", True)) else t


@unittest.skipUnless(_HAVE, "real triton + CUDA + torch (shim) not available")
class TestTritonTorchCompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from _helpers.runtime_policy import fixture_stack
        _test_policy_stack = fixture_stack(cls, class_scope=True)
        try:
            super().setUpClass()
            cls._previous_use_cuda = jt.introspection.policy.runtime.use_cuda
            try:
                _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=1))
                if not _shim.activate_bridge():
                    raise unittest.SkipTest("jittor Triton bridge is unavailable")
            except BaseException:
                _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=cls._previous_use_cuda))
                raise
        except BaseException:
            _test_policy_stack.close()
            raise

    @classmethod
    def tearDownClass(cls):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            try:
                _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=cls._previous_use_cuda))
            finally:
                super().tearDownClass()

    def ac(self, got, ref, atol=1e-5, rtol=1e-5, msg=""):
        g, r = np.asarray(got), np.asarray(ref)
        np.testing.assert_allclose(g, r, atol=atol, rtol=rtol, err_msg=msg)

    def test_torch_tensor_is_bridged(self):
        # A 'torch' tensor must be recognised as a launchable device tensor.
        t = _cuda(torch.zeros(8))
        self.assertTrue(_shim.backend._is_tensor(t))
        self.assertTrue(_shim.backend._tensor_is_cuda(t),
                        "torch tensor should be on CUDA under use_cuda=1")

    def test_torch_vector_add(self):
        n = 4096
        xn = np.random.RandomState(0).randn(n).astype("float32")
        yn = np.random.RandomState(1).randn(n).astype("float32")
        x = _cuda(torch.tensor(xn)); y = _cuda(torch.tensor(yn))
        o = _cuda(torch.zeros(n))
        add_kernel[(triton.cdiv(n, 256),)](x, y, o, n, BLOCK=256)
        self.ac(o.numpy(), xn + yn, atol=1e-6, msg="torch add")

    def test_torch_empty_like_output(self):
        # idiomatic torch+triton: allocate the output with torch.empty_like
        n = 1000
        xn = np.random.RandomState(2).randn(n).astype("float32")
        yn = np.random.RandomState(3).randn(n).astype("float32")
        x = _cuda(torch.tensor(xn)); y = _cuda(torch.tensor(yn))
        o = torch.empty_like(x)
        add_kernel[(triton.cdiv(n, 128),)](x, y, o, n, BLOCK=128)
        self.ac(o.numpy(), xn + yn, atol=1e-6, msg="torch empty_like out")

    def test_torch_matmul(self):
        M = N = K = 192
        BM = BN = BK = 32
        an = np.random.RandomState(4).randn(M, K).astype("float32")
        bn = np.random.RandomState(5).randn(K, N).astype("float32")
        a = _cuda(torch.tensor(an)); b = _cuda(torch.tensor(bn))
        c = _cuda(torch.zeros(M, N))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        matmul_kernel[grid](a, b, c, M, N, K, K, 1, N, 1, N, 1,
                            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        self.ac(c.numpy(), an @ bn, atol=1e-2, rtol=1e-3, msg="torch matmul")

    def test_pointer_alias_preserves_inplace_writes(self):
        from unittest.mock import patch
        import os

        # Exercise real guarded launches, regardless of a developer's guard
        # opt-out. Both recognized and unknown output names must preserve aliasing.
        with patch.dict(os.environ, {"JITTOR_TRITON_GUARD_ENABLE": "1",
                                    "JITTOR_TRITON_COPY_BOUNCED_INPUTS_BACK": "1"}):
            for dtype in (torch.float32, torch.bfloat16):
                for kernel in (increment_alias, increment_unnamed):
                    for mode in ("separate", "same-object", "same-storage-view", "offset-view"):
                        with self.subTest(dtype=str(dtype), kernel=kernel.__name__, mode=mode):
                            source = np.arange(17, dtype="float32") / 16
                            parent = torch.tensor(source, device="cuda", dtype=dtype)
                            value = parent[:16]
                            if mode == "separate":
                                output = torch.empty_like(value)
                            elif mode == "same-object":
                                output = value
                            elif mode == "same-storage-view":
                                output = value.view(16)
                            else:
                                output = parent[1:]
                            kernel[(1,)](output, value, 16, BLOCK=32)
                            torch.cuda.synchronize()
                            np.testing.assert_array_equal(
                                output.float().cpu().numpy(), source[:16] + .25)
                            if mode == "separate":
                                np.testing.assert_array_equal(value.float().cpu().numpy(), source[:16])

    def test_torch_softmax_2d(self):
        M, Ncols = 48, 333
        xn = (np.random.RandomState(6).randn(M, Ncols).astype("float32")) * 2.0
        e = np.exp(xn - xn.max(1, keepdims=True)); ref = e / e.sum(1, keepdims=True)
        x = _cuda(torch.tensor(xn)); o = _cuda(torch.zeros(M, Ncols))
        BLOCK = triton.next_power_of_2(Ncols)
        softmax_kernel[(M,)](o, x, Ncols, Ncols, Ncols, BLOCK=BLOCK)
        self.ac(o.numpy(), ref, atol=1e-5, msg="torch softmax 2d")

    def test_callable_grid_runtime_mutations_and_call_count_torch_mode(self):
        """P0#3 / Astra P0-1 in Torch-shim mode: tuple & list callable grids on Autotuner & Heuristics."""
        import contextlib
        from unittest import mock
        from jittor._runtime.fallback import forbid_backend_fallbacks
        from jittor.compat.triton import backend as tb

        n = 1024
        x = torch.ones((n,), device="cuda", dtype=torch.float32)
        alt = torch.full((n,), 4.0, device="cuda", dtype=torch.float32)
        torch.cuda.synchronize()

        with forbid_backend_fallbacks():
            for disable_c_plan in (False, True):
                with contextlib.ExitStack() as stack:
                    if disable_c_plan:
                        stack.enter_context(mock.patch.object(tb, "_build_c_plan_common", return_value=None))

                    @triton.autotune(
                        configs=[
                            triton.Config({"BLOCK": 128}, num_warps=2),
                            triton.Config({"BLOCK": 256}, num_warps=4),
                        ],
                        key=["n"],
                    )
                    @triton.jit
                    def _at_add_bias(x, y, n, bias, BLOCK: tl.constexpr):
                        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                        m = offs < n
                        tl.store(y + offs, tl.load(x + offs, mask=m, other=0.0) + bias, mask=m)

                    @triton.heuristics({"BLOCK": lambda args: 128})
                    @triton.jit
                    def _heur_add_bias(x, y, n, bias, BLOCK: tl.constexpr):
                        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                        m = offs < n
                        tl.store(y + offs, tl.load(x + offs, mask=m, other=0.0) + bias, mask=m)

                    y = torch.empty_like(x)
                    warm_g = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
                    for _ in range(3):
                        _at_add_bias[warm_g](x, y, n, 2.0)
                        _heur_add_bias[warm_g](x=x, y=y, n=n, bias=2.0)
                    torch.cuda.synchronize()

                    for disp_name, invoke in (
                        ("autotuner_pos", lambda g, yv: _at_add_bias[g](x, yv, n, 2.0)),
                        ("heuristics_kw", lambda g, yv: _heur_add_bias[g](x=x, y=yv, n=n, bias=2.0)),
                    ):
                        for grid_kind in ("tuple", "list"):
                            for case, mut_x, mut_bias, exp in (
                                ("none", False, None, 3.0),
                                ("bias_float", False, 8.0, 9.0),
                                ("bias_int", False, 8, 9.0),
                                ("x_alt", True, None, 6.0),
                                ("both_float", True, 8.0, 12.0),
                                ("both_int", True, 8, 12.0),
                            ):
                                with self.subTest(
                                    disable_c_plan=disable_c_plan,
                                    disp=disp_name,
                                    grid_kind=grid_kind,
                                    case=case,
                                ):
                                    out = torch.full((n,), -1.0, device="cuda", dtype=torch.float32)
                                    calls = [0]

                                    def _grid(meta, _mx=mut_x, _mb=mut_bias, _gk=grid_kind, _c=calls):
                                        _c[0] += 1
                                        if _mx:
                                            meta["x"] = alt
                                        if _mb is not None:
                                            meta["bias"] = _mb
                                        blk = triton.cdiv(n, meta["BLOCK"])
                                        return [blk] if _gk == "list" else (blk,)

                                    invoke(_grid, out)
                                    torch.cuda.synchronize()
                                    self.assertEqual(calls[0], 1)
                                    np.testing.assert_allclose(
                                        out.cpu().numpy(),
                                        np.full((n,), exp, dtype=np.float32),
                                        atol=1e-5,
                                    )

    def test_fp_scalar_signed_zero_and_overflow_torch_mode(self):
        """P0#4 / Astra P1-1 in Torch-shim mode: -0.0 after +0.0 and 1e50 twice -> +inf."""
        import contextlib
        from unittest import mock
        from jittor._runtime.fallback import forbid_backend_fallbacks
        from jittor.compat.triton import backend as tb

        n = 128
        out = torch.empty((n,), device="cuda", dtype=torch.float32)
        seq = [3.0, 3.0, 3.0, 0.0, -0.0, 5.0, 1e50, 1e50, -1e50, 2.0]

        with forbid_backend_fallbacks():
            for disable_c_plan in (False, True):
                with contextlib.ExitStack() as stack:
                    if disable_c_plan:
                        stack.enter_context(mock.patch.object(tb, "_build_c_plan_common", return_value=None))

                    @triton.heuristics({"BLOCK": lambda args: 128})
                    @triton.jit
                    def _fill_fp32(out_ptr, n, val, BLOCK: tl.constexpr):
                        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                        m = offs < n
                        tl.store(out_ptr + offs, tl.full([BLOCK], val, tl.float32), mask=m)

                    for v in seq:
                        out.fill_(-99.0)
                        _fill_fp32[(1,)](out_ptr=out, n=n, val=v)
                        torch.cuda.synchronize()
                        arr = out.cpu().numpy()
                        if v == 0.0:
                            self.assertTrue(bool(np.all(arr == 0.0)))
                            self.assertEqual(int(np.sum(np.signbit(arr))), n if np.signbit(v) else 0)
                        elif v > 3.4028235e38:
                            self.assertTrue(bool(np.all(np.isposinf(arr))))
                        elif v < -3.4028235e38:
                            self.assertTrue(bool(np.all(np.isneginf(arr))))
                        else:
                            np.testing.assert_allclose(arr, np.full((n,), np.float32(v), dtype=np.float32))

    def test_torch_cuda_stream_with_warmed_fastplan(self):
        """#18880 CP-6 in Torch-shim mode: warmed FastPlan respects torch.cuda.stream context."""
        from jittor._runtime.fallback import forbid_backend_fallbacks

        @triton.heuristics({"BLOCK": lambda args: 128})
        @triton.jit
        def _inc_k(x, y, n, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            tl.store(y + offs, tl.load(x + offs, mask=m, other=0.0) + 2.0, mask=m)

        n = 128
        x = torch.ones((n,), device="cuda", dtype=torch.float32)
        y = torch.empty_like(x)
        with forbid_backend_fallbacks():
            for _ in range(3):
                _inc_k[(1,)](x=x, y=y, n=n)
            torch.cuda.synchronize()
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                x2 = x * 3.0
                y2 = torch.empty_like(x2)
                _inc_k[(1,)](x=x2, y=y2, n=n)
            s.synchronize()
            np.testing.assert_allclose(y2.cpu().numpy(), np.full((n,), 5.0, dtype=np.float32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
