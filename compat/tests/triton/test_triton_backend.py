"""Torch-grade tests for the jittor *real* triton backend (bridge mode).

Unlike the naive tracer exercised by ``test_triton_shim.py`` (which lowers a
narrow 1-D-elementwise subset of ``tl.*`` to whole-Var jittor ops), this suite
runs **real** ``@triton.jit`` kernels: upstream triton compiles them to
PTX/cubin and jittor launches the cubin on its own ``Var`` device pointers via
the CUDA driver API (see :mod:`jittor.compat.triton.backend`). That makes it able
to run kernels the tracer cannot — ``tl.dot`` matmul, 2-D row softmax, fused
layernorm — which is the whole point of "real triton support".

The suite is skipped unless BOTH are true:
  * a genuine upstream ``triton`` is importable (not the jittor shim), and
  * jittor was built with CUDA (``jt.has_cuda``).

Every kernel result is checked against an INDEPENDENT numpy reference.

Run:  python -m pytest compat/tests/triton/test_triton_backend.py
      python -m pytest compat/tests/triton/test_triton_backend.py
"""

from _helpers import capability as _test_capability
import ctypes
import gc
import importlib.util
import importlib.machinery
import os
import sys
import types
import unittest
import weakref
from contextlib import ExitStack
from unittest import mock
import numpy as np

import jittor as jt


#: Inspect package structure without importing a candidate module graph.
#: The Jittor shim also supplies triton.language, but has no upstream compiler.
#: Real compiler/runtime import errors remain failures in the tests below.
try:
    _triton_spec = importlib.util.find_spec("triton")
    _triton_paths = getattr(_triton_spec, "submodule_search_locations", None)
    _HAVE_REAL_TRITON = bool(
        _triton_paths
        and getattr(_triton_spec, "loader", None) is not None
        and not getattr(sys.modules.get("triton"), "__triton_shim__", False)
        and not getattr(sys.modules.get("triton"), "__jittor_triton_shim__", False)
        and importlib.machinery.PathFinder.find_spec("triton.compiler", _triton_paths) is not None
    )
except (ImportError, ValueError):
    _HAVE_REAL_TRITON = False

_HAVE_CUDA = bool(_test_capability.check_accelerator('cuda', backend=jt).enabled)
_HAVE = bool(_HAVE_CUDA and _HAVE_REAL_TRITON)
_shim = None
triton = None
tl = None


# --------------------------------------------------------------------------- #
#  kernels (defined only when the test module starts executing)
# --------------------------------------------------------------------------- #
def _define_kernels():

    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y, mask=mask)

    @triton.jit
    def fma_kernel(x_ptr, y_ptr, z_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        z = tl.load(z_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x * y + z, mask=mask)

    @triton.jit
    def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                      stride_am, stride_ak, stride_bk, stride_bn,
                      stride_cm, stride_cn,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k, other=0.0)
            # allow_tf32=False -> true IEEE fp32 so we can check against numpy
            # tightly (TF32, triton's default on Ampere+, is ~1e-3 relative).
            acc += tl.dot(a, b, allow_tf32=False)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc, mask=mask)

    @triton.jit
    def softmax_kernel(out_ptr, in_ptr, in_stride, out_stride, n_cols,
                       BLOCK: tl.constexpr):
        row = tl.program_id(0)
        in_row = in_ptr + row * in_stride
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(in_row + cols, mask=mask, other=-float("inf"))
        x = x - tl.max(x, axis=0)
        num = tl.exp(x)
        den = tl.sum(num, axis=0)
        tl.store(out_ptr + row * out_stride + cols, num / den, mask=mask)

    @triton.jit
    def mul2_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) * 2.0, mask=m)

    @triton.autotune(configs=[triton.Config({'BLOCK': 128}, num_warps=4),
                              triton.Config({'BLOCK': 1024}, num_warps=8)],
                     key=['n'])
    @triton.jit
    def add_autotuned(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(o_ptr + offs,
                 tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)

    @triton.jit
    def attn_fwd(Q, K, V, Out,
                 stride_qm, stride_qd, stride_kn, stride_kd,
                 stride_vn, stride_vd, stride_om, stride_od,
                 M, N, sm_scale,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
        # Flash-attention forward (online softmax): two tl.dot, tl.trans,
        # masking, and >48KB dynamic shared memory — the canonical hard kernel.
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        q = tl.load(Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                    mask=offs_m[:, None] < M, other=0.0)
        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float("inf")
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start_n in range(0, N, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k = tl.load(K + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                        mask=offs_n[:, None] < N, other=0.0)
            qk = tl.dot(q, tl.trans(k), allow_tf32=False) * sm_scale
            qk = tl.where(offs_n[None, :] < N, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(V + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                        mask=offs_n[:, None] < N, other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p, v, allow_tf32=False)
            m_i = m_ij
        acc = acc / l_i[:, None]
        tl.store(Out + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
                 acc, mask=offs_m[:, None] < M)

    @triton.jit
    def layernorm_kernel(X, Y, W, B, stride, N, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        X += row * stride
        Y += row * stride
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xmean = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xmean * xmean, axis=0) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(W + cols, mask=mask)
        b = tl.load(B + cols, mask=mask)
        y = xmean * rstd * w + b
        tl.store(Y + cols, y, mask=mask)

    @triton.jit
    def optional_pointer_kernel(x_ptr, optional_ptr, scale, out_ptr, n, bias,
                                optional_tail_ptr=None, BLOCK: tl.constexpr = 64):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        value = tl.load(x_ptr + offsets, mask=mask, other=0)
        if optional_ptr is not None:
            value += tl.load(optional_ptr + offsets, mask=mask, other=0)
        value = value * scale + bias
        if optional_tail_ptr is not None:
            value += tl.load(optional_tail_ptr + offsets, mask=mask, other=0)
        tl.store(out_ptr + offsets, value, mask=mask)

    return (
        add_kernel,
        fma_kernel,
        matmul_kernel,
        softmax_kernel,
        mul2_kernel,
        add_autotuned,
        attn_fwd,
        layernorm_kernel,
        optional_pointer_kernel,
    )


def setUpModule():
    global _shim, triton, tl
    global add_kernel, fma_kernel, matmul_kernel, softmax_kernel
    global mul2_kernel, add_autotuned, attn_fwd, layernorm_kernel
    global optional_pointer_kernel
    if not _HAVE:
        return
    try:
        import jittor.compat.triton as shim_module
        import triton as triton_module
        import triton.language as language_module

        if not shim_module.backend.is_available():
            raise RuntimeError("real Triton backend is unavailable")
    except Exception as error:
        raise unittest.SkipTest("real Triton backend is unavailable: {}".format(error))
    _shim = shim_module
    triton = triton_module
    tl = language_module
    (
        add_kernel,
        fma_kernel,
        matmul_kernel,
        softmax_kernel,
        mul2_kernel,
        add_autotuned,
        attn_fwd,
        layernorm_kernel,
        optional_pointer_kernel,
    ) = _define_kernels()


@unittest.skipUnless(_HAVE, "real upstream triton + CUDA not available")
class TestTritonBackend(unittest.TestCase):
    def test_alignment_uses_launched_storage_and_runtime_arguments(self):
        def read_strided(src, dst, stride, BLOCK: tl.constexpr):
            i = tl.arange(0, BLOCK)
            tl.store(dst + i, tl.load(src + i * stride))

        kernel = triton.jit(read_strided, do_not_specialize_on_alignment=["dst"])
        base = jt.array(np.arange(1024, dtype=np.float32)).cuda()
        bridge = _shim.backend
        with mock.patch.object(bridge, "_compile", wraps=bridge._compile) as compile:
            for offset, stride in ((0, 16), (1, 16), (0, 17), (0, 16)):
                dest = jt.empty((32,), dtype="float32")
                kernel[(1,)](base[offset:], dest, stride, BLOCK=32)
                np.testing.assert_array_equal(
                    dest.numpy(), np.arange(32, dtype=np.float32) * stride + offset)
                expected = ()
                if hasattr(kernel, "_pack_args"):
                    expected = tuple(i for i, valid in ((0, offset == 0), (2, stride % 16 == 0))
                                     if valid)
                self.assertEqual(compile.call_args.kwargs["aligned"], expected)

    def test_compiled_kernel_identity_survives_callable_collection(self):
        """An ID-keyed entry must not become another kernel's cache hit."""
        def plus_one(X, O, N: tl.constexpr):
            i = tl.arange(0, N)
            tl.store(O + i, tl.load(X + i) + 1)

        def plus_two(X, O, N: tl.constexpr):
            i = tl.arange(0, N)
            tl.store(O + i, tl.load(X + i) + 2)

        x = jt.array(np.arange(32, dtype=np.float32))
        references = []
        with mock.patch.object(_shim.backend, "_COMPILE_CACHE", {}):
            for index in range(16):
                kernel = triton.jit(plus_one if index % 2 == 0 else plus_two)
                out = jt.empty((32,), dtype="float32")
                kernel[(1,)](x, out, N=32)
                np.testing.assert_array_equal(
                    out.numpy(), np.arange(32, dtype=np.float32) + 1 + index % 2)
                references.append(weakref.ref(kernel))
                del kernel
                gc.collect()
            # Deterministic even if this allocator run did not recycle an ID.
            # A real CUDA reproducer returned x+1 for plus_two when it did.
            self.assertTrue(all(reference() is not None for reference in references),
                            "a cached kernel identity can be recycled by Python")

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
        self.assertEqual(tuple(g.shape), tuple(r.shape), f"shape {g.shape}!={r.shape}; {msg}")
        np.testing.assert_allclose(g, r, atol=atol, rtol=rtol, err_msg=msg)

    def test_vector_add(self):
        for n, BLOCK in [(4096, 1024), (1000, 256), (1, 64), (333, 128)]:
            rs = np.random.RandomState(n)
            xn, yn = rs.randn(n).astype("float32"), rs.randn(n).astype("float32")
            x, y = jt.array(xn), jt.array(yn)
            out = jt.zeros(n, dtype="float32")
            add_kernel[(triton.cdiv(n, BLOCK),)](x, y, out, n, BLOCK=BLOCK)
            self.ac(out.numpy(), xn + yn, atol=1e-6, msg=f"add n={n}")

    def test_c_launcher_matches_the_python_launch(self):
        from jittor.compat.triton import fastlaunch
        rs = np.random.RandomState(7)
        xn, yn = rs.randn(1000).astype("float32"), rs.randn(1000).astype("float32")
        outputs = {}
        with mock.patch.dict(os.environ, {"JITTOR_TRITON_GUARD_ENABLE": "0"}), \
             mock.patch.object(fastlaunch, "_tried", False), \
             mock.patch.object(fastlaunch, "_module", None):
            with mock.patch.dict(os.environ, {"JITTOR_TRITON_FASTLAUNCH": "1"}):
                launcher = fastlaunch.load()
            self.assertIsNotNone(launcher, "C launcher must build for this CUDA test")
            with mock.patch.object(launcher, "launch", wraps=launcher.launch) as launch:
                for flag in ("1", "0"):
                    before = launch.call_count
                    with mock.patch.dict(os.environ, {"JITTOR_TRITON_FASTLAUNCH": flag}):
                        x, y = jt.array(xn), jt.array(yn)
                        out = jt.zeros(1000, dtype="float32")
                        add_kernel[(triton.cdiv(1000, 256),)](x, y, out, 1000, BLOCK=256)
                        outputs[flag] = np.asarray(out.numpy())
                    self.assertEqual(launch.call_count - before, int(flag))
        np.testing.assert_array_equal(outputs["1"], outputs["0"])
        np.testing.assert_allclose(outputs["1"], xn + yn, atol=1e-6)

    def test_optional_pointers_preserve_branches_abi_and_cached_variants(self):
        from jittor.compat.triton import backend as bridge
        values = np.arange(97, dtype=np.float32) + 0.25
        extra = np.arange(97, dtype=np.float32) * 0.125
        x, addend = jt.array(values), jt.array(extra)
        # None occurs before scalar/output arguments and at the tail. Alternate
        # all specializations, then revisit cached ones in a different order.
        variants = [(False, False), (True, False), (False, True), (True, True)]
        for first, tail in variants + list(reversed(variants)):
            out = jt.full((97,), -123., dtype="float32")
            optional_pointer_kernel[(2,)](
                x, addend if first else None, 3, out, 97, 7,
                optional_tail_ptr=addend if tail else None, BLOCK=64)
            expected = (values + (extra if first else 0)) * 3 + 7 + (extra if tail else 0)
            self.ac(out.numpy(), expected, atol=0, rtol=0)
        keys = [key for key in bridge._COMPILE_CACHE if key[0] == id(optional_pointer_kernel)]
        self.assertEqual(len(keys), 4)
        for key in keys:
            signature, constants = dict(key[1]), dict(key[2])
            for name in ("optional_ptr", "optional_tail_ptr"):
                self.assertEqual(signature[name] == "constexpr", name in constants)
                if name in constants:
                    self.assertIsNone(constants[name])

    def test_fused_mul_add(self):
        n, BLOCK = 777, 128
        rs = np.random.RandomState(1)
        xn, yn, zn = (rs.randn(n).astype("float32") for _ in range(3))
        x, y, z = jt.array(xn), jt.array(yn), jt.array(zn)
        out = jt.zeros(n, dtype="float32")
        fma_kernel[(triton.cdiv(n, BLOCK),)](x, y, z, out, n, BLOCK=BLOCK)
        self.ac(out.numpy(), xn * yn + zn, atol=1e-5, msg="x*y+z")

    def test_matmul_tl_dot(self):
        # The defining test: a real tl.dot matmul the naive tracer cannot run.
        for (M, N, K) in [(256, 256, 256), (128, 64, 192)]:
            BM = BN = BK = 32
            rs = np.random.RandomState(M + N + K)
            an = rs.randn(M, K).astype("float32")
            bn = rs.randn(K, N).astype("float32")
            a, b = jt.array(an), jt.array(bn)
            c = jt.zeros((M, N), dtype="float32")
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            matmul_kernel[grid](a, b, c, M, N, K, K, 1, N, 1, N, 1,
                                BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
            self.ac(c.numpy(), an @ bn, atol=1e-2, rtol=1e-3, msg=f"matmul {M}x{N}x{K}")

    def test_softmax_2d(self):
        # Multi-row softmax (one program per row) — the tracer REFUSES this; the
        # real backend runs it.
        M, Ncols = 64, 781
        xn = (np.random.RandomState(7).randn(M, Ncols).astype("float32")) * 3.0
        e = np.exp(xn - xn.max(axis=1, keepdims=True))
        ref = e / e.sum(axis=1, keepdims=True)
        x = jt.array(xn)
        out = jt.zeros((M, Ncols), dtype="float32")
        BLOCK = triton.next_power_of_2(Ncols)
        softmax_kernel[(M,)](out, x, Ncols, Ncols, Ncols, BLOCK=BLOCK)
        got = out.numpy()
        self.ac(got, ref, atol=1e-5, msg="softmax_2d")
        np.testing.assert_allclose(got.sum(axis=1), np.ones(M), atol=1e-4)

    def test_dtype_fp16(self):
        n, BLOCK = 2048, 256
        rs = np.random.RandomState(21)
        xn, yn = rs.randn(n).astype("float16"), rs.randn(n).astype("float16")
        x, y = jt.array(xn), jt.array(yn)
        out = jt.zeros(n, dtype="float16")
        add_kernel[(triton.cdiv(n, BLOCK),)](x, y, out, n, BLOCK=BLOCK)
        self.ac(out.numpy().astype("f4"),
                (xn.astype("f4") + yn.astype("f4")), atol=1e-2, msg="fp16 add")

    def test_dtype_bf16(self):
        n, BLOCK = 2048, 256
        xn = np.random.RandomState(22).randn(n).astype("float32")
        x = jt.array(xn).cast("bfloat16")
        out = jt.zeros(n, dtype="bfloat16")
        mul2_kernel[(triton.cdiv(n, BLOCK),)](x, out, n, BLOCK=BLOCK)
        self.ac(out.float32().numpy(), xn * 2.0, atol=5e-2, msg="bf16 mul2")

    def test_launch_option_named_constexpr_is_bound(self):
        @triton.jit
        def store_result(out, launch_pdl: tl.constexpr):
            tl.store(out, 1 if launch_pdl else 7)

        output = jt.zeros(1, dtype="int32")
        store_result[(1,)](output, launch_pdl=False)
        self.assertEqual(output.item(), 7)

    def test_callable_grid_receives_and_can_replace_bound_operands(self):
        @triton.jit
        def copy_operand(source, output):
            tl.store(output + tl.program_id(0), tl.load(source + tl.program_id(0)))

        source = jt.zeros(3, dtype="int32")
        replacement = jt.array(np.array([4, 5, 6], dtype=np.int32))
        output = jt.zeros(3, dtype="int32")

        def grid(meta):
            self.assertIs(meta["source"], source)
            meta["source"] = replacement
            return (meta["output"].numel(),)

        copy_operand[grid](source, output)
        np.testing.assert_array_equal(output.numpy(), [4, 5, 6])
        np.testing.assert_array_equal(source.numpy(), [0, 0, 0])

    def test_exceeding_device_shared_memory_raises_triton_resource_error(self):
        from jittor.compat.triton.backend import _Driver
        from triton.runtime.autotuner import OutOfResources

        driver = _Driver.get(jt.current_device())
        requested = driver.max_shared_memory + 1
        with self.assertRaises(OutOfResources) as raised:
            driver.check_shared_memory(requested)
        self.assertEqual(raised.exception.required, requested)
        self.assertEqual(raised.exception.limit, driver.max_shared_memory)

    def test_autotune(self):
        n = 4096
        rs = np.random.RandomState(23)
        xn, yn = rs.randn(n).astype("float32"), rs.randn(n).astype("float32")
        x, y = jt.array(xn), jt.array(yn)
        out = jt.zeros(n, dtype="float32")
        grid = lambda meta: (triton.cdiv(n, meta['BLOCK']),)
        add_autotuned[grid](x, y, out, n)
        self.ac(out.numpy(), xn + yn, atol=1e-6, msg="autotuned add")

    def test_flash_attention(self):
        # Flagship: a real flash-attention forward kernel run on jittor Vars,
        # checked against a numpy softmax-attention reference.
        M = N = 128
        D = 64
        scale = 1.0 / np.sqrt(D)
        rs = np.random.RandomState(0)
        Qn = rs.randn(M, D).astype("float32")
        Kn = rs.randn(N, D).astype("float32")
        Vn = rs.randn(N, D).astype("float32")
        s = (Qn @ Kn.T) * scale
        s = s - s.max(axis=1, keepdims=True)
        e = np.exp(s)
        ref = (e / e.sum(axis=1, keepdims=True)) @ Vn
        Q, K, V = jt.array(Qn), jt.array(Kn), jt.array(Vn)
        O = jt.zeros((M, D), dtype="float32")
        BM = BN = 64
        attn_fwd[(triton.cdiv(M, BM),)](Q, K, V, O, D, 1, D, 1, D, 1, D, 1,
                                        M, N, scale, BLOCK_M=BM, BLOCK_N=BN, BLOCK_D=D)
        self.ac(O.numpy(), ref, atol=1e-4, rtol=1e-3, msg="flash-attention fwd")

    def test_layernorm(self):
        M, N = 32, 512
        rs = np.random.RandomState(11)
        xn = rs.randn(M, N).astype("float32")
        wn = rs.randn(N).astype("float32")
        bn = rs.randn(N).astype("float32")
        eps = 1e-5
        mean = xn.mean(axis=1, keepdims=True)
        var = xn.var(axis=1, keepdims=True)
        ref = (xn - mean) / np.sqrt(var + eps) * wn + bn
        X, W, B = jt.array(xn), jt.array(wn), jt.array(bn)
        Y = jt.zeros((M, N), dtype="float32")
        BLOCK = triton.next_power_of_2(N)
        layernorm_kernel[(M,)](X, Y, W, B, N, N, eps, BLOCK=BLOCK)
        self.ac(Y.numpy(), ref, atol=1e-3, rtol=1e-3, msg="layernorm")


class TestOptionalPointerPacking(unittest.TestCase):
    """Run actual binding/cache/packing code with a compiler and driver recorder."""

    def test_upstream_prerequisite_rejects_shim_without_importing_candidates(self):
        import ast
        from pathlib import Path
        import tempfile

        # Execute the actual collection probe against a source-only fixture.
        # Its imports deliberately fail: discovery must not execute them or
        # swallow a genuine upstream import failure during the later test.
        tree = ast.parse(Path(__file__).read_text())
        probe = next(node for node in tree.body if isinstance(node, ast.Try)
                     and any(isinstance(child, ast.Name) and child.id == "_triton_spec"
                             for child in ast.walk(node)))
        code = compile(ast.Module(body=[probe], type_ignores=[]), __file__, "exec")
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / "triton"
            package.mkdir()
            (package / "__init__.py").write_text("raise RuntimeError('upstream import failed')\n")
            spec = importlib.util.spec_from_file_location("triton", package / "__init__.py")
            with mock.patch.object(importlib.util, "find_spec", return_value=spec):
                for compiler, marker, expected in ((False, False, False),
                                                   (True, False, True),
                                                   (True, True, False)):
                    if compiler:
                        (package / "compiler").mkdir(exist_ok=True)
                        (package / "compiler/__init__.py").write_text("raise RuntimeError('compiler failed')\n")
                        # A preceding negative lookup may still be cached when
                        # the directory timestamp has not advanced.
                        importlib.invalidate_caches()
                    owner = types.SimpleNamespace(__triton_shim__=marker)
                    with mock.patch.dict(sys.modules, {"triton": owner}):
                        scope = dict(importlib=importlib, sys=sys)
                        exec(code, scope)
                    self.assertEqual(scope["_HAVE_REAL_TRITON"], expected)
            candidate = importlib.util.module_from_spec(spec)
            with self.assertRaisesRegex(RuntimeError, "upstream import failed"):
                spec.loader.exec_module(candidate)

    def test_none_constants_and_runtime_arguments_stay_disjoint(self):
        from jittor.compat.triton import backend as bridge

        class Tensor:
            dtype, shape, is_cuda, device_id = "float32", (8,), True, 0

            def __init__(self, pointer):
                self.pointer = pointer

            def data_ptr(self):
                return self.pointer

        def function(src, optional, scale, out, n, bias, tail=None, BLOCK=64):
            pass

        names = ("src", "optional", "scale", "out", "n", "bias", "tail", "BLOCK")
        kernel = types.SimpleNamespace(
            fn=function, __name__="optional_fixture",
            params=[types.SimpleNamespace(name=name, is_constexpr=name == "BLOCK") for name in names])
        compiled, launches = {}, []

        class ASTSource:
            def __init__(self, fn, signature, constants, attrs=None):
                self.signature, self.constants = dict(signature), dict(constants)

        def compile_source(source, target, options=None):
            name = "optional_fixture_%d" % len(compiled)
            compiled[name] = source
            # Match modern upstream's two trailing scratch pointer parameters,
            # including their declared-but-zero-size case.
            runtime_count = sum(kind != "constexpr" for kind in source.signature.values())
            parameters = ",\n".join(".param .u64 p%d" % i for i in range(runtime_count + 2))
            return types.SimpleNamespace(
                metadata=types.SimpleNamespace(name=name, num_warps=1, shared=0,
                                               global_scratch_size=0, profile_scratch_size=0),
                asm={"cubin": b"recorded", "ptx": ".visible .entry %s(\n%s\n) {}" % (name, parameters)})

        class Driver:
            arch = 89
            is_rocm = False
            warp_size = 32

            def ensure_ctx(self):
                pass

            def check_shared_memory(self, shared):
                pass

            def ensure_dynamic_shared(self, function, shared):
                pass

            def get_function(self, cubin, name):
                return name

            def launch(self, function, grid, block, shared, params):
                source = compiled[function]
                values = []
                runtime_signature = [(name, kind) for name, kind in source.signature.items()
                                     if kind != "constexpr"]
                for index, (name, signature) in enumerate(runtime_signature):
                    scalar = ctypes.c_uint64 if signature.startswith("*") else ctypes.c_int32
                    values.append((name, ctypes.cast(params[index], ctypes.POINTER(scalar)).contents.value))
                scratch = [ctypes.cast(params[i], ctypes.POINTER(ctypes.c_uint64)).contents.value
                           for i in range(len(runtime_signature), len(params))]
                launches.append((source, values, scratch))

        triton_module = types.ModuleType("triton")
        triton_module.__path__ = []
        compiler_module = types.ModuleType("triton.compiler")
        compiler_module.ASTSource = ASTSource
        backends_module = types.ModuleType("triton.backends")
        backends_module.__path__ = []
        backend_compiler_module = types.ModuleType("triton.backends.compiler")
        backend_compiler_module.GPUTarget = lambda *values: values
        modules = {"triton": triton_module, "triton.compiler": compiler_module,
                   "triton.backends": backends_module,
                   "triton.backends.compiler": backend_compiler_module}
        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(sys.modules, modules))
            stack.enter_context(mock.patch.object(bridge, "real_triton", return_value=types.SimpleNamespace(compile=compile_source)))
            stack.enter_context(mock.patch.object(bridge._Driver, "get", return_value=Driver()))
            stack.enter_context(mock.patch.object(bridge, "_COMPILE_CACHE", {}))
            stack.enter_context(mock.patch.object(bridge, "_is_var", return_value=False))
            stack.enter_context(mock.patch.object(jt, "sync_all"))
            # This fixture inspects the ctypes argument array. The real C
            # launcher is exercised separately by the CUDA parity test.
            for name, result in (("_fast_launcher", None),
                                 ("_stats_on", False), ("_guard_enabled", False),
                                 ("_fast_sync_enabled", True), ("_sync_before_launch_enabled", False),
                                 ("_sync_after_launch_enabled", False)):
                stack.enter_context(mock.patch.object(bridge, name, return_value=result))
            src, addend, out = Tensor(0x1000), Tensor(0x2000), Tensor(0x3000)
            variants = [(None, None), (addend, None), (None, addend), (addend, addend)]
            for optional, tail in variants + list(reversed(variants)):
                bridge._run(kernel, (src, optional, 3, out, 8, 7), {"tail": tail, "BLOCK": 64}, (1,))
                source, values, scratch = launches[-1]
                expected = [("src", 0x1000)]
                if optional is not None:
                    expected.append(("optional", 0x2000))
                expected.extend((("scale", 3), ("out", 0x3000), ("n", 8), ("bias", 7)))
                if tail is not None:
                    expected.append(("tail", 0x2000))
                self.assertEqual(values, expected)
                self.assertEqual(scratch, [0, 0])
                for name, value in (("optional", optional), ("tail", tail)):
                    self.assertEqual(name in source.constants, value is None)
                    self.assertEqual(source.signature[name] == "constexpr", value is None)
                    if value is None:
                        self.assertIsNone(source.constants[name])
            self.assertEqual(len(compiled), 4)
            self.assertEqual(len(bridge._COMPILE_CACHE), 4)
            # bind.apply_defaults must specialize an omitted optional value,
            # too, and reuse the already compiled None/None variant without
            # resolving the compiler again.
            with mock.patch.object(bridge, "real_triton", side_effect=AssertionError(
                    "warm specializations should not resolve the compiler")):
                bridge._run(kernel, (src, None, 3, out, 8, 7), {"BLOCK": 64}, (1,))
            self.assertEqual(len(compiled), 4)
            self.assertIsNone(launches[-1][0].constants["tail"])

    def test_inconsistent_runtime_and_constant_signature_is_rejected(self):
        from jittor.compat.triton import backend as bridge
        for signature, constants in (({"optional": "*i8"}, {"optional": None}),
                                     ({}, {"optional": None}),
                                     ({"optional": "constexpr"}, {})):
            with self.assertRaisesRegex(bridge.JittorTritonError, "constexpr signature slots"):
                bridge._compile(object(), signature, constants)

    @unittest.skipUnless(_HAVE_REAL_TRITON, "real upstream Triton is unavailable")
    def test_modern_native_specialization_treats_none_as_constexpr(self):
        # Older supported Triton releases do not expose the native helper.
        # That does not exempt their ASTSource cache identity from testing.
        jit_module = importlib.import_module("triton.runtime.jit")
        specialize = getattr(jit_module, "native_specialize_impl", None)
        backend = getattr(jit_module, "BaseBackend", None)
        if specialize is None or backend is None:
            self.skipTest("this Triton release has no native specialization helper")
        self.assertEqual(specialize(backend, None, False, True, True),
                         ("constexpr", None))

    @unittest.skipUnless(_HAVE_REAL_TRITON, "real upstream Triton is unavailable")
    def test_disk_cache_distinguishes_optional_positions(self):
        # No compilation or device lookup: exercise the upstream cache identity
        # on both older and current releases, independently of native helpers.
        from triton.compiler import ASTSource
        names = ["src", "optional", "scale", "out", "tail", "BLOCK"]
        function = types.SimpleNamespace(__name__="optional_cache_contract", arg_names=names,
                                         cache_key="fixed-function-source")
        hashes = set()
        for first, tail in ((False, False), (True, False), (False, True), (True, True)):
            signature = dict(zip(names, ("*fp32", "*fp32", "i32", "*fp32", "*fp32", "constexpr")))
            constants = {"BLOCK": 64}
            for name, present in (("optional", first), ("tail", tail)):
                if not present:
                    signature[name] = "constexpr"
                    constants[name] = None
            hashes.add(ASTSource(function, signature, constants).hash())
        self.assertEqual(len(hashes), 4)


@unittest.skipUnless(_HAVE, "real upstream triton + CUDA not available")
class TestBridgeLaunchStream(unittest.TestCase):
    """The bridge has to launch inside jittor's own stream order.

    jittor runs its kernels, its copies and its library calls on
    ``cudaStreamPerThread`` (``compute_stream`` in
    ``backends/cuda/runtime/driver.cc``). The legacy default stream does not
    order against it, so a bridge kernel left on the legacy stream is an
    unordered race with jittor's scheduler *and* its allocator: jittor can hand
    an operand or output block to something else while the kernel is still
    reading it, which surfaces as a racy ``cudaErrorIllegalAddress``.

    That is not hypothetical -- it is the hazard the ``jt.sync_all(True)`` after
    every launch in ``run`` exists to paper over, and the fast-sync path (on by
    default whenever ``JITTOR_TORCH_SHIM`` is set) skips it.
    """

    def _recorded_stream(self):
        """The stream value handed to cuLaunchKernel, without launching."""
        from jittor.compat.triton import backend as tb

        driver = tb._Driver.get(0)
        seen = []

        class _Recorder:
            def __call__(self, func, gx, gy, gz, bx, by, bz, shared,
                         stream, params, extra):
                seen.append(stream.value)
                # Stop here: the point is the argument, not a real launch.
                raise RuntimeError("recorded")

        original = driver.lib.cuLaunchKernel
        driver.lib.cuLaunchKernel = _Recorder()
        try:
            with self.assertRaises(RuntimeError):
                driver.launch(ctypes.c_void_p(1), (1, 1, 1), (1, 1, 1), 0,
                              ctypes.c_void_p(0))
        finally:
            driver.lib.cuLaunchKernel = original
        return seen

    def test_launch_targets_the_per_thread_stream(self):
        # 0x2 is `cudaStreamPerThread`, what `compute_stream` returns, and the
        # same value as the driver API's `CU_STREAM_PER_THREAD`.
        self.assertEqual(self._recorded_stream(), [0x2])

    def test_the_legacy_stream_is_still_reachable_by_env(self):
        with mock.patch.dict(os.environ,
                             {"JITTOR_TRITON_LEGACY_STREAM": "1"}):
            self.assertEqual(self._recorded_stream(), [None])


@unittest.skipUnless(_HAVE, "real upstream triton + CUDA not available")
class TestDriverIsPerDevice(unittest.TestCase):
    """The bridge's driver has to follow the operands' device.

    A ``CUmodule``/``CUfunction`` belongs to the context it was loaded into and a
    primary context is per device, so a rank whose operands live on CUDA device 1
    cannot be served by device 0's handles. Pinning device 0 made the first
    triton launch of a TP2 rank-1 request run on the wrong device against
    device-1 pointers: a sticky ``cudaErrorIllegalAddress`` reported later, at
    whatever CUDA call came next (measured on the H3 modulation kernel, whose
    operands were all in bounds and identical to rank 0's).
    """

    def test_a_driver_is_cached_per_cuda_device(self):
        from jittor.compat.triton import backend as tb

        if int(jt.get_device_count()) < 2:
            self.skipTest("needs at least two visible CUDA devices")
        d0 = tb._Driver.get(0)
        d1 = tb._Driver.get(1)
        self.assertIs(d0, tb._Driver.get(0))
        self.assertIsNot(d0, d1)
        self.assertEqual((d0.ordinal, d1.ordinal), (0, 1))
        self.assertNotEqual(d0.ctx.value, d1.ctx.value)


@unittest.skipUnless(_HAVE_CUDA, "cuda is not available")
class TestTheLaunchDeviceIsRestored(unittest.TestCase):
    """A launch may move the calling thread's device; it may not leave it moved.

    ``run`` makes the operands' device current because that is where the launch,
    its module handles and its bounce buffers belong. But the CUDA device is
    current per *host thread* until something sets it back, and jittor caches
    which device each of its threads is bound to (``tls_bound_device`` in
    ``backends/cuda/runtime/driver.cc``): it re-issues ``cudaSetDevice`` only
    when its own bookkeeping moves, so a switch made behind its back is one it
    never undoes. The next jittor op then launches device-A pointers in device
    B's context -- measured here as ``cudaMemGetInfo -> cudaErrorIllegalAddress``
    on the very next ``sync``, which is the context-sticky failure that jittor's
    own comment above ``tls_bound_device`` describes.

    Unlike the rest of this file these need no triton: the switch under test is
    ``_Driver.ensure_ctx``, plain ctypes over libcuda/libcudart, and the restore
    is ``run``'s. They do need a second device, since switching to the device
    the thread is already on proves nothing.
    """

    def setUp(self):
        from jittor.compat.triton import backend as tb

        if int(jt.get_device_count()) < 2:
            self.skipTest("needs at least two cuda devices")
        self.tb = tb
        self.rt = tb._Driver._load_cudart()
        if self.rt is None:
            self.skipTest("libcudart is not loadable")

    def _current_device(self):
        dev = ctypes.c_int(-1)
        self.assertEqual(self.rt.cudaGetDevice(ctypes.byref(dev)), 0)
        return dev.value

    def _launch_on_another_device(self):
        """What a launch does to the thread: the operands' device, made current."""
        other = 1 if self._current_device() == 0 else 0
        self.tb._Driver.get(other).ensure_ctx()
        # a precondition of the test, not its subject: the switch did happen
        self.assertEqual(self._current_device(), other)

    def test_a_launch_restores_the_device_it_switched(self):
        before = self._current_device()
        with mock.patch.object(self.tb, "_run",
                               side_effect=lambda *a, **k: self._launch_on_another_device()):
            self.tb.run(None, (), {}, None)
        self.assertEqual(self._current_device(), before)

    def test_the_device_comes_back_when_the_launch_raises(self):
        before = self._current_device()

        def failing_launch(*args, **kwargs):
            self._launch_on_another_device()
            raise self.tb.JittorTritonError("cuLaunchKernel -> CUresult 700")

        with mock.patch.object(self.tb, "_run", side_effect=failing_launch):
            with self.assertRaises(self.tb.JittorTritonError):
                self.tb.run(None, (), {}, None)
        self.assertEqual(self._current_device(), before)

@unittest.skipUnless(_HAVE, "real upstream triton + CUDA not available")
class TestGuardedBounceRequiresContiguous(unittest.TestCase):
    """A strided operand must not be bounced.

    The over-read guard copies a small operand into a guarded buffer with one
    flat ``copy_dtod`` of ``numel * elsize`` bytes from ``data_ptr()`` and hands
    the kernel the bounce pointer -- while the caller's own stride arguments
    still describe the original layout. A contiguous operand survives that; a
    strided one does not: the copy takes the wrong elements and the kernel then
    walks off the copied payload reading the zeroed guard, so the launch
    succeeds and returns silently wrong numbers.

    MiniMax-H3 hit this on its AdaLN modulation, whose ``chunk`` views have row
    stride ``6 * hidden``: the fused kernel diverged from its own eager
    reference by 40 (cos 0.985) on the real tensors while agreeing bitwise on
    contiguous ones, and the DiT produced title cards instead of the prompted
    scene. This drives the same shape through ``matmul_kernel``'s explicit
    strides, with a contiguous control.
    """

    def _prepare(self):
        # Done per test rather than in `setUp` so a by-path runner that calls the
        # test method directly (no `setUpModule`/`setUpClass`/`setUp`) still
        # exercises the kernels.
        global triton, tl
        if triton is None or tl is None:
            setUpModule()
        if not _shim.activate_bridge():
            self.skipTest("jittor Triton bridge is unavailable")
        # The model code passes the shim's torch-shaped tensors, which is the
        # operand flavour this regression is about. `jittor.compat.torch`
        # installs itself as `torch` for the process.
        import jittor.compat.torch  # noqa: F401
        import torch as _torch
        if not callable(getattr(_torch, "tensor", None)) or not callable(getattr(_torch, "empty", None)):
            self.skipTest("no torch-shaped tensor namespace for the strided operand")
        return _torch

    def _run_matmul(self, torch_ns, a, b, M, N, K, stride_am):
        c = torch_ns.empty((M, N), dtype=torch_ns.float32, device="cuda:0")
        BM = BN = BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        matmul_kernel[grid](a, b, c, M, N, K, stride_am, 1, N, 1, N, 1,
                            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        jt.sync_all(True)
        return np.asarray(c.float().cpu().numpy(), dtype=np.float64)

    def test_strided_operand_survives_the_guard(self):
        """The failing case: the operand is a row-strided view.

        This is MiniMax-H3's AdaLN modulation shape -- a `chunk` of a
        `[M, k*H]` projection, i.e. row stride `k*H` -- driven through
        ``matmul_kernel``'s explicit strides. Before the fix the guard bounced
        it and the result was silently wrong.
        """
        torch_ns = self._prepare()
        M, N, K = 64, 64, 64
        rs = np.random.RandomState(7)
        wide = rs.randn(M, 2 * K).astype("float32")
        bn = rs.randn(K, N).astype("float32")

        a_view = torch_ns.tensor(wide, device="cuda:0")[:, :K]
        b = torch_ns.tensor(bn, device="cuda:0")
        jt.sync_all(True)
        self.assertFalse(bool(a_view.is_contiguous()),
                         "the view must be strided for this test to mean anything")

        got = self._run_matmul(torch_ns, a_view, b, M, N, K, 2 * K)
        np.testing.assert_allclose(got, wide[:, :K] @ bn, atol=1e-2, rtol=1e-3,
                                   err_msg="matmul with a row-strided operand")

    def test_contiguous_control_still_matches(self):
        # The same values and kernel with a contiguous operand: the guard may
        # bounce this one, and it must stay correct.
        torch_ns = self._prepare()
        M, N, K = 64, 64, 64
        rs = np.random.RandomState(8)
        an = rs.randn(M, K).astype("float32")
        bn = rs.randn(K, N).astype("float32")
        a = torch_ns.tensor(an, device="cuda:0")
        b = torch_ns.tensor(bn, device="cuda:0")
        jt.sync_all(True)
        self.assertTrue(bool(a.is_contiguous()))
        got = self._run_matmul(torch_ns, a, b, M, N, K, K)
        np.testing.assert_allclose(got, an @ bn, atol=1e-2, rtol=1e-3,
                                   err_msg="matmul with a contiguous operand")

    def test_the_helper_reports_layout(self):
        from jittor.compat.triton import backend as tb

        torch_ns = self._prepare()
        M, K = 8, 6
        wide = torch_ns.tensor(np.arange(M * 2 * K, dtype="float32").reshape(M, 2 * K),
                               device="cuda:0")
        jt.sync_all(True)
        self.assertTrue(tb._tensor_is_contiguous(wide))
        self.assertFalse(tb._tensor_is_contiguous(wide[:, :K]))
        self.assertTrue(tb._tensor_is_contiguous(wide[:, :K].contiguous()))

        # jittor Vars reach the bridge too, where `_storage_is_contiguous` is the
        # authority. Whether a slice is a view or a copy is jittor's business, so
        # only assert agreement with that authority when it yields a bool.
        def authority(value):
            flag = getattr(value, "_storage_is_contiguous", None)
            flag = flag() if callable(flag) else flag
            return flag if isinstance(flag, bool) else None

        var = jt.array(np.arange(M * 2 * K, dtype="float32").reshape(M, 2 * K))
        for candidate in (var, var[:, :K]):
            expected = authority(candidate)
            if expected is not None:
                self.assertEqual(tb._tensor_is_contiguous(candidate), expected)



class TestPointerRangeAliasing(unittest.TestCase):
    """Unknown or overlapping storage must not be copied as independent args."""

    def test_aliases_include_offsets_but_not_adjacent_or_empty_ranges(self):
        from jittor.compat.triton import backend as bridge
        ranges = {"input": (100, 164), "same": (100, 164), "offset": (160, 200),
                  "neighbor": (200, 216), "empty": (150, 150)}
        self.assertEqual(bridge._overlapping_argument_names(ranges),
                         {"input", "same", "offset"})

    def test_unknown_layout_disables_independent_bounces(self):
        from jittor.compat.triton import backend as bridge
        self.assertEqual(bridge._overlapping_argument_names({"known": (100, 164), "unknown": None}),
                         {"known", "unknown"})

    def test_byte_range_includes_strided_holes_and_negative_strides(self):
        from jittor.compat.triton import backend as bridge

        class View:
            shape = (2, 4)

            def stride(self):
                return (12, 2)

        self.assertEqual(bridge._tensor_byte_range(View(), 100, "*fp32"), (100, 176))

        class Reversed(View):
            def stride(self):
                return (-12, 2)

        self.assertEqual(bridge._tensor_byte_range(Reversed(), 148, "*fp32"), (100, 176))


class TestLaunchFollowsItsProducers(unittest.TestCase):
    """Operands produced immediately before a launch must be the ones it reads.

    The barrier ``run`` puts before packing submits the operand graph without
    waiting for it (`jt.sync_all(device_sync=False)`, which still plans,
    allocates and enqueues). Correctness therefore rests on *stream order*:
    jittor schedules its ops on ``cudaStreamPerThread`` and the bridge launches
    on that same stream (``_launch_stream``), so the kernel cannot start before
    the ops that write its operands have.

    If that stops holding -- a launch sent to another stream, or a barrier that
    stops submitting -- the kernel reads whatever the operand's buffer held
    before, which here is the *previous* iteration's value, and the launch still
    returns cleanly with a plausible-looking answer.
    """

    def _prepare(self):
        global triton, tl
        if not _HAVE:
            # Every other class in this file carries `skipUnless(_HAVE, ...)`;
            # this one asks `_shim.activate_bridge()` instead, and `_shim` is
            # None until real triton imports -- so without a triton install the
            # guard was an AttributeError rather than a skip.
            self.skipTest("real upstream triton + CUDA not available")
        if triton is None or tl is None:
            setUpModule()
        # The operands are made here with `jt.array`, so they are only on the
        # device if CUDA is on -- and a CUDA session does not turn it on for a
        # test; `TestTritonBackend` enters the same scope in setUpClass.
        from _helpers.runtime_policy import fixture_stack
        fixture_stack(self).enter_context(jt.runtime.scope(use_cuda=1))
        if _shim is None or not _shim.activate_bridge():
            self.skipTest("jittor Triton bridge is unavailable")

    def test_each_launch_reads_the_value_its_producer_just_wrote(self):
        self._prepare()
        n, BLOCK = 4096, 1024
        rs = np.random.RandomState(7)
        xn, yn = rs.randn(n).astype("float32"), rs.randn(n).astype("float32")
        y = jt.array(yn)
        grid = (triton.cdiv(n, BLOCK),)

        # `x` is a fresh pending op every step, so nothing else materialises it;
        # a kernel that ran before its producer would sum the *previous* step's
        # `x`. The output is fresh per step too: this test is about operand
        # freshness, and re-reading one output Var across launches mixes in a
        # separate (pre-existing) staleness of jittor's view of a buffer a
        # kernel wrote through its own pointer.
        for step in range(1, 6):
            x = jt.array(xn) * float(step)
            out = jt.empty(n, dtype="float32")
            add_kernel[grid](x, y, out, n, BLOCK=BLOCK)
            jt.sync_all(True)
            got = np.asarray(out.numpy(), dtype=np.float64)
            np.testing.assert_allclose(
                got, xn.astype(np.float64) * step + yn, atol=1e-5,
                err_msg="step %d: the launch read a stale operand" % step)


class TestTheLaunchBarrierNamesItsOperands(unittest.TestCase):
    """The barrier before packing must name the operands, not the process.

    ``jt.sync_all(False)`` collects *every* leaf var alive -- it walks
    ``runtime_holder_state().holders()`` and keeps each one with no consumers --
    so what it costs is the size of the live holder set rather than the work a
    launch needs. Measured on an idle graph: 1.2 us with nothing alive, 138 us at
    10,000 live holders, 752 us at 50,000, against a flat ~25 us for
    ``jt.sync([o], False)`` at any of those sizes. One MiniMax-H3 autocast VAE
    decode reaches this barrier 4,536 times.

    A broad sweep is not *wrong*, which is why no correctness test catches it:
    it materialises at least as much as the operands need. So pin the scope.
    Only ``sync_all(False)`` -- the sweep that skips the device wait -- is
    asserted against; ``sync_all(True)`` is the conservative mode's own
    before/after barrier and is a different thing.
    """

    def _prepare(self):
        global triton, tl
        if not _HAVE:
            # Same guard as `TestLaunchFollowsItsProducers` above, and for the
            # same reason: `_shim` is None until real triton imports, so asking
            # it to activate the bridge raised `AttributeError: 'NoneType'
            # object has no attribute 'activate_bridge'` on a box without a
            # triton install instead of skipping. b2ea67cc added the guard to
            # that class and left this one -- added in the same series -- with
            # the defect.
            self.skipTest("real upstream triton + CUDA not available")
        if triton is None or tl is None:
            setUpModule()
        # The operands are made here with `jt.array`, so they are only on the
        # device if CUDA is on -- and a CUDA session does not turn it on for a
        # test; `TestTritonBackend` enters the same scope in setUpClass.
        from _helpers.runtime_policy import fixture_stack
        fixture_stack(self).enter_context(jt.runtime.scope(use_cuda=1))
        if _shim is None or not _shim.activate_bridge():
            self.skipTest("jittor Triton bridge is unavailable")

    def test_the_barrier_takes_operands_rather_than_the_whole_process(self):
        self._prepare()
        n, BLOCK = 1024, 256
        grid = (triton.cdiv(n, BLOCK),)
        xn = np.arange(n, dtype="float32")

        def launch():
            # `x` has a pending producer, so a barrier that does not submit it
            # would leave the kernel reading an unbacked buffer.
            x = jt.array(xn) * 2.0 + 1.0
            y = jt.array(xn)
            out = jt.empty(n, dtype="float32")
            add_kernel[grid](x, y, out, n, BLOCK=BLOCK)
            return out

        launch()                       # warm up: compile the cubin
        jt.sync_all(True)

        seen = []
        real_sync, real_sync_all = jt.sync, jt.sync_all

        def recording(name, real):
            def call(*args, **kwargs):
                seen.append((name, args))
                return real(*args, **kwargs)
            return call

        jt.sync = recording("sync", real_sync)
        jt.sync_all = recording("sync_all", real_sync_all)
        try:
            out = launch()
        finally:
            jt.sync, jt.sync_all = real_sync, real_sync_all

        np.testing.assert_allclose(
            np.asarray(out.numpy(), dtype=np.float64),
            xn.astype(np.float64) * 3.0 + 1.0, atol=1e-5,
            err_msg="the launch did not read the operand its producer just wrote")

        named = [a for (name, a) in seen if name == "sync" and a and a[0]]
        self.assertTrue(named, "the launch never named its operands to jt.sync")
        self.assertNotIn(
            ("sync_all", (False,)), seen,
            "the launch swept the whole process with jt.sync_all(False); name the "
            "operand Vars instead, or every launch pays for every live holder")

    def test_the_launch_leaves_unrelated_pending_work_unsubmitted(self):
        self._prepare()
        n, block = 32, 32
        with jt.flag_scope(lazy_execution=1, auto_flush_ops=0), mock.patch.dict(
                os.environ, {"JITTOR_TRITON_FAST_SYNC": "1",
                             "JITTOR_TRITON_SYNC_BEFORE_LAUNCH": "0",
                             "JITTOR_TRITON_SYNC_AFTER_LAUNCH": "0"}):
            # Compile before introducing the bystander: compiler initialization
            # is outside the steady launch whose submission scope is tested.
            warm = jt.zeros((n,), dtype="float32")
            add_kernel[(1,)](warm, warm, warm, n, BLOCK=block)
            warm.sync(True, False)
            counter = jt.zeros((1,), dtype="int32")
            counter.sync(True, False)
            bystander = jt.code(
                (1,), "int32", [counter],
                cuda_src="""
                __global__ static void mark_bystander(@ARGS_DEF) {
                    @PRECALC
                    if (threadIdx.x == 0) {
                        atomicAdd(in0_p, 1);
                        @out0(0) = 0;
                    }
                }
                mark_bystander<<<1, 1>>>(@ARGS);
                """)
            try:
                expected = np.arange(n, dtype="float32") + 3
                x = jt.array(expected - 1) + 0.0
                y = jt.ones((n,), dtype="float32")
                out = jt.empty((n,), dtype="float32")
                add_kernel[(1,)](x, y, out, n, BLOCK=block)
                jt.sync([out], True, False)
                self.assertEqual(
                    jt.core._first_finished([bystander]), -1,
                    "the foreign launch submitted an unrelated pending graph")
                np.testing.assert_array_equal(out.numpy(), expected)
            finally:
                bystander.sync(True, False)

    def test_inplace_launch_preserves_pending_value_and_view_snapshots(self):
        self._prepare()
        n, block = 32, 32
        with jt.flag_scope(lazy_execution=1, auto_flush_ops=0), mock.patch.dict(
                os.environ, {"JITTOR_TRITON_FAST_SYNC": "1",
                             "JITTOR_TRITON_SYNC_BEFORE_LAUNCH": "0",
                             "JITTOR_TRITON_SYNC_AFTER_LAUNCH": "0"}):
            expected = np.arange(n, dtype="float32")
            x = jt.array(expected)
            x.sync(True, False)
            old = x.clone()
            old_view = x.reshape((4, 8))[:, ::2].clone()
            self.assertEqual(jt.core._first_finished([old, old_view]), -1)
            y = jt.ones((n,), dtype="float32")
            add_kernel[(1,)](x, y, x, n, BLOCK=block)
            jt.sync([x], True, False)
            np.testing.assert_array_equal(old.numpy(), expected)
            np.testing.assert_array_equal(
                old_view.numpy(), expected.reshape((4, 8))[:, ::2])
            np.testing.assert_array_equal(x.numpy(), expected + 1)

    def test_pending_output_view_preserves_its_base_snapshot(self):
        self._prepare()
        self._check_output_view_snapshot(eager_views=0)
        self._check_output_view_snapshot(eager_views=1)

    def _check_output_view_snapshot(self, eager_views):
        n, block = 32, 32
        with jt.flag_scope(lazy_execution=1, auto_flush_ops=0,
                           eager_storage_views=eager_views), mock.patch.dict(
                os.environ, {"JITTOR_TRITON_FAST_SYNC": "1",
                             "JITTOR_TRITON_SYNC_BEFORE_LAUNCH": "0",
                             "JITTOR_TRITON_SYNC_AFTER_LAUNCH": "0"}):
            expected = np.arange(n + 1, dtype="float32")
            base = jt.array(expected)
            base.sync(True, False)
            old = base.clone()
            view = base[1:]
            # A slice of a synced base can now be ready at construction.
            # The pre-launch clone must stay pending in both cases.
            if eager_views:
                self.assertEqual(jt.core._first_finished([old, view]), 1)
            else:
                self.assertEqual(jt.core._first_finished([old, view]), -1)
            increment = jt.ones((n,), dtype="float32")
            add_kernel[(1,)](view, increment, view, n, BLOCK=block)
            jt.sync([base], True, False)
            np.testing.assert_array_equal(old.numpy(), expected)
            updated = expected.copy()
            updated[1:] += 1
            np.testing.assert_array_equal(base.numpy(), updated)

    def test_constexpr_cache_distinguishes_int_and_float(self):
        self._prepare()

        @triton.jit
        def add_const(src, dst, C: tl.constexpr):
            tl.store(dst, tl.load(src) + C)

        src = jt.array([1 << 24], dtype="int32").cuda()
        dst = jt.zeros((1,), dtype="int32").cuda()
        add_const[(1,)](src, dst, 1)
        self.assertEqual(int(dst.item()), 16_777_217)
        add_const[(1,)](src, dst, 1.0)
        self.assertEqual(int(dst.item()), 16_777_216)

    def test_host_resident_tensor_writes_are_copied_back(self):
        self._prepare()

        @triton.jit
        def write_val(dst):
            tl.store(dst, 7)

        @triton.jit
        def inc_inplace(src, dst):
            tl.store(dst, tl.load(src) + 5)

        dst_cpu = jt.zeros((1,), dtype="int32").cpu()
        write_val[(1,)](dst_cpu)
        self.assertEqual(int(dst_cpu.item()), 7)

        # Aliased host tensor passed as both input and output must share GPU buffer and write back.
        alias_cpu = jt.array([10], dtype="int32").cpu()
        inc_inplace[(1,)](alias_cpu, alias_cpu)
        self.assertEqual(int(alias_cpu.item()), 15)

        # View of a host tensor writes back into its base tensor.
        base_cpu = jt.zeros((3,), dtype="int32").cpu()
        view_cpu = base_cpu[1:2]
        write_val[(1,)](view_cpu)
        np.testing.assert_array_equal(base_cpu.numpy(), np.array([0, 7, 0], dtype=np.int32))

    def test_warmup_compiles_without_executing_kernel(self):
        self._prepare()

        @triton.jit
        def fill_const(dst):
            tl.store(dst, 7)

        dst = jt.zeros((1,), dtype="int32").cuda()
        compiled = fill_const.run(dst, grid=(1,), warmup=True)
        self.assertIsNotNone(compiled)
        self.assertEqual(int(dst.item()), 0)

        compiled2 = fill_const.warmup(dst, grid=(1,))
        self.assertIsNotNone(compiled2)
        self.assertEqual(int(dst.item()), 0)

    def test_unsigned_64bit_runtime_scalar_across_launchers(self):
        self._prepare()

        @triton.jit
        def is_positive_u64(dst, n):
            tl.store(dst, (n > 0).to(tl.int32))

        val = (1 << 63) + 1
        for env in (
            {"JITTOR_TRITON_GRAPH_NODE": "0", "JITTOR_TRITON_FASTLAUNCH": "0"},
            {"JITTOR_TRITON_GRAPH_NODE": "0", "JITTOR_TRITON_FASTLAUNCH": "1"},
            {"JITTOR_TRITON_GRAPH_NODE": "1"},
        ):
            with mock.patch.dict(os.environ, env), jt.no_grad():
                dst = jt.zeros((1,), dtype="int32").cuda()
                is_positive_u64[(1,)](dst, val)
                self.assertEqual(int(dst.item()), 1, f"failed under env={env}")

    def test_declared_num_warps_and_num_stages_params_eager_and_graph(self):
        self._prepare()

        @triton.jit
        def write_meta_params(dst, num_warps: tl.constexpr = 4, num_stages: tl.constexpr = 2):
            tl.store(dst, num_warps * 100 + num_stages)

        for graph_mode in ("0", "1"):
            with mock.patch.dict(os.environ, {"JITTOR_TRITON_GRAPH_NODE": graph_mode}), jt.no_grad():
                dst = jt.zeros((1,), dtype="int32").cuda()
                write_meta_params[(1,)](dst, num_warps=8, num_stages=5)
                self.assertEqual(int(dst.item()), 805, f"failed under graph_node={graph_mode}")

    def test_graph_fallback_evaluates_callable_grid_once(self):
        self._prepare()

        @triton.jit
        def write_pid_one(dst):
            tl.store(dst + tl.program_id(0), 1)

        calls = []

        def grid(meta):
            calls.append(None)
            return (len(calls),)

        base = jt.zeros((3,), dtype="int32").cuda()
        view = base[1:]
        self.assertTrue(view._has_view_provenance())
        with mock.patch.dict(os.environ, {"JITTOR_TRITON_GRAPH_NODE": "1"}), jt.no_grad():
            write_pid_one[grid](view)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(base.numpy(), np.array([0, 1, 0], dtype=np.int32))

    def test_zero_sized_grid_is_noop_across_launchers(self):
        self._prepare()

        @triton.jit
        def fill_seven(dst):
            tl.store(dst, 7)

        for env in (
            {"JITTOR_TRITON_GRAPH_NODE": "0", "JITTOR_TRITON_FASTLAUNCH": "0"},
            {"JITTOR_TRITON_GRAPH_NODE": "0", "JITTOR_TRITON_FASTLAUNCH": "1"},
            {"JITTOR_TRITON_GRAPH_NODE": "1"},
        ):
            with mock.patch.dict(os.environ, env), jt.no_grad():
                dst = jt.zeros((1,), dtype="int32").cuda()
                for empty_grid in ((0,), (2, 0), (1, 1, 0)):
                    fill_seven[empty_grid](dst)
                    self.assertEqual(int(dst.item()), 0, f"failed for grid={empty_grid} env={env}")


    def test_reentrant_post_compile_hook_batch_ordering(self):
        self._prepare()
        from jittor.compat.triton import backend as _tb
        from jittor.compat.triton import batch as _tbatch
        from jittor.compat.triton.batch import batch_launches

        runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
        if runtime is None or not hasattr(runtime, "jit_post_compile_hook"):
            self.skipTest("triton.knobs.runtime.jit_post_compile_hook unavailable")

        @triton.jit
        def fill_seven(x):
            tl.store(x, 7.0)

        @triton.jit
        def copy_flat(x, out, K: tl.constexpr):
            tl.store(out, tl.load(x) + K)

        @triton.jit
        def copy_tuple(pair, K: tl.constexpr):
            tl.store(pair[1][0], tl.load(pair[0]) + K)

        # Warm fill_seven first so both cold and hot-graph-plan paths are covered.
        for warm_fill in (False, True):
            for graph_mode in (None, "0", "1"):
                for use_tuple in (False, True):
                    _tb._COMPILE_CACHE.clear()
                    _tbatch._launch_fields.cache_clear()
                    if hasattr(fill_seven, "_jt_hot_graph_cache"):
                        fill_seven._jt_hot_graph_cache.clear()

                    env_updates = {
                        "JITTOR_TRITON_GUARD": "0",
                        "JITTOR_TRITON_FASTSYNC": "1",
                    }
                    if graph_mode is not None:
                        env_updates["JITTOR_TRITON_GRAPH_NODE"] = graph_mode

                    prev_lazy = jt.flags.lazy_execution
                    prev_async = jt.flags.async_execution
                    prev_replay = jt.flags.auto_graph_replay
                    prev_hook = runtime.jit_post_compile_hook
                    try:
                        jt.flags.lazy_execution = 1
                        jt.flags.async_execution = 0
                        jt.flags.auto_graph_replay = 0

                        with mock.patch.dict(os.environ, env_updates, clear=False), jt.no_grad():
                            if graph_mode is None:
                                os.environ.pop("JITTOR_TRITON_GRAPH_NODE", None)

                            if warm_fill:
                                warm_buf = jt.zeros((1,), dtype="float32").cuda()
                                fill_seven[(1,)](warm_buf)
                                self.assertAlmostEqual(float(warm_buf.item()), 7.0)

                            x = jt.zeros((1,), dtype="float32").cuda()
                            out = jt.zeros((1,), dtype="float32").cuda()
                            hook_calls = []

                            def hook(**kwargs):
                                if hook_calls:
                                    return
                                hook_calls.append(kwargs.get("name"))
                                fill_seven[(1,)](x)

                            runtime.jit_post_compile_hook = hook
                            target_kernel = copy_tuple if use_tuple else copy_flat
                            with batch_launches([target_kernel]):
                                if use_tuple:
                                    copy_tuple[(1,)]((x, (out, None)), 0)
                                else:
                                    copy_flat[(1,)](x, out, 0)

                            self.assertGreaterEqual(len(hook_calls), 1)
                            self.assertAlmostEqual(
                                float(x.item()), 7.0,
                                msg=f"x wrong for warm_fill={warm_fill} graph={graph_mode} tuple={use_tuple}",
                            )
                            self.assertAlmostEqual(
                                float(out.item()), 7.0,
                                msg=f"out wrong for warm_fill={warm_fill} graph={graph_mode} tuple={use_tuple}",
                            )
                    finally:
                        runtime.jit_post_compile_hook = prev_hook
                        jt.flags.lazy_execution = prev_lazy
                        jt.flags.async_execution = prev_async
                        jt.flags.auto_graph_replay = prev_replay


class TestPointerSignatures(unittest.TestCase):
    def test_pointer_types_do_not_require_hashable_dtypes(self):
        from jittor.compat.triton import backend as bridge

        class DType(str):
            __hash__ = None

        for name, target in (("float32", "*fp32"), ("int32", "*i32")):
            data = jt.empty((1,), dtype=name)
            self.assertEqual(bridge._ptr_sig(data), target)
            for spelling in (name, "torch." + name):
                arg = types.SimpleNamespace(dtype=DType(spelling))
                self.assertEqual(bridge._ptr_sig(arg), target)
        unknown = types.SimpleNamespace(dtype=DType("unsupported_type"))
        with self.assertRaisesRegex(bridge.JittorTritonError, "unsupported_type"):
            bridge._ptr_sig(unknown)


class TestRocmTritonBridgeContracts(unittest.TestCase):
    """Host-runnable regressions for ROCm fast launch, device restore, and wave sizing."""

    def test_kernel_meta_observes_signature_replacement_and_uncached_defaults(self):
        import inspect, types
        from jittor.compat.triton import backend as bridge

        def fn(ptr, BLOCK: "tl.constexpr" = 64):
            pass

        k = types.SimpleNamespace(fn=fn, signature=inspect.signature(fn))
        meta1 = bridge._get_kernel_meta(k)
        self.assertEqual(meta1[4](123), (123, 64))

        fn.__defaults__ = (128,)
        k.signature = inspect.signature(fn)
        meta2 = bridge._get_kernel_meta(k)
        self.assertEqual(meta2[4](123), (123, 128))

        k_uncached = types.SimpleNamespace(fn=fn, signature=None)
        self.assertEqual(bridge._get_kernel_meta(k_uncached)[4](123), (123, 128))
        fn.__defaults__ = (256,)
        self.assertEqual(bridge._get_kernel_meta(k_uncached)[4](123), (123, 256))

    def test_rocm_fast_run_restores_ambient_device_on_cold_compile_and_fallback(self):
        import ctypes, inspect, types
        from contextlib import ExitStack
        from unittest import mock
        from jittor.compat.triton import backend as bridge

        class FakeVar:
            is_cuda = True
            is_finished = True
            device_id = 1
            dtype = "float32"
            device_ptr_ready = 0x1000

            def numel(self):
                return 4

        class FakeRt:
            def __init__(self):
                self.cur = 0

            def cudaGetDevice(self, ptr):
                ptr._obj.value = self.cur
                return 0

            def cudaSetDevice(self, dev):
                self.cur = int(dev.value)
                return 0

        rt = FakeRt()

        class FakeDriver:
            is_rocm = True
            warp_size = 64

            def __init__(self, dev):
                self.ordinal = dev

            def ensure_ctx(self):
                rt.cur = self.ordinal

            def check_shared_memory(self, shared):
                pass

            def get_function(self, cubin, name):
                return ctypes.c_void_p(0x9999)

            def launch_rocm_fast(self, *args):
                pass

        def fn(x):
            pass

        kernel = types.SimpleNamespace(fn=fn, signature=inspect.signature(fn))
        fake_jt = types.SimpleNamespace(
            Var=FakeVar,
            current_device=lambda: 0,
            sync=lambda *a, **k: None,
            core=types.SimpleNamespace(_preserve_step_readers=lambda *a, **k: None),
        )
        for compile_info, expected_ok in (
            ({"cubin": b"x", "name": "k", "num_warps": 4, "shared": 0,
              "scratch": 0, "profile_scratch": 0, "has_scratch": False, "has_profile_scratch": False}, True),
            ({"cubin": b"x", "name": "k", "num_warps": 4, "shared": 0,
              "scratch": 16, "profile_scratch": 0, "has_scratch": True, "has_profile_scratch": False}, False),
        ):
            rt.cur = 0
            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(bridge, "_rocm_fast_env_allowed", return_value=True))
                stack.enter_context(mock.patch.object(bridge, "_get_jt", return_value=fake_jt))
                stack.enter_context(mock.patch.object(bridge, "_JT_VAR_TYPE", FakeVar))
                stack.enter_context(mock.patch.object(bridge, "_FAST_COMPILE_CACHE", {}))
                stack.enter_context(mock.patch.object(bridge, "_KERNEL_META_CACHE", {}))
                stack.enter_context(mock.patch.object(bridge, "_ambient_runtime", return_value=rt))
                stack.enter_context(mock.patch.object(bridge._Driver, "_insts", {1: FakeDriver(1)}))
                stack.enter_context(mock.patch.object(bridge, "_compile", return_value=compile_info))
                ok = bridge._try_rocm_fast_run(kernel, (FakeVar(),), {}, (1,), _skip_cap_check=True)
                self.assertEqual(ok, expected_ok)
                self.assertEqual(rt.cur, 0)

    def test_rocm_fast_run_preserves_callable_grid_operand_replacement_on_fallback(self):
        import inspect, types
        from contextlib import ExitStack
        from unittest import mock
        from jittor.compat.triton import backend as bridge

        def fn(src, dst):
            pass

        kernel = types.SimpleNamespace(fn=fn, signature=inspect.signature(fn))
        orig_src, new_src, dst = object(), object(), object()

        def grid(meta):
            meta["src"] = new_src
            return [1]

        resolved = {}
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(bridge, "_rocm_fast_env_allowed", return_value=True))
            stack.enter_context(mock.patch.object(bridge, "_get_jt", return_value=types.SimpleNamespace(Var=type("V", (), {}))))
            stack.enter_context(mock.patch.object(bridge, "_JT_VAR_TYPE", type("V", (), {})))
            stack.enter_context(mock.patch.object(bridge, "_KERNEL_META_CACHE", {}))
            ok = bridge._try_rocm_fast_run(kernel, (orig_src, dst), {}, grid, _skip_cap_check=True, _resolved=resolved)
        self.assertFalse(ok)
        self.assertEqual(resolved["grid"], [1])
        self.assertIs(resolved["bound_arguments"]["src"], new_src)
        self.assertIs(resolved["bound_arguments"]["dst"], dst)

    def test_graph_node_launch_uses_driver_warp_size_for_wave32_and_wave64(self):
        import ctypes, inspect, types
        from contextlib import ExitStack
        from unittest import mock
        from jittor.compat.triton import backend as bridge

        class FakeVar:
            is_cuda = True
            is_finished = True
            placement_backend = 3
            device_id = 0
            dtype = "float32"
            _mem_ptr_now = 0x1000
            nbytes = 16

            def numel(self):
                return 4

            def _has_view_provenance(self):
                return False

            def _saved_storage_version(self):
                return (0, id(self))

        def fn(dst):
            pass

        param = types.SimpleNamespace(name="dst", is_constexpr=False, annotation_type=None,
                                      do_not_specialize=False, do_not_specialize_on_alignment=False)
        kernel = types.SimpleNamespace(fn=fn, signature=inspect.signature(fn), params=[param])

        for expected_ws in (32, 64):
            captured_cfg = []

            class FakeHipDriver:
                is_rocm = True
                warp_size = expected_ws
                lib = types.SimpleNamespace(hipModuleLaunchKernel=ctypes.c_void_p(0x1234))

                def ensure_ctx(self):
                    pass

                def check_shared_memory(self, shared):
                    pass

                def get_function(self, cubin, name):
                    return ctypes.c_void_p(0x5678)

                def ensure_dynamic_shared(self, func, shared):
                    pass

            info = {
                "cubin": b"x", "name": "k", "num_warps": 4, "shared": 0,
                "scratch": 0, "scratch_align": 1, "profile_scratch": 0, "profile_scratch_align": 1,
                "has_scratch": False, "has_profile_scratch": False, "n_ptx_params": 1,
            }
            with ExitStack() as stack:
                stack.enter_context(mock.patch.dict(os.environ, {"JITTOR_TRITON_GRAPH_NODE": "1"}))
                stack.enter_context(mock.patch.object(bridge, "_IS_ROCM_BACKEND", True))
                stack.enter_context(mock.patch.object(bridge, "_is_var", side_effect=lambda v: isinstance(v, FakeVar)))
                stack.enter_context(mock.patch.object(bridge, "_ambient_runtime", return_value=None))
                stack.enter_context(mock.patch.object(bridge._Driver, "get", return_value=FakeHipDriver()))
                stack.enter_context(mock.patch.object(bridge, "_compile", return_value=info))
                stack.enter_context(mock.patch.object(bridge, "_written_param_indices", return_value={0}))
                stack.enter_context(mock.patch.object(jt.ops, "cuda_launch",
                                                      side_effect=lambda rb, wb, cfg, *a: captured_cfg.append(cfg)))
                with jt.no_grad():
                    ok = bridge._try_graph_node_launch(kernel, (FakeVar(),), {}, (1,))
            self.assertTrue(ok)
            self.assertEqual(len(captured_cfg), 1)
            self.assertEqual(captured_cfg[0][6], 4 * expected_ws)

    def test_rocm_fast_run_preserves_constexpr_and_none_across_callable_grid(self):
        import inspect, types
        from contextlib import ExitStack
        from unittest import mock
        from jittor.compat.triton import backend as bridge

        class FakeVar:
            is_cuda = True
            is_finished = True
            placement_backend = 3
            device_id = 0
            dtype = "float32"
            _mem_ptr_now = 0x1000
            device_ptr_ready = 0x1000
            _storage_offset = staticmethod(lambda: 0)

            def numel(self):
                return 4

            def _has_view_provenance(self):
                return False

            def _is_view(self):
                return False

        def fn(dst, opt, x_val, C):
            pass

        params = [
            types.SimpleNamespace(name="dst", is_constexpr=False, annotation_type=None,
                                  do_not_specialize=False, do_not_specialize_on_alignment=False),
            types.SimpleNamespace(name="opt", is_constexpr=False, annotation_type=None,
                                  do_not_specialize=False, do_not_specialize_on_alignment=False),
            types.SimpleNamespace(name="x_val", is_constexpr=False, annotation_type=None,
                                  do_not_specialize=False, do_not_specialize_on_alignment=False),
            types.SimpleNamespace(name="C", is_constexpr=True, annotation_type=None,
                                  do_not_specialize=False, do_not_specialize_on_alignment=False),
        ]
        kernel = types.SimpleNamespace(fn=fn, signature=inspect.signature(fn), params=params)

        def mutating_grid(meta):
            meta["C"] = 9
            meta["opt"] = 7
            meta["x_val"] = 100
            return (1,)

        compiled_calls = []

        class FakeHipDriver:
            is_rocm = True
            warp_size = 64

            def ensure_ctx(self):
                pass

            def check_shared_memory(self, shared):
                pass

            def get_function(self, cubin, name):
                return 0x5678

            def launch_rocm_fast(self, *args):
                pass

        def fake_compile(jitfn, signature, constants, options, **kw):
            compiled_calls.append((dict(signature), dict(constants)))
            return {
                "cubin": b"x", "name": "k", "num_warps": 4, "shared": 0,
                "scratch": 0, "profile_scratch": 0,
                "has_scratch": False, "has_profile_scratch": False,
            }

        resolved = {}
        fake_jt = types.SimpleNamespace(
            Var=FakeVar,
            core=types.SimpleNamespace(_preserve_step_readers=lambda xs: None),
        )
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(bridge, "_rocm_fast_env_allowed", return_value=True))
            stack.enter_context(mock.patch.object(bridge, "_get_jt", return_value=fake_jt))
            stack.enter_context(mock.patch.object(bridge, "_JT_VAR_TYPE", FakeVar))
            stack.enter_context(mock.patch.object(bridge, "_ambient_runtime", return_value=None))
            stack.enter_context(mock.patch.object(bridge._Driver, "_insts", {0: FakeHipDriver()}))
            stack.enter_context(mock.patch.object(bridge, "_compile", side_effect=fake_compile))
            stack.enter_context(mock.patch.object(bridge, "_FAST_COMPILE_CACHE", {}))
            ok = bridge._try_rocm_fast_run(
                kernel, (FakeVar(), None, 3, 1), {}, mutating_grid,
                _skip_cap_check=True, _resolved=resolved,
            )
        self.assertTrue(ok)
        self.assertEqual(len(compiled_calls), 1)
        sig, consts = compiled_calls[0]
        self.assertEqual(sig["C"], "constexpr")
        self.assertEqual(consts["C"], 1)
        self.assertEqual(sig["opt"], "constexpr")
        self.assertIsNone(consts["opt"])
        self.assertEqual(resolved["bound_arguments"]["C"], 1)
        self.assertIsNone(resolved["bound_arguments"]["opt"])
        self.assertEqual(resolved["bound_arguments"]["x_val"], 100)
        self.assertTrue(resolved["was_callable_grid"])




class TestTritonAutotunerMutableConfig(unittest.TestCase):
    @unittest.skipUnless(_test_capability.check_accelerator("cuda", backend=jt).enabled, "CUDA required")
    def test_mutating_cached_config_invalidates_autotuner_and_fused_plans(self):
        import tempfile
        import triton
        import torch

        src = """
import triton, triton.language as tl
@triton.autotune(
    configs=[triton.Config({"BLOCK": 128}, num_warps=4), triton.Config({"BLOCK": 256}, num_warps=4)],
    key=["n"],
)
@triton.jit
def _mut_add_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) + 1.0, mask=m)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(src)
            mod_path = tf.name
        import importlib.util, os
        try:
            spec = importlib.util.spec_from_file_location("_jt_mut_cfg_mod", mod_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            a = torch.ones((2048,), device="cuda", dtype=torch.float32)
            b = torch.empty_like(a)
            seen = []
            def gfn(meta):
                seen.append(meta["BLOCK"])
                return (triton.cdiv(2048, meta["BLOCK"]),)
            for _ in range(4):
                mod._mut_add_k[gfn](a, b, 2048)
                torch.cuda.synchronize()
            self.assertGreaterEqual(len(getattr(mod._mut_add_k, "_jt_fused_plans", {})), 1)
            cfg = next(iter(mod._mut_add_k.cache.values()))
            cfg.kwargs["BLOCK"] = 1024
            # P2-A: change input and fill output with sentinel so stale output cannot pass.
            a.fill_(5.0)
            b.fill_(-999.0)
            mod._mut_add_k[gfn](a, b, 2048)
            torch.cuda.synchronize()
            self.assertEqual(seen[-1], 1024)
            self.assertEqual(float((b - 6.0).abs().max().item()), 0.0)
            # P1-B: mutating ir_override invalidates fused plan and forwards ir_override.
            recorded = []
            class _Rec:
                def run(self, *rargs, **rkwargs):
                    recorded.append(dict(rkwargs))
                    return None
            orig_fn = mod._mut_add_k.fn
            mod._mut_add_k.fn = _Rec()
            cfg.ir_override = "audit-placeholder.ttgir"
            try:
                mod._mut_add_k[gfn](a, b, 2048)
            finally:
                mod._mut_add_k.fn = orig_fn
            self.assertEqual(len(recorded), 1)
            self.assertEqual(recorded[0].get("ir_override"), "audit-placeholder.ttgir")
        finally:
            os.unlink(mod_path)



    @unittest.skipUnless(_test_capability.check_accelerator("cuda", backend=jt).enabled, "CUDA required")
    def test_mutating_signed_zero_and_int_float_config_invalidates_fused_plan(self):
        """P1-F: +0.0 vs -0.0 and 1 vs 1.0 config mutations invalidate cached Triton fused plans."""
        import importlib.util, math, os, tempfile
        import triton
        import torch

        src = """
import triton, triton.language as tl
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 128, "VAL": 0.0}, num_warps=4),
        triton.Config({"BLOCK": 256, "VAL": 0.0}, num_warps=4),
    ],
    key=["n"],
)
@triton.jit
def _mut_sz_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr, VAL: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) * VAL, mask=m)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(src)
            mod_path = tf.name
        try:
            spec = importlib.util.spec_from_file_location("_jt_mut_sz_mod", mod_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            a = torch.ones((2048,), device="cuda", dtype=torch.float32)
            b = torch.empty_like(a)
            seen = []
            def gfn(meta):
                seen.append((type(meta["VAL"]), meta["VAL"], math.copysign(1.0, float(meta["VAL"]))))
                return (triton.cdiv(2048, meta["BLOCK"]),)
            for _ in range(4):
                mod._mut_sz_k[gfn](a, b, 2048)
                torch.cuda.synchronize()
            self.assertGreaterEqual(len(getattr(mod._mut_sz_k, "_jt_fused_plans", {})), 1)
            self.assertEqual(math.copysign(1.0, float(b[0].item())), 1.0)
            cfg = next(iter(mod._mut_sz_k.cache.values()))
            # Mutate +0.0 -> -0.0
            cfg.kwargs["VAL"] = -0.0
            b.fill_(1.0)
            mod._mut_sz_k[gfn](a, b, 2048)
            torch.cuda.synchronize()
            self.assertEqual(seen[-1][2], -1.0)
            self.assertEqual(math.copysign(1.0, float(b[0].item())), -1.0)
            # Mutate -0.0 -> 1 (int), then 1 -> 1.0 (float)
            cfg.kwargs["VAL"] = 1
            b.fill_(-999.0)
            mod._mut_sz_k[gfn](a, b, 2048)
            torch.cuda.synchronize()
            self.assertIs(seen[-1][0], int)
            self.assertEqual(float(b[0].item()), 1.0)
            cfg.kwargs["VAL"] = 1.0
            b.fill_(-999.0)
            mod._mut_sz_k[gfn](a, b, 2048)
            torch.cuda.synchronize()
            self.assertIs(seen[-1][0], float)
            self.assertEqual(float(b[0].item()), 1.0)
        finally:
            os.unlink(mod_path)

    @unittest.skipUnless(_test_capability.check_accelerator("cuda", backend=jt).enabled, "CUDA required")
    def test_autotuner_fast_path_preserves_config_dict_and_disk_cache(self):
        """Autotuner fast path must not mutate triton.Config.__dict__ (breaks Triton 3.x disk cache)."""
        import gc, importlib.util, json, os, tempfile
        import triton
        import torch
        import jittor.compat.triton as jt_triton

        src = """
import triton, triton.language as tl
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 128}, num_warps=4),
        triton.Config({"BLOCK": 256}, num_warps=4),
    ],
    key=["n"],
    cache_results=True,
)
@triton.jit
def _disk_cache_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) + 2.0, mask=m)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(src)
            mod_path = tf.name
        try:
            spec = importlib.util.spec_from_file_location("_jt_disk_cache_mod", mod_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            a1 = torch.ones((1024,), device="cuda", dtype=torch.float32)
            b1 = torch.empty_like(a1)
            gfn1 = lambda meta: (triton.cdiv(1024, meta["BLOCK"]),)
            for _ in range(4):
                mod._disk_cache_k[gfn1](a1, b1, 1024)
                torch.cuda.synchronize()
            self.assertEqual(float((b1 - 3.0).abs().max().item()), 0.0)
            cfg1 = next(iter(mod._disk_cache_k.cache.values()))
            # No _jt_* attributes polluted onto Config.__dict__, and JSON + Config(**...) round-trips cleanly.
            self.assertEqual([k for k in cfg1.__dict__ if k.startswith("_jt_")], [])
            serialized = json.dumps(cfg1.__dict__)
            reloaded = triton.Config(**json.loads(serialized))
            self.assertEqual(reloaded.kwargs, cfg1.kwargs)
            self.assertEqual(reloaded.num_warps, cfg1.num_warps)
            cfg1_id = id(cfg1)
            self.assertIn(cfg1_id, jt_triton._AUTOTUNER_CONFIG_STATE)

            # Second distinct autotune key re-benchmarks the same Config instances and writes disk cache JSON.
            a2 = torch.full((2048,), 4.0, device="cuda", dtype=torch.float32)
            b2 = torch.empty_like(a2)
            gfn2 = lambda meta: (triton.cdiv(2048, meta["BLOCK"]),)
            mod._disk_cache_k[gfn2](a2, b2, 2048)
            torch.cuda.synchronize()
            self.assertEqual(float((b2 - 6.0).abs().max().item()), 0.0)

            # Clearing in-memory cache + fused plans forces Triton disk-cache reload via Config(**config).
            mod._disk_cache_k.cache.clear()
            if hasattr(mod._disk_cache_k, "_jt_fused_plans"):
                mod._disk_cache_k._jt_fused_plans.clear()
            b2.fill_(-1.0)
            mod._disk_cache_k[gfn2](a2, b2, 2048)
            torch.cuda.synchronize()
            self.assertEqual(float((b2 - 6.0).abs().max().item()), 0.0)

            # Non-weakref Config subclass works without crashing or polluting attributes.
            class _SlotCfg:
                __slots__ = ("kwargs", "num_warps", "num_stages", "pre_hook")
                def __init__(self, kw):
                    self.kwargs = dict(kw)
                    self.num_warps = 4
                    self.num_stages = 2
                    self.pre_hook = None
                def all_kwargs(self):
                    return {"BLOCK": self.kwargs["BLOCK"], "num_warps": self.num_warps, "num_stages": self.num_stages}

            k2 = next(iter(mod._disk_cache_k.cache.keys()))
            mod._disk_cache_k.cache[k2] = _SlotCfg({"BLOCK": 128})
            if hasattr(mod._disk_cache_k, "_jt_fused_plans"):
                mod._disk_cache_k._jt_fused_plans.clear()
            b2.fill_(-1.0)
            mod._disk_cache_k[gfn2](a2, b2, 2048)
            torch.cuda.synchronize()
            self.assertEqual(float((b2 - 6.0).abs().max().item()), 0.0)

            # Weakref eviction removes dead Config state from _AUTOTUNER_CONFIG_STATE.
            del cfg1, reloaded
            mod._disk_cache_k.cache.clear()
            mod._disk_cache_k.configs = []
            mod._disk_cache_k.configs_timings = {}
            mod._disk_cache_k.best_config = None
            if hasattr(mod._disk_cache_k, "_jt_fused_plans"):
                mod._disk_cache_k._jt_fused_plans.clear()
            del mod
            gc.collect()
            self.assertNotIn(cfg1_id, jt_triton._AUTOTUNER_CONFIG_STATE)
        finally:
            os.unlink(mod_path)

if __name__ == "__main__":
    unittest.main(verbosity=2)
