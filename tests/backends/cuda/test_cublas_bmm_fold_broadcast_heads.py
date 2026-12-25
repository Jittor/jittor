"""CUDA BMM with one key/value matrix shared by all heads of a batch."""

import numpy as np
import pytest

import jittor as jt
import jittor_utils
from _helpers import capability
from jittor._runtime.backend_libraries import get_library_ops
from jittor.profiling import memory_stats


DTYPES = ("float32", "float16", "bfloat16")


@pytest.fixture
def bmm():
    capability.require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, float32_matmul_precision="highest",
                       lazy_execution=1, auto_flush_ops=0, auto_graph_replay=0):
        yield get_library_ops("cublas", load=True).cublas_batched_matmul


@pytest.fixture(scope="module")
def dispatch_key():
    # An empty key selects run() even when a matching JIT binary is cached.
    # Checking input identity also catches a constructor-inserted dense copy.
    capability.require_accelerator("cuda")
    return jittor_utils.compile_module(r"""
#include "core/var_holder.h"
#include "core/op.h"
namespace jittor {
// @pyjt(bmm_dispatch_key)
string bmm_dispatch_key(VarHolder* out, VarHolder* a, VarHolder* b) {
    ExecutionBackendScope scope(BackendId::Cuda);
    auto* op = out->var->input();
    CHECK(op->input(0) == a->var && op->input(1) == b->var);
    return op->get_jit_key(get_jk());
}
}
""", jt.compiler.cc_flags).bmm_dispatch_key


def _tensor(rng, shape, dtype="float32"):
    return jt.array(rng.standard_normal(shape, dtype=np.float32) * 0.125).cast(dtype).sync()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tb", [True, False])
@pytest.mark.parametrize("B,H,M,K,N,offset,pad,shared", [
    (1, 16, 1, 64, 1024, 0, 0, False),
    (8, 16, 1, 1024, 64, 0, 0, False),
    (4, 32, 4, 16, 32, 8, 0, False),
    (4, 4, 32, 17, 13, 1, 2, False),
    (4, 4, 3, 7, 9, 0, 0, False),
    (4, 4, 4, 64, 64, 1, 0, False),
    (4, 16, 1, 3, 4, 0, 0, True),
])
def test_shared_heads(bmm, dispatch_key, dtype, tb, B, H, M, K, N, offset, pad, shared):
    rng = np.random.default_rng(71)
    rows, cols = (N, K) if tb else (K, N)
    ld = cols + pad
    outer = 0 if shared else rows * ld
    alpha = 1.0 if shared else K ** -0.5
    with jt.no_grad():
        a = _tensor(rng, (B, H, M, K), dtype)
        raw = _tensor(rng, (offset + (1 if shared else B) * rows * ld,), dtype)
        b = raw._strided_view((B, H, rows, cols), (outer, 0, ld, 1), offset).sync()
        y = bmm(a, b, False, tb, alpha)
        assert dispatch_key(y, a, b) == ""
        assert tuple(y.shape) == (B, H, M, N) and y.dtype == dtype
        before = memory_stats()["allocation.all.allocated"]
        y.sync(True, False)
        # Only the result, with no 3 * B * H device pointer scratch.
        assert memory_stats()["allocation.all.allocated"] - before == 1
        assert y.location() == "device" and y._storage_is_contiguous()
        ref = bmm(a, b.contiguous(), False, tb, alpha)
        atol = {"float32": 1e-5, "float16": 1e-4, "bfloat16": 1e-3}[dtype]
        np.testing.assert_allclose(y.float32().numpy(), ref.float32().numpy(), atol=atol, rtol=0)


def test_dense_tiny_kernel_still_uses_jit(bmm, dispatch_key):
    rng = np.random.default_rng(81)
    with jt.no_grad():
        a = _tensor(rng, (4, 16, 3, 3))
        b = _tensor(rng, (4, 16, 3, 3))
        y = bmm(a, b, False, False)
        assert dispatch_key(y, a, b)
        np.testing.assert_allclose(y.numpy(), a.numpy() @ b.numpy(), atol=1e-6, rtol=0)


@pytest.mark.parametrize("tier", ["high", "medium"])
def test_unaligned_outer_stride_uses_strict_fp32(bmm, dispatch_key, tier):
    # All pointers, leading dimensions and head strides are aligned. Only
    # the physical stride between distinct RHS matrices breaks alignment.
    rng = np.random.default_rng(87)
    with jt.no_grad():
        a = _tensor(rng, (4, 16, 1, 64))
        raw = _tensor(rng, (4, 4097))
        b = raw._strided_view((4, 16, 64, 64), (4097, 0, 1, 64), 0).sync()
        expected = bmm(a, b, False, False).numpy()
        with jt.flag_scope(float32_matmul_precision=tier):
            y = bmm(a, b, False, False)
            assert dispatch_key(y, a, b) == ""
            np.testing.assert_array_equal(y.numpy(), expected)


@pytest.mark.parametrize("layout", ["trans_a", "pitched_a", "sequence_c", "dense_b", "gapped_b"])
def test_unfolded_layouts(bmm, dispatch_key, layout):
    rng = np.random.default_rng(17)
    ta = layout == "trans_a"
    with jt.no_grad():
        a = _tensor(rng, (4, 4, 8, 5) if ta else (4, 4, 5, 8))
        if layout == "pitched_a":
            a = _tensor(rng, (4, 4, 5, 9))._strided_view((4, 4, 5, 8), (180, 45, 9, 1), 0).sync()
        step = 48 if layout in ("dense_b", "gapped_b") else 0
        outer = 240 if layout == "gapped_b" else (192 if step else 48)
        b = _tensor(rng, (4, outer))._strided_view((4, 4, 8, 6), (outer, step, 6, 1), 0).sync()
        y = bmm(a, b, ta, False, 1.0, layout == "sequence_c")
        assert bool(dispatch_key(y, a, b)) == (layout != "dense_b")
        assert y._storage_is_contiguous() == (layout != "sequence_c")
        lhs = a.numpy().swapaxes(-1, -2) if ta else a.numpy()
        np.testing.assert_allclose(y.numpy(), lhs @ b.numpy(), atol=1e-6, rtol=0)


def test_negative_outer_stride_is_rejected(bmm):
    with pytest.raises(RuntimeError, match="non-negative strides"):
        jt.ones((4, 8, 8))._strided_view((4, 4, 8, 8), (-64, 0, 8, 1), 192).sync()


@pytest.mark.parametrize("B,M,K,N", [(0, 3, 8, 4), (4, 0, 8, 4), (4, 3, 0, 4), (4, 3, 8, 0)])
def test_empty(bmm, B, M, K, N):
    a = jt.ones((B, 4, M, K))
    b = jt.ones((B, 1, K, N)).expand(B, 4, K, N)
    y = bmm(a, b, False, False).sync()
    assert tuple(y.shape) == (B, 4, M, N)
    np.testing.assert_array_equal(y.numpy(), np.zeros((B, 4, M, N)))


def test_shared_kv_gradients(bmm):
    rng = np.random.default_rng(77)
    q, k, v, dout = [_tensor(rng, shape) for shape in
                     [(4, 4, 3, 8), (4, 1, 9, 8), (4, 1, 9, 8), (4, 4, 3, 8)]]

    def gradients(dense):
        key, value = [x.expand(4, 4, 9, 8) for x in (k, v)]
        if dense:
            key, value = key.contiguous(), value.contiguous()
        else:
            assert key._storage_strides()[1] == value._storage_strides()[1] == 0
        scores = bmm(q, key, False, True, 8 ** -0.5)
        out = bmm(jt.nn.softmax(scores, dim=-1), value, False, False)
        return [g.numpy() for g in jt.grad((out * dout).sum(), [q, k, v])]

    for actual, expected in zip(gradients(False), gradients(True)):
        assert np.any(expected)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("dtype", DTYPES)
def test_deterministic_capture_and_replay(bmm, dtype):
    prev = jt.core.backend_get_deterministic_algorithms()
    try:
        jt.core.backend_set_deterministic_algorithms(True)
        assert jt.core.backend_deterministic_algorithms_enabled()
        with jt.no_grad():
            rng = np.random.default_rng(19)
            q = _tensor(rng, (4, 16, 1, 64), dtype)
            k = _tensor(rng, (4, 1, 128, 64), dtype).expand(4, 16, 128, 64).sync()
            expected = bmm(q, k, False, True).float32().numpy()
            np.testing.assert_array_equal(bmm(q, k, False, True).float32().numpy(), expected)
            jt.sync_all(True)
            assert jt.core.graph_capture_begin()
            try:
                out = bmm(q, k, False, True)
                out.sync(False, False)
            finally:
                graph = jt.core.graph_capture_end()
            assert graph, jt.core.graph_capture_refusal()
            try:
                jt.core.graph_launch(graph)
                np.testing.assert_array_equal(out.clone().float32().numpy(), expected)
                q._copy_into(jt.zeros_like(q))
                jt.core.graph_launch(graph)
                np.testing.assert_array_equal(out.clone().float32().numpy(), 0)
            finally:
                jt.core.graph_release(graph)
    finally:
        jt.core.backend_set_deterministic_algorithms(prev)
