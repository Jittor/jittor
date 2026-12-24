"""The native Python matrix/conv entry points execute their registered selections."""

from _helpers import capability as _test_capability

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("use_cuda", [0, 1])
def test_batched_matmul_calls_selected_library_and_filters_dtype(monkeypatch, use_cuda):
    import jittor as jt
    from jittor.nn.functional import matrix

    if use_cuda and not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    calls = []
    lookups = []
    result = object()

    def matmul_call(a, b, trans_a, trans_b):
        calls.append((tuple(a.shape), tuple(b.shape), trans_a, trans_b))
        return result

    def library(name, *, load=False):
        lookups.append((name, load))
        return SimpleNamespace(cublas_batched_matmul=matmul_call,
                               mkl_batched_matmul=matmul_call)

    monkeypatch.setattr(matrix, "get_library_ops", library)
    with jt.flag_scope(use_cuda=use_cuda):
        a = jt.array(np.zeros((2, 3, 4), dtype=np.float32))
        b = jt.array(np.zeros((2, 4, 5), dtype=np.float32))
        assert matrix.matmul(a, b) is result
        assert calls == [((2, 3, 4), (2, 4, 5), False, False)]
        assert {name for name, _ in lookups} == {"cublas" if use_cuda else "mkl"}
        if not use_cuda:
            assert ("mkl", True) in lookups
        lookups.clear()
        integer_a, integer_b = a.int32(), b.int32()
        assert matrix.select_kernel("batched_matmul", integer_a, integer_b, False, False) is None
        assert lookups == []


def test_batched_matmul_probes_cblas_only_for_views_or_broadcast_batches(monkeypatch):
    import jittor as jt
    from jittor.nn.functional import matrix

    lookups = []
    mkl = SimpleNamespace(mkl_batched_matmul=object())

    def library(name, *, load=False):
        lookups.append((name, load))
        return {"mkl": mkl, "blas": blas}[name]

    monkeypatch.setattr(matrix, "get_library_ops", library)
    with jt.flag_scope(use_cuda=0, amp_reg=0):
        dense = jt.ones((2, 3, 4))
        rhs = jt.ones((2, 4, 5))
        # transpose() may materialize a dense result. Build the actual view
        # whose strides the batched library selector must inspect.
        storage = jt.array(np.arange(24, dtype=np.float32).reshape(2, 4, 3)).sync()
        transposed = storage._strided_view((2, 3, 4), (12, 1, 3), 0).sync()
        assert tuple(transposed._storage_strides()) == (12, 1, 3)
        np.testing.assert_array_equal(transposed.numpy(), storage.numpy().transpose(0, 2, 1))
        singleton = jt.ones((1, 3, 4))
        assert not transposed._storage_is_contiguous()
        for blas in (None, object()):
            lookups.clear()
            assert matrix._supports_mkl_batched(dense, rhs)
            assert lookups == [("mkl", True)]
            for lhs in (transposed, singleton):
                lookups.clear()
                assert matrix._supports_mkl_batched(lhs, rhs) is (blas is None)
                assert lookups == [("mkl", True), ("blas", True)]


@pytest.mark.parametrize("use_cuda", [0, 1])
def test_conv2d_priority_and_explicit_depthwise_disable(monkeypatch, use_cuda):
    import jittor as jt
    from jittor._runtime.dispatch import select_kernel
    from jittor.nn.backends import cudnn, onednn
    from jittor.nn.modules import depthwise

    if use_cuda and not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    monkeypatch.setattr(cudnn, "get_library_ops", lambda name: object())
    # Both rows are answered from a stub, so which kernel this picks does not
    # depend on whether some earlier file in the process happened to load
    # oneDNN -- the CPU row asks for the library, and its loader is lazy.
    monkeypatch.setattr(onednn, "get_library_ops",
                        lambda name, load=False: SimpleNamespace(mkl_conv=object()))
    with jt.flag_scope(use_cuda=use_cuda):
        x = jt.array(np.zeros((1, 2, 5, 5), dtype=np.float32))
        weight = jt.array(np.zeros((2, 1, 3, 3), dtype=np.float32))
        args = (x, weight, None, (1, 1), (0, 0), (1, 1), 2)
        selected = select_kernel("conv2d", *args)
        disabled = select_kernel("conv2d", *args, _depthwise_fast_path=False)
        if use_cuda:
            assert selected is depthwise._depthwise_conv2d
            assert disabled is cudnn._try_cudnn_conv2d.__wrapped__
        else:
            # The CPU row is oneDNN's, and the depthwise switch is a CUDA-only
            # row, so it does not change the answer here. This used to assert
            # None on both: there was no CPU row at all, and a CPU convolution
            # reached oneDNN only through a tuner relay that no longer fires.
            assert selected is onednn._try_onednn_conv2d.__wrapped__
            assert disabled is onednn._try_onednn_conv2d.__wrapped__


def test_projected_rnn_declines_library_without_loading_it(monkeypatch):
    import jittor as jt
    from jittor.nn.modules import recurrent_base

    loaded = []
    monkeypatch.setattr(recurrent_base, "get_library", lambda name: loaded.append(name))
    assert not recurrent_base._supports_cudnn_rnn(
        None, None, SimpleNamespace(proj_size=2), ())
    assert loaded == []


@pytest.mark.parametrize("provide_hidden", [False, True])
def test_rnn_internal_factories_follow_input_device(provide_hidden):
    import jittor as jt

    if not _test_capability.check_accelerator('cuda', backend=jt).enabled or _test_capability.device_count('cuda', backend=jt) < 2:
        pytest.skip("two CUDA devices are required")
    with jt.flag_scope(use_cuda=1, device_id=1, no_grad=1):
        model = jt.nn.RNN(3, 4, nonlinearity="tanh")
        model.eval()
        x = jt.array(np.arange(6, dtype=np.float32).reshape(2, 1, 3) / 8)
        hx = jt.zeros((1, 1, 4), dtype="float32") if provide_hidden else None
        output, hidden = model(x, hx)
        jt.sync_all(True)
        assert output.device_id == hidden.device_id == 1
        expected_output = output.numpy().copy()
        expected_hidden = hidden.numpy().copy()

        with jt.flag_scope(device_id=0):
            actual_output, actual_hidden = model(x, hx)
            jt.sync_all(True)
            assert jt.introspection.policy.runtime.device_id == 0
            for value in (actual_output, actual_hidden):
                assert value.device_id == 1
                assert value.location() == "device"
            np.testing.assert_allclose(actual_output.numpy(), expected_output,
                                       rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(actual_hidden.numpy(), expected_hidden,
                                       rtol=1e-5, atol=1e-6)


def test_bmm_transpose_normalizes_mixed_autocast_before_kernel_selection(monkeypatch):
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    from jittor._runtime import amp_context
    from jittor.nn.functional import matrix

    seen = []
    sentinel = object()

    def strict_relay(a, b, trans_a, trans_b):
        # Mirrors MappedMatmulOp (mapped_matmul_op.cc:34): same dtype required.
        assert a.dtype == b.dtype, f"mixed dtypes reached relay: {a.dtype} vs {b.dtype}"
        seen.append((dtype_name(a.dtype), dtype_name(b.dtype), trans_a, trans_b))
        return sentinel

    def fake_select(op, a, b, trans_a, trans_b):
        if op == "batched_matmul":
            return strict_relay
        return None

    monkeypatch.setattr(matrix, "select_kernel", fake_select)
    a_f32 = jt.ones((2, 3, 4), dtype="float32")
    b_bf16 = jt.ones((2, 5, 4), dtype="bfloat16")

    # Under active Torch BF16 autocast, bmm_transpose must cast mixed inputs
    # before invoking the selected batched_matmul relay, without mutating inputs.
    amp_context.set_torch_autocast_active(True, devices={"cpu", "cuda", "npu"})
    try:
        with jt.flag_scope(use_cuda=0, amp_reg=jt.amp_flags.prefer_bfloat16):
            out = matrix.bmm_transpose(a_f32, b_bf16)
    finally:
        amp_context.set_torch_autocast_active(False)

    assert out is sentinel
    assert seen == [("bfloat16", "bfloat16", 0, 1)]
    assert dtype_name(a_f32.dtype) == "float32"
    assert dtype_name(b_bf16.dtype) == "bfloat16"

    # Matched-dtype hot path must bypass autocast normalization completely.
    called_autocast = []
    monkeypatch.setattr(
        amp_context,
        "torch_autocast_active_for",
        lambda var: called_autocast.append(var) or True,
    )
    seen.clear()
    b_f32 = jt.ones((2, 5, 4), dtype="float32")
    with jt.flag_scope(use_cuda=0, amp_reg=jt.amp_flags.prefer_bfloat16):
        out_same = matrix.bmm_transpose(a_f32, b_f32)
    assert out_same is sentinel
    assert seen == [("float32", "float32", 0, 1)]
    assert called_autocast == []
