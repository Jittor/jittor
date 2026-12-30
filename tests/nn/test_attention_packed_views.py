"""Prove the CUDA attention view and tape contracts with real host Vars."""

import numpy as np
import pytest

import jittor as jt
from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as cudnn
from jittor.backends.cuda.kernels.nn import fused_attention_f32_cuda as f32


def _views(width=3, heads=2):
    data = np.arange(1 * 5 * width * heads * 8, dtype="f").reshape(1, 5, width, heads, 8)
    root = jt.array(data).start_grad()
    root.sync()
    mids = [root[:, :, i] for i in range(width)]
    return root, mids, [t.transpose(0, 2, 1, 3) for t in mids]


@pytest.mark.parametrize("module", [cudnn, f32])
@pytest.mark.parametrize("heads", [1, 2])
def test_training_proves_order_and_preserves_the_original_root(module, heads):
    with jt.flag_scope(transpose_storage_view=1):
        root, mids, views = _views(heads=heads)
        check = module._packed_qkv_root_for_training
        holder = check(*views)
        assert holder is not None and holder.requires_grad
        assert check(views[1], views[0], views[2]) is None
        assert check(views[0].detach(), *views[1:]) is None
        other, _, other_views = _views(heads=heads)
        assert check(*views[:2], other_views[2]) is None
        with jt.no_grad():
            assert check(*views) is None
        expected = root.numpy().copy()
        root.swap(jt.zeros_like(other))
        np.testing.assert_array_equal(holder.numpy(), expected)


@pytest.mark.parametrize("module", [cudnn, f32])
@pytest.mark.parametrize("level", ["logical", "intermediate"])
def test_training_respects_observers_on_the_whole_view_chain(module, level):
    with jt.flag_scope(transpose_storage_view=1):
        root, mids, views = _views()
        check = module._packed_qkv_root_for_training
        assert check(*views) is not None
        watched = views[1] if level == "logical" else mids[1]
        watched.register_hook(lambda grad: grad)
        assert check(*views) is None


@pytest.mark.parametrize("width", [2, 3])
def test_inference_never_reconnects_to_the_base(width):
    with jt.flag_scope(transpose_storage_view=1):
        root, mids, views = _views(width)
        check = cudnn._packed_kv_view if width == 2 else cudnn._packed_qkv_view
        holder = check(*views)
        assert holder is not None and not holder.requires_grad
        assert root.requires_grad and all(t.requires_grad for t in views)
        assert check(*reversed(views)) is None
        np.testing.assert_array_equal(holder.numpy(), root.numpy())


def test_transposed_input_remains_an_autograd_target():
    with jt.flag_scope(transpose_storage_view=1):
        root = jt.array(np.ones((1, 5, 2, 8), "f")).start_grad()
        root.sync()
        q = root.transpose(0, 2, 1, 3)
        physical = cudnn._to_physical_view(q, True)
        assert tuple(physical.shape) == tuple(root.shape)
        for grad in jt.grad(physical.sum(), [q, root]):
            np.testing.assert_array_equal(grad.numpy(), 1.0)


@pytest.mark.parametrize("storage_transpose", [0, 1])
def test_unpacked_derivatives_are_views_with_distinct_edges(storage_transpose):
    from jittor.backends.cuda.kernels.nn._attention_views import unpack_gradients

    data = np.arange(2 * 5 * 3 * 2 * 8, dtype="f").reshape(2, 5, 3, 2, 8)
    with jt.flag_scope(transpose_storage_view=storage_transpose):
        packed = jt.array(data).start_grad()
        packed.sync()
        planes = unpack_gradients(packed)
        assert len(planes) == 3
        assert all(t._producer_is_view() for t in planes)
        grad = jt.grad(sum((i + 1) * t.sum() for i, t in enumerate(planes)), packed)
        expected = np.broadcast_to(np.arange(1, 4).reshape(1, 1, 3, 1, 1), data.shape)
        np.testing.assert_array_equal(grad.numpy(), expected)
        for i, t in enumerate(planes):
            np.testing.assert_array_equal(t.numpy(), data[:, :, i].transpose(0, 2, 1, 3))


@pytest.mark.parametrize("direct,flip", [(True, False), (False, False), (False, True)])
def test_packed_function_keeps_all_three_tape_edges(monkeypatch, direct, flip):
    with jt.flag_scope(transpose_storage_view=1):
        root, mids, views = _views()
        packed = cudnn._packed_qkv_root_for_training(*views)
        # Replace CUDA kernels only. Function.apply, storage views, the
        # gradient tape and the gather backwards are real.
        dqkv = np.arange(root.numel(), dtype="f").reshape(tuple(root.shape))
        if direct:
            monkeypatch.setattr(cudnn, "_forward", lambda q, *args: (q[:, :, 0], None))
            monkeypatch.setattr(cudnn, "_fa2_packed_backward", lambda *args: jt.array(dqkv))
        else:
            def unpack(shapes, dtypes, args, *, cuda_src):
                assert cuda_src is cudnn._UNPACK_QKV_SRC
                return [args[0][:, :, i] for i in range(3)]

            monkeypatch.setattr(jt, "code", unpack)
            monkeypatch.setattr(cudnn, "_forward", lambda q, *args: (q, None))
            def backward(q, k, v, out, go, stats, scale, causal, layout, bias, *, aligned):
                assert aligned and bool(layout & cudnn._DO_FLIP) == flip
                assert tuple(go.shape) == tuple(views[0].shape if flip else q.shape)
                return [jt.array(dqkv[:, :, i].copy()) for i in range(3)]

            monkeypatch.setattr(cudnn, "_supported", lambda *args: flip)
            monkeypatch.setattr(cudnn, "_backward", backward)
        call = cudnn._PackedCall(packed, 0.5, False, direct)
        out = cudnn._CudnnPackedAttention.apply(*views, call)
        assert tuple(out.shape) == tuple(views[0].shape)
        dy = jt.array(np.ones(tuple(out.shape), dtype="f"))
        *logical, total = jt.grad((out * dy).sum(), [*views, root])
        for i, g in enumerate(logical):
            np.testing.assert_array_equal(g.numpy(), dqkv[:, :, i].transpose(0, 2, 1, 3))
        np.testing.assert_array_equal(total.numpy(), dqkv)
