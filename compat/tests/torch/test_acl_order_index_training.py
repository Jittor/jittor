"""Numerical contracts shared by the ACL eager paths and the CPU reference."""

import gc
import numpy as np
import pytest

import jittor as jt
import torch
import torch.nn.functional as F
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture
def device():
    acl = getattr(jt.compiler, "has_acl", False)
    with jt.flag_scope(use_cuda=int(acl)), forbid_backend_fallbacks():
        yield "npu" if acl else "cpu"
        jt.sync_all(bool(acl))


def host(x, device):
    assert x.device.type == device
    return x.detach().cpu().numpy()


@pytest.mark.parametrize("descending,sorted_output", [(True, True), (False, False)])
def test_order_new_addresses_and_options(device, descending, sorted_output):
    # Retain all results until every launch has run. Stale executor addresses
    # would overwrite the first pair, even if the last pair looked correct.
    outputs = []
    with torch.no_grad():
        for i, k in enumerate((3, 3, 3, 1, 1)):
            data = np.random.default_rng(i).permutation(48).reshape(4, 12).astype('f')
            x = torch.tensor(data, device=device)
            jt.sync_all(True)
            top = torch.topk(x, k, largest=descending, sorted=sorted_output)
            order = torch.sort(x, descending=descending, stable=i >= 3)
            outputs.append((x, data, k, top, order))
        for x, data, k, top, order in outputs:
            idx = np.argsort(-data if descending else data)
            values = np.take_along_axis(data, idx, axis=1)
            np.testing.assert_array_equal(host(order[0], device), values)
            np.testing.assert_array_equal(host(order[1], device), idx)
            actual = host(top[0], device)
            np.testing.assert_array_equal(
                actual, np.take_along_axis(data, host(top[1], device), axis=1))
            expected = values[:, :k]
            if not sorted_output:
                actual, expected = np.sort(actual), np.sort(expected)
            np.testing.assert_array_equal(actual, expected)
        assert torch.topk(x, 0)[0].numel() == 0


@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_gather_duplicate_scatter_accumulates_into_existing_values(device, width):
    with torch.no_grad():
        results = []
        for i in range(4):
            data = np.arange(16, dtype='f').reshape(2, 8) + i
            idx = np.array([[1, 1, 3, 1], [2, 0, 0, 2]], dtype=width) + i
            if i >= 2:
                idx = np.tile(idx, (1, 2))
            x = torch.tensor(data, device=device)
            index = torch.tensor(idx, device=device)
            out = torch.tensor(data + 3, device=device)
            jt.sync_all(True)
            gathered = torch.gather(x, 1, index)
            out.scatter_add_(1, index, gathered)
            expected = data + 3
            ref = np.take_along_axis(data, idx, axis=1)
            np.add.at(expected, (np.arange(2)[:, None], idx), ref)
            results.append((x, index, out, gathered, ref, expected))
            if i == 3:
                with jt.flag_scope(keep_graph=1):
                    pending = torch.zeros(data.shape, device=device)
                pending.scatter_add_(1, index, gathered)
                np.testing.assert_array_equal(host(pending, device), expected - (data + 3))
        for _, _, out, gathered, ref, expected in results:
            np.testing.assert_array_equal(host(gathered, device), ref)
            np.testing.assert_array_equal(host(out, device), expected)


@pytest.mark.parametrize("width,pad", [(np.int32, 2), (np.int64, None)])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_embedding_duplicate_gradient_hook(device, width, pad, dtype):
    if dtype == "bfloat16" and device == "npu":
        from jittor.backends.acl.kernels._soc import supports_bfloat16
        if not supports_bfloat16():
            pytest.skip("SoC lacks bfloat16")
    data = np.arange(48, dtype='f').reshape(6, 8)
    idx = np.array([[2, 1, 2], [3, 1, 4]], dtype=width)
    weight = torch.tensor(data, device=device, dtype=getattr(torch, dtype), requires_grad=True)
    ids = torch.tensor(idx, device=device)
    if device == "npu":
        # Advanced embedding semantics must stay with their existing owners.
        from jittor.backends.acl.kernels.tensor import embedding_acl
        for options in ({"max_norm": 1.0}, {"sparse": True}, {"scale_grad_by_freq": True}):
            assert embedding_acl(ids, weight, **options) is None
    seen = []
    handle = weight.register_hook(lambda g: seen.append(g))
    try:
        y = F.embedding(ids, weight, padding_idx=pad)
        upstream = np.arange(y.numel(), dtype='f').reshape(tuple(y.shape)) % 7
        y.backward(torch.tensor(upstream, dtype=weight.dtype, device=device))
    finally:
        handle.remove()
    expected = np.zeros_like(data)
    np.add.at(expected, idx, upstream)
    if pad is not None:
        expected[pad] = 0
    assert len(seen) == 1
    np.testing.assert_array_equal(host(y.float(), device), data[idx])
    np.testing.assert_array_equal(host(weight.grad.float(), device), expected)
    np.testing.assert_array_equal(host(seen[0].float(), device), expected)


@pytest.mark.parametrize("ignore", [-100, 1, 32])
def test_cross_entropy_mask_and_gradient(device, ignore):
    data = np.random.default_rng(31).normal(size=(5, 32)).astype('f')
    labels = np.array([0, ignore, 3, 10, 31], dtype=np.int64)
    x = torch.tensor(data, device=device, requires_grad=True)
    t = torch.tensor(labels, device=device)
    # Exercise the per-row path even for small inputs.
    loss = jt.nn.cross_entropy_loss(x, t, ignore_index=ignore, reduction="mean")
    loss.backward()
    probs = np.exp(data - data.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    valid = np.where(labels != ignore)[0]
    expected = -np.log(probs[valid, labels[valid]]).mean()
    probs[valid, labels[valid]] -= 1
    probs[labels == ignore] = 0
    np.testing.assert_allclose(host(loss, device), expected, atol=2e-6)
    np.testing.assert_allclose(host(x.grad, device), probs / len(valid), atol=2e-6)


def test_transfer_strides_and_independent_storage(device):
    with torch.no_grad():
        for n in (16, 65536):
            data = np.arange(n, dtype='f').reshape(-1, 4)
            x = torch.tensor(data, device="cpu")
            jt.sync_all(True)
            d = x.to(device)
            back = d.to("cpu")
            if device == "npu":
                assert d.is_finished and back.is_finished
            assert back.device.type == "cpu"
            assert d.device.type == device
            np.testing.assert_array_equal(back.numpy(), data)
            np.testing.assert_array_equal(d[:, ::2].to("cpu").numpy(), data[:, ::2])
            if device == "npu":
                back.fill_(0)
                np.testing.assert_array_equal(host(d, device), data)
                np.testing.assert_array_equal(x.numpy(), data)


def test_dispatch_mode_sees_selection_after_eager_warmup(device):
    from torch.utils._python_dispatch import TorchDispatchMode

    events = []

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            events.append(func)
            return func(*args, **(kwargs or {}))

    x = torch.tensor(np.arange(24, dtype='f').reshape(2, 3, 4), device=device)
    with torch.no_grad():
        torch.topk(x, 2)
        torch.sort(x)
        index = torch.tensor([[0, 1], [1, 0]], device=device, dtype=torch.int64)
        with Recorder():
            selected = x[:, :, 1]
            torch.gather(selected, 1, index)
            torch.ops.aten.topk.default(x, 2)
            torch.ops.aten.sort.default(x)
        assert torch.ops.aten.select.int in events
        assert torch.ops.aten.gather.default in events
        assert torch.ops.aten.topk.default in events
        assert torch.ops.aten.sort.default in events
        np.testing.assert_array_equal(host(selected, device), host(x, device)[:, :, 1])


def _assert_order_pair(result, return_type, pair):
    assert isinstance(result, return_type)
    assert result.values is pair[0]
    assert result.indices is pair[1]


def test_order_torch_function_returns_override_verbatim(device):
    x = torch.tensor([3., 1.], device=device)
    pair = (x, torch.zeros_like(x, dtype=torch.int64))

    class Override(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return pair

    sub = x.as_subclass(Override)
    assert torch.sort(sub) is pair
    assert torch.topk(sub, 2) is pair


def test_public_dispatch_replacements(device):
    from torch.utils._python_dispatch import TorchDispatchMode

    x = torch.tensor([[2., 1., 3.]], device=device)
    cpu = torch.tensor([[3., 1., 2.]], device="cpu")
    pair = (torch.zeros_like(x), torch.zeros_like(x, dtype=torch.int64))
    events = []
    aten = torch.ops.aten

    class Replace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            events.append(func)
            if func is aten._to_copy.default:
                return cpu if kwargs["device"].type == "cpu" else x
            return pair

    with torch.no_grad():
        jt.sync_all(True)
        torch.sort(x)
        torch.topk(x, 3)
        with Replace():
            _assert_order_pair(torch.sort(x), torch.return_types.sort, pair)
            _assert_order_pair(x.sort(descending=True), torch.return_types.sort, pair)
            _assert_order_pair(torch.topk(x, 3), torch.return_types.topk, pair)
            _assert_order_pair(x.topk(3, largest=False), torch.return_types.topk, pair)
            if device == "npu":
                assert x.to("cpu") is cpu
                assert cpu.to("npu") is x
            else:
                assert x.to("cpu", copy=True) is cpu
    assert events == [aten.sort.default, aten.sort.default, aten.topk.default,
                      aten.topk.default] + [aten._to_copy.default] * (2 if device == "npu" else 1)


def test_subclass_replacements(device):
    events = []
    x = torch.tensor([3., 2., 1.], device=device)
    pair = (x, torch.zeros_like(x, dtype=torch.int64))

    class Intercept(torch.Tensor):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            events.append(func)
            return x if func is torch.ops.aten._to_copy.default else pair

    with torch.no_grad():
        sub = x.as_subclass(Intercept)
        _assert_order_pair(torch.sort(sub), torch.return_types.sort, pair)
        _assert_order_pair(sub.topk(3), torch.return_types.topk, pair)
        assert sub.to("cpu", copy=True) is x
    assert events == [torch.ops.aten.sort.default, torch.ops.aten.topk.default,
                      torch.ops.aten._to_copy.default]


def test_order_unaligned_detached_slice_after_warmup(device):
    with torch.no_grad():
        data = np.random.default_rng(10).permutation(97).astype('f')
        base = torch.tensor(data, device=device)
        jt.sync_all(True)
        aligned = base[:96].reshape(4, 24)
        offset = base[1:].detach().reshape(4, 24)
        jt.sync_all(True)
        assert offset.is_contiguous()
        if device == "npu":
            assert offset.data_ptr() % 32 == 4
        for x, a in ((aligned, data[:-1]), (offset, data[1:]), (aligned, data[:-1])):
            rows = a.reshape(4, 24)
            for (v, i), expected in (
                (torch.sort(x), np.argsort(rows)),
                (torch.topk(x, 7), np.argsort(-rows)[:, :7]),
            ):
                np.testing.assert_array_equal(host(i, device), expected)
                np.testing.assert_array_equal(host(v, device), np.take_along_axis(rows, expected, 1))


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("axis", [0, 1])
def test_gather_and_order_gradient_on_strides(device, dtype, axis):
    values = np.random.default_rng(12).permutation(24).astype("f").reshape(4, 6)
    x = torch.tensor(values, dtype=getattr(torch, dtype), device=device, requires_grad=True)
    idx = np.array([[0, 0, 2], [1, 1, 1], [3, 2, 3], [0, 1, 0],
                    [0, 2, 1], [3, 2, 1]], dtype=np.int64)
    t = x.transpose(0, 1)
    chosen = torch.gather(t, 1, torch.tensor(idx, device=device))
    top = torch.topk(t, 2, dim=axis).values
    ordered = torch.sort(t, dim=axis).values
    grad = np.arange(1, 25, dtype='f').reshape(6, 4)
    top_grad = np.arange(1, top.numel() + 1, dtype='f').reshape(tuple(top.shape))
    loss = (chosen.sum() + (top * torch.tensor(top_grad, dtype=x.dtype, device=device)).sum()
            + (ordered * torch.tensor(grad, dtype=x.dtype, device=device)).sum())
    loss.backward()
    inverse = np.argsort(np.argsort(values.T, axis=axis), axis=axis)
    expected = np.take_along_axis(grad, inverse, axis=axis)
    top_indices = np.take(np.argsort(-values.T, axis=axis), [0, 1], axis=axis)
    top_dx = np.zeros_like(expected)
    np.put_along_axis(top_dx, top_indices, top_grad, axis=axis)
    expected += top_dx
    np.add.at(expected, (np.arange(6)[:, None], idx), 1)
    np.testing.assert_array_equal(host(x.grad.float(), device), expected.T)


def test_empty_and_nonfinite_order(device):
    with torch.no_grad():
        single = torch.tensor([[3.0], [-1.0]], device=device)
        jt.sync_all(True)
        for values, indices in (torch.sort(single), torch.topk(single, 1)):
            np.testing.assert_array_equal(host(values, device), [[3.0], [-1.0]])
            np.testing.assert_array_equal(host(indices, device), [[0], [0]])
        empty = torch.empty((0, 6), dtype=torch.float32, device=device)
        assert tuple(torch.sort(empty).values.shape) == (0, 6)
        assert tuple(torch.topk(empty, 2).indices.shape) == (0, 2)
        data = np.array([[np.inf, -np.inf, np.nan, -1, 4, 7]], dtype="f")
        x = torch.tensor(data, device=device)
        jt.sync_all(True)
        for _ in range(2):
            v, i = torch.sort(x, stable=True)
            np.testing.assert_array_equal(host(i, device), [[1, 3, 4, 5, 0, 2]])
            np.testing.assert_array_equal(host(v, device), [[-np.inf, -1, 4, 7, np.inf, np.nan]])
            v, i = torch.sort(x, descending=True, stable=True)
            np.testing.assert_array_equal(host(i, device), [[2, 0, 5, 4, 3, 1]])
            np.testing.assert_array_equal(host(v, device), [[np.nan, np.inf, 7, 4, -1, -np.inf]])


def test_transfer_keeps_gradients_and_cpu_source(device):
    data = np.arange(12, dtype="f").reshape(3, 4)
    x = torch.tensor(data, device="cpu", requires_grad=True)
    y = x.to(device)
    z = (y * 3).to("cpu")
    z.sum().backward()
    np.testing.assert_array_equal(host(x.grad, "cpu"), np.full_like(data, 3))
    np.testing.assert_array_equal(host(x, "cpu"), data)


def test_smoothed_cross_entropy(device):
    logits = np.arange(24, dtype="f").reshape(3, 8) / 8
    x = torch.tensor(logits, device=device, requires_grad=True)
    t = torch.tensor([2, -100, 6], dtype=torch.int64, device=device)
    loss = F.cross_entropy(x, t, label_smoothing=0.2)
    loss.backward()
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    q = np.full_like(logits, 0.2 / 8)
    q[[0, 2], [2, 6]] += 0.8
    q[1] = 0
    expected = (probabilities - q) / 2
    expected[1] = 0
    np.testing.assert_allclose(host(x.grad, device), expected, atol=1e-6)
    np.testing.assert_allclose(host(loss, device), -(q * np.log(probabilities)).sum() / 2, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("training", [False, True])
def test_embedding_invalid_indices(device, dtype, training):
    if device != "npu":
        pytest.skip("ACL validation requires NPU")
    for rows, invalid in ((4, -1), (4, 4), (0, 0)):
        weight = torch.ones((rows, 8), device=device, requires_grad=training)
        ids = torch.tensor([invalid], device=device, dtype=dtype)
        with pytest.raises((RuntimeError, IndexError), match="index out of range"):
            y = F.embedding(ids, weight)
            if training:
                y.sum().backward()
            y.sync()


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_embedding_rechecks_mutated_indices_and_backward(device, dtype):
    if device != "npu":
        pytest.skip("ACL validation requires NPU")
    from jittor.backends.acl.kernels.ops.embedding_op import acl_emit, _embedding_bwd_program

    with torch.no_grad():
        weight = torch.ones((5, 8), device=device)
        ids = torch.tensor([1, 2, 3], dtype=dtype, device=device)
        F.embedding(ids, weight).sync()
        ids.detach().fill_(5)
        jt.sync_all(True)
        with pytest.raises(RuntimeError, match="index out of range"):
            F.embedding(ids, weight).sync()
        grad = torch.ones((3, 8), device=device)
        with pytest.raises(RuntimeError, match="index out of range"):
            acl_emit(_embedding_bwd_program(5, -1, False),
                     [grad, ids], [grad.dtype], [(5, 8)])[0].sync()


@pytest.mark.parametrize("trainable", [False, True])
def test_embedding_public_mode_and_redispatch(device, trainable):
    from torch.utils._python_dispatch import TorchDispatchMode

    module = torch.nn.Embedding(5, 4, padding_idx=2).to(device)
    module.weight.requires_grad_(trainable)
    ids = torch.tensor([1, 2, 1], device=device, dtype=torch.int64)
    replacement = torch.zeros((3, 4), device=device)
    events = []

    class Mode(TorchDispatchMode):
        def __init__(self, forward):
            super().__init__()
            self.forward = forward

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func is torch.ops.aten.embedding.default
            assert args[0] is module.weight and args[1] is ids
            events.append(args[2:])
            return func(*args, **(kwargs or {})) if self.forward else replacement

    with Mode(False):
        assert F.embedding(ids, module.weight) is replacement
        assert F.embedding(ids, module.weight, 3, None, 2., True, True) is replacement
        assert module(ids) is replacement
    assert events == [(), (3, True, True), (2,)]
    with Mode(True):
        actual = module(ids)
    assert len(events) == 4
    np.testing.assert_array_equal(host(actual, device), host(module(ids), device))
    if trainable:
        actual.sum().backward()
        expected = np.zeros((5, 4), dtype="f")
        expected[1] = 2
        np.testing.assert_array_equal(host(module.weight.grad, device), expected)


@pytest.mark.parametrize("module_call", [False, True])
def test_embedding_renorm_redispatch(device, module_call):
    from torch.utils._python_dispatch import TorchDispatchMode

    aten = torch.ops.aten
    events = []

    class Forward(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            events.append(func)
            if func is aten.embedding_renorm_.default:
                assert not args[0].requires_grad
                assert args[1] is ids and args[2:] == (2., 1.)
            if func is aten.embedding.default:
                assert args[0] is weight and args[2] == 1
            return func(*args, **(kwargs or {}))

    ids = torch.tensor([0, 0], dtype=torch.int64, device=device)
    weight = torch.tensor([[3., 4.], [5., 6.]], device=device, requires_grad=True)
    if module_call:
        module = torch.nn.Embedding(2, 2, padding_idx=-1, max_norm=2., norm_type=1.,
                                    _weight=weight)
        weight = module.weight
    alias = weight.detach()
    version = weight._version
    with Forward():
        result = module(ids) if module_call else F.embedding(ids, weight, -1, 2., 1.)
    assert events == [aten.detach.default, aten.embedding_renorm_.default, aten.embedding.default]
    assert alias._version == weight._version == version + 1
    row = [6 / 7, 8 / 7]
    np.testing.assert_allclose(host(alias, device), [row, [5., 6.]], atol=1e-6)
    np.testing.assert_allclose(host(result, device), [row, row], atol=1e-6)
    result.sum().backward()
    np.testing.assert_array_equal(host(weight.grad, device), [[2., 2.], [0., 0.]])

    events.clear()
    for invalid in (-3, 2):
        if module_call:
            with pytest.raises(AssertionError, match="Padding_idx must be within num_embeddings"):
                torch.nn.Embedding(2, 2, padding_idx=invalid, _weight=weight)
        with Forward(), pytest.raises(AssertionError, match="Padding_idx must be within num_embeddings"):
            if module_call:
                module.padding_idx = invalid
                module(ids)
            else:
                F.embedding(ids, weight, invalid, 2., 1.)
    assert not events
    assert weight._version == version + 1


def test_to_memory_format_redispatch(device):
    from torch.utils._python_dispatch import TorchDispatchMode

    events = []

    class Forward(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            events.append(func)
            return func(*args, **(kwargs or {}))

    x = torch.tensor(np.arange(120, dtype="f").reshape(2, 3, 4, 5), device=device)
    transposed = x.transpose(0, 1)
    nhwc = x.reshape(2, 4, 5, 3).permute(0, 3, 1, 2)
    ndhwc = torch.ones((2, 4, 5, 6, 3), device=device).permute(0, 4, 1, 2, 3)
    with Forward():
        assert x.to(memory_format=torch.contiguous_format) is x
        assert transposed.to(memory_format=torch.preserve_format) is transposed
        assert nhwc.to(memory_format=torch.channels_last) is nhwc
        assert ndhwc.to(memory_format=torch.channels_last_3d) is ndhwc
    assert not events
    for source, fmt, copy in ((nhwc, torch.contiguous_format, False),
                              (x, torch.channels_last, False),
                              (x, torch.contiguous_format, True),
                              (nhwc, torch.channels_last, True),
                              (ndhwc, torch.channels_last_3d, True)):
        events.clear()
        with Forward():
            result = source.to(memory_format=fmt, copy=copy)
        assert events == [torch.ops.aten._to_copy.default]
        assert result is not source and result.is_contiguous(memory_format=fmt)
        np.testing.assert_array_equal(host(result, device), host(source, device))


def test_to_positional_mode_and_redispatch(device):
    from torch.utils._python_dispatch import TorchDispatchMode

    x = torch.tensor([2., 4.], device="cpu")
    replacement = torch.zeros_like(x)
    options = []

    class Mode(TorchDispatchMode):
        forward = False

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func is torch.ops.aten._to_copy.default
            options.append(dict(kwargs or {}))
            return func(*args, **(kwargs or {})) if self.forward else replacement

    with Mode():
        assert x.to(1) is replacement
        assert x.to(1, torch.float16) is replacement
        assert x.to(torch.float16, True) is replacement
        assert x.to(torch.float32, False, True) is replacement
        assert x.to("cpu", torch.float32, True, True) is replacement
        assert x.to(torch.float32, True) is x
    assert options == [
        {"dtype": x.dtype, "layout": torch.strided, "device": torch.device(1)},
        {"device": torch.device(1), "dtype": torch.float16},
        {"dtype": torch.float16, "non_blocking": True},
        {"dtype": torch.float32},
        {"device": torch.device("cpu"), "dtype": torch.float32, "non_blocking": True},
    ]
    assert x.to(torch.float32, False, True) is not x
    mode = Mode()
    mode.forward = True
    options.clear()
    with mode:
        cast = x.to(torch.float16, True)
        copied = x.to(x, False, True)
        if device == "npu":
            current = torch.npu.current_device()
            moved = x.to(current, torch.float16, True, False)
            assert moved.to("npu") is moved
            assert moved.to(torch.device("npu")) is moved
    assert len(options) == (3 if device == "npu" else 2)
    assert cast.dtype == torch.float16 and copied is not x
    np.testing.assert_array_equal(host(cast, "cpu"), [2., 4.])
    np.testing.assert_array_equal(host(copied, "cpu"), [2., 4.])
    if device == "npu":
        assert options[-1]["device"] == torch.device("npu", current)
        assert options[-1]["non_blocking"] is True
        assert moved.dtype == torch.float16
        np.testing.assert_array_equal(host(moved, device), [2., 4.])


def _lookup_leaves(device):
    if device != "npu":
        pytest.skip("ACL replay validation requires an NPU")
    x = torch.tensor([0, 1], dtype=torch.int32, device=device)
    w = torch.tensor(np.arange(32, dtype="f").reshape(4, 8), device=device)
    x.sync(True, False)
    w.sync(True, False)
    return x, w


@pytest.mark.parametrize("keep", [1, 2])
def test_embedding_kept_computed_indices(device, keep):
    x, w = _lookup_leaves(device)
    with torch.no_grad(), jt.flag_scope(keep_graph=keep):
        ids = x + 1
        y = F.embedding(ids, w)
        try:
            y.sync(True, False)
            x._write_inplace(np.array([0, 3], dtype=np.int32))
            with pytest.raises(RuntimeError, match="embedding index out of range"):
                y.sync(True, False)
        finally:
            y._release_kept()


def _warm_embedding_graph(run, *inputs):
    for _ in range(5):
        output = run(*inputs)
        output.sync(True, False)
    assert run._cuda_graph, run._graph_refused
    assert run.stats["graph"] > 0
    return output


@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_embedding_executor_replay_revalidates(device, width):
    _, w = _lookup_leaves(device)
    x = torch.tensor(np.array([0, 1], dtype=width), device=device)

    class Lookup(jt.nn.Module):
        def execute(self, leaf, weight):
            return F.embedding(leaf + 1, weight)

    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        run = jt.graph_replay(Lookup())
        try:
            _warm_embedding_graph(run, x, w)
            handle = run._cuda_graph
            hits = run.stats["graph"]
            x._write_inplace(np.array([0, 3], dtype=width))
            with pytest.raises(RuntimeError, match="embedding index out of range"):
                run(x, w).sync(True, False)
            x._write_inplace(np.array([1, 2], dtype=width))
            np.testing.assert_array_equal(host(run(x, w), device),
                                          np.arange(16, 32, dtype="f").reshape(2, 8))
            assert run._cuda_graph == handle and run.stats["graph"] == hits + 2
        finally:
            run.invalidate()
            jt.sync_all(True)
            gc.collect()


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("count", [1, 7, 128, 1025])
@pytest.mark.parametrize("multiple", [False, True])
def test_embedding_graph_bounds_and_recovery(device, width, count, multiple):
    if device != "npu":
        pytest.skip("ACL graph replay requires an NPU")

    class Lookup(jt.nn.Module):
        def execute(self, *args):
            result = F.embedding(args[0], args[1])
            if multiple:
                result = result + F.embedding(args[2], args[3]) + F.embedding(args[4], args[5])
            return result

    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        inputs = []
        expected = np.zeros((count, 8), dtype="f")
        for i in range(3 if multiple else 1):
            data = np.arange((4 + i) * 8, dtype="f").reshape(-1, 8) + i
            ids = (np.arange(count, dtype=width) + i) % (4 + i)
            expected += data[ids]
            inputs.extend([torch.tensor(ids, device=device), torch.tensor(data, device=device)])
        # Pre-materialize both sources. Only device-to-device copies between
        # launches, since a host write can itself synchronize the ACL stream.
        good = torch.tensor(ids, device=device)
        bad_ids = ids.copy()
        bad_ids[-1] = np.iinfo(width).max if multiple else -1
        bad = torch.tensor(bad_ids, device=device)
        jt.sync_all(True)
        run = jt.graph_replay(Lookup())
        try:
            output = _warm_embedding_graph(run, *inputs)
            np.testing.assert_array_equal(host(output, device), expected)
            handle = run._cuda_graph
            hits = run.stats["graph"]
            for source in (good, bad, good, good, good):
                inputs[-2]._copy_into(source)
                output = run(*inputs)
            assert run.stats["graph"] == hits + 5
            with pytest.raises(RuntimeError, match="embedding index out of range"):
                output.sync(True, False)
            np.testing.assert_array_equal(host(run(*inputs), device), expected)
            assert run._cuda_graph == handle and run.stats["graph"] == hits + 6
        finally:
            run.invalidate()
            jt.sync_all(True)
            gc.collect()


def test_embedding_capture_clamps_and_drains_on_release(device):
    x, w = _lookup_leaves(device)
    handle = None
    try:
        with torch.no_grad():
            F.embedding(x, w).sync(True, False)
            assert jt.core.graph_capture_begin()
            try:
                out = F.embedding(x, w)
                out.sync(False, False)
            finally:
                handle = jt.core.graph_capture_end()
            assert handle, jt.core.graph_capture_refusal()
            try:
                x._write_inplace(np.array([2, -1], dtype=np.int32))
                jt.core.graph_launch(handle)
                with pytest.raises(RuntimeError, match="embedding index out of range"):
                    jt.sync_all(True)
                np.testing.assert_array_equal(host(out, device),
                                              np.arange(32, dtype="f").reshape(4, 8)[[2, 0]])
                jt.core.graph_launch(handle)
            finally:
                jt.core.graph_release(handle)
                handle = None
            with pytest.raises(RuntimeError, match="embedding index out of range"):
                jt.sync_all(True)
            x._write_inplace(np.array([0, 1], dtype=np.int32))
            np.testing.assert_array_equal(host(F.embedding(x, w), device),
                                          np.arange(16, dtype="f").reshape(2, 8))
    finally:
        if handle:
            jt.core.graph_release(handle)
        jt.sync_all(True)
        gc.collect()


@pytest.mark.parametrize("dtype,bad", [
    (np.int32, np.iinfo(np.int32).min),
    (np.int32, np.iinfo(np.int32).max),
    (np.int64, np.iinfo(np.int64).min),
])
@pytest.mark.parametrize("count", [31, 32, 33])
def test_embedding_graph_boundary_indices(device, dtype, bad, count):
    if device != "npu":
        pytest.skip("ACL graph replay requires an NPU")
    x = torch.tensor(np.zeros(count, dtype=dtype), device=device)
    w = torch.tensor(np.arange(32, dtype="f").reshape(4, 8), device=device)
    run = jt.graph_replay(lambda ids, weight: F.embedding(ids, weight))
    try:
        _warm_embedding_graph(run, x, w)
        values = np.zeros(count, dtype=dtype)
        values[-1] = bad
        x._write_inplace(values)
        with pytest.raises(RuntimeError, match="embedding index out of range"):
            run(x, w).sync(True, False)
        x._write_inplace(np.ones(count, dtype=dtype))
        np.testing.assert_array_equal(host(run(x, w), device),
                                      np.tile(np.arange(8, 16, dtype="f"), (count, 1)))
    finally:
        run.invalidate()
        jt.sync_all(True)
        gc.collect()


def test_embedding_graph_noncontiguous_indices(device):
    if device != "npu":
        pytest.skip("ACL graph replay requires an NPU")
    base = torch.tensor(np.zeros((2, 66), dtype=np.int32), device=device)
    ids = base[:, ::2]
    w = torch.tensor(np.arange(32, dtype="f").reshape(4, 8), device=device)
    run = jt.graph_replay(lambda values, weight: F.embedding(values, weight))
    try:
        _warm_embedding_graph(run, ids, w)
        changed = np.zeros((2, 66), dtype=np.int32)
        changed[1, 64] = -1
        base._write_inplace(changed)
        with pytest.raises(RuntimeError, match="embedding index out of range"):
            run(ids, w).sync(True, False)
        changed[1, 64] = 1
        base._write_inplace(changed)
        expected = np.tile(np.arange(8, dtype="f"), (2, 33, 1))
        expected[1, 32] = np.arange(8, 16, dtype="f")
        np.testing.assert_array_equal(host(run(ids, w), device), expected)
    finally:
        run.invalidate()
        jt.sync_all(True)
        gc.collect()


def test_to_current_accelerator_resolves_implicit_index(device):
    if device != "npu" or torch.npu.device_count() < 2:
        pytest.skip("requires two visible NPUs")
    from torch.utils._python_dispatch import TorchDispatchMode

    x = torch.tensor([1., 2.], device="cpu")
    original = torch.npu.current_device()
    source = x.to(original)
    source.sync(True, False)
    events = []

    class Forward(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func is torch.ops.aten._to_copy.default
            events.append(kwargs["device"])
            return func(*args, **kwargs)

    target = 1 if original != 1 else 0
    try:
        torch.npu.set_device(target)
        with Forward():
            half = x.to(target, torch.float16)
            implicit = source.to("npu")
            assert half.to("npu") is half
        expected = torch.device("npu", target)
        assert events == [expected, expected]
        assert implicit.device == half.device == expected
        assert half.dtype == torch.float16
        np.testing.assert_array_equal(host(implicit, device), [1., 2.])
        np.testing.assert_array_equal(host(half, device), [1., 2.])
    finally:
        torch.npu.set_device(original)
