"""PyTorch 2.11 Python override and ATen redispatch contracts (#19552–#19556)."""
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode


aten = torch.ops.aten


class Override(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return func, tuple(types), args, kwargs or {}


class Record(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.events = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.events.append((func, args, kwargs))
        return func(*args, **kwargs)


def test_to_overloads_and_errors():
    x = torch.zeros(2, 3)
    ref = torch.zeros_like(x)
    sub = x.as_subclass(Override)
    for target in ("cpu", torch.float16):
        assert sub.to(target, copy=True) == (
            torch.Tensor.to, (Override,), (sub, target), {"copy": True})
    assert x.to(ref) is x
    assert x.to(tensor=ref) is x
    assert x.to(ref, False, True) is not x
    for args, kwargs, got in [
        ((), {"other": ref}, "other=Tensor, "),
        ((), {"other": ref, "copy": True}, "copy=bool, other=Tensor, "),
        ((torch.float32, "cpu"), {}, "torch.dtype, str"),
        (("cpu",), {"copy": 1}, "str, copy=int"),
        ((torch.float32,), {"unknown": True}, "torch.dtype, unknown=bool"),
        ((), {"device": 1.0}, "device=float, "),
        (("cpu",), {"non_blocking": 1}, "str, non_blocking=int"),
    ]:
        with pytest.raises(TypeError) as error:
            x.to(*args, **kwargs)
        lines = str(error.value).splitlines()
        assert lines[0] == (
            f"to() received an invalid combination of arguments - got ({got}), but expected one of:")
        assert len(lines) == 4
        for line, first in zip(lines[1:], ("torch.device device", "torch.dtype dtype", "Tensor tensor")):
            assert line.startswith(" * (" + first)
            assert line.endswith("bool copy = False, *, torch.memory_format memory_format = None)")


def test_to_copy_options():
    x = torch.zeros(2, 3, 4, 5)
    base = dict(dtype=x.dtype, layout=torch.strided, device=x.device)
    with Record() as mode:
        assert x.to("cpu") is x
        assert x.to(torch.float32) is x
        x.to(torch.float16)
        x.to("cpu", copy=True)
        x.to(copy=True, non_blocking=True)
        x.to("cpu", torch.float32, copy=True)
        x.to(x, False, True)
        y = x.to(memory_format=torch.channels_last)
        x.to(torch.float16, memory_format=torch.channels_last)
    assert y.is_contiguous(memory_format=torch.channels_last)
    assert mode.events == [(aten._to_copy.default, (x,), kw) for kw in [
        dict(dtype=torch.float16), base, dict(base, non_blocking=True),
        dict(dtype=x.dtype, device=x.device), dict(dtype=x.dtype, device=x.device),
        dict(base, memory_format=torch.channels_last),
        dict(dtype=torch.float16, memory_format=torch.channels_last),
    ]]
    assert isinstance(torch.channels_last, torch.memory_format)
    assert mode.events[-1][2]["memory_format"] is torch.channels_last


def test_embedding_function_participants_and_binding():
    ids, w = torch.tensor([0, 1, 2]), torch.ones(5, 4)
    sub = ids.as_subclass(Override)
    w_sub = w.as_subclass(Override)
    defaults = dict(padding_idx=None, max_norm=None, norm_type=2.0,
                    scale_grad_by_freq=False, sparse=False)
    for x, weight, extra, kw in [
        (sub, w, (), {}), (ids, w_sub, (), {}), (sub, w, (), {"padding_idx": 0}),
        (sub, w, (), {"max_norm": 2.0}), (sub, w, (0, 2., 1., True, True), {}),
    ]:
        expected = dict(defaults, **kw)
        expected.update(zip(defaults, extra))
        assert F.embedding(x, weight, *extra, **kw) == (
            F.embedding, (Override, torch.Tensor), (x, weight), expected)
    module = nn.Embedding(5, 4)
    assert module(sub) == (F.embedding, (Override,), (sub, module.weight), defaults)


def test_embedding_dispatch_and_max_norm():
    ids, w = torch.tensor([0, 1, 2]), torch.full((5, 4), 2.)
    with Record() as mode:
        F.embedding(ids, w)
        F.embedding(ids, w, padding_idx=0)
        F.embedding(ids, w, scale_grad_by_freq=True)
        F.embedding(ids, w, sparse=True)
        result = F.embedding(ids, w, max_norm=2.)
    assert mode.events[:4] == [(aten.embedding.default, (w, ids) + tail, {})
                               for tail in [(), (0,), (-1, True), (-1, False, True)]]
    assert [op for op, _, _ in mode.events[4:]] == [
        aten.detach.default, aten.embedding_renorm_.default, aten.embedding.default]
    assert mode.events[5][1][1:] == (ids, 2., 2.)
    assert mode.events[6][1] == (w, ids)
    torch.testing.assert_close(result, torch.ones(3, 4))
    torch.testing.assert_close(w[3], torch.full((4,), 2.))


def test_embedding_public_and_renorm_errors():
    ids, w = torch.tensor([0, 1, 2]), torch.ones(5, 4)
    assert not hasattr(torch._C._nn, "embedding_renorm_")
    sub = w.as_subclass(Override)
    assert torch.embedding(sub, ids, 0, sparse=True) == (
        torch.embedding, (Override,), (sub, ids, 0), {"sparse": True})
    assert torch.embedding_renorm_(sub, ids, 2., 2.) == (
        torch.embedding_renorm_, (Override,), (sub, ids, 2., 2.), {})
    with Record() as mode:
        assert torch.embedding_renorm_(w, ids, 2., 2.) is w
        output = torch.embedding(w, ids)
    assert mode.events == [(aten.embedding_renorm_.default, (w, ids, 2., 2.), {}),
                           (aten.embedding.default, (w, ids), {})]
    torch.testing.assert_close(output, w[ids])
    op = aten.embedding_renorm_.default
    assert op(w, torch.tensor([], dtype=torch.int64), 2., 2.) is w
    with pytest.raises(RuntimeError, match="Expected 2-dimensional tensor, but got 1-dimensional"):
        op(torch.ones(5), ids, 2., 2.)
    with pytest.raises(RuntimeError, match="Long, Int; but got torch.FloatTensor instead"):
        op(w, torch.tensor([0., 1.]), 2., 2.)
    with pytest.raises(IndexError, match=r"select\(\): index 5 out of range for tensor of size \[5, 4\] at dimension 0"):
        op(w, torch.tensor([5]), 2., 2.)
    with pytest.raises(RuntimeError, match=r"argument 'max_norm'.*'str'.\nPosition: 2"):
        op(w, ids, "x", 2.)


def test_padding_idx_type_range_and_mutation():
    ids, w = torch.tensor([0, 1, 2]), torch.ones(5, 4)
    for value in (1., True, float("nan"), torch.tensor(1.0)):
        with pytest.raises(TypeError, match=r"'padding_idx' \(position 3\) must be int, not " + type(value).__name__):
            F.embedding(ids, w, padding_idx=value)
    for value in ("1", "abc"):
        with pytest.raises(TypeError, match="'>' not supported"):
            F.embedding(ids, w, padding_idx=value)
    with pytest.raises(AssertionError, match="Padding_idx must be within num_embeddings"):
        F.embedding(ids, w, padding_idx=2 ** 70)
    for value in (torch.tensor(1), -1):
        torch.testing.assert_close(F.embedding(ids, w, padding_idx=value), w[ids])
    with pytest.raises(IndexError, match="got float"):
        nn.Embedding(5, 4, 1.)
    with pytest.raises(IndexError, match="tensors used as indices"):
        nn.Embedding(5, 4, torch.tensor(1.))
    with pytest.raises(TypeError, match="'>' not supported"):
        nn.Embedding(5, 4, "1")
    module = nn.Embedding(5, 4, True)
    assert module.padding_idx is True
    with pytest.raises(TypeError, match="must be int, not bool"):
        module(ids)
    index = torch.tensor(1)
    module = nn.Embedding(5, 4, index)
    assert module.padding_idx is index
    assert list(module.state_dict()) == ["weight"]
    torch.testing.assert_close(module(ids)[1], torch.zeros(4))
    for value, error in [(5, AssertionError), (-6, AssertionError), (True, TypeError), ("x", TypeError)]:
        module.padding_idx = value
        with pytest.raises(error):
            module(ids)
    module.padding_idx = -1
    torch.testing.assert_close(module(ids), module.weight[ids])


def test_embedding_padding_init_and_invalid_factory_dtype():
    with Record() as mode:
        with pytest.raises(TypeError):
            torch.randn(3, dtype="float32")
        module = nn.Embedding(5, 4, padding_idx=1)
    assert [event[0] for event in mode.events] == [
        aten.empty.memory_format, aten.normal_.default, aten.select.int, aten.fill_.Scalar]
    assert mode.events[2][1] == (module.weight, 0, 1)
    assert mode.events[3][1][1] == 0
    assert module.weight[1].tolist() == [0.] * 4


def test_initializers_redispatch_in_place():
    x = torch.zeros(2, 3)
    with Record() as mode:
        torch.randn((2, 3), dtype=torch.float32)
        assert nn.init.zeros_(x) is x
        assert nn.init.ones_(x) is x
        assert nn.init.normal_(x) is x
        assert nn.init.uniform_(x, -1., 1.) is x
        assert nn.init.constant_(x, 4.) is x
    assert mode.events == [
        (aten.randn.default, ([2, 3],), dict(dtype=torch.float32, device=x.device, pin_memory=False)),
        (aten.zero_.default, (x,), {}),
        (aten.fill_.Scalar, (x, 1.), {}),
        (aten.normal_.default, (x,), {}),
        (aten.uniform_.default, (x, -1.), {}),
        (aten.fill_.Scalar, (x, 4.), {}),
    ]
    assert mode.events[0][2]["dtype"] is torch.float32
    torch.testing.assert_close(x, torch.full((2, 3), 4.))


@pytest.mark.parametrize("dtype", [None, torch.float64])
@pytest.mark.parametrize("cls,shape", [(nn.Linear, [3, 4]), (nn.Conv2d, [3, 2, 3, 3]),
                                       (nn.Embedding, [5, 4])])
def test_module_construction(cls, shape, dtype):
    ids = torch.tensor([0, 1, 2])
    options = dict(device=ids.device, pin_memory=False)
    if dtype is not None:
        options["dtype"] = dtype
    with Record() as mode:
        if cls is nn.Embedding:
            module = cls(5, 4, dtype=dtype)
            result = module(ids)
        elif cls is nn.Linear:
            module = cls(4, 3, dtype=dtype)
        else:
            module = cls(2, 3, 3, dtype=dtype)
    assert module.weight.dtype == (dtype or torch.get_default_dtype())
    assert mode.events[0] == (aten.empty.memory_format, (shape,), options)
    if cls is nn.Embedding:
        assert mode.events[1:] == [(aten.normal_.default, (module.weight,), {}),
                                   (aten.embedding.default, (module.weight, ids), {})]
        torch.testing.assert_close(result, module.weight[ids])
    else:
        assert mode.events[1] == (aten.empty.memory_format, ([3],), options)
        assert len(mode.events) == 4
        bound = 1. / math.sqrt(math.prod(shape[1:]))
        for event, param in zip(mode.events[2:], (module.weight, module.bias)):
            op, args, kwargs = event
            assert op is aten.uniform_.default and not kwargs
            assert args[0] is param and isinstance(param, nn.Parameter)
            assert args[1:] == pytest.approx((-bound, bound))


def test_ordering_preserves_python_calls():
    sub = torch.ones(2, 3).as_subclass(Override)
    v, i = torch.zeros(2, 3), torch.zeros(2, 3, dtype=torch.int64)
    for op, args, kw in [
        (torch.sort, (), {}), (torch.sort, (), dict(descending=True)),
        (torch.sort, (), dict(dim=0, descending=True)), (torch.sort, (), dict(stable=True)),
        (torch.sort, (), dict(out=(v, i))), (torch.sort, (), dict(stable=True, out=(v, i))),
        (torch.sort, (1, True), {}), (torch.topk, (2,), {}),
        (torch.topk, (2,), dict(largest=False)),
        (torch.topk, (2,), dict(out=(v[:, :2], i[:, :2]))),
        (torch.topk, (2, 1, False, False), {}), (torch.argsort, (), {}),
        (torch.median, (), dict(dim=0)), (torch.nanmedian, (), dict(dim=0)),
    ]:
        assert op(sub, *args, **kw) == (op, (Override,), (sub,) + args, kw)
    for name in ("sort", "topk", "argsort", "median", "nanmedian"):
        args = (2,) if name == "topk" else ()
        method = getattr(torch.Tensor, name)
        assert method is not getattr(torch, name)
        assert getattr(sub, name)(*args) == (method, (Override,), (sub,) + args, {})


def test_ordering_aten_calls_and_outputs():
    x = torch.tensor([[3., 1., 2.], [0., 5., 4.]])
    v, i = torch.zeros_like(x), torch.zeros_like(x, dtype=torch.int64)
    pair = dict(values=v, indices=i)
    top = (v[:, :2].clone(), i[:, :2].clone())
    with Record() as mode:
        torch.sort(x)
        torch.sort(x, descending=True)
        torch.sort(x, stable=True)
        torch.sort(x, out=(v, i))
        torch.sort(x, stable=True, out=(v, i))
        torch.sort(x, dim=0, descending=True, out=(v, i))
        x.sort()
        torch.topk(x, 2)
        torch.topk(x, 2, largest=False)
        torch.topk(x, 2, out=top)
        torch.topk(x, 2, 1, False, False)
        x.topk(2)
        idx = torch.argsort(x)
        median = torch.median(x, dim=0)
        nanmedian = torch.nanmedian(x, dim=0)
    assert mode.events == [
        (aten.sort.default, (x,), {}),
        (aten.sort.default, (x, -1, True), {}),
        (aten.sort.stable, (x,), dict(stable=True)),
        (aten.sort.values, (x,), pair),
        (aten.sort.values_stable, (x,), dict(stable=True, **pair)),
        (aten.sort.values, (x, 0, True), pair),
        (aten.sort.default, (x,), {}),
        (aten.topk.default, (x, 2), {}),
        (aten.topk.default, (x, 2, -1, False), {}),
        (aten.topk.values, (x, 2), dict(values=top[0], indices=top[1])),
        (aten.topk.default, (x, 2, 1, False, False), {}),
        (aten.topk.default, (x, 2), {}),
        (aten.sort.default, (x,), {}),
        (aten.median.dim, (x, 0), {}),
        (aten.nanmedian.dim, (x, 0), {}),
    ]
    assert idx.tolist() == [[1, 2, 0], [0, 2, 1]]
    assert top[0].tolist() == [[3., 2.], [5., 4.]]
    for result in (median, nanmedian):
        assert result.values.tolist() == [0., 1., 2.]
        assert result.indices.tolist() == [1, 0, 0]


def test_ordering_mode_replacements():
    x = torch.tensor([3., 1., 2.])
    values, indices = torch.tensor(9.), torch.tensor(1)

    class Replace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (aten.median.default, aten.nanmedian.default):
                return values
            return values, indices

    with Replace():
        assert torch.argsort(x) is indices
        for fn in (torch.median, torch.nanmedian):
            assert fn(x) is values
            pair = fn(x, dim=0)
            assert pair.values is values and pair.indices is indices
