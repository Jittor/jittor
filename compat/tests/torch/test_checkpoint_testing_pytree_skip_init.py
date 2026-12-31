"""CPU contracts for checkpoint, stateless calls, testing, pytree and skip_init."""

from collections import OrderedDict, defaultdict, deque, namedtuple
from contextlib import contextmanager, nullcontext
import gc
import operator

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils import _pytree as pytree
from torch.utils import checkpoint as ck
from torch.utils import weak


def test_checkpoint_warnings_and_reentrant_options():
    x = torch.tensor([2.0], requires_grad=True)
    with pytest.warns(UserWarning, match="use_reentrant parameter should be passed explicitly"):
        assert ck.checkpoint(lambda t: t * 2, x).tolist() == [4.]
    with pytest.warns(UserWarning, match="None of the inputs have requires_grad=True"):
        assert ck.checkpoint(lambda t: t * 2, x.detach(), use_reentrant=True).tolist() == [4.]
    with pytest.raises(ValueError, match="Unexpected keyword arguments: scale"):
        ck.checkpoint(lambda t, scale=1: t * scale, x, use_reentrant=True, scale=3)
    for options in (dict(debug=True), dict(context_fn=lambda: (nullcontext(), nullcontext()))):
        with pytest.raises(ValueError, match="only supported when use_reentrant=False"):
            ck.checkpoint(lambda t: t * t, x, use_reentrant=True, **options)


@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpoint_early_stop_is_not_a_function_argument(reentrant):
    x = torch.tensor([2.], requires_grad=True)
    y = ck.checkpoint(lambda t: t * t, x, use_reentrant=reentrant, early_stop=False,
                      preserve_rng_state=False)
    assert y.tolist() == [4.]
    y.sum().backward()
    assert x.grad.tolist() == [4.]


def test_checkpoint_nonreentrant_contexts_and_validation():
    events = []

    @contextmanager
    def scope(phase):
        events.append(phase)
        try:
            yield
        finally:
            events.append("exit")

    def contexts():
        return scope("forward"), scope("recompute")

    x = torch.tensor([2.], requires_grad=True)
    with ck.set_checkpoint_early_stop(False):
        y = ck.checkpoint(lambda t, scale: t * t * scale, x, scale=3, use_reentrant=False,
                          context_fn=contexts, determinism_check="none")
    assert events == ["forward", "exit"]
    y.sum().backward()
    assert events == ["forward", "exit", "recompute", "exit"]
    assert x.grad.tolist() == [12.]
    with pytest.raises(ValueError, match="determinism_check should be one of .*bogus"):
        ck.checkpoint(lambda t: t, x, use_reentrant=False, determinism_check="bogus")
    with ck.set_checkpoint_debug_enabled(True):
        with pytest.raises(ValueError, match="debug=True is incompatible"):
            ck.checkpoint(lambda t: t, x, use_reentrant=False, context_fn=contexts)
    assert ck.checkpoint(lambda t: t * t, x, use_reentrant=False, debug=True).tolist() == [4.]


def test_checkpoint_sequential_gradient_and_remainder():
    x = torch.tensor([2.], requires_grad=True)
    y = ck.checkpoint_sequential([lambda t: t * 2, lambda t: t + 1], 2, x, use_reentrant=False)
    assert y.tolist() == [5.]
    y.sum().backward()
    assert x.grad.tolist() == [2.]
    layers = nn.Sequential(nn.ReLU(), nn.Identity(), nn.Sigmoid())
    torch.testing.assert_close(ck.checkpoint_sequential(layers, 2, x, use_reentrant=False), layers(x))


def test_weak_mapping_and_tensor_lifetime():
    class Equal:
        def __hash__(self):
            return 1

        def __eq__(self, other):
            return True

    a, b = Equal(), Equal()
    left, right = weak.WeakIdKeyDictionary(), weak.WeakIdKeyDictionary()
    left[a] = right[b] = 1
    assert left != right
    assert left == {a: 1}
    assert repr(left) == f"<WeakIdKeyDictionary at {id(left):#x}>"
    assert weak.WeakTensorKeyDictionary is weak.WeakIdKeyDictionary
    with pytest.raises(AssertionError, match="expected torch.Tensor"):
        weak.TensorWeakRef(a)
    tensor = torch.tensor([1.])
    ref = weak.TensorWeakRef(tensor)
    assert ref() is tensor
    left[tensor] = 2
    del tensor
    gc.collect()
    assert ref() is None
    assert len(left) == 1


class BufferModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("buf", torch.tensor([0.]))

    def forward(self, x, fail=False):
        self.buf = self.buf + 1
        if fail:
            raise LookupError("forward failed")
        return x + self.buf


@pytest.mark.parametrize("call", [torch.func.functional_call, nn.utils.stateless.functional_call])
def test_functional_call_list_argument_and_buffer_writeback(call):
    class ListInput(nn.Module):
        def forward(self, xs):
            return xs[0] + xs[1]

    assert call(ListInput(), {}, [1, 2]) == 3
    m = BufferModule()
    original = m.buf
    replacements = {"buf": torch.tensor([10.])}
    x = torch.tensor([0.])
    assert call(m, replacements, x).tolist() == [11.]
    assert replacements["buf"].tolist() == [11.]
    assert m.buf is original and m.buf.tolist() == [0.]
    with pytest.raises(LookupError, match="forward failed"):
        call(m, replacements, (x,), {"fail": True})
    assert replacements["buf"].tolist() == [12.]
    assert m.buf is original


def test_functional_call_input_validation():
    m = BufferModule()
    x = torch.zeros(1)
    with pytest.raises(ValueError, match="Expected parameter_and_buffer_dicts"):
        torch.func.functional_call(m, None, x)
    with pytest.raises(ValueError, match="Expected all elements"):
        torch.func.functional_call(m, [1], x)
    with pytest.raises(ValueError, match="buf.*appeared in multiple dictionaries"):
        torch.func.functional_call(m, ({"buf": x}, {"buf": x}), x)
    state = {"buf": torch.tensor([10.])}
    assert torch.func.functional_call(m, ({}, state), x).tolist() == [11.]
    assert state["buf"].tolist() == [10.]


def test_assert_close_nested_structure_and_pairs():
    x = torch.tensor([1., 2.])
    torch.testing.assert_close({"x": [x, (None, 1)]}, {"x": (x.clone(), [None, 1])})
    for check in (torch.testing.assert_close, torch.testing._comparison.not_close_error_metas):
        with pytest.raises(AssertionError, match="keys of the mappings do not match"):
            check({"a": x}, {"b": x})
        with pytest.raises(AssertionError, match="length of the sequences"):
            check({"a": [x]}, {"a": []})
    with pytest.raises(AssertionError, match=r"item \['a'\]\[0\]"):
        torch.testing.assert_close({"a": [x]}, {"a": [x + 1]})
    with pytest.raises(AssertionError) as mismatch:
        torch.testing.assert_close({"a": x}, {"a": torch.ones(3)})
    assert str(mismatch.value).count("item ['a']") == 1
    for value in (1., np.array(1.)):
        with pytest.raises(TypeError, match="No comparison pair"):
            torch.testing.assert_close(value, torch.tensor(1.))
    torch.testing.assert_close(nn.Parameter(x), x)
    with pytest.raises(TypeError, match="No comparison pair"):
        torch.testing.assert_close(nn.Parameter(x), x, allow_subclasses=False)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(1, 1.)
    torch.testing.assert_close(1, 1., check_dtype=False)


def test_assert_close_tensor_attributes_before_values():
    a = torch.tensor([[1., 3.], [2., 4.]])
    b = torch.tensor([1., 2., 3., 4.]).reshape(2, 2).t()
    torch.testing.assert_close(a, b, check_stride=False)
    with pytest.raises(AssertionError, match="stride"):
        torch.testing.assert_close(a, b, check_stride=True)
    meta = torch.empty((2, 2), device="meta")
    with pytest.raises(AssertionError, match="device"):
        torch.testing.assert_close(a, meta)
    torch.testing.assert_close(a, meta, check_device=False)
    torch.testing.assert_close(meta, meta)
    sparse = torch.sparse_coo_tensor([[0, 1], [0, 1]], [1., 1.], (2, 2))
    with pytest.raises(AssertionError, match="layout"):
        torch.testing.assert_close(torch.eye(2), sparse)
    torch.testing.assert_close(torch.eye(2), sparse, check_layout=False)


def test_assert_close_mixed_tolerances_and_legacy_lists():
    a = torch.tensor([1.], dtype=torch.float32)
    b = torch.tensor([1. + 5e-6], dtype=torch.float64)
    for left, right in ((a, b), (b, a)):
        torch.testing.assert_close(left, right, check_dtype=False)
        with pytest.raises(AssertionError):
            torch.testing.assert_close(left, right, check_dtype=False, rtol=0., atol=0.)
    with pytest.warns(FutureWarning):
        torch.testing.assert_allclose([1.], [1. + 5e-5])
    for option, missing in (("rtol", "atol"), ("atol", "rtol")):
        with pytest.warns(FutureWarning), pytest.raises(ValueError, match="got no " + missing):
            torch.testing.assert_allclose(a, a, **{option: 1e-3})


def test_testing_make_tensor():
    x = torch.testing.make_tensor((2,), dtype=torch.float32, device="cpu")
    assert tuple(x.shape) == (2,) and x.device.type == "cpu" and x.dtype == torch.float32
    y = torch.testing.make_tensor(2, 3, dtype=torch.int64, low=2, high=5, device="cpu")
    assert y.dtype == torch.int64 and y.min().item() >= 2 and y.max().item() < 5
    z = torch.testing.make_tensor(2, 3, dtype=torch.complex64, device="cpu", noncontiguous=True)
    assert z.dtype == torch.complex64 and not z.is_contiguous()


def test_pytree_namedtuple_deque_and_paths():
    point = namedtuple("Point", "x y")
    leaves, spec = pytree.tree_flatten(point(1, 2))
    assert leaves == [1, 2] and spec.num_leaves == 2
    assert spec.type is namedtuple and spec.context is point
    assert type(pytree.tree_unflatten([3, 4], spec)) is point
    assert pytree.tree_unflatten(spec, [3, 4]) == point(3, 4)
    values = deque([1, 2], maxlen=3)
    leaves, spec = pytree.tree_flatten(values)
    assert leaves == [1, 2] and spec.type is deque and spec.context == 3
    restored = pytree.tree_unflatten([9, 8], pytree.treespec_loads(pytree.treespec_dumps(spec)))
    assert restored == deque([9, 8]) and restored.maxlen == 3
    paths, _ = pytree.tree_flatten_with_path({"b": deque([point(1, 2)])})
    assert repr(paths[0][0]) == "(MappingKey(key='b'), SequenceKey(idx=0), GetAttrKey(name='x'))"
    assert paths[1][0][-1].get(point(1, 2)) == 2
    with pytest.raises(TypeError, match="treespec"):
        pytree.tree_unflatten([1, 2], [3, 4])


def test_pytree_predicate_stops_at_subtree():
    def is_list(value):
        return isinstance(value, list)

    value = [1, [2, 3]]
    assert pytree.tree_flatten(value, is_leaf=is_list)[0] == [value]
    assert pytree.tree_leaves((value,), is_leaf=is_list) == [value]
    assert pytree.tree_all(is_list, value, is_leaf=is_list)
    assert pytree.tree_any(is_list, (1, value), is_leaf=is_list)
    assert pytree.tree_map(len, value, is_leaf=is_list) == 2
    assert pytree.tree_map_only(list, len, (value,), is_leaf=is_list) == (2,)
    assert pytree.tree_flatten_with_path(value, is_leaf=is_list)[0] == [((), value)]


@pytest.mark.parametrize("mapper", [pytree.tree_map, pytree.tree_map_])
def test_pytree_validate_before_applying(mapper):
    seen = []
    for other, error in (([1], "arity"), ({"a": 1, "b": 2}, "type"), (3, "type")):
        with pytest.raises(ValueError, match=f"Node {error} mismatch"):
            mapper(lambda x, y: seen.append(y), [1, 2], other)
    with pytest.raises(ValueError, match="Node keys mismatch"):
        mapper(lambda x, y: seen.append(y), {"a": 1, "b": 2}, {"a": 10, "c": 20})
    assert not seen


def test_pytree_map_prefix_key_order_and_side_effects():
    tree = [5, 6]
    deeper = [[7, 9], [1, 2]]
    assert pytree.tree_map(lambda x, y: [x] + y, tree, deeper) == [[5, 7, 9], [6, 1, 2]]
    left = OrderedDict(a=1, b=2)
    right = defaultdict(int, b=20, a=10)
    assert pytree.tree_map(operator.add, left, right) == OrderedDict(a=11, b=22)
    assert pytree.tree_map_(lambda v: v + 1, tree) is tree and tree == [5, 6]
    seen = []
    assert pytree.tree_map_(seen.append, tree) is tree and seen == [5, 6]

    def inner_list(value):
        return value is not deeper and isinstance(value, list)

    assert pytree.tree_map_(list.append, deeper, tree, is_leaf=inner_list) is deeper
    assert deeper == [[7, 9, 5], [1, 2, 6]]


def test_skip_init_validates_before_construction():
    class NoDevice(nn.Module):
        def __init__(self, n=4):
            pytest.fail("constructor ran before validation")

    with pytest.raises(RuntimeError, match="must support a 'device' arg"):
        nn.utils.skip_init(NoDevice, 4)
    with pytest.raises(RuntimeError, match="Expected a Module"):
        nn.utils.skip_init(object)


def test_skip_init_constructs_on_meta_then_allocates_empty_storage():
    events = []

    class Const(nn.Module):
        def __init__(self, n=4, device=None):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(n, device=device))
            nn.init.constant_(self.p, 42.)
            events.append(("init", self.p.device.type))

        def to_empty(self, *, device, **kwargs):
            events.append(("empty", str(device)))
            return super().to_empty(device=device, **kwargs)

    # Uninitialized storage may contain any bit pattern. Verify the allocation path.
    m = nn.utils.skip_init(Const, 4)
    assert events == [("init", "meta"), ("empty", "cpu")]
    assert m.p.device.type == "cpu" and m.p.requires_grad and tuple(m.p.shape) == (4,)
    before = torch.get_rng_state().clone()
    for device in ("cpu", "meta"):
        layer = nn.utils.skip_init(nn.Linear, 4, 3, device=device)
        assert tuple(layer.weight.shape) == (3, 4)
        assert layer.weight.device.type == device and layer.weight.requires_grad
    assert torch.equal(before, torch.get_rng_state())
