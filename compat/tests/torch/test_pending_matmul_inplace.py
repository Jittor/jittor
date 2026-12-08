"""Pending matrix updates keep aliases, snapshots and copy destinations distinct."""
import numpy as np
import pytest
import jittor as jt
import torch
from _helpers.common import device_flags_for, get_all_device_types


@pytest.fixture(params=get_all_device_types())
def device(request):
    options = device_flags_for(request.param)
    options['auto_flush_ops'] = 0
    with jt.flag_scope(**options):
        yield request.param


def _matrix(device, dtype=torch.float32):
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4) % 4 - 1
    b = np.arange(24, dtype=np.float32).reshape(2, 4, 3) % 3 - 1
    x = torch.tensor(a, device=device, dtype=dtype)
    y = torch.tensor(b, device=device, dtype=dtype)
    return torch.matmul(x, y), a @ b


def _physical(value, device):
    assert value.device.type == device
    assert value.location() == ("cpu" if device == "cpu" else "device")
    assert value.placement_backend == (0 if device == "cpu" else 1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_unshared_pending_matmul_update(device, dtype):
    with torch.no_grad():
        value, expected = _matrix(device, dtype)
        assert not value._mem_ptr_now
        result = value.add_(torch.ones((3, 3), device=device, dtype=dtype))
        assert result is value
        if device == "cuda":
            assert not value._mem_ptr_now, "an unobserved destination needs no eager store"
        np.testing.assert_array_equal(value.numpy(), expected + 1)
        _physical(value, device)


def test_unshared_pending_cast_update(device):
    weights = torch.tensor([[1, -2], [3, 4]], dtype=torch.int8, device=device)
    scale = torch.tensor([[2.0], [0.5]], device=device)
    with torch.no_grad():
        value = weights.to(torch.float32, copy=True)
        assert not value._mem_ptr_now
        assert value.mul_(scale) is value
        if device == "cuda":
            assert not value._mem_ptr_now, "a private pending cast can fuse its update"
        np.testing.assert_array_equal(value.numpy(), [[2.0, -4.0], [1.5, 2.0]])
        np.testing.assert_array_equal(weights.numpy(), [[1, -2], [3, 4]])
        _physical(value, device)


def test_pending_cast_update_preserves_existing_alias(device):
    weights = torch.tensor([1, 2], dtype=torch.int8, device=device)
    with torch.no_grad():
        value = weights.to(torch.float32, copy=True)
        alias = value.detach()
        value.mul_(2.0)
        assert value.data_ptr() == alias.data_ptr()
        np.testing.assert_array_equal(alias.numpy(), [2.0, 4.0])
        np.testing.assert_array_equal(weights.numpy(), [1, 2])


@pytest.mark.parametrize("alias_kind", ["detach", "data", "view", "snapshot", "holder"])
def test_pending_matmul_with_an_existing_reader(device, alias_kind):
    with torch.no_grad():
        value, expected = _matrix(device)
        if alias_kind == "detach":
            other = value.detach()
        elif alias_kind == "data":
            other = value.data
        elif alias_kind == "view":
            other = value.view(2, 9)
        elif alias_kind == "holder":
            other = value._alias()
        else:
            other = value.clone()
        value.add_(2)
        np.testing.assert_array_equal(value.numpy(), expected + 2)
        target = expected if alias_kind == "snapshot" else expected + 2
        np.testing.assert_array_equal(other.numpy(), target.reshape(tuple(other.shape)))
        _physical(value, device)
        _physical(other, device)


def test_deferred_copy_does_not_alias_the_rhs(device):
    with torch.no_grad():
        value, expected = _matrix(device)
        rhs = value + 1
        assert value.copy_(rhs) is value
        if device == "cuda":
            assert not value._mem_ptr_now
        value.add_(2)
        np.testing.assert_array_equal(rhs.numpy(), expected + 1)
        np.testing.assert_array_equal(value.numpy(), expected + 3)
        rhs.mul_(3)
        np.testing.assert_array_equal(rhs.numpy(), (expected + 1) * 3)
        np.testing.assert_array_equal(value.numpy(), expected + 3)
        assert value.data_ptr() != rhs.data_ptr()
        _physical(value, device)


def test_materialized_matmul_keeps_its_storage(device):
    with torch.no_grad():
        value, expected = _matrix(device)
        pointer = value.data_ptr()
        value.add_(3)
        assert value.data_ptr() == pointer
        np.testing.assert_array_equal(value.numpy(), expected + 3)
        _physical(value, device)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_deferred_matmul_update_matches_materialized_rounding(device, dtype):
    rng = np.random.RandomState(72941)
    a = torch.tensor(rng.randn(2, 3, 4).astype(np.float32), device=device, dtype=dtype)
    b = torch.tensor(rng.randn(2, 4, 3).astype(np.float32), device=device, dtype=dtype)
    bias = torch.tensor(rng.randn(2, 3, 3).astype(np.float32), device=device, dtype=dtype)
    with torch.no_grad():
        reference = torch.matmul(a, b)
        reference.numpy()
        reference.add_(bias)
        expected = reference.numpy().copy()
        value = torch.matmul(a, b)
        value.add_(bias)
        if device == "cuda":
            assert not value._mem_ptr_now
        np.testing.assert_array_equal(value.numpy(), expected)
        _physical(value, device)


def test_pending_updates_while_auto_flush_submits_work(device):
    values = []
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=4):
        for index in range(24):
            value, expected = _matrix(device)
            value.add_(index)
            values.append((value, expected + index))
    jt.sync_all(True)
    for value, expected in values:
        np.testing.assert_array_equal(value.numpy(), expected)
        _physical(value, device)


@pytest.mark.parametrize("async_execution", [0, 1])
def test_empty_module_boundary_keeps_pending_work_for_the_next_matmul(device, async_execution):
    if device != "cuda":
        pytest.skip("module-boundary asynchronous submission is a CUDA policy")

    class Pointwise(torch.nn.Module):
        def forward(self, value):
            for _ in range(40):
                value = value + 1
            return value

    class Projection(torch.nn.Module):
        def forward(self, value, weight):
            return torch.matmul(value, weight)

    with torch.no_grad(), jt.flag_scope(auto_flush_ops=128, async_flush_ops=64,
                                        async_execution=async_execution):
        value = torch.ones((8, 16), device=device)
        weight = torch.ones((16, 16), device=device)
        torch.matmul(value, weight).sync()
        for _ in range(2):
            jt.sync_all(True)
            before = jt.flags.exec_called
            pending = Pointwise()(value)
            # A pointwise-only root stays available for fusion. Returning
            # from its module must not spend the pending submission budget.
            assert jt.flags.exec_called == before
            assert not pending._mem_ptr_now
            result = Projection()(pending, weight)
            if async_execution:
                assert jt.flags.exec_called > before
            else:
                assert jt.flags.exec_called == before
            np.testing.assert_array_equal(result.numpy(), np.full((8, 16), 656.))
            _physical(result, device)


@pytest.mark.parametrize("alias_kind", ["cast", "holder"])
@pytest.mark.parametrize("discard", ["original", "newest", "middle", "all_but_newest"])
def test_pending_readout_survives_same_var_wrapper_deletion(device, alias_kind, discard):
    """A no-op wrapper cannot unpublish another wrapper's pending readout."""
    from jittor._runtime import forbid_backend_fallbacks
    with torch.no_grad(), forbid_backend_fallbacks():
        source = torch.tensor([1., 2., 3.], device=device)
        pointer = source.data_ptr()
        first = source * 2
        alias = (lambda t: t.cast(t.dtype)) if alias_kind == "cast" else (lambda t: t._alias())
        wrappers = [first, alias(first), alias(first)]
        del first
        if discard == "all_but_newest":
            del wrappers[:2]
        else:
            del wrappers[{"original": 0, "newest": 2, "middle": 1}[discard]]
        source.add_(1.)
        assert source.data_ptr() == pointer
        for readout in wrappers:
            np.testing.assert_array_equal(readout.numpy(), [2., 4., 6.])
        np.testing.assert_array_equal(source.numpy(), [2., 3., 4.])


@pytest.mark.parametrize("change", ["inline_cast", "rebind", "swap", "release", "self_swap"])
def test_pending_readout_survives_holder_transitions(device, change):
    from jittor._runtime import forbid_backend_fallbacks
    with torch.no_grad(), forbid_backend_fallbacks():
        source = torch.tensor([1., 2., 3.], device=device)
        pointer = source.data_ptr()
        readout = (source * 2).cast(source.dtype)
        if change != "inline_cast":
            temporary = readout._alias()
            if change == "rebind":
                temporary.assign(torch.tensor([9., 9., 9.], device=device))
            elif change == "swap":
                temporary.swap(torch.tensor([9., 9., 9.], device=device))
            elif change == "self_swap":
                temporary.swap(temporary)
            else:
                temporary.release_from_holders()
                temporary.release_from_holders()
            del temporary
        source.add_(1.)
        assert source.data_ptr() == pointer
        np.testing.assert_array_equal(readout.numpy(), [2., 4., 6.])


def test_same_var_wrapper_deletion_keeps_higher_derivatives(device):
    source = torch.tensor([1., 2., 3.], device=device, requires_grad=True)
    first = source * source
    second = first.cast(first.dtype)
    third = second._alias()
    del first, second
    gradient, = torch.autograd.grad(third.sum(), source, create_graph=True)
    second_gradient, = torch.autograd.grad(gradient.sum(), source)
    np.testing.assert_array_equal(gradient.numpy(), [2., 4., 6.])
    np.testing.assert_array_equal(second_gradient.numpy(), [2., 2., 2.])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("ownership", ["published", "released_alias", "released_target",
                                         "delete_original", "delete_newest"])
def test_pending_matmul_rebind_preserves_live_holders(device, ownership, dtype):
    with torch.no_grad():
        value, expected = _matrix(device, dtype)
        other = value._alias()
        if ownership == "released_alias":
            other.release_from_holders()
        elif ownership == "released_target":
            value.release_from_holders()
        elif ownership == "delete_original":
            replacement = value._alias()
            del value
            value = replacement
        elif ownership == "delete_newest":
            temporary = value._alias()
            del temporary
        assert not value._mem_ptr_now
        assert value.add_(2) is value
        np.testing.assert_array_equal(value.numpy(), expected + 2)
        np.testing.assert_array_equal(other.numpy(), expected + 2)
        assert value.data_ptr() == other.data_ptr()
        _physical(value, device)
        _physical(other, device)


def test_pending_matmul_rebind_after_last_alias_destruction(device):
    with torch.no_grad():
        value, expected = _matrix(device)
        other = value._alias()
        other.release_from_holders()
        del other
        assert value.add_(2) is value
        if device == "cuda":
            assert not value._mem_ptr_now
        np.testing.assert_array_equal(value.numpy(), expected + 2)
        _physical(value, device)


@pytest.mark.parametrize("reader_kind", ["reduce", "unary", "binary"])
def test_pending_rebind_keeps_pure_readers(device, reader_kind):
    with torch.no_grad():
        value, expected = _matrix(device)
        if reader_kind == "reduce":
            reader, reference = value.sum(), expected.sum()
        elif reader_kind == "unary":
            reader, reference = -value, -expected
        else:
            reader, reference = value + 3, expected + 3
        assert not value._mem_ptr_now
        assert value.mul_(2) is value
        if device == "cuda":
            assert not value._mem_ptr_now, "pure readers do not own the destination"
        np.testing.assert_array_equal(value.numpy(), expected * 2)
        np.testing.assert_array_equal(reader.numpy(), reference)
        _physical(value, device)


@pytest.fixture(scope="module")
def retained_varptr():
    import jittor_utils
    return jittor_utils.compile_module(r'''
#include "core/var_holder.h"
namespace jittor {
static VarPtr defer_guard_retained_varptr;
// @pyjt(hold)
void defer_guard_hold_varptr(VarHolder* value) { CHECK(!defer_guard_retained_varptr); defer_guard_retained_varptr = VarPtr(value->var); }
// @pyjt(read)
VarHolder* defer_guard_read_varptr() { CHECK(defer_guard_retained_varptr); return new VarHolder(defer_guard_retained_varptr.ptr); }
// @pyjt(clear)
void defer_guard_clear_varptr() { defer_guard_retained_varptr = VarPtr(); }
}
''', jt.compiler.cc_flags)


def test_pending_matmul_rebind_preserves_varptr_owner(device, retained_varptr):
    from jittor.compat.torch.frontend import tensor_frontend
    with torch.no_grad():
        value, expected = _matrix(device)
        retained_varptr.hold(value)
        try:
            assert not value._mem_ptr_now
            assert value.add_(2) is value
            with tensor_frontend(torch.Tensor, device=device):
                other = retained_varptr.read()
            np.testing.assert_array_equal(value.numpy(), expected + 2)
            np.testing.assert_array_equal(other.numpy(), expected + 2)
            assert value.data_ptr() == other.data_ptr()
            _physical(value, device)
            _physical(other, device)
        finally:
            retained_varptr.clear()


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64], ids=["float32", "complex64"])
@pytest.mark.parametrize("write", ["a", "base", "b"])
def test_matmul_transpose_physical_write_rejects_saved_version(device, dtype, write):
    # Public Torch mutation semantics reject stale saved values. Native jt
    # _copy_into controls intentionally exercise their separate existing policy.
    numpy_dtype = np.complex64 if dtype == torch.complex64 else np.float32
    a_np = np.arange(1, 7).reshape(2, 3).astype(numpy_dtype)
    base_np = np.arange(1, 13).reshape(4, 3).astype(numpy_dtype)
    a = torch.tensor(a_np, dtype=dtype, device=device, requires_grad=True)
    base = torch.tensor(base_np, dtype=dtype, device=device, requires_grad=True)
    b = base.transpose(0, 1)
    out = torch.matmul(a, b)
    expected_out = a_np @ base_np.T
    np.testing.assert_array_equal(out.detach().cpu().numpy(), expected_out)
    values = {"a": a, "base": base, "b": b, "out": out}
    pointers = {name: value.data_ptr() for name, value in values.items()}
    versions = {name: value._version for name, value in values.items()}
    assert pointers["base"] == pointers["b"]
    target = values[write]
    with torch.no_grad():
        assert target.copy_(torch.zeros_like(target)) is target
    loss = out.real.sum() if dtype == torch.complex64 else out.sum()
    with pytest.raises(RuntimeError, match="inplace operation"):
        torch.autograd.grad(loss, [a, base])
    assert {name: value.data_ptr() for name, value in values.items()} == pointers
    changed = {"a"} if write == "a" else {"base", "b"}
    for name, value in values.items():
        assert value.device.type == device
        assert value._version == versions[name] + int(name in changed)
    expected_a = np.zeros_like(a_np) if write == "a" else a_np
    expected_base = base_np if write == "a" else np.zeros_like(base_np)
    np.testing.assert_array_equal(a.detach().cpu().numpy(), expected_a)
    np.testing.assert_array_equal(base.detach().cpu().numpy(), expected_base)
    np.testing.assert_array_equal(b.detach().cpu().numpy(), expected_base.T)
    np.testing.assert_array_equal(out.detach().cpu().numpy(), expected_out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64], ids=["float32", "complex64"])
@pytest.mark.parametrize("trainable,write", [
    ("a", "a"), ("a", "base"), ("a", "b"),
    ("base", "a"), ("base", "base"), ("base", "b"),
    ("both_request_a", "a"), ("both_request_a", "base"),
])
def test_matmul_transpose_saved_versions_follow_forward_gradient_needs(device, dtype, trainable, write):
    numpy_dtype = np.complex64 if dtype == torch.complex64 else np.float32
    a_np = np.arange(1, 7).reshape(2, 3).astype(numpy_dtype)
    base_np = np.arange(1, 13).reshape(4, 3).astype(numpy_dtype)
    a = torch.tensor(a_np, dtype=dtype, device=device, requires_grad=trainable != "base")
    base = torch.tensor(base_np, dtype=dtype, device=device, requires_grad=trainable != "a")
    b = base.transpose(0, 1)
    out = torch.matmul(a, b)
    expected_out = a_np @ base_np.T
    np.testing.assert_array_equal(out.detach().cpu().numpy(), expected_out)
    values = {"a": a, "base": base, "b": b, "out": out}
    pointers = {name: value.data_ptr() for name, value in values.items()}
    target = values[write]
    with torch.no_grad():
        assert target.copy_(torch.zeros_like(target)) is target
    loss = out.real.sum() if dtype == torch.complex64 else out.sum()
    requested = base if trainable == "base" else a
    rejects = (trainable == "both_request_a"
               or (trainable == "a" and write != "a")
               or (trainable == "base" and write == "a"))
    if rejects:
        with pytest.raises(RuntimeError, match="inplace operation"):
            torch.autograd.grad(loss, [requested])
    else:
        (gradient,) = torch.autograd.grad(loss, [requested])
        expected = (np.broadcast_to(base_np.conj().sum(axis=0), a_np.shape)
                    if trainable == "a"
                    else np.broadcast_to(a_np.conj().sum(axis=0), base_np.shape))
        np.testing.assert_array_equal(gradient.detach().cpu().numpy(), expected)
        assert gradient.device.type == device
    assert {name: value.data_ptr() for name, value in values.items()} == pointers
    expected_a = np.zeros_like(a_np) if write == "a" else a_np
    expected_base = base_np if write == "a" else np.zeros_like(base_np)
    np.testing.assert_array_equal(a.detach().cpu().numpy(), expected_a)
    np.testing.assert_array_equal(base.detach().cpu().numpy(), expected_base)
    np.testing.assert_array_equal(b.detach().cpu().numpy(), expected_base.T)
    np.testing.assert_array_equal(out.detach().cpu().numpy(), expected_out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16],
                         ids=["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("batch", [(), (2,)], ids=["matrix", "batched"])
@pytest.mark.parametrize("trainable", ["a", "base", "both"])
@pytest.mark.parametrize("write", ["a", "base", "b"])
def test_saved_matmul_versions_low_precision_and_batch(device, dtype, batch, trainable, write):
    a_np = (np.arange(np.prod(batch or (1,)) * 6).reshape(batch + (2, 3)) % 3 - 1).astype("float32")
    base_np = (np.arange(np.prod(batch or (1,)) * 12).reshape(batch + (4, 3)) % 3 - 1).astype("float32")
    a = torch.tensor(a_np, dtype=dtype, device=device, requires_grad=trainable != "base")
    base = torch.tensor(base_np, dtype=dtype, device=device, requires_grad=trainable != "a")
    b = base.transpose(-2, -1)
    out = torch.matmul(a, b)
    expected_out = a_np @ np.swapaxes(base_np, -1, -2)
    np.testing.assert_array_equal(out.detach().float().cpu().numpy(), expected_out)
    tensors = {"a": a, "base": base, "b": b, "out": out}
    pointers = {name: value.data_ptr() for name, value in tensors.items()}
    versions = {name: value._version for name, value in tensors.items()}
    target = tensors[write]
    with torch.no_grad():
        assert target.copy_(torch.zeros_like(target)) is target
    requested = base if trainable == "base" else a
    rejects = trainable == "both" or (trainable == "a" and write != "a") or (trainable == "base" and write == "a")
    if rejects:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="inplace operation"):
                torch.autograd.grad(out.sum(), requested, retain_graph=True)
    else:
        (gradient,) = torch.autograd.grad(out.sum(), requested)
        expected = (np.broadcast_to(base_np.sum(axis=-2)[..., None, :], a_np.shape)
                    if trainable == "a" else
                    np.broadcast_to(a_np.sum(axis=-2)[..., None, :], base_np.shape))
        np.testing.assert_array_equal(gradient.detach().float().cpu().numpy(), expected)
    assert {name: value.data_ptr() for name, value in tensors.items()} == pointers
    changed = {"a"} if write == "a" else {"base", "b"}
    for name, value in tensors.items():
        assert value._version == versions[name] + int(name in changed)
        assert value.device.type == device
    np.testing.assert_array_equal(out.detach().float().cpu().numpy(), expected_out)
    np.testing.assert_array_equal(a.detach().float().cpu().numpy(), np.zeros_like(a_np) if write == "a" else a_np)
    np.testing.assert_array_equal(base.detach().float().cpu().numpy(), base_np if write == "a" else np.zeros_like(base_np))
