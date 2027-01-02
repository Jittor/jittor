"""Ordinary linear training keeps live dispatch owners, operands and gradients."""
import cProfile
from contextlib import contextmanager
import importlib
import weakref
from unittest import mock

import numpy as np
import pytest
import torch
import jittor as jt


@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda" and not (
        torch.cuda.is_available() and getattr(jt.compiler, "is_cuda", False)
    ):
        pytest.skip("CUDA build and allocated CUDA device required")
    with jt.flag_scope(auto_graph_replay=0):
        yield request.param


def _linear_frames(module, x):
    owner = importlib.import_module("jittor.nn.functional.linear")
    profile = cProfile.Profile()
    profile.enable()
    try:
        result = module(x)
    finally:
        profile.disable()
    count = sum(entry.callcount for entry in profile.getstats()
                if entry.code is owner._NATIVE_LINEAR_FUNCTION.__code__)
    return result, count


def _prepared(device):
    layer = torch.nn.Linear(32, 32).to(device)
    outer = torch.nn.Sequential(layer)
    x = torch.ones((2, 3, 32), device=device, requires_grad=True)
    outer(x).sum().item()  # publish leaves before checking nested dispatch
    return layer, outer, x


def test_ordinary_linear_values_input_weight_and_bias_gradients(device):
    rng = np.random.default_rng(31)
    for shape in ((8, 32), (2, 8, 32)):
        for input_grad in (False, True):
            for bias_grad in (False, True):
                values = rng.integers(-8, 9, shape).astype("float32") / 8
                weights = rng.integers(-8, 9, (16, 32)).astype("float32") / 8
                bias = rng.integers(-8, 9, (16,)).astype("float32") / 8
                cotangent = rng.integers(-8, 9, shape[:-1] + (16,)).astype("float32") / 8
                layer = torch.nn.Linear(32, 16).to(device)
                with torch.no_grad():
                    layer.weight.copy_(torch.tensor(weights, device=device))
                    layer.bias.copy_(torch.tensor(bias, device=device))
                layer.bias.requires_grad_(bias_grad)
                x = torch.tensor(values, device=device, requires_grad=input_grad)
                outer = torch.nn.Sequential(layer)
                outer(x).sum().item()
                output, frames = _linear_frames(outer, x)
                assert frames == (0 if device == "cuda" else 1)
                assert output.device.type == device
                np.testing.assert_allclose(output.detach().cpu().numpy(),
                                           values @ weights.T + bias, rtol=1e-5, atol=1e-5)
                inputs = [x, layer.weight, layer.bias]
                targets = [p for p in inputs if p.requires_grad]
                gradients = torch.autograd.grad(
                    (output * torch.tensor(cotangent, device=device)).sum(), targets)
                expected = [cotangent @ weights,
                            cotangent.reshape(-1, 16).T @ values.reshape(-1, 32),
                            cotangent.reshape(-1, 16).sum(0)]
                for gradient, reference in zip(gradients,
                        [ref for p, ref in zip(inputs, expected) if p.requires_grad]):
                    assert gradient.device.type == device
                    np.testing.assert_allclose(gradient.detach().cpu().numpy(), reference,
                                               rtol=1e-5, atol=1e-5)


def test_new_parameters_are_read_live_and_old_holders_are_released(device):
    layer, outer, x = _prepared(device)
    old = weakref.ref(layer.weight)
    layer.weight = torch.nn.Parameter(torch.full((32, 32), 2., device=device))
    assert old() is None
    output, frames = _linear_frames(outer, x)
    assert frames == (0 if device == "cuda" else 1)
    np.testing.assert_allclose(output.detach().cpu().numpy(),
                               np.full((2, 3, 32), 64.) + layer.bias.detach().cpu().numpy())
    output.sum().backward()
    np.testing.assert_array_equal(layer.weight.grad.cpu().numpy(), np.full((32, 32), 6.))


def test_accumulator_override_is_selected_once(device):
    from jittor._runtime import dispatch
    _, outer, x = _prepared(device)
    calls = []
    def supports(*args):
        calls.append("supports")
        return True
    def provider(value, weight, bias):
        calls.append("provider")
        return value + 13
    with dispatch.override_kernel("linear_bias_accumulator", device, provider,
                                  supports=supports, priority=100):
        result = outer(x)
    assert calls == ["supports", "provider"]
    np.testing.assert_array_equal(result.detach().cpu().numpy(), np.full((2, 3, 32), 14.))


def test_declining_matmul_predicate_is_not_repeated(device):
    from jittor._runtime import dispatch
    from jittor.compat.torch import nn_frontend
    _, outer, x = _prepared(device)
    calls = []
    def supports(*args):
        calls.append(1)
        return False
    def unexpected(*args):
        raise AssertionError("declined provider ran")
    dispatch.register_kernel("matmul", device, unexpected,
                             supports=supports, priority=100)
    try:
        # A CPU build without a BLAS relay can retry after dtype resolution.
        # Native module dispatch must preserve that owner's call count.
        with mock.patch.object(nn_frontend, "_NATIVE_CALL", None):
            reference = outer(x)
        owner_count = len(calls)
        calls.clear()
        result = outer(x)
    finally:
        dispatch.unregister_kernel("matmul", device, unexpected)
    assert len(calls) == owner_count
    if device == "cuda":
        assert calls == [1]
    np.testing.assert_array_equal(result.detach().cpu().numpy(), reference.detach().cpu().numpy())
    _, frames = _linear_frames(outer, x)
    assert frames == (0 if device == "cuda" else 1)


def test_custom_provider_error_is_propagated_once(device):
    from jittor._runtime import dispatch
    _, outer, x = _prepared(device)
    class ProviderError(ValueError):
        pass
    calls = []
    def failure(*args):
        calls.append(1)
        raise ProviderError("linear provider failure")
    before = jt.core._current_tensor_placement()
    with dispatch.override_kernel("linear_bias_accumulator", device, failure, priority=100):
        with pytest.raises(ProviderError, match="linear provider failure"):
            outer(x)
    assert calls == [1]
    assert jt.core._current_tensor_placement() == before


def test_replaced_linear_and_tensor_methods_keep_their_owner(device):
    owner = importlib.import_module("jittor.nn.modules.linear")
    _, outer, x = _prepared(device)
    with mock.patch.object(owner, "linear", side_effect=lambda value, *args: value + 9) as call:
        result = outer(x)
    assert call.call_count == 1
    np.testing.assert_array_equal(result.detach().cpu().numpy(), np.full((2, 3, 32), 10.))
    original = torch.Tensor._storage_is_contiguous
    calls = []
    def storage(value):
        calls.append(1)
        return original(value)
    with mock.patch.object(torch.Tensor, "_storage_is_contiguous", storage):
        result, frames = _linear_frames(outer, x)
    assert frames == 1 and calls
    assert tuple(result.shape) == (2, 3, 32)


def test_tensor_subclasses_and_strided_inputs_keep_python_dispatch(device):
    _, outer, x = _prepared(device)
    class Wrapped(torch.Tensor):
        pass
    wrapped = torch.Tensor._make_subclass(Wrapped, x, True)
    result, frames = _linear_frames(outer, wrapped)
    assert frames == 1
    np.testing.assert_array_equal(result.detach().cpu().numpy(), outer(x).detach().cpu().numpy())
    sliced = torch.ones((2, 3, 64), device=device, requires_grad=True)[..., ::2]
    result, frames = _linear_frames(outer, sliced)
    assert frames == 1
    np.testing.assert_array_equal(result.detach().cpu().numpy(), outer(x).detach().cpu().numpy())
    offset = torch.ones((3, 3, 32), device=device, requires_grad=True)[1:]
    result, frames = _linear_frames(outer, offset)
    assert frames == 1
    np.testing.assert_array_equal(result.detach().cpu().numpy(), outer(x).detach().cpu().numpy())


@pytest.mark.parametrize("kind", ("reshape", "prefix"))
@pytest.mark.parametrize("train_input", (False, True))
def test_dense_input_views_keep_root_gradients_and_hooks(device, kind, train_input):
    rng = np.random.default_rng(317)
    values = rng.integers(-8, 9, (2, 3, 32)).astype("float32") / 8
    weights = rng.integers(-8, 9, (16, 32)).astype("float32") / 8
    bias = rng.integers(-8, 9, (16,)).astype("float32") / 8
    root = torch.tensor(values, device=device, requires_grad=train_input)
    x = root.reshape(6, 32) if kind == "reshape" else root[:1]
    inputs = values.reshape(6, 32) if kind == "reshape" else values[:1]
    layer = torch.nn.Linear(32, 16).to(device)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(weights, device=device))
        layer.bias.copy_(torch.tensor(bias, device=device))
    outer = torch.nn.Sequential(layer)
    outer(x).sum().item()
    events = []
    if train_input:
        def view_hook(gradient):
            events.append("view")
            return gradient * .5
        def root_hook(gradient):
            events.append("root")
            return gradient * .25
        x.register_hook(view_hook)
        root.register_hook(root_hook)
    result, frames = _linear_frames(outer, x)
    assert frames == (0 if device == "cuda" else 1)
    cotangent = rng.integers(-8, 9, inputs.shape[:-1] + (16,)).astype("float32") / 8
    targets = (root, layer.weight, layer.bias) if train_input else (layer.weight, layer.bias)
    gradients = torch.autograd.grad(
        (result * torch.tensor(cotangent, device=device)).sum(), targets)
    expected = [cotangent.reshape(-1, 16).T @ inputs.reshape(-1, 32),
                cotangent.reshape(-1, 16).sum(0)]
    if train_input:
        root_gradient = np.zeros_like(values)
        if kind == "reshape":
            root_gradient = (cotangent @ weights).reshape(values.shape) * .125
        else:
            root_gradient[:1] = (cotangent @ weights) * .125
        expected.insert(0, root_gradient)
        assert events == ["view", "root"]
    np.testing.assert_allclose(result.detach().cpu().numpy(), inputs @ weights.T + bias,
                               rtol=1e-5, atol=1e-5)
    for gradient, reference in zip(gradients, expected):
        assert gradient.device.type == device
        np.testing.assert_allclose(gradient.detach().cpu().numpy(), reference,
                                   rtol=1e-5, atol=1e-5)


def test_dense_view_reads_rebased_values_and_keeps_its_source_gradient(device):
    layer, outer, _ = _prepared(device)
    root = torch.ones((6, 32), device=device, requires_grad=True)
    base = root * 2
    x = base.reshape(2, 3, 32)
    with torch.no_grad():
        base.add_(1)
    output, frames = _linear_frames(outer, x)
    assert frames == (0 if device == "cuda" else 1)
    expected = np.full((2, 3, 32), 3.) @ layer.weight.detach().cpu().numpy().T
    expected += layer.bias.detach().cpu().numpy()
    np.testing.assert_allclose(output.detach().cpu().numpy(), expected, rtol=1e-5, atol=1e-5)
    dx, dw, db = torch.autograd.grad(output.sum(), (root, layer.weight, layer.bias))
    assert dx.device.type == dw.device.type == db.device.type == device
    expected_dx = np.broadcast_to(2 * layer.weight.detach().cpu().numpy().sum(0), (6, 32))
    np.testing.assert_allclose(dx.detach().cpu().numpy(), expected_dx, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(dw.detach().cpu().numpy(), np.full((32, 32), 18.))
    np.testing.assert_array_equal(db.detach().cpu().numpy(), np.full((32,), 6.))


def _native_module_binding():
    from jittor.compat.torch.context import get_install_context
    from jittor.compat.torch.installers.nn import module_methods
    original = jt.core._module_call_bind
    captured = []

    def capture(*args):
        captured.append(args)
        return original(*args)

    with mock.patch.object(jt.core, "_module_call_bind", side_effect=capture):
        module_methods._install_module_methods(torch.nn, get_install_context(torch).registry)
    assert len(captured) == 1
    return original, captured[0]


@pytest.mark.parametrize("group", (0, 1))
def test_linear_binding_replacement_takes_effect_without_owner_mutation(device, group):
    if device != "cuda":
        pytest.skip("native Linear owner guards execute on CUDA")
    _, outer, x = _prepared(device)
    bind, original = _native_module_binding()
    expected, frames = _linear_frames(outer, x)
    assert frames == 0
    parts = dict(original[-1])
    state = list(parts["linear_training_state"])
    entries = list(state[group])
    scope, key, _ = entries[0]
    entries[0] = (scope, key, object())
    state[group] = tuple(entries)
    parts["linear_training_state"] = tuple(state)
    try:
        # The dictionaries and classes have not changed. A new binding's
        # expected owners must still replace the previous binding's decision.
        bind(*original[:-1], parts)
        result, frames = _linear_frames(outer, x)
        assert frames == 1
        np.testing.assert_array_equal(result.detach().cpu().numpy(),
                                      expected.detach().cpu().numpy())
    finally:
        bind(*original)
    _, frames = _linear_frames(outer, x)
    assert frames == 0


def test_linear_owner_keys_with_python_hashes_are_observed_on_every_call(device):
    if device != "cuda":
        pytest.skip("native Linear owner guards execute on CUDA")
    _, outer, x = _prepared(device)
    bind, original = _native_module_binding()
    expected, _ = _linear_frames(outer, x)
    calls = []

    class Key:
        def __hash__(self):
            calls.append(1)
            return 43

    key, marker = Key(), object()
    scope = {key: marker}
    parts = dict(original[-1])
    state = list(parts["linear_training_state"])
    state[0] = (*state[0], (scope, key, marker))
    parts["linear_training_state"] = tuple(state)
    try:
        bind(*original[:-1], parts)
        calls.clear()
        for _ in range(2):
            result, frames = _linear_frames(outer, x)
            assert frames == 0
            np.testing.assert_array_equal(result.detach().cpu().numpy(),
                                          expected.detach().cpu().numpy())
        assert calls == [1, 1]
    finally:
        bind(*original)


def test_linear_owner_stored_keys_keep_python_comparisons_on_every_call(device):
    if device != "cuda":
        pytest.skip("native Linear owner guards execute on CUDA")
    _, outer, x = _prepared(device)
    bind, original = _native_module_binding()
    expected, _ = _linear_frames(outer, x)
    calls = []
    name = "external_linear_owner"

    class StoredKey:
        def __hash__(self):
            return hash(name)

        def __eq__(self, other):
            calls.append(1)
            return other == name

    marker = object()
    scope = {StoredKey(): marker}
    parts = dict(original[-1])
    state = list(parts["linear_training_state"])
    state[0] = (*state[0], (scope, name, marker))
    parts["linear_training_state"] = tuple(state)
    try:
        bind(*original[:-1], parts)
        calls.clear()
        for _ in range(4):
            result, frames = _linear_frames(outer, x)
            assert frames == 0
            np.testing.assert_array_equal(result.detach().cpu().numpy(),
                                          expected.detach().cpu().numpy())
        assert calls == [1, 1, 1, 1]
    finally:
        bind(*original)


def test_large_frozen_linear_rechecks_weights_and_dispatch(device):
    if device != "cuda":
        pytest.skip("CUDA training policy")
    # FP16 bias-free uses the 2^28 cuBLASLt floor (BF16 bias-free uses 2^33).
    layer = torch.nn.Linear(512, 512, bias=False, device=device, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.fill_(1 / 512)
    layer.weight.requires_grad_(False)
    x = torch.ones((1024, 512), dtype=torch.float16, device=device, requires_grad=True)
    layer(x).sum().item()
    hook = x.register_hook(lambda grad: grad * 2)
    try:
        result, frames = _linear_frames(layer, x)
        assert frames == 0
        result.sum().backward()
    finally:
        hook.remove()
    assert layer.weight.grad is None
    np.testing.assert_array_equal(x.grad.float().cpu().numpy(), 2.)

    calls = []
    pre = layer.register_forward_pre_hook(lambda module, args: calls.append("pre"))
    post = layer.register_forward_hook(lambda module, args, out: calls.append("post"))
    try:
        layer(x)
    finally:
        post.remove()
        pre.remove()
    assert calls == ["pre", "post"]

    layer.weight.requires_grad_(True)
    result, frames = _linear_frames(layer, x)
    assert frames == 1
    result.sum().backward()
    np.testing.assert_array_equal(layer.weight.grad.float().cpu().numpy(), 1024.)
    layer.weight.requires_grad_(False)
    _, frames = _linear_frames(layer, x)
    assert frames == 0
    layer.weight = torch.nn.Parameter(torch.full_like(layer.weight, 1 / 256), requires_grad=False)
    result, frames = _linear_frames(layer, x)
    assert frames == 0
    np.testing.assert_array_equal(result.detach().float().cpu().numpy(), 2.)


@pytest.mark.parametrize("bias,training", [(False, True), (True, True), (True, False)])
def test_linear_reentrant_owner_replaces_parameters(device, bias, training):
    if device != "cuda":
        pytest.skip("CUDA owner validation")
    rows, width = (1024, 512) if not bias else (128, 128)
    dtype = torch.bfloat16 if not training or not bias else torch.float32
    layer = torch.nn.Linear(width, width, bias=bias, dtype=dtype, device=device)
    layer.weight.requires_grad_(bias)
    x = torch.ones((rows, width), device=device, dtype=dtype, requires_grad=True)
    layer(x).sum().item()
    old = weakref.ref(layer.weight)
    new = torch.nn.Parameter(torch.full_like(layer.weight, 2 / width), requires_grad=bias)
    offset = torch.nn.Parameter(torch.full_like(layer.bias, 3.)) if bias else None
    bind, original = _native_module_binding()
    name = "reentrant_linear_owner"
    mutations = []

    class CollidingKey:
        def __hash__(self):
            return hash(name)

        def __eq__(self, other):
            if other == name and not mutations:
                layer.weight = new
                if bias:
                    layer.bias = offset
                mutations.append(old() is not None)
            return other == name

    marker = object()
    parts = dict(original[-1])
    state = list(parts["linear_training_state"])
    state[0] = (*state[0], ({CollidingKey(): marker}, name, marker))
    parts["linear_training_state"] = tuple(state)
    try:
        bind(*original[:-1], parts)
        with torch.set_grad_enabled(training):
            result = layer(x)
    finally:
        bind(*original)
    assert mutations == [True]
    assert layer.weight is new
    np.testing.assert_array_equal(result.detach().float().cpu().numpy(), 5. if bias else 2.)
    if training:
        result.sum().backward()
        np.testing.assert_array_equal(x.grad.float().cpu().numpy(), 2.)
        if bias:
            np.testing.assert_array_equal(new.grad.float().cpu().numpy(), rows)
            np.testing.assert_array_equal(offset.grad.float().cpu().numpy(), rows)


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("operand", ["input", "weight", "bias"])
def test_linear_source_miss_rechecks_swapped_holders(device, operand, functional):
    if device != "cuda":
        pytest.skip("cuBLASLt source generation requires CUDA")
    layer = torch.nn.Linear(128, 128, device=device).eval()
    with torch.no_grad():
        layer.weight.fill_(1 / 128)
        layer.bias.fill_(1.)
        x = torch.ones((32, 128), device=device)
        layer(x).sync()  # Publish module leaves before forcing a native cache miss.
        target = {"input": x, "weight": layer.weight, "bias": layer.bias}[operand]
        # Retain the displaced Var so stale reads fail deterministically.
        replacement = torch.full_like(target, 2 / 128 if operand == "weight" else 2.)
        bind, original = _native_module_binding()
        parts = dict(original[-1])
        generate = parts["lt_linear_source"]
        calls = []

        def source(*args):
            calls.append(args)
            if len(calls) == 1:
                target.swap(replacement)
            return generate(*args)

        # Rebinding clears the native source cache, even for a warmed shape.
        parts["lt_linear_source"] = source
        try:
            bind(*original[:-1], parts)
            if functional:
                result = torch.nn.functional.linear(x, layer.weight, layer.bias)
            else:
                result, frames = _linear_frames(layer, x)
                assert frames == 1
        finally:
            bind(*original)
        assert len(calls) == 1
        np.testing.assert_array_equal(result.cpu().numpy(), 3.)


@pytest.mark.parametrize("rows,width,train_weight,inference,accept_first", [
    (1024, 512, False, False, False),
    (16, 32, False, False, True),
    (16, 32, True, False, True),
    (16, 32, True, True, True),
    (1024, 512, False, True, True),
])
def test_biasless_linear_stateful_matmul_predicate(device, rows, width, train_weight,
                                                   inference, accept_first):
    if device != "cuda":
        pytest.skip("CUDA matmul selection")
    from jittor._runtime import dispatch

    layer = torch.nn.Linear(width, width, bias=False, device=device, dtype=torch.bfloat16)
    layer.weight.requires_grad_(train_weight)
    with torch.no_grad():
        layer.weight.fill_(1 / width)
    x = torch.ones((rows, width), device=device, dtype=torch.bfloat16, requires_grad=True)
    layer(x).sum().item()
    calls = []

    def supports(*args):
        calls.append("supports")
        return accept_first if len(calls) == 1 else not accept_first

    def provider(value, weight, trans_a, trans_b):
        calls.append("provider")
        return value * 7

    dispatch.register_kernel("matmul", device, provider, supports=supports, priority=100)
    try:
        with torch.set_grad_enabled(not inference):
            result = layer(x)
    finally:
        dispatch.unregister_kernel("matmul", device, provider)
    assert calls == (["supports", "provider"] if accept_first else ["supports"])
    expected = 7. if accept_first else 1.
    np.testing.assert_array_equal(result.detach().float().cpu().numpy(), expected)
    if not inference:
        result.sum().backward()
        np.testing.assert_array_equal(x.grad.float().cpu().numpy(), expected)
        assert layer.weight.grad is None


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_linear_replacement_mode(device, functional, bias):
    from torch.utils._python_dispatch import TorchDispatchMode

    layer = torch.nn.Linear(512, 512, bias=bias, device=device, dtype=torch.bfloat16)
    layer.weight.requires_grad_(False)
    x = torch.ones((1024, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    layer(x).sum().item()
    replacement = torch.full_like(x, 7.)
    intercepted = []

    class ReplaceLinear(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            intercepted.append(func)
            if func is torch.ops.aten.linear.default:
                assert args[0] is x and args[1] is layer.weight
                assert len(args) == (3 if bias else 2)
                if bias:
                    assert args[2] is layer.bias
                return replacement
            return func(*args, **(kwargs or {}))

    with ReplaceLinear():
        result = torch.nn.functional.linear(x, layer.weight, layer.bias) if functional else layer(x)
    assert intercepted == [torch.ops.aten.linear.default]
    assert result is replacement


@contextmanager
def _during_linear_owner_validation(callback):
    bind, original = _native_module_binding()
    name = "reentrant_linear_owner"
    pending = True

    class CollidingKey:
        def __hash__(self):
            return hash(name)

        def __eq__(self, other):
            nonlocal pending
            if other == name and pending:
                pending = False
                callback()
            return other == name

    marker = object()
    parts = dict(original[-1])
    state = list(parts["linear_training_state"])
    state[0] = (*state[0], ({CollidingKey(): marker}, name, marker))
    parts["linear_training_state"] = tuple(state)
    try:
        bind(*original[:-1], parts)
        yield
    finally:
        bind(*original)


def test_linear_owner_registry_change(device):
    if device != "cuda":
        pytest.skip("CUDA owner validation")
    from jittor._runtime import dispatch

    layer = torch.nn.Linear(512, 512, bias=False, device=device, dtype=torch.bfloat16)
    layer.weight.requires_grad_(False)
    x = torch.ones((1024, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    layer(x).sum().item()
    calls = []

    def provider(value, weight, trans_a, trans_b):
        calls.append("provider")
        return value * 7

    def register():
        dispatch.register_kernel("matmul", device, provider, priority=100)
        calls.append("registered")

    try:
        with _during_linear_owner_validation(register):
            result = layer(x)
    finally:
        if calls:
            dispatch.unregister_kernel("matmul", device, provider)
    assert calls == ["registered", "provider"]
    np.testing.assert_array_equal(result.detach().float().cpu().numpy(), 7.)


@pytest.mark.parametrize("bias", [False, True])
def test_linear_owner_installs_dispatch(device, bias):
    if device != "cuda":
        pytest.skip("CUDA owner validation")
    layer = torch.nn.Linear(128, 128, device=device, bias=bias)
    x = torch.ones((32, 128), device=device, requires_grad=True)
    layer(x).sum().item()
    replacement = torch.full_like(x, 7.)
    calls = []

    def custom(op, value, weight, offset):
        assert value is x and weight is layer.weight and offset is layer.bias
        calls.append(op)
        return replacement

    def install():
        calls.append("owner")
        x._jt_op_dispatch = custom

    with _during_linear_owner_validation(install):
        result = layer(x)
    assert calls == ["owner", "linear"]
    assert result is replacement


@pytest.mark.parametrize("rows,dtype", [(32, torch.float32), (1, torch.float16)])
@pytest.mark.parametrize("operand", ["input", "weight"])
def test_linear_warm_inference_dispatch(device, rows, dtype, operand):
    if device != "cuda":
        pytest.skip("CUDA inference shortcuts")
    layer = torch.nn.Linear(128, 128, device=device, dtype=dtype).eval()
    with torch.no_grad():
        x = torch.ones((rows, 128), device=device, dtype=dtype)
        replacement = torch.full_like(x, 9.)
        calls = []

        def custom(op, value, weight, offset):
            assert value is x and weight is layer.weight and offset is layer.bias
            calls.append(op)
            return replacement

        # Publish the module, then warm the source cache or ready row GEMV.
        layer(x).sync()
        warm, frames = _linear_frames(layer, x)
        warm.sync()
        assert frames == 0
        target = x if operand == "input" else layer.weight
        target._jt_op_dispatch = custom
        result = layer(x)
        assert calls == ["linear"]
        assert result is replacement


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("install_mode", [False, True])
def test_linear_source_installs_dispatch(device, functional, install_mode):
    if device != "cuda":
        pytest.skip("cuBLASLt source generation requires CUDA")
    from contextlib import ExitStack
    from torch.utils._python_dispatch import TorchDispatchMode

    layer = torch.nn.Linear(128, 128, device=device).eval()
    x = torch.ones((32, 128), device=device)
    replacement = torch.full_like(x, 9.)
    calls = []

    def custom(op, value, weight, bias):
        assert op == "linear" and value is x
        calls.append("dispatch")
        return replacement

    class ReplaceLinear(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.linear.default:
                calls.append("dispatch")
                return replacement
            return func(*args, **(kwargs or {}))

    with torch.no_grad(), ExitStack() as stack:
        layer(x).sync()
        bind, original = _native_module_binding()
        parts = dict(original[-1])
        generate = parts["lt_linear_source"]

        def source(*args):
            calls.append("source")
            if install_mode:
                stack.enter_context(ReplaceLinear())
            else:
                x._jt_op_dispatch = custom
            return generate(*args)

        parts["lt_linear_source"] = source
        stack.callback(bind, *original)
        bind(*original[:-1], parts)
        result = torch.nn.functional.linear(x, layer.weight, layer.bias) if functional else layer(x)
    assert calls == ["source", "dispatch"]
    assert result is replacement
