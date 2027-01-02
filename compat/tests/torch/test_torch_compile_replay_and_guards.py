"""PyTorch 2.11 contracts for explicit replay, including its first call."""

import inspect

import numpy as np
import pytest
import torch


_MODE = "reduce-overhead"
_scale = 2.0


def _add_one(x):
    return x + 1


def _mul_global(x):
    return x * _scale


class _Scale(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = 2.0

    def forward(self, x):
        return x * self.scale


class _Counted(_Scale):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x * self.scale


@pytest.mark.parametrize("args,kwargs,error,message", [
    ((42,), {}, AssertionError, "A callable function is expected"),
    ((_add_one, "extra"), {}, TypeError, "positional"),
    ((_add_one,), {"bogus_kw": 1}, TypeError, "bogus_kw"),
    ((_Scale(),), {"mode": "bogus"}, RuntimeError, "Unrecognized mode=bogus"),
    ((_add_one,), {"options": {"bogus_option": 1}}, RuntimeError, "Unexpected optimization option"),
    ((_add_one,), {"options": {"triton.cudagraphs": "yes"}}, RuntimeError, "Unexpected type"),
    ((_add_one,), {"options": {"graph_partition": "no"}}, RuntimeError, "Unexpected type"),
    ((_add_one,), {"dynamic": "bogus"}, AssertionError, ""),
    ((_add_one,), {"dynamic": 1}, AssertionError, ""),
    ((_add_one,), {"options": {}, "mode": "default"}, RuntimeError, "Either mode or options"),
])
def test_compile_invalid_arguments(args, kwargs, error, message):
    with pytest.raises(error, match=message):
        torch.compile(*args, **kwargs)


def test_compile_keyword_only_and_decorator():
    params = inspect.signature(torch.compile).parameters
    assert list(params) == ["model", "fullgraph", "dynamic", "backend", "mode", "options", "disable"]
    assert all(params[key].kind == inspect.Parameter.KEYWORD_ONLY for key in list(params)[1:])
    assert torch.compile(mode="lite", dynamic=True)(_add_one) is _add_one
    assert torch.compile(mode="max-autotune-no-cudagraphs")(_add_one) is _add_one
    assert torch.compile(options={"triton.cudagraphs": True})(_add_one) is not _add_one
    assert torch.compile(options={"triton.cudagraphs": False})(_add_one) is _add_one
    assert torch.compile(dynamic=True, options={"graph_partition": False})(_add_one) is _add_one
    assert torch.compile(options={"graph-partition": True, "fallback_random": False})(_add_one) is _add_one
    with pytest.raises(AssertionError):
        torch._dynamo.nonstrict_trace(123)


@pytest.mark.parametrize("kwargs", [{}, {"mode": _MODE}, {"mode": "max-autotune"},
                                    {"options": {"triton.cudagraphs": True}}])
def test_disable_compile_returns_original_function_and_module(kwargs):
    seen = []

    def counted(x):
        seen.append(torch.compiler.is_compiling())
        return x + 1

    model = _Counted().eval()
    fn = torch.compile(counted, disable=True, **kwargs)
    mod = torch.compile(model, disable=True, **kwargs)
    assert fn is counted and mod is model
    assert torch.compile(disable=True, **kwargs)(counted) is counted
    with torch.no_grad():
        for _ in range(4):
            assert fn(torch.ones(2)).tolist() == [2., 2.]
            assert mod(torch.ones(2)).tolist() == [2., 2.]
    assert seen == [False] * 4
    assert model.calls == 4


def _probe(x):
    return x + (1 if torch.compiler.is_compiling() and torch._dynamo.is_compiling()
                and torch.compiler.is_dynamo_compiling() else 0)


class _Probe(torch.nn.Module):
    def forward(self, x):
        return _probe(x)


@pytest.mark.parametrize("target", [_probe, _Probe(), _Probe().eval()])
def test_compiling_includes_first_call_and_restores_context(target):
    run = torch.compile(target, mode=_MODE)
    with torch.no_grad():
        for _ in range(5):
            assert run(torch.zeros(2)).tolist() == [1., 1.]
            assert not torch.compiler.is_compiling()
            assert not torch._dynamo.is_compiling()


@pytest.mark.parametrize("api", [torch.compiler, torch._dynamo])
def test_disable_inside_compiled_call(api):
    seen = []

    def inner(x):
        flag = 10. if api.is_compiling() else 0.
        seen.append(flag)
        return x + flag

    disabled = api.disable(inner)
    assert disabled is not inner

    def outer(x):
        return x * 2 + float(api.is_compiling()) + disabled(x) + float(api.is_compiling()) - 1

    with torch.no_grad():
        run = torch.compile(outer, mode=_MODE)
        assert [run(torch.zeros(2)).tolist() for _ in range(4)] == [[1., 1.]] * 4
    assert seen == [0.] * 4
    assert not api.is_compiling()
    with pytest.raises(AssertionError):
        api.disable(123)
    with pytest.raises(AssertionError):
        api.allow_in_graph(123)


def test_disable_decorator_breaks_module_capture_and_restores_on_error():
    seen = []

    @torch.compiler.disable(recursive=True, reason="Python callback")
    def callback(x):
        seen.append(torch.compiler.is_compiling())
        if len(seen) == 2:
            raise ValueError("callback")
        return x + len(seen)

    class Model(torch.nn.Module):
        def forward(self, x):
            return callback(x) + int(torch.compiler.is_compiling())

    run = torch.compile(Model().eval(), mode=_MODE)
    with torch.no_grad():
        assert run(torch.zeros(1)).item() == 2
        with pytest.raises(ValueError, match="callback"):
            run(torch.zeros(1))
        assert not torch.compiler.is_compiling()
        assert run(torch.zeros(1)).item() == 4
    assert seen == [False] * 3


def test_wrap_numpy_converts_tensor_leaves_and_array_results():
    @torch.compiler.wrap_numpy
    def add(a, b):
        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
        return a + b

    for make in (np.array, torch.tensor):
        result = add(make([1., 2.]), make([3., 4.]))
        assert isinstance(result, torch.Tensor)
        assert result.tolist() == [4., 6.]
        assert result.dtype == (torch.float64 if make is np.array else torch.float32)

    @torch.compiler.wrap_numpy
    def nested(data, *, extra):
        assert isinstance(data["x"][0], np.ndarray)
        return ({"out": np.add(data["x"][0], extra)}, "tag")

    values, tag = nested({"x": [torch.ones(2)]}, extra=torch.ones(2))
    assert tag == "tag"
    assert isinstance(values["out"], torch.Tensor)
    assert values["out"].tolist() == [2., 2.]


@pytest.mark.parametrize("training", [True, False])
def test_original_module_attribute_and_python_counter(training):
    x = torch.tensor([1., 2.])
    with torch.no_grad():
        for cls in (_Scale, _Counted):
            model = cls().train(training)
            run = torch.compile(model, mode=_MODE)
            for i in range(6):
                if i == 3:
                    model.scale = 3.
                assert run(x).tolist() == ([2., 4.] if i < 3 else [3., 6.])
                if cls is _Counted:
                    assert model.calls == i + 1


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("as_function", [True, False])
def test_hooks_on_child_before_and_after_capture(training, as_function):
    child = _Scale()
    model = torch.nn.Sequential(child).train(training)
    seen = []

    def hook(module, inputs, output):
        seen.append(1)
        return output + len(seen)

    with torch.no_grad():
        run = torch.compile((lambda x: model(x)) if as_function else model, mode=_MODE)
        x = torch.ones(1)
        for _ in range(4):
            assert run(x).item() == 2
        handle = child.register_forward_hook(hook)
        pre = child.register_forward_pre_hook(lambda module, inputs: (inputs[0] + 1,))
        try:
            assert [run(x).item() for _ in range(5)] == [5, 6, 7, 8, 9]
        finally:
            pre.remove()
            handle.remove()
        assert seen == [1] * 5
        assert run(x).item() == 2


def test_forward_hook_present_at_compile_time():
    model = _Scale().eval()
    seen = []
    model.register_forward_hook(lambda *_: seen.append(1))
    with torch.no_grad():
        run = torch.compile(model, mode=_MODE)
        for i in range(5):
            run(torch.ones(1))
            assert len(seen) == i + 1


def test_function_global_and_closure_changes(monkeypatch):
    state = {"nested": [2.]}

    def mul(x):
        return x * state["nested"][0]

    monkeypatch.setitem(_mul_global.__globals__, "_scale", 2.)
    with torch.no_grad():
        x = torch.tensor([1., 2., 3.])
        global_run = torch.compile(_mul_global, mode=_MODE)
        closure_run = torch.compile(mul, mode=_MODE)
        for _ in range(3):
            assert global_run(x).tolist() == closure_run(x).tolist() == [2., 4., 6.]
        monkeypatch.setitem(_mul_global.__globals__, "_scale", 3.)
        state["nested"][0] = 5.
        assert global_run(x).tolist() == [3., 6., 9.]
        assert closure_run(x).tolist() == [5., 10., 15.]


def test_python_side_effects_once_per_call():
    seen = []

    def record(x):
        seen.append(1)
        return x + len(seen)

    with torch.no_grad():
        run = torch.compile(record, mode=_MODE)
        assert [run(torch.ones(1)).item() for _ in range(6)] == list(range(2, 8))
    assert len(seen) == 6


def test_cpu_replay_past_device_recording_threshold():
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)

        def forward(self, x):
            return self.lin(x)

    with torch.no_grad():
        for target in (lambda x: x * 2 + 1, Net(), Net().eval()):
            run = torch.compile(target, mode=_MODE)
            for i in range(6):
                x = torch.full((2,), float(i), device="cpu")
                np.testing.assert_allclose(run(x).numpy(), target(x).numpy(), atol=1e-6)
            replay = (run if not isinstance(target, torch.nn.Module)
                      else run._training_replay if target.training else run._replay)
            assert replay.stats["replayed"] >= 4
            assert replay.stats["graph"] == 0


def test_module_class_attribute_and_helper_state():
    class Config:
        bias = 1.

    class Model(torch.nn.Module):
        scale = 2.

        def project(self, x):
            return x * self.scale + Config.bias

        def forward(self, x):
            return self.project(x)

    with torch.no_grad():
        run = torch.compile(Model().eval(), mode=_MODE)
        x = torch.ones(1)
        assert [run(x).item() for _ in range(3)] == [3.] * 3
        Model.scale = 3.
        assert run(x).item() == 4.
        Config.bias = 5.
        assert run(x).item() == 8.


@pytest.mark.parametrize("recursive", [True, False])
def test_disable_recursion_and_direct_call(recursive):
    def child(x):
        return x + int(torch.compiler.is_compiling())

    @torch.compiler.disable(recursive=recursive, reason="boundary")
    def inner(x):
        return child(x) + 10 * int(torch._dynamo.is_compiling())

    def outer(x):
        return inner(x) + 100 * int(torch.compiler.is_compiling())

    with torch.no_grad():
        x = torch.zeros(1)
        assert inner(x).item() == 0
        run = torch.compile(outer, mode=_MODE)
        assert [run(x).item() for _ in range(4)] == [100 if recursive else 101] * 4


def test_compiled_numpy_uses_current_inputs():
    @torch.compiler.wrap_numpy
    def plus_one(a):
        return np.add(a, 1)

    with torch.no_grad():
        run = torch.compile(plus_one, mode=_MODE)
        for i in range(5):
            assert run(torch.tensor([float(i)])).tolist() == [i + 1.]


def test_read_only_function_captures_until_global_changes(monkeypatch):
    with torch.no_grad():
        run = torch.compile(_mul_global, mode=_MODE)
        x = torch.ones(1)
        for _ in range(4):
            assert run(x).item() == 2
        assert run.stats["replayed"] == 2
        monkeypatch.setitem(_mul_global.__globals__, "_scale", 4.)
        assert run(x).item() == 4
