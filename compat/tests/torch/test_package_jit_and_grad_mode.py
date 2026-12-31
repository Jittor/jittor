"""torch.package, eager JIT and grad-mode contracts from PyTorch 2.11."""

import inspect
import io
import pickle

import pytest
import torch
import torch.package as package


def test_package_loaders_interpret_bytes_independently_of_writer():
    buffer = io.BytesIO()
    payload = {"a": [1, 2]}
    with package.PackageExporter(buffer) as exporter:
        exporter.save_binary("p", "payload.pkl", pickle.dumps(payload))
        exporter.save_binary("p", "invalid", b"h\xff.")  # missing pickle memo entry 255
        exporter.save_text("p", "note.txt", "hello")
        exporter.save_pickle("p", "obj", {"a": 1})
    buffer.seek(0)
    importer = package.PackageImporter(buffer)
    assert importer.load_pickle("p", "payload.pkl") == payload
    assert importer.load_binary("p", "obj")[:4] == b"\x80\x03}q"
    for name in ("note.txt", "invalid"):
        with pytest.raises(pickle.UnpicklingError):
            importer.load_pickle("p", name)


@pytest.mark.parametrize("loader", ["load_text", "load_binary", "load_pickle"])
def test_package_missing_resource_and_missing_package(loader):
    buffer = io.BytesIO()
    with package.PackageExporter(buffer) as exporter:
        exporter.save_text("p.q", "note.txt", "hello")
    buffer.seek(0)
    read = getattr(package.PackageImporter(buffer), loader)
    for name in ("p", "p.q"):
        with pytest.raises(RuntimeError, match="failed locating file") as error:
            read(name, "absent.txt")
        assert type(error.value) is RuntimeError
    with pytest.raises(ModuleNotFoundError, match="nope") as error:
        read("nope", "note.txt")
    assert type(error.value) is ModuleNotFoundError


def _add_one(x):
    return x + 1


def _tracing_branch(x):
    return x + (1.0 if torch.jit.is_tracing() else 0.0)


def _c_tracing_branch(x):
    return x + (1.0 if torch._C._is_tracing() else 0.0)


def _scripting_branch(x):
    return x + (1.0 if torch.jit.is_scripting() else 0.0)


class _Branch(torch.nn.Module):
    def forward(self, x):
        return _scripting_branch(x)

    def other(self, x):
        return _tracing_branch(x)


def _assert_eager():
    assert torch.jit.is_scripting() is False
    assert torch.jit.is_tracing() is False
    assert torch._C._is_tracing() is False


def test_jit_state_for_functions_modules_and_indirect_calls():
    _assert_eager()
    x = torch.ones(2)
    for fn in (_tracing_branch, _c_tracing_branch):
        traced = torch.jit.trace(fn, x, check_trace=False)
        assert traced(x).tolist() == [2.0, 2.0]
        assert fn(x).tolist() == [1.0, 1.0]
    mod = _Branch()
    for obj in (_scripting_branch, mod):
        scripted = torch.jit.script(obj)
        assert scripted(x).tolist() == [2.0, 2.0]
        assert obj(x).tolist() == [1.0, 1.0]
    traced_mod = torch.jit.trace_module(mod, {"other": (x,)}, check_trace=False)
    assert traced_mod.other(x).tolist() == [2.0, 2.0]
    assert mod.other(x).tolist() == [1.0, 1.0]
    _assert_eager()


def test_jit_nested_modes_restore_on_return_and_error():
    @torch.jit.script_if_tracing
    def inner(x):
        return x + (1.0 if torch.jit.is_scripting() and not torch.jit.is_tracing() else 0.0)

    def outer(x):
        return _tracing_branch(inner(x))

    def fail(x):
        assert torch.jit.is_tracing()
        raise ValueError("trace failed")

    x = torch.ones(1)
    assert outer(x).item() == 1.0
    assert torch.jit.trace(outer, x, check_trace=False)(x).item() == 3.0
    with pytest.raises(ValueError, match="trace failed"):
        torch.jit.trace(fail, x, check_trace=False)
    _assert_eager()


def test_jit_explicit_check_trace_guard():
    # The eager shim cannot compare a recorded graph against a second run.
    x = torch.ones(1)
    for fn, target, inputs in ((torch.jit.trace, _add_one, x),
                               (torch.jit.trace_module, _Branch(), {"forward": (x,)})):
        with pytest.raises(NotImplementedError, match="check_trace"):
            fn(target, inputs, None, True)
        with pytest.raises(NotImplementedError, match="check_trace"):
            fn(target, inputs, check_trace=True)
        with pytest.raises(TypeError):
            fn(target, inputs, None, False, check_trace=False)
        assert callable(fn(target, inputs, None, False))


def test_jit_invalid_entry_arguments():
    x = torch.ones(2)
    mod = _Branch()
    for fn, args in ((torch.jit.trace, (_add_one, x)), (torch.jit.script, (_add_one,)),
                     (torch.jit.trace_module, (mod, {"forward": (x,)}))):
        with pytest.raises(TypeError):
            fn()
        with pytest.raises(TypeError, match="bogus"):
            fn(*args, bogus=1)
    for obj in (None, 123, "abc"):
        with pytest.raises(TypeError):
            torch.jit.script(obj)
    with pytest.raises(RuntimeError):
        torch.jit.trace(None, x)
    with pytest.raises(TypeError):
        torch.jit.trace(_add_one)
    with pytest.raises(TypeError):
        torch.jit.trace(_add_one, 42)
    with pytest.raises(TypeError):
        torch.jit.trace(_add_one, x, example_kwarg_inputs=42)
    with pytest.raises(RuntimeError):
        torch.jit.trace(_add_one, (42,), check_trace=False)
    with pytest.raises(RuntimeError):
        torch.jit.trace(mod)
    with pytest.raises(AttributeError):
        torch.jit.trace(mod.other, x, check_trace=False)
    for obj, inputs in ((123, {}), (mod, 123), (mod, {"nope": (x,)})):
        with pytest.raises(AttributeError):
            torch.jit.trace_module(obj, inputs)


def test_jit_dict_output_and_keyword_examples():
    def returns_dict(x):
        return {"sum": x + 1}

    x = torch.ones(1)
    with pytest.raises(RuntimeError, match="dict"):
        torch.jit.trace(returns_dict, x, check_trace=False)
    with pytest.raises(RuntimeError, match="dict"):
        torch.jit.trace(lambda t: (t, returns_dict(t)), x, check_trace=False)
    with pytest.raises(RuntimeError):
        torch.jit.trace(lambda t: None, x, check_trace=False)
    result = torch.jit.trace(returns_dict, x, check_trace=False, strict=False)
    assert result(x)["sum"].item() == 2.0
    traced = torch.jit.trace(_add_one, example_kwarg_inputs={"x": x}, check_trace=False)
    assert traced(x).item() == 2.0
    _assert_eager()


def test_jit_decorators_and_annotate_keywords():
    class MissingReturn:
        def apply(self, x):
            pass

    with pytest.raises(RuntimeError, match="class"):
        torch.jit.interface(123)
    with pytest.raises(RuntimeError, match="return type"):
        torch.jit.interface(MissingReturn)
    with pytest.raises(RuntimeError, match="bool"):
        torch.jit.ignore(123)
    with pytest.raises(RuntimeError, match="bool"):
        torch.jit.ignore(drop="x")
    for decorator in (torch.jit.unused, torch.jit.export):
        with pytest.raises(AttributeError):
            decorator(123)
    for decorator in (torch.jit.ignore, torch.jit.ignore(), torch.jit.unused, torch.jit.export):
        def fn(x):
            return x

        assert decorator(fn) is fn
    assert torch.jit.annotate(int, 3) == 3
    assert torch.jit.annotate(the_type=int, the_value=3) == 3
    with pytest.raises(TypeError):
        torch.jit.annotate(type=int, value=3)


def _state():
    return torch.is_grad_enabled(), torch.is_inference_mode_enabled()


@pytest.mark.parametrize("name,args,expected", [
    ("no_grad", (), (False, False)),
    ("enable_grad", (), (True, False)),
    ("inference_mode", (), (False, True)),
    ("set_grad_enabled", (False,), (False, False)),
])
def test_grad_mode_class_identity_subclass_and_decorator(name, args, expected):
    import torch.autograd.grad_mode as grad_mode

    cls = getattr(torch, name)
    assert isinstance(cls, type)
    assert cls.__module__ == "torch.autograd.grad_mode"
    assert getattr(grad_mode, name) is getattr(torch.autograd, name) is cls
    assert not hasattr(torch.autograd, "is_grad_enabled")

    class Derived(cls):
        pass

    with torch.set_grad_enabled(not expected[0]):
        for factory in (cls, Derived):
            ctx = factory(*args)
            assert isinstance(ctx, factory) and isinstance(ctx, cls)
            with ctx:
                assert _state() == expected
            assert _state() == (not expected[0], False)
        wrapped = cls(*args)(_state)
        assert _state() == (not expected[0], False)
        assert wrapped() == expected
        if not args:
            assert cls(_state)() == expected
        assert _state() == (not expected[0], False)


@pytest.mark.parametrize("arg", [1, 0, "x", None])
def test_grad_mode_invalid_inputs_do_not_toggle_state(arg):
    before = _state()
    with pytest.raises(TypeError, match="bool"):
        torch.set_grad_enabled(arg)
    for cls in (torch.no_grad, torch.enable_grad, torch.inference_mode):
        if arg is None and cls is torch.no_grad:
            with pytest.raises(TypeError):
                cls(arg)
        elif arg is None and cls is torch.enable_grad:
            assert isinstance(cls(orig_func=None), cls)
        else:
            obj = cls(arg)
            assert inspect.isfunction(obj)
            with pytest.raises(TypeError):
                with obj:
                    pytest.fail("decorator used as a context manager")
        assert _state() == before


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("enable", [torch.enable_grad, lambda: torch.set_grad_enabled(True)])
def test_inference_prevents_recording_even_when_grad_enabled(device, enable):
    x = torch.tensor([1.0, 2.0], requires_grad=True, device=device)
    with torch.inference_mode():
        control = x * 2.0
        assert control.is_inference() and not control.requires_grad and control.grad_fn is None
        with enable():
            assert _state() == (True, True)
            for z in (x + 1.0, x * 2.0, x.sum(), x.sin()):
                assert z.device.type == device
                assert z.is_inference() and not z.requires_grad and z.grad_fn is None
                with pytest.raises(RuntimeError):
                    z.sum().backward()
                assert x.grad is None
            with torch.no_grad():
                assert _state() == (False, True)
            with pytest.raises(ValueError):
                with torch.inference_mode(False):
                    assert _state() == (True, False)
                    assert (x * 2.0).requires_grad
                    raise ValueError
            assert _state() == (True, True)
            assert not (x * 2.0).requires_grad
        assert _state() == (False, True)
    assert _state() == (True, False)
    assert x.requires_grad
    (x * 2.0).sum().backward()
    assert x.grad.tolist() == [2.0, 2.0]
