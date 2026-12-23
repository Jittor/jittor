"""Record actual ACL Python builders without importing the Jittor runtime."""

import importlib.util
import sys
import types

from _helpers.paths import REPO_ROOT


OPS = REPO_ROOT / "backends/acl/kernels/ops"


def build_pipeline(monkeypatch):
    class Tensor:
        def __init__(self, shape, dtype="float32", *, device_id=None, placement_backend=-1):
            self.shape, self.dtype = tuple(shape), dtype
            self.device_id = jt.current_device() if device_id is None else device_id
            self.placement_backend = placement_backend

        @property
        def ndim(self):
            return len(self.shape)

        def __len__(self):
            return len(self.shape)

        def numel(self):
            import math

            return math.prod(self.shape)

        def cast(self, dtype):
            return Tensor(self.shape, dtype, device_id=self.device_id,
                          placement_backend=self.placement_backend)

    calls = []
    jt = types.ModuleType("jittor")
    jt.Function = object
    jt.flags = types.SimpleNamespace(no_grad=0, device_id=0)
    jt.current_device = lambda: jt.flags.device_id
    placement = types.SimpleNamespace(tensor=None, construction=None)

    def swap_placement(field, value):
        previous = getattr(placement, field)
        setattr(placement, field, value)
        return previous

    jt.core = types.SimpleNamespace(
        _current_tensor_placement=lambda: placement.tensor,
        _set_tensor_placement=lambda backend, device: swap_placement("tensor", (backend, device)),
        _reset_tensor_placement=lambda value: swap_placement("tensor", value),
        _set_construction_placement=lambda backend, device: swap_placement(
            "construction", (backend, device)
        ),
        _restore_construction_placement=lambda value: swap_placement("construction", value),
    )

    def empty(shape, dtype="float32"):
        if placement.construction is None:
            return Tensor(shape, dtype)
        backend, device = placement.construction
        assert jt.current_device() == device
        return Tensor(shape, dtype, device_id=device, placement_backend=backend)

    jt.empty = jt.zeros = empty

    def code(*args, **kwargs):
        if args:
            kwargs["inputs"] = args[2]
        calls.append(kwargs)
        return kwargs.get("outputs") or [
            Tensor(shape, dtype) for shape, dtype in zip(args[0], args[1])
        ]

    jt.code = code
    monkeypatch.setitem(sys.modules, "jittor", jt)
    compiler = types.ModuleType("jittor.compiler")
    jt.compiler = compiler
    monkeypatch.setitem(sys.modules, compiler.__name__, compiler)
    utils = types.ModuleType("jittor_utils")
    utils.env_or_try_find = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "jittor_utils", utils)
    dtypes = types.ModuleType("jittor._core.dtypes")
    dtypes.dtype_name = str
    dtypes.is_dtype = lambda value: isinstance(value, str)
    monkeypatch.setitem(sys.modules, dtypes.__name__, dtypes)
    package = types.ModuleType("acl_attribute_pipeline")
    # Mirror the real jittor.backends.acl.kernels package: ``ops`` is the
    # subpackage the op files live in, so their ``from .._soc import ...``
    # resolves to a real file in this fixture's path instead of escaping the
    # top level.
    package.__path__ = [str(OPS.parent)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    ops_package = types.ModuleType(package.__name__ + ".ops")
    ops_package.__path__ = [str(OPS)]
    monkeypatch.setitem(sys.modules, ops_package.__name__, ops_package)

    def load_source(qualified, path):
        spec = importlib.util.spec_from_file_location(qualified, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, qualified, module)
        spec.loader.exec_module(module)
        return module

    def load(name):
        qualified = ops_package.__name__ + "." + name
        if qualified in sys.modules:
            return sys.modules[qualified]
        if name == "flashattention_op":
            # Resolve the actual placement helper locally even when this test
            # runs alone. A fresh module binds the current recording runtime.
            python_root = REPO_ROOT / "python/jittor"
            dispatch = "jittor._runtime.dispatch"
            if dispatch not in sys.modules:
                load_source(dispatch, python_root / "_runtime/dispatch.py")
            load_source("jittor.ops.concatenation", python_root / "ops/concatenation.py")
        return load_source(qualified, OPS / (name + ".py"))

    # Register imports through monkeypatch so each test restores the full module table.
    for name in ("acl_data", "_attributes", "_code"):
        load(name)
    return load, Tensor, calls
