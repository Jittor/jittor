"""Exercise the real ACL providers with a recording SDK, without core/JIT import."""

import ast
from collections.abc import Sequence
import numbers
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest


ROOT = Path(__file__).resolve().parents[4]
KERNELS = ROOT / "backends/acl/kernels"


class _Tensor:
    def __init__(self, shape=(2, 4), dtype="float32"):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype

    def numel(self):
        result = 1
        for size in self.shape:
            result *= size
        return result

    def is_stop_grad(self):
        return True

    def reshape(self, shape):
        return _Tensor(shape, self.dtype)

    def assign(self, other):
        raise AssertionError("provider must not own setitem writeback")

    def _set_transpose_view_of(self, owner, axes):
        self.transpose_owner = owner
        self.transpose_axes = tuple(axes)


@pytest.fixture
def providers(monkeypatch):
    calls = []

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    for name in (
        "jittor",
        "jittor._core",
        "jittor._runtime",
        "jittor.backends",
        "jittor.backends.acl",
        "jittor.backends.acl.kernels",
        "jittor.backends.acl.kernels.ops",
    ):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    native = sys.modules["jittor"]
    native.Var = _Tensor
    native.core = SimpleNamespace(Var=_Tensor, dispatch_context=lambda tensors: ("acl", 0))
    native.flags = SimpleNamespace(no_grad=1)
    native.runtime = SimpleNamespace(use_cuda=1)
    native.ops = SimpleNamespace(arg_reduce=lambda *args: ("indices", "values"))
    # The real module, not a stub. `dispatch.py` gained
    # `from jittor._core.dtypes import ...` at module scope on 2026-09-08, and
    # this fixture -- which loads it by path precisely so a static structure
    # test does not pull the runtime in -- had no `jittor._core` to satisfy it.
    # Every test in this file then failed at setup with
    # `ModuleNotFoundError: No module named 'jittor._core'`, so all 28 of them
    # went from checking ownership to checking nothing. The session report said
    # so ("files this session proved nothing about"); nobody was reading it.
    #
    # `dtypes.py` imports only `typing` at module scope -- its `jittor_core`
    # references are lazy, inside functions -- so loading the real thing costs
    # nothing and keeps the fixture honest about what it is exercising.
    load("jittor._core.dtypes", ROOT / "python/jittor/_core/dtypes.py")
    dispatch = load("jittor._runtime.dispatch", ROOT / "python/jittor/_runtime/dispatch.py")

    def primitive(name):
        def construct(*args, **kwargs):
            calls.append((name, "construct", args, kwargs))

            def execute(*inputs, **options):
                calls.append((name, "execute", inputs, options))
                return _Tensor()

            return execute

        return construct

    for path in (
        KERNELS / "tensor.py",
        KERNELS / "normalization.py",
        KERNELS / "neural.py",
        KERNELS / "install.py",
    ):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom) or not (node.module or "").startswith("ops."):
                continue
            module_name = "jittor.backends.acl.kernels." + node.module
            module = sys.modules.get(module_name)
            if module is None:
                module = ModuleType(module_name)
                monkeypatch.setitem(sys.modules, module_name, module)
            for alias in node.names:
                if alias.name == "ACL_FLOAT_DTYPES":
                    setattr(module, alias.name, ("float16", "bfloat16", "float32"))
                elif alias.name == "single_axis_gather_acl":
                    # This host-only recorder has no real310P placement. The
                    # verified device specialization must decline here.
                    setattr(module, alias.name, lambda *args, **kwargs: None)
                else:
                    setattr(module, alias.name, primitive(alias.name))
    # Conv3d checks a lazily queried SoC capability; load its real host-only
    # owner before neural.py in this package with an intentionally empty path.
    load("jittor.backends.acl.kernels._soc", KERNELS / "_soc.py")
    load("jittor.backends.acl.kernels.ops.linalg_op", KERNELS / "ops/linalg_op.py")
    modules = {}
    for name in ("tensor", "normalization", "neural", "install"):
        module = load("jittor.backends.acl.kernels." + name, KERNELS / (name + ".py"))
        setattr(sys.modules["jittor.backends.acl.kernels"], name, module)
        modules[name] = module
    return SimpleNamespace(native=native, dispatch=dispatch, calls=calls, load=load, **modules)


def test_weightless_rms_registry_shares_units_only_at_the_same_placement(providers, monkeypatch):
    from contextlib import nullcontext

    runtime = sys.modules["jittor._runtime"]
    monkeypatch.setattr(runtime, "step_capture", SimpleNamespace(active=lambda: False), raising=False)
    monkeypatch.setitem(sys.modules, "jittor._core.var", SimpleNamespace(
        device_scope_like=lambda x, **kwargs: nullcontext()))
    monkeypatch.setattr(providers.native, "no_grad", nullcontext, raising=False)
    providers.install.install()
    calls = []
    x = _Tensor((3, 32))
    x.device_id = 0

    def ones(shape, dtype):
        unit = _Tensor(shape, dtype)
        unit.device_id = x.device_id
        unit.location = lambda: "device"
        unit.stop_grad = lambda: unit
        return unit

    def weighted(operation, value, unit, epsilon):
        calls.append(operation)
        assert value is x and unit.is_stop_grad() and unit.shape == (value.shape[-1],)
        assert unit.dtype == x.dtype and unit.device_id == value.device_id
        assert epsilon == 1e-6
        return unit

    dispatch = providers.dispatch
    monkeypatch.setattr(providers.native, "ones", ones, raising=False)
    monkeypatch.setattr(dispatch, "try_dispatch", weighted)
    inference = dispatch.registered_kernel("nn.rms_norm.weightless.inference", "acl")
    training = dispatch.registered_kernel("nn.rms_norm.weightless.training", "acl")
    first = inference(x)
    monkeypatch.setattr(providers.native.flags, "no_grad", 0)
    assert training(x) is first
    assert calls == ["nn.rms_norm.inference", "nn.rms_norm.training"]

    x.device_id = 1
    other = training(x)
    assert other is not first
    x.dtype = "float16"
    assert training(x) is not other
    x.dtype = "float32"
    runtime.step_capture.active = lambda: True
    assert training(x) is not other
    runtime.step_capture.active = lambda: False
    assert training(x) is other
    other.location = lambda: "cpu"
    assert training(x) is not other
    for width in range(100, 145):
        x.shape = (3, width)
        training(x)
    assert len(providers.normalization._RMS_UNITS) <= 32


@pytest.mark.parametrize("shape,dtype,epsilon", [
    ((), "float32", 1e-6), ((0, 2), "float32", 1e-6), ((2,), "int32", 1e-6),
    ((2,), "float16", 0.0), ((2,), "float16", float("nan")),
])
def test_acl_weightless_rms_rejects_before_allocation(providers, shape, dtype, epsilon):
    assert providers.normalization._rms_norm_weightless_acl(_Tensor(shape, dtype), epsilon) is None
    assert not providers.normalization._RMS_UNITS


def test_acl_install_publishes_real_owners_idempotently_without_facade_writes(providers):
    before = vars(providers.native).copy()
    providers.install.install()
    first = providers.dispatch._kernels.copy()
    providers.install.install()
    assert providers.dispatch._kernels == first
    assert vars(providers.native) == before
    assert providers.calls == []
    operations = [operation for operation, _ in providers.install.KERNELS]
    assert len(operations) == len(set(operations)), "duplicate ACL registrations"
    # A literal count is the canary that a new registration was deliberate.
    # The duplicate check above catches a name registered twice, but not a
    # kernel that appears because an import side effect grew the table.
    # 59: +nn.sdpa_decode, +nn.fused_attention_gqa, +nn.dropout, +nn.neox_rope.inference, +nn.rms_norm.training, +nn.silu_and_mul.split, +tensor.chunk_last_dim.
    # 103: +tensor.scatter_reduce, +tensor.index_add.
    # 104: +nn.torch_cross_entropy.
    # 105: +nn.add_rms_norm.training.
    # 107: +tensor.cummax, +tensor.cumprod.
    # 109: +nn.rms_norm.weightless.{inference,training}.
    # 110: +linalg.trace.
    # 111: +conv_transpose3d.
    # 115: +linalg.svd_reduced, +linalg.svd_full, +linalg.svd_values, +linalg_solve.
    assert len(operations) == 115, "ACL kernel count changed; update deliberately"
    assert len(first) == len(operations)
    assert providers.dispatch.registered_kernel("conv3d", "acl") is providers.neural.conv3d_acl
    assert providers.dispatch.registered_kernel("conv_transpose2d", "acl") is providers.neural.conv_transpose2d_acl
    assert providers.dispatch.registered_kernel("conv_transpose3d", "acl") is providers.neural.conv_transpose3d_acl
    for operation, implementation in providers.install.KERNELS:
        assert providers.dispatch.registered_kernel(operation, "acl") is implementation
        assert implementation.__module__.startswith("jittor.backends.acl.kernels.") or (
            operation in ("nn.scaled_dot_product_attention", "nn.sdpa_decode", "nn.fused_attention_gqa")
        )


def test_acl_rejection_does_not_reenter_native_dispatch(providers):
    x = _Tensor()
    assert providers.tensor.getitem_acl(x, 0, return_x=True) is None
    assert providers.tensor.setitem_acl(x, 0, x, reduce="add") is None
    assert providers.tensor.arg_reduce_acl(_Tensor(dtype="float64"), "max", 0) is None
    assert providers.tensor._roll_acl(_Tensor(dtype="float64"), 1) is None
    assert providers.tensor._split_acl(x, 0) is None
    assert providers.neural.resize_acl(x, (2, 2), mode="bilinear") is None
    assert providers.neural._silu_acl(_Tensor(dtype="float64")) is None
    assert providers.neural.softmax_acl(x, zero_all_neg_inf=True) is None
    assert providers.normalization.layer_norm_acl(x, (4,), 1, 0, 1e-5) is None
    assert providers.calls == []
    providers.install.install()
    assert providers.dispatch.select_kernel("nn.softmax", x, dim=-1) is providers.neural.softmax_acl
    assert providers.dispatch.select_kernel("nn.softmax", x, dim=-1, zero_all_neg_inf=True) is None


@pytest.mark.parametrize("dtype,runner", [
    ("float16", "SiLUACL"),
    ("float32", "SiLUACL"),
    ("bfloat16", "SwishACL"),
])
@pytest.mark.parametrize("no_grad", [0, 1])
def test_acl_silu_routes_supported_dtypes_with_and_without_grad(providers, dtype, runner, no_grad, monkeypatch):
    monkeypatch.setattr(providers.native.flags, "no_grad", no_grad)
    source = _Tensor(dtype=dtype)
    result = providers.neural._silu_acl(source)
    assert result is not None
    assert providers.calls == [
        (runner, "construct", (), {}),
        (runner, "execute", (source,), {}),
    ]


def test_acl_setitem_returns_result_and_arg_reduce_uses_unwrapped_kernel(providers):
    x = _Tensor()
    result = providers.tensor.setitem_acl(x, 0, _Tensor((4,)))
    assert result is not x
    assert providers.calls[-1][0:2] == ("SetItemACL", "execute")
    providers.calls.clear()
    providers.tensor.arg_reduce_acl(x, "max", 1)
    assert providers.calls[0][0:2] == ("ArgReduceACL", "construct")
    assert providers.calls[0][2] == (providers.native.ops.arg_reduce,)


def test_acl_registered_call_preserves_operator_error(providers, monkeypatch):
    providers.install.install()

    def failed(*args):
        raise RuntimeError("recorded ACL allocation failure")

    monkeypatch.setattr(providers.tensor, "TriuACL", failed)
    with pytest.raises(RuntimeError, match="recorded ACL allocation failure"):
        providers.dispatch.try_dispatch("tensor.triu", _Tensor(), 0)


def test_acl_matrix_transpose_flags_reach_the_shared_provider(providers):
    x = _Tensor((2, 4, 4))
    providers.neural.bmm_acl(x, x, trans_a=False, trans_b=True)
    assert providers.calls[0] == ("BmmACL", "construct", (True,), {})
    providers.calls.clear()
    providers.neural.matmul_acl(x, x, trans_b=True)
    assert providers.calls[0] == ("MatmulACL", "construct", (True,), {})


@pytest.mark.parametrize(
    "dtype,dilation,return_indices,op",
    [
        ("float32", None, False, "minimum"),
        ("float64", None, False, "maximum"),
        ("int32", None, False, "mean"),
        ("float32", 2, False, "maximum"),
        ("float32", (1, 2), False, "maximum"),
        ("float32", None, True, "mean"),
    ],
)
def test_acl_pool_declines_unsupported_semantics(providers, dtype, dilation, return_indices, op):
    x = _Tensor((1, 2, 5, 5), dtype)
    result = providers.neural.pool_acl(x, 3, 2, 1, dilation, return_indices, True, True, op)
    assert result is None
    assert providers.calls == []


@pytest.mark.parametrize(
    "size,kernel,stride,padding,ceil_mode,expected",
    [
        (3, 2, 2, 1, True, 2),
        (3, 1, 3, 0, True, 1),
        (5, 3, 2, 1, False, 3),
        (4, 3, 2, 1, True, 3),
    ],
)
@pytest.mark.parametrize("op", ["maximum", "mean"])
def test_acl_pool_uses_canonical_output_geometry(
    providers, monkeypatch, size, kernel, stride, padding, ceil_mode, expected, op
):
    geometry_source = (ROOT / "python/jittor/nn/functional/pooling/average.py").read_text(encoding="utf-8")
    geometry = next(
        node
        for node in ast.parse(geometry_source).body
        if isinstance(node, ast.FunctionDef) and node.name == "_pool_output_size"
    )
    geometry_namespace = {}
    exec(
        compile(ast.get_source_segment(geometry_source, geometry), "<pool_geometry>", "exec"),
        geometry_namespace,
    )
    actual_geometry = geometry_namespace["_pool_output_size"]
    geometry_calls = []

    def record_geometry(*args):
        geometry_calls.append(args)
        return actual_geometry(*args)

    for name in ("jittor.nn", "jittor.nn.functional", "jittor.nn.functional.pooling",
                 "jittor.nn.functional.pooling.average"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    sys.modules["jittor.nn.functional.pooling.average"]._pool_output_size = record_geometry

    class Function:
        def __call__(self, *args):
            return self.execute(*args)

    providers.native.Function = Function
    launches = []

    def record_pool(name, inputs, output_dtypes, output_shapes, attributes):
        launches.append((name, output_shapes, attributes))
        return [_Tensor(shape, dtype) for shape, dtype in zip(output_shapes, output_dtypes)]

    pool_source = (KERNELS / "ops/pool_op.py").read_text(encoding="utf-8")
    pool_tree = ast.parse(pool_source)
    pool_tree.body = [node for node in pool_tree.body
                      if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                      and node.name in {"PoolACL", "_output_size_fn", "_pool_program"}]

    def record_program(name, input_count, output_count, attributes):
        return name, attributes

    def record_emit(program, inputs, output_dtypes, output_shapes):
        return record_pool(program[0], inputs, output_dtypes, output_shapes, program[1])

    namespace = {"jt": providers.native, "acl_program": record_program,
                 "acl_emit": record_emit, "_POOL_PROGRAMS": {}, "_pool_output_size": None,
                 # The stripped AST keeps only PoolACL's geometry path; the
                 # SoC gate stays open so the canonical launch is what runs.
                 "kernel_available": lambda *_args, **_kwargs: True}
    exec(compile(pool_tree, "<actual_pool_acl>", "exec"), namespace)
    monkeypatch.setattr(providers.neural, "PoolACL", namespace["PoolACL"])
    value = _Tensor((1, 2, size, size))
    result = providers.neural.pool_acl(
        value, kernel, stride, padding, (1, 1), False, ceil_mode, False, op
    )
    assert result.shape == (1, 2, expected, expected)
    assert geometry_calls == [(size, kernel, stride, padding, ceil_mode)] * 2
    assert launches[0][0] == ("Maxpool" if op == "maximum" else "Avgpool")
    assert launches[0][2]["countIncludePad"] is False


@pytest.mark.parametrize(
    "shape,dims,expected,axes",
    [
        ((2, 3, 4), (), (4, 3, 2), (2, 1, 0)),
        ((2, 3, 4), ((2, 0, 1),), (4, 2, 3), (2, 0, 1)),
        ((2, 3, 4), ([2, 0, 1],), (4, 2, 3), (2, 0, 1)),
        ((2, 3, 4), (2, 0, 1), (4, 2, 3), (2, 0, 1)),
        ((2, 3, 4), (0, 2), (4, 3, 2), (2, 1, 0)),
        ((2, 3, 4), (-1, -2), (2, 4, 3), (0, 2, 1)),
        ((2, 3, 4), ((-1, 0, 1),), (4, 2, 3), (2, 0, 1)),
        ((2, 3), ((0, 1),), (2, 3), (0, 1)),
        ((2, 3), (0, 1), (3, 2), (1, 0)),
        ((2, 3), (-1, -2), (3, 2), (1, 0)),
    ],
)
def test_acl_transpose_argument_forms_reach_the_core_op_normalised(
    providers, shape, dims, expected, axes
):
    """The public ``transpose`` entry owns every argument form on this backend.

    ACL used to override ``tensor.transpose`` with a ``jt.code`` CodeOp. The
    core ``transpose`` op is a single ``aclnnPermute`` here now (the
    ``transpose`` row of ``acl_ops`` in ``backends/acl/src/acl_op_exec.cc``),
    so the provider registers nothing and the adapter in ``_core/var.py`` is
    the only thing between a caller's axes and the op. What has to hold is
    that it reaches the op with a *normalised* permutation -- no negative
    axes, no two-axis swap form, no empty tuple -- because the op's own
    ``infer_shape`` rejects everything but a complete permutation, and that
    the provider does not silently reclaim the entry.
    """
    assert "tensor.transpose" not in {
        name for name, _ in providers.install.KERNELS
    }
    assert not hasattr(providers.tensor, "transpose_acl")

    launches = []

    def record_transpose(value, dim):
        launches.append((value, tuple(dim)))
        return _Tensor([value.shape[axis] for axis in dim], value.dtype)

    source = (ROOT / "python/jittor/_core/var.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    namespace = {
        "Sequence": Sequence,
        "NanoVector": tuple,
        "Var": _Tensor,
        "numbers": numbers,
        "ori_int": int,
        # ``_core/var.py`` reads this module-level constant (``(0).__class__``)
        # inside the functions below; only the FunctionDefs are exec'd here.
        "_pyint": int,
        "_try_dispatch": providers.dispatch.try_dispatch,
        "origin_transpose": record_transpose,
    }
    for name in ("_transpose_axis", "_transpose_permutation", "transpose"):
        definition = next(
            node for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
        exec(
            compile(ast.get_source_segment(source, definition),
                    "<actual_transpose_entry>", "exec"),
            namespace,
        )

    providers.install.install()
    value = _Tensor(shape)
    result = namespace["transpose"](value, *dims)

    assert result.shape == expected
    assert result.transpose_owner is value
    assert result.transpose_axes == axes
    #: One core op, reached with the normalised permutation and nothing else.
    assert launches == [(value, axes)]


def test_acl_compiler_no_longer_contains_python_replacement_installer():
    source = (ROOT / "backends/acl/__init__.py").read_text(encoding="utf-8")
    assert "def change_function" not in source
    assert "def warp" not in source
    assert "jt.nn." not in source
    for name in ("tensor", "neural", "normalization"):
        tree = ast.parse((KERNELS / (name + ".py")).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                assert not any(
                    isinstance(child, (ast.FunctionDef, ast.ClassDef)) for child in node.body
                ), node.name
