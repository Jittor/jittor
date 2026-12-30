"""Host-only contracts for optional ACL routing and native indexing ownership."""

import ast
import numbers
from contextlib import nullcontext
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[3]


def definitions(relative, names=None, **namespace):
    from jittor._core.dtypes import dtype_name
    namespace.setdefault("_jittor_dtype_name", dtype_name)
    namespace.setdefault("_numbers", numbers)
    path = ROOT / "python" / "jittor" / relative
    tree = ast.parse(path.read_text(encoding="utf8"))
    # Keep the module-level constants the surviving functions read.
    #
    # Only FunctionDef nodes used to survive the filter below, so every
    # module-level assignment in the source file was dropped -- and
    # `ops/indexing.py` has two its functions depend on: `_jt = None` (the
    # cached module, read before falling back to `_jittor()`) and
    # `_PYINT = (0).__class__`. Each one raised `NameError` from inside a
    # function that otherwise worked, and naming them here one at a time would
    # break again the next time the source file gained a constant.
    #
    # Only assignments whose value is self-contained are carried over: a
    # literal, or a constant expression over names this namespace already
    # provides. Anything reaching for a name the host did not inject is left
    # out, which is what keeps the stand-ins the caller passed in charge.
    def _is_self_contained(node):
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id not in namespace:
                return False
            if isinstance(sub, (ast.Call, ast.Await)):
                return False
        return True

    carried = []
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id.startswith("__"):
            continue
        if target.id in namespace or not _is_self_contained(node.value):
            continue
        carried.append(node)
    tree.body = carried + [node for node in tree.body
                           if isinstance(node, ast.FunctionDef)
                           and (names is None or node.name in names)]
    if names is not None:
        assert {node.name for node in tree.body
                if isinstance(node, ast.FunctionDef)} == names, (path, names)
    # Local imports must use the same injected host stand-ins as former globals.
    class InjectedImports(ast.NodeTransformer):
        def visit_Import(self, node):
            node.names = [alias for alias in node.names
                          if (alias.asname or alias.name) not in namespace]
            return node if node.names else None
    tree = InjectedImports().visit(tree)
    exec(compile(tree, str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


class IndexingRouting(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.native_calls = []
        self.cascades = []
        self.provider_result = None
        native_calls, cascades = self.native_calls, self.cascades

        class Var:
            def __init__(self, source="input", parent=None, dtype="float32"):
                self.source, self.parent, self.dtype = source, parent, dtype
                self.ndim, self.shape = 2, [2, 2]
                self.assignments = []
                self.casts = []
                self.where_calls = 0
                self.view = None

            def cast(self, dtype):
                self.casts.append(dtype)
                return Var("cast", dtype=dtype)

            def stop_grad(self):
                self.stopped = True
                return self

            def getitem(self, slices, return_x=None):
                native_calls.append(("get", self, slices, return_x))
                result = Var("native_getitem", parent=self)
                return result if return_x is None else (result, self)

            def setitem(self, slices, value, reduce=None):
                native_calls.append(("set", self, slices, value, reduce))
                return Var("native_setitem")

            def _needs_cascade_setitem(self):
                return self.parent is not None

            # 5.02: the tensor-level index records the view it created, and a
            # recorded view is what makes the ancestry walk unnecessary.
            def _set_view_of(self, base, slices):
                self.view = (base, slices)
                return self

            def _is_view(self):
                return self.view is not None

            def check_cascade_setitem(self, result):
                if result.source != "native_setitem":
                    raise AssertionError("native cascade received a foreign producer")
                cascades.append((self, result))
                return self.assign(result)

            def assign(self, result):
                self.assignments.append(result)
                return self

            def where(self):
                self.where_calls += 1
                return (Var("row", dtype="int64"), Var("column", dtype="int64"))

        self.Var = Var
        self.jt = SimpleNamespace(Var=Var, array=lambda value, dtype: Var("scalar", dtype=dtype),
                                  flags=SimpleNamespace(no_grad=False))

        def dispatch(operation, *args):
            self.calls.append((operation, args))
            return self.provider_result

        # 6ae82f2b: the module reads the cached ``_jt`` (falling back to a real
        # ``import jittor``) instead of a ``jt`` global, so the stand-in has
        # to be injected under that name for the stub Var to be the one
        # patched.
        self.owner = definitions("ops/indexing.py", Var=Var, jt=self.jt, _jt=self.jt, np=np,
                                 try_dispatch=dispatch,
                                 dispatch_context=lambda *args: SimpleNamespace(backend="cpu"),
                                 _native_var_getitem=Var.getitem,
                                 _native_var_setitem=Var.setitem)
        self.owner.install_var_indexing()
        self.jt.getitem = self.owner.var_getitem
        self.jt.setitem = self.owner.var_setitem

    def test_root_var_and_indexing_keep_explicit_function_identities(self):
        self.assertIs(self.jt.getitem, self.Var.getitem)
        self.assertIs(self.jt.setitem, self.Var.setitem)
        self.assertIs(self.Var.__getitem__, self.owner.getitem)
        self.assertIs(self.Var.__setitem__, self.owner.setitem)
        self.assertIs(self.Var.slice_var, self.owner.getitem)

    def test_setitem_returns_a_result_and_assignment_writes_back(self):
        x = self.Var()
        self.provider_result = self.Var("acl_setitem")
        result = self.jt.setitem(x, slice(None), 7)
        self.assertIs(result, self.provider_result)
        self.assertEqual(x.assignments, [])
        x[:, :] = 7
        self.assertEqual(x.assignments, [result])
        self.assertEqual(self.cascades, [])
        self.assertEqual(self.native_calls, [])

    def test_integer_getters_and_held_chain_assignment_keep_native_producers(self):
        self.provider_result = self.Var("acl_result")
        x = self.Var()
        for getter in (lambda: self.jt.getitem(x, 0), lambda: x.getitem((0,)),
                       lambda: x[0]):
            view = getter()
            self.assertEqual(view.source, "native_getitem")
            view[:, :] = 3
        # Integer getters keep the native producer. Writes are now provider
        # results published through assign; native holder/view ownership handles
        # propagation, rather than this Python layer walking ancestors.
        self.assertEqual([name for name, _ in self.calls], ["tensor.setitem"] * 3)
        for _, args in self.calls:
            target, slices, value, reduce = args
            self.assertEqual(target.source, "native_getitem")
            self.assertEqual(target.assignments, [self.provider_result])
            self.assertEqual(slices, (slice(None), slice(None)))
            self.assertEqual(value, 3)
            self.assertIsNone(reduce)
        self.assertEqual(self.cascades, [])
        self.assertIsNone(self.jt.getitem(x, 0).view)
        self.assertEqual(x[0].view, (x, 0))

    def test_return_x_and_reduction_overloads_bypass_optional_provider(self):
        self.provider_result = self.Var("acl_result")
        x = self.Var()
        result, original = x.getitem(slice(None), 1)
        self.assertIs(original, x)
        self.assertEqual(result.source, "native_getitem")
        result = x.setitem(slice(None), 2, "add")
        self.assertEqual(result.source, "native_setitem")
        self.assertEqual(self.native_calls[-1][-1], "add")
        self.assertEqual(self.calls, [])
        self.assertEqual(x.assignments, [])

    def test_boolean_masks_reach_acl_without_host_coordinate_conversion(self):
        x, mask = self.Var(), self.Var(dtype="bool")
        self.provider_result = self.Var("acl_getitem")
        self.assertIs(x[mask], self.provider_result)
        self.assertIs(self.calls[-1][1][1], mask)
        self.assertEqual(mask.where_calls, 0)
        self.provider_result = None
        x.getitem(mask)
        self.assertEqual(mask.where_calls, 1)
        self.assertIsInstance(self.native_calls[-1][2], tuple)

    def test_provider_failure_does_not_try_native_fallback(self):
        error = RuntimeError("ACL execution failed")

        def failure(*args):
            raise error

        self.owner.var_getitem.__globals__["try_dispatch"] = failure
        with self.assertRaises(RuntimeError) as caught:
            self.Var().getitem(slice(None))
        self.assertIs(caught.exception, error)
        self.assertEqual(self.native_calls, [])

    def test_no_grad_static_basic_decline_resumes_native_once(self):
        x = self.Var()
        index = (slice(None, None, 2), slice(0, 1))
        with mock.patch.object(self.jt.flags, "no_grad", True):
            result = x[index]
        self.assertEqual(self.calls, [("tensor.getitem", (x, index, None))])
        self.assertEqual(len(self.native_calls), 1)
        self.assertEqual(result.view, (x, index))

    def test_provider_recorded_view_retains_its_original_base(self):
        x, alternate = self.Var(), self.Var("alternate")
        index = (slice(None), slice(0, 1))
        result = self.Var("provider_view")
        result._set_view_of(alternate, index)
        self.provider_result = result
        self.assertIs(x[index], result)
        self.assertEqual(result.view, (alternate, index))
        self.assertEqual(len(self.calls), 1)

    def test_provider_plain_basic_result_gets_a_view_record(self):
        x = self.Var()
        index = slice(0, 1)
        self.provider_result = self.Var("provider_result")
        self.assertIs(x[index], self.provider_result)
        self.assertEqual(self.provider_result.view, (x, index))

    def test_value_cast_is_limited_to_acl_plain_assignment(self):
        x, value = self.Var(dtype="float16"), self.Var(dtype="float32")
        namespace = self.owner.var_setitem.__globals__
        namespace["dispatch_context"] = lambda *args: SimpleNamespace(backend="acl")
        self.owner.var_setitem(x, slice(None), value)
        converted = self.native_calls[-1][3]
        self.assertEqual(converted.dtype, "float16")
        self.assertEqual(value.casts, ["float16"])
        self.owner.var_setitem(x, slice(None), value, "add")
        self.assertIs(self.native_calls[-1][3], value)
        self.assertEqual(value.casts, ["float16"])
        self.owner.var_setitem(x, slice(None), 0.0)
        scalar = self.native_calls[-1][3]
        self.assertEqual(scalar.dtype, "float16")
        self.assertTrue(scalar.stopped)
        for backend in ("cpu", "cuda"):
            namespace["dispatch_context"] = lambda *args: SimpleNamespace(backend=backend)
            self.owner.var_setitem(x, slice(None), value)
            self.assertIs(self.native_calls[-1][3], value)
        self.assertEqual(value.casts, ["float16"])


class DomainRouting(unittest.TestCase):
    def test_misc_owners_call_their_explicit_tensor_keys(self):
        import jittor as jt
        from jittor.ops import advanced_indexing, numerical, scan, shape_ops
        from _helpers.acl_routing import acl_registry

        x = jt.zeros((2, 2), dtype="int32")
        cases = [
            (numerical.all, (x,), "all"), (numerical.any, (x,), "any"),
            (shape_ops.flip, (x, -1), "flip"), (advanced_indexing.nonzero, (x,), "nonzero"),
            (shape_ops.split, (x, [1, 1]), "split"), (scan.cumsum, (x, -1), "cumsum"),
            (scan.cub_cumsum, (x, -1), "cumsum"), (advanced_indexing.gather, (x, 0, x), "gather"),
            (shape_ops.roll, (x, 1), "roll"), (shape_ops.triu, (x, 0), "triu"),
            (advanced_indexing._scatter_into, (x, 0, x, x, "add"), "scatter"),
        ]
        for function, args, key in cases:
            with self.subTest(key=key), acl_registry() as register:
                provider = mock.Mock(return_value=object())
                register("tensor." + key, provider)
                self.assertIs(function(*args), provider.return_value)
                provider.assert_called_once()
                self.assertIs(provider.call_args.args[0], x)

    def test_builtin_adapters_keep_overloads_and_native_misses(self):
        import jittor as jt

        calls, native = [], []
        result = object()

        def dispatch(key, *args):
            calls.append((key, args))
            return result

        def fallback(*args, **kwargs):
            native.append((args, kwargs))
            return "native"

        names = {"index", "arg_reduce", "where", "floor_int", "sigmoid"}
        owner = definitions("_core/var.py", names, Var=jt.Var, _try_dispatch=dispatch,
                            NanoString=type("NanoString", (), {}), np=np,
                            **{"_native_" + name: fallback for name in names})
        self.assertIs(owner.index(shape=[2, 2], dtype="int64"), result)
        self.assertEqual(calls[-1], ("tensor.index", ([2, 2], None, "int64")))
        self.assertIs(owner.index([2, 2], "int64"), result)
        self.assertIs(owner.index([2, 2], np.int64), result)
        self.assertEqual(calls[-1][1][1:], (None, np.int64))
        self.assertIs(owner.where(1, 2, 3), result)
        self.assertIs(owner.where(cond=1, x=2, y=3), result)
        self.assertIs(owner.arg_reduce(1, "max", 0, True), result)
        self.assertIs(owner.floor_int(1), result)
        self.assertIs(owner.sigmoid(1), result)
        # Each function closes over the same execution namespace.
        owner.index.__globals__["_try_dispatch"] = lambda *args: None
        self.assertEqual(owner.index([2, 2], dtype="int64"), "native")
        self.assertEqual(native[-1], (([2, 2],), {"dtype": "int64"}))
        self.assertEqual(owner.where(1, "int32"), "native")
        self.assertEqual(native[-1], ((1, "int32"), {}))

    def test_concat_preserves_validation_and_dtype_promotion_before_provider(self):
        import jittor as jt
        from jittor.ops import concatenation
        from _helpers.acl_routing import acl_registry

        inputs = (jt.zeros((2, 2), dtype="int32"), jt.ones((2, 2), dtype="float32"))
        kernel = mock.Mock(return_value=object())
        with acl_registry() as register, \
                mock.patch.object(concatenation, "select_kernel", wraps=concatenation.select_kernel,
                                  _native_concat=None), \
                mock.patch.object(concatenation, "_concat_bounded", wraps=concatenation._concat_bounded) as native:
            register("tensor.concat", kernel)
            self.assertIs(concatenation.concat(inputs, -1), kernel.return_value)
            self.assertEqual(inputs[0].dtype, "int32")
            with self.assertRaises(IndexError):
                concatenation.concat(inputs, 3)
            kernel.assert_called_once()
            native.assert_not_called()

            kernel.return_value = None
            result = concatenation.concat(inputs, -1)
            native.assert_called_once_with(inputs, 1, "float32")
            self.assertEqual(kernel.call_count, 2)
            for call in kernel.call_args_list:
                values, axis = call.args
                self.assertEqual([value.dtype for value in values], ["float32", "float32"])
                self.assertEqual(axis, 1)
            np.testing.assert_array_equal(result.numpy(), [[0, 0, 1, 1], [0, 0, 1, 1]])


    def test_isolated_misc_owners_call_their_explicit_tensor_keys(self):
        calls = []
        result = object()

        def dispatch(key, *args):
            calls.append((key, args))
            return result

        class Var:
            requires_grad = True
            is_finished = False
            ndim = 2
            shape = [2, 2]
            dtype = SimpleNamespace(is_float=lambda: False, is_complex=lambda: False)

            def numel(self):
                return 4

        jt = SimpleNamespace(
            Var=Var, misc=SimpleNamespace(_cumsum_dim=lambda dim, ndim: dim % ndim),
            flags=SimpleNamespace(no_grad=False), no_grad=mock.MagicMock(),
        )
        use_unified_scan = mock.Mock(return_value=True)
        scan = mock.Mock(return_value=None)
        reduce_ext = mock.Mock(return_value=None)
        owners = {
            "numerical": {"all", "any", "_try_lastdim_bool_reduce"},
            "shape_ops": {"flip", "split", "roll", "triu"},
            "scan": {"cumsum", "cub_cumsum", "_cumsum_dim", "_preserve_scan_grad"},
            "advanced_indexing": {"nonzero", "gather", "_scatter_into",
                                  "_indexing_dim", "_indexing_index"},
        }
        owner = SimpleNamespace()
        for module, names in owners.items():
            bindings = {}
            if module == "numerical":
                bindings.update(_jt_flags=SimpleNamespace(profiler_enable=False),
                                registered_kernel=lambda key, backend: None,
                                _BACKEND_REDUCE_EXT=reduce_ext)
            elif module == "scan":
                # A declined native scan should still reach the provider.
                bindings.update(_SCAN_BOUND=True, _JT_SCAN=jt, _BACKEND_SCAN=scan, _wraps=wraps,
                                _scan_cuda_uses_unified=use_unified_scan)
            elif module == "advanced_indexing":
                bindings.update(_CUDA_INDEXING_LOADED=True, _core=SimpleNamespace())
                names = names | {"_ensure_cuda_indexing"}
            domain = definitions("ops/" + module + ".py", names,
                                 jt=jt, Var=Var, try_dispatch=dispatch, **bindings)
            for name in names:
                setattr(owner, name, getattr(domain, name))
        x = Var()
        cases = [("all", (x,), "all"), ("any", (x,), "any"),
                 ("flip", (x, -1), "flip"), ("nonzero", (x,), "nonzero"),
                 ("split", (x, [1, 1]), "split"), ("cumsum", (x, -1), "cumsum"),
                 ("cub_cumsum", (x, -1), "cumsum"), ("gather", (x, 0, x), "gather"),
                 ("roll", (x, 1), "roll"), ("triu", (x, 0), "triu"),
                 ("_scatter_into", (x, 0, x, x, "add"), "scatter")]
        for name, args, key in cases:
            self.assertIs(getattr(owner, name)(*args), result)
            self.assertEqual(calls[-1][0], "tensor." + key)
        # Default reductions bypass the fast path. A declined last-axis
        # reduction must still delegate with the original axis and keepdims.
        reduce_ext.assert_not_called()
        for name in ("all", "any"):
            self.assertIs(getattr(owner, name)(x, -1, keepdim=True), result)
            self.assertEqual(calls[-1], ("tensor." + name, (x, -1, True)))
        self.assertEqual(reduce_ext.call_count, 2)
        use_unified_scan.assert_called_once_with("tensor.cumsum", "_cumsum_cuda_fast", x, 1)
        scan.assert_called_once_with(x, 1, False)
        jt.no_grad.assert_not_called()

        # The real scan wrapper also has to reach the provider for a stopped input.
        stopped = Var()
        stopped.requires_grad = False
        self.assertIs(owner.cumsum(stopped, -1), result)
        self.assertEqual(calls[-1], ("tensor.cumsum", (stopped, 1)))
        self.assertEqual(scan.call_args_list, [mock.call(x, 1, False), mock.call(stopped, 1, False)])
        jt.no_grad.assert_called_once_with()
        jt.no_grad.return_value.__enter__.assert_called_once_with()
        jt.no_grad.return_value.__exit__.assert_called_once_with(None, None, None)

    def test_isolated_concat_preserves_validation_and_dtype_promotion_before_provider(self):
        class Var:
            shape = [2, 2]

            def __init__(self, dtype):
                self.dtype = dtype

            def cast(self, dtype):
                return Var(dtype)

        calls = []
        result = object()
        provider_result = result
        native_calls = []

        def kernel(inputs, dim):
            calls.append((inputs, dim))
            return provider_result

        def select(key, inputs, dim):
            self.assertEqual(key, "tensor.concat")
            return kernel

        def native_concat(inputs, dim, dtype):
            native_calls.append((inputs, dim, dtype))
            return result

        jt = SimpleNamespace(flag_scope=lambda **kwargs: nullcontext(),
                             flags=SimpleNamespace(amp_reg=0, keep_graph=0, no_grad=False),
                             amp_flags=SimpleNamespace(keep_reduce=4),
                             binary_dtype_infer=lambda *args: "float32")
        # Keep the real validation/selection/decline continuation. Only the
        # lazy runtime lookup, tracing state and native graph construction are
        # supplied by this host fixture.
        rotate_source = mock.Mock(return_value=None)
        jt.core = SimpleNamespace(_rotate_half_source=rotate_source)
        owner = definitions("ops/concatenation.py",
                            {"concat", "_concat", "_merge_dtypes", "_concat_after_kernel",
                             "_detect_rotate_half_source"},
                            jt=jt, _jt=lambda: jt, Sequence=(list, tuple),
                            select_kernel=select, _tracing=lambda: False,
                            _concat_bounded=native_concat, _jittor_dtype_name=str)
        inputs = (Var("int32"), Var("float32"))
        self.assertIs(owner.concat(inputs, -1), result)
        self.assertEqual([value.dtype for value in calls[0][0]], ["float32", "float32"])
        self.assertEqual(calls[0][1], 1)
        self.assertEqual(inputs[0].dtype, "int32")
        with self.assertRaises(IndexError):
            owner.concat(inputs, 3)
        self.assertEqual(len(calls), 1)
        self.assertEqual(native_calls, [])

        provider_result = None
        self.assertIs(owner.concat(inputs, -1), result)
        self.assertEqual(len(calls), 2)
        self.assertEqual([value.dtype for value in calls[1][0]], ["float32", "float32"])
        self.assertEqual(native_calls, [(inputs, 1, "float32")])
        rotate_source.assert_called_once_with(*inputs, 1)


if __name__ == "__main__":
    unittest.main()
