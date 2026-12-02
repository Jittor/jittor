"""Architecture and compatibility contracts for the ``jittor.pool`` facade."""

from _helpers import capability as _test_capability

import ast
import inspect
import importlib
import pickle
import unittest
from pathlib import Path
from unittest import mock

import jittor as jt
from jittor import nn
from jittor import pool as pool_facade
from jittor.pool import adaptive
from jittor.pool import core_2d
from jittor.pool import core_3d
from jittor.pool import layers
from jittor.pool import pooling_1d
from jittor.pool import unpool


_LEGACY_MODULES = (
    core_2d, core_3d, pooling_1d, adaptive, layers, unpool,
)


_native_pooling = importlib.import_module("jittor.nn.modules.pooling")
_legacy_pooling = importlib.import_module("jittor.nn.modules.pooling_legacy")
_entrypoints = importlib.import_module("jittor.nn.functional.pooling.entrypoints")
_average = importlib.import_module("jittor.nn.functional.pooling.average")
_adaptive_math = importlib.import_module("jittor.nn.functional.pooling.adaptive")
_core3d_math = importlib.import_module("jittor.nn.functional.pooling.core_3d")
_unpool_math = importlib.import_module("jittor.nn.functional.pooling.unpool")

def _pool_fields(value):
    # Registration is Module bookkeeping; pool configuration stays unchanged.
    # Verify the new metadata independently, including child order and identity,
    # before comparing the historical configuration and pickle contracts.
    fields = tuple((key, item) for key, item in value.__dict__.items()
                   if key != "_registered_modules")
    children = tuple((key, item) for key, item in fields
                     if isinstance(item, jt.Module))
    registered = value.__dict__.get("_registered_modules", {})
    assert isinstance(registered, dict)
    assert tuple(registered) == tuple(key for key, _ in children)
    assert all(registered[key] is item for key, item in children)
    assert tuple(value.named_children()) == children
    return fields


def _summarize(value):
    if isinstance(value, jt.Module):
        return (
            type(value).__name__,
            tuple((key, _summarize(item)) for key, item in _pool_fields(value)),
        )
    return value


def _canonical_fields(value):
    if isinstance(value, tuple):
        if value and all(isinstance(item, tuple) and len(item) == 2
                         and isinstance(item[0], str) for item in value):
            return tuple(sorted((key, _canonical_fields(item)) for key, item in value))
        return tuple(_canonical_fields(item) for item in value)
    return value


class TestPoolStructure(unittest.TestCase):
    def test_public_surface_and_private_ownership(self):
        expected_public = {
            "AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AdaptiveAvgPool3d",
            "AdaptiveMaxPool2d", "AdaptiveMaxPool3d", "AvgPool1d",
            "AvgPool2d", "AvgPool3d", "MaxPool1d", "MaxPool2d",
            "MaxPool3d", "MaxUnpool2d", "MaxUnpool3d", "Pool",
            "Pool3d", "avg_pool2d", "max_pool2d",
            "max_pool3d", "pool", "pool2d", "pool3d", "argmax_pool",
            "pool_use_code_op",
        }
        self.assertTrue(hasattr(pool_facade, "__all__"))
        self.assertEqual(
            set(pool_facade.__all__),
            expected_public,
        )
        self.assertIs(jt.pool, pool_facade)
        self.assertIs(pool_facade.pool2d, pool_facade.pool)
        self.assertEqual(pool_facade.pool2d.__name__, "pool")
        self.assertEqual(pool_facade.pool2d.__qualname__, "pool")
        self.assertIs(
            pickle.loads(pickle.dumps(pool_facade.pool2d)),
            pool_facade.pool,
        )

        implementations = tuple(
            symbol
            for module in _LEGACY_MODULES
            for symbol in module._PUBLIC_SYMBOLS
        )
        self.assertEqual(len(implementations), 23)
        self.assertEqual(len({id(symbol) for symbol in implementations}), 23)
        for symbol in implementations:
            with self.subTest(symbol=symbol.__name__):
                self.assertIs(getattr(pool_facade, symbol.__name__), symbol)

    def test_function_signatures_reflection_and_pickle(self):
        signatures = {
            "_triple": "(x)",
            "pool": "(x, kernel_size, op, padding=0, stride=None)",
            "pool3d": "(x, kernel_size, op, padding=0, stride=None)",
            "avg_pool2d": (
                "(x, kernel_size, stride=None, padding=0, ceil_mode=False, "
                "count_include_pad=True)"
            ),
            "_no_dilation": "(dilation)",
            "max_pool2d": (
                "(x=None, kernel_size=None, stride=None, padding=0, "
                "dilation=None, return_indices=None, ceil_mode=False, "
                "input=None)"
            ),
            "max_pool3d": (
                "(x, kernel_size, stride=None, padding=0, dilation=None, "
                "return_indices=None, ceil_mode=False)"
            ),
        }
        expected_modules = {
            "_triple": _core3d_math.__name__,
            "pool": _entrypoints.__name__,
            "pool3d": _entrypoints.__name__,
            "avg_pool2d": _average.__name__,
            "_no_dilation": _entrypoints.__name__,
            "max_pool2d": _entrypoints.__name__,
            "max_pool3d": _entrypoints.__name__,
        }
        for name, signature in signatures.items():
            function = getattr(pool_facade, name)
            with self.subTest(function=name):
                self.assertEqual(str(inspect.signature(function)), signature)
                self.assertEqual(function.__module__, expected_modules[name])
                self.assertEqual(function.__qualname__, name)
                self.assertIs(pickle.loads(pickle.dumps(function)), function)

                current_pickle = pickle.dumps(function, protocol=0)
                legacy_pickle = current_pickle.replace(
                    ("c" + expected_modules[name] + "\n").encode(),
                    b"cjittor.pool\n",
                    1,
                )
                self.assertIs(pickle.loads(legacy_pickle), function)

    def test_class_signatures_reflection_and_pickle(self):
        signatures = {
            "Pool": (
                "(kernel_size, stride=None, padding=0, dilation=None, "
                "return_indices=None, ceil_mode=False, count_include_pad=True, "
                "op='maximum')"
            ),
            "Pool3d": (
                "(kernel_size, stride=None, padding=0, dilation=None, "
                "return_indices=None, ceil_mode=False, count_include_pad=True, "
                "op='maximum')"
            ),
            "AdaptiveAvgPool2d": "(output_size)",
            "AdaptiveAvgPool1d": "(output_size)",
            "MaxPool1d": (
                "(kernel_size, stride=None, padding=0, dilation=1, "
                "return_indices=None, ceil_mode=False)"
            ),
            "AvgPool1d": (
                "(kernel_size, stride=None, padding=0, ceil_mode=False, "
                "count_include_pad=True)"
            ),
            "AdaptiveMaxPool2d": "(output_size, return_indices=False)",
            "AdaptiveAvgPool3d": "(output_size)",
            "AdaptiveMaxPool3d": "(output_size, return_indices=False)",
            "AvgPool2d": (
                "(kernel_size, stride=None, padding=0, ceil_mode=False, "
                "count_include_pad=True)"
            ),
            "AvgPool3d": (
                "(kernel_size, stride=None, padding=0, ceil_mode=False, "
                "count_include_pad=True)"
            ),
            "MaxPool2d": (
                "(kernel_size, stride=None, padding=0, dilation=None, "
                "return_indices=None, ceil_mode=False)"
            ),
            "MaxPool3d": (
                "(kernel_size, stride=None, padding=0, dilation=None, "
                "return_indices=None, ceil_mode=False)"
            ),
            "MaxUnpool2d": "(kernel_size, stride=None)",
            "MaxUnpool3d": "(kernel_size, stride=None)",
        }
        expected_modules = {
            "Pool": _native_pooling.__name__,
            "Pool3d": _native_pooling.__name__,
            "AdaptiveAvgPool2d": _legacy_pooling.__name__,
            "AdaptiveMaxPool2d": _native_pooling.__name__,
            "AdaptiveAvgPool3d": _native_pooling.__name__,
            "AdaptiveMaxPool3d": _native_pooling.__name__,
            "AdaptiveAvgPool1d": _native_pooling.__name__,
            "MaxPool1d": _native_pooling.__name__,
            "AvgPool1d": _native_pooling.__name__,
            "AvgPool2d": _legacy_pooling.__name__,
            "AvgPool3d": _legacy_pooling.__name__,
            "MaxPool2d": _native_pooling.__name__,
            "MaxPool3d": _native_pooling.__name__,
            "MaxUnpool2d": _native_pooling.__name__,
            "MaxUnpool3d": _native_pooling.__name__,
        }
        for name, signature in signatures.items():
            cls = getattr(pool_facade, name)
            with self.subTest(cls=name):
                self.assertEqual(str(inspect.signature(cls)), signature)
                self.assertIs(cls.__mro__[1], jt.Module)
                self.assertEqual(cls.__module__, expected_modules[name])
                self.assertEqual(cls.__qualname__, name)
                self.assertEqual(cls.__init__.__module__, expected_modules[name])
                self.assertEqual(cls.execute.__module__, expected_modules[name])
                self.assertIs(pickle.loads(pickle.dumps(cls)), cls)

                current_pickle = pickle.dumps(cls, protocol=0)
                legacy_pickle = current_pickle.replace(
                    ("c" + expected_modules[name] + "\n").encode(),
                    b"cjittor.pool\n",
                    1,
                )
                self.assertIs(pickle.loads(legacy_pickle), cls)

    def test_default_instance_fields_state_and_pickle(self):
        cases = (
            (
                pool_facade.Pool(2),
                (
                    ("return_indices", None), ("kernel_size", (2, 2)),
                    ("op", "maximum"), ("stride", (2, 2)),
                    ("padding", (0, 0)), ("ceil_mode", False),
                    # Both ranks now store the argument as given. Pool used to
                    # fold `padding != 0` into it, which made padding=0 and
                    # padding=(0,0) take different branches.
                    ("count_include_pad", True),
                ),
            ),
            (
                pool_facade.Pool3d(2),
                (
                    ("return_indices", None), ("kernel_size", (2, 2, 2)),
                    ("op", "maximum"), ("stride", (2, 2, 2)),
                    ("padding", (0, 0, 0)), ("ceil_mode", False),
                    ("count_include_pad", True),
                ),
            ),
            (pool_facade.AdaptiveAvgPool2d(2), (("output_size", 2),)),
            (pool_facade.AdaptiveAvgPool1d(2), (("output_size", 2),)),
            (
                pool_facade.MaxPool1d(2),
                (
                    ("kernel_size", 2), ("stride", 2), ("padding", 0),
                    ("ceil_mode", False), ("return_indices", None),
                ),
            ),
            (
                pool_facade.AvgPool1d(2),
                (
                    ("kernel_size", 2), ("stride", 2), ("padding", 0),
                    ("ceil_mode", False), ("count_include_pad", True),
                ),
            ),
            (
                pool_facade.AdaptiveMaxPool2d(2),
                (("output_size", 2), ("return_indices", False)),
            ),
            (
                pool_facade.AdaptiveAvgPool3d(2),
                (("output_size", (2, 2, 2)),),
            ),
            (
                pool_facade.AdaptiveMaxPool3d(2),
                (("output_size", (2, 2, 2)), ("return_indices", False)),
            ),
            # The legacy average-pooling wrappers forward to jt.nn now: there
            # is one implementation of average pooling and jt.pool is a
            # spelling of it, not a second copy.
            (
                pool_facade.AvgPool2d(2),
                (("layer", (
                    "AvgPool2d",
                    (
                        ("kernel_size", 2), ("stride", 2), ("padding", 0),
                        ("ceil_mode", False), ("count_include_pad", True),
                    ),
                )),),
            ),
            (
                pool_facade.AvgPool3d(2),
                (("layer", (
                    "AvgPool3d",
                    (
                        ("kernel_size", 2), ("stride", 2), ("padding", 0),
                        ("ceil_mode", False), ("count_include_pad", True),
                    ),
                )),),
            ),
            (
                pool_facade.MaxPool2d(2),
                (("_layer", (
                    "Pool",
                    (
                        ("return_indices", None), ("kernel_size", (2, 2)),
                        ("op", "maximum"), ("stride", (2, 2)),
                        ("padding", (0, 0)), ("ceil_mode", False),
                        ("count_include_pad", True),
                    ),
                )),),
            ),
            (
                pool_facade.MaxPool3d(2),
                (("_layer", (
                    "Pool3d",
                    (
                        ("return_indices", None),
                        ("kernel_size", (2, 2, 2)), ("op", "maximum"),
                        ("stride", (2, 2, 2)), ("padding", (0, 0, 0)),
                        ("ceil_mode", False), ("count_include_pad", True),
                    ),
                )),),
            ),
            (
                pool_facade.MaxUnpool2d(2),
                (("kernel_size", (2, 2)), ("stride", (2, 2))),
            ),
            (
                pool_facade.MaxUnpool3d(2),
                (("kernel_size", (2, 2, 2)), ("stride", (2, 2, 2))),
            ),
        )
        for instance, expected in cases:
            restored = pickle.loads(pickle.dumps(instance))
            with self.subTest(instance=type(instance).__name__):
                self.assertEqual(_canonical_fields(_summarize(instance)[1]), _canonical_fields(expected))
                self.assertIs(type(restored), type(instance))
                self.assertEqual(_canonical_fields(_summarize(restored)[1]), _canonical_fields(expected))
                self.assertEqual(tuple(instance.state_dict()), ())
                self.assertEqual(tuple(restored.state_dict()), ())

    def test_legacy_public_instance_pickle_path_remains_loadable(self):
        instance = pool_facade.Pool(2)
        current_pickle = pickle.dumps(instance, protocol=0)
        legacy_pickle = current_pickle.replace(
            ("c" + _native_pooling.__name__ + "\n").encode(),
            b"cjittor.pool\n",
            1,
        )
        restored = pickle.loads(legacy_pickle)
        self.assertIs(type(restored), pool_facade.Pool)
        self.assertEqual(dict(_pool_fields(restored)), dict(_pool_fields(instance)))

    def _assert_function_dispatch(self, attribute, invoke, expected):
        marker = object()
        with mock.patch.object(_entrypoints, attribute, return_value=marker) as target:
            self.assertIs(invoke(), marker)
        target.assert_called_once_with("input", **expected)

    def test_functionals_dispatch_through_canonical_owner(self):
        common = dict(kernel_size=(2, 2), stride=(3, 3), padding=(1, 1),
                      return_indices=None, ceil_mode=False, count_include_pad=True)
        self._assert_function_dispatch(
            "_pool2d", lambda: pool_facade.pool("input", 2, "maximum", 1, 3),
            dict(common, op="maximum"),
        )
        self._assert_function_dispatch(
            "_pool3d", lambda: pool_facade.pool3d("input", 2, "minimum", 1, 3),
            dict(common, kernel_size=(2, 2, 2), stride=(3, 3, 3),
                 padding=(1, 1, 1), op="minimum"),
        )
        with mock.patch.object(_average, "_avg_pool_nd") as target:
            pool_facade.avg_pool2d("input", 2, 3, 1, True, False)
        target.assert_called_once_with("input", 2, 2, 3, 1, True, False, "avg_pool2d")
        self._assert_function_dispatch(
            "_pool2d", lambda: pool_facade.max_pool2d(kernel_size=2, input="input"),
            dict(common, stride=(2, 2), padding=(0, 0), op="maximum"),
        )
        self._assert_function_dispatch(
            "_pool3d", lambda: pool_facade.max_pool3d("input", 2, 3, 1, 1, True, True),
            dict(common, kernel_size=(2, 2, 2), stride=(3, 3, 3),
                 padding=(1, 1, 1), return_indices=True, ceil_mode=True, op="maximum"),
        )

    def test_wrapper_constructors_dispatch_through_public_facade(self):
        calls = []

        class FakeCore:
            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs))

        with mock.patch.object(_legacy_pooling, "_AvgPool2d", FakeCore):
            average = pool_facade.AvgPool2d(2, 3, 1, True, False)
        self.assertIsInstance(average.layer, FakeCore)
        self.assertEqual(calls.pop(), ((2, 3, 1, True, False), {}))

        dilation_calls = []
        with (
            mock.patch.object(_native_pooling, "Pool", FakeCore),
            mock.patch.object(
                _native_pooling, "_no_dilation",
                side_effect=lambda value: dilation_calls.append(value) or True,
            ),
        ):
            maximum = pool_facade.MaxPool2d(2, 3, 1, (1, 1), True, True)
        self.assertIsInstance(maximum._layer, FakeCore)
        self.assertEqual(dilation_calls, [(1, 1)])
        self.assertEqual(calls.pop(), ((), {
            "kernel_size": 2, "stride": 3, "padding": 1,
            "dilation": None, "return_indices": True, "ceil_mode": True,
            "op": "maximum",
        }))

        with mock.patch.object(_legacy_pooling, "_AvgPool3d", FakeCore):
            average3d = pool_facade.AvgPool3d(2, 3, 1, True, False)
        self.assertIsInstance(average3d.layer, FakeCore)
        self.assertEqual(calls.pop(), ((2, 3, 1, True, False), {}))

        with (
            mock.patch.object(_native_pooling, "Pool3d", FakeCore),
            mock.patch.object(_native_pooling, "_no_dilation", return_value=True),
        ):
            maximum3d = pool_facade.MaxPool3d(2, 3, 1, 1, True, True)
        self.assertIsInstance(maximum3d._layer, FakeCore)
        self.assertEqual(calls.pop(), ((), {
            "kernel_size": 2, "stride": 3, "padding": 1,
            "dilation": None, "return_indices": True, "ceil_mode": True,
            "op": "maximum",
        }))
        self.assertEqual(calls, [])

    def test_adaptive_and_triple_dependencies_are_dynamic(self):
        marker = object()

        class FakeTensor:
            shape = (1, 1, 4, 4)

        x = FakeTensor()
        with mock.patch.object(_adaptive_math, "max_pool2d", return_value=marker) as target:
            result = pool_facade.AdaptiveMaxPool2d(2, return_indices=True)(x)
        self.assertIs(result, marker)
        target.assert_called_once_with(kernel_size=(2, 2), stride=(2, 2),
                                       return_indices=True, x=x)

        class FakeTensor3d:
            shape = (1, 1, 4, 4, 4)

        x3 = FakeTensor3d()
        with mock.patch.object(_adaptive_math, "max_pool3d", return_value=marker) as target:
            result = pool_facade.AdaptiveMaxPool3d(2, return_indices=True)(x3)
        self.assertIs(result, marker)
        target.assert_called_once_with(kernel_size=(2, 2, 2), stride=(2, 2, 2),
                                       return_indices=True, x=x3)

        triple_calls = []
        original_triple = pool_facade._triple

        def traced_triple(value):
            triple_calls.append(value)
            return original_triple(value)

        with (
            mock.patch.object(_core3d_math, "_triple", traced_triple),
            mock.patch.object(_adaptive_math, "_triple", traced_triple),
            mock.patch.object(_unpool_math, "_triple", traced_triple),
        ):
            pool_facade.Pool3d(2)
            pool_facade.AdaptiveAvgPool3d(3)
            pool_facade.AdaptiveMaxPool3d(4)
            pool_facade.MaxUnpool3d(5, 6)
        self.assertEqual(triple_calls, [2, 2, 0, 3, 4, 5, 6])

    def test_core_reads_public_backend_flag_at_execution_time(self):
        marker = object()

        class FakeTensor:
            dtype = "float32"

            def __init__(self, shape):
                self.shape = shape
                self.reindex_calls = []

            def reindex(self, *args, **kwargs):
                self.reindex_calls.append((args, kwargs))
                return self

            def reduce(self, *args, **kwargs):
                return marker

        two_dimensional = pool_facade.Pool(2)
        three_dimensional = pool_facade.Pool3d(2)
        with mock.patch.object(pool_facade, "pool_use_code_op", False):
            x2 = FakeTensor((1, 1, 4, 4))
            x3 = FakeTensor((1, 1, 4, 4, 4))
            self.assertIs(two_dimensional.execute(x2), marker)
            self.assertIs(three_dimensional.execute(x3), marker)
        self.assertEqual(len(x2.reindex_calls), 1)
        self.assertEqual(len(x3.reindex_calls), 1)

    def test_adaptive_execution_fields_and_pickle(self):
        cases = (
            (
                pool_facade.AdaptiveAvgPool2d(2), jt.ones((1, 1, 4, 4)),
                (
                    ("output_size", 2),
                ),
            ),
            (
                pool_facade.AdaptiveMaxPool2d(2), jt.ones((1, 1, 4, 4)),
                (
                    ("output_size", 2), ("return_indices", False),
                ),
            ),
            (
                pool_facade.AdaptiveAvgPool3d(2), jt.ones((1, 1, 4, 4, 4)),
                (
                    ("output_size", (2, 2, 2)),
                ),
            ),
            (
                pool_facade.AdaptiveMaxPool3d(2), jt.ones((1, 1, 4, 4, 4)),
                (
                    ("output_size", (2, 2, 2)), ("return_indices", False),
                ),
            ),
        )
        for instance, value, expected in cases:
            instance(value).numpy()
            restored = pickle.loads(pickle.dumps(instance))
            with self.subTest(instance=type(instance).__name__):
                self.assertEqual(_pool_fields(instance), expected)
                self.assertEqual(_pool_fields(restored), expected)
                self.assertEqual(tuple(instance.state_dict()), ())
                self.assertEqual(tuple(restored.state_dict()), ())

    def test_nn_and_functional_aliases_remain_stable(self):
        shared = (
            "AdaptiveAvgPool1d", "AdaptiveAvgPool3d", "AdaptiveMaxPool2d",
            "AdaptiveMaxPool3d", "AvgPool1d", "MaxPool1d",
            "MaxPool2d", "MaxPool3d", "MaxUnpool2d", "MaxUnpool3d",
            "Pool", "Pool3d", "max_pool2d", "max_pool3d", "pool",
            "pool2d", "pool3d",
        )
        for name in shared:
            with self.subTest(shared=name):
                public = getattr(nn, name)
                source = getattr(pool_facade, name)
                if name == "Pool" and public is not source:
                    self.assertTrue(_test_capability.check_accelerator('acl', backend=jt).enabled)
                else:
                    self.assertIs(public, source)

        # The average-pooling family lives in jt.nn; jt.pool keeps a forwarding
        # wrapper of the same name, so these are deliberately different objects
        # that produce the same numbers (tests/nn/test_avg_pool_parity.py).
        self.assertIsNot(nn.AvgPool2d, pool_facade.AvgPool2d)
        self.assertIsNot(nn.AvgPool3d, pool_facade.AvgPool3d)
        self.assertIsNot(nn.AdaptiveAvgPool2d, pool_facade.AdaptiveAvgPool2d)
        self.assertIs(nn.avg_pool2d, pool_facade.avg_pool2d)
        self.assertIs(nn.functional.avg_pool3d, nn.avg_pool3d)
        module_classes = (
            "Pool", "Pool3d", "AdaptiveAvgPool2d", "AdaptiveAvgPool1d",
            "MaxPool1d", "AvgPool1d", "AdaptiveMaxPool2d",
            "AdaptiveAvgPool3d", "AdaptiveMaxPool3d", "AvgPool2d",
            "AvgPool3d", "MaxPool2d", "MaxPool3d", "MaxUnpool2d",
            "MaxUnpool3d",
        )
        for name in module_classes:
            with self.subTest(nn_modules=name):
                self.assertIs(getattr(nn.modules, name), getattr(nn, name))
        for name in ("pool", "pool2d", "pool3d", "max_pool2d", "max_pool3d"):
            self.assertIs(getattr(nn.functional, name), getattr(pool_facade, name))
        self.assertIs(nn.functional.avg_pool2d, nn.avg_pool2d)
        self.assertIs(nn.functional.adaptive_avg_pool2d, nn.adaptive_avg_pool2d)

    def test_package_import_direction(self):
        facade_path = Path(pool_facade.__file__).resolve()
        facade_tree = ast.parse(facade_path.read_text(encoding="utf-8"))
        # "The facade defines nothing" is the rule. The line budget that used to
        # sit here was a proxy that failed on growth rather than on a violation.
        self.assertFalse(any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            for node in facade_tree.body
        ))

        for module in _LEGACY_MODULES:
            path = Path(module.__file__).resolve()
            tree = ast.parse(path.read_text(encoding="utf-8"))
            with self.subTest(module=module.__name__):
                self.assertFalse(any(isinstance(node, (ast.FunctionDef, ast.ClassDef))
                                     for node in tree.body))
                self.assertTrue(any(isinstance(node, ast.ImportFrom)
                                    and node.module.startswith("jittor.nn.")
                                    for node in tree.body))
                self.assertNotIn("preserve_facade_origins", path.read_text())
                self.assertNotIn("_JittorRuntimeProxy", path.read_text())

        for module in (_entrypoints, _average, _adaptive_math, _core3d_math, _unpool_math):
            tree = ast.parse(Path(module.__file__).read_text())
            self.assertFalse(any(isinstance(node, ast.ClassDef) for node in tree.body))
            self.assertFalse(any(
                isinstance(node, ast.ImportFrom)
                and (node.module or "").startswith("jittor.pool")
                for node in ast.walk(tree)
            ))

        repo_root = facade_path.parents[3]
        if not (repo_root / "pyproject.toml").is_file():
            self.skipTest("source checkout metadata is unavailable")
        from setuptools import find_packages

        packages = find_packages(where=str(repo_root / "python"))
        self.assertIn("jittor.pool", packages)
        self.assertIn("jittor.nn.functional.pooling", packages)
        self.assertNotIn("jittor._pool", packages)


if __name__ == "__main__":
    unittest.main()
