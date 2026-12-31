"""Serialization compatibility contracts without importing a real runtime."""

import ast
import importlib
import io
import pickle
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np


PYTHON_ROOT = Path(__file__).resolve().parents[3] / "python"
MODULES = ("load_pytorch", "load_pytorch_old", "save_pytorch")


class TestSerializationOwnership(unittest.TestCase):
    def setUp(self):
        self.modules = patch.dict(sys.modules)
        self.modules.start()
        for name in tuple(sys.modules):
            if name in ("jittor", "jittor_utils") or name.startswith(
                    ("jittor.", "jittor_utils.")):
                del sys.modules[name]
        utils = ModuleType("jittor_utils")
        utils.__path__ = [str(PYTHON_ROOT / "jittor" / "build" / "utils")]
        sys.modules[utils.__name__] = utils
        self.services = importlib.import_module("jittor_utils.runtime_services")

    def tearDown(self):
        self.modules.stop()

    def bootstrap_fake_runtime(self):
        runtime = ModuleType("jittor")
        runtime.__path__ = [str(PYTHON_ROOT / "jittor")]
        runtime.Var = type("Var", (), {})
        runtime.array = np.array
        runtime.nn = ModuleType("jittor.nn")
        sys.modules[runtime.__name__] = runtime
        package = importlib.import_module("jittor.serialization")
        package.register_compatibility_services()
        return package

    def test_old_modules_do_not_bootstrap_runtime(self):
        for name in MODULES:
            legacy = importlib.import_module("jittor_utils." + name)
            with self.assertRaisesRegex(RuntimeError, "import jittor before"):
                getattr(legacy, "save_pytorch" if name == "save_pytorch" else "load_pytorch")
        self.assertNotIn("jittor", sys.modules)

    def test_registration_is_lazy_and_idempotent(self):
        package = self.bootstrap_fake_runtime()
        package.register_compatibility_services()
        for name in MODULES:
            self.assertNotIn("jittor.serialization." + name, sys.modules)

    def test_legacy_attributes_and_pickle_resolve_to_owner(self):
        self.bootstrap_fake_runtime()
        # The writer imports Torch only at its own operation boundary. A fake
        # module is enough here because these tests never execute its writer.
        sys.modules["torch"] = ModuleType("torch")
        for name in MODULES:
            canonical = importlib.import_module("jittor.serialization." + name)
            legacy = importlib.import_module("jittor_utils." + name)
            entry = "save_pytorch" if name == "save_pytorch" else "load_pytorch"
            function = getattr(canonical, entry)
            self.assertIs(getattr(legacy, entry), function)
            self.assertEqual(function.__module__, canonical.__name__)
            self.assertIs(pickle.loads(pickle.dumps(function)), function)
            old_pickle = ("cjittor_utils.%s\n%s\n." % (name, entry)).encode("ascii")
            self.assertIs(pickle.loads(old_pickle), function)
            self.assertIn(entry, dir(legacy))
            self.assertIn(entry, legacy.__all__)

    def test_old_reader_rebuilds_views_and_parameters_from_historical_pickles(self):
        self.bootstrap_fake_runtime()
        old = importlib.import_module("jittor_utils.load_pytorch_old")
        owner = importlib.import_module("jittor.serialization.load_pytorch")
        args = (np.arange(8, dtype=np.int32), 2, (2, 2), (2, 1), False, {})
        payload = b"cjittor_utils.load_pytorch_old\njittor_rebuild\n"
        payload += pickle.dumps(args, protocol=0)[:-1] + b"R."
        np.testing.assert_array_equal(pickle.loads(payload), [[2, 3], [4, 5]])
        view = old.jittor_rebuild_direct(*args)
        param = old.jittor_rebuild_var_direct(view, True, None)
        self.assertIsInstance(param, owner.ArrayWrapper)
        self.assertEqual((param.storage_offset, param.requires_grad), (2, True))
        self.assertIs(old.DirectUnpicklerWrapper, owner.DirectUnpicklerWrapper)

    def test_old_reader_parameter_preserves_storage_description(self):
        self.bootstrap_fake_runtime()
        old = importlib.import_module("jittor_utils.load_pytorch_old")
        view = old.ArrayWrapper(np.arange(7), stride=(2,), size=(3,))
        self.assertIs(old.jittor_rebuild_var_direct(view, False, None), view)
        self.assertFalse(view.requires_grad)

    def test_legacy_storage_tables_are_local_and_reject_truncated_records(self):
        self.bootstrap_fake_runtime()
        owner = importlib.import_module("jittor.serialization.load_pytorch")
        token = ("storage", np.int32, "a", "cpu", 4, None)
        first, second = {}, {}
        a = owner._direct_storage(first, token)
        b = owner._direct_storage(second, token)
        self.assertIs(owner._direct_storage(first, token), a)
        view = owner._direct_storage(first, (*token[:-1], ("v", 1, 2)))
        view[:] = [5, 6]
        np.testing.assert_array_equal(a, [0, 5, 6, 0])
        np.testing.assert_array_equal(b, np.zeros(4))

        def stream(count, data, keys=('a',), declaration=token):
            file = io.BytesIO()
            for item in (0x1950a86a20f9469cfc6c, 1001, {}):
                pickle.dump(item, file)
            writer = pickle.Pickler(file)
            marker = object()
            writer.persistent_id = lambda obj: declaration if obj is marker else None
            writer.dump({"a": marker})
            pickle.dump(list(keys), file)
            file.write((count.to_bytes(8, "little") + data) * len(keys))
            file.seek(0)
            return file

        with self.assertRaisesRegex(RuntimeError, "Truncated checkpoint storage"):
            owner._load_direct(stream(4, bytes(12)))
        with self.assertRaisesRegex(RuntimeError, "Invalid checkpoint storage length"):
            owner._load_direct(stream(3, bytes(16)))
        for keys in ([], ["a", "a"], ["z"], ["v"], ["a", "v"]):
            with self.subTest(keys=keys), self.assertRaisesRegex(RuntimeError, "storage keys"):
                owner._load_direct(stream(4, a.tobytes(), keys, (*token[:-1], ("v", 1, 2))))
        only_view = owner._load_direct(stream(4, a.tobytes(), declaration=(*token[:-1], ("v", 1, 2))))
        np.testing.assert_array_equal(only_view["a"], [5, 6])
        result = owner._load_direct(stream(4, a.tobytes()))
        np.testing.assert_array_equal(result["a"], a)
        self.assertEqual(owner.deserialized_objects, {})

    def test_legacy_storage_declarations_are_consistent_and_in_bounds(self):
        self.bootstrap_fake_runtime()
        owner = importlib.import_module("jittor.serialization.load_pytorch")
        table = {}

        def load(view=None, *, key="a", dtype=np.int32, size=4, location="cpu"):
            return owner._direct_storage(table, ("storage", dtype, key, location, size, view))

        view = load(("v", 1, 2))
        self.assertIs(view, load(("v", np.int64(1), 2)))
        self.assertEqual(load(("end", 4, 0)).size, 0)
        for conflict in (dict(size=5), dict(dtype=np.float32), dict(location="cuda:0"),
                         dict(key="v"), dict(view=("a", 0, 4)), dict(view=("v", 0, 2)),
                         dict(view=("v", 1, 3)), dict(view=("v", 1, 2), key="b")):
            with self.subTest(conflict=conflict), self.assertRaises(ValueError):
                load(**conflict)
        for offset, length in ((-1, 1), (3, 2), (5, 0), (0, -1), (0.1, 2),
                               (1, True), (False, 1), (1, 2.0)):
            with self.subTest(offset=offset, length=length), self.assertRaises(ValueError):
                load(("bad", offset, length))
        for size in (-1, 1.0, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                load(key="bad", size=size)

    def test_checkpoint_layout_metadata_must_be_integers(self):
        self.bootstrap_fake_runtime()
        check = importlib.import_module("jittor.serialization._torch_layout").checked_layout
        self.assertEqual(check(np.int64(4), np.int32(1), (2,), (1,)), (1, (2,), (1,), 2))
        for bad in (0.5, -0.5, 1.0, False, np.bool_(True), "1"):
            for args in ((bad, 0, (0,), None), (4, bad, (2,), None),
                         (4, 0, (bad,), None), (4, 0, (2,), (bad,))):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    check(*args)
        with self.assertRaises(ValueError):
            check(-1, 0, (0,), None)

    def test_historical_rebuild_pickle_executes_canonical_algorithm(self):
        self.bootstrap_fake_runtime()
        args = (np.arange(8, dtype=np.int32), 2, (2, 2), (2, 1), False, {})
        payload = b"cjittor_utils.load_pytorch\njittor_rebuild\n"
        payload += pickle.dumps(args, protocol=0)[:-1] + b"R."
        np.testing.assert_array_equal(pickle.loads(payload), [[2, 3], [4, 5]])
        canonical = importlib.import_module("jittor.serialization.load_pytorch")
        self.assertIs(
            canonical.UnpicklerWrapper(io.BytesIO()).find_class(
                "torch._utils", "_rebuild_tensor_v2"),
            canonical.jittor_rebuild,
        )

    def test_service_failure_propagates_without_caching_a_result(self):
        def fail():
            raise OSError("reader unavailable")

        self.services.register_runtime_module("load_pytorch", fail)
        legacy = importlib.import_module("jittor_utils.load_pytorch")
        with self.assertRaisesRegex(OSError, "reader unavailable"):
            legacy.load_pytorch
        with self.assertRaisesRegex(RuntimeError, "already registered"):
            self.services.register_runtime_module("load_pytorch", lambda: None)

    def test_utility_endpoints_contain_no_runtime_import_or_algorithms(self):
        for name in MODULES + ("runtime_services",):
            tree = ast.parse((PYTHON_ROOT / "jittor" / "build" / "utils" / (name + ".py")).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse(any(a.name == "jittor" or a.name.startswith("jittor.")
                                         for a in node.names))
                elif isinstance(node, ast.ImportFrom):
                    self.assertFalse(node.module == "jittor" or (node.module or "").startswith("jittor."))
            if name != "runtime_services":
                self.assertFalse(any(isinstance(node, (ast.FunctionDef, ast.ClassDef))
                                     for node in ast.walk(tree)))


if __name__ == "__main__":
    unittest.main()
