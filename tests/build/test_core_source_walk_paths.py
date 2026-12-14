"""Host-only source-current path/freshness contracts; no Framework import."""
import ast
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


def load_functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)


class TestCoreSourceWalkPaths(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.tree = Path(self.temporary.name)
        (self.tree / "src/core").mkdir(parents=True)
        (self.tree / "src/core/common.h").write_text("header")
        (self.tree / "src/nested space").mkdir()
        (self.tree / "src/nested space/value.cc").write_text("value")
        (self.tree / "backends/acl").mkdir(parents=True)
        (self.tree / "backends/acl/__init__.py").write_text("")
        self.generator = self.tree / "generator.py"
        self.generator.write_text("initial")
        self.output = self.tree / "artifact.bin"
        self.output.write_bytes(b"Host metadata fixture, never a loaded Core")
        self.stamp = self.tree / "stamp.json"
        self.namespace = {"os": os, "json": json, "jittor_path": str(self.tree),
                          "core_output_path": str(self.output), "CORE_BUILD_STAMP_VERSION": 2}
        load_functions(ROOT / "python/jittor/build/utils/backend_resources.py",
                       ("core_root", "backend_root"), self.namespace)
        load_functions(ROOT / "python/jittor/build/compiler.py",
                       ("core_source_signature", "core_build_stamp_path",
                        "_core_output_signature", "core_build_is_current"), self.namespace)
        # A real filesystem/digest seam for immutable bootstrap configuration.
        # This fixture is not an installation or a Runtime qualification.
        self.namespace["core_build_ingredients"] = lambda: {
            "generator": hashlib.sha256(self.generator.read_bytes()).hexdigest()}
        self.previous_override = os.environ.pop("JITTOR_CORE_BUILD_STAMP_PATH", None)
        self.addCleanup(self.restore_override)
        os.environ["JITTOR_CORE_BUILD_STAMP_PATH"] = str(self.stamp)
        self.record_stamp()

    def restore_override(self):
        if self.previous_override is None:
            os.environ.pop("JITTOR_CORE_BUILD_STAMP_PATH", None)
        else:
            os.environ["JITTOR_CORE_BUILD_STAMP_PATH"] = self.previous_override

    def signature(self, root=None):
        return self.namespace["core_source_signature"](root=root)

    def current(self):
        return self.namespace["core_build_is_current"]()

    def record_stamp(self):
        self.record = {"stamp_version": 2,
                       "output": self.namespace["_core_output_signature"](),
                       "ingredients": self.namespace["core_build_ingredients"](),
                       "sources": self.signature(), "files": []}
        self.stamp.write_text(json.dumps(self.record))

    def test_paths_match_original_walk_including_symlinks(self):
        source = self.tree / "src"
        (source / "file-link").symlink_to(source / "core/common.h")
        (source / "directory-link").symlink_to(source / "core", target_is_directory=True)
        (source / "broken-link").symlink_to(source / "absent")
        expected = {}
        for top in ("src", "backends/acl"):
            root = self.tree / top
            for directory, _, names in os.walk(root):
                for name in names:
                    path = os.path.join(directory, name)
                    try:
                        info = os.stat(path)
                    except OSError:
                        continue
                    expected[os.path.join(top, os.path.relpath(path, root))] = [
                        info.st_mtime_ns, info.st_size]
        self.assertEqual(self.signature(), expected)
        self.assertEqual(self.signature(root=str(self.tree) + "/."), expected)

    def test_add_delete_and_edit_are_observed_each_call(self):
        self.assertEqual(self.current(), self.record)
        new = self.tree / "src/new.cc"
        new.write_text("new")
        self.assertFalse(self.current())
        new.unlink()
        self.assertEqual(self.current(), self.record)
        path = self.tree / "src/nested space/value.cc"
        path.write_text("edited same-byte-length")
        self.assertFalse(self.current())
        path.unlink()
        self.assertFalse(self.current())

    def test_generator_same_size_same_mtime_still_rejected(self):
        self.assertTrue(self.current())
        info = self.generator.stat()
        self.generator.write_text("changed")
        os.utime(self.generator, ns=(info.st_atime_ns, info.st_mtime_ns))
        self.assertFalse(self.current())

    def test_output_stamp_and_override_are_never_cached(self):
        self.assertTrue(self.current())
        self.output.write_bytes(b"changed Core metadata fixture")
        self.assertFalse(self.current())
        self.record_stamp()
        self.assertTrue(self.current())
        self.stamp.write_text(json.dumps({**self.record, "stamp_version": -1}))
        self.assertFalse(self.current())
        alternate = self.tree / "alternate-stamp.json"
        alternate.write_text("{}")
        os.environ["JITTOR_CORE_BUILD_STAMP_PATH"] = str(alternate)
        self.assertFalse(self.current())
        os.environ["JITTOR_CORE_BUILD_STAMP_PATH"] = str(self.stamp)
        self.stamp.write_text(json.dumps(self.record))
        self.assertEqual(self.current(), self.record)


if __name__ == "__main__":
    unittest.main()
