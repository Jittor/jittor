"""CUDA DSO selection and helper loading without framework or device startup."""
import ast
import glob
import importlib.util
import os
from pathlib import Path
import tempfile
import types
import unittest


ROOT = Path(__file__).resolve().parents[3]
COMPILER = ROOT / "python/jittor/build/compiler.py"


def extract_functions(path, names, namespace):
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise AssertionError("Loader function inventory changed")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


class TestCudaLibraryPreload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "python/jittor/build/utils/cuda_wheel.py"
        spec = importlib.util.spec_from_file_location("preload_test_cuda_wheel", path)
        cls.wheel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.wheel)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.calls = []

    def library(self, root, name, abi="13"):
        directory = self.root / root / "lib"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / ("lib" + name + ".so." + abi)
        path.write_bytes(b"filesystem fixture; never loaded")
        return str(path)

    def minimal_stack(self):
        versions = {name: self.wheel.reference_version(specifier)
                    for name, _, specifier, _ in self.wheel.CUDA13_COMPONENTS}
        return self.wheel.Cuda13WheelStack(
            {name: str(self.root / "minimal") for name in versions}, versions)

    def loader(self, stack=None, directories=(), error=None):
        def cdll(path, flags):
            self.calls.append((path, flags))
            if error is not None:
                raise error
            return object()
        namespace = dict(os=os, glob=glob, platform=types.SimpleNamespace(system=lambda: "Linux"),
                         cuda_wheel_stack=stack, cuda_lib_dirs=list(directories),
                         ctypes=types.SimpleNamespace(CDLL=cdll), dlopen_flags=123,
                         _loaded_cuda_libraries={})
        extract_functions(COMPILER, {"_cuda_library_sort_key", "find_cuda_library", "preload_cuda_library"}, namespace)
        return namespace["preload_cuda_library"], namespace

    def test_minimal_stack_uses_external_library_without_claiming_ownership(self):
        external = self.library("external", "nvrtc")
        stack = self.minimal_stack()
        self.assertEqual(stack.preload_paths("nvrtc"), [])
        self.assertFalse(stack.owns_path(external))
        preload, namespace = self.loader(stack, [str(Path(external).parent)])
        handle = preload("nvrtc", required=True)
        self.assertIs(handle, namespace["_loaded_cuda_libraries"][external])
        self.assertEqual(self.calls, [(external, 123)])
        self.assertFalse(stack.owns_path(external))

    def test_complete_stack_preserves_dependency_order(self):
        names = self.wheel.cudnn_preload_order(8)
        paths = [self.library("complete", name, "8" if name.startswith("cudnn") else "12")
                 for name in names]
        versions = {name: self.wheel.reference_version(specifier)
                    for name, _, specifier, _ in self.wheel.CUDA12_COMPONENTS}
        stack = self.wheel.CudaWheelStack({name: str(self.root / "complete") for name in versions}, versions)
        preload, namespace = self.loader(stack)
        handle = preload("cudnn", required=True)
        self.assertEqual([path for path, _ in self.calls], paths)
        self.assertIs(handle, namespace["_loaded_cuda_libraries"][paths[-1]])

    def test_no_stack_uses_normal_discovery(self):
        external = self.library("toolkit", "nvrtc")
        preload, _ = self.loader(directories=[str(Path(external).parent)])
        self.assertIsNotNone(preload("nvrtc"))
        self.assertEqual(self.calls, [(external, 123)])

    def test_cached_external_handle_is_not_loaded_twice(self):
        external = self.library("external", "nvrtc")
        preload, _ = self.loader(self.minimal_stack(), [str(Path(external).parent)])
        self.assertIs(preload("nvrtc"), preload("nvrtc", required=True))
        self.assertEqual(len(self.calls), 1)

    def test_optional_missing_library_does_not_load_anything(self):
        preload, _ = self.loader(self.minimal_stack())
        self.assertIsNone(preload("nvrtc"))
        self.assertEqual(self.calls, [])

    def test_required_missing_library_reports_requested_name(self):
        preload, _ = self.loader(self.minimal_stack())
        with self.assertRaisesRegex(RuntimeError, "CUDA library libnvrtc was not found"):
            preload("nvrtc", required=True)
        self.assertEqual(self.calls, [])

    def test_optional_does_not_hide_an_existing_library_load_error(self):
        external = self.library("external", "nvrtc")
        preload, namespace = self.loader(self.minimal_stack(), [str(Path(external).parent)],
                                         OSError("external NVRTC ABI failure"))
        with self.assertRaisesRegex(OSError, "external NVRTC ABI failure"):
            preload("nvrtc")
        self.assertEqual(namespace["_loaded_cuda_libraries"], {})
