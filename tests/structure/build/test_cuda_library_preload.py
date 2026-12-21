"""CUDA DSO selection and helper loading without framework or device startup."""
import ast
import glob
import importlib.util
import os
from pathlib import Path
import platform
import re
import tempfile
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[3]
COMPILER = ROOT / "python/jittor/build/compiler.py"


def extract_functions(path, names, namespace):
    nodes = [node for node in ast.parse(path.read_text(encoding="utf-8")).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise AssertionError("Loader function inventory changed")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


class _PreloadFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "python/jittor/build/utils/cuda_wheel.py"
        spec = importlib.util.spec_from_file_location("preload_test_cuda_wheel", path)
        cls.wheel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.wheel)

    def setUp(self):
        strict = mock.patch.dict(os.environ, {"JITTOR_CUDA_WHEEL_STRICT": "0"})
        strict.start()
        self.addCleanup(strict.stop)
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
        namespace = dict(os=os, glob=glob, platform=platform, re=re,
                         install_cuda=types.SimpleNamespace(cuda_wheel=self.wheel),
                         cuda_wheel_stack=stack, cuda_lib_dirs=list(directories),
                         ctypes=types.SimpleNamespace(CDLL=cdll), dlopen_flags=123,
                         _loaded_cuda_libraries={})
        extract_functions(COMPILER, {"_cuda_library_sort_key", "_cuda_library_candidates",
                                     "_find_external_nvrtc", "find_cuda_library",
                                     "preload_cuda_library"}, namespace)
        return namespace["preload_cuda_library"], namespace

    def assert_unavailable(self, preload, name="nvrtc"):
        self.assertIsNone(preload(name))
        with self.assertRaisesRegex(RuntimeError, "CUDA library lib%s was not found" % name):
            preload(name, required=True)
        self.assertEqual(self.calls, [])


class TestWindowsCudaLibraryPreload(_PreloadFixture):
    def test_dll_discovery_only_without_a_wheel_stack(self):
        dll = self.root / "nvrtc64_130_0.dll"
        dll.touch()
        preload, namespace = self.loader(self.minimal_stack(), [str(self.root)])
        namespace["os"] = types.SimpleNamespace(name="nt", path=os.path, environ=os.environ)
        namespace["platform"] = types.SimpleNamespace(system=lambda: "Windows")
        self.assert_unavailable(preload)
        namespace["cuda_wheel_stack"] = None
        preload("nvrtc", required=True)
        self.assertEqual(self.calls, [(str(dll), 123)])


@unittest.skipUnless(platform.system() == "Linux", "Fixtures use Linux CUDA shared-library names")
class TestCudaLibraryPreload(_PreloadFixture):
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

    def test_wrong_nvrtc_major_is_rejected(self):
        external = self.library("external", "nvrtc", "12")
        preload, _ = self.loader(self.minimal_stack(), [str(Path(external).parent)])
        self.assert_unavailable(preload)

    def test_toolkit_with_multiple_majors_uses_wheel_abi(self):
        self.library("minimal", "cudart")
        self.library("toolkit", "nvrtc", "12")
        expected = self.library("toolkit", "nvrtc", "13")
        nvcc = self.root / "toolkit" / "bin" / "nvcc"
        nvcc.parent.mkdir()
        nvcc.touch(mode=0o755)
        preload, namespace = self.loader(self.minimal_stack())
        namespace.update(nvcc_path=str(nvcc), nvcc_version=(12, 8), cc_flags="",
                         jittor_path=str(ROOT), backend_root=os.path.join)
        extract_functions(COMPILER, {"get_full_path_of_executable", "cuda_toolkit_include_dirs",
                                     "check_cuda", "cuda_library_link_flags"}, namespace)
        namespace["check_cuda"]()
        preload("nvrtc", required=True)
        self.assertEqual(self.calls, [(expected, 123)])

    def test_cuda12_runtime_with_nvcc13_uses_versioned_nvrtc12(self):
        # Simulate a missing file after resolution. CUDA 12 normally requires NVRTC.
        stack = self.wheel.CudaWheelStack({}, {"cuda_runtime": "12.8"})
        self.library("toolkit", "nvrtc", "13")
        expected = self.library("toolkit", "nvrtc", "12.8.93")
        preload, namespace = self.loader(stack, [str(Path(expected).parent)])
        namespace["nvcc_version"] = (13, 0)
        preload("nvrtc", required=True)
        self.assertEqual(self.calls, [(expected, 123)])

    def test_nvrtc_symlink_must_resolve_to_matching_abi(self):
        # Keep the targets out of the search directory so only the link is visible.
        target12 = self.library("targets", "nvrtc", "12")
        target13 = self.library("targets", "nvrtc", "13")
        directory = self.root / "links"
        directory.mkdir()
        link = directory / "libnvrtc.so"
        preload, _ = self.loader(self.minimal_stack(), [str(directory)])
        link.symlink_to(target12)
        self.assert_unavailable(preload)
        link.unlink()
        link.symlink_to(target13)
        preload("nvrtc", required=True)
        self.assertEqual(self.calls, [(target13, 123)])

    def test_unverified_nvrtc_files_are_rejected(self):
        directory = self.root / "external"
        directory.mkdir()
        (directory / "libnvrtc.so").touch()
        (directory / "libnvrtc.so.130").touch()
        (directory / "libnvrtc.so.13.bak").touch()
        (directory / "libnvrtc.so.13").symlink_to(self.library("targets", "nvrtc", "12"))
        preload, _ = self.loader(self.minimal_stack(), [str(directory)])
        self.assert_unavailable(preload)

    def test_strict_mode_only_loads_wheel_nvrtc(self):
        external = self.library("external", "nvrtc")
        preload, _ = self.loader(self.minimal_stack(), [str(Path(external).parent)])
        for value in ("1", " Yes "):
            with self.subTest(value=value), mock.patch.dict(os.environ, JITTOR_CUDA_WHEEL_STRICT=value):
                self.assert_unavailable(preload)
        wheel = self.library("minimal", "nvrtc")
        with mock.patch.dict(os.environ, JITTOR_CUDA_WHEEL_STRICT="1"):
            preload("nvrtc", required=True)
        self.assertEqual(self.calls, [(wheel, 123)])

    def test_other_missing_wheel_libraries_do_not_use_toolkit(self):
        for name, abi in (("cufft", "12"), ("cublas", "13"), ("unknown", "13")):
            with self.subTest(name=name):
                external = self.library("external", name, abi)
                preload, _ = self.loader(self.minimal_stack(), [str(Path(external).parent)])
                self.assert_unavailable(preload, name)

    def test_wheel_load_error_never_retries_external_nvrtc(self):
        wheel = self.library("minimal", "nvrtc")
        external = self.library("external", "nvrtc")
        for required in (False, True):
            with self.subTest(required=required):
                self.calls.clear()
                error = OSError("wheel NVRTC load failed")
                preload, namespace = self.loader(self.minimal_stack(), [str(Path(external).parent)], error)
                with self.assertRaises(OSError) as raised:
                    preload("nvrtc", required=required)
                self.assertIs(raised.exception, error)
                self.assertEqual(self.calls, [(wheel, 123)])
                self.assertEqual(namespace["_loaded_cuda_libraries"], {})
