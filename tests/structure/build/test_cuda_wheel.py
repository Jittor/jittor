# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************

from __future__ import print_function

import hashlib
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock


# Load the leaf module directly: importing ``jittor`` would initialize the
# compiler and turn these filesystem-only tests into CUDA integration tests.
_MODULE_PATH = (
    Path(__file__).resolve().parents[3] / "python" / "jittor" / "build" / "utils" / "cuda_wheel.py"
)
_CACHE_ROOT = Path(
    os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
).expanduser()
_TEMP_ROOT = Path(
    os.environ.get(
        "JITTOR_TEST_STATE_ROOT",
        _CACHE_ROOT / "jittor" / "tests",
    )
).expanduser() / "test_cuda_wheel"
cuda_wheel = None


def setUpModule():
    global cuda_wheel
    _TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("jittor_cuda_wheel_test", _MODULE_PATH)
    cuda_wheel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cuda_wheel)


_REQUIRED_HEADERS = {
    "cuda_runtime": "cuda_runtime.h",
    "cuda_cccl": os.path.join("cub", "cub.cuh"),
    "cublas": "cublas.h",
    "cudnn": "cudnn.h",
    "cufft": "cufft.h",
    "curand": "curand.h",
    "cusparse": "cusparse.h",
    "nccl": "nccl.h",
}

# The cuDNN libraries are added per fixture: which ones exist, and at which
# ABI, is what the cuDNN major version decides.
_LIBRARY_ABIS = {
    "cudart": "12",
    "cublas": "12",
    "cublasLt": "12",
    "nvrtc": "12",
    "nvrtc-builtins": "12.2",
    "cufft": "11",
    "curand": "10",
    "cusparse": "12",
    "nvJitLink": "12",
    "nvToolsExt": "1",
    "nccl": "2",
}


class _FakeDistribution:
    def __init__(self, version, site_packages, name="", requires=None):
        self.version = version
        self.site_packages = Path(site_packages)
        self.metadata = {"Name": name}
        self.requires = list(requires or ())

    def locate_file(self, relative_path):
        return self.site_packages / relative_path


class _DistributionRegistry:
    def __init__(self, distributions):
        self.distributions = distributions
        self.calls = []

    def __call__(self, name):
        self.calls.append(name)
        try:
            return self.distributions[name]
        except KeyError:
            raise cuda_wheel.importlib_metadata.PackageNotFoundError(name)


class _WheelStackFixture:
    """Build a complete wheel stack with every package under its own prefix.

    ``cudnn_version`` overrides the cuDNN wheel's version, which is the one
    component jittor accepts a range of. The split libraries laid down follow
    that version's major, so a cuDNN 9 fixture contains cuDNN 9's libraries
    and none of cuDNN 8's.
    """

    def __init__(self, base, cudnn_version=None):
        self.base = Path(base) / "wheel roots"
        self.components = {}
        self.distributions = {}
        self.library_paths = {}
        self.versions = {}

        for component, dist_name, specifier, relative_path in cuda_wheel.CUDA12_COMPONENTS:
            version = cuda_wheel.reference_version(specifier)
            if component == "cudnn" and cudnn_version is not None:
                version = cudnn_version
            self.versions[component] = version
            site_packages = self.base / dist_name / "site-packages"
            component_root = site_packages / relative_path
            (component_root / "include").mkdir(parents=True)
            (component_root / "lib").mkdir()
            self.components[component] = Path(os.path.abspath(component_root))
            self.distributions[dist_name] = _FakeDistribution(version, site_packages)

        for component, header in _REQUIRED_HEADERS.items():
            header_path = self.components[component] / "include" / header
            header_path.parent.mkdir(parents=True, exist_ok=True)
            header_path.touch()

        self.cudnn_major = int(self.versions["cudnn"].split(".")[0])
        abis = dict(_LIBRARY_ABIS)
        abis["cudnn"] = str(self.cudnn_major)
        for name in cuda_wheel.CUDNN_SPLIT_LIBRARIES.get(self.cudnn_major, ()):
            abis[name] = str(self.cudnn_major)

        for name, abi in abis.items():
            component = cuda_wheel.LIBRARY_COMPONENTS[name]
            path = self.components[component] / "lib" / ("lib%s.so.%s" % (name, abi))
            path.touch()
            self.library_paths[name] = Path(os.path.abspath(path))

        self.registry = _DistributionRegistry(self.distributions)

    def discover(self, nvcc_version="12.2.140", strict=True):
        return cuda_wheel.discover_cuda_wheel_stack(
            nvcc_version=nvcc_version,
            distribution=self.registry,
            strict=strict,
        )


@unittest.skipUnless(os.name == "posix" and os.uname().sysname == "Linux",
                     "CUDA component wheels use Linux shared-library names")
class TestCudaWheel(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(dir=str(_TEMP_ROOT))
        self.addCleanup(self.temporary_directory.cleanup)
        self.fixture = _WheelStackFixture(self.temporary_directory.name)
        disable = mock.patch.dict(
            os.environ, {"JITTOR_CUDA_WHEEL_DISABLE": ""}, clear=False
        )
        disable.start()
        self.addCleanup(disable.stop)

    def test_discovers_exact_versions_across_distribution_roots(self):
        stack = self.fixture.discover()

        expected_packages = [entry[1] for entry in cuda_wheel.CUDA12_COMPONENTS]
        self.assertEqual(self.fixture.registry.calls, expected_packages)
        self.assertEqual(stack.components, {
            component: str(self.fixture.components[component])
            for component, _, _, _ in cuda_wheel.CUDA12_COMPONENTS
        })
        self.assertEqual(stack.versions, self.fixture.versions)
        self.assertEqual(len(stack.include_dirs()), len(cuda_wheel.CUDA12_COMPONENTS))
        self.assertEqual(len(stack.lib_dirs()), len(cuda_wheel.CUDA12_COMPONENTS))

    def test_versioned_only_shared_object_gets_exact_linker_flag(self):
        stack = self.fixture.discover()
        library = self.fixture.library_paths["cudnn"]

        self.assertFalse((library.parent / "libcudnn.so").exists())
        self.assertEqual(stack.find_library("cudnn"), str(library))
        self.assertEqual(
            stack.linker_flags("cudnn"),
            '-L"%s" -l:libcudnn.so.8' % library.parent,
        )

    def test_preload_paths_follow_dependency_order(self):
        stack = self.fixture.discover()

        expected = [
            str(self.fixture.library_paths[name])
            for name in cuda_wheel.cudnn_preload_order(8)
        ]
        self.assertEqual(stack.preload_order("cudnn"),
                         cuda_wheel.cudnn_preload_order(8))
        self.assertEqual(stack.preload_paths("cudnn"), expected)
        self.assertEqual(
            stack.preload_paths("cusparse"),
            [
                str(self.fixture.library_paths[name])
                for name in cuda_wheel.PRELOAD_ORDER["cusparse"]
            ],
        )

    def test_wrong_component_version_is_rejected(self):
        package = "nvidia-cuda-runtime-cu12"
        self.fixture.distributions[package].version = "12.2.139"

        self.assertIsNone(self.fixture.discover(strict=False))
        with self.assertRaisesRegex(
                cuda_wheel.CudaWheelError,
                r"nvidia-cuda-runtime-cu12>=12\.2\.140,<13 is required, "
                r"found 12\.2\.139"):
            self.fixture.discover(strict=True)

    def test_cudnn_is_a_range_because_torch_pins_its_own(self):
        """An exact cuDNN pin made jittor[cuda12] and torch uninstallable.

        pip resolves two different ``==`` pins on one distribution as a
        conflict, and every modern torch pins its own cuDNN 9. So this one
        component is a range -- and the range is what is checked.
        """
        self.fixture.distributions["nvidia-cudnn-cu12"].version = "8.9.6.50"
        self.assertIsNone(self.fixture.discover(strict=False))
        with self.assertRaisesRegex(
                cuda_wheel.CudaWheelError,
                r"nvidia-cudnn-cu12>=8\.9\.7,<10 is required, found 8\.9\.6\.50"):
            self.fixture.discover(strict=True)

        # Inside the range, any patch level is accepted rather than one exact
        # string, which is the whole point.
        self.fixture.distributions["nvidia-cudnn-cu12"].version = "8.9.7.29"
        self.assertIsNotNone(self.fixture.discover())

    def test_a_declined_stack_says_why(self):
        """The diagnostic used to be built and then dropped by `return None`.

        The user who installed jittor[cuda12] and then let something upgrade
        one wheel got the system CUDA in silence, and met the consequence
        several minutes later as an unrelated-looking error with no visible
        cause.
        """
        self.fixture.distributions["nvidia-cudnn-cu12"].version = "8.9.6.50"
        report = cuda_wheel.inspect_cuda_wheel_stack(
            nvcc_version="12.2.140", distribution=self.fixture.registry)

        self.assertIsNone(report.stack)
        self.assertIn("nvidia-cudnn-cu12>=8.9.7,<10 is required, found 8.9.6.50",
                      report.reason)
        # Some of the stack is installed, so the caller should say so out loud
        # rather than at log level v.
        self.assertEqual(report.present, len(cuda_wheel.CUDA12_COMPONENTS))
        self.assertFalse(report.broken)

    def test_a_machine_with_none_of_the_stack_is_not_a_broken_install(self):
        registry = _DistributionRegistry({})
        report = cuda_wheel.inspect_cuda_wheel_stack(
            nvcc_version="12.2.140", distribution=registry)

        self.assertIsNone(report.stack)
        self.assertEqual(report.present, 0)
        self.assertFalse(report.broken)
        # And it must not raise by default: running against the system CUDA is
        # a supported configuration, and torch pulls in some of these wheels
        # at its own versions on plenty of machines.
        self.assertIsNone(cuda_wheel.discover_cuda_wheel_stack(
            nvcc_version="12.2.140", distribution=registry))

    def test_a_complete_but_unusable_stack_is_fatal_by_default(self):
        """Nothing but a broken jittor[cuda12] can produce this.

        Every pinned wheel is installed at its pinned version and the set is
        still missing a library, so there is no third party whose dependency
        resolution could have caused it and nothing to fall back to quietly.
        """
        library = self.fixture.library_paths["cudnn"]
        library.unlink()

        report = cuda_wheel.inspect_cuda_wheel_stack(
            nvcc_version="12.2.140", distribution=self.fixture.registry)
        self.assertIsNone(report.stack)
        self.assertTrue(report.broken)
        self.assertIn("libcudnn", report.reason)

        with self.assertRaises(cuda_wheel.CudaWheelError):
            cuda_wheel.discover_cuda_wheel_stack(
                nvcc_version="12.2.140", distribution=self.fixture.registry)

    def test_wrong_nvcc_version_is_rejected_before_metadata_lookup(self):
        def unexpected_distribution(_):
            self.fail("distribution metadata should not be read for incompatible nvcc")

        self.assertIsNone(cuda_wheel.discover_cuda_wheel_stack(
            nvcc_version="14.0.0",
            distribution=unexpected_distribution,
            strict=False,
        ))
        with self.assertRaisesRegex(
                cuda_wheel.CudaWheelError,
                r"require nvcc 12\.2 through 13\.x, found 11\.8\.89"):
            cuda_wheel.discover_cuda_wheel_stack(
                nvcc_version="11.8.89",
                distribution=unexpected_distribution,
                strict=True,
            )

    def test_fingerprint_is_order_independent_and_version_sensitive(self):
        stack = self.fixture.discover()
        version_text = ";".join(
            "%s=%s" % (component, self.fixture.versions[component])
            for component, _, _, _ in cuda_wheel.CUDA12_COMPONENTS
        )
        digest = hashlib.sha256(version_text.encode("ascii")).hexdigest()[:12]
        self.assertEqual(stack.fingerprint, "pipcu122_" + digest)

        reversed_stack = cuda_wheel.CudaWheelStack(
            dict(reversed(list(stack.components.items()))),
            dict(reversed(list(stack.versions.items()))),
        )
        self.assertEqual(reversed_stack.fingerprint, stack.fingerprint)

        changed_versions = dict(stack.versions)
        changed_versions["cudnn"] = "8.9.7.30"
        changed_stack = cuda_wheel.CudaWheelStack(stack.components, changed_versions)
        self.assertNotEqual(changed_stack.fingerprint, stack.fingerprint)

        # cuDNN is a range now, so two accepted cuDNNs coexist in the wild.
        # They must not share a compilation cache: the headers differ.
        cudnn9 = dict(stack.versions, cudnn="9.5.1.17")
        self.assertNotEqual(
            cuda_wheel.CudaWheelStack(stack.components, cudnn9).fingerprint,
            stack.fingerprint)


@unittest.skipUnless(os.name == "posix" and os.uname().sysname == "Linux",
                     "CUDA component wheels use Linux shared-library names")
class TestCudnnMajorDecidesTheLayout(unittest.TestCase):
    """cuDNN 9 renamed every split library, so the major picks the set.

    Before cuDNN 9 was supported at all, the six cuDNN 8 names were a
    constant. Validating and preloading them on a cuDNN 9 install fails at
    "libcudnn_ops_infer.so is missing" -- a name that no longer exists in any
    cuDNN, which says nothing about the version being the reason.
    """

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(dir=str(_TEMP_ROOT))
        self.addCleanup(self.temporary_directory.cleanup)
        disable = mock.patch.dict(
            os.environ, {"JITTOR_CUDA_WHEEL_DISABLE": ""}, clear=False
        )
        disable.start()
        self.addCleanup(disable.stop)

    def _fixture(self, cudnn_version):
        return _WheelStackFixture(self.temporary_directory.name, cudnn_version)

    def test_the_split_library_names_are_disjoint_between_majors(self):
        self.assertFalse(
            set(cuda_wheel.CUDNN_SPLIT_LIBRARIES[8])
            & set(cuda_wheel.CUDNN_SPLIT_LIBRARIES[9]),
            "if any name were shared, testing one major would not prove the "
            "other is handled")

    def test_a_cudnn_9_stack_resolves_and_preloads_cudnn_9s_libraries(self):
        fixture = self._fixture("9.5.1.17")
        stack = fixture.discover()

        self.assertEqual(stack.cudnn_major, 9)
        self.assertEqual(stack.versions["cudnn"], "9.5.1.17")
        self.assertEqual(
            stack.linker_flags("cudnn"),
            '-L"%s" -l:libcudnn.so.9' % fixture.library_paths["cudnn"].parent)
        self.assertEqual(stack.preload_order("cudnn"),
                         cuda_wheel.cudnn_preload_order(9))
        self.assertEqual(
            stack.preload_paths("cudnn"),
            [str(fixture.library_paths[name])
             for name in cuda_wheel.cudnn_preload_order(9)])

    def test_a_cudnn_9_stack_is_not_asked_for_cudnn_8s_libraries(self):
        """The fixture lays down no cudnn_ops_infer, and that is not a defect."""
        fixture = self._fixture("9.5.1.17")
        self.assertNotIn("cudnn_ops_infer", fixture.library_paths)
        self.assertIsNotNone(fixture.discover())

    def test_a_cudnn_8_stack_still_needs_cudnn_8s_libraries(self):
        fixture = self._fixture("8.9.7.29")
        (fixture.library_paths["cudnn_adv_train"]).unlink()

        report = cuda_wheel.inspect_cuda_wheel_stack(
            nvcc_version="12.2.140", distribution=fixture.registry)
        self.assertIsNone(report.stack)
        self.assertIn("libcudnn_adv_train", report.reason)

    def test_an_unsupported_cudnn_major_is_named_as_the_reason(self):
        """A cuDNN 10 wheel is out of range, and the message says so.

        Without this the failure would be "libcudnn_graph is missing", which
        blames a file for the version that has no such file.
        """
        fixture = self._fixture("10.0.0.1")
        report = cuda_wheel.inspect_cuda_wheel_stack(
            nvcc_version="12.2.140", distribution=fixture.registry)

        self.assertIsNone(report.stack)
        self.assertIn("nvidia-cudnn-cu12>=8.9.7,<10 is required, found 10.0.0.1",
                      report.reason)


class TestCuda13Toolchain(unittest.TestCase):
    def setUp(self):
        _TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=str(_TEMP_ROOT))
        self.addCleanup(self.directory.cleanup)
        self.site = Path(self.directory.name) / "site-packages"
        self.root = self.site / "nvidia/cu13"
        # Actual CUDA 13.0 wheel layout, including the separate CCCL prefix.
        for file in ("bin/nvcc", "include/cuda_runtime.h", "include/crt/host_config.h",
                     "nvvm/bin/cicc", "nvvm/libdevice/libdevice.10.bc", "lib/libcudadevrt.a",
                     "include/cccl/cub/cub.cuh", "include/cccl/thrust/version.h",
                     "include/cccl/cuda/std/version", "lib/libcudart.so.13"):
            path = self.root / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (self.root / "bin/nvcc").chmod(0o755)
        self.distributions = {
            name: _FakeDistribution(cuda_wheel.reference_version(spec), self.site)
            for _, name, spec, _ in cuda_wheel.CUDA13_COMPONENTS
        }
        self.registry = _DistributionRegistry(self.distributions)

    def resolve(self):
        return cuda_wheel.discover_cuda_wheel_stack("13.0.88", self.registry)

    def test_compiler_runtime_and_cccl_resolve_without_math_libraries(self):
        stack = self.resolve()
        self.assertEqual(stack.include_dirs(), [str(self.root / "include"), str(self.root / "include/cccl")])
        self.assertEqual(stack.lib_dirs(), [str(self.root / "lib")])
        self.assertEqual(stack.find_library("cudart"), str(self.root / "lib/libcudart.so.13"))
        self.assertEqual(cuda_wheel.discover_wheel_nvcc(self.registry), str(self.root / "bin/nvcc"))
        self.assertIsNone(stack.component_dir("cudnn"))
        self.assertIsNone(stack.find_library("cublas"))
        self.assertEqual(stack.preload_paths("cudnn"), [])

    def test_missing_cccl_or_nvvm_is_a_fatal_installation_error(self):
        for relative in ("include/cccl/cub/cub.cuh", "nvvm/libdevice/libdevice.10.bc"):
            path = self.root / relative
            path.unlink()
            with self.assertRaisesRegex(cuda_wheel.CudaWheelError, relative):
                self.resolve()
            path.touch()

    def test_optional_cudnn_uses_the_selected_toolchain_sibling(self):
        cudnn = self.site / "nvidia/cudnn"
        (cudnn / "include").mkdir(parents=True)
        (cudnn / "include/cudnn.h").touch()
        (cudnn / "lib").mkdir()
        library = cudnn / "lib/libcudnn.so.9"
        library.touch()
        stack = self.resolve()
        self.assertEqual(stack.component_dir("cudnn"), str(cudnn))
        self.assertEqual(stack.include_dirs("cudnn"), [str(cudnn / "include")])
        self.assertEqual(stack.lib_dirs("cudnn"), [str(cudnn / "lib")])
        self.assertEqual(stack.preload_paths("cudnn"), [str(library)])

    def test_optional_nvrtc_uses_the_selected_cuda13_prefix(self):
        stack = self.resolve()
        self.assertEqual(stack.preload_paths("nvrtc"), [])
        library = self.root / "lib/libnvrtc.so.13"
        library.touch()
        unselected = self.site / "nvidia/cuda_nvrtc/lib/libnvrtc.so"
        unselected.parent.mkdir(parents=True)
        unselected.touch()
        self.assertEqual(stack.find_library("nvrtc"), str(library))
        self.assertEqual(stack.preload_paths("nvrtc"), [str(library)])
        # The optional math library does not move the pinned toolchain.
        self.assertEqual(stack.component_dir("cuda_nvcc"), str(self.root))
        self.assertEqual(stack.lib_dirs(), [str(self.root / "lib")])

    def test_cudnn_from_another_environment_is_not_combined(self):
        other = self.site.parent / "other/site-packages/nvidia/cudnn"
        (other / "include").mkdir(parents=True)
        (other / "include/cudnn.h").touch()
        self.assertIsNone(self.resolve().component_dir("cudnn"))

    def test_newer_unbounded_transitive_dependency_is_rejected(self):
        self.distributions["nvidia-nvvm"].version = "13.4.92"
        with self.assertRaisesRegex(
                cuda_wheel.CudaWheelError,
                r"CUDA 13 toolchain minor mismatch: nvidia-nvvm is 13\.4\.92, expected 13\.0\.x"):
            self.resolve()

    def test_components_in_different_environments_cannot_be_combined(self):
        other = self.site.parent / "other/site-packages"
        (other / "nvidia/cu13").mkdir(parents=True)
        self.distributions["nvidia-nvvm"].site_packages = other
        with self.assertRaisesRegex(cuda_wheel.CudaWheelError, "must share one"):
            self.resolve()

    def test_empty_system_cuda13_does_not_raise_but_partial_wheels_do(self):
        empty = _DistributionRegistry({})
        self.assertIsNone(cuda_wheel.discover_cuda_wheel_stack("13.0.88", empty))
        self.assertIsNone(cuda_wheel.discover_wheel_nvcc(empty))
        del self.distributions["nvidia-cuda-crt"]
        with self.assertRaisesRegex(cuda_wheel.CudaWheelError, "nvidia-cuda-crt is not installed"):
            self.resolve()

    def test_unexecutable_compiler_is_not_discovered(self):
        (self.root / "bin/nvcc").chmod(0o644)
        with self.assertRaisesRegex(cuda_wheel.CudaWheelError, "executable"):
            cuda_wheel.discover_wheel_nvcc(self.registry)

    def test_broken_metadata_is_propagated(self):
        def broken(_):
            raise OSError("unreadable metadata")
        with self.assertRaisesRegex(OSError, "unreadable metadata"):
            cuda_wheel.inspect_cuda_wheel_stack("13.0.88", broken)

    def test_coherent_newer_cuda13_minor_stack_resolves(self):
        for name in ("nvidia-cuda-nvcc", "nvidia-cuda-runtime", "nvidia-cuda-crt", "nvidia-nvvm"):
            self.distributions[name].version = "13.4.92"
        self.distributions["nvidia-cuda-cccl"].version = "13.3.4.3.1"
        stack = cuda_wheel.discover_cuda_wheel_stack("13.4.92", self.registry)
        self.assertIsNotNone(stack)
        self.assertEqual(stack.cuda_version, "13.4")
        self.assertTrue(stack.fingerprint.startswith("pipcu134_"))


@unittest.skipUnless(os.name == "posix" and os.uname().sysname == "Linux",
                     "CUDA component wheels use Linux shared-library names")
class TestMultiVersionCudaWheelStacks(unittest.TestCase):
    def setUp(self):
        _TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=str(_TEMP_ROOT))
        self.addCleanup(self.directory.cleanup)
        disable = mock.patch.dict(
            os.environ, {"JITTOR_CUDA_WHEEL_DISABLE": ""}, clear=False
        )
        disable.start()
        self.addCleanup(disable.stop)

    def test_cuda12_minor_stacks_resolve_with_distinct_fingerprints(self):
        # Mirrors torch 2.8 / jittor[cu128] versions plus CUDA 12.9 nvtx3interop.
        fixture = _WheelStackFixture(self.directory.name, cudnn_version="9.10.2.21")
        overrides = {
            "nvidia-cuda-runtime-cu12": "12.8.90",
            "nvidia-cublas-cu12": "12.8.4.1",
            "nvidia-cuda-nvrtc-cu12": "12.8.93",
            "nvidia-cufft-cu12": "11.3.3.83",
            "nvidia-curand-cu12": "10.3.9.90",
            "nvidia-cusparse-cu12": "12.5.8.93",
            "nvidia-nvjitlink-cu12": "12.8.93",
            "nvidia-nvtx-cu12": "12.8.90",
            "nvidia-nccl-cu12": "2.27.3",
        }
        for dist_name, version in overrides.items():
            fixture.distributions[dist_name].version = version

        stack128 = fixture.discover(nvcc_version="12.8.93")
        self.assertEqual(stack128.cuda_version, "12.8")
        self.assertEqual(stack128.cuda_major, 12)
        self.assertTrue(stack128.fingerprint.startswith("pipcu128_"))

        # CUDA 12.9 ships libnvtx3interop.so.1 instead of libnvToolsExt.so.1.
        fixture.distributions["nvidia-cuda-runtime-cu12"].version = "12.9.79"
        fixture.distributions["nvidia-nvtx-cu12"].version = "12.9.79"
        fixture.library_paths["nvToolsExt"].unlink()
        nvtx3 = fixture.components["nvtx"] / "lib" / "libnvtx3interop.so.1"
        nvtx3.touch()
        stack129 = fixture.discover(nvcc_version="12.9.86")
        self.assertEqual(stack129.cuda_version, "12.9")
        self.assertTrue(stack129.fingerprint.startswith("pipcu129_"))
        self.assertNotEqual(stack128.fingerprint, stack129.fingerprint)
        self.assertEqual(stack129.find_library("nvtx3interop"), str(nvtx3))

    def test_cuda12_with_pip_nvcc13_fallback_selects_cuda12_stack(self):
        # Installing jittor[cuda12] / jittor[cu128] brings CUDA 12 runtime wheels,
        # CCCL 2.8, and the pip CUDA 13 nvcc fallback toolchain (without CUDA 13
        # math libraries). Inspection with nvcc 13 must select the CUDA 12 stack.
        fixture = _WheelStackFixture(self.directory.name, cudnn_version="9.10.2.21")
        fixture.distributions["nvidia-cuda-runtime-cu12"].version = "12.8.90"
        site = Path(self.directory.name) / "pip-nvcc13" / "site-packages"
        cu13 = site / "nvidia" / "cu13"
        for rel in ("bin/nvcc", "include/cuda_runtime.h", "include/crt/host_config.h",
                    "nvvm/bin/cicc", "nvvm/libdevice/libdevice.10.bc",
                    "lib/libcudadevrt.a", "lib/libcudart.so.13",
                    "include/cccl/cub/cub.cuh", "include/cccl/thrust/version.h",
                    "include/cccl/cuda/std/version"):
            p = cu13 / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        (cu13 / "bin/nvcc").chmod(0o755)
        for _, dist_name, spec, _ in cuda_wheel.CUDA13_CORE_COMPONENTS:
            fixture.distributions[dist_name] = _FakeDistribution(
                cuda_wheel.reference_version(spec), site)

        self.assertFalse(cuda_wheel.has_full_cuda13_stack(fixture.registry))
        self.assertEqual(
            cuda_wheel.find_pip_nvcc(fixture.registry), str(cu13 / "bin/nvcc"))
        stack = cuda_wheel.discover_cuda_wheel_stack(
            "13.0.88", fixture.registry, nvcc_path=str(cu13 / "bin/nvcc"))
        self.assertEqual(stack.cuda_major, 12)
        self.assertEqual(stack.cuda_version, "12.8")

    def test_cuda12_without_cccl_accepts_nvcc12_and_declines_nvcc13(self):
        fixture = _WheelStackFixture(self.directory.name, cudnn_version="9.5.1.17")
        del fixture.distributions["nvidia-cuda-cccl-cu12"]

        stack12 = fixture.discover(nvcc_version="12.6.85")
        self.assertEqual(stack12.nvcc_max_major, 12)

        report13 = cuda_wheel.inspect_cuda_wheel_stack(
            "13.0.88", distribution=fixture.registry)
        self.assertIsNone(report13.stack)
        self.assertIn("nvidia-cuda-cccl-cu12==12.9.27", report13.reason)

    def test_out_of_range_component_reports_requirers(self):
        fixture = _WheelStackFixture(self.directory.name, cudnn_version="9.1.0.70")
        fixture.distributions["nvidia-cuda-runtime-cu12"].version = "12.1.105"
        installed = [
            _FakeDistribution("2.4.1", self.directory.name, name="torch",
                              requires=["nvidia-cuda-runtime-cu12==12.1.105"]),
            _FakeDistribution("2.0.2", self.directory.name, name="jittor",
                              requires=["nvidia-cuda-runtime-cu12>=12.2.140,<13; extra == 'cuda12'"]),
            _FakeDistribution("2.8.0", self.directory.name, name="other-pkg",
                              requires=["nvidia-cuda-runtime-cu12==12.8.90"]),
        ]
        report = cuda_wheel.inspect_cuda_wheel_stack(
            "12.4.131", distribution=fixture.registry,
            distributions=lambda: installed)
        self.assertIsNone(report.stack)
        self.assertEqual(
            report.requirers,
            ("torch 2.4.1 requires nvidia-cuda-runtime-cu12==12.1.105",))
        self.assertIn("torch 2.4.1 requires nvidia-cuda-runtime-cu12==12.1.105",
                      report.reason)

    def test_select_local_nvcc_skips_wheel_old_and_broken_compilers(self):
        base = Path(self.directory.name)
        wheel_nvcc = base / "site-packages/nvidia/cu13/bin/nvcc"
        old_nvcc = base / "cuda11/bin/nvcc"
        broken_nvcc = base / "cuda124/bin/nvcc"
        good_nvcc = base / "cuda128/bin/nvcc"
        for path in (wheel_nvcc, old_nvcc, broken_nvcc, good_nvcc):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            path.chmod(0o755)

        def version_of(path):
            if path == str(old_nvcc):
                return "11.8.89"
            if path == str(broken_nvcc):
                raise RuntimeError("cannot compile with g++: unsupported GNU version")
            if path == str(good_nvcc):
                return "12.8.93"
            raise AssertionError("unexpected path: " + path)

        chosen, skipped = cuda_wheel.select_local_nvcc(
            [str(wheel_nvcc), str(old_nvcc), str(broken_nvcc), str(good_nvcc)],
            version_of)
        self.assertEqual(chosen, str(good_nvcc))
        self.assertEqual(len(skipped), 2)
        self.assertIn("11.8.89", skipped[0][1])
        self.assertIn("unsupported GNU version", skipped[1][1])

    def test_full_cuda13_stack_resolves_and_preloads_math_and_comm_libs(self):
        site = Path(self.directory.name) / "cu13-full" / "site-packages"
        cu13 = site / "nvidia/cu13"
        cudnn = site / "nvidia/cudnn"
        nccl = site / "nvidia/nccl"
        for rel in ("bin/nvcc", "include/cuda_runtime.h", "include/crt/host_config.h",
                    "include/cublas.h", "include/cufft.h", "include/curand.h",
                    "include/cusparse.h",
                    "nvvm/bin/cicc", "nvvm/libdevice/libdevice.10.bc",
                    "lib/libcudadevrt.a", "lib/libcudart.so.13",
                    "lib/libcublas.so.13", "lib/libcublasLt.so.13",
                    "lib/libnvrtc.so.13", "lib/libnvrtc-builtins.so.13.0",
                    "lib/libcufft.so.12", "lib/libcurand.so.10",
                    "lib/libcusparse.so.12", "lib/libnvJitLink.so.13",
                    "lib/libnvtx3interop.so.1",
                    "include/cccl/cub/cub.cuh", "include/cccl/thrust/version.h",
                    "include/cccl/cuda/std/version"):
            p = cu13 / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        (cu13 / "bin/nvcc").chmod(0o755)
        (cudnn / "include").mkdir(parents=True)
        (cudnn / "include/cudnn.h").touch()
        (cudnn / "lib").mkdir()
        for name in ("cudnn",) + cuda_wheel.CUDNN_SPLIT_LIBRARIES[9]:
            (cudnn / "lib" / ("lib%s.so.9" % name)).touch()
        (nccl / "include").mkdir(parents=True)
        (nccl / "include/nccl.h").touch()
        (nccl / "lib").mkdir()
        (nccl / "lib/libnccl.so.2").touch()

        dists = {
            dist_name: _FakeDistribution(cuda_wheel.reference_version(spec), site)
            for _, dist_name, spec, _ in cuda_wheel.CUDA13_ALL_COMPONENTS
        }
        registry = _DistributionRegistry(dists)
        self.assertTrue(cuda_wheel.has_full_cuda13_stack(registry))
        stack = cuda_wheel.discover_cuda_wheel_stack(
            "13.0.88", registry, nvcc_path=str(cu13 / "bin/nvcc"))
        self.assertEqual(stack.cuda_version, "13.0")
        self.assertEqual(stack.cudnn_major, 9)
        self.assertEqual(stack.component_dir("cublas"), str(cu13))
        self.assertEqual(stack.component_dir("cudnn"), str(cudnn))
        self.assertEqual(stack.component_dir("nccl"), str(nccl))
        self.assertEqual(stack.preload_order("cudnn"), cuda_wheel.cudnn_preload_order(9))
        self.assertEqual(len(stack.preload_paths("cudnn")), len(cuda_wheel.cudnn_preload_order(9)))
        self.assertEqual(stack.preload_order("cublas"), ("cublasLt", "cublas"))
        self.assertEqual(stack.preload_order("nccl"), ("cudart", "nccl"))
        self.assertTrue(stack.find_library("nvtx3interop").endswith("libnvtx3interop.so.1"))

    def test_pyproject_declares_multi_version_cuda_extras_for_x86_64_and_aarch64(self):
        pyproject_path = Path(__file__).resolve().parents[3] / "pyproject.toml"
        text = pyproject_path.read_text(encoding="utf-8")
        try:
            import tomllib
            data = tomllib.loads(text)
        except ImportError:
            self.skipTest("tomllib requires Python 3.11+")
        extras = data["project"]["optional-dependencies"]
        for name in ("cuda12", "cu124", "cu126", "cu128", "cu129", "cu13", "cu130"):
            self.assertIn(name, extras)
            reqs = extras[name]
            joined = "\n".join(reqs)
            self.assertIn("nvidia-cuda-nvcc==", joined, name)
            self.assertIn("nvidia-cudnn-frontend>=1.30,<2", joined, name)
            self.assertIn("platform_machine == 'aarch64'", joined, name)
            self.assertIn("platform_machine == 'x86_64'", joined, name)
        self.assertNotIn("cuda13", extras)
        self.assertIn("nvidia-cuda-cccl-cu12==12.9.27", "\n".join(extras["cuda12"]))
        self.assertIn("nvidia-cudnn-cu13>=9,<10", "\n".join(extras["cu13"]))
        self.assertIn("nvidia-nccl-cu13>=2.27,<3", "\n".join(extras["cu13"]))

    def test_discover_jittor_nvcc_prefers_matching_minor_and_supports_slim_cache(self):
        site = Path(self.directory.name) / "jtnvcc" / "site-packages"
        nvcc124 = site / "jittor_nvcc/cu124/bin/nvcc"
        nvcc128 = site / "jittor_nvcc/cu128/bin/nvcc"
        for p in (nvcc124, nvcc128):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            p.chmod(0o755)
        dists = {
            "jittor-nvcc-cu124": _FakeDistribution("12.4.131", site),
            "jittor-nvcc-cu128": _FakeDistribution("12.8.93", site),
        }
        registry = _DistributionRegistry(dists)
        self.assertEqual(
            cuda_wheel.discover_jittor_nvcc("12.8", registry, cache_home=self.directory.name),
            str(nvcc128),
        )
        self.assertEqual(
            cuda_wheel.discover_jittor_nvcc("12.4", registry, cache_home=self.directory.name),
            str(nvcc124),
        )
        self.assertTrue(cuda_wheel.is_jittor_nvcc_path(str(nvcc128)))
        self.assertTrue(cuda_wheel.is_wheel_nvcc_path(str(nvcc128)))

        # Version mismatch in jittor-nvcc-cu128 raises cleanly.
        dists["jittor-nvcc-cu128"].version = "12.6.85"
        with self.assertRaisesRegex(cuda_wheel.CudaWheelError, r"jittor-nvcc-cu128 requires nvcc 12\.8\.x"):
            cuda_wheel.discover_jittor_nvcc("12.8", registry, cache_home=self.directory.name)

        # Slim jtnvcc cache fallback when no jittor-nvcc wheel is installed.
        cache_home = Path(self.directory.name) / "cache-home"
        cached_nvcc = cache_home / ".cache/jittor/jtnvcc/cu12.8/bin/nvcc"
        cached_nvcc.parent.mkdir(parents=True, exist_ok=True)
        cached_nvcc.touch()
        cached_nvcc.chmod(0o755)
        self.assertEqual(
            cuda_wheel.discover_jittor_nvcc("12.8", _DistributionRegistry({}), cache_home=str(cache_home)),
            str(cached_nvcc),
        )

        # Persistent config.json JITTOR_HOME is honoured when JITTOR_HOME env is unset.
        import json

        fake_user_home = Path(self.directory.name) / "user-home"
        cfg_file = fake_user_home / ".cache/jittor/config.json"
        cfg_file.parent.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text(json.dumps({"JITTOR_HOME": str(cache_home)}), encoding="utf-8")
        with mock.patch.dict(os.environ, {"HOME": str(fake_user_home)}, clear=False):
            os.environ.pop("JITTOR_HOME", None)
            self.assertEqual(
                cuda_wheel.discover_jittor_nvcc("12.8", _DistributionRegistry({})),
                str(cached_nvcc),
            )

    def test_build_nvcc_wheel_creates_valid_relocatable_wheel_and_tarball(self):
        import zipfile
        import tarfile

        builder_path = Path(__file__).resolve().parents[3] / "tools/release/build_nvcc_wheel.py"
        spec = importlib.util.spec_from_file_location("jittor_build_nvcc_wheel_test", builder_path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)

        fake_cuda = Path(self.directory.name) / "fake-cuda128"
        for rel in (
            "bin/nvcc", "bin/cudafe++", "bin/fatbinary", "bin/nvlink", "bin/ptxas", "bin/bin2c",
            "bin/crt/link.stub", "bin/crt/prelink.stub",
            "nvvm/bin/cicc", "nvvm/libdevice/libdevice.10.bc",
            "targets/x86_64-linux/include/crt/host_config.h",
            "targets/x86_64-linux/include/fatbinary_section.h",
            "targets/x86_64-linux/lib/libcudadevrt.a",
        ):
            p = fake_cuda / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"stub")
        (fake_cuda / "bin/nvcc").chmod(0o755)

        out_dir = Path(self.directory.name) / "dist"
        whl, tgz = builder.build_nvcc_wheel(
            fake_cuda, out_dir, arch="x86_64", version_override="12.8.93", also_tarball=True
        )
        self.assertEqual(whl.name, "jittor_nvcc_cu128-12.8.93-py3-none-manylinux_2_17_x86_64.whl")
        self.assertEqual(tgz.name, "jtnvcc_12.8.93_linux_x86_64.tar.xz")
        with zipfile.ZipFile(whl, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("jittor_nvcc/cu128/bin/nvcc", names)
            self.assertIn("jittor_nvcc/cu128/bin/nvcc.profile", names)
            self.assertIn("jittor_nvcc/cu128/include/crt/host_config.h", names)
            self.assertIn("jittor_nvcc/cu128/include/fatbinary_section.h", names)
            self.assertIn("jittor_nvcc/cu128/lib/libcudadevrt.a", names)
            self.assertIn("jittor_nvcc_cu128-12.8.93.dist-info/METADATA", names)
            self.assertIn("jittor_nvcc_cu128-12.8.93.dist-info/RECORD", names)
            profile_text = zf.read("jittor_nvcc/cu128/bin/nvcc.profile").decode("utf-8")
            self.assertIn("TOP              = $(_HERE_)/..", profile_text)
            nvcc_mode = (zf.getinfo("jittor_nvcc/cu128/bin/nvcc").external_attr >> 16) & 0o777
            self.assertEqual(nvcc_mode, 0o755)
        with tarfile.open(tgz, "r:xz") as tf:
            tnames = set(tf.getnames())
            self.assertIn("cu12.8/bin/nvcc", tnames)
            self.assertIn("cu12.8/include/crt/host_config.h", tnames)

    def test_discover_jittor_gcc_and_openmp_and_preflight(self):
        from unittest import mock
        from jittor_utils import cuda_wheel as ju_cuda_wheel
        from jittor_utils import preflight

        site = Path(self.directory.name) / "jtgcc" / "site-packages"
        gxx = site / "jittor_gcc/bin/g++"
        gomp = site / "jittor_gcc/lib/libgomp.so.1"
        gxx.parent.mkdir(parents=True, exist_ok=True)
        gomp.parent.mkdir(parents=True, exist_ok=True)
        gxx.write_text("#!/bin/sh\n", encoding="utf-8")
        gxx.chmod(0o755)
        gomp.write_bytes(b"elf")

        registry = _DistributionRegistry({
            "jittor-gcc": _FakeDistribution("12.4.0", site),
        })
        self.assertEqual(cuda_wheel.discover_jittor_gcc(registry), str(gxx))
        self.assertTrue(cuda_wheel.is_jittor_gcc_path(str(gxx)))
        self.assertFalse(cuda_wheel.is_jittor_gcc_path("/usr/bin/g++"))
        self.assertEqual(cuda_wheel.jittor_gcc_lib_dir(str(gxx)), str(gomp.parent))
        self.assertEqual(cuda_wheel.find_jittor_gcc_openmp(str(gxx)), str(gomp))
        self.assertIsNone(cuda_wheel.discover_jittor_gcc(_DistributionRegistry({})))

        with mock.patch("platform.system", return_value="Linux"), \
             mock.patch("shutil.which", return_value=None), \
             mock.patch("ctypes.util.find_library", return_value=None), \
             mock.patch.object(preflight, "build_env", return_value=""), \
             mock.patch.object(ju_cuda_wheel, "discover_jittor_gcc", return_value=str(gxx)):
            cc_res = preflight.check_compiler()
            self.assertEqual(cc_res.status, "ok")
            self.assertEqual(cc_res.detail, str(gxx))

            omp_res = preflight.check_openmp()
            self.assertEqual(omp_res.status, "ok")
            self.assertEqual(omp_res.detail, str(gomp))

        with mock.patch("platform.system", return_value="Linux"), \
             mock.patch("shutil.which", return_value=None), \
             mock.patch("ctypes.util.find_library", return_value=None), \
             mock.patch.object(preflight, "build_env", return_value=""), \
             mock.patch.object(ju_cuda_wheel, "discover_jittor_gcc", return_value=None):
            cc_fail = preflight.check_compiler()
            self.assertEqual(cc_fail.status, "fail")
            self.assertIn("pip install jittor-gcc", cc_fail.remedy)

            omp_fail = preflight.check_openmp()
            self.assertEqual(omp_fail.status, "fail")
            self.assertIn("pip install jittor-gcc", omp_fail.remedy)

    def test_build_gcc_wheel_creates_relocatable_symlink_free_wheel(self):
        import stat
        import zipfile

        builder_path = Path(__file__).resolve().parents[3] / "tools/release/build_gcc_wheel.py"
        spec = importlib.util.spec_from_file_location("jittor_build_gcc_wheel_test", builder_path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)

        triplet = "x86_64-conda-linux-gnu"
        ver = "12.4.0"
        fake_gcc = Path(self.directory.name) / "fake-gcc12"
        files = {
            f"bin/{triplet}-g++": b"g++",
            f"bin/{triplet}-gcc": b"gcc",
            f"bin/{triplet}-cpp": b"cpp",
            f"bin/{triplet}-ld.bfd": b"ld",
            f"bin/{triplet}-as": b"as",
            f"libexec/gcc/{triplet}/{ver}/cc1": b"cc1",
            f"libexec/gcc/{triplet}/{ver}/cc1plus": b"cc1plus",
            f"libexec/gcc/{triplet}/{ver}/collect2": b"collect2",
            f"libexec/gcc/{triplet}/{ver}/liblto_plugin.so": b"lto",
            f"libexec/gcc/{triplet}/{ver}/lto1": b"huge-lto1-should-skip",
            "lib/libgomp.so.1": b"gomp",
            "lib/libgcc_s.so.1": b"gcc_s",
            "lib/libzstd.so.1": b"zstd",
            f"{triplet}/lib/libstdc++.so.6": b"stdcxx12",
            f"{triplet}/lib/libgomp.spec": b"*link_gomp: -lgomp\n",
            f"{triplet}/lib/libgcc_s.so": b"GROUP ( libgcc_s.so.1 -lgcc )\n",
            f"lib/gcc/{triplet}/{ver}/crtbeginS.o": b"crt",
            f"lib/gcc/{triplet}/{ver}/libgcc.a": b"libgcc",
            f"lib/gcc/{triplet}/{ver}/libstdc++.a": b"skip-static-stdcxx",
            f"lib/gcc/{triplet}/{ver}/specs": (
                b"*link:\n+ %{!static:-rpath /abs/build/prefix/lib}\n"
            ),
            f"{triplet}/include/c++/{ver}/vector": b"// vector\n",
            f"{triplet}/sysroot/usr/include/stdio.h": b"// stdio\n",
            f"{triplet}/sysroot/lib64/libc.so.6": b"libc",
            f"{triplet}/sysroot/usr/lib64/crti.o": b"crti",
            f"{triplet}/sysroot/usr/lib64/libc.so": b"GROUP ( /lib64/libc.so.6 )\n",
            f"{triplet}/sysroot/usr/lib64/libpthread.so": b"placeholder",
        }
        for rel, content in files.items():
            p = fake_gcc / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content)

        out_dir = Path(self.directory.name) / "gcc-dist"
        whl = builder.build_gcc_wheel(
            fake_gcc, out_dir, arch="x86_64", version_override=ver
        )
        self.assertEqual(whl.name, "jittor_gcc-12.4.0-py3-none-manylinux_2_17_x86_64.whl")
        with zipfile.ZipFile(whl, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("jittor_gcc/bin/g++", names)
            self.assertIn("jittor_gcc/_preload.py", names)
            self.assertIn("jittor_gcc.pth", names)
            self.assertIn("jittor_gcc/lib/libgomp.so.1", names)
            self.assertIn("jittor_gcc/lib/libgomp.spec", names)
            self.assertIn(f"jittor_gcc/lib/gcc/{triplet}/{ver}/libgomp.spec", names)
            self.assertIn(f"jittor_gcc/{triplet}/lib/libstdc++.so.6", names)
            self.assertIn(f"jittor_gcc/{triplet}/lib/libzstd.so.1", names)
            self.assertIn(f"jittor_gcc/{triplet}/bin/ld", names)
            self.assertNotIn(f"jittor_gcc/libexec/gcc/{triplet}/{ver}/lto1", names)
            self.assertNotIn(f"jittor_gcc/lib/gcc/{triplet}/{ver}/libstdc++.a", names)

            specs = zf.read(f"jittor_gcc/lib/gcc/{triplet}/{ver}/specs").decode("utf-8")
            self.assertNotIn("/abs/build/prefix", specs)

            wrapper = zf.read("jittor_gcc/bin/g++").decode("utf-8")
            self.assertIn("--sysroot=\"$SYSROOT\"", wrapper)
            self.assertIn("-B\"$SYSROOT/usr/lib64\"", wrapper)

            # Verify zero symlinks in the wheel.
            for info in zf.infolist():
                file_type = stat.S_IFMT(info.external_attr >> 16)
                self.assertNotEqual(file_type, stat.S_IFLNK, info.filename)

    def test_build_flash_attn_wheel_packaging_and_shims(self):
        import stat
        import zipfile

        builder_path = Path(__file__).resolve().parents[3] / "tools/release/build_flash_attn_wheel.py"
        spec = importlib.util.spec_from_file_location("jittor_build_flash_attn_wheel_test", builder_path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)

        self.assertEqual(builder.parse_head_dims("all"), builder.ALL_HEAD_DIMS)
        self.assertEqual(builder.parse_head_dims("64,128"), (64, 128))
        self.assertEqual(builder.parse_archs("80,90"), [80, 90])

        shim_dir = Path(self.directory.name) / "fa-shims"
        builder.write_shim_headers(shim_dir)
        self.assertTrue((shim_dir / "ATen/cuda/CUDAGeneratorImpl.h").is_file())
        self.assertTrue((shim_dir / "ATen/cuda/detail/UnpackRaw.cuh").is_file())
        self.assertTrue((shim_dir / "c10/cuda/CUDAException.h").is_file())

        self.assertIsNone(builder._make_stubs_source(builder.ALL_HEAD_DIMS))
        partial_stubs = builder._make_stubs_source((128,))
        self.assertIn("run_mha_fwd_<cutlass::half_t, 64, false>", partial_stubs)
        self.assertNotIn("run_mha_fwd_<cutlass::half_t, 128,", partial_stubs)

        fake_so = Path(self.directory.name) / "libjittor_flash_attn2.so"
        fake_so.write_bytes(b"\x7fELFfake-fa2")
        out_dir = Path(self.directory.name) / "fa-dist"
        whl = builder.package_flash_attn_wheel(
            fake_so, out_dir, fa_version="2.8.3.post2", cuda_major=12,
            head_dims=builder.ALL_HEAD_DIMS, arch="x86_64",
        )
        self.assertEqual(
            whl.name,
            "jittor_flash_attn_cu12-2.8.3.post2-py3-none-manylinux_2_17_x86_64.whl",
        )
        with zipfile.ZipFile(whl, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("flash_attn_jittor/__init__.py", names)
            self.assertIn("flash_attn_jittor/_lib.py", names)
            self.assertIn("flash_attn_jittor/_ops.py", names)
            self.assertIn("flash_attn_jittor/lib/libjittor_flash_attn2.so", names)
            init_text = zf.read("flash_attn_jittor/__init__.py").decode("utf-8")
            self.assertIn("_flashattn_jittor_official = True", init_text)
            self.assertIn("_flashattn_jittor_prebuilt = True", init_text)
            self.assertIn("'160'", init_text)
            for info in zf.infolist():
                file_type = stat.S_IFMT(info.external_attr >> 16)
                self.assertNotEqual(file_type, stat.S_IFLNK, info.filename)

    def test_build_tcnn_wheel_packaging_and_version_detection(self):
        import stat
        import zipfile

        builder_path = Path(__file__).resolve().parents[3] / "tools/release/build_tcnn_wheel.py"
        spec = importlib.util.spec_from_file_location("jittor_build_tcnn_wheel_test", builder_path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)

        self.assertEqual(builder.parse_archs("89,80,90"), (80, 89, 90))

        fake_root = Path(self.directory.name) / "fake-tcnn"
        fake_root.mkdir(parents=True, exist_ok=True)
        (fake_root / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.18)\nproject(tiny-cuda-nn VERSION 2.0 LANGUAGES CXX CUDA)\n",
            encoding="utf-8",
        )
        self.assertEqual(builder.detect_tcnn_version(fake_root), "2.0.0")

        fake_so = Path(self.directory.name) / "libjittor_tcnn.so"
        fake_so.write_bytes(b"\x7fELFfake-tcnn")
        out_dir = Path(self.directory.name) / "tcnn-dist"
        whl = builder.package_tcnn_wheel(
            fake_so, out_dir, tcnn_version="2.0.0", cuda_major=12,
            archs=(80, 86, 89, 90), arch="x86_64",
        )
        self.assertEqual(whl.name, "jittor_tcnn_cu12-2.0.0-py3-none-manylinux_2_17_x86_64.whl")
        with zipfile.ZipFile(whl, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("tcnn_jittor/__init__.py", names)
            self.assertIn("tcnn_jittor/_lib.py", names)
            self.assertIn("tcnn_jittor/_ops.py", names)
            self.assertIn("tcnn_jittor/modules.py", names)
            self.assertIn("tcnn_jittor/lib/libjittor_tcnn.so", names)
            lib_py = zf.read("tcnn_jittor/_lib.py").decode("utf-8")
            self.assertNotIn("ctypes.RTLD_NOW", lib_py)
            self.assertIn('getattr(os, "RTLD_NOW", 0)', lib_py)
            for info in zf.infolist():
                file_type = stat.S_IFMT(info.external_attr >> 16)
                self.assertNotEqual(file_type, stat.S_IFLNK, info.filename)

    def test_build_gsplat_wheel_packaging_and_kernel_extraction(self):
        import stat
        import zipfile

        builder_path = Path(__file__).resolve().parents[3] / "tools/release/build_gsplat_wheel.py"
        spec = importlib.util.spec_from_file_location("jittor_build_gsplat_wheel_test", builder_path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)

        self.assertEqual(builder.parse_archs("90,80"), (80, 90))
        self.assertEqual(builder.parse_cdims("all"), builder.DEFAULT_CDIMS)
        self.assertEqual(builder.parse_cdims("3,4,16"), (3, 4, 16))

        sample_cu = Path(self.directory.name) / "SampleKernel.cu"
        sample_cu.write_text(
            '#include <ATen/core/Tensor.h>\n'
            '#include <c10/cuda/CUDAStream.h>\n'
            '#include "Common.h"\n'
            'namespace gsplat {\n'
            '__global__ void my_kernel(float* x) { gpuAtomicAdd(x, 1.0f); }\n'
            'void launch_my_kernel(const at::Tensor x) {\n'
            '    my_kernel<<<1, 1>>>(x.data_ptr<float>());\n'
            '}\n'
            '#define __INS__(C) \\\n'
            '    template void launch_my_kernel<C>();\n'
            '__INS__(3)\n'
            '#undef __INS__\n'
            '} // namespace gsplat\n',
            encoding="utf-8",
        )
        extracted = builder.extract_pure_cuda_kernels(sample_cu)
        self.assertNotIn("<ATen/", extracted)
        self.assertNotIn("<c10/", extracted)
        self.assertNotIn("launch_my_kernel", extracted)
        self.assertNotIn("__INS__", extracted)
        self.assertIn("__global__ void my_kernel", extracted)
        self.assertIn("atomicAdd(address, val)", extracted)

        fake_so = Path(self.directory.name) / "libjittor_gsplat.so"
        fake_so.write_bytes(b"\x7fELFfake-gsplat")
        out_dir = Path(self.directory.name) / "gsplat-dist"
        whl = builder.package_gsplat_wheel(
            fake_so, out_dir, gsplat_version="1.5.3", cuda_major=12,
            archs=(80, 86, 89, 90), cdims=builder.DEFAULT_CDIMS, arch="x86_64",
        )
        self.assertEqual(whl.name, "jittor_gsplat_cu12-1.5.3-py3-none-manylinux_2_17_x86_64.whl")
        with zipfile.ZipFile(whl, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("gsplat_jittor/__init__.py", names)
            self.assertIn("gsplat_jittor/_lib.py", names)
            self.assertIn("gsplat_jittor/_ops.py", names)
            self.assertIn("gsplat_jittor/rendering.py", names)
            self.assertIn("gsplat_jittor/lib/libjittor_gsplat.so", names)
            lib_py = zf.read("gsplat_jittor/_lib.py").decode("utf-8")
            self.assertNotIn("ctypes.RTLD_NOW", lib_py)
            self.assertIn('getattr(os, "RTLD_NOW", 0)', lib_py)
            for info in zf.infolist():
                file_type = stat.S_IFMT(info.external_attr >> 16)
                self.assertNotEqual(file_type, stat.S_IFLNK, info.filename)


class TestCudnn9AndPy313ImportContract(unittest.TestCase):
    """Regression contracts for GitHub issues #665 (PEP 667) and #666 (cuDNN 9)."""

    def _load_compile_extern_helpers(self):
        import ast
        import re

        src_path = Path(__file__).resolve().parents[3] / "python" / "jittor" / "build" / "compile_extern.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        wanted = {"CUDNN_SPLIT_LIBRARIES", "cudnn_major_version", "cudnn_split_libraries"}
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                nodes.append(node)
            elif isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets):
                    nodes.append(node)
        ns = {"os": os, "re": re}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(src_path), "exec"), ns)
        return ns

    def test_cudnn_major_version_handles_nixos_symlinked_headers(self):
        ns = self._load_compile_extern_helpers()
        cudnn_major_version = ns["cudnn_major_version"]
        cudnn_split_libraries = ns["cudnn_split_libraries"]
        with tempfile.TemporaryDirectory(dir=str(_TEMP_ROOT)) as tmp:
            root = Path(tmp)
            real_inc = root / "real_cudnn" / "include"
            wrap_inc = root / "wrapper" / "include"
            wrap_lib = root / "wrapper" / "lib"
            real_inc.mkdir(parents=True)
            wrap_inc.mkdir(parents=True)
            wrap_lib.mkdir(parents=True)

            # Plain unversioned libcudnn.so (no .so.9 in realpath) + symlinked cudnn.h -> real/cudnn_v9.h
            plain_so = wrap_lib / "libcudnn.so"
            plain_so.write_bytes(b"")
            real_h = real_inc / "cudnn_v9.h"
            real_h.write_text('#include "cudnn_version_v9.h"\n', encoding="utf-8")
            real_ver = real_inc / "cudnn_version_v9.h"
            real_ver.write_text("#define CUDNN_MAJOR 9\n#define CUDNN_MINOR 13\n", encoding="utf-8")
            link_h = wrap_inc / "cudnn.h"
            os.symlink(real_h, link_h)

            self.assertEqual(cudnn_major_version(str(plain_so), str(link_h)), 9)
            self.assertIn("libcudnn_ops.so", cudnn_split_libraries(9))
            self.assertNotIn("libcudnn_ops_infer.so", cudnn_split_libraries(9))

            # Also verify symlinked cudnn.h -> cudnn_v8.h with version header in real dir.
            real_inc8 = root / "real_cudnn8" / "include"
            wrap_inc8 = root / "wrapper8" / "include"
            real_inc8.mkdir(parents=True)
            wrap_inc8.mkdir(parents=True)
            real_h8 = real_inc8 / "cudnn_v8.h"
            real_h8.write_text('#include "cudnn_version.h"\n', encoding="utf-8")
            (real_inc8 / "cudnn_version.h").write_text("#define CUDNN_MAJOR 8\n", encoding="utf-8")
            link_h8 = wrap_inc8 / "cudnn.h"
            os.symlink(real_h8, link_h8)
            self.assertEqual(cudnn_major_version(str(plain_so), str(link_h8)), 8)
            self.assertIn("libcudnn_ops_infer.so", cudnn_split_libraries(8))

    def test_custom_op_import_does_not_rely_on_exec_locals(self):
        repo_root = Path(__file__).resolve().parents[3]
        for rel in (
            "python/jittor/build/compilation.py",
            "python/jittor/build/utils/__init__.py",
        ):
            text = (repo_root / rel).read_text(encoding="utf-8")
            self.assertNotIn("locals()[gen_name]", text, rel)
            self.assertNotIn("locals()[hash]", text, rel)
            self.assertIn("__import__(", text, rel)
        bin_helper = (repo_root / "tests/_helpers/operator_binary_cases.py").read_text(encoding="utf-8")
        self.assertNotIn('exec(f"ja {op}= jb")', bin_helper)


if __name__ == "__main__":
    unittest.main(verbosity=2)
