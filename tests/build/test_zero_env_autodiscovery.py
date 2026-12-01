"""Regression tests for zero-env compiler autodiscovery and PyTorch-like defaults."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import jittor as jt
from jittor_utils import cuda_wheel


class _FakeDistribution:
    def __init__(self, version, root):
        self.version = version
        self._root = Path(root)

    def locate_file(self, relative):
        return self._root / relative


class TestZeroEnvAutodiscovery(unittest.TestCase):
    def test_discover_cuda_compiler_reads_cuda_home_and_honors_cpu_override(self):
        from jittor.build import compiler

        with tempfile.TemporaryDirectory() as tmp:
            cuda_home = Path(tmp) / "cuda-sdk"
            nvcc = cuda_home / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
            nvcc.parent.mkdir(parents=True)
            nvcc.write_text(
                "#!/bin/sh\necho 'Cuda compilation tools, release 13.0, V13.0.88'\n",
                encoding="utf-8",
            )
            nvcc.chmod(0o755)

            clean_env = {"CUDA_HOME": str(cuda_home)}
            with mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch.object(compiler.install_cuda, "has_installation", return_value=False), \
                 mock.patch.object(compiler.install_cuda, "install_cuda", return_value=""), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "discover_wheel_nvcc", return_value=None):
                self.assertEqual(compiler._discover_cuda_compiler(None), str(nvcc))
                self.assertEqual(compiler._discover_cuda_compiler("cuda"), str(nvcc))
                self.assertEqual(compiler._discover_cuda_compiler("cpu"), "")

            # Explicit empty JT_BUILD_NVCC_PATH overrides CUDA_HOME to force CPU-only.
            with mock.patch.dict(
                os.environ, {"CUDA_HOME": str(cuda_home), "JT_BUILD_NVCC_PATH": ""}, clear=True
            ), mock.patch.object(compiler.install_cuda, "has_installation", return_value=True):
                self.assertEqual(compiler._discover_cuda_compiler(None), "")

            # Without CUDA_HOME, a venv-installed CUDA 13 wheel stack takes
            # precedence over an unrelated system nvcc on PATH.
            wheel_nvcc = Path(tmp) / "site-packages" / "nvidia" / "cu13" / "bin" / (
                "nvcc.exe" if os.name == "nt" else "nvcc"
            )
            wheel_nvcc.parent.mkdir(parents=True)
            wheel_nvcc.write_text(
                "#!/bin/sh\necho 'Cuda compilation tools, release 13.0, V13.0.88'\n",
                encoding="utf-8",
            )
            wheel_nvcc.chmod(0o755)
            decoy_bin = Path(tmp) / "decoy-cuda11" / "bin"
            decoy_nvcc = decoy_bin / ("nvcc.exe" if os.name == "nt" else "nvcc")
            decoy_bin.mkdir(parents=True)
            decoy_nvcc.write_text(
                "#!/bin/sh\necho 'Cuda compilation tools, release 11.8, V11.8.89'\n",
                encoding="utf-8",
            )
            decoy_nvcc.chmod(0o755)

            with mock.patch.dict(os.environ, {"PATH": str(decoy_bin)}, clear=True), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "has_full_cuda13_stack", return_value=True), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "discover_wheel_nvcc", return_value=str(wheel_nvcc)):
                self.assertEqual(compiler._discover_cuda_compiler(None), str(wheel_nvcc))

            # With a CUDA 12 wheel stack and a matching jittor-nvcc-cu128 wheel
            # installed in the same venv, jittor-nvcc wins over both local nvcc
            # and the CUDA 13 fallback wheel.
            jt_nvcc = Path(tmp) / "site-packages" / "jittor_nvcc" / "cu128" / "bin" / (
                "nvcc.exe" if os.name == "nt" else "nvcc"
            )
            jt_nvcc.parent.mkdir(parents=True)
            jt_nvcc.write_text(
                "#!/bin/sh\necho 'Cuda compilation tools, release 12.8, V12.8.93'\n",
                encoding="utf-8",
            )
            jt_nvcc.chmod(0o755)
            fake_cu12_stack = mock.MagicMock(
                cuda_major=12, cuda_version="12.8", nvcc_max_major=13,
                components={"cuda_cccl": "/cccl"},
            )
            fake_report = cuda_wheel.CudaWheelReport(fake_cu12_stack, None, 11, False)
            with mock.patch.dict(os.environ, {"PATH": str(decoy_bin)}, clear=True), \
                 mock.patch.object(compiler.install_cuda, "has_installation", return_value=False), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "has_full_cuda13_stack", return_value=False), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "inspect_cuda_wheel_stack", return_value=fake_report), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "discover_jittor_nvcc", return_value=str(jt_nvcc)), \
                 mock.patch.object(compiler, "_nvcc_host_check", return_value=""), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "find_pip_nvcc", return_value=str(wheel_nvcc)):
                self.assertEqual(compiler._discover_cuda_compiler(None), str(jt_nvcc))

            # With a CUDA 12 wheel stack and only an incompatible local nvcc
            # (11.8 on PATH), discovery skips the decoy and picks the pip nvcc.
            with mock.patch.dict(os.environ, {"PATH": str(decoy_bin)}, clear=True), \
                 mock.patch.object(compiler.install_cuda, "has_installation", return_value=False), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "has_full_cuda13_stack", return_value=False), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "inspect_cuda_wheel_stack", return_value=fake_report), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "discover_jittor_nvcc", return_value=None), \
                 mock.patch.object(compiler, "_local_nvcc_candidates", return_value=[str(decoy_nvcc)]), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "find_pip_nvcc", return_value=str(wheel_nvcc)):
                self.assertEqual(compiler._discover_cuda_compiler(None), str(wheel_nvcc))

            # With a CUDA 12 wheel stack and a working local nvcc 12.8 that
            # passes the host check, discovery picks that local nvcc.
            good_local = Path(tmp) / "local-cuda128" / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
            good_local.parent.mkdir(parents=True)
            good_local.write_text(
                "#!/bin/sh\necho 'Cuda compilation tools, release 12.8, V12.8.93'\n",
                encoding="utf-8",
            )
            good_local.chmod(0o755)
            with mock.patch.dict(os.environ, {"PATH": str(good_local.parent)}, clear=True), \
                 mock.patch.object(compiler.install_cuda, "has_installation", return_value=False), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "has_full_cuda13_stack", return_value=False), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "inspect_cuda_wheel_stack", return_value=fake_report), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "discover_jittor_nvcc", return_value=None), \
                 mock.patch.object(compiler, "_local_nvcc_candidates", return_value=[str(decoy_nvcc), str(good_local)]), \
                 mock.patch.object(compiler, "_nvcc_host_check", return_value=""), \
                 mock.patch.object(compiler.install_cuda.cuda_wheel, "find_pip_nvcc", return_value=str(wheel_nvcc)):
                self.assertEqual(compiler._discover_cuda_compiler(None), str(good_local))

            # JITTOR_CUDA_WHEEL_DISABLE=1 ignores pip wheel nvcc and falls back to PATH.
            with mock.patch.dict(
                os.environ,
                {"PATH": str(good_local.parent), "JITTOR_CUDA_WHEEL_DISABLE": "1"},
                clear=True,
            ), mock.patch.object(compiler.install_cuda, "has_installation", return_value=False), \
               mock.patch.object(compiler.install_cuda.cuda_wheel, "has_full_cuda13_stack", return_value=True), \
               mock.patch.object(compiler.install_cuda.cuda_wheel, "discover_jittor_nvcc", return_value=str(jt_nvcc)), \
               mock.patch.object(compiler.install_cuda.cuda_wheel, "discover_wheel_nvcc", return_value=str(wheel_nvcc)):
                self.assertEqual(compiler._discover_cuda_compiler(None), str(good_local))

    @unittest.skipUnless(os.name == "posix", "POSIX wheel path contract")
    def test_system_nvcc_does_not_treat_partial_cuda13_wheels_as_broken(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site-packages"
            (site / "nvidia" / "cu13").mkdir(parents=True)
            partial = {
                "nvidia-cuda-runtime": _FakeDistribution("13.0.48", site),
            }

            def dist(name):
                if name in partial:
                    return partial[name]
                raise cuda_wheel.importlib_metadata.PackageNotFoundError(name)

            with mock.patch.dict(os.environ, {"JITTOR_CUDA_WHEEL_DISABLE": ""}, clear=False):
                # System/CUDA_HOME nvcc falls back cleanly without JITTOR_CUDA_WHEEL_DISABLE=1.
                sys_report = cuda_wheel.inspect_cuda_wheel_stack(
                    "13.0.88", distribution=dist, nvcc_path="/usr/local/cuda-13.0/bin/nvcc"
                )
                self.assertIsNone(sys_report.stack)
                self.assertFalse(sys_report.broken)

                # A wheel-located nvcc still flags an incomplete CUDA 13 wheel set as broken.
                wheel_nvcc = str(site / "nvidia" / "cu13" / "bin" / "nvcc")
                wheel_report = cuda_wheel.inspect_cuda_wheel_stack(
                    "13.0.88", distribution=dist, nvcc_path=wheel_nvcc
                )
                self.assertIsNone(wheel_report.stack)
                self.assertTrue(wheel_report.broken)

    def test_setup_mpi_skips_single_rank_process_by_default(self):
        from jittor.build import compile_extern

        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(compile_extern, "inside_mpi", return_value=False), \
             mock.patch.object(compile_extern, "env_or_try_find") as finder:
            prev_use = compile_extern.use_mpi
            prev_has = compile_extern.has_mpi
            try:
                compile_extern.setup_mpi()
                self.assertFalse(compile_extern.use_mpi)
                self.assertFalse(compile_extern.has_mpi)
                finder.assert_not_called()
            finally:
                compile_extern.use_mpi = prev_use
                compile_extern.has_mpi = prev_has


if __name__ == "__main__":
    unittest.main()
