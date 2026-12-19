# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""One report naming every unmet build precondition, not just the first.

The preconditions used to be checked in whatever order the module-level code
ran in, so a user missing a compiler, Python headers and OpenMP learned about
them one `pip install` at a time -- with a cold build between each.
"""

import os
import tempfile
import unittest
from unittest import mock

from jittor_utils import preflight
from jittor_utils import manifest
from jittor_utils.build_config import BuildConfig


class TestPreflightChecks(unittest.TestCase):
    def test_cpu_build_needs_no_optional_archives_or_network(self):
        config = BuildConfig(backend="cpu", cc_path="/usr/bin/g++", cc_type="g++")
        with mock.patch.object(preflight, "_asset_present", return_value=False) as probe:
            with mock.patch("socket.create_connection", side_effect=AssertionError("network used")):
                results = preflight.run_all(config=config)
        probe.assert_not_called()
        self.assertEqual(next(r for r in results if r.name == "network").status, "ok")

    def test_archive_requirements_follow_sdk_cub_install_boundary(self):
        for backend in ("cpu", "acl", "rocm"):
            self.assertEqual(preflight.required_build_assets(BuildConfig(backend=backend)), ())
        for version, expected in (("(10.2.0)", (manifest.CUB,)), ("(12.2.140)", ())):
            with mock.patch("jittor_utils.get_version", return_value=version):
                config = BuildConfig(backend="cuda", nvcc_path="/sdk/nvcc")
                self.assertEqual(preflight.required_build_assets(config), expected)

    def test_required_cuda_archive_missing_offline_still_fails(self):
        config = BuildConfig(backend="cuda", nvcc_path="/sdk/nvcc")
        with mock.patch("jittor_utils.get_version", return_value="(10.2.0)"):
            with mock.patch.object(preflight, "_asset_present", return_value=False):
                archive = preflight.check_third_party(config=config)
        self.assertEqual(archive.status, "warn")
        self.assertIn(manifest.CUB.filename, archive.detail)
        with mock.patch("socket.create_connection", side_effect=OSError("offline")):
            result = preflight.check_network(needed=archive.status != "ok")
        self.assertEqual(result.status, "fail")
        self.assertIn("JITTOR_OFFLINE_PATH", result.remedy)

    def test_a_missing_compiler_names_what_to_install(self):
        with mock.patch.object(preflight.shutil, "which", return_value=None):
            with mock.patch.dict(os.environ, {"JT_BUILD_CC_PATH": "", "cc_path": ""}, clear=False):
                result = preflight.check_compiler()
        self.assertEqual(result.status, "fail")
        self.assertIn("apt install g++", result.remedy)
        # Installing a compiler is not something Jittor can do for the user,
        # and saying so is the difference between waiting and acting.
        self.assertFalse(result.fixable)

    def test_a_present_compiler_passes(self):
        result = preflight.check_compiler("/usr/bin/g++")
        if not os.path.isfile("/usr/bin/g++"):
            raise unittest.SkipTest("no /usr/bin/g++ on this host")
        self.assertEqual(result.status, "ok")

    def test_python_headers_report_the_interpreter_they_must_match(self):
        result = preflight.check_python_headers()
        if result.status == "ok":
            self.assertTrue(result.detail.endswith("Python.h"))
        else:
            self.assertIn("-dev", result.remedy)

    def test_a_full_disk_is_a_failure_before_the_build_not_after(self):
        """A full disk surfaces as scattered compile failures and segfaults in
        unrelated operators, which reads as a corrupted cache."""
        with tempfile.TemporaryDirectory() as directory:
            result = preflight.check_disk_space(directory, minimum_mb=1 << 40)
        self.assertEqual(result.status, "fail")
        self.assertIn("clean_cache", result.remedy)
        self.assertTrue(result.fixable)

    def test_the_network_is_not_checked_when_nothing_is_missing(self):
        result = preflight.check_network(needed=False)
        self.assertEqual(result.status, "ok")
        self.assertIn("already on disk", result.detail)

    def test_an_unreachable_mirror_points_at_the_offline_route(self):
        result = preflight.check_network(needed=True, host="127.0.0.1",
                                         timeout=0.05)
        self.assertEqual(result.status, "fail")
        self.assertIn("JITTOR_OFFLINE_PATH", result.remedy)
        self.assertTrue(result.fixable)

    def test_an_empty_nvcc_path_is_a_cpu_build_not_a_problem(self):
        result = preflight.check_cuda("")
        self.assertEqual(result.status, "ok")

    def test_a_nonexistent_explicit_nvcc_path_fails_preflight(self):
        missing = os.path.join(tempfile.gettempdir(), "jittor-missing-nvcc-bin")
        result = preflight.check_cuda(missing)
        self.assertEqual(result.status, "fail")
        self.assertIn("does not exist", result.detail)

    def test_a_non_executable_explicit_nvcc_path_fails_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            plain = os.path.join(directory, "not_executable")
            with open(plain, "w") as handle:
                handle.write("not a binary\n")
            os.chmod(plain, 0o644)
            result = preflight.check_cuda(plain)
        self.assertEqual(result.status, "fail")
        self.assertIn("not an executable", result.detail)

    def test_a_failing_explicit_nvcc_version_probe_fails_cuda_not_wheels(self):
        with tempfile.TemporaryDirectory() as directory:
            nvcc_exe = "nvcc.exe" if os.name == "nt" else "nvcc"
            fake_nvcc = os.path.join(directory, nvcc_exe)
            with open(fake_nvcc, "w") as handle:
                handle.write("#!/bin/sh\nexit 1\n")
            os.chmod(fake_nvcc, 0o755)
            with mock.patch("jittor_utils.get_version", side_effect=RuntimeError("boom")):
                result = preflight.check_cuda(fake_nvcc)
        self.assertEqual(result.name, "cuda")
        self.assertEqual(result.status, "fail")
        self.assertIn("cannot run nvcc", result.detail)

    def test_check_cuda_discovers_nvcc_from_cuda_home_and_cuda_path(self):
        nvcc_exe = "nvcc.exe" if os.name == "nt" else "nvcc"
        for env_name in ("CUDA_HOME", "CUDA_PATH"):
            with tempfile.TemporaryDirectory() as directory:
                nvcc = os.path.join(directory, "bin", nvcc_exe)
                os.makedirs(os.path.dirname(nvcc), exist_ok=True)
                with open(nvcc, "w") as handle:
                    handle.write("#!/bin/sh\n")
                os.chmod(nvcc, 0o755)
                env = {"CUDA_HOME": "", "CUDA_PATH": "", env_name: directory}
                with mock.patch.dict(os.environ, env, clear=False):
                    os.environ.pop("JT_BUILD_NVCC_PATH", None)
                    os.environ.pop("nvcc_path", None)
                    with mock.patch("jittor_utils.get_version", return_value="(12.2.140)"):
                        results = preflight.check_cuda()
                self.assertIsInstance(results, list)
                self.assertEqual(results[0].status, "ok")
                self.assertEqual(results[0].detail, nvcc)

    def test_check_cuda_matches_cuda12_stack_minor_jtnvcc_and_surfaces_wheel_errors(self):
        from jittor_utils import cuda_wheel

        nvcc_exe = "nvcc.exe" if os.name == "nt" else "nvcc"
        with tempfile.TemporaryDirectory() as directory:
            nvcc124 = os.path.join(directory, "jtnvcc", "cu12.4", "bin", nvcc_exe)
            nvcc129 = os.path.join(directory, "jtnvcc", "cu12.9", "bin", nvcc_exe)
            for path in (nvcc124, nvcc129):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as handle:
                    handle.write("#!/bin/sh\n")
                os.chmod(path, 0o755)
            fake_stack = mock.Mock(cuda_major=12, cuda_version="12.4", nvcc_max_major=13, components={})
            fake_report = mock.Mock(stack=fake_stack, present=True, broken=False, reason="")
            with mock.patch.dict(os.environ, {"CUDA_HOME": "", "CUDA_PATH": "", "JITTOR_CUDA_WHEEL_DISABLE": ""}, clear=False):
                os.environ.pop("JT_BUILD_NVCC_PATH", None)
                os.environ.pop("nvcc_path", None)
                with mock.patch.object(cuda_wheel, "has_full_cuda13_stack", return_value=False), \
                     mock.patch.object(cuda_wheel, "inspect_cuda_wheel_stack", return_value=fake_report), \
                     mock.patch.object(
                         cuda_wheel, "discover_jittor_nvcc",
                         side_effect=lambda ver=None: nvcc124 if ver == "12.4" else nvcc129,
                     ) as discover_mock, \
                     mock.patch("jittor_utils.get_version", return_value="(12.4.131)"):
                    results = preflight.check_cuda()
                discover_mock.assert_called_with("12.4")
                self.assertEqual(results[0].status, "ok")
                self.assertEqual(results[0].detail, nvcc124)

                # Broken CudaWheelError must surface as FAIL, never silently fall back to PATH.
                with mock.patch.object(cuda_wheel, "has_full_cuda13_stack", return_value=False), \
                     mock.patch.object(cuda_wheel, "inspect_cuda_wheel_stack", return_value=mock.Mock(stack=None, present=True, broken=True, reason="broken")), \
                     mock.patch.object(cuda_wheel, "discover_jittor_nvcc", side_effect=cuda_wheel.CudaWheelError("corrupt wheel")), \
                     mock.patch.object(preflight, "_local_nvcc_candidates", return_value=[nvcc129]):
                    result = preflight.check_cuda()
                self.assertEqual(result.status, "fail")
                self.assertIn("corrupt wheel", result.detail)

                # Incomplete pip CUDA stack + pip nvcc selects pip nvcc and fails cuda pip wheels
                # instead of silently falling back to PATH.
                incomplete = mock.Mock(stack=None, present=True, broken=False, reason="missing cublas")
                with mock.patch.object(cuda_wheel, "has_full_cuda13_stack", return_value=False), \
                     mock.patch.object(cuda_wheel, "inspect_cuda_wheel_stack", return_value=incomplete), \
                     mock.patch.object(cuda_wheel, "discover_jittor_nvcc", return_value=None), \
                     mock.patch.object(cuda_wheel, "discover_wheel_nvcc", return_value=nvcc129), \
                     mock.patch.object(cuda_wheel, "is_wheel_nvcc_path", return_value=True), \
                     mock.patch.object(preflight, "_local_nvcc_candidates", return_value=[nvcc124]), \
                     mock.patch("jittor_utils.get_version", return_value="(13.0.88)"):
                    results = preflight.check_cuda()
                self.assertEqual(results[0].detail, nvcc129)
                self.assertEqual(results[1].name, "cuda pip wheels")
                self.assertEqual(results[1].status, "fail")
                self.assertIn("missing cublas", results[1].detail)

    def test_cpu_backend_ignores_invalid_nvcc_and_empty_nvcc_skips_cub_lookup(self):
        with mock.patch.dict(
            os.environ,
            {"JT_BACKEND": "cpu", "JT_BUILD_NVCC_PATH": "/no/such/nvcc"},
            clear=False,
        ):
            results = preflight.run_all()
        cuda_result = next(r for r in results if r.name == "cuda")
        self.assertEqual(cuda_result.status, "ok")
        self.assertIn("not required", cuda_result.detail)

        with mock.patch.dict(
            os.environ,
            {"JT_BACKEND": "cuda", "JT_BUILD_NVCC_PATH": ""},
            clear=False,
        ), mock.patch.object(preflight, "_discover_nvcc_state", side_effect=AssertionError("should not probe nvcc")):
            self.assertEqual(preflight.required_build_assets(), ())

    def test_auto_discovery_skips_unusable_cuda_home_nvcc_and_falls_back_to_cuda_path(self):
        nvcc_exe = "nvcc.exe" if os.name == "nt" else "nvcc"
        with tempfile.TemporaryDirectory() as directory:
            bad_home = os.path.join(directory, "bad")
            good_home = os.path.join(directory, "good")
            bad_nvcc = os.path.join(bad_home, "bin", nvcc_exe)
            good_nvcc = os.path.join(good_home, "bin", nvcc_exe)
            for path in (bad_nvcc, good_nvcc):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as handle:
                    handle.write("#!/bin/sh\n")
                os.chmod(path, 0o755)

            def _fake_version(path):
                if path == bad_nvcc:
                    raise RuntimeError("corrupted nvcc")
                return "(12.2.140)"

            with mock.patch.dict(
                os.environ,
                {"CUDA_HOME": bad_home, "CUDA_PATH": good_home},
                clear=False,
            ):
                os.environ.pop("JT_BUILD_NVCC_PATH", None)
                os.environ.pop("nvcc_path", None)
                with mock.patch("jittor_utils.get_version", side_effect=_fake_version):
                    results = preflight.check_cuda()
        self.assertIsInstance(results, list)
        self.assertEqual(results[0].status, "ok")
        self.assertEqual(results[0].detail, good_nvcc)

    def test_strict_cuda_wheel_mode_and_broken_config_nvcc_report_structured_failures(self):
        from jittor_utils import cuda_wheel

        nvcc_exe = "nvcc.exe" if os.name == "nt" else "nvcc"
        with tempfile.TemporaryDirectory() as directory:
            fake_nvcc = os.path.join(directory, nvcc_exe)
            with open(fake_nvcc, "w") as handle:
                handle.write("#!/bin/sh\n")
            os.chmod(fake_nvcc, 0o755)

            # JITTOR_CUDA_WHEEL_STRICT=1 promotes an incomplete/absent wheel stack to FAIL.
            incomplete = mock.Mock(stack=None, present=True, broken=False, reason="missing cublas")
            with mock.patch.dict(os.environ, {"JITTOR_CUDA_WHEEL_STRICT": "1"}, clear=False), \
                 mock.patch("jittor_utils.get_version", return_value="(12.2.140)"), \
                 mock.patch.object(cuda_wheel, "is_wheel_nvcc_path", return_value=False), \
                 mock.patch.object(cuda_wheel, "inspect_cuda_wheel_stack", return_value=incomplete):
                results = preflight.check_cuda(fake_nvcc)
            self.assertEqual(results[1].name, "cuda pip wheels")
            self.assertEqual(results[1].status, "fail")

            # run_all(config=...) with a broken nvcc reports a structured FAIL instead of raising.
            config = BuildConfig(backend="cuda", cc_path="/usr/bin/g++", cc_type="g++", nvcc_path=fake_nvcc)
            with mock.patch("jittor_utils.get_version", side_effect=RuntimeError("nvcc broken")):
                all_results = preflight.run_all(config=config)
            cuda_result = next(r for r in all_results if r.name == "cuda")
            self.assertEqual(cuda_result.status, "fail")
            self.assertIn("nvcc broken", cuda_result.detail)

    def test_every_problem_appears_in_one_report(self):
        results = [
            preflight._fail("a", "a is missing", "install a"),
            preflight._ok("b", "b is fine"),
            preflight._fail("c", "c is missing", "jittor fetches c", True),
        ]
        report = preflight.format_report(results, only_problems=True)
        # Both failures, in one message. This is the whole point.
        self.assertIn("a is missing", report)
        self.assertIn("c is missing", report)
        self.assertNotIn("b is fine", report)
        self.assertIn("needs you", report)
        self.assertIn("Jittor can do this for you", report)
        self.assertEqual(len(preflight.failures(results)), 2)

    def test_assert_ready_raises_once_naming_everything(self):
        broken = [
            preflight._fail("a", "a is missing", "install a"),
            preflight._fail("c", "c is missing", "install c"),
        ]
        with mock.patch.object(preflight, "run_all", return_value=broken):
            with self.assertRaises(RuntimeError) as raised:
                preflight.assert_ready()
        message = str(raised.exception)
        self.assertIn("2 precondition(s)", message)
        self.assertIn("a is missing", message)
        self.assertIn("c is missing", message)

    def test_run_all_covers_the_documented_preconditions(self):
        names = {result.name for result in preflight.run_all()}
        for expected in ("c++ compiler", "python headers", "openmp runtime",
                         "disk space", "third-party archives", "network",
                         "cache isolation"):
            self.assertIn(expected, names)

    def test_the_command_line_reports_and_sets_an_exit_status(self):
        with mock.patch.object(preflight, "run_all", return_value=[
                preflight._ok("a", "fine")]):
            self.assertEqual(preflight.main([]), 0)
        with mock.patch.object(preflight, "run_all", return_value=[
                preflight._fail("a", "broken", "fix a")]):
            self.assertEqual(preflight.main([]), 1)
            self.assertEqual(preflight.main(["--json"]), 1)


if __name__ == "__main__":
    unittest.main()
