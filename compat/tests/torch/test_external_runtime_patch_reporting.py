"""Reporting regressions for external Torch runtime patches."""

import unittest
from unittest import mock

from jittor.compat import external_backend, integrations, module_patcher


class TestPatchReporting(unittest.TestCase):
    def test_optional_shims_warn_only_for_broken_installations(self):
        logger = mock.Mock()
        with mock.patch.object(integrations, "find_spec", return_value=None):
            for name in ("triton", "vllm"):
                report = integrations._optional_shim(name, logger)
                self.assertFalse(report["ok"])
                self.assertEqual(report["status"], "unavailable")
        logger.w.assert_not_called()
        with mock.patch.object(integrations, "find_spec"), mock.patch.object(
            integrations, "import_module", side_effect=ModuleNotFoundError("missing dependency")
        ):
            report = integrations._optional_shim("triton", logger)
        self.assertIn("missing dependency", report["error"])
        logger.w.assert_called_once()

    def test_root_runtime_report_is_readable_and_repeatable(self):
        patch_report = module_patcher.PatchReport(
            (
                module_patcher.PatchResult(
                    "entry_point", "broken", "provider:broken", "failed", "first"
                ),
                module_patcher.PatchResult("entry_point", "working", "provider:working", "loaded"),
            ),
            True,
        )
        backend_report = (
            external_backend.BackendEntryPointResult(
                "broken-backend", "provider:backend", "failed", "second"
            ),
            external_backend.BackendEntryPointResult(
                "working-backend", "provider:working", "loaded"
            ),
        )
        with mock.patch.object(
            module_patcher, "install_module_patches", return_value=patch_report
        ) as patch_mock, mock.patch.object(
            external_backend,
            "load_external_backend_entry_points",
            return_value=backend_report,
        ) as backend_mock:
            first = integrations.apply_external_runtime_patches()
            second = integrations.apply_external_runtime_patches()

        self.assertEqual(patch_mock.call_count, 2)
        self.assertEqual(backend_mock.call_count, 2)
        self.assertTrue(first["triton_shim"]["ok"])
        self.assertFalse(first["module_patches"]["ok"])
        self.assertEqual(first["module_patches"]["results"][0]["detail"], "first")
        self.assertFalse(first["external_backends"]["ok"])
        self.assertEqual(first["external_backends"]["results"][0]["detail"], "second")
        self.assertEqual(first, second)
        self.assertIs(integrations.apply_external_runtime_patches.last_report, second)

    def test_vllm_status_comes_from_the_entry_point_without_a_second_registrar(self):
        import jittor.compat as compat

        for status in ("loaded", "already_loaded", "unavailable", "failed", None):
            with self.subTest(status=status):
                entries = () if status is None else (module_patcher.PatchResult(
                    "entry_point", "jittor_vllm", "jittor_vllm:register", status, "details"),)
                results = module_patcher.PatchReport(entries, True)
                logger = mock.Mock()
                with mock.patch.object(compat, "vllm", create=True) as obsolete, mock.patch.object(
                    module_patcher, "install_module_patches", return_value=results
                ) as install, mock.patch.object(external_backend, "load_external_backend_entry_points",
                                                return_value=()):
                    report = integrations.apply_external_runtime_patches(logger)
                obsolete.register.assert_not_called()
                install.assert_called_once()
                self.assertEqual(report["vllm_shim"]["armed"], status in ("loaded", "already_loaded"))
                self.assertEqual(report["vllm_shim"]["ok"], status != "failed")
                self.assertEqual(report["vllm_shim"]["status"], status or "unavailable")
                self.assertEqual(logger.w.call_count, int(status == "failed"))

    def test_vllm_missing_ambiguous_and_failed_discovery_are_distinct(self):
        entry = module_patcher.PatchResult("entry_point", "jittor_vllm", "plug:register", "loaded")
        failure = module_patcher.PatchResult(
            "entry_point", module_patcher.MODULE_PATCH_ENTRY_POINT, "discovery", "failed", "details")
        self.assertEqual(integrations._vllm_report([failure]),
                         {"ok": False, "armed": False, "status": "failed", "error": "details"})
        duplicate = integrations._vllm_report([entry, entry])
        self.assertFalse(duplicate["ok"] or duplicate["armed"])
        self.assertEqual(duplicate["status"], "ambiguous")
