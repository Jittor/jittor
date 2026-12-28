"""Filesystem-only tests for the torch-shim deployment helper."""

from __future__ import print_function

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from _helpers.child_process import run_python_child


# Loading the leaf file avoids importing jittor and starting its JIT runtime.
_MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "compat"
    / "shim"
    / "deploy.py"
)
deploy_module = None


def setUpModule():
    global deploy_module
    spec = importlib.util.spec_from_file_location(
        "_jittor_torch_shim_deploy_test", _MODULE_PATH
    )
    deploy_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy_module)


class TestTorchShimDeploy(unittest.TestCase):
    def _write_torch_metadata(self, source):
        """Both files the torch dist-info needs: a version and an import name.

        `top_level.txt` is what maps the `torch` import back to the deployed
        distribution; without it the mapping falls to jittor-compat and
        Transformers reads torch's version as Jittor's.
        """
        metadata_root = source / "torch_dist_info"
        metadata_root.mkdir(exist_ok=True)
        (metadata_root / "METADATA").write_text(
            "Name: torch\nVersion: 9.9.0\n", encoding="utf-8"
        )
        (metadata_root / "top_level.txt").write_text("torch\n", encoding="utf-8")

    def _write_flash_attn_metadata(self, source):
        metadata_root = source / "flash_attn_dist_info"
        metadata_root.mkdir()
        (metadata_root / "METADATA").write_text(
            "Name: flash-attn\nVersion: 2.7.4.post1\n", encoding="utf-8"
        )
        (metadata_root / "top_level.txt").write_text(
            "flash_attn\n", encoding="utf-8"
        )

    def _write_torchvision_metadata(self, source):
        metadata_root = source / "torchvision_dist_info"
        metadata_root.mkdir()
        (metadata_root / "METADATA").write_text(
            "Name: torchvision\nVersion: 0.26.0\n", encoding="utf-8"
        )
        (metadata_root / "top_level.txt").write_text(
            "torchvision\n", encoding="utf-8"
        )

    def _write_torchcodec_metadata(self, source):
        metadata_root = source / "torchcodec_dist_info"
        metadata_root.mkdir()
        (metadata_root / "METADATA").write_text(
            "Name: torchcodec\nVersion: 0.10.0\n", encoding="utf-8"
        )
        (metadata_root / "top_level.txt").write_text(
            "torchcodec\n", encoding="utf-8"
        )

    def test_resource_root_is_resolved_per_call(self):
        source = Path(deploy_module.__file__).resolve().parent / "resources"
        with tempfile.TemporaryDirectory() as target, mock.patch.object(
            deploy_module, "resources_root", return_value=source
        ) as resolver:
            plan = deploy_module._plan(target)
        resolver.assert_called()
        self.assertTrue(plan)

    def _deployed_target(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        target = Path(temporary_directory.name) / "site packages"
        deploy_module.deploy(target)
        return target

    def test_deploys_every_stub_python_file_recursively(self):
        target = self._deployed_target()
        resource_root = Path(deploy_module.resources_root())
        stub_root = resource_root / "stubs"
        self.assertTrue(
            all(
                os.path.commonpath((str(resource_root), source))
                == str(resource_root)
                for source, _destination in deploy_module._plan(target)
            )
        )
        expected = sorted(
            path.relative_to(stub_root)
            for path in stub_root.rglob("*.py")
            if path.parent != stub_root
            and path.is_file()
            and not path.is_symlink()
            and path.relative_to(stub_root).parts[0] not in deploy_module.OPTIONAL_STUBS
        )

        self.assertIn(Path("flash_attn/flash_attn_interface.py"), expected)
        self.assertFalse((target / "__init__.py").exists())
        self.assertFalse((target / "torch_xla").exists())
        for relative in expected:
            with self.subTest(relative=str(relative)):
                deployed = target / relative
                self.assertTrue(deployed.is_file())
                self.assertEqual(deployed.read_bytes(), (stub_root / relative).read_bytes())

        checked_target, problems = deploy_module.check(target)
        self.assertEqual(Path(checked_target), target)
        self.assertEqual(Path(checked_target).resolve(), target.resolve())
        self.assertEqual(problems, [])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = deploy_module.main(["--check", "--target", str(target)])
        self.assertEqual(status, 0)
        self.assertIn("all files present and match source", output.getvalue())

    def test_default_redeploy_disables_previously_enabled_xla(self):
        from importlib.machinery import PathFinder

        target = self._deployed_target()
        deploy_module.deploy(target, include_xla=True)
        self.assertIsNotNone(PathFinder.find_spec("torch_xla", [str(target)]))
        deploy_module.deploy(target)
        self.assertIsNone(PathFinder.find_spec("torch_xla", [str(target)]))

    def test_default_redeploy_preserves_foreign_xla_package(self):
        target = self._deployed_target()
        package = target / "torch_xla"
        package.mkdir()
        initializer = package / "__init__.py"
        initializer.write_text("# independently installed", encoding="utf-8")
        deploy_module.deploy(target)
        self.assertEqual(initializer.read_text(encoding="utf-8"), "# independently installed")

    def test_with_xla_opt_in_deploys_and_checks_torch_xla_stub(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        target = Path(temporary_directory.name) / "site-xla"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = deploy_module.main(["--with-xla", "--target", str(target)])
        self.assertEqual(status, 0)
        self.assertTrue((target / "torch_xla" / "__init__.py").is_file())
        self.assertTrue((target / "torch_xla" / "core" / "xla_model.py").is_file())

        # Both plain `--check` (auto-detects deployed torch_xla) and explicit
        # `--with-xla --check` succeed once deployed.
        for args in (["--check", "--target", str(target)],
                     ["--with-xla", "--check", "--target", str(target)]):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(deploy_module.main(args), 0)

        # Asking `--with-xla --check` on a default deployment reports missing files.
        default_target = self._deployed_target()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                deploy_module.main(["--with-xla", "--check", "--target", str(default_target)]),
                1,
            )
        self.assertIn("torch_xla", out.getvalue())

    def test_recursive_plan_handles_nested_stub_packages(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        base = Path(temporary_directory.name)
        source = base / "source"
        target = base / "target"
        (source / "stubs" / "example" / "nested").mkdir(parents=True)
        (source / "torch").mkdir(exist_ok=True)
        (source / "torch" / "__init__.py").write_text("shim = True\n", encoding="utf-8")
        self._write_torch_metadata(source)
        self._write_flash_attn_metadata(source)
        self._write_torchvision_metadata(source)
        self._write_torchcodec_metadata(source)
        for relative in (
            "example/__init__.py",
            "example/helpers.py",
            "example/nested/__init__.py",
            "example/nested/api.py",
        ):
            path = source / "stubs" / relative
            path.write_text("SOURCE = %r\n" % relative, encoding="utf-8")
        (source / "stubs" / "example" / "ignored.txt").write_text(
            "not Python\n", encoding="utf-8"
        )

        deploy_module.deploy(target, resource_root=source)
        planned = {
            Path(destination).relative_to(target.resolve())
            for _source, destination in deploy_module._plan(
                target, resource_root=source
            )
        }
        self.assertIn(Path("example/nested/api.py"), planned)
        self.assertNotIn(Path("example/ignored.txt"), planned)
        self.assertEqual(
            deploy_module.check(target, resource_root=source)[1], []
        )

    def test_check_detects_modified_and_missing_files_but_allows_extras(self):
        target = self._deployed_target()
        modified = target / "flash_attn" / "flash_attn_interface.py"
        missing = target / "torchaudio" / "__init__.py"
        extra = target / "torchvision" / "unexpected.py"
        modified.write_text("tampered = True\n", encoding="utf-8")
        missing.unlink()
        extra.write_text("unexpected = True\n", encoding="utf-8")
        unrelated = target / "unrelated" / "keep.py"
        unrelated.parent.mkdir()
        unrelated.write_text("keep = True\n", encoding="utf-8")

        checked_target, problems = deploy_module.check_details(target)
        problem_map = {Path(path): kind for kind, path in problems}
        self.assertEqual(Path(checked_target), target.resolve())
        self.assertEqual(problem_map[modified.resolve()], "modified")
        self.assertEqual(problem_map[missing.resolve()], "missing")
        self.assertNotIn(extra.resolve(), problem_map)
        self.assertNotIn(unrelated.resolve(), problem_map)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = deploy_module.main(["--check", "--target", str(target)])
        self.assertEqual(status, 1)
        self.assertIn("modified: flash_attn/flash_attn_interface.py", output.getvalue())
        self.assertIn("missing: torchaudio/__init__.py", output.getvalue())

    def test_deploy_refuses_a_distribution_owned_path_before_any_write(self):
        for relative in ("torch/__init__.py", "torchaudio/__init__.py"):
            with self.subTest(path=relative), tempfile.TemporaryDirectory() as folder:
                target = Path(folder)
                record = target / "torch-2.0.dist-info" / "RECORD"
                record.parent.mkdir()
                record.write_text(relative + ",,\n", encoding="utf-8")
                owned = target / relative
                owned.parent.mkdir()
                owned.write_bytes(b"original")
                with self.assertRaisesRegex(RuntimeError, "owned by torch-2.0"):
                    deploy_module.deploy(target)
                self.assertEqual(owned.read_bytes(), b"original")
                self.assertEqual({p for p in target.rglob("*") if p.is_file()}, {owned, record})

    def test_deploy_refuses_unknown_torch_but_repairs_a_prior_shim(self):
        with tempfile.TemporaryDirectory() as folder:
            entry = Path(folder) / "torch" / "__init__.py"
            entry.parent.mkdir()
            entry.write_bytes(b"original")
            with self.assertRaisesRegex(RuntimeError, "unmanaged"):
                deploy_module.deploy(folder)
            self.assertEqual(entry.read_bytes(), b"original")
        target = self._deployed_target()
        (target / "torch" / "__init__.py").write_bytes(b"damaged")
        deploy_module.deploy(target)
        self.assertEqual(deploy_module.check_details(target)[1], [])

    def test_deploy_manifest_allows_version_upgrade_and_retires_old_dist_info(self):
        import importlib.metadata as importlib_metadata

        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "source"
            target = base / "target"
            (source / "torch").mkdir(parents=True)
            (source / "torch" / "__init__.py").write_text("version = 1\n", encoding="utf-8")
            (source / "stubs" / "torchaudio").mkdir(parents=True)
            (source / "stubs" / "torchaudio" / "__init__.py").write_text("v = 1\n", encoding="utf-8")
            (source / "stubs" / "torch_xla").mkdir(parents=True)
            (source / "stubs" / "torch_xla" / "__init__.py").write_text("shim_xla = 1\n", encoding="utf-8")
            self._write_torch_metadata(source)
            (source / "torch_dist_info" / "METADATA").write_text(
                "Name: torch\nVersion: 2.11.0\n", encoding="utf-8"
            )
            self._write_flash_attn_metadata(source)
            self._write_torchvision_metadata(source)
            self._write_torchcodec_metadata(source)

            # 1. Initial default deploy (without XLA).
            deploy_module.deploy(target, resource_root=source)
            self.assertTrue((target / deploy_module.MANIFEST_NAME).is_file())
            self.assertTrue((target / "torch-2.11.0.dist-info" / "METADATA").is_file())

            # 2. Version upgrade across all versioned compat distributions retires old .dist-info dirs.
            (source / "torch" / "__init__.py").write_text("version = 2\n", encoding="utf-8")
            (source / "torch_dist_info" / "METADATA").write_text(
                "Name: torch\nVersion: 2.12.0\nSummary: upgraded\n", encoding="utf-8"
            )
            (source / "flash_attn_dist_info" / "METADATA").write_text(
                "Name: flash-attn\nVersion: 2.8.0\n", encoding="utf-8"
            )
            (source / "torchvision_dist_info" / "METADATA").write_text(
                "Name: torchvision\nVersion: 0.27.0\n", encoding="utf-8"
            )
            (source / "torchcodec_dist_info" / "METADATA").write_text(
                "Name: torchcodec\nVersion: 0.11.0\n", encoding="utf-8"
            )
            deploy_module.deploy(target, resource_root=source)
            self.assertEqual((target / "torch" / "__init__.py").read_text(encoding="utf-8"), "version = 2\n")
            self.assertFalse((target / "torch-2.11.0.dist-info").exists())
            self.assertFalse((target / "flash_attn-2.7.4.post1.dist-info").exists())
            self.assertFalse((target / "torchvision-0.26.0.dist-info").exists())
            self.assertFalse((target / "torchcodec-0.10.0.dist-info").exists())
            self.assertTrue((target / "torch-2.12.0.dist-info" / "METADATA").is_file())
            self.assertEqual(deploy_module.check_details(target, resource_root=source)[1], [])

            discovered = list(importlib_metadata.distributions(path=[str(target)]))
            by_name = {}
            for dist in discovered:
                by_name.setdefault(dist.metadata["Name"], []).append(dist.version)
            self.assertEqual(by_name.get("torch"), ["2.12.0"])
            self.assertEqual(by_name.get("flash-attn"), ["2.8.0"])
            self.assertEqual(by_name.get("torchvision"), ["0.27.0"])
            self.assertEqual(by_name.get("torchcodec"), ["0.11.0"])

            # 3. Corrupted manifest fails closed before writing.
            (target / deploy_module.MANIFEST_NAME).write_text("{corrupt", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "corrupted"):
                deploy_module.deploy(target, resource_root=source)

    def test_deploy_refuses_identical_unmanaged_files_and_preserves_external_xla(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "source"
            (source / "torch").mkdir(parents=True)
            (source / "torch" / "__init__.py").write_text("shim_torch = 1\n", encoding="utf-8")
            (source / "stubs" / "torchaudio").mkdir(parents=True)
            (source / "stubs" / "torchaudio" / "__init__.py").write_text("v = 1\n", encoding="utf-8")
            (source / "stubs" / "torch_xla").mkdir(parents=True)
            (source / "stubs" / "torch_xla" / "__init__.py").write_text("shim_xla = 1\n", encoding="utf-8")
            self._write_torch_metadata(source)
            self._write_flash_attn_metadata(source)
            self._write_torchvision_metadata(source)
            self._write_torchcodec_metadata(source)

            # 1. Identical unmanaged torch/__init__.py in a fresh target must be refused.
            fresh = base / "fresh"
            (fresh / "torch").mkdir(parents=True)
            (fresh / "torch" / "__init__.py").write_text("shim_torch = 1\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "unmanaged"):
                deploy_module.deploy(fresh, resource_root=source)
            self.assertFalse((fresh / deploy_module.MANIFEST_NAME).exists())

            # 2. After default deploy, an identical unmanaged torch_xla must be
            #    refused by --with-xla AND preserved untouched by default redeploy.
            managed = base / "managed"
            deploy_module.deploy(managed, resource_root=source)
            ext_xla = managed / "torch_xla" / "__init__.py"
            ext_xla.parent.mkdir()
            ext_xla.write_text("shim_xla = 1\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "unmanaged"):
                deploy_module.deploy(managed, resource_root=source, include_xla=True)
            deploy_module.deploy(managed, resource_root=source, include_xla=False)
            self.assertTrue(ext_xla.is_file())
            self.assertEqual(ext_xla.read_text(encoding="utf-8"), "shim_xla = 1\n")

            # 3. A wheel RECORD-owned torch_xla replacing a previously shim-owned
            #    XLA file must block default redeploy from deleting it.
            xla_target = base / "xla_owned_then_wheel"
            deploy_module.deploy(xla_target, resource_root=source, include_xla=True)
            xla_record = xla_target / "torch_xla-2.5.0.dist-info" / "RECORD"
            xla_record.parent.mkdir()
            xla_record.write_text("torch_xla/__init__.py,,\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "owned by torch_xla-2.5.0.dist-info"):
                deploy_module.deploy(xla_target, resource_root=source, include_xla=False)
            self.assertTrue((xla_target / "torch_xla" / "__init__.py").is_file())

            # 4. Complete pre-manifest legacy default shim migrates cleanly,
            #    while still refusing an identical unmanaged torch_xla on --with-xla.
            legacy = base / "legacy"
            deploy_module.deploy(legacy, resource_root=source)
            (legacy / deploy_module.MANIFEST_NAME).unlink()
            (legacy / "torch_xla").mkdir()
            (legacy / "torch_xla" / "__init__.py").write_text("shim_xla = 1\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "unmanaged"):
                deploy_module.deploy(legacy, resource_root=source, include_xla=True)
            deploy_module.deploy(legacy, resource_root=source, include_xla=False)
            self.assertTrue((legacy / deploy_module.MANIFEST_NAME).is_file())
            self.assertTrue((legacy / "torch_xla" / "__init__.py").is_file())

    def test_retirement_refuses_modified_xla_and_modified_obsolete_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "source"
            (source / "torch").mkdir(parents=True)
            (source / "torch" / "__init__.py").write_text("version = 1\n", encoding="utf-8")
            (source / "stubs" / "torchaudio").mkdir(parents=True)
            (source / "stubs" / "torchaudio" / "__init__.py").write_text("v = 1\n", encoding="utf-8")
            (source / "stubs" / "torch_xla").mkdir(parents=True)
            (source / "stubs" / "torch_xla" / "__init__.py").write_text("shim_xla = 1\n", encoding="utf-8")
            self._write_torch_metadata(source)
            (source / "torch_dist_info" / "METADATA").write_text(
                "Name: torch\nVersion: 2.11.0\n", encoding="utf-8"
            )
            self._write_flash_attn_metadata(source)
            self._write_torchvision_metadata(source)
            self._write_torchcodec_metadata(source)

            # 1. Modified previously-owned XLA file must refuse retirement before any write.
            xla_target = base / "xla_modified"
            deploy_module.deploy(xla_target, resource_root=source, include_xla=True)
            manifest_before = (xla_target / deploy_module.MANIFEST_NAME).read_bytes()
            xla_init = xla_target / "torch_xla" / "__init__.py"
            xla_init.write_text("# locally maintained torch_xla\n", encoding="utf-8")
            (source / "torch" / "__init__.py").write_text("version = 2\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "modified"):
                deploy_module.deploy(xla_target, resource_root=source, include_xla=False)
            self.assertEqual(xla_init.read_text(encoding="utf-8"), "# locally maintained torch_xla\n")
            self.assertEqual((xla_target / "torch" / "__init__.py").read_text(encoding="utf-8"), "version = 1\n")
            self.assertEqual((xla_target / deploy_module.MANIFEST_NAME).read_bytes(), manifest_before)

            # 2. Modified obsolete METADATA during version upgrade must also refuse before any write.
            (source / "torch" / "__init__.py").write_text("version = 1\n", encoding="utf-8")
            meta_target = base / "meta_modified"
            deploy_module.deploy(meta_target, resource_root=source, include_xla=False)
            manifest_before_meta = (meta_target / deploy_module.MANIFEST_NAME).read_bytes()
            old_meta = meta_target / "torch-2.11.0.dist-info" / "METADATA"
            old_meta.write_text("Name: torch\nVersion: 2.11.0\nSummary: local edit\n", encoding="utf-8")
            (source / "torch" / "__init__.py").write_text("version = 2\n", encoding="utf-8")
            (source / "torch_dist_info" / "METADATA").write_text(
                "Name: torch\nVersion: 2.12.0\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "modified"):
                deploy_module.deploy(meta_target, resource_root=source, include_xla=False)
            self.assertEqual(
                old_meta.read_text(encoding="utf-8"),
                "Name: torch\nVersion: 2.11.0\nSummary: local edit\n",
            )
            self.assertFalse((meta_target / "torch-2.12.0.dist-info").exists())
            self.assertEqual((meta_target / "torch" / "__init__.py").read_text(encoding="utf-8"), "version = 1\n")
            self.assertEqual((meta_target / deploy_module.MANIFEST_NAME).read_bytes(), manifest_before_meta)

    def test_interrupted_upgrade_rolls_back_and_recovers_on_redeploy(self):
        import importlib.metadata as importlib_metadata

        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "source"
            (source / "torch").mkdir(parents=True)
            (source / "torch" / "__init__.py").write_text("version = 1\n", encoding="utf-8")
            (source / "stubs" / "torchaudio").mkdir(parents=True)
            (source / "stubs" / "torchaudio" / "__init__.py").write_text("v = 1\n", encoding="utf-8")
            (source / "stubs" / "torch_xla").mkdir(parents=True)
            (source / "stubs" / "torch_xla" / "__init__.py").write_text("shim_xla = 1\n", encoding="utf-8")
            self._write_torch_metadata(source)
            (source / "torch_dist_info" / "METADATA").write_text(
                "Name: torch\nVersion: 2.11.0\n", encoding="utf-8"
            )
            self._write_flash_attn_metadata(source)
            self._write_torchvision_metadata(source)
            self._write_torchcodec_metadata(source)

            def _prepare_v2_source():
                (source / "torch" / "__init__.py").write_text("version = 2\n", encoding="utf-8")
                (source / "torch_dist_info" / "METADATA").write_text(
                    "Name: torch\nVersion: 2.12.0\n", encoding="utf-8"
                )

            def _reset_v1_source():
                (source / "torch" / "__init__.py").write_text("version = 1\n", encoding="utf-8")
                (source / "torch_dist_info" / "METADATA").write_text(
                    "Name: torch\nVersion: 2.11.0\n", encoding="utf-8"
                )

            # 1. Fault during copy/publish rolls back cleanly and redeploy succeeds.
            t_copy = base / "fault_copy"
            _reset_v1_source()
            deploy_module.deploy(t_copy, resource_root=source)
            _prepare_v2_source()
            real_replace = os.replace

            def fail_on_v2_meta(src, dst):
                if str(dst).endswith(os.path.join("torch-2.12.0.dist-info", "METADATA")):
                    raise OSError("copy/publish interrupted")
                return real_replace(src, dst)

            with mock.patch.object(deploy_module.os, "replace", side_effect=fail_on_v2_meta):
                with self.assertRaisesRegex(OSError, "copy/publish interrupted"):
                    deploy_module.deploy(t_copy, resource_root=source)
            self.assertEqual((t_copy / "torch" / "__init__.py").read_text(encoding="utf-8"), "version = 1\n")
            self.assertTrue((t_copy / "torch-2.11.0.dist-info" / "METADATA").is_file())
            self.assertFalse((t_copy / "torch-2.12.0.dist-info").exists())
            self.assertFalse((t_copy / deploy_module.PENDING_MANIFEST_NAME).exists())
            deploy_module.deploy(t_copy, resource_root=source)
            self.assertEqual((t_copy / "torch" / "__init__.py").read_text(encoding="utf-8"), "version = 2\n")
            self.assertFalse((t_copy / "torch-2.11.0.dist-info").exists())

            # 2. Fault during retirement rolls back cleanly and redeploy succeeds.
            t_retire = base / "fault_retire"
            _reset_v1_source()
            deploy_module.deploy(t_retire, resource_root=source)
            _prepare_v2_source()
            with mock.patch.object(
                deploy_module, "_retire_obsolete_files", side_effect=OSError("retire interrupted")
            ):
                with self.assertRaisesRegex(OSError, "retire interrupted"):
                    deploy_module.deploy(t_retire, resource_root=source)
            self.assertEqual((t_retire / "torch" / "__init__.py").read_text(encoding="utf-8"), "version = 1\n")
            self.assertTrue((t_retire / "torch-2.11.0.dist-info" / "METADATA").is_file())
            self.assertFalse((t_retire / "torch-2.12.0.dist-info").exists())
            deploy_module.deploy(t_retire, resource_root=source)
            self.assertFalse((t_retire / "torch-2.11.0.dist-info").exists())
            self.assertTrue((t_retire / "torch-2.12.0.dist-info" / "METADATA").is_file())

            # 3. Fault during final manifest replacement rolls back cleanly and redeploy succeeds.
            t_manifest = base / "fault_manifest"
            _reset_v1_source()
            deploy_module.deploy(t_manifest, resource_root=source)
            _prepare_v2_source()
            with mock.patch.object(
                deploy_module, "_write_manifest", side_effect=OSError("manifest write failed")
            ):
                with self.assertRaisesRegex(OSError, "manifest write failed"):
                    deploy_module.deploy(t_manifest, resource_root=source)
            self.assertEqual((t_manifest / "torch" / "__init__.py").read_text(encoding="utf-8"), "version = 1\n")
            self.assertTrue((t_manifest / "torch-2.11.0.dist-info" / "METADATA").is_file())
            self.assertFalse((t_manifest / "torch-2.12.0.dist-info").exists())
            deploy_module.deploy(t_manifest, resource_root=source)
            dists = [
                d.version for d in importlib_metadata.distributions(path=[str(t_manifest)])
                if d.metadata["Name"] == "torch"
            ]
            self.assertEqual(dists, ["2.12.0"])

            # 4. Simulated hard crash (no rollback ran, pending journal + v2 files left on disk):
            #    subsequent deploy recovers cleanly while still refusing arbitrary unmanaged files.
            t_crash = base / "hard_crash"
            _reset_v1_source()
            deploy_module.deploy(t_crash, resource_root=source)
            _prepare_v2_source()
            # Simulate crash right after writing v2 files + pending journal but before manifest replace.
            v2_plan = deploy_module._plan(t_crash, resource_root=source, include_xla=False)
            pending_map = {}
            for src, dst in v2_plan:
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(Path(src).read_bytes())
                rel = os.path.relpath(dst, t_crash).replace(os.sep, "/")
                pending_map[rel] = deploy_module._sha256(dst)
            deploy_module._write_pending_journal(t_crash, pending_map)
            # Place an unrelated unmanaged torch_xla file to prove recovery does not adopt it.
            (t_crash / "torch_xla").mkdir()
            (t_crash / "torch_xla" / "__init__.py").write_text("shim_xla = 1\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "unmanaged"):
                deploy_module.deploy(t_crash, resource_root=source, include_xla=True)
            # Default recovery deploy succeeds, cleans up v1 metadata and pending journal, keeps external XLA.
            deploy_module.deploy(t_crash, resource_root=source, include_xla=False)
            self.assertFalse((t_crash / "torch-2.11.0.dist-info").exists())
            self.assertTrue((t_crash / "torch-2.12.0.dist-info" / "METADATA").is_file())
            self.assertFalse((t_crash / deploy_module.PENDING_MANIFEST_NAME).exists())
            self.assertTrue((t_crash / "torch_xla" / "__init__.py").is_file())

    def test_mid_retirement_failure_restores_all_previously_retired_files(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "source"
            target = base / "target"
            (source / "torch").mkdir(parents=True)
            (source / "torch" / "__init__.py").write_text("version = 1\n", encoding="utf-8")
            (source / "stubs" / "torchaudio").mkdir(parents=True)
            (source / "stubs" / "torchaudio" / "__init__.py").write_text("v = 1\n", encoding="utf-8")
            self._write_torch_metadata(source)
            (source / "torch_dist_info" / "METADATA").write_text(
                "Name: torch\nVersion: 2.11.0\n", encoding="utf-8"
            )
            self._write_flash_attn_metadata(source)
            self._write_torchvision_metadata(source)
            self._write_torchcodec_metadata(source)

            deploy_module.deploy(target, resource_root=source)
            v1_meta_bytes = (target / "torch-2.11.0.dist-info" / "METADATA").read_bytes()
            v1_top_bytes = (target / "torch-2.11.0.dist-info" / "top_level.txt").read_bytes()
            manifest_before = (target / deploy_module.MANIFEST_NAME).read_bytes()

            (source / "torch" / "__init__.py").write_text("version = 2\n", encoding="utf-8")
            (source / "torch_dist_info" / "METADATA").write_text(
                "Name: torch\nVersion: 2.12.0\n", encoding="utf-8"
            )

            real_replace = os.replace

            def fail_on_second_retirement(src, dst):
                if Path(dst).name == "retire_1":
                    raise OSError("retire_1 failed mid-retirement")
                return real_replace(src, dst)

            with mock.patch.object(deploy_module.os, "replace", side_effect=fail_on_second_retirement):
                with self.assertRaisesRegex(OSError, "retire_1 failed mid-retirement"):
                    deploy_module.deploy(target, resource_root=source)

            # Both previously retired file (retire_0) and unretired file (retire_1) are intact.
            self.assertEqual((target / "torch" / "__init__.py").read_text(encoding="utf-8"), "version = 1\n")
            self.assertEqual((target / "torch-2.11.0.dist-info" / "METADATA").read_bytes(), v1_meta_bytes)
            self.assertEqual((target / "torch-2.11.0.dist-info" / "top_level.txt").read_bytes(), v1_top_bytes)
            self.assertFalse((target / "torch-2.12.0.dist-info").exists())
            self.assertEqual((target / deploy_module.MANIFEST_NAME).read_bytes(), manifest_before)

    def test_crash_then_failed_recovery_preserves_journal_for_retry_and_double_fault_preserves_backups(self):
        import json
        import re

        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "source"
            (source / "torch").mkdir(parents=True)
            (source / "torch" / "__init__.py").write_text("version = 1\n", encoding="utf-8")
            (source / "stubs" / "torchaudio").mkdir(parents=True)
            (source / "stubs" / "torchaudio" / "__init__.py").write_text("v = 1\n", encoding="utf-8")
            self._write_torch_metadata(source)
            (source / "torch_dist_info" / "METADATA").write_text(
                "Name: torch\nVersion: 2.11.0\n", encoding="utf-8"
            )
            self._write_flash_attn_metadata(source)
            self._write_torchvision_metadata(source)
            self._write_torchcodec_metadata(source)

            # 1. Crash -> failed recovery (manifest failure) -> successful retry (P1-4).
            t_retry = base / "crash_failed_recovery"
            deploy_module.deploy(t_retry, resource_root=source)
            (source / "torch" / "__init__.py").write_text("version = 2\n", encoding="utf-8")
            (source / "torch_dist_info" / "METADATA").write_text(
                "Name: torch\nVersion: 2.12.0\n", encoding="utf-8"
            )
            v2_plan = deploy_module._plan(t_retry, resource_root=source, include_xla=False)
            pending_map = {}
            for src, dst in v2_plan:
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(Path(src).read_bytes())
                rel = os.path.relpath(dst, t_retry).replace(os.sep, "/")
                pending_map[rel] = deploy_module._sha256(dst)
            deploy_module._write_pending_journal(t_retry, pending_map)
            original_journal = (t_retry / deploy_module.PENDING_MANIFEST_NAME).read_bytes()

            with mock.patch.object(
                deploy_module, "_write_manifest", side_effect=OSError("recovery manifest failed")
            ):
                with self.assertRaisesRegex(OSError, "recovery manifest failed"):
                    deploy_module.deploy(t_retry, resource_root=source)
            # Journal must be preserved intact after failed recovery rollback!
            self.assertEqual(
                (t_retry / deploy_module.PENDING_MANIFEST_NAME).read_bytes(),
                original_journal,
            )
            # Subsequent retry recovers cleanly.
            deploy_module.deploy(t_retry, resource_root=source)
            self.assertFalse((t_retry / "torch-2.11.0.dist-info").exists())
            self.assertTrue((t_retry / "torch-2.12.0.dist-info" / "METADATA").is_file())
            self.assertFalse((t_retry / deploy_module.PENDING_MANIFEST_NAME).exists())

            # 2. Double fault: manifest failure + restoration failure preserves unrecovered backup (P1-5).
            (source / "torch" / "__init__.py").write_text("version = 1\n", encoding="utf-8")
            (source / "torch_dist_info" / "METADATA").write_text(
                "Name: torch\nVersion: 2.11.0\n", encoding="utf-8"
            )
            t_double = base / "double_fault"
            deploy_module.deploy(t_double, resource_root=source)
            (source / "torch" / "__init__.py").write_text("version = 2\n", encoding="utf-8")
            (source / "torch_dist_info" / "METADATA").write_text(
                "Name: torch\nVersion: 2.12.0\n", encoding="utf-8"
            )

            real_replace = os.replace
            torch_init_dst = str((t_double / "torch" / "__init__.py").resolve())

            def fail_restore_torch_init(src, dst):
                if os.path.realpath(dst) == torch_init_dst and "backup" in str(src):
                    raise OSError("restore torch/__init__.py denied")
                return real_replace(src, dst)

            with mock.patch.object(
                deploy_module, "_write_manifest", side_effect=OSError("manifest commit failed")
            ), mock.patch.object(
                deploy_module.os, "replace", side_effect=fail_restore_torch_init
            ):
                with self.assertRaises(RuntimeError) as caught:
                    deploy_module.deploy(t_double, resource_root=source)

            exc = caught.exception
            self.assertIsInstance(exc.__cause__, OSError)
            self.assertIn("manifest commit failed", str(exc.__cause__))
            message = str(exc)
            self.assertIn("manifest commit failed", message)
            self.assertIn("restore torch/__init__.py denied", message)
            self.assertIn("preserved backups in ", message)
            match = re.search(r"preserved backups in ([^ ]+)", message)
            self.assertIsNotNone(match, message)
            recovery_dir = Path(match.group(1))
            self.assertTrue(recovery_dir.is_dir())
            rec_manifest = json.loads((recovery_dir / "recovery_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("torch/__init__.py", rec_manifest["backups"].values())
            for fname, rel in rec_manifest["backups"].items():
                if rel == "torch/__init__.py":
                    self.assertEqual((recovery_dir / fname).read_text(encoding="utf-8"), "version = 1\n")

    def test_late_crash_before_or_after_manifest_commit_still_prunes_obsolete_dirs(self):
        import importlib.metadata as importlib_metadata
        from importlib.machinery import PathFinder

        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "source"
            (source / "torch").mkdir(parents=True)
            (source / "stubs" / "torchaudio").mkdir(parents=True)
            (source / "stubs" / "torchaudio" / "__init__.py").write_text("v = 1\n", encoding="utf-8")
            (source / "stubs" / "torch_xla").mkdir(parents=True)
            (source / "stubs" / "torch_xla" / "__init__.py").write_text("shim_xla = 1\n", encoding="utf-8")
            self._write_torch_metadata(source)
            self._write_flash_attn_metadata(source)
            self._write_torchvision_metadata(source)
            self._write_torchcodec_metadata(source)

            for case in ("before_manifest_commit", "after_manifest_commit"):
                with self.subTest(crash_boundary=case):
                    target = base / ("late_crash_" + case)
                    (source / "torch" / "__init__.py").write_text("version = 1\n", encoding="utf-8")
                    (source / "torch_dist_info" / "METADATA").write_text(
                        "Name: torch\nVersion: 2.11.0\n", encoding="utf-8"
                    )
                    deploy_module.deploy(target, resource_root=source, include_xla=True)
                    # Also plant a cached bytecode dir inside torch_xla to mimic post-import state.
                    xla_cache = target / "torch_xla" / "__pycache__"
                    xla_cache.mkdir()
                    (xla_cache / "__init__.cpython-311.pyc").write_bytes(b"pyc")

                    # Prepare v2 upgrade with XLA disabled.
                    (source / "torch" / "__init__.py").write_text("version = 2\n", encoding="utf-8")
                    (source / "torch_dist_info" / "METADATA").write_text(
                        "Name: torch\nVersion: 2.12.0\n", encoding="utf-8"
                    )
                    v2_plan = deploy_module._plan(target, resource_root=source, include_xla=False)
                    pending_files = {}
                    for src, dst in v2_plan:
                        Path(dst).parent.mkdir(parents=True, exist_ok=True)
                        Path(dst).write_bytes(Path(src).read_bytes())
                        rel = os.path.relpath(dst, target).replace(os.sep, "/")
                        pending_files[rel] = deploy_module._sha256(dst)
                    retired_rels = [
                        "torch-2.11.0.dist-info/METADATA",
                        "torch-2.11.0.dist-info/top_level.txt",
                        "torch_xla/__init__.py",
                    ]
                    deploy_module._write_pending_journal(
                        target, pending_files, retire_rels=retired_rels
                    )
                    # Simulate retirement moves having completed (files gone, empty/pycache dirs left).
                    for rel in retired_rels:
                        (target / rel).unlink()
                    if case == "after_manifest_commit":
                        deploy_module._write_manifest(target, v2_plan)

                    # Confirm the broken intermediate state exists before recovery.
                    self.assertTrue((target / "torch-2.11.0.dist-info").is_dir())
                    self.assertTrue((target / "torch_xla").is_dir())
                    self.assertTrue((target / deploy_module.PENDING_MANIFEST_NAME).is_file())

                    # Redeploy recovers completely and prunes obsolete dist-info and torch_xla dirs.
                    deploy_module.deploy(target, resource_root=source, include_xla=False)
                    self.assertFalse((target / "torch-2.11.0.dist-info").exists())
                    self.assertFalse((target / "torch_xla").exists())
                    self.assertFalse((target / deploy_module.PENDING_MANIFEST_NAME).exists())
                    torch_dists = [
                        d.version
                        for d in importlib_metadata.distributions(path=[str(target)])
                        if d.metadata["Name"] == "torch" or "torch-2." in str(d._path)
                    ]
                    self.assertEqual(torch_dists, ["2.12.0"])
                    self.assertIsNone(PathFinder.find_spec("torch_xla", [str(target)]))

    @unittest.skipUnless(os.name == "posix", "requires flock")
    def test_concurrent_deploy_cannot_read_a_live_journal(self):
        target = self._deployed_target()
        write_manifest = deploy_module._write_manifest

        def commit_with_contender(*args):
            # A second deployment must wait before reading ownership, even
            # after the first has committed but not yet cleared its journal.
            write_manifest(*args)
            self.assertTrue((target / deploy_module.PENDING_MANIFEST_NAME).exists())
            contender = """
import fcntl
import runpy
import sys

deploy = runpy.run_path(sys.argv[1])["deploy"]
def unexpected_read(*args, **kwargs):
    sys.exit("concurrent deployment reached ownership checks")
deploy.__globals__["_check_ownership"] = unexpected_read
flock = fcntl.flock
fcntl.flock = lambda fd, mode: flock(fd, mode | fcntl.LOCK_NB)
try:
    deploy(sys.argv[2])
except BlockingIOError:
    sys.exit(0)
sys.exit("concurrent deployment entered a live transaction")
"""
            result = run_python_child(
                ["-S", "-c", contender, _MODULE_PATH, target], timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

        with mock.patch.object(deploy_module, "_write_manifest", commit_with_contender):
            deploy_module.deploy(target)
        self.assertFalse((target / deploy_module.PENDING_MANIFEST_NAME).exists())
        deploy_module.deploy(target)
        self.assertEqual(deploy_module.check_details(target)[1], [])

    @unittest.skipUnless(os.name == "posix", "requires directory flock")
    def test_deploy_rejects_a_target_replaced_while_waiting(self):
        import fcntl

        target = self._deployed_target()
        previous = target.with_name("previous")
        real_flock = fcntl.flock

        def replace_before_acquiring(fd, operation):
            target.rename(previous)
            target.mkdir()
            return real_flock(fd, operation)

        with mock.patch.object(fcntl, "flock", replace_before_acquiring):
            with self.assertRaisesRegex(RuntimeError, "target changed while waiting"):
                deploy_module.deploy(target)

        self.assertEqual(list(target.iterdir()), [])
        self.assertTrue((previous / "torch" / "__init__.py").is_file())
        probe = os.open(previous, os.O_RDONLY)
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe)

    @unittest.skipUnless(os.name == "posix", "requires directory flock")
    def test_failed_deploy_releases_lock_and_rejects_external_links(self):
        import fcntl

        target = self._deployed_target()
        destination = target / "torch" / "__init__.py"
        external = target.parent / "unmanaged"
        os.link(destination, external)
        with self.assertRaisesRegex(RuntimeError, "unmanaged file"):
            deploy_module.deploy(target)
        self.assertTrue(os.path.samefile(destination, external))
        probe = os.open(target, os.O_RDONLY)
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe)

    def test_repeated_deploy_is_byte_identical(self):
        target = self._deployed_target()
        first = {
            Path(destination).relative_to(target.resolve()): Path(destination).read_bytes()
            for _source, destination in deploy_module._plan(target)
        }

        deploy_module.deploy(target)

        second = {
            Path(destination).relative_to(target.resolve()): Path(destination).read_bytes()
            for _source, destination in deploy_module._plan(target)
        }
        self.assertEqual(second, first)
        self.assertEqual(deploy_module.check_details(target)[1], [])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks are unavailable")
    def test_deploy_rejects_symlinked_managed_package(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        base = Path(temporary_directory.name)
        target = base / "target"
        outside = base / "outside"
        target.mkdir()
        outside.mkdir()
        sentinel = outside / "__init__.py"
        sentinel.write_text("outside = True\n", encoding="utf-8")
        try:
            os.symlink(str(outside), str(target / "flash_attn"))
        except OSError as error:
            self.skipTest("cannot create symlink: %s" % error)

        _checked_target, problems = deploy_module.check_details(target)
        self.assertIn("unsafe", {kind for kind, _path in problems})
        with self.assertRaisesRegex(RuntimeError, r"unsafe.*\(symlink\)"):
            deploy_module.deploy(target)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "outside = True\n")
        self.assertFalse((target / "torch" / "__init__.py").exists())

    def test_deploy_preflight_rejects_regular_file_parent_without_partial_write(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        target = Path(temporary_directory.name) / "target"
        target.mkdir()
        (target / "torchvision").write_text("not a directory\n", encoding="utf-8")

        with self.assertRaisesRegex(RuntimeError, r"unsafe.*\(non-directory\)"):
            deploy_module.deploy(target)
        self.assertFalse((target / "torch" / "__init__.py").exists())

    def test_plan_requires_stub_packages_and_metadata(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        source = Path(temporary_directory.name) / "source"
        source.mkdir()
        (source / "torch").mkdir(exist_ok=True)
        (source / "torch" / "__init__.py").write_text("shim = True\n", encoding="utf-8")

        with self.assertRaisesRegex(RuntimeError, "stubs directory"):
            deploy_module._plan(source / "target", resource_root=source)

        package = source / "stubs" / "example"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("stub = True\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "torch metadata"):
            deploy_module._plan(source / "target", resource_root=source)

        (source / "torch_dist_info").mkdir()
        (source / "torch_dist_info" / "METADATA").write_text(
            "Name: torch\nVersion: 9.9.0\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(RuntimeError, "torch top-level metadata"):
            deploy_module._plan(source / "target", resource_root=source)

        (source / "torch_dist_info" / "top_level.txt").write_text(
            "torch\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(RuntimeError, "flash-attn metadata"):
            deploy_module._plan(source / "target", resource_root=source)

        self._write_flash_attn_metadata(source)
        with self.assertRaisesRegex(RuntimeError, "torchvision metadata"):
            deploy_module._plan(source / "target", resource_root=source)

        self._write_torchvision_metadata(source)
        with self.assertRaisesRegex(RuntimeError, "torchcodec metadata"):
            deploy_module._plan(source / "target", resource_root=source)

    def test_plan_rejects_any_first_level_stub_directory_without_initializer(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        source = Path(temporary_directory.name) / "source"
        complete = source / "stubs" / "complete"
        incomplete = source / "stubs" / "incomplete"
        complete.mkdir(parents=True)
        incomplete.mkdir()
        (source / "torch").mkdir(exist_ok=True)
        (source / "torch" / "__init__.py").write_text("shim = True\n", encoding="utf-8")
        (complete / "__init__.py").write_text("stub = True\n", encoding="utf-8")
        (incomplete / "api.py").write_text("stub = False\n", encoding="utf-8")
        self._write_torch_metadata(source)

        with self.assertRaisesRegex(RuntimeError, r"missing __init__\.py"):
            deploy_module._plan(source / "target", resource_root=source)

    def test_plan_ignores_install_generated_stub_bytecode_cache(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        source = Path(temporary_directory.name) / "source"
        package = source / "stubs" / "example"
        bytecode_cache = source / "stubs" / "__pycache__"
        package.mkdir(parents=True)
        bytecode_cache.mkdir()
        (source / "torch").mkdir(exist_ok=True)
        (source / "torch" / "__init__.py").write_text("shim = True\n", encoding="utf-8")
        (package / "__init__.py").write_text("stub = True\n", encoding="utf-8")
        (bytecode_cache / "__init__.cpython-311.pyc").write_bytes(b"bytecode")
        self._write_torch_metadata(source)
        self._write_flash_attn_metadata(source)
        self._write_torchvision_metadata(source)
        self._write_torchcodec_metadata(source)

        planned = deploy_module._plan(source / "target", resource_root=source)

        destinations = [destination for _source, destination in planned]
        self.assertTrue(any("example" in destination for destination in destinations))
        self.assertFalse(any("__pycache__" in destination for destination in destinations))

    def test_deploy_rejects_source_destination_alias_without_partial_write(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        source = Path(temporary_directory.name) / "source"
        package = source / "stubs" / "example"
        package.mkdir(parents=True)
        (source / "torch").mkdir(exist_ok=True)
        (source / "torch" / "__init__.py").write_text("shim = True\n", encoding="utf-8")
        package_init = package / "__init__.py"
        package_init.write_text("stub = True\n", encoding="utf-8")
        self._write_torch_metadata(source)
        self._write_flash_attn_metadata(source)
        self._write_torchvision_metadata(source)
        self._write_torchcodec_metadata(source)

        _checked_target, problems = deploy_module.check_details(
            source / "stubs", resource_root=source
        )
        problem_map = {Path(path): kind for kind, path in problems}
        self.assertEqual(problem_map[package_init.resolve()], "unsafe")
        with self.assertRaisesRegex(RuntimeError, r"unsafe.*\(same-file\)"):
            deploy_module.deploy(source / "stubs", resource_root=source)
        self.assertEqual(package_init.read_text(encoding="utf-8"), "stub = True\n")
        self.assertFalse((source / "stubs" / "torch" / "__init__.py").exists())

    def test_explicit_relative_target_preserves_public_return_shape(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        previous_directory = os.getcwd()
        os.chdir(temporary_directory.name)
        try:
            requested_target = Path("relative site")
            returned_target, deployed = deploy_module.deploy(requested_target)
            self.assertIs(returned_target, requested_target)
            self.assertTrue(deployed)
            self.assertTrue(all(not os.path.isabs(path) for path in deployed))
            self.assertTrue(
                all(Path(path).parts[0] == str(requested_target) for path in deployed)
            )

            missing = requested_target / "torchaudio" / "__init__.py"
            missing.unlink()
            checked_target, problems = deploy_module.check(requested_target)
            self.assertIs(checked_target, requested_target)
            self.assertIn(str(missing), problems)
            self.assertTrue(all(not os.path.isabs(path) for path in problems))
        finally:
            os.chdir(previous_directory)

    def test_cli_rejects_missing_target_value(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            at_end = deploy_module.main(["--target"])
            before_check = deploy_module.main(["--target", "--check"])
        self.assertEqual(at_end, 2)
        self.assertEqual(before_check, 2)
        self.assertIn("--target requires a path", output.getvalue())

    def test_cli_verification_uses_torch_api_version(self):
        with tempfile.TemporaryDirectory() as target:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = deploy_module.main(["--target", target])
        self.assertEqual(status, 0)
        text = output.getvalue()
        self.assertIn("torch.__torch_version__", text)
        self.assertIn("torch.version.__version__", text)
        self.assertNotIn("torch.__version__", text)

    def test_destination_rejects_parent_traversal(self):
        with tempfile.TemporaryDirectory() as target:
            with self.assertRaisesRegex(RuntimeError, "unsafe"):
                deploy_module._destination(target, "..", "escape.py")

    @unittest.skipUnless(os.name == "posix" and hasattr(os, "symlink"), "POSIX symlinks are unavailable")
    def test_normalise_target_resolves_symlink_before_parent_dotdot(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            real_parent = base / "real_parent"
            real_child = real_parent / "child"
            real_child.mkdir(parents=True)
            link_holder = base / "other" / "nested"
            link_holder.mkdir(parents=True)
            link_path = link_holder / "child_link"
            try:
                os.symlink(str(real_child), str(link_path))
            except OSError as error:
                self.skipTest("cannot create symlink: %s" % error)

            self.assertEqual(
                Path(deploy_module._normalise_target(link_path / "..")),
                real_parent,
            )


if __name__ == "__main__":
    unittest.main()
