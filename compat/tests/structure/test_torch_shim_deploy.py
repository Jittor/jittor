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

    def _make_custom_resource_root(self, root, *, torch_version, torch_summary, entry_body):
        (root / "torch").mkdir(parents=True, exist_ok=True)
        (root / "torch" / "__init__.py").write_text(entry_body, encoding="utf-8")
        for stub_pkg, body in (
            ("flash_attn", "STUB = 'fa'\n"),
            ("torch_xla", "STUB = 'xla'\n"),
        ):
            pkg_dir = root / "stubs" / stub_pkg
            pkg_dir.mkdir(parents=True, exist_ok=True)
            (pkg_dir / "__init__.py").write_text(body, encoding="utf-8")
        meta_dir = root / "torch_dist_info"
        meta_dir.mkdir(exist_ok=True)
        (meta_dir / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: torch\nVersion: {torch_version}\nSummary: {torch_summary}\n",
            encoding="utf-8",
        )
        (meta_dir / "top_level.txt").write_text("torch\n", encoding="utf-8")
        for dirname, pkg_name, ver, top_pkg in (
            ("flash_attn_dist_info", "flash-attn", "2.7.4.post1", "flash_attn"),
            ("torchvision_dist_info", "torchvision", "0.26.0", "torchvision"),
            ("torchcodec_dist_info", "torchcodec", "0.10.0", "torchcodec"),
        ):
            d = root / dirname
            d.mkdir(exist_ok=True)
            (d / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {pkg_name}\nVersion: {ver}\n"
                f"Summary: Jittor-backed {pkg_name} compatibility surface\n",
                encoding="utf-8",
            )
            (d / "top_level.txt").write_text(f"{top_pkg}\n", encoding="utf-8")

    def test_deploy_supports_cross_version_and_same_version_metadata_upgrades(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            src_v1 = base / "src_v1"
            src_v2 = base / "src_v2"
            src_v2_meta = base / "src_v2_meta"
            target = base / "site"
            self._make_custom_resource_root(
                src_v1,
                torch_version="2.11.0",
                torch_summary="Independent Torch frontend over the Jittor native runtime",
                entry_body='"""jittor.compat.torch v1"""\nV = 1\n',
            )
            self._make_custom_resource_root(
                src_v2,
                torch_version="2.12.0",
                torch_summary="Independent Torch frontend over the Jittor native runtime",
                entry_body='"""jittor.compat.torch v2"""\nV = 2\n',
            )
            self._make_custom_resource_root(
                src_v2_meta,
                torch_version="2.12.0",
                torch_summary="Independent Torch frontend over the Jittor native runtime (rev 2)",
                entry_body='"""jittor.compat.torch v2"""\nV = 2\n',
            )

            deploy_module.deploy(target, resource_root=src_v1)
            self.assertTrue((target / "torch-2.11.0.dist-info" / "METADATA").is_file())
            self.assertTrue((target / deploy_module.MANIFEST_FILENAME).is_file())

            # Cross-version upgrade (2.11.0 -> 2.12.0) must succeed and retire old dist-info.
            deploy_module.deploy(target, resource_root=src_v2)
            self.assertEqual(deploy_module.check_details(target, resource_root=src_v2)[1], [])
            self.assertEqual((target / "torch" / "__init__.py").read_text(encoding="utf-8"), '"""jittor.compat.torch v2"""\nV = 2\n')
            self.assertTrue((target / "torch-2.12.0.dist-info" / "METADATA").is_file())
            self.assertFalse((target / "torch-2.11.0.dist-info").exists())

            # Same-version METADATA content change must also succeed cleanly.
            deploy_module.deploy(target, resource_root=src_v2_meta)
            self.assertEqual(deploy_module.check_details(target, resource_root=src_v2_meta)[1], [])
            self.assertIn(
                "(rev 2)",
                (target / "torch-2.12.0.dist-info" / "METADATA").read_text(encoding="utf-8"),
            )

    def test_deploy_refuses_unmanaged_torch_xla_even_after_prior_default_deploy(self):
        target = self._deployed_target()
        external_xla = target / "torch_xla" / "__init__.py"
        external_xla.parent.mkdir()
        external_xla.write_bytes(b"# external torch_xla")
        with self.assertRaisesRegex(RuntimeError, "unmanaged"):
            deploy_module.deploy(target, include_xla=True)
        self.assertEqual(external_xla.read_bytes(), b"# external torch_xla")
        self.assertFalse((target / "torch_xla" / "core" / "xla_model.py").exists())

    def test_deploy_migrates_legacy_pre_manifest_shim_and_refuses_unmanaged_xla(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            src_old = base / "src_old"
            src_new = base / "src_new"
            target = base / "site"
            self._make_custom_resource_root(
                src_old,
                torch_version="2.10.0",
                torch_summary="Independent Torch frontend over the Jittor native runtime",
                entry_body='"""jittor.compat.torch legacy"""\nV = 0\n',
            )
            self._make_custom_resource_root(
                src_new,
                torch_version="2.11.0",
                torch_summary="Independent Torch frontend over the Jittor native runtime",
                entry_body='"""jittor.compat.torch current"""\nV = 1\n',
            )
            # Simulate a pre-manifest deployment by removing the manifest file.
            deploy_module.deploy(target, resource_root=src_old)
            (target / deploy_module.MANIFEST_FILENAME).unlink()

            # Unmanaged torch_xla must still be refused during legacy migration.
            ext_xla = target / "torch_xla" / "__init__.py"
            ext_xla.parent.mkdir()
            ext_xla.write_bytes(b"# external xla")
            with self.assertRaisesRegex(RuntimeError, "unmanaged"):
                deploy_module.deploy(target, resource_root=src_new, include_xla=True)
            self.assertEqual(ext_xla.read_bytes(), b"# external xla")

            # Default legacy migration upgrades core shim files, retires old dist-info,
            # writes the manifest, and leaves the foreign torch_xla untouched.
            deploy_module.deploy(target, resource_root=src_new, include_xla=False)
            self.assertTrue((target / deploy_module.MANIFEST_FILENAME).is_file())
            self.assertFalse((target / "torch-2.10.0.dist-info").exists())
            self.assertTrue((target / "torch-2.11.0.dist-info" / "METADATA").is_file())
            self.assertEqual(ext_xla.read_bytes(), b"# external xla")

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
