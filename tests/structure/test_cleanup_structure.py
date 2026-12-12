"""Boundary rules left over from the Stage 6 tools, examples and wheel cleanup.

Two kinds of assertion used to live here, and only one of them earned its place.

**Rules** stay: no module/package path collisions, no shadowed definitions, no
unreviewed cross-file duplicates, imports pointing only at canonical runtime
modules, development trees that are not import packages, shell tools that parse,
tool imports without side effects. These say something true about the design and
survive a file moving.

**Manifests** are gone: the exact entry set of ``python/jittor``, the exact set of
root-level modules, the list of documentation files that must exist, the list of
moved tool and example paths, the list of ``extern`` subdirectories. Every one of
them was a copy of the directory tree written a second time, so relocating a
single file meant editing this test -- and none of them would have caught a wrong
answer from any of that code.

**Migration guards** -- assertions that something already deleted stays deleted --
are true forever the moment the migration lands, and then cost the gate time for
nothing. They now carry an expiry date; see
``test_migration_guards_have_not_outlived_their_purpose``.
"""

from __future__ import print_function

import ast
import datetime
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Dict, List, Tuple
import unittest

from _helpers.child_process import run_python_child


#: After this date the migration guards in this file must be deleted rather than
#: carried forever. Moving the date is a decision someone makes on purpose, with
#: a reason; leaving them in place silently is what the audit found.
MIGRATION_GUARD_EXPIRY = datetime.date(2027, 3, 1)

#: The import-layering checker owns the classification "this path is setuptools
#: output, not source", and its answer is the project's: output has no
#: ``__init__.py`` of its own, a package named ``build`` does. Loading it keeps
#: one answer instead of a second opinion -- and a local restatement would be a
#: cross-file duplicate, i.e. exactly what the gate below reports. It loads on
#: first use, not at import, so that a non-source checkout still reaches the
#: ``setUpClass`` skip below instead of failing collection.
_IMPORT_LAYERING_CHECKER = (
    Path(__file__).resolve().parents[2] / "tools" / "lint" / "check_import_layering.py"
)

_BUILD_OUTPUT_FILTER = None


def _is_build_output(relative, base):
    global _BUILD_OUTPUT_FILTER
    if _BUILD_OUTPUT_FILTER is None:
        spec = importlib.util.spec_from_file_location(
            "jittor_check_import_layering", _IMPORT_LAYERING_CHECKER
        )
        if spec is None or spec.loader is None:
            raise ImportError("cannot load " + str(_IMPORT_LAYERING_CHECKER))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BUILD_OUTPUT_FILTER = module._is_build_output
    return _BUILD_OUTPUT_FILTER(relative, base)


def _runtime_sources(repo_root):
    return sorted(
        path
        for root in (repo_root / "python/jittor", repo_root / "backends", repo_root / "compat")
        for path in root.rglob("*.py")
        if not _is_build_output(path.relative_to(root), root)
    )


class TestCleanupStructure(unittest.TestCase):
    repo_root: Path

    @classmethod
    def setUpClass(cls):
        cls.repo_root = Path(__file__).resolve().parents[2]
        if not (cls.repo_root / "pyproject.toml").is_file():
            raise unittest.SkipTest("cleanup contracts require a source checkout")

    def test_migration_guards_have_not_outlived_their_purpose(self):
        guards = (
            "test_retired_runtime_payloads_are_absent",
            "test_legacy_fsdp2_path_names_are_absent_everywhere",
            "test_vcompiler_retirement_is_documented",
        )
        self.assertLess(
            datetime.date.today(),
            MIGRATION_GUARD_EXPIRY,
            "these one-shot migration guards have been true since the migration "
            "landed and are now pure gate weight: %s. Delete them together with "
            "this test, or move MIGRATION_GUARD_EXPIRY with a written reason." % ", ".join(guards),
        )

    def test_retired_runtime_payloads_are_absent(self):
        retired = (
            "python/jittor/attention.py",
            "python/jittor/contrib.py",
            "python/jittor/gradfunctional",
            "python/jittor/lr_scheduler.py",
            "python/jittor/nn/sparse.py",
            "python/jittor/other",
            "python/jittor/script",
            "python/jittor/demo",
            "python/jittor/notebook",
            "python/jittor/optim.py",
            "python/jittor/weightnorm.py",
            "python/jittor/sparse.py",
            "python/jittor/vcompiler",
            "python/jittor/version",
            "python/jittor/utils/polish.py",
            "python/jittor/utils/polish_centos.py",
            "python/jittor/extern/llvm",
            "python/jittor_utils/translator.py",
            "python/jittor_utils/pack_offline.py",
            "tools/docs/legacy/make_doc.py",
        )
        for relative in retired:
            with self.subTest(path=relative):
                self.assertFalse((self.repo_root / relative).exists())

    def test_runtime_tree_has_no_module_package_path_collisions(self):
        collisions = []
        for module_path in _runtime_sources(self.repo_root):
            if module_path.name == "__init__.py":
                continue
            package_path = module_path.with_suffix("")
            if package_path.is_dir():
                collisions.append(
                    (
                        module_path.relative_to(self.repo_root).as_posix(),
                        package_path.relative_to(self.repo_root).as_posix() + "/",
                    )
                )
        self.assertEqual(collisions, [])

    def test_runtime_files_have_no_shadowed_top_level_definitions(self):
        duplicates = []
        for path in _runtime_sources(self.repo_root):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            definitions: Dict[str, List[int]] = {}
            for node in tree.body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                is_overload = any(
                    (isinstance(decorator, ast.Name) and decorator.id == "overload")
                    or (isinstance(decorator, ast.Attribute) and decorator.attr == "overload")
                    for decorator in node.decorator_list
                )
                if is_overload:
                    continue
                definitions.setdefault(node.name, []).append(node.lineno)
            for name, lines in definitions.items():
                if len(lines) > 1:
                    duplicates.append(
                        (
                            path.relative_to(self.repo_root).as_posix(),
                            name,
                            lines,
                        )
                    )
        self.assertEqual(duplicates, [])

    def test_cross_file_duplicate_implementations_are_reviewed(self):
        """Reviewed, and the report says which tree a duplicate is in.

        This scans the test tree as well as the shipped one. It used to skip any
        path with a `tests` component, which made the gate green by narrowing
        what it looks at: that also stopped it noticing an implementation copied
        into a test, which is the failure this gate exists for. The ledger entry
        that tracked it left the choice written down -- "excluding the tree outright would also
        stop it noticing a real implementation copied into a test. Reporting the
        two kinds separately is the shape that keeps both."

        So the two kinds are answered differently. A shipped duplicate is
        reviewed by *exact group*: copying a kernel to a new pair of files is not
        covered by having reviewed the old pair. A test-tree duplicate is
        reviewed by *name*, because the same four-line `Base` or `setUpModule`
        is scaffolding that will keep being repeated, and a reason per name is
        what a reader needs. That is looser in one direction -- a new group
        reusing an allowed name slips through -- so the report below names the
        kind, and a new *name* in either tree still fails.
        """
        implementations: Dict[str, List[Tuple[str, str]]] = {}
        sources = sorted(
            path
            for root in (
                self.repo_root / "python",
                self.repo_root / "backends",
                self.repo_root / "compat",
                self.repo_root / "tests",
            )
            for path in root.rglob("*.py")
            if not _is_build_output(path.relative_to(root), root)
        )
        for path in sources:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in tree.body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if any(
                    (isinstance(decorator, ast.Name) and decorator.id == "overload")
                    or (isinstance(decorator, ast.Attribute) and decorator.attr == "overload")
                    for decorator in node.decorator_list
                ):
                    continue
                if getattr(node, "end_lineno", node.lineno) - node.lineno < 3:
                    continue
                orig_name = node.name
                orig_decorators = node.decorator_list
                node.name = "_"
                node.decorator_list = []
                fingerprint = ast.dump(node, include_attributes=False)
                node.name = orig_name
                node.decorator_list = orig_decorators
                implementations.setdefault(fingerprint, []).append(
                    (
                        path.relative_to(self.repo_root).as_posix(),
                        orig_name,
                    )
                )

        duplicate_groups = [
            frozenset(group)
            for group in implementations.values()
            if len({path for path, _name in group}) > 1
        ]
        deploy_helpers = frozenset(
            {
                ("compat/shim/deploy.py", "_default_site_packages"),
                ("compat/triton/deploy.py", "_default_site_packages"),
            }
        )
        stub_fallbacks = frozenset(
            {
                (
                    "compat/shim/resources/stubs/torchaudio/__init__.py",
                    "_AnyModule",
                ),
                (
                    "compat/shim/resources/stubs/torchdata/__init__.py",
                    "_AnyModule",
                ),
            }
        )
        tuple_helpers = frozenset(
            {
                ("backends/acl/kernels/ops/conv_op.py", "_ntuple"),
                ("python/jittor/ops/tuples.py", "_ntuple"),
            }
        )
        # StochasticDepth / _make_divisible / SqueezeExcitation /
        # ConvNormActivation used to be listed here as reviewed copies; they now
        # live once in jittor/models/_utils.py.
        model_local_groups = {
            frozenset(
                {
                    ("python/jittor/models/googlenet.py", "BasicConv2d"),
                    ("python/jittor/models/inception.py", "BasicConv2d"),
                }
            ),
        }
        acl_shared_helpers = {
            frozenset(
                {
                    ("backends/acl/kernels/ops/getitem_op.py", name),
                    ("backends/acl/kernels/ops/setitem_op.py", name),
                }
            )
            for name in ("caculate_shape", "can_broadcast_and_shape")
        }
        acl_forward_helpers = frozenset(
            {
                ("backends/acl/kernels/ops/index_op.py", "range_forward"),
                ("backends/acl/kernels/ops/setitem_op.py", "setitem_forward"),
            }
        )
        legacy_loader_names = {
            "_maybe_decode_ascii",
            "persistent_load",
            "_storage_type_to_dtype_map",
            "_get_dtype_from_pickle_storage_type",
            "StorageType",
            "jittor_rebuild_var",
            "ArrayWrapper",
            "jittor_rebuild_direct",
            "_check_seekable",
            "_is_compressed_file",
            "_should_read_directly",
            "persistent_load_direct",
        }

        def reviewed(group):
            if group in (
                deploy_helpers,
                stub_fallbacks,
                tuple_helpers,
                acl_forward_helpers,
            ):
                return True
            if group in model_local_groups or group in acl_shared_helpers:
                return True
            paths = {path for path, _name in group}
            names = {name for _path, name in group}
            if (
                paths
                == {
                    "python/jittor/serialization/load_pytorch.py",
                    "python/jittor/serialization/load_pytorch_old.py",
                }
                and names <= legacy_loader_names
            ):
                return True
            if all(path.startswith("backends/acl/kernels/ops/") for path in paths):
                return len(group) > 10 and all(name.endswith("_cmd") for _path, name in group)
            return False

        #: A test-tree definition that repeats across files, by name, with the
        #: reason it is repeated rather than shared. One line each, because the
        #: point is that a reader can check the claim: scaffolding is repeated
        #: on purpose, and anything copied *out of the implementation* is not
        #: here. Enumerated 2026-09-21; a name that is not in this dict fails.
        reviewed_test_tree_names = {
            "Base": "compat tests: a per-file unittest base with its own asserts",
            "both_devices": "a two-line parametrisation over the device list",
            "_devices": "per-file CPU/CUDA test parametrisation using backend availability",
            "_check_loc": "per-file device assertion before an explicit host-value readback",
            "setUpModule": "the unittest module hook; seeding and guards are per-file",
            "pytest_addoption": "the pytest hook, once per conftest",
            "_cuda_available": "the capability probe, repeated per compat test file",
            "_device_count": "the same probe, asking for a count instead",
            "_device_array": "a device-value conversion helper for the CUDA tests",
            "_device_value": "the scalar half of the same helper",
            "_assert_acl_device": "an ACL device assertion, local to two ACL tests",
            "_fetch_acl": "an ACL handle helper, local to the same two",
            "_acl_supports_bfloat16": "an ACL SoC capability probe, local to each ACL test file",
            "_acl_supports_fp32_cube": "the matching cube-capability probe, same pattern",
            "_bfloat16_round": "a reference rounding helper for the dtype tests",
            "bfloat16_round": "its dtype-named alias in the same file",
            "_output_tensor": "a two-line tensor builder in the HF alias tests",
            "_function_body": "an AST helper, local to two structure tests",
            "_native_packages": "a package list builder in the compat structure tests",
            "_softmax": "a NumPy reference for the attention OpInfo definitions",
            "_softmax_np": "its alias where the reference shadows the op name",
            "adaptive_avg_ref": "a NumPy reference for the pooling OpInfo definitions",
            "conv2d_ref": "a NumPy reference for the convolution OpInfo definitions",
            "conv_transpose2d_ref": "the transposed convolution reference",
            "pool2d_ref": "the pooling reference beside it",
            "matmul": "the sample model repeated in the three example-derived tests",
            "Linear": "the same sample model's layer",
            "Model": "the same sample model's container",
            "MnistNet": "the small MNIST model repeated in three test files",
            "check_equal": "relative-error helpers, two lines, per test file",
            "check_share": "a storage-sharing assertion in the fp16/bf16 pair",
            "gen_data": "an input builder repeated across the op tests",
            "transpose0231": "permutation indices in the fp16/bf16 pair",
            "transpose0231_2": "the second of that pair's permutations",
            "_oracle_env": "the real-PyTorch oracle's environment minus the shim, per oracle test",
            "device": "a cpu/cuda parametrised fixture with the capability guard",
            "rng_device": "a device fixture shared with public state-contract tests",
            "complex_device": "the same fixture, named for the complex dtype tests",
            "scalar_device": "the same fixture, named for the scalar-contract tests",
            "scalar_promotion_device": "the same fixture, named for the promotion tests",
            "_check_loc": "a two-line device-location assertion in the compat regression tests",
            "_devices": "a cpu/cuda device-list helper repeated across the per-file regression suites",
        }

        def in_test_tree(group):
            return any("tests" in Path(relative).parts for relative, _name in group)

        shipped_groups = [group for group in duplicate_groups if not in_test_tree(group)]
        test_groups = [group for group in duplicate_groups if in_test_tree(group)]

        # Shipped code: reviewed by exact group, because a new pair of files
        # holding a copied kernel is not covered by having reviewed the old pair.
        unreviewed_shipped = sorted(
            (sorted(group) for group in shipped_groups if not reviewed(group)),
            key=repr,
        )
        self.assertEqual(
            unreviewed_shipped,
            [],
            "shipped-code duplicates with no reviewed answer: %r" % (unreviewed_shipped,),
        )

        # Test tree: reviewed by name, with the reason above. The kind is named
        # in the message so that the next failure says which tree changed.
        unreviewed_test_names = sorted(
            {
                name
                for group in test_groups
                for _path, name in group
                if name not in reviewed_test_tree_names
            }
        )
        self.assertEqual(
            unreviewed_test_names,
            [],
            "test-tree definitions repeated across files with no reviewed reason: %r"
            % (unreviewed_test_names,),
        )

    def test_legacy_fsdp2_path_names_are_absent_everywhere(self):
        forbidden_names = {
            "jittor_fsdp2",
            "torch_fsdp2_compat.py",
            "torch_fsdp2_compat",
        }
        found = []
        for path in self.repo_root.rglob("*"):
            if ".git" in path.parts:
                continue
            if path.name in forbidden_names:
                found.append(path.relative_to(self.repo_root).as_posix())
        self.assertEqual(found, [])

    def test_active_python_imports_use_canonical_runtime_modules(self):
        retired_modules = (
            "jittor._misc",
            "jittor._nn",
            "jittor._pool",
            "jittor._torch_compat",
            "jittor._torch_fsdp2",
            "jittor.depthwise_conv",
            "jittor.monkeypatch_ops",
            "jittor.torch_compat",
            "jittor.torch_fsdp2_compat",
            "jittor.torch_shim",
            "jittor.triton_shim",
            "jittor_fsdp2",
        )
        intentional_compatibility_imports = [
            (
                "compat/tests/torch/test_torch_shim_aliases.py",
                "jittor.torch_shim.flashattn_jittor",
            ),
            (
                "compat/tests/torch/test_torch_shim_aliases.py",
                "jittor.triton_shim",
            ),
            (
                "tests/structure/nn/test_nn_structure.py",
                "jittor.depthwise_conv",
            ),
            (
                "compat/tests/structure/test_torch_compat_structure.py",
                "jittor.torch_compat",
            ),
            (
                "compat/tests/structure/test_torch_compat_structure.py",
                "jittor.torch_compat",
            ),
            (
                "compat/tests/structure/test_torch_fsdp2_structure.py",
                "jittor.torch_fsdp2_compat",
            ),
            (
                "compat/tests/structure/test_torch_fsdp2_structure.py",
                "jittor.torch_fsdp2_compat.api",
            ),
            (
                "compat/tests/structure/test_triton_structure.py",
                "jittor.triton_shim",
            ),
            (
                "compat/tests/structure/test_triton_structure.py",
                "jittor.triton_shim.*",
            ),
        ]
        roots = (
            "docs",
            "examples",
            "python",
            "compat",
            "tests",
            "tools",
        )
        paths = [self.repo_root / "noxfile.py", self.repo_root / "setup.py"]
        for root in roots:
            paths.extend((self.repo_root / root).rglob("*.py"))

        found = []
        for path in sorted(paths):
            relative = path.relative_to(self.repo_root).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
            for node in ast.walk(tree):
                imported: List[str] = []
                if isinstance(node, ast.Import):
                    imported.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.append(node.module)
                    imported.extend(node.module + "." + alias.name for alias in node.names)
                elif isinstance(node, ast.Call) and node.args:
                    is_import_module = (
                        isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
                    ) or (isinstance(node.func, ast.Name) and node.func.id == "import_module")
                    is_builtin_import = (
                        isinstance(node.func, ast.Name) and node.func.id == "__import__"
                    )
                    argument = node.args[0]
                    # ``ast.Str``/``.s``: removed in Python 3.12.
                    if (
                        (is_import_module or is_builtin_import)
                        and isinstance(argument, ast.Constant)
                        and isinstance(argument.value, str)
                    ):
                        imported.append(argument.value)
                    elif (
                        (is_import_module or is_builtin_import)
                        and isinstance(argument, ast.BinOp)
                        and isinstance(argument.op, ast.Add)
                        and isinstance(argument.left, ast.Constant)
                        and isinstance(argument.left.value, str)
                    ):
                        imported.append(argument.left.value + "*")
                for module in imported:
                    if any(
                        module == retired or module.startswith(retired + ".")
                        for retired in retired_modules
                    ):
                        found.append((relative, module))

        # A subset, not an exact match: removing one of these compatibility
        # imports is progress and must not turn the gate red. Adding a new import
        # of a retired module still fails, which is the rule being enforced.
        unexpected = sorted(set(found) - set(intentional_compatibility_imports))
        self.assertEqual(unexpected, [])

    def test_documentation_governance_checker(self):
        checker = self.repo_root / "tools" / "docs" / "check_governance.py"
        result = run_python_child([checker], cwd=self.repo_root, merge_stderr=True)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_development_trees_are_not_import_packages(self):
        initializers: List[Path] = []
        for relative in ("examples", "tools"):
            initializers.extend((self.repo_root / relative).rglob("__init__.py"))
        self.assertEqual(initializers, [])

    def test_shell_tools_are_executable_and_parse(self):
        scripts = sorted((self.repo_root / "tools").rglob("*.sh"))
        scripts.append(self.repo_root / "tools" / "distributed" / "tmpi")
        self.assertTrue(scripts)
        for path in scripts:
            with self.subTest(path=path.relative_to(self.repo_root).as_posix()):
                self.assertTrue(os.access(str(path), os.X_OK))
                result = subprocess.run(
                    ["bash", "-n", str(path)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout)

    def test_example_and_release_tool_imports_are_side_effect_free(self):
        probe = r"""
import importlib.util
from pathlib import Path
import sys

path = Path(sys.argv[1]).resolve()
work = Path.cwd()
before = sorted(item.relative_to(work).as_posix() for item in work.rglob('*'))
spec = importlib.util.spec_from_file_location('stage6_import_probe', str(path))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
after = sorted(item.relative_to(work).as_posix() for item in work.rglob('*'))
assert before == after, (before, after)
assert callable(module.main)
for forbidden in ('jittor', 'PIL', 'pywebio'):
    assert forbidden not in sys.modules, forbidden
"""
        targets = (
            self.repo_root / "examples" / "gan" / "simple_cgan.py",
            self.repo_root / "tools" / "release" / "pack_offline.py",
        )
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary) / "home"
            work = Path(temporary) / "work"
            home.mkdir()
            work.mkdir()
            env = os.environ.copy()
            env.update(
                {
                    "HOME": str(home),
                    "JITTOR_HOME": str(Path(temporary) / "jittor-home"),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONNOUSERSITE": "1",
                }
            )
            for target in targets:
                with self.subTest(path=target.relative_to(self.repo_root).as_posix()):
                    result = run_python_child(
                        ["-c", probe, str(target)],
                        cwd=work,
                        env=env,
                        inherit=False,
                        merge_stderr=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout)

    def test_pack_offline_dry_run_writes_nothing(self):
        script = self.repo_root / "tools" / "release" / "pack_offline.py"
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            result = run_python_child(
                [script, "--dry-run", "--output-dir", str(output)],
                cwd=temporary,
                env=env,
                inherit=False,
                merge_stderr=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertFalse(output.exists(), result.stdout)

    def test_vcompiler_retirement_is_documented(self):
        release_note = self.repo_root / "docs" / "project" / "releases" / "2.0.md"
        source = release_note.read_text(encoding="utf-8")
        self.assertIn("jittor.vcompiler", source)
        # The release note is written in Chinese; "破坏性变更" is the heading it
        # files this under. The point of the check is that the removal is
        # announced as breaking rather than buried in a change list, and that
        # is what the heading says -- the English word never was.
        self.assertIn("破坏性变更", source)
        self.assertIn("compile_custom_op", source)


if __name__ == "__main__":
    unittest.main()
