import importlib.machinery
import json
import os
import shutil
import pathlib
import sys
import tempfile
import textwrap
import types
import unittest
from unittest import mock

from _helpers.child_process import run_python_child


def _runtime_root(name):
    from jittor._runtime.state import RuntimeContext, RuntimeState
    root = types.ModuleType(name)
    root.runtime = RuntimeState(RuntimeContext(types.SimpleNamespace()))
    return root


_CACHE_ROOT = pathlib.Path(
    os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")
).expanduser()
_TEST_STATE_ROOT = pathlib.Path(
    os.environ.get(
        "JITTOR_TEST_STATE_ROOT",
        _CACHE_ROOT / "jittor" / "tests",
    )
).expanduser() / "test_torch_bootstrap"


def setUpModule():
    _TEST_STATE_ROOT.mkdir(parents=True, exist_ok=True)


class TestTorchBootstrap(unittest.TestCase):
    def test_jittor_utils_import_does_not_publish_detected_compiler(self):
        """Compiler discovery is local configuration, not an env mutation."""
        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory:
            script = textwrap.dedent(
                """
                import os
                before = os.environ.get("cc_path")
                import jittor_utils
                assert before == "g++", before
                assert os.environ.get("cc_path") == before
                assert jittor_utils.cc_path
                """
            )
            result = run_python_child(
                ["-c", script],
                env={
                    "HOME": directory,
                    "JITTOR_HOME": directory,
                    "cc_path": "g++",
                },
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_preflight_math_policy_does_not_change_core_build_flags(self):
        from jittor.compat.shim import preflight

        runtime_flags = types.SimpleNamespace(
            nvcc_flags=" -lineinfo --use_fast_math "
        )
        root = types.SimpleNamespace(
            flags=runtime_flags,
            compiler=types.SimpleNamespace(flags=runtime_flags)
        )
        with mock.patch.dict(
            os.environ,
            {
                "JT_BACKEND": "cpu",
                "JT_BUILD_NVCC_FLAGS": "-lineinfo",
                "nvcc_flags": "-lineinfo",
                "JITTOR_TORCH_KEEP_FAST_MATH": "",
            },
            clear=True,
        ):
            preflight.configure_torch_math_flags(root)
            environment_flags = os.environ["JT_BUILD_NVCC_FLAGS"]
            self.assertEqual(os.environ["JT_CUDA_KERNEL_MATH"], "strict")
            self.assertEqual(os.environ["nvcc_flags"], "-lineinfo")

        self.assertEqual(environment_flags, "-lineinfo")
        self.assertEqual(runtime_flags.cuda_kernel_math, "strict")
        self.assertEqual(runtime_flags.nvcc_flags, " -lineinfo --use_fast_math ")

    def test_preflight_respects_installed_cuda13_and_cuda12_wheel_stacks(self):
        from jittor.compat.shim import preflight

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory:
            root = pathlib.Path(directory)
            fake_home = root / "home"
            jtcuda = fake_home / ".cache" / "jittor" / "jtcuda" / "cuda12.2_cudnn8_linux"
            (jtcuda / "bin").mkdir(parents=True)
            (jtcuda / "bin" / "nvcc").write_text("#!/bin/sh\n", encoding="utf-8")

            # Complete CUDA 13 wheel layout must not be overridden by cached jtcuda 12.2.
            sp13 = root / "sp13"
            (sp13 / "nvidia" / "cu13" / "bin").mkdir(parents=True)
            (sp13 / "nvidia" / "cu13" / "bin" / "nvcc").write_text("#!/bin/sh\n", encoding="utf-8")
            (sp13 / "nvidia" / "cu13" / "include" / "cccl").mkdir(parents=True)
            (sp13 / "nvidia" / "cu13" / "include" / "cuda_runtime.h").write_text("", encoding="utf-8")
            (sp13 / "nvidia" / "cu13" / "nvvm").mkdir(parents=True)
            env13 = {"HOME": os.fspath(fake_home)}
            with mock.patch.object(sys, "path", [os.fspath(sp13)]):
                self.assertIsNone(preflight._configure_cuda(env13, os.fspath(fake_home)))
            self.assertNotIn("JT_BUILD_NVCC_PATH", env13)
            self.assertNotIn("CUDA_HOME", env13)

            # Complete CUDA 12 wheel layout must also be preserved.
            sp12 = root / "sp12"
            (sp12 / "nvidia" / "cuda_nvcc" / "bin").mkdir(parents=True)
            (sp12 / "nvidia" / "cuda_nvcc" / "bin" / "nvcc").write_text("#!/bin/sh\n", encoding="utf-8")
            (sp12 / "nvidia" / "cuda_runtime" / "include").mkdir(parents=True)
            (sp12 / "nvidia" / "cuda_runtime" / "include" / "cuda_runtime.h").write_text("", encoding="utf-8")
            env12 = {"HOME": os.fspath(fake_home)}
            with mock.patch.object(sys, "path", [os.fspath(sp12)]):
                self.assertIsNone(preflight._configure_cuda(env12, os.fspath(fake_home)))
            self.assertNotIn("JT_BUILD_NVCC_PATH", env12)

            # Without a usable CUDA wheel stack, fallback to cached jtcuda still works.
            sp_empty = root / "sp_empty"
            sp_empty.mkdir()
            env_fb = {"HOME": os.fspath(fake_home)}
            with mock.patch.object(sys, "path", [os.fspath(sp_empty)]):
                chosen = preflight._configure_cuda(env_fb, os.fspath(fake_home))
            self.assertEqual(chosen, jtcuda)
            self.assertEqual(env_fb["JT_BUILD_NVCC_PATH"], os.fspath(jtcuda / "bin" / "nvcc"))

    def test_preflight_does_not_pass_cuda_math_flags_to_acl(self):
        from jittor.compat.shim import preflight

        runtime_flags = types.SimpleNamespace(
            nvcc_flags=" -lineinfo --fmad=false --prec-div=true --prec-sqrt=true "
        )
        root = types.SimpleNamespace(
            flags=runtime_flags,
            compiler=types.SimpleNamespace(has_acl=True, flags=runtime_flags)
        )
        with mock.patch.dict(
            os.environ,
            {
                "JT_BACKEND": "acl",
                "ASCEND_TOOLKIT_HOME": "/opt/ascend/toolkit",
                "JT_BUILD_NVCC_FLAGS": (
                    "-lineinfo --fmad=false --prec-div=true --prec-sqrt=true"
                ),
                "nvcc_flags": "-legacy-only --fmad=false",
                "JITTOR_TORCH_KEEP_FAST_MATH": "",
            },
            clear=True,
        ):
            preflight.configure_torch_math_flags(root)
            environment_flags = os.environ["JT_BUILD_NVCC_FLAGS"]
            self.assertEqual(os.environ["nvcc_flags"], "-legacy-only --fmad=false")

        for value in (environment_flags,):
            self.assertIn("-lineinfo", value)
            self.assertNotIn("-legacy-only", value)
            self.assertNotIn("--fmad=false", value)
            self.assertNotIn("--prec-div=true", value)
            self.assertNotIn("--prec-sqrt=true", value)
        self.assertEqual(runtime_flags.cuda_kernel_math, "backend")
        self.assertIn("--fmad=false", runtime_flags.nvcc_flags)

    def test_preflight_detects_acl_before_jittor_import(self):
        from jittor.compat.shim import preflight

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory:
            environment = {
                "HOME": directory,
                "JT_BACKEND": "acl",
                "ASCEND_TOOLKIT_HOME": "/opt/ascend/toolkit",
                "JT_BUILD_NVCC_FLAGS": (
                    "-lineinfo --fmad=false --prec-div=true --prec-sqrt=true"
                ),
                "nvcc_flags": "-legacy-only --fmad=false",
            }
            preflight.prepare_import_environment(
                argv=[sys.argv[0]],
                environ=environment,
                project_root=directory,
                runtime_root=os.path.join(directory, "runtime"),
                force=True,
                configure_cuda=False,
            )

        self.assertIn("-lineinfo", environment["JT_BUILD_NVCC_FLAGS"])
        self.assertNotIn("--fmad=false", environment["JT_BUILD_NVCC_FLAGS"])
        self.assertNotIn("--prec-div=true", environment["JT_BUILD_NVCC_FLAGS"])
        self.assertNotIn("--prec-sqrt=true", environment["JT_BUILD_NVCC_FLAGS"])
        self.assertNotIn("-legacy-only", environment["JT_BUILD_NVCC_FLAGS"])
        self.assertEqual(environment["nvcc_flags"], "-legacy-only --fmad=false")
        self.assertEqual(environment["JT_CUDA_KERNEL_MATH"], "backend")

    def test_preflight_leaves_onednn_enabled(self):
        """The shim must not switch off Jittor's CPU BLAS/convolution backend.

        ``use_mkl=0`` removes the ``mkl_conv`` and ``mkl_matmul`` relays, so every
        CPU convolution and matmul falls back to the generic reindex kernel. On
        this repository's measurements that cost roughly 100x on convolution and
        20x on matmul, which makes CPU inference under ``import torch`` unusable.
        """
        from jittor.compat.shim import preflight

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory:
            environment = {
                "HOME": directory,
                "JITTOR_TORCH_SHIM": "1",
                "JITTOR_TORCH_PROJECT_ROOT": directory,
                "JITTOR_TORCH_RUNTIME_ROOT": os.path.join(directory, "runtime"),
            }
            result = preflight.prepare_import_environment(
                argv=[sys.argv[0]],
                environ=environment,
                force=True,
                configure_cuda=False,
            )
            self.assertTrue(result.active)
            self.assertNotIn(
                "use_mkl",
                environment,
                "the shim preflight must leave oneDNN selection to Jittor",
            )

    def test_preflight_publishes_cuda_driver_library_paths(self):
        from jittor.compat.shim import preflight

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            root = pathlib.Path(directory)
            source = root / "driver" / "libcuda.so.1"
            source.parent.mkdir()
            source.touch()
            runtime = root / "runtime"
            environ = {
                "LD_LIBRARY_PATH": "/existing/runtime",
                "LIBRARY_PATH": "/existing/link",
            }
            with mock.patch.object(
                preflight,
                "_DRIVER_LIBRARY_CANDIDATES",
                (os.fspath(source),),
            ):
                preflight.configure_runtime_driver_lib(runtime, environ)

            lib_dir = runtime / "lib"
            self.assertEqual((lib_dir / "libcuda.so").resolve(), source.resolve())
            self.assertEqual(
                environ["LD_LIBRARY_PATH"].split(os.pathsep)[0],
                os.fspath(lib_dir),
            )
            self.assertEqual(
                environ["LIBRARY_PATH"].split(os.pathsep)[0],
                os.fspath(lib_dir),
            )
            self.assertEqual(environ["TRITON_LIBCUDA_PATH"], os.fspath(lib_dir))

            explicit = {"TRITON_LIBCUDA_PATH": os.fspath(source.parent)}
            with mock.patch.object(
                preflight,
                "_DRIVER_LIBRARY_CANDIDATES",
                (os.fspath(source),),
            ):
                preflight.configure_runtime_driver_lib(root / "runtime-2", explicit)
            self.assertEqual(
                explicit["TRITON_LIBCUDA_PATH"], os.fspath(source.parent)
            )

    def test_control_strict_and_nonstrict_bootstrap_failures(self):
        from jittor.compat.shim import control

        for strict in (False, True):
            with self.subTest(strict=strict):
                root = _runtime_root("_stage7_control_%s" % int(strict))
                logger = mock.Mock()
                root.compiler = types.SimpleNamespace(LOG=logger)
                original_torch = sys.modules.get("torch")
                with mock.patch.dict(sys.modules, {}, clear=False), mock.patch(
                    "jittor.compat.shim.runtime._activate_once",
                    side_effect=ValueError("bootstrap failed"),
                ), mock.patch(
                    "jittor.compat.integrations.apply_external_runtime_patches",
                    return_value={"pass": 1},
                ) as integrations:
                    if strict:
                        with self.assertRaisesRegex(
                            RuntimeError, "torch shim bootstrap failed"
                        ) as raised:
                            control.enable_runtime(root, strict=True)
                        self.assertIsInstance(raised.exception.__cause__, ValueError)
                        integrations.assert_not_called()
                    else:
                        self.assertIsNone(control.enable_runtime(root, strict=False))
                        self.assertFalse(root.runtime.service_state("jittor.torch.activation")["installed"])
                        self.assertIsNone(
                            root.runtime.service_state("jittor.torch.activation")["external_patches"]
                        )
                        logger.w.assert_called_once()
                        integrations.assert_not_called()
                        self.assertIs(sys.modules.get("torch"), original_torch)

    def test_control_never_swallows_required_install_step_failure(self):
        from jittor.compat.shim import control
        from jittor.compat.torch.context import InstallStepError

        root = _runtime_root("_stage7_required_control")
        root.compiler = types.SimpleNamespace(LOG=mock.Mock())
        failure = InstallStepError(
            "distributed.required", RuntimeError("missing graph")
        )
        with mock.patch.dict(sys.modules, {}, clear=False), mock.patch(
            "jittor.compat.shim.runtime._activate_once", side_effect=failure
        ), mock.patch(
            "jittor.compat.integrations.apply_external_runtime_patches"
        ) as integrations:
            with self.assertRaisesRegex(
                InstallStepError, "distributed.required"
            ):
                control.enable_runtime(root, strict=False)
        integrations.assert_not_called()
        self.assertFalse(root.runtime.service_state("jittor.torch.activation")["installed"])

    def test_repeated_control_enable_reapplies_integrations(self):
        from jittor.compat.shim import control

        root = _runtime_root("_stage7_repeated_control")
        root.compiler = types.SimpleNamespace(LOG=mock.Mock())
        reports = ({"pass": 1}, {"pass": 2})

        def enable_success(**_kwargs):
            from jittor.compat.torch.context import InstallContext

            context = InstallContext.for_module(root)
            context.registry.publish("torch", root)
            context.mark_complete()
            first_report = integrations()
            runtime_result = {
                "runtime_root": "/runtime",
                "integrations": first_report,
                "module_patches": first_report.get("module_patches"),
                "external_backends": first_report.get("external_backends"),
            }
            return runtime_result

        with mock.patch.dict(sys.modules, {}, clear=False), mock.patch(
            "jittor.compat.shim.runtime._activate_once", side_effect=enable_success
        ) as runtime_enable, mock.patch(
            "jittor.compat.integrations.apply_external_runtime_patches",
            side_effect=reports,
        ) as integrations:
            for name in tuple(sys.modules):
                if name == "torch" or name.startswith("torch."):
                    sys.modules.pop(name, None)
            runtime_result = control.enable_runtime(root, strict=False)
            self.assertIs(
                control.enable_runtime(root, strict=False), runtime_result
            )

        runtime_enable.assert_called_once()
        self.assertEqual(integrations.call_count, 1)
        self.assertEqual(
            root.runtime.service_state("jittor.torch.activation")["external_patches"], reports[0]
        )
        self.assertEqual(runtime_result["integrations"], reports[0])

    def test_repeated_control_enable_rejects_changed_torch_graph(self):
        from jittor.compat.shim import control
        from jittor.compat.torch.context import InstallContext, ModuleRegistry

        for graph in (
            "orphan-child",
            "foreign-root",
            "owned-root-foreign-child",
            "owned-root-foreign-parent-binding",
        ):
            with self.subTest(graph=graph), mock.patch.dict(
                sys.modules, {}, clear=False
            ):
                root = _runtime_root(
                    "_stage7_changed_control_%s" % graph.replace("-", "_")
                )
                root.compiler = types.SimpleNamespace(LOG=mock.Mock())
                root.runtime.service_state("jittor.torch.activation", factory=dict).update({
                    "installed": True,
                    "result": {"runtime_root": "/runtime"},
                    "external_patches": {"pass": 1},
                })
                for name in tuple(sys.modules):
                    if name == "torch" or name.startswith("torch."):
                        sys.modules.pop(name, None)
                child = types.ModuleType("torch.nn")
                if graph == "foreign-root":
                    sys.modules["torch"] = types.ModuleType("torch")
                    sys.modules["torch.nn"] = child
                elif graph.startswith("owned-root"):
                    registry = ModuleRegistry(root)
                    context = InstallContext(root, registry)
                    root._torch_compat_install_context = context
                    registry.publish("torch", root)
                    registry.publish("torch.nn", child)
                    foreign_child = types.ModuleType("torch.nn")
                    if graph.endswith("foreign-child"):
                        sys.modules["torch.nn"] = foreign_child
                    else:
                        root.nn = foreign_child
                else:
                    sys.modules["torch.nn"] = child
                before = {
                    name: sys.modules[name]
                    for name in ("torch", "torch.nn")
                    if name in sys.modules
                }
                parent_before = getattr(root, "nn", None)
                with mock.patch(
                    "jittor.compat.integrations.apply_external_runtime_patches"
                ) as integrations:
                    with self.assertRaisesRegex(RuntimeError, "changed Torch"):
                        control.enable_runtime(root, strict=False)
                integrations.assert_not_called()
                self.assertEqual(
                    {
                        name: sys.modules[name]
                        for name in ("torch", "torch.nn")
                        if name in sys.modules
                    },
                    before,
                )
                self.assertIs(getattr(root, "nn", None), parent_before)

    def test_control_failure_preserves_empty_or_real_torch_graph_for_retry(self):
        from jittor.compat.shim import control

        for real_loaded in (False, True):
            with self.subTest(real_loaded=real_loaded), mock.patch.dict(
                sys.modules, {}, clear=False
            ):
                sys.modules.pop("torch", None)
                sys.modules.pop("torch.nn", None)
                expected = {}
                if real_loaded:
                    real = types.ModuleType("torch")
                    child = types.ModuleType("torch.nn")
                    real.nn = child
                    sys.modules["torch"] = real
                    sys.modules["torch.nn"] = child
                    expected = {"torch": real, "torch.nn": child}
                root = _runtime_root(
                    "_stage7_retry_control_%s" % int(real_loaded)
                )
                root.compiler = types.SimpleNamespace(LOG=mock.Mock())
                with mock.patch(
                    "jittor.compat.shim.runtime._activate_once",
                    side_effect=OSError("deploy failed"),
                ), mock.patch(
                    "jittor.compat.integrations.apply_external_runtime_patches"
                ) as integrations:
                    self.assertIsNone(
                        control.enable_runtime(root, strict=False)
                    )
                integrations.assert_not_called()
                self.assertFalse(root.runtime.service_state("jittor.torch.activation")["installed"])
                self.assertIsNone(root.runtime.service_state("jittor.torch.activation")["result"])
                actual = {
                    name: sys.modules[name]
                    for name in ("torch", "torch.nn")
                    if name in sys.modules
                }
                self.assertEqual(actual, expected)

    def test_runtime_rejects_foreign_torch_graph_before_preflight(self):
        from jittor.compat.shim import runtime

        for orphan_only in (False, True):
            with self.subTest(orphan_only=orphan_only), mock.patch.dict(
                sys.modules, {}, clear=False
            ):
                sys.modules.pop("torch", None)
                sys.modules.pop("torch.nn", None)
                real = types.ModuleType("torch")
                child = types.ModuleType("torch.nn")
                if not orphan_only:
                    sys.modules["torch"] = real
                sys.modules["torch.nn"] = child
                before = {
                    name: sys.modules[name]
                    for name in ("torch", "torch.nn")
                    if name in sys.modules
                }
                with mock.patch.object(
                    runtime, "prepare_import_environment"
                ) as prepare:
                    with self.assertRaisesRegex(
                        RuntimeError, "Torch module graph"
                    ):
                        runtime.enable()
                prepare.assert_not_called()
                self.assertEqual(
                    {
                        name: sys.modules[name]
                        for name in ("torch", "torch.nn")
                        if name in sys.modules
                    },
                    before,
                )

    def test_control_delegates_to_explicit_activation(self):
        from jittor.compat.shim import control

        root = _runtime_root("_stage7_flags_control")
        with mock.patch(
            "jittor.compat.shim.runtime._activate_once", return_value={"active": True}
        ) as activate:
            result = control.enable_runtime(root, strict=True)
        self.assertEqual(result, {"active": True})
        self.assertIs(activate.call_args.kwargs["_root_module"], root)
        self.assertTrue(activate.call_args.kwargs["strict"])

    def test_activation_has_one_public_callable_and_a_query(self):
        from jittor.compat import shim
        from jittor.compat.shim import bootstrap, runtime

        self.assertIs(shim.activate, shim.enable)
        self.assertIs(bootstrap.activate, shim.activate)
        self.assertIs(runtime.enable, runtime.activate)
        status = shim.activation_status()
        self.assertIsInstance(status.active, bool)
        self.assertIn(status.phase, ("inactive", "activating", "active", "failed"))

    def test_activation_runs_once_and_status_is_queryable(self):
        from jittor.compat.shim import runtime

        root = _runtime_root("_stage7_single_activation")
        expected = {"runtime_root": "/runtime", "integrations": {"ok": True}}
        with mock.patch.object(
            runtime, "_activate_once", return_value=expected
        ) as activate_once, mock.patch.object(
            runtime, "torch_namespace_owned", return_value=True
        ):
            self.assertIs(runtime.activate(_root_module=root), expected)
            self.assertIs(runtime.activate(_root_module=root), expected)
        activate_once.assert_called_once()
        self.assertNotIn("independent_namespace", activate_once.call_args.kwargs)
        status = runtime.activation_status(root)
        self.assertTrue(status.active)
        self.assertEqual(status.phase, "active")
        self.assertIs(status.result, expected)
        self.assertNotIn("_torch_shim_runtime_state", vars(root))

    def test_activation_rollback_conflict_releases_lock_and_marks_failure(self):
        from jittor.compat.shim import runtime
        from jittor.compat.transaction import TransactionConflict
        from _helpers.install_lock import install_lock_is_free
        root = _runtime_root("_activation_conflict")
        target = types.SimpleNamespace(value="before")

        def fail(**kwargs):
            kwargs["_transaction"].mutate_attr(target, "value", "owned")
            target.value = "external"
            raise RuntimeError("activation failed")

        with mock.patch.object(runtime, "_activate_once", side_effect=fail):
            with self.assertRaises(TransactionConflict):
                runtime.activate(_root_module=root)
        self.assertEqual(target.value, "external")
        self.assertEqual(runtime.activation_status(root).phase, "failed")
        self.assertTrue(install_lock_is_free())

    def test_concurrent_activation_waits_and_reuses_the_result(self):
        import threading
        from jittor.compat.shim import runtime
        root = _runtime_root("_concurrent_activation")
        entered, release = threading.Event(), threading.Event()
        results, failures = [], []
        expected = {"active": True}

        def once(**kwargs):
            entered.set()
            assert release.wait(3)
            return expected

        def run():
            try:
                results.append(runtime.activate(_root_module=root))
            except BaseException as error:
                failures.append(error)

        with mock.patch.object(runtime, "_activate_once", side_effect=once) as invoke, \
                mock.patch.object(runtime, "torch_namespace_owned", return_value=True):
            first = threading.Thread(target=run)
            second = threading.Thread(target=run)
            first.start()
            try:
                self.assertTrue(entered.wait(3))
                second.start()
            finally:
                release.set()
                first.join(5)
                if second.ident is not None:
                    second.join(5)
            self.assertFalse(first.is_alive() or second.is_alive())
            invoke.assert_called_once()
        self.assertEqual(failures, [])
        self.assertEqual(len(results), 2)
        self.assertTrue(all(result is expected for result in results))

    def test_activation_rejects_switching_from_native_to_independent_namespace(self):
        from jittor.compat.shim import runtime

        root = _runtime_root("_stage7_namespace_mode_native")
        with mock.patch.object(runtime, "_activate_once") as activate_once, \
                mock.patch.object(runtime, "torch_namespace_owned", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "legacy.*removed"):
                runtime.activate(_root_module=root, independent_namespace=False)
            activate_once.assert_not_called()
            self.assertEqual(runtime.activation_status(root).phase, "inactive")

    def test_activation_rejects_switching_from_independent_to_native_namespace(self):
        from jittor.compat.shim import runtime

        root = _runtime_root("_stage7_namespace_mode_independent")
        expected = {"torch": object()}
        with mock.patch.object(runtime, "_activate_once", return_value=expected), \
                mock.patch.object(runtime, "torch_namespace_owned", return_value=True):
            self.assertIs(
                runtime.activate(_root_module=root, independent_namespace=True),
                expected,
            )
            with self.assertRaisesRegex(RuntimeError, "legacy.*removed"):
                runtime.activate(_root_module=root, independent_namespace=False)

    def test_activation_selects_explicit_requires_grad_policy(self):
        from jittor.compat.shim import runtime

        policy = object()
        autograd = types.SimpleNamespace(
            EXPLICIT_REQUIRES_GRAD=policy,
            set_policy=mock.Mock(),
        )
        root = types.SimpleNamespace(autograd=autograd)
        with mock.patch.object(
            runtime, "torch_namespace_claimable", return_value=True
        ), mock.patch.object(
            runtime, "configure_torch_math_flags"
        ), mock.patch(
            "jittor.compat.torch.install"
        ), mock.patch.dict(
            sys.modules, {"jittor": root, "torch": root}, clear=False
        ), mock.patch.dict(os.environ, {}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "legacy.*removed"):
                runtime.activate(_root_module=root, independent_namespace=False)
        autograd.set_policy.assert_not_called()

    def test_composition_can_publish_an_independent_torch_namespace(self):
        from jittor.compat.shim import runtime
        from jittor.compat.torch.namespace import TorchNamespace

        root = _runtime_root("_stage7_independent_namespace")
        root.autograd = types.SimpleNamespace(
            EXPLICIT_REQUIRES_GRAD=object(), set_policy=mock.Mock()
        )
        root._torch_compat_install_context = types.SimpleNamespace(
            registry=types.SimpleNamespace(_published={})
        )
        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory, \
                mock.patch.object(runtime, "torch_namespace_claimable", return_value=True), \
                mock.patch.object(runtime, "configure_torch_math_flags"), \
                mock.patch.object(runtime, "jittor_python_root", return_value=directory), \
                mock.patch("jittor.compat.torch.install") as install, \
                mock.patch.dict(sys.modules, {"jittor": root, "torch": root}, clear=False), \
                mock.patch.dict(os.environ, {}, clear=False):
            def install_target(target, **kwargs):
                target._torch_compat_install_context = types.SimpleNamespace(
                    registry=types.SimpleNamespace(_published={})
                )
                return target
            install.side_effect = install_target
            result = runtime._activate_once(
                _root_module=root,
                _preflight_result=types.SimpleNamespace(
                    active=True, runtime_root=os.path.join(directory, "runtime")),
                _composition=True,
            )

            assert isinstance(result["torch"], TorchNamespace)
            assert result["torch"] is sys.modules["torch"]
            assert result["torch"].owner is root
            install.assert_called_once()
            assert install.call_args[0][0] is result["torch"]
            assert vars(result["torch"])["_torch_compat_install_context"] is not root._torch_compat_install_context

    def test_activation_failure_rolls_back_outer_path_and_module_mutations(self):
        from jittor.compat.shim import runtime
        from jittor.compat.transaction import ActivationTransaction

        root = _runtime_root("_activation_failure")
        paths = []
        modules = {}

        def fail(**kwargs):
            transaction = kwargs["_transaction"]
            transaction.mutate_path(paths, "owned-path")
            transaction.publish_module(modules, "torch", root)
            raise RuntimeError("injected activation failure")

        with mock.patch.object(runtime, "_activate_once", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "injected activation failure"):
                runtime.activate(_root_module=root)

        self.assertEqual(paths, [])
        self.assertEqual(modules, {})
        self.assertEqual(runtime.activation_status(root).phase, "failed")
        acquired = ActivationTransaction._lock.acquire(blocking=False)
        self.assertTrue(acquired)
        if acquired:
            ActivationTransaction._lock.release()

    def test_compat_composition_keeps_native_flags_object(self):
        from jittor.compat import runtime

        root = _runtime_root("_stage7_native_flags")
        core_flags = types.SimpleNamespace(use_cuda=0)
        root.flags = core_flags
        with mock.patch("jittor.compat._aliases.install_aliases", return_value={}), \
                mock.patch("jittor.compat._aliases.publish_loaded_aliases"), \
                mock.patch("jittor.compat.runtime.torch_compat_requested", return_value=False), \
                mock.patch.dict(sys.modules, {}, clear=False):
            runtime.compose(root, core_flags, preflight=None)
        self.assertIs(root.flags, core_flags)

    def test_preload_publishes_core_library_directory(self):
        from jittor.compat.shim import build

        # Name the stand-ins with this interpreter's own extension suffix: the
        # preloader refuses any other ABI, because loading a core built for a
        # different Python gives the process two copies of the runtime and a
        # double free at exit.
        suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            cores = {}
            for name in ("jit_utils_core", "jittor_core"):
                shared_object = os.path.join(directory, name + suffix)
                pathlib.Path(shared_object).touch()
                cores[name] = shared_object

            def fake_glob(pattern, recursive=False):
                for name, path in cores.items():
                    if name in pattern:
                        return [path]
                return []

            # Discovery only runs when the core is not already imported: the
            # loaded one wins, because a second build of the same core gives the
            # process two copies of the runtime's static state.
            with mock.patch.dict(
                sys.modules, {"jit_utils_core": None, "jittor_core": None}
            ), mock.patch.object(
                build.glob, "glob", side_effect=fake_glob
            ), mock.patch.object(
                build.ctypes, "CDLL", return_value=object()
            ), mock.patch.dict(
                os.environ, {"LD_LIBRARY_PATH": ""}, clear=False
            ):
                del sys.modules["jit_utils_core"], sys.modules["jittor_core"]
                loaded = build._preload_jittor_cores(verbose=False)
                self.assertEqual(
                    loaded, [cores["jit_utils_core"], cores["jittor_core"]]
                )
                self.assertIn(
                    directory, os.environ["LD_LIBRARY_PATH"].split(os.pathsep)
                )

    def test_preload_refuses_a_core_built_for_another_python(self):
        """A foreign-ABI core must not be loaded next to this one."""
        from jittor.compat.shim import build

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            foreign = os.path.join(
                directory, "jit_utils_core.cpython-999-x86_64-linux-gnu.so")
            pathlib.Path(foreign).touch()
            with mock.patch.dict(
                sys.modules, {"jit_utils_core": None, "jittor_core": None}
            ), mock.patch.object(
                build.glob, "glob", return_value=[foreign]
            ), mock.patch.object(
                build.ctypes, "CDLL", return_value=object()
            ):
                del sys.modules["jit_utils_core"], sys.modules["jittor_core"]
                self.assertEqual(build._preload_jittor_cores(verbose=False), [])

    def test_preload_prefers_the_core_this_process_already_imported(self):
        """Never a second build of a core that is already loaded.

        The cache holds one build per configuration -- a CPU one and a CUDA one,
        both for this Python -- so picking by path would load the CPU core
        beside the CUDA core already in use. The process then carries two copies
        of the runtime's static state and aborts at exit with a double free,
        after every test has passed.
        """
        from jittor.compat.shim import build

        imported = sys.modules.get("jittor_core")
        origin = getattr(imported, "__file__", None)
        if not origin:
            self.skipTest("jittor_core is not an imported extension here")

        def refuse(pattern, recursive=False):
            raise AssertionError("discovery ran for an already-imported core")

        with mock.patch.object(build.glob, "glob", side_effect=refuse), \
                mock.patch.object(build.ctypes, "CDLL", return_value=object()):
            loaded = build._preload_jittor_cores(verbose=False)
        self.assertIn(origin, loaded)

    def test_published_torch_names_an_existing_entry_file(self):
        """``os.path.dirname(torch.__file__)`` is how libraries locate Torch.

        The published namespace is detached from the import machinery, so it
        had no ``__file__`` and the deploy hint's own verification command
        raised ``AttributeError``.
        """
        import torch

        self.assertTrue(hasattr(torch, "_torch_compat_install_context"))
        self.assertEqual(os.path.basename(torch.__file__), "__init__.py")
        self.assertTrue(os.path.isfile(torch.__file__), torch.__file__)

    def test_published_namespace_takes_the_deployed_entry_file(self):
        from jittor.compat.shim import runtime

        placeholder = types.ModuleType("torch")
        placeholder._jittor_torch_shim_placeholder = True
        placeholder.__file__ = "/site/torch/__init__.py"
        published = types.ModuleType("torch")
        with mock.patch.dict(sys.modules, {"torch": placeholder}):
            runtime._adopt_entry_file(published)
        self.assertEqual(published.__file__, "/site/torch/__init__.py")

        published.__file__ = "kept"
        runtime._adopt_entry_file(published)
        self.assertEqual(published.__file__, "kept")

    def test_plain_preflight_is_side_effect_free(self):
        from jittor.compat.shim.preflight import prepare_import_environment

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            environ = {"HOME": directory, "SENTINEL": "unchanged"}
            before = dict(environ)
            result = prepare_import_environment(argv=["-c"], environ=environ)
        self.assertFalse(result.active)
        self.assertEqual(environ, before)

    def test_explicit_preflight_paths_replace_conflicting_environment(self):
        from jittor.compat.shim.preflight import prepare_import_environment

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            root = pathlib.Path(directory)
            explicit_project = root / "explicit-project"
            explicit_runtime = root / "explicit-runtime"
            environ = {
                "HOME": os.fspath(root / "home"),
                "JITTOR_TORCH_PROJECT_ROOT": os.fspath(root / "stale-project"),
                "JITTOR_TORCH_RUNTIME_ROOT": os.fspath(root / "stale-runtime"),
                "JITTOR_TORCH_KEEP_HOME": "1",
                "JITTOR_TORCH_KEEP_TMPDIR": "1",
                "TMPDIR": os.fspath(root / "tmp"),
            }
            result = prepare_import_environment(
                argv=["-c"],
                environ=environ,
                project_root=explicit_project,
                runtime_root=explicit_runtime,
                local_home=False,
                configure_cuda=False,
            )

        self.assertEqual(result.project_root, os.fspath(explicit_project.resolve()))
        self.assertEqual(result.runtime_root, os.fspath(explicit_runtime.resolve()))
        self.assertEqual(environ["JITTOR_TORCH_PROJECT_ROOT"], result.project_root)
        self.assertEqual(environ["JITTOR_TORCH_RUNTIME_ROOT"], result.runtime_root)

    @unittest.skipUnless(os.name == "posix", "AF_UNIX pathname budget is POSIX-specific")
    def test_short_tmpdir_fallback_preserves_socket_headroom(self):
        from jittor.compat.shim import preflight

        preferred = pathlib.Path("/") / ("项目" * 40) / "runtime" / "tmp"
        long_temp_root = pathlib.Path("/") / ("t" * 70)
        with mock.patch.object(
            preflight.tempfile, "gettempdir", return_value=os.fspath(long_temp_root)
        ):
            selected = preflight._short_enough_tmpdir(preferred)

        digest = preflight.hashlib.sha1(os.fspath(preferred).encode("utf-8")).hexdigest()[:10]
        self.assertEqual(selected, pathlib.Path("/tmp") / ("jt-%s" % digest))
        self.assertLessEqual(
            len(os.fsencode(os.fspath(selected))) + preflight._TMPDIR_SOCKET_HEADROOM,
            preflight._SUN_PATH_MAX,
        )

    def _preflight_env(self, directory, **extra):
        environ = {"HOME": directory, "JITTOR_TORCH_SHIM": "1",
                   "JITTOR_TORCH_KEEP_CUDA": "1"}
        environ.update(extra)
        return environ

    def test_a_single_rank_process_leaves_nccl_off(self):
        from jittor.compat.shim.preflight import prepare_import_environment

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            environ = self._preflight_env(directory)
            prepare_import_environment(argv=["-c"], environ=environ)
        self.assertEqual(environ["JT_BUILD_USE_NCCL"], "0")
        self.assertEqual(environ["JT_BUILD_USE_MPI"], "0")
        self.assertEqual(environ["JT_BUILD_USE_CUTT"], "0")
        self.assertNotIn("use_nccl", environ)
        self.assertNotIn("use_cutt", environ)

    def test_a_rank_of_a_multi_rank_job_turns_nccl_on(self):
        from jittor.compat.shim.preflight import prepare_import_environment

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            environ = self._preflight_env(directory, OMPI_COMM_WORLD_SIZE="2")
            prepare_import_environment(argv=["-c"], environ=environ)
        self.assertEqual(environ["JT_BUILD_USE_NCCL"], "1")
        self.assertEqual(environ["JT_BUILD_USE_MPI"], "1")

    def test_a_ranks_nccl_is_not_decided_by_the_process_that_launched_it(self):
        # preflight runs on every `import jittor`, writes into os.environ, and
        # os.environ is inherited. A single-rank launcher (a pytest session,
        # say) that defaults JT_BUILD_USE_NCCL=0 for itself used to hand its mpirun
        # ranks an *explicit* "0", so a setdefault in the rank was a no-op and
        # every FSDP2 shard gather failed -- switched off by a process that was
        # not part of the job.
        from jittor.compat.shim.preflight import prepare_import_environment

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            launcher = self._preflight_env(directory)
            prepare_import_environment(argv=["-c"], environ=launcher)
            self.assertEqual(launcher["JT_BUILD_USE_NCCL"], "0")
            self.assertEqual(launcher["JT_BUILD_USE_MPI"], "0")

            rank = dict(launcher)          # exactly what the child inherits
            rank["OMPI_COMM_WORLD_SIZE"] = "2"
            prepare_import_environment(argv=["-c"], environ=rank)
        self.assertEqual(rank["JT_BUILD_USE_NCCL"], "1")
        self.assertEqual(rank["JT_BUILD_USE_MPI"], "1")

    def test_an_explicit_use_nccl_is_never_overruled(self):
        # The marker says "preflight wrote this"; a value the user set carries
        # none, so neither direction may be reconsidered (canonical or legacy).
        from jittor.compat.shim.preflight import prepare_import_environment

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            off = self._preflight_env(directory, use_nccl="0",
                                      OMPI_COMM_WORLD_SIZE="2")
            prepare_import_environment(argv=["-c"], environ=off)
            self.assertEqual(off["use_nccl"], "0")
            self.assertNotIn("JT_BUILD_USE_NCCL", off)

            on = self._preflight_env(directory, JT_BUILD_USE_NCCL="1")
            prepare_import_environment(argv=["-c"], environ=on)
        self.assertEqual(on["JT_BUILD_USE_NCCL"], "1")

    def test_a_rank_variable_is_not_read_as_a_world_size(self):
        # PMIX_RANK is set by every PMIx launcher including `mpirun -np 1`, and
        # it carries the rank, not the size: reading it as "more than one rank"
        # turns NCCL on for single-process runs.
        from jittor.compat.shim.preflight import prepare_import_environment

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            environ = self._preflight_env(directory, PMIX_RANK="0",
                                          OMPI_COMM_WORLD_SIZE="1")
            prepare_import_environment(argv=["-c"], environ=environ)
        self.assertEqual(environ["JT_BUILD_USE_NCCL"], "0")
        self.assertEqual(environ["JT_BUILD_USE_MPI"], "0")

    def test_preflight_zero_env_defaults_preserve_user_home_and_multiprocessing(self):
        from jittor.compat.shim.preflight import prepare_import_environment

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            user_home = pathlib.Path(directory) / "real_home"
            user_xdg = pathlib.Path(directory) / "real_xdg"
            user_pip = pathlib.Path(directory) / "real_pip"
            user_tmp = pathlib.Path(directory) / "real_tmp"
            for p in (user_home, user_xdg, user_pip, user_tmp):
                p.mkdir()
            environ = {
                "HOME": os.fspath(user_home),
                "XDG_CACHE_HOME": os.fspath(user_xdg),
                "PIP_CACHE_DIR": os.fspath(user_pip),
                "TMPDIR": os.fspath(user_tmp),
                "JITTOR_TORCH_SHIM": "1",
                "JITTOR_TORCH_KEEP_CUDA": "1",
            }
            result = prepare_import_environment(argv=["-c"], environ=environ)
            self.assertTrue(result.active)
            # HOME, XDG_CACHE_HOME, PIP_CACHE_DIR, TMPDIR stay untouched by default
            self.assertEqual(environ["HOME"], os.fspath(user_home))
            self.assertEqual(environ["XDG_CACHE_HOME"], os.fspath(user_xdg))
            self.assertEqual(environ["PIP_CACHE_DIR"], os.fspath(user_pip))
            self.assertEqual(environ["TMPDIR"], os.fspath(user_tmp))
            # JITTOR_HOME reuses user home across projects and enables CAS shared cache
            self.assertEqual(environ["JITTOR_HOME"], os.fspath(user_home))
            self.assertTrue(environ.get("JITTOR_SHARED_CACHE", "").endswith("shared_cas"))
            # Multiprocessing is NOT force-disabled for ordinary user runs
            self.assertNotIn("DISABLE_MULTIPROCESSING", environ)

            # Explicit opt-in still isolates HOME when requested
            isolated = {
                "HOME": os.fspath(user_home),
                "JITTOR_TORCH_SHIM": "1",
                "JITTOR_TORCH_ISOLATE_HOME": "1",
                "JITTOR_TORCH_KEEP_CUDA": "1",
            }
            prepare_import_environment(argv=["-c"], environ=isolated)
            self.assertNotEqual(isolated["HOME"], os.fspath(user_home))
            self.assertTrue(isolated["JITTOR_HOME"].endswith("jittor_cache"))

    def test_activate_defaults_do_not_build_extensions_on_import(self):
        import inspect
        from jittor.compat.shim.runtime import activate

        sig = inspect.signature(activate)
        self.assertIs(sig.parameters["build_extensions"].default, False)
        self.assertIs(sig.parameters["local_home"].default, False)

    def test_extension_setup_can_import_torch_without_rebuilding_itself(self):
        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory:
            root = pathlib.Path(directory)
            (root / "setup.py").write_text(
                # Fail on the second invocation before it can spawn another child.
                "from pathlib import Path\n"
                "Path('started').touch(exist_ok=False)\n"
                "from torch.utils.cpp_extension import BuildExtension\n"
                "Path('finished').touch()\n",
                encoding="utf-8",
            )
            result = run_python_child(
                ["-c", "from jittor.compat.shim import activate; activate()"],
                cwd=directory,
                env={
                    "PYTHONPATH": "",
                    "JITTOR_TORCH_PROJECT_ROOT": directory,
                    "JITTOR_TORCH_RUNTIME_ROOT": root / "runtime",
                    "JITTOR_TORCH_AUTO_BUILD_EXT": "1",
                    "JITTOR_TORCH_SKIP_EXT_BUILD": "0",
                },
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((root / "finished").is_file())

    def test_shim_environment_trigger_is_reported_as_environment(self):
        from jittor.compat.shim.preflight import prepare_import_environment

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            environ = {
                "HOME": directory,
                "JITTOR_TORCH_SHIM": "1",
                "JITTOR_TORCH_KEEP_CUDA": "1",
            }
            result = prepare_import_environment(
                argv=["-c"],
                environ=environ,
            )
        self.assertTrue(result.active)
        self.assertEqual(result.trigger, "environment")

    def test_preflight_never_reads_entry_source(self):
        from jittor.compat.shim import preflight

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            entry = pathlib.Path(directory, "native.py")
            entry.write_text("# example: import torch\n", encoding="utf-8")
            environment = {"HOME": directory}
            with mock.patch("builtins.open") as open_file:
                result = preflight.prepare_import_environment(
                    argv=[os.fspath(entry)],
                    environ=environment,
                )
        self.assertFalse(result.active)
        self.assertEqual(environment, {"HOME": directory})
        open_file.assert_not_called()

    def test_scan_torch_extension_setup(self):
        from jittor.compat.shim import scan_extension_dirs

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as d:
            root = os.path.join(d, "pkg")
            os.makedirs(root)
            with open(os.path.join(root, "setup.py"), "w") as f:
                f.write(textwrap.dedent("""
                    from setuptools import setup
                    from torch.utils.cpp_extension import CUDAExtension, BuildExtension
                    setup(
                        name="pkg",
                        ext_modules=[
                            CUDAExtension(name="pkg._C", sources=["kernel.cu", "ext.cpp"])
                        ],
                        cmdclass={"build_ext": BuildExtension},
                    )
                """))
            for name in ("kernel.cu", "ext.cpp"):
                open(os.path.join(root, name), "w").close()

            exts = scan_extension_dirs(project_root=d)
            self.assertEqual([e.root for e in exts], [root])
            self.assertEqual(len(exts[0].sources), 2)
            self.assertTrue(exts[0].setup_py.endswith("setup.py"))

    def test_scan_does_not_build_package_data_assets(self):
        from jittor.compat.shim import scan_extension_dirs

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            root = pathlib.Path(directory)
            (root / "setup.py").write_text(
                "from setuptools import setup\n"
                "setup(name='data_only', package_data={'': ['**/*.cu', '**/*.cpp']})\n",
                encoding="utf-8",
            )
            self.assertEqual(scan_extension_dirs(project_root=root), [])

    def test_scan_does_not_build_bundled_native_sources(self):
        from jittor.compat.shim import scan_extension_dirs

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            root = pathlib.Path(directory)
            (root / "setup.py").write_text(
                "from setuptools import setup\nsetup(name='runtime_kernels')\n",
                encoding="utf-8",
            )
            kernels = root / "kernels"
            kernels.mkdir()
            (kernels / "kernel.cu").write_text("// Loaded at runtime.\n", encoding="utf-8")
            self.assertEqual(scan_extension_dirs(project_root=root), [])

    def test_scan_setuptools_native_extension(self):
        from jittor.compat.shim import scan_extension_dirs

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            root = pathlib.Path(directory)
            (root / "setup.py").write_text(
                "from setuptools import Extension, setup\n"
                "setup(name='native', ext_modules=[Extension('native', sources=['native.cpp'])])\n",
                encoding="utf-8",
            )
            (root / "native.cpp").write_text("// Extension source.\n", encoding="utf-8")
            extensions = scan_extension_dirs(project_root=root)
            self.assertEqual([item.setup_py for item in extensions], [str(root / "setup.py")])

    @unittest.skipUnless(os.name == "posix" and shutil.which("c++"), "requires a POSIX C++ compiler")
    def test_setuptools_recompiles_after_toolchain_change(self):
        from jittor.compat.shim import build_extension_dirs

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.dict(os.environ, JITTOR_TORCH_EXTENSIONS_DIR=directory):
            root = pathlib.Path(directory) / "project"
            root.mkdir()
            (root / "setup.py").write_text(
                "from setuptools import Extension, setup\n"
                "setup(name='probe', ext_modules=[Extension('probe', ['probe.cpp'])])\n"
            )
            (root / "probe.cpp").write_text('extern "C" int marker() { return MARKER; }\n')

            for value in (41, 73):
                compiler = pathlib.Path(directory) / f"compiler-{value}"
                compiler.write_text(f'#!/bin/sh\nexec c++ -DMARKER={value} "$@"\n')
                compiler.chmod(0o755)
                env = dict(os.environ, CC=str(compiler), CXX=str(compiler))
                self.assertEqual(build_extension_dirs([root], env=env), [str(root)])
                # Load in a fresh process so dlopen cannot return the previous library.
                output, = root.glob("probe*.so")
                result = run_python_child([
                    "-c", "import ctypes, sys; print(ctypes.CDLL(sys.argv[1]).marker())",
                    str(output),
                ])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), str(value))
                self.assertEqual(build_extension_dirs([root], env=env), [])

    def test_setuptools_recovery_checks_deleted_output_stamp(self):
        from jittor.compat.shim import build, cpp_extension

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.dict(os.environ, JITTOR_TORCH_EXTENSIONS_DIR=directory), \
                mock.patch.object(cpp_extension, "toolchain_signature") as signature, \
                mock.patch.object(build.subprocess, "run") as run:
            root = pathlib.Path(directory).resolve() / "project"
            root.mkdir()
            (root / "setup.py").touch()
            _, lib = build._setuptools_build_dirs(root)
            cached = lib / "pkg" / "probe.so"
            cached.parent.mkdir(parents=True)
            cached.write_bytes(b"old binary")
            output = root / "pkg" / "probe.so"
            signature.return_value = {"cc_path": "old"}
            output.parent.mkdir()
            run.side_effect = lambda *args, **kwargs: shutil.copyfile(cached, output)
            # Start with a verified mapping and toolchain for the cached library.
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            output.unlink()

            # Only build-lib and the out-of-tree stamp survived cleanup.
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            self.assertNotIn("--force", run.call_args.args[0])
            output.unlink()
            # A contradictory destination stamp must override incremental recovery.
            signature.return_value = {"cc_path": "other"}
            cpp_extension.write_toolchain_stamp(output)
            signature.return_value = {"cc_path": "old"}
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            self.assertIn("--force", run.call_args.args[0])
            output.unlink()
            signature.return_value = {"cc_path": "new"}
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            self.assertIn("--force", run.call_args.args[0])

            # Custom BuildExtension manages its own cached output and objects.
            output.unlink()
            cpp_extension.write_toolchain_stamp(cached)
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            self.assertNotIn("--force", run.call_args.args[0])

    def test_setuptools_restore_remapped_package_dir(self):
        from jittor.compat.shim import build, cpp_extension

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.dict(os.environ, JITTOR_TORCH_EXTENSIONS_DIR=directory), \
                mock.patch.object(cpp_extension, "toolchain_signature") as signature, \
                mock.patch.object(build.subprocess, "run") as run:
            root = pathlib.Path(directory).resolve() / "project"
            root.mkdir()
            (root / "setup.py").touch()
            _, lib = build._setuptools_build_dirs(root)
            cached = lib / "pkg" / "probe.so"
            output = root / "bindings" / "native" / "probe.so"

            def build_ext(cmd, **kwargs):
                # Model package_dir={"pkg": "bindings/native"} and setuptools'
                # timestamp-only reuse of build-lib on an in-place restore.
                cached.parent.mkdir(parents=True, exist_ok=True)
                output.parent.mkdir(parents=True, exist_ok=True)
                if not cached.exists() or "--force" in cmd:
                    cached.write_text(signature.return_value["cc_path"])
                shutil.copyfile(cached, output)

            run.side_effect = build_ext
            signature.return_value = {"cc_path": "old"}
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            output.unlink()
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            self.assertNotIn("--force", run.call_args.args[0])
            output.unlink()
            signature.return_value = {"cc_path": "new"}
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            self.assertEqual(output.read_text(), "new")
            self.assertEqual(build.build_extension_dirs([root]), [])

            # A later switch to BuildExtension supersedes the recorded copy.
            output.unlink()
            cpp_extension.write_toolchain_stamp(cached)
            signature.return_value = {"cc_path": "other"}
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            self.assertNotIn("--force", run.call_args.args[0])

    def test_setuptools_restores_one_missing_inplace_extension(self):
        from jittor.compat.shim import build, cpp_extension

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.dict(os.environ, JITTOR_TORCH_EXTENSIONS_DIR=directory), \
                mock.patch.object(cpp_extension, "toolchain_signature", return_value={}), \
                mock.patch.object(build.subprocess, "run") as run:
            root = pathlib.Path(directory).resolve() / "project"
            root.mkdir()
            (root / "setup.py").touch()
            _, lib = build._setuptools_build_dirs(root)
            packages = ["first", "second"]

            def build_ext(cmd, **kwargs):
                self.assertNotIn("--force", cmd)
                for pkg in packages:
                    cached = lib / pkg / "probe.so"
                    output = root / "src" / pkg / "probe.so"
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    if not cached.exists():
                        cached.write_text(pkg)
                    shutil.copyfile(cached, output)

            run.side_effect = build_ext
            unrelated = root / "probe.so"
            unrelated.write_text("unrelated")
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            unrelated.unlink()
            self.assertEqual(build.build_extension_dirs([root]), [])

            first = root / "src" / "first" / "probe.so"
            first.unlink()
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            self.assertEqual(first.read_text(), "first")
            self.assertEqual(build.build_extension_dirs([root]), [])

            # Dropping an extension can leave both its library and stamp behind.
            packages.remove("first")
            first.unlink()
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            self.assertFalse(first.exists())
            self.assertEqual(build.build_extension_dirs([root]), [])

    @unittest.skipUnless(os.name == "posix" and shutil.which("cc"), "requires a POSIX C compiler")
    def test_setuptools_rechecks_retired_library_before_restore(self):
        self._check_retired_library(keep_copy=False)

    @unittest.skipUnless(os.name == "posix" and shutil.which("cc"), "requires a POSIX C compiler")
    def test_setuptools_rechecks_retired_library_with_inplace_copy(self):
        self._check_retired_library(keep_copy=True)

    def _check_retired_library(self, keep_copy):
        from jittor.compat.shim import build

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.dict(os.environ, JITTOR_TORCH_EXTENSIONS_DIR=directory):
            root = pathlib.Path(directory).resolve() / "project"
            root.mkdir()
            _, lib = build._setuptools_build_dirs(root)
            for name in ("a", "b"):
                (root / f"{name}.c").write_text("int marker(void) { return MARKER; }\n")

            def marker(folder, name):
                binary, = folder.glob(f"{name}.*.so")
                result = run_python_child([
                    "-c", "import ctypes, sys; print(ctypes.CDLL(sys.argv[1]).marker())",
                    str(binary),
                ])
                self.assertEqual(result.returncode, 0, result.stderr)
                return int(result.stdout.strip())

            def compile_modules(names, compiler):
                modules = ", ".join(f"Extension('{name}', ['{name}.c'])" for name in names)
                (root / "setup.py").write_text(
                    "from setuptools import Extension, setup\n"
                    f"setup(name='probe', ext_modules=[{modules}])\n"
                )
                env = dict(os.environ, CC=f"cc -DMARKER={compiler}")
                self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
                self.assertEqual(build.build_extension_dirs([root], env), [])

            compile_modules(["a", "b"], 1)
            if not keep_copy:
                next(root.glob("a.*.so")).unlink()
            compile_modules(["b"], 2)
            self.assertEqual(marker(root, "b"), 2)
            self.assertEqual(marker(lib, "a"), 1)
            if keep_copy:
                self.assertEqual(marker(root, "a"), 1)
            # The native sources are unchanged. Without --force setuptools
            # would just copy the surviving compiler-1 library back into place.
            compile_modules(["a", "b"], 2)
            self.assertEqual(marker(root, "a"), 2)

    def test_setuptools_replaces_custom_builder_binary(self):
        self._check_custom_builder_transition(replace=True)

    def test_setuptools_reuses_custom_builder_binary(self):
        self._check_custom_builder_transition(replace=False)

    def test_setuptools_reuses_custom_builder_binary_via_pyproject_toml(self):
        self._check_custom_builder_transition(replace=False, config_name="pyproject.toml")

    def test_setuptools_invalidates_custom_builder_on_config_rename(self):
        from jittor.compat.shim import build, cpp_extension

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.dict(os.environ, JITTOR_TORCH_EXTENSIONS_DIR=directory), \
                mock.patch.object(cpp_extension, "toolchain_signature", return_value={}), \
                mock.patch.object(build.subprocess, "run") as run:
            root = pathlib.Path(directory).resolve() / "project"
            root.mkdir()
            (root / "setup.py").write_text("from setuptools import setup\n")
            pyproject = root / "pyproject.toml"
            setup_cfg = root / "setup.cfg"
            _, lib = build._setuptools_build_dirs(root)
            cached = lib / "probe.so"
            output = root / cached.name
            env = dict(os.environ, CC="cc1", CXX="cxx1")

            def setup(cmd, **kwargs):
                if pyproject.is_file():
                    cached.write_text("custom")
                    cpp_extension.write_toolchain_stamp(cached)
                elif kwargs["env"]["CXX"] == "cxx2" and "--force" in cmd:
                    cached.write_text("cxx2")
                shutil.copyfile(cached, output)

            run.side_effect = setup
            pyproject.write_text("BuildExtension")
            self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
            self.assertTrue(cpp_extension._output_matches_build(cached, {}))
            self.assertEqual(build.build_extension_dirs([root], env), [])

            pyproject.rename(setup_cfg)
            self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
            self.assertFalse(cpp_extension._output_matches_build(cached, {}))
            self.assertEqual(build.build_extension_dirs([root], env), [])

            env.update(CC="cc2", CXX="cxx2")
            self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
            self.assertIn("--force", run.call_args.args[0])
            self.assertEqual(output.read_text(), "cxx2")

    def _check_custom_builder_transition(self, replace, config_name="setup.py"):
        from jittor.compat.shim import build, cpp_extension

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.dict(os.environ, JITTOR_TORCH_EXTENSIONS_DIR=directory), \
                mock.patch.object(cpp_extension, "toolchain_signature", return_value={}), \
                mock.patch.object(build.subprocess, "run") as run:
            root = pathlib.Path(directory).resolve() / "project"
            root.mkdir()
            (root / "setup.py").write_text("from setuptools import setup\n")
            config_file = root / config_name
            _, lib = build._setuptools_build_dirs(root)
            cached = lib / "probe.so"
            output = root / cached.name
            env = dict(os.environ, CC="cc1", CXX="cxx1")

            def setup(cmd, **kwargs):
                if config_file.read_text() == "BuildExtension":
                    cached.write_text("custom")
                    cpp_extension.write_toolchain_stamp(cached)
                elif replace or (kwargs["env"]["CXX"] == "cxx2" and "--force" in cmd):
                    cached.write_text(kwargs["env"]["CXX"])
                shutil.copyfile(cached, output)

            run.side_effect = setup
            config_file.write_text("BuildExtension")
            self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
            self.assertTrue(cpp_extension._output_matches_build(cached, {}))
            self.assertEqual(build.build_extension_dirs([root], env), [])
            config_file.write_text("setuptools")
            self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
            self.assertEqual(output.read_text(), "cxx1" if replace else "custom")
            self.assertFalse(cpp_extension._output_matches_build(cached, {}))
            self.assertEqual(build.build_extension_dirs([root], env), [])

            env.update(CC="cc2", CXX="cxx2")
            self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
            self.assertIn("--force", run.call_args.args[0])
            self.assertEqual(output.read_text(), "cxx2")
            self.assertEqual(build.build_extension_dirs([root], env), [])

    def test_toolchain_signature_is_lazy_and_local_to_one_build_check(self):
        from jittor.compat.shim import build, cpp_extension

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.dict(os.environ, {"JITTOR_TORCH_EXTENSIONS_DIR": directory}), \
                mock.patch.object(cpp_extension, "toolchain_signature", return_value={"v": 1}) as scan:
            root = pathlib.Path(directory) / "project"
            root.mkdir()
            (root / "setup.py").touch()
            ext = build._extension_from_user_item(root)
            outputs = [root / "a.so", root / "b.so"]
            for path in outputs:
                path.touch()
            self.assertTrue(build._needs_build(ext))
            scan.assert_not_called()

            for path in outputs:
                cpp_extension.write_toolchain_stamp(path)
            scan.reset_mock()
            self.assertFalse(build._needs_build(ext))
            scan.assert_called_once_with()

            # A cached output can also supply the missing in-place stamp.
            _, lib = build._setuptools_build_dirs(root.resolve())
            lib.mkdir(parents=True)
            cached = lib / outputs[0].name
            cached.touch()
            cpp_extension.write_toolchain_stamp(cached)
            os.unlink(cpp_extension.stamp_path(outputs[0]))
            scan.reset_mock()
            self.assertFalse(build._needs_build(ext))
            scan.assert_called_once_with()
            self.assertTrue(cpp_extension.output_matches_toolchain(outputs[0]))

            scan.return_value = {"v": 2}
            scan.reset_mock()
            self.assertTrue(build._needs_build(ext))
            scan.assert_called_once_with()

    def test_setuptools_timeout_rechecks_with_a_fresh_signature(self):
        from jittor.compat.shim import build, cpp_extension

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.dict(os.environ, JITTOR_TORCH_EXTENSIONS_DIR=directory), \
                mock.patch.object(cpp_extension, "toolchain_signature") as signature, \
                mock.patch.object(build.subprocess, "run") as setup:
            root = pathlib.Path(directory).resolve() / "project"
            root.mkdir()
            script = root / "setup.py"
            script.touch()
            output = root / "probe.so"
            output.touch()
            signature.return_value = {"v": 1}
            cpp_extension.write_toolchain_stamp(output)
            os.utime(script, (output.stat().st_mtime + 10,) * 2)

            def timed_out(cmd, **kwargs):
                os.utime(output, (script.stat().st_mtime + 10,) * 2)
                signature.return_value = {"v": 2}
                raise build.subprocess.TimeoutExpired(cmd, 1)

            setup.side_effect = timed_out
            signature.reset_mock()
            with self.assertRaises(build.subprocess.TimeoutExpired):
                build.build_extension_dirs([root])
            self.assertEqual(signature.call_count, 2)

    def test_setuptools_rejects_unknown_or_invalid_cache_provenance(self):
        from jittor.compat.shim import build, cpp_extension

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.dict(os.environ, JITTOR_TORCH_EXTENSIONS_DIR=directory), \
                mock.patch.object(cpp_extension, "toolchain_signature", return_value={"v": 2}), \
                mock.patch.object(build.subprocess, "run") as run:
            root = pathlib.Path(directory).resolve() / "project"
            root.mkdir()
            (root / "setup.py").touch()
            _, lib = build._setuptools_build_dirs(root)
            cached = lib / "pkg" / "probe.so"
            cached.parent.mkdir(parents=True)
            index = lib.parent / "plain-outputs.json"

            def setup(cmd, **kwargs):
                if "--force" in cmd and cached.read_bytes() == b"legacy":
                    cached.write_bytes(b"current")
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cached, output)

            run.side_effect = setup
            for dest in ("pkg/probe.so", "src/pkg/probe.so"):
                output = root / dest
                cached.write_bytes(b"legacy")
                if dest.startswith("src/"):
                    cpp_extension.write_toolchain_stamp(output)
                if index.exists():
                    index.unlink()
                self.assertEqual(build.build_extension_dirs([root]), [str(root)])
                self.assertEqual(output.read_bytes(), b"current")
                self.assertEqual(build.build_extension_dirs([root]), [])
                output.unlink()

            valid = json.loads(index.read_text())
            corrupt = ["{", "null", "[]", "{}", json.dumps(dict(valid, outputs=[]))]
            for path in (None, "/outside/probe.so", "../probe.so", "nested/../../probe.so"):
                for pair in ([path, dest], ["pkg/probe.so", path]):
                    corrupt.append(json.dumps(dict(valid, outputs=[pair])))
            for text in corrupt:
                with self.subTest(manifest=text):
                    index.write_text(text)
                    self.assertEqual(build.build_extension_dirs([root]), [str(root)])
                    self.assertEqual(run.call_args.args[0].count("--force"), 1)
                    self.assertEqual(build.build_extension_dirs([root]), [])
                    output.unlink()

    def test_setuptools_local_cache_and_toolchain_precedence(self):
        from jittor.compat.shim import build, cpp_extension

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.object(cpp_extension, "toolchain_signature", return_value={}) as scan, \
                mock.patch.object(build.subprocess, "run") as run:
            root = pathlib.Path(directory).resolve()
            (root / "setup.py").touch()
            cache = root / ".cache" / "extensions"
            env = dict(os.environ, JITTOR_TORCH_EXTENSIONS_DIR=str(cache), CC="first")
            _, lib = build._setuptools_build_dirs(root, env)
            a, b = root / "a.so", root / "b.so"

            def setup(cmd, **kwargs):
                for output in (a, b):
                    cached = lib / output.name
                    if not cached.exists() or "--force" in cmd:
                        cached.write_text(kwargs["env"]["CC"])
                    shutil.copyfile(cached, output)
                    # Some setuptools versions truncate the copied mtime.
                    os.utime(output, (int((root / "setup.py").stat().st_mtime),) * 2)

            run.side_effect = setup
            self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
            with mock.patch.dict(os.environ, env):
                self.assertFalse(os.path.exists(cpp_extension.stamp_path(lib / a.name)))
            self.assertEqual(build.build_extension_dirs([root], env), [])
            a.unlink()
            scan.reset_mock()
            self.assertTrue(build._needs_build(build._extension_from_user_item(root), env=env))
            scan.assert_called_once_with()
            self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
            self.assertNotIn("--force", run.call_args.args[0])
            self.assertEqual(a.read_text(), "first")
            a.unlink()
            env["CC"] = "second"
            self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
            self.assertEqual(run.call_args.args[0].count("--force"), 1)
            self.assertEqual([a.read_text(), b.read_text()], ["second", "second"])
            self.assertEqual(build.build_extension_dirs([root], env), [])
            (root / "setup.py").write_text("# changed input")
            self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
            self.assertNotIn("--force", run.call_args.args[0])
            self.assertEqual(build.build_extension_dirs([root], env), [])
            self.assertEqual(build.build_extension_dirs([root], env, force=True), [str(root)])
            self.assertEqual(run.call_args.args[0].count("--force"), 1)

    @unittest.skipUnless(os.name == "posix", "requires flock")
    def test_setuptools_serializes_publication_across_cache_roots(self):
        from jittor.compat.shim import build, cpp_extension

        # Probe from another process at each boundary, without timing sleeps.
        probe = textwrap.dedent("""
            import fcntl, sys
            with open(sys.argv[1], 'a+b') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    sys.exit(0)
                sys.exit(1)
        """)
        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.object(cpp_extension, "toolchain_signature", return_value={}):
            root = pathlib.Path(directory).resolve() / "project"
            root.mkdir()
            (root / "setup.py").touch()
            output = root / "probe.so"
            lock = str(root / ".jittor-build.lock")
            publish = cpp_extension._atomic_write_json
            scan = build._extension_outputs

            def assert_locked():
                result = run_python_child(["-c", probe, lock])
                self.assertEqual(result.returncode, 0, result.stderr)

            def enumerate_outputs(*args, **kwargs):
                assert_locked()
                return scan(*args, **kwargs)

            def setup(cmd, **kwargs):
                assert_locked()
                cached = pathlib.Path(cmd[cmd.index("--build-lib") + 1]) / output.name
                cached.write_text(kwargs["env"]["CC"])
                shutil.copyfile(cached, output)

            def write(path, data):
                assert_locked()
                publish(path, data)

            with mock.patch.object(build, "_extension_outputs", enumerate_outputs), \
                    mock.patch.object(cpp_extension, "_atomic_write_json", write), \
                    mock.patch.object(build, "subprocess", mock.Mock(run=setup)):
                for cc in ("first", "other", "first"):
                    env = dict(os.environ, CC=cc, JITTOR_TORCH_EXTENSIONS_DIR=str(root.parent / cc))
                    self.assertEqual(build.build_extension_dirs([root], env), [str(root)])
                    self.assertEqual(output.read_text(), cc)
            self.assertEqual(run_python_child(["-c", probe, lock]).returncode, 1)

    def test_setuptools_rechecks_declared_headers_and_c_sources(self):
        self._check_setuptools_inputs(
            "setup(ext_modules=[Extension('probe', sources=['probe.cpp', 'helper.c'], "
            "depends=['probe.h'])])", "probe.h", "helper.c",
        )

    def test_setuptools_rechecks_dynamic_dependencies(self):
        self._check_setuptools_inputs(
            "headers = ['probe.h']\n"
            "setup(ext_modules=[Extension('probe', sources=['probe.cpp'], depends=headers)])",
            "probe.h",
        )

    def test_setuptools_rechecks_mixed_source_declarations(self):
        self._check_setuptools_inputs(
            "setup(ext_modules=[Extension('a', sources=['a.c']), Extension('b', ['b.c'])])",
            "a.c", "b.c",
        )

    def test_setuptools_rechecks_dynamic_sources_alongside_literals(self):
        self._check_setuptools_inputs(
            "extra = ['helper.cc']\n"
            "setup(ext_modules=[Extension('probe', sources=['probe.cpp']), "
            "Extension('helper', sources=extra)])", "helper.cc",
        )

    def _check_setuptools_inputs(self, declarations, *changed_files):
        from jittor.compat.shim import build, cpp_extension

        with tempfile.TemporaryDirectory(dir=_TEST_STATE_ROOT) as directory, \
                mock.patch.dict(os.environ, JITTOR_TORCH_EXTENSIONS_DIR=directory), \
                mock.patch.object(cpp_extension, "toolchain_signature", return_value={}), \
                mock.patch.object(build.subprocess, "run") as setup:
            root = pathlib.Path(directory).resolve() / "project"
            root.mkdir()
            (root / "setup.py").write_text(
                "from setuptools import Extension, setup\n" + declarations + "\n"
            )
            (root / "probe.cpp").touch()
            for name in changed_files:
                (root / name).touch()
            output = root / "probe.so"
            setup.side_effect = lambda *args, **kwargs: output.touch()
            self.assertEqual(build.build_extension_dirs([root]), [str(root)])
            self.assertEqual(build.build_extension_dirs([root]), [])
            for name in changed_files:
                path = root / name
                with self.subTest(path=path.name):
                    path.write_text("/* edited */")
                    os.utime(path, (output.stat().st_mtime + 10,) * 2)
                    self.assertEqual(build.build_extension_dirs([root]), [str(root)])
                    os.utime(path, (output.stat().st_mtime - 1,) * 2)
                    self.assertEqual(build.build_extension_dirs([root]), [])
            self.assertEqual(setup.call_count, 1 + len(changed_files))

    def test_explicit_extension_directory_can_build_plain_setup(self):
        from jittor.compat.shim.build import _extension_from_user_item

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as directory:
            root = pathlib.Path(directory)
            (root / "setup.py").write_text(
                "from setuptools import setup\nsetup(name='explicit')\n",
                encoding="utf-8",
            )
            extension = _extension_from_user_item(root)
            self.assertIsNotNone(extension)
            self.assertEqual(extension.setup_py, str(root / "setup.py"))

    def test_explicit_project_runtime_defaults_to_user_cache(self):
        from jittor.compat.shim.preflight import project_runtime_root

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as d:
            xdg_cache = os.path.join(d, "xdg-cache")
            with mock.patch.dict(
                os.environ,
                {
                    "JITTOR_TORCH_CACHE_ROOT": "",
                    "XDG_CACHE_HOME": xdg_cache,
                },
                clear=False,
            ):
                self.assertEqual(
                    project_runtime_root(d),
                    pathlib.Path(xdg_cache)
                    / "jittor"
                    / "torch-shim"
                    / project_runtime_root(d).name,
                )

    def test_jittor_entry_bootstraps_in_subprocess(self):
        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as d:
            entry = os.path.join(d, "probe.py")
            with open(entry, "w") as f:
                f.write(textwrap.dedent("""
                    import json
                    import os
                    import sys
                    os.environ.setdefault("JITTOR_TORCH_STRICT_BOOTSTRAP", "1")
                    from jittor.compat.shim import activate
                    import jittor as jt
                    activated = activate()
                    import torch

                    print("RESULT=" + json.dumps({
                        "same_module": torch is jt,
                        "torch_module": sys.modules["torch"] is torch,
                        "published_result": activated["torch"] is torch,
                        "native_owner": torch.owner is jt,
                        "runtime_root": os.environ["JITTOR_TORCH_RUNTIME_ROOT"],
                        "jittor_home": os.environ["JITTOR_HOME"],
                        "extensions_dir": os.environ["JITTOR_TORCH_EXTENSIONS_DIR"],
                        "project_policy_leaked": "JITTOR_TORCH_CUDA_EMPTY_CACHE" in os.environ,
                    }, sort_keys=True))
                """))
            env = os.environ.copy()
            for name in (
                "JITTOR_TORCH_PROJECT_ROOT",
                "JITTOR_TORCH_RUNTIME_ROOT",
                "JITTOR_TORCH_EXTENSIONS_DIR",
                "JITTOR_TORCH_CUDA_EMPTY_CACHE",
            ):
                env.pop(name, None)
            from jittor_utils import home as jittor_home
            env["JITTOR_HOME"] = jittor_home()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["JITTOR_TORCH_SKIP_EXT_BUILD"] = "1"
            env.pop("JITTOR_TORCH_CACHE_ROOT", None)
            env["XDG_CACHE_HOME"] = os.path.join(d, "xdg-cache")
            output = run_python_child(
                [entry], cwd=d, env=env, inherit=False, check=True,
                without_torch_mode=True).stdout
            line = next(line for line in output.splitlines() if line.startswith("RESULT="))
            import json
            result = json.loads(line[len("RESULT="):])
            with mock.patch.dict(
                os.environ,
                {
                    "JITTOR_TORCH_CACHE_ROOT": "",
                    "XDG_CACHE_HOME": env["XDG_CACHE_HOME"],
                },
                clear=False,
            ):
                from jittor.compat.shim.preflight import project_runtime_root

                runtime = os.fspath(project_runtime_root(d))
            self.assertFalse(result["same_module"])
            self.assertTrue(result["torch_module"])
            self.assertTrue(result["published_result"])
            self.assertTrue(result["native_owner"])
            self.assertEqual(result["runtime_root"], runtime)
            self.assertEqual(result["jittor_home"], env["JITTOR_HOME"])
            self.assertEqual(
                result["extensions_dir"], os.path.join(runtime, "torch_extensions")
            )
            self.assertFalse(result["project_policy_leaked"])

    def test_required_install_failure_propagates_for_both_bootstrap_policies(self):
        from jittor.compat.shim import enable

        with tempfile.TemporaryDirectory(dir=str(_TEST_STATE_ROOT)) as d:
            old_sys_path = list(sys.path)
            try:
                for strict in (False, True):
                    with self.subTest(strict=strict), mock.patch.dict(os.environ, {
                        "JITTOR_TORCH_STRICT_BOOTSTRAP": str(int(not strict)),
                        "JITTOR_TORCH_SKIP_EXT_BUILD": "1",
                        "JITTOR_TORCH_INDEPENDENT": "1",
                    }), mock.patch(
                        "jittor.compat.torch.install",
                        side_effect=RuntimeError("install failed"),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "install failed"):
                            enable(
                                project_root=d,
                                runtime_root=os.path.join(
                                    d, "runtime-%s" % int(strict)
                                ),
                                auto_scan_extensions=False,
                                build_extensions=False,
                                configure_cuda=False,
                                local_home=False,
                                verbose=False,
                                strict=strict,
                            )
            finally:
                sys.path[:] = old_sys_path

    def test_pythonpath_extension_roots_skip_conda_prefix(self):
        from jittor.compat.shim.discovery import _pythonpath_extension_roots

        project = pathlib.Path(os.getcwd()).resolve()
        runtime = project / ".jittor_torch_runtime"
        roots = _pythonpath_extension_roots(project, runtime)
        for root in roots:
            self.assertNotIn("site-packages", set(root.parts))
            self.assertFalse(str(root).startswith(os.path.realpath(os.sys.prefix)))

    def test_torch_utils_unknown_submodule_fails_fast(self):
        import importlib
        import time
        import torch

        start = time.time()
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("torch.utils.definitely_missing_submodule")
        self.assertLess(time.time() - start, 1.0)
        self.assertTrue(hasattr(torch, "utils"))


class TestShimSysPathOwnership(unittest.TestCase):
    """Only directories this layer owns may precede the standard library.

    ``runtime.enable()`` used to insert the *project* directory at
    ``sys.path[0]``, ahead of the standard library and of Jittor's own package
    root. A project holding a file named after a stdlib module -- ``types.py``
    and ``copy.py`` are the ones seen in practice, and Jittor imports both --
    then broke the interpreter from the moment ``enable()`` ran, with a
    traceback that pointed anywhere but at the shim.
    """

    #: A stdlib module nothing in this repository imports, so shadowing it in a
    #: path search here cannot disturb anything else.
    SHADOWED = "colorsys"

    def setUp(self):
        from jittor.compat.shim import preflight

        self.preflight = preflight
        self.saved_path = list(sys.path)
        self.directory = tempfile.mkdtemp(dir=str(_TEST_STATE_ROOT))
        pathlib.Path(self.directory, self.SHADOWED + ".py").write_text(
            "MARKER = 'project copy'\n", encoding="utf-8")

    def tearDown(self):
        sys.path[:] = self.saved_path
        shutil.rmtree(self.directory, ignore_errors=True)

    def _resolved_origin(self):
        # PathFinder answers from sys.path alone, so nothing has to be
        # imported or evicted from sys.modules to see which copy wins.
        spec = importlib.machinery.PathFinder.find_spec(self.SHADOWED, sys.path)
        return pathlib.Path(spec.origin).resolve()

    def test_a_prepended_directory_shadows_the_standard_library(self):
        # Not a wish, a demonstration: this is what the old code did to the
        # project directory, and why it may only be used for our own dirs.
        self.preflight.prepend_sys_path(self.directory)
        self.assertEqual(self._resolved_origin().parent,
                         pathlib.Path(self.directory).resolve())

    def test_an_appended_directory_does_not(self):
        self.preflight.append_sys_path(self.directory)
        self.assertNotEqual(self._resolved_origin().parent,
                            pathlib.Path(self.directory).resolve())

    def test_an_appended_directory_is_still_importable(self):
        name = "jittor_shim_path_probe"
        pathlib.Path(self.directory, name + ".py").write_text(
            "VALUE = 7\n", encoding="utf-8")
        self.assertIsNone(
            importlib.machinery.PathFinder.find_spec(name, sys.path))
        self.preflight.append_sys_path(self.directory)
        spec = importlib.machinery.PathFinder.find_spec(name, sys.path)
        self.assertIsNotNone(spec)

    def test_appending_is_idempotent(self):
        self.preflight.append_sys_path(self.directory)
        self.preflight.append_sys_path(self.directory)
        self.assertEqual(sys.path.count(self.directory), 1)

    def test_enable_appends_the_project_and_prepends_only_its_own_dirs(self):
        source = pathlib.Path(
            sys.modules["jittor"].__file__).resolve().parents[1]
        calls = []

        def record_prepend(path, after=None):
            calls.append(("prepend", os.fspath(path)))

        def record_append(path):
            calls.append(("append", os.fspath(path)))

        from jittor.compat.shim import runtime as shim_runtime
        from jittor.compat.transaction import ActivationTransaction

        def record_path(_transaction, paths, path, prepend=False):
            calls.append(("prepend" if prepend else "append", os.fspath(path)))
            if path in paths:
                return False
            paths.insert(0 if prepend else len(paths), path)
            return True

        with mock.patch.dict(os.environ, {"JITTOR_TORCH_INDEPENDENT": "1"}), \
                mock.patch.object(
                ActivationTransaction, "mutate_path", record_path), \
                mock.patch.object(shim_runtime, "prepare_import_environment") as prepare, \
                mock.patch.object(shim_runtime, "_deploy_torch_shim"), \
                mock.patch.object(shim_runtime, "_write_build_sitecustomize"), \
                mock.patch.object(shim_runtime, "_preload_jittor_cores", return_value=()), \
                mock.patch.object(shim_runtime, "scan_extension_dirs", return_value=[]), \
                mock.patch.object(shim_runtime, "_ensure_dir",
                                  side_effect=lambda path, purpose=None: pathlib.Path(path)):
            prepare.return_value = types.SimpleNamespace(
                project_root=self.directory,
                runtime_root=os.path.join(self.directory, "runtime"))
            try:
                shim_runtime.enable(project_root=self.directory,
                                    build_extensions=False,
                                    auto_scan_extensions=False,
                                    configure_cuda=False,
                                    verbose=False)
            except Exception:
                # enable() goes on to install the whole torch surface; the
                # ordering decision has already been recorded by then.
                pass

        prepended = [path for kind, path in calls if kind == "prepend"]
        appended = [path for kind, path in calls if kind == "append"]
        self.assertIn(os.fspath(source), prepended)
        self.assertNotIn(self.directory, prepended)
        self.assertIn(self.directory, appended)


@unittest.skipIf(os.geteuid() == 0, "root ignores directory permissions")
class TestRuntimeDirectoryDiagnostics(unittest.TestCase):
    """A shim directory it cannot create must say so, and say how to move it."""

    HINTS = ("JITTOR_TORCH_CACHE_ROOT", "JITTOR_TORCH_RUNTIME_ROOT",
             "JITTOR_TORCH_SHIM=0")

    def setUp(self):
        self.directory = pathlib.Path(
            tempfile.mkdtemp(dir=str(_TEST_STATE_ROOT)))

    def tearDown(self):
        for path in sorted(self.directory.rglob("*"), reverse=True):
            path.chmod(0o700)
        self.directory.chmod(0o700)
        shutil.rmtree(self.directory, ignore_errors=True)

    def _assert_actionable(self, message, target):
        self.assertIn(str(target), message)
        for hint in self.HINTS:
            self.assertIn(hint, message)

    def test_creating_under_a_read_only_parent_names_the_shim_and_the_way_out(self):
        from jittor.compat.shim import preflight

        readonly = self.directory / "readonly"
        readonly.mkdir()
        readonly.chmod(0o500)
        target = readonly / "runtime"
        with self.assertRaises(PermissionError) as caught:
            preflight._ensure_dir(target, "the torch shim's runtime root")
        message = str(caught.exception)
        self._assert_actionable(message, target)
        self.assertIn("torch shim's runtime root", message)
        # The bare errno message is what used to be all the user got.
        self.assertNotEqual(message, "[Errno 13] Permission denied: %r" % str(target))

    def test_an_existing_but_unwritable_directory_is_refused_too(self):
        from jittor.compat.shim import preflight

        target = self.directory / "existing"
        target.mkdir()
        target.chmod(0o500)
        with self.assertRaises(PermissionError) as caught:
            preflight._ensure_dir(target, "the deployed torch shim")
        self._assert_actionable(str(caught.exception), target)

    def test_import_time_preparation_reports_an_unwritable_home(self):
        from jittor.compat.shim import preflight

        home = self.directory / "home"
        home.mkdir()
        home.chmod(0o500)
        environ = {"HOME": os.fspath(home)}
        with self.assertRaises(PermissionError) as caught:
            preflight.prepare_import_environment(
                argv=["-c"], environ=environ, force=True, configure_cuda=False)
        for hint in self.HINTS:
            self.assertIn(hint, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
