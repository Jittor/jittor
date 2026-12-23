"""Unit contracts for deterministic Torch compatibility installation."""

from __future__ import print_function

import os
import sys
import types
import unittest
from unittest import mock

from jittor.compat import torch as compat
from jittor.compat.torch.context import (
    InstallContext,
    InstallStepError,
    ModuleRegistry,
    registry_for,
)
from jittor.compat.torch.namespace import TorchNamespace
from jittor.compat.transaction import TransactionConflict
from jittor.compat.torch.installers import utilities

from _helpers.child_process import run_python_child
from _helpers.install_lock import install_lock_is_free


def _runtime_module(name):
    from jittor._runtime.state import RuntimeState, RuntimeContext
    module = types.ModuleType(name)
    module.runtime = RuntimeState(RuntimeContext(types.SimpleNamespace()))
    return module


def _frontend_module(name):
    return TorchNamespace(_runtime_module(name))


class TestInstallContext(unittest.TestCase):
    def context(self):
        root = _runtime_module("_stage7_context_root")
        modules = {root.__name__: root}
        return InstallContext(root, ModuleRegistry(root, modules))

    def test_cuda_installer_exposes_false_xpu_build_capability(self):
        from jittor.compat.torch.installers.cuda import bindings

        context = self.context()
        root = context.jittor_module
        import multiprocessing

        missing = object()
        before = vars(multiprocessing).get("reductions", missing)
        bindings._install_cuda(root, context.registry)
        self.assertIs(vars(multiprocessing).get("reductions", missing), before)

        self.assertIs(root._C, context.registry.module_map["torch._C"])
        self.assertIs(type(root._C._has_xpu), bool)
        self.assertIs(root._C._has_xpu, False)
        self.assertIs(root.xpu, context.registry.module_map["torch.xpu"])
        self.assertIs(root.xpu.is_available(), False)
        self.assertEqual(root.xpu.device_count(), 0)
        self.assertFalse(hasattr(root._C, "TensorBase"))
        c_module = root._C
        root.Tensor = type("LocalTensor", (), {})
        bindings._install_cuda(root, context.registry)
        self.assertIs(vars(multiprocessing).get("reductions", missing), before)
        self.assertIs(root._C, c_module)
        self.assertIs(c_module.TensorBase, root.Tensor)
        self.assertIs(c_module._TensorMeta, type(root.Tensor))
        self.assertIs(root.Tensor.__torch_function__, c_module._disabled_torch_function_impl)

    def test_cuda_installer_handles_immutable_and_user_owned_tensor_types(self):
        from jittor.compat.torch.installers.cuda import bindings

        context = self.context()
        root = context.jittor_module
        root.Tensor = int  # A real immutable type.
        sentinel = object()

        class Base:
            __torch_function__ = sentinel

        class Parameter(Base):
            pass

        root.nn = types.SimpleNamespace(Parameter=Parameter)
        with mock.patch.object(bindings, "swallowed") as record:
            bindings._install_cuda(root, context.registry)
        record.assert_called_once()
        message, error = record.call_args.args
        self.assertIn("__torch_function__", message)
        self.assertIsInstance(error, TypeError)
        self.assertNotIn("__torch_function__", vars(int))
        self.assertIs(Parameter.__torch_function__, sentinel)
        self.assertNotIn("__torch_function__", vars(Parameter))

    def test_cuda_installer_publishes_the_same_hook_on_an_existing_c_module(self):
        from jittor.compat.torch.installers.cuda import bindings

        context = self.context()
        root = context.jittor_module
        module = types.ModuleType("torch._C")
        context.registry.module_map["torch._C"] = module
        root.Tensor = type("LocalTensor", (), {})
        root.nn = types.SimpleNamespace(Parameter=type("LocalParameter", (), {}))
        bindings._install_cuda(root, context.registry)
        hook = module._disabled_torch_function_impl
        self.assertIs(root.Tensor.__torch_function__, hook)
        self.assertIs(root.nn.Parameter.__torch_function__, hook)
        self.assertEqual(hook(sum, (), args=([1, 2, 3],)), 6)
        bindings._install_cuda(root, context.registry)
        self.assertIs(root.Tensor.__torch_function__, hook)

    def test_cuda_installer_reused_c_module_keeps_false_xpu_capability(self):
        from jittor.compat.torch.installers.cuda import bindings

        context, other = self.context(), self.context()
        c_module = types.ModuleType("torch._C")
        marker = c_module.existing_marker = object()
        context.registry.module_map["torch._C"] = c_module
        other_modules = dict(other.registry.module_map)
        import multiprocessing

        missing = object()
        before = vars(multiprocessing).get("reductions", missing)
        bindings._install_cuda(context.jittor_module, context.registry)
        self.assertIs(vars(multiprocessing).get("reductions", missing), before)

        self.assertIs(context.jittor_module._C, c_module)
        self.assertIs(context.registry.module_map["torch._C"], c_module)
        self.assertIs(c_module.existing_marker, marker)
        self.assertIs(c_module._has_xpu, False)
        self.assertEqual(other.registry.module_map, other_modules)
        self.assertNotIn("_C", vars(other.jittor_module))

    def test_multiprocessing_exports_are_local_to_the_target_registry(self):
        import importlib
        import multiprocessing
        from jittor.compat.torch.installers import multiprocessing as installer

        stdlib_spawn = importlib.import_module("multiprocessing.spawn")
        first, second = self.context(), self.context()
        installer.install(first)
        installer.install(second)
        for context in (first, second):
            modules = context.registry.module_map
            parent = context.target_namespace.multiprocessing
            self.assertIs(parent, modules["torch.multiprocessing"])
            self.assertIs(parent.spawn, modules["torch.multiprocessing.spawn"].spawn)
            self.assertIs(parent.reductions, modules["torch.multiprocessing.reductions"])
            self.assertIsNot(parent, multiprocessing)
        self.assertIsNot(first.target_namespace.multiprocessing, second.target_namespace.multiprocessing)
        self.assertIs(multiprocessing.spawn, stdlib_spawn)

    def test_detached_namespace_owns_context_markers_and_completion(self):
        native = types.ModuleType("_native_context_owner")
        native_context = InstallContext.for_module(native)
        native_context.markers["core"] = "complete"
        native_context.mark_complete()
        namespace = TorchNamespace(native)

        context = InstallContext.for_module(namespace, strict=False)
        self.assertIsNot(context, native_context)
        self.assertIs(context.jittor_module, namespace)
        self.assertIs(context.target_namespace, namespace)
        self.assertIs(context.native_backend, native)
        self.assertIs(context.registry.root_module, namespace)
        self.assertIs(context.registry.target_namespace, namespace)
        self.assertIs(context.registry.native_backend, native)
        self.assertEqual(context.markers, {})
        self.assertIsNot(context.markers, native_context.markers)
        self.assertFalse(context.complete)
        context.markers["local"] = "complete"
        context.mark_complete()
        self.assertEqual(native_context.markers, {"core": "complete"})
        self.assertIs(InstallContext.for_module(namespace), context)
        self.assertTrue(context.strict)
        delattr(namespace, InstallContext.COMPLETE_ATTR)
        self.assertFalse(context.complete)
        self.assertTrue(native_context.complete)

    def test_registry_lookup_is_local_but_explicit_registry_takes_priority(self):
        native = types.ModuleType("_native_registry_owner")
        native_context = InstallContext.for_module(native)
        namespace = TorchNamespace(native)
        fresh_registry = registry_for(namespace)
        self.assertIsNot(fresh_registry, native_context.registry)
        self.assertIs(fresh_registry.target_namespace, namespace)
        self.assertIs(fresh_registry.native_backend, native)
        context = InstallContext.for_module(namespace)
        self.assertIs(registry_for(namespace), context.registry)
        # Legacy installers pass their native helper owner alongside the
        # explicit registry of the namespace being installed.
        self.assertIs(registry_for(native, context.registry), context.registry)

    def test_context_rejects_foreign_local_state_and_preserves_positional_arguments(self):
        native = types.ModuleType("_native_context_identity")
        other = types.ModuleType("_other_context_identity")
        registry = ModuleRegistry(native, {})
        reports, state = [], {"value": 1}
        context = InstallContext(native, registry, False, reports, state)
        self.assertIs(context.reports, reports)
        self.assertIs(context.state, state)
        self.assertIs(context.native_backend, native)
        with self.assertRaisesRegex(ValueError, "target namespaces differ"):
            InstallContext(other, registry)
        namespace = TorchNamespace(native)
        setattr(namespace, InstallContext.CONTEXT_ATTR, context)
        with self.assertRaisesRegex(ValueError, "different target namespace"):
            InstallContext.for_module(namespace)
        with self.assertRaisesRegex(ValueError, "different target namespace"):
            registry_for(namespace)
        delattr(namespace, InstallContext.CONTEXT_ATTR)
        local = InstallContext.for_module(namespace)
        with self.assertRaisesRegex(ValueError, "different native backend"):
            InstallContext.for_module(namespace, native_backend=other)
        self.assertIs(vars(namespace)[InstallContext.CONTEXT_ATTR], local)

    def test_required_step_names_failure_and_does_not_mark_complete(self):
        context = self.context()

        def fail(_context):
            raise ValueError("broken required surface")

        with self.assertRaisesRegex(
            InstallStepError, "required.example.*broken required surface"
        ) as raised:
            context.run_required("required.example", fail)
        self.assertEqual(raised.exception.step, "required.example")
        self.assertNotIn("required.example", context.markers)
        self.assertEqual(context.reports[-1].status, "failed")

    def test_required_step_marker_prevents_reexecution(self):
        context = self.context()
        calls = []
        context.run_required("core", lambda current: calls.append(current))
        context.run_required("core", lambda current: calls.append(current))
        self.assertEqual(calls, [context])
        self.assertEqual(context.markers["core"], "complete")
        self.assertEqual(context.reports[-1].status, "skipped")

    def test_invalid_installer_uses_required_and_optional_failure_reports(self):
        context = self.context()
        def invalid(current, missing):
            self.fail("invalid callback must not execute")
        with self.assertRaisesRegex(InstallStepError, "one InstallContext argument"):
            context.run_required("invalid.required", invalid)
        self.assertNotIn("invalid.required", context.markers)
        self.assertEqual(context.reports[-1].status, "failed")
        context.run_optional("invalid.optional", invalid)
        self.assertEqual(context.markers["invalid.optional"], "failed")
        self.assertEqual(context.optional_failures()[-1].step, "invalid.optional")

    def test_optional_failure_is_reported_once_and_can_retry(self):
        context = self.context()
        calls = []

        def fail_once(_context):
            calls.append("failed")
            if len(calls) == 1:
                raise RuntimeError("unavailable")
            calls.append("complete")

        context.run_optional(
            "optional.backend",
            fail_once,
        )
        context.run_optional("optional.backend", fail_once)
        self.assertEqual(context.markers["optional.backend"], "complete")
        self.assertEqual(
            [report.status for report in context.reports], ["failed", "complete"]
        )
        self.assertEqual([report.step for report in context.optional_failures()],
                         ["optional.backend"])

    def test_completed_install_conflict_does_not_leak_global_lock(self):
        root = _frontend_module("_stage7_completed_lock_conflict")
        context = InstallContext.for_module(root)
        context.mark_complete()
        with mock.patch(
            "jittor.compat._aliases.torch_namespace_owned", return_value=False
        ):
            with self.assertRaisesRegex(RuntimeError, "changed after install"):
                compat.install(root)
        self.assertTrue(install_lock_is_free())

    def test_interrupted_install_releases_its_lock_and_restores_the_root(self):
        root = _frontend_module("interrupted_install")
        def interrupted(context):
            context.target_namespace.partial_api = object()
            raise KeyboardInterrupt()
        with mock.patch.object(compat, "_REQUIRED_STEPS", (("interrupted", interrupted),)), \
                mock.patch.object(compat, "_OPTIONAL_STEPS", ()):
            with self.assertRaises(KeyboardInterrupt):
                compat.install(root)
        self.assertFalse(hasattr(root, "partial_api"))
        self.assertFalse(root._torch_compat_install_context.complete)
        self.assertTrue(install_lock_is_free())

    def test_conflicting_rollback_leaves_a_known_state_and_frees_the_lock(self):
        """A foreign write during rollback is a hard failure, not a stuck process.

        ``install()``'s failure path called ``rollback()``, ``release()`` and the
        ``context.state`` pop in sequence with no ``finally``. When rollback
        raised TransactionConflict -- another actor had taken over one of the
        values -- neither of the last two ran: the class-level RLock stayed
        acquired so any later install from another thread blocked forever, and
        the dead transaction stayed reachable through ``context.state``, where
        the runtime flag helpers still look for it.
        """
        root = _frontend_module("_stage7_rollback_conflict_root")
        seen = {}

        def steal(context):
            transaction = context.state["_install_transaction"]
            seen["transaction"] = transaction
            transaction.mutate_attr(root, "_stage7_owned", "ours")
            root._stage7_owned = "someone else"
            raise RuntimeError("injected midway failure")

        with mock.patch.object(
            compat, "_REQUIRED_STEPS", (("synthetic.steal", steal),)
        ), mock.patch.object(compat, "_OPTIONAL_STEPS", ()):
            with self.assertRaisesRegex(TransactionConflict, "owner lost"):
                compat.install(root)

        context = root._torch_compat_install_context
        # Assert against the key list, not the mapping: a failed install parks a
        # whole torch namespace snapshot in here, and the mapping's repr in the
        # failure message buries the one name under test.
        self.assertNotIn("_install_transaction", sorted(context.state))
        self.assertEqual(seen["transaction"].state, "failed")
        self.assertFalse(getattr(root, "_torch_compat_install_complete", False))
        self.assertTrue(
            install_lock_is_free(),
            "the conflicting rollback never released the process install lock",
        )


    def test_registry_ensure_publish_and_alias_preserve_identity(self):
        context = self.context()
        package = context.registry.ensure("torch", package=True)
        child = context.registry.ensure("torch.example")
        self.assertIs(context.registry.ensure("torch.example"), child)
        self.assertIs(package.example, child)
        self.assertIs(context.registry.alias("legacy.example", child), child)
        self.assertIs(context.registry.get("legacy.example"), child)
        legacy = context.registry.ensure("legacy", package=True)
        self.assertIs(context.registry.alias("legacy.example", child), child)
        self.assertIs(legacy.example, child)

    def test_registry_synthetic_modules_have_importlib_package_metadata(self):
        """Standalone distribution nodes must be discoverable without a backend."""
        context = self.context()
        package = context.registry.ensure("torch.distributed", package=True)
        child = context.registry.ensure("torch.distributed.tensor")

        self.assertEqual(package.__package__, "torch.distributed")
        self.assertEqual(child.__package__, "torch.distributed")
        self.assertIsNotNone(package.__spec__)
        self.assertIsNotNone(child.__spec__)
        self.assertEqual(package.__spec__.name, "torch.distributed")
        self.assertEqual(child.__spec__.name, "torch.distributed.tensor")
        self.assertEqual(package.__spec__.submodule_search_locations, [])
        self.assertIsNone(child.__spec__.submodule_search_locations)
        self.assertIs(package.tensor, child)

    def test_registry_rejects_conflicting_publication(self):
        context = self.context()
        first = types.ModuleType("torch.example")
        second = types.ModuleType("torch.example")
        context.registry.publish("torch.example", first)
        with self.assertRaisesRegex(RuntimeError, "already published"):
            context.registry.publish("torch.example", second)
        with self.assertRaisesRegex(RuntimeError, "already published"):
            context.registry.alias("torch.example", second)
        self.assertIs(context.registry.get("torch.example"), first)

    def test_registry_preserves_real_torch_and_children(self):
        root = _runtime_module("jittor")
        real_torch = types.ModuleType("torch")
        real_child = types.ModuleType("torch.nn")
        modules = {"torch": real_torch, "torch.nn": real_child}
        registry = ModuleRegistry(root, modules)
        with self.assertRaisesRegex(RuntimeError, "already published"):
            registry.publish("torch", root)
        self.assertIs(modules["torch"], real_torch)
        self.assertIs(modules["torch.nn"], real_child)

    def test_registry_replaces_deployed_torch_placeholder(self):
        root = _runtime_module("jittor")
        placeholder = types.ModuleType("torch")
        placeholder._jittor_torch_shim_placeholder = True
        placeholder.__file__ = "/tmp/site-packages/torch/__init__.py"
        modules = {"torch": placeholder}
        registry = ModuleRegistry(root, modules)
        registry.publish("torch", root)
        self.assertIs(modules["torch"], root)

    def test_registry_rejects_marker_with_namespace_package_file(self):
        root = _runtime_module("jittor")
        foreign = types.ModuleType("torch")
        foreign._jittor_torch_shim_placeholder = True
        foreign.__file__ = None
        modules = {"torch": foreign}
        registry = ModuleRegistry(root, modules)
        with self.assertRaisesRegex(RuntimeError, "already published"):
            registry.publish("torch", root)
        self.assertIs(modules["torch"], foreign)

    def test_cpp_extension_uses_registry_and_preserves_identity(self):
        from jittor.compat.shim.cpp_extension.torch_utils import (
            install_cpp_extension,
        )

        context = self.context()
        torch_root = context.registry.ensure("torch", package=True)
        utils = context.registry.ensure("torch.utils", package=True)
        first = install_cpp_extension(utils, registry=context.registry)
        second = install_cpp_extension(utils, registry=context.registry)
        self.assertIs(first, second)
        self.assertIs(utils.cpp_extension, first)
        self.assertIs(context.registry.get("torch.utils.cpp_extension"), first)
        self.assertIs(torch_root.utils, utils)

    def test_cpp_extension_registry_collision_is_not_replaced(self):
        from jittor.compat.shim.cpp_extension.torch_utils import (
            install_cpp_extension,
        )

        context = self.context()
        context.registry.ensure("torch", package=True)
        utils = context.registry.ensure("torch.utils", package=True)
        foreign = types.ModuleType("torch.utils.cpp_extension")
        context.registry.publish("torch.utils.cpp_extension", foreign)
        with self.assertRaisesRegex(RuntimeError, "already published"):
            install_cpp_extension(utils, registry=context.registry)
        self.assertIs(
            context.registry.get("torch.utils.cpp_extension"), foreign
        )

    def test_cpp_extension_without_registry_reuses_active_context(self):
        from jittor.compat.shim.cpp_extension.torch_utils import (
            install_cpp_extension,
        )

        root = _runtime_module("_stage7_cpp_context_root")
        with mock.patch.dict(sys.modules, {}, clear=False):
            for name in tuple(sys.modules):
                if name == "torch" or name.startswith("torch."):
                    sys.modules.pop(name, None)
            context = InstallContext.for_module(root)
            context.registry.publish("torch", root)
            utils = context.registry.ensure("torch.utils", package=True)
            installed = install_cpp_extension(utils)
            self.assertIs(
                context.registry._published["torch.utils.cpp_extension"],
                installed,
            )
            self.assertIs(utils.cpp_extension, installed)

    def test_completed_install_rejects_tampered_graph_without_repair(self):
        for tamper in (
            "child-key",
            "parent-binding",
            "missing-child",
            "missing-all",
        ):
            with self.subTest(tamper=tamper), mock.patch.dict(
                sys.modules, {}, clear=False
            ):
                for name in tuple(sys.modules):
                    if name == "torch" or name.startswith("torch."):
                        sys.modules.pop(name, None)
                root = _frontend_module("_stage7_completed_%s" % tamper)
                context = InstallContext.for_module(root)
                child = types.ModuleType("torch.nn")
                context.registry.publish("torch", root)
                context.registry.publish("torch.nn", child)
                context.mark_complete()

                if tamper == "child-key":
                    sys.modules["torch.nn"] = types.ModuleType("torch.nn")
                elif tamper == "parent-binding":
                    root.nn = types.ModuleType("torch.nn")
                elif tamper == "missing-child":
                    sys.modules.pop("torch.nn")
                else:
                    sys.modules.pop("torch.nn")
                    sys.modules.pop("torch")
                before = compat._torch_namespace_snapshot()
                parent_before = getattr(root, "nn", None)

                with self.assertRaisesRegex(RuntimeError, "changed after install"):
                    compat.install(root)

                self.assertEqual(compat._torch_namespace_snapshot(), before)
                self.assertIs(getattr(root, "nn", None), parent_before)

    def test_required_owner_import_failures_are_reported(self):
        from jittor.compat.torch import lr_scheduler, optimizers
        from jittor.compat.torch.installers import distributions

        original_import = __import__

        def fail_owner(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "jittor.distributions" or (
                name == "jittor" and "optim" in (fromlist or ())
            ):
                raise ImportError("injected owner failure")
            return original_import(name, globals, locals, fromlist, level)

        installers = (
            ("distributions", distributions.install, True),
            (
                "optimizers",
                lambda ctx: optimizers._install_optimizers(
                    ctx.jittor_module, ctx.registry
                ),
                False,
            ),
        )
        for step, installer, needs_state in installers:
            with self.subTest(step=step):
                context = self.context()
                if needs_state:
                    context.state.update({"Var": object(), "dtypes": {}})
                with mock.patch("builtins.__import__", side_effect=fail_owner):
                    with self.assertRaisesRegex(
                        InstallStepError, "injected owner failure"
                    ):
                        context.run_required(step, installer)
                self.assertNotIn(step, context.markers)
                self.assertEqual(context.reports[-1].status, "failed")

        # Schedulers consume the optimizer owner already installed on the
        # target; they no longer import a second native optimizer namespace.
        context = self.context()
        with self.assertRaisesRegex(InstallStepError, "no Optimizer owner"):
            context.run_required("lr-scheduler", lambda ctx:
                                 lr_scheduler._install_lr_scheduler(ctx.jittor_module, ctx.registry))
        self.assertNotIn("lr-scheduler", context.markers)

    def test_plain_composition_does_not_activate_external_integrations(self):
        from jittor.compat import runtime

        root = _runtime_module("_stage7_plain_composition")
        root.compiler = types.SimpleNamespace(LOG=mock.Mock())
        root.flags = object()

        def install(fake_root, strict=True):
            fake_root._torch_compat_install_context = types.SimpleNamespace(
                reports=[]
            )

        with mock.patch.dict(sys.modules, {"torch": root}, clear=False), \
                mock.patch("jittor.compat.torch.install", side_effect=install), \
                mock.patch.object(runtime, "install_aliases", return_value={}), \
                mock.patch.object(runtime, "publish_loaded_aliases"), \
                mock.patch(
                    "jittor.compat.integrations.apply_external_runtime_patches"
                ) as integrations:
            report = runtime.compose(root, object(), strict=False)
        integrations.assert_not_called()
        self.assertEqual(report.integrations, {})

    def test_plain_composition_preserves_orphan_torch_children(self):
        from jittor.compat import runtime

        root = _runtime_module("_stage7_orphan_composition")
        root.compiler = types.SimpleNamespace(LOG=mock.Mock())
        root.flags = object()
        child = types.ModuleType("torch.nn")
        with mock.patch.dict(sys.modules, {}, clear=False):
            sys.modules.pop("torch", None)
            sys.modules["torch.nn"] = child
            with mock.patch("jittor.compat.torch.install") as install, \
                    mock.patch.object(runtime, "install_aliases", return_value={}), \
                    mock.patch.object(runtime, "publish_loaded_aliases"):
                runtime.compose(root, object(), strict=False)
            install.assert_not_called()
            self.assertNotIn("torch", sys.modules)
            self.assertIs(sys.modules["torch.nn"], child)

    def test_failed_install_hides_namespace_and_retries_to_full_graph(self):
        code = r'''
import sys
from unittest import mock
import jittor as jt
from jittor.compat import torch as compat
from jittor.compat.torch.context import InstallContext, InstallStepError
from jittor.compat.torch.namespace import TorchNamespace

baseline = compat._torch_namespace_snapshot()
assert baseline == {}
target = TorchNamespace(jt)
native_var = dict(vars(jt.Var))

def publish_partial(context):
    context.registry.publish("torch", target)
    context.registry.ensure("torch.nn")

def fail_midway(_context):
    raise RuntimeError("injected midway failure")

with mock.patch.object(
    compat,
    "_REQUIRED_STEPS",
    (("synthetic.partial", publish_partial), ("synthetic.failure", fail_midway)),
), mock.patch.object(compat, "_OPTIONAL_STEPS", ()):
    try:
        compat.install(target)
    except InstallStepError as error:
        assert error.step == "synthetic.failure"
    else:
        raise AssertionError("required failure did not propagate")

assert compat._torch_namespace_snapshot() == {}
assert not target._torch_compat_install_complete
assert compat._NAMESPACE_TRANSACTION in target._torch_compat_install_context.state

assert compat.install(target) is target
after = compat._torch_namespace_snapshot()
published = target._torch_compat_install_context.registry._published
assert all(published.get(name) is module for name, module in after.items())
assert after["torch"] is target and target is not jt
assert after["torch.nn"] is target.nn
assert after["torch.nn.functional"] is target.nn.functional
assert native_var == dict(vars(jt.Var))
fsdp = after["torch.distributed.fsdp"]
assert after["torch.distributed.fsdp.api"] is fsdp.api
assert compat._NAMESPACE_TRANSACTION not in target._torch_compat_install_context.state
'''
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        result = run_python_child(
            ["-c", code], env=env, inherit=False, merge_stderr=True, without_torch_mode=True)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_packaged_flash_attn_optional_step_completes(self):
        import importlib
        import pathlib
        import sys
        import torch
        from jittor.compat.shim.preflight import resources_root

        reports = [
            report
            for report in torch._torch_compat_install_context.reports
            if report.step == "optional.flash-attn"
        ]
        self.assertTrue(reports)
        self.assertEqual(reports[-1].status, "complete")
        self.assertNotIn("AttributeError", reports[-1].error)
        first = importlib.import_module("flash_attn")
        second = importlib.import_module("flash_attn")
        self.assertIs(first, second)
        self.assertIs(sys.modules["flash_attn"], first)
        self.assertEqual(
            pathlib.Path(first.__file__).resolve(),
            resources_root() / "stubs" / "flash_attn" / "__init__.py",
        )

    def test_packaged_torchaudio_stub_answers_submodule_imports(self):
        """``from torchaudio.<sub> import x`` is a second import spelling.

        vLLM-Omni's ``vllm_omni/utils/audio.py`` imports
        ``melscale_fbanks`` that way at module level. A module with no
        ``__path__`` offers the import system no submodule to find, so this
        raised ``No module named 'torchaudio.functional'`` even though
        ``from torchaudio import functional`` worked -- and it took the whole
        OpenAI server import chain down, because ``serving_chat`` imports that
        module. The fabricated attribute must still fail loudly when called:
        the shim ships no audio DSP, and a call site that wants it should not
        get a plausible number instead.
        """
        import importlib.util
        from jittor.compat.shim.preflight import resources_root

        stub = resources_root() / "stubs" / "torchaudio" / "__init__.py"
        saved = {name: sys.modules[name] for name in list(sys.modules)
                 if name == "torchaudio" or name.startswith("torchaudio.")}

        def restore():
            for name in [n for n in sys.modules
                         if n == "torchaudio" or n.startswith("torchaudio.")]:
                del sys.modules[name]
            sys.modules.update(saved)

        restore()  # start from no torchaudio at all
        self.addCleanup(restore)

        spec = importlib.util.spec_from_file_location("torchaudio", stub)
        module = importlib.util.module_from_spec(spec)
        sys.modules["torchaudio"] = module
        spec.loader.exec_module(module)

        from torchaudio import functional  # noqa: F401  (attribute spelling)
        from torchaudio.functional import melscale_fbanks  # the failing one
        import torchaudio.io  # noqa: F401
        import torchaudio.transforms  # noqa: F401

        self.assertIs(module.functional, sys.modules["torchaudio.functional"])
        for name in ("torchaudio.functional", "torchaudio.io",
                     "torchaudio.transforms"):
            with self.subTest(name=name):
                self.assertIsInstance(sys.modules[name], type(module))
        with self.assertRaises(TypeError):
            melscale_fbanks(16000, 400, 80)
        self.assertEqual(module.__version__, "2.11.0")

    def test_public_install_propagates_required_step_failure(self):
        def fail(_context):
            raise RuntimeError("required graph missing")

        with mock.patch.object(compat, "_REQUIRED_STEPS", (("nn.required", fail),)), \
                mock.patch.object(compat, "_OPTIONAL_STEPS", ()):
            for strict in (False, True):
                with self.subTest(strict=strict):
                    root = _frontend_module(
                        "_stage7_failed_install_root_%s" % int(strict)
                    )
                    with self.assertRaisesRegex(InstallStepError, "nn.required"):
                        compat.install(root, strict=strict)
                    self.assertFalse(
                        getattr(root, "_torch_compat_install_complete", False)
                    )
                    self.assertEqual(
                        root._torch_compat_install_context.reports[-1].step,
                        "nn.required",
                    )


if __name__ == "__main__":
    unittest.main()
