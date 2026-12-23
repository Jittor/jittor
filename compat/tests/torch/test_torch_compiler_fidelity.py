import importlib
import unittest

import torch
import jittor as _native_jittor


API_NAMES = ("torch.compile", "torch.jit.script", "torch.jit.trace", "torch.jit.script_method")


class TestTorchCompilerFidelity(unittest.TestCase):

    def test_c_dynamo_guard_annotation_namespace_identity(self):
        guards = importlib.import_module("torch._C._dynamo.guards")
        dynamo = importlib.import_module("torch._C._dynamo")
        self.assertIs(guards, torch._C._dynamo.guards)
        self.assertIs(dynamo, torch._C._dynamo)
        compiler = importlib.import_module(
            "jittor.compat.torch.installers.compiler")
        self.assertIs(guards.GuardManager, compiler._DynamoGuardManager)

        def annotate(manager: torch._C._dynamo.guards.GuardManager):
            return manager

        self.assertIs(annotate.__annotations__["manager"], guards.GuardManager)

    def test_native_dynamo_guard_execution_refused(self):
        guards = importlib.import_module("torch._C._dynamo.guards")
        with self.assertRaisesRegex(NotImplementedError, "Dynamo guards"):
            guards.GuardManager()
        # Even bypassing construction cannot turn guard installation into a no-op.
        manager = object.__new__(guards.GuardManager)
        for method in ("add_global_state_guard",
                       "add_torch_function_mode_stack_guard"):
            with self.subTest(method=method):
                with self.assertRaisesRegex(NotImplementedError, "Dynamo guards"):
                    getattr(manager, method)()

    def test_c_dynamo_guard_fidelity_is_unimplemented(self):
        guards = importlib.import_module("torch._C._dynamo.guards")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch._C._dynamo.guards.GuardManager")
        self.assertIs(record.implementation, guards.GuardManager)
        self.assertEqual(record.level, fidelity.Fidelity.UNIMPLEMENTED)
        self.assertIn("annotations", record.detail)

    def test_unbacked_annotation_import_and_eager_metadata(self):
        decorators = importlib.import_module("torch._dynamo.decorators")
        self.assertIs(decorators, torch._dynamo.decorators)
        tensor = torch.zeros((2, 3), device="cpu")
        self.assertIsNone(decorators.mark_unbacked(tensor, 0, hint_override=8))
        decorators.mark_unbacked(tensor, 1)
        self.assertEqual(tensor._dynamo_unbacked_indices, {0, 1})
        self.assertEqual(tensor._dynamo_hint_overrides, {0: 8})
        self.assertEqual(tensor._specialize_on, {1: []})
        self.assertTrue(tensor._has_dynamo_dim_marking)
        self.assertEqual(tuple(tensor.shape), (2, 3))
        self.assertEqual(tensor.tolist(), [[0.0] * 3] * 2)
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch._dynamo.decorators.mark_unbacked")
        self.assertIs(record.implementation, decorators.mark_unbacked)
        self.assertEqual(record.level, fidelity.Fidelity.APPROXIMATE)

    def test_unbacked_sequence_annotations_and_invalid_index(self):
        tensor = torch.zeros((2, 3), device="cpu")
        mark = torch._dynamo.decorators.mark_unbacked
        mark(tensor, [0, 1], hint_override=8)
        mark(tensor, (0,))
        self.assertEqual(tensor._dynamo_unbacked_indices, {0, 1})
        self.assertEqual(tensor._dynamo_hint_overrides, {})
        with self.assertRaisesRegex(AssertionError, "Expected index"):
            mark(tensor, "0")

    def test_unbacked_compiler_constraints_fail_before_annotation(self):
        mark = torch._dynamo.decorators.mark_unbacked
        for options in ({"strict": True}, {"specialize_on": []},
                        {"shape_id": "batch"}, {"min": 2}, {"max": 8}):
            with self.subTest(options=options):
                tensor = torch.zeros((2, 3), device="cpu")
                with self.assertRaisesRegex(NotImplementedError, "Dynamo"):
                    mark(tensor, 0, **options)
                self.assertFalse(hasattr(tensor, "_dynamo_unbacked_indices"))

    def test_compiler_callables_are_independently_importable(self):
        compiler = importlib.import_module(
            "jittor.compat.torch.installers.compiler")
        for name in ("compile", "script", "trace"):
            with self.subTest(name=name):
                implementation = getattr(compiler, name)
                self.assertTrue(callable(implementation))
                self.assertEqual(implementation.__name__, name)

    def test_inductor_cache_import_is_explicitly_unsupported_on_use(self):
        from torch._inductor.utils import fresh_cache
        compiler = importlib.import_module("jittor.compat.torch.installers.compiler")
        self.assertIs(fresh_cache, compiler._api_inductor_fresh_cache)
        with self.assertRaisesRegex(NotImplementedError, "Inductor cache isolation"):
            with fresh_cache():
                self.fail("unsupported Inductor context must never enter")
        utils = importlib.import_module("torch._inductor.utils")
        self.assertFalse(hasattr(utils, "unimplemented_analysis"))

    def test_public_namespaces_publish_the_same_objects(self):
        compiler = importlib.import_module(
            "jittor.compat.torch.installers.compiler")
        self.assertIs(torch.compile, compiler.compile)
        self.assertIs(torch.jit.script, compiler.script)
        self.assertIs(torch.jit.trace, compiler.trace)
        self.assertIs(torch.jit.script_method, compiler.script_method)
        self.assertIs(torch.jit.trace_module, compiler.trace)

    def test_method_overload_declarations_preserve_eager_dispatch(self):
        from torch.jit import _overload_method

        class Layer:
            @_overload_method
            def forward(self, value: torch.Tensor) -> torch.Tensor:
                pass

            @_overload_method
            def forward(self, value: list[torch.Tensor]) -> torch.Tensor:
                pass

            def forward(self, value):
                return (value[0] if isinstance(value, list) else value) + 1

        value = torch.ones(1)
        self.assertEqual(Layer().forward(value).item(), 2.0)
        self.assertEqual(Layer().forward([value]).item(), 2.0)

    def test_fidelity_report_names_exactly_this_family(self):
        compiler = importlib.import_module(
            "jittor.compat.torch.installers.compiler")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        records = tuple(
            fidelity.fidelity_of(name) for name in API_NAMES
        )
        self.assertEqual(tuple(record.api for record in records), API_NAMES)
        self.assertEqual(
            tuple(record.level for record in records),
            (fidelity.Fidelity.APPROXIMATE,) * len(API_NAMES),
        )
        self.assertIs(records[0].implementation, compiler.compile)
        self.assertIs(records[1].implementation, compiler.script)
        self.assertIs(records[2].implementation, compiler.trace)
        self.assertIs(records[3].implementation, compiler.script_method)
        self.assertTrue(all(record.detail for record in records))

    def test_script_method_preserves_eager_binding_and_tensor_operations(self):
        class MoveAxis(torch.jit.ScriptModule):
            @torch.jit.script_method
            def forward(self, x):
                return x.permute(1, 2, 0)

        method = MoveAxis.forward
        self.assertIs(torch.jit.script_method(method), method)
        layer = MoveAxis()
        self.assertIs(layer.forward.__self__, layer)
        self.assertIs(layer.forward.__func__, method)
        x = torch.arange(12, device="cpu").reshape(2, 2, 3)
        self.assertEqual(layer(x).tolist(),
                         [[[0, 6], [1, 7], [2, 8]], [[3, 9], [4, 10], [5, 11]]])
        with self.assertRaises(TypeError):
            torch.jit.script_method(None)

    def test_cpu_passthrough_and_semantic_refusals_are_preserved(self):
        def add_one(value):
            return value + 1

        self.assertIs(torch.compile(add_one), add_one)
        self.assertIs(torch.jit.script(add_one), add_one)
        self.assertIs(torch.jit.trace(add_one, torch.ones(1)), add_one)
        with self.assertRaises(NotImplementedError):
            torch.compile(add_one, fullgraph=True)
        with self.assertRaises(NotImplementedError):
            torch.jit.trace(add_one, torch.ones(1), check_trace=True)
        with _native_jittor.flag_scope(use_cuda=0):
            self.assertEqual(add_one(torch.zeros(1)).item(), 1.0)


if __name__ == "__main__":
    unittest.main()
