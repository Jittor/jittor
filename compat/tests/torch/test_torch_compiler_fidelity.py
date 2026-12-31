import importlib
import unittest

import torch
import jittor as _native_jittor


API_NAMES = ("torch.compile", "torch.jit.script", "torch.jit.trace", "torch.jit.script_method")


class TestTorchCompilerFidelity(unittest.TestCase):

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
        self.assertIs(torch.jit.trace_module, compiler.trace_module)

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

    def test_dynamo_config_aliases_and_warn_once_dedup(self):
        import pickle
        import warnings
        from jittor.compat.torch.installers.compiler import _DynamoConfig

        cfg = _DynamoConfig(recompile_limit=8, accumulated_recompile_limit=256)
        self.assertIs(type(torch._dynamo.config), _DynamoConfig)
        cfg.cache_size_limit = 43
        self.assertEqual(cfg.recompile_limit, 43)
        cfg.accumulated_cache_size_limit = 99
        self.assertEqual(cfg.accumulated_recompile_limit, 99)
        self.assertEqual(pickle.loads(pickle.dumps(cfg)).cache_size_limit, 43)

        msg = "jittor_warn_once_probe_unique_msg"
        torch._dynamo.utils.warn_once_cache.discard(msg)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch._dynamo.utils.warn_once(msg)
            torch._dynamo.utils.warn_once(msg)
        self.assertEqual([str(w.message) for w in caught], [msg])

    def test_cpp_extension_cuda_home_none_when_cpu_only(self):
        import sys
        import types
        from unittest import mock
        from jittor.compat.shim.cpp_extension import torch_utils

        fake_torch = types.SimpleNamespace(
            version=types.SimpleNamespace(cuda=None),
            cuda=types.SimpleNamespace(_is_compiled=lambda: False),
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            mod = torch_utils.make_cpp_extension_module()
        self.assertIsNone(mod.CUDA_HOME)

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
