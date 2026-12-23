"""Imports shared by eager and compiled execution paths."""
import unittest

import torch


class TestCompilerImports(unittest.TestCase):
    def test_graph_artifacts_are_explicitly_unsupported(self):
        from torch.fx._graph_pickler import GraphPickler, Options
        opts = Options(ops_filter=None, ignore_raw_node=True)
        self.assertTrue(opts.ignore_raw_node)
        with self.assertRaisesRegex(NotImplementedError, "compiled FX graphs"):
            GraphPickler.dumps(torch.fx.Graph(), opts)
        with self.assertRaisesRegex(NotImplementedError, "compiled FX graphs"):
            GraphPickler.loads(b"", None)
        with self.assertRaises(NotImplementedError):
            GraphPickler(None)

    def test_repeated_install_preserves_compiler_modules_and_config(self):
        import importlib
        from jittor.compat import torch as compat
        from jittor.compat.triton import backend
        from torch.utils._triton import has_triton, has_triton_package

        runtime = torch._inductor.runtime
        helpers = runtime.triton_helpers
        config = torch._dynamo.config
        limits = config.recompile_limit, config.accumulated_recompile_limit
        try:
            config.cache_size_limit = 13
            config.accumulated_recompile_limit = 37
            self.assertIs(compat.install(torch), torch)
            self.assertIs(torch._dynamo.config, config)
            self.assertEqual(config.recompile_limit, 13)
            self.assertEqual(config.accumulated_cache_size_limit, 37)
            self.assertIs(torch._inductor.runtime, runtime)
            self.assertIs(importlib.import_module("torch._inductor.runtime"), runtime)
            self.assertIs(importlib.import_module("torch._inductor.runtime.triton_helpers"), helpers)
            self.assertIs(has_triton_package(), backend.real_triton() is not None)
            self.assertIs(has_triton(), backend.is_available())
        finally:
            config.recompile_limit, config.accumulated_recompile_limit = limits

    def test_timing_tracks_normal_and_exceptional_exits(self):
        from torch._dynamo.utils import compilation_time_metrics, dynamo_timed
        key = "eager_import_context"
        before = len(compilation_time_metrics[key])
        with dynamo_timed(key):
            pass
        with self.assertRaisesRegex(ValueError, "unchanged"):
            with dynamo_timed(key, metadata={}):
                raise ValueError("unchanged")
        self.assertEqual(len(compilation_time_metrics[key]), before + 2)
        self.assertTrue(all(v >= 0 for v in compilation_time_metrics[key][-2:]))

    def test_libdevice_resolves_to_triton_only_on_request(self):
        from torch._inductor.runtime import triton_helpers
        with self.assertRaises(AttributeError):
            getattr(triton_helpers, "nonexistent")
        try:
            from triton.language.extra import libdevice
        except ImportError:
            with self.assertRaises(ImportError):
                getattr(triton_helpers, "libdevice")
        else:
            self.assertIs(triton_helpers.libdevice, libdevice)

    def test_dynamo_limits_are_live_aliases_local_to_each_installation(self):
        from jittor.compat.torch.installers.compiler import _DynamoConfig
        import pickle

        first = torch._dynamo.config
        second = _DynamoConfig(recompile_limit=8, accumulated_recompile_limit=256)
        self.assertIs(type(first), type(second))
        for alias, name in (("cache_size_limit", "recompile_limit"),
                            ("accumulated_cache_size_limit", "accumulated_recompile_limit")):
            previous = getattr(first, name)
            setattr(second, alias, 43)
            self.assertEqual(getattr(second, name), 43)
            setattr(second, name, 37)
            self.assertEqual(getattr(second, alias), 37)
            self.assertEqual(getattr(first, name), previous)
            self.assertEqual(getattr(pickle.loads(pickle.dumps(second)), alias), 37)
