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
