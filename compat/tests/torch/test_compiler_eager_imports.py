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
