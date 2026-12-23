
from _helpers.runtime_policy import preserve_policy as _test_preserve_policy

from _helpers import capability as _test_capability
import unittest

import jittor as jt

from _helpers.operator_reindex_cases import ReindexOpCases


def test_graph_dump_distinguishes_broadcast_and_dense_storage():
    assert not jt.DumpGraphs().nodes_info
    source = jt.ones((2, 3))
    expanded = source.broadcast((7, 2, 3))
    dense = expanded.contiguous()
    jt.sync([expanded, dense], True)
    graph = jt.dump_all_graphs()
    layouts = dict(zip(graph.nodes_info, graph.storage_strides))
    assert tuple(layouts[expanded.debug_msg()]) == (0, 3, 1)
    assert not tuple(layouts[dense.debug_msg()])


class TestReindexOp(ReindexOpCases, unittest.TestCase):
    __test__ = True


@_test_preserve_policy(jt, 'use_cuda')
@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
class TestReindexOpCuda(ReindexOpCases, unittest.TestCase):
    __test__ = True

    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _test_policy_stack = _TestPolicyStack()
        self.addCleanup(_test_policy_stack.close)
        self._previous_use_cuda = jt.introspection.policy.runtime.use_cuda
        _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=1))

    def tearDown(self):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            jt.sync_all()
            _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=self._previous_use_cuda))


if __name__ == "__main__":
    unittest.main()
