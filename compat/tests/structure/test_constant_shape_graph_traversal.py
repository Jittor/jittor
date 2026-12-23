"""The static-shape predicate enumerates producer edges once and preserves errors.

These are Python traversal tests, not a Core build or numeric qualification. The
function is compiled verbatim from its canonical owner without importing Core.
"""
import ast
from pathlib import Path
import unittest


def _predicate():
    path = Path(__file__).resolve().parents[2] / 'torch/installers/tensor/__init__.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == '_is_constant_shape_graph']
    assert len(functions) == 1
    module = ast.Module(body=functions, type_ignores=[])
    namespace = {}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return namespace['_is_constant_shape_graph']


class _Producer:
    def __init__(self, name, inputs=(), *, finished=False, error=None):
        self.name = name
        self.edges = list(inputs)
        self.is_finished = finished
        self.error = error
        self.inputs_calls = 0
        self.input_calls = 0

    def _producer_name(self):
        return self.name

    def _inputs(self):
        self.inputs_calls += 1
        if self.error is not None:
            raise self.error
        return self.edges.copy()

    def _input(self, index):
        self.input_calls += 1
        raise AssertionError('Per-index graph entry must not be used')


class TestConstantShapeGraphTraversal(unittest.TestCase):
    def setUp(self):
        self.predicate = _predicate()

    def test_constant_and_index_leaves_need_no_input_enumeration(self):
        for name in ('array', 'index'):
            with self.subTest(name=name):
                leaf = _Producer(name)
                self.assertTrue(self.predicate(leaf))
                self.assertEqual((leaf.inputs_calls, leaf.input_calls), (0, 0))

    def test_each_supported_producer_uses_one_complete_input_snapshot(self):
        for name in ('unary', 'binary', 'reduce', 'broadcast_to',
                     'getitem', 'reshape', 'contiguous'):
            with self.subTest(name=name):
                owner = _Producer(name, (_Producer('array'), _Producer('index')))
                self.assertTrue(self.predicate(owner))
                self.assertEqual((owner.inputs_calls, owner.input_calls), (1, 0))

    def test_all_producer_edges_including_dependencies_are_examined(self):
        dependency = _Producer('code')
        owner = _Producer('binary', (_Producer('array'), dependency, _Producer('index')))
        self.assertFalse(self.predicate(owner))
        self.assertEqual((owner.inputs_calls, owner.input_calls), (1, 0))

    def test_a_nonconstant_producer_is_not_a_static_shape_graph(self):
        owner = _Producer('code', (_Producer('array'),))
        self.assertFalse(self.predicate(owner))
        self.assertEqual((owner.inputs_calls, owner.input_calls), (0, 0))

    def test_finished_values_remain_ineligible(self):
        for name in ('array', 'binary'):
            with self.subTest(name=name):
                owner = _Producer(name, finished=True)
                self.assertFalse(self.predicate(owner))
                self.assertEqual((owner.inputs_calls, owner.input_calls), (0, 0))

    def test_exact_32_distinct_node_limit_is_preserved(self):
        def chain(size):
            root = _Producer('array')
            for _ in range(size - 1):
                root = _Producer('unary', (root,))
            return root
        self.assertTrue(self.predicate(chain(32)))
        self.assertFalse(self.predicate(chain(33)))

    def test_shared_producer_is_read_only_once(self):
        shared = _Producer('unary', (_Producer('array'),))
        root = _Producer('binary', (shared, shared))
        self.assertTrue(self.predicate(root))
        self.assertEqual(shared.inputs_calls, 1)
        self.assertEqual(root.input_calls + shared.input_calls, 0)

    def test_existing_seen_set_terminates_a_repeated_cycle(self):
        # Preserve the existing duplicate-node rule; this helper is not a DAG
        # validator. Valid Core producer graphs are already DAGs.
        first = _Producer('unary')
        second = _Producer('reshape', (first,))
        first.edges = [second]
        self.assertTrue(self.predicate(first))
        self.assertEqual((first.inputs_calls, second.inputs_calls), (1, 1))
        self.assertEqual(first.input_calls + second.input_calls, 0)

    def test_real_input_api_failures_are_never_interpreted_as_end_of_inputs(self):
        errors = (RuntimeError('input snapshot failed'), MemoryError('allocation failed'),
                  NameError('missing binding'), TypeError('invalid Core input API'))
        for error in errors:
            with self.subTest(error=type(error).__name__):
                owner = _Producer('unary', error=error)
                with self.assertRaises(type(error)) as caught:
                    self.predicate(owner)
                self.assertIs(caught.exception, error)
                self.assertEqual((owner.inputs_calls, owner.input_calls), (1, 0))


if __name__ == '__main__':
    unittest.main()
