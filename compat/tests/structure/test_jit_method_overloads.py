"""Stdlib declaration contracts; no tensor library import or tensor execution."""

import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
PATH = ROOT / 'compat/torch/jit_overloads.py'


def owner():
    name = '_isolated_jit_method_contract_source'
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class MetadataNamespace:
    def __init__(self, api):
        self.jit = SimpleNamespace(_overload_method=api._overload_method)


class MethodDeclarations(unittest.TestCase):
    def setUp(self):
        self.api = owner()
        self.namespace = MetadataNamespace(self.api)

    def test_pass_and_ellipsis_are_real_registered_objects(self):
        api = self.api
        namespace = self.namespace
        with patch.dict(globals(), {'torch': namespace}):

            class Contract:
                @api._overload_method
                def forward(self, value: int) -> int:
                    pass

                @api._overload_method
                def forward(self, value: str) -> str: ...
                def forward(self, value):
                    return value + 9 if isinstance(value, int) else value.upper()

            overloads = api._get_overloaded_methods(Contract.forward, Contract)
            self.assertEqual(len(overloads), 2)
            self.assertEqual([f.__annotations__['value'] for f in overloads], [int, str])
            self.assertEqual(Contract().forward(4), 13)
            self.assertTrue(all(function is not Contract.forward for function in overloads))
            self.assertIs(overloads, api._get_overloaded_methods(Contract.forward, Contract))

    def test_nonempty_body_rejected_before_any_state_registration(self):
        api = self.api
        namespace = self.namespace
        with patch.dict(globals(), {'torch': namespace}):
            with self.assertRaisesRegex(RuntimeError, 'Only `pass`'):

                class Invalid:
                    @api._overload_method
                    def forward(self, value):
                        return value + 1

        self.assertFalse(hasattr(namespace.jit, api._STATE_ATTRIBUTE))

    def test_distinct_source_line_same_class_name_is_rejected(self):
        api = self.api
        namespace = self.namespace
        with patch.dict(globals(), {'torch': namespace}):

            class Conflict:
                @api._overload_method
                def run(self, value: int) -> int:
                    pass

                def run(self, value):
                    return value

            with self.assertRaisesRegex(RuntimeError, 'two different classes'):

                class Conflict:
                    @api._overload_method
                    def run(self, value: str) -> str:
                        pass

    def test_namespace_state_isolated_and_existing_state_is_retained(self):
        first, second = MetadataNamespace(self.api), MetadataNamespace(self.api)
        a, b = self.api._registry(first.jit), self.api._registry(second.jit)
        self.assertIsNot(a, b)
        self.assertIs(a, self.api._registry(first.jit))
        self.assertEqual(a.methods, {})
        self.assertEqual(b.methods, {})

    def test_source_unavailable_warns_but_registers_input_identity(self):
        api = self.api
        namespace = self.namespace

        def declaration(self, value):
            pass

        with patch.dict(globals(), {'torch': namespace}), patch.object(
            api.inspect, 'getsource', side_effect=OSError('source unavailable')
        ):
            with self.assertWarnsRegex(UserWarning, 'Unable to retrieve source'):
                actual = api._overload_method(declaration)
        self.assertIs(actual, declaration)
        state = api._registry(namespace.jit)
        self.assertIn(declaration, next(iter(next(iter(state.methods.values())).values())))

    def test_missing_query_and_invalid_registry_owner(self):
        registry = self.api.MethodOverloadRegistry()
        self.assertIsNone(registry.get(lambda: None, object))
        self.assertIsNone(self.api._get_overloaded_methods(object(), object))
        setattr(self.namespace.jit, self.api._STATE_ATTRIBUTE, object())
        with self.assertRaisesRegex(RuntimeError, 'ownership changed'):
            self.api._registry(self.namespace.jit)

    def test_installer_binds_one_canonical_module_function(self):
        tree = ast.parse((ROOT / 'compat/torch/installers/compiler.py').read_bytes())
        imports = [
            node
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == 'jit_overloads'
        ]
        self.assertTrue(
            any(any(alias.name == '_overload_method' for alias in node.names) for node in imports)
        )
        assigned = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Attribute) and target.attr == '_overload_method'
                for target in node.targets
            )
        ]
        self.assertEqual(len(assigned), 1)
        self.assertIsInstance(assigned[0], ast.Name)
        self.assertEqual(assigned[0].id, '_api_jit_overload_method')
        self.assertEqual(
            self.api._overload_method.__module__, '_isolated_jit_method_contract_source'
        )



    def test_ambiguous_multi_frontend_rejected_and_bind_namespace_isolates(self):
        api = self.api
        ns_a = MetadataNamespace(api)
        ns_b = MetadataNamespace(api)
        with patch.dict(globals(), {'torch': ns_a}), patch.dict(sys.modules, {'torch': ns_b}):
            with self.assertRaisesRegex(RuntimeError, 'Ambiguous torch.jit namespace'):
                class Ambiguous:
                    @api._overload_method
                    def step(self, x: int) -> int:
                        pass

        ov_a, get_a = api.bind_namespace(ns_a.jit)
        ov_b, get_b = api.bind_namespace(ns_b.jit)
        with patch.dict(globals(), {'torch': ns_b}), patch.dict(sys.modules, {'torch': ns_b}):
            alias_dec = ov_a

            class Isolated:
                @alias_dec
                def step(self, x: int) -> int:
                    pass

                def step(self, x):
                    return x

            self.assertEqual(len(get_a(Isolated.step, Isolated)), 1)
            self.assertIsNone(get_b(Isolated.step, Isolated))

if __name__ == '__main__':
    unittest.main()
