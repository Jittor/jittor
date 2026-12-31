"""CPU contracts for FX graph construction, rewriting and generated forwards."""

import operator
import unittest

import torch
import torch.fx as fx
import torch.nn.functional as F


class BufferModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.linear.weight.data.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        self.linear.bias.data.copy_(torch.tensor([0.5, -0.5]))
        self.register_buffer("scale", torch.tensor([2.0, 3.0]))
        self.const = torch.tensor([1.0, 1.0])

    def forward(self, x):
        return self.linear(x) * self.scale + self.const


class TestGraphContracts(unittest.TestCase):
    def test_trace_preserves_state_and_sharing(self):
        model = BufferModel().eval()
        params = {"linear.weight", "linear.bias"}
        self.assertEqual(set(dict(model.named_buffers())), {"scale"})
        self.assertEqual(set(dict(model.named_parameters())), params)
        self.assertEqual(set(model.state_dict()), params | {"scale"})
        gm = fx.symbolic_trace(model)
        self.assertFalse(gm.training)
        self.assertIs(gm.linear, model.linear)
        self.assertIs(gm.scale, model.scale)
        self.assertIs(gm.const, model.const)
        self.assertEqual(set(dict(gm.named_buffers())), {"scale", "const"})
        self.assertEqual(set(dict(gm.named_parameters())), params)
        self.assertEqual(set(gm.state_dict()), params | {"scale", "const"})
        self.assertEqual(gm(torch.ones(2, 2)).tolist(), [[8.0, 20.5]] * 2)

    def test_constant_becomes_persistent_buffer(self):
        gm = fx.symbolic_trace(
            lambda x: x + torch.tensor([2.0, 2.0], dtype=torch.float64))
        names = ["_tensor_constant0"]
        self.assertEqual([n.target for n in gm.graph.nodes if n.op == "get_attr"], names)
        self.assertEqual(list(dict(gm.named_buffers())), names)
        self.assertEqual(list(gm.named_parameters()), [])
        self.assertEqual(list(gm.state_dict()), names)
        self.assertEqual(gm(torch.ones(2)).dtype, torch.float64)

    def test_dotted_targets_and_missing_roots(self):
        graph = fx.Graph()
        x = graph.placeholder("x")
        weight = graph.get_attr("m.weight")
        graph.output(graph.call_function(operator.add, (x, weight)))
        with self.assertRaisesRegex(RuntimeError, "referenced target m.weight"):
            fx.GraphModule({}, graph)
        with self.assertRaises(AttributeError):
            fx.GraphModule(torch.nn.Module(), graph)
        param = torch.nn.Parameter(torch.ones(2, 2))
        gm = fx.GraphModule({"m.weight": param, "unused": 42}, graph)
        self.assertFalse(hasattr(gm, "unused"))
        self.assertIsInstance(gm.m, torch.nn.Module)
        self.assertIs(dict(gm.named_parameters())["m.weight"], param)
        self.assertEqual(gm(torch.ones(2, 2)).tolist(), [[2.0, 2.0]] * 2)
        gm.graph.lint()

    def test_private_parameter_and_missing_attribute(self):
        graph = fx.Graph()
        graph.output(graph.get_attr("_weight"))
        weight = torch.nn.Parameter(torch.ones(1))
        gm = fx.GraphModule({"_weight": weight}, graph)
        self.assertIs(dict(gm.named_parameters())["_weight"], weight)
        self.assertIs(gm(), weight)
        gm._weight = None
        with self.assertRaisesRegex(RuntimeError, "nonexistent attribute"):
            gm.graph.lint()

    def test_lint_rejects_non_module_and_missing_target(self):
        graph = fx.Graph()
        x = graph.placeholder("x")
        graph.call_module("not_a_module", (x,))
        graph.output(x)
        with self.assertRaisesRegex(RuntimeError, "referenced target not_a_module"):
            fx.GraphModule({}, graph)
        gm = fx.GraphModule({"not_a_module": 42}, graph)
        with self.assertRaisesRegex(RuntimeError, "does not reference an nn.Module"):
            gm.graph.lint()
        del gm.not_a_module
        with self.assertRaises(RuntimeError):
            gm.graph.lint()

    def test_recompile_and_submodule_lifecycle(self):
        gm = fx.GraphModule({}, fx.Graph())
        code = gm.recompile()
        self.assertEqual(type(code).__name__, "PythonCode")
        self.assertEqual(code.src, gm.code)
        self.assertIs(gm.add_submodule("m", torch.nn.Linear(2, 2)), True)
        replacement = torch.nn.Linear(2, 2)
        self.assertIs(gm.add_submodule("m", replacement), True)
        self.assertIs(gm.m, replacement)
        self.assertIs(gm.add_submodule("m.weight.bad", torch.nn.ReLU()), False)
        self.assertIs(gm.delete_submodule("m.weight"), False)
        self.assertIs(gm.delete_submodule("m"), True)
        self.assertIs(gm.delete_submodule("m"), False)
        self.assertIs(gm.delete_submodule("m.child"), False)

    def test_prune_preserves_called_children_and_get_attr_parents(self):
        graph = fx.Graph()
        x = graph.placeholder("x")
        scale = graph.get_attr("state.scale")
        y = graph.call_module("block", (x,))
        graph.output(graph.call_function(operator.mul, (y, scale)))
        block = torch.nn.Sequential(torch.nn.ReLU())
        gm = fx.GraphModule({"block": block, "state.scale": torch.ones(2)}, graph)
        self.assertTrue(gm.add_submodule("state.unused", torch.nn.ReLU()))
        self.assertTrue(gm.add_submodule("extra.child", torch.nn.ReLU()))
        self.assertIsNone(gm.delete_all_unused_submodules())
        self.assertFalse(hasattr(gm, "extra"))
        self.assertFalse(hasattr(gm.state, "unused"))
        self.assertIs(gm.block, block)
        self.assertIn("block.0", dict(gm.named_modules()))
        self.assertIn("state.scale", dict(gm.named_buffers()))
        self.assertEqual(gm(torch.tensor([-1.0, 2.0])).tolist(), [0.0, 2.0])

    def test_erase_node_detaches_inputs(self):
        g = fx.Graph()
        x = g.placeholder("x")
        y = g.call_function(operator.neg, (x,))
        with self.assertRaises(RuntimeError):
            g.erase_node(x)
        with self.assertRaises(RuntimeError):
            fx.Graph().erase_node(y)
        self.assertIsNone(g.erase_node(y))
        with self.assertWarnsRegex(UserWarning, "already erased"):
            self.assertIsNone(g.erase_node(y))
        self.assertEqual(list(x.users), [])
        self.assertEqual(list(g.nodes), [x])

    def test_map_arg_names_and_call_defaults(self):
        g = fx.Graph()
        a, b, c = [g.placeholder(s) for s in ("x", "x", "x_1")]
        self.assertEqual([a.name, b.name, c.name], ["x", "x_1", "x_2"])
        value = {1: a, 2: {3: a}, a: 1}
        self.assertEqual(fx.node.map_arg(value, lambda n: b), {1: b, 2: {3: b}, a: 1})
        node = g.call_function(operator.add, kwargs={"x": a}, name="custom")
        self.assertEqual((node.op, node.name, node.args), ("call_function", "custom", ()))
        self.assertEqual(node.all_input_nodes, [a])
        self.assertEqual(dict(node.kwargs), {"x": a})
        self.assertEqual(g.call_method("sum").args, ())
        g.output(c)
        g.lint()


class TestDeadCode(unittest.TestCase):
    def test_registered_effects_and_setitem_survive(self):
        def custom_effect(x):
            return x + 1

        effects = fx.node._side_effectful_functions
        self.assertNotIn(custom_effect, effects)
        self.addCleanup(effects.discard, custom_effect)
        self.assertIs(fx.has_side_effect(custom_effect), custom_effect)
        self.assertIn(custom_effect, effects)
        with self.assertRaises(TypeError):
            fx.has_side_effect(custom_effect, None)

        g = fx.Graph()
        x = g.placeholder("x")
        lst = g.placeholder("lst")
        write = g.call_function(operator.setitem, (lst, 0, x))
        check = g.call_function(torch._assert, (x, "positive"))
        effect = g.call_function(custom_effect, (x,))
        dead = g.call_function(operator.neg, (x,))
        g.call_function(operator.mul, (dead, 2))
        out = g.output(x)
        self.assertEqual([n.is_impure() for n in (write, check, effect, dead)],
                         [True, True, True, False])
        self.assertIs(g.eliminate_dead_code(), True)
        self.assertEqual(list(g.nodes), [x, lst, write, check, effect, out])
        self.assertNotIn(dead, x.users)
        self.assertIs(g.eliminate_dead_code(), False)
        data = [0]
        fx.GraphModule({}, g)(1, data)
        self.assertEqual(data, [1])

    def test_callback_replaces_default_in_reverse_order(self):
        g = fx.Graph()
        x = g.placeholder("x")
        kept = g.call_function(operator.neg, (x,))
        g.call_function(operator.mul, (x, 2))
        g.output(x)
        called = []

        def keep(node):
            called.append(node.name)
            return node is kept or node.op in ("placeholder", "output")

        self.assertIs(g.eliminate_dead_code(is_impure_node=keep), True)
        self.assertEqual(called, ["output", "mul", "neg", "x"])
        self.assertEqual([n.name for n in g.nodes], ["x", "neg", "output"])
        with self.assertRaises(TypeError):
            g.eliminate_dead_code(delete_user_cb=keep)

    def test_random_draws_are_not_dead(self):
        graph = fx.Graph()
        draw = graph.call_function(torch.rand, (2,))
        graph.output(None)
        self.assertIs(draw.is_impure(), True)
        self.assertIs(draw.is_impure(impure_random=False), True)
        self.assertIs(graph.eliminate_dead_code(), False)

    def test_referenced_subgraph_is_recompiled(self):
        child = fx.symbolic_trace(lambda x: -x)
        inner = child.graph
        with inner.inserting_before(list(inner.nodes)[-1]):
            dead = inner.call_function(operator.mul, (list(inner.nodes)[0], 2))
        child.recompile()
        g = fx.Graph()
        g.output(g.get_attr("child"))
        gm = fx.GraphModule({"child": child}, g)
        self.assertIs(gm.graph.eliminate_dead_code(), True)
        self.assertNotIn(dead, list(inner.nodes))
        self.assertNotIn(dead.name, child.code)
        self.assertIs(gm.graph.eliminate_dead_code(), False)

    def test_impure_module_and_decorator(self):
        @fx.has_side_effect
        def record(x):
            return x

        self.addCleanup(fx.node._side_effectful_functions.discard, record)
        g = fx.Graph()
        x = g.placeholder("x")
        g.call_module("m", (x,))
        g.call_function(record, (x,))
        g.call_function(torch._assert_async, (x,))
        g.output(x)
        module = torch.nn.ReLU()
        module._is_impure = True
        gm = fx.GraphModule({"m": module}, g)
        self.assertIs(gm.graph.eliminate_dead_code(), False)
        self.assertIs(g.eliminate_dead_code(lambda n: n.op in ("placeholder", "output")), True)
        self.assertEqual([n.name for n in g.nodes], ["x", "output"])


class TestTransformer(unittest.TestCase):
    def test_run_and_rewrite(self):
        class NegToMul(fx.Transformer):
            def call_function(self, target, args, kwargs):
                if target is operator.neg:
                    return operator.mul(*args, -2.0)
                return super().call_function(target, args, kwargs)

        gm = fx.symbolic_trace(lambda x: -x)
        runner = fx.Transformer(gm)
        result = runner.run(torch.ones(2))
        self.assertIsInstance(result, fx.Proxy)
        self.assertIs(result.node.graph, runner.new_graph)
        self.assertIsInstance(fx.Transformer(gm).transform(), fx.GraphModule)
        rewrite = NegToMul(gm)
        new = rewrite.transform()
        self.assertIsInstance(new, fx.GraphModule)
        self.assertIs(new.graph, rewrite.new_graph)
        self.assertEqual([n.op for n in new.graph.nodes],
                         ["placeholder", "call_function", "output"])
        self.assertIs(list(new.graph.nodes)[1].target, operator.mul)
        new.graph.lint()
        value = torch.tensor([1.0, 2.0])
        self.assertEqual(new(value).tolist(), [-2.0, -4.0])
        self.assertEqual(gm(value).tolist(), [-1.0, -2.0])

    def test_method_rewrite_nested_outputs_and_state(self):
        class Rewrite(fx.Transformer):
            def call_method(self, target, args, kwargs):
                if target == "neg":
                    target = "sigmoid"
                return super().call_method(target, args, kwargs)

        g = fx.Graph()
        x = g.placeholder("x")
        y = g.placeholder("y", default_value=2)
        bias = g.get_attr("bias")
        shifted = g.call_function(operator.add, (x, bias))
        scaled = g.call_function(operator.mul, (shifted, y))
        relu = g.call_module("relu", (scaled,))
        out = g.output((relu, {"nested": [g.call_method("neg", (x,))]}))
        out.meta["tag"] = "preserve"
        gm = fx.GraphModule({"bias": torch.ones(2), "relu": torch.nn.ReLU()}, g)
        new = Rewrite(gm).transform()
        new.graph.lint()
        self.assertIs(new.graph._codegen, g._codegen)
        self.assertEqual(list(new.graph.nodes)[-1].meta["tag"], "preserve")
        self.assertIs(new.relu, gm.relu)
        self.assertIs(dict(new.named_buffers())["bias"], gm.bias)
        x = torch.tensor([-2.0, 1.0])
        result, nested = new(x)
        self.assertEqual(result.tolist(), [0.0, 4.0])
        self.assertEqual(new(x, 3)[0].tolist(), [0.0, 6.0])
        torch.testing.assert_close(nested["nested"][0], x.sigmoid())


def _constant():
    return 3


def _combine(x, scale=1):
    return x * scale


class TestPythonCode(unittest.TestCase):
    def test_keyword_only_traces_execute(self):
        cases = [
            (lambda x: x.sum(dim=1), torch.arange(6.0).reshape(2, 3), [3.0, 12.0]),
            (lambda x: F.relu(input=x), torch.tensor([-1.0, 2.0]), [0.0, 2.0]),
            (lambda x: F.linear(input=x, weight=torch.ones(3, 2), bias=torch.zeros(3)),
             torch.ones(2, 2), [[2.0, 2.0, 2.0]] * 2),
        ]
        for fn, value, expected in cases:
            with self.subTest(expected=expected):
                gm = fx.symbolic_trace(fn)
                gm.graph.lint()
                compile(gm.graph.python_code("self").src, "<fx>", "exec")
                self.assertEqual(gm(value).tolist(), expected)

    def test_manual_calls(self):
        class KeywordModule(torch.nn.Module):
            def forward(self, *, input):
                return F.relu(input)

        g = fx.Graph()
        x = g.placeholder("x")
        relu = g.call_module("relu", kwargs={"input": x})
        scale = g.call_function(_constant)
        scaled = g.call_function(_combine, (relu,), {"scale": scale})
        g.output(g.call_method("sum", (scaled, 1), {"keepdim": True}))
        gm = fx.GraphModule({"relu": KeywordModule()}, g)
        self.assertEqual(gm(torch.tensor([[-1.0, 2.0]])).tolist(), [[6.0]])


if __name__ == "__main__":
    unittest.main()
