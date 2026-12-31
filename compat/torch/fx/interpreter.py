"""Executable containers for an FX graph.

``GraphModule`` compiles a graph into a ``forward`` over Jittor ops and
``Interpreter`` executes the graph node by node against a module's state.
"""

from __future__ import absolute_import

import builtins
from operator import attrgetter

import jittor as jt

from .graph import Graph
from .node import map_aggregate, map_arg
from .proxy import Proxy, Tracer


# ---------------------------------------------------------------------------
# GraphModule
# ---------------------------------------------------------------------------


class GraphModule(jt.nn.Module):
    """An ``nn.Module`` that owns a :class:`Graph` and runs it as ``forward``.

    It is a native Jittor module, so it composes with the rest of the shim.
    Attributes referenced by the graph (``call_module`` targets, ``get_attr``
    paths and traced tensor constants) are copied by reference from the module
    that was traced, as torch's FX does.
    """

    def __init__(self, root, graph=None, class_name="GraphModule"):
        super(GraphModule, self).__init__()
        if graph is None:
            graph = getattr(root, "graph", None)
            if graph is None:
                graph = Tracer().trace(root)
        if not isinstance(graph, Graph):
            raise TypeError("graph must be a torch.fx.Graph")
        self.__dict__["_class_name"] = class_name
        self.__dict__["_compiled_forward"] = None
        if isinstance(root, jt.nn.Module):
            self.training = root.training
        elif root is not None and not isinstance(root, dict):
            raise TypeError("root must be an nn.Module or a dict of attributes")

        if root is not None:
            self._copy_referenced_attrs(root, graph)
        self.graph = graph

    def _copy_referenced_attrs(self, root, graph):
        targets = {}
        for node in graph.nodes:
            if node.op not in ("get_attr", "call_module"):
                continue
            target = node.target
            if isinstance(root, dict) and target not in root:
                raise RuntimeError(
                    "Node %s referenced target %s but that target was not "
                    "provided in ``root``!" % (node, target))
            targets[target] = None

        nn = getattr(type(self), "_nn_frontend_owner", jt.nn)
        # Install parents first. A shared module already owns its attributes,
        # so do not re-register its tensors or change the original module.
        for target in sorted(targets, key=lambda name: name.count(".")):
            *prefix, field = target.split(".")
            if isinstance(root, dict):
                value = root[target]
            else:
                value = attrgetter(target)(root)
                if any(".".join(prefix[:i]) in targets
                       for i in range(1, len(prefix) + 1)):
                    continue
            owner = self._ensure_module_path(prefix)
            if owner is None:
                raise RuntimeError("Non-module parent for target %s" % target)
            if isinstance(value, nn.Parameter) and hasattr(owner, "register_parameter"):
                owner.register_parameter(field, value)
            elif isinstance(value, jt.Var) and not isinstance(value, nn.Parameter):
                owner.register_buffer(field, value)
            else:
                setattr(owner, field, value)

    def _ensure_module_path(self, atoms):
        nn = getattr(type(self), "_nn_frontend_owner", jt.nn)
        owner = self
        for atom in atoms:
            child = getattr(owner, atom, None)
            if child is None:
                child = nn.Module()
                setattr(owner, atom, child)
            elif not isinstance(child, jt.nn.Module):
                return None
            owner = child
        return owner

    @property
    def graph(self):
        return self.__dict__.get("_graph")

    @graph.setter
    def graph(self, graph):
        if not isinstance(graph, Graph):
            raise TypeError("graph must be a torch.fx.Graph")
        self.__dict__["_graph"] = graph
        graph.owning_module = self
        self.recompile()

    def _get_name(self):
        return self.__dict__.get("_class_name") or type(self).__name__

    def recompile(self):
        """Regenerate ``forward`` from the current graph."""
        self.__dict__["_compiled_forward"] = None
        if self.__dict__.get("_graph") is None:
            return
        code = self.__dict__["_graph"].python_code(root_module="self")
        globals_ = {"__builtins__": builtins.__dict__}
        globals_.update(code.globals)
        namespace = {}
        exec(code.src, globals_, namespace)
        self.__dict__["_compiled_forward"] = namespace["forward"]
        return code

    @property
    def code(self):
        return self.__dict__["_graph"].python_code(root_module="self").src

    def forward(self, *args, **kwargs):
        compiled = self.__dict__.get("_compiled_forward")
        if compiled is None:
            self.recompile()
            compiled = self.__dict__["_compiled_forward"]
        return compiled(self, *args, **kwargs)

    def add_submodule(self, target, m):
        """Register a module, creating missing parents along the path."""
        *prefix, field = target.split(".")
        owner = self._ensure_module_path(prefix)
        if owner is None:
            return False
        owner.add_module(field, m)
        return True

    def get_submodule(self, target):
        module = self
        if target:
            for atom in target.split("."):
                module = getattr(module, atom)
                if not isinstance(module, jt.nn.Module):
                    raise AttributeError("%s is not an nn.Module" % atom)
        return module

    def delete_submodule(self, target):
        prefix, _, field = target.rpartition(".")
        try:
            owner = self.get_submodule(prefix)
        except AttributeError:
            return False
        if not isinstance(getattr(owner, field, None), jt.nn.Module):
            return False
        delattr(owner, field)
        return True

    def delete_all_unused_submodules(self):
        """Preserve referenced paths and the internals of called modules."""
        used = set()
        for node in self.graph.nodes:
            if node.op not in ("call_module", "get_attr"):
                continue
            path = node.target
            while path:
                used.add(path)
                path = path.rpartition(".")[0]
            if node.op == "call_module":
                try:
                    child = self.get_submodule(node.target)
                except AttributeError:
                    continue
                used.update(node.target + "." + name
                            for name, _ in child.named_modules() if name)
        for name, _ in list(self.named_modules()):
            if name and name not in used:
                self.delete_submodule(name)

    def print_readable(self, print_output=True, include_stride=False,
                       include_device=False, colored=False):
        src = self.code
        if print_output:
            print(src)
        return src

    def __str__(self):
        return self.code


# ---------------------------------------------------------------------------
# Interpreter
# ---------------------------------------------------------------------------


class Interpreter(object):
    """Execute a graph node by node against a module's state.

    ``run`` binds graph placeholders to positional arguments in order, executes
    each node through ``run_node`` (overridable, as DeepSpeed's profiling
    interpreters do) and returns the output value.
    """

    def __init__(self, module, garbage_collect_values=True, graph=None):
        self.module = module
        self.submodules = dict(module.named_modules())
        self.graph = graph if graph is not None else getattr(module, "graph")
        if self.graph is None:
            raise RuntimeError("module has no graph to interpret")
        self.env = {}
        self.name = "Interpreter"
        self.garbage_collect_values = garbage_collect_values
        self.extra_traceback = True
        self.user_to_last_uses = {}
        if garbage_collect_values:
            node_to_last_use = {}
            for node in reversed(self.graph.nodes):
                for input_node in node.all_input_nodes:
                    if input_node not in node_to_last_use:
                        node_to_last_use[input_node] = node
                        self.user_to_last_uses.setdefault(
                            node, []).append(input_node)

    def run(self, *args, initial_env=None, enable_io_processing=True):
        self.env = dict(initial_env) if initial_env is not None else {}
        if enable_io_processing:
            args = self.graph.process_inputs(*args)
        self.args_iter = iter(args)
        for node in self.graph.nodes:
            if node in self.env:
                continue
            try:
                self.env[node] = self.run_node(node)
            except Exception as exc:
                if self.extra_traceback:
                    message = "While executing %s" % node
                    if exc.args:
                        message = "%s\n\n%s" % (exc.args[0], message)
                    exc.args = (message,) + exc.args[1:]
                    if isinstance(exc, KeyError):
                        raise RuntimeError(*exc.args) from exc
                raise
            if self.garbage_collect_values:
                for to_delete in self.user_to_last_uses.get(node, []):
                    self.env.pop(to_delete, None)
            if node.op == "output":
                value = self.env[node]
                return (self.graph.process_outputs(value)
                        if enable_io_processing else value)
        raise RuntimeError("graph has no output node")

    def boxed_run(self, args_list):
        placeholders = [n for n in self.graph.nodes if n.op == "placeholder"]
        if len(args_list) != len(placeholders):
            raise RuntimeError(
                "boxed_run expected %d arguments, got %d"
                % (len(placeholders), len(args_list)))
        env = dict(zip(placeholders, args_list))
        args_list.clear()
        return self.run(initial_env=env)

    def run_node(self, n):
        args, kwargs = self.fetch_args_kwargs_from_env(n)
        if not isinstance(args, tuple):
            raise AssertionError("args must be a tuple")
        if not isinstance(kwargs, dict):
            raise AssertionError("kwargs must be a dict")
        return getattr(self, n.op)(n.target, args, kwargs)

    # -- node ops ---------------------------------------------------------
    def placeholder(self, target, args, kwargs):
        if not isinstance(target, str):
            raise AssertionError("placeholder target must be a string")
        if target.startswith("*"):
            return list(self.args_iter)
        try:
            return next(self.args_iter)
        except StopIteration:
            if args:
                return args[0]
            raise RuntimeError(
                "Expected positional argument for placeholder %r, but one "
                "was not passed in" % (target,))

    def get_attr(self, target, args, kwargs):
        return self.fetch_attr(target)

    def call_function(self, target, args, kwargs):
        if isinstance(target, str):
            raise AssertionError("call_function target must be callable")
        return target(*args, **kwargs)

    def call_method(self, target, args, kwargs):
        if not args:
            raise RuntimeError("call_method node has no receiver")
        receiver, rest = args[0], args[1:]
        return getattr(receiver, target)(*rest, **kwargs)

    def call_module(self, target, args, kwargs):
        return self.fetch_attr(target)(*args, **kwargs)

    def output(self, target, args, kwargs):
        return args[0]

    # -- helpers ----------------------------------------------------------
    def fetch_attr(self, target):
        atoms = str(target).split(".")
        value = self.module
        for index, atom in enumerate(atoms):
            if not hasattr(value, atom):
                raise RuntimeError(
                    "Node referenced nonexistent target %s"
                    % ".".join(atoms[:index + 1]))
            value = getattr(value, atom)
        return value

    def fetch_args_kwargs_from_env(self, n):
        return (self.map_nodes_to_values(n.args, n),
                self.map_nodes_to_values(n.kwargs, n))

    def map_nodes_to_values(self, args, n):
        def load(node):
            if node not in self.env:
                raise RuntimeError(
                    "Node %s referenced nonexistent value %s" % (n, node))
            return self.env[node]
        return map_arg(args, load)


class _TransformerTracer(Tracer):
    def is_leaf_module(self, m, module_qualified_name):
        return True


class Transformer(Interpreter):
    """Interpret nodes symbolically to build a rewritten GraphModule."""

    def __init__(self, module):
        super().__init__(module)
        self.new_graph = Graph()
        self.new_graph.set_codegen(self.graph._codegen)
        self.tracer = _TransformerTracer()
        self.tracer.graph = self.new_graph
        self.tracer.root = module

    def placeholder(self, target, args, kwargs):
        return self.tracer.create_proxy("placeholder", target, args, kwargs)

    def get_attr(self, target, args, kwargs):
        return self.tracer.create_proxy("get_attr", target, args, kwargs)

    def call_function(self, target, args, kwargs):
        return self.tracer.create_proxy("call_function", target, args, kwargs)

    def call_module(self, target, args, kwargs):
        module = self.fetch_attr(target)
        return self.tracer.call_module(module, module.forward, args, kwargs)

    def transform(self):
        from . import _public_graph_module_class

        result = super().run(enable_io_processing=False)
        if result is not None:
            output = map_aggregate(
                result, lambda value: value.node if isinstance(value, Proxy) else value)
            node = self.new_graph.output(output)
            node.meta.update(self.graph.output_node().meta)
        return _public_graph_module_class()(self.module, self.new_graph)
