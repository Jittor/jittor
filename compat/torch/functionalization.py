"""Mutation/alias lowering for an already captured, bounded CPU FX graph.

The emitted graph contains pure tensor operations and opaque custom-op HOPs.
It returns (original_outputs, updated_inputs), with updates in the order given
by ``mutated_input_indices``. It does not commit input writes, trace Python,
claim torch.func compatibility, or implement dynamic AOT/autograd compilation.
"""
import operator

from .auto_functionalize import _check_tensor, _contract, auto_functionalized


def _inputs(values):
    import torch
    storage = set()
    devices = set()
    for value in values:
        if isinstance(value, torch.Tensor):
            key = _check_tensor(value, torch)
            if key in storage:
                raise NotImplementedError("functional graph aliased external inputs are unsupported")
            storage.add(key)
            devices.add(key[:2])
            if len(devices) > 1:
                raise NotImplementedError("functional graph mixed physical devices are unsupported")
        elif value is not None and type(value) not in (int, float, bool):
            raise NotImplementedError("functional graph inputs must be ordinary CPU tensors or scalars")


def _basic_index(key):
    values = key if isinstance(key, tuple) else (key,)
    if not all(type(x) is int or isinstance(x, slice) and
               all(y is None or type(y) is int for y in (x.start, x.stop, x.step)) and
               x.step in (None, 1) for x in values):
        raise NotImplementedError("functional graph supports only basic unit-step slices")


def _read_view(value, kind, arguments):
    if kind == "getitem":
        _basic_index(arguments[0])
        return value[arguments[0]]
    if kind in ("view", "reshape"):
        if not value.is_contiguous():
            raise NotImplementedError("functional graph reshape/view requires a contiguous source")
        return value.view(*arguments)
    return getattr(value, kind)(*arguments)


def _write_view(base, value, kind, arguments):
    if kind == "getitem":
        import jittor as jt
        _basic_index(arguments[0])
        # Public Jittor setitem is an expression, not Var.__setitem__/assign.
        return jt.setitem(base, arguments[0], value)
    if kind in ("view", "reshape"):
        return value.reshape(tuple(base.shape))
    if kind == "transpose":
        return value.transpose(*arguments)
    dims = arguments[0] if len(arguments) == 1 and isinstance(arguments[0], (list, tuple)) else arguments
    ndim = len(dims)
    dims = tuple(x % ndim for x in dims)
    return value.permute(*(dims.index(axis) for axis in range(ndim)))


def _updated(target, result):
    if tuple(target.shape) != tuple(result.shape) or target.dtype != result.dtype:
        raise RuntimeError("functional graph mutation changes shape or dtype")
    return result


def _mutation(kind, target, arguments, keywords):
    import torch
    kwargs = dict(keywords)
    if kind == "copy_":
        if kwargs or len(arguments) != 1:
            raise NotImplementedError("functional graph copy_ options are unsupported")
        source = arguments[0]
        if not isinstance(source, torch.Tensor):
            raise TypeError("copy_ expects a Tensor")
        result = source.to(dtype=target.dtype).expand(tuple(target.shape)).clone()
    elif kind == "zero_":
        if arguments or kwargs:
            raise TypeError("zero_ takes no arguments")
        result = torch.zeros_like(target)
    else:
        result = getattr(target, kind[:-1])(*arguments, **kwargs)
    return _updated(target, result)


def _custom(op, names, values):
    return auto_functionalized(op, **dict(zip(names, values)))


class _Reference:
    def __init__(self, root, path=()):
        self.root, self.path = root, path


def functionalize_graph(module):
    """Lower declared mutations and basic view aliases in a real FX graph.

    Supported input graphs use tensor/scalar placeholders, basic views,
    arithmetic, copy_/zero_/add_/sub_/mul_/div_, and schema-qualified mutable
    custom operators. External input aliases, autograd, module state, arbitrary
    Python callables, metadata mutations and unsupported indexing are refused.
    Graph construction never executes a kernel or edits the source graph.
    """
    import torch
    from .fx.node import Node, map_arg
    graph = torch.fx.Graph()
    source = module.graph
    source.lint()
    if not list(source.nodes) or list(source.nodes)[-1].op != "output":
        raise ValueError("functional graph needs one terminal output")
    references, current, inputs, changed, attributes = {}, {}, [], set(), {}
    views = {"view", "reshape", "transpose", "permute"}
    mutations = {"add_", "sub_", "mul_", "div_", "copy_", "zero_"}
    methods = {"add", "sub", "mul", "div", "neg", "clone", "sqrt", "rsqrt", "mean", "sum"}
    functions = {operator.add, operator.sub, operator.mul, operator.truediv, operator.neg,
                 torch.add, torch.sub, torch.mul, torch.div, torch.sqrt, torch.rsqrt}

    def read(reference):
        result = current[reference.root]
        for kind, arguments in reference.path:
            result = graph.call_function(_read_view, (result, kind, arguments))
        return result

    def resolve(value):
        return map_arg(value, lambda node: read(references[node]))

    def save(node, result):
        references[node] = _Reference(node)
        current[node] = result

    def write(reference, result):
        parents = [current[reference.root]]
        for kind, arguments in reference.path[:-1]:
            parents.append(graph.call_function(_read_view, (parents[-1], kind, arguments)))
        for parent, (kind, arguments) in reversed(list(zip(parents, reference.path))):
            result = graph.call_function(_write_view, (parent, result, kind, arguments))
        current[reference.root] = result
        changed.add(reference.root)

    def view(node, base, kind, arguments):
        if not isinstance(base, Node):
            raise NotImplementedError("functional graph view needs a graph tensor")
        # Symbolic index/view parameters need separate runtime constraints.
        if any(isinstance(x, Node) for x in node.all_input_nodes if x is not base):
            raise NotImplementedError("functional graph symbolic view parameters are unsupported")
        if kind == "getitem":
            _basic_index(arguments[0])
        parent = references[base]
        references[node] = _Reference(parent.root, (*parent.path, (kind, arguments)))

    started = False
    for node in source.nodes:
        if node.op == "placeholder":
            if started:
                raise NotImplementedError("functional graph placeholders must precede operators")
            # The existing FX code generator does not implement defaulted
            # signatures. Refuse explicit defaults rather than dropping them.
            if node.args or node.meta.get("default_value") is not None:
                raise NotImplementedError("functional graph placeholder defaults are unsupported")
            result = graph.placeholder(node.target, type_expr=node.type)
            result.meta = dict(node.meta)
            save(node, result)
            inputs.append(node)
            continue
        if not started:
            graph.call_function(_inputs, (tuple(current[x] for x in inputs),))
            started = True
        if node.op == "output":
            mutated = tuple(index for index, value in enumerate(inputs) if value in changed)
            graph.output((resolve(node.args[0]), tuple(current[inputs[index]] for index in mutated)))
            continue
        if "out" in node.kwargs and not (node.op == "call_function" and hasattr(node.target, "_schema")):
            raise NotImplementedError("functional graph out= writes need explicit mutation schemas")
        if node.op == "call_method" and node.target in views:
            if node.kwargs:
                raise NotImplementedError("functional graph view keyword arguments are unsupported")
            view(node, node.args[0], node.target, node.args[1:])
        elif node.op == "call_function" and node.target is operator.getitem:
            view(node, node.args[0], "getitem", node.args[1:])
        elif node.op == "call_method" and node.target in mutations:
            target = references[node.args[0]]
            result = graph.call_function(_mutation, (node.target, read(target),
                         resolve(node.args[1:]), tuple((key, resolve(value)) for key, value in node.kwargs.items())))
            write(target, result)
            references[node] = target
        elif node.op == "call_method" and node.target in methods:
            save(node, graph.call_method(node.target, resolve(node.args), resolve(node.kwargs)))
        elif node.op == "call_function" and node.target in functions:
            save(node, graph.call_function(node.target, resolve(node.args), resolve(node.kwargs)))
        elif node.op == "call_function" and hasattr(node.target, "_schema"):
            signature, specs, returns, mutable = _contract(node.target)
            bound = signature.bind(*node.args, **node.kwargs)
            bound.apply_defaults()
            roots = []
            for name in mutable:
                value = bound.arguments[name]
                if value is not None:
                    if not isinstance(value, Node):
                        raise NotImplementedError("mutable custom argument must be a graph tensor")
                    root = references[value].root
                    if root in roots:
                        raise NotImplementedError("custom mutable arguments alias one graph root")
                    roots.append(root)
            # The HOP itself refuses read/write aliases before kernel execution.
            attr = "custom_op_" + str(len(attributes))
            attributes[attr] = node.target
            result = graph.call_function(_custom, (graph.get_attr(attr), tuple(bound.arguments),
                                                   tuple(resolve(x) for x in bound.arguments.values())))
            output_count = max(1, len(returns))
            for index, name in enumerate(mutable):
                value = bound.arguments[name]
                if value is not None:
                    update = graph.call_function(operator.getitem, (result, output_count + index))
                    write(references[value], update)
            if len(returns) > 1:
                raise NotImplementedError("functional graph tuple custom outputs need typed tuple nodes")
            save(node, graph.call_function(operator.getitem, (result, 0)))
        else:
            raise NotImplementedError("unsupported functional graph node: " + str(node.op) + " " + str(node.target))
    graph.lint()
    # Runtime validation must survive normal FX dead-code elimination.
    from .fx.node import _side_effectful_functions
    _side_effectful_functions.add(_inputs)
    result = torch.fx.GraphModule(attributes, graph, "FunctionalizedGraph")
    result.mutated_input_indices = mutated
    return result
