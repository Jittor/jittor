"""Inference-only FX capture and functionalization of opaque custom operators.

This compiler captures a registered dispatcher call, not its opaque kernel's
Python body. Dynamic tensor extents remain runtime inputs to that call. The
fixed FX graph is lowered to pure SSA plus HOPs, then its explicit mutation
outputs are committed. This is not a general Python/AOTAutograd compiler.
"""
from .auto_functionalize import _check_tensor, _contract
from .functionalization import functionalize_graph, _inputs
from .library_schema import _validate_value
from .python_dispatch import TorchDispatchMode, _get_current_dispatch_mode


class _Capture(TorchDispatchMode):
    def __init__(self, op, graph):
        super().__init__()
        self.op, self.graph, self.calls = op, graph, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        from .fx.proxy import Proxy
        from .opcheck import _map
        if func is not self.op or self.calls:
            raise NotImplementedError("inference capture expects one owned dispatcher operator")
        self.calls += 1
        unwrap = lambda x: x.node if isinstance(x, Proxy) else x
        node = self.graph.call_function(func, _map(args, unwrap), _map(kwargs or {}, unwrap))
        _, _, returns, _ = _contract(func)
        return Proxy(node) if returns else None


class CompiledOperator:
    """One captured, functionalized FX artifact with runtime shape guards.

    Rank, dtype and scalar arguments are specialized. For dynamic=True every
    positive tensor dimension is an independent runtime dimension; the opaque
    operator owns relationships among dimensions. No example Tensor or value
    is retained in the graph, and no graph recapture occurs at execution.
    """
    def __init__(self, op, args, kwargs, dynamic):
        import torch
        from .fx.proxy import Proxy
        if type(dynamic) is not bool:
            raise TypeError("dynamic must be a bool")
        if _get_current_dispatch_mode() is not None:
            raise NotImplementedError("inference capture does not compose dispatch modes")
        self.signature, self.specs, returns, mutable = _contract(op)
        if len(returns) > 1:
            raise NotImplementedError("inference compiler supports void or one Tensor output")
        forbidden = (torch.Tag.dynamic_output_shape, torch.Tag.data_dependent_output,
                     torch.Tag.inplace_view, torch.Tag.nondeterministic_seeded)
        if any(tag in op._tags for tag in forbidden):
            raise NotImplementedError("inference capture cannot lower data-dependent or random effects")
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        _inputs(tuple(bound.arguments.values()))
        self.op, self.schema, self.dynamic = op, str(op._schema), dynamic
        self.tensor_names, self.tensor_specs, self.constants = [], {}, {}
        graph = torch.fx.Graph()
        symbolic = {}
        for name, value in bound.arguments.items():
            _validate_value(value, self.specs[name], torch)
            if isinstance(value, torch.Tensor):
                physical = _check_tensor(value, torch)[:2]
                self.tensor_names.append(name)
                self.tensor_specs[name] = (value.dtype, tuple(value.shape), tuple(value.stride()), physical)
                symbolic[name] = Proxy(graph.placeholder(name))
            else:
                self.constants[name] = value
                symbolic[name] = value
        if not self.tensor_names:
            raise NotImplementedError("inference capture requires real Tensor inputs")
        capture = _Capture(op, graph)
        with capture:
            output = op(**symbolic)
        if capture.calls != 1:
            raise RuntimeError("registered dispatcher call was not captured")
        graph.output(output.node if isinstance(output, Proxy) else output)
        self.captured_graph = torch.fx.GraphModule({}, graph, "CapturedOperator")
        self.graph_module = functionalize_graph(self.captured_graph)
        self.capture_count = capture.calls
        self.symbolic_dimensions = {
            name: tuple(name + "_d" + str(index) for index in range(len(spec[1])))
            for name, spec in self.tensor_specs.items()
        } if dynamic else {}
        expected = tuple(index for index, name in enumerate(self.tensor_names) if name in mutable)
        if self.graph_module.mutated_input_indices != expected:
            raise RuntimeError("compiled mutation outputs disagree with schema")

    def __call__(self, *args, **kwargs):
        import torch
        if str(self.op._schema) != self.schema:
            raise RuntimeError("compiled operator schema changed")
        if _get_current_dispatch_mode() is not None:
            raise NotImplementedError("compiled inference does not compose dispatch modes")
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        for name, value in bound.arguments.items():
            _validate_value(value, self.specs[name], torch)
            if name not in self.tensor_specs:
                original = self.constants[name]
                if type(value) is not type(original) or value != original:
                    raise RuntimeError("compiled scalar/optional argument changed: " + name)
                continue
            physical = _check_tensor(value, torch)[:2]
            dtype, shape, strides, captured_device = self.tensor_specs[name]
            if physical != captured_device:
                raise RuntimeError("compiled physical backend/ordinal guard failed: " + name)
            if value.dtype != dtype or len(value.shape) != len(shape):
                raise RuntimeError("compiled dtype/rank guard failed: " + name)
            if not self.dynamic and (tuple(value.shape) != shape or tuple(value.stride()) != strides):
                raise RuntimeError("compiled static shape/stride guard failed: " + name)
        tensors = tuple(bound.arguments[name] for name in self.tensor_names)
        # The functional graph validates cross-input aliases before any kernel.
        outputs, updates = self.graph_module(*tensors)
        indices = self.graph_module.mutated_input_indices
        if not isinstance(updates, tuple) or len(updates) != len(indices):
            raise RuntimeError("compiled graph returned the wrong mutation output count")
        for index, update in zip(indices, updates):
            target = tensors[index]
            if tuple(update.shape) != tuple(target.shape) or update.dtype != target.dtype:
                raise RuntimeError("compiled mutation metadata differs from its destination")
        # Jittor's FX operations build lazy expressions. Compute every result
        # before the first external storage write: a later update or returned
        # Tensor may still read a caller input changed by an earlier copy-back.
        # This is a targeted execution barrier, not a host readback/global sync.
        import jittor as jt
        pending = list(updates)
        if isinstance(outputs, torch.Tensor):
            pending.append(outputs)
        jt.sync(pending, False, False)
        from .tensor_placement import real_tensor_device
        for index, update in zip(indices, updates):
            if real_tensor_device(update, torch) != real_tensor_device(tensors[index], torch):
                raise RuntimeError("compiled mutation physical device differs from its destination")
        with torch.no_grad():
            for index, update in zip(indices, updates):
                tensors[index].copy_(update)
        return outputs


def compile_operator(op, args, kwargs=None, *, dynamic=True):
    """Capture once and return an executable guarded inference FX artifact."""
    return CompiledOperator(op, args, kwargs or {}, dynamic)
