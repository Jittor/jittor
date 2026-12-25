"""Recognize the operation order of offset and gated RMSNorm forwards."""
import builtins
import collections as _collections
from functools import lru_cache as _lru_cache
import inspect
import types as _types
from typing import TYPE_CHECKING

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.dispatch import registered_kernel, try_dispatch
from jittor.nn.functional.activation import silu
from ...context import get_install_context
from ...native_api import operation

if TYPE_CHECKING:
    # Match a forward's global torch/activation bindings in the code object.
    import torch
    from torch import nn
    from transformers.activations import ACT2FN


def _reference_norm(self, x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def _reference_offset(self, x):
    output = self._norm(x.float())
    output = output * (1.0 + self.weight.float())
    return output.type_as(x)


def _reference_weighted(self, hidden_states):
    variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    if self.weight.dtype in [torch.float16, torch.bfloat16]:
        hidden_states = hidden_states.to(self.weight.dtype)
    return self.weight * hidden_states


def _reference_gate(self, hidden_states, gate):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    hidden_states = self.weight * hidden_states.to(input_dtype)
    hidden_states = hidden_states * ACT2FN[self.activation](gate.to(torch.float32))
    return hidden_states.to(input_dtype)


def _reference_gate_silu(self, hidden_states, gate=None):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    hidden_states = self.weight * hidden_states.to(input_dtype)
    hidden_states = hidden_states * F.silu(gate.to(torch.float32))
    return hidden_states.to(input_dtype)


def _reference_silu_forward(self, input):
    return nn.functional.silu(input)


class _ReferenceActivationRegistry:
    def __getitem__(self, key):
        content = super().__getitem__(key)
        cls, kwargs = content if isinstance(content, tuple) else (content, {})
        return cls(**kwargs)


@_lru_cache(maxsize=256)
def _code_ops_equal(code, expected):
    if code.co_code == expected.co_code:
        return True
    import dis as _dis
    fn_ops = [(i.opname, type(i.argval), i.argval) for i in _dis.get_instructions(code)]
    ex_ops = [(i.opname, type(i.argval), i.argval) for i in _dis.get_instructions(expected)]
    return fn_ops == ex_ops


def _matches_function(fn, reference, namespace, *, class_owner=None):
    # Compare the stock function's instructions and operands on the running
    # Python version. A decorator, replacement method or changed upstream
    # implementation leaves the original module in charge of the call.
    if type(fn) is not _types.FunctionType or fn.__globals__ is not namespace:
        return False
    code, expected = fn.__code__, reference.__code__
    closure = fn.__closure__
    if class_owner is None:
        if closure is not None:
            return False
    else:
        if not closure or len(closure) != 1 or code.co_freevars != ("__class__",):
            return False
        try:
            if closure[0].cell_contents is not class_owner:
                return False
        except ValueError:
            return False
    if not _code_ops_equal(code, expected):
        return False
    return (fn.__defaults__ == reference.__defaults__ and fn.__kwdefaults__ is None and not code.co_cellvars
            and code.co_consts == expected.co_consts
            and code.co_names == expected.co_names and code.co_varnames == expected.co_varnames
            and code.co_nlocals == expected.co_nlocals
            and code.co_argcount == expected.co_argcount and code.co_flags == expected.co_flags
            and code.co_posonlyargcount == expected.co_posonlyargcount
            and code.co_kwonlyargcount == expected.co_kwonlyargcount
            and getattr(code, "co_exceptiontable", b"") == getattr(expected, "co_exceptiontable", b""))


def _uses_silu(namespace, torch_module):
    # Only known callable semantics may be replaced by the fused gate.
    # Read mappings without invoking a user lookup or constructing a module.
    if (torch_module.nn.functional.silu is not silu
            or registered_kernel('nn.silu', '*') is not None
            or registered_kernel('nn.silu.inference', '*') is not None):
        return False
    from jittor.backends.rocm.kernels import _silu, _silu_inference
    if (registered_kernel('nn.silu', 'rocm') not in (None, _silu)
            or registered_kernel('nn.silu.inference', 'rocm') is not _silu_inference):
        return False
    registry = namespace.get('ACT2FN')
    kind = type(registry)
    if kind in (dict, _collections.OrderedDict):
        return registry.get('silu') is silu
    if (type(kind) is not type or kind.__bases__ != (_collections.OrderedDict,)
            or kind.__getattribute__ is not _collections.OrderedDict.__getattribute__):
        return False
    lookup = vars(kind).get('__getitem__')
    if type(lookup) is not _types.FunctionType:
        return False
    ns = lookup.__globals__
    raw_builtins = ns.get('__builtins__', builtins.__dict__)
    builtins_ns = raw_builtins if type(raw_builtins) is dict else (
        builtins.__dict__ if raw_builtins is builtins else None)
    if (builtins_ns is None
            or not _matches_function(lookup, _ReferenceActivationRegistry.__getitem__, ns, class_owner=kind)
            or any((ns[key] if key in ns else builtins_ns.get(key)) is not builtins.__dict__.get(key)
                   for key in ('isinstance', 'tuple', 'super'))):
        return False
    cls = _collections.OrderedDict.get(registry, 'silu')
    base = torch_module.nn.Module
    # Additional class descriptors, initialization hooks, or a destructor
    # can make constructing and calling the activation observable.
    ordinary_fields = {'__module__', '__doc__', '__qualname__', 'forward',
                       '__firstlineno__', '__static_attributes__', '__annotate__'}
    if (type(cls) is not type or cls.__bases__ != (base,) or not vars(cls).keys() <= ordinary_fields
            or cls.__init__ is not base.__init__ or cls.__new__ is not base.__new__
            or cls.__call__ is not base.__call__ or cls._dispatch_call is not base._dispatch_call
            or cls.__getattribute__ is not object.__getattribute__
            or cls.__setattr__ is not base.__setattr__ or cls.__getattr__ is not base.__getattr__
            or 'execute' in vars(cls) or inspect.getattr_static(cls, 'forward_native', None) is not None):
        return False
    forward = vars(cls).get('forward')
    return (type(forward) is _types.FunctionType and forward.__globals__.get('nn') is torch_module.nn
            and _matches_function(forward, _reference_silu_forward, forward.__globals__))


_TENSOR_OPERATIONS = ('__getattribute__', 'dtype', 'float', 'to', 'type_as',
                      'pow', 'mean', '__add__', '__radd__', '__mul__')
_PARAMETER_OPERATIONS = ('__getattribute__', 'float', '__mul__')


def bind_tensor_contract(context):
    """Remember the frontend operations that the fused calculation bypasses."""
    namespace = context.target_namespace
    context.state['rms_contract_operations'] = tuple(
        (owner, name, getattr(owner, name))
        for owner, names in ((namespace.Tensor, _TENSOR_OPERATIONS),
                             (namespace.nn.Parameter, _PARAMETER_OPERATIONS))
        for name in names
    )


def _matches_default_operation(cls, name, actual, expected):
    if actual is expected:
        return True
    # Native eager arithmetic lazily promotes Tensor.mean to a built-in C++
    # method descriptor on Tensor; accept that descriptor while still rejecting
    # Python monkeypatches.
    return (name == 'mean'
            and isinstance(actual, _types.MethodDescriptorType)
            and getattr(actual, '__objclass__', None) is cls)


def _uses_default_tensor_operations(context, operands):
    bindings = context.state.get('rms_contract_operations')
    if not bindings or any(not _matches_default_operation(cls, name, getattr(cls, name, None), expected)
                           for cls, name, expected in bindings):
        return False
    for value in operands:
        fields = getattr(value, '__dict__', None)
        if fields and any(name in fields for name in _TENSOR_OPERATIONS):
            return False
    return True


def contract_rms_norm(module, fields, args, *, weighted=False):
    from jittor._runtime.amp_context import torch_autocast_active
    if not getattr(jt.compiler, 'has_rocm', False) or not jt.flags.use_cuda or (jt.flags.amp_reg and not torch_autocast_active()):
        return None
    cls = type(module)
    if (type(cls) is not type or cls.__getattribute__ is not object.__getattribute__
            or any(name in fields for name in ('_norm', 'forward', 'execute', 'forward_native'))
            or inspect.getattr_static(cls, 'forward_native', None) is not None):
        return None
    gated = len(args) == 2
    gated_silu = gated and 'activation' not in fields and 'variance_epsilon' in fields and 'weight' in fields
    attributes = ('weight', 'variance_epsilon') if (weighted or gated_silu) else ('weight', 'eps')
    if gated and not gated_silu:
        attributes = ('weight', 'variance_epsilon', 'activation')
    if any(key in vars(base) for base in cls.__mro__ for key in attributes):
        return None
    forward = vars(cls).get('forward')
    if type(forward) is not _types.FunctionType:
        return None
    namespace = forward.__globals__
    context = get_install_context(jt)
    torch_module = context.target_namespace
    reference = (_reference_weighted if weighted
                 else (_reference_gate_silu if gated_silu
                       else (_reference_gate if gated else _reference_offset)))
    if (namespace.get('torch') is not torch_module or torch_module.rsqrt is not operation('rsqrt')
            or context.state['native_torch_operations'].get('rsqrt') is not jt.rsqrt
            or not _matches_function(forward, reference, namespace)):
        return None
    weight, value = fields.get('weight'), args[0]
    requires_grad = _output_requires_grad(weight, *args)
    if (type(value) is not torch_module.Tensor or type(weight) is not torch_module.nn.Parameter
            or (gated and type(args[1]) is not torch_module.Tensor)
            or not _uses_default_tensor_operations(context, (weight, *args))):
        return None
    if weighted:
        if requires_grad:
            return None
        dtype = context.state['dtypes']['float32']
        # The matched forward uses FP32 for the variance. Other weight and
        # input dtypes use a different cast and multiplication contract.
        if torch_module.float32 is dtype and value.dtype is dtype and weight.dtype is dtype:
            return try_dispatch('nn.rms_norm.single_round.inference', value, weight,
                                fields.get('variance_epsilon'))
    elif gated_silu:
        if (namespace.get('F') is torch_module.nn.functional
                and torch_module.nn.functional.silu is silu
                and torch_module.float32 is context.state['dtypes']['float32']):
            eps = fields.get('variance_epsilon')
            if not requires_grad:
                res = try_dispatch('nn.rms_norm.gated.inference', value, weight, args[1], eps)
                if res is not None:
                    return res
            else:
                normed = try_dispatch('nn.rms_norm.training', value, weight, eps)
                if normed is not None:
                    f32 = context.state['dtypes']['float32']
                    if value.dtype is f32 and args[1].dtype is f32:
                        gated_out = try_dispatch('nn.silu_and_mul.split', args[1], normed)
                        if gated_out is not None:
                            return gated_out
                    return (normed * silu(args[1].float32())).cast(value.dtype)
    elif gated:
        if requires_grad:
            return None
        activation = fields.get('activation')
        if (type(activation) is str and activation == 'silu'
                and torch_module.float32 is context.state['dtypes']['float32']
                and _uses_silu(namespace, torch_module)):
            return try_dispatch('nn.rms_norm.gated.inference', value, weight, args[1], fields.get('variance_epsilon'))
    elif _matches_function(vars(cls).get('_norm'), _reference_norm, namespace):
        eps = fields.get('eps')
        if not requires_grad:
            return try_dispatch('nn.rms_norm.single_round.inference', value, weight, eps, 1.0)
        w = weight.float32() + 1.0
        return try_dispatch('nn.rms_norm.single_round.training', value, w, eps)
    return None
