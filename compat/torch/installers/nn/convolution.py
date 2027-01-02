"""Torch's optional batch axis for the native convolution functionals."""
from functools import wraps

import jittor as jt

from ..cuda import api as _cuda_api

_original_override = _cuda_api._torch_function_override
_tensor_type = _parameter_type = None


_AUTOCAST_ELIGIBLE_CONV_DTYPES = ("float32", "float16", "bfloat16")
_AUTOCAST_CANONICAL_DTYPES = {
    "float32": "float32",
    "float": "float32",
    "float16": "float16",
    "half": "float16",
    "bfloat16": "bfloat16",
}


def _conv_operand_device_type(var):
    if getattr(var, "_is_meta", False):
        return "meta"
    backend = int(getattr(var, "placement_backend", -1))
    if backend == 0:
        return "cpu"
    if backend > 0:
        return "npu" if getattr(jt.compiler, "has_acl", 0) else "cuda"
    dev = getattr(var, "device", None)
    if dev is not None:
        return getattr(dev, "type", None) or str(dev).split(":")[0]
    return ("npu" if getattr(jt.compiler, "has_acl", 0) else "cuda") if jt.flags.use_cuda else "cpu"


def _autocast_conv_operands(input, weight, bias):
    from jittor._core.dtypes import dtype_name as _dtype_name
    from ...amp import autocast_dtype
    dev = _conv_operand_device_type(input)
    ac_dtype = autocast_dtype(None if dev == "meta" else dev)
    ac_dtype = _AUTOCAST_CANONICAL_DTYPES.get(ac_dtype)
    if ac_dtype is None:
        return None
    if _conv_operand_device_type(weight) != dev:
        return None
    if bias is not None and _conv_operand_device_type(bias) != dev:
        return None
    in_dt = _dtype_name(input.dtype)
    w_dt = _dtype_name(weight.dtype)
    b_dt = _dtype_name(bias.dtype) if bias is not None else None
    if in_dt not in _AUTOCAST_ELIGIBLE_CONV_DTYPES or w_dt not in _AUTOCAST_ELIGIBLE_CONV_DTYPES:
        return None
    if b_dt is not None and b_dt not in _AUTOCAST_ELIGIBLE_CONV_DTYPES:
        return None
    if in_dt != ac_dtype:
        input = input.cast(ac_dtype)
    if w_dt != ac_dtype:
        weight = weight.cast(ac_dtype)
    if bias is not None and b_dt != ac_dtype:
        bias = bias.cast(ac_dtype)
    return input, weight, bias


def _validate_conv(input, weight, bias, dilation=1, output_padding=0, transposed=False, padding=0, groups=1):
    dt = input.dtype
    if dt != weight.dtype or (bias is not None and bias.dtype != dt):
        aligned = _autocast_conv_operands(input, weight, bias)
        if aligned is not None:
            input, weight, bias = aligned
        else:
            bad = weight.dtype if dt != weight.dtype else bias.dtype
            raise RuntimeError("expected scalar type %s but found %s" % (str(dt).replace("torch.", "").title(), str(bad).replace("torch.", "").title()))
    if bias is not None:
        expected = int(weight.shape[0] if not transposed else weight.shape[1] * groups)
        bsh = bias.shape
        if len(bsh) != 1 or bsh[0] != expected:
            raise RuntimeError(f"Given weight of size {list(weight.shape)}, expected bias to be 1-dimensional with {expected} elements, but got bias of size {list(bsh)} instead")
    if (not transposed
            and type(dilation) is tuple and len(dilation) == 2
            and type(dilation[0]) is int and type(dilation[1]) is int
            and type(padding) is tuple and len(padding) == 2
            and type(padding[0]) is int and type(padding[1]) is int):
        if dilation[0] <= 0 or dilation[1] <= 0:
            raise RuntimeError("dilation should be greater than zero")
        p0, p1 = padding
        if p0 < 0 or p1 < 0:
            raise RuntimeError("negative padding is not supported")
        if p0 > 0 or p1 > 0:
            ish = input.shape
            if len(ish) >= 3 and (ish[-2] == 0 or ish[-1] == 0):
                raise RuntimeError(f"Only zero batch or zero channel inputs are supported, but got input shape: {list(ish)}")
        return input, weight, bias
    ds = dilation if isinstance(dilation, (tuple, list)) else (dilation,)
    if any(int(v) <= 0 for v in ds):
        raise RuntimeError("dilation should be greater than zero")
    if transposed:
        ops = output_padding if isinstance(output_padding, (tuple, list)) else (output_padding,)
        if any(int(v) < 0 for v in ops):
            raise RuntimeError("negative output_padding is not supported")
    if isinstance(padding, str):
        ps = (0,)
    elif isinstance(padding, (tuple, list)):
        ps = tuple(padding)
    else:
        ps = (padding,) * max(1, input.ndim - 2)
    if any(int(v) < 0 for v in ps):
        raise RuntimeError("negative padding is not supported")
    if not isinstance(padding, str) and input.ndim >= 3 and any(int(v) == 0 for v in input.shape[-len(ps):]) and any(int(v) > 0 for v in ps):
        raise RuntimeError(f"Only zero batch or zero channel inputs are supported, but got input shape: {list(input.shape)}")
    return input, weight, bias

def _empty_batch_output(input, weight, bias, stride, padding, output_padding, dilation, transposed, ndim, groups=1):
    if input.shape[0] != 0 or not getattr(input, "is_cuda", False):
        return None
    st = stride if isinstance(stride, (tuple, list)) else (stride,) * ndim
    pd = padding if isinstance(padding, (tuple, list)) else (padding,) * ndim
    op = output_padding if isinstance(output_padding, (tuple, list)) else (output_padding,) * ndim
    dl = dilation if isinstance(dilation, (tuple, list)) else (dilation,) * ndim
    spatial = tuple(int(v) for v in input.shape[-ndim:])
    kernel = tuple(int(v) for v in weight.shape[-ndim:])
    if transposed:
        out_spatial = tuple((n - 1) * s - 2 * p + d * (k - 1) + o + 1 for n,s,p,d,k,o in zip(spatial,st,pd,dl,kernel,op))
        channels = int(weight.shape[1]) * groups
    else:
        out_spatial = tuple((n + 2*p - d*(k-1) - 1) // s + 1 for n,s,p,d,k in zip(spatial,st,pd,dl,kernel))
        channels = int(weight.shape[0])
    zero = input.reshape((-1,))[:0].sum().cast(input.dtype)
    return zero.broadcast((0, channels) + out_spatial)

def _with_batch(function, ndim, input, *args):
    if input.ndim == ndim + 1:
        return function(input.unsqueeze(0), *args).squeeze(0)
    return function(input, *args)


_original_with_batch = _with_batch


def _public(fn):
    name = fn.__name__

    @wraps(fn)
    def public(*args, **kwargs):
        # Invoke a Tensor/duck-type override on the original public call,
        # before inspecting ranks or calling a tensor method on its input.
        override = _cuda_api._torch_function_override
        nargs = len(args)
        if nargs >= 2 and override is _original_override:
            if not kwargs:
                b_arg = args[2] if nargs > 2 else None
                kw_safe = True
            elif ('input' not in kwargs and 'weight' not in kwargs
                    and (nargs <= 2 or 'bias' not in kwargs)):
                b_arg = args[2] if nargs > 2 else kwargs.get('bias')
                kw_safe = True
            else:
                kw_safe = False
            if kw_safe:
                # Exact frontend types only. Check the live hooks once per type,
                # including when the bias and weight are both Parameters.
                tensor, parameter = _tensor_type, _parameter_type
                x, w = type(args[0]), type(args[1])
                b = type(b_arg) if b_arg is not None else w
                disabled = _cuda_api._api_c_mod__disabled_torch_function_impl
                if x is tensor and w is tensor and b is tensor:
                    if (getattr(tensor, '__torch_dispatch__', None) is None
                            and getattr(tensor, '__torch_function__', None) is disabled):
                        return fn(*args, **kwargs) if kwargs else fn(*args)
                elif ((x is tensor or x is parameter) and (w is tensor or w is parameter)
                        and (b is tensor or b is parameter)
                        and getattr(tensor, '__torch_dispatch__', None) is None
                        and getattr(parameter, '__torch_dispatch__', None) is None
                        and getattr(tensor, '__torch_function__', None) is disabled
                        and getattr(parameter, '__torch_function__', None) is disabled):
                    return fn(*args, **kwargs) if kwargs else fn(*args)
        operands = args[:3]
        if kwargs:
            operands += tuple(kwargs[k] for k in ('input', 'weight', 'bias') if k in kwargs)
        overloaded = []
        has_dispatch = False
        for operand in operands:
            typ = type(operand)
            if isinstance(operand, jt.Var) and getattr(typ, '__torch_dispatch__', None) is not None:
                has_dispatch = True
            if getattr(typ, '__torch_function__', None) is None or typ in overloaded:
                continue
            if override(typ) is not None:
                pos = next((i for i, parent in enumerate(overloaded) if issubclass(typ, parent)), len(overloaded))
                overloaded.insert(pos, typ)
        if overloaded:
            types = tuple(overloaded)
            for typ in types:
                value = typ.__torch_function__(public, types, args, kwargs)
                if value is not NotImplemented:
                    return value
            raise TypeError(f'no implementation found for {name} on {types}')
        if has_dispatch:
            from ...context import get_install_context
            from ...wrapper_subclass import dispatch_torch_dispatch
            aten_op = getattr(get_install_context(jt).target_namespace.ops.aten, name).default
            handled, value = dispatch_torch_dispatch(aten_op, args, kwargs)
            if handled:
                return value
        return fn(*args, **kwargs)
    return public


@_public
def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    input, weight, bias = _validate_conv(input, weight, bias, dilation=dilation, padding=padding, groups=groups)
    empty = _empty_batch_output(input, weight, bias, stride, padding, 0, dilation, False, 1, groups)
    if empty is not None: return empty
    if _with_batch is _original_with_batch and input.ndim == 3:
        return jt.nn.conv1d(input, weight, bias, stride, padding, dilation, groups)
    return _with_batch(jt.nn.conv1d, 1, input, weight, bias, stride, padding, dilation, groups)


@_public
def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    input, weight, bias = _validate_conv(input, weight, bias, dilation=dilation, padding=padding, groups=groups)
    empty = _empty_batch_output(input, weight, bias, stride, padding, 0, dilation, False, 2, groups)
    if empty is not None: return empty
    if _with_batch is _original_with_batch and input.ndim == 4:
        return jt.nn.conv2d(input, weight, bias, stride, padding, dilation, groups)
    return _with_batch(jt.nn.conv2d, 2, input, weight, bias, stride, padding, dilation, groups)


@_public
def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    input, weight, bias = _validate_conv(input, weight, bias, dilation=dilation, padding=padding, groups=groups)
    empty = _empty_batch_output(input, weight, bias, stride, padding, 0, dilation, False, 3, groups)
    if empty is not None: return empty
    if _with_batch is _original_with_batch and input.ndim == 5:
        return jt.nn.conv3d(input, weight, bias, stride, padding, dilation, groups)
    return _with_batch(jt.nn.conv3d, 3, input, weight, bias, stride, padding, dilation, groups)


@_public
def conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    input, weight, bias = _validate_conv(input, weight, bias, dilation=dilation, output_padding=output_padding, transposed=True, padding=padding, groups=groups)
    empty = _empty_batch_output(input, weight, bias, stride, padding, output_padding, dilation, True, 1, groups)
    if empty is not None: return empty
    if _with_batch is _original_with_batch and input.ndim == 3:
        return jt.nn.conv_transpose1d(input, weight, bias, stride, padding, output_padding, groups, dilation)
    return _with_batch(jt.nn.conv_transpose1d, 1, input, weight, bias, stride, padding, output_padding, groups, dilation)


@_public
def conv_transpose2d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    input, weight, bias = _validate_conv(input, weight, bias, dilation=dilation, output_padding=output_padding, transposed=True, padding=padding, groups=groups)
    empty = _empty_batch_output(input, weight, bias, stride, padding, output_padding, dilation, True, 2, groups)
    if empty is not None: return empty
    if _with_batch is _original_with_batch and input.ndim == 4:
        return jt.nn.conv_transpose2d(input, weight, bias, stride, padding, output_padding, groups, dilation)
    return _with_batch(jt.nn.conv_transpose2d, 2, input, weight, bias, stride, padding, output_padding, groups, dilation)


@_public
def conv_transpose3d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    input, weight, bias = _validate_conv(input, weight, bias, dilation=dilation, output_padding=output_padding, transposed=True, padding=padding, groups=groups)
    empty = _empty_batch_output(input, weight, bias, stride, padding, output_padding, dilation, True, 3, groups)
    if empty is not None: return empty
    if _with_batch is _original_with_batch and input.ndim == 5:
        return jt.nn.conv_transpose3d(input, weight, bias, stride, padding, output_padding, groups, dilation)
    return _with_batch(jt.nn.conv_transpose3d, 3, input, weight, bias, stride, padding, output_padding, groups, dilation)


def _conv_forward(self, input, weight, bias):
    namespace, name = self._torch_conv_namespace, self._torch_conv_name
    if name == 'conv2d' and self.padding_mode == 'zeros':
        return namespace.conv2d(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)
    fn = getattr(namespace, name)
    stride, padding, dilation = self.stride, self.padding, self.dilation
    # The native 1D layer keeps (length, 1) geometry for an inner 2D layer.
    if name == 'conv1d':
        stride, dilation = stride[:1], dilation[:1]
        if not isinstance(padding, str):
            padding = padding[:1]
    if self.padding_mode == 'zeros':
        return fn(input, weight, bias, stride, padding, dilation, self.groups)
    if name == 'conv1d':
        widths = self._conv[0]._reversed_padding_repeated_twice[-2:]
    else:
        widths = self._reversed_padding_repeated_twice
    unbatched = input.ndim == weight.ndim - 1
    padded = jt.nn.pad(input.unsqueeze(0) if unbatched else input, widths, mode=self.padding_mode)
    output = fn(padded, weight, bias, stride, 0, dilation, self.groups)
    return output.squeeze(0) if unbatched else output


def _forward(self, input):
    return self._conv_forward(input, self.weight, self.bias)


def _tuple(value, ndim):
    return (value,) * ndim if isinstance(value, int) else tuple(value)


_ORIG_JT_CONV_TRANSPOSE2D = None
_ACL_TRY_EAGER_CONV_TRANSPOSE2D = None
_ORIG_TENSOR_TF = None
_ORIG_PARAM_TF = None


def _transpose_forward(self, input, output_size=None):
    if (output_size is None
            and self._torch_conv_name == 'conv_transpose2d'
            and _ACL_TRY_EAGER_CONV_TRANSPOSE2D is not None
            and _cuda_api._torch_function_override is _original_override
            and _with_batch is _original_with_batch
            and getattr(self._torch_conv_namespace, 'conv_transpose2d', None) is conv_transpose2d
            and jt.nn.conv_transpose2d is _ORIG_JT_CONV_TRANSPOSE2D):
        weight = self.weight
        bias = self.bias
        tensor, parameter = _tensor_type, _parameter_type
        x_t, w_t = type(input), type(weight)
        b_t = type(bias) if bias is not None else w_t
        if ((x_t is tensor or x_t is parameter)
                and (w_t is tensor or w_t is parameter)
                and (b_t is tensor or b_t is parameter)
                and getattr(tensor, '__torch_dispatch__', None) is None
                and getattr(parameter, '__torch_dispatch__', None) is None
                and tensor.__dict__.get('__torch_function__') is _ORIG_TENSOR_TF
                and parameter.__dict__.get('__torch_function__') is _ORIG_PARAM_TF):
            s = self.stride
            p = self.padding
            op = self.output_padding
            d = self.dilation
            groups = self.groups if hasattr(self, 'groups') else self.group
            fast = _ACL_TRY_EAGER_CONV_TRANSPOSE2D(
                input, weight, bias,
                (s, s) if type(s) is int else s,
                (p, p) if type(p) is int else p,
                (op, op) if type(op) is int else op,
                (d, d) if type(d) is int else d,
                groups,
            )
            if fast is not None:
                return fast
    ndim = self.weight.ndim - 2
    padding = self.output_padding
    if output_size is not None:
        size = tuple(output_size)
        if len(size) == input.ndim:
            size = size[-ndim:]
        if len(size) != ndim:
            raise ValueError(f'output_size must contain {ndim} spatial dimensions or {input.ndim} dimensions')
        stride = _tuple(self.stride, ndim)
        minimum = tuple((n - 1) * s - 2 * p + d * (k - 1) + 1 for n, s, p, d, k in zip(
            input.shape[-ndim:], stride, _tuple(self.padding, ndim), _tuple(self.dilation, ndim), self.weight.shape[2:]))
        padding = tuple(n - low for n, low in zip(size, minimum))
        if any(not 0 <= extra < step for extra, step in zip(padding, stride)):
            raise ValueError(f'requested an output size of {size} outside the range for this input')
    groups = self.groups if hasattr(self, 'groups') else self.group
    fn = getattr(self._torch_conv_namespace, self._torch_conv_name)
    return fn(input, self.weight, self.bias, self.stride, self.padding, padding, groups, self.dilation)


def _native_conv2d_state(nn):
    """Bind the public entry and its ordinary Tensor types for native inference."""
    import inspect
    from ..cuda import api
    from jittor._runtime import dispatch
    from jittor.nn.functional import convolution

    tensor = nn.Module._frontend_tensor_type
    types = (tensor, nn.Parameter)
    namespace_checks = (
        (globals(), '_with_batch', _with_batch),
        (vars(api), '_torch_function_override', api._torch_function_override),
        (vars(convolution), 'select_kernel', dispatch.select_kernel),
    )
    tensor_hooks = tuple(inspect.getattr_static(t, '__torch_function__', None) for t in types)
    return (nn.Conv2d, nn.functional, types, tensor_hooks, _forward, _conv_forward,
            getattr(nn.functional, 'conv2d', conv2d), namespace_checks)


def _publish(target, name, fn, *, replacing=None):
    """Publish one convolution entry, preserving independently replaced aliases."""
    nn = target.nn
    for namespace in (target, nn, nn.functional):
        if replacing is None or vars(namespace).get(name) is replacing:
            setattr(namespace, name, fn)
    if (replacing is not None and name == 'conv2d'
            and getattr(jt.compiler, 'has_rocm', False)
            and hasattr(jt.core, '_bind_rocm_torch_conv2d_state')):
        jt.core._bind_rocm_torch_conv2d_state(_native_conv2d_state(nn))


def install(ctx):
    global _tensor_type, _parameter_type, _ORIG_JT_CONV_TRANSPOSE2D, _ACL_TRY_EAGER_CONV_TRANSPOSE2D, _ORIG_TENSOR_TF, _ORIG_PARAM_TF
    _ORIG_JT_CONV_TRANSPOSE2D = jt.nn.conv_transpose2d
    from jittor.nn.functional.convolution_transpose import _try_eager_conv_transpose2d
    nn = ctx.target_namespace.nn
    _tensor_type, _parameter_type = nn.Module._frontend_tensor_type, nn.Parameter
    _ORIG_TENSOR_TF = _tensor_type.__dict__.get('__torch_function__')
    _ORIG_PARAM_TF = _parameter_type.__dict__.get('__torch_function__')
    _has_eager_ct2d = (
        getattr(jt.core, '_acl_eager_conv_transpose2d', None) is not None
        or (getattr(jt.compiler, 'has_cuda', False) and not getattr(jt.compiler, 'has_rocm', False))
    )
    _ACL_TRY_EAGER_CONV_TRANSPOSE2D = (
        _try_eager_conv_transpose2d
        if (_has_eager_ct2d
            and _ORIG_TENSOR_TF is not None
            and _original_override(_tensor_type) is None
            and _original_override(_parameter_type) is None)
        else None
    )
    for name, fn, transposed in (
        ('Conv1d', conv1d, False), ('Conv2d', conv2d, False), ('Conv3d', conv3d, False),
        ('ConvTranspose1d', conv_transpose1d, True), ('ConvTranspose2d', conv_transpose2d, True),
        ('ConvTranspose3d', conv_transpose3d, True),
    ):
        _publish(ctx.target_namespace, fn.__name__, fn)
        cls = getattr(nn, name)
        cls._torch_conv_namespace = nn.functional
        cls._torch_conv_name = fn.__name__
        if not transposed:
            cls._conv_forward = _conv_forward
        cls.forward = cls.execute = _transpose_forward if transposed else _forward
    cfg_ct2d = getattr(jt.core, '_configure_compat_conv_transpose2d_fast', None)
    if cfg_ct2d is not None:
        if (getattr(jt.compiler, 'has_cuda', False)
                and not getattr(jt.compiler, 'has_rocm', False)
                and _ACL_TRY_EAGER_CONV_TRANSPOSE2D is not None):
            from jittor.nn.functional import convolution_transpose as _ct_mod
            from jittor._runtime import dispatch as _disp_mod
            from jittor._runtime.backend_libraries import get_library as _get_lib
            cfg_ct2d((
                _transpose_forward, conv_transpose2d, _ORIG_JT_CONV_TRANSPOSE2D,
                nn.functional, jt.nn, _tensor_type, _parameter_type,
                _ORIG_TENSOR_TF, _ORIG_PARAM_TF, _cuda_api, _original_override,
                globals(), _original_with_batch, _disp_mod,
                _ct_mod._ORIG_SELECT_KERNEL, _ct_mod._ORIG_DISPATCH_CONTEXT,
                _ct_mod._ORIG_BACKEND_OF, _get_lib, _ct_mod,
                _ct_mod._cuda_conv_transpose2d_sole_stock,
            ))
        else:
            cfg_ct2d(None)
