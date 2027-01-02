"""Layer-1 ``__torch_function__`` dispatch and signature normalization for ``torch.nn.functional``."""

import inspect
import jittor as jt
from ....diagnostics import swallowed
from ..._dispatch_mode import _active_threads
from ...frontend import tensor_frontend

_PLAIN_SCALARS = frozenset((int, float, bool, str, type(None)))

# Functions that in PyTorch 2.11 are C builtins in torch._C._nn (raw args/kwargs, include_tensor=False).
_C_NN_BUILTINS = frozenset((
    "gelu", "linear", "softplus", "logsigmoid", "avg_pool2d", "avg_pool3d",
))

# Functions that in PyTorch 2.11 are _VariableFunctionsClass builtins in torch (raw args/kwargs, include_tensor=False).
_VAR_FUNC_BUILTINS = frozenset((
    "conv1d", "conv2d", "conv3d", "relu_",
    "cosine_similarity", "pairwise_distance", "pdist",
    "avg_pool1d", "adaptive_avg_pool1d", "bilinear",
    "pixel_shuffle", "pixel_unshuffle",
))

_C_BUILTIN_FUNCTIONALS = _C_NN_BUILTINS | _VAR_FUNC_BUILTINS

# Fast-path F.* installed by C++ _install_cpp_fast_dispatch + special-handled F.*
_FAST_OR_SPECIAL_FUNCTIONALS = frozenset((
    "dropout", "relu", "silu", "gelu", "softmax", "log_softmax",
    "rms_norm", "layer_norm", "conv1d", "conv2d", "linear",
    "embedding", "embedding_bag", "sigmoid", "tanh", "grad",
))

# Canonical PyTorch 2.11 signatures: name -> (required_pos_names, ((opt_name, default), ...))
# Also lists optional legacy keyword aliases (e.g. "x"/"X"/"padding") for re-entrant forwarding.
_PY_FUNCTIONAL_SPECS = {
    # Fast-path Python functionals (#19588)
    "relu": (("input",), (("inplace", False),)),
    "silu": (("input",), (("inplace", False),)),
    "softmax": (("input",), (("dim", None), ("_stacklevel", 3), ("dtype", None))),
    "log_softmax": (("input",), (("dim", None), ("_stacklevel", 3), ("dtype", None))),
    "layer_norm": (("input", "normalized_shape"), (("weight", None), ("bias", None), ("eps", 1e-5))),
    "rms_norm": (("input", "normalized_shape"), (("weight", None), ("eps", None))),
    "dropout": (("input",), (("p", 0.5), ("training", True), ("inplace", False))),
    # Non-fast-path activations (#19589)
    "hardtanh": (("input",), (("min_val", -1.0), ("max_val", 1.0), ("inplace", False))),
    "relu6": (("input",), (("inplace", False),)),
    "elu": (("input",), (("alpha", 1.0), ("inplace", False))),
    "selu": (("input",), (("inplace", False),)),
    "celu": (("input",), (("alpha", 1.0), ("inplace", False))),
    "leaky_relu": (("input",), (("negative_slope", 0.01), ("inplace", False))),
    "mish": (("input",), (("inplace", False),)),
    "hardswish": (("input",), (("inplace", False),)),
    "hardsigmoid": (("input",), (("inplace", False),)),
    "softsign": (("input",), ()),
    "softmin": (("input",), (("dim", None), ("_stacklevel", 3), ("dtype", None))),
    "glu": (("input",), (("dim", -1),)),
    "threshold": (("input", "threshold", "value"), (("inplace", False),)),
    "tanhshrink": (("input",), ()),
    "rrelu": (("input",), (("lower", 1.0 / 8), ("upper", 1.0 / 3), ("training", False), ("inplace", False))),
    # Losses
    "cross_entropy": (
        ("input", "target"),
        (("weight", None), ("size_average", None), ("ignore_index", -100),
         ("reduce", None), ("reduction", "mean"), ("label_smoothing", 0.0)),
    ),
    "nll_loss": (
        ("input", "target"),
        (("weight", None), ("size_average", None), ("ignore_index", -100),
         ("reduce", None), ("reduction", "mean")),
    ),
    "mse_loss": (
        ("input", "target"),
        (("size_average", None), ("reduce", None), ("reduction", "mean"), ("weight", None)),
    ),
    "l1_loss": (
        ("input", "target"),
        (("size_average", None), ("reduce", None), ("reduction", "mean")),
    ),
    "smooth_l1_loss": (
        ("input", "target"),
        (("size_average", None), ("reduce", None), ("reduction", "mean"), ("beta", 1.0)),
    ),
    "huber_loss": (
        ("input", "target"),
        (("reduction", "mean"), ("delta", 1.0), ("weight", None)),
    ),
    "binary_cross_entropy": (
        ("input", "target"),
        (("weight", None), ("size_average", None), ("reduce", None), ("reduction", "mean")),
    ),
    "binary_cross_entropy_with_logits": (
        ("input", "target"),
        (("weight", None), ("size_average", None), ("reduce", None),
         ("reduction", "mean"), ("pos_weight", None)),
    ),
    "kl_div": (
        ("input", "target"),
        (("size_average", None), ("reduce", None), ("reduction", "mean"), ("log_target", False)),
    ),
    "cosine_embedding_loss": (
        ("input1", "input2", "target"),
        (("margin", 0), ("size_average", None), ("reduce", None), ("reduction", "mean")),
    ),
    "margin_ranking_loss": (
        ("input1", "input2", "target"),
        (("margin", 0), ("size_average", None), ("reduce", None), ("reduction", "mean")),
    ),
    "triplet_margin_loss": (
        ("anchor", "positive", "negative"),
        (("margin", 1.0), ("p", 2), ("eps", 1e-6), ("swap", False),
         ("size_average", None), ("reduce", None), ("reduction", "mean")),
    ),
    # Norms / distances
    "group_norm": (
        ("input", "num_groups"),
        (("weight", None), ("bias", None), ("eps", 1e-5)),
    ),
    "batch_norm": (
        ("input", "running_mean", "running_var"),
        (("weight", None), ("bias", None), ("training", False), ("momentum", 0.1), ("eps", 1e-5)),
    ),
    "instance_norm": (
        ("input",),
        (("running_mean", None), ("running_var", None), ("weight", None), ("bias", None),
         ("use_input_stats", True), ("momentum", 0.1), ("eps", 1e-5)),
    ),
    "local_response_norm": (
        ("input", "size"),
        (("alpha", 1e-4), ("beta", 0.75), ("k", 1.0)),
    ),
    "normalize": (
        ("input",),
        (("p", 2.0), ("dim", 1), ("eps", 1e-12), ("out", None)),
    ),
    # Pooling / vision / shape
    "max_pool1d": (
        ("input", "kernel_size"),
        (("stride", None), ("padding", 0), ("dilation", 1), ("ceil_mode", False), ("return_indices", False)),
    ),
    "max_pool2d": (
        ("input", "kernel_size"),
        (("stride", None), ("padding", 0), ("dilation", 1), ("ceil_mode", False), ("return_indices", False)),
    ),
    "max_pool3d": (
        ("input", "kernel_size"),
        (("stride", None), ("padding", 0), ("dilation", 1), ("ceil_mode", False), ("return_indices", False)),
    ),
    "adaptive_avg_pool2d": (("input", "output_size"), ()),
    "adaptive_avg_pool3d": (("input", "output_size"), ()),
    "adaptive_max_pool1d": (("input", "output_size"), (("return_indices", False),)),
    "adaptive_max_pool2d": (("input", "output_size"), (("return_indices", False),)),
    "adaptive_max_pool3d": (("input", "output_size"), (("return_indices", False),)),
    "max_unpool2d": (
        ("input", "indices", "kernel_size"),
        (("stride", None), ("padding", 0), ("output_size", None)),
    ),
    "max_unpool3d": (
        ("input", "indices", "kernel_size"),
        (("stride", None), ("padding", 0), ("output_size", None)),
    ),
    "interpolate": (
        ("input",),
        (("size", None), ("scale_factor", None), ("mode", "nearest"),
         ("align_corners", None), ("recompute_scale_factor", None), ("antialias", False)),
    ),
    "grid_sample": (
        ("input", "grid"),
        (("mode", "bilinear"), ("padding_mode", "zeros"), ("align_corners", None)),
    ),
    "affine_grid": (("theta", "size"), (("align_corners", None),)),
    "pad": (("input", "pad"), (("mode", "constant"), ("value", None))),
    "fold": (("input", "output_size", "kernel_size"), (("dilation", 1), ("padding", 0), ("stride", 1))),
    "unfold": (("input", "kernel_size"), (("dilation", 1), ("padding", 0), ("stride", 1))),
    # Dropout
    "dropout1d": (("input",), (("p", 0.5), ("training", True), ("inplace", False))),
    "dropout2d": (("input",), (("p", 0.5), ("training", True), ("inplace", False))),
    "dropout3d": (("input",), (("p", 0.5), ("training", True), ("inplace", False))),
    "alpha_dropout": (("input",), (("p", 0.5), ("training", False), ("inplace", False))),
}

# Input keyword aliases that native Jittor implementations use instead of "input"/"pad"
_INPUT_KW_ALIASES = {
    "input": ("x", "X"),
    "pad": ("padding",),
}


def _spec_from_callable(fn):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    req = []
    opt = []
    for p in sig.parameters.values():
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            return None
        if p.default is inspect.Parameter.empty:
            if opt:
                return None
            req.append(p.name)
        else:
            opt.append((p.name, p.default))
    return tuple(req), tuple(opt)


def normalize_functional_args(args, kwargs, spec):
    """Normalize ``(args, kwargs)`` into PyTorch's ``handle_torch_function`` shape."""
    if spec is None:
        return args, dict(kwargs) if kwargs else {}
    req_names, opt_specs = spec
    n_req = len(req_names)
    n_pos = len(args)
    kw = dict(kwargs) if kwargs else {}
    pos = list(args[:n_req])
    if n_pos < n_req:
        for name in req_names[n_pos:]:
            if name in kw:
                pos.append(kw.pop(name))
            else:
                found = False
                for alias in _INPUT_KW_ALIASES.get(name, ()):
                    if alias in kw:
                        pos.append(kw.pop(alias))
                        found = True
                        break
                if not found:
                    return args, dict(kwargs) if kwargs else {}
    extra_pos = args[n_req:]
    if len(extra_pos) > len(opt_specs):
        return args, dict(kwargs) if kwargs else {}
    cb_kw = {}
    for idx, (opt_name, default_val) in enumerate(opt_specs):
        if idx < len(extra_pos):
            cb_kw[opt_name] = extra_pos[idx]
        elif opt_name in kw:
            cb_kw[opt_name] = kw.pop(opt_name)
        else:
            cb_kw[opt_name] = default_val
    if kw:
        cb_kw.update(kw)
    return tuple(pos), cb_kw


def _has_non_plain(args, kwargs, plain_types):
    for a in args:
        t = type(a)
        if t not in plain_types:
            if t is tuple or t is list:
                for e in a:
                    if type(e) not in plain_types:
                        return True
            else:
                return True
    if kwargs:
        for v in kwargs.values():
            t = type(v)
            if t not in plain_types:
                if t is tuple or t is list:
                    for e in v:
                        if type(e) not in plain_types:
                            return True
                else:
                    return True
    return False


def _first_var(args, kwargs):
    for a in args:
        if isinstance(a, jt.Var):
            return a
    if kwargs:
        for v in kwargs.values():
            if isinstance(v, jt.Var):
                return v
    return None


def _forward_native_args(fname, args, kwargs):
    """Translate PyTorch-normalized kwargs for native Jittor functional implementations."""
    if not kwargs:
        return args, kwargs
    kw = None
    if fname == "instance_norm" and "use_input_stats" in kwargs:
        kw = dict(kwargs)
        kw.pop("use_input_stats", None)
    elif fname in ("grid_sample", "affine_grid") and kwargs.get("align_corners", False) is None:
        kw = dict(kwargs)
        kw["align_corners"] = False
    elif fname == "pad":
        if kwargs.get("value", 0) is None or "input" in kwargs:
            kw = dict(kwargs)
            if kw.get("value", 0) is None:
                kw["value"] = 0
            if "input" in kw and not args:
                args = (kw.pop("input"),)
    elif fname in ("silu", "group_norm", "batch_norm", "layer_norm", "softsign", "fold", "unfold"):
        if "input" in kwargs and not args:
            kw = dict(kwargs)
            args = (kw.pop("input"),)
    return args, (kw if kw is not None else kwargs)


def make_fast_functional_fallback(fname, pub_ref, orig_fn, tensor_type, param_type):
    """Create the Layer-1 ``__torch_function__`` fallback for a C++ fast-path ``F.*`` op."""
    plain = {tensor_type, jt.Var, int, float, bool, str, type(None)}
    if param_type is not None:
        plain.add(param_type)
    plain_types = frozenset(plain)
    is_builtin = fname in _C_BUILTIN_FUNCTIONALS
    spec = None if is_builtin else _PY_FUNCTIONAL_SPECS.get(fname)

    def _fast_tf_fallback(*args, **kwargs):
        if _active_threads or _has_non_plain(args, kwargs, plain_types):
            from ...wrapper_subclass import dispatch_torch_function
            if is_builtin:
                handled, res = dispatch_torch_function(
                    pub_ref[0], args, kwargs, include_tensor=False
                )
            else:
                cb_args, cb_kw = normalize_functional_args(args, kwargs, spec)
                handled, res = dispatch_torch_function(
                    pub_ref[0], cb_args, cb_kw, include_tensor=True
                )
            if handled:
                return res
        fwd_args, fwd_kw = _forward_native_args(fname, args, kwargs)
        return orig_fn(*fwd_args, **fwd_kw) if fwd_kw else orig_fn(*fwd_args)

    _fast_tf_fallback.__name__ = fname
    _fast_tf_fallback.__doc__ = getattr(orig_fn, "__doc__", None)
    return _fast_tf_fallback


def _wrap_non_fast_functional(name, orig_fn, plain_types, tensor_type):
    is_builtin = name in _C_BUILTIN_FUNCTIONALS
    spec = None if is_builtin else _PY_FUNCTIONAL_SPECS.get(name, _spec_from_callable(orig_fn))
    fx_orig_wrapped = (
        getattr(orig_fn, "__wrapped__", None)
        if getattr(getattr(orig_fn, "__code__", None), "co_filename", "").endswith("fx/proxy.py")
        else None
    )
    if name in _VAR_FUNC_BUILTINS:
        pub_module = "torch"
        pub_qualname = "_VariableFunctionsClass." + name
    elif name in _C_NN_BUILTINS:
        pub_module = "torch._C._nn"
        pub_qualname = name
    else:
        pub_module = "torch.nn.functional"
        pub_qualname = name

    def _functional_wrapper(*args, **kwargs):
        if not kwargs:
            n = len(args)
            if n == 1:
                if type(args[0]) in plain_types:
                    return orig_fn(args[0])
            elif n == 2:
                if type(args[0]) in plain_types and type(args[1]) in plain_types:
                    return orig_fn(args[0], args[1])
        if not _has_non_plain(args, kwargs, plain_types):
            fwd_args, fwd_kw = _forward_native_args(name, args, kwargs)
            return orig_fn(*fwd_args, **fwd_kw) if fwd_kw else orig_fn(*fwd_args)
        if fx_orig_wrapped is not None:
            from ...fx.proxy import _find_proxy
            if _find_proxy((args, kwargs)) is not None:
                return orig_fn(*args, **kwargs)
        from ...wrapper_subclass import dispatch_torch_function
        if is_builtin:
            handled, res = dispatch_torch_function(
                _functional_wrapper, args, kwargs, include_tensor=False
            )
        else:
            cb_args, cb_kw = normalize_functional_args(args, kwargs, spec)
            handled, res = dispatch_torch_function(
                _functional_wrapper, cb_args, cb_kw, include_tensor=True
            )
        if handled:
            return res
        fwd_args, fwd_kw = _forward_native_args(name, args, kwargs)
        like = _first_var(fwd_args, fwd_kw)
        with tensor_frontend(tensor_type, like=like, default_placement=False):
            out = orig_fn(*fwd_args, **fwd_kw) if fwd_kw else orig_fn(*fwd_args)
        if type(out) is jt.Var:
            with tensor_frontend(tensor_type, like=like, default_placement=False):
                out = out.as_subclass(tensor_type) if hasattr(out, "as_subclass") else out
        return out

    orig_dict = getattr(orig_fn, "__dict__", None)
    if orig_dict:
        for attr_k, attr_v in orig_dict.items():
            if attr_k in ("__wrapped__", "__signature__", "_torch_tf_functional_wrapped"):
                continue
            _functional_wrapper.__dict__[attr_k] = attr_v
    _functional_wrapper.__name__ = name
    _functional_wrapper.__qualname__ = pub_qualname
    _functional_wrapper.__module__ = pub_module
    _functional_wrapper.__doc__ = getattr(orig_fn, "__doc__", None) or f"torch.nn.functional.{name}"
    if fx_orig_wrapped is not None:
        _functional_wrapper.__wrapped__ = fx_orig_wrapped
    try:
        _functional_wrapper.__signature__ = inspect.signature(orig_fn)
    except (TypeError, ValueError) as exc:
        swallowed(f"torch.nn.functional.{name} inspect.signature", exc)
    _functional_wrapper._torch_tf_functional_wrapped = True
    return _functional_wrapper


def install_functional_fast_and_tf(target, F, make_fn, extras, tensor_type, param_type, autocast_order):
    """Install C++ fast-path F.* wrappers with normalized TF fallbacks, then wrap remaining F.*."""
    for fname, extra in extras.items():
        orig_f = getattr(F, fname, None)
        if callable(orig_f):
            f_ref = [orig_f]
            # F.embedding owns both its bound Python callback and ATen lowering.
            f_fb = (
                orig_f
                if fname == "embedding"
                else make_fast_functional_fallback(fname, f_ref, orig_f, tensor_type, param_type)
            )
            wrapped_f = make_fn(fname, f_fb, tensor_type, param_type, autocast_order, extra)
            f_ref[0] = wrapped_f
            if fname in ("conv1d", "conv2d"):
                from . import convolution
                convolution._publish(target, fname, wrapped_f, replacing=orig_f)
            else:
                setattr(F, fname, wrapped_f)
    install_functional_tf_dispatch(F, tensor_type, param_type)


def install_functional_tf_dispatch(F, tensor_type, param_type):
    """Wrap all non-fast-path public ``F.*`` functions with Layer-1 ``__torch_function__`` dispatch."""
    plain = {tensor_type, jt.Var, int, float, bool, str, type(None)}
    if param_type is not None:
        plain.add(param_type)
    plain_types = frozenset(plain)
    for name, value in list(vars(F).items()):
        if name.startswith("_") or name in _FAST_OR_SPECIAL_FUNCTIONALS:
            continue
        if isinstance(value, type) or not callable(value):
            continue
        if getattr(value, "_torch_tf_functional_wrapped", False):
            continue
        setattr(F, name, _wrap_non_fast_functional(name, value, plain_types, tensor_type))
