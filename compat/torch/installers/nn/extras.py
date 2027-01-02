from __future__ import annotations
import contextlib
import enum

from ...fidelity import Fidelity, register_api_bindings
import jittor as jt
from ...context import registry_for
from ..nn_init import _install_init_aliases
from ...grad import _clip_grad_norm_device
from ...nn_modules import install_module_namespace
from ...types import _dtype_to_str
from ...tensor_state import latest_optimizer
from ....diagnostics import EXPECTED, swallowed
from .... import fsdp_hooks as _fsdp_hooks
from .... import collectives as _collectives

from .module_methods import _install_module_methods
from .rnn import _rnn_pad_sequence, PackedSequence, pack_padded_sequence, pad_packed_sequence
from .norm_utils import _get_total_norm, _clip_grads_with_norm_

from ..cuda.api import SDPBackend


_SDPA_BACKEND_NAMES = (
    ("cudnn", "CUDNN_ATTENTION"),
    ("flash", "FLASH_ATTENTION"),
    ("mem_efficient", "EFFICIENT_ATTENTION"),
    ("math", "MATH"),
    ("overrideable", "OVERRIDEABLE"),
)


@contextlib.contextmanager
def sdpa_kernel(backends: list[SDPBackend] | SDPBackend, set_priority: bool = False):
    if not isinstance(backends, (list, SDPBackend)):
        raise AssertionError(
            f"Backend must be an instance of SDPBackend or a list of SDPBackend instances, got {type(backends).__name__}"
        )
    if isinstance(backends, SDPBackend):
        backends = [backends]
    backends = list(dict.fromkeys(backends))

    from ...context import get_install_context

    c = get_install_context(jt).target_namespace._C
    previous = [
        getattr(SDPBackend, attr) for name, attr in _SDPA_BACKEND_NAMES
        if getattr(c, f"_get_{name}_sdp_enabled")()
    ]
    if set_priority:
        order = c._get_sdp_priority_order()
        previous.sort(key=lambda backend: order.index(int(backend)))

    def apply(selected):
        for name, attr in _SDPA_BACKEND_NAMES:
            getattr(c, f"_set_sdp_use_{name}")(getattr(SDPBackend, attr) in selected)
        if set_priority:
            # Promote enabled backends, keeping the current relative order
            # of the disabled tail even when unwinding a nested context.
            priority = [int(backend) for backend in selected]
            tail = [b for b in c._get_sdp_priority_order() if b not in priority]
            c._set_sdp_priority_order(priority + tail)

    try:
        apply(backends)
        yield {}
    finally:
        apply(previous)


sdpa_kernel.__module__ = "torch.nn.attention"


def _api_fuse_conv_bn_weights(conv_w, conv_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b):
    """torch.nn.utils.fusion.fuse_conv_bn_weights for jittor tensors."""
    if conv_b is None:
        conv_b = jt.zeros(conv_w.shape[0], dtype=conv_w.dtype)
    if bn_w is None:
        bn_w = jt.ones(bn_rm.shape, dtype=conv_w.dtype)
    if bn_b is None:
        bn_b = jt.zeros(bn_rm.shape, dtype=conv_w.dtype)
    bn_var_rsqrt = jt.rsqrt(bn_rv + bn_eps)
    weight = conv_w * (bn_w * bn_var_rsqrt).reshape(-1, 1, 1, 1)
    bias = (conv_b - bn_rm) * bn_var_rsqrt * bn_w + bn_b
    return weight, bias


def _api_fuse_conv_bn_eval(conv, bn, transpose=False):
    """torch.nn.utils.fusion.fuse_conv_bn_eval: return an eval-fused conv copy."""
    if transpose:
        raise NotImplementedError("fuse_conv_bn_eval(transpose=True) is not provided")
    import copy as _copy
    fused = _copy.deepcopy(conv)
    fused.weight, fused.bias = _api_fuse_conv_bn_weights(
        conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps,
        bn.weight, bn.bias)
    return fused


def _ddp_world_size():
    """This rank's view of the world. See collectives._world_size."""
    return _collectives._world_size()

from . import extra_api as _extra_api
from .lazy import (
    LazyModuleMixin, UninitializedTensorMixin, is_lazy, make_uninitialized_buffer,
    make_lazy_linear, make_non_dynamically_quantizable_linear,
    make_uninitialized_parameter,
)
from ...frontend import _ParameterMeta, make_buffer_type
from .extra_api import (
    _api_flex_mod_create_block_mask,
    _api_flex_mod_and_masks,
    _api_flex_mod_or_masks,
    _api_flex_mod_noop_mask,
    _api_parametrize_register_parametrization,
    _api_parametrize_remove_parametrizations,
    _api_parametrize_is_parametrized,
    _api_parametrize_type_before_parametrizations,
    _api_parametrizations_orthogonal,
    _api_prune_is_pruned,
    _api_F_relu_,
    _api_parametrizations_weight_norm,
    _api_parametrizations_spectral_norm,

    _adapt_extra,
    _act_fn,
    _adaptive_max_pool2d,
    _conv_reset_parameters,
    _embedding_reset_parameters,
    _flex_attention,
    _grads_of,
    _l2_normalize,
    _layer_norm_reset_parameters,
    _linear,
    _linear_reset_parameters,
    _parameters_are_sharded,
    _resolve_parent,
    _unsupported_prune,
    _upsample,
    _upsample_bilinear,
    clip_grad_norm_,
    clip_grad_value_,
    embedding_init,
    embedding_from_pretrained,
    linear_init,
    pad_sequence,
    remove_weight_norm,
    spectral_norm,
    swap_tensor,
    weight_norm,
)
from ...context import get_install_context
from types import MappingProxyType

def _mk_nn_submod(_modules, modules_pkg, _name, **_attrs):
    import types as _types_nn_private
    _full = "torch.nn.modules." + _name
    _mod = _modules.get(_full)
    if _mod is None:
        _mod = _types_nn_private.ModuleType(_full)
        _modules[_full] = _mod
    for _ak, _av in _attrs.items():
        if _av is not None:
            setattr(_mod, _ak, _av)
    setattr(modules_pkg, _name, _mod)
    return _mod


def _reverse_repeat_tuple(values, repeats):
    result = []
    for value in reversed(values):
        result.extend([value] * repeats)
    return tuple(result)


def _list_with_default(values, defaults):
    if isinstance(values, int):
        return values
    size = len(values)
    if len(defaults) <= size:
        raise ValueError("Input dimension should be at least %d" % (size + 1))
    offset = len(defaults) - size
    result = []
    for index, value in enumerate(values):
        result.append(defaults[offset + index] if value is None else value)
    return result


def _plain_layer_norm_execute(self, x):
    return jt.nn.layer_norm(
        x, self.normalized_shape, self.weight, self.bias, self.eps, self.elementwise_affine
    )


def _conv_transpose2d_execute(self, x, output_size=None):
    if (output_size is None
            and jt.flags.no_grad and not jt.flags.amp_reg
            and self.groups == 1 and self.stride == self.kernel_size
            and self.padding == (0, 0) and self.output_padding == (0, 0)
            and self.dilation == (1, 1)
            and isinstance(x, jt.Var) and x.dim() == 4 and x._is_pending_contiguous()):
        return jt.nn.conv_transpose(
            x, self.weight, self.bias,
            self.stride, self.padding, self.output_padding,
            self.groups, self.dilation,
        )
    return type(self)._orig_ct2d_fn(self, x, output_size=output_size)


def _layer_norm_init(
    self,
    normalized_shape,
    eps=1e-5,
    elementwise_affine=True,
    bias=True,
    device=None,
    dtype=None,
):
    type(self)._orig_ln_init(
        self,
        normalized_shape,
        eps=eps,
        elementwise_affine=elementwise_affine,
        bias=bias,
        device=device,
        dtype=dtype,
    )
    if not self.elementwise_affine and self.weight is None and self.bias is None:
        from jittor._runtime.graph_replay import release_auto_replay
        self.execute = self._plain_layer_norm_execute
        release_auto_replay(self)


_layer_norm_init.__qualname__ = "LayerNorm.__init__"


def _instance_norm_torch_init(
    self,
    num_features,
    eps=1e-5,
    momentum=0.1,
    affine=False,
    track_running_stats=False,
    device=None,
    dtype=None,
):
    type(self)._orig_in_init(
        self,
        num_features,
        eps,
        momentum,
        affine,
        track_running_stats,
        device,
        dtype,
    )


_instance_norm_torch_init.__qualname__ = "_InstanceNorm.__init__"


def _group_norm_torch_init(
    self,
    num_groups,
    num_channels,
    eps=1e-5,
    affine=True,
    device=None,
    dtype=None,
):
    type(self)._orig_gn_init(
        self, num_groups, num_channels, eps, affine, device, dtype
    )


_group_norm_torch_init.__qualname__ = "GroupNorm.__init__"


def _multihead_attention_torch_init(
    self,
    embed_dim,
    num_heads,
    dropout=0.0,
    bias=True,
    add_bias_kv=False,
    add_zero_attn=False,
    kdim=None,
    vdim=None,
    batch_first=False,
    device=None,
    dtype=None,
):
    type(self)._orig_mha_init(
        self,
        embed_dim,
        num_heads,
        dropout=dropout,
        bias=bias,
        add_bias_kv=add_bias_kv,
        add_zero_attn=add_zero_attn,
        kdim=kdim,
        vdim=vdim,
        batch_first=batch_first,
        device=device,
        dtype=dtype,
    )


_multihead_attention_torch_init.__qualname__ = "MultiheadAttention.__init__"


def _module_list_torch_init(self, modules=None):
    if modules is None:
        type(self)._orig_modulelist_init(self)
    else:
        type(self)._orig_modulelist_init(self, modules)


_module_list_torch_init.__qualname__ = "ModuleList.__init__"
_module_list_torch_init._is_stock_sequential_init = True


def _consume_prefix_in_state_dict_if_present(state_dict, prefix):
    renamed_keys = []
    for key in state_dict:
        if key.startswith(prefix):
            renamed_keys.append((key, key[len(prefix):]))
    for key, renamed in renamed_keys:
        state_dict[renamed] = state_dict.pop(key)
    if hasattr(state_dict, "_metadata"):
        metadata = state_dict._metadata
        renamed_metadata = []
        root_key = prefix.replace(".", "")
        for key in metadata:
            if key and (key == root_key or key.startswith(prefix)):
                renamed_metadata.append((key, key[len(prefix):]))
        for key, renamed in renamed_metadata:
            metadata[renamed] = metadata.pop(key)


import types as _types_parallel_pkg


class _CallableDataParallelModule(_types_parallel_pkg.ModuleType):
    def __call__(self, *args, **kwargs):
        return _extra_api._parallel_data_parallel(*args, **kwargs)


def _install_nn_extras(nn, registry=None):
    # Activation modules torch has that jittor.nn may lack.
    active_registry = registry_for(jt, registry)
    _modules = active_registry.module_map
    _torch_target = active_registry.target_namespace
    import jittor as _jt
    _install_init_aliases(registry)
    import types as _types_nn_private

    from ..cuda.api import _api_c_mod__disabled_torch_function_impl
    if not getattr(getattr(nn, "Parameter", None), "_torch_compat_type", False):
        # One implementation, not two: jittor.nn's Parameter already runs torch's
        # construction protocol, so a subclass gets its own __new__/__init__, its
        # extra keyword arguments, and an isinstance that answers for that
        # subclass alone. A second copy here would drift from it.
        from jittor.nn.modules.parameter import Parameter
        Parameter._torch_compat_type = True
        nn.Parameter = Parameter
        param_mod = _types_nn_private.ModuleType("torch.nn.parameter")
        param_mod.Parameter = Parameter
        nn.parameter = param_mod
    if getattr(nn.Parameter, "__torch_function__", None) is None:
        nn.Parameter.__torch_function__ = staticmethod(
            _api_c_mod__disabled_torch_function_impl
        )

    param_mod = getattr(nn, "parameter", None)
    Buffer = getattr(nn, "Buffer", None)
    if getattr(Buffer, "_frontend_result_type", None) is not _torch_target.Tensor:
        Buffer = make_buffer_type(jt, _torch_target.Tensor)
    if getattr(Buffer, "__torch_function__", None) is None:
        Buffer.__torch_function__ = staticmethod(
            _api_c_mod__disabled_torch_function_impl
        )
    nn.Buffer = Buffer
    UninitializedParameter = getattr(nn, "UninitializedParameter", None)
    if getattr(UninitializedParameter, "cls_to_become", None) is not nn.Parameter:
        UninitializedParameter = make_uninitialized_parameter(_torch_target)
    nn.UninitializedParameter = UninitializedParameter
    UninitializedBuffer = getattr(nn, "UninitializedBuffer", None)
    if getattr(UninitializedBuffer, "cls_to_become", None) is not _torch_target.Tensor:
        UninitializedBuffer = make_uninitialized_buffer(_torch_target)
    nn.UninitializedBuffer = UninitializedBuffer
    if param_mod is not None:
        for _name, _value in (("_ParameterMeta", _ParameterMeta),
                              ("Buffer", Buffer),
                              ("UninitializedTensorMixin", UninitializedTensorMixin),
                              ("UninitializedParameter", UninitializedParameter),
                              ("UninitializedBuffer", UninitializedBuffer),
                              ("is_lazy", is_lazy)):
            setattr(param_mod, _name, _value)
        _modules["torch.nn.parameter"] = param_mod

    modules_pkg = install_module_namespace(nn, registry)
    from jittor.ops.tuples import _single, _pair, _triple, _ntuple


    _mk_nn_submod(_modules, modules_pkg, "utils", _single=_single, _pair=_pair, _triple=_triple,
                  _ntuple=_ntuple, _quadruple=_ntuple(4),
                  _reverse_repeat_tuple=_reverse_repeat_tuple,
                  _list_with_default=_list_with_default,
                  consume_prefix_in_state_dict_if_present=(
                      _consume_prefix_in_state_dict_if_present))
    from .batchnorm import install_batch_norm
    install_batch_norm(_torch_target, _mk_nn_submod(_modules, modules_pkg, "batchnorm"))
    _mk_nn_submod(_modules, modules_pkg, "lazy", LazyModuleMixin=LazyModuleMixin)
    if not hasattr(nn, "AlphaDropout"):
        nn.AlphaDropout = _adapt_extra(_extra_api.AlphaDropout, active_registry)
    if not hasattr(nn, "Dropout1d"):
        nn.Dropout1d = _adapt_extra(_extra_api.Dropout1d, active_registry)
    if not hasattr(nn, "Dropout3d"):
        nn.Dropout3d = _adapt_extra(_extra_api.Dropout3d, active_registry)
    if not hasattr(nn, "LogSigmoid"):
        nn.LogSigmoid = _adapt_extra(_extra_api.LogSigmoid, active_registry)
    _mk_nn_submod(_modules, modules_pkg, "dropout",
                  _DropoutNd=getattr(nn, "Dropout", None),
                  Dropout=getattr(nn, "Dropout", None),
                  Dropout1d=getattr(nn, "Dropout1d", getattr(nn, "Dropout", None)),
                  Dropout2d=getattr(nn, "Dropout2d", None),
                  Dropout3d=getattr(nn, "Dropout3d", None),
                  AlphaDropout=getattr(nn, "AlphaDropout", None))
    if not hasattr(nn, "CosineSimilarity"):
        nn.CosineSimilarity = _adapt_extra(_extra_api.CosineSimilarity, active_registry)
    if not hasattr(nn, "PairwiseDistance"):
        nn.PairwiseDistance = _adapt_extra(_extra_api.PairwiseDistance, active_registry)
    _mk_nn_submod(_modules, modules_pkg, "distance",
                  CosineSimilarity=getattr(nn, "CosineSimilarity", None),
                  PairwiseDistance=getattr(nn, "PairwiseDistance", None))
    if not hasattr(nn, "Unflatten"):
        nn.Unflatten = _adapt_extra(_extra_api.Unflatten, active_registry)
    _mk_nn_submod(_modules, modules_pkg, "flatten",
                  Flatten=getattr(nn, "Flatten", None),
                  Unflatten=getattr(nn, "Unflatten", None))
    for _mod_name in (
        "ChannelShuffle", "Softmin", "Softmax2d",
        "AdaptiveMaxPool1d", "FractionalMaxPool2d", "FractionalMaxPool3d",
        "ReplicationPad1d",
    ):
        if not hasattr(nn, _mod_name):
            setattr(nn, _mod_name, _adapt_extra(getattr(_extra_api, _mod_name), active_registry))
    _mk_nn_submod(_modules, modules_pkg, "channelshuffle",
                  ChannelShuffle=getattr(nn, "ChannelShuffle", None))
    from .activation import ACTIVATION_CLASSES
    for template in ACTIVATION_CLASSES:
        activation = _adapt_extra(template, active_registry)
        setattr(nn, template.__name__, activation)
        setattr(modules_pkg, template.__name__, activation)
    _mk_nn_submod(_modules, modules_pkg, "activation",
                  Softmin=getattr(nn, "Softmin", None),
                  Softmax2d=getattr(nn, "Softmax2d", None))
    if not hasattr(nn, "LocalResponseNorm"):
        nn.LocalResponseNorm = _adapt_extra(_extra_api.LocalResponseNorm, active_registry)
    if not hasattr(nn, "CrossMapLRN2d"):
        nn.CrossMapLRN2d = _adapt_extra(_extra_api.CrossMapLRN2d, active_registry)
    _mk_nn_submod(_modules, modules_pkg, "normalization",
                  GroupNorm=getattr(nn, "GroupNorm", None),
                  LayerNorm=getattr(nn, "LayerNorm", None),
                  LocalResponseNorm=getattr(nn, "LocalResponseNorm", None),
                  CrossMapLRN2d=getattr(nn, "CrossMapLRN2d", None))
    _mk_nn_submod(_modules, modules_pkg, "instancenorm",
                  InstanceNorm1d=getattr(nn, "InstanceNorm1d", None),
                  InstanceNorm2d=getattr(nn, "InstanceNorm2d", None),
                  InstanceNorm3d=getattr(nn, "InstanceNorm3d", None))
    _mk_nn_submod(_modules, modules_pkg, "activation",
                  ReLU=getattr(nn, "ReLU", None), SiLU=getattr(nn, "SiLU", None),
                  Sigmoid=getattr(nn, "Sigmoid", None), Tanh=getattr(nn, "Tanh", None),
                  GELU=getattr(nn, "GELU", None), LeakyReLU=getattr(nn, "LeakyReLU", None))
    parallel_mod = _modules.get("torch.nn.parallel")
    if parallel_mod is None:
        parallel_mod = _types_nn_private.ModuleType("torch.nn.parallel")
        _modules["torch.nn.parallel"] = parallel_mod

    _DataParallel = _adapt_extra(_extra_api._DataParallel, active_registry)


    _DistributedDataParallel = _adapt_extra(_extra_api._DistributedDataParallel, active_registry)

    _DDPNoSync = _adapt_extra(_extra_api._DDPNoSync, active_registry)

    parallel_mod.DataParallel = getattr(parallel_mod, "DataParallel", _DataParallel)
    parallel_dp_mod = _modules.get("torch.nn.parallel.data_parallel")
    if parallel_dp_mod is None:
        parallel_dp_mod = _CallableDataParallelModule("torch.nn.parallel.data_parallel")
        _modules["torch.nn.parallel.data_parallel"] = parallel_dp_mod
    elif not isinstance(parallel_dp_mod, _CallableDataParallelModule):
        parallel_dp_mod.__class__ = _CallableDataParallelModule
    dp = parallel_mod.DataParallel
    dp.__module__ = parallel_dp_mod.__name__
    dp.__name__ = dp.__qualname__ = "DataParallel"
    parallel_dp_mod.DataParallel = dp
    parallel_dp_mod.data_parallel = _extra_api._parallel_data_parallel
    parallel_mod.data_parallel = parallel_dp_mod
    parallel_mod.DistributedDataParallel = getattr(
        parallel_mod, "DistributedDataParallel", _DistributedDataParallel)
    parallel_distributed_mod = _modules.get("torch.nn.parallel.distributed")
    if parallel_distributed_mod is None:
        parallel_distributed_mod = _types_nn_private.ModuleType("torch.nn.parallel.distributed")
        _modules["torch.nn.parallel.distributed"] = parallel_distributed_mod
    ddp = parallel_mod.DistributedDataParallel
    # Pickle resolves the adapted class through this frontend module.
    ddp.__module__ = parallel_distributed_mod.__name__
    ddp.__name__ = ddp.__qualname__ = "DistributedDataParallel"
    parallel_distributed_mod.DistributedDataParallel = ddp
    parallel_mod.distributed = parallel_distributed_mod
    parallel_sg_mod = _modules.get("torch.nn.parallel.scatter_gather")
    if parallel_sg_mod is None:
        parallel_sg_mod = _types_nn_private.ModuleType("torch.nn.parallel.scatter_gather")
        _modules["torch.nn.parallel.scatter_gather"] = parallel_sg_mod
    parallel_sg_mod.scatter = _extra_api._parallel_scatter
    parallel_sg_mod.scatter_kwargs = _extra_api._parallel_scatter_kwargs
    parallel_sg_mod.gather = _extra_api._parallel_gather
    parallel_mod.scatter_gather = parallel_sg_mod
    parallel_mod.scatter = _extra_api._parallel_scatter
    parallel_mod.scatter_kwargs = _extra_api._parallel_scatter_kwargs
    parallel_mod.gather = _extra_api._parallel_gather
    nn.DataParallel = parallel_mod.DataParallel
    nn.parallel = parallel_mod

    grad_mod = _modules.get("torch.nn.grad")
    if grad_mod is None:
        grad_mod = _types_nn_private.ModuleType("torch.nn.grad")
        _modules["torch.nn.grad"] = grad_mod
    for _gname in (
        "conv1d_input", "conv1d_weight",
        "conv2d_input", "conv2d_weight",
        "conv3d_input", "conv3d_weight",
    ):
        setattr(grad_mod, _gname, getattr(_extra_api, _gname))
    nn.grad = grad_mod
    if hasattr(nn, "functional") and not hasattr(nn.functional, "grad"):
        nn.functional.grad = grad_mod

    # transformers 4.56.x imports torch.nn.attention.flex_attention from
    # masking_utils when torch is reported available. TRELLIS does not execute
    # PyTorch flex attention through this API, but the namespace must exist for
    # lazy model imports such as DINOv3ViTModel.
    # torch.nn is the physical jittor.nn package, so keep its real attention
    # capability module intact and register the torch path as an alias.
    from jittor.nn import attention as _native_attn_mod
    from ..cuda.api import (
        SDPAParams as _SDPAParams,
        can_use_efficient_attention as _can_use_efficient_attention,
        can_use_flash_attention as _can_use_flash_attention,
    )
    from .bias import install_attention_bias as _install_attention_bias
    from .flex_attention import install_flex_attention as _install_flex_attention

    attn_mod = _modules.get("torch.nn.attention")
    if attn_mod is None or attn_mod is _native_attn_mod or getattr(attn_mod, "__name__", None) != "torch.nn.attention":
        attn_mod = _types_nn_private.ModuleType("torch.nn.attention")
    attn_mod.__path__ = getattr(attn_mod, "__path__", [])
    for _aname, _aval in vars(_native_attn_mod).items():
        if not _aname.startswith("__"):
            setattr(attn_mod, _aname, _aval)
    attn_mod.WARN_FOR_UNFUSED_KERNELS = getattr(attn_mod, "WARN_FOR_UNFUSED_KERNELS", False)

    def _raise_kernel_warnings(params):
        if getattr(attn_mod, "WARN_FOR_UNFUSED_KERNELS", False):
            from warnings import warn as _warn
            if not _can_use_efficient_attention(params):
                _warn("Efficient attention can't be used because:", stacklevel=2)
                _can_use_efficient_attention(params, True)
            if not _can_use_flash_attention(params):
                _warn("Flash attention can't be used because:", stacklevel=2)
                _can_use_flash_attention(params, True)

    _raise_kernel_warnings.__module__ = "torch.nn.attention"
    attn_mod._raise_kernel_warnings = _raise_kernel_warnings
    attn_mod.SDPBackend = SDPBackend
    attn_mod.sdpa_kernel = sdpa_kernel
    attn_mod.SDPAParams = _SDPAParams
    attn_mod.can_use_flash_attention = _can_use_flash_attention
    attn_mod.can_use_efficient_attention = _can_use_efficient_attention
    attn_mod.__all__ = [
        "SDPBackend",
        "sdpa_kernel",
        "WARN_FOR_UNFUSED_KERNELS",
    ]
    active_registry.publish("torch.nn.attention", attn_mod, replace=True)
    nn.attention = attn_mod

    if hasattr(_torch_target, "_C"):
        _torch_target._C._SDPBackend = SDPBackend
    if hasattr(_torch_target, "backends") and hasattr(_torch_target.backends, "cuda"):
        _torch_target.backends.cuda.SDPBackend = SDPBackend

    bias_mod = _install_attention_bias(active_registry)
    flex_mod = _install_flex_attention(active_registry)
    attn_mod.bias = bias_mod
    attn_mod.flex_attention = flex_mod

    # nn.utils.clip_grad_norm_/clip_grad_value_ (also provided by torch_shim,
    # but needed for the bare `import jittor as torch` path too).
    if not hasattr(nn, "utils") or not hasattr(getattr(nn, "utils", None), "clip_grad_norm_"):
        import types as _t
        _u = getattr(nn, "utils", None) or _t.ModuleType("torch.nn.utils")

        _u.clip_grad_norm_ = clip_grad_norm_
        _u.clip_grad_value_ = clip_grad_value_

        # --- weight_norm / spectral_norm (reparametrizations) ---
        # torch reparametrizes a module's `weight` param into other params/buffers and
        # recomputes `weight` before each forward via a pre-forward hook. jittor has a
        # single-slot pre-forward hook, so route every reparametrization through one
        # dispatcher that calls each registered recompute fn (supports weight_norm +
        # spectral_norm on the same module, and preserves any pre-existing hook).
        from jittor.nn.utils.weight_norm import (
            _ensure_reparam_hook,
            _norm_except_dim,
            remove_weight_norm as _native_remove_weight_norm,
            weight_norm as _native_weight_norm,
        )

        _u.weight_norm = weight_norm
        _u.remove_weight_norm = remove_weight_norm
        _u.spectral_norm = spectral_norm
        import types as _trnn
        _rnn = _trnn.ModuleType("torch.nn.utils.rnn")
        _rnn.pad_sequence = pad_sequence
        _u.rnn = _rnn
        _modules.setdefault("torch.nn.utils.rnn", _rnn)

        nn.utils = _u

    # Parametrized weight normalization exposes its original parameters under
    # a different checkpoint namespace from the legacy pre-forward hook.
    import types as _types_nn_utils
    _u = getattr(nn, "utils", None) or _types_nn_utils.ModuleType("torch.nn.utils")
    _u.__path__ = getattr(_u, "__path__", [])
    _modules.setdefault("torch.nn.utils", _u)
    nn.utils = _u
    from ..compat_final_batch45 import install_convert_parameters
    install_convert_parameters(_u, _modules)
    _fusion = _types_nn_utils.ModuleType("torch.nn.utils.fusion")
    _fusion.fuse_conv_bn_weights = _extra_api.fuse_conv_bn_weights
    _fusion.fuse_conv_bn_eval = _extra_api.fuse_conv_bn_eval
    _fusion.fuse_linear_bn_weights = _extra_api.fuse_linear_bn_weights
    _fusion.fuse_linear_bn_eval = _extra_api.fuse_linear_bn_eval
    _modules["torch.nn.utils.fusion"] = _fusion
    _u.fusion = _fusion
    _u.fuse_conv_bn_weights = _fusion.fuse_conv_bn_weights
    _u.fuse_conv_bn_eval = _fusion.fuse_conv_bn_eval
    _u.fuse_linear_bn_weights = _fusion.fuse_linear_bn_weights
    _u.fuse_linear_bn_eval = _fusion.fuse_linear_bn_eval
    register_api_bindings(_fusion, "torch.nn.utils.fusion",
        ("fuse_conv_bn_weights", "fuse_conv_bn_eval", "fuse_linear_bn_weights", "fuse_linear_bn_eval"),
        Fidelity.APPROXIMATE,
        "Inference-only fusion of convolution/linear and BatchNorm parameters.")
    _clip_grad = _types_nn_utils.ModuleType("torch.nn.utils.clip_grad")
    _clip_grad._get_total_norm = _get_total_norm
    _clip_grad.get_total_norm = _get_total_norm
    _clip_grad._clip_grads_with_norm_ = _clip_grads_with_norm_
    _clip_grad.clip_grads_with_norm_ = _clip_grads_with_norm_
    _clip_grad.clip_grad_norm_ = getattr(_u, "clip_grad_norm_", None)
    _clip_grad.clip_grad_value_ = getattr(_u, "clip_grad_value_", None)
    _modules["torch.nn.utils.clip_grad"] = _clip_grad
    _u.clip_grad = _clip_grad
    _u.get_total_norm = _get_total_norm
    _u.clip_grads_with_norm_ = _clip_grads_with_norm_
    if not hasattr(_u, "parametrize"):
        _parametrize = _types_nn_utils.ModuleType("torch.nn.utils.parametrize")
        _parametrize.register_parametrization = _api_parametrize_register_parametrization
        _parametrize.remove_parametrizations = _api_parametrize_remove_parametrizations
        _parametrize.is_parametrized = _api_parametrize_is_parametrized
        _parametrize.type_before_parametrizations = _api_parametrize_type_before_parametrizations
        _u.parametrize = _parametrize
        _modules["torch.nn.utils.parametrize"] = _parametrize
    else:
        _modules.setdefault("torch.nn.utils.parametrize", _u.parametrize)
    if not hasattr(_u.parametrize, "_cache_enabled"):
        _u.parametrize._cache_enabled = 0
    if not hasattr(_u.parametrize, "_cache"):
        _u.parametrize._cache = {}
    if not hasattr(_u.parametrize, "cached"):
        _u.parametrize.cached = _extra_api._make_parametrize_cached(_u.parametrize)
    if "torch.nn.common_types" not in _modules:
        import typing as _typing_ct
        _ct = _types_nn_utils.ModuleType("torch.nn.common_types")
        _T = _typing_ct.TypeVar("T")
        _ct.T = _T
        _ct._scalar_or_tuple_any_t = _typing_ct.Union[_T, _typing_ct.Tuple[_T, ...]]
        _ct._scalar_or_tuple_1_t = _typing_ct.Union[_T, _typing_ct.Tuple[_T]]
        _ct._scalar_or_tuple_2_t = _typing_ct.Union[_T, _typing_ct.Tuple[_T, _T]]
        _ct._scalar_or_tuple_3_t = _typing_ct.Union[_T, _typing_ct.Tuple[_T, _T, _T]]
        _ct._scalar_or_tuple_4_t = _typing_ct.Union[_T, _typing_ct.Tuple[_T, _T, _T, _T]]
        _ct._scalar_or_tuple_5_t = _typing_ct.Union[_T, _typing_ct.Tuple[_T, _T, _T, _T, _T]]
        _ct._scalar_or_tuple_6_t = _typing_ct.Union[_T, _typing_ct.Tuple[_T, _T, _T, _T, _T, _T]]
        _ct._size_any_t = _ct._scalar_or_tuple_any_t[int]
        _ct._size_1_t = _ct._scalar_or_tuple_1_t[int]
        _ct._size_2_t = _ct._scalar_or_tuple_2_t[int]
        _ct._size_3_t = _ct._scalar_or_tuple_3_t[int]
        _ct._size_4_t = _ct._scalar_or_tuple_4_t[int]
        _ct._size_5_t = _ct._scalar_or_tuple_5_t[int]
        _ct._size_6_t = _ct._scalar_or_tuple_6_t[int]
        _ct._size_any_opt_t = _ct._scalar_or_tuple_any_t[_typing_ct.Optional[int]]
        _ct._size_2_opt_t = _ct._scalar_or_tuple_2_t[_typing_ct.Optional[int]]
        _ct._size_3_opt_t = _ct._scalar_or_tuple_3_t[_typing_ct.Optional[int]]
        _ct._ratio_2_t = _ct._scalar_or_tuple_2_t[float]
        _ct._ratio_3_t = _ct._scalar_or_tuple_3_t[float]
        _ct._ratio_any_t = _ct._scalar_or_tuple_any_t[float]
        _ct._tensor_list_t = _ct._scalar_or_tuple_any_t[jt.Var]
        _ct._maybe_indices_t = _ct._scalar_or_tuple_2_t[jt.Var]
        _modules["torch.nn.common_types"] = _ct
        nn.common_types = _ct
    if not hasattr(_u, "fusion"):
        _fusion = _types_nn_utils.ModuleType("torch.nn.utils.fusion")
        _fusion.fuse_conv_bn_eval = _api_fuse_conv_bn_eval
        _fusion.fuse_conv_bn_weights = _api_fuse_conv_bn_weights
        _u.fusion = _fusion
        _modules["torch.nn.utils.fusion"] = _fusion
    else:
        _modules.setdefault("torch.nn.utils.fusion", _u.fusion)
    if not hasattr(_u, "parametrizations"):
        _parametrizations = _types_nn_utils.ModuleType("torch.nn.utils.parametrizations")
        _parametrizations.weight_norm = _api_parametrizations_weight_norm
        _parametrizations.spectral_norm = _api_parametrizations_spectral_norm
        _parametrizations.orthogonal = _api_parametrizations_orthogonal
        _u.parametrizations = _parametrizations
        _modules["torch.nn.utils.parametrizations"] = _parametrizations
    else:
        _u.parametrizations.spectral_norm = _api_parametrizations_spectral_norm
        _modules.setdefault("torch.nn.utils.parametrizations", _u.parametrizations)
    register_api_bindings(
        _u.parametrizations, "torch.nn.utils.parametrizations", ("weight_norm", "spectral_norm"),
        Fidelity.APPROXIMATE, "Weight normalization with original0/original1 parameter state.")
    register_api_bindings(
        _u.parametrize, "torch.nn.utils.parametrize",
        ("remove_parametrizations", "is_parametrized", "type_before_parametrizations"),
        Fidelity.APPROXIMATE, "Supports the weight-normalization parametrization.")

    # torchmetrics imports torch.nn.utils.rnn at module import time. Install the
    # module unconditionally because some bootstrap paths create nn.utils before
    # the clip/weight-norm block above runs.
    import builtins as _builtins_rnn
    import collections as _collections_rnn
    _rnn = getattr(_u, "rnn", None)
    if _rnn is None:
        _rnn = _types_nn_utils.ModuleType("torch.nn.utils.rnn")

    _rnn.pad_sequence = _rnn_pad_sequence
    _rnn.pack_padded_sequence = pack_padded_sequence
    _rnn.pad_packed_sequence = pad_packed_sequence
    _rnn.PackedSequence = PackedSequence
    _u.rnn = _rnn
    _modules["torch.nn.utils.rnn"] = _rnn

    if "torch.nn.utils.prune" not in _modules:
        _prune = _types_nn_utils.ModuleType("torch.nn.utils.prune")


        BasePruningMethod = _adapt_extra(_extra_api.BasePruningMethod, active_registry)

        L1Unstructured = _adapt_extra(_extra_api.L1Unstructured, active_registry)

        RandomUnstructured = _adapt_extra(_extra_api.RandomUnstructured, active_registry)

        LnStructured = _adapt_extra(_extra_api.LnStructured, active_registry)

        RandomStructured = _adapt_extra(_extra_api.RandomStructured, active_registry)

        _prune.BasePruningMethod = BasePruningMethod
        _prune.L1Unstructured = L1Unstructured
        _prune.RandomUnstructured = RandomUnstructured
        _prune.LnStructured = LnStructured
        _prune.RandomStructured = RandomStructured
        _prune.l1_unstructured = _unsupported_prune
        _prune.random_unstructured = _unsupported_prune
        _prune.ln_structured = _unsupported_prune
        _prune.random_structured = _unsupported_prune
        _prune.global_unstructured = _unsupported_prune
        _prune.remove = _unsupported_prune
        _prune.is_pruned = _api_prune_is_pruned
        _modules["torch.nn.utils.prune"] = _prune
    _u.prune = _modules["torch.nn.utils.prune"]
    if "torch.nn.utils._named_member_accessor" not in _modules:
        _named_accessor = _types_nn_utils.ModuleType("torch.nn.utils._named_member_accessor")
        _named_accessor.swap_tensor = swap_tensor
        _modules["torch.nn.utils._named_member_accessor"] = _named_accessor
    _u._named_member_accessor = _modules["torch.nn.utils._named_member_accessor"]
    if "torch.nn.utils._per_sample_grad" not in _modules:
        _psg = _types_nn_utils.ModuleType("torch.nn.utils._per_sample_grad")
        _psg.call_for_per_sample_grads = _extra_api._call_for_per_sample_grads
        _modules["torch.nn.utils._per_sample_grad"] = _psg
    _u._per_sample_grad = _modules["torch.nn.utils._per_sample_grad"]

    if not hasattr(nn, "CELU"):           # timm uses nn.CELU
        CELU = _adapt_extra(_extra_api.CELU, active_registry)
        nn.CELU = CELU
    # A batch of standard torch activations jittor.nn may lack (timm's act-layer
    # registry references all of them at import). All are pure elementwise.
    if not hasattr(nn, "SELU"):
        _SELU_S, _SELU_A = 1.0507009873554805, 1.6732632423543772
        SELU = _adapt_extra(_extra_api.SELU, active_registry)
        nn.SELU = SELU
    if not hasattr(nn, "Softsign"):
        Softsign = _adapt_extra(_extra_api.Softsign, active_registry)
        nn.Softsign = Softsign
    if not hasattr(nn, "Tanhshrink"):
        Tanhshrink = _adapt_extra(_extra_api.Tanhshrink, active_registry)
        nn.Tanhshrink = Tanhshrink
    if not hasattr(nn, "Softplus"):
        Softplus = _adapt_extra(_extra_api.Softplus, active_registry)
        nn.Softplus = Softplus
    if not hasattr(nn, "Hardshrink"):
        Hardshrink = _adapt_extra(_extra_api.Hardshrink, active_registry)
        nn.Hardshrink = Hardshrink
    if not hasattr(nn, "Softshrink"):
        Softshrink = _adapt_extra(_extra_api.Softshrink, active_registry)
        nn.Softshrink = Softshrink
    if not hasattr(nn, "Hardtanh"):
        nn.Hardtanh = _adapt_extra(_extra_api.Hardtanh, active_registry)
    if not hasattr(nn, "Identity"):
        Identity = _adapt_extra(_extra_api.Identity, active_registry)
        nn.Identity = Identity
    # ModuleList/Sequential/ModuleDict usually exist; alias ParameterList if not
    if not hasattr(nn, "ParameterList"):
        nn.ParameterList = nn.ModuleList if hasattr(nn, "ModuleList") else list
    # ModuleDict (peft LoRA layers need it); jittor lacks it.
    if not hasattr(nn, "ModuleDict"):
        ModuleDict = _adapt_extra(_extra_api.ModuleDict, active_registry)
        nn.ModuleDict = ModuleDict

    # Layer classes torch has that jittor.nn may lack -- needed at least for
    # isinstance() checks in model init. Provide a distinct empty subclass so
    # isinstance discrimination still works.
    if not hasattr(nn, "ConvTranspose1d"):
        ConvTranspose1d = _adapt_extra(_extra_api.ConvTranspose1d, active_registry)
        nn.ConvTranspose1d = ConvTranspose1d
    if not hasattr(nn, "RMSNorm"):
        RMSNorm = _adapt_extra(_extra_api.RMSNorm, active_registry)
        nn.RMSNorm = RMSNorm
    # Transformer modules build on the canonical jittor.nn.MultiheadAttention.
    import jittor as _jtm


    if not hasattr(nn, "TransformerEncoderLayer"):
        TransformerEncoderLayer = _adapt_extra(_extra_api.TransformerEncoderLayer, active_registry)
        nn.TransformerEncoderLayer = TransformerEncoderLayer

    if not hasattr(nn, "TransformerEncoder"):
        import copy as _copy
        TransformerEncoder = _adapt_extra(_extra_api.TransformerEncoder, active_registry)
        nn.TransformerEncoder = TransformerEncoder

    if not hasattr(nn, "TransformerDecoderLayer"):
        TransformerDecoderLayer = _adapt_extra(_extra_api.TransformerDecoderLayer, active_registry)
        nn.TransformerDecoderLayer = TransformerDecoderLayer

    if not hasattr(nn, "TransformerDecoder"):
        import copy as _copy2
        TransformerDecoder = _adapt_extra(_extra_api.TransformerDecoder, active_registry)
        nn.TransformerDecoder = TransformerDecoder

    if not hasattr(nn, "Transformer"):
        Transformer = _adapt_extra(_extra_api.Transformer, active_registry)
        nn.Transformer = Transformer

    # ---- nn.functional extras used by mmdetection (not auto-copied from jittor.nn) ----
    F = nn.functional
    F.local_response_norm = _extra_api._local_response_norm
    if not hasattr(F, "_Reduction"):
        # torch's private reduction-string -> enum helper; mmdet's loss utils do
        # `F._Reduction.get_enum(reduction)` then branch 0/1/2 = none/mean/sum.
        _Reduction = _adapt_extra(_extra_api._Reduction, active_registry)
        F._Reduction = _Reduction
    if not hasattr(F, "adaptive_max_pool2d"):
        F.adaptive_max_pool2d = _adaptive_max_pool2d
    if not getattr(F, "_torch_linear_wrapped", False):
        # torch's F.linear accepts a 1-D weight (matrix-vector product), e.g. GFL's
        # Integral does F.linear(x[N,K], project[K]) -> [N]; jittor's linear asserts 2-D.
        _jt_linear = F.linear
        F.linear = _linear
        F._torch_linear_wrapped = True
    if not hasattr(F, "relu_"):
        F.relu_ = _api_F_relu_   # in-place relu (graph-equivalent)
    if not hasattr(F, "upsample_bilinear"):
        # deprecated torch alias == interpolate(mode='bilinear', align_corners=True)
        F.upsample_bilinear = _upsample_bilinear
    F.upsample = _upsample

    # torch's nn.Conv2d exposes .transposed / .output_padding (torchvision &
    # mmcv's ConvModule read them to introspect the layer); jittor's Conv lacks
    # them. Add torch-compatible class attributes.
    for _cn in ("Conv", "Conv1d", "Conv2d", "Conv3d"):
        _c = getattr(nn, _cn, None)
        if _c is not None:
            if not hasattr(_c, "transposed"):
                _c.transposed = False
            if not hasattr(_c, "output_padding"):
                _c.output_padding = (0, 0)
            _c.reset_parameters = _conv_reset_parameters
            if _cn == "Conv2d":
                _c._init_conv2d_parameters = _extra_api._init_conv2d_parameters
    for _cn in (
        "ConvTranspose", "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d"
    ):
        _c = getattr(nn, _cn, None)
        if _c is not None:
            _c.transposed = True
            if not hasattr(_c, "output_padding"):
                _c.output_padding = (0, 0)
            _c.reset_parameters = _conv_reset_parameters
    _ct2d = getattr(nn, "ConvTranspose2d", None)
    if _ct2d is not None and not getattr(_ct2d, "_torch_nhwc_peel_patched", False):
        _ct2d._orig_ct2d_fn = _ct2d.execute
        _ct2d.execute = _conv_transpose2d_execute
        _ct2d._torch_nhwc_peel_patched = True

    # torch's nn.Dropout/Dropout2d/Dropout3d take an `inplace` kwarg that jittor's
    # native classes historically lacked. Wire the Torch initializer and inplace
    # execution path so inplace checks and storage writebacks follow Torch semantics.
    for _dn in ("Dropout", "Dropout2d", "Dropout3d"):
        _dc = getattr(nn, _dn, None)
        if _dc is not None and not getattr(_dc, "_torch_inplace_patched", False):
            _dc.__init__ = _extra_api._dropout_init
            _dc.execute = _extra_api._dropout_execute
            _dc._torch_inplace_patched = True

    from .repr_contracts import install_repr_and_identities

    _install_module_methods(nn, registry)

    linear_cls = getattr(nn, "Linear", None)
    if linear_cls is not None and not getattr(linear_cls, "_torch_dtype_patched", False):
        native_linear_init = linear_cls.__init__


        linear_cls.__init__ = linear_init
        linear_cls.reset_parameters = _linear_reset_parameters
        linear_cls._torch_dtype_patched = True
    if linear_cls is not None and not hasattr(nn, "LazyLinear"):
        nn.LazyLinear = make_lazy_linear(_torch_target, UninitializedParameter)
        non_dyn_linear = make_non_dynamically_quantizable_linear(_torch_target)
        _mk_nn_submod(
            _modules, modules_pkg, "linear",
            Linear=linear_cls,
            LazyLinear=nn.LazyLinear,
            NonDynamicallyQuantizableLinear=non_dyn_linear,
        )
        register_api_bindings(
            nn, "torch.nn", ("LazyLinear",), Fidelity.APPROXIMATE,
            "Lazy affine parameters materialize in place from input or a checkpoint",
        )
        register_api_bindings(
            _modules["torch.nn.modules.linear"], "torch.nn.modules.linear",
            ("NonDynamicallyQuantizableLinear",), Fidelity.APPROXIMATE,
            "Linear subclass marker used by quantization passes such as TorchAO",
        )

    ln_cls = getattr(nn, "LayerNorm", None)
    if ln_cls is not None and not getattr(ln_cls, "_torch_plain_ln_patched", False):
        ln_cls._orig_ln_init = ln_cls.__init__
        ln_cls._plain_layer_norm_execute = _plain_layer_norm_execute
        ln_cls.__init__ = _layer_norm_init
        ln_cls.reset_parameters = _layer_norm_reset_parameters
        ln_cls._torch_plain_ln_patched = True

    for _in_name in ("InstanceNorm", "InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d"):
        _in_cls = getattr(nn, _in_name, None)
        if _in_cls is not None and not hasattr(_in_cls, "_orig_in_init"):
            _in_cls._orig_in_init = vars(_in_cls)["__init__"]
            _in_cls.__init__ = _instance_norm_torch_init

    gn_cls = getattr(nn, "GroupNorm", None)
    if gn_cls is not None and not hasattr(gn_cls, "_orig_gn_init"):
        gn_cls._orig_gn_init = vars(gn_cls)["__init__"]
        gn_cls.__init__ = _group_norm_torch_init

    mha_cls = getattr(nn, "MultiheadAttention", None)
    if mha_cls is not None and not hasattr(mha_cls, "_orig_mha_init"):
        mha_cls._orig_mha_init = vars(mha_cls)["__init__"]
        mha_cls.__init__ = _multihead_attention_torch_init

    ml_cls = getattr(nn, "ModuleList", None)
    if ml_cls is not None and not hasattr(ml_cls, "_orig_modulelist_init"):
        ml_cls._orig_modulelist_init = vars(ml_cls)["__init__"]
        ml_cls.__init__ = _module_list_torch_init

    embedding_cls = getattr(nn, "Embedding", None)
    if (embedding_cls is not None and
            not getattr(embedding_cls, "_torch_dtype_patched", False)):
        native_embedding_init = embedding_cls.__init__
        embedding_cls._plain_tensor_types = (jt.Var, _torch_target.Tensor, nn.Parameter)

        embedding_cls.__init__ = embedding_init
        embedding_cls.execute = _extra_api.embedding_execute
        embedding_cls.from_pretrained = classmethod(embedding_from_pretrained)
        embedding_cls.reset_parameters = _embedding_reset_parameters
        embedding_cls._torch_dtype_patched = True

    embedding_bag_cls = getattr(nn, "EmbeddingBag", None)
    if (embedding_bag_cls is not None and
            not getattr(embedding_bag_cls, "_torch_tf_patched", False)):
        embedding_bag_cls._plain_tensor_types = (jt.Var, _torch_target.Tensor, nn.Parameter, type(None))
        embedding_bag_cls.execute = _extra_api.embedding_bag_execute
        embedding_bag_cls._torch_tf_patched = True

    nn.Upsample = _adapt_extra(_extra_api.Upsample, active_registry)
    install_repr_and_identities(nn, modules_pkg, active_registry)

    # Populate torch.nn.modules.activation with all activation classes and __all__
    _act_names = (
        "CELU", "ELU", "GELU", "GLU", "Hardshrink", "Hardsigmoid", "Hardswish",
        "Hardtanh", "LeakyReLU", "LogSigmoid", "LogSoftmax", "Mish",
        "MultiheadAttention", "PReLU", "ReLU", "ReLU6", "RReLU", "SELU",
        "SiLU", "Sigmoid", "Softmax", "Softmax2d", "Softmin", "Softplus",
        "Softshrink", "Softsign", "Tanh", "Tanhshrink", "Threshold",
    )
    _act_kwargs = {name: getattr(nn, name) for name in _act_names if hasattr(nn, name)}
    _act_mod = _mk_nn_submod(_modules, modules_pkg, "activation", **_act_kwargs)
    _act_mod.__all__ = sorted(
        k for k in vars(_act_mod) if k and k[0].isupper() and not k.startswith("_")
    )

    # Sync all nn layer classes installed after install_module_namespace onto torch.nn.modules
    for _cls_name in dir(nn):
        if _cls_name and _cls_name[0].isupper() and not hasattr(modules_pkg, _cls_name):
            try:
                setattr(modules_pkg, _cls_name, getattr(nn, _cls_name))
            except (AttributeError, TypeError) as exc:
                swallowed("torch/installers/nn/extras.py sync nn.modules", exc)

    get_install_context(_torch_target).state["nn_extra_native"] = MappingProxyType({
        "_jt_linear": locals().get("_jt_linear"),
        "native_linear_init": locals().get("native_linear_init"),
        "native_embedding_init": locals().get("native_embedding_init"),
    })

    register_api_bindings(nn, 'torch.nn',
        ('CELU', 'ConvTranspose1d', 'DataParallel', 'Hardshrink', 'Hardsigmoid', 'Hardswish', 'Hardtanh', 'Identity', 'ModuleDict', 'Parameter', 'ParameterList', 'RMSNorm', 'SELU', 'Softplus', 'Softshrink', 'Softsign', 'SyncBatchNorm', 'Tanhshrink', 'Transformer', 'TransformerDecoder', 'TransformerDecoderLayer', 'TransformerEncoder', 'TransformerEncoderLayer', 'attention', 'parallel', 'parameter', 'utils') + tuple(()),
        Fidelity.APPROXIMATE, 'Native neural-network implementations and installation-owned layer adapters; unsupported Torch modes and parameter subsets remain restricted')
    register_api_bindings(F, "torch.nn.functional", ("linear",),
        Fidelity.APPROXIMATE, "Native linear mathematics with frontend dtype promotion and installation-owned delegates")
    register_api_bindings(nn, "torch.nn", ("LocalResponseNorm",),
        Fidelity.APPROXIMATE, "Channel-window normalization implemented with native average pooling")
    register_api_bindings(F, "torch.nn.functional", ("local_response_norm",),
        Fidelity.APPROXIMATE, "Channel-window normalization implemented with native average pooling")
    register_api_bindings(
        nn.utils, "torch.nn.utils",
        ("clip_grad_norm_", "clip_grad_value_", "weight_norm", "remove_weight_norm",
         "spectral_norm", "get_total_norm", "clip_grads_with_norm_"),
        Fidelity.APPROXIMATE, "Native gradient and reparametrization operations; "
        "distributed, hook, dtype and foreach restrictions apply")
    register_api_bindings(
        parallel_mod, "torch.nn.parallel", ("DataParallel", "DistributedDataParallel"),
        Fidelity.APPROXIMATE, "Native module wrapper and registered collectives; "
        "the complete Torch process-group and bucket interface is not supported")
    register_api_bindings(
        attn_mod, "torch.nn.attention",
        ("SDPBackend", "sdpa_kernel", "SDPAParams", "can_use_flash_attention", "can_use_efficient_attention"),
        Fidelity.APPROXIMATE, "Scopes constrain available SDPA engines and priority order")
    register_api_bindings(
        bias_mod, "torch.nn.attention.bias",
        ("CausalVariant", "CausalBias", "causal_upper_left", "causal_lower_right",
         "SDPAParams", "can_use_flash_attention", "can_use_efficient_attention", "is_flash_attention_available"),
        Fidelity.APPROXIMATE, "Upper-left and lower-right causal attention bias subclasses for SDPA")
    register_api_bindings(
        flex_mod, "torch.nn.attention.flex_attention",
        ("BlockMask", "flex_attention", "AuxOutput", "AuxRequest", "create_block_mask",
         "create_mask", "or_masks", "and_masks", "noop_mask"),
        Fidelity.APPROXIMATE, "Eager block-mask construction and unfused flex_attention math execution")
    for _path, _names in (
        ("torch.nn.utils.parametrize", ("register_parametrization",)),
        ("torch.nn.utils.prune", ("is_pruned",)),
    ):
        _namespace = _modules.get(_path)
        if _namespace is not None:
            register_api_bindings(_namespace, _path, _names, Fidelity.UNIMPLEMENTED,
                "Import compatibility only: raises or returns a placeholder without "
                "implementing the requested transformation")
