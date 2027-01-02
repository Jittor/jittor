"""Torch nn.Module repr/extra_repr, class identity, and constructor validation contracts."""

import inspect
import re
import types

from ...nn_frontend import LayerInitializer


_BIND_ERROR_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_.]*\(\) "
    r"((?:missing \d+ required |got an unexpected keyword argument |takes |got multiple values for argument ).*)"
)

_POSITIONAL_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


def _addindent(text, num_spaces):
    lines = text.split("\n")
    if len(lines) == 1:
        return text
    first = lines.pop(0)
    prefix = " " * num_spaces
    lines = [prefix + line for line in lines]
    return first + "\n" + "\n".join(lines)


def _module_repr(self):
    extra_lines = []
    extra_repr = self.extra_repr()
    if extra_repr:
        extra_lines = extra_repr.split("\n")
    child_lines = []
    for key, module in self._modules.items():
        mod_str = repr(module)
        mod_str = _addindent(mod_str, 2)
        child_lines.append("(" + key + "): " + mod_str)
    lines = extra_lines + child_lines
    main_str = self._get_name() + "("
    if lines:
        if len(extra_lines) == 1 and not child_lines:
            main_str += extra_lines[0]
        else:
            main_str += "\n  " + "\n  ".join(lines) + "\n"
    main_str += ")"
    return main_str


def _torch_module_init(self, *args, **kwargs):
    if args or kwargs:
        cls = type(self)
        mro = cls.__mro__
        native_mod = cls._torch_native_module
        if mro[mro.index(native_mod) + 1] is object:
            if kwargs:
                bad = next(iter(kwargs))
                raise TypeError(
                    f"{cls.__name__}.__init__() got an unexpected keyword argument {bad!r}"
                )
            given = len(args) + 1
            raise TypeError(
                f"{cls.__name__}.__init__() takes 1 positional argument but {given} were given"
            )
    type(self)._torch_native_module.__init__(self, *args, **kwargs)


_torch_module_init.__qualname__ = "Module.__init__"


def _signature_pos_bounds(sig):
    params = tuple(sig.parameters.values())
    if not params:
        return 0, 0
    min_pos = 1
    max_pos = 1
    for param in params[1:]:
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            return min_pos, None
        if param.kind in _POSITIONAL_KINDS:
            max_pos += 1
            if param.default is inspect.Parameter.empty:
                min_pos += 1
    return min_pos, max_pos


class _TorchCtorWrapper(LayerInitializer):
    """Wrap a LayerInitializer to preserve Torch class names in TypeErrors and optional post-init."""

    def __init__(self, orig, display_name, post_init=None):
        self._orig = orig
        self._display = display_name
        self._post_init = post_init
        self.__wrapped__ = orig
        self.__name__ = "__init__"
        self.__qualname__ = display_name
        self._sig = inspect.signature(orig)
        self.__signature__ = self._sig
        self._min_pos, self._max_pos = _signature_pos_bounds(self._sig)

    def __getattr__(self, name):
        return getattr(self._orig, name)

    def __get__(self, instance, owner=None):
        return self if instance is None else types.MethodType(self, instance)

    def _format_type_error(self, exc, args):
        msg = str(exc)
        if msg.startswith("got an unexpected keyword argument "):
            return f"{self._display}() {msg}"
        if msg == "too many positional arguments":
            given = len(args) + 1
            if self._max_pos is not None:
                if self._min_pos == self._max_pos:
                    noun = "argument" if self._max_pos == 1 else "arguments"
                    return (
                        f"{self._display}() takes {self._max_pos} positional {noun} "
                        f"but {given} were given"
                    )
                return (
                    f"{self._display}() takes from {self._min_pos} to {self._max_pos} "
                    f"positional arguments but {given} were given"
                )
            return f"{self._display}() {msg}"
        if msg.startswith("multiple values for argument "):
            return f"{self._display}() got {msg}"
        match = _BIND_ERROR_RE.match(msg)
        if match is not None:
            return f"{self._display}() {match.group(1)}"
        return None

    def __call__(self, module, *args, **kwargs):
        try:
            result = self._orig(module, *args, **kwargs)
        except TypeError as exc:
            formatted = self._format_type_error(exc, args)
            if formatted is not None:
                raise TypeError(formatted) from None
            raise
        if self._post_init is not None:
            self._post_init(module)
        return result


def _linear_extra_repr(self):
    return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


def _bilinear_extra_repr(self):
    return (
        f"in1_features={self.in1_features}, in2_features={self.in2_features}, "
        f"out_features={self.out_features}, bias={self.bias is not None}"
    )


def _conv_extra_repr(self):
    s = f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}"
    if self.padding != (0,) * len(self.padding):
        s += f", padding={self.padding}"
    if self.dilation != (1,) * len(self.dilation):
        s += f", dilation={self.dilation}"
    output_padding = getattr(self, "output_padding", (0,))
    if output_padding != (0,) * len(output_padding):
        s += f", output_padding={output_padding}"
    if self.groups != 1:
        s += f", groups={self.groups}"
    if self.bias is None:
        s += ", bias=False"
    padding_mode = getattr(self, "padding_mode", "zeros")
    if padding_mode != "zeros":
        s += f", padding_mode={padding_mode}"
    return s


def _norm_track_extra_repr(self):
    return (
        f"{self.num_features}, eps={self.eps}, momentum={self.momentum}, "
        f"affine={self.affine}, track_running_stats={self.track_running_stats}"
    )


def _group_norm_extra_repr(self):
    return f"{self.num_groups}, {self.num_channels}, eps={self.eps}, affine={self.affine}"


def _layer_norm_extra_repr(self):
    return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


def _embedding_extra_repr(self):
    s = f"{self.num_embeddings}, {self.embedding_dim}"
    if self.padding_idx is not None:
        s += f", padding_idx={self.padding_idx}"
    if self.max_norm is not None:
        s += f", max_norm={self.max_norm}"
    if self.norm_type != 2:
        s += f", norm_type={self.norm_type}"
    if self.scale_grad_by_freq is not False:
        s += f", scale_grad_by_freq={self.scale_grad_by_freq}"
    if self.sparse is not False:
        s += ", sparse=True"
    return s


def _embedding_bag_extra_repr(self):
    return f"{_embedding_extra_repr(self)}, mode={self.mode!r}"


def _rnn_extra_repr(self):
    s = f"{self.input_size}, {self.hidden_size}"
    if getattr(self, "proj_size", 0) > 0:
        s += f", proj_size={self.proj_size}"
    if self.num_layers != 1:
        s += f", num_layers={self.num_layers}"
    if self.bias is not True:
        s += f", bias={self.bias}"
    if self.batch_first is not False:
        s += f", batch_first={self.batch_first}"
    if self.dropout != 0:
        s += f", dropout={self.dropout}"
    if self.bidirectional is not False:
        s += f", bidirectional={self.bidirectional}"
    return s


def _rnn_cell_extra_repr(self):
    s = f"{self.input_size}, {self.hidden_size}"
    if not self.bias:
        s += ", bias=False"
    nonlinearity = getattr(self, "nonlinearity", None)
    if nonlinearity is not None and nonlinearity != "tanh":
        s += f", nonlinearity={nonlinearity}"
    return s


def _flatten_extra_repr(self):
    return f"start_dim={self.start_dim}, end_dim={self.end_dim}"


def _unflatten_extra_repr(self):
    return f"dim={self.dim}, unflattened_size={self.unflattened_size}"


def _upsample_extra_repr(self):
    if self.scale_factor is not None:
        info = "scale_factor=" + repr(self.scale_factor)
    else:
        info = "size=" + repr(self.size)
    mode = getattr(self, "mode", None)
    if mode is None:
        mode = "bilinear" if type(self).__name__ == "UpsamplingBilinear2d" else "nearest"
    info += ", mode=" + repr(mode)
    return info


def _pixel_shuffle_extra_repr(self):
    return f"upscale_factor={self.upscale_factor}"


def _pixel_unshuffle_extra_repr(self):
    return f"downscale_factor={self.downscale_factor}"


def _channel_shuffle_extra_repr(self):
    return f"groups={self.groups}"


def _max_pool_extra_repr(self):
    return (
        f"kernel_size={self.kernel_size}, stride={self.stride}, "
        f"padding={self.padding}, dilation={self.dilation}, ceil_mode={self.ceil_mode}"
    )


def _avg_pool1d_extra_repr(self):
    ks = (self.kernel_size,) if isinstance(self.kernel_size, int) else tuple(self.kernel_size)
    st = (self.stride,) if isinstance(self.stride, int) else tuple(self.stride)
    pd = (self.padding,) if isinstance(self.padding, int) else tuple(self.padding)
    return f"kernel_size={ks}, stride={st}, padding={pd}"


def _avg_pool_extra_repr(self):
    return f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"


def _adaptive_pool_extra_repr(self):
    return f"output_size={self.output_size}"


def _max_unpool_extra_repr(self):
    return f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"


def _fold_extra_repr(self):
    return (
        f"output_size={self.output_size}, kernel_size={self.kernel_size}, "
        f"dilation={self.dilation}, padding={self.padding}, stride={self.stride}"
    )


def _unfold_extra_repr(self):
    return (
        f"kernel_size={self.kernel_size}, dilation={self.dilation}, "
        f"padding={self.padding}, stride={self.stride}"
    )


def _pad_tuple_extra_repr(self):
    padding = self.padding
    if isinstance(padding, int):
        padding = (padding, padding, padding, padding)
    return f"{padding}"


def _constant_pad_extra_repr(self):
    return f"padding={self.padding}, value={self.value}"


def _inplace_only_extra_repr(self):
    return "inplace=True" if self.inplace else ""


def _leaky_relu_extra_repr(self):
    inplace = ", inplace=True" if self.inplace else ""
    return f"negative_slope={self.negative_slope}{inplace}"


def _alpha_inplace_extra_repr(self):
    inplace = ", inplace=True" if self.inplace else ""
    return f"alpha={self.alpha}{inplace}"


def _rrelu_extra_repr(self):
    inplace = ", inplace=True" if self.inplace else ""
    return f"lower={self.lower}, upper={self.upper}{inplace}"


def _threshold_extra_repr(self):
    inplace = ", inplace=True" if self.inplace else ""
    return f"threshold={self.threshold}, value={self.value}{inplace}"


def _softplus_extra_repr(self):
    return f"beta={self.beta}, threshold={self.threshold}"


def _shrink_extra_repr(self):
    return f"{self.lambd}"


def _dim_extra_repr(self):
    return f"dim={self.dim}"


def _gelu_extra_repr(self):
    return f"approximate={self.approximate!r}"


def _prelu_extra_repr(self):
    return f"num_parameters={self.num_parameters}"


def _hide_pool_internal_layer(module):
    layer = vars(module).pop("_layer", None)
    if layer is not None:
        object.__setattr__(module, "_pool_box", (layer,))


def _get_pool_layer(self):
    box = vars(self).get("_pool_box")
    if box is not None:
        return box[0]
    return vars(self)["_layer"]


def _set_pool_layer(self, value):
    object.__setattr__(self, "_pool_box", (value,))


def _upgrade_mha_out_proj(module):
    out_proj = getattr(module, "out_proj", None)
    if out_proj is None:
        return
    linear_cls = getattr(type(module), "_torch_linear_cls", None)
    ndq_cls = getattr(type(module), "_torch_ndq_linear_cls", None)
    if linear_cls is not None and ndq_cls is not None and type(out_proj) is linear_cls:
        out_proj.__class__ = ndq_cls


_EXTRA_REPR_TABLE = {
    "Linear": _linear_extra_repr,
    "Bilinear": _bilinear_extra_repr,
    "Conv": _conv_extra_repr,
    "Conv1d": _conv_extra_repr,
    "Conv2d": _conv_extra_repr,
    "Conv3d": _conv_extra_repr,
    "ConvTranspose": _conv_extra_repr,
    "ConvTranspose1d": _conv_extra_repr,
    "ConvTranspose2d": _conv_extra_repr,
    "ConvTranspose3d": _conv_extra_repr,
    "BatchNorm": _norm_track_extra_repr,
    "BatchNorm1d": _norm_track_extra_repr,
    "BatchNorm2d": _norm_track_extra_repr,
    "BatchNorm3d": _norm_track_extra_repr,
    "SyncBatchNorm": _norm_track_extra_repr,
    "InstanceNorm": _norm_track_extra_repr,
    "InstanceNorm1d": _norm_track_extra_repr,
    "InstanceNorm2d": _norm_track_extra_repr,
    "InstanceNorm3d": _norm_track_extra_repr,
    "GroupNorm": _group_norm_extra_repr,
    "LayerNorm": _layer_norm_extra_repr,
    "RMSNorm": _layer_norm_extra_repr,
    "Embedding": _embedding_extra_repr,
    "EmbeddingBag": _embedding_bag_extra_repr,
    "RNNBase": _rnn_extra_repr,
    "RNN": _rnn_extra_repr,
    "LSTM": _rnn_extra_repr,
    "GRU": _rnn_extra_repr,
    "RNNCell": _rnn_cell_extra_repr,
    "LSTMCell": _rnn_cell_extra_repr,
    "GRUCell": _rnn_cell_extra_repr,
    "Flatten": _flatten_extra_repr,
    "Unflatten": _unflatten_extra_repr,
    "Upsample": _upsample_extra_repr,
    "UpsamplingNearest2d": _upsample_extra_repr,
    "UpsamplingBilinear2d": _upsample_extra_repr,
    "PixelShuffle": _pixel_shuffle_extra_repr,
    "PixelUnshuffle": _pixel_unshuffle_extra_repr,
    "ChannelShuffle": _channel_shuffle_extra_repr,
    "MaxPool1d": _max_pool_extra_repr,
    "MaxPool2d": _max_pool_extra_repr,
    "MaxPool3d": _max_pool_extra_repr,
    "AvgPool1d": _avg_pool1d_extra_repr,
    "AvgPool2d": _avg_pool_extra_repr,
    "AvgPool3d": _avg_pool_extra_repr,
    "AdaptiveAvgPool1d": _adaptive_pool_extra_repr,
    "AdaptiveAvgPool2d": _adaptive_pool_extra_repr,
    "AdaptiveAvgPool3d": _adaptive_pool_extra_repr,
    "AdaptiveMaxPool1d": _adaptive_pool_extra_repr,
    "AdaptiveMaxPool2d": _adaptive_pool_extra_repr,
    "AdaptiveMaxPool3d": _adaptive_pool_extra_repr,
    "MaxUnpool2d": _max_unpool_extra_repr,
    "MaxUnpool3d": _max_unpool_extra_repr,
    "Fold": _fold_extra_repr,
    "Unfold": _unfold_extra_repr,
    "ReflectionPad1d": _pad_tuple_extra_repr,
    "ReflectionPad2d": _pad_tuple_extra_repr,
    "ReplicationPad1d": _pad_tuple_extra_repr,
    "ReplicationPad2d": _pad_tuple_extra_repr,
    "ZeroPad2d": _pad_tuple_extra_repr,
    "ConstantPad1d": _constant_pad_extra_repr,
    "ConstantPad2d": _constant_pad_extra_repr,
    "ConstantPad3d": _constant_pad_extra_repr,
    "ReLU": _inplace_only_extra_repr,
    "ReLU6": _inplace_only_extra_repr,
    "SiLU": _inplace_only_extra_repr,
    "Mish": _inplace_only_extra_repr,
    "SELU": _inplace_only_extra_repr,
    "LeakyReLU": _leaky_relu_extra_repr,
    "ELU": _alpha_inplace_extra_repr,
    "CELU": _alpha_inplace_extra_repr,
    "RReLU": _rrelu_extra_repr,
    "Threshold": _threshold_extra_repr,
    "Softplus": _softplus_extra_repr,
    "Hardshrink": _shrink_extra_repr,
    "Softshrink": _shrink_extra_repr,
    "Softmax": _dim_extra_repr,
    "LogSoftmax": _dim_extra_repr,
    "Softmin": _dim_extra_repr,
    "GELU": _gelu_extra_repr,
    "PReLU": _prelu_extra_repr,
    "GLU": _dim_extra_repr,
}


_CTOR_DISPLAY_NAMES = {
    "BatchNorm": "_BatchNorm.__init__",
    "BatchNorm1d": "_BatchNorm.__init__",
    "BatchNorm2d": "_BatchNorm.__init__",
    "BatchNorm3d": "_BatchNorm.__init__",
    "InstanceNorm": "_InstanceNorm.__init__",
    "InstanceNorm1d": "_InstanceNorm.__init__",
    "InstanceNorm2d": "_InstanceNorm.__init__",
    "InstanceNorm3d": "_InstanceNorm.__init__",
    "LSTM": "RNNBase.__init__",
    "GRU": "RNNBase.__init__",
    "RNN": "RNNBase.__init__",
    "MaxPool1d": "_MaxPoolNd.__init__",
    "MaxPool2d": "_MaxPoolNd.__init__",
    "MaxPool3d": "_MaxPoolNd.__init__",
    "AdaptiveAvgPool1d": "_AdaptiveAvgPoolNd.__init__",
    "AdaptiveAvgPool2d": "_AdaptiveAvgPoolNd.__init__",
    "AdaptiveAvgPool3d": "_AdaptiveAvgPoolNd.__init__",
    "AdaptiveMaxPool1d": "_AdaptiveMaxPoolNd.__init__",
    "AdaptiveMaxPool2d": "_AdaptiveMaxPoolNd.__init__",
    "AdaptiveMaxPool3d": "_AdaptiveMaxPoolNd.__init__",
    "Dropout": "_DropoutNd.__init__",
    "Dropout1d": "_DropoutNd.__init__",
    "Dropout2d": "_DropoutNd.__init__",
    "Dropout3d": "_DropoutNd.__init__",
    "AlphaDropout": "_DropoutNd.__init__",
}


_MODULE_SUBMODULE_OWNERS = {
    "module": ("Module",),
    "container": ("Sequential", "ModuleList", "ModuleDict", "ParameterList", "ParameterDict"),
    "linear": ("Linear", "Bilinear", "LazyLinear", "NonDynamicallyQuantizableLinear", "Identity"),
    "conv": ("Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d"),
    "batchnorm": (
        "BatchNorm1d", "BatchNorm2d", "BatchNorm3d",
        "SyncBatchNorm", "LazyBatchNorm1d", "LazyBatchNorm2d", "LazyBatchNorm3d",
    ),
    "instancenorm": ("InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d"),
    "normalization": ("LayerNorm", "GroupNorm", "LocalResponseNorm", "CrossMapLRN2d", "RMSNorm"),
    "sparse": ("Embedding", "EmbeddingBag"),
    "rnn": ("RNNBase", "RNN", "LSTM", "GRU", "RNNCell", "LSTMCell", "GRUCell"),
    "activation": (
        "MultiheadAttention", "CELU", "ELU", "GELU", "GLU", "Hardshrink", "Hardsigmoid",
        "Hardswish", "Hardtanh", "LeakyReLU", "LogSigmoid", "LogSoftmax", "Mish", "PReLU",
        "ReLU", "ReLU6", "RReLU", "SELU", "SiLU", "Sigmoid", "Softmax", "Softmax2d",
        "Softmin", "Softplus", "Softsign", "Tanh", "Tanhshrink", "Threshold",
    ),
    "pooling": (
        "MaxPool1d", "MaxPool2d", "MaxPool3d",
        "AvgPool1d", "AvgPool2d", "AvgPool3d",
        "AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AdaptiveAvgPool3d",
        "AdaptiveMaxPool1d", "AdaptiveMaxPool2d", "AdaptiveMaxPool3d",
        "MaxUnpool2d", "MaxUnpool3d", "FractionalMaxPool2d", "FractionalMaxPool3d",
    ),
    "flatten": ("Flatten", "Unflatten"),
    "upsampling": ("Upsample", "UpsamplingNearest2d", "UpsamplingBilinear2d"),
    "pixelshuffle": ("PixelShuffle", "PixelUnshuffle"),
    "channelshuffle": ("ChannelShuffle",),
    "distance": ("CosineSimilarity", "PairwiseDistance"),
    "dropout": ("Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout"),
    "padding": (
        "ConstantPad1d", "ConstantPad2d", "ConstantPad3d",
        "ZeroPad2d", "ReflectionPad1d", "ReflectionPad2d",
        "ReplicationPad1d", "ReplicationPad2d",
    ),
    "fold": ("Fold", "Unfold"),
    "loss": (
        "MSELoss", "L1Loss", "KLDivLoss", "BCELoss", "BCEWithLogitsLoss",
        "CrossEntropyLoss", "NLLLoss", "CTCLoss", "HuberLoss", "SmoothL1Loss",
        "MarginRankingLoss", "CosineEmbeddingLoss", "GaussianNLLLoss",
        "PoissonNLLLoss", "MultiLabelMarginLoss",
    ),
    "transformer": (
        "Transformer", "TransformerEncoder", "TransformerDecoder",
        "TransformerEncoderLayer", "TransformerDecoderLayer",
    ),
}


def ensure_conv_aliases(nn, registry):
    """Give Conv2d and ConvTranspose2d distinct public frontend classes."""
    modules_pkg = getattr(nn, "modules", None)
    conv_mod = registry.module_map.get("torch.nn.modules.conv")
    if conv_mod is None:
        conv_mod = types.ModuleType("torch.nn.modules.conv")
        registry.module_map["torch.nn.modules.conv"] = conv_mod
    if modules_pkg is not None:
        setattr(modules_pkg, "conv", conv_mod)
    for alias_name, base_name in (("Conv2d", "Conv"), ("ConvTranspose2d", "ConvTranspose")):
        base_cls = getattr(nn, base_name, None)
        alias_cls = getattr(nn, alias_name, None)
        if isinstance(base_cls, type) and alias_cls is base_cls:
            sub = type(alias_name, (base_cls,), {
                "__module__": "torch.nn.modules.conv",
                "__slots__": (),
                "__init__": vars(base_cls)["__init__"],
            })
            setattr(nn, alias_name, sub)
            if modules_pkg is not None:
                setattr(modules_pkg, alias_name, sub)
            setattr(conv_mod, alias_name, sub)


def install_repr_and_ctor_contracts(nn, registry):
    """Install Torch repr/extra_repr, submodule class identity, and ctor validation."""
    module_cls = getattr(nn, "Module", None)
    if isinstance(module_cls, type):
        module_cls.__repr__ = _module_repr
        module_cls.__str__ = _module_repr
        module_cls.__init__ = _torch_module_init

    for name in ("Softmax", "LogSoftmax", "GELU"):
        cls = getattr(nn, name, None)
        if isinstance(cls, type):
            cls.__repr__ = _module_repr
            cls.__str__ = _module_repr

    for name, fn in _EXTRA_REPR_TABLE.items():
        cls = getattr(nn, name, None)
        if isinstance(cls, type):
            cls.extra_repr = fn

    for name in ("MaxPool2d", "MaxPool3d"):
        cls = getattr(nn, name, None)
        if isinstance(cls, type):
            cls._layer = property(_get_pool_layer, _set_pool_layer)

    modules_pkg = getattr(nn, "modules", None)
    linear_mod = registry.module_map.get("torch.nn.modules.linear")
    ndq_cls = getattr(linear_mod, "NonDynamicallyQuantizableLinear", None) if linear_mod is not None else None
    mha_cls = getattr(nn, "MultiheadAttention", None)
    if isinstance(mha_cls, type) and ndq_cls is not None:
        mha_cls._torch_linear_cls = getattr(nn, "Linear", None)
        mha_cls._torch_ndq_linear_cls = ndq_cls

    # Publish submodule paths and align __module__ on public Torch nn classes.
    for submod, class_names in _MODULE_SUBMODULE_OWNERS.items():
        full_name = "torch.nn.modules." + submod
        mod = registry.module_map.get(full_name)
        if mod is None and modules_pkg is not None:
            existing = getattr(modules_pkg, submod, None)
            if isinstance(existing, types.ModuleType):
                mod = existing
        if mod is None:
            mod = types.ModuleType(full_name)
        registry.module_map[full_name] = mod
        if modules_pkg is not None:
            setattr(modules_pkg, submod, mod)
        for cls_name in class_names:
            cls = getattr(nn, cls_name, None)
            if cls is None and mod is not None:
                cls = getattr(mod, cls_name, None)
            if isinstance(cls, type):
                setattr(mod, cls_name, cls)
                cls.__module__ = full_name

    # Wrap LayerInitializer constructors to report class-prefixed TypeErrors and run post-init hooks.
    post_inits = {
        "MaxPool2d": _hide_pool_internal_layer,
        "MaxPool3d": _hide_pool_internal_layer,
        "MultiheadAttention": _upgrade_mha_out_proj,
    }
    ln_cls = getattr(nn, "LayerNorm", None)
    if isinstance(ln_cls, type):
        orig_ln = getattr(ln_cls, "_orig_ln_init", None)
        if isinstance(orig_ln, LayerInitializer) and not isinstance(orig_ln, _TorchCtorWrapper):
            ln_cls._orig_ln_init = _TorchCtorWrapper(orig_ln, "LayerNorm.__init__")

    for name in dir(nn):
        if not name or not name[0].isupper():
            continue
        cls = getattr(nn, name, None)
        if not isinstance(cls, type) or not issubclass(cls, module_cls):
            continue
        init_obj = vars(cls).get("__init__")
        if isinstance(init_obj, LayerInitializer) and not isinstance(init_obj, _TorchCtorWrapper):
            display = _CTOR_DISPLAY_NAMES.get(name, f"{cls.__name__}.__init__")
            cls.__init__ = _TorchCtorWrapper(init_obj, display, post_init=post_inits.get(name))
