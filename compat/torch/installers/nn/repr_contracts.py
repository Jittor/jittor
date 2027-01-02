"""PyTorch 2.11 Module repr, extra_repr, MaxPool/MHA frontend, and class identity contracts."""

import inspect
import types
import jittor as jt
from ...context import get_install_context


def _addindent(text, num_spaces):
    lines = text.split("\n")
    if len(lines) == 1:
        return text
    first = lines.pop(0)
    indented = "\n".join((num_spaces * " ") + line for line in lines)
    return first + "\n" + indented


def _module_get_name(self):
    return self.__class__.__name__


def _module_repr(self):
    extra_lines = []
    extra_repr = self.extra_repr()
    if extra_repr:
        extra_lines = extra_repr.split("\n")
    child_lines = []
    for key, module in self._modules.items():
        mod_str = _addindent(repr(module), 2)
        child_lines.append(f"({key}): {mod_str}")
    lines = extra_lines + child_lines
    main_str = self._get_name() + "("
    if lines:
        if len(extra_lines) == 1 and not child_lines:
            main_str += extra_lines[0]
        else:
            main_str += "\n  " + "\n  ".join(lines) + "\n"
    main_str += ")"
    return main_str


def _module_list_repr(self):
    list_of_reprs = [repr(item) for item in self]
    if not list_of_reprs:
        return self._get_name() + "()"
    start_end_indices = [[0, 0]]
    repeated_blocks = [list_of_reprs[0]]
    for idx, item_repr in enumerate(list_of_reprs[1:], 1):
        if item_repr == repeated_blocks[-1]:
            start_end_indices[-1][1] += 1
            continue
        start_end_indices.append([idx, idx])
        repeated_blocks.append(item_repr)
    lines = []
    for (start_id, end_id), block in zip(start_end_indices, repeated_blocks):
        if start_id == end_id:
            local_repr = f"({start_id}): {block}"
        else:
            local_repr = f"({start_id}-{end_id}): {end_id - start_id + 1} x {block}"
        lines.append(_addindent(local_repr, 2))
    return self._get_name() + "(\n  " + "\n  ".join(lines) + "\n)"


def _linear_extra_repr(self):
    return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


def _bilinear_extra_repr(self):
    return (
        f"in1_features={self.in1_features}, in2_features={self.in2_features}, "
        f"out_features={self.out_features}, bias={self.bias is not None}"
    )


def _conv_extra_repr(self):
    s = f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}"
    padding = self.padding
    if isinstance(padding, str) or padding != (0,) * len(padding):
        s += f", padding={padding}"
    dilation = self.dilation
    if dilation != (1,) * len(dilation):
        s += f", dilation={dilation}"
    output_padding = getattr(self, "output_padding", ())
    if output_padding != (0,) * len(output_padding):
        s += f", output_padding={output_padding}"
    if self.groups != 1:
        s += f", groups={self.groups}"
    if self.bias is None or self.bias is False:
        s += ", bias=False"
    padding_mode = getattr(self, "padding_mode", "zeros")
    if padding_mode != "zeros":
        s += f", padding_mode={padding_mode}"
    return s


def _norm_base_extra_repr(self):
    return (
        f"{self.num_features}, eps={self.eps}, momentum={self.momentum}, "
        f"affine={self.affine}, track_running_stats={self.track_running_stats}"
    )


def _group_norm_extra_repr(self):
    return f"{self.num_groups}, {self.num_channels}, eps={self.eps}, affine={self.affine}"


def _layer_norm_extra_repr(self):
    return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


def _dropout_extra_repr(self):
    return f"p={self.p}, inplace={self.inplace}"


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
    s = f"{self.num_embeddings}, {self.embedding_dim}"
    if self.max_norm is not None:
        s += f", max_norm={self.max_norm!r}"
    if self.norm_type != 2:
        s += f", norm_type={self.norm_type!r}"
    if self.scale_grad_by_freq is not False:
        s += f", scale_grad_by_freq={self.scale_grad_by_freq!r}"
    s += f", mode={self.mode!r}"
    if self.padding_idx is not None:
        s += f", padding_idx={self.padding_idx!r}"
    return s


def _rnn_base_extra_repr(self):
    s = f"{self.input_size}, {self.hidden_size}"
    if getattr(self, "proj_size", 0) != 0:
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
    if "bias" in self.__dict__ and self.bias is not True:
        s += f", bias={self.bias}"
    if "nonlinearity" in self.__dict__ and self.nonlinearity != "tanh":
        s += f", nonlinearity={self.nonlinearity}"
    return s


def _flatten_extra_repr(self):
    return f"start_dim={self.start_dim}, end_dim={self.end_dim}"


def _unflatten_extra_repr(self):
    return f"dim={self.dim}, unflattened_size={self.unflattened_size}"


def _upsample_extra_repr(self):
    info = f"scale_factor={self.scale_factor!r}" if self.scale_factor is not None else f"size={self.size!r}"
    return f"{info}, mode={self.mode!r}"


def _pixel_shuffle_extra_repr(self):
    return f"upscale_factor={self.upscale_factor}"


def _pixel_unshuffle_extra_repr(self):
    return f"downscale_factor={self.downscale_factor}"


def _channel_shuffle_extra_repr(self):
    return f"groups={self.groups}"


def _max_pool_extra_repr(self):
    return (
        f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}, "
        f"dilation={self.dilation}, ceil_mode={self.ceil_mode}"
    )


def _avg_pool1d_extra_repr(self):
    ks = (self.kernel_size,) if isinstance(self.kernel_size, int) else self.kernel_size
    st = (self.stride,) if isinstance(self.stride, int) else self.stride
    pd = (self.padding,) if isinstance(self.padding, int) else self.padding
    return f"kernel_size={ks}, stride={st}, padding={pd}"


def _avg_pool_nd_extra_repr(self):
    return f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"


def _adaptive_pool_extra_repr(self):
    return f"output_size={self.output_size}"


def _pad_tuple_extra_repr(self):
    if isinstance(self.padding, int) and hasattr(self, "pl"):
        return f"{(self.pl, self.pr, self.pt, self.pb)}"
    return f"{self.padding}"


def _constant_pad_extra_repr(self):
    return f"padding={self.padding}, value={self.value}"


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


def _inplace_only_extra_repr(self):
    return "inplace=True" if self.inplace else ""


def _celu_elu_extra_repr(self):
    inplace_str = ", inplace=True" if self.inplace else ""
    return f"alpha={self.alpha}{inplace_str}"


def _softplus_extra_repr(self):
    return f"beta={self.beta}, threshold={self.threshold}"


def _lambd_extra_repr(self):
    return f"{self.lambd}"


def _dim_extra_repr(self):
    return f"dim={self.dim}"


def _gelu_extra_repr(self):
    return f"approximate={self.approximate!r}"


def _prelu_extra_repr(self):
    return f"num_parameters={self.num_parameters}"


def _max_pool_nd_init(self, kernel_size, stride=None, padding=0, dilation=1,
                      return_indices=False, ceil_mode=False):
    type(self)._nn_frontend_owner.Module.__init__(self)
    self.kernel_size = kernel_size
    self.stride = stride if stride is not None else kernel_size
    self.padding = padding
    self.dilation = dilation
    self.return_indices = return_indices
    self.ceil_mode = ceil_mode


_max_pool_nd_init.__name__ = "__init__"
_max_pool_nd_init.__qualname__ = "_MaxPoolNd.__init__"


def _max_pool1d_execute(self, input):
    functional = get_install_context(jt).target_namespace.nn.functional
    return functional.max_pool1d(
        input, self.kernel_size, self.stride, self.padding,
        self.dilation, self.ceil_mode, self.return_indices,
    )


def _max_pool2d_execute(self, input):
    functional = get_install_context(jt).target_namespace.nn.functional
    return functional.max_pool2d(
        input, self.kernel_size, self.stride, self.padding,
        self.dilation, self.ceil_mode, self.return_indices,
    )


def _max_pool3d_execute(self, input):
    functional = get_install_context(jt).target_namespace.nn.functional
    return functional.max_pool3d(
        input, self.kernel_size, self.stride, self.padding,
        self.dilation, self.ceil_mode, self.return_indices,
    )


_EXTRA_REPR_BY_CLASS = (
    ("Linear", _linear_extra_repr),
    ("Bilinear", _bilinear_extra_repr),
    ("Conv1d", _conv_extra_repr),
    ("Conv2d", _conv_extra_repr),
    ("Conv3d", _conv_extra_repr),
    ("ConvTranspose1d", _conv_extra_repr),
    ("ConvTranspose2d", _conv_extra_repr),
    ("ConvTranspose3d", _conv_extra_repr),
    ("BatchNorm", _norm_base_extra_repr),
    ("BatchNorm1d", _norm_base_extra_repr),
    ("BatchNorm2d", _norm_base_extra_repr),
    ("BatchNorm3d", _norm_base_extra_repr),
    ("InstanceNorm", _norm_base_extra_repr),
    ("InstanceNorm1d", _norm_base_extra_repr),
    ("InstanceNorm2d", _norm_base_extra_repr),
    ("InstanceNorm3d", _norm_base_extra_repr),
    ("GroupNorm", _group_norm_extra_repr),
    ("LayerNorm", _layer_norm_extra_repr),
    ("RMSNorm", _layer_norm_extra_repr),
    ("Dropout", _dropout_extra_repr),
    ("Dropout1d", _dropout_extra_repr),
    ("Dropout2d", _dropout_extra_repr),
    ("Dropout3d", _dropout_extra_repr),
    ("AlphaDropout", _dropout_extra_repr),
    ("Embedding", _embedding_extra_repr),
    ("EmbeddingBag", _embedding_bag_extra_repr),
    ("RNNBase", _rnn_base_extra_repr),
    ("RNN", _rnn_base_extra_repr),
    ("LSTM", _rnn_base_extra_repr),
    ("GRU", _rnn_base_extra_repr),
    ("RNNCell", _rnn_cell_extra_repr),
    ("LSTMCell", _rnn_cell_extra_repr),
    ("GRUCell", _rnn_cell_extra_repr),
    ("Flatten", _flatten_extra_repr),
    ("Unflatten", _unflatten_extra_repr),
    ("Upsample", _upsample_extra_repr),
    ("UpsamplingNearest2d", _upsample_extra_repr),
    ("UpsamplingBilinear2d", _upsample_extra_repr),
    ("PixelShuffle", _pixel_shuffle_extra_repr),
    ("PixelUnshuffle", _pixel_unshuffle_extra_repr),
    ("ChannelShuffle", _channel_shuffle_extra_repr),
    ("MaxPool1d", _max_pool_extra_repr),
    ("MaxPool2d", _max_pool_extra_repr),
    ("MaxPool3d", _max_pool_extra_repr),
    ("AvgPool1d", _avg_pool1d_extra_repr),
    ("AvgPool2d", _avg_pool_nd_extra_repr),
    ("AvgPool3d", _avg_pool_nd_extra_repr),
    ("AdaptiveAvgPool1d", _adaptive_pool_extra_repr),
    ("AdaptiveAvgPool2d", _adaptive_pool_extra_repr),
    ("AdaptiveAvgPool3d", _adaptive_pool_extra_repr),
    ("AdaptiveMaxPool1d", _adaptive_pool_extra_repr),
    ("AdaptiveMaxPool2d", _adaptive_pool_extra_repr),
    ("AdaptiveMaxPool3d", _adaptive_pool_extra_repr),
    ("MaxUnpool2d", _avg_pool_nd_extra_repr),
    ("MaxUnpool3d", _avg_pool_nd_extra_repr),
    ("ReplicationPad1d", _pad_tuple_extra_repr),
    ("ReplicationPad2d", _pad_tuple_extra_repr),
    ("ReflectionPad1d", _pad_tuple_extra_repr),
    ("ReflectionPad2d", _pad_tuple_extra_repr),
    ("ZeroPad2d", _pad_tuple_extra_repr),
    ("ConstantPad1d", _constant_pad_extra_repr),
    ("ConstantPad2d", _constant_pad_extra_repr),
    ("ConstantPad3d", _constant_pad_extra_repr),
    ("Fold", _fold_extra_repr),
    ("Unfold", _unfold_extra_repr),
    ("CELU", _celu_elu_extra_repr),
    ("SELU", _inplace_only_extra_repr),
    ("Softplus", _softplus_extra_repr),
    ("Hardshrink", _lambd_extra_repr),
    ("Softshrink", _lambd_extra_repr),
    ("Softmax", _dim_extra_repr),
    ("LogSoftmax", _dim_extra_repr),
    ("Softmin", _dim_extra_repr),
    ("GELU", _gelu_extra_repr),
    ("PReLU", _prelu_extra_repr),
    ("GLU", _dim_extra_repr),
)

_SUBMODULE_GROUPS = (
    ("module", ("Module",)),
    ("container", ("Sequential", "ModuleList", "ModuleDict", "ParameterList", "ParameterDict")),
    ("linear", ("Linear", "LazyLinear", "Bilinear", "Identity")),
    ("conv", ("Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d")),
    ("batchnorm", (
        "BatchNorm", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d",
        "LazyBatchNorm1d", "LazyBatchNorm2d", "LazyBatchNorm3d", "SyncBatchNorm",
    )),
    ("instancenorm", ("InstanceNorm", "InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d")),
    ("normalization", ("LayerNorm", "GroupNorm", "LocalResponseNorm", "CrossMapLRN2d", "RMSNorm")),
    ("sparse", ("Embedding", "EmbeddingBag")),
    ("rnn", ("RNNBase", "RNN", "LSTM", "GRU", "RNNCell", "LSTMCell", "GRUCell")),
    ("activation", (
        "CELU", "ELU", "GELU", "GLU", "Hardshrink", "Hardsigmoid", "Hardswish",
        "Hardtanh", "LeakyReLU", "LogSigmoid", "LogSoftmax", "Mish",
        "MultiheadAttention", "PReLU", "ReLU", "ReLU6", "RReLU", "SELU",
        "SiLU", "Sigmoid", "Softmax", "Softmax2d", "Softmin", "Softplus",
        "Softshrink", "Softsign", "Tanh", "Tanhshrink", "Threshold",
    )),
    ("pooling", (
        "MaxPool1d", "MaxPool2d", "MaxPool3d", "MaxUnpool2d", "MaxUnpool3d",
        "AvgPool1d", "AvgPool2d", "AvgPool3d",
        "FractionalMaxPool2d", "FractionalMaxPool3d",
        "AdaptiveMaxPool1d", "AdaptiveMaxPool2d", "AdaptiveMaxPool3d",
        "AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AdaptiveAvgPool3d",
        "Pool", "Pool3d",
    )),
    ("padding", (
        "ReflectionPad1d", "ReflectionPad2d", "ReplicationPad1d", "ReplicationPad2d",
        "ZeroPad2d", "ConstantPad1d", "ConstantPad2d", "ConstantPad3d",
    )),
    ("dropout", ("Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout")),
    ("distance", ("CosineSimilarity", "PairwiseDistance")),
    ("flatten", ("Flatten", "Unflatten")),
    ("fold", ("Fold", "Unfold")),
    ("upsampling", ("Upsample", "UpsamplingNearest2d", "UpsamplingBilinear2d")),
    ("pixelshuffle", ("PixelShuffle", "PixelUnshuffle")),
    ("channelshuffle", ("ChannelShuffle",)),
    ("loss", (
        "L1Loss", "NLLLoss", "PoissonNLLLoss", "GaussianNLLLoss", "KLDivLoss",
        "MSELoss", "BCELoss", "BCEWithLogitsLoss", "MultiLabelMarginLoss",
        "SmoothL1Loss", "HuberLoss", "CrossEntropyLoss", "CosineEmbeddingLoss",
        "MarginRankingLoss", "CTCLoss",
    )),
    ("transformer", (
        "Transformer", "TransformerEncoder", "TransformerDecoder",
        "TransformerEncoderLayer", "TransformerDecoderLayer",
    )),
)


def _ensure_submod(registry, modules_pkg, submod):
    full_name = "torch.nn.modules." + submod
    mod = registry.get(full_name)
    if mod is None:
        existing = getattr(modules_pkg, submod, None)
        if isinstance(existing, types.ModuleType) and getattr(existing, "__name__", None) == full_name:
            mod = registry.publish(full_name, existing)
        else:
            mod = registry.ensure(full_name)
    setattr(modules_pkg, submod, mod)
    return mod


def _install_max_pool_contracts(nn):
    for name, fn in (
        ("MaxPool1d", _max_pool1d_execute),
        ("MaxPool2d", _max_pool2d_execute),
        ("MaxPool3d", _max_pool3d_execute),
    ):
        cls = getattr(nn, name, None)
        if isinstance(cls, type):
            cls.__init__ = _max_pool_nd_init
            cls.execute = fn
            cls.extra_repr = _max_pool_extra_repr


def _install_mha_out_proj(nn, linear_submod):
    mha_cls = getattr(nn, "MultiheadAttention", None)
    non_dyn = getattr(linear_submod, "NonDynamicallyQuantizableLinear", None)
    linear_cls = getattr(nn, "Linear", None)
    if mha_cls is None or non_dyn is None or linear_cls is None:
        return
    if getattr(mha_cls, "_torch_nondyn_out_proj_patched", False):
        return
    orig_init = vars(mha_cls)["__init__"]

    def _mha_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        out_proj = getattr(self, "out_proj", None)
        if type(out_proj) is linear_cls:
            out_proj.__class__ = non_dyn

    _mha_init.__name__ = "__init__"
    _mha_init.__qualname__ = "MultiheadAttention.__init__"
    _mha_init.__wrapped__ = orig_init
    _mha_init.__signature__ = getattr(orig_init, "signature", None) or inspect.signature(orig_init)
    mha_cls.__init__ = _mha_init
    mha_cls._torch_nondyn_out_proj_patched = True


def install_repr_and_identities(nn, modules_pkg, registry):
    _install_max_pool_contracts(nn)
    for cls_name, fn in _EXTRA_REPR_BY_CLASS:
        cls = getattr(nn, cls_name, None)
        if isinstance(cls, type):
            cls.extra_repr = fn
    for fn_mod_name in ("Softmax", "LogSoftmax", "GELU"):
        cls = getattr(nn, fn_mod_name, None)
        if isinstance(cls, type):
            cls.__repr__ = _module_repr
            cls.__str__ = _module_repr
    ml_cls = getattr(nn, "ModuleList", None)
    if isinstance(ml_cls, type):
        ml_cls.__repr__ = _module_list_repr
        ml_cls.__str__ = _module_list_repr
    for submod, class_names in _SUBMODULE_GROUPS:
        submod_obj = _ensure_submod(registry, modules_pkg, submod)
        full_mod_name = "torch.nn.modules." + submod
        for cls_name in class_names:
            cls = getattr(nn, cls_name, None)
            if isinstance(cls, type):
                cls.__name__ = cls_name
                cls.__qualname__ = cls_name
                cls.__module__ = full_mod_name
                setattr(submod_obj, cls_name, cls)
                setattr(modules_pkg, cls_name, cls)
    linear_submod = _ensure_submod(registry, modules_pkg, "linear")
    _install_mha_out_proj(nn, linear_submod)
