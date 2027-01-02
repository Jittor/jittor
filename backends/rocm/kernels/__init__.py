"""ROCm kernels registered without importing tensor APIs during bootstrap."""
from importlib import import_module


def _lazy(module, attr, *, name=None):
    """Build a lazy-import forwarding callable without importing tensor APIs at bootstrap."""
    loaded = None

    def _call(*args, **kwargs):
        nonlocal loaded
        if loaded is None:
            loaded = import_module(f'.{module}', __name__)
        return getattr(loaded, attr)(*args, **kwargs)
    _call.__name__ = name or f'_{module}_{attr}'
    return _call


# Module-level callables referenced directly by compat/torch native fast-path bindings.
_rms_norm = _lazy('rms_norm', 'rms_norm', name='_rms_norm')
_supports_rms_norm = _lazy('rms_norm', 'supported', name='_supports_rms_norm')
_rms_norm_training = _lazy('rms_norm_training', 'training', name='_rms_norm_training')
_supports_rms_norm_training = _lazy('rms_norm_training', 'supports_training', name='_supports_rms_norm_training')
_grad_norm_l2 = _lazy('grad_ops', 'l2_squared', name='_grad_norm_l2')
_supports_grad_norm_l2 = _lazy('grad_ops', 'supported_l2_squared', name='_supports_grad_norm_l2')
_grad_clip_scale = _lazy('grad_ops', 'scale', name='_grad_clip_scale')
_supports_grad_clip_scale = _lazy('grad_ops', 'supports_scale', name='_supports_grad_clip_scale')
_conv2d = _lazy('convolution', 'conv2d', name='_conv2d')
_supports_conv2d = _lazy('convolution', 'supports_fast_path', name='_supports_conv2d')
_group_norm = _lazy('normalization', 'group_norm', name='_group_norm')
_supports_group_norm = _lazy('normalization', 'supports_group_norm', name='_supports_group_norm')
_layer_norm = _lazy('normalization', 'layer_norm', name='_layer_norm')
_supports_layer_norm = _lazy('normalization', 'supports_layer_norm', name='_supports_layer_norm')
_concat = _lazy('concatenation', 'concat', name='_concat')
_neox = _lazy('rope', 'neox', name='_rope_neox')
_supports_concat = _lazy('concatenation', 'supported', name='_supports_concat')
_silu_inference = _lazy('hard_activation', 'silu', name='_silu_inference')
_silu = _lazy('pointwise', 'silu', name='_silu')
_supports_hard_activation = _lazy('hard_activation', 'supported', name='_supports_hard_activation')


def _conv3d(x, weight, stride, padding, dilation, groups):
    from .convolution3d import conv3d
    return conv3d(x, weight, None, stride, padding, dilation, groups)


def _supports_conv3d(x, weight, stride, padding, dilation, groups):
    from .convolution3d import supported
    return supported(x, weight, None, stride, padding, dilation, groups)


def _single_query_attention_gqa(*args, **kwargs):
    from .single_query_attention import inference
    kwargs['enable_gqa'] = True
    return inference(*args, **kwargs)


def _supports_single_query_attention_gqa(*args, **kwargs):
    from .single_query_attention import supported
    kwargs['enable_gqa'] = True
    return supported(*args, **kwargs)


def _supports_join_mean(x, divisor=None):
    return divisor is not None and getattr(x, '_rocm_join_mean_provenance', None) is not None


_FP16_BF16 = frozenset(('float16', 'bfloat16'))
_FP16_BF16_FP32 = frozenset(('float16', 'bfloat16', 'float32'))
_FLOATING = frozenset(('float16', 'bfloat16', 'float32', 'float64'))
_ATTENTION_DTYPES = frozenset(('float16', 'bfloat16', 'float32', 'bool'))
_CONCAT_DTYPES = frozenset((
    'bool', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32',
    'int64', 'uint64', 'float16', 'bfloat16', 'float32', 'float64',
))
_UNIQUE_DTYPES = _CONCAT_DTYPES

# Each entry is (op_name, impl, supports, dtypes, priority), where impl/supports is
# either a pre-bound callable or a (submodule, attr) pair resolved lazily.
_KERNEL_SPECS = (
    ('linalg.vector_norm', ('vector_norm', 'vector_norm'), ('vector_norm', 'supported'), _FP16_BF16_FP32, 100),
    ('nn.grid_sample', ('grid_sample', 'border_sample'), ('grid_sample', 'supports_border'), _FP16_BF16_FP32, 100),
    ('nn.grid_sample', ('grid_sample', 'training_grid_sample'), ('grid_sample', 'supports_training'), {'float32'}, 90),
    ('nn.gelu.inference', ('gelu', 'gelu'), ('gelu', 'supported'), _FP16_BF16, 100),
    ('nn.gelu.training', ('gelu', 'gelu_training'), ('gelu', 'supports_training'), _FP16_BF16_FP32, 100),
    ('nn.gelu_and_mul.inference', ('swiglu', 'gelu_and_mul'), None, _FP16_BF16, 100),
    ('nn.grad_norm.l2_squared', _grad_norm_l2, _supports_grad_norm_l2, {'float32'}, 100),
    ('nn.grad_norm.narrow_l2', ('grad_ops', 'narrow_l2'), ('grad_ops', 'supports_narrow'), _FP16_BF16_FP32, 100),
    ('nn.clip_grad.scale', _grad_clip_scale, _supports_grad_clip_scale, _FP16_BF16_FP32, 100),
    ('nn.pool2d', ('pooling', 'pool2d'), ('pooling', 'supported'), _FP16_BF16, 100),
    ('nn.max_pool2d.torch_values', ('pooling', 'torch_values'), ('pooling', 'supports_torch_values'), _FP16_BF16, 100),
    ('nn.adaptive_avg_pool2d', ('pooling', 'adaptive_avg_pool2d'), ('pooling', 'supports_adaptive_avg_pool2d'), _FP16_BF16_FP32, 100),
    ('nn.avg_pool3d', ('pooling', 'avg_pool3d'), ('pooling', 'supports_avg_pool3d'), _FP16_BF16_FP32, 100),
    ('nn.resize', ('resize', 'resize'), ('resize', 'supports_resize'), _FP16_BF16_FP32, 100),
    ('nn.interpolate.inference', ('resize', 'interpolate'), ('resize', 'supports_interpolate'), _FP16_BF16_FP32, 100),
    ('nn.full_reduce', ('concatenation', 'join_mean'), _supports_join_mean, {'float32'}, 100),
    ('nn.full_reduce', ('reduction', 'full_reduce'), ('reduction', 'supports_full_reduce'), {'float32'}, 50),
    ('nn.axis_reduce', ('reduction', 'axis_reduce'), ('reduction', 'supports_axis_reduce'), _FP16_BF16_FP32, 100),
    ('nn.spatial_mean', ('spatial_mean', 'spatial_mean'), ('spatial_mean', 'supported'), _FP16_BF16, 100),
    ('nn.fused_attention', _lazy('triton_causal', 'fused', name='_triton_causal'), ('triton_causal', 'fused_supported'), _FP16_BF16, 100),
    ('nn.fused_attention_gqa', _lazy('triton_causal', 'fused_gqa', name='_triton_causal_gqa'), ('triton_causal', 'fused_supported_gqa'), _FP16_BF16, 100),
    ('nn.memory_efficient_attention', _lazy('triton_causal', 'fused', name='_triton_causal_mem_eff'), ('triton_causal', 'fused_supported'), _FP16_BF16, 100),
    # The registry sees both the data and mask dtypes; the predicate checks compatibility.
    ('nn.fused_attention', ('single_query_attention', 'inference'), ('single_query_attention', 'supported'), _ATTENTION_DTYPES, 90),
    ('nn.fused_attention_gqa', _single_query_attention_gqa, _supports_single_query_attention_gqa, _ATTENTION_DTYPES, 90),
    ('tensor.concat', _concat, _supports_concat, _CONCAT_DTYPES, 100),
    ('tensor.stack', ('concatenation', 'stack'), None, _CONCAT_DTYPES, 100),
    ('tensor.unique', ('unique', 'unique'), None, _UNIQUE_DTYPES, 100),
    ('tensor.concat.strided_inference', ('concatenation', 'concat_strided_inference'), None, _FP16_BF16_FP32, 100),
    ('nn.hardswish', ('hard_activation', 'hardswish'), _supports_hard_activation, _FP16_BF16_FP32, 100),
    ('nn.hardsigmoid', ('hard_activation', 'hardsigmoid'), _supports_hard_activation, _FP16_BF16_FP32, 100),
    ('nn.silu.inference', _silu_inference, _supports_hard_activation, _FP16_BF16_FP32, 100),
    ('nn.silu', _silu, ('pointwise', 'supports_silu'), _FP16_BF16_FP32, 100),
    ('nn.softplus', ('pointwise', 'softplus'), ('pointwise', 'supports_softplus'), _FP16_BF16_FP32, 100),
    ('nn.silu_and_mul', ('swiglu', 'packed'), ('swiglu', 'supports_packed'), _FP16_BF16_FP32, 100),
    ('nn.silu_and_mul.split', ('swiglu', 'split'), None, _FP16_BF16_FP32, 100),
    ('nn.rotary_embedding.inference', ('rope', 'rotary'), None, _FP16_BF16_FP32 | {'int32', 'int64'}, 100),
    ('nn.neox_rope.inference', _neox, None, _FP16_BF16_FP32, 100),
    ('nn.interleaved_rope.inference', ('rope', 'interleaved'), None, _FP16_BF16_FP32, 100),
    ('nn.partial_rotary_embedding.inference', ('rope', 'partial'), None, {'float32'}, 100),
    ('nn.neox_rope_concat.inference', ('rope', 'neox_concat'), None, _FP16_BF16_FP32, 100),
    ('nn.math_attention.training', ('attention_rows', 'training'), ('attention_rows', 'supported'), _ATTENTION_DTYPES, 100),
    ('nn.math_attention.inference', ('sdpa_math', 'inference'), ('sdpa_math', 'supported'), _ATTENTION_DTYPES, 100),
    ('rnn', _lazy('recurrent', 'inference', name='_rnn_inference'), ('recurrent', 'supported'), {'float32'}, 100),
    ('linalg.svd_reduced', ('linalg', 'svd'), ('linalg', 'supports_svd'), {'float32'}, 100),
    ('linalg_solve', ('linalg', 'solve'), ('linalg', 'supports_solve'), {'float32'}, 100),
    ('linalg_inv', ('linalg', 'inv'), ('linalg', 'supports_inv'), {'float32'}, 100),
    ('nn.gated_delta.decode.inference', ('gated_delta', 'gated_delta_decode'), ('gated_delta', 'supported'), _FP16_BF16_FP32, 100),
    ('nn.gated_delta.chunk', ('gated_delta', 'chunk_gated_delta_rule'), ('gated_delta', 'supports_chunk'), _FP16_BF16_FP32, 100),
    ('linalg.solve_triangular', ('triangular', 'solve_triangular'), ('triangular', 'supported'), {'float32'}, 100),
    ('nn.rms_norm.inference', _rms_norm, _supports_rms_norm, _FP16_BF16_FP32, 100),
    ('nn.rms_norm.single_round.inference', ('rms_norm', 'rms_norm_single_round'), ('rms_norm', 'supports_single_round'), _FP16_BF16_FP32, 100),
    ('nn.rms_norm.gated.inference', ('rms_norm', 'rms_norm_gated'), ('rms_norm', 'supports_gated'), _FP16_BF16_FP32, 100),
    ('nn.rms_norm.training', _rms_norm_training, _supports_rms_norm_training, _FP16_BF16_FP32, 100),
    ('nn.rms_norm.single_round.training', ('rms_norm_training', 'single_round_training'), ('rms_norm_training', 'supports_single_round_training'), _FP16_BF16_FP32, 100),
    ('nn.add_rms_norm.training', ('rms_norm_training', 'add_training'), ('rms_norm_training', 'supports_add_training'), _FP16_BF16_FP32, 100),
    ('nn.add_rms_norm.inference', ('rms_norm', 'add_rms_norm'), ('rms_norm', 'supports_add'), _FP16_BF16_FP32, 100),
    ('nn.add_rms_norm.single_round.inference', ('rms_norm', 'add_rms_norm_single_round'), ('rms_norm', 'supports_add'), _FP16_BF16_FP32, 100),
    ('nn.rms_norm.weightless.inference', ('rms_norm', 'rms_norm_weightless'), ('rms_norm', 'supports_weightless'), _FP16_BF16_FP32, 100),
    ('nn.multihead_rms_norm.inference', ('rms_norm', 'multihead_rms_norm'), ('rms_norm', 'supports_multihead'), _FP16_BF16_FP32, 100),
    ('tensor.gather', ('core.axis_gather', 'gather'), ('core.axis_gather', 'supported'),
     _FP16_BF16_FP32 | {'int32', 'int64'}, 100),
    ('nn.softmax', ('fused_softmax_rocm', 'softmax'), ('softmax', 'supported'), _FP16_BF16_FP32, 100),
    ('nn.softmax', ('loss_rows', 'log_softmax'), ('loss_rows', 'supports_log_softmax'), _FP16_BF16_FP32, 100),
    ('nn.logsumexp', ('loss_rows', 'logsumexp'), ('loss_rows', 'supports_logsumexp'), _FP16_BF16_FP32, 100),
    ('nn.cross_entropy.rows', ('loss_rows', 'cross_entropy'), ('loss_rows', 'supports_cross_entropy'),
     {'float32', 'float16', 'bfloat16', 'int32', 'int64'}, 100),
    ('conv2d', _conv2d, _supports_conv2d, _FP16_BF16_FP32, 100),
    # Distinct registration identity from _conv2d tells the native module shortcut
    # to run the full layout, type and workspace handling of the provider.
    ('conv2d', _lazy('convolution', 'conv2d', name='_conv2d_general'), ('convolution', 'supported'), _FLOATING, 50),
    ('conv3d', _conv3d, _supports_conv3d, _FLOATING, 100),
    ('conv_transpose2d', ('convolution_transpose', 'conv_transpose2d'), ('convolution_transpose', 'supported'), _FLOATING, 100),
    ('conv_transpose3d', ('convolution_transpose', 'conv_transpose3d'), ('convolution_transpose', 'supported3d'), _FLOATING, 100),
    ('nn.group_norm.training', ('group_norm', 'training_group_norm'), ('group_norm', 'supports_training'), _FP16_BF16_FP32, 100),
    ('nn.group_norm', _group_norm, _supports_group_norm, _FP16_BF16_FP32, 100),
    ('nn.group_norm', ('group_norm', 'dense_group_norm'), ('group_norm', 'supports_dense'), {'float16'}, 105),
    # Sparse wide rows benefit from segmented statistics first.
    ('nn.group_norm', ('group_norm', 'wide_group_norm'), ('group_norm', 'supports_wide'), {'float16'}, 110),
    ('nn.layer_norm.inference', _layer_norm, _supports_layer_norm, _FP16_BF16_FP32, 100),
    ('nn.layer_norm.training', ('layer_norm_training', 'training'), ('layer_norm_training', 'supports_training'), _FP16_BF16_FP32, 100),
    ('nn.add_layer_norm.amp_training', ('layer_norm_training', 'amp_training'), ('layer_norm_training', 'supports_amp_training'), _FP16_BF16_FP32, 100),
    ('nn.layer_norm.modulated', ('normalization', 'modulated_layer_norm'), ('normalization', 'supports_modulated'), _FP16_BF16_FP32, 100),
    ('nn.layer_norm.modulated.mixed', ('normalization', 'modulated_layer_norm_mixed'), ('normalization', 'supports_modulated_mixed'), _FP16_BF16_FP32, 100),
    ('nn.batch_norm.training.statistics', ('batch_norm', 'training'), ('batch_norm', 'supported'), {'float32', 'float16'}, 100),
    ('nn.causal_conv1d.decode', ('causal_conv', 'causal_conv1d_decode'), ('causal_conv', 'supported'), _FP16_BF16_FP32, 100),
    ('linalg.cdist_l2.inference', ('distance', 'cdist_l2'), ('distance', 'supported'), {'float32', 'float64'}, 100),
)


def _resolve(entry):
    return _lazy(entry[0], entry[1]) if isinstance(entry, tuple) else entry


def install_kernels():
    from jittor._runtime.dispatch import register_kernel, native_rule
    native_rule('rocm_conv2d')(_supports_conv2d)
    native_rule('rocm_group_norm')(_supports_group_norm)
    native_rule('rocm_layer_norm')(_supports_layer_norm)
    for op_name, impl, supports, dtypes, priority in _KERNEL_SPECS:
        register_kernel(
            op_name, 'rocm', _resolve(impl),
            dtypes=dtypes, supports=_resolve(supports), priority=priority,
        )
