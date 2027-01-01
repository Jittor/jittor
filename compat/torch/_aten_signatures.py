"""ATen argument signatures for eager operators exposed by the shim.

Derived from PyTorch 2.11 packet.overloads(), overload._schema (arguments
without alias annotations) and has_kernel_for_dispatch_key("CPU"). The second
argument lists direct CPU kernels, excluding composite and JIT-only overloads.
Group identical signatures, preserving packet declaration order. Operators
without explicit overload support retain only their real default schema.
"""

SIGNATURES = {}
CPU_KERNELS = {}


def _ops(names, cpu, /, **overloads):
    for name in names.split():
        SIGNATURES[name] = overloads
        CPU_KERNELS[name] = frozenset(cpu.split())


_ops("_assert_async", "default msg",
     default='Tensor self',
     msg='Tensor self, str assert_msg',
)
_ops("_convert_weight_to_int4pack", "", default='Tensor self, int innerKTiles')
_ops("_convert_weight_to_int4pack_for_cpu", "default", default='Tensor self, int innerKTiles')
_ops("_foreach_abs _foreach_abs_ _foreach_acos _foreach_acos_ _foreach_asin _foreach_asin_ "
     "_foreach_atan _foreach_atan_ _foreach_ceil _foreach_ceil_ _foreach_cos _foreach_cos_ "
     "_foreach_cosh _foreach_cosh_ _foreach_erf _foreach_erf_ _foreach_erfc _foreach_erfc_ "
     "_foreach_exp _foreach_exp_ _foreach_expm1 _foreach_expm1_ _foreach_floor _foreach_floor_ "
     "_foreach_frac _foreach_frac_ _foreach_lgamma _foreach_lgamma_ _foreach_log _foreach_log10 "
     "_foreach_log10_ _foreach_log1p _foreach_log1p_ _foreach_log2 _foreach_log2_ _foreach_log_ "
     "_foreach_neg _foreach_neg_ _foreach_reciprocal _foreach_reciprocal_ _foreach_round "
     "_foreach_round_ _foreach_sigmoid _foreach_sigmoid_ _foreach_sign _foreach_sign_ "
     "_foreach_sin _foreach_sin_ _foreach_sinh _foreach_sinh_ _foreach_sqrt _foreach_sqrt_ "
     "_foreach_tan _foreach_tan_ _foreach_tanh _foreach_tanh_ _foreach_trunc _foreach_trunc_ "
     "_foreach_zero_", "",
     default='Tensor[] self',
)
_ops("_foreach_copy_", "", default='Tensor[] self, Tensor[] src, bool non_blocking=False')
_ops("_grouped_mm", "",
     default='Tensor self, Tensor mat2, Tensor? offs=None, Tensor? bias=None, ScalarType? out_dtype=None',
)
_ops("_has_compatible_shallow_copy_type", "", default='Tensor self, Tensor from')
_ops("_int_mm", "default", default='Tensor self, Tensor mat2')
_ops("_local_scalar_dense acosh angle asinh atanh bitwise_not_ ceil_ digamma erf_ erfinv exp_ "
     "floor_ frac hardsigmoid_ hardswish_ i0 isneginf isposinf lgamma log1p_ log2_ log_ median "
     "nanmedian neg_ reciprocal_ relu_ round_ rsqrt_ set_ sigmoid_ signbit silu_ sinc sqrt_ tanh_ "
     "trace view_as_complex view_as_real zero_", "default",
     default='Tensor self',
)
_ops("_pin_memory", "",
     default='Tensor self, Device? device=None',
     out='Tensor self, Device? device=None, *, Tensor out',
)
_ops("_shape_as_tensor abs_ absolute absolute_ alias arccos arccosh arcsin arcsinh arctan "
     "arctanh argwhere atleast_1d atleast_2d atleast_3d conj conj_physical corrcoef cpu cuda "
     "deg2rad det detach detach_ element_size fliplr flipud get_device imag inverse is_complex "
     "is_conj is_contiguous is_floating_point is_inference is_neg isreal item lift_fresh logdet "
     "logical_not_ matrix_exp negative numel qscheme rad2deg ravel real resolve_conj resolve_neg "
     "retain_grad selu selu_ size square_ squeeze_ storage_offset stride t t_", "",
     default='Tensor self',
)
_ops("_standard_gamma", "default", default='Tensor self, Generator? generator=None')
_ops("_to_copy", "",
     default='Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, bool non_blocking=False, MemoryFormat? memory_format=None',
     out='Tensor self, *, bool non_blocking=False, MemoryFormat? memory_format=None, Tensor out',
)
_ops("_unique2", "default",
     default='Tensor self, bool sorted=True, bool return_inverse=False, bool return_counts=False',
     out='Tensor self, bool sorted=True, bool return_inverse=False, bool return_counts=False, *, Tensor out0, Tensor out1, Tensor out2',
)
_ops("_unsafe_view", "",
     default='Tensor self, SymInt[] size',
     out='Tensor self, SymInt[] size, *, Tensor out',
)
_ops("_weight_int4pack_mm", "", default='Tensor self, Tensor mat2, int qGroupSize, Tensor qScaleAndZeros')
_ops("_weight_int4pack_mm_for_cpu", "default",
     default='Tensor self, Tensor mat2, int qGroupSize, Tensor qScaleAndZeros',
)
_ops("_weight_int4pack_mm_with_scales_and_zeros", "",
     default='Tensor self, Tensor mat2, int qGroupSize, Tensor qScale, Tensor qZeros',
)
_ops("_weight_int8pack_mm", "default", default='Tensor self, Tensor mat2, Tensor scales')
_ops("abs logical_not", "out",
     default='Tensor self',
     out='Tensor self, *, Tensor out',
)
_ops("acos asin atan cos cosh exp log10 neg sin sinh sqrt tan tanh", "default out",
     default='Tensor self',
     out='Tensor self, *, Tensor out',
     int='int a',
     float='float a',
     complex='complex a',
     Scalar='Scalar a',
)
_ops("adaptive_avg_pool1d", "", default='Tensor self, int[1] output_size')
_ops("add", "Tensor out",
     Tensor='Tensor self, Tensor other, *, Scalar alpha=1',
     Scalar='Tensor self, Scalar other, Scalar alpha=1',
     out='Tensor self, Tensor other, *, Scalar alpha=1, Tensor out',
     Scalar_out='Tensor self, Scalar other, Scalar alpha=1, *, Tensor out',
     t='t[] a, t[] b',
     str='str a, str b',
     int='int a, int b',
     complex='complex a, complex b',
     float='float a, float b',
     int_complex='int a, complex b',
     complex_int='complex a, int b',
     float_complex='float a, complex b',
     complex_float='complex a, float b',
     int_float='int a, float b',
     float_int='float a, int b',
     default='Scalar a, Scalar b',
)
_ops("add_", "Tensor",
     Tensor='Tensor self, Tensor other, *, Scalar alpha=1',
     Scalar='Tensor self, Scalar other, Scalar alpha=1',
     t='t[] self, t[] b',
)
_ops("addcdiv addcmul", "default out",
     default='Tensor self, Tensor tensor1, Tensor tensor2, *, Scalar value=1',
     out='Tensor self, Tensor tensor1, Tensor tensor2, *, Scalar value=1, Tensor out',
)
_ops("addcdiv_ addcmul_", "default", default='Tensor self, Tensor tensor1, Tensor tensor2, *, Scalar value=1')
_ops("addmm", "default out",
     default='Tensor self, Tensor mat1, Tensor mat2, *, Scalar beta=1, Scalar alpha=1',
     out='Tensor self, Tensor mat1, Tensor mat2, *, Scalar beta=1, Scalar alpha=1, Tensor out',
     dtype_out='Tensor self, Tensor mat1, Tensor mat2, ScalarType out_dtype, *, Scalar beta=1, Scalar alpha=1, Tensor out',
     dtype='Tensor self, Tensor mat1, Tensor mat2, ScalarType out_dtype, *, Scalar beta=1, Scalar alpha=1',
)
_ops("all", "default dim dims out dims_out all_out",
     default='Tensor self',
     dim='Tensor self, int dim, bool keepdim=False',
     dims='Tensor self, int[]? dim=None, bool keepdim=False',
     out='Tensor self, int dim, bool keepdim=False, *, Tensor out',
     dims_out='Tensor self, int[]? dim=None, bool keepdim=False, *, Tensor out',
     all_out='Tensor self, *, Tensor out',
     dimname='Tensor self, str dim, bool keepdim=False',
     dimname_out='Tensor self, str dim, bool keepdim=False, *, Tensor out',
     int='int[] self',
     float='float[] self',
     bool='bool[] self',
)
_ops("allclose isclose", "",
     default='Tensor self, Tensor other, float rtol=1e-05, float atol=1e-08, bool equal_nan=False',
)
_ops("amax amin", "default out",
     default='Tensor self, int[1] dim=[], bool keepdim=False',
     out='Tensor self, int[1] dim=[], bool keepdim=False, *, Tensor out',
)
_ops("aminmax", "default", default='Tensor self, *, int? dim=None, bool keepdim=False')
_ops("any", "default dim dims out dims_out all_out",
     default='Tensor self',
     dim='Tensor self, int dim, bool keepdim=False',
     dims='Tensor self, int[]? dim=None, bool keepdim=False',
     out='Tensor self, int dim, bool keepdim=False, *, Tensor out',
     dims_out='Tensor self, int[]? dim=None, bool keepdim=False, *, Tensor out',
     all_out='Tensor self, *, Tensor out',
     dimname='Tensor self, str dim, bool keepdim=False',
     dimname_out='Tensor self, str dim, bool keepdim=False, *, Tensor out',
     str='str[] self',
     int='int[] self',
     float='float[] self',
     bool='bool[] self',
)
_ops("arange", "start_out",
     default='Scalar end, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
     start='Scalar start, Scalar end, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
     start_step='Scalar start, Scalar end, Scalar step=1, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
     start_out='Scalar start, Scalar end, Scalar step=1, *, Tensor out',
     out='Scalar end, *, Tensor out',
)
_ops("arctan2 expand_as inner kron logical_and_ logical_or_ logical_xor_ type_as", "",
     default='Tensor self, Tensor other',
)
_ops("argmax argmin", "default out",
     default='Tensor self, int? dim=None, bool keepdim=False',
     out='Tensor self, int? dim=None, bool keepdim=False, *, Tensor out',
)
_ops("argsort", "", default='Tensor self, int dim=-1, bool descending=False')
_ops("as_strided", "default",
     default='Tensor self, SymInt[] size, SymInt[] stride, SymInt? storage_offset=None',
)
_ops("as_tensor", "", default='Tensor data, *, ScalarType? dtype=None, Device? device=None')
_ops("atan2", "default out",
     default='Tensor self, Tensor other',
     out='Tensor self, Tensor other, *, Tensor out',
     int='int a, int b',
     float='float a, float b',
     int_float='int a, float b',
     float_int='float a, int b',
     Scalar_Scalar='Scalar a, Scalar b',
)
_ops("avg_pool1d", "",
     default='Tensor self, int[1] kernel_size, int[1] stride=[], int[1] padding=[0], bool ceil_mode=False, bool count_include_pad=True',
)
_ops("backward", "",
     default='Tensor self, Tensor? gradient=None, bool? retain_graph=None, bool create_graph=False',
)
_ops("baddbmm", "default out",
     default='Tensor self, Tensor batch1, Tensor batch2, *, Scalar beta=1, Scalar alpha=1',
     out='Tensor self, Tensor batch1, Tensor batch2, *, Scalar beta=1, Scalar alpha=1, Tensor out',
     dtype_out='Tensor self, Tensor batch1, Tensor batch2, ScalarType out_dtype, *, Scalar beta=1, Scalar alpha=1, Tensor out',
     dtype='Tensor self, Tensor batch1, Tensor batch2, ScalarType out_dtype, *, Scalar beta=1, Scalar alpha=1',
)
_ops("baddbmm_", "default",
     default='Tensor self, Tensor batch1, Tensor batch2, *, Scalar beta=1, Scalar alpha=1',
)
_ops("batch_norm", "",
     default='Tensor input, Tensor? weight, Tensor? bias, Tensor? running_mean, Tensor? running_var, bool training, float momentum, float eps, bool cudnn_enabled',
)
_ops("bernoulli random", "", default='Tensor self, *, Generator? generator=None')
_ops("bincount", "default", default='Tensor self, Tensor? weights=None, SymInt minlength=0')
_ops("bitwise_and bitwise_or bitwise_xor", "Tensor Tensor_out",
     Tensor='Tensor self, Tensor other',
     Scalar='Tensor self, Scalar other',
     Scalar_Tensor='Scalar self, Tensor other',
     Tensor_out='Tensor self, Tensor other, *, Tensor out',
     Scalar_out='Tensor self, Scalar other, *, Tensor out',
     Scalar_Tensor_out='Scalar self, Tensor other, *, Tensor out',
)
_ops("bitwise_not exp2 log2 nonzero reciprocal rsqrt sigmoid sign silu trunc", "default out",
     default='Tensor self',
     out='Tensor self, *, Tensor out',
)
_ops("block_diag broadcast_tensors cartesian_prod column_stack dstack hstack meshgrid row_stack vstack", "",
     default='Tensor[] tensors',
)
_ops("bmm mm", "default out",
     default='Tensor self, Tensor mat2',
     out='Tensor self, Tensor mat2, *, Tensor out',
     dtype_out='Tensor self, Tensor mat2, ScalarType out_dtype, *, Tensor out',
     dtype='Tensor self, Tensor mat2, ScalarType out_dtype',
)
_ops("broadcast_to", "", default='Tensor self, SymInt[] size')
_ops("can_cast", "", default='ScalarType from_, ScalarType to')
_ops("cat", "default out",
     default='Tensor[] tensors, int dim=0',
     names='Tensor[] tensors, str dim',
     names_out='Tensor[] tensors, str dim, *, Tensor out',
     out='Tensor[] tensors, int dim=0, *, Tensor out',
)
_ops("cdist", "", default='Tensor x1, Tensor x2, float p=2., int? compute_mode=None')
_ops("ceil erf erfc expm1 floor log1p", "default out",
     default='Tensor self',
     out='Tensor self, *, Tensor out',
     int='int a',
     float='float a',
     Scalar='Scalar a',
)
_ops("cholesky_inverse", "default", default='Tensor self, bool upper=False')
_ops("cholesky_solve", "", default='Tensor self, Tensor input2, bool upper=False')
_ops("chunk", "", default='Tensor self, int chunks, int dim=0')
_ops("clamp", "default Tensor out Tensor_out",
     default='Tensor self, Scalar? min=None, Scalar? max=None',
     Tensor='Tensor self, Tensor? min=None, Tensor? max=None',
     out='Tensor self, Scalar? min=None, Scalar? max=None, *, Tensor out',
     Tensor_out='Tensor self, Tensor? min=None, Tensor? max=None, *, Tensor out',
)
_ops("clamp_", "default Tensor",
     default='Tensor self, Scalar? min=None, Scalar? max=None',
     Tensor='Tensor self, Tensor? min=None, Tensor? max=None',
)
_ops("clamp_max clamp_max_", "default", default='Tensor self, Scalar max')
_ops("clamp_min clamp_min_", "default", default='Tensor self, Scalar min')
_ops("clip clip_", "", default='Tensor self, Scalar? min=None, Scalar? max=None')
_ops("clone", "",
     default='Tensor self, *, MemoryFormat? memory_format=None',
     out='Tensor self, *, MemoryFormat? memory_format=None, Tensor out',
)
_ops("complex", "", default='Tensor real, Tensor imag')
_ops("concat concatenate", "", default='Tensor[] tensors, int dim=0')
_ops("contiguous", "", default='Tensor self, *, MemoryFormat memory_format=0')
_ops("conv1d", "",
     default='Tensor input, Tensor weight, Tensor? bias=None, SymInt[1] stride=[1], SymInt[1] padding=[0], SymInt[1] dilation=[1], SymInt groups=1',
     padding='Tensor input, Tensor weight, Tensor? bias=None, SymInt[1] stride=[1], str padding="valid", SymInt[1] dilation=[1], SymInt groups=1',
)
_ops("conv2d", "",
     default='Tensor input, Tensor weight, Tensor? bias=None, SymInt[2] stride=[1, 1], SymInt[2] padding=[0, 0], SymInt[2] dilation=[1, 1], SymInt groups=1',
     padding='Tensor input, Tensor weight, Tensor? bias=None, SymInt[2] stride=[1, 1], str padding="valid", SymInt[2] dilation=[1, 1], SymInt groups=1',
)
_ops("conv3d", "",
     default='Tensor input, Tensor weight, Tensor? bias=None, SymInt[3] stride=[1, 1, 1], SymInt[3] padding=[0, 0, 0], SymInt[3] dilation=[1, 1, 1], SymInt groups=1',
     padding='Tensor input, Tensor weight, Tensor? bias=None, SymInt[3] stride=[1, 1, 1], str padding="valid", SymInt[3] dilation=[1, 1, 1], SymInt groups=1',
)
_ops("conv_transpose1d", "",
     default='Tensor input, Tensor weight, Tensor? bias=None, SymInt[1] stride=[1], SymInt[1] padding=[0], SymInt[1] output_padding=[0], SymInt groups=1, SymInt[1] dilation=[1]',
)
_ops("conv_transpose2d", "",
     input='Tensor input, Tensor weight, Tensor? bias=None, SymInt[2] stride=[1, 1], SymInt[2] padding=[0, 0], SymInt[2] output_padding=[0, 0], SymInt groups=1, SymInt[2] dilation=[1, 1]',
)
_ops("conv_transpose3d", "",
     input='Tensor input, Tensor weight, Tensor? bias=None, SymInt[3] stride=[1, 1, 1], SymInt[3] padding=[0, 0, 0], SymInt[3] output_padding=[0, 0, 0], SymInt groups=1, SymInt[3] dilation=[1, 1, 1]',
)
_ops("convolution", "",
     default='Tensor input, Tensor weight, Tensor? bias, SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed, SymInt[] output_padding, SymInt groups',
     out='Tensor input, Tensor weight, Tensor? bias, SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed, SymInt[] output_padding, SymInt groups, *, Tensor out',
)
_ops("copy_", "",
     default='Tensor self, Tensor src, bool non_blocking=False',
     Tensor='Tensor self, Tensor other',
     int='Tensor self, int other',
     float='Tensor self, float other',
)
_ops("copysign", "", default='Scalar a, Scalar b')
_ops("cosine_similarity", "", default='Tensor x1, Tensor x2, int dim=1, float eps=1e-08')
_ops("count_nonzero", "", default='Tensor self, int? dim=None')
_ops("cov", "", default='Tensor self, *, int correction=1, Tensor? fweights=None, Tensor? aweights=None')
_ops("cross", "", default='Tensor self, Tensor other, int? dim=None')
_ops("cummax cummin logcumsumexp unsqueeze unsqueeze_", "", default='Tensor self, int dim')
_ops("cumprod cumsum", "default out",
     default='Tensor self, int dim, *, ScalarType? dtype=None',
     dimname='Tensor self, str dim, *, ScalarType? dtype=None',
     dimname_out='Tensor self, str dim, *, ScalarType? dtype=None, Tensor out',
     out='Tensor self, int dim, *, ScalarType? dtype=None, Tensor out',
)
_ops("cumsum_", "default", default='Tensor self, int dim, *, ScalarType? dtype=None')
_ops("diag", "", default='Tensor self, int diagonal=0')
_ops("diag_embed", "", default='Tensor self, int offset=0, int dim1=-2, int dim2=-1')
_ops("diagflat", "", default='Tensor self, int offset=0')
_ops("diagonal", "", default='Tensor self, int offset=0, int dim1=0, int dim2=1')
_ops("diff", "", default='Tensor self, int n=1, int dim=-1, Tensor? prepend=None, Tensor? append=None')
_ops("dist", "", default='Tensor self, Tensor other, Scalar p=2')
_ops("div", "Tensor Tensor_mode out out_mode",
     Tensor='Tensor self, Tensor other',
     Scalar='Tensor self, Scalar other',
     Tensor_mode='Tensor self, Tensor other, *, str? rounding_mode',
     Scalar_mode='Tensor self, Scalar other, *, str? rounding_mode',
     out='Tensor self, Tensor other, *, Tensor out',
     out_mode='Tensor self, Tensor other, *, str? rounding_mode, Tensor out',
     Scalar_out='Tensor self, Scalar other, *, Tensor out',
     Scalar_mode_out='Tensor self, Scalar other, *, str? rounding_mode, Tensor out',
     int='int a, int b',
     complex='complex a, complex b',
     float='float a, float b',
     default='Scalar a, Scalar b',
)
_ops("div_", "Tensor Tensor_mode",
     Tensor='Tensor self, Tensor other',
     Tensor_mode='Tensor self, Tensor other, *, str? rounding_mode',
     Scalar='Tensor self, Scalar other',
     Scalar_mode='Tensor self, Scalar other, *, str? rounding_mode',
)
_ops("dot", "default",
     default='Tensor self, Tensor tensor',
     out='Tensor self, Tensor tensor, *, Tensor out',
)
_ops("dropout", "", default='Tensor input, float p, bool train')
_ops("dropout_", "", default='Tensor self, float p, bool train')
_ops("einsum", "",
     default='str equation, Tensor[] tensors, *, int[]? path=None',
     sublist='Tensor a, ...',
)
_ops("embedding", "",
     default='Tensor weight, Tensor indices, SymInt padding_idx=-1, bool scale_grad_by_freq=False, bool sparse=False',
     out='Tensor weight, Tensor indices, SymInt padding_idx=-1, bool scale_grad_by_freq=False, bool sparse=False, *, Tensor out',
)
_ops("embedding_renorm_", "default",
     default='Tensor self, Tensor indices, float max_norm, float norm_type',
)
_ops("embedding_bag", "",
     default='Tensor weight, Tensor indices, Tensor offsets, bool scale_grad_by_freq=False, int mode=0, bool sparse=False, Tensor? per_sample_weights=None, bool include_last_offset=False',
     padding_idx='Tensor weight, Tensor indices, Tensor offsets, bool scale_grad_by_freq, int mode, bool sparse, Tensor? per_sample_weights, bool include_last_offset, int? padding_idx',
)
_ops("empty", "memory_format",
     memory_format='SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None',
     out='SymInt[] size, *, MemoryFormat? memory_format=None, Tensor out',
     names='int[] size, *, str[]? names, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None',
     names_out='int[] size, *, str[]? names, MemoryFormat? memory_format=None, Tensor out',
)
_ops("empty_like ones_like zeros_like", "",
     default='Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None',
     out='Tensor self, *, MemoryFormat? memory_format=None, Tensor out',
)
_ops("empty_strided", "default",
     default='SymInt[] size, SymInt[] stride, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
)
_ops("eq ne", "Tensor Scalar Scalar_out Tensor_out",
     Tensor='Tensor self, Tensor other',
     Scalar='Tensor self, Scalar other',
     Scalar_out='Tensor self, Scalar other, *, Tensor out',
     Tensor_out='Tensor self, Tensor other, *, Tensor out',
     int_list='int[] a, int[] b',
     device='Device a, Device b',
     bool='bool a, bool b',
     enum='AnyEnumType a, AnyEnumType b',
     int='int a, int b',
     complex='complex a, complex b',
     float='float a, float b',
     int_float='int a, float b',
     float_int='float a, int b',
     float_complex='float a, complex b',
     complex_float='complex a, float b',
     default='Scalar a, Scalar b',
     str='str a, str b',
     float_list='float[] a, float[] b',
     Tensor_list='Tensor[] a, Tensor[] b',
     bool_list='bool[] a, bool[] b',
     str_list='str[] a, str[] b',
)
_ops("equal fmax fmin hypot igamma logaddexp", "default", default='Tensor self, Tensor other')
_ops("expand", "", default='Tensor self, SymInt[] size, *, bool implicit=False')
_ops("exponential_", "default", default='Tensor self, float lambd=1., *, Generator? generator=None')
_ops("eye", "",
     default='SymInt n, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
)
_ops("fill", "",
     Scalar='Tensor self, Scalar value',
     Scalar_out='Tensor self, Scalar value, *, Tensor out',
     Tensor='Tensor self, Tensor value',
     Tensor_out='Tensor self, Tensor value, *, Tensor out',
)
_ops("fill_", "Scalar Tensor",
     Scalar='Tensor self, Scalar value',
     Tensor='Tensor self, Tensor value',
)
_ops("fill_diagonal_", "", default='Tensor self, Scalar fill_value, bool wrap=False')
_ops("flip", "default", default='Tensor self, int[] dims')
_ops("floor_divide", "default out",
     default='Tensor self, Tensor other',
     Scalar='Tensor self, Scalar other',
     out='Tensor self, Tensor other, *, Tensor out',
     Scalar_out='Tensor self, Scalar other, *, Tensor out',
)
_ops("fmod", "Tensor Tensor_out",
     Tensor='Tensor self, Tensor other',
     Scalar='Tensor self, Scalar other',
     Tensor_out='Tensor self, Tensor other, *, Tensor out',
     Scalar_out='Tensor self, Scalar other, *, Tensor out',
     int='int a, int b',
     float='float a, float b',
     int_float='int a, float b',
     float_int='float a, int b',
     default='Scalar a, Scalar b',
)
_ops("from_file", "default",
     default='str filename, bool? shared=None, int? size=0, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
)
_ops("full", "",
     names='int[] size, Scalar fill_value, *, str[]? names, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
     default='SymInt[] size, Scalar fill_value, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
     names_out='int[] size, Scalar fill_value, *, str[]? names, Tensor out',
     out='SymInt[] size, Scalar fill_value, *, Tensor out',
)
_ops("full_like", "",
     default='Tensor self, Scalar fill_value, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None',
     out='Tensor self, Scalar fill_value, *, MemoryFormat? memory_format=None, Tensor out',
)
_ops("gather", "default out",
     default='Tensor self, int dim, Tensor index, *, bool sparse_grad=False',
     out='Tensor self, int dim, Tensor index, *, bool sparse_grad=False, Tensor out',
     dimname='Tensor self, str dim, Tensor index, *, bool sparse_grad=False',
     dimname_out='Tensor self, str dim, Tensor index, *, bool sparse_grad=False, Tensor out',
)
_ops("ge gt le lt", "Tensor Scalar Scalar_out Tensor_out",
     Tensor='Tensor self, Tensor other',
     Scalar='Tensor self, Scalar other',
     Scalar_out='Tensor self, Scalar other, *, Tensor out',
     Tensor_out='Tensor self, Tensor other, *, Tensor out',
     int='int a, int b',
     float='float a, float b',
     int_float='int a, float b',
     float_int='float a, int b',
     default='Scalar a, Scalar b',
     str='str a, str b',
)
_ops("gelu", "default out",
     default='Tensor self, *, str approximate="none"',
     out='Tensor self, *, str approximate="none", Tensor out',
)
_ops("ger outer", "", default='Tensor self, Tensor vec2')
_ops("get_autocast_dtype", "", default='str device_type')
_ops("grad", "",
     default='Tensor[] outputs, Tensor[] inputs, Tensor?[]? grad_outputs=None, bool? retain_graph=None, bool create_graph=False, bool allow_unused=False',
)
_ops("group_norm", "",
     default='Tensor input, int num_groups, Tensor? weight=None, Tensor? bias=None, float eps=1e-05, bool cudnn_enabled=True',
)
_ops("hann_window kaiser_window", "",
     default='int window_length, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
)
_ops("heaviside", "default", default='Tensor self, Tensor values')
_ops("histc", "default", default='Tensor self, int bins=100, Scalar min=0, Scalar max=0')
_ops("index", "Tensor Tensor_out",
     Tensor='Tensor self, Tensor?[] indices',
     Tensor_out='Tensor self, Tensor?[] indices, *, Tensor out',
     Tensor_hacked_twin='Tensor self, Tensor[] indices',
     str='str self, str substr, int start=0, int end=-1',
     list_int='int[] self, int el',
     list_float='float[] self, float el',
     list_bool='bool[] self, bool el',
     list_Tensor='Tensor[] self, Tensor el',
     list_str='str[] self, str el',
)
_ops("index_add index_add_", "default",
     default='Tensor self, int dim, Tensor index, Tensor source, *, Scalar alpha=1',
)
_ops("index_copy index_copy_", "default", default='Tensor self, int dim, Tensor index, Tensor source')
_ops("index_put index_put_", "",
     default='Tensor self, Tensor?[] indices, Tensor values, bool accumulate=False',
)
_ops("index_select", "default out",
     default='Tensor self, int dim, Tensor index',
     out='Tensor self, int dim, Tensor index, *, Tensor out',
     dimname='Tensor self, str dim, Tensor index',
     dimname_out='Tensor self, str dim, Tensor index, *, Tensor out',
)
_ops("initial_seed seed", "", default='Generator self')
_ops("is_autocast_cpu_enabled is_autocast_enabled is_grad_enabled", "", default='')
_ops("is_pinned pin_memory", "", default='Tensor self, Device? device=None')
_ops("isfinite", "",
     default='Tensor self',
     float='float a',
     complex='complex a',
)
_ops("isinf", "",
     default='Tensor self',
     out='Tensor self, *, Tensor out',
     float='float a',
     complex='complex a',
)
_ops("isnan", "default",
     default='Tensor self',
     out='Tensor self, *, Tensor out',
     float='float a',
     complex='complex a',
)
_ops("istft", "",
     default='Tensor self, int n_fft, int? hop_length=None, int? win_length=None, Tensor? window=None, bool center=True, bool normalized=False, bool? onesided=None, int? length=None, bool return_complex=False',
)
_ops("kthvalue", "", default='Tensor self, SymInt k, int dim=-1, bool keepdim=False')
_ops("layer_norm", "",
     default='Tensor input, SymInt[] normalized_shape, Tensor? weight=None, Tensor? bias=None, float eps=1e-05, bool cudnn_enable=True',
)
_ops("lerp", "Scalar Tensor Scalar_out Tensor_out",
     Scalar='Tensor self, Tensor end, Scalar weight',
     Tensor='Tensor self, Tensor end, Tensor weight',
     Scalar_out='Tensor self, Tensor end, Scalar weight, *, Tensor out',
     Tensor_out='Tensor self, Tensor end, Tensor weight, *, Tensor out',
)
_ops("linear", "",
     default='Tensor input, Tensor weight, Tensor? bias=None',
     out='Tensor input, Tensor weight, Tensor? bias=None, *, Tensor out',
)
_ops("linspace", "",
     default='Scalar start, Scalar end, int steps, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
)
_ops("log", "default out",
     default='Tensor self',
     out='Tensor self, *, Tensor out',
     int='int a',
     float='float a',
     complex='complex a',
     Scalar='Scalar a',
     int_int='int a, int b',
     float_float='float a, float b',
     complex_complex='complex a, complex b',
     int_float='int a, float b',
     float_int='float a, int b',
     int_complex='int a, complex b',
     complex_int='complex a, int b',
     float_complex='float a, complex b',
     complex_float='complex a, float b',
     Scalar_Scalar='Scalar a, Scalar b',
)
_ops("log_softmax softmax", "",
     int='Tensor self, int dim, ScalarType? dtype=None',
     Dimname='Tensor self, str dim, *, ScalarType? dtype=None',
     int_out='Tensor self, int dim, ScalarType? dtype=None, *, Tensor out',
)
_ops("logical_and logical_or logical_xor", "out",
     default='Tensor self, Tensor other',
     out='Tensor self, Tensor other, *, Tensor out',
)
_ops("logit", "default", default='Tensor self, float? eps=None')
_ops("logspace", "",
     default='Scalar start, Scalar end, int steps, float base=10., *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
)
_ops("logsumexp", "",
     default='Tensor self, int[1] dim, bool keepdim=False',
     names='Tensor self, str[1] dim, bool keepdim=False',
     names_out='Tensor self, str[1] dim, bool keepdim=False, *, Tensor out',
     out='Tensor self, int[1] dim, bool keepdim=False, *, Tensor out',
)
_ops("manual_seed", "", default='int seed')
_ops("masked_fill", "",
     Scalar='Tensor self, Tensor mask, Scalar value',
     Tensor='Tensor self, Tensor mask, Tensor value',
     Scalar_out='Tensor self, Tensor mask, Scalar value, *, Tensor out',
     Tensor_out='Tensor self, Tensor mask, Tensor value, *, Tensor out',
)
_ops("masked_fill_", "Scalar Tensor",
     Scalar='Tensor self, Tensor mask, Scalar value',
     Tensor='Tensor self, Tensor mask, Tensor value',
)
_ops("masked_scatter", "", default='Tensor self, Tensor mask, Tensor source')
_ops("masked_scatter_", "default", default='Tensor self, Tensor mask, Tensor source')
_ops("masked_select", "default", default='Tensor self, Tensor mask')
_ops("matmul", "",
     default='Tensor self, Tensor other',
     out='Tensor self, Tensor other, *, Tensor out',
)
_ops("max", "default dim dim_max unary_out",
     other='Tensor self, Tensor other',
     default='Tensor self',
     dim='Tensor self, int dim, bool keepdim=False',
     dim_max='Tensor self, int dim, bool keepdim=False, *, Tensor max, Tensor max_values',
     names_dim='Tensor self, str dim, bool keepdim=False',
     names_dim_max='Tensor self, str dim, bool keepdim=False, *, Tensor max, Tensor max_values',
     unary_out='Tensor self, *, Tensor out',
     out='Tensor self, Tensor other, *, Tensor out',
)
_ops("maximum minimum", "default out",
     default='Tensor self, Tensor other',
     out='Tensor self, Tensor other, *, Tensor out',
)
_ops("mean", "dim out",
     default='Tensor self, *, ScalarType? dtype=None',
     dim='Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None',
     names_dim='Tensor self, str[1] dim, bool keepdim=False, *, ScalarType? dtype=None',
     names_out='Tensor self, str[1] dim, bool keepdim=False, *, ScalarType? dtype=None, Tensor out',
     out='Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None, Tensor out',
     dtype_out='Tensor self, *, ScalarType? dtype=None, Tensor out',
)
_ops("min", "default dim dim_min unary_out",
     other='Tensor self, Tensor other',
     default='Tensor self',
     dim='Tensor self, int dim, bool keepdim=False',
     dim_min='Tensor self, int dim, bool keepdim=False, *, Tensor min, Tensor min_indices',
     names_dim='Tensor self, str dim, bool keepdim=False',
     names_dim_min='Tensor self, str dim, bool keepdim=False, *, Tensor min, Tensor min_indices',
     unary_out='Tensor self, *, Tensor out',
     out='Tensor self, Tensor other, *, Tensor out',
)
_ops("mode", "default", default='Tensor self, int dim=-1, bool keepdim=False')
_ops("mul", "Tensor out",
     Tensor='Tensor self, Tensor other',
     Scalar='Tensor self, Scalar other',
     out='Tensor self, Tensor other, *, Tensor out',
     Scalar_out='Tensor self, Scalar other, *, Tensor out',
     left_t='t[] l, int n',
     right_='int n, t[] l',
     int='int a, int b',
     complex='complex a, complex b',
     float='float a, float b',
     int_complex='int a, complex b',
     complex_int='complex a, int b',
     float_complex='float a, complex b',
     complex_float='complex a, float b',
     int_float='int a, float b',
     float_int='float a, int b',
     default='Scalar a, Scalar b',
)
_ops("mul_", "Tensor",
     Tensor='Tensor self, Tensor other',
     Scalar='Tensor self, Scalar other',
     t='t[] l, int n',
)
_ops("multinomial", "default",
     default='Tensor self, SymInt num_samples, bool replacement=False, *, Generator? generator=None',
)
_ops("mv", "",
     default='Tensor self, Tensor vec',
     out='Tensor self, Tensor vec, *, Tensor out',
)
_ops("nan_to_num nan_to_num_", "",
     default='Tensor self, float? nan=None, float? posinf=None, float? neginf=None',
)
_ops("nanmean", "",
     default='Tensor self, int[1]? dim=None, bool keepdim=False, *, ScalarType? dtype=None',
     out='Tensor self, int[1]? dim=None, bool keepdim=False, *, ScalarType? dtype=None, Tensor out',
)
_ops("nanquantile quantile", "",
     default='Tensor self, Tensor q, int? dim=None, bool keepdim=False, *, str interpolation="linear"',
)
_ops("nansum", "default out",
     default='Tensor self, int[1]? dim=None, bool keepdim=False, *, ScalarType? dtype=None',
     out='Tensor self, int[1]? dim=None, bool keepdim=False, *, ScalarType? dtype=None, Tensor out',
)
_ops("narrow", "", default='Tensor self, int dim, SymInt start, SymInt length')
_ops("native_batch_norm", "default out",
     default='Tensor input, Tensor? weight, Tensor? bias, Tensor? running_mean, Tensor? running_var, bool training, float momentum, float eps',
     out='Tensor input, Tensor? weight, Tensor? bias, Tensor? running_mean, Tensor? running_var, bool training, float momentum, float eps, *, Tensor out, Tensor save_mean, Tensor save_invstd',
)
_ops("native_dropout", "default",
     default='Tensor input, float p, bool? train',
     out='Tensor input, float p, bool? train, *, Tensor out0, Tensor out1',
)
_ops("native_layer_norm", "default",
     default='Tensor input, SymInt[] normalized_shape, Tensor? weight, Tensor? bias, float eps',
     out='Tensor input, SymInt[] normalized_shape, Tensor? weight, Tensor? bias, float eps, *, Tensor out0, Tensor out1, Tensor out2',
)
_ops("new_empty new_ones new_zeros", "",
     default='Tensor self, SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
)
_ops("new_full", "",
     default='Tensor self, SymInt[] size, Scalar fill_value, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
)
_ops("norm", "ScalarOpt_dim ScalarOpt_dim_dtype dtype_out out",
     Scalar='Tensor self, Scalar p=2',
     ScalarOpt_dim='Tensor self, Scalar? p, int[1] dim, bool keepdim=False',
     names_ScalarOpt_dim='Tensor self, Scalar? p, str[1] dim, bool keepdim=False',
     ScalarOpt_dim_dtype='Tensor self, Scalar? p, int[1] dim, bool keepdim, *, ScalarType dtype',
     dtype_out='Tensor self, Scalar? p, int[1] dim, bool keepdim, *, ScalarType dtype, Tensor out',
     out='Tensor self, Scalar? p, int[1] dim, bool keepdim=False, *, Tensor out',
     ScalarOpt_dtype='Tensor self, Scalar? p, *, ScalarType dtype',
     ScalarOpt_dtype_out='Tensor self, Scalar? p, *, ScalarType dtype, Tensor out',
     Scalar_out='Tensor self, Scalar p=2, *, Tensor out',
     names_ScalarOpt_dim_dtype='Tensor self, Scalar? p, str[1] dim, bool keepdim, *, ScalarType dtype',
     names_dtype_out='Tensor self, Scalar? p, str[1] dim, bool keepdim, *, ScalarType dtype, Tensor out',
     names_out='Tensor self, Scalar? p, str[1] dim, bool keepdim=False, *, Tensor out',
)
_ops("normal_", "default", default='Tensor self, float mean=0., float std=1., *, Generator? generator=None')
_ops("ones zeros", "",
     names='int[] size, *, str[]? names, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
     default='SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
     names_out='int[] size, *, str[]? names, Tensor out',
     out='SymInt[] size, *, Tensor out',
)
_ops("pairwise_distance", "",
     default='Tensor x1, Tensor x2, float p=2., float eps=9.9999999999999995e-07, bool keepdim=False',
)
_ops("pdist", "", default='Tensor self, float p=2.')
_ops("permute", "", default='Tensor self, int[] dims')
_ops("pinverse", "", default='Tensor self, float rcond=1.0000000000000001e-15')
_ops("pixel_shuffle", "default", default='Tensor self, int upscale_factor')
_ops("pixel_unshuffle", "default", default='Tensor self, int downscale_factor')
_ops("polar", "", default='Tensor abs, Tensor angle')
_ops("pow", "Tensor_Tensor Tensor_Scalar Scalar Scalar_out Tensor_Scalar_out Tensor_Tensor_out",
     Tensor_Tensor='Tensor self, Tensor exponent',
     Tensor_Scalar='Tensor self, Scalar exponent',
     Scalar='Scalar self, Tensor exponent',
     Scalar_out='Scalar self, Tensor exponent, *, Tensor out',
     Tensor_Scalar_out='Tensor self, Scalar exponent, *, Tensor out',
     Tensor_Tensor_out='Tensor self, Tensor exponent, *, Tensor out',
     int='int a, int b',
     complex='complex a, complex b',
     float='float a, float b',
     int_float='int a, float b',
     float_int='float a, int b',
     float_complex='float a, complex b',
     complex_float='complex a, float b',
     Scalar_Scalar='Scalar a, Scalar b',
     int_to_int='int a, int b',
)
_ops("prod", "default dim_int int_out",
     default='Tensor self, *, ScalarType? dtype=None',
     dim_int='Tensor self, int dim, bool keepdim=False, *, ScalarType? dtype=None',
     dim_Dimname='Tensor self, str dim, bool keepdim=False, *, ScalarType? dtype=None',
     Dimname_out='Tensor self, str dim, bool keepdim=False, *, ScalarType? dtype=None, Tensor out',
     int_out='Tensor self, int dim, bool keepdim=False, *, ScalarType? dtype=None, Tensor out',
     out='Tensor self, *, ScalarType? dtype=None, Tensor out',
)
_ops("promote_types", "", default='ScalarType type1, ScalarType type2')
_ops("rand randn", "",
     default='SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None',
     generator='SymInt[] size, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None')
_ops("rand_like randn_like", "",
     default='Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None',
)
_ops("randint", "",
     default='SymInt high, SymInt[] size, *, ScalarType? dtype=4, Layout? layout=None, Device? device=None, bool? pin_memory=None',
)
_ops("randint_like", "",
     default='Tensor self, SymInt high, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None',
)
_ops("random_", "default", default='Tensor self, *, Generator? generator=None')
_ops("randperm", "",
     default='SymInt n, *, ScalarType? dtype=4, Layout? layout=None, Device? device=None, bool? pin_memory=None',
)
_ops("record_stream", "", default='Tensor self, Stream s')
_ops("relu", "default",
     default='Tensor self',
     out='Tensor self, *, Tensor out',
)
_ops("remainder", "Tensor Scalar_Tensor Tensor_out",
     Tensor='Tensor self, Tensor other',
     Scalar='Tensor self, Scalar other',
     Scalar_Tensor='Scalar self, Tensor other',
     Tensor_out='Tensor self, Tensor other, *, Tensor out',
     Scalar_out='Tensor self, Scalar other, *, Tensor out',
     Scalar_Tensor_out='Scalar self, Tensor other, *, Tensor out',
     int='int a, int b',
     float='float a, float b',
     int_float='int a, float b',
     float_int='float a, int b',
     default='Scalar a, Scalar b',
)
_ops("requires_grad_", "", default='Tensor self, bool requires_grad=True')
_ops("reshape", "", default='Tensor self, SymInt[] shape')
_ops("resize_", "default", default='Tensor self, SymInt[] size, *, MemoryFormat? memory_format=None')
_ops("resize_as_", "", default='Tensor self, Tensor the_template, *, MemoryFormat? memory_format=None')
_ops("rms_norm", "", default='Tensor input, SymInt[] normalized_shape, Tensor? weight=None, float? eps=None')
_ops("roll", "default", default='Tensor self, SymInt[1] shifts, int[1] dims=[]')
_ops("rot90", "", default='Tensor self, int k=1, int[] dims=[0, 1]')
_ops("round", "default decimals out decimals_out",
     default='Tensor self',
     decimals='Tensor self, *, int decimals',
     out='Tensor self, *, Tensor out',
     decimals_out='Tensor self, *, int decimals, Tensor out',
     int='int a',
     float='float a',
     Scalar='Scalar a',
)
_ops("save", "", default='t item, str filename')
_ops("scaled_dot_product_attention", "",
     default='Tensor query, Tensor key, Tensor value, Tensor? attn_mask=None, float dropout_p=0., bool is_causal=False, *, float? scale=None, bool enable_gqa=False',
)
_ops("scatter", "value src reduce value_reduce src_out value_out reduce_out value_reduce_out",
     value='Tensor self, int dim, Tensor index, Scalar value',
     src='Tensor self, int dim, Tensor index, Tensor src',
     reduce='Tensor self, int dim, Tensor index, Tensor src, *, str reduce',
     value_reduce='Tensor self, int dim, Tensor index, Scalar value, *, str reduce',
     src_out='Tensor self, int dim, Tensor index, Tensor src, *, Tensor out',
     value_out='Tensor self, int dim, Tensor index, Scalar value, *, Tensor out',
     reduce_out='Tensor self, int dim, Tensor index, Tensor src, *, str reduce, Tensor out',
     value_reduce_out='Tensor self, int dim, Tensor index, Scalar value, *, str reduce, Tensor out',
     dimname_src='Tensor self, str dim, Tensor index, Tensor src',
     dimname_value='Tensor self, str dim, Tensor index, Scalar value',
)
_ops("scatter_add scatter_add_", "default", default='Tensor self, int dim, Tensor index, Tensor src')
_ops("segment_reduce", "default",
     default='Tensor data, str reduce, *, Tensor? lengths=None, Tensor? indices=None, Tensor? offsets=None, int axis=0, bool unsafe=False, Scalar? initial=None',
)
_ops("select", "",
     Dimname='Tensor self, str dim, int index',
     int='Tensor self, int dim, SymInt index',
     t='t[] list, int idx',
)
_ops("set_grad_enabled", "", default='bool val')
_ops("slice", "",
     Tensor='Tensor self, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1',
     t='t[] l, int? start=None, int? end=None, int step=1',
     str='str string, int? start=None, int? end=None, int step=1',
)
_ops("softplus", "default", default='Tensor self, Scalar beta=1, Scalar threshold=20')
_ops("sort", "stable values_stable",
     default='Tensor self, int dim=-1, bool descending=False',
     stable='Tensor self, *, bool? stable, int dim=-1, bool descending=False',
     values_stable='Tensor self, *, bool? stable, int dim=-1, bool descending=False, Tensor values, Tensor indices',
     values='Tensor self, int dim=-1, bool descending=False, *, Tensor values, Tensor indices',
     dimname='Tensor self, str dim, bool descending=False',
     dimname_values='Tensor self, str dim, bool descending=False, *, Tensor values, Tensor indices',
     dimname_stable='Tensor self, *, bool? stable, str dim, bool descending=False',
     dimname_values_stable='Tensor self, *, bool? stable, str dim, bool descending=False, Tensor values, Tensor indices',
     int='int[] self, bool reverse=False',
     float='float[] self, bool reverse=False',
     Tensor='Tensor[] self, bool reverse=False',
     bool='bool[] self, bool reverse=False',
     str='str[] self, bool reverse=False',
     any='t[] self, bool reverse=False',
)
_ops("split", "",
     Tensor='Tensor self, SymInt split_size, int dim=0',
     sizes='Tensor self, SymInt[] split_size, int dim=0',
     str='str self, str? separator=None, int max=-1',
     default='Tensor self, int[] split_sizes, int dim=0',
)
_ops("split_with_sizes", "", default='Tensor self, SymInt[] split_sizes, int dim=0')
_ops("square zero", "",
     default='Tensor self',
     out='Tensor self, *, Tensor out',
)
_ops("squeeze", "",
     default='Tensor self',
     dim='Tensor self, int dim',
     dims='Tensor self, int[] dim',
     dimname='Tensor self, str dim',
)
_ops("stack", "",
     default='Tensor[] tensors, int dim=0',
     out='Tensor[] tensors, int dim=0, *, Tensor out',
)
_ops("std var", "correction correction_out",
     default='Tensor self, bool unbiased=True',
     dim='Tensor self, int[1]? dim, bool unbiased=True, bool keepdim=False',
     correction='Tensor self, int[1]? dim=None, *, Scalar? correction=None, bool keepdim=False',
     names_dim='Tensor self, str[1] dim, bool unbiased=True, bool keepdim=False',
     names_out='Tensor self, str[1] dim, bool unbiased=True, bool keepdim=False, *, Tensor out',
     out='Tensor self, int[1]? dim, bool unbiased=True, bool keepdim=False, *, Tensor out',
     correction_out='Tensor self, int[1]? dim=None, *, Scalar? correction=None, bool keepdim=False, Tensor out',
     correction_names='Tensor self, str[1] dim, *, Scalar? correction=None, bool keepdim=False',
     correction_names_out='Tensor self, str[1] dim, *, Scalar? correction=None, bool keepdim=False, Tensor out',
)
_ops("std_mean var_mean", "", default='Tensor self, bool unbiased=True')
_ops("stft", "",
     default='Tensor self, int n_fft, int? hop_length=None, int? win_length=None, Tensor? window=None, bool normalized=False, bool? onesided=None, bool? return_complex=None, bool? align_to_window=None',
)
_ops("sub", "Tensor out",
     Tensor='Tensor self, Tensor other, *, Scalar alpha=1',
     Scalar='Tensor self, Scalar other, Scalar alpha=1',
     out='Tensor self, Tensor other, *, Scalar alpha=1, Tensor out',
     Scalar_out='Tensor self, Scalar other, Scalar alpha=1, *, Tensor out',
     int='int a, int b',
     complex='complex a, complex b',
     float='float a, float b',
     int_complex='int a, complex b',
     complex_int='complex a, int b',
     float_complex='float a, complex b',
     complex_float='complex a, float b',
     int_float='int a, float b',
     float_int='float a, int b',
     default='Scalar a, Scalar b',
)
_ops("sub_", "Tensor",
     Tensor='Tensor self, Tensor other, *, Scalar alpha=1',
     Scalar='Tensor self, Scalar other, Scalar alpha=1',
)
_ops("sum", "dim_IntList IntList_out",
     dim_IntList='Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None',
     default='Tensor self, *, ScalarType? dtype=None',
     dim_DimnameList='Tensor self, str[1] dim, bool keepdim=False, *, ScalarType? dtype=None',
     DimnameList_out='Tensor self, str[1] dim, bool keepdim=False, *, ScalarType? dtype=None, Tensor out',
     IntList_out='Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None, Tensor out',
     out='Tensor self, *, ScalarType? dtype=None, Tensor out',
     int='int[] self',
     float='float[] self',
     complex='complex[] self',
     bool='bool[] self',
)
_ops("svd", "", default='Tensor self, bool some=True, bool compute_uv=True')
_ops("swapaxes", "", default='Tensor self, int axis0, int axis1')
_ops("swapdims transpose_", "", default='Tensor self, int dim0, int dim1')
_ops("take", "default", default='Tensor self, Tensor index')
_ops("take_along_dim", "", default='Tensor self, Tensor indices, int? dim=None')
_ops("tensor", "",
     bool='bool t, *, ScalarType? dtype=None, Device? device=None, bool requires_grad=False',
     float='float t, *, ScalarType? dtype=None, Device? device=None, bool requires_grad=False',
     int='int t, *, ScalarType? dtype=None, Device? device=None, bool requires_grad=False',
     complex='complex t, *, ScalarType? dtype=None, Device? device=None, bool requires_grad=False',
     default='t[] data, *, ScalarType? dtype=None, Device? device=None, bool requires_grad=False',
)
_ops("tensordot", "", default='Tensor self, Tensor other, int[] dims_self, int[] dims_other')
_ops("tile", "", default='Tensor self, SymInt[] dims')
_ops("to", "",
     device='Tensor self, Device device, ScalarType dtype, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None',
     dtype='Tensor self, ScalarType dtype, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None',
     other='Tensor self, Tensor other, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None',
     dtype_layout='Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None',
     prim_Device='Tensor self, Device? device, int? dtype=None, bool non_blocking=False, bool copy=False',
     prim_dtype='Tensor self, int? dtype=None, bool non_blocking=False, bool copy=False',
     prim_other='Tensor self, bool non_blocking=False, bool copy=False',
)
_ops("to_dense", "", default='Tensor self, ScalarType? dtype=None, *, bool? masked_grad=None')
_ops("to_sparse", "",
     default='Tensor self, *, Layout? layout=None, int[2]? blocksize=None, int? dense_dim=None',
)
_ops("to_sparse_csr", "", default='Tensor self, int? dense_dim=None')
_ops("topk", "default values",
     default='Tensor self, SymInt k, int dim=-1, bool largest=True, bool sorted=True',
     values='Tensor self, SymInt k, int dim=-1, bool largest=True, bool sorted=True, *, Tensor values, Tensor indices',
)
_ops("transpose", "",
     int='Tensor self, int dim0, int dim1',
     Dimname='Tensor self, str dim0, str dim1',
)
_ops("tril triu", "default", default='Tensor self, SymInt diagonal=0')
_ops("tril_indices triu_indices", "default",
     default='int row, int col, int offset=0, *, ScalarType? dtype=4, Layout? layout=None, Device? device=None, bool? pin_memory=None',
)
_ops("true_divide", "",
     Tensor='Tensor self, Tensor other',
     Scalar='Tensor self, Scalar other',
     out='Tensor self, Tensor other, *, Tensor out',
)
_ops("unfold", "default", default='Tensor self, int dimension, int size, int step')
_ops("uniform_", "default", default='Tensor self, float from=0., float to=1., *, Generator? generator=None')
_ops("unique_consecutive", "default",
     default='Tensor self, bool return_inverse=False, bool return_counts=False, int? dim=None',
)
_ops("unique_dim", "default",
     default='Tensor self, int dim, bool sorted=True, bool return_inverse=False, bool return_counts=False',
     out='Tensor self, int dim, bool sorted=True, bool return_inverse=False, bool return_counts=False, *, Tensor out0, Tensor out1, Tensor out2',
)
_ops("vander", "", default='Tensor x, int? N=None, bool increasing=False')
_ops("view", "default",
     default='Tensor self, SymInt[] size',
     dtype='Tensor self, ScalarType dtype',
)
_ops("where", "self self_out",
     self='Tensor condition, Tensor self, Tensor other',
     ScalarOther='Tensor condition, Tensor self, Scalar other',
     ScalarSelf='Tensor condition, Scalar self, Tensor other',
     Scalar='Tensor condition, Scalar self, Scalar other',
     default='Tensor condition',
     self_out='Tensor condition, Tensor self, Tensor other, *, Tensor out',
)
