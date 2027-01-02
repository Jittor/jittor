"""ATen packet signatures for rand through where."""


def register(_ops):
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
    _ops("unbind", "",
         int='Tensor self, int dim=0',
         Dimname='Tensor self, str dim',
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
