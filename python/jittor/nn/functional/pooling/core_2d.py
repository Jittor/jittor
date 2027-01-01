"""Stateless core 2d pooling implementation."""

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.dispatch import backend_op, dispatch_context, try_dispatch
from jittor._core.hooks import _backward_grad_mode

_BACKEND_MAX_POOL = backend_op("max_pool")
from jittor.backends.cuda.kernels.pooling.pool2d import pool2d_cuda_options
from ._checks import expect_rank
from .average import avg_pool2d
from . import _state
from .._layout import channels_last_source, channels_last_view


def _affine_relu_inputs(x, source):
    """Recognize a pending channelwise affine map followed by ReLU."""
    if tuple(x._producer_transpose_axes()) == (0, 3, 1, 2):
        source = x._input(0)
    if source._producer_op() != "unary.relu":
        return None
    operands = source._inputs()
    if len(operands) != 1:
        return None
    affine = operands[0]
    if affine._producer_op() != "binary.add":
        return None
    operands = affine._inputs()
    if len(operands) != 2:
        return None
    product, bias = operands
    if product._producer_op() != "binary.multiply":
        return None
    operands = product._inputs()
    if len(operands) != 2:
        return None
    value, scale = operands
    if (value.shape != source.shape or not value._storage_is_contiguous()
            or any(v.dtype != source.dtype for v in (affine, product, value, scale, bias))):
        return None
    for coefficient in (scale, bias):
        if (coefficient.shape != source.shape or coefficient._storage_strides()[-1] != 1
                or any(size > 1 and stride for size, stride in
                       zip(coefficient.shape[:-1], coefficient._storage_strides()[:-1]))):
            return None
    return value, scale[0, 0, 0], bias[0, 0, 0]


def _max_pool2d_nhwc(source, op, kernel_size, stride, padding, h, w):
    """Max/min pooling of dense NHWC storage, answered in NHWC.

    Channels are the fastest axis of both tensors, so a warp reads and
    writes consecutive channels of one window position. The backward, as the
    NCHW one: the gradient goes to the first position of the window that
    holds the pooled value.
    """
    N, H, W, C = source.shape
    window = f'''
        int k1 = i1*{stride[0]}-{padding[0]};
        int k2 = i2*{stride[1]}-{padding[1]};
        int k1_ = min(k1 + {kernel_size[0]}, in0_shape1);
        int k2_ = min(k2 + {kernel_size[1]}, in0_shape2);
        k1 = max(0, k1);
        k2 = max(0, k2);
    '''
    backward_body = window + '''
        int bo=1;
        for (int p = k1; p < k1_ && bo; ++p)
            for (int q = k2; q < k2_ && bo; ++q) {
                if (@pout(i0,i1,i2,i3) == @in0(i0,p,q,i3)) {
                    atomicAdd(&@out(i0,p,q,i3), @dout(i0,i1,i2,i3)),
                    bo=0;
                }
            }
    '''
    body = window + f'''
        @out(i0, i1, i2, i3) = @expand_op(init_{op}, @out_type);
        for (int p = k1; p < k1_; ++p)
            for (int q = k2; q < k2_; ++q)
                @out(i0, i1, i2, i3) = @expand_op({op}, @out_type, @out(i0, i1, i2, i3), @out_type, @in0(i0, p, q, i3), @in0_type);
    '''
    options = pool2d_cuda_options(body, backward_body)
    out = jt.code(
        [N, h, w, C], source.dtype, [source], **options,
        cpu_src=f'''
            using namespace std;
            for (int i0=0; i0<out_shape0; i0++)
            for (int i1=0; i1<out_shape1; i1++)
            for (int i2=0; i2<out_shape2; i2++)
            for (int i3=0; i3<out_shape3; i3++)
                {{ {body} }}
        ''',
        cpu_grad_src=[f'''
            using namespace std;
            std::memset(out_p, 0, out->size);
            #define atomicAdd(a,b) (*a) += b
            for (int i0=0; i0<pout_shape0; i0++)
            for (int i1=0; i1<pout_shape1; i1++)
            for (int i2=0; i2<pout_shape2; i2++)
            for (int i3=0; i3<pout_shape3; i3++)
                {{ {backward_body} }}
        '''],
    )
    return channels_last_view(out)


def _max_pool2d_affine_relu_nhwc(inputs, kernel_size, stride, padding, h, w):
    x, _, _ = inputs
    n, height, width, channels = x.shape
    kh, kw = kernel_size
    sh, sw = stride
    ph, pw = padding
    body = f'''
        const auto scale = @in1(i3);
        const auto bias = @in2(i3);
        const int first_h = i1 * {sh} - {ph};
        const int first_w = i2 * {sw} - {pw};
        auto result = @expand_op(init_maximum, @out_type);
        #pragma unroll
        for (int row = 0; row < {kh}; ++row) {{
            const int r = first_h + row;
            if ((unsigned)r >= {height}) continue;
            #pragma unroll
            for (int column = 0; column < {kw}; ++column) {{
                const int c = first_w + column;
                if ((unsigned)c >= {width}) continue;
                // Preserve the rounding of each materialized elementwise op.
                const auto scaled = static_cast<out0_type>(float(@in0(i0, r, c, i3)) * float(scale));
                const auto shifted = static_cast<out0_type>(float(scaled) + float(bias));
                const auto active = @expand_op(relu, @out_type, shifted, @out_type);
                result = @expand_op(maximum, @out_type, result, @out_type, active, @out_type);
            }}
        }}
        @out(i0, i1, i2, i3) = result;
    '''
    options = pool2d_cuda_options(body, "")
    return channels_last_view(jt.code(
        [n, h, w, channels], x.dtype, list(inputs),
        cuda_header=options["cuda_header"], cuda_src=options["cuda_src"]))


def _pool2d_parameters(kernel_size, stride=None, padding=0, dilation=None, return_indices=None, ceil_mode=False, count_include_pad=True, op='maximum'):
    assert dilation == None
    assert return_indices == None or op == "maximum"
    p_return_indices = return_indices
    p_kernel_size = tuple(kernel_size) if isinstance(kernel_size, (tuple, list)) else (kernel_size, kernel_size)
    p_op = op
    stride = stride if stride else kernel_size
    p_stride = tuple(stride) if isinstance(stride, (tuple, list)) else (stride, stride)
    p_padding = tuple(padding) if isinstance(padding, (tuple, list)) else (padding, padding)
    p_ceil_mode = ceil_mode
    # torch's count_include_pad selects the averaging *divisor*; it is not
    # conditional on the padding being non-zero. The old
    # ``count_include_pad and padding != 0`` read the raw argument, so
    # padding=(0,0) took a different branch than padding=0 (a tuple is
    # never == 0) and the same pooling produced different numbers. Same fix
    # as Pool3d. op="mean" no longer reads this at all -- it delegates to
    # jt.nn.avg_pool2d -- but MaxPool2d/MaxPool3d still snapshot it.
    p_count_include_pad = count_include_pad
    for item in p_kernel_size:
        if item <= 0:
            raise RuntimeError(f"kernel_size must be greater than zero, but got {item}")
    for item in p_stride:
        if item <= 0:
            raise RuntimeError(f"stride must be greater than zero, but got {item}")
    for item, k in zip(p_padding, p_kernel_size):
        if item < 0:
            raise RuntimeError(f"padding must be non-negative, but got {item}")
        if item * 2 > k:
            raise RuntimeError(
                f"padding should be at most half of kernel size, but got padding={padding} and kernel_size={kernel_size}"
            )
    return {
        "ceil_mode": p_ceil_mode,
        "count_include_pad": p_count_include_pad,
        "kernel_size": p_kernel_size,
        "op": p_op,
        "padding": p_padding,
        "return_indices": p_return_indices,
        "stride": p_stride,
    }


def _pool2d(x, *, ceil_mode, count_include_pad, kernel_size, op, padding, return_indices, stride):
    if op == "mean":
        # One implementation of average pooling for the whole package; see
        # jittor/nn/functional/pooling.py. The kernels below stay for
        # maximum/minimum, whose semantics this class still owns.
        return avg_pool2d(
            x, kernel_size, stride, padding,
            ceil_mode, count_include_pad)
    expect_rank(x, 4, "max_pool2d" if op == "maximum" else "min_pool2d", unbatched=True)
    if len(x.shape) == 3:
        res = _pool2d(
            x.unsqueeze(0),
            ceil_mode=ceil_mode,
            count_include_pad=count_include_pad,
            kernel_size=kernel_size,
            op=op,
            padding=padding,
            return_indices=return_indices,
            stride=stride,
        )
        if return_indices and isinstance(res, tuple):
            return res[0].squeeze(0), res[1].squeeze(0)
        return res.squeeze(0)
    N,C,H,W = x.shape
    if C == 0:
        raise RuntimeError(f"Expected non-zero channel dimension for pooling, got {list(x.shape)}")
    # torch only requires the *padded* input to be at least the kernel size
    # (so the output has size >= 1). The original guard ignored padding, which
    # wrongly rejected e.g. SPPF's MaxPool2d(kernel=13, padding=6) on an 8x8
    # feature map (padded 20x20, valid in torch). Make the guard padding-aware;
    # for padding=0 this only additionally allows the H==kernel boundary, which
    # torch accepts (output 1), so no previously-passing case regresses.
    if (H + 2*padding[0] < kernel_size[0]
            or W + 2*padding[1] < kernel_size[1]):
        raise RuntimeError(f"size of var should be larger than kernel_size")
    if ceil_mode == False:
        h = (H+padding[0]*2-kernel_size[0])//stride[0]+1
        w = (W+padding[1]*2-kernel_size[1])//stride[1]+1
        use_code_op = op in ['maximum', 'minimum'] and not _backward_grad_mode.get()
    else:
        h = (H+padding[0]*2-kernel_size[0] + stride[0] - 1)//stride[0]+1
        w = (W+padding[1]*2-kernel_size[1] + stride[1] - 1)//stride[1]+1
        # Match PyTorch pooling_output_shape_pad_lr: drop trailing windows
        # starting completely inside the right/bottom padding so max pooling
        # never emits uninitialized -FLT_MAX entries.
        if (h - 1) * stride[0] >= H + padding[0]:
            h -= 1
        if (w - 1) * stride[1] >= W + padding[1]:
            w -= 1
        use_code_op = op in ['maximum', 'minimum'] and not _backward_grad_mode.get()

    if return_indices and dtype_name(x.dtype) in ("float16", "bfloat16") and dispatch_context(x).backend == "cpu":
        result = _pool2d(x.float32(), ceil_mode=ceil_mode, count_include_pad=count_include_pad,
                          kernel_size=kernel_size, op=op, padding=padding,
                          return_indices=return_indices, stride=stride)
        values, indices = result
        return values.cast(x.dtype), indices

    may_be_nhwc = (
        use_code_op and _state.pool_use_code_op and not return_indices
        and (not x._storage_is_contiguous() or C == 1 or (H == 1 and W == 1))
    )
    backend_max_tried = False
    if (
        not may_be_nhwc
        and not _backward_grad_mode.get()
        and op == "maximum"
        and _state.pool_use_code_op
        and h > 0 and w > 0
        and (h - 1) * stride[0] < H + padding[0]
        and (w - 1) * stride[1] < W + padding[1]
    ):
        backend_max_tried = True
        need_idx = bool(return_indices)
        res = _BACKEND_MAX_POOL(
            x, kernel_size, stride, padding,
            (int(h), int(w)), need_idx, False, not need_idx,
        )
        if res is not None:
            return res

    fast = try_dispatch(
        "nn.pool2d", x, kernel_size, stride, padding,
        None, return_indices, ceil_mode, count_include_pad, op)
    if fast is not None:
        return fast
    dtype = dtype_name(x.dtype)
    if dtype in ("float16", "bfloat16"):
        if dispatch_context(x).backend == "rocm":
            # Max/min selects one of the original half values exactly in
            # FP32. The FP32 pooling backward also avoids unsupported
            # narrow atomics in HIP CodeOp kernels.
            with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
                result = _pool2d(x.float32(), ceil_mode=ceil_mode,
                    count_include_pad=count_include_pad, kernel_size=kernel_size,
                    op=op, padding=padding, return_indices=return_indices, stride=stride)
                if return_indices:
                    values, indices = result
                    return values.cast(dtype), indices
                return result.cast(dtype)
    if may_be_nhwc:
        source = channels_last_source(x)
        if source is not None:
            if (jt.flags.no_grad and not jt.flags.amp_reg and op == "maximum"
                    and dtype == "float16" and x.numel() >= (1 << 20)
                    and kernel_size[0] * kernel_size[1] <= 16
                    and dispatch_context(x).backend == "cuda"):
                inputs = _affine_relu_inputs(x, source)
                if inputs is not None:
                    return _max_pool2d_affine_relu_nhwc(inputs, kernel_size, stride, padding, h, w)
            return _max_pool2d_nhwc(source, op, kernel_size, stride, padding, h, w)
    if use_code_op and _state.pool_use_code_op:
        if (
            not backend_max_tried
            and op == "maximum"
            and h > 0 and w > 0
            and (h - 1) * stride[0] < H + padding[0]
            and (w - 1) * stride[1] < W + padding[1]
        ):
            need_idx = bool(return_indices)
            res = _BACKEND_MAX_POOL(
                x, kernel_size, stride, padding,
                (int(h), int(w)), need_idx, False, not need_idx,
            )
            if res is not None:
                return res
        forward_body = f'''
                int k3 = i3*{stride[1]}-{padding[1]};
                int k2 = i2*{stride[0]}-{padding[0]};
                int k3_ = min(k3 + {kernel_size[1]}, in0_shape3);
                int k2_ = min(k2 + {kernel_size[0]}, in0_shape2);
                k3 = max(0, k3);
                k2 = max(0, k2);
            '''
        if not return_indices:
            forward_body += f'''
                @out(i0, i1, i2, i3) = @expand_op(init_{op}, @out_type);
                for (int p = k2; p < k2_; ++p)
                    for (int q = k3; q < k3_; ++q)
                        @out(i0, i1, i2, i3) = @expand_op({op}, @out_type, @out(i0, i1, i2, i3), @out_type, @in0(i0, i1, p, q), @in0_type);
                '''
        else:
            forward_body += f'''
                auto out_value = @expand_op(init_{op}, @out_type);
                int64 out_index = (int64)k2 * in0_shape3 + k3;
                for (int p = k2; p < k2_; ++p)
                    for (int q = k3; q < k3_; ++q) {{
                        const auto v = @in0(i0, i1, p, q);
                        // Equal maxima keep the first index. Each NaN replaces the winner.
                        if (v > out_value || v != v) {{
                            out_value = v;
                            out_index = (int64)p * in0_shape3 + q;
                        }}
                    }}
                @out(i0, i1, i2, i3) = out_value;
                @out1(i0, i1, i2, i3) = out_index;
                '''
        backward_body = f'''
                int k3 = i3*{stride[1]}-{padding[1]};
                int k2 = i2*{stride[0]}-{padding[0]};
                int k3_ = min(k3 + {kernel_size[1]}, in0_shape3);
                int k2_ = min(k2 + {kernel_size[0]}, in0_shape2);
                k3 = max(0, k3);
                k2 = max(0, k2);
                int bo=1;
                for (int p = k2; p < k2_ && bo; ++p)
                    for (int q = k3; q < k3_ && bo; ++q) {{
                        if (@pout(i0,i1,i2,i3) == @in0(i0,i1,p,q)) {{
                            atomicAdd(&@out(i0,i1,p,q), @dout(i0,i1,i2,i3)),
                            bo=0;
                        }}
                    }}
            '''
        if return_indices:
            backward_body = '''
                const int64 idx = @pout1(i0,i1,i2,i3);
                atomicAdd((&@out(i0,i1,0,0) + idx), @dout(i0,i1,i2,i3));
            '''
            # int64 like torch's return_indices, and the encoding
            # below is computed in int64 too: it is a *flat* offset
            # into one (n, c) plane, so `p * W + q` leaves int32 as
            # soon as a plane has 2**31 elements -- which is where
            # the index would matter most.
            return_shapes = [[N,C,h,w]] * 2
            return_dtypes = [x.dtype, 'int64']
        else:
            return_shapes = [N,C,h,w]
            return_dtypes = x.dtype
        out = jt.code(return_shapes, return_dtypes, [x],
            **pool2d_cuda_options(forward_body, backward_body),
            data={"higher_order_zero": 1},
            cpu_header='',
            cpu_src=f'''
                    using namespace std;
                    for (int i0=0; i0<out_shape0; i0++)
                    for (int i1=0; i1<out_shape1; i1++)
                    for (int i2=0; i2<out_shape2; i2++)
                    for (int i3=0; i3<out_shape3; i3++)
                        {{ {forward_body} }}
                ''',
            cpu_grad_src = [f'''
                    using namespace std;
                    std::memset(out_p, 0, out->size);
                    #define atomicAdd(a,b) (*a) += b

                    for (int i0=0; i0<pout_shape0; i0++)
                    for (int i1=0; i1<pout_shape1; i1++)
                    for (int i2=0; i2<pout_shape2; i2++)\x20
                    for (int i3=0; i3<pout_shape3; i3++)
                        {{ {backward_body} }}
                '''])
        return out
    else:
        # TODO: backward
        xx = x.reindex([N,C,h,w,kernel_size[0],kernel_size[1]], [
            "i0", # Nid
            "i1", # Cid
            f"i2*{stride[0]}-{padding[0]}+i4", # Hid
            f"i3*{stride[1]}-{padding[1]}+i5", # Wid
        ])
        return xx.reduce(op, [4,5])
