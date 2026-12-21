"""Composite convolutions for placements that permit graph lowering."""


def conv2d(x, weight, bias, stride, padding, dilation, groups, out_height, out_width):
    import jittor as jt
    from ._amp import bias_for_compute_dtype
    out_channels = weight.shape[0]
    Kh, Kw = weight.shape[-2:]
    if groups == 1:
        N,C,H,W = x.shape
        oh, ow = out_height, out_width
        # `keep_reduce` alone: the reduce below keeps the input's dtype, but it
        # still takes the float32 intermediate that `ReduceOp` inserts for a
        # half input. `reduce16_no_fp32_acc` sat here too and switched that
        # intermediate off, so this fallback summed C*Kh*Kw float16 products in
        # float16 -- 4608 terms for a plain 3x3 conv with 512 input channels --
        # while cuDNN and the cuBLAS relays for the same convolution accumulate
        # in float32 (`cublas_compute_type.h`, `float32_precision.h`). See
        # `nn/functional/matrix.py::_contraction_scope`, which is the same bit
        # for the same reason.
        with jt.flag_scope(amp_reg=jt.flags.amp_reg | jt.amp_flags.keep_reduce):
            xx = x.reindex([N,out_channels,C,oh,ow,Kh,Kw], [
                    'i0', # Nid
                    'i2', # Cid
                    f'i3*{stride[0]}-{padding[0]}+i5*{dilation[0]}', # Hid+Khid
                    f'i4*{stride[1]}-{padding[1]}+i6*{dilation[1]}', # Wid+KWid
                ])
            ww = weight.broadcast(xx.shape, [0,3,4])
            yy = xx*ww
            y = yy.sum([2,5,6]) # Kc, Kh, Kw
        if bias is not None:
            b = bias_for_compute_dtype(y, bias).broadcast(y.shape, [0,2,3])
            y = y + b
        return y
    else:
        N,C,H,W = x.shape
        G = groups
        CpG = C // G # channels per group
        oc = out_channels
        oh, ow = out_height, out_width
        xx = x.reindex([N,G,oc//G,CpG,oh,ow,Kh,Kw], [
                'i0', # Nid
                f'i1*{CpG}+i3', # Gid
                f'i4*{stride[0]}-{padding[0]}+i6*{dilation[0]}', # Hid+Khid
                f'i5*{stride[1]}-{padding[1]}+i7*{dilation[1]}', # Wid+KWid
            ])
        # w: [oc, CpG, Kh, Kw]
        ww = weight.reindex([N, G, oc//G, CpG, oh, ow, Kh, Kw], [
                f'i1*{oc//G}+i2',
                'i3',
                'i6',
                'i7'
            ])
        # Both operands, and both keys: the module set {"G": G, "C": C} on xx
        # and ww, this one set {"G": G} on xx alone, so the same layer produced
        # two different fused-op keys depending on how it was called.
        ww.compile_options = xx.compile_options = {"G":G,"C":C}
        yy = xx*ww
        y = yy.reindex_reduce('add', [N, oc, oh, ow], [
                'i0',
                f'i1*{oc//G}+i2',
                'i4',
                'i5'
            ])
        if bias is not None:
            b = bias_for_compute_dtype(y, bias).broadcast(y.shape, [0,2,3])
            y = y + b
        return y


def conv3d(x, weight, stride, padding, dilation, groups):
    import jittor as jt
    out_channels = weight.shape[0]
    if groups == 1:
        N,C,D,H,W = x.shape
        Kd, Kh, Kw = weight.shape[-3:]
        od = (D+padding[0]*2-Kd*dilation[0]+dilation[0]-1)//stride[0]+1
        oh = (H+padding[1]*2-Kh*dilation[1]+dilation[1]-1)//stride[1]+1
        ow = (W+padding[2]*2-Kw*dilation[2]+dilation[2]-1)//stride[2]+1
        # The same register scope conv2d uses, for the same reasons: without
        # `keep_reduce` the reduction widens the fp16 product back to float32
        # under `amp_prefer16`, so this generic path ignored the register the
        # cuDNN path honours -- and `reduce16_no_fp32_acc` is not the answer to
        # that, because it also switches off the float32 accumulator. See the
        # conv2d scope above and `nn/functional/matrix.py::_contraction_scope`.
        with jt.flag_scope(amp_reg=jt.flags.amp_reg | jt.amp_flags.keep_reduce):
            xx = x.reindex([N,out_channels,C,od,oh,ow,Kd,Kh,Kw], [
                    'i0', # Nid
                    'i2', # Cid
                    f'i3*{stride[0]}-{padding[0]}+i6*{dilation[0]}', # Hid+Khid
                    f'i4*{stride[1]}-{padding[1]}+i7*{dilation[1]}', # Wid+KWid
                    f'i5*{stride[2]}-{padding[2]}+i8*{dilation[2]}', # Did+KDid
                ])
            ww = weight.broadcast(xx.shape, [0,3,4,5])
            yy = xx*ww
            y = yy.sum([2,6,7,8]) # Kc, Kh, Kw,Kd
    else:
        N,C,D,H,W = x.shape
        Kd, Kh, Kw = weight.shape[-3:]
        G = groups
        CpG = C // G # channels per group
        oc = out_channels
        od = (D+padding[0]*2-Kd*dilation[0]+dilation[0]-1)//stride[0]+1
        oh = (H+padding[1]*2-Kh*dilation[1]+dilation[1]-1)//stride[1]+1
        ow = (W+padding[2]*2-Kw*dilation[2]+dilation[2]-1)//stride[2]+1
        xx = x.reindex([N,G,oc//G,CpG,od,oh,ow,Kd,Kh,Kw], [
                'i0', # Nid
                f'i1*{CpG}+i3', # Gid
                f'i4*{stride[0]}-{padding[0]}+i7*{dilation[0]}', # Hid+Khid
                f'i5*{stride[1]}-{padding[1]}+i8*{dilation[1]}', # Wid+KWid
                f'i6*{stride[2]}-{padding[2]}+i9*{dilation[2]}', # Did+KDid
            ])
        xx.compile_options = {"G":G}
        # w: [oc, CpG, Kd, Kh, Kw]; the broadcast shape must match xx's axis
        # order [N,G,oc//G,CpG,od,oh,ow,Kd,Kh,Kw], so i7/i8/i9 are Kd/Kh/Kw.
        ww = weight.reindex([N, G, oc//G, CpG, od, oh, ow, Kd, Kh, Kw], [
                f'i1*{oc//G}+i2',
                'i3',
                'i7',
                'i8',
                'i9'
            ])
        yy = xx*ww
        y = yy.reindex_reduce('add', [N, oc, od, oh, ow], [
                'i0',
                f'i1*{oc//G}+i2',
                'i4',
                'i5',
                'i6'
            ])
    return y


def conv_transpose2d(x, weight, bias, stride, padding, dilation, groups, out_shape):
    import jittor as jt
    from ._amp import bias_for_compute_dtype
    N, C, H, W = x.shape
    i, o, h, w = weight.shape
    stride_h, stride_w = stride
    padding_h, padding_w = padding
    dilation_h, dilation_w = dilation
    if groups == 1:
        shape = (N, i, o, H, W, h, w)
        # Match the other native contractions: internal multiply/reduce
        # obeys the contraction AMP policy, not public scalar arithmetic.
        with jt.flag_scope(amp_reg=jt.flags.amp_reg | jt.amp_flags.keep_reduce):
            xx = x.broadcast(shape, (2, 5, 6)) # i,h,w
            ww = weight.broadcast(shape, (0, 3, 4)) # N,H,W
            y = (ww*xx).reindex_reduce("add", out_shape, [
                'i0', # N
                'i2', # o
                f'i3*{stride_h}-{padding_h}+i5*{dilation_h}', # Hid+Khid
                f'i4*{stride_w}-{padding_w}+i6*{dilation_w}', # Wid+KWid
            ])
        if isinstance(bias, jt.Var):
            b = bias_for_compute_dtype(y, bias).broadcast(y.shape, [0,2,3])
            y = y + b
        else:
            assert not bias, "Bias should be none or jittor var"
        return y
    else:
        G = groups
        oc = o * G
        CpG = C // G
        shape = [N,G,oc//G,CpG,H,W,h,w]
        # Match the other native contractions: internal multiply/reduce
        # obeys the contraction AMP policy, not public scalar arithmetic.
        with jt.flag_scope(amp_reg=jt.flags.amp_reg | jt.amp_flags.keep_reduce):
            xx = x.reindex(shape, [
                'i0',
                f'i1*{CpG}+i3',
                'i4',
                'i5'
            ])
            ww = weight.reindex(shape, [
                f'i1*{CpG}+i3',
                'i2',
                'i6',
                'i7'
            ])
            ww.compile_options = xx.compile_options = {"G":G,"C":C}
            y = (ww*xx).reindex_reduce("add", out_shape, [
                'i0', # Nid
                f'i1*{o}+i2', # output channel
                f'i4*{stride[0]}-{padding[0]}+i6*{dilation[0]}', # Hid+Khid
                f'i5*{stride[1]}-{padding[1]}+i7*{dilation[1]}', # Wid+KWid
            ])
        if bias is not None:
            b = bias_for_compute_dtype(y, bias).broadcast(y.shape, [0,2,3])
            y = y + b
        return y


def conv_transpose3d(x, weight, stride, padding, dilation, out_shape, groups=1):
    import jittor as jt
    N, C, D, H, W = x.shape
    i, o, d, h, w = weight.shape
    stride_d, stride_h, stride_w = stride
    padding_d, padding_h, padding_w = padding
    dilation_d, dilation_h, dilation_w = dilation
    if groups == 1:
        shape = (N, i, o, D, H, W, d, h, w)
        xx = x.broadcast(shape, (2, 6, 7, 8)) # i,h,w
        ww = weight.broadcast(shape, (0, 3, 4, 5)) # N,H,W
        y = (ww*xx).reindex_reduce("add", out_shape, [
            'i0', # N
            'i2', # o
            f'i3*{stride_d}-{padding_d}+i6*{dilation_d}', # Did+Kdid
            f'i4*{stride_h}-{padding_h}+i7*{dilation_h}', # Hid+Khid
            f'i5*{stride_w}-{padding_w}+i8*{dilation_w}', # Wid+KWid
        ])
    else:
        G = groups
        i_per_g = i // G
        shape = (N, G, i_per_g, o, D, H, W, d, h, w)
        with jt.flag_scope(amp_reg=jt.flags.amp_reg | jt.amp_flags.keep_reduce):
            xx = x.reindex(shape, [
                'i0',
                f'i1*{i_per_g}+i2',
                'i4',
                'i5',
                'i6',
            ])
            ww = weight.reindex(shape, [
                f'i1*{i_per_g}+i2',
                'i3',
                'i7',
                'i8',
                'i9',
            ])
            y = (ww*xx).reindex_reduce("add", out_shape, [
                'i0',
                f'i1*{o}+i3',
                f'i4*{stride_d}-{padding_d}+i7*{dilation_d}',
                f'i5*{stride_h}-{padding_h}+i8*{dilation_h}',
                f'i6*{stride_w}-{padding_w}+i9*{dilation_w}',
            ])
    return y
