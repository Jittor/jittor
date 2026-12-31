"""Placement policy shared by forward and transposed convolutions."""


def allow_composite(op, x, weight, bias, stride, padding, dilation, groups, output_padding=None):
    from jittor._runtime import dispatch

    # Use operand placement: an explicit CPU tensor in a ROCm process still
    # uses CPU dispatch. A provider may decline when it queries the SDK plan.
    ctx = dispatch.dispatch_context(x, weight, bias)
    if ctx.backend == "rocm":
        extra = "" if output_padding is None else f", output_padding={output_padding}"
        raise NotImplementedError(
            f"{op}: no ROCm convolution kernel for input={tuple(x.shape)}, "
            f"weight={tuple(weight.shape)}, dtypes={ctx.dtypes}, stride={stride}, "
            f"padding={padding}, dilation={dilation}, groups={groups}{extra} "
            f"on rocm:{ctx.device_id}"
        )


def check_volume_bias(op, x, weight, bias, channels):
    # The 3-D library ABI computes the unbiased result. Validate the separate
    # affine operand before a provider can admit just the first two operands.
    if bias is None:
        return
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    from jittor._runtime import dispatch
    if not isinstance(bias, jt.Var) or tuple(bias.shape) != (channels,):
        raise jt.JittorShapeError(f"{op} expects a bias of shape ({channels},)")
    ctx = dispatch.dispatch_context(x, weight, bias)
    if ctx.backend != 'rocm':
        return
    dtype = dtype_name(bias.dtype)
    if dtype in ('float16', 'bfloat16', 'float32'):
        return
    if dtype == 'float64':
        from jittor._runtime.backend_libraries import get_library
        if get_library('hipblas').rocm_volume_has_fp64(ctx.device_id):
            return
    raise NotImplementedError(f"{op}: unsupported bias dtype {dtype} on rocm:{ctx.device_id}, "
                              f"input={tuple(x.shape)}, weight={tuple(weight.shape)}")


def empty_channel_conv(x, weight, bias, shape, groups, *, transposed=False):
    """Handle zero channels before dispatching a convolution to a provider."""
    if weight.shape[0] == 0:
        raise RuntimeError(
            f"Given groups={groups}, expected weight to be at least {groups} at dimension 0, "
            f"but got weight of size {list(weight.shape)} instead"
        )
    if transposed:
        from jittor._runtime.dispatch import dispatch_context
        # PyTorch CUDA permits zero output channels with nonzero input channels.
        if dispatch_context(x, weight).backend != "cuda":
            expected = "2D or 4D" if weight.ndim == 4 else "5D"
            raise RuntimeError(f"non-empty {expected} weight tensor expected, but got: {list(weight.shape)}")
        x = x[:, :0]
    channels = 0 if transposed else weight.shape[0]
    if bias is not None and tuple(bias.shape) != (channels,):
        raise RuntimeError(f"Expected bias of size {channels}, got {list(bias.shape)}")
    # Preserve the three gradient edges without ever broadcasting the bias
    # to the nominal output channel count.
    y = x.reshape(shape) + weight.reshape(shape)
    if bias is not None:
        y = y + bias[:0].reshape(shape)
    return y
