"""Functional embedding implementations exposed through :mod:`jittor.nn`."""

from functools import lru_cache

import jittor as jt

from ..._runtime.dispatch import backend_op, register_kernel, select_kernel, try_dispatch

_BACKEND_EMBEDDING = backend_op("embedding")


def _embedding_renorm_indices(input):
    return input.reshape((-1,)).unique()


def _embedding_renorm_indices_acl(input):
    return input.reshape((-1,))


register_kernel("nn.embedding_renorm_indices", "*", _embedding_renorm_indices)
register_kernel("nn.embedding_renorm_indices", "acl", _embedding_renorm_indices_acl)


def _renorm_rows(weight, indices, max_norm, norm_type):
    with jt.no_grad():
        rows = weight[indices]
        p = float(norm_type)
        if p == float("inf"):
            norm = rows.abs().reduce("maximum", [-1], keepdims=True)
        elif p == float("-inf"):
            norm = rows.abs().reduce("minimum", [-1], keepdims=True)
        elif p == 0.0:
            norm = (rows != 0).cast(rows.dtype).sum(dim=-1, keepdims=True)
        else:
            norm = (rows.abs() ** p).sum(dim=-1, keepdims=True) ** (1.0 / p)
        scale = jt.ternary(
            norm > max_norm,
            max_norm / jt.maximum(norm, 1e-7),
            jt.ones_like(norm),
        )
        was_trainable = not weight.is_stop_grad()
        weight[indices] = (rows * scale).stop_grad()
        if was_trainable and weight.is_stop_grad():
            weight.start_grad()
        elif not was_trainable and not weight.is_stop_grad():
            weight.stop_grad()


def embedding(
    input,
    weight,
    padding_idx=None,
    max_norm=None,
    norm_type=2.0,
    scale_grad_by_freq=False,
    sparse=False,
):
    result = try_dispatch(
        "nn.embedding",
        input,
        weight,
        padding_idx,
        max_norm,
        norm_type,
        scale_grad_by_freq,
        sparse,
    )
    if result is not None:
        return result
    pad_i = None
    if padding_idx is not None:
        pad_i = int(padding_idx)
        if pad_i < 0:
            pad_i += int(weight.shape[0])
    if (not scale_grad_by_freq and not sparse
            and isinstance(input, jt.Var) and isinstance(weight, jt.Var)
            and weight.ndim == 2):
        has_mn = max_norm is not None
        res = _BACKEND_EMBEDDING(
            weight,
            input,
            -1 if pad_i is None else pad_i,
            has_mn,
            float(max_norm) if has_mn else 0.0,
            float(norm_type),
        )
        if res is not None:
            return res
    checked_input = input
    if isinstance(input, jt.Var) and isinstance(weight, jt.Var) and weight.ndim == 2:
        num_emb = int(weight.shape[0])
        emb_dim = int(weight.shape[1])
        if emb_dim == 0:
            if int(input.numel()) > 0:
                with jt.no_grad():
                    flat_i = input.reshape((-1,))
                    mn = int(flat_i.min().item())
                    mx = int(flat_i.max().item())
                if mn < 0 or mx >= num_emb:
                    raise RuntimeError(
                        f"index out of bounds for dimension 0 with size {num_emb} (got min={mn}, max={mx})"
                    )
        else:
            # Embedding indices must be in [0, V) across both fast CUDA and fallback paths.
            # Generic weight[input] wraps negative indices; remap < 0 -> V so bounds checks
            # reject negative indices on both CPU and CUDA without adding a host sync.
            with jt.no_grad():
                idx_dt = "int64" if (str(input.dtype) != "int32" or num_emb > 2147483647) else "int32"
                in_i = input if str(input.dtype) == idx_dt else input.cast(idx_dt)
                checked_input = jt.ternary(in_i < 0, (in_i * 0) + num_emb, in_i)
    if max_norm is not None and (not isinstance(weight, jt.Var) or weight.ndim < 2 or int(weight.shape[1]) > 0):
        with jt.no_grad():
            indices = select_kernel("nn.embedding_renorm_indices", checked_input)(checked_input)
            _renorm_rows(weight, indices, max_norm, norm_type)
    result = weight[checked_input]
    if pad_i is not None:
        keep = (checked_input != pad_i).unsqueeze(-1)
        # Padding rows retain their stored values without contributing weight gradients.
        result = jt.ternary(keep, result, result.detach())
    if scale_grad_by_freq and not jt.flags.no_grad and not weight.is_stop_grad():
        flat_idx = checked_input.reshape((-1,)).int32()
        if int(flat_idx.shape[0]) > 0:
            num_emb = int(weight.shape[0])
            ones = jt.ones((int(flat_idx.shape[0]),), dtype="float32").stop_grad()
            freq = ones.reindex_reduce("add", [num_emb], ["@e0(i0)"], extras=[flat_idx])
            inv_freq = (1.0 / jt.maximum(freq[flat_idx], 1.0)).reshape(
                tuple(input.shape) + (1,)
            ).cast(result.dtype).stop_grad()
            # Keep exact forward values while scaling each occurrence's backward gradient by 1/freq.
            result_det = result.detach()
            result = result_det + (result - result_det) * inv_freq
    return result


@lru_cache(maxsize=64)
def _bag_kernel(fixed, mode, weighted, scale_freq):
    """One block per bag, with the same reduction and derivative on CPU.

    Inputs are weight, indices, optional offsets, optional sample weights
    and optional row frequencies. No expanded embedding or bag IDs are saved.
    """
    sample = 2 if fixed else 3
    freq = sample + int(weighted)
    bounds = """
        const int64_t lo = b * in1_shape1, hi = lo + in1_shape1;
    """ if fixed else """
        const int64_t start = in2_p[b];
        const int64_t end = b + 1 < in2_shape0 ? in2_p[b + 1] : in1_shape0;
        const int64_t lo = start < 0 ? 0 : start;
        const int64_t hi = end > in1_shape0 ? in1_shape0 : end;
    """
    row = """
        const int64_t r = in1_p[i];
        if (r < 0 || r >= in0_shape0 || r == pad) continue;
    """
    scale = f" * Acc(in{sample}_p[i])" if weighted else ""
    # Strict comparison keeps the first winner. A separate count distinguishes
    # an empty bag from a bag whose maximum is negative (including -inf).
    reduce = "if (!count || value > acc) acc = value;" if mode == "max" else "acc += value;"
    finish = "if (count) acc /= count;" if mode == "mean" else ""
    forward = f"""
        Acc acc = 0;
        int64_t count = 0;
        for (int64_t i = lo; i < hi; ++i) {{
            {row}
            const Acc value = Acc(in0_p[r * width + j]){scale};
            {reduce}
            ++count;
        }}
        {finish}
        out0_p[b * width + j] = out0_type(acc);
    """
    normalize = ""
    winner = ""
    if mode == "mean":
        normalize = f"""
            int64_t count = 0;
            for (int64_t i = lo; i < hi; ++i) {{
                {row}
                ++count;
            }}
            if (count) grad /= count;
        """
    elif mode == "max":
        # Reuse the forward result instead of allocating a second [B,D] tensor.
        winner = """
            const Acc value = Acc(in0_p[r * width + j]);
            const Acc best = Acc(@pout(b, j));
            if (value != best && !(value != value && best != best)) continue;
        """
    divisor = f" / Acc(in{freq}_p[r])" if scale_freq else ""
    backward = f"""
        Acc grad = Acc(@dout(b, j));
        {normalize}
        for (int64_t i = lo; i < hi; ++i) {{
            {row}
            {winner}
            const Acc update = grad{scale}{divisor};
            auto* dest = out0_p + r * width + j;
            ADD_GRAD
            {"break;" if mode == "max" else ""}
        }}
    """
    sample_grad = f"""
        {row}
        Acc dot = 0;
        for (int64_t j = 0; j < width; ++j)
            dot += Acc(@dout(b, j)) * Acc(in0_p[r * width + j]);
        out0_p[i] = out0_type(dot);
    """

    def source(body, cuda, grad=False, samples=False):
        bags = "dout_shape0" if grad else "out0_shape0"
        axis, start, end = ("i", "lo", "hi") if samples else ("j", "0", "width")
        common = f"""
            using Acc = std::conditional<sizeof(in0_type) == 8, double, float>::type;
            const int64_t width = in0_shape1;
            {bounds}
        """
        if not cuda:
            zero = "if (out0->size) memset(out0_p, 0, out0->size);" if grad else ""
            return f"""
                const int64_t pad = (int64_t)padding;
                {zero}
                for (int64_t b = 0; b < {bags}; ++b) {{
                    {common}
                    for (int64_t {axis} = {start}; {axis} < {end}; ++{axis}) {{
                        {body.replace("ADD_GRAD", "*dest = out0_type(Acc(*dest) + update);")}
                    }}
                }}
            """
        zero = "if (out0->size) CHECK(cudaMemsetAsync(out0_p, 0, out0->size) == cudaSuccess);" if grad else ""
        return f"""
            __global__ static void embedding_bag_kernel(@ARGS_DEF, int64_t pad) {{
                @PRECALC
                const int64_t b = blockIdx.x;
                {common}
                for (int64_t {axis} = {start} + threadIdx.x; {axis} < {end}; {axis} += blockDim.x) {{
                    {body.replace("ADD_GRAD", "atomicAdd(dest, out0_type(update));")}
                }}
            }}
            const int64_t pad = (int64_t)padding;
            {zero}
            if ({bags}) embedding_bag_kernel<<<{bags}, 128>>>(@ARGS, pad);
        """

    def grads(cuda):
        result = [source(backward, cuda, grad=True)]
        if weighted:
            result.extend([""] * (sample - 1))
            result.append(source(sample_grad, cuda, grad=True, samples=True))
        return result

    return jt.compile_code(
        cpu_src=source(forward, False), cpu_grad_src=grads(False),
        cuda_src=source(forward, True), cuda_grad_src=grads(True),
        scalar_names=("padding",),
    )


def embedding_bag(
    input,
    weight,
    offsets=None,
    mode="mean",
    per_sample_weights=None,
    *,
    include_last_offset=False,
    padding_idx=None,
    max_norm=None,
    norm_type=2.0,
    scale_grad_by_freq=False,
    sparse=False,
):
    if mode not in ("sum", "mean", "max"):
        raise jt.JittorValueError(f"embedding_bag: unsupported mode {mode!r}; expected one of 'sum', 'mean', 'max'")
    input = input if isinstance(input, jt.Var) else jt.array(input)
    fixed = input.ndim == 2
    inputs = [weight, input]
    if input.ndim == 1:
        if offsets is None:
            raise jt.JittorValueError("embedding_bag: offsets has to be provided when input is 1-D")
        offsets = offsets if isinstance(offsets, jt.Var) else jt.array(offsets)
        if offsets.ndim != 1:
            raise jt.JittorShapeError("embedding_bag: offsets must be 1-D")
        bags = max(0, offsets.shape[0] - int(include_last_offset))
        inputs.append(offsets)
    elif fixed:
        if offsets is not None:
            raise jt.JittorValueError("embedding_bag: offsets must be None for 2-D input")
        bags = input.shape[0]
    else:
        raise jt.JittorShapeError(
            f"embedding_bag: input must be 1-D or 2-D, got shape {list(input.shape)}"
        )
    if weight.ndim != 2:
        raise jt.JittorShapeError("embedding_bag: weight must be 2-D")
    padding = -1
    if padding_idx is not None:
        padding = int(padding_idx)
        if padding < 0:
            padding += weight.shape[0]
        if not 0 <= padding < weight.shape[0]:
            raise jt.JittorValueError("embedding_bag: padding_idx out of range")
    weighted = per_sample_weights is not None
    if weighted:
        if mode != "sum":
            raise jt.JittorValueError("embedding_bag: per_sample_weights requires mode='sum'")
        if not isinstance(per_sample_weights, jt.Var):
            per_sample_weights = jt.array(per_sample_weights)
        if per_sample_weights.shape != input.shape:
            raise jt.JittorShapeError("embedding_bag: per_sample_weights must match input shape")
        inputs.append(per_sample_weights)
    if mode == "max" and (scale_grad_by_freq or sparse):
        raise jt.JittorValueError("embedding_bag: max mode does not support scale_grad_by_freq or sparse")
    if max_norm is not None and input.numel():
        # Repeated indices write identical renormalized rows. Avoid unique's
        # data-dependent output shape and the associated host synchronization.
        _renorm_rows(weight, input.reshape((-1,)), max_norm, norm_type)
    scale_freq = scale_grad_by_freq and not jt.flags.no_grad and not weight.is_stop_grad()
    if scale_freq:
        flat = input.reshape((-1,))
        ones = jt.ones(flat.shape, dtype="int32")
        inputs.append(ones.reindex_reduce("add", [weight.shape[0]], ["@e0(i0)"], extras=[flat]))
    kernel = _bag_kernel(fixed, mode, weighted, scale_freq)
    return kernel([bags, weight.shape[1]], weight.dtype, inputs, scalars=(padding,))


__all__ = ["embedding", "embedding_bag"]
