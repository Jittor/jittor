"""Functional embedding implementations exposed through :mod:`jittor.nn`."""

import jittor as jt

from ..._runtime.dispatch import backend_op, register_kernel, select_kernel, try_dispatch

_BACKEND_EMBEDDING = backend_op("embedding")


def _embedding_renorm_indices(input):
    return input.reshape((-1,)).unique()


def _embedding_renorm_indices_acl(input):
    return input.reshape((-1,))


register_kernel("nn.embedding_renorm_indices", "*", _embedding_renorm_indices)
register_kernel("nn.embedding_renorm_indices", "acl", _embedding_renorm_indices_acl)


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
    if (
        not scale_grad_by_freq
        and not sparse
        and max_norm is None
        and isinstance(input, jt.Var)
        and isinstance(weight, jt.Var)
        and weight.ndim == 2
    ):
        res = _BACKEND_EMBEDDING(
            weight, input, -1 if pad_i is None else pad_i, False, 0.0, float(norm_type)
        )
        if res is not None:
            return res
    if max_norm is not None:
        with jt.no_grad():
            indices = select_kernel("nn.embedding_renorm_indices", input)(input)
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
    result = weight[input]
    if pad_i is not None:
        keep = (input != pad_i).unsqueeze(-1)
        # Padding rows retain their stored values without contributing weight gradients.
        result = jt.ternary(keep, result, result.detach())
    if scale_grad_by_freq and not jt.flags.no_grad and not weight.is_stop_grad():
        flat_idx = input.reshape((-1,)).int32()
        if int(flat_idx.shape[0]) > 0:
            num_emb = int(weight.shape[0])
            ones = jt.ones((int(flat_idx.shape[0]),), dtype="float32").stop_grad()
            freq = ones.reindex_reduce("add", [num_emb], ["@e0(i0)"], extras=[flat_idx])
            inv_freq = (
                (1.0 / jt.maximum(freq[flat_idx], 1.0))
                .reshape(tuple(input.shape) + (1,))
                .cast(result.dtype)
                .stop_grad()
            )
            # Keep exact forward values while scaling each occurrence's backward gradient by 1/freq.
            result_det = result.detach()
            result = result_det + (result - result_det) * inv_freq
    return result


def embedding_bag(
    input,
    weight,
    offsets=None,
    mode="mean",
    per_sample_weights=None,
):
    if mode not in ("sum", "mean", "max"):
        raise jt.JittorValueError(
            f"embedding_bag: unsupported mode {mode!r}; expected one of 'sum', 'mean', 'max'"
        )
    input = input if isinstance(input, jt.Var) else jt.array(input)
    if input.ndim == 1:
        if offsets is None:
            raise jt.JittorValueError("embedding_bag: offsets has to be provided when input is 1-D")
        offsets = offsets if isinstance(offsets, jt.Var) else jt.array(offsets)
        ends = jt.concat(
            [offsets[1:], jt.array([input.shape[0]]).cast(offsets.dtype)],
            dim=0,
        )
        bags = []
        sample_weights = None
        if per_sample_weights is not None and mode == "sum":
            sample_weights = (
                per_sample_weights
                if isinstance(per_sample_weights, jt.Var)
                else jt.array(per_sample_weights)
            )
        for index in range(offsets.shape[0]):
            start = int(offsets[index].item())
            end = int(ends[index].item())
            values = weight[input[start:end]]
            if sample_weights is not None and mode == "sum":
                values = values * sample_weights[start:end].reshape((-1, 1))
            if start == end:
                bag = values.sum(dim=0)
            elif mode == "max":
                win = jt.argmax(values, dim=0)
                win_idx = win[0] if isinstance(win, tuple) else win
                bag = values.gather(0, win_idx.unsqueeze(0)).squeeze(0)
            elif mode == "mean":
                bag = values.mean(dim=0)
            else:
                bag = values.sum(dim=0)
            bags.append(bag.reshape((1, -1)))
        return jt.concat(bags, dim=0)

    if input.ndim != 2:
        raise jt.JittorShapeError(
            f"embedding_bag: input must be 1-D or 2-D, got shape {list(input.shape)}"
        )
    values = weight[input]
    if per_sample_weights is not None and mode == "sum":
        sample_weights = (
            per_sample_weights
            if isinstance(per_sample_weights, jt.Var)
            else jt.array(per_sample_weights)
        )
        values = values * sample_weights.reshape(sample_weights.shape + (1,))
    if mode == "max":
        win = jt.argmax(values, dim=1)
        win_idx = win[0] if isinstance(win, tuple) else win
        return values.gather(1, win_idx.unsqueeze(1)).squeeze(1)
    if mode == "mean":
        return values.mean(dim=1)
    return values.sum(dim=1)


__all__ = ["embedding", "embedding_bag"]
