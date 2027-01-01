"""Stateful embedding modules exposed through :mod:`jittor.nn`."""

from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import jittor as jt


class _EmbeddingBase(jt.Module):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        padding_idx=None,
        dtype="float32",
        max_norm=None,
        norm_type=2.0,
        scale_grad_by_freq=False,
        sparse=False,
        _weight=None,
        _freeze=False,
        device=None,
    ):
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        if padding_idx is not None:
            if padding_idx < 0:
                padding_idx += num_embeddings
            if padding_idx < 0 or padding_idx >= num_embeddings:
                raise AssertionError("padding_idx must be within num_embeddings")
        self.padding_idx = padding_idx
        self.max_norm = max_norm
        self.norm_type = norm_type
        self.scale_grad_by_freq = scale_grad_by_freq
        self.sparse = sparse
        if dtype is None:
            dtype = "float32"
        elif not isinstance(dtype, str):
            dtype = _jittor_dtype_name(dtype).replace("torch.", "") or "float32"
        if _weight is not None:
            self.weight = _weight if isinstance(_weight, jt.Var) else jt.array(_weight)
        else:
            self.weight = jt.init.gauss([self.num_embeddings, self.embedding_dim], dtype)
            if padding_idx is not None:
                with jt.no_grad():
                    self.weight[padding_idx] = 0
        if _freeze:
            self.weight = self.weight.stop_grad()
        elif _weight is not None:
            self.weight.start_grad()

    def reset_parameters(self):
        with jt.no_grad():
            weight = jt.init.gauss([self.num_embeddings, self.embedding_dim], self.weight.dtype)
            if self.padding_idx is not None:
                weight[self.padding_idx] = 0
            # Resetting must preserve the existing parameter dtype.
            self.weight.update(weight.cast(self.weight.dtype))


class Embedding(_EmbeddingBase):
    def execute(self, x):
        dispatch = getattr(self.weight, "_jt_op_dispatch", None) or getattr(x, "_jt_op_dispatch", None)
        if dispatch is not None:
            return dispatch(
                "embedding", self.weight, x, self.padding_idx, self.max_norm,
                self.norm_type, self.scale_grad_by_freq, self.sparse,
            )
        return jt.nn.embedding(
            x,
            self.weight,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )

    @classmethod
    def from_pretrained(
        cls,
        embeddings,
        freeze=True,
        padding_idx=None,
        max_norm=None,
        norm_type=2.0,
        scale_grad_by_freq=False,
        sparse=False,
    ):
        assert embeddings.ndim == 2, "Embeddings parameter is expected to be 2-dimensional"
        rows, cols = embeddings.shape
        weight = embeddings.clone() if isinstance(embeddings, jt.Var) else jt.array(embeddings)
        return cls(
            num_embeddings=rows,
            embedding_dim=cols,
            _weight=weight,
            _freeze=freeze,
            padding_idx=padding_idx,
            max_norm=max_norm,
            norm_type=norm_type,
            scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse,
            dtype=weight.dtype,
        )


class EmbeddingBag(_EmbeddingBase):
    def __init__(
        self, num_embeddings, embedding_dim, max_norm=None, norm_type=2.0,
        scale_grad_by_freq=False, mode="mean", sparse=False, _weight=None,
        include_last_offset=False, padding_idx=None, device=None, dtype=None,
    ):
        # Older native calls supplied (mode, dtype) immediately after the sizes.
        if isinstance(max_norm, str):
            mode, max_norm = max_norm, None
            if isinstance(norm_type, str) or callable(norm_type):
                dtype, norm_type = norm_type, 2.0
        if _weight is not None:
            if tuple(_weight.shape) != (num_embeddings, embedding_dim):
                raise AssertionError("Shape of weight does not match num_embeddings and embedding_dim")
            _weight = _weight.detach()
        super().__init__(
            num_embeddings, embedding_dim, padding_idx=padding_idx, dtype=dtype,
            max_norm=max_norm, norm_type=norm_type, scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse, _weight=_weight, device=device,
        )
        self.mode = mode
        self.include_last_offset = include_last_offset

    def execute(self, input, offsets=None, per_sample_weights=None):
        return jt.nn.embedding_bag(
            input,
            self.weight,
            offsets,
            self.mode,
            per_sample_weights,
            include_last_offset=self.include_last_offset,
            padding_idx=self.padding_idx,
            max_norm=self.max_norm,
            norm_type=self.norm_type,
            scale_grad_by_freq=self.scale_grad_by_freq,
            sparse=self.sparse,
        )


__all__ = ["Embedding", "EmbeddingBag"]
