"""Linear transformation layers and functionals."""

import math

import jittor as jt
from jittor import Module, init

from ..functional.linear import linear as linear


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        self.in_features = in_features
        self.out_features = out_features
        self.weight = init.invariant_uniform(
            (out_features, in_features), "float32"
        )
        bound = 1.0 / math.sqrt(in_features)
        self.bias = (
            init.uniform((out_features,), "float32", -bound, bound)
            if bias else None
        )

    def execute(self, x):
        # One definition with the functional, which takes the cuBLASLt route
        # that folds the bias into the GEMM's epilogue when it can serve the
        # call. Transcribing it here is what kept the amp-register bias
        # handling added to ``linear`` from reaching ``nn.Linear`` -- which is
        # what the H3 decoder uses.
        from jittor._core.hooks import _LegacyLinearAddmm, _legacy_bwd_hook_active
        if _legacy_bwd_hook_active.get() and x.ndim == 2 and self.weight.ndim == 2:
            wt = self.weight.transpose(0, 1)
            if self.bias is not None:
                return _LegacyLinearAddmm()(self.bias, x, wt)
            return jt.matmul(x, wt)
        return linear(x, self.weight, self.bias)

    def reset_parameters(self):
        from jittor._core.var import device_scope_like
        with jt.no_grad(), device_scope_like(self.weight):
            new_w = init.invariant_uniform(
                (self.out_features, self.in_features), self.weight.dtype
            )
            if hasattr(self.weight, "copy_"):
                self.weight.copy_(new_w)
            else:
                self.weight.update(new_w.cast(self.weight.dtype))
            if self.bias is not None:
                bound = 1.0 / math.sqrt(self.in_features)
                new_b = init.uniform(
                    (self.out_features,), self.bias.dtype, -bound, bound
                )
                if hasattr(self.bias, "copy_"):
                    self.bias.copy_(new_b)
                else:
                    self.bias.update(new_b.cast(self.bias.dtype))


class Conv1d_sp(Linear):
    def __init__(self, inchannels, outchannels, kernel_size=1, bias=True):
        assert inchannels > 0, 'in_channels must be positive'
        assert outchannels > 0, 'out_channels must be positive'
        super().__init__(inchannels, outchannels, bias=bias)
        assert kernel_size == 1

    def execute(self, x):
        if x.dim() != 3:
            raise ValueError("Input shape must be `(N, C, L)`!")
        x = x.transpose(0, 2, 1)
        x = super().execute(x)
        x = x.transpose(0, 2, 1)
        return x


_NATIVE_LINEAR_EXECUTE = Linear.execute
