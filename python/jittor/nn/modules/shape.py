"""Stateful shape modules exposed through :mod:`jittor.nn`."""

import jittor as jt
import operator


class Identity(jt.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def execute(self, input):
        return input


class Flatten(jt.Module):
    def __init__(self, start_dim=1, end_dim=-1):
        self.start_dim = start_dim
        self.end_dim = end_dim

    def execute(self, x):
        return x.flatten(self.start_dim, self.end_dim)


class PixelShuffle(jt.Module):
    def __init__(self, upscale_factor):
        self.upscale_factor = upscale_factor

    def execute(self, x):
        if x.ndim < 3:
            raise RuntimeError(
                f"pixel_shuffle expects input to have at least 3 dimensions, but got {x.ndim}"
            )
        lead = tuple(x.shape[:-3])
        c, h, w = x.shape[-3], x.shape[-2], x.shape[-1]
        r = self.upscale_factor
        if isinstance(r, bool):
            raise TypeError("pixel_shuffle(): argument 'upscale_factor' (position 2) must be int, not bool")
        try:
            r = operator.index(r)
        except TypeError:
            raise TypeError("pixel_shuffle(): argument 'upscale_factor' (position 2) must be int") from None
        if r <= 0:
            raise RuntimeError("pixel_shuffle expects a positive upscale_factor, but got {}".format(r))
        assert c % (r * r) == 0, (
            "input channel needs to be divided by upscale_factor's square in PixelShuffle"
        )
        n = 1
        for d in lead:
            n *= int(d)
        x4 = x.reshape((n, c, h, w))
        out4 = x4.reindex(
            [n, int(c / r**2), h * r, w * r],
            [
                "i0",
                "i1*{0}+i2%{1}*{1}+i3%{1}".format(r * r, r),
                "i2/{}".format(r),
                "i3/{}".format(r),
            ],
        )
        return out4.reshape(lead + (int(c // (r * r)), h * r, w * r))


__all__ = ["Flatten", "Identity", "PixelShuffle"]
