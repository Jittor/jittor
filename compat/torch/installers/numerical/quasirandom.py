"""Torch-compatible Sobol low-discrepancy sequence generator (torch.quasirandom)."""

from __future__ import annotations

import numpy as np

def _build_direction_numbers(dimension: int, maxbit: int = 30):
    from ._sobol_joe_kuo import get_direction_numbers
    return get_direction_numbers(dimension, maxbit)

_SOBOL_DTYPE_NAMES = {
    "float16": "Half",
    "bfloat16": "BFloat16",
    "int64": "Long",
    "int32": "Int",
    "int16": "Short",
    "int8": "Char",
    "uint8": "Byte",
    "uint16": "UInt16",
    "uint32": "UInt32",
    "uint64": "UInt64",
    "bool": "Bool",
    "complex64": "ComplexFloat",
    "complex128": "ComplexDouble",
}


def _validate_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise RuntimeError(f"manual_seed expected a long, but got {type(seed).__name__}")
    if seed < -(1 << 63) or seed >= (1 << 64):
        raise ValueError("Overflow when unpacking long long")
    return seed & 0xFFFFFFFF


class SobolEngine:
    """Engine for generating (scrambled) Sobol low-discrepancy sequences."""

    MAXBIT = 30
    MAXDIM = 21201

    def __init__(self, dimension: int, scramble: bool = False, seed=None):
        if dimension > self.MAXDIM or dimension < 1:
            raise ValueError(
                f"Supported range of dimensionality for SobolEngine is [1, {self.MAXDIM}]"
            )
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise TypeError(
                "zeros() received an invalid combination of arguments - "
                f"got ({type(dimension).__name__}, int, dtype=torch.dtype, device=torch.device)"
            )
        self.seed = seed
        self.scramble = scramble
        self.dimension = dimension
        self._base_v = _build_direction_numbers(self.dimension, self.MAXBIT)
        if self.scramble:
            self._scramble()
        else:
            self._v = self._base_v
            self._shift = np.zeros(self.dimension, dtype=np.uint32)
        self.reset()

    def _init_rng(self):
        if self.seed is None:
            return np.random.Generator(np.random.MT19937())
        seed32 = _validate_seed(self.seed)
        return np.random.Generator(np.random.MT19937(seed32))

    def _scramble(self):
        rng = self._init_rng()
        v = self._base_v.copy()
        bits = self.MAXBIT
        for d in range(self.dimension):
            ltm = np.zeros((bits, bits), dtype=np.uint8)
            for row in range(bits):
                ltm[row, row] = 1
                if row > 0:
                    ltm[row, :row] = rng.integers(0, 2, size=row, dtype=np.uint8)
            cols = v[d]
            mat = np.zeros((bits, bits), dtype=np.uint8)
            for row in range(bits):
                mat[row] = (cols >> (bits - 1 - row)) & 1
            scrambled_mat = (ltm @ mat) & 1
            new_cols = np.zeros(bits, dtype=np.uint32)
            for row in range(bits):
                new_cols |= scrambled_mat[row].astype(np.uint32) << (bits - 1 - row)
            v[d] = new_cols
        self._v = v
        self._shift = rng.integers(
            0, 1 << bits, size=(self.dimension,), dtype=np.uint32
        )

    def reset(self):
        self.num_generated = 0
        self._state = np.zeros((self.dimension,), dtype=np.uint32)
        return self

    def fast_forward(self, n: int):
        eff = (n - 1) if self.num_generated == 0 else n
        if not isinstance(eff, int):
            raise TypeError(
                f"_sobol_engine_ff_(): argument 'n' (position 2) must be int, not {type(n).__name__}"
            )
        steps = int(n)
        if steps <= 0:
            self.num_generated += steps
            return self
        for _ in range(steps):
            if self.num_generated > 0:
                c = int(self.num_generated & -self.num_generated).bit_length() - 1
                if c < self.MAXBIT:
                    self._state ^= self._v[:, c]
            self.num_generated += 1
        return self

    def draw(self, n: int = 1, out=None, dtype=None):
        import jittor as jt
        from ...context import get_install_context
        from ...types import _dtype_to_str

        target = get_install_context(jt).target_namespace
        if dtype is None:
            dtype = target.get_default_dtype()
        dtype_str = _dtype_to_str(dtype)
        if dtype_str not in ("float32", "float64"):
            tname = _SOBOL_DTYPE_NAMES.get(dtype_str, str(dtype))
            raise NotImplementedError(f'"_sobol_engine_draw" not implemented for \'{tname}\'')

        if self.num_generated == 0:
            if n == 1 and isinstance(n, int):
                count = 1
            else:
                eff = n - 1
                if not isinstance(eff, int):
                    raise TypeError(
                        f"_sobol_engine_draw(): argument 'n' (position 2) must be int, not {type(n).__name__}"
                    )
                if eff < 0:
                    raise RuntimeError(
                        f"Trying to create tensor with negative dimension {eff}: [{eff}, {self.dimension}]"
                    )
                count = int(n)
        else:
            if not isinstance(n, int):
                raise TypeError(
                    f"_sobol_engine_draw(): argument 'n' (position 2) must be int, not {type(n).__name__}"
                )
            if n < 0:
                raise RuntimeError(
                    f"Trying to create tensor with negative dimension {int(n)}: [{int(n)}, {self.dimension}]"
                )
            count = int(n)

        if self.num_generated + count > (1 << self.MAXBIT):
            raise RuntimeError(
                f"SobolEngine can generate at most {1 << self.MAXBIT} points"
            )
        pts = np.empty((count, self.dimension), dtype=np.uint32)
        state = self._state
        v = self._v
        shift = self._shift
        idx = self.num_generated
        for i in range(count):
            if idx == 0:
                pts[i] = state ^ shift
            else:
                c = (idx & -idx).bit_length() - 1
                state = state ^ v[:, c]
                pts[i] = state ^ shift
            idx += 1
        self._state = state
        self.num_generated = idx

        scale = 1.0 / float(1 << self.MAXBIT)
        np_dtype = np.float64 if dtype_str == "float64" else np.float32
        arr = pts.astype(np_dtype) * np_dtype(scale)
        result = target.as_tensor(arr, dtype=dtype)
        if out is not None:
            if tuple(out.shape) != tuple(result.shape):
                out.resize_(result.shape)
            return out.copy_(result)
        return result

    def draw_base2(self, m: int, out=None, dtype=None):
        n = 2 ** m
        total_n = self.num_generated + n
        if not (total_n & (total_n - 1) == 0):
            raise ValueError(
                "The balance properties of Sobol' points require "
                f"n to be a power of 2. {self.num_generated} points have been "
                f"previously generated, then: n={self.num_generated}+2**{m}={total_n}. "
                "If you still want to do this, please use "
                "'SobolEngine.draw()' instead."
            )
        return self.draw(n=n, out=out, dtype=dtype)

    def __repr__(self):
        fmt_string = [f"dimension={self.dimension}"]
        if self.scramble:
            fmt_string += ["scramble=True"]
        if self.seed is not None:
            fmt_string += [f"seed={self.seed}"]
        return self.__class__.__name__ + "(" + ", ".join(fmt_string) + ")"
