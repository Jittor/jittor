"""Torch-compatible Sobol low-discrepancy sequence generator (torch.quasirandom)."""

from __future__ import annotations

import math
import numpy as np

# Joe & Kuo (2010) direction numbers for dimensions 2..40 (s, a, m_i):
# Matches PyTorch's unscrambled SobolEngine direction table on low-to-medium dims.
_JOE_KUO_40 = (
    (1, 0, (1,)),
    (2, 1, (1, 3)),
    (3, 1, (1, 3, 1)),
    (3, 2, (1, 1, 1)),
    (4, 1, (1, 1, 3, 3)),
    (4, 4, (1, 3, 5, 13)),
    (5, 2, (1, 1, 5, 5, 17)),
    (5, 4, (1, 1, 5, 5, 5)),
    (5, 7, (1, 1, 7, 11, 19)),
    (5, 11, (1, 1, 5, 1, 1)),
    (5, 13, (1, 1, 1, 3, 11)),
    (5, 14, (1, 3, 5, 5, 31)),
    (6, 1, (1, 3, 3, 9, 7, 49)),
    (6, 13, (1, 1, 1, 15, 21, 21)),
    (6, 16, (1, 3, 1, 13, 27, 49)),
    (6, 19, (1, 1, 1, 15, 7, 5)),
    (6, 22, (1, 3, 1, 15, 13, 25)),
    (6, 25, (1, 1, 5, 5, 19, 61)),
    (7, 1, (1, 3, 7, 11, 23, 15, 103)),
    (7, 4, (1, 3, 7, 13, 13, 15, 69)),
    (7, 7, (1, 1, 3, 13, 7, 35, 63)),
    (7, 8, (1, 3, 5, 9, 1, 25, 53)),
    (7, 14, (1, 3, 1, 13, 9, 35, 107)),
    (7, 19, (1, 3, 1, 5, 27, 61, 31)),
    (7, 21, (1, 1, 5, 11, 19, 41, 61)),
    (7, 28, (1, 3, 5, 3, 3, 13, 69)),
    (7, 31, (1, 1, 7, 13, 1, 19, 1)),
    (7, 32, (1, 3, 7, 5, 13, 41, 59)),
    (7, 37, (1, 1, 3, 5, 13, 23, 5)),
    (7, 41, (1, 3, 7, 11, 13, 17, 11)),
    (7, 42, (1, 3, 3, 3, 27, 55, 109)),
    (7, 50, (1, 1, 7, 15, 15, 51, 35)),
    (7, 55, (1, 1, 5, 9, 23, 5, 57)),
    (7, 56, (1, 3, 5, 1, 21, 51, 115)),
    (7, 59, (1, 1, 1, 15, 29, 35, 121)),
    (7, 62, (1, 3, 1, 15, 31, 45, 73)),
    (8, 14, (1, 1, 7, 1, 13, 5, 17, 207)),
    (8, 21, (1, 3, 3, 15, 23, 25, 111, 23)),
    (8, 22, (1, 1, 1, 11, 7, 55, 43, 191)),
)

_PRIM_POLY_CACHE = list(_JOE_KUO_40)
_PRIM_POLY_STATE = [8, 23]  # next (degree, a_candidate) to test


def _poly_mul_mod(a, b, mod, deg):
    res = 0
    while b:
        if b & 1:
            res ^= a
        b >>= 1
        a <<= 1
        if a & (1 << deg):
            a ^= mod
    return res


def _poly_pow_x(exp, mod, deg):
    res = 1
    base = 2  # x
    while exp:
        if exp & 1:
            res = _poly_mul_mod(res, base, mod, deg)
        base = _poly_mul_mod(base, base, mod, deg)
        exp >>= 1
    return res


def _prime_factors(n):
    factors = []
    d = 2
    while d * d <= n:
        if n % d == 0:
            factors.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


_MERSENNE_FACTORS = {}


def _is_primitive_poly(poly, deg):
    order = (1 << deg) - 1
    if _poly_pow_x(order, poly, deg) != 1:
        return False
    factors = _MERSENNE_FACTORS.get(deg)
    if factors is None:
        factors = _prime_factors(order)
        _MERSENNE_FACTORS[deg] = factors
    for p in factors:
        if _poly_pow_x(order // p, poly, deg) == 1:
            return False
    return True


def _ensure_direction_specs(num_extra):
    while len(_PRIM_POLY_CACHE) < num_extra:
        deg, a = _PRIM_POLY_STATE
        limit = 1 << (deg - 1)
        found = False
        while a < limit:
            poly = (1 << deg) | (a << 1) | 1
            if _is_primitive_poly(poly, deg):
                _PRIM_POLY_CACHE.append((deg, a, (1,) * deg))
                _PRIM_POLY_STATE[0] = deg
                _PRIM_POLY_STATE[1] = a + 1
                found = True
                break
            a += 1
        if not found:
            _PRIM_POLY_STATE[0] = deg + 1
            _PRIM_POLY_STATE[1] = 0


def _build_direction_numbers(dimension, maxbit=30):
    """Build (dimension, maxbit) uint32 direction matrix for Sobol sequence."""
    v = np.zeros((dimension, maxbit), dtype=np.uint32)
    # Dimension 0: standard Van der Corput base-2 sequence
    for j in range(maxbit):
        v[0, j] = np.uint32(1 << (maxbit - 1 - j))
    if dimension <= 1:
        return v
    _ensure_direction_specs(dimension - 1)
    for d in range(1, dimension):
        s, a, m_init = _PRIM_POLY_CACHE[d - 1]
        m = [0] * maxbit
        for j in range(min(s, maxbit)):
            m[j] = m_init[j]
        for j in range(s, maxbit):
            val = m[j - s] ^ (m[j - s] << s)
            for k in range(1, s):
                if (a >> (s - 1 - k)) & 1:
                    val ^= m[j - k] << k
            m[j] = val
        for j in range(maxbit):
            v[d, j] = np.uint32(m[j] << (maxbit - 1 - j))
    return v


class SobolEngine:
    """Engine for generating (scrambled) Sobol low-discrepancy sequences."""

    MAXBIT = 30
    MAXDIM = 21201

    def __init__(self, dimension: int, scramble: bool = False, seed=None):
        if not isinstance(dimension, int) or dimension < 1 or dimension > self.MAXDIM:
            raise ValueError(
                f"Supported range of dimensionality for SobolEngine is [1, {self.MAXDIM}]"
            )
        self.dimension = int(dimension)
        self.scramble = bool(scramble)
        self.seed = seed
        self._base_v = _build_direction_numbers(self.dimension, self.MAXBIT)
        self.reset()

    def _init_rng(self):
        if self.seed is None:
            return np.random.default_rng()
        return np.random.default_rng(int(self.seed))

    def _scramble(self):
        rng = self._init_rng()
        # Matousek / Owen linear matrix scrambling + digital shift
        v = self._base_v.copy()
        bits = self.MAXBIT
        for d in range(self.dimension):
            # Lower triangular binary matrix with 1s on diagonal
            ltm = np.zeros((bits, bits), dtype=np.uint8)
            for row in range(bits):
                ltm[row, row] = 1
                if row > 0:
                    ltm[row, :row] = rng.integers(0, 2, size=row, dtype=np.uint8)
            # Extract bit matrix of direction numbers: shape (bits, bits) [bit_pos, col_j]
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
        if self.scramble:
            self._scramble()
        else:
            self._v = self._base_v.copy()
            self._shift = np.zeros((self.dimension,), dtype=np.uint32)
        return self

    def fast_forward(self, n: int):
        if self.num_generated == 0:
            # Step 0 is always 0 (or shift)
            pass
        if n < 0:
            raise ValueError("n must be non-negative")
        for _ in range(int(n)):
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
        n = int(n)
        if n < 0:
            raise ValueError("n must be non-negative")
        if self.num_generated + n > (1 << self.MAXBIT):
            raise RuntimeError(
                f"SobolEngine can generate at most {1 << self.MAXBIT} points"
            )
        pts = np.empty((n, self.dimension), dtype=np.uint32)
        state = self._state
        v = self._v
        shift = self._shift
        idx = self.num_generated
        for i in range(n):
            if idx == 0:
                pts[i] = state ^ shift
            else:
                # Gray-code transition from idx - 1 to idx uses ctz(idx)
                c = (idx & -idx).bit_length() - 1
                state = state ^ v[:, c]
                pts[i] = state ^ shift
            idx += 1
        self._state = state
        self.num_generated = idx

        scale = 1.0 / float(1 << self.MAXBIT)
        dtype_str = _dtype_to_str(dtype)
        np_dtype = np.float64 if dtype_str == "float64" else np.float32
        arr = pts.astype(np_dtype) * np_dtype(scale)
        result = target.as_tensor(arr, dtype=dtype)
        if out is not None:
            if tuple(out.shape) != tuple(result.shape):
                out.resize_(result.shape)
            return out.copy_(result)
        return result

    def draw_base2(self, m: int, out=None, dtype=None):
        n = 1 << int(m)
        total = self.num_generated
        if total != 0 and (total & (n - 1)) != 0:
            raise ValueError(
                f"The balance properties of Sobol' points require n to be a power of 2. "
                f"{total} points have been previously generated, then: n={total}+2**{m}={total + n}. "
                f"If you still want to do this, please use 'SobolEngine.draw()' instead."
            )
        return self.draw(n=n, out=out, dtype=dtype)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(dimension={self.dimension}, "
            f"scramble={self.scramble}, seed={self.seed})"
        )
