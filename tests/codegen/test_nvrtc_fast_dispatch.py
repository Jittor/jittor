"""CUDA NVRTC fast dispatch, fp-class predicates, and extended integer dtypes."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def _strict_nvrtc():
    capability.require_accelerator("cuda")
    with jt.flag_scope(
        use_cuda=1,
        use_nvrtc=1,
        jit_tier="1",
        cuda_kernel_math="strict",
        auto_convert_64_to_32=0,
    ), jt.no_grad():
        yield


def _eval_nvcc_ref(fn, tag):
    # Isolate compile key via compile_options so NVCC ref cannot reuse or poison
    # the candidate NVRTC FusedOp cache entry.
    with jt.flag_scope(use_nvrtc=0, compile_options={f"nvrtc_ref_{tag}": 1}):
        out = fn()
        return out.numpy()


def test_isnan_isinf_isfinite_nvrtc_dtypes_and_subnormals():
    subnormals = {
        "float32": np.uint32(0x00000001).view(np.float32),
        "float64": np.uint64(0x0000000000000001).view(np.float64),
        "float16": np.uint16(0x0001).view(np.float16),
        "bfloat16": np.float32(2.0 ** -133),
    }
    for dtype, np_dt in [
        ("float32", np.float32),
        ("float64", np.float64),
        ("float16", np.float16),
        ("bfloat16", np.float32),
    ]:
        sub = subnormals[dtype]
        vals = np.array(
            [0.0, -0.0, 1.5, -2.25, sub, -sub, np.inf, -np.inf, np.nan, -np.nan] * 64
            + [3.0, np.nan, -np.inf],
            dtype=np_dt,
        )
        x = jt.array(vals).cast(dtype)
        x.sync()
        ref_vals = x.numpy().astype(np.float64)

        l0 = jt.core._nvrtc_stats()[3]
        y_nan = jt.isnan(x)
        y_inf = jt.isinf(x)
        y_fin = jt.isfinite(x)
        yf = jt.where(jt.isfinite(x), x + 1.0, jt.zeros_like(x))
        jt.sync([y_nan, y_inf, y_fin, yf])
        assert jt.core._nvrtc_stats()[3] > l0, f"Expected NVRTC launch for {dtype} fp-class"

        np.testing.assert_array_equal(y_nan.numpy(), np.isnan(ref_vals))
        np.testing.assert_array_equal(y_inf.numpy(), np.isinf(ref_vals))
        np.testing.assert_array_equal(y_fin.numpy(), np.isfinite(ref_vals))
        ref_f = np.where(np.isfinite(ref_vals), (x + 1.0).numpy().astype(np.float64), 0.0)
        np.testing.assert_allclose(yf.numpy().astype(np.float64), ref_f, rtol=2e-2, atol=2e-2)

    for dtype, np_dt in [("int16", np.int16), ("uint16", np.uint16), ("int32", np.int32), ("uint32", np.uint32)]:
        xi = jt.array(np.array([0, 1, 7, 42] * 33, dtype=np_dt))
        xi.sync()
        l0 = jt.core._nvrtc_stats()[3]
        yn, yi, yf = jt.isnan(xi), jt.isinf(xi), jt.isfinite(xi)
        jt.sync([yn, yi, yf])
        assert jt.core._nvrtc_stats()[3] > l0, f"Expected NVRTC launch for {dtype} fp-class"
        np.testing.assert_array_equal(yn.numpy(), np.zeros(xi.shape, dtype=bool))
        np.testing.assert_array_equal(yi.numpy(), np.zeros(xi.shape, dtype=bool))
        np.testing.assert_array_equal(yf.numpy(), np.ones(xi.shape, dtype=bool))


def test_extended_integer_dtypes_boundaries_and_semantic_parity():
    rng = np.random.default_rng(2026)
    for dtype, np_dt, lo, hi in [
        ("int16", np.int16, -30000, 30000),
        ("uint16", np.uint16, 1, 65000),
        ("uint32", np.uint32, 1, 1 << 31),
        ("uint64", np.uint64, 1, 1 << 62),
    ]:
        for n in (1024, 1031):
            a_np = rng.integers(lo, hi, size=(n,), dtype=np_dt)
            b_np = rng.integers(1, 50, size=(n,), dtype=np_dt)
            a = jt.array(a_np)
            b = jt.array(b_np)
            jt.sync([a, b])

            l0 = jt.core._nvrtc_stats()[3]
            y_add = (a + b) * b
            y_mod = (a % b) + (a // b)
            y_bit = (a & b) | (a ^ b)
            y_cmp = a < b
            y_abs = jt.abs(a)
            jt.sync([y_add, y_mod, y_bit, y_cmp, y_abs])
            assert jt.core._nvrtc_stats()[3] > l0, f"Expected NVRTC launches for {dtype} n={n}"

            np.testing.assert_array_equal(y_add.numpy(), ((a_np + b_np) * b_np).astype(np_dt))
            np.testing.assert_array_equal(y_mod.numpy(), ((a_np % b_np) + (a_np // b_np)).astype(np_dt))
            np.testing.assert_array_equal(y_bit.numpy(), ((a_np & b_np) | (a_np ^ b_np)).astype(np_dt))
            np.testing.assert_array_equal(y_cmp.numpy(), a_np < b_np)
            np.testing.assert_array_equal(y_abs.numpy(), np.abs(a_np).astype(np_dt))

    # P1-5: U16 full-range multiplication (65535 * 65535 == 1 mod 2^16, no signed int UB)
    u16_max = jt.array(np.full((256,), 65535, dtype=np.uint16))
    u16_max.sync()
    l0 = jt.core._nvrtc_stats()[3]
    u16_sq = u16_max * u16_max
    u16_sq.sync()
    assert jt.core._nvrtc_stats()[3] > l0
    np.testing.assert_array_equal(u16_sq.numpy(), np.ones((256,), dtype=np.uint16))

    # Signed I16 boundaries: candidate NVRTC first (asserting launch), then isolated NVCC ref
    i16_a = jt.array(np.array([-32768, -7, -1, 0, 7, 32767] * 32, dtype=np.int16))
    i16_b = jt.array(np.array([-1, -3, 3, 0, -2, 1] * 32, dtype=np.int16))
    jt.sync([i16_a, i16_b])
    l0 = jt.core._nvrtc_stats()[3]
    got_neg = (-i16_a).numpy()
    got_not = jt.bitwise_not(i16_a).numpy()
    got_fd = (i16_a // i16_b).numpy()
    got_md = (i16_a % i16_b).numpy()
    got_fmod = jt.ops.binary(i16_a, i16_b, "fmod").numpy()
    assert jt.core._nvrtc_stats()[3] >= l0 + 5
    np.testing.assert_array_equal(got_neg, _eval_nvcc_ref(lambda: -i16_a, "i16_neg"))
    np.testing.assert_array_equal(got_not, _eval_nvcc_ref(lambda: jt.bitwise_not(i16_a), "i16_not"))
    np.testing.assert_array_equal(got_fd, _eval_nvcc_ref(lambda: i16_a // i16_b, "i16_fd"))
    np.testing.assert_array_equal(got_md, _eval_nvcc_ref(lambda: i16_a % i16_b, "i16_md"))
    np.testing.assert_array_equal(got_fmod, _eval_nvcc_ref(lambda: jt.ops.binary(i16_a, i16_b, "fmod"), "i16_fmod"))

    # P1-1: Mixed FP32/U32 pow (both exponent > 2^24 AND base > 2^24) execute via NVRTC in f64 intermediate
    base_neg = jt.array(np.full((256,), -1.0, dtype=np.float32))
    exp_odd = jt.array(np.full((256,), 16777217, dtype=np.uint32))
    exp_even = jt.array(np.full((256,), 16777216, dtype=np.uint32))
    base_u32 = jt.array(np.full((256,), 16777217, dtype=np.uint32))
    exp_two = jt.array(np.full((256,), 2.0, dtype=np.float32))
    jt.sync([base_neg, exp_odd, exp_even, base_u32, exp_two])
    l0 = jt.core._nvrtc_stats()[3]
    p_odd = jt.pow(base_neg, exp_odd).numpy()
    p_even = jt.pow(base_neg, exp_even).numpy()
    p_rev = jt.pow(base_u32, exp_two).numpy()
    assert jt.core._nvrtc_stats()[3] >= l0 + 3
    np.testing.assert_array_equal(p_odd, np.full((256,), -1.0, dtype=np.float32))
    np.testing.assert_array_equal(p_even, np.full((256,), 1.0, dtype=np.float32))
    np.testing.assert_array_equal(p_rev, _eval_nvcc_ref(lambda: jt.pow(base_u32, exp_two), "pow_u32_f32"))

    # P1-2: Mixed U32/signed arithmetic, bitwise, and shifts fall back safely and match native CUDA
    u32_zero = jt.array(np.zeros((256,), dtype=np.uint32))
    i32_m1 = jt.array(np.full((256,), -1, dtype=np.int32))
    u64_hi = jt.array(np.full((256,), 1 << 63, dtype=np.uint64))
    u32_hi = jt.array(np.full((256,), 1 << 31, dtype=np.uint32))
    i64_one = jt.array(np.ones((256,), dtype=np.int64))
    jt.sync([u32_zero, i32_m1, u64_hi, u32_hi, i64_one])
    got_u32_add = (u32_zero + i32_m1).numpy()
    got_u32_xor = (u32_zero ^ i32_m1).numpy()
    got_rsh = jt.ops.binary(u64_hi, i64_one, "right_shift").numpy()
    got_lsh = jt.ops.binary(u32_hi, i64_one, "left_shift").numpy()
    np.testing.assert_array_equal(got_u32_add, _eval_nvcc_ref(lambda: u32_zero + i32_m1, "u32_i32_add"))
    np.testing.assert_array_equal(got_u32_xor, _eval_nvcc_ref(lambda: u32_zero ^ i32_m1, "u32_i32_xor"))
    np.testing.assert_array_equal(got_rsh, _eval_nvcc_ref(lambda: jt.ops.binary(u64_hi, i64_one, "right_shift"), "rsh"))
    np.testing.assert_array_equal(got_lsh, _eval_nvcc_ref(lambda: jt.ops.binary(u32_hi, i64_one, "left_shift"), "lsh"))

    # U32 -> BF16 cast and mixed half/I16 ops match native CUDA (candidate first, then isolated NVCC ref)
    u32_mid = jt.array(np.full((256,), 16842753, dtype=np.uint32))
    f16_2048 = jt.array(np.full((256,), 2048.0, dtype=np.float16))
    f16_m2048 = jt.array(np.full((256,), -2048.0, dtype=np.float16))
    i16_2049 = jt.array(np.full((256,), 2049, dtype=np.int16))
    bf16_256 = jt.array(np.full((256,), 256.0, dtype=np.float32)).cast("bfloat16")
    i16_257 = jt.array(np.full((256,), 257, dtype=np.int16))
    jt.sync([u32_mid, f16_2048, f16_m2048, i16_2049, bf16_256, i16_257])
    got_bf16 = u32_mid.cast("bfloat16").numpy().astype(np.float32)
    got_eq1 = (f16_2048 == i16_2049).numpy()
    got_add1 = (f16_m2048 + i16_2049).numpy()
    got_eq2 = (bf16_256 == i16_257).numpy()
    np.testing.assert_array_equal(got_bf16, _eval_nvcc_ref(lambda: u32_mid.cast("bfloat16"), "u32_bf16").astype(np.float32))
    np.testing.assert_array_equal(got_eq1, _eval_nvcc_ref(lambda: f16_2048 == i16_2049, "f16_eq"))
    np.testing.assert_array_equal(got_add1, _eval_nvcc_ref(lambda: f16_m2048 + i16_2049, "f16_add"))
    np.testing.assert_array_equal(got_eq2, _eval_nvcc_ref(lambda: bf16_256 == i16_257, "bf16_eq"))

    u64 = jt.array(np.array([0, 1, (1 << 63) + 5], dtype=np.uint64))
    i64 = jt.array(np.array([-1, 1, 10], dtype=np.int64))
    jt.sync([u64, i64])
    np.testing.assert_array_equal((u64 > i64).numpy(), np.array([True, False, True]))


def test_gather_mask_zero_vs_unaligned_and_strided():
    rng = np.random.default_rng(77)
    for dtype, tol in [("bfloat16", 2e-2), ("float32", 1e-5)]:
        a = jt.array((rng.standard_normal((16, 128)) * 0.5).astype(np.float32)).cast(dtype)
        b = jt.array((rng.standard_normal((16, 128)) * 0.5).astype(np.float32)).cast(dtype)
        jt.sync([a, b])
        l0 = jt.core._nvrtc_stats()[3]
        for _ in range(5):
            y = a * jt.sigmoid(a) + b * jt.tanh(b)
            y.sync()
        assert jt.core._nvrtc_stats()[3] - l0 >= 5
        a_ref = a.numpy().astype(np.float64)
        b_ref = b.numpy().astype(np.float64)
        ref = a_ref * (1.0 / (1.0 + np.exp(-a_ref))) + b_ref * np.tanh(b_ref)
        np.testing.assert_allclose(y.numpy().astype(np.float64), ref, rtol=tol, atol=tol)

        flat = jt.array((rng.standard_normal((2055,)) * 0.5).astype(np.float32)).cast(dtype)
        flat.sync()
        u1 = flat[1:2049].reshape(16, 128)
        u2 = flat[3:2051].reshape(16, 128)
        row = jt.array((rng.standard_normal((1, 128)) * 0.3).astype(np.float32)).cast(dtype)
        row.sync()
        l0 = jt.core._nvrtc_stats()[3]
        yu = u1 + u2 * row
        yu.sync()
        assert jt.core._nvrtc_stats()[3] > l0
        ref_u = u1.numpy().astype(np.float64) + u2.numpy().astype(np.float64) * row.numpy().astype(np.float64)
        np.testing.assert_allclose(yu.numpy().astype(np.float64), ref_u, rtol=tol, atol=tol)

        t_in = jt.array((rng.standard_normal((37, 29)) * 0.5).astype(np.float32)).cast(dtype)
        t_in.sync()
        l0 = jt.core._nvrtc_stats()[3]
        yt = t_in.transpose(1, 0) * 2.0 + 1.0
        yt.sync()
        assert jt.core._nvrtc_stats()[3] > l0
        ref_t = t_in.numpy().astype(np.float64).T * 2.0 + 1.0
        np.testing.assert_allclose(yt.numpy().astype(np.float64), ref_t, rtol=tol, atol=tol)


def test_mixed_unsigned_u64_comparisons_both_orders():
    # High-bit uint64 values compared against narrower unsigned/bool dtypes in
    # both operand orders must preserve unsigned semantics (unsigned long long).
    u64_vals = np.array([0, 1, 2, (1 << 63) - 1, 1 << 63, (1 << 64) - 1], dtype=np.uint64)
    u64 = jt.array(u64_vals)
    others = [
        ("u8", jt.array(np.array([0, 1, 255, 1, 1, 1], dtype=np.uint8))),
        ("u16", jt.array(np.array([0, 1, 65535, 1, 1, 1], dtype=np.uint16))),
        ("u32", jt.array(np.array([0, 1, (1 << 32) - 1, 1, 1, 1], dtype=np.uint32))),
        ("bool", jt.array(np.array([False, True, True, True, True, True], dtype=np.bool_))),
    ]
    jt.sync([u64] + [v for _, v in others])
    cmp_ops = [
        ("lt", lambda a, b: a < b),
        ("le", lambda a, b: a <= b),
        ("gt", lambda a, b: a > b),
        ("ge", lambda a, b: a >= b),
        ("eq", lambda a, b: a == b),
        ("ne", lambda a, b: a != b),
    ]
    for name, other in others:
        for cname, fn in cmp_ops:
            l0 = jt.core._nvrtc_stats()[3]
            got_lr = fn(u64, other).numpy()
            l1 = jt.core._nvrtc_stats()[3]
            got_rl = fn(other, u64).numpy()
            l2 = jt.core._nvrtc_stats()[3]
            assert l1 > l0 and l2 > l1, f"Expected NVRTC launch for u64 vs {name} {cname}"
            ref_lr = _eval_nvcc_ref(lambda: fn(u64, other), f"u64_{name}_{cname}_lr")
            ref_rl = _eval_nvcc_ref(lambda: fn(other, u64), f"u64_{name}_{cname}_rl")
            np.testing.assert_array_equal(got_lr, ref_lr)
            np.testing.assert_array_equal(got_rl, ref_rl)
