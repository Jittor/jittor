"""Torch-grade DTYPE-PROMOTION + integer-dtype-method regression tests for
``import torch``.

Part of the torch-grade test-suite (bug #10). Like the other ``test_torch_compat_*``
modules this is a structured ``unittest`` module: every check compares jittor-as-torch
against the DOCUMENTED torch result (hard-coded dtype names, since real torch may not be
installed) and runs on BOTH CPU and CUDA (when the build has it), so it locks torch
*semantics* rather than jittor self-consistency.

Covered:
  * ``torch.result_type(a, b)`` / ``torch.promote_types(t1, t2)`` / ``torch.can_cast`` --
    the documented ``_promoteTypesLookup`` lattice (c10/core/ScalarType.cpp);
  * binary-op type promotion for MIXED dtypes (``int32+int64 -> int64``,
    ``float32+float64 -> float64``, ``float16+int64 -> float16``, ``uint8+int8 -> int16``,
    ``uint8+uint8 -> uint8`` ...), including the Python-scalar "wrapped number" rule;
  * integer/float cast methods land on torch's EXACT dtype: ``.long() -> int64``,
    ``.int() -> int32``, ``.short() -> int16``, ``.byte() -> uint8``, ``.char() -> int8``,
    ``.bool() -> bool``, ``.half() -> float16``, ``.double() -> float64``,
    ``.float() -> float32``;
  * ``.to(dtype)`` / ``.type(dtype)`` / ``.type()`` (no-arg type name).

Reference for torch's promotion rules (documented behavior, encoded below):
  - category order  bool < int < float < complex;
  - same-category ints: the wider wins, but signed+unsigned promotes to a signed type
    wide enough to hold both (uint8+int8 -> int16, uint8+int64 -> int64);
  - a float of ANY width absorbs an int of ANY width WITHOUT widening
    (float16+int64 -> float16);  int+bfloat16 -> bfloat16;
  - floats: the wider wins, except float16+bfloat16 -> float32;
  - a Python scalar only bumps the result if it is a strictly HIGHER category than the
    tensor: int scalar keeps the tensor's int dtype, float scalar lifts an int tensor to
    the default float (float32).

  - a 0-dim tensor sits between the two: it bumps a dimensioned tensor's result only
    from a higher category, and promotes normally against another 0-dim tensor.

Values are compared via ``.numpy()``.

Run:  python -m pytest compat/tests/torch/test_torch_compat_promotion.py
      python -m pytest compat/tests/torch/test_torch_compat_promotion.py
"""

from _helpers import capability as _test_capability
import unittest
import numpy as np
import torch
import jittor as jt

# The legacy cuda sweep label also exercises the registered ACL/ROCm backend.
_DEVICES = [("cpu", 0)] + ([("cuda", 1)] if _test_capability.any_accelerator_enabled(backend=jt) else [])


def both_devices(fn):
    """Run ``fn(device_name)`` once per available device under the right flag scope."""
    for name, use_cuda in _DEVICES:
        with jt.flag_scope(use_cuda=use_cuda):
            fn(name)


def dts(v):
    """The bare dtype name of a tensor ('float32', 'int64', ...).

    `str(tensor.dtype)` is torch's spelling, `torch.float32`, and the shim
    answers the same way -- faithfully, which is the point of it. This file is
    about *promotion rules*, not about how a dtype prints, so the prefix comes
    off here rather than being written into every expectation. Same
    normalization the library itself uses (nn/functional/normalization.py).
    """
    return str(v.dtype).replace("torch.", "")


def dtn(dtype):
    """The bare name of a dtype *object*, for the same reason as `dts`."""
    return str(dtype).replace("torch.", "")


# numpy dtype for each bare name we build test tensors from.
_NPDT = {
    "bool": np.bool_, "uint8": np.uint8, "int8": np.int8, "int16": np.int16,
    "int32": np.int32, "int64": np.int64, "float16": np.float16,
    "float32": np.float32, "float64": np.float64,
}


def mk(name, val=(1, 2, 3)):
    """A 1-D jittor tensor of the given bare dtype on the active sweep device."""
    device = "cuda" if jt.flags.use_cuda else "cpu"
    return torch.tensor(np.array(list(val), dtype=_NPDT[name]), device=device)


class Base(unittest.TestCase):
    def ae(self, got, ref, msg=""):
        g = np.asarray(got); r = np.asarray(ref)
        self.assertEqual(tuple(g.shape), tuple(r.shape), f"shape {g.shape}!={r.shape}; {msg}")
        np.testing.assert_array_equal(g, r, err_msg=msg)


# =====================================================================================
# The DOCUMENTED torch promotion lattice (what we assert against). These are torch's
# result_type results, NOT jittor's old behavior. Verified against torch's docs.
# =====================================================================================
_PROMO = {
    # int + float : float category wins; float NOT widened to hold the int.
    ("int32", "float32"): "float32",
    ("int64", "float32"): "float32",
    ("int32", "float64"): "float64",
    ("float16", "int64"): "float16",   # float of any width absorbs int of any width
    ("uint8", "float16"): "float16",
    ("int8", "float32"): "float32",
    # float + float : wider wins, except f16+bf16 -> f32.
    ("float32", "float64"): "float64",
    ("float16", "float32"): "float32",
    ("float16", "float64"): "float64",
    ("float32", "float32"): "float32",
    ("float64", "float64"): "float64",
    # int + int (same signedness) : wider wins.
    ("int32", "int64"): "int64",
    ("int8", "int16"): "int16",
    ("int16", "int32"): "int32",
    ("int32", "int32"): "int32",
    ("int64", "int64"): "int64",
    ("int8", "int8"): "int8",
    # signed + unsigned : promote to a signed type wide enough to hold both.
    ("uint8", "int8"): "int16",
    ("uint8", "int16"): "int16",
    ("uint8", "int32"): "int32",
    ("uint8", "int64"): "int64",
    ("uint8", "uint8"): "uint8",
    # bool is the identity-low element: bool + X == X.
    ("bool", "int32"): "int32",
    ("bool", "int64"): "int64",
    ("bool", "uint8"): "uint8",
    ("bool", "float32"): "float32",
    ("bool", "bool"): "bool",
}


# ----------------------------------------------------------- torch.promote_types object API

class TestPromoteTypesAPI(Base):
    def test_promote_types_matches_lattice(self):
        # torch.promote_types(dtype1, dtype2) -> dtype object, commutative.
        for (a, b), want in _PROMO.items():
            r1 = torch.promote_types(getattr(torch, a), getattr(torch, b))
            r2 = torch.promote_types(getattr(torch, b), getattr(torch, a))
            self.assertEqual(dtn(r1), want, f"promote_types({a},{b})")
            self.assertEqual(dtn(r2), want, f"promote_types({b},{a}) [commutative]")

    def test_promote_types_doc_examples(self):
        # the two examples from torch.promote_types' own docstring.
        self.assertEqual(dtn(torch.promote_types(torch.int32, torch.float32)), "float32")
        self.assertEqual(dtn(torch.promote_types(torch.uint8, torch.long)), "int64")

    def test_promote_types_float16_bfloat16(self):
        # the documented special case: neither can represent the other -> float32.
        self.assertEqual(dtn(torch.promote_types(torch.float16, torch.bfloat16)), "float32")
        self.assertEqual(dtn(torch.promote_types(torch.bfloat16, torch.float16)), "float32")

    def test_promote_types_int_bfloat16(self):
        # int + bfloat16 -> bfloat16 (torch parity, incl. its low-mantissa caveat).
        self.assertEqual(dtn(torch.promote_types(torch.int32, torch.bfloat16)), "bfloat16")
        self.assertEqual(dtn(torch.promote_types(torch.bfloat16, torch.int64)), "bfloat16")


# ------------------------------------------------------------------- torch.result_type API

class TestResultTypeAPI(Base):
    def test_result_type_two_tensors(self):
        def body(dev):
            for (a, b), want in _PROMO.items():
                self.assertEqual(dtn(torch.result_type(mk(a), mk(b))), want,
                                 f"result_type({a},{b}) {dev}")
        both_devices(body)

    def test_result_type_tensor_and_dtype(self):
        # torch.result_type also accepts a dtype as either argument.
        self.assertEqual(dtn(torch.result_type(mk("int32"), torch.float32)), "float32")
        self.assertEqual(dtn(torch.result_type(torch.int64, mk("int32"))), "int64")

    def test_result_type_with_python_scalar(self):
        # torch "wrapped number" rule: a scalar only bumps the result if it is a
        # strictly HIGHER category than the tensor.
        def body(dev):
            xi = mk("int32")
            xf = mk("float32")
            self.assertEqual(dtn(torch.result_type(xi, 2)), "int32", dev)       # int scalar: no widen
            self.assertEqual(dtn(torch.result_type(xi, 1.5)), "float32", dev)   # float scalar lifts int->float32
            self.assertEqual(dtn(torch.result_type(xf, 2)), "float32", dev)     # int scalar keeps float
            self.assertEqual(dtn(torch.result_type(xf, 1.5)), "float32", dev)
            self.assertEqual(dtn(torch.result_type(mk("int64"), 7)), "int64", dev)
        both_devices(body)

    def test_result_type_with_a_zero_dim_tensor(self):
        # torch ranks operands in three tiers: tensors with dimensions, 0-dim
        # tensors, Python scalars. A 0-dim tensor bumps the result only from a
        # higher category -- it used to count as a full tensor, so a diffusers
        # scheduler's `alphas_cumprod[t] * latents` turned float16 latents
        # float32 at every sampling step.
        def body(dev):
            half = torch.tensor([1.0, 2.0], dtype=torch.float16, device=dev)
            zero_f32 = torch.tensor(2.0, device=dev)
            zero_f64 = torch.tensor(2.0, dtype=torch.float64, device=dev)
            zero_i64 = torch.tensor(5, device=dev)
            def rt(a, b):
                return dtn(torch.result_type(a, b))

            self.assertEqual(rt(half, zero_f32), "float16", dev)       # same category: dims win
            self.assertEqual(rt(zero_f32, half), "float16", dev)
            self.assertEqual(rt(mk("int32"), zero_i64), "int32", dev)
            self.assertEqual(rt(mk("int32"), zero_f64), "float64", dev)  # higher category joins
            self.assertEqual(rt(torch.tensor(1, dtype=torch.int32, device=dev), zero_f64),
                             "float64", dev)                             # two 0-dim: plain promotion
            self.assertEqual(rt(torch.tensor(1, dtype=torch.int32, device=dev), 7), "int32", dev)
            self.assertEqual(rt(torch.tensor(1, dtype=torch.int32, device=dev), 2.5), "float32", dev)
            for op in ("__add__", "__sub__", "__mul__", "__truediv__",
                       "__radd__", "__rsub__", "__rmul__", "__rtruediv__"):
                self.assertEqual(dts(getattr(half, op)(zero_f32)), "float16",
                                 f"{op} {dev}")
            self.assertEqual(dts(zero_f32 * half), "float16", dev)
            self.assertEqual(dts(zero_f32 / half), "float16", dev)
            self.ae((half * zero_f32).float().numpy(),
                    np.array([2.0, 4.0], "float32"), dev)
        both_devices(body)

    def test_can_cast(self):
        """`canCast` is categorical, not numpy's width rule.

        `c10/core/ScalarType.h` refuses exactly complex to non-complex,
        floating to integral, and non-bool to bool, and allows everything else,
        narrowing included -- checked against torch 2.13 over the whole table.
        This file used to say `can_cast(int64, int32)` is False, which is
        numpy's answer and was also what the implementation gave.
        """
        self.assertTrue(torch.can_cast(torch.int32, torch.int64))
        self.assertTrue(torch.can_cast(torch.float32, torch.float64))
        self.assertTrue(torch.can_cast(torch.bool, torch.int32))
        self.assertTrue(torch.can_cast(torch.int64, torch.int32))      # narrowing is allowed
        self.assertTrue(torch.can_cast(torch.float64, torch.float16))
        self.assertFalse(torch.can_cast(torch.float32, torch.int32))   # float -> integral
        self.assertFalse(torch.can_cast(torch.int32, torch.bool))      # non-bool -> bool


# ------------------------------------------------------------- binary-op promotion (values)

class TestBinaryOpPromotion(Base):
    def _binop_dtype(self, da, db, op):
        a = mk(da, (2, 4, 6))
        b = mk(db, (1, 2, 3))
        return dts(op(a, b))

    def test_add_promotes_like_torch(self):
        def body(dev):
            for (da, db), want in _PROMO.items():
                self.assertEqual(self._binop_dtype(da, db, lambda x, y: x + y), want,
                                 f"{da}+{db} {dev}")
                # commutative dtype
                self.assertEqual(self._binop_dtype(db, da, lambda x, y: x + y), want,
                                 f"{db}+{da} {dev}")
        both_devices(body)

    def test_sub_mul_promote(self):
        def body(dev):
            for (da, db), want in _PROMO.items():
                # subtraction is undefined for bool in torch; skip bool pairs for sub.
                if "bool" not in (da, db):
                    self.assertEqual(self._binop_dtype(da, db, lambda x, y: x - y), want,
                                     f"{da}-{db} {dev}")
                self.assertEqual(self._binop_dtype(da, db, lambda x, y: x * y), want,
                                 f"{da}*{db} {dev}")
        both_devices(body)

    def test_floordiv_promotes(self):
        # torch '//' follows the standard promotion lattice (unlike '/').
        def body(dev):
            self.assertEqual(self._binop_dtype("int32", "int64", lambda x, y: x // y),
                             "int64", dev)
            self.assertEqual(self._binop_dtype("int8", "int16", lambda x, y: x // y),
                             "int16", dev)
        both_devices(body)

    def test_bitwise_wrapped_scalar_and_nibble_packing_on_cpu(self):
        with jt.flag_scope(use_cuda=0):
            codes = torch.tensor([0, 15, 1, 0, 7, 15, 8, 0, 10, 11, 15, 15],
                                 dtype=torch.uint8, device="cpu")
            packed = ((codes[::2] << 4) | codes[1::2]).unsqueeze(1)
            unpacked = torch.empty(codes.numel(), dtype=torch.int32, device="cpu")
            unpacked[1::2] = packed.reshape(-1) & 0xF
            unpacked[::2] = packed.reshape(-1) >> 4
            self.assertEqual(packed.dtype, torch.uint8)
            self.assertEqual((packed.reshape(-1) >> 4).dtype, torch.uint8)
            self.assertEqual((packed.reshape(-1) & 0xF).dtype, torch.uint8)
            self.assertEqual(unpacked.dtype, torch.int32)
            self.ae(packed.numpy(), [[15], [16], [127], [128], [171], [255]], "pack")
            self.ae(unpacked.numpy(), codes.numpy(), "unpack")

    def test_bitwise_tensor_promotion_and_reflection_on_cpu(self):
        with jt.flag_scope(use_cuda=0):
            values = torch.tensor([128, 2], dtype=torch.uint8, device="cpu")
            shifts = torch.tensor([[1], [2]], dtype=torch.uint8, device="cpu")
            shifted = torch.bitwise_right_shift(values, shifts)
            self.assertEqual(shifted.dtype, torch.uint8)
            self.ae(shifted.numpy(), [[64, 1], [32, 0]], "tensor broadcasting")
            mixed = values | torch.tensor([-1, 1], dtype=torch.int8, device="cpu")
            self.assertEqual(mixed.dtype, torch.int16)
            self.ae(mixed.numpy(), [-1, 3], "signed and unsigned promotion")
            reflected = 128 >> torch.tensor([1, 2], dtype=torch.uint8, device="cpu")
            self.assertEqual(reflected.dtype, torch.uint8)
            self.ae(reflected.numpy(), [64, 32], "wrapped reflected scalar")
            self.ae(torch.bitwise_xor(input=values, other=3).numpy(), [131, 1],
                    "standard function input/other")
            with self.assertRaisesRegex(TypeError, "multiple values"):
                torch.bitwise_and(values, 1, input=values)
            with self.assertRaisesRegex(TypeError, "unexpected keyword"):
                torch.bitwise_and(values, 1, out=values)
            signed = torch.tensor([-4, 2], dtype=torch.int16, device="cpu") >> 1
            self.assertEqual(signed.dtype, torch.int16)
            self.ae(signed.numpy(), [-2, 1], "arithmetic signed right shift")
            bools = torch.tensor([False, True], dtype=torch.bool, device="cpu") ^ True
            self.assertEqual(bools.dtype, torch.bool)
            self.ae(bools.numpy(), [True, False], "boolean XOR")

    def test_bitwise_shift_out_writes_the_supplied_tensor(self):
        def body(dev):
            values = torch.tensor([1, 4], dtype=torch.int16, device=dev)
            shifts = torch.tensor([[1], [2]], dtype=torch.int16, device=dev)
            for name, expected in (
                    ("bitwise_left_shift", [[2, 8], [4, 16]]),
                    ("bitwise_right_shift", [[0, 2], [0, 1]])):
                fn = getattr(torch, name)
                for shape in ((2, 2), (0,)):
                    out = torch.empty(shape, dtype=values.dtype, device=dev)
                    result = fn(input=values, other=shifts, out=out)
                    self.assertIs(result, out)
                    self.assertEqual(result.device, values.device)
                    self.assertEqual(result.dtype, values.dtype)
                    self.assertEqual(tuple(result.shape), (2, 2))
                    self.ae(result.cpu().numpy(), expected, name)
                with self.assertRaises(TypeError):
                    fn(values, shifts, out)
                with self.assertRaises(TypeError):
                    getattr(values, name)(shifts, out=out)
                with self.assertRaises(RuntimeError):
                    fn(values, shifts, out=torch.empty((2, 2), dtype=torch.bool, device=dev))
                self.ae(values.cpu().numpy(), [1, 4], "input retained")

        both_devices(body)

    def test_bitwise_raw_var_and_public_tensor_share_the_placement_rule(self):
        with jt.flag_scope(use_cuda=0):
            native = jt.array([6, 5], dtype="int32")
            tensor = torch.tensor([2, 1], dtype=torch.int32, device="cpu")
            self.assertIs(type(native), jt.Var)
            for result, expected in (
                    (native & tensor, [2, 1]), (tensor | native, [6, 5]),
                    (torch.bitwise_xor(native, tensor), [4, 4]),
                    (native >> tensor, [1, 2]), (tensor << native, [128, 32])):
                self.assertIs(type(result), torch.Tensor)
                self.assertEqual(result.device.type, "cpu")
                self.assertEqual(result.dtype, torch.int32)
                self.ae(result.numpy(), expected, "mixed native and frontend")

    def test_bitwise_native_converters_and_reflection_protocol_on_cpu(self):
        with jt.flag_scope(use_cuda=0):
            values = torch.tensor([128, 2], dtype=torch.uint8, device="cpu")
            other = np.array([15, 6], dtype=np.uint8)
            masked = torch.bitwise_and(values, other)
            self.assertEqual(masked.dtype, torch.uint8)
            self.ae(masked.numpy(), [0, 2], "native ndarray conversion")
            self.ae((values | other).numpy(), [143, 6], "native ndarray operator")
            self.ae(torch.bitwise_xor(values, [1, 2]).numpy(), [129, 0], "native list conversion")
            self.ae(([1, 2] & values).numpy(), [0, 2], "native reflected list operator")

            and_token, shift_token = object(), object()

            class ReflectedOperand:
                def __rand__(self, left):
                    if left is values:
                        return and_token
                    return NotImplemented

                def __rrshift__(self, left):
                    if left is values:
                        return shift_token
                    return NotImplemented

            reflected = ReflectedOperand()
            self.assertIs(values & reflected, and_token)
            self.assertIs(values >> reflected, shift_token)
            with self.assertRaises(TypeError):
                torch.bitwise_and(values, reflected)

    def test_integer_modulo_scalar_follows_divisor_sign(self):
        def body(dev):
            for dtype in ("int32", "int64"):
                values = np.array([-7, -5, -1, 0, 1, 5, 7],
                                  dtype=_NPDT[dtype])
                for divisor in (3, -3):
                    result = torch.tensor(values, device=dev) % divisor
                    self.ae(result.numpy(), np.mod(values, divisor),
                            f"{dtype} % {divisor} {dev}")
                    self.assertEqual(dts(result), dtype)
            large = np.array([2**40 + 7, -(2**40 + 7)], dtype="int64")
            self.ae((torch.tensor(large, device=dev) % 151936).numpy(),
                    np.mod(large, 151936), f"large int64 modulo {dev}")
        both_devices(body)

    def test_truediv_is_float(self):
        # torch '/' ALWAYS yields float (the documented special case). For an
        # integral result_type it lands on the DEFAULT float (float32) regardless of
        # the integer width; for a floating result_type it keeps that float.
        # (jittor natively follows numpy: int64/int32 -> float64, int8/int8 ->
        # float16, float16/int64 -> float64 -- all wrong vs torch.)
        def body(dev):
            # integral pairs -> float32 (NOT float64 / float16)
            for da, db in [("int32", "int32"), ("int64", "int32"), ("int64", "int64"),
                           ("int8", "int8"), ("int32", "int64"), ("uint8", "int32"),
                           ("int16", "int16"), ("bool", "int32")]:
                self.assertEqual(dts(mk(da, (4, 8, 12)) / mk(db, (2, 2, 2))),
                                 "float32", f"{da}/{db} {dev}")
            # floating result_type -> keep that float (float absorbs int, no widen)
            self.assertEqual(dts(mk("float16", (4, 8, 12)) / mk("int64", (2, 2, 2))),
                             "float16", dev)
            self.assertEqual(dts(mk("float32", (4, 8, 12)) / mk("float64", (2, 2, 2))),
                             "float64", dev)
            self.assertEqual(dts(mk("float16", (4, 8, 12)) / mk("float32", (2, 2, 2))),
                             "float32", dev)
            # value sanity: 12/2 == 6.0 in float32
            r = mk("int64", (4, 8, 12)) / mk("int32", (2, 2, 2))
            self.ae(r.numpy(), np.array([2.0, 4.0, 6.0], "float32"), dev)
            # reflected: scalar / int-tensor -> float32
            self.assertEqual(dts(8.0 / mk("int32", (2, 4, 8))), "float32", dev)
        both_devices(body)

    def test_python_scalar_truediv_keeps_a_half_tensor_half(self):
        # A Python scalar joins promotion only from a higher category, so
        # half / 1.0 is half in torch. It came back float32 here: every
        # diffusers ResnetBlock2D ends in `/ self.output_scale_factor`, so a
        # float16 SD UNet silently ran in float32 and then failed SDPA with
        # "query, key and value must have the same dtype".
        def body(dev):
            for name in ("float16", "bfloat16"):
                # numpy has no bfloat16, so not `mk`.
                t = torch.tensor([1.0, 2.0, 4.0], dtype=getattr(torch, name), device=dev)
                self.assertEqual(dts(t / 1.0), name, f"{name}/1.0 {dev}")
                self.assertEqual(dts(t / 2), name, f"{name}/2 {dev}")
                self.assertEqual(dts(2.0 / t), name, f"2.0/{name} {dev}")
                in_place = t.clone()
                in_place /= 2.0
                self.assertEqual(dts(in_place), name, f"{name} /= 2.0 {dev}")
                self.ae((t / 2.0).float().numpy(),
                        np.array([0.5, 1.0, 2.0], "float32"), f"{name} {dev}")
            # The integral case still lands on the default float.
            self.assertEqual(dts(mk("int64", (2, 4)) / 2.0), "float32", dev)
            self.assertEqual(dts(mk("int64", (2, 4)) / 2), "float32", dev)
        both_devices(body)

    def test_python_float_truediv_is_native_and_bit_identical(self):
        # `_fast_binary` builds the widened division `_true_division` builds
        # -- float32 math for half precision, float64 for float32 -- without
        # its Python; the answer has to be the same to the bit.
        from jittor.compat.torch.installers.tensor import method_api
        if getattr(jt.compiler, "has_acl", 0):
            self.skipTest("ACL keeps the divisor in the tensor dtype, on the Python path")
        values = np.random.RandomState(7).randn(257).astype("float32") * 100

        def body(dev):
            for name in ("float16", "bfloat16", "float32", "float64"):
                t = torch.tensor(values, dtype=getattr(torch, name), device=dev)
                for scale in (1.0, 0.28209479177387814, 3.0, -7.5e-3):
                    fast = jt.core._fast_binary(t, scale, 6)
                    self.assertIsNotNone(fast, f"{name} / {scale} {dev}")
                    slow = method_api._true_division(t, scale, "__truediv__")
                    self.assertEqual(dts(fast), name, f"{name} {dev}")
                    np.testing.assert_array_equal(
                        fast.double().numpy(), slow.double().numpy(),
                        err_msg=f"{name} / {scale} {dev}")
        both_devices(body)

    def test_python_float_truediv_preserves_torch_rounding_on_cpu(self):
        # The expected words are PyTorch 2.11's own answer for this input,
        # measured on the reference interpreter. They used to be one ulp away
        # in both directions because this side computed float32 / Python-float
        # in float64 "for 1-ulp parity": torch divides in the tensor's dtype
        # (0 of 20000 values follow the float64 route, 12615 differ from it).
        scale = 0.28209479177387814
        with jt.flag_scope(use_cuda=0):
            source = mk("float32", (0.12345679, 1.2345679, 3.25))
            quotient = (source / scale).numpy()
            reflected = (scale / source).numpy()

        self.assertEqual(dtn(quotient.dtype), "float32")
        self.assertEqual(dtn(reflected.dtype), "float32")
        np.testing.assert_array_equal(
            quotient.view(np.uint32),
            np.array([1054872251, 1082919861, 1094211023], dtype=np.uint32),
        )
        np.testing.assert_array_equal(
            reflected.view(np.uint32),
            np.array([1074937067, 1047132944, 1035060061], dtype=np.uint32),
        )

    def test_mixed_values_correct(self):
        # promotion must not just relabel the dtype -- the VALUES must be the
        # widened arithmetic (numpy is the independent reference).
        def body(dev):
            a = mk("int32", (10, 20, 30)); b = mk("int64", (1, 2, 3))
            self.ae((a + b).numpy(),
                    np.array([10, 20, 30], "int32").astype("int64")
                    + np.array([1, 2, 3], "int64"), dev)
            # float promotion keeps the float arithmetic (ACL does not execute float64 on NPU)
            if not (dev == "cuda" and getattr(jt.compiler, "has_acl", 0)):
                f = mk("float32", (1, 2, 3)); d = mk("float64", (1, 1, 1))
                r = f + d
                self.assertEqual(dts(r), "float64", dev)
                self.ae(r.numpy(), np.array([2.0, 3.0, 4.0], "float64"), dev)
            # int64 * int32 needs int64 range (old jittor overflowed to int32)
            big = (jt.arange(3, dtype="int64") + 1000000)        # [1e6, 1e6+1, 1e6+2]
            m = mk("int32", (1000000, 1000000, 1000000))
            prod = big * m
            self.assertEqual(dts(prod), "int64", dev)
            ref = (np.arange(3, dtype=np.int64) + 1000000) * np.array([1000000] * 3, np.int32)
            self.ae(prod.numpy(), ref, dev)
        both_devices(body)

    def test_reflected_ops_value_and_dtype(self):
        # reflected operators (scalar - tensor, etc.) keep both the right value and
        # the right dtype.
        def body(dev):
            xi = mk("int32", (10, 20, 30))
            self.ae((100 - xi).numpy(), np.array([90, 80, 70], "int32"), dev)
            self.assertEqual(dts(100 - xi), "int32", dev)
            a = mk("int32", (10, 20, 30)); b = mk("int64", (1, 2, 3))
            self.assertEqual(dts(b - a), "int64", dev)
            self.ae((b - a).numpy(), np.array([-9, -18, -27], "int64"), dev)
            xf = mk("float32", (2, 3, 4))
            self.assertEqual(dts(2 ** xf), "float32", dev)
            self.ae((2 ** xf).numpy(), np.array([4.0, 8.0, 16.0], "float32"), dev)
        both_devices(body)

    def test_scalar_promotion_matches_torch(self):
        # Python-scalar promotion through real ops (not just result_type).
        def body(dev):
            xi = mk("int32")
            self.assertEqual(dts(xi + 1), "int32", dev)        # int tensor + py int
            self.assertEqual(dts(xi + 1.0), "float32", dev)    # int tensor + py float
            self.assertEqual(dts(xi * 3), "int32", dev)
            xf = mk("float32")
            self.assertEqual(dts(xf + 1), "float32", dev)      # float tensor + py int
            self.assertEqual(dts(xf * 2), "float32", dev)
        both_devices(body)


# ------------------------------------------------------------------ integer dtype methods

class TestCastMethods(Base):
    # torch's documented per-method target dtype.
    _METHOD = {
        "byte": "uint8", "char": "int8", "short": "int16", "int": "int32",
        "long": "int64", "half": "float16", "float": "float32",
        "double": "float64", "bool": "bool",
    }

    def test_cast_methods_exact_dtype_from_float(self):
        # the classic bug: .long() must be int64 (jittor aliased it to int32).
        def body(dev):
            x = mk("float32", (1.5, 2.5, 3.5))
            for m, want in self._METHOD.items():
                self.assertEqual(dts(getattr(x, m)()), want, f".{m}() {dev}")
        both_devices(body)

    def test_cast_methods_exact_dtype_from_int(self):
        # from an int input the wrong int alias would also surface.
        def body(dev):
            x = mk("int32", (1, 2, 3))
            self.assertEqual(dts(x.long()), "int64", dev)
            self.assertEqual(dts(x.int()), "int32", dev)
            self.assertEqual(dts(x.short()), "int16", dev)
            self.assertEqual(dts(x.byte()), "uint8", dev)
            self.assertEqual(dts(x.char()), "int8", dev)
            self.assertEqual(dts(x.double()), "float64", dev)
            self.assertEqual(dts(x.half()), "float16", dev)
            self.assertEqual(dts(x.float()), "float32", dev)
        both_devices(body)

    def test_long_returns_int64_values(self):
        # value + dtype: float->long truncates toward zero AND lands on int64.
        def body(dev):
            x = mk("float32", (1.9, 2.1, -3.7))
            r = x.long()
            self.assertEqual(dts(r), "int64", dev)
            self.ae(r.numpy(), np.array([1.9, 2.1, -3.7], "float32").astype("int64"), dev)
        both_devices(body)

    def test_bool_method(self):
        def body(dev):
            b = mk("float32", (0.0, 1.0, 2.0)).bool()
            self.assertEqual(dts(b), "bool", dev)
            self.ae(b.numpy(), np.array([False, True, True]), dev)
        both_devices(body)

    def test_dtype_constants(self):
        # torch.long / torch.int / torch.short / torch.byte dtype OBJECTS.
        self.assertEqual(torch.long.name, "int64")
        self.assertEqual(torch.int.name, "int32")
        self.assertEqual(torch.short.name, "int16")
        self.assertEqual(torch.half.name, "float16")
        self.assertEqual(torch.double.name, "float64")
        self.assertEqual(torch.float.name, "float32")


# ------------------------------------------------------------------- .to(dtype) / .type()

class TestToAndType(Base):
    def test_to_dtype(self):
        def body(dev):
            x = mk("float32", (1.5, 2.5, 3.5))
            self.assertEqual(dts(x.to(torch.float64)), "float64", dev)
            self.assertEqual(dts(x.to(torch.int64)), "int64", dev)
            self.assertEqual(dts(x.to(torch.int32)), "int32", dev)
            self.assertEqual(dts(x.to("float64")), "float64", dev)
            self.assertEqual(dts(x.to("torch.int64")), "int64", dev)
            # value: float->int truncates toward zero
            self.ae(x.to(torch.int32).numpy(),
                    np.array([1.5, 2.5, 3.5], "float32").astype("int32"), dev)
        both_devices(body)

    def test_type_with_dtype_casts(self):
        def body(dev):
            x = mk("float32", (1, 2, 3))
            self.assertEqual(dts(x.type(torch.int64)), "int64", dev)
            self.assertEqual(dts(x.type(torch.float64)), "float64", dev)
            # torch also accepts the typed-tensor NAME string.
            self.assertEqual(dts(x.type("torch.LongTensor")), "int64", dev)
            self.assertEqual(dts(x.type("torch.DoubleTensor")), "float64", dev)
        both_devices(body)

    def test_type_no_arg_returns_name(self):
        # torch.Tensor.type() with no argument returns the torch type-name string.
        def body(dev):
            prefix = "torch.cuda." if dev == "cuda" else "torch."
            self.assertEqual(mk("float32").type(), prefix + "FloatTensor", dev)
            self.assertEqual(mk("int64").type(), prefix + "LongTensor", dev)
            self.assertEqual(mk("int32").type(), prefix + "IntTensor", dev)
            self.assertEqual(mk("uint8").type(), prefix + "ByteTensor", dev)
            self.assertEqual(mk("bool").type(), prefix + "BoolTensor", dev)
        both_devices(body)


class TestStringRepetition(unittest.TestCase):
    def test_string_repetition_uses_a_singleton_integer_tensor(self):
        self.assertEqual("ab" * torch.tensor(3), "ababab")
        with self.assertRaisesRegex(TypeError, "single element"):
            "ab" * torch.tensor([1, 2])
        with self.assertRaisesRegex(TypeError, "single element"):
            "ab" * torch.tensor(2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
