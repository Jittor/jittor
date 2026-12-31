import importlib
import unittest

import numpy as np
import torch
import jittor as _native_jittor
from _helpers.common import get_all_device_types


#: NumPy 2 renamed `trapz` to `trapezoid`; the dev pins NumPy 1.26.4, which
#: has only the old name. Same function, same arguments.
_np_trapezoid = getattr(np, "trapezoid", None) or np.trapz


STACKING_NAMES = (
    "vstack", "row_stack", "hstack", "dstack", "column_stack",
)
COMPLEX_NAMES = ("complex", "view_as_complex", "view_as_real")


class TestTorchNumericalFidelity(unittest.TestCase):
    def test_complex_family_is_stable_module_level_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in COMPLEX_NAMES:
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertIs(getattr(torch, name), implementation)
                self.assertEqual(implementation.__module__, numerical.__name__ + '.complex')
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, implementation)
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("device", record.detail)

    def test_complex_family_cpu_round_trip_matches_numpy(self):
        with _native_jittor.flag_scope(use_cuda=0):
            real = torch.tensor([[1.0, -2.0], [3.5, 4.0]])
            imag = torch.tensor([[0.5, 2.0], [-1.5, 0.0]])
            value = torch.complex(real, imag)
            actual = torch.view_as_real(value).numpy()
            expected = np.stack((real.numpy(), imag.numpy()), axis=-1)
            np.testing.assert_array_equal(actual, expected)
            rebuilt = torch.view_as_complex(torch.tensor(expected))
            np.testing.assert_array_equal(
                torch.view_as_real(rebuilt).numpy(), expected)

    def test_polar_is_a_stable_module_level_object_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        self.assertIs(torch.polar, numerical.polar)
        self.assertEqual(numerical.polar.__module__, numerical.__name__ + '.complex')
        record = fidelity.fidelity_of("torch.polar")
        self.assertIs(record.implementation, numerical.polar)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)

    def test_polar_cpu_values_match_numpy(self):
        with _native_jittor.flag_scope(use_cuda=0):
            magnitude = torch.tensor([1.0, 2.0, 0.5])
            phase = torch.tensor([0.0, np.pi / 2, np.pi])
            actual = torch.view_as_real(torch.polar(magnitude, phase)).numpy()
            expected = np.stack(
                (magnitude.numpy() * np.cos(phase.numpy()),
                 magnitude.numpy() * np.sin(phase.numpy())), axis=-1)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_complex_accessors_are_stable_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("real", "imag", "conj", "angle", "is_complex", "abs"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertIs(getattr(torch, name), implementation)
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, implementation)
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("device", record.detail)

    def test_complex_accessors_cpu_values(self):
        with _native_jittor.flag_scope(use_cuda=0):
            real = torch.tensor([1.0, -2.0])
            imag = torch.tensor([0.5, 3.0])
            value = torch.complex(real, imag)
            np.testing.assert_array_equal(torch.real(value).numpy(), real.numpy())
            np.testing.assert_array_equal(torch.imag(value).numpy(), imag.numpy())
            np.testing.assert_array_equal(
                torch.view_as_real(torch.resolve_conj(torch.conj(value))).numpy()[..., 1],
                -imag.numpy())
            np.testing.assert_allclose(
                torch.abs(value).numpy(), np.hypot(real.numpy(), imag.numpy()))
            self.assertTrue(torch.is_complex(value))
            self.assertFalse(torch.is_complex(real))

    def test_signal_family_is_stable_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("hann_window", "stft"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertIs(getattr(torch, name), implementation)
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, implementation)
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("CPU", record.detail)

    def test_kaiser_window_rejects_negative_lengths(self):
        for length in (-1, -3):
            with self.subTest(length=length):
                with self.assertRaisesRegex(RuntimeError, "non-negative window_length"):
                    torch.kaiser_window(length)

    def test_hann_window_cpu_values_match_numpy(self):
        with _native_jittor.flag_scope(use_cuda=0):
            actual = torch.hann_window(5, periodic=False).numpy()
            expected = np.hanning(5).astype(np.float32)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)

    def test_stft_cpu_shape_and_values(self):
        with _native_jittor.flag_scope(use_cuda=0):
            wave = torch.tensor(np.arange(8, dtype=np.float32))
            actual = torch.stft(
                wave, n_fft=4, hop_length=2, center=False,
                return_complex=True).numpy()
            expected = np.stack(
                [np.fft.rfft(np.arange(i, i + 4, dtype=np.float32))
                 for i in (0, 2, 4)], axis=1)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_equal_is_a_stable_module_level_object_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        self.assertIs(torch.equal, numerical.equal)
        self.assertEqual(numerical.equal.__module__, numerical.__name__ + '.indexing')
        record = fidelity.fidelity_of("torch.equal")
        self.assertIs(record.implementation, numerical.equal)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("shape", record.detail)

    def test_equal_cpu_shape_and_values(self):
        with _native_jittor.flag_scope(use_cuda=0):
            a = torch.tensor([[1, 2], [3, 4]])
            b = torch.tensor([[1, 2], [3, 4]])
            c = torch.tensor([[1, 2, 3], [4, 5, 6]])
            self.assertIs(torch.equal(a, b), True)
            self.assertIs(torch.equal(a, a + 1), False)
            self.assertIs(torch.equal(a, c), False)
            self.assertIs(torch.equal(torch.tensor([]), torch.tensor([])), True)

    def test_kron_logsumexp_are_stable_module_level_objects(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("kron", "logsumexp"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertIs(getattr(torch, name), implementation)
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, implementation)
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("CPU", record.detail)

    def test_kron_logsumexp_cpu_values_match_numpy(self):
        with _native_jittor.flag_scope(use_cuda=0):
            a = torch.tensor([[1.0, 2.0]])
            b = torch.tensor([[3.0], [4.0]])
            np.testing.assert_array_equal(
                torch.kron(a, b).numpy(), np.kron(a.numpy(), b.numpy()))
            values = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
            actual = torch.logsumexp(torch.tensor(values), dim=1).numpy()
            expected = np.log(np.exp(values).sum(axis=1))
            np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_all_any_are_stable_module_level_objects_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("all", "any"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertIs(getattr(torch, name), implementation)
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, implementation)
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("keepdims", record.detail)

    def test_all_any_cpu_values_and_keepdims(self):
        with _native_jittor.flag_scope(use_cuda=0):
            values = torch.tensor([[1, 1], [1, 0]])
            self.assertTrue(bool(torch.all(torch.tensor([[1, 1]])).item()))
            self.assertFalse(bool(torch.all(values == 0).item()))
            all_rows = torch.all(values, axis=1, keepdims=True).numpy()
            any_rows = torch.any(values, dim=1, keepdim=True).numpy()
            np.testing.assert_array_equal(all_rows, np.array([[True], [False]]))
            np.testing.assert_array_equal(any_rows, np.array([[True], [True]]))

    def test_tensor_split_take_are_stable_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("tensor_split", "take"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertIs(getattr(torch, name), implementation)
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, implementation)
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)

    def test_tensor_split_take_cpu_values(self):
        with _native_jittor.flag_scope(use_cuda=0):
            values = np.arange(10, dtype=np.float32).reshape(2, 5)
            tensor = torch.tensor(values)
            parts = torch.tensor_split(tensor, 3, dim=1)
            expected = np.array_split(values, 3, axis=1)
            for actual, reference in zip(parts, expected):
                np.testing.assert_array_equal(actual.numpy(), reference)
            index = torch.tensor([0, 4, 7], dtype=torch.int32)
            np.testing.assert_array_equal(
                torch.take(tensor, index).numpy(), values.reshape(-1)[[0, 4, 7]])

    def test_index_copy_is_stable_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        self.assertIs(torch.index_copy, numerical.index_copy)
        record = fidelity.fidelity_of("torch.index_copy")
        self.assertIs(record.implementation, numerical.index_copy)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)

    def test_index_copy_inplace_is_stable_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        self.assertIs(torch.index_copy_, numerical.index_copy_)
        record = fidelity.fidelity_of("torch.index_copy_")
        self.assertIs(record.implementation, numerical.index_copy_)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)

    def test_index_copy_cpu_values_and_non_inplace_behavior(self):
        with _native_jittor.flag_scope(use_cuda=0):
            base = torch.tensor([[1, 2], [3, 4], [5, 6]])
            source = torch.tensor([[10, 20], [30, 40]])
            index = torch.tensor([0, 2], dtype=torch.int32)
            actual = torch.index_copy(base, 0, index, source)
            np.testing.assert_array_equal(
                actual.numpy(), np.array([[10, 20], [3, 4], [30, 40]]))
            np.testing.assert_array_equal(base.numpy(), np.array([[1, 2], [3, 4], [5, 6]]))

    def test_index_copy_inplace_cpu_values(self):
        with _native_jittor.flag_scope(use_cuda=0):
            base = torch.tensor([[1, 2], [3, 4], [5, 6]])
            source = torch.tensor([[10, 20], [30, 40]])
            index = torch.tensor([0, 2], dtype=torch.int32)
            result = torch.index_copy_(base, 0, index, source)
            self.assertIs(result, base)
            np.testing.assert_array_equal(
                base.numpy(), np.array([[10, 20], [3, 4], [30, 40]]))

    def test_index_put_is_stable_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        self.assertIs(torch.index_put, numerical.index_put)
        record = fidelity.fidelity_of("torch.index_put")
        self.assertIs(record.implementation, numerical.index_put)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)

    def test_index_put_inplace_is_stable_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        self.assertIs(torch.index_put_, numerical.index_put_)
        record = fidelity.fidelity_of("torch.index_put_")
        self.assertIs(record.implementation, numerical.index_put_)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)

    def test_index_put_cpu_values_and_non_inplace_behavior(self):
        with _native_jittor.flag_scope(use_cuda=0):
            base = torch.tensor([1, 2, 3, 4])
            index = torch.tensor([1, 3], dtype=torch.int32)
            values = torch.tensor([20, 40])
            actual = torch.index_put(base, (index,), values)
            np.testing.assert_array_equal(actual.numpy(), np.array([1, 20, 3, 40]))
            np.testing.assert_array_equal(base.numpy(), np.array([1, 2, 3, 4]))

    def test_index_put_inplace_cpu_values_and_duplicates(self):
        with _native_jittor.flag_scope(use_cuda=0):
            base = torch.tensor([1, 2, 3, 4])
            index = torch.tensor([1, 3], dtype=torch.int32)
            result = torch.index_put_(base, (index,), torch.tensor([20, 40]))
            self.assertIs(result, base)
            np.testing.assert_array_equal(base.numpy(), np.array([1, 20, 3, 40]))
            dup = torch.tensor([0, 0], dtype=torch.int32)
            torch.index_put_(base, (dup,), torch.tensor([1, 2]), accumulate=True)
            np.testing.assert_array_equal(base.numpy(), np.array([4, 20, 3, 40]))

    def test_vmap_is_stable_and_registered(self):
        numerical = importlib.import_module("jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        self.assertIs(torch.vmap, numerical.vmap)
        record = fidelity.fidelity_of("torch.vmap")
        self.assertIs(record.implementation, numerical.vmap)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)

    def test_vmap_cpu_values(self):
        with _native_jittor.flag_scope(use_cuda=0):
            value = torch.tensor([1.0, 2.0, 3.0])
            mapped = torch.vmap(lambda x: x + 1)(value)
            np.testing.assert_array_equal(mapped.numpy(), np.array([2., 3., 4.]))

    def test_corrcoef_is_stable_and_registered(self):
        tensor_owner = importlib.import_module("jittor.compat.torch.installers.tensor")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        self.assertIs(torch.corrcoef, tensor_owner.corrcoef)
        record = fidelity.fidelity_of("torch.corrcoef")
        self.assertIs(record.implementation, tensor_owner.corrcoef)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)

    def test_corrcoef_cpu_values_match_numpy(self):
        with _native_jittor.flag_scope(use_cuda=0):
            values = np.array([[1., 2., 3.], [2., 4., 8.]], dtype=np.float32)
            np.testing.assert_allclose(
                torch.corrcoef(torch.tensor(values)).numpy(),
                np.corrcoef(values), rtol=1e-6, atol=1e-6)

    def test_reduction_extras_are_stable_module_level_objects(self):
        tensor_owner = importlib.import_module("jittor.compat.torch.installers.tensor")
        for name in ("amax", "amin", "count_nonzero"):
            with self.subTest(name=name):
                implementation = getattr(tensor_owner, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertIs(getattr(torch.Var, name), implementation)
                self.assertEqual(implementation.__module__, tensor_owner.__name__ + ".reductions")
                self.assertEqual(implementation.__name__, name)

    def test_reduction_extras_fidelity_is_queryable_and_conservative(self):
        tensor_owner = importlib.import_module("jittor.compat.torch.installers.tensor")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("amax", "amin", "count_nonzero"):
            with self.subTest(name=name):
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, getattr(tensor_owner, name))
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("native", record.detail)
                self.assertIn("device", record.detail)
                self.assertIn("out", record.detail)

    def test_reduction_extras_cpu_values_and_var_delegates_match_numpy(self):
        values = np.array(
            [[1.0, -5.0, 0.0], [4.0, 2.0, 6.0]], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            full_max = torch.amax(tensor)
            dim_max = torch.amax(tensor, 1, keepdim=True)
            tuple_min = torch.amin(tensor, (0, 1))
            method_min = tensor.amin(0)
            nonzero = torch.count_nonzero(tensor)
            nonzero_dim = tensor.count_nonzero(1)
        np.testing.assert_array_equal(full_max.numpy(), values.max())
        np.testing.assert_array_equal(
            dim_max.numpy(), values.max(axis=1, keepdims=True))
        np.testing.assert_array_equal(tuple_min.numpy(), values.min())
        np.testing.assert_array_equal(method_min.numpy(), values.min(axis=0))
        np.testing.assert_array_equal(
            nonzero.numpy(), np.count_nonzero(values))
        np.testing.assert_array_equal(
            nonzero_dim.numpy(), np.count_nonzero(values, axis=1))

    def test_reduction_extras_keepdims_alias_matches_keepdim(self):
        values = np.arange(12, dtype="float32").reshape(3, 4)
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            alias = torch.amax(tensor, 0, keepdims=True)
        np.testing.assert_array_equal(
            alias.numpy(), values.max(axis=0, keepdims=True))

    def test_nan_family_is_stable_module_level_objects(self):
        tensor_owner = importlib.import_module("jittor.compat.torch.installers.tensor")
        for name in ("nan_to_num", "logaddexp"):
            with self.subTest(name=name):
                implementation = getattr(tensor_owner, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertIs(getattr(torch.Var, name), implementation)
                self.assertEqual(implementation.__module__, tensor_owner.__name__ + ".arithmetic")
                self.assertEqual(implementation.__name__, name)

    def test_nan_family_fidelity_is_queryable_and_conservative(self):
        tensor_owner = importlib.import_module("jittor.compat.torch.installers.tensor")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("nan_to_num", "logaddexp"):
            with self.subTest(name=name):
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, getattr(tensor_owner, name))
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("device", record.detail)
                self.assertIn("out", record.detail)
        self.assertIn(
            "finite", fidelity.fidelity_of("torch.nan_to_num").detail)

    def test_type_accepts_typed_tensor_class(self):
        with _native_jittor.flag_scope(use_cuda=0):
            value = torch.tensor([1.0]).type(torch.BoolTensor)
            self.assertEqual(str(value.dtype), "torch.bool")
            self.assertTrue(bool(value.item()))

    def test_nan_to_num_default_bounds_match_numpy(self):
        values = np.array(
            [1.5, np.nan, np.inf, -np.inf, -2.0], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            actual = torch.nan_to_num(torch.tensor(values)).numpy()
            method = torch.tensor(values).nan_to_num(nan=7.0).numpy()
        np.testing.assert_array_equal(actual, np.nan_to_num(values))
        np.testing.assert_array_equal(method, np.nan_to_num(values, nan=7.0))

    def test_nan_to_num_custom_bounds_preserve_finite_values(self):
        # Custom posinf/neginf only replace +-inf without clamping finite values.
        values = np.array([np.inf, 500.0, 1.0], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            actual = torch.nan_to_num(torch.tensor(values), posinf=100.0).numpy()
        np.testing.assert_array_equal(
            actual, np.array([100.0, 500.0, 1.0], dtype="float32"))

    def test_logaddexp_matches_numpy_and_survives_overflow(self):
        left = np.array([-3.0, 0.0, 700.0], dtype="float32")
        right = np.array([2.0, 0.0, 701.0], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            actual = torch.logaddexp(
                torch.tensor(left), torch.tensor(right)).numpy()
            method = torch.tensor(left).logaddexp(torch.tensor(right)).numpy()
            # exp(700) overflows float32; the max-shifted form is the point.
            overflowing = torch.logaddexp(
                torch.tensor([700.0]), torch.tensor([700.0])).numpy()
        np.testing.assert_allclose(actual, np.logaddexp(left, right), rtol=1e-6)
        np.testing.assert_allclose(method, np.logaddexp(left, right), rtol=1e-6)
        np.testing.assert_allclose(
            overflowing, [700.0 + np.log(2.0)], rtol=1e-6)

    def test_unary_math_family_is_one_stable_module_level_object_each(self):
        core = importlib.import_module("jittor.compat.torch.installers.core")
        for name in ("sign", "trunc", "exp2", "log10"):
            with self.subTest(name=name):
                implementation = getattr(core, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertIs(getattr(torch.Var, name), implementation)
                self.assertEqual(implementation.__module__, core.__name__)
                self.assertEqual(implementation.__name__, name)
        # frac is a Tensor method only; Torch's module-level torch.frac is not
        # published by this layer, so it is registered under torch.Tensor.frac.
        self.assertIs(torch.Var.frac, core.frac)

    def test_unary_math_family_fidelity_is_queryable_and_conservative(self):
        core = importlib.import_module("jittor.compat.torch.installers.core")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        registered = {
            "torch.sign": core.sign,
            "torch.trunc": core.trunc,
            "torch.Tensor.frac": core.frac,
            "torch.exp2": core.exp2,
            "torch.log10": core.log10,
        }
        for api, implementation in registered.items():
            with self.subTest(api=api):
                record = fidelity.fidelity_of(api)
                self.assertIs(record.implementation, implementation)
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("dtype", record.detail)
                self.assertIn("device", record.detail)
                self.assertIn("out", record.detail)

    def test_sign_preserves_the_integer_dtype_like_torch(self):
        """The function form used to return float32 while the method kept int32.

        Real Torch 2.12 returns int32 for both, and ``torch.sign`` and
        ``Tensor.sign`` are the same computation there. Two copies of this op
        lived in installers/core.py and installers/tensor.py, so the value was
        right and the dtype was silently wrong depending on which spelling the
        caller used.
        """
        values = np.array([-3, 0, 5], dtype="int32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            functional = torch.sign(tensor)
            method = tensor.sign()
        self.assertEqual(str(functional.dtype), "torch.int32")
        self.assertEqual(str(method.dtype), "torch.int32")
        np.testing.assert_array_equal(functional.numpy(), np.sign(values))
        np.testing.assert_array_equal(method.numpy(), np.sign(values))

    def test_unary_math_family_cpu_values_match_numpy(self):
        values = np.array([-2.5, -0.5, 0.0, 0.5, 3.25], dtype="float32")
        positive = np.array([0.5, 1.0, 100.0], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            actual_sign = torch.sign(tensor).numpy()
            actual_trunc = torch.trunc(tensor).numpy()
            actual_frac = tensor.frac().numpy()
            actual_exp2 = torch.exp2(tensor).numpy()
            actual_log10 = torch.log10(torch.tensor(positive)).numpy()
        np.testing.assert_array_equal(actual_sign, np.sign(values))
        np.testing.assert_array_equal(actual_trunc, np.trunc(values))
        np.testing.assert_allclose(
            actual_frac, values - np.trunc(values), rtol=0, atol=1e-7)
        np.testing.assert_allclose(actual_exp2, np.exp2(values), rtol=1e-6)
        np.testing.assert_allclose(
            actual_log10, np.log10(positive), rtol=1e-6)

    def test_sign_maps_nan_to_zero_like_torch(self):
        with _native_jittor.flag_scope(use_cuda=0):
            actual = torch.sign(torch.tensor([np.nan, -1.0, 1.0])).numpy()
        np.testing.assert_array_equal(actual, np.array([0.0, -1.0, 1.0]))

    def test_broadcast_shapes_is_stable_and_registered(self):
        tensor_owner = importlib.import_module("jittor.compat.torch.installers.tensor")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        self.assertIs(torch.broadcast_shapes, tensor_owner.broadcast_shapes)
        record = fidelity.fidelity_of("torch.broadcast_shapes")
        self.assertIs(record.implementation, tensor_owner.broadcast_shapes)

    def test_broadcast_shapes_matches_numpy(self):
        self.assertEqual(tuple(torch.broadcast_shapes((2, 1), (1, 3))), (2, 3))

    def test_autocast_is_a_stable_module_level_object_and_registered(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        self.assertIs(torch.autocast, numerical.autocast)
        record = fidelity.fidelity_of("torch.autocast")
        self.assertIs(record.implementation, numerical.autocast)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)

    def test_autocast_cpu_context_restores_state(self):
        """A cpu region turns cpu autocast on, and nothing else.

        ``is_autocast_enabled()`` with no argument is the *cuda* question --
        that is what torch answers, and it was verified against torch 2.13:
        inside ``with torch.autocast("cpu")`` the bare call returns False while
        ``is_autocast_enabled("cpu")`` returns True. This used to assert the
        bare call was True, which passed only while the shim ignored the device
        argument and answered one global flag for every backend.
        """
        self.assertFalse(torch.is_autocast_enabled())
        self.assertFalse(torch.is_autocast_enabled("cpu"))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            self.assertTrue(torch.is_autocast_cpu_enabled())
            self.assertIs(torch.get_autocast_dtype("cpu"), torch.bfloat16)
            # cuda is untouched: asking for one device must not enable another.
            self.assertFalse(torch.is_autocast_enabled())
        self.assertFalse(torch.is_autocast_enabled())
        self.assertFalse(torch.is_autocast_enabled("cpu"))

    def test_eye_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertIs(torch.eye, numerical.eye)

    def test_eye_fidelity_is_queryable(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.eye")
        self.assertIs(record.implementation, numerical.eye)
        self.assertEqual(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)

    def test_eye_cpu_values_and_dtype(self):
        with _native_jittor.flag_scope(use_cuda=0):
            actual = torch.eye(2, 3, dtype=torch.float64)
            np.testing.assert_array_equal(
                actual.numpy(), np.eye(2, 3, dtype=np.float64))

    def test_stacking_is_stable_module_level_and_keeps_public_identity(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        for name in STACKING_NAMES:
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertEqual(implementation.__module__, numerical.__name__ + '.shape')
                self.assertEqual(implementation.__name__, name)

    def test_stacking_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in STACKING_NAMES:
            with self.subTest(name=name):
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, getattr(numerical, name))
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("device", record.detail)
                self.assertIn("out", record.detail)

    def test_stacking_cpu_1d_matches_numpy(self):
        with _native_jittor.flag_scope(use_cuda=0):
            a = torch.tensor([1.0, 2.0, 3.0])
            b = torch.tensor([4.0, 5.0, 6.0])
            np_a = np.array([1.0, 2.0, 3.0])
            np_b = np.array([4.0, 5.0, 6.0])
            np.testing.assert_array_equal(
                torch.vstack([a, b]).numpy(), np.vstack([np_a, np_b]))
            # `row_stack` is the name under test, not the reference: numpy's own
            # alias is deprecated (2.2: "Use np.vstack directly") and already
            # gone by 2.5, while pyproject only bounds `numpy<3.0`. Referring to
            # np.row_stack made this case red for a numpy version choice.
            np.testing.assert_array_equal(
                torch.row_stack([a, b]).numpy(), np.vstack([np_a, np_b]))
            np.testing.assert_array_equal(
                torch.hstack([a, b]).numpy(), np.hstack([np_a, np_b]))
            np.testing.assert_array_equal(
                torch.dstack([a, b]).numpy(), np.dstack([np_a, np_b]))
            np.testing.assert_array_equal(
                torch.column_stack([a, b]).numpy(),
                np.column_stack([np_a, np_b]))

    def test_stacking_cpu_2d_and_mixed_inputs_match_numpy(self):
        with _native_jittor.flag_scope(use_cuda=0):
            a = torch.tensor([[1.0, 2.0, 3.0]])
            b = torch.tensor([[4.0, 5.0, 6.0]])
            one_d = torch.tensor([7.0, 8.0, 9.0])
            np_a = np.array([[1.0, 2.0, 3.0]])
            np_b = np.array([[4.0, 5.0, 6.0]])
            np_one_d = np.array([7.0, 8.0, 9.0])
            np.testing.assert_array_equal(
                torch.vstack([a, b]).numpy(), np.vstack([np_a, np_b]))
            np.testing.assert_array_equal(
                torch.hstack([a, b]).numpy(), np.hstack([np_a, np_b]))
            np.testing.assert_array_equal(
                torch.dstack([a, b]).numpy(), np.dstack([np_a, np_b]))
            np.testing.assert_array_equal(
                torch.column_stack([a, b]).numpy(),
                np.column_stack([np_a, np_b]))
            np.testing.assert_array_equal(
                torch.vstack([one_d, a]).numpy(),
                np.vstack([np_one_d, np_a]))

    def test_movedim_and_moveaxis_are_stable_module_level_objects(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        for name in ("movedim", "moveaxis"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertEqual(implementation.__module__, numerical.__name__ + '.shape')
                self.assertEqual(implementation.__name__, name)

    def test_movedim_and_moveaxis_fidelity_is_queryable(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("movedim", "moveaxis"):
            with self.subTest(name=name):
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, getattr(numerical, name))
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("device", record.detail)
                self.assertIn("out", record.detail)

    def test_movedim_cpu_positive_and_negative_single_axis_matches_numpy(self):
        values = np.arange(24).reshape(2, 3, 4).astype("float32")
        with _native_jittor.flag_scope(use_cuda=0):
            actual = torch.movedim(torch.tensor(values), 0, 2).numpy()
            negative = torch.movedim(torch.tensor(values), -1, 0).numpy()
        np.testing.assert_array_equal(actual, np.moveaxis(values, 0, 2))
        np.testing.assert_array_equal(negative, np.moveaxis(values, -1, 0))

    def test_moveaxis_cpu_multi_axis_matches_numpy(self):
        values = np.arange(24).reshape(2, 3, 4).astype("float32")
        with _native_jittor.flag_scope(use_cuda=0):
            actual = torch.moveaxis(
                torch.tensor(values), (0, 1), (2, 0)).numpy()
        np.testing.assert_array_equal(
            actual, np.moveaxis(values, (0, 1), (2, 0)))

    def test_movedim_var_methods_use_the_family_internal_implementation(self):
        values = np.arange(24).reshape(2, 3, 4).astype("float32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            actual = tensor.movedim(0, 2).numpy()
            negative = tensor.moveaxis(-1, 0).numpy()
        np.testing.assert_array_equal(actual, np.moveaxis(values, 0, 2))
        np.testing.assert_array_equal(negative, np.moveaxis(values, -1, 0))

    def test_shape_helpers_are_stable_module_level_objects(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        for name in ("unflatten", "swapaxes", "swapdims", "ravel"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertEqual(implementation.__module__, numerical.__name__ + '.shape')
                self.assertEqual(implementation.__name__, name)

    def test_shape_helpers_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("unflatten", "swapaxes", "swapdims", "ravel"):
            with self.subTest(name=name):
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, getattr(numerical, name))
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("device", record.detail)
                self.assertIn("out", record.detail)

    def test_shape_helpers_cpu_match_numpy(self):
        values = np.arange(24).reshape(2, 3, 4).astype("float32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            flat_tensor = tensor.reshape(2, 12)
            unflattened = torch.unflatten(flat_tensor, 1, (3, 4))
            swapped = torch.swapaxes(tensor, 0, -1)
            swapdim_alias = torch.swapdims(tensor, 0, 2)
            flattened = torch.ravel(tensor)
        np.testing.assert_array_equal(
            unflattened.numpy(), values.reshape(2, 3, 4))
        np.testing.assert_array_equal(
            swapped.numpy(), np.swapaxes(values, 0, -1))
        np.testing.assert_array_equal(
            swapdim_alias.numpy(), np.swapaxes(values, 0, 2))
        np.testing.assert_array_equal(flattened.numpy(), values.ravel())
        np.testing.assert_array_equal(
            flat_tensor.unflatten(1, (3, 4)).numpy(), values)
        np.testing.assert_array_equal(
            tensor.swapdims(0, 2).numpy(), np.swapaxes(values, 0, 2))
        np.testing.assert_array_equal(tensor.ravel().numpy(), values.ravel())

    def test_elementwise_sign_family_is_stable_module_level_objects(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        for name in ("copysign", "xlogy", "heaviside", "signbit"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertEqual(implementation.__module__, numerical.__name__ + '.elementwise')
                self.assertEqual(implementation.__name__, name)

    def test_elementwise_sign_family_fidelity_is_queryable(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("copysign", "xlogy", "heaviside", "signbit"):
            with self.subTest(name=name):
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, getattr(numerical, name))
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("device", record.detail)
                self.assertIn("out", record.detail)

    def test_elementwise_sign_family_cpu_copysign_and_xlogy_matches_numpy(self):
        magnitude = np.array([1.0, 2.0, 3.0], dtype="float32")
        signs = np.array([-1.0, 0.0, 1.0], dtype="float32")
        x_values = np.array([1.0, 2.0, 0.0], dtype="float32")
        y_values = np.array([2.0, 3.0, 0.0], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            actual_sign = torch.copysign(
                torch.tensor(magnitude), torch.tensor(signs)).numpy()
            actual_xlogy = torch.xlogy(
                torch.tensor(x_values), torch.tensor(y_values)).numpy()
            method_sign = torch.tensor(magnitude).copysign(torch.tensor(signs)).numpy()
        np.testing.assert_array_equal(actual_sign, np.copysign(magnitude, signs))
        with np.errstate(divide="ignore", invalid="ignore"):
            expected_xlogy = np.where(
                x_values == 0, 0.0, x_values * np.log(y_values))
        np.testing.assert_allclose(actual_xlogy, expected_xlogy, rtol=1e-6)
        np.testing.assert_array_equal(method_sign, np.copysign(magnitude, signs))

    def test_elementwise_sign_family_cpu_heaviside_and_signbit_matches_numpy(self):
        values = np.array([-1.0, 0.0, 2.0], dtype="float32")
        steps = np.array([3.0, 4.0, 5.0], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            actual_step = torch.heaviside(
                torch.tensor(values), torch.tensor(steps)).numpy()
            actual_signbit = torch.signbit(torch.tensor(values)).numpy()
            method_step = torch.tensor(values).heaviside(torch.tensor(steps)).numpy()
            method_signbit = torch.tensor(values).signbit().numpy()
        np.testing.assert_array_equal(actual_step, np.heaviside(values, steps))
        np.testing.assert_array_equal(actual_signbit, np.signbit(values))
        np.testing.assert_array_equal(method_step, np.heaviside(values, steps))
        np.testing.assert_array_equal(method_signbit, np.signbit(values))

    def test_matrix_family_is_stable_module_level_objects(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        for name in ("trace", "diag_embed", "diagflat"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertEqual(implementation.__module__, numerical.__name__ + '.linalg')
                self.assertEqual(implementation.__name__, name)

    def test_matrix_family_fidelity_is_queryable(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("trace", "diag_embed", "diagflat"):
            with self.subTest(name=name):
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, getattr(numerical, name))
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("device", record.detail)
                self.assertIn("out", record.detail)

    def test_matrix_family_cpu_trace_and_diag_embed_match_numpy(self):
        matrix = np.arange(9).reshape(3, 3).astype("float32")
        rows = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            actual_trace = torch.trace(torch.tensor(matrix)).numpy()
            actual_embed = torch.diag_embed(torch.tensor(rows)).numpy()
        np.testing.assert_array_equal(actual_trace, np.trace(matrix))
        np.testing.assert_array_equal(
            actual_embed, np.stack([np.diag(row) for row in rows]))

    def test_matrix_family_cpu_diagflat_and_var_methods_match_numpy(self):
        values = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
        rows = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            actual_diagflat = torch.diagflat(tensor).numpy()
            actual_trace = torch.tensor(values).trace().numpy()
            actual_embed = torch.tensor(rows).diag_embed().numpy()
        np.testing.assert_array_equal(actual_diagflat, np.diagflat(values))
        np.testing.assert_array_equal(actual_trace, np.trace(values))
        np.testing.assert_array_equal(
            actual_embed, np.stack([np.diag(row) for row in rows]))

    def test_float_power_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.float_power))
        self.assertIs(torch.float_power, numerical.float_power)
        self.assertEqual(numerical.float_power.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical.float_power.__name__, "float_power")

    def test_float_power_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.float_power")
        self.assertIs(record.implementation, numerical.float_power)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)
        self.assertIn("out", record.detail)

    def test_float_power_cpu_matches_numpy_values_and_float64_dtype(self):
        base = np.array([1.5, 2.0, 3.0], dtype="float32")
        exponent = np.array([2.0, 0.5, 3.0], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            actual_scalar = torch.float_power(torch.tensor(base), 2.0)
            actual_tensor = torch.float_power(
                torch.tensor(base), torch.tensor(exponent))
            actual_method = torch.tensor(base).float_power(2.0)
        np.testing.assert_allclose(
            actual_scalar.numpy(), np.float_power(base, 2.0), rtol=1e-6)
        np.testing.assert_allclose(
            actual_tensor.numpy(), np.float_power(base, exponent), rtol=1e-6)
        np.testing.assert_allclose(
            actual_method.numpy(), np.float_power(base, 2.0), rtol=1e-6)
        self.assertEqual(str(actual_scalar.dtype), "torch.float64")
        self.assertEqual(str(actual_tensor.dtype), "torch.float64")

    def test_close_family_is_stable_module_level_objects(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        for name in ("isclose", "allclose"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertEqual(implementation.__module__, numerical.__name__ + '.elementwise')
                self.assertEqual(implementation.__name__, name)

    def test_close_family_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("isclose", "allclose"):
            with self.subTest(name=name):
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, getattr(numerical, name))
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("device", record.detail)
                self.assertIn("out", record.detail)

    def test_close_family_cpu_values_equal_nan_and_allclose_bool(self):
        left = np.array([1.0, 2.0, np.nan], dtype="float32")
        right = np.array([1.0, 2.00001, np.nan], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            actual = torch.isclose(
                torch.tensor(left), torch.tensor(right), equal_nan=True).numpy()
            all_false = torch.allclose(
                torch.tensor(left), torch.tensor(right), equal_nan=False)
            all_true = torch.allclose(
                torch.tensor(left), torch.tensor(right), equal_nan=True)
        np.testing.assert_array_equal(actual, np.isclose(left, right, equal_nan=True))
        self.assertIs(type(all_false), bool)
        self.assertIs(type(all_true), bool)
        self.assertEqual(all_false, np.allclose(left, right, equal_nan=False))
        self.assertEqual(all_true, np.allclose(left, right, equal_nan=True))

    def test_pairwise_search_family_is_stable_module_level_objects(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        for name in ("cdist", "bucketize"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertEqual(implementation.__module__, numerical.__name__ + '.distance')
                self.assertEqual(implementation.__name__, name)

    def test_pairwise_search_family_fidelity_is_queryable(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("cdist", "bucketize"):
            with self.subTest(name=name):
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, getattr(numerical, name))
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("device", record.detail)
                self.assertIn("out", record.detail)

    def test_pairwise_search_family_cpu_cdist_p1_p2_matches_numpy(self):
        left = np.array([[0.0, 1.0], [2.0, 3.0]], dtype="float32")
        right = np.array([[1.0, 1.0], [4.0, 5.0], [-1.0, 2.0]], dtype="float32")
        delta = left[:, None, :] - right[None, :, :]
        with _native_jittor.flag_scope(use_cuda=0):
            actual_p1 = torch.cdist(
                torch.tensor(left), torch.tensor(right), p=1).numpy()
            actual_p2 = torch.cdist(
                torch.tensor(left), torch.tensor(right), p=2).numpy()
        np.testing.assert_allclose(
            actual_p1, np.abs(delta).sum(axis=-1), rtol=1e-6)
        np.testing.assert_allclose(
            actual_p2, np.sqrt((delta * delta).sum(axis=-1)), rtol=1e-6)

    def test_pairwise_search_family_cpu_bucketize_sides_match_numpy(self):
        with _native_jittor.flag_scope(use_cuda=0):
            self._assert_bucketize_sides_and_widths('cpu')

    def test_pairwise_search_family_cuda_bucketize_sides_match_numpy(self):
        if 'cuda' not in get_all_device_types():
            self.skipTest('CUDA is not selected or unavailable')
        with _native_jittor.flag_scope(use_cuda=1):
            self._assert_bucketize_sides_and_widths('cuda')

    def _assert_bucketize_sides_and_widths(self, device):
        boundaries = np.array([1.0, 3.0, 4.0], dtype="float32")
        for dtype in ("float32", "float64", "int64"):
            for shape in ((4,), (2, 2)):
                values = np.array([0, 1, 3, 5], dtype=dtype).reshape(shape)
                for right in (False, True):
                    for out_int32 in (False, True):
                        with self.subTest(dtype=dtype, shape=shape,
                                          right=right, out_int32=out_int32):
                            actual = torch.bucketize(
                                torch.tensor(values, device=device),
                                torch.tensor(boundaries, device=device),
                                right=right, out_int32=out_int32)
                            expected = np.searchsorted(
                                boundaries, values, side="right" if right else "left")
                            self.assertEqual(actual.device.type, device)
                            np.testing.assert_array_equal(actual.cpu().numpy(), expected)
                            self.assertEqual(
                                actual.dtype, torch.int32 if out_int32 else torch.int64)

    def test_nan_reduction_family_is_stable_module_level_objects(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        for name in ("nansum", "nanmean"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertEqual(implementation.__module__, numerical.__name__ + '.reductions')
                self.assertEqual(implementation.__name__, name)

    def test_nan_reduction_family_fidelity_is_queryable(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("nansum", "nanmean"):
            with self.subTest(name=name):
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, getattr(numerical, name))
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("device", record.detail)
                self.assertIn("out", record.detail)

    def test_nan_reduction_family_cpu_full_and_dim_keepdim_matches_numpy(self):
        values = np.array([[1.0, np.nan, 3.0], [np.nan, 5.0, 6.0]], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            actual_sum = torch.nansum(torch.tensor(values)).numpy()
            actual_mean = torch.nanmean(torch.tensor(values)).numpy()
            sum_dim = torch.nansum(
                torch.tensor(values), dim=0, keepdim=True).numpy()
            mean_dim = torch.nanmean(
                torch.tensor(values), dim=1, keepdim=False).numpy()
        np.testing.assert_allclose(actual_sum, np.nansum(values), rtol=1e-6)
        np.testing.assert_allclose(actual_mean, np.nanmean(values), rtol=1e-6)
        np.testing.assert_allclose(
            sum_dim, np.nansum(values, axis=0, keepdims=True), rtol=1e-6)
        np.testing.assert_allclose(
            mean_dim, np.nanmean(values, axis=1), rtol=1e-6)

    def test_nan_reduction_family_var_methods_keep_nan_count(self):
        values = np.array([[1.0, np.nan, 3.0], [np.nan, 5.0, 6.0]], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            actual_sum = tensor.nansum(dim=0).numpy()
            actual_mean = tensor.nanmean(dim=1, keepdim=True).numpy()
        np.testing.assert_allclose(actual_sum, np.nansum(values, axis=0), rtol=1e-6)
        np.testing.assert_allclose(
            actual_mean, np.nanmean(values, axis=1, keepdims=True), rtol=1e-6)

    def test_aminmax_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.aminmax))
        self.assertIs(torch.aminmax, numerical.aminmax)
        self.assertEqual(numerical.aminmax.__module__, numerical.__name__ + '.reductions')
        self.assertEqual(numerical.aminmax.__name__, "aminmax")

    def test_aminmax_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.aminmax")
        self.assertIs(record.implementation, numerical.aminmax)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)
        self.assertIn("out", record.detail)

    def test_aminmax_cpu_full_dim_keepdim_and_var_match_numpy(self):
        values = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            full = torch.aminmax(tensor)
            dim = torch.aminmax(tensor, dim=1, keepdim=True)
            method = tensor.aminmax(dim=0)
        self.assertEqual(tuple(full.min.shape), ())
        self.assertEqual(tuple(full.max.shape), ())
        np.testing.assert_array_equal(full.min.numpy(), np.asarray(values.min()))
        np.testing.assert_array_equal(full.max.numpy(), np.asarray(values.max()))
        np.testing.assert_array_equal(
            dim.min.numpy(), np.min(values, axis=1, keepdims=True))
        np.testing.assert_array_equal(
            dim.max.numpy(), np.max(values, axis=1, keepdims=True))
        np.testing.assert_array_equal(method.min.numpy(), np.min(values, axis=0))
        np.testing.assert_array_equal(method.max.numpy(), np.max(values, axis=0))

    def test_pdist_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.pdist))
        self.assertIs(torch.pdist, numerical.pdist)
        self.assertEqual(numerical.pdist.__module__, numerical.__name__ + '.distance')
        self.assertEqual(numerical.pdist.__name__, "pdist")

    def test_pdist_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.pdist")
        self.assertIs(record.implementation, numerical.pdist)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)
        self.assertIn("out", record.detail)

    def test_pdist_cpu_p1_p2_shape_and_var_method_match_numpy(self):
        values = np.array(
            [[0.0, 1.0], [2.0, 3.0], [4.0, 1.0], [1.0, 5.0]],
            dtype="float32")
        expected_p1 = np.array([
            np.abs(values[i] - values[j]).sum()
            for i in range(len(values)) for j in range(i + 1, len(values))])
        expected_p2 = np.array([
            np.linalg.norm(values[i] - values[j])
            for i in range(len(values)) for j in range(i + 1, len(values))])
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            actual_p1 = torch.pdist(tensor, p=1)
            actual_p2 = torch.pdist(tensor, p=2)
            actual_method = tensor.pdist(p=2)
        self.assertEqual(tuple(actual_p1.shape), (6,))
        np.testing.assert_allclose(actual_p1.numpy(), expected_p1, rtol=1e-6)
        np.testing.assert_allclose(actual_p2.numpy(), expected_p2, rtol=1e-6)
        np.testing.assert_allclose(actual_method.numpy(), expected_p2, rtol=1e-6)

    def test_logcumsumexp_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.logcumsumexp))
        self.assertIs(torch.logcumsumexp, numerical.logcumsumexp)
        self.assertEqual(
            numerical.logcumsumexp.__module__, numerical.__name__ + '.reductions')
        self.assertEqual(numerical.logcumsumexp.__name__, "logcumsumexp")

    def test_logcumsumexp_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.logcumsumexp")
        self.assertIs(record.implementation, numerical.logcumsumexp)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)
        self.assertIn("out", record.detail)

    def test_logcumsumexp_cpu_1d_2d_dims_and_var_method_match_numpy(self):
        values_1d = np.array([-1.0, 0.5, 2.0], dtype="float32")
        values_2d = np.array(
            [[-1.0, 0.5, 2.0], [1.5, -0.5, 3.0]], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            one_d = torch.logcumsumexp(torch.tensor(values_1d), 0).numpy()
            two_d = torch.logcumsumexp(torch.tensor(values_2d), 1).numpy()
            method = torch.tensor(values_2d).logcumsumexp(0).numpy()
        np.testing.assert_allclose(
            one_d, np.log(np.cumsum(np.exp(values_1d))), rtol=1e-5)
        np.testing.assert_allclose(
            two_d, np.log(np.cumsum(np.exp(values_2d), axis=1)), rtol=1e-5)
        np.testing.assert_allclose(
            method, np.log(np.cumsum(np.exp(values_2d), axis=0)), rtol=1e-5)

    def test_quantile_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.quantile))
        self.assertIs(torch.quantile, numerical.quantile)
        self.assertEqual(numerical.quantile.__module__, numerical.__name__ + '.reductions')
        self.assertEqual(numerical.quantile.__name__, "quantile")

    def test_quantile_fidelity_is_queryable_and_cpu_only(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.quantile")
        self.assertIs(record.implementation, numerical.quantile)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("NumPy CPU", record.detail)
        self.assertIn("device", record.detail)

    def test_quantile_cpu_q_values_dim_keepdim_match_numpy(self):
        values = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            actual = [torch.quantile(tensor, q).numpy() for q in (0.0, 0.5, 1.0)]
            dim = torch.quantile(tensor, 0.5, dim=1, keepdim=True).numpy()
            dim_no_keep = torch.quantile(tensor, 0.5, dim=0).numpy()
            tensor_q = torch.quantile(tensor, torch.tensor(0.5)).numpy()
        for got, q in zip(actual, (0.0, 0.5, 1.0)):
            np.testing.assert_allclose(got, np.quantile(values, q), rtol=1e-6)
        np.testing.assert_allclose(
            dim, np.quantile(values, 0.5, axis=1, keepdims=True), rtol=1e-6)
        np.testing.assert_allclose(
            dim_no_keep, np.quantile(values, 0.5, axis=0), rtol=1e-6)
        np.testing.assert_allclose(tensor_q, np.quantile(values, 0.5), rtol=1e-6)
        self.assertEqual(str(tensor_q.dtype), "float32")

    def test_nanquantile_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.nanquantile))
        self.assertIs(torch.nanquantile, numerical.nanquantile)
        self.assertEqual(numerical.nanquantile.__module__, numerical.__name__ + '.reductions')
        self.assertEqual(numerical.nanquantile.__name__, "nanquantile")

    def test_nanquantile_fidelity_is_queryable_and_cpu_only(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.nanquantile")
        self.assertIs(record.implementation, numerical.nanquantile)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("NumPy CPU", record.detail)
        self.assertIn("device", record.detail)

    def test_nanquantile_cpu_nan_q_values_dim_keepdim_match_numpy(self):
        values = np.array([[1.0, np.nan, 3.0], [np.nan, 5.0, 6.0]], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            actual = [torch.nanquantile(tensor, q).numpy()
                      for q in (0.0, 0.5, 1.0)]
            dim = torch.nanquantile(tensor, 0.5, dim=1, keepdim=True).numpy()
            dim_no_keep = torch.nanquantile(tensor, 0.5, dim=0).numpy()
            tensor_q = torch.nanquantile(tensor, torch.tensor(0.5)).numpy()
        for got, q in zip(actual, (0.0, 0.5, 1.0)):
            np.testing.assert_allclose(got, np.nanquantile(values, q), rtol=1e-6)
        np.testing.assert_allclose(
            dim, np.nanquantile(values, 0.5, axis=1, keepdims=True), rtol=1e-6)
        np.testing.assert_allclose(
            dim_no_keep, np.nanquantile(values, 0.5, axis=0), rtol=1e-6)
        np.testing.assert_allclose(tensor_q, np.nanquantile(values, 0.5), rtol=1e-6)
        self.assertEqual(str(tensor_q.dtype), "float32")

    def test_quantile_family_var_methods_share_module_owners(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        values = np.array([[1.0, 5.0, 3.0], [4.0, np.nan, 6.0]], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            quantile = tensor.quantile(0.5, dim=1, keepdim=True)
            nanquantile = tensor.nanquantile(0.5, dim=1, keepdim=True)
        np.testing.assert_allclose(
            quantile.numpy(), np.quantile(values, 0.5, axis=1, keepdims=True),
            equal_nan=True, rtol=1e-6)
        np.testing.assert_allclose(
            nanquantile.numpy(),
            np.nanquantile(values, 0.5, axis=1, keepdims=True), rtol=1e-6)
        self.assertEqual(numerical.quantile.__module__, numerical.__name__ + '.reductions')
        self.assertEqual(numerical.nanquantile.__module__, numerical.__name__ + '.reductions')
        self.assertIs(torch.quantile, numerical.quantile)
        self.assertIs(torch.nanquantile, numerical.nanquantile)

    def test_std_mean_family_is_stable_module_level_objects(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        for name in ("std_mean", "var_mean"):
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertEqual(implementation.__module__, numerical.__name__ + '.reductions')
                self.assertEqual(implementation.__name__, name)

    def test_std_mean_family_fidelity_records_current_limitations(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name in ("std_mean", "var_mean"):
            with self.subTest(name=name):
                record = fidelity.fidelity_of("torch." + name)
                self.assertIs(record.implementation, getattr(numerical, name))
                self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
                self.assertIn("correction", record.detail)
                self.assertIn("keepdim", record.detail)

    def test_std_mean_family_cpu_values_and_tuple_shapes_match_numpy(self):
        values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
        with _native_jittor.flag_scope(use_cuda=0):
            tensor = torch.tensor(values)
            std_full, mean_full = torch.std_mean(tensor)
            var_dim, mean_dim = torch.var_mean(tensor, dim=1)
            std_dim, mean_keep = torch.std_mean(
                tensor, dim=1, keepdim=True)
        self.assertEqual(tuple(std_full.shape), ())
        self.assertEqual(tuple(mean_full.shape), ())
        np.testing.assert_allclose(
            std_full.numpy(), np.std(values, ddof=1), rtol=1e-6)
        np.testing.assert_allclose(
            mean_full.numpy(), np.mean(values), rtol=1e-6)
        np.testing.assert_allclose(
            var_dim.numpy(), np.var(values, axis=1, ddof=1), rtol=1e-6)
        np.testing.assert_allclose(
            mean_dim.numpy(), np.mean(values, axis=1), rtol=1e-6)
        np.testing.assert_allclose(
            std_dim.numpy(), np.std(values, axis=1, ddof=1, keepdims=True), rtol=1e-6)
        np.testing.assert_allclose(
            mean_keep.numpy(), np.mean(values, axis=1, keepdims=True), rtol=1e-6)

    def test_mv_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.mv))
        self.assertIs(torch.mv, numerical.mv)
        self.assertEqual(numerical.mv.__module__, numerical.__name__ + '.linalg')
        self.assertEqual(numerical.mv.__name__, "mv")

    def test_mv_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.mv")
        self.assertIs(record.implementation, numerical.mv)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("out", record.detail)
        self.assertIn("device", record.detail)

    def test_mv_cpu_value_out_identity_and_var_delegate_match_numpy(self):
        matrix = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
        vector = np.array([2.0, -1.0], dtype="float32")
        expected = np.matmul(matrix, vector)
        with _native_jittor.flag_scope(use_cuda=0):
            matrix_tensor = torch.tensor(matrix)
            vector_tensor = torch.tensor(vector)
            actual = torch.mv(matrix_tensor, vector_tensor)
            out = torch.zeros(2)
            returned = torch.mv(matrix_tensor, vector_tensor, out=out)
            method = matrix_tensor.mv(vector_tensor)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6)
        self.assertIs(returned, out)
        np.testing.assert_allclose(out.numpy(), expected, rtol=1e-6)
        np.testing.assert_allclose(method.numpy(), expected, rtol=1e-6)

    def test_mv_invalid_rank_and_size_raise(self):
        with _native_jittor.flag_scope(use_cuda=0):
            with self.assertRaisesRegex(RuntimeError, "expected a 2-D"):
                torch.mv(torch.ones((1, 2, 3)), torch.ones(3))
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                torch.mv(torch.ones((2, 3)), torch.ones(2))

    def test_addmm_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.addmm))
        self.assertIs(torch.addmm, numerical.addmm)
        self.assertEqual(numerical.addmm.__module__, numerical.__name__ + '.linalg')
        self.assertEqual(numerical.addmm.__name__, "addmm")

    def test_addmm_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.addmm")
        self.assertIs(record.implementation, numerical.addmm)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("alpha", record.detail)
        self.assertIn("device", record.detail)

    def test_addmm_cpu_alpha_beta_and_var_method_match_numpy(self):
        bias = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
        mat1 = np.array([[1.0, 2.0], [0.0, 1.0]], dtype="float32")
        mat2 = np.array([[2.0, 1.0], [3.0, 4.0]], dtype="float32")
        expected_default = bias + np.matmul(mat1, mat2)
        expected_scaled = 0.5 * bias + 2.0 * np.matmul(mat1, mat2)
        with _native_jittor.flag_scope(use_cuda=0):
            bias_tensor = torch.tensor(bias)
            mat1_tensor = torch.tensor(mat1)
            mat2_tensor = torch.tensor(mat2)
            actual_default = torch.addmm(
                bias_tensor, mat1_tensor, mat2_tensor)
            actual_scaled = torch.addmm(
                bias_tensor, mat1_tensor, mat2_tensor,
                beta=0.5, alpha=2.0)
            actual_method = bias_tensor.addmm(
                mat1_tensor, mat2_tensor, beta=0.5, alpha=2.0)
        np.testing.assert_allclose(
            actual_default.numpy(), expected_default, rtol=1e-6)
        np.testing.assert_allclose(
            actual_scaled.numpy(), expected_scaled, rtol=1e-6)
        np.testing.assert_allclose(
            actual_method.numpy(), expected_scaled, rtol=1e-6)

    def test_mm_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.mm))
        self.assertIs(torch.mm, numerical.mm)
        self.assertEqual(numerical.mm.__module__, numerical.__name__ + '.linalg')
        self.assertEqual(numerical.mm.__name__, "mm")

    def test_mm_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.mm")
        self.assertIs(record.implementation, numerical.mm)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("out", record.detail)
        self.assertIn("device", record.detail)

    def test_mm_cpu_value_shape_and_var_delegate_match_numpy(self):
        left = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
        right = np.array([[2.0, -1.0], [0.5, 3.0], [4.0, 2.0]], dtype="float32")
        expected = np.matmul(left, right)
        with _native_jittor.flag_scope(use_cuda=0):
            left_tensor = torch.tensor(left)
            right_tensor = torch.tensor(right)
            actual = torch.mm(left_tensor, right_tensor)
            method = left_tensor.mm(right_tensor)
        self.assertEqual(tuple(actual.shape), expected.shape)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6)
        np.testing.assert_allclose(method.numpy(), expected, rtol=1e-6)

    def test_trapz_and_trapezoid_are_stable_module_level_objects(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.trapz))
        self.assertTrue(callable(numerical.trapezoid))
        self.assertIs(torch.trapz, numerical.trapz)
        self.assertIs(torch.trapezoid, numerical.trapezoid)
        self.assertEqual(numerical.trapz.__module__, numerical.__name__ + '.integration')
        self.assertEqual(numerical.trapezoid.__module__, numerical.__name__ + '.integration')

    def test_trapz_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        for name, implementation in (("torch.trapz", numerical.trapz),
                                     ("torch.trapezoid", numerical.trapezoid)):
            record = fidelity.fidelity_of(name)
            self.assertIs(record.implementation, implementation)
            self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
            self.assertIn("out", record.detail)
            self.assertIn("device", record.detail)

    def test_trapz_cpu_dx_coordinate_and_var_delegate_match_numpy(self):
        values = np.array([[0.0, 1.0, 4.0], [2.0, 3.0, 8.0]], dtype="float32")
        coord = np.array([0.0, 0.5, 2.0], dtype="float32")
        expected_dx = _np_trapezoid(values, dx=2.0, axis=1)
        expected_x = _np_trapezoid(values, coord, axis=1)
        with _native_jittor.flag_scope(use_cuda=0):
            values_tensor = torch.tensor(values)
            coord_tensor = torch.tensor(coord)
            actual_dx = torch.trapz(values_tensor, dx=2.0, dim=1)
            actual_x = torch.trapezoid(values_tensor, coord_tensor, dim=1)
            method = values_tensor.trapz(coord_tensor, dim=1)
        np.testing.assert_allclose(actual_dx.numpy(), expected_dx, rtol=1e-6)
        np.testing.assert_allclose(actual_x.numpy(), expected_x, rtol=1e-6)
        np.testing.assert_allclose(method.numpy(), expected_x, rtol=1e-6)

    def test_trapz_cpu_out_identity(self):
        values = np.array([1.0, 2.0, 5.0], dtype="float32")
        expected = _np_trapezoid(values, dx=0.5)
        with _native_jittor.flag_scope(use_cuda=0):
            values_tensor = torch.tensor(values)
            out = torch.zeros(1)
            returned = torch.trapezoid(values_tensor, dx=0.5, out=out)
        self.assertIs(returned, out)
        np.testing.assert_allclose(out.numpy(), [expected], rtol=1e-6)

    def test_masked_select_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.masked_select))
        self.assertIs(torch.masked_select, numerical.masked_select)
        self.assertEqual(numerical.masked_select.__module__, numerical.__name__ + '.indexing')
        self.assertEqual(numerical.masked_select.__name__, "masked_select")

    def test_masked_select_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.masked_select")
        self.assertIs(record.implementation, numerical.masked_select)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("out", record.detail)
        self.assertIn("device", record.detail)

    def test_masked_select_cpu_value_and_var_delegate_match_numpy(self):
        values = np.array([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]], dtype="float32")
        mask = np.array([[True, False, True], [False, True, False]])
        expected = values[mask]
        with _native_jittor.flag_scope(use_cuda=0):
            values_tensor = torch.tensor(values)
            mask_tensor = torch.tensor(mask)
            actual = torch.masked_select(values_tensor, mask_tensor)
            method = values_tensor.masked_select(mask_tensor)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6)
        np.testing.assert_allclose(method.numpy(), expected, rtol=1e-6)

    def test_narrow_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.narrow))
        self.assertIs(torch.narrow, numerical.narrow)
        self.assertEqual(numerical.narrow.__module__, numerical.__name__ + '.shape')
        self.assertEqual(numerical.narrow.__name__, "narrow")

    def test_narrow_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.narrow")
        self.assertIs(record.implementation, numerical.narrow)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)
        self.assertIn("layout", record.detail)

    def test_narrow_cpu_positive_negative_axes_and_var_delegate_match_numpy(self):
        values = np.arange(12, dtype="float32").reshape(3, 4)
        with _native_jittor.flag_scope(use_cuda=0):
            values_tensor = torch.tensor(values)
            actual = torch.narrow(values_tensor, 1, 1, 2)
            actual_negative = torch.narrow(values_tensor, -1, -3, 2)
            method = values_tensor.narrow(0, -2, 2)
        np.testing.assert_allclose(actual.numpy(), values[:, 1:3], rtol=1e-6)
        np.testing.assert_allclose(actual_negative.numpy(), values[:, 1:3], rtol=1e-6)
        np.testing.assert_allclose(method.numpy(), values[1:3, :], rtol=1e-6)

    def test_tile_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.tile))
        self.assertIs(torch.tile, numerical.tile)
        self.assertEqual(numerical.tile.__module__, numerical.__name__ + '.shape')
        self.assertEqual(numerical.tile.__name__, "tile")

    def test_tile_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.tile")
        self.assertIs(record.implementation, numerical.tile)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)
        self.assertIn("layout", record.detail)

    def test_tile_cpu_tuple_dims_and_var_delegate_match_numpy(self):
        values = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
        expected = np.tile(values, (2, 3))
        with _native_jittor.flag_scope(use_cuda=0):
            values_tensor = torch.tensor(values)
            actual = torch.tile(values_tensor, (2, 3))
            method = values_tensor.tile(2, 3)
        self.assertEqual(tuple(actual.shape), expected.shape)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6)
        np.testing.assert_allclose(method.numpy(), expected, rtol=1e-6)

    def test_diff_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.diff))
        self.assertIs(torch.diff, numerical.diff)
        self.assertEqual(numerical.diff.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical.diff.__name__, "diff")

    def test_diff_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.diff")
        self.assertIs(record.implementation, numerical.diff)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("prepend", record.detail)
        self.assertIn("device", record.detail)

    def test_diff_cpu_n_and_prepend_var_delegate_match_numpy(self):
        values_1d = np.array([1.0, 4.0, 9.0, 16.0], dtype="float32")
        values_2d = np.array([[1.0, 3.0, 6.0], [2.0, 5.0, 9.0]], dtype="float32")
        prepend = np.array([[0.0], [1.0]], dtype="float32")
        expected_1d = np.diff(values_1d, n=2)
        expected_2d = np.diff(np.concatenate([prepend, values_2d], axis=1), axis=1)
        with _native_jittor.flag_scope(use_cuda=0):
            v1 = torch.tensor(values_1d)
            v2 = torch.tensor(values_2d)
            p = torch.tensor(prepend)
            actual_1d = torch.diff(v1, n=2)
            actual_2d = torch.diff(v2, dim=1, prepend=p)
            method = v2.diff(dim=1, prepend=p)
        np.testing.assert_allclose(actual_1d.numpy(), expected_1d, rtol=1e-6)
        np.testing.assert_allclose(actual_2d.numpy(), expected_2d, rtol=1e-6)
        np.testing.assert_allclose(method.numpy(), expected_2d, rtol=1e-6)

    def test_square_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.square))
        self.assertIs(torch.square, numerical.square)
        self.assertEqual(numerical.square.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical.square.__name__, "square")

    def test_square_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.square")
        self.assertIs(record.implementation, numerical.square)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)
        self.assertIn("layout", record.detail)

    def test_square_cpu_values_and_var_delegate_match_numpy(self):
        values = np.array([[-2.0, -0.5], [1.5, 3.0]], dtype="float32")
        expected = np.square(values)
        with _native_jittor.flag_scope(use_cuda=0):
            values_tensor = torch.tensor(values)
            actual = torch.square(values_tensor)
            method = values_tensor.square()
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6)
        np.testing.assert_allclose(method.numpy(), expected, rtol=1e-6)

    def test_pairwise_distance_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.pairwise_distance))
        self.assertIs(torch.pairwise_distance, numerical.pairwise_distance)
        self.assertEqual(numerical.pairwise_distance.__module__, numerical.__name__ + '.linalg')
        self.assertEqual(numerical.pairwise_distance.__name__, "pairwise_distance")

    def test_pairwise_distance_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.pairwise_distance")
        self.assertIs(record.implementation, numerical.pairwise_distance)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("keepdim", record.detail)
        self.assertIn("device", record.detail)

    def test_pairwise_distance_cpu_values_and_keepdim_match_numpy(self):
        left = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
        right = np.array([[0.0, 0.0], [1.0, 2.0]], dtype="float32")
        expected = np.linalg.norm(left - right, ord=2, axis=1)
        with _native_jittor.flag_scope(use_cuda=0):
            left_tensor = torch.tensor(left)
            right_tensor = torch.tensor(right)
            actual = torch.pairwise_distance(left_tensor, right_tensor)
            keepdim = torch.pairwise_distance(
                left_tensor, right_tensor, keepdim=True)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6)
        self.assertEqual(tuple(keepdim.shape), (2, 1))
        np.testing.assert_allclose(keepdim.numpy().reshape(-1), expected, rtol=1e-6)

    def test_split_with_sizes_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.split_with_sizes))
        self.assertIs(torch.split_with_sizes, numerical.split_with_sizes)
        self.assertEqual(numerical.split_with_sizes.__module__, numerical.__name__ + '.indexing')
        self.assertEqual(numerical.split_with_sizes.__name__, "split_with_sizes")

    def test_split_with_sizes_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.split_with_sizes")
        self.assertIs(record.implementation, numerical.split_with_sizes)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)
        self.assertIn("dtype", record.detail)

    def test_split_with_sizes_cpu_shapes_values_and_var_split_match_numpy(self):
        values = np.arange(12, dtype="float32").reshape(3, 4)
        sizes = [1, 3]
        expected = [values[:, :1], values[:, 1:]]
        with _native_jittor.flag_scope(use_cuda=0):
            values_tensor = torch.tensor(values)
            actual = torch.split_with_sizes(values_tensor, sizes, dim=1)
            method = values_tensor.split_with_sizes(sizes, dim=1)
        self.assertEqual(len(actual), 2)
        self.assertEqual(len(method), 2)
        for got, got_method, want in zip(actual, method, expected):
            self.assertEqual(tuple(got.shape), want.shape)
            np.testing.assert_allclose(got.numpy(), want, rtol=1e-6)
            np.testing.assert_allclose(got_method.numpy(), want, rtol=1e-6)

    def test_cosine_similarity_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.cosine_similarity))
        self.assertIs(torch.cosine_similarity, numerical.cosine_similarity)
        self.assertEqual(numerical.cosine_similarity.__module__, numerical.__name__ + '.linalg')
        self.assertEqual(numerical.cosine_similarity.__name__, "cosine_similarity")

    def test_cosine_similarity_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.cosine_similarity")
        self.assertIs(record.implementation, numerical.cosine_similarity)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("eps", record.detail)
        self.assertIn("device", record.detail)

    def test_cosine_similarity_cpu_values_and_dim_match_numpy(self):
        left = np.array([[1.0, 0.0], [1.0, 1.0]], dtype="float32")
        right = np.array([[0.0, 1.0], [1.0, -1.0]], dtype="float32")
        expected = np.sum(left * right, axis=1) / (
            np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1))
        with _native_jittor.flag_scope(use_cuda=0):
            left_tensor = torch.tensor(left)
            right_tensor = torch.tensor(right)
            actual = torch.cosine_similarity(left_tensor, right_tensor, dim=1)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6)

    def test_svd_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.svd))
        self.assertIs(torch.svd, numerical.svd)
        self.assertEqual(numerical.svd.__module__, numerical.__name__ + '.linalg')
        self.assertEqual(numerical.svd.__name__, "svd")

    def test_svd_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.svd")
        self.assertIs(record.implementation, numerical.svd)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("compute_uv", record.detail)
        self.assertIn("device", record.detail)

    def test_svd_cpu_singular_values_match_numpy(self):
        values = np.array([[3.0, 0.0], [0.0, 2.0]], dtype="float32")
        expected = np.linalg.svd(values, full_matrices=False, compute_uv=True)[1]
        with _native_jittor.flag_scope(use_cuda=0):
            actual = torch.svd(torch.tensor(values))
        np.testing.assert_allclose(actual[1].numpy(), expected, rtol=1e-5)

    def test_svd_lowrank_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.svd_lowrank))
        self.assertIs(torch.svd_lowrank, numerical.svd_lowrank)
        self.assertEqual(numerical.svd_lowrank.__module__, numerical.__name__ + '.linalg')
        self.assertEqual(numerical.svd_lowrank.__name__, "svd_lowrank")

    def test_svd_lowrank_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.svd_lowrank")
        self.assertIs(record.implementation, numerical.svd_lowrank)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("niter", record.detail)
        self.assertIn("device", record.detail)

    def test_pca_lowrank_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.pca_lowrank))
        self.assertIs(torch.pca_lowrank, numerical.pca_lowrank)
        self.assertEqual(numerical.pca_lowrank.__module__, numerical.__name__ + '.linalg')
        self.assertEqual(numerical.pca_lowrank.__name__, "pca_lowrank")

    def test_pca_lowrank_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.pca_lowrank")
        self.assertIs(record.implementation, numerical.pca_lowrank)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("center", record.detail)
        self.assertIn("device", record.detail)

    def test_nan_to_num_inplace_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.nan_to_num_))
        self.assertIs(torch.nan_to_num_, numerical.nan_to_num_)
        self.assertEqual(numerical.nan_to_num_.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical.nan_to_num_.__name__, "nan_to_num_")

    def test_nan_to_num_inplace_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.nan_to_num_")
        self.assertIs(record.implementation, numerical.nan_to_num_)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("identity", record.detail)
        self.assertIn("device", record.detail)

    def test_sparse_coo_tensor_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.sparse_coo_tensor))
        self.assertIs(torch.sparse_coo_tensor, numerical.sparse_coo_tensor)
        self.assertEqual(numerical.sparse_coo_tensor.__module__, numerical.__name__ + '.sparse')
        self.assertEqual(numerical.sparse_coo_tensor.__name__, "sparse_coo_tensor")

    def test_sparse_coo_tensor_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.sparse_coo_tensor")
        self.assertIs(record.implementation, numerical.sparse_coo_tensor)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("sparse", record.detail)
        self.assertIn("device", record.detail)

    def test_dense_arithmetic_with_a_sparse_coo_value(self):
        """Torch's sparse tensors take elementwise scalar/arithmetic operators.

        PEFT's SHiRA adapter adds its sparse delta to a dense weight
        (`weight += torch.sparse_coo_tensor(...)`); the storage here is dense,
        so the answers are the dense ones.
        """
        indices = torch.tensor([[0, 1], [1, 0]])
        values = torch.tensor([2.0, 3.0])
        delta = torch.sparse_coo_tensor(indices, values, (2, 2))
        weight = torch.zeros(2, 2)
        weight += delta
        np.testing.assert_array_equal(weight.numpy(), [[0., 2.], [3., 0.]])
        np.testing.assert_array_equal((delta * 2).to_dense().numpy(),
                                      [[0., 4.], [6., 0.]])
        np.testing.assert_array_equal((delta + delta).numpy(),
                                      [[0., 4.], [6., 0.]])
        np.testing.assert_array_equal((weight - delta).numpy(),
                                      np.zeros((2, 2), dtype=np.float32))

    def test_randint_like_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.randint_like))
        self.assertIs(torch.randint_like, numerical.randint_like)
        self.assertEqual(numerical.randint_like.__module__, numerical.__name__ + '.factories')
        self.assertEqual(numerical.randint_like.__name__, "randint_like")

    def test_randint_like_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.randint_like")
        self.assertIs(record.implementation, numerical.randint_like)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("dtype", record.detail)
        self.assertIn("device", record.detail)

    def test_det_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.det))
        self.assertIs(torch.det, numerical.det)
        self.assertEqual(numerical.det.__module__, numerical.__name__ + '.linalg')
        self.assertEqual(numerical.det.__name__, "det")

    def test_det_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.det")
        self.assertIs(record.implementation, numerical.det)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("square", record.detail)
        self.assertIn("device", record.detail)

    def test_inverse_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.inverse))
        self.assertIs(torch.inverse, numerical.inverse)
        self.assertEqual(numerical.inverse.__module__, numerical.__name__ + '.linalg')
        self.assertEqual(numerical.inverse.__name__, "inverse")

    def test_inverse_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.inverse")
        self.assertIs(record.implementation, numerical.inverse)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("square", record.detail)
        self.assertIn("device", record.detail)

    def test_take_along_dim_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.take_along_dim))
        self.assertIs(torch.take_along_dim, numerical.take_along_dim)
        self.assertEqual(numerical.take_along_dim.__module__, numerical.__name__ + '.indexing')
        self.assertEqual(numerical.take_along_dim.__name__, "take_along_dim")

    def test_take_along_dim_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.take_along_dim")
        self.assertIs(record.implementation, numerical.take_along_dim)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("broadcast", record.detail)
        self.assertIn("device", record.detail)

    def test_log1p_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.log1p))
        self.assertIs(torch.log1p, numerical.log1p)
        self.assertEqual(numerical.log1p.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical.log1p.__name__, "log1p")

    def test_log1p_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.log1p")
        self.assertIs(record.implementation, numerical.log1p)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)
        self.assertIn("dtype", record.detail)

    def test_reciprocal_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.reciprocal))
        self.assertIs(torch.reciprocal, numerical.reciprocal)
        self.assertEqual(numerical.reciprocal.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical.reciprocal.__name__, "reciprocal")

    def test_reciprocal_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.reciprocal")
        self.assertIs(record.implementation, numerical.reciprocal)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)
        self.assertIn("dtype", record.detail)

    def test_lerp_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.lerp))
        self.assertIs(torch.lerp, numerical.lerp)
        self.assertEqual(numerical.lerp.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical.lerp.__name__, "lerp")

    def test_lerp_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.lerp")
        self.assertIs(record.implementation, numerical.lerp)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("device", record.detail)
        self.assertIn("dtype", record.detail)

    def test_softmax_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.softmax))
        self.assertIs(torch.softmax, numerical.softmax)
        self.assertEqual(numerical.softmax.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical.softmax.__name__, "softmax")

    def test_softmax_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.softmax")
        self.assertIs(record.implementation, numerical.softmax)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("dtype", record.detail)
        self.assertIn("device", record.detail)

    def test_log_softmax_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.log_softmax))
        self.assertIs(torch.log_softmax, numerical.log_softmax)
        self.assertEqual(numerical.log_softmax.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical.log_softmax.__name__, "log_softmax")

    def test_log_softmax_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.log_softmax")
        self.assertIs(record.implementation, numerical.log_softmax)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("dtype", record.detail)
        self.assertIn("device", record.detail)

    def test_relu_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.relu))
        self.assertIs(torch.relu, numerical.relu)
        self.assertEqual(numerical.relu.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical.relu.__name__, "relu")

    def test_relu_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.relu")
        self.assertIs(record.implementation, numerical.relu)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("inplace", record.detail)
        self.assertIn("device", record.detail)

    def test_shape_as_tensor_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical._shape_as_tensor))
        self.assertIs(torch._shape_as_tensor, numerical._shape_as_tensor)
        self.assertEqual(numerical._shape_as_tensor.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical._shape_as_tensor.__name__, "_shape_as_tensor")

    def test_shape_as_tensor_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch._shape_as_tensor")
        self.assertIs(record.implementation, numerical._shape_as_tensor)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("int64", record.detail)
        self.assertIn("device", record.detail)

    def test_native_owner_family_is_re_exported_not_wrapped(self):
        """These native-owned APIs keep the *native* object as the stable one.

        Wrapping them produced a second function object for the same API, so
        ``torch.repeat_interleave is jittor.repeat_interleave`` stopped holding
        and the object no longer pickled back to its ``jittor.misc`` owner --
        two structure gates were red on exactly that. (``torch.tensordot`` now
        uses its own Torch frontend owner tested in
        ``test_tensordot_frontend_owner_and_result_type``.)
        """
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        owners = {
            "outer": "jittor._core.var",
            "repeat_interleave": "jittor.ops.shape_ops",
        }
        for name, owner_module in owners.items():
            with self.subTest(name=name):
                implementation = getattr(numerical, name)
                self.assertTrue(callable(implementation))
                self.assertIs(getattr(torch, name), implementation)
                self.assertEqual(implementation.__name__, name)
                self.assertEqual(implementation.__module__, owner_module)
                self.assertIs(
                    getattr(importlib.import_module(owner_module), name),
                    implementation)

    def test_repeat_interleave_stays_the_misc_owner_under_torch_mode(self):
        misc = importlib.import_module("jittor.misc")
        self.assertIs(torch.repeat_interleave, misc.repeat_interleave)
        self.assertIs(torch.Var.repeat_interleave, misc.repeat_interleave)

    def test_outer_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.outer))
        self.assertIs(torch.outer, numerical.outer)
        self.assertEqual(numerical.outer.__name__, "outer")

    def test_outer_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.outer")
        self.assertIs(record.implementation, numerical.outer)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("native", record.detail)
        self.assertIn("device", record.detail)

    def test_isin_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.isin))
        self.assertIs(torch.isin, numerical.isin)
        self.assertEqual(numerical.isin.__module__, numerical.__name__ + '.elementwise')
        self.assertEqual(numerical.isin.__name__, "isin")

    def test_isin_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.isin")
        self.assertIs(record.implementation, numerical.isin)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("native", record.detail)
        self.assertIn("device", record.detail)

    def test_tensordot_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.tensordot))
        self.assertIs(torch.tensordot, numerical.tensordot)
        self.assertEqual(numerical.tensordot.__name__, "tensordot")

    def test_tensordot_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.tensordot")
        self.assertIs(record.implementation, numerical.tensordot)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("native", record.detail)
        self.assertIn("device", record.detail)

    def test_tensordot_frontend_owner_and_result_type(self):
        import pickle
        from jittor.compat.torch.fidelity import fidelity_of

        numerical = importlib.import_module("jittor.compat.torch.installers.numerical")
        for implementation, owner in (
            (_native_jittor.tensordot, "jittor.nn.functional.tensor"),
            (numerical.tensordot, "jittor.compat.torch.installers.numerical.linalg"),
        ):
            with self.subTest(owner=owner):
                self.assertEqual(implementation.__module__, owner)
                self.assertIs(importlib.import_module(owner).tensordot, implementation)
                self.assertIs(pickle.loads(pickle.dumps(implementation)), implementation)

        raw = _native_jittor.ones((2, 2), dtype="float32")
        self.assertIs(type(_native_jittor.tensordot(raw, raw, dims=1)), type(raw))
        self.assertIs(type(torch.tensordot(raw, raw, dims=1)), torch.Tensor)
        self.assertIn("supports out=", fidelity_of("torch.tensordot").detail)

    def test_repeat_interleave_is_a_stable_module_level_object(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        self.assertTrue(callable(numerical.repeat_interleave))
        self.assertIs(torch.repeat_interleave, numerical.repeat_interleave)
        self.assertEqual(numerical.repeat_interleave.__name__, "repeat_interleave")

    def test_repeat_interleave_fidelity_is_queryable_and_conservative(self):
        numerical = importlib.import_module(
            "jittor.compat.torch.installers.numerical")
        fidelity = importlib.import_module("jittor.compat.torch.fidelity")
        record = fidelity.fidelity_of("torch.repeat_interleave")
        self.assertIs(record.implementation, numerical.repeat_interleave)
        self.assertIs(record.level, fidelity.Fidelity.APPROXIMATE)
        self.assertIn("native", record.detail)
        self.assertIn("device", record.detail)

    def test_trace_forward_backward_empty_and_transposed(self):
        """Verify torch.trace preserves values, dtype, placement, and gradients on CPU
        and active accelerator across square, rectangular, empty, and transposed inputs."""
        rng = np.random.default_rng(19)
        devices = [d for d in get_all_device_types() if d in ("cpu", "cuda")]
        if not devices:
            devices = ["cpu"]
        for dev in devices:
            for shape in ((6, 6), (4, 7), (7, 4), (0, 5)):
                mat = rng.standard_normal(shape).astype(np.float32)
                expected = float(np.trace(mat)) if min(shape) > 0 else 0.0
                x = torch.tensor(mat, device=dev, dtype=torch.float32)
                with torch.no_grad():
                    y = torch.trace(x)
                    yt = torch.trace(x.t())
                self.assertEqual(y.dtype, torch.float32)
                self.assertEqual(y.device.type, x.device.type)
                self.assertEqual(yt.device.type, x.device.type)
                np.testing.assert_allclose(float(y.cpu().item()), expected, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(float(yt.cpu().item()), expected, rtol=1e-5, atol=1e-5)

                want_g = np.eye(shape[0], shape[1], dtype=np.float32)
                xg = torch.tensor(mat, device=dev, dtype=torch.float32, requires_grad=True)
                yg = torch.trace(xg)
                self.assertEqual(yg.dtype, torch.float32)
                self.assertEqual(yg.device.type, xg.device.type)
                np.testing.assert_allclose(float(yg.detach().cpu().item()), expected, rtol=1e-5, atol=1e-5)
                yg.backward()
                self.assertEqual(xg.grad.dtype, torch.float32)
                self.assertEqual(xg.grad.device.type, xg.device.type)
                np.testing.assert_allclose(xg.grad.cpu().numpy(), want_g, rtol=1e-5, atol=1e-5)

                xgt = torch.tensor(mat, device=dev, dtype=torch.float32, requires_grad=True)
                ygt = torch.trace(xgt.t())
                self.assertEqual(ygt.device.type, xgt.device.type)
                np.testing.assert_allclose(float(ygt.detach().cpu().item()), expected, rtol=1e-5, atol=1e-5)
                ygt.backward()
                self.assertEqual(xgt.grad.device.type, xgt.device.type)
                np.testing.assert_allclose(xgt.grad.cpu().numpy(), want_g, rtol=1e-5, atol=1e-5)

            for np_dt, torch_dt, fill_val in (
                (np.int8, torch.int8, 100),
                (np.uint8, torch.uint8, 200),
                (np.int32, torch.int32, 100000),
                (np.int64, torch.int64, 1000000),
            ):
                imat = np.full((4, 4), fill_val, dtype=np_dt)
                xi = torch.tensor(imat, device=dev, dtype=torch_dt)
                yi = torch.trace(xi)
                self.assertEqual(yi.dtype, torch.int64)
                self.assertEqual(tuple(yi.shape), ())
                self.assertEqual(int(yi.cpu().item()), 4 * fill_val)
                xe = torch.tensor(np.zeros((0, 4), dtype=np_dt), device=dev, dtype=torch_dt)
                ye = torch.trace(xe)
                self.assertEqual(ye.dtype, torch.int64)
                self.assertEqual(tuple(ye.shape), ())
                self.assertEqual(int(ye.cpu().item()), 0)


if __name__ == "__main__":
    unittest.main()
