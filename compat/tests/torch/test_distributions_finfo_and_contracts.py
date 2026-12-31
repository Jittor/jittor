"""Regression tests for bfloat16 finfo, distributions.utils, sampling dtypes, moments, and KL/prob numerics."""
from contextlib import nullcontext
import math
import unittest

import numpy as np
import jittor as jt
import torch
import torch.distributions as d
import torch.distributions.utils as u

from jittor._runtime.fallback import forbid_backend_fallbacks


_DEVICES = ("cpu", "cuda") if jt.has_cuda else ("cpu",)


def _guard(dev: str):
    return forbid_backend_fallbacks() if dev == "cuda" else nullcontext()


class _DummyTorchFunctionTensor:
    def __init__(self, tensor):
        self._tensor = tensor

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        unwrapped = tuple(a._tensor if isinstance(a, cls) else a for a in args)
        return func(*unwrapped, **kwargs)


class TestDistributionsFinfoAndContracts(unittest.TestCase):
    def test_sampling_output_dtypes_and_shapes(self):
        # #19305: sample() and rsample() preserve parameter dtype and device across CPU & CUDA.
        for dev in _DEVICES:
            T = lambda v, dt=torch.float32: torch.tensor(v, dtype=dt, device=dev)
            with self.subTest(device=dev):
                with _guard(dev):
                    f64_cases = [
                        ("Normal", d.Normal(T([0.0, 1.0], torch.float64), T([1.0, 2.0], torch.float64)), (2, 2)),
                        ("Bernoulli", d.Bernoulli(probs=T([0.3, 0.7], torch.float64)), (2, 2)),
                        ("Binomial", d.Binomial(total_count=T([5.0, 2.0], torch.float64), probs=T([0.3, 0.7], torch.float64)), (2, 2)),
                        ("Geometric", d.Geometric(probs=T([0.3, 0.7], torch.float64)), (2, 2)),
                        ("OneHotCategorical", d.OneHotCategorical(probs=T([[0.2, 0.3, 0.5], [0.5, 0.25, 0.25]], torch.float64)), (2, 2, 3)),
                        ("Multinomial", d.Multinomial(total_count=5, probs=T([[0.2, 0.3, 0.5]], torch.float64)), (2, 1, 3)),
                        ("Dirichlet", d.Dirichlet(concentration=T([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]], torch.float64)), (2, 2, 3)),
                    ]
                    for name, dist, expected_shape in f64_cases:
                        out = dist.sample((2,))
                        self.assertIsInstance(out, torch.Tensor, msg=name)
                        self.assertEqual(out.dtype, torch.float64, msg=name)
                        self.assertEqual(tuple(out.shape), expected_shape, msg=name)
                        self.assertEqual(out.device.type, dev, msg=name)

                    conc = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64, device=dev, requires_grad=True)
                    dir64 = d.Dirichlet(concentration=conc)
                    rs = dir64.rsample((2,))
                    self.assertEqual(rs.dtype, torch.float64)
                    self.assertEqual(tuple(rs.shape), (2, 1, 3))
                    self.assertEqual(rs.device.type, dev)
                    self.assertTrue(bool(((rs > 0.0) & (rs < 1.0)).all().item()))
                    np.testing.assert_allclose(rs.sum(-1).detach().cpu().numpy(), np.ones((2, 1)), rtol=0, atol=1e-12)
                    g_conc, = torch.autograd.grad((rs * torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64, device=dev)).sum(), conc)
                    self.assertEqual(g_conc.dtype, torch.float64)
                    self.assertTrue(bool(torch.isfinite(g_conc).all().item()))

                    s0 = dir64.sample(())
                    self.assertEqual(s0.dtype, torch.float64)
                    self.assertEqual(tuple(s0.shape), (1, 3))
                    self.assertEqual(s0.device.type, dev)

                    # Value invariants for discrete float-valued draws
                    geo64_s = d.Geometric(probs=T([0.3, 0.7], torch.float64)).sample((8,))
                    self.assertTrue(bool((geo64_s == geo64_s.floor()).all().item()))
                    self.assertTrue(bool((geo64_s >= 0.0).all().item()))

                    oh64_s = d.OneHotCategorical(probs=T([[0.2, 0.3, 0.5]], torch.float64)).sample((8,))
                    np.testing.assert_array_equal(oh64_s.sum(-1).detach().cpu().numpy(), np.ones((8, 1)))
                    self.assertTrue(bool(((oh64_s == 0.0) | (oh64_s == 1.0)).all().item()))

                    # float32 controls (Geometric must be float32, not int32)
                    for name, dist, expected_shape in [
                        ("Geometric32", d.Geometric(probs=T([0.3, 0.7])), (2, 2)),
                        ("Bernoulli32", d.Bernoulli(probs=T([0.3, 0.7])), (2, 2)),
                        ("OneHot32", d.OneHotCategorical(probs=T([[0.2, 0.3, 0.5], [0.5, 0.25, 0.25]])), (2, 2, 3)),
                    ]:
                        out32 = dist.sample((2,))
                        self.assertEqual(out32.dtype, torch.float32, msg=name)
                        self.assertEqual(tuple(out32.shape), expected_shape, msg=name)
                        self.assertEqual(out32.device.type, dev, msg=name)

                    for narrow_dt in (torch.float16, torch.bfloat16):
                        b_n = d.Bernoulli(probs=T([0.25, 0.75], narrow_dt)).sample((3,))
                        oh_n = d.OneHotCategorical(probs=T([[0.25, 0.75]], narrow_dt)).sample((3,))
                        g_n = d.Geometric(probs=T([0.5], narrow_dt)).sample((3,))
                        self.assertEqual(b_n.dtype, narrow_dt)
                        self.assertEqual(oh_n.dtype, narrow_dt)
                        self.assertEqual(g_n.dtype, narrow_dt)
                        self.assertEqual(b_n.device.type, dev)
                        self.assertEqual(oh_n.device.type, dev)
                        self.assertEqual(g_n.device.type, dev)

                # Poisson uses host numpy RNG by design; verify dtype, shape, device, and integer counts.
                for dt in (torch.float64, torch.float32):
                    poi_s = d.Poisson(rate=T([1.5, 2.5], dt)).sample((2,))
                    self.assertEqual(poi_s.dtype, dt)
                    self.assertEqual(tuple(poi_s.shape), (2, 2))
                    self.assertEqual(poi_s.device.type, dev)
                    self.assertTrue(bool((poi_s == poi_s.floor()).all().item()))

    def test_student_t_low_df_boundary_moments(self):
        # #19304: df <= 1 -> nan mean/var/std; 1 < df <= 2 -> loc mean, inf var/std; df > 2 -> exact moments.
        for dev in _DEVICES:
            T = lambda v, dt=torch.float32: torch.tensor(v, dtype=dt, device=dev)
            with self.subTest(device=dev), _guard(dev):
                for df_val in (0.5, 1.0):
                    st = d.StudentT(T([df_val]), T([0.0]), T([1.0]))
                    for prop in (st.mean, st.variance, st.stddev):
                        self.assertIsInstance(prop, torch.Tensor)
                        self.assertEqual(prop.device.type, dev)
                        self.assertTrue(math.isnan(float(prop.item())))

                for df_val in (1.5, 2.0):
                    st = d.StudentT(T([df_val]), T([0.25]), T([1.0]))
                    self.assertEqual(float(st.mean.item()), 0.25)
                    self.assertTrue(math.isinf(float(st.variance.item())) and float(st.variance.item()) > 0)
                    self.assertTrue(math.isinf(float(st.stddev.item())) and float(st.stddev.item()) > 0)

                st25 = d.StudentT(T([2.5]), T([0.0]), T([1.0]))
                np.testing.assert_allclose(st25.variance.detach().cpu().numpy(), [5.0], rtol=1e-6)
                np.testing.assert_allclose(st25.stddev.detach().cpu().numpy(), [math.sqrt(5.0)], rtol=1e-6)

                st30 = d.StudentT(T([3.0]), T([0.0]), T([1.0]))
                np.testing.assert_allclose(st30.variance.detach().cpu().numpy(), [3.0], rtol=1e-6)
                np.testing.assert_allclose(st30.stddev.detach().cpu().numpy(), [math.sqrt(3.0)], rtol=1e-6)

                # float64, scale=2
                for df_val in (0.5, 1.0):
                    st64 = d.StudentT(T([df_val], torch.float64), T([0.0], torch.float64), T([2.0], torch.float64))
                    self.assertTrue(math.isnan(float(st64.mean.item())))
                    self.assertTrue(math.isnan(float(st64.variance.item())))
                    self.assertTrue(math.isnan(float(st64.stddev.item())))
                for df_val in (1.5, 2.0):
                    st64 = d.StudentT(T([df_val], torch.float64), T([0.0], torch.float64), T([2.0], torch.float64))
                    self.assertEqual(float(st64.mean.item()), 0.0)
                    self.assertEqual(float(st64.variance.item()), math.inf)
                    self.assertEqual(float(st64.stddev.item()), math.inf)
                st64_25 = d.StudentT(T([2.5], torch.float64), T([0.0], torch.float64), T([2.0], torch.float64))
                self.assertEqual(st64_25.variance.dtype, torch.float64)
                np.testing.assert_allclose(st64_25.variance.detach().cpu().numpy(), [20.0], rtol=0, atol=1e-12)
                np.testing.assert_allclose(st64_25.stddev.detach().cpu().numpy(), [math.sqrt(20.0)], rtol=0, atol=1e-12)

                # Batched df with Python scalar loc/scale on CPU and CUDA
                st_batch = d.StudentT(T([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]), loc=0.0, scale=1.0)
                m_np = st_batch.mean.detach().cpu().numpy()
                v_np = st_batch.variance.detach().cpu().numpy()
                s_np = st_batch.stddev.detach().cpu().numpy()
                self.assertTrue(np.isnan(m_np[0]) and np.isnan(m_np[1]))
                np.testing.assert_array_equal(m_np[2:], [0.0, 0.0, 0.0, 0.0])
                self.assertTrue(np.isnan(v_np[0]) and np.isnan(v_np[1]))
                self.assertTrue(np.isposinf(v_np[2]) and np.isposinf(v_np[3]))
                np.testing.assert_allclose(v_np[4:], [5.0, 3.0], rtol=1e-6)
                self.assertTrue(np.isnan(s_np[0]) and np.isnan(s_np[1]))
                self.assertTrue(np.isposinf(s_np[2]) and np.isposinf(s_np[3]))
                np.testing.assert_allclose(s_np[4:], [math.sqrt(5.0), math.sqrt(3.0)], rtol=1e-6)

                # log_prob control at df=1.0
                lp = d.StudentT(T([1.0]), T([0.0]), T([1.0])).log_prob(T([0.0, 1.0]))
                np.testing.assert_allclose(
                    lp.detach().cpu().numpy(),
                    [-1.1447298526763916, -1.8378770351409912],
                    rtol=1e-6,
                    atol=1e-6,
                )

    def test_bfloat16_finfo_and_distributions(self):
        # #19299: jt.finfo("bfloat16") exposes complete IEEE fields matching torch.finfo(torch.bfloat16).
        t_fi = torch.finfo(torch.bfloat16)
        for key in ("bfloat16", jt.bfloat16):
            j_fi = jt.finfo(key)
            self.assertEqual(j_fi.bits, 16)
            self.assertEqual(j_fi.eps, t_fi.eps)
            self.assertEqual(j_fi.tiny, t_fi.tiny)
            self.assertEqual(j_fi.smallest_normal, t_fi.smallest_normal)
            self.assertEqual(j_fi.max, t_fi.max)
            self.assertEqual(j_fi.min, t_fi.min)
            self.assertEqual(j_fi.resolution, 0.01)
            self.assertEqual(j_fi.dtype, "bfloat16")

        for name, t_dt in (("float16", torch.float16), ("float32", torch.float32), ("float64", torch.float64)):
            j_other = jt.finfo(name)
            t_other = torch.finfo(t_dt)
            self.assertEqual(float(j_other.eps), float(t_other.eps))
            self.assertEqual(float(j_other.tiny), float(t_other.tiny))
            self.assertEqual(float(j_other.max), float(t_other.max))
            self.assertEqual(float(j_other.min), float(t_other.min))

        for dev in _DEVICES:
            with self.subTest(device=dev), _guard(dev):
                bf = torch.tensor([0.0, 0.5, 1.0], dtype=torch.bfloat16, device=dev)
                bern = d.Bernoulli(probs=bf)
                self.assertEqual(bern.probs.dtype, torch.bfloat16)
                self.assertEqual(bern.logits.dtype, torch.bfloat16)
                self.assertEqual(bern.logits.detach().cpu().tolist(), [-4.84375, 0.0, 4.84375])
                self.assertEqual(
                    d.Bernoulli(logits=bf).probs.detach().cpu().tolist(),
                    [0.5, 0.62109375, 0.73046875],
                )
                rb = d.RelaxedBernoulli(0.5, probs=bf)
                self.assertEqual(rb.logits.dtype, torch.bfloat16)
                self.assertEqual(rb.logits.detach().cpu().tolist(), [-4.84375, 0.0, 4.84375])
                rs_rb = rb.rsample((4,))
                self.assertEqual(rs_rb.dtype, torch.bfloat16)
                self.assertEqual(rs_rb.device.type, dev)

                geo_bf = d.Geometric(probs=torch.tensor([0.5], dtype=torch.bfloat16, device=dev))
                self.assertEqual(geo_bf.logits.detach().cpu().tolist(), [0.0])

                cat_probs = torch.tensor([[0.25, 0.75]], dtype=torch.bfloat16, device=dev)
                self.assertEqual(d.Categorical(probs=cat_probs).logits.detach().cpu().tolist(), [[-1.3828125, -0.287109375]])
                self.assertEqual(d.OneHotCategorical(probs=cat_probs).logits.detach().cpu().tolist(), [[-1.3828125, -0.287109375]])

                kl_bern_bf = d.kl_divergence(bern, d.Bernoulli(probs=torch.tensor([0.25, 0.5, 0.75], dtype=torch.bfloat16, device=dev)))
                self.assertEqual(kl_bern_bf.dtype, torch.bfloat16)
                self.assertEqual(kl_bern_bf.device.type, dev)

                kl_geo_bf = d.kl_divergence(
                    d.Geometric(logits=torch.tensor([-2.0, 0.0], dtype=torch.bfloat16, device=dev)),
                    d.Geometric(logits=torch.tensor([0.0, 1.0], dtype=torch.bfloat16, device=dev)),
                )
                self.assertEqual(kl_geo_bf.device.type, dev)
                np.testing.assert_allclose(kl_geo_bf.float().detach().cpu().numpy(), [2.796875, 0.2421875], rtol=2e-2)

    def test_negative_binomial_extreme_logits_and_probs(self):
        # #19298: NegativeBinomial removes hardcoded 1e-6 probability clamps in mean, variance, and log_prob.
        for dev in _DEVICES:
            T = lambda v, dt=torch.float32: torch.tensor(v, dtype=dt, device=dev)
            with self.subTest(device=dev), _guard(dev):
                nb = d.NegativeBinomial(total_count=T([5.0, 5.0]), logits=T([-20.0, 20.0]))
                np.testing.assert_allclose(
                    nb.mean.detach().cpu().numpy(),
                    [1.0305768682883354e-08, 2425825792.0],
                    rtol=1e-5,
                )
                np.testing.assert_allclose(
                    nb.variance.detach().cpu().numpy(),
                    [1.0305768682883354e-08, 1.176926179903406e+18],
                    rtol=1e-5,
                )
                np.testing.assert_allclose(
                    nb.log_prob(T([0.0])).detach().cpu().numpy(),
                    [-1.0305768682883354e-08, -100.0],
                    rtol=1e-5,
                )
                np.testing.assert_allclose(
                    nb.log_prob(T([1.0])).detach().cpu().numpy(),
                    [-18.390562057495117, -98.39056396484375],
                    rtol=1e-5,
                )
                np.testing.assert_allclose(
                    nb.log_prob(T([100.0])).detach().cpu().numpy(),
                    [-1984.6588134765625, -84.65885925292969],
                    rtol=1e-5,
                )

                nb64 = d.NegativeBinomial(
                    total_count=T([5.0, 5.0, 5.0], torch.float64),
                    probs=T([1e-10, 0.3, 1.0 - 1e-8], torch.float64),
                )
                np.testing.assert_allclose(
                    nb64.mean.detach().cpu().numpy(),
                    [5.00000000049999e-10, 2.1428571428571423, 499999992.48762083],
                    rtol=1e-11,
                )
                np.testing.assert_allclose(
                    nb64.variance.detach().cpu().numpy(),
                    [5.000000000999989e-10, 3.0612244897959173, 4.999999899752418e+16],
                    rtol=1e-11,
                )
                np.testing.assert_allclose(
                    nb64.log_prob(T([0.0], torch.float64)).detach().cpu().numpy(),
                    [-5.00000000024999e-10, -1.7833747196936618, -92.10340369463805],
                    rtol=1e-11,
                )
                np.testing.assert_allclose(
                    nb64.log_prob(T([1.0], torch.float64)).detach().cpu().numpy(),
                    [-21.416413018006356, -1.377909611585498, -90.49396579220394],
                    rtol=1e-11,
                )

                # total_count + value == 0 normalization mask
                nb_zero = d.NegativeBinomial(total_count=T([0.0], torch.float64), probs=T([0.5], torch.float64), validate_args=False)
                np.testing.assert_allclose(nb_zero.log_prob(T([0.0], torch.float64)).detach().cpu().numpy(), [0.0], atol=1e-12)

    def test_categorical_kl_and_unclamped_continuous_densities(self):
        # #19297: dtype-aware [eps, 1-eps] Categorical clamping, inf KL on zero-prob targets, unclamped log densities.
        for dev in _DEVICES:
            T = lambda v, dt=torch.float32: torch.tensor(v, dtype=dt, device=dev)
            with self.subTest(device=dev), _guard(dev):
                c32 = d.Categorical(probs=T([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]]))
                np.testing.assert_allclose(
                    c32.logits.detach().cpu().numpy(),
                    [
                        [-1.1920930376163597e-07, -15.942384719848633, -15.942384719848633],
                        [-15.942384719848633, -0.6931471824645996, -0.6931471824645996],
                    ],
                    rtol=1e-6,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    c32.log_prob(T([0, 1], torch.long)).detach().cpu().numpy(),
                    [-1.1920930376163597e-07, -0.6931471824645996],
                    rtol=1e-6,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    c32.entropy().detach().cpu().numpy(),
                    [1.1920930376163597e-07, 0.6931471824645996],
                    rtol=1e-6,
                    atol=1e-12,
                )

                oh32 = d.OneHotCategorical(probs=T([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]]))
                np.testing.assert_allclose(oh32.logits.detach().cpu().numpy(), c32.logits.detach().cpu().numpy(), rtol=1e-6, atol=1e-12)
                np.testing.assert_allclose(oh32.entropy().detach().cpu().numpy(), c32.entropy().detach().cpu().numpy(), rtol=1e-6, atol=1e-12)

                c64 = d.Categorical(probs=T([[1.0, 0.0, 0.0]], torch.float64))
                np.testing.assert_allclose(
                    c64.logits.detach().cpu().numpy(),
                    [[-2.220446049250313e-16, -36.04365338911715, -36.04365338911715]],
                    rtol=1e-12,
                    atol=1e-20,
                )

                p_cat = d.Categorical(probs=T([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]]))
                q_cat = d.Categorical(probs=T([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]))
                kl_cat = d.kl_divergence(p_cat, q_cat)
                self.assertEqual(kl_cat.device.type, dev)
                self.assertEqual(kl_cat.detach().cpu().tolist(), [math.inf, math.inf])

                kl_oh = d.kl_divergence(
                    d.OneHotCategorical(probs=T([[1.0, 0.0, 0.0]])),
                    d.OneHotCategorical(probs=T([[1.0, 0.0, 0.0]])),
                )
                self.assertEqual(kl_oh.device.type, dev)
                np.testing.assert_allclose(kl_oh.detach().cpu().numpy(), [0.0], atol=1e-12)

                for pv, qv in ((1.0, 0.0), (0.5, 0.0), (0.5, 1.0)):
                    kb = d.kl_divergence(d.Bernoulli(probs=T([pv])), d.Bernoulli(probs=T([qv])))
                    self.assertEqual(kb.device.type, dev)
                    self.assertEqual(kb.detach().cpu().tolist(), [math.inf])
                for pv, qv in ((0.0, 0.0), (1.0, 1.0)):
                    kb0 = d.kl_divergence(d.Bernoulli(probs=T([pv])), d.Bernoulli(probs=T([qv])))
                    self.assertEqual(kb0.device.type, dev)
                    np.testing.assert_allclose(kb0.detach().cpu().numpy(), [0.0], atol=1e-12)

                n_kl64 = d.kl_divergence(
                    d.Normal(T([0.0], torch.float64), T([1e-20], torch.float64)),
                    d.Normal(T([0.0], torch.float64), T([1.0], torch.float64)),
                )
                np.testing.assert_allclose(n_kl64.detach().cpu().numpy(), [45.551701859880914], rtol=1e-12)

                n_kl32 = d.kl_divergence(
                    d.Normal(T([0.0, 0.0]), T([1e20, 1e-20])),
                    d.Normal(T([0.0, 0.0]), T([1.0, 1.0])),
                ).detach().cpu().numpy()
                self.assertTrue(np.isnan(n_kl32[0]))
                np.testing.assert_allclose([n_kl32[1]], [45.55170440673828], rtol=1e-6)

                norm_tiny = d.Normal(T([0.0], torch.float64), T([1e-40], torch.float64))
                np.testing.assert_allclose(norm_tiny.log_prob(T([0.0], torch.float64)).detach().cpu().numpy(), [91.18446518655716], rtol=1e-12)
                np.testing.assert_allclose(norm_tiny.entropy().detach().cpu().numpy(), [-90.68446518655716], rtol=1e-12)

                exp_tiny = d.Exponential(T([1e-35], torch.float64))
                np.testing.assert_allclose(exp_tiny.log_prob(T([0.0], torch.float64)).detach().cpu().numpy(), [-80.5904782547916], rtol=1e-12)
                np.testing.assert_allclose(exp_tiny.entropy().detach().cpu().numpy(), [81.5904782547916], rtol=1e-12)

                uni_tiny = d.Uniform(T([0.0], torch.float64), T([1e-35], torch.float64))
                np.testing.assert_allclose(uni_tiny.entropy().detach().cpu().numpy(), [-80.5904782547916], rtol=1e-12)
                np.testing.assert_allclose(uni_tiny.log_prob(T([0.0], torch.float64)).detach().cpu().numpy(), [80.5904782547916], rtol=1e-12)

    def test_distributions_utils_surface_and_contracts(self):
        # #19293: distributions.utils public symbols, broadcast_all dtype/device/error contract, and clamp_probs/probs_to_logits eps.
        for sym in (
            "broadcast_all",
            "clamp_probs",
            "probs_to_logits",
            "logits_to_probs",
            "vec_to_tril_matrix",
            "tril_matrix_to_vec",
            "euler_constant",
            "is_tensor_like",
            "lazy_property",
            "_sum_rightmost",
        ):
            self.assertTrue(hasattr(u, sym), msg=sym)

        self.assertEqual(u.euler_constant, 0.5772156649015329)
        self.assertTrue(u.is_tensor_like(torch.ones(1)))
        self.assertTrue(u.is_tensor_like(_DummyTorchFunctionTensor(torch.ones(1))))
        self.assertFalse(u.is_tensor_like(1.0))
        self.assertFalse(u.is_tensor_like([1.0]))

        a_s, b_s = u.broadcast_all(1.0, 2)
        self.assertEqual((a_s.dtype, b_s.dtype), (torch.float32, torch.float32))
        self.assertEqual((tuple(a_s.shape), tuple(b_s.shape)), ((), ()))
        self.assertEqual((float(a_s.item()), float(b_s.item())), (1.0, 2.0))

        for bad in ("x", None, [1.0]):
            with self.assertRaisesRegex(ValueError, "Input arguments must all be instances of Number"):
                u.broadcast_all(bad)

        for dev in _DEVICES:
            T = lambda v, dt=torch.float32: torch.tensor(v, dtype=dt, device=dev)
            with self.subTest(device=dev), _guard(dev):
                f64 = T([1.0], torch.float64)
                f32 = T([1.0, 2.0], torch.float32)
                i32 = T([1, 2], torch.int32)
                i64 = T([1, 2], torch.int64)
                f16 = T([1.0], torch.float16)

                x1, y1 = u.broadcast_all(f64, 3.0)
                self.assertEqual((x1.dtype, y1.dtype), (torch.float64, torch.float64))
                self.assertEqual((x1.device.type, y1.device.type), (dev, dev))
                self.assertEqual(y1.detach().cpu().tolist(), [3.0])

                x2, y2 = u.broadcast_all(3.0, f64)
                self.assertEqual((x2.dtype, y2.dtype), (torch.float64, torch.float64))
                self.assertEqual((x2.device.type, y2.device.type), (dev, dev))
                self.assertEqual(x2.detach().cpu().tolist(), [3.0])

                _, y_f32_2 = u.broadcast_all(f32, 2)
                self.assertEqual(y_f32_2.dtype, torch.float32)
                self.assertEqual(y_f32_2.detach().cpu().tolist(), [2.0, 2.0])

                _, y_i32 = u.broadcast_all(i32, 1.5)
                self.assertEqual(y_i32.dtype, torch.int32)
                self.assertEqual(y_i32.detach().cpu().tolist(), [1, 1])

                _, y_i64 = u.broadcast_all(i64, True)
                self.assertEqual(y_i64.dtype, torch.int64)
                self.assertEqual(y_i64.detach().cpu().tolist(), [1, 1])

                _, y_f16 = u.broadcast_all(f16, 1.0)
                self.assertEqual(y_f16.dtype, torch.float16)
                self.assertEqual(y_f16.device.type, dev)

                _, y_0d = u.broadcast_all(f64, torch.tensor(2.0, dtype=torch.float32, device=dev))
                self.assertEqual(y_0d.dtype, torch.float32)
                self.assertEqual(tuple(y_0d.shape), (1,))

                with self.assertRaisesRegex(RuntimeError, "must match the size of tensor b"):
                    u.broadcast_all(torch.ones(2, device=dev), torch.ones(3, device=dev))

                # Distribution constructor scalar inheritance (dtype + device)
                n_a = d.Normal(T([0.0], torch.float64), 0.5)
                n_b = d.Normal(0.0, T([0.5], torch.float64))
                uni = d.Uniform(T([0.0], torch.float64), 1.0)
                for dist_obj, p1, p2 in ((n_a, n_a.loc, n_a.scale), (n_b, n_b.loc, n_b.scale), (uni, uni.low, uni.high)):
                    self.assertEqual((p1.dtype, p2.dtype), (torch.float64, torch.float64))
                    self.assertEqual((p1.device.type, p2.device.type), (dev, dev))
                    s_draw = dist_obj.sample((2,))
                    self.assertEqual(s_draw.dtype, torch.float64)
                    self.assertEqual(s_draw.device.type, dev)

                # clamp_probs and probs_to_logits across f16 / bf16 / f32 / f64
                self.assertEqual(
                    u.clamp_probs(T([0.0, 0.5, 1.0, 1.5, -0.5], torch.float16)).detach().cpu().tolist(),
                    [0.0009765625, 0.5, 0.9990234375, 0.9990234375, 0.0009765625],
                )
                self.assertEqual(
                    u.clamp_probs(T([2.4e-4, 0.999], torch.float16)).detach().cpu().tolist(),
                    [0.0009765625, 0.9990234375],
                )
                self.assertEqual(
                    u.clamp_probs(T([0.0, 0.5, 1.0, 1.5, -0.5], torch.bfloat16)).detach().cpu().tolist(),
                    [0.0078125, 0.5, 0.9921875, 0.9921875, 0.0078125],
                )
                c_f64 = u.clamp_probs(T([0.0, 0.5, 1.0, 1.5, -0.5], torch.float64)).detach().cpu().tolist()
                self.assertEqual(c_f64[0], 2.220446049250313e-16)
                self.assertLess(c_f64[2], 1.0)
                self.assertEqual(c_f64[2], 1.0 - 2.220446049250313e-16)

                with self.assertRaisesRegex(TypeError, "torch.finfo\\(\\) requires a floating point input type"):
                    u.clamp_probs(T([0, 1], torch.int32))

                self.assertEqual(
                    u.probs_to_logits(T([0.0, 0.5, 1.0], torch.float16)).detach().cpu().tolist(),
                    [-6.9296875, -0.693359375, -0.0009775161743164062],
                )
                self.assertEqual(
                    u.probs_to_logits(T([0.0, 0.5, 1.0], torch.float16), is_binary=True).detach().cpu().tolist(),
                    [-6.9296875, 0.0, 6.9296875],
                )
                self.assertEqual(
                    u.probs_to_logits(T([0.0, 0.5, 1.0], torch.bfloat16)).detach().cpu().tolist(),
                    [-4.84375, -0.69140625, -0.00787353515625],
                )
                self.assertEqual(
                    u.probs_to_logits(T([0.0, 0.5, 1.0], torch.bfloat16), is_binary=True).detach().cpu().tolist(),
                    [-4.84375, 0.0, 4.84375],
                )
                np.testing.assert_allclose(
                    u.probs_to_logits(T([0.0, 0.5, 1.0], torch.float32), is_binary=True).detach().cpu().numpy(),
                    [-15.942384719848633, 0.0, 15.942384719848633],
                    rtol=1e-6,
                )
                np.testing.assert_allclose(
                    u.probs_to_logits(T([0.0, 0.5, 1.0], torch.float64)).detach().cpu().numpy(),
                    [-36.04365338911715, -0.6931471805599453, -2.220446049250313e-16],
                    rtol=1e-12,
                    atol=1e-20,
                )
                np.testing.assert_allclose(
                    u.probs_to_logits(T([0.0, 0.5, 1.0], torch.float64), is_binary=True).detach().cpu().numpy(),
                    [-36.04365338911715, 0.0, 36.04365338911715],
                    rtol=1e-12,
                )

                # vec_to_tril_matrix and tril_matrix_to_vec (1D + batched + error paths)
                tril_m = u.vec_to_tril_matrix(T([1.0, 2.0, 3.0]), diag=-1)
                self.assertEqual(tril_m.device.type, dev)
                self.assertEqual(tril_m.detach().cpu().tolist(), [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 3.0, 0.0]])
                vec_out = u.tril_matrix_to_vec(T([[1.0, 0.0, 0.0], [2.0, 3.0, 0.0], [4.0, 5.0, 6.0]]), diag=-1)
                self.assertEqual(vec_out.detach().cpu().tolist(), [2.0, 4.0, 5.0])

                batched_v = torch.arange(12, dtype=torch.float64, device=dev).reshape(2, 6)
                batched_m = u.vec_to_tril_matrix(batched_v, diag=0)
                self.assertEqual(tuple(batched_m.shape), (2, 3, 3))
                np.testing.assert_array_equal(
                    u.tril_matrix_to_vec(batched_m, diag=0).detach().cpu().numpy(),
                    batched_v.detach().cpu().numpy(),
                )

                with self.assertRaisesRegex(ValueError, "cannot be expressed as the lower triangular part"):
                    u.vec_to_tril_matrix(T([1.0, 2.0]))
                with self.assertRaisesRegex(ValueError, "diag \\(2\\) provided is outside \\[-2, 1\\]"):
                    u.tril_matrix_to_vec(torch.eye(2, device=dev), diag=2)


if __name__ == "__main__":
    unittest.main()
