"""Regression suite for Final Compat Batch 45 (#19192, #19191, #19190, #19187, #19183, #19181)."""

import pickle
import warnings
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.convert_parameters import parameters_to_vector as cp_ptv, vector_to_parameters as cp_vtp
from torch.utils.data import DataLoader, RandomSampler, SubsetRandomSampler, TensorDataset


class TestIssue19192ChannelsLastAndMemoryFormat:
    def test_memory_format_singletons_and_legacy_alias(self):
        for name in ("channels_last", "channels_last_3d", "contiguous_format", "preserve_format"):
            fmt = getattr(torch, name)
            assert type(fmt) is torch.memory_format
            assert isinstance(fmt, torch.memory_format)
            assert repr(fmt) == f"torch.{name}"
            assert str(fmt) == f"torch.{name}"
            assert (fmt == name) is False
            assert (fmt != name) is True
            assert pickle.loads(pickle.dumps(fmt)) is fmt

        legacy = torch.legacy_contiguous_format
        assert isinstance(legacy, torch.memory_format)
        assert legacy is torch.contiguous_format
        assert repr(legacy) == "torch.contiguous_format"
        assert pickle.loads(pickle.dumps(legacy)) is torch.contiguous_format

        with pytest.raises(TypeError, match="cannot create 'torch.memory_format' instances"):
            torch.memory_format()
        with pytest.raises(TypeError, match="cannot create 'torch.memory_format' instances"):
            torch.memory_format("channels_last")

    def test_4d_channels_last_empty_to_contiguous_and_clone(self):
        cl = torch.channels_last
        e_cpu = torch.empty((2, 3, 4, 4), device="cpu", memory_format=cl)
        assert e_cpu.stride() == (48, 1, 12, 3)
        assert not e_cpu.is_contiguous()
        assert e_cpu.is_contiguous(memory_format=cl)

        e_def = torch.empty((2, 3, 4, 5), memory_format=cl, requires_grad=True)
        assert e_def.stride() == (60, 1, 15, 3)
        assert e_def.requires_grad
        assert e_def.is_contiguous(memory_format=cl)

        x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
        el = torch.empty_like(x, memory_format=cl)
        assert el.stride() == (48, 1, 12, 3)
        assert el.is_contiguous(memory_format=cl)

        zl = torch.zeros_like(x, memory_format=cl)
        assert zl.stride() == (48, 1, 12, 3)
        assert zl.is_contiguous(memory_format=cl)

        for convert in (
            lambda t: t.to(memory_format=cl),
            lambda t: t.contiguous(memory_format=cl),
            lambda t: t.clone(memory_format=cl),
            lambda t: torch.clone(t, memory_format=cl),
        ):
            src = x.clone().requires_grad_(True)
            out = convert(src)
            assert out.stride() == (48, 1, 12, 3)
            assert not out.is_contiguous()
            assert out.is_contiguous(memory_format=cl)
            assert torch.equal(out.detach(), x)
            (out * 2.0).sum().backward()
            assert torch.equal(src.grad, torch.full_like(x, 2.0))

        nhwc = x.contiguous(memory_format=cl)
        assert nhwc.contiguous(memory_format=cl) is nhwc
        assert nhwc.to(memory_format=cl) is nhwc
        preserved = nhwc.clone()
        assert preserved.stride() == (48, 1, 12, 3)
        assert preserved.is_contiguous(memory_format=cl)
        back_nchw = nhwc.clone(memory_format=torch.contiguous_format)
        assert back_nchw.stride() == (48, 16, 4, 1)
        assert back_nchw.is_contiguous()
        assert torch.equal(back_nchw, x)

    def test_4d_channels_last_edge_shapes_and_rank_errors(self):
        cl = torch.channels_last
        for shape, expected_stride in (
            ((2, 0, 4, 4), (0, 1, 0, 0)),
            ((0, 3, 4, 4), (48, 1, 12, 3)),
            ((2, 1, 4, 4), (16, 1, 4, 1)),
            ((1, 3, 1, 1), (3, 1, 3, 3)),
        ):
            t = torch.empty(shape, memory_format=cl)
            assert t.stride() == expected_stride
            assert t.is_contiguous(memory_format=cl)

        bad = torch.zeros(2, 3, 4)
        assert not bad.is_contiguous(memory_format=cl)
        with pytest.raises(RuntimeError, match="required rank 4 tensor to use channels_last format"):
            torch.empty((2, 3, 4), memory_format=cl)
        with pytest.raises(RuntimeError, match="required rank 4 tensor to use channels_last format"):
            torch.empty_like(bad, memory_format=cl)
        with pytest.raises(RuntimeError, match="required rank 4 tensor to use channels_last format"):
            bad.to(memory_format=cl)
        with pytest.raises(RuntimeError, match="required rank 4 tensor to use channels_last format"):
            bad.contiguous(memory_format=cl)
        with pytest.raises(RuntimeError, match="required rank 4 tensor to use channels_last format"):
            bad.clone(memory_format=cl)

        for zero_sh in ((2, 0, 4, 4), (0, 3, 4, 4), (2, 3, 0, 4), (2, 3, 4, 0), (0, 0, 0, 0), (2, 1, 0, 4)):
            nchw_z = torch.empty(zero_sh)
            assert nchw_z.is_contiguous()
            assert not nchw_z.is_contiguous(memory_format=cl)
            cl_z = nchw_z.contiguous(memory_format=cl)
            assert cl_z.is_contiguous(memory_format=cl)

        for zero_5d in ((2, 0, 2, 2, 2), (0, 3, 2, 2, 2), (2, 3, 0, 2, 2)):
            ncdhw_z = torch.empty(zero_5d)
            assert not ncdhw_z.is_contiguous(memory_format=torch.channels_last_3d)
            assert torch.empty(zero_5d, memory_format=torch.channels_last_3d).is_contiguous(
                memory_format=torch.channels_last_3d
            )

        x_pf = torch.randn(2, 3, 4, 4)
        assert x_pf.is_contiguous(memory_format=torch.preserve_format)
        assert not x_pf.to(memory_format=cl).is_contiguous(memory_format=torch.preserve_format)
        assert not x_pf.transpose(1, 2).is_contiguous(memory_format=torch.preserve_format)

        with pytest.raises(TypeError):
            torch.empty_like(x_pf, memory_format="channels_last")
        with pytest.raises(TypeError):
            x_pf.clone(memory_format="channels_last")
        with pytest.raises(TypeError):
            x_pf.is_contiguous(memory_format="channels_last")

        x5 = torch.empty((2, 3, 2, 2, 2), memory_format=torch.channels_last_3d)
        assert x5.stride() == (24, 1, 12, 6, 3)
        assert x5.is_contiguous(memory_format=torch.channels_last_3d)


class TestIssue19191InitDeviceAndAliases:
    def test_eye_dirac_sparse_preserve_cpu_device_and_identity(self):
        t_eye = torch.empty((3, 4), device="cpu", requires_grad=True)
        r_eye = nn.init.eye_(t_eye)
        assert r_eye is t_eye
        assert t_eye.device.type == "cpu"
        assert t_eye.requires_grad
        np.testing.assert_array_equal(t_eye.detach().numpy(), np.eye(3, 4, dtype=np.float32))

        t_zero = torch.empty((0, 3), device="cpu")
        assert nn.init.eye_(t_zero) is t_zero
        assert t_zero.shape == torch.Size([0, 3])
        with pytest.raises(ValueError, match="Only tensors with 2 dimensions are supported"):
            nn.init.eye_(torch.empty(3))

        t_dirac = torch.empty((4, 2, 3, 3), device="cpu", requires_grad=True)
        r_dirac = nn.init.dirac_(t_dirac, groups=2)
        assert r_dirac is t_dirac
        assert t_dirac.device.type == "cpu"
        assert t_dirac.requires_grad
        assert float(t_dirac.detach().sum().item()) == 4.0

        t_sparse = torch.empty((6, 4), device="cpu", requires_grad=True)
        r_sparse = nn.init.sparse_(t_sparse, sparsity=0.5, std=0.02)
        assert r_sparse is t_sparse
        assert t_sparse.device.type == "cpu"
        assert t_sparse.requires_grad
        assert int((t_sparse.detach() == 0).sum().item()) == 3 * 4

    def test_deprecated_non_underscore_init_aliases(self):
        cases = (
            ("eye", (3, 3), ()),
            ("dirac", (2, 3, 3), ()),
            ("orthogonal", (3, 4), ()),
            ("sparse", (4, 3), (0.5, 0.01)),
            ("uniform", (2, 3), (-1.0, 1.0)),
            ("normal", (2, 3), (0.0, 0.5)),
            ("constant", (2, 3), (2.5,)),
            ("xavier_uniform", (2, 3), ()),
            ("xavier_normal", (2, 3), ()),
            ("kaiming_uniform", (2, 3), ()),
            ("kaiming_normal", (2, 3), ()),
        )
        for alias, shape, extra_args in cases:
            t = torch.empty(shape, device="cpu")
            with pytest.warns(FutureWarning, match=rf"nn\.init\.{alias}.*deprecated.*nn\.init\.{alias}_"):
                out = getattr(nn.init, alias)(t, *extra_args)
            assert out is t
            assert t.device.type == "cpu"


class TestIssue19190DelattrAndNormReparametrizations:
    def test_del_parameter_allows_tensor_and_scalar_reassignment(self):
        m = nn.Linear(2, 2)
        del m.weight
        m.weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        assert not isinstance(m.weight, nn.Parameter)
        assert "weight" not in dict(m.named_parameters())
        assert sorted(m.state_dict().keys()) == ["bias"]

        m2 = nn.Linear(2, 2)
        del m2.weight
        m2.weight = 123
        assert m2.weight == 123
        assert "weight" not in dict(m2.named_parameters())

    def test_spectral_norm_and_weight_norm_roundtrip(self):
        m_sn = nn.utils.spectral_norm(nn.Linear(3, 2))
        assert hasattr(m_sn, "weight_orig")
        y_sn = m_sn(torch.ones(2, 3))
        assert y_sn.shape == torch.Size([2, 2])
        y_sn.sum().backward()
        assert m_sn.weight_orig.grad is not None
        nn.utils.remove_spectral_norm(m_sn)
        assert not hasattr(m_sn, "weight_orig")
        assert isinstance(m_sn.weight, nn.Parameter)

        m_wn = nn.utils.weight_norm(nn.Linear(3, 2))
        assert hasattr(m_wn, "weight_g") and hasattr(m_wn, "weight_v")
        y_wn = m_wn(torch.ones(2, 3))
        assert y_wn.shape == torch.Size([2, 2])
        y_wn.sum().backward()
        assert m_wn.weight_g.grad is not None and m_wn.weight_v.grad is not None
        nn.utils.remove_weight_norm(m_wn)
        assert not hasattr(m_wn, "weight_g")
        assert isinstance(m_wn.weight, nn.Parameter)

        m_psn = nn.utils.parametrizations.spectral_norm(nn.Linear(3, 2))
        assert hasattr(m_psn, "parametrizations")
        y_psn = m_psn(torch.ones(2, 3))
        assert y_psn.shape == torch.Size([2, 2])
        y_psn.sum().backward()


class TestIssue19187DataLoaderAndSamplerContracts:
    def test_manual_seed_controls_default_samplers_and_dataloader_shuffle(self):
        torch.manual_seed(1234)
        r1 = list(RandomSampler(range(12)))
        torch.manual_seed(1234)
        r2 = list(RandomSampler(range(12)))
        torch.manual_seed(5678)
        r3 = list(RandomSampler(range(12)))
        assert r1 == r2
        assert r1 != r3

        torch.manual_seed(1234)
        rr1 = list(RandomSampler(range(12), replacement=True, num_samples=15))
        torch.manual_seed(1234)
        rr2 = list(RandomSampler(range(12), replacement=True, num_samples=15))
        assert rr1 == rr2

        torch.manual_seed(1234)
        s1 = list(SubsetRandomSampler([10, 20, 30, 40, 50, 60]))
        torch.manual_seed(1234)
        s2 = list(SubsetRandomSampler([10, 20, 30, 40, 50, 60]))
        assert s1 == s2
        assert list(SubsetRandomSampler([])) == []

        ds = TensorDataset(torch.arange(12))
        torch.manual_seed(77)
        b1 = [batch[0].tolist() for batch in DataLoader(ds, batch_size=3, shuffle=True)]
        torch.manual_seed(77)
        b2 = [batch[0].tolist() for batch in DataLoader(ds, batch_size=3, shuffle=True)]
        assert b1 == b2

    def test_dataloader_and_random_sampler_validation(self):
        ds = TensorDataset(torch.arange(6))
        with pytest.raises(ValueError, match="num_workers option should be non-negative"):
            DataLoader(ds, num_workers=-1)
        with pytest.raises(ValueError, match="prefetch_factor option could only be specified"):
            DataLoader(ds, num_workers=0, prefetch_factor=2)
        with pytest.raises(ValueError, match="persistent_workers option needs num_workers > 0"):
            DataLoader(ds, num_workers=0, persistent_workers=True)
        with pytest.raises(ValueError, match="timeout option should be non-negative"):
            DataLoader(ds, timeout=-1)

        with pytest.raises(ValueError, match="num_samples should be a positive integer value"):
            RandomSampler(range(10), num_samples=0)
        with pytest.raises(ValueError, match="num_samples should be a positive integer value"):
            RandomSampler(range(10), num_samples=-3)
        with pytest.raises(ValueError, match="num_samples should be a positive integer value"):
            RandomSampler(range(10), num_samples=1.5)
        with pytest.raises(ValueError, match="num_samples should be a positive integer value"):
            RandomSampler([])
        with pytest.raises(TypeError, match="replacement should be a boolean value"):
            RandomSampler(range(10), replacement=1)


def _fresh_contract_module():
    class ContractMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.ones(2))
            self.register_buffer("b", torch.zeros(2))
            self.sub = nn.ReLU()
            self.plain = 42

    return ContractMod()


class TestIssue19183ModuleAndSequentialContracts:
    def test_private_underscore_parameters_buffers_and_property_collision(self):
        m = _fresh_contract_module()
        m._p = nn.Parameter(torch.ones(3))
        m._b = nn.Buffer(torch.zeros(3))
        m._cache = torch.ones(2)
        assert list(m._parameters.keys()) == ["p", "_p"]
        assert list(m._buffers.keys()) == ["b", "_b"]
        assert [n for n, _ in m.named_parameters()] == ["p", "_p"]
        assert [n for n, _ in m.named_buffers()] == ["b", "_b"]
        assert "_p" in m.state_dict() and "_b" in m.state_dict()
        assert "_cache" not in m.state_dict()

        with pytest.raises(TypeError, match="as parameter '_p'"):
            m._p = 123
        with pytest.raises(TypeError, match="as parameter '_p'"):
            m._p = torch.ones(2)
        with pytest.raises(TypeError, match="as buffer '_b'"):
            m._b = 5

        m._plain = 1
        with pytest.raises(KeyError, match="attribute '_plain' already exists"):
            m._plain = nn.Buffer(torch.ones(2))

        del m._p
        assert "_p" not in dict(m.named_parameters())
        m._p = nn.Parameter(torch.ones(4))
        assert "_p" in dict(m.named_parameters())

        class PropMod(nn.Module):
            def __init__(self):
                super().__init__()
                self._x = nn.Parameter(torch.ones(2))

            @property
            def x(self):
                return self._x

            @x.setter
            def x(self, val):
                self._x = val

        pm = PropMod()
        assert list(pm._parameters.keys()) == ["_x"]
        with pytest.raises(KeyError, match="attribute 'x' already exists"):
            pm.x = nn.Parameter(torch.zeros(2))

    def test_none_submodule_del_reuse_add_module_and_register_buffer_collision(self):
        m = _fresh_contract_module()
        m.sub = None
        with pytest.raises(TypeError, match="as child module 'sub'"):
            m.sub = 123
        with pytest.raises(TypeError, match="as child module 'sub'"):
            m.sub = torch.ones(2)
        assert "sub" in m._modules

        m2 = _fresh_contract_module()
        del m2.p
        m2.p = nn.Buffer(torch.ones(2))
        assert "p" in dict(m2.named_buffers())
        assert "p" not in dict(m2.named_parameters())

        m3 = _fresh_contract_module()
        m3.add_module("a", None)
        assert list(m3._modules.keys()) == ["sub", "a"]
        m3.add_module("a", nn.ReLU())
        assert isinstance(m3.a, nn.ReLU)

        m4 = _fresh_contract_module()
        m4.b = nn.ReLU()
        assert "b" not in dict(m4.named_buffers())
        assert "b" in dict(m4._modules)
        with pytest.raises(KeyError, match="attribute 'b' already exists"):
            m4.register_buffer("b", torch.ones(2))
        assert isinstance(m4.b, nn.ReLU)

    def test_sequential_parameter_replacement_and_overwrite_guards(self):
        seq = nn.Sequential(nn.Linear(2, 2), nn.ReLU())
        seq[0] = nn.Parameter(torch.ones(2))
        assert list(seq._parameters.keys()) == ["0"]
        assert list(seq._modules.keys()) == ["1"]
        assert list(seq.state_dict().keys()) == ["0"]

        seq_attr = nn.Sequential(nn.Linear(2, 2), nn.ReLU())
        setattr(seq_attr, "0", nn.Parameter(torch.ones(2)))
        assert list(seq_attr._parameters.keys()) == ["0"]
        assert list(seq_attr._modules.keys()) == ["1"]

        seq_del = nn.Sequential(nn.ReLU(), nn.Identity())
        delattr(seq_del, "0")
        assert list(seq_del._modules.keys()) == ["1"]

        s = nn.Sequential(nn.Identity())
        s.p = nn.Parameter(torch.ones(2))
        with pytest.raises(TypeError, match="as parameter 'p'"):
            s.p = nn.ReLU()
        with pytest.raises(TypeError, match="as parameter 'p'"):
            s.p = 123
        assert list(s._parameters.keys()) == ["p"]
        assert [n for n, _ in s.named_children()] == ["0"]

        s2 = nn.Sequential(nn.Identity())
        s2.register_buffer("b", torch.zeros(2))
        with pytest.raises(TypeError, match="as buffer 'b'"):
            s2.b = 123
        assert list(s2._buffers.keys()) == ["b"]


class TestIssue19181PublicApisAndTensorShape:
    def test_tensor_shape_is_torch_size(self):
        t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        assert isinstance(t.shape, tuple)
        assert isinstance(t.shape, torch.Size)
        assert type(t.shape).__name__ == "Size"
        assert repr(t.shape) == "torch.Size([2, 3])"
        assert t.shape.numel() == 6
        assert isinstance(t.shape[1:], torch.Size)
        assert type(torch.Tensor.shape).__name__ == "getset_descriptor"

        scalar = torch.tensor(5.0)
        assert scalar.shape == torch.Size([])
        assert isinstance(scalar.shape, torch.Size)
        assert scalar.shape.numel() == 1

        import gc
        import weakref
        import jittor as jt
        from jittor.compat.torch.frontend import make_tensor_type
        tmp_type = make_tensor_type(jt)
        wr = weakref.ref(tmp_type)
        del tmp_type
        gc.collect()
        assert wr() is None
        p_adam = nn.Parameter(torch.tensor([1.0, 2.0]))
        p_adam.grad = torch.tensor([0.1, 0.2])
        torch.optim.Adam([p_adam], lr=1e-2).step()

    def test_func_vjp_contracts(self):
        x = torch.tensor([2.0, 3.0])
        y, vjp_fn = torch.func.vjp(lambda z: z * z, x)
        assert y.tolist() == [4.0, 9.0]
        assert not y.requires_grad
        (gx1,) = vjp_fn(torch.tensor([1.0, 1.0]))
        (gx2,) = vjp_fn(torch.tensor([1.0, 0.0]))
        assert gx1.tolist() == [4.0, 6.0]
        assert gx2.tolist() == [4.0, 0.0]

        y_d, vjp_d = torch.func.vjp(
            lambda d: d["a"] * d["b"],
            {"a": torch.tensor([2.0]), "b": torch.tensor([5.0])},
        )
        assert y_d.tolist() == [10.0]
        (gd,) = vjp_d(torch.tensor([1.0]))
        assert gd["a"].tolist() == [5.0] and gd["b"].tolist() == [2.0]

        y_aux, vjp_aux, aux = torch.func.vjp(
            lambda a, b: (a * b + a, a + b),
            torch.tensor([2.0, 3.0]),
            torch.tensor([4.0, 5.0]),
            has_aux=True,
        )
        assert y_aux.tolist() == [10.0, 18.0]
        assert aux.tolist() == [6.0, 8.0]
        assert not aux.requires_grad
        ga, gb = vjp_aux(torch.ones_like(y_aux))
        assert ga.tolist() == [5.0, 6.0] and gb.tolist() == [2.0, 3.0]

        ho = torch.func.grad(
            lambda z: torch.func.vjp(lambda u: u ** 3, z)[1](torch.ones_like(z))[0].sum()
        )(torch.tensor([2.0, 3.0]))
        assert ho.tolist() == [12.0, 18.0]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, vjp_unused = torch.func.vjp(
                lambda a, b: a * 2.0, torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])
            )
            gu0, gu1 = vjp_unused(torch.tensor([1.0, 1.0]))
        assert gu0.tolist() == [2.0, 2.0] and gu1.tolist() == [0.0, 0.0]
        assert not [w for w in caught if "does not depend on the loss" in str(w.message)]

        with pytest.raises(ValueError, match="must be Tensor"):
            torch.func.vjp(lambda a, n: a * n, torch.tensor([2.0]), 3)
        with pytest.raises(RuntimeError, match="Expected tensors"):
            torch.func.vjp(lambda a: (a * 2.0, "tag"), torch.tensor([2.0]), has_aux=True)

    def test_frac_and_gradient(self):
        src = torch.tensor([-1.75, 0.0, 2.5], requires_grad=True)
        res = torch.frac(src)
        np.testing.assert_allclose(res.detach().numpy(), [-0.75, 0.0, 0.5], atol=1e-6)
        res.sum().backward()
        assert src.grad.tolist() == [1.0, 1.0, 1.0]

        out = torch.empty(0)
        assert torch.frac(torch.tensor([-1.25, 1.25, 3.0]), out=out) is out
        np.testing.assert_allclose(out.numpy(), [-0.25, 0.25, 0.0], atol=1e-6)
        out_big = torch.empty(5)
        with pytest.warns(UserWarning, match="resized"):
            assert torch.frac(torch.tensor([-1.25, 1.25, 3.0]), out=out_big) is out_big
        assert out_big.shape == torch.Size([3])
        with pytest.raises(RuntimeError, match="Found dtype Long but expected Float"):
            torch.frac(torch.tensor([1.5, -2.5]), out=torch.zeros(2, dtype=torch.int64))

        inp = torch.tensor([-2.5, 1.75])
        assert inp.frac_() is inp
        np.testing.assert_allclose(inp.numpy(), [-0.5, 0.75], atol=1e-6)

        with pytest.raises(NotImplementedError):
            torch.frac(torch.tensor([1, 2], dtype=torch.int64))

        assert torch.gradient(torch.tensor(3.0)) == ()
        (g1,) = torch.gradient(torch.tensor([1.0, 2.0, 4.0, 8.0]))
        np.testing.assert_allclose(g1.numpy(), [1.0, 1.5, 3.0, 4.0], atol=1e-6)

        (g_e2,) = torch.gradient(torch.tensor([1.0, 2.0, 4.0, 7.0]), edge_order=2)
        np.testing.assert_allclose(g_e2.numpy(), [0.5, 1.5, 2.5, 3.5], atol=1e-6)

        coords = torch.tensor([0.0, 1.0, 3.0, 6.0])
        vals = torch.tensor([1.0, 2.0, 5.0, 10.0], requires_grad=True)
        (g_nu,) = torch.gradient(vals, spacing=[coords], edge_order=2)
        np.testing.assert_allclose(
            g_nu.detach().numpy(),
            [5.0 / 6.0, 7.0 / 6.0, 47.0 / 30.0, 53.0 / 30.0],
            atol=1e-5,
        )
        g_nu.sum().backward()
        assert vals.grad is not None

        g2d_0, g2d_1 = torch.gradient(
            torch.tensor([[1.0, 2.0, 4.0], [3.0, 5.0, 9.0]]), spacing=[2.0, 0.5]
        )
        np.testing.assert_allclose(g2d_0.numpy(), [[1.0, 1.5, 2.5], [1.0, 1.5, 2.5]], atol=1e-6)
        np.testing.assert_allclose(g2d_1.numpy(), [[2.0, 3.0, 4.0], [4.0, 6.0, 8.0]], atol=1e-6)

        (g_int,) = torch.gradient(torch.tensor([1, 2, 4]))
        assert g_int.dtype == torch.float32
        np.testing.assert_allclose(g_int.numpy(), [1.0, 1.5, 2.0], atol=1e-6)

        with pytest.raises(RuntimeError, match="at least edge_order\\+1"):
            torch.gradient(torch.tensor([1.0, 2.0]), edge_order=2)
        with pytest.raises(RuntimeError, match="only supports edge_order=1 and edge_order=2"):
            torch.gradient(torch.tensor([1.0, 2.0, 3.0]), edge_order=3)

    def test_hfft_ihfft_multilabel_margin_loss_and_parameter_vectors(self):
        h = torch.fft.hfft(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        np.testing.assert_allclose(h.numpy(), [15.0, -4.0, 0.0, -1.0, 0.0, -4.0], atol=1e-5)
        ih = torch.fft.ihfft(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        np.testing.assert_allclose(
            ih.numpy(),
            np.array([2.5 + 0.0j, -0.5 - 0.5j, -0.5 + 0.0j], dtype=np.complex64),
            atol=1e-5,
        )
        sig = torch.tensor([1.5, -0.5, 2.0, 0.25])
        np.testing.assert_allclose(torch.fft.hfft(torch.fft.ihfft(sig), n=4).numpy(), sig.numpy(), atol=1e-5)

        x_ml = torch.tensor([[0.1, 0.2, 0.4, 0.8], [0.5, -0.2, 0.3, 0.1]], requires_grad=True)
        t_ml = torch.tensor([[3, 0, -1, 1], [0, 2, -1, -1]], dtype=torch.long)
        loss_none = F.multilabel_margin_loss(x_ml, t_ml, reduction="none")
        np.testing.assert_allclose(loss_none.detach().numpy(), [0.85, 0.55], atol=1e-6)
        loss_mean = nn.MultiLabelMarginLoss()(x_ml, t_ml)
        np.testing.assert_allclose(float(loss_mean.item()), 0.70, atol=1e-6)
        loss_mean.backward()
        np.testing.assert_allclose(
            x_ml.grad.numpy(),
            [[-0.25, 0.25, 0.25, -0.25], [-0.25, 0.25, -0.25, 0.25]],
            atol=1e-6,
        )

        x_eq = torch.tensor([1.0, 0.0], requires_grad=True)
        l_eq = F.multilabel_margin_loss(x_eq, torch.tensor([0, -1], dtype=torch.long))
        l_eq.backward()
        assert float(l_eq.item()) == 0.0 and x_eq.grad.tolist() == [0.0, 0.0]

        with pytest.raises(RuntimeError, match="expected scalar type Long"):
            F.multilabel_margin_loss(torch.ones(2), torch.ones(2))
        with pytest.raises(RuntimeError, match="out of range"):
            F.multilabel_margin_loss(torch.ones(2), torch.tensor([2, -1], dtype=torch.long))
        with pytest.raises(RuntimeError, match="out of range"):
            F.multilabel_margin_loss(torch.ones(1, 4), torch.tensor([[0, -1, 99, -1]], dtype=torch.long))
        with pytest.raises(RuntimeError, match="out of range"):
            F.multilabel_margin_loss(torch.ones(1, 4), torch.tensor([[0, -1, -2, -1]], dtype=torch.long))

        p0 = nn.Parameter(torch.tensor([1.0, 2.0]))
        p1 = nn.Parameter(torch.tensor([[3.0], [4.0]]))
        vec = nn.utils.parameters_to_vector([p0, p1])
        assert vec.tolist() == [1.0, 2.0, 3.0, 4.0]
        assert cp_ptv is nn.utils.parameters_to_vector
        assert cp_vtp is nn.utils.vector_to_parameters
        (vec * 2.0).sum().backward()
        assert p0.grad.tolist() == [2.0, 2.0]

        nn.utils.vector_to_parameters(torch.tensor([5.0, 6.0, 7.0, 8.0]), [p0, p1])
        assert p0.tolist() == [5.0, 6.0]
        assert p1.tolist() == [[7.0], [8.0]]
        assert p0.requires_grad and p1.requires_grad
        with pytest.raises(TypeError, match="expected torch.Tensor"):
            nn.utils.vector_to_parameters([1.0, 2.0, 3.0, 4.0], [p0, p1])
