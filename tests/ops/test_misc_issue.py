
from _helpers import capability as _test_capability
# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: Dun Liang <randonlang@gmail.com>. 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest
import pytest
import jittor as jt
import numpy as np

from _helpers.child_process import run_python_child
from _helpers.torch_runtime import import_torch_modules, modules_available


torch = None
has_torch = modules_available("torch")


def setUpModule():
    global torch
    if has_torch:
        (torch,) = import_torch_modules("torch")


_REAL_TORCH_PREAMBLE = """import os
import sys
sys.path.insert(0, os.environ[\"REAL_TORCH_SITE\"])
"""


class TestMiscIssue(unittest.TestCase):
    @unittest.skipIf(not has_torch, "No independent Torch found")
    def test_issue4(self):
        # import with pytorch cause segfault
        src = _REAL_TORCH_PREAMBLE + """N = 100
import jittor as jt
a = jt.random([N, N])
b = a.broadcast([N,N,N], dims=[0]) * a.broadcast([N,N,N], dims=[2])
b = b.sum(1)
b.sync()

import torch
A = torch.rand(N, N)
torch.matmul(A, A)
"""
        run_python_child(["-c", src], check=True)
        src = _REAL_TORCH_PREAMBLE + """N = 100
import torch
A = torch.rand(N, N)
torch.matmul(A, A)

import jittor as jt
a = jt.random([N, N])
b = a.broadcast([N,N,N], dims=[0]) * a.broadcast([N,N,N], dims=[2])
b = b.sum(1)
b.sync()
"""
        run_python_child(["-c", src], check=True)

    @unittest.skipIf(not has_torch, "No independent Torch found")
    def test_mkl_conflict1(self):
        if not _test_capability.library_enabled('mkl', backend=jt):
            return
        # import with pytorch cause segfault
        src = _REAL_TORCH_PREAMBLE + """
nchw = [2, 3, 100, 100]
oihw = [4, 3, 5, 5]
import jittor as jt
x = jt.random(nchw)
w = jt.random(oihw)
jt.mkl_ops.mkl_conv(x, w, 1, 1, 2, 2).sync()

jt.dirty_fix_pytorch_runtime_error()

import torch
m = torch.nn.Conv2d(3, 4, 5, 1, 2)
m(torch.rand(*nchw))

"""
        run_python_child(["-c", src], check=True)

    @unittest.skipIf(not has_torch, "No independent Torch found")
    def test_mkl_conflict2(self):
        if not _test_capability.library_enabled('mkl', backend=jt):
            return
        # import with pytorch cause segfault
        src = _REAL_TORCH_PREAMBLE + """
nchw = [2, 3, 100, 100]
oihw = [4, 3, 5, 5]

import torch
m = torch.nn.Conv2d(3, 4, 5, 1, 2)
m(torch.rand(*nchw))

import jittor as jt
x = jt.random(nchw)
w = jt.random(oihw)
jt.mkl_ops.mkl_conv(x, w, 1, 1, 2, 2).sync()


"""
        run_python_child(["-c", src], check=True)

    def test_cuda_lowsm(self):
        if not _test_capability.check_accelerator('cuda', backend=jt).enabled: return
        src = """
import jittor
from jittor.nn import matmul_transpose

a = jittor.ones((3,4,2), dtype="float32")
b = jittor.ones((5, 2), dtype="float32")
print(matmul_transpose(a, b))

from contextlib import ExitStack as _ProcessPolicyStack
import atexit as _process_policy_atexit
_process_policy_scopes = _ProcessPolicyStack()
_process_policy_atexit.register(_process_policy_scopes.close)
_process_policy_scopes.enter_context(jittor.runtime.scope(use_cuda=1))
a = jittor.ones((3,4,2), dtype="float32")
b = jittor.ones((5, 2), dtype="float32")
print(matmul_transpose(a, b))
"""
        assert run_python_child(["-c", src],
                                env={"cuda_archs": "52"}).returncode == 0

    def test_parallel(self):
        a = jt.code([4], "int", cpu_src="""
            #pragma omp parallel num_threads(4)
            @out(omp_get_thread_num()) = 456;
        """, cpu_header='#include <omp.h>').data
        assert (a==[456]*4).all(), a

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
    @jt.flag_scope(use_cuda=1)
    def test_reduce_opt(self):
        a = jt.random((16,512,38,38))
        b = jt.random((16,512,38,38))
        jt.sync([a, b])
        with jt.profile_scope(rerun=10, warmup=10) as rep:
            norm = a.sqr().sum(1, keepdims=True).sqrt()
            c = a / norm
            da = jt.grad(c*b, a)
            jt.sync([c, da])
        gpu_c = c.numpy()
        gpu_da = da.numpy()
        with jt.flag_scope(use_cuda=0):
            norm = a.sqr().sum(1, keepdims=True).sqrt()
            c = a / norm
            da = jt.grad(c*b, a)
            assert np.allclose(gpu_c, c.data, 1e-3)
            assert (np.abs(gpu_da-da.data).max() < 1e-6)

        assert float(rep[1][3]) < 15e6, float(rep[1][3]) # 15ms(about 8ms)

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
    @jt.flag_scope(use_cuda=1)
    def test_cuda_min_max(self):
        a = jt.random((10,)) - 2
        assert a.min().data == a.data.min(), (a.min(), a.data.min())
        assert a.max().data == a.data.max(), (a.max(), a.data.max())
        a = jt.random((10,)) + 2
        assert a.min().data == a.data.min(), (a.min(), a.data.min())
        assert a.max().data == a.data.max(), (a.max(), a.data.max())

        a = jt.random((10,)).float64() - 2
        assert a.min().data == a.data.min(), (a.min(), a.data.min())
        assert a.max().data == a.data.max(), (a.max(), a.data.max())
        a = jt.random((10,)).float64() + 2
        assert a.min().data == a.data.min(), (a.min(), a.data.min())
        assert a.max().data == a.data.max(), (a.max(), a.data.max())

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
    @jt.flag_scope(use_cuda=1)
    def test_cuda_pow_grad_nan(self):
        a = jt.float32([1,-1, -1000.1])
        da = jt.grad(a**2, a)
        assert np.isnan(da.data).sum()==0, da.data

    def test_tanh_nan(self):
        m=jt.nn.Tanh()
        a = m(jt.array([1000]))
        assert np.isnan(a.data).sum()==0, a

    def test_sigmoid_nan(self):
        a = jt.float32([1,-1, -1000.1])
        da = jt.grad(a.sigmoid(), a)
        assert np.isnan(da.data).sum()==0, da.data

    def test_sequential(self):
        from collections import OrderedDict
        x = jt.nn.Sequential(lambda x:x, lambda x:x)
        n = 0
        for a in x:
            n += 1
        assert n == 2
        assert list(x.keys()) == ["0", "1"]
        p = x.parameters()
        assert len(p)==0

        # Slicing returns a callable Sequential preserving named keys, and
        # missing string keys raise KeyError instead of TypeError.
        l1 = jt.nn.Linear(4, 4)
        act = jt.nn.ReLU()
        l2 = jt.nn.Linear(4, 2)
        named = jt.nn.Sequential(OrderedDict([("fc1", l1), ("act", act), ("fc2", l2)]))
        sub = named[:2]
        assert isinstance(sub, jt.nn.Sequential)
        assert list(sub.keys()) == ["fc1", "act"]
        inp = jt.ones((3, 4))
        np.testing.assert_allclose(sub(inp).numpy(), act(l1(inp)).numpy(), atol=1e-5)
        with self.assertRaises(KeyError):
            _ = named["missing"]
        with self.assertRaises(IndexError):
            _ = named[10]

        # Slicing a ModuleList containing None placeholders preserves None.
        ml = jt.nn.ModuleList([l1, None, l2])
        ml_sub = ml[:2]
        assert isinstance(ml_sub, jt.nn.Sequential)
        assert len(ml_sub) == 2 and ml_sub[0] is l1 and ml_sub[1] is None
        ml_sub.add_module("extra", None)
        assert ml_sub["extra"] is None

        # Subclasses with custom __init__ (e.g. MobileNet ConvBNReLU) slice safely
        # to Sequential, while subclasses inheriting Sequential.__init__ keep their type.
        from jittor.models.mobilenet import ConvBNReLU
        cbr = ConvBNReLU(3, 8)
        cbr_sub = cbr[:2]
        assert type(cbr_sub) is jt.nn.Sequential and len(cbr_sub) == 2
        assert tuple(cbr_sub(jt.ones((1, 3, 8, 8))).shape) == (1, 8, 8, 8)

        class PlainSubSeq(jt.nn.Sequential):
            pass

        ps = PlainSubSeq(l1, act, l2)
        assert type(ps[:2]) is PlainSubSeq and len(ps[:2]) == 2

        class FlagThenLayers(jt.nn.Sequential):
            def __init__(self, enabled=True, *layers):
                super().__init__(*layers)
                self.enabled = enabled

        fl = FlagThenLayers(True, l1, act)
        fl_sub = fl[:1]
        assert type(fl_sub) is jt.nn.Sequential and len(fl_sub) == 1 and fl_sub[0] is l1

    def test_self_update(self):
        from jittor.models import resnet18
        m = resnet18()
        x = m.state_dict()
        m.load_state_dict(x)

    @pytest.mark.network
    def test_res2net(self):
        import jittor.models
        net = jittor.models.res2net50(True)
        img = jt.random((2,3,224,224))
        out = net(img)
        print(out.shape, out.sum())
        jt.display_memory_info()
        jt.display_memory_info()
        assert out.shape == [2,1000]

    def test_argmax_memleak(self):
        # Other tests can retain unrelated ops; this regression checks that
        # argmax and its backward add no live ops after their references die.
        live_ops_before = jt.introspection.counters.live_ops
        a = jt.random([10])
        _, m = jt.argmax(a, 0)
        del _
        m.sync()
        g = jt.grad(m*10, a)
        g.sync()
        del a, g, m
        jt.display_memory_info()
        assert jt.introspection.counters.live_ops == live_ops_before


if __name__ == "__main__":
    unittest.main()
