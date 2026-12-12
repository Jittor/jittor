
from _helpers import capability as _test_capability
# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: 
#     Guowei Yang <471184555@qq.com>
#     Dun Liang <randonlang@gmail.com>. 
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import jittor as jt
from jittor import nn, Module
import numpy as np
import sys, os
import random
import math
import unittest
from _helpers.logs import find_log_with_re
from _helpers.tuner_parser import simple_parser

class testNet(Module):
    def __init__(self, op):
        self.op = op
        return
        
    def execute(self, x):
        N,H,W,C = x.shape
        y1=x.reindex_reduce(self.op, [N,H], ["i0","i1",])
        y2=x.reindex_reduce(self.op, [H,W], ["i1","i2",])
        y1=y1.broadcast([N,H,W],[2])
        y2=y2.broadcast([N,H,W],[0])
        return y1+y2

class TestAtomicTunerClass(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        self.addNet = testNet("add")
        self.maxNet = testNet("maximum")
        self.minNet = testNet("minimum")
        return
    
    def check(self, model, std_log):
        x=jt.random([100,64,128,128])
        with jt.log_capture_scope(
            # log_silent=1,
            # log_vprefix selects by source file name. The pass used to be
            # compiled as "data.cc" out of utils/data.gz, hence the second
            # entry; it now lives in opt/pass/atomic_tuner_pass.cc.
            log_v=0, log_vprefix="atomic=100",
        ) as logs:
            y=model(x).numpy()
        with jt.log_capture_scope(
            log_v=0, 
            exclude_pass="atomic",
            # new options to force recompile
            compile_options = {"test_atomic_tuner":1}
        ) as logs2:
            y_std=model(x).numpy()
        
        err=np.max(y_std-y)/(np.mean(y_std)+1e-6)
        assert err<1e-5, (err)
        log_move = find_log_with_re(logs, "atomictuner: move .* to loop .*")
        assert len(log_move)==len(std_log), (len(log_move), len(std_log))
        assert sorted(log_move) == sorted(std_log)

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_atomic_tuner(self):
        self.check(self.addNet, ['atomictuner: move atomicAdd to loop 1', 'atomictuner: move atomicAdd to loop 2'])
        self.check(self.maxNet, ['atomictuner: move cuda_atomic_max to loop 1', 'atomictuner: move cuda_atomic_max to loop 2'])
        self.check(self.minNet, ['atomictuner: move cuda_atomic_min to loop 1', 'atomictuner: move cuda_atomic_min to loop 2'])

        # A whole-Var reduction: the destination address depends on no loop
        # variable, so the accumulation is lifted out of the entire nest
        # ("to loop -1") and one atomic is left per kernel.
        #
        # This case used to be written `x.sum()+x.sqr().mean()`. Since the CUDA
        # full-reduce fast path was installed, `Var.sum`/`Var.mean` are replaced
        # (backends/cuda/kernels/nn/full_reduce_cuda.py) by a two-stage CUB reduction that is
        # a `jt.code` op and never reaches the code generator -- so that spelling
        # stopped exercising the atomic tuner at all and the assertion below was
        # measuring a path nothing runs any more. Call the reduce op directly.
        self.check(lambda x: jt.reduce(x, "add") + jt.reduce(x*x, "add"), [
            'atomictuner: move atomicAdd to loop -1',
            'atomictuner: move atomicAdd to loop -1',
        ])

        self.check(lambda x: x.reindex_reduce("add", x.shape, ["i2","i3","i0","i1"]), [])
        
    def test_guarded_reindex_reduce(self):
        if not any(_test_capability.check_accelerator(name, backend=jt).enabled
                   for name in ("cuda", "rocm")):
            self.skipTest("generated CUDA or ROCm kernels required")
        from jittor._runtime import forbid_backend_fallbacks

        # i0=0 and i0=36 map outside the result. The extra guard also
        # depends on the reduced dimension and excludes an entire valid row.
        # A hoisted atomic of zero is not safe for an out-of-bounds address.
        raw = np.arange(37*257, dtype=np.float32).reshape(37, 257) % 13
        expected = raw[1:-1, np.arange(257) % 5 != 0].sum(axis=1)
        expected[17] = 0
        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            x = jt.array(raw)
            x.sync()
            with jt.profile_scope(compile_options={"test_guarded_atomic": 1}) as rep:
                y = x.reindex_reduce("add", [35], ["i0-1"],
                    overflow_conditions=["i1%5==0", "i0==18"])
                y.sync()
            self.assertEqual(y.location(), "device")
            np.testing.assert_array_equal(y.numpy(), expected)
            self.assertGreaterEqual(len(rep), 2)
            with open(rep[1][1], encoding="utf-8") as source:
                # Assert the guarded hoist is actually exercised, not just
                # the correctness of an unrelated reduction path.
                self.assertRegex(source.read(),
                    r"if\s*\(\s*tmp\d+_has_value\s*!=\s*false\s*\)\s*\{\s*atomicAdd\(")

if __name__ == "__main__":
    unittest.main()
