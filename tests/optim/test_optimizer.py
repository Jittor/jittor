# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: 
#    Dun Liang <randonlang@gmail.com>. 
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest
import jittor as jt
import numpy as np
from jittor import nn

class TestOptimizer(unittest.TestCase):
    def test_param_groups(self):
        pa = jt.ones((1,))
        pb = jt.ones((1,))
        data = jt.ones((1,))
        opt = nn.SGD([
            {"params":[pa], "lr":0.1}, 
            {"params":[pb]}, 
        ], 1)
        opt.step(pa*data+pb*data)
        assert pa.data == 0.9 and pb.data == 0, (pa, pb)

    def test_clip_grad_norm(self):
        a = jt.ones(2)
        opt = jt.optim.SGD([a], 0.1)

        loss = a*a
        opt.zero_grad()
        opt.backward(loss)
        opt.clip_grad_norm(0.01, 2)
        assert np.allclose(opt.param_groups[0]['grads'][0].norm(), 0.01)
        opt.step()

    def test_state_dict(self):
        a = jt.ones(2)
        opt = jt.optim.SGD([a], 0.1)
        s = opt.state_dict()
        # print(s)
        opt.load_state_dict(s)

    def test_opt_grad(self):
        a = jt.ones(2)
        opt = jt.optim.SGD([a], 0.1)
        opt.backward(a**2)
        g = a.opt_grad(opt)
        np.testing.assert_allclose(g.data, 2)

    def test_gradient_accumulation_releases_microbatch_graphs(self):
        # Regression for #602: standalone optimizer.backward(loss) used for
        # gradient accumulation must materialize accumulated grads per micro-step
        # so live vars and memory stay O(1) instead of growing with acc_step.
        def run_accum(acc_step):
            w = jt.ones((64, 64), dtype="float32")
            opt = jt.optim.SGD([w], 0.01)
            opt.zero_grad()
            peak_vars = 0
            for step in range(acc_step):
                x = jt.full((32, 64), float(step + 1), dtype="float32")
                h = nn.relu(x @ w)
                h = nn.relu(h @ w)
                loss = h.mean() / acc_step
                opt.backward(loss)
                peak_vars = max(peak_vars, jt.liveness_info()["lived_vars"])
            grad = w.opt_grad(opt).numpy().copy()
            opt.step()
            jt.sync_all(True)
            jt.gc()
            return peak_vars, grad

        jt.gc()
        peak_small, _ = run_accum(2)
        peak_large, grad_large = run_accum(16)
        self.assertLessEqual(
            peak_large, peak_small + 16,
            f"lived_vars grew with acc_step: acc=2 peak={peak_small}, acc=16 peak={peak_large}",
        )
        self.assertTrue(np.all(np.isfinite(grad_large)))

        # Verify retain_graph=True still works across two standalone backward calls.
        a = jt.array([2.0, 3.0], dtype="float32")
        opt = jt.optim.SGD([a], 0.1)
        opt.zero_grad()
        loss = (a * a).sum()
        opt.backward(loss, retain_graph=True)
        opt.backward(loss)
        np.testing.assert_allclose(a.opt_grad(opt).numpy(), [8.0, 12.0])


        

if __name__ == "__main__":
    unittest.main()