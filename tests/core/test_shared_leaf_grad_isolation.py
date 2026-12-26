"""Native jt.grad shared-leaf gradient storage isolation and hook grad-mode tests."""
import unittest
import numpy as np
import jittor as jt


class TestSharedLeafGradIsolation(unittest.TestCase):
    def test_native_grad_full_slice_and_add_storage_isolation(self):
        w_np = np.arange(1, 13, dtype="float32").reshape(3, 4)
        for retain in (True, False):
            for expr in (
                lambda a, b, w: ((a[0] + b[0]) * w).sum(),
                lambda a, b, w: ((a + b) * w.reshape(1, 3, 4)).sum(),
                lambda a, b, w: ((a.reshape(3, 4) + b.reshape(3, 4)) * w).sum(),
            ):
                x = jt.array(np.full((1, 3, 4), 3.0, dtype="float32")).start_grad()
                y = jt.array(np.full((1, 3, 4), 7.0, dtype="float32")).start_grad()
                w = jt.array(w_np).stop_grad()
                gx, gy = jt.grad(expr(x, y, w), [x, y], retain_graph=retain)
                jt.sync([gx, gy])
                with jt.no_grad():
                    gx[...] = 0
                jt.sync_all(True)
                np.testing.assert_allclose(gx.numpy(), np.zeros((1, 3, 4), dtype="float32"), atol=1e-6)
                np.testing.assert_allclose(gy.numpy().reshape(3, 4), w_np, atol=1e-6)
                np.testing.assert_allclose(w.numpy(), w_np, atol=1e-6)

    def test_native_grad_hook_external_tensor_isolation_and_higher_order(self):
        from jittor._core.hooks import _backward_grad_mode

        w_np = np.arange(1, 13, dtype="float32").reshape(3, 4)
        x_h = jt.array(np.full((1, 3, 4), 3.0, dtype="float32")).start_grad()
        ext = jt.array(w_np.reshape(1, 3, 4)).stop_grad()
        handle = x_h.register_hook(lambda g: ext)
        try:
            self.assertIsNone(_backward_grad_mode.get())
            (gx_h,) = jt.grad(x_h[0].sum(), [x_h])
            jt.sync([gx_h])
            with jt.no_grad():
                gx_h[...] = 0
            jt.sync_all(True)
            np.testing.assert_allclose(ext.numpy().reshape(3, 4), w_np, atol=1e-6)
        finally:
            handle.remove()

        # Native jt.grad with register_hook outside Torch backward keeps ambient grad mode
        # so higher-order differentiation through the hook works unchanged.
        x_ho = jt.array(np.array([2.0, 3.0], dtype="float32")).start_grad()
        y_ho = x_ho * x_ho
        h_ho = y_ho.register_hook(lambda g: g * x_ho)
        try:
            (g1,) = jt.grad(y_ho.sum(), [x_ho])
            # d(y_ho)/dx_ho = 2*x_ho, hook multiplies upstream grad by x_ho => g1 = 2 * x_ho^2
            np.testing.assert_allclose(g1.numpy(), np.array([8.0, 18.0], dtype="float32"), atol=1e-5)
            (g2,) = jt.grad(g1.sum(), [x_ho])
            np.testing.assert_allclose(g2.numpy(), np.array([8.0, 12.0], dtype="float32"), atol=1e-5)
        finally:
            h_ho.remove()

        # Higher-order native jt.grad through shared full-slice upstream gradient
        x2 = jt.array(np.full((1, 3, 4), 3.0, dtype="float32")).start_grad()
        y2 = jt.array(np.full((1, 3, 4), 7.0, dtype="float32")).start_grad()
        w2 = jt.array(w_np).stop_grad()
        gx2, gy2 = jt.grad((((x2[0] * x2[0]) + y2[0]) * w2).sum(), [x2, y2])
        (g2x,) = jt.grad(gx2.sum(), [x2])
        np.testing.assert_allclose(g2x.numpy().reshape(3, 4), 2.0 * w_np, atol=1e-5)
        np.testing.assert_allclose(gy2.numpy().reshape(3, 4), w_np, atol=1e-5)

    def test_async_shared_leaf_grad_isolation_stress(self):
        """Stress shared-leaf gradient isolation while async execution and views are active."""
        use_cuda = 1 if getattr(jt.compiler, "has_cuda", False) else 0
        w_np = np.arange(1, 129, dtype="float32").reshape(16, 8)
        with jt.flag_scope(use_cuda=use_cuda):
            pairs = []
            for step in range(25):
                a = jt.ones((8, 16), dtype="float32").start_grad()
                b = jt.ones((8, 16), dtype="float32").start_grad()
                w = jt.array(w_np).stop_grad()
                wv = w.reshape((8, 16)).reshape((16, 8))
                y = ((a.reshape((16, 8)) + b.reshape((16, 8))) * wv).sum()
                ga, gb = jt.grad(y, [a, b])
                with jt.no_grad():
                    ga[...] = float(step + 2)
                pairs.append((step, ga, gb, w))
            jt.sync_all(True)
            expected_w = w_np.reshape(8, 16)
            for step, ga, gb, w in pairs:
                np.testing.assert_allclose(ga.numpy(), np.full((8, 16), float(step + 2), dtype="float32"))
                np.testing.assert_allclose(gb.numpy(), expected_w, atol=1e-5)
                np.testing.assert_allclose(w.numpy(), w_np, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
