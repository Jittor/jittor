import gc
"""Targeted CPU + CUDA regressions for #19122, #19130, #19145, and #19166."""
import unittest

import jittor as jt
import pytest
import torch

_DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


class TestAutogradInferenceAndSubclassRegressions(unittest.TestCase):
    # ---- #19122: custom autograd.Function save_for_backward alias rebind & 2nd-order grad ----
    def test_19122_save_for_backward_alias_rebinds_and_second_order_grad(self):
        class Cube(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.old = x.id
                ctx.save_for_backward(x, x._alias())
                return (x * x * x).detach()

            @staticmethod
            def backward(ctx, g):
                x, alias = ctx.saved_tensors
                assert ctx._taped_input_rebinds == {ctx.old: x.id}
                assert alias.id == x.id and alias is not x
                return g * 3 * alias * x

        # Alias-only Function (saves x._alias() exclusively, without saving x)
        class AliasOnlyCube(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.old = x.id
                ctx.save_for_backward(x._alias())
                return (x * x * x).detach()

            @staticmethod
            def backward(ctx, g):
                (alias,) = ctx.saved_tensors
                assert ctx._taped_input_rebinds == {ctx.old: alias.id}
                return g * 3 * alias * alias

        for dev in _DEVICES:
            with self.subTest(device=dev), jt.flag_scope(use_cuda=int(dev == "cuda")):
                x = torch.tensor([3.0], device=dev, requires_grad=True)
                y = Cube.apply(x)
                first, = torch.autograd.grad(y.sum(), x, create_graph=True)
                second, = torch.autograd.grad(first.sum(), x)
                self.assertAlmostEqual(float(first.item()), 27.0, places=5)
                self.assertAlmostEqual(float(second.item()), 18.0, places=5)

                y2 = Cube.apply(x)
                with torch.no_grad():
                    x.add_(1.0)
                with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
                    y2.sum().backward()

                # Alias-only: 1st/2nd order derivatives & inplace version detection via both x and alias
                xa = torch.tensor([3.0], device=dev, requires_grad=True)
                ya = AliasOnlyCube.apply(xa)
                fa, = torch.autograd.grad(ya.sum(), xa, create_graph=True)
                sa, = torch.autograd.grad(fa.sum(), xa)
                self.assertAlmostEqual(float(fa.item()), 27.0, places=5)
                self.assertAlmostEqual(float(sa.item()), 18.0, places=5)

                ya2 = AliasOnlyCube.apply(xa)
                with torch.no_grad():
                    xa.add_(1.0)
                with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
                    ya2.sum().backward()

                xa_view = xa.view_as(xa)
                ya3 = AliasOnlyCube.apply(xa)
                with torch.no_grad():
                    xa_view.add_(1.0)
                with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
                    ya3.sum().backward()

    # ---- #19130: non-float requires_grad errors & second backward without retain_graph ----
    def test_19130_non_floating_requires_grad_raises_runtime_error(self):
        for dev in _DEVICES:
            with self.subTest(device=dev), jt.flag_scope(use_cuda=int(dev == "cuda")):
                with self.assertRaisesRegex(RuntimeError, "floating point"):
                    torch.arange(3, device=dev, requires_grad=True)
                with self.assertRaisesRegex(RuntimeError, "floating point"):
                    torch.arange(3, dtype=torch.int32, device=dev, requires_grad=True)

                a_fp = torch.arange(3.0, device=dev, requires_grad=True)
                self.assertTrue(a_fp.requires_grad)

                i = torch.tensor([1, 2], dtype=torch.int32, device=dev)
                self.assertIs(i.requires_grad_(False), i)
                self.assertFalse(i.requires_grad)
                with self.assertRaisesRegex(RuntimeError, "floating point"):
                    i.requires_grad_(True)
                with self.assertRaisesRegex(RuntimeError, "floating point"):
                    i.requires_grad = True
                self.assertFalse(i.requires_grad)

                b = torch.tensor([True, False], device=dev)
                with self.assertRaisesRegex(RuntimeError, "floating point"):
                    b.requires_grad_(True)

                c = torch.tensor([1.0 + 2.0j], dtype=torch.complex64, device=dev)
                c.requires_grad_(True)
                self.assertTrue(c.requires_grad)

    def test_19130_second_backward_and_mixed_branches(self):
        for dev in _DEVICES:
            with self.subTest(device=dev), jt.flag_scope(use_cuda=int(dev == "cuda")):
                x = torch.tensor([1.0, 2.0, 3.0], device=dev, requires_grad=True)
                y = (x * 2.0).sum()
                y.backward()
                self.assertEqual(x.grad.detach().cpu().tolist(), [2.0, 2.0, 2.0])
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    y.backward()

                # retain_graph=True allows repeating backward, then non-retained releases it.
                x2 = torch.tensor([1.0, 2.0, 3.0], device=dev, requires_grad=True)
                y2 = (x2 * 2.0).sum()
                y2.backward(retain_graph=True)
                y2.backward()
                self.assertEqual(x2.grad.detach().cpu().tolist(), [4.0, 4.0, 4.0])
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    y2.backward()

                # Non-scalar explicit gradient backward twice also raises.
                x3 = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                y3 = x3 * 3.0
                y3.backward(torch.ones_like(y3))
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    y3.backward(torch.ones_like(y3))

                # Derived tensor over already-released graph raises.
                x4 = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                y4 = (x4 * 2.0).sum()
                y4.backward()
                z4 = y4 * 3.0
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    z4.backward()

                # Mixed live + released branches sharing target `x5` must raise (no silent partial grad).
                x5 = torch.tensor([2.0], device=dev, requires_grad=True)
                y5 = (x5 * 2.0).sum()
                y5.backward()
                x5.grad = None
                z5_direct = y5 + x5.sum()
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    z5_direct.backward()
                z5_deep = (y5 * 3.0) + x5.sum()
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    z5_deep.backward()

                # Separate leaves: autograd.grad targeting ONLY the live leaf succeeds,
                # allow_unused=True on an unrelated leaf returns None, while full backward raises.
                xa = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                xb = torch.tensor([3.0, 4.0], device=dev, requires_grad=True)
                xc = torch.tensor([5.0, 6.0], device=dev, requires_grad=True)
                ya = (xa * 2.0).sum()
                ya.backward()
                (unused_g,) = torch.autograd.grad(ya, xc, allow_unused=True)
                self.assertIsNone(unused_g)
                yb = (xb * 3.0).sum()
                z_ab = ya + yb
                (gb,) = torch.autograd.grad(z_ab, xb, retain_graph=True)
                self.assertEqual(gb.detach().cpu().tolist(), [3.0, 3.0])
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    z_ab.backward()

                # Partial-grad boundary target `h` whose upstream producer was NOT
                # differentiated must remain usable for a subsequent backward to `xp`,
                # while reusing the already-consumed `yp` through upstream `xp` must raise.
                xp = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                hp = xp * 2.0
                yp = (hp * 3.0).sum()
                (ghp,) = torch.autograd.grad(yp, hp, retain_graph=False)
                self.assertEqual(ghp.detach().cpu().tolist(), [3.0, 3.0])
                zp = yp + xp.sum()
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    torch.autograd.grad(zp, xp)
                hp.sum().backward()
                self.assertEqual(xp.grad.detach().cpu().tolist(), [2.0, 2.0])
                # Even after `hp`'s upstream graph is released AND `hp` itself is GC'd,
                # `yp` stays connected to `xp` via its shared boundary anchor.
                del hp
                gc.collect()
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    torch.autograd.grad(yp + xp.sum(), xp)

                # Boundary freed WITHOUT its own backward: upstream connectivity
                # was captured on the boundary anchor at partial-grad time.
                x_del = torch.tensor([2.0], device=dev, requires_grad=True)
                h_del = x_del * 2.0
                y_del = h_del * 3.0
                (gh_del,) = torch.autograd.grad(y_del, h_del, retain_graph=False)
                self.assertEqual(gh_del.detach().cpu().tolist(), [3.0])
                del h_del
                gc.collect()
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    torch.autograd.grad((y_del + x_del).sum(), x_del)

                # Unheld boundary traversed by a later sibling backward: the existing
                # anchor is populated when traversed as an unheld intermediate.
                x_unh = torch.tensor([2.0], device=dev, requires_grad=True)
                h_unh = x_unh * 2.0
                y_unh1 = h_unh * 3.0
                y_unh2 = h_unh * 5.0
                torch.autograd.grad(y_unh1, h_unh, retain_graph=False)
                del h_unh
                gc.collect()
                y_unh2.sum().backward()
                self.assertEqual(x_unh.grad.detach().cpu().tolist(), [10.0])
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    torch.autograd.grad((y_unh1 + x_unh).sum(), x_unh)

                # Two-leaf cross-target partial grad: consuming `y = a * b` w.r.t. `a`
                # releases `y`'s producer for sibling differentiable input `b` as well.
                xa2 = torch.tensor([2.0], device=dev, requires_grad=True)
                xb2 = torch.tensor([3.0], device=dev, requires_grad=True)
                yab2 = xa2 * xb2
                (ga2,) = torch.autograd.grad(yab2, xa2)
                self.assertEqual(ga2.detach().cpu().tolist(), [3.0])
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    torch.autograd.grad((yab2 + xb2).sum(), xb2)

                # Linear-space provenance: retaining a long chain of intermediates stays fast
                # and still catches reuse even after intermediates are dropped.
                xc_deep = torch.tensor([1.0], device=dev, requires_grad=True)
                hist = [xc_deep]
                for _ in range(400):
                    hist.append(hist[-1] * 1.001)
                hist[-1].sum().backward()
                tail = hist[-1]
                del hist[1:-1]
                with self.assertRaisesRegex(RuntimeError, "second time"):
                    (tail + xc_deep).sum().backward()

                # Detaching a released tensor creates a fresh leaf that works cleanly.
                d4 = y4.detach().requires_grad_(True)
                (d4 * 5.0).backward()
                self.assertAlmostEqual(float(d4.grad.item()), 5.0, places=5)

    # ---- #19145: inference_mode tensor tagging, view propagation, inplace & autograd guards ----
    def test_19145_inference_mode_tagging_and_guards(self):
        class SaveInf(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, b):
                ctx.save_for_backward(b)
                return a * 2.0

            @staticmethod
            def backward(ctx, g):
                (b,) = ctx.saved_tensors
                return g * b, None

        for dev in _DEVICES:
            with self.subTest(device=dev), jt.flag_scope(use_cuda=int(dev == "cuda")):
                with torch.inference_mode():
                    t = torch.ones(2, device=dev) * 2
                    v = t.view(1, 2)
                    t.add_(1)  # in-place allowed inside inference_mode
                    c_in = t.clone()
                self.assertTrue(t.is_inference())
                self.assertTrue(v.is_inference())
                self.assertTrue(c_in.is_inference())
                self.assertEqual(t.detach().cpu().tolist(), [3.0, 3.0])

                # Views of normal tensors created INSIDE inference_mode must stay normal (not inference).
                norm = torch.ones(4, device=dev)
                with torch.inference_mode():
                    nv_view = norm.view(2, 2)
                    nv_slice = norm[:2]
                    nv_detach = norm.detach()
                    nv_reshape = norm.reshape(2, 2)
                    nv_tr = norm.unsqueeze(0).transpose(0, 1)
                    norm.add_(1.0)  # mutating normal tensor inside inference_mode keeps it normal
                    fresh_inf = norm + 1.0  # fresh allocation inside inference_mode IS inference
                self.assertFalse(norm.is_inference())
                self.assertFalse(nv_view.is_inference())
                self.assertFalse(nv_slice.is_inference())
                self.assertFalse(nv_detach.is_inference())
                self.assertFalse(nv_reshape.is_inference())
                self.assertFalse(nv_tr.is_inference())
                self.assertTrue(fresh_inf.is_inference())
                nv_view.add_(1.0)  # valid outside inference_mode
                self.assertEqual(norm.detach().cpu().tolist(), [3.0, 3.0, 3.0, 3.0])

                # Meta view of normal meta tensor inside inference_mode also stays normal.
                m_norm = torch.empty(4, device="meta")
                with torch.inference_mode():
                    m_view = m_norm.view(2, 2)
                self.assertFalse(m_norm.is_inference())
                self.assertFalse(m_view.is_inference())

                # Views/aliases of inference tensors outside inference_mode stay inference; clones/copies clear it.
                v_out = t.view(2)
                d_out = t.detach()
                c_out = t.clone()
                self.assertTrue(v_out.is_inference())
                self.assertTrue(d_out.is_inference())
                self.assertFalse(c_out.is_inference())
                if dev == "cuda":
                    self.assertFalse(t.cpu().is_inference())

                # In-place updates outside inference_mode (including inside no_grad) must raise.
                with self.assertRaisesRegex(RuntimeError, "Inplace update to inference tensor"):
                    t.add_(1)
                with self.assertRaisesRegex(RuntimeError, "Inplace update to inference tensor"):
                    v_out.add_(1)
                with self.assertRaisesRegex(RuntimeError, "Inplace update to inference tensor"):
                    t.fill_(0)
                with self.assertRaisesRegex(RuntimeError, "Inplace update to inference tensor"):
                    t[0] = 5.0
                with torch.no_grad():
                    with self.assertRaisesRegex(RuntimeError, "Inplace update to inference tensor"):
                        t.add_(1)
                with self.assertRaisesRegex(RuntimeError, "inference tensor"):
                    t.requires_grad_(True)

                # Forward-only rejection when native op saves an inference tensor for backward.
                with torch.inference_mode():
                    s = torch.ones(2, device=dev)
                x = torch.ones(2, device=dev, requires_grad=True)
                with self.assertRaisesRegex(RuntimeError, "Inference tensors cannot be saved for backward"):
                    _ = x * s
                with self.assertRaisesRegex(RuntimeError, "Inference tensors cannot be saved for backward"):
                    _ = x / s
                with self.assertRaisesRegex(RuntimeError, "Inference tensors cannot be saved for backward"):
                    _ = x @ s
                # Under no_grad, x * s succeeds without recording autograd.
                with torch.no_grad():
                    y_ng = x * s
                    self.assertFalse(y_ng.requires_grad)

                # Custom autograd.Function: rejects when recording, succeeds in inference_mode / no_grad / non-rg.
                with self.assertRaisesRegex(RuntimeError, "Inference tensors cannot be saved for backward"):
                    SaveInf.apply(x, s)
                with torch.inference_mode():
                    r_inf = SaveInf.apply(torch.ones(2, device=dev), s)
                    self.assertTrue(r_inf.is_inference())
                with torch.no_grad():
                    r_ng = SaveInf.apply(x, s)
                    self.assertFalse(r_ng.requires_grad)
                r_norg = SaveInf.apply(torch.ones(2, device=dev), s)
                self.assertFalse(r_norg.requires_grad)

                # Op that does not save the inference tensor (x + s) and cloned copy (x * s.clone()) work.
                x_add = torch.ones(2, device=dev, requires_grad=True)
                (x_add + s).sum().backward()
                self.assertEqual(x_add.grad.detach().cpu().tolist(), [1.0, 1.0])

                # Operand-sensitive `torch.where`: normal condition + inference data branch
                # succeeds (where backward only saves the condition), while inference
                # condition + differentiable data branch is rejected eagerly in forward.
                normal_mask = torch.tensor([True, False], device=dev)
                with torch.inference_mode():
                    inf_mask = torch.tensor([True, False], device=dev)
                xw = torch.ones(2, device=dev, requires_grad=True)
                yw = torch.where(normal_mask, xw, s)
                yw.sum().backward()
                self.assertEqual(xw.grad.detach().cpu().tolist(), [1.0, 0.0])
                with self.assertRaisesRegex(RuntimeError, "Inference tensors cannot be saved for backward"):
                    _ = torch.where(inf_mask, xw, torch.ones(2, device=dev))
                yw_nograd = torch.where(inf_mask, torch.ones(2, device=dev), torch.zeros(2, device=dev))
                self.assertEqual(yw_nograd.detach().cpu().tolist(), [1.0, 0.0])

                x_clone = torch.ones(2, device=dev, requires_grad=True)
                (x_clone * s.clone()).sum().backward()
                self.assertEqual(x_clone.grad.detach().cpu().tolist(), [1.0, 1.0])

                # Nested inference_mode(False) restores normal tensor creation.
                with torch.inference_mode(True):
                    with torch.inference_mode(False):
                        normal = torch.ones(2, device=dev)
                        self.assertFalse(normal.is_inference())
                    inf_again = torch.ones(2, device=dev)
                    self.assertTrue(inf_again.is_inference())

    # ---- #19166: ordinary torch.Tensor subclasses, __torch_function__, private kwargs filtering ----
    def test_19166_ordinary_tensor_subclass_construction_and_torch_function(self):
        for dev in _DEVICES:
            with self.subTest(device=dev), jt.flag_scope(use_cuda=int(dev == "cuda")):
                calls = []

                class Logged(torch.Tensor):
                    @classmethod
                    def __torch_function__(cls, func, types, args=(), kwargs=None):
                        calls.append(getattr(func, "__name__", str(func)))
                        return super().__torch_function__(func, types, args, kwargs or {})

                base = torch.ones(2, device=dev)
                t = Logged(base)
                self.assertIs(type(t), Logged)
                self.assertIsInstance(t, torch.Tensor)
                self.assertEqual(calls, [])

                u = t + 1
                self.assertIs(type(u), Logged)
                vals = u.detach().cpu().tolist()
                self.assertEqual(calls, ["add", "detach", "cpu", "tolist"])
                self.assertEqual(vals, [2.0, 2.0])

                # Dynamic Tensor method coverage (sin, cos, relu, var, std)
                calls.clear()
                u_sin = t.sin()
                self.assertIs(type(u_sin), Logged)
                self.assertEqual(calls, ["sin"])
                calls.clear()
                u_relu = t.relu()
                self.assertIs(type(u_relu), Logged)
                self.assertEqual(calls, ["relu"])
                calls.clear()
                u_var = t.var()
                self.assertIs(type(u_var), Logged)
                self.assertEqual(calls, ["var"])

                # Property getter/setter dispatch (matches PyTorch 2.11 __get__ / __set__)
                calls.clear()
                dev_prop = t.device
                self.assertEqual(dev_prop.type, dev)
                self.assertEqual(calls, ["__get__"])
                calls.clear()
                _ = t.dtype
                self.assertEqual(calls, ["__get__"])
                calls.clear()
                t_leaf = Logged(torch.ones(2, device=dev))
                calls.clear()
                t_leaf.requires_grad = True
                self.assertEqual(calls, ["__set__"])
                calls.clear()
                d_prop = t_leaf.data
                self.assertIs(type(d_prop), Logged)
                self.assertEqual(calls, ["__get__"])

                # Augmented in-place operators (+=, *=)
                t_ip = t.clone()
                calls.clear()
                t_ip += 1
                self.assertIs(type(t_ip), Logged)
                self.assertEqual(calls, ["add_"])
                calls.clear()
                t_ip *= 2
                self.assertIs(type(t_ip), Logged)
                self.assertEqual(calls, ["mul_"])
                self.assertEqual(t_ip.detach().cpu().tolist(), [4.0, 4.0])

                # Unbound torch.Tensor.<method>(subclass) dispatch
                calls.clear()
                u_unbound = torch.Tensor.sin(t)
                self.assertIs(type(u_unbound), Logged)
                self.assertEqual(calls, ["sin"])
                calls.clear()
                u_unbound_det = torch.Tensor.detach(t)
                self.assertIs(type(u_unbound_det), Logged)
                self.assertEqual(calls, ["detach"])

                # Inherited subclass preserves dispatch and returns leaf subclass type
                class SubLogged(Logged):
                    pass

                # Non-arithmetic protocol dunders (__len__, __bool__, __int__, __float__)
                # and private nowrap properties (_grad, _base) participate in __torch_function__.
                calls.clear()
                self.assertEqual(len(t), 2)
                self.assertIn("__len__", calls)
                s1 = Logged(torch.tensor([3.0], device=dev))
                calls.clear()
                self.assertTrue(bool(s1))
                self.assertEqual(int(s1), 3)
                self.assertAlmostEqual(float(s1), 3.0, places=5)
                self.assertIn("__bool__", calls)
                self.assertIn("__int__", calls)
                self.assertIn("__float__", calls)
                calls.clear()
                _ = t._grad
                _ = t._base
                self.assertGreaterEqual(calls.count("__get__"), 2)

                st = SubLogged(base)
                calls.clear()
                su = st.sin()
                self.assertIs(type(su), SubLogged)
                self.assertEqual(calls, ["sin"])

                # Reflected ops and plain-Tensor + subclass
                calls.clear()
                v1 = 1 + t
                self.assertIs(type(v1), Logged)
                self.assertEqual(calls, ["add"])
                self.assertEqual(v1.detach().cpu().tolist(), [2.0, 2.0])

                calls.clear()
                v2 = base + t
                self.assertIs(type(v2), Logged)
                self.assertEqual(calls, ["add"])
                self.assertEqual(v2.detach().cpu().tolist(), [2.0, 2.0])

                # Subclass without custom __torch_function__ still wraps results as subclass
                class PlainSub(torch.Tensor):
                    pass

                ps = PlainSub(base)
                self.assertIs(type(ps), PlainSub)
                self.assertEqual(ps.data_ptr(), base.data_ptr())
                self.assertIs(type(ps + 1), PlainSub)

                # Constructing from Python list / sizes
                t_list = Logged([1.0, 2.0])
                self.assertIs(type(t_list), Logged)
                self.assertEqual(tuple(t_list.shape), (2,))
                t_sz = Logged(2, 3)
                self.assertIs(type(t_sz), Logged)
                self.assertEqual(tuple(t_sz.shape), (2, 3))

                # Subclass with custom __init__
                class Tagged(torch.Tensor):
                    def __init__(self, data, tag="default"):
                        self.tag = tag

                tg = Tagged(base)
                self.assertIs(type(tg), Tagged)
                self.assertEqual(tg.tag, "default")
