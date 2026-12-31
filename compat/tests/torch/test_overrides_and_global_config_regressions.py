"""Targeted regressions for #19308 (torch.overrides NEP-18), #19309 (set_default_device), and #19310 (set_float32_matmul_precision)."""

import unittest
import warnings

import torch
import torch.overrides as ov


class TestOverridesNep18Dispatch(unittest.TestCase):
    def test_subclass_precedence_types_dedup_and_fallthrough(self):
        calls = []

        class Base(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                calls.append((cls.__name__, tuple(t.__name__ for t in types)))
                return "BASE"

        class Child(Base):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                calls.append((cls.__name__, tuple(t.__name__ for t in types)))
                return "CHILD"

        class NA(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                calls.append((cls.__name__, tuple(t.__name__ for t in types)))
                return NotImplemented

        class NB(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                calls.append((cls.__name__, tuple(t.__name__ for t in types)))
                return "B"

        class Obj:
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                return "OBJ:%s" % (tuple(t.__name__ for t in types),)

        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for dev in devices:
            with self.subTest(device=dev):
                base = Base(torch.ones(2, device=dev))
                child = Child(torch.ones(2, device=dev))
                plain = torch.ones(2, device=dev)
                param = torch.nn.Parameter(torch.ones(2, device=dev))
                na = NA(torch.ones(2, device=dev))
                nb = NB(torch.ones(2, device=dev))
                obj = Obj()

                # A1/A2: Child always precedes Base regardless of argument order
                calls.clear()
                self.assertEqual(ov.handle_torch_function(torch.add, (base, child), base, child), "CHILD")
                self.assertEqual(calls, [("Child", ("Child", "Base"))])

                calls.clear()
                self.assertEqual(ov.handle_torch_function(torch.add, (child, base), child, base), "CHILD")
                self.assertEqual(calls, [("Child", ("Child", "Base"))])

                # B1-B5: types contains unique participating __torch_function__ types in precedence order
                calls.clear()
                self.assertEqual(ov.handle_torch_function(torch.add, (child, plain), child, plain), "CHILD")
                self.assertEqual(calls, [("Child", ("Child", "Tensor"))])

                calls.clear()
                self.assertEqual(ov.handle_torch_function(torch.add, (plain, child), plain, child), "CHILD")
                self.assertEqual(calls, [("Child", ("Child", "Tensor"))])

                calls.clear()
                self.assertEqual(ov.handle_torch_function(torch.add, (child, child), child, child), "CHILD")
                self.assertEqual(calls, [("Child", ("Child",))])

                calls.clear()
                self.assertEqual(ov.handle_torch_function(torch.add, (child, 1.0), child, 1.0), "CHILD")
                self.assertEqual(calls, [("Child", ("Child",))])

                calls.clear()
                self.assertEqual(ov.handle_torch_function(torch.add, (param, child), param, child), "CHILD")
                self.assertEqual(calls, [("Child", ("Child",))])

                self.assertEqual(ov.handle_torch_function(torch.add, (obj, 3), obj, 3), "OBJ:('Obj',)")

                # C1/C2: NotImplemented fallthrough and TypeError when all return NotImplemented
                calls.clear()
                self.assertEqual(ov.handle_torch_function(torch.add, (na, nb), na, nb), "B")
                self.assertEqual(calls, [("NA", ("NA", "NB")), ("NB", ("NA", "NB"))])

                calls.clear()
                with self.assertRaisesRegex(TypeError, "no implementation found"):
                    ov.handle_torch_function(torch.add, (na,), na, 1.0)
                self.assertEqual(calls, [("NA", ("NA",))])

                # D1: single-pass generator relevant_args
                calls.clear()
                self.assertEqual(
                    ov.handle_torch_function(torch.add, (x for x in (child,)), child, 1.0),
                    "CHILD",
                )
                self.assertEqual(calls, [("Child", ("Child",))])

                # E1: no overloaded argument -> TypeError
                def pub(x, y):
                    return "PUB"

                with self.assertRaisesRegex(TypeError, "no implementation found"):
                    ov.handle_torch_function(pub, (1, 2), "a", 3)

                # Plain Tensor direct handle_torch_function delegates via Tensor.__torch_function__
                out_plain = ov.handle_torch_function(torch.add, (plain, plain), plain, plain)
                self.assertEqual(out_plain.detach().cpu().tolist(), [2.0, 2.0])

                # F1-F3: has_torch_function sequence check vs unary/variadic non-unpacking
                with self.assertRaisesRegex(TypeError, "expected a sequence"):
                    ov.has_torch_function(1)
                with self.assertRaisesRegex(TypeError, "expected a sequence"):
                    ov.has_torch_function(torch.tensor(1.0, device=dev))
                self.assertTrue(ov.has_torch_function((x for x in (child,))))
                self.assertFalse(ov.has_torch_function((plain, param, 1.0)))
                self.assertTrue(ov.has_torch_function_unary(child))
                self.assertFalse(ov.has_torch_function_unary(plain))
                self.assertFalse(ov.has_torch_function_unary((child,)))
                self.assertTrue(ov.has_torch_function_variadic(plain, child))
                self.assertFalse(ov.has_torch_function_variadic((child,)))

        # G1: get_default_nowrap_functions returns grad, _grad, _base getters
        nowrap = ov.get_default_nowrap_functions()
        self.assertIs(type(nowrap), set)
        names = sorted(getattr(getattr(f, "__self__", None), "__name__", "?") for f in nowrap)
        self.assertEqual(names, ["_base", "_grad", "grad"])


class TestSetDefaultDeviceContract(unittest.TestCase):
    def setUp(self):
        import jittor as jt
        from jittor.compat.torch import frontend
        self._use_cuda = jt.flags.use_cuda
        self._default_spelling = frontend._DEFAULT_DEVICE

    def tearDown(self):
        import jittor as jt
        from jittor.compat.torch import frontend
        torch.set_default_device(None)
        frontend.set_default_device_spelling(self._default_spelling)
        jt.flags.use_cuda = self._use_cuda

    def test_cpu_index_meta_integer_and_invalid_arguments(self):
        for spec in ("cpu:0", torch.device("cpu", 0), "cpu:1"):
            torch.set_default_device(spec)
            expected = torch.device(spec)
            self.assertEqual(torch.get_default_device(), expected)
            self.assertEqual(str(torch.get_default_device()), str(expected))
            t = torch.empty(1)
            self.assertEqual(t.device, torch.device("cpu"))
            self.assertFalse(t.is_meta)

        for mspec, mstr in (("meta", "meta"), ("meta:0", "meta:0"), (torch.device("meta", 0), "meta:0")):
            torch.set_default_device(mspec)
            self.assertEqual(str(torch.get_default_device()), mstr)
            e = torch.empty(2)
            self.assertTrue(e.is_meta)
            self.assertEqual(e.device.type, "meta")
            z = torch.tensor([1.0, 2.0])
            self.assertTrue(z.is_meta)
            lin = torch.linspace(0.0, 1.0, 3)
            self.assertTrue(lin.is_meta)
            with torch.device("cpu:0"):
                self.assertEqual(str(torch.get_default_device()), "cpu:0")
                self.assertFalse(torch.empty(1).is_meta)
            self.assertEqual(str(torch.get_default_device()), mstr)

        if torch.cuda.is_available():
            torch.set_default_device(0)
            self.assertEqual(torch.get_default_device(), torch.device("cuda", 0))
            c = torch.empty(1)
            self.assertEqual(c.device, torch.device("cuda", 0))
            self.assertFalse(c.is_meta)

        for bad_str in ("0", "", ":0", "bogus"):
            with self.assertRaises(RuntimeError) as ctx:
                torch.set_default_device(bad_str)
            self.assertFalse(issubclass(type(ctx.exception), NotImplementedError))

        with self.assertRaises(RuntimeError):
            torch.set_default_device(-1)

        for bad_type in (torch.float32, True, [0]):
            with self.assertRaises(TypeError):
                torch.set_default_device(bad_type)

        torch.set_default_device(None)
        self.assertEqual(torch.get_default_device(), torch.device("cpu"))
        self.assertFalse(torch.empty(1).is_meta)


class TestSetFloat32MatmulPrecisionContract(unittest.TestCase):
    def setUp(self):
        self._prev = torch.get_float32_matmul_precision()

    def tearDown(self):
        torch.set_float32_matmul_precision(self._prev)

    def test_unknown_or_uppercase_warns_without_mutation_and_non_str_raises_runtime_error(self):
        for initial, expected_tf32 in (("highest", False), ("medium", True)):
            torch.set_float32_matmul_precision(initial)
            for unknown in ("HIGH", "MEDIUM", "HIGHEST", "foo", "turbo", ""):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    torch.set_float32_matmul_precision(unknown)
                self.assertEqual(torch.get_float32_matmul_precision(), initial)
                self.assertEqual(torch.backends.cuda.matmul.allow_tf32, expected_tf32)
                self.assertEqual(len(caught), 1)
                self.assertTrue(issubclass(caught[0].category, UserWarning))
                self.assertIn(
                    f"{unknown} is not one of 'highest', 'high', or 'medium'; "
                    "the currentsetFloat32MatmulPrecision call has no effect.",
                    str(caught[0].message),
                )

        for non_str, tname in ((1, "int"), (None, "NoneType"), (True, "bool"), (2.5, "float")):
            torch.set_float32_matmul_precision("highest")
            with self.assertRaisesRegex(
                RuntimeError,
                f"set_float32_matmul_precision expects a str, but got {tname}",
            ):
                torch.set_float32_matmul_precision(non_str)
            self.assertEqual(torch.get_float32_matmul_precision(), "highest")


if __name__ == "__main__":
    unittest.main()
