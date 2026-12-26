"""Regression, parity, and O(N) performance tests for ModuleList/Sequential slicing and adoption."""
import ast
import collections
import copy
from pathlib import Path
import pickle
import time
import unittest
from unittest import mock

import jittor as jt
import numpy as np
import torch
from torch import nn


class _MiniBlock(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.register_buffer("scale", torch.ones(dim))

    def forward(self, x):
        h = self.norm1(x)
        return x + self.o_proj(self.q_proj(h)) * self.scale


class TestModuleListSliceAdoptionPerf(unittest.TestCase):
    def tearDown(self):
        torch.set_default_dtype(torch.float32)

    def test_slice_semantics_parity_and_isolation(self):
        blocks = [_MiniBlock(4) for _ in range(5)]
        ml = nn.ModuleList(blocks)

        sl_full = ml[:]
        sl_mid = ml[1:4]
        sl_rev = ml[::-1]
        sl_empty = ml[10:20]

        self.assertIs(type(sl_full), type(ml))
        self.assertIs(type(sl_mid), type(ml))
        self.assertIs(type(sl_empty), type(ml))
        self.assertEqual(len(sl_full), 5)
        self.assertEqual(len(sl_mid), 3)
        self.assertEqual(len(sl_rev), 5)
        self.assertEqual(len(sl_empty), 0)
        self.assertEqual(list(sl_mid), blocks[1:4])
        self.assertEqual(list(sl_rev), list(reversed(blocks)))

        # Child identity and container storage contract.
        for idx, blk in enumerate(blocks):
            self.assertIs(sl_full[idx], blk)
        self.assertIs(sl_full._modules, sl_full.layers)
        self.assertIsNot(sl_full.layers, ml.layers)
        self.assertIn("_modules", vars(sl_full))
        self.assertIn("_parameters", vars(sl_full))
        self.assertIn("_buffers", vars(sl_full))

        # named_parameters, named_modules, named_children, state_dict parity.
        self.assertEqual(
            [k for k, _ in sl_full.named_parameters()],
            [k for k, _ in ml.named_parameters()],
        )
        self.assertEqual(
            [k for k, _ in sl_full.named_buffers()],
            [k for k, _ in ml.named_buffers()],
        )
        self.assertEqual(
            [k for k, _ in sl_full.named_children()],
            [k for k, _ in ml.named_children()],
        )
        self.assertEqual(
            [k for k, _ in sl_full.named_modules()],
            [k for k, _ in ml.named_modules()],
        )
        self.assertEqual(list(sl_full.state_dict().keys()), list(ml.state_dict().keys()))

        # Container mutation isolation: mutating slice does not mutate original.
        extra = _MiniBlock(4)
        sl_mid.append(extra)
        self.assertEqual(len(sl_mid), 4)
        self.assertEqual(len(ml), 5)
        del sl_mid[0]
        self.assertEqual(len(sl_mid), 3)
        self.assertEqual(len(ml), 5)

        # Shared parameter mutation is visible through both containers.
        with torch.no_grad():
            blocks[2].q_proj.weight.fill_(3.25)
        np.testing.assert_allclose(
            sl_full[2].q_proj.weight.detach().cpu().numpy(), 3.25
        )

        # deepcopy & pickle work identically on fast-sliced containers.
        for cloned in (copy.deepcopy(sl_full), pickle.loads(pickle.dumps(sl_full))):
            self.assertEqual(len(cloned), 5)
            self.assertIsNot(cloned[0], blocks[0])
            self.assertEqual(list(cloned.state_dict().keys()), list(ml.state_dict().keys()))

    def test_sequential_ordered_dict_slice_and_none_placeholders(self):
        seq = nn.Sequential(
            collections.OrderedDict([
                ("fc1", nn.Linear(4, 4, bias=False)),
                ("act", nn.ReLU()),
                ("fc2", nn.Linear(4, 2, bias=False)),
            ])
        )
        with torch.no_grad():
            seq.fc1.weight.fill_(1.0)
            seq.fc2.weight.fill_(2.0)

        sub = seq[1:]
        self.assertEqual(list(sub.keys()), ["act", "fc2"])
        self.assertIs(sub.fc2, seq.fc2)
        self.assertEqual([k for k, _ in sub.named_parameters()], ["fc2.weight"])
        x = torch.tensor([[-1.0, 2.0, -3.0, 4.0]])
        y = sub(x)
        np.testing.assert_allclose(y.detach().cpu().numpy(), [[12.0, 12.0]])

        # None placeholders inside ModuleList survive slicing cleanly.
        child = nn.Identity()
        sparse = nn.ModuleList([None, child, None])
        sliced = sparse[:2]
        self.assertEqual(list(sliced), [None, child])
        self.assertEqual(list(sliced.named_children()), [("1", child)])

    def test_dynamic_mutation_after_adoption_visible_in_slice(self):
        ml = nn.ModuleList([_MiniBlock(4), _MiniBlock(4)])
        # Simulate PEFT/LoRA adapter & buffer injection after container creation.
        ml[0].lora_a = nn.Linear(4, 2, bias=False)
        ml[0].lora_b = nn.Linear(2, 4, bias=False)
        ml[1].register_buffer("dyn_buf", torch.zeros(4))
        ml[1].custom_tag = "mutated"

        sl = ml[:]
        param_names = set(k for k, _ in sl.named_parameters())
        buf_names = set(k for k, _ in sl.named_buffers())
        self.assertIn("0.lora_a.weight", param_names)
        self.assertIn("0.lora_b.weight", param_names)
        self.assertIn("1.dyn_buf", buf_names)
        self.assertEqual(sl[1].custom_tag, "mutated")

    def test_raw_native_module_children_and_default_dtype_preserved(self):
        # 1) Supplied raw jt.Module in list must remain untouched (protected as external).
        raw_lin = jt.nn.Linear(4, 3)
        raw_weight = raw_lin.weight
        torch.set_default_dtype(torch.float16)
        ml_raw = nn.ModuleList([raw_lin])
        self.assertIs(ml_raw[0], raw_lin)
        self.assertIs(ml_raw[0].weight, raw_weight)
        self.assertEqual(str(ml_raw[0].weight.dtype), "float32")
        sl_raw = ml_raw[:]
        self.assertIs(sl_raw[0], raw_lin)
        self.assertIs(sl_raw[0].weight, raw_weight)
        self.assertEqual(str(sl_raw[0].weight.dtype), "float32")

        # 2) Appending raw jt.Module to an adopted ModuleList falls back cleanly on slice.
        torch.set_default_dtype(torch.float32)
        adopted = nn.Linear(4, 3)
        ml_mixed = nn.ModuleList([adopted])
        ml_mixed.append(raw_lin)
        sl_mixed = ml_mixed[:]
        self.assertIs(sl_mixed[0], adopted)
        self.assertIs(sl_mixed[1], raw_lin)

        # 3) Generator yielding raw jt.Module still adopts into frontend Module.
        ml_gen = nn.ModuleList(jt.nn.Linear(4, 3) for _ in range(2))
        self.assertIsInstance(ml_gen[0], nn.Module)
        self.assertIsInstance(ml_gen[1], nn.Module)

        # 4) Existing float32 torch modules stay float32 under default float16 on ctor & slice.
        fp32_mod = nn.Linear(4, 3, dtype=torch.float32)
        fp32_w = fp32_mod.weight
        torch.set_default_dtype(torch.float16)
        for container in (
            nn.ModuleList([fp32_mod]),
            nn.Sequential(fp32_mod),
            nn.ModuleList(x for x in (fp32_mod,)),
        ):
            self.assertIs(container[0], fp32_mod)
            self.assertIs(container[0].weight, fp32_w)
            self.assertEqual(container[0].weight.dtype, torch.float32)
            sl = container[:]
            self.assertIs(sl[0], fp32_mod)
            self.assertIs(sl[0].weight, fp32_w)
            self.assertEqual(sl[0].weight.dtype, torch.float32)

    def test_subclass_overrides_preserve_exact_behavior(self):
        # 1) Subclass overriding __init__(*args)
        class InitOverride(nn.ModuleList):
            def __init__(self, *args):
                super().__init__(*args)
                self.init_ran = True

        a = InitOverride([nn.Linear(2, 2), nn.Linear(2, 2)])
        a_sl = a[:1]
        self.assertIsInstance(a_sl, InitOverride)
        self.assertTrue(getattr(a_sl, "init_ran", False))

        # 2) Subclass with extra required __init__ arg slices to base container
        class ExtraArgList(nn.ModuleList):
            def __init__(self, modules, tag):
                super().__init__(modules)
                self.tag = tag

        b = ExtraArgList([nn.Linear(2, 2), nn.Linear(2, 2)], "t")
        b_sl = b[:1]
        self.assertIs(type(b_sl), nn.ModuleList)
        self.assertEqual(len(b_sl), 1)

        # 3) Subclass overriding add_module (incl. attaching an owned raw Var)
        class AddModuleOverride(nn.ModuleList):
            def add_module(self, name, mod):
                if "added_keys" not in vars(self):
                    object.__setattr__(self, "added_keys", [])
                    object.__setattr__(self, "owned_raw", jt.ones((2,), dtype="float32"))
                self.added_keys.append(str(name))
                return super().add_module(name, mod)

        c = AddModuleOverride(collections.OrderedDict([("0", nn.Linear(2, 2)), ("1", nn.Linear(2, 2))]))
        self.assertEqual(c.added_keys, ["0", "1"])
        self.assertIsInstance(c.owned_raw, nn.Parameter)
        c_sl = c[1:]
        self.assertIsInstance(c_sl, AddModuleOverride)
        self.assertEqual(c_sl.added_keys, ["1"])
        self.assertIsInstance(c_sl.owned_raw, nn.Parameter)

        # 4) Subclass overriding __setattr__
        class SetattrOverride(nn.ModuleList):
            def __setattr__(self, name, value):
                if name == "layers":
                    object.__setattr__(self, "saw_layers_set", True)
                return super().__setattr__(name, value)

        d = SetattrOverride([nn.Linear(2, 2)])
        d_sl = d[:]
        self.assertIsInstance(d_sl, SetattrOverride)
        self.assertTrue(getattr(d_sl, "saw_layers_set", False))

        # 5) Subclass overriding __new__
        class NewOverride(nn.ModuleList):
            def __new__(cls, *args, **kwargs):
                inst = super().__new__(cls)
                object.__setattr__(inst, "from_new", True)
                return inst

        e = NewOverride([nn.Linear(2, 2)])
        e_sl = e[:]
        self.assertIsInstance(e_sl, NewOverride)
        self.assertTrue(getattr(e_sl, "from_new", False))

        # 6) Plain helper subclass without lifecycle overrides keeps subclass type on fast slice
        class HelperOnlyList(nn.ModuleList):
            def count_layers(self):
                return len(self)

        f = HelperOnlyList([nn.Linear(2, 2), nn.Linear(2, 2)])
        owner = nn.Module._nn_frontend_owner
        with mock.patch.object(owner, "external_objects", wraps=owner.external_objects) as spy:
            f_sl = f[:1]
            self.assertEqual(spy.call_count, 0)
        self.assertIsInstance(f_sl, HelperOnlyList)
        self.assertEqual(f_sl.count_layers(), 1)

        # 6b) Custom metaclass __call__ must NOT be skipped on fast slice
        meta_calls = []

        class TrackingMeta(type):
            def __call__(cls, *a, **kw):
                meta_calls.append(cls.__name__)
                return super().__call__(*a, **kw)

        class TrackedSeq(nn.Sequential, metaclass=TrackingMeta):
            pass

        ts = TrackedSeq(nn.Linear(4, 4), nn.ReLU())
        meta_calls.clear()
        ts_sl = ts[:1]
        self.assertIsInstance(ts_sl, TrackedSeq)
        self.assertEqual(meta_calls, ["TrackedSeq"])
        self.assertEqual(len(ts_sl), 1)

        # 6c) Subclass `layers` property descriptor must NOT be bypassed on fast slice
        class PropSeq(nn.Sequential):
            @property
            def layers(self):
                return self.__dict__["_backing_layers"]

            @layers.setter
            def layers(self, value):
                self.__dict__["_backing_layers"] = value

        ps = PropSeq(nn.Linear(4, 4), nn.ReLU())
        ps_sl = ps[:2]
        self.assertIsInstance(ps_sl, PropSeq)
        self.assertEqual(len(ps_sl), 2)
        self.assertIn("_backing_layers", ps_sl.__dict__)

        # 6d) Subclass `_modules` property override must NOT be bypassed on fast slice
        modules_set = []

        class ModulesPropSeq(nn.Sequential):
            @property
            def _modules(self):
                return self.layers

            @_modules.setter
            def _modules(self, value):
                modules_set.append(len(value))
                self.layers = value

        mp = ModulesPropSeq(nn.Linear(4, 4), nn.ReLU())
        modules_set.clear()
        mp_sl = mp[:1]
        self.assertIsInstance(mp_sl, ModulesPropSeq)
        self.assertEqual(len(mp_sl), 1)

        # 6e) Custom descriptors whose __get__(None, owner) returns None or raises
        # AttributeError must be detected statically (never invoking __get__ on the
        # class), and custom __getattribute__ hooks must not be bypassed on slice/init.
        class StoreLayersDescriptor:
            def __get__(self, obj, objtype=None):
                if obj is None:
                    return None
                return vars(obj)["_store"]

            def __set__(self, obj, value):
                vars(obj)["_store"] = value

        class DescriptorLayersSeq(nn.Sequential):
            layers = StoreLayersDescriptor()

        dls = DescriptorLayersSeq(nn.Identity(), nn.ReLU())
        dls_sl = dls[:1]
        self.assertIsInstance(dls_sl, DescriptorLayersSeq)
        self.assertEqual(len(dls_sl), 1)
        self.assertIn("_store", vars(dls_sl))
        self.assertNotIn("layers", vars(dls_sl))

        class InstanceOnlyModulesDescriptor:
            def __get__(self, obj, objtype=None):
                if obj is None:
                    raise AttributeError("instance only")
                return obj.layers

            def __set__(self, obj, value):
                obj.layers = value

        class InstanceOnlyModulesSeq(nn.Sequential):
            _modules = InstanceOnlyModulesDescriptor()

        ioms = InstanceOnlyModulesSeq(nn.Identity(), nn.ReLU())
        self.assertEqual(len(ioms), 2)
        ioms_sl = ioms[:1]
        self.assertIsInstance(ioms_sl, InstanceOnlyModulesSeq)
        self.assertEqual(len(ioms_sl), 1)

        class InterceptGetAttrSeq(nn.Sequential):
            def __getattribute__(self, name):
                if name in ("append", "add_module"):
                    object.__setattr__(self, "seen_" + name, True)
                return super().__getattribute__(name)

        igas = InterceptGetAttrSeq(nn.Identity(), nn.ReLU())
        self.assertTrue(getattr(igas, "seen_append", False))
        igas_sl = igas[:]
        self.assertIsInstance(igas_sl, InterceptGetAttrSeq)
        self.assertEqual(len(igas_sl), 2)
        self.assertTrue(getattr(igas_sl, "seen_add_module", False))

        # 6f) Constructor-mutated input containing raw native modules must snapshot
        # external objects BEFORE self.original runs, never casting or losing elements
        # under float16 default dtype.
        raw1 = jt.nn.Linear(4, 4)
        orig_dtype1 = raw1.weight.dtype
        orig_id1 = id(raw1.weight)
        raw2 = jt.nn.Linear(4, 4)
        orig_dtype2 = raw2.weight.dtype
        orig_id2 = id(raw2.weight)
        items = [raw1, raw2]

        class MutatingAppendList(nn.ModuleList):
            def append(self, mod):
                res = super().append(mod)
                if mod is raw2:
                    items.clear()
                return res

        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float16)
        try:
            ml_mut = MutatingAppendList(items)
            self.assertEqual(len(ml_mut), 2)
            self.assertEqual(len(items), 0)
            self.assertIs(ml_mut[0], raw1)
            self.assertIs(ml_mut[1], raw2)
            self.assertEqual(raw1.weight.dtype, orig_dtype1)
            self.assertEqual(id(raw1.weight), orig_id1)
            self.assertEqual(raw2.weight.dtype, orig_dtype2)
            self.assertEqual(id(raw2.weight), orig_id2)
        finally:
            torch.set_default_dtype(prev_dtype)

        # 7) Corrupted non-callable entry in layers falls back and still raises AssertionError
        bad = nn.ModuleList([nn.Linear(2, 2)])
        bad.layers["0"] = 123
        with self.assertRaises(AssertionError):
            _ = bad[:]

    def test_no_external_objects_walk_and_fast_slicing_on_deep_model(self):
        layers = [_MiniBlock(8) for _ in range(28)]
        owner = nn.Module._nn_frontend_owner

        with mock.patch.object(owner, "external_objects", wraps=owner.external_objects) as spy:
            ml = nn.ModuleList(layers)
            seq = nn.Sequential(collections.OrderedDict((str(i), b) for i, b in enumerate(layers)))
            _ = nn.Linear(8, 8)
            _ = nn.LayerNorm(8)
            for _ in range(32):
                s = ml[:28]
                self.assertEqual(len(s), 28)
            s_seq = seq[4:20]
            self.assertEqual(len(s_seq), 16)
            self.assertEqual(spy.call_count, 0)

        # Even 200 slices of a 28-layer block list must stay O(N_layers) (a few ms total).
        t0 = time.perf_counter()
        for _ in range(200):
            s = ml[:28]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 200.0, f"200 slices took {elapsed_ms:.2f} ms")

    def test_python37_ast_compatibility(self):
        root = Path(__file__).resolve().parents[3]
        for rel in (
            "python/jittor/nn/modules/container.py",
            "compat/torch/nn_frontend.py",
            "compat/torch/nn_adoption.py",
        ):
            src = (root / rel).read_text()
            ast.parse(src, filename=rel, feature_version=(3, 7))


if __name__ == "__main__":
    unittest.main()
