"""``ModuleDict.keys/values/items`` are torch's live mapping views.

They used to return list snapshots: ``keys() & {...}`` raised ``TypeError`` and
a view taken before an insertion or deletion went stale. PEFT intersects
adapter names with ``module.lora_A.keys()``.
"""
import unittest

import jittor as jt
import torch

from _device_assertions import active_accelerator
from _helpers import capability as _test_capability

_DEVICES = [("cpu", 0)]
if _test_capability.any_accelerator_enabled(backend=jt):
    _DEVICES.append((active_accelerator(), 1))


class TestModuleDictViews(unittest.TestCase):
    def test_views_are_live_ordered_mapping_views(self):
        for device, use_cuda in _DEVICES:
            with self.subTest(device=device), jt.flag_scope(use_cuda=use_cuda):
                modules = torch.nn.ModuleDict({
                    "first": torch.nn.Linear(2, 2),
                    "second": torch.nn.Linear(2, 1),
                }).to(device)
                keys, values, items = modules.keys(), modules.values(), modules.items()

                self.assertEqual(keys & {"second", "missing"}, {"second"})
                self.assertEqual(list(keys), ["first", "second"])
                self.assertEqual(list(values), [modules["first"], modules["second"]])
                self.assertEqual(list(items), [
                    ("first", modules["first"]), ("second", modules["second"])])
                self.assertIn(("first", modules["first"]), items)
                self.assertNotIn(("missing", modules["first"]), items)
                with self.assertRaises(KeyError):
                    modules["missing"]

                modules["third"] = torch.nn.Linear(1, 1)
                del modules["first"]

                self.assertEqual(list(keys), ["second", "third"])
                self.assertEqual(list(values), [modules["second"], modules["third"]])
                self.assertEqual(list(items), [
                    ("second", modules["second"]), ("third", modules["third"])])
                self.assertEqual(len(modules), 2)
                self.assertEqual(set(modules.state_dict()), {
                    "second.weight", "second.bias", "third.weight", "third.bias"})
                output = modules["second"](torch.ones((1, 2), device=device))
                self.assertEqual(output.device.type, device)

    def test_add_module_updates_mapping_views(self):
        class Block(torch.nn.ModuleDict):
            def __init__(self):
                super().__init__()
                self.add_module("layer1", torch.nn.Linear(4, 4))
                self.add_module("layer2", torch.nn.Linear(4, 2))

        block = Block()
        self.assertEqual(list(block.keys()), ["layer1", "layer2"])
        self.assertEqual(len(block), 2)
        self.assertIn("layer1", block)
        self.assertEqual([name for name, _ in block.items()], ["layer1", "layer2"])
        block.clear()
        self.assertEqual(len(block), 0)
        self.assertEqual(list(block.items()), [])


    def test_setattr_delattr_none_and_non_module_consistency(self):
        # Regression for #19174: setattr/delattr/None keep ModuleDict mapping views in sync with _modules
        md = torch.nn.ModuleDict({"a": torch.nn.Identity()})
        keys, items = md.keys(), md.items()
        md.extra = torch.nn.Linear(2, 2)
        self.assertEqual(len(md), 2)
        self.assertEqual(list(keys), ["a", "extra"])
        self.assertIn("extra", md)
        self.assertIs(md["extra"], md.extra)
        self.assertEqual([n for n, _ in md.named_children()], ["a", "extra"])
        self.assertEqual(sorted(md.state_dict().keys()), ["extra.bias", "extra.weight"])
        self.assertEqual([k for k, _ in items], ["a", "extra"])

        md.non_module = 42
        self.assertEqual(len(md), 2)
        self.assertNotIn("non_module", md)

        md.b = torch.nn.Identity()
        md.b = None
        self.assertIn("b", md)
        self.assertIsNone(md["b"])
        self.assertEqual([n for n, _ in md.named_children()], ["a", "extra"])

        del md.b
        md.b = None
        self.assertNotIn("b", md)

        md["placeholder"] = None
        self.assertIn("placeholder", md)
        self.assertIsNone(md.pop("placeholder"))
        self.assertNotIn("placeholder", md)
        with self.assertRaises(KeyError):
            md.pop("missing")

        del md.extra
        self.assertEqual(len(md), 1)
        self.assertEqual(list(keys), ["a"])
        self.assertNotIn("extra", md)

        # Filling a registered None placeholder preserves mapping insertion order
        # and rejects non-Module overwrites.
        ordered = torch.nn.ModuleDict()
        ordered["a"] = None
        ordered["b"] = torch.nn.Identity()
        with self.assertRaises(TypeError):
            ordered.a = 42
        self.assertIn("a", ordered)
        self.assertIsNone(ordered["a"])
        ordered["a"] = torch.nn.Identity()
        self.assertEqual(list(ordered.keys()), ["a", "b"])

        # Module -> None -> Module replacement also preserves original slot order
        ordered["a"] = None
        ordered["c"] = torch.nn.Identity()
        ordered["a"] = torch.nn.Identity()
        self.assertEqual(list(ordered.keys()), ["a", "b", "c"])

    def test_named_children_deduplicates_shared_submodules(self):
        # Regression for #19128: named_children() deduplicates shared module instances like PyTorch
        lin = torch.nn.Linear(2, 2)
        seq = torch.nn.Sequential(lin, lin)
        self.assertEqual([n for n, _ in seq.named_children()], ["0"])

        class Pair(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = lin
                self.b = lin

        pair = Pair()
        self.assertEqual([n for n, _ in pair.named_children()], ["a"])

        md = torch.nn.ModuleDict({"x": lin, "y": lin})
        self.assertEqual([n for n, _ in md.named_children()], ["x"])

        ml = torch.nn.ModuleList([lin, lin])
        self.assertEqual([n for n, _ in ml.named_children()], ["0"])


if __name__ == "__main__":
    unittest.main()
