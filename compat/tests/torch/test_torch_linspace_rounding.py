"""CPU FP32 linspace regressions against independent public Torch outputs.

Reference values were captured with PyTorch 2.7.1+cpu on AArch64. The fixture
hash identifies the external capture; no reference framework is imported here.
"""
import unittest

import numpy as np
import torch


NATIVE_CASES = [{'name': 'reference_range_2', 'arguments': [0.1, 1.0, 2], 'uint32': [1036831949, 1065353216]},
 {'name': 'reference_range_3', 'arguments': [0.1, 1.0, 3], 'uint32': [1036831949, 1057803469, 1065353216]},
 {'name': 'reference_range_5',
  'arguments': [0.1, 1.0, 5],
  'uint32': [1036831949, 1051092582, 1057803469, 1061578342, 1065353216]},
 {'name': 'reference_range_9',
  'arguments': [0.1, 1.0, 9],
  'uint32': [1036831949,
             1046059418,
             1051092582,
             1054867456,
             1057803469,
             1059690906,
             1061578342,
             1063465779,
             1065353216]},
 {'name': 'reference_range_17',
  'arguments': [0.1, 1.0, 17],
  'uint32': [1036831949,
             1042284544,
             1046059418,
             1049205146,
             1051092582,
             1052980019,
             1054867456,
             1056754892,
             1057803469,
             1058747187,
             1059690906,
             1060634624,
             1061578342,
             1062522061,
             1063465779,
             1064409498,
             1065353216]},
 {'name': 'reference_range_33',
  'arguments': [0.1, 1.0, 33],
  'uint32': [1036831949,
             1040397107,
             1042284544,
             1044171981,
             1046059418,
             1047946854,
             1049205146,
             1050148864,
             1051092582,
             1052036301,
             1052980019,
             1053923737,
             1054867456,
             1055811174,
             1056754892,
             1057331609,
             1057803469,
             1058275328,
             1058747187,
             1059219047,
             1059690906,
             1060162765,
             1060634624,
             1061106483,
             1061578342,
             1062050202,
             1062522061,
             1062993920,
             1063465779,
             1063937638,
             1064409498,
             1064881357,
             1065353216]},
 {'name': 'reference_range_65',
  'arguments': [0.1, 1.0, 65],
  'uint32': [1036831949,
             1038719386,
             1040397107,
             1041340826,
             1042284544,
             1043228262,
             1044171981,
             1045115699,
             1046059418,
             1047003136,
             1047946854,
             1048733286,
             1049205146,
             1049677005,
             1050148864,
             1050620723,
             1051092582,
             1051564441,
             1052036301,
             1052508160,
             1052980019,
             1053451878,
             1053923737,
             1054395597,
             1054867456,
             1055339315,
             1055811174,
             1056283033,
             1056754892,
             1057095680,
             1057331609,
             1057567539,
             1057803469,
             1058039399,
             1058275328,
             1058511258,
             1058747187,
             1058983117,
             1059219047,
             1059454976,
             1059690906,
             1059926835,
             1060162765,
             1060398695,
             1060634624,
             1060870554,
             1061106483,
             1061342413,
             1061578342,
             1061814272,
             1062050202,
             1062286131,
             1062522061,
             1062757990,
             1062993920,
             1063229850,
             1063465779,
             1063701709,
             1063937638,
             1064173568,
             1064409498,
             1064645427,
             1064881357,
             1065117286,
             1065353216]},
 {'name': 'reference_boundary_0',
  'arguments': [0.1, 1.0, 7],
  'uint32': [1036831949, 1048576000, 1053609164, 1057803469, 1060320052, 1062836634, 1065353216]},
 {'name': 'reference_boundary_1',
  'arguments': [0.1, 1.0, 10],
  'uint32': [1036831949,
             1045220556,
             1050253721,
             1053609164,
             1056964607,
             1058642330,
             1060320052,
             1061997773,
             1063675494,
             1065353216]},
 {'name': 'reference_boundary_2',
  'arguments': [1.0, 0.0, 4],
  'uint32': [1065353216, 1059760810, 1051372203, 0]},
 {'name': 'reference_boundary_3',
  'arguments': [-0.3, 0.7, 6],
  'uint32': [3197737370, 3184315598, 1036831948, 1050253721, 1056964608, 1060320051]},
 {'name': 'reference_boundary_4',
  'arguments': [0.5, 0.5, 7],
  'uint32': [1056964608, 1056964608, 1056964608, 1056964608, 1056964608, 1056964608, 1056964608]},
 {'name': 'reference_boundary_5', 'arguments': [0.1, 1.0, 0], 'uint32': []},
 {'name': 'reference_boundary_6', 'arguments': [0.1, 1.0, 1], 'uint32': [1036831949]},
 {'name': 'reference_boundary_7',
  'arguments': [100000000.0, 100000005.0, 5],
  'uint32': [1287568416, 1287568416, 1287568416, 1287568417, 1287568417]}]
NATIVE_FIXTURE_SOURCE = {'framework': 'PyTorch', 'version': '2.7.1+cpu', 'capture_sha256': 'f147909720d1398ae197ab251a580c55dfe01aea8d24d3ad381522a18a75ca03', 'dtype': 'float32', 'device': 'cpu'}


class TestTorchLinspaceRounding(unittest.TestCase):
    def _bits(self, value):
        self.assertEqual(value.dtype, torch.float32)
        self.assertEqual(value.device.type, "cpu")
        array = value.detach().numpy()
        self.assertEqual(array.dtype, np.dtype("float32"))
        return array.view(np.uint32).tolist()

    def test_cpu_float32_matches_independent_native_bit_fixtures(self):
        self.assertIsNotNone(NATIVE_FIXTURE_SOURCE)
        self.assertIsNotNone(NATIVE_CASES)
        self.assertEqual(len(NATIVE_CASES), 15)
        for case in NATIVE_CASES:
            with self.subTest(case=case["name"]):
                value = torch.linspace(*case["arguments"], dtype=torch.float32, device="cpu")
                self.assertEqual(tuple(value.shape), (case["arguments"][2],))
                self.assertEqual(self._bits(value), case["uint32"])
                self.assertTrue(value.is_leaf)
                self.assertFalse(value.requires_grad)

    def test_default_factory_in_cpu_context_matches_explicit_cpu_bits(self):
        self.assertIsNotNone(NATIVE_CASES)
        case = next(case for case in NATIVE_CASES if case["arguments"] == [0.1, 1.0, 65])
        with torch.device("cpu"):
            value = torch.linspace(*case["arguments"], dtype=torch.float32)
        self.assertEqual(self._bits(value), case["uint32"])

    def test_requires_grad_preserves_fresh_leaf_contract(self):
        value = torch.linspace(0.1, 1.0, 7, device="cpu", dtype=torch.float32, requires_grad=True)
        peer = torch.linspace(0.1, 1.0, 7, device="cpu", dtype=torch.float32, requires_grad=True)
        self.assertTrue(value.is_leaf)
        self.assertTrue(value.requires_grad)
        self.assertIsNone(value.grad_fn)
        self.assertIsNone(value.grad)
        value.sum().backward()
        np.testing.assert_array_equal(value.grad.numpy(), np.ones((7,), dtype=np.float32))
        self.assertIsNone(peer.grad)

    def test_descending_schedule_keeps_zero_endpoint_nonnegative(self):
        for steps in (4, 6, 17, 50):
            with self.subTest(steps=steps):
                value = torch.linspace(1.0, 0.0, steps, device="cpu", dtype=torch.float32)
                self.assertEqual(tuple(value.shape), (steps,))
                self.assertEqual(float(value[0].item()), 1.0)
                self.assertEqual(float(value[-1].item()), 0.0)
                self.assertGreaterEqual(float(value.min().item()), 0.0)

    def test_out_path_matches_normal_cpu_float32_bit_for_bit(self):
        for case in NATIVE_CASES:
            with self.subTest(case=case["name"]):
                steps = case["arguments"][2]
                out = torch.empty((steps,), dtype=torch.float32, device="cpu")
                returned = torch.linspace(*case["arguments"], dtype=torch.float32, device="cpu", out=out)
                self.assertIs(returned, out)
                self.assertEqual(self._bits(out), case["uint32"])
                # Also verify keyword bounds with a resized out tensor.
                resized = torch.empty((0,), dtype=torch.float32, device="cpu")
                torch.linspace(
                    start=case["arguments"][0],
                    end=case["arguments"][1],
                    steps=steps,
                    out=resized,
                )
                self.assertEqual(self._bits(resized), case["uint32"])

    def test_extreme_finite_and_nonfinite_bounds_ignore_numpy_errstate(self):
        extreme_cases = [
            ((-3e38, 3e38, 2), [np.nan, np.nan]),
            ((-3e38, 3e38, 3), [np.nan, -np.inf, np.nan]),
            ((-3e38, 3e38, 4), [np.nan, np.inf, -np.inf, np.nan]),
            ((-3e38, 3e38, 5), [np.nan, np.inf, -np.inf, -np.inf, np.nan]),
            ((float("-inf"), float("inf"), 3), [np.nan, np.nan, np.nan]),
            ((0.0, float("inf"), 3), [np.nan, np.nan, np.nan]),
            ((float("inf"), 0.0, 3), [np.nan, np.inf, np.nan]),
            ((float("inf"), float("inf"), 3), [np.nan, np.nan, np.nan]),
            ((float("inf"), 1.0, 1), [np.inf]),
            ((float("nan"), 1.0, 3), [np.nan, np.nan, np.nan]),
        ]
        with np.errstate(all="raise"):
            for args, expected in extreme_cases:
                with self.subTest(args=args):
                    normal = torch.linspace(*args, dtype=torch.float32, device="cpu")
                    out = torch.empty((args[2],), dtype=torch.float32, device="cpu")
                    torch.linspace(*args, dtype=torch.float32, device="cpu", out=out)
                    np.testing.assert_array_equal(
                        normal.numpy(), np.asarray(expected, dtype=np.float32)
                    )
                    np.testing.assert_array_equal(
                        out.numpy(), np.asarray(expected, dtype=np.float32)
                    )
            # Large representable interval whose difference stays finite in FP32.
            normal = torch.linspace(1e38, -1e38, 4, dtype=torch.float32, device="cpu")
            out = torch.empty((4,), dtype=torch.float32, device="cpu")
            torch.linspace(1e38, -1e38, 4, dtype=torch.float32, device="cpu", out=out)
            self.assertEqual(self._bits(normal), self._bits(out))
            self.assertEqual(
                self._bits(normal),
                [2123789977, 2110299682, 4257783330, 4271273625],
            )


if __name__ == "__main__":
    unittest.main()
