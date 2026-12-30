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

    def test_out_path_matches_cpu_float32_bit_fixtures(self):
        for case in NATIVE_CASES:
            with self.subTest(case=case["name"]):
                out = torch.empty(0, dtype=torch.float32, device="cpu")
                returned = torch.linspace(*case["arguments"], out=out)
                self.assertIs(returned, out)
                self.assertEqual(tuple(out.shape), (case["arguments"][2],))
                self.assertEqual(self._bits(out), case["uint32"])

    def test_extreme_finite_inf_and_numpy_errstate_raise(self):
        cases = [
            ((-3e38, 3e38, 5), [np.nan, np.inf, -np.inf, -np.inf, np.nan]),
            ((3e38, -3e38, 5), [np.nan, -np.inf, np.inf, np.inf, np.nan]),
            ((0.0, float("inf"), 5), [np.nan, np.inf, np.nan, np.nan, np.nan]),
            ((float("-inf"), 0.0, 5), [np.nan, np.nan, -np.inf, -np.inf, np.nan]),
            ((float("-inf"), float("inf"), 5), [np.nan] * 5),
            ((float("inf"), float("inf"), 3), [np.nan] * 3),
            ((float("inf"), float("inf"), 1), [np.inf]),
            ((1e38, 3e38, 5), None),
        ]
        with np.errstate(over="raise", invalid="raise"):
            for args, expected in cases:
                with self.subTest(args=args):
                    val = torch.linspace(*args, dtype=torch.float32, device="cpu")
                    out = torch.empty(0, dtype=torch.float32, device="cpu")
                    torch.linspace(*args, out=out)
                    arr = val.detach().numpy()
                    out_arr = out.detach().numpy()
                    np.testing.assert_array_equal(np.isnan(arr), np.isnan(out_arr))
                    finite_or_inf = ~np.isnan(arr)
                    np.testing.assert_array_equal(arr[finite_or_inf], out_arr[finite_or_inf])
                    if expected is None:
                        self.assertEqual(
                            self._bits(val),
                            [2123789977, 2128720358, 2132178585, 2134643776, 2137108966],
                        )
                    else:
                        exp = np.array(expected, dtype=np.float32)
                        np.testing.assert_array_equal(np.isnan(arr), np.isnan(exp))
                        mask = ~np.isnan(exp)
                        np.testing.assert_array_equal(arr[mask], exp[mask])


    def test_keyword_and_mixed_tensor_bounds_match_two_ended_fp32_bits(self):
        # Descending 4-point range distinguishes left-ended (1051372202) from
        # ATen two-ended rounding (1051372203) at index 2.
        expected_desc = [1065353216, 1059760810, 1051372203, 0]
        start_t = torch.tensor(1.0, dtype=torch.float32, device="cpu")
        end_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        steps_t = torch.tensor(4, dtype=torch.int64, device="cpu")

        for label, call in (
            ("kw_start_tensor", lambda: torch.linspace(start=start_t, end=0.0, steps=4, device="cpu")),
            ("kw_both_tensors", lambda: torch.linspace(start=start_t, end=end_t, steps=steps_t, device="cpu")),
            ("mixed_pos_start_kw_end", lambda: torch.linspace(start_t, end=end_t, steps=4, device="cpu")),
            ("mixed_pos_float_kw_end_tensor", lambda: torch.linspace(1.0, end=end_t, steps=steps_t, device="cpu")),
        ):
            with self.subTest(case=label):
                out = call()
                self.assertEqual(
                    out.numpy().view(np.uint32).tolist(),
                    expected_desc,
                )

        # Also verify out= with keyword tensor bounds.
        buf = torch.empty(4, dtype=torch.float32, device="cpu")
        ret = torch.linspace(start=start_t, end=end_t, steps=steps_t, out=buf)
        self.assertIs(ret, buf)
        self.assertEqual(buf.numpy().view(np.uint32).tolist(), expected_desc)

    def test_single_step_integer_bounds_default_float32_cpu_and_cuda(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        for dev in devices:
            with self.subTest(device=dev):
                t1 = torch.linspace(0, 1, 1, device=dev)
                self.assertEqual(t1.dtype, torch.float32)
                self.assertEqual(t1.device.type, dev)
                self.assertEqual(t1.cpu().tolist(), [0.0])

                t5 = torch.linspace(0, 1, 5, device=dev)
                self.assertEqual(t5.dtype, torch.float32)
                self.assertEqual(t5.device.type, dev)

                t0 = torch.linspace(0, 1, 0, device=dev)
                self.assertEqual(t0.dtype, torch.float32)
                self.assertEqual(tuple(t0.shape), (0,))

                ti = torch.linspace(0, 1, 1, dtype=torch.int64, device=dev)
                self.assertEqual(ti.dtype, torch.int64)
                self.assertEqual(ti.cpu().tolist(), [0])

                td = torch.linspace(0, 1, 1, dtype=torch.float64, device=dev)
                self.assertEqual(td.dtype, torch.float64)
                self.assertEqual(td.cpu().tolist(), [0.0])

if __name__ == "__main__":
    unittest.main()
