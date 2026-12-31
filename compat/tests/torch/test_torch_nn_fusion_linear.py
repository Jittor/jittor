"""torch.nn.utils.fusion.fuse_linear_bn_eval checks its inputs like PyTorch."""

import unittest

import torch
from torch.nn.utils.fusion import fuse_linear_bn_eval


class TestLinearBnFusionValidation(unittest.TestCase):
    def test_mismatched_features_raise_assertion_error(self):
        for out_features, num_features in ((2, 4), (2, 3), (1, 4)):
            linear = torch.nn.Linear(4, out_features)
            bn = torch.nn.BatchNorm1d(num_features)
            linear.eval()
            bn.eval()
            with self.assertRaises(AssertionError) as context:
                fuse_linear_bn_eval(linear, bn)
            self.assertIn("To fuse", str(context.exception))

    def test_matching_or_singleton_batch_norm_features_are_allowed(self):
        for out_features, num_features in ((2, 1), (2, 2)):
            linear = torch.nn.Linear(4, out_features)
            bn = torch.nn.BatchNorm1d(num_features)
            linear.eval()
            bn.eval()
            fused = fuse_linear_bn_eval(linear, bn)
            self.assertEqual(tuple(fused.weight.shape), (out_features, 4))


if __name__ == "__main__":
    unittest.main()
