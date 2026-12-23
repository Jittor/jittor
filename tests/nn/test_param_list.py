# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: Dun Liang <randonlang@gmail.com>. 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import sys
import unittest
import jittor as jt
import numpy as np



class TestParamList(unittest.TestCase):
    def test_param_list(self):
        ps = jt.nn.ParameterList([jt.array([1,2,3]), jt.rand(10)])
        assert len(ps.parameters()) == 2
        assert list(ps.state_dict().keys()) == ['0', '1'], ps.state_dict().keys()

    def test_with_module(self):
        class Net(jt.nn.Module):
            def __init__(self):
                self.ps1 = jt.nn.ParameterList([jt.array([1,2,3]), jt.rand(10)])
                self.ps2 = jt.nn.ParameterDict({
                    "aaa":jt.array([1,2,3]),
                    "bbb": jt.rand(10)
                })
        net = Net()
        assert list(net.state_dict().keys()) == ['ps1.0', 'ps1.1', 'ps2.aaa', 'ps2.bbb']

    def test_load_nested_parameter_containers_in_place(self):
        class Net(jt.Module):
            def __init__(self, scale, bias):
                self.weights = jt.nn.ParameterList([jt.array([scale])])
                self.offsets = jt.nn.ParameterDict({"shift": jt.array([bias])})

            def execute(self, x):
                return x * self.weights[0] + self.offsets["shift"]

        source = Net(2.0, 3.0)
        for target_type in (None, "numpy"):
            with self.subTest(target_type=target_type):
                target = Net(0.0, -1.0)
                weight, bias = target.weights[0], target.offsets["shift"]
                target.load_state_dict(source.state_dict(to=target_type))
                self.assertIs(target.weights[0], weight)
                self.assertIs(target.offsets["shift"], bias)
                self.assertEqual(target(jt.array([4.0])).item(), 11.0)

    def test_load_parameter_dict_keys_before_attributes(self):
        params = jt.nn.ParameterDict({"items": jt.zeros(1), "a.b": jt.zeros(1)})
        params.child = jt.Module()
        params.child.weight = jt.zeros(1)
        params.load_parameters({"items": [2.0], "a.b": [3.0], "child.weight": [4.0]})
        self.assertEqual(params["items"].item(), 2.0)
        self.assertEqual(params["a.b"].item(), 3.0)
        self.assertEqual(params.child.weight.item(), 4.0)

    def test_load_parameter_list_shape_mismatch(self):
        net = jt.Module()
        net.weights = jt.nn.ParameterList([jt.zeros(1)])
        with self.assertRaisesRegex(RuntimeError, r"size mismatch for weights\.0"):
            net.load_state_dict({"weights.0": jt.ones(2)})

    def test_checkpoint_backward_with_native_parameter_list_and_dict(self):
        frontend_before = sys.modules.get("jittor.compat.torch")
        from jittor.autograd.checkpoint import checkpoint

        class Net(jt.Module):
            def __init__(self):
                self.weights = jt.nn.ParameterList([jt.array([2.0])])
                self.named = jt.nn.ParameterDict({"scale": jt.array([3.0])})

            def execute(self, x):
                return x * self.weights[0] * self.named["scale"]

        net = Net()
        orig_w = net.weights[0]
        orig_s = net.named["scale"]
        x = jt.array([5.0])
        y = checkpoint(net, x, preserve_rng_state=False)
        gx, gw, gs = jt.grad(y.sum(), [x, orig_w, orig_s])
        np.testing.assert_allclose(gx.numpy(), [6.0])
        np.testing.assert_allclose(gw.numpy(), [15.0])
        np.testing.assert_allclose(gs.numpy(), [10.0])
        self.assertIs(net.weights[0], orig_w)
        self.assertIs(net.named["scale"], orig_s)
        self.assertIs(sys.modules.get("jittor.compat.torch"), frontend_before)

    def test_parameters_view_writes_and_deletes_backing_storage(self):
        old = jt.array([1.0])
        new = jt.array([2.0])
        ps = jt.nn.ParameterList({"weight": old})
        ps._parameters["weight"] = new
        self.assertIs(ps["weight"], new)
        self.assertIs(ps._parameters["weight"], new)
        self.assertEqual(len(ps.parameters()), 1)
        self.assertIs(ps.parameters()[0], new)
        del ps._parameters["weight"]
        self.assertNotIn("weight", ps._parameters)
        self.assertEqual(len(ps), 0)

        p0, p1 = jt.array([3.0]), jt.array([4.0])
        p0_new = jt.array([5.0])
        ps_list = jt.nn.ParameterList([p0, p1])
        ps_list._parameters["0"] = p0_new
        self.assertIs(ps_list[0], p0_new)
        self.assertIs(ps_list._parameters["0"], p0_new)
        del ps_list._parameters["0"]
        self.assertNotIn("0", ps_list._parameters)
        self.assertEqual(list(ps_list._parameters.keys()), ["1"])

if __name__ == "__main__":
    unittest.main()