"""Execute real launcher source functions without importing a device runtime."""
import argparse
import ast
import importlib.util
import math
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]


class TestTorchrunBackendSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target = ROOT / 'compat/torch/distributed_cli/run.py'
        spec = importlib.util.spec_from_file_location('root_torchrun_source', target)
        cls.compat = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.compat)
        native = ROOT / 'python/jittor/distributed/launch.py'
        tree = ast.parse(native.read_text())
        names = {'_build_parser', '_parse_args', '_detect_backend',
                 '_visible_devices_for_rank', '_rank_environment'}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        if {n.name for n in nodes} != names:
            raise AssertionError('native launcher source functions missing')
        cls.native = types.ModuleType('jittor.distributed.launch')
        cls.native.__dict__.update(os=os, sys=sys, math=math, argparse=argparse)
        # Execute these unchanged function ASTs; skip package bootstrap and devices.
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(native), 'exec'),
             cls.native.__dict__)

    def check_route(self, requested, backend):
        environment = {'JT_BACKEND': requested, 'CUDA_VISIBLE_DEVICES': '4,5',
                       'ASCEND_RT_VISIBLE_DEVICES': '4,5'}
        with mock.patch.dict(os.environ, environment, clear=True), mock.patch.dict(
                sys.modules, {'jittor.distributed.launch': self.native}):
            args = self.compat.get_args_parser().parse_args([
                '--standalone', '--nproc-per-node=2', '--log-dir=/tmp/source-only',
                'train.py', '--original-argument'])
            actual = self.compat._native_launcher_argv(args)
            self.assertEqual(actual[actual.index('--backend') + 1], 'auto')
            self.assertEqual(self.native._detect_backend(), backend)
            parsed = self.native._parse_args(actual)
            self.assertEqual(parsed.keep_visible_devices, backend == 'nccl')
            env, local, device = self.native._rank_environment(
                parsed, 1, backend, ['4', '5'], '/tmp/source-only/rootinfo',
                '127.0.0.1', 29601)
            self.assertEqual(env['RANK'], '1')
            self.assertEqual(env['WORLD_SIZE'], '2')
            self.assertEqual(env['LOCAL_WORLD_SIZE'], '2')
            self.assertEqual(parsed.cmd[-2:], ['train.py', '--original-argument'])
            if backend == 'hccl':
                self.assertEqual(device, '5')
                self.assertEqual(local, 0)
                self.assertEqual(env['ASCEND_RT_VISIBLE_DEVICES'], '5')
                self.assertEqual(env['JT_HCCL_WORLD_SIZE'], '2')
                self.assertEqual(env['JT_HCCL_RANK'], '1')
                self.assertEqual(env['JT_HCCL_LOCAL_RANK'], '0')
                self.assertNotIn('JT_NCCL_WORLD_SIZE', env)
            elif backend == 'nccl':
                self.assertEqual(device, '5')
                self.assertEqual(local, 1)
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '4,5')
                self.assertEqual(env['JT_NCCL_WORLD_SIZE'], '2')
                self.assertEqual(env['JT_NCCL_LOCAL_RANK'], '1')
                self.assertNotIn('JT_HCCL_WORLD_SIZE', env)
            else:
                self.assertEqual(device, 'cpu')
                self.assertEqual(local, 1)
                self.assertNotIn('JT_HCCL_WORLD_SIZE', env)
                self.assertNotIn('JT_NCCL_WORLD_SIZE', env)

    def test_acl_routes_to_hccl_and_masks_one_physical_card(self):
        self.check_route('acl', 'hccl')

    def test_cuda_keeps_torchrun_visible_device_and_rank_scope(self):
        self.check_route('cuda', 'nccl')

    def test_cpu_uses_gloo_without_device_collective_environment(self):
        self.check_route('cpu', 'gloo')


if __name__ == '__main__':
    unittest.main()
