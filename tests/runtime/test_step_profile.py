# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""`jt.profile`: the step profile has to be right, not just present.

Each case checks a number against something that does not come from the
profiler itself: the host split against the wall clock, device kernel time
against a device-bound wall measurement, the traced memory peak against the
pools' own high-water counter, the live-at-peak set against a tensor the test
knows is live, and the graph-launch count against `GraphReplay.stats`.

The device-time cases need CUPTI (the ``nvidia-cuda-cupti-cu12`` wheel or
``$JITTOR_CUPTI_LIB``); they skip with that reason when it cannot be loaded.
"""

import inspect
import json
import os
import tempfile
import unittest
import warnings

import jittor as jt
from jittor import nn
from jittor.profiling import _cupti, _demangle, _report, _sampler

from _helpers import capability as _test_capability

HAS_CUDA = bool(_test_capability.check_accelerator("cuda", backend=jt).enabled)
NO_CUDA = "needs a CUDA device: the pools and kernels under test are the device's"
NO_CUPTI = "CUPTI (the CUDA profiling library) cannot be loaded; set JITTOR_CUPTI_LIB"
MiB = 1 << 20


def _cupti_loaded():
    return HAS_CUDA and _cupti.load() is not None


def _mlp_step():
    model = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256))
    opt = jt.optim.AdamW(model.parameters(), lr=1e-3)
    x = jt.randn(128, 256)

    def step():
        opt.step((model(x) ** 2).mean())
    for _ in range(3):
        step()
    jt.sync_all(True)
    return step


class TestHostOnly(unittest.TestCase):
    def test_a_cpu_region_is_split_and_its_host_pool_peak_is_exact(self):
        with jt.flag_scope(use_cuda=0):
            model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 64))
            opt = jt.optim.SGD(model.parameters(), lr=0.1)
            x = jt.randn(32, 64)

            def step():
                opt.step((model(x) ** 2).mean())
            step()
            jt.sync_all(True)
            with jt.profile() as prof:
                step()
                big = jt.randn(1024, 1024)      # 4 MiB on the host, live only here
                (big + 1).sync()
                del big
        self.assertIsNone(prof.device)
        self.assertTrue(prof.bound[0].startswith("host"))
        h = prof.host
        parts = (h["python_and_graph_build"] + h["executor_planning"] + h["executor_compile"]
                 + h["operator_launch"] + h["device_wait"] + h["graph_launch"])
        self.assertLess(abs(parts - prof.wall_ns), 0.02 * prof.wall_ns + 20000, h)
        mem = prof.memory
        self.assertEqual(mem.device, -1)
        self.assertEqual(mem.peak_allocated, jt.core.device_memory_peak(-1))
        self.assertGreaterEqual(mem.peak_allocated - mem.start[0], 4 * MiB)
        self.assertIn("runs on the host", prof.summary())
        table = prof.table(sort_by="device_time")
        self.assertIn("n/a", table)

    def test_nested_batch_host_split_and_waits_inside_ops(self):
        res = _report.ProfileResult(
            t0=0, t1=1000,
            strings=["", "op_outer", "op_inner"],
            ops=[
                {"seq": 0, "kind": 0, "batch": 0, "name": 1, "t_start": 200, "t_alloc": 210,
                 "t_end": 900, "device": 0, "fused": 0, "shapes": 0, "site": -1, "out_bytes": 0,
                 "stack": 0, "range": -1, "t_compile": 0, "compile_ns": 0, "stacks": 0},
                {"seq": 1, "kind": 0, "batch": 1, "name": 2, "t_start": 300, "t_alloc": 305,
                 "t_end": 400, "device": 0, "fused": 0, "shapes": 0, "site": -1, "out_bytes": 0,
                 "stack": 0, "range": -1, "t_compile": 0, "compile_ns": 0, "stacks": 0},
            ],
            batches=[
                {"batch": 0, "parent": -1, "t_begin": 0, "t_planned": 100, "t_compiled": 200,
                 "t_launched": 900, "t_end": 1000},
                {"batch": 1, "parent": 0, "t_begin": 250, "t_planned": 280, "t_compiled": 300,
                 "t_launched": 450, "t_end": 500},
            ],
            waits=[{"t_begin": 600, "t_end": 700, "batch": 0}],
            kernels=[], copies=[], correlation={}, device_note="off", memory=None,
            python=None, replay={"graph_launches": 0, "sources": []}, steps=[], truncated=False,
        )
        h = res.host
        parts = (h["python_and_graph_build"] + h["executor_planning"] + h["executor_compile"]
                 + h["operator_launch"] + h["device_wait"] + h["graph_launch"])
        self.assertEqual(parts, res.wall_ns)
        self.assertEqual(h["executor_planning"], 130)
        self.assertEqual(res._op_wait.get(0, 0), 100)

    def test_device_utilization_clamped_and_unmatched_seq_attributed_outside(self):
        res = _report.ProfileResult(
            t0=100, t1=200,
            strings=["", "op_a"],
            ops=[
                {"seq": 0, "kind": 0, "batch": 0, "name": 1, "t_start": 110, "t_alloc": 112,
                 "t_end": 150, "device": 0, "fused": 0, "shapes": 0, "site": -1, "out_bytes": 0,
                 "stack": 0, "range": -1, "t_compile": 0, "compile_ns": 0, "stacks": 0},
            ],
            batches=[
                {"batch": 0, "parent": -1, "t_begin": 100, "t_planned": 105, "t_compiled": 110,
                 "t_launched": 150, "t_end": 160},
            ],
            waits=[],
            kernels=[
                {"start": 50, "end": 250, "device": 0, "stream": 7, "correlation": 1,
                 "name": "k_wide", "grid": (1, 1, 1), "block": (1, 1, 1), "registers": 16,
                 "shared_memory": 0, "graph": 0},
                {"start": 120, "end": 140, "device": 0, "stream": 7, "correlation": 2,
                 "name": "k_orphan", "grid": (1, 1, 1), "block": (1, 1, 1), "registers": 16,
                 "shared_memory": 0, "graph": 0},
            ],
            copies=[], correlation={1: 0, 2: 999}, device_note=None, memory=None,
            python=None, replay={"graph_launches": 0, "sources": []}, steps=[], truncated=False,
        )
        self.assertLessEqual(res.device["busy"], res.wall_ns)
        self.assertLessEqual(res.device["utilization"], 1.0)
        outside = [r for r in res.op_stats() if "outside any operator" in r.name]
        self.assertEqual(len(outside), 1)
        self.assertEqual(outside[0].device_ns, 20)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trace.json")
            res.export_chrome_trace(path)
            events = json.load(open(path, encoding="utf-8"))["traceEvents"]
        starts = [e["id"] for e in events if e.get("ph") == "s"]
        ends = [e["id"] for e in events if e.get("ph") == "f"]
        self.assertEqual(len(starts), len(set(starts)))
        self.assertEqual(set(starts), set(ends))

    def test_invalid_sample_interval_is_refused(self):
        for bad in (0, -0.01):
            with self.assertRaises(ValueError):
                jt.profile(python=True, sample_interval=bad)

    def test_partial_enter_failure_cleans_up_step_trace(self):
        from unittest import mock
        with jt.flag_scope(use_cuda=0):
            with mock.patch("jittor.profiling._sampler.PythonSampler.start",
                            side_effect=RuntimeError("boom")):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    with jt.profile(device=False, memory=False, python=True):
                        pass
            self.assertEqual(jt.core.step_trace_active(), 0)

    def test_cupti_candidate_discovery_supports_cuda12_and_cuda13_wheels(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            cu12_lib = os.path.join(d, "nvidia", "cuda_cupti", "lib", "libcupti.so.12")
            cu13_lib = os.path.join(d, "nvidia", "cu13", "lib", "libcupti.so.13")
            os.makedirs(os.path.dirname(cu12_lib))
            os.makedirs(os.path.dirname(cu13_lib))
            open(cu12_lib, "wb").close()
            open(cu13_lib, "wb").close()
            env = {k: v for k, v in os.environ.items() if k != "JITTOR_CUPTI_LIB"}
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(_cupti.sys, "path", [d]):
                with mock.patch.object(_cupti, "_active_cuda_major", return_value=13):
                    cands13 = list(_cupti._candidates())
                self.assertIn(cu13_lib, cands13)
                self.assertIn(cu12_lib, cands13)
                self.assertLess(cands13.index(cu13_lib), cands13.index(cu12_lib))
                with mock.patch.object(_cupti, "_active_cuda_major", return_value=12):
                    cands12 = list(_cupti._candidates())
                self.assertLess(cands12.index(cu12_lib), cands12.index(cu13_lib))

    def test_cupti_abi_version_validation(self):
        self.assertTrue(jt.core.step_trace_cupti_set_version(20))
        self.assertTrue(jt.core.step_trace_cupti_set_version(26))
        self.assertTrue(jt.core.step_trace_cupti_set_version(130001))
        self.assertTrue(jt.core.step_trace_cupti_set_version(130202))
        self.assertFalse(jt.core.step_trace_cupti_set_version(0))
        self.assertFalse(jt.core.step_trace_cupti_set_version(140000))

    def test_demangle_nvrtc_qualification_bandwidth_and_direct_ops(self):
        mangled = "_ZN6jittor51_GLOBAL__N__12345678_18_nn_loss_softmax_cu_deadbeef16fast_softmax_fwdIfEEvPKT_PS2_ii"
        compact = _demangle.compact_kernel_name(mangled)
        self.assertIn("fast_softmax_fwd", compact)
        self.assertNotIn("_GLOBAL__N__", compact)
        self.assertNotIn("_ZN", compact)

        res = _report.ProfileResult(
            t0=0, t1=10_000_000,
            strings=["", "fused(binary.add)", "fused(unary.relu)", "copy_into", "fwd_range"],
            ops=[
                {"seq": 0, "kind": 2, "batch": -1, "name": 4, "t_start": 50_000, "t_alloc": 50_000,
                 "t_end": 150_000, "device": -1, "fused": 0, "shapes": 0, "site": -1, "out_bytes": 0,
                 "stack": 0, "range": -1, "t_compile": 0, "compile_ns": 0, "stacks": 0},
                {"seq": 1, "kind": 0, "batch": 0, "name": 1, "t_start": 1_000_000, "t_alloc": 1_050_000,
                 "t_end": 2_000_000, "device": 0, "fused": 2, "shapes": 0, "site": -1, "out_bytes": 1024,
                 "stack": 0, "range": 0, "t_compile": 0, "compile_ns": 0, "stacks": 0},
                {"seq": 2, "kind": 0, "batch": 0, "name": 2, "t_start": 2_000_000, "t_alloc": 2_010_000,
                 "t_end": 3_000_000, "device": 0, "fused": 1, "shapes": 0, "site": -1, "out_bytes": 1024,
                 "stack": 0, "range": 0, "t_compile": 0, "compile_ns": 0, "stacks": 0},
                # Direct outside-batch C++ op (batch == -1)
                {"seq": 3, "kind": 0, "batch": -1, "name": 3, "t_start": 4_000_000, "t_alloc": 4_000_000,
                 "t_end": 4_500_000, "device": 0, "fused": 0, "shapes": 0, "site": -1, "out_bytes": 4 << 20,
                 "stack": 0, "range": -1, "t_compile": 0, "compile_ns": 0, "stacks": 0},
            ],
            batches=[
                {"batch": 0, "parent": -1, "t_begin": 900_000, "t_planned": 950_000,
                 "t_compiled": 1_000_000, "t_launched": 3_000_000, "t_end": 3_100_000},
            ],
            waits=[{"t_begin": 1_200_000, "t_end": 1_800_000, "batch": 0}],
            kernels=[
                {"start": 1_100_000, "end": 1_500_000, "device": 0, "stream": 7, "correlation": 1,
                 "name": "jittor_nvrtc_kernel", "grid": (8, 1, 1), "block": (256, 1, 1),
                 "registers": 32, "shared_memory": 1024, "graph": 0},
                {"start": 2_100_000, "end": 2_400_000, "device": 1, "stream": 9, "correlation": 2,
                 "name": "jittor_nvrtc_kernel", "grid": (4, 1, 1), "block": (128, 1, 1),
                 "registers": 24, "shared_memory": 0, "graph": 0},
                {"start": 2_500_000, "end": 2_900_000, "device": 0, "stream": 7, "correlation": 99,
                 "name": mangled, "grid": (1, 1, 1), "block": (64, 1, 1),
                 "registers": 16, "shared_memory": 0, "graph": 0},
            ],
            copies=[
                {"start": 4_100_000, "end": 4_104_000, "device": 0, "stream": 7, "correlation": 3,
                 "name": "memcpy DtoD", "bytes": 4_000_000},
            ],
            correlation={1: 1, 2: 2, 3: 3},
            device_note=None, memory=None, python=None,
            replay={"graph_launches": 0, "sources": []},
            steps=[3_500_000, 9_500_000], truncated=False,
            fallbacks=2, cupti_version=130001,
        )
        # Host parts still sum strictly to wall_ns with outside-batch direct ops
        h = res.host
        parts = (h["python_and_graph_build"] + h["executor_planning"] + h["executor_compile"]
                 + h["operator_launch"] + h["device_wait"] + h["graph_launch"])
        self.assertEqual(parts, res.wall_ns)
        # Distinct NVRTC kernel attribution + copy bandwidth + demangling
        kd = {row["name"]: row for row in res.kernel_details()}
        self.assertIn("jittor_nvrtc_kernel [fused(binary.add)]", kd)
        self.assertIn("jittor_nvrtc_kernel [fused(unary.relu)]", kd)
        self.assertAlmostEqual(kd["memcpy DtoD"]["bandwidth_gb_s"], 1000.0, places=1)
        self.assertTrue(any("fast_softmax_fwd" in name for name in kd))
        self.assertEqual(res.device["cupti_version"], 130001)
        self.assertEqual(res.device["copy_bytes"], 4_000_000)
        # Range aggregation attributes lazy ops built inside fwd_range
        ranges = res.range_stats()
        self.assertEqual(len(ranges), 1)
        self.assertEqual(ranges[0]["name"], "fwd_range")
        self.assertEqual(ranges[0]["ops"], 2)
        self.assertEqual(ranges[0]["device_ns"], 700_000)
        # Step stats drop empty trailing sliver [9_500_000, 10_000_000]
        steps = res.step_stats()
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps[0]["ops"], 2)
        self.assertEqual(steps[1]["ops"], 1)
        # Diagnostics surface fallbacks, unattributed work (>20%), and blocking wait (>=0.5ms)
        diags = "\n".join(res.diagnostics)
        self.assertIn("2 CPU backend fallback", diags)
        self.assertIn("outside any traced operator", diags)
        self.assertIn("blocked on device wait", diags)
        # JSON round-trip and diff() against both dict and ProfileResult
        with tempfile.TemporaryDirectory() as d:
            jpath = os.path.join(d, "prof.json")
            res.save_json(jpath)
            loaded = json.load(open(jpath, encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], 1)
            self.assertEqual(loaded["fallbacks"], 2)
            loaded["wall_ns"] = 20_000_000
            loaded["device"]["busy"] = 3_000_000
            diff_txt = res.diff(loaded)
            self.assertIn("2.00x faster", diff_txt)
            self.assertIn("jt.profile diff", diff_txt)
            # Chrome trace puts ranges on tid=3, multi-GPU on separate PIDs, and includes kernel metadata
            tpath = os.path.join(d, "trace.json")
            res.export_chrome_trace(tpath)
            events = json.load(open(tpath, encoding="utf-8"))["traceEvents"]
            range_evs = [e for e in events if e.get("ph") == "X" and e["pid"] == 1 and e["tid"] == 3]
            self.assertEqual(len(range_evs), 1)
            dev_pids = {e["pid"] for e in events if e.get("ph") == "X" and e["pid"] >= 2}
            self.assertEqual(dev_pids, {2, 3})
            kern_ev = next(e for e in events if e.get("name") == "jittor_nvrtc_kernel [fused(binary.add)]")
            self.assertEqual(kern_ev["args"]["grid"], [8, 1, 1])
            self.assertEqual(kern_ev["args"]["registers"], 32)
            copy_ev = next(e for e in events if e.get("name") == "memcpy DtoD")
            self.assertAlmostEqual(copy_ev["args"]["bandwidth_gb_s"], 1000.0, places=1)

    def test_python_sampler_api_stats_and_table(self):
        sampler = _sampler.PythonSampler(interval=0.001)
        sampler.apis["jittor.nn.linear"] = 3
        sampler.apis_ns["jittor.nn.linear"] = 3_000_000
        sampler.apis["jittor.Var.sync"] = 1
        sampler.apis_ns["jittor.Var.sync"] = 1_000_000
        res = _report.ProfileResult(
            t0=0, t1=5_000_000, strings=[""], ops=[], batches=[], waits=[],
            kernels=[], copies=[], correlation={}, device_note="off",
            memory=None, python=sampler, replay={"graph_launches": 0, "sources": []},
            steps=[], truncated=False, on_host=True,
        )
        apis = res.api_stats()
        self.assertEqual(apis[0]["api"], "jittor.nn.linear")
        self.assertAlmostEqual(apis[0]["pct"], 75.0, places=1)
        self.assertIn("jittor.nn.linear", res.api_table())
        self.assertIn("framework API", res.summary())


@unittest.skipIf(not HAS_CUDA, NO_CUDA)
class TestHostSplit(unittest.TestCase):
    def test_the_host_parts_sum_to_the_wall_time(self):
        with jt.flag_scope(use_cuda=1):
            step = _mlp_step()
            with jt.profile(device=False, memory=False) as prof:
                step()
        h = prof.host
        parts = (h["python_and_graph_build"] + h["executor_planning"] + h["executor_compile"]
                 + h["operator_launch"] + h["device_wait"] + h["graph_launch"])
        self.assertGreater(h["operators"], 5)
        self.assertGreaterEqual(h["batches"], 1)
        # The split is a partition of the wall time, not a sample of it.
        self.assertLess(abs(parts - prof.wall_ns), 0.02 * prof.wall_ns + 20000, h)
        for op in prof.op_records:
            self.assertLessEqual(op["t_start"], op["t_alloc"])
            self.assertLessEqual(op["t_alloc"], op["t_end"])
        names = {row.name for row in prof.op_stats()}
        self.assertIn("cublas_matmul", names)
        # Every operator carries the Python line that built it: this file.
        sites = prof.site_stats()
        self.assertTrue(any("test_step_profile.py" in site for site in sites), sorted(sites))

    def test_profiles_do_not_nest(self):
        with jt.flag_scope(use_cuda=1):
            with jt.profile(device=False, memory=False):
                with self.assertRaisesRegex(RuntimeError, "do not nest"):
                    jt.profile(device=False, memory=False).__enter__()

    def test_the_region_does_not_change_results(self):
        with jt.flag_scope(use_cuda=1):
            a = jt.randn(64, 64)
            b = jt.randn(64, 64)
            expected = (a @ b).numpy()
            with jt.profile():
                got = (a @ b).numpy()
        self.assertEqual(expected.tolist(), got.tolist())


@unittest.skipIf(not HAS_CUDA, NO_CUDA)
@unittest.skipIf(not _cupti_loaded(), NO_CUPTI)
class TestDeviceTime(unittest.TestCase):
    def test_kernels_are_attributed_to_the_operators_that_launched_them(self):
        with jt.flag_scope(use_cuda=1):
            step = _mlp_step()
            with jt.profile(memory=False) as prof:
                step()
        d = prof.device
        self.assertGreater(d["kernels"], 5)
        self.assertLessEqual(d["busy"], prof.wall_ns)
        self.assertGreaterEqual(d["attributed"], 0.95 * (d["kernel"] + d["copy"]))
        matmul = [row for row in prof.op_stats() if row.name == "cublas_matmul"]
        self.assertTrue(matmul and matmul[0].device_ns > 0 and matmul[0].kernels > 0)

    def test_device_time_agrees_with_a_device_bound_wall_clock(self):
        # 16 back-to-back 2048^3 matmuls keep the device saturated, so the wall
        # time per matmul is its device time plus a sliver of launch overhead.
        import time
        n = 16
        with jt.flag_scope(use_cuda=1):
            a = jt.randn(2048, 2048)
            b = jt.randn(2048, 2048)
            for _ in range(3):
                (a @ b).sync()
            jt.sync_all(True)
            outs = []
            start = time.perf_counter()
            for _ in range(n):
                outs.append(a @ b)
            jt.sync(outs)
            jt.sync_all(True)
            wall = (time.perf_counter() - start) / n
            with jt.profile(memory=False) as prof:
                outs = [a @ b for _ in range(n)]
                jt.sync(outs)
        rows = [row for row in prof.op_stats() if row.name == "cublas_matmul"]
        self.assertEqual(rows[0].calls, n)
        # A memset can be attributed through the runtime even when cuBLAS's
        # driver-launched kernels are lost. Check the kernels themselves,
        # independently of host scheduling and wall-clock timing.
        matmul_seqs = {op["seq"] for op in prof.op_records
                       if prof.strings[op["name"]] == "cublas_matmul"}
        self.assertTrue(prof.kernel_records)
        self.assertTrue(all(k["seq"] in matmul_seqs for k in prof.kernel_records))
        per_call = rows[0].device_ns / n / 1e9
        self.assertGreater(per_call, 0.5 * wall, (per_call, wall))
        self.assertLess(per_call, 1.1 * wall, (per_call, wall))

    def test_chrome_trace_has_host_operators_and_device_kernels(self):
        with jt.flag_scope(use_cuda=1):
            step = _mlp_step()
            with jt.profile() as prof:
                step()
        path = os.path.join(tempfile.mkdtemp(), "step.json")
        prof.export_chrome_trace(path)
        with open(path, encoding="utf-8") as f:
            events = json.load(f)["traceEvents"]
        host = [e for e in events if e.get("ph") == "X" and e["pid"] == 1 and e["tid"] == 2]
        device = [e for e in events if e.get("ph") == "X" and e["pid"] == 2]
        self.assertEqual(len(host), prof.host["operators"])
        self.assertEqual(len(device), prof.device["kernels"] + prof.device["copies"])
        self.assertTrue(any(e["name"] == "device memory (MiB)" for e in events))

    def test_direct_cuda_copy_and_fill_are_attributed_and_kernels_demangled(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            dst = jt.randn(512, 512).to("cuda")
            src = jt.randn(512, 512).to("cuda")
            x16 = jt.randn(32, 512).float16().to("cuda")
            dst.sync(); src.sync(); x16.sync()
            # Warmup
            dst._copy_into(src)
            self.assertTrue(dst._try_fill_zero_cuda())
            nn.softmax(x16, dim=-1).sync()
            jt.sync_all(True)

            with jt.profile(device=True, memory=False) as prof:
                for _ in range(3):
                    with jt.profiling.record_function("work"):
                        dst._copy_into(src)
                        self.assertTrue(dst._try_fill_zero_cuda())
                        y = nn.softmax(x16, dim=-1)
                        y.sync()
                    prof.step()
        d = prof.device
        self.assertGreater(d["cupti_version"], 0)
        self.assertGreater(d["copy_bytes"], 0)
        self.assertGreater(d["copy_bandwidth_gb_s"], 0.0)
        self.assertGreaterEqual(d["attributed"], 0.99 * (d["kernel"] + d["copy"]))
        op_names = {row.name for row in prof.op_stats()}
        self.assertIn("copy_into", op_names)
        self.assertIn("fill_zero", op_names)
        # Demangled kernel names never show raw Itanium mangling prefixes
        for kname, _, _, _ in prof.kernel_stats():
            self.assertFalse(kname.startswith("_Z"), kname)
        ranges = prof.range_stats()
        self.assertEqual([r["name"] for r in ranges], ["work"])
        self.assertGreater(ranges[0]["device_ns"], 0)
        steps = prof.step_stats()
        self.assertEqual(len(steps), 3)
        self.assertTrue(all(s["device_busy_ns"] > 0 for s in steps))
        h = prof.host
        parts = (h["python_and_graph_build"] + h["executor_planning"] + h["executor_compile"]
                 + h["operator_launch"] + h["device_wait"] + h["graph_launch"])
        self.assertLess(abs(parts - prof.wall_ns), 0.02 * prof.wall_ns + 20000, h)


@unittest.skipIf(not HAS_CUDA, NO_CUDA)
class TestMemory(unittest.TestCase):
    def test_the_traced_peak_is_the_pools_peak_and_names_what_was_live(self):
        with jt.flag_scope(use_cuda=1):
            x = jt.randn(1024, 1024)
            jt.sync_all(True)
            with jt.profile(device=False) as prof:
                big = jt.randn(8192, 8192)      # 256 MiB, live only inside the region
                (big * 2).sum().sync()
                del big
        mem = prof.memory
        self.assertEqual(mem.peak_allocated, jt.core.device_memory_peak(jt.core.current_device()))
        self.assertGreaterEqual(mem.peak_allocated - mem.start[0], 256 * MiB)
        tensors = dict((label, nbytes) for label, nbytes, _ in mem.live_by("tensor"))
        self.assertGreaterEqual(tensors.get("float32[8192,8192]", 0), 256 * MiB, tensors)
        sites = mem.live_by("site")
        self.assertTrue(any("test_step_profile.py" in label and nbytes >= 256 * MiB
                            for label, nbytes, _ in sites), sites)
        # What was already live is reported as such, not lost.
        origins = dict((label, nbytes) for label, nbytes, _ in mem.live_by("origin"))
        self.assertGreaterEqual(origins.get("allocated before profile", 0), 4 * MiB)
        self.assertGreaterEqual(mem.pool_peak_reserved, mem.peak_allocated)
        del x

    def test_the_reserved_high_water_is_counted_and_reset(self):
        with jt.flag_scope(use_cuda=1):
            device = jt.core.current_device()
            jt.sync_all(True)
            jt.gc()
            jt.core.reset_device_memory_peak(device)
            reserved = jt.core.device_memory_reserved(device)
            self.assertEqual(jt.core.device_memory_reserved_peak(device), reserved)
            big = jt.randn(8192, 8192)
            big.sync()
            grown = jt.core.device_memory_reserved(device)
            self.assertGreaterEqual(grown - reserved, 256 * MiB)
            del big
            jt.sync_all(True)
            jt.gc()
            self.assertGreaterEqual(jt.core.device_memory_reserved_peak(device), grown)
            self.assertLess(jt.core.device_memory_reserved(device), grown)

    def test_a_new_legacy_memory_session_starts_a_new_record(self):
        # `profile_memory_enable` used to keep the previous session's peak, so
        # a second, smaller session reported the first one's numbers.
        with jt.flag_scope(use_cuda=1):
            with jt.flag_scope(profile_memory_enable=1):
                (jt.randn(8192, 8192) * 2).sync()
                first = jt.core.get_peak_device_used_memory(0)
            jt.sync_all(True)
            jt.gc()
            with jt.flag_scope(profile_memory_enable=1):
                (jt.randn(256, 256) * 2).sync()
                second = jt.core.get_peak_device_used_memory(0)
        # The first session holds one 8192x8192 float32 (256 MiB); the second
        # must report its own ~256 KiB peak, not inherit the first one. Asked
        # as two bounds: `first - second >= 256 MiB` fell short by exactly the
        # second session's own allocation whenever the first peaked at one
        # buffer.
        self.assertGreaterEqual(first, 256 * MiB, (first, second))
        self.assertLess(second, 16 * MiB, (first, second))

    def test_existing_sliced_view_is_tracked_at_full_block_size(self):
        with jt.flag_scope(use_cuda=1):
            jt.sync_all(True)
            jt.gc()
            big = jt.randn(4096, 4096)          # 64 MiB
            big.sync()
            sl = big[:1, :1]                    # tiny view retaining the 64 MiB block
            sl.sync()
            del big
            jt.sync_all(True)
            with jt.profile(device=False, memory=True) as prof:
                z = sl + 1.0
                z.sync()
            del sl, z
        mem = prof.memory
        self.assertEqual(mem.untracked_at_start, 0)
        self.assertEqual(mem.unattributed_at_peak, 0)
        self.assertEqual(mem.peak_allocated, mem.pool_peak_allocated)
        self.assertGreaterEqual(mem.existing_bytes, 64 * MiB)


@unittest.skipIf(not HAS_CUDA, NO_CUDA)
class TestReplay(unittest.TestCase):
    def _replay(self):
        m = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
        m.eval()
        x = jt.randn(32, 256)
        replay = jt.graph_replay(m, x)
        for _ in range(6):
            replay(x).sync()
        jt.sync_all(True)
        if not replay.stats["graph"]:
            self.skipTest("this build did not record a device graph: %s" % replay._graph_refused)
        return replay, x

    def test_a_replayed_step_shows_its_graph_launch(self):
        with jt.flag_scope(use_cuda=1):
            replay, x = self._replay()
            with jt.profile(memory=False) as prof:
                replay(x).sync()
        self.assertEqual(prof.replay["graph_launches"], 1)
        launches = [row for row in prof.op_stats() if row.name == "cuda_graph_launch"]
        self.assertEqual(len(launches), 1)
        self.assertEqual(launches[0].calls, 1)
        deltas = [delta for name, delta, _ in prof.replay["sources"] if name.startswith("GraphReplay")]
        self.assertEqual(deltas, [{"captured": 0, "replayed": 1, "rebuilt": 0, "graph": 1}])
        if prof.device is not None:
            self.assertGreater(launches[0].device_ns, 0)
            self.assertGreater(launches[0].kernels, 0)
        self.assertIn("device-graph launches", prof.summary())

    def test_profile_scope_names_the_graph_launch_it_cannot_see(self):
        with jt.flag_scope(use_cuda=1):
            replay, x = self._replay()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with jt.profile_scope():
                    replay(x).sync()
                    jt.sync_all(True)
        messages = [str(w.message) for w in caught]
        self.assertTrue(any("device-graph" in m and "jt.profile" in m for m in messages), messages)

    def test_graph_capture_fence_allocations_match_pool_peak(self):
        with jt.flag_scope(use_cuda=1):
            m = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
            m.eval()
            x = jt.randn(32, 256)
            x.sync()
            jt.sync_all(True)
            with jt.profile(device=False, memory=True) as prof:
                rep = jt.graph_replay(m, x)
                for _ in range(5):
                    rep(x).sync()
            del rep
        self.assertEqual(prof.memory.peak_allocated, prof.memory.pool_peak_allocated)


class TestStacksAndRanges(unittest.TestCase):
    def test_stacks_name_the_line_that_built_each_operator(self):
        with jt.flag_scope(use_cuda=0):
            x = jt.randn(16, 16)
            x.sync()
            with jt.profile(stacks=True, memory=False) as prof:
                y = (x @ x).sum(); line = inspect.currentframe().f_lineno
                y.sync()
        records = [r for r in prof.op_records if r["stack"] > 0]
        self.assertTrue(records, "no operator carried a stack")
        lines = {f["line"] for r in records for f in prof.result.stacks[r["stack"]]
                 if f["filename"] == __file__}
        self.assertIn(line, lines)
        # Off again after the region: a plain profile records no stacks.
        with jt.flag_scope(use_cuda=0):
            with jt.profile(memory=False) as plain:
                (x + 1).sync()
        self.assertTrue(all(r["stack"] == 0 for r in plain.op_records))
        self.assertIsNone(plain.result.stacks)

    def test_an_operator_built_in_a_range_names_it_even_when_it_runs_after(self):
        with jt.flag_scope(use_cuda=0):
            x = jt.randn(16, 16)
            x.sync()
            with jt.profile(memory=False) as prof:
                with jt.profiling.record_function("build"):
                    y = x * 3 + 1          # built here, lazily
                y.sync()                   # and run here, after the range
        ranges = [r for r in prof.op_records if r["kind"] == 2]
        self.assertEqual(len(ranges), 1)
        built = [r for r in prof.op_records if r["kind"] == 0 and r["range"] == ranges[0]["seq"]]
        self.assertTrue(built, [(r["kind"], r["range"]) for r in prof.op_records])
        self.assertTrue(all(r["t_start"] >= ranges[0]["t_end"] for r in built))

    def test_a_fused_operator_names_every_line_fused_into_it(self):
        with jt.flag_scope(use_cuda=0):
            x = jt.randn(16, 16)
            x.sync()
            with jt.profile(stacks=True, memory=False) as prof:
                a = x * 2.5; first = inspect.currentframe().f_lineno
                b = a + 1.5; second = inspect.currentframe().f_lineno
                b.sync()
        fused = [r for r in prof.op_records if r["fused"] > 1 and r["stacks"] > 0]
        self.assertTrue(fused, [(prof.result.strings[r["name"]], r["stacks"]) for r in prof.op_records])
        ids = [int(i) for i in prof.result.strings[fused[0]["stacks"]].split(",")]
        lines = {f["line"] for i in ids for f in prof.result.stacks[i] if f["filename"] == __file__}
        self.assertLessEqual({first, second}, lines)

    def test_a_first_run_compile_is_compilation_not_launch(self):
        # A new kernel is generated and compiled while the executor plans the
        # batch, or else when its operator first runs; either way it is
        # compilation, and the operator's launch time leaves it out.
        with jt.flag_scope(use_cuda=0):
            x = jt.randn(37, 41)
            x.sync()
            with jt.profile(memory=False) as prof:
                # A constant no other test uses: this process has not built it.
                (x * 0.6180339 - 0.2718281).exp().sync()
        self.assertGreater(prof.result.host["executor_compile"], 0)
        compiled = [r for r in prof.op_records if r["compile_ns"] > 0]
        for r in compiled:
            self.assertGreaterEqual(r["t_compile"], r["t_start"])
            self.assertLessEqual(r["t_compile"] + r["compile_ns"], r["t_end"])
        self.assertGreaterEqual(prof.result.host["executor_compile"],
                                sum(r["compile_ns"] for r in compiled))

    @unittest.skipIf(not HAS_CUDA, NO_CUDA)
    def test_nvrtc_lazy_compile_is_attributed_to_compile_not_launch(self):
        with jt.flag_scope(use_cuda=1, use_nvrtc=1, use_parallel_op_compiler=0):
            x = jt.randn(64, 64)
            x.sync()
            with jt.profile(device=False, memory=False) as prof:
                (x * 0.7071067 - 0.5772156).tanh().sync()
        compiled = [r for r in prof.op_records if r["compile_ns"] > 0]
        self.assertTrue(compiled, prof.op_records)
        self.assertGreaterEqual(prof.result.host["executor_compile"],
                                sum(r["compile_ns"] for r in compiled))


if __name__ == "__main__":
    unittest.main()
