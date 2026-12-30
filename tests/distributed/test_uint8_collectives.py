"""Two-rank native all-reduce checks shared by the CPU and Ascend gates.

The default test launches its own CPU workers. For an externally managed
run, launch with jtrun -n 2 --backend gloo (or hccl) and set
JITTOR_TEST_UINT8_COLLECTIVE to the selected backend. An explicitly
requested run fails on an absent communicator or unexpected device.
"""
import os
from pathlib import Path
import tempfile

import numpy as np


def _check_result(value, expected, backend):
    value.sync()
    if backend == "hccl":
        assert value.location() == "device"
    actual = value.numpy()
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def _check_rank(jt, dist, backend, rank):
    # Values across the sign bit detect a lossy reinterpretation as int8.
    left = np.array([0, 127, 128, 255, 0, 255], dtype=np.uint8)
    right = np.array([255, 128, 127, 0, 0, 255], dtype=np.uint8)
    for op, expected in (("min", np.minimum(left, right)), ("max", np.maximum(left, right))):
        source = jt.array((left, right)[rank])
        _check_result(dist.all_reduce(source, op), expected, backend)
        if backend == "hccl":
            # Both public tensor and low-level module calls bypass the Python group adapter.
            _check_result(source.mpi_all_reduce(op), expected, backend)
            raw = jt.compile_extern.hccl_ops.hccl_all_reduce(source, op, 0)
            _check_result(raw, expected, backend)
        _check_result(source, (left, right)[rank], backend)

    values = np.array([[0, 7, 128, 1, 255, 128], [255, 9, 1, 2, 255, 4]], dtype=np.uint8)
    for op, operation in (("sum", np.add), ("product", np.multiply)):
        _check_result(dist.all_reduce(jt.array(values[rank]), op), operation(*values), backend)
    # P1-1 regression: uint8 mean must widen before division so values >= 128 do not wrap mod 256.
    mean_vals = np.array([[127, 128, 200, 255, 0], [127, 128, 200, 255, 255]], dtype=np.uint8)
    expected_mean = ((mean_vals[0].astype(np.int32) + mean_vals[1].astype(np.int32)) // 2).astype(np.uint8)
    _check_result(dist.all_reduce(jt.array(mean_vals[rank])), expected_mean, backend)
    _check_result(dist.all_reduce(jt.array(mean_vals[rank]), "mean"), expected_mean, backend)
    if backend == "hccl":
        _check_result(jt.array(mean_vals[rank]).mpi_all_reduce("mean"), expected_mean, backend)
    signed = np.array([[-1, 257], [511, -128]], dtype=np.int32)
    _check_result(dist.all_reduce(jt.array(signed[rank]), "min"), np.minimum(*signed), backend)


def _launch_cpu_pair():
    # Complete the first core build before either rank imports the backend.
    import jittor  # noqa: F401
    from _helpers.child_process import PYTHON, run_python_child

    script = Path(__file__).resolve()
    root = script.parents[2]
    launcher = root / "python" / "jittor" / "distributed" / "launch.py"
    with tempfile.TemporaryDirectory() as logs:
        done = run_python_child(
            [launcher, "-n", "2", "--backend", "gloo", "--standalone",
             "--logdir", logs, "--", PYTHON, script],
            cwd=root,
            env={"JITTOR_TEST_UINT8_COLLECTIVE": "gloo", "CUDA_VISIBLE_DEVICES": ""},
            without_torch_mode=True,
            merge_stderr=True,
        )
        reports = {}
        for rank in range(2):
            path = Path(logs) / f"rank{rank}.log"
            reports[rank] = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        assert done.returncode == 0, (done.stdout[-2000:], {r: v[-2000:] for r, v in reports.items()})
        for rank, text in reports.items():
            assert f"uint8 collective verified gloo {rank}" in text.splitlines(), text[-2000:]


def test_uint8_collectives():
    backend = os.environ.get("JITTOR_TEST_UINT8_COLLECTIVE")
    if backend is None:
        _launch_cpu_pair()
        return
    assert backend in ("gloo", "hccl")
    import jittor as jt
    from jittor import distributed as dist
    from jittor._runtime.fallback import forbid_backend_fallbacks

    rank = int(os.environ["RANK"])
    assert rank in (0, 1) and int(os.environ["WORLD_SIZE"]) == 2
    flags = dict(use_cuda=0)
    if backend == "hccl":
        assert jt.compiler.has_acl
        flags = dict(async_execution=0, use_sfrl_allocator=1, use_nfef_allocator=0, use_acl=1, use_cuda=1)
    with jt.runtime.scope(**flags), forbid_backend_fallbacks():
        dist.init_process_group(backend=backend)
        try:
            assert dist.get_world_size() == 2 and dist.get_rank() == rank
            assert dist.get_backend() == backend
            if backend == "hccl":
                assert dist.get_hccl_world_info() == {"initialized": True, "rank": rank, "world_size": 2}
            _check_rank(jt, dist, backend, rank)
            jt.sync_all(True)
            assert jt.core.backend_fallback_count() == 0
            print("uint8 collective verified", backend, rank, flush=True)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    test_uint8_collectives()
