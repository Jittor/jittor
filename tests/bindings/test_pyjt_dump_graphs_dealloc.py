"""Regression tests for DumpGraphs tp_basicsize, GET_INITED_FLAG, and tp_dealloc."""
import gc

import pytest


@pytest.fixture(scope="module")
def dump_graphs_layout_probe():
    import jittor as jt
    import jittor_utils

    return jittor_utils.compile_module(r"""
#include "core/graph.h"
namespace jittor {
// @pyjt(expected_min_basicsize)
int64 expected_min_basicsize() {
    return static_cast<int64>(sizeof(PyObject) + sizeof(DumpGraphs) + sizeof(uint64));
}
}
""", jt.compiler.cc_flags)


def test_dump_graphs_basicsize_includes_inited_flag_and_stress_dealloc(dump_graphs_layout_probe):
    import jittor as jt

    min_size = dump_graphs_layout_probe.expected_min_basicsize()
    assert jt.core.DumpGraphs.__basicsize__ >= min_size

    # Direct DumpGraphs() construction runs @pyjt(__init__) and exposes valid vectors.
    for _ in range(64):
        direct = jt.core.DumpGraphs()
        assert direct.hold_vars == []
        assert direct.nodes_info == []
        del direct

    # Uninitialized instance created via __new__ must reject property access
    # cleanly instead of touching unconstructed vectors, then work after __init__().
    for _ in range(64):
        raw = jt.core.DumpGraphs.__new__(jt.core.DumpGraphs)
        with pytest.raises(RuntimeError, match="not initialized"):
            _ = raw.hold_vars
        with pytest.raises(RuntimeError, match="not initialized"):
            raw.hold_vars = ["payload"]
        del raw
    raw_then_init = jt.core.DumpGraphs.__new__(jt.core.DumpGraphs)
    raw_then_init.__init__()
    assert raw_then_init.hold_vars == []
    raw_then_init.hold_vars = ["ok"]
    assert raw_then_init.hold_vars == ["ok"]
    del raw_then_init
    with pytest.raises((TypeError, RuntimeError)):
        jt.core.DumpGraphs(123)

    # Repeated __init__() on both direct and converter-created DumpGraphs must
    # reset the existing vectors cleanly without leaking native memory.
    x_leak = jt.array([1.0, 2.0])
    y_leak = x_leak + 1.0
    for target in (jt.core.DumpGraphs(), jt.dump_all_graphs()):
        target.hold_vars = ["a" * 1024] * 16
        assert len(target.hold_vars) == 16
        with pytest.raises((TypeError, RuntimeError)):
            target.__init__(123)
        assert len(target.hold_vars) == 16
        target.__init__()
        assert target.hold_vars == []
        assert target.nodes_info == []
        assert target.inputs == []
        assert target.outputs == []
    del y_leak, x_leak

    # Measure RSS growth for repeated __init__() in a fresh subprocess so prior
    # high-water allocations in the parent process cannot mask a native leak.
    from _helpers.child_process import run_child_script
    run_child_script(r"""
import sys
try:
    import resource
except ImportError:
    sys.exit(0)
import jittor as jt

def rss_bytes():
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return val if sys.platform == "darwin" else val * 1024

reinit = jt.core.DumpGraphs()
payload = ["k" * 1024] * 256
# Warm up allocator once before sampling baseline.
reinit.hold_vars = payload
reinit.__init__()
before = rss_bytes()
# 256 iterations x 256 KiB = 64 MiB cumulative if leaking.
for _ in range(256):
    reinit.hold_vars = payload
    reinit.__init__()
    assert reinit.hold_vars == []
after = rss_bytes()
assert after - before < 16 * 1024 * 1024, (before, after)
""", check=True)

    # Repeatedly allocate and free DumpGraphs interleaved with same-size-class
    # pymalloc allocations to expose any 8-byte out-of-bounds init-flag write.
    x = jt.array([1.0, 2.0, 3.0])
    y = x * 2.0 + 1.0
    churn = []
    for i in range(500):
        g = jt.dump_all_graphs()
        assert len(g.nodes_info) > 0
        assert len(g.hold_vars) > 0
        churn.append(bytearray(min_size))
        if i % 32 == 0:
            churn.clear()
        del g
    churn.clear()
    del y, x
    gc.collect()
