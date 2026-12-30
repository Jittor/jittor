"""CPU instruction queries must reflect the execution affinity."""
import os

import pytest
import torch


def test_intersect_available_cpus():
    from jittor.compat.torch.installers.cuda.bindings import _cpu_flag_intersection

    text = "processor : 0\nflags : avx2 avx512f\n\nprocessor : 4\nflags : avx2 avx512_bf16"
    assert _cpu_flag_intersection(text, None) == {"avx2"}
    assert _cpu_flag_intersection(text, {0}) == {"avx2", "avx512f"}
    assert _cpu_flag_intersection(text, {4}) == {"avx2", "avx512_bf16"}
    assert not _cpu_flag_intersection(text, {0, 1})
    assert not _cpu_flag_intersection("", None)


@pytest.mark.parametrize("query, flag", [
    ("_is_avx2_supported", "avx2"),
    ("_is_avx512_supported", "avx512f"),
    ("_is_avx512_bf16_supported", "avx512_bf16"),
    ("_is_amx_tile_supported", "amx_tile"),
])
def test_current_cpu_instruction_query(query, flag):
    if not hasattr(os, "sched_getaffinity") or not os.path.isfile("/proc/cpuinfo"):
        pytest.skip("Linux affinity and CPU info required")
    affinity = os.sched_getaffinity(0)
    with open("/proc/cpuinfo", encoding="ascii", errors="replace") as f:
        blocks = f.read().split("\n\n")
    entries = [dict(pair.strip().split(":", 1) for pair in block.splitlines() if ":" in pair)
               for block in blocks]
    clean = [{k.strip(): v.strip() for k, v in row.items()} for row in entries]
    supported = {int(row["processor"]) for row in clean
                 if row.get("processor", "").isdecimal() and flag in row.get("flags", "").split()}
    assert getattr(torch.cpu, query)() is (affinity <= supported)


def test_cpu_stream_is_local_and_restored_on_error():
    from contextvars import copy_context
    from torch import cpu

    assert cpu.is_available() and cpu.is_initialized()
    assert cpu.device_count() == 1 and cpu.current_device() == "cpu"
    assert cpu.amp.autocast is torch.cpu.amp.autocast
    initial = cpu.current_stream()
    other = copy_context()
    selected = cpu.Stream()
    with pytest.raises(ValueError, match="leave"):
        with cpu.stream(selected):
            assert cpu.current_stream() is selected
            assert other.run(cpu.current_stream) is initial
            with cpu.stream(None):
                assert cpu.current_stream() is selected
            raise ValueError("leave")
    assert cpu.current_stream() is initial
    assert cpu.Event().query()


def test_cpu_stream_context_reuse_across_interleaved_contexts():
    import contextvars

    base_stream = torch.cpu.current_stream()
    s1 = torch.cpu.Stream()
    ctx_mgr = torch.cpu.stream(s1)
    ctx_a = contextvars.copy_context()
    ctx_b = contextvars.copy_context()

    ctx_a.run(ctx_mgr.__enter__)
    assert ctx_a.run(torch.cpu.current_stream) is s1
    ctx_b.run(ctx_mgr.__enter__)
    assert ctx_b.run(torch.cpu.current_stream) is s1
    ctx_a.run(ctx_mgr.__exit__, None, None, None)
    assert ctx_a.run(torch.cpu.current_stream) is base_stream
    assert ctx_b.run(torch.cpu.current_stream) is s1
    ctx_b.run(ctx_mgr.__exit__, None, None, None)
    assert ctx_b.run(torch.cpu.current_stream) is base_stream
