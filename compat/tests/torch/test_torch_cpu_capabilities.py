"""The downstream CPU platform must query actual ISA, not a fake accelerator."""
import platform
from pathlib import Path
import torch


def test_avx512_bf16_query_matches_host_isa():
    actual = torch.cpu._is_avx512_bf16_supported()
    assert type(actual) is bool
    if platform.machine().lower() not in {"x86_64", "amd64", "i386", "i686"}:
        assert actual is False
    elif platform.system() == "Linux":
        flags = [set(x.split(":", 1)[1].split()) for x in Path("/proc/cpuinfo").read_text().splitlines()
                 if x.partition(":")[0].strip() == "flags"]
        assert actual == all("avx512_bf16" in x for x in flags)
