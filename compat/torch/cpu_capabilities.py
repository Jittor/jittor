"""Read CPU ISA availability from the running host, without tensor execution."""
import platform
from pathlib import Path


def _is_avx512_bf16_supported():
    # AVX-512 is an x86 ISA; querying it on ARM does not require an accelerator.
    if platform.machine().lower() not in {"x86_64", "amd64", "i386", "i686"}:
        return False
    if platform.system() != "Linux":
        raise NotImplementedError("CPU AVX512 BF16 detection currently requires Linux on x86")
    flags = [set(line.split(":", 1)[1].split())
             for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.partition(":")[0].strip() == "flags"]
    if not flags:
        raise RuntimeError("Linux CPU feature flags are unavailable")
    return all("avx512_bf16" in item for item in flags)
