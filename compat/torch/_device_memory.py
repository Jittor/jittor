"""Driver memory queries shared by accelerator facades."""
import jittor as jt


def driver_mem_info(index):
    # The compiled backend selects the requested ordinal and restores the
    # caller's context. Allocator counters cannot account for other processes.
    info = jt.core._device_driver_mem_info(index)
    if not info:
        raise RuntimeError(f"Driver memory query failed for device {index}")
    free, total = info
    return free, total
