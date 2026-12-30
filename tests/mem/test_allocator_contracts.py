# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers: Dun Liang <randonlang@gmail.com>.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Allocator contracts that only break under non-default allocator flags.

See ``https://github.com/JittorEcosystem/jittor-dev-skills/blob/main/skills/jittor-graph-and-memory/references/allocator-flag-matrix.md`` for why each flag
combination below is needed and how to add a new one.
"""

from _helpers import capability as _test_capability
from _helpers.child_process import run_child_script
import gc
import unittest
from pathlib import Path

import numpy as np

import jittor as jt


REPO_ROOT = Path(__file__).resolve().parents[2]

# Allocator stacks that reach a different alloc() implementation.  The default
# (SFRL over the raw allocator) hides every bug in the raw allocators because
# SFRL always writes back a block id.
ALLOCATOR_FLAGS = (
    ("default", {}),
    ("no_sfrl", {"use_sfrl_allocator": 0}),
    ("nfef", {"use_nfef_allocator": 1}),
    ("no_temp", {"use_temp_allocator": 0}),
)


class TestAllocatorContracts(unittest.TestCase):

    def test_inplace_ops_use_the_explicit_share_relation(self):
        for relative in (
                "src/ops/composite/getitem_op.cc",
                "src/ops/composite/setitem_op.cc"):
            source = (REPO_ROOT / relative).read_text(encoding="utf-8")
            self.assertIn(
                "shares_allocation_with", source,
                f"{relative} still infers aliasing from allocator handles")

    def _getitem_roundtrip(self, name, flags):
        with jt.flag_scope(**flags):
            for trial in range(8):
                # the var under test must come from exe.allocator (the one the
                # flags select), not from cpu_allocator, which is always SFRL
                a = jt.array(
                    (np.arange(32, dtype="float32") + 1 + trial * 100).reshape(4, 8)) * 1.0
                a.sync()
                # getitem_inplace marks this op _inplace and calls
                # Var::share_with; when the underlying allocator refuses to
                # share, the kernel must still copy. Index 0 is the reliable
                # trigger: the share offset is 0 and so was the stale
                # allocation value that the raw allocators left behind.
                b = a[0]
                want = (np.arange(32, dtype="float32") + 1 + trial * 100).reshape(4, 8)[0]
                np.testing.assert_array_equal(
                    b.numpy(), want,
                    err_msg=f"getitem lost the copy under {name} (trial {trial})")
                del a, b
                gc.collect()

    def _setitem_roundtrip(self, name, flags):
        with jt.flag_scope(**flags):
            for trial in range(8):
                a = jt.array(np.zeros((4, 8), "float32")) * 1.0
                a.sync()
                row = jt.array(np.arange(8, dtype="float32") + 1 + trial * 100)
                a[0] = row
                want = np.zeros((4, 8), "float32")
                want[0] = np.arange(8, dtype="float32") + 1 + trial * 100
                np.testing.assert_array_equal(
                    a.numpy(), want,
                    err_msg=f"setitem lost the copy under {name} (trial {trial})")
                del a, row
                gc.collect()

    def test_getitem_copies_under_every_allocator(self):
        for name, flags in ALLOCATOR_FLAGS:
            with self.subTest(allocator=name):
                self._getitem_roundtrip(name, flags)

    def test_setitem_copies_under_every_allocator(self):
        for name, flags in ALLOCATOR_FLAGS:
            with self.subTest(allocator=name):
                self._setitem_roundtrip(name, flags)

    def test_empty_var_under_every_allocator(self):
        # A zero-element var used to get the fake pointer 0x10 from the CUDA
        # allocators, and free() decided by size, so a reshape between alloc
        # and free sent 0x10 to cudaFree.
        # Trigger a prior non-empty allocation so raw/nfef allocators also
        # exercise repeated empty ArrayOp construction and materialization.
        _prior = jt.array(np.ones((1,), "float32"))
        assert _prior.numpy().shape == (1,)
        for name, flags in ALLOCATOR_FLAGS:
            with self.subTest(allocator=name):
                with jt.flag_scope(**flags):
                    a = jt.array(np.zeros((0, 4), "float32"))
                    assert a.numpy().shape == (0, 4)
                    a2 = jt.array(np.zeros((0, 4), "float32"))
                    assert a2.numpy().shape == (0, 4)
                    b = a + 1
                    assert b.numpy().shape == (0, 4)
                    c = jt.concat(
                        [jt.array(np.ones((2, 4), "float32")), a], 0)
                    np.testing.assert_array_equal(c.numpy(), np.ones((2, 4), "float32"))
                    del a, b, c
                    gc.collect()

    def test_gc_all_is_reentrant(self):
        # gc_all() is exposed to Python and is also called from inside
        # SFRLAllocator::alloc's retry path; the per-allocator locks must not
        # deadlock on either route.
        for name, flags in ALLOCATOR_FLAGS:
            with self.subTest(allocator=name):
                with jt.flag_scope(**flags):
                    x = jt.array(
                        np.random.rand(256, 256).astype("float32"))
                    x.sync()
                    jt.gc()
                    y = x * 2
                    np.testing.assert_allclose(
                        y.numpy(), x.numpy() * 2, rtol=1e-5)
                    del x, y
                    gc.collect()
        jt.gc()


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "Cuda not found")
class TestAllocatorContractsCuda(TestAllocatorContracts):

    def setUp(self):
        self._scope = jt.flag_scope(use_cuda=1)
        self._scope.__enter__()

    def tearDown(self):
        self._scope.__exit__(None, None, None)


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "Cuda not found")
class TestHostCopyDestination(unittest.TestCase):
    """``x.cpu()`` must not take its destination out of device memory.

    The executor allocates an op's outputs in the op's own allocator. The
    device-to-host ``device_copy`` behind ``Var.cpu()`` was handled after the
    fact instead: the destination was allocated on the device like any other
    output, filled by way of a separate host block, and the device block was
    then thrown away. Moving a tensor off the card therefore needed twice its
    size *on the card*, and anything past half of device memory failed with
    ``cudaMalloc failed`` -- exactly the case where getting it off the device
    is the point.

    Size is the only assertion that separates the two implementations. A
    counter-based check does not: the source's own block goes back to the pool
    first, so a device-allocated destination can be served from it without the
    pool growing, and the test passes either way.
    """

    def setUp(self):
        self._scope = jt.flag_scope(use_cuda=1)
        self._scope.__enter__()

    def tearDown(self):
        self._scope.__exit__(None, None, None)
        jt.clean()

    def test_a_tensor_past_half_the_card_still_moves_to_host(self):
        total = jt.get_mem_info().total_cuda_ram
        # 60% of the card: one copy fits, two do not.
        floats = int(total * 0.6) // 4
        side = 1024 * 1024
        rows = max(floats // side, 1)
        try:
            source = jt.ones((rows, side))
            source.sync()
        except RuntimeError as exc:
            self.skipTest("cuda device has no room for the source: %s" % exc)

        host = source.cpu()
        host.sync()
        self.assertEqual(host.location(), "cpu")
        self.assertEqual(source.location(), "device")
        self.assertEqual(float(host.numpy().flat[0]), 1.0)
        self.assertEqual(float(host.numpy().flat[-1]), 1.0)

    def test_host_copy_keeps_its_gradient(self):
        x = jt.array(np.arange(6, dtype="float32")).cuda()
        g = jt.grad((x.cpu() * x.cpu()).sum(), x)
        np.testing.assert_allclose(
            g.numpy(), 2 * np.arange(6, dtype="float32"), rtol=1e-6)


_SEGMENT_PROBE = """
import jittor as jt
jt.flags.use_cuda = 1
for megabytes in (6, 12, 12.5, 30):
    jt.sync_all(True)
    jt.gc()
    with jt.profile(memory=True, device=False) as p:
        x = jt.zeros((int(megabytes * 2**20) // 4,), "float32")
        x.sync()
    del x
    print("SEGMENT", megabytes, p.memory.pool_peak_reserved // 2**20)
"""


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "Cuda not found")
class TestDeviceSegmentSizes(unittest.TestCase):
    """What the device pool reserves for one request, from an empty pool.

    Up to half a segment (`sfrl_large_block_size_device`, 20 MB) requests share
    one; above that each gets a segment of its own, rounded to 2 MB, as in
    PyTorch. A 12 MB activation in a shared segment left 8 MB only something
    smaller could use, and BERT-base training reserved 0.7 GB more for it.
    Measured in a child: this process' pool holds whatever earlier tests left.
    """

    def test_a_request_past_half_a_segment_gets_its_own(self):
        result = run_child_script(_SEGMENT_PROBE, text=True, name="segments")
        self.assertEqual(result.returncode, 0, result.stderr)
        reserved = {}
        for line in result.stdout.splitlines():
            if line.startswith("SEGMENT "):
                _, megabytes, size = line.split()
                reserved[float(megabytes)] = int(size)
        self.assertEqual(reserved, {6.0: 20, 12.0: 12, 12.5: 14, 30.0: 30})


_TRIM_PROBE = """
import jittor as jt
jt.flags.use_cuda = 1
jt.flags.sfrl_trim_before_grow = %d
def reserved():
    jt.sync_all(True)
    return jt.core.device_pool_stats(0)[1] // 2**20
def churn():
    # Allocations elsewhere in the pool, one small segment's worth, so that a
    # free segment ages without anything else moving.
    for _ in range(32):
        y = jt.zeros((256,), "float32")
        y.sync()
        del y
churn()
base = reserved()
held = []
for step in %r:
    if step == "churn":
        churn()
        continue
    x = jt.zeros((step * 2**20 // 4,), "float32")
    x.sync()
    held.append(reserved() - base)
    del x
print("TRIM", *held)
"""


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "Cuda not found")
class TestDeviceSegmentTrim(unittest.TestCase):
    """A device pool about to hold more than it ever has hands back segments
    it holds entirely free and has not used for a while
    (`sfrl_trim_before_grow`, `SFRLAllocator::trim_before_growing`).

    A 30 MB segment, free, cannot serve 40 MB: kept, it is 30 MB the pool
    holds past its peak. The trim hands it back and the 40 MB segment takes
    its place; the next 30 MB is cut from that one. A ResNet-50 training step
    reserved 6.40 GB for a 5.51 GB peak without it, 5.73 with it.
    """

    def _held(self, trim, plan):
        result = run_child_script(_TRIM_PROBE % (trim, plan), text=True, name="trim")
        self.assertEqual(result.returncode, 0, result.stderr)
        line = [l for l in result.stdout.splitlines() if l.startswith("TRIM ")][0]
        return [int(v) for v in line.split()[1:]]

    def test_an_idle_segment_of_the_wrong_size_is_replaced_not_kept(self):
        self.assertEqual(self._held(1, [30, "churn", 40, 30]), [30, 40, 40])

    def test_without_the_trim_the_pool_keeps_both(self):
        self.assertEqual(self._held(0, [30, "churn", 40, 30]), [30, 70, 70])

    def test_a_segment_freed_a_moment_ago_is_kept(self):
        # Most likely the next layer's, of the same size.
        self.assertEqual(self._held(1, [30, 40]), [30, 70])

    def test_a_segment_far_smaller_than_the_request_is_kept(self):
        # Under an eighth of it: one of many a large request would shred.
        self.assertEqual(self._held(1, [30, "churn", 300]), [30, 330])


if __name__ == "__main__":
    unittest.main()
