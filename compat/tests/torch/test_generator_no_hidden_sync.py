"""Private generator state changes preserve lazy draws without a device wait."""

import ctypes
import pickle
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def test_private_state_operations_do_not_wait_for_devices(device):
    with patch.object(jt, "sync_all", wraps=jt.sync_all) as sync:
        generator = torch.Generator(device)
        sync.assert_not_called()
        assert generator.initial_seed() == 67280421310721
        generator.manual_seed(0)
        state = generator.get_state()
        generator.set_state(state)
        assert generator.seed() == generator.initial_seed()
        for call in sync.call_args_list:
            assert call.args == (False,) and not call.kwargs
        if device == "cuda":
            sync.assert_not_called()


@pytest.mark.parametrize("factory", [torch.rand, torch.randn])
def test_pending_draws_survive_snapshot_restore_and_reseed(device, factory):
    def draw(generator):
        return factory(17, device=device, generator=generator)

    def read(value):
        assert value.device.type == device
        return value.cpu().numpy().copy()

    with jt.flag_scope(lazy_execution=1, auto_flush_ops=0):
        reference = torch.Generator(device).manual_seed(-1)
        expected = [read(draw(reference)) for _ in range(3)]
        generator = torch.Generator(device).manual_seed(-1)
        first = draw(generator)
        state = generator.get_state()
        second = draw(generator)
        cloned = pickle.loads(pickle.dumps(generator))
        third = draw(generator)
        generator.set_state(state)
        replay = draw(generator)
        generator.manual_seed(-1)
        reset = draw(generator)
        new_seed = generator.seed()
        fresh = draw(generator)

        # Materialize in reverse order so later reseeds cannot mask a stale draw.
        reference.manual_seed(new_seed)
        np.testing.assert_array_equal(read(fresh), read(draw(reference)))
        np.testing.assert_array_equal(read(reset), expected[0])
        np.testing.assert_array_equal(read(replay), expected[1])
        np.testing.assert_array_equal(read(draw(cloned)), expected[2])
        np.testing.assert_array_equal(read(third), expected[2])
        np.testing.assert_array_equal(read(second), expected[1])
        np.testing.assert_array_equal(read(first), expected[0])


def test_private_state_leaves_unrelated_cuda_stream_pending(device):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    with jt.flag_scope(use_cuda=1, lazy_execution=1, auto_flush_ops=0):
        def exercise():
            generator = torch.Generator(device).manual_seed(11)
            pending = torch.rand(13, device=device, generator=generator)
            state = generator.get_state()
            generator.set_state(state)
            generator.seed()
            return pending

        expected = exercise().cpu().numpy().copy()
        jt.sync_all(True)
        # Issue a bounded delay on the independent communication stream.
        dev = int(jt.current_device())
        delay = jt.code(
            (1,), "int32",
            cuda_header="""
#include "runtime/cuda_streams.h"
__global__ void generator_delay() {
    unsigned long long start = clock64();
    while (clock64() - start < 700000000ull) {}
}
""",
            cuda_src=f"""
    auto stream = reinterpret_cast<cudaStream_t>(cuda_stream_handle(CUDA_COMMUNICATION_STREAM, {dev}));
    generator_delay<<<1, 1, 0, stream>>>();
    cudaMemsetAsync(out0_p, 0, sizeof(int32), 0);
""",
        )
        delay.sync()
        driver = ctypes.CDLL("libcuda.so.1")
        stream = ctypes.c_void_p(jt.core._cuda_stream_handle(1, dev))
        try:
            assert driver.cuStreamQuery(stream) == 600  # CUDA_ERROR_NOT_READY
            pending = exercise()
            assert driver.cuStreamQuery(stream) == 600
        finally:
            jt.sync_all(True)
        np.testing.assert_array_equal(pending.cpu().numpy(), expected)
