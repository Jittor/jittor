"""Genuine NPU owner regressions. Source/host checks grant no device support."""
import os

import pytest
import torch

from jittor._runtime.fallback import forbid_backend_fallbacks

pytestmark = pytest.mark.skipif(os.environ.get("JITTOR_TEST_DEVICES") != "npu",
                                reason="requires a real ACL allocation")


def test_default_generators_are_stable_actual_acl_views():
    torch.npu.init()
    generators = torch.npu.default_generators
    assert isinstance(generators, tuple)
    assert len(generators) == torch.npu.device_count()
    assert torch.npu.is_initialized()
    assert torch.npu.initial_seed is torch.npu.random.initial_seed
    for index, generator in enumerate(generators):
        assert generator is torch.npu.default_generators[index]
        assert generator.device == torch.device("npu:%d" % index)
        before = generator.get_state()
        try:
            assert generator.manual_seed(129 + index) is generator
            assert generator.initial_seed() == 129 + index
            with torch.npu.device(index):
                assert torch.npu.initial_seed() == 129 + index
                state = generator.get_state()
                first = torch.rand((16,), device="npu:%d" % index)
                first = first.cpu().tolist()
                generator.set_state(state)
                second = torch.rand((16,), device="npu:%d" % index)
                assert second.cpu().tolist() == first
        finally:
            generator.set_state(before)


@pytest.mark.parametrize("name,dtype", [
    ("BFloat16Tensor", torch.bfloat16), ("ByteTensor", torch.uint8),
    ("DoubleTensor", torch.float64), ("FloatTensor", torch.float32),
    ("HalfTensor", torch.float16), ("IntTensor", torch.int32),
    ("LongTensor", torch.int64)])
def test_typed_constructors_retain_real_device_dtype_and_values(name, dtype):
    constructor = getattr(torch.npu, name)
    value = constructor([[1, 2], [3, 4]])
    assert value.device == torch.device("npu:%d" % torch.npu.current_device())
    assert value.dtype == dtype
    assert value.requires_grad is False
    assert isinstance(value, constructor)
    assert not isinstance(torch.tensor([1], device="cpu", dtype=dtype), constructor)
    assert value.cpu().tolist() == [[1, 2], [3, 4]]
    shape = constructor(2, 3)
    shape.fill_(2)
    assert shape.cpu().tolist() == [[2, 2, 2], [2, 2, 2]]
    assert constructor().numel() == 0


@pytest.mark.parametrize("value", [-0.0, -3.25, 1.0000000000000002, float("inf"), float("nan")])
def test_npu_double_fill_preserves_bits_and_storage(value):
    import numpy as np

    tensor = torch.npu.DoubleTensor(2, 3)
    assert tensor.device.type == "npu" and tensor.dtype == torch.float64
    alias = tensor.view(6)
    assert tensor.fill_(value) is tensor
    actual = np.asarray(alias.cpu().tolist(), dtype=np.float64)
    expected = np.full(6, value, dtype=np.float64)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_explicit_default_generator_uses_matching_global_stream():
    torch.npu.init()
    generators = torch.npu.default_generators
    with forbid_backend_fallbacks():
        for index, generator in enumerate(generators):
            device = "npu:%d" % index
            before = generator.get_state()
            try:
                explicit = torch.rand((16,), device=device, generator=generator)
                assert explicit.device == generator.device
                values = explicit.cpu().tolist()
                after = generator.get_state().tolist()
                assert after != before.tolist()
                generator.set_state(before)
                assert torch.rand((16,), device=device).cpu().tolist() == values
                assert generator.get_state().tolist() == after
                with pytest.raises(RuntimeError, match="device type"):
                    torch.rand((16,), device="cpu", generator=generator)
                if len(generators) > 1:
                    other = (index + 1) % len(generators)
                    with pytest.raises(RuntimeError, match="same ACL device"):
                        torch.rand((16,), device="npu:%d" % other, generator=generator)
                assert generator.get_state().tolist() == after
            finally:
                generator.set_state(before)
