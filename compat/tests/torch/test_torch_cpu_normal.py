"""Native CPU randn selection, replay and reference sequence boundaries."""
import numpy as np
import pytest
import torch
import jittor as jt
from jittor._core.var import ops as native_ops


@pytest.fixture(autouse=True)
def preserve_random_state():
    with torch.random.fork_rng(devices=[]):
        yield


@pytest.mark.parametrize("explicit", [False, True])
def test_cpu_randn_scalar_reference_and_frontend(explicit):
    torch.manual_seed(42)
    kwargs = {"generator": torch.Generator().manual_seed(42)} if explicit else {}
    value = torch.randn(6, dtype=torch.float32, device="cpu", requires_grad=True, **kwargs)
    assert isinstance(value, torch.Tensor)
    assert value.device.type == "cpu" and value.is_leaf and value.requires_grad
    expected = np.array(
        [0.3366903663, 0.1288094074, 0.2344623655, 0.2303330302,
         -1.1228563786, -0.1863282919], dtype=np.float32)
    np.testing.assert_array_equal(value.detach().numpy(), expected)


@pytest.mark.parametrize("length, expected", [
    (16, [1.9269153, 1.4872841, 0.9007172, -2.105521, 0.67841846, -1.2345449]),
    (17, [1.9269153, -0.15959747, -0.49739754, 0.43958926, -0.75813115, 1.07831764]),
])
def test_cpu_randn_changes_to_block_generation_at_sixteen(length, expected):
    generator = torch.Generator().manual_seed(42)
    value = torch.randn(size=(length,), device="cpu", dtype=torch.float32, generator=generator)
    np.testing.assert_allclose(value.numpy()[:6], expected, rtol=0, atol=5e-7)


def test_snapshot_preserves_cached_normal_and_native_substream():
    torch.manual_seed(129)
    torch.randn(3, dtype=torch.float64, device="cpu").sync()
    state = torch.get_rng_state()

    def draw():
        return [value.numpy().copy() for value in (
            torch.randn(17, dtype=torch.float64, device="cpu"),
            torch.rand(13, device="cpu"),
            torch.randn_like(torch.zeros(3, dtype=torch.float64, device="cpu")),
        )]

    expected = draw()
    torch.set_rng_state(state)
    for actual, reference in zip(draw(), expected):
        np.testing.assert_array_equal(actual, reference)
    before = torch.get_rng_state().numpy().copy()
    with pytest.raises(RuntimeError):
        torch.set_rng_state(torch.tensor(before[:-20], dtype=torch.uint8, device="cpu"))
    np.testing.assert_array_equal(torch.get_rng_state().numpy(), before)


def test_fork_rng_continues_cpu_normal_sequence():
    torch.manual_seed(71)
    torch.randn(3, device="cpu").sync()
    with torch.random.fork_rng(devices=[]):
        first = torch.randn(13, device="cpu").numpy().copy()
    np.testing.assert_array_equal(torch.randn(13, device="cpu").numpy(), first)


def test_native_compat_normal_refuses_an_unsupported_output_dtype():
    with jt.runtime.scope(use_cuda=0):
        with pytest.raises(RuntimeError, match="requires a CPU float32 or float64 output"):
            native_ops.random((3,), "float16", "normal", None, True)


@pytest.mark.parametrize("draw,dtype", [
    (torch.rand, torch.float32),
    (torch.randn, torch.float32),
    (torch.randn, torch.float64),
])
def test_large_cpu_draw_matches_serial_blocks_and_continuation(draw, dtype):
    # Splitting on a complete normal block leaves the same overlapping tail.
    def sample(parts):
        generator = torch.Generator().manual_seed(713)
        def take(count):
            return draw(count, device="cpu", dtype=dtype, generator=generator).numpy().copy()
        take(13)
        values = np.concatenate([take(n) for n in parts])
        return values, take(31), generator.get_state().numpy().copy()

    serial = sample([65536] * 4 + [39])
    bulk = sample([4 * 65536 + 39])
    for actual, expected in zip(bulk, serial):
        np.testing.assert_array_equal(actual, expected)


def test_minstd_single_step_guard_detects_rejection_sampling_and_max_draw():
    with jt.runtime.scope(use_cuda=0):
        probe = jt.code(
            (2,),
            "int32",
            [],
            cpu_header="""
#include "ops/composite/random_op.h"
namespace {
struct P0952RejectionUniform {
    explicit P0952RejectionUniform(float, float) {}
    template <class Engine>
    float operator()(Engine& g) {
        constexpr uint64_t range = uint64_t(Engine::max() - Engine::min()) + 1u;
        constexpr uint64_t bucket = range >> 24;
        constexpr uint64_t limit = bucket << 24;
        uint64_t sample = 0;
        do {
            sample = uint64_t(g() - Engine::min());
        } while (sample >= limit);
        return float(sample / bucket) * (1.0f / 16777216.0f);
    }
};
}
""",
            cpu_src="""
out0_p[0] = jittor::minstd_float_draw_is_single_step<std::uniform_real_distribution<float>>() ? 1 : 0;
out0_p[1] = jittor::minstd_float_draw_is_single_step<P0952RejectionUniform>() ? 1 : 0;
""",
        ).numpy()
    assert int(probe[1]) == 0

    # Seed right at the preimage of minstd_rand0::max() (2147483646) so draw 0
    # hits the 1.0f rounding boundary while subsequent chunks exercise jump-ahead.
    def sample_from_max_preimage(parts):
        generator = torch.Generator().manual_seed(739806647)
        def take(count):
            return torch.rand(count, device="cpu", dtype=torch.float32, generator=generator).numpy().copy()
        values = np.concatenate([take(n) for n in parts])
        return values, take(29), generator.get_state().numpy().copy()

    serial = sample_from_max_preimage([65536] * 4 + [39])
    bulk = sample_from_max_preimage([4 * 65536 + 39])
    assert bulk[0][0] < 1.0 and bulk[0][0] == np.nextafter(np.float32(1.0), np.float32(0.0))
    for actual, expected in zip(bulk, serial):
        np.testing.assert_array_equal(actual, expected)

