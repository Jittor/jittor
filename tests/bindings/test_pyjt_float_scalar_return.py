"""Native float results pass through the actual generated CPython converter."""
import math
import struct

import pytest


@pytest.fixture(scope="module")
def scalar_return_probe():
    import jittor as jt
    import jittor_utils
    # Use the production generator, actual converter header and compiler.
    # No converter body, wrapper, Python float result or provider is substituted.
    return jittor_utils.compile_module(r'''
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
namespace jittor {
static_assert(sizeof(float32) == sizeof(std::uint32_t), "binary32 carrier required");
static_assert(std::numeric_limits<float32>::is_iec559, "IEEE binary32 required");
float32 scalar_float_from_bits(uint64 bits) {
    if (bits > 0xffffffffULL) throw std::overflow_error("not a binary32 bit pattern");
    std::uint32_t raw = static_cast<std::uint32_t>(bits);
    float32 value;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
}
// @pyjt(return_native_float)
float return_native_float(uint64 bits) { return scalar_float_from_bits(bits); }
// @pyjt(return_native_float32)
float32 return_native_float32(uint64 bits) { return scalar_float_from_bits(bits); }
// @pyjt(return_existing_double)
float64 return_existing_double() { return 1.0 / 3.0; }
}''', jt.compiler.cc_flags)


@pytest.mark.parametrize("name", ["return_native_float", "return_native_float32"])
@pytest.mark.parametrize("bits", [
    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x3f800001, 0xbeaaaaab,
    0x7f7fffff, 0xff7fffff, 0x00800000, 0x80800000, 0x00000001, 0x80000001,
    0x7f800000, 0xff800000, 0x7fc00001, 0xffc12345,
])
def test_generated_float_return_preserves_binary32_value(scalar_return_probe, name, bits):
    expected = struct.unpack("!f", struct.pack("!I", bits))[0]
    actual = getattr(scalar_return_probe, name)(bits)
    assert type(actual) is float
    if math.isnan(expected):
        # NaN payload/quieting is not a Python float API promise.
        assert math.isnan(actual)
    else:
        assert actual == expected
        if expected == 0.0:
            assert math.copysign(1.0, actual) == math.copysign(1.0, expected)


def test_existing_double_output_family_is_unchanged(scalar_return_probe):
    actual = scalar_return_probe.return_existing_double()
    assert type(actual) is float
    assert actual == 1.0 / 3.0
