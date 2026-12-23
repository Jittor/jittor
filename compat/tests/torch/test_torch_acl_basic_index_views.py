"""Public Torch layout for basic indexing with gradient recording enabled."""

import jittor as jt
import pytest
import torch

from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


# Independent Native Torch/Ascend bytes for the fixed 4-by-7 inputs (job 14851).
_NATIVE_LOGICAL_HEX = {'bfloat16': {'dense': '0080c0bfb0bfa0bf90bf80bf60bf40bf20bf00bfc0be80be00be0000003e803ec03e003f203f403f603f803f903fa03fb03fc03fd03fe03f',
              'nonzero_offset': '40bf20bf00bfc0be80be00be0000003e803ec03e003f203f403f603f',
              'strided_offset': '20bf803e903fc0be003fb03f00be403fd03f',
              'scalar_offset': '00bf'},
 'uint8': {'dense': '001d3a577491ae4764819ebbd8f58eabc8e5021f3cd5f20f2c496683',
           'nonzero_offset': '4764819ebbd8f58eabc8e5021f3c',
           'strided_offset': '64abf29ee52cd81f66',
           'scalar_offset': '81'},
 'float32': {'dense': '000000800000c0bf0000b0bf0000a0bf000090bf000080bf000060bf000040bf000020bf000000bf0000c0be000080be000000be000000000000003e0000803e0000c03e0000003f0000203f0000403f0000603f0000803f0000903f0000a03f0000b03f0000c03f0000d03f0000e03f',
             'nonzero_offset': '000040bf000020bf000000bf0000c0be000080be000000be000000000000003e0000803e0000c03e0000003f0000203f0000403f0000603f',
             'strided_offset': '000020bf0000803e0000903f0000c0be0000003f0000b03f000000be0000403f0000d03f',
             'scalar_offset': '000000bf'}}


@pytest.mark.parametrize("device", ("cpu", "npu:0"), ids=("cpu", "acl"))
@pytest.mark.parametrize("dtype_name", ("bfloat16", "uint8", "float32"))
def test_nontrainable_basic_indexes_preserve_storage_with_grad_recording(device, dtype_name):
    acl = device == "npu:0"
    if acl and not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    if acl and dtype_name == "bfloat16":
        from jittor.backends.acl.kernels._soc import supports_bfloat16
        if not supports_bfloat16():
            pytest.skip("This Ascend SoC has no BF16 kernels")

    dtype = getattr(torch, dtype_name)
    if dtype_name == "uint8":
        rows = [[(row * 71 + column * 29) % 256 for column in range(7)] for row in range(4)]
    else:
        flat = [-0.0] + [(i - 13) / 8 for i in range(1, 28)]
        rows = [flat[pos:pos + 7] for pos in range(0, 28, 7)]

    with jt.runtime.scope(use_cuda=int(acl), backend_fallback="error"), torch.enable_grad(), forbid_backend_fallbacks():
        assert torch.is_grad_enabled() and not jt.flags.no_grad
        fallback_before = jt.core.backend_fallback_count()
        source = torch.tensor(rows, dtype=dtype, device=device)
        assert source.requires_grad is False
        source.sync()
        base_ptr = source.data_ptr()
        assert base_ptr
        scalar = source[1, 2]
        cases = (
            ("dense", source, (4, 7), (7, 1), 0, True),
            ("nonzero_offset", source[1:3, :], (2, 7), (7, 1), 7, True),
            ("strided_offset", source[1:, 1::2].transpose(0, 1), (3, 3), (2, 7), 8, False),
            ("scalar_offset", scalar, (), (), 9, True),
        )
        for label, value, shape, strides, offset, contiguous in cases:
            assert value.dtype == dtype and str(value.device) == device
            assert (tuple(value.shape), tuple(value.stride())) == (shape, strides), label
            assert (value.storage_offset(), value.is_contiguous()) == (offset, contiguous), label
            assert value.requires_grad is False
            value.sync()
            pointer = base_ptr + offset * source.element_size()
            assert value.data_ptr() == pointer, label
            assert value.location() == ("device" if acl else "cpu")
            assert jt.core.dispatch_context([value])[0] == ("acl" if acl else "cpu")
            logical = bytes(value.contiguous().reshape(-1).view(torch.uint8).cpu().tolist())
            assert logical == bytes.fromhex(_NATIVE_LOGICAL_HEX[dtype_name][label]), label
            assert value.data_ptr() == pointer, label
            assert (tuple(value.shape), tuple(value.stride())) == (shape, strides), label
            assert (value.storage_offset(), value.is_contiguous()) == (offset, contiguous), label

        # A materialized scalar view must see a later write through its base.
        source.copy_(torch.zeros_like(source))
        source.sync()
        assert source.data_ptr() == base_ptr
        assert scalar.data_ptr() == base_ptr + 9 * source.element_size()
        assert scalar.item() == 0
        assert jt.core.backend_fallback_count() == fallback_before
