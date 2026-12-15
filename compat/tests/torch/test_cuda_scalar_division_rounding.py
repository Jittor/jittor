"""CUDA FP32 scalar-division rounding; fixed Native2.13/cu130 evidence."""
import numpy as np
import pytest
import torch

# Captured same-GPU public wave_len input and actual Native smooth output.
_WAVE_BITS = [1086918619, 1092058680, 1097091597, 1101791748, 1107401234, 1111706878, 1116940022, 1121828728, 1126634567, 1132185288, 1136505956, 1141829516, 1146578142, 1151486641, 1156878313, 1161315543, 1166726929, 1171339489, 1176347704, 1181584887, 1186135338, 1191632031, 1196112424, 1201217501, 1206304619, 1210965048, 1216544605, 1220896618, 1226095780, 1231037132, 1235804388, 1241414887]
_SMOOTH_BITS = [1138303492, 1133512857, 1128205491, 1123898964, 1118299136, 1113481304, 1108549349, 1103256739, 1098913002, 1093153342, 1088136296, 1083058854, 1077248482, 1071811394, 1065876315, 1058522362, 1049625668, 1033412960, 3179306187, 3189598774, 3193653482, 3196201920, 3197094699, 3197687148, 3198080298, 3198341194, 3198514324, 3198629213, 3198705454, 3198756047, 3198789621, 3198811901]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp32_scalar_division_reproduces_native_captured_smooth():
    wave = torch.tensor(np.array(_WAVE_BITS, dtype=np.uint32).view(np.float32),
                        device="cuda", dtype=torch.float32)
    before = wave.detach().cpu().numpy().copy()
    actual = (8192 / wave - 1) / 3
    np.testing.assert_array_equal(actual.detach().cpu().numpy().view(np.uint32),
                                  np.array(_SMOOTH_BITS, dtype=np.uint32))
    np.testing.assert_array_equal(wave.detach().cpu().numpy(), before)
    assert actual.data_ptr() != wave.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp32_right_scalar_division_public_spellings():
    source = np.array([0.12345679, 1.2345679, 3.25, -0.12345679], dtype=np.float32)
    x = torch.tensor(source, device="cuda", dtype=torch.float32)
    expected = source * np.float32(1.0 / 3.0)
    for denominator in (3, 3.0):
        for result in (x / denominator, x.div(denominator), x.divide(denominator),
                       x.true_divide(denominator), torch.div(x, denominator),
                       torch.divide(x, denominator), torch.true_divide(x, denominator)):
            assert result.dtype == torch.float32 and result.device == x.device
            np.testing.assert_array_equal(result.detach().cpu().numpy().view(np.uint32),
                                          expected.view(np.uint32))


def test_cpu_fp32_scalar_division_keeps_direct_division():
    source = np.array([0.12345679, 1.2345679, 3.25], dtype=np.float32)
    x = torch.tensor(source, device="cpu", dtype=torch.float32)
    for denominator in (3, 3.0):
        np.testing.assert_array_equal((x / denominator).numpy().view(np.uint32),
                                      (source / np.float32(3)).view(np.uint32))
