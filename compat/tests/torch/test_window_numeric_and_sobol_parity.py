"""Regression tests for Hann/Kaiser in-dtype window parity and SobolEngine contract & Joe-Kuo D(6) dims."""
import math
import pytest
import torch
from torch.quasirandom import SobolEngine

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_hann_and_kaiser_window_in_dtype_numeric_and_overflow_parity(device):
    h16 = torch.hann_window(7, periodic=False, dtype=torch.float16, device=device)
    assert h16.dtype == torch.float16 and h16.device.type == device
    assert h16.cpu().tolist() == [0.0, 0.249755859375, 0.75, 1.0, 0.75048828125, 0.250732421875, 0.0]

    hbf16 = torch.hann_window(7, periodic=False, dtype=torch.bfloat16, device=device)
    assert hbf16.dtype == torch.bfloat16
    assert [float(x) for x in hbf16.cpu().tolist()] == [0.0, 0.25, 0.75, 1.0, 0.75, 0.244140625, 0.0]

    h64 = torch.hann_window(7, periodic=False, dtype=torch.float64, device=device)
    assert h64.cpu().tolist() == [
        0.0, 0.24999999999999994, 0.7499999999999999, 1.0,
        0.7500000000000002, 0.25000000000000033, 0.0,
    ]

    h10 = torch.hann_window(10, periodic=True, dtype=torch.float32, device=device).cpu().tolist()
    assert h10[0] == 0.0 and h10[5] == 1.0
    assert h10[1] == 0.09549149870872498 and h10[2] == 0.34549152851104736

    k7 = torch.kaiser_window(7, periodic=True, beta=12.0, dtype=torch.float32, device=device).cpu().tolist()
    assert k7 == [
        5.2773437346331775e-05, 0.03276829048991203, 0.3308985233306885,
        0.8888683915138245, 0.8888683915138245, 0.3308985233306885, 0.03276829048991203,
    ]

    k10 = torch.kaiser_window(10, periodic=True, beta=12.0, dtype=torch.float32, device=device).cpu().tolist()
    assert k10[4] == 0.7929394245147705 and k10[5] == 1.0

    k64 = torch.kaiser_window(8, periodic=True, beta=12.0, dtype=torch.float64, device=device).cpu().tolist()
    assert k64 == [
        5.2773441320097665e-05, 0.021278376581138677, 0.2156727447589671,
        0.6945160085071692, 1.0, 0.6945160085071692, 0.2156727447589671, 0.021278376581138677,
    ]

    k_ovf = torch.kaiser_window(3, periodic=True, beta=700.0, dtype=torch.float32, device=device).cpu().tolist()
    assert k_ovf[0] == 0.0 and math.isnan(k_ovf[1]) and math.isnan(k_ovf[2])


def test_sobol_engine_repr_attributes_dtype_seed_and_arg_contract():
    assert repr(SobolEngine(2)) == "SobolEngine(dimension=2)"
    assert repr(SobolEngine(2, True)) == "SobolEngine(dimension=2, scramble=True)"
    assert repr(SobolEngine(2, False, 42)) == "SobolEngine(dimension=2, seed=42)"
    assert repr(SobolEngine(2, True, 42)) == "SobolEngine(dimension=2, scramble=True, seed=42)"

    assert SobolEngine(2, "yes").scramble == "yes"
    assert SobolEngine(2, 0).scramble == 0
    assert SobolEngine(2, None).scramble is None

    for bad_dt in (torch.float16, torch.bfloat16, torch.int64, torch.int32, torch.bool, torch.complex64):
        with pytest.raises(NotImplementedError):
            SobolEngine(2).draw(2, dtype=bad_dt)

    for bad_n in (2.5, 2.0, "2"):
        eng = SobolEngine(2)
        with pytest.raises(TypeError):
            eng.draw(bad_n)
        assert eng.num_generated == 0

    for bad_m in (2.5, "2"):
        eng = SobolEngine(2)
        with pytest.raises(TypeError):
            eng.draw_base2(bad_m)
        assert eng.num_generated == 0

    eng_ff = SobolEngine(2)
    with pytest.raises(TypeError):
        eng_ff.fast_forward(2.5)
    assert eng_ff.num_generated == 0

    for bad_dim in (True, 2.0, "2"):
        with pytest.raises(TypeError):
            SobolEngine(bad_dim)
    with pytest.raises(ValueError):
        SobolEngine(0)

    assert repr(SobolEngine(2, True, -1)) == "SobolEngine(dimension=2, scramble=True, seed=-1)"
    for bad_seed in (1.5, "42", True):
        with pytest.raises(RuntimeError):
            SobolEngine(2, True, bad_seed)
    with pytest.raises(ValueError):
        SobolEngine(2, True, 2 ** 64)

    assert SobolEngine(2, True, 0).draw(4).tolist() == SobolEngine(2, True, 2 ** 32).draw(4).tolist()
    assert SobolEngine(2, True, -1).draw(4).tolist() == SobolEngine(2, True, 2 ** 63 - 1).draw(4).tolist()


def test_sobol_engine_joe_kuo_d6_high_dimensions_above_40():
    assert SobolEngine(41).draw(4)[:, 40].tolist() == [0.0, 0.5, 0.25, 0.75]
    assert SobolEngine(42).draw(4)[:, 40:42].tolist() == [
        [0.0, 0.0], [0.5, 0.5], [0.25, 0.75], [0.75, 0.25],
    ]
    d50 = SobolEngine(50).draw(8)
    assert d50[2, 40:50].tolist() == [0.25, 0.75, 0.25, 0.25, 0.75, 0.25, 0.25, 0.25, 0.75, 0.75]
    assert d50[5, 40:50].tolist() == [0.375, 0.125, 0.625, 0.375, 0.375, 0.625, 0.125, 0.625, 0.625, 0.875]

    pts50 = SobolEngine(50).draw(256)
    assert not bool((pts50[:, 40:50] == pts50[:, 40:41]).all())

    d100 = SobolEngine(100).draw(8)
    assert d100[2, 40:43].tolist() == [0.25, 0.75, 0.25]
    assert d100[5, 40:45].tolist() == [0.375, 0.125, 0.625, 0.375, 0.375]

    dmax = SobolEngine(21201).draw(4)
    assert tuple(dmax.shape) == (4, 21201)
    assert not bool((dmax[2, 21190:21201] == dmax[2, 21190]).all())
