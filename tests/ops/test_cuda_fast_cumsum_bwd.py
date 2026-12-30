"""CUDA FastScan cumsum adjoints, including lazy CUB registration."""

import numpy as np
import pytest

import jittor as jt
from jittor._runtime import forbid_backend_fallbacks
from _helpers import capability
from _helpers.child_process import run_python_child


@pytest.fixture(autouse=True)
def cuda():
    capability.require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, auto_flush_ops=0), forbid_backend_fallbacks():
        yield


def _scan_ops():
    return [node.split(",", 1)[1].split("->", 1)[0]
            for node in jt.dump_all_graphs().nodes_info if node.startswith("Op(")]


def _check_device(value, expected):
    value.sync()
    assert value.location() == "device"
    np.testing.assert_array_equal(value.float32().numpy(), expected)


def _suffix(seed, axis=-1):
    return np.flip(np.cumsum(np.flip(seed, axis), axis=axis, dtype=np.float64), axis)


def test_fresh_process_reverse_scan():
    # A previous CUDA test may already have imported the optional library.
    source = """
from unittest.mock import patch

import jittor as jt
import numpy as np
from jittor._runtime import backend_libraries, forbid_backend_fallbacks

with jt.flag_scope(use_cuda=1, auto_flush_ops=0), forbid_backend_fallbacks():
    x = jt.ones((8, 32)).start_grad()
    # Some builds register CUB during import. Check the lazy request too.
    lookup = backend_libraries.get_library_ops
    with patch.object(backend_libraries, "get_library_ops", wraps=lookup) as spy:
        with jt.no_grad():
            jt.cumsum(x, -1)
        jt.cumsum(x, 0)
        jt.cumsum(jt.ones((7, 32)), -1)
        jt.cumprod(x, -1)
        spy.assert_not_called()
        y = jt.cumsum(x, -1)
        jt.cumsum(x, -1)
        spy.assert_called_once_with("cub", load=True)
    dx = jt.grad((y * jt.ones_like(x)).sum(), x)
    ops = [n.split(",", 1)[1].split("->", 1)[0]
           for n in jt.dump_all_graphs().nodes_info if n.startswith("Op(")]
    assert ops.count("cub_cumsum") == 1 and "reindex" not in ops, ops
    dx.sync()
    assert dx.location() == "device"
    np.testing.assert_array_equal(dx.numpy(), np.tile(np.arange(32, 0, -1), (8, 1)))
"""
    child = run_python_child(["-c", source], timeout=300, merge_stderr=True)
    assert child.returncode == 0, child.stdout


@pytest.mark.parametrize("shape", [
    (8, 1), (8, 17), (8, 31), (8, 32), (8, 33), (8, 63), (64, 64),
    (8, 65), (8, 127), (128, 128), (4, 4, 64), (2, 4, 8, 96),
])
@pytest.mark.parametrize("negative", [True, False])
def test_last_axis(shape, negative):
    axis = -1 if negative else len(shape) - 1
    rng = np.random.default_rng(91)
    x = jt.ones(shape).start_grad()
    y = jt.cumsum(x, axis)
    # Dyadic values keep all intermediate sums exactly representable in FP32.
    seed = rng.integers(-32, 33, shape).astype(np.float32) / 16
    before = _scan_ops().count("cub_cumsum")
    dx = jt.grad((y * jt.array(seed)).sum(), x)
    assert _scan_ops().count("cub_cumsum") == before + 1
    _check_device(dx, _suffix(seed))
    _check_device(jt.grad(y.sum(), x), _suffix(np.ones(shape)))

    # On arbitrary floats the original warp scan is the bitwise oracle.
    seed = rng.standard_normal(shape).astype(np.float32)
    dx = jt.grad((y * jt.array(seed)).sum(), x)
    old = jt.cumsum(jt.array(seed[..., ::-1].copy()), axis)
    _check_device(dx, old.numpy()[..., ::-1])
    np.testing.assert_allclose(dx.numpy(), _suffix(seed), rtol=1e-5, atol=5e-6)


class _InjectSeed(jt.Function):
    """Deliver the exact view to backward without an intervening multiply."""

    def execute(self, y, seed):
        self.seed = seed
        return y.sum()

    def grad(self, _):
        return self.seed, None


@pytest.mark.parametrize("kind", ["transpose", "slice", "float16", "float64"])
def test_seed_storage_and_cast(kind):
    data = np.arange(16 * 32, dtype=np.float32).reshape(16, 32) % 13
    x = jt.ones(data.shape).start_grad()
    with jt.flag_scope(transpose_storage_view=1):
        if kind == "transpose":
            seed = jt.array(data.T.copy()).transpose(1, 0)
        elif kind == "slice":
            seed = jt.array(np.pad(data, ((0, 0), (1, 1))))[:, 1:-1]
        else:
            seed = jt.array(data, dtype=kind)
            assert str(seed.dtype) == kind
        seed.stop_grad().sync()
        if kind in ("transpose", "slice"):
            assert not seed._storage_is_contiguous()
        dx = jt.grad(_InjectSeed.apply(jt.cumsum(x, -1), seed), x)
        assert str(dx.dtype) == "float32"
        _check_device(dx, _suffix(data))


@pytest.mark.parametrize("shape", [(16, 32), (4, 4, 64)])
def test_third_derivative(shape):
    rng = np.random.default_rng(33)
    a, b, c = [rng.integers(-1, 2, shape).astype(np.float32) for _ in range(3)]
    x = jt.array(a)
    y = jt.cumsum(x, -1)
    square = y * y
    first = jt.grad((square * square).sum(), x, retain_graph=True)
    second = jt.grad((first * jt.array(b)).sum(), x, retain_graph=True)
    third = jt.grad((second * jt.array(c)).sum(), x)
    s, v, w = [np.cumsum(z, axis=-1) for z in (a, b, c)]
    _check_device(first, _suffix(4 * s**3))
    _check_device(second, _suffix(12 * s**2 * v))
    _check_device(third, _suffix(24 * s * v * w))


@pytest.mark.parametrize("shape, axis, dtype, prod", [
    ((7, 32), -1, "float32", False),
    ((32, 16), 0, "float32", False),
    ((8, 32), -1, "float16", False),
    ((8, 32), -1, "bfloat16", False),
    ((8, 32), -1, "float32", True),
    ((8, 129), -1, "float32", False),
    ((8, 32768), -1, "float32", False),
    ((1024,), -1, "float32", False),
])
def test_original_paths(shape, axis, dtype, prod):
    x = jt.ones(shape, dtype=dtype).start_grad()
    y = (jt.cumprod if prod else jt.cumsum)(x, axis)
    before = _scan_ops().count("cub_cumsum")
    dx = jt.grad(y.sum(), x)
    assert _scan_ops().count("cub_cumsum") == before
    assert str(dx.dtype) == dtype
    _check_device(dx, _suffix(np.ones(shape), axis))


def test_fresh_process_torch_mode_reverse_scan():
    # Torch-mode torch.float32 must still satisfy scan.py's float32 guard and
    # trigger lazy CUB registration on the first differentiable short-row scan.
    source = """
from unittest.mock import patch

import jittor as jt
import numpy as np
import torch
from jittor._runtime import backend_libraries, forbid_backend_fallbacks

with jt.flag_scope(use_cuda=1, auto_flush_ops=0), forbid_backend_fallbacks():
    x = torch.ones((8, 32), dtype=torch.float32, device="cuda", requires_grad=True)
    lookup = backend_libraries.get_library_ops
    with patch.object(backend_libraries, "get_library_ops", wraps=lookup) as spy:
        y = torch.cumsum(x, -1)
        spy.assert_called_once_with("cub", load=True)
    dx, = torch.autograd.grad(y.sum(), x)
    ops = [n.split(",", 1)[1].split("->", 1)[0]
           for n in jt.dump_all_graphs().nodes_info if n.startswith("Op(")]
    assert ops.count("cub_cumsum") == 1 and "reindex" not in ops, ops
    dx.sync()
    assert dx.location() == "device"
    np.testing.assert_array_equal(dx.cpu().numpy(), np.tile(np.arange(32, 0, -1), (8, 1)))
"""
    child = run_python_child(
        ["-c", source],
        env={"JITTOR_TORCH_SHIM": "1"},
        timeout=300,
        merge_stderr=True,
    )
    assert child.returncode == 0, child.stdout
