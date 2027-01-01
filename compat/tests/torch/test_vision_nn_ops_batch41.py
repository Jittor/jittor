"""Regression coverage for issue batch 41 vision and nn contracts."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def _raises(exc, fn):
    with pytest.raises(exc):
        fn()


def test_shuffle_factor_types_and_module_contracts():
    c4 = torch.arange(1, 33, dtype=torch.float32).reshape(1, 8, 2, 2)
    u4 = torch.arange(1, 33, dtype=torch.float32).reshape(1, 2, 4, 4)
    _raises(TypeError, lambda: F.pixel_shuffle(c4, 2.5))
    _raises(TypeError, lambda: F.pixel_shuffle(c4, True))
    _raises(TypeError, lambda: F.pixel_unshuffle(u4, 2.5))
    _raises(TypeError, lambda: F.channel_shuffle(c4, 2.5))
    unshuffle = nn.PixelUnshuffle(downscale_factor=2)
    assert unshuffle.downscale_factor == 2
    assert tuple(unshuffle(u4).shape) == (1, 8, 2, 2)
    assert nn.PixelShuffle(0).upscale_factor == 0
    _raises(RuntimeError, lambda: nn.PixelShuffle(0)(c4))
    _raises(TypeError, lambda: nn.PixelShuffle(2.5)(c4))


def test_fold_unfold_contracts():
    x = torch.arange(1, 41, dtype=torch.float32).reshape(1, 2, 4, 5)
    u = F.unfold(x, kernel_size=2, stride=2)
    assert tuple(u.shape) == (1, 8, 4)
    _raises(RuntimeError, lambda: F.fold(torch.zeros(1, 8, 3), (4, 5), 2, stride=2))
    _raises(RuntimeError, lambda: F.fold(torch.zeros(1, 8, 5), (4, 5), 2, stride=2))
    _raises(RuntimeError, lambda: F.fold(torch.zeros(1, 6, 4), (4, 5), 2, stride=2))
    _raises(RuntimeError, lambda: F.fold(u, (1, 1), 2, stride=2))
    _raises(RuntimeError, lambda: F.unfold(torch.zeros(1, 1, 2, 2), 3))
    _raises(RuntimeError, lambda: F.unfold(torch.zeros(1, 1, 2, 2), 4))


def test_interpolate_size_scale_factor_and_trilinear_zero():
    x = torch.arange(1, 25, dtype=torch.float32).reshape(1, 1, 4, 6)
    _raises(ValueError, lambda: F.interpolate(x, size=(8, 12), scale_factor=(2, 3)))
    x2 = torch.arange(25, dtype=torch.float32).reshape(1, 1, 5, 5)
    expected = torch.tensor([-0.18637285, 0.6534569, 1.569521, 2.487065], dtype=torch.float32)
    actual = F.interpolate(x2, scale_factor=1.1, mode="bicubic").flatten()[:4]
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    x3 = torch.arange(125, dtype=torch.float32).reshape(1, 1, 5, 5, 5)
    actual = F.interpolate(x3, scale_factor=(1.1, 2.0, 2.0), mode="trilinear")[0, 0, 1, 0, :4]
    torch.testing.assert_close(actual, torch.tensor([25.0, 25.25, 25.75, 26.25]))
    _raises(RuntimeError, lambda: F.interpolate(x3, size=(0, 2, 2), mode="trilinear"))
    _raises(RuntimeError, lambda: F.interpolate(x3, scale_factor=0.1, mode="trilinear"))


def test_grid_sample_bicubic_and_nonfinite_coordinates():
    x = torch.arange(1, 25, dtype=torch.float32).reshape(1, 2, 3, 4)
    grid = torch.tensor([-0.75, -0.4, 0.3, 0.9, 0.0, 1.0, -1.0, 0.0]).reshape(1, 2, 2, 2)
    expected = torch.tensor([2.372, 7.93357, 5.625, 2.40625, 15.668, 15.99236], dtype=torch.float32)
    out = F.grid_sample(x, grid, mode="bicubic", padding_mode="zeros")
    torch.testing.assert_close(out.flatten()[:6], expected, rtol=2e-4, atol=2e-4)
    grid_nan = torch.tensor([float("nan"), 0.0, 0.0, float("inf"), -0.5, 0.5, 0.0, 1.0]).reshape(1, 2, 2, 2)
    border = F.grid_sample(x, grid_nan, mode="bilinear", padding_mode="border").flatten()
    reflection = F.grid_sample(x, grid_nan, mode="nearest", padding_mode="reflection").flatten()
    torch.testing.assert_close(border, torch.tensor([5, 10.5, 8.5, 10.5, 17, 22.5, 20.5, 22.5]))
    torch.testing.assert_close(reflection, torch.tensor([5, 3, 9, 11, 17, 15, 21, 23], dtype=torch.float32))


def test_unpool_scatter_and_invalid_parameters():
    values = torch.tensor([[[[5.0, 7.0], [8.0, 6.0]]]])
    indices = torch.tensor([[[[1, 3], [6, 4]]]])
    out = F.max_unpool2d(values, indices, 2, stride=2)
    expected = torch.tensor([[[[0, 5, 0, 7], [6, 0, 8, 0], [0, 0, 0, 0], [0, 0, 0, 0]]]], dtype=torch.float32)
    torch.testing.assert_close(out, expected)
    _raises(RuntimeError, lambda: F.max_unpool2d(values, indices.to(torch.float32), 2, stride=2))
    _raises(RuntimeError, lambda: F.max_unpool2d(values, torch.tensor([[[[-1, 3], [6, 4]]]]), 2, stride=2))
    assert tuple(F.max_unpool2d(values, indices, 2, stride=2, output_size=(6, 6)).shape) == (1, 1, 6, 6)
    assert nn.MaxUnpool2d(2, padding=1) is not None


def test_pad_and_adaptive_zero_contracts():
    p2 = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
    _raises(RuntimeError, lambda: F.pad(p2, (4, 1), mode="reflect"))
    _raises(RuntimeError, lambda: F.pad(torch.arange(1, 7.).reshape(2, 3), (4, 0), mode="circular"))
    _raises(NotImplementedError, lambda: F.pad(torch.arange(16.).reshape(1, 1, 4, 4), (1, 1), mode="reflect"))
    assert tuple(F.adaptive_avg_pool2d(torch.arange(4.).reshape(1, 1, 2, 2), (0, 2)).shape) == (1, 1, 0, 2)
    assert tuple(F.adaptive_avg_pool1d(torch.arange(4.).reshape(1, 1, 4), 0).shape) == (1, 1, 0)
    assert tuple(F.adaptive_max_pool2d(torch.arange(4.).reshape(1, 1, 2, 2), (0, 2), return_indices=True)[0].shape) == (1, 1, 0, 2)
    assert tuple(nn.ZeroPad2d(-1)(torch.arange(1, 17.).reshape(1, 1, 4, 4)).shape) == (1, 1, 2, 2)
    assert tuple(nn.ConstantPad1d(-1, 0.0)(torch.arange(1, 9.).reshape(2, 4)).shape) == (2, 2)


def test_conv_loss_embedding_and_norm_validation():
    x = torch.tensor([[[1., 2., 3., 4.]]])
    w = torch.tensor([[[1., 1.]]])
    _raises(RuntimeError, lambda: F.conv1d(x, w, torch.tensor([0.5, 1.5])))
    _raises(RuntimeError, lambda: F.conv1d(x.double(), w))
    _raises(RuntimeError, lambda: F.conv_transpose1d(x, w, stride=2, output_padding=-1))
    _raises(RuntimeError, lambda: F.conv_transpose1d(x, w, dilation=0))
    _raises(RuntimeError, lambda: F.binary_cross_entropy(torch.tensor([1.5, -0.2]), torch.tensor([1., 0.])))
    _raises(RuntimeError, lambda: F.binary_cross_entropy(torch.tensor([0.3, 0.7]), torch.tensor([1, 0], dtype=torch.int64)))
    _raises(RuntimeError, lambda: F.cross_entropy(torch.zeros(2, 3), torch.tensor([0, 2], dtype=torch.int32)))
    _raises(RuntimeError, lambda: F.cross_entropy(torch.zeros(2, 3), torch.tensor([0, 2]), label_smoothing=1.5))
    _raises(ValueError, lambda: F.gaussian_nll_loss(torch.tensor([0., 1.]), torch.tensor([0., 1.]), torch.tensor([-1., 1.])))
    _raises(ValueError, lambda: F.triplet_margin_loss(torch.ones(1, 2), torch.zeros(1, 2), torch.ones(1, 2), margin=0.0))
    ew = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    _raises(AssertionError, lambda: F.embedding(torch.tensor([0, 1]), ew, padding_idx=5))
    _raises(RuntimeError, lambda: F.embedding(torch.tensor([0., 2.]), ew))
    _raises(RuntimeError, lambda: F.one_hot(torch.tensor([0, 2], dtype=torch.int32), num_classes=3))
    _raises(RuntimeError, lambda: F.one_hot(torch.tensor([], dtype=torch.int64), num_classes=0))
    _raises(ValueError, lambda: nn.GroupNorm(2, 3))
    _raises(RuntimeError, lambda: F.normalize(torch.tensor([[1, 2], [3, 4]], dtype=torch.int64), dim=1))
    _raises(TypeError, lambda: F.rms_norm(torch.ones(2, 3), 3))
    _raises(ValueError, lambda: F.batch_norm(torch.ones(1, 1, 1, 1), None, None, training=True))


def test_pool_dtype_dilation_and_padding_modules():
    p2 = torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)
    values, indices = F.max_pool2d(p2.half(), 2, stride=2, return_indices=True)
    assert values.dtype == torch.float16 and indices.dtype == torch.int64
    torch.testing.assert_close(values.float(), torch.tensor([[[[6, 8], [14, 16]]]], dtype=torch.float32))
    assert F.max_pool2d(p2, 2, dilation=2).item() == 11.0
    assert F.max_pool3d(torch.arange(1, 28.).reshape(1, 1, 3, 3, 3), 2, dilation=2).item() == 27.0
    assert tuple(nn.ConstantPad2d((-1, 0, 0, 0), 0.0)(p2).shape) == (1, 1, 4, 3)


def test_shape_return_types_and_bounds():
    a = torch.tensor([[1., 2.], [3., 4.]])
    _raises(RuntimeError, lambda: torch.split(a, [-1, 3], dim=1))
    _raises(IndexError, lambda: a.movedim(2, 0))
    _raises(RuntimeError, lambda: torch.empty(0, dtype=torch.float32).reshape(0, -1))
    assert isinstance(torch.chunk(torch.empty(0, 2), 2), tuple)
    assert isinstance(torch.tensor_split(a, [-1, 1]), tuple)
    assert isinstance(torch.tensor_split(a, []), tuple)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA oracle parity requires a GPU")
def test_cuda_empty_batch_convolution_contracts():
    x3 = torch.empty(0, 1, 2, 2, 2, device="cuda")
    w3 = torch.ones(1, 1, 1, 1, 1, device="cuda")
    assert tuple(F.conv3d(x3, w3).shape) == (0, 1, 2, 2, 2)
    x1 = torch.empty(0, 1, 4, device="cuda")
    wt1 = torch.ones(1, 1, 2, device="cuda")
    assert tuple(F.conv_transpose1d(x1, wt1).shape) == (0, 1, 5)
    x2 = torch.empty(0, 1, 2, 2, device="cuda")
    wt2 = torch.ones(1, 1, 2, 2, device="cuda")
    assert tuple(F.conv_transpose2d(x2, wt2).shape) == (0, 1, 3, 3)


def test_dilated_pooling_1d_2d_3d_indices_and_ceil():
    x1 = torch.arange(1., 5.).reshape(1, 1, 4)
    v1, i1 = F.max_pool1d(x1, 2, dilation=2, return_indices=True, ceil_mode=True)
    torch.testing.assert_close(v1, torch.tensor([[[3., 3.]]]))
    torch.testing.assert_close(i1, torch.tensor([[[2, 2]]]))
    x2 = torch.arange(1., 17.).reshape(1, 1, 4, 4)
    v2, i2 = F.max_pool2d(x2, 2, dilation=2, return_indices=True, ceil_mode=True)
    torch.testing.assert_close(v2, torch.full((1, 1, 2, 2), 11.))
    assert i2.dtype == torch.int64
    x3 = torch.arange(1., 28.).reshape(1, 1, 3, 3, 3)
    v3, i3 = F.max_pool3d(x3, 2, dilation=2, return_indices=True, ceil_mode=True)
    assert v3.item() == 27.0 and i3.dtype == torch.int64
    assert nn.MaxPool1d(2, dilation=2, ceil_mode=True)(x1).flatten()[0].item() == 3.0
    x1_unbatched = torch.arange(1., 5.).reshape(1, 4)
    vu, iu = F.max_pool1d(x1_unbatched, 2, dilation=2, return_indices=True, ceil_mode=True)
    torch.testing.assert_close(vu, torch.tensor([[3., 3.]]))
    torch.testing.assert_close(iu, torch.tensor([[2, 2]]))


def test_unpool_padding_shared_validation_and_bounds():
    values = torch.tensor([[[[5., 7.], [8., 6.]]]])
    indices = torch.tensor([[[[1, 3], [6, 4]]]])
    assert tuple(F.max_unpool2d(values, indices, 2, stride=2, output_size=(5, 5)).shape) == (1, 1, 5, 5)
    _raises(ValueError, lambda: F.max_unpool2d(values, indices, 2, stride=2, output_size=(1, 1)))
    _raises(RuntimeError, lambda: nn.MaxUnpool2d(2, padding=1)(values, indices))
    _raises((ValueError, RuntimeError), lambda: nn.MaxUnpool2d(2)(values, indices, output_size=(1, 1)))
    _raises(RuntimeError, lambda: nn.MaxUnpool2d(2)(values, indices.float()))


def test_adaptive_zero_output_keeps_gradient_edge():
    x = torch.ones(1, 1, 2, 2, requires_grad=True)
    y = F.adaptive_avg_pool2d(x, (0, 2))
    assert y.requires_grad
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    x1 = torch.ones(1, 1, 4, requires_grad=True)
    y1 = F.adaptive_avg_pool1d(x1, 0)
    assert y1.requires_grad
    y1.sum().backward()
    torch.testing.assert_close(x1.grad, torch.zeros_like(x1))
