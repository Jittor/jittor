"""Torch shape, selection and fill contracts on CPU and CUDA."""
import pytest
import torch


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def check(tensor, device, dtype, values):
    assert tensor.device.type == device
    assert tensor.dtype == dtype
    assert tensor.detach().cpu().tolist() == values


def test_roll_dims(device):
    x = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4)
    for dim in (2, -3):
        with pytest.raises(IndexError, match=f"Dimension out of range.*got {dim}"):
            torch.roll(x, 1, dims=dim)
    with pytest.raises(RuntimeError, match="shifts and dimensions must align.*shifts: 1, dims:2"):
        torch.roll(x, 1, dims=(0, 1))
    with pytest.raises(RuntimeError, match="shifts and dimensions must align"):
        torch.roll(x, (1, 2))
    with pytest.raises(RuntimeError, match="shifts.*required"):
        torch.roll(x, (), ())
    with pytest.raises(IndexError, match="Dimension out of range"):
        x.roll((1, 2), (0, 2))
    scalar = torch.tensor(5.0, device=device)
    with pytest.raises(IndexError, match="Dimension specified as 0 but tensor has no dimensions"):
        torch.roll(scalar, 1, dims=0)
    check(torch.roll(scalar, 1), device, torch.float32, 5.0)
    check(torch.roll(x, (1, 1), dims=(-1, 1)), device, torch.float32,
          [[2, 3, 0, 1], [6, 7, 4, 5], [10, 11, 8, 9]])


def test_flip_dims(device):
    x = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4)
    with pytest.raises(TypeError, match="tuple of ints"):
        torch.flip(x, 0)
    for dims in ((0, 0), (0, -2)):
        with pytest.raises(RuntimeError, match="dim 0 appears multiple times"):
            torch.flip(x, dims)
    for dims in ((2,), (-3,), (0, 2)):
        with pytest.raises(IndexError, match="Dimension out of range"):
            x.flip(dims)
    scalar = torch.tensor(5.0, device=device)
    for dims in ((), (0,), [-1]):
        check(torch.flip(scalar, dims), device, torch.float32, 5.0)
    check(torch.flip(x, dims=[-1]), device, torch.float32,
          [[3, 2, 1, 0], [7, 6, 5, 4], [11, 10, 9, 8]])


def test_meshgrid(device):
    a = torch.tensor([1.0, 2.0], device=device)
    b = torch.tensor([3.0, 4.0], device=device)
    with pytest.raises(RuntimeError, match="indexing must be one of.*bad"):
        torch.meshgrid(a, b, indexing="bad")
    with pytest.raises(RuntimeError, match="non-empty TensorList"):
        torch.meshgrid()
    with pytest.raises(RuntimeError, match="non-empty TensorList"):
        torch.meshgrid([])
    for grids, expected in (
        (torch.meshgrid(a), ([1, 2],)),
        (torch.meshgrid(a, b, indexing="ij"), ([[1, 1], [2, 2]], [[3, 4], [3, 4]])),
        (torch.meshgrid([a, b], indexing="xy"), ([[1, 2], [1, 2]], [[3, 3], [4, 4]])),
    ):
        assert isinstance(grids, tuple) and len(grids) == len(expected)
        for grid, values in zip(grids, expected):
            check(grid, device, torch.float32, values)


def test_where_out(device):
    cond = torch.tensor([[True, False], [False, True]], device=device)
    a = torch.tensor([[1., 2.], [3., 4.]], device=device)
    b = torch.tensor([[10., 20.], [30., 40.]], device=device)
    out = torch.full((2, 2), -7., device=device)
    assert torch.where(cond, a, b, out=out) is out
    check(out, device, torch.float32, [[1, 20], [30, 4]])
    with pytest.raises(RuntimeError):
        torch.where(cond, a, b, out=out.double())
    with pytest.raises(TypeError):
        torch.where(cond, out=out)
    with pytest.raises(TypeError):
        torch.where(cond, a, 0, out=out)
    with pytest.raises(RuntimeError):
        torch.where(cond, a.requires_grad_(), b, out=out)


def test_nonzero_out(device):
    x = torch.tensor([[0., 1., 0.], [2., 0., 3.]], device=device)
    out = torch.full((2, 2), -9, dtype=torch.int64, device=device)
    assert torch.nonzero(x, out=out) is out
    check(out, device, torch.int64, [[0, 1], [1, 0], [1, 2]])
    assert torch.nonzero(torch.zeros_like(x), out=out) is out
    assert tuple(out.shape) == (0, 2)
    check(out, device, torch.int64, [])
    with pytest.raises(RuntimeError):
        torch.nonzero(x, out=out.int())
    with pytest.raises(RuntimeError):
        torch.nonzero(x, as_tuple=True, out=out)
    with torch.no_grad():
        mask = torch.tensor([False, True, False, True], device=device)
        assert torch.nonzero(mask, out=out) is out
        check(out, device, torch.int64, [[1], [3]])
        if device == "cuda":
            with pytest.raises(TypeError):
                mask.numpy()


def test_tril_and_take_out(device):
    x = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4)
    out = torch.full((3, 4), -7., device=device)
    assert torch.tril(x, out=out) is out
    check(out, device, torch.float32, [[0, 0, 0, 0], [4, 5, 0, 0], [8, 9, 10, 0]])
    assert torch.triu(x, diagonal=1, out=out) is out
    check(out, device, torch.float32, [[0, 1, 2, 3], [0, 0, 6, 7], [0, 0, 0, 11]])
    with pytest.raises(RuntimeError):
        torch.tril(x, out=out.double())
    source = torch.arange(12, device=device)
    index = torch.tensor([0, 5], device=device)
    out = torch.full((2,), -7, dtype=torch.int64, device=device)
    assert torch.take(source, index, out=out) is out
    check(out, device, torch.int64, [0, 5])
    with pytest.raises(RuntimeError):
        torch.take(source, index, out=out.int())


def test_kthvalue_out(device):
    x = torch.tensor([[1., 3., 2.]], device=device)
    values = torch.full((1,), -7., device=device)
    indices = torch.full((1,), -9, dtype=torch.int64, device=device)
    result = torch.kthvalue(x, 2, out=(values, indices))
    assert isinstance(result, torch.return_types.kthvalue_out)
    assert result.values is values and result.indices is indices
    check(values, device, torch.float32, [2])
    check(indices, device, torch.int64, [2])
    with pytest.raises(TypeError):
        torch.kthvalue(x, 2, out=(values, None))
    with pytest.raises(TypeError):
        torch.kthvalue(x, 2, out=(values,))
    with pytest.raises(RuntimeError):
        torch.kthvalue(x, 2, out=(values, indices.int()))
    if device == "cuda":
        with pytest.raises(RuntimeError):
            torch.kthvalue(x, 2, out=(values, indices.cpu()))


def test_where_promotion(device):
    cond = torch.tensor([[True, False], [False, True]], device=device)
    i = torch.tensor([1, 2], dtype=torch.int64, device=device)
    f = torch.tensor([3., 4.], dtype=torch.float32, device=device)
    expected = [[1, 4], [3, 2]]
    for a, b, dtype, values in (
        (i, f, torch.float32, expected),
        (i.int(), f, torch.float32, expected),
        (i.to(torch.int8), f, torch.float32, expected),
        (i.bool(), f, torch.float32, [[1, 4], [3, 1]]),
        (i, f.half(), torch.float16, expected),
        (i, f.double(), torch.float64, expected),
        (f, f.double(), torch.float64, [[3, 4], [3, 4]]),
        (i, 3., torch.float32, [[1, 3], [3, 2]]),
        (f, 2, torch.float32, [[3, 2], [2, 4]]),
        (f.half(), torch.tensor(2., device=device), torch.float16, [[3, 2], [2, 4]]),
    ):
        check(torch.where(cond, a, b), device, dtype, values)
    f.requires_grad_()
    torch.where(cond, i, f).sum().backward()
    check(f.grad, device, torch.float32, [1, 1])


@pytest.mark.parametrize("dtype,name", [
    (torch.int64, "Long"), (torch.int32, "Int"), (torch.float32, "Float"),
])
def test_where_condition(device, dtype, name):
    cond = torch.tensor([1, 0], dtype=dtype, device=device)
    i = torch.tensor([1, 2], device=device)
    f = torch.tensor([3., 4.], device=device)
    with pytest.raises(RuntimeError, match=f"where expected condition to be a boolean tensor.*dtype {name}"):
        torch.where(cond, i[:1], f[:1])


def test_masked_fill_dtype(device):
    x = torch.arange(6, device=device).reshape(2, 3)
    mask = torch.tensor([[True, False, True], [False, True, False]], device=device)
    rows = torch.tensor([[True], [False]], device=device)
    expected = [[1, 1, 1], [3, 1, 5]]
    check(x.masked_fill(mask, 1.5), device, torch.int64, expected)
    check(x.masked_fill(mask, -1.5), device, torch.int64, [[-1, 1, -1], [3, -1, 5]])
    check(torch.masked_fill(x, mask, 1.5), device, torch.int64, expected)
    check(x.masked_fill(rows, 1.5), device, torch.int64, [[1, 1, 1], [3, 4, 5]])
    check(x.int().masked_fill(mask, 1.5), device, torch.int32, expected)
    check(x.masked_fill(mask, torch.tensor(1.5, device=device)), device, torch.int64, expected)
    floating = x.float().masked_fill(mask, 1.5)
    assert not floating.requires_grad
    check(floating, device, torch.float32, [[1.5, 1, 1.5], [3, 1.5, 5]])
    check(x, device, torch.int64, [[0, 1, 2], [3, 4, 5]])
    target = x.clone()
    assert target.masked_fill_(mask, 1.5) is target
    check(target, device, torch.int64, expected)
    assert target.masked_fill_(rows, torch.tensor(-1.5, device=device)) is target
    check(target, device, torch.int64, [[-1, -1, -1], [3, 1, 5]])
