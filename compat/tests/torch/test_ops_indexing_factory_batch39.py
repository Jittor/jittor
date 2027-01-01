"""Issue batch 39 contracts for ops, indexing, factories, and randint."""
import pytest
import torch
import torch.nn.functional as F


def test_bmm_shape_and_integer_contracts():
    with pytest.raises(RuntimeError, match="batch1 must be a 3D"):
        torch.bmm(torch.ones(1, 2, 3, 4), torch.ones(1, 2, 4, 5))
    with pytest.raises(RuntimeError, match="Expected size for first two dimensions"):
        torch.bmm(torch.ones(2, 3, 4), torch.ones(1, 4, 5))
    out = torch.bmm(torch.ones(2, 2, 2, dtype=torch.int32), torch.ones(2, 2, 2, dtype=torch.int32))
    assert out.dtype is torch.int32
    with pytest.raises(NotImplementedError, match="Bool"):
        torch.bmm(torch.ones(2, 2, 2, dtype=torch.bool), torch.ones(2, 2, 2, dtype=torch.bool))


def test_gather_contracts():
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    with pytest.raises(RuntimeError, match="int32/int64"):
        torch.gather(x, 0, torch.zeros((2, 4), dtype=torch.int16))
    with pytest.raises(RuntimeError, match="out of bounds"):
        torch.gather(x, 1, torch.tensor([[-1, 0], [0, -1], [1, 0]]))
    assert torch.gather(torch.tensor(5.0), 0, torch.tensor(0)).shape == ()
    with pytest.raises(TypeError):
        torch.gather(x, True, torch.zeros((2, 4), dtype=torch.int64))
    with pytest.raises(RuntimeError, match="floating point"):
        torch.zeros((2, 4), dtype=torch.int64).requires_grad_(True)


def test_sigmoid_reduce_and_sdpa_contracts():
    out = torch.empty(3)
    result = torch.sigmoid(torch.tensor([-1.0, 0.0, 1.0]), out=out)
    assert result is out
    assert torch.allclose(out, torch.tensor([0.26894143, 0.5, 0.7310586]))
    x = torch.arange(1, 10, dtype=torch.float32).reshape(3, 3)
    with pytest.raises(TypeError):
        torch.sum(x, keepdim=True)
    for dim in (True, False, 1.0):
        with pytest.raises(TypeError):
            torch.sum(x, dim=dim)
    with pytest.raises(RuntimeError, match="Invalid name"):
        torch.sum(x, dim="1")
    with pytest.raises(TypeError):
        torch.sum(x, out=torch.empty(1))
    q = k = v = torch.randn(2, 2, 4, 8)
    mask = torch.zeros(2, 2, 4, 4)
    assert F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=True).shape == q.shape
    assert F.scaled_dot_product_attention(q, k, v, attn_mask=torch.ones(4, 4, dtype=torch.bool), is_causal=True).shape == q.shape
    assert F.scaled_dot_product_attention(q, k, v, is_causal=True).shape == q.shape


def test_index_fill_mask_scatter_index_add_and_put_contracts():
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    with pytest.raises(IndexError, match="Expected dtype int64"):
        x.clone().index_fill_(0, torch.tensor([0.0]), 1.0)
    with pytest.raises(IndexError, match="Expected dtype int64"):
        torch.index_fill(x, 0, torch.tensor([True]), 1.0)
    with pytest.raises(RuntimeError, match="boolean masks"):
        x.clone().masked_fill_(torch.ones(3, 4), 1.0)
    with pytest.raises(RuntimeError, match="int32/int64"):
        x.clone().scatter_(1, torch.zeros((3, 4), dtype=torch.float32), 1.0)
    with pytest.raises(RuntimeError, match="Number of indices"):
        x.clone().index_add_(0, torch.tensor([0, 2]), torch.ones(3, 4))
    with pytest.raises(RuntimeError, match="shape mismatch"):
        x.clone().index_put_((torch.tensor([0, 2]),), torch.ones(3))
    mask = torch.tensor([True, False, True])
    filled = torch.zeros(3, 4).index_put((mask,), torch.ones(2, 4))
    assert torch.equal(filled, torch.tensor([[1., 1., 1., 1.], [0., 0., 0., 0.], [1., 1., 1., 1.]]))
    with pytest.raises(RuntimeError, match="Number of indices"):
        torch.index_add(x, 0, torch.tensor([0, 2]), torch.ones(3, 4))


def test_extended_reduction_validation():
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    for op in (torch.amax, torch.amin):
        with pytest.raises(TypeError):
            op(x, dim=1.0)
        with pytest.raises(TypeError):
            op(x, dim="1")
        out = torch.empty(())
        assert op(x, out=out) is out
    for op in (torch.any, torch.all):
        with pytest.raises(TypeError):
            op(x, dim=1.0)
        with pytest.raises(RuntimeError, match="Invalid name"):
            op(x, dim="1")
        with pytest.raises(TypeError):
            op(x, dtype=torch.bool)


def test_factory_argument_validation():
    with pytest.raises(RuntimeError, match="inconsistent"):
        torch.arange(5, 0)
    with pytest.raises(RuntimeError, match="step must be nonzero"):
        torch.arange(0, 5, 0)
    with pytest.raises(NotImplementedError):
        torch.arange(0, 5, dtype=torch.bool)
    with pytest.raises(TypeError):
        torch.arange(5, dtype="float32")
    with pytest.raises(TypeError):
        torch.linspace(0, 1, 3.0)
    with pytest.raises(NotImplementedError):
        torch.linspace(0, 1, 3, dtype=torch.bool)
    with pytest.raises(TypeError, match="size"):
        torch.full(2, 1.0)
    with pytest.raises(TypeError):
        torch.zeros(2.5)
    with pytest.raises(TypeError):
        torch.eye(2.5)
    with pytest.raises(RuntimeError, match="Could not infer dtype"):
        torch.tensor(None)
    with pytest.raises(ValueError, match="Overflow"):
        torch.tensor(10 ** 100)
    with pytest.raises(TypeError, match="not a sequence"):
        torch.tensor([[1, 2], 3])
    with pytest.raises(TypeError, match="only integer tensors of a single element can be converted to an index"):
        torch.tensor([torch.tensor([1, 2]), torch.tensor([3, 4])])
    scalar_list = torch.tensor([torch.tensor(1), torch.tensor(2)])
    assert scalar_list.tolist() == [1, 2]
    assert torch.tensor([[], [1]]).shape == (2, 0)


def test_randint_range_and_validation():
    out = torch.empty(32, dtype=torch.int64)
    returned = torch.randint(0, 2 ** 40, (32,), out=out)
    assert returned is out and bool(((out >= 0) & (out < 2 ** 40)).all())
    gen_out = torch.empty(32, dtype=torch.int64)
    returned_gen = torch.randint(0, 2 ** 40, (32,), generator=torch.Generator().manual_seed(19), out=gen_out)
    assert returned_gen is gen_out and bool(((gen_out >= 0) & (gen_out < 2 ** 40)).all())
    for high in (2 ** 32, 2 ** 35, 2 ** 40, 2 ** 62):
        values = torch.randint(0, high, (2048,))
        assert values.dtype is torch.int64
        assert bool((values >= 0).all()) and bool((values < high).all())
    like = torch.zeros(128, dtype=torch.int64)
    like_values = torch.randint_like(like, 0, 2 ** 40)
    assert bool((like_values >= 0).all()) and bool((like_values < 2 ** 40).all())
    with pytest.raises(RuntimeError, match="from=3 >= to=3"):
        torch.randint_like(like, 3, 3)
    with pytest.raises(RuntimeError, match="from=5 >= to=3"):
        torch.randint(5, 3, (2,))
    with pytest.raises(TypeError):
        torch.randint(0, 5.0, (2,))
    with pytest.raises(TypeError):
        torch.randint(0, 5, 2)
    with pytest.raises(RuntimeError, match="out of bounds"):
        torch.randint(0, 200, (2,), dtype=torch.int8)
    with pytest.raises(RuntimeError, match="bool"):
        torch.randint(0, 5, (2,), dtype=torch.bool)
    generator_a = torch.Generator().manual_seed(17)
    generator_b = torch.Generator().manual_seed(17)
    a = torch.randint(0, 2 ** 40, (32,), generator=generator_a)
    b = torch.randint(0, 2 ** 40, (32,), generator=generator_b)
    assert torch.equal(a, b)
    low_bits = torch.bitwise_and(a, 0xFFFF)
    assert int(torch.unique(low_bits).numel()) > 16
    with pytest.raises(ValueError, match="Overflow when unpacking long long"):
        torch.randint(0, 2 ** 70, (2,))
    with pytest.raises(ValueError, match="Overflow when unpacking long long"):
        torch.randint(-(2 ** 70), 0, (2,))


def test_batch39_r2_any_all_str_dim_amax_msg_and_nested_tensor():
    x = torch.ones((2, 3))
    for fn in (torch.any, torch.all):
        with pytest.raises(RuntimeError, match="Invalid name"):
            fn(x, dim="1")
        with pytest.raises(TypeError):
            fn(x, dim=1.5)
    for fn in (torch.amax, torch.amin):
        with pytest.raises(TypeError, match="must be tuple of ints, not str"):
            fn(x, dim="1")
        with pytest.raises(TypeError, match="must be tuple of ints, not float"):
            fn(x, dim=1.5)
    with pytest.raises(TypeError, match="only integer tensors of a single element can be converted to an index"):
        torch.tensor([torch.tensor([1, 2]), torch.tensor([3, 4])])
    with pytest.raises(ValueError, match="only one element tensors can be converted to Python scalars"):
        torch.tensor([torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])])
    with pytest.raises(RuntimeError, match="Expected dtype int32/int64 for index but got: Float"):
        torch.index_add(torch.zeros(3, 4), 0, torch.tensor([0.0, 1.0]), torch.ones(2, 4))
