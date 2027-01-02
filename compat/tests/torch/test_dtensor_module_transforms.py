"""Regression tests for nn.Module transforms and storage queries on DTensor and FSDP2."""

import os

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard, init_device_mesh


two_ranks = pytest.mark.skipif(
    os.getenv("JT_NCCL_WORLD_SIZE") != "2",
    reason="requires two NCCL ranks",
)


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


def _single_rank_mesh(device_type):
    return init_device_mesh(device_type, (1,))


@pytest.mark.parametrize("device_type", _devices())
@pytest.mark.parametrize(
    "op_name,fn,exp_w,exp_bf,exp_bi,exp_val",
    [
        ("to_fp32", lambda m: m.to(torch.float32), torch.float32, torch.float32, torch.int64, 1.5),
        ("float", lambda m: m.float(), torch.float32, torch.float32, torch.int64, 1.5),
        ("half", lambda m: m.half(), torch.float16, torch.float16, torch.int64, 1.5),
        ("bfloat16", lambda m: m.bfloat16(), torch.bfloat16, torch.bfloat16, torch.int64, 1.5),
        ("double", lambda m: m.double(), torch.float64, torch.float64, torch.int64, 1.5),
        ("type_fp16", lambda m: m.type(torch.float16), torch.float16, torch.float16, torch.float16, 1.5),
        (
            "custom_apply",
            lambda m: m._apply(lambda t: t * 2 if t.is_floating_point() else t),
            torch.bfloat16,
            torch.bfloat16,
            torch.int64,
            3.0,
        ),
    ],
)
def test_standalone_dtensor_module_dtype_and_apply_transforms(
    device_type, op_name, fn, exp_w, exp_bf, exp_bi, exp_val
):
    mesh = _single_rank_mesh(device_type)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(
                DTensor.from_local(
                    torch.full((4, 4), 1.5, device=device_type, dtype=torch.bfloat16),
                    mesh,
                    [Shard(0)],
                )
            )
            self.register_buffer(
                "bf",
                DTensor.from_local(
                    torch.ones(4, device=device_type, dtype=torch.bfloat16),
                    mesh,
                    [Replicate()],
                ),
            )
            self.register_buffer(
                "bi",
                DTensor.from_local(
                    torch.ones(4, device=device_type, dtype=torch.int64),
                    mesh,
                    [Replicate()],
                ),
            )

    model = Model()
    model.w.grad = torch.full((4, 4), 0.5, device=device_type, dtype=torch.bfloat16)
    orig_id = id(model.w)

    fn(model)

    assert id(model.w) == orig_id, f"{op_name} replaced Parameter identity"
    assert isinstance(model.w, DTensor)
    assert isinstance(model.w, nn.Parameter)
    assert model.w.dtype == exp_w
    assert model.w.requires_grad is True
    assert model.w.device_mesh is mesh
    assert model.w.placements == (Shard(0),)
    assert tuple(model.w.shape) == (4, 4)
    assert isinstance(model.bf, DTensor) and model.bf.dtype == exp_bf
    assert isinstance(model.bi, DTensor) and model.bi.dtype == exp_bi
    np.testing.assert_allclose(model.w.to_local().detach().float().cpu().numpy(), exp_val)
    assert model.w.grad is not None and model.w.grad.dtype == exp_w
    expected_grad = 1.0 if op_name == "custom_apply" else 0.5
    np.testing.assert_allclose(model.w.grad.detach().float().cpu().numpy(), expected_grad)


def test_standalone_dtensor_meta_and_device_transforms():
    target_device = "cuda" if torch.cuda.is_available() else "cpu"
    mesh = _single_rank_mesh(target_device)

    mod = nn.Module()
    mod.w = nn.Parameter(
        DTensor.from_local(
            torch.empty((4, 4), device="meta", dtype=torch.bfloat16),
            mesh,
            [Shard(0)],
        )
    )
    assert mod.w.is_meta and mod.w._is_meta
    mod.to(torch.float32)
    assert mod.w.is_meta and mod.w._is_meta
    assert mod.w.dtype == torch.float32
    assert isinstance(mod.w, DTensor) and isinstance(mod.w, nn.Parameter)

    with pytest.raises(NotImplementedError, match="meta tensor"):
        mod.to(target_device)

    mod.to_empty(device=target_device)
    assert not mod.w.is_meta and not mod.w._is_meta
    assert mod.w.device.type == target_device
    assert mod.w.dtype == torch.float32
    assert mod.w.requires_grad is True
    assert isinstance(mod.w, DTensor) and isinstance(mod.w, nn.Parameter)

    if torch.cuda.is_available():
        mod.cpu()
        mod.w.to_local().sync()
        assert mod.w.device.type == "cpu" and mod.w.location() == "cpu"
        mod.cuda()
        mod.w.to_local().sync()
        assert mod.w.device.type == "cuda" and mod.w.location() != "cpu"


@pytest.mark.parametrize("device_type", _devices())
def test_dtensor_storage_ptr_view_and_cast_delegate_to_local(device_type):
    mesh = _single_rank_mesh(device_type)
    backing = torch.arange(16, device=device_type, dtype=torch.bfloat16)
    dt_a = DTensor.from_local(backing[:8].reshape(2, 4), mesh, [Shard(0)], shape=(2, 4))
    dt_b = DTensor.from_local(backing[8:].reshape(2, 4), mesh, [Shard(0)], shape=(2, 4))
    dt_alias = DTensor.from_local(backing[:8].reshape(2, 4), mesh, [Shard(0)], shape=(2, 4))

    assert dt_a.nelement() == 8
    assert dt_a.element_size() == 2
    assert dt_a.nbytes == 16
    assert dt_a.data_ptr() == dt_a.to_local().data_ptr()
    assert dt_a.untyped_storage().data_ptr() == dt_b.untyped_storage().data_ptr()

    end_a = dt_a.view(-1)[-1].data_ptr() + dt_a.element_size()
    end_b = dt_b.view(-1)[-1].data_ptr() + dt_b.element_size()
    assert dt_a.data_ptr() < end_a <= dt_b.data_ptr() < end_b
    assert dt_alias.data_ptr() == dt_a.data_ptr()
    assert dt_alias.view(-1)[-1].data_ptr() + dt_alias.element_size() == end_a

    casted = dt_a.cast("float32")
    assert isinstance(casted, DTensor) and casted.dtype == torch.float32
    assert tuple(casted.shape) == (2, 4)


@two_ranks
@pytest.mark.parametrize("flat", ["0", "1"])
def test_fsdp2_nested_module_to_fp32_preserves_identity_and_steps(monkeypatch, flat):
    import jittor as jt

    monkeypatch.setenv("JITTOR_FSDP2_FLAT", flat)
    mesh = init_device_mesh("cuda", (2,))
    torch.manual_seed(0)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.Sequential(
                nn.Linear(8, 8, bias=True),
                nn.Linear(8, 8, bias=False),
            )
            self.embed = nn.Linear(8, 8, bias=False)
            self.head = nn.Linear(8, 8, bias=False)
            self.head.weight = self.embed.weight
            self.register_buffer("buf_f", torch.ones(8, dtype=torch.bfloat16))
            self.register_buffer("buf_i", torch.arange(8, dtype=torch.int64))

        def forward(self, x):
            return self.head(self.block(self.embed(x)))

    model = Net().to(device=f"cuda:{jt.rank}", dtype=torch.bfloat16)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fully_shard(model.block, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)

    p_block_before = model.block[0].weight
    p_tied_before = model.embed.weight
    assert model.head.weight is p_tied_before

    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with torch.no_grad():
        model = model.to(torch.float32)

    assert model.block[0].weight is p_block_before
    assert model.embed.weight is p_tied_before
    assert model.head.weight is p_tied_before
    assert isinstance(model.block[0].weight, DTensor)
    assert model.block[0].weight.dtype == torch.float32
    assert model.block[0].weight.to_local().dtype == torch.float32
    assert model.block[0].weight.requires_grad is True
    assert model.embed.weight.dtype == torch.float32
    assert model.buf_f.dtype == torch.float32
    assert model.buf_i.dtype == torch.int64
    if flat == "1":
        assert model.block._fsdp_state.true_fsdp_flat is True
        assert model.block._fsdp_state.true_fsdp_flat_shard.dtype == torch.float32
        assert model._fsdp_state.true_fsdp_flat is True
        assert model._fsdp_state.true_fsdp_flat_shard.dtype == torch.float32

    x = torch.full((2, 8), float(jt.rank + 1), device=f"cuda:{jt.rank}", dtype=torch.bfloat16)
    opt.zero_grad()
    y = model(x)
    assert y.dtype == torch.bfloat16
    before_local = model.block[0].weight.to_local().detach().clone()
    y.sum().backward()
    assert model.block[0].weight.grad is not None
    assert model.block[0].weight.grad.dtype == torch.float32
    opt.step()
    after_local = model.block[0].weight.to_local().detach()
    assert not np.allclose(before_local.cpu().numpy(), after_local.cpu().numpy())

    # Converting only one submodule in a flat unit unpacks cleanly without altering siblings.
    model.block[0].half()
    assert model.block[0].weight.dtype == torch.float16
    assert model.block[1].weight.dtype == torch.float32


@two_ranks
@pytest.mark.parametrize("flat", ["0", "1"])
def test_fsdp2_meta_to_empty_and_custom_apply(monkeypatch, flat):
    import jittor as jt

    monkeypatch.setenv("JITTOR_FSDP2_FLAT", flat)
    mesh = init_device_mesh("cuda", (2,))

    with torch.device("meta"):
        model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    fully_shard(model, mesh=mesh)

    model.to(torch.float32)
    assert model[0].weight.is_meta and model[0].weight.dtype == torch.float32

    model.to_empty(device=f"cuda:{jt.rank}")
    assert not model[0].weight.is_meta
    assert model[0].weight.device.type == "cuda"
    assert model[0].weight.requires_grad is True

    with torch.no_grad():
        model._apply(lambda t: torch.full_like(t, 2.0))
        model._apply(lambda t: t * 3.0)
    np.testing.assert_allclose(model[0].weight.full_tensor().detach().cpu().numpy(), 6.0)
