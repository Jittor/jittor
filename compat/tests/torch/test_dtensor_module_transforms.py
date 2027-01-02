"""Regression tests for nn.Module transforms and storage queries on DTensor and FSDP2."""

import os

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, DeviceMesh, Replicate, Shard, init_device_mesh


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

    last_a = dt_a.view(-1)[-1]
    assert last_a.placements == (Replicate(),)
    end_a = last_a.data_ptr() + dt_a.element_size()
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


@two_ranks
def test_dtensor_sharded_view_and_getitem_contracts():
    import jittor as jt

    mesh = init_device_mesh("cuda", (2,))
    # 1) 2-rank Shard(0) (4, 4): view(-1)[-1].data_ptr() works for safetensors,
    #    slicing unsharded axis works, indexing sharded axis raises NotImplementedError.
    local_s0 = torch.arange(8, dtype=torch.float32, device=f"cuda:{jt.rank}").reshape(2, 4)
    dt_s0 = DTensor.from_local(local_s0, mesh, (Shard(0),), shape=(4, 4))
    flat = dt_s0.view(-1)
    assert tuple(flat.shape) == (16,)
    assert flat.placements == (Shard(0),)
    end_ptr = flat[-1].data_ptr() + flat.element_size()
    assert end_ptr == dt_s0.data_ptr() + local_s0.numel() * local_s0.element_size()
    with pytest.raises(NotImplementedError):
        _ = flat[0]

    sliced_col = dt_s0[:, 1:3]
    assert tuple(sliced_col.shape) == (4, 2)
    assert sliced_col.placements == (Shard(0),)
    assert tuple(sliced_col.full_tensor().shape) == (4, 2)

    with pytest.raises(NotImplementedError):
        _ = dt_s0[0]
    with pytest.raises(NotImplementedError):
        _ = dt_s0.view(2, 8)

    # 2) Uneven Shard(0) (3, 4) dtype reinterpret view preserves exact global shape.
    uneven_local = torch.ones((2 if jt.rank == 0 else 1, 4), dtype=torch.float32, device=f"cuda:{jt.rank}")
    dt_uneven = DTensor.from_local(uneven_local, mesh, (Shard(0),), shape=(3, 4))
    dt_u8 = dt_uneven.view(torch.uint8)
    assert tuple(dt_u8.shape) == (3, 16)
    assert tuple(dt_u8.to_local().shape) == (2 if jt.rank == 0 else 1, 16)

    # 3) 2-rank Shard(1) (4, 4): view(-1) and dt[:, 0] raise NotImplementedError,
    #    while indexing unsharded axis 0 remaps Shard(1) -> Shard(0) cleanly.
    local_s1 = torch.arange(8, dtype=torch.float32, device=f"cuda:{jt.rank}").reshape(4, 2)
    dt_s1 = DTensor.from_local(local_s1, mesh, (Shard(1),), shape=(4, 4))
    with pytest.raises(NotImplementedError):
        _ = dt_s1.view(-1)
    with pytest.raises(NotImplementedError):
        _ = dt_s1[:, 0]
    row0 = dt_s1[0, :]
    assert tuple(row0.shape) == (4,)
    assert row0.placements == (Shard(0),)
    assert tuple(row0.full_tensor().shape) == (4,)

    # 4) Multi-axis sharding (Shard(0), Shard(1)) reshaping unsharded trailing dim.
    mesh_2d = DeviceMesh("cuda", np.array([[0, 1]]))
    # Simulate 2-axis sharding with mesh shape (2, 1) / (1, 2) and multi-rank 2x2 check via pure shape logic:
    dt_2d = DTensor.from_local(
        torch.ones((4, 4, 6), dtype=torch.float32, device=f"cuda:{jt.rank}"),
        mesh_2d,
        (Shard(0), Shard(1)),
        shape=(4, 8, 6),
    )
    dt_2d_v = dt_2d.view(4, 8, 2, 3)
    assert tuple(dt_2d_v.shape) == (4, 8, 2, 3)
    assert tuple(dt_2d_v.to_local().shape) == (4, 4, 2, 3)

    # 5) 0-element uneven local shard handles view(-1)[-1] safely without crashing.
    empty_local = torch.empty((0, 4), dtype=torch.float32, device=f"cuda:{jt.rank}") if jt.rank == 1 else torch.ones((1, 4), dtype=torch.float32, device=f"cuda:{jt.rank}")
    dt_empty_shard = DTensor.from_local(empty_local, mesh, (Shard(0),), shape=(1, 4))
    last_elem = dt_empty_shard.view(-1)[-1]
    assert tuple(last_elem.shape) == ()
    assert isinstance(last_elem.data_ptr(), int)


def test_dtensor_multi_axis_2x2_view_without_double_neg1(monkeypatch):
    from jittor.compat.fsdp2 import common as fsdp_common

    monkeypatch.setattr(fsdp_common, "_world_size", lambda: 4)
    mesh_2x2 = DeviceMesh("cpu", np.array([[0, 1], [2, 3]]), _init_backend=False)
    local = torch.ones((2, 4, 6), dtype=torch.float32)
    dt = DTensor.from_local(local, mesh_2x2, (Shard(0), Shard(1)), shape=(4, 8, 6))
    viewed = dt.view(4, 8, 2, 3)
    assert tuple(viewed.shape) == (4, 8, 2, 3)
    assert tuple(viewed.to_local().shape) == (2, 4, 2, 3)
    assert viewed.placements == (Shard(0), Shard(1))
    with pytest.raises(NotImplementedError):
        _ = dt.view(-1)


@two_ranks
@pytest.mark.parametrize("flat", ["0", "1"])
def test_fsdp2_post_backward_to_dtype_syncs_grad_and_unsharded_caches(monkeypatch, flat):
    import jittor as jt

    monkeypatch.setenv("JITTOR_FSDP2_FLAT", flat)
    mesh = init_device_mesh("cuda", (2,))

    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(8, 8, bias=True), nn.Linear(8, 4, bias=False)).to(
        device=f"cuda:{jt.rank}", dtype=torch.float32
    )
    fully_shard(model, mesh=mesh)
    state = model._fsdp_state

    x = torch.full((2, 8), float(jt.rank + 1), device=f"cuda:{jt.rank}", dtype=torch.float32)
    y = model(x)
    y.sum().backward()

    ref_full_grad = model[0].weight.grad.full_tensor().detach().to(torch.float16).cpu().numpy()

    with torch.no_grad():
        model.to(torch.float16)

    assert state.true_fsdp_last_flat_grad is None
    assert model[0].weight.dtype == torch.float16
    assert model[0].weight.grad is not None
    assert model[0].weight.grad.dtype == torch.float16
    assert model[0].weight.grad.to_local().dtype == torch.float16
    cached_grads = getattr(state, "true_fsdp_last_grads", None)
    if cached_grads is not None:
        assert all(g is None or g.dtype == torch.float16 for g in cached_grads)
    for entry in state.true_fsdp_params:
        if entry.last_grad is not None:
            assert entry.last_grad.dtype == torch.float16
        if getattr(entry.public_param, "_torch_grad", None) is not None:
            assert entry.public_param._torch_grad.dtype == torch.float16
    conv_full_grad = model[0].weight.grad.full_tensor().detach().cpu().numpy()
    np.testing.assert_allclose(conv_full_grad, ref_full_grad, atol=1e-3, rtol=1e-3)

    # Also verify unsharded conversion clears `true_fsdp_flat_full_param`,
    # and partial submodule conversion while unsharded does not rebind sharded DTensors.
    model.unshard()
    assert state.true_fsdp_unsharded is True
    with torch.no_grad():
        model.to(torch.float32)
    assert getattr(state, "true_fsdp_flat_full_param", None) is None
    assert model[0].weight is state.true_fsdp_params[0].full_param
    assert not getattr(type(model[0].weight), "_is_dtensor_class", False)
    assert model[0].weight.dtype == torch.float32

    with torch.no_grad():
        model[0].half()
    assert state.true_fsdp_unsharded is True
    assert getattr(state, "true_fsdp_flat_full_param", None) is None
    assert model[0].weight is state.true_fsdp_params[0].full_param
    assert not getattr(type(model[0].weight), "_is_dtensor_class", False)
    assert model[0].weight.dtype == torch.float16
    assert model[1].weight is state.true_fsdp_params[2].full_param
    assert not getattr(type(model[1].weight), "_is_dtensor_class", False)
    assert model[1].weight.dtype == torch.float32

    model.reshard()
    assert state.true_fsdp_unsharded is False
    assert model[0].weight is state.true_fsdp_params[0].public_param
    assert getattr(type(model[0].weight), "_is_dtensor_class", False)
    assert model[0].weight.dtype == torch.float16
    assert tuple(model[0].weight.to_local().shape) == (4, 8)
    assert model[1].weight is state.true_fsdp_params[2].public_param
    assert getattr(type(model[1].weight), "_is_dtensor_class", False)
    assert model[1].weight.dtype == torch.float32
    assert tuple(model[1].weight.to_local().shape) == (2, 8)
