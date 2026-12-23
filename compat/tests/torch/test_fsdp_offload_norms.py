"""Gradient API ownership and CPU-offloaded shard norms."""

import os

import numpy as np
import pytest
import torch
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard


def _norm_functions():
    api = torch.nn.utils
    return (torch._foreach_norm, api.get_total_norm, api.clip_grads_with_norm_,
            api.clip_grad_norm_, api.clip_grad._clip_grads_with_norm_,
            api.clip_grad._get_total_norm)


def test_configuring_offload_preserves_imported_and_public_gradient_apis():
    before = _norm_functions()
    for offloaded in (True, False, True):
        model = fully_shard(torch.nn.Linear(2, 2), offload_policy=CPUOffloadPolicy(offload_params=offloaded))
        assert model._fsdp_state.offload_params is offloaded
        assert _norm_functions() == before
        assert before[1] is before[5] and before[2] is before[4]

        parameter = torch.nn.Parameter(torch.zeros(2))
        parameter.grad = torch.tensor([3., 4.])
        original_grad = parameter.grad
        total = torch.nn.utils.get_total_norm([parameter.grad])
        assert total.item() == 5.
        before[2]([parameter], 1., total)
        assert parameter.grad is original_grad
        np.testing.assert_allclose(original_grad.numpy(), [.6, .8], atol=1e-6)


def _launch_gloo_pair():
    from pathlib import Path
    import tempfile
    from _helpers.child_process import PYTHON, run_python_child

    script = Path(__file__).resolve()
    root = script.parents[3]
    launcher = root / "python" / "jittor" / "distributed" / "launch.py"
    with tempfile.TemporaryDirectory() as logs:
        done = run_python_child(
            [launcher, "-n", "2", "--backend", "gloo", "--standalone",
             "--logdir", logs, "--", PYTHON, script],
            cwd=root,
            env={"JITTOR_TEST_FSDP_NORM_GLOO": "1", "JITTOR_TORCH_SHIM": "1",
                 "CUDA_VISIBLE_DEVICES": "", "JITTOR_TEST_DEVICES": "cpu"},
            merge_stderr=True,
        )
        reports = {}
        for rank in range(2):
            path = Path(logs) / f"rank{rank}.log"
            reports[rank] = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        assert done.returncode == 0, (done.stdout[-2000:], {r: v[-2000:] for r, v in reports.items()})
        for rank, text in reports.items():
            assert f"offloaded gradients verified gloo {rank}" in text.splitlines(), text[-2000:]


def test_offloaded_gradient_norms_use_the_mesh_and_keep_ordinary_gradients_local():
    if os.getenv("JITTOR_TEST_FSDP_NORM_GLOO") != "1":
        _launch_gloo_pair()
        return

    import jittor as jt
    assert torch.Tensor._frontend_backend is jt
    import torch.distributed as dist

    dist.init_process_group("gloo")
    try:
        assert dist.get_world_size() == 2 and dist.get_backend() == "gloo"
        before = _norm_functions()
        model = torch.nn.Linear(2, 2, bias=False)
        model.weight.data.fill_(1.)
        fully_shard(model, offload_policy=CPUOffloadPolicy())
        assert model._fsdp_state.true_fsdp_initialized
        opt = torch.optim.SGD(model.parameters(), lr=.1)
        opt.zero_grad()
        output = model(torch.tensor([[3., 4.]], device="cpu"))
        np.testing.assert_array_equal(output.numpy(), [[7., 7.]])
        output.sum().backward()
        grad = model.weight.grad
        assert grad.device.type == "cpu"
        np.testing.assert_array_equal(grad.numpy().reshape(-1), [3., 4.])
        plain = torch.tensor([5., 12.])
        for order, expected in ((2., np.sqrt(50)), (1., 14.), (float("inf"), 4.),
                                (-float("inf"), 3.), (0., 4.)):
            norms = before[0]([grad, plain], order)
            assert len(norms) == 2
            assert all(isinstance(norm, torch.Tensor) for norm in norms)
            assert norms[0].device.type == norms[1].device.type == "cpu"
            assert norms[0].item() == pytest.approx(expected)
            assert norms[1].item() == pytest.approx(np.linalg.norm([5., 12.], ord=order))
        for order, expected in ((2., np.sqrt(219)), (1., 31.), (float("inf"), 12.),
                                (-float("inf"), 3.), (0., 2.)):
            total = before[1]([grad, plain], order)
            assert isinstance(total, torch.Tensor) and total.device.type == "cpu"
            assert total.item() == pytest.approx(expected)
        total = before[3]([model.weight], 1.)
        assert isinstance(total, torch.Tensor) and total.device.type == "cpu"
        assert total.item() == pytest.approx(np.sqrt(50))
        expected = np.array([3., 4.]) / (np.sqrt(50.) + 1.e-6)
        np.testing.assert_allclose(model.weight.grad.numpy().reshape(-1), expected, rtol=2.e-6)
        np.testing.assert_array_equal(plain.numpy(), [5., 12.])
        assert _norm_functions() == before
        print("offloaded gradients verified gloo", dist.get_rank(), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    test_offloaded_gradient_norms_use_the_mesh_and_keep_ordinary_gradients_local()
