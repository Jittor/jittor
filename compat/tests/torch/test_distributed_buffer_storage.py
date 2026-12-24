"""Collective writes retain output storage and its Parameter aliases."""
import socket
from unittest import mock

import numpy as np
import torch

from _helpers.device_types import instantiate_device_type_tests


class TestCollectiveBufferStorage:
    def test_copy_preserves_old_readers_without_flushing_unrelated_cuda_work(self, device):
        from jittor.compat.torch.installers.distributed import _copy_tensor

        for materialized in (False, True):
            target = torch.arange(4, dtype=torch.float32, device=device)
            if materialized:
                target.sync()
            alias = target.detach()
            snapshot = (alias + 2).clone()
            source = torch.full_like(target, 8.)
            independent = torch.arange(7, dtype=torch.float32, device=device).square()
            if device == "cuda":
                assert not independent.is_finished
            _copy_tensor(target, source)
            if device == "cuda":
                assert not independent.is_finished
            np.testing.assert_array_equal(snapshot.cpu().numpy(), [2., 3., 4., 5.])
            np.testing.assert_array_equal(alias.cpu().numpy(), [8.] * 4)
            np.testing.assert_array_equal(target.cpu().numpy(), [8.] * 4)

    def test_gather_into_tensor_updates_shared_parameter_and_detached_alias(self, device):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        torch.distributed.init_process_group(
            "nccl" if device == "cuda" else "gloo", rank=0, world_size=1,
            init_method="tcp://127.0.0.1:%d" % port,
        )
        try:
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            output = torch.zeros(4, device=device, dtype=dtype)
            parameter = torch.nn.Parameter(torch.zeros_like(output))
            parameter.data = output.data
            detached = output.detach()
            buffers = (output, parameter, detached)
            pointers = [value.data_ptr() for value in buffers]
            snapshot = output.clone()
            source = torch.arange(1, 5, device=device, dtype=dtype)
            assert torch.distributed.all_gather_into_tensor(output, source) is None
            assert pointers == [value.data_ptr() for value in buffers]
            np.testing.assert_array_equal(snapshot.float().cpu().numpy(), [0., 0., 0., 0.])
            for value in buffers:
                assert value.dtype == dtype and value.device.type == device
                np.testing.assert_array_equal(value.detach().float().cpu().numpy(), [1., 2., 3., 4.])
            assert parameter.requires_grad and parameter.is_leaf
        finally:
            torch.distributed.destroy_process_group()

    def test_all_reduce_updates_leaf_buffer_without_changing_storage(self, device):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        torch.distributed.init_process_group(
            "nccl" if device == "cuda" else "gloo", rank=0, world_size=1,
            init_method="tcp://127.0.0.1:%d" % port,
        )
        try:
            buffer = torch.nn.Parameter(
                torch.arange(1, 5, device=device, dtype=torch.float32))
            pointer = buffer.data_ptr()

            def reduction(value, operation):
                assert operation == "sum"
                return value + 1

            # Keep the real membership and lifecycle checks. Only the value
            # returned from this single-rank communicator is synthetic.
            group = torch.distributed.new_group([0])
            with mock.patch.object(group, "_all_reduce", side_effect=reduction):
                assert torch.distributed.all_reduce(buffer, group=group) is None
            assert buffer.data_ptr() == pointer
            assert buffer.requires_grad and buffer.is_leaf
            np.testing.assert_array_equal(
                buffer.detach().cpu().numpy(), [2., 3., 4., 5.])
        finally:
            torch.distributed.destroy_process_group()


    def test_strided_copy_preserves_pending_snapshots_and_readers(self, device):
        from jittor.compat.torch.installers import distributed as owner

        for dtype in (torch.uint8, torch.float32):
            base = torch.tensor([0, 9, 127, 9, 254, 9, 255, 9],
                                dtype=dtype, device=device)
            value = base[::2]
            original = value.cpu().numpy().copy()
            alias, snapshot = value.detach(), value.clone()
            reader = value.float() + 1
            source = torch.tensor([255, 128, 0, 1], dtype=dtype, device=device)
            pointer = value.data_ptr()
            owner._copy_tensor(value, source)
            assert value.data_ptr() == pointer
            np.testing.assert_array_equal(value.cpu().numpy(), [255, 128, 0, 1])
            np.testing.assert_array_equal(alias.cpu().numpy(), [255, 128, 0, 1])
            np.testing.assert_array_equal(snapshot.cpu().numpy(), original)
            np.testing.assert_array_equal(reader.cpu().numpy(), original.astype(np.float32) + 1)
            np.testing.assert_array_equal(base.cpu().numpy()[1::2], [9, 9, 9, 9])
            assert alias.data_ptr() == pointer
            np.testing.assert_array_equal(base.cpu().numpy()[::2], [255, 128, 0, 1])
            np.testing.assert_array_equal(source.cpu().numpy(), [255, 128, 0, 1])

        # The transpose below has its own buffer. Writes through any of
        # the three destinations must refresh it and the original storage.
        import jittor as jt

        original = np.arange(24, dtype=np.float32).reshape(3, 8)
        updated = original + 31
        for target in ("base", "physical", "logical"):
            base = torch.tensor(original.copy(), device=device)
            physical = base.t()
            with jt.flag_scope(transpose_storage_view=0):
                logical = jt.transpose(base, (1, 0))
            assert physical._storage_view_is_physical()
            assert not logical._storage_view_is_physical()
            dst = {"base": base, "physical": physical, "logical": logical}[target]
            old_base, old_logical = base.clone(), logical.clone()
            reader = logical + 7
            expected = updated if target == "base" else updated.T
            src = torch.tensor(expected.copy(), device=device)
            pointer = dst.data_ptr()
            version = dst._autograd_version()
            owner._copy_tensor(dst, src)
            assert dst.data_ptr() == pointer
            assert dst._autograd_version() == version + 1
            np.testing.assert_array_equal(old_base.cpu().numpy(), original)
            np.testing.assert_array_equal(old_logical.cpu().numpy(), original.T)
            np.testing.assert_array_equal(reader.cpu().numpy(), original.T + 7)
            np.testing.assert_array_equal(base.cpu().numpy(), updated)
            np.testing.assert_array_equal(physical.cpu().numpy(), updated.T)
            np.testing.assert_array_equal(logical.cpu().numpy(), updated.T)
            np.testing.assert_array_equal(src.cpu().numpy(), expected)


instantiate_device_type_tests(TestCollectiveBufferStorage, globals())


def test_collective_copy_does_not_rebind_after_an_eager_allocation_error(monkeypatch):
    import jittor as jt
    import pytest
    from jittor.compat.torch.installers.distributed import _copy_tensor

    destination = torch.zeros(3)
    source = torch.ones(3)
    destination.sync()
    pointer = destination.data_ptr()

    def unavailable_storage(self, value, *args):
        raise jt.JittorError('_copy_into needs an allocated tensor')

    monkeypatch.setattr(jt.Var, '_copy_into', unavailable_storage)
    with pytest.raises(jt.JittorError, match='needs an allocated tensor'):
        _copy_tensor(destination, source)
    assert destination.data_ptr() == pointer
    np.testing.assert_array_equal(destination.numpy(), [0, 0, 0])
