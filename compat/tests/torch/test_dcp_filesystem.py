"""torch.distributed.checkpoint filesystem round trips.

The 3D-parallel example saves ``{"app": AppState(model, optimizer)}`` with
``dcp.save``.  These cases pin the properties that example relies on: a real
directory layout, ``Stateful`` resolution, nested state-dict reconstruction,
DTensor metadata, and an explicit refusal for every unsupported option.
"""

import os
import sys
import tempfile
import unittest

import numpy as np
import pytest

import jittor as jt
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.stateful import Stateful


pytestmark = pytest.mark.xdist_group("dcp_filesystem")


class _Layer(torch.nn.Module):
    def __init__(self, value=1.0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4) * value)
        self.bias = torch.nn.Parameter(torch.zeros(2))


class _AppState(Stateful):
    """The shape of the example's AppState, without needing a real model."""

    def __init__(self, value=1.0):
        self.model = _Layer(value).state_dict()
        self.optim = {
            "state": {"weight": {"step": torch.ones(1), "exp_avg": torch.ones(4) * value}},
            "param_groups": [{"lr": 1e-5, "weight_decay": 0.1, "params": ["weight", "bias"]}],
        }
        self.loaded = None

    def state_dict(self):
        return {"model": self.model, "optim": self.optim}

    def load_state_dict(self, state_dict):
        self.loaded = state_dict


class TestFilesystemLayout(unittest.TestCase):
    def test_save_writes_metadata_and_top_level_rank_distcp(self):
        with tempfile.TemporaryDirectory() as directory:
            meta = dcp.save({"app": _AppState()}, checkpoint_id=directory)
            self.assertIsInstance(meta, dcp.Metadata)
            names = sorted(os.listdir(directory))
            self.assertEqual(names, [".metadata", "__0_0.distcp"])

    def test_round_trip_restores_nested_state_and_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            original = _AppState(value=3.0)
            dcp.save({"app": original}, checkpoint_id=directory)

            fresh = _AppState(value=0.0)
            target_sd = {"app": fresh}
            self.assertIsNone(dcp.load(target_sd, checkpoint_id=directory))

            self.assertIs(target_sd["app"], fresh)
            self.assertIsNotNone(fresh.loaded)
            restored = fresh.loaded
            np.testing.assert_allclose(
                restored["model"]["weight"].detach().numpy(), np.full((4,), 3.0))
            np.testing.assert_allclose(
                restored["model"]["bias"].detach().numpy(), np.zeros((2,)))
            np.testing.assert_allclose(
                restored["optim"]["state"]["weight"]["exp_avg"].detach().numpy(),
                np.full((4,), 3.0))
            self.assertEqual(
                restored["optim"]["param_groups"][0]["params"], ["weight", "bias"])
            self.assertAlmostEqual(
                restored["optim"]["param_groups"][0]["lr"], 1e-5)

    def test_plain_mapping_is_updated_in_place(self):
        with tempfile.TemporaryDirectory() as directory:
            dcp.save({"alpha": torch.arange(3)}, checkpoint_id=directory)
            target = {"alpha": torch.zeros(3)}
            dcp.load(target, checkpoint_id=directory)
            np.testing.assert_allclose(target["alpha"].numpy(), np.arange(3))

    def test_load_wraps_corrupt_metadata_in_checkpoint_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            dcp.save({"alpha": torch.arange(3)}, checkpoint_id=directory)
            import pickle
            path = os.path.join(directory, ".metadata")
            with open(path, "wb") as handle:
                pickle.dump({"unexpected": 1}, handle)
            with self.assertRaises(dcp.CheckpointException):
                dcp.load({"alpha": torch.zeros(3)}, checkpoint_id=directory)

    def test_load_refuses_an_unknown_skeleton_key(self):
        with tempfile.TemporaryDirectory() as directory:
            dcp.save({"alpha": torch.arange(3)}, checkpoint_id=directory)
            with self.assertRaises(dcp.CheckpointException) as caught:
                dcp.load({"beta": torch.zeros(3)}, checkpoint_id=directory)
            self.assertIn("beta", str(caught.exception))


class TestDTensors(unittest.TestCase):
    def test_replicated_dtensor_round_trips_with_its_mesh(self):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Replicate, distribute_tensor

        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("tp",))
        value = distribute_tensor(torch.arange(4), mesh, (Replicate(),))
        with tempfile.TemporaryDirectory() as directory:
            dcp.save({"w": value}, checkpoint_id=directory)
            target = distribute_tensor(torch.zeros(4), mesh, (Replicate(),))
            dcp.load({"w": target}, checkpoint_id=directory)

            self.assertIsInstance(target, DTensor)
            self.assertEqual(tuple(target.device_mesh.shape), (1,))
            np.testing.assert_allclose(target.to_local().numpy(), np.arange(4))

    def test_dtensor_metadata_survives_without_a_placeholder(self):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Replicate, distribute_tensor

        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("tp",))
        value = distribute_tensor(torch.arange(4) + 5, mesh, (Replicate(),))
        with tempfile.TemporaryDirectory() as directory:
            dcp.save({"w": value}, checkpoint_id=directory)
            target_sd = {"w": None}
            self.assertIsNone(dcp.load(target_sd, checkpoint_id=directory))
            loaded = target_sd["w"]

            self.assertIsInstance(loaded, DTensor)
            np.testing.assert_allclose(loaded.to_local().numpy(), np.arange(4) + 5)


class TestUnsupportedOptions(unittest.TestCase):
    def test_planner_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(NotImplementedError, "planner"):
                dcp.save({"w": torch.ones(2)}, checkpoint_id=directory,
                         planner=object())

    def test_storage_writer_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(NotImplementedError, "storage"):
                dcp.save({"w": torch.ones(2)}, checkpoint_id=directory,
                         storage_writer=object())

    def test_async_staging_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(NotImplementedError, "async_staging"):
                dcp.save({"w": torch.ones(2)}, checkpoint_id=directory,
                         async_staging=True)

    def test_dedup_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(NotImplementedError, "dedup"):
                dcp.save({"w": torch.ones(2)}, checkpoint_id=directory,
                         dedup_save=True)

    def test_unknown_keyword_is_a_type_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TypeError):
                dcp.save({"w": torch.ones(2)}, checkpoint_id=directory,
                         unexpected_option=True)

    def test_filesystem_storage_owners_and_lazy_construction(self):
        from jittor.compat.torch.fidelity import Fidelity, fidelity_of

        filesystem = sys.modules["torch.distributed.checkpoint.filesystem"]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "pending")
            for name in ("FileSystemReader", "FileSystemWriter"):
                owner = getattr(dcp, name)
                self.assertIs(getattr(filesystem, name), owner)
                storage = owner(path)
                self.assertEqual(os.fspath(storage.path), path)
                self.assertEqual(storage.checkpoint_id, storage.path)
                for module in (dcp, filesystem):
                    record = fidelity_of(module.__name__ + "." + name)
                    self.assertIs(record.implementation, owner)
                    self.assertIs(record.level, Fidelity.APPROXIMATE)
                    self.assertIn("storage_reader=", record.detail)
                    self.assertIn("storage_writer=", record.detail)
                    self.assertIn("checkpoint_id=", record.detail)
            self.assertFalse(os.path.exists(path))

    def test_unsupported_options_fail_before_io_or_state_access(self):
        class Untouched(Stateful):
            def state_dict(self):
                raise AssertionError("save accessed application state")

            def load_state_dict(self, state_dict):
                raise AssertionError("load mutated application state")

        with tempfile.TemporaryDirectory() as directory:
            target = os.path.join(directory, "uncreated")
            state = {"app": Untouched()}
            save_options = dict(storage_writer=object(),
                                planner=object(), async_staging=True, dedup_save=True)
            load_options = dict(storage_reader=object(),
                                planner=object(), dedup_load=True)
            for call, options in ((dcp.save, save_options), (dcp.save_state_dict, save_options),
                                  (dcp.load, load_options), (dcp.load_state_dict, load_options)):
                for key, value in options.items():
                    with self.subTest(entry=call.__name__, option=key):
                        message = "storage" if key.startswith("storage_") else key
                        with self.assertRaisesRegex(NotImplementedError, message):
                            call(state, checkpoint_id=target, **{key: value})
                        self.assertFalse(os.path.exists(target))

    def test_default_planners_and_filesystem_storage_are_usable(self):
        planner = sys.modules["torch.distributed.checkpoint.default_planner"]
        with tempfile.TemporaryDirectory() as directory:
            meta = dcp.save(
                {"w": torch.arange(3.0)},
                storage_writer=dcp.FileSystemWriter(directory),
                planner=planner.DefaultSavePlanner(),
            )
            self.assertIsInstance(meta, dcp.Metadata)
            target = {"w": torch.zeros(3)}
            dcp.load(
                target,
                storage_reader=dcp.FileSystemReader(directory),
                planner=planner.DefaultLoadPlanner(),
            )
            np.testing.assert_allclose(target["w"].numpy(), np.arange(3.0))


class TestStatefulModule(unittest.TestCase):
    def test_stateful_is_importable_from_the_documented_module(self):
        module = sys.modules["torch.distributed.checkpoint.stateful"]
        self.assertTrue(hasattr(module, "Stateful"))
        self.assertTrue(issubclass(_AppState, module.Stateful))


if __name__ == "__main__":
    unittest.main()
